"""The automation loop: poll triggers, check conditions, act, verify, record.

Every firing goes through the same ActionEngine a typed request does, so the
permission policy, emergency stop, verifier and audit log all apply unchanged.
An automation cannot do anything you could not do by asking.

Three safeguards make an unattended loop safe to leave running:

1. **Cooldown** - a chatty trigger cannot spam actions.
2. **Failure backoff** - a rule that fails repeatedly disables itself instead
   of retrying forever.
3. **Emergency stop** - checked before every firing, like any other action.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from .rules import Rule, TriggerEvent

logger = logging.getLogger("jarvis.automation")


class AutomationEngine:
    """Evaluates rules on a tick and runs the ones that fire."""

    def __init__(
        self,
        actions,
        rules: Optional[List[Rule]] = None,
        poll_seconds: float = 5.0,
        perception=None,
    ):
        self.actions = actions
        self.rules: List[Rule] = list(rules or [])
        self.poll_seconds = poll_seconds
        self.perception = perception
        self.logger = logger
        self._running = False
        self.fired: List[Dict[str, Any]] = []

    # ---- registration ------------------------------------------------------

    def add(self, rule: Rule) -> Rule:
        self.rules.append(rule)
        self.logger.info(f"Automation registered: {rule.describe()}")
        self._record("automation_registered", rule, detail=rule.describe())
        return rule

    def remove(self, rule_id: str) -> bool:
        before = len(self.rules)
        self.rules = [r for r in self.rules if r.id != rule_id]
        return len(self.rules) < before

    def get(self, rule_id: str) -> Optional[Rule]:
        return next((r for r in self.rules if r.id == rule_id), None)

    def enable(self, rule_id: str, enabled: bool = True) -> bool:
        rule = self.get(rule_id)
        if rule is None:
            return False
        rule.enabled = enabled
        if enabled:
            rule.consecutive_failures = 0
        return True

    # ---- world -------------------------------------------------------------

    async def world(self) -> Dict[str, Any]:
        """What the triggers and conditions get to see.

        Prefers the live perception runtime - its state is already current, so
        rules read the same world the planner does instead of each taking their
        own screenshot.
        """
        state: Dict[str, Any] = {"now": datetime.now()}
        if self.perception is None:
            return state

        try:
            if hasattr(self.perception, "world"):
                snapshot = self.perception.world
                state.update(snapshot.to_dict())
                state["active_window"] = (snapshot.screen.window_title
                                          if snapshot.screen else None)
            else:
                captured = await self.perception.capture()
                state["active_window"] = (
                    captured.active_window_title or captured.active_window
                )
        except Exception as e:
            self.logger.debug(f"perception unavailable: {e}")
        return state

    # ---- the loop ----------------------------------------------------------

    async def tick(self) -> List[Dict[str, Any]]:
        """One evaluation pass. Returns a record of everything that fired."""
        state = await self.world()
        results: List[Dict[str, Any]] = []

        for rule in list(self.rules):
            if not rule.enabled:
                continue

            try:
                event = await rule.trigger.poll(state)
            except Exception as e:
                self.logger.warning(f"trigger {rule.name} failed to poll: {e}")
                continue

            if event is None:
                continue
            if rule.in_cooldown(state["now"]):
                self.logger.debug(f"{rule.name} fired but is in cooldown")
                continue
            if rule.condition and not rule.condition.evaluate(state, event):
                self.logger.debug(f"{rule.name} fired but conditions did not hold")
                continue

            results.append(await self._fire(rule, event))

        return results

    async def _fire(self, rule: Rule, event: TriggerEvent) -> Dict[str, Any]:
        """Run a rule's action under the full permission boundary."""
        rule.last_fired = datetime.now()
        rule.fire_count += 1

        record: Dict[str, Any] = {
            "rule": rule.name,
            "rule_id": rule.id,
            "trigger": event.subject,
            "at": rule.last_fired.isoformat(),
        }

        # An automation must never bypass the stop everything else respects.
        if self.actions.estop.engaged:
            record.update(ok=False, outcome="refused: emergency stop engaged")
            self._record("automation_refused", rule, detail=record["outcome"])
            return record

        self.logger.info(f"Automation firing: {rule.name} ({event.subject})")
        self._record("automation_fired", rule, detail=event.subject)

        try:
            if rule.action.tool:
                result = await self.actions.run_tool(rule.action.tool, rule.action.args)
                record.update(
                    ok=result.ok,
                    outcome=result.summary(),
                    verified=None,
                )
                # A direct tool call still gets verified, like a planned step.
                verification = self.actions.verifier.verify(
                    rule.action.tool, rule.action.args, result
                )
                record["verified"] = (
                    f"{verification.outcome.value}: {verification.detail}"
                )
                if verification.contradicted:
                    record["ok"] = False
            else:
                task = await self.actions.execute(rule.action.request or rule.name)
                record.update(
                    ok=task.status.value == "succeeded",
                    outcome=f"{task.status.value}: {task.error or task.intent}",
                    task_id=task.id,
                )

        except Exception as e:
            self.logger.error(f"Automation {rule.name} failed: {e}")
            record.update(ok=False, outcome=f"{type(e).__name__}: {e}")

        self._settle(rule, record)
        self.fired.append(record)
        del self.fired[:-200]
        return record

    def _settle(self, rule: Rule, record: Dict[str, Any]) -> None:
        """Track failures and disable a rule that keeps failing."""
        if record.get("ok"):
            rule.consecutive_failures = 0
        else:
            rule.consecutive_failures += 1
            if rule.consecutive_failures >= rule.max_failures:
                rule.enabled = False
                self.logger.warning(
                    f"Automation {rule.name} disabled after "
                    f"{rule.consecutive_failures} consecutive failures"
                )
                record["disabled"] = True
                self._record(
                    "automation_disabled", rule, detail="too many consecutive failures"
                )

        self._record(
            "automation_result",
            rule,
            detail=str(record.get("outcome"))[:200],
            status="ok" if record.get("ok") else "failed",
        )

    def _record(
        self,
        event: str,
        rule: Rule,
        detail: Optional[str] = None,
        status: Optional[str] = None,
    ) -> None:
        """Audit + timeline, so unattended activity is never invisible."""
        try:
            self.actions.audit.record(
                event=event, tool=rule.action.tool, detail=detail, status=status
            )
        except Exception as e:
            self.logger.debug(f"audit failed: {e}")

        memory = getattr(self.actions, "memory", None)
        if memory is not None:
            try:
                memory.record_event(
                    kind="automation",
                    subject=f"{rule.name}: {event}",
                    detail=detail,
                    payload=rule.to_dict(),
                )
            except Exception as e:
                self.logger.debug(f"timeline failed: {e}")

    async def run(self, iterations: Optional[int] = None) -> None:
        """Poll continuously. `iterations` bounds it for tests."""
        self._running = True
        count = 0
        self.logger.info(
            f"Automation loop started with {len(self.rules)} rule(s), "
            f"polling every {self.poll_seconds}s"
        )
        try:
            while self._running:
                await self.tick()
                count += 1
                if iterations is not None and count >= iterations:
                    return
                await asyncio.sleep(self.poll_seconds)
        finally:
            self._running = False

    def stop(self) -> None:
        self._running = False

    def status(self) -> List[Dict[str, Any]]:
        return [rule.to_dict() for rule in self.rules]
