"""Multi-step task execution with observation, verification, and recovery.

The loop per step is:

    execute -> observe -> verify -> (retry | stop) -> next

Two rules keep this honest:

1. A step is only SUCCEEDED if verification did not contradict it.
2. Retries only happen when retrying is safe. An action that may have partially
   happened, or that needed approval, is never silently repeated.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from ..permissions.audit import AuditLog
from ..tools.base import ExecutionStatus, ToolContext, ToolResult
from ..tools.runner import ToolRunner
from ..verification.verifier import Verifier, VerificationOutcome
from .recovery import RecoveryPlanner
from .references import (
    referenced_steps,
    resolve as resolve_references,
)
from .task import Step, StepStatus, Task, TaskStatus

logger = logging.getLogger("jarvis.tasks.engine")

#: Failures worth retrying: transient, and the action did not take effect.
RETRYABLE = frozenset({ExecutionStatus.TIMEOUT, ExecutionStatus.FAILED})

#: Tools that must never be retried automatically, because a "failure" may
#: still have changed something.
NEVER_RETRY = frozenset(
    {"delete_file", "move_file", "run_powershell", "browser_download", "close_application"}
)


class TaskEngine:
    """Runs a planned task to completion, or stops and explains why."""

    def __init__(
        self,
        runner: ToolRunner,
        verifier: Optional[Verifier] = None,
        audit: Optional[AuditLog] = None,
        max_retries: int = 2,
        bus=None,
        memory=None,
        store=None,
        metrics=None,
        planner=None,
        max_parallel: int = 4,
    ):
        self.runner = runner
        self.verifier = verifier or Verifier()
        self.audit = audit
        self.max_retries = max_retries
        self.tasks: Dict[str, Task] = {}
        self.logger = logger
        #: Optional wiring. Each is independently absent-safe: the engine's
        #: correctness never depends on telemetry being present.
        self.bus = bus
        self.memory = memory
        self.store = store
        self.metrics = metrics
        #: Used only to replan the remainder after a mid-task correction.
        self.planner = planner
        #: Bounded concurrency for independent reads. Unbounded fan-out would
        #: trade a slow task for an unresponsive machine.
        self.max_parallel = max(1, max_parallel)
        self.context: Optional[Dict[str, Any]] = None
        #: Destructive tools are never auto-repaired, for the same reason they
        #: are never auto-retried: the failure may have partially applied.
        self.recovery = (
            RecoveryPlanner(runner.registry, never_repair=NEVER_RETRY)
            if getattr(runner, "registry", None) is not None
            else None
        )

    # ---- telemetry ---------------------------------------------------------

    async def _emit(self, event_type, payload: Dict[str, Any], task: Task, severity=None) -> None:
        """Publish to the bus. A telemetry failure never fails a task."""
        if self.bus is None:
            return
        try:
            from ..events.bus import Severity

            await self.bus.emit(
                event_type,
                payload,
                source="task_engine",
                severity=severity or Severity.INFO,
                task_id=task.id,
            )
        except Exception as e:
            self.logger.debug(f"event emit failed: {e}")

    def _snapshot(self, task: Task) -> None:
        if self.store is None:
            return
        try:
            self.store.save(task, self.context)
        except Exception as e:
            self.logger.debug(f"task snapshot failed: {e}")

    def get(self, task_id: str) -> Optional[Task]:
        return self.tasks.get(task_id)

    def active(self) -> List[Task]:
        return [t for t in self.tasks.values() if not t.is_terminal]

    def cancel(self, task_id: str) -> bool:
        task = self.tasks.get(task_id)
        if task is None or task.is_terminal:
            return False
        task.cancel()
        self.logger.warning(f"Task {task_id} cancellation requested")
        return True

    def cancel_all(self) -> int:
        running = self.active()
        for task in running:
            task.cancel()
        return len(running)

    async def run(self, task: Task) -> Task:
        """Execute every step, stopping at the first unrecoverable failure."""
        from ..events.bus import EventType, Severity

        self.tasks[task.id] = task
        task.start()
        self._audit("task_started", task, detail=task.request)
        self._snapshot(task)
        await self._emit(
            EventType.TASK_STARTED,
            {"request": task.request, "intent": task.intent, "steps": len(task.steps)},
            task,
        )

        try:
            # Indexed rather than iterated: steering replaces the tail of
            # task.steps, and a `for` loop would keep walking the list it
            # started with, silently executing the plan the user just changed.
            position = 0
            while position < len(task.steps):
                if task.cancelled:
                    self._mark_remaining_skipped(task)
                    task.mark_cancelled()
                    self._audit("task_cancelled", task)
                    return await self._finish(task, EventType.TASK_CANCELLED)

                # Corrections land between steps, never mid-action: half a
                # click cannot be re-aimed, and a step that already ran is
                # history rather than something to reconsider.
                if task.pending_steer:
                    await self._apply_steer(task)
                    continue

                batch = self._independent_run(task, position)
                if len(batch) > 1:
                    position += len(batch)
                    await self._run_parallel(task, batch)
                    step = next(
                        (s for s in batch if s.status != StepStatus.SUCCEEDED), batch[-1]
                    )
                else:
                    step = task.steps[position]
                    position += 1
                    await self._run_step(task, step)

                if step.status != StepStatus.SUCCEEDED:
                    self._mark_remaining_skipped(task)
                    reason = (
                        "cancelled"
                        if task.cancelled
                        else f"step {step.index + 1} ({step.tool}) {step.status.value}"
                    )
                    if task.cancelled:
                        task.mark_cancelled()
                        self._audit("task_cancelled", task)
                        return await self._finish(task, EventType.TASK_CANCELLED)

                    detail = step.result.error if step.result else None
                    task.fail(f"{reason}: {detail}" if detail else reason)
                    self._audit("task_failed", task, detail=task.error)
                    return await self._finish(
                        task, EventType.TASK_FAILED, Severity.ERROR
                    )

            task.succeed()
            self._audit("task_succeeded", task)
            return await self._finish(task, EventType.TASK_COMPLETED)

        except asyncio.CancelledError:
            self._mark_remaining_skipped(task)
            task.mark_cancelled()
            self._audit("task_cancelled", task)
            await self._finish(task, EventType.TASK_CANCELLED)
            raise
        except Exception as e:
            self.logger.exception(f"Task {task.id} crashed")
            task.fail(f"{type(e).__name__}: {e}")
            self._audit("task_failed", task, detail=task.error)
            return await self._finish(task, EventType.TASK_FAILED, Severity.ERROR)

    async def _finish(self, task: Task, event_type, severity=None) -> Task:
        """Single exit path: persist, record to memory, emit, measure."""
        self._snapshot(task)

        await self._emit(
            event_type,
            {
                "request": task.request,
                "status": task.status.value,
                "error": task.error,
                "steps_succeeded": sum(1 for s in task.steps if s.ok),
                "steps_total": len(task.steps),
                "duration_ms": task.duration_ms,
            },
            task,
            severity,
        )

        if self.metrics is not None:
            try:
                self.metrics.record_task(task)
            except Exception as e:
                self.logger.debug(f"metrics failed: {e}")

        if self.memory is not None:
            try:
                await self.memory.record_task(task, self.context)
                from ..events.bus import EventType as _ET

                await self._emit(
                    _ET.MEMORY_UPDATED,
                    {"task_id": task.id, "kind": "task"},
                    task,
                )
            except Exception as e:
                self.logger.warning(f"memory record failed: {e}")

        return task

    async def _run_step(self, task: Task, step: Step) -> None:
        from ..events.bus import EventType, Severity

        ctx = ToolContext(task_id=task.id, cancel_event=task.cancel_event)

        for attempt in range(1, self.max_retries + 2):
            if task.cancelled:
                step.status = StepStatus.SKIPPED
                return

            step.status = StepStatus.RUNNING
            step.attempts = attempt
            self._snapshot(task)

            await self._emit(
                EventType.TOOL_STARTED,
                {
                    "tool": step.tool,
                    "step": step.index + 1,
                    "intent": step.intent,
                    "attempt": attempt,
                },
                task,
            )

            # References to earlier steps are resolved now rather than at plan
            # time: only now does the referenced result exist. Resolving here
            # also means a retry re-reads the latest value instead of reusing a
            # stale substitution from the failed attempt.
            step.args, unresolved = resolve_references(step.args, task.steps)
            if unresolved is not None:
                self.logger.warning(f"step {step.index + 1}: {unresolved}")
                step.result = ToolResult.failure(step.tool, unresolved)
                step.status = StepStatus.FAILED
                await self._recover(task, step, ctx)
                return

            result = await self.runner.execute(step.tool, step.args, ctx)
            step.result = result

            await self._emit(
                EventType.TOOL_COMPLETED if result.ok else EventType.TOOL_FAILED,
                {
                    "tool": step.tool,
                    "step": step.index + 1,
                    "status": result.status.value,
                    "observation": result.observation,
                    "error": result.error,
                    "duration_ms": result.duration_ms,
                },
                task,
                None if result.ok else Severity.WARNING,
            )

            if self.metrics is not None:
                try:
                    self.metrics.record_tool(step.tool, result)
                except Exception as e:
                    self.logger.debug(f"metrics failed: {e}")

            if result.status == ExecutionStatus.CANCELLED or task.cancelled:
                step.status = StepStatus.SKIPPED
                return

            if result.status == ExecutionStatus.DENIED:
                step.status = StepStatus.DENIED
                step.verification = "not attempted - you declined"
                return

            if result.status == ExecutionStatus.BLOCKED:
                step.status = StepStatus.FAILED
                step.verification = "refused by policy"
                return

            if result.ok:
                verification = self.verifier.verify(step.tool, step.args, result)
                step.verification = f"{verification.outcome.value}: {verification.detail}"

                await self._emit(
                    EventType.VERIFICATION_RESULT,
                    {
                        "tool": step.tool,
                        "step": step.index + 1,
                        "outcome": verification.outcome.value,
                        "detail": verification.detail,
                        "expectation": step.expectation,
                    },
                    task,
                    Severity.WARNING if verification.contradicted else None,
                )

                if self.metrics is not None:
                    try:
                        self.metrics.record_verification(step.tool, verification)
                    except Exception as e:
                        self.logger.debug(f"metrics failed: {e}")

                if verification.contradicted:
                    # The tool claimed success but reality disagrees. Treat it
                    # as a failure rather than believing the tool.
                    self.logger.warning(
                        f"{step.tool} claimed success but {verification.detail}"
                    )
                    step.status = StepStatus.FAILED
                    if not self._can_retry(step, attempt, contradicted=True):
                        if await self._recover(task, step, ctx, verification):
                            return
                        return
                    await asyncio.sleep(min(0.5 * attempt, 2.0))
                    self.logger.info(
                        f"Re-running step {step.index + 1} ({step.tool}); "
                        f"verification contradicted attempt {attempt}"
                    )
                    continue

                step.status = StepStatus.SUCCEEDED
                return

            step.status = StepStatus.FAILED
            if not self._can_retry(step, attempt):
                await self._recover(task, step, ctx)
                return

            await asyncio.sleep(min(0.5 * attempt, 2.0))
            self.logger.info(
                f"Retrying step {step.index + 1} ({step.tool}), attempt {attempt + 1}"
            )

    def _independent_run(self, task: Task, start: int) -> List[Step]:
        """The run of consecutive steps that can safely go at once.

        Safety here is deliberately narrow. Two reads cannot interfere, so they
        may overlap. Anything that writes stays strictly ordered, because the
        ordering *is* the plan: `create_file` then `read_file` means something
        that `read_file` alongside `create_file` does not.

        A run is also cut when two reads touch the same target, since "read the
        file I am also reading" is fine but "read it before and after" is a
        sequence someone intended.
        """
        batch: List[Step] = []
        seen_targets: set = set()

        for step in task.steps[start : start + self.max_parallel]:
            tool = self.runner.registry.get_tool(step.tool)
            if tool is None or not getattr(tool, "read_only", False):
                break

            # A step that reads an earlier step's output is only independent of
            # the steps that already finished. Referencing anything from this
            # batch onwards would race its own input, so the batch stops here.
            if any(number > start for number in referenced_steps(step.args)):
                break

            target = self._target_of(step)
            if target and target in seen_targets:
                break
            if target:
                seen_targets.add(target)
            batch.append(step)

        return batch

    @staticmethod
    def _target_of(step: Step) -> Optional[str]:
        """What a step reads, when it names one thing."""
        for key in ("path", "source", "directory", "window", "url"):
            value = step.args.get(key)
            if isinstance(value, str) and value:
                return f"{key}:{value.lower()}"
        return None

    async def _run_parallel(self, task: Task, batch: List[Step]) -> None:
        """Run independent read-only steps together, bounded and cancellable."""
        from ..events.bus import EventType

        task.status = TaskStatus.WAITING_FOR_TOOL
        self.logger.info(
            f"Running {len(batch)} independent step(s) concurrently: "
            f"{[s.tool for s in batch]}"
        )
        await self._emit(
            EventType.TOOL_STARTED,
            {"concurrent": [s.tool for s in batch], "steps": len(batch)},
            task,
        )

        limit = asyncio.Semaphore(self.max_parallel)

        async def _one(step: Step) -> None:
            async with limit:
                await self._run_step(task, step)

        try:
            await asyncio.gather(*(_one(step) for step in batch))
        except asyncio.CancelledError:
            for step in batch:
                if step.status == StepStatus.RUNNING:
                    step.status = StepStatus.SKIPPED
            raise
        finally:
            if task.status is TaskStatus.WAITING_FOR_TOOL:
                task.status = TaskStatus.RUNNING

    async def _apply_steer(self, task: Task) -> None:
        """Fold a mid-task correction in without discarding finished work.

        The naive response to "actually, only this week's files" is to start
        over. That throws away real actions - a file already written, a page
        already opened - and often repeats side effects. Instead the correction
        becomes a constraint, completed steps stay completed, and only the
        unstarted remainder is replanned.

        Replanning needs the planner. Without one the constraint is still
        recorded, so the task carries the user's intent even if it cannot act
        on it, and the record says so honestly.
        """
        instruction = task.pending_steer
        task.pending_steer = None
        if not instruction:
            return

        # A steer can arrive by any route - the public API, a voice command, or
        # a direct field write. Make sure it is on the record either way, so
        # the task history never shows a constraint that appeared from nowhere.
        if task.steering and task.steering[-1].outcome == "pending":
            record = task.steering[-1]
        else:
            from .task import Steer

            record = Steer(
                instruction=instruction,
                applied_at_step=len(task.completed_work),
            )
            task.steering.append(record)

        previous_status, task.status = task.status, TaskStatus.STEERED
        task.constraints.append(instruction)
        done, remaining = task.completed_work, task.remaining

        self.logger.info(
            f"Steering {task.id}: {instruction!r} "
            f"({len(done)} step(s) kept, {len(remaining)} to replan)"
        )
        self._audit("task_steered", task, detail=instruction)

        replanned = 0
        if self.planner is not None and remaining:
            try:
                _, fresh = await self.planner.plan(
                    f"{instruction}\n\nContinue this task.", task.brief()
                )
                # Renumber onto the end of the work already done, so indices
                # stay meaningful and the verifier keeps its ordering.
                offset = len(task.steps) - len(remaining)
                for position, step in enumerate(fresh):
                    step.index = offset + position
                task.steps = task.steps[:offset] + fresh
                replanned = len(fresh)
            except Exception as e:
                self.logger.warning(f"could not replan after steering: {e}")
                if record:
                    record.outcome = f"constraint recorded; replan failed ({e})"

        if record and record.outcome == "pending":
            record.outcome = (
                f"kept {len(done)} step(s), replanned {replanned}"
                if replanned
                else f"kept {len(done)} step(s); constraint recorded"
            )

        task.status = previous_status
        self._snapshot(task)

        from ..events.bus import EventType

        await self._emit(
            EventType.TASK_STEERED,
            {
                "instruction": instruction,
                "kept_steps": len(done),
                "replanned_steps": replanned,
                "constraints": list(task.constraints),
                "outcome": record.outcome if record else "",
            },
            task,
        )

    async def _recover(self, task: Task, step: Step, ctx, verification=None) -> bool:
        """Diagnose a failed step and try one alternative route to the goal.

        Bounded to a single recovery attempt per step: an assistant that keeps
        inventing new approaches to an action you did not watch is worse than
        one that stops and explains. Repair steps run through the same runner,
        so nothing here escapes the permission gate.
        """
        if self.recovery is None or step.recovered:
            return False

        step.recovered = True
        diagnosis = self.recovery.diagnose(step, step.result, verification)
        step.diagnosis = diagnosis.describe()
        self.logger.info(f"Step {step.index + 1} diagnosis - {step.diagnosis}")
        self._audit("step_diagnosed", task, detail=f"{step.tool}: {step.diagnosis}")

        from ..events.bus import EventType, Severity

        await self._emit(
            EventType.SYSTEM_ALERT,
            {"stage": "recovery", "tool": step.tool, "kind": diagnosis.kind.value,
             "reason": diagnosis.reason, "actionable": diagnosis.actionable},
            task, Severity.WARNING,
        )

        if not diagnosis.actionable:
            return False

        args = diagnosis.corrected_args
        for repair in diagnosis.repair:
            outcome = await self.runner.execute(repair["tool"], repair["args"], ctx)
            step.repairs.append(
                {"tool": repair["tool"], "ok": outcome.ok,
                 "observation": outcome.observation or outcome.error}
            )
            args = self.recovery.adopt(step, repair, outcome) or args

        if not diagnosis.retry_original or args is None:
            return False

        self.logger.info(f"Retrying {step.tool} with a repaired approach")
        step.args, step.attempts = args, step.attempts + 1
        result = await self.runner.execute(step.tool, step.args, ctx)
        step.result = result

        if not result.ok:
            step.status = StepStatus.FAILED
            return False

        recheck = self.verifier.verify(step.tool, step.args, result)
        step.verification = f"{recheck.outcome.value}: {recheck.detail} (after recovery)"
        if self.metrics is not None:
            self.metrics.record_verification(step.tool, recheck)
            self.metrics.record_recovery(success=not recheck.contradicted)

        step.status = (
            StepStatus.FAILED if recheck.contradicted else StepStatus.SUCCEEDED
        )
        await self._emit(
            EventType.VERIFICATION_RESULT,
            {"tool": step.tool, "step": step.index + 1, "outcome": recheck.outcome.value,
             "detail": recheck.detail, "after_recovery": True}, task,
        )
        return step.status == StepStatus.SUCCEEDED

    def _can_retry(self, step: Step, attempt: int, *, contradicted: bool = False) -> bool:
        if attempt > self.max_retries:
            return False
        if step.tool in NEVER_RETRY:
            self.logger.info(f"Not retrying {step.tool}; it may have taken effect")
            return False
        # A contradicted step is retryable by definition: the tool returned
        # SUCCESS, so the result status says nothing about whether the world
        # actually changed. Judging it by `result.status` would refuse every
        # retry the verification loop exists to trigger.
        if contradicted:
            return True
        if step.result and step.result.status not in RETRYABLE:
            return False
        return True

    @staticmethod
    def _mark_remaining_skipped(task: Task) -> None:
        for step in task.steps:
            if step.status == StepStatus.PENDING:
                step.status = StepStatus.SKIPPED

    def _audit(self, event: str, task: Task, detail: Optional[str] = None) -> None:
        if self.audit is None:
            return
        self.audit.record(
            event=event,
            task_id=task.id,
            status=task.status.value,
            detail=detail,
            duration_ms=task.duration_ms,
        )
