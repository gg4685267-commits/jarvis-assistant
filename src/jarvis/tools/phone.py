"""Phone actions as ordinary tools, so nothing about them is special-cased.

A call could have been wired straight from the router to `CallFastLane`,
skipping the registry. It is not, and the reason is §35: the engine, the
permission gate, the verifier, the audit log and the task state machine are
already built and already correct. A capability that bypasses them is a
capability with none of those properties, and the first time something goes
wrong with it there is no record.

So `phone_call` is a `Tool`. It is dispatched by `ToolRunner`, gated by
`PermissionPolicy`, recorded by `AuditLog`, and its `observation` is what the
verifier reads. The fast lane runs *inside* it - the lane is the
implementation, not a parallel path.

**The one thing that is unusual**: `observation` is derived from verified
device state, never from "the command was sent". `ToolResult.success` with
`observation="calling Rahul"` would satisfy the verifier while the phone sat
idle. Every observation below names what was actually read back.

**Registration is conditional.** `tools/base.py` is explicit that a registered
tool whose dependency is absent is worse than a missing one, because the
planner builds a plan around it and discovers the truth mid-execution. These
tools need adb; `build_phone_tools` returns an empty tuple when adb is not
installed, so on a machine like this one the planner never sees them.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

from ..core.types import RiskLevel
from ..phone.adb import find_adb
from ..phone.bridge import FailureReason, PhoneBridge
from ..phone.calls import CallFastLane, CallOutcome, CallProfile
from ..phone.protocol import CommandKind
from .base import ExecutionStatus, Tool, ToolContext, ToolError, ToolResult

logger = logging.getLogger("jarvis.tool.phone")


class PhoneUnavailable(ToolError):
    """The phone bridge could not be reached. Carries the remedy."""


class _PhoneTool(Tool):
    """Shared plumbing: every phone tool holds a bridge and reports its state."""

    category = "phone"

    def __init__(self, bridge: PhoneBridge) -> None:
        super().__init__()
        self.bridge = bridge

    def _require_bridge(self) -> None:
        if not self.bridge.ensure_connected():
            raise PhoneUnavailable(self.bridge._offline_detail())


class PhoneCallTool(_PhoneTool):
    """Place a call and report the verified outcome."""

    name = "phone_call"
    description = (
        "Place a phone call on the paired Android device and verify it started. "
        "Give either a resolved contact name with a number, or a raw number. "
        "Optionally turns on speakerphone and mutes the microphone once the "
        "call is answered - both are verified against the device and reported "
        "honestly if the device does not support them."
    )
    parameters = {
        "type": "object",
        "properties": {
            "number": {"type": "string", "description": "Number to dial, E.164 preferred"},
            "name": {"type": "string", "description": "Who this is, for the report"},
            "request": {
                "type": "string",
                "description": "The original utterance, if the recipient needs resolving from context",
            },
            "speaker": {"type": "boolean", "description": "Enable speakerphone once connected"},
            "mute": {"type": "boolean", "description": "Mute the microphone once connected"},
        },
        "required": [],
    }
    #: Placing a call is attributable, costs money, and rings someone else's
    #: phone. HIGH is the right level regardless of the autonomy setting -
    #: `always_confirm` is what the setting controls, and it is decided in
    #: `build_phone_tools`, not here.
    risk = RiskLevel.HIGH
    capability = "place_call"
    category = "communication"
    timeout_seconds = 90.0

    def __init__(self, bridge: PhoneBridge, lane: CallFastLane, *, confirm: bool) -> None:
        super().__init__(bridge)
        self.lane = lane
        self.always_confirm = confirm

    def validate(self, args: Dict[str, Any]) -> Optional[str]:
        if not any(args.get(k) for k in ("number", "name", "request")):
            return "give a number, a name, or the original request to resolve from"
        return None

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        self._require_bridge()

        number = str(args.get("number") or "").strip() or None
        name = str(args.get("name") or "").strip() or None
        request = str(args.get("request") or "").strip() or (name or number or "call")

        profile = CallProfile(
            speaker=bool(args.get("speaker", self.lane.profile.speaker)),
            mute=bool(args.get("mute", self.lane.profile.mute)),
            answer_timeout=self.lane.profile.answer_timeout,
            dial_timeout=self.lane.profile.dial_timeout,
        )

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output={"number": number, "name": name, "dialled": False},
                observation=f"would call {name or number} - NOT dialled (dry run)",
            )

        attempt = await self.lane.call_async(
            request, name=name, number=number, profile=profile
        )
        payload = attempt.to_dict()
        payload["spoken"] = self.lane.say(attempt)

        if attempt.outcome is CallOutcome.NEEDS_CLARIFICATION:
            # Not a failure of the phone. The task is waiting on a word from
            # the user, and the verifier must not read this as a bad call.
            return ToolResult(
                tool=self.name,
                status=ExecutionStatus.FAILED,
                error=attempt.question or "who should I call?",
                observation="nothing was dialled; the recipient is ambiguous",
                output=payload,
                metadata={"needs_clarification": True, "question": attempt.question},
            )

        if not attempt.ok:
            status = (
                ExecutionStatus.DENIED
                if attempt.failure is FailureReason.PERMISSION_BLOCKED
                else ExecutionStatus.FAILED
            )
            return ToolResult(
                tool=self.name,
                status=status,
                error=attempt.detail or attempt.failure.value,
                observation=(
                    f"the phone is {attempt.final_call_state.value}; "
                    f"no call to {attempt.name or number} is in progress"
                ),
                output=payload,
            )

        # Verified. The observation states only what was read back from the
        # device - call state, and each audio flag that was actually confirmed.
        parts = [f"call state {attempt.final_call_state.value}"]
        if attempt.speaker_verified:
            parts.append("speakerphone on (verified)")
        elif profile.speaker:
            parts.append("speakerphone NOT verified")
        if attempt.mute_verified:
            parts.append("mic muted (verified)")
        elif profile.mute:
            parts.append("mic mute NOT verified")

        return ToolResult.success(
            self.name,
            output=payload,
            observation=f"{attempt.name or number}: " + ", ".join(parts),
            outcome=attempt.outcome.value,
            total_ms=round(attempt.total_ms, 1),
        )


class PhoneEndCallTool(_PhoneTool):
    """Hang up, and confirm the line actually went idle."""

    name = "phone_end_call"
    description = "End the call in progress on the paired Android device."
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = RiskLevel.MEDIUM
    capability = "place_call"
    category = "communication"

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        self._require_bridge()
        from ..phone.adb import CallState

        before = self.bridge.adb.call_state()
        if before is CallState.IDLE:
            return ToolResult.success(
                self.name, output={"was": "idle"}, observation="no call was in progress"
            )

        result = self.bridge.dispatch(CommandKind.END_CALL)
        if not result.ok:
            raise ToolError(result.detail or "the phone refused to end the call")

        await asyncio.sleep(0.3)
        after = self.bridge.adb.call_state()
        if after is CallState.IDLE:
            return ToolResult.success(
                self.name,
                output={"was": before.value, "now": after.value},
                observation="call ended; the line is idle",
            )
        return ToolResult(
            tool=self.name,
            status=ExecutionStatus.FAILED,
            error=f"the phone still reports {after.value} after hanging up",
            observation=f"call state {after.value}",
            output={"was": before.value, "now": after.value},
        )


class PhoneStatusTool(_PhoneTool):
    """Read the phone's state. The §29 diagnostics chain, on demand."""

    name = "phone_status"
    description = (
        "Report whether the phone is connected, what the call state is, "
        "whether speakerphone and microphone mute are on, and what is broken "
        "if anything is."
    )
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = RiskLevel.SAFE
    read_only = True

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        report = await asyncio.to_thread(self.bridge.health)
        from ..speech.status import diagnostics_line

        payload = report.to_dict()
        payload["bridge"] = self.bridge.snapshot()
        if report.healthy:
            state = self.bridge.adb.call_state()
            audio = self.bridge.adb.audio_state()
            payload["call_state"] = state.value
            payload["audio"] = audio.describe()
            observation = f"phone connected; call {state.value}; {audio.describe()}"
        else:
            observation = "; ".join(report.checks[-2:]) or "phone not reachable"

        payload["spoken"] = diagnostics_line(report)
        return ToolResult.success(self.name, output=payload, observation=observation)


class PhoneNotificationsTool(_PhoneTool):
    """List what is on the phone's notification shade, classified."""

    name = "phone_notifications"
    description = (
        "List current notifications on the paired phone with sender, app and "
        "priority. Message bodies are summarised, not quoted, unless previews "
        "are explicitly enabled."
    )
    parameters = {
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "description": "How many to return (default 10)"},
            "min_priority": {
                "type": "string",
                "description": "One of urgent, important, normal, low_priority, spam_like",
            },
        },
        "required": [],
    }
    risk = RiskLevel.LOW
    read_only = True

    def __init__(self, bridge: PhoneBridge, pipeline) -> None:
        super().__init__(bridge)
        self.pipeline = pipeline

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        self._require_bridge()
        from ..notifications.classifier import Priority, at_least
        from ..notifications.parser import parse

        limit = int(args.get("limit") or 10)
        floor_name = str(args.get("min_priority") or "").strip().lower()
        try:
            floor = Priority(floor_name) if floor_name else None
        except ValueError:
            return ToolResult.failure(
                self.name, f"{floor_name!r} is not a priority level"
            )

        raw = await asyncio.to_thread(self.bridge.adb.notifications)
        rows: List[Dict[str, Any]] = []
        for record in raw:
            note = parse(record, allow_preview=self.pipeline.allow_preview)
            verdict = self.pipeline.classifier.classify(note)
            if floor is not None and not at_least(verdict.priority, floor):
                continue
            rows.append(
                {
                    "app": note.app,
                    "sender": note.sender,
                    "conversation": note.conversation,
                    "category": note.category.value,
                    "priority": verdict.priority.value,
                    "summary": note.preview,
                    "redacted": note.redacted,
                    "reasons": verdict.reasons,
                }
            )
            if len(rows) >= limit:
                break

        return ToolResult.success(
            self.name,
            output={"count": len(rows), "notifications": rows},
            observation=(
                f"{len(rows)} notification(s) on the phone"
                if rows else "nothing on the notification shade"
            ),
        )


def build_phone_tools(
    bridge: Optional[PhoneBridge] = None,
    *,
    lane: Optional[CallFastLane] = None,
    pipeline=None,
    confirm_calls: bool = False,
    require_adb: bool = True,
) -> Tuple[Tool, ...]:
    """The phone tools, or nothing at all when no phone leg is possible.

    `require_adb` exists for the tests, which drive a fake device through an
    injected client and must not be gated on the host having Android tooling.
    In every other caller it stays True, so the planner is never offered a
    tool that cannot run - the rule `tools/base.py` states and the reason
    `whatsapp_send` is still unregistered.
    """
    if require_adb and find_adb() is None:
        logger.info("adb not installed; phone tools not registered")
        return ()

    if bridge is None:
        bridge = PhoneBridge()
    if lane is None:
        lane = CallFastLane(bridge)
    if pipeline is None:
        from ..notifications.pipeline import NotificationPipeline

        pipeline = NotificationPipeline()

    return (
        PhoneCallTool(bridge, lane, confirm=confirm_calls),
        PhoneEndCallTool(bridge),
        PhoneStatusTool(bridge),
        PhoneNotificationsTool(bridge, pipeline),
    )
