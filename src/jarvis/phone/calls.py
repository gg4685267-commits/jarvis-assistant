"""The call fast lane: voice to ringing phone, with nothing optional in between.

§28B's requirement is a path, not a feature: streaming transcript, minimal
intent match, in-memory context lookup, pre-resolved contact, persistent
bridge, native dial, verification. No model call, no application search, no
database reload, no new connection. This module is that path, and every stage
is timed because §28E asks for latency as a first-class metric rather than an
aspiration.

**The state machine is §28G's, exactly.** Ten stages forward, seven named
failures. It is written out as an enum rather than inferred from which fields
are set, because "where did this get to" is the question asked when something
goes wrong, and a machine that can only answer it by reconstruction answers it
differently each time.

**Verification is the whole point.** Dialling is one `am start`; knowing
whether a call actually started is telephony state, read back, twice. §11
forbids "Done" without that, and the awkward case - a device that will not
report call state at all - gets its own outcome (`UNVERIFIED`) and its own
sentence rather than being rounded to success. Rounding it to success is what
every assistant that says "calling Rahul" into a dead line is doing.

**Speaker and mute come after the call is active, never before.** §28C is
explicit and Android agrees: the audio route for a call that does not exist
yet is not a thing that can be set. The lane waits for OFFHOOK, then
configures, then reads back, and reports the exact limitation when the device
has no supported mechanism - which, over ADB, is the common case and is
documented in `audio.py`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from ..interaction.events import Direction, EventKind, InteractionEvent, Source
from ..interaction.resolver import ContextResolution, Decision
from .adb import CallState
from .bridge import CommandResult, FailureReason, PhoneBridge
from .protocol import CommandKind

logger = logging.getLogger("jarvis.phone.calls")

#: How long to wait for telephony to report the call leaving IDLE. A dial
#: intent that has not moved the state in this long has not worked - the
#: dialer may have shown a confirmation, or the SIM may be missing.
DIAL_TIMEOUT = 6.0
#: How long to wait for the call to go OFFHOOK (answered) before giving up on
#: configuring audio. A ringing call is a success; an unanswered one simply
#: never reaches the speaker/mute stages, and that is not a failure.
ANSWER_TIMEOUT = 45.0
#: Gap between telephony reads while waiting. Short enough to keep the
#: reported latency honest, long enough not to hammer a USB shell.
STATE_POLL = 0.12


class CallStage(str, Enum):
    """§28G, verbatim. Order is meaningful: `_ORDER` indexes it."""

    VOICE_RECEIVED = "voice_received"
    FAST_INTENT_MATCH = "fast_intent_match"
    CONTEXT_ENTITY_RESOLVED = "context_entity_resolved"
    CALL_COMMAND_DISPATCHED = "call_command_dispatched"
    OUTGOING_CALL_STARTED = "outgoing_call_started"
    ACTIVE_CALL_DETECTED = "active_call_detected"
    SPEAKERPHONE_ENABLED = "speakerphone_enabled"
    MICROPHONE_MUTED = "microphone_muted"
    FINAL_STATE_VERIFIED = "final_state_verified"
    COMPLETED = "completed"


_ORDER = {stage: index for index, stage in enumerate(CallStage)}


class CallOutcome(str, Enum):
    """How a call attempt ended. Six of these are not "failed"."""

    COMPLETED = "completed"
    #: Ringing, but never answered inside the window. Not a failure.
    RINGING = "ringing"
    #: Connected, but speaker/mute could not be applied or verified.
    CONNECTED_UNCONFIGURED = "connected_unconfigured"
    #: The dial went out and the device will not report call state.
    UNVERIFIED = "unverified"
    #: Resolution needs a word from the user before anything is dialled.
    NEEDS_CLARIFICATION = "needs_clarification"
    FAILED = "failed"


@dataclass
class StageRecord:
    """One stage, when it was reached, and how long it took to get there."""

    stage: CallStage
    at: float
    since_start_ms: float
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage.value,
            "at": self.at,
            "t_ms": round(self.since_start_ms, 2),
            "detail": self.detail,
        }


@dataclass
class CallAttempt:
    """Everything that happened, in order. §26's execution timeline as data."""

    request: str = ""
    name: Optional[str] = None
    number: Optional[str] = None
    started: float = field(default_factory=time.perf_counter)
    wall_started: float = field(default_factory=time.time)
    stages: List[StageRecord] = field(default_factory=list)
    outcome: CallOutcome = CallOutcome.FAILED
    failure: FailureReason = FailureReason.NONE
    detail: str = ""
    question: Optional[str] = None
    resolution: Optional[ContextResolution] = None
    speaker_verified: bool = False
    mute_verified: bool = False
    speaker_limitation: str = ""
    mute_limitation: str = ""
    final_call_state: CallState = CallState.UNKNOWN
    spans: Dict[str, float] = field(default_factory=dict)

    @property
    def stage(self) -> CallStage:
        return self.stages[-1].stage if self.stages else CallStage.VOICE_RECEIVED

    @property
    def reached(self) -> int:
        return _ORDER[self.stage]

    @property
    def total_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    @property
    def ok(self) -> bool:
        """Whether a call is actually happening. Not whether nothing went wrong."""
        return self.outcome in (
            CallOutcome.COMPLETED,
            CallOutcome.RINGING,
            CallOutcome.CONNECTED_UNCONFIGURED,
        )

    def mark(self, stage: CallStage, detail: str = "") -> StageRecord:
        record = StageRecord(
            stage=stage,
            at=time.time(),
            since_start_ms=(time.perf_counter() - self.started) * 1000,
            detail=detail,
        )
        self.stages.append(record)
        return record

    def span(self, name: str, ms: float) -> None:
        self.spans[name] = round(ms, 3)

    def timeline(self) -> List[str]:
        """§26's rendered timeline: wall clock, stage, elapsed."""
        out = []
        for record in self.stages:
            stamp = time.strftime("%H:%M:%S", time.localtime(record.at))
            millis = int((record.at % 1) * 1000)
            out.append(
                f"{stamp}.{millis:03d}  {record.stage.value:26s} "
                f"+{record.since_start_ms:7.1f}ms"
                + (f"  {record.detail}" if record.detail else "")
            )
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request": self.request,
            "name": self.name,
            "outcome": self.outcome.value,
            "failure": self.failure.value,
            "stage": self.stage.value,
            "detail": self.detail,
            "question": self.question,
            "total_ms": round(self.total_ms, 2),
            "spans": dict(self.spans),
            "speaker_verified": self.speaker_verified,
            "mute_verified": self.mute_verified,
            "speaker_limitation": self.speaker_limitation,
            "mute_limitation": self.mute_limitation,
            "final_call_state": self.final_call_state.value,
            "stages": [s.to_dict() for s in self.stages],
            "resolution": self.resolution.to_dict() if self.resolution else None,
        }


@dataclass
class CallProfile:
    """What to do once the call is up. §28C, made a setting rather than a guess."""

    #: §28H's demonstrated behaviour. Both default on because that is the
    #: experience the brief asks for; both are one config flag away from off,
    #: and neither is ever *claimed* without a verified readback.
    speaker: bool = True
    mute: bool = True
    #: Wait this long for someone to pick up before stopping at RINGING.
    answer_timeout: float = ANSWER_TIMEOUT
    dial_timeout: float = DIAL_TIMEOUT


class CallFastLane:
    """Resolve, dial, verify, configure, verify again, report."""

    def __init__(
        self,
        bridge: PhoneBridge,
        *,
        resolver=None,
        people=None,
        graph=None,
        latency=None,
        profile: Optional[CallProfile] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.bridge = bridge
        self.resolver = resolver
        self.people = people
        self.graph = graph if graph is not None else getattr(bridge, "graph", None)
        self.latency = latency
        self.profile = profile or CallProfile()
        self._sleep = sleep
        self.attempts: List[CallAttempt] = []

    # ---- entry points ------------------------------------------------------

    def call(
        self,
        request: str,
        *,
        name: Optional[str] = None,
        number: Optional[str] = None,
        profile: Optional[CallProfile] = None,
    ) -> CallAttempt:
        """Run the lane. `name`/`number` skip resolution when already known."""
        profile = profile or self.profile
        attempt = CallAttempt(request=request, name=name, number=number)
        self.attempts.append(attempt)
        if len(self.attempts) > 50:
            del self.attempts[:-50]

        attempt.mark(CallStage.VOICE_RECEIVED, request[:60])
        attempt.mark(CallStage.FAST_INTENT_MATCH, "CALL_CONTACT")

        if not self._resolve(attempt):
            return attempt

        # §22: a call is P0. Everything from here contends with the event
        # pump for the one shared shell, so the pump stands down until the
        # call's state is settled - a notification dump must never delay the
        # telephony read that decides whether to tell the user "connected".
        with self._priority():
            if not self._dispatch(attempt):
                return attempt
            if not self._verify_started(attempt, profile):
                return attempt

            self._await_active(attempt, profile)
            self._configure_audio(attempt, profile)
            self._finalise(attempt)
        return attempt

    def _priority(self):
        """The bridge's priority context, or a no-op for a bridge without one."""
        held = getattr(self.bridge, "priority", None)
        if held is None:  # pragma: no cover - a stub bridge in a test
            from contextlib import nullcontext

            return nullcontext()
        return held()

    async def call_async(self, request: str, **kwargs: Any) -> CallAttempt:
        """The same lane off the event loop, so a dial never blocks the runtime.

        ADB is blocking and there is no async adb. Running it inline would
        freeze the voice loop for the length of a USB round trip, which is the
        one thing §23 forbids.
        """
        import asyncio

        return await asyncio.to_thread(self.call, request, **kwargs)

    # ---- stages ------------------------------------------------------------

    def _resolve(self, attempt: CallAttempt) -> bool:
        """Stage 3. In-memory only: no database, no model, no network."""
        started = time.perf_counter()

        if attempt.number:
            attempt.mark(
                CallStage.CONTEXT_ENTITY_RESOLVED,
                f"{attempt.name or attempt.number} (given)",
            )
            attempt.span("entity_resolution", (time.perf_counter() - started) * 1000)
            return True

        if attempt.name and not attempt.number:
            attempt.number = self._number_for(attempt.name)
            if attempt.number:
                attempt.mark(
                    CallStage.CONTEXT_ENTITY_RESOLVED, f"{attempt.name} (contact book)"
                )
                attempt.span("entity_resolution", (time.perf_counter() - started) * 1000)
                return True
            attempt.outcome = CallOutcome.FAILED
            attempt.failure = FailureReason.CONTACT_UNRESOLVED
            attempt.detail = (
                f"I know who {attempt.name} is, but I don't have a number for them."
            )
            return False

        if self.resolver is None:
            attempt.outcome = CallOutcome.FAILED
            attempt.failure = FailureReason.CONTACT_UNRESOLVED
            attempt.detail = "no contextual resolver is attached"
            return False

        resolution = self.resolver.resolve(attempt.request, action="call")
        attempt.resolution = resolution
        attempt.span("context_lookup", (time.perf_counter() - started) * 1000)

        if resolution.decision in (Decision.ASK, Decision.DISAMBIGUATE, Decision.CONFIRM):
            attempt.outcome = CallOutcome.NEEDS_CLARIFICATION
            attempt.failure = FailureReason.CONTACT_UNRESOLVED
            attempt.question = resolution.question
            attempt.detail = resolution.reason
            attempt.name = resolution.name
            return False

        attempt.name = resolution.name
        attempt.number = (
            resolution.candidate.phone if resolution.candidate else None
        ) or self._number_for(resolution.name)

        if not attempt.number:
            attempt.outcome = CallOutcome.FAILED
            attempt.failure = FailureReason.CONTACT_UNRESOLVED
            attempt.detail = (
                f"I worked out you mean {attempt.name}, but I don't have a "
                "number for them."
            )
            return False

        attempt.mark(
            CallStage.CONTEXT_ENTITY_RESOLVED,
            f"{attempt.name} @ {resolution.confidence:.2f} "
            f"({resolution.candidate.age_seconds:.0f}s old)",
        )
        attempt.span("entity_resolution", (time.perf_counter() - started) * 1000)
        if self.latency is not None:
            try:
                self.latency.record("entity_resolution", attempt.spans["entity_resolution"])
            except Exception:
                pass
        return True

    def _dispatch(self, attempt: CallAttempt) -> bool:
        """Stage 4. One signed command down the already-open bridge."""
        started = time.perf_counter()
        result: CommandResult = self.bridge.dispatch(
            CommandKind.PLACE_CALL, number=attempt.number
        )
        elapsed = (time.perf_counter() - started) * 1000
        attempt.span("call_dispatch", elapsed)
        if self.latency is not None:
            try:
                self.latency.record("call_dispatch", elapsed)
            except Exception:
                pass

        if not result.ok:
            attempt.outcome = CallOutcome.FAILED
            attempt.failure = result.reason
            attempt.detail = result.detail
            return False

        attempt.mark(CallStage.CALL_COMMAND_DISPATCHED, f"{elapsed:.0f}ms")
        return True

    def _verify_started(self, attempt: CallAttempt, profile: CallProfile) -> bool:
        """Stage 5. Telephony must leave IDLE, or nothing actually happened."""
        started = time.perf_counter()
        state, known = self._wait_for_state(
            lambda s: s in (CallState.RINGING, CallState.OFFHOOK),
            profile.dial_timeout,
        )
        elapsed = (time.perf_counter() - started) * 1000
        attempt.span("call_state", elapsed)
        attempt.final_call_state = state

        if not known:
            # The device never reported a readable state. The dial intent was
            # delivered; whether it became a call is genuinely unknown, and
            # that is what gets reported.
            attempt.outcome = CallOutcome.UNVERIFIED
            attempt.failure = FailureReason.UNSUPPORTED
            attempt.detail = (
                "this phone does not report call state over adb, so the call "
                "could not be verified"
            )
            attempt.mark(CallStage.OUTGOING_CALL_STARTED, "UNVERIFIED")
            self._record_interaction(attempt, verified=False)
            return False

        if state not in (CallState.RINGING, CallState.OFFHOOK):
            attempt.outcome = CallOutcome.FAILED
            attempt.failure = FailureReason.CALL_FAILED
            attempt.detail = (
                f"the phone stayed {state.value} for {profile.dial_timeout:.0f}s "
                "after the dial - the call did not start"
            )
            return False

        attempt.mark(CallStage.OUTGOING_CALL_STARTED, f"{state.value} after {elapsed:.0f}ms")
        self._record_interaction(attempt, verified=True)
        return True

    def _await_active(self, attempt: CallAttempt, profile: CallProfile) -> bool:
        """Stage 6. Answered, or still ringing when the window closed."""
        if attempt.final_call_state is CallState.OFFHOOK:
            attempt.mark(CallStage.ACTIVE_CALL_DETECTED, "already off-hook")
            return True

        started = time.perf_counter()
        state, known = self._wait_for_state(
            lambda s: s is CallState.OFFHOOK, profile.answer_timeout
        )
        attempt.span("answer_wait", (time.perf_counter() - started) * 1000)
        attempt.final_call_state = state

        if known and state is CallState.OFFHOOK:
            attempt.mark(CallStage.ACTIVE_CALL_DETECTED)
            return True

        # Not answered. The call is real and ringing; the audio configuration
        # simply has nothing to attach to yet. This is not a failure and must
        # not be reported as one.
        attempt.outcome = CallOutcome.RINGING
        attempt.detail = (
            "ringing" if state is CallState.RINGING else f"call ended ({state.value})"
        )
        return False

    def _configure_audio(self, attempt: CallAttempt, profile: CallProfile) -> None:
        """Stages 7 and 8. Only ever reached with a live call."""
        if attempt.outcome is CallOutcome.RINGING:
            return

        if profile.speaker:
            started = time.perf_counter()
            result = self.bridge.dispatch(CommandKind.SET_SPEAKERPHONE, on=True)
            attempt.span("audio_route", (time.perf_counter() - started) * 1000)
            attempt.speaker_verified = result.ok
            if result.ok:
                attempt.mark(CallStage.SPEAKERPHONE_ENABLED, result.data.get("method", ""))
            else:
                attempt.speaker_limitation = (
                    result.data.get("limitation") or result.detail
                )

        if profile.mute:
            started = time.perf_counter()
            result = self.bridge.dispatch(CommandKind.SET_MIC_MUTE, muted=True)
            attempt.span("mute", (time.perf_counter() - started) * 1000)
            attempt.mute_verified = result.ok
            if result.ok:
                attempt.mark(CallStage.MICROPHONE_MUTED, result.data.get("method", ""))
            else:
                attempt.mute_limitation = result.data.get("limitation") or result.detail

    def _finalise(self, attempt: CallAttempt) -> None:
        """Stages 9 and 10. One last readback, then the verdict."""
        if attempt.outcome is CallOutcome.RINGING:
            return

        state = self.bridge.adb.call_state()
        attempt.final_call_state = state
        audio = self.bridge.adb.audio_state()

        attempt.mark(
            CallStage.FINAL_STATE_VERIFIED,
            f"call {state.value}, {audio.describe()}",
        )

        wanted_speaker = self.profile.speaker
        wanted_mute = self.profile.mute
        configured = (
            (attempt.speaker_verified or not wanted_speaker)
            and (attempt.mute_verified or not wanted_mute)
        )

        if state is CallState.OFFHOOK and configured:
            attempt.outcome = CallOutcome.COMPLETED
            attempt.mark(CallStage.COMPLETED)
        elif state is CallState.OFFHOOK:
            attempt.outcome = CallOutcome.CONNECTED_UNCONFIGURED
            attempt.failure = (
                FailureReason.SPEAKER_FAILED
                if wanted_speaker and not attempt.speaker_verified
                else FailureReason.MUTE_FAILED
            )
            attempt.detail = (
                attempt.speaker_limitation or attempt.mute_limitation
                or "the audio configuration could not be verified"
            )
        else:
            # It was off-hook a moment ago and is not now: the call ended
            # during configuration. Saying "connected" here would be false.
            attempt.outcome = CallOutcome.RINGING if state is CallState.RINGING else CallOutcome.FAILED
            attempt.failure = FailureReason.CALL_FAILED
            attempt.detail = f"the call is now {state.value}"

        if self.latency is not None:
            try:
                self.latency.record("total_call_command", attempt.total_ms)
            except Exception:
                pass

    # ---- helpers -----------------------------------------------------------

    def _wait_for_state(self, predicate, timeout: float):
        """Poll telephony until the predicate holds. Returns (state, known).

        `known` is False when *every* read came back UNKNOWN - which is the
        difference between "the call did not start" and "this device will not
        say", and the reason the caller can tell the truth about which.
        """
        deadline = time.perf_counter() + timeout
        last = CallState.UNKNOWN
        ever_known = False
        while True:
            state = self.bridge.adb.call_state()
            if state is not CallState.UNKNOWN:
                ever_known = True
                last = state
                if predicate(state):
                    return state, True
            if time.perf_counter() >= deadline:
                return last, ever_known
            self._sleep(STATE_POLL)

    def _number_for(self, name: Optional[str]) -> Optional[str]:
        if not name or self.people is None:
            return None
        try:
            resolution = self.people.resolve(name)
        except Exception:
            return None
        person = getattr(resolution, "person", None)
        if person is None or not getattr(resolution, "resolved", False):
            return None
        return getattr(person, "phone", None) or None

    def _record_interaction(self, attempt: CallAttempt, *, verified: bool) -> None:
        """A call JARVIS placed is itself an interaction worth remembering.

        Without this, "call him again" after a JARVIS-placed call would find
        nothing - the graph would only ever know about calls the *phone*
        reported, and the one JARVIS just made would be invisible to it.
        """
        if self.graph is None or not attempt.name:
            return
        try:
            self.graph.record(
                InteractionEvent(
                    kind=EventKind.CALL_STARTED,
                    source=Source.JARVIS,
                    entity=attempt.name,
                    direction=Direction.OUTGOING,
                    application="phone",
                    confidence=1.0 if verified else 0.6,
                    device=self.bridge.session.device_id,
                    meta={"number_known": bool(attempt.number), "verified": verified},
                )
            )
        except Exception as e:
            logger.debug(f"could not record call interaction: {e}")
        if self.resolver is not None:
            try:
                self.resolver.set_focus(attempt.name)
            except Exception:
                pass

    # ---- reporting ---------------------------------------------------------

    def say(self, attempt: CallAttempt) -> str:
        """The one sentence to speak. §11 and §28H, derived from evidence."""
        from ..speech.status import (
            bridge_offline,
            call_connected,
            call_failed,
            call_partially_configured,
            call_started,
            call_unverified,
            permission_blocked,
            which_one,
            who_to,
        )

        name = attempt.name or "them"

        if attempt.outcome is CallOutcome.NEEDS_CLARIFICATION:
            return attempt.question or who_to("call")
        if attempt.outcome is CallOutcome.UNVERIFIED:
            return call_unverified(name)
        if attempt.outcome is CallOutcome.RINGING:
            return call_started(name)
        if attempt.outcome is CallOutcome.CONNECTED_UNCONFIGURED:
            return call_partially_configured(
                name,
                speaker_ok=attempt.speaker_verified,
                mute_ok=attempt.mute_verified,
                limitation=attempt.detail,
            )
        if attempt.outcome is CallOutcome.COMPLETED:
            return call_connected(
                name,
                speaker=attempt.speaker_verified,
                muted=attempt.mute_verified,
            )

        if attempt.failure is FailureReason.PHONE_OFFLINE:
            return bridge_offline(attempt.detail)
        if attempt.failure is FailureReason.PERMISSION_BLOCKED:
            return permission_blocked("call")
        return call_failed(attempt.name, attempt.detail or "The phone reported an error.")

    def snapshot(self) -> Dict[str, Any]:
        last = self.attempts[-1] if self.attempts else None
        return {
            "attempts": len(self.attempts),
            "profile": {
                "speaker": self.profile.speaker,
                "mute": self.profile.mute,
            },
            "last": last.to_dict() if last else None,
        }
