"""The persistent PC-side half of the phone bridge.

§7 asks for two channels over one connection: events coming up, commands going
down, neither waiting on the other. §8 is emphatic that a connection must not
be created per command. Both are honoured here by keeping the ADB transport
alive - a persistent `adb shell` for commands, a background pump for events -
and never opening anything per request.

**Every command is signed even though the transport is local.** Over USB that
buys little on its own. It buys everything the moment the transport becomes a
WebSocket on the LAN, and a security model retrofitted after the fact is a
security model with a gap in it. The envelope also gives the audit log one
shape to record, so "what did JARVIS tell my phone to do" has a single answer.

**Failure is a state, not an exception.** §11 distinguishes eight outcomes and
§21 lists fourteen ways the phone leg can break. A bridge that raises on all
of them collapses that distinction into a traceback. So `dispatch` always
returns a `CommandResult` carrying which wall was hit, and `state` carries
whether the bridge is connected, degraded, unauthorised or simply absent -
because "your phone is not plugged in" and "your phone refused this computer's
key" have different remedies and the user needs the right one.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from ..interaction.events import Direction, EventKind as GraphEventKind
from ..interaction.events import InteractionEvent, Source
from .adb import AdbClient, AudioState, CallState, RawNotification
from .audio import AudioControl, AudioOutcome
from .protocol import (
    Authenticator,
    CommandKind,
    Envelope,
    MUTATING_COMMANDS,
    ProtocolError,
    Session,
    pair,
)

logger = logging.getLogger("jarvis.phone.bridge")

#: Reconnect backoff, in seconds. Capped rather than unbounded: a phone that
#: comes back after ten minutes should be noticed within seconds, not after
#: another ten. §21's "retry, refresh, restart, report" ladder in one list.
BACKOFF = (0.5, 1.0, 2.0, 5.0, 10.0, 15.0)

#: How often the event pump looks for new device state. Adaptive: fast while
#: something is happening (a call in progress, a notification burst), slow
#: when idle. §8 forbids a fixed 5-second poll and this is why - a fixed
#: interval is either too slow during a call or wasteful the rest of the time.
POLL_ACTIVE = 0.25
POLL_IDLE = 2.0
#: After this long with nothing happening, drop to the idle interval.
CALM_AFTER = 10.0

#: How long `ensure_connected` trusts a previous successful probe.
#:
#: It cannot be zero: re-running `adb devices` before every command is a
#: process spawn per dispatch, which is most of the fast lane's budget spent
#: on a question whose answer changes about once an hour.
#:
#: It cannot be infinite either, which is what it was first - a phone
#: unplugged mid-session stayed "connected" until some later command failed,
#: so the first thing the user heard was a call failure rather than "the phone
#: isn't connected". A short TTL gets both: O(1) on the hot path, and the
#: truth within a couple of seconds.
CONNECTION_TTL = 2.0


class BridgeState(str, Enum):
    """Where the bridge is. Each value has a distinct remedy."""

    ABSENT = "absent"              # adb is not installed
    DISCONNECTED = "disconnected"  # adb is here, no device
    UNAUTHORIZED = "unauthorized"  # device attached, key not accepted
    CONNECTING = "connecting"
    CONNECTED = "connected"
    DEGRADED = "degraded"          # connected, but something is not working


class FailureReason(str, Enum):
    """§28G's failure states, plus the bridge-level ones from §21."""

    NONE = "none"
    PHONE_OFFLINE = "phone_offline"
    BRIDGE_TIMEOUT = "bridge_timeout"
    PERMISSION_BLOCKED = "permission_blocked"
    CONTACT_UNRESOLVED = "contact_unresolved"
    CALL_FAILED = "call_failed"
    SPEAKER_FAILED = "speaker_failed"
    MUTE_FAILED = "mute_failed"
    UNSUPPORTED = "unsupported"
    UNAUTHENTICATED = "unauthenticated"
    BAD_REQUEST = "bad_request"


@dataclass
class CommandResult:
    """One dispatched command's real outcome."""

    ok: bool
    kind: CommandKind
    reason: FailureReason = FailureReason.NONE
    detail: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    envelope_id: str = ""

    def describe(self) -> str:
        if self.ok:
            return f"{self.kind.value} ok in {self.duration_ms:.0f}ms"
        return f"{self.kind.value} failed ({self.reason.value}): {self.detail}"


@dataclass
class Diagnostics:
    """§29's startup chain, as data rather than printed text."""

    adb_present: bool = False
    device_attached: bool = False
    device_authorized: bool = False
    shell_responsive: bool = False
    telephony_readable: bool = False
    audio_readable: bool = False
    notifications_readable: bool = False
    call_permission: bool = False
    whatsapp_visible: bool = False
    device: Dict[str, str] = field(default_factory=dict)
    checks: List[str] = field(default_factory=list)
    remedy: str = ""

    @property
    def healthy(self) -> bool:
        return (
            self.adb_present
            and self.device_attached
            and self.device_authorized
            and self.shell_responsive
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "adb_present": self.adb_present,
            "device_attached": self.device_attached,
            "device_authorized": self.device_authorized,
            "shell_responsive": self.shell_responsive,
            "telephony_readable": self.telephony_readable,
            "audio_readable": self.audio_readable,
            "notifications_readable": self.notifications_readable,
            "call_permission": self.call_permission,
            "whatsapp_visible": self.whatsapp_visible,
            "device": dict(self.device),
            "checks": list(self.checks),
            "remedy": self.remedy,
            "healthy": self.healthy,
        }


class PhoneBridge:
    """A live, authenticated association with one Android phone."""

    def __init__(
        self,
        adb: Optional[AdbClient] = None,
        *,
        graph=None,
        bus=None,
        audit=None,
        latency=None,
        notifications=None,
        session: Optional[Session] = None,
        device_id: str = "android-primary",
        allow_ui_automation: bool = True,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.adb = adb if adb is not None else AdbClient()
        self.audio = AudioControl(self.adb, allow_ui_automation=allow_ui_automation)
        self.graph = graph
        self.bus = bus
        self.audit = audit
        self.latency = latency
        #: A `NotificationPipeline`, when one is attached. Kept optional so the
        #: bridge is usable (and testable) without the classifier.
        self.notifications = notifications
        self._clock = clock

        if session is None:
            session, _secret = pair(device_id)
        self.auth = Authenticator(session)
        self.session = session

        self._state = BridgeState.ABSENT if not self.adb.available else BridgeState.DISCONNECTED
        self._state_lock = threading.RLock()
        self._listeners: List[Callable[[InteractionEvent], None]] = []
        self._pump: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._last_call_state: CallState = CallState.UNKNOWN
        self._last_audio: AudioState = AudioState()
        self._seen_notifications: set = set()
        self._last_activity: float = 0.0
        #: §22/§23. While a P0 action is in flight the pump steps aside.
        #:
        #: Both the pump and the call fast lane talk to the phone through one
        #: `PersistentShell`, which serialises on a lock. A pump sweep runs
        #: `dumpsys notification` - a large dump - and a call-state read
        #: queued behind it waits for the whole thing. That is a background
        #: indexing job delaying the one measurement the user is waiting on,
        #: which is exactly what §22 says must not happen.
        #:
        #: A counter rather than a flag: two overlapping critical sections
        #: must not have the inner one resume polling when it finishes.
        self._deferrals = 0
        self._defer_lock = threading.Lock()
        self._failures = 0
        self._dispatches = 0
        self._connected_since: Optional[float] = None
        self._last_verified: float = 0.0

    # ---- state -------------------------------------------------------------

    @property
    def state(self) -> BridgeState:
        with self._state_lock:
            return self._state

    @property
    def online(self) -> bool:
        return self.state in (BridgeState.CONNECTED, BridgeState.DEGRADED)

    def _set_state(self, state: BridgeState, why: str = "") -> None:
        with self._state_lock:
            if self._state is state:
                return
            previous, self._state = self._state, state
        if state is BridgeState.CONNECTED and previous is not BridgeState.DEGRADED:
            self._connected_since = self._clock()
        elif state not in (BridgeState.CONNECTED, BridgeState.DEGRADED):
            self._connected_since = None
        logger.info(f"phone bridge {previous.value} -> {state.value}{': ' + why if why else ''}")
        self._audit("bridge_state", f"{previous.value} -> {state.value} {why}".strip())

    # ---- connection --------------------------------------------------------

    def connect(self) -> BridgeState:
        """Establish the bridge. Idempotent; safe to call on every request."""
        if not self.adb.available:
            self._set_state(BridgeState.ABSENT, "adb is not installed")
            return self._state

        self._set_state(BridgeState.CONNECTING)
        devices = self.adb.devices()
        if not devices:
            self._set_state(BridgeState.DISCONNECTED, "no device attached")
            return self._state
        if not any(state == "device" for _, state in devices):
            unauthorized = any(state == "unauthorized" for _, state in devices)
            self._set_state(
                BridgeState.UNAUTHORIZED if unauthorized else BridgeState.DISCONNECTED,
                "device attached but not usable",
            )
            return self._state

        probe = self.adb.shell("echo ok")
        if not probe.ok or "ok" not in probe.text:
            self._set_state(BridgeState.DEGRADED, "shell did not answer")
            return self._state

        self._set_state(BridgeState.CONNECTED)
        self._last_verified = self._clock()
        self.session.renew()
        return self._state

    def disconnect(self) -> None:
        self.stop_events()
        self.adb.close()
        self._set_state(
            BridgeState.DISCONNECTED if self.adb.available else BridgeState.ABSENT
        )

    def ensure_connected(self, *, force: bool = False) -> bool:
        """Reconnect if the bridge dropped. §21's step 1 and 2 in one call.

        A recent successful probe is trusted for `CONNECTION_TTL`; past that
        the device list is read again, so a phone unplugged mid-session is
        noticed rather than discovered by the next command failing.
        """
        if (
            not force
            and self.online
            and (self._clock() - self._last_verified) < CONNECTION_TTL
        ):
            return True
        return self.connect() in (BridgeState.CONNECTED, BridgeState.DEGRADED)

    # ---- the action channel ------------------------------------------------

    def dispatch(self, kind: CommandKind, **body: Any) -> CommandResult:
        """Send one command. Never raises; always says what happened."""
        started = time.perf_counter()
        self._dispatches += 1

        try:
            envelope = self.auth.seal(kind.value, body)
        except ProtocolError as e:
            return CommandResult(
                ok=False, kind=kind, reason=FailureReason.UNAUTHENTICATED, detail=str(e)
            )

        # The bridge verifies its own envelope before acting on it. That looks
        # circular and is not: it exercises the same code path an inbound
        # command from a future remote transport will take, so a signing bug
        # surfaces here rather than the first time the WebSocket is wired.
        try:
            self.auth.open(Envelope.from_dict(envelope.to_dict()))
        except ProtocolError as e:
            self._audit("command_rejected", f"{kind.value}: {e}")
            return CommandResult(
                ok=False,
                kind=kind,
                reason=FailureReason.UNAUTHENTICATED,
                detail=str(e),
                envelope_id=envelope.nonce,
            )

        if not self.ensure_connected():
            result = CommandResult(
                ok=False,
                kind=kind,
                reason=FailureReason.PHONE_OFFLINE,
                detail=self._offline_detail(),
                duration_ms=(time.perf_counter() - started) * 1000,
                envelope_id=envelope.nonce,
            )
            self._record_failure(result)
            return result

        handler = self._handlers().get(kind)
        if handler is None:
            return CommandResult(
                ok=False,
                kind=kind,
                reason=FailureReason.UNSUPPORTED,
                detail=f"{kind.value} has no implementation on this transport",
                envelope_id=envelope.nonce,
            )

        try:
            result = handler(body)
        except Exception as e:  # pragma: no cover - handler bug, not a phone state
            logger.exception(f"{kind.value} handler raised")
            result = CommandResult(
                ok=False, kind=kind, reason=FailureReason.CALL_FAILED, detail=str(e)
            )

        result.kind = kind
        result.envelope_id = envelope.nonce
        result.duration_ms = (time.perf_counter() - started) * 1000

        if self.latency is not None:
            try:
                self.latency.record("bridge_dispatch", result.duration_ms)
            except Exception:
                pass

        if kind in MUTATING_COMMANDS:
            self._audit(
                f"phone_{kind.value}",
                result.describe(),
            )
        if not result.ok:
            self._record_failure(result)
        else:
            self._failures = 0
        return result

    def _offline_detail(self) -> str:
        """The remedy, not just the symptom. §29 asks for the exact path."""
        state = self.state
        if state is BridgeState.ABSENT:
            return (
                "adb is not installed - install Android platform-tools and put "
                "adb on PATH (or set ADB_PATH)"
            )
        if state is BridgeState.UNAUTHORIZED:
            return (
                "the phone is attached but has not accepted this computer's key "
                "- unlock it and tap Allow on the USB debugging prompt"
            )
        if state is BridgeState.DEGRADED:
            return "the phone is attached but its shell is not answering"
        return (
            "no phone is attached - connect USB with debugging enabled, or run "
            "adb connect <phone-ip>:5555"
        )

    def _handlers(self) -> Dict[CommandKind, Callable[[Dict[str, Any]], CommandResult]]:
        return {
            CommandKind.PING: self._do_ping,
            CommandKind.PLACE_CALL: self._do_place_call,
            CommandKind.END_CALL: self._do_end_call,
            CommandKind.ANSWER_CALL: self._do_answer_call,
            CommandKind.CALL_STATE: self._do_call_state,
            CommandKind.AUDIO_STATE: self._do_audio_state,
            CommandKind.SET_SPEAKERPHONE: self._do_speakerphone,
            CommandKind.SET_MIC_MUTE: self._do_mic_mute,
            CommandKind.LIST_NOTIFICATIONS: self._do_notifications,
            CommandKind.OPEN_APP: self._do_open_app,
            CommandKind.DEVICE_INFO: self._do_device_info,
        }

    # ---- handlers ----------------------------------------------------------

    def _do_ping(self, body: Dict[str, Any]) -> CommandResult:
        result = self.adb.shell("echo pong")
        return CommandResult(
            ok=result.ok and "pong" in result.text,
            kind=CommandKind.PING,
            detail=result.stderr if not result.ok else "",
            data={"round_trip_ms": result.duration_ms},
        )

    def _do_place_call(self, body: Dict[str, Any]) -> CommandResult:
        number = body.get("number")
        if not number:
            return CommandResult(
                ok=False,
                kind=CommandKind.PLACE_CALL,
                reason=FailureReason.CONTACT_UNRESOLVED,
                detail="no number to dial",
            )
        result = self.adb.place_call(str(number))
        if not result.ok:
            reason = FailureReason.CALL_FAILED
            lowered = (result.stderr or "").lower()
            if "not a dialable" in lowered:
                reason = FailureReason.BAD_REQUEST
            elif "permission" in lowered or "securityexception" in lowered:
                reason = FailureReason.PERMISSION_BLOCKED
            elif "timed out" in lowered:
                reason = FailureReason.BRIDGE_TIMEOUT
            return CommandResult(
                ok=False,
                kind=CommandKind.PLACE_CALL,
                reason=reason,
                detail=result.stderr or result.text or "the phone reported an error",
            )
        # The intent was delivered. That is NOT the same as a call starting,
        # and this deliberately does not say it did - `CallFastLane` verifies
        # by watching telephony state, which is the only thing that can.
        return CommandResult(
            ok=True,
            kind=CommandKind.PLACE_CALL,
            detail="dial intent delivered; call start not yet verified",
            data={"number": str(number)},
        )

    def _do_end_call(self, body: Dict[str, Any]) -> CommandResult:
        result = self.adb.end_call()
        return CommandResult(
            ok=result.ok, kind=CommandKind.END_CALL, detail=result.stderr
        )

    def _do_answer_call(self, body: Dict[str, Any]) -> CommandResult:
        result = self.adb.answer_call()
        return CommandResult(
            ok=result.ok, kind=CommandKind.ANSWER_CALL, detail=result.stderr
        )

    def _do_call_state(self, body: Dict[str, Any]) -> CommandResult:
        state = self.adb.call_state()
        return CommandResult(
            ok=state is not CallState.UNKNOWN,
            kind=CommandKind.CALL_STATE,
            reason=(
                FailureReason.NONE if state is not CallState.UNKNOWN
                else FailureReason.UNSUPPORTED
            ),
            detail="" if state is not CallState.UNKNOWN else "device did not report call state",
            data={"state": state.value},
        )

    def _do_audio_state(self, body: Dict[str, Any]) -> CommandResult:
        state = self.adb.audio_state()
        return CommandResult(
            ok=state.known,
            kind=CommandKind.AUDIO_STATE,
            reason=FailureReason.NONE if state.known else FailureReason.UNSUPPORTED,
            detail="" if state.known else "device does not report audio routing",
            data={"speakerphone": state.speakerphone, "mic_muted": state.mic_muted},
        )

    def _do_speakerphone(self, body: Dict[str, Any]) -> CommandResult:
        outcome = self.audio.set_speakerphone(bool(body.get("on", True)))
        return self._audio_result(outcome, CommandKind.SET_SPEAKERPHONE,
                                  FailureReason.SPEAKER_FAILED, "speakerphone")

    def _do_mic_mute(self, body: Dict[str, Any]) -> CommandResult:
        outcome = self.audio.set_mic_mute(bool(body.get("muted", True)))
        return self._audio_result(outcome, CommandKind.SET_MIC_MUTE,
                                  FailureReason.MUTE_FAILED, "microphone mute")

    @staticmethod
    def _audio_result(
        outcome: AudioOutcome, kind: CommandKind, failure: FailureReason, what: str
    ) -> CommandResult:
        return CommandResult(
            ok=outcome.verified,
            kind=kind,
            reason=FailureReason.NONE if outcome.verified else failure,
            detail=outcome.describe(what),
            data={
                "requested": outcome.requested,
                "applied": outcome.applied,
                "verified": outcome.verified,
                "observed": outcome.observed,
                "method": outcome.method,
                "limitation": outcome.limitation,
                "attempts": list(outcome.attempts),
            },
        )

    def _do_notifications(self, body: Dict[str, Any]) -> CommandResult:
        notes = self.adb.notifications()
        return CommandResult(
            ok=True,
            kind=CommandKind.LIST_NOTIFICATIONS,
            data={"count": len(notes), "notifications": [n.__dict__ for n in notes]},
        )

    def _do_open_app(self, body: Dict[str, Any]) -> CommandResult:
        package = body.get("package") or ""
        result = self.adb.open_app(str(package))
        return CommandResult(
            ok=result.ok,
            kind=CommandKind.OPEN_APP,
            reason=FailureReason.NONE if result.ok else FailureReason.BAD_REQUEST,
            detail=result.stderr,
            data={"package": package},
        )

    def _do_device_info(self, body: Dict[str, Any]) -> CommandResult:
        info = self.adb.device_info()
        return CommandResult(ok=bool(info), kind=CommandKind.DEVICE_INFO, data=info)

    # ---- the event channel -------------------------------------------------

    def subscribe(self, listener: Callable[[InteractionEvent], None]) -> Callable[[], None]:
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def start_events(self) -> bool:
        """Begin the background event pump. Returns whether it started."""
        if self._pump is not None and self._pump.is_alive():
            return True
        if not self.ensure_connected():
            return False
        self._stop.clear()
        self._pump = threading.Thread(
            target=self._pump_loop, name="jarvis-phone-events", daemon=True
        )
        self._pump.start()
        return True

    def stop_events(self, timeout: float = 2.0) -> None:
        self._stop.set()
        pump, self._pump = self._pump, None
        if pump is not None and pump.is_alive():
            pump.join(timeout=timeout)

    def _pump_loop(self) -> None:
        backoff_index = 0
        while not self._stop.is_set():
            try:
                changed = self.poll_once()
            except Exception as e:  # pragma: no cover - defensive
                logger.debug(f"event pump iteration failed: {e}")
                changed = False
                if not self.ensure_connected():
                    delay = BACKOFF[min(backoff_index, len(BACKOFF) - 1)]
                    backoff_index += 1
                    self._stop.wait(delay)
                    continue
            backoff_index = 0
            idle_for = self._clock() - (self._last_activity or 0)
            interval = POLL_ACTIVE if (changed or idle_for < CALM_AFTER) else POLL_IDLE
            self._stop.wait(interval)

    @contextmanager
    def priority(self):
        """Hold while doing something the user is waiting on.

        The event pump stops sweeping for the duration, so a background
        notification dump cannot sit in front of a call-state read on the one
        shared shell. Re-entrant by counting.
        """
        with self._defer_lock:
            self._deferrals += 1
        try:
            yield
        finally:
            with self._defer_lock:
                self._deferrals = max(0, self._deferrals - 1)

    @property
    def deferred(self) -> bool:
        with self._defer_lock:
            return self._deferrals > 0

    def poll_once(self) -> bool:
        """One sweep of device state. Returns whether anything changed.

        Public because the tests drive it directly - a background thread that
        can only be observed through timing is a test that fails on a slow
        machine, and this project has already been bitten by Windows' 15.6 ms
        timer resolution.
        """
        if self.deferred:
            return False

        changed = False
        if not self.online and not self.ensure_connected():
            return False

        state = self.adb.call_state()
        if state is not CallState.UNKNOWN and state is not self._last_call_state:
            previous, self._last_call_state = self._last_call_state, state
            changed = True
            self._emit_call_change(previous, state)

        for note in self.adb.notifications():
            identity = note.identity
            if identity in self._seen_notifications:
                continue
            self._seen_notifications.add(identity)
            # Bounded: a phone left running for a week must not grow this set
            # without limit. Half is dropped rather than all, so a redelivery
            # right after the trim is still recognised as a duplicate.
            if len(self._seen_notifications) > 2000:
                self._seen_notifications = set(list(self._seen_notifications)[1000:])
            changed = True
            self._emit_notification(note)

        if changed:
            self._last_activity = self._clock()
        return changed

    def _emit_call_change(self, previous: CallState, current: CallState) -> None:
        kind = {
            CallState.RINGING: GraphEventKind.CALL_STARTED,
            CallState.OFFHOOK: GraphEventKind.CALL_ANSWERED,
            CallState.IDLE: GraphEventKind.CALL_ENDED,
        }.get(current)
        if kind is None:
            return
        # A ring that goes straight back to idle without going off-hook is a
        # missed call, and is the only way to see one without reading the call
        # log. Getting this wrong would put the caller in `last_call` instead
        # of `last_missed_call`, and "call whoever I missed" would ring the
        # wrong person.
        if current is CallState.IDLE and previous is CallState.RINGING:
            kind = GraphEventKind.CALL_MISSED
        self._publish(
            InteractionEvent(
                kind=kind,
                source=Source.PHONE,
                application="phone",
                direction=Direction.NEUTRAL,
                device=self.session.device_id,
                confidence=1.0,
                meta={"from": previous.value, "to": current.value},
            )
        )

    def _emit_notification(self, note: RawNotification) -> None:
        event = None
        if self.notifications is not None:
            try:
                event = self.notifications.ingest(note, device=self.session.device_id)
            except Exception as e:
                logger.debug(f"notification pipeline failed: {e}")
        if event is None:
            event = InteractionEvent(
                kind=GraphEventKind.NOTIFICATION,
                source=Source.PHONE,
                entity=note.title or None,
                application=note.package,
                direction=Direction.INCOMING,
                device=self.session.device_id,
                confidence=0.7,
                meta={"package": note.package, "key": note.key},
            )
        self._publish(event)

    def _publish(self, event: InteractionEvent) -> None:
        if self.graph is not None:
            try:
                self.graph.record(event)
            except Exception as e:
                logger.debug(f"graph record failed: {e}")
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception as e:
                logger.debug(f"bridge listener failed: {e}")

    # ---- diagnostics (§29) -------------------------------------------------

    def health(self) -> Diagnostics:
        """Walk §29's chain and report where it stops, with the remedy."""
        report = Diagnostics()

        report.adb_present = self.adb.available
        report.checks.append(f"adb: {'found' if report.adb_present else 'NOT INSTALLED'}")
        if not report.adb_present:
            report.remedy = (
                "Install Android platform-tools and put adb on PATH, or set "
                "ADB_PATH to adb.exe."
            )
            return report

        devices = self.adb.devices()
        report.device_attached = bool(devices)
        report.checks.append(f"devices: {len(devices)} attached")
        if not devices:
            report.remedy = (
                "Connect the phone by USB with Developer options > USB debugging "
                "on, or pair over Wi-Fi with `adb connect <ip>:5555`."
            )
            return report

        report.device_authorized = any(s == "device" for _, s in devices)
        states = ", ".join(f"{serial}={state}" for serial, state in devices)
        report.checks.append(f"authorisation: {states}")
        if not report.device_authorized:
            report.remedy = (
                "Unlock the phone and tap Allow on the 'Allow USB debugging?' "
                "prompt. Tick 'Always allow from this computer'."
            )
            return report

        probe = self.adb.shell("echo ok")
        report.shell_responsive = probe.ok and "ok" in probe.text
        report.checks.append(
            f"shell: {'responsive' if report.shell_responsive else 'no answer'} "
            f"({probe.duration_ms:.0f}ms)"
        )
        if not report.shell_responsive:
            report.remedy = "Run `adb kill-server` then `adb devices` and retry."
            return report

        report.device = self.adb.device_info()
        if report.device:
            report.checks.append(
                f"device: {report.device.get('model', '?')} "
                f"Android {report.device.get('android_version', '?')}"
            )

        telephony = self.adb.shell("dumpsys telephony.registry")
        report.telephony_readable = telephony.ok and "mCallState" in telephony.stdout
        report.checks.append(
            f"telephony: {'readable' if report.telephony_readable else 'NOT readable'}"
        )

        audio = self.adb.audio_state()
        report.audio_readable = audio.known
        report.checks.append(
            f"audio routing: {audio.describe() if audio.known else 'NOT reported by this device'}"
        )

        # The question §29 is asking is "can adb read the notification service",
        # NOT "are there notifications" - an empty shade on a working phone is
        # a healthy phone. So this looks for the dump's structure, not for a
        # record. (The first version tested for "NotificationRecord" and
        # happened to pass on an empty dump because "NotificationRecords: 0"
        # contains it as a substring. Passing by accident is not passing.)
        def readable(output: str) -> bool:
            return any(
                marker in output
                for marker in (
                    "NotificationRecord",
                    "Notification List",
                    "mNotificationList",
                    "NotificationRecords",
                )
            )

        notes = self.adb.shell("dumpsys notification --noredact")
        report.notifications_readable = notes.ok and readable(notes.stdout)
        if not report.notifications_readable:
            # Older builds have no --noredact; the redacted dump still proves
            # the service is reachable.
            plain = self.adb.shell("dumpsys notification")
            report.notifications_readable = plain.ok and readable(plain.stdout)
        report.checks.append(
            f"notifications: "
            f"{'readable' if report.notifications_readable else 'NOT readable'}"
        )

        # Shell uid holds CALL_PHONE on every supported release; confirm rather
        # than assume, because a managed profile or an OEM policy can remove it.
        perm = self.adb.shell("pm list permissions -g | grep -c CALL_PHONE")
        report.call_permission = perm.ok and perm.text.strip() not in ("", "0")
        report.checks.append(
            f"call permission: {'available' if report.call_permission else 'unconfirmed'}"
        )

        whatsapp = self.adb.shell("pm list packages com.whatsapp")
        report.whatsapp_visible = whatsapp.ok and "com.whatsapp" in whatsapp.stdout
        report.checks.append(
            f"whatsapp: {'installed' if report.whatsapp_visible else 'not found'}"
        )

        if not report.telephony_readable:
            report.remedy = (
                "This device does not expose call state over dumpsys; call "
                "verification will report UNKNOWN rather than guess."
            )
        elif not report.audio_readable:
            report.remedy = (
                "This device does not report speakerphone or mic mute, so those "
                "cannot be verified and will never be claimed as done."
            )
        elif not report.notifications_readable:
            report.remedy = (
                "adb cannot read the notification service. Unlock the phone at "
                "least once since boot, then retry."
            )
        return report

    # ---- reporting ---------------------------------------------------------

    def _audit(self, event: str, detail: str) -> None:
        if self.audit is None:
            return
        try:
            self.audit.record(event=event, detail=detail)
        except Exception as e:  # pragma: no cover
            logger.debug(f"audit failed: {e}")

    def _record_failure(self, result: CommandResult) -> None:
        self._failures += 1
        if self._failures >= 3 and self.state is BridgeState.CONNECTED:
            self._set_state(BridgeState.DEGRADED, f"{self._failures} consecutive failures")

    def snapshot(self) -> Dict[str, Any]:
        """What the HUD shows about the phone leg."""
        return {
            "state": self.state.value,
            "online": self.online,
            "device_id": self.session.device_id,
            "session_age_s": round(self.session.age_seconds, 1),
            "session_expired": self.session.expired,
            "connected_for_s": (
                round(self._clock() - self._connected_since, 1)
                if self._connected_since else None
            ),
            "dispatches": self._dispatches,
            "consecutive_failures": self._failures,
            "call_state": self._last_call_state.value,
            "pump_running": bool(self._pump and self._pump.is_alive()),
            "notifications_seen": len(self._seen_notifications),
        }

    def close(self) -> None:
        self.disconnect()
