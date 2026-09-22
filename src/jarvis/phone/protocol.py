"""The wire between JARVIS and the phone: what may be said, and who may say it.

§24 asks for pairing, authentication, command signatures, replay protection
and session expiry. All five live here rather than in a transport, because
there will be more than one transport: ADB today, a WebSocket to a custom
Android agent later. A security model that lives in the transport has to be
written twice and will be written differently the second time.

**Signing covers the whole envelope, not the payload.** A signature over the
payload alone lets an attacker who can see one command replay it against a
different device, or swap its `kind` while keeping the signature valid. The
canonical form below is deterministic (sorted keys, no whitespace) so both
ends compute the same bytes without agreeing on a serialiser.

**Replay protection is a nonce window, not a counter.** A counter breaks the
moment the phone reconnects out of order, which on a flaky LAN is constantly.
A seen-nonce set bounded by a timestamp window survives reconnects, rejects
replays, and cannot grow without bound - old nonces are dropped because the
timestamp check already rejects them.

**What this deliberately does not claim.** HMAC over a local USB/loopback
transport authenticates and integrity-protects; it does not encrypt. Nothing
here says otherwise, and `Envelope.confidential` is False so a caller cannot
mistake it. Real confidentiality arrives with the WebSocket transport and TLS,
and until then the bridge refuses to carry anything classed `RAW_MEDIA` -
`devices.registry.DEFAULT_SYNC` already draws that line and this honours it.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Set, Tuple

#: An envelope older or newer than this is rejected outright. Generous enough
#: for a slow USB round trip, tight enough that a captured command is useless
#: by the time it could be replayed by hand.
CLOCK_SKEW_SECONDS = 30.0

#: A paired session must be re-established after this. §24 asks for session
#: expiration; twelve hours is a working day without a re-pair prompt.
SESSION_TTL_SECONDS = 12 * 3600.0

#: Upper bound on live nonces inside one clock window. Reaching it means
#: something is wrong - a flood, or a clock stuck - and the window REFUSES
#: rather than evicting, because evicting a nonce that is still inside the
#: window is exactly what would make a captured envelope replayable. See
#: `ReplayWindow.check`.
MAX_NONCES = 4096


class CommandKind(str, Enum):
    """Every action the phone will accept. A closed set, by design.

    An open command channel - "run this shell string" - would make the bridge
    a remote shell with a friendly name. Each member below maps to one
    reviewed implementation on the device side.
    """

    PLACE_CALL = "place_call"
    END_CALL = "end_call"
    ANSWER_CALL = "answer_call"
    SET_SPEAKERPHONE = "set_speakerphone"
    SET_MIC_MUTE = "set_mic_mute"
    CALL_STATE = "call_state"
    AUDIO_STATE = "audio_state"
    LIST_NOTIFICATIONS = "list_notifications"
    DISMISS_NOTIFICATION = "dismiss_notification"
    OPEN_APP = "open_app"
    SEND_TEXT = "send_text"
    FIND_CONTACT = "find_contact"
    DEVICE_INFO = "device_info"
    PING = "ping"


#: Commands that change the world rather than reporting it. These are audited
#: and rate-limited; the read-only ones are not, because auditing a state poll
#: fifty times a minute buries the one line that mattered.
MUTATING_COMMANDS = frozenset(
    {
        CommandKind.PLACE_CALL,
        CommandKind.END_CALL,
        CommandKind.ANSWER_CALL,
        CommandKind.SET_SPEAKERPHONE,
        CommandKind.SET_MIC_MUTE,
        CommandKind.DISMISS_NOTIFICATION,
        CommandKind.OPEN_APP,
        CommandKind.SEND_TEXT,
    }
)


class EventKind(str, Enum):
    """Everything the phone may volunteer. §6's observable list."""

    CALL_STATE_CHANGED = "call_state_changed"
    NOTIFICATION_POSTED = "notification_posted"
    NOTIFICATION_REMOVED = "notification_removed"
    MESSAGE_SENT = "message_sent"
    MESSAGE_RECEIVED = "message_received"
    APP_FOREGROUND = "app_foreground"
    AUDIO_STATE_CHANGED = "audio_state_changed"
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    ERROR = "error"


class ProtocolError(Exception):
    """A message that could not be trusted or could not be understood."""


class ReplayRejected(ProtocolError):
    """This exact envelope has been seen before, or is outside the window."""


class Unauthenticated(ProtocolError):
    """Signature missing, malformed, or wrong."""


class SessionExpired(ProtocolError):
    """The pairing is still valid but the session must be re-established."""


def canonical(payload: Dict[str, Any]) -> bytes:
    """The exact bytes both ends sign. Deterministic across implementations."""
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sign(secret: str, payload: Dict[str, Any]) -> str:
    """HMAC-SHA256 over the canonical form, hex."""
    return hmac.new(
        secret.encode("utf-8"), canonical(payload), hashlib.sha256
    ).hexdigest()


def verify(secret: str, payload: Dict[str, Any], signature: str) -> bool:
    """Constant-time signature check, matching `DeviceIdentity.verify`."""
    if not signature or not secret:
        return False
    return hmac.compare_digest(sign(secret, payload), signature)


@dataclass
class Envelope:
    """One signed message in either direction."""

    kind: str
    body: Dict[str, Any] = field(default_factory=dict)
    device_id: str = ""
    session_id: str = ""
    #: Unique per message. The replay window is keyed on this.
    nonce: str = field(default_factory=lambda: secrets.token_hex(12))
    timestamp: float = field(default_factory=time.time)
    signature: str = ""
    #: True only when the transport underneath actually encrypts. Nothing sets
    #: it today; it exists so no caller has to guess.
    confidential: bool = False

    def signable(self) -> Dict[str, Any]:
        """Everything the signature covers. The signature itself cannot be."""
        return {
            "kind": self.kind,
            "body": self.body,
            "device_id": self.device_id,
            "session_id": self.session_id,
            "nonce": self.nonce,
            "timestamp": round(self.timestamp, 3),
        }

    def seal(self, secret: str) -> "Envelope":
        self.signature = sign(secret, self.signable())
        return self

    def to_dict(self) -> Dict[str, Any]:
        data = self.signable()
        data["signature"] = self.signature
        data["confidential"] = self.confidential
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Envelope":
        if not isinstance(data, dict):
            raise ProtocolError("envelope is not an object")
        try:
            return cls(
                kind=str(data["kind"]),
                body=dict(data.get("body") or {}),
                device_id=str(data.get("device_id") or ""),
                session_id=str(data.get("session_id") or ""),
                nonce=str(data.get("nonce") or ""),
                timestamp=float(data.get("timestamp") or 0.0),
                signature=str(data.get("signature") or ""),
                confidential=bool(data.get("confidential")),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ProtocolError(f"malformed envelope: {e}") from e

    @classmethod
    def from_json(cls, text: str) -> "Envelope":
        try:
            return cls.from_dict(json.loads(text))
        except json.JSONDecodeError as e:
            raise ProtocolError(f"envelope is not JSON: {e}") from e


@dataclass
class Session:
    """A live, authenticated association with one device."""

    device_id: str
    secret: str = field(repr=False, default="")
    session_id: str = field(default_factory=lambda: secrets.token_urlsafe(16))
    established: float = field(default_factory=time.time)
    ttl: float = SESSION_TTL_SECONDS

    @property
    def expired(self) -> bool:
        return (time.time() - self.established) > self.ttl

    @property
    def age_seconds(self) -> float:
        return time.time() - self.established

    def renew(self) -> None:
        self.established = time.time()


class ReplayWindow:
    """Remembers nonces long enough to reject a replay, no longer."""

    def __init__(self, window_seconds: float = CLOCK_SKEW_SECONDS) -> None:
        self.window = window_seconds
        self._seen: Dict[str, float] = {}

    def check(self, nonce: str, timestamp: float, *, now: Optional[float] = None) -> None:
        """Raise if this envelope is a replay or outside the clock window."""
        current = time.time() if now is None else now
        if not nonce:
            raise ReplayRejected("envelope carries no nonce")
        drift = abs(current - timestamp)
        if drift > self.window:
            raise ReplayRejected(
                f"envelope is {drift:.1f}s out of step (window {self.window:.0f}s)"
            )
        if nonce in self._seen:
            raise ReplayRejected("nonce already used")

        self._prune(current)

        # Saturated: refuse rather than evict.
        #
        # The first version dropped the oldest half here, and a test showed
        # what that buys an attacker - pushing MAX_NONCES envelopes through
        # forgets a nonce that is still inside the window, and the envelope it
        # belonged to becomes replayable. Rejecting is the safe failure: a
        # flood is denied service, not handed a replay.
        #
        # This cannot be reached by an attacker replaying captured traffic,
        # because a duplicate raises above without ever being inserted. It
        # takes MAX_NONCES *distinct, correctly signed* envelopes inside one
        # window, which only the real device can produce.
        if len(self._seen) >= MAX_NONCES:
            raise ReplayRejected(
                f"replay window is saturated ({len(self._seen)} live nonces); "
                "refusing rather than forgetting one"
            )

        self._seen[nonce] = timestamp

    def _prune(self, now: float) -> None:
        """Drop nonces the clock check would already reject.

        Age is the only eviction rule. Anything older than the window can
        never be presented again - `check` rejects it on drift before it is
        ever looked up - so forgetting it is free, and forgetting anything
        newer is not.
        """
        stale = [n for n, ts in self._seen.items() if now - ts > self.window]
        for nonce in stale:
            del self._seen[nonce]

    def __len__(self) -> int:
        return len(self._seen)


class Authenticator:
    """Seals outbound envelopes and vets inbound ones. §24 in one object."""

    def __init__(self, session: Session, *, window: Optional[ReplayWindow] = None) -> None:
        self.session = session
        self.replay = window or ReplayWindow()

    def seal(self, kind: str, body: Optional[Dict[str, Any]] = None) -> Envelope:
        envelope = Envelope(
            kind=kind,
            body=dict(body or {}),
            device_id=self.session.device_id,
            session_id=self.session.session_id,
        )
        return envelope.seal(self.session.secret)

    def open(self, envelope: Envelope) -> Envelope:
        """Return the envelope if it is trustworthy; raise saying why if not.

        Order matters: expiry and identity are checked before the signature so
        a mismatched device cannot use signature timing as an oracle, and the
        replay window is touched last so a forged envelope cannot consume a
        nonce the real device might legitimately use.
        """
        if self.session.expired:
            raise SessionExpired(
                f"session is {self.session.age_seconds / 3600:.1f}h old; re-pair"
            )
        if envelope.device_id != self.session.device_id:
            raise Unauthenticated(
                f"envelope claims device {envelope.device_id!r}, "
                f"session is {self.session.device_id!r}"
            )
        if envelope.session_id != self.session.session_id:
            raise Unauthenticated("envelope belongs to a different session")
        if not verify(self.session.secret, envelope.signable(), envelope.signature):
            raise Unauthenticated("signature does not match")
        self.replay.check(envelope.nonce, envelope.timestamp)
        return envelope


def pair(device_id: str, name: str = "phone") -> Tuple[Session, str]:
    """Establish a new pairing. Returns the session and the secret to enrol.

    The secret is returned separately and exactly once, so the caller has to
    decide deliberately where it goes. `Session.secret` is `repr=False` for
    the same reason: a session landing in a log must not carry the key with it.
    """
    secret = secrets.token_urlsafe(32)
    return Session(device_id=device_id, secret=secret), secret
