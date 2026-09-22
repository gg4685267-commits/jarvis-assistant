"""The phone leg: a persistent, authenticated bridge to one Android device.

`protocol` is the security envelope and the closed command set - shared by
every transport, present and future. `adb` is today's transport, chosen
because it needs nothing installed on the phone. `audio` is speakerphone and
mic mute, and is mostly a careful account of what ADB cannot do. `bridge`
keeps the connection alive and turns device state into interaction events.
`calls` is §28's fast lane end to end.

The split is deliberate: when the custom Android agent arrives, it replaces
`adb` alone. `protocol`, `bridge` and `calls` do not know how the bytes move.
"""

from __future__ import annotations

from .adb import AdbClient, AudioState, CallState, RawNotification, find_adb
from .audio import AudioControl, AudioOutcome
from .bridge import (
    BridgeState,
    CommandResult,
    Diagnostics,
    FailureReason,
    PhoneBridge,
)
from .calls import CallAttempt, CallFastLane, CallOutcome, CallProfile, CallStage
from .protocol import (
    Authenticator,
    CommandKind,
    Envelope,
    ProtocolError,
    ReplayRejected,
    Session,
    Unauthenticated,
    pair,
)

__all__ = [
    "AdbClient",
    "AudioState",
    "CallState",
    "RawNotification",
    "find_adb",
    "AudioControl",
    "AudioOutcome",
    "PhoneBridge",
    "BridgeState",
    "CommandResult",
    "FailureReason",
    "Diagnostics",
    "CallFastLane",
    "CallAttempt",
    "CallStage",
    "CallOutcome",
    "CallProfile",
    "CommandKind",
    "Envelope",
    "Session",
    "Authenticator",
    "ProtocolError",
    "Unauthenticated",
    "ReplayRejected",
    "pair",
]
