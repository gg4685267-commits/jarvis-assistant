"""Is the user actually here?

Presence does not use the camera. Face recognition now exists, but only as
the voice lock's fallback (perception/face.py: camera on for a few seconds
when Gautam's voice is not recognised, enrolled with his consent). Presence
is derived from signals the OS already provides: how long since the last keyboard
or mouse input, and whether the session is locked.

That is weaker than identity - it answers "is someone using this machine?", not
"is it Gautam?" - and the state says so honestly rather than implying more.

The state is temporal with hysteresis. A user who pauses to read for thirty
seconds has not left, and an assistant that announces their departure every
time they stop typing is worse than useless.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, Optional

logger = logging.getLogger("jarvis.perception.presence")


class Presence(str, Enum):
    PRESENT = "present"
    IDLE = "idle"        # here, but not interacting
    ABSENT = "absent"
    UNKNOWN = "unknown"


@dataclass
class PresenceState:
    """Who (as far as we can tell) is at the machine, and for how long."""

    state: Presence = Presence.UNKNOWN
    #: Never claims identity without a verified source.
    identity: Optional[str] = None
    confidence: float = 0.0
    idle_seconds: float = 0.0
    locked: bool = False
    since: datetime = field(default_factory=datetime.now)
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = "input-activity"

    @property
    def present(self) -> bool:
        return self.state in (Presence.PRESENT, Presence.IDLE)

    @property
    def duration_seconds(self) -> float:
        return (self.timestamp - self.since).total_seconds()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "identity": self.identity,
            "identity_verified": self.identity is not None,
            "confidence": round(self.confidence, 2),
            "idle_s": round(self.idle_seconds, 1),
            "locked": self.locked,
            "for_s": round(self.duration_seconds, 1),
            "source": self.source,
        }

    def describe(self) -> str:
        if self.state is Presence.ABSENT:
            return f"away for {self.duration_seconds / 60:.0f} min"
        if self.state is Presence.IDLE:
            return f"at the machine but idle for {self.idle_seconds:.0f}s"
        if self.state is Presence.PRESENT:
            return "actively using the machine"
        return "presence unknown"


class PresenceTracker:
    """Turns raw idle time into a stable presence state.

    Thresholds are generous by design; the cost of wrongly declaring someone
    absent (losing context, firing a "welcome back" routine) is much higher
    than the cost of noticing their return a few seconds late.
    """

    def __init__(
        self,
        idle_after: float = 60.0,
        absent_after: float = 300.0,
        identity: Optional[str] = None,
    ):
        self.idle_after = idle_after
        self.absent_after = absent_after
        #: Only set when something actually verified it. Input activity cannot.
        self.identity = identity
        self.state = PresenceState()
        self.logger = logger

    # ---- signals -----------------------------------------------------------

    @staticmethod
    def idle_seconds() -> Optional[float]:
        """Seconds since the last user input, from the OS."""
        try:
            import ctypes

            class _Info(ctypes.Structure):
                _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

            info = _Info()
            info.cbSize = ctypes.sizeof(_Info)
            if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
                return None
            return max(
                0.0, (ctypes.windll.kernel32.GetTickCount() - info.dwTime) / 1000.0
            )
        except Exception as e:
            logger.debug(f"idle probe failed: {e}")
            return None

    @staticmethod
    def session_locked() -> bool:
        """True when the workstation is locked - a definite absence signal."""
        try:
            import ctypes

            # No foreground window with an open desktop means a locked session.
            desktop = ctypes.windll.user32.OpenInputDesktop(0, False, 0x0100)
            if desktop:
                ctypes.windll.user32.CloseDesktop(desktop)
                return False
            return True
        except Exception:
            return False

    # ---- state -------------------------------------------------------------

    def update(self) -> PresenceState:
        """Recompute presence. Only the transition changes `since`."""
        idle = self.idle_seconds()
        locked = self.session_locked()

        if idle is None and not locked:
            new, confidence = Presence.UNKNOWN, 0.0
        elif locked:
            new, confidence = Presence.ABSENT, 0.95
        elif idle >= self.absent_after:
            new, confidence = Presence.ABSENT, 0.7
        elif idle >= self.idle_after:
            new, confidence = Presence.IDLE, 0.8
        else:
            new, confidence = Presence.PRESENT, 0.9

        changed = new is not self.state.state
        self.state = PresenceState(
            state=new,
            identity=self.identity if new is not Presence.ABSENT else None,
            confidence=confidence,
            idle_seconds=idle or 0.0,
            locked=locked,
            since=datetime.now() if changed else self.state.since,
            source="session-lock" if locked else "input-activity",
        )
        if changed:
            self.logger.info(f"Presence -> {new.value} ({self.state.describe()})")
        return self.state

    @property
    def capability(self) -> Dict[str, Any]:
        """An honest statement of what this can and cannot prove."""
        return {
            "presence_detection": "available (input activity + session lock)",
            "identity_verification": "not available - no face enrolment",
            "liveness": "not applicable - no camera in use",
            "caveat": (
                "Detects that the machine is in use, not who is using it. "
                "Do not gate anything sensitive on this alone."
            ),
        }
