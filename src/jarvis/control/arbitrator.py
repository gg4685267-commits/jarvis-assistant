"""Staying out of the user's way on a shared input stream.

There is exactly ONE injected input stream on Windows. `SendInput`, pyautogui,
and every synthetic keystroke land in the same queue the physical keyboard and
mouse feed, and they move the same single system cursor. There is no second
pointer to hand an assistant, and pretending otherwise - a painted overlay
cursor, a "private" input device - would be a lie that breaks the moment the
user types.

So this module does not invent a second cursor. It arbitrates two *control
channels* over one machine:

* the **user input channel** - the physical keyboard and mouse, which always
  wins, and
* the **JARVIS control channel** - which prefers UI Automation, browser DOM and
  application APIs (see `uia.py` and `controller.py`) precisely because those
  drive an application *without* touching the shared input stream at all.

Only when no semantic channel can do the job does JARVIS fall back to OS input
injection, and that is the one path that has to be arbitrated: it is the only
path that can steal the user's keystroke or drag the cursor out from under their
hand. `InputArbitrator` guards it, holds it for one atomic gesture, and defers
rather than fight a user who is mid-sentence.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger("jarvis.control")

#: How long after the user's last keystroke or mouse move the shared input
#: stream still belongs to them. 700ms is roughly the gap between two words of
#: ordinary typing, so injection never lands inside a sentence.
DEFAULT_GRACE_MS = 700.0

#: A wider window used only for the "don't touch the window they are looking
#: at" rule. Someone editing a document is still editing it a second later.
DEFAULT_FOCUS_INTERACTION_MS = 3000.0

#: A gesture holding the channel longer than this has almost certainly crashed.
#: The lock is reclaimed rather than deadlocking every later action.
DEFAULT_MAX_HOLD_MS = 2500.0

#: Beyond this the user is treated as away rather than merely idle.
DEFAULT_ABSENT_AFTER_MS = 300_000.0

#: Below this many milliseconds since the last input, a keyboard-ish reading is
#: called "typing" rather than merely "recent".
DEFAULT_TYPING_WINDOW_MS = 250.0


class InputChannel(str, Enum):
    """Who owns the shared input stream right now."""

    USER_INPUT = "user_input"      # the human is driving; JARVIS keeps its hands off
    JARVIS_INPUT = "jarvis_input"  # a JARVIS gesture holds the channel
    SHARED_SAFE = "shared_safe"    # nobody is using it; injection is acceptable
    BLOCKED = "blocked"            # a gesture is in flight that injection would corrupt


@dataclass
class UserActivity:
    """One sample of what the human is doing.

    Everything here is inferred from OS counters, not from the application, so
    `typing` and `selection_active` are honest guesses: Windows reports *that*
    input happened and which buttons are down, never what the app made of it.
    """

    mouse_active: bool = False
    keyboard_active: bool = False
    typing: bool = False
    dragging: bool = False
    selection_active: bool = False
    foreground_window: Optional[str] = None
    #: Milliseconds since the last physical input event. 0.0 means "just now".
    last_input_ms: float = 0.0
    present: bool = True
    #: Where the reading came from, so a caller can tell a measurement from a
    #: conservative default.
    source: str = "unknown"

    @property
    def interacting(self) -> bool:
        """Is the user hands-on at this instant?"""
        return bool(
            self.typing
            or self.dragging
            or self.selection_active
            or self.keyboard_active
            or self.mouse_active
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mouse": self.mouse_active,
            "keyboard": self.keyboard_active,
            "typing": self.typing,
            "dragging": self.dragging,
            "selecting": self.selection_active,
            "window": self.foreground_window,
            "last_input_ms": round(self.last_input_ms, 1),
            "present": self.present,
            "source": self.source,
        }

    def describe(self) -> str:
        if self.dragging or self.selection_active:
            return "mid-drag or holding a selection"
        if self.typing:
            return "typing"
        if self.mouse_active:
            return "moving the mouse"
        if not self.present:
            return "away from the machine"
        return f"idle for {self.last_input_ms / 1000:.1f}s"


class UserActivityProbe:
    """Samples real user activity, or degrades to a conservative guess.

    On Windows this reads `GetLastInputInfo`, `GetForegroundWindow`,
    `GetCursorPos` and `GetAsyncKeyState` through ctypes - no extra dependency
    and no hook installed, because a global input hook would itself be a way of
    getting in the user's way.

    Anywhere else, or on any failure, `sample()` returns "unknown, assume the
    user is present and just touched the keyboard". Guessing the user is absent
    would license injection into someone's live typing; guessing they are here
    only costs a deferred action.

    `clock` and `sampler` are injectable so the arbitrator's rules can be tested
    without a desktop.
    """

    def __init__(
        self,
        clock: Optional[Callable[[], float]] = None,
        sampler: Optional[Callable[[], Any]] = None,
        typing_window_ms: float = DEFAULT_TYPING_WINDOW_MS,
        absent_after_ms: float = DEFAULT_ABSENT_AFTER_MS,
    ):
        self._clock = clock or time.monotonic
        self._sampler = sampler
        self._typing_window_ms = typing_window_ms
        self._absent_after_ms = absent_after_ms
        self._last_cursor: Optional[Tuple[int, int]] = None
        self.logger = logger

    # ---- sampling ----------------------------------------------------------

    def sample(self) -> UserActivity:
        """The current reading. Never raises."""
        if self._sampler is not None:
            try:
                reading = self._sampler()
            except Exception as e:
                self.logger.debug(f"injected sampler failed: {e}")
                return self._unknown("sampler-failed")
            if isinstance(reading, UserActivity):
                return reading
            if isinstance(reading, dict):
                try:
                    return UserActivity(**reading)
                except TypeError as e:
                    self.logger.debug(f"sampler returned unusable reading: {e}")
            return self._unknown("sampler-unusable")

        try:
            return self._sample_windows()
        except Exception as e:
            self.logger.debug(f"windows activity probe unavailable: {e}")
            return self._unknown("probe-unavailable")

    def _unknown(self, source: str) -> UserActivity:
        """The safe reading: someone is here, and they just used the machine."""
        return UserActivity(
            mouse_active=False,
            keyboard_active=False,
            typing=False,
            dragging=False,
            selection_active=False,
            foreground_window=None,
            last_input_ms=0.0,
            present=True,
            source=source,
        )

    def _sample_windows(self) -> UserActivity:
        import ctypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        class _LastInput(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

        class _Point(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        info = _LastInput()
        info.cbSize = ctypes.sizeof(_LastInput)
        if not user32.GetLastInputInfo(ctypes.byref(info)):
            raise OSError("GetLastInputInfo failed")
        last_input_ms = max(0.0, float(kernel32.GetTickCount() - info.dwTime))

        title: Optional[str] = None
        try:
            handle = user32.GetForegroundWindow()
            if handle:
                buffer = ctypes.create_unicode_buffer(512)
                user32.GetWindowTextW(handle, buffer, 512)
                title = buffer.value.strip() or None
        except Exception:
            pass

        # GetAsyncKeyState returns a SHORT whose high bit means "down right now".
        user32.GetAsyncKeyState.restype = ctypes.c_short
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]

        def _down(virtual_key: int) -> bool:
            try:
                return bool(user32.GetAsyncKeyState(virtual_key) & 0x8000)
            except Exception:
                return False

        left, right, middle = _down(0x01), _down(0x02), _down(0x04)

        moved = False
        try:
            point = _Point()
            if user32.GetCursorPos(ctypes.byref(point)):
                position = (int(point.x), int(point.y))
                moved = self._last_cursor is not None and position != self._last_cursor
                self._last_cursor = position
        except Exception:
            pass

        buttons_down = left or right or middle
        recent = last_input_ms <= self._typing_window_ms
        # Windows does not say *which* device produced the last input, so a
        # recent event with no button held and no pointer movement is read as
        # keyboard activity. That errs towards "the user is typing".
        keyboard_active = recent and not buttons_down and not moved

        return UserActivity(
            mouse_active=moved or buttons_down,
            keyboard_active=keyboard_active,
            typing=keyboard_active,
            dragging=left and moved,
            # A held left button is a drag-select in almost every application.
            # The real selection lives in the app and is only readable through
            # UI Automation, so this is deliberately an over-approximation.
            selection_active=left,
            foreground_window=title,
            last_input_ms=last_input_ms,
            present=last_input_ms < self._absent_after_ms,
            source="win32",
        )


@dataclass
class InteractionLock:
    """Exclusive, short-lived possession of the JARVIS control channel.

    Held for exactly one atomic gesture (a click, a hotkey, one typed string)
    and released immediately, so the user never waits on JARVIS to finish a
    batch of work before their own keystroke lands.
    """

    reason: str
    channel: InputChannel
    acquired_at: float
    target_window: Optional[str] = None
    released: bool = False
    _arbitrator: Any = field(default=None, repr=False, compare=False)

    @property
    def held(self) -> bool:
        return not self.released

    def held_ms(self, now: Optional[float] = None) -> float:
        current = now if now is not None else time.monotonic()
        return max(0.0, (current - self.acquired_at) * 1000.0)

    def release(self) -> None:
        if self._arbitrator is not None:
            self._arbitrator.release(self)
        else:
            self.released = True

    def __enter__(self) -> "InteractionLock":
        return self

    def __exit__(self, *exc_info) -> bool:
        self.release()
        return False


class InputArbitrator:
    """Decides whether JARVIS may touch the shared input stream, and when.

    The rules, in order:

    1. A gesture in flight on the user's side - a drag, a held selection -
       blocks injection outright. Injecting into a drag corrupts it.
    2. Input within `user_grace_ms` means the stream is theirs. Defer.
    3. If the target window is the window the user has focused *and* they have
       been interacting recently, defer even outside the grace window: their
       attention is there even when their hands pause.
    4. Otherwise the channel is free, and a caller may hold it for one gesture.

    Every one of these rules exists only for the OS-input fallback. A UI
    Automation invoke or a browser DOM click needs none of it, because it never
    enters the shared stream in the first place.
    """

    def __init__(
        self,
        probe: Optional[UserActivityProbe] = None,
        user_grace_ms: float = DEFAULT_GRACE_MS,
        focus_interaction_ms: float = DEFAULT_FOCUS_INTERACTION_MS,
        max_hold_ms: float = DEFAULT_MAX_HOLD_MS,
        clock: Optional[Callable[[], float]] = None,
    ):
        self.probe = probe or UserActivityProbe()
        self.user_grace_ms = user_grace_ms
        self.focus_interaction_ms = focus_interaction_ms
        self.max_hold_ms = max_hold_ms
        self._clock = clock or time.monotonic
        #: A Condition rather than a bare Lock: waiters must be woken the
        #: instant a gesture finishes rather than polling for it.
        self._guard = threading.Condition(threading.Lock())
        self._holder: Optional[InteractionLock] = None
        self.injections_allowed = 0
        self.injections_deferred = 0
        self.logger = logger

    # ---- decisions ---------------------------------------------------------

    def may_inject(
        self,
        target_window: Optional[str] = None,
        activity: Optional[UserActivity] = None,
    ) -> Tuple[bool, str]:
        """May JARVIS put synthetic input into the shared stream right now?

        Returns the decision and a human-readable reason, because "JARVIS did
        nothing" is only acceptable if it can say why.
        """
        reading = activity if activity is not None else self.probe.sample()

        if reading.dragging or reading.selection_active:
            return False, f"user is {reading.describe()}"

        if reading.last_input_ms < self.user_grace_ms:
            return (
                False,
                f"user input {reading.last_input_ms:.0f}ms ago "
                f"(grace {self.user_grace_ms:.0f}ms)",
            )

        if (
            target_window
            and _same_window(target_window, reading.foreground_window)
            and reading.present
            and reading.last_input_ms < self.focus_interaction_ms
        ):
            return (
                False,
                f"{reading.foreground_window!r} is the window the user is working in",
            )

        return True, f"user idle for {reading.last_input_ms / 1000:.1f}s"

    def state(self) -> InputChannel:
        """Who owns the shared input stream at this instant."""
        reading = self.probe.sample()

        # A user gesture in flight outranks everything, including a lock JARVIS
        # already holds: the caller should abort rather than finish over them.
        if reading.dragging or reading.selection_active:
            return InputChannel.BLOCKED

        with self._guard:
            if self._holder is not None and self._holder.held:
                return InputChannel.JARVIS_INPUT

        if reading.last_input_ms < self.user_grace_ms or reading.typing:
            return InputChannel.USER_INPUT

        return InputChannel.SHARED_SAFE

    # ---- the lock ----------------------------------------------------------

    def acquire(
        self,
        reason: str,
        timeout: float = 1.0,
        target_window: Optional[str] = None,
    ) -> Optional[InteractionLock]:
        """Take the channel for one atomic gesture, or return None.

        None is a normal outcome, not an error: it means the user is using
        their own machine, and the action should be retried later or routed to
        a semantic channel instead.
        """
        allowed, why = self.may_inject(target_window)
        if not allowed:
            self._count_deferred(reason, why)
            return None

        lock = InteractionLock(
            reason=reason,
            channel=InputChannel.JARVIS_INPUT,
            acquired_at=self._clock(),
            target_window=target_window,
            _arbitrator=self,
        )

        if not self._take_slot(lock, timeout):
            self._count_deferred(reason, "another JARVIS gesture holds the channel")
            return None

        with self._guard:
            self.injections_allowed += 1
        self.logger.debug(f"input channel acquired for {reason!r}: {why}")
        return lock

    def _take_slot(self, lock: InteractionLock, timeout: float) -> bool:
        # Deadlines are measured against the real clock because Condition.wait
        # sleeps in real time; the injectable clock only stamps hold duration.
        deadline = time.monotonic() + max(0.0, timeout)
        with self._guard:
            while self._holder is not None and self._holder.held:
                if self._holder.held_ms(self._clock()) >= self.max_hold_ms:
                    self.logger.warning(
                        f"reclaiming a stale input lock held for "
                        f"{self._holder.reason!r}"
                    )
                    self._holder.released = True
                    self._holder = None
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._guard.wait(min(remaining, 0.05))
            self._holder = lock
            return True

    def release(self, lock: InteractionLock) -> None:
        """Give the channel back. Idempotent, and safe from any thread."""
        with self._guard:
            lock.released = True
            if self._holder is lock:
                self._holder = None
                self._guard.notify_all()

    def _count_deferred(self, reason: str, why: str) -> None:
        with self._guard:
            self.injections_deferred += 1
        self.logger.info(f"deferred {reason!r}: {why}")

    # ---- reporting ---------------------------------------------------------

    @property
    def busy(self) -> bool:
        with self._guard:
            return self._holder is not None and self._holder.held

    def counters(self) -> Dict[str, int]:
        with self._guard:
            return {
                "injections_allowed": self.injections_allowed,
                "injections_deferred": self.injections_deferred,
            }

    def report(self) -> Dict[str, Any]:
        """An honest summary for the operator."""
        return {
            **self.counters(),
            "state": self.state().value,
            "grace_ms": self.user_grace_ms,
            "activity": self.probe.sample().to_dict(),
            "caveat": (
                "OS input injection shares one system cursor and one keyboard "
                "queue with the user. There is no second cursor."
            ),
        }


def _same_window(wanted: Optional[str], actual: Optional[str]) -> bool:
    """Loose title match - window titles carry document names and change often."""
    if not wanted or not actual:
        return False
    left, right = wanted.strip().lower(), actual.strip().lower()
    return bool(left) and bool(right) and (left in right or right in left)
