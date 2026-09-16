"""How closely JARVIS is watching, and whether it may speak up unasked.

A perceiver that samples at a fixed rate is wrong twice: too fast when the
user is away (burns CPU for nothing) and too slow when they are mid-dialog
with something JARVIS just changed (misses the moment that mattered). This
model instead tracks one thing - attention - derived from what the user and
the running task are doing, and everything else (poll cadence, whether it is
safe to interrupt) reads off that.

Hysteresis matters here as much as the levels themselves: a user who glances
away for one sample and back has not changed their attention, and a model that
relabels itself every sample would make `may_inject_foreground` flicker,
which is worse than being a little slow to react.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Callable, Optional, Tuple

logger = logging.getLogger("jarvis.perception.attention")

#: Minimum time a level must be held before another sample can move off it.
DEFAULT_MIN_DWELL_MS = 400.0


class Attention(str, Enum):
    """How engaged the user (and the running task) currently are."""

    BACKGROUND = "background"  # nobody here, nothing running
    NORMAL = "normal"  # user present, elsewhere
    TASK_FOCUSED = "task_focused"  # a task is running, user may not be watching
    USER_INTERACTING = "user_interacting"  # user is actively using the target window
    HIGH_ATTENTION = "high_attention"  # a moment that needs fast, careful sampling

    @property
    def sample_interval_ms(self) -> float:
        """Polling cadence for this level. Cheap when BACKGROUND, fast when
        HIGH_ATTENTION - this is the CPU win."""
        return {
            "background": 5000.0,
            "normal": 2000.0,
            "task_focused": 1000.0,
            "user_interacting": 500.0,
            "high_attention": 150.0,
        }[self.value]


@dataclass
class AttentionState:
    """The current level, why it was chosen, and how long it has held."""

    level: Attention
    reason: str
    since: datetime
    target_window: Optional[str] = None

    def dwell_ms(self, now: Optional[datetime] = None) -> float:
        return ((now or datetime.now()) - self.since).total_seconds() * 1000.0


class AttentionModel:
    """Turns raw signals into a hysteresis-stabilised AttentionState.

    Signals are trusted as given - this does not itself read input devices or
    window state; callers (presence, governor, the runtime loop) feed it what
    they already know. That keeps it trivially testable and keeps one clock in
    charge of "how long has this level held".
    """

    def __init__(
        self,
        min_dwell_ms: float = DEFAULT_MIN_DWELL_MS,
        clock: Callable[[], datetime] = datetime.now,
    ):
        self.min_dwell_ms = min_dwell_ms
        self._clock = clock
        self._jarvis_speaking = False
        now = self._clock()
        self._state = AttentionState(
            level=Attention.BACKGROUND, reason="initial state", since=now, target_window=None
        )
        self.logger = logger

    @property
    def state(self) -> AttentionState:
        return self._state

    def observe(
        self,
        *,
        user_active: bool,
        user_in_target_window: bool,
        task_active: bool,
        ui_transition: bool,
        jarvis_speaking: bool = False,
        target_window: Optional[str] = None,
    ) -> AttentionState:
        """Fold in one sample, returning the (possibly unchanged) state.

        `ui_transition` means "something on screen just changed shape" (a
        dialog opened, a page navigated) - distinct from `task_active`, which
        means "JARVIS itself is mid-task".
        """
        self._jarvis_speaking = jarvis_speaking
        desired, reason = self._desired_level(
            user_active, user_in_target_window, task_active, ui_transition, jarvis_speaking
        )
        now = self._clock()

        if desired is self._state.level:
            # Same level: refresh reason/window, but `since` (and therefore
            # dwell time) is untouched - staying put is not a transition.
            self._state = AttentionState(
                level=desired,
                reason=reason,
                since=self._state.since,
                target_window=target_window if target_window is not None else self._state.target_window,
            )
            return self._state

        dwell = self._state.dwell_ms(now)
        if dwell < self.min_dwell_ms:
            # Hysteresis: too soon since the last change to leave this level,
            # even though the raw signals now point elsewhere.
            self.logger.debug(
                f"Attention held at {self._state.level.value} "
                f"(dwell {dwell:.0f}ms < {self.min_dwell_ms:.0f}ms, wanted {desired.value})"
            )
            return self._state

        self.logger.info(f"Attention {self._state.level.value} -> {desired.value} ({reason})")
        self._state = AttentionState(
            level=desired,
            reason=reason,
            since=now,
            target_window=target_window if target_window is not None else self._state.target_window,
        )
        return self._state

    @staticmethod
    def _desired_level(
        user_active: bool,
        user_in_target_window: bool,
        task_active: bool,
        ui_transition: bool,
        jarvis_speaking: bool,
    ) -> Tuple[Attention, str]:
        if user_active and user_in_target_window and ui_transition:
            return Attention.HIGH_ATTENTION, "ui transition while user engaged with target window"
        if jarvis_speaking:
            return Attention.HIGH_ATTENTION, "jarvis speaking, watching for a barge-in"
        if user_active and user_in_target_window:
            return Attention.USER_INTERACTING, "user actively using the target window"
        if user_active and task_active:
            return Attention.TASK_FOCUSED, "task running while user is present"
        if user_active:
            return Attention.NORMAL, "user active, elsewhere"
        if task_active:
            return Attention.TASK_FOCUSED, "task running unattended"
        return Attention.BACKGROUND, "no user activity, no active task"

    # ---- consumers -----------------------------------------------------------

    def may_inject_foreground(self) -> Tuple[bool, str]:
        """Whether JARVIS may pop something in front of the user right now.

        False whenever the user is actively driving the target window - an
        unsolicited window steal mid-click or mid-keystroke is exactly the
        kind of "helpful" that erodes trust. Also false while JARVIS is
        already speaking, so it does not interrupt itself.
        """
        if self._state.level is Attention.USER_INTERACTING:
            return False, "user is actively interacting with the target window"
        if self._jarvis_speaking:
            return False, "jarvis is already speaking"
        return True, f"safe to interject at attention={self._state.level.value}"

    def sample_interval_ms(self) -> float:
        """Cadence the perceiver should poll at, given current attention."""
        return self._state.level.sample_interval_ms
