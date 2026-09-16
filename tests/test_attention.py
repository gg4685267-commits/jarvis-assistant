"""Tests for the attention model: level selection, hysteresis, and the two
things that actually depend on it - whether JARVIS may interrupt, and how
often it should even look.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from jarvis.perception.attention import Attention, AttentionModel, AttentionState


class FakeClock:
    """Deterministic, manually-advanced clock so hysteresis is testable
    without real sleeps."""

    def __init__(self, start: datetime = datetime(2024, 1, 1, 12, 0, 0)):
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += timedelta(milliseconds=ms)


# ---- all levels reachable ----------------------------------------------------


def test_all_five_attention_levels_are_reachable():
    clock = FakeClock()
    model = AttentionModel(min_dwell_ms=0, clock=clock)
    seen = set()

    def step(**kwargs) -> AttentionState:
        clock.advance(1000)
        state = model.observe(**kwargs)
        seen.add(state.level)
        return state

    step(user_active=False, user_in_target_window=False, task_active=False, ui_transition=False)
    step(user_active=True, user_in_target_window=False, task_active=False, ui_transition=False)
    step(user_active=False, user_in_target_window=False, task_active=True, ui_transition=False)
    step(user_active=True, user_in_target_window=True, task_active=False, ui_transition=False)
    step(user_active=True, user_in_target_window=True, task_active=False, ui_transition=True)

    assert seen == set(Attention)


def test_background_when_nobody_is_present_and_nothing_is_running():
    clock = FakeClock()
    model = AttentionModel(min_dwell_ms=0, clock=clock)
    state = model.observe(
        user_active=False, user_in_target_window=False, task_active=False, ui_transition=False
    )
    assert state.level is Attention.BACKGROUND


def test_jarvis_speaking_forces_high_attention():
    clock = FakeClock()
    model = AttentionModel(min_dwell_ms=0, clock=clock)
    clock.advance(10)
    state = model.observe(
        user_active=True,
        user_in_target_window=False,
        task_active=False,
        ui_transition=False,
        jarvis_speaking=True,
    )
    assert state.level is Attention.HIGH_ATTENTION


# ---- hysteresis ----------------------------------------------------------------


def test_hysteresis_holds_the_level_through_a_brief_flicker():
    clock = FakeClock()
    model = AttentionModel(min_dwell_ms=400, clock=clock)

    # Leave the initial BACKGROUND dwell and settle into NORMAL.
    clock.advance(500)
    settled = model.observe(
        user_active=True, user_in_target_window=False, task_active=False, ui_transition=False
    )
    assert settled.level is Attention.NORMAL

    # Two flickers toward USER_INTERACTING and back, both inside the 400ms
    # dwell window since the NORMAL transition - neither should stick.
    clock.advance(100)
    flicker1 = model.observe(
        user_active=True, user_in_target_window=True, task_active=False, ui_transition=False
    )
    assert flicker1.level is Attention.NORMAL, "flapped before min dwell elapsed"

    clock.advance(100)
    flicker2 = model.observe(
        user_active=True, user_in_target_window=False, task_active=False, ui_transition=False
    )
    assert flicker2.level is Attention.NORMAL, "flapped before min dwell elapsed"

    # Once the dwell has genuinely elapsed, a real, sustained signal change
    # is allowed through.
    clock.advance(400)
    settled_again = model.observe(
        user_active=True, user_in_target_window=True, task_active=False, ui_transition=False
    )
    assert settled_again.level is Attention.USER_INTERACTING


def test_dwell_time_resets_on_each_real_transition():
    clock = FakeClock()
    model = AttentionModel(min_dwell_ms=400, clock=clock)
    clock.advance(500)
    state1 = model.observe(
        user_active=True, user_in_target_window=False, task_active=False, ui_transition=False
    )
    since_after_first_move = state1.since

    # Staying at the same level does not reset `since` - dwell keeps counting
    # from the original transition, not from every sample.
    clock.advance(50)
    state2 = model.observe(
        user_active=True, user_in_target_window=False, task_active=False, ui_transition=False
    )
    assert state2.since == since_after_first_move


# ---- may_inject_foreground -----------------------------------------------------


def test_may_inject_foreground_is_false_while_user_interacting():
    clock = FakeClock()
    model = AttentionModel(min_dwell_ms=0, clock=clock)

    clock.advance(10)
    model.observe(
        user_active=True, user_in_target_window=True, task_active=False, ui_transition=False
    )
    assert model.state.level is Attention.USER_INTERACTING
    allowed, reason = model.may_inject_foreground()
    assert allowed is False
    assert reason

    clock.advance(10)
    model.observe(
        user_active=True, user_in_target_window=False, task_active=False, ui_transition=False
    )
    assert model.state.level is Attention.NORMAL
    allowed2, _ = model.may_inject_foreground()
    assert allowed2 is True


def test_may_inject_foreground_is_false_while_jarvis_is_speaking():
    clock = FakeClock()
    model = AttentionModel(min_dwell_ms=0, clock=clock)
    clock.advance(10)
    model.observe(
        user_active=True,
        user_in_target_window=False,
        task_active=False,
        ui_transition=False,
        jarvis_speaking=True,
    )
    allowed, reason = model.may_inject_foreground()
    assert allowed is False
    assert reason


# ---- sample_interval_ms ---------------------------------------------------------


def test_sample_interval_is_cheap_at_background_and_fast_at_high_attention():
    clock = FakeClock()
    model = AttentionModel(min_dwell_ms=0, clock=clock)
    background_interval = model.sample_interval_ms()
    assert background_interval == Attention.BACKGROUND.sample_interval_ms

    clock.advance(10)
    model.observe(
        user_active=True, user_in_target_window=True, task_active=False, ui_transition=True
    )
    assert model.state.level is Attention.HIGH_ATTENTION
    high_interval = model.sample_interval_ms()

    assert high_interval == Attention.HIGH_ATTENTION.sample_interval_ms
    assert high_interval < background_interval


def test_sample_interval_is_monotonically_cheaper_at_lower_attention():
    ordered = [
        Attention.HIGH_ATTENTION,
        Attention.USER_INTERACTING,
        Attention.TASK_FOCUSED,
        Attention.NORMAL,
        Attention.BACKGROUND,
    ]
    intervals = [level.sample_interval_ms for level in ordered]
    assert intervals == sorted(intervals)
