"""The arbitrator's whole job is to lose gracefully to the human.

These tests pin the rules that matter when JARVIS and a person reach for the
same keyboard: the user's grace window is honoured, an in-flight drag is never
injected into, the lock is genuinely exclusive across threads, and every
deferral is counted so the assistant can say what it did not do.

No real input is generated anywhere here - the activity probe is injected.
"""

from __future__ import annotations

import threading
import time

import pytest

from jarvis.control.arbitrator import (
    DEFAULT_GRACE_MS,
    InputArbitrator,
    InputChannel,
    InteractionLock,
    UserActivity,
    UserActivityProbe,
)


def probe(**activity) -> UserActivityProbe:
    """A probe that always reports one fixed reading."""
    reading = UserActivity(**activity)
    return UserActivityProbe(sampler=lambda: reading)


def idle_probe(last_input_ms: float = 30_000.0) -> UserActivityProbe:
    return probe(last_input_ms=last_input_ms, present=True)


# ---- the user wins ---------------------------------------------------------


def test_user_typing_blocks_injection():
    arbitrator = InputArbitrator(
        probe=probe(last_input_ms=80.0, typing=True, keyboard_active=True)
    )

    allowed, why = arbitrator.may_inject()

    assert allowed is False
    assert "80ms ago" in why
    assert arbitrator.state() is InputChannel.USER_INPUT
    assert arbitrator.acquire("click Save", timeout=0.05) is None
    assert arbitrator.injections_deferred == 1
    assert arbitrator.injections_allowed == 0


def test_user_mid_drag_is_blocked_outright():
    arbitrator = InputArbitrator(
        probe=probe(last_input_ms=5_000.0, dragging=True, selection_active=True)
    )

    allowed, why = arbitrator.may_inject()

    # Old enough to clear the grace window, but a gesture is in flight.
    assert allowed is False
    assert "drag" in why or "selection" in why
    assert arbitrator.state() is InputChannel.BLOCKED


def test_grace_window_expires():
    reading = {"now": UserActivity(last_input_ms=100.0, typing=True)}
    arbitrator = InputArbitrator(probe=UserActivityProbe(sampler=lambda: reading["now"]))

    assert arbitrator.may_inject()[0] is False

    reading["now"] = UserActivity(last_input_ms=DEFAULT_GRACE_MS + 1.0)
    allowed, why = arbitrator.may_inject()

    assert allowed is True
    assert "idle" in why
    assert arbitrator.state() is InputChannel.SHARED_SAFE


def test_the_window_the_user_is_working_in_is_left_alone():
    arbitrator = InputArbitrator(
        probe=probe(last_input_ms=1_500.0, foreground_window="notes.txt - Notepad")
    )

    blocked, why = arbitrator.may_inject(target_window="Notepad")
    allowed, _ = arbitrator.may_inject(target_window="Calculator")

    # Past the grace window, so the stream is free - but not for *their* window.
    assert blocked is False
    assert "working in" in why
    assert allowed is True


def test_an_absent_user_does_not_hold_their_focused_window():
    arbitrator = InputArbitrator(
        probe=probe(
            last_input_ms=600_000.0, foreground_window="notes.txt - Notepad", present=False
        )
    )

    allowed, _ = arbitrator.may_inject(target_window="Notepad")

    assert allowed is True


# ---- the lock --------------------------------------------------------------


def test_lock_is_a_context_manager_and_releases_immediately():
    arbitrator = InputArbitrator(probe=idle_probe())

    with arbitrator.acquire("press ctrl+s", timeout=0.2) as lock:
        assert isinstance(lock, InteractionLock)
        assert lock.held is True
        assert arbitrator.busy is True
        assert arbitrator.state() is InputChannel.JARVIS_INPUT

    assert lock.held is False
    assert arbitrator.busy is False
    assert arbitrator.state() is InputChannel.SHARED_SAFE


def test_release_is_idempotent():
    arbitrator = InputArbitrator(probe=idle_probe())
    lock = arbitrator.acquire("one gesture", timeout=0.2)

    lock.release()
    lock.release()

    assert arbitrator.busy is False
    assert arbitrator.injections_allowed == 1


def test_lock_is_exclusive_across_threads():
    arbitrator = InputArbitrator(probe=idle_probe())
    first = arbitrator.acquire("gesture one", timeout=0.2)
    assert first is not None

    contended = []

    def contend():
        contended.append(arbitrator.acquire("gesture two", timeout=0.15))

    thread = threading.Thread(target=contend)
    thread.start()
    thread.join(3.0)

    assert thread.is_alive() is False
    assert contended == [None], "two threads held the input channel at once"
    assert arbitrator.injections_deferred == 1

    first.release()
    second = arbitrator.acquire("gesture three", timeout=0.2)

    assert second is not None
    second.release()
    assert arbitrator.injections_allowed == 2


def test_a_waiter_is_woken_when_the_gesture_finishes():
    arbitrator = InputArbitrator(probe=idle_probe())
    held = arbitrator.acquire("long gesture", timeout=0.2)
    assert held is not None

    def release_soon():
        time.sleep(0.05)
        held.release()

    threading.Thread(target=release_soon).start()
    started = time.monotonic()
    lock = arbitrator.acquire("queued gesture", timeout=2.0)

    assert lock is not None
    assert time.monotonic() - started < 1.5
    lock.release()


def test_a_stale_lock_is_reclaimed_rather_than_deadlocking():
    arbitrator = InputArbitrator(probe=idle_probe(), max_hold_ms=1.0)
    abandoned = arbitrator.acquire("gesture that crashed", timeout=0.2)
    assert abandoned is not None
    time.sleep(0.02)

    recovered = arbitrator.acquire("the next gesture", timeout=0.2)

    assert recovered is not None
    recovered.release()


# ---- counters and reporting ------------------------------------------------


def test_counters_track_allowed_and_deferred_separately():
    reading = {"now": UserActivity(last_input_ms=30_000.0)}
    arbitrator = InputArbitrator(probe=UserActivityProbe(sampler=lambda: reading["now"]))

    arbitrator.acquire("gesture one", timeout=0.2).release()
    arbitrator.acquire("gesture two", timeout=0.2).release()
    reading["now"] = UserActivity(last_input_ms=10.0, typing=True)
    assert arbitrator.acquire("gesture three", timeout=0.05) is None

    assert arbitrator.counters() == {
        "injections_allowed": 2,
        "injections_deferred": 1,
    }


def test_report_states_the_shared_cursor_honestly():
    report = InputArbitrator(probe=idle_probe()).report()

    assert report["injections_allowed"] == 0
    assert "no second cursor" in report["caveat"].lower()
    assert report["state"] == InputChannel.SHARED_SAFE.value


# ---- the probe -------------------------------------------------------------


def test_a_failing_probe_assumes_the_user_is_present():
    def explode():
        raise RuntimeError("no desktop here")

    reading = UserActivityProbe(sampler=explode).sample()

    assert reading.present is True
    assert reading.last_input_ms == 0.0
    assert reading.source == "sampler-failed"
    # And that conservative reading blocks injection, rather than licensing it.
    assert InputArbitrator(probe=UserActivityProbe(sampler=explode)).may_inject()[0] is False


def test_a_dict_reading_is_accepted():
    reading = UserActivityProbe(sampler=lambda: {"last_input_ms": 4_000.0}).sample()

    assert reading.last_input_ms == 4_000.0
    assert reading.present is True


def test_the_real_probe_never_raises_on_any_machine():
    reading = UserActivityProbe().sample()

    assert isinstance(reading, UserActivity)
    assert reading.source in {"win32", "probe-unavailable"}
    assert isinstance(reading.describe(), str)


@pytest.mark.parametrize(
    "activity, expected",
    [
        (dict(last_input_ms=30_000.0), InputChannel.SHARED_SAFE),
        (dict(last_input_ms=10.0, typing=True), InputChannel.USER_INPUT),
        (dict(last_input_ms=9_000.0, dragging=True), InputChannel.BLOCKED),
    ],
)
def test_state_names_the_owner_of_the_input_stream(activity, expected):
    assert InputArbitrator(probe=probe(**activity)).state() is expected
