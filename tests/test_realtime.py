"""A fixed-rate loop is only worth having if it holds its rate under load.

Timing is tested against an injected clock wherever the property is logical
(drift, overrun, skip-vs-catch-up), and against the real clock only where the
deliverable genuinely is a wall-clock measurement. Those real-clock tests
assert bounds loose enough to survive a non-realtime OS, because a tight
wall-clock assertion on Windows is a flaky test pretending to be a standard.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from jarvis.realtime import (
    DEFAULT_HZ,
    DeadlineClock,
    EventChannel,
    Latest,
    Overrun,
    TickLoop,
)


class Clock:
    """Hand-wound monotonic clock in seconds."""

    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds

    def advance_ms(self, ms):
        self.t += ms / 1000.0


# ---------------------------------------------------------------------------
# deadline scheduling
# ---------------------------------------------------------------------------


def test_the_period_matches_the_requested_rate():
    assert DeadlineClock(hz=30).period_ms == pytest.approx(33.333, abs=0.01)


def test_a_non_positive_rate_is_rejected():
    with pytest.raises(ValueError):
        DeadlineClock(hz=0)


def test_the_schedule_does_not_drift_when_work_takes_time():
    """The bug in the naive loop: sleeping FOR a period, not UNTIL a deadline."""
    c = Clock()
    clock = DeadlineClock(hz=100, now=c)   # 10 ms period
    clock.start()
    for _ in range(10):
        c.advance(clock.wait_time())       # sleep until the deadline
        clock.tick()
        c.advance(0.004)                   # 4 ms of work
    intervals = clock.stats.intervals_ms
    assert all(i == pytest.approx(10.0, abs=0.001) for i in intervals), (
        "work duration must not leak into the interval"
    )


def test_wait_time_is_never_negative():
    c = Clock()
    clock = DeadlineClock(hz=30, now=c)
    clock.start()
    c.advance(10.0)
    assert clock.wait_time() == 0.0


def test_an_overrun_skips_forward_instead_of_bursting():
    """A late frame is worthless; catching up would process stale data."""
    c = Clock()
    clock = DeadlineClock(hz=100, overrun=Overrun.SKIP, now=c)
    clock.start()
    c.advance(clock.wait_time())
    clock.tick()
    c.advance(0.055)                       # 55 ms: five periods late
    dropped = clock.tick()
    assert dropped >= 4
    assert clock.stats.overruns == 1
    assert clock.wait_time() > 0, "must land on a FUTURE deadline, not fire instantly"


def test_catch_up_mode_does_not_skip():
    c = Clock()
    clock = DeadlineClock(hz=100, overrun=Overrun.CATCH_UP, now=c)
    clock.start()
    c.advance(clock.wait_time())
    clock.tick()
    c.advance(0.055)
    assert clock.tick() == 0
    assert clock.stats.dropped == 0


def test_work_near_the_budget_is_flagged_before_it_overruns():
    clock = DeadlineClock(hz=30)
    assert clock.record_work(0.005) is True
    assert clock.record_work(0.030) is False, "90% of a 33ms period is at risk"
    assert clock.stats.at_risk == 1


def test_stats_report_the_achieved_rate_from_measured_intervals():
    c = Clock()
    clock = DeadlineClock(hz=50, now=c)
    clock.start()
    for _ in range(20):
        c.advance(clock.wait_time())
        clock.tick()
    assert clock.stats.achieved_hz == pytest.approx(50.0, abs=0.5)
    assert clock.stats.jitter_ms(clock.period_ms) == pytest.approx(0.0, abs=0.001)


def test_stats_are_empty_rather_than_dividing_by_zero():
    clock = DeadlineClock(hz=30)
    payload = clock.stats.to_dict(clock.period_ms)
    assert payload["achieved_hz"] == 0.0
    assert payload["interval_p95_ms"] == 0.0


# ---------------------------------------------------------------------------
# Latest: newest wins
# ---------------------------------------------------------------------------


def test_latest_keeps_only_the_newest_value():
    slot = Latest()
    for i in range(100):
        slot.put(i)
    assert slot.get().value == 99


def test_latest_counts_what_the_consumer_missed():
    """The honest measure of how far behind a reader is running."""
    slot = Latest()
    for i in range(10):
        slot.put(i)
    assert slot.superseded == 9
    assert slot.stats()["drop_ratio"] == pytest.approx(0.9)


def test_reading_clears_the_superseded_pressure():
    slot = Latest()
    slot.put(1)
    slot.take()
    slot.put(2)
    assert slot.superseded == 0


def test_take_returns_a_value_only_once():
    slot = Latest()
    slot.put("x")
    assert slot.take().value == "x"
    assert slot.take() is None


def test_get_does_not_consume():
    slot = Latest()
    slot.put("x")
    assert slot.get().value == "x"
    assert slot.get().value == "x"


def test_an_empty_slot_returns_none_not_an_error():
    assert Latest().get() is None
    assert Latest().take() is None


def test_values_carry_an_age():
    slot = Latest()
    slot.put("x")
    assert slot.get().age_ms() >= 0.0


def test_latest_is_safe_to_write_from_threads():
    slot = Latest()
    def writer(base):
        for i in range(200):
            slot.put(base + i)
    threads = [threading.Thread(target=writer, args=(b,)) for b in (0, 1000, 2000)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert slot.writes == 600
    assert slot.get() is not None


@pytest.mark.asyncio
async def test_a_consumer_can_await_the_next_value():
    slot = Latest()
    slot.bind()

    async def produce():
        await asyncio.sleep(0.01)
        slot.put("arrived")

    asyncio.ensure_future(produce())
    got = await slot.wait(timeout=1.0)
    assert got is not None and got.value == "arrived"


@pytest.mark.asyncio
async def test_waiting_times_out_rather_than_hanging():
    slot = Latest()
    slot.bind()
    assert await slot.wait(timeout=0.05) is None


@pytest.mark.asyncio
async def test_a_value_published_before_the_wait_is_not_missed():
    slot = Latest()
    slot.bind()
    slot.put("early")
    assert (await slot.wait(timeout=0.5)).value == "early"


# ---------------------------------------------------------------------------
# EventChannel: bounded, drop-counted
# ---------------------------------------------------------------------------


def test_events_are_delivered_in_order_without_a_loop():
    ch = EventChannel(capacity=8)
    for i in range(3):
        ch.put(i)
    assert [s.value for s in ch.drain()] == [0, 1, 2]


def test_a_full_channel_drops_the_oldest_and_counts_it():
    """Unbounded would be a memory leak with good manners."""
    ch = EventChannel(capacity=3)
    for i in range(6):
        ch.put(i)
    assert ch.dropped == 3
    assert len(ch.drain()) == 3


def test_drop_ratio_is_reported():
    ch = EventChannel(capacity=2)
    for i in range(10):
        ch.put(i)
    assert ch.stats()["drop_ratio"] > 0


@pytest.mark.asyncio
async def test_the_channel_bridges_a_thread_to_the_event_loop():
    ch = EventChannel(capacity=16)
    ch.bind()
    threading.Thread(target=lambda: [ch.put(i) for i in range(5)]).start()
    seen = []
    for _ in range(5):
        item = await ch.get(timeout=1.0)
        if item is not None:
            seen.append(item.value)
    assert sorted(seen) == [0, 1, 2, 3, 4]
    ch.close()


@pytest.mark.asyncio
async def test_getting_from_an_empty_channel_times_out():
    ch = EventChannel()
    ch.bind()
    assert await ch.get(timeout=0.05) is None
    ch.close()


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_loop_runs_the_requested_number_of_ticks():
    seen = []
    loop = TickLoop(lambda n: seen.append(n), hz=200)
    await loop.start(max_ticks=5)
    assert len(seen) == 5


@pytest.mark.asyncio
async def test_the_loop_accepts_async_work():
    seen = []

    async def work(n):
        await asyncio.sleep(0)
        seen.append(n)

    loop = TickLoop(work, hz=200)
    await loop.start(max_ticks=4)
    assert len(seen) == 4


@pytest.mark.asyncio
async def test_a_raising_tick_does_not_end_the_loop():
    calls = []

    def work(n):
        calls.append(n)
        raise ValueError("bad tick")

    loop = TickLoop(work, hz=200)
    await loop.start(max_ticks=3)
    assert len(calls) == 3
    assert loop.state.failed_ticks == 3
    assert "ValueError" in loop.state.last_error


@pytest.mark.asyncio
async def test_a_hung_tick_is_cancelled_rather_than_wedging_the_loop():
    async def hang(n):
        await asyncio.sleep(30)

    loop = TickLoop(hang, hz=200)   # 5ms period, 4x budget = 20ms
    await loop.start(max_ticks=2)
    assert loop.state.cancelled_ticks == 2


@pytest.mark.asyncio
async def test_stopping_is_prompt():
    loop = TickLoop(lambda n: None, hz=5)   # 200ms period
    loop.start()
    await asyncio.sleep(0.05)
    await loop.stop()
    assert not loop.state.running


@pytest.mark.asyncio
async def test_starting_twice_is_refused():
    loop = TickLoop(lambda n: None, hz=50)
    loop.start()
    with pytest.raises(RuntimeError):
        loop.start()
    await loop.stop()


@pytest.mark.asyncio
async def test_the_loop_holds_its_rate_on_this_machine():
    """A real wall-clock measurement, with bounds loose enough to be honest.

    The deliverable is the number, not the promise: Windows' default timer
    granularity is ~15.6 ms, which is half a period at 30 Hz.
    """
    loop = TickLoop(lambda n: None, hz=DEFAULT_HZ)
    stats = await loop.run_for(1.0)
    assert 20.0 <= stats["achieved_hz"] <= 40.0
    assert stats["ticks"] >= 15
    assert stats["overruns"] == 0
    assert stats["failed_ticks"] == 0


@pytest.mark.asyncio
async def test_a_slow_tick_is_recorded_as_an_overrun_not_hidden():
    def slow(n):
        import time as _t
        _t.sleep(0.05)          # 50ms of work in a 10ms window

    loop = TickLoop(slow, hz=100)
    await loop.start(max_ticks=4)
    assert loop.clock.stats.overruns >= 1
    assert loop.clock.stats.dropped >= 1


@pytest.mark.asyncio
async def test_stats_name_the_loop_and_its_target():
    loop = TickLoop(lambda n: None, hz=30, name="perception")
    await loop.start(max_ticks=2)
    s = loop.stats()
    assert s["name"] == "perception"
    assert s["target_hz"] == 30
    assert s["period_ms"] == pytest.approx(33.333, abs=0.01)
