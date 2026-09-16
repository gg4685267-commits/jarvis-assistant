"""Tests for the priority scheduler: ordering, preemption, and anti-starvation.

Sleeps are kept in the tens of milliseconds so the suite stays fast; timing
assertions use generous margins rather than exact figures, since the actual
numbers depend on how quickly the event loop gets scheduled by the OS.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.scheduler.priority import (
    Priority,
    PriorityScheduler,
    ScheduledWork,
)


async def _record(store: list, name: str) -> None:
    store.append(name)


# ---- ordering ---------------------------------------------------------------


async def until(predicate, timeout=1.0):
    """Poll instead of sleeping a fixed time: Windows timers tick at ~15 ms."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.002)


@pytest.mark.asyncio
async def test_strictly_higher_priority_runs_first():
    order: list = []
    scheduler = PriorityScheduler(aging_interval_s=10.0)  # aging irrelevant here

    scheduler.submit(
        ScheduledWork(Priority.P3_SUGGESTION, "p3", lambda: _record(order, "p3"))
    )
    scheduler.submit(
        ScheduledWork(Priority.P0_USER_COMMAND, "p0", lambda: _record(order, "p0"))
    )
    scheduler.submit(
        ScheduledWork(
            Priority.P2_APPROVED_AUTOMATION, "p2", lambda: _record(order, "p2")
        )
    )

    scheduler.start()
    await asyncio.sleep(0.05)
    await scheduler.stop()

    assert order == ["p0", "p2", "p3"]


@pytest.mark.asyncio
async def test_fifo_within_same_priority():
    order: list = []
    scheduler = PriorityScheduler(aging_interval_s=10.0)

    for name in ("a", "b", "c"):
        scheduler.submit(
            ScheduledWork(
                Priority.P2_APPROVED_AUTOMATION,
                name,
                (lambda n=name: _record(order, n)),
            )
        )

    scheduler.start()
    await asyncio.sleep(0.05)
    await scheduler.stop()

    assert order == ["a", "b", "c"]


# ---- preemption ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_preempts_running_p4_and_p4_resumes_afterward():
    events: list = []
    calls = 0
    completed = asyncio.Event()
    scheduler = PriorityScheduler(aging_interval_s=10.0)

    async def slow_background():
        nonlocal calls
        calls += 1
        events.append("p4-start")
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            events.append("p4-cancelled")
            raise
        else:
            events.append("p4-done")
            completed.set()

    async def quick_command():
        events.append("p0-ran")

    scheduler.submit(
        ScheduledWork(Priority.P4_BACKGROUND, "bg", slow_background, cancellable=True)
    )
    scheduler.start()
    await until(lambda: "p4-start" in events)

    assert events == ["p4-start"]
    assert calls == 1

    scheduler.submit(ScheduledWork(Priority.P0_USER_COMMAND, "cmd", quick_command))
    await until(lambda: "p0-ran" in events)

    assert "p4-cancelled" in events
    assert "p0-ran" in events
    assert events.index("p0-ran") > events.index("p4-cancelled")

    await until(completed.is_set)
    await scheduler.stop()

    assert completed.is_set(), "preempted work must have resumed and completed"
    assert calls == 2, "resuming re-invokes coro_factory from scratch"

    stats = scheduler.stats()
    assert stats.preemptions == 1


@pytest.mark.asyncio
async def test_non_cancellable_work_is_not_preempted():
    events: list = []
    scheduler = PriorityScheduler(aging_interval_s=10.0)

    async def stubborn():
        events.append("stubborn-start")
        await asyncio.sleep(0.03)
        events.append("stubborn-done")

    async def urgent():
        events.append("urgent-ran")

    scheduler.submit(
        ScheduledWork(Priority.P4_BACKGROUND, "bg", stubborn, cancellable=False)
    )
    scheduler.start()
    await until(lambda: "stubborn-start" in events)

    scheduler.submit(ScheduledWork(Priority.P0_USER_COMMAND, "cmd", urgent))
    await until(lambda: "urgent-ran" in events)
    await scheduler.stop()

    # Non-cancellable work must finish uninterrupted before urgent work runs.
    assert events == ["stubborn-start", "stubborn-done", "urgent-ran"]
    assert scheduler.stats().preemptions == 0


# ---- anti-starvation ------------------------------------------------------


@pytest.mark.asyncio
async def test_aging_prevents_starvation():
    order: list = []
    scheduler = PriorityScheduler(aging_interval_s=0.02)

    scheduler.submit(
        ScheduledWork(Priority.P4_BACKGROUND, "bg", lambda: _record(order, "bg"))
    )
    # Some P2 work is already queued too, so the first pick is a real choice,
    # not just "bg was the only thing in the queue".
    for i in range(3):
        scheduler.submit(
            ScheduledWork(
                Priority.P2_APPROVED_AUTOMATION,
                f"p2-{i}",
                (lambda i=i: _record(order, f"p2-{i}")),
            )
        )

    scheduler.start()

    # A steady stream of P2 work keeps arriving while "bg" waits and ages.
    for i in range(3, 20):
        scheduler.submit(
            ScheduledWork(
                Priority.P2_APPROVED_AUTOMATION,
                f"p2-{i}",
                (lambda i=i: _record(order, f"p2-{i}")),
            )
        )
        # Windows' event-loop clock resolves at ~15.6 ms, so anything shorter
        # than that is treated as "already due" and the stream would fire as
        # one burst that ages nothing. Sleep one aging interval per submit.
        await asyncio.sleep(0.02)

    await asyncio.sleep(0.05)
    await scheduler.stop()

    assert "bg" in order
    # It must not have been starved to the very end of the P2 stream.
    assert order.index("bg") < len(order) - 3, (
        "aging must let background work run before a steady stream of "
        "higher-priority work exhausts the queue"
    )


# ---- cancellation -----------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_by_id_removes_queued_work():
    ran: list = []
    scheduler = PriorityScheduler(aging_interval_s=10.0)

    work_id = scheduler.submit(
        ScheduledWork(Priority.P3_SUGGESTION, "x", lambda: _record(ran, "x"))
    )
    assert scheduler.cancel(work_id) is True
    assert scheduler.cancel(work_id) is False, "cannot cancel the same id twice"
    assert scheduler.cancel("does-not-exist") is False

    scheduler.start()
    await asyncio.sleep(0.02)
    await scheduler.stop()

    assert ran == []
    assert scheduler.stats().cancelled[Priority.P3_SUGGESTION] == 1


@pytest.mark.asyncio
async def test_cancel_by_id_stops_currently_running_work():
    events: list = []
    scheduler = PriorityScheduler(aging_interval_s=10.0)

    async def long_running():
        events.append("start")
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    work_id = scheduler.submit(
        ScheduledWork(Priority.P1_ACTIVE_TASK, "long", long_running)
    )
    scheduler.start()
    await asyncio.sleep(0.01)

    assert scheduler.cancel(work_id) is True
    await asyncio.sleep(0.01)
    await scheduler.stop()

    assert events == ["start", "cancelled"]
    assert scheduler.stats().cancelled[Priority.P1_ACTIVE_TASK] == 1


# ---- stats --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stats_track_submitted_completed_and_wait_time():
    scheduler = PriorityScheduler(aging_interval_s=10.0)

    async def noop():
        pass

    scheduler.submit(ScheduledWork(Priority.P1_ACTIVE_TASK, "a", noop))
    scheduler.submit(ScheduledWork(Priority.P1_ACTIVE_TASK, "b", noop))
    scheduler.start()
    await asyncio.sleep(0.02)
    await scheduler.stop()

    stats = scheduler.stats()
    assert stats.submitted[Priority.P1_ACTIVE_TASK] == 2
    assert stats.completed[Priority.P1_ACTIVE_TASK] == 2
    assert stats.preemptions == 0
    assert stats.avg_wait_ms[Priority.P1_ACTIVE_TASK] >= 0.0
    assert scheduler.pending() == 0
