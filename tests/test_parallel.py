"""Tests for the bounded-concurrency DAG executor.

Sleeps are kept in the tens of milliseconds so the suite stays fast; timing
assertions use generous margins since exact wall-clock numbers depend on how
promptly the OS schedules the event loop.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.scheduler.parallel import (
    CancellationToken,
    DependencyError,
    ParallelExecutor,
    ParallelStep,
    StepState,
    plan_parallel_groups,
)


def _sleeper(name: str, seconds: float, order: list):
    async def run(token: CancellationToken):
        order.append(f"{name}-start")
        await asyncio.sleep(seconds)
        order.append(f"{name}-end")
        return name

    return run


# ---- concurrency ------------------------------------------------------------


@pytest.mark.asyncio
async def test_independent_steps_run_concurrently_not_sequentially():
    order: list = []
    steps = [
        ParallelStep(step_id=n, name=n, run=_sleeper(n, 0.08, order))
        for n in ("a", "b", "c")
    ]

    report = await ParallelExecutor().run(steps, max_concurrency=4)

    assert all(o.ok for o in report.results.values())
    # Sequential would be ~240ms; run concurrently it should land close to
    # the slowest single step (~80ms), not the sum of all three.
    assert report.wall_ms < 180
    assert report.speedup > 2


@pytest.mark.asyncio
async def test_max_concurrency_is_respected():
    active = 0
    peak = 0

    async def track(token):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1
        return "done"

    steps = [ParallelStep(str(i), str(i), track) for i in range(6)]

    report = await ParallelExecutor().run(steps, max_concurrency=2)

    assert peak <= 2, "must never run more than max_concurrency steps at once"
    assert all(o.ok for o in report.results.values())


# ---- dependency ordering ----------------------------------------------------


@pytest.mark.asyncio
async def test_dependent_chain_runs_in_order():
    order: list = []

    async def step_a(token):
        order.append("a")
        await asyncio.sleep(0.01)
        return "a"

    async def step_b(token):
        order.append("b")
        await asyncio.sleep(0.01)
        return "b"

    async def step_c(token):
        order.append("c")
        return "c"

    steps = [
        ParallelStep("a", "a", step_a),
        ParallelStep("b", "b", step_b, depends_on=("a",)),
        ParallelStep("c", "c", step_c, depends_on=("b",)),
    ]

    report = await ParallelExecutor().run(steps)

    assert order == ["a", "b", "c"]
    assert all(o.ok for o in report.results.values())


# ---- timeout and failure isolation ------------------------------------------


@pytest.mark.asyncio
async def test_per_step_timeout_kills_only_that_step():
    async def slow(token):
        await asyncio.sleep(1.0)
        return "should not get here"

    async def fast(token):
        await asyncio.sleep(0.01)
        return "fine"

    steps = [
        ParallelStep("slow", "slow", slow, timeout_s=0.03),
        ParallelStep("fast", "fast", fast),
    ]

    report = await ParallelExecutor().run(steps)

    assert report.results["slow"].state == StepState.TIMED_OUT
    assert report.results["fast"].ok
    assert report.results["fast"].result == "fine"
    assert report.timed_out == ["slow"]


@pytest.mark.asyncio
async def test_failure_cancels_only_its_dependents():
    ran: list = []

    async def boom(token):
        raise RuntimeError("kaboom")

    async def dependent(token):
        ran.append("dependent")
        return "should not run"

    async def sibling(token):
        await asyncio.sleep(0.01)
        ran.append("sibling")
        return "sibling ok"

    steps = [
        ParallelStep("boom", "boom", boom),
        ParallelStep("dependent", "dependent", dependent, depends_on=("boom",)),
        ParallelStep("sibling", "sibling", sibling),
    ]

    report = await ParallelExecutor().run(steps)

    assert report.results["boom"].state == StepState.FAILED
    assert report.results["dependent"].state == StepState.CANCELLED
    assert report.results["sibling"].ok
    assert "dependent" not in ran, "a step whose dependency failed must never run"
    assert "sibling" in ran, "an unrelated sibling must not be affected"
    assert report.failed == ["boom"]
    assert "dependent" in report.cancelled


@pytest.mark.asyncio
async def test_total_timeout_cancels_everything_cleanly():
    async def forever(token):
        await asyncio.sleep(5.0)
        return "never"

    steps = [ParallelStep(str(i), str(i), forever) for i in range(3)]

    report = await ParallelExecutor().run(steps, total_timeout_s=0.03)

    assert all(o.state == StepState.CANCELLED for o in report.results.values())
    assert len(report.cancelled) == 3


# ---- dependency graph validation --------------------------------------------


@pytest.mark.asyncio
async def test_cycle_detection_raises():
    async def noop(token):
        return None

    steps = [
        ParallelStep("x", "x", noop, depends_on=("y",)),
        ParallelStep("y", "y", noop, depends_on=("x",)),
    ]

    with pytest.raises(DependencyError, match="cycle"):
        await ParallelExecutor().run(steps)


@pytest.mark.asyncio
async def test_missing_dependency_raises():
    async def noop(token):
        return None

    steps = [ParallelStep("x", "x", noop, depends_on=("ghost",))]

    with pytest.raises(DependencyError, match="unknown"):
        await ParallelExecutor().run(steps)


# ---- planning helper --------------------------------------------------------


def test_plan_parallel_groups_computes_waves():
    async def noop(token):
        return None

    steps = [
        ParallelStep("a", "a", noop),
        ParallelStep("b", "b", noop),
        ParallelStep("c", "c", noop, depends_on=("a", "b")),
        ParallelStep("d", "d", noop, depends_on=("c",)),
    ]

    waves = plan_parallel_groups(steps)

    assert waves[0] == ["a", "b"]
    assert waves[1] == ["c"]
    assert waves[2] == ["d"]


def test_plan_parallel_groups_detects_cycles_too():
    async def noop(token):
        return None

    steps = [
        ParallelStep("x", "x", noop, depends_on=("y",)),
        ParallelStep("y", "y", noop, depends_on=("x",)),
    ]

    with pytest.raises(DependencyError, match="cycle"):
        plan_parallel_groups(steps)
