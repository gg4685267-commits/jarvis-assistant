"""Bounded-concurrency execution of independent steps that form a DAG.

`PriorityScheduler` (priority.py) decides *which* single unit of work runs
next; this module decides how to run a *group* of steps that a planner has
already produced, when some of them do not depend on each other. Two tool
calls that read different things have no reason to wait on one another, and
serializing them anyway is wasted wall-clock time. `ParallelExecutor` builds
the dependency graph, runs everything whose dependencies are already
satisfied concurrently under a semaphore, and keeps dependent steps strictly
sequential after what they depend on.

Failure isolation is the point of the design, not an afterthought: one slow
or broken tool call must not freeze unrelated work. A per-step timeout only
cancels that step. A step failure only cancels the steps that transitively
depend on it - siblings that do not depend on the failed step keep running
and can still succeed. `total_timeout_s` is the only thing that reaches
across the whole graph, and even then it cancels cleanly (every task is
awaited after being cancelled, so nothing is left dangling).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger("jarvis.scheduler.parallel")


class CancellationToken:
    """Cooperative cancellation signal handed to a running step.

    Mirrors `ToolContext.cancel_event` in tools/base.py: a step that polls
    `cancelled` (or awaits `wait()`) can wind down cleanly; a step that never
    checks it is still stopped by asyncio's own `Task.cancel()`, which this
    executor also uses whenever a step must be forced to stop.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise asyncio.CancelledError()

    async def wait(self) -> None:
        await self._event.wait()


@dataclass
class ParallelStep:
    """One node in the dependency graph a planner wants executed."""

    step_id: str
    name: str
    run: Callable[[CancellationToken], Awaitable[Any]]
    depends_on: tuple[str, ...] = ()
    timeout_s: Optional[float] = None


class StepState(str, Enum):
    """Terminal state of one step within a `ParallelReport`."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


@dataclass
class StepOutcome:
    step_id: str
    state: StepState
    result: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.state == StepState.SUCCEEDED


@dataclass
class ParallelReport:
    """What happened, plus enough timing to show the parallelism paid off."""

    results: Dict[str, StepOutcome]
    wall_ms: float
    sequential_estimate_ms: float
    speedup: float
    cancelled: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    timed_out: List[str] = field(default_factory=list)


class DependencyError(ValueError):
    """A step graph that cannot be executed: a cycle or an unknown dependency."""


def _build_step_map(steps: Sequence[ParallelStep]) -> Dict[str, ParallelStep]:
    """Validate step ids and dependency references; detect cycles.

    Shared by `ParallelExecutor.run` and `plan_parallel_groups` so both see
    exactly the same notion of a valid graph.
    """
    step_map: Dict[str, ParallelStep] = {}
    for step in steps:
        if step.step_id in step_map:
            raise DependencyError(f"duplicate step_id: {step.step_id!r}")
        step_map[step.step_id] = step

    for step in step_map.values():
        for dep in step.depends_on:
            if dep not in step_map:
                raise DependencyError(
                    f"step {step.step_id!r} depends on unknown step {dep!r}"
                )

    # DFS with white/gray/black coloring: a gray node reached again is a cycle.
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {sid: WHITE for sid in step_map}

    def visit(sid: str, path: List[str]) -> None:
        color[sid] = GRAY
        for dep in step_map[sid].depends_on:
            if color[dep] == GRAY:
                cycle = " -> ".join(path + [dep])
                raise DependencyError(f"dependency cycle detected: {cycle}")
            if color[dep] == WHITE:
                visit(dep, path + [dep])
        color[sid] = BLACK

    for sid in step_map:
        if color[sid] == WHITE:
            visit(sid, [sid])

    return step_map


def plan_parallel_groups(steps: Sequence[ParallelStep]) -> List[List[str]]:
    """The execution waves a planner would see: group 0 runs first, etc.

    A step's wave is one past the latest wave among its dependencies (0 if it
    has none). This is the same readiness rule `ParallelExecutor.run` uses to
    decide when a step may start; it is exposed standalone so a planner can
    inspect what would run concurrently without actually running anything.
    """
    step_map = _build_step_map(steps)
    wave_of: Dict[str, int] = {}

    def wave(sid: str) -> int:
        if sid in wave_of:
            return wave_of[sid]
        deps = step_map[sid].depends_on
        wave_of[sid] = 0 if not deps else 1 + max(wave(d) for d in deps)
        return wave_of[sid]

    for sid in step_map:
        wave(sid)

    groups: Dict[int, List[str]] = {}
    for sid in step_map:  # insertion order, for deterministic output
        groups.setdefault(wave_of[sid], []).append(sid)

    return [groups[i] for i in sorted(groups)]


class ParallelExecutor:
    """Runs a step DAG with bounded concurrency and per-branch failure isolation."""

    async def run(
        self,
        steps: Sequence[ParallelStep],
        *,
        max_concurrency: int = 4,
        total_timeout_s: Optional[float] = None,
    ) -> ParallelReport:
        step_map = _build_step_map(steps)
        semaphore = asyncio.Semaphore(max(1, max_concurrency))
        events: Dict[str, asyncio.Event] = {sid: asyncio.Event() for sid in step_map}
        outcomes: Dict[str, StepOutcome] = {}

        wall_start = time.perf_counter()

        async def run_one(step: ParallelStep) -> None:
            for dep in step.depends_on:
                await events[dep].wait()

            if any(outcomes[dep].state != StepState.SUCCEEDED for dep in step.depends_on):
                outcomes[step.step_id] = StepOutcome(
                    step.step_id,
                    StepState.CANCELLED,
                    error="a dependency did not succeed",
                )
                events[step.step_id].set()
                return

            token = CancellationToken()
            started = time.perf_counter()
            try:
                async with semaphore:
                    if step.timeout_s is not None:
                        result = await asyncio.wait_for(
                            step.run(token), timeout=step.timeout_s
                        )
                    else:
                        result = await step.run(token)
            except asyncio.TimeoutError:
                token.cancel()
                outcomes[step.step_id] = StepOutcome(
                    step.step_id,
                    StepState.TIMED_OUT,
                    error=f"timed out after {step.timeout_s:g}s",
                    duration_ms=(time.perf_counter() - started) * 1000,
                )
            except asyncio.CancelledError:
                outcomes[step.step_id] = StepOutcome(
                    step.step_id,
                    StepState.CANCELLED,
                    error="cancelled",
                    duration_ms=(time.perf_counter() - started) * 1000,
                )
                events[step.step_id].set()
                raise
            except Exception as e:  # a step bug must not take down its siblings
                logger.warning(f"step {step.step_id!r} ({step.name}) failed: {e}")
                outcomes[step.step_id] = StepOutcome(
                    step.step_id,
                    StepState.FAILED,
                    error=f"{type(e).__name__}: {e}",
                    duration_ms=(time.perf_counter() - started) * 1000,
                )
            else:
                outcomes[step.step_id] = StepOutcome(
                    step.step_id,
                    StepState.SUCCEEDED,
                    result=result,
                    duration_ms=(time.perf_counter() - started) * 1000,
                )

            events[step.step_id].set()

        tasks = {sid: asyncio.ensure_future(run_one(s)) for sid, s in step_map.items()}

        try:
            if total_timeout_s is not None:
                await asyncio.wait_for(
                    asyncio.gather(*tasks.values(), return_exceptions=True),
                    timeout=total_timeout_s,
                )
            else:
                await asyncio.gather(*tasks.values(), return_exceptions=True)
        except asyncio.TimeoutError:
            logger.warning(f"total_timeout_s={total_timeout_s:g}s exceeded; cancelling remaining steps")
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            # Give every cancelled task a chance to unwind (its except branch
            # records an outcome) before we declare the run finished.
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            for sid in step_map:
                if sid not in outcomes:
                    outcomes[sid] = StepOutcome(
                        sid, StepState.CANCELLED, error="total timeout exceeded"
                    )

        wall_ms = (time.perf_counter() - wall_start) * 1000
        sequential_estimate_ms = sum(o.duration_ms for o in outcomes.values())
        speedup = sequential_estimate_ms / wall_ms if wall_ms > 0 else 1.0

        cancelled = [sid for sid, o in outcomes.items() if o.state == StepState.CANCELLED]
        failed = [sid for sid, o in outcomes.items() if o.state == StepState.FAILED]
        timed_out = [sid for sid, o in outcomes.items() if o.state == StepState.TIMED_OUT]

        return ParallelReport(
            results=outcomes,
            wall_ms=wall_ms,
            sequential_estimate_ms=sequential_estimate_ms,
            speedup=speedup,
            cancelled=cancelled,
            failed=failed,
            timed_out=timed_out,
        )
