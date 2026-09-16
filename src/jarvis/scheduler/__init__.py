"""Two complementary scheduling primitives.

`priority` answers "what runs next": a single-slot, preemptible priority
queue so a user command is never stuck behind background work. `parallel`
answers "how fast can a batch of already-chosen work finish": a
bounded-concurrency DAG executor for independent tool calls within one step.
They compose - a planner can hand a batch of steps to `ParallelExecutor`, and
that whole batch can itself be one unit of `ScheduledWork` submitted to a
`PriorityScheduler`.
"""

from __future__ import annotations

from .parallel import (
    CancellationToken,
    DependencyError,
    ParallelExecutor,
    ParallelReport,
    ParallelStep,
    StepOutcome,
    StepState,
    plan_parallel_groups,
)
from .priority import (
    Priority,
    PriorityScheduler,
    ScheduledWork,
    SchedulerStats,
)

__all__ = [
    "CancellationToken",
    "DependencyError",
    "ParallelExecutor",
    "ParallelReport",
    "ParallelStep",
    "StepOutcome",
    "StepState",
    "plan_parallel_groups",
    "Priority",
    "PriorityScheduler",
    "ScheduledWork",
    "SchedulerStats",
]
