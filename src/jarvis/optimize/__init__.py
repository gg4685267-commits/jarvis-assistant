"""Self-optimization: turning exhaust into engineering fixes and habits.

JARVIS already writes two kinds of exhaust nobody reads by default: an
append-only audit log of every tool call, plan and recovery, and a rolling
metrics snapshot. This package treats that exhaust as a profiler trace -
`analyzer` mines it for waste and recommends concrete fixes, the way a
profiler points at a hot function instead of guessing. `routines` does the
complementary job for *behaviour*: it watches what the user repeatedly does
by hand and, once a pattern is well established, offers to turn it into an
automation - but only ever offers. Nothing in this package acts on its own;
every recommendation and every routine still needs a human "yes".
"""

from __future__ import annotations

from .analyzer import AuditAnalyzer, Finding, OptimizationReport, Waste
from .routines import Routine, RoutineLearner, RoutineNotApproved, RoutineStage

__all__ = [
    "AuditAnalyzer",
    "Finding",
    "OptimizationReport",
    "Waste",
    "Routine",
    "RoutineLearner",
    "RoutineNotApproved",
    "RoutineStage",
]
