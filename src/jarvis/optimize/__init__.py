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
from .experiment import (
    Distribution,
    Experiment,
    ExperimentConfig,
    ExperimentResult,
    Ledger,
    Outcome,
    Significance,
    TestGate,
    paired_significance,
    percentile,
    slowest_span,
    summarize,
)
from .routines import Routine, RoutineLearner, RoutineNotApproved, RoutineStage
from .self_improve import (
    AUTONOMOUS_MIN_GAIN,
    SACRED_CAPABILITIES,
    Adoption,
    AutonomyDecision,
    FastReject,
    Governor,
    ImplementationRegistry,
    LoopConfig,
    Memoize,
    OptimizationTarget,
    Proposal,
    Retriever,
    SelfImprovementLoop,
    Transform,
    TransformRisk,
)

__all__ = [
    "AuditAnalyzer",
    "Finding",
    "OptimizationReport",
    "Waste",
    "Experiment",
    "ExperimentConfig",
    "ExperimentResult",
    "Outcome",
    "Significance",
    "Distribution",
    "TestGate",
    "Ledger",
    "paired_significance",
    "summarize",
    "percentile",
    "slowest_span",
    "Routine",
    "RoutineLearner",
    "RoutineNotApproved",
    "RoutineStage",
    "SelfImprovementLoop",
    "Retriever",
    "OptimizationTarget",
    "ImplementationRegistry",
    "Governor",
    "AutonomyDecision",
    "Transform",
    "TransformRisk",
    "Memoize",
    "FastReject",
    "Proposal",
    "Adoption",
    "LoopConfig",
    "SACRED_CAPABILITIES",
    "AUTONOMOUS_MIN_GAIN",
]
