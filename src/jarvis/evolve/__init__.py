"""Tier 3: measured self-improvement, with the deploy step left to a person.

The loop this package implements is the one the specification asks for -
OBSERVE, MEASURE, PROPOSE, TEST, COMPARE, KEEP OR REVERT - with the last step
deliberately outside it. Nothing here holds a reference to the running
assistant, writes a config file, or imports `main`; a completed search
produces a ruling, and turning a ruling into a change is a separate act.

`variant`    a candidate configuration, its ancestry, and its score
`benchmark`  measuring a variant on a deterministic held-out split
`gate`       the thresholds a candidate must clear, and the approval it needs
`engine`     the bounded search that ties them together
"""

from __future__ import annotations

from .benchmark import Benchmark, ReflexBenchmark, split
from .engine import EvolutionEngine, Lineage, SearchTooLarge
from .gate import (
    MIN_HELDOUT_SAMPLES,
    MIN_IMPROVEMENT,
    EvaluationGate,
    NotApproved,
    Ruling,
    Verdict,
)
from .variant import Measurement, Score, Variant, search_space

__all__ = [
    "Variant",
    "Score",
    "Measurement",
    "search_space",
    "Benchmark",
    "ReflexBenchmark",
    "split",
    "EvaluationGate",
    "Ruling",
    "Verdict",
    "NotApproved",
    "MIN_IMPROVEMENT",
    "MIN_HELDOUT_SAMPLES",
    "EvolutionEngine",
    "Lineage",
    "SearchTooLarge",
]
