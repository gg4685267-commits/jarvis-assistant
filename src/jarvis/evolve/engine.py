"""The improvement loop: propose, measure, rank, and hand the result to a person.

OBSERVE -> MEASURE -> IDENTIFY BOTTLENECK -> PROPOSE CHANGE -> TEST -> COMPARE
-> KEEP OR REVERT, with the last step belonging to a human. This class does
every part of that except the keeping.

What makes it safe is what it does not have. There is no reference to the
running assistant, no writer for any config file, no import of `main`. The
most a completed search can do is return a ruling; turning a ruling into a
deployed change is a separate, deliberate act somewhere else.

What makes it useful is that the baseline is measured the same way as every
candidate, in the same run, against the same held-out rows. A search that
compares fresh measurements against a number written down last week is
comparing two different experiments.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .benchmark import Benchmark
from .gate import EvaluationGate, Ruling, Verdict
from .variant import Measurement, Variant, search_space

logger = logging.getLogger("jarvis.evolve.engine")

#: A ceiling on one search. Grids grow multiplicatively and each cell trains a
#: model; this turns "I left it running" into an explicit, visible refusal.
MAX_VARIANTS_PER_RUN = 64


class SearchTooLarge(ValueError):
    """The requested grid would train more models than the cap allows."""


@dataclass
class Lineage:
    """Every variant measured, in the order it was measured."""

    measurements: List[Measurement] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)

    def add(self, measurement: Measurement) -> None:
        self.measurements.append(measurement)

    def seen(self) -> set:
        return {m.variant.id for m in self.measurements}

    def ranked(self) -> List[Measurement]:
        """Best first: accuracy descending, then latency ascending.

        Latency breaks ties rather than trading against accuracy - a tie
        resolved toward the faster configuration is free, while letting speed
        outvote correctness is how a fast wrong answer wins.
        """
        return sorted(
            self.measurements,
            key=lambda m: (-m.score.accuracy, m.score.latency_ms),
        )


class EvolutionEngine:
    """Runs a bounded search and reports what it found. Deploys nothing."""

    def __init__(
        self,
        benchmark: Benchmark,
        baseline: Mapping[str, Any],
        gate: Optional[EvaluationGate] = None,
    ) -> None:
        self.benchmark = benchmark
        self.gate = gate or EvaluationGate()
        self.baseline_variant = Variant(params=dict(baseline), origin="baseline")
        self.lineage = Lineage()
        self._baseline: Optional[Measurement] = None

    # ---- measuring ----------------------------------------------------------

    def measure_baseline(self) -> Measurement:
        """Measure the current configuration, in this run, on these rows."""
        if self._baseline is None:
            self._baseline = self.benchmark.measure(self.baseline_variant)
            self.lineage.add(self._baseline)
            logger.info("baseline: %s", self._baseline.describe())
        return self._baseline

    @property
    def baseline(self) -> Optional[Measurement]:
        return self._baseline

    def explore(
        self, space: Mapping[str, Tuple[Any, ...]], *, cap: int = MAX_VARIANTS_PER_RUN
    ) -> List[Measurement]:
        """Measure every combination in `space`, skipping ones already seen."""
        combinations = search_space(space)
        if len(combinations) > cap:
            raise SearchTooLarge(
                f"{len(combinations)} combinations exceeds the cap of {cap}; "
                "narrow the grid rather than leaving a search running blind"
            )

        self.measure_baseline()
        produced: List[Measurement] = []

        for params in combinations:
            variant = Variant(
                params=params, parent=self.baseline_variant.id,
                generation=1, origin="grid",
            )
            if variant.id in self.lineage.seen():
                self.lineage.skipped.append(variant.id)
                continue
            measurement = self.benchmark.measure(variant)
            self.lineage.add(measurement)
            produced.append(measurement)
            logger.debug("measured %s", measurement.describe())

        return produced

    # ---- judging ------------------------------------------------------------

    def best(self) -> Optional[Measurement]:
        ranked = self.lineage.ranked()
        return ranked[0] if ranked else None

    def assess_best(self) -> Optional[Ruling]:
        """Put the best candidate to the gate. Returns a verdict, not a change."""
        baseline = self._baseline
        best = self.best()
        if baseline is None or best is None:
            return None
        if best.variant.id == baseline.variant.id:
            # The baseline won. Still a ruling, so the run has an answer.
            return self.gate.assess(baseline, baseline)
        return self.gate.assess(best, baseline)

    def report(self) -> Dict[str, Any]:
        best = self.best()
        ruling = self.assess_best()
        return {
            "measured": len(self.lineage.measurements),
            "skipped": len(self.lineage.skipped),
            "baseline": self._baseline.to_dict() if self._baseline else None,
            "best": best.to_dict() if best else None,
            "verdict": ruling.verdict.value if ruling else None,
            "reasons": list(ruling.reasons) if ruling else [],
            "note": (
                "a verdict is not a deployment; parameters are released only "
                "through EvaluationGate.promote with a named approver"
            ),
        }

    def summary(self) -> str:
        """The run, in the form a person would want to read it."""
        lines = []
        baseline_id = self._baseline.variant.id if self._baseline else None
        for measurement in self.lineage.ranked()[:10]:
            marker = " (baseline)" if measurement.variant.id == baseline_id else ""
            lines.append(f"  {measurement.describe()}{marker}")
        ruling = self.assess_best()
        if ruling is not None:
            lines.append(f"\n  {ruling.describe()}")
        return "\n".join(lines) if lines else "  nothing measured"
