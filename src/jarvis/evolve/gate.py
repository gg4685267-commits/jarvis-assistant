"""The gate a self-proposed change has to get through, and cannot open itself.

The specification this package was built to is explicit: *"Never let the
assistant modify production behavior without an evaluation gate"*, and
*"CANARY -> TEST -> BENCHMARK -> DEPLOY instead of uncontrolled recursive
self-modification"*. This module is that gate.

It is built so the unsafe version is not merely discouraged but absent:

- `EvaluationGate.assess` returns a *verdict*, never a side effect.
- `promote()` raises without an `approved_by`, and even then only returns the
  parameters. It has no handle on the running system and cannot apply them.
- There is no method that takes a winning variant and installs it. The last
  step is a person, by construction.

The thresholds are deliberately unkind to marginal wins. A search that
generates hundreds of variants will find one that beats the baseline by noise
roughly as often as chance allows; requiring a real margin on a held-out set
of real size is what separates improvement from overfitting to the benchmark.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .variant import Measurement, Score, Variant

logger = logging.getLogger("jarvis.evolve.gate")

#: A held-out set smaller than this cannot distinguish a real gain from luck,
#: so the gate refuses to rule rather than ruling on noise.
MIN_HELDOUT_SAMPLES = 30

#: Absolute accuracy a candidate must add to be worth changing anything for.
#: Two points on a held-out set of thirty is one example; the margin is a
#: floor on how small a claimed improvement is allowed to be.
MIN_IMPROVEMENT = 0.02

#: How much slower a candidate may be and still count as an improvement. The
#: whole system exists to be fast; a model that is two points more accurate and
#: twice as slow has not improved it.
MAX_LATENCY_RATIO = 1.25

#: A latency below this is dominated by measurement noise, so the ratio check
#: is skipped rather than allowed to reject on jitter.
LATENCY_NOISE_FLOOR_MS = 0.05


class Verdict(str, Enum):
    PROMOTE = "promote"
    REJECT = "reject"
    #: Not "no" - "not enough evidence to say". Kept distinct because treating
    #: an unmeasurable result as a rejection quietly stops a search from ever
    #: collecting the data that would settle it.
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class Ruling:
    """What the gate decided, and every reason it decided it."""

    verdict: Verdict
    candidate: Measurement
    baseline: Measurement
    reasons: tuple = ()

    @property
    def promoted(self) -> bool:
        return self.verdict is Verdict.PROMOTE

    def describe(self) -> str:
        return (
            f"{self.verdict.value.upper()}: {self.candidate.score.describe()} "
            f"vs baseline {self.baseline.score.describe()}"
            + (f" - {'; '.join(self.reasons)}" if self.reasons else "")
        )


class NotApproved(PermissionError):
    """Something tried to promote a variant without a person approving it."""


class EvaluationGate:
    """Judges candidates against a baseline. Applies nothing, ever."""

    def __init__(
        self,
        *,
        min_samples: int = MIN_HELDOUT_SAMPLES,
        min_improvement: float = MIN_IMPROVEMENT,
        max_latency_ratio: float = MAX_LATENCY_RATIO,
    ) -> None:
        self.min_samples = int(min_samples)
        self.min_improvement = float(min_improvement)
        self.max_latency_ratio = float(max_latency_ratio)
        self.history: List[Ruling] = []

    def assess(self, candidate: Measurement, baseline: Measurement) -> Ruling:
        """Rule on one candidate. Returns a verdict; changes nothing."""
        reasons: List[str] = []

        if not candidate.score.valid or not baseline.score.valid:
            return self._record(
                Verdict.INSUFFICIENT, candidate, baseline,
                ("a score was measured on zero held-out samples",),
            )

        smallest = min(candidate.score.samples, baseline.score.samples)
        if smallest < self.min_samples:
            return self._record(
                Verdict.INSUFFICIENT, candidate, baseline,
                (
                    f"held-out set is {smallest}, below the {self.min_samples} "
                    "needed to tell a gain from luck",
                ),
            )

        if not candidate.score.better_than(baseline.score, self.min_improvement):
            delta = candidate.score.accuracy - baseline.score.accuracy
            return self._record(
                Verdict.REJECT, candidate, baseline,
                (
                    f"accuracy moved {delta:+.1%}, under the "
                    f"{self.min_improvement:.0%} required",
                ),
            )

        slower = self._latency_regression(candidate.score, baseline.score)
        if slower is not None:
            return self._record(Verdict.REJECT, candidate, baseline, (slower,))

        reasons.append(
            f"accuracy {candidate.score.accuracy - baseline.score.accuracy:+.1%} "
            f"on {candidate.score.samples} held-out samples"
        )
        return self._record(Verdict.PROMOTE, candidate, baseline, tuple(reasons))

    def _latency_regression(self, candidate: Score, baseline: Score) -> Optional[str]:
        if baseline.latency_ms <= LATENCY_NOISE_FLOOR_MS:
            return None
        ratio = candidate.latency_ms / baseline.latency_ms
        if ratio > self.max_latency_ratio:
            return (
                f"{ratio:.2f}x slower ({baseline.latency_ms:.3f} -> "
                f"{candidate.latency_ms:.3f} ms), over the "
                f"{self.max_latency_ratio:.2f}x ceiling"
            )
        return None

    def _record(
        self, verdict: Verdict, candidate: Measurement, baseline: Measurement,
        reasons: tuple,
    ) -> Ruling:
        ruling = Ruling(verdict, candidate, baseline, reasons)
        self.history.append(ruling)
        logger.info("gate: %s", ruling.describe())
        return ruling

    # ---- the last step, which is a person -----------------------------------

    @staticmethod
    def promote(ruling: Ruling, approved_by: str = "") -> dict:
        """Hand back the parameters of an approved variant.

        Returns them. Does not apply them - this class has no reference to
        anything it could apply them to, which is the point. A caller takes
        these and writes them where they belong, deliberately.
        """
        if not ruling.promoted:
            raise NotApproved(
                f"variant {ruling.candidate.variant.id} was not promoted "
                f"({ruling.verdict.value}); refusing to hand over its parameters"
            )
        if not str(approved_by).strip():
            raise NotApproved(
                "promotion requires a named approver; the gate does not "
                "deploy on its own verdict"
            )
        logger.warning(
            "variant %s released to %s: %s",
            ruling.candidate.variant.id, approved_by, ruling.describe(),
        )
        return dict(ruling.candidate.variant.params)
