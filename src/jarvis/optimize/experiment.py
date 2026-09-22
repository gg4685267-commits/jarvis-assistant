"""A/B a hot path's two implementations, and adopt the winner only if it earns it.

`analyzer` says *which* span is hot. `evolve` searches config space against a
held-out accuracy split. Neither answers the question a person actually asks
when they think they have a faster function: **is this rewrite really faster,
and is it still correct?** This module answers exactly that, and nothing more -
it rules, it never applies, matching the rest of this package.

Three things here are deliberately stronger than a naive benchmark, because a
naive benchmark is how a slower implementation gets shipped as a win:

1. **Interleaved, paired sampling.** Machine load drifts over the seconds a
   benchmark runs - a background sync, the GC, a CPU frequency step. Timing all
   of A and then all of B lets that drift masquerade as a difference. Here each
   round times *both* implementations back to back, alternating which goes
   first, so a drift hits both sides of the pair equally and cancels in the
   paired difference.

2. **A significance test, not a single number.** "p50 dropped 3%" is not a
   result; it is a coin that landed heads once. Adoption requires the paired
   improvement to survive a bootstrap over the rounds - the gain has to be
   there in the great majority of resamples, not just the one run that happened.

3. **An equivalence oracle.** The fastest way to "optimize" a function is to
   make it do less of what it was for. So when an oracle is supplied, every
   sampled call of the candidate must return what the baseline returned, and a
   single mismatch blocks adoption outright however large the speed-up looks.

The **fitness floor is the test suite**, not a proxy benchmark. `TestGate` runs
a scoped slice of the real suite and adoption is refused unless it stays green.
Latency is the gradient; correctness is non-negotiable. That ordering - a hard
correctness floor with a measured latency gradient on top - is the whole point,
and it is why this can run unattended: the worst a bad candidate can do is be
rejected.
"""

from __future__ import annotations

import json
import logging
import random
import statistics
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger("jarvis.optimize.experiment")

#: How many timed rounds by default. Each round times both implementations, so
#: this is the number of *pairs*, and the bootstrap resamples over it.
DEFAULT_ROUNDS = 120

#: Rounds discarded before measurement starts. The first calls pay for cold
#: caches, JIT-less warmup and first-touch page faults; keeping them would
#: charge whichever implementation happened to run first for the whole cost.
DEFAULT_WARMUP = 15

#: A candidate must beat the baseline's p50 by at least this fraction to be
#: worth the churn. A statistically real 0.4% win is real and not worth a
#: commit; this is the line between "true" and "worth it".
DEFAULT_MIN_GAIN = 0.05

#: Bootstrap resamples, and the share of them that must show a gain past the
#: margin before it is called significant. 0.975 is a one-sided 97.5% interval.
BOOTSTRAP_RESAMPLES = 2000
SIGNIFICANCE = 0.975

#: A duration at or below this (milliseconds) is treated as unmeasurable noise
#: rather than a real timing, so a "10000x speed-up" on a 0.0001 ms call does
#: not get promoted on the strength of clock granularity.
NOISE_FLOOR_MS = 0.001


# ---------------------------------------------------------------------------
# statistics - pure, dependency-free, and testable in isolation
# ---------------------------------------------------------------------------


def percentile(ordered: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile of an already-sorted sequence.

    Interpolated rather than nearest-rank so p99 of 120 samples is a real
    number between two observations instead of jumping by whole samples, which
    at these sample counts is the difference between a stable figure and one
    that rattles run to run.
    """
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    rank = min(max(p, 0.0), 1.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return float(ordered[low]) * (1 - frac) + float(ordered[high]) * frac


@dataclass(frozen=True)
class Distribution:
    """A timing sample's shape, robustly. Milliseconds throughout."""

    samples: Tuple[float, ...]
    p50: float
    p95: float
    p99: float
    mean: float
    stdev: float
    #: Median absolute deviation, scaled to approximate a standard deviation.
    #: Reported alongside stdev because one heavy outlier inflates stdev and
    #: leaves mad untouched, and the gap between them is the tell that a
    #: distribution has a tail worth distrusting.
    mad: float

    @property
    def n(self) -> int:
        return len(self.samples)

    def describe(self) -> str:
        return (
            f"p50 {self.p50:.4f}  p95 {self.p95:.4f}  p99 {self.p99:.4f}  "
            f"mean {self.mean:.4f}  (n={self.n})"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n": self.n,
            "p50": round(self.p50, 6),
            "p95": round(self.p95, 6),
            "p99": round(self.p99, 6),
            "mean": round(self.mean, 6),
            "stdev": round(self.stdev, 6),
            "mad": round(self.mad, 6),
        }


def summarize(samples: Sequence[float]) -> Distribution:
    """Turn raw durations into a `Distribution`. Never raises on small input."""
    values = [float(s) for s in samples]
    if not values:
        return Distribution((), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ordered = sorted(values)
    median = percentile(ordered, 0.5)
    deviations = sorted(abs(v - median) for v in values)
    mad = percentile(deviations, 0.5) * 1.4826
    return Distribution(
        samples=tuple(values),
        p50=median,
        p95=percentile(ordered, 0.95),
        p99=percentile(ordered, 0.99),
        mean=statistics.fmean(values),
        stdev=statistics.pstdev(values) if len(values) > 1 else 0.0,
        mad=mad,
    )


def _median(values: Sequence[float]) -> float:
    return percentile(sorted(values), 0.5) if values else 0.0


@dataclass(frozen=True)
class Significance:
    """Whether a paired improvement is real, and how sure.

    `confidence` is the share of bootstrap resamples in which the candidate's
    median round was faster than the baseline's by more than the margin. It is
    not a p-value and does not pretend to be; it is a resampling-based estimate
    of how reproducible the observed gain is, which is the honest question for
    a benchmark that will be re-run.
    """

    faster: bool
    slower: bool
    confidence: float
    point_gain: float  # fraction, positive = candidate faster
    margin: float

    @property
    def significant(self) -> bool:
        return self.faster or self.slower


def paired_significance(
    baseline_rounds: Sequence[float],
    candidate_rounds: Sequence[float],
    *,
    min_gain: float = DEFAULT_MIN_GAIN,
    resamples: int = BOOTSTRAP_RESAMPLES,
    threshold: float = SIGNIFICANCE,
    seed: int = 0x5EED,
) -> Significance:
    """Bootstrap over paired rounds to decide if the candidate is really faster.

    The pairing is what makes this valid: `baseline_rounds[i]` and
    `candidate_rounds[i]` were measured in the same round, microseconds apart,
    so their ratio is almost free of the slow drift that dominates absolute
    timings. Resampling *rounds* (not individual samples) preserves that
    pairing while estimating how stable the median ratio is.
    """
    n = min(len(baseline_rounds), len(candidate_rounds))
    if n < 2:
        return Significance(False, False, 0.0, 0.0, min_gain)

    base = [max(NOISE_FLOOR_MS, baseline_rounds[i]) for i in range(n)]
    cand = [max(NOISE_FLOOR_MS, candidate_rounds[i]) for i in range(n)]

    # Per-round fractional gain: 1 - candidate/baseline. Positive = faster.
    ratios = [1.0 - (cand[i] / base[i]) for i in range(n)]
    point_gain = _median(ratios)

    rng = random.Random(seed)
    beats_up = 0
    beats_down = 0
    indices = range(n)
    for _ in range(resamples):
        sample = [ratios[rng.choice(indices)] for _ in indices]
        median_gain = _median(sample)
        if median_gain > min_gain:
            beats_up += 1
        elif median_gain < -min_gain:
            beats_down += 1

    up = beats_up / resamples
    down = beats_down / resamples
    return Significance(
        faster=up >= threshold,
        slower=down >= threshold,
        confidence=max(up, down),
        point_gain=point_gain,
        margin=min_gain,
    )


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------

#: Runs one implementation on one case and returns (result, duration_ms). The
#: seam that makes every test in this module deterministic: the default times
#: with a real clock, and a test injects a function that returns scripted
#: durations, so the statistics are exercised without depending on the machine.
Measure = Callable[[Callable[[Any], Any], Any], Tuple[Any, float]]


def _wall_clock(fn: Callable[[Any], Any], case: Any) -> Tuple[Any, float]:
    start = time.perf_counter()
    result = fn(case)
    return result, (time.perf_counter() - start) * 1000.0


@dataclass
class Rounds:
    """The paired timings from a run, kept alongside their distributions."""

    baseline: Tuple[float, ...]
    candidate: Tuple[float, ...]
    baseline_dist: Distribution
    candidate_dist: Distribution


class NotEquivalent(Exception):
    """Raised internally when a candidate's output diverges from the baseline."""

    def __init__(self, case: Any, expected: Any, got: Any) -> None:
        super().__init__(f"candidate diverged on {case!r}: {expected!r} != {got!r}")
        self.case = case
        self.expected = expected
        self.got = got


# ---------------------------------------------------------------------------
# the test-suite fitness floor
# ---------------------------------------------------------------------------

#: Runs a pytest selection and returns (passed, one-line summary). Injectable
#: for the same reason as `Measure`: the harness's own tests must not shell out
#: to pytest and recurse into themselves.
TestRunner = Callable[[Sequence[str]], Tuple[bool, str]]


def _pytest_runner(selection: Sequence[str]) -> Tuple[bool, str]:  # pragma: no cover - shells out
    import subprocess
    import sys

    args = [sys.executable, "-m", "pytest", "-q", *selection]
    try:
        completed = subprocess.run(
            args, capture_output=True, text=True, timeout=1800, cwd=str(Path.cwd())
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        return False, f"could not run the suite: {e}"
    tail = (completed.stdout or completed.stderr or "").strip().splitlines()
    summary = tail[-1] if tail else "no output"
    return completed.returncode == 0, summary


@dataclass
class TestGate:
    """The correctness floor: adoption is refused unless the suite stays green.

    `selection` is the pytest node-id slice to run - the tests that cover the
    hot path being changed, not the whole suite, so the gate is fast enough to
    run per experiment. Passing an empty selection runs everything, which is the
    right default when the change's blast radius is unknown.
    """

    #: Not a pytest test class despite the name - this stops pytest collecting it.
    __test__ = False

    selection: Sequence[str] = ()
    runner: TestRunner = _pytest_runner

    def check(self) -> Tuple[bool, str]:
        passed, summary = self.runner(tuple(self.selection))
        logger.info("test gate: %s (%s)", "green" if passed else "RED", summary)
        return passed, summary


# ---------------------------------------------------------------------------
# outcomes
# ---------------------------------------------------------------------------


class Outcome(str, Enum):
    """What an experiment concluded. The harness applies none of them."""

    ADOPT = "adopt"                    # faster, equivalent, suite green
    REJECT_NOISE = "reject_noise"      # no significant difference
    REJECT_REGRESSION = "regression"   # candidate is significantly slower
    REJECT_MARGINAL = "marginal"       # real but under the min-gain line
    NOT_EQUIVALENT = "not_equivalent"  # candidate changed behaviour
    TESTS_FAILED = "tests_failed"      # faster and equivalent, but suite went red
    ERROR = "error"                    # an implementation raised while sampling


@dataclass
class ExperimentResult:
    """Everything an experiment found, and the single ruling that follows."""

    name: str
    outcome: Outcome
    reason: str
    significance: Optional[Significance] = None
    rounds: Optional[Rounds] = None
    equivalent: Optional[bool] = None
    tests_green: Optional[bool] = None
    tests_summary: str = ""
    cases_checked: int = 0
    at: float = field(default_factory=time.time)

    @property
    def adopt(self) -> bool:
        return self.outcome is Outcome.ADOPT

    def speak(self) -> str:
        """A one-line verdict a person can act on."""
        sig = self.significance
        gain = f"{sig.point_gain:+.1%} p50" if sig else "no timing"
        return f"[{self.outcome.value}] {self.name}: {gain} - {self.reason}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "outcome": self.outcome.value,
            "reason": self.reason,
            "at": self.at,
            "cases_checked": self.cases_checked,
            "equivalent": self.equivalent,
            "tests_green": self.tests_green,
            "tests_summary": self.tests_summary,
            "significance": (
                {
                    "faster": self.significance.faster,
                    "slower": self.significance.slower,
                    "confidence": round(self.significance.confidence, 4),
                    "point_gain": round(self.significance.point_gain, 4),
                    "margin": self.significance.margin,
                }
                if self.significance else None
            ),
            "baseline": self.rounds.baseline_dist.to_dict() if self.rounds else None,
            "candidate": self.rounds.candidate_dist.to_dict() if self.rounds else None,
        }


# ---------------------------------------------------------------------------
# the experiment
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    rounds: int = DEFAULT_ROUNDS
    warmup: int = DEFAULT_WARMUP
    min_gain: float = DEFAULT_MIN_GAIN
    resamples: int = BOOTSTRAP_RESAMPLES
    significance: float = SIGNIFICANCE
    seed: int = 0x5EED


class Experiment:
    """One A/B between two implementations of the same behaviour.

    `baseline` and `candidate` are callables of one argument (a case). The
    experiment never learns what the case *means* - it only requires that,
    given the same case, the candidate returns what the baseline returns (when
    an oracle is set) and does so faster (when the statistics agree).
    """

    def __init__(
        self,
        name: str,
        baseline: Callable[[Any], Any],
        candidate: Callable[[Any], Any],
        cases: Iterable[Any],
        *,
        config: Optional[ExperimentConfig] = None,
        equivalent: Optional[Callable[[Any, Any], bool]] = None,
        test_gate: Optional[TestGate] = None,
        measure: Measure = _wall_clock,
    ) -> None:
        self.name = name
        self.baseline = baseline
        self.candidate = candidate
        self.cases = list(cases) or [None]
        self.config = config or ExperimentConfig()
        #: How outputs are compared. Defaults to equality; a caller with floats
        #: or unordered collections supplies its own. `None` here means "compare
        #: with ==", not "skip the check" - skipping is a separate, explicit act.
        self.equivalent = equivalent if equivalent is not None else _default_equal
        self.test_gate = test_gate
        self.measure = measure

    def run(self, *, verify_equivalence: bool = True) -> ExperimentResult:
        """Sample, judge, and rule. Applies nothing; returns the ruling."""
        # Whether equivalence was actually checked travels onto every ruling,
        # so "equivalent=None" reads as "not checked" and never as "checked and
        # equal". Skipping the check is a real reduction in the evidence for a
        # ruling, and the ruling should say so rather than imply certainty.
        self._equiv_flag: Optional[bool] = True if verify_equivalence else None

        # 1. Correctness first. A faster wrong answer is not a faster answer,
        #    and finding out it is wrong should not cost a full timing run.
        cases_checked = 0
        if verify_equivalence:
            try:
                cases_checked = self._verify()
            except NotEquivalent as divergence:
                return ExperimentResult(
                    name=self.name,
                    outcome=Outcome.NOT_EQUIVALENT,
                    reason=str(divergence),
                    equivalent=False,
                    cases_checked=cases_checked,
                )
            except Exception as e:  # an implementation raised outright
                return ExperimentResult(
                    name=self.name,
                    outcome=Outcome.ERROR,
                    reason=f"an implementation raised while checking equivalence: {e}",
                )

        # 2. Timing, interleaved and paired.
        try:
            rounds = self._time()
        except Exception as e:
            return ExperimentResult(
                name=self.name,
                outcome=Outcome.ERROR,
                reason=f"an implementation raised while timing: {e}",
                equivalent=True if verify_equivalence else None,
                cases_checked=cases_checked,
            )

        sig = paired_significance(
            rounds.baseline,
            rounds.candidate,
            min_gain=self.config.min_gain,
            resamples=self.config.resamples,
            threshold=self.config.significance,
            seed=self.config.seed,
        )

        # 3. What the numbers say, before the suite is even consulted.
        if sig.slower:
            return self._result(
                Outcome.REJECT_REGRESSION,
                f"candidate is {abs(sig.point_gain):.1%} slower at p50 "
                f"(confidence {sig.confidence:.1%})",
                sig, rounds, cases_checked,
            )
        if not sig.faster:
            # Real but tiny gains land here too: a gain that cannot clear the
            # margin in the bootstrap is, for adoption purposes, noise.
            return self._result(
                Outcome.REJECT_NOISE if abs(sig.point_gain) < self.config.min_gain
                else Outcome.REJECT_MARGINAL,
                f"no significant gain past the {self.config.min_gain:.0%} margin "
                f"(p50 moved {sig.point_gain:+.1%}, confidence {sig.confidence:.1%})",
                sig, rounds, cases_checked,
            )

        # 4. It is faster and equivalent. The last word is the test suite.
        if self.test_gate is not None:
            green, summary = self.test_gate.check()
            if not green:
                result = self._result(
                    Outcome.TESTS_FAILED,
                    f"{sig.point_gain:.1%} faster and equivalent, but the suite "
                    f"went red: {summary}",
                    sig, rounds, cases_checked,
                )
                result.tests_green = False
                result.tests_summary = summary
                return result
            result = self._result(
                Outcome.ADOPT,
                f"{sig.point_gain:.1%} faster at p50 (confidence "
                f"{sig.confidence:.1%}), equivalent, suite green",
                sig, rounds, cases_checked,
            )
            result.tests_green = True
            result.tests_summary = summary
            return result

        return self._result(
            Outcome.ADOPT,
            f"{sig.point_gain:.1%} faster at p50 (confidence {sig.confidence:.1%}), "
            "equivalent - no test gate was set, so correctness rests on the oracle",
            sig, rounds, cases_checked,
        )

    # ---- internals ---------------------------------------------------------

    def _verify(self) -> int:
        """Every case must agree. Returns how many were checked."""
        for case in self.cases:
            expected = self.baseline(case)
            got = self.candidate(case)
            if not self.equivalent(expected, got):
                raise NotEquivalent(case, expected, got)
        return len(self.cases)

    def _time(self) -> Rounds:
        """Interleaved paired timing over `rounds`, warmup discarded.

        Within each round both implementations are measured back to back, and
        which goes first alternates, so neither is systematically charged for
        warming a shared cache the other then reads.
        """
        base_samples: List[float] = []
        cand_samples: List[float] = []
        total = self.config.warmup + self.config.rounds
        cases = self.cases
        for i in range(total):
            case = cases[i % len(cases)]
            if i % 2 == 0:
                _, base_ms = self.measure(self.baseline, case)
                _, cand_ms = self.measure(self.candidate, case)
            else:
                _, cand_ms = self.measure(self.candidate, case)
                _, base_ms = self.measure(self.baseline, case)
            if i >= self.config.warmup:
                base_samples.append(base_ms)
                cand_samples.append(cand_ms)
        return Rounds(
            baseline=tuple(base_samples),
            candidate=tuple(cand_samples),
            baseline_dist=summarize(base_samples),
            candidate_dist=summarize(cand_samples),
        )

    def _result(
        self, outcome: Outcome, reason: str, sig: Significance,
        rounds: Rounds, cases_checked: int,
    ) -> ExperimentResult:
        return ExperimentResult(
            name=self.name,
            outcome=outcome,
            reason=reason,
            significance=sig,
            rounds=rounds,
            equivalent=getattr(self, "_equiv_flag", True),
            cases_checked=cases_checked,
        )


def _default_equal(expected: Any, got: Any) -> bool:
    return expected == got


# ---------------------------------------------------------------------------
# the ledger - every experiment recorded, adoption reversible
# ---------------------------------------------------------------------------


class Ledger:
    """An append-only record of every experiment and its ruling.

    Adoption is a decision, and a decision with no record cannot be reviewed or
    reversed. Every result - adopted or not - is written here as one JSON line,
    so "why is this function shaped the way it is" has an answer that is not
    the git blame of the day someone felt fast.
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self.entries: List[ExperimentResult] = []

    def record(self, result: ExperimentResult) -> ExperimentResult:
        self.entries.append(result)
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
            except OSError as e:  # pragma: no cover - disk failure
                logger.debug("ledger write failed: %s", e)
        return result

    def adopted(self) -> List[ExperimentResult]:
        return [e for e in self.entries if e.adopt]

    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for entry in self.entries:
            counts[entry.outcome.value] = counts.get(entry.outcome.value, 0) + 1
        return {"total": len(self.entries), "by_outcome": counts}


# ---------------------------------------------------------------------------
# telemetry hook - which span to A/B next
# ---------------------------------------------------------------------------


def slowest_span(
    tracker, *, ignore: Sequence[str] = (), min_samples: int = 20
) -> Optional[Tuple[str, float]]:
    """The hottest real span in a `LatencyTracker`, or None.

    This is the bridge from `analyzer` (which finds waste in the audit log) to
    an experiment (which fixes one hot path): it names the span whose p50 is
    highest among those measured enough times to be worth trusting. A span seen
    three times is not a bottleneck, it is an anecdote, hence `min_samples`.
    """
    try:
        summary = tracker.summary()
    except Exception:  # pragma: no cover - defensive
        return None
    ranked: List[Tuple[str, float]] = []
    for name, stats in summary.items():
        if name in ignore:
            continue
        if int(stats.get("count", 0)) < min_samples:
            continue
        ranked.append((name, float(stats.get("p50", 0.0))))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked[0]
