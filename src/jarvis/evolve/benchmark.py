"""Measuring a variant on data it has never seen.

A benchmark that scores a model on its own training set measures memory, not
skill, and a search loop driven by that number will reliably converge on the
most overfitted configuration available. So the split happens here, once,
before any variant is built, and every variant is scored against the same
held-out rows.

The split is deterministic - a stable hash of each sample's position, not
`random.shuffle` - for two reasons. Variants must be compared against
identical held-out data or the comparison is meaningless, and a search that
cannot be re-run to the same answer cannot be reviewed by anyone.
"""

from __future__ import annotations

import logging
import statistics
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..fastpath.intents import Intent
from ..reflex.net import ReflexModel
from ..reflex.vector import ReflexState
from .variant import Measurement, Score, Variant

logger = logging.getLogger("jarvis.evolve.benchmark")

#: Fraction of samples held out. A third is generous for a small personal
#: dataset, where the risk is an unrepresentative test set rather than a
#: training set a few rows short.
HELDOUT_FRACTION = 0.33

#: Forward passes timed per variant. Enough for a stable median without making
#: a grid search take minutes.
LATENCY_ITERATIONS = 200


class Benchmark(ABC):
    """Turns a variant into a score on held-out data."""

    @abstractmethod
    def evaluate(self, variant: Variant) -> Score:
        """Measure one variant. Must not mutate anything outside itself."""

    def measure(self, variant: Variant) -> Measurement:
        return Measurement(variant, self.evaluate(variant))


def split(
    samples: Sequence[Tuple[ReflexState, Intent]], fraction: float = HELDOUT_FRACTION
) -> Tuple[List[Tuple[ReflexState, Intent]], List[Tuple[ReflexState, Intent]]]:
    """Deterministic train/held-out split, stratified by label.

    Stratified because a personal dataset is lopsided - dozens of "open app"
    and three "send message" - and an unstratified third can easily contain
    none of the rare label, scoring every variant identically on it and
    hiding exactly the differences the search is looking for.
    """
    by_label: Dict[Intent, List[Tuple[ReflexState, Intent]]] = {}
    for sample in samples:
        by_label.setdefault(sample[1], []).append(sample)

    train: List[Tuple[ReflexState, Intent]] = []
    heldout: List[Tuple[ReflexState, Intent]] = []
    for label in sorted(by_label, key=lambda i: i.value):
        rows = by_label[label]
        cut = int(len(rows) * (1.0 - fraction))
        # At least one row stays in training for every label the model must be
        # able to produce at all.
        cut = max(cut, 1) if rows else 0
        train.extend(rows[:cut])
        heldout.extend(rows[cut:])
    return train, heldout


class ReflexBenchmark(Benchmark):
    """Scores reflex-net configurations on accuracy and forward-pass latency.

    The tunable surface is deliberately small - hidden widths are not exposed,
    because changing them changes the checkpoint format, and a search that
    silently invalidates saved models is not an improvement loop.
    """

    #: Parameters this benchmark understands. Anything else is a caller error
    #: rather than a silently ignored key.
    KNOWN = frozenset({"epochs", "learning_rate", "seed"})

    def __init__(
        self,
        samples: Sequence[Tuple[ReflexState, Intent]],
        vocabulary: Sequence[str] = (),
        *,
        fraction: float = HELDOUT_FRACTION,
    ) -> None:
        self.vocabulary = tuple(vocabulary)
        self.train, self.heldout = split(samples, fraction)
        logger.info(
            "benchmark: %d training, %d held-out", len(self.train), len(self.heldout)
        )

    def evaluate(self, variant: Variant) -> Score:
        unknown = set(variant.params) - self.KNOWN
        if unknown:
            raise ValueError(
                f"variant {variant.id} sets parameters this benchmark does not "
                f"understand: {sorted(unknown)}"
            )

        if not self.train or not self.heldout:
            return Score(0.0, 0.0, 0, {"error": "not enough samples to split"})

        params: Mapping[str, Any] = variant.params
        model = ReflexModel(self.vocabulary, seed=int(params.get("seed", 0)))
        model.fit(
            self.train,
            epochs=int(params.get("epochs", 120)),
            learning_rate=float(params.get("learning_rate", 0.01)),
        )

        correct = 0
        abstained = 0
        for state, expected in self.heldout:
            prediction = model.predict(state)
            if prediction is None:
                abstained += 1
                continue
            if prediction.label is expected:
                correct += 1

        accuracy = correct / len(self.heldout)
        latency = self._latency(model)

        return Score(
            accuracy=accuracy,
            latency_ms=latency,
            samples=len(self.heldout),
            detail={
                "correct": correct,
                "abstained": abstained,
                "train_samples": len(self.train),
            },
        )

    def _latency(self, model: ReflexModel) -> float:
        """Median forward pass, in milliseconds."""
        state = self.heldout[0][0]
        model.predict(state)  # warm
        timings: List[float] = []
        for _ in range(LATENCY_ITERATIONS):
            started = time.perf_counter()
            model.predict(state)
            timings.append((time.perf_counter() - started) * 1000.0)
        return statistics.median(timings)
