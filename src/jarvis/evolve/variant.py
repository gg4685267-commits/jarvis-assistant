"""A candidate change to the system, and what measuring it produced.

Self-improvement only means anything if "improved" is a number someone can
check. A `Variant` is a named set of parameter overrides with its ancestry
attached; a `Score` is what happened when that variant was measured on data it
had never seen. Neither type can change anything - they are records, and the
separation between "a change was measured" and "a change was applied" is the
entire safety property of this package.

Provenance is kept because an improvement nobody can explain is not an
improvement anybody should ship. Every variant knows its parent, its
generation, and how it was produced, so a surprising winner can be traced back
rather than trusted on its score alone.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Mapping, Optional, Tuple


def _digest(params: Mapping[str, Any]) -> str:
    blob = json.dumps(dict(params), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Variant:
    """One candidate configuration. Immutable, and identified by its contents.

    The id is derived from the parameters rather than assigned, so two variants
    that propose the same thing are the same variant no matter which search
    produced them - which stops a generation from re-measuring what it already
    knows.
    """

    params: Mapping[str, Any]
    parent: Optional[str] = None
    generation: int = 0
    origin: str = "manual"
    created_at: datetime = field(default_factory=datetime.now)

    @property
    def id(self) -> str:
        return _digest(self.params)

    def child(self, changes: Mapping[str, Any], origin: str = "mutation") -> "Variant":
        merged = {**dict(self.params), **dict(changes)}
        return Variant(
            params=merged,
            parent=self.id,
            generation=self.generation + 1,
            origin=origin,
        )

    def describe(self) -> str:
        shown = ", ".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.id} gen{self.generation} [{shown}]"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "params": dict(self.params),
            "parent": self.parent,
            "generation": self.generation,
            "origin": self.origin,
            "created_at": self.created_at.isoformat(timespec="seconds"),
        }


@dataclass(frozen=True)
class Score:
    """The result of measuring a variant on data it did not train on.

    `samples` is the size of the held-out set, and it is part of the score
    rather than metadata because a 100% accuracy on four examples and a 91% on
    four hundred are not comparable numbers, and a gate that cannot see the
    difference will happily promote the former.
    """

    accuracy: float
    latency_ms: float
    samples: int
    detail: Dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.samples > 0

    def better_than(self, other: "Score", margin: float) -> bool:
        """Strictly better on accuracy by at least `margin`.

        Strict on purpose: an equal score is not a reason to churn a
        configuration, and `>=` with a zero margin would let noise promote
        itself indefinitely.
        """
        return self.accuracy - other.accuracy >= margin

    def describe(self) -> str:
        return (
            f"accuracy {self.accuracy:.1%} on {self.samples} held-out, "
            f"{self.latency_ms:.3f} ms"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accuracy": round(self.accuracy, 4),
            "latency_ms": round(self.latency_ms, 4),
            "samples": self.samples,
            **self.detail,
        }


@dataclass(frozen=True)
class Measurement:
    """A variant and its score, kept together so neither travels alone."""

    variant: Variant
    score: Score

    def describe(self) -> str:
        return f"{self.variant.describe()} -> {self.score.describe()}"

    def to_dict(self) -> Dict[str, Any]:
        return {"variant": self.variant.to_dict(), "score": self.score.to_dict()}


def search_space(space: Mapping[str, Tuple[Any, ...]]) -> Tuple[Dict[str, Any], ...]:
    """Every combination in a parameter grid, in a deterministic order.

    Deterministic because a search that explores in a different order each run
    produces a different "best" from the same data, and an optimiser that
    cannot be reproduced cannot be reviewed.
    """
    keys = sorted(space)
    combinations: list[Dict[str, Any]] = [{}]
    for key in keys:
        values = space[key]
        combinations = [
            {**existing, key: value} for existing in combinations for value in values
        ]
    return tuple(combinations)
