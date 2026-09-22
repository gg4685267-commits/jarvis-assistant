"""Turning the probes into one number the loop can act on.

The score is out of 20 because that is the scale the operator asked for, and
because a small integer scale forces the weights to mean something: at 20
points total, a 4-point criterion is a fifth of the entire system and had
better be load-bearing.

Two properties matter more than the number itself:

**Unmeasurable is excluded, not failed.** A criterion whose probe could not run
leaves the denominator. Scoring an unrunnable probe as zero understates the
system in exactly the way that makes a score useless for deciding what to work
on next - the loop would chase a gap that is really a missing tool.

**The score is reproducible and diffable.** Two runs over an unchanged tree
produce the same number and the same per-criterion breakdown, so a delta is
always attributable to a change in the system rather than to sampling.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .criteria import (
    PROJECT_ROOT,
    Autonomy,
    Cost,
    Criterion,
    Measurement,
    default_criteria,
)

logger = logging.getLogger("jarvis.selfaudit.scorer")

#: The scale the operator asked for.
SCALE = 20.0

#: Below this, the upgrade loop has work to do.
DEFAULT_TARGET = 18.0

#: What the loop is actually aiming for. The target is the trigger; this is
#: the goal. They are different numbers on purpose - a loop that stops at the
#: trigger oscillates around it forever.
DEFAULT_GOAL = 20.0

#: Probes at or above this cost are skipped unless explicitly requested.
_COST_ORDER = {Cost.FAST: 0, Cost.MEDIUM: 1, Cost.SLOW: 2}


@dataclass(frozen=True)
class Result:
    """One criterion, measured."""

    criterion: Criterion
    measurement: Measurement

    @property
    def id(self) -> str:
        return self.criterion.id

    @property
    def earned(self) -> float:
        return self.criterion.weight * self.measurement.score

    @property
    def possible(self) -> float:
        return self.criterion.weight if self.measurement.known else 0.0

    @property
    def shortfall(self) -> float:
        """Weighted points this criterion is leaving on the table."""
        return self.possible - self.earned

    @property
    def satisfied(self) -> bool:
        return self.measurement.known and self.measurement.score >= 0.999


@dataclass
class ScoreCard:
    """The whole system, scored."""

    results: List[Result] = field(default_factory=list)
    skipped: List[Criterion] = field(default_factory=list)
    scale: float = SCALE
    target: float = DEFAULT_TARGET
    goal: float = DEFAULT_GOAL
    at: float = field(default_factory=time.time)

    # ---- aggregate ---------------------------------------------------------

    @property
    def earned(self) -> float:
        return sum(r.earned for r in self.results)

    @property
    def possible(self) -> float:
        return sum(r.possible for r in self.results)

    @property
    def score(self) -> float:
        """Out of `scale`. Zero possible means nothing was measurable."""
        if self.possible <= 0:
            return 0.0
        return round(self.earned / self.possible * self.scale, 2)

    @property
    def below_target(self) -> bool:
        return self.score < self.target

    @property
    def perfect(self) -> bool:
        return self.score >= self.goal

    @property
    def unknown(self) -> List[Result]:
        return [r for r in self.results if not r.measurement.known]

    @property
    def failing(self) -> List[Result]:
        """Anything leaving points on the table, worst first."""
        return sorted(
            (r for r in self.results if r.measurement.known and not r.satisfied),
            key=lambda r: r.shortfall,
            reverse=True,
        )

    # ---- per level ---------------------------------------------------------

    def by_level(self) -> Dict[int, Dict[str, float]]:
        levels: Dict[int, Dict[str, float]] = {}
        for r in self.results:
            slot = levels.setdefault(
                r.criterion.level, {"earned": 0.0, "possible": 0.0, "n": 0}
            )
            slot["earned"] += r.earned
            slot["possible"] += r.possible
            slot["n"] += 1
        for slot in levels.values():
            slot["score"] = (
                round(slot["earned"] / slot["possible"] * 100, 1)
                if slot["possible"] > 0
                else 0.0
            )
        return dict(sorted(levels.items()))

    # ---- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "at": self.at,
            "score": self.score,
            "scale": self.scale,
            "target": self.target,
            "goal": self.goal,
            "below_target": self.below_target,
            "perfect": self.perfect,
            "earned": round(self.earned, 3),
            "possible": round(self.possible, 3),
            "levels": self.by_level(),
            "criteria": [
                {
                    "id": r.id,
                    "level": r.criterion.level,
                    "name": r.criterion.name,
                    "weight": r.criterion.weight,
                    "score": round(r.measurement.score, 3),
                    "known": r.measurement.known,
                    "satisfied": r.satisfied,
                    "shortfall": round(r.shortfall, 3),
                    "autonomy": r.criterion.autonomy.value,
                    "evidence": r.measurement.evidence,
                    "remedy": r.criterion.remedy,
                }
                for r in self.results
            ],
            "skipped": [c.id for c in self.skipped],
        }


class Scorer:
    """Runs the criteria and assembles a ScoreCard."""

    def __init__(
        self,
        root: Optional[Path] = None,
        criteria: Optional[List[Criterion]] = None,
        target: float = DEFAULT_TARGET,
        goal: float = DEFAULT_GOAL,
    ) -> None:
        self.root = Path(root) if root else PROJECT_ROOT
        self.criteria = criteria if criteria is not None else default_criteria()
        self.target = target
        self.goal = goal

    def run(self, max_cost: Cost = Cost.MEDIUM) -> ScoreCard:
        """Measure everything at or below `max_cost`.

        A probe that raises is recorded as UNKNOWN rather than crashing the
        run. A scorer that dies on one bad probe tells you nothing about the
        other twenty-two.
        """
        card = ScoreCard(scale=SCALE, target=self.target, goal=self.goal)
        ceiling = _COST_ORDER[max_cost]
        for criterion in self.criteria:
            if _COST_ORDER[criterion.cost] > ceiling:
                card.skipped.append(criterion)
                continue
            try:
                measurement = criterion.probe(self.root)
            except Exception as e:  # noqa: BLE001 - one probe must not sink the run
                logger.debug(f"probe {criterion.id} raised: {e}")
                measurement = Measurement.unknown(f"probe raised {type(e).__name__}: {e}")
            card.results.append(Result(criterion, measurement))
        return card

    # ---- history -----------------------------------------------------------

    def history_path(self) -> Path:
        return self.root / ".selfaudit" / "history.jsonl"

    def record(self, card: ScoreCard) -> Path:
        """Append the score to a durable history so progress is a series.

        The audit's own finding was that performance numbers lived in a
        markdown file rather than being tracked. This is the correction: every
        run is one line, so `score over time` is a query rather than an
        archaeology exercise.
        """
        path = self.history_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "at": card.at,
            "score": card.score,
            "target": card.target,
            "earned": round(card.earned, 3),
            "possible": round(card.possible, 3),
            "failing": [r.id for r in card.failing],
            "unknown": [r.id for r in card.unknown],
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        return path

    def history(self, limit: int = 20) -> List[dict]:
        path = self.history_path()
        if not path.exists():
            return []
        rows = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        except (OSError, ValueError) as e:
            logger.debug(f"history unreadable: {e}")
            return []
        return rows[-limit:]
