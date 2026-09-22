"""Turning a shortfall into work, and deciding who is allowed to do it.

A score on its own changes nothing. What makes the loop useful is that every
point not earned becomes a `Gap` carrying three things: how much it is worth,
what would close it, and - the part that matters - **who may close it**.

The authority question is settled here rather than at execution time, because
a system that decides its own permissions while it is acting has no
permissions. `Autonomy` comes from the criterion, is never computed from the
score, and can only ever be narrowed by this module, never widened.

The ordering is by *points per unit of effort*, not by points alone. A 4-point
gap that needs a week loses to three 2-point gaps that need ten minutes each,
which is exactly the ordering the audit arrived at by hand: push to a remote,
take a backup, start a model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

from .criteria import Autonomy, Criterion
from .scorer import Result, ScoreCard

logger = logging.getLogger("jarvis.selfaudit.gaps")


class Effort(str, Enum):
    """How much work closing a gap costs, in the audit's own scale."""

    XS = "XS"   # minutes
    S = "S"     # under an hour
    M = "M"     # a session
    L = "L"     # multiple sessions


_EFFORT_WEIGHT = {Effort.XS: 1.0, Effort.S: 2.5, Effort.M: 6.0, Effort.L: 15.0}

#: Effort estimates per criterion. Kept as data rather than inferred, because
#: an estimate a machine invents is a number with no author.
_EFFORT: Dict[str, Effort] = {
    "C01": Effort.S,
    "C02": Effort.XS,
    "C03": Effort.XS,
    "C04": Effort.M,
    "C05": Effort.M,
    "C06": Effort.M,
    "C07": Effort.M,
    "C08": Effort.XS,
    "C09": Effort.XS,
    "C10": Effort.S,
    "C11": Effort.M,
    "C12": Effort.M,
    "C13": Effort.M,
    "C14": Effort.M,
    "C15": Effort.XS,
    "C16": Effort.XS,
    "C17": Effort.XS,
    "C18": Effort.XS,
    "C19": Effort.M,
    "C20": Effort.XS,
    "C21": Effort.XS,
    "C22": Effort.S,
    "C23": Effort.XS,
}


@dataclass(frozen=True)
class Gap:
    """One unearned piece of the score, with who may close it."""

    id: str
    level: int
    name: str
    shortfall: float
    effort: Effort
    autonomy: Autonomy
    evidence: str
    remedy: str
    remedy_action: Optional[str] = None

    @property
    def leverage(self) -> float:
        """Points recovered per unit of effort. Higher is more urgent."""
        return self.shortfall / _EFFORT_WEIGHT[self.effort]

    @property
    def automatable(self) -> bool:
        """Whether the loop could close this without a human saying yes.

        Requires BOTH an additive classification and a concrete action this
        system knows how to perform. A gap with `ADDITIVE` autonomy but no
        `remedy_action` is still a human's job - there is nothing to run.
        """
        return self.autonomy is Autonomy.ADDITIVE and bool(self.remedy_action)

    def describe(self) -> str:
        return (
            f"[{self.id}] L{self.level} {self.name} "
            f"(-{self.shortfall:.2f} pts, {self.effort.value}, "
            f"{self.autonomy.value}) - {self.evidence}"
        )


def _effort_for(criterion: Criterion) -> Effort:
    return _EFFORT.get(criterion.id, Effort.M)


def gap_from(result: Result) -> Optional[Gap]:
    """A Gap for anything leaving points on the table, else None."""
    if not result.measurement.known:
        return None
    if result.satisfied:
        return None
    c = result.criterion
    return Gap(
        id=c.id,
        level=c.level,
        name=c.name,
        shortfall=round(result.shortfall, 3),
        effort=_effort_for(c),
        autonomy=c.autonomy,
        evidence=result.measurement.evidence,
        remedy=c.remedy,
        remedy_action=c.remedy_action,
    )


def rank(card: ScoreCard) -> List[Gap]:
    """Every gap, highest leverage first."""
    gaps = [g for g in (gap_from(r) for r in card.results) if g is not None]
    return sorted(gaps, key=lambda g: (g.leverage, g.shortfall), reverse=True)


def plan(card: ScoreCard) -> Dict[str, List[Gap]]:
    """The ranked gaps, split by who is allowed to act.

    `automatic` is what the loop may attempt unattended when the master switch
    is on. `proposals` need a yes. `manual` cannot be closed by writing code at
    all - a git remote, a running model, an installed package. That third
    bucket is not a limitation to engineer around; it is the honest statement
    that the highest-value gaps in this system are decisions, not code.
    """
    ranked = rank(card)
    automatic, proposals, manual = [], [], []
    for g in ranked:
        if g.automatable:
            automatic.append(g)
        elif g.autonomy in (Autonomy.MUTATING, Autonomy.SACRED):
            proposals.append(g)
        else:
            manual.append(g)
    return {"automatic": automatic, "proposals": proposals, "manual": manual}


def projected(card: ScoreCard, closing: List[Gap]) -> float:
    """What the score becomes if exactly these gaps close.

    Used to answer "is this batch of work worth doing" before doing it, and to
    detect the case the operator actually asked about: reaching the goal needs
    gaps the loop is not permitted to close on its own.
    """
    if card.possible <= 0:
        return 0.0
    recovered = sum(g.shortfall for g in closing)
    return round((card.earned + recovered) / card.possible * card.scale, 2)


def reachable_unattended(card: ScoreCard) -> float:
    """The ceiling the loop can reach with no human involvement at all."""
    return projected(card, plan(card)["automatic"])
