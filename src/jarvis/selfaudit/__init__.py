"""Self-audit: the system's own definition of "good", and the loop that closes on it.

`optimize.self_improve` can make a registered function faster and prove it. What
it never had was a target - it optimizes a gradient with no notion of done. This
package supplies the missing half: a mechanized definition of 20/20, a score
against it, and a loop that closes the gaps it is permitted to close and names
the ones it is not.

    from jarvis.selfaudit import Scorer, SelfUpgradeLoop

    card = Scorer().run()
    print(card.score)            # e.g. 11.4 out of 20

    loop = SelfUpgradeLoop()
    cycle = loop.run()           # proposes; applies nothing until enabled

The authority model is inherited rather than reinvented: nothing edits existing
source, nothing touches a protected capability, autonomy is off until switched
on once, and correctness is a floor the loop cannot trade away.
"""

from __future__ import annotations

from .criteria import (
    Autonomy,
    Cost,
    Criterion,
    Measurement,
    by_id,
    default_criteria,
)
from .gaps import Effort, Gap, plan, projected, rank, reachable_unattended
from .loop import (
    REMEDIES,
    UNTOUCHABLE,
    Applied,
    Cycle,
    LoopSettings,
    Proposal,
    SelfUpgradeLoop,
)
from .scorer import (
    DEFAULT_GOAL,
    DEFAULT_TARGET,
    SCALE,
    Result,
    ScoreCard,
    Scorer,
)

__all__ = [
    "Autonomy",
    "Cost",
    "Criterion",
    "Measurement",
    "by_id",
    "default_criteria",
    "Effort",
    "Gap",
    "plan",
    "projected",
    "rank",
    "reachable_unattended",
    "REMEDIES",
    "UNTOUCHABLE",
    "Applied",
    "Cycle",
    "LoopSettings",
    "Proposal",
    "SelfUpgradeLoop",
    "SCALE",
    "DEFAULT_TARGET",
    "DEFAULT_GOAL",
    "Result",
    "ScoreCard",
    "Scorer",
]
