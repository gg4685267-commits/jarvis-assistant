"""The policy gate. Code, not inference.

This is the file that decides what happens, and it contains no intelligence at
all - by design. The decision engine produces beliefs with confidences; this
compares those numbers against the thresholds in `constants.py` and returns one
of six verdicts. Nothing here calls a model, and nothing here is adaptive.

That split is the entire safety argument. A model that both forms a belief and
decides what the belief entitles it to do has no gate; it has a suggestion box.
Keeping the authority in straight-line code means the whole policy can be read
in one sitting, tested exhaustively, and changed by a person who does not have
to reason about a model to predict the effect.

**Order matters and is not negotiable.** Financial is checked before
everything, because a hard deny that can be reached past by any other branch is
not a hard deny. Then addressing, then command, then completeness, then target,
then destructiveness. Each stage can only ever *reduce* what happens next.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .constants import (
    ADDRESSED_MIN,
    COMPLETE_MIN,
    DESTRUCTIVE_MIN,
    INTENT_MIN,
    IS_COMMAND_MIN,
    TARGET_MIN,
)
from .questions import Beliefs, Intent, Question

logger = logging.getLogger("jarvis.conductor.gate")


class Verdict(str, Enum):
    """What the gate permits. Ordered from least to most consequential."""

    #: Not addressed to us, or not a command. Drop it, say nothing.
    IGNORE = "ignore"
    #: Probably a command, but not finished. Keep listening.
    WAIT = "wait"
    #: We know what is meant but not which element. Show numbered overlays.
    DISAMBIGUATE = "disambiguate"
    #: Irreversible. Draft it, show it, require a human yes.
    CONFIRM = "confirm"
    #: Refused outright. There is no confirmation that unlocks this.
    DENY = "deny"
    #: Go.
    ACT = "act"


@dataclass(frozen=True)
class Ruling:
    """The gate's decision, with the reason it can be argued with."""

    verdict: Verdict
    reason: str
    intent: Intent = Intent.UNKNOWN
    target: Optional[object] = None
    site: Optional[str] = None
    #: Every threshold comparison made, in order, for the audit log.
    trace: List[str] = field(default_factory=list)

    @property
    def acts(self) -> bool:
        return self.verdict is Verdict.ACT

    @property
    def needs_human(self) -> bool:
        return self.verdict in (Verdict.CONFIRM, Verdict.DISAMBIGUATE)

    def describe(self) -> str:
        return f"{self.verdict.value.upper()}: {self.reason}"


#: Intents that name no element and therefore skip the targeting stage.
_TARGETLESS = frozenset(
    {Intent.BACK, Intent.FORWARD, Intent.SCROLL, Intent.CLOSE,
     Intent.NAVIGATE, Intent.SEARCH}
)


class PolicyGate:
    """Thresholds in, verdict out. No state, no learning, no model."""

    def __init__(
        self,
        is_command_min: float = IS_COMMAND_MIN,
        intent_min: float = INTENT_MIN,
        target_min: float = TARGET_MIN,
        complete_min: float = COMPLETE_MIN,
        destructive_min: float = DESTRUCTIVE_MIN,
        addressed_min: float = ADDRESSED_MIN,
        require_wake: bool = False,
    ) -> None:
        self.is_command_min = is_command_min
        self.intent_min = intent_min
        self.target_min = target_min
        self.complete_min = complete_min
        self.destructive_min = destructive_min
        self.addressed_min = addressed_min
        #: When True, a bare imperative with no wake word is ignored.
        self.require_wake = require_wake

    def rule(
        self,
        beliefs: Beliefs,
        *,
        silence_committed: bool = False,
        final: bool = False,
        financial: bool = False,
    ) -> Ruling:
        trace: List[str] = []

        def note(label: str, value: float, threshold: float, passed: bool) -> None:
            trace.append(
                f"{label}={value:.2f} {'>=' if passed else '<'} {threshold:.2f}"
            )

        intent = beliefs.value(Question.INTENT, Intent.UNKNOWN)
        site = beliefs.value(Question.SITE)
        target = beliefs.value(Question.TARGET)

        # -- 0. financial, before anything else can reach past it ------------
        if financial:
            trace.append("financial=hard_denied")
            return Ruling(
                Verdict.DENY,
                "payment actions are refused outright; no confirmation unlocks "
                "them. A human presses the button.",
                intent=intent, trace=trace,
            )

        # -- 1. addressed to us ---------------------------------------------
        addressed = beliefs.confidence(Question.ADDRESSED_TO_ME)
        addressed_ok = beliefs.truth(Question.ADDRESSED_TO_ME) and (
            addressed >= self.addressed_min
        )
        note("addressed", addressed, self.addressed_min, addressed_ok)
        if self.require_wake and not addressed_ok:
            return Ruling(Verdict.IGNORE, "not addressed to the assistant",
                          intent=intent, trace=trace)

        # -- 2. is this a command at all ------------------------------------
        cmd_conf = beliefs.confidence(Question.IS_COMMAND)
        is_cmd = beliefs.truth(Question.IS_COMMAND) and cmd_conf >= self.is_command_min
        note("is_command", cmd_conf, self.is_command_min, is_cmd)
        if not is_cmd:
            return Ruling(Verdict.IGNORE, "not a command", intent=intent,
                          trace=trace)

        # -- 3. which command ------------------------------------------------
        intent_conf = beliefs.confidence(Question.INTENT)
        intent_ok = intent is not Intent.UNKNOWN and intent_conf >= self.intent_min
        note("intent", intent_conf, self.intent_min, intent_ok)
        if not intent_ok:
            return Ruling(
                Verdict.WAIT,
                f"intent unclear at {intent_conf:.2f}; listening for more",
                intent=intent, trace=trace,
            )

        # -- 4. is the sentence finished -------------------------------------
        complete_conf = beliefs.confidence(Question.COMPLETE)
        complete_ok = beliefs.truth(Question.COMPLETE) and (
            complete_conf >= self.complete_min
        )
        note("complete", complete_conf, self.complete_min, complete_ok)
        committed = complete_ok or silence_committed or final
        if not committed:
            trace.append(f"silence={silence_committed} final={final}")
            return Ruling(
                Verdict.WAIT,
                "sentence not finished and no silence or final result yet",
                intent=intent, trace=trace,
            )
        if not complete_ok:
            trace.append(
                f"committed by {'final result' if final else 'silence'} "
                "despite low completeness"
            )

        # -- 5. which element ------------------------------------------------
        if intent not in _TARGETLESS:
            target_conf = beliefs.confidence(Question.TARGET)
            target_ok = target is not None and target_conf >= self.target_min
            note("target", target_conf, self.target_min, target_ok)
            if not target_ok:
                return Ruling(
                    Verdict.DISAMBIGUATE,
                    f"target unclear at {target_conf:.2f}; asking which one",
                    intent=intent, target=target, site=site, trace=trace,
                )

        # -- 6. is it irreversible -------------------------------------------
        destructive_conf = beliefs.confidence(Question.DESTRUCTIVE)
        destructive = beliefs.truth(Question.DESTRUCTIVE) and (
            destructive_conf >= self.destructive_min
        )
        note("destructive", destructive_conf, self.destructive_min, destructive)
        if destructive:
            return Ruling(
                Verdict.CONFIRM,
                "irreversible action; drafted and waiting for a human yes",
                intent=intent, target=target, site=site, trace=trace,
            )

        # -- go ---------------------------------------------------------------
        return Ruling(
            Verdict.ACT,
            f"{intent.value} cleared every gate",
            intent=intent, target=target, site=site, trace=trace,
        )
