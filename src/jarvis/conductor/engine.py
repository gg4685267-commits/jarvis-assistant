"""The decision engine: seven questions in parallel, one ruling out.

What "in parallel" buys is subtler than it looks. The lexical answerer runs all
seven in well under a millisecond, so concurrency wins nothing there - the
parallelism matters because the *shape* has to stay the same when a model
answers instead, where seven sequential round trips would be seven times the
latency. Building the sequential version first and parallelising later means
rewriting the contract, so the contract is parallel from the start and the fast
path simply satisfies it trivially.

The engine's real job is the thing the architecture diagram leaves implicit:
**deciding which answerer to ask.** Escalation is per-question, not per-
utterance. "scroll down" is answered lexically and never touches a model, while
the same utterance's `target` question may escalate if the page is full of
near-identical buttons. Escalating the whole batch because one question was
uncertain is how a 0.3 ms decision becomes a 900 ms one.

Every pass is tagged with the transcript revision it was launched against, and
`decide()` refuses to return a ruling for a revision that has already been
superseded. A ruling that arrives late is not a late answer to the current
question; it is a confident answer to a question nobody is asking any more.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence

from .constants import FAST_BUDGET_MS
from .gate import PolicyGate, Ruling, Verdict
from .questions import Answer, Beliefs, Intent, Lexical, Question
from .targets import Element, Snapshot

logger = logging.getLogger("jarvis.conductor.engine")


class Escalator(Protocol):
    """A model-backed answerer. Optional; the engine runs without one."""

    async def answer(
        self, text: str, questions: Sequence[Question], context: dict
    ) -> Dict[Question, Answer]:
        ...


@dataclass
class Situation:
    """Everything the engine knows about the world right now."""

    transcript: str = ""
    revision: int = 0
    final: bool = False
    wake_used: bool = False
    silence_committed: bool = False
    snapshot: Optional[Snapshot] = None

    @property
    def elements(self) -> List[Element]:
        return self.snapshot.clickable if self.snapshot else []

    @property
    def current_url(self) -> str:
        return self.snapshot.url if self.snapshot else ""


@dataclass
class Decision:
    """One complete pass: what was believed, what was ruled, how long it took."""

    beliefs: Beliefs
    ruling: Ruling
    revision: int
    elapsed_ms: float
    escalated: List[Question] = field(default_factory=list)
    stale: bool = False

    @property
    def verdict(self) -> Verdict:
        return self.ruling.verdict

    def to_dict(self) -> dict:
        return {
            "revision": self.revision,
            "verdict": self.ruling.verdict.value,
            "reason": self.ruling.reason,
            "intent": self.ruling.intent.value,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "escalated": [q.value for q in self.escalated],
            "stale": self.stale,
            "trace": self.ruling.trace,
            "beliefs": self.beliefs.to_dict(),
        }


#: Per-question confidence below which a model is worth asking, when one exists.
#: Tuned so the common commands never escalate: a leading imperative scores 0.92
#: on is_command and 0.72+ on intent, both comfortably clear.
_ESCALATE_BELOW: Dict[Question, float] = {
    Question.IS_COMMAND: 0.55,
    Question.INTENT: 0.60,
    Question.TARGET: 0.50,
    Question.COMPLETE: 0.55,
    Question.DESTRUCTIVE: 0.70,
    Question.SITE: 0.45,
    Question.ADDRESSED_TO_ME: 0.50,
}

#: Questions that must never be delegated to a model. Destructiveness is
#: decided by a word list that a person can read and audit; handing it to an
#: inference call means the gate's strongest branch depends on something that
#: can be talked into a different answer by the page it is reading.
_NEVER_ESCALATE = frozenset({Question.DESTRUCTIVE})


class DecisionEngine:
    """Answers the seven, applies the gate, and reports what it cost."""

    def __init__(
        self,
        gate: Optional[PolicyGate] = None,
        lexical: Optional[Lexical] = None,
        escalator: Optional[Escalator] = None,
        budget_ms: int = FAST_BUDGET_MS,
    ) -> None:
        self.gate = gate or PolicyGate()
        self.lexical = lexical or Lexical()
        self.escalator = escalator
        self.budget_ms = budget_ms
        self.passes = 0
        self.escalations = 0
        self.over_budget = 0
        self._latencies: List[float] = []

    # ---- answering ---------------------------------------------------------

    def _lexical_pass(self, s: Situation) -> Dict[Question, Answer]:
        return self.lexical.answer_all(
            s.transcript,
            final=s.final,
            elements=s.elements,
            current_url=s.current_url,
            wake_used=s.wake_used,
        )

    def _relevant(self, q: Question, answers: Dict[Question, Answer],
                  s: Situation) -> bool:
        """Whether the gate will actually consult this question.

        Escalating a question the gate never reads is pure cost. The obvious
        case is targeting: "go to youtube" names no element, `Intent.NAVIGATE`
        is in the gate's targetless set, and asking a model to resolve a target
        against an empty snapshot spends a round trip to answer something
        nobody will look at.
        """
        if q is not Question.TARGET:
            return True
        from .gate import _TARGETLESS  # noqa: PLC0415 - avoids an import cycle

        intent = answers[Question.INTENT].value
        if intent in _TARGETLESS:
            return False
        # A model cannot pick an element out of a snapshot that does not exist.
        return bool(s.elements)

    def _uncertain(
        self, answers: Dict[Question, Answer], s: Situation
    ) -> List[Question]:
        out = []
        for q, a in answers.items():
            if q in _NEVER_ESCALATE:
                continue
            if not self._relevant(q, answers, s):
                continue
            if a.confidence < _ESCALATE_BELOW.get(q, 0.5):
                out.append(q)
        return out

    async def _escalate(
        self, s: Situation, questions: List[Question]
    ) -> Dict[Question, Answer]:
        if not self.escalator or not questions:
            return {}
        context = {
            "url": s.current_url,
            "title": s.snapshot.title if s.snapshot else "",
            # Element text is fenced individually by describe(); the engine
            # never hands raw page text to an answerer.
            "elements": [
                {"index": e.index, "role": e.role, "described": e.describe()}
                for e in s.elements
            ],
        }
        try:
            return await self.escalator.answer(s.transcript, questions, context)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - an escalation failure degrades, never crashes
            logger.debug(f"escalation failed, keeping lexical answers: {e}")
            return {}

    # ---- the pass ----------------------------------------------------------

    async def decide(
        self, s: Situation, current_revision: Optional[int] = None
    ) -> Decision:
        """One full pass. Cancellable at every await."""
        started = time.perf_counter()
        self.passes += 1

        answers = self._lexical_pass(s)
        escalated: List[Question] = []

        uncertain = self._uncertain(answers, s)
        if uncertain and self.escalator is not None:
            improved = await self._escalate(s, uncertain)
            for q, a in improved.items():
                # A model may only *replace* an answer it was asked about, and
                # only when it is more confident than the lexical one. It can
                # never introduce an answer to a question it was not asked.
                if q in uncertain and a.confidence > answers[q].confidence:
                    answers[q] = a
                    escalated.append(q)
            self.escalations += len(escalated)

        elapsed = (time.perf_counter() - started) * 1000.0
        self._latencies.append(elapsed)
        if elapsed > self.budget_ms:
            self.over_budget += 1

        beliefs = Beliefs(answers=answers, revision=s.revision,
                          elapsed_ms=elapsed)

        ruling = self.gate.rule(
            beliefs,
            silence_committed=s.silence_committed,
            final=s.final,
            financial=self.lexical.is_financial(s.transcript),
        )

        stale = current_revision is not None and s.revision < current_revision
        if stale:
            # Downgrade rather than discard: the caller still wants the telemetry,
            # and a stale ACT must never reach the executor.
            ruling = Ruling(
                Verdict.IGNORE,
                f"superseded: decided at r{s.revision}, now at r{current_revision}",
                intent=ruling.intent,
                trace=ruling.trace + ["stale=true"],
            )

        return Decision(
            beliefs=beliefs,
            ruling=ruling,
            revision=s.revision,
            elapsed_ms=elapsed,
            escalated=escalated,
            stale=stale,
        )

    # ---- telemetry ---------------------------------------------------------

    def stats(self) -> dict:
        lat = sorted(self._latencies)
        def pct(p: float) -> float:
            if not lat:
                return 0.0
            i = min(len(lat) - 1, int(round(p * (len(lat) - 1))))
            return round(lat[i], 3)
        return {
            "passes": self.passes,
            "escalations": self.escalations,
            "over_budget": self.over_budget,
            "budget_ms": self.budget_ms,
            "p50_ms": pct(0.50),
            "p95_ms": pct(0.95),
            "p99_ms": pct(0.99),
            "has_escalator": self.escalator is not None,
        }
