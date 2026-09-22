"""Who "him" is, and how sure we are allowed to be about it.

This is §4's Contextual Entity Resolver and §28F's balance in one object: do
not ask a question whose answer is already known, and do not invent an answer
that is not. Both halves are failures, and they fail in opposite directions,
so the resolver's whole job is to produce an honest number and let a threshold
decide - never to be clever.

**The confidence is a product of four independent things**, which is why it is
computed rather than tabulated:

1. `event.confidence` - how sure the *observation* was. A notification that
   named the sender is near-certain; a window-title scrape is not.
2. `match.strength` - how much the *phrase* claimed. "the person I just
   messaged" asserts a slot; "someone" asserts only that a person is meant.
3. `_recency(age)` - "अभी" means seconds. An event eighteen seconds old is
   almost certainly the referent; one from yesterday almost certainly is not.
4. `_channel_factor` - saying "on WhatsApp" when the candidate came from email
   is evidence *against*, not merely absence of evidence for.

Multiplying keeps any one of them able to veto. A perfectly recent event
observed with low confidence cannot reach the execute threshold, and neither
can a high-confidence observation from last Tuesday.

**Ambiguity is measured as a ratio, not a count.** Two candidates is not
ambiguous if the first is twice as strong as the second; §28A is explicit that
"Rahul or Aman?" is only correct when they are genuinely comparable. The gate
is `AMBIGUITY_RATIO`, and the resulting question is the shortest one that can
distinguish them, because a paragraph of explanation is its own failure.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence

from .events import Direction, EventKind, InteractionEvent, Source
from .graph import InteractionGraph
from .references import ReferenceClass, ReferenceMatch, ReferenceTarget, find

logger = logging.getLogger("jarvis.interaction.resolver")

#: §4. At or above this, act without asking.
EXECUTE_THRESHOLD = 0.90
#: §4. Between this and EXECUTE_THRESHOLD, try harder with more context.
ENRICH_THRESHOLD = 0.70
#: Below ENRICH_THRESHOLD nothing is proposed at all. Guessing here is the
#: failure mode the whole module exists to avoid.

#: An event younger than this is treated as fully current - "just now" really
#: does mean the last couple of minutes, and decaying inside that window would
#: make the demo scenario (18 seconds) score worse than it deserves.
FRESH_SECONDS = 120.0
#: After the fresh window, confidence halves every this many seconds.
HALF_LIFE_SECONDS = 1800.0
#: Recency never drives a candidate below this on its own; age is evidence,
#: not disqualification, and the other three factors still have to agree.
RECENCY_FLOOR = 0.55

#: Two candidates closer than this in score are genuinely comparable, so §28A
#: says ask - briefly. Further apart than this and the leader simply wins.
AMBIGUITY_RATIO = 0.85

#: §28A: an indefinite phrase ("एक बंदे को", "someone") asserts only that a person
#: is meant - but if the recent context holds exactly one person, that phrase
#: is not vague at all, it is fully determined *by the context*. This is the
#: bonus that turns "would you like me to call Rahul?" into calling Rahul. It
#: applies only when there is genuinely one candidate, so it can never paper
#: over a choice.
UNIQUENESS_BONUS = 1.18

#: Between two people both inside the fresh window, the more recent one is
#: still the better guess. `_recency` alone cannot express that - it is flat
#: below FRESH_SECONDS by design - so rank supplies the fine-grained ordering
#: that recency deliberately throws away.
RECENCY_RANK_PENALTY = 0.07

#: How far back "recent" reaches when a phrase names no slot at all.
DEFAULT_WINDOW_SECONDS = 6 * 3600.0


class Decision(str, Enum):
    """What the caller should do with this resolution."""

    EXECUTE = "execute"
    #: One candidate, but not confident enough to act unasked.
    CONFIRM = "confirm"
    #: Several comparable candidates. `question` holds the short form.
    DISAMBIGUATE = "disambiguate"
    #: Nothing usable. §28F: ask who, plainly.
    ASK = "ask"


@dataclass
class Candidate:
    """One person the reference might mean, and the arithmetic behind it."""

    name: str
    event: InteractionEvent
    score: float
    #: Every factor, kept so the HUD and the tests can show the working.
    factors: Dict[str, float] = field(default_factory=dict)
    person_id: Optional[str] = None
    phone: Optional[str] = None

    @property
    def age_seconds(self) -> float:
        return self.event.age_seconds

    def describe(self) -> str:
        return (
            f"{self.name} ({self.score:.2f}) from {self.event.describe()}"
        )


@dataclass
class ContextResolution:
    """The resolver's answer. Always says how sure and always says why."""

    decision: Decision
    reference: Optional[ReferenceMatch] = None
    candidate: Optional[Candidate] = None
    alternatives: List[Candidate] = field(default_factory=list)
    question: Optional[str] = None
    reason: str = ""

    @property
    def resolved(self) -> bool:
        return self.decision is Decision.EXECUTE and self.candidate is not None

    @property
    def name(self) -> Optional[str]:
        return self.candidate.name if self.candidate else None

    @property
    def confidence(self) -> float:
        return self.candidate.score if self.candidate else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reference": self.reference.phrase if self.reference else None,
            "target": self.reference.target.value if self.reference else None,
            "candidate": self.candidate.name if self.candidate else None,
            "confidence": round(self.confidence, 4),
            "age_seconds": round(self.candidate.age_seconds, 1) if self.candidate else None,
            "source": self.candidate.event.source.value if self.candidate else None,
            "alternatives": [c.name for c in self.alternatives],
            "question": self.question,
            "reason": self.reason,
            "factors": dict(self.candidate.factors) if self.candidate else {},
        }


def _recency(age_seconds: float) -> float:
    """1.0 while fresh, then a half-life decay down to RECENCY_FLOOR."""
    if age_seconds <= FRESH_SECONDS:
        return 1.0
    elapsed = age_seconds - FRESH_SECONDS
    decayed = 0.5 ** (elapsed / HALF_LIFE_SECONDS)
    return max(RECENCY_FLOOR, decayed)


def _channel_factor(event: InteractionEvent, channel: Optional[str]) -> float:
    """Saying "on WhatsApp" is evidence for one source and against the others."""
    if not channel:
        return 1.0
    if event.source.value == channel:
        return 1.0
    # An explicitly named channel that does not match is a real mismatch. Not
    # zero - the user may have misremembered which app - but enough to lose.
    return 0.55


#: Which slots each target consults, in §4's priority order. A target that
#: lists several falls through them until one holds a person.
_LADDER: Dict[ReferenceTarget, Sequence[str]] = {
    ReferenceTarget.LAST_MESSAGED_CONTACT: (
        "last_message_sent",
        "last_whatsapp_conversation",
        "last_contacted_person",
    ),
    ReferenceTarget.LAST_INCOMING_SENDER: (
        "last_message_received",
        "last_notification",
    ),
    ReferenceTarget.LAST_CALL_PARTICIPANT: ("last_call",),
    ReferenceTarget.LAST_MISSED_CALLER: ("last_missed_call", "last_call"),
    ReferenceTarget.LAST_CONVERSATION_PARTICIPANT: (
        "last_whatsapp_conversation",
        "last_contact_interaction",
        "last_call",
    ),
    ReferenceTarget.LAST_CONTACTED_PERSON: (
        "last_contacted_person",
        "last_contact_interaction",
    ),
    ReferenceTarget.CURRENT_CONTEXT_PERSON: (
        "last_contacted_person",
        "last_contact_interaction",
        "last_message_received",
    ),
    ReferenceTarget.ANY_RECENT_PERSON: (
        "last_message_sent",
        "last_contacted_person",
        "last_contact_interaction",
        "last_message_received",
    ),
}

#: Each step down a ladder costs a little confidence: the second-choice slot
#: answers a slightly different question than the one that was asked.
_LADDER_STEP_PENALTY = 0.06


class ContextualResolver:
    """Resolves contextual references against the interaction graph."""

    def __init__(
        self,
        graph: InteractionGraph,
        *,
        people=None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.graph = graph
        self.people = people
        self._clock = clock
        #: §16. The person this dialogue is currently about, set whenever
        #: JARVIS names one or resolves one. Held as (name, timestamp) so a
        #: stale focus from an hour ago cannot hijack "him".
        self._focus: Optional[tuple] = None

    # ---- conversational focus (§16) ---------------------------------------

    def set_focus(self, name: Optional[str]) -> None:
        """Remember who the conversation is about. Called after JARVIS names someone."""
        if name and name.strip():
            self._focus = (name.strip(), self._clock())
        else:
            self._focus = None

    @property
    def focus(self) -> Optional[str]:
        """The current conversational subject, if it is still fresh."""
        if not self._focus:
            return None
        name, when = self._focus
        if self._clock() - when > DEFAULT_WINDOW_SECONDS:
            return None
        return name

    def clear_focus(self) -> None:
        self._focus = None

    # ---- resolution --------------------------------------------------------

    def resolve(
        self,
        text: str,
        *,
        reference: Optional[ReferenceMatch] = None,
        action: str = "call",
    ) -> ContextResolution:
        """Work out who a request means. Never raises; always explains.

        `action` only shapes the wording of the question asked when nothing
        resolves - the resolver is not call-specific and must not pretend to
        be, or "message the person I just called" would ask the wrong thing.
        """
        match = reference or find(text or "")
        ask_question = f"Boss, who should I {action}?"
        if match is None:
            return ContextResolution(
                decision=Decision.ASK,
                reason="no contextual reference in the request",
            )

        candidates = self._candidates(match)
        if not candidates:
            return ContextResolution(
                decision=Decision.ASK,
                reference=match,
                question=ask_question,
                reason=f"nothing in the interaction graph answers {match.target.value}",
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        best = candidates[0]
        rest = candidates[1:]

        # §28A: comparable rivals mean ask, briefly. A clear leader means act.
        contenders = [
            c for c in rest if c.score >= best.score * AMBIGUITY_RATIO
        ]
        if contenders and best.score >= ENRICH_THRESHOLD:
            names = [best.name] + [c.name for c in contenders[:2]]
            return ContextResolution(
                decision=Decision.DISAMBIGUATE,
                reference=match,
                candidate=best,
                alternatives=contenders[:2],
                question=" or ".join(names) + "?",
                reason=(
                    f"{len(names)} candidates within "
                    f"{int((1 - AMBIGUITY_RATIO) * 100)}% of each other"
                ),
            )

        if best.score >= EXECUTE_THRESHOLD:
            decision = Decision.EXECUTE
            # Say how many were considered, not "single candidate" - there may
            # well have been others, they simply were not close.
            runner_up = f", next {rest[0].score:.2f}" if rest else ", no rival"
            reason = (
                f"{best.score:.2f} clears {EXECUTE_THRESHOLD}{runner_up}"
            )
        elif best.score >= ENRICH_THRESHOLD:
            decision = Decision.CONFIRM
            reason = (
                f"{best.score:.2f} is usable but below {EXECUTE_THRESHOLD}; "
                "confirming rather than guessing"
            )
        else:
            return ContextResolution(
                decision=Decision.ASK,
                reference=match,
                alternatives=candidates[:3],
                question=ask_question,
                reason=f"best candidate only scored {best.score:.2f}",
            )

        return ContextResolution(
            decision=decision,
            reference=match,
            candidate=best,
            alternatives=rest[:2],
            question=(f"{best.name}?" if decision is Decision.CONFIRM else None),
            reason=reason,
        )

    # ---- candidate assembly ------------------------------------------------

    def _candidates(self, match: ReferenceMatch) -> List[Candidate]:
        """Every person the reference could plausibly mean, scored."""
        by_name: Dict[str, Candidate] = {}

        for step, slot_name in enumerate(_LADDER.get(match.target, ())):
            event = self.graph.slot(slot_name)
            if event is None or not event.names_a_person:
                continue
            if not self._direction_ok(match.target, event):
                continue
            candidate = self._score(
                event, match, ladder_step=step, via=f"slot:{slot_name}"
            )
            self._keep_best(by_name, candidate)

        # An indefinite or pronominal phrase deserves a wider look: §28A's
        # "एक बंदे को call लगा दो" must find the one recent person even when
        # no single slot is decisive, and must find *all* of them when two
        # people are equally recent, so the ambiguity check has something to see.
        if match.kind in (ReferenceClass.INDEFINITE, ReferenceClass.PRONOMINAL):
            # `people_seen` is newest-first, so enumerate() is recency rank.
            # A window candidate is NOT charged the ladder penalty: an
            # indefinite phrase named no slot, so no slot can be the "wrong"
            # one. Charging it there was what let a 4-step penalty silently
            # decide between two people who messaged seconds apart - the
            # ladder discriminating where only recency has any right to.
            for rank, event in enumerate(
                self.graph.people_seen(DEFAULT_WINDOW_SECONDS).values()
            ):
                if not self._direction_ok(match.target, event):
                    continue
                candidate = self._score(
                    event, match, ladder_step=0, recency_rank=rank, via="window"
                )
                self._keep_best(by_name, candidate)

        candidates = list(by_name.values())

        # §28A. One candidate means the phrase is unambiguous in context,
        # however vague it was in isolation.
        if len(candidates) == 1 and match.kind is not ReferenceClass.SPECIFIC:
            only = candidates[0]
            only.score = min(1.0, only.score * UNIQUENESS_BONUS)
            only.factors["uniqueness"] = UNIQUENESS_BONUS

        return candidates

    @staticmethod
    def _keep_best(store: Dict[str, Candidate], candidate: Candidate) -> None:
        """One entry per person - the same person found twice is not two candidates.

        This matters for the ambiguity check: without it, Rahul reached via
        `last_message_sent` and again via `last_contacted_person` would look
        like two comparable people and produce "Rahul or Rahul?".
        """
        key = candidate.name.strip().lower()
        existing = store.get(key)
        if existing is None or candidate.score > existing.score:
            store[key] = candidate

    @staticmethod
    def _direction_ok(target: ReferenceTarget, event: InteractionEvent) -> bool:
        """Reject an event whose direction contradicts the phrase outright."""
        if target is ReferenceTarget.LAST_MESSAGED_CONTACT:
            return event.direction is not Direction.INCOMING
        if target is ReferenceTarget.LAST_INCOMING_SENDER:
            return event.direction is not Direction.OUTGOING
        return True

    def _score(
        self,
        event: InteractionEvent,
        match: ReferenceMatch,
        *,
        ladder_step: int,
        via: str,
        recency_rank: int = 0,
    ) -> Candidate:
        """The factors, multiplied, with the working kept."""
        observation = max(0.0, min(1.0, event.confidence))
        strength = match.strength
        recency = _recency(event.age_seconds)
        channel = _channel_factor(event, match.channel)
        ladder = max(0.0, 1.0 - ladder_step * _LADDER_STEP_PENALTY)
        rank = max(0.0, 1.0 - recency_rank * RECENCY_RANK_PENALTY)

        score = observation * strength * recency * channel * ladder * rank

        factors = {
            "observation": round(observation, 4),
            "reference_strength": round(strength, 4),
            "recency": round(recency, 4),
            "channel": round(channel, 4),
            "ladder": round(ladder, 4),
            "recency_rank": round(rank, 4),
        }

        name = (event.entity or "").strip()
        person_id = event.entity_id
        phone = event.meta.get("phone")

        # The contact book turns an observed label into a canonical person and
        # a number. A name that resolves is worth more than one that does not:
        # we can actually dial it.
        if self.people is not None and name:
            try:
                resolution = self.people.resolve(name)
            except Exception as e:  # pragma: no cover - registry is optional
                logger.debug(f"person resolution failed for {name!r}: {e}")
                resolution = None
            if resolution is not None and getattr(resolution, "resolved", False):
                person = getattr(resolution, "person", None)
                if person is not None:
                    name = getattr(person, "canonical_name", None) or name
                    person_id = getattr(person, "id", person_id)
                    phone = phone or self._phone_of(person)
                book = max(0.0, min(1.0, getattr(resolution, "confidence", 1.0)))
                # A known contact is corroboration, so it may only help, and
                # only a little: the observation already established who.
                bonus = 1.0 + 0.05 * book
                score *= bonus
                factors["contact_book"] = round(bonus, 4)

        # §16: if this dialogue has been about someone and the event agrees,
        # that is independent corroboration for a pronoun.
        focus = self.focus
        if focus and match.kind is ReferenceClass.PRONOMINAL and name:
            if focus.strip().lower() == name.strip().lower():
                score *= 1.08
                factors["focus"] = 1.08

        score = max(0.0, min(1.0, score))
        factors["via"] = via
        return Candidate(
            name=name or "unknown",
            event=event,
            score=score,
            factors=factors,
            person_id=person_id,
            phone=phone,
        )

    @staticmethod
    def _phone_of(person) -> Optional[str]:
        """A dialable number off a Person, if the contact book carries one.

        `Person.channels` is a tuple of channel *names* ("whatsapp"), not
        addresses, so it cannot supply a number - only `phone` can. Returning
        None here is the honest answer and the call path treats it as
        CONTACT_UNRESOLVED rather than dialling something invented.
        """
        value = getattr(person, "phone", None)
        return str(value) if value else None

    # ---- recording shortcuts ----------------------------------------------

    def note_outgoing_message(
        self,
        entity: str,
        *,
        source: Source = Source.WHATSAPP,
        confidence: float = 1.0,
        device: str = "pc",
        conversation_id: Optional[str] = None,
        summary: Optional[str] = None,
    ) -> InteractionEvent:
        """Convenience for the common write. Also sets conversational focus."""
        event = self.graph.record(
            InteractionEvent(
                kind=EventKind.MESSAGE_SENT,
                source=source,
                entity=entity,
                direction=Direction.OUTGOING,
                application=source.value,
                confidence=confidence,
                device=device,
                conversation_id=conversation_id,
                content_summary=summary,
            )
        )
        self.set_focus(entity)
        return event
