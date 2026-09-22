"""Resolving a spoken name to a specific person, or refusing to.

Every other layer in this system can be wrong and cost a retry. This one
cannot: a message delivered to the wrong person cannot be recalled, and on
2026-09-11 exactly that happened - a message intended for the user appeared
in his mother's chat. That incident is why this module exists and why its
central rule is a refusal rather than a guess.

The rule: `resolve()` never returns a person it is not sure about. A name
that matches nothing comes back UNKNOWN, a name that matches several people
comes back AMBIGUOUS carrying the candidates and a short question to ask,
and only an unambiguous match above the confidence floor comes back
RESOLVED. There is no code path that picks the most likely Rahul and
proceeds, because "most likely" is exactly the reasoning that sends a
message to the wrong Rahul.

Aliases are the other half. "mummy", "mataji" and "mother" all mean one
person, and asking which one they meant every time would be the kind of
interrogation that makes an assistant tiresome. So alias resolution is
exact-match and instant - it removes the *question*, not the *check*. The
resolved canonical name still travels with the action so the caller can
verify the target before dispatch (see `tools/apps/tools.py`, where
`send_message` carries `confirm_text` and sits in `ALWAYS_CONFIRM_CATEGORIES`).

This module deliberately does not store message content, does not infer
relationships nobody stated, and does not rank by anything it cannot show
you: every `Resolution` carries the evidence that produced it.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .knowledge import EntityType, KnowledgeGraph, Node, Relation

logger = logging.getLogger("jarvis.graph.people")

#: Below this, a match is not trusted enough to act on. Deliberately the same
#: floor as `fastpath.intents.IntentClassifier.MIN_CONFIDENCE` - a system that
#: trusts a name more loosely than it trusts a verb is inconsistent in the
#: direction that costs the most.
MIN_CONFIDENCE = 0.6

#: An exact alias hit is as certain as this module gets. Not 1.0: the alias
#: table itself was typed by a person and can be wrong.
ALIAS_CONFIDENCE = 0.97

#: A full canonical-name match with nothing competing for it.
UNIQUE_NAME_CONFIDENCE = 0.9

#: What a bare first name is worth before context ranking. Low on purpose -
#: "Rahul" on its own is not an identification.
BARE_FIRST_NAME_CONFIDENCE = 0.45

#: What one overlapping context (shared project, org, or relationship) adds.
CONTEXT_BONUS = 0.18

#: Ceiling on the context bonus, so a pile of weak signals cannot manufacture
#: certainty out of genuine ambiguity.
MAX_CONTEXT_BONUS = 0.36

_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, punctuation-stripped, whitespace-collapsed."""
    cleaned = _PUNCT_RE.sub(" ", str(text or "").lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


class Status(str, Enum):
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Person:
    """One identity record. Nothing here is inferred; it is all stated."""

    id: str
    canonical_name: str
    aliases: Tuple[str, ...] = ()
    relationship: str = ""
    organizations: Tuple[str, ...] = ()
    projects: Tuple[str, ...] = ()
    channels: Tuple[str, ...] = ()
    source: str = "user_statement"
    last_interaction: Optional[datetime] = None
    interactions: int = 0
    #: A dialable number, when one is known. Added for the phone bridge: a
    #: contact JARVIS can name but cannot dial is only half a contact. Last in
    #: the field order so positional construction anywhere else is unaffected.
    phone: str = ""

    @property
    def node(self) -> Node:
        return Node(EntityType.PERSON, self.canonical_name)

    @property
    def contexts(self) -> Tuple[str, ...]:
        """Every tag this person can be recognised by, normalised."""
        parts = list(self.organizations) + list(self.projects)
        if self.relationship:
            parts.append(self.relationship)
        return tuple(normalize(p) for p in parts if p)

    def describe(self) -> str:
        """A one-line answer to "who is X", in the assistant's own voice."""
        if self.relationship and self.projects:
            return (
                f"{self.canonical_name} is your "
                f"{self.relationship.replace('_', ' ')}. "
                f"You last worked together on {self.projects[0]}."
            )
        if self.relationship:
            return (
                f"{self.canonical_name} is your "
                f"{self.relationship.replace('_', ' ')}."
            )
        return self.canonical_name


@dataclass
class Resolution:
    """The outcome of one resolution attempt, with its reasoning attached."""

    status: Status
    person: Optional[Person] = None
    candidates: Tuple[Person, ...] = ()
    confidence: float = 0.0
    evidence: Tuple[str, ...] = ()
    query: str = ""

    @property
    def resolved(self) -> bool:
        return self.status is Status.RESOLVED and self.person is not None

    def question(self) -> Optional[str]:
        """The minimal clarification to ask, or None if none is needed.

        One short question naming the most distinguishing fact, not a menu.
        "Rahul from the hackathon?" ends a turn; a numbered list of four
        Rahuls starts an argument.
        """
        if self.status is Status.AMBIGUOUS and self.candidates:
            first = self.candidates[0]
            if first.projects:
                marker = f" from {first.projects[0]}"
            elif first.organizations:
                marker = f" from {first.organizations[0]}"
            elif first.relationship:
                marker = f", your {first.relationship.replace('_', ' ')}"
            else:
                marker = ""
            return f"{first.canonical_name}{marker}?"
        if self.status is Status.UNKNOWN and self.query:
            return f"I don't have a contact called {self.query}. Who do you mean?"
        return None


class PersonRegistry:
    """Names in, a specific person or an honest refusal out.

    Optionally backed by a `KnowledgeGraph`: when one is supplied, registering
    a person records evidence-backed edges (`user KNOWS person`,
    `person MEMBER_OF org`, `person REACHABLE_AT channel`) so the relationship
    layer and the identity layer cannot drift apart. The registry works
    without a graph; the graph is what makes it durable.
    """

    def __init__(
        self,
        graph: Optional[KnowledgeGraph] = None,
        *,
        owner: str = "user",
        min_confidence: float = MIN_CONFIDENCE,
    ) -> None:
        self._people: Dict[str, Person] = {}
        self._alias_index: Dict[str, List[str]] = {}
        self.graph = graph
        self.owner = Node(EntityType.USER, owner)
        self.min_confidence = float(min_confidence)

    # ---- registration -------------------------------------------------------

    def register(self, person: Person, *, evidence: str = "") -> Person:
        """Add or replace one identity record.

        `evidence` matters only when a graph is attached, mirroring
        `KnowledgeGraph.relate`'s refusal to assert an unsupported edge.
        """
        self._people[person.id] = person

        for key in self._index_keys(person):
            bucket = self._alias_index.setdefault(key, [])
            if person.id not in bucket:
                bucket.append(person.id)

        if self.graph is not None:
            why = evidence or person.source
            self.graph.relate(self.owner, Relation.KNOWS, person.node, why)
            for org in person.organizations:
                self.graph.relate(
                    person.node,
                    Relation.MEMBER_OF,
                    Node(EntityType.PROJECT, org),
                    why,
                )
            for channel in person.channels:
                self.graph.relate(
                    person.node,
                    Relation.REACHABLE_AT,
                    Node(EntityType.APPLICATION, channel),
                    why,
                )
        return person

    @staticmethod
    def _index_keys(person: Person) -> Iterable[str]:
        """Every string that should look this person up.

        The first name is indexed on its own so that "Rahul" finds *every*
        Rahul - which is what makes ambiguity detectable instead of invisible.
        """
        keys = {normalize(person.canonical_name)}
        keys.update(normalize(a) for a in person.aliases)
        first = normalize(person.canonical_name).split(" ")[0]
        if first:
            keys.add(first)
        return {k for k in keys if k}

    def get(self, person_id: str) -> Optional[Person]:
        return self._people.get(person_id)

    def __len__(self) -> int:
        return len(self._people)

    # ---- resolution ---------------------------------------------------------

    def resolve(
        self, name: str, *, context: Sequence[str] = (), channel: str = ""
    ) -> Resolution:
        """Resolve `name` to one person, or say honestly that it cannot."""
        query = normalize(name)
        if not query:
            return Resolution(Status.UNKNOWN, query=str(name or ""))

        matches = [self._people[pid] for pid in self._alias_index.get(query, [])]
        if not matches:
            logger.debug("no contact matches %r", query)
            return Resolution(Status.UNKNOWN, query=str(name))

        if len(matches) == 1:
            return self._resolve_single(matches[0], query, name, context, channel)
        return self._resolve_many(matches, name, context, channel)

    def _resolve_single(
        self,
        person: Person,
        query: str,
        name: str,
        context: Sequence[str],
        channel: str,
    ) -> Resolution:
        """One candidate: the alias fast path, or a first name that is not enough."""
        exact_alias = query in {normalize(a) for a in person.aliases}
        if exact_alias:
            base, why = ALIAS_CONFIDENCE, "alias"
        elif query == normalize(person.canonical_name):
            base, why = UNIQUE_NAME_CONFIDENCE, "canonical_name"
        else:
            base, why = BARE_FIRST_NAME_CONFIDENCE, "first_name_only"

        bonus, ctx_why = self._rank(person, context, channel)
        confidence = min(1.0, base + bonus)
        evidence = (why,) + ctx_why

        if confidence < self.min_confidence:
            return Resolution(
                Status.AMBIGUOUS,
                candidates=(person,),
                confidence=confidence,
                evidence=evidence,
                query=str(name),
            )
        return Resolution(
            Status.RESOLVED,
            person=person,
            confidence=confidence,
            evidence=evidence,
            query=str(name),
        )

    def _resolve_many(
        self,
        matches: List[Person],
        name: str,
        context: Sequence[str],
        channel: str,
    ) -> Resolution:
        """Several people answer to this name.

        A winner is accepted only if context actually separated it from the
        runner-up. Equal scores mean the context did no work, and a tie
        broken arbitrarily is the wrong-Rahul bug with extra steps.
        """
        ranked: List[Tuple[float, Tuple[str, ...], Person]] = []
        for person in matches:
            bonus, ctx_why = self._rank(person, context, channel)
            ranked.append((BARE_FIRST_NAME_CONFIDENCE + bonus, ctx_why, person))
        ranked.sort(key=lambda row: (-row[0], row[2].canonical_name))

        best, best_why, best_person = ranked[0]
        runner_up = ranked[1][0]

        if best >= self.min_confidence and best > runner_up:
            return Resolution(
                Status.RESOLVED,
                person=best_person,
                confidence=min(1.0, best),
                evidence=("context_ranking",) + best_why,
                query=str(name),
            )

        return Resolution(
            Status.AMBIGUOUS,
            candidates=tuple(row[2] for row in ranked),
            confidence=min(1.0, best),
            evidence=("multiple_matches",),
            query=str(name),
        )

    def _rank(
        self, person: Person, context: Sequence[str], channel: str
    ) -> Tuple[float, Tuple[str, ...]]:
        """Score one candidate against the situation, and say why."""
        bonus = 0.0
        why: List[str] = []
        haystack = set(person.contexts)
        for hint in context:
            token = normalize(hint)
            if token and any(token in ctx or ctx in token for ctx in haystack):
                bonus += CONTEXT_BONUS
                why.append(f"context:{token}")
        if channel and normalize(channel) in {normalize(c) for c in person.channels}:
            bonus += CONTEXT_BONUS
            why.append(f"channel:{normalize(channel)}")
        return min(bonus, MAX_CONTEXT_BONUS), tuple(why)
