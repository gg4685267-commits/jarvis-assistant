"""Contact resolution: the guesses it must refuse to make.

Most of these tests assert a *refusal*. That is the point of the module -
the 2026-09-11 incident was a message reaching the wrong chat, so the
behaviour worth pinning down is the one where JARVIS declines to pick.
"""

from __future__ import annotations

import pytest

from jarvis.graph.knowledge import EntityType, KnowledgeGraph, Node, Relation
from jarvis.graph.people import (
    ALIAS_CONFIDENCE,
    MIN_CONFIDENCE,
    Person,
    PersonRegistry,
    Status,
    normalize,
)


# ---- fixtures ---------------------------------------------------------------


def mata() -> Person:
    return Person(
        id="mata_shri",
        canonical_name="Mata Shri",
        aliases=("mataji", "mummy", "mother", "maa"),
        relationship="mother",
        channels=("whatsapp",),
    )


def rahul_college() -> Person:
    return Person(
        id="rahul_sharma",
        canonical_name="Rahul Sharma",
        aliases=(),
        relationship="college_friend",
        organizations=("college",),
        projects=("hackathon",),
        channels=("whatsapp", "telegram"),
    )


def rahul_work() -> Person:
    return Person(
        id="rahul_verma",
        canonical_name="Rahul Verma",
        aliases=(),
        relationship="colleague",
        organizations=("acme",),
        projects=("billing",),
        channels=("slack",),
    )


@pytest.fixture
def registry() -> PersonRegistry:
    reg = PersonRegistry()
    reg.register(mata())
    reg.register(rahul_college())
    reg.register(rahul_work())
    return reg


# ---- normalisation ----------------------------------------------------------


def test_normalize_strips_punctuation_and_case():
    assert normalize("  Mata-Shri!! ") == "mata shri"
    assert normalize(None) == ""


# ---- the alias fast path ----------------------------------------------------


@pytest.mark.parametrize("spoken", ["mummy", "Mataji", "MOTHER", " maa "])
def test_alias_resolves_without_a_question(registry: PersonRegistry, spoken: str):
    """The whole point of the alias table: no clarification, instantly."""
    out = registry.resolve(spoken)
    assert out.status is Status.RESOLVED
    assert out.person is not None
    assert out.person.canonical_name == "Mata Shri"
    assert out.confidence == pytest.approx(ALIAS_CONFIDENCE)
    assert out.question() is None
    assert "alias" in out.evidence


def test_alias_confidence_is_not_certainty(registry: PersonRegistry):
    """The alias table was typed by a human and can be wrong."""
    assert registry.resolve("mummy").confidence < 1.0


def test_resolved_person_still_carries_canonical_name(registry: PersonRegistry):
    """Resolution removes the question, not the check downstream."""
    out = registry.resolve("mummy")
    assert out.person.canonical_name == "Mata Shri"


# ---- the refusals -----------------------------------------------------------


def test_unknown_name_is_not_guessed(registry: PersonRegistry):
    out = registry.resolve("Priya")
    assert out.status is Status.UNKNOWN
    assert out.person is None
    assert out.resolved is False
    assert "Priya" in out.question()


def test_ambiguous_first_name_refuses_to_pick(registry: PersonRegistry):
    """Two Rahuls and no context: must not silently choose one."""
    out = registry.resolve("Rahul")
    assert out.status is Status.AMBIGUOUS
    assert out.person is None
    assert len(out.candidates) == 2
    assert "multiple_matches" in out.evidence


def test_ambiguous_asks_one_short_question(registry: PersonRegistry):
    out = registry.resolve("Rahul")
    question = out.question()
    assert question is not None
    # One question naming a distinguishing fact - not a menu.
    assert question.count("?") == 1
    assert "Rahul" in question


def test_bare_first_name_alone_is_below_the_floor(registry: PersonRegistry):
    """Even a unique first name is not an identification on its own."""
    reg = PersonRegistry()
    reg.register(rahul_college())
    out = reg.resolve("Rahul")
    assert out.status is Status.AMBIGUOUS
    assert out.confidence < MIN_CONFIDENCE


def test_empty_name_is_unknown(registry: PersonRegistry):
    assert registry.resolve("").status is Status.UNKNOWN
    assert registry.resolve("   ").status is Status.UNKNOWN


# ---- context ranking --------------------------------------------------------


def test_context_separates_two_people_with_the_same_name(registry: PersonRegistry):
    out = registry.resolve("Rahul", context=["hackathon"])
    assert out.status is Status.RESOLVED
    assert out.person.canonical_name == "Rahul Sharma"
    assert "context_ranking" in out.evidence


def test_context_picks_the_other_one_when_it_points_there(registry: PersonRegistry):
    out = registry.resolve("Rahul", context=["billing"])
    assert out.status is Status.RESOLVED
    assert out.person.canonical_name == "Rahul Verma"


def test_channel_is_a_ranking_signal(registry: PersonRegistry):
    out = registry.resolve("Rahul", channel="slack")
    assert out.status is Status.RESOLVED
    assert out.person.canonical_name == "Rahul Verma"
    assert any(e.startswith("channel:") for e in out.evidence)


def test_context_matching_both_candidates_stays_ambiguous(registry: PersonRegistry):
    """Context that does not separate them has done no work."""
    reg = PersonRegistry()
    reg.register(
        Person(id="a", canonical_name="Rahul Sharma", projects=("hackathon",))
    )
    reg.register(
        Person(id="b", canonical_name="Rahul Verma", projects=("hackathon",))
    )
    out = reg.resolve("Rahul", context=["hackathon"])
    assert out.status is Status.AMBIGUOUS


def test_context_bonus_is_capped(registry: PersonRegistry):
    """A pile of weak signals must not manufacture certainty."""
    out = registry.resolve(
        "Rahul", context=["hackathon", "college", "college_friend"], channel="whatsapp"
    )
    assert out.confidence <= 1.0
    # Bare first name (0.45) + capped bonus (0.36) = 0.81, never 1.0.
    assert out.confidence < 0.9


def test_full_canonical_name_resolves_without_context(registry: PersonRegistry):
    out = registry.resolve("Rahul Sharma")
    assert out.status is Status.RESOLVED
    assert "canonical_name" in out.evidence


# ---- evidence ---------------------------------------------------------------


def test_every_resolution_carries_its_evidence(registry: PersonRegistry):
    for query, kwargs in [
        ("mummy", {}),
        ("Rahul", {"context": ["hackathon"]}),
        ("Rahul", {}),
    ]:
        out = registry.resolve(query, **kwargs)
        assert out.evidence, f"{query} produced no evidence"


def test_describe_names_the_relationship_not_a_vague_label():
    person = Person(
        id="aman",
        canonical_name="Aman",
        relationship="hackathon_teammate",
        projects=("the cybersecurity project",),
    )
    said = person.describe()
    assert said == (
        "Aman is your hackathon teammate. "
        "You last worked together on the cybersecurity project."
    )
    assert "technical" not in said


# ---- graph integration ------------------------------------------------------


def test_registering_writes_evidence_backed_edges(tmp_path):
    graph = KnowledgeGraph(db_path=str(tmp_path / "graph.db"))
    try:
        reg = PersonRegistry(graph)
        reg.register(rahul_college(), evidence="saved_contact")

        person = Node(EntityType.PERSON, "Rahul Sharma")
        knows = graph.edges(source=Node(EntityType.USER, "user"), relation=Relation.KNOWS)
        assert any(e.target == person for e in knows)

        member = graph.edges(source=person, relation=Relation.MEMBER_OF)
        assert any(e.target.name == "college" for e in member)

        reachable = graph.edges(source=person, relation=Relation.REACHABLE_AT)
        assert {e.target.name for e in reachable} == {"whatsapp", "telegram"}
        assert all("saved_contact" in e.evidence for e in reachable)
    finally:
        graph.close()


def test_registry_works_without_a_graph(registry: PersonRegistry):
    """The graph makes it durable; it is not required to resolve."""
    assert registry.graph is None
    assert registry.resolve("mummy").resolved is True


def test_len_and_get(registry: PersonRegistry):
    assert len(registry) == 3
    assert registry.get("mata_shri").canonical_name == "Mata Shri"
    assert registry.get("nobody") is None
