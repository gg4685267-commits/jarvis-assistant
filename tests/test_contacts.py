"""The contact book, and the two wirings that finally use it.

`PersonRegistry` and `ReflexEngine` both existed and both resolved/predicted
correctly in isolation - nothing in `src/` constructed either one. These
tests cover the seam: loading the book from disk, attaching it to the router
only when it holds someone, and letting the reflex arc watch every request
without ever letting it act on one.
"""

from __future__ import annotations

import json

import pytest

from jarvis.fastpath.intents import Intent
from jarvis.fastpath.router import FastPathRouter, Tier
from jarvis.graph.contacts import DEFAULT_PATH, load_contacts, person_from_dict
from jarvis.graph.knowledge import EntityType, KnowledgeGraph, Node, Relation
from jarvis.graph.people import Status


# ---- loading ---------------------------------------------------------------


def write_book(root, contacts) -> None:
    path = root / DEFAULT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"contacts": contacts}), encoding="utf-8")


def test_missing_book_is_an_empty_registry_not_an_error(tmp_path):
    registry = load_contacts(tmp_path)
    assert len(registry) == 0


def test_loads_contacts_and_resolves_an_alias(tmp_path):
    write_book(tmp_path, [
        {"id": "mata-sri", "name": "Mata Sri", "aliases": ["mummy", "mataji"],
         "relationship": "mother", "channels": ["whatsapp"]},
    ])

    registry = load_contacts(tmp_path)

    assert len(registry) == 1
    resolution = registry.resolve("mummy")
    assert resolution.status is Status.RESOLVED
    assert resolution.person.canonical_name == "Mata Sri"
    assert resolution.person.relationship == "mother"


def test_canonical_name_also_resolves(tmp_path):
    write_book(tmp_path, [{"name": "Mata Sri", "aliases": ["mummy"]}])
    assert load_contacts(tmp_path).resolve("mata sri").status is Status.RESOLVED


def test_malformed_json_does_not_raise(tmp_path):
    path = tmp_path / DEFAULT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ not json at all", encoding="utf-8")

    assert len(load_contacts(tmp_path)) == 0


def test_one_bad_record_does_not_discard_the_good_ones(tmp_path):
    write_book(tmp_path, [
        {"name": "Rahul Sharma", "aliases": ["rahul s"]},
        {"aliases": ["ghost"]},              # no name at all
        "not even an object",
        {"name": "Priya Nair", "aliases": ["priya n"]},
    ])

    registry = load_contacts(tmp_path)

    assert len(registry) == 2
    assert registry.resolve("rahul s").status is Status.RESOLVED
    assert registry.resolve("priya n").status is Status.RESOLVED
    assert registry.resolve("ghost").status is Status.UNKNOWN


def test_a_record_without_a_name_is_refused():
    with pytest.raises(ValueError):
        person_from_dict({"aliases": ["mummy"]})


def test_id_defaults_to_a_slug_of_the_name():
    assert person_from_dict({"name": "Mata Sri"}).id == "mata-sri"


def test_registering_records_graph_edges(tmp_path):
    graph = KnowledgeGraph(db_path=str(tmp_path / "graph.db"))
    write_book(tmp_path, [
        {"name": "Rahul Sharma", "organizations": ["Acme"], "channels": ["whatsapp"]},
    ])

    load_contacts(tmp_path, graph=graph)

    person = Node(EntityType.PERSON, "Rahul Sharma")
    assert graph.edges(source=Node(EntityType.USER, "user"), relation=Relation.KNOWS)
    assert graph.edges(source=person, relation=Relation.MEMBER_OF)
    assert graph.edges(source=person, relation=Relation.REACHABLE_AT)
    graph.close()


# ---- the wiring that was missing -------------------------------------------


def test_router_with_contacts_gates_a_message_instead_of_planning(tmp_path):
    write_book(tmp_path, [{"name": "Mata Sri", "aliases": ["mummy"]}])
    router = FastPathRouter(people=load_contacts(tmp_path))

    decision = router.route("message mummy I'll be there at 6:30")

    assert decision.tier is Tier.GATED
    assert decision.recipient == "Mata Sri"
    assert decision.model_call_needed is False


def test_an_unknown_name_asks_rather_than_guessing(tmp_path):
    """A name that is not in the book becomes a question, not a guess.

    The name has to be a plausible one: "nobody" and every other indefinite
    is in `_NOT_A_RECIPIENT`, so it is treated as no recipient at all rather
    than as a contact who cannot be found.
    """
    write_book(tmp_path, [{"name": "Mata Sri", "aliases": ["mummy"]}])
    router = FastPathRouter(people=load_contacts(tmp_path))

    decision = router.route("message sandeep hello")

    assert decision.tier is Tier.CLARIFY
    assert decision.question
    assert decision.model_call_needed is False


def test_a_message_never_reaches_direct_even_when_resolved(tmp_path):
    write_book(tmp_path, [{"name": "Mata Sri", "aliases": ["mummy"]}])
    router = FastPathRouter(people=load_contacts(tmp_path))

    assert router.route("message mummy hi").tier is not Tier.DIRECT


def test_shipped_contact_book_parses_and_resolves_its_aliases():
    """The real config/contacts.json must load, not just the fixtures."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if not (root / DEFAULT_PATH).exists():  # pragma: no cover - optional file
        pytest.skip("no contact book configured in this copy")

    registry = load_contacts(root)

    assert len(registry) >= 1
    for alias in ("mummy", "mata shri", "mataji"):
        assert registry.resolve(alias).status is Status.RESOLVED, alias


# ---- ActionEngine: both wirings, in the engine that actually runs ----------


def build_engine(tmp_path, **kwargs):
    """A real engine with a stub model.

    `llm=object()` matters: left to build its own router the engine probes
    every configured provider, and on a machine with no model that is tens
    of seconds of connection timeouts per test. Nothing here needs a model -
    the reflex arc records its sample before planning is ever reached.
    """
    from jarvis.tasks.action_engine import ActionEngine
    from jarvis.tools.registry import ToolRegistry

    kwargs.setdefault("llm", object())
    return ActionEngine(
        project_root=tmp_path,
        registry=ToolRegistry(),
        include_browser=False,
        enable_memory=False,
        **kwargs,
    )


def test_engine_without_a_contact_book_keeps_the_old_behaviour(tmp_path):
    """An empty book must not become a confident "I don't know them".

    With no contacts configured the router keeps `people=None` and a message
    request falls through to planning, exactly as before this wiring existed.
    """
    engine = build_engine(tmp_path)

    assert len(engine.people) == 0
    assert engine.fastpath.people is None
    assert engine.fastpath.route("message sandeep hello").tier is Tier.FULL_PLANNER


def test_engine_loads_the_contact_book_from_its_own_root(tmp_path):
    write_book(tmp_path, [{"name": "Mata Sri", "aliases": ["mummy"]}])

    engine = build_engine(tmp_path)

    assert len(engine.people) == 1
    assert engine.fastpath.people is engine.people
    assert engine.fastpath.route("message mummy hi").recipient == "Mata Sri"


def test_an_explicit_registry_wins_over_the_file(tmp_path):
    write_book(tmp_path, [{"name": "Mata Sri", "aliases": ["mummy"]}])
    other = load_contacts(tmp_path, path=tmp_path / "nothing.json")

    engine = build_engine(tmp_path, people=other)

    assert len(engine.people) == 0


def test_engine_has_a_reflex_arc_that_observes(tmp_path):
    engine = build_engine(tmp_path)

    state = engine._reflex_state("open chrome")

    assert state.utterance_prefix == "open chrome"
    assert engine.reflex.observe(state) is None  # untrained: silent, not guessing


def test_reflex_state_survives_perception_being_absent_or_broken(tmp_path):
    engine = build_engine(tmp_path)
    assert engine._reflex_state("open chrome").active_app == ""

    class Exploding:
        @property
        def world(self):
            raise RuntimeError("perception is down")

    engine.perception = Exploding()
    assert engine._reflex_state("open chrome").active_app == ""


def test_reflex_reads_already_cached_perception_only(tmp_path):
    """It must read a cached attribute, never trigger a fresh observation."""
    engine = build_engine(tmp_path)
    calls = []

    class Screen:
        @property
        def active_app(self):
            calls.append("read")
            return "Code.exe"

    class World:
        screen = Screen()

    class Perception:
        world = World()

    engine.perception = Perception()

    assert engine._reflex_state("open chrome").active_app == "Code.exe"
    assert calls == ["read"]


def test_the_wired_reflex_still_cannot_execute_anything(tmp_path):
    """The whole safety argument for Tier 1 is the absence of these."""
    engine = build_engine(tmp_path)

    for forbidden in ("execute", "run", "act", "dispatch"):
        assert not hasattr(engine.reflex, forbidden)
    assert not hasattr(engine.reflex, "registry")


@pytest.mark.asyncio
async def test_executing_a_request_feeds_the_reflex_training_set(tmp_path):
    """`confirm()` data is the thing the untrained net has never had."""
    engine = build_engine(tmp_path)

    await engine.execute("open chrome", context="", use_context_engine=False)

    samples = engine.reflex.samples
    assert len(samples) == 1
    state, intent = samples[0]
    assert intent is Intent.OPEN_APP
    assert state.utterance_prefix == "open chrome"


@pytest.mark.asyncio
async def test_an_unclassifiable_request_is_not_used_as_training_data(tmp_path):
    """UNKNOWN has no slot in `vector.LABELS`; recording it would corrupt the set."""
    engine = build_engine(tmp_path)

    await engine.execute(
        "ponder the nature of tuesday", context="", use_context_engine=False
    )

    assert [i for _, i in engine.reflex.samples if i is Intent.UNKNOWN] == []


def test_a_two_token_alias_now_resolves_with_the_body_intact():
    """The classifier takes one token; the contact book puts the name back.

    "whatsapp mata shri hello" reaches the router as person="mata",
    message="shri hello". `resplit_recipient` regrows the recipient against
    registered aliases only, so the recipient becomes "mata shri" and the
    body stays "hello" - rather than a draft to the right person whose text
    begins with her own name.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if not (root / DEFAULT_PATH).exists():  # pragma: no cover - optional file
        pytest.skip("no contact book configured in this copy")

    router = FastPathRouter(people=load_contacts(root))

    decision = router.route("whatsapp mata shri hello")

    assert decision.tier is Tier.GATED
    assert decision.recipient == "Mata Sri"
    assert decision.tool_args["text"] == "hello"
    # The single-token aliases keep working exactly as before.
    assert router.route("message mummy hi").tier is Tier.GATED
    assert router.route("text mataji I am coming").recipient == "Mata Sri"


# ---- multi-token recipients ------------------------------------------------


def two_person_router(tmp_path):
    write_book(tmp_path, [
        {"name": "Mata Sri", "aliases": ["mummy", "mata shri", "mata sri"]},
        {"name": "Rahul Sharma", "aliases": ["rahul sharma"]},
    ])
    return FastPathRouter(people=load_contacts(tmp_path))


def test_the_body_keeps_its_punctuation_through_the_resplit(tmp_path):
    """Normalisation would send "ill be there at 630" - a small daily insult."""
    decision = two_person_router(tmp_path).route(
        "whatsapp mata shri I'll be there at 6:30!"
    )

    assert decision.recipient == "Mata Sri"
    assert decision.tool_args["text"] == "I'll be there at 6:30!"


def test_a_surname_is_taken_when_it_is_a_registered_alias(tmp_path):
    decision = two_person_router(tmp_path).route("message rahul sharma the file")

    assert decision.recipient == "Rahul Sharma"
    assert decision.tool_args["text"] == "the file"


def test_the_longest_registered_alias_wins(tmp_path):
    """"mata" alone must not win when "mata shri" is the registered name."""
    write_book(tmp_path, [
        {"name": "Mata Sri", "aliases": ["mata", "mata shri"]},
    ])
    router = FastPathRouter(people=load_contacts(tmp_path))

    decision = router.route("message mata shri hello")

    assert decision.recipient == "Mata Sri"
    assert decision.tool_args["text"] == "hello", "the longer alias was not preferred"


def test_a_name_with_no_message_asks_instead_of_drafting_nothing(tmp_path):
    decision = two_person_router(tmp_path).route("message mata shri")

    assert decision.tier is Tier.CLARIFY
    assert "What should I send to" in decision.question
    assert decision.model_call_needed is False


def test_regrowing_can_correct_a_recipient_but_never_invent_one(tmp_path):
    """Only registered aliases are candidates, so an unknown name stays unknown."""
    decision = two_person_router(tmp_path).route("message sandeep kumar hello")

    assert decision.tier is Tier.CLARIFY
    assert decision.recipient is None


def test_ordinary_words_after_a_known_name_are_not_eaten(tmp_path):
    """"mummy is here" must not become a recipient called "mummy is here"."""
    decision = two_person_router(tmp_path).route("message mummy is the food ready")

    assert decision.recipient == "Mata Sri"
    assert decision.tool_args["text"] == "is the food ready"


def test_resplit_is_bounded(tmp_path):
    """The candidate loop is capped, so a long sentence cannot walk the body."""
    from jarvis.graph.contacts import MAX_RECIPIENT_TOKENS, resplit_recipient

    registry = load_contacts(tmp_path, path=tmp_path / "none.json")
    lookups = []

    class Counting:
        def resolve(self, name, **kwargs):
            lookups.append(name)
            return registry.resolve(name)

    resplit_recipient(Counting(), "mata", " ".join(["word"] * 40))

    assert len(lookups) == MAX_RECIPIENT_TOKENS


# ---- the voice shortcut must still feed the reflex arc ---------------------


def test_the_voice_tool_shortcut_carries_the_fastpath_intent():
    """Without this the fastest path produces no training sample at all."""
    from jarvis.voice.commands import RouteKind, VoiceCommandRouter

    route = VoiceCommandRouter().route("jarvis open chrome")

    assert route.kind is RouteKind.TOOL
    assert route.fastpath_intent is Intent.OPEN_APP
    assert route.model_call_needed is False


def test_observe_route_records_a_sample_without_executing(tmp_path):
    engine = build_engine(tmp_path)

    engine.observe_route("open chrome", Intent.OPEN_APP)

    assert [i for _, i in engine.reflex.samples] == [Intent.OPEN_APP]


def test_observe_route_ignores_an_absent_or_unknown_intent(tmp_path):
    engine = build_engine(tmp_path)

    engine.observe_route("ponder tuesday", None)
    engine.observe_route("ponder tuesday", Intent.UNKNOWN)

    assert list(engine.reflex.samples) == []


@pytest.mark.asyncio
async def test_the_voice_path_and_the_engine_path_agree(tmp_path):
    """Both routes into the system must produce the same training label."""
    from jarvis.voice.commands import VoiceCommandRouter

    engine = build_engine(tmp_path)
    voice = VoiceCommandRouter(fastpath=engine.fastpath)

    spoken = voice.route("jarvis open chrome")
    engine.observe_route(spoken.text, spoken.fastpath_intent)
    await engine.execute("open chrome", context="", use_context_engine=False)

    labels = [i for _, i in engine.reflex.samples]
    assert labels == [Intent.OPEN_APP, Intent.OPEN_APP]
