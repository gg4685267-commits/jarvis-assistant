"""§4, §5, §28A, §28D, §28F: who "उसको" is, and when JARVIS may act on it.

Two failures are possible and they pull in opposite directions: asking a
question whose answer is already known, and inventing an answer that is not.
Most of this file is about the boundary between them, because everything
either side of it is easy.
"""

from __future__ import annotations

import time

import pytest

from jarvis.graph.people import Person, PersonRegistry
from jarvis.interaction import references
from jarvis.interaction.events import (
    Direction,
    EventKind,
    InteractionEvent,
    Source,
)
from jarvis.interaction.graph import InteractionGraph
from jarvis.interaction.references import (
    ReferenceClass,
    ReferenceTarget,
    find,
    find_all,
    has_reference,
)
from jarvis.interaction.resolver import (
    ENRICH_THRESHOLD,
    EXECUTE_THRESHOLD,
    ContextualResolver,
    Decision,
)

# Devanagari kept as escapes so the file is readable in any editor and any
# console encoding - this project has already been bitten by cp1252.
HI_JUST_MESSAGED = "जिसको मैंने अभी message किया था, उसको call कर दो"
HI_WHATSAPP = "जिसको अभी WhatsApp पर message किया था, उसको phone कर दो"
HI_USKO = "उसको call कर"
HI_EK_BANDE = "एक बंदे को call लगा दो"
HI_BAAT_HUI = "जिससे अभी बात हुई थी उसको call कर"
HI_JISNE = "जिसने मुझे अभी message किया"
HI_US_WALE = "उस वाले को फोन लगा"


@pytest.fixture
def people():
    registry = PersonRegistry()
    registry.register(
        Person(
            id="rahul",
            canonical_name="Rahul Sharma",
            aliases=("rahul",),
            phone="+919812345678",
        )
    )
    registry.register(
        Person(
            id="aman",
            canonical_name="Aman Verma",
            aliases=("aman",),
            phone="+919800000000",
        )
    )
    return registry


@pytest.fixture
def graph():
    return InteractionGraph()


@pytest.fixture
def resolver(graph, people):
    return ContextualResolver(graph, people=people)


# ---- §5 / §28D: the reference lexicon --------------------------------------


@pytest.mark.parametrize(
    "phrase,target",
    [
        # English
        ("call the person I just messaged", ReferenceTarget.LAST_MESSAGED_CONTACT),
        ("call the guy I just texted", ReferenceTarget.LAST_MESSAGED_CONTACT),
        ("who messaged me", ReferenceTarget.LAST_INCOMING_SENDER),
        ("call the person who messaged me", ReferenceTarget.LAST_INCOMING_SENDER),
        ("call him", ReferenceTarget.CURRENT_CONTEXT_PERSON),
        ("call her", ReferenceTarget.CURRENT_CONTEXT_PERSON),
        ("call them", ReferenceTarget.CURRENT_CONTEXT_PERSON),
        ("call that person", ReferenceTarget.CURRENT_CONTEXT_PERSON),
        ("call this person", ReferenceTarget.CURRENT_CONTEXT_PERSON),
        ("call the last guy", ReferenceTarget.LAST_CONTACTED_PERSON),
        ("call the last person", ReferenceTarget.LAST_CONTACTED_PERSON),
        ("call someone", ReferenceTarget.ANY_RECENT_PERSON),
        ("call the person I just called", ReferenceTarget.LAST_CALL_PARTICIPANT),
        ("call the person who called me", ReferenceTarget.LAST_MISSED_CALLER),
        # Devanagari
        (HI_JUST_MESSAGED, ReferenceTarget.LAST_MESSAGED_CONTACT),
        (HI_WHATSAPP, ReferenceTarget.LAST_MESSAGED_CONTACT),
        (HI_USKO, ReferenceTarget.CURRENT_CONTEXT_PERSON),
        (HI_EK_BANDE, ReferenceTarget.ANY_RECENT_PERSON),
        (HI_BAAT_HUI, ReferenceTarget.LAST_CONVERSATION_PARTICIPANT),
        (HI_JISNE, ReferenceTarget.LAST_INCOMING_SENDER),
        (HI_US_WALE, ReferenceTarget.CURRENT_CONTEXT_PERSON),
        # Hinglish
        ("jisko abhi msg kiya tha usko call kar", ReferenceTarget.LAST_MESSAGED_CONTACT),
        ("jisko abhi whatsapp pe msg kiya tha", ReferenceTarget.LAST_MESSAGED_CONTACT),
        ("jisne abhi message kiya usko call karo", ReferenceTarget.LAST_INCOMING_SENDER),
        ("jis bande se abhi baat hui thi usko call kar",
         ReferenceTarget.LAST_CONVERSATION_PARTICIPANT),
        ("usko phone laga", ReferenceTarget.CURRENT_CONTEXT_PERSON),
        ("ek bande ko call laga do", ReferenceTarget.ANY_RECENT_PERSON),
        ("last person ko call kar", ReferenceTarget.LAST_CONTACTED_PERSON),
    ],
)
def test_every_phrasing_in_the_brief_resolves_to_the_right_slot(phrase, target):
    match = find(phrase)
    assert match is not None, f"{phrase!r} matched nothing"
    assert match.target is target, f"{phrase!r} -> {match.target}, wanted {target}"


@pytest.mark.parametrize(
    "phrase",
    [
        "tell me a joke",
        "open chrome",
        "play arijit singh",
        "message rahul the file",
        "open himachal tourism site",  # 'him' inside a word is not a pronoun
        "what is the weather",
        "",
    ],
)
def test_ordinary_requests_carry_no_reference(phrase):
    assert find(phrase) is None
    assert has_reference(phrase) is False


def test_messaged_and_messaged_me_pick_opposite_directions():
    """One word apart, opposite people. Flattening these would be the bug."""
    assert find("call the person I just messaged").target is (
        ReferenceTarget.LAST_MESSAGED_CONTACT
    )
    assert find("call the person who messaged me").target is (
        ReferenceTarget.LAST_INCOMING_SENDER
    )


def test_a_named_channel_is_carried_on_the_match():
    match = find("call the person I just messaged on whatsapp")
    assert match.channel == "whatsapp"


def test_find_all_reports_every_reference_in_an_ambiguous_sentence():
    found = find_all("call the person I messaged, not the one who messaged me")
    targets = {m.target for m in found}
    assert ReferenceTarget.LAST_MESSAGED_CONTACT in targets
    assert ReferenceTarget.LAST_INCOMING_SENDER in targets


def test_reference_classes_are_ordered_by_how_much_they_claim():
    assert (
        find("call the person I just messaged").strength
        > find("call him").strength
        > find("call someone").strength
    )


# ---- §4: the confidence ladder ---------------------------------------------


def test_the_demo_resolves_and_executes(resolver, graph):
    """§31 step 5-6, at the resolver level."""
    resolver.note_outgoing_message("Rahul Sharma")
    result = resolver.resolve(HI_JUST_MESSAGED)

    assert result.decision is Decision.EXECUTE
    assert result.name == "Rahul Sharma"
    assert result.confidence >= EXECUTE_THRESHOLD
    assert result.candidate.phone == "+919812345678"


def test_resolution_explains_itself(resolver):
    resolver.note_outgoing_message("Rahul Sharma")
    payload = resolver.resolve("call the person I just messaged").to_dict()

    assert payload["candidate"] == "Rahul Sharma"
    assert payload["target"] == "last_messaged_contact"
    assert payload["source"] == "whatsapp"
    assert set(payload["factors"]) >= {"observation", "recency", "reference_strength"}


def test_an_empty_graph_asks_rather_than_guessing(resolver):
    result = resolver.resolve("call him")
    assert result.decision is Decision.ASK
    assert result.candidate is None
    assert "who should I call" in result.question


def test_a_weak_observation_cannot_be_rescued_by_being_recent(graph, people):
    """A low-confidence observation stays low however fresh it is.

    Multiplying the factors is what guarantees this: any one of them can veto.
    A window-title scrape from one second ago must not reach the execute
    threshold just because nothing newer exists.
    """
    resolver = ContextualResolver(graph, people=people)
    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_SENT,
            source=Source.DESKTOP,
            entity="Rahul Sharma",
            direction=Direction.OUTGOING,
            confidence=0.4,
        )
    )
    result = resolver.resolve("call the person I just messaged")
    assert result.confidence < EXECUTE_THRESHOLD
    assert result.decision is not Decision.EXECUTE


def test_an_old_event_decays_below_the_execute_threshold(graph, people):
    resolver = ContextualResolver(graph, people=people)
    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_SENT,
            source=Source.WHATSAPP,
            entity="Rahul Sharma",
            direction=Direction.OUTGOING,
            timestamp=time.time() - 6 * 3600,
        )
    )
    result = resolver.resolve("call the person I just messaged")
    assert result.confidence < EXECUTE_THRESHOLD


def test_eighteen_seconds_is_still_fully_fresh(graph, people):
    """§4's worked example uses an 18-second-old event at 0.97.

    The fresh window exists so that the brief's own scenario is not penalised
    for taking a moment to speak.
    """
    resolver = ContextualResolver(graph, people=people)
    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_SENT,
            source=Source.WHATSAPP,
            entity="Rahul Sharma",
            direction=Direction.OUTGOING,
            timestamp=time.time() - 18,
        )
    )
    result = resolver.resolve("call the person I just messaged")
    assert result.decision is Decision.EXECUTE
    assert result.confidence >= 0.97


def test_a_named_channel_that_does_not_match_counts_against(graph, people):
    resolver = ContextualResolver(graph, people=people)
    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_SENT,
            source=Source.EMAIL,
            entity="Rahul Sharma",
            direction=Direction.OUTGOING,
        )
    )
    on_whatsapp = resolver.resolve("call the person I messaged on whatsapp")
    unqualified = resolver.resolve("call the person I just messaged")
    assert on_whatsapp.confidence < unqualified.confidence


def test_direction_filters_out_a_contradicting_event(graph, people):
    """"Who messaged me" must not answer with someone you messaged."""
    resolver = ContextualResolver(graph, people=people)
    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_SENT,
            source=Source.WHATSAPP,
            entity="Rahul Sharma",
            direction=Direction.OUTGOING,
        )
    )
    result = resolver.resolve("who messaged me")
    assert result.decision is Decision.ASK


# ---- §28A / §28F: execute, or ask the shortest question --------------------


@pytest.mark.parametrize(
    "command",
    [HI_EK_BANDE, "ek bande ko call laga do", "call someone", "call a guy"],
)
def test_one_strong_candidate_executes_without_asking(resolver, command):
    """§28A's headline requirement, in every language it is written in.

    "Would you like me to call Rahul?" is explicitly the wrong answer here.
    """
    resolver.note_outgoing_message("Rahul Sharma")
    result = resolver.resolve(command)

    assert result.decision is Decision.EXECUTE, result.reason
    assert result.name == "Rahul Sharma"
    assert result.question is None


def test_two_comparable_candidates_ask_the_shortest_possible_question(resolver):
    resolver.note_outgoing_message("Rahul Sharma")
    resolver.note_outgoing_message("Aman Verma")

    result = resolver.resolve("call someone")

    assert result.decision is Decision.DISAMBIGUATE
    assert result.question.endswith("?")
    assert " or " in result.question
    # The shortest thing that distinguishes them: two names, nothing else.
    assert len(result.question) < 40
    assert "would you like" not in result.question.lower()


def test_a_clear_leader_wins_outright_rather_than_asking(resolver, graph):
    """Two people are not ambiguous when one is far more recent."""
    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_SENT,
            source=Source.WHATSAPP,
            entity="Rahul Sharma",
            direction=Direction.OUTGOING,
            timestamp=time.time() - 900,
        )
    )
    resolver.note_outgoing_message("Aman Verma")

    result = resolver.resolve("call that guy")
    assert result.decision is Decision.EXECUTE
    assert result.name == "Aman Verma"


def test_the_same_person_found_twice_is_not_two_candidates(resolver):
    """Without de-duplication this produces "Rahul Sharma or Rahul Sharma?"."""
    resolver.note_outgoing_message("Rahul Sharma")
    result = resolver.resolve("call someone")
    assert result.decision is Decision.EXECUTE
    assert not result.alternatives


def test_nothing_is_dialled_when_confidence_is_merely_usable(graph, people):
    """0.70-0.89 confirms; it does not act, and it does not refuse."""
    resolver = ContextualResolver(graph, people=people)
    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_SENT,
            source=Source.WHATSAPP,
            entity="Rahul Sharma",
            direction=Direction.OUTGOING,
            confidence=0.85,
            timestamp=time.time() - 400,
        )
    )
    result = resolver.resolve("call the person I just messaged")
    assert ENRICH_THRESHOLD <= result.confidence < EXECUTE_THRESHOLD
    assert result.decision is Decision.CONFIRM
    assert result.question == "Rahul Sharma?"


# ---- §16: multi-turn -------------------------------------------------------


def test_focus_carries_a_pronoun_across_turns(resolver, graph):
    """§33: "Who messaged me?" -> "Rahul." -> "Call him." """
    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_RECEIVED,
            source=Source.WHATSAPP,
            entity="Rahul Sharma",
            direction=Direction.INCOMING,
            confidence=0.95,
        )
    )
    who = resolver.resolve("who messaged me")
    assert who.name == "Rahul Sharma"

    resolver.set_focus(who.name)
    him = resolver.resolve("call him")
    assert him.decision is Decision.EXECUTE
    assert him.name == "Rahul Sharma"
    assert him.candidate.factors.get("focus")


def test_focus_expires_and_does_not_hijack_a_later_pronoun(graph, people):
    clock = [1000.0]
    resolver = ContextualResolver(graph, people=people, clock=lambda: clock[0])
    resolver.set_focus("Rahul Sharma")
    assert resolver.focus == "Rahul Sharma"

    clock[0] += 7 * 3600
    assert resolver.focus is None


def test_clear_focus_forgets_the_subject(resolver):
    resolver.set_focus("Rahul Sharma")
    resolver.clear_focus()
    assert resolver.focus is None


# ---- contact book integration ----------------------------------------------


def test_an_observed_label_is_canonicalised_by_the_contact_book(graph, people):
    resolver = ContextualResolver(graph, people=people)
    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_SENT,
            source=Source.WHATSAPP,
            entity="rahul",
            direction=Direction.OUTGOING,
        )
    )
    result = resolver.resolve("call the person I just messaged")
    assert result.name == "Rahul Sharma"
    assert result.candidate.phone == "+919812345678"


def test_a_person_with_no_number_still_resolves_but_carries_none(graph):
    registry = PersonRegistry()
    registry.register(Person(id="m", canonical_name="Mata Sri", aliases=("mummy",)))
    resolver = ContextualResolver(graph, people=registry)
    resolver.note_outgoing_message("Mata Sri")

    result = resolver.resolve("call the person I just messaged")
    assert result.name == "Mata Sri"
    assert result.candidate.phone is None


def test_resolution_works_with_no_contact_book_at_all(graph):
    """Degraded, not broken: the observed label is used as-is."""
    resolver = ContextualResolver(graph, people=None)
    resolver.note_outgoing_message("Rahul Sharma")
    result = resolver.resolve("call the person I just messaged")
    assert result.decision is Decision.EXECUTE
    assert result.name == "Rahul Sharma"


def test_a_raising_registry_does_not_break_resolution(graph):
    class Broken:
        def resolve(self, name):
            raise RuntimeError("registry is on fire")

    resolver = ContextualResolver(graph, people=Broken())
    resolver.note_outgoing_message("Rahul Sharma")
    result = resolver.resolve("call the person I just messaged")
    assert result.name == "Rahul Sharma"


def test_the_question_names_the_action_it_was_asked_about(resolver):
    assert "call" in resolver.resolve("call him", action="call").question
    assert "message" in resolver.resolve("message him", action="message").question
