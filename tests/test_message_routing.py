"""Routing a request that names a person.

The behaviour under test is a division of labour: the regex decides *that*
someone was addressed, and the registry decides *who* - or refuses. Neither
half may send anything. `app_send` carries the `send_message` capability and
sits in `ALWAYS_CONFIRM_CATEGORIES`, so the best outcome available to the
fast path is a draft plus a resolved name to check against the open chat.
"""

from __future__ import annotations

import pytest

from jarvis.fastpath.intents import Intent, IntentClassifier, raw_message_body
from jarvis.fastpath.router import FastPathRouter, Tier
from jarvis.graph.people import Person, PersonRegistry


@pytest.fixture
def people() -> PersonRegistry:
    reg = PersonRegistry()
    reg.register(
        Person(
            id="mata_shri",
            canonical_name="Mata Shri",
            aliases=("mummy", "mataji", "mother", "maa"),
            relationship="mother",
            channels=("whatsapp",),
        )
    )
    reg.register(
        Person(
            id="rahul_sharma",
            canonical_name="Rahul Sharma",
            projects=("hackathon",),
            channels=("whatsapp",),
        )
    )
    reg.register(
        Person(
            id="rahul_verma",
            canonical_name="Rahul Verma",
            projects=("billing",),
            channels=("slack",),
        )
    )
    return reg


@pytest.fixture
def router(people: PersonRegistry) -> FastPathRouter:
    return FastPathRouter(people=people)


# ---- classification ---------------------------------------------------------


@pytest.mark.parametrize(
    "text,person,message",
    [
        ("message rahul that the build is green", "rahul", "the build is green"),
        ("tell aman the deploy finished", "aman", "the deploy finished"),
        ("text mummy im coming home", "mummy", "im coming home"),
        ("whatsapp rahul saying call me", "rahul", "call me"),
        ("ping neha to say the room is booked", "neha", "the room is booked"),
    ],
)
def test_addressing_a_person_is_classified(text, person, message):
    match = IntentClassifier().classify(text)
    assert match.intent is Intent.SEND_MESSAGE
    assert match.slots["person"] == person
    assert match.slots["message"] == message


def test_message_body_keeps_its_exact_characters():
    """Normalisation is for matching. Sending "ill" instead of "I'll" is not on."""
    match = IntentClassifier().classify("Jarvis, text mummy I'll be there at 6:30!")
    assert match.slots["message"] == "I'll be there at 6:30!"


def test_raw_message_body_returns_empty_for_a_non_message():
    assert raw_message_body("open chrome") == ""
    assert raw_message_body("") == ""


def test_long_message_bodies_are_allowed():
    """The six-word slot guard applies to names, not to prose."""
    body = "I will be a little late because the train is delayed again"
    match = IntentClassifier().classify(f"tell rahul that {body}")
    assert match.intent is Intent.SEND_MESSAGE
    assert match.slots["message"] == body


def test_existing_intents_are_unchanged():
    """Adding an intent must not reclassify anything that already worked."""
    classifier = IntentClassifier()
    assert classifier.classify("open chrome").intent is Intent.OPEN_APP
    assert classifier.classify("find my resume").intent is Intent.SEARCH_FILES
    assert classifier.classify("go to github.com").intent is Intent.OPEN_WEBSITE
    assert classifier.classify("whats on my screen").intent is Intent.READ_SCREEN


# ---- routing ----------------------------------------------------------------


def test_resolved_alias_routes_to_gated_with_no_model_call(router: FastPathRouter):
    decision = router.route("text mummy I'll reach in ten minutes")
    assert decision.tier is Tier.GATED
    assert decision.recipient == "Mata Shri"
    assert decision.model_call_needed is False
    assert decision.tool_name == "app_draft"
    assert decision.tool_args["text"] == "I'll reach in ten minutes"
    assert decision.tool_args["app"] == "whatsapp"


def test_gated_never_calls_the_send_tool(router: FastPathRouter):
    """The fast path may prepare a message. It may not publish one."""
    decision = router.route("text mummy on my way")
    assert decision.tool_name != "app_send"


def test_ambiguous_recipient_asks_instead_of_picking(router: FastPathRouter):
    decision = router.route("message rahul that the build is green")
    assert decision.tier is Tier.CLARIFY
    assert decision.recipient is None
    assert decision.question == "Rahul Sharma from hackathon?"
    # Asking costs nothing - the question was already written.
    assert decision.model_call_needed is False


def test_unknown_recipient_asks(router: FastPathRouter):
    decision = router.route("tell priya hello")
    assert decision.tier is Tier.CLARIFY
    assert "priya" in decision.question.lower()


@pytest.mark.parametrize("text", ["tell me a joke", "tell me the time", "text me the file"])
def test_a_pronoun_is_not_a_recipient(text):
    """"tell me a joke" is a request TO Jarvis, not a message THROUGH it."""
    assert IntentClassifier().classify(text).intent is Intent.UNKNOWN


def test_context_free_ambiguity_never_silently_resolves(router: FastPathRouter):
    """The wrong-Rahul bug, asserted directly."""
    for _ in range(20):
        decision = router.route("message rahul that hello")
        assert decision.recipient is None
        assert decision.tier is Tier.CLARIFY


def test_without_a_registry_it_plans_rather_than_guesses():
    decision = FastPathRouter().route("text mummy on my way")
    assert decision.tier is Tier.FULL_PLANNER
    assert decision.recipient is None
    assert decision.model_call_needed is True


def test_money_phrasing_still_outranks_messaging(router: FastPathRouter):
    """High-risk detection runs before recipient resolution, and must stay there."""
    decision = router.route("transfer money to rahul")
    assert decision.tier is Tier.HIGH_RISK
    assert decision.recipient is None


def test_ordinary_commands_still_reach_direct(router: FastPathRouter):
    """A router with a registry attached must not change unrelated routing."""
    assert router.route("open chrome").tier is Tier.DIRECT
    assert router.route("whats on my screen").tier is Tier.DIRECT


def test_decision_reason_explains_the_refusal(router: FastPathRouter):
    decision = router.route("message rahul that hi")
    assert "ambiguous" in decision.reason
    assert "rahul" in decision.reason


# ---- natural English and Hinglish phrasings (2026-10-03) --------------------------
#
# Real transcripts from the Hinglish speech benchmark that classified as UNKNOWN
# and went to the planner: "send a message to X saying Y" and the Hinglish
# "X ko message bhejo ki Y". The body must survive exactly as spoken.


@pytest.mark.parametrize(
    "text, person, message",
    [
        ("send a message to Rahul saying I will be late", "rahul", "I will be late"),
        ("Jarvis send a message to Rahul saying, I will be late.", "rahul", "I will be late."),
        ("send message to rahul that the build is green", "rahul", "the build is green"),
        ("send a whatsapp message to Rahul saying hi", "rahul", "hi"),
        ("Rahul ko message bhejo ki main late ho jaunga", "rahul", "main late ho jaunga"),
        ("rahul ko message bhej do ki main aa raha hoon", "rahul", "main aa raha hoon"),
        ("Rahul ko WhatsApp bhejo ki meeting 5 baje hai", "rahul", "meeting 5 baje hai"),
    ],
)
def test_natural_and_hinglish_send_forms(text, person, message):
    from jarvis.fastpath.intents import Intent, IntentClassifier

    match = IntentClassifier().classify(text)
    assert match.intent is Intent.SEND_MESSAGE
    assert match.slots["person"] == person
    assert match.slots["message"] == message


@pytest.mark.parametrize("text", ["send a message", "tell me a joke", "send it to me"])
def test_send_forms_without_a_real_recipient_do_not_match(text):
    from jarvis.fastpath.intents import Intent, IntentClassifier

    assert IntentClassifier().classify(text).intent is not Intent.SEND_MESSAGE


@pytest.mark.parametrize(
    "text, person, message",
    [
        ("maa ko bolo ki khana ready hai", "maa", "khana ready hai"),
        ("Mummy ko bata do ki main aa raha hoon", "mummy", "main aa raha hoon"),
        ("rahul ko bol do ki meeting cancel hai", "rahul", "meeting cancel hai"),
        ("Didi ko batao ki main late hoon", "didi", "main late hoon"),
    ],
)
def test_hinglish_tell_forms_are_messages(text, person, message):
    from jarvis.fastpath.intents import Intent, IntentClassifier

    match = IntentClassifier().classify(text)
    assert match.intent is Intent.SEND_MESSAGE
    assert match.slots["person"] == person
    assert match.slots["message"] == message


@pytest.mark.parametrize("text", ["mujhe bolo ki kya hua", "sabko bata do ki party hai"])
def test_hinglish_tell_to_a_pronoun_is_not_a_message(text):
    from jarvis.fastpath.intents import Intent, IntentClassifier

    assert IntentClassifier().classify(text).intent is not Intent.SEND_MESSAGE
