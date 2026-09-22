"""§31, §32, §33: the three scenarios the brief says must work, end to end.

These are not unit tests. Each one walks the whole chain - phone event in,
graph updated, utterance classified, entity resolved, command dispatched,
device state verified, sentence produced - because every piece of it passing
separately is exactly the state the project was already in before this cycle.

They run against `tests/fake_phone.py`. What that does and does not prove is
stated in each test rather than implied: a fake device proves the software
decision path, and proves nothing about a real SIM, a real carrier, or a real
Android build's audio server.
"""

from __future__ import annotations

import pytest

from fake_phone import (
    SPEAKER_UI,
    FakeDevice,
    fake_adb,
    incoming_call,
    whatsapp_message,
)
from jarvis.fastpath.intents import Intent, IntentClassifier
from jarvis.fastpath.router import FastPathRouter, Tier
from jarvis.graph.people import Person, PersonRegistry
from jarvis.interaction.graph import InteractionGraph
from jarvis.interaction.resolver import ContextualResolver
from jarvis.notifications.classifier import Mode, Priority
from jarvis.notifications.pipeline import NotificationPipeline
from jarvis.phone.bridge import PhoneBridge
from jarvis.phone.calls import CallFastLane, CallOutcome, CallProfile

HI_DEMO = "JARVIS, जिसको अभी message किया था उसको call कर"


class Rig:
    """The whole phone leg, wired the way `ActionEngine` wires it."""

    def __init__(self, device: FakeDevice):
        self.device = device
        self.graph = InteractionGraph()
        self.people = PersonRegistry()
        self.people.register(
            Person(
                id="rahul",
                canonical_name="Rahul Sharma",
                aliases=("rahul",),
                phone="+919812345678",
            )
        )
        self.resolver = ContextualResolver(self.graph, people=self.people)
        self.spoken = []
        self.pipeline = NotificationPipeline(
            people=self.people, mode=Mode.SMART, on_announce=self.spoken.append
        )
        self.bridge = PhoneBridge(
            fake_adb(device), graph=self.graph, notifications=self.pipeline
        )
        self.lane = CallFastLane(
            self.bridge,
            resolver=self.resolver,
            people=self.people,
            graph=self.graph,
            profile=CallProfile(
                speaker=True, mute=True, dial_timeout=0.05, answer_timeout=0.05
            ),
            sleep=lambda s: None,
        )
        self.router = FastPathRouter(people=self.people, resolver=self.resolver)
        self.classifier = IntentClassifier()
        self.bridge.connect()


@pytest.fixture
def rig():
    return Rig(FakeDevice(dial_result_state=2, incall_ui=SPEAKER_UI))


# ---- §31: call the person I just messaged ----------------------------------


def test_demo_one_call_the_person_i_just_messaged(rig):
    """The defining interaction, every step of it, in Hindi.

    Steps 1-11 of §31. The only thing simulated is the device; every decision
    between the utterance and the dial is the real code path.
    """
    # 1-2. The user messages Rahul by hand. The phone reports his reply, which
    #      is how the bridge learns the conversation exists at all.
    rig.device.notifications.append(whatsapp_message("Rahul Sharma", "sure"))
    rig.bridge.poll_once()
    assert rig.graph.last_message_received.entity == "Rahul Sharma"

    # 3. The outgoing side. On a real phone this is an accessibility event;
    #    here it is recorded the same way JARVIS records its own sends.
    rig.resolver.note_outgoing_message("Rahul Sharma")
    assert rig.graph.last_message_sent.entity == "Rahul Sharma"

    # 4-5. The utterance is classified with no model call.
    match = rig.classifier.classify(HI_DEMO)
    assert match.intent is Intent.CALL_CONTACT
    assert match.slots["contextual"] == "1"

    # 6. The router resolves the entity and routes DIRECT - still no model.
    decision = rig.router.route(HI_DEMO)
    assert decision.tier is Tier.DIRECT
    assert decision.model_call_needed is False
    assert decision.tool_name == "phone_call"
    assert decision.recipient == "Rahul Sharma"
    assert decision.tool_args["number"] == "+919812345678"

    # 7-10. The lane dials, verifies, configures and verifies again.
    attempt = rig.lane.call(HI_DEMO)
    assert attempt.outcome is CallOutcome.COMPLETED
    assert any("tel:+919812345678" in c for c in rig.device.commands)

    # 11. And says exactly what happened, claiming nothing unverified.
    assert rig.lane.say(attempt) == (
        "Boss, Rahul Sharma is on the call. Speaker is on and microphone is muted."
    )


def test_demo_one_requires_no_model_anywhere_in_the_path(rig):
    """§28B: this command must not touch a large model.

    Load-bearing on this machine, where there is no model to touch - if any
    stage needed one, the demo would not run at all.
    """
    rig.resolver.note_outgoing_message("Rahul Sharma")
    decision = rig.router.route(HI_DEMO)
    assert decision.model_call_needed is False

    stats = rig.router.stats()
    assert stats["llm_calls_avoided"] >= 1


def test_demo_one_fails_honestly_when_the_phone_is_gone():
    """§31 step 11's failure branch."""
    rig = Rig(FakeDevice(attached=False))
    rig.resolver.note_outgoing_message("Rahul Sharma")
    attempt = rig.lane.call(HI_DEMO)

    assert attempt.ok is False
    spoken = rig.lane.say(attempt)
    assert "phone bridge is offline" in spoken
    assert "Rahul Sharma is on the call" not in spoken


def test_demo_one_does_not_ask_who(rig):
    """§28A: "Who should I call?" is the wrong answer when context knows."""
    rig.resolver.note_outgoing_message("Rahul Sharma")
    for phrasing in [
        HI_DEMO,
        "call the person I just messaged",
        "एक बंदे को call लगा दो",
        "ek bande ko call laga do",
        "usko phone laga",
        "call him",
    ]:
        decision = rig.router.route(phrasing)
        assert decision.tier is Tier.DIRECT, f"{phrasing!r} asked instead of acting"
        assert decision.question is None


# ---- §32: the smart notification -------------------------------------------


def test_demo_two_an_arriving_message_is_announced_once(rig):
    """§32. Announced, classified, and not repeated on the next sweep."""
    rig.device.notifications.append(whatsapp_message("Rahul Sharma", "are you free"))

    rig.bridge.poll_once()
    assert len(rig.spoken) == 1
    assert rig.spoken[0].text == "Boss, Rahul Sharma sent you a WhatsApp message."
    assert rig.spoken[0].priority is Priority.NORMAL

    for _ in range(5):
        rig.bridge.poll_once()
    assert len(rig.spoken) == 1


def test_demo_two_an_incoming_call_interrupts_and_a_low_priority_one_does_not(rig):
    """"Do not interrupt continuously for low-priority events."""
    rig.device.notifications = [
        incoming_call("Rahul Sharma"),
        whatsapp_message("Play Store", "Update available - install now"),
    ]
    rig.bridge.poll_once()

    announced = [a.text for a in rig.spoken]
    assert "Boss, Rahul Sharma is calling." in announced
    assert not any("Update available" in t for t in announced)


def test_demo_two_an_important_message_offers_to_read_it(rig):
    """§32's "Do you want me to read it?"."""
    rig.device.notifications = [whatsapp_message("Rahul Sharma", "one", key="k1")]
    rig.bridge.poll_once()
    rig.device.notifications = [whatsapp_message("Rahul Sharma", "two", key="k2")]
    rig.bridge.poll_once()

    latest = rig.spoken[-1]
    assert latest.priority is Priority.IMPORTANT
    assert latest.offer_to_read is True


def test_demo_two_feeds_the_graph_so_the_call_demo_can_use_it(rig):
    """The two demos are one system: §32's event is §33's answer."""
    rig.device.notifications.append(whatsapp_message("Rahul Sharma", "hey"))
    rig.bridge.poll_once()

    assert rig.graph.last_message_received.entity == "Rahul Sharma"
    resolution = rig.resolver.resolve("who messaged me")
    assert resolution.name == "Rahul Sharma"


# ---- §33: the context chain ------------------------------------------------


def test_demo_three_semantic_continuity_across_three_turns(rig):
    """"Who messaged me?" -> "Call him." -> "What did he send?"

    The requirement is that nothing is repeated: the name is stated once by
    JARVIS and never again by the user.
    """
    rig.device.notifications.append(whatsapp_message("Rahul Sharma", "are you free"))
    rig.bridge.poll_once()

    # Turn 1
    who = rig.resolver.resolve("who messaged me")
    assert who.name == "Rahul Sharma"
    rig.resolver.set_focus(who.name)

    # Turn 2 - "him" with no name given
    decision = rig.router.route("call him")
    assert decision.tier is Tier.DIRECT
    assert decision.recipient == "Rahul Sharma"

    attempt = rig.lane.call("call him")
    assert attempt.outcome is CallOutcome.COMPLETED

    # Turn 3 - "he" still means Rahul, and the message is summarised under the
    # configured privacy policy rather than quoted.
    assert rig.resolver.focus == "Rahul Sharma"
    received = rig.graph.last_message_received
    assert received.entity == "Rahul Sharma"
    assert received.redacted is True
    assert "are you free" not in (received.content_summary or "")


def test_demo_three_the_chain_survives_a_restart(tmp_path):
    """Semantic continuity that a process restart erases is not continuity."""
    db = str(tmp_path / "interactions.db")

    first = InteractionGraph(db_path=db)
    ContextualResolver(first).note_outgoing_message("Rahul Sharma")

    second = InteractionGraph(db_path=db)
    people = PersonRegistry()
    people.register(
        Person(id="r", canonical_name="Rahul Sharma", aliases=("rahul",), phone="+911")
    )
    resolver = ContextualResolver(second, people=people)

    assert resolver.resolve("call the person I just messaged").name == "Rahul Sharma"


# ---- cross-application context (§17) ---------------------------------------


def test_the_person_i_emailed_this_morning_uses_the_same_machinery():
    """§17: the resolver never learns which app an observation came from."""
    from jarvis.interaction.events import (
        Direction,
        EventKind,
        InteractionEvent,
        Source,
    )

    graph = InteractionGraph()
    people = PersonRegistry()
    people.register(
        Person(id="d", canonical_name="Dr Anita Rao", aliases=("anita",), phone="+9111")
    )
    resolver = ContextualResolver(graph, people=people)

    graph.record(
        InteractionEvent(
            kind=EventKind.MESSAGE_SENT,
            source=Source.EMAIL,
            entity="Dr Anita Rao",
            direction=Direction.OUTGOING,
            application="email",
        )
    )

    result = resolver.resolve("call the person I emailed this morning")
    assert result.name == "Dr Anita Rao"
    assert result.candidate.event.source is Source.EMAIL
