"""§28B, §28C, §28G: the call fast lane and every way it can end.

The success path is one test. The other twenty are about the ways a call can
fail to be what it looks like - dialled but not started, started but not
answered, answered but the speaker did not take, and the one that matters most:
a device that will not say whether any of it happened. §11 forbids rounding
that last case to success, so it has its own outcome and its own sentence.
"""

from __future__ import annotations

import pytest

from fake_phone import SPEAKER_UI, FakeDevice, fake_adb
from jarvis.graph.people import Person, PersonRegistry
from jarvis.interaction.events import EventKind
from jarvis.interaction.graph import InteractionGraph
from jarvis.interaction.resolver import ContextualResolver
from jarvis.phone.bridge import FailureReason, PhoneBridge
from jarvis.phone.calls import CallFastLane, CallOutcome, CallProfile, CallStage

CALL = "call the person I just messaged"
HI_EK_BANDE = "एक बंदे को call लगा दो"

#: Short timeouts so a failing path costs milliseconds, not a minute. The
#: lane is built with `sleep` disabled too, so a wait is a tight spin over a
#: fake device rather than real elapsed time.
FAST = dict(dial_timeout=0.05, answer_timeout=0.05)


def build(device: FakeDevice, *, messaged="Rahul Sharma", **profile):
    adb = fake_adb(device)
    graph = InteractionGraph()
    people = PersonRegistry()
    people.register(
        Person(
            id="rahul",
            canonical_name="Rahul Sharma",
            aliases=("rahul",),
            phone="+919812345678",
        )
    )
    people.register(
        Person(id="aman", canonical_name="Aman Verma", aliases=("aman",), phone="+919800000000")
    )
    resolver = ContextualResolver(graph, people=people)
    if messaged:
        resolver.note_outgoing_message(messaged)
    bridge = PhoneBridge(adb, graph=graph)

    settings = dict(speaker=True, mute=True, **FAST)
    settings.update(profile)
    lane = CallFastLane(
        bridge,
        resolver=resolver,
        people=people,
        graph=graph,
        profile=CallProfile(**settings),
        sleep=lambda s: None,
    )
    return lane, graph, bridge


# ---- the success path (§28H) -----------------------------------------------


def test_the_whole_state_machine_runs_in_order():
    lane, _, _ = build(FakeDevice(dial_result_state=2))
    attempt = lane.call(CALL)

    assert attempt.outcome is CallOutcome.COMPLETED
    assert [s.stage for s in attempt.stages] == [
        CallStage.VOICE_RECEIVED,
        CallStage.FAST_INTENT_MATCH,
        CallStage.CONTEXT_ENTITY_RESOLVED,
        CallStage.CALL_COMMAND_DISPATCHED,
        CallStage.OUTGOING_CALL_STARTED,
        CallStage.ACTIVE_CALL_DETECTED,
        CallStage.SPEAKERPHONE_ENABLED,
        CallStage.MICROPHONE_MUTED,
        CallStage.FINAL_STATE_VERIFIED,
        CallStage.COMPLETED,
    ]


def test_the_success_sentence_names_only_what_was_verified():
    lane, _, _ = build(FakeDevice(dial_result_state=2))
    attempt = lane.call(CALL)
    spoken = lane.say(attempt)

    assert spoken == (
        "Boss, Rahul Sharma is on the call. Speaker is on and microphone is muted."
    )
    assert attempt.speaker_verified is True
    assert attempt.mute_verified is True


def test_the_hindi_command_reaches_the_same_place():
    lane, _, _ = build(FakeDevice(dial_result_state=2))
    attempt = lane.call(HI_EK_BANDE)
    assert attempt.outcome is CallOutcome.COMPLETED
    assert attempt.name == "Rahul Sharma"


def test_the_dialled_number_is_the_resolved_contact_s():
    device = FakeDevice(dial_result_state=2)
    lane, _, _ = build(device)
    lane.call(CALL)
    assert any("tel:+919812345678" in c for c in device.commands)


def test_the_timeline_is_ordered_and_timed():
    lane, _, _ = build(FakeDevice(dial_result_state=2))
    attempt = lane.call(CALL)
    lines = attempt.timeline()

    assert len(lines) == 10
    elapsed = [s.since_start_ms for s in attempt.stages]
    assert elapsed == sorted(elapsed)


def test_every_stage_is_instrumented():
    """§28E asks for latency as a first-class metric, not an aspiration."""
    lane, _, _ = build(FakeDevice(dial_result_state=2))
    attempt = lane.call(CALL)

    assert set(attempt.spans) >= {
        "context_lookup",
        "entity_resolution",
        "call_dispatch",
        "call_state",
        "audio_route",
        "mute",
    }
    assert all(v >= 0 for v in attempt.spans.values())


# ---- §28C: speaker and mute, honestly --------------------------------------


def test_audio_is_configured_only_after_the_call_is_active():
    """The route for a call that does not exist yet cannot be set.

    A device that never goes off-hook must reach neither audio stage.
    """
    device = FakeDevice(dial_result_state=1)  # rings, nobody answers
    lane, _, _ = build(device)
    attempt = lane.call(CALL)

    stages = {s.stage for s in attempt.stages}
    assert CallStage.SPEAKERPHONE_ENABLED not in stages
    assert CallStage.MICROPHONE_MUTED not in stages
    assert not any("set-speaker-on" in c for c in device.commands)


def test_a_device_that_cannot_report_audio_says_so_rather_than_claiming():
    lane, _, _ = build(
        FakeDevice(dial_result_state=2, reports_audio=False, supports_audio_cmd=False)
    )
    attempt = lane.call(CALL)

    assert attempt.outcome is CallOutcome.CONNECTED_UNCONFIGURED
    assert attempt.speaker_verified is False
    assert attempt.mute_verified is False
    spoken = lane.say(attempt)
    assert "is connected, but I couldn't" in spoken
    assert "does not report speakerphone" in spoken


def test_partial_configuration_is_reported_partially():
    """Speaker took, mute did not. The user is about to speak into a live mic."""
    device = FakeDevice(dial_result_state=2, audio_cmd_is_noop=True, incall_ui=SPEAKER_UI)
    lane, _, _ = build(device)
    attempt = lane.call(CALL)

    assert attempt.speaker_verified is True
    assert attempt.mute_verified is False
    assert attempt.outcome is CallOutcome.CONNECTED_UNCONFIGURED
    assert "mute the microphone" in lane.say(attempt)


def test_audio_configuration_can_be_turned_off_entirely():
    device = FakeDevice(dial_result_state=2)
    lane, _, _ = build(device, speaker=False, mute=False)
    attempt = lane.call(CALL)

    assert attempt.outcome is CallOutcome.COMPLETED
    assert lane.say(attempt) == "Boss, Rahul Sharma is on the call."
    assert not any("set-speaker-on" in c for c in device.commands)


def test_a_per_call_profile_overrides_the_lane_default():
    device = FakeDevice(dial_result_state=2)
    lane, _, _ = build(device)
    attempt = lane.call(CALL, profile=CallProfile(speaker=True, mute=False, **FAST))

    assert attempt.speaker_verified is True
    assert not any("set-mic-mute" in c for c in device.commands)


# ---- §28G: the failure states ----------------------------------------------


def test_a_device_that_will_not_report_call_state_is_UNVERIFIED():
    """The single most important honesty test in the file.

    The dial went out. Whether it became a call is genuinely unknown, and
    every assistant that says "calling Rahul" into a dead line is rounding
    exactly this case to success.
    """
    lane, _, _ = build(FakeDevice(reports_telephony=False))
    attempt = lane.call(CALL)

    assert attempt.outcome is CallOutcome.UNVERIFIED
    assert attempt.failure is FailureReason.UNSUPPORTED
    assert attempt.stage is CallStage.OUTGOING_CALL_STARTED
    spoken = lane.say(attempt)
    assert "can't confirm it actually started" in spoken


def test_a_dial_that_leaves_the_phone_idle_is_a_failure_not_a_success():
    device = FakeDevice(dial_result_state=0)  # dial "succeeds", nothing happens
    lane, _, _ = build(device)
    attempt = lane.call(CALL)

    assert attempt.outcome is CallOutcome.FAILED
    assert attempt.failure is FailureReason.CALL_FAILED
    assert "did not start" in attempt.detail


def test_a_rejected_dial_reports_the_phone_s_own_error():
    lane, _, _ = build(FakeDevice(unreachable_numbers=("+919812345678",)))
    attempt = lane.call(CALL)

    assert attempt.outcome is CallOutcome.FAILED
    assert attempt.failure is FailureReason.CALL_FAILED
    assert "unable to resolve Intent" in attempt.detail


def test_an_offline_phone_is_named_as_the_cause():
    lane, _, _ = build(FakeDevice(attached=False))
    attempt = lane.call(CALL)

    assert attempt.failure is FailureReason.PHONE_OFFLINE
    # Resolution still completed: it is in-memory and needs no phone, so the
    # attempt reaches CONTEXT_ENTITY_RESOLVED and stops at the dispatch. That
    # ordering is the point of the fast lane - the expensive, fallible step is
    # last, and the report can still say who it was going to call.
    assert attempt.stage is CallStage.CONTEXT_ENTITY_RESOLVED
    assert attempt.name == "Rahul Sharma"
    assert "phone bridge is offline" in lane.say(attempt)


def test_ringing_but_unanswered_is_not_a_failure():
    lane, _, _ = build(FakeDevice(dial_result_state=1))
    attempt = lane.call(CALL)

    assert attempt.outcome is CallOutcome.RINGING
    assert attempt.ok is True
    assert lane.say(attempt) == "Boss, the call to Rahul Sharma has started."


def test_a_call_that_drops_during_configuration_is_not_reported_as_connected():
    """It was off-hook a moment ago and is not now. "Connected" would be false."""

    class Dropping(FakeDevice):
        def _audio(self, command):
            # The moment audio is touched, the other end hangs up.
            self.call_state = 0
            return super()._audio(command)

    lane, _, _ = build(Dropping(dial_result_state=2))
    attempt = lane.call(CALL)

    assert attempt.outcome is not CallOutcome.COMPLETED
    assert attempt.final_call_state.value == "idle"


# ---- resolution outcomes ---------------------------------------------------


def test_nothing_is_dialled_when_the_recipient_is_ambiguous():
    device = FakeDevice(dial_result_state=2)
    lane, _, _ = build(device)
    lane.resolver.note_outgoing_message("Aman Verma")

    attempt = lane.call(HI_EK_BANDE)

    assert attempt.outcome is CallOutcome.NEEDS_CLARIFICATION
    assert attempt.failure is FailureReason.CONTACT_UNRESOLVED
    assert " or " in lane.say(attempt)
    assert not any("tel:" in c for c in device.commands)


def test_nothing_is_dialled_when_there_is_no_candidate_at_all():
    device = FakeDevice()
    lane, _, _ = build(device, messaged=None)
    attempt = lane.call("call him")

    assert attempt.outcome is CallOutcome.NEEDS_CLARIFICATION
    assert "who should I call" in lane.say(attempt)
    assert not any("tel:" in c for c in device.commands)


def test_a_known_person_with_no_number_fails_specifically():
    """"I know who you mean and cannot dial them" is its own answer."""
    device = FakeDevice()
    adb = fake_adb(device)
    people = PersonRegistry()
    people.register(Person(id="m", canonical_name="Mata Sri", aliases=("mummy",)))
    graph = InteractionGraph()
    lane = CallFastLane(
        PhoneBridge(adb, graph=graph), people=people, graph=graph, sleep=lambda s: None
    )

    attempt = lane.call("call mummy", name="Mata Sri")

    assert attempt.failure is FailureReason.CONTACT_UNRESOLVED
    assert "don't have a number" in attempt.detail
    assert not any("tel:" in c for c in device.commands)


def test_an_explicit_number_skips_resolution_entirely():
    device = FakeDevice(dial_result_state=2)
    lane, _, _ = build(device, messaged=None)
    attempt = lane.call("call this number", number="+919800000000", name="Aman")

    assert attempt.outcome is CallOutcome.COMPLETED
    assert any("tel:+919800000000" in c for c in device.commands)


def test_with_no_resolver_a_contextual_call_fails_rather_than_guessing():
    device = FakeDevice()
    lane = CallFastLane(
        PhoneBridge(fake_adb(device)), resolver=None, sleep=lambda s: None
    )
    attempt = lane.call(CALL)

    assert attempt.failure is FailureReason.CONTACT_UNRESOLVED
    assert not any("tel:" in c for c in device.commands)


# ---- the graph and the conversation ----------------------------------------


def test_a_placed_call_is_recorded_so_the_next_sentence_can_refer_to_it():
    """Without this, "call him again" finds nothing JARVIS itself did."""
    lane, graph, _ = build(FakeDevice(dial_result_state=2))
    lane.call(CALL)

    calls = [e for e in graph.recent(limit=20) if e.kind is EventKind.CALL_STARTED]
    assert calls and calls[0].entity == "Rahul Sharma"
    assert graph.last_call.entity == "Rahul Sharma"


def test_a_placed_call_sets_the_conversational_focus():
    lane, _, _ = build(FakeDevice(dial_result_state=2))
    lane.call(CALL)
    assert lane.resolver.focus == "Rahul Sharma"


def test_an_unverified_call_is_recorded_with_lower_confidence():
    lane, graph, _ = build(FakeDevice(reports_telephony=False))
    lane.call(CALL)

    calls = [e for e in graph.recent(limit=20) if e.kind is EventKind.CALL_STARTED]
    assert calls
    assert calls[0].confidence < 1.0
    assert calls[0].meta["verified"] is False


def test_attempts_are_kept_but_bounded():
    lane, _, _ = build(FakeDevice(dial_result_state=2))
    for _ in range(55):
        lane.call(CALL)
    assert len(lane.attempts) <= 50


def test_to_dict_carries_everything_the_hud_needs():
    lane, _, _ = build(FakeDevice(dial_result_state=2))
    payload = lane.call(CALL).to_dict()

    assert payload["outcome"] == "completed"
    assert payload["name"] == "Rahul Sharma"
    assert len(payload["stages"]) == 10
    assert payload["resolution"]["decision"] == "execute"
    assert payload["total_ms"] > 0


@pytest.mark.asyncio
async def test_the_async_entry_point_does_not_block_the_loop():
    lane, _, _ = build(FakeDevice(dial_result_state=2))
    attempt = await lane.call_async(CALL)
    assert attempt.outcome is CallOutcome.COMPLETED
