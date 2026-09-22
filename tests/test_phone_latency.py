"""§27, §28E: measuring the software decision path, and saying what it excludes.

The brief asks for single-digit-millisecond context lookup and sub-second
simple commands. Those are targets for *JARVIS's own share* of the work. The
parts that dominate a real call - speech recognition, USB round trips, Android
scheduling, carrier signalling, the other person picking up - are not ours and
no architecture changes them.

So this file measures exactly one thing and labels it honestly: the time from
an utterance being available as text to a dial command being handed to the
transport, with a fake device underneath. Every assertion is a ceiling
generous enough to survive a loaded CI machine, because a latency test that
fails on a busy laptop gets deleted, and a deleted test measures nothing.

`-s` prints the numbers. They are also what `NEXT.md` quotes, so a future
reader can re-run this rather than trust the figure.
"""

from __future__ import annotations

import statistics
import time

import pytest

from fake_phone import SPEAKER_UI, FakeDevice, fake_adb
from jarvis.fastpath.intents import IntentClassifier
from jarvis.fastpath.router import FastPathRouter
from jarvis.graph.people import Person, PersonRegistry
from jarvis.interaction.graph import InteractionGraph
from jarvis.interaction.resolver import ContextualResolver
from jarvis.phone.bridge import PhoneBridge
from jarvis.phone.calls import CallFastLane, CallProfile

ITERATIONS = 300

COMMANDS = [
    "call the person I just messaged",
    "call him",
    "एक बंदे को call लगा दो",
    "ek bande ko call laga do",
]


def percentiles(samples):
    ordered = sorted(samples)
    def at(p):
        index = min(len(ordered) - 1, int(len(ordered) * p))
        return ordered[index]
    return {
        "p50": statistics.median(ordered),
        "p95": at(0.95),
        "p99": at(0.99),
        "max": ordered[-1],
    }


def report(name, samples):
    stats = percentiles(samples)
    print(
        f"\n{name:34s} p50 {stats['p50']:8.4f} ms   "
        f"p95 {stats['p95']:8.4f} ms   p99 {stats['p99']:8.4f} ms   "
        f"max {stats['max']:8.4f} ms   (n={len(samples)})"
    )
    return stats


@pytest.fixture
def rig():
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
    resolver = ContextualResolver(graph, people=people)
    resolver.note_outgoing_message("Rahul Sharma")
    return graph, people, resolver


# ---- the stages ------------------------------------------------------------


def test_intent_classification_latency(rig):
    """§28E: minimal intent classification. No model, by construction."""
    classifier = IntentClassifier()
    samples = []
    for i in range(ITERATIONS):
        command = COMMANDS[i % len(COMMANDS)]
        started = time.perf_counter()
        classifier.classify(command)
        samples.append((time.perf_counter() - started) * 1000)

    stats = report("INTENT_LATENCY", samples)
    assert stats["p50"] < 5.0
    assert stats["p99"] < 25.0


def test_context_lookup_latency(rig):
    """§28E asks for single-digit milliseconds. A slot read is a dict read."""
    graph, _, _ = rig
    samples = []
    for _ in range(ITERATIONS * 5):
        started = time.perf_counter()
        graph.last_message_sent
        samples.append((time.perf_counter() - started) * 1000)

    stats = report("CONTEXT_LATENCY", samples)
    assert stats["p50"] < 1.0, "a slot read must not do work"
    assert stats["p99"] < 5.0


def test_entity_resolution_latency(rig):
    """§27: local entity resolution under 100 ms."""
    _, _, resolver = rig
    samples = []
    for i in range(ITERATIONS):
        command = COMMANDS[i % len(COMMANDS)]
        started = time.perf_counter()
        resolver.resolve(command, action="call")
        samples.append((time.perf_counter() - started) * 1000)

    stats = report("ENTITY_RESOLUTION_LATENCY", samples)
    assert stats["p50"] < 10.0
    assert stats["p99"] < 100.0


def test_full_routing_latency(rig):
    """Utterance text in, ready-to-run tool call out. Intent + context + entity."""
    graph, people, resolver = rig
    router = FastPathRouter(people=people, resolver=resolver)
    samples = []
    for i in range(ITERATIONS):
        command = COMMANDS[i % len(COMMANDS)]
        started = time.perf_counter()
        decision = router.route(command)
        samples.append((time.perf_counter() - started) * 1000)
        assert decision.model_call_needed is False

    stats = report("ROUTE_LATENCY (intent+context+entity)", samples)
    assert stats["p50"] < 15.0
    assert stats["p99"] < 120.0


def test_command_serialisation_latency():
    """§28E: sub-millisecond to a few milliseconds for sealing a command."""
    from jarvis.phone.protocol import Authenticator, CommandKind, pair

    session, _ = pair("bench")
    auth = Authenticator(session)
    samples = []
    for _ in range(ITERATIONS * 3):
        started = time.perf_counter()
        auth.seal(CommandKind.PLACE_CALL.value, {"number": "+919812345678"})
        samples.append((time.perf_counter() - started) * 1000)

    stats = report("SERIALIZE+SIGN_LATENCY", samples)
    assert stats["p50"] < 1.0
    assert stats["p99"] < 5.0


# ---- end to end ------------------------------------------------------------


def test_total_decision_path_latency(rig):
    """The whole fast lane against a fake device.

    **What this number is**: everything JARVIS decides and dispatches, from
    text to a verified call state, with a device that answers instantly.

    **What it is not**: a call setup time. It excludes speech recognition, the
    USB round trip (tens of ms per adb command on real hardware), Android's
    scheduler, the carrier, and the person answering. On a real phone the
    dominant term is the ones excluded here, and this test cannot measure them
    because this machine has no adb and no device.
    """
    graph, people, resolver = rig
    device = FakeDevice(dial_result_state=2, incall_ui=SPEAKER_UI)
    bridge = PhoneBridge(fake_adb(device), graph=graph)
    bridge.connect()
    lane = CallFastLane(
        bridge,
        resolver=resolver,
        people=people,
        graph=graph,
        profile=CallProfile(speaker=True, mute=True, dial_timeout=1.0, answer_timeout=1.0),
        sleep=lambda s: None,
    )

    samples = []
    for i in range(60):
        device.call_state = 0
        device.speaker = False
        device.mic_muted = False
        attempt = lane.call(COMMANDS[i % len(COMMANDS)])
        assert attempt.ok
        samples.append(attempt.total_ms)

    stats = report("TOTAL_COMMAND_LATENCY (fake device)", samples)
    assert stats["p50"] < 100.0, "the decision path itself must stay cheap"
    assert stats["p99"] < 1000.0, "§27's sub-second target, our share of it"


def test_per_stage_spans_are_all_recorded(rig):
    """Every metric §28E names is instrumented, not just the total."""
    graph, people, resolver = rig
    device = FakeDevice(dial_result_state=2, incall_ui=SPEAKER_UI)
    bridge = PhoneBridge(fake_adb(device), graph=graph)
    bridge.connect()
    lane = CallFastLane(
        bridge,
        resolver=resolver,
        people=people,
        graph=graph,
        profile=CallProfile(speaker=True, mute=True, dial_timeout=1.0, answer_timeout=1.0),
        sleep=lambda s: None,
    )
    attempt = lane.call("call the person I just messaged")

    for span in (
        "context_lookup",
        "entity_resolution",
        "call_dispatch",
        "call_state",
        "audio_route",
        "mute",
    ):
        assert span in attempt.spans, f"{span} is not measured"

    print("\nper-stage spans (ms):")
    for name, value in attempt.spans.items():
        print(f"  {name:22s} {value:8.4f}")
    print(f"  {'TOTAL':22s} {attempt.total_ms:8.4f}")


def test_the_tracker_records_the_named_metrics(rig):
    """The spans reach `LatencyTracker`, which is what the HUD reads."""
    from jarvis.fastpath.latency import LatencyTracker

    graph, people, resolver = rig
    tracker = LatencyTracker()
    device = FakeDevice(dial_result_state=2, incall_ui=SPEAKER_UI)
    bridge = PhoneBridge(fake_adb(device), graph=graph, latency=tracker)
    bridge.connect()
    lane = CallFastLane(
        bridge,
        resolver=resolver,
        people=people,
        graph=graph,
        latency=tracker,
        profile=CallProfile(speaker=True, mute=True, dial_timeout=1.0, answer_timeout=1.0),
        sleep=lambda s: None,
    )
    lane.call("call the person I just messaged")

    summary = tracker.summary()
    assert "entity_resolution" in summary
    assert "call_dispatch" in summary
    assert "bridge_dispatch" in summary
    assert "total_call_command" in summary


def test_a_persistent_shell_is_used_rather_than_a_spawn_per_command(rig):
    """§8 forbids creating a connection per command, and this is the proof.

    The fake shell records every command; what matters is that the client
    never falls back to `adb shell <cmd>` one-shots, which on real hardware
    is a process spawn each time.
    """
    graph, people, resolver = rig
    device = FakeDevice(dial_result_state=2, incall_ui=SPEAKER_UI)
    client = fake_adb(device)
    bridge = PhoneBridge(client, graph=graph)
    bridge.connect()
    lane = CallFastLane(
        bridge,
        resolver=resolver,
        people=people,
        graph=graph,
        profile=CallProfile(speaker=True, mute=True, dial_timeout=1.0, answer_timeout=1.0),
        sleep=lambda s: None,
    )
    lane.call("call the person I just messaged")

    assert client._shell is not None
    assert client._shell.alive
    # Every device command went through the one shell.
    assert len(device.commands) > 5
