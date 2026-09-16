"""Tier 1: the reflex arc.

The behaviours worth pinning down are the ones that make a predictive layer
safe rather than the ones that make it clever - an untrained net staying
quiet, a stale peer signal being dropped, and the arc never executing
anything it guessed.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime

import pytest

from jarvis.fastpath.intents import Intent
from jarvis.reflex.engine import MIN_TRAINING_SAMPLES, ReflexEngine
from jarvis.reflex.net import MIN_PROBABILITY, ReflexModel
from jarvis.reflex.peer import (
    MAX_PAYLOAD_BYTES,
    STALE_AFTER_SECONDS,
    LoopbackTransport,
    NullTransport,
    PeerBus,
    PeerState,
)
from jarvis.reflex.prefix import PrefixCache, fingerprint
from jarvis.reflex.vector import (
    LABELS,
    VECTOR_SIZE,
    ReflexState,
    section_of,
)

VOCAB = ("vscode", "chrome", "whatsapp", "terminal")


# ---- the vector -------------------------------------------------------------


def test_vector_has_the_declared_width():
    vector = ReflexState().to_vector(VOCAB)
    assert len(vector) == VECTOR_SIZE == 49


def test_midnight_is_next_to_one_minute_to_midnight():
    """The whole reason time is cyclical rather than linear."""
    late = ReflexState(at=datetime(2026, 9, 16, 23, 59)).to_vector(VOCAB)[:2]
    early = ReflexState(at=datetime(2026, 9, 16, 0, 0)).to_vector(VOCAB)[:2]
    distance = math.dist(late, early)
    noon = ReflexState(at=datetime(2026, 9, 16, 12, 0)).to_vector(VOCAB)[:2]
    assert distance < 0.01
    assert math.dist(early, noon) > 1.9


def test_known_app_gets_a_stable_slot():
    start, end = section_of("active_app")
    a = ReflexState(active_app="chrome").to_vector(VOCAB)[start:end]
    b = ReflexState(active_app="CHROME").to_vector(VOCAB)[start:end]
    assert a == b
    assert sum(a) == 1.0


def test_unknown_app_lands_in_the_last_slot():
    start, end = section_of("active_app")
    row = ReflexState(active_app="some-obscure-tool").to_vector(VOCAB)[start:end]
    assert row[-1] == 1.0


def test_verb_bucketing():
    start, end = section_of("verb")
    opening = ReflexState(utterance_prefix="open chr").to_vector(VOCAB)[start:end]
    assert opening[0] == 1.0
    other = ReflexState(utterance_prefix="ponder the").to_vector(VOCAB)[start:end]
    assert other[-1] == 1.0


def test_peer_fields_are_zero_without_a_peer():
    start, _ = section_of("peer_vad")
    assert ReflexState().to_vector(VOCAB)[start] == 0.0


def test_section_of_rejects_an_unknown_name():
    with pytest.raises(KeyError):
        section_of("nonsense")


# ---- the net ----------------------------------------------------------------


def training_set():
    """A separable toy pattern: the leading verb decides the tool."""
    samples = []
    for hour in range(8, 20):
        samples.append(
            (ReflexState(at=datetime(2026, 9, 16, hour, 0),
                         active_app="vscode", utterance_prefix="open it"),
             Intent.OPEN_APP)
        )
        samples.append(
            (ReflexState(at=datetime(2026, 9, 16, hour, 0),
                         active_app="whatsapp", utterance_prefix="send it"),
             Intent.SEND_MESSAGE)
        )
    return samples


def test_untrained_model_says_nothing():
    """Random weights still produce a confident softmax. It must stay quiet."""
    model = ReflexModel(VOCAB, seed=0)
    assert model.fitted is False
    assert model.predict(ReflexState(utterance_prefix="open it")) is None


def test_training_then_predicting():
    model = ReflexModel(VOCAB, seed=0)
    loss = model.fit(training_set(), epochs=200)
    assert loss < 0.5
    assert model.fitted is True

    guess = model.predict(
        ReflexState(at=datetime(2026, 9, 16, 10, 0),
                    active_app="whatsapp", utterance_prefix="send it")
    )
    assert guess is not None
    assert guess.label is Intent.SEND_MESSAGE
    assert guess.probability >= MIN_PROBABILITY
    assert guess.confident


def test_prediction_ranks_every_label():
    model = ReflexModel(VOCAB, seed=0)
    model.fit(training_set(), epochs=120)
    guess = model.predict(ReflexState(active_app="vscode", utterance_prefix="open it"))
    assert guess is not None
    assert len(guess.ranked) == len(LABELS)
    probabilities = [p for _, p in guess.ranked]
    assert probabilities == sorted(probabilities, reverse=True)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-5)


def test_fit_refuses_an_empty_set():
    with pytest.raises(ValueError):
        ReflexModel(VOCAB, seed=0).fit([])


def test_fit_refuses_a_label_outside_the_output_space():
    model = ReflexModel(VOCAB, labels=(Intent.OPEN_APP,), seed=0)
    with pytest.raises(ValueError):
        model.fit([(ReflexState(), Intent.SEND_MESSAGE)])


def test_save_and_load_round_trip(tmp_path):
    model = ReflexModel(VOCAB, seed=0)
    model.fit(training_set(), epochs=120)
    state = ReflexState(active_app="whatsapp", utterance_prefix="send it")
    before = model.predict(state)

    path = model.save(str(tmp_path / "reflex.pt"))
    restored = ReflexModel.load(path)
    after = restored.predict(state)

    assert restored.fitted is True
    assert restored.vocabulary == model.vocabulary
    assert after is not None and before is not None
    assert after.label is before.label
    assert after.probability == pytest.approx(before.probability, abs=1e-5)


def test_load_refuses_a_checkpoint_from_a_different_layout(tmp_path):
    """A model reading a different vector fails silently. Make it fail loudly."""
    import torch

    path = str(tmp_path / "stale.pt")
    torch.save(
        {"state_dict": {}, "vocabulary": [], "labels": ["open_app"],
         "input_size": VECTOR_SIZE + 5, "fitted": True},
        path,
    )
    with pytest.raises(ValueError) as exc:
        ReflexModel.load(path)
    assert "retrain" in str(exc.value)


# ---- the peer bus -----------------------------------------------------------


def test_payload_carries_only_the_allowlist():
    blob = PeerState(peer_id="aman", speaking=True).to_json()
    keys = set(json.loads(blob))
    assert keys == {
        "peer_id", "speaking", "last_action", "repo_dirty",
        "file_extension", "sent_at",
    }


def test_oversized_payload_is_refused():
    with pytest.raises(ValueError):
        PeerState(peer_id="x" * (MAX_PAYLOAD_BYTES + 10)).to_json()


def test_unknown_fields_from_a_newer_peer_are_dropped():
    blob = json.dumps({"peer_id": "aman", "speaking": True, "screen_text": "secret"})
    state = PeerState.from_json(blob)
    assert state.peer_id == "aman"
    assert not hasattr(state, "screen_text")


def test_loopback_delivers_state():
    transport = LoopbackTransport()
    bus = PeerBus(transport)
    bus.publish(PeerState(peer_id="aman", speaking=True))
    assert bus.state_of("aman").speaking is True
    assert bus.known_peers() == ["aman"]


def test_stale_peer_state_is_not_returned():
    """A four-second-old "is speaking" is a memory, not a signal."""
    transport = LoopbackTransport()
    bus = PeerBus(transport)
    old = time.time() - (STALE_AFTER_SECONDS + 1)
    bus.publish(PeerState(peer_id="aman", speaking=True, sent_at=old))
    assert bus.state_of("aman") is None
    assert bus.any_speaking() is False


def test_prune_drops_stale_peers():
    bus = PeerBus(LoopbackTransport())
    bus.publish(PeerState(peer_id="a", sent_at=time.time() - 99))
    bus.publish(PeerState(peer_id="b"))
    assert bus.prune() == 1
    assert bus.known_peers() == ["b"]


def test_no_transport_means_not_connected():
    bus = PeerBus(NullTransport())
    bus.publish(PeerState(peer_id="aman", speaking=True))
    assert bus.connected is False
    assert bus.state_of("aman") is None


def test_a_failing_handler_does_not_kill_the_bus():
    transport = LoopbackTransport()
    transport.subscribe(lambda s: (_ for _ in ()).throw(RuntimeError("boom")))
    delivered = []
    transport.subscribe(delivered.append)
    transport.send(PeerState(peer_id="aman"))
    assert len(delivered) == 1


# ---- the prefix cache -------------------------------------------------------


TOOLS = [
    {"name": "open_application", "parameters": {"b": 1, "a": 2}},
    {"name": "app_draft", "parameters": {"z": 1}},
]


def test_prefix_is_deterministic():
    cache = PrefixCache("You are JARVIS.", TOOLS)
    assert cache.nondeterminism() is None
    assert cache.static_prefix() == cache.static_prefix()


def test_tool_order_does_not_change_the_prefix():
    """The bug this exists to catch: an unsorted tool list breaking the cache."""
    a = PrefixCache("You are JARVIS.", TOOLS)
    b = PrefixCache("You are JARVIS.", list(reversed(TOOLS)))
    assert fingerprint(a.static_prefix()) == fingerprint(b.static_prefix())


def test_dict_key_order_does_not_change_the_prefix():
    a = PrefixCache("s", [{"name": "t", "parameters": {"a": 1, "b": 2}}])
    b = PrefixCache("s", [{"name": "t", "parameters": {"b": 2, "a": 1}}])
    assert a.static_prefix() == b.static_prefix()


def test_repeated_turns_count_as_cache_eligible():
    cache = PrefixCache("You are JARVIS.", TOOLS)
    assert cache.record() is False  # nothing to hit against yet
    for _ in range(4):
        assert cache.record() is True
    assert cache.report.turns == 5
    assert cache.report.hits == 4
    assert cache.report.hit_rate == 1.0
    assert cache.report.breaks == 0


def test_changing_the_prefix_is_reported_as_a_break():
    cache = PrefixCache("You are JARVIS.", TOOLS)
    cache.record()
    cache.record()
    cache.system = "You are JARVIS, revised."
    assert cache.record() is False
    assert cache.report.breaks == 1
    assert "prefix changed" in cache.report.break_reasons[0]


def test_setting_identical_tools_reports_no_change():
    cache = PrefixCache("s", TOOLS)
    assert cache.set_tools(list(reversed(TOOLS))) is False


def test_assemble_keeps_the_halves_separate():
    cache = PrefixCache("You are JARVIS.", TOOLS)
    prefix, dynamic = cache.assemble("open chrome")
    assert dynamic == "open chrome"
    assert "open chrome" not in prefix


# ---- the engine -------------------------------------------------------------


def fitted_engine() -> ReflexEngine:
    model = ReflexModel(VOCAB, seed=0)
    model.fit(training_set(), epochs=200)
    return ReflexEngine(model)


def test_engine_warms_what_it_predicts():
    engine = fitted_engine()
    warmed = []
    engine.on_warm(Intent.SEND_MESSAGE, warmed.append)
    guess = engine.observe(
        ReflexState(active_app="whatsapp", utterance_prefix="send it")
    )
    assert guess is not None
    assert warmed == [Intent.SEND_MESSAGE]


def test_engine_has_no_way_to_execute():
    """Structural, not a policy: there is nothing here that runs a tool."""
    engine = fitted_engine()
    for forbidden in ("execute", "run", "act", "dispatch", "call_tool"):
        assert not hasattr(engine, forbidden)


def test_engine_without_a_model_predicts_nothing():
    engine = ReflexEngine()
    assert engine.observe(ReflexState(utterance_prefix="open it")) is None
    assert engine.stats.observations == 1
    assert engine.stats.predictions == 0


def test_a_failing_warmer_does_not_break_the_arc():
    engine = fitted_engine()
    engine.on_warm(Intent.SEND_MESSAGE, lambda i: 1 / 0)
    guess = engine.observe(
        ReflexState(active_app="whatsapp", utterance_prefix="send it")
    )
    assert guess is not None


def test_confirm_records_accuracy():
    engine = fitted_engine()
    state = ReflexState(active_app="whatsapp", utterance_prefix="send it")
    engine.observe(state)
    engine.confirm(Intent.SEND_MESSAGE)
    assert engine.stats.confirmed == 1
    assert engine.stats.correct == 1
    assert engine.stats.accuracy == 1.0


def test_confirm_collects_training_samples():
    engine = ReflexEngine()
    for _ in range(MIN_TRAINING_SAMPLES):
        engine.observe(ReflexState(utterance_prefix="open it"))
        engine.confirm(Intent.OPEN_APP)
    assert len(engine.samples) == MIN_TRAINING_SAMPLES
    assert engine.ready_to_train() is True


def test_will_not_train_on_too_few_samples():
    engine = ReflexEngine(ReflexModel(VOCAB, seed=0))
    engine.observe(ReflexState())
    engine.confirm(Intent.OPEN_APP)
    assert engine.ready_to_train() is False
    assert engine.train() is None


def test_enrich_uses_a_fresh_peer_and_ignores_a_stale_one():
    bus = PeerBus(LoopbackTransport())
    engine = ReflexEngine(peers=bus)

    bus.publish(PeerState(peer_id="aman", speaking=True, repo_dirty=True))
    fresh = engine.enrich(ReflexState(), peer_id="aman")
    assert fresh.peer_speaking is True
    assert fresh.repo_dirty is True

    bus2 = PeerBus(LoopbackTransport())
    engine2 = ReflexEngine(peers=bus2)
    bus2.publish(
        PeerState(peer_id="aman", speaking=True, sent_at=time.time() - 99)
    )
    stale = engine2.enrich(ReflexState(), peer_id="aman")
    assert stale.peer_speaking is False


def test_report_is_readable():
    engine = fitted_engine()
    engine.observe(ReflexState(active_app="whatsapp", utterance_prefix="send it"))
    report = engine.report()
    assert report["fitted"] is True
    assert report["peer_connected"] is False
    assert "observed" in report["stats"]
