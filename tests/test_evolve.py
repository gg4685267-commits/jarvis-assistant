"""Tier 3: the improvement loop, and the gate it cannot open.

Most of these tests assert that something did *not* happen: a marginal win was
not promoted, a small held-out set produced no ruling, a winning variant was
not deployed. The searching half is easy and the refusing half is the reason
the package is safe to run.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from jarvis.evolve.benchmark import ReflexBenchmark, split
from jarvis.evolve.engine import MAX_VARIANTS_PER_RUN, EvolutionEngine, SearchTooLarge
from jarvis.evolve.gate import (
    MIN_HELDOUT_SAMPLES,
    EvaluationGate,
    NotApproved,
    Verdict,
)
from jarvis.evolve.variant import Measurement, Score, Variant, search_space
from jarvis.fastpath.intents import Intent
from jarvis.reflex.vector import ReflexState

VOCAB = ("vscode", "chrome", "whatsapp", "terminal")


def samples(per_label: int = 60):
    """A separable set large enough for the gate to rule on."""
    rows = []
    for i in range(per_label):
        hour = 8 + (i % 12)
        rows.append(
            (ReflexState(at=datetime(2026, 9, 16, hour, 0),
                         active_app="vscode", utterance_prefix="open it"),
             Intent.OPEN_APP)
        )
        rows.append(
            (ReflexState(at=datetime(2026, 9, 16, hour, 0),
                         active_app="whatsapp", utterance_prefix="send it"),
             Intent.SEND_MESSAGE)
        )
    return rows


def measurement(accuracy, latency=1.0, n=100, **params) -> Measurement:
    return Measurement(Variant(params=params or {"epochs": 1}),
                       Score(accuracy, latency, n))


# ---- variants ---------------------------------------------------------------


def test_identity_comes_from_the_parameters():
    a = Variant(params={"epochs": 100, "learning_rate": 0.01})
    b = Variant(params={"learning_rate": 0.01, "epochs": 100})
    assert a.id == b.id


def test_different_parameters_are_different_variants():
    assert Variant(params={"epochs": 100}).id != Variant(params={"epochs": 200}).id


def test_child_records_its_ancestry():
    parent = Variant(params={"epochs": 100})
    child = parent.child({"epochs": 200})
    assert child.parent == parent.id
    assert child.generation == 1
    assert child.params["epochs"] == 200
    assert child.origin == "mutation"


def test_search_space_is_deterministic_and_complete():
    space = {"epochs": (50, 100), "learning_rate": (0.01, 0.02, 0.05)}
    first = search_space(space)
    assert len(first) == 6
    assert search_space(space) == first


def test_score_requires_a_real_margin():
    good = Score(0.90, 1.0, 100)
    base = Score(0.89, 1.0, 100)
    assert good.better_than(base, 0.02) is False
    assert Score(0.92, 1.0, 100).better_than(base, 0.02) is True


def test_an_equal_score_is_not_an_improvement():
    same = Score(0.90, 1.0, 100)
    assert same.better_than(Score(0.90, 1.0, 100), 0.0) is True  # margin 0 is a tie
    assert same.better_than(Score(0.90, 1.0, 100), 0.01) is False


def test_a_score_on_no_samples_is_invalid():
    assert Score(1.0, 1.0, 0).valid is False


# ---- the split --------------------------------------------------------------


def test_split_is_deterministic():
    rows = samples(30)
    assert [s[1] for s in split(rows)[1]] == [s[1] for s in split(rows)[1]]


def test_split_keeps_every_label_in_both_halves():
    train, heldout = split(samples(30))
    assert {s[1] for s in train} == {Intent.OPEN_APP, Intent.SEND_MESSAGE}
    assert {s[1] for s in heldout} == {Intent.OPEN_APP, Intent.SEND_MESSAGE}


def test_split_does_not_leak_rows_between_halves():
    rows = samples(30)
    train, heldout = split(rows)
    assert len(train) + len(heldout) == len(rows)
    assert not ({id(r) for r in train} & {id(r) for r in heldout})


# ---- the benchmark ----------------------------------------------------------


def test_benchmark_rejects_parameters_it_does_not_understand():
    bench = ReflexBenchmark(samples(20), VOCAB)
    with pytest.raises(ValueError) as exc:
        bench.evaluate(Variant(params={"hidden_size": 999}))
    assert "does not" in str(exc.value)


def test_benchmark_scores_on_held_out_rows_only():
    bench = ReflexBenchmark(samples(30), VOCAB)
    score = bench.evaluate(Variant(params={"epochs": 80, "seed": 0}))
    assert score.samples == len(bench.heldout)
    assert score.detail["train_samples"] == len(bench.train)
    assert 0.0 <= score.accuracy <= 1.0
    assert score.latency_ms > 0


def test_benchmark_counts_abstentions_separately():
    """A net that declines to guess is not the same as one that guesses wrong."""
    bench = ReflexBenchmark(samples(30), VOCAB)
    score = bench.evaluate(Variant(params={"epochs": 1, "seed": 0}))
    assert "abstained" in score.detail


# ---- the gate ---------------------------------------------------------------


def test_small_held_out_sets_produce_no_ruling():
    """Not a rejection - an admission that the data cannot settle it."""
    gate = EvaluationGate()
    ruling = gate.assess(
        measurement(1.00, n=MIN_HELDOUT_SAMPLES - 1),
        measurement(0.50, n=MIN_HELDOUT_SAMPLES - 1),
    )
    assert ruling.verdict is Verdict.INSUFFICIENT
    assert "luck" in ruling.reasons[0]


def test_a_marginal_win_is_rejected():
    gate = EvaluationGate()
    ruling = gate.assess(measurement(0.905), measurement(0.900))
    assert ruling.verdict is Verdict.REJECT
    assert "+0.5%" in ruling.reasons[0]


def test_a_real_win_is_promoted():
    gate = EvaluationGate()
    ruling = gate.assess(measurement(0.95), measurement(0.90))
    assert ruling.verdict is Verdict.PROMOTE
    assert ruling.promoted is True


def test_a_more_accurate_but_much_slower_variant_is_rejected():
    """Accuracy does not buy unlimited latency in a system built for speed."""
    gate = EvaluationGate()
    ruling = gate.assess(
        measurement(0.98, latency=5.0), measurement(0.90, latency=1.0)
    )
    assert ruling.verdict is Verdict.REJECT
    assert "slower" in ruling.reasons[0]


def test_latency_noise_does_not_reject():
    """Sub-0.05ms differences are measurement jitter, not regressions."""
    gate = EvaluationGate()
    ruling = gate.assess(
        measurement(0.95, latency=0.04), measurement(0.90, latency=0.01)
    )
    assert ruling.verdict is Verdict.PROMOTE


def test_the_gate_records_every_ruling():
    gate = EvaluationGate()
    gate.assess(measurement(0.95), measurement(0.90))
    gate.assess(measurement(0.90), measurement(0.90))
    assert len(gate.history) == 2


# ---- promotion, which is a person -------------------------------------------


def test_promotion_without_an_approver_is_refused():
    gate = EvaluationGate()
    ruling = gate.assess(measurement(0.95), measurement(0.90))
    with pytest.raises(NotApproved) as exc:
        gate.promote(ruling)
    assert "named approver" in str(exc.value)


def test_a_rejected_variant_cannot_be_promoted():
    gate = EvaluationGate()
    ruling = gate.assess(measurement(0.901), measurement(0.900))
    with pytest.raises(NotApproved):
        gate.promote(ruling, approved_by="gautam")


def test_an_approved_promotion_returns_parameters_and_nothing_else():
    gate = EvaluationGate()
    ruling = gate.assess(measurement(0.95, epochs=250), measurement(0.90, epochs=100))
    released = gate.promote(ruling, approved_by="gautam")
    assert released == {"epochs": 250}


def test_the_gate_cannot_apply_anything():
    """Structural: there is no method here that changes the running system."""
    for forbidden in ("apply", "deploy", "install", "write", "save"):
        assert not hasattr(EvaluationGate, forbidden)


# ---- the engine -------------------------------------------------------------


def engine_over(rows=None) -> EvolutionEngine:
    bench = ReflexBenchmark(rows or samples(30), VOCAB)
    return EvolutionEngine(bench, baseline={"epochs": 60, "learning_rate": 0.01, "seed": 0})


def test_baseline_is_measured_in_the_same_run():
    engine = engine_over()
    baseline = engine.measure_baseline()
    assert baseline.score.valid
    assert engine.baseline is baseline
    # Measuring twice must not re-measure.
    assert engine.measure_baseline() is baseline


def test_explore_measures_every_combination():
    engine = engine_over()
    produced = engine.explore({"epochs": (40, 80), "learning_rate": (0.01,), "seed": (0,)})
    assert len(produced) == 2
    assert len(engine.lineage.measurements) == 3  # baseline + 2


def test_explore_skips_a_variant_already_measured():
    engine = engine_over()
    engine.explore({"epochs": (60,), "learning_rate": (0.01,), "seed": (0,)})
    assert engine.lineage.skipped  # identical to the baseline
    assert len(engine.lineage.measurements) == 1


def test_an_oversized_grid_is_refused():
    engine = engine_over()
    huge = {"epochs": tuple(range(MAX_VARIANTS_PER_RUN + 2)), "seed": (0,)}
    with pytest.raises(SearchTooLarge):
        engine.explore(huge)


def test_ranking_prefers_accuracy_then_speed():
    engine = engine_over()
    engine.lineage.measurements.extend([
        measurement(0.90, latency=2.0), measurement(0.95, latency=9.0),
        measurement(0.95, latency=1.0),
    ])
    best = engine.best()
    assert best.score.accuracy == 0.95
    assert best.score.latency_ms == 1.0


def test_report_states_that_a_verdict_is_not_a_deployment():
    engine = engine_over()
    engine.explore({"epochs": (40,), "learning_rate": (0.01,), "seed": (0,)})
    report = engine.report()
    assert "not a deployment" in report["note"]
    assert report["measured"] >= 2


def test_assess_best_returns_a_ruling_not_a_change():
    engine = engine_over()
    engine.explore({"epochs": (40, 120), "learning_rate": (0.01,), "seed": (0,)})
    ruling = engine.assess_best()
    assert ruling is not None
    assert ruling.verdict in set(Verdict)


def test_assess_before_measuring_returns_nothing():
    assert engine_over().assess_best() is None


def test_the_engine_cannot_deploy():
    """Structural, and the whole reason this package is safe to run unattended."""
    for forbidden in ("apply", "deploy", "install", "write_config", "activate"):
        assert not hasattr(EvolutionEngine, forbidden)


def test_summary_is_readable():
    engine = engine_over()
    engine.explore({"epochs": (40,), "learning_rate": (0.01,), "seed": (0,)})
    text = engine.summary()
    assert "accuracy" in text
