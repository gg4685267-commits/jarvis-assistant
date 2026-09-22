"""The A/B harness (Option B): it must not call a slower rewrite a win, nor a
behaviour change a speed-up, nor anything an adoption while the suite is red.

Timing is injected (`measure=`) so every statistical assertion here is
deterministic - a benchmark harness whose own tests flake on a busy machine
has disproved its own premise. The scripted `measure` returns exactly the
durations a scenario needs, so the bootstrap and the gate are exercised
against known distributions rather than the wall clock.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.optimize.experiment import (
    DEFAULT_MIN_GAIN,
    Distribution,
    Experiment,
    ExperimentConfig,
    Ledger,
    Outcome,
    TestGate,
    paired_significance,
    percentile,
    slowest_span,
    summarize,
)


# A scripted timer: durations per implementation, cycled. Because the harness
# interleaves (baseline then candidate, alternating order), the durations are
# keyed by identity of the callable, not by call order.
def scripted_measure(durations):
    """Return a `measure` that times each callable from its own script."""
    counters = {}

    def measure(fn, case):
        seq = durations[fn]
        i = counters.get(fn, 0)
        counters[fn] = i + 1
        return fn(case), seq[i % len(seq)]

    return measure


def const(value):
    """A callable that ignores its case and returns a fixed value."""
    return lambda case: value


FAST_CONFIG = ExperimentConfig(rounds=40, warmup=4, resamples=400)


# ---- statistics ------------------------------------------------------------


def test_percentile_interpolates():
    data = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert percentile(data, 0.5) == 2.0
    assert percentile(data, 0.0) == 0.0
    assert percentile(data, 1.0) == 4.0
    assert percentile(data, 0.25) == 1.0


def test_percentile_handles_degenerate_input():
    assert percentile([], 0.5) == 0.0
    assert percentile([7.0], 0.9) == 7.0


def test_summarize_reports_the_shape():
    dist = summarize([1.0, 2.0, 3.0, 4.0, 100.0])
    assert dist.n == 5
    assert dist.p50 == 3.0
    # One heavy outlier lifts stdev far above mad - the tell of a tail.
    assert dist.stdev > dist.mad * 3


def test_a_clear_gain_is_significant():
    base = [10.0] * 60
    cand = [7.0] * 60  # 30% faster, every round
    sig = paired_significance(base, cand, resamples=500)
    assert sig.faster is True
    assert sig.slower is False
    assert sig.point_gain == pytest.approx(0.30, abs=0.01)
    assert sig.confidence >= 0.99


def test_identical_implementations_are_not_significant():
    same = [10.0, 11.0, 9.0, 10.5] * 20
    sig = paired_significance(same, list(same), resamples=500)
    assert sig.faster is False
    assert sig.slower is False


def test_a_regression_is_caught():
    base = [7.0] * 60
    cand = [10.0] * 60  # 43% slower
    sig = paired_significance(base, cand, resamples=500)
    assert sig.slower is True
    assert sig.faster is False
    assert sig.point_gain < 0


def test_a_gain_under_the_margin_is_not_significant():
    """A real but tiny edge must not clear the bootstrap at the 5% margin."""
    base = [10.0] * 60
    cand = [9.8] * 60  # 2% - real, and deliberately below DEFAULT_MIN_GAIN
    sig = paired_significance(base, cand, min_gain=DEFAULT_MIN_GAIN, resamples=500)
    assert sig.faster is False


def test_noise_does_not_manufacture_significance():
    """Two implementations drawn from the same noisy distribution, paired.

    The pairing is what saves this: even with drift, the per-round ratio hovers
    at zero, so the bootstrap does not find a stable gain.
    """
    import random

    rng = random.Random(1)
    base = [rng.uniform(8, 12) for _ in range(80)]
    cand = [rng.uniform(8, 12) for _ in range(80)]
    sig = paired_significance(base, cand, resamples=500)
    assert not sig.significant


# ---- the experiment: latency ----------------------------------------------


def test_a_faster_equivalent_candidate_is_adopted():
    baseline = const(42)
    candidate = const(42)
    measure = scripted_measure({baseline: [10.0], candidate: [6.0]})

    result = Experiment(
        "square", baseline, candidate, cases=[1, 2, 3],
        config=FAST_CONFIG, measure=measure,
    ).run()

    assert result.outcome is Outcome.ADOPT
    assert result.adopt is True
    assert result.significance.point_gain == pytest.approx(0.40, abs=0.02)
    assert result.equivalent is True


def test_a_slower_candidate_is_rejected_as_a_regression():
    baseline = const(42)
    candidate = const(42)
    measure = scripted_measure({baseline: [6.0], candidate: [10.0]})

    result = Experiment(
        "slower", baseline, candidate, cases=[1],
        config=FAST_CONFIG, measure=measure,
    ).run()

    assert result.outcome is Outcome.REJECT_REGRESSION
    assert result.adopt is False


def test_an_indistinguishable_candidate_is_rejected_as_noise():
    baseline = const(1)
    candidate = const(1)
    measure = scripted_measure({baseline: [10.0], candidate: [10.0]})

    result = Experiment(
        "same", baseline, candidate, cases=[1],
        config=FAST_CONFIG, measure=measure,
    ).run()

    assert result.outcome is Outcome.REJECT_NOISE
    assert result.adopt is False


# ---- the experiment: equivalence -------------------------------------------


def test_a_faster_but_wrong_candidate_is_blocked_however_fast():
    """The fastest way to 'optimize' is to compute the wrong thing.

    The candidate here is enormously faster and returns a different value on
    the second case; adoption must be refused on correctness before timing is
    even considered.
    """
    baseline = lambda case: case * case
    candidate = lambda case: case  # wrong for everything but 0 and 1
    measure = scripted_measure({baseline: [10.0], candidate: [0.1]})

    result = Experiment(
        "wrong", baseline, candidate, cases=[1, 5, 9],
        config=FAST_CONFIG, measure=measure,
    ).run()

    assert result.outcome is Outcome.NOT_EQUIVALENT
    assert result.equivalent is False
    assert result.adopt is False
    # It never got to timing - the divergence stopped it first.
    assert result.significance is None


def test_a_custom_comparator_is_honoured():
    """Floats need tolerance; the default == would reject a legitimate rewrite."""
    baseline = lambda case: 0.1 + 0.2
    candidate = lambda case: 0.3
    measure = scripted_measure({baseline: [10.0], candidate: [6.0]})

    approx = lambda a, b: abs(a - b) < 1e-9
    result = Experiment(
        "float", baseline, candidate, cases=[None],
        config=FAST_CONFIG, measure=measure, equivalent=approx,
    ).run()

    assert result.outcome is Outcome.ADOPT


def test_equivalence_checking_can_be_skipped_explicitly():
    """Skipping is a deliberate act, not the default. Some paths have no pure
    output to compare (a side effect), and the caller says so on purpose."""
    calls = []
    baseline = lambda case: calls.append("b")
    candidate = lambda case: calls.append("c")
    measure = scripted_measure({baseline: [10.0], candidate: [6.0]})

    result = Experiment(
        "side effect", baseline, candidate, cases=[1],
        config=FAST_CONFIG, measure=measure,
    ).run(verify_equivalence=False)

    assert result.outcome is Outcome.ADOPT
    assert result.equivalent is None  # not checked, and it says so


def test_an_implementation_that_raises_is_reported_not_swallowed():
    baseline = const(1)
    def candidate(case):
        raise ValueError("boom")
    measure = scripted_measure({baseline: [10.0], candidate: [6.0]})

    result = Experiment(
        "raises", baseline, candidate, cases=[1],
        config=FAST_CONFIG, measure=measure,
    ).run()

    assert result.outcome is Outcome.ERROR
    assert "boom" in result.reason


# ---- the test-suite fitness floor ------------------------------------------


def test_a_faster_equivalent_candidate_is_still_refused_if_the_suite_goes_red():
    """Latency is the gradient; the suite is the floor. Red floor, no adoption,
    however good the numbers."""
    baseline = const(42)
    candidate = const(42)
    measure = scripted_measure({baseline: [10.0], candidate: [5.0]})

    red_gate = TestGate(selection=("tests/test_fastpath.py",),
                        runner=lambda sel: (False, "1 failed, 20 passed"))
    result = Experiment(
        "gated", baseline, candidate, cases=[1],
        config=FAST_CONFIG, measure=measure, test_gate=red_gate,
    ).run()

    assert result.outcome is Outcome.TESTS_FAILED
    assert result.tests_green is False
    assert result.adopt is False
    assert "1 failed" in result.tests_summary


def test_a_green_suite_lets_a_real_win_through():
    baseline = const(42)
    candidate = const(42)
    measure = scripted_measure({baseline: [10.0], candidate: [5.0]})

    green_gate = TestGate(runner=lambda sel: (True, "2000 passed"))
    result = Experiment(
        "gated ok", baseline, candidate, cases=[1],
        config=FAST_CONFIG, measure=measure, test_gate=green_gate,
    ).run()

    assert result.outcome is Outcome.ADOPT
    assert result.tests_green is True
    assert result.tests_summary == "2000 passed"


def test_the_gate_is_not_consulted_for_a_losing_candidate():
    """A slow or wrong candidate is rejected before the suite runs - the
    expensive check is last, after the cheap ones have had their say."""
    consulted = []
    gate = TestGate(runner=lambda sel: (consulted.append(1), (True, "ok"))[1])

    baseline = const(1)
    candidate = const(1)
    measure = scripted_measure({baseline: [6.0], candidate: [10.0]})  # slower
    Experiment(
        "slow", baseline, candidate, cases=[1],
        config=FAST_CONFIG, measure=measure, test_gate=gate,
    ).run()

    assert consulted == []


# ---- interleaving ----------------------------------------------------------


def test_timing_is_interleaved_and_paired():
    """Each round times both implementations, so the sample counts match and a
    per-round pairing exists for the bootstrap."""
    baseline = const(1)
    candidate = const(1)
    measure = scripted_measure({baseline: [10.0], candidate: [6.0]})

    result = Experiment(
        "paired", baseline, candidate, cases=[1],
        config=ExperimentConfig(rounds=30, warmup=5, resamples=200),
        measure=measure,
    ).run()

    assert result.rounds.baseline_dist.n == 30
    assert result.rounds.candidate_dist.n == 30


def test_warmup_rounds_are_discarded():
    baseline = const(1)
    candidate = const(1)
    # Warmup rounds are expensive; measured rounds are cheap. If warmup leaked
    # in, the measured p50 would be dragged up.
    measure = scripted_measure({
        baseline: [1000.0] * 5 + [10.0] * 100,
        candidate: [1000.0] * 5 + [10.0] * 100,
    })
    result = Experiment(
        "warmup", baseline, candidate, cases=[1],
        config=ExperimentConfig(rounds=20, warmup=5, resamples=200),
        measure=measure,
    ).run()
    assert result.rounds.baseline_dist.p50 == 10.0


# ---- ledger ----------------------------------------------------------------


def test_the_ledger_records_every_experiment(tmp_path):
    ledger = Ledger(tmp_path / "experiments.jsonl")
    baseline = const(1)
    candidate = const(1)
    measure = scripted_measure({baseline: [10.0], candidate: [6.0]})

    result = Experiment("logged", baseline, candidate, cases=[1],
                        config=FAST_CONFIG, measure=measure).run()
    ledger.record(result)

    assert len(ledger.adopted()) == 1
    assert ledger.summary()["by_outcome"]["adopt"] == 1
    lines = (tmp_path / "experiments.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    import json
    assert json.loads(lines[0])["outcome"] == "adopt"


def test_the_ledger_survives_an_unwritable_path(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    ledger = Ledger(blocker / "nested" / "log.jsonl")
    result = Experiment("x", const(1), const(1), cases=[1], config=FAST_CONFIG,
                        measure=scripted_measure({})).run(verify_equivalence=False)
    # Must not raise even though the path cannot be created.
    ledger.record(result)
    assert len(ledger.entries) == 1


# ---- telemetry hook --------------------------------------------------------


class FakeTracker:
    def __init__(self, summary):
        self._summary = summary

    def summary(self):
        return self._summary


def test_slowest_span_names_the_hottest_well_sampled_span():
    tracker = FakeTracker({
        "entity_resolution": {"count": 300, "p50": 0.05},
        "call_dispatch": {"count": 300, "p50": 0.20},
        "planner": {"count": 300, "p50": 800.0},
    })
    name, p50 = slowest_span(tracker)
    assert name == "planner"
    assert p50 == 800.0


def test_slowest_span_ignores_thinly_sampled_spans():
    """A span seen three times is an anecdote, not a bottleneck."""
    tracker = FakeTracker({
        "rare_but_slow": {"count": 3, "p50": 9999.0},
        "common": {"count": 300, "p50": 1.0},
    })
    name, _ = slowest_span(tracker)
    assert name == "common"


def test_slowest_span_can_ignore_named_spans():
    tracker = FakeTracker({
        "planner": {"count": 300, "p50": 800.0},
        "entity_resolution": {"count": 300, "p50": 0.05},
    })
    # The planner's latency is the model's, not ours - excluding it points the
    # optimizer at what we can actually change.
    name, _ = slowest_span(tracker, ignore=("planner",))
    assert name == "entity_resolution"


def test_slowest_span_is_none_when_nothing_is_sampled_enough():
    assert slowest_span(FakeTracker({"x": {"count": 2, "p50": 5.0}})) is None
