"""Tests for fast-path latency instrumentation.

Note on import path: the task spec asked for `jarvis.metrics.latency`, but
`src/jarvis/metrics.py` already exists as a module (the `Metrics` class used
by `jarvis.tasks.action_engine`). Turning `metrics` into a package would
silently shadow that existing module for every importer - verified directly:
a package and a same-named module in one directory cannot coexist, and the
package wins, breaking `from ..metrics import Metrics`. To avoid touching or
breaking that file, the tracker lives at `jarvis.fastpath.latency` instead.
"""

from __future__ import annotations

import threading
import time

import pytest

from jarvis.fastpath.latency import Benchmark, LatencyTracker


# ---- span timing ------------------------------------------------------------

def test_span_records_a_duration():
    tracker = LatencyTracker()
    with tracker.span("first_response"):
        time.sleep(0.01)

    summary = tracker.summary()
    assert "first_response" in summary
    assert summary["first_response"]["count"] == 1
    assert summary["first_response"]["mean"] >= 9.0  # allow scheduler slack


def test_span_records_even_when_body_raises():
    tracker = LatencyTracker()
    with pytest.raises(ValueError):
        with tracker.span("tool_selection"):
            raise ValueError("boom")

    summary = tracker.summary()
    assert summary["tool_selection"]["count"] == 1


@pytest.mark.asyncio
async def test_async_span_records_a_duration():
    tracker = LatencyTracker()
    async with tracker.aspan("planner"):
        pass

    summary = tracker.summary()
    assert summary["planner"]["count"] == 1


def test_record_adds_directly_to_a_bucket():
    tracker = LatencyTracker()
    tracker.record("intent_detection", 1.5)
    tracker.record("intent_detection", 2.5)

    summary = tracker.summary()
    assert summary["intent_detection"]["count"] == 2


def test_reset_clears_everything():
    tracker = LatencyTracker()
    tracker.record("time_to_first_action", 5.0)
    tracker.reset()
    assert tracker.summary() == {}


def test_summary_omits_unrecorded_spans():
    tracker = LatencyTracker()
    tracker.record("time_to_verified_result", 3.0)
    summary = tracker.summary()
    assert set(summary.keys()) == {"time_to_verified_result"}


# ---- percentile maths --------------------------------------------------------

def test_percentiles_over_known_distribution():
    tracker = LatencyTracker()
    # 1..100ms, evenly spaced - percentiles should land close to their rank.
    for value in range(1, 101):
        tracker.record("planner", float(value))

    stats = tracker.summary()["planner"]
    assert stats["count"] == 100
    assert 49 <= stats["p50"] <= 51
    assert 94 <= stats["p95"] <= 96
    assert stats["max"] == 100.0
    assert abs(stats["mean"] - 50.5) < 0.5


def test_single_sample_percentiles_equal_the_sample():
    tracker = LatencyTracker()
    tracker.record("planner", 42.0)
    stats = tracker.summary()["planner"]
    assert stats["p50"] == 42.0
    assert stats["p95"] == 42.0
    assert stats["mean"] == 42.0
    assert stats["max"] == 42.0


def test_p95_is_never_less_than_p50():
    tracker = LatencyTracker()
    for value in [1, 5, 5, 5, 10, 10, 50, 100, 100, 200]:
        tracker.record("tool_selection", float(value))
    stats = tracker.summary()["tool_selection"]
    assert stats["p95"] >= stats["p50"]


# ---- thread safety ------------------------------------------------------------

def test_concurrent_recording_is_not_lost():
    tracker = LatencyTracker()
    per_thread = 200
    thread_count = 8

    def worker():
        for _ in range(per_thread):
            tracker.record("first_response", 1.0)

    threads = [threading.Thread(target=worker) for _ in range(thread_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert tracker.summary()["first_response"]["count"] == per_thread * thread_count


def test_concurrent_spans_do_not_corrupt_other_buckets():
    tracker = LatencyTracker()

    def worker(name: str):
        for _ in range(50):
            with tracker.span(name):
                pass

    names = ["intent_detection", "tool_selection", "planner", "first_response"]
    threads = [threading.Thread(target=worker, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    summary = tracker.summary()
    for name in names:
        assert summary[name]["count"] == 50


# ---- benchmark comparison -----------------------------------------------------

def test_benchmark_compare_reports_negative_delta_for_a_speedup():
    before = {"first_response": {"p50": 100.0, "p95": 150.0, "mean": 110.0, "max": 200.0}}
    after = {"first_response": {"p50": 20.0, "p95": 30.0, "mean": 22.0, "max": 40.0}}

    table = Benchmark.compare(before, after)
    row = table["first_response"]

    assert row["before_p50"] == 100.0
    assert row["after_p50"] == 20.0
    assert row["delta_p50"] == -80.0
    assert row["delta_p50_pct"] == pytest.approx(-80.0)


def test_benchmark_compare_handles_span_missing_on_one_side():
    before = {}
    after = {"planner": {"p50": 5.0, "p95": 6.0, "mean": 5.5, "max": 7.0}}

    table = Benchmark.compare(before, after)
    row = table["planner"]

    assert row["after_p50"] == 5.0
    import math
    assert math.isnan(row["before_p50"])
    assert math.isnan(row["delta_p50"])


def test_benchmark_compare_covers_union_of_span_names():
    before = {"a": {"p50": 1.0, "p95": 1.0, "mean": 1.0, "max": 1.0}}
    after = {"b": {"p50": 2.0, "p95": 2.0, "mean": 2.0, "max": 2.0}}

    table = Benchmark.compare(before, after)
    assert set(table.keys()) == {"a", "b"}


def test_benchmark_from_real_tracker_summaries():
    before_tracker = LatencyTracker()
    for _ in range(5):
        before_tracker.record("time_to_first_action", 500.0)

    after_tracker = LatencyTracker()
    for _ in range(5):
        after_tracker.record("time_to_first_action", 5.0)

    table = Benchmark.compare(before_tracker.summary(), after_tracker.summary())
    row = table["time_to_first_action"]
    assert row["delta_mean"] < 0
    assert row["delta_mean_pct"] == pytest.approx(-99.0, abs=0.5)
