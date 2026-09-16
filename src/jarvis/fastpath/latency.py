"""Latency instrumentation for measuring what the fast path actually saves.

A fast path is only worth the code if it measurably shortens the trip from
request to result. This module is the stopwatch: `LatencyTracker` records how
long named spans take (thread-safe, since tool execution and routing can
happen off the main thread), and `Benchmark` turns two recorded runs into a
before/after table so the payoff is a number, not a feeling.

Deliberately not a metrics backend: counters and durations held in memory,
summarised on request. `jarvis.metrics.Metrics` already plays that role for
task/tool/verification counters; this is narrower and specific to the
handful of spans the fast-path report cares about.

Note on placement: this lives under `jarvis.fastpath` rather than
`jarvis.metrics` - `src/jarvis/metrics.py` already exists as a module (the
`Metrics` class used by `jarvis.tasks.action_engine`), and turning it into a
`jarvis/metrics/` package would silently shadow that module for every
existing importer. Keeping latency tracking inside the fastpath package it
was built for avoids that collision entirely.
"""

from __future__ import annotations

import logging
import statistics
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncIterator, Dict, Iterator, List

logger = logging.getLogger("jarvis.fastpath")

#: Canonical span names for the fast-path latency report. Not enforced by
#: `span`/`record` - any name is accepted - but these are what a caller
#: wiring up the report is expected to use.
FIRST_RESPONSE = "first_response"
INTENT_DETECTION = "intent_detection"
TOOL_SELECTION = "tool_selection"
PLANNER = "planner"
TIME_TO_FIRST_ACTION = "time_to_first_action"
TIME_TO_VERIFIED_RESULT = "time_to_verified_result"


class LatencyTracker:
    """Records span durations under named buckets and reports percentiles."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: Dict[str, List[float]] = {}

    def record(self, name: str, ms: float) -> None:
        """Add one observed duration, in milliseconds, to `name`'s bucket."""
        with self._lock:
            self._spans.setdefault(name, []).append(float(ms))

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        """Time a synchronous block and record it under `name`."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - start) * 1000.0)

    @asynccontextmanager
    async def aspan(self, name: str) -> AsyncIterator[None]:
        """Async counterpart to `span`, for coroutines doing the timed work."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - start) * 1000.0)

    def summary(self) -> Dict[str, Dict[str, float]]:
        """count/p50/p95/mean/max per span name, over what has been recorded."""
        with self._lock:
            snapshot = {name: list(values) for name, values in self._spans.items()}

        report: Dict[str, Dict[str, float]] = {}
        for name, values in snapshot.items():
            if not values:
                continue
            ordered = sorted(values)
            report[name] = {
                "count": float(len(ordered)),
                "p50": _percentile(ordered, 50),
                "p95": _percentile(ordered, 95),
                "mean": statistics.fmean(ordered),
                "max": ordered[-1],
            }
        return report

    def reset(self) -> None:
        """Discard everything recorded so far."""
        with self._lock:
            self._spans.clear()


def _percentile(ordered: List[float], pct: float) -> float:
    """Linear-interpolated percentile over an already-sorted list."""
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]

    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


#: Metrics compared for each span. Missing on one side becomes NaN so a
#: printer can render "n/a" instead of the comparison silently vanishing.
_COMPARED_METRICS = ("p50", "p95", "mean", "max")


class Benchmark:
    """Turns two `LatencyTracker.summary()` results into a before/after table."""

    @staticmethod
    def compare(
        before: Dict[str, Dict[str, float]], after: Dict[str, Dict[str, float]]
    ) -> Dict[str, Dict[str, float]]:
        """Per-span, per-metric delta table: before, after, delta, delta_pct."""
        table: Dict[str, Dict[str, float]] = {}

        for name in sorted(set(before) | set(after)):
            before_row = before.get(name, {})
            after_row = after.get(name, {})
            row: Dict[str, float] = {}

            for metric in _COMPARED_METRICS:
                before_value = before_row.get(metric)
                after_value = after_row.get(metric)
                row[f"before_{metric}"] = (
                    before_value if before_value is not None else float("nan")
                )
                row[f"after_{metric}"] = (
                    after_value if after_value is not None else float("nan")
                )
                if before_value is not None and after_value is not None:
                    delta = after_value - before_value
                    row[f"delta_{metric}"] = delta
                    row[f"delta_{metric}_pct"] = (
                        (delta / before_value * 100.0) if before_value else float("nan")
                    )
                else:
                    row[f"delta_{metric}"] = float("nan")
                    row[f"delta_{metric}_pct"] = float("nan")

            table[name] = row

        return table
