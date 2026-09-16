"""Deterministic fast path: answer common commands without calling the LLM.

`intents` classifies a request with regex/keyword matching alone. `router`
decides, from that classification, which of five tiers should handle the
request - `DIRECT` execution being the one that never touches the model.
`latency` instruments the win: span timing and a before/after comparison so
the fast path's payoff is a measured number rather than an assumption.
"""

from __future__ import annotations

from .intents import Intent, IntentClassifier, IntentMatch
from .latency import Benchmark, LatencyTracker
from .router import FastPathRouter, RouteDecision, Tier

__all__ = [
    "Intent",
    "IntentClassifier",
    "IntentMatch",
    "Tier",
    "RouteDecision",
    "FastPathRouter",
    "LatencyTracker",
    "Benchmark",
]
