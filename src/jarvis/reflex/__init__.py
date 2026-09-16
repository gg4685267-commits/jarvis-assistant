"""Tier 1: the local reflex arc.

A small feedforward net over a fixed state vector, guessing which tool is
about to be wanted so something slow can start early. It predicts and it
warms; it does not execute. See `engine.py` for why that boundary is
structural rather than a rule.

`vector`  the fixed input layout
`net`     the 3-layer torch model (torch imported lazily)
`peer`    shared state with a collaborating instance, and its transport
`prefix`  keeping the prompt prefix byte-identical so KV caching can hit
`stream`  routing a transcript as it arrives, committing before it ends
`engine`  observe -> predict -> warm -> confirm
"""

from __future__ import annotations

from .engine import ReflexEngine, ReflexStats, Warmer
from .peer import (
    LoopbackTransport,
    NullTransport,
    PeerBus,
    PeerState,
    PeerTransport,
)
from .prefix import PrefixCache, PrefixReport, fingerprint
from .stream import (
    SPECULATABLE,
    Commit,
    Warm,
    StreamingRouter,
    StreamReport,
    stream_words,
)
from .vector import LABELS, LAYOUT, VECTOR_SIZE, ReflexState

__all__ = [
    "ReflexEngine",
    "ReflexStats",
    "Warmer",
    "ReflexState",
    "LAYOUT",
    "LABELS",
    "VECTOR_SIZE",
    "PeerBus",
    "PeerState",
    "PeerTransport",
    "LoopbackTransport",
    "NullTransport",
    "PrefixCache",
    "PrefixReport",
    "fingerprint",
    "StreamingRouter",
    "StreamReport",
    "Commit",
    "Warm",
    "SPECULATABLE",
    "stream_words",
]
