"""Persistent vector memory: embedded Qdrant, hybrid retrieval, safe re-indexing.

Replaces the O(n) Python cosine scan the audit found at the heart of recall with
an on-disk ANN index that survives restarts, and adds the lexical half of hybrid
retrieval that scored zero in the audit.

    from jarvis.vectormem import QdrantMemory

    mem = QdrantMemory(path="./data/vectors")
    await mem.open()                      # signature probed, collection ensured
    await mem.add("Gautam prefers Hinglish for quick commands", "preference")
    hits = await mem.search("what language should I use")

The collection is keyed to the embedder that filled it, so switching from the
hashed fallback to a real model yields an empty result and an explicit
`reindex()` rather than vectors silently scored against the wrong space.
"""

from __future__ import annotations

from .migrate import Migration, discover, reindex
from .signature import (
    PROBE_TEXT,
    DimensionMismatch,
    Signature,
    probe,
)
from .store import (
    FUSION_DEPTH,
    RRF_K,
    Hit,
    QdrantMemory,
    reciprocal_rank_fusion,
    tokens,
)

__all__ = [
    "QdrantMemory",
    "Hit",
    "RRF_K",
    "FUSION_DEPTH",
    "reciprocal_rank_fusion",
    "tokens",
    "Signature",
    "DimensionMismatch",
    "probe",
    "PROBE_TEXT",
    "reindex",
    "discover",
    "Migration",
]
