"""A small evidence-backed relationship layer over the existing memory.

Semantic memory answers "what do I know about X". It cannot answer "which
files does this project produce" or "which workflow triggers that tool",
because those are edges, not documents. This is that edge layer and nothing
more - it does not store text, does not embed anything, and does not replace
`memory.store`. Every edge needs evidence to exist; see `knowledge.py`.
"""

from __future__ import annotations

from .knowledge import (
    Edge,
    EntityType,
    KnowledgeGraph,
    Node,
    Relation,
)
from .people import Person, PersonRegistry, Resolution, Status

__all__ = [
    "Edge",
    "EntityType",
    "KnowledgeGraph",
    "Node",
    "Relation",
    "Person",
    "PersonRegistry",
    "Resolution",
    "Status",
]
