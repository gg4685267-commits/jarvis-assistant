"""Which embedder produced a vector, and why that has to be part of the index.

The audit found a latent data-corruption bug and this module is the fix for it.
`MemoryStore` picks an embedder at runtime - LM Studio if a server is up,
OpenAI if a key is set, a hashed bag-of-words otherwise - and writes the
resulting vectors into one undifferentiated store. Those vectors are not
interchangeable:

    hashing    512 dimensions, hashed term frequency
    lmstudio   768 (typically - see below)
    openai     1536, a real neural embedding

Start LM Studio tomorrow and every vector written today becomes unqueryable.
Not wrong-looking - *unqueryable*, or worse, silently scored against a space it
does not belong to. Nothing in the existing store notices.

So a collection is keyed by the signature of the embedder that filled it. A
changed embedder means a different collection, an empty result, and an explicit
re-index - three loud outcomes instead of one quiet wrong one.

**Dimensions are probed, never declared.** `LMStudioEmbedder.dimensions` is a
class attribute of 768 that the instance overwrites on its first real embed
(`embeddings.py:183`), because the actual width depends on whichever model the
user happens to have loaded. Trusting the attribute before an embed has
happened is how you create a 768-wide collection and then try to write 1024-wide
vectors into it. This module embeds a fixed probe string and measures.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("jarvis.vectormem.signature")

#: Embedded to measure a backend's true output width. Content is irrelevant;
#: stability is not - the same string must be used every time or the probe
#: itself becomes a source of variance.
PROBE_TEXT = "jarvis embedding dimension probe"

_SAFE = re.compile(r"[^a-z0-9_]+")


@dataclass(frozen=True)
class Signature:
    """Identity of the vector space a collection holds."""

    embedder: str
    dimensions: int
    #: Set when the backend names a specific model, so swapping models inside
    #: one backend also forces a re-index.
    model: str = ""

    @property
    def collection(self) -> str:
        """Deterministic, filesystem- and Qdrant-safe collection name."""
        stem = _SAFE.sub("_", f"{self.embedder}_{self.model}".lower()).strip("_")
        # A hash of the full identity keeps names short while staying unique
        # across models whose names collide after sanitising.
        digest = hashlib.sha1(
            f"{self.embedder}|{self.model}|{self.dimensions}".encode()
        ).hexdigest()[:8]
        return f"jarvis_{stem}_{self.dimensions}_{digest}"

    def compatible_with(self, other: Optional["Signature"]) -> bool:
        """Whether vectors from `other` may be queried against this space."""
        if other is None:
            return False
        return (
            self.embedder == other.embedder
            and self.dimensions == other.dimensions
            and self.model == other.model
        )

    def describe(self) -> str:
        model = f"/{self.model}" if self.model else ""
        return f"{self.embedder}{model} @ {self.dimensions}d"

    def to_dict(self) -> dict:
        return {
            "embedder": self.embedder,
            "dimensions": self.dimensions,
            "model": self.model,
            "collection": self.collection,
        }

    @staticmethod
    def from_dict(payload: dict) -> "Signature":
        return Signature(
            embedder=str(payload.get("embedder", "unknown")),
            dimensions=int(payload.get("dimensions", 0)),
            model=str(payload.get("model", "")),
        )


class DimensionMismatch(ValueError):
    """A vector was offered to a space of a different width.

    Raised rather than truncated or padded. Both of those "fixes" produce a
    vector that is syntactically acceptable and semantically meaningless, and a
    silently meaningless vector is the failure this whole module exists to
    prevent.
    """


async def probe(embedder) -> Signature:
    """Measure an embedder's real output width by using it.

    Falls back to the declared attribute only when the probe cannot run at all,
    and says so in the log - a declared width is a guess, and the caller should
    know when it is holding one.
    """
    name = getattr(embedder, "name", embedder.__class__.__name__.lower())
    model = str(getattr(embedder, "model", "") or "")
    try:
        vector = await embedder.embed(PROBE_TEXT)
        width = len(vector)
        if width == 0:
            raise ValueError("embedder returned an empty vector")
    except Exception as e:  # noqa: BLE001 - a failed probe degrades, never crashes
        declared = int(getattr(embedder, "dimensions", 0) or 0)
        logger.warning(
            f"could not probe {name}; falling back to the declared width "
            f"{declared} ({type(e).__name__}: {e})"
        )
        width = declared
    return Signature(embedder=name, dimensions=width, model=model)
