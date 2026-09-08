"""Embedding backends for semantic recall.

Two tiers, chosen at runtime:

1. **Cloud** - a real embedding model when an API key is present. Best quality.
2. **Hashed bag-of-words** - a deterministic local fallback that needs no
   network, no model download, and no extra dependency.

The fallback is not pretending to be a neural embedding. It is a normalized
hashed term-frequency vector, so cosine similarity behaves like a smarter TF
match: word order is ignored, but shared vocabulary scores highly and unrelated
text scores near zero. That is a large improvement on substring matching and it
never fails to be available, which matters more here than the last few points
of recall quality.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

logger = logging.getLogger("jarvis.memory.embeddings")

#: Dimensionality of the local fallback vector.
LOCAL_DIMENSIONS = 512

_TOKEN = re.compile(r"[a-z0-9_]+")

#: Words carrying no retrieval signal.
STOPWORDS = frozenset(
    """a an the and or but if then than that this these those is are was were be been
    being do does did doing to of in on at by for with from as it its i you he she we
    they my your our their me him her them what which who whom when where why how""".split()
)


def tokenize(text: str) -> List[str]:
    return [
        token
        for token in _TOKEN.findall((text or "").lower())
        if token not in STOPWORDS and len(token) > 1
    ]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity. Returns 0.0 for empty or mismatched vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class Embedder(ABC):
    """Turns text into a vector."""

    name: str = ""
    dimensions: int = 0
    #: True when no network call is involved
    local: bool = True

    @abstractmethod
    async def embed(self, text: str) -> List[float]:
        """Vector for one piece of text."""

    async def embed_many(self, texts: Sequence[str]) -> List[List[float]]:
        return [await self.embed(t) for t in texts]


class HashingEmbedder(Embedder):
    """Deterministic local fallback. Always available."""

    name = "hashing"
    dimensions = LOCAL_DIMENSIONS
    local = True

    def __init__(self, dimensions: int = LOCAL_DIMENSIONS):
        self.dimensions = dimensions

    def _vector(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        tokens = tokenize(text)
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest, "big") % self.dimensions
            # Sign keeps unrelated collisions from always adding constructively.
            sign = 1.0 if digest[0] & 1 else -1.0
            vector[index] += sign

        # Sublinear scaling, then L2 normalize so cosine is a fair comparison.
        vector = [
            math.copysign(math.log1p(abs(v)), v) if v else 0.0 for v in vector
        ]
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    async def embed(self, text: str) -> List[float]:
        return self._vector(text)


class OpenAIEmbedder(Embedder):
    """Real embeddings when a key is configured."""

    name = "openai"
    dimensions = 1536
    local = False

    def __init__(
        self, api_key: Optional[str] = None, model: str = "text-embedding-3-small"
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model = model
        self._client = None

    def available(self) -> bool:
        return bool(self.api_key) and self.api_key.startswith("sk-")

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client

    async def embed(self, text: str) -> List[float]:
        response = await self._get_client().embeddings.create(
            model=self.model, input=text or " "
        )
        return list(response.data[0].embedding)


def build_embedder(prefer_cloud: bool = True) -> Embedder:
    """The best embedder that can actually run here.

    Falls back rather than failing: memory that degrades is far better than
    memory that raises on startup because no API key is set.
    """
    if prefer_cloud:
        candidate = OpenAIEmbedder()
        if candidate.available():
            logger.info("Semantic memory using OpenAI embeddings")
            return candidate

    logger.info("Semantic memory using the local hashing fallback")
    return HashingEmbedder()
