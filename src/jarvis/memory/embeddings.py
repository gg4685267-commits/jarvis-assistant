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


class LMStudioEmbedder(Embedder):
    """Local embedding model served by LM Studio. Free, private, no key."""

    name = "lmstudio"
    dimensions = 768
    local = True

    def __init__(self, base_url: str = "http://127.0.0.1:1234/v1", model: str = ""):
        self.base_url, self.model, self._client = base_url, model, None

    def available(self) -> bool:
        """True only if the server is up AND actually serves an embedding model."""
        try:
            import urllib.request

            with urllib.request.urlopen(f"{self.base_url}/models", timeout=1.5) as response:
                import json as _json

                served = [m["id"] for m in _json.loads(response.read())["data"]]
        except Exception as e:
            logger.debug(f"LM Studio embeddings unreachable: {e}")
            return False

        self.model = self.model or next(
            (m for m in served if "embed" in m.lower()), ""
        )
        return bool(self.model)

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key="not-needed", base_url=self.base_url)
        return self._client

    async def embed(self, text: str) -> List[float]:
        response = await self._get_client().embeddings.create(
            model=self.model, input=text or " "
        )
        vector = list(response.data[0].embedding)
        self.dimensions = len(vector)
        return vector


class OllamaEmbedder(LMStudioEmbedder):
    """Local embedding model served by Ollama (nomic-embed-text on this laptop).

    Same OpenAI-compatible endpoint as LM Studio, on Ollama's port. Measured
    2026-10-06: 768-d, ~50-80 ms warm; "mom's whatsapp name" vs "what is mom
    called on whatsapp" 0.83, against an unrelated sentence 0.31. The URL is
    127.0.0.1, never "localhost": on this machine "localhost" adds 2.1 s to
    every request (IPv6 tried first).
    """

    name = "ollama"

    def __init__(self, base_url: str = "", model: str = ""):
        base_url = base_url or os.environ.get("JARVIS_OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
        super().__init__(base_url=base_url, model=model)


#: Environment switch for contexts that must not touch the network at all -
#: the test suite sets it. Not a performance flag: it is the difference
#: between "no embedding server was found" and "no one was asked".
OFFLINE_ENV = "JARVIS_OFFLINE"

#: What the last probe concluded, per `prefer_cloud` setting. A machine that
#: had no embedding server 200 ms ago still has none, and `build_embedder`
#: runs once per `MemoryStore` - so without this the same dead port is probed
#: again for every store built in the process.
_PROBED: dict = {}


def offline() -> bool:
    """Whether this process is forbidden from probing the network."""
    return os.environ.get(OFFLINE_ENV, "").strip().lower() in {"1", "true", "yes"}


def _probe(prefer_cloud: bool) -> tuple:
    """Which embedder wins here, and the model its probe resolved.

    The model travels with the verdict because `LMStudioEmbedder.available()`
    is what discovers *which* served model is an embedding model - rebuilding
    the embedder without it would produce one pointing at no model at all.
    """
    if offline():
        return HashingEmbedder.name, ""

    candidates = [LMStudioEmbedder(), OllamaEmbedder(), OpenAIEmbedder()]
    for candidate in reversed(candidates) if prefer_cloud else candidates:
        if candidate.available():
            return candidate.name, getattr(candidate, "model", "")
    return HashingEmbedder.name, ""


def build_embedder(prefer_cloud: bool = False, *, refresh: bool = False) -> Embedder:
    """The best embedder that can actually run here.

    Order is local-first: a local model costs nothing and keeps memory content
    on this machine, which matters more for a personal assistant than the last
    few points of recall quality. Falls back rather than failing, because
    memory that degrades beats memory that raises on startup.

    The *probe* is cached for the life of the process; the embedder itself is
    built fresh each time, so no client or mutable dimension count is shared
    between stores. Pass `refresh=True` after starting a server to re-probe.

    Why this matters beyond startup: `urlopen(..., timeout=1.5)` against
    `localhost` with nothing listening costs 1.5 s *per address family*, so a
    dual-stack machine waits 3.0 s - and paid that on every MemoryStore built.
    """
    if refresh:
        _PROBED.pop(prefer_cloud, None)

    if prefer_cloud not in _PROBED:
        _PROBED[prefer_cloud] = _probe(prefer_cloud)
        logger.info(f"Semantic memory using {_PROBED[prefer_cloud][0]} embeddings")

    chosen, model = _PROBED[prefer_cloud]
    if chosen == LMStudioEmbedder.name:
        return LMStudioEmbedder(model=model)
    if chosen == OllamaEmbedder.name:
        return OllamaEmbedder(model=model)
    if chosen == OpenAIEmbedder.name:
        return OpenAIEmbedder(model=model) if model else OpenAIEmbedder()
    return HashingEmbedder()
