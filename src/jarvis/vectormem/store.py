"""Persistent vector memory on embedded Qdrant, with hybrid retrieval.

Replaces a brute-force O(n) cosine scan written in Python - the audit measured
it as the retrieval foundation for a store already 872 KB and growing with no
bound - with a real ANN index that lives on disk and survives restarts.

Three decisions worth stating, because each one is a trap avoided:

**Embedded, not a server.** `QdrantClient(path=...)` runs in-process against a
local directory. A personal assistant that needs a database daemon running
before it can remember anything has traded one dependency for a worse one, and
the audit already found this machine cannot reliably start the services it
depends on.

**Hybrid retrieval by reciprocal rank fusion, not score addition.** A dense
cosine score and a lexical overlap score are not on comparable scales, and
adding or averaging them lets whichever one happens to be numerically larger
dominate. RRF fuses *ranks*, which are comparable by construction, so a
document both retrievers like beats one that either loves alone. This closes
the hybrid-retrieval gap the audit scored at zero, and it works with no model,
because the lexical half always runs.

**The collection is keyed to the embedder.** See `signature.py`. Switching
embedders yields an empty collection and an explicit re-index rather than
vectors silently scored against the wrong space.
"""

from __future__ import annotations

import logging
import math
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .signature import DimensionMismatch, Signature, probe

logger = logging.getLogger("jarvis.vectormem.store")

#: RRF's damping constant. 60 is the value from the original formulation and is
#: deliberately not tuned here: tuning it against this project's own queries,
#: with no evaluation set to tune against, would be fitting to noise.
RRF_K = 60

#: How many candidates each retriever contributes before fusion. Wider than the
#: final limit on purpose - fusion can only reorder what it is given.
FUSION_DEPTH = 50

#: Cosine below which a dense result is not a result.
#:
#: Qdrant returns the nearest neighbours whether or not any of them are near.
#: With the hashed fallback embedder, a query sharing no vocabulary with the
#: corpus scores exactly 0.0 against everything - and those zeroes were being
#: handed back as "memories", which reads as recall and is noise. The project
#: refuses to report an unverifiable action as success; reporting an unrelated
#: document as a memory is the same mistake in the retrieval layer.
#:
#: Set just above zero rather than at a tuned value: without an evaluation set
#: to tune against, anything higher would be a number invented to look rigorous.
MIN_DENSE_SCORE = 1e-6

_TOKEN = re.compile(r"[a-z0-9_]+")

_STOP = frozenset(
    """a an the and or but if then than that this these those is are was were be
    been being do does did doing to of in on at by for with from as it its i you
    he she we they my your our their me him her them what which who when where
    why how""".split()
)


def tokens(text: str) -> List[str]:
    return [
        t for t in _TOKEN.findall((text or "").lower())
        if t not in _STOP and len(t) > 1
    ]


@dataclass
class Hit:
    """One retrieved memory, with the provenance of how it was found."""

    id: str
    content: str
    entry_type: str = "general"
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    #: "dense", "lexical", or "both" - which retriever surfaced it.
    via: str = "dense"
    dense_rank: Optional[int] = None
    lexical_rank: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "entry_type": self.entry_type,
            "score": round(self.score, 5),
            "via": self.via,
            "dense_rank": self.dense_rank,
            "lexical_rank": self.lexical_rank,
            "metadata": self.metadata,
        }


def _stable_id(raw: str) -> str:
    """Qdrant ids must be a UUID or an int; project ids are arbitrary strings.

    Hashing into a UUID5 keeps the mapping deterministic, so re-indexing the
    same entry twice updates it rather than duplicating it.
    """
    try:
        return str(uuid.UUID(raw))
    except (ValueError, AttributeError, TypeError):
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"jarvis-memory:{raw}"))


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]], k: int = RRF_K
) -> Dict[str, float]:
    """Fuse ranked id lists. Higher is better.

    Operates on ranks alone, so a dense cosine of 0.83 and a lexical overlap of
    11.2 can be combined without pretending they share a scale.
    """
    fused: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, ident in enumerate(ranked, start=1):
            fused[ident] = fused.get(ident, 0.0) + 1.0 / (k + rank)
    return fused


class QdrantMemory:
    """Durable vector memory. Local directory, no server, survives restarts."""

    def __init__(
        self,
        path: str | Path = "./data/vectors",
        embedder=None,
        collection: Optional[str] = None,
    ) -> None:
        self.path = Path(path)
        self.embedder = embedder
        self._client = None
        self._signature: Optional[Signature] = None
        self._forced_collection = collection
        #: Mirror of stored text, so the lexical half of hybrid retrieval never
        #: needs a second database. Rebuilt from Qdrant on open.
        self._corpus: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}

    # ---- lifecycle ---------------------------------------------------------

    async def open(self) -> Signature:
        """Connect, establish the signature, and create the collection."""
        from qdrant_client import QdrantClient  # noqa: PLC0415 - optional dep
        from qdrant_client.models import Distance, VectorParams  # noqa: PLC0415

        if self.embedder is None:
            from ..memory.embeddings import build_embedder  # noqa: PLC0415

            self.embedder = build_embedder()

        self._signature = await probe(self.embedder)
        if self._signature.dimensions <= 0:
            raise DimensionMismatch(
                f"embedder {self._signature.embedder} reports no usable width; "
                "refusing to create a collection of unknown dimensionality"
            )

        self.path.mkdir(parents=True, exist_ok=True)
        self._client = QdrantClient(path=str(self.path))

        name = self.collection
        existing = {c.name for c in self._client.get_collections().collections}
        if name not in existing:
            self._client.create_collection(
                name,
                vectors_config=VectorParams(
                    size=self._signature.dimensions, distance=Distance.COSINE
                ),
            )
            logger.info(
                f"created vector collection {name} for {self._signature.describe()}"
            )
        self._rebuild_corpus()
        return self._signature

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception as e:  # noqa: BLE001 - closing must not raise
                logger.debug(f"qdrant close failed: {e}")
            self._client = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ---- identity ----------------------------------------------------------

    @property
    def signature(self) -> Optional[Signature]:
        return self._signature

    @property
    def collection(self) -> str:
        if self._forced_collection:
            return self._forced_collection
        if self._signature is None:
            raise RuntimeError("open() the store before using it")
        return self._signature.collection

    def _require(self):
        if self._client is None:
            raise RuntimeError("open() the store before using it")
        return self._client

    def _rebuild_corpus(self) -> None:
        """Load stored text for the lexical retriever."""
        client = self._require()
        self._corpus.clear()
        offset = None
        while True:
            points, offset = client.scroll(
                self.collection, limit=512, offset=offset, with_payload=True
            )
            for p in points:
                payload = p.payload or {}
                self._corpus[str(p.id)] = (
                    str(payload.get("content", "")),
                    str(payload.get("entry_type", "general")),
                    dict(payload.get("metadata") or {}),
                )
            if offset is None:
                break

    # ---- writing -----------------------------------------------------------

    async def add(
        self,
        content: str,
        entry_type: str = "general",
        metadata: Optional[Dict[str, Any]] = None,
        entry_id: Optional[str] = None,
    ) -> str:
        """Embed and persist one memory. Returns its stable id."""
        ids = await self.add_many(
            [(content, entry_type, metadata or {}, entry_id)]
        )
        return ids[0]

    async def add_many(
        self,
        items: Sequence[Tuple[str, str, Dict[str, Any], Optional[str]]],
        batch: int = 64,
    ) -> List[str]:
        """Embed and persist many memories. Batched, so a re-index is not N round trips."""
        from qdrant_client.models import PointStruct  # noqa: PLC0415

        client = self._require()
        assert self._signature is not None
        written: List[str] = []

        for start in range(0, len(items), batch):
            chunk = items[start : start + batch]
            texts = [c[0] for c in chunk]
            vectors = await self.embedder.embed_many(texts)

            points = []
            for (content, entry_type, metadata, entry_id), vector in zip(chunk, vectors):
                if len(vector) != self._signature.dimensions:
                    raise DimensionMismatch(
                        f"{self._signature.embedder} produced a {len(vector)}-wide "
                        f"vector for a {self._signature.dimensions}-wide collection; "
                        "the embedder changed under an existing index - re-index "
                        "rather than mixing spaces"
                    )
                raw = entry_id or str(uuid.uuid4())
                pid = _stable_id(raw)
                points.append(
                    PointStruct(
                        id=pid,
                        vector=list(vector),
                        payload={
                            "content": content,
                            "entry_type": entry_type,
                            "metadata": metadata,
                            "source_id": raw,
                        },
                    )
                )
                self._corpus[pid] = (content, entry_type, metadata)
                written.append(pid)

            client.upsert(self.collection, points=points)

        return written

    def forget(self, point_id: str) -> bool:
        """Delete one memory. Deletion controls are a privacy requirement."""
        client = self._require()
        pid = _stable_id(point_id)
        if pid not in self._corpus:
            return False
        client.delete(self.collection, points_selector=[pid])
        self._corpus.pop(pid, None)
        return True

    def clear(self) -> int:
        """Empty the collection entirely."""
        from qdrant_client.models import Distance, VectorParams  # noqa: PLC0415

        client = self._require()
        assert self._signature is not None
        n = len(self._corpus)
        client.delete_collection(self.collection)
        client.create_collection(
            self.collection,
            vectors_config=VectorParams(
                size=self._signature.dimensions, distance=Distance.COSINE
            ),
        )
        self._corpus.clear()
        return n

    def count(self) -> int:
        """How many memories are stored.

        Requires an open store rather than returning 0, because "empty" and
        "not connected" are different facts and a caller that cannot tell them
        apart will report an unopened store as a wiped one.
        """
        self._require()
        return len(self._corpus)

    # ---- retrieval ---------------------------------------------------------

    def _lexical(
        self, query: str, entry_type: Optional[str], depth: int
    ) -> List[Tuple[str, float]]:
        """Token-overlap ranking over the mirrored corpus.

        Deliberately simple and always available: the lexical half must work
        when no model does, because that is the state this machine is in.
        """
        q = set(tokens(query))
        if not q:
            return []
        scored: List[Tuple[str, float]] = []
        for pid, (content, etype, _) in self._corpus.items():
            if entry_type and etype != entry_type:
                continue
            d = set(tokens(content))
            if not d:
                continue
            overlap = len(q & d)
            if not overlap:
                continue
            # Jaccard-ish, with a mild length normalisation so a long document
            # does not win purely by containing more words.
            scored.append((pid, overlap / math.sqrt(len(d) + len(q))))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:depth]

    async def _dense(
        self, query: str, entry_type: Optional[str], depth: int
    ) -> List[Tuple[str, float]]:
        from qdrant_client.models import (  # noqa: PLC0415
            FieldCondition,
            Filter,
            MatchValue,
        )

        client = self._require()
        vector = await self.embedder.embed(query)
        assert self._signature is not None
        if len(vector) != self._signature.dimensions:
            raise DimensionMismatch(
                f"query vector is {len(vector)}-wide but the collection is "
                f"{self._signature.dimensions}-wide; the embedder changed - re-index"
            )
        flt = None
        if entry_type:
            flt = Filter(
                must=[
                    FieldCondition(
                        key="entry_type", match=MatchValue(value=entry_type)
                    )
                ]
            )
        result = client.query_points(
            self.collection, query=list(vector), limit=depth, query_filter=flt
        )
        # An unrelated neighbour is not a memory. See MIN_DENSE_SCORE.
        return [
            (str(p.id), float(p.score))
            for p in result.points
            if float(p.score) > MIN_DENSE_SCORE
        ]

    async def search(
        self,
        query: str,
        limit: int = 5,
        entry_type: Optional[str] = None,
        hybrid: bool = True,
        depth: int = FUSION_DEPTH,
    ) -> List[Hit]:
        """Retrieve by meaning, by words, or by both fused on rank."""
        if not query.strip():
            return []

        dense = await self._dense(query, entry_type, depth)
        lexical = self._lexical(query, entry_type, depth) if hybrid else []

        dense_rank = {pid: i + 1 for i, (pid, _) in enumerate(dense)}
        lexical_rank = {pid: i + 1 for i, (pid, _) in enumerate(lexical)}

        if hybrid and lexical:
            fused = reciprocal_rank_fusion(
                [[pid for pid, _ in dense], [pid for pid, _ in lexical]]
            )
        else:
            # Dense alone: keep the cosine score so the number stays meaningful.
            fused = {pid: score for pid, score in dense}

        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:limit]

        hits: List[Hit] = []
        for pid, score in ordered:
            content, etype, metadata = self._corpus.get(pid, ("", "general", {}))
            in_dense, in_lex = pid in dense_rank, pid in lexical_rank
            hits.append(
                Hit(
                    id=pid,
                    content=content,
                    entry_type=etype,
                    metadata=metadata,
                    score=score,
                    via=("both" if in_dense and in_lex
                         else "dense" if in_dense else "lexical"),
                    dense_rank=dense_rank.get(pid),
                    lexical_rank=lexical_rank.get(pid),
                )
            )
        return hits

    # ---- diagnostics -------------------------------------------------------

    def stats(self) -> dict:
        return {
            "path": str(self.path),
            "collection": self.collection if self._signature else None,
            "signature": self._signature.to_dict() if self._signature else None,
            "entries": len(self._corpus),
            "open": self._client is not None,
        }
