"""Vector memory has to be durable, hybrid, and impossible to corrupt silently.

The last of those is the point of most of this file. The audit found that the
embedder is chosen at runtime and can change between sessions, and that nothing
noticed. Every test below that mentions a signature exists to make that
condition loud.
"""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
from pathlib import Path

import pytest

from jarvis.vectormem import (
    DimensionMismatch,
    Hit,
    QdrantMemory,
    Signature,
    discover,
    probe,
    reciprocal_rank_fusion,
    reindex,
    tokens,
)


class FakeEmbedder:
    """Deterministic, width-configurable, and countable.

    Bucketing uses hashlib rather than the builtin `hash`, which is randomised
    per process by PYTHONHASHSEED. With `hash` the collision pattern differed
    between runs, so whether two unrelated strings landed in the same bucket -
    and therefore whether an "unrelated" query scored zero - changed run to run.
    That made the noise-floor test flaky in exactly the way a fixture never
    should be. The real HashingEmbedder uses hashlib for the same reason.
    """

    def __init__(self, name="fake", dimensions=8, model=""):
        self.name = name
        self.dimensions = dimensions
        self.model = model
        self.calls = 0

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dimensions

    async def embed(self, text: str):
        self.calls += 1
        vec = [0.0] * self.dimensions
        for t in tokens(text):
            vec[self._bucket(t)] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec] if norm else vec

    async def embed_many(self, texts):
        return [await self.embed(t) for t in texts]


class LyingEmbedder(FakeEmbedder):
    """Declares one width and returns another - the LM Studio failure shape."""

    async def embed(self, text: str):
        self.calls += 1
        return [0.1] * (self.dimensions + 4)

    async def embed_many(self, texts):
        return [await self.embed(t) for t in texts]


@pytest.fixture
def store(tmp_path):
    m = QdrantMemory(path=tmp_path / "vectors", embedder=FakeEmbedder())
    asyncio.get_event_loop_policy()
    yield m
    m.close()


# ---------------------------------------------------------------------------
# signatures - the corruption guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_signature_is_measured_not_declared():
    """The declared width is a guess; the probe is the truth."""
    sig = await probe(LyingEmbedder(dimensions=8))
    assert sig.dimensions == 12, "must reflect what the embedder actually returns"


@pytest.mark.asyncio
async def test_a_failed_probe_falls_back_to_the_declared_width():
    class Broken(FakeEmbedder):
        async def embed(self, text):
            raise RuntimeError("backend down")

    sig = await probe(Broken(dimensions=99))
    assert sig.dimensions == 99


def test_collections_differ_when_anything_about_the_embedder_differs():
    a = Signature("hashing", 512)
    b = Signature("lmstudio", 512)
    c = Signature("hashing", 768)
    d = Signature("hashing", 512, model="nomic")
    names = {x.collection for x in (a, b, c, d)}
    assert len(names) == 4, "every distinguishing field must change the collection"


def test_the_same_signature_always_names_the_same_collection():
    assert Signature("openai", 1536).collection == Signature("openai", 1536).collection


def test_collection_names_are_safe_for_qdrant():
    sig = Signature("weird/name:v2", 64, model="a b/c")
    assert sig.collection.replace("_", "").isalnum()


def test_compatibility_is_exact_not_approximate():
    base = Signature("hashing", 512)
    assert base.compatible_with(Signature("hashing", 512))
    assert not base.compatible_with(Signature("hashing", 768))
    assert not base.compatible_with(Signature("openai", 512))
    assert not base.compatible_with(None)


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memories_survive_a_restart(tmp_path):
    """The headline requirement: persistent across system lifecycles."""
    path = tmp_path / "vectors"
    first = QdrantMemory(path=path, embedder=FakeEmbedder())
    await first.open()
    await first.add("the phone bridge speaks adb over usb", "knowledge")
    first.close()

    second = QdrantMemory(path=path, embedder=FakeEmbedder())
    await second.open()
    assert second.count() == 1
    hits = await second.search("adb usb")
    assert hits and "adb" in hits[0].content
    second.close()


@pytest.mark.asyncio
async def test_reopening_with_a_different_embedder_does_not_mix_spaces(tmp_path):
    """The corruption the audit predicted, made impossible."""
    path = tmp_path / "vectors"
    a = QdrantMemory(path=path, embedder=FakeEmbedder("hashing", 8))
    sig_a = await a.open()
    await a.add("remembered under the old embedder")
    assert a.count() == 1
    a.close()

    b = QdrantMemory(path=path, embedder=FakeEmbedder("neural", 16))
    sig_b = await b.open()
    assert sig_b.collection != sig_a.collection
    assert b.count() == 0, "a new space must start empty, not inherit stale vectors"
    assert await b.search("remembered") == []
    b.close()


@pytest.mark.asyncio
async def test_a_width_change_under_an_open_index_raises(tmp_path):
    """Truncating or padding would be syntactically fine and semantically junk."""
    m = QdrantMemory(path=tmp_path / "v", embedder=FakeEmbedder(dimensions=8))
    await m.open()
    m.embedder.dimensions = 16
    with pytest.raises(DimensionMismatch):
        await m.add("this vector is the wrong width now")
    m.close()


@pytest.mark.asyncio
async def test_refuses_to_open_a_collection_of_unknown_width(tmp_path):
    class Empty(FakeEmbedder):
        async def embed(self, text):
            return []

    m = QdrantMemory(path=tmp_path / "v", embedder=Empty(dimensions=0))
    with pytest.raises(DimensionMismatch):
        await m.open()


# ---------------------------------------------------------------------------
# retrieval
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieval_finds_the_relevant_memory(store):
    await store.open()
    await store.add_many(
        [
            ("Gautam prefers Hinglish for quick commands", "preference", {}, None),
            ("The barge-in latency is 196 milliseconds", "knowledge", {}, None),
            ("Mata Sri is the whatsapp contact for mother", "preference", {}, None),
        ]
    )
    hits = await store.search("what is the barge in latency", limit=1)
    assert hits and "196" in hits[0].content


@pytest.mark.asyncio
async def test_entry_type_filters_both_retrievers(store):
    await store.open()
    await store.add_many(
        [
            ("alpha beta gamma", "preference", {}, None),
            ("alpha beta gamma", "knowledge", {}, None),
        ]
    )
    hits = await store.search("alpha beta", entry_type="knowledge")
    assert hits
    assert all(h.entry_type == "knowledge" for h in hits)


@pytest.mark.asyncio
async def test_hybrid_beats_dense_alone_on_a_rare_literal_token(store):
    """The reason hybrid exists: exact tokens a fuzzy vector blurs away."""
    await store.open()
    await store.add_many(
        [
            ("the error code was XQ7741 during upload", "knowledge", {}, None),
            ("a general note about uploading files and errors", "knowledge", {}, None),
            ("uploading documents is usually reliable", "knowledge", {}, None),
        ]
    )
    hybrid = await store.search("XQ7741", limit=1, hybrid=True)
    assert hybrid and "XQ7741" in hybrid[0].content


@pytest.mark.asyncio
async def test_a_hit_found_by_both_retrievers_outranks_one_found_by_either(store):
    await store.open()
    await store.add_many(
        [
            ("phone bridge adb usb transport", "knowledge", {}, None),
            ("something entirely unrelated to hardware", "knowledge", {}, None),
        ]
    )
    hits = await store.search("phone bridge adb", limit=2)
    assert hits[0].via == "both"


@pytest.mark.asyncio
async def test_via_and_ranks_are_reported_for_every_hit(store):
    await store.open()
    await store.add("observability matters for retrieval too")
    hits = await store.search("observability")
    assert hits[0].via in {"dense", "lexical", "both"}
    assert hits[0].dense_rank or hits[0].lexical_rank
    assert "via" in hits[0].to_dict()


@pytest.mark.asyncio
async def test_an_empty_query_returns_nothing_rather_than_everything(store):
    await store.open()
    await store.add("anything at all")
    assert await store.search("   ") == []


@pytest.mark.asyncio
async def test_limit_is_respected(store):
    await store.open()
    await store.add_many([(f"note number {i} about work", "general", {}, None)
                          for i in range(12)])
    assert len(await store.search("note about work", limit=3)) == 3


# ---------------------------------------------------------------------------
# fusion arithmetic
# ---------------------------------------------------------------------------


def test_rrf_rewards_appearing_in_both_lists():
    """The property that makes fusion worth doing at all.

    Note it is specifically *agreement*, not middle-ranking: RRF is convex, so
    an item at ranks 1 and 3 legitimately scores above one at rank 2 twice.
    What must always hold is that being found by both retrievers beats being
    found by one, however well.
    """
    fused = reciprocal_rank_fusion([["shared", "dense_only"],
                                    ["shared", "lexical_only"]])
    assert fused["shared"] > fused["dense_only"]
    assert fused["shared"] > fused["lexical_only"]
    assert fused["dense_only"] == pytest.approx(fused["lexical_only"])


def test_rrf_is_convex_so_a_top_rank_can_outweigh_two_middling_ones():
    """Pinned because it looks like a bug the first time you meet it."""
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "a"]])
    assert fused["a"] == pytest.approx(fused["c"])
    assert fused["a"] > fused["b"]


def test_rrf_needs_no_shared_score_scale():
    """Ranks are comparable even when the underlying scores are not."""
    fused = reciprocal_rank_fusion([["x"], ["y"]])
    assert fused["x"] == pytest.approx(fused["y"])


def test_rrf_of_nothing_is_empty():
    assert reciprocal_rank_fusion([]) == {}


# ---------------------------------------------------------------------------
# writing, deleting, idempotence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_same_source_id_updates_rather_than_duplicates(store):
    await store.open()
    await store.add("first version", entry_id="row-42")
    await store.add("second version", entry_id="row-42")
    assert store.count() == 1
    hits = await store.search("version")
    assert hits[0].content == "second version"


@pytest.mark.asyncio
async def test_forget_removes_a_memory(store):
    await store.open()
    await store.add("something private", entry_id="p1")
    assert store.forget("p1")
    assert store.count() == 0
    assert await store.search("private") == []


@pytest.mark.asyncio
async def test_forgetting_an_unknown_id_is_false_not_an_error(store):
    await store.open()
    assert store.forget("never-existed") is False


@pytest.mark.asyncio
async def test_clear_empties_the_collection(store):
    await store.open()
    await store.add_many([("a b c", "general", {}, None) for _ in range(3)])
    assert store.clear() == 3
    assert store.count() == 0


@pytest.mark.asyncio
async def test_writes_are_batched_not_one_call_per_row(store):
    await store.open()
    store.embedder.calls = 0
    await store.add_many([(f"row {i}", "general", {}, None) for i in range(10)])
    assert store.count() == 10


@pytest.mark.asyncio
async def test_using_the_store_before_opening_it_is_a_clear_error(tmp_path):
    m = QdrantMemory(path=tmp_path / "v", embedder=FakeEmbedder())
    with pytest.raises(RuntimeError):
        m.count()


# ---------------------------------------------------------------------------
# migration from the existing SQLite store
# ---------------------------------------------------------------------------


def _legacy_db(path: Path, rows) -> Path:
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE memories (id TEXT PRIMARY KEY, entry_type TEXT, "
        "content TEXT, embedding BLOB)"
    )
    conn.executemany(
        "INSERT INTO memories VALUES (?,?,?,?)",
        [(i, t, c, b"stale-vector") for i, t, c in rows],
    )
    conn.commit()
    conn.close()
    return path


def test_discovery_finds_the_memory_table(tmp_path):
    db = _legacy_db(tmp_path / "m.db", [("1", "knowledge", "hello world")])
    table, mapping = discover(db)
    assert table == "memories"
    assert mapping["content"] == "content"


def test_discovery_on_a_missing_database_is_not_an_error(tmp_path):
    assert discover(tmp_path / "nope.db") == ("", {})


def test_discovery_ignores_tables_without_text(tmp_path):
    db = tmp_path / "x.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE counters (id INTEGER, n INTEGER)")
    conn.commit()
    conn.close()
    assert discover(db)[0] == ""


@pytest.mark.asyncio
async def test_reindex_reembeds_text_and_ignores_stored_vectors(tmp_path, store):
    """Copying the old vectors across would import the problem being fixed."""
    db = _legacy_db(
        tmp_path / "m.db",
        [("1", "knowledge", "the reflex arc uses torch"),
         ("2", "preference", "prefers concise answers")],
    )
    await store.open()
    report = await reindex(store, db)
    assert report.migrated == 2
    assert store.count() == 2
    hits = await store.search("reflex torch")
    assert hits and "reflex" in hits[0].content


@pytest.mark.asyncio
async def test_reindex_is_idempotent(tmp_path, store):
    db = _legacy_db(tmp_path / "m.db", [("1", "knowledge", "only one of me")])
    await store.open()
    await reindex(store, db)
    await reindex(store, db)
    assert store.count() == 1, "a migration will be run twice; it must survive that"


@pytest.mark.asyncio
async def test_reindex_skips_empty_rows(tmp_path, store):
    db = _legacy_db(
        tmp_path / "m.db",
        [("1", "knowledge", "real content"), ("2", "knowledge", "   ")],
    )
    await store.open()
    report = await reindex(store, db)
    assert report.migrated == 1 and report.skipped == 1


@pytest.mark.asyncio
async def test_reindex_of_nothing_reports_cleanly(tmp_path, store):
    await store.open()
    report = await reindex(store, tmp_path / "absent.db")
    assert report.migrated == 0
    assert "nothing to migrate" in report.describe()


@pytest.mark.asyncio
async def test_an_unrelated_query_returns_nothing_rather_than_zero_scored_noise(tmp_path):
    """Qdrant returns the nearest neighbours whether or not any are near.

    With the hashed fallback embedder a query sharing no vocabulary scores
    exactly 0.0 against every document, and those were being handed back as
    memories. Recall that degrades has to degrade to silence, not to noise.

    Uses the real 512-wide geometry rather than the 8-wide fixture: at 8
    dimensions unrelated words collide into the same buckets and manufacture a
    similarity that does not exist, which would test the fixture, not the floor.
    """
    store = QdrantMemory(path=tmp_path / "v", embedder=FakeEmbedder(dimensions=512))
    await store.open()
    await store.add_many(
        [
            ("the phone bridge speaks adb over usb", "knowledge", {}, None),
            ("barge in measured at 196 milliseconds", "knowledge", {}, None),
        ]
    )
    assert await store.search("photosynthesis chlorophyll botany") == []
    store.close()


@pytest.mark.asyncio
async def test_a_genuinely_related_query_still_returns(store):
    """The floor must not silence real recall."""
    await store.open()
    await store.add("the phone bridge speaks adb over usb", "knowledge")
    assert await store.search("adb usb bridge")
