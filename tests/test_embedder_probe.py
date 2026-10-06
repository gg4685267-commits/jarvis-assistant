"""The embedder probe: cached, skippable, and honest about which it picked.

`build_embedder()` runs once per `MemoryStore`. Each run used to open a
socket to a port nothing listens on, costing 1.5 s per address family - so
3.0 s per store on a dual-stack machine, paid again for every store in the
process. These tests pin the three properties that fix it without changing
which embedder gets chosen when one is actually running.
"""

from __future__ import annotations

import os

import pytest

from jarvis.memory import embeddings
from jarvis.memory.embeddings import (
    HashingEmbedder,
    LMStudioEmbedder,
    OpenAIEmbedder,
    build_embedder,
    offline,
)


@pytest.fixture(autouse=True)
def clean_probe_cache():
    embeddings._PROBED.clear()
    yield
    embeddings._PROBED.clear()


def test_offline_is_on_for_the_suite():
    """conftest sets it, so no test opens a socket by accident."""
    assert offline() is True


def test_offline_skips_the_probe_entirely(monkeypatch):
    probed = []
    monkeypatch.setattr(
        LMStudioEmbedder, "available",
        lambda self: probed.append("lmstudio") or True,
    )

    embedder = build_embedder()

    assert probed == []
    assert isinstance(embedder, HashingEmbedder)


def test_the_probe_runs_once_per_process(monkeypatch):
    monkeypatch.delenv(embeddings.OFFLINE_ENV, raising=False)
    calls = []
    # Patched on LMStudioEmbedder, so OllamaEmbedder (a subclass) records too:
    # each local server is probed once, however many stores are built.
    monkeypatch.setattr(
        LMStudioEmbedder, "available",
        lambda self: calls.append(type(self).__name__) or False,
    )
    monkeypatch.setattr(OpenAIEmbedder, "available", lambda self: False)

    for _ in range(5):
        build_embedder()

    assert sorted(calls) == ["LMStudioEmbedder", "OllamaEmbedder"], "a dead port was probed more than once"


def test_refresh_re_probes_after_a_server_starts(monkeypatch):
    monkeypatch.delenv(embeddings.OFFLINE_ENV, raising=False)
    monkeypatch.setattr(OpenAIEmbedder, "available", lambda self: False)
    monkeypatch.setattr(LMStudioEmbedder, "available", lambda self: False)
    assert isinstance(build_embedder(), HashingEmbedder)

    def now_up(self):
        self.model = "nomic-embed-text"
        return True

    monkeypatch.setattr(LMStudioEmbedder, "available", now_up)

    assert isinstance(build_embedder(), HashingEmbedder)          # still cached
    assert isinstance(build_embedder(refresh=True), LMStudioEmbedder)


def test_the_resolved_model_survives_the_cache(monkeypatch):
    """The probe is what discovers WHICH served model embeds.

    Rebuilding the embedder from a cached verdict must carry that model
    across, or every store after the first points at no model at all.
    """
    monkeypatch.delenv(embeddings.OFFLINE_ENV, raising=False)

    def available(self):
        self.model = "nomic-embed-text"
        return True

    monkeypatch.setattr(LMStudioEmbedder, "available", available)

    first = build_embedder()
    second = build_embedder()

    assert first.model == "nomic-embed-text"
    assert second.model == "nomic-embed-text"
    assert first is not second, "a shared client would leak state between stores"


def test_memory_store_construction_does_not_probe(tmp_path, monkeypatch):
    """The regression this whole change exists for."""
    from jarvis.memory.store import MemoryStore

    monkeypatch.setattr(
        LMStudioEmbedder, "available",
        lambda self: pytest.fail("MemoryStore probed the network"),
    )

    store = MemoryStore(db_path=str(tmp_path / "memory.db"))

    assert isinstance(store.embedder, HashingEmbedder)


def test_ollama_is_used_when_it_is_the_only_local_server(monkeypatch):
    from jarvis.memory.embeddings import OllamaEmbedder

    monkeypatch.delenv(embeddings.OFFLINE_ENV, raising=False)
    monkeypatch.setattr(OpenAIEmbedder, "available", lambda self: False)

    def available(self):
        if isinstance(self, OllamaEmbedder):
            self.model = "nomic-embed-text:latest"
            return True
        return False

    monkeypatch.setattr(LMStudioEmbedder, "available", available)
    chosen = build_embedder(refresh=True)
    assert isinstance(chosen, OllamaEmbedder)
    assert chosen.model == "nomic-embed-text:latest"
    assert "localhost" not in chosen.base_url  # +2.1 s per request on this laptop
