"""Tests for the jarvis.taste personal-taste layer.

Covers the confidence-model contract described in jarvis.taste.model
(single observations stay weak, repetition promotes, recency decays,
contradiction requires repetition), the observer's deduplication and
weighting, and the planner-facing context/provenance views.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from jarvis.taste.context import PreferenceContext, ProvenanceView
from jarvis.taste.model import Domain, PreferenceStatus, PreferenceStore
from jarvis.taste.observer import BehaviourObserver

T0 = datetime(2026, 1, 1, 12, 0, 0)


def make_store(tmp_path, half_life_days: float = 30.0) -> PreferenceStore:
    return PreferenceStore(db_path=str(tmp_path / "taste.db"), half_life_days=half_life_days)


# ---------------------------------------------------------------------------
# Confidence progression
# ---------------------------------------------------------------------------


def test_single_observation_is_weak(tmp_path):
    store = make_store(tmp_path)
    pref = store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)

    assert pref.status == PreferenceStatus.OBSERVATION
    assert pref.confidence <= 0.35
    assert 0.1 < pref.confidence < 0.3


def test_four_consistent_observations_reach_stable(tmp_path):
    store = make_store(tmp_path)
    statuses = []
    for _ in range(4):
        pref = store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)
        statuses.append(pref.status)

    assert statuses[0] == PreferenceStatus.OBSERVATION
    assert statuses[1] == PreferenceStatus.CANDIDATE
    assert statuses[2] == PreferenceStatus.CANDIDATE
    assert statuses[3] == PreferenceStatus.STABLE
    assert pref.confidence < 1.0

    # Confidence must climb monotonically with evidence at fixed recency.
    confidences = []
    store2 = PreferenceStore(db_path=str(tmp_path / "taste2.db"), half_life_days=30.0)
    for _ in range(4):
        p = store2.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)
        confidences.append(p.confidence)
    assert confidences == sorted(confidences)


def test_confidence_never_reaches_one(tmp_path):
    store = make_store(tmp_path)
    pref = None
    for _ in range(50):
        pref = store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)
    assert pref.confidence < 0.95


# ---------------------------------------------------------------------------
# Recency decay
# ---------------------------------------------------------------------------


def test_decay_lowers_confidence_over_simulated_time(tmp_path):
    store = make_store(tmp_path, half_life_days=30.0)
    for _ in range(4):
        store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)

    fresh = store.get("editor", now=T0)
    later = store.get("editor", now=T0 + timedelta(days=40))
    much_later = store.get("editor", now=T0 + timedelta(days=90))

    assert fresh.confidence > later.confidence > much_later.confidence
    # ~3 half-lives out, confidence should have collapsed toward stale.
    assert much_later.status == PreferenceStatus.STALE
    assert much_later.is_stale(T0 + timedelta(days=90))


# ---------------------------------------------------------------------------
# Contradiction
# ---------------------------------------------------------------------------


def test_single_contradiction_does_not_flip_stable(tmp_path):
    store = make_store(tmp_path)
    for _ in range(4):
        store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)

    # Even with heavy elapsed time (so vim is already decayed), a single
    # contradicting observation must not flip vim's status.
    store.observe(
        "editor", "emacs", Domain.TOOLS, source="inferred", at=T0 + timedelta(days=40)
    )

    vim = store.get("editor", now=T0 + timedelta(days=40))
    assert vim.value == "vim"
    assert vim.status != PreferenceStatus.CONTRADICTED


def test_four_repeated_contradicting_observations_flip(tmp_path):
    store = make_store(tmp_path)
    for _ in range(4):
        store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)

    later = T0 + timedelta(days=40)
    for i in range(4):
        store.observe(
            "editor", "emacs", Domain.TOOLS, source="inferred",
            at=later + timedelta(seconds=i),
        )

    winner = store.get("editor", now=later + timedelta(seconds=10))
    assert winner.value == "emacs"
    assert winner.status == PreferenceStatus.STABLE

    all_prefs = {p.value: p for p in store.all(now=later + timedelta(seconds=10))}
    assert all_prefs["vim"].status == PreferenceStatus.CONTRADICTED


# ---------------------------------------------------------------------------
# Explicit statements
# ---------------------------------------------------------------------------


def test_explicit_outranks_inference(tmp_path):
    store = make_store(tmp_path)
    observer = BehaviourObserver(store)

    inferred = observer.on_app_opened("Spotify", at=T0)
    explicit = observer.on_explicit_statement("music.player", "Spotify", at=T0)

    assert explicit.source == "explicit"
    assert explicit.confidence > inferred.confidence
    assert explicit.status in (PreferenceStatus.CANDIDATE, PreferenceStatus.STABLE)
    assert inferred.status == PreferenceStatus.OBSERVATION


# ---------------------------------------------------------------------------
# Burst deduplication
# ---------------------------------------------------------------------------


def test_burst_deduplication(tmp_path):
    store = make_store(tmp_path)
    observer = BehaviourObserver(store)

    results = [
        observer.on_app_opened("Terminal", at=T0 + timedelta(seconds=i))
        for i in (0, 1, 3, 5, 8)
    ]
    non_none = [r for r in results if r is not None]
    assert len(non_none) == 1

    pref = store.get("apps.opened", now=T0 + timedelta(seconds=8))
    assert pref.value == "Terminal"
    assert pref.evidence_count == 1.0

    # A firing well outside the burst window counts as new evidence.
    observer.on_app_opened("Terminal", at=T0 + timedelta(seconds=30))
    pref = store.get("apps.opened", now=T0 + timedelta(seconds=30))
    assert pref.evidence_count == 2.0


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_persistence_across_reopen(tmp_path):
    db_path = str(tmp_path / "taste.db")
    store = PreferenceStore(db_path=db_path)
    for _ in range(3):
        store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)

    reopened = PreferenceStore(db_path=db_path)
    pref = reopened.get("editor", now=T0)
    assert pref is not None
    assert pref.value == "vim"
    assert pref.evidence_count == 3.0
    assert pref.status == PreferenceStatus.CANDIDATE


# ---------------------------------------------------------------------------
# PreferenceContext
# ---------------------------------------------------------------------------


def test_for_request_empty_when_irrelevant(tmp_path):
    store = make_store(tmp_path)
    for _ in range(4):
        store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)
    ctx = PreferenceContext(store)

    result = ctx.for_request("book me a flight to Denver", now=T0)
    assert result == ""


def test_for_request_returns_only_relevant_lines(tmp_path):
    store = make_store(tmp_path)
    for _ in range(4):
        store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)
    for _ in range(4):
        store.observe("music.player", "Spotify", Domain.MUSIC, source="inferred", at=T0)
    ctx = PreferenceContext(store)

    result = ctx.for_request("open my editor please", now=T0)
    assert "vim" in result
    assert "Spotify" not in result


def test_for_request_skips_thin_observations(tmp_path):
    store = make_store(tmp_path)
    # A single, weak observation should not leak into planner context.
    store.observe("editor", "nano", Domain.TOOLS, source="inferred", at=T0)
    ctx = PreferenceContext(store)

    result = ctx.for_request("open my editor please", now=T0)
    assert result == ""


def test_rank_orders_by_preference(tmp_path):
    store = make_store(tmp_path)
    for _ in range(4):
        store.observe("search.engine", "duckduckgo", Domain.WEBSITES, source="inferred", at=T0)
    ctx = PreferenceContext(store)

    candidates = ["google", "duckduckgo", "bing"]
    ranked = ctx.rank(candidates, key=lambda c: c, domain=Domain.WEBSITES, now=T0)
    assert ranked[0] == "duckduckgo"


# ---------------------------------------------------------------------------
# ProvenanceView
# ---------------------------------------------------------------------------


def test_provenance_never_files_inference_under_known(tmp_path):
    store = make_store(tmp_path)
    # Thin observation.
    store.observe("food.cuisine", "thai", Domain.FOOD, source="inferred", at=T0)
    # Emerging pattern (CANDIDATE).
    for _ in range(2):
        store.observe("music.genre", "jazz", Domain.MUSIC, source="inferred", at=T0)
    # Settled, repeated deliberate choice (STABLE, source=choice).
    for _ in range(4):
        store.observe("search.engine", "duckduckgo", Domain.WEBSITES, source="choice", at=T0)
    # Explicit statement.
    store.observe("theme", "dark", Domain.VISUAL, source="explicit", at=T0)

    view = ProvenanceView(store)
    report = view.report(now=T0)

    assert set(report.keys()) == {
        "known", "observed", "inferred", "explicitly_preferred",
        "uncertain", "possibly_outdated",
    }

    known_values = {(d["subject"], d["value"]) for d in report["known"]}
    uncertain_values = {(d["subject"], d["value"]) for d in report["uncertain"]}
    inferred_values = {(d["subject"], d["value"]) for d in report["inferred"]}
    explicit_values = {(d["subject"], d["value"]) for d in report["explicitly_preferred"]}

    assert ("food.cuisine", "thai") in uncertain_values
    assert ("music.genre", "jazz") in inferred_values
    assert ("search.engine", "duckduckgo") in known_values
    assert ("theme", "dark") in explicit_values

    # The hard invariant: nothing thin or emerging is ever filed as known.
    all_known_subjects = {(d["subject"], d["value"]) for d in report["known"]}
    assert all_known_subjects.isdisjoint(uncertain_values)
    assert all_known_subjects.isdisjoint(inferred_values)
    for entry in report["known"]:
        assert entry["status"] == "stable"
    for entry in report["inferred"]:
        assert entry["status"] == "candidate"
    for entry in report["uncertain"]:
        assert entry["status"] == "observation"


def test_provenance_marks_stale_as_possibly_outdated(tmp_path):
    store = make_store(tmp_path, half_life_days=30.0)
    for _ in range(4):
        store.observe("editor", "vim", Domain.TOOLS, source="inferred", at=T0)

    view = ProvenanceView(store)
    fresh_report = view.report(now=T0)
    # At T0 it is fresh, so it should not be filed as outdated yet.
    assert not fresh_report["possibly_outdated"]

    stale_report = view.report(now=T0 + timedelta(days=90))
    assert any(
        d["subject"] == "editor" and d["value"] == "vim"
        for d in stale_report["possibly_outdated"]
    )
