"""Pattern memory: learn, persist across restarts, warm, and keep score.

The properties that matter: patterns survive a restart; a confident
prediction warms (and only an invisible warmer); every warm is scored against
what the user then did; and the cache holds tool/app names, nothing else.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta

import pytest

from jarvis.predict.anticipate import (
    Anticipator,
    PatternStore,
    default_warmer_for,
    signal_kind,
)
from jarvis.predict.predictor import Predictor, Signal


class Clock:
    def __init__(self, start=datetime(2026, 10, 5, 9, 0)):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, **delta):
        self.now += timedelta(**delta)


def make(tmp_path, clock=None, warmers=None):
    clock = clock or Clock()
    calls = []

    async def warm_browser():
        calls.append("browser")

    a = Anticipator(
        store=PatternStore(tmp_path / "cognitive_cache.json"),
        warmers=warmers if warmers is not None else {"browser": warm_browser},
        clock=clock,
    )
    return a, clock, calls


def teach(a, clock, times=4):
    """open_application then browser_navigate, repeatedly."""
    for _ in range(times):
        a.observe("tool", "open_application")
        clock.advance(seconds=20)
        a.observe("tool", "browser_navigate")
        clock.advance(minutes=2)


# ---- persistence ---------------------------------------------------------------


def test_patterns_survive_a_restart(tmp_path):
    a, clock, _ = make(tmp_path)
    teach(a, clock)
    a.save()

    b, _, _ = make(tmp_path, clock=clock)
    assert b.load() == 8
    b.predictor.observe(Signal(at=clock(), kind="tool", subject="open_application"))
    top = b.predictor.predict(now=clock(), limit=1)
    assert top and top[0].subject == "browser_navigate"


def test_cache_holds_only_time_kind_and_subject(tmp_path):
    a, clock, _ = make(tmp_path)
    teach(a, clock, times=1)
    a.save()
    raw = json.loads((tmp_path / "cognitive_cache.json").read_text())
    assert raw["version"] == 1
    for row in raw["signals"]:
        assert set(row) == {"at", "kind", "subject"}


def test_corrupt_cache_starts_fresh_instead_of_failing(tmp_path):
    (tmp_path / "cognitive_cache.json").write_text("{not json")
    a, _, _ = make(tmp_path)
    assert a.load() == 0


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path):
    a, clock, _ = make(tmp_path)
    teach(a, clock, times=1)
    a.save()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cognitive_cache.json"]


def test_autosaves_every_twenty_observations(tmp_path):
    a, clock, _ = make(tmp_path)
    for i in range(20):
        a.observe("app", f"app{i % 3}")
        clock.advance(seconds=5)
    assert (tmp_path / "cognitive_cache.json").exists()


def test_cache_is_bounded(tmp_path):
    store = PatternStore(tmp_path / "c.json", max_signals=10)
    a = Anticipator(store=store, clock=Clock())
    for i in range(25):
        a.observe("app", f"a{i}")
    a.save()
    assert len(store.load()) == 10


def test_subjects_are_normalised_and_blank_ignored(tmp_path):
    a, _, _ = make(tmp_path)
    a.observe("app", "  Chrome ")
    a.observe("app", "   ")
    assert [s.subject for s in a._signals] == ["chrome"]


# ---- warming -------------------------------------------------------------------


def test_confident_prediction_warms_the_browser(tmp_path):
    a, clock, calls = make(tmp_path)
    teach(a, clock)
    a.observe("tool", "open_application")
    warmed = asyncio.run(a.maybe_warm())
    assert warmed == ["browser"]
    assert calls == ["browser"]
    assert a.warms == 1


def test_same_prediction_is_not_warmed_twice(tmp_path):
    a, clock, calls = make(tmp_path)
    teach(a, clock)
    a.observe("tool", "open_application")
    asyncio.run(a.maybe_warm())
    asyncio.run(a.maybe_warm())
    assert calls == ["browser"]


def test_no_warmer_for_the_subject_means_no_warm(tmp_path):
    a, clock, calls = make(tmp_path)
    for _ in range(4):
        a.observe("app", "explorer")
        clock.advance(seconds=10)
        a.observe("app", "notepad")
        clock.advance(minutes=1)
    a.observe("app", "explorer")
    assert asyncio.run(a.maybe_warm()) == []
    assert calls == []


def test_a_failing_warmer_is_counted_not_raised(tmp_path):
    async def broken():
        raise RuntimeError("driver missing")

    a, clock, _ = make(tmp_path, warmers={"browser": broken})
    teach(a, clock)
    a.observe("tool", "open_application")
    assert asyncio.run(a.maybe_warm()) == []
    assert a.warm_failures == 1


def test_low_confidence_does_not_warm(tmp_path):
    a, clock, calls = make(tmp_path)
    a.min_confidence = 0.99
    teach(a, clock)
    a.observe("tool", "open_application")
    asyncio.run(a.maybe_warm())
    assert calls == []


# ---- scoring -------------------------------------------------------------------


def test_warm_followed_by_the_predicted_action_is_a_hit(tmp_path):
    a, clock, _ = make(tmp_path)
    teach(a, clock)
    a.observe("tool", "open_application")
    asyncio.run(a.maybe_warm())
    clock.advance(seconds=15)
    a.observe("tool", "browser_navigate")
    assert (a.hits, a.misses) == (1, 0)
    assert a.stats()["hit_rate"] == 1.0


def test_warm_that_expires_unused_is_a_miss(tmp_path):
    a, clock, _ = make(tmp_path)
    teach(a, clock)
    a.observe("tool", "open_application")
    asyncio.run(a.maybe_warm())
    clock.advance(hours=2)
    a.expire()
    assert (a.hits, a.misses) == (0, 1)
    assert a.stats()["hit_rate"] == 0.0


def test_stats_report_next_prediction(tmp_path):
    a, clock, _ = make(tmp_path)
    teach(a, clock)
    a.observe("tool", "open_application")
    stats = a.stats()
    assert stats["next"]["subject"] == "browser_navigate"
    assert stats["observations"] == 9


def test_observe_without_an_event_loop_does_not_raise(tmp_path):
    a, clock, calls = make(tmp_path)
    teach(a, clock)
    a.observe("tool", "open_application")  # sync context: no warm scheduled
    assert calls == []


@pytest.mark.asyncio
async def test_observe_inside_a_loop_warms_in_the_background(tmp_path):
    a, clock, calls = make(tmp_path)
    teach(a, clock)
    a.observe("tool", "open_application")
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert calls == ["browser"]


# ---- mapping -------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind, subject, warmer",
    [
        ("tool", "browser_navigate", "browser"),
        ("tool", "browser_click", "browser"),
        ("tool", "open_application", None),
        ("app", "chrome", None),
    ],
)
def test_default_warmer_for(kind, subject, warmer):
    assert default_warmer_for(kind, subject) == warmer


def test_time_of_day_prediction_keeps_its_tool_kind():
    p = Predictor(min_evidence=3)
    monday_9 = datetime(2026, 10, 5, 9, 0)
    for week in range(4):
        p.observe(Signal(at=monday_9 + timedelta(weeks=week), kind="tool", subject="browser_navigate"))
    pred = [x for x in p.predict(now=monday_9 + timedelta(weeks=4)) if x.kind.value == "time_of_day"][0]
    assert signal_kind(pred) == "tool"


# ---- the browser driver warmer ---------------------------------------------------


def test_warm_driver_is_idempotent_and_reused(tmp_path):
    from jarvis.tools.browser.session import BrowserSession

    session = BrowserSession(tmp_path / "profile")
    sentinel = object()
    session._playwright = sentinel
    assert asyncio.run(session.warm_driver()) is True
    assert session._playwright is sentinel
    assert session._context is None  # no browser, no window
