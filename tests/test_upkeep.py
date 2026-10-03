"""Tests for app-usage tracking and the idle-app watcher.

The rules pinned here are Gautam's, chosen 2026-10-04: an hour of *active*
non-use, browsers/music/chat closed automatically, everything else only
announced - and nothing protected, playing, or refusing to close is forced.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.upkeep import tracker as t
from jarvis.upkeep import watcher as w

HOUR = 3600.0


def drive(tracker, seconds, windowed, foreground, idle=0.0, start=1000.0, step=15.0):
    """Tick the tracker for `seconds` of simulated time."""
    now = start
    tracker.tick(windowed, foreground, idle, now=now, today="2026-10-04")
    ticks = int(seconds // step)
    for _ in range(ticks):
        now += step
        tracker.tick(windowed, foreground, idle, now=now, today="2026-10-04")
    return now


def test_foreground_app_accumulates_use_and_others_go_unused():
    tracker = t.UsageTracker()
    drive(tracker, 600, ["code.exe", "chrome.exe"], "code.exe")

    code, chrome = tracker.apps["code.exe"], tracker.apps["chrome.exe"]
    assert code.used_today == pytest.approx(600)
    assert code.unused_active == 0
    assert chrome.used_today == 0
    assert chrome.unused_active == pytest.approx(600)


def test_idle_clock_stops_while_nobody_is_at_the_laptop():
    """Back from lunch must not mean 'everything idle for two hours'."""
    tracker = t.UsageTracker()
    drive(tracker, 600, ["chrome.exe", "code.exe"], "code.exe", idle=t.AWAY_AFTER_SECONDS + 1)
    assert tracker.apps["chrome.exe"].unused_active == 0


def test_using_an_app_resets_its_idle_clock_and_announcement():
    tracker = t.UsageTracker()
    now = drive(tracker, 600, ["chrome.exe", "code.exe"], "code.exe")
    tracker.apps["chrome.exe"].announced = True
    tracker.tick(["chrome.exe", "code.exe"], "chrome.exe", 0.0, now=now + 15, today="2026-10-04")
    assert tracker.apps["chrome.exe"].unused_active == 0
    assert tracker.apps["chrome.exe"].announced is False


def test_sleep_gap_is_capped():
    tracker = t.UsageTracker()
    tracker.tick(["code.exe"], "code.exe", 0.0, now=0.0, today="2026-10-04")
    tracker.tick(["code.exe"], "code.exe", 0.0, now=3 * HOUR, today="2026-10-04")
    assert tracker.apps["code.exe"].used_today <= 60


def test_closed_app_stops_running_and_day_rollover_resets():
    tracker = t.UsageTracker()
    drive(tracker, 120, ["code.exe"], "code.exe")
    tracker.tick([], None, 0.0, now=5000, today="2026-10-04")
    assert not tracker.apps["code.exe"].running
    tracker.tick([], None, 0.0, now=5015, today="2026-10-05")
    assert tracker.apps["code.exe"].used_today == 0


def test_shell_windows_are_not_apps():
    tracker = t.UsageTracker()
    tracker.tick(["explorer.exe", "code.exe"], "explorer.exe", 0.0, now=1.0)
    assert "explorer.exe" not in tracker.apps


def test_usage_survives_a_restart(tmp_path):
    store = tmp_path / "usage.json"
    tracker = t.UsageTracker(store)
    drive(tracker, 300, ["code.exe"], "code.exe")
    tracker.day = t.date.today().isoformat()
    tracker.save()

    again = t.UsageTracker(store)
    assert again.load() == 1
    assert again.apps["code.exe"].used_today == pytest.approx(300)


def test_report_counts_open_and_used_apps():
    tracker = t.UsageTracker()
    drive(tracker, 300, ["code.exe", "chrome.exe"], "code.exe")
    report = tracker.report()
    assert report["apps_open"] == 2
    assert report["apps_tracked_today"] == 1
    assert report["open"][0]["name"] == "chrome.exe"  # most unused first


def test_format_duration_reads_naturally():
    assert t.format_duration(3900) == "1 hour 5 minutes"
    assert t.format_duration(7200) == "2 hours"
    assert t.format_duration(60) == "1 minute"
    assert t.short_duration(3900) == "1h 5m"


# ---- decisions ------------------------------------------------------------


def record(name, unused, announced=False):
    return t.AppRecord(name=name, unused_active=unused, running=True, announced=announced)


def test_safe_apps_close_and_others_are_only_suggested():
    decisions = w.decide(
        [record("chrome.exe", HOUR + 1), record("code.exe", HOUR + 1)],
        {"chrome.exe": 1900, "code.exe": 1100},
    )
    kinds = {d.record.name: d.kind for d in decisions}
    assert kinds == {"chrome.exe": "close", "code.exe": "suggest"}


def test_nothing_happens_before_an_hour():
    assert w.decide([record("chrome.exe", HOUR - 60)], {"chrome.exe": 1900}) == []


def test_protected_jarvis_and_announced_apps_are_skipped():
    decisions = w.decide(
        [
            record("explorer.exe", 5 * HOUR),
            record("python.exe", 5 * HOUR),
            record("chrome.exe", 5 * HOUR, announced=True),
        ],
        {"explorer.exe": 900, "python.exe": 900, "chrome.exe": 900},
    )
    assert decisions == []


def test_the_app_playing_music_is_not_closed():
    decisions = w.decide([record("spotify.exe", 2 * HOUR)], {"spotify.exe": 300}, playing_app="Spotify")
    assert decisions == []


def test_small_unsafe_apps_are_not_worth_interrupting_for():
    assert w.decide([record("notepad.exe", 2 * HOUR)], {"notepad.exe": 20}) == []


def test_notices_talk_like_he_asked():
    closed = w.closed_notice(record("code.exe", 3900), 1126)
    assert closed.text.startswith("Boss, I closed VS Code.")
    assert "1 hour 5 minutes" in closed.text and "1.1 GB" in closed.text
    suggest = w.suggest_notice(record("code.exe", 3900), 1126)
    assert "say 'close VS Code'" in suggest.text.lower() or "Say 'close VS Code'" in suggest.text


# ---- the loop's acting step -----------------------------------------------


class Box:
    def __init__(self):
        self.notices = []

    async def __call__(self, notice):
        self.notices.append(notice)


def watcher_with(monkeypatch, outcome, memory):
    tracker = t.UsageTracker()
    tracker.apps["chrome.exe"] = record("chrome.exe", 2 * HOUR)
    tracker.apps["code.exe"] = record("code.exe", 2 * HOUR)
    box = Box()
    closed = []

    def fake_close(name):
        closed.append(name)
        return outcome

    monkeypatch.setattr(w, "close_app", fake_close)
    monkeypatch.setattr(w, "app_memory_mb", lambda names: memory)
    return w.UpkeepWatcher(tracker, box), box, closed


def test_act_closes_safe_app_and_announces_both(monkeypatch):
    watcher, box, closed = watcher_with(
        monkeypatch,
        {"stopped": [1], "still_running": [], "windows_left": False},
        {"chrome.exe": 1900, "code.exe": 1100},
    )
    notices = asyncio.run(watcher.act())

    assert closed == ["chrome.exe"]  # VS Code is never closed unasked
    assert {n.kind for n in notices} == {"closed", "suggest"}
    assert box.notices == notices
    assert watcher.glance()["notice"]["kind"] in {"closed", "suggest"}
    # Said once per idle stretch, not every minute.
    assert asyncio.run(watcher.act()) == []


def test_act_reports_a_refusal_instead_of_forcing(monkeypatch):
    watcher, box, _ = watcher_with(
        monkeypatch,
        {"stopped": [], "still_running": [1], "windows_left": True},
        {"chrome.exe": 1900},
    )
    notices = asyncio.run(watcher.act())
    assert [n.kind for n in notices] == ["refused"]
    assert watcher.tracker.apps["chrome.exe"].running  # left open


def test_disabled_by_environment(monkeypatch):
    monkeypatch.setenv("JARVIS_UPKEEP", "0")
    assert not w.enabled()


@pytest.mark.asyncio
async def test_app_usage_tool_reports_without_a_live_tracker(monkeypatch):
    from jarvis.tools.base import ToolContext
    from jarvis.tools.system.usage import AppUsageTool

    monkeypatch.setattr(t, "_tracker", None)
    monkeypatch.setattr(t, "windowed_apps", lambda: {"code.exe": {1}, "chrome.exe": {2}})
    result = await AppUsageTool().run({}, ToolContext())
    assert result.ok
    assert result.output["apps_open"] == 2
    assert result.output["history"] is False
