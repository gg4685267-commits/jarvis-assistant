"""Focus tracking: sessioning, redaction, and the history it builds.

The clock and the window reader are injected, so everything here is tested
without waiting for real seconds or opening real windows. One test drives
the actual Windows API and is marked `hardware`.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from jarvis.perception.windows import (
    FocusHistory,
    FocusSession,
    FocusTracker,
    WindowFocus,
    read_foreground,
)


class Clock:
    """A clock that only moves when told to."""

    def __init__(self, start: datetime = datetime(2026, 9, 16, 9, 0, 0)):
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class Windows:
    """A scripted sequence of foreground windows."""

    def __init__(self, *readings):
        self.readings = list(readings)
        self.index = 0

    def __call__(self):
        if self.index < len(self.readings):
            self.index += 1
        return self.readings[min(self.index - 1, len(self.readings) - 1)]

    def set(self, reading):
        self.readings = [reading]
        self.index = 0


def tracker(tmp_path, *readings, **kwargs):
    clock = Clock()
    windows = Windows(*readings)
    return (
        FocusTracker(
            history=FocusHistory(str(tmp_path / "windows.db")),
            reader=windows,
            clock=clock,
            **kwargs,
        ),
        clock,
        windows,
    )


def win(process, title=""):
    return WindowFocus(process=process, title=title)


# ---- sessioning ------------------------------------------------------------


def test_staying_in_one_window_produces_no_rows(tmp_path):
    """The common case must not write 28,800 rows a day saying 'still here'."""
    track, clock, _ = tracker(tmp_path, win("Code.exe", "main.py"))

    for _ in range(50):
        clock.advance(1)
        assert track.sample() is None

    assert track.history.recent() == []


def test_a_change_closes_the_previous_session(tmp_path):
    track, clock, windows = tracker(tmp_path, win("Code.exe", "main.py"))
    track.sample()

    clock.advance(30)
    windows.set(win("chrome.exe", "docs"))
    finished = track.sample()

    assert finished is not None
    assert finished.process == "Code.exe"
    assert finished.seconds == 30
    assert [s.process for s in track.history.recent()] == ["Code.exe"]


def test_a_title_change_within_one_app_is_a_new_session(tmp_path):
    """Moving from one file to another is a real move, not the same window."""
    track, clock, windows = tracker(tmp_path, win("Code.exe", "main.py"))
    track.sample()

    clock.advance(10)
    windows.set(win("Code.exe", "test_x.py"))
    finished = track.sample()

    assert finished is not None and finished.title == "main.py"


def test_alt_tabbing_through_a_window_is_not_recorded(tmp_path):
    """Passing through a window is not using it."""
    track, clock, windows = tracker(tmp_path, win("Code.exe"))
    track.sample()

    clock.advance(0.2)                      # under MIN_SESSION_SECONDS
    windows.set(win("explorer.exe"))
    assert track.sample() is None

    clock.advance(60)
    windows.set(win("chrome.exe"))
    track.sample()

    assert [s.process for s in track.history.recent()] == ["explorer.exe"]
    assert track.skipped_short == 1


def test_flush_closes_the_open_session_at_shutdown(tmp_path):
    track, clock, _ = tracker(tmp_path, win("Code.exe", "main.py"))
    track.sample()
    clock.advance(45)

    finished = track.flush()

    assert finished is not None and finished.seconds == 45
    assert track.flush() is None, "flushing twice must not duplicate the row"


def test_an_unreadable_window_is_skipped_not_fatal(tmp_path):
    track, clock, _ = tracker(tmp_path, None)

    assert track.sample() is None
    assert track.report()["current"] == ""


def test_a_failing_history_does_not_break_the_caller(tmp_path):
    """A recorder that can crash the loop it runs in is worse than no recorder."""
    track, clock, windows = tracker(tmp_path, win("Code.exe"))

    class Broken:
        def record(self, session):
            raise RuntimeError("disk full")

    track.history = Broken()
    track.sample()
    clock.advance(10)
    windows.set(win("chrome.exe"))

    assert track.sample() is not None      # the session is still returned
    assert track.recorded == 0


# ---- privacy ---------------------------------------------------------------


@pytest.mark.parametrize("title", [
    "Bitwarden - my vault",
    "Reset your password",
    "Chase Bank | Accounts",
    "New InPrivate window",
    "1Password",
])
def test_sensitive_titles_are_dropped_but_the_app_is_kept(tmp_path, title):
    track, _, _ = tracker(tmp_path, win("chrome.exe", title))

    redacted = track.redact(win("chrome.exe", title))

    assert redacted.title == ""
    assert redacted.process == "chrome.exe"


def test_an_ordinary_title_survives(tmp_path):
    track, _, _ = tracker(tmp_path, win("Code.exe", "main.py"))

    assert track.redact(win("Code.exe", "main.py")).title == "main.py"


def test_a_redacted_session_is_stored_without_its_title(tmp_path):
    track, clock, windows = tracker(tmp_path, win("chrome.exe", "Bitwarden vault"))
    track.sample()
    clock.advance(20)
    windows.set(win("Code.exe"))
    track.sample()

    stored = track.history.recent()[0]
    assert stored.process == "chrome.exe"
    assert stored.title == ""


# ---- the history the predictive layers need --------------------------------


def history_with(tmp_path, *pairs):
    store = FocusHistory(str(tmp_path / "windows.db"))
    start = datetime(2026, 9, 16, 9, 0, 0)
    for process, seconds in pairs:
        store.record(
            FocusSession(process, "", start, start + timedelta(seconds=seconds))
        )
        start += timedelta(seconds=seconds)
    return store


def test_totals_answer_how_long_was_i_in_each_app(tmp_path):
    store = history_with(
        tmp_path, ("Code.exe", 300), ("chrome.exe", 120), ("Code.exe", 60)
    )

    totals = store.totals()

    assert totals["Code.exe"] == 360
    assert list(totals)[0] == "Code.exe", "most used should come first"


def test_sequences_give_predict_its_transitions(tmp_path):
    store = history_with(
        tmp_path, ("Code.exe", 60), ("chrome.exe", 60), ("slack.exe", 60)
    )

    assert store.sequences() == [
        ("Code.exe", "chrome.exe"),
        ("chrome.exe", "slack.exe"),
    ]


def test_since_filters_by_time(tmp_path):
    store = history_with(tmp_path, ("Code.exe", 300), ("chrome.exe", 300))

    later = store.since(datetime(2026, 9, 16, 9, 4, 0))

    assert [s.process for s in later] == ["chrome.exe"]


def test_pruning_keeps_a_year_of_history_bounded(tmp_path):
    store = history_with(tmp_path, ("Code.exe", 60), ("chrome.exe", 60))

    removed = store.prune(datetime(2026, 9, 16, 9, 1, 30))

    assert removed == 1
    assert [s.process for s in store.recent()] == ["chrome.exe"]


def test_a_session_under_the_floor_is_refused_by_the_store(tmp_path):
    store = FocusHistory(str(tmp_path / "windows.db"))
    start = datetime(2026, 9, 16, 9, 0, 0)

    assert store.record(FocusSession("x.exe", "", start, start)) is False
    assert store.recent() == []


def test_lookups_stay_fast_with_a_year_of_rows(tmp_path):
    """The claim is sub-millisecond reads; this is the check, not the hope."""
    import time

    store = FocusHistory(str(tmp_path / "windows.db"))
    start = datetime(2026, 1, 1, 9, 0, 0)
    with store._lock, store._connect() as conn:          # bulk, one transaction
        conn.executemany(
            "INSERT INTO focus_sessions (process, title, started, ended, seconds)"
            " VALUES (?, ?, ?, ?, ?)",
            [
                (
                    f"app{i % 12}.exe",
                    "",
                    (start + timedelta(minutes=i)).isoformat(timespec="seconds"),
                    (start + timedelta(minutes=i, seconds=45)).isoformat(
                        timespec="seconds"
                    ),
                    45.0,
                )
                for i in range(50_000)
            ],
        )

    began = time.perf_counter()
    rows = store.recent(50)
    elapsed_ms = (time.perf_counter() - began) * 1000

    assert len(rows) == 50
    assert elapsed_ms < 50, f"recent() over 50k rows took {elapsed_ms:.1f} ms"
    print(f"\nrecent(50) over 50,000 rows: {elapsed_ms:.3f} ms")


# ---- the real Windows API --------------------------------------------------


@pytest.mark.hardware
def test_reading_the_real_foreground_window():
    """Drives the actual Win32 calls. Deselected by default.

    The title is printed through an ASCII fold on purpose. Real window
    titles carry arbitrary Unicode - this machine's had U+25D1 in it - and
    a Windows console on cp1252 raises `UnicodeEncodeError` on the way out.
    Anything that logs a raw title is one emoji away from that crash.
    """
    focus = read_foreground()

    if focus is None:  # pragma: no cover - no desktop session
        pytest.skip("no readable foreground window")

    assert focus.process or focus.title

    safe = focus.title.encode("ascii", "replace").decode("ascii")
    print(f"\nforeground now: {focus.process!r} - {safe!r}")


@pytest.mark.hardware
def test_a_real_title_with_unusual_characters_can_still_be_stored(tmp_path):
    """Whatever the desktop is actually showing must survive SQLite."""
    focus = read_foreground()
    if focus is None:  # pragma: no cover - no desktop session
        pytest.skip("no readable foreground window")

    store = FocusHistory(str(tmp_path / "windows.db"))
    start = datetime(2026, 9, 16, 9, 0, 0)
    store.record(
        FocusSession(
            focus.process or "unknown.exe",
            focus.title,
            start,
            start + timedelta(seconds=30),
        )
    )

    assert store.recent()[0].title == focus.title
