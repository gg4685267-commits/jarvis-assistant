"""Which window had focus, and for how long.

The predictive layers in this system have a shared problem: they have never
seen a day of real use. `reflex/` encodes `active_app` in its state vector,
`predict/` reasons over sequences, `optimize/` learns routines - and all
three were built against synthetic data because nothing recorded what
actually happens on this machine.

This is the recorder. It samples the foreground window, notices when it
*changes*, and writes one row per focus session: what had focus, when it
took it, how long it held it. That is the historical base the other three
need, and it is deliberately the smallest thing that produces it.

**What it does not store.** No window contents, no keystrokes, no
screenshots, no URLs - a title and a process name. Titles can still be
revealing ("Re: severance terms.docx"), so `redact` patterns drop a session
before it is written, and the store is local SQLite that nothing uploads.

**Why sessions and not samples.** Sampling at 1 Hz for eight hours is 28,800
rows saying "still VS Code". Collapsing a run of identical samples into one
row with a duration keeps the same information, makes "how long was I in
Slack" a single query, and keeps a year of history small enough that the
sub-millisecond lookups stay sub-millisecond.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Pattern, Sequence, Tuple

logger = logging.getLogger("jarvis.perception.windows")

#: A focus change shorter than this is alt-tab passing through, not use.
#: Recording it would fill the history with windows nobody looked at.
MIN_SESSION_SECONDS = 1.0

#: Titles matching these are recorded with the title dropped, keeping the
#: process name. The point is to learn "you were in a password manager at
#: 9am", never which entry was open.
DEFAULT_REDACTIONS: Tuple[Pattern, ...] = (
    re.compile(r"password|passwd|credential|secret|api[ _-]?key", re.I),
    re.compile(r"\bbank|bitwarden|1password|keepass|lastpass\b", re.I),
    re.compile(r"incognito|private browsing|inprivate", re.I),
)


@dataclass(frozen=True)
class WindowFocus:
    """The foreground window at one instant."""

    process: str
    title: str = ""
    at: datetime = field(default_factory=datetime.now)

    @property
    def key(self) -> Tuple[str, str]:
        """What makes this the *same* window as another sample."""
        return (self.process.lower(), self.title)


@dataclass
class FocusSession:
    """One uninterrupted run of focus on one window."""

    process: str
    title: str
    started: datetime
    ended: datetime

    @property
    def seconds(self) -> float:
        return max(0.0, (self.ended - self.started).total_seconds())

    def describe(self) -> str:
        span = f"{self.seconds:.0f}s"
        return f"{self.process} ({self.title or 'untitled'}) for {span}"


def read_foreground() -> Optional[WindowFocus]:
    """The foreground window, via the same ctypes path the arbitrator uses.

    Returns None rather than raising on any platform or API failure: this
    runs in a background loop, and a recorder that can crash the loop it
    runs in is worse than one that records nothing for a tick.
    """
    try:
        import ctypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

        handle = user32.GetForegroundWindow()
        if not handle:
            return None

        buffer = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(handle, buffer, 512)
        title = (buffer.value or "").strip()

        pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        process = _process_name(kernel32, pid.value)

        return WindowFocus(process=process, title=title)
    except Exception as e:  # pragma: no cover - platform dependent
        logger.debug(f"foreground window unreadable: {e}")
        return None


def _process_name(kernel32: Any, pid: int) -> str:
    """Executable name for a pid, or "" when it cannot be read.

    PROCESS_QUERY_LIMITED_INFORMATION (0x1000) is deliberate: it is the one
    right that works against elevated processes without needing elevation
    itself, so a window owned by an admin process yields a name instead of
    an access error.
    """
    if not pid:
        return ""
    try:
        import ctypes

        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return ""
        try:
            size = ctypes.c_ulong(512)
            buffer = ctypes.create_unicode_buffer(size.value)
            if kernel32.QueryFullProcessImageNameW(
                handle, 0, buffer, ctypes.byref(size)
            ):
                return Path(buffer.value).name
        finally:
            kernel32.CloseHandle(handle)
    except Exception as e:  # pragma: no cover - platform dependent
        logger.debug(f"process name unreadable for pid {pid}: {e}")
    return ""


class FocusHistory:
    """Durable focus sessions, in the same SQLite the rest of the system uses."""

    def __init__(self, db_path: str = "./data/windows.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS focus_sessions (
                    id       INTEGER PRIMARY KEY AUTOINCREMENT,
                    process  TEXT NOT NULL,
                    title    TEXT NOT NULL DEFAULT '',
                    started  TEXT NOT NULL,
                    ended    TEXT NOT NULL,
                    seconds  REAL NOT NULL
                );
                -- Every query this store exists to answer is "what happened
                -- recently" or "how much of this app", so both get an index.
                CREATE INDEX IF NOT EXISTS idx_focus_started
                    ON focus_sessions (started DESC);
                CREATE INDEX IF NOT EXISTS idx_focus_process
                    ON focus_sessions (process, started DESC);
                """
            )

    def record(self, session: FocusSession) -> bool:
        """Store one session. Returns False when it was too short to matter."""
        if session.seconds < MIN_SESSION_SECONDS:
            return False
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO focus_sessions (process, title, started, ended, seconds)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    session.process,
                    session.title,
                    session.started.isoformat(timespec="seconds"),
                    session.ended.isoformat(timespec="seconds"),
                    session.seconds,
                ),
            )
        return True

    def recent(self, limit: int = 50) -> List[FocusSession]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM focus_sessions ORDER BY started DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row(r) for r in rows]

    def since(self, moment: datetime) -> List[FocusSession]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM focus_sessions WHERE started >= ? ORDER BY started",
                (moment.isoformat(timespec="seconds"),),
            ).fetchall()
        return [self._row(r) for r in rows]

    def totals(self, since: Optional[datetime] = None) -> Dict[str, float]:
        """Seconds per process, most used first."""
        query = "SELECT process, SUM(seconds) AS total FROM focus_sessions"
        params: List[Any] = []
        if since is not None:
            query += " WHERE started >= ?"
            params.append(since.isoformat(timespec="seconds"))
        query += " GROUP BY process ORDER BY total DESC"

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return {r["process"]: float(r["total"]) for r in rows}

    def sequences(self, limit: int = 200) -> List[Tuple[str, str]]:
        """Consecutive (from, to) process pairs - what `predict/` reasons over."""
        ordered = list(reversed(self.recent(limit)))
        return [
            (a.process, b.process)
            for a, b in zip(ordered, ordered[1:])
            if a.process != b.process
        ]

    def prune(self, older_than: datetime) -> int:
        """Drop history before `older_than`. Returns rows removed."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM focus_sessions WHERE ended < ?",
                (older_than.isoformat(timespec="seconds"),),
            )
            return cursor.rowcount

    @staticmethod
    def _row(row: sqlite3.Row) -> FocusSession:
        return FocusSession(
            process=row["process"],
            title=row["title"],
            started=datetime.fromisoformat(row["started"]),
            ended=datetime.fromisoformat(row["ended"]),
        )


class FocusTracker:
    """Turns a stream of samples into sessions, and writes them down.

    Pure with respect to time and hardware: the clock and the window reader
    are both injected, so the sessioning logic is testable without waiting
    for real seconds to pass or opening a real window.
    """

    def __init__(
        self,
        history: Optional[FocusHistory] = None,
        reader: Callable[[], Optional[WindowFocus]] = read_foreground,
        clock: Callable[[], datetime] = datetime.now,
        redactions: Sequence[Pattern] = DEFAULT_REDACTIONS,
        min_seconds: float = MIN_SESSION_SECONDS,
    ) -> None:
        self.history = history
        self.reader = reader
        self.clock = clock
        self.redactions = tuple(redactions)
        self.min_seconds = float(min_seconds)
        self.logger = logger

        self._current: Optional[WindowFocus] = None
        self._since: Optional[datetime] = None
        self.changes = 0
        self.recorded = 0
        self.skipped_short = 0

    def redact(self, focus: WindowFocus) -> WindowFocus:
        """Drop a title that matches a sensitive pattern, keep the process."""
        if any(pattern.search(focus.title) for pattern in self.redactions):
            return WindowFocus(process=focus.process, title="", at=focus.at)
        return focus

    def sample(self) -> Optional[FocusSession]:
        """Take one reading. Returns the session that just *ended*, if any.

        Nothing is returned while focus stays put, which is the common case -
        so the caller writes one row per window change, not one per tick.
        """
        now = self.clock()
        reading = self.reader()
        if reading is None:
            return None

        focus = self.redact(WindowFocus(reading.process, reading.title, now))
        if not focus.process and not focus.title:
            return None

        if self._current is None:
            self._current, self._since = focus, now
            return None

        if focus.key == self._current.key:
            return None

        finished = FocusSession(
            process=self._current.process,
            title=self._current.title,
            started=self._since or now,
            ended=now,
        )
        self._current, self._since = focus, now
        self.changes += 1

        if finished.seconds < self.min_seconds:
            self.skipped_short += 1
            return None

        if self.history is not None:
            try:
                if self.history.record(finished):
                    self.recorded += 1
            except Exception as e:  # a recorder must not break its caller
                self.logger.warning(f"could not record focus session: {e}")
        return finished

    def flush(self) -> Optional[FocusSession]:
        """End the open session - at shutdown, or before a long sleep."""
        if self._current is None or self._since is None:
            return None
        finished = FocusSession(
            process=self._current.process,
            title=self._current.title,
            started=self._since,
            ended=self.clock(),
        )
        self._current = self._since = None
        if finished.seconds < self.min_seconds:
            self.skipped_short += 1
            return None
        if self.history is not None:
            try:
                if self.history.record(finished):
                    self.recorded += 1
            except Exception as e:
                self.logger.warning(f"could not record focus session: {e}")
        return finished

    def report(self) -> Dict[str, Any]:
        return {
            "current": self._current.process if self._current else "",
            "changes": self.changes,
            "recorded": self.recorded,
            "skipped_short": self.skipped_short,
        }
