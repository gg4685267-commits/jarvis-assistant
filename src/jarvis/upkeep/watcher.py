"""Closes apps Gautam has stopped using, and tells him - like he asked.

His rules, chosen 2026-10-04 when asked directly:

- An app counts as unused after **1 hour** of him being at the laptop using
  other things (see tracker.py for why active time, not wall time).
- Apps on `AUTO_CLOSE` are closed without asking, then announced:
  browsers, music and chat apps, which restore their own state.
- Everything else - editors, IDEs, Office, anything holding unsaved work - is
  only *announced*, with how to close it. Closing then goes through the
  normal confirmed `close_application` path.

It is stopped from going further by three checks, in order: the process
protections in tools/system/maintenance.py (Windows itself, Defender, JARVIS's
own process tree), skipping the app that is currently playing media, and
refusing to force past a window that would not close - that window is
usually a "save changes?" prompt protecting his work.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set

from ..tools.system.maintenance import (
    MB,
    PROTECTED_PROCESSES,
    graceful_stop,
    protected_pids,
)
from ..ui.glance import app_label
from .tracker import (
    AppRecord,
    UsageTracker,
    format_duration,
    short_duration,
    user_idle_seconds,
    windowed_apps,
)

logger = logging.getLogger("jarvis.upkeep.watcher")

DEFAULT_IDLE_SECONDS = 3600.0

#: Closed automatically once idle: they restore their own tabs and state.
AUTO_CLOSE: Set[str] = {
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "brave.exe",
    "opera.exe",
    "spotify.exe",
    "whatsapp.exe",
    "whatsapp.root.exe",
    "discord.exe",
    "telegram.exe",
}

#: Programs that are part of JARVIS or this workflow: never announced.
NEVER_ANNOUNCE: Set[str] = {"electron.exe", "python.exe", "pythonw.exe", "claude.exe"}

#: Below this an idle app is not worth interrupting him about.
ANNOUNCE_MIN_MB = 300.0

TICK_SECONDS = 15.0
DECIDE_EVERY_TICKS = 4
SAVE_EVERY_TICKS = 8


@dataclass
class Notice:
    """One thing JARVIS tells him: spoken in full, shown short on the island."""

    kind: str  # "closed" | "suggest" | "refused"
    app: str
    text: str
    short: str
    at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "app": self.app, "text": self.text, "short": self.short, "at": self.at}


@dataclass
class Decision:
    kind: str  # "close" | "suggest"
    record: AppRecord
    memory_mb: float


def decide(
    records: List[AppRecord],
    memory_mb: Dict[str, float],
    idle_seconds: float = DEFAULT_IDLE_SECONDS,
    playing_app: Optional[str] = None,
    auto_close: Set[str] = AUTO_CLOSE,
) -> List[Decision]:
    """What to do about each open app. Pure, so the rules are testable."""
    decisions: List[Decision] = []
    playing = (playing_app or "").lower()
    for record in records:
        name = record.name.lower()
        if not record.running or record.announced:
            continue
        if record.unused_active < idle_seconds:
            continue
        if name in PROTECTED_PROCESSES or name in NEVER_ANNOUNCE:
            continue
        if playing and app_label(name).lower() == playing:
            continue
        memory = memory_mb.get(name, 0.0)
        if name in auto_close:
            decisions.append(Decision("close", record, memory))
        elif memory >= ANNOUNCE_MIN_MB:
            decisions.append(Decision("suggest", record, memory))
    return decisions


def closed_notice(record: AppRecord, memory_mb: float) -> Notice:
    label = app_label(record.name) or record.name
    idle = format_duration(record.unused_active)
    freed = f" That freed about {memory_mb / 1024:.1f} GB of RAM." if memory_mb >= 100 else ""
    return Notice(
        "closed",
        label,
        f"Boss, I closed {label}. You hadn't used it for {idle}.{freed}",
        f"Closed {label} · unused {short_duration(record.unused_active)}",
    )


def suggest_notice(record: AppRecord, memory_mb: float) -> Notice:
    label = app_label(record.name) or record.name
    idle = format_duration(record.unused_active)
    return Notice(
        "suggest",
        label,
        f"Boss, {label} has been sitting unused for {idle}, holding "
        f"{memory_mb / 1024:.1f} GB. Say 'close {label}' if you're done with it.",
        f"{label} unused {short_duration(record.unused_active)} · say 'close {label}'",
    )


def refused_notice(record: AppRecord) -> Notice:
    label = app_label(record.name) or record.name
    return Notice(
        "refused",
        label,
        f"Boss, {label} didn't close - it may be asking to save something, so I left it open.",
        f"{label} didn't close · left open",
    )


def app_memory_mb(names: Set[str]) -> Dict[str, float]:
    import psutil

    totals: Dict[str, float] = {}
    for process in psutil.process_iter(["name", "memory_info"]):
        name = (process.info.get("name") or "").lower()
        memory = process.info.get("memory_info")
        if name in names and memory is not None:
            totals[name] = totals.get(name, 0.0) + memory.rss / MB
    return totals


def close_app(name: str) -> Dict[str, Any]:
    """Close every process of an AUTO_CLOSE app, never forcing past a window."""
    import psutil

    guarded = protected_pids()
    targets = [
        p
        for p in psutil.process_iter(["name", "pid"])
        if (p.info.get("name") or "").lower() == name and p.info["pid"] not in guarded
    ]
    if not targets:
        return {"stopped": [], "still_running": [], "windows_left": False}

    first = graceful_stop(targets, wait=6.0, force=False)
    if first["windows_left"] or not first["still_running"]:
        return first
    # Every window closed; what remains is background helpers of a program
    # that has already exited cleanly. Finishing them loses nothing.
    leftovers = [p for p in targets if p.pid in set(first["still_running"])]
    second = graceful_stop(leftovers, wait=0.0, force=True)
    return {
        "stopped": sorted(set(first["stopped"]) | set(second["stopped"])),
        "still_running": second["still_running"],
        "windows_left": False,
    }


Notify = Callable[[Notice], Awaitable[None]]
MediaReader = Callable[[], Awaitable[Any]]


class UpkeepWatcher:
    """The loop: observe every 15 s, decide every minute, act and announce."""

    def __init__(
        self,
        tracker: UsageTracker,
        notify: Notify,
        *,
        idle_seconds: float = DEFAULT_IDLE_SECONDS,
        media: Optional[MediaReader] = None,
        auto_close: Optional[Set[str]] = None,
    ) -> None:
        self.tracker = tracker
        self.notify = notify
        self.idle_seconds = idle_seconds
        self.media = media
        self.auto_close = set(AUTO_CLOSE if auto_close is None else auto_close)
        self.latest: Optional[Notice] = None
        self.closed_today: List[str] = []
        self._ticks = 0

    async def run(self) -> None:
        while True:
            try:
                await self.step()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # a bad tick must not end the watcher
                logger.debug(f"upkeep tick failed: {e}")
            await asyncio.sleep(TICK_SECONDS)

    async def step(self) -> List[Notice]:
        await asyncio.to_thread(self._observe)
        self._ticks += 1
        if self._ticks % SAVE_EVERY_TICKS == 0:
            await asyncio.to_thread(self.tracker.save)
        if self._ticks % DECIDE_EVERY_TICKS != 0:
            return []
        return await self.act()

    def _observe(self) -> None:
        from ..perception.windows import read_foreground

        focus = read_foreground()
        self.tracker.tick(
            windowed=windowed_apps().keys(),
            foreground=None if focus is None else focus.process,
            user_idle_seconds=user_idle_seconds(),
        )

    async def _playing_app(self) -> Optional[str]:
        if self.media is None:
            return None
        try:
            now = await self.media()
        except Exception:
            return None
        if now is None or not getattr(now, "playing", False):
            return None
        return getattr(now, "app", None)

    async def act(self) -> List[Notice]:
        candidates = [
            r for r in self.tracker.running()
            if r.unused_active >= self.idle_seconds and not r.announced
        ]
        if not candidates:
            return []
        memory = await asyncio.to_thread(app_memory_mb, {r.name for r in candidates})
        decisions = decide(
            candidates,
            memory,
            self.idle_seconds,
            await self._playing_app(),
            self.auto_close,
        )

        notices: List[Notice] = []
        for decision in decisions:
            record = decision.record
            record.announced = True
            if decision.kind == "close":
                outcome = await asyncio.to_thread(close_app, record.name)
                if outcome["windows_left"]:
                    notice = refused_notice(record)
                elif outcome["stopped"]:
                    notice = closed_notice(record, decision.memory_mb)
                    self.closed_today.append(record.name)
                    record.running = False
                else:
                    continue
            else:
                notice = suggest_notice(record, decision.memory_mb)
            logger.info(notice.text)
            self.latest = notice
            notices.append(notice)
            try:
                await self.notify(notice)
            except Exception as e:
                logger.debug(f"upkeep notice not delivered: {e}")
        return notices

    def glance(self) -> Dict[str, Any]:
        """What the island shows: the latest notice, if any."""
        return {"notice": self.latest.to_dict()} if self.latest else {}


def enabled() -> bool:
    return os.environ.get("JARVIS_UPKEEP", "1") != "0"
