"""How long each app is used, and how long it has sat open unused.

An "app" here is a program that owns a visible top-level window: that is what
a person thinks of as something they have open. Services and helpers without
windows are not apps and are never tracked, closed or announced.

The idle clock that matters is **unused active time**: seconds during which
Gautam was at the laptop (recent keyboard or mouse input) using something
*else*. Wall-clock idle would be wrong - come back from lunch and every app
is "two hours idle", and closing them all then is exactly backwards.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

logger = logging.getLogger("jarvis.upkeep.tracker")

#: No input for this long means nobody is at the laptop: the idle clocks stop.
AWAY_AFTER_SECONDS = 300.0

#: Windows' own UI - visible windows, but not apps anyone "opened".
SHELL_PROCESSES: Set[str] = {
    "explorer.exe",
    "applicationframehost.exe",
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "searchhost.exe",
    "textinputhost.exe",
    "systemsettings.exe",
    "lockapp.exe",
}


def format_duration(seconds: float) -> str:
    """3900 -> '1 hour 5 minutes'. Spoken aloud, so words, not '1h5m'."""
    minutes = int(max(0.0, seconds) // 60)
    hours, minutes = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes or not hours:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    return " ".join(parts)


def short_duration(seconds: float) -> str:
    """3900 -> '1h 5m', for the island where space is tight."""
    minutes = int(max(0.0, seconds) // 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m" if hours else f"{minutes}m"


@dataclass
class AppRecord:
    name: str
    #: Seconds in the foreground today (local date in `UsageTracker.day`).
    used_today: float = 0.0
    #: Wall-clock time it was last in the foreground; 0 when never seen there.
    last_used: float = 0.0
    #: When this run first saw it with a window open.
    open_since: float = 0.0
    #: Seconds Gautam was active elsewhere since this app was last used.
    unused_active: float = 0.0
    running: bool = False
    #: Set once this idle stretch has been announced, so it is said once.
    announced: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "running": self.running,
            "used_today_min": round(self.used_today / 60, 1),
            "unused_for_min": round(self.unused_active / 60, 1),
            "open_for_min": (
                round((time.time() - self.open_since) / 60, 1)
                if self.running and self.open_since
                else 0.0
            ),
        }


class UsageTracker:
    """Folds one observation per tick into per-app usage. Pure bookkeeping:
    every reading of the machine is passed in, so tests drive it exactly."""

    def __init__(self, store: Optional[Path] = None) -> None:
        self.store = store
        self.apps: Dict[str, AppRecord] = {}
        self.day = date.today().isoformat()
        self._last_tick: Optional[float] = None

    def tick(
        self,
        windowed: Iterable[str],
        foreground: Optional[str],
        user_idle_seconds: float,
        now: Optional[float] = None,
        today: Optional[str] = None,
    ) -> None:
        current = time.time() if now is None else now
        day = today or date.today().isoformat()
        if day != self.day:
            self.day = day
            for record in self.apps.values():
                record.used_today = 0.0

        # Seconds since the previous tick, capped so a laptop that slept for
        # three hours does not credit three hours to whatever was in front.
        elapsed = 0.0 if self._last_tick is None else min(60.0, max(0.0, current - self._last_tick))
        self._last_tick = current
        present = user_idle_seconds < AWAY_AFTER_SECONDS

        open_now = {n.lower() for n in windowed if n and n.lower() not in SHELL_PROCESSES}
        front = (foreground or "").lower()

        for name in open_now:
            record = self.apps.get(name)
            if record is None:
                record = self.apps[name] = AppRecord(name=name)
            if not record.running:
                record.running = True
                record.open_since = current
                record.unused_active = 0.0
                record.announced = False

        for name, record in self.apps.items():
            if name not in open_now:
                record.running = False
                continue
            if name == front:
                if present:
                    record.used_today += elapsed
                record.last_used = current
                record.unused_active = 0.0
                record.announced = False
            elif present:
                record.unused_active += elapsed

    def running(self) -> List[AppRecord]:
        return [r for r in self.apps.values() if r.running]

    def report(self) -> Dict[str, Any]:
        running = sorted(self.running(), key=lambda r: r.unused_active, reverse=True)
        used = sorted(
            (r for r in self.apps.values() if r.used_today > 0),
            key=lambda r: r.used_today,
            reverse=True,
        )
        return {
            "day": self.day,
            "apps_open": len(running),
            "apps_tracked_today": len(used),
            "open": [r.to_dict() for r in running],
            "most_used_today": [r.to_dict() for r in used[:10]],
        }

    # ---- persistence: today's usage survives a restart ---------------------

    def load(self) -> int:
        if self.store is None or not self.store.is_file():
            return 0
        try:
            data = json.loads(self.store.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning(f"app usage history unreadable, starting fresh: {e}")
            return 0
        if data.get("day") != self.day:
            return 0
        for name, row in (data.get("apps") or {}).items():
            self.apps[name] = AppRecord(
                name=name,
                used_today=float(row.get("used_today", 0.0)),
                last_used=float(row.get("last_used", 0.0)),
            )
        return len(self.apps)

    def save(self) -> None:
        if self.store is None:
            return
        payload = {
            "day": self.day,
            "apps": {
                name: {"used_today": round(r.used_today, 1), "last_used": r.last_used}
                for name, r in self.apps.items()
                if r.used_today > 0 or r.last_used
            },
        }
        tmp = self.store.with_suffix(".tmp")
        try:
            self.store.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
            os.replace(tmp, self.store)
        except OSError as e:
            logger.debug(f"could not save app usage: {e}")


# ---- readers of the real machine (Windows) ---------------------------------


def windowed_apps() -> Dict[str, Set[int]]:
    """Executable name -> pids, for every process owning a visible, titled,
    top-level window."""
    import ctypes
    from ctypes import wintypes

    from ..perception.windows import _process_name

    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    pids: Set[int] = set()

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd) > 0:
            # Owned windows (dialogs, tool windows) belong to their owner.
            if not user32.GetWindow(hwnd, 4):  # GW_OWNER
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value:
                    pids.add(pid.value)
        return True

    user32.EnumWindows(visit, 0)

    apps: Dict[str, Set[int]] = {}
    for pid in pids:
        name = _process_name(kernel32, pid).lower()
        if name:
            apps.setdefault(name, set()).add(pid)
    return apps


def user_idle_seconds() -> float:
    """Seconds since the last keyboard or mouse input; 0 if unreadable."""
    try:
        import ctypes

        class _LastInput(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

        info = _LastInput()
        info.cbSize = ctypes.sizeof(_LastInput)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):  # type: ignore[attr-defined]
            return 0.0
        now = ctypes.windll.kernel32.GetTickCount() & 0xFFFFFFFF  # type: ignore[attr-defined]
        return ((now - info.dwTime) & 0xFFFFFFFF) / 1000.0
    except Exception:
        return 0.0


_tracker: Optional[UsageTracker] = None


def get_tracker() -> Optional[UsageTracker]:
    """The live tracker, when the runtime is running one."""
    return _tracker


def set_tracker(tracker: Optional[UsageTracker]) -> None:
    global _tracker
    _tracker = tracker
