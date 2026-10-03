"""What the island's wings show: one cheap snapshot of the machine, shared.

The island's bar has three wings - the foreground app or what is playing on
the left, the clock in the centre, CPU and memory on the right. The clock is
the page's own business. Everything else comes from here, pushed over the
telemetry socket once a second rather than polled over HTTP: the socket is
already open, a push costs no request, and a cross-origin GET from the dev
server would be blocked by CORS anyway.

Measured on this machine, per source: cpu_percent 0.03 ms, virtual_memory
0.03 ms, foreground window 0.05 ms, media session 0.25 ms (17 ms once, to get
the session manager). A whole snapshot is well under a millisecond, and it is
cached for `ttl` seconds so every connected display shares one.

Privacy: the window *title* is not sent - it routinely holds an email subject
or a chat name, and the wing only needs the app. Media title and artist are
sent, because showing what is playing is the point of the left wing.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional

logger = logging.getLogger("jarvis.ui.glance")

#: How long one snapshot is shared between displays.
DEFAULT_TTL_SECONDS = 0.5

#: Executable stem -> how a person names it. Anything absent is title-cased.
_APP_NAMES = {
    "chrome": "Chrome",
    "msedge": "Edge",
    "firefox": "Firefox",
    "brave": "Brave",
    "code": "VS Code",
    "windowsterminal": "Terminal",
    "explorer": "Explorer",
    "whatsapp": "WhatsApp",
    "resolve": "DaVinci Resolve",
    "spotify": "Spotify",
    "obs64": "OBS",
    "applicationframehost": "",  # the UWP host frame says nothing useful
}

#: GlobalSystemMediaTransportControlsSessionPlaybackStatus.PLAYING
_PLAYING = 4


def app_label(process: Optional[str]) -> str:
    """'WindowsTerminal.exe' -> 'Terminal'; unknown names are title-cased."""
    if not process:
        return ""
    stem = process.rsplit("\\", 1)[-1]
    if stem.lower().endswith(".exe"):
        stem = stem[:-4]
    named = _APP_NAMES.get(stem.lower())
    if named is not None:
        return named
    return stem[:1].upper() + stem[1:]


@dataclass
class MediaNow:
    title: str
    artist: str
    app: str
    playing: bool

    def to_dict(self) -> Dict[str, Any]:
        return {"title": self.title, "artist": self.artist, "app": self.app, "playing": self.playing}


class WindowsMediaReader:
    """The system "now playing" session, via WinRT (winsdk).

    The session manager is fetched once and kept: getting it costs ~17 ms,
    reading a session through it ~0.25 ms. Any failure - no winsdk, no
    session, a player that exposes nothing - is "nothing playing", never an
    exception into the socket loop.
    """

    def __init__(self) -> None:
        self._manager: Any = None
        self._unavailable = False

    async def __call__(self) -> Optional[MediaNow]:
        if self._unavailable:
            return None
        try:
            if self._manager is None:
                from winsdk.windows.media.control import (
                    GlobalSystemMediaTransportControlsSessionManager as Manager,
                )

                self._manager = await Manager.request_async()
            session = self._manager.get_current_session()
            if session is None:
                return None
            props = await session.try_get_media_properties_async()
            status = session.get_playback_info().playback_status
            title = (props.title or "").strip()
            if not title:
                return None
            return MediaNow(
                title=title,
                artist=(props.artist or "").strip(),
                app=app_label(session.source_app_user_model_id),
                playing=int(status) == _PLAYING,
            )
        except ImportError:
            self._unavailable = True
            return None
        except Exception as e:
            logger.debug(f"media session unreadable: {e}")
            return None


def _default_foreground() -> Optional[str]:
    from ..perception.windows import read_foreground

    current = read_foreground()
    return None if current is None else current.process


class GlanceSource:
    """Builds, caches and shares the wing snapshot.

    Every reader is injectable so tests can pin exact values; the defaults are
    the real machine.
    """

    def __init__(
        self,
        *,
        ttl: float = DEFAULT_TTL_SECONDS,
        cpu: Optional[Callable[[], float]] = None,
        memory: Optional[Callable[[], Any]] = None,
        battery: Optional[Callable[[], Any]] = None,
        foreground: Optional[Callable[[], Optional[str]]] = None,
        media: Optional[Callable[[], Awaitable[Optional[MediaNow]]]] = None,
        clock: Callable[[], float] = time.monotonic,
        extras: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> None:
        if cpu is None or memory is None or battery is None:
            import psutil

            cpu = cpu or (lambda: psutil.cpu_percent(interval=None))
            memory = memory or psutil.virtual_memory
            battery = battery or psutil.sensors_battery
            # cpu_percent(None) measures since the previous call; the first
            # call has no previous one and returns a meaningless 0.0.
            cpu()
        self.ttl = ttl
        self._cpu = cpu
        self._memory = memory
        self._battery = battery
        self._foreground = foreground or _default_foreground
        self._media = media or WindowsMediaReader()
        self._clock = clock
        #: Runtime-supplied fields merged into each snapshot (e.g. the
        #: anticipator's next prediction and hit rate). Must be cheap.
        self._extras = extras
        self._cached: Optional[Dict[str, Any]] = None
        self._cached_at = float("-inf")

    async def snapshot(self) -> Dict[str, Any]:
        now = self._clock()
        if self._cached is not None and now - self._cached_at < self.ttl:
            return self._cached

        started = time.perf_counter()
        memory = self._memory()
        battery = self._safe(self._battery)
        media = await self._media()
        snap: Dict[str, Any] = {
            "at": time.time(),
            "cpu": round(float(self._cpu()), 1),
            "mem": round(float(memory.percent), 1),
            "mem_used_gb": round(memory.used / 1e9, 1),
            "mem_total_gb": round(memory.total / 1e9, 1),
            "app": app_label(self._safe(self._foreground)),
            "media": None if media is None else media.to_dict(),
            "battery": None
            if battery is None
            else {"percent": round(battery.percent), "plugged": bool(battery.power_plugged)},
        }
        if self._extras is not None:
            extra = self._safe(self._extras)
            if isinstance(extra, dict):
                snap.update(extra)
        snap["cost_ms"] = round((time.perf_counter() - started) * 1000, 3)
        self._cached, self._cached_at = snap, now
        return snap

    @staticmethod
    def _safe(read: Callable[[], Any]) -> Any:
        try:
            return read()
        except Exception as e:
            logger.debug(f"glance reader failed: {e}")
            return None
