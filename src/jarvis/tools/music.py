"""play_music: songs, categories and "just music" - straight to playback.

The fast path's PLAY intent used to go to `browser_navigate` in the
automation browser: a search-results page, and a dead end the moment Gautam
closed that window (TargetClosedError, six times on 2026-10-04). This tool
asks music/brain.py what to play and opens it in his *default* browser - his
own profile, signed in, nothing for JARVIS to lose - or in the Spotify app.

Low risk: it opens a page. It does not buy, send, or delete anything.
"""

from __future__ import annotations

import asyncio
import logging
import os
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolResult

logger = logging.getLogger("jarvis.tool.music")

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def foreground_title() -> str:
    """The window he is in right now ('work mode' when it is VS Code)."""
    try:
        import win32gui

        return win32gui.GetWindowText(win32gui.GetForegroundWindow()) or ""
    except Exception:
        return ""


def open_target(url: str) -> None:
    if url.startswith("spotify:"):
        os.startfile(url)  # the Spotify app's own URI handler
    else:
        webbrowser.open(url)  # the default browser: his profile, signed in


class PlayMusicTool(Tool):
    name = "play_music"
    description = (
        "Play music in the user's own browser or Spotify: a song by name ('kesariya'), "
        "a category or mode ('workout music', 'work mode', 'romantic songs', 'bhajan'), "
        "or just music ('some music') chosen from context. mode='search' shows results."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Song, artist, category, or 'some music'"},
            "site": {"type": "string", "description": "youtube (default) or spotify"},
            "mode": {"type": "string", "description": "play (default) or search"},
        },
        "required": ["query"],
    }
    risk = RiskLevel.LOW
    category = "media"
    timeout_seconds = 20.0

    def __init__(self, brain: Any = None, opener: Callable[[str], None] = open_target) -> None:
        self._brain = brain
        self.opener = opener

    def brain(self) -> Any:
        if self._brain is None:
            from ..music.brain import MusicBrain
            from ..music.catalog import YouTubeMusicCatalog
            from ..music.play import youtube_search

            catalog = YouTubeMusicCatalog() if YouTubeMusicCatalog.available() else None
            self._brain = MusicBrain(catalog=catalog, video_search=youtube_search,
                                     history_path=PROJECT_ROOT / "data" / "music_history.json",
                                     active_app=foreground_title)
        return self._brain

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        site = str(args.get("site") or "").strip()
        mode = str(args.get("mode") or "play").strip().lower()
        if not query:
            query = "some music"
        if ctx.dry_run:
            return ToolResult.success(self.name, output={"query": query, "site": site},
                                      observation=f"would play {query!r}")
        plan = await asyncio.to_thread(self.brain().plan, query, site, mode)
        if plan is None:
            return ToolResult.failure(self.name, f"couldn't find anything to play for {query!r}")
        await asyncio.to_thread(self.opener, plan.url)
        logger.info(f"play_music: {query!r} -> {plan.kind} {plan.label} ({plan.url})")
        verb = "Showing" if plan.kind == "search" else "Playing"
        return ToolResult.success(self.name, observation=f"{verb} {plan.label}.",
                                  output={"url": plan.url, "kind": plan.kind, "label": plan.label,
                                          "category": plan.category})
