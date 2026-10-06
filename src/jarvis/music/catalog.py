"""YouTube Music's song catalogue: search by lyrics, fetch the real lyrics.

Why YouTube Music and not plain YouTube search: its "songs" filter returns
*tracks* - no reactions, covers, karaoke or "8D audio" - and its index
matches lyrics. Measured 2026-10-04, top result correct for every probe:
"tum hi ho ab tum hi ho", the same in Devanagari, "kesariya tera ishq hai
piya", "is this the real life is this just fantasy"; ~0.6 s a search.

It also serves the lyrics (Devanagari for Hindi songs), which is what lets the
recogniser *check* a candidate instead of trusting a search ranking.

ytmusicapi is an unofficial client: no login is needed for search and
lyrics, but it can break when YouTube changes. Every call here fails soft
(empty result), and lyrics are cached in memory.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("jarvis.music.catalog")


@dataclass
class CatalogSong:
    video_id: str
    title: str
    artists: List[str] = field(default_factory=list)
    album: str = ""
    duration_s: float = 0.0

    @property
    def artist(self) -> str:
        return ", ".join(self.artists)

    @property
    def key(self) -> str:
        """Same song, different upload: one key ('tum hi ho|arijit singh')."""
        title = self.title.lower().split("(")[0].split(" - ")[0].strip()
        lead = self.artists[0].lower() if self.artists else ""
        return f"{title}|{lead}"


class YouTubeMusicCatalog:
    def __init__(self, client: Any = None) -> None:
        self._client = client
        self._lock = threading.Lock()
        self._lyrics: Dict[str, Optional[str]] = {}

    def _yt(self) -> Any:
        with self._lock:
            if self._client is None:
                from ..voice.stack import ensure_pylib

                ensure_pylib()
                from ytmusicapi import YTMusic

                self._client = YTMusic()
        return self._client

    @staticmethod
    def available() -> bool:
        from ..voice.stack import ensure_pylib

        ensure_pylib()
        import importlib.util

        return importlib.util.find_spec("ytmusicapi") is not None

    def search(self, query: str, limit: int = 5) -> List[CatalogSong]:
        if not query.strip():
            return []
        try:
            results = self._yt().search(query, filter="songs", limit=limit)
        except Exception as e:
            logger.warning(f"YouTube Music search failed for {query!r}: {e}")
            return []
        songs = []
        for item in results or []:
            vid = item.get("videoId")
            if not vid:
                continue
            songs.append(CatalogSong(
                video_id=str(vid),
                title=str(item.get("title") or ""),
                artists=[str(a.get("name")) for a in item.get("artists") or [] if a.get("name")],
                album=str((item.get("album") or {}).get("name") or ""),
                duration_s=float(item.get("duration_seconds") or 0.0),
            ))
        return songs[:limit]

    def lyrics(self, video_id: str) -> Optional[str]:
        if video_id in self._lyrics:
            return self._lyrics[video_id]
        text: Optional[str] = None
        try:
            yt = self._yt()
            browse = (yt.get_watch_playlist(video_id) or {}).get("lyrics")
            if browse:
                text = (yt.get_lyrics(browse) or {}).get("lyrics") or None
        except Exception as e:
            logger.debug(f"no lyrics for {video_id}: {e}")
        self._lyrics[video_id] = text
        return text
