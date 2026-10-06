"""Playing what was recognised: an exact YouTube video, not a search page.

`fastpath/media.py` opens search results on purpose - a typed "play X"
should not guess which video. Here the guess has already been made, and
scored, by the recogniser, and Gautam chose no confirmation step (2026-10-04),
so the right move is the exact video: yt-dlp turns the query into a video
id, and a `watch?v=` URL starts playing in the browser.

Ranking prefers the record itself ("- Topic" channels, VEVO, "official")
and avoids reactions, karaoke, covers, slowed/reverb edits and anything
not song-length.
"""

from __future__ import annotations

import logging
import webbrowser
from dataclasses import dataclass
from typing import Any, Callable, List, Optional
from urllib.parse import quote

logger = logging.getLogger("jarvis.music.play")

BAD_WORDS = ("reaction", "karaoke", "cover", "mashup", "slowed", "reverb", "8d audio", "nightcore",
             "#shorts", "compilation", "jukebox", "tutorial", "lesson", "instrumental", "remix")
GOOD_WORDS = ("official", "audio", "video", "lyrical", "lyrics")


@dataclass
class VideoHit:
    id: str
    title: str
    channel: str = ""
    duration: float = 0.0


def youtube_search(query: str, count: int = 5) -> List[VideoHit]:
    from ..voice.stack import ensure_pylib

    ensure_pylib()
    import yt_dlp

    options = {"quiet": True, "no_warnings": True, "skip_download": True,
               "extract_flat": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(f"ytsearch{count}:{query}", download=False)
    hits = []
    for entry in (info or {}).get("entries") or []:
        if entry and entry.get("id"):
            hits.append(VideoHit(str(entry["id"]), str(entry.get("title") or ""),
                                 str(entry.get("channel") or entry.get("uploader") or ""),
                                 float(entry.get("duration") or 0.0)))
    return hits


def rank(hit: VideoHit) -> float:
    title, channel = hit.title.lower(), hit.channel.lower()
    points = 0.0
    if channel.endswith(" - topic") or "vevo" in channel:
        points += 3
    points += sum(1 for w in GOOD_WORDS if w in title)
    points -= 5 * sum(1 for w in BAD_WORDS if w in title)
    if hit.duration and not 90 <= hit.duration <= 600:
        points -= 3  # not song-length
    return points


def best_hit(hits: List[VideoHit]) -> Optional[VideoHit]:
    """Best-ranked hit, YouTube's own order breaking ties; None if every one is
    a reaction/cover/etc."""
    if not hits:
        return None
    ordered = sorted(enumerate(hits), key=lambda pair: (-rank(pair[1]), pair[0]))
    top = ordered[0][1]
    return top if rank(top) > -5 else None


def watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={quote(video_id)}"


class YouTubePlayer:
    def __init__(self, opener: Callable[[str], Any] = webbrowser.open,
                 search: Callable[[str], List[VideoHit]] = youtube_search) -> None:
        self.opener = opener
        self.search = search

    def play(self, match: Any) -> Optional[str]:
        """Open and start the matched song. The URL, or None when nothing fits."""
        video_id = getattr(match, "video_id", None)
        if not video_id:
            query = getattr(match, "query", "") or f"{match.title} {getattr(match, 'artist', '')}".strip()
            hit = best_hit(self.search(query))
            if hit is None:
                return None
            video_id = hit.id
        url = watch_url(video_id)
        self.opener(url)
        logger.info(f"playing {url}")
        return url
