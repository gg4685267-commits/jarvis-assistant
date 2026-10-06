"""Music intelligence: what to play, and where, from what Gautam said.

Three kinds of request, all answered without the planner (2026-10-04: the
planner path - an automation browser, a page selector - failed every music
request Gautam made that evening):

* **a song** - "play arz kiya hai", "open youtube and play kesariya":
  YouTube Music's song catalogue gives the exact track; it opens as a
  `watch?v=` page in his *default* browser (his own profile - signed in, no
  automation window to close) and starts playing;
* **a category / mode** - "play workout music", "work mode", "romantic
  songs", "bhajan chalao": a matching playlist, opened at its first track
  so it keeps playing;
* **just music** - "play some music", "gaana chalao": the category is chosen
  from context - the app he is working in, then the hour.

Recently played playlists are remembered (data/music_history.json) so "play
some music" twice does not play the same list twice.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote, quote_plus

logger = logging.getLogger("jarvis.music.brain")

#: category -> playlist searches, best first. Searched on YouTube Music.
CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "work": ("deep focus instrumental music", "lofi beats to work to", "coding music"),
    "lofi": ("hindi lofi songs", "lofi hip hop chill"),
    "workout": ("bollywood workout songs", "gym motivation songs"),
    "relax": ("chill relaxing hindi songs", "relaxing acoustic"),
    "sleep": ("calm sleep music", "soft night songs"),
    "party": ("bollywood party songs", "punjabi party hits"),
    "romantic": ("latest romantic hindi songs", "arijit singh romantic hits"),
    "sad": ("sad hindi songs", "heartbreak songs"),
    "bhakti": ("morning bhajans", "hanuman chalisa and bhajans"),
    "punjabi": ("punjabi hits", "latest punjabi songs"),
    "bollywood": ("latest bollywood hits", "bollywood top songs"),
    "english": ("top english pop hits", "english chill hits"),
    "retro": ("old hindi songs 90s", "kishore kumar hits"),
    "drive": ("road trip bollywood songs", "long drive songs"),
    "morning": ("fresh morning hindi songs", "good morning songs"),
}
#: Words that name a category (checked on whole words, in this order).
_CATEGORY_WORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("work", ("work", "working", "focus", "study", "studying", "coding", "concentration", "kaam")),
    ("workout", ("workout", "gym", "exercise", "running", "run", "motivation", "motivational")),
    ("lofi", ("lofi", "lo-fi", "lo fi")),
    ("sleep", ("sleep", "sleeping", "neend", "lullaby")),
    ("relax", ("relax", "relaxing", "chill", "calm", "peaceful", "sukoon")),
    ("party", ("party", "dance", "dancing", "club")),
    ("romantic", ("romantic", "romance", "love", "pyar", "ishq")),
    ("sad", ("sad", "heartbreak", "dard", "emotional")),
    ("bhakti", ("bhakti", "bhajan", "bhajans", "devotional", "aarti", "chalisa", "mantra")),
    ("punjabi", ("punjabi",)),
    ("english", ("english", "pop", "western")),
    ("retro", ("retro", "old", "purane", "purana", "90s", "classic", "classics")),
    ("drive", ("drive", "driving", "road trip", "travel", "safar")),
    ("bollywood", ("bollywood", "hindi", "filmi")),
)
#: A request for music in general - no song, no category named.
_GENERIC = re.compile(
    r"^(?:some |any |a |my |good |nice |kuch |koi |)(?:music|songs?|gaana|gaane|gana|gane|"
    r"something|anything|tunes?|track)(?: please| for me| yaar| na)?$"
)
_MODE = re.compile(r"^(?P<what>[a-z ]+?) mode$")
_FILLER = re.compile(r"\b(?:songs?|music|gaana|gaane|gana|gane|playlist|chalao|chala do|bajao|please|for me)\b")
#: "on them", "on it" - not a site, just speech. Stripped from the query.
_TRAILING_NOISE = re.compile(r"\s+(?:on|in) (?:them|it|this|that|here|there|the speaker|speakers)$")
#: Apps in which "play some music" means work music.
WORK_APPS = ("code", "vs code", "visual studio", "pycharm", "word", "excel", "powerpoint",
             "notion", "obsidian", "terminal", "windows terminal", "jupyter", "intellij")

#: Playlists nobody means by "romantic songs" (seen live: "New love ringtone 2025").
_JUNK = ("ringtone", "status", "shorts", "bass boosted", "slowed", "reverb", "8d", "nightcore",
         "karaoke", "instrumental ringtone", "whatsapp", "reels", "tiktok", "edit audio")

SITES = {"youtube": "youtube", "yt": "youtube", "youtube music": "youtube", "spotify": "spotify"}


@dataclass
class PlayPlan:
    url: str
    label: str
    kind: str  # "song", "playlist", "search"
    category: str = ""


def category_of(query: str) -> Optional[str]:
    text = f" {query.lower()} "
    for category, words in _CATEGORY_WORDS:
        if any(f" {w} " in text for w in words):
            return category
    return None


def is_generic(query: str) -> bool:
    return bool(_GENERIC.match(query.strip().lower()))


def context_category(now: Optional[datetime] = None, active_app: str = "") -> str:
    """'Just play something': what fits *now*."""
    app = (active_app or "").lower()
    if any(name in app for name in WORK_APPS):
        return "work"
    hour = (now or datetime.now()).hour
    if 5 <= hour < 9:
        return "morning"
    if hour >= 23 or hour < 5:
        return "relax"
    return "bollywood"


_SOFT = {"some", "any", "a", "my", "good", "nice", "kuch", "koi", "the", "of", "for", "me", "best",
         "latest", "new", "top", "hit", "hits", "mix"}


def leftover(query: str) -> str:
    """What is left once category words and filler are removed - a title or artist."""
    vocabulary = {w for _, words in _CATEGORY_WORDS for w in words if " " not in w} | _SOFT
    words = _FILLER.sub(" ", query.lower()).split()
    return " ".join(w for w in words if w not in vocabulary)


def clean_query(query: str) -> str:
    return _TRAILING_NOISE.sub("", query.strip().lower()).strip()


class MusicBrain:
    def __init__(self, catalog: Any = None, video_search: Optional[Callable[[str], list]] = None,
                 history_path: Optional[Path] = None, active_app: Callable[[], str] = lambda: "",
                 clock: Callable[[], datetime] = datetime.now) -> None:
        self.catalog = catalog
        self.video_search = video_search
        self.history_path = history_path
        self.active_app = active_app
        self.clock = clock

    # ---- history -------------------------------------------------------------

    def _recent(self) -> List[str]:
        if self.history_path is None or not self.history_path.is_file():
            return []
        try:
            return list(json.loads(self.history_path.read_text("utf-8")).get("recent", []))
        except (OSError, ValueError):
            return []

    def _remember(self, key: str) -> None:
        if self.history_path is None:
            return
        recent = [k for k in self._recent() if k != key][-19:] + [key]
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            self.history_path.write_text(json.dumps({"recent": recent, "at": time.time()}), "utf-8")
        except OSError as e:
            logger.debug(f"music history not saved: {e}")

    # ---- planning ------------------------------------------------------------

    def plan(self, query: str, site: str = "", mode: str = "play") -> Optional[PlayPlan]:
        query = clean_query(query)
        named = (site or "").strip().lower()
        if named and named not in SITES:  # soundcloud and the like: their search page
            from ..fastpath.media import build_url

            url = build_url(query, named)
            return PlayPlan(url, f"{query} on {named}", "search") if url else None
        site = SITES.get(named, "youtube")
        if site == "spotify":
            return PlayPlan(f"spotify:search:{quote(query)}", f"{query} on Spotify", "search")
        if mode == "search":
            return PlayPlan(f"https://www.youtube.com/results?search_query={quote_plus(query)}",
                            f"YouTube results for {query}", "search")
        mode_match = _MODE.match(query)
        if mode_match:  # "work mode", "party mode"
            what = mode_match.group("what")
            return self._playlist(category_of(what) or context_category(self.clock(), self.active_app()))
        if is_generic(query):  # "play some music"
            return self._playlist(context_category(self.clock(), self.active_app()))
        category = category_of(query)
        if category and not leftover(query):  # only category words: "hindi romantic songs"
            return self._playlist(category)
        # A title or an artist is in it: the exact track.
        return self._song(query) or (self._playlist(category) if category else None)

    def _song(self, query: str) -> Optional[PlayPlan]:
        if self.catalog is not None:
            found = self.catalog.search(query, limit=3)
            if found:
                song = found[0]
                self._remember(f"song:{song.video_id}")
                return PlayPlan(f"https://www.youtube.com/watch?v={song.video_id}",
                                f"{song.title} — {song.artist}" if song.artist else song.title, "song")
        if self.video_search is not None:
            from .play import best_hit

            hit = best_hit(self.video_search(query))
            if hit is not None:
                return PlayPlan(f"https://www.youtube.com/watch?v={hit.id}", hit.title, "song")
        return None

    def _playlist(self, category: str) -> Optional[PlayPlan]:
        recent = set(self._recent())
        for search in CATEGORIES.get(category, ()):
            for playlist in self._playlists(search):
                key = f"playlist:{playlist['id']}"
                if key in recent:
                    continue
                self._remember(key)
                first = self._first_track(playlist["id"])
                url = (f"https://www.youtube.com/watch?v={first}&list={playlist['id']}" if first
                       else f"https://music.youtube.com/playlist?list={playlist['id']}")
                return PlayPlan(url, f"{playlist['title']} ({category} music)", "playlist", category)
        # Every playlist found was played recently, or none was found: a song mix.
        search = CATEGORIES.get(category, (f"{category} songs",))[0]
        plan = self._song(search)
        if plan is not None:
            plan.category = category
        return plan

    def _playlists(self, search: str) -> List[Dict[str, str]]:
        yt = getattr(self.catalog, "_yt", None)
        if yt is None:
            return []
        try:
            client = yt()
            # YouTube Music's own curated playlists ("Bollywood Workout", "Midnight
            # Romance: Hindi") first; community lists - which gave a 1981 list for
            # "romantic" and ringtones - only when there are none.
            results = client.search(search, filter="featured_playlists", limit=5) or []
            if not results:
                results = client.search(search, filter="playlists", limit=5) or []
        except Exception as e:
            logger.warning(f"playlist search failed for {search!r}: {e}")
            return []
        out = []
        for item in results[:8]:
            browse = str(item.get("browseId") or "")
            pid = browse[2:] if browse.startswith("VL") else browse
            title = str(item.get("title") or search)
            if not pid or any(junk in title.lower() for junk in _JUNK):
                continue
            author = str(item.get("author") or "").lower()
            out.append({"id": pid, "title": title,
                        "official": author.startswith("youtube music") or "author" not in item})
        # YouTube Music's own curated lists first, then the search order.
        return sorted(out, key=lambda p: not p["official"])

    def _first_track(self, playlist_id: str) -> str:
        """Only for the playlist actually chosen (looking inside all five cost 2-4 s)."""
        try:
            tracks = (self.catalog._yt().get_playlist(playlist_id, limit=1) or {}).get("tracks") or []
            return str(tracks[0].get("videoId") or "") if tracks else ""
        except Exception:
            return ""
