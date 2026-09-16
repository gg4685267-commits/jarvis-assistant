"""Turning "play X on Y" into one URL instead of three page interactions.

The fast way to search a media site is not to drive its search box. Typing
into a page costs a navigation, a render, a focus, a keystroke sequence, a
debounce wait and a hit test - and every one of those is a place the DOM can
have changed since the recipe was written. Every site here accepts the same
query as a URL parameter, which is one round trip and nothing to break.

So `play` resolves to `browser_navigate` with a constructed URL. Our share of
that is microseconds. What remains is the site's own latency - YouTube taking
300-900 ms to return results and another 400-1500 ms to start a video - and no
architecture on this machine changes that. The honest claim is that JARVIS adds
nothing measurable to it, not that playing a song is instant.

**These URLs land on search results, not on playback.** Search is a stable,
documented, parameterised surface; auto-play requires a video id nobody has
yet, and guessing one plays the wrong thing. The click that starts the video is
a separate step, and a wrong search costs a page view while a wrong video id
costs the user their attention.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
from urllib.parse import quote_plus

#: Site -> URL template taking one `{q}` placeholder. Add a site by adding a
#: line; nothing else knows about the list. Only sites whose search parameter
#: is a documented, stable part of the URL belong here - a template guessed
#: from watching a page is a silent breakage waiting for a redesign.
MEDIA_SITES: Dict[str, str] = {
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "yt": "https://www.youtube.com/results?search_query={q}",
    "spotify": "https://open.spotify.com/search/{q}",
    "soundcloud": "https://soundcloud.com/search?q={q}",
}

#: Where "play X" goes when no site was named.
DEFAULT_SITE = "youtube"


def known_site(name: str) -> bool:
    return str(name or "").strip().lower() in MEDIA_SITES


def build_url(query: str, site: str = "") -> Optional[str]:
    """A search URL for `query` on `site`, or None if either is unusable.

    None rather than a guess: an unknown site is a request this table cannot
    serve, and defaulting a named-but-unknown site to YouTube would quietly
    play a song somewhere the user did not ask for.
    """
    cleaned = str(query or "").strip()
    if not cleaned:
        return None

    chosen = str(site or "").strip().lower() or DEFAULT_SITE
    template = MEDIA_SITES.get(chosen)
    if template is None:
        return None
    return template.format(q=quote_plus(cleaned))


def resolve(slots: Dict[str, str]) -> Tuple[Optional[str], str]:
    """Map a `play` intent's slots to (url, reason).

    Returns the reason alongside so a caller that gets None can say which half
    was the problem rather than reporting a generic failure.
    """
    query = slots.get("query", "")
    site = slots.get("app", "")

    if not str(query).strip():
        return None, "no track or artist named"
    if site and not known_site(site):
        return None, f"no URL template for {site!r}"

    url = build_url(query, site)
    if url is None:
        return None, "could not build a search URL"
    return url, f"search {site or DEFAULT_SITE} for {query!r}"
