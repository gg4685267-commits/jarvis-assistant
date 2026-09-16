"""Incremental live screen state and a cost-ordered escalation policy.

The old loop was: screenshot, send to a model, forget, repeat next turn. That is
slow (seconds per turn), expensive (a vision call every time), and amnesiac -
it re-derives "what app is this" from pixels even when nothing moved.

This module keeps the screen as *state that persists between turns* rather
than a fact re-derived each time:

    LiveScreenState  holds the current ScreenState and the ScreenDelta since
                      the previous one, plus a small cache of layouts already
                      understood (so a screen seen before is not re-analysed).

    EscalationPolicy  given a delta (and optionally a question), picks the
                      CHEAPEST sensor that can answer it: EVENT < UIA < OCR <
                      VISION. Vision - a model call, seconds and tokens - is
                      reserved for a layout that is both unfamiliar and has
                      changed substantially, or a question that is genuinely
                      about pixels (colour, icon, chart...).

The measurable win is `EscalationPolicy.stats()["vision_calls_avoided"]`: on
an ordinary session (typing, scrolling, switching tabs) it should be nearly
every sample, because almost nothing actually requires a vision call.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("jarvis.perception.screen_state")

#: Valid values for ScreenState.source, cheapest to most expensive.
_SOURCES = ("event", "uia", "ocr", "vision")

#: How many understood layouts to remember. Small and bounded on purpose - this
#: is a cache, not a history; an unbounded one is a memory leak.
DEFAULT_CACHE_SIZE = 32

#: Default fraction of tracked signals that must have changed, on top of an
#: unfamiliar (cache-miss) layout, before VISION is considered justified. Set
#: below the text+layout ceiling (0.25+0.20=0.45) - an app/window change is
#: already routed to EVENT before this is even consulted, so VISION only ever
#: needs to catch "same window, new-looking content" cases.
DEFAULT_UNFAMILIAR_RATIO_THRESHOLD = 0.4


def _hash(*parts: str) -> str:
    """Cheap, stable content signature - same idea as screen.py's pixel digest,
    applied to text/layout content instead of raw pixels."""
    joined = "\x1f".join(p or "" for p in parts)
    if not joined:
        return ""
    return hashlib.blake2b(joined.encode("utf-8", "ignore"), digest_size=12).hexdigest()


@dataclass(frozen=True)
class WindowSnapshot:
    """One window, as it looked at one moment."""

    title: str
    process: str
    handle: int = 0
    rect: Tuple[int, int, int, int] = (0, 0, 0, 0)
    is_foreground: bool = False
    at: datetime = field(default_factory=datetime.now)


@dataclass
class ScreenState:
    """What was true on screen at one moment, built incrementally.

    `text_hash` / `layout_hash` are content signatures, not the content itself
    - the point of this module is to compare cheaply without re-reading or
    re-sending the underlying text/pixels every turn.
    """

    active_window: Optional[WindowSnapshot] = None
    windows: Tuple[WindowSnapshot, ...] = field(default_factory=tuple)
    ocr_text: Optional[str] = None
    uia_elements: Tuple[str, ...] = field(default_factory=tuple)
    text_hash: str = ""
    layout_hash: str = ""
    captured_at: datetime = field(default_factory=datetime.now)
    #: Where this state came from: "event" | "uia" | "ocr" | "vision".
    source: str = "event"

    def __post_init__(self) -> None:
        if self.source not in _SOURCES:
            raise ValueError(f"unknown ScreenState.source: {self.source!r}")

    @staticmethod
    def compute_text_hash(ocr_text: Optional[str], uia_elements: Tuple[str, ...]) -> str:
        return _hash(ocr_text or "", "\x1e".join(uia_elements))

    @staticmethod
    def compute_layout_hash(windows: Tuple[WindowSnapshot, ...]) -> str:
        return _hash("|".join(f"{w.process}:{w.title}:{w.rect}" for w in windows))

    def summary(self) -> str:
        if self.active_window is None:
            return "unknown window"
        return f"{self.active_window.process} - {self.active_window.title}"


@dataclass
class ScreenDelta:
    """What changed between two ScreenStates, and by how much."""

    app_changed: bool = False
    window_changed: bool = False
    text_changed: bool = False
    layout_changed: bool = False
    appeared: Tuple[str, ...] = field(default_factory=tuple)
    disappeared: Tuple[str, ...] = field(default_factory=tuple)
    #: 0.0-1.0 weighted mix of the four booleans above. See LiveScreenState._ratio.
    changed_ratio: float = 0.0
    #: Was the new layout_hash already in the visual cache? Feeds VISION
    #: escalation: an unfamiliar layout is worth a closer look, a familiar one
    #: is not, however much text moved around inside it.
    layout_known: bool = True

    @property
    def changed(self) -> bool:
        return bool(
            self.app_changed
            or self.window_changed
            or self.text_changed
            or self.layout_changed
            or self.appeared
            or self.disappeared
        )

    def summary(self) -> str:
        if not self.changed:
            return "no change"
        parts = []
        if self.app_changed:
            parts.append("app changed")
        elif self.window_changed:
            parts.append("window changed")
        if self.text_changed:
            parts.append("text changed")
        if self.layout_changed:
            parts.append("layout changed")
        if self.appeared:
            parts.append(f"{len(self.appeared)} window(s) appeared")
        if self.disappeared:
            parts.append(f"{len(self.disappeared)} window(s) disappeared")
        return f"{', '.join(parts)} (ratio={self.changed_ratio:.2f})"


class VisualCache:
    """Bounded cache of layout_hash -> "understanding" (whatever the caller
    stored last time this layout was analysed - a description, a UIA map...).

    LRU by access, so a layout the user keeps returning to (their editor,
    their browser) stays warm and a one-off dialog ages out.
    """

    def __init__(self, max_size: int = DEFAULT_CACHE_SIZE):
        self.max_size = max_size
        self._store: "OrderedDict[str, Any]" = OrderedDict()

    def contains(self, layout_hash: str) -> bool:
        return bool(layout_hash) and layout_hash in self._store

    def get(self, layout_hash: str) -> Tuple[bool, Any]:
        """Returns (hit, understanding). understanding is None on a miss."""
        if layout_hash and layout_hash in self._store:
            self._store.move_to_end(layout_hash)
            return True, self._store[layout_hash]
        return False, None

    def put(self, layout_hash: str, understanding: Any) -> None:
        if not layout_hash:
            return
        self._store[layout_hash] = understanding
        self._store.move_to_end(layout_hash)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


class LiveScreenState:
    """Holds the current ScreenState and the delta from the previous one.

    Nothing here re-reads the screen - it only compares states it is given,
    which is what makes updates cheap enough to run every turn.
    """

    def __init__(self, cache_size: int = DEFAULT_CACHE_SIZE):
        self._current: Optional[ScreenState] = None
        self._delta: Optional[ScreenDelta] = None
        self._cache = VisualCache(max_size=cache_size)
        self._updates = 0
        self._cache_hits = 0
        self._cache_misses = 0

    # ---- update / read -------------------------------------------------

    def update(self, state: ScreenState) -> ScreenDelta:
        """Fold in a newly-observed state, returning what changed."""
        previous = self._current
        delta = self._diff(previous, state)
        self._current = state
        self._delta = delta
        self._updates += 1
        return delta

    def current(self) -> Optional[ScreenState]:
        return self._current

    def delta(self) -> Optional[ScreenDelta]:
        return self._delta

    # ---- visual cache ----------------------------------------------------

    def cache_get(self, layout_hash: str) -> Optional[Any]:
        """Look up a previously-recorded understanding of this layout.

        Counted in stats() - this is the "did we avoid re-analysing" number.
        """
        hit, understanding = self._cache.get(layout_hash)
        if hit:
            self._cache_hits += 1
        else:
            self._cache_misses += 1
        return understanding

    def cache_put(self, layout_hash: str, understanding: Any) -> None:
        self._cache.put(layout_hash, understanding)

    def stats(self) -> Dict[str, int]:
        return {
            "updates": self._updates,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    # ---- diffing -----------------------------------------------------------

    def _diff(self, previous: Optional[ScreenState], current: ScreenState) -> ScreenDelta:
        prev_app = previous.active_window.process if previous and previous.active_window else None
        cur_app = current.active_window.process if current.active_window else None
        app_changed = prev_app != cur_app

        prev_win = self._window_key(previous)
        cur_win = self._window_key(current)
        window_changed = (not app_changed) and prev_win != cur_win

        text_changed = (previous.text_hash if previous else "") != current.text_hash
        layout_changed = (previous.layout_hash if previous else "") != current.layout_hash

        before = {w.title for w in (previous.windows if previous else ())}
        after = {w.title for w in current.windows}
        appeared = tuple(sorted(after - before))
        disappeared = tuple(sorted(before - after))

        changed_ratio = self._ratio(app_changed, window_changed, text_changed, layout_changed)
        # A peek, not a lookup: this must not itself count as a cache hit/miss,
        # since it's bookkeeping for the delta, not a request to "understand".
        layout_known = self._cache.contains(current.layout_hash) if current.layout_hash else False

        return ScreenDelta(
            app_changed=app_changed,
            window_changed=window_changed,
            text_changed=text_changed,
            layout_changed=layout_changed,
            appeared=appeared,
            disappeared=disappeared,
            changed_ratio=changed_ratio,
            layout_known=layout_known,
        )

    @staticmethod
    def _window_key(state: Optional[ScreenState]):
        if state is None or state.active_window is None:
            return None
        w = state.active_window
        return (w.process, w.title, w.handle)

    @staticmethod
    def _ratio(app_changed: bool, window_changed: bool, text_changed: bool, layout_changed: bool) -> float:
        """Weighted mix of the four change flags, weights summing to 1.0.
        App identity matters most (0.4), then text (0.25), layout shape (0.2),
        window title (0.15)."""
        return (
            0.40 * app_changed
            + 0.15 * window_changed
            + 0.25 * text_changed
            + 0.20 * layout_changed
        )


class Escalation(str, Enum):
    """Sensors to consult, cheapest first. See module docstring."""

    NONE = "none"
    EVENT = "event"
    UIA = "uia"
    OCR = "ocr"
    VISION = "vision"


#: Questions about a concrete control - answerable from the accessibility tree.
_UIA_KEYWORDS = re.compile(
    r"\b(button|click|checkbox|menu|link|field|dropdown|tab|toggle|control|"
    r"element|widget|checked|enabled|disabled|selected)\b"
)

#: Questions that are genuinely about pixels - nothing cheaper can answer these.
_VISUAL_KEYWORDS = re.compile(
    r"\b(look|image|picture|screenshot|colou?r|chart|diagram|icon|photo|logo|"
    r"graph|layout|design|visual)\b"
)


class EscalationPolicy:
    """Picks the cheapest sensor that can plausibly answer, given a delta.

    Rules (cheapest to most expensive):
      - nothing changed and no question was asked -> NONE
      - the app or window changed -> EVENT already says enough
      - a question about a concrete control -> UIA
      - text changed -> UIA if available, else OCR
      - an UNFAMILIAR layout (cache miss) that changed substantially -> VISION
      - a genuinely visual/semantic question -> VISION
      - otherwise -> NONE
    """

    def __init__(self, unfamiliar_ratio_threshold: float = DEFAULT_UNFAMILIAR_RATIO_THRESHOLD):
        self.unfamiliar_ratio_threshold = unfamiliar_ratio_threshold
        self._counts: Dict[Escalation, int] = {level: 0 for level in Escalation}
        self._total = 0
        self.logger = logger

    def decide(
        self,
        delta: Optional[ScreenDelta],
        question: Optional[str] = None,
        uia_available: bool = True,
    ) -> Escalation:
        result = self._decide(delta, (question or "").lower(), uia_available)
        self._counts[result] += 1
        self._total += 1
        return result

    def _decide(self, delta: Optional[ScreenDelta], q: str, uia_available: bool) -> Escalation:
        if delta is None:
            return Escalation.NONE
        if not delta.changed and not q:
            return Escalation.NONE
        if delta.app_changed or delta.window_changed:
            return Escalation.EVENT
        # An explicit question drives the choice first: a genuinely visual
        # question (colour, icon...) needs VISION no matter what text did, and
        # a control question needs UIA even if text also happened to change.
        if q and _VISUAL_KEYWORDS.search(q):
            return Escalation.VISION
        if q and _UIA_KEYWORDS.search(q):
            return Escalation.UIA if uia_available else Escalation.OCR
        # No question pinning the answer - fall back to what the delta itself
        # implies. An unfamiliar, heavily-changed layout is checked before the
        # generic text-changed case, since that is the one unprompted signal
        # worth a vision call; ordinary text churn in a known layout is not.
        if not delta.layout_known and delta.changed_ratio >= self.unfamiliar_ratio_threshold:
            return Escalation.VISION
        if delta.text_changed:
            return Escalation.UIA if uia_available else Escalation.OCR
        return Escalation.NONE

    def stats(self) -> Dict[str, Any]:
        vision = self._counts[Escalation.VISION]
        avoided = self._total - vision
        ratio = (avoided / self._total) if self._total else 1.0
        return {
            "by_level": {level.value: count for level, count in self._counts.items()},
            "total": self._total,
            "vision_calls_avoided": avoided,
            "vision_calls_avoided_ratio": round(ratio, 4),
        }
