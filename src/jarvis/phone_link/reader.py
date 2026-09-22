"""Read the Windows Phone Link window through UIA, and never touch it.

Phone Link (Microsoft.YourPhone / PhoneExperienceHost.exe) mirrors a phone's
notifications, messages and calls into a desktop window, over Bluetooth and a
Microsoft account. It exposes no API - not to us, not to anyone. So the only
way to turn "my phone is on the PC" into context JARVIS can use, without ADB
and without USB debugging, is to *read the window*: walk its accessibility tree
and take the text that is already on screen.

This module does exactly that and nothing more. Three boundaries hold it there:

**Zero ADB.** Nothing here imports `jarvis.phone`, spins a bridge, or shells to
adb. The only dependency is `control.uia.UIAChannel`, and only its read surface.

**Strictly read-only, structurally.** The reader calls `list_elements` and
`read_text`. It never calls `invoke`, `set_value`, or anything that moves a
cursor, presses a key, or changes app state - and a test greps this file to
prove those calls are absent, so read-only is a checked property, not a promise
in a docstring. Phone Link *can* send messages and place calls from its UI;
this reader cannot reach any of that, by construction.

**Targeted and cheap.** A full UIA descendant walk of a busy window is slow and
can stall the UI thread, so the traversal is bounded (`max_items`), filtered to
textual control types before anything else is done with a node, and the window
title that actually resolved is cached - the next snapshot does not re-probe
every candidate title. Latency is measured in the verification script.

What it does not do: parse perfectly. A blind scrape of a third-party UI yields
text without a schema, so `notifications()` is an honest heuristic and every
event it emits carries a low, explicit confidence. It is context, not ground
truth, and the interaction graph already treats source confidence as a
first-class input for exactly this reason.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from ..interaction.events import Direction, EventKind, InteractionEvent, Source, summarize

logger = logging.getLogger("jarvis.phone_link")

#: Window titles Phone Link ships under, most current first. Localised builds
#: differ; the reader tries each and remembers which one answered.
WINDOW_TITLES: Tuple[str, ...] = ("Phone Link", "Your Phone", "Link to Windows")

#: Control types that carry text worth reading. Everything else in the tree is
#: skipped before it is even described, which is most of the cost saved.
TEXTUAL_TYPES: frozenset = frozenset(
    {"Text", "ListItem", "Document", "Group", "DataItem", "TreeItem",
     "Hyperlink", "Edit", "Header", "HeaderItem"}
)

#: A cap on the walk. Phone Link's window is small; a few hundred nodes covers
#: the visible notifications and the open conversation without risking a stall.
DEFAULT_MAX_ITEMS = 300

#: App names that anchor a notification parse. Deliberately DISTINCTIVE only.
#:
#: Phone Link labels SMS "Messages" and calls "Calls" - the very words it also
#: uses for its left-nav, and a blind scrape cannot tell the nav label from the
#: notification header. Anchoring on those would attribute a random nav item to
#: a person. So the generic, nav-colliding names are left out: a notification
#: whose app cannot be identified with confidence is not emitted at all, the
#: same way the rest of this project prefers a missing fact to a wrong one. The
#: cost is that a bare SMS thread may not parse; the alternative is worse.
_KNOWN_APPS = {
    "whatsapp": "whatsapp", "whatsapp business": "whatsapp",
    "telegram": "telegram", "gmail": "email", "outlook": "email",
    "instagram": "instagram", "messenger": "messenger", "signal": "signal",
}

#: Lines that are chrome, not content - nav labels, buttons, status. Dropped so
#: they do not masquerade as messages.
_CHROME = re.compile(
    r"^(messages|calls|photos|apps|notifications|home|settings|search|"
    r"send|call|dismiss|reply|more|new message|minimize|maximize|close|"
    r"type a message|search contacts|recent|favorites|back|refresh)$",
    re.IGNORECASE,
)

_WS = re.compile(r"\s+")

#: A UI scrape is a weaker observation than a notification listener. This is the
#: ceiling on the confidence any event from this source carries.
SCRAPE_CONFIDENCE = 0.55


@dataclass
class ScrapedLine:
    """One textual node, as read from the tree. Never edited, only reported."""

    text: str
    control_type: str
    automation_id: str = ""

    @property
    def is_chrome(self) -> bool:
        return bool(_CHROME.match(self.text.strip()))


@dataclass
class PhoneLinkNotification:
    """A best-effort parse of one mirrored notification. Heuristic by nature."""

    app: str
    sender: Optional[str]
    preview: Optional[str]
    raw: str
    confidence: float = SCRAPE_CONFIDENCE

    @property
    def names_a_person(self) -> bool:
        return bool(self.sender)


@dataclass
class PhoneLinkSnapshot:
    """Everything one passive read saw, and whether it saw anything at all."""

    available: bool
    window_title: Optional[str]
    backend: str
    lines: List[ScrapedLine] = field(default_factory=list)
    reason: str = ""
    scrape_ms: float = 0.0

    @property
    def content_lines(self) -> List[str]:
        """Textual content with chrome and duplicates removed, in order."""
        out: List[str] = []
        seen = set()
        for line in self.lines:
            text = _WS.sub(" ", line.text).strip()
            if not text or line.is_chrome or text.lower() in seen:
                continue
            seen.add(text.lower())
            out.append(text)
        return out

    def describe(self) -> str:
        if not self.available:
            return f"Phone Link unavailable: {self.reason}"
        return (
            f"Phone Link '{self.window_title}' via {self.backend}: "
            f"{len(self.content_lines)} content line(s) in {self.scrape_ms:.1f} ms"
        )


class PhoneLinkReader:
    """Passive context from the Phone Link window. Reads; never acts."""

    def __init__(
        self,
        channel=None,
        *,
        titles: Sequence[str] = WINDOW_TITLES,
        max_items: int = DEFAULT_MAX_ITEMS,
    ) -> None:
        if channel is None:
            from ..control.uia import UIAChannel

            channel = UIAChannel("auto")
        self._channel = channel
        self._titles = tuple(titles)
        self._max_items = int(max_items)
        #: The title that last resolved. Cached so a repeat scrape does not
        #: re-probe every candidate - the tight selector cache the design asks
        #: for. Invalidated only when a scrape comes back empty.
        self._resolved_title: Optional[str] = None

    # ---- availability ------------------------------------------------------

    def available(self) -> bool:
        try:
            return bool(self._channel.available())
        except Exception:
            return False

    @property
    def backend(self) -> str:
        try:
            return self._channel.backend_name
        except Exception:
            return "none"

    # ---- the read ----------------------------------------------------------

    def snapshot(self) -> PhoneLinkSnapshot:
        """One bounded, targeted, read-only pass over the Phone Link window."""
        started = time.perf_counter()

        if not self.available():
            return PhoneLinkSnapshot(
                available=False, window_title=None, backend=self.backend,
                reason="no UIA backend is available on this machine",
            )

        titles = ((self._resolved_title,) if self._resolved_title else ()) + self._titles
        for title in titles:
            if title is None:
                continue
            elements = self._read_window(title)
            if elements:
                self._resolved_title = title
                elapsed = (time.perf_counter() - started) * 1000
                return PhoneLinkSnapshot(
                    available=True, window_title=title, backend=self.backend,
                    lines=elements, scrape_ms=elapsed,
                )

        # Nothing answered - the window is probably closed. Drop the cache so
        # the next call re-probes rather than trusting a title that went away.
        self._resolved_title = None
        return PhoneLinkSnapshot(
            available=True, window_title=None, backend=self.backend,
            reason="Phone Link window not found (is it open and connected?)",
            scrape_ms=(time.perf_counter() - started) * 1000,
        )

    def _read_window(self, title: str) -> List[ScrapedLine]:
        """List a window's textual controls, filtered before anything else."""
        try:
            elements = self._channel.list_elements(title, self._max_items)
        except Exception as e:
            logger.debug("list_elements(%r) failed: %s", title, e)
            return []
        lines: List[ScrapedLine] = []
        for element in elements:
            ctype = getattr(element, "control_type", "")
            if ctype not in TEXTUAL_TYPES:
                continue
            name = (getattr(element, "name", "") or "").strip()
            if not name:
                continue
            lines.append(
                ScrapedLine(
                    text=name,
                    control_type=ctype,
                    automation_id=getattr(element, "automation_id", "") or "",
                )
            )
        return lines

    # ---- interpretation (heuristic, low-confidence by contract) ------------

    def notifications(self, snapshot: Optional[PhoneLinkSnapshot] = None) -> List[PhoneLinkNotification]:
        """Best-effort parse of the scraped lines into notifications.

        Deliberately conservative: it recognises a known app name, then treats
        the next content line as a sender and the one after as a preview. A
        blind UI carries no schema, so this is a guess and says so - every
        result caps at SCRAPE_CONFIDENCE.
        """
        snap = snapshot or self.snapshot()
        if not snap.available or not snap.window_title:
            return []

        lines = snap.content_lines
        out: List[PhoneLinkNotification] = []
        i = 0
        while i < len(lines):
            app_key = lines[i].strip().lower()
            app = _KNOWN_APPS.get(app_key)
            if app is None:
                i += 1
                continue
            sender = lines[i + 1] if i + 1 < len(lines) else None
            preview_raw = lines[i + 2] if i + 2 < len(lines) else None
            # A "sender" that is itself an app name or chrome is not a person.
            if sender and sender.strip().lower() in _KNOWN_APPS:
                sender = None
            out.append(
                PhoneLinkNotification(
                    app=app,
                    sender=sender,
                    preview=preview_raw,
                    raw=" / ".join(x for x in (lines[i], sender, preview_raw) if x),
                )
            )
            i += 3 if preview_raw else 2
        return out

    def to_events(
        self, snapshot: Optional[PhoneLinkSnapshot] = None, *, allow_preview: bool = False
    ) -> List[InteractionEvent]:
        """Turn parsed notifications into InteractionEvents for the graph.

        Same shape every other source produces, so "the person who messaged me"
        works identically whether the observation came from a notification
        listener, the ADB bridge, or this scrape - only the confidence differs.
        Bodies are redacted by default, per the project's privacy rule.
        """
        events: List[InteractionEvent] = []
        for note in self.notifications(snapshot):
            if not note.names_a_person:
                continue
            preview, redacted = summarize(note.preview, allow_preview=allow_preview)
            events.append(
                InteractionEvent(
                    kind=EventKind.MESSAGE_RECEIVED,
                    source=Source.PHONE_LINK,
                    entity=note.sender,
                    direction=Direction.INCOMING,
                    application=note.app,
                    confidence=note.confidence,
                    device="phone-link",
                    content_summary=preview,
                    redacted=redacted,
                    meta={"scrape": True, "app": note.app},
                )
            )
        return events

    def snapshot_dict(self) -> dict:
        """A JSON-able view for the verification script and the HUD."""
        snap = self.snapshot()
        return {
            "available": snap.available,
            "window_title": snap.window_title,
            "backend": snap.backend,
            "reason": snap.reason,
            "scrape_ms": round(snap.scrape_ms, 2),
            "content_lines": snap.content_lines,
            "notifications": [
                {"app": n.app, "sender": n.sender, "preview": n.preview,
                 "confidence": n.confidence}
                for n in self.notifications(snap)
            ],
        }
