"""Not saying the same thing twice.

`dumpsys notification` reports *currently posted* notifications, so every
sweep re-reports everything still on the shade. Without this, leaving one
WhatsApp message unread would have JARVIS announce it every poll interval
until it was dismissed - which is the single fastest way to get an assistant
switched off.

Three distinct kinds of duplicate, which need three different answers:

**The same notification, re-read.** Same key, same content. Suppressed
silently and forever - there is nothing new here.

**The same notification, updated.** WhatsApp rewrites one notification in
place as messages arrive, so the key is stable and the body changes ("Hey" ->
"Hey / are you free?"). This is *new information* and must pass, or the second
message is never mentioned. Keyed on content, not on identity.

**A burst from one conversation.** Six messages in twenty seconds are six real
notifications and one interruption. `burst_of` reports how many are pending
for a conversation so the caller can say "Rahul sent six messages" instead of
saying "Rahul sent a message" six times.

**Why the window is time-based and bounded.** A dismissed-and-reposted
notification an hour later is a new event and should be announced. A set that
never forgets would suppress it, and a set that forgets everything on a timer
would re-announce what is still on screen. So entries expire on age and are
refreshed whenever they are seen again.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .parser import ParsedNotification

#: An entry not seen for this long is forgotten, so the same notification
#: posted again much later counts as new.
DEFAULT_TTL = 6 * 3600.0

#: Messages from one conversation inside this window are one burst.
BURST_WINDOW = 45.0

MAX_ENTRIES = 3000


def fingerprint(note: ParsedNotification) -> str:
    """What makes this notification *this* notification.

    Deliberately includes the body. Two notifications with the same key and
    different text are different events (see the module docstring), and a
    fingerprint over the key alone would swallow every follow-up message in a
    conversation.
    """
    parts = (
        note.raw.package or "",
        note.raw.key or "",
        note.conversation or "",
        note.sender or "",
        note.raw.title or "",
        note.raw.text or "",
    )
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8", "replace"))
    return digest.hexdigest()[:20]


@dataclass
class SeenEntry:
    first_seen: float
    last_seen: float
    count: int = 1


@dataclass
class DedupVerdict:
    """Whether to announce, and what the caller should say if it does."""

    fresh: bool
    fingerprint: str
    #: How many unannounced notifications this conversation has, including
    #: this one. 1 for an ordinary single message.
    burst_size: int = 1
    reason: str = ""

    @property
    def is_burst(self) -> bool:
        return self.burst_size > 1


class Deduplicator:
    """Remembers what has already been seen, for as long as that is useful."""

    def __init__(self, *, ttl: float = DEFAULT_TTL, clock=time.time) -> None:
        self.ttl = ttl
        self._clock = clock
        self._seen: Dict[str, SeenEntry] = {}
        #: conversation -> timestamps of fresh notifications, for bursts.
        self._bursts: Dict[str, List[float]] = {}
        self.suppressed = 0
        self.passed = 0

    def check(self, note: ParsedNotification) -> DedupVerdict:
        """Decide on one notification and record it."""
        now = self._clock()
        self._expire(now)
        key = fingerprint(note)

        entry = self._seen.get(key)
        if entry is not None:
            entry.last_seen = now
            entry.count += 1
            self.suppressed += 1
            return DedupVerdict(
                fresh=False,
                fingerprint=key,
                reason=f"seen {entry.count} times since {now - entry.first_seen:.0f}s ago",
            )

        self._seen[key] = SeenEntry(first_seen=now, last_seen=now)
        self.passed += 1
        if len(self._seen) > MAX_ENTRIES:
            self._trim()

        conversation = (note.conversation or note.sender or note.raw.package or "").lower()
        burst = 1
        if conversation:
            stamps = [t for t in self._bursts.get(conversation, []) if now - t <= BURST_WINDOW]
            stamps.append(now)
            self._bursts[conversation] = stamps
            burst = len(stamps)

        return DedupVerdict(
            fresh=True,
            fingerprint=key,
            burst_size=burst,
            reason="not seen before",
        )

    def burst_of(self, conversation: str) -> int:
        """How many fresh notifications this conversation has in the window."""
        now = self._clock()
        stamps = [
            t for t in self._bursts.get((conversation or "").lower(), [])
            if now - t <= BURST_WINDOW
        ]
        return len(stamps)

    def forget(self, note: ParsedNotification) -> bool:
        """Drop one entry, so the same notification would be announced again."""
        return self._seen.pop(fingerprint(note), None) is not None

    def clear(self) -> None:
        self._seen.clear()
        self._bursts.clear()

    def _expire(self, now: float) -> None:
        if not self._seen:
            return
        stale = [k for k, e in self._seen.items() if now - e.last_seen > self.ttl]
        for key in stale:
            del self._seen[key]
        if self._bursts:
            cutoff = now - BURST_WINDOW
            self._bursts = {
                k: [t for t in v if t > cutoff]
                for k, v in self._bursts.items()
                if v and v[-1] > cutoff
            }

    def _trim(self) -> None:
        """Over the cap: drop the least recently seen half."""
        ordered = sorted(self._seen.items(), key=lambda kv: kv[1].last_seen)
        for key, _ in ordered[: len(ordered) // 2]:
            del self._seen[key]

    def snapshot(self) -> Dict[str, object]:
        return {
            "tracked": len(self._seen),
            "conversations": len(self._bursts),
            "passed": self.passed,
            "suppressed": self.suppressed,
        }
