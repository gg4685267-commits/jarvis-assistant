"""How much a notification is worth interrupting for.

§14 is explicit that forwarding everything is the wrong design, and it is
right for a reason worth writing down: an assistant that reads out every
notification gets muted, and a muted assistant misses the one that mattered.
So the cost of a false IMPORTANT is not "a little noise", it is the whole
channel.

Priority is decided by three things in order:

1. **Category.** An incoming call is URGENT no matter who it is from, because
   it expires in fifteen seconds. Nothing else has that property.
2. **Who.** A message from someone in the contact book with a stated
   relationship outranks one from an unknown number, and a repeat from the
   same person inside the insistence window outranks a first message - §14's
   "repeated message from important contact -> IMPORTANT".
3. **Shape.** Marketing copy has a recognisable shape (an unsubscribe hint, a
   discount, a shortened link, an all-caps burst). Matching on shape rather
   than on sender means a new spammer is caught the first time.

**Delivery mode is separate from priority** and must stay that way. Priority
is a fact about the notification; the mode is the user's standing instruction
about which facts are worth an interruption right now. Merging them would mean
re-deciding importance every time the user changes their mind about noise.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from .parser import Category, ParsedNotification


class Priority(str, Enum):
    """§14's five levels, most to least interrupting."""

    URGENT = "urgent"
    IMPORTANT = "important"
    NORMAL = "normal"
    LOW_PRIORITY = "low_priority"
    SPAM_LIKE = "spam_like"


#: Ordering for comparison. An enum of strings does not order itself, and
#: "is this at least IMPORTANT" is asked constantly.
_RANK = {
    Priority.URGENT: 4,
    Priority.IMPORTANT: 3,
    Priority.NORMAL: 2,
    Priority.LOW_PRIORITY: 1,
    Priority.SPAM_LIKE: 0,
}


def at_least(priority: Priority, floor: Priority) -> bool:
    return _RANK[priority] >= _RANK[floor]


class Mode(str, Enum):
    """§14's configurable delivery behaviour."""

    ALL = "all"
    SMART = "smart"
    IMPORTANT_ONLY = "important_only"
    URGENT_ONLY = "urgent_only"
    OFF = "off"


#: The floor each mode lets through. SMART is not in this table because it is
#: not a fixed floor - see `should_announce`.
_MODE_FLOOR = {
    Mode.ALL: Priority.SPAM_LIKE,
    Mode.IMPORTANT_ONLY: Priority.IMPORTANT,
    Mode.URGENT_ONLY: Priority.URGENT,
}

#: A second message from the same person inside this window is insistence,
#: which §14 treats as raising importance.
INSISTENCE_WINDOW = 180.0
#: How many messages from one conversation inside the window count as a burst.
BURST_THRESHOLD = 3

_SPAM_PATTERNS = (
    re.compile(r"\bunsubscribe\b|\bopt[- ]?out\b|\bstop\s+to\s+stop\b", re.I),
    re.compile(r"\b\d{1,3}%\s*(?:off|discount|cashback)\b", re.I),
    re.compile(r"\b(?:limited\s+time|act\s+now|hurry|last\s+chance|offer\s+ends)\b", re.I),
    re.compile(r"\b(?:bit\.ly|tinyurl|t\.co|short\.link)\b", re.I),
    re.compile(r"\b(?:win|won|winner|lottery|prize|claim\s+your)\b", re.I),
    re.compile(r"\b(?:loan|credit\s+card\s+offer|insurance\s+plan)\b", re.I),
)

_LOW_PRIORITY_PATTERNS = (
    re.compile(r"\b(?:update\s+available|new\s+version|install\s+now)\b", re.I),
    re.compile(r"\b(?:backup|sync(?:ing|ed)?|storage\s+(?:almost\s+)?full)\b", re.I),
    re.compile(r"\b(?:rate\s+(?:us|this\s+app)|try\s+premium|upgrade\s+to)\b", re.I),
)


@dataclass
class Classification:
    """A priority and the reasons behind it."""

    priority: Priority
    reasons: List[str] = field(default_factory=list)
    #: Whether the sender is a known contact, when a registry was consulted.
    known_contact: bool = False
    #: How many from this conversation inside the insistence window.
    recent_from_sender: int = 0

    def describe(self) -> str:
        return f"{self.priority.value} ({'; '.join(self.reasons) or 'default'})"


class NotificationClassifier:
    """Assigns a priority, and decides whether the mode lets it through."""

    def __init__(
        self,
        *,
        people=None,
        mode: Mode = Mode.SMART,
        important_contacts: Optional[List[str]] = None,
        clock=time.time,
    ) -> None:
        self.people = people
        self.mode = mode
        #: Names the user has marked as always worth interrupting for.
        self.important_contacts = {
            n.strip().lower() for n in (important_contacts or []) if n and n.strip()
        }
        self._clock = clock
        #: conversation -> timestamps, for insistence and burst detection.
        self._history: Dict[str, List[float]] = {}

    # ---- classification ----------------------------------------------------

    def classify(self, note: ParsedNotification) -> Classification:
        reasons: List[str] = []
        recent = self._note_arrival(note)

        # 1. Category first. A ringing phone outranks every other consideration.
        if note.category is Category.INCOMING_CALL:
            return Classification(
                Priority.URGENT,
                ["incoming call"],
                known_contact=self._known(note.sender),
                recent_from_sender=recent,
            )
        if note.category is Category.MISSED_CALL:
            return Classification(
                Priority.IMPORTANT,
                ["missed call"],
                known_contact=self._known(note.sender),
                recent_from_sender=recent,
            )
        if note.category in (Category.SERVICE, Category.SUMMARY):
            return Classification(
                Priority.LOW_PRIORITY,
                [f"{note.category.value} notification names nobody"],
            )
        if note.category is Category.ONGOING_CALL:
            return Classification(
                Priority.LOW_PRIORITY, ["ongoing-call chip, not an event"]
            )

        body = f"{note.raw.title} {note.raw.text}"

        # 2. Shape. Checked before "who" so a marketing message sent from a
        # number that happens to be in contacts is still recognised.
        for pattern in _SPAM_PATTERNS:
            if pattern.search(body):
                return Classification(
                    Priority.SPAM_LIKE, [f"matches marketing shape /{pattern.pattern[:28]}/"]
                )
        for pattern in _LOW_PRIORITY_PATTERNS:
            if pattern.search(body):
                return Classification(
                    Priority.LOW_PRIORITY, ["app or system housekeeping"]
                )

        if note.category in (Category.SYSTEM, Category.OTHER):
            return Classification(Priority.LOW_PRIORITY, ["not a messaging app"])

        # 3. Who.
        known = self._known(note.sender)
        marked_important = bool(
            note.sender and note.sender.strip().lower() in self.important_contacts
        )
        priority = Priority.NORMAL

        if marked_important:
            priority = Priority.IMPORTANT
            reasons.append("sender is marked important")
        elif known:
            reasons.append("sender is a known contact")

        if recent >= BURST_THRESHOLD:
            priority = Priority.IMPORTANT
            reasons.append(f"{recent} messages in {INSISTENCE_WINDOW / 60:.0f} minutes")
        elif recent >= 2 and known:
            priority = Priority.IMPORTANT
            reasons.append("repeat message from a known contact")

        if note.is_group and priority is Priority.NORMAL:
            # A group message is addressed to a room. Worth recording, rarely
            # worth interrupting for.
            priority = Priority.LOW_PRIORITY
            reasons.append("group message")

        if note.category is Category.MEDIA and priority is Priority.NORMAL:
            reasons.append("media attachment")

        return Classification(
            priority,
            reasons or ["ordinary message"],
            known_contact=known,
            recent_from_sender=recent,
        )

    # ---- delivery ----------------------------------------------------------

    def should_announce(self, note: ParsedNotification, verdict: Classification) -> bool:
        """Whether the current mode lets this one interrupt."""
        if self.mode is Mode.OFF:
            return False
        if self.mode is Mode.SMART:
            # SMART is not a floor: it lets anything genuinely important
            # through, suppresses the rest, and - the part a floor cannot
            # express - lets an ordinary message from a known contact through
            # while suppressing an identical one from a stranger.
            if at_least(verdict.priority, Priority.IMPORTANT):
                return True
            if verdict.priority is Priority.NORMAL and verdict.known_contact:
                return True
            return False
        return at_least(verdict.priority, _MODE_FLOOR[self.mode])

    def _known(self, sender: Optional[str]) -> bool:
        if not sender or self.people is None:
            return False
        try:
            resolution = self.people.resolve(sender)
        except Exception:
            return False
        return bool(getattr(resolution, "resolved", False))

    def _note_arrival(self, note: ParsedNotification) -> int:
        """Record this arrival and return how many are inside the window."""
        key = (note.conversation or note.sender or note.raw.package or "").lower()
        if not key:
            return 0
        now = self._clock()
        stamps = [t for t in self._history.get(key, []) if now - t <= INSISTENCE_WINDOW]
        stamps.append(now)
        self._history[key] = stamps
        # Bound the table: a phone running for days must not accumulate a row
        # per conversation forever.
        if len(self._history) > 500:
            cutoff = now - INSISTENCE_WINDOW
            self._history = {
                k: v for k, v in self._history.items() if v and v[-1] > cutoff
            }
        return len(stamps)

    def set_mode(self, mode: Mode) -> None:
        self.mode = mode

    def snapshot(self) -> Dict[str, object]:
        return {
            "mode": self.mode.value,
            "important_contacts": sorted(self.important_contacts),
            "tracked_conversations": len(self._history),
        }
