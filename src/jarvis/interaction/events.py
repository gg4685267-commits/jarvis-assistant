"""One shape for "something happened involving a person", whatever app it came from.

The reason this exists rather than a WhatsApp-specific record: "call the person
I just messaged" and "call the person I emailed this morning" are the same
question asked of different sources. If WhatsApp events have their own type,
every new source re-implements recency, confidence decay and entity extraction,
and the resolver grows a branch per app. One `InteractionEvent` keeps the
resolver ignorant of where a fact came from - it only ever asks "who, how
recently, how sure, and in which direction".

Two design points worth keeping:

**`content_summary` is a summary, never the message.** §25 says private message
content is not logged by default. The field holds a short redacted preview or
nothing at all; `redacted` records which of the two happened, so a later reader
can tell "no preview available" from "preview withheld". Storing the body here
would make the interaction graph the least protected copy of the most private
data on the machine.

**`confidence` is about the observation, not the person.** A notification that
names a sender outright is near-certain; a desktop-UI scrape that read a window
title is not. Keeping that separate from the resolver's own scoring means a
weak observation cannot be laundered into a strong resolution by being recent.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

#: A preview longer than this is truncated. Short enough that a glance at the
#: log cannot reconstruct a conversation, long enough to be recognisable.
MAX_SUMMARY_CHARS = 80


class Source(str, Enum):
    """Where an observation came from. §17: not limited to WhatsApp."""

    WHATSAPP = "whatsapp"
    PHONE = "phone"
    SMS = "sms"
    TELEGRAM = "telegram"
    EMAIL = "email"
    CONTACTS = "contacts"
    CALENDAR = "calendar"
    BROWSER = "browser"
    DESKTOP = "desktop"
    #: Read passively from the Windows Phone Link app's UI (no API, no ADB).
    #: A UI scrape, so observations from here carry lower confidence than a
    #: notification-listener would - the reader says so on every event.
    PHONE_LINK = "phone_link"
    #: JARVIS itself did this, so it is known rather than observed.
    JARVIS = "jarvis"


class Direction(str, Enum):
    OUTGOING = "outgoing"
    INCOMING = "incoming"
    #: Neither - opening a chat, an app coming to the foreground.
    NEUTRAL = "neutral"


class EventKind(str, Enum):
    """What happened. §6 lists the observable WhatsApp events; these generalise."""

    MESSAGE_SENT = "message_sent"
    MESSAGE_RECEIVED = "message_received"
    MESSAGE_DELIVERED = "message_delivered"
    MESSAGE_READ = "message_read"
    NOTIFICATION = "notification"
    CALL_STARTED = "call_started"
    CALL_ANSWERED = "call_answered"
    CALL_ENDED = "call_ended"
    CALL_MISSED = "call_missed"
    CONVERSATION_OPENED = "conversation_opened"
    CONTACT_INTERACTION = "contact_interaction"
    APP_FOREGROUND = "app_foreground"
    ACTION_PERFORMED = "action_performed"
    ACTION_FAILED = "action_failed"


#: Kinds that mean a person was *communicated with*, as opposed to merely
#: appearing on screen. `last_contacted_person` is drawn from these alone -
#: a notification arriving is not the user contacting anybody.
CONTACT_KINDS = frozenset(
    {
        EventKind.MESSAGE_SENT,
        EventKind.MESSAGE_RECEIVED,
        EventKind.CALL_STARTED,
        EventKind.CALL_ANSWERED,
        EventKind.CALL_ENDED,
        EventKind.CONTACT_INTERACTION,
    }
)

#: Kinds the user themselves initiated. "the person I just messaged" means one
#: of these and nothing else - an incoming message is a different question.
USER_INITIATED_KINDS = frozenset(
    {
        EventKind.MESSAGE_SENT,
        EventKind.CALL_STARTED,
        EventKind.CONVERSATION_OPENED,
    }
)

_WHITESPACE = re.compile(r"\s+")

#: Anything matching these is never kept as a preview even in redacted form.
#: A one-time code or a card number in a notification preview is exactly the
#: string that must not end up in a durable local store.
_NEVER_PREVIEW = re.compile(
    r"\b(?:\d[ -]?){12,19}\b"  # card-shaped
    r"|\b\d{4,8}\b\s*(?:is your|otp|code|verification)"
    # A credential is whatever follows the label, not whatever digits
    # follow it. The first version of this required a run of digits and
    # so let "password: hunter2" straight through - found by the test,
    # not by reading it. Any non-space run after the label is the secret.
    r"|(?:otp|code|password|passcode|pin|cvv|secret)\s*(?:is\b|:|=)\s*\S+",
    re.IGNORECASE,
)


def summarize(text: Optional[str], *, allow_preview: bool = False) -> tuple:
    """Turn raw message text into what may safely be stored.

    Returns `(summary, redacted)`. With `allow_preview` false - the default,
    per §25 - nothing of the body survives except its length in words, which
    is enough for "he sent a long message" and useless to an attacker.
    """
    if not text:
        return None, False
    cleaned = _WHITESPACE.sub(" ", text).strip()
    if not cleaned:
        return None, False
    if not allow_preview or _NEVER_PREVIEW.search(cleaned):
        words = len(cleaned.split())
        return f"[{words} word message]", True
    if len(cleaned) > MAX_SUMMARY_CHARS:
        return cleaned[: MAX_SUMMARY_CHARS - 1] + "…", False
    return cleaned, False


@dataclass
class InteractionEvent:
    """One observed interaction, from any source. §3's schema, made concrete."""

    kind: EventKind
    source: Source
    #: The person this was with, as the source named them. Not yet resolved to
    #: a canonical contact - `entity_id` carries that once it is known.
    entity: Optional[str] = None
    #: Canonical `Person.id` once `PersonRegistry` has resolved `entity`.
    entity_id: Optional[str] = None
    direction: Direction = Direction.NEUTRAL
    application: Optional[str] = None
    #: `time.time()`. Wall clock, because these are compared against the user
    #: saying "just now" and must survive a process restart.
    timestamp: float = field(default_factory=time.time)
    #: How sure the *observation* is. See the module docstring.
    confidence: float = 1.0
    #: Which device saw it. §7 makes this meaningful; before that it is "pc".
    device: str = "pc"
    conversation_id: Optional[str] = None
    content_summary: Optional[str] = None
    redacted: bool = False
    #: Source-specific extras. Never message bodies.
    meta: Dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @property
    def age_seconds(self) -> float:
        return max(0.0, time.time() - self.timestamp)

    @property
    def names_a_person(self) -> bool:
        """Whether this event can contribute a candidate at all."""
        return bool(self.entity and self.entity.strip())

    def describe(self) -> str:
        """One line a human can check the resolver's reasoning against."""
        who = self.entity or "someone"
        age = self.age_seconds
        when = f"{age:.0f}s ago" if age < 120 else f"{age / 60:.0f}m ago"
        return (
            f"{self.kind.value} {self.direction.value} {who} "
            f"via {self.source.value} {when} (confidence {self.confidence:.2f})"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "source": self.source.value,
            "entity": self.entity,
            "entity_id": self.entity_id,
            "direction": self.direction.value,
            "application": self.application,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "device": self.device,
            "conversation_id": self.conversation_id,
            "content_summary": self.content_summary,
            "redacted": self.redacted,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "InteractionEvent":
        """Rebuild from storage, tolerating rows written by an older version.

        Unknown enum values become the closest safe default rather than
        raising: one unreadable row must not take the whole graph down with
        it, for the same reason `load_contacts` skips a bad record alone.
        """

        def _enum(cls_, value, default):
            try:
                return cls_(value)
            except (ValueError, TypeError):
                return default

        return cls(
            kind=_enum(EventKind, row.get("kind"), EventKind.CONTACT_INTERACTION),
            source=_enum(Source, row.get("source"), Source.DESKTOP),
            entity=row.get("entity"),
            entity_id=row.get("entity_id"),
            direction=_enum(Direction, row.get("direction"), Direction.NEUTRAL),
            application=row.get("application"),
            timestamp=float(row.get("timestamp") or 0.0),
            confidence=float(row.get("confidence") or 0.0),
            device=row.get("device") or "pc",
            conversation_id=row.get("conversation_id"),
            content_summary=row.get("content_summary"),
            redacted=bool(row.get("redacted")),
            meta=row.get("meta") or {},
            id=row.get("id") or uuid.uuid4().hex[:12],
        )
