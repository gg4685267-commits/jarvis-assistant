"""Parse, deduplicate, prioritise, record - in that order, once per notification.

The order is not arbitrary. Deduplication must come before classification
because classification has memory: `NotificationClassifier` counts arrivals per
conversation to detect insistence, and feeding it the same re-read notification
every poll would manufacture a burst out of one message and promote it to
IMPORTANT. Classifying first and deduplicating after would make the priority of
a message depend on how often the pump happened to run.

What comes out is an `InteractionEvent` - the same shape a desktop WhatsApp
observation or a JARVIS-initiated send produces - so the resolver never learns
that this one came from a phone. That is the whole point of §17's abstraction:
"call the person who messaged me" works identically whether the observation
arrived through a notification, the WhatsApp bridge, or JARVIS's own action log.

**Privacy.** The event carries a word count, not the message. §25 says private
message content is not logged by default and `allow_preview` defaults to False
all the way down. Turning it on is a deliberate act with a visible name.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..interaction.events import Direction, EventKind, InteractionEvent, Source
from ..phone.adb import RawNotification
from .classifier import Classification, Mode, NotificationClassifier, Priority
from .dedup import DedupVerdict, Deduplicator
from .parser import Category, ParsedNotification, parse

logger = logging.getLogger("jarvis.notifications")

#: Which app a notification's package belongs to, as an interaction `Source`.
_SOURCE_BY_APP = {
    "whatsapp": Source.WHATSAPP,
    "telegram": Source.TELEGRAM,
    "sms": Source.SMS,
    "email": Source.EMAIL,
    "phone": Source.PHONE,
}

#: Category -> the interaction the notification is evidence of. A missed call
#: must land in `last_missed_call`, not in the generic notification slot, or
#: "call whoever I missed" reaches for the wrong thing.
_KIND_BY_CATEGORY = {
    Category.MESSAGE: EventKind.MESSAGE_RECEIVED,
    Category.GROUP_MESSAGE: EventKind.MESSAGE_RECEIVED,
    Category.MEDIA: EventKind.MESSAGE_RECEIVED,
    Category.MISSED_CALL: EventKind.CALL_MISSED,
    Category.INCOMING_CALL: EventKind.CALL_STARTED,
    Category.ONGOING_CALL: EventKind.CALL_ANSWERED,
}


@dataclass
class Announcement:
    """One thing worth saying out loud, and everything behind the decision."""

    text: str
    priority: Priority
    notification: ParsedNotification
    classification: Classification
    burst_size: int = 1
    #: Whether the user's current mode lets this interrupt. False means the
    #: event was still recorded - it simply was not spoken.
    announce: bool = False
    #: Set for IMPORTANT+ messages: §32's "do you want me to read it?"
    offer_to_read: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "priority": self.priority.value,
            "announce": self.announce,
            "burst": self.burst_size,
            "category": self.notification.category.value,
            "sender": self.notification.sender,
            "app": self.notification.app,
            "reasons": list(self.classification.reasons),
            "offer_to_read": self.offer_to_read,
        }


class NotificationPipeline:
    """The whole §13 + §14 path, from a dumpsys record to a recorded event."""

    def __init__(
        self,
        *,
        classifier: Optional[NotificationClassifier] = None,
        deduplicator: Optional[Deduplicator] = None,
        people=None,
        mode: Mode = Mode.SMART,
        allow_preview: bool = False,
        on_announce: Optional[Callable[[Announcement], None]] = None,
    ) -> None:
        self.classifier = classifier or NotificationClassifier(people=people, mode=mode)
        self.dedup = deduplicator or Deduplicator()
        self.allow_preview = allow_preview
        self.on_announce = on_announce
        self.ingested = 0
        self.announced = 0
        self._recent: List[Announcement] = []

    # ---- the path ----------------------------------------------------------

    def ingest(
        self, raw: RawNotification, *, device: str = "phone"
    ) -> Optional[InteractionEvent]:
        """One notification in, one interaction event out - or None if stale.

        None means "already seen"; it is not an error and the caller must not
        treat it as one. A `Category.SERVICE` notification returns None too:
        it names nobody and recording it would put a foreground service into
        the notification slot, displacing a real message.
        """
        self.ingested += 1
        note = parse(raw, allow_preview=self.allow_preview)

        verdict = self.dedup.check(note)
        if not verdict.fresh:
            return None

        if note.category in (Category.SERVICE, Category.SUMMARY):
            logger.debug(f"ignoring {note.category.value} from {note.raw.package}")
            return None

        classification = self.classifier.classify(note)
        announcement = self._announce(note, classification, verdict)

        return self._event(note, classification, device=device, announcement=announcement)

    # ---- pieces ------------------------------------------------------------

    def _announce(
        self,
        note: ParsedNotification,
        classification: Classification,
        verdict: DedupVerdict,
    ) -> Announcement:
        from ..speech.status import notification_line

        text = notification_line(note, burst=verdict.burst_size)
        announcement = Announcement(
            text=text,
            priority=classification.priority,
            notification=note,
            classification=classification,
            burst_size=verdict.burst_size,
            announce=self.classifier.should_announce(note, classification),
            offer_to_read=(
                classification.priority in (Priority.URGENT, Priority.IMPORTANT)
                and note.category in (Category.MESSAGE, Category.GROUP_MESSAGE)
            ),
        )

        self._recent.append(announcement)
        if len(self._recent) > 50:
            del self._recent[:-50]

        if announcement.announce:
            self.announced += 1
            if self.on_announce is not None:
                try:
                    self.on_announce(announcement)
                except Exception as e:
                    logger.debug(f"announce callback failed: {e}")
        return announcement

    def _event(
        self,
        note: ParsedNotification,
        classification: Classification,
        *,
        device: str,
        announcement: Announcement,
    ) -> InteractionEvent:
        source = _SOURCE_BY_APP.get(note.app, Source.PHONE)
        kind = _KIND_BY_CATEGORY.get(note.category, EventKind.NOTIFICATION)

        # A group message names a person who spoke to a room. Recording it
        # with the sender attached is right - "who messaged me" should be able
        # to answer - but the parser already scored it lower for exactly the
        # reason that it was not addressed to the user.
        return InteractionEvent(
            kind=kind,
            source=source,
            entity=note.sender,
            direction=Direction.INCOMING,
            application=note.app,
            confidence=note.confidence,
            device=device,
            conversation_id=note.conversation,
            content_summary=note.preview,
            redacted=note.redacted,
            meta={
                "package": note.raw.package,
                "category": note.category.value,
                "priority": classification.priority.value,
                "is_group": note.is_group,
                "announced": announcement.announce,
                "burst": announcement.burst_size,
            },
        )

    # ---- introspection -----------------------------------------------------

    def recent(self, limit: int = 10) -> List[Announcement]:
        return list(reversed(self._recent[-limit:]))

    def set_mode(self, mode: Mode) -> None:
        self.classifier.set_mode(mode)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "ingested": self.ingested,
            "announced": self.announced,
            "classifier": self.classifier.snapshot(),
            "dedup": self.dedup.snapshot(),
        }
