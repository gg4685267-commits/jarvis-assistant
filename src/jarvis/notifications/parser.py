"""Reading an Android notification for who it is from and what kind it is.

A notification is a title, a body and a package name. Turning that into
"Rahul sent you a WhatsApp message" needs three judgements, and each one has a
way of going quietly wrong:

**Who sent it.** For a private WhatsApp chat the title *is* the sender. For a
group it is the group's name and the sender is prefixed to the body
("Rahul: on my way"). Reading the title as the sender in the group case would
put a group name into `last_messaged_contact`, and "call that person" would
then try to dial a group.

**Whether it is a real message at all.** WhatsApp posts summary notifications
("3 new messages from 2 chats") and a persistent background-service one. Both
name no person. They are classified and discarded as senders rather than
producing a contact called "WhatsApp".

**Whether it is a call.** An incoming-call notification and a message
notification arrive through the same channel, and §14 makes them URGENT and
NORMAL respectively. The distinction is in the body text, is localised, and
so is matched against a list of known phrasings with an explicit fallback -
never guessed from the presence of a word like "call", which appears in plenty
of ordinary messages.

Everything here is a pure function over a `RawNotification`, so it is testable
against captured dumps with no device attached.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

from ..phone.adb import RawNotification


class Category(str, Enum):
    """What a notification is about. §13's list."""

    MESSAGE = "message"
    GROUP_MESSAGE = "group_message"
    INCOMING_CALL = "incoming_call"
    MISSED_CALL = "missed_call"
    ONGOING_CALL = "ongoing_call"
    MEDIA = "media"
    SUMMARY = "summary"
    SERVICE = "service"
    SYSTEM = "system"
    OTHER = "other"


#: Packages whose notifications carry a person. Anything else is `SYSTEM` or
#: `OTHER` and never contributes a contact - an advert from a shopping app
#: naming "Your order" must not become someone JARVIS can call.
MESSAGING_PACKAGES: Dict[str, str] = {
    "com.whatsapp": "whatsapp",
    "com.whatsapp.w4b": "whatsapp",
    "org.telegram.messenger": "telegram",
    "com.google.android.apps.messaging": "sms",
    "com.android.messaging": "sms",
    "com.samsung.android.messaging": "sms",
    "com.google.android.gm": "email",
    "com.microsoft.office.outlook": "email",
    "com.instagram.android": "instagram",
    "com.facebook.orca": "messenger",
}

#: The dialer and telecom stack.
CALL_PACKAGES = frozenset(
    {
        "com.android.server.telecom",
        "com.android.dialer",
        "com.google.android.dialer",
        "com.samsung.android.dialer",
        "com.android.phone",
    }
)

#: Body phrasings that mean a call rather than a message. Listed per language
#: because these are what the OS actually writes, and a substring like "call"
#: on its own appears in ordinary conversation constantly.
_INCOMING_CALL = re.compile(
    r"incoming\s+(?:voice\s+|video\s+)?call"
    r"|calling\b|\bringing\b"
    r"|इनकमिंग\s*कॉल|कॉल\s*आ\s*रही",
    re.IGNORECASE,
)
_MISSED_CALL = re.compile(
    r"missed\s+(?:voice\s+|video\s+|group\s+)?call"
    r"|मिस्ड\s*कॉल|छूटी\s*हुई\s*कॉल",
    re.IGNORECASE,
)
_ONGOING_CALL = re.compile(
    r"ongoing\s+call|call\s+in\s+progress|tap\s+to\s+return\s+to\s+call"
    r"|कॉल\s*जारी",
    re.IGNORECASE,
)

#: Summary / aggregate notifications, which name a count rather than a person.
_SUMMARY = re.compile(
    r"^\d+\s+new\s+messages?"
    r"|\d+\s+messages?\s+from\s+\d+\s+chats?"
    r"|^\d+\s+new\s+notifications?",
    re.IGNORECASE,
)

#: Persistent foreground-service notifications. Never a message.
_SERVICE = re.compile(
    r"checking\s+for\s+new\s+messages"
    r"|backing\s+up|running\s+in\s+the\s+background"
    r"|tap\s+for\s+more\s+information",
    re.IGNORECASE,
)

_MEDIA = re.compile(
    r"^(?:📷|🎥|🎤|📄)"
    r"|^(?:photo|video|voice\s+message|document|sticker|gif|audio)$"
    r"|^(?:फोटो|वीडियो)$",
    re.IGNORECASE,
)

#: "Rahul: on my way" in a group notification. The separator is a colon
#: followed by a space; a bare colon is left alone because "Re:Update" and
#: "12:30" are not senders.
_GROUP_SENDER = re.compile(r"^(?P<sender>[^:\n]{1,48}):\s(?P<body>.+)$", re.DOTALL)

#: A title that is a group rather than a person. WhatsApp does not mark this
#: in the dump, so it is inferred - conservatively, because being wrong here
#: puts a group into the contact slots.
_GROUP_TITLE_HINT = re.compile(
    r"\bgroup\b|\bfamily\b|\bteam\b|\bclass\b|\(\d+\s*(?:members?|participants?)\)"
    r"|ग्रुप|परिवार",
    re.IGNORECASE,
)

#: A title that is the app talking about itself, not a person.
_APP_SELF_TITLES = frozenset(
    {"whatsapp", "whatsapp business", "telegram", "messages", "gmail", "android system"}
)


@dataclass
class ParsedNotification:
    """One notification, read for meaning."""

    raw: RawNotification
    category: Category
    app: str
    #: The person, when one could be identified with confidence.
    sender: Optional[str] = None
    #: The conversation, which for a group is the group and for a private chat
    #: is the same as the sender.
    conversation: Optional[str] = None
    is_group: bool = False
    #: A redacted preview or a word count - never the raw body by default.
    preview: Optional[str] = None
    redacted: bool = True
    #: How sure the *parse* is that `sender` names a person.
    confidence: float = 0.0
    meta: Dict[str, str] = field(default_factory=dict)

    @property
    def names_a_person(self) -> bool:
        return bool(self.sender)

    @property
    def is_call(self) -> bool:
        return self.category in (
            Category.INCOMING_CALL,
            Category.MISSED_CALL,
            Category.ONGOING_CALL,
        )


def _app_for(package: str) -> str:
    if package in CALL_PACKAGES:
        return "phone"
    return MESSAGING_PACKAGES.get(package, package)


def _classify(title: str, text: str, package: str) -> Category:
    body = f"{title} {text}".strip()
    if _MISSED_CALL.search(body):
        return Category.MISSED_CALL
    if _ONGOING_CALL.search(body):
        return Category.ONGOING_CALL
    if _INCOMING_CALL.search(body):
        return Category.INCOMING_CALL
    if package in CALL_PACKAGES:
        return Category.INCOMING_CALL
    if _SERVICE.search(text):
        return Category.SERVICE
    if _SUMMARY.search(text.strip()):
        return Category.SUMMARY
    if package not in MESSAGING_PACKAGES:
        return Category.SYSTEM if package.startswith("com.android") else Category.OTHER
    if _MEDIA.search(text.strip()):
        return Category.MEDIA
    return Category.MESSAGE


def parse(raw: RawNotification, *, allow_preview: bool = False) -> ParsedNotification:
    """Read one notification. Never raises; an unreadable one names nobody."""
    title = (raw.title or "").strip()
    text = (raw.text or "").strip()
    package = (raw.package or "").strip()
    app = _app_for(package)
    category = _classify(title, text, package)

    parsed = ParsedNotification(raw=raw, category=category, app=app)
    parsed.meta = {"package": package, "key": raw.key}

    # An app talking about itself names nobody, whatever the body says.
    if title.lower() in _APP_SELF_TITLES or category in (
        Category.SUMMARY,
        Category.SERVICE,
        Category.SYSTEM,
        Category.OTHER,
    ):
        parsed.confidence = 0.0
        return parsed

    group_match = _GROUP_SENDER.match(text) if text else None
    looks_like_group = bool(_GROUP_TITLE_HINT.search(title)) or bool(group_match)

    if looks_like_group and group_match:
        # "Family <- Rahul: on my way". The person is the prefix; the
        # conversation is the title.
        parsed.is_group = True
        parsed.conversation = title or None
        parsed.sender = group_match.group("sender").strip() or None
        body = group_match.group("body")
        # A group message is weaker evidence of "who I was talking to" than a
        # private one: the person spoke to a room, not to the user.
        parsed.confidence = 0.80 if parsed.sender else 0.0
        parsed.category = Category.GROUP_MESSAGE if category is Category.MESSAGE else category
    elif looks_like_group:
        parsed.is_group = True
        parsed.conversation = title or None
        parsed.sender = None  # the group posted; nobody in particular did
        parsed.confidence = 0.0
        body = text
        parsed.category = Category.GROUP_MESSAGE if category is Category.MESSAGE else category
    else:
        parsed.conversation = title or None
        parsed.sender = title or None
        body = text
        # A private notification names the sender in the title outright. That
        # is the strongest observation the phone can offer short of the
        # on-device agent reading the conversation id.
        parsed.confidence = 0.95 if parsed.sender else 0.0

    if parsed.is_call and parsed.sender:
        # A call notification's title is the caller, and the dialer does not
        # use the group form, so this is as certain as the phone gets.
        parsed.confidence = max(parsed.confidence, 0.97)

    from ..interaction.events import summarize

    parsed.preview, parsed.redacted = summarize(body, allow_preview=allow_preview)
    return parsed
