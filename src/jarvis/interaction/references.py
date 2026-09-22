"""Turning "उसको", "him" and "एक बंदे को" into a thing the graph can look up.

§5 and §28D list the phrasings that must all mean the same thing. They do not
all mean the *same* thing, though, and flattening them would be the bug: "the
person I messaged" and "the person who messaged me" differ by exactly one
direction and pick opposite people. So each phrase resolves to a
`ReferenceTarget` - a named slot request - and the resolver does the lookup.

Three classes of reference, in descending precision:

**Specific** - "the person I just messaged", "जिसने मुझे message किया". Names
both a direction and a channel. One slot, no guessing.

**Pronominal** - "him", "उसको", "that person". Names a person without saying
which event introduced them. Resolved against conversational focus first
(§16: JARVIS said "Rahul" a turn ago, so "him" is Rahul), then the most recent
contact.

**Indefinite** - "someone", "एक बंदे को", "a guy". §28A is explicit that these
must not trigger "who?" when exactly one strong candidate exists. They carry
the weakest claim and the widest search, which is the right shape: an
indefinite phrase asserts only that a person is meant.

**Why matching is on normalised text with word boundaries.** "him" inside
"himachal" is not a pronoun, and `fastpath.intents.normalize` already strips
punctuation and fixes the Devanagari combining-mark bug that used to shred
every Hindi word before it reached a classifier. Reusing it means these
patterns see the same string the intent matcher does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple


class ReferenceTarget(str, Enum):
    """Which slot of the interaction graph a phrase is asking for."""

    #: The most recent person the user sent a message to.
    LAST_MESSAGED_CONTACT = "last_messaged_contact"
    #: The most recent person who sent the user a message.
    LAST_INCOMING_SENDER = "last_incoming_sender"
    #: Most recent communication in either direction.
    LAST_CONTACTED_PERSON = "last_contacted_person"
    #: Whoever the last call was with.
    LAST_CALL_PARTICIPANT = "last_call_participant"
    #: Whoever was missed.
    LAST_MISSED_CALLER = "last_missed_caller"
    #: The open/most recent conversation, as a conversation rather than a person.
    LAST_CONVERSATION_PARTICIPANT = "last_conversation_participant"
    #: Who this dialogue has been about. §16's "he = Rahul".
    CURRENT_CONTEXT_PERSON = "current_context_person"
    #: §28A: "someone", with no further constraint.
    ANY_RECENT_PERSON = "any_recent_person"


class ReferenceClass(str, Enum):
    SPECIFIC = "specific"
    PRONOMINAL = "pronominal"
    INDEFINITE = "indefinite"


#: How much a phrase of each class contributes before recency is considered.
#: A specific phrase says what it wants; an indefinite one barely says anything.
CLASS_STRENGTH = {
    ReferenceClass.SPECIFIC: 1.00,
    ReferenceClass.PRONOMINAL: 0.92,
    ReferenceClass.INDEFINITE: 0.80,
}


@dataclass(frozen=True)
class ReferenceMatch:
    """A contextual reference found in a request."""

    target: ReferenceTarget
    kind: ReferenceClass
    #: The literal text that matched, so a log can show why.
    phrase: str
    #: Channel the phrase named, when it named one ("on WhatsApp").
    channel: Optional[str] = None

    @property
    def strength(self) -> float:
        return CLASS_STRENGTH[self.kind]


def _p(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE | re.UNICODE)


# Each entry: (pattern, target, class, channel).
#
# Ordering matters and is load-bearing: the list is scanned in order and the
# first match wins, so every specific phrase must precede the pronominal one it
# contains. "जिसको अभी message किया" contains no pronoun, but "उस बंदे को" and
# "उसको" overlap, and "the person I messaged" contains "person".
_PATTERNS: Tuple[Tuple[re.Pattern, ReferenceTarget, ReferenceClass, Optional[str]], ...] = (
    # ---- specific: outgoing message ---------------------------------------
    (
        _p(r"\b(?:the\s+)?(?:person|one|guy|girl|man|woman|bande?|banda)\s+"
           r"(?:i|I)\s+(?:just\s+|recently\s+)?"
           r"(?:messaged|texted|msgd|msged|whatsapp(?:ed)?|pinged|wrote\s+to)\b"),
        ReferenceTarget.LAST_MESSAGED_CONTACT,
        ReferenceClass.SPECIFIC,
        None,
    ),
    (
        _p(r"\bwho(?:m)?\s+(?:i|I)\s+(?:just\s+)?"
           r"(?:messaged|texted|whatsapp(?:ed)?)\b"),
        ReferenceTarget.LAST_MESSAGED_CONTACT,
        ReferenceClass.SPECIFIC,
        None,
    ),
    # Devanagari: जिसको/जिसे अभी message किया था
    (
        _p(r"जिस(?:को|े)\s+(?:मैंने\s+|मैने\s+)?(?:अभी|हाल\s*ही\s*में)?\s*"
           r"(?:\S+\s+){0,3}"
           r"(?:message|msg|मैसेज|संदेश|whatsapp|text)\s*(?:किया|की|कर)"),
        ReferenceTarget.LAST_MESSAGED_CONTACT,
        ReferenceClass.SPECIFIC,
        None,
    ),
    # Hinglish transliteration: jisko abhi msg kiya tha
    (
        _p(r"\bjis(?:ko|e)\s+(?:maine\s+|mene\s+)?(?:abhi|abpe)?\s*"
           r"(?:\S+\s+){0,3}"
           r"(?:message|msg|msj|text|whatsapp)\s*(?:kiya|ki|kar)"),
        ReferenceTarget.LAST_MESSAGED_CONTACT,
        ReferenceClass.SPECIFIC,
        None,
    ),
    # ---- specific: incoming message ---------------------------------------
    (
        _p(r"\b(?:the\s+)?(?:person|one|guy|girl|man|woman)\s+who\s+"
           r"(?:just\s+)?(?:messaged|texted|wrote|whatsapp(?:ed)?|pinged)\s+me\b"),
        ReferenceTarget.LAST_INCOMING_SENDER,
        ReferenceClass.SPECIFIC,
        None,
    ),
    (
        _p(r"\bwho\s+(?:just\s+)?(?:messaged|texted|whatsapp(?:ed)?)\s+me\b"),
        ReferenceTarget.LAST_INCOMING_SENDER,
        ReferenceClass.SPECIFIC,
        None,
    ),
    (
        _p(r"जिसने\s+(?:मुझे|मुझको)\s*(?:अभी)?\s*"
           r"(?:\S+\s+){0,3}"
           r"(?:message|msg|मैसेज|संदेश|text)\s*(?:किया|की)"),
        ReferenceTarget.LAST_INCOMING_SENDER,
        ReferenceClass.SPECIFIC,
        None,
    ),
    (
        _p(r"\bjisne\s+(?:mujhe|mujhko)?\s*(?:abhi)?\s*"
           r"(?:\S+\s+){0,3}"
           r"(?:message|msg|text)\s*(?:kiya|ki)"),
        ReferenceTarget.LAST_INCOMING_SENDER,
        ReferenceClass.SPECIFIC,
        None,
    ),
    # ---- specific: calls ---------------------------------------------------
    (
        _p(r"\b(?:the\s+)?(?:person|one|guy|girl)\s+(?:i|I)\s+(?:just\s+)?called\b"),
        ReferenceTarget.LAST_CALL_PARTICIPANT,
        ReferenceClass.SPECIFIC,
        None,
    ),
    (
        _p(r"\b(?:the\s+)?(?:missed\s+call|person\s+who\s+called\s+me)\b"),
        ReferenceTarget.LAST_MISSED_CALLER,
        ReferenceClass.SPECIFIC,
        None,
    ),
    (
        _p(r"जिसका\s+(?:missed\s*call|कॉल|call)\b|जिसने\s+(?:अभी)?\s*(?:call|कॉल)\s*किया"),
        ReferenceTarget.LAST_MISSED_CALLER,
        ReferenceClass.SPECIFIC,
        None,
    ),
    # ---- specific: last conversation --------------------------------------
    (
        _p(r"जिस(?:से|के\s*साथ)\s+(?:अभी|हाल\s*ही\s*में)?\s*बात\s*(?:हुई|की|हुइ)"),
        ReferenceTarget.LAST_CONVERSATION_PARTICIPANT,
        ReferenceClass.SPECIFIC,
        None,
    ),
    (
        _p(r"\bjis(?:se|\s*bande\s*se|ke\s*saath)\s+(?:abhi\s+)?baat\s*(?:hui|ki)"),
        ReferenceTarget.LAST_CONVERSATION_PARTICIPANT,
        ReferenceClass.SPECIFIC,
        None,
    ),
    (
        _p(r"\b(?:the\s+)?(?:person|one)\s+(?:i|I)\s+(?:was\s+)?"
           r"(?:just\s+)?(?:talking|speaking|chatting)\s+(?:to|with)\b"),
        ReferenceTarget.LAST_CONVERSATION_PARTICIPANT,
        ReferenceClass.SPECIFIC,
        None,
    ),
    # ---- specific: generic "last person contacted" ------------------------
    (
        _p(r"\b(?:the\s+)?last\s+(?:person|guy|girl|one|contact)\b"
           r"(?:\s+(?:i|I)\s+contacted)?"),
        ReferenceTarget.LAST_CONTACTED_PERSON,
        ReferenceClass.SPECIFIC,
        None,
    ),
    (
        _p(r"\blast\s+person\s+ko\b|आखिरी\s+(?:बंदे|व्यक्ति|आदमी)\s*को"),
        ReferenceTarget.LAST_CONTACTED_PERSON,
        ReferenceClass.SPECIFIC,
        None,
    ),
    # ---- pronominal --------------------------------------------------------
    (
        _p(r"\b(?:that|this|the)\s+(?:same\s+)?"
           r"(?:person|guy|girl|man|woman|dude|fellow|one|contact)\b"),
        ReferenceTarget.CURRENT_CONTEXT_PERSON,
        ReferenceClass.PRONOMINAL,
        None,
    ),
    (
        _p(r"\b(?:the\s+)?last\s+(?:guy|girl)\b"),
        ReferenceTarget.LAST_CONTACTED_PERSON,
        ReferenceClass.PRONOMINAL,
        None,
    ),
    (
        _p(r"उस\s*(?:वाले|बंदे|आदमी|लड़के|लड़की|इंसान)\s*(?:को|से)"),
        ReferenceTarget.CURRENT_CONTEXT_PERSON,
        ReferenceClass.PRONOMINAL,
        None,
    ),
    (
        _p(r"\bus\s*(?:wale|bande|aadmi|ladke|ladki)\s*(?:ko|se)\b"),
        ReferenceTarget.CURRENT_CONTEXT_PERSON,
        ReferenceClass.PRONOMINAL,
        None,
    ),
    (
        _p(r"\b(?:him|her|them)\b"),
        ReferenceTarget.CURRENT_CONTEXT_PERSON,
        ReferenceClass.PRONOMINAL,
        None,
    ),
    (
        _p(r"(?:^|\s)(?:उसको|उसे|उससे|उनको|उन्हें|वो\s*वाला)(?:\s|$)"),
        ReferenceTarget.CURRENT_CONTEXT_PERSON,
        ReferenceClass.PRONOMINAL,
        None,
    ),
    (
        _p(r"\b(?:usko|usse|use|unko|unhe|wo\s*wala|vo\s*wala)\b"),
        ReferenceTarget.CURRENT_CONTEXT_PERSON,
        ReferenceClass.PRONOMINAL,
        None,
    ),
    # ---- indefinite (§28A) -------------------------------------------------
    (
        _p(r"\b(?:someone|somebody|a\s+(?:guy|girl|person|friend))\b"),
        ReferenceTarget.ANY_RECENT_PERSON,
        ReferenceClass.INDEFINITE,
        None,
    ),
    (
        _p(r"(?:एक|किसी)\s*(?:बंदे|बन्दे|आदमी|इंसान|व्यक्ति|लड़के|लड़की)\s*को"),
        ReferenceTarget.ANY_RECENT_PERSON,
        ReferenceClass.INDEFINITE,
        None,
    ),
    (
        _p(r"\b(?:ek|kisi)\s+(?:bande|banda|bandey|aadmi|insaan|ladke|ladki)\s+ko\b"),
        ReferenceTarget.ANY_RECENT_PERSON,
        ReferenceClass.INDEFINITE,
        None,
    ),
)

#: Phrases that narrow the channel. Matched separately because a channel can
#: accompany any reference class: "the one I messaged on WhatsApp".
_CHANNEL_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    (_p(r"\b(?:on\s+)?whats\s*app\b|व्हाट्स\s*ऐप|\bwhatsapp\b"), "whatsapp"),
    (_p(r"\b(?:on\s+)?telegram\b"), "telegram"),
    (_p(r"\b(?:by\s+|over\s+|on\s+)?e-?mail(?:ed)?\b|\bgmail\b"), "email"),
    (_p(r"\b(?:by\s+|over\s+)?(?:sms|text\s*message)\b"), "sms"),
)


def channel_in(text: str) -> Optional[str]:
    """Which messaging channel a request names, if any."""
    for pattern, channel in _CHANNEL_PATTERNS:
        if pattern.search(text):
            return channel
    return None


def find(text: str) -> Optional[ReferenceMatch]:
    """The strongest contextual reference in a request, or None.

    Returns at most one. A request containing two references ("call the person
    I messaged, not the one who called") is genuinely ambiguous and belongs on
    the reasoning path, not in a regex - so the first (most specific) wins and
    the caller's confidence scoring decides whether that is good enough.
    """
    if not text:
        return None
    channel = channel_in(text)
    for pattern, target, kind, forced_channel in _PATTERNS:
        match = pattern.search(text)
        if match:
            return ReferenceMatch(
                target=target,
                kind=kind,
                phrase=match.group(0).strip(),
                channel=forced_channel or channel,
            )
    return None


def find_all(text: str) -> List[ReferenceMatch]:
    """Every distinct reference in a request. Used to detect the ambiguous case."""
    if not text:
        return []
    channel = channel_in(text)
    found: List[ReferenceMatch] = []
    seen = set()
    for pattern, target, kind, forced_channel in _PATTERNS:
        for match in pattern.finditer(text):
            phrase = match.group(0).strip()
            key = (target, phrase.lower())
            if key in seen:
                continue
            seen.add(key)
            found.append(
                ReferenceMatch(
                    target=target,
                    kind=kind,
                    phrase=phrase,
                    channel=forced_channel or channel,
                )
            )
    return found


def has_reference(text: str) -> bool:
    """Whether this request leans on context at all."""
    return find(text) is not None
