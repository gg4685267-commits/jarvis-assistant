"""The intents that reach the phone, matched without a model call.

§9 lists thirteen. Two of them already existed under other names and are not
duplicated here - a second enum member meaning the same thing is a second
place to forget:

* `MESSAGE_CONTACT` is `Intent.SEND_MESSAGE`, built in the messaging cycle.
* `OPEN_APPLICATION` is `Intent.OPEN_APP`.

The remaining eleven are new, and all of them route through this module.

**Matching happens on the raw text as well as the normalised text**, which is
unusual for this package and deliberate. `normalize()` runs `hinglish
.to_english` first, and that rewriter is a verb table: it turns "एक बंदे को
call लगा दो" into "call बंदे", which is exactly what the English patterns
need - but it also discards the contextual phrase that says *which* बंदा. The
reference lexicon in `interaction.references` reads Hindi, Hinglish and
English natively and needs the original sentence, so the recipient slot is
filled from `raw` while the verb is matched on `normalized`. Matching both
ways is not redundancy; each sees something the other has thrown away.

**`call` with no object is a real command, not an error.** §28A's whole point
is that "call someone" and "एक बंदे को call लगा दो" must work. So a bare call
verb yields `CALL_CONTACT` at full confidence with an *empty* recipient slot
and `contextual` set. The confidence stays high because the intent is not in
doubt - only the target is - and the router reads the slot, not the score, to
decide that this one needs the resolver rather than the contact book.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Pattern, Tuple

#: Recipient slots that can never identify a person on their own. Mirrors
#: `intents._NOT_A_RECIPIENT`, but here the consequence is different: in
#: `SEND_MESSAGE` a pronoun means "no match at all", because a message needs a
#: definite destination before it is drafted. For a call it means "resolve
#: this from context", because that is precisely what §5 asks for.
CONTEXTUAL_RECIPIENTS = frozenset(
    {
        "him", "her", "them", "it", "someone", "somebody", "anyone",
        "that", "this", "the person", "that person", "this person",
        "the guy", "that guy", "the girl", "that girl", "the last guy",
        "usko", "usse", "use", "unko", "unhe", "bande", "banda", "bandey",
        "उसको", "उसे", "उससे", "बंदे", "बन्दे",
    }
)


def _p(pattern: str) -> Pattern:
    return re.compile(pattern, re.IGNORECASE | re.UNICODE)


# ---- CALL_CONTACT ----------------------------------------------------------

#: Verb-initial, after the hinglish rewrite has moved the verb to the front.
_CALL_VERB = _p(
    r"^(?:call|phone|dial|ring)\s+(?P<who>.+)$"
)
_CALL_BARE = _p(r"^(?:call|phone|dial|ring)$")
_GIVE_A_CALL = _p(r"^give\s+(?P<who>.+?)\s+a\s+(?:call|ring|buzz)$")
_CALL_BACK = _p(r"^(?:call|ring)\s+(?P<who>.+?)\s+back$")

#: Raw-text forms the rewriter does not produce, so they are matched directly.
_CALL_RAW = (
    _p(r"(?:कॉल|फोन)\s*(?:कर|करो|कर दो|लगा|लगा दो|लगाओ)"),
    _p(r"\bcall\s*(?:kar|karo|kar do|laga|laga do|lagao)\b"),
    _p(r"\bphone\s*(?:kar|karo|kar do|laga|laga do|lagao)\b"),
)


# ---- the rest --------------------------------------------------------------

_CHECK_CALL_STATUS = (
    _p(r"^(?:is|are)\s+(?:the\s+|we\s+)?call(?:\s+\w+)?\s*(?:connected|going|on|through|active)\??$"),
    _p(r"^(?:am\s+i|are\s+we)\s+still\s+on\s+(?:the\s+)?(?:call|phone)\??$"),
    _p(r"^call\s+status\??$"),
    _p(r"^did\s+(?:the\s+)?call\s+(?:go\s+through|connect|start)\??$"),
    _p(r"^(?:whats|what\s+is)\s+(?:the\s+)?call\s+(?:status|state)\??$"),
    _p(r"कॉल\s*(?:लग|जुड|कनेक्ट)"),
)

_CHECK_MESSAGE_STATUS = (
    _p(r"^(?:was|were)\s+(?:my|the)\s+messages?\s+(?:delivered|sent|read|seen)\??$"),
    _p(r"^did\s+(?:he|she|they|\w+)\s+(?:get|see|read|receive)\s+(?:my|the|it)\b.*$"),
    _p(r"^message\s+status\??$"),
    _p(r"^(?:has|have)\s+(?:he|she|they|\w+)\s+(?:seen|read)\s+(?:it|my message)\??$"),
)

_READ_NOTIFICATION = (
    _p(r"^read\s+(?:me\s+)?(?:my\s+|the\s+|that\s+|his\s+|her\s+|their\s+)?"
       r"(?:latest\s+|last\s+|new\s+|unread\s+)?"
       r"(?:notifications?|messages?|texts?|whatsapps?|it)$"),
    _p(r"^(?:what|whats)\s+(?:did\s+(?:he|she|they|\w+)\s+(?:send|say|write)|"
       r"does\s+(?:it|the\s+message)\s+say)\??$"),
    _p(r"^read\s+it\s+(?:out|to\s+me)$"),
    _p(r"^(?:whats|what\s+is|what\s+are)\s+(?:my\s+)?(?:new\s+)?notifications?\??$"),
    _p(r"^(?:मैसेज|संदेश|notification)\s*(?:पढ़|सुना)"),
    _p(r"^(?:message|msg)\s+padh\w*\s*(?:do|de)?$"),
)

_SUMMARIZE_NOTIFICATION = (
    _p(r"^(?:summari[sz]e|sum\s+up)\s+(?:my\s+|the\s+)?"
       r"(?:notifications?|messages?|chats?|inbox)$"),
    _p(r"^what\s+(?:did\s+i\s+miss|have\s+i\s+missed)\??$"),
    _p(r"^(?:give\s+me\s+)?(?:a\s+)?(?:quick\s+)?(?:summary|recap)\s+of\s+"
       r"(?:my\s+)?(?:notifications?|messages?)$"),
    _p(r"^(?:anything|what)\s+important\s+(?:come\s+in|arrived|happened)\??$"),
)

_REPLY_TO_MESSAGE = (
    _p(r"^repl(?:y|ies)\s+(?:to\s+(?P<who>\S+)\s+)?"
       r"(?:and\s+)?(?:say(?:ing)?|that|with)\s+(?P<body>.+)$"),
    _p(r"^repl(?:y|ies)\s+to\s+(?P<who>.+)$"),
    _p(r"^repl(?:y|ies)$"),
    _p(r"^(?:answer|respond)\s+(?:to\s+)?(?P<who>him|her|them)\b(?:\s+(?:saying|with|that)\s+(?P<body>.+))?$"),
    _p(r"^(?:jawab|jawaab)\s+(?:do|de\s+do)$"),
)

_SEARCH_CONTACT = (
    _p(r"^(?:whats|what\s+is)\s+(?P<who>.+?)(?:'|’)?s\s+(?:phone\s+)?number\??$"),
    _p(r"^(?:find|search|look\s+up|get)\s+(?P<who>.+?)(?:'|’)?s\s+(?:phone\s+)?number$"),
    _p(r"^do\s+i\s+have\s+(?P<who>.+?)(?:'|’)?s\s+(?:phone\s+)?number\??$"),
    _p(r"^(?:find|search\s+for|look\s+up)\s+(?P<who>.+?)\s+in\s+(?:my\s+)?contacts$"),
    _p(r"^(?:search|find)\s+contacts?\s+for\s+(?P<who>.+)$"),
)

_REPEAT_LAST_ACTION = (
    _p(r"^(?:do|run)\s+(?:that|it)\s+again$"),
    _p(r"^repeat\s+(?:that|it|the\s+last\s+(?:one|action|command))?$"),
    _p(r"^(?:same\s+again|once\s+more|again)$"),
    _p(r"^(?:फिर|दुबारा)\s*से\s*(?:कर|करो)"),
    _p(r"^(?:phir|dubara)\s+se\s+kar\w*$"),
)

_RETRY_ACTION = (
    # "try again" implies the last attempt failed; "do it again" does not, and
    # lives in _REPEAT_LAST_ACTION. Splitting them on that word is the only
    # signal the sentences carry, and getting it backwards would re-dial a
    # call that went through.
    _p(r"^try\s+again$"),
    _p(r"^retry(?:\s+(?:that|it))?$"),
    _p(r"^try\s+(?:that|it|one\s+more\s+time)(?:\s+again)?$"),
    _p(r"^(?:dobara|dubara)\s+try\s+kar\w*$"),
)

_CANCEL_ACTION = (
    _p(r"^(?:cancel|abort)(?:\s+(?:that|it|the\s+\w+))?$"),
    _p(r"^(?:stop|forget\s+it|never\s+mind|nevermind|dont|do\s+not)$"),
    _p(r"^(?:hang\s+up|end\s+the\s+call|cut\s+the\s+call)$"),
    _p(r"^(?:रहने\s*दो|रुको|छोड़\s*दो|कैंसल\s*कर)"),
    _p(r"^(?:rehne\s+do|ruko|ruk\s+ja|chhod\s+do|cancel\s+kar\w*)$"),
)


def _clean_recipient(who: str) -> str:
    """Trim a captured recipient to something a resolver can use."""
    cleaned = (who or "").strip().strip(".,!?;:")
    cleaned = re.sub(r"^(?:to|up|at)\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _call_match(
    normalized: str, raw: str
) -> Optional[Tuple[str, float, Dict[str, str]]]:
    """CALL_CONTACT, from either form of the sentence."""
    who = ""
    matched = False

    for pattern in (_CALL_BACK, _GIVE_A_CALL, _CALL_VERB):
        found = pattern.match(normalized)
        if found:
            who = _clean_recipient(found.group("who"))
            matched = True
            break

    if not matched and _CALL_BARE.match(normalized):
        matched = True

    if not matched:
        for pattern in _CALL_RAW:
            if pattern.search(raw):
                matched = True
                break

    if not matched:
        return None

    # A recipient that is a pronoun, an indefinite, or a whole contextual
    # phrase is not a name. Emptying the slot is what tells the router to go
    # to the resolver rather than to the contact book, and is the difference
    # between "call him" working and "I don't have a contact called him".
    #
    # The reference lexicon is consulted on the RAW sentence, not on the
    # captured slot: "call the person I just messaged" survives normalisation
    # intact, but "जिसको अभी message किया था उसको call कर" does not - the rewriter
    # has already moved the verb and dropped particles by the time the slot
    # is captured.
    from ..interaction.references import has_reference

    contextual = (
        not who
        or who.lower() in CONTEXTUAL_RECIPIENTS
        or has_reference(who)
        or has_reference(raw)
    )

    if contextual:
        # Full confidence, because `IntentMatch.confidence` is about the
        # *intent* and the intent is not in doubt: "call him" is certainly a
        # call. What is unknown is the recipient, and that is carried by the
        # empty `recipient` slot plus `contextual`, which is what the router
        # reads to send this to the resolver instead of the contact book.
        #
        # Scoring it below MIN_CONFIDENCE was the first attempt and was wrong:
        # it made an unambiguous sentence look like a weak classification, and
        # the suite's "every phrasing clears MIN_CONFIDENCE" invariant caught
        # it. Entity uncertainty belongs in the resolver's number, not here.
        return "call_contact", 0.9, {"recipient": "", "contextual": "1"}

    return "call_contact", 0.9, {"recipient": who, "contextual": ""}


#: (patterns, intent name, confidence, slot group names)
_SIMPLE: Tuple[Tuple[Tuple[Pattern, ...], str, float, Tuple[str, ...]], ...] = (
    (_CHECK_CALL_STATUS, "check_call_status", 0.9, ()),
    (_CHECK_MESSAGE_STATUS, "check_message_status", 0.85, ()),
    (_SUMMARIZE_NOTIFICATION, "summarize_notification", 0.9, ()),
    (_READ_NOTIFICATION, "read_notification", 0.88, ()),
    (_REPLY_TO_MESSAGE, "reply_to_message", 0.85, ("who", "body")),
    (_SEARCH_CONTACT, "search_contact", 0.9, ("who",)),
    (_RETRY_ACTION, "retry_action", 0.92, ()),
    (_REPEAT_LAST_ACTION, "repeat_last_action", 0.9, ()),
    (_CANCEL_ACTION, "cancel_action", 0.95, ()),
)


def match(normalized: str, raw: str = "") -> Optional[Tuple[str, float, Dict[str, str]]]:
    """Classify a phone-directed request, or return None.

    Returns the intent's *value* rather than the enum, so this module does not
    import `intents` and `intents` can import it without a cycle.

    Ordering note: RETRY is tested before REPEAT because "try again" and "do it
    again" are nearly the same sentence and mean different things - retry
    implies the last attempt failed, repeat implies it succeeded and should
    happen once more. Getting that backwards would re-run a completed call.
    """
    text = (normalized or "").strip()
    raw = raw or text
    if not text:
        return None

    for patterns, name, confidence, slot_names in _SIMPLE:
        for pattern in patterns:
            found = pattern.match(text)
            if not found:
                continue
            # Not every pattern in a group defines every slot, and an
            # optional group that did not participate returns None. Both are
            # "this pattern did not capture that", so `groupdict` is read
            # rather than `group`, which would raise for the first case.
            captured = found.groupdict()
            slots: Dict[str, str] = {}
            for slot in slot_names:
                value = captured.get(slot)
                if value:
                    slots[slot] = (
                        _clean_recipient(value) if slot == "who" else value.strip()
                    )
            return name, confidence, slots

    return _call_match(text, raw)
