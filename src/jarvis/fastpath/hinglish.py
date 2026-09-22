"""Rewriting Hindi and Hinglish commands into the English form the patterns expect.

The classifier in `intents.py` is a table of English verb-initial regexes:
"open X", "find X", "close X". Gautam does not speak to it that way. He says
"YouTube खोलो", "मेरा favorite song चला दो", "ek research karo" - Devanagari
and Latin in the same sentence, and Hindi is verb-*final*, so the verb the
classifier needs at the front is the word at the end.

This module is the smallest thing that closes that gap: a verb table and a
reordering rule. It is **not** translation, does not use a model, and does not
try to understand a sentence. It finds a command verb it recognises, moves it
to the front, drops grammatical particles that carry no target, and hands the
result to the existing English patterns.

Two limits, stated rather than discovered later:

- **Only imperatives are handled.** "YouTube खोलो" works; a question or a
  subordinate clause does not, and should not - it falls through to UNKNOWN
  and reaches the planner, which is the correct destination for anything this
  table cannot read.
- **Romanised Hindi has no fixed spelling.** "khol do", "kholdo", "kholo" are
  all the same word, and the table lists the spellings actually observed
  rather than pretending to cover a language. An unlisted spelling is a miss,
  not a wrong guess - and a miss falls through to the planner.

The one thing it must never do is guess a *target*. Reordering changes which
word is the verb, never which thing is acted upon.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

#: Devanagari block, used to detect that a rewrite is worth attempting at all.
DEVANAGARI = re.compile(r"[ऀ-ॿ]")

#: Command verbs, Devanagari and romanised, mapped to the English verb the
#: patterns in `intents.py` already recognise. Multi-word entries are matched
#: before single words so "चला दो" wins over "दो".
VERBS: Dict[str, str] = {
    # open
    "खोलो": "open", "खोल दो": "open", "खोल": "open",
    "kholo": "open", "khol do": "open", "kholdo": "open", "khol": "open",
    # play (a song, a film) - the same English verb the site recipes use
    "चला दो": "play", "चलाओ": "play", "चला": "play", "बजाओ": "play",
    "बजा दो": "play", "लगा दो": "play", "लगाओ": "play",
    "chala do": "play", "chalao": "play", "chala": "play",
    "bajao": "play", "baja do": "play", "laga do": "play", "lagao": "play",
    # send
    "भेज दो": "send", "भेजो": "send", "भेज": "send", "send kar do": "send",
    "bhej do": "send", "bhejo": "send", "bhej": "send", "send karo": "send",
    # find / search
    "ढूंढो": "find", "ढूंढ दो": "find", "खोजो": "find",
    "dhundo": "find", "dhoondo": "find", "khojo": "find",
    # close
    "बंद करो": "close", "बंद कर दो": "close",
    "band karo": "close", "band kar do": "close",
    # research / summarise keep their English head word
    "research करो": "research", "research karo": "research",
    "summarize करो": "summarize", "summarize karo": "summarize",
    "summary करो": "summarize", "summary karo": "summarize",
    # book
    "बुक करो": "book", "बुक कर दो": "book",
    "book karo": "book", "book kar do": "book",
    # call - added with the phone bridge. "लगा दो" is deliberately NOT
    # listed here: it already means "play" above, and which one it means
    # depends on the rest of the sentence. See `_CALL_CONTEXT`.
    "कॉल करो": "call", "कॉल कर": "call", "कॉल कर दो": "call",
    "फोन करो": "call", "फोन कर": "call", "फोन कर दो": "call",
    "call करो": "call", "call कर": "call", "call कर दो": "call",
    "call karo": "call", "call kar do": "call", "call kar": "call",
    "phone karo": "call", "phone kar do": "call", "phone kar": "call",
}

#: A sentence naming a call, in any of the three languages. When this matches,
#: the verbs below mean "call" rather than "play".
#:
#: This exists because "लगा दो" is genuinely ambiguous and the verb table is
#: context-free. "गाना लगा दो" is play; "एक बंदे को call लगा दो" is
#: §28A's headline command, and routing it to PLAY would search YouTube for
#: "एक बंदे को call". One word of context settles it, so one word of context
#: is what this reads.
_CALL_CONTEXT = re.compile(
    r"(?<!\w)(?:call|कॉल|फोन|phone|dial|डायल)(?!\w)", re.IGNORECASE
)

#: Verbs that mean "play" alone and "call" in a call sentence.
_CALL_SENSE = frozenset(
    {"लगा दो", "लगाओ", "laga do", "lagao", "laga", "लगा"}
)

#: Particles, possessives and fillers that carry no target. Dropped so the
#: slot the English pattern captures is the thing itself, not "मेरा thing".
PARTICLES: Tuple[str, ...] = (
    "मेरा", "मेरी", "मेरे", "उसमें", "उसपे", "उसपर", "इसमें",
    "पर", "में", "को", "का", "की", "के", "से", "और", "एक", "भी", "वह", "जो",
    "mera", "meri", "mere", "usme", "usmein", "uspar", "ismein",
    "par", "mein", "ko", "ka", "ki", "ke", "se", "aur", "ek", "bhi",
    "wah", "woh", "jo", "hai", "karna", "kar", "do", "dena",
)

_WHITESPACE = re.compile(r"\s+")


def looks_hindi(text: str) -> bool:
    """Whether a rewrite is worth attempting.

    True for any Devanagari, or for Latin text containing a romanised verb.
    Pure English never reaches the rewriter, so the English path pays nothing
    for this module existing.
    """
    lowered = str(text or "").lower()
    if DEVANAGARI.search(lowered):
        return True
    if _CALL_CONTEXT.search(lowered) and any(
        v in lowered for v in _CALL_SENSE if v.isascii()
    ):
        return True
    return any(
        verb in lowered
        for verb in VERBS
        if verb.isascii()
    )


def _find_verb(text: str) -> Optional[Tuple[str, str]]:
    """The command verb and its English equivalent, longest match first."""
    lowered = text.lower()
    calling = bool(_CALL_CONTEXT.search(lowered))
    for phrase in sorted(VERBS, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", lowered):
            english = VERBS[phrase]
            if calling and phrase in _CALL_SENSE:
                return phrase, "call"
            return phrase, english
    # "लगा" on its own is not in VERBS (too short to be safe as a general
    # verb - it appears inside ordinary words), but in a call sentence it is
    # unambiguous: "usko phone laga".
    if calling:
        for phrase in sorted(_CALL_SENSE, key=len, reverse=True):
            if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", lowered):
                return phrase, "call"
    return None


def _strip_particles(text: str) -> str:
    kept = [
        word for word in text.split()
        if word.lower() not in PARTICLES
    ]
    return " ".join(kept)


def to_english(text: str) -> str:
    """Rewrite an imperative into English verb-initial form.

    Returns the input unchanged when nothing is recognised - a miss must look
    exactly like text the classifier was always going to reject, so it reaches
    the planner rather than being mangled into a wrong match.
    """
    raw = str(text or "")
    if not raw.strip() or not looks_hindi(raw):
        return raw

    found = _find_verb(raw)
    if found is None:
        return raw

    phrase, english = found
    # Remove the verb wherever it sat, then put its English form at the front.
    without = re.sub(
        rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", raw, flags=re.IGNORECASE
    )
    target = _strip_particles(without)

    # "call लगा दो" carries the call word twice - once as the noun, once in
    # the verb phrase. Leaving the noun in the target makes the recipient slot
    # "बंदे call" instead of "बंदे". Dropped only for `call`, because for
    # every other verb the same word could legitimately be the target
    # ("open phone").
    if english == "call":
        target = _CALL_CONTEXT.sub(" ", target)

    target = _WHITESPACE.sub(" ", target).strip()

    if not target:
        return english
    return f"{english} {target}"
