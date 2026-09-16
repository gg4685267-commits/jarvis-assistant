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
}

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
    return any(
        verb in lowered
        for verb in VERBS
        if verb.isascii()
    )


def _find_verb(text: str) -> Optional[Tuple[str, str]]:
    """The command verb and its English equivalent, longest match first."""
    lowered = text.lower()
    for phrase in sorted(VERBS, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", lowered):
            return phrase, VERBS[phrase]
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
    target = _WHITESPACE.sub(" ", target).strip()

    if not target:
        return english
    return f"{english} {target}"
