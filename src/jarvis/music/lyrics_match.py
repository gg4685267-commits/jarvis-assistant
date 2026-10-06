"""Did he sing *this* song? Heard words against a song's real lyrics.

The trouble with Hindi songs: Whisper writes what he sang in Devanagari
(तुम ही हो), YouTube Music's lyrics come in Devanagari *or* Hinglish
("tum hi ho"), and Hinglish has no fixed spelling (jaana / jana / zaana).
So both sides are folded into one sound-alike key before comparing:

    Devanagari -> ITRANS (indic-transliteration) -> lowercase
    long vowels collapsed (aa->a, ee->i, oo->u), aspirates dropped (kh->k,
    bh->b ...), z->j, w->v, ph->f, the final inherent "a" removed
    (tuma -> tum, jAnA -> jan)

    तुम ही हो   -> tum hi ho        "tum hi ho" -> tum hi ho
    जाना         -> jan              "jaana"     -> jan

The score rewards two things: how many of his content words appear in the
lyrics (fuzzy, RapidFuzz >= 80), and how many of his consecutive word
*pairs* do - a phrase in order is far stronger evidence than loose words.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Set, Tuple

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_GURMUKHI = re.compile(r"[਀-੿]")
_ASPIRATES = (("chh", "c"), ("kh", "k"), ("gh", "g"), ("ch", "c"), ("jh", "j"), ("th", "t"),
              ("dh", "d"), ("ph", "f"), ("bh", "b"), ("sh", "s"))
_COLLAPSE = (("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"), ("z", "j"),
             ("w", "v"), ("q", "k"), ("x", "ks"), ("y", "i"))
#: Words too common to be evidence of any one song (folded through the same key).
_STOP_RAW = (
    "the a an and or to of in on is it i im i'm you me my your we our oh ah la na yeah hey baby "
    "love no yes so be do dont don't just all this that what with for are was its it's "
    "hai hain ho tha thi the ka ki ke ko se ne na main mai mein me mera meri mere tu tum tera "
    "teri tere hum ham apna jo ye yeh vo voh wo kya kyun aur bhi to hi ab jab tab koi kuch "
    "dil pyar ishq jana jaana sanam yaar re o"
)


def _itrans(text: str) -> str:
    from ..voice.stack import ensure_pylib

    ensure_pylib()
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    if _DEVANAGARI.search(text):
        text = transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
    if _GURMUKHI.search(text):
        text = transliterate(text, sanscript.GURMUKHI, sanscript.ITRANS)
    return text


def romanize(text: str) -> str:
    """Readable Hinglish for a search box: तुम ही हो -> 'tum hi ho'."""
    if not (_DEVANAGARI.search(text) or _GURMUKHI.search(text)):
        return text
    raw = _itrans(text)
    for old, new in (("M", "n"), (".n", "n"), ("~N", "n"), ("~n", "n"), ("H", "h"), ("R^i", "ri"),
                     ("A", "aa"), ("I", "i"), ("U", "u"), ("^", ""), (".", "")):
        raw = raw.replace(old, new)
    words = []
    for word in raw.lower().split():
        word = re.sub(r"[^a-z]", "", word)
        if len(word) > 2 and word.endswith("a") and not word.endswith("aa"):
            word = word[:-1]  # the inherent final schwa Hindi does not say
        if word:
            words.append(word)
    return " ".join(words)


def phonetic(text: str) -> List[str]:
    """Sound-alike tokens shared by Devanagari and Latin spellings."""
    words = []
    for word in romanize(text or "").lower().split():
        word = re.sub(r"[^a-z]", "", word)
        for old, new in _ASPIRATES:
            word = word.replace(old, new)
        for old, new in _COLLAPSE:
            word = word.replace(old, new)
        word = re.sub(r"(.)\1+", r"\1", word)  # any doubled letter
        if len(word) > 2 and word.endswith("a"):
            word = word[:-1]
        if word:
            words.append(word)
    return words


_STOP: Set[str] = set()


def _stopwords() -> Set[str]:
    if not _STOP:
        _STOP.update(phonetic(_STOP_RAW))
    return _STOP


def content_tokens(text: str) -> List[str]:
    stop = _stopwords()
    return [t for t in phonetic(text) if len(t) >= 2 and t not in stop]


def _fuzzy_in(token: str, vocab: Sequence[str]) -> bool:
    from rapidfuzz import fuzz, process

    if token in vocab:
        return True
    return process.extractOne(token, vocab, scorer=fuzz.ratio, score_cutoff=80) is not None


def match_score(heard: str, lyrics: str) -> Tuple[float, int]:
    """(score 0-1, words heard). 0 when there is too little to judge.

    Mostly word *pairs in order*: Bollywood lyrics are built from the most
    common words there are ("tum hi ho ab tum hi ho"), so single words prove
    little and filtering them out (the first version) left nothing to judge.
    """
    heard_tokens = phonetic(heard)
    if len(heard_tokens) < 3 or not lyrics:
        return 0.0, len(heard_tokens)
    lyric_tokens = phonetic(lyrics)
    vocab = sorted(set(lyric_tokens))
    coverage = sum(_fuzzy_in(t, vocab) for t in heard_tokens) / len(heard_tokens)
    content = content_tokens(heard)
    rare = (sum(_fuzzy_in(t, vocab) for t in content) / len(content)) if content else coverage
    lyric_pairs = set(zip(lyric_tokens, lyric_tokens[1:]))
    heard_pairs = [p for p in zip(heard_tokens, heard_tokens[1:]) if p[0] != p[1]]
    pair_rate = (sum(1 for p in heard_pairs if p in lyric_pairs) / len(heard_pairs)) if heard_pairs else 0.0
    return 0.2 * coverage + 0.2 * rare + 0.6 * pair_rate, len(heard_tokens)


def repetitive(text: str) -> bool:
    """'No, no, no, no, no' - a decode stuck in a loop, not lyrics."""
    tokens = phonetic(text)
    return len(tokens) >= 4 and len(set(tokens)) / len(tokens) < 0.4


def unique(items: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
