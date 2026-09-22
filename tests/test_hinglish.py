"""Hindi and Hinglish commands reaching the English pattern table.

Two things are being pinned down: that Devanagari survives normalisation at
all, and that the rewriter moves a verb without ever inventing a target.
"""

from __future__ import annotations

import pytest

from jarvis.fastpath.hinglish import VERBS, looks_hindi, to_english
from jarvis.fastpath.intents import Intent, IntentClassifier, normalize

classifier = IntentClassifier()


# ---- the Unicode bug this was built around ----------------------------------


def test_devanagari_survives_normalisation():
    """`\\w` excludes combining marks, so Hindi vowels were being stripped."""
    assert normalize("मुझे यह चाहिए") == "मुझे यह चाहिए"


def test_matras_are_not_lost():
    """The specific failure: "मेरा" used to normalise to "म र"."""
    assert "मेरा" in normalize("मेरा")


def test_english_is_untouched():
    assert normalize("open chrome") == "open chrome"
    assert normalize("what's on my screen") == "whats on my screen"


# ---- detection --------------------------------------------------------------


def test_devanagari_is_detected():
    assert looks_hindi("YouTube खोलो") is True


def test_romanised_verbs_are_detected():
    assert looks_hindi("spotify kholo") is True


def test_plain_english_is_not_rewritten():
    """The English path must pay nothing for this module existing."""
    assert looks_hindi("open chrome") is False
    assert to_english("open chrome") == "open chrome"


def test_empty_input_is_safe():
    assert to_english("") == ""
    assert to_english(None) == ""


# ---- rewriting --------------------------------------------------------------


@pytest.mark.parametrize(
    "spoken,english",
    [
        ("YouTube खोलो", "open YouTube"),
        ("notepad बंद करो", "close notepad"),
        ("मेरी tax documents ढूंढो", "find tax documents"),
        ("spotify kholo", "open spotify"),
        ("band karo notepad", "close notepad"),
        ("मेरा favorite song चला दो", "play favorite song"),
    ],
)
def test_verb_moves_to_the_front(spoken, english):
    assert to_english(spoken) == english


def test_particles_are_dropped_but_targets_are_not():
    """"मेरा"/"उसमें" carry no target; the thing itself must survive."""
    out = to_english("मेरा favorite song उसमें चला दो")
    assert "favorite song" in out
    assert "मेरा" not in out and "उसमें" not in out


def test_a_verb_with_no_target_returns_just_the_verb():
    assert to_english("खोलो") == "open"


def test_an_unknown_phrase_is_returned_unchanged():
    """A miss must look exactly like text the classifier was always going to
    reject, so it reaches the planner instead of being mangled."""
    spoken = "मुझे कुछ समझ नहीं आ रहा"
    assert to_english(spoken) == spoken


def test_longer_verb_phrases_win_over_shorter_ones():
    """"चला दो" must beat a bare "दो"."""
    assert to_english("song चला दो") == "play song"


# ---- end to end through the classifier --------------------------------------


@pytest.mark.parametrize(
    "spoken,intent,slot,value",
    [
        ("YouTube खोलो", Intent.OPEN_APP, "app", "youtube"),
        ("notepad बंद करो", Intent.CLOSE_APP, "app", "notepad"),
        ("मेरी tax documents ढूंढो", Intent.SEARCH_FILES, "query", "tax documents"),
        ("spotify kholo", Intent.OPEN_APP, "app", "spotify"),
        ("band karo notepad", Intent.CLOSE_APP, "app", "notepad"),
    ],
)
def test_hindi_reaches_the_right_intent(spoken, intent, slot, value):
    match = classifier.classify(spoken)
    assert match.intent is intent
    assert match.slots.get(slot) == value


def test_unrecognised_hindi_falls_through_to_unknown():
    """Which sends it to the planner - the correct destination."""
    match = classifier.classify("मुझे कुछ समझ नहीं आ रहा")
    assert match.intent is Intent.UNKNOWN
    assert match.confidence == 0.0


def test_hindi_play_reaches_the_media_intent():
    """This test previously asserted the opposite - "चला दो" rewrote to "play"
    and reached no pattern. `fastpath.media` closed that gap, so the assertion
    was inverted rather than deleted: the rewrite is still the interesting
    half, and it is now load-bearing for a route that resolves to a URL."""
    assert to_english("मेरा favorite song चला दो") == "play favorite song"
    assert classifier.classify("मेरा favorite song चला दो").intent is Intent.PLAY


def test_the_verb_table_has_no_duplicate_english_collisions():
    """Every listed spelling maps to a verb the English table could use."""
    assert set(VERBS.values()) <= {
        "open", "play", "send", "find", "close", "research", "summarize", "book",
        # "call" joined the table with the phone bridge. "लगा दो" maps to
        # *both* play and call depending on the sentence, which is why the
        # table alone cannot decide it - see `_CALL_CONTEXT` in hinglish.py.
        "call",
    }
