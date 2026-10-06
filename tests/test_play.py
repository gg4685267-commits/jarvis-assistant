"""Playing media by building a URL instead of driving a search box."""

from __future__ import annotations

import pytest

from jarvis.fastpath.intents import Intent, IntentClassifier
from jarvis.fastpath.media import (
    DEFAULT_SITE,
    MEDIA_SITES,
    build_url,
    known_site,
    resolve,
)
from jarvis.fastpath.router import FastPathRouter, Tier

classifier = IntentClassifier()


# ---- URL construction -------------------------------------------------------

def test_default_site_is_youtube():
    assert build_url("arijit singh") == (
        "https://www.youtube.com/results?search_query=arijit+singh"
    )


def test_a_named_site_is_used():
    assert build_url("tum hi ho", "spotify") == (
        "https://open.spotify.com/search/tum+hi+ho"
    )


def test_queries_are_url_encoded():
    url = build_url("tum hi ho & more")
    assert " " not in url
    assert "%26" in url or "+more" in url


def test_an_unknown_site_returns_none_rather_than_defaulting():
    """Defaulting would quietly play the song somewhere else."""
    assert build_url("anything", "winamp") is None


def test_an_empty_query_returns_none():
    assert build_url("") is None
    assert build_url("   ") is None


def test_known_site_is_case_insensitive():
    assert known_site("YouTube") and known_site("spotify")
    assert not known_site("winamp")


def test_every_template_has_a_query_placeholder():
    for site, template in MEDIA_SITES.items():
        assert "{q}" in template, site
    assert DEFAULT_SITE in MEDIA_SITES


def test_resolve_explains_which_half_failed():
    assert resolve({"query": "", "app": ""})[0] is None
    assert "named" in resolve({"query": "", "app": ""})[1]
    assert "winamp" in resolve({"query": "x", "app": "winamp"})[1]


# ---- classification ---------------------------------------------------------

@pytest.mark.parametrize(
    "spoken,query,app",
    [
        ("play arijit singh", "arijit singh", ""),
        ("play arijit singh on youtube", "arijit singh", "youtube"),
        ("play tum hi ho on spotify", "tum hi ho", "spotify"),
        ("put on some jazz", "some jazz", ""),
    ],
)
def test_play_is_classified(spoken, query, app):
    match = classifier.classify(spoken)
    assert match.intent is Intent.PLAY
    assert match.slots["query"] == query
    assert match.slots["app"] == app


def test_the_site_is_not_swallowed_into_the_query():
    """Otherwise YouTube gets searched for the words "on spotify"."""
    match = classifier.classify("play tum hi ho on spotify")
    assert "spotify" not in match.slots["query"]


def test_hindi_play_reaches_the_same_intent():
    assert classifier.classify("मेरा favorite song चला दो").intent is Intent.PLAY
    assert classifier.classify("chala do arijit singh").intent is Intent.PLAY


def test_existing_intents_are_unchanged():
    assert classifier.classify("open chrome").intent is Intent.OPEN_APP
    assert classifier.classify("find my resume").intent is Intent.SEARCH_FILES
    assert classifier.classify("go to github.com").intent is Intent.OPEN_WEBSITE


# ---- routing ----------------------------------------------------------------

def test_play_routes_direct_to_play_music():
    """Direct, no model - and to play_music in the default browser, not the
    automation browser (which failed every music request on 2026-10-04)."""
    decision = FastPathRouter().route("play arijit singh")
    assert decision.tier is Tier.DIRECT
    assert decision.tool_name == "play_music"
    assert decision.model_call_needed is False
    assert decision.tool_args == {"query": "arijit singh", "site": "", "mode": "play"}


def test_hindi_play_routes_to_play_music():
    decision = FastPathRouter().route("मेरा favorite song चला दो")
    assert decision.tier is Tier.DIRECT
    assert decision.tool_args["query"] == "favorite song"


def test_an_unresolvable_site_plans_rather_than_opening_nothing():
    decision = FastPathRouter().route("play something on winamp")
    assert decision.tier is Tier.COMPACT_PLANNER
    assert decision.tool_args == {}
    assert "winamp" in decision.reason


def test_open_youtube_and_play_goes_direct_now():
    """This test used to document a gap: "open youtube AND play X" went to the
    planner - which, on 2026-10-04, failed it every time. play_music opens the
    site *and* plays the track, so it is one direct step now."""
    decision = FastPathRouter().route("open youtube and play arijit singh")
    assert decision.tier is Tier.DIRECT
    assert decision.tool_args == {"query": "arijit singh", "site": "youtube", "mode": "play"}
