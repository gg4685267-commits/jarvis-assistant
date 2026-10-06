"""Tests for the deterministic fast path.

Three things matter here: the classifier recognises natural phrasings across
every intent without a model call, it never guesses when it is not sure, and
the router picks the tier the design promises - DIRECT fast enough that
skipping the LLM is actually worth it.
"""

from __future__ import annotations

import time

import pytest

from jarvis.fastpath.intents import Intent, IntentClassifier
from jarvis.fastpath.router import FastPathRouter, Tier

classifier = IntentClassifier()


# ---- classification accuracy across phrasings (25+) -----------------------

PHRASINGS = [
    # PLAY
    ("play arijit singh", Intent.PLAY),
    ("play tum hi ho on spotify", Intent.PLAY),
    ("put on some jazz", Intent.PLAY),
    # ASK_AI, RUN_MACRO, WEB_SEARCH
    ("ask claude what is rust", Intent.ASK_AI),
    ("macro alpha", Intent.RUN_MACRO),
    ("search google for weather in delhi", Intent.WEB_SEARCH),
    ("volume up", Intent.DEVICE),
    ("take a screenshot", Intent.SCREENSHOT),
    # SEND_MESSAGE
    ("message rahul that the build is green", Intent.SEND_MESSAGE),
    ("tell aman the deploy finished", Intent.SEND_MESSAGE),
    ("text mummy im on my way", Intent.SEND_MESSAGE),
    # OPEN_APP
    ("open chrome", Intent.OPEN_APP),
    ("launch vs code", Intent.OPEN_APP),
    ("start spotify", Intent.OPEN_APP),
    ("can you open notepad please", Intent.OPEN_APP),
    ("hey jarvis, open discord", Intent.OPEN_APP),
    # OPEN_WEBSITE
    ("go to github.com", Intent.OPEN_WEBSITE),
    ("open google.com", Intent.OPEN_WEBSITE),
    ("visit reddit.com", Intent.OPEN_WEBSITE),
    ("navigate to youtube.com", Intent.OPEN_WEBSITE),
    ("github.com", Intent.OPEN_WEBSITE),
    # READ_SCREEN
    ("what's on my screen", Intent.READ_SCREEN),
    ("what is on my screen", Intent.READ_SCREEN),
    ("what am I looking at", Intent.READ_SCREEN),
    ("read the screen", Intent.READ_SCREEN),
    # SEARCH_FILES
    ("find the budget spreadsheet", Intent.SEARCH_FILES),
    ("search for my resume", Intent.SEARCH_FILES),
    ("find my tax documents", Intent.SEARCH_FILES),
    ("locate the presentation file", Intent.SEARCH_FILES),
    # COPY_TEXT
    ("copy that to the clipboard", Intent.COPY_TEXT),
    ("copy this text", Intent.COPY_TEXT),
    ("copy the invoice number", Intent.COPY_TEXT),
    # SWITCH_APP
    ("switch to spotify", Intent.SWITCH_APP),
    ("switch back to chrome", Intent.SWITCH_APP),
    ("go back to notepad", Intent.SWITCH_APP),
    # CLOSE_APP
    ("close notepad", Intent.CLOSE_APP),
    ("quit spotify", Intent.CLOSE_APP),
    ("exit discord", Intent.CLOSE_APP),
    ("kill chrome", Intent.CLOSE_APP),
    # RUN_WORKFLOW
    ("run my morning routine", Intent.RUN_WORKFLOW),
    ("start my evening workflow", Intent.RUN_WORKFLOW),
    ("do my daily routine", Intent.RUN_WORKFLOW),
    # TASK_STATUS
    ("how's that task going", Intent.TASK_STATUS),
    ("what's the status", Intent.TASK_STATUS),
    ("is it done yet", Intent.TASK_STATUS),
    ("how far along are we", Intent.TASK_STATUS),
    # CONTINUE_TASK
    ("keep going with that", Intent.CONTINUE_TASK),
    ("keep going", Intent.CONTINUE_TASK),
    ("continue that", Intent.CONTINUE_TASK),
    ("resume", Intent.CONTINUE_TASK),
    # ---- phone intents, added with the phone bridge ------------------------
    # CALL_CONTACT - named, pronominal, and the two non-English forms of the
    # same command. All four must reach one intent; which *person* they mean
    # is the resolver's problem, not the classifier's.
    ("call rahul", Intent.CALL_CONTACT),
    ("call him", Intent.CALL_CONTACT),
    ("give aman a call", Intent.CALL_CONTACT),
    ("call the person I just messaged", Intent.CALL_CONTACT),
    ("एक बंदे को call लगा दो", Intent.CALL_CONTACT),
    ("jisko abhi msg kiya tha usko call kar", Intent.CALL_CONTACT),
    # READ_NOTIFICATION
    ("read my notifications", Intent.READ_NOTIFICATION),
    ("what did he send", Intent.READ_NOTIFICATION),
    ("read the last message", Intent.READ_NOTIFICATION),
    # SUMMARIZE_NOTIFICATION
    ("summarize my notifications", Intent.SUMMARIZE_NOTIFICATION),
    ("what did i miss", Intent.SUMMARIZE_NOTIFICATION),
    # REPLY_TO_MESSAGE
    ("reply to him saying I am on my way", Intent.REPLY_TO_MESSAGE),
    ("reply that the build is green", Intent.REPLY_TO_MESSAGE),
    # SEARCH_CONTACT
    ("whats rahuls number", Intent.SEARCH_CONTACT),
    ("find aman in my contacts", Intent.SEARCH_CONTACT),
    # CHECK_CALL_STATUS
    ("is the call connected", Intent.CHECK_CALL_STATUS),
    ("call status", Intent.CHECK_CALL_STATUS),
    # CHECK_MESSAGE_STATUS
    ("was my message delivered", Intent.CHECK_MESSAGE_STATUS),
    ("did he read my message", Intent.CHECK_MESSAGE_STATUS),
    # REPEAT_LAST_ACTION
    ("do that again", Intent.REPEAT_LAST_ACTION),
    ("repeat that", Intent.REPEAT_LAST_ACTION),
    # RETRY_ACTION
    ("try again", Intent.RETRY_ACTION),
    ("retry", Intent.RETRY_ACTION),
    # CANCEL_ACTION
    ("cancel that", Intent.CANCEL_ACTION),
    ("never mind", Intent.CANCEL_ACTION),
    ("hang up", Intent.CANCEL_ACTION),
]


@pytest.mark.parametrize("text,expected", PHRASINGS)
def test_classifies_natural_phrasings(text, expected):
    match = classifier.classify(text)
    assert match.intent == expected, f"{text!r} -> {match.intent}, wanted {expected}"
    assert match.confidence >= classifier.MIN_CONFIDENCE


def test_at_least_25_phrasings_covered():
    assert len(PHRASINGS) >= 25


def test_covers_every_non_unknown_intent():
    covered = {expected for _, expected in PHRASINGS}
    all_but_unknown = set(Intent) - {Intent.UNKNOWN}
    assert covered == all_but_unknown


# ---- slot extraction -------------------------------------------------------

def test_open_app_extracts_app_slot():
    match = classifier.classify("open chrome")
    assert match.slots.get("app") == "chrome"


def test_open_website_extracts_url_slot():
    match = classifier.classify("go to github.com")
    assert match.slots.get("url") == "github.com"


def test_search_files_extracts_query_slot():
    match = classifier.classify("find the budget spreadsheet")
    assert match.slots.get("query") == "budget spreadsheet"


def test_run_workflow_extracts_workflow_slot():
    match = classifier.classify("run my morning routine")
    assert match.slots.get("workflow") == "morning"


# ---- website vs app disambiguation -----------------------------------------

def test_bare_domain_is_website_not_app():
    assert classifier.classify("open amazon.com").intent == Intent.OPEN_WEBSITE


def test_known_app_name_is_app_not_website():
    assert classifier.classify("open spotify").intent == Intent.OPEN_APP


def test_full_url_is_website():
    match = classifier.classify("open https://example.com/page")
    assert match.intent == Intent.OPEN_WEBSITE


# ---- normalisation ----------------------------------------------------------

def test_strips_wake_word_and_politeness():
    a = classifier.classify("hey jarvis, please open chrome")
    b = classifier.classify("open chrome")
    assert a.intent == b.intent == Intent.OPEN_APP
    assert a.slots == b.slots


def test_case_and_punctuation_insensitive():
    a = classifier.classify("OPEN CHROME!!")
    assert a.intent == Intent.OPEN_APP


# ---- UNKNOWN safety: never guess -------------------------------------------

UNKNOWN_PHRASES = [
    "tell me a joke",
    "what's the weather today",
    "write a poem about the ocean",
    "why is the sky blue",
    "explain quantum computing",
    "",
    "   ",
    "asdkfjaslkdfj",
]


@pytest.mark.parametrize("text", UNKNOWN_PHRASES)
def test_unknown_returns_zero_confidence(text):
    match = classifier.classify(text)
    assert match.intent == Intent.UNKNOWN
    assert match.confidence == 0.0


def test_unknown_never_appears_with_nonzero_confidence():
    # A guarantee, not a spot check: nothing in the classifier's design should
    # ever be able to return UNKNOWN with confidence > 0 - that combination
    # would mean "I don't know, but here's a number anyway".
    for text in UNKNOWN_PHRASES + [p for p, _ in PHRASINGS]:
        match = classifier.classify(text)
        if match.intent == Intent.UNKNOWN:
            assert match.confidence == 0.0


# ---- routing tiers ----------------------------------------------------------

def test_direct_route_for_confident_intent_with_handler():
    router = FastPathRouter()
    decision = router.route("open chrome")
    assert decision.tier == Tier.DIRECT
    assert decision.model_call_needed is False
    assert decision.tool_name == "open_application"
    assert decision.tool_args == {"name": "chrome"}


def test_direct_route_website():
    router = FastPathRouter()
    decision = router.route("go to github.com")
    assert decision.tier == Tier.DIRECT
    assert decision.tool_name == "browser_navigate"
    assert decision.tool_args == {"url": "github.com"}


def test_high_risk_bypasses_direct_even_for_simple_wording():
    router = FastPathRouter()
    decision = router.route("delete everything permanently")
    assert decision.tier == Tier.HIGH_RISK
    assert decision.model_call_needed is True


def test_high_risk_hint_forces_high_risk_tier():
    router = FastPathRouter()
    decision = router.route("open chrome", high_risk_hint=True)
    assert decision.tier == Tier.HIGH_RISK


def test_workflow_replay_for_known_workflow_name():
    router = FastPathRouter()
    decision = router.route(
        "run my morning routine", known_workflows=["morning routine"]
    )
    assert decision.tier == Tier.WORKFLOW_REPLAY
    assert decision.tool_args["workflow"] == "morning routine"


def test_run_workflow_without_known_workflow_falls_through():
    router = FastPathRouter()
    decision = router.route("run my morning routine", known_workflows=())
    # RUN_WORKFLOW has no registered tool handler, so a confident match still
    # cannot go DIRECT - it must fall through to a planning tier rather than
    # invent a tool call.
    assert decision.tier in (Tier.COMPACT_PLANNER, Tier.FULL_PLANNER)
    assert decision.model_call_needed is True


def test_compact_planner_for_short_unmatched_request():
    router = FastPathRouter()
    decision = router.route("summarize this")
    assert decision.tier == Tier.COMPACT_PLANNER
    assert decision.model_call_needed is True


def test_full_planner_for_long_multiclause_request():
    router = FastPathRouter()
    decision = router.route(
        "open chrome and then go to github.com and after that find my resume "
        "and also copy the link to the clipboard for later"
    )
    assert decision.tier == Tier.FULL_PLANNER
    assert decision.model_call_needed is True


def test_full_planner_for_long_request_by_word_count_alone():
    router = FastPathRouter()
    long_text = " ".join(["word"] * 20)
    decision = router.route(long_text)
    assert decision.tier == Tier.FULL_PLANNER


def test_unknown_intent_never_routes_direct():
    router = FastPathRouter()
    decision = router.route("tell me a joke")
    assert decision.tier != Tier.DIRECT
    assert decision.model_call_needed is True


def test_custom_registration_overrides_default_handler():
    router = FastPathRouter()
    router.register(
        Intent.OPEN_APP, "custom_open", lambda slots: {"target": slots.get("app")}
    )
    decision = router.route("open chrome")
    assert decision.tool_name == "custom_open"
    assert decision.tool_args == {"target": "chrome"}


# ---- llm_calls_avoided counting --------------------------------------------

def test_stats_counts_routes_per_tier_and_llm_calls_avoided():
    router = FastPathRouter()
    router.route("open chrome")  # DIRECT, no LLM
    router.route("switch to spotify")  # DIRECT, no LLM
    router.route("delete everything permanently")  # HIGH_RISK, LLM
    router.route("tell me a joke")  # planner tier, LLM

    stats = router.stats()
    assert stats["counts"][Tier.DIRECT.value] == 2
    assert stats["counts"][Tier.HIGH_RISK.value] == 1
    assert stats["total_routes"] == 4
    assert stats["llm_calls_avoided"] == 2


def test_stats_start_empty():
    router = FastPathRouter()
    stats = router.stats()
    assert stats["total_routes"] == 0
    assert stats["llm_calls_avoided"] == 0


# ---- timing: a DIRECT decision must be fast --------------------------------

def test_direct_route_decision_under_5ms():
    router = FastPathRouter()
    # Warm up (import caches, regex compilation already happened at module
    # load, but keep this honest about first-call cost too).
    router.route("open chrome")

    samples = []
    for _ in range(50):
        start = time.perf_counter()
        decision = router.route("open chrome")
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        samples.append(elapsed_ms)
        assert decision.tier == Tier.DIRECT

    worst = max(samples)
    assert worst < 5.0, f"DIRECT route decision took {worst:.3f}ms, wanted < 5ms"


# ---- searching a named media site (2026-10-03) -----------------------------
#
# "search X on youtube" used to fall into SEARCH_FILES and search the disk, and
# "open youtube and search X" fell through to the planner. Both are PLAY: it
# already lands on the site's search results, which is what "search" means.


@pytest.mark.parametrize(
    "text, query, site",
    [
        ("Open YouTube and search Aditya Singh", "aditya singh", "youtube"),
        ("open youtube and search for lofi beats", "lofi beats", "youtube"),
        ("search aditya singh on youtube", "aditya singh", "youtube"),
        ("search for tum hi ho on spotify", "tum hi ho", "spotify"),
        ("search youtube for aditya singh", "aditya singh", "youtube"),
        ("youtube pe aditya singh search karo", "aditya singh", "youtube"),
        ("youtube par lofi beats dhundo", "lofi beats", "youtube"),
    ],
)
def test_site_search_routes_to_play_with_slots(text, query, site):
    match = classifier.classify(text)
    assert match.intent is Intent.PLAY
    assert match.slots == {"query": query, "app": site, "mode": "search"}


def test_site_search_goes_direct_to_the_results_page():
    decision = FastPathRouter().route("Open YouTube and search Aditya Singh")
    assert decision.tier == Tier.DIRECT
    assert decision.tool_name == "play_music"
    assert decision.tool_args == {"query": "aditya singh", "site": "youtube", "mode": "search"}


@pytest.mark.parametrize(
    "text",
    [
        "search for my resume",  # no site named: still a file search
        "search my notes on drive",  # drive has no media URL template
    ],
)
def test_search_without_a_media_site_is_not_play(text):
    assert classifier.classify(text).intent is not Intent.PLAY


def test_site_search_with_a_multi_clause_query_is_not_trusted():
    match = classifier.classify(
        "open youtube and search aditya singh and then email it to rahul"
    )
    assert match.intent is not Intent.PLAY


@pytest.mark.parametrize(
    "text, query",
    [
        ("YouTube pe Aditya Singh ke gaane chala do", "aditya singh gaane"),
        ("Jarvis YouTube pe Aditya Singh ke gaana chala do.", "aditya singh gaana"),
        ("youtube par arijit singh chala do", "arijit singh"),
        ("play aditya singh on youtube", "aditya singh"),
    ],
)
def test_hinglish_play_on_a_named_site_moves_the_site_out_of_the_query(text, query):
    match = classifier.classify(text)
    assert match.intent is Intent.PLAY
    assert match.slots == {"query": query, "app": "youtube"}


def test_misheard_pe_as_p_does_not_leak_into_the_query():
    match = classifier.classify("Jarvis Spotify P Lofi music chala do")
    assert match.intent is Intent.PLAY
    assert match.slots == {"query": "lofi music", "app": "spotify"}


# ---- 2026-10-06 audit regressions ------------------------------------------

@pytest.mark.parametrize("text", [
    "play some music on the youtube",
    "open the youtube and play kesariya",
    "search kesariya on the youtube",
])
def test_the_before_a_site_name_does_not_send_play_to_the_planner(text):
    # "on the youtube" went to the planner on 2026-10-05, which played two playlists.
    d = FastPathRouter().route(text)
    assert d.tool_name == "play_music"
    assert d.tool_args["site"] == "youtube"


@pytest.mark.parametrize("text,query", [
    ("search google for weather in delhi", "weather in delhi"),
    ("google best laptops", "best laptops"),
    ("search the web for python asyncio", "python asyncio"),
    ("look up ipl score online", "ipl score"),
    ("google pe weather search karo", "weather"),
])
def test_web_searches_go_to_the_web_not_the_disk(text, query):
    d = FastPathRouter().route(text)
    assert d.tool_name == "web_search"
    assert d.tool_args == {"query": query}


def test_file_search_still_searches_files():
    assert FastPathRouter().route("find the budget spreadsheet").tool_name == "search_files"


@pytest.mark.parametrize("text", ["close unused apps", "close all background apps", "close idle apps"])
def test_unused_apps_is_not_an_app_name(text):
    assert classifier.classify(text).intent is not Intent.CLOSE_APP
