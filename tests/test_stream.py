"""Routing a transcript while it is still arriving.

The interesting assertions are about restraint: what the router declines to
commit early, and why warming is allowed where acting is not.
"""

from __future__ import annotations

import pytest

from jarvis.fastpath.intents import Intent
from jarvis.fastpath.router import FastPathRouter, Tier
from jarvis.graph.people import Person, PersonRegistry
from jarvis.reflex.stream import (
    SPECULATABLE,
    StreamingRouter,
    stream_words,
)


@pytest.fixture
def router() -> FastPathRouter:
    reg = PersonRegistry()
    reg.register(
        Person(id="m", canonical_name="Mata Shri",
               aliases=("mummy",), channels=("whatsapp",))
    )
    return FastPathRouter(people=reg)


@pytest.fixture
def stream(router: FastPathRouter) -> StreamingRouter:
    return StreamingRouter(router)


def play(stream: StreamingRouter, utterance: str):
    """Feed an utterance word by word; return (warm, commit, truth)."""
    stream.reset()
    warm = commit = None
    for partial in stream_words(utterance):
        fired = stream.feed(partial)
        if stream.warm and warm is None:
            warm = stream.warm
        if fired and commit is None:
            commit = fired
    truth = stream.final(utterance)
    return warm, commit, truth


# ---- prefixes ---------------------------------------------------------------


def test_stream_words_produces_growing_prefixes():
    assert stream_words("open chrome now") == (
        "open", "open chrome", "open chrome now",
    )
    assert stream_words("") == ()


# ---- warming ----------------------------------------------------------------


def test_a_stable_intent_warms_before_the_sentence_ends(stream):
    warm, _, _ = play(stream, "switch to spotify because the music stopped")
    assert warm is not None
    assert warm.intent is Intent.SWITCH_APP
    assert warm.at_chars < len("switch to spotify because the music stopped")


def test_warming_carries_no_target(stream):
    """No arguments means no wrong arguments. That is the whole licence to warm."""
    warm, _, _ = play(stream, "find my tax documents from last year please")
    assert warm is not None
    assert not hasattr(warm, "tool_args")
    assert not hasattr(warm, "args")


def test_warmers_run_for_the_warmed_intent(stream):
    fired = []
    stream.on_warm(Intent.SWITCH_APP, fired.append)
    play(stream, "switch to spotify because the music stopped")
    assert fired == [Intent.SWITCH_APP]


def test_a_failing_warmer_does_not_break_the_stream(stream):
    stream.on_warm(Intent.SWITCH_APP, lambda i: 1 / 0)
    warm, _, truth = play(stream, "switch to spotify because the music stopped")
    assert warm is not None
    assert truth.tier is Tier.DIRECT


def test_short_utterances_never_warm(stream):
    """Nothing to save, and a two-character agreement is not evidence."""
    warm, _, _ = play(stream, "hi")
    assert warm is None


# ---- what may never be speculated -------------------------------------------


def test_a_gated_intent_is_never_warmed(stream):
    warm, commit, truth = play(stream, "text mummy that i will be home in ten minutes")
    assert warm is None
    assert commit is None
    assert truth.tier is Tier.GATED


def test_high_risk_is_never_warmed(stream):
    warm, commit, truth = play(stream, "transfer money to rahul right now")
    assert warm is None
    assert commit is None
    assert truth.tier is Tier.HIGH_RISK


def test_close_app_is_excluded_even_though_it_is_direct():
    """Closing an editor mid-speculation can lose unsaved work."""
    assert Intent.CLOSE_APP not in SPECULATABLE


def test_copy_text_is_excluded_even_though_it_is_direct():
    """The clipboard has one slot; overwriting it destroys what was there."""
    assert Intent.COPY_TEXT not in SPECULATABLE


def test_the_speculatable_set_is_exactly_the_reversible_five():
    assert SPECULATABLE == {
        Intent.OPEN_APP, Intent.OPEN_WEBSITE, Intent.SWITCH_APP,
        Intent.READ_SCREEN, Intent.SEARCH_FILES,
    }


# ---- committing -------------------------------------------------------------


def test_a_committed_decision_carries_a_tool_call(stream):
    _, commit, _ = play(stream, "find my tax documents from last year please")
    assert commit is not None
    assert commit.decision.tool_name == "search_files"
    assert commit.decision.tier is Tier.DIRECT


def test_a_growing_slot_blocks_commitment(stream):
    """The bug this was rebuilt around: url="github.com to" is not a website."""
    _, commit, truth = play(stream, "go to github.com to look at the pull request")
    assert commit is None
    assert truth.intent is Intent.UNKNOWN


def test_commitment_requires_arguments_to_hold_still(stream):
    """A stable intent alone is a warm, never a commit."""
    warm, commit, _ = play(stream, "switch to spotify because the music stopped")
    assert warm is not None
    assert commit is None


def test_only_the_first_commit_is_returned(stream):
    stream.reset()
    seen = [stream.feed(p) for p in stream_words(
        "find my tax documents from last year please"
    )]
    assert len([s for s in seen if s is not None]) == 1


# ---- the report -------------------------------------------------------------


def test_report_scores_warms_and_commits_separately(stream):
    for utterance in (
        "switch to spotify because the music stopped",
        "find my tax documents from last year please",
        "transfer money to rahul right now",
    ):
        play(stream, utterance)
    report = stream.report
    assert report.utterances == 3
    assert report.warmed_early == 2
    assert report.committed_early == 1
    assert 0.0 <= report.warm_saved_fraction <= 1.0
    assert "WARM" in report.describe() and "COMMIT" in report.describe()


def test_an_empty_report_does_not_divide_by_zero():
    report = StreamingRouter().report
    assert report.warm_rate == 0.0
    assert report.accuracy == 0.0
    assert report.saved_fraction == 0.0


def test_state_does_not_leak_between_utterances(stream):
    play(stream, "switch to spotify because the music stopped")
    assert stream.warm is None  # final() reset it
    assert stream.commit is None


def test_final_returns_the_truth_for_the_whole_utterance(stream):
    _, _, truth = play(stream, "open chrome")
    assert truth.intent is Intent.OPEN_APP
    assert truth.tier is Tier.DIRECT
