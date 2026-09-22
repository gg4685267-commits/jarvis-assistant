"""The voice fast path: what never reaches a model, and why."""

from __future__ import annotations

import time
from datetime import datetime

import pytest

from jarvis.voice.commands import (
    RouteKind,
    VoiceCommandRouter,
    VoiceIntent,
    clean,
    strip_wake_word,
)

CLOCK = lambda: datetime(2026, 9, 11, 15, 5)  # noqa: E731


def router():
    return VoiceCommandRouter(clock=CLOCK)


# ---- cleaning spoken input --------------------------------------------------


@pytest.mark.parametrize(
    "said,expected",
    [
        ("jarvis open chrome", "open chrome"),
        ("Hey Jarvis, open chrome", "open chrome"),
        ("okay jarvis: open chrome", "open chrome"),
        ("jervis open chrome", "open chrome"),
        ("open chrome", "open chrome"),
    ],
)
def test_wake_word_is_stripped_from_the_command(said, expected):
    assert strip_wake_word(said).lower() == expected


@pytest.mark.parametrize(
    "said,expected",
    [
        ("um, could you please open chrome for me", "open chrome"),
        ("jarvis, uh, read the screen thanks", "read the screen"),
        ("open chrome", "open chrome"),
    ],
)
def test_hesitation_and_politeness_are_dropped(said, expected):
    assert clean(said).lower() == expected


# ---- assistant-level commands, answered locally ----------------------------


def test_time_is_answered_from_the_clock_with_no_model():
    route = router().route("jarvis what time is it")
    assert route.kind is RouteKind.SPOKEN_REPLY
    assert route.intent is VoiceIntent.TIME
    assert "3:05" in route.reply
    assert route.model_call_needed is False and route.instant


def test_date_is_answered_from_the_clock():
    route = router().route("what's the date")
    assert route.intent is VoiceIntent.DATE and "Friday" in route.reply


@pytest.mark.parametrize(
    "said,intent",
    [
        ("pause perception", VoiceIntent.PAUSE_PERCEPTION),
        ("stop watching the screen", VoiceIntent.PAUSE_PERCEPTION),
        ("resume perception", VoiceIntent.RESUME_PERCEPTION),
        ("turn on monitoring", VoiceIntent.RESUME_PERCEPTION),
        ("what are you doing", VoiceIntent.TASK_STATUS),
        ("show the current task", VoiceIntent.TASK_STATUS),
        ("continue", VoiceIntent.CONTINUE_TASK),
        ("keep going", VoiceIntent.CONTINUE_TASK),
        ("stop", VoiceIntent.STOP_TASK),
        ("cancel that", VoiceIntent.CANCEL),
        ("never mind", VoiceIntent.CANCEL),
        ("say that again", VoiceIntent.REPEAT),
    ],
)
def test_runtime_controls_are_recognised(said, intent):
    route = router().route(said)
    assert route.intent is intent
    assert route.model_call_needed is False
    assert route.kind in (RouteKind.CONTROL, RouteKind.SPOKEN_REPLY)


def test_control_handlers_are_dispatchable():
    r = router()
    r.register_control(VoiceIntent.STOP_TASK, lambda route: "stopped")
    route = r.route("stop the task")
    assert r.handler_for(route.intent)(route) == "stopped"


# ---- tools, via the shared fast-path router --------------------------------


@pytest.mark.parametrize(
    "said,tool",
    [
        ("jarvis open chrome", "open_application"),
        ("go to github.com", "browser_navigate"),
        ("what's on my screen", "ui_read"),
        ("close notepad", "close_application"),
        ("switch to spotify", "focus_window"),
    ],
)
def test_common_commands_become_direct_tool_calls(said, tool):
    route = router().route(said)
    assert route.kind is RouteKind.TOOL
    assert route.tool_name == tool
    assert route.model_call_needed is False


def test_complex_requests_still_go_to_the_planner():
    route = router().route(
        "jarvis find the quarterly report and then summarise it and email it to the team"
    )
    assert route.kind is RouteKind.PLANNER and route.model_call_needed is True


def test_silence_produces_no_route_and_no_model_call():
    route = router().route("   ")
    assert route.reply is None and route.model_call_needed is False


# ---- the point of all this: latency and model calls ------------------------


def test_routing_is_far_faster_than_a_model_call():
    r = router()
    samples = []
    for said in ("jarvis open chrome", "what time is it", "stop", "go to github.com") * 25:
        started = time.perf_counter()
        r.route(said)
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    assert samples[len(samples) // 2] < 1.0  # p50 under a millisecond
    assert max(samples) < 10.0


def test_stats_count_what_was_avoided():
    r = router()
    for said in ("open chrome", "what time is it", "stop", "write me a haiku about ships"):
        r.route(said)
    stats = r.stats()
    assert stats["total"] == 4
    assert stats["model_calls_avoided"] == 3
    assert stats["routes"]["planner"] == 1


# ---- CLARIFY reaches the speaker (added with the phone bridge) --------------

def test_a_clarify_question_is_spoken_back_without_a_model():
    """§28A's "Rahul or Aman?" has to actually be asked out loud.

    Before this, CLARIFY fell through to the planner branch: the question was
    written, cost nothing, and was discarded - so a spoken "call someone" with
    two candidates failed silently on a machine with no model.
    """
    from jarvis.fastpath.router import FastPathRouter
    from jarvis.graph.people import Person, PersonRegistry
    from jarvis.interaction.graph import InteractionGraph
    from jarvis.interaction.resolver import ContextualResolver

    people = PersonRegistry()
    people.register(Person(id="r", canonical_name="Rahul Sharma", aliases=("rahul",), phone="+911"))
    people.register(Person(id="a", canonical_name="Aman Verma", aliases=("aman",), phone="+912"))
    graph = InteractionGraph()
    resolver = ContextualResolver(graph, people=people)
    resolver.note_outgoing_message("Rahul Sharma")
    resolver.note_outgoing_message("Aman Verma")

    commands = VoiceCommandRouter(clock=CLOCK, fastpath=FastPathRouter(people=people, resolver=resolver))
    route = commands.route("jarvis call someone")

    assert route.kind is RouteKind.SPOKEN_REPLY
    assert route.model_call_needed is False
    assert route.instant is True
    assert " or " in route.reply


def test_a_resolved_contextual_call_takes_the_tool_shortcut():
    from jarvis.fastpath.router import FastPathRouter
    from jarvis.graph.people import Person, PersonRegistry
    from jarvis.interaction.graph import InteractionGraph
    from jarvis.interaction.resolver import ContextualResolver

    people = PersonRegistry()
    people.register(
        Person(id="r", canonical_name="Rahul Sharma", aliases=("rahul",), phone="+919812345678")
    )
    graph = InteractionGraph()
    resolver = ContextualResolver(graph, people=people)
    resolver.note_outgoing_message("Rahul Sharma")

    commands = VoiceCommandRouter(clock=CLOCK, fastpath=FastPathRouter(people=people, resolver=resolver))
    route = commands.route("jarvis call the person I just messaged")

    assert route.kind is RouteKind.TOOL
    assert route.tool_name == "phone_call"
    assert route.model_call_needed is False
    assert route.tool_args["number"] == "+919812345678"
