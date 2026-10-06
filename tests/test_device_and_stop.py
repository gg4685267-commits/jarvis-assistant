"""Instant device commands, and "stop" no longer freezing JARVIS (2026-10-06)."""

import asyncio

import pytest

from jarvis.fastpath.router import FastPathRouter
from jarvis.tools.base import ToolContext
from jarvis.tools.device_control import VK, VOLUME_STEPS, DeviceControlTool
from jarvis.voice.commands import RouteKind, VoiceCommandRouter, VoiceIntent


def run(tool, args):
    return asyncio.run(tool.run(args, ToolContext()))


def fake_tool():
    calls = {"keys": [], "volume": [], "lock": 0}

    def lock():
        calls["lock"] += 1

    tool = DeviceControlTool(press=calls["keys"].append, set_volume=calls["volume"].append, lock=lock)
    return tool, calls


def test_volume_up_presses_the_key_five_times():
    tool, calls = fake_tool()
    assert run(tool, {"action": "volume_up"}).ok
    assert calls["keys"] == [VK["volume_up"]] * VOLUME_STEPS


def test_pause_is_one_media_key():
    tool, calls = fake_tool()
    run(tool, {"action": "play_pause"})
    assert calls["keys"] == [VK["play_pause"]]


@pytest.mark.parametrize("given,expected", [(30, 30), (150, 100), (-5, 0)])
def test_set_volume_is_clamped(given, expected):
    tool, calls = fake_tool()
    assert run(tool, {"action": "set_volume", "level": given}).ok
    assert calls["volume"] == [expected]


def test_lock_screen_locks_once_and_presses_nothing():
    tool, calls = fake_tool()
    run(tool, {"action": "lock_screen"})
    assert calls["lock"] == 1 and calls["keys"] == []


def test_unknown_action_is_refused():
    tool, calls = fake_tool()
    with pytest.raises(Exception):
        run(tool, {"action": "format_c"})
    assert calls["keys"] == []


def voice():
    return VoiceCommandRouter(fastpath=FastPathRouter())


@pytest.mark.parametrize("text,action", [
    ("stop the music", "play_pause"), ("pause", "play_pause"), ("gaana band karo", "play_pause"),
    ("resume the music", "play_pause"), ("next song", "next"), ("skip", "next"),
    ("previous song", "previous"), ("volume up", "volume_up"), ("awaaz kam karo", "volume_down"),
    ("mute", "mute"), ("lock the screen", "lock_screen"),
])
def test_device_phrases_are_instant_tool_calls(text, action):
    route = voice().route(text)
    assert route.kind is RouteKind.TOOL and route.tool_name == "device_control"
    assert route.tool_args["action"] == action


def test_set_volume_carries_the_level():
    route = voice().route("set volume to 30")
    assert route.tool_args == {"action": "set_volume", "level": 30}


def test_screenshot_is_instant():
    assert voice().route("take a screenshot").tool_name == "screenshot"


@pytest.mark.parametrize("text", ["stop", "jarvis stop", "stop it", "cancel", "ruko", "band karo"])
def test_plain_stop_is_the_non_latching_stop(text):
    assert voice().route(text).intent is VoiceIntent.STOP_TASK


@pytest.mark.parametrize("text", ["emergency stop", "stop everything", "abort all"])
def test_emergency_stop_needs_the_words(text):
    assert voice().route(text).intent is VoiceIntent.EMERGENCY_STOP


@pytest.mark.parametrize("text", ["release the emergency stop", "clear the e stop", "turn off the emergency stop"])
def test_release_is_reachable_by_voice(text):
    # It used to match STOP_TASK and engage the stop again.
    assert voice().route(text).intent is VoiceIntent.RELEASE_STOP


@pytest.mark.parametrize("text", ["bus stop near me", "don't stop", "cancel the unused app", "stop listening for songs"])
def test_sentences_containing_stop_do_not_stop_anything(text):
    assert voice().route(text).intent not in (VoiceIntent.STOP_TASK, VoiceIntent.EMERGENCY_STOP)


def test_plain_stop_does_not_latch_but_emergency_does():
    from jarvis.permissions.policy import EmergencyStop

    class Engine:
        def cancel_all(self):
            return 1

    class Audit:
        def record(self, **_):
            pass

    from jarvis.tasks.action_engine import ActionEngine
    fake = ActionEngine.__new__(ActionEngine)
    fake.estop, fake.engine, fake.audit = EmergencyStop(), Engine(), Audit()
    assert fake.cancel_running("test") == 1 and not fake.estop.engaged
    fake.emergency_stop("test")
    assert fake.estop.engaged
    fake.resume()
    assert not fake.estop.engaged
