"""Typed commands get the same instant answers as spoken ones.

Seen 2026-10-08: typed "what time is it" (island, hotkey, /api/command) took
7-35 s, because it went through the planner and the 4B model, while the same
words spoken were answered locally by the voice router in microseconds.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from jarvis.main import JARVIS
from jarvis.voice.commands import VoiceCommandRouter, VoiceIntent


def make_jarvis(router=None):
    """Only what the typed path touches: no models, no mic, no UI."""
    app = JARVIS.__new__(JARVIS)
    app._busy = False
    app.logger = logging.getLogger("test.typed")
    app.voice_loop = SimpleNamespace(router=router) if router else None
    app.planned = []

    async def respond_to(text):
        app.planned.append(text)
        return "planned"

    app._respond_to = respond_to
    return app


@pytest.mark.asyncio
async def test_typed_time_is_answered_without_the_planner():
    app = make_jarvis(VoiceCommandRouter(fastpath=None))

    reply = await app._command_from_ui("what time is it")

    assert reply.startswith("It's")
    assert app.planned == []


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["what is the time", "what is the date", "what is today's date?"])
async def test_plain_phrasings_of_time_and_date_are_instant(text):
    app = make_jarvis(VoiceCommandRouter(fastpath=None))

    await app._command_from_ui(text)

    assert app.planned == []


@pytest.mark.asyncio
async def test_a_question_about_some_other_date_is_not_answered_with_today():
    app = make_jarvis(VoiceCommandRouter(fastpath=None))

    await app._command_from_ui("what is the date of my exam")

    assert app.planned == ["what is the date of my exam"]


@pytest.mark.asyncio
async def test_typed_control_runs_its_handler():
    router = VoiceCommandRouter(fastpath=None)
    router.register_control(VoiceIntent.TASK_STATUS, lambda route: "Nothing running right now.")
    app = make_jarvis(router)

    assert await app._command_from_ui("what are you doing") == "Nothing running right now."
    assert app.planned == []


@pytest.mark.asyncio
async def test_anything_else_still_goes_to_the_engine():
    app = make_jarvis(VoiceCommandRouter(fastpath=None))

    assert await app._command_from_ui("open notepad") == "planned"
    assert app.planned == ["open notepad"]


@pytest.mark.asyncio
async def test_without_a_voice_loop_typing_still_works():
    app = make_jarvis(router=None)

    assert await app._command_from_ui("what time is it") == "planned"
