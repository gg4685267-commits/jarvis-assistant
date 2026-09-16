"""The voice runtime end to end, without a microphone.

Every stage is the real implementation - wake matching, routing, the state
machine, the barge-in race - with only the two hardware edges faked: the
microphone that produces audio and the player that consumes it. Anything that
needs real hardware is marked and lives at the bottom, deselected by default.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from jarvis.voice.commands import RouteKind, VoiceCommandRouter, VoiceIntent
from jarvis.voice.player import PlaybackResult
from jarvis.voice.runtime import (
    VoiceLoop,
    VoiceLoopConfig,
    VoicePhase,
    VoiceTurn,
)
from jarvis.voice.wake import WakeConfig, WakeWordDetector

AUDIO = object()  # the loop never inspects audio; only the fakes do


class FakeTranscriber:
    def __init__(self, *texts):
        self.texts, self.calls = list(texts), 0

    async def transcribe(self, audio):
        self.calls += 1
        return self.texts.pop(0) if self.texts else ""


class FakeMic:
    """Produces utterances, and optionally a user who talks over the reply."""

    def __init__(self, *utterances, speech_after=None, fail_times=0):
        self.utterances = list(utterances)
        self.speech_after = speech_after
        self.fail_times = fail_times
        self.recorded = 0
        self.monitors = 0
        self.monitor_stopped = 0

    async def record_utterance(self, max_seconds=30.0):
        self.recorded += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise OSError("microphone disconnected")
        return self.utterances.pop(0) if self.utterances else None

    async def wait_for_speech(self, timeout_seconds):
        self.monitors += 1
        if self.speech_after is None:
            await asyncio.sleep(timeout_seconds)
            return False
        await asyncio.sleep(self.speech_after)
        return True

    def stop_monitor(self):
        self.monitor_stopped += 1


class FakePlayer:
    """Behaves like the real one: `stop()` cuts playback short immediately."""

    def __init__(self, duration=0.5):
        self.duration, self.played, self.stops = duration, [], 0
        self._stop = asyncio.Event()

    async def play(self, audio):
        self.played.append(audio)
        self._stop.clear()
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=self.duration)
            return PlaybackResult(played=True, stopped=True, reason="interrupted")
        except asyncio.TimeoutError:
            return PlaybackResult(played=True, stopped=False, reason="completed")

    def stop(self):
        self.stops += 1
        self._stop.set()

    @property
    def is_playing(self):
        return False


class FakeTTS:
    def __init__(self):
        self.spoken = []

    async def synthesize(self, text):
        self.spoken.append(text)
        return b"RIFFfake"


def build(*utterances, wake_text=None, speech_after=None, on_command=None, **config):
    """A loop wired with fakes. `wake_text` is what the local wake pass hears."""
    transcriber = FakeTranscriber(*( [wake_text] if wake_text else [] ))
    wake = WakeWordDetector(WakeConfig(), FakeTranscriber(wake_text or ""))
    loop = VoiceLoop(
        mic=FakeMic(*utterances, speech_after=speech_after),
        transcriber=transcriber,
        tts=FakeTTS(),
        player=FakePlayer(),
        wake=wake,
        router=VoiceCommandRouter(),
        on_command=on_command,
        config=VoiceLoopConfig(**config),
    )
    return loop


# ---- one turn ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_addressed_command_runs_on_one_transcription():
    """The wake pass already has the words; a second listen would be waste."""
    seen = []
    loop = build(AUDIO, wake_text="jarvis open chrome", on_command=lambda r: seen.append(r) or "Opened Chrome.")

    turn = await loop.handle_utterance(AUDIO)

    assert turn.ok and turn.woke
    assert turn.transcript == "open chrome"
    assert turn.route.kind is RouteKind.TOOL
    assert turn.route.tool_name == "open_application"
    assert turn.route.tool_args == {"name": "chrome"}
    assert turn.reply == "Opened Chrome."
    assert turn.model_calls == 0
    # One local transcription for the whole turn, inside the wake check.
    assert loop.wake.transcriber.calls == 1
    assert loop.transcriber.calls == 0


@pytest.mark.asyncio
async def test_phases_walk_the_state_machine():
    loop = build(AUDIO, wake_text="jarvis open chrome", on_command=lambda r: "done")
    turn = await loop.handle_utterance(AUDIO)
    assert turn.phases == (
        VoicePhase.WAKE_DETECTED.value,
        VoicePhase.THINKING.value,
        VoicePhase.EXECUTING.value,
    )


@pytest.mark.asyncio
async def test_unaddressed_speech_costs_nothing():
    calls = []
    loop = build(AUDIO, wake_text="so what do you want for dinner", on_command=lambda r: calls.append(r))
    turn = await loop.handle_utterance(AUDIO)
    assert turn.woke is False and turn.transcript == "" and turn.reply is None
    assert calls == [] and loop.phase is VoicePhase.IDLE
    assert loop.router.stats()["total"] == 0  # routing never even ran


@pytest.mark.asyncio
async def test_uncertain_wake_does_not_act():
    loop = build(AUDIO, wake_text="jars", on_command=lambda r: "should not run")
    turn = await loop.handle_utterance(AUDIO)
    assert turn.woke is False and turn.reply is None


@pytest.mark.asyncio
async def test_control_command_is_answered_without_any_model_or_tool():
    loop = build(AUDIO, wake_text="jarvis what time is it")
    turn = await loop.handle_utterance(AUDIO)
    assert turn.route.kind is RouteKind.SPOKEN_REPLY
    assert turn.instant and turn.model_calls == 0
    assert turn.reply and ":" in turn.reply


@pytest.mark.asyncio
async def test_repeat_replays_the_last_answer():
    loop = build(AUDIO, wake_text="jarvis say that again")
    loop.last_reply = "Chrome is open."
    turn = await loop.handle_utterance(AUDIO)
    assert turn.route.intent is VoiceIntent.REPEAT
    assert turn.reply == "Chrome is open."


@pytest.mark.asyncio
async def test_complex_request_is_the_only_thing_that_costs_a_model_call():
    loop = build(
        AUDIO,
        wake_text="jarvis find the budget report and summarise it and send it on",
        on_command=lambda r: "Working on it.",
    )
    turn = await loop.handle_utterance(AUDIO)
    assert turn.route.kind is RouteKind.PLANNER and turn.model_calls == 1


@pytest.mark.asyncio
async def test_follow_up_needs_no_wake_word():
    loop = build(AUDIO, on_command=lambda r: "ok")
    loop.transcriber = FakeTranscriber("open chrome")
    turn = await loop.handle_utterance(AUDIO, require_wake=False)
    assert turn.transcript == "open chrome" and turn.route.tool_name == "open_application"


# ---- barge-in ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_barge_in_stops_the_reply_immediately():
    loop = build(speech_after=0.02)
    loop.player = FakePlayer(duration=5.0)  # a long reply the user cuts off

    started = time.perf_counter()
    result = await loop.say("Here is a very long answer that nobody asked to hear in full.")
    elapsed = (time.perf_counter() - started) * 1000

    assert result.stopped is True and result.reason == "interrupted by user"
    assert loop.player.stops == 1
    assert loop.phase is VoicePhase.BARGE_IN
    assert loop.barge_ins == 1
    # Cut off in tens of milliseconds, not after the full five seconds.
    assert elapsed < 1000
    assert loop.latency.summary()["barge_in"]["count"] == 1


@pytest.mark.asyncio
async def test_uninterrupted_reply_plays_to_the_end():
    loop = build(speech_after=None)
    loop.player = FakePlayer(duration=0.02)
    result = await loop.say("Short answer.")
    assert result.completed and loop.player.stops == 0
    assert loop.barge_ins == 0
    assert loop.mic.monitor_stopped == 1  # the monitor was told to let go


@pytest.mark.asyncio
async def test_barge_in_can_be_switched_off():
    loop = build(speech_after=0.01, barge_in=False)
    loop.player = FakePlayer(duration=0.02)
    result = await loop.say("Uninterruptible.")
    assert result.completed and loop.mic.monitors == 0


@pytest.mark.asyncio
async def test_failed_synthesis_reports_rather_than_pretending():
    class BrokenTTS:
        async def synthesize(self, text):
            raise RuntimeError("tts provider down")

    loop = build()
    loop.tts = BrokenTTS()
    result = await loop.say("anything")
    assert result.played is False and "tts provider down" in result.reason
    assert loop.phase is VoicePhase.ERROR


# ---- cancellation, failure, recovery ---------------------------------------


@pytest.mark.asyncio
async def test_cancel_stops_playback_and_reports_the_phase():
    loop = build()
    loop.player = FakePlayer(duration=5.0)
    speaking = asyncio.create_task(loop.say("a long answer"))
    await asyncio.sleep(0.02)
    assert loop.cancel() is True
    await asyncio.wait_for(speaking, timeout=2.0)
    assert loop.player.stops == 1


@pytest.mark.asyncio
async def test_cancel_when_idle_reports_nothing_to_cancel():
    assert build().cancel() is False


@pytest.mark.asyncio
async def test_handler_failure_becomes_a_spoken_apology_not_a_crash():
    def explode(route):
        raise RuntimeError("tool exploded")

    loop = build(AUDIO, wake_text="jarvis open chrome", on_command=explode)
    turn = await loop.handle_utterance(AUDIO)
    assert turn.ok is False and turn.error == "tool exploded"
    assert turn.reply == "Something went wrong handling that."
    assert loop.errors == 1


@pytest.mark.asyncio
async def test_loop_reconnects_after_a_microphone_failure():
    loop = build()
    loop.mic = FakeMic(fail_times=2)
    loop.config.reconnect_backoff_seconds = 0.01
    loop.config.max_backoff_seconds = 0.02

    runner = asyncio.create_task(loop.run())
    await asyncio.sleep(0.2)
    await loop.stop()
    await asyncio.wait_for(runner, timeout=2.0)

    assert loop.reconnects >= 2  # it kept coming back rather than dying
    assert loop.mic.recorded > 2


@pytest.mark.asyncio
async def test_loop_refuses_to_start_without_the_pieces_it_needs():
    loop = VoiceLoop(mic=None, transcriber=None)
    assert "no microphone" in loop.blocked_reason()
    await loop.run()
    assert loop.phase is VoicePhase.ERROR and loop.running is False

    loop = VoiceLoop(mic=FakeMic(), transcriber=None)
    assert "faster-whisper" in loop.blocked_reason()


# ---- what the performance gate asks for ------------------------------------


@pytest.mark.asyncio
async def test_metrics_report_model_calls_per_turn():
    loop = build(on_command=lambda r: "ok")
    loop.transcriber = FakeTranscriber("open chrome", "what time is it", "write me a sonnet")
    for _ in range(3):
        await loop.handle_utterance(AUDIO, require_wake=False)

    metrics = loop.metrics()
    assert metrics["turns"] == 3
    assert metrics["model_calls"] == 1  # only the sonnet needed one
    assert metrics["model_calls_per_turn"] == pytest.approx(1 / 3, abs=0.01)
    assert metrics["instant_turns"] == 1
    assert "voice_turn" in metrics["latency_ms"]


@pytest.mark.asyncio
async def test_a_fast_path_turn_is_far_below_human_reaction_time():
    """No wake pass, no model, no tool: the runtime's own overhead only."""
    loop = build()
    loop.transcriber = FakeTranscriber(*(["what time is it"] * 20))
    for _ in range(20):
        await loop.handle_utterance(AUDIO, require_wake=False)
    summary = loop.latency.summary()["voice_turn"]
    assert summary["p95"] < 50.0, summary


@pytest.mark.asyncio
async def test_status_never_claims_more_than_is_wired():
    loop = build()
    status = loop.status()
    assert status["phase"] == VoicePhase.IDLE.value
    assert status["blocked"] is None
    assert status["wake"]["words"] == ["jarvis", "hey jarvis"]


# ---- real hardware, run deliberately ---------------------------------------


@pytest.mark.hardware
@pytest.mark.asyncio
async def test_real_microphone_and_speaker_round_trip():
    """Drives the actual devices. Not part of the unattended suite."""
    from jarvis.voice.player import AudioPlayer
    from jarvis.voice.runtime import SoundDeviceMicrophone

    mic = SoundDeviceMicrophone.build()
    assert mic is not None, "no microphone"
    assert AudioPlayer.available(), "no speaker"
    heard = await mic.wait_for_speech(timeout_seconds=3.0)
    assert isinstance(heard, bool)
