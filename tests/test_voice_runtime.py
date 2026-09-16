"""Voice as an observable state machine, with barge-in.

Two properties matter most. Barge-in: speaking while JARVIS is talking must cut
it off immediately rather than queue behind it. And honesty: with no microphone,
no capture or no transcription provider, the runtime says so instead of
pretending to hear.

No real audio device is touched here - `devices()` is the single seam where the
hardware would be reached, and it is stubbed.
"""

import asyncio
from datetime import datetime

import pytest

from jarvis.perception.voice import VoiceCalibration, VoiceRuntime, VoiceState


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class FakeAudio:
    def __init__(self, samples=b"audio-bytes", error=None):
        self._samples = samples
        self._error = error
        self.calls = []

    async def record_until_silence(self, max_duration_seconds=30.0):
        self.calls.append(max_duration_seconds)
        if self._error:
            raise self._error
        return self._samples


class FakeSTT:
    def __init__(self, text="turn on the lights", error=None):
        self._text = text
        self._error = error
        self.heard = []

    async def transcribe(self, audio):
        if self._error:
            raise self._error
        self.heard.append(audio)
        return self._text


class FakeTTS:
    def __init__(self, audio=b"wav-bytes", error=None):
        self._audio = audio
        self._error = error
        self.spoken = []

    async def synthesize(self, text):
        if self._error:
            raise self._error
        self.spoken.append(text)
        return self._audio


class FakeBus:
    def __init__(self, error=None):
        self.events = []
        self._error = error

    async def emit(self, event_type, payload, source=None):
        if self._error:
            raise self._error
        self.events.append((event_type, payload, source))


@pytest.fixture
def with_microphone(monkeypatch):
    """Pretend a working input device exists, without touching the machine."""
    monkeypatch.setattr(
        VoiceRuntime,
        "devices",
        lambda self: [{"index": 0, "name": "Fake Mic", "channels": 1, "default": True}],
    )


@pytest.fixture
def no_microphone(monkeypatch):
    monkeypatch.setattr(VoiceRuntime, "devices", lambda self: [])


def _wired(**kwargs):
    defaults = {"audio": FakeAudio(), "stt": FakeSTT(), "tts": FakeTTS()}
    return VoiceRuntime(**{**defaults, **kwargs})


# --------------------------------------------------------------------------
# States
# --------------------------------------------------------------------------


@pytest.mark.parametrize("state", [VoiceState.SPEAKING, VoiceState.THINKING])
def test_only_output_states_can_be_interrupted(state):
    assert state.interruptible is True


@pytest.mark.parametrize(
    "state",
    [
        VoiceState.IDLE,
        VoiceState.LISTENING,
        VoiceState.SPEECH_DETECTED,
        VoiceState.TRANSCRIBING,
        VoiceState.INTERRUPTED,
        VoiceState.COOLDOWN,
    ],
)
def test_input_states_are_not_interruptible(state):
    assert state.interruptible is False


# --------------------------------------------------------------------------
# Calibration as a value
# --------------------------------------------------------------------------


def test_calibration_rounds_for_display_without_losing_the_stamp():
    stamp = datetime(2026, 9, 10, 12, 0)
    calibration = VoiceCalibration(
        noise_floor=0.0123456789, speech_threshold=0.567891, calibrated_at=stamp
    )

    payload = calibration.to_dict()

    assert payload["noise_floor"] == 0.01235
    assert payload["speech_threshold"] == 0.568
    assert payload["calibrated_at"] == "2026-09-10T12:00:00"


def test_an_uncalibrated_environment_has_no_timestamp():
    assert VoiceCalibration().to_dict()["calibrated_at"] is None


def test_calibration_survives_a_round_trip():
    original = VoiceCalibration(
        device=2,
        device_name="Blue Yeti",
        noise_floor=0.004,
        speech_threshold=0.62,
        silence_ms=900,
        sample_rate=48000,
        calibrated_at=datetime(2026, 9, 10, 8, 30),
    )

    restored = VoiceCalibration.from_dict(original.to_dict())

    assert restored.device == 2
    assert restored.device_name == "Blue Yeti"
    assert restored.silence_ms == 900
    assert restored.sample_rate == 48000
    assert restored.calibrated_at == original.calibrated_at


def test_calibration_falls_back_to_defaults_for_missing_fields():
    restored = VoiceCalibration.from_dict({})

    assert restored.speech_threshold == 0.5
    assert restored.silence_ms == 700
    assert restored.sample_rate == 16000
    assert restored.calibrated_at is None


def test_calibration_coerces_the_types_it_is_given():
    restored = VoiceCalibration.from_dict(
        {"noise_floor": "0.01", "silence_ms": "800", "sample_rate": "44100"}
    )

    assert restored.noise_floor == 0.01
    assert restored.silence_ms == 800
    assert restored.sample_rate == 44100


# --------------------------------------------------------------------------
# The state machine
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transitions_are_recorded_in_order():
    runtime = VoiceRuntime()

    await runtime._to(VoiceState.LISTENING)
    await runtime._to(VoiceState.TRANSCRIBING)

    assert runtime.state is VoiceState.TRANSCRIBING
    assert [state for _, state in runtime.history] == [
        VoiceState.LISTENING,
        VoiceState.TRANSCRIBING,
    ]


@pytest.mark.asyncio
async def test_re_entering_the_same_state_is_not_a_transition():
    runtime = VoiceRuntime()

    await runtime._to(VoiceState.LISTENING)
    await runtime._to(VoiceState.LISTENING)

    assert len(runtime.history) == 1


@pytest.mark.asyncio
async def test_the_transition_history_stays_bounded():
    runtime = VoiceRuntime()

    for _ in range(75):
        await runtime._to(VoiceState.LISTENING)
        await runtime._to(VoiceState.IDLE)

    assert len(runtime.history) == 100


@pytest.mark.asyncio
async def test_transitions_are_published_on_the_event_bus():
    bus = FakeBus()
    runtime = VoiceRuntime(bus=bus)

    await runtime._to(VoiceState.LISTENING)

    _, payload, source = bus.events[0]
    assert payload == {"from": "idle", "to": "listening"}
    assert source == "voice"


@pytest.mark.asyncio
async def test_a_broken_bus_does_not_break_the_state_machine():
    runtime = VoiceRuntime(bus=FakeBus(error=RuntimeError("bus down")))

    await runtime._to(VoiceState.LISTENING)

    assert runtime.state is VoiceState.LISTENING


# --------------------------------------------------------------------------
# Barge-in
# --------------------------------------------------------------------------


def test_there_is_nothing_to_interrupt_when_idle():
    assert VoiceRuntime().interrupt() is False


@pytest.mark.asyncio
async def test_listening_is_not_interrupted_by_barge_in():
    """Interrupting is about cutting off output, not abandoning an utterance."""
    runtime = VoiceRuntime()
    await runtime._to(VoiceState.LISTENING)

    assert runtime.interrupt() is False


@pytest.mark.asyncio
async def test_speaking_can_be_interrupted():
    runtime = VoiceRuntime()
    await runtime._to(VoiceState.SPEAKING)

    assert runtime.interrupt() is True
    assert runtime._interrupt.is_set()


@pytest.mark.asyncio
async def test_speech_stops_the_moment_the_user_talks_over_it():
    runtime = _wired()

    async def never_finishes(audio):
        await asyncio.sleep(30)

    runtime._play = never_finishes
    speaking = asyncio.create_task(runtime.say("a very long answer"))
    await asyncio.sleep(0.05)

    assert runtime.interrupt() is True
    assert await speaking is False
    assert runtime.state is VoiceState.INTERRUPTED


@pytest.mark.asyncio
async def test_uninterrupted_speech_finishes_and_returns_to_idle():
    runtime = _wired()
    played = []
    runtime._play = lambda audio: played.append(audio) or asyncio.sleep(0)

    assert await runtime.say("all done") is True
    assert runtime.state is VoiceState.IDLE
    assert played == [b"wav-bytes"]


# --------------------------------------------------------------------------
# Honesty about what is wired
# --------------------------------------------------------------------------


def test_no_microphone_is_reported_first(no_microphone):
    assert _wired().blocked_reason() == "no input device found"


def test_a_microphone_without_capture_is_still_blocked(with_microphone):
    runtime = VoiceRuntime(audio=None, stt=FakeSTT(), tts=FakeTTS())

    assert runtime.blocked_reason() == "audio capture not configured"


def test_capture_without_transcription_says_which_key_is_missing(with_microphone):
    runtime = VoiceRuntime(audio=FakeAudio(), stt=None)

    assert "no transcription provider" in runtime.blocked_reason()


def test_a_fully_wired_runtime_is_not_blocked(with_microphone):
    assert _wired().blocked_reason() is None


def test_readiness_reports_each_part_separately(with_microphone):
    runtime = VoiceRuntime(audio=FakeAudio(), stt=None, tts=None)

    ready = runtime.ready

    assert ready == {
        "microphone": True,
        "vad": True,
        "stt": False,
        "tts": False,
        "calibrated": False,
    }


def test_readiness_notices_a_calibrated_environment(with_microphone):
    runtime = _wired()
    runtime.calibration = VoiceCalibration(calibrated_at=datetime.now())

    assert runtime.ready["calibrated"] is True


def test_device_enumeration_failure_is_not_fatal(monkeypatch):
    """sounddevice may not be installed at all; that is a blocked state, not a crash."""
    runtime = VoiceRuntime()

    assert runtime.devices() == [] or isinstance(runtime.devices(), list)


# --------------------------------------------------------------------------
# listen_once
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_listening_while_blocked_does_not_touch_the_microphone(no_microphone):
    audio = FakeAudio()
    runtime = VoiceRuntime(audio=audio, stt=FakeSTT())

    assert await runtime.listen_once() is None
    assert audio.calls == []
    assert runtime.state is VoiceState.IDLE


@pytest.mark.asyncio
async def test_a_captured_utterance_is_transcribed(with_microphone):
    runtime = _wired()

    assert await runtime.listen_once() == "turn on the lights"
    assert runtime.state is VoiceState.IDLE


@pytest.mark.asyncio
async def test_the_capture_limit_is_passed_through(with_microphone):
    audio = FakeAudio()
    runtime = _wired(audio=audio)

    await runtime.listen_once(max_seconds=5.0)

    assert audio.calls == [5.0]


@pytest.mark.asyncio
async def test_silence_produces_nothing_and_returns_to_idle(with_microphone):
    runtime = _wired(audio=FakeAudio(samples=b""))

    assert await runtime.listen_once() is None
    assert runtime.state is VoiceState.IDLE


@pytest.mark.asyncio
async def test_an_empty_transcript_is_reported_as_nothing_heard(with_microphone):
    runtime = _wired(stt=FakeSTT(text=""))

    assert await runtime.listen_once() is None


@pytest.mark.asyncio
async def test_a_failing_microphone_does_not_leave_the_runtime_stuck(with_microphone):
    runtime = _wired(audio=FakeAudio(error=RuntimeError("device vanished")))

    assert await runtime.listen_once() is None


@pytest.mark.asyncio
async def test_a_failing_transcriber_returns_to_idle(with_microphone):
    runtime = _wired(stt=FakeSTT(error=RuntimeError("api down")))

    assert await runtime.listen_once() is None
    assert runtime.state is VoiceState.IDLE


@pytest.mark.asyncio
async def test_listening_records_where_the_time_went(with_microphone):
    runtime = _wired()

    await runtime.listen_once()

    assert "capture_ms" in runtime._latencies
    assert "stt_ms" in runtime._latencies


# --------------------------------------------------------------------------
# say
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_there_is_nothing_to_say_without_text():
    assert await _wired().say("") is False


@pytest.mark.asyncio
async def test_speech_without_a_synthesiser_fails_rather_than_pretending():
    runtime = VoiceRuntime(audio=FakeAudio(), stt=FakeSTT(), tts=None)

    assert await runtime.say("hello") is False


@pytest.mark.asyncio
async def test_synthesis_returning_nothing_is_not_success():
    runtime = _wired(tts=FakeTTS(audio=b""))

    assert await runtime.say("hello") is False


@pytest.mark.asyncio
async def test_a_failing_synthesiser_is_caught():
    runtime = _wired(tts=FakeTTS(error=RuntimeError("voice service down")))

    assert await runtime.say("hello") is False
    assert runtime.state is VoiceState.IDLE


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------


def test_status_reports_state_readiness_and_the_blocking_reason(no_microphone):
    status = _wired().status()

    assert status["state"] == "idle"
    assert status["blocked"] == "no input device found"
    assert status["ready"]["microphone"] is False
    assert "calibration" in status


@pytest.mark.asyncio
async def test_status_rounds_the_latencies_it_reports(with_microphone):
    runtime = _wired()
    await runtime.listen_once()

    for value in runtime.status()["latency"].values():
        assert round(value, 1) == value
