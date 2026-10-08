"""Transcribing during the end-of-speech silence.

The recorder runs against a fake microphone and a fake VAD; the transcriber
is a counter. What is checked: the early text is used only when it covered
the whole utterance, and a resumed sentence is never cut short.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from jarvis.audio import capture as capture_mod
from jarvis.audio.capture import AudioCapture
from jarvis.voice.eager import EagerTranscriber
from jarvis.voice.runtime import SoundDeviceMicrophone

CHUNK = 512


# ---- the recorder's pause / resume hooks ---------------------------------------


class FakeStream:
    def __init__(self, pattern):
        self.chunks = [np.full((CHUNK, 1), (i + 1) / 1000, dtype=np.float32) for i in range(len(pattern))]
        self.i = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n):
        chunk = self.chunks[self.i]
        self.i += 1
        return chunk, False


class FakeVad:
    def __init__(self, pattern):
        self.pattern = list(pattern)

    def reset(self):
        pass

    def process_samples(self, samples):
        return 0.9 if self.pattern.pop(0) == "S" else 0.0


def fake_capture(monkeypatch, pattern):
    """An AudioCapture on a fake stream and VAD (the real constructor loads Silero)."""
    monkeypatch.setattr(capture_mod.sd, "InputStream", lambda **kw: FakeStream(pattern))
    cap = AudioCapture.__new__(AudioCapture)
    cap.sample_rate, cap.chunk_size = 16000, CHUNK
    cap.speech_threshold, cap.silence_duration_ms, cap.start_timeout_ms = 0.5, 700, 5000
    cap.vad_enabled, cap.logger, cap._vad = True, capture_mod.logger, FakeVad(pattern)
    return cap


def record(monkeypatch, pattern):
    events = []
    audio = fake_capture(monkeypatch, pattern)._record_blocking(
        30, None, lambda a: events.append(("pause", len(a))), lambda: events.append(("resume",))
    )
    return audio, events


def test_pause_fires_once_200ms_into_the_closing_silence(monkeypatch):
    audio, events = record(monkeypatch, "S" * 5 + "." * 30)
    pause_chunks = int(capture_mod.PAUSE_HINT_MS / 32)  # 32 ms per chunk
    assert events == [("pause", (5 + pause_chunks) * CHUNK)]
    assert len(audio) == (5 + 21) * CHUNK  # recording still ends at 700 ms of silence


def test_speech_after_a_pause_reports_resume_then_pauses_again(monkeypatch):
    _, events = record(monkeypatch, "S" * 4 + "." * 8 + "S" * 3 + "." * 30)
    assert [e[0] for e in events] == ["pause", "resume", "pause"]


def test_short_gap_between_words_fires_nothing(monkeypatch):
    _, events = record(monkeypatch, "S" * 4 + "..." + "S" * 4 + "." * 30)
    assert [e[0] for e in events] == ["pause"]  # only the real end


def test_a_failing_hook_never_costs_the_recording(monkeypatch):
    def boom(_):
        raise RuntimeError("hook broke")

    cap = fake_capture(monkeypatch, "S" * 3 + "." * 30)
    assert len(cap._record_blocking(30, None, boom, None)) > 0


# ---- the eager transcriber -------------------------------------------------------


class CountingSTT:
    model_size = "large-v3-turbo"

    def __init__(self, fail=False, delay=0.0):
        self.calls = []
        self.fail, self.delay = fail, delay

    async def transcribe(self, audio, language=None):
        self.calls.append(len(audio))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("gpu error")
        return f"text of {len(audio)}"


def speech(n_chunks, seed=1):
    return np.random.default_rng(seed).uniform(-0.5, 0.5, n_chunks * CHUNK).astype(np.float32)


def with_tail(prefix, tail_chunks):
    return np.concatenate([prefix, np.zeros(tail_chunks * CHUNK, dtype=np.float32)])


def eager_for(stt):
    return EagerTranscriber(stt, max_tail_samples=16 * 800)


def test_early_text_is_used_when_it_covered_the_utterance():
    async def go():
        stt = CountingSTT()
        eager = eager_for(stt)
        eager.bind(asyncio.get_running_loop())
        prefix = speech(40)
        eager.start(prefix)
        text = await eager.transcribe(with_tail(prefix, 15))
        return stt, eager, text, len(prefix)

    stt, eager, text, n = asyncio.run(go())
    assert stt.calls == [n]  # one pass, over the audio up to the pause
    assert text == f"text of {n}"
    assert eager.stats()["used"] == 1


def test_resumed_speech_is_transcribed_in_full():
    async def go():
        stt = CountingSTT()
        eager = eager_for(stt)
        eager.bind(asyncio.get_running_loop())
        prefix = speech(20)
        eager.start(prefix)
        eager.cancel()  # the user carried on talking
        full = with_tail(np.concatenate([prefix, speech(20, seed=2)]), 15)
        return stt, await eager.transcribe(full), len(full)

    stt, text, n = asyncio.run(go())
    assert text == f"text of {n}"
    assert stt.calls[-1] == n


def test_more_audio_than_the_closing_silence_is_not_trusted():
    async def go():
        stt = CountingSTT()
        eager = eager_for(stt)
        eager.bind(asyncio.get_running_loop())
        prefix = speech(20)
        eager.start(prefix)
        too_long = with_tail(prefix, 40)  # 1.3 s after the cut: something was said
        return stt, await eager.transcribe(too_long), len(too_long)

    stt, text, n = asyncio.run(go())
    assert text == f"text of {n}"


def test_a_different_recording_is_not_mistaken_for_this_one():
    async def go():
        stt = CountingSTT()
        eager = eager_for(stt)
        eager.bind(asyncio.get_running_loop())
        eager.start(speech(20, seed=1))
        other = with_tail(speech(20, seed=9), 10)
        return await eager.transcribe(other), eager.stats()

    text, stats = asyncio.run(go())
    assert stats["used"] == 0 and stats["not_used"] == 1


def test_failed_early_pass_falls_back_to_a_fresh_one():
    async def go():
        stt = CountingSTT(fail=True)
        eager = eager_for(stt)
        eager.bind(asyncio.get_running_loop())
        prefix = speech(20)
        eager.start(prefix)
        await asyncio.sleep(0.01)  # let the early pass run (and fail)
        stt.fail = False
        return stt, await eager.transcribe(with_tail(prefix, 5))

    stt, text = asyncio.run(go())
    assert len(stt.calls) == 2 and text.startswith("text of")


def test_an_explicit_language_bypasses_the_early_text():
    async def go():
        stt = CountingSTT()
        eager = eager_for(stt)
        eager.bind(asyncio.get_running_loop())
        prefix = speech(20)
        eager.start(prefix)
        await asyncio.sleep(0.01)
        await eager.transcribe(with_tail(prefix, 5), language="auto")
        return stt

    assert len(asyncio.run(go()).calls) == 2


def test_wraps_the_model_transparently():
    assert eager_for(CountingSTT()).model_size == "large-v3-turbo"


def test_unbound_start_does_nothing():
    eager = eager_for(CountingSTT())
    eager.start(speech(5))
    assert eager.stats()["early_passes"] == 0


# ---- the microphone hands its pauses to the transcriber --------------------------


def test_microphone_passes_pause_and_resume_hooks():
    seen = {}

    class Capture:
        async def record_until_silence(self, **kw):
            seen.update(kw)
            return np.ones(CHUNK, dtype=np.float32)

    mic = SoundDeviceMicrophone(Capture())
    eager = eager_for(CountingSTT())
    mic.eager = eager
    asyncio.run(mic.record_utterance(5))
    assert seen["on_pause"] == eager.start and seen["on_resume"] == eager.cancel


def test_microphone_without_eager_records_as_before():
    seen = {}

    class Capture:
        async def record_until_silence(self, **kw):
            seen.update(kw)
            return np.ones(CHUNK, dtype=np.float32)

    asyncio.run(SoundDeviceMicrophone(Capture()).record_utterance(5))
    assert "on_pause" not in seen
