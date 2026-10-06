"""Owner focus: other voices muted, his kept, and the voice loop re-reading only his words."""

import numpy as np
import pytest

from jarvis.voice.focus import FOCUS_MIN_KEPT, OwnerFocus
from test_voice_loop import build

SR = 16000
HIM, OTHER = 0.5, -0.5


def fake_batch(clips):
    """Owner audio is +0.5, anyone else -0.5: the vector is the share of each."""
    return np.array([[np.mean(c > 0), np.mean(c < 0)] for c in clips], np.float32)


def focus():
    return OwnerFocus(fake_batch, [[1.0, 0.0]], threshold=0.8)


def speech(*parts):
    """parts: (who, seconds) pairs."""
    return np.concatenate([np.full(int(s * SR), who, np.float32) for who, s in parts])


def test_only_him_is_left_alone():
    result = focus().isolate(speech((HIM, 4.0)))
    assert not result.changed and result.kept_fraction == 1.0


def test_someone_talking_after_him_is_muted():
    x = speech((HIM, 3.0), (OTHER, 3.0))
    result = focus().isolate(x)
    assert result.changed
    assert 0.4 < result.kept_fraction < 0.7
    assert np.abs(result.audio[: 2 * SR]).min() > 0.49   # his words untouched
    assert np.abs(result.audio[-2 * SR:]).max() < 1e-6    # theirs silenced


def test_all_someone_else_keeps_nothing():
    result = focus().isolate(speech((OTHER, 4.0)))
    assert result.kept_fraction <= FOCUS_MIN_KEPT


def test_short_clip_is_not_split():
    f = focus()
    result = f.isolate(speech((OTHER, 1.0)))
    assert not result.changed and result.windows == 1 and f.runs == 0


class FakeFocus:
    def __init__(self, result):
        self.result = result

    def isolate(self, audio):
        return self.result


@pytest.mark.asyncio
async def test_loop_rereads_only_his_words_when_someone_talked_over_him():
    loop = build(on_command=lambda r: f"ran {r.text}")
    loop.transcriber.texts = ["open chrome and also the cricket score", "jarvis open chrome"]
    gated = speech((HIM, 2.0), (0.0, 2.0))
    loop.focus = FakeFocus(type("R", (), {"audio": gated, "kept_fraction": 0.5, "changed": True})())

    turn = await loop.handle_utterance(speech((HIM, 2.0), (OTHER, 2.0)), require_wake=False)

    assert turn.transcript == "open chrome"
    assert loop.focus_rewrites == 1


@pytest.mark.asyncio
async def test_focus_failure_falls_back_to_the_whole_utterance():
    class Broken:
        def isolate(self, audio):
            raise RuntimeError("embedder gone")

    loop = build(on_command=lambda r: "done")
    loop.transcriber.texts = ["open chrome"]
    loop.focus = Broken()
    turn = await loop.handle_utterance(speech((HIM, 2.0)), require_wake=False)
    assert turn.ok and turn.transcript == "open chrome"


@pytest.mark.asyncio
async def test_unaddressed_audio_goes_to_the_ambient_listener():
    heard = []

    async def ambient(audio, transcript):
        heard.append(transcript)

    loop = build(wake_text="tum hi ho, ab tum hi ho")
    loop.on_ambient = ambient
    turn = await loop.handle_utterance(speech((HIM, 2.0)))
    for _ in range(3):
        await __import__("asyncio").sleep(0)
    assert not turn.woke
    assert heard == ["tum hi ho ab tum hi ho"]


@pytest.mark.asyncio
async def test_addressed_audio_never_reaches_the_ambient_listener():
    heard = []
    loop = build(wake_text="jarvis open chrome", on_command=lambda r: "ok")
    loop.on_ambient = lambda audio, transcript: heard.append(transcript)
    await loop.handle_utterance(speech((HIM, 2.0)))
    assert heard == []


@pytest.mark.asyncio
async def test_a_broken_ambient_listener_does_not_break_the_loop():
    def boom(audio, transcript):
        raise RuntimeError("song listener fell over")

    loop = build(wake_text="la la la")
    loop.on_ambient = boom
    turn = await loop.handle_utterance(speech((HIM, 2.0)))
    assert turn.error is None


def test_words_sync_reads_word_timestamps_without_loading():
    from types import SimpleNamespace

    from jarvis.speech.local_stt import LocalSpeechToText

    stt = LocalSpeechToText.__new__(LocalSpeechToText)
    stt.language, stt.initial_prompt, stt.hotwords = "en", None, None
    stt._model = None
    assert stt.words_sync(np.zeros(SR, np.float32)) == []  # never loads a model mid-check

    word = SimpleNamespace(word=" Jarvis,", start=0.1, end=0.6)

    class Model:
        def transcribe(self, samples, **kw):
            assert kw["word_timestamps"] is True
            return [SimpleNamespace(words=[word])], None

    stt._model = Model()
    assert stt.words_sync(np.zeros(SR, np.float32)) == [("Jarvis,", 0.1, 0.6)]


def test_verified_detail_shows_v2_confidence_and_condition():
    from types import SimpleNamespace

    from jarvis.voice.runtime import VoiceLoop

    assert VoiceLoop._verified_detail(SimpleNamespace(accepted=True)) == "Voice verified"
    v2 = SimpleNamespace(confidence=0.973, condition="cold")
    assert VoiceLoop._verified_detail(v2) == "Voice verified · 97% · cold"


def test_focus_can_be_warmed_ahead_of_the_first_command():
    warmed = []
    f = OwnerFocus(fake_batch, [[1.0, 0.0]], threshold=0.8, warm=lambda: warmed.append(True))
    f.warm()
    assert warmed == [True]
    assert OwnerFocus(fake_batch, [[1.0, 0.0]], threshold=0.8).warm() is None  # default: no-op


def test_silence_around_his_command_is_not_someone_else():
    """Seen live: the pauses before/after every command were muted as 'other voices'."""
    calls = []

    def counting(clips):
        calls.append(len(clips))
        return fake_batch(clips)

    f = OwnerFocus(counting, [[1.0, 0.0]], threshold=0.8)
    x = speech((0.0, 1.5), (HIM, 2.0), (0.0, 2.0))
    result = f.isolate(x)
    assert not result.changed and result.kept_fraction == 1.0
    assert calls and calls[0] < result.windows  # silent windows were never embedded


def test_kept_share_counts_speech_only():
    x = speech((0.0, 2.0), (HIM, 2.0), (OTHER, 2.0))
    result = focus().isolate(x)
    assert result.changed
    assert 0.3 < result.kept_fraction < 0.8
