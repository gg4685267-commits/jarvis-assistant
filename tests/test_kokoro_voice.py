"""Kokoro voice and sentence-streamed speech.

Live tests use the real model on this machine and skip where it is absent.
The streaming tests use fakes, so they check the pipeline itself: first
sentence plays before the rest is rendered, and barge-in stops the sentences
that have not started yet - not just the one playing.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.speech import kokoro_tts
from jarvis.speech.kokoro_tts import is_hindi, split_sentences, to_wav
from jarvis.voice.player import PlaybackResult
from jarvis.voice.runtime import VoiceLoop, VoiceLoopConfig

live = pytest.mark.skipif(not kokoro_tts.available(), reason="Kokoro model not installed")


# ---- text handling -------------------------------------------------------------


def test_split_sentences_keeps_order_and_merges_fragments():
    text = "Done. I opened YouTube and searched for Aditya Singh. The results are on screen! Anything else?"
    assert split_sentences(text) == [
        "Done.",  # the opener stands alone: it is what the listener waits for
        "I opened YouTube and searched for Aditya Singh.",
        "The results are on screen!",
        "Anything else?",
    ]


def test_later_short_fragments_merge_for_flow():
    assert split_sentences("Okay sir. I have done it. Yes. All set now.") == [
        "Okay sir.",
        "I have done it. Yes. All set now.",
    ]


def test_split_sentences_handles_devanagari_danda():
    text = "सर, आपका काम पूरा हो गया है और सब ठीक है। अब मैं अगला काम शुरू करूँ क्या?"
    assert len(split_sentences(text)) == 2


def test_split_sentences_empty():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_is_hindi():
    assert is_hindi("सर, काम हो गया")
    assert not is_hindi("Sir, kaam ho gaya")


def test_to_wav_is_16_bit_mono_pcm():
    import io
    import wave

    import numpy as np

    data = to_wav(np.array([0.0, 0.5, -0.5, 2.0], dtype=np.float32), 24000)
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 24000, 4)


# ---- the real model ----------------------------------------------------------------


@live
def test_default_voice_is_lewis_and_one_voice_for_everything():
    tts = kokoro_tts.KokoroTextToSpeech()
    assert tts.voice == "bm_lewis"
    assert tts.hindi_voice == ""


@live
def test_live_synthesis_and_stream():
    tts = kokoro_tts.KokoroTextToSpeech()
    one = asyncio.run(tts.synthesize("Opening YouTube."))
    assert one[:4] == b"RIFF"

    async def collect():
        return [a async for a in tts.stream("Done. The results are on your screen. Anything else, sir?")]

    chunks = asyncio.run(collect())
    assert len(chunks) == 3 and all(c[:4] == b"RIFF" for c in chunks)


@live
def test_unknown_voice_falls_back_to_lewis():
    assert kokoro_tts.KokoroTextToSpeech(voice="nope_nope").voice == "bm_lewis"


# ---- streamed playback in VoiceLoop.say ------------------------------------------------


class StreamingTTS:
    def __init__(self, chunks, delay=0.0):
        self.chunks, self.delay, self.rendered = chunks, delay, []

    async def stream(self, text):
        for chunk in self.chunks:
            await asyncio.sleep(self.delay)
            self.rendered.append(chunk)
            yield chunk


class RecordingPlayer:
    def __init__(self, seconds=0.0):
        self.played, self.seconds, self._stop = [], seconds, False

    async def play(self, audio):
        self.played.append(audio)
        await asyncio.sleep(self.seconds)
        return PlaybackResult(played=True, stopped=self._stop, duration_ms=1.0, reason="completed")

    def stop(self):
        self._stop = True


def make_loop(tts, player, mic=None, barge_in=False):
    return VoiceLoop(tts=tts, player=player, mic=mic, config=VoiceLoopConfig(barge_in=barge_in))


def test_all_sentences_play_in_order():
    player = RecordingPlayer()
    loop = make_loop(StreamingTTS([b"s1", b"s2", b"s3"]), player)
    result = asyncio.run(loop.say("anything"))
    assert player.played == [b"s1", b"s2", b"s3"]
    assert result.played and result.duration_ms == 3.0


def test_first_sentence_plays_before_the_rest_is_rendered():
    tts = StreamingTTS([b"s1", b"s2", b"s3"], delay=0.05)
    seen_at_first_play = []

    class Player(RecordingPlayer):
        async def play(self, audio):
            if not self.played:
                seen_at_first_play.extend(tts.rendered)
            return await super().play(audio)

    asyncio.run(make_loop(tts, Player()).say("anything"))
    assert seen_at_first_play == [b"s1"]


def test_time_to_first_audio_is_recorded_as_tts():
    loop = make_loop(StreamingTTS([b"s1", b"s2"], delay=0.02), RecordingPlayer())
    asyncio.run(loop.say("anything"))
    assert loop.latency.summary()["tts"]["count"] == 1


def test_barge_in_stops_sentences_not_yet_started():
    class Mic:
        async def wait_for_speech(self, timeout):
            await asyncio.sleep(0.02)  # user starts talking during sentence one
            return True

        def stop_monitor(self):
            pass

    player = RecordingPlayer(seconds=0.05)
    loop = make_loop(StreamingTTS([b"s1", b"s2", b"s3"]), player, mic=Mic(), barge_in=True)
    result = asyncio.run(loop.say("anything"))
    assert player.played == [b"s1"]
    assert result.stopped is True


def test_empty_stream_says_nothing():
    result = asyncio.run(make_loop(StreamingTTS([]), RecordingPlayer()).say("anything"))
    assert result.played is False
