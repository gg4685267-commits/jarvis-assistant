"""Playback: decodes without soundfile, and can actually be stopped.

Both properties are regressions guarded on purpose. The old path imported
`soundfile` (declared in requirements.txt, not installed on this machine) so
speaking raised ModuleNotFoundError, and it "interrupted" by cancelling an
asyncio task while the audio kept playing in its thread.
"""

from __future__ import annotations

import asyncio
import io
import math
import threading
import wave

import numpy as np
import pytest

from jarvis.voice import player as player_module
from jarvis.voice.player import AudioPlayer, PlaybackResult, decode, decode_wav


def wav_bytes(seconds=0.1, rate=16000, channels=1, width=2):
    frames = int(seconds * rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        tone = [int(32767 * 0.5 * math.sin(i / 8.0)) for i in range(frames * channels)]
        handle.writeframes(np.array(tone, dtype=np.int16).tobytes())
    return buffer.getvalue()


class FakeSounddevice:
    """Stands in for the real device, including how `stop` unblocks `wait`."""

    def __init__(self, output_channels=2):
        self.played = []
        self.stopped = 0
        self._finish = threading.Event()
        self._output_channels = output_channels

    def play(self, samples, rate):
        self.played.append((len(samples), rate))
        self._finish.clear()

    def wait(self):
        self._finish.wait(timeout=2.0)

    def stop(self):
        self.stopped += 1
        self._finish.set()

    def finish(self):
        self._finish.set()

    def query_devices(self):
        return [{"name": "fake out", "max_output_channels": self._output_channels}]


@pytest.fixture
def fake_sd(monkeypatch):
    device = FakeSounddevice()
    monkeypatch.setattr(player_module, "_sounddevice", lambda: device)
    return device


# ---- decoding ---------------------------------------------------------------


def test_decodes_wav_without_soundfile(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "soundfile", None)
    samples, rate = decode_wav(wav_bytes(seconds=0.05))
    assert rate == 16000
    assert len(samples) == 800
    assert float(np.max(np.abs(samples))) <= 1.0


def test_decodes_stereo_and_8bit():
    stereo, _ = decode_wav(wav_bytes(seconds=0.05, channels=2))
    assert stereo.ndim == 2 and stereo.shape[1] == 2
    eight, _ = decode_wav(wav_bytes(seconds=0.05, width=1))
    assert float(np.max(np.abs(eight))) <= 1.0


def test_mp3_without_soundfile_says_what_to_do(monkeypatch):
    monkeypatch.setattr(
        player_module, "decode_wav", decode_wav
    )  # untouched; only the mp3 branch matters
    import sys

    monkeypatch.setitem(sys.modules, "soundfile", None)
    with pytest.raises(ValueError, match="response_format='wav'"):
        decode(b"ID3\x04\x00\x00\x00")


def test_unknown_format_is_refused(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "soundfile", None)
    with pytest.raises(ValueError, match="unrecognised"):
        decode(b"\x00\x01\x02\x03not audio")


# ---- playing and stopping ---------------------------------------------------


def test_plays_wav_end_to_end(fake_sd):
    player = AudioPlayer()

    async def go():
        task = asyncio.create_task(player.play(wav_bytes()))
        await asyncio.sleep(0.02)
        fake_sd.finish()
        return await task

    result = asyncio.run(go())
    assert result.completed and result.played and not result.stopped
    assert fake_sd.played and player.stats()["plays"] == 1


def test_stop_actually_stops_playback(fake_sd):
    """The regression: stopping must reach the device, not just the coroutine."""
    player = AudioPlayer()

    async def go():
        task = asyncio.create_task(player.play(wav_bytes(seconds=5)))
        await asyncio.sleep(0.02)
        assert player.is_playing
        player.stop()
        return await asyncio.wait_for(task, timeout=2.0)

    result = asyncio.run(go())
    assert result.played and result.stopped
    assert result.reason == "interrupted"
    assert fake_sd.stopped == 1
    assert player.stats()["stops"] == 1


def test_stop_when_idle_is_harmless(fake_sd):
    player = AudioPlayer()
    player.stop()
    assert fake_sd.stopped == 0 and not player.is_playing


def test_empty_audio_reports_rather_than_raising(fake_sd):
    result = asyncio.run(AudioPlayer().play(b""))
    assert isinstance(result, PlaybackResult) and not result.played


def test_undecodable_audio_reports_reason(fake_sd, monkeypatch):
    import sys

    # monkeypatch, not sys.modules.setdefault: the bare version leaked a None
    # "soundfile" into every later test (librosa imports it at import time).
    monkeypatch.setitem(sys.modules, "soundfile", None)
    result = asyncio.run(AudioPlayer().play(b"\x00garbage"))
    assert not result.played and result.reason
    assert fake_sd.played == []


def test_available_checks_the_device(monkeypatch):
    monkeypatch.setattr(player_module, "_sounddevice", lambda: FakeSounddevice(2))
    assert AudioPlayer.available() is True
    monkeypatch.setattr(player_module, "_sounddevice", lambda: FakeSounddevice(0))
    assert AudioPlayer.available() is False


# ---- the stop-lost race, found by measuring barge-in latency ----------------


def test_stop_before_the_thread_starts_is_not_swallowed(fake_sd):
    """Dispatching to a pool thread is not instant; a stop in that window counts.

    Measured barge-in latency was a flat 5 s until this was closed: `stop()`
    landed after `play()` marked itself busy but before the executor thread
    reached `sd.play()`, so the abort was lost and the reply ran to the end.
    """
    player = AudioPlayer()
    player._playing.set()
    player._stopped.set()

    player._blocking_play(np.zeros(16, dtype=np.float32), 16000)

    assert fake_sd.played == [], "playback must not start once stop was requested"


def test_stop_between_play_and_wait_aborts_the_stream(fake_sd):
    """The second window: the stream started, but `wait()` had not been reached."""
    player = AudioPlayer()
    original_play = fake_sd.play

    def racing_play(samples, rate):
        original_play(samples, rate)
        player._stopped.set()  # the user starts talking exactly here

    fake_sd.play = racing_play
    player._playing.set()

    player._blocking_play(np.zeros(16, dtype=np.float32), 16000)

    assert fake_sd.stopped == 1, "the started stream must be aborted, not waited on"
