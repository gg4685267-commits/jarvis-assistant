"""Speech playback that can actually be stopped mid-sentence.

Two problems with the playback this replaces, both found by running it:

1. It imported `soundfile`, which is listed in `requirements.txt` but is not
   installed here - so every attempt to speak raised `ModuleNotFoundError`
   and JARVIS was mute. Decoding WAV needs nothing outside the standard
   library, so that is what this does; `soundfile` is used only if it happens
   to be present, for formats `wave` cannot read.

2. Playback ran as `sd.play(); sd.wait()` inside an executor thread, and the
   caller "interrupted" it by cancelling the *asyncio* wrapper. Cancelling a
   coroutine does not reach into a thread that is blocked in `sd.wait()`, so
   the audio kept playing to the end. Real barge-in needs `sd.stop()`, which
   aborts the output stream itself - that is the whole difference between an
   assistant that stops when you talk over it and one that talks through you.

The player therefore owns the stopping, and `stop()` is safe to call from any
thread, including the VAD monitor that detects the user speaking.
"""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
import wave
from dataclasses import dataclass
from typing import Any, Optional, Tuple

logger = logging.getLogger("jarvis.voice.player")

#: Leading bytes that identify a container. OpenAI TTS returns MP3 unless a
#: format is requested, and `wave` cannot read MP3 - hence `PlaybackResult.
#: reason` telling the caller to pin `response_format="wav"` rather than
#: failing silently.
_WAV_MAGIC = b"RIFF"
_MP3_MAGIC = (b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")


@dataclass
class PlaybackResult:
    """What happened to one utterance of speech."""

    played: bool
    stopped: bool = False
    duration_ms: float = 0.0
    reason: str = ""

    @property
    def completed(self) -> bool:
        return self.played and not self.stopped


def _sounddevice() -> Any:
    import sounddevice as sd

    return sd


def decode_wav(data: bytes) -> Tuple[Any, int]:
    """Decode PCM WAV to float32 samples in [-1, 1] using only the stdlib."""
    import numpy as np

    with wave.open(io.BytesIO(data), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())

    if width == 1:  # 8-bit WAV is unsigned, centred on 128
        samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        samples = (samples - 128.0) / 128.0
    else:
        dtype = {2: np.int16, 4: np.int32}.get(width)
        if dtype is None:
            raise ValueError(f"unsupported WAV sample width: {width} bytes")
        samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        samples /= float(np.iinfo(dtype).max)

    if channels > 1:
        samples = samples.reshape(-1, channels)
    return samples, rate


def decode(data: bytes) -> Tuple[Any, int]:
    """Decode any audio the player can handle, preferring the stdlib path."""
    if data.startswith(_WAV_MAGIC):
        return decode_wav(data)

    try:  # pragma: no cover - only taken when the optional dep is installed
        import soundfile as sf

        return sf.read(io.BytesIO(data), dtype="float32")
    except ImportError:
        pass

    if any(data.startswith(magic) for magic in _MP3_MAGIC):
        raise ValueError(
            "audio is MP3 and soundfile is not installed; request WAV from the "
            "TTS provider (response_format='wav') or install soundfile"
        )
    raise ValueError("unrecognised audio format")


class AudioPlayer:
    """Plays synthesized speech, and stops the moment it is told to.

    `stop()` is deliberately synchronous and lock-free enough to be called
    from a VAD callback on another thread: barge-in latency is measured from
    the instant speech is detected, so anything that queues the stop onto the
    event loop would show up as lag the user can hear.
    """

    def __init__(self) -> None:
        self.logger = logger
        self._playing = threading.Event()
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self.plays = 0
        self.stops = 0

    @staticmethod
    def available() -> bool:
        """Whether audio output is usable at all, checked rather than assumed."""
        try:
            sd = _sounddevice()
            return any(d["max_output_channels"] > 0 for d in sd.query_devices())
        except Exception as e:
            logger.debug(f"no audio output: {e}")
            return False

    @property
    def is_playing(self) -> bool:
        return self._playing.is_set()

    def stop(self) -> None:
        """Abort playback now. Safe to call when nothing is playing."""
        if not self._playing.is_set():
            return
        self._stopped.set()
        try:
            _sounddevice().stop()
        except Exception as e:  # pragma: no cover - device-level failure
            self.logger.debug(f"stop failed: {e}")
        with self._lock:
            self.stops += 1
        self.logger.info("playback stopped (barge-in)")

    async def play(self, audio: bytes) -> PlaybackResult:
        """Play audio to completion, unless `stop()` interrupts it."""
        if not audio:
            return PlaybackResult(played=False, reason="no audio")

        try:
            samples, rate = decode(audio)
        except Exception as e:
            self.logger.error(f"cannot decode speech audio: {e}")
            return PlaybackResult(played=False, reason=str(e))

        self._stopped.clear()
        self._playing.set()
        started = time.perf_counter()
        try:
            await asyncio.get_running_loop().run_in_executor(
                None, self._blocking_play, samples, rate
            )
        except Exception as e:
            self.logger.error(f"playback failed: {e}")
            return PlaybackResult(played=False, reason=str(e))
        finally:
            self._playing.clear()

        elapsed = (time.perf_counter() - started) * 1000
        with self._lock:
            self.plays += 1
        return PlaybackResult(
            played=True,
            stopped=self._stopped.is_set(),
            duration_ms=elapsed,
            reason="interrupted" if self._stopped.is_set() else "completed",
        )

    def _blocking_play(self, samples: Any, rate: int) -> None:
        sd = _sounddevice()
        # `stop()` can land in the window between `play()` marking itself busy
        # and this thread actually starting the stream - dispatching to a pool
        # thread is not instant. Without this check the stop is swallowed and
        # the user talks over a reply that keeps going, which is the exact
        # failure barge-in exists to prevent.
        if self._stopped.is_set():
            return
        sd.play(samples, rate)
        if self._stopped.is_set():
            sd.stop()
            return
        sd.wait()  # returns early when sd.stop() aborts the stream

    def stats(self) -> dict:
        return {"plays": self.plays, "stops": self.stops, "playing": self.is_playing}
