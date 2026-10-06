"""16-bit mono WAV <-> float32, with the standard library only.

The enrollment recordings (encrypted on D:) and the clips sent to Shazam and
ACRCloud are WAV. `soundfile` would do it too, but it was once missing on
this machine and left JARVIS silently mute (see voice/player.py); `wave`
cannot be missing.
"""

from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np

SAMPLE_RATE = 16000


def encode(audio: Any, sample_rate: int = SAMPLE_RATE) -> bytes:
    samples = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes((samples * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def decode(data: bytes) -> np.ndarray:
    """Mono float32 at the file's own rate (callers here only ever write 16 kHz)."""
    with wave.open(io.BytesIO(data), "rb") as src:
        channels, width = src.getnchannels(), src.getsampwidth()
        raw = src.readframes(src.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit WAV, got {8 * width}-bit")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples
