"""Natural local speech with Kokoro-82M (neural TTS, Apache-2.0 weights).

The Windows voices (`local_tts.py`) are instant but sound synthetic. Kokoro
is a small neural model whose output is close to a real speaker, and it still
runs entirely on this machine: no key, no network, nothing leaves the laptop.
It runs through ONNX Runtime (`kokoro-onnx`), so it needs no CUDA build of
PyTorch.

Files (downloaded from the kokoro-onnx GitHub release, SHA-256 verified):

    D:\\jarvis-stack\\kokoro\\kokoro-v1.0.onnx   310 MB  the model
    D:\\jarvis-stack\\kokoro\\voices-v1.0.bin     26 MB  the voice styles

Override the folder with JARVIS_KOKORO_DIR.

**One voice.** JARVIS speaks with a single voice - `bm_lewis` (British male)
by default, chosen by the user from played samples. English uses the en-gb
phonemizer. If a reply ever contains Devanagari, the *same* voice speaks it
through the Hindi phonemizer, so the voice never changes mid-conversation;
set `hindi_voice` only to opt into a separate Hindi voice.

**Streaming.** `stream(text)` yields one WAV per sentence, so playback can
start after the first sentence instead of after the whole reply. Measured on
this CPU, Kokoro renders at ~0.3x real time: a one-line first sentence is
ready in well under a second, while a whole 12 s reply took ~3.5 s.

Same interface as the other engines: `await synthesize(text)` -> WAV bytes.
Synthesis is CPU-bound and runs in a worker thread, so it never stalls the
event loop that perception and the HUD share.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import wave
from pathlib import Path
from typing import AsyncIterator, List, Optional

logger = logging.getLogger("jarvis.speech.kokoro")

DEFAULT_DIR = Path(r"D:\jarvis-stack\kokoro")
MODEL_FILE = "kokoro-v1.0.onnx"
VOICES_FILE = "voices-v1.0.bin"

#: The user's pick from the played samples: British male.
DEFAULT_VOICE = "bm_lewis"

MAX_CHARS = 4096
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def model_dir() -> Path:
    return Path(os.environ.get("JARVIS_KOKORO_DIR") or DEFAULT_DIR)


def available() -> bool:
    """Package importable and both model files present."""
    try:
        import kokoro_onnx  # noqa: F401
    except Exception:
        return False
    folder = model_dir()
    return (folder / MODEL_FILE).is_file() and (folder / VOICES_FILE).is_file()


def to_wav(samples, sample_rate: int) -> bytes:
    """float32 [-1, 1] mono -> 16-bit PCM WAV bytes."""
    import numpy as np

    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return out.getvalue()


def is_hindi(text: str) -> bool:
    return bool(_DEVANAGARI.search(text or ""))


class KokoroTextToSpeech:
    """Kokoro through ONNX Runtime. Loaded once, reused for every reply."""

    def __init__(
        self,
        voice: str = "",
        hindi_voice: str = "",
        speed: float = 1.0,
        folder: Optional[Path] = None,
    ) -> None:
        from kokoro_onnx import Kokoro

        folder = Path(folder) if folder else model_dir()
        self._kokoro = Kokoro(str(folder / MODEL_FILE), str(folder / VOICES_FILE))
        known = set(self.voices())
        self.voice = self._choose(voice or DEFAULT_VOICE, known, DEFAULT_VOICE)
        #: Empty means "the same voice" - one voice for everything.
        self.hindi_voice = self._choose(hindi_voice, known, self.voice) if hindi_voice else ""
        self.speed = max(0.5, min(2.0, float(speed)))
        self._lock = asyncio.Lock()  # one synthesis at a time; ONNX sessions are shared

    @staticmethod
    def _choose(wanted: str, known: set, fallback: str) -> str:
        if wanted in known:
            return wanted
        logger.warning(f"Kokoro voice {wanted!r} not found; using {fallback!r}")
        return fallback

    def voices(self) -> List[str]:
        return sorted(self._kokoro.get_voices())

    @property
    def voice_name(self) -> str:
        return f"Kokoro {self.voice}"

    def _render(self, text: str) -> bytes:
        hindi = is_hindi(text)
        samples, rate = self._kokoro.create(
            text,
            voice=(self.hindi_voice or self.voice) if hindi else self.voice,
            speed=self.speed,
            lang="hi" if hindi else ("en-gb" if self.voice.startswith("b") else "en-us"),
        )
        return to_wav(samples, rate)

    async def synthesize(self, text: str) -> Optional[bytes]:
        """WAV bytes for `text`, or None for empty text or a failure."""
        if not text or not text.strip():
            return None
        try:
            async with self._lock:
                return await asyncio.get_running_loop().run_in_executor(
                    None, self._render, text[:MAX_CHARS]
                )
        except Exception as e:
            logger.error(f"Kokoro synthesis failed: {e}")
            return None

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        """One WAV per sentence, in order. Failed sentences are skipped."""
        for sentence in split_sentences((text or "")[:MAX_CHARS]):
            audio = await self.synthesize(sentence)
            if audio:
                yield audio


_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")

#: A fragment shorter than this is joined to the next one: "Done." alone is
#: fine, but "Mr." or "e.g." split off would sound clipped and lose prosody.
MIN_SENTENCE_CHARS = 24


def split_sentences(text: str) -> List[str]:
    """Split on sentence ends (including the Devanagari danda), merging tiny bits."""
    parts = [p.strip() for p in _SENTENCE_END.split(text.strip()) if p.strip()]
    merged: List[str] = []
    for part in parts:
        # The first chunk is what the listener waits for, and synthesis time
        # scales with its length - so a short opener ("Good evening, sir.")
        # stands alone. Later fragments merge, for flow.
        if len(merged) > 1 and len(merged[-1]) < MIN_SENTENCE_CHARS:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged
