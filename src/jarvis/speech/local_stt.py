"""Local speech-to-text with faster-whisper.

The cloud transcriber works but costs a key, a network round trip, and sends the
user's voice off the machine. For an assistant meant to be always available,
local is the better default: no credential to configure, no per-minute cost, and
audio that never leaves the laptop.

The model is loaded lazily and once. First use pays a download (~75MB for
`base`); after that it is cached by faster-whisper itself. Transcription runs in
a worker thread because it is CPU-bound and must not stall the event loop that
perception and automation share.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

logger = logging.getLogger("jarvis.speech.local")

#: Size/accuracy trade-offs. `base` transcribes a short command in well under a
#: second on CPU and is accurate enough for commands; `small` is noticeably
#: better on accented speech at roughly triple the time.
MODEL_SIZES = ("tiny", "base", "small", "medium", "large-v3")


class LocalSpeechToText:
    """Transcribes locally, with the same interface as the cloud client."""

    def __init__(
        self,
        model_size: str = "base",
        language: str = "en",
        compute_type: str = "int8",
    ):
        self.model_size = model_size if model_size in MODEL_SIZES else "base"
        self.language = language
        self.compute_type = compute_type
        self._model = None
        self._lock = asyncio.Lock()
        self.logger = logger

    @staticmethod
    def available() -> bool:
        import importlib.util

        return importlib.util.find_spec("faster_whisper") is not None

    async def _load(self):
        """Load once, under a lock so concurrent utterances share one model."""
        if self._model is not None:
            return self._model

        async with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self.logger.info(
                    f"Loading local speech model {self.model_size!r} "
                    "(first run downloads it)"
                )
                self._model = await asyncio.get_running_loop().run_in_executor(
                    None,
                    lambda: WhisperModel(
                        self.model_size, device="cpu", compute_type=self.compute_type
                    ),
                )
        return self._model

    async def transcribe(self, audio: Any) -> Optional[str]:
        """Transcribe a numpy float32 mono buffer, or a path to an audio file.

        Returns None rather than an empty string when nothing was said, so the
        caller can distinguish silence from a failed transcription.
        """
        if audio is None or (hasattr(audio, "__len__") and len(audio) == 0):
            return None

        model = await self._load()

        def _run() -> str:
            import numpy as np

            samples = audio
            if hasattr(samples, "dtype") and samples.dtype != np.float32:
                # Silero hands over int16; whisper expects float32 in [-1, 1].
                samples = samples.astype(np.float32) / 32768.0
            if hasattr(samples, "ndim") and samples.ndim > 1:
                samples = samples.flatten()

            segments, _ = model.transcribe(
                samples,
                language=None if self.language in ("", "auto") else self.language,
                beam_size=1,          # a spoken command does not need a search
                vad_filter=True,      # drop the silence the capture left in
                condition_on_previous_text=False,
            )
            return " ".join(segment.text.strip() for segment in segments).strip()

        try:
            text = await asyncio.get_running_loop().run_in_executor(None, _run)
        except Exception as e:
            self.logger.error(f"local transcription failed: {e}")
            return None

        return text or None

    def describe(self) -> dict:
        return {
            "provider": "faster-whisper",
            "model": self.model_size,
            "language": self.language,
            "local": True,
            "loaded": self._model is not None,
        }
