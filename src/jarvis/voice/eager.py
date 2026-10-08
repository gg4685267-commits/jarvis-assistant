"""Transcribe during the end-of-speech silence, not after it.

A recording ends only after 700 ms of silence, and the transcription used to
start after that, so the user waited for both, one after the other. The
command was already complete when the silence *began*; the 700 ms only
confirms that nothing more is coming.

So the recorder reports the start of a pause (`AudioCapture.on_pause`, 200 ms
in) and this wrapper transcribes the audio so far, on the model that is
already loaded: no second model, no extra memory, and the GPU is otherwise
idle while the user is quiet. When the recording ends, `transcribe()` hands
back that result instead of starting a new pass.

**It never changes what was heard.** The early text is used only when it
covered the whole utterance:

- the user spoke again after the pause -> `cancel()` drops it;
- the final audio is from another recording, or the early text does not
  cover all of it except trailing silence -> a normal pass runs;
- the early pass failed -> a normal pass runs.

A pause that was only a breath between words costs one wasted pass on an
idle GPU; the next pause starts a fresh one.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger("jarvis.voice.eager")

#: Samples compared to recognise "the same recording": the last VAD window of
#: the early audio. Two different recordings agreeing on 512 float samples
#: does not happen.
FINGERPRINT_SAMPLES = 512


@dataclass
class _Early:
    covered: int
    tail: Any
    future: concurrent.futures.Future
    started: float
    finished: float = 0.0


class EagerTranscriber:
    """Wraps a transcriber; same `transcribe(audio)` interface."""

    def __init__(self, inner: Any, max_tail_samples: int) -> None:
        self.inner = inner
        #: Audio allowed after the early cut: the rest of the end-of-speech
        #: silence. More than that means the user said something after it.
        self.max_tail_samples = int(max_tail_samples)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._early: Optional[_Early] = None
        self.started = 0
        self.hits = 0
        self.misses = 0
        self.cancelled = 0
        self.saved_ms = 0.0

    def __getattr__(self, name: str) -> Any:
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)  # model_size, device, warm(), ...

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """The event loop the early pass runs on (the recorder is a thread)."""
        self._loop = loop

    # ---- called from the recording thread ------------------------------------

    def start(self, audio_so_far: Any) -> None:
        if self._loop is None or audio_so_far is None or not len(audio_so_far):
            return
        future = asyncio.run_coroutine_threadsafe(self.inner.transcribe(audio_so_far), self._loop)
        early = _Early(
            covered=len(audio_so_far),
            tail=audio_so_far[-FINGERPRINT_SAMPLES:].copy(),
            future=future,
            started=time.perf_counter(),
        )
        future.add_done_callback(lambda _f: setattr(early, "finished", time.perf_counter()))
        self._early = early
        self.started += 1

    def forget(self) -> None:
        """A new recording starts: anything still held is from an older one."""
        self._early = None

    def cancel(self) -> None:
        if self._early is not None:
            self._early = None  # the GPU pass finishes; its text is not used
            self.cancelled += 1

    # ---- the normal interface --------------------------------------------------

    def _covers(self, early: _Early, audio: Any) -> bool:
        import numpy as np

        n = early.covered
        if len(audio) < n or len(audio) - n > self.max_tail_samples:
            return False
        start = max(0, n - FINGERPRINT_SAMPLES)
        return bool(np.array_equal(np.asarray(audio[start:n]), early.tail))

    async def transcribe(self, audio: Any, language: Optional[str] = None) -> Optional[str]:
        early, self._early = self._early, None
        if early is not None and language is None and audio is not None and self._covers(early, audio):
            ready = early.future.done()
            waited = time.perf_counter()
            try:
                text = await asyncio.wrap_future(early.future)
            except Exception as e:
                logger.debug(f"early transcription failed, transcribing again: {e}")
            else:
                self.hits += 1
                waited_ms = (time.perf_counter() - waited) * 1000
                # The old path would have waited for the whole pass from here.
                pass_ms = ((early.finished or time.perf_counter()) - early.started) * 1000
                self.saved_ms += max(0.0, pass_ms - waited_ms)
                logger.info(
                    "transcript ready at end of speech"
                    if ready
                    else f"transcript ready {waited_ms:.0f} ms after end of speech"
                )
                return text
        self.misses += 1
        if language is None:
            return await self.inner.transcribe(audio)
        return await self.inner.transcribe(audio, language=language)

    def stats(self) -> Dict[str, Any]:
        return {
            "early_passes": self.started,
            "used": self.hits,
            "not_used": self.misses,
            "speech_resumed": self.cancelled,
            "saved_ms_total": round(self.saved_ms, 1),
        }
