"""JARVIS Audio Capture - Microphone input with voice activity detection."""

import asyncio
import logging
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
from pysilero_vad import SileroVoiceActivityDetector

logger = logging.getLogger(__name__)

# Silero VAD is fixed at 512-sample windows of 16kHz mono audio.
VAD_SAMPLE_RATE = 16000
VAD_CHUNK_SAMPLES = 512

#: Silence after speech before `on_pause` fires. Shorter than a pause between
#: words is wasted GPU work; it must stay well under the end-of-speech silence
#: (700 ms) so a transcription started here finishes before the recording does.
PAUSE_HINT_MS = 200


class AudioCapture:
    """Microphone capture that records until the speaker goes quiet."""

    def __init__(
        self,
        vad_enabled: bool = True,
        speech_threshold: float = 0.5,
        silence_duration_ms: int = 700,
        start_timeout_ms: int = 5000,
    ):
        self.sample_rate = VAD_SAMPLE_RATE
        self.chunk_size = VAD_CHUNK_SAMPLES
        self.vad_enabled = vad_enabled
        self.speech_threshold = speech_threshold
        self.silence_duration_ms = silence_duration_ms
        self.start_timeout_ms = start_timeout_ms
        self.logger = logging.getLogger("jarvis.audio.capture")
        self._vad = SileroVoiceActivityDetector() if vad_enabled else None

    @property
    def _chunk_ms(self) -> float:
        return self.chunk_size / self.sample_rate * 1000

    async def record_until_silence(
        self,
        max_duration_seconds: int = 30,
        on_chunk: Optional[Callable[[np.ndarray], None]] = None,
        on_pause: Optional[Callable[[np.ndarray], None]] = None,
        on_resume: Optional[Callable[[], None]] = None,
    ) -> np.ndarray:
        """Record until the speaker stops talking. Runs off the event loop thread.

        `on_pause(audio_so_far)` fires once PAUSE_HINT_MS into a silence that
        may be the end of the utterance; `on_resume()` fires if speech comes
        back after it. Both run on the recording thread and must not block.
        """
        return await asyncio.get_running_loop().run_in_executor(
            None, self._record_blocking, max_duration_seconds, on_chunk, on_pause, on_resume
        )

    def _record_blocking(
        self,
        max_duration_seconds: int,
        on_chunk: Optional[Callable[[np.ndarray], None]],
        on_pause: Optional[Callable[[np.ndarray], None]] = None,
        on_resume: Optional[Callable[[], None]] = None,
    ) -> np.ndarray:
        frames: list[np.ndarray] = []
        silence_chunks = 0
        speech_started = False
        paused = False
        pause_limit = max(1, int(PAUSE_HINT_MS / self._chunk_ms))

        silence_limit = max(1, int(self.silence_duration_ms / self._chunk_ms))
        start_limit = max(1, int(self.start_timeout_ms / self._chunk_ms))
        max_chunks = int(max_duration_seconds * self.sample_rate / self.chunk_size)

        if self._vad:
            self._vad.reset()

        self.logger.info("Recording...")
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                blocksize=self.chunk_size,
                dtype="float32",
            ) as stream:
                for chunk_index in range(max_chunks):
                    chunk, overflowed = stream.read(self.chunk_size)
                    if overflowed:
                        self.logger.debug("Input overflow")

                    samples = chunk.reshape(-1)
                    frames.append(samples.copy())

                    if on_chunk:
                        on_chunk(samples)

                    if not self._vad:
                        continue

                    is_speech = (
                        self._vad.process_samples(samples.tolist())
                        >= self.speech_threshold
                    )

                    if is_speech:
                        speech_started = True
                        silence_chunks = 0
                        if paused:
                            paused = False
                            self._hook(on_resume)
                        continue

                    silence_chunks += 1

                    # Give up if the user never actually said anything.
                    if not speech_started:
                        if chunk_index >= start_limit:
                            self.logger.info("No speech detected")
                            return np.array([], dtype=np.float32)
                        continue

                    if on_pause and not paused and silence_chunks == pause_limit:
                        paused = True
                        self._hook(on_pause, np.concatenate(frames))

                    # Trailing silence after real speech means they're done.
                    if silence_chunks >= silence_limit:
                        self.logger.info("End of speech")
                        break
        except Exception as e:
            self.logger.error(f"Recording error: {e}")
            raise

        if not frames:
            return np.array([], dtype=np.float32)

        audio = np.concatenate(frames)
        self.logger.info(f"Captured {len(audio) / self.sample_rate:.1f}s")
        return audio

    def _hook(self, hook: Optional[Callable], *args) -> None:
        """A failing hook must never cost the recording."""
        if hook is None:
            return
        try:
            hook(*args)
        except Exception as e:
            self.logger.debug(f"capture hook failed: {e}")

    async def test_device(self) -> bool:
        """Verify a usable input device exists."""
        try:
            sd.check_input_settings(
                samplerate=self.sample_rate, channels=1, dtype="float32"
            )
            self.logger.info("Microphone OK")
            return True
        except Exception as e:
            self.logger.error(f"Microphone unavailable: {e}")
            return False

    @staticmethod
    def list_devices() -> object:
        return sd.query_devices()
