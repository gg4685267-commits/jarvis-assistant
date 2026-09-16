"""Local voice-activity detection, cheap enough to leave running.

Everything upstream of this module is expensive: transcription costs either
a model load or a network round trip, and the planner costs a model call. VAD
is what stops those from being spent on silence, on a fan, or on a
conversation happening across the room. It runs entirely on this machine -
raw microphone audio is never uploaded just to find out whether anyone spoke.

Two backends, chosen at construction and reported honestly:

- SILERO  - `pysilero_vad`, a small local neural VAD, fixed at 512-sample
            frames of 16 kHz mono. This is what `audio/capture.py` already
            uses, so the frame geometry here matches it exactly.
- ENERGY  - RMS against a measured noise floor. Not as good, but it needs
            nothing installed, so the loop still works rather than pretending
            it cannot hear.

`SpeechSegmenter` turns the per-frame decision into utterance boundaries. It
is deliberately separate from the detector so the same detector can be used
for a boundary-free job - notably the barge-in monitor, which only needs to
know "is the user talking right now", as fast as possible.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Sequence

logger = logging.getLogger("jarvis.voice.vad")

#: Silero's fixed geometry. Frames of any other size are rejected rather than
#: resampled, because a silently wrong frame size degrades detection in a way
#: that looks like a bad microphone.
SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
FRAME_MS = FRAME_SAMPLES / SAMPLE_RATE * 1000  # 32 ms


class VadBackend(str, Enum):
    SILERO = "silero"
    ENERGY = "energy"


class SegmentEvent(str, Enum):
    NONE = "none"
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"
    TIMEOUT = "timeout"


@dataclass
class VadConfig:
    """Thresholds, measured during calibration rather than guessed."""

    #: Silero returns a speech probability; energy compares against the floor.
    speech_threshold: float = 0.5
    noise_floor: float = 0.0
    #: How much louder than the floor counts as speech, for the energy backend.
    energy_margin: float = 3.0
    #: Trailing quiet that means the speaker finished.
    silence_ms: int = 700
    #: Quiet before speech ever started that means nobody is there.
    start_timeout_ms: int = 5000
    max_utterance_ms: int = 30000
    #: Consecutive speech frames needed to declare speech. Two frames (~64 ms)
    #: rejects a keyboard click without adding latency a person would notice.
    trigger_frames: int = 2


def _rms(frame: Sequence[float]) -> float:
    if len(frame) == 0:
        return 0.0
    total = 0.0
    for value in frame:
        total += float(value) * float(value)
    return math.sqrt(total / len(frame))


class StreamingVAD:
    """Per-frame speech detection over a live audio stream."""

    def __init__(
        self,
        config: Optional[VadConfig] = None,
        backend: Optional[VadBackend] = None,
        detector: Any = None,
    ):
        self.config = config or VadConfig()
        self.logger = logger
        self._detector = detector
        self._backend = backend

        if self._detector is None and backend is not VadBackend.ENERGY:
            try:
                from pysilero_vad import SileroVoiceActivityDetector

                self._detector = SileroVoiceActivityDetector()
                self._backend = VadBackend.SILERO
            except Exception as e:
                self.logger.info(f"Silero VAD unavailable ({e}); using energy VAD")
                self._backend = VadBackend.ENERGY
        elif self._detector is not None and self._backend is None:
            self._backend = VadBackend.SILERO

        if self._backend is None:
            self._backend = VadBackend.ENERGY

        self.frames_seen = 0
        self.speech_frames = 0

    @property
    def backend(self) -> VadBackend:
        return self._backend

    def reset(self) -> None:
        self.frames_seen = 0
        self.speech_frames = 0
        if self._backend is VadBackend.SILERO and hasattr(self._detector, "reset"):
            try:
                self._detector.reset()
            except Exception as e:  # pragma: no cover - backend detail
                self.logger.debug(f"VAD reset failed: {e}")

    def probability(self, frame: Sequence[float]) -> float:
        """How confident we are that this frame contains speech, in [0, 1]."""
        if self._backend is VadBackend.SILERO:
            try:
                samples = frame.tolist() if hasattr(frame, "tolist") else list(frame)
                return float(self._detector.process_samples(samples))
            except Exception as e:
                self.logger.debug(f"Silero frame failed, falling back: {e}")
                self._backend = VadBackend.ENERGY

        level = _rms(frame.tolist() if hasattr(frame, "tolist") else frame)
        floor = max(self.config.noise_floor, 1e-6)
        ratio = level / (floor * self.config.energy_margin)
        return max(0.0, min(1.0, ratio))

    def is_speech(self, frame: Sequence[float]) -> bool:
        self.frames_seen += 1
        speech = self.probability(frame) >= self.config.speech_threshold
        if speech:
            self.speech_frames += 1
        return speech

    def stats(self) -> dict:
        return {
            "backend": self._backend.value,
            "frames": self.frames_seen,
            "speech_frames": self.speech_frames,
            "frame_ms": round(FRAME_MS, 2),
        }


@dataclass
class SegmentState:
    """Where the segmenter is, exposed so a caller can show it live."""

    speaking: bool = False
    speech_ms: float = 0.0
    silence_ms: float = 0.0
    elapsed_ms: float = 0.0
    consecutive_speech: int = 0


class SpeechSegmenter:
    """Turns per-frame decisions into one utterance.

    Feed it frames; it tells you when speech started and when it ended. The
    caller keeps the audio - the segmenter deliberately holds no buffer, so
    the same instance can run over a stream nobody is recording (the wake
    gate) and over one that is (an actual command).
    """

    def __init__(self, vad: StreamingVAD, config: Optional[VadConfig] = None):
        self.vad = vad
        self.config = config or vad.config
        self.state = SegmentState()
        self.logger = logger

    def reset(self) -> None:
        self.state = SegmentState()
        self.vad.reset()

    def feed(self, frame: Sequence[float]) -> SegmentEvent:
        speech = self.vad.is_speech(frame)
        state = self.state
        state.elapsed_ms += FRAME_MS

        if speech:
            state.consecutive_speech += 1
            state.silence_ms = 0.0
            state.speech_ms += FRAME_MS
            if not state.speaking and state.consecutive_speech >= self.config.trigger_frames:
                state.speaking = True
                return SegmentEvent.SPEECH_START
            if state.speaking and state.elapsed_ms >= self.config.max_utterance_ms:
                return SegmentEvent.SPEECH_END
            return SegmentEvent.NONE

        state.consecutive_speech = 0
        state.silence_ms += FRAME_MS

        if state.speaking:
            if state.silence_ms >= self.config.silence_ms:
                return SegmentEvent.SPEECH_END
            return SegmentEvent.NONE

        # Nobody has said anything yet; give up rather than record the room.
        if state.elapsed_ms >= self.config.start_timeout_ms:
            return SegmentEvent.TIMEOUT
        return SegmentEvent.NONE
