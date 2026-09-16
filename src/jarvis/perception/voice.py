"""Persistent voice runtime: a state machine, not a record-then-block call.

The existing capture path records one utterance and returns. That cannot be
interrupted, cannot report what it is doing, and blocks everything while it
runs. This wraps it in an explicit state machine so the rest of the system can
see and steer it.

The property that makes conversation feel natural is barge-in: speaking while
JARVIS is talking must cut it off immediately, not queue behind it.

Audio never leaves the machine until an utterance has been captured locally.
VAD runs locally; only the finished segment is transcribed, and only if a
transcription provider is actually configured. Absent one, this says so rather
than pretending to hear.
"""

from __future__ import annotations

import asyncio
import logging
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("jarvis.perception.voice")


class VoiceState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    SPEECH_DETECTED = "speech_detected"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    COOLDOWN = "cooldown"

    @property
    def interruptible(self) -> bool:
        return self in (VoiceState.SPEAKING, VoiceState.THINKING)


@dataclass
class VoiceCalibration:
    """Measured audio environment. Persisted so it is measured once, not guessed."""

    device: Optional[int] = None
    device_name: str = ""
    noise_floor: float = 0.0
    speech_threshold: float = 0.5
    silence_ms: int = 700
    sample_rate: int = 16000
    calibrated_at: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device": self.device,
            "device_name": self.device_name,
            "noise_floor": round(self.noise_floor, 5),
            "speech_threshold": round(self.speech_threshold, 3),
            "silence_ms": self.silence_ms,
            "sample_rate": self.sample_rate,
            "calibrated_at": self.calibrated_at.isoformat() if self.calibrated_at else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VoiceCalibration":
        stamp = data.get("calibrated_at")
        return cls(
            device=data.get("device"),
            device_name=data.get("device_name", ""),
            noise_floor=float(data.get("noise_floor", 0.0)),
            speech_threshold=float(data.get("speech_threshold", 0.5)),
            silence_ms=int(data.get("silence_ms", 700)),
            sample_rate=int(data.get("sample_rate", 16000)),
            calibrated_at=datetime.fromisoformat(stamp) if stamp else None,
        )


class VoiceRuntime:
    """Voice as an observable state machine with barge-in."""

    def __init__(self, audio=None, stt=None, tts=None, bus=None, on_utterance=None):
        self.audio, self.stt, self.tts, self.bus = audio, stt, tts, bus
        self.on_utterance: Optional[Callable] = on_utterance
        self.state = VoiceState.IDLE
        self.calibration = VoiceCalibration()
        self.history: List[tuple] = []
        self.logger = logger
        self._interrupt = asyncio.Event()
        self._running = False
        self._latencies: Dict[str, float] = {}
        self._player = None

    # ---- state -------------------------------------------------------------

    async def _to(self, state: VoiceState) -> None:
        if state is self.state:
            return
        previous, self.state = self.state, state
        self.history.append((datetime.now(), state))
        del self.history[:-100]
        self.logger.debug(f"voice {previous.value} -> {state.value}")

        if self.bus is not None:
            try:
                from ..events.bus import EventType

                await self.bus.emit(
                    EventType.VOICE_STATE_CHANGED,
                    {"from": previous.value, "to": state.value},
                    source="voice",
                )
            except Exception as e:
                self.logger.debug(f"voice event failed: {e}")

    def interrupt(self) -> bool:
        """Barge-in. Returns whether there was anything to interrupt."""
        if not self.state.interruptible:
            return False
        self._interrupt.set()
        if self._player is not None:
            self._player.stop()
        self.logger.info(f"Interrupted while {self.state.value}")
        return True

    # ---- calibration -------------------------------------------------------

    def devices(self) -> List[Dict[str, Any]]:
        """Input devices, so the microphone is chosen rather than hardcoded."""
        try:
            import sounddevice as sd

            return [
                {"index": i, "name": d["name"], "channels": d["max_input_channels"],
                 "default": i == sd.default.device[0]}
                for i, d in enumerate(sd.query_devices())
                if d["max_input_channels"] > 0
            ]
        except Exception as e:
            self.logger.error(f"device enumeration failed: {e}")
            return []

    async def calibrate(self, seconds: float = 2.0) -> VoiceCalibration:
        """Measure the room's noise floor and set a threshold above it."""
        import numpy as np
        import sounddevice as sd

        default = next((d for d in self.devices() if d["default"]), None)
        recording = sd.rec(
            int(seconds * 16000), samplerate=16000, channels=1, dtype="float32"
        )
        await asyncio.get_running_loop().run_in_executor(None, sd.wait)

        samples = np.abs(recording.flatten())
        floor = float(statistics.median(samples)) if samples.size else 0.0
        self.calibration = VoiceCalibration(
            device=default["index"] if default else None,
            device_name=default["name"] if default else "",
            noise_floor=floor,
            # Silero returns a speech probability, so the floor informs the
            # margin rather than acting as the threshold itself.
            speech_threshold=min(0.9, max(0.35, 0.5 + floor * 4)),
            calibrated_at=datetime.now(),
        )
        self.logger.info(
            f"Voice calibrated: floor={floor:.5f} "
            f"threshold={self.calibration.speech_threshold:.2f} "
            f"device={self.calibration.device_name!r}"
        )
        return self.calibration

    # ---- the loop ----------------------------------------------------------

    @property
    def ready(self) -> Dict[str, Any]:
        """What is genuinely wired, so nothing claims to hear when it cannot."""
        return {
            "microphone": bool(self.devices()),
            "vad": self.audio is not None,
            "stt": self.stt is not None,
            "tts": self.tts is not None,
            "calibrated": self.calibration.calibrated_at is not None,
        }

    def blocked_reason(self) -> Optional[str]:
        ready = self.ready
        if not ready["microphone"]:
            return "no input device found"
        if not ready["vad"]:
            return "audio capture not configured"
        if not ready["stt"]:
            return "no transcription provider configured (set OPENAI_API_KEY)"
        return None

    async def listen_once(self, max_seconds: float = 30.0) -> Optional[str]:
        """Capture one utterance and transcribe it. Honest about failure."""
        blocked = self.blocked_reason()
        if blocked:
            self.logger.error(f"Cannot listen: {blocked}")
            return None

        await self._to(VoiceState.LISTENING)
        started = time.perf_counter()
        try:
            audio = await self.audio.record_until_silence(max_duration_seconds=max_seconds)
            if audio is None or len(audio) == 0:
                await self._to(VoiceState.IDLE)
                return None

            await self._to(VoiceState.SPEECH_DETECTED)
            self._latencies["capture_ms"] = (time.perf_counter() - started) * 1000

            await self._to(VoiceState.TRANSCRIBING)
            transcribe_started = time.perf_counter()
            text = await self.stt.transcribe(audio)
            self._latencies["stt_ms"] = (time.perf_counter() - transcribe_started) * 1000
            return text or None
        except Exception as e:
            self.logger.error(f"listen failed: {e}")
            return None
        finally:
            if self.state in (VoiceState.TRANSCRIBING, VoiceState.SPEECH_DETECTED):
                await self._to(VoiceState.IDLE)

    async def say(self, text: str) -> bool:
        """Speak, stopping immediately if the user talks over it."""
        if not text or self.tts is None:
            return False

        self._interrupt.clear()
        await self._to(VoiceState.SPEAKING)
        started = time.perf_counter()
        try:
            audio = await self.tts.synthesize(text)
            if not audio:
                return False
            self._latencies["tts_ms"] = (time.perf_counter() - started) * 1000

            playback = asyncio.create_task(self._play(audio))
            waiter = asyncio.create_task(self._interrupt.wait())
            done, pending = await asyncio.wait(
                {playback, waiter}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()

            if waiter in done and not playback.done():
                await self._to(VoiceState.INTERRUPTED)
                return False
            return True
        except Exception as e:
            self.logger.error(f"speech failed: {e}")
            return False
        finally:
            if self.state is VoiceState.SPEAKING:
                await self._to(VoiceState.IDLE)

    async def _play(self, audio: bytes) -> None:
        """Play through the stoppable player.

        The previous implementation imported `soundfile` (not installed here,
        so playback always raised) and could not be stopped once started -
        cancelling the asyncio wrapper left the audio running in its thread.
        """
        from ..voice.player import AudioPlayer

        if self._player is None:
            self._player = AudioPlayer()
        await self._player.play(audio)

    def stop_playback(self) -> None:
        """Abort speech immediately, for barge-in."""
        if self._player is not None:
            self._player.stop()

    def status(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "ready": self.ready,
            "blocked": self.blocked_reason(),
            "calibration": self.calibration.to_dict(),
            "latency": {k: round(v, 1) for k, v in self._latencies.items()},
        }
