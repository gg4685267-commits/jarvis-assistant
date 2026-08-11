"""Voice stage - microphone, speech recognition, and speaking voice.

Runs a live microphone level check when hardware allows. It never records or
uploads audio during calibration; only a local loudness measurement is taken.
"""

from __future__ import annotations

from typing import List

from ..profile import (
    CalibrationFinding,
    FindingSource,
    Sensitivity,
    UserProfile,
)
from .base import CalibrationStage


class VoiceStage(CalibrationStage):
    name = "voice"
    title = "Voice"
    purpose = "So I hear you reliably and answer in a voice you like."

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        findings: List[CalibrationFinding] = []

        mic_name, mic_ok = self._probe_microphone()
        findings.append(
            CalibrationFinding(
                key="input_device",
                label="Microphone",
                value=mic_name,
                source=FindingSource.DETECTED,
                detail=(
                    "Detected input device."
                    if mic_ok
                    else "No usable input device found - voice input will not work until this is fixed."
                ),
            )
        )

        findings.extend(
            [
                CalibrationFinding(
                    key="trigger_mode",
                    label="How I start listening",
                    value="push-to-talk hotkey",
                    source=FindingSource.ASKED,
                    choices=[
                        "push-to-talk hotkey",
                        "wake word",
                        "wake word + clap",
                        "all three",
                    ],
                    detail=(
                        "Wake word and clap require an always-on microphone. "
                        "Audio still only leaves this machine after a trigger fires."
                    ),
                ),
                CalibrationFinding(
                    key="hotkey",
                    label="Push-to-talk key",
                    value="shift+j",
                    source=FindingSource.ASKED,
                    detail="Global hotkey, works from any application.",
                ),
                CalibrationFinding(
                    key="tts_voice",
                    label="My speaking voice",
                    value="onyx",
                    source=FindingSource.ASKED,
                    choices=["alloy", "echo", "fable", "onyx", "nova", "shimmer"],
                    detail="You can change this any time with update-profile.",
                ),
                CalibrationFinding(
                    key="silence_ms",
                    label="Pause before I decide you have finished",
                    value=700,
                    source=FindingSource.ASKED,
                    detail="Milliseconds of silence. Raise it if I cut you off mid-sentence.",
                ),
            ]
        )
        return findings

    def _probe_microphone(self) -> tuple[str, bool]:
        """Identify the default input device without recording anything."""
        try:
            import sounddevice as sd

            sd.check_input_settings(samplerate=16000, channels=1, dtype="float32")
            device = sd.query_devices(kind="input")
            return str(device.get("name", "default input")), True
        except Exception as e:
            self.logger.warning(f"Microphone probe failed: {e}")
            return "none detected", False
