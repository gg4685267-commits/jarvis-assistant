"""Preferences stage - model routing and notifications."""

from __future__ import annotations

import os
from typing import List

from ..profile import CalibrationFinding, FindingSource, UserProfile
from .base import CalibrationStage


class PreferencesStage(CalibrationStage):
    name = "preferences"
    title = "Preferences"
    purpose = "So the right model handles the right job, at the right cost."

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        has_openai = bool(os.getenv("OPENAI_API_KEY", "").startswith("sk-"))
        budget = profile.get("environment", "local_model_budget", "unknown")

        return [
            CalibrationFinding(
                key="reasoning_model",
                label="Model that does the thinking",
                value=f"local via LM Studio ({budget})",
                source=FindingSource.DETECTED,
                detail="Stays on this machine. Nothing you say is sent to a cloud model.",
            ),
            CalibrationFinding(
                key="speech_provider",
                label="Speech to text and text to speech",
                value="OpenAI" if has_openai else "not configured",
                source=FindingSource.DETECTED,
                detail=(
                    "Audio is uploaded only after a trigger fires."
                    if has_openai
                    else "No API key found. Voice stays unavailable until one is set."
                ),
            ),
            CalibrationFinding(
                key="privacy_mode",
                label="Privacy stance",
                value="local first",
                source=FindingSource.ASKED,
                choices=["local first", "local only", "best quality"],
                detail=(
                    "'local only' disables cloud speech entirely and needs offline "
                    "voice models. 'best quality' allows a cloud model for hard tasks."
                ),
            ),
            CalibrationFinding(
                key="notifications",
                label="How I get your attention",
                value="voice + tray",
                source=FindingSource.ASKED,
                choices=["voice + tray", "tray only", "voice only", "silent"],
            ),
            CalibrationFinding(
                key="notify_on_completion",
                label="Tell me when a long task finishes",
                value=True,
                source=FindingSource.ASKED,
            ),
        ]
