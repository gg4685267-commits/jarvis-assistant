"""Memory stage - what JARVIS remembers between sessions."""

from __future__ import annotations

from typing import List

from ..profile import (
    CalibrationFinding,
    FindingSource,
    Sensitivity,
    UserProfile,
)
from .base import CalibrationStage


class MemoryStage(CalibrationStage):
    name = "memory"
    title = "Memory"
    purpose = "So I get better at helping you, without keeping what you would rather I forget."

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        return [
            CalibrationFinding(
                key="remember_conversations",
                label="Remember what we talked about",
                value=True,
                source=FindingSource.ASKED,
                detail="Stored locally. 'jarvis forget' removes any entry.",
            ),
            CalibrationFinding(
                key="learn_from_usage",
                label="Learn from how you actually use me",
                value=True,
                source=FindingSource.ASKED,
                detail=(
                    "Corrections and repeated phrasings refine the profile over time. "
                    "Every learned change is logged and reversible."
                ),
            ),
            CalibrationFinding(
                key="retention_days",
                label="How long I keep conversation history",
                value=90,
                source=FindingSource.ASKED,
                detail="Days. Older entries are deleted automatically. 0 means keep forever.",
            ),
            CalibrationFinding(
                key="never_remember",
                label="Never store anything containing",
                value=["password", "otp", "cvv", "api key", "secret", "aadhaar"],
                source=FindingSource.ASKED,
                sensitivity=Sensitivity.SENSITIVE,
                detail=(
                    "Matching text is dropped before it is written to memory. "
                    "Credentials are never stored regardless of this list."
                ),
            ),
            CalibrationFinding(
                key="index_project_files",
                label="Build a searchable index of your project files",
                value=False,
                source=FindingSource.ASKED,
                sensitivity=Sensitivity.SENSITIVE,
                detail=(
                    "Lets me answer questions about your own code. Off by default - "
                    "turn it on when you want it, and only the folders you approved."
                ),
            ),
        ]
