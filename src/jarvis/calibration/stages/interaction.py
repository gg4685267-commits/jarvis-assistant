"""Interaction style stage - how JARVIS talks and how you phrase commands."""

from __future__ import annotations

from typing import List

from ..profile import CalibrationFinding, FindingSource, UserProfile
from .base import CalibrationStage


class InteractionStage(CalibrationStage):
    name = "interaction"
    title = "Interaction Style"
    purpose = "So my replies match how you like to be spoken to."

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        return [
            CalibrationFinding(
                key="verbosity",
                label="Reply length",
                value="brief",
                source=FindingSource.ASKED,
                choices=["brief", "normal", "detailed"],
                detail="Spoken replies are read aloud, so brief usually wins.",
            ),
            CalibrationFinding(
                key="tone",
                label="Tone",
                value="direct",
                source=FindingSource.ASKED,
                choices=["direct", "warm", "formal", "playful"],
            ),
            CalibrationFinding(
                key="confirm_before_acting",
                label="Read back multi-step plans before running them",
                value=True,
                source=FindingSource.ASKED,
                detail=(
                    "For a command like 'open WhatsApp, find Ravi, draft a message', "
                    "I say the plan first and wait for your go-ahead."
                ),
            ),
            CalibrationFinding(
                key="announce_actions",
                label="Say what I am doing as I do it",
                value=True,
                source=FindingSource.ASKED,
                detail="Short spoken narration during long tasks.",
            ),
            CalibrationFinding(
                key="interruptible",
                label="Let me be interrupted mid-sentence",
                value=True,
                source=FindingSource.ASKED,
                detail="Speaking stops the moment you trigger me again.",
            ),
        ]
