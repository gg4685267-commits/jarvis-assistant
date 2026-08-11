"""Workflow stage - what you do often and what may run without asking."""

from __future__ import annotations

from typing import List

from ..profile import CalibrationFinding, FindingSource, UserProfile
from .base import CalibrationStage


class WorkflowStage(CalibrationStage):
    name = "workflow"
    title = "Workflow"
    purpose = "So routine work becomes one sentence instead of ten clicks."

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        dev_tools = profile.get("environment", "dev_tools", []) or []
        suggested = self._suggest_routines(dev_tools)

        return [
            CalibrationFinding(
                key="common_routines",
                label="Routines worth teaching me",
                value=suggested,
                source=FindingSource.DETECTED,
                detail="Guessed from your installed tools. Edit freely - these become shortcuts.",
            ),
            CalibrationFinding(
                key="work_hours",
                label="When you are usually working",
                value="flexible",
                source=FindingSource.ASKED,
                choices=["flexible", "9-5", "evenings", "late nights"],
                detail="I stay quieter outside these hours.",
            ),
            CalibrationFinding(
                key="chain_steps_automatically",
                label="Chain multi-step tasks without asking between each step",
                value=True,
                source=FindingSource.ASKED,
                detail=(
                    "Only affects safe steps. Anything destructive still stops "
                    "for confirmation regardless of this setting."
                ),
            ),
            CalibrationFinding(
                key="suggest_proactively",
                label="Offer help without being asked",
                value=False,
                source=FindingSource.ASKED,
                detail=(
                    "Requires screen perception. I speak up when I notice something "
                    "I can help with. Off by default because it can get chatty."
                ),
            ),
        ]

    @staticmethod
    def _suggest_routines(dev_tools: List[str]) -> List[str]:
        routines: List[str] = []
        if "git" in dev_tools:
            routines.append("summarize what changed in this repo")
        if "code" in dev_tools:
            routines.append("open this project in VS Code")
        if "docker" in dev_tools:
            routines.append("show running containers")
        routines.extend(["read my latest notifications", "set up my desk for work"])
        return routines
