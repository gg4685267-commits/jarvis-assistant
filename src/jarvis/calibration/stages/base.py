"""Base class for calibration stages.

A stage proposes findings; it never writes to the profile itself. The engine
commits only what the user accepted. Adding a new stage means adding a module
here and registering it — no changes to the engine or the assistant.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List

from ..profile import CalibrationFinding, UserProfile


class CalibrationStage(ABC):
    """One step of the onboarding sequence."""

    #: stable key used as the profile section name
    name: str = ""
    #: shown as the stage heading
    title: str = ""
    #: one line explaining why this stage exists, shown before questions
    purpose: str = ""

    def __init__(self) -> None:
        self.logger = logging.getLogger(f"jarvis.calibration.{self.name}")

    @abstractmethod
    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        """Propose findings for this stage. Must not mutate the profile."""

    def is_applicable(self, profile: UserProfile) -> bool:
        """Whether this stage should run at all."""
        return True

    def summarize(self, findings: List[CalibrationFinding]) -> str:
        """Short recap shown after the stage completes."""
        kept = [f for f in findings if f.is_committed]
        return f"{len(kept)}/{len(findings)} accepted"
