"""Identity stage - who JARVIS is talking to."""

from __future__ import annotations

import getpass
from typing import List

from ..profile import (
    CalibrationFinding,
    FindingSource,
    Sensitivity,
    UserProfile,
)
from .base import CalibrationStage


class IdentityStage(CalibrationStage):
    name = "identity"
    title = "Identity"
    purpose = "So I know who I am speaking with, and what to call you."

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        try:
            account = getpass.getuser()
        except Exception:
            account = ""

        return [
            CalibrationFinding(
                key="preferred_name",
                label="What I should call you",
                value=account or "",
                source=FindingSource.DETECTED,
                sensitivity=Sensitivity.PERSONAL,
                detail="Taken from your Windows account name. Change it to whatever you want me to say.",
            ),
            CalibrationFinding(
                key="address_style",
                label="How I address you",
                value="by name",
                source=FindingSource.ASKED,
                choices=["by name", "sir", "boss", "no honorific"],
                detail="Used at the start of spoken replies.",
            ),
            CalibrationFinding(
                key="role",
                label="What you mainly do",
                value="",
                source=FindingSource.ASKED,
                sensitivity=Sensitivity.PERSONAL,
                detail="Helps me pick better defaults. Leave blank to skip.",
            ),
        ]
