"""Security stage - permission levels and the confirmation boundary.

The defaults here are deliberately cautious. A user can loosen them, but the
tools marked CRITICAL always confirm regardless of what is chosen.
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

#: Actions that confirm no matter what permission level is selected.
ALWAYS_CONFIRM = [
    "deleting files",
    "sending messages or email",
    "purchases or payments",
    "changing security settings",
    "shutting down or restarting",
    "running arbitrary shell commands",
]


class SecurityStage(CalibrationStage):
    name = "security"
    title = "Security"
    purpose = "So I never do something expensive or irreversible on a misheard word."

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        return [
            CalibrationFinding(
                key="permission_level",
                label="How much I may do on my own",
                value="standard",
                source=FindingSource.ASKED,
                choices=["cautious", "standard", "trusted"],
                detail=(
                    "cautious: confirm nearly everything. "
                    "standard: safe actions run freely, risky ones confirm. "
                    "trusted: only the always-confirm list stops for approval."
                ),
            ),
            CalibrationFinding(
                key="always_confirm",
                label="Never done without asking",
                value=ALWAYS_CONFIRM,
                source=FindingSource.DETECTED,
                sensitivity=Sensitivity.SENSITIVE,
                detail=(
                    "This list is enforced by the tool registry and cannot be "
                    "disabled from calibration. Shown so you know where the line is."
                ),
            ),
            CalibrationFinding(
                key="confirmation_method",
                label="How I ask for approval",
                value="voice + on-screen",
                source=FindingSource.ASKED,
                choices=["voice + on-screen", "on-screen only", "voice only"],
                detail="On-screen is more reliable if a misheard 'yes' would be costly.",
            ),
            CalibrationFinding(
                key="confirmation_timeout_s",
                label="How long I wait for an answer",
                value=60,
                source=FindingSource.ASKED,
                detail="Seconds. No answer means the action is cancelled, never approved.",
            ),
            CalibrationFinding(
                key="audit_log",
                label="Log every action I take",
                value=True,
                source=FindingSource.ASKED,
                detail=(
                    "Written locally to logs/audit.log. Strongly recommended - it is "
                    "how you find out what I did while you were away."
                ),
            ),
            CalibrationFinding(
                key="emergency_stop_hotkey",
                label="Panic key that halts everything",
                value="ctrl+alt+shift+x",
                source=FindingSource.ASKED,
                detail="Cancels running tasks and stops speech immediately.",
            ),
        ]
