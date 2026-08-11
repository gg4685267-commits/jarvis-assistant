"""Language stage - spoken language, Hinglish handling, and reply language."""

from __future__ import annotations

import locale
from typing import List

from ..profile import CalibrationFinding, FindingSource, UserProfile
from .base import CalibrationStage


class LanguageStage(CalibrationStage):
    name = "language"
    title = "Language"
    purpose = "So I understand how you actually speak, including mixed languages."

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        try:
            system_locale = locale.getlocale()[0] or "en_US"
        except Exception:
            system_locale = "en_US"

        return [
            CalibrationFinding(
                key="system_locale",
                label="System locale",
                value=system_locale,
                source=FindingSource.DETECTED,
                detail="Read from Windows regional settings.",
            ),
            CalibrationFinding(
                key="primary_language",
                label="Language I should expect",
                value="Hinglish (Hindi + English mixed)",
                source=FindingSource.ASKED,
                choices=[
                    "Hinglish (Hindi + English mixed)",
                    "English",
                    "Hindi",
                ],
                detail=(
                    "Hinglish tells the transcriber to expect code-switching "
                    "mid-sentence, which otherwise gets mangled."
                ),
            ),
            CalibrationFinding(
                key="reply_language",
                label="Language I reply in",
                value="match how you spoke",
                source=FindingSource.ASKED,
                choices=["match how you spoke", "always English", "always Hindi"],
            ),
            CalibrationFinding(
                key="technical_terms_in_english",
                label="Keep technical terms in English",
                value=True,
                source=FindingSource.ASKED,
                detail=(
                    "Recommended. Translating words like 'commit' or 'deploy' "
                    "into Hindi usually makes them harder to follow."
                ),
            ),
        ]
