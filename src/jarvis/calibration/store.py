"""Profile persistence with version history.

Every save archives the previous revision, so `reset-profile` and a bad
`update-profile` are both recoverable.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .profile import UserProfile

logger = logging.getLogger("jarvis.calibration.store")


class ProfileStore:
    """Reads and writes the versioned user profile."""

    def __init__(self, profile_dir: Path):
        self.profile_dir = Path(profile_dir)
        self.history_dir = self.profile_dir / "history"
        self.profile_path = self.profile_dir / "profile.json"

    def exists(self) -> bool:
        return self.profile_path.is_file()

    def load(self) -> Optional[UserProfile]:
        """Load the current profile, or None if never calibrated."""
        if not self.exists():
            return None
        try:
            raw = self.profile_path.read_text(encoding="utf-8")
            return UserProfile.model_validate_json(raw)
        except Exception as e:
            logger.error(f"Profile unreadable ({e}); treating as uncalibrated")
            return None

    def save(self, profile: UserProfile, archive: bool = True) -> Path:
        """Persist the profile, archiving the previous revision first."""
        self.profile_dir.mkdir(parents=True, exist_ok=True)

        if archive and self.exists():
            self._archive_current()

        profile.updated_at = datetime.now()
        self.profile_path.write_text(
            profile.model_dump_json(indent=2), encoding="utf-8"
        )
        logger.info(f"Saved profile v{profile.version} to {self.profile_path}")
        return self.profile_path

    def _archive_current(self) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        try:
            existing = UserProfile.model_validate_json(
                self.profile_path.read_text(encoding="utf-8")
            )
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            target = self.history_dir / f"profile-v{existing.version}-{stamp}.json"
        except Exception:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            target = self.history_dir / f"profile-corrupt-{stamp}.json"

        shutil.copy2(self.profile_path, target)
        logger.info(f"Archived previous profile to {target.name}")

    def history(self) -> List[Path]:
        """Archived revisions, newest first."""
        if not self.history_dir.is_dir():
            return []
        return sorted(
            self.history_dir.glob("profile-*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    def reset(self) -> bool:
        """Archive and remove the current profile. History is preserved."""
        if not self.exists():
            return False
        self._archive_current()
        self.profile_path.unlink()
        logger.info("Profile reset; history retained")
        return True
