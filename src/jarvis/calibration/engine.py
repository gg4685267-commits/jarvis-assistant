"""Calibration engine.

Drives stages, presents findings for review, and commits only what the user
accepted. The engine knows nothing about terminals: presentation is supplied by
a FindingReviewer, so the same flow can later run through the tray UI or voice.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Protocol

from ..core.types import MemoryEntry
from .profile import (
    CalibrationFinding,
    FindingDecision,
    FindingSource,
    UserProfile,
)
from .stages import CalibrationStage, default_stages
from .stages.environment import EnvironmentStage
from .store import ProfileStore

logger = logging.getLogger("jarvis.calibration.engine")


class FindingReviewer(Protocol):
    """Presents a stage's findings and returns the user's decisions."""

    def open_stage(self, stage: CalibrationStage, index: int, total: int) -> None: ...

    def review(
        self, stage: CalibrationStage, findings: List[CalibrationFinding]
    ) -> List[CalibrationFinding]:
        """Return findings with a decision set on each. Must not be PENDING."""
        ...

    def close_stage(
        self, stage: CalibrationStage, findings: List[CalibrationFinding]
    ) -> None: ...


class AcceptAllReviewer:
    """Non-interactive reviewer used by tests and unattended setup.

    Accepts ordinary findings and rejects sensitive ones, so an unattended run
    can never silently opt you into screen watching or file indexing.
    """

    def open_stage(self, stage: CalibrationStage, index: int, total: int) -> None:
        pass

    def review(
        self, stage: CalibrationStage, findings: List[CalibrationFinding]
    ) -> List[CalibrationFinding]:
        from .profile import Sensitivity

        for finding in findings:
            if finding.sensitivity == Sensitivity.SENSITIVE:
                finding.reject()
            else:
                finding.accept()
        return findings

    def close_stage(
        self, stage: CalibrationStage, findings: List[CalibrationFinding]
    ) -> None:
        pass


@dataclass
class CalibrationResult:
    """Outcome of a calibration run."""

    profile: UserProfile
    completed_stages: List[str] = field(default_factory=list)
    accepted: int = 0
    rejected: int = 0
    modified: int = 0
    aborted: bool = False

    @property
    def total_reviewed(self) -> int:
        return self.accepted + self.rejected + self.modified


class CalibrationAborted(Exception):
    """Raised by a reviewer to stop calibration without saving."""


class CalibrationEngine:
    """Runs the onboarding sequence and maintains the profile over time."""

    def __init__(
        self,
        store: ProfileStore,
        stages: Optional[List[CalibrationStage]] = None,
        memory_store=None,
    ):
        self.store = store
        self.stages = stages if stages is not None else default_stages()
        self.memory = memory_store
        self.logger = logger

    # ---- lifecycle ---------------------------------------------------------

    def needs_calibration(self) -> bool:
        """True on first run, or if a previous run never finished."""
        profile = self.store.load()
        return profile is None or not profile.calibrated

    def load_profile(self) -> Optional[UserProfile]:
        return self.store.load()

    async def calibrate(
        self,
        reviewer: FindingReviewer,
        stages: Optional[List[CalibrationStage]] = None,
        profile: Optional[UserProfile] = None,
    ) -> CalibrationResult:
        """Run calibration. Nothing is saved if the user aborts."""
        profile = profile or self.store.load() or UserProfile()
        run_stages = stages if stages is not None else self.stages
        result = CalibrationResult(profile=profile)

        profile.baseline = EnvironmentStage().detect_baseline()

        try:
            for index, stage in enumerate(run_stages, start=1):
                if not stage.is_applicable(profile):
                    self.logger.info(f"Skipping stage {stage.name}")
                    continue

                reviewer.open_stage(stage, index, len(run_stages))

                findings = await stage.collect(profile)
                reviewed = reviewer.review(stage, findings)
                self._assert_decided(stage, reviewed)

                profile.section(stage.name).apply(reviewed)
                self._tally(result, reviewed)
                result.completed_stages.append(stage.name)

                reviewer.close_stage(stage, reviewed)

        except CalibrationAborted:
            self.logger.warning("Calibration aborted by user; nothing saved")
            result.aborted = True
            return result

        if profile.version > 1 or self.store.exists():
            profile.bump_version()
        profile.mark_calibrated()
        self.store.save(profile)
        self._record_to_memory(profile, result)

        self.logger.info(
            f"Calibration complete: v{profile.version}, "
            f"{result.accepted} accepted / {result.modified} modified / {result.rejected} rejected"
        )
        return result

    async def recalibrate(
        self,
        reviewer: FindingReviewer,
        section: Optional[str] = None,
    ) -> CalibrationResult:
        """Re-run every stage, or just one, keeping the existing profile."""
        profile = self.store.load()
        if profile is None:
            return await self.calibrate(reviewer)

        stages = self.stages
        if section:
            stages = [s for s in self.stages if s.name == section]
            if not stages:
                raise ValueError(
                    f"Unknown section '{section}'. "
                    f"Known: {', '.join(s.name for s in self.stages)}"
                )

        return await self.calibrate(reviewer, stages=stages, profile=profile)

    def reset(self) -> bool:
        """Discard the profile. History is kept so it can be recovered."""
        return self.store.reset()

    # ---- targeted updates --------------------------------------------------

    def update(self, section: str, key: str, value) -> UserProfile:
        """Change one value directly, as `jarvis update-profile` does."""
        profile = self.store.load()
        if profile is None:
            raise ValueError("No profile yet. Run 'jarvis calibrate' first.")

        known = {s.name for s in self.stages}
        if section not in known:
            raise ValueError(
                f"Unknown section '{section}'. Known: {', '.join(sorted(known))}"
            )

        profile.set(section, key, value)
        profile.bump_version()
        self.store.save(profile)
        self.logger.info(f"Updated {section}.{key} (profile v{profile.version})")
        return profile

    def learn(self, section: str, key: str, value, note: str = "") -> Optional[UserProfile]:
        """Record something observed during use.

        Only applies when the user allowed learning during calibration, and only
        to sections that were not rejected.
        """
        profile = self.store.load()
        if profile is None:
            return None
        if not profile.get("memory", "learn_from_usage", False):
            self.logger.debug("Observed learning is disabled; ignoring")
            return None

        profile.set(section, key, value)
        profile.bump_version()
        self.store.save(profile)
        self.logger.info(f"Learned {section}.{key}={value!r} {note}".strip())
        return profile

    # ---- helpers -----------------------------------------------------------

    @staticmethod
    def _assert_decided(
        stage: CalibrationStage, findings: List[CalibrationFinding]
    ) -> None:
        pending = [f.key for f in findings if f.decision == FindingDecision.PENDING]
        if pending:
            raise RuntimeError(
                f"Stage '{stage.name}' returned undecided findings: {pending}. "
                "A reviewer must decide every finding."
            )

    @staticmethod
    def _tally(result: CalibrationResult, findings: List[CalibrationFinding]) -> None:
        for finding in findings:
            if finding.decision == FindingDecision.ACCEPTED:
                result.accepted += 1
            elif finding.decision == FindingDecision.MODIFIED:
                result.modified += 1
            elif finding.decision == FindingDecision.REJECTED:
                result.rejected += 1

    def _record_to_memory(
        self, profile: UserProfile, result: CalibrationResult
    ) -> None:
        """Note the calibration in long-term memory, if memory is available."""
        if self.memory is None:
            return
        try:
            self.memory.semantic_store(
                MemoryEntry(
                    entry_type="calibration",
                    content=(
                        f"Calibrated profile v{profile.version} on "
                        f"{datetime.now():%Y-%m-%d}. "
                        f"Sections: {', '.join(result.completed_stages)}."
                    ),
                    tags=["calibration", "profile"],
                )
            )
        except Exception as e:
            self.logger.debug(f"Could not record calibration to memory: {e}")


def build_engine(project_root: Path, memory_store=None) -> CalibrationEngine:
    """Standard engine wired to the project's data directory."""
    return CalibrationEngine(
        store=ProfileStore(Path(project_root) / "data" / "profile"),
        memory_store=memory_store,
    )
