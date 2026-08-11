"""Versioned user profile and system baseline.

Nothing reaches a profile without passing through a CalibrationFinding the user
has seen and accepted. That is the whole point of this module: the profile is a
record of consented facts, not of everything we could detect.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

PROFILE_SCHEMA_VERSION = 1


class FindingSource(str, Enum):
    """How a fact was obtained."""

    DETECTED = "detected"  # read from the machine
    ASKED = "asked"  # the user told us
    OBSERVED = "observed"  # inferred from usage over time


class Sensitivity(str, Enum):
    """How careful we must be with a fact."""

    ORDINARY = "ordinary"
    PERSONAL = "personal"  # identity, file paths, installed software
    SENSITIVE = "sensitive"  # never auto-accepted, always shown explicitly


class FindingDecision(str, Enum):
    """What the user chose to do with a proposed fact."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    MODIFIED = "modified"
    REJECTED = "rejected"


class CalibrationFinding(BaseModel):
    """A single proposed fact, shown to the user before it is stored."""

    key: str
    label: str
    value: Any = None
    source: FindingSource = FindingSource.DETECTED
    sensitivity: Sensitivity = Sensitivity.ORDINARY
    detail: str = ""
    decision: FindingDecision = FindingDecision.PENDING
    original_value: Any = None
    #: when set, the UI offers these as a picker instead of free text
    choices: Optional[List[str]] = None

    @property
    def is_committed(self) -> bool:
        """Only accepted or user-edited findings ever reach the profile."""
        return self.decision in (FindingDecision.ACCEPTED, FindingDecision.MODIFIED)

    def accept(self) -> None:
        self.decision = FindingDecision.ACCEPTED

    def reject(self) -> None:
        self.decision = FindingDecision.REJECTED

    def modify(self, new_value: Any) -> None:
        self.original_value = self.value
        self.value = new_value
        self.decision = FindingDecision.MODIFIED

    def render_value(self) -> str:
        if self.value is None:
            return "(not set)"
        if isinstance(self.value, bool):
            return "yes" if self.value else "no"
        if isinstance(self.value, (list, tuple)):
            return ", ".join(str(v) for v in self.value) if self.value else "(none)"
        return str(self.value)


class ProfileSection(BaseModel):
    """One calibration stage's accepted results."""

    name: str
    completed_at: Optional[datetime] = None
    values: Dict[str, Any] = Field(default_factory=dict)
    rejected_keys: List[str] = Field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return self.completed_at is not None

    def apply(self, findings: List[CalibrationFinding]) -> None:
        """Commit a stage's findings. Rejections are recorded, not silently dropped."""
        for finding in findings:
            if finding.is_committed:
                self.values[finding.key] = finding.value
                if finding.key in self.rejected_keys:
                    self.rejected_keys.remove(finding.key)
            elif finding.decision == FindingDecision.REJECTED:
                self.values.pop(finding.key, None)
                if finding.key not in self.rejected_keys:
                    self.rejected_keys.append(finding.key)
        self.completed_at = datetime.now()


class SystemBaseline(BaseModel):
    """Hardware and environment snapshot, captured at calibration time."""

    captured_at: datetime = Field(default_factory=datetime.now)
    os_name: str = ""
    os_version: str = ""
    cpu: str = ""
    cpu_cores: Optional[int] = None
    ram_gb: Optional[float] = None
    gpus: List[str] = Field(default_factory=list)
    vram_gb: Optional[float] = None
    disk_free_gb: Optional[float] = None
    python_version: str = ""
    screen_resolution: str = ""

    def summary(self) -> str:
        gpu = self.gpus[0] if self.gpus else "none detected"
        return (
            f"{self.os_name} {self.os_version} | {self.cpu} "
            f"({self.cpu_cores} cores) | {self.ram_gb}GB RAM | {gpu}"
        )


class UserProfile(BaseModel):
    """The versioned profile JARVIS uses to personalize behavior."""

    schema_version: int = PROFILE_SCHEMA_VERSION
    version: int = 1
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    calibrated: bool = False
    sections: Dict[str, ProfileSection] = Field(default_factory=dict)
    baseline: Optional[SystemBaseline] = None

    def section(self, name: str) -> ProfileSection:
        """Get or create a section."""
        if name not in self.sections:
            self.sections[name] = ProfileSection(name=name)
        return self.sections[name]

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """Read a single calibrated value."""
        if section not in self.sections:
            return default
        return self.sections[section].values.get(key, default)

    def set(self, section: str, key: str, value: Any) -> None:
        """Write a single value (used by update-profile and observed learning)."""
        self.section(section).values[key] = value
        self.updated_at = datetime.now()

    @property
    def completed_sections(self) -> List[str]:
        return [name for name, s in self.sections.items() if s.is_complete]

    def mark_calibrated(self) -> None:
        self.calibrated = True
        self.updated_at = datetime.now()

    def bump_version(self) -> None:
        self.version += 1
        self.updated_at = datetime.now()
