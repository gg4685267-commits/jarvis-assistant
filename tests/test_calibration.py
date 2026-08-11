"""Tests for the calibration engine.

The consent guarantees are the point of this subsystem, so most of these assert
that rejected or unreviewed data never reaches the stored profile.
"""

from __future__ import annotations

from typing import List

import pytest

from jarvis.calibration.engine import (
    AcceptAllReviewer,
    CalibrationAborted,
    CalibrationEngine,
)
from jarvis.calibration.profile import (
    CalibrationFinding,
    FindingSource,
    ProfileSection,
    Sensitivity,
    UserProfile,
)
from jarvis.calibration.stages.base import CalibrationStage
from jarvis.calibration.store import ProfileStore


class FakeStage(CalibrationStage):
    name = "fake"
    title = "Fake"
    purpose = "testing"

    def __init__(self, findings=None):
        super().__init__()
        self._findings = findings

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        if self._findings is not None:
            return [f.model_copy(deep=True) for f in self._findings]
        return [
            CalibrationFinding(key="ordinary", label="Ordinary", value="a"),
            CalibrationFinding(
                key="secret",
                label="Secret",
                value="b",
                sensitivity=Sensitivity.SENSITIVE,
            ),
        ]


class RejectAllReviewer:
    def open_stage(self, stage, index, total):
        pass

    def review(self, stage, findings):
        for f in findings:
            f.reject()
        return findings

    def close_stage(self, stage, findings):
        pass


class AbortingReviewer:
    def open_stage(self, stage, index, total):
        pass

    def review(self, stage, findings):
        raise CalibrationAborted()

    def close_stage(self, stage, findings):
        pass


class LazyReviewer:
    """Returns findings without deciding them - the engine must catch this."""

    def open_stage(self, stage, index, total):
        pass

    def review(self, stage, findings):
        return findings

    def close_stage(self, stage, findings):
        pass


@pytest.fixture
def engine(tmp_path) -> CalibrationEngine:
    return CalibrationEngine(
        store=ProfileStore(tmp_path / "profile"), stages=[FakeStage()]
    )


# ---- consent guarantees ----------------------------------------------------


@pytest.mark.asyncio
async def test_rejected_findings_are_never_stored(engine):
    result = await engine.calibrate(RejectAllReviewer())

    section = result.profile.sections["fake"]
    assert section.values == {}
    assert "ordinary" in section.rejected_keys
    assert result.rejected == 2


@pytest.mark.asyncio
async def test_unattended_run_refuses_sensitive_findings(engine):
    """AcceptAllReviewer must not silently opt the user into sensitive collection."""
    result = await engine.calibrate(AcceptAllReviewer())

    values = result.profile.sections["fake"].values
    assert values == {"ordinary": "a"}
    assert "secret" not in values


@pytest.mark.asyncio
async def test_abort_saves_nothing(engine):
    result = await engine.calibrate(AbortingReviewer())

    assert result.aborted is True
    assert engine.store.exists() is False
    assert engine.load_profile() is None


@pytest.mark.asyncio
async def test_undecided_findings_are_rejected_loudly(engine):
    with pytest.raises(RuntimeError, match="undecided"):
        await engine.calibrate(LazyReviewer())


@pytest.mark.asyncio
async def test_modified_value_is_what_gets_stored(engine):
    class ModifyingReviewer:
        def open_stage(self, stage, index, total):
            pass

        def review(self, stage, findings):
            for f in findings:
                if f.key == "ordinary":
                    f.modify("changed")
                else:
                    f.reject()
            return findings

        def close_stage(self, stage, findings):
            pass

    result = await engine.calibrate(ModifyingReviewer())

    assert result.profile.get("fake", "ordinary") == "changed"
    assert result.modified == 1


# ---- lifecycle -------------------------------------------------------------


@pytest.mark.asyncio
async def test_needs_calibration_until_completed(engine):
    assert engine.needs_calibration() is True

    await engine.calibrate(AcceptAllReviewer())

    assert engine.needs_calibration() is False


@pytest.mark.asyncio
async def test_profile_persists_and_reloads(engine):
    await engine.calibrate(AcceptAllReviewer())

    reloaded = engine.load_profile()
    assert reloaded is not None
    assert reloaded.calibrated is True
    assert reloaded.get("fake", "ordinary") == "a"


@pytest.mark.asyncio
async def test_baseline_is_captured(engine):
    result = await engine.calibrate(AcceptAllReviewer())

    assert result.profile.baseline is not None
    assert result.profile.baseline.os_name


@pytest.mark.asyncio
async def test_recalibrate_bumps_version_and_archives(engine):
    await engine.calibrate(AcceptAllReviewer())
    first = engine.load_profile().version

    await engine.recalibrate(AcceptAllReviewer())
    second = engine.load_profile().version

    assert second > first
    assert len(engine.store.history()) >= 1


@pytest.mark.asyncio
async def test_recalibrate_unknown_section_is_an_error(engine):
    await engine.calibrate(AcceptAllReviewer())

    with pytest.raises(ValueError, match="Unknown section"):
        await engine.recalibrate(AcceptAllReviewer(), section="nope")


@pytest.mark.asyncio
async def test_reset_removes_profile_but_keeps_history(engine):
    await engine.calibrate(AcceptAllReviewer())

    assert engine.reset() is True
    assert engine.load_profile() is None
    assert len(engine.store.history()) >= 1
    assert engine.needs_calibration() is True


# ---- targeted updates ------------------------------------------------------


@pytest.mark.asyncio
async def test_update_changes_one_value(engine):
    await engine.calibrate(AcceptAllReviewer())

    profile = engine.update("fake", "ordinary", "manual")

    assert profile.get("fake", "ordinary") == "manual"
    assert engine.load_profile().get("fake", "ordinary") == "manual"


def test_update_without_profile_is_an_error(engine):
    with pytest.raises(ValueError, match="No profile"):
        engine.update("fake", "ordinary", "x")


@pytest.mark.asyncio
async def test_update_rejects_unknown_section(engine):
    await engine.calibrate(AcceptAllReviewer())

    with pytest.raises(ValueError, match="Unknown section"):
        engine.update("nonexistent", "k", "v")


@pytest.mark.asyncio
async def test_learning_is_ignored_when_user_disabled_it(engine):
    await engine.calibrate(AcceptAllReviewer())
    engine.update("fake", "learn_from_usage", False)

    # memory.learn_from_usage is unset, so observed learning must not apply
    assert engine.learn("fake", "observed", "x") is None
    assert engine.load_profile().get("fake", "observed") is None


@pytest.mark.asyncio
async def test_learning_applies_when_enabled(engine):
    await engine.calibrate(AcceptAllReviewer())
    profile = engine.load_profile()
    profile.set("memory", "learn_from_usage", True)
    engine.store.save(profile)

    assert engine.learn("fake", "observed", "x") is not None
    assert engine.load_profile().get("fake", "observed") == "x"


# ---- profile model ---------------------------------------------------------


def test_section_apply_records_rejections():
    section = ProfileSection(name="s")
    keep = CalibrationFinding(key="a", label="A", value=1)
    drop = CalibrationFinding(key="b", label="B", value=2)
    keep.accept()
    drop.reject()

    section.apply([keep, drop])

    assert section.values == {"a": 1}
    assert section.rejected_keys == ["b"]
    assert section.is_complete


def test_rejecting_a_previously_kept_value_removes_it():
    section = ProfileSection(name="s")
    finding = CalibrationFinding(key="a", label="A", value=1)
    finding.accept()
    section.apply([finding])

    finding.reject()
    section.apply([finding])

    assert "a" not in section.values
    assert "a" in section.rejected_keys


def test_modify_preserves_the_original_value():
    finding = CalibrationFinding(key="a", label="A", value="old")
    finding.modify("new")

    assert finding.value == "new"
    assert finding.original_value == "old"
    assert finding.is_committed


def test_render_value_formats_types_readably():
    assert CalibrationFinding(key="a", label="A", value=True).render_value() == "yes"
    assert CalibrationFinding(key="a", label="A", value=None).render_value() == "(not set)"
    assert CalibrationFinding(key="a", label="A", value=[]).render_value() == "(none)"
    assert (
        CalibrationFinding(key="a", label="A", value=["x", "y"]).render_value() == "x, y"
    )


# ---- store -----------------------------------------------------------------


def test_corrupt_profile_is_treated_as_uncalibrated(tmp_path):
    store = ProfileStore(tmp_path / "profile")
    store.profile_dir.mkdir(parents=True)
    store.profile_path.write_text("{ not json", encoding="utf-8")

    assert store.load() is None


def test_reset_without_profile_returns_false(tmp_path):
    assert ProfileStore(tmp_path / "profile").reset() is False


# ---- real stages -----------------------------------------------------------


@pytest.mark.asyncio
async def test_every_default_stage_produces_reviewable_findings():
    from jarvis.calibration.stages import default_stages

    profile = UserProfile()
    for stage in default_stages():
        findings = await stage.collect(profile)
        assert findings, f"{stage.name} produced nothing"
        assert all(f.key and f.label for f in findings), f"{stage.name} malformed"


@pytest.mark.asyncio
async def test_screen_watching_and_project_scan_are_marked_sensitive():
    """These two must be opt-in, never quietly accepted."""
    from jarvis.calibration.stages.environment import EnvironmentStage

    findings = {f.key: f for f in await EnvironmentStage().collect(UserProfile())}

    assert findings["screen_perception"].sensitivity == Sensitivity.SENSITIVE
    assert findings["project_dirs"].sensitivity == Sensitivity.SENSITIVE


@pytest.mark.asyncio
async def test_full_default_calibration_runs_end_to_end(tmp_path):
    from jarvis.calibration.stages import default_stages

    engine = CalibrationEngine(
        store=ProfileStore(tmp_path / "profile"), stages=default_stages()
    )

    result = await engine.calibrate(AcceptAllReviewer())

    assert not result.aborted
    assert result.profile.calibrated
    assert len(result.completed_stages) == 9
    # sensitive items were declined by the unattended reviewer
    assert result.profile.get("environment", "screen_perception") is None
