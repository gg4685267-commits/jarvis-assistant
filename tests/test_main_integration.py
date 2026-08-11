"""Tests that the calibrated profile actually changes runtime behavior.

A profile that is written but never read would pass every calibration test and
still leave the assistant behaving identically, so these assert the wiring.
"""

from __future__ import annotations

import pytest

from jarvis.calibration import CalibrationEngine, ProfileStore, UserProfile
from jarvis.calibration.engine import AcceptAllReviewer
from jarvis.main import JARVIS


@pytest.fixture
def jarvis(tmp_path, monkeypatch):
    """A JARVIS instance whose profile lives in a temp directory."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    app = JARVIS()
    app.calibration = CalibrationEngine(store=ProfileStore(tmp_path / "profile"))
    return app


def test_preference_falls_back_when_uncalibrated(jarvis):
    assert jarvis.profile is None
    assert jarvis.preference("voice", "tts_voice", "alloy") == "alloy"


def test_preference_reads_calibrated_value(jarvis):
    profile = UserProfile()
    profile.set("voice", "tts_voice", "onyx")
    jarvis.profile = profile

    assert jarvis.preference("voice", "tts_voice", "alloy") == "onyx"


def test_preference_falls_back_on_missing_key(jarvis):
    jarvis.profile = UserProfile()

    assert jarvis.preference("voice", "nonexistent", "fallback") == "fallback"


@pytest.mark.parametrize(
    "preference,expected",
    [
        ("Hinglish (Hindi + English mixed)", "hi"),
        ("Hindi", "hi"),
        ("English", "en"),
    ],
)
def test_language_preference_selects_transcription_language(
    jarvis, preference, expected
):
    profile = UserProfile()
    profile.set("language", "primary_language", preference)
    jarvis.profile = profile

    assert jarvis._stt_language() == expected


def test_language_defaults_to_english_when_uncalibrated(jarvis):
    assert jarvis._stt_language() == "en"


@pytest.mark.asyncio
async def test_ensure_calibrated_runs_calibration_on_first_run(jarvis, monkeypatch):
    monkeypatch.setattr(
        "jarvis.main.ConsoleReviewer", lambda *a, **k: _SilentReviewer()
    )

    assert jarvis.calibration.needs_calibration() is True
    assert await jarvis.ensure_calibrated() is True
    assert jarvis.profile is not None
    assert jarvis.calibration.needs_calibration() is False


@pytest.mark.asyncio
async def test_ensure_calibrated_loads_existing_profile_without_rerunning(jarvis):
    await jarvis.calibration.calibrate(AcceptAllReviewer())

    # No reviewer patched in: if this tried to run calibration it would block on input.
    assert await jarvis.ensure_calibrated() is True
    assert jarvis.profile is not None


@pytest.mark.asyncio
async def test_aborted_calibration_stops_startup(jarvis, monkeypatch):
    monkeypatch.setattr(
        "jarvis.main.ConsoleReviewer", lambda *a, **k: _AbortingReviewer()
    )

    assert await jarvis.ensure_calibrated() is False
    assert jarvis.profile is None


class _SilentReviewer(AcceptAllReviewer):
    """AcceptAllReviewer plus the banner/summary methods main.py calls."""

    def banner(self, profile_exists: bool) -> None:
        pass

    def summary(self, profile, result) -> None:
        pass


class _AbortingReviewer(_SilentReviewer):
    def review(self, stage, findings):
        from jarvis.calibration.engine import CalibrationAborted

        raise CalibrationAborted()
