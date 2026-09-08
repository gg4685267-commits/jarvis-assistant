"""Tests for the persistent runtime, habit arming, and local speech.

These cover the wiring the audit found missing: main.py starting nothing,
approved habits going nowhere, and a cloud key being required to boot at all.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from jarvis.config import Config
from jarvis.habits import Candidate, HabitLearner, Status
from jarvis.speech.local_stt import LocalSpeechToText


# ---- configuration no longer demands a cloud key ---------------------------


def test_missing_openai_key_is_not_fatal(monkeypatch, tmp_path):
    """JARVIS refused to start without a key it no longer needs."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config = Config(env_file=str(tmp_path / ".env"), config_file=str(tmp_path / "c.yaml"))

    assert config.validate() is True
    assert config.get_openai_key() == "", "absence must be reported, not raised"


def test_present_key_is_returned(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    config = Config(env_file=str(tmp_path / ".env"), config_file=str(tmp_path / "c.yaml"))

    assert config.get_openai_key() == "sk-test"


# ---- habit -> automation (the missing final arrow) -------------------------


def _learner(tmp_path, sittings=4):
    class _Memory:
        def __init__(self, rows):
            self.rows, self.events = rows, []

        def timeline(self, **kwargs):
            return self.rows

        def record_event(self, **kwargs):
            self.events.append(kwargs)

    rows, moment = [], datetime.now() - timedelta(days=3)
    for _ in range(sittings):
        for kind, subject in (
            ("app_focus", "Code"), ("app_focus", "Terminal"), ("task", "run tests")
        ):
            rows.append({"ts": moment.isoformat(), "kind": kind, "subject": subject})
            moment += timedelta(minutes=2)
        moment += timedelta(hours=4)

    return HabitLearner(tmp_path / "h.db", memory=_Memory(rows))


def test_proposed_habit_cannot_become_a_rule(tmp_path):
    """Detection alone must never arm anything."""
    candidate = _learner(tmp_path).observe()[0]

    assert candidate.status == Status.PROPOSED
    with pytest.raises(ValueError, match="only an approved habit"):
        candidate.to_rule()


def test_approved_habit_becomes_a_real_rule(tmp_path):
    learner = _learner(tmp_path)
    candidate = learner.observe()[0]
    learner.decide(candidate.id, approve=True)

    rules = learner.rules()

    assert len(rules) == 1
    assert rules[0].trigger.kind == "app"
    assert "habit:" in rules[0].name, "provenance must survive into the rule"


def test_armed_habit_suggests_rather_than_acts(tmp_path):
    """A pattern in a log is evidence of what someone did, not a mandate."""
    learner = _learner(tmp_path)
    candidate = learner.observe()[0]
    learner.decide(candidate.id, approve=True)

    action = learner.rules()[0].action

    assert action.tool is None, "a learned habit must not fire a tool directly"
    assert "do not act without confirmation" in action.request


def test_learned_rules_start_with_a_long_cooldown(tmp_path):
    learner = _learner(tmp_path)
    candidate = learner.observe()[0]
    learner.decide(candidate.id, approve=True)

    assert learner.rules()[0].cooldown_seconds >= 1800


def test_rejecting_a_habit_disarms_it(tmp_path):
    learner = _learner(tmp_path)
    candidate = learner.observe()[0]
    learner.decide(candidate.id, approve=True)
    assert learner.rules()

    learner.decide(candidate.id, approve=False)

    assert learner.rules() == []


def test_unapproved_habits_arm_nothing(tmp_path):
    learner = _learner(tmp_path)
    learner.observe()

    assert learner.rules() == []


def test_a_broken_candidate_does_not_break_startup(tmp_path):
    """One malformed habit must not stop every other one arming."""
    learner = _learner(tmp_path)
    candidate = learner.observe()[0]
    learner.decide(candidate.id, approve=True)

    broken = Candidate("", [], observations=3, status=Status.APPROVED)
    learner._write(broken)

    assert len(learner.rules()) >= 1, "a bad candidate should be skipped, not fatal"


# ---- local speech ----------------------------------------------------------


def test_local_stt_is_available_and_local():
    assert LocalSpeechToText.available() is True
    assert LocalSpeechToText().describe()["local"] is True


def test_local_stt_model_size_is_validated():
    assert LocalSpeechToText(model_size="nonsense").model_size == "base"
    assert LocalSpeechToText(model_size="small").model_size == "small"


@pytest.mark.asyncio
async def test_local_stt_returns_none_for_silence():
    """Silence and a failed transcription must be distinguishable."""
    assert await LocalSpeechToText().transcribe(None) is None
    assert await LocalSpeechToText().transcribe([]) is None


# ---- runtime assembly ------------------------------------------------------


@pytest.fixture
def app(tmp_path, monkeypatch):
    from jarvis.calibration import CalibrationEngine, ProfileStore, UserProfile
    from jarvis.main import JARVIS

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    instance = JARVIS()
    instance.calibration = CalibrationEngine(store=ProfileStore(tmp_path / "profile"))
    profile = UserProfile()
    profile.set("environment", "screen_perception", True)
    instance.profile = profile
    return instance


def test_runtime_exposes_a_health_report(app):
    report = app.health_report()

    for section in ("MODEL", "PLANNER", "MEMORY", "SCREEN", "VOICE", "SECURITY"):
        assert section in report


def test_health_report_survives_an_uninitialised_runtime(app):
    """It is most useful precisely when something failed to start."""
    assert "no router" in app.health_report()


@pytest.mark.asyncio
async def test_shutdown_is_safe_before_startup(app):
    await app.shutdown()  # must not raise


@pytest.mark.asyncio
async def test_perception_is_gated_on_consent(tmp_path, monkeypatch):
    """Screen watching stays off unless calibration permitted it."""
    from jarvis.calibration import CalibrationEngine, ProfileStore, UserProfile
    from jarvis.main import JARVIS

    instance = JARVIS()
    instance.calibration = CalibrationEngine(store=ProfileStore(tmp_path / "p"))
    profile = UserProfile()
    profile.set("environment", "screen_perception", False)
    instance.profile = profile

    assert instance.preference("environment", "screen_perception", False) is False
