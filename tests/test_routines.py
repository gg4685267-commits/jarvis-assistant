"""Routine learning: repeated patterns become suggestions, never silent automations."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from jarvis.optimize.routines import (
    SUGGESTED_THRESHOLD,
    RoutineLearner,
    RoutineNotApproved,
    RoutineStage,
)
from jarvis.workflows import Workflow

DEV = (("app", "VS Code"), ("project", "jarvis"), ("app", "Terminal"), ("command", "pytest"))


def feed(learner, days, start=datetime(2026, 9, 7, 9, 5)):  # a Monday
    for d in range(days):
        day = start + timedelta(days=d)
        if day.weekday() >= 5:
            continue
        for i, (kind, subject) in enumerate(DEV):
            learner.observe((day + timedelta(minutes=2 * i), kind, subject))


def test_one_off_never_becomes_routine():
    learner = RoutineLearner()
    feed(learner, 1)
    assert learner.detect() == [] and learner.suggest() == []


def test_weekday_startup_detected_after_enough_recurrences():
    learner = RoutineLearner()
    feed(learner, 9)  # 7 weekdays
    suggested = learner.suggest()
    assert len(suggested) == 1
    r = suggested[0]
    assert r.stage is RoutineStage.SUGGESTED
    assert r.evidence_count >= SUGGESTED_THRESHOLD
    assert "VS Code" in r.name and r.trigger


def test_unapproved_activation_raises():
    learner = RoutineLearner()
    feed(learner, 9)
    name = learner.suggest()[0].name
    with pytest.raises(RoutineNotApproved):
        learner.activate(name)


def test_approval_then_activation_and_workflow():
    learner = RoutineLearner()
    feed(learner, 9)
    name = learner.suggest()[0].name
    approved = learner.approve(name)
    assert approved.stage is RoutineStage.APPROVED and approved.approved_by == "user"
    live = learner.activate(name)
    assert live.stage is RoutineStage.AUTOMATED
    wf = learner.to_workflow(live)
    assert isinstance(wf, Workflow) and len(wf.steps) == len(DEV)
