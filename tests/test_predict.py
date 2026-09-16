"""Prediction: counts habits, expires guesses, and never authorizes anything."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from jarvis.predict import Prediction, PredictionKind, Predictor, Signal

MONDAY_9AM = datetime(2026, 9, 7, 9, 0)


def dev_session(day_offset, base=MONDAY_9AM):
    start = base + timedelta(days=day_offset)
    return [
        Signal(start, "app", "VS Code"),
        Signal(start + timedelta(minutes=1), "app", "Terminal"),
        Signal(start + timedelta(minutes=2), "tool", "pytest"),
    ]


def feed(predictor, days):
    for day in range(days):
        predictor.observe_all(dev_session(day))
    return predictor


# ---- learning ---------------------------------------------------------------


def test_one_observation_predicts_nothing():
    predictor = feed(Predictor(), 1)
    assert predictor.predict(now=MONDAY_9AM) == []


def test_a_repeated_sequence_becomes_a_prediction():
    predictor = feed(Predictor(), 5)
    predictor.observe(Signal(MONDAY_9AM + timedelta(days=5), "app", "VS Code"))

    predictions = predictor.predict(now=MONDAY_9AM + timedelta(days=5))

    assert predictions
    best = predictions[0]
    assert "Terminal" in best.action
    assert best.kind is PredictionKind.NEXT_APPLICATION
    assert best.evidence and "VS Code" in best.evidence[0].detail


def test_confidence_never_reaches_certainty():
    predictor = feed(Predictor(), 30)
    predictor.observe(Signal(MONDAY_9AM + timedelta(days=30), "app", "VS Code"))
    for prediction in predictor.predict(now=MONDAY_9AM + timedelta(days=30)):
        assert prediction.confidence <= 0.9


def test_events_far_apart_are_not_chained():
    """Two things done hours apart are not 'one follows the other'."""
    predictor = Predictor()
    for day in range(6):
        start = MONDAY_9AM + timedelta(days=day)
        predictor.observe(Signal(start, "app", "VS Code"))
        predictor.observe(Signal(start + timedelta(hours=6), "app", "Spotify"))

    predictor.observe(Signal(MONDAY_9AM + timedelta(days=6), "app", "VS Code"))
    sequence = [
        p for p in predictor.predict(now=MONDAY_9AM + timedelta(days=6))
        if p.kind is PredictionKind.NEXT_APPLICATION
    ]
    assert not any("Spotify" in p.action for p in sequence)


def test_time_of_day_patterns_need_the_same_slot_repeatedly():
    """Six consecutive days is six different slots; six Mondays is a pattern."""
    consecutive = feed(Predictor(), 6)
    assert not any(
        p.kind is PredictionKind.TIME_OF_DAY
        for p in consecutive.predict(now=MONDAY_9AM + timedelta(days=7))
    )

    weekly = Predictor()
    for week in range(6):
        weekly.observe_all(dev_session(week * 7))
    predictions = weekly.predict(now=MONDAY_9AM + timedelta(days=42))
    assert any(p.kind is PredictionKind.TIME_OF_DAY for p in predictions)


# ---- expiry -----------------------------------------------------------------


def test_predictions_expire():
    predictor = feed(Predictor(ttl_minutes=30), 5)
    now = MONDAY_9AM + timedelta(days=5)
    predictor.observe(Signal(now, "app", "VS Code"))
    prediction = predictor.predict(now=now)[0]

    assert prediction.expired(now) is False
    assert prediction.expired(now + timedelta(hours=2)) is True


def test_expired_predictions_are_not_returned():
    predictor = feed(Predictor(ttl_minutes=1), 5)
    now = MONDAY_9AM + timedelta(days=5)
    predictor.observe(Signal(now, "app", "VS Code"))
    assert predictor.predict(now=now)
    assert predictor.predict(now=now + timedelta(hours=1)) == []


# ---- the boundary that matters ---------------------------------------------


def test_a_prediction_cannot_run_itself():
    """Prediction is not authorization. There is no execute path, by design."""
    predictor = feed(Predictor(), 5)
    predictor.observe(Signal(MONDAY_9AM + timedelta(days=5), "app", "VS Code"))
    prediction = predictor.predict(now=MONDAY_9AM + timedelta(days=5))[0]

    for forbidden in ("execute", "run", "perform", "authorize", "apply", "act"):
        assert not hasattr(prediction, forbidden)
    assert prediction.suggestion().startswith("Want me to")
    assert prediction.suggestion().endswith("?")


def test_unapproved_routines_are_never_predicted():
    class Routine:
        def __init__(self, stage):
            self.name, self.trigger, self.stage = "morning", "weekdays 9am", stage
            self.confidence, self.evidence_count = 0.8, 6

    class Source:
        def __init__(self, stage):
            self.stage = stage

        def suggest(self):
            return [Routine(self.stage)]

    suggested = Predictor(routines=Source("suggested")).predict(now=MONDAY_9AM)
    approved = Predictor(routines=Source("approved")).predict(now=MONDAY_9AM)

    assert not any(p.kind is PredictionKind.ROUTINE for p in suggested)
    assert any(p.kind is PredictionKind.ROUTINE for p in approved)


def test_a_broken_routine_source_does_not_break_prediction():
    class Broken:
        def suggest(self):
            raise RuntimeError("routine store offline")

    predictor = feed(Predictor(routines=Broken()), 5)
    predictor.observe(Signal(MONDAY_9AM + timedelta(days=5), "app", "VS Code"))
    assert predictor.predict(now=MONDAY_9AM + timedelta(days=5))


def test_evidence_is_always_attached_and_readable():
    predictor = feed(Predictor(), 5)
    predictor.observe(Signal(MONDAY_9AM + timedelta(days=5), "app", "VS Code"))
    for prediction in predictor.predict(now=MONDAY_9AM + timedelta(days=5)):
        assert prediction.evidence
        assert all(e.occurrences >= 3 for e in prediction.evidence)
        assert prediction.to_dict()["evidence"]


def test_stats_describe_what_was_learned():
    stats = feed(Predictor(), 4).stats()
    assert stats["observations"] == 12 and stats["sequences"] >= 2
