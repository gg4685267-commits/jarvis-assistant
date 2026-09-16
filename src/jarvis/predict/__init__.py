"""Prediction: what the user is likely to do next, as a suggestion only.

A prediction is never an authorization. Everything here produces something a
person can accept or ignore; the only path from "likely" to "happening" runs
through `optimize.routines.RoutineLearner.approve`, which requires an explicit
human yes. That separation is the whole design - see `predictor.py`.
"""

from __future__ import annotations

from .predictor import (
    Evidence,
    Prediction,
    PredictionKind,
    Predictor,
    Signal,
)

__all__ = [
    "Evidence",
    "Prediction",
    "PredictionKind",
    "Predictor",
    "Signal",
]
