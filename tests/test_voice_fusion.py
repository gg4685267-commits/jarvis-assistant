"""Scores -> one calibrated confidence; the operating point from impostors."""

import numpy as np
import pytest

from jarvis.voice.fusion import FAST_FEATURES, FULL_FEATURES, FusionModel, rate, threshold_at_far, upper95


def data():
    rng = np.random.default_rng(0)
    pos = rng.normal([0.7, 0.7, 2.0, 0.0], 0.05, (60, 4))
    neg = rng.normal([0.2, 0.2, -1.0, -3.0], 0.1, (300, 4))
    return pos, neg


def test_threshold_at_far_lets_through_at_most_far():
    neg = np.linspace(0.0, 0.99, 1000)
    t = threshold_at_far(neg, far=0.002)
    assert rate(neg, t) <= 0.002
    assert t >= 0.5


def test_threshold_is_never_below_half_and_strict_without_data():
    assert threshold_at_far([0.01, 0.02]) == 0.5
    assert threshold_at_far([]) == 1.0


def test_full_model_learns_and_round_trips():
    pos, neg = data()
    model = FusionModel(FULL_FEATURES).fit(pos, neg)
    assert model.probability([0.7, 0.7, 2.0, 0.0]) > 0.95
    assert model.probability([0.2, 0.2, -1.0, -3.0]) < 0.05
    clone = FusionModel.from_bytes(model.to_bytes())
    assert clone.probability([0.7, 0.7, 2.0, 0.0]) == pytest.approx(model.probability([0.7, 0.7, 2.0, 0.0]))


def test_fast_model_takes_two_scores_and_checks_width():
    pos, neg = data()
    fast = FusionModel(FAST_FEATURES).fit(pos[:, :2], neg[:, :2])
    assert fast.probability([0.7, 0.7]) > 0.9
    with pytest.raises(ValueError):
        fast.probability([0.7, 0.7, 2.0])


def test_upper_bound_rule_of_three():
    assert upper95(0, 1000) == pytest.approx(0.003, abs=0.0005)
    assert upper95(0, 0) == 1.0


def test_compiled_rbf_matches_sklearn_exactly():
    """Gautam's brief: f(x) = sum a_i y_i exp(-g ||x_i - x||^2) + b, in numpy alone."""
    pos, neg = data()
    model = FusionModel(FULL_FEATURES).fit(pos, neg)
    probe = np.random.default_rng(3).normal([0.45, 0.45, 0.5, -1.5], 0.4, (200, 4))
    np.testing.assert_allclose(model.compiled.probabilities(probe),
                               model.model.predict_proba(probe)[:, 1], atol=1e-9)


def test_compiled_linear_matches_sklearn_exactly():
    pos, neg = data()
    fast = FusionModel(FAST_FEATURES).fit(pos[:, :2], neg[:, :2])
    probe = np.random.default_rng(4).uniform(0, 1, (100, 2))
    np.testing.assert_allclose(fast.compiled.probabilities(probe), fast.model.predict_proba(probe)[:, 1], atol=1e-9)


def test_saved_model_holds_no_pickle():
    import io

    pos, neg = data()
    blob = FusionModel(FULL_FEATURES).fit(pos, neg).to_bytes()
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:  # raises if anything needed pickle
        assert "m_support_vectors" in z.files
    clone = FusionModel.from_bytes(blob)
    assert clone.model is None and clone.probability([0.7, 0.7, 2.0, 0.0]) > 0.95


def test_legacy_pickled_models_still_load():
    import pickle

    pos, neg = data()
    model = FusionModel(FULL_FEATURES).fit(pos, neg)
    legacy = pickle.dumps({"features": model.features, "model": model.model})
    clone = FusionModel.from_bytes(legacy)
    assert clone.probability([0.7, 0.7, 2.0, 0.0]) == pytest.approx(model.probability([0.7, 0.7, 2.0, 0.0]))
