"""Layer 2: LPC cepstra + formants, GMM-UBM, MAP adaptation, log-likelihood ratio."""

import numpy as np
import pytest
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter

from jarvis.voice import stack

stack.ensure_pylib()
pytest.importorskip("parselmouth")

from jarvis.voice.structural import (  # noqa: E402
    FEATURE_DIM, StructuralModel, frame_features, lpc_frames, lpc_to_cepstrum,
)
from voice_synth import speaker_clip  # noqa: E402


def test_levinson_matches_a_toeplitz_solve():
    rng = np.random.default_rng(0)
    frames = np.stack([lfilter([1], [1, -0.9, 0.4], rng.standard_normal(400)) * np.hamming(400)
                       for _ in range(3)])
    a = lpc_frames(frames, order=8)
    for k, frame in enumerate(frames):
        r = np.correlate(frame, frame, "full")[399:399 + 9]
        np.testing.assert_allclose(a[k, 1:], solve_toeplitz(r[:8], -r[1:9]), rtol=1e-4, atol=1e-6)


def test_cepstrum_of_a_one_pole_filter():
    c = lpc_to_cepstrum(np.array([[1.0, -0.5]]), count=5)
    np.testing.assert_allclose(c[0], [0.5 ** m / m for m in range(1, 6)])


def test_frame_features_on_voice():
    feats = frame_features(speaker_clip())
    assert feats.shape[1] == FEATURE_DIM and len(feats) > 50
    assert np.isfinite(feats).all()


def test_silence_has_no_frames():
    assert frame_features(np.zeros(16000, np.float32)).shape == (0, FEATURE_DIM)


@pytest.fixture(scope="module")
def model():
    others = [frame_features(speaker_clip(scale, f0, seed=s))
              for scale, f0 in [(0.9, 100), (1.1, 140), (1.2, 170), (0.95, 210), (1.05, 110)]
              for s in (0, 1)]
    ubm = StructuralModel.train_ubm(others, components=8, seed=0)
    return ubm.adapt([frame_features(speaker_clip(1.0, 120, seed=s)) for s in (0, 1, 2)])


def test_owner_scores_above_a_stranger(model):
    mine = model.llr(frame_features(speaker_clip(1.0, 120, seed=5)))
    stranger = model.llr(frame_features(speaker_clip(1.25, 190, seed=5)))
    assert mine > 0
    assert mine > stranger


def test_unadapted_model_refuses_to_score():
    ubm = StructuralModel.train_ubm([frame_features(speaker_clip(seed=0))], components=4)
    with pytest.raises(ValueError):
        ubm.llr(frame_features(speaker_clip(seed=1)))


def test_bytes_round_trip(model):
    clone = StructuralModel.from_bytes(model.to_bytes())
    feats = frame_features(speaker_clip(seed=6))
    assert clone.llr(feats) == pytest.approx(model.llr(feats))


def test_empty_features_score_nan(model):
    assert np.isnan(model.llr(np.zeros((0, FEATURE_DIM))))
