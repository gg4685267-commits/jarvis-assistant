"""Layer 2 of the voice lock: the structural resonance check (GMM-UBM).

Gautam's brief: "if the acoustic match drops due to a suspected voice shift,
calculate the structural resonance vector to confirm identity." This is that
vector and that check.

Per voiced 25 ms frame (10 ms hop), 44 numbers:
    20 LPC-cepstral coefficients, mean-normalised per utterance (vocal-tract
       filter shape; removing the mean cancels the microphone's colouring)
    their 20 deltas (how the shape moves)
    log F1..F4 from Praat (the resonances themselves)
F0, jitter and shimmer are deliberately absent - a fever moves those.

The model is the textbook speaker-verification GMM-UBM (Reynolds, Quatieri
and Dunn, 2000): a diagonal GMM of many speakers (the UBM, from LibriSpeech),
and Gautam's GMM = the UBM with its means MAP-adapted to his frames. Score =
mean per-frame log-likelihood ratio, his model against the UBM: above zero
means "more like him than like people in general".
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

SAMPLE_RATE = 16000
FRAME = 400
HOP = 160
ORDER = 20
PRE_EMPHASIS = 0.97
FEATURE_DIM = ORDER * 2 + 4


def lpc_frames(frames: np.ndarray, order: int = ORDER) -> np.ndarray:
    """Levinson-Durbin over every frame at once. (n, order+1), a[:, 0] == 1."""
    n, length = frames.shape
    spectrum = np.fft.rfft(frames, n=2 * length, axis=1)
    r = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, : order + 1]
    r[:, 0] = r[:, 0] * (1.0 + 1e-9) + 1e-12  # white-noise correction: never singular
    a = np.zeros((n, order + 1))
    a[:, 0] = 1.0
    error = r[:, 0].copy()
    for i in range(1, order + 1):
        acc = r[:, i] + np.sum(a[:, 1:i] * r[:, i - 1:0:-1], axis=1)
        k = -acc / error
        previous = a[:, 1:i].copy()
        a[:, 1:i] = previous + k[:, None] * previous[:, ::-1]
        a[:, i] = k
        error = error * (1.0 - k ** 2)
    return a


def lpc_to_cepstrum(a: np.ndarray, count: int = ORDER) -> np.ndarray:
    """Cepstrum of the all-pole model 1/A(z): c_m = -a_m - sum (k/m) c_k a_(m-k)."""
    n, width = a.shape
    p = width - 1
    c = np.zeros((n, count + 1))
    for m in range(1, count + 1):
        acc = -a[:, m] if m <= p else np.zeros(n)
        for k in range(max(1, m - p), m):
            acc = acc - (k / m) * c[:, k] * a[:, m - k]
        c[:, m] = acc
    return c[:, 1:]


def _frames(x: np.ndarray) -> np.ndarray:
    if len(x) < FRAME:
        return np.zeros((0, FRAME))
    count = 1 + (len(x) - FRAME) // HOP
    index = np.arange(FRAME)[None, :] + HOP * np.arange(count)[:, None]
    return x[index] * np.hamming(FRAME)[None, :]


def frame_features(audio: Any, sr: int = SAMPLE_RATE) -> np.ndarray:
    """(voiced frames, FEATURE_DIM); empty when there is too little voice."""
    from .stack import ensure_pylib

    ensure_pylib()
    import parselmouth

    from .vocal_profile import formants_at

    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if len(x) < FRAME:
        return np.zeros((0, FEATURE_DIM), np.float32)
    emphasised = np.append(x[0], x[1:] - PRE_EMPHASIS * x[:-1])
    frames = _frames(emphasised)
    cep = lpc_to_cepstrum(lpc_frames(frames))
    delta = np.gradient(cep, axis=0) if len(cep) > 1 else np.zeros_like(cep)

    snd = parselmouth.Sound(x, sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=600.0)
    formant = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5000.0)
    centres = (np.arange(len(frames)) * HOP + FRAME / 2) / sr
    keep, logs = [], []
    for i, t in enumerate(centres):
        f0 = pitch.get_value_at_time(t)
        if not (f0 == f0 and f0 > 0):
            continue
        values = formants_at(formant, t)
        if values is None:
            continue
        keep.append(i)
        logs.append(np.log(values))
    if len(keep) < 3:
        return np.zeros((0, FEATURE_DIM), np.float32)
    rows = np.asarray(keep)
    shape = cep[rows] - cep[rows].mean(axis=0)
    return np.hstack([shape, delta[rows], np.asarray(logs)]).astype(np.float32)


def _log_components(X: np.ndarray, weights: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    precision = 1.0 / variances
    quad = (X ** 2) @ precision.T - 2.0 * X @ (means * precision).T + np.sum(means ** 2 * precision, axis=1)
    log_det = np.sum(np.log(variances), axis=1)
    return -0.5 * (d * np.log(2 * np.pi) + log_det[None, :] + quad) + np.log(weights)[None, :]


def _logsumexp(m: np.ndarray) -> np.ndarray:
    top = m.max(axis=1, keepdims=True)
    return (top + np.log(np.exp(m - top).sum(axis=1, keepdims=True))).reshape(-1)


@dataclass
class StructuralModel:
    weights: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    speaker_means: Optional[np.ndarray] = None

    @classmethod
    def train_ubm(cls, feature_sets: Sequence[np.ndarray], components: int = 64,
                  max_frames: int = 120_000, seed: int = 0) -> "StructuralModel":
        from sklearn.mixture import GaussianMixture

        X = np.vstack([f for f in feature_sets if len(f)]).astype(np.float64)
        rng = np.random.default_rng(seed)
        if len(X) > max_frames:
            X = X[rng.choice(len(X), max_frames, replace=False)]
        components = max(1, min(components, len(X) // 20))
        gmm = GaussianMixture(components, covariance_type="diag", max_iter=200,
                              reg_covar=1e-3, random_state=seed).fit(X)
        return cls(gmm.weights_.astype(np.float64), gmm.means_.astype(np.float64),
                   gmm.covariances_.astype(np.float64))

    @property
    def adapted(self) -> bool:
        return self.speaker_means is not None

    def adapt(self, feature_sets: Sequence[np.ndarray], relevance: float = 16.0) -> "StructuralModel":
        """MAP-adapt the means to one speaker (Reynolds 2000, means only)."""
        X = np.vstack([f for f in feature_sets if len(f)]).astype(np.float64)
        log_comp = _log_components(X, self.weights, self.means, self.variances)
        posterior = np.exp(log_comp - _logsumexp(log_comp)[:, None])
        counts = posterior.sum(axis=0)
        expected = (posterior.T @ X) / np.maximum(counts, 1e-10)[:, None]
        alpha = (counts / (counts + relevance))[:, None]
        return StructuralModel(self.weights, self.means, self.variances,
                               alpha * expected + (1.0 - alpha) * self.means)

    def llr(self, feats: np.ndarray) -> float:
        if not self.adapted:
            raise ValueError("no speaker model: adapt() first")
        if len(feats) == 0:
            return float("nan")
        X = np.asarray(feats, np.float64)
        ubm = _logsumexp(_log_components(X, self.weights, self.means, self.variances))
        spk = _logsumexp(_log_components(X, self.weights, self.speaker_means, self.variances))
        return float(np.mean(spk - ubm))

    def to_bytes(self) -> bytes:
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer, weights=self.weights, means=self.means, variances=self.variances,
            speaker_means=self.speaker_means if self.adapted else np.zeros(0),
        )
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "StructuralModel":
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            speaker = z["speaker_means"]
            return cls(z["weights"], z["means"], z["variances"], speaker if speaker.size else None)
