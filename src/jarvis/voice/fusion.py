"""Turning the lock's scores into one calibrated confidence.

The MATLAB brief weighted "structure" 70% and "cadence" 30% by hand and put a
sigmoid on a raw likelihood. Here the weights are *learned*: the model sees
Gautam's clips (and their simulated-cold variants) against real other
people (LibriSpeech) and synthetic ones (Kokoro), and Platt scaling turns
its margin into a probability. That probability is the confidence the
island shows.

* `fast` - logistic regression on the two embedding scores, so even the
  instant path reports a calibrated confidence for free;
* `full` - an RBF SVM on [ecapa, wespeaker, gmm_llr, vtl_z], for the grey zone.

`threshold_at_far` picks the operating point from held-out impostors: the
smallest probability that lets at most `far` of them through.
"""

from __future__ import annotations

import io
import pickle
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

FAST_FEATURES: Tuple[str, ...] = ("ecapa", "wespeaker")
FULL_FEATURES: Tuple[str, ...] = ("ecapa", "wespeaker", "gmm_llr", "vtl_z")


NPZ_MAGIC = b"PK\x03\x04"  # np.savez writes a zip


def _expit(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # overflow-free logistic


class CompiledFusion:
    """A fitted fusion model as plain numbers, evaluated with numpy alone.

    RBF (the grey-zone SVM), the decision function from Gautam's brief:
        f(x) = sum_i  alpha_i y_i  exp(-gamma ||sv_i - z||^2) + b,   z = (x - mean) / scale
        p    = 1 / (1 + exp(A f + B))        (Platt's sigmoid, fitted by CV)
    Linear (the fast path's logistic regression):
        p    = 1 / (1 + exp(-(w . z + b)))

    Stored as an npz of arrays - no pickled Python objects in the profile,
    so loading it can never run code, and a decision costs microseconds.
    """

    def __init__(self, kind: str, arrays: Dict[str, np.ndarray]) -> None:
        self.kind = kind
        self.arrays = {k: np.asarray(v, np.float64) for k, v in arrays.items()}

    @classmethod
    def from_sklearn(cls, pipeline: Any) -> "CompiledFusion":
        scaler, classifier = pipeline.steps[0][1], pipeline.steps[-1][1]
        base = {"mean": scaler.mean_, "scale": scaler.scale_}
        if hasattr(classifier, "calibrated_classifiers_"):
            calibrated = classifier.calibrated_classifiers_[0]
            svc, sigmoid = calibrated.estimator, calibrated.calibrators[0]
            return cls("rbf", {**base, "support_vectors": svc.support_vectors_,
                               "dual_coef": svc.dual_coef_.reshape(-1),
                               "intercept": np.atleast_1d(svc.intercept_), "gamma": np.atleast_1d(svc._gamma),
                               "a": np.atleast_1d(sigmoid.a_), "b": np.atleast_1d(sigmoid.b_)})
        return cls("linear", {**base, "coef": classifier.coef_.reshape(-1),
                              "intercept": np.atleast_1d(classifier.intercept_)})

    def decision(self, rows: np.ndarray) -> np.ndarray:
        a = self.arrays
        z = (np.asarray(rows, np.float64) - a["mean"]) / a["scale"]
        if self.kind == "linear":
            return z @ a["coef"] + a["intercept"][0]
        sq = ((z[:, None, :] - a["support_vectors"][None, :, :]) ** 2).sum(axis=2)
        return np.exp(-a["gamma"][0] * sq) @ a["dual_coef"] + a["intercept"][0]

    def probabilities(self, rows: np.ndarray) -> np.ndarray:
        f = self.decision(rows)
        if self.kind == "linear":
            return _expit(f)
        return _expit(-(self.arrays["a"][0] * f + self.arrays["b"][0]))

    def to_arrays(self) -> Dict[str, np.ndarray]:
        return {f"m_{k}": v for k, v in self.arrays.items()}


class FusionModel:
    def __init__(self, features: Sequence[str], model: Any = None, compiled: Optional[CompiledFusion] = None) -> None:
        self.features = tuple(features)
        self.model = model
        self.compiled = compiled

    def fit(self, positives: Any, negatives: Any, seed: int = 0) -> "FusionModel":
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        pos = np.asarray(positives, float).reshape(-1, len(self.features))
        neg = np.asarray(negatives, float).reshape(-1, len(self.features))
        X = np.vstack([pos, neg])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        if len(self.features) <= 2:
            classifier = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000)
        else:
            # Platt scaling, the way sklearn >= 1.9 wants it (SVC(probability=True)
            # is deprecated there): one SVM, a sigmoid fitted by 5-fold CV.
            classifier = CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed),
                method="sigmoid", cv=5, ensemble=False,
            )
        self.model = make_pipeline(StandardScaler(), classifier).fit(X, y)
        self.compiled = CompiledFusion.from_sklearn(self.model)
        return self

    def probabilities(self, rows: Any) -> np.ndarray:
        X = np.asarray(rows, float)
        if X.ndim != 2 or X.shape[1] != len(self.features):
            raise ValueError(f"expected rows of {len(self.features)} scores {self.features}")
        if len(X) == 0:
            return np.zeros(0)
        if self.compiled is not None:
            return self.compiled.probabilities(X)
        return self.model.predict_proba(X)[:, 1]

    def probability(self, row: Sequence[float]) -> float:
        return float(self.probabilities(np.asarray(row, float).reshape(1, -1))[0])

    def to_bytes(self) -> bytes:
        """npz of plain arrays (no pickle) - see CompiledFusion."""
        if self.compiled is None and self.model is not None:
            self.compiled = CompiledFusion.from_sklearn(self.model)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, features=np.array(self.features), kind=np.array(self.compiled.kind),
                            **self.compiled.to_arrays())
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "FusionModel":
        if data[:4] == NPZ_MAGIC:
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                arrays = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
                return cls([str(f) for f in z["features"]], compiled=CompiledFusion(str(z["kind"]), arrays))
        # Profiles built before 2026-10-04 23:00 hold a pickled sklearn model -
        # only ever bytes the vault authenticated (AES-GCM); compiled on load.
        raw = pickle.loads(data)
        model = cls(raw["features"], raw["model"])
        model.compiled = CompiledFusion.from_sklearn(model.model)
        return model


def threshold_at_far(impostor_probs: Sequence[float], far: float = 0.002) -> float:
    """Smallest probability letting at most `far` of the impostors through.

    Never below 0.5 (that would accept what the model thinks is more likely
    someone else), and 1.0 - nothing passes - when there is no impostor data
    to set it from: without evidence, the grey zone stays shut.
    """
    p = np.sort(np.asarray(impostor_probs, float))
    if p.size == 0:
        return 1.0
    allowed = int(np.floor(far * p.size))
    threshold = float(p[p.size - allowed - 1]) + 1e-6
    return float(min(max(threshold, 0.5), 1.0))


def rate(probs: Sequence[float], threshold: float) -> float:
    p = np.asarray(probs, float)
    return float(np.mean(p >= threshold)) if p.size else 0.0


def upper95(k: int, n: int) -> float:
    """One-sided 95% upper bound on a rate from k events in n trials (Clopper-Pearson)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(0.95, k + 1, n - k))
