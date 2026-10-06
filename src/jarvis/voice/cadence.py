"""The behavioural layer: how he says "Jarvis".

Gautam's MATLAB brief compared "how you stretch vowels and accent words" by
DTW - but on free-form commands that compares different words. Every voice
command starts with the same word, though, so here DTW compares like with
like: his MFCC trajectory for "Jarvis" against his enrolled ones.

The word is found with Whisper's word timestamps. Features are 13 MFCCs +
deltas + delta-deltas (librosa), mean-normalised. Alignment is exact DTW
(librosa's numba implementation - fast enough for a 0.5 s word against a few
dozen templates); FastDTW takes over for long sequences, where exact DTW's
quadratic cost would show.
"""

from __future__ import annotations

import difflib
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 16000
WAKE_SPELLINGS = ("jarvis", "jervis", "javis", "jarvys")
#: Past this many frames per side, exact DTW is quadratic; FastDTW is linear.
FASTDTW_FRAMES = 400

Word = Tuple[str, float, float]


def locate_wake_word(words: Sequence[Word], pad_s: float = 0.05) -> Optional[Tuple[float, float]]:
    for text, start, end in words:
        token = re.sub(r"[^a-z]", "", str(text).lower())
        if not token:
            continue
        if max(difflib.SequenceMatcher(None, token, s).ratio() for s in WAKE_SPELLINGS) >= 0.75:
            return max(0.0, float(start) - pad_s), float(end) + pad_s
    return None


def cut(audio: Any, span: Tuple[float, float], sr: int = SAMPLE_RATE) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    start = max(0, int(span[0] * sr))
    end = min(len(x), int(span[1] * sr))
    return x[start:end]


def trim_silence(audio: Any, sr: int = SAMPLE_RATE, ratio: float = 0.1) -> np.ndarray:
    """Drop leading/trailing frames quieter than `ratio` of the loudest."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    hop = int(0.01 * sr)
    count = len(x) // hop
    if count == 0:
        return x
    energy = np.sqrt((x[: count * hop].reshape(count, hop) ** 2).mean(axis=1))
    loud = np.nonzero(energy >= energy.max() * ratio)[0]
    if loud.size == 0:
        return x
    return x[loud[0] * hop: (loud[-1] + 1) * hop]


def mfcc_frames(audio: Any, sr: int = SAMPLE_RATE) -> np.ndarray:
    from .stack import ensure_pylib

    ensure_pylib()
    import librosa

    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=400, hop_length=160, n_mels=40)
    m = m - m.mean(axis=1, keepdims=True)
    frames = m.shape[1]
    width = min(9, frames if frames % 2 else frames - 1)
    if width < 3:
        zeros = np.zeros_like(m)
        return np.vstack([m, zeros, zeros]).T.astype(np.float32)
    d1 = librosa.feature.delta(m, width=width)
    d2 = librosa.feature.delta(m, order=2, width=width)
    return np.vstack([m, d1, d2]).T.astype(np.float32)


def dtw_cost(a: np.ndarray, b: np.ndarray) -> float:
    """Path distance per aligned step; lower is more alike."""
    from .stack import ensure_pylib

    ensure_pylib()
    if max(len(a), len(b)) > FASTDTW_FRAMES:
        from fastdtw import fastdtw

        distance, path = fastdtw(a, b, dist=2)
        return float(distance) / max(1, len(path))
    import librosa

    D, path = librosa.sequence.dtw(X=np.asarray(a).T, Y=np.asarray(b).T, metric="euclidean")
    return float(D[-1, -1]) / max(1, len(path))


@dataclass
class WakeTemplates:
    templates: List[np.ndarray] = field(default_factory=list)
    threshold: float = math.inf

    def best_cost(self, feats: np.ndarray) -> float:
        if not self.templates or len(feats) == 0:
            return math.inf
        return min(dtw_cost(feats, t) for t in self.templates)

    def accepts(self, feats: np.ndarray) -> bool:
        return self.best_cost(feats) <= self.threshold

    @staticmethod
    def fit_threshold(owner_costs: Sequence[float], impostor_costs: Sequence[float],
                      margin: float = 1.15) -> Tuple[float, float]:
        """(threshold, share of impostors under it). A DTW that would let more
        than half the impostors through tells nothing - disabled (inf)."""
        if not owner_costs:
            return math.inf, 1.0
        threshold = max(owner_costs) * margin
        leak = (sum(1 for c in impostor_costs if c <= threshold) / len(impostor_costs)) if impostor_costs else 0.0
        if leak > 0.5:
            return math.inf, leak
        return threshold, leak

    def to_bytes(self) -> bytes:
        buffer = io.BytesIO()
        arrays = {f"t{i}": t for i, t in enumerate(self.templates)}
        np.savez_compressed(buffer, threshold=np.array([self.threshold]), **arrays)
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "WakeTemplates":
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            count = len([k for k in z.files if re.fullmatch(r"t\d+", k)])
            return cls([z[f"t{i}"] for i in range(count)], float(z["threshold"][0]))
