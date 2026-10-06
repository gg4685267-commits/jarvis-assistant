"""Is he singing? Told apart from talking by what the pitch does.

Speech glides: pitch slides through every syllable and the voice keeps
stopping. Singing - and humming - *holds*: notes sit within ~50 cents for
150 ms or more, then step. So from Praat's pitch track this measures

* voiced ratio - how much of the clip has a pitch at all
* held ratio   - share of voiced frames inside a held note
* range        - melodic range in semitones (5th-95th percentile)
* glide        - median pitch change per 10 ms frame, in cents

and folds them into one score in [0, 1]. Calibration fits the threshold
between his speech and his singing (voice/calibrate.py, step "singing").

`SingingDetector` accumulates: one sung line is not a song. It fires when
`need_seconds` of singing land inside `window_seconds`, and hands back the
sung audio (at most `max_clip_seconds`) for recognition.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 16000
HOLD_CENTS = 50.0
HOLD_FRAMES = 15  # 150 ms at 10 ms per frame
DEFAULT_THRESHOLD = 0.5


@dataclass
class SingingFeatures:
    seconds: float
    voiced_ratio: float
    held_ratio: float
    range_st: float
    glide_cents: float


def pitch_cents(audio: Any, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Pitch every 10 ms in cents above 55 Hz; NaN where unvoiced."""
    from ..voice.stack import ensure_pylib

    ensure_pylib()
    import parselmouth

    snd = parselmouth.Sound(np.asarray(audio, dtype=np.float64).reshape(-1), sampling_frequency=sr)
    f0 = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=1000.0).selected_array["frequency"]
    cents = np.full(f0.shape, np.nan)
    voiced = f0 > 0
    cents[voiced] = 1200.0 * np.log2(f0[voiced] / 55.0)
    return cents


def held_mask(cents: np.ndarray) -> np.ndarray:
    """True inside runs of >= HOLD_FRAMES voiced frames within HOLD_CENTS of the run's first."""
    held = np.zeros(len(cents), dtype=bool)
    n = len(cents)
    i = 0
    while i < n:
        if np.isnan(cents[i]):
            i += 1
            continue
        anchor, j = cents[i], i
        while j < n and not np.isnan(cents[j]) and abs(cents[j] - anchor) <= HOLD_CENTS:
            j += 1
        if j - i >= HOLD_FRAMES:
            held[i:j] = True
            i = j
        else:
            i += 1
    return held


def features(audio: Any, sr: int = SAMPLE_RATE) -> SingingFeatures:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    seconds = len(x) / sr
    if seconds < 0.3:
        return SingingFeatures(seconds, 0.0, 0.0, 0.0, 0.0)
    cents = pitch_cents(x, sr)
    voiced = ~np.isnan(cents)
    voiced_ratio = float(voiced.mean()) if len(cents) else 0.0
    if voiced.sum() < 5:
        return SingingFeatures(seconds, voiced_ratio, 0.0, 0.0, 0.0)
    held_ratio = float(held_mask(cents).sum() / voiced.sum())
    values = cents[voiced]
    range_st = float((np.percentile(values, 95) - np.percentile(values, 5)) / 100.0)
    steps = np.abs(np.diff(cents))
    steps = steps[~np.isnan(steps)]
    glide = float(np.median(steps)) if steps.size else 0.0
    return SingingFeatures(seconds, voiced_ratio, held_ratio, range_st, glide)


def score(f: SingingFeatures) -> float:
    """0 = plainly talking, 1 = plainly singing or humming."""
    if f.seconds < 0.3 or f.voiced_ratio == 0:
        return 0.0
    # Held notes carry it. Range barely counts: a spoken sentence also
    # covers 5-12 semitones, so range alone mistook speech for song.
    z = (8.0 * (f.held_ratio - 0.4) + 1.5 * (f.voiced_ratio - 0.5)
         - 0.08 * (f.glide_cents - 8.0) + 0.05 * (min(f.range_st, 12.0) - 3.0))
    return 1.0 / (1.0 + math.exp(-z))


class SingingDetector:
    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        need_seconds: float = 8.0,
        window_seconds: float = 20.0,
        max_clip_seconds: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
        sample_rate: int = SAMPLE_RATE,
        scorer: Optional[Callable[[np.ndarray], float]] = None,
    ) -> None:
        self.threshold = threshold
        self.need_seconds = need_seconds
        self.window_seconds = window_seconds
        self.max_clip_seconds = max_clip_seconds
        self.clock = clock
        self.sample_rate = sample_rate
        self.scorer = scorer or (lambda audio: score(features(audio, sample_rate)))
        self.last_score = 0.0
        self._segments: List[Tuple[float, np.ndarray]] = []

    def reset(self) -> None:
        self._segments.clear()

    def offer(self, audio: Any) -> Optional[np.ndarray]:
        """Add one utterance; the accumulated sung audio once there is enough."""
        now = self.clock()
        self._segments = [(t, a) for t, a in self._segments if now - t <= self.window_seconds]
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        self.last_score = self.scorer(x)
        if self.last_score < self.threshold:
            return None
        self._segments.append((now, x))
        total = sum(len(a) for _, a in self._segments) / self.sample_rate
        if total < self.need_seconds:
            return None
        clip = np.concatenate([a for _, a in self._segments])[-int(self.max_clip_seconds * self.sample_rate):]
        self._segments.clear()
        return clip
