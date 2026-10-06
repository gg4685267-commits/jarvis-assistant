"""Gautam's voice the way it sounds with a cold - simulated from his own clips.

The lock should know him on a sick day without ever having heard him sick.
So enrollment takes each of his clips and makes ill versions of it:

* hoarse    - cycle-to-cycle jitter (micro time-warp) and shimmer (gain
              wobble), plus breath noise at 2-6 kHz riding on his own
              envelope: inflamed vocal folds;
* congested - the nasal murmur near 250 Hz damped, the 1 kHz region smeared,
              highs rolled off: a blocked nose (hyponasality);
* strained  - flatter spectral tilt, pressed (compressed) phonation, pitch
              up ~7% by PSOLA;
* fatigued  - duller tilt, pitch down ~0.75 semitone, 5% slower;
* cold      - hoarse and congested together.

Pitch and tempo change through Praat's PSOLA ("Change gender" with formant
ratio 1.0), which moves F0 and leaves the resonances where they were.

**The identity guard.** After every variant, F1-F3 are re-measured. A variant
whose formants moved more than 8% no longer sounds like him with a cold - it
sounds like someone else - and is thrown away. Training the lock on it would
teach it to accept a stranger.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("jarvis.voice.augment")

SAMPLE_RATE = 16000
STATES = ("hoarse", "congested", "strained", "fatigued", "cold")
IDENTITY_TOLERANCE = 0.08


# ---- filters (RBJ audio-EQ cookbook biquads) --------------------------------


def _peaking(x: np.ndarray, sr: int, freq: float, gain_db: float, q: float) -> np.ndarray:
    from scipy.signal import lfilter

    a_gain = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a_gain, -2 * np.cos(w0), 1 - alpha * a_gain])
    a = np.array([1 + alpha / a_gain, -2 * np.cos(w0), 1 - alpha / a_gain])
    return lfilter(b / a[0], a / a[0], x)


def _shelf(x: np.ndarray, sr: int, freq: float, gain_db: float, high: bool = True) -> np.ndarray:
    from scipy.signal import lfilter

    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    cosw = np.cos(w0)
    alpha = np.sin(w0) / 2 * np.sqrt(2)  # shelf slope S = 1
    root = 2 * np.sqrt(A) * alpha
    if high:
        b = [A * ((A + 1) + (A - 1) * cosw + root), -2 * A * ((A - 1) + (A + 1) * cosw),
             A * ((A + 1) + (A - 1) * cosw - root)]
        a = [(A + 1) - (A - 1) * cosw + root, 2 * ((A - 1) - (A + 1) * cosw),
             (A + 1) - (A - 1) * cosw - root]
    else:
        b = [A * ((A + 1) - (A - 1) * cosw + root), 2 * A * ((A - 1) - (A + 1) * cosw),
             A * ((A + 1) - (A - 1) * cosw - root)]
        a = [(A + 1) + (A - 1) * cosw + root, -2 * ((A - 1) + (A + 1) * cosw),
             (A + 1) + (A - 1) * cosw - root]
    b, a = np.array(b), np.array(a)
    return lfilter(b / a[0], a / a[0], x)


def _smooth_noise(n: int, sr: int, rate_hz: float, rng) -> np.ndarray:
    """Unit-variance random wobble that changes `rate_hz` times a second."""
    points = max(2, int(n / sr * rate_hz) + 2)
    knots = rng.standard_normal(points)
    return np.interp(np.linspace(0, points - 1, n), np.arange(points), knots)


def _envelope(x: np.ndarray, sr: int) -> np.ndarray:
    width = max(1, int(0.02 * sr))
    return np.sqrt(np.convolve(x ** 2, np.ones(width) / width, mode="same"))


def _band_noise(n: int, sr: int, low: float, high: float, rng) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    sos = butter(4, [low, min(high, sr / 2 - 100)], btype="bandpass", fs=sr, output="sos")
    noise = sosfilt(sos, rng.standard_normal(n))
    return noise / (np.std(noise) + 1e-12)


def _psola(x: np.ndarray, sr: int, pitch_factor: float, duration_factor: float = 1.0) -> np.ndarray:
    """Move pitch and tempo, leave formants (Praat "Change gender", ratio 1.0)."""
    from .stack import ensure_pylib

    ensure_pylib()
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=sr)
    f0 = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600).selected_array["frequency"]
    voiced = f0[f0 > 0]
    if voiced.size == 0:
        return np.asarray(x, dtype=np.float64)
    target = float(np.median(voiced)) * pitch_factor
    out = call(snd, "Change gender", 75, 600, 1.0, target, 1.0, duration_factor)
    return np.asarray(out.values, dtype=np.float64).reshape(-1)


# ---- states -----------------------------------------------------------------


def _hoarse(x, sr, severity, rng, breath=True):
    n = len(x)
    t = np.arange(n) / sr
    warped = np.interp(t + _smooth_noise(n, sr, 150.0, rng) * 0.00015 * severity, t, x)
    wobble = 1.0 + _smooth_noise(n, sr, 120.0, rng) * 0.10 * severity
    snr_db = 20.0 - 10.0 * severity  # breath noise 10-20 dB under the voice
    noise = _band_noise(n, sr, 2000.0, 6000.0, rng) * _envelope(x, sr) * 10 ** (-snr_db / 20)
    return warped * wobble + (noise if breath else 0.0)


def _congested(x, sr, severity, rng, breath=True):
    y = _peaking(x, sr, 250.0, -9.0 * severity, 1.5)
    y = _peaking(y, sr, 1000.0, -3.0 * severity, 2.0)
    return _shelf(y, sr, 3000.0, -5.0 * severity, high=True)


def _strained(x, sr, severity, rng, breath=True):
    y = _shelf(x, sr, 1500.0, 5.0 * severity, high=True)
    y = np.tanh(2.0 * y) / np.tanh(2.0)
    return _psola(y, sr, 1.0 + 0.07 * severity)


def _fatigued(x, sr, severity, rng, breath=True):
    y = _shelf(x, sr, 1500.0, -3.0 * severity, high=True)
    return _psola(y, sr, 2 ** (-0.75 * severity / 12), 1.0 + 0.05 * severity)


def _cold(x, sr, severity, rng, breath=True):
    return _congested(_hoarse(x, sr, severity, rng, breath), sr, severity, rng)


_STATES = {
    "hoarse": _hoarse, "congested": _congested, "strained": _strained,
    "fatigued": _fatigued, "cold": _cold,
}
#: States that add breath noise on top of the voice. Their identity check runs
#: on a "dry twin" - same jitter, same shimmer, no breath (see `variants`).
BREATHY = ("hoarse", "cold")


def simulate(audio: Any, state: str, severity: float = 1.0, rng=None, sr: int = SAMPLE_RATE,
             breath: bool = True) -> np.ndarray:
    """One ill version of `audio`, at the same loudness, inside [-1, 1].

    `breath=False` leaves out the added breath noise of hoarse/cold - the
    identity guard's dry twin.
    """
    if state not in _STATES:
        raise ValueError(f"unknown vocal state {state!r}; known: {', '.join(STATES)}")
    rng = rng or np.random.default_rng(0)
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    y = _STATES[state](x, sr, float(severity), rng, breath)
    level_in = np.sqrt(np.mean(x ** 2)) + 1e-12
    level_out = np.sqrt(np.mean(y ** 2)) + 1e-12
    y = y * (level_in / level_out)
    peak = np.abs(y).max()
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


def identity_kept(base: Optional[Sequence[float]], now: Optional[Sequence[float]],
                  tolerance: float = IDENTITY_TOLERANCE) -> bool:
    """True when F1-F3 each moved by at most `tolerance` (relative)."""
    if base is None or now is None:
        return False
    return all(abs(float(now[i]) - float(base[i])) <= tolerance * float(base[i]) for i in range(3))


def variants(
    clip: Any,
    sr: int = SAMPLE_RATE,
    states: Sequence[str] = STATES,
    severities: Sequence[float] = (0.6, 1.0),
    seed: int = 0,
    guard: bool = True,
) -> List[Tuple[str, np.ndarray]]:
    """Every state x severity, minus the ones the identity guard throws out.

    The guard asks "did the resonances move?". Breath noise is *added* to the
    voice and moves no resonance, but it does throw Praat's formant tracker
    off - on Gautam's real recordings (2026-10-04) every hoarse and cold
    variant was discarded for that measurement error, leaving the lock with no
    hoarse voiceprint at all. So breathy states are judged on a dry twin
    rendered from the same random seed: identical jitter, shimmer and filters,
    no breath. What the twin's formants say is what the resonances did.
    """
    from .vocal_profile import median_formants

    rng = np.random.default_rng(seed)
    base = median_formants(clip, sr) if guard else None
    if guard and base is None:
        return []  # too little voice to know what "him" is; make nothing
    out: List[Tuple[str, np.ndarray]] = []
    for state in states:
        for severity in severities:
            take = int(rng.integers(1 << 31))
            y = simulate(clip, state, severity, rng=np.random.default_rng(take), sr=sr)
            if guard:
                probe = y
                if state in BREATHY:
                    probe = simulate(clip, state, severity, rng=np.random.default_rng(take), sr=sr, breath=False)
                if not identity_kept(base, median_formants(probe, sr)):
                    logger.debug(f"variant {state}@{severity} moved the formants; discarded")
                    continue
            out.append((state, y))
    return out
