"""What his voice is made of: formants, vocal-tract length, and condition.

Praat (via parselmouth) does the measuring - Burg formants, autocorrelation
pitch, jitter, shimmer, harmonicity. 3 s of audio costs ~24 ms here.

Two kinds of number come out, used very differently:

* **Identity** - median F1-F4 over voiced frames, their spread, and the
  vocal-tract length implied by formant dispersion. These move little when
  he is ill. They feed the structural layer and the augmentation guard.
* **Condition** - F0, jitter, shimmer, HNR, nasal ratio. These are exactly
  what a cold changes, so they are *never* identity evidence (both of
  Gautam's briefs asked for that). They only label how he sounds today.

Formants are not "immutable bone": F1 and F2 move with every vowel. What is
stable per speaker is their long-term distribution and the tract length
(carried mostly by the F3/F4 spacing). That is what is measured here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 16000
SPEED_OF_SOUND_CM_S = 35000.0
#: Praat's standard ceiling for an adult male voice.
MAX_FORMANT_HZ = 5000.0
#: 600 Hz covers singing as well as speech.
PITCH_FLOOR, PITCH_CEILING = 75.0, 600.0
#: A "formant" wider than this is Praat fitting noise or inventing one to fill
#: its quota of five - skipped, and the next real one takes its place.
#: (Measured: a spurious F1 at 631 Hz came with a 1126 Hz bandwidth; a hoarse
#: voice's real F2 at 1433 Hz with 1071 Hz.)
MAX_BANDWIDTH_HZ = 1100.0
MIN_FRAMES = 5


def available() -> bool:
    from .stack import ensure_pylib

    ensure_pylib()
    import importlib.util

    return importlib.util.find_spec("parselmouth") is not None


@dataclass
class VocalSignature:
    formants: Tuple[float, float, float, float]
    formant_iqr: Tuple[float, float, float, float]
    vtl_cm: float
    f0_median: float
    f0_range_st: float
    jitter: float
    shimmer: float
    hnr_db: float
    nasal_ratio: float
    voiced_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VocalSignature":
        values = dict(data)
        values["formants"] = tuple(float(v) for v in data["formants"])
        values["formant_iqr"] = tuple(float(v) for v in data["formant_iqr"])
        for key in ("vtl_cm", "f0_median", "f0_range_st", "jitter", "shimmer",
                    "hnr_db", "nasal_ratio", "voiced_seconds"):
            values[key] = float(data[key])
        return cls(**values)


def _sound(audio: Any, sr: int):
    from .stack import ensure_pylib

    ensure_pylib()
    import parselmouth

    return parselmouth.Sound(np.asarray(audio, dtype=np.float64).reshape(-1), sampling_frequency=sr)


def _voiced(snd) -> Tuple[np.ndarray, np.ndarray]:
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    f0 = pitch.selected_array["frequency"]
    times = np.asarray(pitch.xs())
    return times[f0 > 0], f0[f0 > 0]


def lpc_formants(frame: Any, sr: int = SAMPLE_RATE, order: Optional[int] = None) -> Optional[np.ndarray]:
    """F1-F4 of one frame from the roots of its LPC polynomial - no Praat needed.

    The vocal tract is an all-pole filter; each complex pole pair is one
    resonance: frequency = angle x fs / 2pi, bandwidth = -ln|z| x fs / pi.
    Done properly (the brief's sketch skipped all three): pre-emphasis so the
    high formants are not drowned by the -12 dB/oct glottal slope, a Hamming
    window, and only poles narrow enough to be resonances. Order 2 + fs/1000
    (18 at 16 kHz): two poles per kHz of bandwidth plus two for the source.
    """
    from scipy.linalg import solve_toeplitz

    x = np.asarray(frame, dtype=np.float64).reshape(-1)
    if x.size < 64:
        return None
    order = order or 2 + sr // 1000
    x = np.append(x[0], x[1:] - 0.97 * x[:-1]) * np.hamming(x.size)
    r = np.correlate(x, x, mode="full")[x.size - 1: x.size + order]
    if r[0] <= 1e-12:
        return None
    try:
        a = solve_toeplitz((r[:-1], r[:-1]), r[1:])
    except np.linalg.LinAlgError:
        return None
    roots = np.roots(np.r_[1.0, -a])
    roots = roots[np.imag(roots) > 0]
    freqs = np.angle(roots) * sr / (2 * np.pi)
    bandwidths = -np.log(np.abs(roots)) * sr / np.pi
    keep = (freqs > 90) & (freqs < sr / 2 - 50) & (bandwidths < MAX_BANDWIDTH_HZ)
    found = np.sort(freqs[keep])
    return found[:4] if found.size >= 4 else None


def lpc_formant_track(audio: Any, sr: int = SAMPLE_RATE) -> np.ndarray:
    """(n, 4) formants on voiced-looking frames (energy and low zero-crossing
    rate stand in for Praat's pitch tracker). The fallback when Praat is gone."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    size, hop = int(0.025 * sr), int(0.010 * sr)
    if x.size < size:
        return np.zeros((0, 4))
    starts = range(0, x.size - size + 1, hop)
    energy = np.array([np.sqrt(np.mean(x[s:s + size] ** 2)) for s in starts])
    zcr = np.array([np.mean(np.abs(np.diff(np.sign(x[s:s + size]))) > 0) for s in starts])
    voiced = (energy > 0.1 * energy.max()) & (zcr < 0.25) if energy.size else np.zeros(0, bool)
    rows = [lpc_formants(x[s:s + size], sr) for s, v in zip(starts, voiced) if v]
    return np.asarray([r for r in rows if r is not None], np.float64).reshape(-1, 4)


def formants_at(formant, t: float) -> Optional[List[float]]:
    """F1-F4 at time `t` from a Praat Formant object, skipping spurious ones.

    Praat fits exactly `max_number_of_formants` per frame; when the voice has
    fewer resonances under the ceiling it invents a broad one, which would
    shift every formant after it by one. Broad and undefined entries are
    dropped and the first four real ones kept.
    """
    out: List[float] = []
    for i in range(1, 6):
        value = formant.get_value_at_time(i, t)
        if not (value == value) or value <= 0:
            continue
        bandwidth = formant.get_bandwidth_at_time(i, t)
        if not (bandwidth == bandwidth) or bandwidth > MAX_BANDWIDTH_HZ:
            continue
        out.append(float(value))
        if len(out) == 4:
            return out
    return None


def _formants_at(snd, times: Sequence[float]) -> np.ndarray:
    formant = snd.to_formant_burg(
        time_step=0.01, max_number_of_formants=5, maximum_formant=MAX_FORMANT_HZ
    )
    rows = [values for values in (formants_at(formant, t) for t in times) if values is not None]
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


def formant_track(audio: Any, sr: int = SAMPLE_RATE) -> np.ndarray:
    """F1-F4 on every voiced frame with credible bandwidths, shape (n, 4).

    Praat when it is there; the LPC-roots tracker when it is not (an import
    or a crash), so the identity guard and structure never go dark.
    """
    try:
        snd = _sound(audio, sr)
        times, _ = _voiced(snd)
        return _formants_at(snd, times)
    except ImportError:
        return lpc_formant_track(audio, sr)


def median_formants(audio: Any, sr: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    track = formant_track(audio, sr)
    if len(track) < MIN_FRAMES:
        return None
    return np.median(track, axis=0)


def vocal_tract_length_cm(formants: Sequence[float]) -> float:
    """Tract length from formant dispersion: VTL = c / (2 * mean spacing).

    0.0 when the formants are not ascending (nothing credible to measure).
    """
    f = [float(v) for v in list(formants)[:4]]
    if len(f) < 4 or f[3] <= f[0]:
        return 0.0
    dispersion = (f[3] - f[0]) / 3.0
    return SPEED_OF_SOUND_CM_S / (2.0 * dispersion)


def nasal_ratio(audio: Any, sr: int, times: Sequence[float]) -> float:
    """Energy at 200-300 Hz (the nasal murmur) over 300-2500 Hz, on voiced frames."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    width = int(0.04 * sr)
    window = np.hanning(width)
    freqs = np.fft.rfftfreq(width, 1.0 / sr)
    low = (freqs >= 200) & (freqs < 300)
    mid = (freqs >= 300) & (freqs < 2500)
    num = den = 0.0
    for t in times:
        start = int(t * sr) - width // 2
        if start < 0 or start + width > len(x):
            continue
        spectrum = np.abs(np.fft.rfft(x[start:start + width] * window)) ** 2
        num += float(spectrum[low].sum())
        den += float(spectrum[mid].sum())
    return num / den if den > 0 else 0.0


def _finite(value: float, fallback: float = 0.0) -> float:
    return float(value) if value == value and math.isfinite(value) else fallback


def analyze(audio: Any, sr: int = SAMPLE_RATE) -> VocalSignature:
    from parselmouth.praat import call

    snd = _sound(audio, sr)
    times, f0 = _voiced(snd)
    track = _formants_at(snd, times)
    if len(track) < MIN_FRAMES:
        raise ValueError("too little voiced speech to measure")
    medians = np.median(track, axis=0)
    iqr = np.percentile(track, 75, axis=0) - np.percentile(track, 25, axis=0)

    points = call(snd, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEILING)
    jitter = call(points, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call([snd, points], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    harmonicity = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=PITCH_FLOOR)
    hnr_values = harmonicity.values[harmonicity.values > -200]

    return VocalSignature(
        formants=tuple(float(v) for v in medians),
        formant_iqr=tuple(float(v) for v in iqr),
        vtl_cm=vocal_tract_length_cm(medians),
        f0_median=float(np.median(f0)),
        f0_range_st=float(12.0 * np.log2(np.percentile(f0, 95) / max(np.percentile(f0, 5), 1e-6))),
        jitter=_finite(jitter),
        shimmer=_finite(shimmer),
        hnr_db=float(hnr_values.mean()) if hnr_values.size else 0.0,
        nasal_ratio=nasal_ratio(audio, sr, times),
        voiced_seconds=len(times) * 0.01,
    )


def condition(today: VocalSignature, baseline: VocalSignature) -> str:
    """'normal', 'hoarse', 'congested' or 'strained' - a label, never evidence."""
    if today.hnr_db < baseline.hnr_db - 4 or (baseline.jitter and today.jitter > baseline.jitter * 1.8):
        return "hoarse"
    if baseline.nasal_ratio > 0 and today.nasal_ratio < baseline.nasal_ratio * 0.6:
        return "congested"
    if today.f0_median > baseline.f0_median * 1.12:
        return "strained"
    return "normal"
