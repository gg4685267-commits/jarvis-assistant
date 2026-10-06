"""Synthetic voices with known physics, so the lock's measurements can be checked.

A glottal pulse train (with 5 Hz vibrato, so Praat's pitch tracker behaves as
on a real voice) through five formant resonators. Five, not four: real male
speech has a resonance near 4.5 kHz, and with `max_number_of_formants=5`
Praat invents one if it is missing (measured 2026-10-04).
"""

import numpy as np
from scipy.signal import lfilter

SR = 16000
MALE = (700.0, 1220.0, 2600.0, 3500.0, 4500.0)
VOWELS = {
    "a": (730.0, 1090.0, 2440.0, 3500.0, 4500.0),
    "i": (300.0, 2250.0, 3000.0, 3700.0, 4500.0),
    "u": (320.0, 870.0, 2240.0, 3400.0, 4500.0),
}


def vowel(f0=120.0, formants=MALE, seconds=2.0, vibrato=0.01, seed=0, amp=0.4):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    inst = f0 * (1 + vibrato * np.sin(2 * np.pi * 5 * t))
    phase = np.cumsum(inst / SR)
    pulses = np.diff(np.floor(phase), prepend=0.0)
    x = lfilter([1.0], [1.0, -1.8, 0.81], pulses) + rng.standard_normal(n) * 1e-4
    for i, freq in enumerate(formants):
        bandwidth = 60.0 + 20.0 * i
        r = np.exp(-np.pi * bandwidth / SR)
        theta = 2 * np.pi * freq / SR
        x = lfilter([1 - r], [1.0, -2 * r * np.cos(theta), r * r], x)
    return (x / (np.abs(x).max() + 1e-12) * amp).astype(np.float32)


def speaker_clip(scale=1.0, f0=120.0, seed=0, seconds_per_vowel=0.8):
    """One synthetic 'speaker': three vowels, every formant scaled by `scale`
    (a shorter vocal tract scales all resonances up)."""
    # `seed` also nudges the pitch (±3%), so two takes are not sample-identical.
    take = 1 + 0.01 * (seed % 7 - 3)
    parts = [
        vowel(f0=f0 * (1 + 0.03 * k) * take, formants=tuple(f * scale for f in VOWELS[v]),
              seconds=seconds_per_vowel, seed=seed * 10 + k)
        for k, v in enumerate(("a", "i", "u"))
    ]
    gap = np.zeros(int(0.1 * SR), np.float32)
    return np.concatenate([parts[0], gap, parts[1], gap, parts[2]])
