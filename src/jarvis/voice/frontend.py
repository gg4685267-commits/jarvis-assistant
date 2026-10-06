"""Cheap, deterministic clean-up in front of the voice lock - and a slower,
neural one for the places that can afford it.

Two paths, because they have different budgets (measured 2026-10-04):

* `Frontend.clean` - rumble high-pass, 50 Hz mains-hum notches, de-click.
  scipy only, a few ms for 5 s of audio. This is what the lock sees on every
  command. Nothing neural on purpose: a speech enhancer's artefacts are not
  in the speaker models' training data and tend to *lower* verification
  accuracy.
* `denoise_offline` - RNNoise (Xiph), ~77 ms per second of audio on this
  CPU. Used where nobody is waiting: calibration measurements and the song
  clip before its lyrics are transcribed.

A watch tick lasts 1-3 ms; a plosive ("p", "t") rises slower and lasts
10-30 ms. The de-click only rewrites runs of at most `max_click_ms` whose
energy jumps `click_ratio_db` above the local median, so it removes ticks
and keyboard clacks and leaves consonants alone.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import gcd
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("jarvis.voice.frontend")

SAMPLE_RATE = 16000


@dataclass
class FrontendConfig:
    highpass_hz: float = 70.0
    #: India runs its mains at 50 Hz; the hum sits on it and its harmonics.
    mains_hz: float = 50.0
    hum_max_hz: float = 400.0
    notch_q: float = 30.0
    click_block_ms: float = 2.0
    click_context_ms: float = 50.0
    click_ratio_db: float = 12.0
    max_click_ms: float = 4.0


class Frontend:
    """High-pass, hum notches and de-click: the lock path's whole budget."""

    def __init__(self, config: Optional[FrontendConfig] = None, sample_rate: int = SAMPLE_RATE):
        from scipy import signal

        self.config = config or FrontendConfig()
        self.sample_rate = sample_rate
        cfg = self.config
        sections = [signal.butter(4, cfg.highpass_hz, btype="highpass", fs=sample_rate, output="sos")]
        hum = cfg.mains_hz
        while hum <= cfg.hum_max_hz and hum < sample_rate / 2:
            b, a = signal.iirnotch(hum, cfg.notch_q, fs=sample_rate)
            sections.append(signal.tf2sos(b, a))
            hum += cfg.mains_hz
        self._sos = np.vstack(sections)

    def clean(self, audio: Any) -> np.ndarray:
        from scipy import signal

        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        filtered = signal.sosfilt(self._sos, x).astype(np.float32)
        return self.declick(filtered)

    def declick(self, x: np.ndarray) -> np.ndarray:
        from scipy.ndimage import median_filter

        cfg = self.config
        block = max(1, int(self.sample_rate * cfg.click_block_ms / 1000))
        count = len(x) // block
        if count < 3:
            return x
        energy = (x[: count * block].reshape(count, block) ** 2).mean(axis=1) + 1e-12
        context = max(3, int(cfg.click_context_ms / cfg.click_block_ms)) | 1
        local = median_filter(energy, size=context, mode="nearest")
        flagged = energy > local * (10 ** (cfg.click_ratio_db / 10))
        longest = max(1, int(cfg.max_click_ms / cfg.click_block_ms))

        out = x.copy()
        i = 0
        while i < count:
            if not flagged[i]:
                i += 1
                continue
            j = i
            while j < count and flagged[j]:
                j += 1
            # Short and loud: a tick. Long and loud: a consonant or a word - keep.
            if j - i <= longest:
                start, end = i * block, min(len(x), j * block)
                left = float(out[start - 1]) if start > 0 else 0.0
                right = float(x[end]) if end < len(x) else 0.0
                out[start:end] = np.linspace(left, right, end - start, dtype=np.float32)
            i = j
        return out


class SpectralGate:
    """Spectral subtraction (Boll 1979, with Berouti's over-subtraction).

    The brief's "phase-aware spectral floor", done properly: Hann-windowed
    STFT with 50% overlap-add (their sketch had no window, so every frame
    edge clicked), the noisy phase kept, magnitude reduced by alpha x the
    noise estimate but never below beta x itself (the floor that prevents
    "musical noise"). Noise comes from calibration's measured silence when
    given, else from the quietest 10% of frames.

    NOT on the lock path, by measurement (2026-10-04, Gautam's real lock, 11
    of his clips, 28 held-out strangers, noise added):

        condition     plain front-end      with this gate
        clean         him 100%             him 100%
        fan 5 dB      him 100% (0.98)      him 100% (0.94)
        babble 10 dB  him 100%             him  82%   <- worse
        babble 5 dB   him  82%             him  73%   <- worse
        strangers accepted: 0% in every row, both ways

    The speaker networks never saw denoised audio in training, so cleaning
    removes the very cues they rely on. Kept for offline uses only.
    """

    def __init__(self, frame: int = 512, alpha: float = 2.0, beta: float = 0.05,
                 noise_profile: Any = None) -> None:
        self.frame = frame
        self.hop = frame // 2
        self.alpha = alpha
        self.beta = beta
        self.window = np.hanning(frame + 1)[:-1]  # periodic Hann: overlap-adds to 1
        self.noise_mag: Optional[np.ndarray] = None
        if noise_profile is not None and len(noise_profile) >= frame:
            self.noise_mag = np.mean(np.abs(self._stft(np.asarray(noise_profile, np.float64))), axis=0)

    def _stft(self, x: np.ndarray) -> np.ndarray:
        count = 1 + (len(x) - self.frame) // self.hop
        idx = np.arange(self.frame)[None, :] + self.hop * np.arange(count)[:, None]
        return np.fft.rfft(x[idx] * self.window, axis=1)

    def apply(self, audio: Any) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        n = len(x)
        if n < self.frame:
            return x.astype(np.float32)
        pad = self.frame - (n - self.frame) % self.hop if (n - self.frame) % self.hop else 0
        x = np.r_[x, np.zeros(pad)]
        spec = self._stft(x)
        mag, phase = np.abs(spec), np.angle(spec)
        noise = self.noise_mag
        if noise is None:
            energy = mag.sum(axis=1)
            quiet = mag[energy <= np.percentile(energy, 10)]
            noise = quiet.mean(axis=0) if len(quiet) else np.zeros(mag.shape[1])
        clean = np.maximum(mag - self.alpha * noise, self.beta * mag)
        frames = np.fft.irfft(clean * np.exp(1j * phase), n=self.frame, axis=1)
        out = np.zeros(len(x))
        for i, f in enumerate(frames):
            out[i * self.hop: i * self.hop + self.frame] += f
        return out[:n].astype(np.float32)


def denoise_offline(
    audio: Any, sample_rate: int = SAMPLE_RATE, noise_profile: Any = None
) -> np.ndarray:
    """RNNoise, else spectral gating, else the clip unchanged. Same length out."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    try:
        return _rnnoise(x, sample_rate)
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"RNNoise failed, trying spectral gating: {e}")
    try:
        from .stack import ensure_pylib

        ensure_pylib()
        import noisereduce

        kwargs = {"y": x, "sr": sample_rate, "stationary": True}
        if noise_profile is not None and len(noise_profile):
            kwargs["y_noise"] = np.asarray(noise_profile, dtype=np.float32)
        return np.asarray(noisereduce.reduce_noise(**kwargs), dtype=np.float32)[: len(x)]
    except Exception as e:
        logger.warning(f"no denoiser available, clip left as is: {e}")
        return x


def _rnnoise(x: np.ndarray, sample_rate: int) -> np.ndarray:
    """RNNoise runs at 48 kHz on int16-scale samples (measured: float input
    is treated as near-silence)."""
    from .stack import ensure_pylib

    ensure_pylib()
    from pyrnnoise import RNNoise
    from scipy.signal import resample_poly

    g = gcd(48000, sample_rate)
    up, down = 48000 // g, sample_rate // g
    high = resample_poly(x, up, down)
    pcm = (np.clip(high, -1.0, 1.0) * 32767).astype(np.int16)
    model = RNNoise(48000)
    frames = [np.asarray(frame).reshape(-1) for _, frame in model.denoise_chunk(pcm, partial=True)]
    if not frames:
        return x
    y = np.concatenate(frames).astype(np.float32)[: len(high)] / 32768.0
    return resample_poly(y, down, up).astype(np.float32)[: len(x)]
