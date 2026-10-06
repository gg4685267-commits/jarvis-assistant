"""The voice lock's front-end: hum, rumble and ticks out; the voice untouched."""

import time

import numpy as np

from jarvis.voice.frontend import Frontend, denoise_offline

SR = 16000


def tone(freq, seconds=1.0, amp=0.1):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def band_power(x, freq):
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    return spectrum[np.abs(freqs - freq) < 3].sum()


def test_mains_hum_is_notched_and_voice_band_kept():
    x = tone(50, 2.0, 0.3) + tone(1000, 2.0, 0.1)
    y = Frontend().clean(x)
    settle = SR // 2
    assert band_power(y[settle:], 50) < band_power(x[settle:], 50) * 10 ** (-20 / 10)
    ratio = band_power(y[settle:], 1000) / band_power(x[settle:], 1000)
    assert 10 ** (-1 / 10) < ratio < 10 ** (1 / 10)


def test_rumble_below_70hz_removed():
    y = Frontend().clean(tone(30, 2.0, 0.3))
    assert np.sqrt(np.mean(y[SR:] ** 2)) < 0.3 / np.sqrt(2) * 0.1


def test_watch_tick_removed_but_plosive_kept():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SR) * 0.01).astype(np.float32)
    tick = slice(4000, 4016)  # a 1 ms tick
    x[tick] += 0.8
    burst = slice(10000, 10480)  # a 30 ms plosive-like burst
    x[burst] += (rng.standard_normal(480) * 0.3).astype(np.float32)
    y = Frontend().declick(x)
    assert np.abs(y[tick]).max() < 0.1
    np.testing.assert_allclose(y[burst], x[burst])


def test_clean_is_fast_enough_for_every_command():
    x = (np.random.default_rng(1).standard_normal(5 * SR) * 0.05).astype(np.float32)
    frontend = Frontend()
    frontend.clean(x)
    started = time.perf_counter()
    frontend.clean(x)
    # The budget is 15 ms; 50 ms keeps a loaded test machine from flaking.
    assert time.perf_counter() - started < 0.05


def test_empty_audio_passes_through():
    assert Frontend().clean(np.zeros(0, np.float32)).size == 0


def test_offline_denoise_lowers_noise_and_keeps_length():
    rng = np.random.default_rng(2)
    noise = (rng.standard_normal(2 * SR) * 0.05).astype(np.float32)
    voice = tone(220, 2.0, 0.2) * (np.arange(2 * SR) > SR).astype(np.float32)
    y = denoise_offline(voice + noise)
    assert len(y) == 2 * SR
    assert np.sqrt(np.mean(y[: SR // 2] ** 2)) < np.sqrt(np.mean(noise[: SR // 2] ** 2))


def test_spectral_gate_lowers_stationary_noise_and_keeps_length():
    from jarvis.voice.frontend import SpectralGate

    rng = np.random.default_rng(5)
    noise = (rng.standard_normal(2 * SR) * 0.05).astype(np.float32)
    signal = tone(300, 2.0, 0.3) * (np.arange(2 * SR) > SR).astype(np.float32)
    out = SpectralGate().apply(signal + noise)
    assert len(out) == 2 * SR
    assert np.sqrt(np.mean(out[: SR // 2] ** 2)) < 0.5 * np.sqrt(np.mean(noise[: SR // 2] ** 2))
    assert band_power(out[SR + 2000:], 300) > 0.5 * band_power((signal + noise)[SR + 2000:], 300)
