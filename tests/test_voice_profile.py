"""Formants, tract length and condition - and the simulated cold that keeps them."""

import numpy as np
import pytest

from jarvis.voice import stack

stack.ensure_pylib()
pytest.importorskip("parselmouth")

from jarvis.voice import augment, vocal_profile  # noqa: E402
from jarvis.voice.augment import STATES, identity_kept, simulate, variants  # noqa: E402
from jarvis.voice.vocal_profile import analyze, condition, median_formants, vocal_tract_length_cm  # noqa: E402
from voice_synth import MALE, SR, vowel  # noqa: E402


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def test_formants_and_pitch_measured_on_known_vowel():
    sig = analyze(vowel())
    assert abs(sig.formants[0] - 700) / 700 < 0.08
    assert abs(sig.formants[1] - 1220) / 1220 < 0.08
    assert abs(sig.f0_median - 120) < 3
    assert sig.voiced_seconds > 1.5


def test_tract_length_from_dispersion():
    assert vocal_tract_length_cm([500, 1500, 2500, 3500]) == pytest.approx(17.5)
    assert vocal_tract_length_cm([500, 400, 300, 200]) == 0.0


def test_lower_formants_measure_as_a_longer_tract():
    long = analyze(vowel())
    short = analyze(vowel(formants=tuple(f * 1.15 for f in MALE)))
    assert long.vtl_cm > short.vtl_cm


def test_too_little_voice_raises():
    with pytest.raises(ValueError):
        analyze(np.zeros(SR, np.float32))


def test_signature_round_trips_through_dict():
    sig = analyze(vowel())
    assert vocal_profile.VocalSignature.from_dict(sig.to_dict()) == sig


def test_hoarse_lowers_harmonicity():
    base = analyze(vowel())
    rough = analyze(simulate(vowel(), "hoarse", 1.0, rng=np.random.default_rng(0)))
    assert rough.hnr_db < base.hnr_db - 2


def test_congested_damps_the_nasal_band():
    base = analyze(vowel())
    blocked = analyze(simulate(vowel(), "congested", 1.0))
    assert blocked.nasal_ratio < base.nasal_ratio


def test_strained_raises_pitch_and_keeps_formants():
    v = vowel()
    y = simulate(v, "strained", 1.0, rng=np.random.default_rng(0))
    assert analyze(y).f0_median > analyze(v).f0_median * 1.04
    assert identity_kept(median_formants(v), median_formants(y))


def test_fatigued_lowers_pitch_and_slows_down():
    v = vowel()
    y = simulate(v, "fatigued", 1.0)
    assert len(y) > len(v) * 1.03
    assert analyze(y).f0_median < analyze(v).f0_median * 0.98


def test_identity_guard_rejects_a_formant_shift():
    from scipy.signal import resample

    v = vowel()
    # Played back 20% faster: every resonance moves up 20% - another person.
    shifted = resample(v, int(len(v) / 1.2)).astype(np.float32)
    assert not identity_kept(median_formants(v), median_formants(shifted))


def test_variants_keep_identity_level_and_range():
    v = vowel(seconds=2.5)
    out = variants(v, seed=0)
    assert out
    assert {state for state, _ in out} <= set(STATES)
    base = median_formants(v)
    for state, y in out:
        if state not in augment.BREATHY:  # breathy ones are judged on their dry twin
            assert identity_kept(base, median_formants(y))
        assert abs(20 * np.log10(rms(y) / rms(v))) < 1.0
        assert np.abs(y).max() <= 1.0
    assert {"hoarse", "cold"} & {state for state, _ in out}


def test_breathy_variants_are_judged_on_their_dry_twin():
    """Breath noise throws Praat's formant tracker off (F2 read 1206 -> 1538 Hz
    here) without moving any resonance; the dry twin shows the truth."""
    v = vowel(seconds=2.5)
    base = median_formants(v)
    dry = simulate(v, "hoarse", 1.0, rng=np.random.default_rng(5), breath=False)
    assert identity_kept(base, median_formants(dry))
    # same seed, with and without breath: identical apart from the added noise
    wet = simulate(v, "hoarse", 1.0, rng=np.random.default_rng(5))
    assert not np.allclose(wet, dry)


def test_unknown_state_is_an_error():
    with pytest.raises(ValueError):
        augment.simulate(vowel(), "zombie")


def test_condition_labels():
    base = analyze(vowel())
    assert condition(base, base) == "normal"
    hoarse = analyze(simulate(vowel(), "hoarse", 1.0, rng=np.random.default_rng(1)))
    assert condition(hoarse, base) == "hoarse"


def test_lpc_roots_tracker_finds_the_formants_without_praat():
    """The brief's LPC-roots idea, done properly: the backup when Praat is gone."""
    from jarvis.voice.vocal_profile import lpc_formant_track, lpc_formants

    v = vowel()
    track = lpc_formant_track(v)
    assert len(track) > 50
    medians = np.median(track, axis=0)
    assert abs(medians[0] - 700) / 700 < 0.10
    assert abs(medians[1] - 1220) / 1220 < 0.10
    assert lpc_formants(np.zeros(400)) is None  # silence: nothing, not nonsense


def test_formant_track_falls_back_to_lpc_when_praat_is_missing(monkeypatch):
    from jarvis.voice import vocal_profile as vp

    def no_praat(audio, sr):
        raise ImportError("parselmouth is gone")

    monkeypatch.setattr(vp, "_sound", no_praat)
    medians = np.median(vp.formant_track(vowel()), axis=0)
    assert abs(medians[0] - 700) / 700 < 0.10
