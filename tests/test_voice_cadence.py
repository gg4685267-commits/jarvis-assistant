"""How he says "Jarvis": locate the word, MFCC trajectories, DTW."""

import math

import numpy as np
import pytest

from jarvis.voice import stack

stack.ensure_pylib()
pytest.importorskip("librosa")

from jarvis.voice.cadence import (  # noqa: E402
    WakeTemplates, cut, dtw_cost, locate_wake_word, mfcc_frames, trim_silence,
)
from voice_synth import SR, speaker_clip, vowel  # noqa: E402


def test_locates_jarvis_and_its_misspellings():
    words = [("Hey", 0.0, 0.2), ("Jervis,", 0.25, 0.7), ("open", 0.8, 1.0)]
    assert locate_wake_word(words) == pytest.approx((0.20, 0.75))
    assert locate_wake_word([("open", 0.0, 1.0)]) is None


def test_cut_clamps_to_the_audio():
    x = np.arange(SR, dtype=np.float32)
    assert len(cut(x, (0.5, 2.0))) == SR // 2


def test_trim_silence_keeps_the_word():
    word = vowel(seconds=0.4)
    padded = np.concatenate([np.zeros(SR // 2, np.float32), word, np.zeros(SR // 2, np.float32)])
    assert abs(len(trim_silence(padded)) - len(word)) < 0.05 * SR


def test_mfcc_frames_shape():
    feats = mfcc_frames(vowel(seconds=0.6))
    assert feats.shape[1] == 39 and len(feats) > 50


def test_a_slower_take_costs_less_than_another_voice():
    word = mfcc_frames(speaker_clip(1.0, 120, seed=0, seconds_per_vowel=0.25))
    slower = mfcc_frames(speaker_clip(1.0, 120, seed=1, seconds_per_vowel=0.35))
    other = mfcc_frames(speaker_clip(1.3, 200, seed=1, seconds_per_vowel=0.25))
    assert dtw_cost(word, slower) < dtw_cost(word, other)


def test_threshold_fit_and_round_trip():
    templates = WakeTemplates([mfcc_frames(speaker_clip(seed=s, seconds_per_vowel=0.25)) for s in range(3)])
    threshold, leak = WakeTemplates.fit_threshold([1.0, 1.2, 1.1], [3.0, 2.5, 4.0])
    assert threshold == pytest.approx(1.2 * 1.15) and leak == 0.0
    templates.threshold = threshold
    clone = WakeTemplates.from_bytes(templates.to_bytes())
    assert clone.threshold == pytest.approx(threshold) and len(clone.templates) == 3


def test_dtw_that_cannot_separate_is_disabled():
    threshold, leak = WakeTemplates.fit_threshold([3.0, 3.1], [1.0, 1.5, 2.0])
    assert math.isinf(threshold) and leak == 1.0
