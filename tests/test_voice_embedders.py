"""The two speaker networks: ECAPA (batched) and WeSpeaker ResNet34 (ONNX)."""

from pathlib import Path

import numpy as np
import pytest

from jarvis.voice import stack
from jarvis.voice.embedders import EcapaEmbedder, WeSpeakerEmbedder
from voice_synth import SR, speaker_clip

ECAPA_DIR = Path(__file__).resolve().parents[1] / "data" / "models" / "spkrec-ecapa"
needs_wespeaker = pytest.mark.skipif(not stack.wespeaker_model().is_file(), reason="WeSpeaker model not on D:")
needs_ecapa = pytest.mark.skipif(not (ECAPA_DIR / "hyperparams.yaml").is_file(), reason="ECAPA model not downloaded")


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_fbank_matches_wespeakers_own_frontend():
    noise = (np.random.default_rng(0).standard_normal(SR) * 0.05).astype(np.float32)
    feats = WeSpeakerEmbedder.features(noise)
    assert feats.shape == (98, 80)  # 1 + (16000 - 400) // 160 frames of 80 mel bins
    assert np.allclose(feats.mean(axis=0), 0.0, atol=1e-3)  # mean-normalised


@needs_wespeaker
def test_wespeaker_embeds_256_deterministically():
    emb = WeSpeakerEmbedder(stack.wespeaker_model())
    clip = speaker_clip()
    a, b = emb.embed(clip), emb.embed(clip)
    assert a.shape == (256,) and np.isfinite(a).all()
    assert cos(a, b) > 0.9999


@needs_wespeaker
def test_wespeaker_likes_a_second_take_more_than_another_speaker():
    emb = WeSpeakerEmbedder(stack.wespeaker_model())
    me = emb.embed(speaker_clip(1.0, 120, seed=0))
    again = emb.embed(speaker_clip(1.0, 120, seed=1))
    other = emb.embed(speaker_clip(1.25, 200, seed=1))
    assert cos(me, again) > cos(me, other)


@needs_ecapa
def test_ecapa_batch_with_padding_matches_single():
    emb = EcapaEmbedder(ECAPA_DIR)
    long_clip, short_clip = speaker_clip(seed=0), speaker_clip(1.2, 180, seed=1)[:SR]
    batch = emb.embed_batch([long_clip, short_clip])
    assert batch.shape == (2, 192)
    assert cos(batch[1], emb.embed(short_clip)) > 0.99
    assert emb.embed_batch([]).shape == (0, 192)
