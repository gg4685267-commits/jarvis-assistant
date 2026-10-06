"""Fail-closed, proven: break the voice lock every way we can think of - it must refuse.

From Gautam's brief: "verify that any unhandled exception, missing data path,
or file alteration instantly resets the system to a locked state". Each test
starts from a lock that accepts his voice, breaks one thing, and asserts the
very same voice is now refused. (Refused - not "JARVIS killed": the face
fallback still runs after a refusal, so a broken lock never locks him out.)
"""

import json
import math

import numpy as np
import pytest

from jarvis.voice import lock as lock_module
from jarvis.voice.lock import VoiceLockV2
from jarvis.voice.structural import FEATURE_DIM
from jarvis.voice.vault import Vault
from test_voice_lock_v2 import (  # the same fakes the cascade tests use
    CHANGED, GAUTAM, Embedder, FakeFusion, Passthrough, fake_protect, fake_unprotect, models,
    thresholds, voice,
)


@pytest.fixture
def lock(tmp_path, monkeypatch):
    feats = np.zeros((30, FEATURE_DIM), np.float32)
    feats[:, -4:] = np.log([500.0, 1500.0, 2500.0, 3500.0])
    monkeypatch.setattr(lock_module, "frame_features", lambda audio: feats)
    vault = Vault(tmp_path / "vault.key", protect=fake_protect, unprotect=fake_unprotect)
    v = VoiceLockV2(tmp_path / "voiceprint.json", vault=vault, models_path=tmp_path / "lock_v2.bin",
                    ecapa=Embedder(), wespeaker=Embedder(), frontend=Passthrough())
    m = models()
    fakes = (m.fast, m.full)
    m.fast = m.full = None
    v.save(thresholds(), m, {})
    v.models.fast, v.models.full = fakes
    assert v.verify(voice(GAUTAM)).accepted  # the baseline: his voice is let in
    return v


def refused(lock, audio=None):
    verdict = lock.verify(voice(GAUTAM) if audio is None else audio)
    return not verdict.accepted


# ---- files ---------------------------------------------------------------------------


def test_profile_deleted_mid_run_and_reloaded(lock):
    lock.store.unlink()
    lock.load()
    assert refused(lock)


def test_profile_json_corrupted(lock):
    lock.store.write_text("{not json", "utf-8")
    assert lock.load() is False and refused(lock)


def test_profile_missing_its_thresholds(lock):
    data = json.loads(lock.store.read_text("utf-8"))
    del data["thresholds"]
    lock.store.write_text(json.dumps(data), "utf-8")
    assert lock.load() is False and refused(lock)


def test_threshold_lowered_by_hand(lock):
    data = json.loads(lock.store.read_text("utf-8"))
    data["thresholds"]["p_accept"] = 0.0
    lock.store.write_text(json.dumps(data), "utf-8")
    assert lock.load() is False and refused(lock)


def test_models_file_truncated(lock):
    lock.models_path.write_bytes(lock.models_path.read_bytes()[:100])
    assert lock.load() is False and refused(lock)


def test_models_file_one_bit_flipped(lock):
    blob = bytearray(lock.models_path.read_bytes())
    blob[len(blob) // 2] ^= 0x01
    lock.models_path.write_bytes(bytes(blob))
    assert lock.load() is False and refused(lock)


def test_vault_key_deleted(lock, tmp_path):
    (tmp_path / "vault.key").unlink()
    lock.vault = Vault(tmp_path / "vault.key", protect=fake_protect, unprotect=fake_unprotect, create=False)
    assert lock.load() is False and refused(lock)


def test_vault_key_replaced_by_another(lock, tmp_path):
    other = Vault(tmp_path / "other.key", protect=fake_protect, unprotect=fake_unprotect)
    other.encrypt(b"make a key")
    (tmp_path / "vault.key").write_bytes((tmp_path / "other.key").read_bytes())
    lock.vault = Vault(tmp_path / "vault.key", protect=fake_protect, unprotect=fake_unprotect)
    assert lock.load() is False and refused(lock)


# ---- inputs ----------------------------------------------------------------------------


def test_audio_with_nan_samples(lock):
    audio = voice(GAUTAM)
    audio[100] = np.nan
    assert refused(lock, audio)


def test_silence_and_empty(lock):
    assert refused(lock, np.zeros(0, np.float32))
    assert refused(lock, voice(GAUTAM, seconds=0.3))


# ---- models misbehaving -----------------------------------------------------------------


def test_embedder_returns_nan(lock):
    lock.ecapa.embed = lambda audio: np.full(3, np.nan, np.float32)
    assert refused(lock)


def test_embedder_returns_infinity(lock):
    lock.wespeaker.embed = lambda audio: np.array([np.inf, 0.0, 0.0], np.float32)
    assert refused(lock)


def test_embedder_raises(lock):
    def boom(audio):
        raise MemoryError("out of memory")

    lock.wespeaker.embed = boom
    assert refused(lock)


def test_fusion_returning_nan_does_not_slip_through(lock):
    """NaN < threshold is False - without the explicit check a NaN would pass."""
    lock.models.full = FakeFusion(math.nan)
    assert refused(lock, voice(CHANGED))


def test_structural_layer_raising_in_the_grey_zone(lock, monkeypatch):
    def boom(audio):
        raise RuntimeError("praat crashed")

    monkeypatch.setattr(lock_module, "frame_features", boom)
    assert refused(lock, voice(CHANGED))


def test_structural_models_missing(lock):
    lock.models.structural = None
    assert refused(lock, voice(CHANGED))


def test_word_aligner_raising_falls_back_to_the_calibrated_decision(lock):
    """DTW is an *extra* check: its failure does not open the lock, it just
    leaves the SVM's calibrated decision standing (that already met the FAR)."""
    lock.thresholds.dtw = 1.0

    def boom(audio):
        raise RuntimeError("whisper died")

    lock.word_aligner = boom
    lock.models.templates = object()
    verdict = lock.verify(voice(CHANGED))
    assert verdict.layer == "structural"
    lock.models.full = FakeFusion(0.5)  # below p_accept: still refused
    assert refused(lock, voice(CHANGED))


# ---- the runtime around it ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_voice_loop_treats_a_crashing_lock_as_a_refusal():
    from test_voice_loop import build

    class Crashing:
        enrolled = True

        def verify(self, audio):
            raise RuntimeError("lock exploded")

    ran = []
    loop = build(on_command=lambda r: ran.append(r) or "done")
    loop.speaker = Crashing()
    loop.transcriber.texts = ["open chrome"]
    turn = await loop.handle_utterance(voice(GAUTAM), require_wake=False)
    assert ran == [] and turn.error == "speaker_rejected"
