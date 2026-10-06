"""Voice lock v2: the cascade, its fail-closed rules, and the recent voiceprint.

The embedders, front-end and structural features are faked so each layer's
decision can be driven exactly; the vault, thresholds, fusion objects and
profile files are real.
"""

import json
import math

import numpy as np
import pytest

from jarvis.voice import lock as lock_module
from jarvis.voice.fusion import FAST_FEATURES, FULL_FEATURES, FusionModel
from jarvis.voice.lock import ClosedLock, LockModels, Thresholds, VoiceLockV2, read_version
from jarvis.voice.structural import FEATURE_DIM, StructuralModel
from jarvis.voice.vault import Vault

SR = 16000
GAUTAM = [1.0, 0.0, 0.0]
GAUTAM_WITH_A_COLD = [0.6, 0.8, 0.0]   # matches the "cold" voiceprint, not "normal"
CHANGED = [0.6, 0.0, 0.8]              # grey zone: 0.6 against "normal"
STRANGER = [0.0, 0.0, 1.0]


class Tagged(np.ndarray):
    pass


def voice(vector, seconds=1.5):
    samples = np.zeros(int(seconds * SR), dtype=np.float32).view(Tagged)
    samples.who = vector
    return samples


class Embedder:
    def __init__(self):
        self.calls = 0

    def embed(self, audio):
        self.calls += 1
        return np.asarray(getattr(audio, "who", STRANGER), np.float32)

    def embed_batch(self, clips):
        return np.stack([self.embed(c) for c in clips])


class Passthrough:
    def clean(self, audio):
        return audio


class FakeFusion:
    def __init__(self, p):
        self.p = p

    def probability(self, row):
        return self.p


def thresholds(**over):
    values = dict(ecapa_fast=0.8, wespeaker_fast=0.8, ecapa_floor=0.3, wespeaker_floor=0.3,
                  p_accept=0.9, singing=0.7, dtw=math.inf)
    values.update(over)
    return Thresholds(**values)


def models(full_p=0.99):
    centroids = {m: {"normal": np.array(GAUTAM, np.float32),
                     "cold": np.array([0.6, 0.8, 0.0], np.float32),
                     "singing": np.array([0.0, 1.0, 0.0], np.float32)}
                 for m in ("ecapa", "wespeaker")}
    structural = StructuralModel(np.ones(1), np.zeros((1, FEATURE_DIM)), np.ones((1, FEATURE_DIM)),
                                 np.zeros((1, FEATURE_DIM)))
    m = LockModels(centroids, structural, vtl_mean=17.5, vtl_sd=0.5)
    m.fast = FakeFusion(0.97)
    m.full = FakeFusion(full_p)
    return m


def fake_protect(data):
    return b"P" + data


def fake_unprotect(blob):
    return blob[1:]


@pytest.fixture
def lock(tmp_path, monkeypatch):
    # Structural features: 30 voiced frames at F1-F4 = 500/1500/2500/3500 (VTL 17.5 cm).
    feats = np.zeros((30, FEATURE_DIM), np.float32)
    feats[:, -4:] = np.log([500.0, 1500.0, 2500.0, 3500.0])
    monkeypatch.setattr(lock_module, "frame_features", lambda audio: feats)
    vault = Vault(tmp_path / "vault.key", protect=fake_protect, unprotect=fake_unprotect)
    v = VoiceLockV2(tmp_path / "voiceprint.json", vault=vault, models_path=tmp_path / "lock_v2.bin",
                    ecapa=Embedder(), wespeaker=Embedder(), frontend=Passthrough())
    m = models()
    fakes = (m.fast, m.full)
    m.fast = m.full = None  # fakes have no to_bytes; save without them, attach after load
    v.save(thresholds(), m, {"note": "test"})
    v.models.fast, v.models.full = fakes
    return v


def test_his_normal_voice_takes_the_fast_path(lock):
    verdict = lock.verify(voice(GAUTAM))
    assert verdict.accepted and verdict.layer == "fast"
    assert verdict.confidence == pytest.approx(0.97)
    assert verdict.condition == "normal"


def test_a_cold_matches_the_cold_voiceprint(lock):
    verdict = lock.verify(voice(GAUTAM_WITH_A_COLD))
    assert verdict.accepted and verdict.layer == "fast" and verdict.condition == "cold"


def test_a_stranger_is_rejected_at_the_floor(lock):
    verdict = lock.verify(voice(STRANGER))
    assert not verdict.accepted and verdict.layer == "floor"
    assert verdict.reason == "voice not recognised"


def test_grey_zone_is_decided_by_structure_and_fusion(lock):
    verdict = lock.verify(voice(CHANGED))
    assert verdict.accepted and verdict.layer == "structural"
    assert {"gmm_llr", "vtl_z", "p"} <= set(verdict.scores)
    lock.models.full = FakeFusion(0.5)
    refused = lock.verify(voice(CHANGED))
    assert not refused.accepted and refused.reason == "voice structure did not match"


def test_grey_zone_dtw_veto(lock, monkeypatch):
    lock.thresholds.dtw = 1.0

    class Templates:
        def best_cost(self, feats):
            return 5.0

    lock.models.templates = Templates()
    lock.word_aligner = lambda audio: [("Jarvis", 0.0, 0.5)]
    monkeypatch.setattr(lock_module, "mfcc_frames", lambda audio: np.zeros((10, 39)))
    verdict = lock.verify(voice(CHANGED))
    assert not verdict.accepted and "Jarvis" in verdict.reason


def test_grey_zone_without_jarvis_located_is_not_vetoed(lock):
    lock.thresholds.dtw = 1.0
    lock.word_aligner = lambda audio: [("open", 0.0, 0.5)]
    lock.models.templates = object()  # never consulted when no "Jarvis" is found
    assert lock.verify(voice(CHANGED)).accepted


def test_too_short_is_rejected(lock):
    verdict = lock.verify(voice(GAUTAM, seconds=0.5))
    assert not verdict.accepted and verdict.reason == "too short to recognise"


def test_tampered_profile_keeps_lock_closed(lock):
    data = json.loads(lock.store.read_text("utf-8"))
    data["thresholds"]["ecapa_fast"] = 0.0
    lock.store.write_text(json.dumps(data), "utf-8")
    assert lock.load() is False
    verdict = lock.verify(voice(GAUTAM))
    assert lock.enrolled and not verdict.accepted and verdict.layer == "closed"
    assert "integrity" in verdict.reason


def test_missing_models_keeps_lock_closed(lock):
    lock.models_path.unlink()
    assert lock.load() is False
    verdict = lock.verify(voice(GAUTAM))
    assert lock.enrolled and not verdict.accepted and "D:" in verdict.reason


def test_an_embedder_exception_rejects(lock):
    def boom(audio):
        raise RuntimeError("model fell over")

    lock.ecapa.embed = boom
    verdict = lock.verify(voice(GAUTAM))
    assert not verdict.accepted and "model fell over" in verdict.reason


def test_recent_voiceprint_learns_only_from_wide_margin_accepts(lock):
    # GAUTAM_WITH_A_COLD scores exactly 1.0 against the "cold" voiceprint.
    lock.thresholds.ecapa_fast = lock.thresholds.wespeaker_fast = 0.85
    for _ in range(3):
        lock.verify(voice(GAUTAM_WITH_A_COLD))  # clears 0.85 by 0.15 >= 0.10: learned
    assert "recent" in lock.models.centroids["ecapa"]
    lock.models.centroids["ecapa"].pop("recent")
    lock.models.centroids["wespeaker"].pop("recent")
    lock._recent["ecapa"].clear()
    lock._recent["wespeaker"].clear()
    lock.thresholds.ecapa_fast = lock.thresholds.wespeaker_fast = 0.95
    for _ in range(3):
        assert lock.verify(voice(GAUTAM_WITH_A_COLD)).accepted  # accepted, but by only 0.05
    assert "recent" not in lock.models.centroids["ecapa"]


def test_real_fusion_survives_save_and_reload(tmp_path):
    rng = np.random.default_rng(0)
    pos = rng.normal([0.9, 0.9, 2.0, 0.0], 0.03, (40, 4))
    neg = rng.normal([0.2, 0.2, -1.0, -3.0], 0.1, (200, 4))
    m = models()
    m.fast = FusionModel(FAST_FEATURES).fit(pos[:, :2], neg[:, :2])
    m.full = FusionModel(FULL_FEATURES).fit(pos, neg)
    vault = Vault(tmp_path / "k", protect=fake_protect, unprotect=fake_unprotect)
    first = VoiceLockV2(tmp_path / "vp.json", vault=vault, models_path=tmp_path / "m.bin",
                        ecapa=Embedder(), wespeaker=Embedder(), frontend=Passthrough())
    first.save(thresholds(), m, {})
    again = VoiceLockV2(tmp_path / "vp.json", vault=vault, models_path=tmp_path / "m.bin",
                        ecapa=Embedder(), wespeaker=Embedder(), frontend=Passthrough())
    assert again.problem == "" and again.verify(voice(GAUTAM)).accepted
    assert read_version(tmp_path / "vp.json") == 2


def test_v1_and_missing_profiles_are_not_v2(tmp_path):
    (tmp_path / "v1.json").write_text(json.dumps({"voiceprint": [0.1], "threshold": 0.7}), "utf-8")
    assert read_version(tmp_path / "v1.json") == 1
    assert read_version(tmp_path / "nothing.json") == 0


def test_singing_check_uses_its_own_threshold(lock):
    assert lock.verify_singing(voice([0.0, 1.0, 0.0])) is True   # his singing voiceprint
    assert lock.verify_singing(voice(STRANGER)) is False


def test_closed_lock_always_rejects():
    closed = ClosedLock("could not build the voice lock")
    verdict = closed.verify(voice(GAUTAM))
    assert closed.enrolled and not verdict.accepted and verdict.layer == "closed"
    assert closed.verify_singing(voice(GAUTAM)) is False


def test_make_focus_uses_his_spoken_voiceprints(lock):
    pytest.importorskip("jarvis.voice.focus")
    focus = lock.make_focus()
    assert focus is not None and len(focus.centroids) == 2  # normal + cold, not singing
    assert focus.threshold == pytest.approx(max(0.3, 0.8 - 0.15))


def test_lock_models_are_saved_without_pickle(tmp_path):
    import io

    rng = np.random.default_rng(0)
    pos = rng.normal([0.9, 0.9, 2.0, 0.0], 0.03, (40, 4))
    neg = rng.normal([0.2, 0.2, -1.0, -3.0], 0.1, (200, 4))
    m = models()
    m.fast = FusionModel(FAST_FEATURES).fit(pos[:, :2], neg[:, :2])
    m.full = FusionModel(FULL_FEATURES).fit(pos, neg)
    blob = m.to_bytes()
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        assert any(k.startswith("c__ecapa__") for k in z.files)
    back = LockModels.from_bytes(blob)
    assert set(back.centroids["ecapa"]) == {"normal", "cold", "singing"}
    assert back.full.probability([0.9, 0.9, 2.0, 0.0]) == pytest.approx(m.full.probability([0.9, 0.9, 2.0, 0.0]))
    assert back.vtl_mean == pytest.approx(17.5)
