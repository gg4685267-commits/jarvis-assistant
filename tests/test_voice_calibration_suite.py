"""The calibration suite: the maths it fits, the files it signs, and a whole lock build.

No microphone: recordings are synthetic voices from voice_synth, the
"LibriSpeech" corpus is a temp folder of synthetic strangers, and Kokoro is
a stub. The real embedders run when their models are on disk.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from jarvis.voice import calibrate, calibration_file
from jarvis.voice.clap import FRAME, SAMPLE_RATE as CLAP_SR, ClapDetector
from jarvis.voice.vault import Vault
from voice_synth import SR, speaker_clip


def fake_protect(data):
    return b"P" + data


def fake_unprotect(blob):
    return blob[1:]


@pytest.fixture
def vault(tmp_path):
    return Vault(tmp_path / "vault.key", protect=fake_protect, unprotect=fake_unprotect)


# ---- pure measurements -----------------------------------------------------------


def clap_burst(amp=0.6):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(int(0.02 * CLAP_SR)) * amp * np.exp(-np.arange(int(0.02 * CLAP_SR)) / 60)).astype(np.float32)


def room_with_double_claps(gaps=(0.35, 0.45, 0.4), floor=0.002):
    rng = np.random.default_rng(1)
    audio = (rng.standard_normal(12 * CLAP_SR) * floor).astype(np.float32)
    at = 1.0
    for gap in gaps:
        for t in (at, at + gap):
            i = int(t * CLAP_SR)
            burst = clap_burst()
            audio[i:i + len(burst)] += burst
        at += 3.0
    return audio


def test_noise_floor_ignores_a_cough():
    rng = np.random.default_rng(0)
    quiet = (rng.standard_normal(8 * SR) * 0.001).astype(np.float32)
    quiet[SR:SR + 1600] += 0.5  # a 0.1 s cough
    report = calibrate.noise_report(quiet)
    assert report["floor_rms"] == pytest.approx(0.001, rel=0.2)
    assert report["clap_min_rms"] == 0.02


def test_noisy_room_raises_the_clap_threshold():
    loud = (np.random.default_rng(0).standard_normal(8 * SR) * 0.01).astype(np.float32)
    assert calibrate.noise_report(loud)["clap_min_rms"] == pytest.approx(0.08, rel=0.1)


def test_level_warnings():
    assert "clipping" in calibrate.level_report(np.ones(SR, np.float32), 0.001)["warnings"][0]
    quiet = np.full(SR, 0.003, np.float32)
    assert "too quiet" in calibrate.level_report(quiet, 0.001)["warnings"][0]
    assert calibrate.level_report(np.full(SR, 0.1, np.float32), 0.001)["warnings"] == []


def test_clap_detector_records_events():
    detector = ClapDetector()
    audio = room_with_double_claps()
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        detector.feed(audio[i:i + FRAME])
    assert len(detector.events) >= 4
    assert all(peak > 0 for _, peak in detector.events)


def test_claps_are_fitted_to_his_gaps():
    events = calibrate.detect_claps(room_with_double_claps(), floor=0.002)
    fitted = calibrate.fit_claps(events, floor=0.002)
    assert fitted["pairs"] == 3
    assert fitted["min_gap_s"] == pytest.approx(0.35 * 0.6, abs=0.03)
    assert fitted["max_gap_s"] == pytest.approx(0.45 * 1.4, abs=0.03)
    assert fitted["min_rms"] == 0.02


def test_too_few_claps_keeps_the_defaults():
    assert calibrate.fit_claps([(1.0, 0.3), (1.4, 0.3)], floor=0.001) is None


def test_singing_threshold_sits_between_speech_and_song():
    assert calibrate.fit_singing_threshold([0.1, 0.2, 0.3], [0.8, 0.9]) == (pytest.approx(0.55), True)
    assert calibrate.fit_singing_threshold([0.6], [0.5]) == (0.5, False)
    assert calibrate.fit_singing_threshold([], [0.9]) == (0.5, False)


# ---- recordings and the signed calibration file ------------------------------------------


def test_recordings_are_encrypted_and_come_back(vault, tmp_path):
    clip = speaker_clip()
    path = calibrate.save_recording(vault, "healthy", 0, clip, root=tmp_path)
    assert b"RIFF" not in path.read_bytes()  # not a readable WAV on disk
    back = calibrate.load_recordings(vault, root=tmp_path)
    assert list(back) == ["healthy"]
    np.testing.assert_allclose(back["healthy"][0], clip, atol=1e-4)
    assert calibrate.forget_recordings(root=tmp_path) == 1


def test_calibration_file_round_trip_and_clap_config(vault, tmp_path):
    path = tmp_path / "voice_calibration.json"
    calibration_file.save(path, vault, {"clap": {"min_rms": 0.05, "min_gap_s": 0.2, "max_gap_s": 0.6},
                                        "trigger_mode": "all three"})
    data = calibration_file.load(path, vault)
    config = calibration_file.clap_config(data)
    assert (config.min_rms, config.min_gap_s, config.max_gap_s) == (0.05, 0.2, 0.6)
    assert config.rise_ratio == 10.0  # untouched defaults stay


def test_tampered_calibration_is_ignored(vault, tmp_path):
    path = tmp_path / "voice_calibration.json"
    calibration_file.save(path, vault, {"clap": {"min_rms": 0.05}})
    data = json.loads(path.read_text("utf-8"))
    data["clap"]["min_rms"] = 0.0001
    path.write_text(json.dumps(data), "utf-8")
    assert calibration_file.load(path, vault) == {}
    assert calibration_file.clap_config({}).min_rms == 0.02


def test_trigger_mode_controls_only_the_claps():
    assert calibration_file.clap_enabled("wake word + clap")
    assert calibration_file.clap_enabled("all three")
    assert calibration_file.clap_enabled(None)
    assert not calibration_file.clap_enabled("wake word")
    assert not calibration_file.clap_enabled("push-to-talk hotkey")


# ---- a whole build -----------------------------------------------------------------------


class SpectralEmbedder:
    """A stand-in speaker embedding: the mean-removed log spectrum in 24 bands.
    Different formant layouts land apart; the same voice with a cold stays close."""

    def __init__(self, dim=24):
        self.dim = dim

    def embed(self, audio):
        x = np.asarray(audio, np.float64).reshape(-1)
        spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 + 1e-12
        bands = np.array_split(np.log(spectrum[: len(spectrum) * 5 // 8]), self.dim)
        v = np.array([b.mean() for b in bands])
        return (v - v.mean()).astype(np.float32)

    def embed_batch(self, clips):
        return np.stack([self.embed(c) for c in clips])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    import soundfile

    from jarvis.voice import stack
    from jarvis.voice.lock import VoiceLockV2
    from jarvis.voice.profile_builder import ProfileBuilder

    stack.ensure_pylib()
    pytest.importorskip("parselmouth")
    root = tmp_path_factory.mktemp("build")
    corpus = root / "LibriSpeech" / "test-clean"
    strangers = [(0.85, 100), (0.9, 210), (1.12, 150), (1.2, 180), (0.95, 230), (1.15, 95), (1.25, 200), (0.8, 140)]
    for n, (scale, f0) in enumerate(strangers):
        chapter = corpus / str(1000 + n) / "1"
        chapter.mkdir(parents=True)
        for k in range(3):
            soundfile.write(chapter / f"{n}-{k}.flac", speaker_clip(scale, f0, seed=k), SR)

    v = Vault(root / "vault.key", protect=fake_protect, unprotect=fake_unprotect)
    lock = VoiceLockV2(root / "voiceprint.json", vault=v, models_path=root / "lock_v2.bin",
                       ecapa=SpectralEmbedder(), wespeaker=SpectralEmbedder(16))
    jarvis_word = speaker_clip(1.0, 120, seed=9, seconds_per_vowel=0.2)
    recordings = {
        "healthy": [speaker_clip(1.0, 120, seed=s) for s in range(4)],
        "commands": [speaker_clip(1.0, 125, seed=s) for s in range(4, 6)],
        "jarvis": [speaker_clip(1.0, 120, seed=s, seconds_per_vowel=0.2) for s in range(10, 13)],
        "song": [np.concatenate([speaker_clip(1.0, 150, seed=s) for s in range(20, 23)])],
    }

    def kokoro():
        return [(f"af_{i}", np.concatenate([jarvis_word * 0 + speaker_clip(1.3, 220, seed=i, seconds_per_vowel=0.2),
                                            speaker_clip(1.3, 220, seed=i)])) for i in range(4)]

    messages = []
    builder = ProfileBuilder(lock, word_aligner=lambda audio: [("Jarvis", 0.0, 0.7), ("open", 0.8, 1.2)],
                             progress=messages.append, corpus_root=corpus, kokoro=kokoro,
                             cache=root / "cache", per_speaker={"ubm": 3, "train": 3, "tune": None, "test": None})
    report = builder.build(recordings)
    return lock, report, recordings, root, messages


def test_build_writes_a_loadable_signed_profile(built):
    lock, report, _, root, _ = built
    assert lock.problem == "" and lock.enrolled
    assert (root / "lock_v2.bin").is_file()
    payload = json.loads((root / "voiceprint.json").read_text("utf-8"))
    assert payload["version"] == 2 and "hmac" in payload


def test_build_report_has_the_measured_numbers(built):
    _, report, _, _, _ = built
    for key in ("impostors_librispeech_heldout", "impostors_kokoro_synthetic", "you_heldout",
                "sick_accepted_at_95", "met", "thresholds", "dtw", "caveats"):
        assert key in report
    assert report["impostors_librispeech_heldout"]["trials"] > 0
    assert "normal" in report["you_heldout"]
    th = report["thresholds"]
    assert th["ecapa_fast"] > th["ecapa_floor"] and 0.5 <= th["p_accept"] <= 1.0
    assert report["clips"]["yours"] > 6  # originals plus simulated colds


def test_built_lock_knows_him_and_not_a_stranger(built):
    lock, _, recordings, _, _ = built
    assert lock.verify(speaker_clip(1.0, 120, seed=40)).accepted
    assert not lock.verify(speaker_clip(1.3, 220, seed=40)).accepted


def test_second_build_uses_the_impostor_cache(built):
    _, _, _, root, messages = built
    assert list((root / "cache").glob("impostors-*.npz"))
    assert list((root / "cache").glob("kokoro-*.npz"))


def test_summary_prints_met_or_missed(built):
    _, report, _, _, _ = built
    text = calibrate.summarise(report)
    assert "measured, not promised" in text
    assert ("MET" in text) or ("MISSED" in text)


def test_clap_listener_comes_back_after_a_mic_error():
    from jarvis.voice.clap import ClapListener

    listener = ClapListener(lambda: None)
    attempts = []

    class Stop:
        def __init__(self):
            self.flag = False

        def is_set(self):
            return self.flag

        def wait(self, seconds):
            return self.flag  # no real sleeping in a test

    listener._stop = Stop()

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError("no driver installed")
        listener._stop.flag = True  # third time it works, then we stop

    listener._listen = flaky
    listener._run()
    assert len(attempts) == 3 and listener.restarts == 2


def test_cache_loader_reads_each_array_once():
    """Gautam's first build died here: the 13 MB frame array was re-read per clip."""
    from jarvis.voice.profile_builder import ProfileBuilder

    class CountingNpz:
        def __init__(self, arrays):
            self.arrays, self.reads = arrays, {}
            self.files = list(arrays)

        def __getitem__(self, key):
            self.reads[key] = self.reads.get(key, 0) + 1
            return self.arrays[key]

    n = 50
    arrays = {
        "train_lens": np.full(n, 10), "train_feats": np.zeros((10 * n, 44), np.float32),
        "train_vtl": np.full(n, 17.0), "train_ecapa": np.zeros((n, 192), np.float32),
        "train_wespeaker": np.zeros((n, 256), np.float32), "train_jlens": np.zeros(n, np.int64),
        "train_jarvis": np.zeros((0, 39), np.float32),
    }
    z = CountingNpz(arrays)
    clips = ProfileBuilder._load_group(z, "train")
    assert len(clips) == n and clips[7].feats.shape == (10, 44)
    assert max(z.reads.values()) == 1
    # every clip's frames are views into the one array, not 50 copies of it
    assert all(c.feats.base is clips[0].feats.base for c in clips)


def test_memory_preflight_names_the_heavy_apps(monkeypatch):
    import psutil

    class Low:
        available = 0.5 * 1024 ** 3

    monkeypatch.setattr(psutil, "virtual_memory", lambda: Low())
    said = []
    free = calibrate.memory_preflight(said.append, needs_gb=1.5)
    assert free == pytest.approx(0.5)
    assert said and "WARNING" in said[0] and "Heaviest" in said[0]


def test_verdict_is_described_for_a_person():
    from jarvis.voice.lock import LockVerdict

    ok = LockVerdict(True, 0.8, 0.6, confidence=0.972, condition="congested", layer="fast")
    no = LockVerdict(False, 0.2, 0.6, reason="voice not recognised", layer="floor")
    assert calibrate.describe_verdict(ok) == "ACCEPTED  confidence 97%  via fast  (matched your 'congested' voiceprint)"
    assert calibrate.describe_verdict(no).startswith("REFUSED   confidence 0%  via floor  - voice not recognised")


class _Rec:
    def __init__(self, heard, candidates, catalog):
        self.last_analysis = {"heard": [("hi", -0.3, h) for h in heard],
                              "candidates": [{"song": c} for c in candidates]}
        self.catalog = catalog


class _Cat:
    def __init__(self, songs, lyrics):
        self.songs, self.lyric_texts = songs, lyrics

    def search(self, query, limit=1):
        return self.songs[:limit]

    def lyrics(self, vid):
        return self.lyric_texts.get(vid)


def test_diagnosis_names_the_failing_step():
    from jarvis.music.catalog import CatalogSong

    song = CatalogSong("v", "Tum Hi Ho", ["Arijit Singh"])
    lyrics = {"v": "Tum hi ho ab tum hi ho\nZindagi ab tum hi ho"}
    assert "no usable words" in calibrate.diagnose(_Rec([], [], _Cat([song], lyrics)), "Tum Hi Ho")
    assert "among my candidates" in calibrate.diagnose(
        _Rec(["something"], ["Tum Hi Ho - Arijit Singh"], _Cat([song], lyrics)), "Tum Hi Ho")
    assert "misheard" in calibrate.diagnose(
        _Rec(["completely different words here now"], ["Other - X"], _Cat([song], lyrics)), "Tum Hi Ho")
    assert "search miss" in calibrate.diagnose(
        _Rec(["tum hi ho ab tum hi ho zindagi"], ["Other - X"], _Cat([song], lyrics)), "Tum Hi Ho")
    assert "no lyrics" in calibrate.diagnose(_Rec(["la la"], ["Other - X"], _Cat([song], {})), "Tum Hi Ho")
