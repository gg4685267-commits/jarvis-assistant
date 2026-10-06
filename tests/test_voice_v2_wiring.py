"""main.py picks the right lock, fails closed, and wires focus, songs and claps."""

from __future__ import annotations

import json

import pytest

import jarvis.main as main_module
from jarvis.main import JARVIS


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("JARVIS_STACK_DIR", str(tmp_path / "stack"))
    monkeypatch.delenv("JARVIS_VOICE_LOCK", raising=False)
    monkeypatch.delenv("JARVIS_SONG_LISTEN", raising=False)
    monkeypatch.delenv("JARVIS_VOICE_FOCUS", raising=False)
    monkeypatch.setattr(main_module, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    return JARVIS()


def write_v2_profile(tmp_path):
    (tmp_path / "data" / "voiceprint.json").write_text(
        json.dumps({"version": 2, "thresholds": {}, "hmac": "forged"}), "utf-8")


def test_no_profile_keeps_the_v1_lock(app):
    from jarvis.voice.speaker import SpeakerVerifier

    if not SpeakerVerifier.available():
        pytest.skip("speechbrain missing")
    lock = app._build_voice_lock()
    assert isinstance(lock, SpeakerVerifier) and not lock.enrolled


def test_v2_profile_without_its_key_or_models_is_closed_not_open(app, tmp_path):
    import numpy as np

    write_v2_profile(tmp_path)
    lock = app._build_voice_lock()
    assert lock.enrolled and lock.problem
    verdict = lock.verify(np.zeros(32000, np.float32))
    assert not verdict.accepted


def test_locks_off_means_no_lock(app, tmp_path, monkeypatch):
    write_v2_profile(tmp_path)
    monkeypatch.setenv("JARVIS_VOICE_LOCK", "0")
    assert app._build_voice_lock() is None


def test_no_v2_profile_means_no_focus(app):
    assert app._build_voice_focus(None) is None


def test_song_listener_switch(app, monkeypatch):
    monkeypatch.setenv("JARVIS_SONG_LISTEN", "0")
    assert app._build_song_listener(None) is None


def test_song_listener_builds_with_its_recognisers(app):
    listener = app._build_song_listener(None)
    if listener is None:
        pytest.skip("song listener dependencies missing")
    assert "shazam" in listener.recognizer.names
    assert listener.owner_check is None  # locks off: anyone's singing counts


def test_song_listener_checks_the_singer_when_the_lock_is_on(app):
    class Lock:
        def verify_singing(self, clip):
            return False

    listener = app._build_song_listener(Lock())
    if listener is None:
        pytest.skip("song listener dependencies missing")
    assert listener.owner_check is not None


def test_unsigned_calibration_is_ignored(app, tmp_path):
    (tmp_path / "data" / "voice_calibration.json").write_text(
        json.dumps({"clap": {"min_rms": 0.0001}, "hmac": "forged"}), "utf-8")
    assert app._voice_calibration() == {}


@pytest.mark.asyncio
async def test_song_controls_answer_without_a_listener(app):
    app._song_listener = None
    assert "isn't set up" in await app._voice_identify_song(None)
    assert "isn't set up" in app._voice_song_listen_off(None)


@pytest.mark.parametrize("spoken", ["file manager", "File Manager", "this PC", "my computer", "files"])
def test_everyday_names_for_file_explorer(spoken):
    from jarvis.tools.computer.apps import resolve_app

    assert resolve_app(spoken) == "explorer.exe"
