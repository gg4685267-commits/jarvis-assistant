"""Local voice: speaking with Windows' own voices, and loading speech models
without ever downloading one by surprise.

The live tests use the real WinRT synthesizer on this machine and are skipped
where it is unavailable.
"""

from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace

import pytest

from jarvis.speech import local_tts
from jarvis.speech.local_stt import LocalSpeechToText

live_tts = pytest.mark.skipif(not local_tts.available(), reason="WinRT speech synthesis unavailable")


# ---- local TTS ----------------------------------------------------------------


@live_tts
def test_synthesizes_wav_bytes_quickly():
    tts = local_tts.WindowsTextToSpeech()
    asyncio.run(tts.synthesize("warm up"))
    started = time.perf_counter()
    audio = asyncio.run(tts.synthesize("Opening YouTube."))
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"
    # Measured ~23-37 ms here; the bound is loose so a busy machine passes.
    assert elapsed_ms < 1000


@live_tts
def test_empty_text_is_none():
    tts = local_tts.WindowsTextToSpeech()
    assert asyncio.run(tts.synthesize("")) is None
    assert asyncio.run(tts.synthesize("   ")) is None


@live_tts
def test_unknown_voice_falls_back_to_default():
    tts = local_tts.WindowsTextToSpeech(voice="no-such-voice-xyz")
    assert tts.voice is None
    assert asyncio.run(tts.synthesize("hello"))[:4] == b"RIFF"


@live_tts
def test_voice_selected_by_language_tag():
    tts = local_tts.WindowsTextToSpeech(voice="en-US")
    assert tts.voice is not None
    assert tts.voice.language.lower() == "en-us"


@live_tts
def test_output_plays_through_the_existing_player_decoder():
    from jarvis.voice.player import decode_wav

    audio = asyncio.run(local_tts.WindowsTextToSpeech().synthesize("Done."))
    samples, rate = decode_wav(audio)
    assert rate > 0
    assert len(samples) > rate * 0.2  # at least a fifth of a second of speech


# ---- which TTS JARVIS builds ------------------------------------------------------


def build_tts(key: str, choice: str, monkeypatch):
    from jarvis.main import JARVIS

    monkeypatch.setenv("JARVIS_TTS", choice)
    stub = SimpleNamespace(
        logger=logging.getLogger("test"),
        preference=lambda section, key, default=None: default,
    )
    return JARVIS._build_tts(stub, key, {"tts_model": "gpt-4o-mini-tts", "tts_voice": "alloy"})


@live_tts
def test_default_is_local_even_with_a_cloud_key(monkeypatch):
    assert isinstance(build_tts("sk-test", "local", monkeypatch), local_tts.WindowsTextToSpeech)


@live_tts
def test_no_key_still_speaks_locally(monkeypatch):
    assert isinstance(build_tts("", "openai", monkeypatch), local_tts.WindowsTextToSpeech)


def test_openai_choice_with_key_uses_cloud(monkeypatch):
    from jarvis.speech.tts import TextToSpeech

    assert isinstance(build_tts("sk-test", "openai", monkeypatch), TextToSpeech)


# ---- speech model warm-up never downloads -----------------------------------


def test_warm_does_not_download_a_missing_model(tmp_path):
    stt = LocalSpeechToText(model_size="tiny", download_root=str(tmp_path))
    assert stt.is_downloaded() is False
    assert asyncio.run(stt.warm()) is None
    assert stt._model is None
    assert list(tmp_path.iterdir()) == []  # nothing fetched


def test_download_root_comes_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_WHISPER_DIR", str(tmp_path))
    assert LocalSpeechToText().download_root == str(tmp_path)


# ---- device and model choice (GPU speech) -------------------------------------


def test_recommended_model_is_turbo_on_gpu_only_when_downloaded(monkeypatch):
    from jarvis.speech import local_stt

    monkeypatch.setattr(local_stt.LocalSpeechToText, "is_downloaded", lambda self: True)
    assert local_stt.recommended_model("cuda") == "large-v3-turbo"
    assert local_stt.recommended_model("cpu") == "base"

    monkeypatch.setattr(local_stt.LocalSpeechToText, "is_downloaded", lambda self: False)
    assert local_stt.recommended_model("cuda") == "base"


def test_large_v3_turbo_is_an_accepted_size():
    assert LocalSpeechToText(model_size="large-v3-turbo", device="cpu").model_size == "large-v3-turbo"


def test_compute_type_follows_device():
    assert LocalSpeechToText(device="cpu").compute_type == "int8"
    assert LocalSpeechToText(device="cuda").compute_type == "int8_float16"


def test_forced_cpu_device(monkeypatch):
    from jarvis.speech import local_stt

    monkeypatch.setenv("JARVIS_STT_DEVICE", "cpu")
    assert local_stt.choose_device() == "cpu"


def test_explicit_cuda_registers_the_libraries(monkeypatch):
    from jarvis.speech import local_stt

    calls = []
    monkeypatch.setattr(local_stt, "register_cuda_libraries", lambda: calls.append(1) or True)
    LocalSpeechToText(device="cuda")
    assert calls == [1]


def test_missing_cuda_folder_means_cpu(monkeypatch, tmp_path):
    from jarvis.speech import local_stt

    monkeypatch.delenv("JARVIS_STT_DEVICE", raising=False)
    monkeypatch.setenv("JARVIS_CUDA_DIR", str(tmp_path / "nope"))
    monkeypatch.setattr(local_stt, "_cuda_registered", False)
    assert local_stt.choose_device() == "cpu"
