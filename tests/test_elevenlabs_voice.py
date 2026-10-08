"""ElevenLabs voice: the request it sends, and that JARVIS is never left mute.

No network: every test runs against an httpx MockTransport.
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import httpx
import pytest

from jarvis.speech import elevenlabs_tts
from jarvis.speech.elevenlabs_tts import ElevenLabsTextToSpeech, key_looks_valid, pcm_to_wav
from jarvis.voice.player import decode_wav

KEY = "sk_test_0123456789abcdef"
PCM = b"\x00\x10" * 2400  # 0.1 s at 24 kHz


class FakeFallback:
    voice_name = "Kokoro bm_lewis"

    def __init__(self):
        self.spoken = []

    async def synthesize(self, text):
        self.spoken.append(text)
        return b"KOKORO"


def engine(handler, fallback=None, clock=None):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    kwargs = {"clock": clock} if clock else {}
    return ElevenLabsTextToSpeech(KEY, voice_id="voice123", fallback=fallback, client=client, **kwargs)


def run(coro):
    return asyncio.run(coro)


# ---- the key ------------------------------------------------------------------


def test_key_id_is_not_mistaken_for_the_secret_key():
    assert key_looks_valid("sk_abcdef1234567890")
    assert not key_looks_valid("a" * 64)  # the 64-hex key ID from the dashboard
    assert not key_looks_valid("")
    with pytest.raises(ValueError):
        ElevenLabsTextToSpeech("a" * 64)


# ---- the request --------------------------------------------------------------


def test_request_shape_and_wav_output():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("xi-api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=PCM)

    audio = run(engine(handler).synthesize("Good evening, sir."))
    assert "/text-to-speech/voice123" in seen["url"]
    assert "output_format=pcm_24000" in seen["url"]
    assert seen["key"] == KEY
    assert seen["body"]["model_id"] == "eleven_flash_v2_5"
    assert seen["body"]["text"] == "Good evening, sir."
    assert seen["body"]["language_code"] == "en"
    assert seen["body"]["voice_settings"]["use_speaker_boost"] is True
    samples, rate = decode_wav(audio)
    assert rate == 24000 and len(samples) == 2400


@pytest.mark.parametrize(
    "text, code",
    [
        ("Haan sir, kal subah nau baje aapka exam hai.", "hi"),
        ("Rahul ko message bhejo ki main late ho jaunga.", "hi"),
        ("जी सर, सारे सिस्टम ठीक चल रहे हैं।", "hi"),
        ("Good evening, sir. All systems are online.", "en"),
        ("The main reason to open Chrome is the news.", "en"),  # one shared word is not Hindi
        ("Open YouTube and play Arijit Singh songs.", "en"),
        ("", "en"),
    ],
)
def test_each_sentence_is_tagged_with_its_language(text, code):
    assert elevenlabs_tts.language_of(text) == code


def test_model_without_language_support_gets_no_language_code():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=PCM)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    tts = ElevenLabsTextToSpeech(KEY, model="eleven_multilingual_v2", client=client)
    run(tts.synthesize("Haan sir, kal exam hai."))
    assert "language_code" not in bodies[0]


def test_default_voice_is_daniel():
    assert elevenlabs_tts.DEFAULT_VOICE_ID == "onwK4e9ZLuTAKqWW03F9"


def test_odd_byte_count_is_trimmed_to_whole_samples():
    samples, _ = decode_wav(pcm_to_wav(b"\x00\x10\x00", 24000))
    assert len(samples) == 1


def test_empty_text_makes_no_request():
    def handler(request):
        raise AssertionError("no request expected")

    assert run(engine(handler).synthesize("   ")) is None


# ---- never mute ---------------------------------------------------------------


def test_bad_key_falls_back_and_stops_calling_the_cloud():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, json={"detail": {"status": "invalid_api_key"}})

    backup = FakeFallback()
    tts = engine(handler, fallback=backup)
    assert run(tts.synthesize("First.")) == b"KOKORO"
    assert run(tts.synthesize("Second.")) == b"KOKORO"
    assert len(calls) == 1  # paused until restart after the first refusal
    assert backup.spoken == ["First.", "Second."]


def test_quota_used_up_pauses_until_restart():
    def handler(request):
        return httpx.Response(400, json={"detail": {"status": "quota_exceeded"}})

    tts = engine(handler, fallback=FakeFallback())
    run(tts.synthesize("Hello."))
    assert tts.cloud_paused and tts._paused_until == float("inf")


def test_network_failure_pauses_briefly_then_retries():
    now = [100.0]
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("offline")
        return httpx.Response(200, content=PCM)

    tts = engine(handler, fallback=FakeFallback(), clock=lambda: now[0])
    assert run(tts.synthesize("One.")) == b"KOKORO"
    assert run(tts.synthesize("Two.")) == b"KOKORO"  # still paused: no second request
    assert len(calls) == 1
    now[0] += elevenlabs_tts.RETRY_AFTER_S + 1
    assert run(tts.synthesize("Three.")) != b"KOKORO"  # back on the cloud voice
    assert len(calls) == 2


def test_rate_limit_is_a_short_pause():
    tts = engine(lambda r: httpx.Response(429, json={"detail": "too_many_concurrent_requests"}), fallback=FakeFallback())
    run(tts.synthesize("Hi."))
    assert tts.cloud_paused and tts._paused_until != float("inf")


def test_no_fallback_returns_none_instead_of_raising():
    tts = engine(lambda r: httpx.Response(500))
    assert run(tts.synthesize("Hello.")) is None


def test_key_never_appears_in_logs(caplog):
    caplog.set_level(logging.DEBUG, logger="jarvis.speech.elevenlabs")
    tts = engine(lambda r: httpx.Response(401, json={"detail": {"status": "invalid_api_key"}}), fallback=FakeFallback())
    run(tts.synthesize("Hello."))
    assert caplog.records and KEY not in caplog.text


# ---- streaming ----------------------------------------------------------------


def test_stream_yields_one_wav_per_sentence():
    texts = []

    def handler(request):
        texts.append(json.loads(request.content)["text"])
        return httpx.Response(200, content=PCM)

    async def collect():
        return [a async for a in engine(handler).stream("Good evening. The reactor is stable and all systems are online.")]

    assert len(run(collect())) == 2
    assert texts == ["Good evening.", "The reactor is stable and all systems are online."]


# ---- which TTS JARVIS builds --------------------------------------------------


def build(monkeypatch, key):
    from jarvis.main import JARVIS

    monkeypatch.setenv("JARVIS_TTS", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", key)
    stub = SimpleNamespace(logger=logging.getLogger("test"), preference=lambda s, k, d=None: d)
    stub._build_tts = lambda *a, **kw: JARVIS._build_tts(stub, *a, **kw)
    return JARVIS._build_tts(stub, "", {"tts_model": "gpt-4o-mini-tts", "tts_voice": "alloy"})


def test_elevenlabs_choice_with_key_builds_cloud_voice_with_local_fallback(monkeypatch):
    tts = build(monkeypatch, KEY)
    assert isinstance(tts, ElevenLabsTextToSpeech)
    assert not isinstance(tts.fallback, ElevenLabsTextToSpeech)


def test_elevenlabs_choice_with_key_id_degrades_to_local_voice(monkeypatch):
    tts = build(monkeypatch, "f" * 64)
    assert not isinstance(tts, ElevenLabsTextToSpeech)
