"""A studio-quality cloud voice through ElevenLabs, with Kokoro as the safety net.

Kokoro (`kokoro_tts.py`) is natural and fully local. ElevenLabs is the
"movie assistant" voice: calm, British, butler-like. It is opt-in with
JARVIS_TTS=elevenlabs and needs ELEVENLABS_API_KEY in `.env`. The key starts
with `sk_`; the 64-hex value on the ElevenLabs keys page is the key *ID*, which
the API rejects, so it is refused here before any request is made.

    JARVIS_ELEVENLABS_VOICE   voice_id to speak with (default: premade "George")
    JARVIS_ELEVENLABS_MODEL   default eleven_flash_v2_5, the low-latency model

Text is sent to ElevenLabs, so it leaves the laptop. Only spoken replies go;
the API key is never logged.

**Never mute.** Every utterance that ElevenLabs cannot voice is spoken by the
fallback engine (Kokoro) instead: no network, rate limit, used-up quota or a
bad key. A failure that will repeat pauses the cloud voice for a while, so a
dead connection does not add a timeout to every sentence:

    bad key / quota used up     the rest of the session (until restart)
    rate limit, server error    RETRY_AFTER_S
    network down, timeout       RETRY_AFTER_S

Audio is requested as raw 16-bit PCM and wrapped as WAV, so the player needs no
MP3 decoder. `stream(text)` yields one WAV per sentence, like Kokoro.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, AsyncIterator, Optional

import httpx

from .kokoro_tts import MAX_CHARS, split_sentences

logger = logging.getLogger("jarvis.speech.elevenlabs")

API_URL = "https://api.elevenlabs.io/v1"
DEFAULT_MODEL = "eleven_flash_v2_5"
#: Premade "George": a warm, mature British male. A stand-in until the user
#: picks from played samples (scripts/elevenlabs_samples.py).
DEFAULT_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"
SAMPLE_RATE = 24000
RETRY_AFTER_S = 60.0
#: First audio is what the listener waits for; past this, Kokoro is faster.
TIMEOUT_S = 6.0


def api_key() -> str:
    return os.environ.get("ELEVENLABS_API_KEY", "").strip()


def key_looks_valid(key: str) -> bool:
    """A real secret key, not the key ID the dashboard also shows."""
    return key.startswith("sk_") and len(key) > 10


class ElevenLabsTextToSpeech:
    """ElevenLabs text-to-speech. Same interface as the other engines."""

    def __init__(
        self,
        key: str,
        voice_id: str = "",
        model: str = "",
        fallback: Any = None,
        client: Optional[httpx.AsyncClient] = None,
        clock=time.monotonic,
    ) -> None:
        if not key_looks_valid(key):
            raise ValueError("ELEVENLABS_API_KEY must be the secret key (starts with sk_), not the key ID")
        self._key = key
        self.voice_id = voice_id or DEFAULT_VOICE_ID
        self.model = model or DEFAULT_MODEL
        self.fallback = fallback
        self._client = client
        self._clock = clock
        #: Cloud voice is skipped until this time; inf means "until restart".
        self._paused_until = 0.0

    @property
    def voice_name(self) -> str:
        backup = f", fallback {self.fallback.voice_name}" if self.fallback is not None else ""
        return f"ElevenLabs {self.voice_id} ({self.model}{backup})"

    @property
    def cloud_paused(self) -> bool:
        return self._clock() < self._paused_until

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:  # one client: keep-alive saves a TLS handshake per sentence
            self._client = httpx.AsyncClient(timeout=TIMEOUT_S)
        return self._client

    async def _render(self, text: str) -> bytes:
        response = await self._http().post(
            f"{API_URL}/text-to-speech/{self.voice_id}",
            params={"output_format": f"pcm_{SAMPLE_RATE}"},
            headers={"xi-api-key": self._key, "accept": "audio/pcm"},
            json={
                "text": text,
                "model_id": self.model,
                # Steady and unhurried: a butler, not a newsreader.
                "voice_settings": {"stability": 0.6, "similarity_boost": 0.8, "style": 0.0, "speed": 1.0},
            },
        )
        response.raise_for_status()
        if not response.content:
            raise ValueError("ElevenLabs returned no audio")
        return pcm_to_wav(response.content, SAMPLE_RATE)

    def _pause_for(self, error: Exception) -> None:
        if isinstance(error, httpx.HTTPStatusError):
            status = error.response.status_code
            detail = _detail(error.response)
            if status in (401, 403) or "quota" in detail:
                self._paused_until = float("inf")
                logger.error(f"ElevenLabs refused the request ({status} {detail}); using the fallback voice until restart")
                return
            logger.warning(f"ElevenLabs error {status} {detail}; fallback voice for {RETRY_AFTER_S:.0f} s")
        else:
            logger.warning(f"ElevenLabs unreachable ({type(error).__name__}); fallback voice for {RETRY_AFTER_S:.0f} s")
        self._paused_until = self._clock() + RETRY_AFTER_S

    async def synthesize(self, text: str) -> Optional[bytes]:
        """WAV bytes for `text`, or None for empty text or when no engine can speak."""
        if not text or not text.strip():
            return None
        text = text[:MAX_CHARS]
        if not self.cloud_paused:
            try:
                return await self._render(text)
            except Exception as e:
                self._pause_for(e)
        if self.fallback is None:
            return None
        return await self.fallback.synthesize(text)

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        """One WAV per sentence, in order. Failed sentences are skipped."""
        for sentence in split_sentences((text or "")[:MAX_CHARS]):
            audio = await self.synthesize(sentence)
            if audio:
                yield audio

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


def _detail(response: httpx.Response) -> str:
    """The `detail.status` code ElevenLabs puts in error bodies, e.g. quota_exceeded."""
    try:
        detail = response.json().get("detail", "")
    except Exception:
        return ""
    if isinstance(detail, dict):
        return str(detail.get("status") or detail.get("message") or "")
    return str(detail)[:80]


def pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Raw 16-bit little-endian mono PCM -> WAV bytes."""
    import io
    import wave

    if len(pcm) % 2:
        pcm = pcm[:-1]  # a cut-off final sample would misalign the frame
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return out.getvalue()
