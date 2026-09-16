"""JARVIS Text-to-Speech - Speech synthesis."""

import asyncio
import logging
from typing import Optional

from openai import AsyncOpenAI


logger = logging.getLogger(__name__)


class TextToSpeech:
    """OpenAI TTS client for speech synthesis."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini-tts",
        voice: str = "alloy",
        response_format: str = "wav",
    ):
        self.api_key = api_key
        self.model = model
        self.voice = voice
        # WAV, not the provider's MP3 default: decoding MP3 needs soundfile,
        # which is declared in requirements.txt but is not always installed -
        # and a mute assistant is a worse failure than a larger audio buffer.
        self.response_format = response_format
        self.client = AsyncOpenAI(api_key=api_key)
        self.logger = logging.getLogger("jarvis.speech.tts")

    async def synthesize(self, text: str) -> Optional[bytes]:
        """Synthesize text to speech, return audio bytes."""
        if not text or len(text.strip()) == 0:
            return None

        try:
            # Limit text length to avoid API limits
            text = text[:4096]

            response = await self.client.audio.speech.create(
                model=self.model,
                voice=self.voice,
                input=text,
                response_format=self.response_format,
            )

            audio_bytes = response.content
            self.logger.debug(f"TTS: {len(text)} chars -> {len(audio_bytes)} bytes")
            return audio_bytes

        except Exception as e:
            self.logger.error(f"TTS error: {e}")
            return None

    def get_available_voices(self) -> list:
        """Get available voices."""
        return ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
