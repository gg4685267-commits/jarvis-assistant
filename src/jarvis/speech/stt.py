"""JARVIS Speech-to-Text - Audio transcription."""

import logging
import io
from typing import Optional

import numpy as np
from openai import AsyncOpenAI


logger = logging.getLogger(__name__)


class SpeechToText:
    """OpenAI Whisper/gpt-4o-transcribe client."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-transcribe",
        language: str = "en",
    ):
        self.api_key = api_key
        self.model = model
        self.language = language
        self.client = AsyncOpenAI(api_key=api_key)
        self.logger = logging.getLogger("jarvis.speech.stt")

    async def transcribe(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
    ) -> Optional[str]:
        """Transcribe audio to text."""
        if audio_data is None or len(audio_data) == 0:
            self.logger.warning("Empty audio data")
            return None

        try:
            # Convert numpy array to WAV bytes
            import wave

            audio_bytes = io.BytesIO()
            with wave.open(audio_bytes, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                # Convert float32 to int16
                audio_int16 = (audio_data.flatten() * 32767).astype(np.int16)
                wav_file.writeframes(audio_int16.tobytes())

            audio_bytes.seek(0)

            # Send to OpenAI
            transcript = await self.client.audio.transcriptions.create(
                model=self.model,
                file=("audio.wav", audio_bytes, "audio/wav"),
                language=self.language,
            )

            text = transcript.text
            self.logger.debug(f"STT: {len(audio_data)} samples -> '{text}'")
            return text

        except Exception as e:
            self.logger.error(f"STT error: {e}")
            return None

    def get_supported_languages(self) -> list:
        """Get supported languages."""
        return ["en", "es", "fr", "de", "it", "pt", "nl", "ru", "zh", "ja", "ko", "ar", "hi"]
