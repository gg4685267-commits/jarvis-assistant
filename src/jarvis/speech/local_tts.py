"""Speech synthesis on this machine, with the voices Windows already has.

Uses WinRT `Windows.Media.SpeechSynthesis` through `winsdk` (already a
dependency, for OCR). No download, no key, nothing leaves the machine.

Measured here: a full sentence synthesizes in 23-37 ms, against a network
round trip plus generation for the cloud path - which also cannot run at all
without OPENAI_API_KEY, the state this machine was in when this was written.
The cloud voice sounds better; this one answers immediately and always.

Same interface as `speech.tts.TextToSpeech`: `await synthesize(text)` returns
WAV bytes or None, so `VoiceLoop.say` and `AudioPlayer` need no changes.

Voices are whatever Windows has installed (here: David, Zira, Mark, en-US).
A Hindi voice needs the Windows Hindi speech pack; once installed it is
picked up by `voice="hi-IN"` with no code change.
"""

from __future__ import annotations

import logging
from typing import List, Optional

logger = logging.getLogger("jarvis.speech.local_tts")

#: Longest text spoken in one go. A reply longer than this is a document,
#: not something to read aloud.
MAX_CHARS = 4096


def available() -> bool:
    """Whether WinRT speech synthesis can be imported here."""
    try:
        from winsdk.windows.media.speechsynthesis import SpeechSynthesizer  # noqa: F401

        return True
    except Exception:
        return False


def installed_voices() -> List[str]:
    """'Microsoft Zira | en-US' for every installed voice."""
    from winsdk.windows.media.speechsynthesis import SpeechSynthesizer

    return [f"{v.display_name} | {v.language}" for v in SpeechSynthesizer.all_voices]


class WindowsTextToSpeech:
    """Local TTS through WinRT.

    `voice` picks an installed voice by a case-insensitive substring of its
    name or language tag ("zira", "en-US", "hi-IN"); no match keeps the system
    default. `rate` is WinRT's speaking rate, 0.5-6.0, 1.0 normal.
    """

    def __init__(self, voice: str = "", rate: float = 1.0) -> None:
        from winsdk.windows.media.speechsynthesis import SpeechSynthesizer

        self._synth = SpeechSynthesizer()
        self.voice = self._pick_voice(voice)
        if self.voice is not None:
            self._synth.voice = self.voice
        try:
            self._synth.options.speaking_rate = max(0.5, min(6.0, float(rate)))
        except Exception as e:  # older Windows builds lack options
            logger.debug(f"speaking rate not settable: {e}")
        self.logger = logging.getLogger("jarvis.speech.local_tts")

    @staticmethod
    def _pick_voice(wanted: str):
        from winsdk.windows.media.speechsynthesis import SpeechSynthesizer

        wanted = (wanted or "").strip().lower()
        if not wanted:
            return None
        for v in SpeechSynthesizer.all_voices:
            if wanted in v.display_name.lower() or wanted == v.language.lower():
                return v
        logger.warning(f"no installed voice matches {wanted!r}; using the default")
        return None

    @property
    def voice_name(self) -> str:
        try:
            return self._synth.voice.display_name
        except Exception:
            return "unknown"

    async def synthesize(self, text: str) -> Optional[bytes]:
        """WAV bytes for `text`, or None for empty text or a failure."""
        if not text or not text.strip():
            return None
        try:
            from winsdk.windows.storage.streams import DataReader

            stream = await self._synth.synthesize_text_to_stream_async(text[:MAX_CHARS])
            size = int(stream.size)
            reader = DataReader(stream.get_input_stream_at(0))
            await reader.load_async(size)
            buffer = bytearray(size)
            reader.read_bytes(buffer)
            return bytes(buffer)
        except Exception as e:
            self.logger.error(f"local TTS failed: {e}")
            return None
