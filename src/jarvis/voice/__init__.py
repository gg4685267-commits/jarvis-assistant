"""The voice runtime: a persistent loop, not a drawer of unused classes.

`runtime.VoiceLoop` is the entry point. Everything else here is one stage of
its pipeline, kept separate so each can be tested without a microphone:
`vad` decides whether anyone is speaking, `wake` decides whether they were
speaking to JARVIS, `commands` decides where the words go, and `player` makes
the reply interruptible.
"""

from __future__ import annotations

from .commands import (
    RouteKind,
    VoiceCommandRouter,
    VoiceIntent,
    VoiceRoute,
    clean,
    strip_wake_word,
)
from .player import AudioPlayer, PlaybackResult, decode_wav
from .runtime import (
    SoundDeviceMicrophone,
    TurnLatency,
    VoiceLoop,
    VoiceLoopConfig,
    VoicePhase,
    VoiceTurn,
)
from .vad import (
    FRAME_MS,
    FRAME_SAMPLES,
    SAMPLE_RATE,
    SegmentEvent,
    SpeechSegmenter,
    StreamingVAD,
    VadBackend,
    VadConfig,
)
from .wake import WakeConfig, WakeDecision, WakeResult, WakeWordDetector, normalise

__all__ = [
    "AudioPlayer",
    "FRAME_MS",
    "FRAME_SAMPLES",
    "PlaybackResult",
    "RouteKind",
    "SAMPLE_RATE",
    "SegmentEvent",
    "SoundDeviceMicrophone",
    "SpeechSegmenter",
    "StreamingVAD",
    "TurnLatency",
    "VadBackend",
    "VadConfig",
    "VoiceCommandRouter",
    "VoiceIntent",
    "VoiceLoop",
    "VoiceLoopConfig",
    "VoicePhase",
    "VoiceRoute",
    "VoiceTurn",
    "WakeConfig",
    "WakeDecision",
    "WakeResult",
    "WakeWordDetector",
    "clean",
    "decode_wav",
    "normalise",
    "strip_wake_word",
]
