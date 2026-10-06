"""Always listening for Gautam singing - and playing what he sings.

His choices (2026-10-04): always listening; lyrics + Shazam + ACRCloud; plays
on YouTube; no confirmation.

Where the audio comes from: nowhere new. The voice loop already records every
utterance and transcribes it locally for the wake word; the ones that were
not addressed to JARVIS are offered here (`VoiceLoop.on_ambient`). No extra
microphone stream, no extra transcription.

Guards - each one pinned by a test:
* the PC is already playing sound (Windows peak meter via pycaw) -> nothing;
  a song JARVIS started must never trigger itself;
* 10 minutes of cooldown after each auto-play;
* one recognition at a time;
* when the voice lock is on, the singer must be Gautam (`owner_check`);
* nothing reaches Shazam or ACRCloud until the *local* singing detector has
  fired - ambient audio does not leave the machine to be classified;
* `JARVIS_SONG_LISTEN=0`, or "stop listening for songs", turns it off.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

import numpy as np

logger = logging.getLogger("jarvis.music.listener")

SAMPLE_RATE = 16000
COOLDOWN_S = 600.0
PLAYING_PEAK = 0.01
#: Below this the recogniser is guessing: nothing plays, it keeps listening.
#: (Gautam's calibration song, before the rewrite, would have auto-played
#: "Here Without You" on five generic words - a wrong song is worse than none.)
PLAY_CONFIDENCE = 0.55
#: A not-sure clip is kept this long and joined with the next singing...
CARRY_S = 60.0
#: ...up to this much audio in all.
MAX_CLIP_S = 25.0


class SystemAudioMeter:
    """Is the PC making sound right now? Windows' own output peak meter.

    None when the meter cannot be read; callers then rely on the cooldown.
    Created and read on the event-loop thread only (COM apartments).
    """

    def __init__(self) -> None:
        self._meter: Any = None
        self._failed = False

    def peak(self) -> Optional[float]:
        if self._failed:
            return None
        try:
            if self._meter is None:
                from ..voice.stack import ensure_pylib

                ensure_pylib()
                from ctypes import POINTER, cast

                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import IAudioMeterInformation
                from pycaw.utils import AudioUtilities

                speakers = AudioUtilities.GetSpeakers()
                device = getattr(speakers, "_dev", speakers)
                interface = device.Activate(IAudioMeterInformation._iid_, CLSCTX_ALL, None)
                self._meter = cast(interface, POINTER(IAudioMeterInformation))
            return float(self._meter.GetPeakValue())
        except Exception as e:
            self._failed = True
            logger.warning(f"system audio meter unavailable, relying on the cooldown: {e}")
            return None

    def playing(self, threshold: float = PLAYING_PEAK) -> bool:
        peak = self.peak()
        return peak is not None and peak > threshold


def record_seconds(seconds: float) -> np.ndarray:  # pragma: no cover - hardware
    import sounddevice as sd

    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    return audio.reshape(-1)


class SongListener:
    def __init__(
        self,
        detector: Any,
        recognizer: Any,
        player: Any,
        *,
        meter: Any = None,
        owner_check: Optional[Callable[[Any], Awaitable[bool]]] = None,
        announce: Optional[Callable[[str], Any]] = None,
        pop: Optional[Callable[[str, bool], None]] = None,
        audit_path: Optional[Path] = None,
        cooldown_s: float = COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
        enabled: bool = True,
        blocked: Optional[Callable[[], bool]] = None,
        play_confidence: float = PLAY_CONFIDENCE,
    ) -> None:
        self.detector = detector
        #: True while JARVIS's emergency stop is engaged: nothing auto-plays.
        self.blocked = blocked or (lambda: False)
        self.play_confidence = play_confidence
        self.unsure = 0
        self._carry: Optional[Any] = None
        self._carry_at = 0.0
        self.recognizer = recognizer
        self.player = player
        self.meter = meter
        self.owner_check = owner_check
        self.announce = announce
        self.pop = pop
        self.audit_path = audit_path
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.enabled = enabled
        self.plays = 0
        self.misses = 0
        self.skipped_playing = 0
        self.not_owner = 0
        self.last_match: Any = None
        self.last_guess: Any = None
        self._last_play: Optional[float] = None
        self._busy = False

    def set_enabled(self, on: bool) -> str:
        self.enabled = bool(on)
        self.detector.reset()
        return "Listening for songs." if on else "Okay, I'll stop listening for songs."

    @property
    def in_cooldown(self) -> bool:
        return self._last_play is not None and self.clock() - self._last_play < self.cooldown_s

    async def on_ambient(self, audio: Any, transcript: str = "") -> Any:
        """Every unaddressed utterance comes through here."""
        if not self.enabled or self._busy or self.in_cooldown or self.blocked():
            return None
        if self.meter is not None and self.meter.playing():
            self.skipped_playing += 1
            self.detector.reset()
            return None
        clip = await asyncio.to_thread(self.detector.offer, audio)
        if clip is None:
            return None
        if self.owner_check is not None:
            try:
                mine = bool(await self.owner_check(clip))
            except Exception as e:
                logger.warning(f"singer check failed, ignoring: {e}")
                mine = False
            if not mine:
                self.not_owner += 1
                return None
        retry = self._carry is not None and self.clock() - self._carry_at <= CARRY_S
        if retry:
            # The last clip was not conclusive: judge it together with this one.
            clip = np.concatenate([self._carry, np.asarray(clip, np.float32)])[-int(MAX_CLIP_S * SAMPLE_RATE):]
        self._carry = None
        return await self._recognise_and_play(clip, "Heard you singing", passive=True, last_try=retry)

    async def identify_now(self, audio: Any) -> str:
        """For "Jarvis, what song is this?": no singing gate, no owner gate."""
        if self.blocked():
            return "The emergency stop is on, so I won't play anything."
        if self._busy:
            return "I'm already working out a song."
        match = await self._recognise_and_play(audio, "Heard it", passive=False, last_try=True)
        if match is None:
            guess = getattr(self.last_guess, "label", None)
            return f"I'm not sure. Maybe {guess}?" if guess else "I couldn't place that song."
        return f"That's {match.label}. Playing it."

    async def _recognise_and_play(self, clip: Any, lead: str, passive: bool, last_try: bool = False) -> Any:
        self._busy = True
        self.last_guess = None
        try:
            self._pop(f"{lead} · finding the song…")
            match = await self.recognizer.identify(clip)
            if match is None:
                self.misses += 1
                self._pop(f"{lead} — couldn't place the song", idle=True)
                return None
            if match.confidence < self.play_confidence:
                self.unsure += 1
                self.last_guess = match
                if passive and not last_try:
                    # Not sure: keep this clip and listen for more singing.
                    self._carry, self._carry_at = np.asarray(clip, np.float32), self.clock()
                    self._pop(f"Not sure yet ({match.confidence:.0%} {match.title}) — keep singing")
                else:
                    self._pop(f"Couldn't be sure — best guess {match.label} ({match.confidence:.0%})",
                              idle=True)
                logger.info(f"song not played: {match.label} at {match.confidence:.0%} "
                            f"< {self.play_confidence:.0%}")
                return None
            if self.blocked():
                self._pop("Emergency stop is on — not playing", idle=True)
                return None
            url = await asyncio.to_thread(self.player.play, match)
            if url is None:
                self.misses += 1
                self._pop(f"Found {match.label}, but no video to play", idle=True)
                return None
            self._last_play = self.clock()
            self.plays += 1
            self.last_match = match
            self._pop(f"{lead} · Playing {match.label} ({match.confidence:.0%})")
            self._audit(match, url)
            if passive and self.announce is not None:
                said = self.announce(f"Playing {match.title}, boss.")
                if asyncio.iscoroutine(said):
                    await said
            return match
        except Exception as e:
            self.misses += 1
            logger.warning(f"song recognition failed: {e}")
            self._pop(f"{lead} — couldn't place the song", idle=True)
            return None
        finally:
            self._busy = False

    def _pop(self, detail: str, idle: bool = False) -> None:
        if self.pop is None:
            return
        try:
            self.pop(detail, idle)
        except Exception as e:
            logger.debug(f"island pop failed: {e}")

    def _audit(self, match: Any, url: str) -> None:
        if self.audit_path is None:
            return
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as out:
                # Same shape as every other line in logs/audit.log.
                out.write(json.dumps({
                    "ts": datetime.now().isoformat(timespec="seconds"), "event": "song_autoplay",
                    "tool": "youtube",
                    "detail": f"{match.label} via {match.source} ({match.confidence:.2f}) {url}",
                }) + "\n")
        except OSError as e:
            logger.debug(f"audit write failed: {e}")

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "recognizers": getattr(self.recognizer, "names", []),
            "plays": self.plays,
            "misses": self.misses,
            "skipped_while_playing": self.skipped_playing,
            "not_owner": self.not_owner,
            "in_cooldown": self.in_cooldown,
            "last": getattr(self.last_match, "label", None),
        }
