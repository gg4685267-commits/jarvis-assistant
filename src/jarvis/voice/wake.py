"""Local wake-word detection, with the courage to stay idle when unsure.

The wake word exists to protect two budgets. Transcribing every ambient sound
burns either a model load or an API call, and reasoning about every overheard
sentence burns a planner call - so the gate has to be cheap, and it has to sit
in front of both. VAD (see `vad.py`) already rejects silence for free; this
module rejects *speech that was not addressed to JARVIS*, which is the harder
half.

How it decides, in order of how much it trusts the evidence:

    transcript starts with the wake phrase   -> strongest; someone addressed it
    transcript contains the wake phrase      -> strong
    a fuzzy window matches the wake phrase   -> weaker, and weaker still the
                                                later in the sentence it sits

Fuzziness is not optional: a small local model transcribing two syllables of
noisy speech produces "jarvis", "jervis", "service" and "java" for the same
utterance, and an exact-match gate would simply never fire. `difflib` is
enough for a two-word phrase and costs microseconds.

Three outcomes, not two. Between "yes" and "no" sits UNCERTAIN, which stays
idle on purpose: a false activation makes JARVIS interrupt a conversation it
was not part of, which is worse than missing a wake word the user can simply
repeat.

Nothing here uploads audio. If no local transcriber is available the detector
reports itself unavailable and says why, rather than quietly routing the room
to a cloud API.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

logger = logging.getLogger("jarvis.voice.wake")

_PUNCT = re.compile(r"[^\w\s]+", re.UNICODE)
_SPACE = re.compile(r"\s+")

#: Wake segments are short by nature. A transcript far longer than a wake
#: phrase plus a command is a conversation, not an address.
AMBIENT_WORD_COUNT = 14


class WakeDecision(str, Enum):
    DETECTED = "detected"
    UNCERTAIN = "uncertain"
    REJECTED = "rejected"
    UNAVAILABLE = "unavailable"


@dataclass
class WakeConfig:
    """Persisted so the wake word is configured once, not recompiled."""

    words: Tuple[str, ...] = ("jarvis", "hey jarvis")
    #: At or above this, wake. Tuned for a small local model's spelling.
    threshold: float = 0.82
    #: Below this, reject outright. Between the two, stay idle.
    uncertain_floor: float = 0.62
    enabled: bool = True
    #: Longest audio worth spending a local transcription on for a wake check.
    max_segment_s: float = 3.0

    def to_dict(self) -> dict:
        return {
            "words": list(self.words),
            "threshold": self.threshold,
            "uncertain_floor": self.uncertain_floor,
            "enabled": self.enabled,
            "max_segment_s": self.max_segment_s,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WakeConfig":
        words = tuple(str(w).strip().lower() for w in data.get("words", ()) if str(w).strip())
        return cls(
            words=words or ("jarvis", "hey jarvis"),
            threshold=float(data.get("threshold", 0.82)),
            uncertain_floor=float(data.get("uncertain_floor", 0.62)),
            enabled=bool(data.get("enabled", True)),
            max_segment_s=float(data.get("max_segment_s", 3.0)),
        )


@dataclass
class WakeResult:
    """The decision, plus everything needed to explain or tune it."""

    decision: WakeDecision
    confidence: float = 0.0
    matched: Optional[str] = None
    transcript: str = ""
    #: What the user said *after* the wake word, if anything. When this is
    #: non-empty the loop can skip a whole listen-and-transcribe round trip.
    command: str = ""
    reason: str = ""

    @property
    def woke(self) -> bool:
        return self.decision is WakeDecision.DETECTED


def normalise(text: str) -> str:
    """Fold a transcript to comparable tokens: case, accents, punctuation."""
    folded = unicodedata.normalize("NFKD", str(text or ""))
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    folded = _PUNCT.sub(" ", folded.lower())
    return _SPACE.sub(" ", folded).strip()


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


class WakeWordDetector:
    """Decides whether an utterance was addressed to JARVIS."""

    def __init__(
        self,
        config: Optional[WakeConfig] = None,
        transcriber: Any = None,
        path: Optional[Path] = None,
    ):
        self.config = config or WakeConfig()
        self.transcriber = transcriber
        self.path = Path(path) if path else None
        self.logger = logger
        self.detections = 0
        self.rejections = 0
        self.uncertain = 0
        #: Reported by the caller when a wake turned out to be wrong, so the
        #: false-activation rate is measured rather than assumed.
        self.false_activations = 0

        if self.path and self.path.exists():
            self.load()

    # ---- availability ------------------------------------------------------

    def available(self) -> Tuple[bool, str]:
        """Whether wake detection can run, and why not when it cannot."""
        if not self.config.enabled:
            return False, "wake word disabled in configuration"
        if self.transcriber is None:
            return False, (
                "no local transcriber; wake detection needs faster-whisper so "
                "ambient audio never leaves this machine"
            )
        return True, "local wake detection ready"

    # ---- the decision ------------------------------------------------------

    def match_text(self, text: str) -> WakeResult:
        """Score a transcript against the wake phrases. Pure and testable."""
        transcript = normalise(text)
        if not transcript:
            self.rejections += 1
            return WakeResult(WakeDecision.REJECTED, transcript="", reason="empty transcript")

        tokens = transcript.split()
        best_score, best_word, best_index, best_span = 0.0, None, -1, 0

        for phrase in self.config.words:
            wake = normalise(phrase)
            if not wake:
                continue
            score, index, span = self._score(transcript, tokens, wake)
            if score > best_score:
                best_score, best_word, best_index, best_span = score, phrase, index, span

        ambient_penalty = 0.0
        if len(tokens) > AMBIENT_WORD_COUNT and best_index > 0:
            # Long sentence with the wake word buried in it: overheard speech.
            ambient_penalty = 0.25
        confidence = max(0.0, best_score - ambient_penalty)

        command = ""
        if best_index >= 0 and best_span:
            command = " ".join(tokens[best_index + best_span :]).strip()

        if confidence >= self.config.threshold:
            self.detections += 1
            self.logger.info(f"wake: {best_word!r} @ {confidence:.2f} - {transcript!r}")
            return WakeResult(
                WakeDecision.DETECTED, confidence, best_word, transcript, command,
                reason=f"matched {best_word!r}",
            )

        if confidence >= self.config.uncertain_floor:
            self.uncertain += 1
            self.logger.debug(f"wake uncertain @ {confidence:.2f}: {transcript!r}")
            return WakeResult(
                WakeDecision.UNCERTAIN, confidence, best_word, transcript,
                reason="below wake threshold; staying idle rather than guessing",
            )

        self.rejections += 1
        return WakeResult(
            WakeDecision.REJECTED, confidence, best_word, transcript,
            reason="no wake word",
        )

    def _score(
        self, transcript: str, tokens: Sequence[str], wake: str
    ) -> Tuple[float, int, int]:
        """Best score for one phrase, with where it matched and how wide."""
        span = max(1, len(wake.split()))

        if transcript.startswith(wake):
            return 1.0, 0, span
        if wake in transcript:
            # Somewhere in the middle: still an address, just less emphatic.
            index = len(transcript[: transcript.index(wake)].split())
            return 0.92, index, span
        if len(tokens) < span:
            return similarity(transcript, wake), 0, len(tokens)

        best, best_index = 0.0, -1
        for start in range(len(tokens) - span + 1):
            window = " ".join(tokens[start : start + span])
            ratio = similarity(window, wake)
            # A wake word is said first. Decay with distance from the start so
            # "...and I told him Jarvis was..." scores below "Jarvis, open...".
            ratio *= 1.0 - min(0.3, 0.08 * start)
            if ratio > best:
                best, best_index = ratio, start
        return best, best_index, span

    async def evaluate(self, audio: Any) -> WakeResult:
        """Transcribe a short segment locally, then decide."""
        ok, why = self.available()
        if not ok:
            return WakeResult(WakeDecision.UNAVAILABLE, reason=why)

        try:
            text = await self.transcriber.transcribe(audio)
        except Exception as e:
            self.logger.error(f"wake transcription failed: {e}")
            return WakeResult(WakeDecision.UNAVAILABLE, reason=f"transcription failed: {e}")

        return self.match_text(text or "")

    # ---- persistence -------------------------------------------------------

    def load(self) -> WakeConfig:
        try:
            self.config = WakeConfig.from_dict(json.loads(self.path.read_text("utf-8")))
            self.logger.info(f"wake config loaded: {list(self.config.words)}")
        except Exception as e:
            self.logger.warning(f"could not read wake config: {e}")
        return self.config

    def save(self) -> bool:
        if self.path is None:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.config.to_dict(), indent=2), "utf-8")
            return True
        except Exception as e:
            self.logger.warning(f"could not save wake config: {e}")
            return False

    def report_false_activation(self) -> None:
        """Called when a wake turned out to be wrong, to keep the rate honest."""
        self.false_activations += 1

    def stats(self) -> dict:
        total = self.detections + self.rejections + self.uncertain
        return {
            "words": list(self.config.words),
            "detections": self.detections,
            "rejections": self.rejections,
            "uncertain": self.uncertain,
            "false_activations": self.false_activations,
            "false_activation_rate": (
                round(self.false_activations / self.detections, 3) if self.detections else 0.0
            ),
            "evaluated": total,
        }
