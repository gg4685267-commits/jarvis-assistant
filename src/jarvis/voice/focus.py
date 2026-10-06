"""Owner focus: when someone else talks over Gautam, hear only Gautam.

His brief: "if it detects another voice, do not focus on them - ignore the
background voice, focus on him." No cloud model can know which voice is
his; his voiceprint can. So, after the wake word fires (room conversation
that never addressed JARVIS is never embedded):

1. the utterance is cut into 1.5 s windows, 0.5 s apart, embedded in one
   ECAPA batch;
2. windows that match one of his spoken voiceprints are kept, the rest are
   muted (30 ms fades, so no clicks reach the transcriber);
3. the voice loop re-transcribes the gated audio, so the command holds only
   his words, and the lock verifies the gated audio.

Granularity is a window: a stranger's word inside one of his windows
survives. Mostly-someone-else (<= 30% kept) is treated as not him.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Sequence

import numpy as np

SAMPLE_RATE = 16000
#: Kept share at or under which the utterance counts as someone else's.
FOCUS_MIN_KEPT = 0.30
#: A window quieter than this share of the loudest one is silence, not a voice.
SPEECH_RATIO = 0.10
#: ...and anything under this RMS is silence whatever the loudest window was.
SILENCE_RMS = 1e-3


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0


@dataclass
class FocusResult:
    audio: np.ndarray
    kept_fraction: float
    windows: int
    muted: int

    @property
    def changed(self) -> bool:
        return self.muted > 0


class OwnerFocus:
    def __init__(
        self,
        embed_batch: Callable[[List[np.ndarray]], Any],
        centroids: Sequence[Sequence[float]],
        threshold: float,
        *,
        window_s: float = 1.5,
        hop_s: float = 0.5,
        fade_ms: float = 30.0,
        sample_rate: int = SAMPLE_RATE,
        warm: Callable[[], None] = lambda: None,
    ) -> None:
        self.embed_batch = embed_batch
        #: Loads the embedder ahead of the first command. Seen 2026-10-04: in
        #: test mode nothing else loaded WeSpeaker, so the first focused
        #: command paid ~3 s of model load before "open WhatsApp" ran.
        self.warm = warm
        self.centroids = [np.asarray(c, np.float32) for c in centroids]
        self.threshold = float(threshold)
        self.window = int(window_s * sample_rate)
        self.hop = int(hop_s * sample_rate)
        self.fade = max(1, int(fade_ms * sample_rate / 1000))
        self.runs = 0
        self.gated = 0

    def isolate(self, audio: Any) -> FocusResult:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        # One window's worth (plus a hop) cannot be split usefully: the lock
        # judges it whole.
        if len(x) < self.window + self.hop or not self.centroids:
            return FocusResult(x, 1.0, 1, 0)
        self.runs += 1
        starts = list(range(0, len(x) - self.window + 1, self.hop))
        if starts[-1] != len(x) - self.window:
            starts.append(len(x) - self.window)
        # Only windows with speech in them can be "someone else". Seen live
        # 2026-10-04: the silence around every command scored as not-him, so
        # focus "muted other voices" on every command and paid a second
        # transcription each time. Silence is now left alone and not embedded.
        levels = np.array([np.sqrt(np.mean(x[s:s + self.window] ** 2)) for s in starts])
        speech = levels >= max(SPEECH_RATIO * float(levels.max()), SILENCE_RMS)
        spoken = [s for s, voiced in zip(starts, speech) if voiced]
        if not spoken:
            return FocusResult(x, 1.0, len(starts), 0)
        vectors = np.asarray(self.embed_batch([x[s:s + self.window] for s in spoken]))
        mine = {s: max(_cosine(v, c) for c in self.centroids) >= self.threshold
                for s, v in zip(spoken, vectors)}

        mask = np.zeros(len(x), dtype=np.float32)
        for start in starts:
            if mine.get(start, True):  # his speech, or silence
                mask[start:start + self.window] = 1.0
        muted = sum(1 for ok in mine.values() if not ok)
        # Share of the *speech* that is his - silence counts for neither side.
        kept = 1.0 - muted / len(spoken)
        if muted == 0:
            return FocusResult(x, 1.0, len(starts), 0)
        self.gated += 1
        ramp = np.ones(self.fade, np.float32) / self.fade
        # Edge-padded so the clip's own start and end are not faded in/out.
        padded = np.pad(mask, (self.fade, self.fade), mode="edge")
        gain = np.clip(np.convolve(padded, ramp, mode="same")[self.fade:-self.fade], 0.0, 1.0)
        return FocusResult((x * gain).astype(np.float32), kept, len(starts), muted)

    def stats(self) -> dict:
        return {"runs": self.runs, "gated": self.gated, "threshold": round(self.threshold, 3)}
