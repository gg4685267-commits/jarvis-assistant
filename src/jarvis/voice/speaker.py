"""Is this Gautam speaking? Speaker verification as JARVIS's voice lock.

Chosen by Gautam on 2026-10-04: the SpeechBrain ECAPA-TDNN model
(`speechbrain/spkrec-ecapa-voxceleb`, 85 MB, downloaded once into
`data/models/spkrec-ecapa`, offline after that), and **a voice that is not
his is ignored entirely** - no command runs, the island does not open.

How it works: the model turns ~2 s of speech into a 192-number embedding.
Enrollment averages a few of his phrases into one voiceprint
(`data/voiceprint.json`); verification is the cosine similarity between a new
utterance and that voiceprint. Measured here: 2.7 s to load, ~160 ms per
2-second utterance on the CPU.

What this is not: proof against a recording of his voice played back to the
microphone. It stops other people in the room from commanding JARVIS; it is
not a password. Typed and hotkey commands are not gated - they need hands on
this keyboard, which is a stronger check than a voice.

No voiceprint means no lock, said loudly at startup: locking Gautam out of
his own assistant because he has not enrolled yet would be the wrong failure.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

logger = logging.getLogger("jarvis.voice.speaker")

SAMPLE_RATE = 16000
MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"

#: Cosine similarity at or above which a voice is accepted. ECAPA on
#: VoxCeleb puts same-speaker pairs mostly above 0.5 and different speakers
#: mostly below 0.25; SpeechBrain's own verification default is 0.25. 0.40
#: leans toward refusing a stranger over admitting one, at the cost of
#: occasionally asking Gautam to repeat himself. Recalibrated per enrollment
#: from his own phrases (see `suggested_threshold`).
DEFAULT_THRESHOLD = 0.40

#: Shorter than this, an embedding is too noisy to trust either way.
MIN_SECONDS = 0.8

Embedder = Callable[[Any], List[float]]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def mean_vector(vectors: Sequence[Sequence[float]]) -> List[float]:
    if not vectors:
        raise ValueError("no vectors to average")
    size = len(vectors[0])
    totals = [0.0] * size
    for vector in vectors:
        for i, value in enumerate(vector):
            totals[i] += value
    return [t / len(vectors) for t in totals]


def suggested_threshold(enrolled: Sequence[Sequence[float]], floor: float = DEFAULT_THRESHOLD) -> float:
    """A threshold fitted to how consistent his own phrases are.

    Each enrollment phrase is scored against the voiceprint built from the
    *others*. The weakest of those genuine scores, minus a margin, is how
    low his real voice goes; the threshold never drops below `floor`, so a
    sloppy enrollment cannot make the lock easy to pass.
    """
    if len(enrolled) < 3:
        return floor
    scores = []
    for i, phrase in enumerate(enrolled):
        rest = [v for j, v in enumerate(enrolled) if j != i]
        scores.append(cosine(phrase, mean_vector(rest)))
    return max(floor, round(min(scores) - 0.10, 3))


@dataclass
class Verdict:
    accepted: bool
    score: float
    threshold: float
    reason: str = ""


class SpeakerVerifier:
    """Enrollment and verification against one stored voiceprint."""

    def __init__(
        self,
        store: Path,
        *,
        model_dir: Optional[Path] = None,
        embedder: Optional[Embedder] = None,
    ) -> None:
        self.store = store
        self.model_dir = model_dir or store.parent / "models" / "spkrec-ecapa"
        self._embedder = embedder
        self._model: Any = None
        self._lock = threading.Lock()
        self.voiceprint: Optional[List[float]] = None
        self.threshold = DEFAULT_THRESHOLD
        self.accepted = 0
        self.rejected = 0
        self.load()

    # ---- model ------------------------------------------------------------

    @staticmethod
    def available() -> bool:
        import importlib.util

        return importlib.util.find_spec("speechbrain") is not None

    def _load_model(self) -> Any:
        with self._lock:
            if self._model is None:
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    from speechbrain.inference.speaker import EncoderClassifier
                    from speechbrain.utils.fetching import LocalStrategy

                    # COPY, not the default SYMLINK: symlinks need Developer
                    # Mode or admin on Windows and the fetch fails without them.
                    self._model = EncoderClassifier.from_hparams(
                        source=MODEL_SOURCE,
                        savedir=str(self.model_dir),
                        run_opts={"device": "cpu"},
                        local_strategy=LocalStrategy.COPY,
                    )
        return self._model

    def warm(self) -> None:
        """Load the model now, so the first command does not pay 2.7 s."""
        if self._embedder is None:
            self._load_model()

    def embed(self, audio: Any) -> List[float]:
        if self._embedder is not None:
            return list(self._embedder(audio))
        import numpy as np
        import torch

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        model = self._load_model()
        with torch.no_grad():
            vector = model.encode_batch(torch.from_numpy(samples).unsqueeze(0))
        return vector.reshape(-1).tolist()

    # ---- voiceprint -------------------------------------------------------

    @property
    def enrolled(self) -> bool:
        return self.voiceprint is not None

    def enroll(self, phrases: Sequence[Any]) -> float:
        """Build and save the voiceprint. Returns the threshold chosen."""
        usable = [p for p in phrases if _seconds(p) >= MIN_SECONDS]
        if len(usable) < 3:
            raise ValueError("need at least 3 phrases of a second or more to enroll")
        vectors = [self.embed(p) for p in usable]
        self.voiceprint = mean_vector(vectors)
        self.threshold = suggested_threshold(vectors)
        self.save(len(usable))
        return self.threshold

    def verify(self, audio: Any) -> Verdict:
        if self.voiceprint is None:
            return Verdict(True, 0.0, self.threshold, "no voiceprint enrolled")
        if _seconds(audio) < MIN_SECONDS:
            self.rejected += 1
            return Verdict(False, 0.0, self.threshold, "too short to recognise")
        score = cosine(self.embed(audio), self.voiceprint)
        accepted = score >= self.threshold
        if accepted:
            self.accepted += 1
        else:
            self.rejected += 1
        return Verdict(accepted, round(score, 3), self.threshold, "" if accepted else "voice not recognised")

    def load(self) -> bool:
        if not self.store.is_file():
            return False
        try:
            data = json.loads(self.store.read_text(encoding="utf-8"))
            self.voiceprint = [float(v) for v in data["voiceprint"]]
            self.threshold = float(data.get("threshold", DEFAULT_THRESHOLD))
            return True
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning(f"voiceprint unreadable, voice lock off: {e}")
            self.voiceprint = None
            return False

    def save(self, phrases: int) -> None:
        payload = {
            "model": MODEL_SOURCE,
            "threshold": self.threshold,
            "phrases": phrases,
            "voiceprint": [round(v, 6) for v in self.voiceprint or []],
        }
        self.store.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self.store)

    def forget(self) -> None:
        self.voiceprint = None
        self.threshold = DEFAULT_THRESHOLD
        try:
            self.store.unlink()
        except FileNotFoundError:
            pass

    def stats(self) -> dict:
        return {
            "enrolled": self.enrolled,
            "threshold": self.threshold,
            "accepted": self.accepted,
            "rejected": self.rejected,
        }


def _seconds(audio: Any) -> float:
    try:
        return len(audio) / SAMPLE_RATE
    except TypeError:
        return 0.0
