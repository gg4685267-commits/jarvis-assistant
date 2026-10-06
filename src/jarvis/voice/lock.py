"""Voice lock v2: Gautam, recognised through a cold - and nobody else.

The cascade, cheapest first (spec 4.4, 7.3, 8):

1. Front-end: rumble, hum and ticks out (voice/frontend.py), a few ms.
2. Two speaker networks in parallel - ECAPA and WeSpeaker - each scored
   against his voiceprints: normal, one per vocal state (his acted ones and
   simulated colds), and a slowly-adapting "recent" one. Best match wins.
   * both at or above their fast thresholds -> ACCEPT (the everyday case);
   * either below its floor                  -> REJECT (someone else).
   The fast thresholds sit above every impostor score calibration saw, so
   this path admits nobody calibration could find.
3. The grey zone between - his voice changed, or a lookalike - runs the
   structural resonance check (GMM-UBM on LPC cepstra + formants, and tract
   length) and fuses it with the embedding scores in a calibrated SVM.
   ACCEPT iff that probability clears the point chosen for <= 0.2% impostor
   acceptance AND, when the word was found, the way he said "Jarvis" matches
   his templates (DTW).

**Fail closed, always.** A missing D: drive, a profile whose HMAC fails, a
model that will not decrypt or throws: every one rejects (the face fallback
in the voice loop still runs afterwards). The lock never opens on an error.

Same surface as v1's SpeakerVerifier (`enrolled`, `verify`, `threshold`,
`warm`, `stats`, `forget`), so the voice loop takes either.
"""

from __future__ import annotations

import json
import logging
import math
import os
import pickle
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cadence import WakeTemplates, cut, locate_wake_word, mfcc_frames
from .frontend import Frontend
from .fusion import FusionModel
from .structural import StructuralModel, frame_features
from .vault import Vault, VaultError
from .vocal_profile import vocal_tract_length_cm

logger = logging.getLogger("jarvis.voice.lock")

PROFILE_VERSION = 2
SAMPLE_RATE = 16000
MIN_SECONDS = 0.8
#: Eight seconds identify a speaker; more only costs time (13 s took 522 ms).
MAX_VERIFY_SECONDS = 8.0
MODELS = ("ecapa", "wespeaker")
#: An accept must clear the fast thresholds by this much before it may teach
#: the "recent" voiceprint, so a near-miss never trains the lock.
REMEMBER_MARGIN = 0.10
RECENT_LIMIT = 20
SAVE_EVERY_S = 600.0


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0


def read_version(store: Path) -> int:
    """2 for a v2 profile, 1 for v1, 0 for missing or unreadable."""
    try:
        return int(json.loads(Path(store).read_text("utf-8")).get("version", 1))
    except Exception:
        return 0


@dataclass
class Thresholds:
    ecapa_fast: float
    wespeaker_fast: float
    ecapa_floor: float
    wespeaker_floor: float
    p_accept: float
    singing: float
    dtw: float = math.inf

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {k: (None if math.isinf(v) else float(v)) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Thresholds":
        return cls(**{k: (math.inf if v is None else float(v)) for k, v in data.items()})


@dataclass
class LockModels:
    centroids: Dict[str, Dict[str, np.ndarray]]
    structural: Optional[StructuralModel] = None
    fast: Optional[FusionModel] = None
    full: Optional[FusionModel] = None
    templates: Optional[WakeTemplates] = None
    vtl_mean: float = 0.0
    vtl_sd: float = 1.0

    def to_bytes(self) -> bytes:
        """One npz of plain arrays: no pickled objects, so loading runs no code."""
        import io

        arrays: Dict[str, np.ndarray] = {
            "vtl": np.array([self.vtl_mean, self.vtl_sd], np.float64),
        }
        for model, centroids in self.centroids.items():
            for label, vector in centroids.items():
                arrays[f"c__{model}__{label}"] = np.asarray(vector, np.float32)
        for name, part in (("structural", self.structural), ("fast", self.fast),
                           ("full", self.full), ("templates", self.templates)):
            if part is not None:
                arrays[f"b__{name}"] = np.frombuffer(part.to_bytes(), dtype=np.uint8)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "LockModels":
        import io

        if data[:2] == b"PK":  # npz (zip): the current format
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                centroids: Dict[str, Dict[str, np.ndarray]] = {}
                parts: Dict[str, bytes] = {}
                for key in z.files:
                    if key.startswith("c__"):
                        _, model, label = key.split("__", 2)
                        centroids.setdefault(model, {})[label] = np.asarray(z[key], np.float32)
                    elif key.startswith("b__"):
                        parts[key[3:]] = z[key].tobytes()
                vtl = z["vtl"]
            return cls(
                centroids=centroids,
                structural=StructuralModel.from_bytes(parts["structural"]) if "structural" in parts else None,
                fast=FusionModel.from_bytes(parts["fast"]) if "fast" in parts else None,
                full=FusionModel.from_bytes(parts["full"]) if "full" in parts else None,
                templates=WakeTemplates.from_bytes(parts["templates"]) if "templates" in parts else None,
                vtl_mean=float(vtl[0]), vtl_sd=float(vtl[1]),
            )
        # Profiles built before 2026-10-04 23:00 were pickled. Only ever bytes
        # the vault authenticated (AES-GCM); re-saved as npz on the next save.
        raw = pickle.loads(data)
        return cls(
            centroids={m: {k: np.asarray(v, np.float32) for k, v in c.items()}
                       for m, c in raw["centroids"].items()},
            structural=StructuralModel.from_bytes(raw["structural"]) if raw.get("structural") else None,
            fast=FusionModel.from_bytes(raw["fast"]) if raw.get("fast") else None,
            full=FusionModel.from_bytes(raw["full"]) if raw.get("full") else None,
            templates=WakeTemplates.from_bytes(raw["templates"]) if raw.get("templates") else None,
            vtl_mean=float(raw.get("vtl_mean", 0.0)),
            vtl_sd=float(raw.get("vtl_sd", 1.0)),
        )


@dataclass
class LockVerdict:
    accepted: bool
    score: float
    threshold: float
    reason: str = ""
    #: Calibrated probability it is him (the island's percentage).
    confidence: float = 0.0
    #: Which voiceprint matched: normal, a vocal state, or recent.
    condition: str = "normal"
    #: fast, structural, floor or closed - which part of the cascade decided.
    layer: str = "fast"
    scores: Dict[str, float] = field(default_factory=dict)


class ClosedLock:
    """Stands in when lock v2 cannot even be built: enrolled, and always refusing."""

    def __init__(self, reason: str) -> None:
        self.problem = reason
        self.enrolled = True
        self.threshold = 1.0
        self.rejected = 0

    def verify(self, audio: Any) -> LockVerdict:
        self.rejected += 1
        return LockVerdict(False, 0.0, 1.0, self.problem, layer="closed")

    def verify_singing(self, audio: Any) -> bool:
        return False

    def make_focus(self) -> None:
        return None

    def warm(self) -> None:
        pass

    def stats(self) -> dict:
        return {"version": PROFILE_VERSION, "enrolled": True, "problem": self.problem,
                "rejected": self.rejected}


class VoiceLockV2:
    def __init__(
        self,
        store: Path,
        *,
        vault: Vault,
        models_path: Path,
        ecapa: Any,
        wespeaker: Any,
        frontend: Any = None,
        word_aligner: Optional[Callable[[Any], List[Tuple[str, float, float]]]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = Path(store)
        self.models_path = Path(models_path)
        self.vault = vault
        self.ecapa = ecapa
        self.wespeaker = wespeaker
        self.frontend = frontend or Frontend()
        self.word_aligner = word_aligner
        self.clock = clock
        self.thresholds: Optional[Thresholds] = None
        self.models: Optional[LockModels] = None
        self.report: Dict[str, Any] = {}
        self.problem = ""
        self.accepted = 0
        self.rejected = 0
        self.layers: Dict[str, int] = {"fast": 0, "structural": 0, "floor": 0, "closed": 0}
        self._recent: Dict[str, Deque[np.ndarray]] = {m: deque(maxlen=RECENT_LIMIT) for m in MODELS}
        self._last_save = -math.inf
        self._dirty = False
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="voice-lock")
        self._mutex = threading.Lock()
        self.load()

    # ---- profile ----------------------------------------------------------

    @property
    def enrolled(self) -> bool:
        return self.store.is_file()

    @property
    def threshold(self) -> float:
        return self.thresholds.ecapa_fast if self.thresholds else 1.0

    def _closed(self, why: str) -> bool:
        self.problem = why
        self.models = None
        logger.error(f"voice lock CLOSED: {why}")
        return False

    def load(self) -> bool:
        self.models = None
        self.thresholds = None
        self.problem = ""
        if not self.store.is_file():
            return False
        try:
            payload = json.loads(self.store.read_text("utf-8"))
        except (OSError, ValueError) as e:
            return self._closed(f"voice profile unreadable: {e}")
        if int(payload.get("version", 1)) != PROFILE_VERSION:
            # A v1 profile is the normal state before the first v2 build - not
            # an alarm. (main.py only builds this lock for a v2 profile.)
            self.problem = "not a v2 voice profile"
            logger.info("no v2 voice profile yet (a v1 voiceprint is present)")
            return False
        try:
            if not self.vault.verify(payload):
                return self._closed("voice profile failed its integrity check - re-enroll to repair it")
            self.thresholds = Thresholds.from_dict(payload["thresholds"])
            self.models = LockModels.from_bytes(self.vault.read(self.models_path))
        except (VaultError, OSError, KeyError, TypeError, ValueError, pickle.UnpicklingError) as e:
            return self._closed(f"voice models unavailable ({e}) - is D: connected?")
        self.report = payload.get("report", {})
        return True

    def save(self, thresholds: Thresholds, models: LockModels, report: Dict[str, Any]) -> None:
        """A new profile: models encrypted on D:, thresholds signed in data/."""
        self.vault.write(self.models_path, models.to_bytes())
        payload = self.vault.sign({
            "version": PROFILE_VERSION,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "models_file": str(self.models_path),
            "thresholds": thresholds.to_dict(),
            "report": report,
        })
        self.store.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1), "utf-8")
        os.replace(tmp, self.store)
        for recent in self._recent.values():
            recent.clear()
        self.load()

    def forget(self) -> None:
        for path in (self.store, self.models_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        self.models = None
        self.thresholds = None
        self.problem = ""

    def warm(self) -> None:
        if self.problem:
            return
        for embedder in (self.ecapa, self.wespeaker):
            getattr(embedder, "warm", lambda: None)()

    # ---- verification -----------------------------------------------------

    def verify(self, audio: Any) -> LockVerdict:
        try:
            return self._verify(audio)
        except Exception as e:
            logger.error(f"voice lock error, rejecting: {e}")
            return self._reject(0.0, f"voice check failed: {e}", "closed", {})

    def _verify(self, audio: Any) -> LockVerdict:
        if self.problem or self.models is None or self.thresholds is None:
            return self._reject(0.0, self.problem or "voice profile not loaded", "closed", {})
        th = self.thresholds
        x = self.frontend.clean(audio)
        if len(x) > MAX_VERIFY_SECONDS * SAMPLE_RATE:
            x = x[: int(MAX_VERIFY_SECONDS * SAMPLE_RATE)]
        if len(x) / SAMPLE_RATE < MIN_SECONDS:
            return self._reject(0.0, "too short to recognise", "floor", {})
        if not np.all(np.isfinite(x)):
            return self._reject(0.0, "the audio was corrupt", "floor", {})
        e, w = self._embed_pair(x)
        if not (np.all(np.isfinite(e)) and np.all(np.isfinite(w))):
            return self._reject(0.0, "the voice model returned garbage", "closed", {})
        s_e, condition = self._best("ecapa", e)
        s_w, _ = self._best("wespeaker", w)
        scores = {"ecapa": round(s_e, 4), "wespeaker": round(s_w, 4)}
        fast_p = float(self.models.fast.probability([s_e, s_w])) if self.models.fast else 0.0
        if s_e >= th.ecapa_fast and s_w >= th.wespeaker_fast:
            self._remember(e, w)
            return self._accept(s_e, fast_p, condition, "fast", scores)
        if s_e < th.ecapa_floor or s_w < th.wespeaker_floor:
            return self._reject(s_e, "voice not recognised", "floor", scores, fast_p)
        return self._grey(x, s_e, s_w, condition, scores)

    def _embed_pair(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        first = self._pool.submit(self.ecapa.embed, x)
        second = self._pool.submit(self.wespeaker.embed, x)
        return np.asarray(first.result(), np.float32), np.asarray(second.result(), np.float32)

    def _best(self, model: str, vector: np.ndarray, include_recent: bool = True) -> Tuple[float, str]:
        best, label = -1.0, "none"
        for name, centroid in self.models.centroids.get(model, {}).items():
            if name == "singing" or (name == "recent" and not include_recent):
                continue
            score = cosine(vector, centroid)
            if score > best:
                best, label = score, name
        return best, label

    def _grey(self, x: np.ndarray, s_e: float, s_w: float, condition: str,
              scores: Dict[str, float]) -> LockVerdict:
        th, m = self.thresholds, self.models
        if m.structural is None or m.full is None:
            return self._reject(s_e, "voice changed and nothing to confirm it with", "structural", scores)
        feats = frame_features(x)
        llr = m.structural.llr(feats) if len(feats) else math.nan
        vtl = self._vtl(feats)
        if not (math.isfinite(llr) and math.isfinite(vtl)):
            return self._reject(s_e, "not enough voice to confirm - say it again", "structural", scores)
        vtl_z = -abs(vtl - m.vtl_mean) / max(m.vtl_sd, 0.3)
        p = float(m.full.probability([s_e, s_w, llr, vtl_z]))
        scores.update(gmm_llr=round(llr, 4), vtl_z=round(vtl_z, 3), p=round(p, 4))
        # NaN compares False with everything, so `p < p_accept` alone would
        # let a NaN *through*. Anything not a real number is a refusal.
        if not math.isfinite(p) or p < th.p_accept:
            return self._reject(s_e, "voice structure did not match", "structural", scores, p)
        dtw_ok, cost = self._dtw(x)
        if cost == cost:
            scores["dtw"] = round(cost, 4)
        if not dtw_ok:
            return self._reject(s_e, "the way 'Jarvis' was said did not match", "structural", scores, p)
        return self._accept(s_e, p, condition, "structural", scores)

    @staticmethod
    def _vtl(feats: np.ndarray) -> float:
        if len(feats) < 5:
            return math.nan
        value = vocal_tract_length_cm(np.exp(np.median(feats[:, -4:], axis=0)))
        return value if value > 0 else math.nan

    def _dtw(self, x: np.ndarray) -> Tuple[bool, float]:
        templates = self.models.templates
        if templates is None or not math.isfinite(self.thresholds.dtw) or self.word_aligner is None:
            return True, math.nan
        try:
            span = locate_wake_word(self.word_aligner(x))
        except Exception as e:
            # The SVM already decided at the calibrated operating point;
            # DTW is an extra check, skipped (not failed) when it cannot run.
            logger.debug(f"word alignment failed, DTW skipped: {e}")
            return True, math.nan
        if span is None:
            return True, math.nan  # no "Jarvis" in it (e.g. clap-armed): nothing to compare
        cost = templates.best_cost(mfcc_frames(cut(x, span)))
        return cost <= self.thresholds.dtw, cost

    def _accept(self, score: float, confidence: float, condition: str, layer: str,
                scores: Dict[str, float]) -> LockVerdict:
        self.accepted += 1
        self.layers[layer] = self.layers.get(layer, 0) + 1
        return LockVerdict(True, round(score, 3), round(self.threshold, 3), "",
                           round(confidence, 4), condition, layer, scores)

    def _reject(self, score: float, reason: str, layer: str, scores: Dict[str, float],
                confidence: float = 0.0) -> LockVerdict:
        self.rejected += 1
        self.layers[layer] = self.layers.get(layer, 0) + 1
        return LockVerdict(False, round(score, 3), round(self.threshold, 3), reason,
                           round(confidence, 4), "unknown", layer, scores)

    # ---- the recent voiceprint ----------------------------------------------

    def _remember(self, e: np.ndarray, w: np.ndarray) -> None:
        """Drift with his voice through the day - only on wide-margin accepts,
        scored without the recent voiceprint itself, so it cannot walk."""
        th = self.thresholds
        s_e, _ = self._best("ecapa", e, include_recent=False)
        s_w, _ = self._best("wespeaker", w, include_recent=False)
        if s_e < th.ecapa_fast + REMEMBER_MARGIN or s_w < th.wespeaker_fast + REMEMBER_MARGIN:
            return
        with self._mutex:
            self._recent["ecapa"].append(e)
            self._recent["wespeaker"].append(w)
            if len(self._recent["ecapa"]) < 3:
                return
            for model in MODELS:
                self.models.centroids[model]["recent"] = np.mean(
                    np.stack(self._recent[model]), axis=0).astype(np.float32)
            self._dirty = True
            if self.clock() - self._last_save >= SAVE_EVERY_S:
                try:
                    self.vault.write(self.models_path, self.models.to_bytes())
                    self._last_save = self.clock()
                    self._dirty = False
                except Exception as err:
                    logger.warning(f"could not save the recent voiceprint: {err}")

    # ---- uses outside the command path ----------------------------------------

    def verify_singing(self, audio: Any) -> bool:
        """For the song listener: is this Gautam singing? Fails closed."""
        try:
            if self.problem or self.models is None or self.thresholds is None:
                return False
            x = self.frontend.clean(audio)
            if len(x) / SAMPLE_RATE < MIN_SECONDS:
                return False
            e = np.asarray(self.ecapa.embed(x), np.float32)
            best = max((cosine(e, c) for c in self.models.centroids["ecapa"].values()), default=-1.0)
            return best >= self.thresholds.singing
        except Exception as err:
            logger.warning(f"singing check failed: {err}")
            return False

    def make_focus(self) -> Any:
        """Owner focus (voice/focus.py) over his *spoken* WeSpeaker voiceprints.

        WeSpeaker, not ECAPA: measured on a 6 s utterance, ten batched
        WeSpeaker windows took 313 ms against ECAPA's 794 ms - only the
        former fits the 400 ms budget.
        """
        if self.problem or self.models is None or self.thresholds is None:
            return None
        from .focus import OwnerFocus

        centroids = [c for name, c in self.models.centroids["wespeaker"].items() if name != "singing"]
        th = self.thresholds
        return OwnerFocus(self.wespeaker.embed_batch, centroids,
                          max(th.wespeaker_floor, th.wespeaker_fast - 0.15),
                          warm=getattr(self.wespeaker, "warm", lambda: None))

    def stats(self) -> dict:
        return {
            "version": PROFILE_VERSION,
            "enrolled": self.enrolled,
            "problem": self.problem,
            "threshold": self.threshold,
            "thresholds": self.thresholds.to_dict() if self.thresholds else None,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "layers": dict(self.layers),
            "recent": len(self._recent["ecapa"]),
        }
