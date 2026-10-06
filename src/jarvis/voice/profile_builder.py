"""Build voice-lock v2 from Gautam's recordings - and measure it honestly.

Input: his recordings by kind - `healthy` (the calibration passage, one
sentence each), `commands`, `jarvis` (the wake word alone), `song`, and any
acted states (`fatigued`, `congested`, `strained`). Output: the signed
profile, the encrypted models, and a report with the two numbers his briefs
asked for, *measured*:

* impostor rejection on LibriSpeech speakers no part of the lock was built
  or tuned on (target >= 99.8%), plus synthetic Kokoro voices, separately;
* his held-out sick-voice acceptance at confidence >= 0.95 (target >= 95%).

Owner recordings are split 3 ways *by source recording* - a clip and its
simulated colds always sit in the same fold - so every owner score in the
report comes from models that never heard that recording. Impostors are
split by speaker the same way (corpus.split_speakers):

    ubm   - trains the background GMM only
    train - negatives the fusion SVM learns from (with half the Kokoro voices)
    tune  - sets the grey-zone operating point (<= 0.2% through)
    test  - the report's number; nothing above ever saw these speakers

The fast-path thresholds sit 0.05 above every impostor score in ubm/train/
tune; the test group's fast-path rejections are therefore a real check, not
a tautology.

Impostor features are cached on D: (numbers only, no pickle), so only the
first build pays the ~7 minutes of embedding 1,000+ utterances.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import augment, corpus, stack
from .cadence import WakeTemplates, dtw_cost, locate_wake_word, mfcc_frames, trim_silence
from .frontend import Frontend
from .fusion import FAST_FEATURES, FULL_FEATURES, FusionModel, threshold_at_far, upper95
from .lock import LockModels, Thresholds, VoiceLockV2, cosine
from .structural import FEATURE_DIM, StructuralModel, frame_features
from .vocal_profile import vocal_tract_length_cm

logger = logging.getLogger("jarvis.voice.profile_builder")

SAMPLE_RATE = 16000
SPEECH_KINDS = ("healthy", "commands")
ACTED = ("fatigued", "congested", "strained")
TARGET_FAR = 0.002
TARGET_SICK = 0.95
FOLDS = 3
FAST_MARGIN = 0.05
FLOOR_MARGIN = 0.05
#: Impostor clips are cut to command length: commands are 2-4 s.
IMPOSTOR_SECONDS = 4.0
PER_SPEAKER = {"ubm": 15, "train": 15, "tune": None, "test": None}
CACHE_VERSION = 1
#: Sentinel for "could not be measured" in a fusion row - far below any real score.
MISSING = -10.0


@dataclass
class Clip:
    kind: str
    source: int
    variant: str
    audio: Optional[np.ndarray] = None
    ecapa: Optional[np.ndarray] = None
    wespeaker: Optional[np.ndarray] = None
    feats: Optional[np.ndarray] = None
    vtl: float = math.nan
    jarvis: Optional[np.ndarray] = None

    @property
    def label(self) -> str:
        """normal, a simulated state, or an acted state."""
        if self.variant != "original":
            return self.variant
        return self.kind if self.kind in ACTED else "normal"

    @property
    def unwell(self) -> bool:
        return self.label != "normal"


def vtl_from_feats(feats: Optional[np.ndarray]) -> float:
    if feats is None or len(feats) < 5:
        return math.nan
    value = vocal_tract_length_cm(np.exp(np.median(feats[:, -4:], axis=0)))
    return value if value > 0 else math.nan


def split_song(audio: np.ndarray, seconds: float = 3.0) -> List[np.ndarray]:
    step = int(seconds * SAMPLE_RATE)
    return [audio[i:i + step] for i in range(0, len(audio) - step + 1, step)]


class ProfileBuilder:
    def __init__(
        self,
        lock: VoiceLockV2,
        *,
        frontend: Any = None,
        word_aligner: Optional[Callable[[Any], List[Tuple[str, float, float]]]] = None,
        progress: Callable[[str], None] = print,
        seed: int = 0,
        corpus_root: Optional[Path] = None,
        kokoro: Optional[Callable[[], List[Tuple[str, np.ndarray]]]] = None,
        cache: Optional[Path] = None,
        per_speaker: Optional[Dict[str, Optional[int]]] = None,
    ) -> None:
        self.lock = lock
        self.ecapa = lock.ecapa
        self.wespeaker = lock.wespeaker
        self.frontend = frontend or Frontend()
        self.word_aligner = word_aligner
        self.progress = progress
        self.seed = seed
        self.corpus_root = corpus_root
        self.kokoro = kokoro if kokoro is not None else corpus.kokoro_impostors
        self.cache = Path(cache or stack.cache_dir())
        self.per_speaker = dict(per_speaker or PER_SPEAKER)

    # ---- describing a clip ------------------------------------------------------

    def _describe(self, clip: Clip, embed: bool = True) -> Clip:
        if embed:
            clip.ecapa = np.asarray(self.ecapa.embed(clip.audio), np.float32)
            clip.wespeaker = np.asarray(self.wespeaker.embed(clip.audio), np.float32)
        clip.feats = frame_features(clip.audio)
        clip.vtl = vtl_from_feats(clip.feats)
        return clip

    def owner_clips(self, recordings: Dict[str, List[Any]]) -> List[Clip]:
        clips: List[Clip] = []
        source = 0
        for kind in SPEECH_KINDS + ACTED:
            for audio in recordings.get(kind, []):
                clean = self.frontend.clean(audio)
                clips.append(Clip(kind, source, "original", clean))
                if kind in SPEECH_KINDS:
                    for state, variant in augment.variants(clean, seed=self.seed + source):
                        clips.append(Clip(kind, source, state, variant))
                source += 1
        return clips

    # ---- impostors (cached) -------------------------------------------------------

    def _cache_key(self, plan: Dict[str, List[Path]], extra: str = "") -> str:
        sizes = []
        for model in (stack.wespeaker_model(), Path(getattr(self.ecapa, "model_dir", "")) / "embedding_model.ckpt"):
            try:
                sizes.append(model.stat().st_size)
            except OSError:
                sizes.append(0)
        blob = json.dumps({
            "v": CACHE_VERSION, "seed": self.seed, "seconds": IMPOSTOR_SECONDS, "sizes": sizes,
            "extra": extra, "files": {g: [p.name for p in files] for g, files in plan.items()},
        }, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    @staticmethod
    def _save_group(arrays: Dict[str, np.ndarray], name: str, clips: List[Clip], embed: bool) -> None:
        arrays[f"{name}_lens"] = np.array([len(c.feats) for c in clips], np.int64)
        arrays[f"{name}_feats"] = (np.vstack([c.feats for c in clips]) if clips else np.zeros((0, FEATURE_DIM))).astype(np.float32)
        arrays[f"{name}_vtl"] = np.array([c.vtl for c in clips], np.float64)
        if embed:
            arrays[f"{name}_ecapa"] = np.stack([c.ecapa for c in clips]) if clips else np.zeros((0, 192), np.float32)
            arrays[f"{name}_wespeaker"] = np.stack([c.wespeaker for c in clips]) if clips else np.zeros((0, 256), np.float32)
        jarvis = [c.jarvis if c.jarvis is not None else np.zeros((0, 39), np.float32) for c in clips]
        arrays[f"{name}_jlens"] = np.array([len(j) for j in jarvis], np.int64)
        arrays[f"{name}_jarvis"] = np.vstack(jarvis).astype(np.float32) if jarvis else np.zeros((0, 39), np.float32)

    @staticmethod
    def _load_group(z: Any, name: str) -> List[Clip]:
        """Rebuild a group's clips from the cache.

        Every `z[key]` on an NpzFile decompresses that whole array again, so
        each array is read exactly once here. (The first version read the
        13 MB frame array once *per clip* - 1,211 times, every copy kept
        alive by its slice - and ran out of memory on Gautam's first build.)
        """
        lens = np.asarray(z[f"{name}_lens"])
        offsets = np.r_[0, np.cumsum(lens)]
        jlens = np.asarray(z[f"{name}_jlens"])
        joffsets = np.r_[0, np.cumsum(jlens)]
        feats = np.asarray(z[f"{name}_feats"])
        vtl = np.asarray(z[f"{name}_vtl"])
        jarvis = np.asarray(z[f"{name}_jarvis"])
        embedded = f"{name}_ecapa" in z.files
        ecapa = np.asarray(z[f"{name}_ecapa"]) if embedded else None
        wespeaker = np.asarray(z[f"{name}_wespeaker"]) if embedded else None
        clips = []
        for i in range(len(lens)):
            clip = Clip(name, -1, "original")
            clip.feats = feats[offsets[i]:offsets[i + 1]]  # views into ONE array
            clip.vtl = float(vtl[i])
            if embedded:
                clip.ecapa = ecapa[i]
                clip.wespeaker = wespeaker[i]
            if jlens[i]:
                clip.jarvis = jarvis[joffsets[i]:joffsets[i + 1]]
            clips.append(clip)
        return clips

    def impostors(self) -> Dict[str, List[Clip]]:
        """LibriSpeech groups + Kokoro halves, from the D: cache when possible."""
        people = corpus.speakers(self.corpus_root)
        if not people:
            raise FileNotFoundError(
                f"no LibriSpeech corpus at {self.corpus_root or stack.corpus_dir()} - "
                "run scripts/install_voice_stack.ps1")
        groups = corpus.split_speakers(list(people), seed=self.seed)
        plan = {
            g: [f for spk in ids for f in corpus.pick(people[spk], self.per_speaker.get(g), seed=self.seed)]
            for g, ids in groups.items()
        }
        key = self._cache_key(plan)
        path = self.cache / f"impostors-{key}.npz"
        out: Dict[str, List[Clip]] = {}
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                out = {g: self._load_group(z, g) for g in plan}
            self.progress(f"Other people's voices: loaded {sum(len(v) for v in out.values())} from cache.")
        else:
            arrays: Dict[str, np.ndarray] = {}
            total = sum(len(files) for files in plan.values())
            done = 0
            for g, files in plan.items():
                clips = []
                for f in files:
                    clip = Clip(g, -1, "original", self.frontend.clean(corpus.load(f, IMPOSTOR_SECONDS)))
                    clips.append(self._describe(clip, embed=(g != "ubm")))
                    clip.audio = None
                    done += 1
                    if done % 50 == 0:
                        self.progress(f"  other people's voices: {done}/{total}")
                self._save_group(arrays, g, clips, embed=(g != "ubm"))
                out[g] = clips
            self.cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **arrays)
        out.update(self._kokoro())
        return out

    def _kokoro(self) -> Dict[str, List[Clip]]:
        key = hashlib.sha256(json.dumps({"v": CACHE_VERSION, "lines": corpus.WAKE_LINES,
                                         "aligned": self.word_aligner is not None}).encode()).hexdigest()[:16]
        path = self.cache / f"kokoro-{key}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                return {g: self._load_group(z, g) for g in ("kokoro_train", "kokoro_test")}
        try:
            self.progress("Synthetic voices (Kokoro) saying 'Jarvis'...")
            rendered = self.kokoro()
        except Exception as e:
            self.progress(f"  Kokoro unavailable ({e}); synthetic impostors skipped.")
            return {"kokoro_train": [], "kokoro_test": []}
        voices = sorted({v for v, _ in rendered})
        test_voices = set(voices[1::2])
        out: Dict[str, List[Clip]] = {"kokoro_train": [], "kokoro_test": []}
        for voice, audio in rendered:
            clean = self.frontend.clean(audio)
            clip = self._describe(Clip("kokoro", -1, "original", clean))
            clip.jarvis = self._jarvis_mfcc(clean)
            clip.audio = None
            out["kokoro_test" if voice in test_voices else "kokoro_train"].append(clip)
        arrays: Dict[str, np.ndarray] = {}
        for g, clips in out.items():
            self._save_group(arrays, g, clips, embed=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        return out

    def _jarvis_mfcc(self, audio: np.ndarray) -> Optional[np.ndarray]:
        if self.word_aligner is None:
            return None
        try:
            span = locate_wake_word(self.word_aligner(audio))
        except Exception:
            return None
        if span is None:
            return None
        from .cadence import cut

        return mfcc_frames(cut(audio, span))

    # ---- models ---------------------------------------------------------------

    def _models(self, train: List[Clip], ubm: StructuralModel, song: Sequence[Clip] = ()) -> LockModels:
        normal = [c for c in train if not c.unwell]
        centroids: Dict[str, Dict[str, np.ndarray]] = {}
        for model in ("ecapa", "wespeaker"):
            per_label: Dict[str, List[np.ndarray]] = {}
            for c in train:
                per_label.setdefault(c.label, []).append(getattr(c, model))
            if song:
                per_label["singing"] = [getattr(c, model) for c in song]
            centroids[model] = {label: np.mean(vectors, axis=0).astype(np.float32)
                                for label, vectors in per_label.items()}
        structural = ubm.adapt([c.feats for c in train if c.feats is not None and len(c.feats)])
        vtls = np.array([c.vtl for c in normal if c.vtl == c.vtl])
        return LockModels(
            centroids, structural,
            vtl_mean=float(vtls.mean()) if len(vtls) else 0.0,
            vtl_sd=float(max(vtls.std(), 0.3)) if len(vtls) else 1.0,
        )

    @staticmethod
    def _row(c: Clip, m: LockModels) -> List[float]:
        def best(model: str) -> float:
            vector = getattr(c, model)
            return max(cosine(vector, v) for k, v in m.centroids[model].items() if k != "singing")

        llr = m.structural.llr(c.feats) if c.feats is not None and len(c.feats) else math.nan
        vtl_z = -abs(c.vtl - m.vtl_mean) / max(m.vtl_sd, 0.3) if c.vtl == c.vtl else math.nan
        return [best("ecapa"), best("wespeaker"),
                llr if math.isfinite(llr) else MISSING,
                vtl_z if math.isfinite(vtl_z) else MISSING]

    # ---- the build ------------------------------------------------------------------

    def _stage(self, started: float, text: str) -> None:
        self.progress(f"[{time.perf_counter() - started:6.1f} s] {text}")

    def build(self, recordings: Dict[str, List[Any]]) -> Dict[str, Any]:
        started = time.perf_counter()
        self._stage(started, "Your recordings, and their simulated-cold versions...")
        speech: List[Clip] = []
        clips = self.owner_clips(recordings)
        for n, clip in enumerate(clips, 1):
            self._describe(clip)
            clip.audio = None  # features kept; the audio is not needed again
            speech.append(clip)
            if n % 25 == 0 or n == len(clips):
                self._stage(started, f"  your clips: {n}/{len(clips)}")
        speech = [c for c in speech if c.feats is not None and len(c.feats) >= 5]
        sources = sorted({c.source for c in speech})
        if len(sources) < FOLDS:
            raise ValueError(f"need at least {FOLDS} usable recordings to build the lock; got {len(sources)}")
        states = sorted({c.label for c in speech})
        self._stage(started, f"  {len(speech)} usable clips from {len(sources)} recordings; voiceprints: {', '.join(states)}")
        song = []
        for audio in recordings.get("song", []):
            for window in split_song(self.frontend.clean(audio)):
                clip = self._describe(Clip("song", -1, "original", window))
                clip.audio = None
                song.append(clip)

        imp = self.impostors()
        gc.collect()
        self._stage(started, "Training the background model on other people's voices...")
        ubm = StructuralModel.train_ubm([c.feats for c in imp["ubm"]], seed=self.seed)

        self._stage(started, "Cross-validating on your recordings (3 folds)...")
        fold_of = {s: i % FOLDS for i, s in enumerate(sources)}
        oof: Dict[int, List[float]] = {}
        for f in range(FOLDS):
            fold_models = self._models([c for c in speech if fold_of[c.source] != f], ubm)
            for i, c in enumerate(speech):
                if fold_of[c.source] == f:
                    oof[i] = self._row(c, fold_models)
        final = self._models(speech, ubm, song)
        rows = {g: np.array([self._row(c, final) for c in clips]).reshape(-1, 4)
                for g, clips in imp.items() if g != "ubm"}

        self._stage(started, "Fitting the confidence model (SVM, Platt-calibrated)...")
        positives = np.array([oof[i] for i, c in enumerate(speech) if fold_of[c.source] != 0])
        negatives = np.vstack([rows["train"], rows["kokoro_train"]])
        final.fast = FusionModel(FAST_FEATURES).fit(positives[:, :2], negatives[:, :2], seed=self.seed)
        final.full = FusionModel(FULL_FEATURES).fit(positives, negatives, seed=self.seed)

        thresholds = self._thresholds(final, np.array(list(oof.values())), rows, song)
        self._stage(started, "Learning how you say 'Jarvis' (DTW templates)...")
        final.templates, thresholds.dtw, dtw_report = self._dtw(recordings, imp)
        self._stage(started, "Measuring on held-out voices, saving the encrypted profile...")

        held_out = [(c, oof[i]) for i, c in enumerate(speech) if fold_of[c.source] == 0]
        report = self._report(final, thresholds, held_out, rows, dtw_report)
        report["recordings"] = {k: len(v) for k, v in recordings.items()}
        report["clips"] = {"yours": len(speech), "song_windows": len(song),
                           "impostors": {g: len(v) for g, v in imp.items()}}
        report["build_seconds"] = round(time.perf_counter() - started, 1)
        self.lock.save(thresholds, final, report)
        report["latency_ms"] = self._latency(recordings)
        return report

    def _thresholds(self, m: LockModels, owner: np.ndarray, rows: Dict[str, np.ndarray],
                    song: Sequence[Clip]) -> Thresholds:
        tuning = np.vstack([rows["train"], rows["tune"], rows["kokoro_train"]])
        ecapa_fast = float(tuning[:, 0].max()) + FAST_MARGIN
        wespeaker_fast = float(tuning[:, 1].max()) + FAST_MARGIN
        ecapa_floor = max(0.0, min(float(owner[:, 0].min()) - FLOOR_MARGIN, ecapa_fast - FLOOR_MARGIN))
        wespeaker_floor = max(0.0, min(float(owner[:, 1].min()) - FLOOR_MARGIN, wespeaker_fast - FLOOR_MARGIN))
        p_accept = threshold_at_far(m.full.probabilities(rows["tune"]), TARGET_FAR)
        if len(song) >= 2:
            loo = [cosine(c.ecapa, np.mean([o.ecapa for o in song if o is not c], axis=0)) for c in song]
            singing = max(ecapa_floor, min(loo) - 0.10)
        else:
            singing = ecapa_fast  # no song recorded: only his speaking voice opens it
        return Thresholds(ecapa_fast, wespeaker_fast, ecapa_floor, wespeaker_floor, p_accept, singing)

    def _dtw(self, recordings: Dict[str, List[Any]], imp: Dict[str, List[Clip]]
             ) -> Tuple[Optional[WakeTemplates], float, Dict[str, Any]]:
        words = [trim_silence(self.frontend.clean(a)) for a in recordings.get("jarvis", [])]
        words = [w for w in words if len(w) >= int(0.2 * SAMPLE_RATE)]
        if len(words) < 2:
            return None, math.inf, {"enabled": False, "why": "fewer than 2 'Jarvis' recordings"}
        clips: List[Tuple[int, np.ndarray]] = []
        for i, word in enumerate(words):
            clips.append((i, mfcc_frames(word)))
            for _state, variant in augment.variants(word, seed=self.seed + 100 + i, severities=(1.0,)):
                clips.append((i, mfcc_frames(variant)))
        templates = WakeTemplates([f for _, f in clips])
        owner_costs = []
        for i, word in enumerate(words):
            others = [f for s, f in clips if s != i]
            owner_costs.append(min(dtw_cost(mfcc_frames(word), f) for f in others))
        impostor = [c.jarvis for c in imp.get("kokoro_train", []) + imp.get("kokoro_test", [])
                    if c.jarvis is not None and len(c.jarvis)]
        impostor_costs = [templates.best_cost(f) for f in impostor]
        threshold, leak = WakeTemplates.fit_threshold(owner_costs, impostor_costs)
        templates.threshold = threshold
        return templates, threshold, {
            "enabled": math.isfinite(threshold),
            "templates": len(clips),
            "your_worst_cost": round(max(owner_costs), 4),
            "impostor_trials": len(impostor_costs),
            "impostor_pass_rate": round(leak, 4),
            "impostor_evidence": bool(impostor_costs),
        }

    def _report(self, m: LockModels, th: Thresholds, held_out: List[Tuple[Clip, List[float]]],
                rows: Dict[str, np.ndarray], dtw: Dict[str, Any]) -> Dict[str, Any]:
        def decide(row: Sequence[float]) -> Tuple[bool, float]:
            """The cascade without DTW (DTW is reported on its own)."""
            if row[0] >= th.ecapa_fast and row[1] >= th.wespeaker_fast:
                return True, float(m.fast.probability(row[:2]))
            if row[0] < th.ecapa_floor or row[1] < th.wespeaker_floor:
                return False, 0.0
            if row[2] <= MISSING or row[3] <= MISSING:
                return False, 0.0
            p = float(m.full.probability(row))
            return p >= th.p_accept, p

        def impostor(group: np.ndarray) -> Dict[str, Any]:
            n = len(group)
            k = sum(1 for r in group if decide(r)[0])
            return {"trials": n, "accepted": k,
                    "rejection": round(1 - k / n, 4) if n else None,
                    "far_upper_95": round(upper95(k, n), 4) if n else None}

        owner: Dict[str, Dict[str, Any]] = {}
        unwell_hits = unwell_total = 0
        for label in sorted({c.label for c, _ in held_out}):
            decisions = [decide(r) for c, r in held_out if c.label == label]
            accepted = sum(1 for ok, _ in decisions if ok)
            confident = sum(1 for ok, p in decisions if ok and p >= 0.95)
            owner[label] = {"clips": len(decisions), "accepted": round(accepted / len(decisions), 4),
                            "accepted_at_95": round(confident / len(decisions), 4)}
            if label != "normal":
                unwell_hits += confident
                unwell_total += len(decisions)
        libri = impostor(rows["test"])
        sick = round(unwell_hits / unwell_total, 4) if unwell_total else None
        return {
            "targets": {"impostor_rejection": 1 - TARGET_FAR, "sick_accepted_at_95": TARGET_SICK},
            "impostors_librispeech_heldout": libri,
            "impostors_kokoro_synthetic": impostor(rows["kokoro_test"]),
            "you_heldout": owner,
            "sick_accepted_at_95": sick,
            "met": {
                "impostor_rejection": bool(libri["rejection"] is not None and libri["rejection"] >= 1 - TARGET_FAR),
                "sick_accepted_at_95": bool(sick is not None and sick >= TARGET_SICK),
            },
            "thresholds": th.to_dict(),
            "dtw": dtw,
            "caveats": [
                "Impostors are strangers recorded on other microphones; family members in your "
                "room are the realistic impostors and are not measured.",
                f"{libri['trials']} held-out impostor trials can only bound the false-accept rate "
                f"to about {libri['far_upper_95']} (95% upper bound), not prove 0.2%.",
                "Sick voices are simulated (plus any acted states); a real cold is not measured "
                "until you have one.",
                "A recording of your voice played back would pass; this is not a password.",
            ],
        }

    def _latency(self, recordings: Dict[str, List[Any]]) -> Dict[str, float]:
        samples = list(recordings.get("commands", []))[:3] or list(recordings.get("healthy", []))[:3]
        times = []
        for audio in samples:
            t = time.perf_counter()
            self.lock.verify(audio)
            times.append((time.perf_counter() - t) * 1000)
        return {"verify_ms_median": round(float(np.median(times)), 1)} if times else {}
