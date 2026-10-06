"""Other people's voices, for measuring the lock honestly.

* **LibriSpeech test-clean** (openslr.org/12, CC-BY-4.0): 40 real speakers
  reading English, on D:. Split by *speaker* - never by utterance - into
  groups that never mix: UBM training, SVM negatives, the group that tunes
  the operating point, and the held-out group the report's
  impostor-rejection number comes from.
* **Kokoro voices** (already on D: for JARVIS's own speech) saying "Jarvis"
  lines. Synthetic, so reported separately - but they are the only
  impostors who say the wake word, which the DTW layer needs.

Known gap, printed in every report: these are strangers on other
microphones. Family members share vocal-tract traits and use his room and
his mic; they are the realistic impostors, and they are not in here.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import stack

SAMPLE_RATE = 16000
WAKE_LINES = ("Jarvis, open YouTube.", "Hey Jarvis, what's the time?", "Jarvis, play some music.")
#: Kokoro's English voices: American/British, female/male.
ENGLISH_PREFIXES = ("af_", "am_", "bf_", "bm_")


def speakers(root: Optional[Path] = None) -> Dict[str, List[Path]]:
    folder = Path(root or stack.corpus_dir())
    if not folder.is_dir():
        return {}
    out: Dict[str, List[Path]] = {}
    for speaker in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = sorted(speaker.rglob("*.flac"))
        if files:
            out[speaker.name] = files
    return out


def split_speakers(ids: Sequence[str], seed: int = 0) -> Dict[str, List[str]]:
    """ubm / train / tune / test, disjoint, by speaker. 40 -> 14 / 13 / 6 / 7."""
    order = [str(i) for i in np.random.default_rng(seed).permutation(sorted(ids))]
    n = len(order)
    ubm_end = n * 14 // 40 or 1
    train_end = ubm_end + (n * 13 // 40 or 1)
    tune_end = train_end + (n * 6 // 40 or 1)
    return {
        "ubm": order[:ubm_end],
        "train": order[ubm_end:train_end],
        "tune": order[train_end:tune_end],
        "test": order[tune_end:],
    }


def load(path: Path, max_seconds: float = 8.0) -> np.ndarray:
    import soundfile

    data, rate = soundfile.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        g = gcd(SAMPLE_RATE, rate)
        data = resample_poly(data, SAMPLE_RATE // g, rate // g)
    return np.asarray(data[: int(max_seconds * SAMPLE_RATE)], dtype=np.float32)


def pick(files: Sequence[Path], count: Optional[int], seed: int = 0) -> List[Path]:
    """`count` files spread over the speaker's chapters; all of them for None."""
    if count is None or count >= len(files):
        return list(files)
    chosen = np.random.default_rng(seed).choice(len(files), count, replace=False)
    return [files[i] for i in sorted(chosen)]


def kokoro_impostors(
    lines: Sequence[str] = WAKE_LINES, folder: Optional[Path] = None
) -> List[Tuple[str, np.ndarray]]:
    """(voice, 16 kHz audio) for every English Kokoro voice saying every line."""
    from kokoro_onnx import Kokoro
    from scipy.signal import resample_poly

    from ..speech.kokoro_tts import MODEL_FILE, VOICES_FILE, model_dir

    folder = Path(folder or model_dir())
    kokoro = Kokoro(str(folder / MODEL_FILE), str(folder / VOICES_FILE))
    voices = [v for v in sorted(kokoro.get_voices()) if v.startswith(ENGLISH_PREFIXES)]
    out: List[Tuple[str, np.ndarray]] = []
    for voice in voices:
        for line in lines:
            samples, rate = kokoro.create(line, voice=voice, speed=1.0,
                                          lang="en-gb" if voice.startswith("b") else "en-us")
            g = gcd(SAMPLE_RATE, int(rate))
            audio = resample_poly(np.asarray(samples, np.float32), SAMPLE_RATE // g, int(rate) // g)
            out.append((voice, np.asarray(audio, np.float32)))
    return out
