# Voice Lock v2, Calibration Suite and Song Recognition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Gautam's voice lock recognises him even when he has a cold and ignores other voices. A one-command calibration suite measures the room, the mic and his claps. JARVIS also hears him singing, works out the song and plays it on YouTube without asking.

**Architecture:**
- **The lock.** A cascade on top of the existing `VoiceLoop`:
  - It runs cheap filters, then two speaker networks (ECAPA + WeSpeaker), compared against normal, unwell, singing and recent voiceprints.
  - Only in a grey zone does it run a GMM-UBM structural check plus wake-word DTW. These are fused by a Platt-calibrated SVM, with thresholds set from real impostors (LibriSpeech) and synthetic ones (Kokoro).
  - Profiles are AES-GCM encrypted and HMAC-signed, using a DPAPI key.
- **The song listener.** It reuses the wake pass's ambient utterances, detects singing from the pitch track, races three recognisers, and opens the exact YouTube video.

**Tech Stack:**
- System Python 3.12.10 (no venv).
- Already installed: SpeechBrain ECAPA, onnxruntime (WeSpeaker ResNet34-LM ONNX), scikit-learn, scipy, torchaudio, faster-whisper.
- New, all in `D:\jarvis-stack\pylib`: praat-parselmouth, pyrnnoise, librosa, fastdtw, demucs, yt-dlp, shazamio, pycaw, noisereduce.
- `cryptography` and `win32crypt` for the vault.

**Spec:** `docs/superpowers/specs/2026-10-04-voice-lock-v2-and-song-recognition-design.md`, sections 1–8. Section 8, "measured while planning", overrides 4 and 7 where they differ.

## Global Constraints

- Run tests with `PYTHONPATH=src python -m pytest tests -q` from `C:\screate\jarvis-assistant`.
- **Baseline:** 2562 passed, 2 failed, 28 deselected.
  - The two failures are pre-existing and adb-dependent: `tests/test_phone_bridge.py::test_no_adb_at_all_is_ABSENT` and `tests/test_phone_engine.py::test_phone_tools_are_not_registered_without_adb`.
  - No other test may start failing.
- Work on branch `recover/uncommitted-work`. Never touch `master`. Never touch the twin repo in the home folder.
- New third-party packages live only in `D:\jarvis-stack\pylib`.
  - Import them **inside functions**, after `jarvis.voice.stack.ensure_pylib()`.
  - noisereduce takes 8.9 s to import, so it is never imported at JARVIS startup.
- The installed package versions are pinned in `scripts/install_voice_stack.ps1`. Nothing goes on C: except the one `.pth` file.
- **Fail closed.** Any error inside the lock (missing D:, failed decrypt, failed HMAC, model exception) means **reject**. The face fallback still runs after a reject. The lock never fails open.
- **No v2 profile means the v1 lock** (`voice/speaker.py`) runs exactly as today. `voice/speaker.py` is not edited.
- Ambient (non-wake) audio never leaves the machine until the **local** singing detector has fired. When the lock is on, the owner check must also pass first.
- Test mode (`scripts/start_jarvis_test.ps1`, locks off until 2026-10-07 23:59) is not changed.
- **Numbers from the spec, verbatim:**

| Quantity | Value |
|---|---|
| Impostor FAR target | 0.002 (99.8% rejected) |
| Sick-voice acceptance target | ≥ 0.95 at confidence ≥ 0.95 |
| Identity guard tolerance | 0.08 (F1–F3) |
| Clap `min_rms` | `max(0.02, 8 × noise floor)` |
| Clap gap window | measured ± 40%, clamped to 0.10–0.9 s |
| Singing detector | fires at 8 s of singing within 20 s; clip ≤ 15 s |
| Song cooldown | 600 s |
| Recognition deadline | 15 s |
| ACRCloud acceptance | score ≥ 70 |
| Focus windows | 1.5 s, hop 0.5 s; mute when kept ≤ 0.30 |
| Lock minimum length | 0.8 s |

- Comment style: module docstrings that explain *why*, plus short comments on non-obvious lines. This matches `voice/speaker.py` and `voice/clap.py`.

## Review Focus

1. **D: is unplugged or renamed while a v2 profile exists.** JARVIS must still start. The lock rejects with a clear reason, and the face fallback still works. Pinned in Task 4: `test_missing_models_keeps_lock_closed`.
2. **A command shorter than one focus window** (e.g. "Jarvis, stop", about 1 s). Focus passes it through untouched, and the lock judges it whole. Pinned in Task 5: `test_short_clip_is_not_split`.
3. **A song JARVIS started is still playing when he hums along.** It must never re-trigger: the meter plus the cooldown stop it. Pinned in Task 7: `test_no_detection_while_pc_is_playing` and `test_cooldown_after_autoplay`.
4. **He sings in Hindi or Hinglish.** The lyrics transcriber must run with language auto-detect, not the command model's English. Pinned in Task 7: `test_lyrics_transcriber_autodetects_language`.
5. **Tampered `voiceprint.json` or `voice_calibration.json`, or no network during recognition.**
   - A tampered voiceprint keeps the lock closed.
   - A tampered calibration is ignored and defaults are used.
   - Recogniser exceptions or timeouts produce "couldn't place the song", with no crash.

   Pinned in Task 4 (`test_tampered_profile_keeps_lock_closed`), Task 6 (`test_tampered_calibration_is_ignored`) and Task 7 (`test_recogniser_failures_do_not_crash`).

## File Structure

| File | Responsibility |
|---|---|
| `src/jarvis/voice/stack.py` (new) | Paths under `D:\jarvis-stack` and `ensure_pylib()` |
| `scripts/install_voice_stack.ps1` (new) | Pinned D: install, the `.pth` file, model and corpus download |
| `src/jarvis/voice/frontend.py` (new) | Cheap lock-path filters (high-pass, hum, de-click) and offline RNNoise |
| `src/jarvis/voice/vocal_profile.py` (new) | Praat formants, VTL and condition indicators |
| `src/jarvis/voice/augment.py` (new) | Simulated hoarse, congested, strained, fatigued and cold variants, with the identity guard |
| `src/jarvis/voice/embedders.py` (new) | `EcapaEmbedder` (batched) and `WeSpeakerEmbedder` (ONNX) |
| `src/jarvis/voice/vault.py` (new) | DPAPI key, AES-256-GCM files, HMAC-signed JSON |
| `src/jarvis/voice/structural.py` (new) | LPCC + formant frame features; GMM-UBM training, MAP adaptation and LLR |
| `src/jarvis/voice/cadence.py` (new) | Locating "Jarvis", MFCC + Δ + ΔΔ, fastdtw templates |
| `src/jarvis/voice/fusion.py` (new) | Fast logistic and full SVM fusion; `threshold_at_far` |
| `src/jarvis/voice/lock.py` (new) | `VoiceLockV2`: the cascade, profile load and save, adaptive recent voiceprint, `verify_singing`, `make_focus` |
| `src/jarvis/voice/focus.py` (new) | `OwnerFocus`: windowed owner gating |
| `src/jarvis/voice/corpus.py` (new) | LibriSpeech speakers, split and loading; Kokoro synthetic impostors |
| `src/jarvis/voice/profile_builder.py` (new) | Builds v2 from recordings, cross-validated, and writes the measured report |
| `src/jarvis/voice/calibration_file.py` (new) | Signed `data/voice_calibration.json` load and save |
| `src/jarvis/voice/calibrate.py` (new) | The interactive calibration CLI (steps 1–7 and `room`) |
| `src/jarvis/voice/enroll.py` (rewrite) | Thin wrapper that calls the calibrate voice and build steps; keeps `--forget` and `--v1` |
| `src/jarvis/voice/clap.py` (modify) | Records clap `events` (time, peak), for calibration fitting |
| `src/jarvis/speech/local_stt.py` (modify) | `words_sync()` word timestamps |
| `src/jarvis/voice/commands.py` (modify) | `IDENTIFY_SONG`, `SONG_LISTEN_ON` and `SONG_LISTEN_OFF` intents |
| `src/jarvis/voice/runtime.py` (modify) | `focus=` and `on_ambient=` hooks; verdict confidence on the island |
| `src/jarvis/music/__init__.py`, `singing.py`, `recognize.py`, `play.py`, `listener.py` (new) | The song recogniser |
| `src/jarvis/main.py` (modify) | Builds lock v2 or v1, focus, the song listener and the calibration-driven clap config |
| `src/jarvis/ui/app/src/island/Island.jsx` (modify) | Adds `song` to POP_INTENTS; rebuild dist |
| `scripts/start_jarvis.ps1` (modify) | The enroll step becomes the calibrate step |

Shared test helper: `tests/voice_synth.py` (new). It produces synthetic vowels and speakers with known physics.

---

### Task 0: The D: stack (paths, pinned install, `.pth`)

**Files:**
- Create: `src/jarvis/voice/stack.py`
- Create: `scripts/install_voice_stack.ps1`
- Test: `tests/test_voice_stack.py`

**Interfaces:**
- Produces: `stack.root()`, `pylib()`, `voice_dir()`, `enroll_dir()`, `models_dir()`, `wespeaker_model()`, `vault_key()`, `corpus_dir()`, `cache_dir()`, `kokoro_dir()` and `torch_home()`, all returning `Path`; `stack.ensure_pylib() -> bool`.

- [ ] **Step 1: Write the failing test** (`tests/test_voice_stack.py`)

```python
"""The D:\\jarvis-stack paths and the sys.path hook for packages installed there."""

import sys

from jarvis.voice import stack


def test_root_follows_env(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_STACK_DIR", str(tmp_path))
    assert stack.root() == tmp_path
    assert stack.enroll_dir() == tmp_path / "voice" / "enroll"
    assert stack.wespeaker_model().name == "voxceleb_resnet34_LM.onnx"
    assert stack.corpus_dir() == tmp_path / "corpora" / "LibriSpeech" / "test-clean"


def test_default_root_is_d_drive(monkeypatch):
    monkeypatch.delenv("JARVIS_STACK_DIR", raising=False)
    assert str(stack.root()).lower() == r"d:\jarvis-stack"


def test_ensure_pylib_appends_once_and_last(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_STACK_DIR", str(tmp_path))
    (tmp_path / "pylib").mkdir()
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert stack.ensure_pylib() is True
    assert stack.ensure_pylib() is True
    assert sys.path.count(str(tmp_path / "pylib")) == 1
    # Appended, never prepended: it must not shadow numpy/torch in site-packages.
    assert sys.path[-1] == str(tmp_path / "pylib")


def test_missing_pylib_is_false(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_STACK_DIR", str(tmp_path / "nope"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert stack.ensure_pylib() is False
```

- [ ] **Step 2: Run the test and verify it fails.** Run `PYTHONPATH=src python -m pytest tests/test_voice_stack.py -q`. Expected: FAIL with `ImportError: cannot import name 'stack'`.

- [ ] **Step 3: Implement** `src/jarvis/voice/stack.py`

```python
"""Where JARVIS keeps its heavy voice things: `D:\\jarvis-stack`.

C: is 93% full and D: has ~95 GB free (2026-10-04), so packages, models,
corpora and Gautam's enrollment recordings live on D:. Everything here is a
path or a sys.path tweak - no I/O beyond `is_dir`.

`JARVIS_STACK_DIR` moves the whole tree (tests point it at a temp folder).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_ROOT = r"D:\jarvis-stack"


def root() -> Path:
    return Path(os.environ.get("JARVIS_STACK_DIR") or DEFAULT_ROOT)


def pylib() -> Path:
    """Packages installed with `pip install --target` (scripts/install_voice_stack.ps1)."""
    return root() / "pylib"


def voice_dir() -> Path:
    return root() / "voice"


def enroll_dir() -> Path:
    """Gautam's enrollment recordings, one folder per kind, encrypted at rest."""
    return voice_dir() / "enroll"


def models_dir() -> Path:
    return voice_dir() / "models"


def wespeaker_model() -> Path:
    return models_dir() / "wespeaker" / "voxceleb_resnet34_LM.onnx"


def vault_key() -> Path:
    return voice_dir() / "vault.key"


def corpus_dir() -> Path:
    """LibriSpeech test-clean: 40 speakers who are not Gautam."""
    return root() / "corpora" / "LibriSpeech" / "test-clean"


def cache_dir() -> Path:
    return voice_dir() / "cache"


def kokoro_dir() -> Path:
    return root() / "kokoro"


def torch_home() -> Path:
    """Where demucs keeps its separation model."""
    return root() / "torch"


def ensure_pylib() -> bool:
    """Make the D: packages importable. True when the folder exists.

    Appended, not prepended: a package that is also in the system
    site-packages keeps the system copy, so this can never shadow numpy or
    torch with a different build.
    """
    path = pylib()
    if not path.is_dir():
        return False
    text = str(path)
    if text not in sys.path:
        sys.path.append(text)
    return True
```

- [ ] **Step 4: Write** `scripts/install_voice_stack.ps1`

```powershell
# Install JARVIS's voice-stack packages and models onto D: (C: is nearly full).
# Safe to re-run: pip reinstalls the same pins, downloads skip existing files.
$ErrorActionPreference = "Stop"
$Stack = if ($env:JARVIS_STACK_DIR) { $env:JARVIS_STACK_DIR } else { "D:\jarvis-stack" }
$PyLib = Join-Path $Stack "pylib"
New-Item -ItemType Directory -Force $PyLib, (Join-Path $Stack "pip-cache") | Out-Null
$env:PIP_CACHE_DIR = Join-Path $Stack "pip-cache"
$env:PYTHONIOENCODING = "utf-8"

# One resolved list (2026-10-04, cp312 win_amd64), installed --no-deps so the
# numpy/torch/aiohttp already in the system site-packages are never duplicated.
$Packages = @(
  "praat-parselmouth==0.4.7", "noisereduce==3.0.3", "pyrnnoise==0.4.5", "librosa==1.0.0",
  "fastdtw==0.3.4", "demucs==4.1.0", "yt-dlp==2026.8.19", "shazamio==0.8.1",
  "shazamio_core==1.1.2", "aiofiles==23.2.1", "aiohttp-retry==2.9.1", "dataclass-factory==2.16",
  "pydub==0.25.1", "pycaw==20260927", "audiolab==0.5.2", "decorator==5.3.1", "lameenc==1.8.4",
  "lazy-loader==0.6", "msgpack==1.2.3", "numba==0.68.0", "llvmlite==0.50.0", "pooch==1.9.0",
  "soxr==1.1.0", "sphn==0.2.1", "humanize==4.16.0", "smart_open==8.0.2"
)
python -m pip install --quiet --no-deps --target $PyLib @Packages

# A .pth file in the system site-packages appends D:\jarvis-stack\pylib to sys.path.
$Site = python -c "import site; print(site.getsitepackages()[-1])"
Set-Content -Encoding ascii -Path (Join-Path $Site "jarvis-stack.pth") -Value $PyLib

$WeDir = Join-Path $Stack "voice\models\wespeaker"
New-Item -ItemType Directory -Force $WeDir | Out-Null
$Onnx = Join-Path $WeDir "voxceleb_resnet34_LM.onnx"
if (-not (Test-Path $Onnx)) {
  Invoke-WebRequest "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx" -OutFile $Onnx
}

$Corpus = Join-Path $Stack "corpora\LibriSpeech\test-clean"
if (-not (Test-Path $Corpus)) {
  $Tar = Join-Path $Stack "corpora\test-clean.tar.gz"
  New-Item -ItemType Directory -Force (Split-Path $Tar) | Out-Null
  Invoke-WebRequest "https://www.openslr.org/resources/12/test-clean.tar.gz" -OutFile $Tar
  tar -xzf $Tar -C (Split-Path $Tar)
  Remove-Item $Tar
}

python -c "import parselmouth, pyrnnoise, librosa, fastdtw, demucs, yt_dlp, shazamio, pycaw; print('voice stack OK')"
```

- [ ] **Step 5: Write the `.pth` file now.** The packages are already installed. Run:
  ```
  $Site = python -c "import site; print(site.getsitepackages()[-1])"; Set-Content -Encoding ascii -Path (Join-Path $Site "jarvis-stack.pth") -Value "D:\jarvis-stack\pylib"
  ```
  Then verify with `python -c "import parselmouth, pyrnnoise, librosa, fastdtw, yt_dlp, shazamio, pycaw; print('ok')"`. Expected: `ok`.

- [ ] **Step 6: Run the test and verify it passes.** Run `PYTHONPATH=src python -m pytest tests/test_voice_stack.py -q`. Expected: 4 passed.

- [ ] **Step 7: Commit.**
  ```
  git add src/jarvis/voice/stack.py scripts/install_voice_stack.ps1 tests/test_voice_stack.py
  git commit -m "Voice stack on D:: paths, pinned install, sys.path hook"
  ```

---

### Task 1: The front-end (lock-path filters + offline RNNoise)

**Files:**
- Create: `src/jarvis/voice/frontend.py`
- Test: `tests/test_voice_frontend.py`

**Interfaces:**
- Consumes: `stack.ensure_pylib()`.
- Produces: `FrontendConfig`; `Frontend(config=None, sample_rate=16000)`, with `.clean(audio) -> np.ndarray[float32]` and `.declick(x) -> np.ndarray[float32]`; `denoise_offline(audio, sample_rate=16000, noise_profile=None) -> np.ndarray[float32]` (same length as the input).

- [ ] **Step 1: Write the failing test** (`tests/test_voice_frontend.py`)

```python
"""The voice lock's front-end: hum, rumble and ticks out; the voice untouched."""

import time

import numpy as np

from jarvis.voice.frontend import Frontend, denoise_offline

SR = 16000


def tone(freq, seconds=1.0, amp=0.1):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def band_power(x, freq):
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    return spectrum[np.abs(freqs - freq) < 3].sum()


def test_mains_hum_is_notched_and_voice_band_kept():
    x = tone(50, 2.0, 0.3) + tone(1000, 2.0, 0.1)
    y = Frontend().clean(x)
    settle = SR // 2
    assert band_power(y[settle:], 50) < band_power(x[settle:], 50) * 10 ** (-20 / 10)
    ratio = band_power(y[settle:], 1000) / band_power(x[settle:], 1000)
    assert 10 ** (-1 / 10) < ratio < 10 ** (1 / 10)


def test_rumble_below_70hz_removed():
    y = Frontend().clean(tone(30, 2.0, 0.3))
    assert np.sqrt(np.mean(y[SR:] ** 2)) < 0.3 / np.sqrt(2) * 0.1


def test_watch_tick_removed_but_plosive_kept():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SR) * 0.01).astype(np.float32)
    tick = slice(4000, 4016)  # a 1 ms tick
    x[tick] += 0.8
    burst = slice(10000, 10480)  # a 30 ms plosive-like burst
    x[burst] += (rng.standard_normal(480) * 0.3).astype(np.float32)
    y = Frontend().declick(x)
    assert np.abs(y[tick]).max() < 0.1
    np.testing.assert_allclose(y[burst], x[burst])


def test_clean_is_fast_enough_for_every_command():
    x = (np.random.default_rng(1).standard_normal(5 * SR) * 0.05).astype(np.float32)
    frontend = Frontend()
    frontend.clean(x)
    started = time.perf_counter()
    frontend.clean(x)
    # The budget is 15 ms; 50 ms keeps a loaded test machine from flaking.
    assert time.perf_counter() - started < 0.05


def test_empty_audio_passes_through():
    assert Frontend().clean(np.zeros(0, np.float32)).size == 0


def test_offline_denoise_lowers_noise_and_keeps_length():
    rng = np.random.default_rng(2)
    noise = (rng.standard_normal(2 * SR) * 0.05).astype(np.float32)
    voice = tone(220, 2.0, 0.2) * (np.arange(2 * SR) > SR).astype(np.float32)
    y = denoise_offline(voice + noise)
    assert len(y) == 2 * SR
    assert np.sqrt(np.mean(y[: SR // 2] ** 2)) < np.sqrt(np.mean(noise[: SR // 2] ** 2))
```

- [ ] **Step 2: Run the test and verify it fails.** Run `PYTHONPATH=src python -m pytest tests/test_voice_frontend.py -q`. Expected: FAIL with `ModuleNotFoundError: jarvis.voice.frontend`.

- [ ] **Step 3: Implement** `src/jarvis/voice/frontend.py`

```python
"""Cheap, deterministic clean-up in front of the voice lock - and a slower,
neural one for the places that can afford it.

Two paths, because they have different budgets (measured 2026-10-04):

* `Frontend.clean` - rumble high-pass, 50 Hz mains-hum notches, de-click.
  scipy only, a few ms for 5 s of audio. This is what the lock sees on every
  command. Nothing neural on purpose: a speech enhancer's artefacts are not
  in the speaker models' training data and tend to *lower* verification
  accuracy.
* `denoise_offline` - RNNoise (Xiph), ~77 ms per second of audio on this
  CPU. Used where nobody is waiting: calibration measurements and the song
  clip before its lyrics are transcribed.

A watch tick lasts 1-3 ms; a plosive ("p", "t") rises slower and lasts
10-30 ms. The de-click only rewrites runs of at most `max_click_ms` whose
energy jumps `click_ratio_db` above the local median, so it removes ticks
and keyboard clacks and leaves consonants alone.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import gcd
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("jarvis.voice.frontend")

SAMPLE_RATE = 16000


@dataclass
class FrontendConfig:
    highpass_hz: float = 70.0
    #: India runs its mains at 50 Hz; the hum sits on it and its harmonics.
    mains_hz: float = 50.0
    hum_max_hz: float = 400.0
    notch_q: float = 30.0
    click_block_ms: float = 2.0
    click_context_ms: float = 50.0
    click_ratio_db: float = 12.0
    max_click_ms: float = 4.0


class Frontend:
    """High-pass, hum notches and de-click: the lock path's whole budget."""

    def __init__(self, config: Optional[FrontendConfig] = None, sample_rate: int = SAMPLE_RATE):
        from scipy import signal

        self.config = config or FrontendConfig()
        self.sample_rate = sample_rate
        cfg = self.config
        sections = [signal.butter(4, cfg.highpass_hz, btype="highpass", fs=sample_rate, output="sos")]
        hum = cfg.mains_hz
        while hum <= cfg.hum_max_hz and hum < sample_rate / 2:
            b, a = signal.iirnotch(hum, cfg.notch_q, fs=sample_rate)
            sections.append(signal.tf2sos(b, a))
            hum += cfg.mains_hz
        self._sos = np.vstack(sections)

    def clean(self, audio: Any) -> np.ndarray:
        from scipy import signal

        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        filtered = signal.sosfilt(self._sos, x).astype(np.float32)
        return self.declick(filtered)

    def declick(self, x: np.ndarray) -> np.ndarray:
        from scipy.ndimage import median_filter

        cfg = self.config
        block = max(1, int(self.sample_rate * cfg.click_block_ms / 1000))
        count = len(x) // block
        if count < 3:
            return x
        energy = (x[: count * block].reshape(count, block) ** 2).mean(axis=1) + 1e-12
        context = max(3, int(cfg.click_context_ms / cfg.click_block_ms)) | 1
        local = median_filter(energy, size=context, mode="nearest")
        flagged = energy > local * (10 ** (cfg.click_ratio_db / 10))
        longest = max(1, int(cfg.max_click_ms / cfg.click_block_ms))

        out = x.copy()
        i = 0
        while i < count:
            if not flagged[i]:
                i += 1
                continue
            j = i
            while j < count and flagged[j]:
                j += 1
            # Short and loud: a tick. Long and loud: a consonant or a word - keep.
            if j - i <= longest:
                start, end = i * block, min(len(x), j * block)
                left = float(out[start - 1]) if start > 0 else 0.0
                right = float(x[end]) if end < len(x) else 0.0
                out[start:end] = np.linspace(left, right, end - start, dtype=np.float32)
            i = j
        return out


def denoise_offline(
    audio: Any, sample_rate: int = SAMPLE_RATE, noise_profile: Any = None
) -> np.ndarray:
    """RNNoise, else spectral gating, else the clip unchanged. Same length out."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    try:
        return _rnnoise(x, sample_rate)
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"RNNoise failed, trying spectral gating: {e}")
    try:
        from .stack import ensure_pylib

        ensure_pylib()
        import noisereduce

        kwargs = {"y": x, "sr": sample_rate, "stationary": True}
        if noise_profile is not None and len(noise_profile):
            kwargs["y_noise"] = np.asarray(noise_profile, dtype=np.float32)
        return np.asarray(noisereduce.reduce_noise(**kwargs), dtype=np.float32)[: len(x)]
    except Exception as e:
        logger.warning(f"no denoiser available, clip left as is: {e}")
        return x


def _rnnoise(x: np.ndarray, sample_rate: int) -> np.ndarray:
    """RNNoise runs at 48 kHz on int16-scale samples (measured: float input
    is treated as near-silence)."""
    from .stack import ensure_pylib

    ensure_pylib()
    from pyrnnoise import RNNoise
    from scipy.signal import resample_poly

    g = gcd(48000, sample_rate)
    up, down = 48000 // g, sample_rate // g
    high = resample_poly(x, up, down)
    pcm = (np.clip(high, -1.0, 1.0) * 32767).astype(np.int16)
    model = RNNoise(48000)
    frames = [np.asarray(frame).reshape(-1) for _, frame in model.denoise_chunk(pcm, partial=True)]
    if not frames:
        return x
    y = np.concatenate(frames).astype(np.float32)[: len(high)] / 32768.0
    return resample_poly(y, down, up).astype(np.float32)[: len(x)]
```

- [ ] **Step 4: Run the test and verify it passes.** Run `PYTHONPATH=src python -m pytest tests/test_voice_frontend.py -q`. Expected: 6 passed.

- [ ] **Step 5: Commit.**
  ```
  git add src/jarvis/voice/frontend.py tests/test_voice_frontend.py
  git commit -m "Voice front-end: hum, rumble and ticks out; RNNoise for offline clips"
  ```

---

### Task 2: Vocal analysis and sick-voice simulation

**Files:**
- Create: `tests/voice_synth.py` (test helper)
- Create: `src/jarvis/voice/vocal_profile.py`
- Create: `src/jarvis/voice/augment.py`
- Test: `tests/test_voice_profile.py`

**Interfaces:**
- Consumes: `stack.ensure_pylib()`.
- Produces from `vocal_profile`:
  - `available() -> bool`;
  - `VocalSignature`, a dataclass with `formants`, `formant_iqr`, `vtl_cm`, `f0_median`, `f0_range_st`, `jitter`, `shimmer`, `hnr_db`, `nasal_ratio` and `voiced_seconds`, plus `to_dict()` and `from_dict()`;
  - `formant_track(audio, sr) -> np.ndarray (n, 4)`;
  - `median_formants(audio, sr) -> Optional[np.ndarray (4,)]`;
  - `vocal_tract_length_cm(formants) -> float`;
  - `analyze(audio, sr) -> VocalSignature`, which raises `ValueError` when there is too little voice;
  - `condition(today, baseline) -> str`.
- Produces from `augment`: `STATES`; `simulate(audio, state, severity=1.0, rng=None, sr=16000) -> np.ndarray`; `identity_kept(base, now, tolerance=0.08) -> bool`; `variants(clip, sr=16000, states=STATES, severities=(0.6, 1.0), seed=0, guard=True) -> List[Tuple[str, np.ndarray]]`.

- [ ] **Step 1: Write the synthetic-voice helper** (`tests/voice_synth.py`)

```python
"""Synthetic voices with known physics, so the lock's measurements can be checked.

A glottal pulse train (with 5 Hz vibrato, so Praat's pitch tracker behaves as
on a real voice) through five formant resonators. Five, not four: real male
speech has a resonance near 4.5 kHz, and with `max_number_of_formants=5`
Praat invents one if it is missing (measured 2026-10-04).
"""

import numpy as np
from scipy.signal import lfilter

SR = 16000
MALE = (700.0, 1220.0, 2600.0, 3500.0, 4500.0)
VOWELS = {
    "a": (730.0, 1090.0, 2440.0, 3500.0, 4500.0),
    "i": (300.0, 2250.0, 3000.0, 3700.0, 4500.0),
    "u": (320.0, 870.0, 2240.0, 3400.0, 4500.0),
}


def vowel(f0=120.0, formants=MALE, seconds=2.0, vibrato=0.01, seed=0, amp=0.4):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    inst = f0 * (1 + vibrato * np.sin(2 * np.pi * 5 * t))
    phase = np.cumsum(inst / SR)
    pulses = np.diff(np.floor(phase), prepend=0.0)
    x = lfilter([1.0], [1.0, -1.8, 0.81], pulses) + rng.standard_normal(n) * 1e-4
    for i, freq in enumerate(formants):
        bandwidth = 60.0 + 20.0 * i
        r = np.exp(-np.pi * bandwidth / SR)
        theta = 2 * np.pi * freq / SR
        x = lfilter([1 - r], [1.0, -2 * r * np.cos(theta), r * r], x)
    return (x / (np.abs(x).max() + 1e-12) * amp).astype(np.float32)


def speaker_clip(scale=1.0, f0=120.0, seed=0, seconds_per_vowel=0.8):
    """One synthetic 'speaker': three vowels, every formant scaled by `scale`
    (a shorter vocal tract scales all resonances up)."""
    # `seed` also nudges the pitch (±3%), so two takes are not sample-identical.
    take = 1 + 0.01 * (seed % 7 - 3)
    parts = [
        vowel(f0=f0 * (1 + 0.03 * k) * take, formants=tuple(f * scale for f in VOWELS[v]),
              seconds=seconds_per_vowel, seed=seed * 10 + k)
        for k, v in enumerate(("a", "i", "u"))
    ]
    gap = np.zeros(int(0.1 * SR), np.float32)
    return np.concatenate([parts[0], gap, parts[1], gap, parts[2]])
```

- [ ] **Step 2: Write the failing test** (`tests/test_voice_profile.py`)

```python
"""Formants, tract length and condition - and the simulated cold that keeps them."""

import numpy as np
import pytest

from jarvis.voice import stack

stack.ensure_pylib()
pytest.importorskip("parselmouth")

from jarvis.voice import augment, vocal_profile  # noqa: E402
from jarvis.voice.augment import STATES, identity_kept, simulate, variants  # noqa: E402
from jarvis.voice.vocal_profile import analyze, condition, median_formants, vocal_tract_length_cm  # noqa: E402
from voice_synth import MALE, SR, vowel  # noqa: E402


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def test_formants_and_pitch_measured_on_known_vowel():
    sig = analyze(vowel())
    assert abs(sig.formants[0] - 700) / 700 < 0.08
    assert abs(sig.formants[1] - 1220) / 1220 < 0.08
    assert abs(sig.f0_median - 120) < 3
    assert sig.voiced_seconds > 1.5


def test_tract_length_from_dispersion():
    assert vocal_tract_length_cm([500, 1500, 2500, 3500]) == pytest.approx(17.5)
    assert vocal_tract_length_cm([500, 400, 300, 200]) == 0.0


def test_lower_formants_measure_as_a_longer_tract():
    long = analyze(vowel())
    short = analyze(vowel(formants=tuple(f * 1.15 for f in MALE)))
    assert long.vtl_cm > short.vtl_cm


def test_too_little_voice_raises():
    with pytest.raises(ValueError):
        analyze(np.zeros(SR, np.float32))


def test_signature_round_trips_through_dict():
    sig = analyze(vowel())
    assert vocal_profile.VocalSignature.from_dict(sig.to_dict()) == sig


def test_hoarse_lowers_harmonicity():
    base = analyze(vowel())
    rough = analyze(simulate(vowel(), "hoarse", 1.0, rng=np.random.default_rng(0)))
    assert rough.hnr_db < base.hnr_db - 2


def test_congested_damps_the_nasal_band():
    base = analyze(vowel())
    blocked = analyze(simulate(vowel(), "congested", 1.0))
    assert blocked.nasal_ratio < base.nasal_ratio


def test_strained_raises_pitch_and_keeps_formants():
    v = vowel()
    y = simulate(v, "strained", 1.0, rng=np.random.default_rng(0))
    assert analyze(y).f0_median > analyze(v).f0_median * 1.04
    assert identity_kept(median_formants(v), median_formants(y))


def test_fatigued_lowers_pitch_and_slows_down():
    v = vowel()
    y = simulate(v, "fatigued", 1.0)
    assert len(y) > len(v) * 1.03
    assert analyze(y).f0_median < analyze(v).f0_median * 0.98


def test_identity_guard_rejects_a_formant_shift():
    from scipy.signal import resample

    v = vowel()
    # Played back 20% faster: every resonance moves up 20% - another person.
    shifted = resample(v, int(len(v) / 1.2)).astype(np.float32)
    assert not identity_kept(median_formants(v), median_formants(shifted))


def test_variants_keep_identity_level_and_range():
    v = vowel(seconds=2.5)
    out = variants(v, seed=0)
    assert out
    assert {state for state, _ in out} <= set(STATES)
    base = median_formants(v)
    for _state, y in out:
        assert identity_kept(base, median_formants(y))
        assert abs(20 * np.log10(rms(y) / rms(v))) < 1.0
        assert np.abs(y).max() <= 1.0


def test_unknown_state_is_an_error():
    with pytest.raises(ValueError):
        augment.simulate(vowel(), "zombie")


def test_condition_labels():
    base = analyze(vowel())
    assert condition(base, base) == "normal"
    hoarse = analyze(simulate(vowel(), "hoarse", 1.0, rng=np.random.default_rng(1)))
    assert condition(hoarse, base) == "hoarse"
```

- [ ] **Step 3: Run the test and verify it fails.** Run `PYTHONPATH=src python -m pytest tests/test_voice_profile.py -q`. Expected: FAIL with `ImportError: cannot import name 'augment'`.

- [ ] **Step 4: Implement** `src/jarvis/voice/vocal_profile.py`

```python
"""What his voice is made of: formants, vocal-tract length, and condition.

Praat (via parselmouth) does the measuring - Burg formants, autocorrelation
pitch, jitter, shimmer, harmonicity. 3 s of audio costs ~24 ms here.

Two kinds of number come out, used very differently:

* **Identity** - median F1-F4 over voiced frames, their spread, and the
  vocal-tract length implied by formant dispersion. These move little when
  he is ill. They feed the structural layer and the augmentation guard.
* **Condition** - F0, jitter, shimmer, HNR, nasal ratio. These are exactly
  what a cold changes, so they are *never* identity evidence (both of
  Gautam's briefs asked for that). They only label how he sounds today.

Formants are not "immutable bone": F1 and F2 move with every vowel. What is
stable per speaker is their long-term distribution and the tract length
(carried mostly by the F3/F4 spacing). That is what is measured here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 16000
SPEED_OF_SOUND_CM_S = 35000.0
#: Praat's standard ceiling for an adult male voice.
MAX_FORMANT_HZ = 5000.0
#: 600 Hz covers singing as well as speech.
PITCH_FLOOR, PITCH_CEILING = 75.0, 600.0
#: A "formant" wider than this is Praat fitting noise, not a resonance.
MAX_BANDWIDTH_HZ = 400.0
MIN_FRAMES = 5


def available() -> bool:
    from .stack import ensure_pylib

    ensure_pylib()
    import importlib.util

    return importlib.util.find_spec("parselmouth") is not None


@dataclass
class VocalSignature:
    formants: Tuple[float, float, float, float]
    formant_iqr: Tuple[float, float, float, float]
    vtl_cm: float
    f0_median: float
    f0_range_st: float
    jitter: float
    shimmer: float
    hnr_db: float
    nasal_ratio: float
    voiced_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VocalSignature":
        values = dict(data)
        values["formants"] = tuple(float(v) for v in data["formants"])
        values["formant_iqr"] = tuple(float(v) for v in data["formant_iqr"])
        for key in ("vtl_cm", "f0_median", "f0_range_st", "jitter", "shimmer",
                    "hnr_db", "nasal_ratio", "voiced_seconds"):
            values[key] = float(data[key])
        return cls(**values)


def _sound(audio: Any, sr: int):
    from .stack import ensure_pylib

    ensure_pylib()
    import parselmouth

    return parselmouth.Sound(np.asarray(audio, dtype=np.float64).reshape(-1), sampling_frequency=sr)


def _voiced(snd) -> Tuple[np.ndarray, np.ndarray]:
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    f0 = pitch.selected_array["frequency"]
    times = np.asarray(pitch.xs())
    return times[f0 > 0], f0[f0 > 0]


def _formants_at(snd, times: Sequence[float]) -> np.ndarray:
    formant = snd.to_formant_burg(
        time_step=0.01, max_number_of_formants=5, maximum_formant=MAX_FORMANT_HZ
    )
    rows = []
    for t in times:
        values = [formant.get_value_at_time(i, t) for i in range(1, 5)]
        if any(math.isnan(v) for v in values):
            continue
        if not (formant.get_bandwidth_at_time(1, t) < MAX_BANDWIDTH_HZ
                and formant.get_bandwidth_at_time(2, t) < MAX_BANDWIDTH_HZ):
            continue
        rows.append(values)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


def formant_track(audio: Any, sr: int = SAMPLE_RATE) -> np.ndarray:
    """F1-F4 on every voiced frame with credible bandwidths, shape (n, 4)."""
    snd = _sound(audio, sr)
    times, _ = _voiced(snd)
    return _formants_at(snd, times)


def median_formants(audio: Any, sr: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    track = formant_track(audio, sr)
    if len(track) < MIN_FRAMES:
        return None
    return np.median(track, axis=0)


def vocal_tract_length_cm(formants: Sequence[float]) -> float:
    """Tract length from formant dispersion: VTL = c / (2 * mean spacing).

    0.0 when the formants are not ascending (nothing credible to measure).
    """
    f = [float(v) for v in list(formants)[:4]]
    if len(f) < 4 or f[3] <= f[0]:
        return 0.0
    dispersion = (f[3] - f[0]) / 3.0
    return SPEED_OF_SOUND_CM_S / (2.0 * dispersion)


def nasal_ratio(audio: Any, sr: int, times: Sequence[float]) -> float:
    """Energy at 200-300 Hz (the nasal murmur) over 300-2500 Hz, on voiced frames."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    width = int(0.04 * sr)
    window = np.hanning(width)
    freqs = np.fft.rfftfreq(width, 1.0 / sr)
    low = (freqs >= 200) & (freqs < 300)
    mid = (freqs >= 300) & (freqs < 2500)
    num = den = 0.0
    for t in times:
        start = int(t * sr) - width // 2
        if start < 0 or start + width > len(x):
            continue
        spectrum = np.abs(np.fft.rfft(x[start:start + width] * window)) ** 2
        num += float(spectrum[low].sum())
        den += float(spectrum[mid].sum())
    return num / den if den > 0 else 0.0


def _finite(value: float, fallback: float = 0.0) -> float:
    return float(value) if value == value and math.isfinite(value) else fallback


def analyze(audio: Any, sr: int = SAMPLE_RATE) -> VocalSignature:
    from parselmouth.praat import call

    snd = _sound(audio, sr)
    times, f0 = _voiced(snd)
    track = _formants_at(snd, times)
    if len(track) < MIN_FRAMES:
        raise ValueError("too little voiced speech to measure")
    medians = np.median(track, axis=0)
    iqr = np.percentile(track, 75, axis=0) - np.percentile(track, 25, axis=0)

    points = call(snd, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEILING)
    jitter = call(points, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call([snd, points], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    harmonicity = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=PITCH_FLOOR)
    hnr_values = harmonicity.values[harmonicity.values > -200]

    return VocalSignature(
        formants=tuple(float(v) for v in medians),
        formant_iqr=tuple(float(v) for v in iqr),
        vtl_cm=vocal_tract_length_cm(medians),
        f0_median=float(np.median(f0)),
        f0_range_st=float(12.0 * np.log2(np.percentile(f0, 95) / max(np.percentile(f0, 5), 1e-6))),
        jitter=_finite(jitter),
        shimmer=_finite(shimmer),
        hnr_db=float(hnr_values.mean()) if hnr_values.size else 0.0,
        nasal_ratio=nasal_ratio(audio, sr, times),
        voiced_seconds=len(times) * 0.01,
    )


def condition(today: VocalSignature, baseline: VocalSignature) -> str:
    """'normal', 'hoarse', 'congested' or 'strained' - a label, never evidence."""
    if today.hnr_db < baseline.hnr_db - 4 or (baseline.jitter and today.jitter > baseline.jitter * 1.8):
        return "hoarse"
    if baseline.nasal_ratio > 0 and today.nasal_ratio < baseline.nasal_ratio * 0.6:
        return "congested"
    if today.f0_median > baseline.f0_median * 1.12:
        return "strained"
    return "normal"
```

- [ ] **Step 5: Implement** `src/jarvis/voice/augment.py`

```python
"""Gautam's voice the way it sounds with a cold - simulated from his own clips.

The lock should know him on a sick day without ever having heard him sick.
So enrollment takes each of his clips and makes ill versions of it:

* hoarse    - cycle-to-cycle jitter (micro time-warp) and shimmer (gain
              wobble), plus breath noise at 2-6 kHz riding on his own
              envelope: inflamed vocal folds;
* congested - the nasal murmur near 250 Hz damped, the 1 kHz region smeared,
              highs rolled off: a blocked nose (hyponasality);
* strained  - flatter spectral tilt, pressed (compressed) phonation, pitch
              up ~7% by PSOLA;
* fatigued  - duller tilt, pitch down ~0.75 semitone, 5% slower;
* cold      - hoarse and congested together.

Pitch and tempo change through Praat's PSOLA ("Change gender" with formant
ratio 1.0), which moves F0 and leaves the resonances where they were.

**The identity guard.** After every variant, F1-F3 are re-measured. A variant
whose formants moved more than 8% no longer sounds like him with a cold - it
sounds like someone else - and is thrown away. Training the lock on it would
teach it to accept a stranger.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("jarvis.voice.augment")

SAMPLE_RATE = 16000
STATES = ("hoarse", "congested", "strained", "fatigued", "cold")
IDENTITY_TOLERANCE = 0.08


# ---- filters (RBJ audio-EQ cookbook biquads) --------------------------------


def _peaking(x: np.ndarray, sr: int, freq: float, gain_db: float, q: float) -> np.ndarray:
    from scipy.signal import lfilter

    a_gain = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a_gain, -2 * np.cos(w0), 1 - alpha * a_gain])
    a = np.array([1 + alpha / a_gain, -2 * np.cos(w0), 1 - alpha / a_gain])
    return lfilter(b / a[0], a / a[0], x)


def _shelf(x: np.ndarray, sr: int, freq: float, gain_db: float, high: bool = True) -> np.ndarray:
    from scipy.signal import lfilter

    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    cosw = np.cos(w0)
    alpha = np.sin(w0) / 2 * np.sqrt(2)  # shelf slope S = 1
    root = 2 * np.sqrt(A) * alpha
    if high:
        b = [A * ((A + 1) + (A - 1) * cosw + root), -2 * A * ((A - 1) + (A + 1) * cosw),
             A * ((A + 1) + (A - 1) * cosw - root)]
        a = [(A + 1) - (A - 1) * cosw + root, 2 * ((A - 1) - (A + 1) * cosw),
             (A + 1) - (A - 1) * cosw - root]
    else:
        b = [A * ((A + 1) - (A - 1) * cosw + root), 2 * A * ((A - 1) - (A + 1) * cosw),
             A * ((A + 1) - (A - 1) * cosw - root)]
        a = [(A + 1) + (A - 1) * cosw + root, -2 * ((A - 1) + (A + 1) * cosw),
             (A + 1) + (A - 1) * cosw - root]
    b, a = np.array(b), np.array(a)
    return lfilter(b / a[0], a / a[0], x)


def _smooth_noise(n: int, sr: int, rate_hz: float, rng) -> np.ndarray:
    """Unit-variance random wobble that changes `rate_hz` times a second."""
    points = max(2, int(n / sr * rate_hz) + 2)
    knots = rng.standard_normal(points)
    return np.interp(np.linspace(0, points - 1, n), np.arange(points), knots)


def _envelope(x: np.ndarray, sr: int) -> np.ndarray:
    width = max(1, int(0.02 * sr))
    return np.sqrt(np.convolve(x ** 2, np.ones(width) / width, mode="same"))


def _band_noise(n: int, sr: int, low: float, high: float, rng) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    sos = butter(4, [low, min(high, sr / 2 - 100)], btype="bandpass", fs=sr, output="sos")
    noise = sosfilt(sos, rng.standard_normal(n))
    return noise / (np.std(noise) + 1e-12)


def _psola(x: np.ndarray, sr: int, pitch_factor: float, duration_factor: float = 1.0) -> np.ndarray:
    """Move pitch and tempo, leave formants (Praat "Change gender", ratio 1.0)."""
    from .stack import ensure_pylib

    ensure_pylib()
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=sr)
    f0 = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600).selected_array["frequency"]
    voiced = f0[f0 > 0]
    if voiced.size == 0:
        return np.asarray(x, dtype=np.float64)
    target = float(np.median(voiced)) * pitch_factor
    out = call(snd, "Change gender", 75, 600, 1.0, target, 1.0, duration_factor)
    return np.asarray(out.values, dtype=np.float64).reshape(-1)


# ---- states -----------------------------------------------------------------


def _hoarse(x, sr, severity, rng):
    n = len(x)
    t = np.arange(n) / sr
    warped = np.interp(t + _smooth_noise(n, sr, 150.0, rng) * 0.00015 * severity, t, x)
    wobble = 1.0 + _smooth_noise(n, sr, 120.0, rng) * 0.10 * severity
    snr_db = 20.0 - 10.0 * severity  # breath noise 10-20 dB under the voice
    breath = _band_noise(n, sr, 2000.0, 6000.0, rng) * _envelope(x, sr) * 10 ** (-snr_db / 20)
    return warped * wobble + breath


def _congested(x, sr, severity, rng):
    y = _peaking(x, sr, 250.0, -9.0 * severity, 1.5)
    y = _peaking(y, sr, 1000.0, -3.0 * severity, 2.0)
    return _shelf(y, sr, 3000.0, -5.0 * severity, high=True)


def _strained(x, sr, severity, rng):
    y = _shelf(x, sr, 1500.0, 5.0 * severity, high=True)
    y = np.tanh(2.0 * y) / np.tanh(2.0)
    return _psola(y, sr, 1.0 + 0.07 * severity)


def _fatigued(x, sr, severity, rng):
    y = _shelf(x, sr, 1500.0, -3.0 * severity, high=True)
    return _psola(y, sr, 2 ** (-0.75 * severity / 12), 1.0 + 0.05 * severity)


def _cold(x, sr, severity, rng):
    return _congested(_hoarse(x, sr, severity, rng), sr, severity, rng)


_STATES = {
    "hoarse": _hoarse, "congested": _congested, "strained": _strained,
    "fatigued": _fatigued, "cold": _cold,
}


def simulate(audio: Any, state: str, severity: float = 1.0, rng=None, sr: int = SAMPLE_RATE) -> np.ndarray:
    """One ill version of `audio`, at the same loudness, inside [-1, 1]."""
    if state not in _STATES:
        raise ValueError(f"unknown vocal state {state!r}; known: {', '.join(STATES)}")
    rng = rng or np.random.default_rng(0)
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    y = _STATES[state](x, sr, float(severity), rng)
    level_in = np.sqrt(np.mean(x ** 2)) + 1e-12
    level_out = np.sqrt(np.mean(y ** 2)) + 1e-12
    y = y * (level_in / level_out)
    peak = np.abs(y).max()
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


def identity_kept(base: Optional[Sequence[float]], now: Optional[Sequence[float]],
                  tolerance: float = IDENTITY_TOLERANCE) -> bool:
    """True when F1-F3 each moved by at most `tolerance` (relative)."""
    if base is None or now is None:
        return False
    return all(abs(float(now[i]) - float(base[i])) <= tolerance * float(base[i]) for i in range(3))


def variants(
    clip: Any,
    sr: int = SAMPLE_RATE,
    states: Sequence[str] = STATES,
    severities: Sequence[float] = (0.6, 1.0),
    seed: int = 0,
    guard: bool = True,
) -> List[Tuple[str, np.ndarray]]:
    """Every state x severity, minus the ones the identity guard throws out."""
    from .vocal_profile import median_formants

    rng = np.random.default_rng(seed)
    base = median_formants(clip, sr) if guard else None
    if guard and base is None:
        return []  # too little voice to know what "him" is; make nothing
    out: List[Tuple[str, np.ndarray]] = []
    for state in states:
        for severity in severities:
            y = simulate(clip, state, severity, rng=rng, sr=sr)
            if guard and not identity_kept(base, median_formants(y, sr)):
                logger.debug(f"variant {state}@{severity} moved the formants; discarded")
                continue
            out.append((state, y))
    return out
```

- [ ] **Step 6: Run the test and verify it passes.** Run `PYTHONPATH=src python -m pytest tests/test_voice_profile.py -q`. Expected: 13 passed.
  - If `test_strained_raises_pitch_and_keeps_formants` fails the identity assertion, lower the strained shelf gain from 5.0 to 3.0 dB.
  - If `test_condition_labels` fails, print both signatures and adjust only the `condition()` margins.
  - Never weaken `IDENTITY_TOLERANCE`.

- [ ] **Step 7: Commit.**
  ```
  git add tests/voice_synth.py src/jarvis/voice/vocal_profile.py src/jarvis/voice/augment.py tests/test_voice_profile.py
  git commit -m "Vocal analysis (Praat) and simulated cold, with an identity guard"
  ```

---

### Task 3: The scoring components (embedders, vault, structural, cadence, fusion)

There are five small modules here. Each one stands alone and has its own test file. Task 4 composes them.

**Files:**
- Create: `src/jarvis/voice/embedders.py`, `src/jarvis/voice/vault.py`, `src/jarvis/voice/structural.py`, `src/jarvis/voice/cadence.py` and `src/jarvis/voice/fusion.py`
- Test: `tests/test_voice_embedders.py`, `tests/test_voice_vault.py`, `tests/test_voice_structural.py`, `tests/test_voice_cadence.py` and `tests/test_voice_fusion.py`

**Interfaces (produces):**
- `EcapaEmbedder(model_dir)` and `WeSpeakerEmbedder(model_path)`.
  - Both have `.name`, `.warm()`, `.embed(audio) -> np.ndarray[float32]` and `.embed_batch(clips) -> np.ndarray (n, d)`.
  - `WeSpeakerEmbedder.features(audio) -> np.ndarray (frames, 80)` is a static method, and `WeSpeakerEmbedder.available()` is an instance method.
- `VaultError`; `Vault(key_file, *, protect=dpapi_protect, unprotect=dpapi_unprotect, create=True)`.
  - Methods: `.encrypt(data, *, aad=b"")`, `.decrypt(blob, *, aad=b"")`, `.write(path, data)`, `.read(path) -> bytes`, `.sign(payload: dict) -> dict` and `.verify(payload: dict) -> bool`.
- `structural`: `FEATURE_DIM == 44`; `lpc_frames(frames, order=20)`; `lpc_to_cepstrum(a, count=20)`; `frame_features(audio, sr=16000) -> np.ndarray (n, 44)`.
  - `StructuralModel` is a dataclass of `weights`, `means`, `variances` and `speaker_means`.
  - Its methods: `.train_ubm(feature_sets, components=64, max_frames=120_000, seed=0)` (classmethod), `.adapt(feature_sets, relevance=16.0) -> StructuralModel`, `.llr(feats) -> float` (NaN when empty; ValueError when not adapted), `.adapted`, `.to_bytes()` and `.from_bytes()`.
- `cadence`: `WAKE_SPELLINGS`; `locate_wake_word(words, pad_s=0.05) -> Optional[(start, end)]`; `cut(audio, span, sr=16000)`; `trim_silence(audio, sr=16000)`; `mfcc_frames(audio, sr=16000) -> (T, 39)`; `dtw_cost(a, b) -> float`.
  - `WakeTemplates(templates, threshold=inf)` has `.best_cost(feats)`, `.accepts(feats)`, `.to_bytes()`, `.from_bytes()` and `.fit_threshold(owner_costs, impostor_costs, margin=1.15) -> (threshold, impostor_pass_rate)` (staticmethod).
- `fusion`: `FAST_FEATURES = ("ecapa", "wespeaker")`; `FULL_FEATURES = ("ecapa", "wespeaker", "gmm_llr", "vtl_z")`.
  - `FusionModel(features)` has `.fit(positives, negatives, seed=0) -> self`, `.probability(row) -> float` (ValueError on wrong width), `.probabilities(rows) -> np.ndarray`, `.to_bytes()` and `.from_bytes()`.
  - Also `threshold_at_far(impostor_probs, far=0.002) -> float`, which is 1.0 when there are no impostors and never below 0.5; `rate(probs, threshold) -> float`; and `upper95(k, n) -> float`.

- [ ] **Step 1: Write the failing tests.**

`tests/test_voice_embedders.py`:

```python
"""The two speaker networks: ECAPA (batched) and WeSpeaker ResNet34 (ONNX)."""

from pathlib import Path

import numpy as np
import pytest

from jarvis.voice import stack
from jarvis.voice.embedders import EcapaEmbedder, WeSpeakerEmbedder
from voice_synth import SR, speaker_clip

ECAPA_DIR = Path(__file__).resolve().parents[1] / "data" / "models" / "spkrec-ecapa"
needs_wespeaker = pytest.mark.skipif(not stack.wespeaker_model().is_file(), reason="WeSpeaker model not on D:")
needs_ecapa = pytest.mark.skipif(not (ECAPA_DIR / "hyperparams.yaml").is_file(), reason="ECAPA model not downloaded")


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_fbank_matches_wespeakers_own_frontend():
    noise = (np.random.default_rng(0).standard_normal(SR) * 0.05).astype(np.float32)
    feats = WeSpeakerEmbedder.features(noise)
    assert feats.shape == (98, 80)  # 1 + (16000 - 400) // 160 frames of 80 mel bins
    assert np.allclose(feats.mean(axis=0), 0.0, atol=1e-3)  # mean-normalised


@needs_wespeaker
def test_wespeaker_embeds_256_deterministically():
    emb = WeSpeakerEmbedder(stack.wespeaker_model())
    clip = speaker_clip()
    a, b = emb.embed(clip), emb.embed(clip)
    assert a.shape == (256,) and np.isfinite(a).all()
    assert cos(a, b) > 0.9999


@needs_wespeaker
def test_wespeaker_likes_a_second_take_more_than_another_speaker():
    emb = WeSpeakerEmbedder(stack.wespeaker_model())
    me = emb.embed(speaker_clip(1.0, 120, seed=0))
    again = emb.embed(speaker_clip(1.0, 120, seed=1))
    other = emb.embed(speaker_clip(1.25, 200, seed=1))
    assert cos(me, again) > cos(me, other)


@needs_ecapa
def test_ecapa_batch_with_padding_matches_single():
    emb = EcapaEmbedder(ECAPA_DIR)
    long_clip, short_clip = speaker_clip(seed=0), speaker_clip(1.2, 180, seed=1)[:SR]
    batch = emb.embed_batch([long_clip, short_clip])
    assert batch.shape == (2, 192)
    assert cos(batch[1], emb.embed(short_clip)) > 0.99
    assert emb.embed_batch([]).shape == (0, 192)
```

`tests/test_voice_vault.py`:

```python
"""His voiceprint encrypted at rest, and thresholds nobody can quietly edit."""

import pytest

from jarvis.voice.vault import Vault, VaultError


def fake_protect(data):
    return b"P" + bytes(reversed(data))


def fake_unprotect(blob):
    if not blob.startswith(b"P"):
        raise ValueError("not ours")
    return bytes(reversed(blob[1:]))


def make(path, **kw):
    return Vault(path, protect=fake_protect, unprotect=fake_unprotect, **kw)


@pytest.fixture
def vault(tmp_path):
    return make(tmp_path / "vault.key")


def test_round_trip_and_fresh_nonce(vault):
    blob = vault.encrypt(b"voiceprint")
    assert b"voiceprint" not in blob
    assert vault.decrypt(blob) == b"voiceprint"
    assert vault.encrypt(b"voiceprint") != blob


def test_flipped_bit_is_refused(vault):
    blob = bytearray(vault.encrypt(b"voiceprint"))
    blob[-1] ^= 1
    with pytest.raises(VaultError):
        vault.decrypt(bytes(blob))


def test_a_file_cannot_be_renamed_into_another(vault, tmp_path):
    vault.write(tmp_path / "a.bin", b"secret")
    (tmp_path / "b.bin").write_bytes((tmp_path / "a.bin").read_bytes())
    assert vault.read(tmp_path / "a.bin") == b"secret"
    with pytest.raises(VaultError):
        vault.read(tmp_path / "b.bin")


def test_another_key_cannot_open(vault, tmp_path):
    blob = vault.encrypt(b"x")
    with pytest.raises(VaultError):
        make(tmp_path / "other.key").decrypt(blob)


def test_signed_json_catches_a_changed_threshold(vault):
    signed = vault.sign({"version": 2, "thresholds": {"p_accept": 0.97}})
    assert vault.verify(signed)
    signed["thresholds"]["p_accept"] = 0.0
    assert not vault.verify(signed)
    assert not vault.verify({"version": 2})


def test_key_is_created_once_and_reused(tmp_path):
    blob = make(tmp_path / "k").encrypt(b"x")
    assert make(tmp_path / "k").decrypt(blob) == b"x"


def test_missing_key_without_create_is_an_error(tmp_path):
    with pytest.raises(VaultError):
        make(tmp_path / "k", create=False).encrypt(b"x")


def test_unreadable_key_is_an_error(tmp_path):
    (tmp_path / "k").write_bytes(b"garbage")
    with pytest.raises(VaultError):
        make(tmp_path / "k").encrypt(b"x")


def test_real_dpapi_round_trip(tmp_path):
    pytest.importorskip("win32crypt")
    v = Vault(tmp_path / "k")
    assert v.decrypt(v.encrypt(b"his voice")) == b"his voice"
    assert len((tmp_path / "k").read_bytes()) > 32  # a DPAPI blob, never the bare key
```

`tests/test_voice_structural.py`:

```python
"""Layer 2: LPC cepstra + formants, GMM-UBM, MAP adaptation, log-likelihood ratio."""

import numpy as np
import pytest
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter

from jarvis.voice import stack

stack.ensure_pylib()
pytest.importorskip("parselmouth")

from jarvis.voice.structural import (  # noqa: E402
    FEATURE_DIM, StructuralModel, frame_features, lpc_frames, lpc_to_cepstrum,
)
from voice_synth import speaker_clip  # noqa: E402


def test_levinson_matches_a_toeplitz_solve():
    rng = np.random.default_rng(0)
    frames = np.stack([lfilter([1], [1, -0.9, 0.4], rng.standard_normal(400)) * np.hamming(400)
                       for _ in range(3)])
    a = lpc_frames(frames, order=8)
    for k, frame in enumerate(frames):
        r = np.correlate(frame, frame, "full")[399:399 + 9]
        np.testing.assert_allclose(a[k, 1:], solve_toeplitz(r[:8], -r[1:9]), rtol=1e-4, atol=1e-6)


def test_cepstrum_of_a_one_pole_filter():
    c = lpc_to_cepstrum(np.array([[1.0, -0.5]]), count=5)
    np.testing.assert_allclose(c[0], [0.5 ** m / m for m in range(1, 6)])


def test_frame_features_on_voice():
    feats = frame_features(speaker_clip())
    assert feats.shape[1] == FEATURE_DIM and len(feats) > 50
    assert np.isfinite(feats).all()


def test_silence_has_no_frames():
    assert frame_features(np.zeros(16000, np.float32)).shape == (0, FEATURE_DIM)


@pytest.fixture(scope="module")
def model():
    others = [frame_features(speaker_clip(scale, f0, seed=s))
              for scale, f0 in [(0.9, 100), (1.1, 140), (1.2, 170), (0.95, 210), (1.05, 110)]
              for s in (0, 1)]
    ubm = StructuralModel.train_ubm(others, components=8, seed=0)
    return ubm.adapt([frame_features(speaker_clip(1.0, 120, seed=s)) for s in (0, 1, 2)])


def test_owner_scores_above_a_stranger(model):
    mine = model.llr(frame_features(speaker_clip(1.0, 120, seed=5)))
    stranger = model.llr(frame_features(speaker_clip(1.25, 190, seed=5)))
    assert mine > 0
    assert mine > stranger


def test_unadapted_model_refuses_to_score():
    ubm = StructuralModel.train_ubm([frame_features(speaker_clip(seed=0))], components=4)
    with pytest.raises(ValueError):
        ubm.llr(frame_features(speaker_clip(seed=1)))


def test_bytes_round_trip(model):
    clone = StructuralModel.from_bytes(model.to_bytes())
    feats = frame_features(speaker_clip(seed=6))
    assert clone.llr(feats) == pytest.approx(model.llr(feats))


def test_empty_features_score_nan(model):
    assert np.isnan(model.llr(np.zeros((0, FEATURE_DIM))))
```

`tests/test_voice_cadence.py`:

```python
"""How he says "Jarvis": locate the word, MFCC trajectories, DTW."""

import math

import numpy as np
import pytest

from jarvis.voice import stack

stack.ensure_pylib()
pytest.importorskip("librosa")

from jarvis.voice.cadence import (  # noqa: E402
    WakeTemplates, cut, dtw_cost, locate_wake_word, mfcc_frames, trim_silence,
)
from voice_synth import SR, speaker_clip, vowel  # noqa: E402


def test_locates_jarvis_and_its_misspellings():
    words = [("Hey", 0.0, 0.2), ("Jervis,", 0.25, 0.7), ("open", 0.8, 1.0)]
    assert locate_wake_word(words) == pytest.approx((0.20, 0.75))
    assert locate_wake_word([("open", 0.0, 1.0)]) is None


def test_cut_clamps_to_the_audio():
    x = np.arange(SR, dtype=np.float32)
    assert len(cut(x, (0.5, 2.0))) == SR // 2


def test_trim_silence_keeps_the_word():
    word = vowel(seconds=0.4)
    padded = np.concatenate([np.zeros(SR // 2, np.float32), word, np.zeros(SR // 2, np.float32)])
    assert abs(len(trim_silence(padded)) - len(word)) < 0.05 * SR


def test_mfcc_frames_shape():
    feats = mfcc_frames(vowel(seconds=0.6))
    assert feats.shape[1] == 39 and len(feats) > 50


def test_a_slower_take_costs_less_than_another_voice():
    word = mfcc_frames(speaker_clip(1.0, 120, seed=0, seconds_per_vowel=0.25))
    slower = mfcc_frames(speaker_clip(1.0, 120, seed=1, seconds_per_vowel=0.35))
    other = mfcc_frames(speaker_clip(1.3, 200, seed=1, seconds_per_vowel=0.25))
    assert dtw_cost(word, slower) < dtw_cost(word, other)


def test_threshold_fit_and_round_trip():
    templates = WakeTemplates([mfcc_frames(speaker_clip(seed=s, seconds_per_vowel=0.25)) for s in range(3)])
    threshold, leak = WakeTemplates.fit_threshold([1.0, 1.2, 1.1], [3.0, 2.5, 4.0])
    assert threshold == pytest.approx(1.2 * 1.15) and leak == 0.0
    templates.threshold = threshold
    clone = WakeTemplates.from_bytes(templates.to_bytes())
    assert clone.threshold == pytest.approx(threshold) and len(clone.templates) == 3


def test_dtw_that_cannot_separate_is_disabled():
    threshold, leak = WakeTemplates.fit_threshold([3.0, 3.1], [1.0, 1.5, 2.0])
    assert math.isinf(threshold) and leak == 1.0
```

`tests/test_voice_fusion.py`:

```python
"""Scores -> one calibrated confidence; the operating point from impostors."""

import numpy as np
import pytest

from jarvis.voice.fusion import FAST_FEATURES, FULL_FEATURES, FusionModel, rate, threshold_at_far, upper95


def data():
    rng = np.random.default_rng(0)
    pos = rng.normal([0.7, 0.7, 2.0, 0.0], 0.05, (60, 4))
    neg = rng.normal([0.2, 0.2, -1.0, -3.0], 0.1, (300, 4))
    return pos, neg


def test_threshold_at_far_lets_through_at_most_far():
    neg = np.linspace(0.0, 0.99, 1000)
    t = threshold_at_far(neg, far=0.002)
    assert rate(neg, t) <= 0.002
    assert t >= 0.5


def test_threshold_is_never_below_half_and_strict_without_data():
    assert threshold_at_far([0.01, 0.02]) == 0.5
    assert threshold_at_far([]) == 1.0


def test_full_model_learns_and_round_trips():
    pos, neg = data()
    model = FusionModel(FULL_FEATURES).fit(pos, neg)
    assert model.probability([0.7, 0.7, 2.0, 0.0]) > 0.95
    assert model.probability([0.2, 0.2, -1.0, -3.0]) < 0.05
    clone = FusionModel.from_bytes(model.to_bytes())
    assert clone.probability([0.7, 0.7, 2.0, 0.0]) == pytest.approx(model.probability([0.7, 0.7, 2.0, 0.0]))


def test_fast_model_takes_two_scores_and_checks_width():
    pos, neg = data()
    fast = FusionModel(FAST_FEATURES).fit(pos[:, :2], neg[:, :2])
    assert fast.probability([0.7, 0.7]) > 0.9
    with pytest.raises(ValueError):
        fast.probability([0.7, 0.7, 2.0])


def test_upper_bound_rule_of_three():
    assert upper95(0, 1000) == pytest.approx(0.003, abs=0.0005)
    assert upper95(0, 0) == 1.0
```

- [ ] **Step 2: Run the tests and verify they fail.** Run `PYTHONPATH=src python -m pytest tests/test_voice_embedders.py tests/test_voice_vault.py tests/test_voice_structural.py tests/test_voice_cadence.py tests/test_voice_fusion.py -q`. Expected: import errors (modules missing).

- [ ] **Step 3: Implement** `src/jarvis/voice/embedders.py`

```python
"""Two speaker-embedding networks, so one model's blind spot is not the lock's.

* ECAPA-TDNN (SpeechBrain, VoxCeleb): 192-d - the v1 lock's model, same
  files in `data/models/spkrec-ecapa`.
* ResNet34-LM (WeSpeaker, VoxCeleb, CC-BY-4.0): 256-d. WeSpeaker is not on
  PyPI; its official ONNX export runs on the onnxruntime JARVIS already
  has. The front-end copies WeSpeaker's own CLI: 80-bin Kaldi fbank,
  25/10 ms, int16 scale, no dither, mean-normalised per utterance.

Two networks trained differently make different mistakes; a stranger has to
fool both. Each loads lazily, once, behind a lock.
"""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SAMPLE_RATE = 16000
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"


def _mono(audio: Any) -> np.ndarray:
    return np.asarray(audio, dtype=np.float32).reshape(-1)


class EcapaEmbedder:
    name = "ecapa"
    dim = 192

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self._model: Any = None
        self._lock = threading.Lock()

    @staticmethod
    def available() -> bool:
        return importlib.util.find_spec("speechbrain") is not None

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    from speechbrain.inference.speaker import EncoderClassifier
                    from speechbrain.utils.fetching import LocalStrategy

                    # COPY, not SYMLINK: symlinks need Developer Mode on Windows.
                    self._model = EncoderClassifier.from_hparams(
                        source=ECAPA_SOURCE,
                        savedir=str(self.model_dir),
                        run_opts={"device": "cpu"},
                        local_strategy=LocalStrategy.COPY,
                    )
        return self._model

    def warm(self) -> None:
        self._load()

    def embed(self, audio: Any) -> np.ndarray:
        return self.embed_batch([audio])[0]

    def embed_batch(self, clips: Sequence[Any]) -> np.ndarray:
        """One forward pass for many clips: padded, with relative lengths."""
        import torch

        arrays = [_mono(c) for c in clips]
        if not arrays:
            return np.zeros((0, self.dim), np.float32)
        longest = max(len(a) for a in arrays)
        batch = np.zeros((len(arrays), longest), np.float32)
        for i, a in enumerate(arrays):
            batch[i, : len(a)] = a
        lengths = torch.tensor([len(a) / longest for a in arrays], dtype=torch.float32)
        model = self._load()
        with torch.no_grad():
            out = model.encode_batch(torch.from_numpy(batch), wav_lens=lengths)
        return out.reshape(len(arrays), -1).cpu().numpy().astype(np.float32)


class WeSpeakerEmbedder:
    name = "wespeaker"
    dim = 256

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._session: Any = None
        self._input = ""
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.model_path.is_file() and importlib.util.find_spec("onnxruntime") is not None

    def _load(self) -> Any:
        with self._lock:
            if self._session is None:
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.intra_op_num_threads = 2  # ECAPA runs beside it
                self._session = ort.InferenceSession(
                    str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
                )
                self._input = self._session.get_inputs()[0].name
        return self._session

    def warm(self) -> None:
        self._load()

    @staticmethod
    def features(audio: Any) -> np.ndarray:
        import torch
        import torchaudio.compliance.kaldi as kaldi

        wave = torch.from_numpy(_mono(audio) * 32768.0).unsqueeze(0)
        feats = kaldi.fbank(
            wave, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
            sample_frequency=SAMPLE_RATE, window_type="hamming", use_energy=False,
        )
        return (feats - feats.mean(dim=0, keepdim=True)).numpy().astype(np.float32)

    def embed(self, audio: Any) -> np.ndarray:
        session = self._load()
        feats = self.features(audio)[None, :, :]
        return np.asarray(session.run(None, {self._input: feats})[0], np.float32).reshape(-1)

    def embed_batch(self, clips: Sequence[Any]) -> np.ndarray:
        if not clips:
            return np.zeros((0, self.dim), np.float32)
        return np.stack([self.embed(c) for c in clips])
```

- [ ] **Step 4: Implement** `src/jarvis/voice/vault.py`

```python
"""Keeping his voiceprint his: encrypted at rest, and tamper-evident.

From Gautam's brief: "cryptography: encrypt the biometric vectors (AES-256)"
and "hashlib: ensure nobody alters the calibration profiles or thresholds".
Implemented as:

* one random 32-byte key, generated once, stored only as a Windows DPAPI
  blob (`CryptProtectData`, current user). Copy the folder to another PC,
  or log in as someone else, and the blob will not open;
* AES-256-GCM for the model file and enrollment recordings - authenticated,
  so a flipped bit fails to decrypt instead of loading garbage. The file
  name is bound in as associated data, so one file cannot be swapped for
  another;
* HMAC-SHA256 over the JSON the lock trusts (its thresholds). A file that
  fails the check keeps the lock *closed*.

Not done, on purpose: deriving the key from the voice itself. Embeddings
differ on every utterance and more when he is ill; a voice-derived key would
lock him out of his own profile.

Honest limit: DPAPI stops other accounts and other machines. Malware already
running as Gautam can ask DPAPI exactly as JARVIS does.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

MAGIC = b"JVLT1"
NONCE = 12
KEY_BYTES = 32


class VaultError(Exception):
    """Could not open something: wrong key, tampered or truncated data."""


def dpapi_protect(data: bytes) -> bytes:
    import win32crypt

    return win32crypt.CryptProtectData(data, "JARVIS voice vault", None, None, None, 0)


def dpapi_unprotect(blob: bytes) -> bytes:
    import win32crypt

    return win32crypt.CryptUnprotectData(blob, None, None, None, 0)[1]


def canonical(payload: Dict[str, Any]) -> bytes:
    body = {k: v for k, v in payload.items() if k != "hmac"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


class Vault:
    def __init__(
        self,
        key_file: Path,
        *,
        protect: Callable[[bytes], bytes] = dpapi_protect,
        unprotect: Callable[[bytes], bytes] = dpapi_unprotect,
        create: bool = True,
    ) -> None:
        self.key_file = Path(key_file)
        self.protect = protect
        self.unprotect = unprotect
        self.create = create
        self._key: Optional[bytes] = None

    def _master(self) -> bytes:
        if self._key is not None:
            return self._key
        if self.key_file.is_file():
            try:
                key = self.unprotect(self.key_file.read_bytes())
            except Exception as e:
                raise VaultError(f"vault key unreadable: {e}") from e
        elif self.create:
            key = os.urandom(KEY_BYTES)
            self.key_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.key_file.with_suffix(".tmp")
            tmp.write_bytes(self.protect(key))
            os.replace(tmp, self.key_file)
        else:
            raise VaultError(f"no vault key at {self.key_file}")
        if len(key) != KEY_BYTES:
            raise VaultError("vault key has the wrong length")
        self._key = key
        return key

    def _subkey(self, label: bytes) -> bytes:
        # Separate keys for encryption and signing, both from the one master.
        return hmac.new(self._master(), label, hashlib.sha256).digest()

    def encrypt(self, data: bytes, *, aad: bytes = b"") -> bytes:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        nonce = os.urandom(NONCE)
        return MAGIC + nonce + AESGCM(self._subkey(b"jarvis-voice-enc")).encrypt(nonce, data, aad)

    def decrypt(self, blob: bytes, *, aad: bytes = b"") -> bytes:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if not blob.startswith(MAGIC) or len(blob) < len(MAGIC) + NONCE + 16:
            raise VaultError("not a vault file")
        nonce = blob[len(MAGIC): len(MAGIC) + NONCE]
        try:
            return AESGCM(self._subkey(b"jarvis-voice-enc")).decrypt(nonce, blob[len(MAGIC) + NONCE:], aad)
        except InvalidTag as e:
            raise VaultError("vault file failed authentication (tampered, or another key)") from e

    def write(self, path: Path, data: bytes) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(self.encrypt(data, aad=path.name.encode("utf-8")))
        os.replace(tmp, path)

    def read(self, path: Path) -> bytes:
        path = Path(path)
        return self.decrypt(path.read_bytes(), aad=path.name.encode("utf-8"))

    def sign(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        digest = hmac.new(self._subkey(b"jarvis-voice-mac"), canonical(payload), hashlib.sha256).hexdigest()
        return {**{k: v for k, v in payload.items() if k != "hmac"}, "hmac": digest}

    def verify(self, payload: Dict[str, Any]) -> bool:
        claimed = payload.get("hmac")
        if not isinstance(claimed, str):
            return False
        expected = hmac.new(self._subkey(b"jarvis-voice-mac"), canonical(payload), hashlib.sha256).hexdigest()
        return hmac.compare_digest(claimed, expected)
```

- [ ] **Step 5: Implement** `src/jarvis/voice/structural.py`

```python
"""Layer 2 of the voice lock: the structural resonance check (GMM-UBM).

Gautam's brief: "if the acoustic match drops due to a suspected voice shift,
calculate the structural resonance vector to confirm identity." This is that
vector and that check.

Per voiced 25 ms frame (10 ms hop), 44 numbers:
    20 LPC-cepstral coefficients, mean-normalised per utterance (vocal-tract
       filter shape; removing the mean cancels the microphone's colouring)
    their 20 deltas (how the shape moves)
    log F1..F4 from Praat (the resonances themselves)
F0, jitter and shimmer are deliberately absent - a fever moves those.

The model is the textbook speaker-verification GMM-UBM (Reynolds, Quatieri
and Dunn, 2000): a diagonal GMM of many speakers (the UBM, from LibriSpeech),
and Gautam's GMM = the UBM with its means MAP-adapted to his frames. Score =
mean per-frame log-likelihood ratio, his model against the UBM: above zero
means "more like him than like people in general".
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

SAMPLE_RATE = 16000
FRAME = 400
HOP = 160
ORDER = 20
PRE_EMPHASIS = 0.97
FEATURE_DIM = ORDER * 2 + 4


def lpc_frames(frames: np.ndarray, order: int = ORDER) -> np.ndarray:
    """Levinson-Durbin over every frame at once. (n, order+1), a[:, 0] == 1."""
    n, length = frames.shape
    spectrum = np.fft.rfft(frames, n=2 * length, axis=1)
    r = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, : order + 1]
    r[:, 0] = r[:, 0] * (1.0 + 1e-9) + 1e-12  # white-noise correction: never singular
    a = np.zeros((n, order + 1))
    a[:, 0] = 1.0
    error = r[:, 0].copy()
    for i in range(1, order + 1):
        acc = r[:, i] + np.sum(a[:, 1:i] * r[:, i - 1:0:-1], axis=1)
        k = -acc / error
        previous = a[:, 1:i].copy()
        a[:, 1:i] = previous + k[:, None] * previous[:, ::-1]
        a[:, i] = k
        error = error * (1.0 - k ** 2)
    return a


def lpc_to_cepstrum(a: np.ndarray, count: int = ORDER) -> np.ndarray:
    """Cepstrum of the all-pole model 1/A(z): c_m = -a_m - sum (k/m) c_k a_(m-k)."""
    n, width = a.shape
    p = width - 1
    c = np.zeros((n, count + 1))
    for m in range(1, count + 1):
        acc = -a[:, m] if m <= p else np.zeros(n)
        for k in range(max(1, m - p), m):
            acc = acc - (k / m) * c[:, k] * a[:, m - k]
        c[:, m] = acc
    return c[:, 1:]


def _frames(x: np.ndarray) -> np.ndarray:
    if len(x) < FRAME:
        return np.zeros((0, FRAME))
    count = 1 + (len(x) - FRAME) // HOP
    index = np.arange(FRAME)[None, :] + HOP * np.arange(count)[:, None]
    return x[index] * np.hamming(FRAME)[None, :]


def frame_features(audio: Any, sr: int = SAMPLE_RATE) -> np.ndarray:
    """(voiced frames, FEATURE_DIM); empty when there is too little voice."""
    from .stack import ensure_pylib

    ensure_pylib()
    import parselmouth

    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if len(x) < FRAME:
        return np.zeros((0, FEATURE_DIM), np.float32)
    emphasised = np.append(x[0], x[1:] - PRE_EMPHASIS * x[:-1])
    frames = _frames(emphasised)
    cep = lpc_to_cepstrum(lpc_frames(frames))
    delta = np.gradient(cep, axis=0) if len(cep) > 1 else np.zeros_like(cep)

    snd = parselmouth.Sound(x, sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=600.0)
    formant = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5000.0)
    centres = (np.arange(len(frames)) * HOP + FRAME / 2) / sr
    keep, logs = [], []
    for i, t in enumerate(centres):
        f0 = pitch.get_value_at_time(t)
        if not (f0 == f0 and f0 > 0):
            continue
        values = [formant.get_value_at_time(j, t) for j in range(1, 5)]
        if any(not (v == v) or v <= 0 for v in values):
            continue
        keep.append(i)
        logs.append(np.log(values))
    if len(keep) < 3:
        return np.zeros((0, FEATURE_DIM), np.float32)
    rows = np.asarray(keep)
    shape = cep[rows] - cep[rows].mean(axis=0)
    return np.hstack([shape, delta[rows], np.asarray(logs)]).astype(np.float32)


def _log_components(X: np.ndarray, weights: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    precision = 1.0 / variances
    quad = (X ** 2) @ precision.T - 2.0 * X @ (means * precision).T + np.sum(means ** 2 * precision, axis=1)
    log_det = np.sum(np.log(variances), axis=1)
    return -0.5 * (d * np.log(2 * np.pi) + log_det[None, :] + quad) + np.log(weights)[None, :]


def _logsumexp(m: np.ndarray) -> np.ndarray:
    top = m.max(axis=1, keepdims=True)
    return (top + np.log(np.exp(m - top).sum(axis=1, keepdims=True))).reshape(-1)


@dataclass
class StructuralModel:
    weights: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    speaker_means: Optional[np.ndarray] = None

    @classmethod
    def train_ubm(cls, feature_sets: Sequence[np.ndarray], components: int = 64,
                  max_frames: int = 120_000, seed: int = 0) -> "StructuralModel":
        from sklearn.mixture import GaussianMixture

        X = np.vstack([f for f in feature_sets if len(f)]).astype(np.float64)
        rng = np.random.default_rng(seed)
        if len(X) > max_frames:
            X = X[rng.choice(len(X), max_frames, replace=False)]
        components = max(1, min(components, len(X) // 20))
        gmm = GaussianMixture(components, covariance_type="diag", max_iter=200,
                              reg_covar=1e-3, random_state=seed).fit(X)
        return cls(gmm.weights_.astype(np.float64), gmm.means_.astype(np.float64),
                   gmm.covariances_.astype(np.float64))

    @property
    def adapted(self) -> bool:
        return self.speaker_means is not None

    def adapt(self, feature_sets: Sequence[np.ndarray], relevance: float = 16.0) -> "StructuralModel":
        """MAP-adapt the means to one speaker (Reynolds 2000, means only)."""
        X = np.vstack([f for f in feature_sets if len(f)]).astype(np.float64)
        log_comp = _log_components(X, self.weights, self.means, self.variances)
        posterior = np.exp(log_comp - _logsumexp(log_comp)[:, None])
        counts = posterior.sum(axis=0)
        expected = (posterior.T @ X) / np.maximum(counts, 1e-10)[:, None]
        alpha = (counts / (counts + relevance))[:, None]
        return StructuralModel(self.weights, self.means, self.variances,
                               alpha * expected + (1.0 - alpha) * self.means)

    def llr(self, feats: np.ndarray) -> float:
        if not self.adapted:
            raise ValueError("no speaker model: adapt() first")
        if len(feats) == 0:
            return float("nan")
        X = np.asarray(feats, np.float64)
        ubm = _logsumexp(_log_components(X, self.weights, self.means, self.variances))
        spk = _logsumexp(_log_components(X, self.weights, self.speaker_means, self.variances))
        return float(np.mean(spk - ubm))

    def to_bytes(self) -> bytes:
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer, weights=self.weights, means=self.means, variances=self.variances,
            speaker_means=self.speaker_means if self.adapted else np.zeros(0),
        )
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "StructuralModel":
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            speaker = z["speaker_means"]
            return cls(z["weights"], z["means"], z["variances"], speaker if speaker.size else None)
```

- [ ] **Step 6: Implement** `src/jarvis/voice/cadence.py`

```python
"""The behavioural layer: how he says "Jarvis".

Gautam's MATLAB brief compared "how you stretch vowels and accent words" by
DTW - but on free-form commands that compares different words. Every voice
command starts with the same word, though, so here DTW compares like with
like: his MFCC trajectory for "Jarvis" against his enrolled ones.

The word is found with Whisper's word timestamps. Features are 13 MFCCs +
deltas + delta-deltas (librosa), mean-normalised. Alignment is exact DTW
(librosa's numba implementation - fast enough for a 0.5 s word against a few
dozen templates); FastDTW takes over for long sequences, where exact DTW's
quadratic cost would show.
"""

from __future__ import annotations

import difflib
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 16000
WAKE_SPELLINGS = ("jarvis", "jervis", "javis", "jarvys")
#: Past this many frames per side, exact DTW is quadratic; FastDTW is linear.
FASTDTW_FRAMES = 400

Word = Tuple[str, float, float]


def locate_wake_word(words: Sequence[Word], pad_s: float = 0.05) -> Optional[Tuple[float, float]]:
    for text, start, end in words:
        token = re.sub(r"[^a-z]", "", str(text).lower())
        if not token:
            continue
        if max(difflib.SequenceMatcher(None, token, s).ratio() for s in WAKE_SPELLINGS) >= 0.75:
            return max(0.0, float(start) - pad_s), float(end) + pad_s
    return None


def cut(audio: Any, span: Tuple[float, float], sr: int = SAMPLE_RATE) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    start = max(0, int(span[0] * sr))
    end = min(len(x), int(span[1] * sr))
    return x[start:end]


def trim_silence(audio: Any, sr: int = SAMPLE_RATE, ratio: float = 0.1) -> np.ndarray:
    """Drop leading/trailing frames quieter than `ratio` of the loudest."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    hop = int(0.01 * sr)
    count = len(x) // hop
    if count == 0:
        return x
    energy = np.sqrt((x[: count * hop].reshape(count, hop) ** 2).mean(axis=1))
    loud = np.nonzero(energy >= energy.max() * ratio)[0]
    if loud.size == 0:
        return x
    return x[loud[0] * hop: (loud[-1] + 1) * hop]


def mfcc_frames(audio: Any, sr: int = SAMPLE_RATE) -> np.ndarray:
    from .stack import ensure_pylib

    ensure_pylib()
    import librosa

    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=400, hop_length=160, n_mels=40)
    m = m - m.mean(axis=1, keepdims=True)
    frames = m.shape[1]
    width = min(9, frames if frames % 2 else frames - 1)
    if width < 3:
        zeros = np.zeros_like(m)
        return np.vstack([m, zeros, zeros]).T.astype(np.float32)
    d1 = librosa.feature.delta(m, width=width)
    d2 = librosa.feature.delta(m, order=2, width=width)
    return np.vstack([m, d1, d2]).T.astype(np.float32)


def dtw_cost(a: np.ndarray, b: np.ndarray) -> float:
    """Path distance per aligned step; lower is more alike."""
    from .stack import ensure_pylib

    ensure_pylib()
    if max(len(a), len(b)) > FASTDTW_FRAMES:
        from fastdtw import fastdtw

        distance, path = fastdtw(a, b, dist=2)
        return float(distance) / max(1, len(path))
    import librosa

    D, path = librosa.sequence.dtw(X=np.asarray(a).T, Y=np.asarray(b).T, metric="euclidean")
    return float(D[-1, -1]) / max(1, len(path))


@dataclass
class WakeTemplates:
    templates: List[np.ndarray] = field(default_factory=list)
    threshold: float = math.inf

    def best_cost(self, feats: np.ndarray) -> float:
        if not self.templates or len(feats) == 0:
            return math.inf
        return min(dtw_cost(feats, t) for t in self.templates)

    def accepts(self, feats: np.ndarray) -> bool:
        return self.best_cost(feats) <= self.threshold

    @staticmethod
    def fit_threshold(owner_costs: Sequence[float], impostor_costs: Sequence[float],
                      margin: float = 1.15) -> Tuple[float, float]:
        """(threshold, share of impostors under it). A DTW that would let more
        than half the impostors through tells nothing - disabled (inf)."""
        if not owner_costs:
            return math.inf, 1.0
        threshold = max(owner_costs) * margin
        leak = (sum(1 for c in impostor_costs if c <= threshold) / len(impostor_costs)) if impostor_costs else 0.0
        if leak > 0.5:
            return math.inf, leak
        return threshold, leak

    def to_bytes(self) -> bytes:
        buffer = io.BytesIO()
        arrays = {f"t{i}": t for i, t in enumerate(self.templates)}
        np.savez_compressed(buffer, threshold=np.array([self.threshold]), **arrays)
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "WakeTemplates":
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            count = len([k for k in z.files if k.startswith("t")])
            return cls([z[f"t{i}"] for i in range(count)], float(z["threshold"][0]))
```

- [ ] **Step 7: Implement** `src/jarvis/voice/fusion.py`

```python
"""Turning the lock's scores into one calibrated confidence.

The MATLAB brief weighted "structure" 70% and "cadence" 30% by hand and put a
sigmoid on a raw likelihood. Here the weights are *learned*: the model sees
Gautam's clips (and their simulated-cold variants) against real other
people (LibriSpeech) and synthetic ones (Kokoro), and Platt scaling turns
its margin into a probability. That probability is the confidence the
island shows.

* `fast` - logistic regression on the two embedding scores, so even the
  instant path reports a calibrated confidence for free;
* `full` - an RBF SVM on [ecapa, wespeaker, gmm_llr, vtl_z], for the grey zone.

`threshold_at_far` picks the operating point from held-out impostors: the
smallest probability that lets at most `far` of them through.
"""

from __future__ import annotations

import pickle
from typing import Any, Optional, Sequence, Tuple

import numpy as np

FAST_FEATURES: Tuple[str, ...] = ("ecapa", "wespeaker")
FULL_FEATURES: Tuple[str, ...] = ("ecapa", "wespeaker", "gmm_llr", "vtl_z")


class FusionModel:
    def __init__(self, features: Sequence[str], model: Any = None) -> None:
        self.features = tuple(features)
        self.model = model

    def fit(self, positives: Any, negatives: Any, seed: int = 0) -> "FusionModel":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        pos = np.asarray(positives, float).reshape(-1, len(self.features))
        neg = np.asarray(negatives, float).reshape(-1, len(self.features))
        X = np.vstack([pos, neg])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        if len(self.features) <= 2:
            classifier = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000)
        else:
            classifier = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                             class_weight="balanced", random_state=seed)
        self.model = make_pipeline(StandardScaler(), classifier).fit(X, y)
        return self

    def probabilities(self, rows: Any) -> np.ndarray:
        X = np.asarray(rows, float)
        if X.ndim != 2 or X.shape[1] != len(self.features):
            raise ValueError(f"expected rows of {len(self.features)} scores {self.features}")
        if len(X) == 0:
            return np.zeros(0)
        return self.model.predict_proba(X)[:, 1]

    def probability(self, row: Sequence[float]) -> float:
        return float(self.probabilities(np.asarray(row, float).reshape(1, -1))[0])

    def to_bytes(self) -> bytes:
        return pickle.dumps({"features": self.features, "model": self.model})

    @classmethod
    def from_bytes(cls, data: bytes) -> "FusionModel":
        # Only ever called on bytes the vault authenticated (AES-GCM).
        raw = pickle.loads(data)
        return cls(raw["features"], raw["model"])


def threshold_at_far(impostor_probs: Sequence[float], far: float = 0.002) -> float:
    """Smallest probability letting at most `far` of the impostors through.

    Never below 0.5 (that would accept what the model thinks is more likely
    someone else), and 1.0 - nothing passes - when there is no impostor data
    to set it from: without evidence, the grey zone stays shut.
    """
    p = np.sort(np.asarray(impostor_probs, float))
    if p.size == 0:
        return 1.0
    allowed = int(np.floor(far * p.size))
    threshold = float(p[p.size - allowed - 1]) + 1e-6
    return float(min(max(threshold, 0.5), 1.0))


def rate(probs: Sequence[float], threshold: float) -> float:
    p = np.asarray(probs, float)
    return float(np.mean(p >= threshold)) if p.size else 0.0


def upper95(k: int, n: int) -> float:
    """One-sided 95% upper bound on a rate from k events in n trials (Clopper-Pearson)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(0.95, k + 1, n - k))
```

- [ ] **Step 8: Run the tests and verify they pass.** Run `PYTHONPATH=src python -m pytest tests/test_voice_embedders.py tests/test_voice_vault.py tests/test_voice_structural.py tests/test_voice_cadence.py tests/test_voice_fusion.py -q`. Expected: all pass (37 tests).
  - The `ecapa` and `wespeaker` tests run, because both models are on disk.
  - If `torchaudio.compliance.kaldi` warns about deprecation, ignore the warning. Do not suppress it globally.

- [ ] **Step 9: Measure the WeSpeaker and ECAPA latency.** Record both in the commit message, since the spec asks for measured numbers. Run:
  ```
  PYTHONPATH=src python -c "import time,numpy as np; from jarvis.voice import stack; from jarvis.voice.embedders import *; x=(np.random.default_rng(0).standard_normal(32000)*0.05).astype('float32'); w=WeSpeakerEmbedder(stack.wespeaker_model()); w.embed(x); t=time.perf_counter(); w.embed(x); print('wespeaker 2s', round((time.perf_counter()-t)*1000), 'ms'); e=EcapaEmbedder('data/models/spkrec-ecapa'); e.embed(x); t=time.perf_counter(); e.embed(x); print('ecapa 2s', round((time.perf_counter()-t)*1000), 'ms')"
  ```

- [ ] **Step 10: Commit.**
  ```
  git add src/jarvis/voice/embedders.py src/jarvis/voice/vault.py src/jarvis/voice/structural.py src/jarvis/voice/cadence.py src/jarvis/voice/fusion.py tests/test_voice_embedders.py tests/test_voice_vault.py tests/test_voice_structural.py tests/test_voice_cadence.py tests/test_voice_fusion.py
  git commit -m "Voice lock layers: WeSpeaker + ECAPA, DPAPI vault, GMM-UBM, wake-word DTW, calibrated fusion"
  ```

---

### Task 4: `VoiceLockV2`, the cascade

**Files:**
- Create: `src/jarvis/voice/lock.py`
- Test: `tests/test_voice_lock_v2.py`

**Interfaces:**
- Consumes everything Task 1 and Task 3 produce.
- Produces:
  - `PROFILE_VERSION = 2`; `read_version(store) -> int` (0 for missing or garbage, 1 for v1).
  - `Thresholds`, a dataclass of `ecapa_fast`, `wespeaker_fast`, `ecapa_floor`, `wespeaker_floor`, `p_accept`, `singing` and `dtw=inf`, with `to_dict()` and `from_dict()`.
  - `LockModels`, a dataclass of `centroids: Dict[model, Dict[label, vec]]`, `structural`, `fast`, `full`, `templates`, `vtl_mean` and `vtl_sd`, with `to_bytes()` and `from_bytes()`.
  - `LockVerdict(accepted, score, threshold, reason, confidence, condition, layer, scores)`.
  - `VoiceLockV2(store, *, vault, models_path, ecapa, wespeaker, frontend=None, word_aligner=None, clock=time.monotonic)`, with:
    - `.enrolled`, `.threshold` and `.problem`;
    - `.load()`, `.warm()`, `.verify(audio) -> LockVerdict` and `.verify_singing(audio) -> bool`;
    - `.make_focus() -> Optional[OwnerFocus]`, `.save(thresholds, models, report)`, `.forget()` and `.stats()`.
  - `ClosedLock(reason)`: the same surface, and it always rejects.
  - `cosine(a, b) -> float`.
- `make_focus` imports `OwnerFocus` from Task 5 lazily. Until Task 5 lands, its test is skipped by `pytest.importorskip("jarvis.voice.focus")`.

- [ ] **Step 1: Write the failing test** (`tests/test_voice_lock_v2.py`)

```python
"""Voice lock v2: the cascade, its fail-closed rules, and the recent voiceprint.

The embedders, front-end and structural features are faked so each layer's
decision can be driven exactly; the vault, thresholds, fusion objects and
profile files are real.
"""

import json
import math

import numpy as np
import pytest

from jarvis.voice import lock as lock_module
from jarvis.voice.fusion import FAST_FEATURES, FULL_FEATURES, FusionModel
from jarvis.voice.lock import ClosedLock, LockModels, Thresholds, VoiceLockV2, read_version
from jarvis.voice.structural import FEATURE_DIM, StructuralModel
from jarvis.voice.vault import Vault

SR = 16000
GAUTAM = [1.0, 0.0, 0.0]
GAUTAM_WITH_A_COLD = [0.6, 0.8, 0.0]   # matches the "cold" voiceprint, not "normal"
CHANGED = [0.6, 0.0, 0.8]              # grey zone: 0.6 against "normal"
STRANGER = [0.0, 0.0, 1.0]


class Tagged(np.ndarray):
    pass


def voice(vector, seconds=1.5):
    samples = np.zeros(int(seconds * SR), dtype=np.float32).view(Tagged)
    samples.who = vector
    return samples


class Embedder:
    def __init__(self):
        self.calls = 0

    def embed(self, audio):
        self.calls += 1
        return np.asarray(getattr(audio, "who", STRANGER), np.float32)

    def embed_batch(self, clips):
        return np.stack([self.embed(c) for c in clips])


class Passthrough:
    def clean(self, audio):
        return audio


class FakeFusion:
    def __init__(self, p):
        self.p = p

    def probability(self, row):
        return self.p


def thresholds(**over):
    values = dict(ecapa_fast=0.8, wespeaker_fast=0.8, ecapa_floor=0.3, wespeaker_floor=0.3,
                  p_accept=0.9, singing=0.7, dtw=math.inf)
    values.update(over)
    return Thresholds(**values)


def models(full_p=0.99):
    centroids = {m: {"normal": np.array(GAUTAM, np.float32),
                     "cold": np.array([0.6, 0.8, 0.0], np.float32),
                     "singing": np.array([0.0, 1.0, 0.0], np.float32)}
                 for m in ("ecapa", "wespeaker")}
    structural = StructuralModel(np.ones(1), np.zeros((1, FEATURE_DIM)), np.ones((1, FEATURE_DIM)),
                                 np.zeros((1, FEATURE_DIM)))
    m = LockModels(centroids, structural, vtl_mean=17.5, vtl_sd=0.5)
    m.fast = FakeFusion(0.97)
    m.full = FakeFusion(full_p)
    return m


def fake_protect(data):
    return b"P" + data


def fake_unprotect(blob):
    return blob[1:]


@pytest.fixture
def lock(tmp_path, monkeypatch):
    # Structural features: 30 voiced frames at F1-F4 = 500/1500/2500/3500 (VTL 17.5 cm).
    feats = np.zeros((30, FEATURE_DIM), np.float32)
    feats[:, -4:] = np.log([500.0, 1500.0, 2500.0, 3500.0])
    monkeypatch.setattr(lock_module, "frame_features", lambda audio: feats)
    vault = Vault(tmp_path / "vault.key", protect=fake_protect, unprotect=fake_unprotect)
    v = VoiceLockV2(tmp_path / "voiceprint.json", vault=vault, models_path=tmp_path / "lock_v2.bin",
                    ecapa=Embedder(), wespeaker=Embedder(), frontend=Passthrough())
    m = models()
    fakes = (m.fast, m.full)
    m.fast = m.full = None  # fakes have no to_bytes; save without them, attach after load
    v.save(thresholds(), m, {"note": "test"})
    v.models.fast, v.models.full = fakes
    return v


def test_his_normal_voice_takes_the_fast_path(lock):
    verdict = lock.verify(voice(GAUTAM))
    assert verdict.accepted and verdict.layer == "fast"
    assert verdict.confidence == pytest.approx(0.97)
    assert verdict.condition == "normal"


def test_a_cold_matches_the_cold_voiceprint(lock):
    verdict = lock.verify(voice(GAUTAM_WITH_A_COLD))
    assert verdict.accepted and verdict.layer == "fast" and verdict.condition == "cold"


def test_a_stranger_is_rejected_at_the_floor(lock):
    verdict = lock.verify(voice(STRANGER))
    assert not verdict.accepted and verdict.layer == "floor"
    assert verdict.reason == "voice not recognised"


def test_grey_zone_is_decided_by_structure_and_fusion(lock):
    verdict = lock.verify(voice(CHANGED))
    assert verdict.accepted and verdict.layer == "structural"
    assert {"gmm_llr", "vtl_z", "p"} <= set(verdict.scores)
    lock.models.full = FakeFusion(0.5)
    refused = lock.verify(voice(CHANGED))
    assert not refused.accepted and refused.reason == "voice structure did not match"


def test_grey_zone_dtw_veto(lock, monkeypatch):
    lock.thresholds.dtw = 1.0

    class Templates:
        def best_cost(self, feats):
            return 5.0

    lock.models.templates = Templates()
    lock.word_aligner = lambda audio: [("Jarvis", 0.0, 0.5)]
    monkeypatch.setattr(lock_module, "mfcc_frames", lambda audio: np.zeros((10, 39)))
    verdict = lock.verify(voice(CHANGED))
    assert not verdict.accepted and "Jarvis" in verdict.reason


def test_grey_zone_without_jarvis_located_is_not_vetoed(lock):
    lock.thresholds.dtw = 1.0
    lock.word_aligner = lambda audio: [("open", 0.0, 0.5)]
    lock.models.templates = object()  # never consulted when no "Jarvis" is found
    assert lock.verify(voice(CHANGED)).accepted


def test_too_short_is_rejected(lock):
    verdict = lock.verify(voice(GAUTAM, seconds=0.5))
    assert not verdict.accepted and verdict.reason == "too short to recognise"


def test_tampered_profile_keeps_lock_closed(lock):
    data = json.loads(lock.store.read_text("utf-8"))
    data["thresholds"]["ecapa_fast"] = 0.0
    lock.store.write_text(json.dumps(data), "utf-8")
    assert lock.load() is False
    verdict = lock.verify(voice(GAUTAM))
    assert lock.enrolled and not verdict.accepted and verdict.layer == "closed"
    assert "integrity" in verdict.reason


def test_missing_models_keeps_lock_closed(lock):
    lock.models_path.unlink()
    assert lock.load() is False
    verdict = lock.verify(voice(GAUTAM))
    assert lock.enrolled and not verdict.accepted and "D:" in verdict.reason


def test_an_embedder_exception_rejects(lock):
    def boom(audio):
        raise RuntimeError("model fell over")

    lock.ecapa.embed = boom
    verdict = lock.verify(voice(GAUTAM))
    assert not verdict.accepted and "model fell over" in verdict.reason


def test_recent_voiceprint_learns_only_from_wide_margin_accepts(lock):
    # GAUTAM_WITH_A_COLD scores exactly 1.0 against the "cold" voiceprint.
    lock.thresholds.ecapa_fast = lock.thresholds.wespeaker_fast = 0.85
    for _ in range(3):
        lock.verify(voice(GAUTAM_WITH_A_COLD))  # clears 0.85 by 0.15 >= 0.10: learned
    assert "recent" in lock.models.centroids["ecapa"]
    lock.models.centroids["ecapa"].pop("recent")
    lock.models.centroids["wespeaker"].pop("recent")
    lock._recent["ecapa"].clear()
    lock._recent["wespeaker"].clear()
    lock.thresholds.ecapa_fast = lock.thresholds.wespeaker_fast = 0.95
    for _ in range(3):
        assert lock.verify(voice(GAUTAM_WITH_A_COLD)).accepted  # accepted, but by only 0.05
    assert "recent" not in lock.models.centroids["ecapa"]


def test_real_fusion_survives_save_and_reload(tmp_path):
    rng = np.random.default_rng(0)
    pos = rng.normal([0.9, 0.9, 2.0, 0.0], 0.03, (40, 4))
    neg = rng.normal([0.2, 0.2, -1.0, -3.0], 0.1, (200, 4))
    m = models()
    m.fast = FusionModel(FAST_FEATURES).fit(pos[:, :2], neg[:, :2])
    m.full = FusionModel(FULL_FEATURES).fit(pos, neg)
    vault = Vault(tmp_path / "k", protect=fake_protect, unprotect=fake_unprotect)
    first = VoiceLockV2(tmp_path / "vp.json", vault=vault, models_path=tmp_path / "m.bin",
                        ecapa=Embedder(), wespeaker=Embedder(), frontend=Passthrough())
    first.save(thresholds(), m, {})
    again = VoiceLockV2(tmp_path / "vp.json", vault=vault, models_path=tmp_path / "m.bin",
                        ecapa=Embedder(), wespeaker=Embedder(), frontend=Passthrough())
    assert again.problem == "" and again.verify(voice(GAUTAM)).accepted
    assert read_version(tmp_path / "vp.json") == 2


def test_v1_and_missing_profiles_are_not_v2(tmp_path):
    (tmp_path / "v1.json").write_text(json.dumps({"voiceprint": [0.1], "threshold": 0.7}), "utf-8")
    assert read_version(tmp_path / "v1.json") == 1
    assert read_version(tmp_path / "nothing.json") == 0


def test_singing_check_uses_its_own_threshold(lock):
    assert lock.verify_singing(voice([0.0, 1.0, 0.0])) is True   # his singing voiceprint
    assert lock.verify_singing(voice(STRANGER)) is False


def test_closed_lock_always_rejects():
    closed = ClosedLock("could not build the voice lock")
    verdict = closed.verify(voice(GAUTAM))
    assert closed.enrolled and not verdict.accepted and verdict.layer == "closed"
    assert closed.verify_singing(voice(GAUTAM)) is False


def test_make_focus_uses_his_spoken_voiceprints(lock):
    pytest.importorskip("jarvis.voice.focus")
    focus = lock.make_focus()
    assert focus is not None and len(focus.centroids) == 2  # normal + cold, not singing
    assert focus.threshold == pytest.approx(max(0.3, 0.8 - 0.15))
```

- [ ] **Step 2: Run the test and verify it fails.** Run `PYTHONPATH=src python -m pytest tests/test_voice_lock_v2.py -q`. Expected: FAIL with `ModuleNotFoundError: jarvis.voice.lock`.

- [ ] **Step 3: Implement** `src/jarvis/voice/lock.py`

```python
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
        return pickle.dumps({
            "centroids": {m: {k: np.asarray(v, np.float32) for k, v in c.items()}
                          for m, c in self.centroids.items()},
            "structural": self.structural.to_bytes() if self.structural else None,
            "fast": self.fast.to_bytes() if self.fast else None,
            "full": self.full.to_bytes() if self.full else None,
            "templates": self.templates.to_bytes() if self.templates else None,
            "vtl_mean": self.vtl_mean,
            "vtl_sd": self.vtl_sd,
        })

    @classmethod
    def from_bytes(cls, data: bytes) -> "LockModels":
        # Only ever called on bytes the vault authenticated (AES-GCM), so
        # this unpickles nothing an attacker wrote.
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
            return self._closed("not a v2 voice profile")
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
        if len(x) / SAMPLE_RATE < MIN_SECONDS:
            return self._reject(0.0, "too short to recognise", "floor", {})
        e, w = self._embed_pair(x)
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
        if p < th.p_accept:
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
        """Owner focus (voice/focus.py) over his *spoken* ECAPA voiceprints."""
        if self.problem or self.models is None or self.thresholds is None:
            return None
        from .focus import OwnerFocus

        centroids = [c for name, c in self.models.centroids["ecapa"].items() if name != "singing"]
        th = self.thresholds
        return OwnerFocus(self.ecapa.embed_batch, centroids, max(th.ecapa_floor, th.ecapa_fast - 0.15))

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
```

- [ ] **Step 4: Run the test and verify it passes.** Run `PYTHONPATH=src python -m pytest tests/test_voice_lock_v2.py -q`. Expected: 16 passed and 1 skipped (`test_make_focus...`, until Task 5).

- [ ] **Step 5: Run the v1 lock tests to prove they are untouched.** Run `PYTHONPATH=src python -m pytest tests/test_voice_lock.py tests/test_face_lock.py -q`. Expected: all pass.

- [ ] **Step 6: Commit.**
  ```
  git add src/jarvis/voice/lock.py tests/test_voice_lock_v2.py
  git commit -m "Voice lock v2: fast path, structural grey zone, DTW veto, recent voiceprint, fail closed"
  ```

---

---

## As built (2026-10-04, while Gautam was away)

Gautam said: "continue the work, I come back in 2 hours, do the work that does not require my involvement". So Tasks 5–8 below were implemented directly from the spec, not first written out here step by step. Nothing was committed, because he never asked for commits.

**Deviations from the code above, found by running it:**
- **Spurious formants.**
  - Problem: frames were rejected outright whenever B1 or B2 exceeded 400 Hz. Praat invents a broad formant to fill its quota of five (measured: a fake F1 at 631 Hz with a 1126 Hz bandwidth), so formant measurements failed on shorter vocal tracts and on hoarse variants.
  - Fix: a new `vocal_profile.formants_at()` skips formants broader than 1100 Hz and takes the first four real ones. `structural.frame_features` uses it too.
- **sklearn 1.9** deprecates `SVC(probability=True)`. The full fusion model now uses `CalibratedClassifierCV(SVC(...), method="sigmoid", cv=5, ensemble=False)`.
- **`WakeTemplates.from_bytes`** counted the `threshold` key as a template. It now matches only `t\d+`.
- **Owner focus.**
  - Measured on 6 s: ECAPA windows took **794 ms** (over the 400 ms budget); batched WeSpeaker windows took **313 ms**.
  - `make_focus()` therefore uses WeSpeaker. `WeSpeakerEmbedder.embed_batch` runs equal-length clips in one ONNX call (identical output, verified).
  - The fade mask is edge-padded so the clip's own start is not faded.
- **Singing score.** Melodic range barely separates song from speech (a spoken sentence spans 5–12 semitones), so it is now weighted down and held notes are weighted up.
- **Song audit.** Auto-plays are written to `logs/audit.log` in that file's existing `{ts, event, tool, detail}` shape.
- **Lyrics model.** `local_stt.transcribe(audio, language=None)` gained a per-call language override. The lyrics path reuses a loaded large command model with `language="auto"` instead of loading a second ~1 GB Whisper.
- **A pre-existing leak.**
  - Problem: `tests/test_audio_player.py::test_undecodable_audio_reports_reason` used `sys.modules.setdefault("soundfile", None)`, which leaked into every later test and broke librosa.
  - Fix: it now uses `monkeypatch`, like its neighbours.
- **Clap listener reconnects.** It now retries with backoff after a mic error (the known bug from 2026-10-04 01:29), with a test.
- **`trigger_mode` only controls the clap listener.** Turning the wake word off would make the always-on loop act on everything said.
- **New `calibrate --only prepare` step.** It needs no microphone and fills the D: impostor cache ahead of time.

**Task map, as built:**

| Task | What was built |
|---|---|
| 5 | `voice/focus.py`; `runtime.py` `focus=`, `on_ambient=` and `_verified_detail`; `local_stt.words_sync` (tests: `tests/test_voice_focus.py`) |
| 6 | `voice/wavio.py`, `corpus.py`, `profile_builder.py`, `calibration_file.py`, `calibrate.py`; `enroll.py` (wrapper, `--v1` kept); `clap.py` (events + reconnect); `main.py` wiring (tests: `tests/test_voice_calibration_suite.py`, `tests/test_voice_v2_wiring.py`) |
| 7 | `music/` (`singing.py`, `play.py`, `recognize.py`, `listener.py`); `commands.py` song intents (tests: `tests/test_song_recognition.py`) |
| 8 | `Island.jsx` gains a `song` pop (dist rebuilt); `scripts/start_jarvis.ps1` runs calibration on first start |

**Full suite:** 2696 passed, 2 failed, 28 deselected. The 2 failures are the same pre-existing adb phone tests; the baseline was 2562 passed.
