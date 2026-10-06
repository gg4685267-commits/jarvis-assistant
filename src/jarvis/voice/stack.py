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


def ecapa_onnx() -> Path:
    """ECAPA's network exported to ONNX (embedders.export_ecapa_onnx), plus a .json check."""
    return models_dir() / "ecapa" / "ecapa_tdnn.onnx"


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
