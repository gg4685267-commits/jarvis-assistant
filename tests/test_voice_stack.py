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
