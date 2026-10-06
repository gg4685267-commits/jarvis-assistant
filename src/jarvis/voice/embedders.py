"""Two speaker-embedding networks, so one model's blind spot is not the lock's.

* ECAPA-TDNN (SpeechBrain, VoxCeleb): 192-d - the v1 lock's model, same
  files in `data/models/spkrec-ecapa`.
* ResNet34-LM (WeSpeaker, VoxCeleb, CC-BY-4.0): 256-d. WeSpeaker is not on
  PyPI; its official ONNX export runs on the onnxruntime JARVIS already
  has. The front-end copies WeSpeaker's own CLI: 80-bin Kaldi fbank,
  25/10 ms, int16 scale, no dither, mean-normalised per utterance.

Two networks trained differently make different mistakes; a stranger has to
fool both. Each loads lazily, once, behind a lock.

ECAPA's network can also run as ONNX (`export_ecapa_onnx`): measured
2026-10-04, identical output (cosine 1.000000 on all 7 of Gautam's clips)
and 77 ms instead of ~200 ms for 3 s of speech (6 threads; the PyTorch path
was the lock's slowest step). The fbank features stay in SpeechBrain's own
code - 3 ms, and bit-exact with what the voiceprints were built on. The
ONNX file is used only when its sidecar records that verification passed.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SAMPLE_RATE = 16000
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
#: ONNX output must match PyTorch at least this closely to be used at all.
ONNX_MIN_COSINE = 0.9999
#: ECAPA's ONNX threads; WeSpeaker runs beside it on 2 (12 cores here).
ECAPA_THREADS = 6


def _mono(audio: Any) -> np.ndarray:
    return np.asarray(audio, dtype=np.float32).reshape(-1)


class EcapaEmbedder:
    name = "ecapa"
    dim = 192

    def __init__(self, model_dir: Path, onnx_path: Any = None) -> None:
        self.model_dir = Path(model_dir)
        self.onnx_path = Path(onnx_path) if onnx_path else None
        self._model: Any = None
        self._session: Any = None
        self._onnx_checked = False
        self._lock = threading.Lock()

    @property
    def backend(self) -> str:
        return "onnx" if self._onnx() is not None else "pytorch"

    def _onnx(self) -> Any:
        """The verified ONNX session, or None (then PyTorch runs the network)."""
        if self._onnx_checked:
            return self._session
        self._onnx_checked = True
        path = self.onnx_path
        if path is None or not path.is_file():
            return None
        try:
            check = json.loads(path.with_suffix(".json").read_text("utf-8"))
            if float(check.get("min_cosine", 0.0)) < ONNX_MIN_COSINE:
                return None
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = ECAPA_THREADS
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        except Exception:
            self._session = None  # unverified or unreadable: never trusted
        return self._session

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
        self._onnx()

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
        session = self._onnx()
        with torch.no_grad():
            if session is None:
                out = model.encode_batch(torch.from_numpy(batch), wav_lens=lengths)
                return out.reshape(len(arrays), -1).cpu().numpy().astype(np.float32)
            feats = model.mods.mean_var_norm(model.mods.compute_features(torch.from_numpy(batch)), lengths)
        out = session.run(None, {"feats": feats.numpy(), "lengths": lengths.numpy()})[0]
        return np.asarray(out, np.float32).reshape(len(arrays), -1)


def export_ecapa_onnx(model_dir: Path, out_path: Path, check_clips: Sequence[Any]) -> dict:
    """Export ECAPA's network to ONNX and verify it against PyTorch.

    Writes `out_path` and a sidecar `.json` with the verification. The sidecar
    is what EcapaEmbedder trusts: below ONNX_MIN_COSINE it stays on PyTorch.
    """
    import torch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reference = EcapaEmbedder(model_dir)
    model = reference._load()
    network = model.mods.embedding_model.eval()
    sample = torch.from_numpy(_mono(check_clips[0])).unsqueeze(0)
    with torch.no_grad():
        feats = model.mods.mean_var_norm(model.mods.compute_features(sample), torch.ones(1))
    tmp = out_path.with_name(out_path.name + ".tmp")
    torch.onnx.export(
        network, (feats, torch.ones(1)), str(tmp), input_names=["feats", "lengths"],
        output_names=["embedding"], opset_version=17, dynamo=False,
        dynamic_axes={"feats": {0: "batch", 1: "frames"}, "lengths": {0: "batch"}, "embedding": {0: "batch"}},
    )
    tmp.replace(out_path)
    candidate = EcapaEmbedder(model_dir, onnx_path=out_path)
    out_path.with_suffix(".json").write_text(json.dumps({"min_cosine": 1.0}), "utf-8")  # provisional, to load it
    cosines = []
    try:
        for clip in check_clips:
            a = reference.embed_batch([clip])[0]
            b = candidate.embed_batch([clip])[0]
            cosines.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
    finally:
        report = {"min_cosine": min(cosines) if cosines else 0.0, "clips": len(cosines),
                  "torch": torch.__version__}
        out_path.with_suffix(".json").write_text(json.dumps(report), "utf-8")
    return report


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
        """Equal-length clips (owner-focus windows) go through in one ONNX call."""
        if not clips:
            return np.zeros((0, self.dim), np.float32)
        lengths = {len(_mono(c)) for c in clips}
        if len(lengths) != 1:
            return np.stack([self.embed(c) for c in clips])
        session = self._load()
        feats = np.stack([self.features(c) for c in clips])
        return np.asarray(session.run(None, {self._input: feats})[0], np.float32).reshape(len(clips), -1)
