"""Local speech-to-text with faster-whisper.

The cloud transcriber works but costs a key, a network round trip, and sends the
user's voice off the machine. For an assistant meant to be always available,
local is the better default: no credential to configure, no per-minute cost, and
audio that never leaves the laptop.

The model is loaded lazily and once. First use pays a download (~75MB for
`base`); after that it is cached by faster-whisper itself. Transcription runs in
a worker thread because it is CPU-bound and must not stall the event loop that
perception and automation share.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("jarvis.speech.local")

#: Size/accuracy trade-offs. `base` transcribes a short command in well under a
#: second on CPU and is accurate enough for commands; `small` is noticeably
#: better on accented speech at roughly triple the time.
MODEL_SIZES = ("tiny", "base", "small", "medium", "large-v3", "large-v3-turbo")

#: Where this machine keeps its models (C: is nearly full).
DEFAULT_MODEL_DIR = r"D:\jarvis-stack\whisper"


#: NVIDIA's cuBLAS / cuDNN wheels, installed with `pip --target` so neither
#: the system PATH nor the interpreter's site-packages (on a full C:) changed.
DEFAULT_CUDA_DIR = r"D:\jarvis-stack\cuda"
_cuda_registered = False


def register_cuda_libraries() -> bool:
    """Make the CUDA DLLs findable by CTranslate2, for this process only.

    Must run before faster_whisper/ctranslate2 load cuBLAS. Adds each
    nvidia/*/bin folder to the DLL search path and to this process's PATH
    (CTranslate2 loads some libraries by plain name). Returns whether any
    folder was found.
    """
    global _cuda_registered
    if _cuda_registered:
        return True
    root = os.environ.get("JARVIS_CUDA_DIR") or DEFAULT_CUDA_DIR
    bins = sorted(Path(root, "nvidia").glob("*/bin")) if os.path.isdir(root) else []
    for folder in bins:
        try:
            os.add_dll_directory(str(folder))
        except (OSError, AttributeError):
            pass
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
    _cuda_registered = bool(bins)
    return _cuda_registered


def choose_device() -> str:
    """cuda when forced or when the libraries and a GPU are both present."""
    forced = os.environ.get("JARVIS_STT_DEVICE", "").strip().lower()
    if forced in ("cpu", "cuda"):
        if forced == "cuda":
            register_cuda_libraries()
        return forced
    if not register_cuda_libraries():
        return "cpu"
    try:
        import ctranslate2

        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cpu"


#: Best model per device, measured on this machine (RTX 3050, 8 spoken
#: English/Hinglish commands, same vocabulary):
#:   base  / cpu   6/8 understood, ~700 ms per command
#:   turbo / cuda  7/8 understood, ~430 ms per command (3.9 s first call),
#:                 4.9 of 6 GB VRAM together with qwen3:4b
#: Turbo on CPU would cost seconds per command, so it is a GPU-only default.
GPU_MODEL = "large-v3-turbo"
CPU_MODEL = "base"


def recommended_model(device: str) -> str:
    """Turbo on a GPU when it is downloaded; base otherwise."""
    if device == "cuda" and LocalSpeechToText(model_size=GPU_MODEL, device="cpu").is_downloaded():
        return GPU_MODEL
    return CPU_MODEL


def default_model_dir() -> Optional[str]:
    """JARVIS_WHISPER_DIR, else D:/jarvis-stack/whisper if it exists, else
    faster-whisper's own cache.

    Not the environment variable alone: a shell opened before it was set
    does not see it, and the model then looks "not downloaded" - voice
    degrades silently depending on which terminal started JARVIS.
    """
    configured = os.environ.get("JARVIS_WHISPER_DIR")
    if configured:
        return configured
    return DEFAULT_MODEL_DIR if os.path.isdir(DEFAULT_MODEL_DIR) else None


class LocalSpeechToText:
    """Transcribes locally, with the same interface as the cloud client."""

    def __init__(
        self,
        model_size: str = "base",
        language: str = "en",
        compute_type: Optional[str] = None,
        download_root: Optional[str] = None,
        device: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        hotwords: Optional[str] = None,
    ):
        self.model_size = model_size if model_size in MODEL_SIZES else "base"
        self.language = language
        #: "cuda" when the NVIDIA libraries are present and a GPU is visible,
        #: else "cpu". JARVIS_STT_DEVICE=cpu|cuda forces it.
        self.device = device or choose_device()
        if self.device == "cuda":
            # Also when the caller chose cuda explicitly: without this the
            # first transcription fails with "cublas64_12.dll is not found".
            register_cuda_libraries()
        #: int8 on CPU; int8_float16 on GPU - about half the VRAM of float16,
        #: which matters on a 6 GB card that also holds the LLM.
        self.compute_type = compute_type or ("int8_float16" if self.device == "cuda" else "int8")
        #: Where models live. JARVIS_WHISPER_DIR wins, so they can sit on a
        #: roomier drive than the HuggingFace cache under the user profile.
        self.download_root = download_root or default_model_dir()
        #: Vocabulary bias (speech/vocabulary.py). Measured to turn mangled
        #: Hinglish and names into correct text at no measurable cost.
        self.initial_prompt = initial_prompt or None
        self.hotwords = hotwords or None
        self._model = None
        self._lock = asyncio.Lock()
        self.logger = logger

    def is_downloaded(self) -> bool:
        """Whether the model is already on disk - checked without a network call."""
        try:
            from faster_whisper.utils import download_model

            download_model(self.model_size, output_dir=None, local_files_only=True,
                           cache_dir=self.download_root)
            return True
        except Exception:
            return False

    async def warm(self) -> Optional[float]:
        """Load the model now, if it is already on disk. Returns ms, or None.

        Loading lazily makes the first spoken command pay the load - seconds,
        on a person who is waiting. Warming at startup moves that cost to
        where nobody is waiting. It never downloads: a 75-460 MB fetch is a
        decision for the user, not a side effect of starting up.
        """
        if self._model is not None:
            return 0.0
        if not self.is_downloaded():
            self.logger.warning(
                f"speech model {self.model_size!r} is not downloaded; the first voice "
                "command would fetch it. Run: python -m jarvis.speech.local_stt --download "
                f"{self.model_size}"
            )
            return None
        started = time.perf_counter()
        await self._load()
        return (time.perf_counter() - started) * 1000

    @staticmethod
    def available() -> bool:
        import importlib.util

        return importlib.util.find_spec("faster_whisper") is not None

    async def _load(self):
        """Load once, under a lock so concurrent utterances share one model."""
        if self._model is not None:
            return self._model

        async with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self.logger.info(
                    f"Loading local speech model {self.model_size!r} "
                    "(first run downloads it)"
                )
                self._model = await asyncio.get_running_loop().run_in_executor(
                    None,
                    lambda: WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                        download_root=self.download_root,
                    ),
                )
        return self._model

    async def transcribe(self, audio: Any, language: Optional[str] = None) -> Optional[str]:
        """Transcribe a numpy float32 mono buffer, or a path to an audio file.

        Returns None rather than an empty string when nothing was said, so the
        caller can distinguish silence from a failed transcription.
        `language` overrides this instance's for one call ("auto" detects) -
        the song recogniser uses it to share this model for Hindi lyrics.
        """
        chosen = self.language if language is None else language
        if audio is None or (hasattr(audio, "__len__") and len(audio) == 0):
            return None

        model = await self._load()

        def _run() -> str:
            import numpy as np

            samples = audio
            if hasattr(samples, "dtype") and samples.dtype != np.float32:
                # Silero hands over int16; whisper expects float32 in [-1, 1].
                samples = samples.astype(np.float32) / 32768.0
            if hasattr(samples, "ndim") and samples.ndim > 1:
                samples = samples.flatten()

            segments, _ = model.transcribe(
                samples,
                language=None if chosen in ("", "auto") else chosen,
                beam_size=1,          # a spoken command does not need a search
                vad_filter=True,      # drop the silence the capture left in
                condition_on_previous_text=False,
                initial_prompt=self.initial_prompt,
                hotwords=self.hotwords,
            )
            return " ".join(segment.text.strip() for segment in segments).strip()

        try:
            text = await asyncio.get_running_loop().run_in_executor(None, _run)
        except Exception as e:
            self.logger.error(f"local transcription failed: {e}")
            return None

        return text or None

    async def ensure_loaded(self) -> None:
        """Load the model if it is not loaded yet (the song recogniser's first use)."""
        await self._load()

    def detect_language_sync(self, audio: Any) -> list:
        """[(language, probability)], most likely first. Needs the model loaded.

        Measured 2026-10-04 on Gautam singing in Hindi: Whisper said Urdu 0.70,
        Hindi 0.15 - spoken Hindi and Urdu are one language to the ear, so
        callers map one onto the other.
        """
        model = self._model
        if model is None:
            return []
        import numpy as np

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        _, _, all_probs = model.detect_language(samples)
        return sorted(((str(lang), float(p)) for lang, p in all_probs), key=lambda lp: -lp[1])

    def decode_sync(self, audio: Any, language: str, beam_size: int = 5) -> tuple:
        """(text, mean log-probability) for one language - the careful decode
        for sung lyrics: beam search, no VAD (singing has no pauses to trim),
        no conditioning on earlier text. Needs the model loaded."""
        model = self._model
        if model is None:
            return "", float("-inf")
        import numpy as np

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        segments, _ = model.transcribe(
            samples, language=language, beam_size=beam_size, vad_filter=False,
            condition_on_previous_text=False, temperature=0.0,
        )
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        logprob = float(np.mean([s.avg_logprob for s in segments])) if segments else float("-inf")
        return text, logprob

    def words_sync(self, audio: Any) -> list:
        """Word timestamps [(word, start_s, end_s)], synchronously.

        For the voice lock's worker thread (wake-word DTW). Only once the
        model is loaded - the wake pass loads it; loading here would put a
        multi-second stall inside a lock check - so before then: [].
        """
        model = self._model
        if model is None or audio is None or (hasattr(audio, "__len__") and len(audio) == 0):
            return []
        import numpy as np

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        segments, _ = model.transcribe(
            samples,
            language=None if self.language in ("", "auto") else self.language,
            beam_size=1,
            vad_filter=False,
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt,
            hotwords=self.hotwords,
        )
        return [
            (word.word.strip(), float(word.start), float(word.end))
            for segment in segments
            for word in (getattr(segment, "words", None) or [])
        ]

    def describe(self) -> dict:
        return {
            "provider": "faster-whisper",
            "model": self.model_size,
            "device": self.device,
            "compute_type": self.compute_type,
            "language": self.language,
            "local": True,
            "loaded": self._model is not None,
        }


def main() -> None:  # pragma: no cover - command line
    """Download or benchmark a model explicitly, so startup never has to.

        python -m jarvis.speech.local_stt --download base
        python -m jarvis.speech.local_stt --bench base
    """
    import argparse

    parser = argparse.ArgumentParser(description="Local speech models")
    parser.add_argument("--download", metavar="SIZE", choices=MODEL_SIZES)
    parser.add_argument("--bench", metavar="SIZE", choices=MODEL_SIZES)
    args = parser.parse_args()

    if args.download:
        from faster_whisper.utils import download_model

        path = download_model(args.download, cache_dir=default_model_dir())
        print(f"{args.download}: {path}")

    if args.bench:
        import numpy as np

        stt = LocalSpeechToText(model_size=args.bench)
        load_ms = asyncio.run(stt.warm())
        if load_ms is None:
            raise SystemExit(f"{args.bench} is not downloaded; run --download {args.bench}")
        # Three seconds of low noise: the cost of a command-length clip, not
        # its accuracy (that needs real speech).
        clip = (np.random.default_rng(0).standard_normal(48000) * 0.01).astype(np.float32)
        runs = []
        for _ in range(5):
            started = time.perf_counter()
            asyncio.run(stt.transcribe(clip))
            runs.append((time.perf_counter() - started) * 1000)
        runs.sort()
        print(f"{args.bench}: load {load_ms:.0f} ms | 3 s clip median {runs[2]:.0f} ms, max {runs[-1]:.0f} ms")


if __name__ == "__main__":  # pragma: no cover
    main()
