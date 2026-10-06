"""The calibration suite: `python -m jarvis.voice.calibrate [--only STEP,...]`.

Steps, in order (Gautam's three-phase protocol maps onto 1, 4 and 4b):

  noise    8 s of silence: noise floor -> clap and VAD sensitivity
  micpath  the mic's native rate, shared vs exclusive mode, measured
  level    one sentence: clipping / too-quiet warnings
  claps    three double claps: clap loudness and gap fitted to *his* claps
  voice    the calibration passage, five commands, "Jarvis" x5, ~10 s of a
           song, and (optional) the passage again fatigued / congested /
           strained - saved encrypted on D:
  songs    sing several songs; JARVIS guesses each one live, says how sure
           it is, and on a miss explains why (heard wrong / search / ranking)
  singing  fits the singing detector between his speech and his songs
  build    voice lock v2, cross-validated, with the measured report
  verify   LIVE: speak normally, then pinched-nose / hoarse / tired, and see
           the lock's real decision, confidence and matched voiceprint
  mode     how JARVIS starts listening (trigger_mode)
  room     OPTIONAL: other people's voices played through the speakers and
           heard through his mic - the realistic-channel impostor test
  prepare  OPTIONAL, no microphone: embed the strangers' voices (LibriSpeech
           + Kokoro) into the D: cache now, so "build" takes seconds later

Everything is saved to `data/voice_calibration.json`, signed. Recordings
stay on D: (`D:\\jarvis-stack\\voice\\enroll`), AES-encrypted; nothing is
uploaded. `--rebuild` re-runs singing + build on the saved recordings.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import stack
from .clap import FRAME, ClapConfig, ClapDetector

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CALIBRATION = PROJECT_ROOT / "data" / "voice_calibration.json"
VOICEPRINT = PROJECT_ROOT / "data" / "voiceprint.json"
ECAPA_DIR = PROJECT_ROOT / "data" / "models" / "spkrec-ecapa"
SAMPLE_RATE = 16000

STEPS = ("noise", "micpath", "level", "claps", "voice", "songs", "singing", "build", "verify", "mode")
OPTIONAL_STEPS = ("room", "prepare")

#: Gautam's calibration passage, one sentence per recording (leave-one-out
#: scoring needs separate clips).
PASSAGE = (
    "The quick brown fox jumps over the lazy dog.",
    "Sphinx of black quartz, judge my vow.",
    "I am calibrating this system across multiple vocal states: healthy, fatigued, congested, and strained.",
    "Analyze the geometry of my vocal tract.",
    "Recognize my unique acoustic signature regardless of temporary physical illness, fever, or inflammation.",
    "Secure this profile now.",
)
COMMANDS = (
    "Hey Jarvis, open YouTube and play something good.",
    "Jarvis, what's on my calendar for tomorrow morning?",
    "Close everything I'm not using and check my battery.",
    "Send a message to the family group saying I'll be late.",
    "The quick brown fox jumps over the lazy dog, twice.",
)
JARVIS_TAKES = ("normally", "quickly", "drawn out - Jaaarvis", "quietly", "from across the room")
ACTED_STATES = {
    "fatigued": "tired: low and slow, as at the end of a long day",
    "congested": "with a blocked nose - pinch it lightly",
    "strained": "pushed and tense, as if your throat hurts",
}


# ---- pure measurements (unit-tested) -------------------------------------------


def rms(audio: Any) -> float:
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0


def noise_report(audio: Any) -> Dict[str, float]:
    """Floor = median 10 ms RMS (a cough in the 8 s does not move it)."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    frames = len(x) // FRAME
    if frames == 0:
        return {"floor_rms": 0.0, "clap_min_rms": 0.02}
    levels = np.sqrt((x[: frames * FRAME].reshape(frames, FRAME) ** 2).mean(axis=1))
    floor = float(np.median(levels))
    return {"floor_rms": round(floor, 6), "clap_min_rms": round(max(0.02, 8 * floor), 4)}


def level_report(audio: Any, floor: float) -> Dict[str, Any]:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.abs(x).max()) if x.size else 0.0
    speech = rms(x)
    warnings = []
    if peak > 0.98:
        warnings.append("clipping: move back from the mic or lower its input level")
    if floor > 0 and speech < 6 * floor:
        warnings.append("too quiet against the room noise: move closer or raise the input level")
    return {"peak": round(peak, 4), "speech_rms": round(speech, 5),
            "snr_db": round(20 * math.log10(speech / floor), 1) if floor > 0 and speech > 0 else None,
            "warnings": warnings}


def detect_claps(audio: Any, floor: float) -> List[Tuple[float, float]]:
    """Every clap-like impulse in a recording, with a deliberately permissive detector."""
    detector = ClapDetector(ClapConfig(min_rms=max(0.005, 3 * floor), rise_ratio=4.0,
                                       min_gap_s=0.05, max_gap_s=1.2, refractory_s=0.0))
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    for start in range(0, len(x) - FRAME + 1, FRAME):
        detector.feed(x[start:start + FRAME])
    return list(detector.events)


def fit_claps(events: Sequence[Tuple[float, float]], floor: float) -> Optional[Dict[str, Any]]:
    """Thresholds that catch *his* double claps. None with fewer than 2 pairs heard.

    min_rms = max(0.02, 8 x floor) (spec); gap window = measured +-40%,
    clamped to 0.10-0.9 s.
    """
    ordered = sorted(events)
    pairs: List[Tuple[float, float]] = []
    i = 0
    while i + 1 < len(ordered):
        gap = ordered[i + 1][0] - ordered[i][0]
        if 0.05 <= gap <= 1.2:
            pairs.append((gap, min(ordered[i][1], ordered[i + 1][1])))
            i += 2
        else:
            i += 1
    if len(pairs) < 2:
        return None
    gaps = [g for g, _ in pairs]
    weakest = min(p for _, p in pairs)
    min_rms = max(0.02, 8 * floor)
    warning = ""
    if weakest < 2 * min_rms:
        warning = "your claps are only just above the room noise - clap louder or closer to the mic"
    return {
        "min_rms": round(min_rms, 4),
        "min_gap_s": round(min(max(min(gaps) * 0.6, 0.10), 0.9), 3),
        "max_gap_s": round(min(max(max(gaps) * 1.4, 0.10), 0.9), 3),
        "pairs": len(pairs),
        "weakest_peak": round(weakest, 4),
        "warning": warning,
    }


def fit_singing_threshold(speech_scores: Sequence[float], song_scores: Sequence[float]) -> Tuple[float, bool]:
    """Midway between his loudest-singing-like speech and his least-singing-like song.

    (threshold, separable). Clamped to 0.3-0.8; not separable -> 0.5 and False.
    """
    if not speech_scores or not song_scores:
        return 0.5, False
    top_speech, low_song = max(speech_scores), min(song_scores)
    if top_speech >= low_song:
        return 0.5, False
    return float(min(max((top_speech + low_song) / 2, 0.3), 0.8)), True


# ---- recordings on D: (encrypted) ------------------------------------------------


def vault() -> Any:
    from .vault import Vault

    return Vault(stack.vault_key())


def save_recording(v: Any, kind: str, index: int, audio: Any, root: Optional[Path] = None) -> Path:
    from .wavio import encode

    path = Path(root or stack.enroll_dir()) / kind / f"{index:02d}.wav.enc"
    v.write(path, encode(audio))
    return path


def load_recordings(v: Any, root: Optional[Path] = None) -> Dict[str, List[np.ndarray]]:
    from .wavio import decode

    folder = Path(root or stack.enroll_dir())
    out: Dict[str, List[np.ndarray]] = {}
    if not folder.is_dir():
        return out
    for kind_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        clips = [decode(v.read(f)) for f in sorted(kind_dir.glob("*.wav.enc"))]
        if clips:
            out[kind_dir.name] = clips
    return out


def clear_kind(kind: str, root: Optional[Path] = None) -> None:
    for f in (Path(root or stack.enroll_dir()) / kind).glob("*.wav.enc"):
        f.unlink()


def forget_recordings(root: Optional[Path] = None) -> int:
    folder = Path(root or stack.enroll_dir())
    files = list(folder.rglob("*.wav.enc")) if folder.is_dir() else []
    for f in files:
        f.unlink()
    return len(files)


# ---- hardware -----------------------------------------------------------------------


def record_seconds(seconds: float, sample_rate: int = SAMPLE_RATE, **kw: Any) -> np.ndarray:  # pragma: no cover
    import sounddevice as sd

    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32", **kw)
    sd.wait()
    return audio.reshape(-1)


async def record_phrase(capture: Any) -> Optional[np.ndarray]:  # pragma: no cover
    audio = await capture.record_until_silence(max_duration_seconds=15)
    return audio if audio is not None and len(audio) else None


def _to16k(audio: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE:
        return audio
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(SAMPLE_RATE, rate)
    return resample_poly(audio, SAMPLE_RATE // g, rate // g).astype(np.float32)


class Session:  # pragma: no cover - interactive, needs the microphone
    def __init__(self, ask: Callable[[str], str] = input, say: Callable[[str], None] = print) -> None:
        from . import calibration_file

        self.ask = ask
        self.say = say
        self.vault = vault()
        self.data = calibration_file.load(CALIBRATION, self.vault)
        self._capture = None

    def capture(self) -> Any:
        if self._capture is None:
            from ..audio.capture import AudioCapture

            self._capture = AudioCapture(silence_duration_ms=900)
        return self._capture

    def wait(self, prompt: str) -> None:
        self.ask(f"{prompt}\n  [press Enter] ")

    def yes(self, prompt: str, default: bool = False) -> bool:
        answer = self.ask(f"{prompt} [{'Y/n' if default else 'y/N'}] ").strip().lower()
        return default if not answer else answer.startswith("y")

    def floor(self) -> float:
        return float((self.data.get("noise") or {}).get("floor_rms", 0.001))

    # -- steps --

    def step_noise(self) -> None:
        self.wait("Step 1 - room noise. Stay completely silent for 8 seconds.")
        audio = record_seconds(8.0)
        report = noise_report(audio)
        self.data["noise"] = report
        self.say(f"  noise floor {report['floor_rms']:.5f} RMS -> clap threshold {report['clap_min_rms']}")

    def step_micpath(self) -> None:
        import sounddevice as sd

        info = sd.query_devices(kind="input")
        native = int(info["default_samplerate"])
        self.say(f"Step 1b - mic path: {info['name']} ({native} Hz native, {info['max_input_channels']} ch)")
        results: Dict[str, Any] = {"device": info["name"], "native_rate": native}
        for label, rate, extra in (("shared_16k", SAMPLE_RATE, {}), ("shared_native", native, {})):
            self.wait(f"  Hold a steady 'aaah' for 3 s ({label}).")
            audio = _to16k(record_seconds(3.0, rate, **extra), rate)
            results[label] = {"level_rms": round(rms(audio), 5)}
        try:
            wasapi = next(i for i, api in enumerate(sd.query_hostapis()) if "WASAPI" in api["name"])
            device = next(i for i, d in enumerate(sd.query_devices())
                          if d["hostapi"] == wasapi and d["max_input_channels"] > 0
                          and info["name"][:20] in d["name"])
            self.wait("  Once more, 'aaah' for 3 s (exclusive mode - Windows effects bypassed).")
            audio = _to16k(record_seconds(3.0, native, device=device,
                                          extra_settings=sd.WasapiSettings(exclusive=True)), native)
            results["exclusive_native"] = {"level_rms": round(rms(audio), 5)}
        except Exception as e:
            results["exclusive_native"] = {"error": str(e)}
        results["note"] = ("Exclusive mode is measured, never switched on: it locks the mic away from "
                           "every other app, and JARVIS itself opens up to three mic streams at once.")
        self.data["mic_path"] = results
        self.data["mic_native"] = self.yes("  Capture commands at the mic's native rate from now on?", False)
        self.say(f"  {results}")

    def step_level(self) -> None:
        self.wait(f"Step 2 - mic level. Say: \"{PASSAGE[0]}\"")
        audio = asyncio.run(record_phrase(self.capture()))
        report = level_report(audio if audio is not None else np.zeros(1), self.floor())
        self.data["level"] = report
        self.say(f"  peak {report['peak']}, SNR {report['snr_db']} dB " + "; ".join(report["warnings"]))

    def step_claps(self) -> None:
        self.wait("Step 3 - claps. Do THREE double claps, a couple of seconds apart (12 s).")
        audio = record_seconds(12.0)
        fitted = fit_claps(detect_claps(audio, self.floor()), self.floor())
        if fitted is None:
            self.say("  Fewer than two double claps heard - keeping the default clap settings.")
            return
        self.data["clap"] = fitted
        self.say(f"  {fitted['pairs']} double claps: gap {fitted['min_gap_s']}-{fitted['max_gap_s']} s, "
                 f"loudness >= {fitted['min_rms']}. {fitted['warning']}")

    def _record_set(self, kind: str, lines: Sequence[str], how: str = "") -> None:
        clear_kind(kind)
        for i, line in enumerate(lines):
            while True:
                self.wait(f"  [{kind} {i + 1}/{len(lines)}] {how}Say: \"{line}\"")
                audio = asyncio.run(record_phrase(self.capture()))
                seconds = 0 if audio is None else len(audio) / SAMPLE_RATE
                if seconds >= 0.4:
                    save_recording(self.vault, kind, i, audio)
                    self.say(f"    got {seconds:.1f} s")
                    break
                self.say("    didn't catch that - again.")

    def step_voice(self, states: Sequence[str] = ()) -> None:
        if not states:
            self.say("Step 4 - your voice. Normal voice, normal distance from the mic.")
            self._record_set("healthy", PASSAGE)
            self._record_set("commands", COMMANDS)
            self._record_set("jarvis", [f"Jarvis\"   <- say it {take}" for take in JARVIS_TAKES])
            self.wait("  Now SING any song with words for 10 seconds (start after Enter).")
            clear_kind("song")
            save_recording(self.vault, "song", 0, record_seconds(10.0))
            states = [s for s, how in ACTED_STATES.items()
                      if self.yes(f"  Also record the passage {how}? (helps on sick days)", True)]
        for state in states:
            self._record_set(state, PASSAGE, how=f"({ACTED_STATES[state]}) ")

    def step_songs(self, count: int = 0) -> None:
        """Sing several songs; JARVIS guesses each one, live - and says why.

        Gautam asked for it (2026-10-04): more songs in calibration, and a
        guess for each. The songs also feed his singing voiceprint and the
        singing detector's threshold. A wrong guess is analysed on the spot:
        what was heard, the candidates, and where the real song ranked.
        """
        import time as _time

        from ..music.catalog import YouTubeMusicCatalog
        from ..music.recognize import LyricsRecognizer, lyrics_transcriber

        if not count:
            answer = self.ask("How many songs will you sing? [Enter = 3] ").strip()
            count = int(answer) if answer.isdigit() and 0 < int(answer) <= 10 else 3
        stt = lyrics_transcriber()
        if stt is None:
            self.say("Whisper is not installed - cannot guess songs.")
            return
        recognizer = LyricsRecognizer(stt, catalog=YouTubeMusicCatalog())
        asyncio.run(stt.ensure_loaded())
        start = len(load_recordings(self.vault).get("song", []))
        results = []
        for n in range(count):
            self.wait(f"\n  Song {n + 1}/{count}: sing ANY song with words for 15 seconds (starts after Enter).")
            audio = record_seconds(15.0)
            save_recording(self.vault, "song", start + n, audio)
            began = _time.perf_counter()
            match = asyncio.run(recognizer.identify(audio))
            took = _time.perf_counter() - began
            heard = recognizer.last_analysis.get("heard") or []
            if heard:
                self.say(f"    I heard ({heard[0][0]}): \"{heard[0][2][:80]}\"")
            if match is None:
                self.say(f"    I couldn't find a song for that ({took:.1f} s).")
            else:
                verdict = "would PLAY it" if match.confidence >= 0.55 else "not sure enough to play"
                self.say(f"    My guess: {match.label}  - {match.confidence:.0%} confident, {verdict} ({took:.1f} s)")
            reply = self.ask("    Was I right? [y / n / or type the real song name] ").strip()
            right = reply.lower() in ("y", "yes", "haan", "ha")
            truth = "" if right or reply.lower() in ("n", "no", "") else reply
            row = {"guess": match.label if match else None,
                   "confidence": round(float(match.confidence), 3) if match else 0.0,
                   "right": right, "truth": truth, "seconds": round(took, 1), "heard": heard[:1]}
            if truth:
                row["diagnosis"] = diagnose(recognizer, truth)
                self.say(f"    Why: {row['diagnosis']}")
            results.append(row)
        right = sum(1 for r in results if r["right"])
        self.data["song_test"] = {"songs": len(results), "right": right, "results": results}
        self.say(f"\n  Songs guessed right: {right}/{len(results)}.")

    def step_singing(self) -> None:
        from ..music.singing import features, score

        recordings = load_recordings(self.vault)
        speech = [score(features(a)) for k in ("healthy", "commands") for a in recordings.get(k, [])]
        song = [score(features(w)) for a in recordings.get("song", []) for w in _windows(a, 3.0)]
        threshold, separable = fit_singing_threshold(speech, song)
        self.data["singing_threshold"] = round(threshold, 3)
        self.say(f"Step 5 - singing detector threshold {threshold:.2f}"
                 + ("" if separable else " (your speech and singing overlapped - default used)"))

    def step_build(self) -> Dict[str, Any]:
        report = build_lock(self.say)
        self.data["lock_report_summary"] = {
            "impostor_rejection": report["impostors_librispeech_heldout"]["rejection"],
            "sick_accepted_at_95": report["sick_accepted_at_95"],
            "met": report["met"],
        }
        return report

    def step_verify(self) -> None:
        """Speak to the new lock live and watch it decide - the honest check."""
        import time as _time

        lock = make_lock(word_aligner())
        if lock.problem:
            self.say(f"Verify needs a built lock first: {lock.problem}")
            return
        self.say("Step 7 - LIVE check. The lock you just built will judge each take.")
        lock.warm()
        results = []
        for (how, state), line in zip(VERIFY_TAKES, VERIFY_LINES):
            self.wait(f"  Say it {how}:  \"{line}\"")
            audio = asyncio.run(record_phrase(self.capture()))
            if audio is None:
                self.say("    didn't catch that - skipped.")
                continue
            started = _time.perf_counter()
            verdict = lock.verify(audio)
            ms = (_time.perf_counter() - started) * 1000
            self.say(f"    {describe_verdict(verdict)}  [{ms:.0f} ms]")
            results.append({"take": state, "accepted": verdict.accepted,
                            "confidence": verdict.confidence, "layer": verdict.layer,
                            "condition": verdict.condition, "ms": round(ms)})
        accepted = sum(1 for r in results if r["accepted"])
        confident = sum(1 for r in results if r["accepted"] and r["confidence"] >= 0.95)
        self.data["live_verify"] = {"takes": results, "accepted": accepted, "confident_95": confident}
        self.say(f"  Live: {accepted}/{len(results)} accepted, {confident}/{len(results)} at >=95% confidence.")
        if accepted < len(results):
            self.say("  A refused take is the face fallback's job on a real day. If your NORMAL voice was "
                     "refused, re-record in a quieter spot: python -m jarvis.voice.calibrate --only voice,build")

    def step_mode(self) -> None:
        from .calibration_file import TRIGGER_MODES

        current = self.data.get("trigger_mode") or "wake word + clap"
        self.say("How should JARVIS start listening?")
        for i, mode in enumerate(TRIGGER_MODES, 1):
            self.say(f"  {i}. {mode}{'  (current)' if mode == current else ''}")
        answer = self.ask("  number [Enter keeps current] ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(TRIGGER_MODES):
            current = TRIGGER_MODES[int(answer) - 1]
        self.data["trigger_mode"] = current

    def step_room(self) -> None:
        import sounddevice as sd

        from . import corpus

        lock = make_lock()
        if not lock.enrolled or lock.problem:
            self.say("Room test needs a built lock first (run the build step).")
            return
        people = corpus.speakers()
        test_ids = corpus.split_speakers(list(people))["test"]
        files = [corpus.pick(people[s], 3, seed=1) for s in test_ids]
        clips = [corpus.load(f, 4.0) for group in files for f in group]
        self.wait(f"Room test: {len(clips)} strangers' voices will play through your speakers "
                  "at normal volume. Stay quiet.")
        accepted = 0
        for clip in clips:
            heard = sd.playrec(np.r_[clip, np.zeros(SAMPLE_RATE // 2, np.float32)],
                               samplerate=SAMPLE_RATE, channels=1, dtype="float32")
            sd.wait()
            if lock.verify(heard.reshape(-1)).accepted:
                accepted += 1
        self.data["room_impostors"] = {"trials": len(clips), "accepted": accepted}
        self.say(f"  {accepted} of {len(clips)} strangers played through the room were accepted.")

    def step_prepare(self) -> None:
        prepare(self.say)

    def save(self) -> None:
        from . import calibration_file

        calibration_file.save(CALIBRATION, self.vault, self.data)
        self.say(f"Saved {CALIBRATION} (signed).")


def _windows(audio: np.ndarray, seconds: float) -> List[np.ndarray]:
    step = int(seconds * SAMPLE_RATE)
    return [audio[i:i + step] for i in range(0, max(1, len(audio) - step + 1), step)] or [audio]


def make_lock(word_aligner: Any = None) -> Any:
    from .embedders import EcapaEmbedder, WeSpeakerEmbedder
    from .lock import VoiceLockV2

    return VoiceLockV2(VOICEPRINT, vault=vault(), models_path=stack.models_dir() / "lock_v2.bin",
                       ecapa=EcapaEmbedder(ECAPA_DIR, onnx_path=stack.ecapa_onnx()),
                       wespeaker=WeSpeakerEmbedder(stack.wespeaker_model()),
                       word_aligner=word_aligner)


def word_aligner() -> Optional[Callable[[Any], list]]:
    """Whisper `base` word timestamps for locating "Jarvis" (None without Whisper)."""
    try:
        from ..speech.local_stt import LocalSpeechToText

        if not LocalSpeechToText.available():
            return None
        stt = LocalSpeechToText(model_size="base", language="en")
        if asyncio.run(stt.warm()) is None:
            return None
        return stt.words_sync
    except Exception:
        return None


def prepare(say: Callable[[str], None] = print) -> Dict[str, int]:
    """Fill the D: impostor cache (no microphone needed). Returns clip counts."""
    from .profile_builder import ProfileBuilder

    aligner = word_aligner()
    builder = ProfileBuilder(make_lock(aligner), word_aligner=aligner, progress=say)
    groups = builder.impostors()
    counts = {g: len(v) for g, v in groups.items()}
    say(f"Strangers' voices ready in the D: cache: {counts}")
    return counts


def diagnose(recognizer: Any, truth: str) -> str:
    """Where did a wrong guess go wrong? Hearing, searching, or deciding."""
    from ..music.lyrics_match import match_score

    catalog = recognizer.catalog
    heard = [h[2] for h in recognizer.last_analysis.get("heard") or []]
    candidates = [c["song"].lower() for c in recognizer.last_analysis.get("candidates") or []]
    key = truth.lower().split(" - ")[0].strip()
    if not heard:
        return "I heard no usable words - sing closer to the mic, with clear words."
    if any(key in c for c in candidates):
        return f"'{truth}' was among my candidates but ranked lower - the lyric check preferred another."
    if catalog is None:
        return "no song catalogue available to check against."
    found = catalog.search(truth, limit=1)
    if not found:
        return f"YouTube Music could not find '{truth}' by name either."
    lyrics = catalog.lyrics(found[0].video_id) or ""
    if not lyrics:
        return f"'{found[0].title}' has no lyrics on YouTube Music, so a sung line cannot be checked against it."
    overlap = max(match_score(h, lyrics)[0] for h in heard)
    if overlap < 0.2:
        return (f"what I heard matches only {overlap:.0%} of '{found[0].title}' lyrics - "
                "the words were misheard (singing over music, mumbling, or the language).")
    return (f"what I heard matches {overlap:.0%} of '{found[0].title}' lyrics, but searching those "
            "words did not bring it up - a search miss, not a hearing miss.")


#: The build peaks at roughly this much (models + Kokoro + clip features).
BUILD_NEEDS_GB = 1.5


def memory_preflight(say: Callable[[str], None] = print, needs_gb: float = BUILD_NEEDS_GB) -> float:
    """Free RAM in GB; warns, naming the heaviest apps, when it is short.

    Gautam's first build died at 2.3 GB free (with a loader bug on top);
    saying so up front beats a MemoryError traceback ten minutes in.
    """
    try:
        import psutil
    except ImportError:
        return float("nan")
    free = psutil.virtual_memory().available / 1024 ** 3
    if free < needs_gb:
        heavy: Dict[str, int] = {}
        for proc in psutil.process_iter(["name", "memory_info"]):
            try:
                heavy[proc.info["name"]] = heavy.get(proc.info["name"], 0) + proc.info["memory_info"].rss
            except Exception:
                continue
        top = sorted(heavy.items(), key=lambda kv: -kv[1])[:4]
        say(f"  WARNING: only {free:.1f} GB RAM free (the build wants ~{needs_gb} GB). Heaviest: "
            + ", ".join(f"{name} {rss / 1024 ** 3:.1f} GB" for name, rss in top)
            + ". Closing some of these makes the build safer.")
    return free


#: Live takes for the verify step: (what to do, the vocal state it stands in for).
VERIFY_TAKES = (
    ("normally", "normal"),
    ("normally, a different sentence", "normal"),
    ("with your nose pinched (blocked nose)", "congested"),
    ("rough and breathy, as if your throat is sore", "hoarse"),
    ("low and slow, tired", "fatigued"),
    ("from across the room", "far"),
)
VERIFY_LINES = (
    "Jarvis, what's the weather like today?",
    "Jarvis, open WhatsApp and check my messages.",
    "Jarvis, play some music for me.",
    "Jarvis, how much battery is left?",
    "Jarvis, remind me to call home tonight.",
    "Jarvis, close everything I'm not using.",
)


def describe_verdict(verdict: Any) -> str:
    mark = "ACCEPTED" if verdict.accepted else "REFUSED "
    detail = f"{mark}  confidence {verdict.confidence:.0%}  via {verdict.layer}"
    if verdict.accepted:
        detail += f"  (matched your '{verdict.condition}' voiceprint)"
    else:
        detail += f"  - {verdict.reason}"
    return detail


def build_lock(say: Callable[[str], None] = print, recordings: Optional[Dict[str, List[np.ndarray]]] = None) -> Dict[str, Any]:
    from .profile_builder import ProfileBuilder

    v = vault()
    recordings = recordings if recordings is not None else load_recordings(v)
    if not recordings.get("healthy") and not recordings.get("commands"):
        raise SystemExit("No voice recordings yet - run: python -m jarvis.voice.calibrate --only voice")
    aligner = word_aligner()
    lock = make_lock(aligner)
    say("Step 6 - building voice lock v2 (first run embeds ~1,000 strangers' clips: several minutes)...")
    memory_preflight(say)
    report = ProfileBuilder(lock, word_aligner=aligner, progress=say).build(recordings)
    say(summarise(report))
    return report


def summarise(report: Dict[str, Any]) -> str:
    libri = report["impostors_librispeech_heldout"]
    kokoro = report["impostors_kokoro_synthetic"]
    sick = report["sick_accepted_at_95"]
    met = report["met"]
    lines = [
        "",
        "=== Voice lock v2 - measured, not promised ===",
        f"Strangers rejected (LibriSpeech, held out): {libri['rejection']:.2%} of {libri['trials']} "
        f"(target 99.8%) -> {'MET' if met['impostor_rejection'] else 'MISSED'}; "
        f"95% upper bound on false accepts: {libri['far_upper_95']:.2%}",
        f"Synthetic voices rejected (Kokoro): "
        + (f"{kokoro['rejection']:.2%} of {kokoro['trials']}" if kokoro["trials"] else "not measured"),
        f"Your sick voices accepted at >=95% confidence: "
        + (f"{sick:.2%} (target 95%) -> {'MET' if met['sick_accepted_at_95'] else 'MISSED'}" if sick is not None else "not measured"),
    ]
    for label, stats in sorted(report["you_heldout"].items()):
        lines.append(f"  {label:10s} accepted {stats['accepted']:.0%}, at >=95%: {stats['accepted_at_95']:.0%} ({stats['clips']} clips)")
    dtw = report["dtw"]
    lines.append(f"'Jarvis' DTW check: {'on' if dtw.get('enabled') else 'off'}"
                 + (f" (synthetic impostors passing it: {dtw['impostor_pass_rate']:.0%})" if dtw.get("impostor_trials") else ""))
    if report.get("latency_ms"):
        lines.append(f"Check time: {report['latency_ms'].get('verify_ms_median')} ms (median)")
    lines += ["Caveats:"] + [f"  - {c}" for c in report["caveats"]]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:  # pragma: no cover - interactive
    parser = argparse.ArgumentParser(description="Calibrate JARVIS's ears and voice lock.")
    parser.add_argument("--only", default="", help=f"comma list of steps: {', '.join(STEPS + OPTIONAL_STEPS)}")
    parser.add_argument("--state", choices=sorted(ACTED_STATES), help="record one acted vocal state, then rebuild")
    parser.add_argument("--rebuild", action="store_true", help="rebuild from the saved recordings")
    args = parser.parse_args(argv)
    stack.ensure_pylib()

    if args.rebuild:
        steps: List[str] = ["singing", "build"]
    elif args.state:
        steps = ["voice", "singing", "build"]
    else:
        steps = [s.strip() for s in args.only.split(",") if s.strip()] or list(STEPS)
    unknown = [s for s in steps if s not in STEPS + OPTIONAL_STEPS]
    if unknown:
        parser.error(f"unknown step(s): {', '.join(unknown)}")

    session = Session()
    for step in steps:
        if step == "voice":
            session.step_voice([args.state] if args.state else ())
        else:
            getattr(session, f"step_{step}")()
        session.save()  # after every step: a crash late on keeps the early ones
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
