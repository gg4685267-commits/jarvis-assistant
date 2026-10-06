"""Record Gautam's voice for the lock: `python -m jarvis.voice.enroll`.

Since 2026-10-04 this is the voice part of the calibration suite - voice lock
v2, which also knows him with a cold (voice/calibrate.py):

    python -m jarvis.voice.enroll                    record + build the v2 lock
    python -m jarvis.voice.enroll --state congested  add one acted state, rebuild
    python -m jarvis.voice.enroll --rebuild          rebuild from the saved recordings
    python -m jarvis.voice.enroll --forget           delete the profile (asks about recordings)
    python -m jarvis.voice.enroll --v1               the original 5-phrase single voiceprint

The v1 flow below is unchanged and still produces a v1 profile that the v1
lock (voice/speaker.py) reads. Phrases are varied on purpose: a voiceprint
built from one sentence repeated learns that sentence, not the voice.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .speaker import MIN_SECONDS, SAMPLE_RATE, SpeakerVerifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORE = PROJECT_ROOT / "data" / "voiceprint.json"

PHRASES = [
    "Hey Jarvis, open YouTube and play something good.",
    "Jarvis, what's on my calendar for tomorrow morning?",
    "Close everything I'm not using and check my battery.",
    "Send a message to the family group saying I'll be late.",
    "The quick brown fox jumps over the lazy dog, twice.",
]


async def record(capture) -> object:
    audio = await capture.record_until_silence(max_duration_seconds=10)
    return audio if audio is not None and len(audio) else None


async def v1_main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Enroll your voice for JARVIS's voice lock.")
    parser.add_argument("--forget", action="store_true", help="delete the voiceprint (lock off)")
    args = parser.parse_args(argv)

    verifier = SpeakerVerifier(STORE)
    if args.forget:
        verifier.forget()
        print("Voiceprint deleted. The voice lock is off.")
        return 0
    if not SpeakerVerifier.available():
        print("speechbrain is not installed: pip install speechbrain==1.1.1")
        return 1

    from ..audio.capture import AudioCapture

    print("Loading the speaker model (first time downloads ~85 MB)...")
    await asyncio.to_thread(verifier.warm)
    capture = AudioCapture()

    print("\nRead each line aloud in your normal voice, at your normal distance.")
    print("Recording starts when you speak and stops when you pause.\n")
    phrases = []
    for i, line in enumerate(PHRASES, 1):
        while True:
            input(f"[{i}/{len(PHRASES)}] Press Enter, then say:\n    \"{line}\"\n")
            audio = await record(capture)
            seconds = 0 if audio is None else len(audio) / SAMPLE_RATE
            if seconds >= MIN_SECONDS:
                print(f"    got {seconds:.1f} s\n")
                phrases.append(audio)
                break
            print("    didn't catch that - try again.\n")

    threshold = await asyncio.to_thread(verifier.enroll, phrases)
    print(f"Voiceprint saved to {STORE} (threshold {threshold}).")

    input("\nTest: press Enter and say anything to JARVIS.\n")
    audio = await record(capture)
    if audio is None:
        print("Nothing heard; skipping the test. The lock is set up.")
        return 0
    verdict = await asyncio.to_thread(verifier.verify, audio)
    if verdict.accepted:
        print(f"Recognised you (score {verdict.score} >= {verdict.threshold}). The lock is on.")
    else:
        print(
            f"Did NOT recognise that (score {verdict.score} < {verdict.threshold}). "
            "Re-run enrollment somewhere quieter, nearer the mic."
        )
    return 0


def forget_all(ask=input) -> int:
    """Delete the v1 and v2 profiles and models; recordings only on a yes."""
    from . import calibrate, stack

    SpeakerVerifier(STORE).forget()
    for path in (stack.models_dir() / "lock_v2.bin",):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    print("Voice profile deleted. The voice lock is off.")
    if ask("Also delete your enrollment recordings on D:? [y/N] ").strip().lower().startswith("y"):
        print(f"Deleted {calibrate.forget_recordings()} recordings.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Enroll your voice for JARVIS's voice lock.")
    parser.add_argument("--forget", action="store_true", help="delete the voice profile (lock off)")
    parser.add_argument("--v1", action="store_true", help="the original single-voiceprint enrollment")
    parser.add_argument("--rebuild", action="store_true", help="rebuild v2 from the saved recordings")
    parser.add_argument("--state", choices=("fatigued", "congested", "strained"),
                        help="record one acted vocal state and rebuild")
    args = parser.parse_args(argv)
    if args.forget:
        return forget_all()
    if args.v1:
        return asyncio.run(v1_main([]))
    from . import calibrate

    if args.rebuild:
        return calibrate.main(["--rebuild"])
    if args.state:
        return calibrate.main(["--state", args.state])
    return calibrate.main(["--only", "voice,singing,build"])


if __name__ == "__main__":
    sys.exit(main())
