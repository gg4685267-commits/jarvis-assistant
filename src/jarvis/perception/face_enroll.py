"""Record Gautam's faceprint: `python -m jarvis.perception.face_enroll`.

The camera turns on for a few seconds while he looks at it and turns his
head slowly left and right; a dozen views, spaced apart, become the
faceprint. Then one live check, exactly as the voice-lock fallback will run
it, so he sees straight away whether it knows him. `--forget` deletes the
faceprint (fallback off). Only numbers are saved, never a photo.

Views are taken from different angles on purpose: a faceprint built from
one frozen pose learns that pose, not the face.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

from .face import MIN_SAMPLES, FaceObservation, FaceVerifier, download_models

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORE = PROJECT_ROOT / "data" / "faceprint.json"

SAMPLES = 12
SECONDS = 8.0
#: Seconds between kept views, so they are not twelve copies of one pose.
SPACING = 0.35


def collect(verifier: FaceVerifier, seconds: float = SECONDS, want: int = SAMPLES) -> List[FaceObservation]:
    kept: List[FaceObservation] = []
    last = 0.0
    frames = verifier.frames(seconds)
    try:
        for frame in frames:
            now = time.monotonic()
            if now - last < SPACING:
                continue
            observation = verifier.analyze(frame)
            if observation is None:
                continue
            kept.append(observation)
            last = now
            print(f"    {len(kept)}/{want}", end="\r", flush=True)
            if len(kept) >= want:
                break
    finally:
        frames.close()
    print()
    return kept


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Enroll your face for JARVIS's voice-lock fallback.")
    parser.add_argument("--forget", action="store_true", help="delete the faceprint (fallback off)")
    args = parser.parse_args(argv)

    verifier = FaceVerifier(STORE)
    if args.forget:
        verifier.forget()
        print("Faceprint deleted. The face fallback is off.")
        return 0
    if not FaceVerifier.available():
        print("This OpenCV has no face models (needs cv2.FaceDetectorYN): pip install opencv-python")
        return 1

    if not verifier.models_present:
        print("First time: downloading the face models (~37 MB)...")
        download_models(verifier.model_dir)
    verifier.warm()

    print("\nSit where you normally sit, facing the camera, in your usual light.")
    input("Press Enter, then slowly turn your head a little left and right...\n")
    try:
        views = collect(verifier)
    except OSError as e:
        print(f"Could not use the camera ({e}). Close any app using it and try again.")
        return 1
    if len(views) < MIN_SAMPLES:
        print(
            f"Only saw your face {len(views)} times (need {MIN_SAMPLES}). "
            "Face the camera with more light on your face, and try again."
        )
        return 1

    threshold = verifier.enroll(views)
    print(f"Faceprint saved to {STORE} ({len(views)} views, threshold {threshold}). No photos were kept.")

    input("\nTest: press Enter, look at the camera and turn your head left and right.\n")
    verdict = verifier.check()
    if verdict.accepted:
        print(f"Recognised you (score {verdict.score} >= {verdict.threshold}). The face fallback is on.")
    else:
        print(
            f"Did NOT pass ({verdict.reason}; best score {verdict.score}, threshold {verdict.threshold}). "
            "If it said 'face did not move', turn your head a bit more; otherwise re-enroll in better light."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
