"""Is this Gautam's face? The fallback when the voice lock does not know him.

Chosen by Gautam on 2026-10-04: when his voice is not recognised (a cold, a
noisy room, a clip too short), JARVIS turns the camera on for a few seconds
and looks for his face instead. Enrolled once with
`python -m jarvis.perception.face_enroll`; only numbers are stored
(`data/faceprint.json`), never a photo.

Models: OpenCV's YuNet detector and SFace recogniser (OpenCV Zoo, ~37 MB,
downloaded once into `data/models/face`, offline after that). OpenCV is
already installed, so nothing new is pip-installed. SFace turns an aligned
face into 128 numbers; a match is their cosine similarity to the faceprint.

Liveness, also his choice: the face must turn left and right while it is checked.
"Turn" is where the nose sits along the line between the eyes, measured in
eye-widths - a still photo keeps it fixed even when the photo is tilted,
moved or rotated in the hand, while a real head turning changes it. A video
of him turning his head would still pass: this keeps other people and
photos out, it is not a password.

The camera is opened only for enrollment and for a fallback check, and is
always released afterwards. A camera that will not open, or a model that
fails, keeps the lock closed.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple

from ..voice.speaker import cosine, mean_vector

logger = logging.getLogger("jarvis.perception.face")

MODEL_NAME = "opencv-sface-2021dec"
DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"
MODEL_URLS = {
    DETECTOR_FILE: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    + DETECTOR_FILE,
    RECOGNIZER_FILE: "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
    + RECOGNIZER_FILE,
}

#: OpenCV's published SFace cosine threshold (99.4 % on LFW). The fitted
#: threshold never drops below it.
DEFAULT_THRESHOLD = 0.363

#: ...and never rises above this: enrollment happens in one sitting, in one
#: light, so his own samples agree more than he will with himself next week.
MAX_THRESHOLD = 0.50

#: How far the face must turn, in eye-widths, across the matching frames,
#: after smoothing. Measured on this laptop's camera (2026-10-04): a still
#: face moves ~0.02 frame to frame but single frames jump by up to 0.13, so
#: the turn is smoothed first. Turning the head ~20 degrees moves it ~0.13.
MIN_TURN = 0.15

#: Turns are smoothed with a running median over this many matching frames,
#: so one jittery frame cannot pass for a head turn. It is also the fewest
#: matching frames a check can pass on (~0.3 s of camera).
SMOOTHING = 5

#: Faces needed to enroll.
MIN_SAMPLES = 5

#: How long a fallback check keeps the camera on, at most.
CHECK_SECONDS = 4.0

Point = Tuple[float, float]


@dataclass
class FaceObservation:
    """One face in one frame: its 128 numbers and YuNet's five landmarks
    (right eye, left eye, nose tip, right and left mouth corners)."""

    embedding: List[float]
    landmarks: Sequence[Point]

    @property
    def turn(self) -> float:
        """Nose offset along the eye line, in eye-widths. Unchanged by moving,
        scaling or rolling the face in the image; changed by turning it."""
        (rx, ry), (lx, ly), (nx, ny) = self.landmarks[:3]
        ex, ey = lx - rx, ly - ry
        width_sq = ex * ex + ey * ey
        if width_sq == 0:
            return 0.0
        mx, my = (rx + lx) / 2, (ry + ly) / 2
        return ((nx - mx) * ex + (ny - my) * ey) / width_sq


@dataclass
class FaceVerdict:
    accepted: bool
    score: float
    threshold: float
    reason: str = ""


def suggested_threshold(
    enrolled: Sequence[Sequence[float]],
    floor: float = DEFAULT_THRESHOLD,
    cap: float = MAX_THRESHOLD,
) -> float:
    """Fitted like the voiceprint's (voice/speaker.py): the weakest
    leave-one-out score of his own samples, minus a margin, kept between
    `floor` and `cap`."""
    if len(enrolled) < 3:
        return floor
    scores = []
    for i, sample in enumerate(enrolled):
        rest = [v for j, v in enumerate(enrolled) if j != i]
        scores.append(cosine(sample, mean_vector(rest)))
    return min(cap, max(floor, round(min(scores) - 0.15, 3)))


def turned(turns: Sequence[float], window: int = SMOOTHING) -> float:
    """How far the head turned: the range of the running median of `turns`."""
    if len(turns) < window:
        return 0.0
    smoothed = [sorted(turns[i : i + window])[window // 2] for i in range(len(turns) - window + 1)]
    return max(smoothed) - min(smoothed)


def download_models(model_dir: Path, progress: Callable[[str], None] = print) -> None:
    """Fetch the two ONNX files once. Downloads to .part, then renames, so an
    interrupted download is never mistaken for a model."""
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, url in MODEL_URLS.items():
        target = model_dir / name
        if target.is_file():
            continue
        progress(f"Downloading {name}...")
        part = target.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        os.replace(part, target)


def open_webcam(index: int = 0) -> Any:
    import cv2

    # DirectShow opens the laptop camera in well under a second on Windows;
    # the default Media Foundation backend can take several.
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(index)
    return camera


class FaceVerifier:
    """Enrollment and the live camera check against one stored faceprint."""

    def __init__(
        self,
        store: Path,
        *,
        model_dir: Optional[Path] = None,
        analyzer: Optional[Callable[[Any], Optional[FaceObservation]]] = None,
        camera: Optional[Callable[[], Any]] = None,
        seconds: float = CHECK_SECONDS,
    ) -> None:
        self.store = store
        self.model_dir = model_dir or store.parent / "models" / "face"
        self._analyzer = analyzer
        self._open_camera = camera or open_webcam
        self.seconds = seconds
        self._lock = threading.Lock()
        self._detector: Any = None
        self._recognizer: Any = None
        self.faceprint: Optional[List[float]] = None
        self.threshold = DEFAULT_THRESHOLD
        self.accepted = 0
        self.rejected = 0
        self.load()

    # ---- model ------------------------------------------------------------

    @staticmethod
    def available() -> bool:
        try:
            import cv2
        except ImportError:
            return False
        return hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")

    @property
    def models_present(self) -> bool:
        return all((self.model_dir / name).is_file() for name in MODEL_URLS)

    def _load_models(self) -> Tuple[Any, Any]:
        if self._detector is None:
            import cv2

            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_dir / DETECTOR_FILE), "", (320, 320), 0.8, 0.3, 50
            )
            self._recognizer = cv2.FaceRecognizerSF.create(
                str(self.model_dir / RECOGNIZER_FILE), ""
            )
        return self._detector, self._recognizer

    def warm(self) -> None:
        """Load the models now, so the first fallback does not pay for it."""
        if self._analyzer is None:
            with self._lock:
                self._load_models()

    def analyze(self, frame: Any) -> Optional[FaceObservation]:
        """The largest face in the frame, or None."""
        if self._analyzer is not None:
            return self._analyzer(frame)
        with self._lock:
            detector, recognizer = self._load_models()
            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)
            if faces is None or len(faces) == 0:
                return None
            row = max(faces, key=lambda f: f[2] * f[3])
            aligned = recognizer.alignCrop(frame, row)
            feature = recognizer.feature(aligned)
        landmarks = [(float(row[4 + 2 * i]), float(row[5 + 2 * i])) for i in range(5)]
        return FaceObservation(embedding=feature.reshape(-1).tolist(), landmarks=landmarks)

    # ---- camera -----------------------------------------------------------

    def frames(self, seconds: float) -> Iterator[Any]:
        """Camera frames for up to `seconds`. Raises OSError when the camera
        will not open. The camera is released when the caller stops."""
        camera = self._open_camera()
        try:
            if camera is None or not camera.isOpened():
                raise OSError("camera unavailable")
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                ok, frame = camera.read()
                if ok and frame is not None:
                    yield frame
                else:
                    time.sleep(0.02)
        finally:
            if camera is not None:
                camera.release()

    # ---- faceprint --------------------------------------------------------

    @property
    def enrolled(self) -> bool:
        return self.faceprint is not None

    def enroll(self, observations: Sequence[FaceObservation]) -> float:
        """Build and save the faceprint. Returns the threshold chosen."""
        if len(observations) < MIN_SAMPLES:
            raise ValueError(f"need at least {MIN_SAMPLES} clear views of the face to enroll")
        vectors = [list(o.embedding) for o in observations]
        self.faceprint = mean_vector(vectors)
        self.threshold = suggested_threshold(vectors)
        self.save(len(vectors))
        return self.threshold

    def check(self) -> FaceVerdict:
        """Look for Gautam's face, turning, for up to `self.seconds`."""
        if self.faceprint is None:
            return FaceVerdict(False, 0.0, self.threshold, "no faceprint enrolled")
        best = 0.0
        seen = 0
        turns: List[float] = []
        frames = self.frames(self.seconds)
        try:
            for frame in frames:
                observation = self.analyze(frame)
                if observation is None:
                    continue
                seen += 1
                score = cosine(observation.embedding, self.faceprint)
                best = max(best, score)
                if score < self.threshold:
                    continue
                # Only his matching frames count toward the turn, so a photo
                # of him beside someone else moving does not add up to him.
                turns.append(observation.turn)
                if turned(turns) >= MIN_TURN:
                    self.accepted += 1
                    return FaceVerdict(True, round(best, 3), self.threshold)
        except OSError as e:
            self.rejected += 1
            return FaceVerdict(False, 0.0, self.threshold, str(e))
        finally:
            frames.close()
        self.rejected += 1
        if not seen:
            reason = "no face seen"
        elif not turns:
            reason = "face not recognised"
        else:
            reason = "face did not move"
        return FaceVerdict(False, round(best, 3), self.threshold, reason)

    def load(self) -> bool:
        if not self.store.is_file():
            return False
        try:
            data = json.loads(self.store.read_text(encoding="utf-8"))
            self.faceprint = [float(v) for v in data["faceprint"]]
            self.threshold = float(data.get("threshold", DEFAULT_THRESHOLD))
            return True
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning(f"faceprint unreadable, face fallback off: {e}")
            self.faceprint = None
            return False

    def save(self, samples: int) -> None:
        payload = {
            "model": MODEL_NAME,
            "threshold": self.threshold,
            "samples": samples,
            "faceprint": [round(v, 6) for v in self.faceprint or []],
        }
        self.store.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self.store)

    def forget(self) -> None:
        self.faceprint = None
        self.threshold = DEFAULT_THRESHOLD
        try:
            self.store.unlink()
        except FileNotFoundError:
            pass

    def stats(self) -> dict:
        return {
            "enrolled": self.enrolled,
            "threshold": self.threshold,
            "accepted": self.accepted,
            "rejected": self.rejected,
        }
