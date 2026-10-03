"""The face fallback for the voice lock.

Gautam's rules, chosen 2026-10-04: when JARVIS does not recognise his voice,
it looks for his face instead - enrolled once, checked on the camera for a
few seconds - and the face must turn a little while it is checked, so a
still photo of him is not enough. These tests use the real FaceVerifier,
VoiceLoop and SpeakerVerifier; only the camera, the face model, the speaker
model and the island hub are faked.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from jarvis.perception.face import FaceObservation, FaceVerifier, suggested_threshold
from jarvis.voice.speaker import SpeakerVerifier
from test_voice_lock import GAUTAM as GAUTAM_VOICE
from test_voice_lock import STRANGER as STRANGER_VOICE
from test_voice_lock import Hub, fake_embedder, voice
from test_voice_loop import build

GAUTAM = [1.0, 0.0, 0.0]
STRANGER = [0.0, 1.0, 0.0]


def face(who, turn=0.0, tilt_degrees=0.0):
    """A face seen by the camera. `turn` is how far the nose sits off the
    centre line, in eye-widths; `tilt_degrees` rolls the whole face in the
    image plane, as a photo held at an angle would."""
    points = [(-30.0, 0.0), (30.0, 0.0), (turn * 60.0, 30.0), (-20.0, 55.0), (20.0, 55.0)]
    a = math.radians(tilt_degrees)
    rolled = [
        (200 + x * math.cos(a) - y * math.sin(a), 150 + x * math.sin(a) + y * math.cos(a))
        for x, y in points
    ]
    return SimpleNamespace(obs=FaceObservation(embedding=list(who), landmarks=rolled))


EMPTY = SimpleNamespace(obs=None)


class FakeCamera:
    """cv2.VideoCapture's three methods, over a fixed list of frames."""

    def __init__(self, frames, opens=True):
        self.frames = list(frames)
        self.opens = opens
        self.released = False

    def isOpened(self):
        return self.opens

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class Cameras:
    """A camera factory that remembers every camera it opened."""

    def __init__(self, *frames, opens=True):
        self.frames = frames
        self.opens = opens
        self.opened = []

    def __call__(self):
        camera = FakeCamera(self.frames, self.opens)
        self.opened.append(camera)
        return camera


def make_verifier(tmp_path, cameras):
    v = FaceVerifier(
        tmp_path / "faceprint.json",
        analyzer=lambda frame: frame.obs,
        camera=cameras,
        seconds=0.3,
    )
    v.enroll([face([1.0, 0.05 * i, 0.0], turn=0.02 * i).obs for i in range(6)])
    return v


# A real head turn: a steady sweep, a few frames at each angle.
TURNING = [face(GAUTAM, 0.03 * i) for i in range(12)]


# ---- the verifier ----------------------------------------------------------


def test_owner_who_turns_their_head_is_recognised(tmp_path):
    cameras = Cameras(*TURNING)
    verdict = make_verifier(tmp_path, cameras).check()
    assert verdict.accepted, verdict.reason
    assert cameras.opened[-1].released


def test_still_photo_of_the_owner_is_refused(tmp_path):
    cameras = Cameras(*[face(GAUTAM, 0.05)] * 12)
    verdict = make_verifier(tmp_path, cameras).check()
    assert not verdict.accepted
    assert verdict.reason == "face did not move"


def test_one_jittery_frame_is_not_a_head_turn(tmp_path):
    """Measured on the real camera 2026-10-04: a still face's landmarks
    jump by up to 0.13 eye-widths in a single frame. One such jump in a
    still photo must not count as the head turning."""
    still = [face(GAUTAM, 0.05)] * 6
    frames = still + [face(GAUTAM, 0.25)] + still
    assert not make_verifier(tmp_path, Cameras(*frames)).check().accepted


def test_photo_rotated_in_the_hand_is_still_a_still_photo(tmp_path):
    """Rolling a photo changes where the points are, not the head's turn."""
    cameras = Cameras(*[face(GAUTAM, 0.05, tilt) for tilt in (0, 10, 20, 30, -15)])
    assert not make_verifier(tmp_path, cameras).check().accepted


def test_stranger_turning_their_head_is_refused(tmp_path):
    cameras = Cameras(*[face(STRANGER, t) for t in (0.0, 0.1, 0.2, 0.3)])
    verdict = make_verifier(tmp_path, cameras).check()
    assert not verdict.accepted and verdict.reason == "face not recognised"


def test_movement_must_come_from_the_owners_face(tmp_path):
    """A still photo of Gautam plus a stranger moving behind it is not him."""
    frames = []
    for t in (0.0, 0.1, 0.2, 0.3):
        frames += [face(GAUTAM, 0.05), face(STRANGER, t)]
    assert not make_verifier(tmp_path, Cameras(*frames)).check().accepted


def test_nobody_in_view(tmp_path):
    cameras = Cameras(EMPTY, EMPTY, EMPTY)
    verdict = make_verifier(tmp_path, cameras).check()
    assert not verdict.accepted and verdict.reason == "no face seen"
    assert cameras.opened[-1].released


def test_camera_that_will_not_open_keeps_the_lock_closed(tmp_path):
    cameras = Cameras(opens=False)
    verdict = make_verifier(tmp_path, cameras).check()
    assert not verdict.accepted and verdict.reason == "camera unavailable"
    assert cameras.opened[-1].released


def test_faceprint_persists_as_numbers_only(tmp_path):
    make_verifier(tmp_path, Cameras())
    stored = json.loads((tmp_path / "faceprint.json").read_text())
    assert set(stored) == {"model", "threshold", "samples", "faceprint"}
    assert all(isinstance(v, float) for v in stored["faceprint"])

    again = FaceVerifier(tmp_path / "faceprint.json", analyzer=lambda f: f.obs, camera=Cameras(*TURNING), seconds=0.3)
    assert again.enrolled
    assert again.check().accepted


def test_enrollment_needs_five_faces(tmp_path):
    v = FaceVerifier(tmp_path / "fp.json", analyzer=lambda f: f.obs, camera=Cameras())
    with pytest.raises(ValueError):
        v.enroll([face(GAUTAM).obs] * 4)


def test_threshold_stays_between_floor_and_cap():
    sloppy = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]]
    assert suggested_threshold(sloppy) == 0.363
    identical = [[1, 0, 0]] * 5
    assert suggested_threshold(identical) == 0.5


def test_not_enrolled_means_no_face_fallback(tmp_path):
    cameras = Cameras(*TURNING)
    v = FaceVerifier(tmp_path / "none.json", analyzer=lambda f: f.obs, camera=cameras)
    assert not v.enrolled
    assert not v.check().accepted
    assert cameras.opened == []


def test_forget_removes_the_faceprint(tmp_path):
    v = make_verifier(tmp_path, Cameras())
    v.forget()
    assert not (tmp_path / "faceprint.json").exists()
    assert not v.enrolled


# ---- the fallback inside the voice loop ------------------------------------


@pytest.fixture
def speaker(tmp_path):
    v = SpeakerVerifier(tmp_path / "voiceprint.json", embedder=fake_embedder)
    v.enroll([voice([1.0, 0.05 * i, 0.0]) for i in range(4)])
    return v


def locked_loop(speaker, face_verifier, ran):
    loop = build(on_command=lambda r: ran.append(r) or "done")
    loop.speaker, loop.face, loop.telemetry = speaker, face_verifier, Hub()
    loop.transcriber.texts = ["open chrome"]
    return loop


@pytest.mark.asyncio
async def test_unrecognised_voice_with_owners_face_runs_the_command(speaker, tmp_path):
    ran = []
    loop = locked_loop(speaker, make_verifier(tmp_path, Cameras(*TURNING)), ran)

    turn = await loop.handle_utterance(voice(STRANGER_VOICE), require_wake=False)

    assert turn.ok and turn.error is None
    assert len(ran) == 1
    intents = [intent for _, intent, _ in loop.telemetry.frames]
    assert intents.index("face") < intents.index("verified")
    assert ("PERCEIVE", "verified", "Face verified") in loop.telemetry.frames
    assert loop.speaker_rejections == 0


@pytest.mark.asyncio
async def test_unrecognised_voice_and_face_is_ignored_entirely(speaker, tmp_path):
    ran = []
    faces = make_verifier(tmp_path, Cameras(*[face(STRANGER, t) for t in (0.0, 0.2, 0.4)]))
    loop = locked_loop(speaker, faces, ran)

    turn = await loop.handle_utterance(voice(STRANGER_VOICE), require_wake=False)

    assert ran == [] and turn.reply is None
    assert turn.error == "speaker_rejected"
    assert loop.speaker_rejections == 1
    assert ("IDLE", "locked", "Voice and face not recognised") in loop.telemetry.frames


@pytest.mark.asyncio
async def test_recognised_voice_never_turns_the_camera_on(speaker, tmp_path):
    cameras = Cameras(*TURNING)
    loop = locked_loop(speaker, make_verifier(tmp_path, cameras), [])

    turn = await loop.handle_utterance(voice(GAUTAM_VOICE), require_wake=False)

    assert turn.ok
    assert cameras.opened == []


@pytest.mark.asyncio
async def test_without_a_faceprint_the_voice_lock_behaves_as_before(speaker, tmp_path):
    cameras = Cameras(*TURNING)
    no_face = FaceVerifier(tmp_path / "none.json", analyzer=lambda f: f.obs, camera=cameras)
    ran = []
    loop = locked_loop(speaker, no_face, ran)

    turn = await loop.handle_utterance(voice(STRANGER_VOICE), require_wake=False)

    assert ran == [] and turn.error == "speaker_rejected"
    assert ("IDLE", "locked", "Voice not recognised") in loop.telemetry.frames
    assert cameras.opened == []


@pytest.mark.asyncio
async def test_broken_voice_model_falls_back_to_the_face(speaker, tmp_path):
    def explode(_audio):
        raise RuntimeError("model gone")

    speaker._embedder = explode
    ran = []
    loop = locked_loop(speaker, make_verifier(tmp_path, Cameras(*TURNING)), ran)

    turn = await loop.handle_utterance(voice(GAUTAM_VOICE), require_wake=False)
    assert turn.ok and len(ran) == 1


@pytest.mark.asyncio
async def test_broken_face_check_keeps_the_lock_closed(speaker, tmp_path):
    faces = make_verifier(tmp_path, Cameras(*TURNING))

    def explode(_frame):
        raise RuntimeError("face model gone")

    faces._analyzer = explode
    ran = []
    loop = locked_loop(speaker, faces, ran)

    turn = await loop.handle_utterance(voice(STRANGER_VOICE), require_wake=False)
    assert ran == [] and turn.error == "speaker_rejected"


# ---- wiring ----------------------------------------------------------------


def test_face_lock_switch_turns_the_fallback_off(monkeypatch):
    from jarvis.main import JARVIS

    monkeypatch.setenv("JARVIS_FACE_LOCK", "0")
    assert JARVIS._build_face_lock(SimpleNamespace(logger=None)) is None


# ---- enrollment ------------------------------------------------------------


def test_enrollment_keeps_only_faces_and_releases_the_camera(tmp_path, monkeypatch):
    from jarvis.perception import face_enroll

    monkeypatch.setattr(face_enroll, "SPACING", 0.0)
    cameras = Cameras(EMPTY, *TURNING, EMPTY, *TURNING)
    v = FaceVerifier(tmp_path / "fp.json", analyzer=lambda f: f.obs, camera=cameras)

    views = face_enroll.collect(v, seconds=0.3, want=6)

    assert len(views) == 6
    assert all(isinstance(o, FaceObservation) for o in views)
    assert cameras.opened[-1].released
