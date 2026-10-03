"""The voice lock and the double clap.

Gautam's rules, chosen 2026-10-04: two claps (or "hey Jarvis") open the
island; only his voice gets anything done - a stranger's command is ignored
entirely, not answered, not run. These tests use the real VoiceLoop, wake
matcher, router and clap detector; only the microphone, the speaker model
and the island hub are faked.
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.voice.clap import FRAME, SAMPLE_RATE, ClapDetector
from jarvis.voice.speaker import SpeakerVerifier, cosine, suggested_threshold
from test_voice_loop import build

GAUTAM = [1.0, 0.0, 0.0]
STRANGER = [0.0, 1.0, 0.0]


class Tagged(np.ndarray):
    """Audio that carries whose voice it is, for the fake embedder to read."""


def voice(vector, seconds=1.5):
    samples = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32).view(Tagged)
    samples.who = vector
    return samples


def fake_embedder(audio):
    return getattr(audio, "who", STRANGER)


@pytest.fixture
def verifier(tmp_path):
    v = SpeakerVerifier(tmp_path / "voiceprint.json", embedder=fake_embedder)
    v.enroll([voice([1.0, 0.05 * i, 0.0]) for i in range(4)])
    return v


class Hub:
    def __init__(self):
        self.frames = []

    def publish(self, phase, *, intent="", tier="", spans=None, detail=""):
        self.frames.append((phase.value, intent, detail))


# ---- the verifier ----------------------------------------------------------


def test_enrolled_voice_passes_and_stranger_fails(verifier):
    assert verifier.verify(voice(GAUTAM)).accepted
    verdict = verifier.verify(voice(STRANGER))
    assert not verdict.accepted and verdict.reason == "voice not recognised"


def test_voiceprint_persists(verifier, tmp_path):
    again = SpeakerVerifier(tmp_path / "voiceprint.json", embedder=fake_embedder)
    assert again.enrolled and again.threshold == verifier.threshold
    assert again.verify(voice(GAUTAM)).accepted


def test_too_short_is_refused_not_guessed(verifier):
    assert not verifier.verify(voice(GAUTAM, seconds=0.3)).accepted


def test_enrollment_needs_three_real_phrases(tmp_path):
    v = SpeakerVerifier(tmp_path / "vp.json", embedder=fake_embedder)
    with pytest.raises(ValueError):
        v.enroll([voice(GAUTAM), voice(GAUTAM, seconds=0.2), voice(GAUTAM, seconds=0.2)])


def test_threshold_never_drops_below_the_floor():
    sloppy = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert suggested_threshold(sloppy) == 0.40
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)


def test_no_voiceprint_means_no_lock(tmp_path):
    v = SpeakerVerifier(tmp_path / "none.json", embedder=fake_embedder)
    assert not v.enrolled
    assert v.verify(voice(STRANGER)).accepted


def test_forget_removes_the_lock(verifier, tmp_path):
    verifier.forget()
    assert not (tmp_path / "voiceprint.json").exists()
    assert not verifier.enrolled


# ---- the lock inside the voice loop ----------------------------------------


@pytest.mark.asyncio
async def test_strangers_command_is_ignored_entirely(verifier):
    ran = []
    loop = build(on_command=lambda r: ran.append(r) or "done")
    loop.speaker, loop.telemetry = verifier, Hub()
    loop.transcriber.texts = ["open chrome"]

    turn = await loop.handle_utterance(voice(STRANGER), require_wake=False)

    assert ran == []  # nothing executed
    assert turn.reply is None  # nothing said back
    assert turn.error == "speaker_rejected"
    assert loop.speaker_rejections == 1
    assert ("IDLE", "locked", "Voice not recognised") in loop.telemetry.frames


@pytest.mark.asyncio
async def test_owners_command_runs_and_pops_verified(verifier):
    loop = build(on_command=lambda r: "done")
    loop.speaker, loop.telemetry = verifier, Hub()
    loop.transcriber.texts = ["open chrome"]

    turn = await loop.handle_utterance(voice(GAUTAM), require_wake=False)

    assert turn.ok and turn.error is None
    assert any(intent == "verified" for _, intent, _ in loop.telemetry.frames)


@pytest.mark.asyncio
async def test_broken_model_keeps_the_lock_closed(verifier):
    def explode(_audio):
        raise RuntimeError("model gone")

    verifier._embedder = explode
    loop = build(on_command=lambda r: "done")
    loop.speaker = verifier
    loop.transcriber.texts = ["open chrome"]

    turn = await loop.handle_utterance(voice(GAUTAM), require_wake=False)
    assert turn.error == "speaker_rejected"


@pytest.mark.asyncio
async def test_wake_word_pops_the_island():
    loop = build(wake_text="hey jarvis open chrome", on_command=lambda r: "done")
    loop.telemetry = Hub()
    await loop.handle_utterance(voice(GAUTAM))
    assert ("PERCEIVE", "wake", "Listening") in loop.telemetry.frames


@pytest.mark.asyncio
async def test_double_clap_skips_the_wake_word_once():
    loop = build(on_command=lambda r: "done")
    loop.telemetry = Hub()
    loop.transcriber.texts = ["open chrome", "open chrome"]

    loop.arm()
    assert loop.armed
    assert ("PERCEIVE", "clap", "Listening - say your command") in loop.telemetry.frames
    # Armed: no wake word needed.
    turn = await loop.handle_utterance(voice(GAUTAM))
    assert turn.transcript == "open chrome"
    # Used up: the next one needs the wake word again.
    assert not loop.armed


# ---- the clap detector -----------------------------------------------------

rng = np.random.default_rng(7)


def clap():
    n = int(0.05 * SAMPLE_RATE)
    envelope = np.exp(-np.arange(n) / (0.006 * SAMPLE_RATE))
    return (rng.standard_normal(n) * 0.5 * envelope).astype(np.float32)


def quiet(seconds):
    return (rng.standard_normal(int(seconds * SAMPLE_RATE)) * 0.002).astype(np.float32)


def speech(seconds):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.2 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def fires(*parts):
    signal = np.concatenate(parts)
    detector = ClapDetector()
    return sum(
        detector.feed(signal[i : i + FRAME]) for i in range(0, len(signal) - FRAME + 1, FRAME)
    )


def test_two_claps_fire_once():
    assert fires(quiet(1), clap(), quiet(0.3), clap(), quiet(1.5)) == 1


def test_one_clap_does_nothing():
    assert fires(quiet(1), clap(), quiet(2)) == 0


def test_three_claps_are_applause_not_a_signal():
    assert fires(quiet(1), clap(), quiet(0.25), clap(), quiet(0.25), clap(), quiet(2)) == 0


def test_claps_too_far_apart_do_nothing():
    assert fires(quiet(1), clap(), quiet(1.5), clap(), quiet(2)) == 0


def test_talking_is_not_clapping():
    assert fires(quiet(1), speech(3), quiet(1)) == 0


def test_two_separate_double_claps_fire_twice():
    assert fires(
        quiet(1), clap(), quiet(0.3), clap(), quiet(2.5), clap(), quiet(0.3), clap(), quiet(1.5)
    ) == 2


# ---- startup bugs found on the first real run (2026-10-04) ----------------


def test_windows_key_is_understood_by_the_hotkey_library():
    """Calibration offered 'windows + G'; pynput only knows <cmd>."""
    from pynput import keyboard

    from jarvis.hotkey.pushtotalk import PushToTalkHotkey, to_pynput_hotkey

    assert to_pynput_hotkey("windows + G") == "<cmd>+g"
    keyboard.HotKey.parse(to_pynput_hotkey("windows + G"))
    # main.py prints this attribute at startup; it was once `.hotkey` and
    # crashed every launch.
    assert PushToTalkHotkey("windows + G").hotkey_combo == "<cmd>+g"


def test_clap_listener_stop_waits_for_its_thread():
    import threading

    from jarvis.voice.clap import ClapListener

    listener = ClapListener(lambda: None)
    done = threading.Event()
    listener._thread = threading.Thread(target=done.wait, daemon=True)
    listener._thread.start()
    done.set()
    listener.stop(timeout=1.0)
    assert not listener._thread.is_alive()
