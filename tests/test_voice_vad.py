"""VAD: the cheap gate that stops transcription being spent on silence."""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.voice.vad import (
    FRAME_MS,
    FRAME_SAMPLES,
    SegmentEvent,
    SpeechSegmenter,
    StreamingVAD,
    VadBackend,
    VadConfig,
)

SILENCE = np.zeros(FRAME_SAMPLES, dtype=np.float32)
SPEECH = (np.random.default_rng(7).random(FRAME_SAMPLES).astype(np.float32) - 0.5) * 0.8


class FakeSilero:
    """Returns whatever the test says the model would say."""

    def __init__(self, *probabilities):
        self.queue = list(probabilities)
        self.resets = 0
        self.last = 0.0

    def process_samples(self, samples):
        if self.queue:
            self.last = self.queue.pop(0)
        return self.last

    def reset(self):
        self.resets += 1


def energy_vad(**kwargs):
    config = VadConfig(noise_floor=0.001, energy_margin=3.0, **kwargs)
    return StreamingVAD(config, backend=VadBackend.ENERGY)


# ---- backends ---------------------------------------------------------------


def test_energy_backend_separates_speech_from_silence():
    vad = energy_vad()
    assert vad.backend is VadBackend.ENERGY
    assert vad.is_speech(SPEECH) is True
    assert vad.is_speech(SILENCE) is False


def test_energy_backend_respects_a_loud_room():
    """A high measured floor should stop the fan counting as speech."""
    quiet_room = StreamingVAD(VadConfig(noise_floor=0.0005), backend=VadBackend.ENERGY)
    loud_room = StreamingVAD(VadConfig(noise_floor=0.5), backend=VadBackend.ENERGY)
    hum = SPEECH * 0.05
    assert quiet_room.is_speech(hum) is True
    assert loud_room.is_speech(hum) is False


def test_injected_silero_backend_is_used():
    vad = StreamingVAD(VadConfig(speech_threshold=0.5), detector=FakeSilero(0.9, 0.1))
    assert vad.backend is VadBackend.SILERO
    assert vad.is_speech(SILENCE) is True
    assert vad.is_speech(SILENCE) is False


def test_silero_failure_falls_back_rather_than_crashing():
    class Broken:
        def process_samples(self, samples):
            raise RuntimeError("model unloaded")

    vad = StreamingVAD(VadConfig(noise_floor=0.001), detector=Broken())
    assert vad.is_speech(SPEECH) is True  # answered by the energy fallback
    assert vad.backend is VadBackend.ENERGY


def test_reset_clears_counters_and_the_model():
    detector = FakeSilero(0.9)
    vad = StreamingVAD(VadConfig(), detector=detector)
    vad.is_speech(SILENCE)
    vad.reset()
    assert vad.stats()["frames"] == 0 and detector.resets == 1


def test_stats_report_the_real_backend_and_frame_size():
    stats = energy_vad().stats()
    assert stats["backend"] == "energy"
    assert stats["frame_ms"] == pytest.approx(32.0, abs=0.01)
    assert FRAME_SAMPLES == 512


# ---- segmentation -----------------------------------------------------------


def feed_all(segmenter, frames):
    return [segmenter.feed(frame) for frame in frames]


def test_speech_start_needs_more_than_one_frame():
    """One frame is a click or a door; two is a person."""
    segmenter = SpeechSegmenter(energy_vad(trigger_frames=2))
    assert segmenter.feed(SPEECH) is SegmentEvent.NONE
    assert segmenter.feed(SPEECH) is SegmentEvent.SPEECH_START


def test_trailing_silence_ends_the_utterance():
    config = VadConfig(noise_floor=0.001, energy_margin=3.0, silence_ms=96, trigger_frames=1)
    segmenter = SpeechSegmenter(StreamingVAD(config, backend=VadBackend.ENERGY), config)
    assert segmenter.feed(SPEECH) is SegmentEvent.SPEECH_START
    events = feed_all(segmenter, [SILENCE] * 3)
    assert events[-1] is SegmentEvent.SPEECH_END


def test_silence_before_speech_times_out_instead_of_recording_the_room():
    config = VadConfig(noise_floor=0.001, start_timeout_ms=96, trigger_frames=1)
    segmenter = SpeechSegmenter(StreamingVAD(config, backend=VadBackend.ENERGY), config)
    events = feed_all(segmenter, [SILENCE] * 4)
    assert SegmentEvent.TIMEOUT in events
    assert SegmentEvent.SPEECH_START not in events


def test_a_pause_mid_sentence_does_not_end_it():
    config = VadConfig(noise_floor=0.001, silence_ms=320, trigger_frames=1)
    segmenter = SpeechSegmenter(StreamingVAD(config, backend=VadBackend.ENERGY), config)
    segmenter.feed(SPEECH)
    assert all(e is SegmentEvent.NONE for e in feed_all(segmenter, [SILENCE] * 5))
    assert segmenter.feed(SPEECH) is SegmentEvent.NONE
    assert segmenter.state.speaking is True


def test_a_very_long_utterance_is_cut_off():
    config = VadConfig(noise_floor=0.001, max_utterance_ms=96, trigger_frames=1)
    segmenter = SpeechSegmenter(StreamingVAD(config, backend=VadBackend.ENERGY), config)
    events = feed_all(segmenter, [SPEECH] * 5)
    assert SegmentEvent.SPEECH_END in events


def test_reset_returns_the_segmenter_to_the_start():
    segmenter = SpeechSegmenter(energy_vad(trigger_frames=1))
    segmenter.feed(SPEECH)
    segmenter.reset()
    assert segmenter.state.speaking is False and segmenter.state.elapsed_ms == 0.0


def test_segmenter_accepts_plain_lists_not_just_arrays():
    segmenter = SpeechSegmenter(energy_vad(trigger_frames=1))
    assert segmenter.feed(list(SPEECH)) is SegmentEvent.SPEECH_START
