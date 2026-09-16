"""Real devices, real numbers.

Every voice latency figure in NEXT.md so far was measured with the hardware
edges faked: `barge-in 0.65 ms p50` is the pipeline's own overhead between
"stop was called" and "the stop flag was seen", with no sound card in the
path. That number is real but it is not the number a person hears.

These tests drive the actual speaker and the actual microphone and are
marked `hardware`, so they stay out of the unattended suite
(`addopts = -m 'not hardware and not browser'`). Run them deliberately:

    $env:PYTHONPATH="src"; python -m pytest tests -m hardware -q -s

They assert only what is genuinely invariant - that playback starts, that
stop actually stops, that opening the microphone works - and *print* the
timings rather than asserting thresholds, because an assertion on a
wall-clock audio measurement on a laptop with no realtime guarantees is a
flaky test pretending to be a standard.
"""

from __future__ import annotations

import math
import statistics
import struct
import time
import wave
from io import BytesIO

import pytest

from jarvis.voice.player import AudioPlayer

pytestmark = pytest.mark.hardware

SAMPLE_RATE = 24000


def tone(seconds: float = 3.0, hz: float = 220.0, volume: float = 0.15) -> bytes:
    """A quiet WAV tone, as bytes, in the shape `AudioPlayer.play` expects."""
    frames = int(SAMPLE_RATE * seconds)
    buffer = BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(
            b"".join(
                struct.pack(
                    "<h",
                    int(volume * 32767 * math.sin(2 * math.pi * hz * i / SAMPLE_RATE)),
                )
                for i in range(frames)
            )
        )
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_real_barge_in_latency_on_the_sound_card():
    """How long between `stop()` and the speaker actually going quiet.

    The faked figure is 0.65 ms p50. This adds what the fake could not: the
    output stream abort inside PortAudio, plus whatever the device buffer
    was already committed to playing.
    """
    if not AudioPlayer.available():  # pragma: no cover - no speaker
        pytest.skip("no audio output device")

    import asyncio

    samples = []
    for _ in range(10):
        player = AudioPlayer()
        playing = asyncio.create_task(player.play(tone()))

        # Let the stream genuinely start before interrupting it.
        for _ in range(200):
            if player.is_playing:
                break
            await asyncio.sleep(0.005)
        assert player.is_playing, "playback never started on real hardware"

        await asyncio.sleep(0.15)

        started = time.perf_counter()
        player.stop()
        elapsed = (time.perf_counter() - started) * 1000.0
        samples.append(elapsed)

        await playing
        assert not player.is_playing

    samples.sort()
    print(
        f"\nreal barge-in (stop -> returned): "
        f"p50 {statistics.median(samples):.3f} ms  "
        f"p95 {samples[int(len(samples) * 0.95)]:.3f} ms  "
        f"max {samples[-1]:.3f} ms  n={len(samples)}"
    )


@pytest.mark.asyncio
async def test_real_microphone_opens_and_reports_within_its_timeout():
    """Opening the real capture stream, and what that costs.

    Asserts the timeout is honoured rather than asserting speech was heard:
    a test that needs someone to talk into the microphone cannot be run
    unattended, and one that asserts silence fails whenever a door closes.
    """
    from jarvis.voice.runtime import SoundDeviceMicrophone

    mic = SoundDeviceMicrophone.build()
    if mic is None:  # pragma: no cover - no microphone
        pytest.skip("no microphone")

    started = time.perf_counter()
    heard = await mic.wait_for_speech(timeout_seconds=2.0)
    elapsed = time.perf_counter() - started

    assert isinstance(heard, bool)
    assert elapsed < 4.0, f"a 2s listen took {elapsed:.2f}s to return"
    print(
        f"\nreal microphone listen: returned {heard!r} after {elapsed * 1000:.1f} ms "
        f"(2000 ms requested)"
    )


def test_the_speaker_and_microphone_are_both_really_present():
    """Names the devices, so a measurement can be attributed to hardware."""
    import sounddevice as sd

    devices = sd.query_devices()
    inputs = [d for d in devices if d["max_input_channels"] > 0]
    outputs = [d for d in devices if d["max_output_channels"] > 0]

    assert inputs, "no input device"
    assert outputs, "no output device"
    print(
        f"\ninput:  {sd.query_devices(kind='input')['name']}"
        f"\noutput: {sd.query_devices(kind='output')['name']}"
    )
