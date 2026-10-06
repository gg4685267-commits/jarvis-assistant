"""Two claps wake JARVIS: a detector that knows a clap from everything else.

A clap is an impulse: energy jumps by an order of magnitude in one 10 ms
frame, is spread across the spectrum (lots above 2 kHz, unlike a voice), and
is gone again within ~60 ms. Speech rises slowly and lasts; a door slam is
low and boomy; music never drops back to the floor. Each test alone is weak;
together they are a good filter, and they cost a 160-point FFT per frame.

The trigger is exactly **two** claps, 0.12-0.8 s apart, with no third close
behind - applause, knocking and a run of keystrokes near the mic are three
or more, and are ignored.

Everything is relative to a running noise floor, so a quiet room and a noisy
one both work without tuning. Pure numpy: the detector takes frames, so the
tests drive it with synthetic audio and the listener drives it with the mic.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

logger = logging.getLogger("jarvis.voice.clap")

SAMPLE_RATE = 16000
FRAME = 160  # 10 ms


@dataclass
class ClapConfig:
    #: Onset must exceed the noise floor by this factor...
    rise_ratio: float = 10.0
    #: ...and this absolute RMS, so a silent room's tiny floor is not a trap.
    min_rms: float = 0.02
    #: Share of the onset frame's energy above 2 kHz. Voices sit well below.
    min_high_share: float = 0.25
    #: Must fall below this fraction of its peak within `max_decay_frames`.
    decay_fraction: float = 0.3
    max_decay_frames: int = 7
    min_gap_s: float = 0.12
    max_gap_s: float = 0.8
    #: Silence after the second clap that confirms it was only two.
    settle_s: float = 0.4
    #: After firing, ignore everything for this long.
    refractory_s: float = 1.5


class ClapDetector:
    """Feed it 10 ms frames; it returns True on the frame that confirms a double clap."""

    def __init__(self, config: Optional[ClapConfig] = None) -> None:
        self.config = config or ClapConfig()
        self.floor = 1e-3
        self.t = 0.0
        self._candidate: Optional[dict] = None
        self._claps: List[float] = []
        self._fire_at: Optional[float] = None
        self._quiet_until = 0.0
        self.claps_heard = 0
        self.doubles = 0
        #: (time, peak RMS) of every clap heard - calibration fits to these.
        self.events: List[Tuple[float, float]] = []

    def _high_share(self, frame: Any) -> float:
        import numpy as np

        spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame)))) ** 2
        total = float(spectrum.sum())
        if total <= 0:
            return 0.0
        # Bin width is SAMPLE_RATE / len(frame) = 100 Hz; 2 kHz is bin 20.
        cut = int(2000 * len(frame) / SAMPLE_RATE)
        return float(spectrum[cut:].sum()) / total

    def feed(self, frame: Any) -> bool:
        import numpy as np

        cfg = self.config
        samples = np.asarray(frame, dtype=np.float32).reshape(-1)
        now = self.t
        self.t += len(samples) / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0

        if now < self._quiet_until:
            self._track_floor(rms)
            return False

        fired = False
        if self._candidate is not None:
            candidate = self._candidate
            candidate["frames"] += 1
            candidate["peak"] = max(candidate["peak"], rms)
            if rms < candidate["peak"] * cfg.decay_fraction:
                self._candidate = None
                fired = self._clap(candidate["at"], candidate["peak"])
            elif candidate["frames"] > cfg.max_decay_frames:
                self._candidate = None  # lasted too long: speech or noise
        elif rms > max(cfg.min_rms, self.floor * cfg.rise_ratio):
            if self._high_share(samples) >= cfg.min_high_share:
                self._candidate = {"at": now, "peak": rms, "frames": 0}
        else:
            self._track_floor(rms)

        if self._fire_at is not None and now >= self._fire_at:
            self._fire_at = None
            if len(self._claps) == 2:
                self._claps.clear()
                self.doubles += 1
                self._quiet_until = now + cfg.refractory_s
                return True
            self._claps.clear()
        return fired

    def _track_floor(self, rms: float) -> None:
        self.floor = max(1e-4, 0.95 * self.floor + 0.05 * rms)

    def _clap(self, at: float, peak: float = 0.0) -> bool:
        cfg = self.config
        self.claps_heard += 1
        self.events.append((at, peak))
        del self.events[:-200]
        self._claps = [c for c in self._claps if at - c <= cfg.max_gap_s] + [at]
        if len(self._claps) == 2 and cfg.min_gap_s <= at - self._claps[0] <= cfg.max_gap_s:
            self._fire_at = at + cfg.settle_s
        elif len(self._claps) > 2:
            self._fire_at = None  # applause, knocking: not a signal
            self._claps.clear()
        return False


class ClapListener:
    """Runs the detector on its own microphone stream, in a thread.

    A separate stream from the command recorder: Windows shares the input
    device, and a clap has to be heard while JARVIS is idle, which is when
    nothing else is listening for anything but speech.
    """

    def __init__(self, on_double_clap: Callable[[], None], config: Optional[ClapConfig] = None) -> None:
        self.on_double_clap = on_double_clap
        self.detector = ClapDetector(config)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None
        self.restarts = 0

    @staticmethod
    def available() -> bool:
        import importlib.util

        return all(importlib.util.find_spec(m) is not None for m in ("numpy", "sounddevice"))

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="clap-listener", daemon=True)
        self._thread.start()
        # Belt and braces: if JARVIS dies before its shutdown runs, still close
        # the stream before PortAudio's exit handler does.
        import atexit

        atexit.register(self.stop)

    def stop(self, timeout: float = 1.0) -> None:
        """Stop and wait for the stream to close.

        Waiting matters: a stream still open when the interpreter exits
        crashes PortAudio's own exit handler (Windows 0xc0000374, heap
        corruption) - seen on the first real run.
        """
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _run(self) -> None:
        """Listen until stopped - and come back after a mic error.

        Seen 2026-10-04 01:29: a driver error ("no driver installed") killed
        this thread for good while the voice loop reconnected. Now it
        retries with backoff (1 s doubling to 30 s), like the voice loop.
        """
        backoff = 1.0
        try:
            while not self._stop.is_set():
                try:
                    self._listen()
                    backoff = 1.0
                except Exception as e:
                    self.error = str(e)
                    self.restarts += 1
                    logger.warning(f"clap listener lost the mic ({e}); retrying in {backoff:.0f} s")
                    if self._stop.wait(backoff):
                        break
                    backoff = min(backoff * 2, 30.0)
        finally:
            self._thread = None

    def _listen(self) -> None:  # pragma: no cover - hardware
        import sounddevice as sd

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=FRAME, dtype="float32") as stream:
            self.error = None
            while not self._stop.is_set():
                frame, _ = stream.read(FRAME)
                if self.detector.feed(frame.reshape(-1)):
                    try:
                        self.on_double_clap()
                    except Exception as e:
                        logger.debug(f"clap handler failed: {e}")


def _try_it(seconds: float = 15.0) -> None:  # pragma: no cover - hardware
    """`python -m jarvis.voice.clap`: clap twice and watch it register."""
    import time

    listener = ClapListener(lambda: print("  >> DOUBLE CLAP - JARVIS would open now"))
    listener.start()
    print(f"Listening for {seconds:.0f} s. Clap twice, about half a second apart.")
    seen = 0
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and listener.error is None:
        time.sleep(0.1)
        if listener.detector.claps_heard != seen:
            seen = listener.detector.claps_heard
            print(f"  clap {seen}")
    listener.stop()
    if listener.error:
        print(f"microphone error: {listener.error}")
    print(
        f"Done: {listener.detector.claps_heard} claps heard, "
        f"{listener.detector.doubles} double claps, noise floor {listener.detector.floor:.4f}"
    )


if __name__ == "__main__":  # pragma: no cover
    _try_it()
