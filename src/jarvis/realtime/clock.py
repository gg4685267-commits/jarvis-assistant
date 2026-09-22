"""A 30 Hz tick that stays 30 Hz, and says so when it does not.

The naive loop is `while running: work(); await sleep(0.033)`. It is wrong in
two distinct ways and both matter at this rate.

**It drifts.** Sleeping *for* a period after doing work means the true interval
is `work + period`, so a 5 ms workload turns 30 Hz into 26 Hz, and the error
compounds against wall-clock forever. The fix is to schedule against absolute
deadlines - `deadline += period` - so the interval is the period regardless of
how long the work took.

**It lies about overruns.** When work exceeds the period, a deadline scheduler
that keeps adding one period falls permanently behind and then bursts to catch
up, firing several ticks back-to-back with no delay. For perception that is
worse than useless: the bursts process frames that are already stale. So an
overrun *skips* to the next future deadline and records a dropped tick, because
a missed frame is information the caller needs, not something to paper over.

The whole point of measuring jitter here rather than asserting a threshold is
the same argument the project's latency suites already make: a wall-clock
timing assertion on a non-realtime OS is a flaky test pretending to be a
standard. Windows' default timer granularity is ~15.6 ms, which is half a
period at 30 Hz - so the honest deliverable is the measured distribution, not a
promise.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional

logger = logging.getLogger("jarvis.realtime.clock")

#: The mandated rate: 30 Hz, a 33.333... ms window.
DEFAULT_HZ = 30.0

#: A tick whose work exceeds this fraction of the period is reported as at-risk
#: before it actually overruns, so the caller sees the cliff coming.
BUDGET_WARN_RATIO = 0.8


class Overrun(str, Enum):
    """What to do when work outlasts its window."""

    #: Skip to the next future deadline. Correct for perception: a late frame
    #: is a worthless frame, and catching up processes stale data.
    SKIP = "skip"
    #: Fire immediately for each missed period. Correct only when every tick
    #: has semantic meaning that cannot be dropped (a simulation step).
    CATCH_UP = "catch_up"


@dataclass
class TickStats:
    """Measured behaviour of the loop. The deliverable, not a promise."""

    ticks: int = 0
    dropped: int = 0
    overruns: int = 0
    at_risk: int = 0
    intervals_ms: List[float] = field(default_factory=list)
    work_ms: List[float] = field(default_factory=list)

    def _pct(self, data: List[float], p: float) -> float:
        if not data:
            return 0.0
        ordered = sorted(data)
        i = min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))
        return round(ordered[i], 3)

    @property
    def achieved_hz(self) -> float:
        """The rate actually delivered, from measured intervals."""
        if not self.intervals_ms:
            return 0.0
        mean = sum(self.intervals_ms) / len(self.intervals_ms)
        return round(1000.0 / mean, 2) if mean > 0 else 0.0

    def jitter_ms(self, nominal_ms: float) -> float:
        """Mean absolute deviation from the nominal period."""
        if not self.intervals_ms:
            return 0.0
        return round(
            sum(abs(i - nominal_ms) for i in self.intervals_ms)
            / len(self.intervals_ms),
            3,
        )

    def to_dict(self, nominal_ms: float = 1000.0 / DEFAULT_HZ) -> dict:
        return {
            "ticks": self.ticks,
            "dropped": self.dropped,
            "overruns": self.overruns,
            "at_risk": self.at_risk,
            "achieved_hz": self.achieved_hz,
            "jitter_ms": self.jitter_ms(nominal_ms),
            "interval_p50_ms": self._pct(self.intervals_ms, 0.50),
            "interval_p95_ms": self._pct(self.intervals_ms, 0.95),
            "interval_p99_ms": self._pct(self.intervals_ms, 0.99),
            "work_p50_ms": self._pct(self.work_ms, 0.50),
            "work_p95_ms": self._pct(self.work_ms, 0.95),
            "work_max_ms": round(max(self.work_ms), 3) if self.work_ms else 0.0,
        }


class DeadlineClock:
    """Drift-free fixed-rate scheduling against absolute deadlines.

    Pure timing logic with an injectable clock, so the behaviour can be tested
    deterministically instead of by sleeping and hoping.
    """

    def __init__(
        self,
        hz: float = DEFAULT_HZ,
        overrun: Overrun = Overrun.SKIP,
        now: Callable[[], float] = time.perf_counter,
    ) -> None:
        if hz <= 0:
            raise ValueError("hz must be positive")
        self.hz = hz
        self.period = 1.0 / hz
        self.overrun = overrun
        self._now = now
        self._deadline: Optional[float] = None
        self._last_fire: Optional[float] = None
        self.stats = TickStats()

    @property
    def period_ms(self) -> float:
        return self.period * 1000.0

    def start(self) -> None:
        self._deadline = self._now() + self.period
        self._last_fire = None
        self.stats = TickStats()

    def wait_time(self) -> float:
        """Seconds to sleep before the next tick. Never negative."""
        if self._deadline is None:
            self.start()
        return max(0.0, self._deadline - self._now())

    def tick(self) -> int:
        """Advance past the current deadline. Returns how many were dropped.

        Call after the sleep has elapsed and before doing the work, so the
        interval measured spans deadline to deadline rather than work to work.
        """
        if self._deadline is None:
            self.start()

        now = self._now()
        if self._last_fire is not None:
            self.stats.intervals_ms.append((now - self._last_fire) * 1000.0)
        self._last_fire = now
        self.stats.ticks += 1

        dropped = 0
        if now > self._deadline + self.period:
            # We are more than a whole period late: the work overran.
            self.stats.overruns += 1
            if self.overrun is Overrun.SKIP:
                missed = int((now - self._deadline) // self.period)
                dropped = missed
                self.stats.dropped += missed
                self._deadline += self.period * (missed + 1)
            else:
                self._deadline += self.period
        else:
            self._deadline += self.period
        return dropped

    def record_work(self, elapsed_s: float) -> bool:
        """Log how long a tick's work took. False when it is at risk."""
        ms = elapsed_s * 1000.0
        self.stats.work_ms.append(ms)
        if ms > self.period_ms * BUDGET_WARN_RATIO:
            self.stats.at_risk += 1
            return False
        return True
