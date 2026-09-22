"""The 30 Hz runtime: a drift-free loop with measured jitter and a hard budget.

Wires `DeadlineClock` to an async callable and reports what actually happened.
The loop deliberately does three unglamorous things:

**It never lets one slow tick become a burst.** Overruns skip forward (see
`clock.Overrun.SKIP`), so a 200 ms hiccup costs six dropped frames rather than
six frames fired back to back with no delay.

**It never lets a tick's work outlive its window unbounded.** Work is run under
`asyncio.wait_for` at a multiple of the period; a hung tick is cancelled and
counted instead of stalling the loop forever. The multiple is above 1.0 because
cancelling at exactly the period would kill work that was merely unlucky.

**It reports rather than promises.** `stats()` returns the measured achieved
rate, jitter, and work distribution. On Windows the default timer granularity
is ~15.6 ms - half a period at 30 Hz - so the delivered rate is an empirical
fact about this machine, not a guarantee the code can make.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from .clock import DEFAULT_HZ, DeadlineClock, Overrun

logger = logging.getLogger("jarvis.realtime.loop")

#: How far past its period a tick may run before it is cancelled.
WORK_TIMEOUT_PERIODS = 4.0


@dataclass
class LoopState:
    running: bool = False
    started_at: float = 0.0
    cancelled_ticks: int = 0
    failed_ticks: int = 0
    last_error: str = ""


class TickLoop:
    """Runs `work` at a fixed rate until stopped."""

    def __init__(
        self,
        work: Callable[[int], Awaitable[None] | None],
        hz: float = DEFAULT_HZ,
        overrun: Overrun = Overrun.SKIP,
        name: str = "tick",
    ) -> None:
        self.work = work
        self.name = name
        self.clock = DeadlineClock(hz=hz, overrun=overrun)
        self.state = LoopState()
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()

    @property
    def hz(self) -> float:
        return self.clock.hz

    async def _run(self, max_ticks: Optional[int] = None) -> None:
        self.clock.start()
        self.state.running = True
        self.state.started_at = time.perf_counter()
        budget = self.clock.period * WORK_TIMEOUT_PERIODS
        n = 0

        while not self._stop.is_set():
            wait = self.clock.wait_time()
            if wait > 0:
                try:
                    await asyncio.wait_for(self._stop.wait(), wait)
                    break                      # stop() fired during the wait
                except asyncio.TimeoutError:
                    pass                       # the normal path: deadline reached

            self.clock.tick()
            started = time.perf_counter()
            try:
                result = self.work(self.clock.stats.ticks)
                if asyncio.iscoroutine(result):
                    await asyncio.wait_for(result, budget)
            except asyncio.TimeoutError:
                self.state.cancelled_ticks += 1
                logger.debug(f"{self.name}: tick exceeded {budget*1000:.0f}ms budget")
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - one bad tick must not end the loop
                self.state.failed_ticks += 1
                self.state.last_error = f"{type(e).__name__}: {e}"
                logger.debug(f"{self.name}: tick raised {e}")
            finally:
                self.clock.record_work(time.perf_counter() - started)

            n += 1
            if max_ticks is not None and n >= max_ticks:
                break

        self.state.running = False

    def start(self, max_ticks: Optional[int] = None) -> asyncio.Task:
        if self._task is not None and not self._task.done():
            raise RuntimeError(f"{self.name} loop is already running")
        self._stop = asyncio.Event()
        self._task = asyncio.ensure_future(self._run(max_ticks))
        return self._task

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self._task), 2.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
            self._task = None
        self.state.running = False

    async def run_for(self, seconds: float) -> dict:
        """Run for a wall-clock duration and return the measurements."""
        self.start()
        await asyncio.sleep(seconds)
        await self.stop()
        return self.stats()

    def stats(self) -> dict:
        payload = self.clock.stats.to_dict(self.clock.period_ms)
        payload.update(
            {
                "name": self.name,
                "target_hz": self.clock.hz,
                "period_ms": round(self.clock.period_ms, 3),
                "cancelled_ticks": self.state.cancelled_ticks,
                "failed_ticks": self.state.failed_ticks,
                "last_error": self.state.last_error,
                "running": self.state.running,
            }
        )
        return payload
