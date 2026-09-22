"""Fixed-rate runtime: a 30 Hz loop that holds its rate and measures its jitter.

    from jarvis.realtime import TickLoop, Latest, EventChannel

    frames = Latest()                 # perception state: newest wins
    events = EventChannel()           # discrete events: bounded, drop-counted

    loop = TickLoop(lambda n: frames.put(capture()), hz=30)
    stats = await loop.run_for(2.0)
    stats["achieved_hz"], stats["jitter_ms"]

Scheduling is against absolute deadlines so the rate does not drift, and an
overrun skips forward rather than bursting to catch up - a late frame is a
worthless frame. Everything the loop reports is measured, never promised: at
30 Hz the period is 33.3 ms and Windows' default timer granularity is ~15.6 ms,
so the achievable jitter is a property of the machine.
"""

from __future__ import annotations

from .channel import (
    DEFAULT_CAPACITY,
    EventChannel,
    Latest,
    Stamped,
)
from .clock import (
    BUDGET_WARN_RATIO,
    DEFAULT_HZ,
    DeadlineClock,
    Overrun,
    TickStats,
)
from .loop import WORK_TIMEOUT_PERIODS, LoopState, TickLoop

__all__ = [
    "TickLoop",
    "LoopState",
    "WORK_TIMEOUT_PERIODS",
    "DeadlineClock",
    "TickStats",
    "Overrun",
    "DEFAULT_HZ",
    "BUDGET_WARN_RATIO",
    "Latest",
    "EventChannel",
    "Stamped",
    "DEFAULT_CAPACITY",
]
