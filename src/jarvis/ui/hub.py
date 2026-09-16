"""The boundary between the assistant and anything watching it.

One rule decides this module's whole design: **a display must never be able
to slow down the thing it displays.** A HUD is a nice-to-have; the
`ActionEngine`, the permission gate and the `FinancialGuard` are not. If a
browser tab freezes, or a laptop sleeps with a socket open, or someone
attaches a debugger to the renderer, the assistant must keep running at
exactly the speed it ran before anyone was watching.

So publishing is **fire-and-forget into a bounded queue, per subscriber**:

- `publish()` is synchronous, non-blocking, and never awaits a client.
- Each subscriber owns a small queue. A subscriber that stops reading fills
  its queue and then **loses frames** - the oldest are dropped, its
  `dropped` counter rises, and the producer is untouched.
- Dropping is correct here, not a compromise. Telemetry describes *now*; a
  frame from four seconds ago redrawn late is worse than a frame skipped,
  and the newest value is always the one that matters.

This is the same reasoning `reflex/peer.py` applies to stale peer state:
old data is not cheaper data, it is wrong data.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger("jarvis.ui.hub")

#: Frames held per subscriber before the oldest are dropped. Two seconds at
#: 60 Hz: enough to ride out a render hitch, small enough that a dead client
#: cannot grow memory without bound.
DEFAULT_QUEUE_SIZE = 120


class Phase(str, Enum):
    """Which stage of a turn the assistant is in.

    Named for what the system actually does, so the HUD cannot drift from
    the runtime: PERCEIVE is input arriving, REASON is classification and
    planning, MUTATE is a tool running under policy.
    """

    IDLE = "IDLE"
    PERCEIVE = "PERCEIVE"
    REASON = "REASON"
    MUTATE = "MUTATE"


@dataclass
class Frame:
    """One telemetry payload, as the UI receives it."""

    phase: Phase = Phase.IDLE
    intent: str = ""
    tier: str = ""
    #: Span name -> duration in milliseconds, floating point, as measured.
    spans: Dict[str, float] = field(default_factory=dict)
    detail: str = ""
    seq: int = 0
    at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase.value,
            "intent": self.intent,
            "tier": self.tier,
            "spans": {k: round(float(v), 6) for k, v in self.spans.items()},
            "detail": self.detail,
            "seq": self.seq,
            "at": self.at,
        }


class Subscriber:
    """One watcher's bounded mailbox."""

    def __init__(self, queue_size: int = DEFAULT_QUEUE_SIZE) -> None:
        self.frames: Deque[Frame] = deque(maxlen=max(1, int(queue_size)))
        self.dropped = 0
        self.delivered = 0
        self._wake = asyncio.Event()

    def offer(self, frame: Frame) -> None:
        """Non-blocking. Drops the oldest frame when full, never the newest."""
        if len(self.frames) == self.frames.maxlen:
            self.dropped += 1
        self.frames.append(frame)
        self._wake.set()

    async def next_frame(self) -> Frame:
        """Wait for the next frame. Cancellation-safe."""
        while not self.frames:
            self._wake.clear()
            await self._wake.wait()
        self.delivered += 1
        return self.frames.popleft()

    def drain(self) -> List[Frame]:
        """Everything queued right now, oldest first."""
        out = list(self.frames)
        self.frames.clear()
        self.delivered += len(out)
        return out


class TelemetryHub:
    """Fans telemetry out to watchers without ever waiting for one."""

    def __init__(self, queue_size: int = DEFAULT_QUEUE_SIZE) -> None:
        self.queue_size = queue_size
        self._subscribers: List[Subscriber] = []
        self._seq = 0
        self.published = 0
        self.logger = logger

    # ---- producer side (called from the engine's thread / loop) ------------

    def publish(
        self,
        phase: Phase = Phase.IDLE,
        *,
        intent: str = "",
        tier: str = "",
        spans: Optional[Dict[str, float]] = None,
        detail: str = "",
    ) -> Frame:
        """Emit one frame. Synchronous, non-blocking, cannot raise into the caller.

        Returns the frame for tests and for callers that want the sequence
        number; the return value is ignorable and normally ignored.
        """
        self._seq += 1
        frame = Frame(
            phase=phase,
            intent=str(intent or ""),
            tier=str(tier or ""),
            spans=dict(spans or {}),
            detail=str(detail or ""),
            seq=self._seq,
        )
        self.published += 1

        for subscriber in list(self._subscribers):
            try:
                subscriber.offer(frame)
            except Exception as e:  # a watcher must never break the watched
                self.logger.debug(f"telemetry subscriber failed: {e}")
        return frame

    # ---- consumer side ----------------------------------------------------

    def subscribe(self) -> Subscriber:
        subscriber = Subscriber(self.queue_size)
        self._subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: Subscriber) -> None:
        if subscriber in self._subscribers:
            self._subscribers.remove(subscriber)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def report(self) -> Dict[str, Any]:
        return {
            "published": self.published,
            "subscribers": len(self._subscribers),
            "dropped": sum(s.dropped for s in self._subscribers),
        }


#: Process-wide hub, matching how `events/bus.py` is reached. The UI is
#: optional: nothing checks whether anyone is subscribed before publishing,
#: because publishing to nobody is a few dict copies and a loop over an
#: empty list.
_hub: Optional[TelemetryHub] = None


def get_hub() -> TelemetryHub:
    global _hub
    if _hub is None:
        _hub = TelemetryHub()
    return _hub


def reset_hub() -> None:
    """Drop the process-wide hub. For tests."""
    global _hub
    _hub = None
