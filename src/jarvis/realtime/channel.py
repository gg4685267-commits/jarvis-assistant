"""Getting data from a perception thread to an async consumer without lying.

The mandate asks for "zero-latency communication" between a background thread
and the frontend. Zero is not available; what *is* available is a channel whose
latency does not grow, and the difference between those two is the whole design.

**A queue is the wrong shape for state.** Queue every frame and a consumer that
falls 200 ms behind stays 200 ms behind forever, working through a backlog of
frames that were stale when they arrived. The latency grows without bound while
every individual handoff looks fast. For a *latest value* - the current screen,
the current pose, the current window - the right structure is a slot that
overwrites: `Latest`. A reader always gets the newest value and never the
queue's memory of older ones.

**A queue is the right shape for events.** A click, a wake word, a completed
command: each one means something and dropping it silently loses information.
So `EventChannel` is bounded and, when full, drops *and counts* - because an
unbounded queue is a memory leak with good manners, and a silent drop is a bug
you find three weeks later.

Both are safe to write from a plain thread and read from the event loop.
`janus` provides the thread-safe/async-safe pairing where a real queue is
needed; `Latest` needs only a lock and an `asyncio.Event`, so it does not pay
for a queue it would not use.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Generic, List, Optional, TypeVar

logger = logging.getLogger("jarvis.realtime.channel")

T = TypeVar("T")

#: Default depth for event channels. Small on purpose: a deep queue converts a
#: latency problem into a memory problem and hides it for longer.
DEFAULT_CAPACITY = 64


@dataclass
class Stamped(Generic[T]):
    """A value and when it was produced, so staleness is measurable."""

    value: T
    at: float = field(default_factory=time.perf_counter)
    seq: int = 0

    def age_ms(self, now: Optional[float] = None) -> float:
        return ((now if now is not None else time.perf_counter()) - self.at) * 1000.0


class Latest(Generic[T]):
    """A single-slot, overwriting channel. Newest wins; older values are dropped.

    This is the correct structure for perception state. Writes never block and
    never grow memory; a reader that falls behind skips to the present instead
    of replaying the past.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slot: Optional[Stamped[T]] = None
        self._seq = 0
        self.writes = 0
        self.reads = 0
        #: Values overwritten before anyone read them. The honest measure of
        #: how far behind the consumer is running.
        self.superseded = 0
        self._event: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._unread = False

    def bind(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """Attach to an event loop so `wait()` can be used from async code."""
        self._loop = loop or asyncio.get_event_loop()
        self._event = asyncio.Event()

    # ---- producer side (any thread) ----------------------------------------

    def put(self, value: T) -> None:
        """Publish. Never blocks, never raises, never grows."""
        with self._lock:
            if self._unread:
                self.superseded += 1
            self._seq += 1
            self._slot = Stamped(value=value, seq=self._seq)
            self._unread = True
            self.writes += 1
        self._wake()

    def _wake(self) -> None:
        if self._event is None or self._loop is None:
            return
        try:
            if self._loop.is_closed():
                return
            self._loop.call_soon_threadsafe(self._event.set)
        except RuntimeError as e:  # loop shutting down mid-publish
            logger.debug(f"could not wake consumer: {e}")

    # ---- consumer side -----------------------------------------------------

    def get(self) -> Optional[Stamped[T]]:
        """The newest value, or None. Marks it read; does not remove it."""
        with self._lock:
            if self._slot is None:
                return None
            self._unread = False
            self.reads += 1
            return self._slot

    def take(self) -> Optional[Stamped[T]]:
        """The newest value, clearing the slot. None when nothing is pending."""
        with self._lock:
            if self._slot is None or not self._unread:
                return None
            self._unread = False
            self.reads += 1
            return self._slot

    async def wait(self, timeout: Optional[float] = None) -> Optional[Stamped[T]]:
        """Await the next unread value."""
        if self._event is None:
            self.bind()
        assert self._event is not None
        pending = self.take()
        if pending is not None:
            return pending
        self._event.clear()
        try:
            if timeout is None:
                await self._event.wait()
            else:
                await asyncio.wait_for(self._event.wait(), timeout)
        except asyncio.TimeoutError:
            return None
        return self.take()

    def stats(self) -> dict:
        return {
            "writes": self.writes,
            "reads": self.reads,
            "superseded": self.superseded,
            "pending": self._unread,
            "drop_ratio": round(self.superseded / self.writes, 4) if self.writes else 0.0,
        }


class EventChannel(Generic[T]):
    """Bounded thread-to-async queue for things that must not be silently lost.

    Full means drop-oldest and count, which is a deliberate choice over
    blocking the producer: a perception thread that blocks on a full queue
    stops perceiving, and a stalled sensor is worse than a lost event.
    """

    def __init__(self, capacity: int = DEFAULT_CAPACITY) -> None:
        self.capacity = capacity
        self._queue: Optional[Any] = None
        self._fallback: List[Stamped[T]] = []
        self._lock = threading.Lock()
        self._seq = 0
        self.sent = 0
        self.received = 0
        self.dropped = 0

    def bind(self) -> None:
        """Create the janus queue. Must run inside the event loop."""
        import janus  # noqa: PLC0415 - optional dependency, bound late

        self._queue = janus.Queue(maxsize=self.capacity)

    def close(self) -> None:
        if self._queue is not None:
            try:
                self._queue.close()
            except Exception as e:  # noqa: BLE001 - closing must not raise
                logger.debug(f"channel close failed: {e}")
            self._queue = None

    # ---- producer (any thread) ---------------------------------------------

    def put(self, value: T) -> bool:
        """Enqueue. Returns False when something had to be dropped."""
        with self._lock:
            self._seq += 1
            item = Stamped(value=value, seq=self._seq)
            self.sent += 1

        if self._queue is None:
            with self._lock:
                self._fallback.append(item)
                if len(self._fallback) > self.capacity:
                    self._fallback.pop(0)
                    self.dropped += 1
                    return False
            return True

        sync_q = self._queue.sync_q
        try:
            sync_q.put_nowait(item)
            return True
        except Exception:  # noqa: BLE001 - janus raises queue.Full
            try:
                sync_q.get_nowait()       # drop the oldest
                self.dropped += 1
                sync_q.put_nowait(item)
            except Exception as e:  # noqa: BLE001 - racing consumer drained it
                logger.debug(f"drop-oldest raced: {e}")
                self.dropped += 1
                return False
            return False

    # ---- consumer (event loop) ---------------------------------------------

    async def get(self, timeout: Optional[float] = None) -> Optional[Stamped[T]]:
        if self._queue is None:
            with self._lock:
                if self._fallback:
                    self.received += 1
                    return self._fallback.pop(0)
            return None
        try:
            if timeout is None:
                item = await self._queue.async_q.get()
            else:
                item = await asyncio.wait_for(self._queue.async_q.get(), timeout)
        except asyncio.TimeoutError:
            return None
        self.received += 1
        return item

    def drain(self, limit: int = 256) -> List[Stamped[T]]:
        """Everything queued right now, without awaiting."""
        out: List[Stamped[T]] = []
        if self._queue is None:
            with self._lock:
                while self._fallback and len(out) < limit:
                    out.append(self._fallback.pop(0))
            self.received += len(out)
            return out
        sync_q = self._queue.sync_q
        while len(out) < limit:
            try:
                out.append(sync_q.get_nowait())
            except Exception:  # noqa: BLE001 - queue.Empty
                break
        self.received += len(out)
        return out

    def stats(self) -> dict:
        return {
            "capacity": self.capacity,
            "sent": self.sent,
            "received": self.received,
            "dropped": self.dropped,
            "drop_ratio": round(self.dropped / self.sent, 4) if self.sent else 0.0,
            "bound": self._queue is not None,
        }
