"""A priority queue for asyncio work, so background chores never delay a user.

The problem this solves: JARVIS runs several kinds of work concurrently with
very different urgency - a command the user just typed, a task already in
flight, an automation that was pre-approved, a suggestion the user has not
seen yet, and idle background maintenance. Without an explicit scheduler,
whichever of these happens to be running holds the event loop, and a slow
background scan can make the assistant feel unresponsive to a live command.

`PriorityScheduler` runs one unit of work at a time (asyncio is single
threaded; true parallelism for independent tool calls belongs to
`parallel.ParallelExecutor`, not here). It picks the highest-priority queued
item, honours FIFO order within a priority, and - critically - PREEMPTS: if a
P0 user command arrives while only lower-priority, cancellable work is
running, the running work is cancelled immediately, the P0 item runs next,
and the interrupted work is requeued to run again afterwards.

Aging rule (anti-starvation): every `aging_interval_s` seconds an item has
waited in its queue, its *effective* priority improves by one level (its
integer value drops by one, bounded at P0_USER_COMMAND). A P4 background item
that has waited `4 * aging_interval_s` seconds competes as an effective P0 and
is guaranteed to be picked over any freshly arriving lower-urgency item, so a
steady stream of P2 work cannot starve it forever. Aging is evaluated lazily,
each time the scheduler picks its next item - there is no background polling
loop, since nothing needs to happen while every queue is empty.

Preemption is implemented as cancel-and-requeue, not true pause: asyncio has
no primitive to suspend a running coroutine and resume it later from the
exact same point. When preempted work is requeued, `coro_factory` is invoked
again from scratch. Callers whose work is expensive to restart should make
`coro_factory` idempotent or checkpoint its own progress; that is a property
of the submitted work, not something this scheduler can provide generically.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Deque, Dict, Optional
from uuid import uuid4

logger = logging.getLogger("jarvis.scheduler.priority")


class Priority(int, Enum):
    """Lower value runs first. Ordering is the entire contract."""

    P0_USER_COMMAND = 0
    P1_ACTIVE_TASK = 1
    P2_APPROVED_AUTOMATION = 2
    P3_SUGGESTION = 3
    P4_BACKGROUND = 4


@dataclass(order=False)
class ScheduledWork:
    """One unit of work waiting for its turn.

    Deliberately not `order=True`: comparison for scheduling purposes needs
    the *effective* (aged) priority plus queue position, which is a property
    of where the item sits in the scheduler, not of the dataclass itself.
    Giving it field-order comparison would invite bugs where someone sorts a
    plain list of these and gets the wrong answer.
    """

    priority: Priority
    name: str
    coro_factory: Callable[[], Awaitable[Any]]
    created_at: float = field(default_factory=time.monotonic)
    work_id: str = field(default_factory=lambda: uuid4().hex)
    cancellable: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SchedulerStats:
    """A snapshot of scheduler activity, for diagnostics and tests."""

    submitted: Dict[Priority, int]
    completed: Dict[Priority, int]
    cancelled: Dict[Priority, int]
    failed: Dict[Priority, int]
    preemptions: int
    avg_wait_ms: Dict[Priority, float]


@dataclass
class _RunningSlot:
    """Bookkeeping for whatever is currently executing."""

    work: ScheduledWork
    task: asyncio.Task
    started_at: float
    preempted: bool = False


class PriorityScheduler:
    """Runs submitted work strictly by priority, with aging and preemption."""

    def __init__(self, aging_interval_s: float = 5.0) -> None:
        #: how long an item must wait to gain one level of effective priority
        self.aging_interval_s = aging_interval_s
        self._queues: Dict[Priority, Deque[ScheduledWork]] = {
            p: deque() for p in Priority
        }
        self._running: Optional[_RunningSlot] = None
        self._wakeup = asyncio.Event()
        self._loop_task: Optional[asyncio.Task] = None
        self._stopped = True

        self._submitted: Dict[Priority, int] = {p: 0 for p in Priority}
        self._completed: Dict[Priority, int] = {p: 0 for p in Priority}
        self._cancelled: Dict[Priority, int] = {p: 0 for p in Priority}
        self._failed: Dict[Priority, int] = {p: 0 for p in Priority}
        self._wait_total_ms: Dict[Priority, float] = {p: 0.0 for p in Priority}
        self._wait_count: Dict[Priority, int] = {p: 0 for p in Priority}
        self._preemptions = 0

    # ---- submission ---------------------------------------------------------

    def submit(self, work: ScheduledWork) -> str:
        """Enqueue work, preempting the current run if it is more urgent.

        Synchronous by design: preemption only needs to *request* cancellation
        (`Task.cancel()` schedules delivery, it does not block), so submit can
        be called from anywhere without needing to be awaited.
        """
        self._queues[work.priority].append(work)
        self._submitted[work.priority] += 1
        logger.debug(f"submitted {work.name!r} ({work.priority.name}, id={work.work_id})")

        running = self._running
        if (
            running is not None
            and running.work.cancellable
            and not running.preempted
            and work.priority.value < running.work.priority.value
        ):
            logger.info(
                f"preempting {running.work.name!r} ({running.work.priority.name}) "
                f"for {work.name!r} ({work.priority.name})"
            )
            running.preempted = True
            self._preemptions += 1
            running.task.cancel()

        self._wakeup.set()
        return work.work_id

    def cancel(self, work_id: str) -> bool:
        """Cancel queued or currently-running work by id. Returns whether found."""
        for priority, queue in self._queues.items():
            for item in queue:
                if item.work_id == work_id:
                    queue.remove(item)
                    self._cancelled[priority] += 1
                    logger.info(f"cancelled queued work {item.name!r} (id={work_id})")
                    return True

        running = self._running
        if running is not None and running.work.work_id == work_id:
            # An explicit cancel discards the work rather than resuming it -
            # unlike a preemption, nothing should run it again afterwards.
            running.preempted = False
            self._cancelled[running.work.priority] += 1
            running.task.cancel()
            logger.info(f"cancelled running work {running.work.name!r} (id={work_id})")
            return True

        return False

    # ---- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        """Begin processing in the background. No-op if already running."""
        if self._loop_task is not None and not self._loop_task.done():
            return
        self._stopped = False
        self._loop_task = asyncio.ensure_future(self.run_forever())

    async def stop(self) -> None:
        """Stop processing. In-flight cancellable work is cancelled, not resumed."""
        self._stopped = True
        self._wakeup.set()
        if self._running is not None:
            self._running.preempted = False
            self._running.task.cancel()
        if self._loop_task is not None:
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None

    async def run_forever(self) -> None:
        """Process queued work until `stop()` is called.

        Can also be driven directly (`asyncio.create_task(scheduler.run_forever())`)
        instead of `start()`, for callers that want to own the task themselves.
        """
        self._stopped = False
        while not self._stopped:
            work = self._pop_next()
            if work is None:
                self._wakeup.clear()
                await self._wakeup.wait()
                continue
            await self._execute(work)

    # ---- execution --------------------------------------------------------

    async def _execute(self, work: ScheduledWork) -> None:
        started_at = time.monotonic()
        task: asyncio.Task = asyncio.ensure_future(work.coro_factory())
        slot = _RunningSlot(work=work, task=task, started_at=started_at)
        self._running = slot

        try:
            await task
        except asyncio.CancelledError:
            if slot.preempted:
                # Requeue at the front of its own priority level: it already
                # waited its turn once and partially ran, so later arrivals at
                # the same priority should not cut back in front of it. The
                # original `created_at` is kept so aging keeps counting from
                # when the work first showed up, not from the preemption.
                self._queues[work.priority].appendleft(work)
                logger.info(f"requeued preempted work {work.name!r} (id={work.work_id})")
            else:
                self._cancelled.setdefault(work.priority, 0)
                logger.info(f"work {work.name!r} ended cancelled (id={work.work_id})")
        except Exception:
            self._failed[work.priority] += 1
            logger.exception(f"work {work.name!r} raised (id={work.work_id})")
        else:
            wait_ms = (started_at - work.created_at) * 1000
            self._completed[work.priority] += 1
            self._wait_total_ms[work.priority] += wait_ms
            self._wait_count[work.priority] += 1
        finally:
            self._running = None

    def _pop_next(self) -> Optional[ScheduledWork]:
        """Pick the head of the queue with the best effective priority.

        Only the head of each queue is ever a candidate: within one priority
        level items are strict FIFO, so an item behind the head is never more
        aged than the one in front of it.
        """
        now = time.monotonic()
        best_queue: Optional[Priority] = None
        best_effective = 5  # worse than any Priority value
        best_created_at = float("inf")

        for priority in Priority:
            queue = self._queues[priority]
            if not queue:
                continue
            head = queue[0]
            waited = now - head.created_at
            aged_by = int(waited // self.aging_interval_s) if self.aging_interval_s > 0 else 0
            effective = max(Priority.P0_USER_COMMAND.value, priority.value - aged_by)

            better = effective < best_effective or (
                effective == best_effective and head.created_at < best_created_at
            )
            if better:
                best_effective = effective
                best_queue = priority
                best_created_at = head.created_at

        if best_queue is None:
            return None
        return self._queues[best_queue].popleft()

    # ---- introspection ------------------------------------------------------

    def stats(self) -> SchedulerStats:
        avg_wait_ms = {
            p: (self._wait_total_ms[p] / self._wait_count[p]) if self._wait_count[p] else 0.0
            for p in Priority
        }
        return SchedulerStats(
            submitted=dict(self._submitted),
            completed=dict(self._completed),
            cancelled=dict(self._cancelled),
            failed=dict(self._failed),
            preemptions=self._preemptions,
            avg_wait_ms=avg_wait_ms,
        )

    def pending(self, priority: Optional[Priority] = None) -> int:
        """Count of items still queued (not counting whatever is running)."""
        if priority is not None:
            return len(self._queues[priority])
        return sum(len(q) for q in self._queues.values())
