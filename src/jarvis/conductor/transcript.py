"""The streaming front half: partial transcripts in, at most two decisions out.

A speech API does not hand you a sentence. It hands you a guess that it keeps
revising - "open" becomes "open you" becomes "open YouTube" - and the revision
can shorten as well as lengthen. Three consequences shape everything here:

**A decision can be obsolete before it returns.** By the time a 300 ms pass over
"open you" finishes, the user has said "YouTube". So every pass carries the
revision number it was launched against, and a result whose revision is stale
is dropped rather than acted on. This is the single most important property in
the file: without it the system acts on what you were saying, not what you said.

**Concurrency must be bounded and preemptive.** Unbounded passes over every
revision saturate the budget; a queue makes the newest transcript wait behind
the oldest, which is exactly backwards. So: at most `MAX_IN_FLIGHT`, and a new
revision cancels the oldest in-flight pass rather than queueing behind it.

**Silence is information.** The commit rule is `complete >= T OR silence OR
final`, so the clock is part of the input, not a timeout wrapped around it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, List, Optional

from .constants import (
    DEBOUNCE_MS,
    DECISION_TIMEOUT_MS,
    MAX_IN_FLIGHT,
    SILENCE_COMMIT_MS,
)

logger = logging.getLogger("jarvis.conductor.transcript")


@dataclass(frozen=True)
class Partial:
    """One revision of what the user is currently saying."""

    text: str
    #: Monotonic revision counter. Higher is newer, always.
    revision: int
    #: True when the speech engine considers this utterance closed.
    final: bool = False
    at: float = field(default_factory=time.monotonic)

    @property
    def words(self) -> List[str]:
        return self.text.split()

    def extends(self, other: Optional["Partial"]) -> bool:
        """Whether this revision only added words to `other`."""
        if other is None:
            return True
        return self.text.startswith(other.text)


class TranscriptStream:
    """Accumulates revisions and decides when there is something worth deciding.

    Deliberately synchronous and clock-injectable: the commit rule is timing
    logic, and timing logic tested against a real clock is a flaky test.
    """

    def __init__(
        self,
        debounce_ms: int = DEBOUNCE_MS,
        silence_ms: int = SILENCE_COMMIT_MS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.debounce_ms = debounce_ms
        self.silence_ms = silence_ms
        self._clock = clock
        self._revision = 0
        self._latest: Optional[Partial] = None
        self._last_emitted_at: float = 0.0
        self._last_change_at: float = self._clock()
        self.history: List[Partial] = []

    # ---- input -------------------------------------------------------------

    def push(self, text: str, final: bool = False) -> Partial:
        """Record a revision. Always accepted; `should_decide` filters."""
        text = " ".join(text.split())
        self._revision += 1
        partial = Partial(text=text, revision=self._revision, final=final,
                          at=self._clock())
        if self._latest is None or partial.text != self._latest.text:
            self._last_change_at = partial.at
        self._latest = partial
        self.history.append(partial)
        return partial

    # ---- state -------------------------------------------------------------

    @property
    def latest(self) -> Optional[Partial]:
        return self._latest

    @property
    def revision(self) -> int:
        return self._revision

    def silence_ms_elapsed(self) -> float:
        return (self._clock() - self._last_change_at) * 1000.0

    def is_stale(self, revision: int) -> bool:
        """Whether a decision launched at `revision` has been overtaken."""
        return revision < self._revision

    # ---- gating ------------------------------------------------------------

    def should_decide(self) -> bool:
        """Whether this revision is worth spending a decision pass on.

        A final result always is. Otherwise debounce, and never spend a pass on
        a transcript with nothing in it.
        """
        if self._latest is None or not self._latest.text:
            return False
        if self._latest.final:
            return True
        since = (self._clock() - self._last_emitted_at) * 1000.0
        return since >= self.debounce_ms

    def mark_decided(self) -> None:
        self._last_emitted_at = self._clock()

    def silence_committed(self) -> bool:
        """True when the user has stopped talking long enough to commit."""
        if self._latest is None or not self._latest.text:
            return False
        return self.silence_ms_elapsed() >= self.silence_ms

    def reset(self) -> None:
        """Start a new utterance. Revision keeps climbing so stale results from
        the previous utterance can never be mistaken for fresh ones."""
        self._latest = None
        self._last_change_at = self._clock()
        self.history.clear()


@dataclass
class Pass:
    """One in-flight decision, tagged with the revision it was launched for."""

    revision: int
    task: "asyncio.Task"
    started: float

    def cancel(self) -> None:
        if not self.task.done():
            self.task.cancel()


class InFlight:
    """Bounded, preemptive concurrency for decision passes.

    `launch` never blocks and never queues. When the window is full it cancels
    the oldest pass, because the oldest pass is by construction the one working
    on the most obsolete transcript.
    """

    def __init__(self, limit: int = MAX_IN_FLIGHT,
                 timeout_ms: int = DECISION_TIMEOUT_MS) -> None:
        self.limit = limit
        self.timeout_ms = timeout_ms
        self._passes: List[Pass] = []
        self.launched = 0
        self.cancelled = 0
        self.timed_out = 0
        self.stale_dropped = 0

    @property
    def active(self) -> List[Pass]:
        self._passes = [p for p in self._passes if not p.task.done()]
        return self._passes

    def launch(self, revision: int, coro: Awaitable) -> Pass:
        """Start a pass, evicting the oldest if the window is full.

        The coroutine is promoted to a Task immediately rather than being held
        and awaited inside the guard. If the guard is cancelled before it ever
        runs - which is exactly what eviction does - a bare coroutine would
        never be awaited, and Python would (rightly) warn about a leak.
        """
        while len(self.active) >= self.limit:
            oldest = min(self._passes, key=lambda p: p.revision)
            oldest.cancel()
            self.cancelled += 1
            self._passes.remove(oldest)

        inner = asyncio.ensure_future(coro)

        async def _guarded():
            try:
                return await asyncio.wait_for(inner, self.timeout_ms / 1000.0)
            except asyncio.TimeoutError:
                self.timed_out += 1
                logger.debug(f"decision pass r{revision} timed out")
                return None
            except asyncio.CancelledError:
                if not inner.done():
                    inner.cancel()
                raise

        task = asyncio.ensure_future(_guarded())
        entry = Pass(revision=revision, task=task, started=time.monotonic())
        self._passes.append(entry)
        self.launched += 1
        return entry

    def drop_stale(self, current_revision: int) -> int:
        """Cancel every pass older than the current revision."""
        dropped = 0
        for p in list(self._passes):
            if p.revision < current_revision:
                p.cancel()
                self._passes.remove(p)
                dropped += 1
        self.stale_dropped += dropped
        return dropped

    async def drain(self) -> None:
        for p in list(self._passes):
            p.cancel()
        if self._passes:
            await asyncio.gather(
                *(p.task for p in self._passes), return_exceptions=True
            )
        self._passes.clear()

    def stats(self) -> dict:
        return {
            "launched": self.launched,
            "cancelled": self.cancelled,
            "timed_out": self.timed_out,
            "stale_dropped": self.stale_dropped,
            "active": len(self.active),
        }
