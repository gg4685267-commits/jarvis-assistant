"""The reflex arc: observe, guess, warm. Never act.

This is Tier 1. It sits in front of everything expensive and answers one
question - *what is about to be needed* - in time for something slow to be
started early. Opening a socket, spawning a process, pre-encoding a prompt
prefix: all reversible, all wasted harmlessly if the guess was wrong.

The boundary is absolute and enforced structurally rather than by policy:
`ReflexEngine` has no reference to the action engine, no tool registry, and
no method that runs anything. Warmers are callables the caller registers, and
a warmer that does something irreversible is a bug in the caller, which is why
`warm()` documents the contract and the tests assert nothing was executed.

Collecting training data is part of the loop. `observe()` returns a guess;
`confirm()` records what actually happened. Those pairs are the dataset, and
without the second call the first never improves - a reflex arc that is never
told it was wrong is just a random number generator with good manners.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..fastpath.intents import Intent
from ..fastpath.latency import LatencyTracker
from .net import Prediction, ReflexModel
from .peer import PeerBus
from .vector import ReflexState

logger = logging.getLogger("jarvis.reflex.engine")

#: A warmer is given the predicted label and prepares for it. It must be
#: cheap, idempotent, and harmless when the prediction turns out wrong.
Warmer = Callable[[Intent], None]

#: Span names for the latency report.
SPAN_PREDICT = "reflex_predict"
SPAN_WARM = "reflex_warm"

#: Training pairs below this count are not worth fitting on; the net will
#: memorise them and report a beautiful loss that means nothing.
MIN_TRAINING_SAMPLES = 20


@dataclass
class ReflexStats:
    observations: int = 0
    predictions: int = 0
    warmed: int = 0
    correct: int = 0
    confirmed: int = 0

    @property
    def accuracy(self) -> float:
        return (self.correct / self.confirmed) if self.confirmed else 0.0

    @property
    def coverage(self) -> float:
        """How often the net had an opinion at all."""
        return (self.predictions / self.observations) if self.observations else 0.0

    def describe(self) -> str:
        return (
            f"{self.observations} observed, {self.predictions} predicted "
            f"({self.coverage:.0%} coverage), {self.correct}/{self.confirmed} "
            f"correct ({self.accuracy:.0%})"
        )


class ReflexEngine:
    """Tier 1. Reads state, predicts a tool, warms it. Executes nothing."""

    def __init__(
        self,
        model: Optional[ReflexModel] = None,
        peers: Optional[PeerBus] = None,
        tracker: Optional[LatencyTracker] = None,
    ) -> None:
        self.model = model
        self.peers = peers or PeerBus()
        self.tracker = tracker or LatencyTracker()
        self.stats = ReflexStats()
        self._warmers: Dict[Intent, List[Warmer]] = {}
        self._samples: List[Tuple[ReflexState, Intent]] = []
        self._pending: Optional[Tuple[ReflexState, Optional[Prediction]]] = None

    # ---- wiring -------------------------------------------------------------

    def on_warm(self, intent: Intent, warmer: Warmer) -> None:
        """Register preparation for `intent`.

        The warmer must be safe to run for something the user never asked for.
        Opening a connection qualifies. Sending a message does not.
        """
        self._warmers.setdefault(intent, []).append(warmer)

    def enrich(self, state: ReflexState, peer_id: str = "") -> ReflexState:
        """Fill the peer fields from the bus, or leave them at zero.

        Deliberately not silent about absence: when there is no fresh peer
        state the fields stay false/None, which is what the net was trained
        against on a machine with no peer.
        """
        peer = self.peers.state_of(peer_id) if peer_id else None
        if peer is None:
            return state
        state.peer_speaking = peer.speaking
        state.peer_last_action = peer.last_action
        if peer.repo_dirty:
            state.repo_dirty = True
        return state

    # ---- the loop -----------------------------------------------------------

    def observe(self, state: ReflexState, *, warm: bool = True) -> Optional[Prediction]:
        """One pass of the arc. Returns the guess, or None when there isn't one."""
        self.stats.observations += 1

        if self.model is None or not self.model.fitted:
            self._pending = (state, None)
            return None

        started = time.perf_counter()
        prediction = self.model.predict(state)
        self.tracker.record(SPAN_PREDICT, (time.perf_counter() - started) * 1000.0)

        self._pending = (state, prediction)
        if prediction is None:
            return None

        self.stats.predictions += 1
        if warm:
            self._warm(prediction.label)
        return prediction

    def _warm(self, label: Intent) -> None:
        warmers = self._warmers.get(label, [])
        if not warmers:
            return
        started = time.perf_counter()
        for warmer in warmers:
            try:
                warmer(label)
            except Exception:  # a failed warm must never fail the request
                logger.exception("warmer for %s failed", label.value)
        self.tracker.record(SPAN_WARM, (time.perf_counter() - started) * 1000.0)
        self.stats.warmed += 1

    def confirm(self, actual: Intent, state: Optional[ReflexState] = None) -> None:
        """Record what the user actually wanted. This is the training signal."""
        pending = self._pending
        if state is None and pending is None:
            return

        observed_state = state if state is not None else pending[0]
        self._samples.append((observed_state, actual))

        if pending is not None and pending[1] is not None:
            self.stats.confirmed += 1
            if pending[1].label is actual:
                self.stats.correct += 1
        self._pending = None

    # ---- training -----------------------------------------------------------

    @property
    def samples(self) -> Sequence[Tuple[ReflexState, Intent]]:
        return tuple(self._samples)

    def ready_to_train(self) -> bool:
        return len(self._samples) >= MIN_TRAINING_SAMPLES

    def train(self, *, force: bool = False, **kwargs) -> Optional[float]:
        """Fit on what has been collected. None when there is not enough yet."""
        if self.model is None:
            return None
        if not force and not self.ready_to_train():
            logger.info(
                "not training: %d samples, want %d",
                len(self._samples),
                MIN_TRAINING_SAMPLES,
            )
            return None
        return self.model.fit(self._samples, **kwargs)

    def report(self) -> Dict[str, object]:
        spans = self.tracker.summary() if hasattr(self.tracker, "summary") else {}
        return {
            "stats": self.stats.describe(),
            "samples": len(self._samples),
            "fitted": bool(self.model and self.model.fitted),
            "peer_connected": self.peers.connected,
            "spans": spans,
        }
