"""Lightweight prediction over signals the system already records.

There is no model here and there does not need to be one. The useful
predictions in a personal assistant are boringly statistical: this person
opens the same three applications in the same order most weekday mornings,
and after opening the editor they nearly always open the terminal. Counting
is enough, and counting is auditable in a way an embedding is not - every
prediction carries the observations that produced it.

Three sources, deliberately combined rather than blended into one score:

    SEQUENCE  what usually follows what          (A -> B, measured)
    TIME      what usually happens around now    (hour + weekday buckets)
    ROUTINE   an approved multi-step habit       (from optimize.routines)

The hard rule, enforced in code and in the tests: **a prediction is not an
authorization**. `Prediction` has no execute method, the predictor has no
handle on the action engine, and confidence has no threshold above which
something runs on its own. The only bridge from prediction to action is a
suggestion a person accepts.

Predictions also expire. A guess about what someone wants at 09:15 is worth
nothing at 16:00, and a stale suggestion is worse than none - it makes the
assistant look like it is not paying attention.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("jarvis.predict")

#: Below this many observations a pattern is a coincidence, not a habit.
MIN_EVIDENCE = 3
#: Confidence can never reach certainty; behaviour is not deterministic.
MAX_CONFIDENCE = 0.9
#: How long a prediction stays worth acting on.
DEFAULT_TTL_MINUTES = 45


class PredictionKind(str, Enum):
    NEXT_APPLICATION = "next_application"
    NEXT_TOOL = "next_tool"
    TIME_OF_DAY = "time_of_day"
    ROUTINE = "routine"


@dataclass(frozen=True)
class Signal:
    """One observed thing, at a time. The only input this module takes."""

    at: datetime
    kind: str  # "app" | "tool" | "task" | "workflow"
    subject: str

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.subject}"


@dataclass(frozen=True)
class Evidence:
    """Why a prediction was made, in terms a person can check."""

    source: str
    detail: str
    occurrences: int

    def describe(self) -> str:
        return f"{self.detail} ({self.occurrences}x, from {self.source})"


@dataclass
class Prediction:
    """A guess with a shelf life. Notably: no way to run itself."""

    action: str
    confidence: float
    evidence: Tuple[Evidence, ...]
    expires_at: datetime
    kind: PredictionKind = PredictionKind.NEXT_APPLICATION
    subject: str = ""

    def expired(self, now: Optional[datetime] = None) -> bool:
        return (now or datetime.now()) >= self.expires_at

    def suggestion(self) -> str:
        """Phrased as an offer, because that is all it may ever be."""
        return f"Want me to {self.action}?"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "kind": self.kind.value,
            "subject": self.subject,
            "confidence": round(self.confidence, 3),
            "evidence": [e.describe() for e in self.evidence],
            "expires_at": self.expires_at.isoformat(),
        }


def _confidence(hits: int, total: int) -> float:
    """Observed rate, damped so a 2-for-2 streak does not read as certainty."""
    if total <= 0:
        return 0.0
    # Additive smoothing against a prior of "no idea", then capped.
    return min(MAX_CONFIDENCE, (hits + 0.5) / (total + 2.0))


class Predictor:
    """Counts what follows what, and what happens when."""

    def __init__(
        self,
        *,
        ttl_minutes: int = DEFAULT_TTL_MINUTES,
        min_evidence: int = MIN_EVIDENCE,
        routines: Any = None,
        preferences: Any = None,
    ):
        self.ttl = timedelta(minutes=ttl_minutes)
        self.min_evidence = min_evidence
        #: Optional collaborators. Both are read-only here - prediction never
        #: writes preferences or approves routines.
        self.routines = routines
        self.preferences = preferences
        self.logger = logger

        self._history: List[Signal] = []
        self._followers: Dict[str, Counter] = defaultdict(Counter)
        self._totals: Counter = Counter()
        self._by_slot: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        self._slot_totals: Counter = Counter()

    # ---- learning ----------------------------------------------------------

    def observe(self, signal: Signal) -> None:
        """Record one event. Cheap enough to call from the event bus."""
        if self._history:
            previous = self._history[-1]
            # Only chain events close enough together to be the same session.
            if signal.at - previous.at <= timedelta(minutes=30):
                self._followers[previous.key][signal.key] += 1
                self._totals[previous.key] += 1

        slot = (signal.at.weekday(), signal.at.hour)
        self._by_slot[slot][signal.key] += 1
        self._slot_totals[slot] += 1

        self._history.append(signal)
        del self._history[:-500]

    def observe_all(self, signals: Sequence[Signal]) -> None:
        for signal in signals:
            self.observe(signal)

    # ---- predicting --------------------------------------------------------

    def predict(self, *, now: Optional[datetime] = None, limit: int = 3) -> List[Prediction]:
        """Everything worth suggesting right now, most confident first."""
        now = now or datetime.now()
        predictions: List[Prediction] = []

        predictions.extend(self._from_sequence(now))
        predictions.extend(self._from_time(now))
        predictions.extend(self._from_routines(now))

        predictions.sort(key=lambda p: p.confidence, reverse=True)
        return [p for p in predictions if not p.expired(now)][:limit]

    def _from_sequence(self, now: datetime) -> List[Prediction]:
        if not self._history:
            return []
        last = self._history[-1]
        # A sequence prediction is about what follows *that* event, so it ages
        # from when the event happened. Measuring the shelf life from the query
        # instead would make every guess permanently fresh, which is how an
        # assistant ends up suggesting the morning routine at midnight.
        if now - last.at > self.ttl:
            return []

        followers = self._followers.get(last.key)
        total = self._totals.get(last.key, 0)
        if not followers or total < self.min_evidence:
            return []

        key, hits = followers.most_common(1)[0]
        if hits < self.min_evidence:
            return []

        kind, _, subject = key.partition(":")
        return [
            Prediction(
                action=self._phrase(kind, subject),
                subject=subject,
                kind=PredictionKind.NEXT_TOOL if kind == "tool" else PredictionKind.NEXT_APPLICATION,
                confidence=_confidence(hits, total),
                evidence=(
                    Evidence("sequence", f"{subject!r} usually follows {last.subject!r}", hits),
                ),
                expires_at=last.at + self.ttl,
            )
        ]

    def _from_time(self, now: datetime) -> List[Prediction]:
        slot = (now.weekday(), now.hour)
        counts = self._by_slot.get(slot)
        total = self._slot_totals.get(slot, 0)
        if not counts or total < self.min_evidence:
            return []

        key, hits = counts.most_common(1)[0]
        if hits < self.min_evidence:
            return []

        kind, _, subject = key.partition(":")
        day = now.strftime("%A")
        return [
            Prediction(
                action=self._phrase(kind, subject),
                subject=subject,
                kind=PredictionKind.TIME_OF_DAY,
                confidence=_confidence(hits, total),
                evidence=(
                    Evidence("time", f"{subject!r} around {now.hour:02d}:00 on a {day}", hits),
                ),
                expires_at=now + self.ttl,
            )
        ]

    def _from_routines(self, now: datetime) -> List[Prediction]:
        """Approved routines only - a suggested one is not yet the user's."""
        if self.routines is None:
            return []
        try:
            candidates = self.routines.suggest()
        except Exception as e:
            self.logger.debug(f"routine source unavailable: {e}")
            return []

        out: List[Prediction] = []
        for routine in candidates:
            stage = getattr(routine.stage, "value", str(routine.stage))
            if stage not in ("approved", "automated"):
                continue
            out.append(
                Prediction(
                    action=f"run your {routine.name!r} routine",
                    subject=routine.name,
                    kind=PredictionKind.ROUTINE,
                    confidence=min(MAX_CONFIDENCE, float(routine.confidence)),
                    evidence=(
                        Evidence("routine", f"{routine.trigger}", routine.evidence_count),
                    ),
                    expires_at=now + self.ttl,
                )
            )
        return out

    def _phrase(self, kind: str, subject: str) -> str:
        if kind == "app":
            return f"open {subject}"
        if kind == "tool":
            return f"run {subject}"
        if kind == "workflow":
            return f"replay the {subject!r} workflow"
        return f"pick up {subject}"

    # ---- the boundary ------------------------------------------------------

    def suggest(self, *, now: Optional[datetime] = None, limit: int = 3) -> List[str]:
        """Predictions as offers. This is the only output that reaches the user."""
        return [p.suggestion() for p in self.predict(now=now, limit=limit)]

    def stats(self) -> Dict[str, Any]:
        return {
            "observations": len(self._history),
            "sequences": len(self._followers),
            "time_slots": len(self._slot_totals),
            "min_evidence": self.min_evidence,
        }
