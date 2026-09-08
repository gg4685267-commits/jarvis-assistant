"""Habit learning: notice what the user repeatedly does, propose it, wait.

Reads the timeline the perception runtime and task engine already write, finds
sequences that recur, and proposes them as routine *candidates*.

The hard rule: a learned pattern never becomes a running automation on its own.
Observation is cheap and reversible; execution is neither. Every candidate stops
at `proposed` until a person approves it, and approval creates an ordinary
automation rule that faces the same permission policy as everything else.

Detection is a frequent-sequence count over a sliding window, not a model. That
is deliberate - the signal here is repetition, which counting measures exactly,
and a heavier method would be harder to explain to the user whose behaviour it
is describing.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("jarvis.habits")

#: Events close together in time are treated as one episode of behaviour.
EPISODE_GAP = timedelta(minutes=8)

#: A sequence must recur at least this often before it is worth proposing.
MIN_OBSERVATIONS = 3

#: Sequence lengths considered. Two is usually coincidence; beyond four the
#: same routine rarely repeats identically enough to be recognised.
LENGTHS = (2, 3, 4)


class Status:
    PROPOSED = "proposed"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass
class Candidate:
    """A recurring pattern, and how confident we are that it is real."""

    signature: str
    steps: List[str]
    observations: int = 0
    status: str = Status.PROPOSED
    first_seen: datetime = field(default_factory=datetime.now)
    last_seen: datetime = field(default_factory=datetime.now)
    id: str = ""
    name: str = ""

    def __post_init__(self):
        self.id = self.id or f"h{abs(hash(self.signature)) % 10**8:08d}"
        self.name = self.name or " then ".join(self.steps[:4])

    @property
    def confidence(self) -> float:
        """Grows with repetition and saturates - never reaches certainty.

        Capped below 1.0 on purpose: this is evidence of a habit, not proof of
        intent, and the number is shown to the user when they are asked to
        approve it.
        """
        return round(min(0.95, self.observations / (self.observations + 4.0)), 2)

    @property
    def approved(self) -> bool:
        return self.status == Status.APPROVED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "signature": self.signature,
            "steps": self.steps,
            "observations": self.observations,
            "confidence": self.confidence,
            "status": self.status,
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
        }

    def to_rule(self, action=None):
        """Turn an approved habit into a real automation rule.

        This is the arrow that makes learning mean anything: without it,
        approval only flips a database flag. The rule it produces is an ordinary
        one - same triggers, same permission policy, same emergency stop - so a
        learned routine can never do something a typed request could not.

        Deliberately conservative in three ways:

        - Only an *approved* candidate converts. Detection alone never arms
          anything.
        - The trigger is the habit's own first step (the app the user opens),
          so the routine fires in the situation it was learned in.
        - Without an explicit action it defaults to *suggesting* the remaining
          steps rather than performing them. A pattern in a log is evidence of
          what someone did, not a mandate to do it for them.
        """
        from .automation.rules import Action, AppTrigger, Condition, Rule

        if not self.approved:
            raise ValueError(
                f"habit {self.id} is {self.status}; only an approved habit "
                "becomes an automation"
            )

        first = self.steps[0] if self.steps else ""
        kind, _, subject = first.partition(":")
        remaining = " then ".join(self.steps[1:]) or "no further steps"

        return Rule(
            name=f"habit: {self.name}"[:70],
            trigger=AppTrigger(app=subject or self.name, on="focus"),
            condition=Condition(weekdays_only=False),
            action=action
            or Action(
                request=(
                    f"The user usually does this next: {remaining}. "
                    f"Offer to do it; do not act without confirmation."
                )
            ),
            # Learned routines start quiet: a habit seen four times is not a
            # reason to interrupt someone every few minutes.
            cooldown_seconds=1800,
            enabled=True,
            max_failures=2,
        )

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Candidate":
        return cls(
            id=row["id"],
            name=row["name"],
            signature=row["signature"],
            steps=json.loads(row["steps"]),
            observations=row["observations"],
            status=row["status"],
            first_seen=datetime.fromisoformat(row["first_seen"]),
            last_seen=datetime.fromisoformat(row["last_seen"]),
        )


def episodes(events: Sequence[Dict[str, Any]], gap: timedelta = EPISODE_GAP) -> List[List[str]]:
    """Group timeline events into episodes of related activity.

    Events arrive newest-first from the timeline; behaviour reads oldest-first,
    so this reverses before grouping.
    """
    ordered = sorted(
        (e for e in events if e.get("ts") and e.get("subject")),
        key=lambda e: e["ts"],
    )

    grouped: List[List[str]] = []
    current: List[str] = []
    previous: Optional[datetime] = None

    for event in ordered:
        try:
            moment = datetime.fromisoformat(event["ts"])
        except (ValueError, TypeError):
            continue

        token = f"{event.get('kind')}:{_normalise(event['subject'])}"
        if previous is not None and moment - previous > gap:
            if len(current) > 1:
                grouped.append(current)
            current = []
        # Collapse immediate repeats: alt-tabbing twice is not two habits.
        if not current or current[-1] != token:
            current.append(token)
        previous = moment

    if len(current) > 1:
        grouped.append(current)
    return grouped


def _normalise(subject: str) -> str:
    """Reduce a subject to the part that repeats across days."""
    text = str(subject).split(" - ")[0].strip().lower()
    return text[:40]


def find_patterns(
    grouped: Sequence[Sequence[str]], min_observations: int = MIN_OBSERVATIONS
) -> List[Tuple[str, List[str], int]]:
    """Count recurring sub-sequences across episodes.

    A sequence is counted once per episode, so repeating something twice in one
    sitting does not look like a daily habit.
    """
    counts: Counter = Counter()
    for episode in grouped:
        seen_here = set()
        for length in LENGTHS:
            for start in range(len(episode) - length + 1):
                window = tuple(episode[start : start + length])
                if len(set(window)) < 2 or window in seen_here:
                    continue
                seen_here.add(window)
                counts[window] += 1

    patterns = [
        (" -> ".join(window), list(window), count)
        for window, count in counts.items()
        if count >= min_observations
    ]
    # Prefer longer, more frequent sequences: they describe the habit better.
    return sorted(patterns, key=lambda p: (p[2], len(p[1])), reverse=True)


class HabitLearner:
    """Finds candidate routines and holds them until a person decides."""

    def __init__(self, db_path: Path, memory=None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory = memory
        self._lock = threading.Lock()
        self.logger = logger
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS habits (
                        id TEXT PRIMARY KEY, name TEXT, signature TEXT UNIQUE,
                        steps TEXT, observations INTEGER, status TEXT,
                        first_seen TIMESTAMP, last_seen TIMESTAMP)"""
                )
        except Exception as e:
            self.logger.error(f"habit store init failed: {e}")

    # ---- learning ----------------------------------------------------------

    def observe(self, hours: int = 168, min_observations: int = MIN_OBSERVATIONS) -> List[Candidate]:
        """Scan recent activity and record any patterns found."""
        if self.memory is None:
            return []

        events = self.memory.timeline(
            limit=2000, since=datetime.now() - timedelta(hours=hours)
        )
        found = find_patterns(episodes(events), min_observations)

        candidates: List[Candidate] = []
        for signature, steps, count in found:
            candidates.append(self._upsert(Candidate(signature, steps, count)))

        if candidates:
            self.logger.info(f"{len(candidates)} habit candidate(s) from {len(events)} events")
        return candidates

    def _upsert(self, candidate: Candidate) -> Candidate:
        """Record a candidate, preserving any decision already made about it."""
        existing = self.by_signature(candidate.signature)
        if existing is not None:
            existing.observations = max(existing.observations, candidate.observations)
            existing.last_seen = datetime.now()
            self._write(existing)
            return existing

        self._write(candidate)
        if self.memory is not None:
            try:
                self.memory.record_event(
                    kind="habit", subject=f"candidate: {candidate.name}",
                    detail=f"{candidate.observations} observations",
                    payload=candidate.to_dict(),
                )
            except Exception as e:
                self.logger.debug(f"timeline write failed: {e}")
        return candidate

    def _write(self, candidate: Candidate) -> None:
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """INSERT INTO habits
                       (id,name,signature,steps,observations,status,first_seen,last_seen)
                       VALUES (?,?,?,?,?,?,?,?)
                       ON CONFLICT(signature) DO UPDATE SET
                         observations=excluded.observations,
                         status=excluded.status,
                         last_seen=excluded.last_seen""",
                    (candidate.id, candidate.name, candidate.signature,
                     json.dumps(candidate.steps), candidate.observations,
                     candidate.status, candidate.first_seen.isoformat(),
                     candidate.last_seen.isoformat()),
                )
        except Exception as e:
            self.logger.error(f"habit write failed: {e}")

    # ---- reading and deciding ----------------------------------------------

    def all(self, status: Optional[str] = None) -> List[Candidate]:
        query = "SELECT * FROM habits" + (" WHERE status = ?" if status else "")
        try:
            with self._connect() as conn:
                rows = conn.execute(query, (status,) if status else ()).fetchall()
                return sorted(
                    (Candidate.from_row(r) for r in rows),
                    key=lambda c: c.observations,
                    reverse=True,
                )
        except Exception as e:
            self.logger.error(f"habit read failed: {e}")
            return []

    def get(self, candidate_id: str) -> Optional[Candidate]:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM habits WHERE id = ?", (candidate_id,)
                ).fetchone()
                return Candidate.from_row(row) if row else None
        except Exception as e:
            self.logger.error(f"habit read failed: {e}")
            return None

    def by_signature(self, signature: str) -> Optional[Candidate]:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM habits WHERE signature = ?", (signature,)
                ).fetchone()
                return Candidate.from_row(row) if row else None
        except Exception as e:
            self.logger.error(f"habit read failed: {e}")
            return None

    def decide(self, candidate_id: str, approve: bool) -> Optional[Candidate]:
        """Approve or reject a candidate. Only a person calls this."""
        candidate = self.get(candidate_id)
        if candidate is None:
            return None

        candidate.status = Status.APPROVED if approve else Status.REJECTED
        self._write(candidate)
        self.logger.info(f"Habit {candidate.id} {candidate.status}: {candidate.name}")

        if self.memory is not None:
            try:
                self.memory.record_event(
                    kind="habit", subject=f"{candidate.status}: {candidate.name}",
                    detail=f"decided by user", payload=candidate.to_dict(),
                )
            except Exception as e:
                self.logger.debug(f"timeline write failed: {e}")
        return candidate

    def rules(self, action_for=None) -> List[Any]:
        """Automation rules for every approved habit.

        Called at startup so approved routines are armed for the session. A
        rejected or still-proposed candidate produces nothing.
        """
        built = []
        for candidate in self.all(status=Status.APPROVED):
            try:
                built.append(
                    candidate.to_rule(action_for(candidate) if action_for else None)
                )
            except Exception as e:
                self.logger.warning(f"could not arm habit {candidate.id}: {e}")
        if built:
            self.logger.info(f"{len(built)} approved habit(s) armed as automations")
        return built

    @staticmethod
    def suggestion(candidate: Candidate) -> str:
        """How the candidate is described when the user is asked about it."""
        return (
            f"You have done this {candidate.observations} times: "
            f"{candidate.name}. Shall I offer to do it for you? "
            f"(confidence {candidate.confidence:.0%}; nothing runs until you approve)"
        )
