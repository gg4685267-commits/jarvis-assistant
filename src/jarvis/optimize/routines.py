"""Routine learning: turn an observed habit into an approved automation.

`jarvis.automation.rules` already lets a user hand-author "when X, do Y".
This module is upstream of that: it watches what a person actually does -
opens VS Code, opens a project, opens a terminal, runs the tests, every
weekday around 09:15 - and, once that shape has repeated enough to be more
than coincidence, offers to package it as a Routine.

The whole point is the gap between "noticed" and "automated". A pattern that
happened once is not a habit. A habit is not consent. So a Routine climbs a
ladder of stages, and the last two rungs - APPROVED and AUTOMATED - are only
ever reached by an explicit human call: `approve()` then `activate()`. There
is no path from a merely-detected pattern to a running automation that does
not pass through both. `to_workflow()` is the bridge into the existing
workflow engine, reusing `jarvis.workflows.Workflow` rather than inventing a
second notion of "a saved procedure".
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from ..workflows import Workflow, WorkflowStep

logger = logging.getLogger("jarvis.optimize")

#: Consecutive observed events more than this far apart (minutes) start a new
#: session - two unrelated things done hours apart are not one routine.
MAX_GAP_MINUTES = 45
#: How tightly session start times must cluster to count as "a similar time
#: of day".
MAX_TIME_SPREAD_MINUTES = 120
#: Recurrences required before a detected sequence becomes nameable at all.
CANDIDATE_THRESHOLD = 3
#: Recurrences required before a candidate is worth surfacing for approval.
SUGGESTED_THRESHOLD = 5

_WEEKDAY_NAMES = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
)

RoutineEvent = Tuple[datetime, str, str]


class RoutineStage(str, Enum):
    """Where a routine sits on the path from noise to running automation."""

    OBSERVED = "observed"
    PATTERN = "pattern"
    CANDIDATE = "candidate"
    SUGGESTED = "suggested"
    APPROVED = "approved"
    AUTOMATED = "automated"


class RoutineNotApproved(Exception):
    """Raised when activation (or export) is attempted before `approve()`."""


@dataclass
class Routine:
    """A candidate, or approved, recurring sequence of actions."""

    name: str
    trigger: str
    steps: Tuple[Tuple[str, str], ...]
    stage: RoutineStage = RoutineStage.OBSERVED
    confidence: float = 0.0
    evidence_count: int = 0
    approved_at: Optional[datetime] = None
    approved_by: Optional[str] = None


def _describe_days(weekdays: Set[int]) -> str:
    if weekdays <= {0, 1, 2, 3, 4}:
        return "weekdays" if len(weekdays) > 1 else _WEEKDAY_NAMES[next(iter(weekdays))]
    if weekdays <= {5, 6}:
        return "weekends" if len(weekdays) > 1 else _WEEKDAY_NAMES[next(iter(weekdays))]
    return "most days"


class RoutineLearner:
    """Observes timestamped events and detects recurring, time-anchored sequences."""

    def __init__(self) -> None:
        self._events: List[RoutineEvent] = []
        self._routines: Dict[str, Routine] = {}
        self._rejected: Set[str] = set()

    def observe(self, event: RoutineEvent) -> None:
        """Record one observed event: `(timestamp, kind, subject)`."""
        ts, kind, subject = event
        self._events.append((ts, str(kind), str(subject)))

    # ---- detection -------------------------------------------------------

    def _sessions(self) -> List[List[RoutineEvent]]:
        """Group observed events into same-day bursts separated by a real gap."""
        sessions: List[List[RoutineEvent]] = []
        for record in sorted(self._events, key=lambda e: e[0]):
            ts = record[0]
            if sessions:
                prev_ts = sessions[-1][-1][0]
                gap_ok = (ts - prev_ts).total_seconds() <= MAX_GAP_MINUTES * 60
                if gap_ok and prev_ts.date() == ts.date():
                    sessions[-1].append(record)
                    continue
            sessions.append([record])
        return [s for s in sessions if len(s) >= 2]

    def detect(self) -> List[Routine]:
        """Find sequences that recur at a similar time on similar days.

        A sequence must recur at least `CANDIDATE_THRESHOLD` times, with
        session start times clustered within `MAX_TIME_SPREAD_MINUTES`, before
        it is surfaced as a Routine at all - one occurrence never becomes one.
        """
        groups: Dict[Tuple[str, ...], List[List[RoutineEvent]]] = defaultdict(list)
        for session in self._sessions():
            seq = tuple(f"{kind}:{subject}" for _, kind, subject in session)
            groups[seq].append(session)

        surfaced: List[Routine] = []
        for seq, sessions in groups.items():
            name = " -> ".join(seq)
            if name in self._rejected:
                continue

            starts = [s[0][0] for s in sessions]
            minutes = [t.hour * 60 + t.minute for t in starts]
            spread = max(minutes) - min(minutes) if len(minutes) > 1 else 0
            clustered = [
                (s, m) for s, m in zip(sessions, minutes)
                if abs(m - (sum(minutes) / len(minutes))) <= MAX_TIME_SPREAD_MINUTES
            ] if spread > MAX_TIME_SPREAD_MINUTES else list(zip(sessions, minutes))

            count = len(clustered)
            if count < CANDIDATE_THRESHOLD:
                continue

            weekdays = {s[0][0].weekday() for s, _ in clustered}
            avg_minute = round(sum(m for _, m in clustered) / count)
            trigger = f"~{avg_minute // 60:02d}:{avg_minute % 60:02d} on {_describe_days(weekdays)}"
            steps = tuple((kind, subject) for _, kind, subject in clustered[-1][0])

            existing = self._routines.get(name)
            stage = (
                RoutineStage.SUGGESTED if count >= SUGGESTED_THRESHOLD
                else RoutineStage.CANDIDATE
            )
            if existing is not None and existing.stage in (
                RoutineStage.APPROVED, RoutineStage.AUTOMATED,
            ):
                # Approval is a one-way door; new evidence never demotes it.
                stage = existing.stage

            routine = Routine(
                name=name,
                trigger=trigger,
                steps=steps,
                stage=stage,
                confidence=min(0.95, round(0.3 + 0.12 * count, 3)),
                evidence_count=count,
                approved_at=existing.approved_at if existing else None,
                approved_by=existing.approved_by if existing else None,
            )
            self._routines[name] = routine
            surfaced.append(routine)

        surfaced.sort(key=lambda r: r.evidence_count, reverse=True)
        return surfaced

    def suggest(self) -> List[Routine]:
        """Routines that have earned enough recurrence to ask the user about."""
        self.detect()
        return [
            r for r in self._routines.values()
            if r.stage in (RoutineStage.SUGGESTED, RoutineStage.APPROVED, RoutineStage.AUTOMATED)
        ]

    # ---- human decisions ---------------------------------------------------

    def approve(self, name: str, by: str = "user") -> Routine:
        """Explicit consent. Required before a routine can ever be activated."""
        routine = self._routines.get(name)
        if routine is None:
            raise KeyError(f"no routine named {name!r}")
        routine.stage = RoutineStage.APPROVED
        routine.approved_at = datetime.now()
        routine.approved_by = by
        logger.info(f"Routine approved: {name!r} (by {by})")
        return routine

    def reject(self, name: str) -> None:
        """Discard a routine and stop it from being re-suggested."""
        self._rejected.add(name)
        self._routines.pop(name, None)
        logger.info(f"Routine rejected: {name!r}")

    def activate(self, name: str) -> Routine:
        """Turn an approved routine live. Never reachable without `approve()` first."""
        routine = self._routines.get(name)
        if routine is None:
            raise KeyError(f"no routine named {name!r}")
        if routine.stage not in (RoutineStage.APPROVED, RoutineStage.AUTOMATED):
            raise RoutineNotApproved(
                f"routine {name!r} is {routine.stage.value}, not approved; "
                "call approve() before activate()"
            )
        routine.stage = RoutineStage.AUTOMATED
        logger.info(f"Routine activated: {name!r}")
        return routine

    def to_workflow(self, routine: Routine) -> Workflow:
        """Convert an approved routine into the existing replayable Workflow shape."""
        if routine.stage not in (RoutineStage.APPROVED, RoutineStage.AUTOMATED):
            raise RoutineNotApproved(
                f"routine {routine.name!r} is {routine.stage.value}, not approved; "
                "call approve() before to_workflow()"
            )
        steps = [
            WorkflowStep(
                tool=kind,
                args={"subject": subject},
                intent=f"{kind} {subject}",
            )
            for kind, subject in routine.steps
        ]
        return Workflow(
            name=routine.name[:60],
            request=f"routine: {routine.trigger}",
            steps=steps,
        )
