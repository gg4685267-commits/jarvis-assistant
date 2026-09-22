"""Task and step state.

A task owns its cancellation token and the record of every step attempted, so
`jarvis task status` can report what actually happened rather than a guess, and
`jarvis task cancel` has something concrete to signal.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from ..tools.base import ToolResult


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    DENIED = "denied"


class TaskStatus(str, Enum):
    """Where a task is. A long task is rarely simply "running": it spends most
    of its life waiting for something, and saying which thing is what lets the
    user (and the runtime) decide whether to wait, steer, or intervene."""

    PENDING = "pending"
    PLANNING = "planning"
    RUNNING = "running"
    WAITING_FOR_TOOL = "waiting_for_tool"
    WAITING_FOR_USER = "waiting_for_user"
    AWAITING_APPROVAL = "awaiting_approval"
    STEERED = "steered"
    RECOVERING = "recovering"
    PAUSED = "paused"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    #: §12 of the phone brief names these two separately from FAILED, and it
    #: is right to: "it did not work" and "it never answered" and "the system
    #: refused" have different remedies, and collapsing them loses the one the
    #: user needs. Terminal, like the three above.
    TIMEOUT = "timeout"
    BLOCKED = "blocked"

    #: Every state that means the task is over. Named so `active` and
    #: `Task.is_terminal` cannot drift apart - they did not share a list
    #: before, and a new member added to one would have been missed by the
    #: other.
    @property
    def active(self) -> bool:
        return self not in TERMINAL_STATUSES


#: Defined after the enum because it references its members.
TERMINAL_STATUSES = frozenset(
    {
        TaskStatus.SUCCEEDED,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
        TaskStatus.TIMEOUT,
        TaskStatus.BLOCKED,
    }
)


@dataclass
class Step:
    """One planned action."""

    intent: str
    tool: str
    args: Dict[str, Any] = field(default_factory=dict)
    #: what must be true afterwards, checked by the verifier
    expectation: Optional[str] = None
    status: StepStatus = StepStatus.PENDING
    result: Optional[ToolResult] = None
    attempts: int = 0
    verification: Optional[str] = None
    index: int = 0
    #: Set once a recovery attempt has been made, bounding it to one per step.
    recovered: bool = False
    diagnosis: Optional[str] = None
    repairs: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == StepStatus.SUCCEEDED

    @property
    def verified(self) -> bool:
        """Whether a checker actually confirmed this step against the world.

        `ok` only says the step was not marked failed; most tools have no
        checker and come back UNVERIFIABLE. Conflating the two lets JARVIS
        claim it verified work it merely attempted, which is the one kind of
        dishonesty that makes every other report untrustworthy.
        """
        return self.ok and (self.verification or "").startswith("confirmed")

    def describe(self) -> str:
        return f"{self.index + 1}. {self.intent} [{self.tool}]"

    def summary(self) -> str:
        marks = {
            StepStatus.SUCCEEDED: "ok",
            StepStatus.FAILED: "FAILED",
            StepStatus.DENIED: "denied",
            StepStatus.SKIPPED: "skipped",
            StepStatus.RUNNING: "running",
            StepStatus.PENDING: "pending",
        }
        line = f"{self.describe()} - {marks[self.status]}"
        if self.result and self.result.observation:
            line += f" ({self.result.observation})"
        elif self.result and self.result.error:
            line += f" ({self.result.error})"
        return line


@dataclass
class Steer:
    """A correction the user gave while the task was already running."""

    instruction: str
    at: datetime = field(default_factory=datetime.now)
    applied_at_step: int = 0
    outcome: str = "pending"


@dataclass
class Task:
    """A user request being carried out.

    Carries its own goal and constraints rather than relying on the prompt that
    started it, so a restart - or a correction halfway through - has something
    durable to reason about.
    """

    request: str
    id: str = field(default_factory=lambda: str(uuid4())[:8])
    status: TaskStatus = TaskStatus.PENDING
    intent: str = ""
    steps: List[Step] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    error: Optional[str] = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    #: What the user is actually trying to achieve, separate from the words
    #: they used. Survives steering; the request does not.
    goal: str = ""
    #: Accumulated restrictions ("only files from this week"). Constraints are
    #: added by steering and never silently dropped.
    constraints: List[str] = field(default_factory=list)
    steering: List[Steer] = field(default_factory=list)
    #: Set from outside the engine while a task runs; consumed between steps.
    pending_steer: Optional[str] = None
    #: The one short question standing between this task and execution. Set by
    #: the CLARIFY tier, which costs no model call because the question is
    #: already written - see `FastPathRouter._decide_call`.
    question: Optional[str] = None

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def current_step(self) -> Optional[Step]:
        for step in self.steps:
            if step.status == StepStatus.RUNNING:
                return step
        return None

    @property
    def completed_steps(self) -> List[Step]:
        return [s for s in self.steps if s.status != StepStatus.PENDING]

    @property
    def duration_ms(self) -> Optional[float]:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds() * 1000
        return None

    def cancel(self) -> None:
        self.cancel_event.set()

    @property
    def completed_work(self) -> List[Step]:
        """Steps already done. Steering must never discard these."""
        return [s for s in self.steps if s.status == StepStatus.SUCCEEDED]

    @property
    def remaining(self) -> List[Step]:
        return [s for s in self.steps if s.status == StepStatus.PENDING]

    def steer(self, instruction: str) -> Steer:
        """Queue a correction. Applied between steps, not mid-action."""
        self.pending_steer = instruction
        record = Steer(
            instruction=instruction, applied_at_step=len(self.completed_work)
        )
        self.steering.append(record)
        return record

    def brief(self) -> str:
        """What the planner needs to continue this task, and nothing more."""
        lines = [f"Goal: {self.goal or self.request}"]
        if self.constraints:
            lines.append("Constraints: " + "; ".join(self.constraints))
        done = self.completed_work
        if done:
            lines.append(
                "Already done: "
                + "; ".join(f"{s.intent} [{s.tool}]" for s in done[-6:])
            )
        return "\n".join(lines)

    def start(self) -> None:
        self.status = TaskStatus.RUNNING
        self.started_at = datetime.now()

    def succeed(self) -> None:
        self.status = TaskStatus.SUCCEEDED
        self.finished_at = datetime.now()

    def fail(self, error: str) -> None:
        self.status = TaskStatus.FAILED
        self.error = error
        self.finished_at = datetime.now()

    def mark_cancelled(self) -> None:
        self.status = TaskStatus.CANCELLED
        self.finished_at = datetime.now()

    def ask(self, question: str) -> None:
        """Stop and put one question to the user. Not a failure.

        WAITING_FOR_USER rather than FAILED because nothing went wrong: the
        system knows exactly what it needs and has asked for it. Reporting
        "failed" here would train the user to ignore failures.
        """
        self.question = question
        self.status = TaskStatus.WAITING_FOR_USER
        self.finished_at = datetime.now()

    def mark_timeout(self, detail: str = "") -> None:
        self.status = TaskStatus.TIMEOUT
        self.error = detail or "timed out"
        self.finished_at = datetime.now()

    def mark_blocked(self, detail: str = "") -> None:
        self.status = TaskStatus.BLOCKED
        self.error = detail or "blocked by policy or permission"
        self.finished_at = datetime.now()

    def report(self) -> str:
        """Human-readable account of what happened. Never claims more than it did."""
        lines = [f"Task {self.id}: {self.request}", f"Status: {self.status.value}"]
        if self.intent:
            lines.append(f"Intent: {self.intent}")
        if self.question:
            lines.append(f"Waiting on: {self.question}")

        if self.steps:
            lines.append("Steps:")
            lines.extend(f"  {s.summary()}" for s in self.steps)

        succeeded = sum(1 for s in self.steps if s.ok)
        if self.steps:
            lines.append(f"{succeeded}/{len(self.steps)} steps succeeded")
        if self.error:
            lines.append(f"Error: {self.error}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "request": self.request,
            "status": self.status.value,
            "question": self.question,
            "intent": self.intent,
            "steps": [
                {
                    "intent": s.intent,
                    "tool": s.tool,
                    "status": s.status.value,
                    "attempts": s.attempts,
                    "observation": s.result.observation if s.result else None,
                    "error": s.result.error if s.result else None,
                }
                for s in self.steps
            ],
            "error": self.error,
            "duration_ms": self.duration_ms,
        }
