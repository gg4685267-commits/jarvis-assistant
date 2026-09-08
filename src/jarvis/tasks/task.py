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
    PENDING = "pending"
    PLANNING = "planning"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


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
class Task:
    """A user request being carried out."""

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

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def is_terminal(self) -> bool:
        return self.status in (
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        )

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

    def report(self) -> str:
        """Human-readable account of what happened. Never claims more than it did."""
        lines = [f"Task {self.id}: {self.request}", f"Status: {self.status.value}"]
        if self.intent:
            lines.append(f"Intent: {self.intent}")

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
