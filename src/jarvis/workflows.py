"""Workflow learning: turn successful runs into reusable procedures.

A task that succeeded is evidence of how to do something. This abstracts the
concrete run into a parameterised procedure - literal paths and strings become
named variables - so the same shape can be replayed with different inputs.

Two deliberate limits:

- Only fully verified successes are learned. A run whose steps could not be
  confirmed is not a procedure, it is a guess.
- Replay re-executes through the normal ToolRunner, so every step faces the
  same permission gate and verification it did the first time. A learned
  workflow is a shortcut for the *planner*, never for the *policy*.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger("jarvis.workflows")

#: Argument values that look like inputs worth parameterising.
_PATHISH = re.compile(r"[\\/]|\.[a-z0-9]{1,5}$", re.I)


@dataclass
class WorkflowStep:
    tool: str
    args: Dict[str, Any]
    intent: str = ""
    expectation: Optional[str] = None


@dataclass
class Workflow:
    """A learned, replayable procedure."""

    name: str
    request: str
    steps: List[WorkflowStep] = field(default_factory=list)
    variables: Dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex[:8])
    created_at: datetime = field(default_factory=datetime.now)
    times_used: int = 0
    times_succeeded: int = 0
    source_task_id: Optional[str] = None

    @property
    def confidence(self) -> float:
        """Observed success rate. Unused workflows start optimistic but unproven."""
        if self.times_used == 0:
            return 0.5
        return self.times_succeeded / self.times_used

    @property
    def signature(self) -> str:
        """Tool sequence, used to recognise a repeat of the same procedure."""
        return " -> ".join(step.tool for step in self.steps)

    def render(self, values: Optional[Dict[str, Any]] = None) -> List[WorkflowStep]:
        """Concrete steps with variables substituted."""
        merged = {**self.variables, **(values or {})}
        rendered: List[WorkflowStep] = []
        for step in self.steps:
            args = {
                key: _substitute(value, merged) for key, value in step.args.items()
            }
            rendered.append(
                WorkflowStep(step.tool, args, step.intent, step.expectation)
            )
        return rendered

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "request": self.request,
            "signature": self.signature,
            "variables": self.variables,
            "steps": [
                {
                    "tool": s.tool,
                    "args": s.args,
                    "intent": s.intent,
                    "expectation": s.expectation,
                }
                for s in self.steps
            ],
            "times_used": self.times_used,
            "times_succeeded": self.times_succeeded,
            "confidence": round(self.confidence, 3),
            "created_at": self.created_at.isoformat(),
            "source_task_id": self.source_task_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Workflow":
        workflow = cls(
            name=data["name"],
            request=data.get("request", ""),
            id=data.get("id", uuid4().hex[:8]),
            variables=data.get("variables", {}),
            times_used=data.get("times_used", 0),
            times_succeeded=data.get("times_succeeded", 0),
            source_task_id=data.get("source_task_id"),
        )
        workflow.steps = [
            WorkflowStep(
                s["tool"], s.get("args", {}), s.get("intent", ""), s.get("expectation")
            )
            for s in data.get("steps", [])
        ]
        created = data.get("created_at")
        if created:
            try:
                workflow.created_at = datetime.fromisoformat(created)
            except ValueError:
                pass
        return workflow


def _substitute(value: Any, values: Dict[str, Any]) -> Any:
    """Replace {var} placeholders in a rendered argument."""
    if not isinstance(value, str):
        return value
    for name, replacement in values.items():
        value = value.replace("{" + name + "}", str(replacement))
    return value


def abstract(task) -> Optional[Workflow]:
    """Turn a verified successful task into a parameterised workflow.

    Returns None when the task is not safe to learn from: unsuccessful,
    empty, or containing a step whose effect could not be verified.
    """
    if task.status.value != "succeeded" or not task.steps:
        return None
    # `ok` only means the tool did not raise. On 2026-10-05 that let in a
    # double play_music, a "close all tabs" that only listed windows, and a
    # "send a WhatsApp text" that never sent - all "unverifiable", all saved.
    # The docstring always promised verified steps; now the code agrees.
    if not all(step.ok and step.verified for step in task.steps):
        return None

    workflow = Workflow(
        name=(task.intent or task.request)[:60],
        request=task.request,
        source_task_id=task.id,
    )

    counters: Dict[str, int] = {}
    for step in task.steps:
        args: Dict[str, Any] = {}
        for key, value in (step.args or {}).items():
            if _is_variable(key, value):
                counters[key] = counters.get(key, 0) + 1
                name = key if counters[key] == 1 else f"{key}_{counters[key]}"
                workflow.variables[name] = value
                args[key] = "{" + name + "}"
            else:
                args[key] = value

        workflow.steps.append(
            WorkflowStep(
                tool=step.tool,
                args=args,
                intent=step.intent,
                expectation=step.expectation,
            )
        )

    return workflow


def _is_variable(key: str, value: Any) -> bool:
    """Whether an argument looks like an input rather than a fixed choice."""
    if not isinstance(value, str) or not value.strip():
        return False
    if key in ("path", "source", "destination", "directory", "url", "query", "text"):
        return True
    return bool(_PATHISH.search(value)) and len(value) > 3


class WorkflowStore:
    """Durable workflow library."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS workflows (
                        id TEXT PRIMARY KEY,
                        name TEXT,
                        request TEXT,
                        signature TEXT,
                        data TEXT,
                        times_used INTEGER DEFAULT 0,
                        times_succeeded INTEGER DEFAULT 0,
                        created_at TIMESTAMP,
                        updated_at TIMESTAMP
                    );
                    CREATE INDEX IF NOT EXISTS idx_wf_sig ON workflows(signature);
                    """
                )
        except Exception as e:
            logger.error(f"workflow store init failed: {e}")

    def save(self, workflow: Workflow) -> Workflow:
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """INSERT INTO workflows
                       (id, name, request, signature, data, times_used,
                        times_succeeded, created_at, updated_at)
                       VALUES (?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(id) DO UPDATE SET
                         data=excluded.data,
                         times_used=excluded.times_used,
                         times_succeeded=excluded.times_succeeded,
                         updated_at=excluded.updated_at""",
                    (
                        workflow.id,
                        workflow.name,
                        workflow.request,
                        workflow.signature,
                        json.dumps(workflow.to_dict(), default=str),
                        workflow.times_used,
                        workflow.times_succeeded,
                        workflow.created_at.isoformat(),
                        datetime.now().isoformat(),
                    ),
                )
        except Exception as e:
            logger.error(f"workflow save failed: {e}")
        return workflow

    def all(self) -> List[Workflow]:
        try:
            with self._connect() as conn:
                return [
                    Workflow.from_dict(json.loads(row["data"]))
                    for row in conn.execute(
                        "SELECT data FROM workflows ORDER BY updated_at DESC"
                    ).fetchall()
                ]
        except Exception as e:
            logger.error(f"workflow read failed: {e}")
            return []

    def get(self, workflow_id: str) -> Optional[Workflow]:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT data FROM workflows WHERE id = ?", (workflow_id,)
                ).fetchone()
                return Workflow.from_dict(json.loads(row["data"])) if row else None
        except Exception as e:
            logger.error(f"workflow read failed: {e}")
            return None

    def by_signature(self, signature: str) -> Optional[Workflow]:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT data FROM workflows WHERE signature = ? LIMIT 1",
                    (signature,),
                ).fetchone()
                return Workflow.from_dict(json.loads(row["data"])) if row else None
        except Exception as e:
            logger.error(f"workflow read failed: {e}")
            return None

    def delete(self, workflow_id: str) -> bool:
        try:
            with self._lock, self._connect() as conn:
                return (
                    conn.execute(
                        "DELETE FROM workflows WHERE id = ?", (workflow_id,)
                    ).rowcount
                    > 0
                )
        except Exception as e:
            logger.error(f"workflow delete failed: {e}")
            return False


class WorkflowRecorder:
    """Learns from finished tasks and replays what it learned."""

    def __init__(self, store: WorkflowStore, memory=None):
        self.store = store
        self.memory = memory
        self.logger = logger

    def observe(self, task) -> Optional[Workflow]:
        """Learn from a task if it is worth learning from.

        A repeat of a known sequence updates that workflow's confidence rather
        than creating a duplicate, so the library reflects what actually works.
        """
        workflow = abstract(task)
        if workflow is None:
            return None

        existing = self.store.by_signature(workflow.signature)
        if existing is not None:
            existing.times_used += 1
            existing.times_succeeded += 1
            self.store.save(existing)
            self.logger.info(
                f"Workflow reinforced: {existing.name} "
                f"({existing.times_succeeded}/{existing.times_used})"
            )
            return existing

        workflow.times_used = 1
        workflow.times_succeeded = 1
        self.store.save(workflow)
        self.logger.info(f"Workflow learned: {workflow.name} [{workflow.signature}]")

        if self.memory is not None:
            try:
                self.memory.record_event(
                    kind="workflow",
                    subject=f"learned: {workflow.name}",
                    detail=workflow.signature,
                    payload=workflow.to_dict(),
                )
            except Exception as e:
                self.logger.debug(f"timeline write failed: {e}")

        return workflow

    async def replay(
        self,
        workflow: Workflow,
        actions,
        values: Optional[Dict[str, Any]] = None,
    ):
        """Re-run a learned workflow under the full permission boundary."""
        from .tasks.task import Step, Task

        steps = workflow.render(values)
        task = Task(request=f"replay workflow: {workflow.name}")
        task.intent = workflow.request
        task.steps = [
            Step(
                intent=step.intent or f"run {step.tool}",
                tool=step.tool,
                args=step.args,
                expectation=step.expectation,
                index=index,
            )
            for index, step in enumerate(steps)
        ]

        result = await actions.engine.run(task)

        workflow.times_used += 1
        if result.status.value == "succeeded":
            workflow.times_succeeded += 1
        self.store.save(workflow)

        return result
