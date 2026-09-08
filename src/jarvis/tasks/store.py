"""Durable task state.

The task engine keeps tasks in a process-local dict, which is fine until the
process dies mid-task and takes the record of what it was doing with it. This
persists the live state after every step so a restart can answer "what was
running, and how far did it get?".

Deliberately not a queue or a resume-executor: replaying a half-finished
sequence of side-effecting actions without human judgement is exactly the kind
of autonomy this project gates. This records; resuming is a decision the user
makes.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("jarvis.tasks.store")


class TaskStore:
    """Crash-durable snapshots of in-flight and finished tasks."""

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
                    CREATE TABLE IF NOT EXISTS live_tasks (
                        task_id TEXT PRIMARY KEY,
                        request TEXT,
                        intent TEXT,
                        status TEXT,
                        state TEXT,
                        context TEXT,
                        updated_at TIMESTAMP,
                        created_at TIMESTAMP
                    );
                    CREATE INDEX IF NOT EXISTS idx_live_status ON live_tasks(status);
                    """
                )
        except Exception as e:
            logger.error(f"Task store init failed: {e}")

    def save(self, task, context: Optional[Dict[str, Any]] = None) -> None:
        """Snapshot a task. Called after every step transition."""
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """INSERT INTO live_tasks
                       (task_id, request, intent, status, state, context,
                        updated_at, created_at)
                       VALUES (?,?,?,?,?,?,?,?)
                       ON CONFLICT(task_id) DO UPDATE SET
                         intent=excluded.intent,
                         status=excluded.status,
                         state=excluded.state,
                         context=COALESCE(excluded.context, live_tasks.context),
                         updated_at=excluded.updated_at""",
                    (
                        task.id,
                        task.request,
                        task.intent,
                        task.status.value,
                        json.dumps(self._serialize(task), default=str),
                        json.dumps(context, default=str) if context else None,
                        datetime.now().isoformat(),
                        (task.created_at or datetime.now()).isoformat(),
                    ),
                )
        except Exception as e:
            logger.debug(f"Task snapshot failed for {task.id}: {e}")

    @staticmethod
    def _serialize(task) -> Dict[str, Any]:
        """Full step-level state, including args, so it is genuinely resumable."""
        payload = task.to_dict()
        payload["steps"] = [
            {
                "index": step.index,
                "intent": step.intent,
                "tool": step.tool,
                "args": step.args,
                "expectation": step.expectation,
                "status": step.status.value,
                "attempts": step.attempts,
                "verification": step.verification,
                "observation": step.result.observation if step.result else None,
                "error": step.result.error if step.result else None,
            }
            for step in task.steps
        ]
        payload["started_at"] = (
            task.started_at.isoformat() if task.started_at else None
        )
        payload["finished_at"] = (
            task.finished_at.isoformat() if task.finished_at else None
        )
        return payload

    def get(self, task_id: str) -> Optional[Dict[str, Any]]:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM live_tasks WHERE task_id = ?", (task_id,)
                ).fetchone()
                return self._row(row) if row else None
        except Exception as e:
            logger.error(f"Task read failed: {e}")
            return None

    def interrupted(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Tasks left mid-flight - the ones a crash or kill interrupted.

        A task still marked running or planning when nothing is running means
        the process died before it finished.
        """
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """SELECT * FROM live_tasks
                       WHERE status IN ('running','planning','pending','awaiting_approval')
                       ORDER BY updated_at DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
                return [self._row(r) for r in rows]
        except Exception as e:
            logger.error(f"Interrupted read failed: {e}")
            return []

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM live_tasks ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                return [self._row(r) for r in rows]
        except Exception as e:
            logger.error(f"Recent read failed: {e}")
            return []

    @staticmethod
    def _row(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        for key in ("state", "context"):
            if data.get(key):
                try:
                    data[key] = json.loads(data[key])
                except json.JSONDecodeError:
                    pass
        return data

    def purge(self, task_id: str) -> bool:
        try:
            with self._lock, self._connect() as conn:
                cursor = conn.execute(
                    "DELETE FROM live_tasks WHERE task_id = ?", (task_id,)
                )
                return cursor.rowcount > 0
        except Exception as e:
            logger.error(f"Purge failed: {e}")
            return False
