"""Multi-step task execution with observation, verification, and recovery.

The loop per step is:

    execute -> observe -> verify -> (retry | stop) -> next

Two rules keep this honest:

1. A step is only SUCCEEDED if verification did not contradict it.
2. Retries only happen when retrying is safe. An action that may have partially
   happened, or that needed approval, is never silently repeated.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Dict, List, Optional

from ..permissions.audit import AuditLog
from ..tools.base import ExecutionStatus, ToolContext
from ..tools.runner import ToolRunner
from ..verification.verifier import Verifier, VerificationOutcome
from .task import Step, StepStatus, Task, TaskStatus

logger = logging.getLogger("jarvis.tasks.engine")

#: Failures worth retrying: transient, and the action did not take effect.
RETRYABLE = frozenset({ExecutionStatus.TIMEOUT, ExecutionStatus.FAILED})

#: Tools that must never be retried automatically, because a "failure" may
#: still have changed something.
NEVER_RETRY = frozenset(
    {"delete_file", "move_file", "run_powershell", "browser_download", "close_application"}
)


class TaskEngine:
    """Runs a planned task to completion, or stops and explains why."""

    def __init__(
        self,
        runner: ToolRunner,
        verifier: Optional[Verifier] = None,
        audit: Optional[AuditLog] = None,
        max_retries: int = 2,
    ):
        self.runner = runner
        self.verifier = verifier or Verifier()
        self.audit = audit
        self.max_retries = max_retries
        self.tasks: Dict[str, Task] = {}
        self.logger = logger

    def get(self, task_id: str) -> Optional[Task]:
        return self.tasks.get(task_id)

    def active(self) -> List[Task]:
        return [t for t in self.tasks.values() if not t.is_terminal]

    def cancel(self, task_id: str) -> bool:
        task = self.tasks.get(task_id)
        if task is None or task.is_terminal:
            return False
        task.cancel()
        self.logger.warning(f"Task {task_id} cancellation requested")
        return True

    def cancel_all(self) -> int:
        running = self.active()
        for task in running:
            task.cancel()
        return len(running)

    async def run(self, task: Task) -> Task:
        """Execute every step, stopping at the first unrecoverable failure."""
        self.tasks[task.id] = task
        task.start()
        self._audit("task_started", task, detail=task.request)

        try:
            for step in task.steps:
                if task.cancelled:
                    self._mark_remaining_skipped(task)
                    task.mark_cancelled()
                    self._audit("task_cancelled", task)
                    return task

                await self._run_step(task, step)

                if step.status != StepStatus.SUCCEEDED:
                    self._mark_remaining_skipped(task)
                    reason = (
                        "cancelled"
                        if task.cancelled
                        else f"step {step.index + 1} ({step.tool}) {step.status.value}"
                    )
                    if task.cancelled:
                        task.mark_cancelled()
                    else:
                        detail = step.result.error if step.result else None
                        task.fail(f"{reason}: {detail}" if detail else reason)
                    self._audit("task_failed", task, detail=task.error)
                    return task

            task.succeed()
            self._audit("task_succeeded", task)
            return task

        except asyncio.CancelledError:
            self._mark_remaining_skipped(task)
            task.mark_cancelled()
            self._audit("task_cancelled", task)
            raise
        except Exception as e:
            self.logger.exception(f"Task {task.id} crashed")
            task.fail(f"{type(e).__name__}: {e}")
            self._audit("task_failed", task, detail=task.error)
            return task

    async def _run_step(self, task: Task, step: Step) -> None:
        ctx = ToolContext(task_id=task.id, cancel_event=task.cancel_event)

        for attempt in range(1, self.max_retries + 2):
            if task.cancelled:
                step.status = StepStatus.SKIPPED
                return

            step.status = StepStatus.RUNNING
            step.attempts = attempt

            result = await self.runner.execute(step.tool, step.args, ctx)
            step.result = result

            if result.status == ExecutionStatus.CANCELLED or task.cancelled:
                step.status = StepStatus.SKIPPED
                return

            if result.status == ExecutionStatus.DENIED:
                step.status = StepStatus.DENIED
                step.verification = "not attempted - you declined"
                return

            if result.status == ExecutionStatus.BLOCKED:
                step.status = StepStatus.FAILED
                step.verification = "refused by policy"
                return

            if result.ok:
                verification = self.verifier.verify(step.tool, step.args, result)
                step.verification = f"{verification.outcome.value}: {verification.detail}"

                if verification.contradicted:
                    # The tool claimed success but reality disagrees. Treat it
                    # as a failure rather than believing the tool.
                    self.logger.warning(
                        f"{step.tool} claimed success but {verification.detail}"
                    )
                    step.status = StepStatus.FAILED
                    if not self._can_retry(step, attempt):
                        return
                    continue

                step.status = StepStatus.SUCCEEDED
                return

            step.status = StepStatus.FAILED
            if not self._can_retry(step, attempt):
                return

            await asyncio.sleep(min(0.5 * attempt, 2.0))
            self.logger.info(
                f"Retrying step {step.index + 1} ({step.tool}), attempt {attempt + 1}"
            )

    def _can_retry(self, step: Step, attempt: int) -> bool:
        if attempt > self.max_retries:
            return False
        if step.tool in NEVER_RETRY:
            self.logger.info(f"Not retrying {step.tool}; it may have taken effect")
            return False
        if step.result and step.result.status not in RETRYABLE:
            return False
        return True

    @staticmethod
    def _mark_remaining_skipped(task: Task) -> None:
        for step in task.steps:
            if step.status == StepStatus.PENDING:
                step.status = StepStatus.SKIPPED

    def _audit(self, event: str, task: Task, detail: Optional[str] = None) -> None:
        if self.audit is None:
            return
        self.audit.record(
            event=event,
            task_id=task.id,
            status=task.status.value,
            detail=detail,
            duration_ms=task.duration_ms,
        )
