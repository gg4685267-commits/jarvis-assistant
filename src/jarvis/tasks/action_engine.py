"""Assembles the action engine from its parts.

This is the seam between "understanding a request" and "doing it", and the one
place that wires policy, approval, audit, planning, execution and verification
together so callers (CLI, voice loop, agents) do not each rebuild it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional

from ..calibration.profile import UserProfile
from ..permissions.audit import AuditLog
from ..permissions.confirmation import ConfirmationRequest, PermissionManager
from ..permissions.policy import EmergencyStop, PermissionPolicy
from ..tools.browser.session import BrowserSession
from ..tools.catalog import build_registry
from ..tools.registry import ToolRegistry
from ..tools.runner import ToolRunner
from ..verification.verifier import Verifier
from .engine import TaskEngine
from .task import Task

logger = logging.getLogger("jarvis.action")


class ActionEngine:
    """Everything needed to turn a sentence into verified actions."""

    def __init__(
        self,
        llm=None,
        profile: Optional[UserProfile] = None,
        project_root: Optional[Path] = None,
        confirmation_handler: Optional[Callable[[ConfirmationRequest], bool]] = None,
        registry: Optional[ToolRegistry] = None,
        include_browser: bool = True,
    ):
        root = Path(project_root or Path.cwd())
        self.profile = profile
        self.llm = llm

        self.browser = BrowserSession(root / "data" / "browser-profile")
        self.registry = registry or build_registry(
            self.browser, include_browser=include_browser
        )

        self.policy = PermissionPolicy.from_profile(profile)
        self.audit = AuditLog(root / "logs" / "audit.log")
        self.estop = EmergencyStop()

        timeout = int(
            profile.get("security", "confirmation_timeout_s", 60) if profile else 60
        )
        self.permissions = PermissionManager(
            confirmation_handler=confirmation_handler,
            confirmation_timeout_seconds=timeout,
        )

        self.runner = ToolRunner(
            registry=self.registry,
            policy=self.policy,
            permissions=self.permissions,
            audit=self.audit,
            emergency_stop=self.estop,
        )
        self.verifier = Verifier()
        self.engine = TaskEngine(
            runner=self.runner, verifier=self.verifier, audit=self.audit
        )

        self._planner = None

    @property
    def planner(self):
        """Built lazily so the engine is usable without an LLM."""
        if self._planner is None:
            if self.llm is None:
                raise RuntimeError(
                    "no LLM configured - planning needs LM Studio running"
                )
            from ..planner.planner import Planner

            self._planner = Planner(self.llm, self.registry)
        return self._planner

    def set_confirmation_handler(
        self, handler: Callable[[ConfirmationRequest], bool]
    ) -> None:
        self.permissions.confirmation_handler = handler

    async def execute(self, request: str, context: Optional[str] = None) -> Task:
        """Plan and run a natural-language request."""
        task = Task(request=request)
        self.engine.tasks[task.id] = task

        try:
            intent, steps = await self.planner.plan(request, context)
        except Exception as e:
            task.intent = ""
            task.fail(f"could not plan this request: {e}")
            self.audit.record(
                event="plan_failed", task_id=task.id, detail=str(e)
            )
            return task

        task.intent = intent
        task.steps = steps
        self.audit.record(
            event="plan_created",
            task_id=task.id,
            detail=f"{len(steps)} steps: " + "; ".join(s.tool for s in steps),
        )

        return await self.engine.run(task)

    async def run_tool(self, tool: str, args: dict) -> "ToolResult":  # noqa: F821
        """Execute a single tool directly, still under full policy."""
        from ..tools.base import ToolContext

        return await self.runner.execute(tool, args, ToolContext())

    def emergency_stop(self, reason: str = "user requested") -> int:
        """Halt everything. Returns how many running tasks were cancelled."""
        self.estop.engage(reason)
        cancelled = self.engine.cancel_all()
        self.audit.record(
            event="emergency_stop",
            detail=f"{reason}; cancelled {cancelled} task(s)",
        )
        return cancelled

    def resume(self) -> None:
        self.estop.reset()
        self.audit.record(event="emergency_stop_cleared")

    def pending_approvals(self) -> List[ConfirmationRequest]:
        return list(self.permissions.get_pending_requests().values())

    async def close(self) -> None:
        await self.browser.close()
