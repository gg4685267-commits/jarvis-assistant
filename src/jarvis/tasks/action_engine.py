"""Assembles the action engine from its parts.

This is the seam between "understanding a request" and "doing it", and the one
place that wires policy, approval, audit, planning, execution and verification
together so callers (CLI, voice loop, agents) do not each rebuild it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional

from ..brain.models import build_default_router
from ..calibration.profile import UserProfile
from ..context.engine import ContextEngine
from ..events.bus import EventType, get_bus
from ..memory.store import MemoryStore
from ..metrics import Metrics
from ..permissions.audit import AuditLog
from ..permissions.confirmation import ConfirmationRequest, PermissionManager
from ..permissions.policy import EmergencyStop, PermissionPolicy
from ..tools.browser.session import BrowserSession
from ..tools.catalog import build_registry
from ..tools.registry import ToolRegistry
from ..tools.runner import ToolRunner
from ..verification.verifier import Verifier
from .engine import TaskEngine
from ..habits import HabitLearner
from ..workflows import WorkflowRecorder, WorkflowStore
from .store import TaskStore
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
        memory=None,
        bus=None,
        perception=None,
        enable_memory: bool = True,
    ):
        root = Path(project_root or Path.cwd())
        self.root = root
        self.profile = profile

        self.browser = BrowserSession(root / "data" / "browser-profile")
        self.perception = perception
        self.bus = bus if bus is not None else get_bus()

        # The model layer comes first: some tools (summarise) need the router,
        # so it must exist before the catalog is assembled. Provider-independent
        # by design - an explicit llm wins, else the router picks what is live.
        self.llm = llm if llm is not None else self._build_router(self.bus)

        self.registry = registry or build_registry(
            self.browser, include_browser=include_browser,
            llm=self.llm, perception=self.perception,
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

        self.metrics = Metrics()

        if memory is not None:
            self.memory = memory
        elif enable_memory:
            db = root / "data" / "memory.db"
            db.parent.mkdir(parents=True, exist_ok=True)
            self.memory = MemoryStore(db_path=str(db))
        else:
            self.memory = None

        self.task_store = TaskStore(root / "data" / "tasks.db")
        self.workflows = WorkflowStore(root / "data" / "workflows.db")
        self.recorder = WorkflowRecorder(self.workflows, memory=self.memory)
        self.habits = HabitLearner(root / "data" / "habits.db", memory=self.memory)

        # Perception is the live world-state source when one is supplied; the
        # context engine reads it instead of taking its own screenshots.
        self.context_engine = ContextEngine(
            memory=self.memory,
            perception=perception,
            profile=profile,
            project_root=root,
            bus=self.bus,
        )

        self.engine = TaskEngine(
            runner=self.runner,
            verifier=self.verifier,
            audit=self.audit,
            bus=self.bus,
            memory=self.memory,
            store=self.task_store,
            metrics=self.metrics,
        )

        self._planner = None

    def _build_router(self, bus):
        """Provider-independent router, built from config when available."""
        try:
            from ..config import Config

            config = Config(
                env_file=str(self.root / ".env"),
                config_file=str(self.root / "config" / "settings.yaml"),
            )
        except Exception:
            config = None
        return build_default_router(bus=bus, config=config)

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

    async def execute(
        self,
        request: str,
        context: Optional[str] = None,
        use_context_engine: bool = True,
    ) -> Task:
        """Plan and run a natural-language request.

        Context is assembled first so the planner sees the world (time, screen,
        recent activity, relevant memories) rather than only the sentence.
        """
        task = Task(request=request)
        self.engine.tasks[task.id] = task

        snapshot = None
        if context is None and use_context_engine:
            try:
                snapshot = await self.context_engine.build(
                    request=request, current_task=request
                )
                context = snapshot.render()
                self.engine.context = snapshot.to_dict()
            except Exception as e:
                logger.debug(f"context assembly failed: {e}")

        self.context_engine.add_turn("user", request)

        try:
            intent, steps = await self.planner.plan(request, context)
        except Exception as e:
            task.intent = ""
            task.fail(f"could not plan this request: {e}")
            self.audit.record(event="plan_failed", task_id=task.id, detail=str(e))
            self.metrics.record_planner_error()
            await self._emit(
                EventType.TASK_FAILED,
                {"request": request, "stage": "planning", "error": str(e)},
                task.id,
            )
            self.task_store.save(task, self.engine.context)
            if self.memory is not None:
                await self.memory.record_task(task, self.engine.context)
            return task

        task.intent = intent
        task.steps = steps
        self.audit.record(
            event="plan_created",
            task_id=task.id,
            detail=f"{len(steps)} steps: " + "; ".join(s.tool for s in steps),
        )
        await self._emit(
            EventType.PLAN_CREATED,
            {
                "request": request,
                "intent": intent,
                "steps": [{"tool": s.tool, "intent": s.intent} for s in steps],
            },
            task.id,
        )

        result = await self.engine.run(task)
        self.context_engine.add_turn(
            "jarvis", f"{result.status.value}: {result.intent or request}"
        )

        # A verified success is evidence of how to do this; learn it.
        try:
            learned = self.recorder.observe(result)
            if learned is not None:
                await self._emit(
                    EventType.MEMORY_UPDATED,
                    {"kind": "workflow", "workflow": learned.name,
                     "confidence": learned.confidence},
                    task.id,
                )
        except Exception as e:
            logger.debug(f"workflow learning failed: {e}")

        return result

    async def _emit(self, event_type, payload: dict, task_id: Optional[str] = None):
        if self.bus is None:
            return
        try:
            await self.bus.emit(
                event_type, payload, source="action_engine", task_id=task_id
            )
        except Exception as e:
            logger.debug(f"emit failed: {e}")

    # ---- recall ------------------------------------------------------------

    def steer(self, task_id: str, instruction: str):
        """Correct a task while it is running.

        Returns the task so the caller can see what was preserved. Steering a
        finished task is refused rather than silently ignored - the user needs
        to know their correction arrived too late to matter.
        """
        task = self.engine.get(task_id)
        if task is None:
            raise KeyError(f"no task {task_id}")
        if not task.status.active:
            raise ValueError(
                f"task {task_id} already {task.status.value}; nothing left to steer"
            )

        # The engine replans through the planner, which is built lazily.
        if self.engine.planner is None and self.llm is not None:
            self.engine.planner = self.planner

        task.steer(instruction)
        logger.info(f"Steer queued for {task_id}: {instruction!r}")
        return task

    def active_tasks(self) -> List[Task]:
        """Tasks still running - what a bare "stop" or correction refers to."""
        return [t for t in self.engine.tasks.values() if t.status.active]

    async def read_screen(self) -> dict:
        """Answer a "what is on my screen?" style question from live state."""
        if self.perception is None or not hasattr(self.perception, "read_screen"):
            return {"summary": "screen perception is not running", "observation": ""}
        return await self.perception.read_screen()

    def what_changed(self, seconds: float = 60.0) -> str:
        if self.perception is None or not hasattr(self.perception, "what_changed"):
            return "screen perception is not running"
        return self.perception.what_changed(seconds)

    async def what_was_i_doing(self, hours: int = 12) -> dict:
        """Reconstruct recent work from timeline, tasks, memory and context."""
        from ..recall import reconstruct

        return await reconstruct(self, hours=hours)

    async def continue_my_work(self) -> dict:
        """Identify unfinished work and what it would take to resume it."""
        from ..recall import resumable

        return await resumable(self)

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
