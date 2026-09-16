"""Assembles the action engine from its parts.

This is the seam between "understanding a request" and "doing it", and the one
place that wires policy, approval, audit, planning, execution and verification
together so callers (CLI, voice loop, agents) do not each rebuild it.
"""

from __future__ import annotations

import logging
import time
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
from .task import Step, Task
from ..control.channels import build_controller
from ..fastpath.intents import Intent
from ..fastpath.latency import LatencyTracker
from ..fastpath.router import FastPathRouter, Tier
from ..graph.contacts import load_contacts
from ..graph.people import PersonRegistry
from ..reflex.engine import ReflexEngine
from ..reflex.vector import ReflexState
from ..taste.context import PreferenceContext
from ..ui.hub import Phase, TelemetryHub, get_hub
from ..taste.model import PreferenceStore
from ..taste.observer import BehaviourObserver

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
        people: Optional[PersonRegistry] = None,
        telemetry: Optional[TelemetryHub] = None,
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

        # The fast path answers routine commands with no model call at all;
        # the latency tracker is what proves it. Taste sits above memory and
        # only ever adds a compact, relevant block to the planner's context.
        #
        # The contact book is attached only when it actually holds someone.
        # An empty book resolves every name to UNKNOWN, which would turn each
        # "message X" into "I don't have a contact called X" - a confident
        # refusal built from no information. With no contacts configured the
        # router keeps its old behaviour and lets the planner try.
        self.people = load_contacts(root) if people is None else people
        self.latency = LatencyTracker()
        self.fastpath = FastPathRouter(people=self.people or None)

        # The reflex arc observes every request and predicts nothing until it
        # has been trained. Wiring it now is what starts collecting the real
        # `confirm()` data that training needs; it holds no tool registry and
        # cannot execute anything it guesses.
        self.reflex = ReflexEngine(tracker=self.latency)

        # The HUD's feed. Publishing to nobody is a few dict copies, and the
        # hub drops frames rather than waiting for a watcher - so nothing
        # here can slow a turn, whether a HUD is attached or not.
        self.telemetry: TelemetryHub = telemetry if telemetry is not None else get_hub()
        self.taste = PreferenceStore(db_path=str(root / "data" / "taste.db"))
        self.taste_observer = BehaviourObserver(self.taste)
        self.taste_context = PreferenceContext(self.taste)

        # Dual control: the same tools, chosen so the user's cursor and
        # keyboard are the last resort rather than the default.
        self.controller = build_controller(self.runner)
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
        started = time.perf_counter()

        # The reflex arc sees the request before anything is decided about it.
        # Untrained it returns None and costs a vector build; trained it warms
        # whatever it expects to be needed. Either way it never acts.
        reflex_state = self._reflex_state(request)
        try:
            self.reflex.observe(reflex_state)
        except Exception as e:
            logger.debug(f"reflex observation skipped: {e}")

        self._telemetry(Phase.PERCEIVE, detail=request[:80])

        # Deterministic first: a known intent with a registered tool never
        # waits on context assembly or a model. Everything else still goes
        # through the same engine, verifier and permission gate below.
        with self.latency.span("intent_detection"):
            route = self.fastpath.route(request, known_workflows=self._workflow_names())

        self._telemetry(
            Phase.REASON,
            intent=route.intent.value,
            tier=route.tier.value,
            spans=self._recent_spans(),
        )

        # What the classifier settled on is the training signal. It is the
        # classifier's label, not proven ground truth - a net trained on it
        # learns to anticipate the regex layer, which is the point (it is the
        # thing being pre-warmed) but is not the same as learning the user.
        # UNKNOWN is excluded because `vector.LABELS` has no slot for it.
        if route.intent is not Intent.UNKNOWN:
            try:
                self.reflex.confirm(route.intent, reflex_state)
            except Exception as e:
                logger.debug(f"reflex confirmation skipped: {e}")

        if (
            route.tier is Tier.DIRECT
            and route.tool_name
            and self.registry.get_tool(route.tool_name) is not None
        ):
            return await self._execute_direct(task, route, started)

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
            taste = self.taste_context.for_request(request)
            if taste:
                context = (context + chr(10) * 2 + taste) if context else taste
        except Exception as e:
            logger.debug(f"taste context skipped: {e}")

        try:
            with self.latency.span("planner"):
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
        self.latency.record("time_to_verified_result", (time.perf_counter() - started) * 1000)
        self._observe_taste(result)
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

    async def _execute_direct(self, task: Task, route, started: float) -> Task:
        """Run a fast-path route as a one-step task: no context, no planner."""
        task.intent = route.reason
        task.steps = [Step(intent=route.reason, tool=route.tool_name, args=dict(route.tool_args))]
        self.context_engine.add_turn("user", task.request)
        self._telemetry(
            Phase.MUTATE,
            intent=route.intent.value,
            tier=route.tier.value,
            spans=self._recent_spans(),
            detail=route.tool_name or "",
        )
        self.audit.record(
            event="fast_path",
            task_id=task.id,
            detail=f"{route.intent.value} -> {route.tool_name} (no model call)",
        )
        await self._emit(
            EventType.PLAN_CREATED,
            {
                "request": task.request,
                "intent": task.intent,
                "steps": [{"tool": route.tool_name, "intent": route.reason}],
                "fast_path": True,
            },
            task.id,
        )
        result = await self.engine.run(task)
        elapsed = (time.perf_counter() - started) * 1000
        self.latency.record("fast_path", elapsed)
        self.latency.record("time_to_verified_result", elapsed)
        self._observe_taste(result)
        self.context_engine.add_turn(
            "jarvis", f"{result.status.value}: {result.intent or task.request}"
        )
        return result

    def _workflow_names(self) -> List[str]:
        try:
            return [w.name for w in self.workflows.all()]
        except Exception:
            return []

    def _telemetry(
        self,
        phase: "Phase",
        *,
        intent: str = "",
        tier: str = "",
        spans: Optional[dict] = None,
        detail: str = "",
    ) -> None:
        """Publish one HUD frame. Never blocks, never raises into the turn.

        The hub drops frames rather than waiting for a watcher, so this stays
        a few dict copies whether a HUD is attached or not. Wrapped anyway:
        the display is the least important thing in this method's call
        stack, and it must not be able to fail a task.
        """
        try:
            self.telemetry.publish(
                phase, intent=intent, tier=tier, spans=spans, detail=detail
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"telemetry publish skipped: {e}")

    def _recent_spans(self) -> dict:
        """Latest p50 per span, small enough to put on the wire every frame."""
        try:
            return {
                name: stats["p50"] for name, stats in self.latency.summary().items()
            }
        except Exception:
            return {}

    def observe_route(self, request: str, intent: Optional[Intent]) -> None:
        """Record a reflex sample for a request that skipped `execute`.

        The voice loop sends an already-resolved DIRECT route straight to
        `run_tool`, which is the whole point of the fast path - and it means
        the cheapest, most frequent commands would produce no training data
        at all, leaving the net with samples only from the slow requests it
        is least useful for.

        Observing costs a vector build and predicts nothing until trained.
        Nothing here can act: this records, it does not route.
        """
        if intent is None or intent is Intent.UNKNOWN:
            return
        try:
            state = self._reflex_state(request)
            self.reflex.observe(state)
            self.reflex.confirm(intent, state)
        except Exception as e:
            logger.debug(f"reflex route observation skipped: {e}")

    def _reflex_state(self, request: str) -> ReflexState:
        """A snapshot for the reflex arc, cheap enough to sit on the fast path.

        Only already-cached perception is read - the last screen observation
        the governor happened to take. Taking a fresh screenshot here would
        cost more than everything the fast path saves, to fill one slot of a
        49-wide vector.
        """
        app = ""
        try:
            world = getattr(self.perception, "world", None)
            screen = getattr(world, "screen", None) if world is not None else None
            app = getattr(screen, "active_app", "") or ""
        except Exception:
            app = ""
        return ReflexState(active_app=str(app), utterance_prefix=request[:40])

    def _observe_taste(self, task: Task) -> None:
        """Verified successes are evidence of taste; failures teach nothing."""
        try:
            for step in task.completed_steps():
                self.taste_observer.on_tool_used(step.tool)
                if step.tool == "open_application" and step.args.get("name"):
                    self.taste_observer.on_app_opened(str(step.args["name"]))
                elif step.tool == "browser_navigate" and step.args.get("url"):
                    self.taste_observer.on_site_visited(str(step.args["url"]))
        except Exception as e:
            logger.debug(f"taste observation skipped: {e}")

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
