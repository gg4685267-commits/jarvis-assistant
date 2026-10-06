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
from .task import Step, Task, TaskStatus
from ..control.channels import build_controller
from ..fastpath.intents import Intent
from ..fastpath.latency import LatencyTracker
from ..fastpath.router import FastPathRouter, Tier
from ..graph.contacts import load_contacts
from ..graph.people import PersonRegistry
from ..reflex.engine import ReflexEngine
from ..interaction.graph import InteractionGraph
from ..interaction.resolver import ContextualResolver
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
        phone=None,
        enable_phone: bool = True,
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

        # Macros run each step through this engine's own policy-checked path.
        macro_tool = self.registry.get_tool("run_macro")
        if macro_tool is not None and hasattr(macro_tool, "bind"):
            macro_tool.bind(self.run_tool)

        self.policy = PermissionPolicy.from_profile(profile)
        self._apply_configured_automation(root)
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

        # The Recent Interaction Graph, and the resolver that reads it. Built
        # before the router because the router takes the resolver: without one
        # "call him" has nothing to resolve against and routes to CLARIFY.
        #
        # Persisted, so a restart does not forget who was just messaged - the
        # single fact the whole contextual-call feature turns on.
        self.interactions = InteractionGraph(
            db_path=str(root / "data" / "interactions.db"),
            memory=self.memory,
        )
        self.resolver = ContextualResolver(
            self.interactions, people=self.people or None
        )

        auto_send = bool(
            "send_message" in getattr(self.policy, "trusted_automation", frozenset())
        )
        self.fastpath = FastPathRouter(
            people=self.people or None,
            resolver=self.resolver,
            auto_send_messages=auto_send,
        )

        # The phone leg. Absent by default on a machine with no adb - and
        # `build_phone_tools` returns nothing in that case, so the planner is
        # never offered a tool that cannot run.
        self.phone = phone
        self.call_lane = None
        self.notifications = None
        if enable_phone:
            self._build_phone_leg(root)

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
        #: Pattern memory + warming (predict/anticipate.py). Attached by the
        #: runtime; None in tests and the CLI, where nothing should warm.
        self.anticipator = None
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

    def _apply_configured_automation(self, root: Path) -> None:
        """Let `config/settings.yaml` supply `security.trusted_automation`.

        The calibrated profile and `settings.yaml` are two separate stores and
        `PermissionPolicy.from_profile` reads only the first. Without this the
        setting would sit in the file looking effective and change nothing -
        the worst kind of security configuration, because it reads as applied.

        The profile wins when it has an answer: it is per-operator calibration,
        and a file checked into a repository must not quietly override what a
        person said during setup. `settings.yaml` is the fallback.

        A hard-denied capability listed here is dropped with a warning, exactly
        as `from_profile` does - configuration cannot unlock the one list that
        nothing may unlock.
        """
        if self.policy.trusted_automation:
            return  # the profile already spoke

        try:
            from ..config import Config
            from ..permissions.policy import HARD_DENIED_CATEGORIES

            config = Config(
                env_file=str(root / ".env"),
                config_file=str(root / "config" / "settings.yaml"),
            )
            configured = config.get("security.trusted_automation", []) or []
        except Exception as e:
            logger.debug(f"trusted automation not read from settings: {e}")
            return

        if isinstance(configured, str):
            configured = [configured]
        named = {str(c).strip() for c in configured if str(c).strip()}
        if not named:
            return

        for refused in named & HARD_DENIED_CATEGORIES:
            logger.warning(
                f"{refused!r} is hard-denied and cannot be granted trusted "
                "automation; ignoring that entry"
            )

        allowed = frozenset(named) - HARD_DENIED_CATEGORIES
        if allowed:
            self.policy.trusted_automation = allowed
            logger.info(
                "trusted automation enabled for: " + ", ".join(sorted(allowed))
            )

    def _build_phone_leg(self, root: Path) -> None:
        """Attach the phone bridge, notification pipeline and call fast lane.

        Every failure here is survivable and none of them may stop startup:
        the assistant without a phone is a smaller assistant, the assistant
        that refuses to boot because adb is missing is a broken one. Same
        reasoning as `load_contacts` being total.
        """
        try:
            from ..notifications.pipeline import NotificationPipeline
            from ..phone.bridge import PhoneBridge
            from ..phone.calls import CallFastLane, CallProfile
            from ..tools.phone import build_phone_tools
        except Exception as e:  # pragma: no cover - import guard
            logger.debug(f"phone leg unavailable: {e}")
            return

        try:
            self.notifications = NotificationPipeline(people=self.people or None)
            if self.phone is None:
                self.phone = PhoneBridge(
                    graph=self.interactions,
                    bus=self.bus,
                    audit=self.audit,
                    latency=self.latency,
                    notifications=self.notifications,
                )
            else:
                # An injected bridge (the tests) still gets the live graph and
                # pipeline, or its events would land nowhere.
                if self.phone.graph is None:
                    self.phone.graph = self.interactions
                if self.phone.notifications is None:
                    self.phone.notifications = self.notifications

            self.call_lane = CallFastLane(
                self.phone,
                resolver=self.resolver,
                people=self.people or None,
                graph=self.interactions,
                latency=self.latency,
                profile=self._call_profile(),
            )

            if not self.phone.adb.available:
                # No adb on this machine. The bridge and lane still exist and
                # are inspectable, but the tools are NOT registered - see
                # `tools/base.py` on why a tool whose dependency is absent is
                # worse than a missing one.
                logger.info("adb not installed; phone tools not registered")
                return

            tools = build_phone_tools(
                self.phone,
                lane=self.call_lane,
                pipeline=self.notifications,
                confirm_calls="place_call" not in self.policy.trusted_automation,
                # Already checked above, against this bridge's own client
                # rather than the host PATH - which is what lets a test drive
                # an injected fake device through the real registration path.
                require_adb=False,
            )
            for tool in tools:
                self.registry.register(tool)
            if tools:
                logger.info(f"registered {len(tools)} phone tool(s)")
        except Exception as e:
            logger.warning(f"phone leg not attached: {e}")
            self.call_lane = None

    def _call_profile(self):
        """§28C's speaker/mute behaviour, from the profile rather than guessed."""
        from ..phone.calls import CallProfile

        def pref(key: str, default: bool) -> bool:
            if self.profile is None:
                return default
            value = self.profile.get("phone", key, None)
            return default if value is None else bool(value)

        return CallProfile(
            speaker=pref("speaker_on_call", True),
            mute=pref("mute_on_call", True),
        )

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

        # CLARIFY carries a written question and needs no model. Before this,
        # the tier was produced by the router and consumed by nothing: the
        # question was discarded and the request fell through to the planner,
        # which on a machine with no model simply failed. §28A depends on
        # "Rahul or Aman?" actually reaching the user, so it is handled here.
        if route.tier is Tier.CLARIFY and route.question:
            return await self._execute_clarify(task, route, started)

        if (
            route.tier is Tier.DIRECT
            and route.tool_name == "whatsapp_send"
            and self.registry.get_tool("whatsapp_send") is None
            and self.registry.get_tool("whatsapp_desktop_send") is not None
        ):
            # No WhatsApp bridge installed: the desktop app, addressed by the
            # contact's phone number - never the planner typing into WhatsApp
            # Web (what happened on 2026-10-04), never "whichever chat is open".
            route.tool_name = "whatsapp_desktop_send"
            route.tool_args = {"recipient": route.tool_args.get("recipient", ""),
                               "message": route.tool_args.get("message", "")}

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
        self.record_interaction(result, route)
        self._observe_taste(result)
        self.context_engine.add_turn(
            "jarvis", f"{result.status.value}: {result.intent or task.request}"
        )
        return result

    async def _execute_clarify(self, task: Task, route, started: float) -> Task:
        """Put the router's one short question to the user. No model call."""
        task.intent = route.reason
        task.ask(route.question)
        elapsed = (time.perf_counter() - started) * 1000
        self.latency.record("clarify", elapsed)
        self.context_engine.add_turn("user", task.request)
        self.context_engine.add_turn("jarvis", route.question)
        self.audit.record(
            event="clarify",
            task_id=task.id,
            detail=f"{route.intent.value}: {route.question} ({route.reason})",
        )
        self._telemetry(
            Phase.REASON,
            intent=route.intent.value,
            tier=route.tier.value,
            detail=route.question,
        )
        await self._emit(
            EventType.CONFIRMATION_REQUIRED,
            {
                "request": task.request,
                "question": route.question,
                "intent": route.intent.value,
                "reason": route.reason,
                "recipient": route.recipient,
            },
            task.id,
        )
        self.task_store.save(task, self.engine.context)
        return task

    def record_interaction(self, task: Task, route=None) -> None:
        """Note what JARVIS just did, so the next sentence can refer to it.

        §16's "call him" after "who messaged me?" needs the assistant's own
        actions in the graph, not only the phone's observations. Without this,
        JARVIS sending a message would leave `last_message_sent` untouched and
        "call the person I just messaged" would reach for the phone's copy or
        for nothing at all.
        """
        try:
            from ..interaction.events import (
                Direction,
                EventKind,
                InteractionEvent,
                Source,
                summarize,
            )

            recipient = getattr(route, "recipient", None) if route else None
            intent = getattr(route, "intent", None)
            failed = task.status in (
                TaskStatus.FAILED, TaskStatus.TIMEOUT, TaskStatus.BLOCKED
            )

            if recipient and intent is not None and intent.value == "send_message"                     and not failed:
                body = (route.tool_args or {}).get("message") or ""
                summary, redacted = summarize(body)
                self.interactions.record(
                    InteractionEvent(
                        kind=EventKind.MESSAGE_SENT,
                        source=Source.JARVIS,
                        entity=recipient,
                        direction=Direction.OUTGOING,
                        application="whatsapp",
                        confidence=1.0,
                        content_summary=summary,
                        redacted=redacted,
                    )
                )
                self.resolver.set_focus(recipient)
                return

            self.interactions.record(
                InteractionEvent(
                    kind=EventKind.ACTION_FAILED if failed else EventKind.ACTION_PERFORMED,
                    source=Source.JARVIS,
                    entity=recipient,
                    application=(route.tool_name if route else None),
                    direction=Direction.NEUTRAL,
                    confidence=1.0,
                    content_summary=task.intent or task.request[:60],
                    redacted=False,
                    meta={"task_id": task.id, "status": task.status.value},
                )
            )
            if recipient:
                self.resolver.set_focus(recipient)
        except Exception as e:
            logger.debug(f"interaction not recorded: {e}")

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
        """Verified successes are evidence of taste; failures teach nothing.

        The same verified steps feed the pattern memory (`anticipator`, set by
        the runtime): tool names and app names only, never the request text.
        """
        try:
            for step in task.completed_steps():
                self.taste_observer.on_tool_used(step.tool)
                if self.anticipator is not None:
                    self.anticipator.observe("tool", step.tool)
                if step.tool == "open_application" and step.args.get("name"):
                    self.taste_observer.on_app_opened(str(step.args["name"]))
                    if self.anticipator is not None:
                        self.anticipator.observe("app", str(step.args["name"]))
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

    def cancel_running(self, reason: str = "user requested") -> int:
        """Cancel running tasks without latching the emergency stop."""
        cancelled = self.engine.cancel_all()
        self.audit.record(event="tasks_cancelled", detail=f"{reason}; cancelled {cancelled} task(s)")
        return cancelled

    def resume(self) -> None:
        self.estop.reset()
        self.audit.record(event="emergency_stop_cleared")

    def pending_approvals(self) -> List[ConfirmationRequest]:
        return list(self.permissions.get_pending_requests().values())

    async def close(self) -> None:
        await self.browser.close()
