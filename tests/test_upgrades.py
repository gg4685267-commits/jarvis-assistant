"""Regression tests for the unified-path upgrade.

Every bug fixed and capability added in this pass has a test here. The theme
throughout: a component is only "wired" if the live path exercises it, so these
drive ActionEngine/TaskEngine rather than calling the new classes in isolation.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from jarvis.automation import (
    Action,
    AppTrigger,
    AutomationEngine,
    Condition,
    FileTrigger,
    Rule,
    TimeTrigger,
)
from jarvis.context.engine import Context, ContextEngine
from jarvis.core.types import MemoryEntry, RiskLevel
from jarvis.memory.embeddings import HashingEmbedder, cosine, tokenize
from jarvis.memory.store import MemoryStore
from jarvis.metrics import Metrics
from jarvis.tasks.action_engine import ActionEngine
from jarvis.tasks.store import TaskStore
from jarvis.tasks.task import Step, StepStatus, Task, TaskStatus
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.registry import ToolRegistry
from jarvis.tools.terminal.powershell import classify
from jarvis.workflows import WorkflowRecorder, WorkflowStore, abstract


# ---- fixtures --------------------------------------------------------------


class EchoTool(Tool):
    name = "echo"
    description = "echo a value back"
    risk = RiskLevel.SAFE
    category = "test"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    async def run(self, args, ctx):
        return ToolResult.success(
            self.name, output={"text": args["text"]}, observation=f"echoed {args['text']}"
        )


class FailingTool(Tool):
    name = "always_fails"
    description = "fails every time"
    risk = RiskLevel.SAFE
    category = "test"
    parameters = {"type": "object", "properties": {}, "required": []}

    async def run(self, args, ctx):
        return ToolResult.failure(self.name, "nope")


class StubPlanner:
    """Returns a fixed plan, standing in for the model."""

    def __init__(self, steps, intent="do the thing"):
        self.steps = steps
        self.intent = intent
        self.seen_context = None

    async def plan(self, request, context=None):
        self.seen_context = context
        return self.intent, [
            Step(intent=s.get("intent", "step"), tool=s["tool"], args=s.get("args", {}),
                 expectation=s.get("expectation"), index=i)
            for i, s in enumerate(self.steps)
        ]


def build_engine(tmp_path, steps=None, tools=None):
    registry = ToolRegistry()
    registry.register_all(tools or [EchoTool(), FailingTool()])

    engine = ActionEngine(
        llm=object(),
        project_root=tmp_path,
        registry=registry,
        include_browser=False,
        confirmation_handler=lambda request: False,
    )
    if steps is not None:
        engine._planner = StubPlanner(steps)
    return engine


# ---- 1. the broken imports (regression) ------------------------------------


def test_voice_stack_imports():
    """The VAD import was broken; jarvis.main could not be imported at all."""
    from jarvis.audio.capture import AudioCapture
    from jarvis.main import JARVIS

    assert AudioCapture is not None
    assert JARVIS is not None


def test_perception_module_imports():
    """perception moved under planner/ with a stale relative import."""
    from jarvis.planner.perception.screen import ScreenPerception

    assert ScreenPerception(enabled=False) is not None


# ---- 2. unified path -------------------------------------------------------


@pytest.mark.asyncio
async def test_voice_reaches_real_tools(tmp_path):
    """The old voice path had zero tools. This asserts the merge."""
    engine = build_engine(tmp_path, steps=[{"tool": "echo", "args": {"text": "hi"}}])
    task = await engine.execute("say hi")

    assert task.status == TaskStatus.SUCCEEDED
    assert task.steps[0].result.output == {"text": "hi"}


@pytest.mark.asyncio
async def test_main_routes_through_action_engine(tmp_path):
    """main.py must plan+execute, not just converse."""
    from jarvis.main import JARVIS

    app = JARVIS()
    app.actions = build_engine(
        tmp_path, steps=[{"tool": "echo", "args": {"text": "ok"}}]
    )
    reply = await app._respond_to("say ok")

    # The reply must report the executed step, not a conversational answer.
    assert "echoed ok" in reply.lower()
    assert "i ran 1 step" in reply.lower()


@pytest.mark.asyncio
async def test_reply_does_not_claim_verification_it_did_not_do(tmp_path):
    """`echo` has no checker, so the step ran but nothing confirmed it.

    Reporting that as "verified" is the one dishonesty that makes every other
    report worthless, so the wording has to distinguish the two.
    """
    from jarvis.main import JARVIS

    app = JARVIS()
    app.actions = build_engine(
        tmp_path, steps=[{"tool": "echo", "args": {"text": "ok"}}]
    )
    task = await app.actions.execute("say ok")

    assert task.steps[0].ok, "the step ran"
    assert not task.steps[0].verified, "but nothing confirmed it"
    reply = JARVIS._spoken_result(task)
    assert not reply.startswith("Done"), "an unconfirmed run must not open with 'Done'"
    assert "nothing independently confirms it" in reply


# ---- 3. model router -------------------------------------------------------


@pytest.mark.asyncio
async def test_router_exposes_planner_interface():
    """The planner calls chat_completion; the router must satisfy it."""
    from jarvis.brain.models import (
        Completion,
        Message,
        ModelRouter,
        Provider,
        Tier,
    )

    class FakeProvider(Provider):
        name = "fake"
        local = True
        model = "fake-1"

        async def available(self):
            return True

        async def complete(self, messages, tools=None, max_tokens=2048, temperature=0.3):
            return Completion(text='{"ok": true}', provider=self.name,
                              model=self.model, tier=Tier.FAST)

    router = ModelRouter([FakeProvider()])
    response = await router.chat_completion(
        [Message(role="user", content="hello")]
    )

    assert response["content"] == '{"ok": true}'
    assert response["provider"] == "fake"
    assert await router.health_check() is True


@pytest.mark.asyncio
async def test_router_falls_back_when_a_provider_fails():
    from jarvis.brain.models import Completion, Message, ModelRouter, Provider, Tier

    class Broken(Provider):
        name = "broken"
        local = True
        model = "b"

        async def available(self):
            return True

        async def complete(self, *a, **k):
            raise RuntimeError("down")

    class Working(Provider):
        name = "working"
        local = False
        model = "w"

        async def available(self):
            return True

        async def complete(self, *a, **k):
            return Completion(text="ok", provider=self.name, model=self.model,
                              tier=Tier.DEEP)

    router = ModelRouter([Broken(), Working()])
    result = await router.complete([Message(role="user", content="x")], tier=Tier.FAST)

    assert result.text == "ok"


# ---- 4. memory -------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_records_task_and_steps(tmp_path):
    """Memory was never called by the real execution path."""
    engine = build_engine(tmp_path, steps=[{"tool": "echo", "args": {"text": "remember me"}}])
    task = await engine.execute("remember me")

    tasks = engine.memory.recent_tasks()
    assert any(row["task_id"] == task.id for row in tasks)

    steps = engine.memory.steps_for(task.id)
    assert steps and steps[0]["tool"] == "echo"
    assert steps[0]["status"] == "succeeded"


@pytest.mark.asyncio
async def test_memory_records_failures_separately(tmp_path):
    engine = build_engine(tmp_path, steps=[{"tool": "always_fails", "args": {}}])
    await engine.execute("try the failing thing")

    failures = await engine.memory.recall("nope", entry_type="step_failure")
    assert failures, "a failed step should be recallable"


@pytest.mark.asyncio
async def test_semantic_recall_beats_substring(tmp_path):
    """The old recall() was substring-only; this has no shared substring."""
    memory = MemoryStore(db_path=str(tmp_path / "m.db"), embedder=HashingEmbedder())
    await memory.store(
        MemoryEntry(entry_type="task", content="opened the browser and searched flights")
    )
    await memory.store(MemoryEntry(entry_type="task", content="deleted temporary logs"))

    hits = await memory.recall("browser searched flights", limit=2)
    assert hits and "flights" in hits[0].content


@pytest.mark.asyncio
async def test_recall_returns_nothing_for_unrelated_query(tmp_path):
    """Scoring must have a floor, not return the least-bad match."""
    memory = MemoryStore(db_path=str(tmp_path / "m.db"), embedder=HashingEmbedder())
    await memory.store(MemoryEntry(entry_type="task", content="renamed a photo"))

    assert await memory.recall("quantum chromodynamics lecture", limit=3) == []


def test_hashing_embedder_is_deterministic_and_discriminating():
    embedder = HashingEmbedder()
    a = asyncio.run(embedder.embed("open the browser"))
    b = asyncio.run(embedder.embed("open the browser"))
    c = asyncio.run(embedder.embed("delete every file"))

    assert a == b
    assert cosine(a, b) == pytest.approx(1.0, abs=1e-6)
    assert cosine(a, c) < 0.5


def test_tokenizer_drops_stopwords():
    assert "the" not in tokenize("the browser is open")
    assert "browser" in tokenize("the browser is open")


# ---- 5. event bus ----------------------------------------------------------


@pytest.mark.asyncio
async def test_execution_emits_events(tmp_path):
    """The bus existed but nothing on the live path emitted to it."""
    from jarvis.events.bus import EventBus, EventType

    bus = EventBus()
    seen = []
    bus.subscribe(lambda event: seen.append(event.type))

    registry = ToolRegistry()
    registry.register_all([EchoTool()])
    engine = ActionEngine(
        llm=object(), project_root=tmp_path, registry=registry,
        include_browser=False, bus=bus,
    )
    engine._planner = StubPlanner([{"tool": "echo", "args": {"text": "x"}}])
    await engine.execute("echo x")

    for expected in (
        EventType.PLAN_CREATED,
        EventType.TASK_STARTED,
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
        EventType.VERIFICATION_RESULT,
        EventType.TASK_COMPLETED,
        EventType.MEMORY_UPDATED,
    ):
        assert expected in seen, f"{expected.value} was never emitted"


@pytest.mark.asyncio
async def test_broken_subscriber_does_not_break_the_task(tmp_path):
    from jarvis.events.bus import EventBus

    bus = EventBus()

    def explode(event):
        raise RuntimeError("subscriber is broken")

    bus.subscribe(explode)

    registry = ToolRegistry()
    registry.register_all([EchoTool()])
    engine = ActionEngine(llm=object(), project_root=tmp_path, registry=registry,
                          include_browser=False, bus=bus)
    engine._planner = StubPlanner([{"tool": "echo", "args": {"text": "x"}}])

    task = await engine.execute("echo x")
    assert task.status == TaskStatus.SUCCEEDED


# ---- 6. durable task state -------------------------------------------------


@pytest.mark.asyncio
async def test_task_state_survives_the_process(tmp_path):
    engine = build_engine(tmp_path, steps=[{"tool": "echo", "args": {"text": "durable"}}])
    task = await engine.execute("be durable")

    reopened = TaskStore(tmp_path / "data" / "tasks.db")
    stored = reopened.get(task.id)

    assert stored is not None
    assert stored["status"] == "succeeded"
    assert stored["state"]["steps"][0]["tool"] == "echo"


def test_interrupted_tasks_are_identifiable(tmp_path):
    """A task still 'running' with no process is what a crash looks like."""
    store = TaskStore(tmp_path / "tasks.db")
    task = Task(request="long job")
    task.steps = [Step(intent="s", tool="echo", args={}, index=0)]
    task.start()
    store.save(task)

    interrupted = store.interrupted()
    assert len(interrupted) == 1
    assert interrupted[0]["request"] == "long job"


# ---- 7. context engine -----------------------------------------------------


@pytest.mark.asyncio
async def test_context_reaches_the_planner(tmp_path):
    engine = build_engine(tmp_path, steps=[{"tool": "echo", "args": {"text": "x"}}])
    await engine.execute("what is on screen")

    context = engine._planner.seen_context
    assert context, "planner received no context"
    assert "Time:" in context


@pytest.mark.asyncio
async def test_context_survives_a_failing_source():
    """A dead collector must degrade, not raise."""

    class BrokenPerception:
        async def capture(self):
            raise RuntimeError("no screen")

    engine = ContextEngine(perception=BrokenPerception())
    context = await engine.build(request="anything", include_screen=True)

    assert isinstance(context, Context)
    assert "screen" in " ".join(context.unavailable)


@pytest.mark.asyncio
async def test_screen_capture_requires_consent():
    """Calibration consent gates perception, even if perception exists."""

    class NosyPerception:
        captured = False

        async def capture(self):
            NosyPerception.captured = True
            raise AssertionError("must not be called without consent")

    class Profile:
        def get(self, section, key, default=None):
            return False  # screen_perception rejected

    engine = ContextEngine(perception=NosyPerception(), profile=Profile())
    context = await engine.build(request="look at my screen")

    assert NosyPerception.captured is False
    assert any("not permitted" in u for u in context.unavailable)


def test_context_renders_for_the_prompt():
    context = Context(active_window="main.py - Visual Studio Code", user="Gautam")
    rendered = context.render()

    assert "Active window" in rendered
    assert "Gautam" in rendered


# ---- 8. powershell subcommand safety (security regression) -----------------


@pytest.mark.parametrize(
    "command",
    [
        "git push --force",
        "git push origin main",
        "git reset --hard origin/main",
        "git branch -D main",
        "git clean -fd",
        "docker system prune -a -f",
        "docker rm -f container",
        "npm run deploy",
        "npm install left-pad",
        "pip install requests",
        "pip uninstall django",
    ],
)
def test_dangerous_subcommands_are_not_treated_as_safe(command):
    """A safe first token must not whitelist a destructive subcommand."""
    risk, reason = classify(command)
    assert risk != RiskLevel.SAFE, f"{command!r} classified SAFE: {reason}"


@pytest.mark.parametrize(
    "command",
    ["git status", "git log --oneline -5", "git diff", "docker ps", "npm list",
     "pip freeze", "dir", "get-process"],
)
def test_read_only_commands_still_run_without_approval(command):
    """The fix must not break genuinely read-only commands."""
    risk, _ = classify(command)
    assert risk == RiskLevel.SAFE


def test_catastrophic_commands_remain_blocked():
    for command in ("format c:", "diskpart", "shutdown /s"):
        risk, reason = classify(command)
        assert risk == RiskLevel.CRITICAL and "blocked" in reason


# ---- 9. automation ---------------------------------------------------------


@pytest.mark.asyncio
async def test_time_trigger_fires_on_interval():
    trigger = TimeTrigger(every_seconds=0)
    assert await trigger.poll({"now": datetime.now()}) is not None


@pytest.mark.asyncio
async def test_file_trigger_primes_then_detects_changes(tmp_path):
    trigger = FileTrigger(directory=str(tmp_path), pattern="*.txt")

    assert await trigger.poll({}) is None, "first scan must only establish a baseline"

    (tmp_path / "new.txt").write_text("hello", encoding="utf-8")
    event = await trigger.poll({})

    assert event is not None
    assert "new.txt" in event.detail["files"][0]


@pytest.mark.asyncio
async def test_app_trigger_fires_once_per_focus():
    trigger = AppTrigger(app="code", on="focus")

    assert await trigger.poll({"active_window": "main.py - code"}) is not None
    assert await trigger.poll({"active_window": "main.py - code"}) is None, (
        "must fire on the transition, not every poll"
    )


@pytest.mark.asyncio
async def test_automation_runs_through_the_permission_boundary(tmp_path):
    engine = build_engine(tmp_path)
    automation = AutomationEngine(engine)
    automation.add(
        Rule(
            name="echo on tick",
            trigger=TimeTrigger(every_seconds=0),
            action=Action(tool="echo", args={"text": "fired"}),
            cooldown_seconds=0,
        )
    )

    fired = await automation.tick()
    assert len(fired) == 1 and fired[0]["ok"] is True


@pytest.mark.asyncio
async def test_automation_cannot_bypass_emergency_stop(tmp_path):
    """The critical safety property for unattended execution."""
    engine = build_engine(tmp_path)
    engine.estop.engage("test")

    automation = AutomationEngine(engine)
    automation.add(
        Rule(
            name="should be refused",
            trigger=TimeTrigger(every_seconds=0),
            action=Action(tool="echo", args={"text": "nope"}),
            cooldown_seconds=0,
        )
    )

    fired = await automation.tick()
    assert fired[0]["ok"] is False
    assert "emergency stop" in fired[0]["outcome"]


@pytest.mark.asyncio
async def test_automation_respects_cooldown(tmp_path):
    engine = build_engine(tmp_path)
    automation = AutomationEngine(engine)
    automation.add(
        Rule(
            name="chatty",
            trigger=TimeTrigger(every_seconds=0),
            action=Action(tool="echo", args={"text": "x"}),
            cooldown_seconds=3600,
        )
    )

    assert len(await automation.tick()) == 1
    assert len(await automation.tick()) == 0, "cooldown must suppress the second firing"


@pytest.mark.asyncio
async def test_failing_automation_disables_itself(tmp_path):
    engine = build_engine(tmp_path)
    automation = AutomationEngine(engine)
    rule = automation.add(
        Rule(
            name="broken",
            trigger=TimeTrigger(every_seconds=0),
            action=Action(tool="always_fails", args={}),
            cooldown_seconds=0,
            max_failures=2,
        )
    )

    await automation.tick()
    await automation.tick()

    assert rule.enabled is False, "a repeatedly failing rule must stop retrying"


def test_condition_operators():
    event = type("E", (), {"detail": {}})()
    assert Condition(weekdays_only=False).evaluate({"now": datetime.now()}, event)

    window_condition = Condition(active_window_contains="code")
    assert window_condition.evaluate({"active_window": "main.py - code"}, event)
    assert not window_condition.evaluate({"active_window": "chrome"}, event)

    negated = Condition(operator="not", active_window_contains="chrome")
    assert negated.evaluate({"active_window": "code"}, event)


# ---- 10. workflow learning -------------------------------------------------


def _succeeded_task(request="open notepad and type hello"):
    task = Task(request=request)
    task.intent = request
    for index, (tool, args) in enumerate(
        [("open_application", {"name": "notepad"}), ("type_text", {"text": "hello"})]
    ):
        step = Step(intent=f"step {index}", tool=tool, args=args, index=index)
        step.status = StepStatus.SUCCEEDED
        step.result = ToolResult.success(tool)
        step.verification = "confirmed: checked"
        task.steps.append(step)
    task.succeed()
    return task


def test_abstract_parameterises_a_successful_run():
    workflow = abstract(_succeeded_task())

    assert workflow is not None
    assert workflow.signature == "open_application -> type_text"
    assert workflow.variables, "concrete inputs should become variables"
    assert any("{" in str(v) for step in workflow.steps for v in step.args.values())


def test_failed_tasks_are_never_learned():
    task = _succeeded_task()
    task.steps[1].status = StepStatus.FAILED
    task.fail("broke")

    assert abstract(task) is None, "a failed run is not a procedure"


def test_workflow_renders_with_new_values(tmp_path):
    workflow = abstract(_succeeded_task())
    rendered = workflow.render({"text": "goodbye"})

    assert rendered[1].args["text"] == "goodbye"


def test_repeated_workflow_reinforces_instead_of_duplicating(tmp_path):
    store = WorkflowStore(tmp_path / "wf.db")
    recorder = WorkflowRecorder(store)

    first = recorder.observe(_succeeded_task())
    second = recorder.observe(_succeeded_task())

    assert len(store.all()) == 1
    assert second.id == first.id
    assert second.times_used == 2


@pytest.mark.asyncio
async def test_successful_execution_is_learned(tmp_path, monkeypatch):
    from jarvis.verification.verifier import Verification, VerificationOutcome, Verifier

    monkeypatch.setattr(
        Verifier, "_verify_echo",
        lambda self, args, result: Verification(VerificationOutcome.CONFIRMED, "echoed"),
        raising=False,
    )
    engine = build_engine(tmp_path, steps=[{"tool": "echo", "args": {"text": "learn"}}])
    await engine.execute("learn this")

    assert engine.workflows.all(), "a verified success should be learned"


@pytest.mark.asyncio
async def test_unverified_execution_is_not_learned(tmp_path):
    # echo has no independent check, so its success is a claim, not evidence.
    engine = build_engine(tmp_path, steps=[{"tool": "echo", "args": {"text": "learn"}}])
    await engine.execute("learn this")

    assert engine.workflows.all() == []


# ---- 11. what was I doing / continue my work -------------------------------


@pytest.mark.asyncio
async def test_what_was_i_doing_reconstructs_real_activity(tmp_path):
    engine = build_engine(tmp_path, steps=[{"tool": "echo", "args": {"text": "abc"}}])
    await engine.execute("do the important thing")

    report = await engine.what_was_i_doing()

    assert "important thing" in report["summary"]
    assert report["last_task"]["request"] == "do the important thing"


@pytest.mark.asyncio
async def test_what_was_i_doing_is_honest_when_empty(tmp_path):
    engine = build_engine(tmp_path)
    report = await engine.what_was_i_doing()

    assert "no record" in report["summary"].lower()


@pytest.mark.asyncio
async def test_continue_my_work_finds_interrupted_tasks(tmp_path):
    engine = build_engine(tmp_path)

    task = Task(request="half-done job")
    task.steps = [
        Step(intent="first", tool="echo", args={"text": "a"}, index=0),
        Step(intent="second", tool="echo", args={"text": "b"}, index=1),
    ]
    task.steps[0].status = StepStatus.SUCCEEDED
    task.start()
    engine.task_store.save(task)

    report = await engine.continue_my_work()

    assert report["resumable"] is True
    assert report["candidates"][0]["request"] == "half-done job"
    assert report["candidates"][0]["remaining_steps"], "remaining work must be identified"


@pytest.mark.asyncio
async def test_continue_my_work_does_not_execute_anything(tmp_path):
    """Resuming must stay a user decision."""
    engine = build_engine(tmp_path)
    task = Task(request="dangerous half-done job")
    task.steps = [Step(intent="s", tool="always_fails", args={}, index=0)]
    task.start()
    engine.task_store.save(task)

    before = engine.metrics.tool_calls
    await engine.continue_my_work()

    assert engine.metrics.tool_calls == before, "no tool may run during a resume preview"


# ---- 12. metrics -----------------------------------------------------------


@pytest.mark.asyncio
async def test_metrics_track_success_and_failure(tmp_path):
    engine = build_engine(tmp_path, steps=[{"tool": "echo", "args": {"text": "x"}}])
    await engine.execute("succeed")

    engine._planner = StubPlanner([{"tool": "always_fails", "args": {}}])
    await engine.execute("fail")

    snapshot = engine.metrics.snapshot()
    assert snapshot["tasks"]["total"] == 2
    assert snapshot["tasks"]["succeeded"] == 1
    assert snapshot["tasks"]["failed"] == 1
    assert snapshot["tools"]["failures"] >= 1
    assert 0 < snapshot["tasks"]["success_rate"] < 1


def test_metrics_render_without_data():
    assert "Tasks" in Metrics().render()


@pytest.mark.asyncio
async def test_planner_errors_are_counted(tmp_path):
    class BrokenPlanner:
        async def plan(self, request, context=None):
            raise ValueError("cannot parse")

    engine = build_engine(tmp_path)
    engine._planner = BrokenPlanner()
    task = await engine.execute("something impossible")

    assert task.status == TaskStatus.FAILED
    assert engine.metrics.planner_errors == 1
