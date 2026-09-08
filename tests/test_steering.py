"""Mid-task steering: correcting a running task without losing its work.

The property under test throughout: a correction adds a constraint and replans
what has not happened yet. It never re-runs a completed action, and it never
throws away the fact that the action happened.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.core.types import RiskLevel
from jarvis.events.bus import EventBus, EventType
from jarvis.permissions.audit import AuditLog
from jarvis.permissions.confirmation import PermissionManager
from jarvis.permissions.policy import PermissionPolicy
from jarvis.tasks.engine import TaskEngine
from jarvis.tasks.task import Step, StepStatus, Task, TaskStatus
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.registry import ToolRegistry
from jarvis.tools.runner import ToolRunner


class _Recorder(Tool):
    """Records every call, so we can prove what did and did not re-run."""

    name = "record"
    description = "records a call"
    risk = RiskLevel.SAFE
    category = "test"
    parameters = {
        "type": "object",
        "properties": {"tag": {"type": "string"}},
        "required": ["tag"],
    }
    calls: list = []

    #: Each call takes a moment, so a correction has somewhere to land. An
    #: instantaneous tool finishes the whole task before any steer arrives,
    #: which would test scheduling luck rather than steering.
    delay: float = 0.08

    async def run(self, args, ctx):
        _Recorder.calls.append(args["tag"])
        await asyncio.sleep(_Recorder.delay)
        return ToolResult.success(self.name, output=args["tag"], observation=args["tag"])


class _StubPlanner:
    """Returns a fixed replacement plan, standing in for the model."""

    def __init__(self, tools=("record",), tags=("after-steer",)):
        self.tools, self.tags = tools, tags
        self.briefs: list = []

    async def plan(self, request, context=None):
        self.briefs.append(context or "")
        return "replanned", [
            Step(intent=f"do {tag}", tool=tool, args={"tag": tag}, index=i)
            for i, (tool, tag) in enumerate(zip(self.tools, self.tags))
        ]


def _engine(tmp_path, planner=None, bus=None):
    registry = ToolRegistry()
    registry.register_all([_Recorder()])
    runner = ToolRunner(
        registry=registry,
        policy=PermissionPolicy(),
        permissions=PermissionManager(confirmation_handler=lambda r: True),
        audit=AuditLog(tmp_path / "audit.log"),
    )
    return TaskEngine(
        runner=runner, audit=AuditLog(tmp_path / "audit.log"),
        planner=planner, bus=bus,
    )


def _task(*tags):
    task = Task(request="do the thing")
    task.goal = "do the thing"
    task.steps = [
        Step(intent=f"step {t}", tool="record", args={"tag": t}, index=i)
        for i, t in enumerate(tags)
    ]
    return task


@pytest.fixture(autouse=True)
def _clear():
    _Recorder.calls = []


# ---- the core property ------------------------------------------------------


@pytest.mark.asyncio
async def test_steering_keeps_completed_work_and_replans_the_rest(tmp_path):
    """The whole point: do not start over."""
    planner = _StubPlanner(tags=("after-steer",))
    engine = _engine(tmp_path, planner=planner)
    task = _task("one", "two", "three")

    async def steer_after_first():
        while not _Recorder.calls:
            await asyncio.sleep(0.01)
        task.steer("only files from this week")

    await asyncio.gather(engine.run(task), steer_after_first())

    assert "one" in _Recorder.calls, "completed work must have happened"
    assert _Recorder.calls.count("one") == 1, "completed work must not re-run"
    assert "after-steer" in _Recorder.calls, "the new plan must run"
    assert "three" not in _Recorder.calls, "the superseded plan must not"


@pytest.mark.asyncio
async def test_steering_records_the_constraint(tmp_path):
    engine = _engine(tmp_path, planner=_StubPlanner())
    task = _task("one", "two")
    task.pending_steer = "only files from this week"

    await engine.run(task)

    assert "only files from this week" in task.constraints
    assert task.steering[-1].outcome != "pending"


@pytest.mark.asyncio
async def test_constraint_survives_without_a_planner(tmp_path):
    """No planner means it cannot replan - but the user's intent is not lost."""
    engine = _engine(tmp_path, planner=None)
    task = _task("one", "two")
    task.pending_steer = "be careful"

    await engine.run(task)

    assert "be careful" in task.constraints
    assert task.status is TaskStatus.SUCCEEDED, "steering must not break the task"


@pytest.mark.asyncio
async def test_replanning_receives_what_was_already_done(tmp_path):
    """The planner cannot avoid redoing work it was never told about."""
    planner = _StubPlanner()
    engine = _engine(tmp_path, planner=planner)
    task = _task("one", "two")
    task.goal = "the original goal"

    async def steer():
        while not _Recorder.calls:
            await asyncio.sleep(0.01)
        task.steer("change of plan")

    await asyncio.gather(engine.run(task), steer())

    brief = planner.briefs[-1]
    assert "the original goal" in brief
    assert "Already done" in brief and "one" in brief
    assert "change of plan" in brief or "change of plan" in task.constraints


@pytest.mark.asyncio
async def test_step_indices_stay_contiguous_after_steering(tmp_path):
    engine = _engine(tmp_path, planner=_StubPlanner(tags=("a", "b")))
    task = _task("one", "two", "three")

    async def steer():
        while not _Recorder.calls:
            await asyncio.sleep(0.01)
        task.steer("do it differently")

    await asyncio.gather(engine.run(task), steer())

    assert [s.index for s in task.steps] == list(range(len(task.steps)))


@pytest.mark.asyncio
async def test_steering_emits_an_event_with_what_was_preserved(tmp_path):
    bus, seen = EventBus(), []
    bus.subscribe(lambda e: seen.append(e), EventType.TASK_STEERED)
    engine = _engine(tmp_path, planner=_StubPlanner(), bus=bus)
    task = _task("one", "two")
    task.pending_steer = "new constraint"

    await engine.run(task)

    assert seen, "steering must be observable"
    payload = seen[0].payload
    assert payload["instruction"] == "new constraint"
    assert payload["kept_steps"] >= 0 and "constraints" in payload
    assert seen[0].task_id == task.id, "events must carry the task id"


@pytest.mark.asyncio
async def test_a_failed_replan_keeps_the_original_plan_running(tmp_path):
    """A broken replan must not strand the task with no steps."""

    class _Broken:
        async def plan(self, request, context=None):
            raise RuntimeError("planner is down")

    engine = _engine(tmp_path, planner=_Broken())
    task = _task("one", "two")
    task.pending_steer = "change it"

    await engine.run(task)

    assert task.status is TaskStatus.SUCCEEDED
    assert "change it" in task.constraints
    assert "replan failed" in task.steering[-1].outcome


# ---- the public API ---------------------------------------------------------


@pytest.mark.asyncio
async def test_steering_a_finished_task_is_refused(tmp_path):
    """Telling the user their correction arrived too late beats ignoring it."""
    from jarvis.tasks.action_engine import ActionEngine

    engine = ActionEngine(
        llm=object(), project_root=tmp_path, include_browser=False
    )
    task = Task(request="done already")
    task.succeed()
    engine.engine.tasks[task.id] = task

    with pytest.raises(ValueError, match="nothing left to steer"):
        engine.steer(task.id, "too late")


@pytest.mark.asyncio
async def test_steering_an_unknown_task_is_refused(tmp_path):
    from jarvis.tasks.action_engine import ActionEngine

    engine = ActionEngine(llm=object(), project_root=tmp_path, include_browser=False)

    with pytest.raises(KeyError):
        engine.steer("nonexistent", "hello")


@pytest.mark.asyncio
async def test_active_tasks_lists_only_what_can_be_steered(tmp_path):
    from jarvis.tasks.action_engine import ActionEngine

    engine = ActionEngine(llm=object(), project_root=tmp_path, include_browser=False)
    running, finished = Task(request="running"), Task(request="finished")
    running.start()
    finished.succeed()
    engine.engine.tasks.update({running.id: running, finished.id: finished})

    assert [t.id for t in engine.active_tasks()] == [running.id]


def test_waiting_states_count_as_active():
    """A task waiting on a tool is still steerable; a failed one is not."""
    for state in (
        TaskStatus.RUNNING, TaskStatus.WAITING_FOR_TOOL,
        TaskStatus.WAITING_FOR_USER, TaskStatus.STEERED, TaskStatus.RECOVERING,
    ):
        assert state.active, state

    for state in (TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.CANCELLED):
        assert not state.active, state
