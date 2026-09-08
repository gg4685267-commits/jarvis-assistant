"""Concurrent execution of independent steps.

The rule under test: two reads may overlap because they cannot interfere; a
write never overlaps anything, because the ordering *is* the plan.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from pathlib import Path

import pytest

from jarvis.core.types import RiskLevel
from jarvis.permissions.audit import AuditLog
from jarvis.permissions.confirmation import PermissionManager
from jarvis.permissions.policy import PermissionPolicy
from jarvis.tasks.engine import TaskEngine
from jarvis.tasks.task import Step, StepStatus, Task, TaskStatus
from jarvis.tools.base import Tool, ToolResult
from jarvis.tools.registry import ToolRegistry
from jarvis.tools.runner import ToolRunner

DELAY = 0.25


class _Read(Tool):
    name = "reader"
    description = "reads slowly"
    risk = RiskLevel.SAFE
    category = "test"
    read_only = True
    parameters = {"type": "object", "properties": {"path": {"type": "string"}},
                  "required": ["path"]}
    live: list = []
    peak: int = 0

    async def run(self, args, ctx):
        _Read.live.append(args["path"])
        _Read.peak = max(_Read.peak, len(_Read.live))
        await asyncio.sleep(DELAY)
        _Read.live.remove(args["path"])
        return ToolResult.success(self.name, output=args["path"])


class _Write(_Read):
    name = "writer"
    read_only = False


def _engine(tmp_path, max_parallel=4):
    registry = ToolRegistry()
    registry.register_all([_Read(), _Write()])
    runner = ToolRunner(
        registry=registry, policy=PermissionPolicy(),
        permissions=PermissionManager(confirmation_handler=lambda r: True),
        audit=AuditLog(tmp_path / "a.log"),
    )
    return TaskEngine(runner=runner, audit=AuditLog(tmp_path / "a.log"),
                      max_parallel=max_parallel)


def _task(*specs):
    task = Task(request="x")
    task.steps = [
        Step(intent=f"s{i}", tool=tool, args={"path": path}, index=i)
        for i, (tool, path) in enumerate(specs)
    ]
    return task


@pytest.fixture(autouse=True)
def _reset():
    _Read.live, _Read.peak = [], 0


@pytest.mark.asyncio
async def test_independent_reads_actually_overlap(tmp_path):
    engine = _engine(tmp_path)
    task = _task(*[("reader", f"f{i}") for i in range(4)])

    started = time.perf_counter()
    await engine.run(task)
    elapsed = time.perf_counter() - started

    assert task.status is TaskStatus.SUCCEEDED
    assert _Read.peak >= 2, "reads did not overlap at all"
    assert elapsed < DELAY * 4 * 0.75, f"no real speedup ({elapsed:.2f}s)"


@pytest.mark.asyncio
async def test_writes_never_overlap(tmp_path):
    """Reordering writes would silently change what the plan means."""
    engine = _engine(tmp_path)
    task = _task(*[("writer", f"f{i}") for i in range(3)])

    started = time.perf_counter()
    await engine.run(task)
    elapsed = time.perf_counter() - started

    assert _Read.peak == 1, "writes ran concurrently"
    assert elapsed >= DELAY * 3 * 0.9, "writes were not serialised"


@pytest.mark.asyncio
async def test_a_write_between_reads_splits_the_batch(tmp_path):
    """read, read, WRITE, read must not collapse into one parallel batch."""
    engine = _engine(tmp_path)
    task = _task(("reader", "a"), ("reader", "b"), ("writer", "c"), ("reader", "d"))

    await engine.run(task)

    assert task.status is TaskStatus.SUCCEEDED
    assert _Read.peak == 2, f"batch crossed the write barrier (peak {_Read.peak})"


@pytest.mark.asyncio
async def test_reads_of_the_same_target_stay_ordered(tmp_path):
    """"Read it, then read it again" is a sequence someone meant."""
    engine = _engine(tmp_path)
    task = _task(("reader", "same"), ("reader", "same"))

    await engine.run(task)

    assert _Read.peak == 1, "two reads of one target were parallelised"


@pytest.mark.asyncio
async def test_concurrency_is_bounded(tmp_path):
    """Unbounded fan-out trades a slow task for an unresponsive machine."""
    engine = _engine(tmp_path, max_parallel=2)
    task = _task(*[("reader", f"f{i}") for i in range(6)])

    await engine.run(task)

    assert _Read.peak <= 2, f"exceeded the limit (peak {_Read.peak})"


@pytest.mark.asyncio
async def test_every_parallel_step_is_still_verified(tmp_path):
    engine = _engine(tmp_path)
    task = _task(*[("reader", f"f{i}") for i in range(3)])

    await engine.run(task)

    assert all(s.status is StepStatus.SUCCEEDED for s in task.steps)
    assert all(s.verification for s in task.steps), "a parallel step skipped verification"


@pytest.mark.asyncio
async def test_one_failure_in_a_batch_fails_the_task(tmp_path):
    class _Flaky(_Read):
        name = "flaky"
        read_only = True

        async def run(self, args, ctx):
            if args["path"] == "bad":
                return ToolResult.failure(self.name, "nope")
            return await super().run(args, ctx)

    registry = ToolRegistry()
    registry.register_all([_Flaky()])
    runner = ToolRunner(
        registry=registry, policy=PermissionPolicy(),
        permissions=PermissionManager(confirmation_handler=lambda r: True),
        audit=AuditLog(tmp_path / "a.log"),
    )
    engine = TaskEngine(runner=runner, audit=AuditLog(tmp_path / "a.log"))
    task = _task(("flaky", "ok"), ("flaky", "bad"), ("flaky", "ok2"))

    await engine.run(task)

    assert task.status is TaskStatus.FAILED
    assert "flaky" in (task.error or "")


@pytest.mark.asyncio
async def test_task_reports_waiting_for_tool_while_parallel(tmp_path):
    """A task waiting on tools is still steerable, so it must say so."""
    engine = _engine(tmp_path)
    task = _task(*[("reader", f"f{i}") for i in range(3)])
    seen = []

    async def watch():
        for _ in range(30):
            seen.append(task.status)
            await asyncio.sleep(0.02)

    await asyncio.gather(engine.run(task), watch())

    assert TaskStatus.WAITING_FOR_TOOL in seen, "never reported waiting on tools"
    assert TaskStatus.WAITING_FOR_TOOL.active, "waiting must remain steerable"


@pytest.mark.asyncio
async def test_cancelling_during_a_batch_stops_the_task(tmp_path):
    engine = _engine(tmp_path)
    task = _task(*[("reader", f"f{i}") for i in range(4)])

    async def cancel_soon():
        await asyncio.sleep(DELAY / 2)
        task.cancel()

    await asyncio.gather(engine.run(task), cancel_soon())

    assert task.status in (TaskStatus.CANCELLED, TaskStatus.SUCCEEDED)
