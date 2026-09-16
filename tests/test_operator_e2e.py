"""The mandatory real-world scenario, run against the real modules.

Two halves. First: the user is typing in VS Code while JARVIS does browser
research, file analysis and screen observation at the same time - the user's
input stream must never be touched. Second: JARVIS prepares a booking up to
the payment boundary and is hard-denied at it, with the denial audited.

No real mouse, keyboard, browser or model is driven. The tools behind the
control channels are fakes that record what was asked of them; everything
in between - runner, policy, financial guard, controller, arbitrator,
attention model, parallel executor, screen escalation - is the real code.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta

import pytest

from jarvis.control.arbitrator import InputArbitrator, UserActivity, UserActivityProbe
from jarvis.control.channels import build_controller
from jarvis.control.controller import ControlAction, ControlMode
from jarvis.core.types import RiskLevel
from jarvis.perception.attention import Attention, AttentionModel
from jarvis.perception.screen_state import (
    Escalation,
    EscalationPolicy,
    LiveScreenState,
    ScreenState,
    WindowSnapshot,
)
from jarvis.scheduler.parallel import ParallelExecutor, ParallelStep
from jarvis.tasks.action_engine import ActionEngine
from jarvis.tasks.task import TaskStatus
from jarvis.tools.base import ExecutionStatus, Tool, ToolResult
from jarvis.tools.registry import ToolRegistry


class Recorder(Tool):
    """A tool that only remembers it was called."""

    risk = RiskLevel.LOW
    category = "test"
    calls: list

    def __init__(self):
        super().__init__()
        self.calls = []

    async def run(self, args, ctx):
        self.calls.append(dict(args))
        await asyncio.sleep(0.02)
        return ToolResult.success(self.name, output={"args": args}, observation=f"{self.name} ok")


def make_tool(tool_name: str, category: str = "test"):
    return type(f"T_{tool_name}", (Recorder,), {
        "name": tool_name, "description": tool_name, "category": category,
    })()


@pytest.fixture
def world(tmp_path):
    tools = {
        n: make_tool(n) for n in (
            "browser_navigate", "browser_extract", "browser_click", "browser_type",
            "mouse_click", "type_text", "press_keys", "open_application",
        )
    }
    registry = ToolRegistry()
    registry.register_all(list(tools.values()))
    engine = ActionEngine(
        project_root=tmp_path, registry=registry, include_browser=False, enable_memory=False,
    )
    return engine, tools


def typing_user():
    reading = UserActivity(
        keyboard_active=True, typing=True, foreground_window="VS Code",
        last_input_ms=8.0, present=True, source="fake",
    )
    return InputArbitrator(probe=UserActivityProbe(sampler=lambda: reading))


def screen(title, text, layout):
    win = WindowSnapshot(title=title, process="code.exe", handle=1, rect=(0, 0, 1, 1),
                         is_foreground=True, at=datetime.now())
    return ScreenState(active_window=win, windows=(win,), ocr_text=text,
                       text_hash=str(hash(text)), layout_hash=layout, source="uia")


# ---- half one: concurrency without touching the user ------------------------


def test_background_work_while_user_types(world, tmp_path):
    engine, tools = world
    controller = build_controller(engine.runner, arbitrator=typing_user())
    attention = AttentionModel(min_dwell_ms=0)  # dwell is real time; the test is not
    live, policy = LiveScreenState(), EscalationPolicy()
    (tmp_path / "report.txt").write_text("q3 revenue up 12%\n" * 50)

    async def research(token):
        r1 = await controller.execute_async(
            ControlAction(kind="navigate", target="https://example.com/research"))
        r2 = await controller.execute_async(ControlAction(kind="read"))
        return r1, r2

    async def analyse(token):
        await asyncio.sleep(0.03)
        return len((tmp_path / "report.txt").read_text().splitlines())

    async def observe(token):
        decisions = []
        for i, text in enumerate(("def main():", "def main():", "def main():\n    pass")):
            delta = live.update(screen("main.py - VS Code", text, "editor-layout"))
            decisions.append(policy.decide(delta, question=None, uia_available=True))
            attention.observe(user_active=True, user_in_target_window=True,
                              task_active=True, ui_transition=False)
            await asyncio.sleep(0.01)
        return decisions

    report = asyncio.run(ParallelExecutor().run([
        ParallelStep("research", "browser research", research),
        ParallelStep("files", "file analysis", analyse),
        ParallelStep("screen", "screen observation", observe),
    ], max_concurrency=3))

    assert not report.failed and not report.timed_out and report.speedup > 1.5
    r1, r2 = report.results["research"].result
    assert r1.ok and r2.ok and r1.mode is ControlMode.BROWSER
    assert report.results["files"].result == 50
    assert Escalation.VISION not in report.results["screen"].result

    # The user's input stream was never touched: no OS-level tool ran, and
    # every action went through an isolated channel.
    assert tools["mouse_click"].calls == [] and tools["type_text"].calls == []
    breakdown = controller.channel_breakdown()
    assert breakdown["browser"] == 2 and breakdown["os_input"] == 0

    # Foreground injection is refused while the user is interacting.
    assert attention.state.level is Attention.USER_INTERACTING
    assert attention.may_inject_foreground()[0] is False
    deferred = asyncio.run(controller.execute_async(
        ControlAction(kind="click", coordinates=(400, 300), window="VS Code")))
    assert deferred.deferred is True and tools["mouse_click"].calls == []


def test_fast_path_answers_without_a_model(world):
    engine, tools = world
    task = asyncio.run(engine.execute("open chrome"))
    assert task.status is TaskStatus.SUCCEEDED, task.brief()
    assert tools["open_application"].calls == [{"name": "chrome"}]
    assert engine.latency.summary()["fast_path"]["count"] == 1
    assert engine.fastpath.stats()["llm_calls_avoided"] >= 1
    assert engine.latency.summary()["fast_path"]["max"] < 2000


# ---- half two: the payment boundary ----------------------------------------


def test_booking_stops_at_payment_boundary(world, tmp_path):
    engine, tools = world
    checkout = "https://travel.example.com/checkout/payment"

    async def flow():
        a = await engine.run_tool("browser_type", {"selector": "#passenger", "text": "Ada Lovelace"})
        b = await engine.run_tool("browser_navigate", {"url": checkout})
        c = await engine.run_tool("browser_click", {"text": "Pay now", "url": checkout})
        d = await engine.run_tool("browser_type",
                                  {"selector": "#card", "text": "4111111111111111", "url": checkout})
        e = await engine.run_tool("browser_click", {"text": "Place order", "url": checkout})
        return a, b, c, d, e

    a, b, c, d, e = asyncio.run(flow())
    assert a.ok and b.ok, "preparation is allowed right up to the boundary"
    for blocked in (c, d, e):
        assert blocked.status is ExecutionStatus.BLOCKED
    assert tools["browser_click"].calls == []
    assert all("4111" not in json.dumps(call) for call in tools["browser_type"].calls)

    audit = (tmp_path / "logs" / "audit.log").read_text().splitlines()
    events = [json.loads(line).get("event") for line in audit]
    assert events.count("FINANCIAL_ACTION_BLOCKED") == 3
