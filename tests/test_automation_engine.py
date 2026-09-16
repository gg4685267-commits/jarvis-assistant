"""The automation loop, with the safeguards that make it safe to leave running.

An automation must never gain authority a typed request would not have. So the
three things pinned hardest here are: the emergency stop is honoured before any
firing, a cooldown keeps a chatty trigger from spamming actions, and a rule that
keeps failing disables itself instead of retrying forever.
"""

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from jarvis.automation.engine import AutomationEngine
from jarvis.automation.rules import Action, Condition, Rule, Trigger, TriggerEvent


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class ScriptedTrigger(Trigger):
    """Fires exactly as told, so the engine's own logic is what's under test."""

    kind = "scripted"

    def __init__(self, events=None, always=False, error=None):
        self.events = list(events or [])
        self.always = always
        self.error = error
        self.polls = 0

    async def poll(self, world):
        self.polls += 1
        if self.error:
            raise self.error
        if self.always:
            return TriggerEvent("scripted", "always")
        return self.events.pop(0) if self.events else None

    def describe(self):
        return "scripted"


class FakeResult:
    def __init__(self, ok=True, summary="did the thing"):
        self.ok = ok
        self._summary = summary

    def summary(self):
        return self._summary


class FakeVerification:
    def __init__(self, outcome="confirmed", detail="looks right", contradicted=False):
        self.outcome = SimpleNamespace(value=outcome)
        self.detail = detail
        self.contradicted = contradicted


class FakeAudit:
    def __init__(self):
        self.records = []

    def record(self, event, tool=None, detail=None, status=None):
        self.records.append(
            {"event": event, "tool": tool, "detail": detail, "status": status}
        )

    def events(self):
        return [r["event"] for r in self.records]


class FakeActions:
    """Stands in for the ActionEngine every firing has to go through."""

    def __init__(
        self,
        estop_engaged=False,
        result=None,
        verification=None,
        task_status="succeeded",
        raises=None,
    ):
        self.estop = SimpleNamespace(engaged=estop_engaged)
        self.audit = FakeAudit()
        self.verifier = SimpleNamespace(
            verify=lambda tool, args, result: verification or FakeVerification()
        )
        self._result = result or FakeResult()
        self._task_status = task_status
        self._raises = raises
        self.tool_calls = []
        self.requests = []

    async def run_tool(self, tool, args):
        if self._raises:
            raise self._raises
        self.tool_calls.append((tool, args))
        return self._result

    async def execute(self, request):
        if self._raises:
            raise self._raises
        self.requests.append(request)
        return SimpleNamespace(
            status=SimpleNamespace(value=self._task_status),
            error=None,
            intent="did it",
            id="task-1",
        )


def _rule(trigger=None, action=None, **kwargs):
    return Rule(
        name=kwargs.pop("name", "test rule"),
        trigger=trigger or ScriptedTrigger(always=True),
        action=action or Action(tool="read_file", args={"path": "a.txt"}),
        **kwargs,
    )


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------


def test_adding_a_rule_registers_it_and_leaves_an_audit_trail():
    actions = FakeActions()
    engine = AutomationEngine(actions)
    rule = engine.add(_rule())

    assert engine.rules == [rule]
    assert "automation_registered" in actions.audit.events()


def test_rules_can_be_looked_up_and_removed():
    engine = AutomationEngine(FakeActions())
    rule = engine.add(_rule())

    assert engine.get(rule.id) is rule
    assert engine.get("nope") is None
    assert engine.remove(rule.id) is True
    assert engine.remove(rule.id) is False
    assert engine.rules == []


def test_reenabling_a_rule_clears_its_failure_count():
    engine = AutomationEngine(FakeActions())
    rule = engine.add(_rule())
    rule.consecutive_failures = 2

    assert engine.enable(rule.id, False) is True
    assert rule.enabled is False

    assert engine.enable(rule.id, True) is True
    assert rule.enabled is True
    assert rule.consecutive_failures == 0
    assert engine.enable("unknown-id") is False


def test_status_reports_every_rule():
    engine = AutomationEngine(FakeActions())
    engine.add(_rule(name="one"))
    engine.add(_rule(name="two"))

    assert [entry["name"] for entry in engine.status()] == ["one", "two"]


# --------------------------------------------------------------------------
# The world triggers get to see
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_world_always_carries_the_current_time():
    state = await AutomationEngine(FakeActions()).world()

    assert isinstance(state["now"], datetime)
    assert "active_window" not in state


@pytest.mark.asyncio
async def test_world_prefers_the_live_perception_snapshot():
    snapshot = SimpleNamespace(
        to_dict=lambda: {"presence": {"state": "present"}},
        screen=SimpleNamespace(window_title="budget.xlsx - Excel"),
    )
    engine = AutomationEngine(FakeActions(), perception=SimpleNamespace(world=snapshot))

    state = await engine.world()

    assert state["presence"] == {"state": "present"}
    assert state["active_window"] == "budget.xlsx - Excel"


@pytest.mark.asyncio
async def test_world_handles_a_snapshot_with_no_screen():
    snapshot = SimpleNamespace(to_dict=lambda: {}, screen=None)
    engine = AutomationEngine(FakeActions(), perception=SimpleNamespace(world=snapshot))

    assert (await engine.world())["active_window"] is None


@pytest.mark.asyncio
async def test_world_falls_back_to_capturing_directly():
    class Capturing:
        async def capture(self):
            return SimpleNamespace(
                active_window_title="Notepad", active_window="Notepad.exe"
            )

    engine = AutomationEngine(FakeActions(), perception=Capturing())

    assert (await engine.world())["active_window"] == "Notepad"


@pytest.mark.asyncio
async def test_broken_perception_does_not_stop_the_loop():
    class Broken:
        async def capture(self):
            raise RuntimeError("screen capture died")

    state = await AutomationEngine(FakeActions(), perception=Broken()).world()

    assert isinstance(state["now"], datetime)


# --------------------------------------------------------------------------
# tick: what does and does not reach an action
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_disabled_rule_is_never_even_polled():
    trigger = ScriptedTrigger(always=True)
    engine = AutomationEngine(FakeActions())
    rule = engine.add(_rule(trigger=trigger))
    rule.enabled = False

    assert await engine.tick() == []
    assert trigger.polls == 0


@pytest.mark.asyncio
async def test_a_quiet_trigger_produces_nothing():
    engine = AutomationEngine(FakeActions())
    engine.add(_rule(trigger=ScriptedTrigger(events=[])))

    assert await engine.tick() == []


@pytest.mark.asyncio
async def test_one_broken_trigger_does_not_block_the_others():
    actions = FakeActions()
    engine = AutomationEngine(actions)
    engine.add(_rule(name="broken", trigger=ScriptedTrigger(error=RuntimeError("boom"))))
    engine.add(_rule(name="healthy", trigger=ScriptedTrigger(always=True)))

    fired = await engine.tick()

    assert [record["rule"] for record in fired] == ["healthy"]


@pytest.mark.asyncio
async def test_cooldown_suppresses_a_chatty_trigger():
    engine = AutomationEngine(FakeActions())
    rule = engine.add(_rule(cooldown_seconds=300))

    assert len(await engine.tick()) == 1
    assert await engine.tick() == []
    assert rule.fire_count == 1

    # Once the cooldown has lapsed it may fire again.
    rule.last_fired = datetime.now() - timedelta(seconds=301)
    assert len(await engine.tick()) == 1


@pytest.mark.asyncio
async def test_a_failing_condition_blocks_the_action():
    actions = FakeActions()
    engine = AutomationEngine(actions)
    engine.add(
        _rule(condition=Condition(active_window_contains="Excel"), cooldown_seconds=0)
    )

    assert await engine.tick() == []
    assert actions.tool_calls == []


@pytest.mark.asyncio
async def test_a_passing_condition_lets_the_action_through():
    actions = FakeActions()
    perception = SimpleNamespace(
        world=SimpleNamespace(
            to_dict=lambda: {},
            screen=SimpleNamespace(window_title="budget.xlsx - Excel"),
        )
    )
    engine = AutomationEngine(actions, perception=perception)
    engine.add(_rule(condition=Condition(active_window_contains="Excel")))

    assert len(await engine.tick()) == 1
    assert actions.tool_calls == [("read_file", {"path": "a.txt"})]


# --------------------------------------------------------------------------
# Firing, and the boundary it goes through
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_emergency_stop_refuses_the_firing():
    actions = FakeActions(estop_engaged=True)
    engine = AutomationEngine(actions)
    engine.add(_rule())

    record = (await engine.tick())[0]

    assert record["ok"] is False
    assert "emergency stop" in record["outcome"]
    assert actions.tool_calls == []
    assert "automation_refused" in actions.audit.events()


@pytest.mark.asyncio
async def test_a_tool_action_runs_and_is_verified():
    actions = FakeActions()
    engine = AutomationEngine(actions)
    rule = engine.add(_rule())

    record = (await engine.tick())[0]

    assert record["ok"] is True
    assert record["outcome"] == "did the thing"
    assert record["verified"] == "confirmed: looks right"
    assert record["rule_id"] == rule.id
    assert record["trigger"] == "always"
    assert rule.fire_count == 1
    assert rule.last_fired is not None


@pytest.mark.asyncio
async def test_a_contradicted_verification_fails_the_firing():
    actions = FakeActions(
        verification=FakeVerification(
            outcome="contradicted", detail="the file is unchanged", contradicted=True
        )
    )
    engine = AutomationEngine(actions)
    engine.add(_rule())

    record = (await engine.tick())[0]

    assert record["ok"] is False
    assert "contradicted" in record["verified"]


@pytest.mark.asyncio
async def test_a_request_action_is_planned_like_a_typed_one():
    actions = FakeActions()
    engine = AutomationEngine(actions)
    engine.add(_rule(action=Action(request="tidy my desktop")))

    record = (await engine.tick())[0]

    assert actions.requests == ["tidy my desktop"]
    assert record["ok"] is True
    assert record["task_id"] == "task-1"


@pytest.mark.asyncio
async def test_a_failed_task_is_recorded_as_not_ok():
    actions = FakeActions(task_status="failed")
    engine = AutomationEngine(actions)
    engine.add(_rule(action=Action(request="tidy my desktop")))

    assert (await engine.tick())[0]["ok"] is False


@pytest.mark.asyncio
async def test_an_exploding_action_is_caught_and_reported():
    actions = FakeActions(raises=RuntimeError("tool exploded"))
    engine = AutomationEngine(actions)
    engine.add(_rule())

    record = (await engine.tick())[0]

    assert record["ok"] is False
    assert "RuntimeError: tool exploded" in record["outcome"]


# --------------------------------------------------------------------------
# Failure backoff
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_rule_that_keeps_failing_disables_itself():
    actions = FakeActions(result=FakeResult(ok=False, summary="failed"))
    engine = AutomationEngine(actions)
    rule = engine.add(_rule(cooldown_seconds=0, max_failures=3))

    for _ in range(3):
        await engine.tick()

    assert rule.consecutive_failures == 3
    assert rule.enabled is False
    assert "automation_disabled" in actions.audit.events()

    # Being disabled means it stops firing entirely.
    calls_so_far = len(actions.tool_calls)
    await engine.tick()
    assert len(actions.tool_calls) == calls_so_far


@pytest.mark.asyncio
async def test_one_success_clears_the_failure_streak():
    actions = FakeActions(result=FakeResult(ok=False, summary="failed"))
    engine = AutomationEngine(actions)
    rule = engine.add(_rule(cooldown_seconds=0, max_failures=3))

    await engine.tick()
    await engine.tick()
    assert rule.consecutive_failures == 2

    actions._result = FakeResult(ok=True)
    await engine.tick()

    assert rule.consecutive_failures == 0
    assert rule.enabled is True


@pytest.mark.asyncio
async def test_every_result_lands_in_the_audit_log():
    actions = FakeActions()
    engine = AutomationEngine(actions)
    engine.add(_rule())
    await engine.tick()

    assert "automation_fired" in actions.audit.events()
    results = [r for r in actions.audit.records if r["event"] == "automation_result"]
    assert results and results[-1]["status"] == "ok"


@pytest.mark.asyncio
async def test_unattended_activity_reaches_the_timeline_when_memory_exists():
    actions = FakeActions()
    recorded = []
    actions.memory = SimpleNamespace(
        record_event=lambda **kw: recorded.append(kw["subject"])
    )
    engine = AutomationEngine(actions)
    engine.add(_rule(name="nightly"))
    await engine.tick()

    assert any("nightly" in subject for subject in recorded)


@pytest.mark.asyncio
async def test_a_broken_audit_sink_does_not_break_the_firing():
    actions = FakeActions()

    def explode(**kwargs):
        raise RuntimeError("disk full")

    actions.audit.record = explode
    engine = AutomationEngine(actions)
    engine.add(_rule())

    assert (await engine.tick())[0]["ok"] is True


@pytest.mark.asyncio
async def test_the_fired_history_stays_bounded():
    engine = AutomationEngine(FakeActions())
    engine.add(_rule(cooldown_seconds=0))

    for _ in range(205):
        await engine.tick()

    assert len(engine.fired) == 200


# --------------------------------------------------------------------------
# The loop itself
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_stops_after_the_requested_iterations():
    trigger = ScriptedTrigger(events=[])
    engine = AutomationEngine(FakeActions(), poll_seconds=0)
    engine.add(_rule(trigger=trigger))

    await engine.run(iterations=3)

    assert trigger.polls == 3


@pytest.mark.asyncio
async def test_stop_ends_the_loop():
    engine = AutomationEngine(FakeActions(), poll_seconds=0)
    engine.stop()

    await engine.run(iterations=5)

    assert engine._running is False
