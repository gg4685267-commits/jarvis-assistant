"""Channel selection: semantic control first, the shared input stream last."""

from __future__ import annotations

from jarvis.control.arbitrator import InputArbitrator, UserActivity, UserActivityProbe
from jarvis.control.controller import (
    ComputerController,
    ControlAction,
    ControlMode,
    IsolationLevel,
)


class FakeChannel:
    def __init__(self, kinds, alive=True):
        self.kinds, self.alive, self.calls = set(kinds), alive, []

    def available(self):
        return self.alive

    def supports(self, action):
        return action.kind in self.kinds and (
            action.coordinates is None or "coords" in self.kinds
        )

    def execute(self, action):
        self.calls.append(action)
        return "ok"


def idle_probe(activity=None):
    reading = activity or UserActivity(last_input_ms=5000.0, source="fake")
    return UserActivityProbe(sampler=lambda: reading)


def build(user=None, **channels):
    arb = InputArbitrator(probe=idle_probe(user))
    return ComputerController(arbitrator=arb, lock_timeout=0.05, **channels)


def test_browser_preferred_for_web_click():
    browser = FakeChannel({"click", "type"})
    os_in = FakeChannel({"click", "type", "coords"})
    ctl = build(browser_channel=browser, os_input_fallback=os_in)
    plan = ctl.plan(ControlAction(kind="click", target="button#submit"))
    assert plan.control_mode is ControlMode.BROWSER
    assert plan.isolation_level is IsolationLevel.ISOLATED


def test_uia_click_moves_no_cursor():
    uia = FakeChannel({"click", "type", "read"})
    os_in = FakeChannel({"click", "coords"})
    ctl = build(uia_channel=uia, os_input_fallback=os_in)
    result = ctl.execute(ControlAction(kind="click", target="Save", window="Notepad"))
    assert result.ok and result.mode is ControlMode.UIA
    assert os_in.calls == []  # the shared input stream was never touched
    assert ctl.channel_breakdown()[ControlMode.UIA.value] == 1


def test_os_input_only_when_nothing_else_supports():
    uia = FakeChannel({"read"})
    os_in = FakeChannel({"click", "coords"})
    ctl = build(uia_channel=uia, os_input_fallback=os_in)
    plan = ctl.plan(ControlAction(kind="click", coordinates=(10, 10)))
    assert plan.control_mode is ControlMode.OS_INPUT
    assert plan.isolation_level is IsolationLevel.SHARED_INPUT


def test_os_input_deferred_while_user_interacting():
    busy = UserActivity(keyboard_active=True, typing=True, last_input_ms=20.0, source="fake")
    os_in = FakeChannel({"click", "coords"})
    ctl = build(user=busy, os_input_fallback=os_in)
    result = ctl.execute(ControlAction(kind="click", coordinates=(10, 10)))
    assert result.deferred is True and result.ok is False
    assert os_in.calls == [] and ctl.deferrals == 1


def test_os_input_runs_when_user_idle_and_releases_lock():
    os_in = FakeChannel({"click", "coords"})
    ctl = build(os_input_fallback=os_in)
    result = ctl.execute(ControlAction(kind="click", coordinates=(10, 10)))
    assert result.ok and len(os_in.calls) == 1
    assert ctl.arbitrator.busy is False


def test_breakdown_counts_every_mode():
    ctl = build(
        browser_channel=FakeChannel({"navigate"}),
        uia_channel=FakeChannel({"click"}),
        os_input_fallback=FakeChannel({"key"}),
    )
    ctl.execute(ControlAction(kind="navigate", target="https://example.com"))
    ctl.execute(ControlAction(kind="click", target="OK"))
    ctl.execute(ControlAction(kind="key", text="ctrl+s"))
    b = ctl.channel_breakdown()
    assert (b["browser"], b["uia"], b["os_input"]) == (1, 1, 1)


def test_no_channel_reports_error_not_silence():
    ctl = build()
    result = ctl.execute(ControlAction(kind="click", target="x"))
    assert result.ok is False and "no control channel" in result.error
