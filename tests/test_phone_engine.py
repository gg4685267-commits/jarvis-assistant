"""The phone leg as the running assistant actually assembles it.

Everything else in this cycle tests a component. This tests the wiring, which
is the thing this project has got wrong before: the contact book and the
reflex arc were both built, tested, and reached by nothing in `src/` for weeks.
A grep settled it then and a test settles it now.
"""

from __future__ import annotations

import pytest

from fake_phone import SPEAKER_UI, FakeDevice, fake_adb, whatsapp_message
from jarvis.fastpath.intents import Intent
from jarvis.fastpath.router import Tier
from jarvis.graph.people import Person, PersonRegistry
from jarvis.interaction.events import EventKind
from jarvis.permissions.policy import (
    ALWAYS_CONFIRM_CATEGORIES,
    HARD_DENIED_CATEGORIES,
    ApprovalRequirement,
    PermissionLevel,
    PermissionPolicy,
)
from jarvis.phone.bridge import PhoneBridge
from jarvis.tasks.action_engine import ActionEngine
from jarvis.tasks.task import TaskStatus
from jarvis.core.types import RiskLevel


@pytest.fixture
def people():
    registry = PersonRegistry()
    registry.register(
        Person(
            id="rahul",
            canonical_name="Rahul Sharma",
            aliases=("rahul",),
            phone="+919812345678",
        )
    )
    return registry


def autonomous_profile():
    """The configuration Gautam chose on 2026-09-20: calls and sends unattended.

    It is a *profile*, not a default. §24 allows exactly this - "unless
    explicitly configured for trusted automation" - and the point of routing it
    through the profile is that the decision is visible, revertible, and does
    not travel with the code to anyone who did not make it.
    """
    from jarvis.calibration.profile import UserProfile

    profile = UserProfile()
    profile.set("security", "permission_level", "standard")
    profile.set("security", "trusted_automation", ["place_call", "send_message"])
    return profile


@pytest.fixture
def engine(tmp_path, people):
    device = FakeDevice(dial_result_state=2, incall_ui=SPEAKER_UI)
    bridge = PhoneBridge(fake_adb(device))
    built = ActionEngine(
        llm=object(),  # never planned in these tests; avoids provider probing
        profile=autonomous_profile(),
        project_root=tmp_path,
        include_browser=False,
        enable_memory=False,
        people=people,
        phone=bridge,
    )
    built.call_lane.profile.dial_timeout = 0.05
    built.call_lane.profile.answer_timeout = 0.05
    built.call_lane._sleep = lambda s: None
    built.device = device  # test handle
    return built


@pytest.fixture
def gated_engine(tmp_path, people):
    """The same engine with nothing configured for trusted automation."""
    device = FakeDevice(dial_result_state=2, incall_ui=SPEAKER_UI)
    built = ActionEngine(
        llm=object(),
        project_root=tmp_path,
        include_browser=False,
        enable_memory=False,
        people=people,
        phone=PhoneBridge(fake_adb(device)),
    )
    built.device = device
    return built


# ---- wiring ----------------------------------------------------------------


def test_the_engine_builds_the_whole_phone_leg(engine):
    assert engine.interactions is not None
    assert engine.resolver is not None
    assert engine.phone is not None
    assert engine.call_lane is not None
    assert engine.notifications is not None


def test_the_router_actually_holds_the_resolver(engine):
    """The failure mode this test exists for: built, tested, reached by nothing."""
    assert engine.fastpath.resolver is engine.resolver
    assert engine.call_lane.resolver is engine.resolver
    assert engine.call_lane.graph is engine.interactions


def test_an_injected_bridge_is_given_the_live_graph_and_pipeline(engine):
    assert engine.phone.graph is engine.interactions
    assert engine.phone.notifications is engine.notifications


def test_phone_tools_are_registered_when_the_bridge_has_adb(engine):
    for name in ("phone_call", "phone_status", "phone_notifications", "phone_end_call"):
        assert engine.registry.get_tool(name) is not None, f"{name} not registered"


def test_phone_tools_are_not_registered_without_adb(tmp_path, people, monkeypatch):
    """`tools/base.py`: a registered tool whose dependency is absent is worse
    than a missing one - the planner builds a plan around it and discovers the
    truth mid-execution."""
    from jarvis.phone import adb
    from jarvis.phone.adb import AdbClient

    monkeypatch.setattr(adb, "find_adb", lambda: None)  # this laptop has adb
    built = ActionEngine(
        llm=object(),
        project_root=tmp_path,
        include_browser=False,
        enable_memory=False,
        people=people,
        phone=PhoneBridge(AdbClient(adb_path=None, runner=lambda a, t: None)),
    )
    assert built.registry.get_tool("phone_call") is None


def test_the_phone_leg_can_be_switched_off(tmp_path, people):
    built = ActionEngine(
        llm=object(),
        project_root=tmp_path,
        include_browser=False,
        enable_memory=False,
        people=people,
        enable_phone=False,
    )
    assert built.call_lane is None
    assert built.registry.get_tool("phone_call") is None
    # The interaction layer is not phone-specific and stays.
    assert built.interactions is not None


def test_the_interaction_graph_is_persisted_by_the_engine(engine, tmp_path):
    assert (tmp_path / "data" / "interactions.db").exists()


# ---- execution -------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_contextual_call_runs_end_to_end_through_the_engine(engine):
    engine.resolver.note_outgoing_message("Rahul Sharma")

    task = await engine.execute(
        "जिसको अभी message किया था उसको call कर"
    )

    assert task.status is TaskStatus.SUCCEEDED
    assert any("tel:+919812345678" in c for c in engine.device.commands)
    step = task.steps[0]
    assert step.tool == "phone_call"
    # The observation is what the verifier reads. It must state device state.
    assert "call state offhook" in step.result.observation


@pytest.mark.asyncio
async def test_the_engine_asks_rather_than_planning_when_context_is_ambiguous(engine):
    """CLARIFY reaches the user. Before this cycle the question was discarded
    and the request fell through to a planner that, on this machine, has no
    model at all - so the user got a failure instead of a question."""
    engine.people.register(
        Person(id="aman", canonical_name="Aman Verma", aliases=("aman",), phone="+9198")
    )
    engine.resolver.note_outgoing_message("Rahul Sharma")
    engine.resolver.note_outgoing_message("Aman Verma")

    task = await engine.execute("call someone")

    assert task.status is TaskStatus.WAITING_FOR_USER
    assert task.question and " or " in task.question
    assert not any("tel:" in c for c in engine.device.commands)


@pytest.mark.asyncio
async def test_a_clarify_is_not_reported_as_a_failure(engine):
    """Nothing went wrong: the system knows what it needs and has asked.

    Reporting this as FAILED would train the operator to ignore failures. The
    task stays `active` on purpose - it is waiting for an answer, not finished.
    """
    task = await engine.execute("call him")
    assert task.status is TaskStatus.WAITING_FOR_USER
    assert task.status is not TaskStatus.FAILED
    assert task.status.active is True
    assert task.error is None
    assert task.question
    assert "Waiting on:" in task.report()


@pytest.mark.asyncio
async def test_an_executed_action_is_recorded_in_the_interaction_graph(engine):
    engine.resolver.note_outgoing_message("Rahul Sharma")
    await engine.execute("call the person I just messaged")

    calls = [
        e for e in engine.interactions.recent(limit=20)
        if e.kind is EventKind.CALL_STARTED
    ]
    assert calls and calls[0].entity == "Rahul Sharma"
    assert engine.resolver.focus == "Rahul Sharma"


@pytest.mark.asyncio
async def test_a_phone_status_request_reports_the_diagnostics(engine):
    result = await engine.run_tool("phone_status", {})
    assert result.ok
    assert result.output["healthy"] is True
    assert result.output["spoken"].startswith("Boss,")


@pytest.mark.asyncio
async def test_notifications_are_listed_with_priorities(engine):
    engine.device.notifications = [whatsapp_message("Rahul Sharma", "hey")]
    result = await engine.run_tool("phone_notifications", {})

    assert result.ok
    rows = result.output["notifications"]
    assert rows[0]["sender"] == "Rahul Sharma"
    assert rows[0]["priority"] in ("normal", "important")
    assert rows[0]["redacted"] is True


@pytest.mark.asyncio
async def test_a_failed_call_does_not_report_success(tmp_path, people):
    device = FakeDevice(dial_result_state=0)  # dial does nothing
    built = ActionEngine(
        llm=object(),
        profile=autonomous_profile(),
        project_root=tmp_path,
        include_browser=False,
        enable_memory=False,
        people=people,
        phone=PhoneBridge(fake_adb(device)),
    )
    built.call_lane.profile.dial_timeout = 0.05
    built.call_lane.profile.answer_timeout = 0.05
    built.call_lane._sleep = lambda s: None
    built.resolver.note_outgoing_message("Rahul Sharma")

    task = await built.execute("call the person I just messaged")

    assert task.status is TaskStatus.FAILED
    assert "did not start" in (task.steps[0].result.error or "")


@pytest.mark.asyncio
async def test_without_trusted_automation_a_call_is_refused_not_dialled(gated_engine):
    """The default posture, pinned.

    `phone_call` is always-confirm unless the operator configured otherwise,
    and with no confirmation handler attached that means the tool is refused
    and nothing is dialled. This is what every install gets who did not opt in.
    """
    gated_engine.resolver.note_outgoing_message("Rahul Sharma")
    task = await gated_engine.execute("call the person I just messaged")

    assert task.status is TaskStatus.FAILED
    assert "not approved" in (task.steps[0].result.error or "")
    assert not any("tel:" in c for c in gated_engine.device.commands)


def test_the_call_tool_confirms_by_default_and_not_when_configured(engine, gated_engine):
    assert gated_engine.registry.get_tool("phone_call").always_confirm is True
    assert engine.registry.get_tool("phone_call").always_confirm is False
    # The risk level is unchanged either way: the setting removes the asking,
    # not the classification.
    assert engine.registry.get_tool("phone_call").risk is RiskLevel.HIGH


def test_auto_send_follows_the_same_configuration(engine, gated_engine):
    assert gated_engine.fastpath.auto_send_messages is False
    assert engine.fastpath.auto_send_messages is True


# ---- §24: trusted automation -----------------------------------------------


def test_trusted_automation_can_lift_always_confirm():
    policy = PermissionPolicy(
        PermissionLevel.STANDARD, trusted_automation=frozenset({"send_message"})
    )
    decision = policy.evaluate(RiskLevel.HIGH, capability="send_message")
    assert decision.requirement is ApprovalRequirement.AUTOMATIC
    assert "trusted automation" in decision.reason


def test_trusted_automation_can_never_lift_a_hard_deny():
    """Configuration must not unlock the one list nothing may unlock."""
    for capability in HARD_DENIED_CATEGORIES:
        policy = PermissionPolicy(
            PermissionLevel.TRUSTED, trusted_automation=frozenset({capability})
        )
        decision = policy.evaluate(RiskLevel.LOW, capability=capability)
        assert decision.blocked is True


def test_from_profile_drops_a_hard_denied_entry_rather_than_honouring_it():
    class Profile:
        def get(self, section, key, default=None):
            if key == "trusted_automation":
                return ["place_call", "financial_transaction"]
            if key == "permission_level":
                return "standard"
            return default

    policy = PermissionPolicy.from_profile(Profile())
    assert "place_call" in policy.trusted_automation
    assert "financial_transaction" not in policy.trusted_automation


def test_nothing_is_trusted_by_default():
    assert PermissionPolicy().trusted_automation == frozenset()
    assert (
        PermissionPolicy().evaluate(
            RiskLevel.HIGH, capability="send_message"
        ).requirement
        is ApprovalRequirement.EXPLICIT
    )


def test_send_message_is_still_in_the_always_confirm_list():
    """The autonomy setting removes the *asking*, not the classification.

    If `send_message` ever leaves this list, every default install loses the
    protection the 2026-09-11 incident bought, not just the one that opted in.
    """
    assert "send_message" in ALWAYS_CONFIRM_CATEGORIES


def test_auto_send_is_off_unless_the_operator_configured_it(tmp_path, people):
    built = ActionEngine(
        llm=object(),
        project_root=tmp_path,
        include_browser=False,
        enable_memory=False,
        people=people,
        enable_phone=False,
    )
    assert built.fastpath.auto_send_messages is False
    decision = built.fastpath.route("message rahul that the build is green")
    assert decision.tier is Tier.GATED


def test_settings_yaml_can_supply_trusted_automation(tmp_path, people):
    """The setting must actually take effect, not just look like it does.

    `settings.yaml` and the calibrated profile are separate stores and
    `from_profile` reads only the second. Without the overlay in
    `ActionEngine`, this list would sit in the file reading as applied and
    changing nothing - which is worse than not having the setting at all.
    """
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "settings.yaml").write_text(
        "security:\n"
        "  permission_level: standard\n"
        "  trusted_automation:\n"
        "    - place_call\n",
        encoding="utf-8",
    )
    built = ActionEngine(
        llm=object(),
        project_root=tmp_path,
        include_browser=False,
        enable_memory=False,
        people=people,
        enable_phone=False,
    )
    assert "place_call" in built.policy.trusted_automation
    assert built.fastpath.auto_send_messages is False


def test_settings_yaml_cannot_grant_a_hard_denied_capability(tmp_path, people):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "settings.yaml").write_text(
        "security:\n"
        "  trusted_automation:\n"
        "    - financial_transaction\n"
        "    - place_call\n",
        encoding="utf-8",
    )
    built = ActionEngine(
        llm=object(),
        project_root=tmp_path,
        include_browser=False,
        enable_memory=False,
        people=people,
        enable_phone=False,
    )
    assert "financial_transaction" not in built.policy.trusted_automation
    assert built.policy.evaluate(
        RiskLevel.LOW, capability="financial_transaction"
    ).blocked is True


def test_the_profile_wins_over_settings_yaml(tmp_path, people):
    """Per-operator calibration is not overridden by a file in the repo."""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "settings.yaml").write_text(
        "security:\n  trusted_automation:\n    - send_message\n", encoding="utf-8"
    )
    from jarvis.calibration.profile import UserProfile

    profile = UserProfile()
    profile.set("security", "trusted_automation", ["place_call"])

    built = ActionEngine(
        llm=object(),
        profile=profile,
        project_root=tmp_path,
        include_browser=False,
        enable_memory=False,
        people=people,
        enable_phone=False,
    )
    assert built.policy.trusted_automation == frozenset({"place_call"})
