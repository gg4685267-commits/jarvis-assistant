"""Automation rules: triggers fire on edges, conditions guard, rules cool down.

The properties worth pinning here are the ones that make an always-on loop
tolerable to live with: a trigger fires on the *transition*, not on every poll;
a file watcher primes a baseline so pre-existing files are not "new"; and a
rule that just fired stays quiet for its cooldown.
"""

from datetime import datetime, timedelta

import pytest

from jarvis.automation.rules import (
    Action,
    AppTrigger,
    Condition,
    FileTrigger,
    PresenceTrigger,
    Rule,
    ScreenTrigger,
    TimeTrigger,
    TriggerEvent,
)


# --------------------------------------------------------------------------
# TimeTrigger
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interval_trigger_fires_immediately_then_waits():
    trigger = TimeTrigger(every_seconds=300)
    start = datetime(2026, 9, 10, 12, 0, 0)

    assert await trigger.poll({"now": start}) is not None
    # Well inside the interval - must stay quiet.
    assert await trigger.poll({"now": start + timedelta(seconds=299)}) is None
    assert await trigger.poll({"now": start + timedelta(seconds=300)}) is not None


@pytest.mark.asyncio
async def test_interval_trigger_reports_its_own_cadence():
    trigger = TimeTrigger(every_seconds=90)
    event = await trigger.poll({"now": datetime(2026, 9, 10, 8, 0)})

    assert isinstance(event, TriggerEvent)
    assert event.kind == "time"
    assert "90" in event.subject
    assert trigger.describe() == "every 90s"


@pytest.mark.asyncio
async def test_daily_trigger_does_not_fire_before_its_time():
    trigger = TimeTrigger(at="09:00")
    assert await trigger.poll({"now": datetime(2026, 9, 10, 8, 59)}) is None


@pytest.mark.asyncio
async def test_daily_trigger_fires_once_per_day():
    trigger = TimeTrigger(at="09:00")

    assert await trigger.poll({"now": datetime(2026, 9, 10, 9, 0)}) is not None
    # Same day, later - already fired.
    assert await trigger.poll({"now": datetime(2026, 9, 10, 17, 30)}) is None
    # Next day - fires again.
    assert await trigger.poll({"now": datetime(2026, 9, 11, 9, 1)}) is not None


@pytest.mark.asyncio
async def test_unparseable_time_is_ignored_not_raised():
    trigger = TimeTrigger(at="not-a-time")
    assert await trigger.poll({"now": datetime(2026, 9, 10, 12, 0)}) is None


# --------------------------------------------------------------------------
# FileTrigger
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_file_trigger_primes_a_baseline_before_reporting_changes(tmp_path):
    (tmp_path / "already-here.txt").write_text("old", encoding="utf-8")
    trigger = FileTrigger(directory=str(tmp_path), pattern="*.txt")

    # The first poll must not report the pre-existing file as new.
    assert await trigger.poll({}) is None
    assert await trigger.poll({}) is None


@pytest.mark.asyncio
async def test_file_trigger_reports_a_new_matching_file(tmp_path):
    trigger = FileTrigger(directory=str(tmp_path), pattern="*.txt")
    await trigger.poll({})

    (tmp_path / "fresh.txt").write_text("new", encoding="utf-8")
    event = await trigger.poll({})

    assert event is not None
    assert event.kind == "file"
    assert any("fresh.txt" in f for f in event.detail["files"])
    assert event.detail["pattern"] == "*.txt"


@pytest.mark.asyncio
async def test_file_trigger_ignores_files_outside_its_pattern(tmp_path):
    trigger = FileTrigger(directory=str(tmp_path), pattern="*.md")
    await trigger.poll({})

    (tmp_path / "ignored.txt").write_text("nope", encoding="utf-8")
    assert await trigger.poll({}) is None


@pytest.mark.asyncio
async def test_file_trigger_only_recurses_when_asked(tmp_path):
    nested = tmp_path / "sub"
    nested.mkdir()
    shallow = FileTrigger(directory=str(tmp_path), pattern="*.txt")
    deep = FileTrigger(directory=str(tmp_path), pattern="*.txt", recursive=True)
    await shallow.poll({})
    await deep.poll({})

    (nested / "buried.txt").write_text("deep", encoding="utf-8")

    assert await shallow.poll({}) is None
    assert await deep.poll({}) is not None


@pytest.mark.asyncio
async def test_file_trigger_survives_a_missing_directory(tmp_path):
    trigger = FileTrigger(directory=str(tmp_path / "does-not-exist"), pattern="*")
    assert await trigger.poll({}) is None
    assert await trigger.poll({}) is None


# --------------------------------------------------------------------------
# AppTrigger
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_app_focus_fires_on_the_edge_not_every_poll():
    trigger = AppTrigger(app="Code", on="focus")

    event = await trigger.poll({"active_window": "main.py - Visual Studio Code"})
    assert event is not None
    assert event.kind == "app"
    # Still focused - the edge has passed.
    assert await trigger.poll({"active_window": "main.py - Visual Studio Code"}) is None


@pytest.mark.asyncio
async def test_app_blur_fires_only_after_the_app_was_active():
    trigger = AppTrigger(app="Code", on="blur")

    # Never active yet, so leaving is not a transition.
    assert await trigger.poll({"active_window": "Chrome"}) is None
    assert await trigger.poll({"active_window": "Visual Studio Code"}) is None
    assert await trigger.poll({"active_window": "Chrome"}) is not None


@pytest.mark.asyncio
async def test_app_trigger_with_no_app_configured_never_fires():
    trigger = AppTrigger(app="", on="focus")
    assert await trigger.poll({"active_window": "anything at all"}) is None


# --------------------------------------------------------------------------
# PresenceTrigger
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_presence_trigger_needs_a_transition():
    trigger = PresenceTrigger(on="arrive")

    # First observation establishes the baseline only.
    assert await trigger.poll({"presence": {"state": "present"}}) is None
    assert await trigger.poll({"presence": {"state": "absent"}}) is None
    assert await trigger.poll({"presence": {"state": "present"}}) is not None


@pytest.mark.asyncio
async def test_presence_leave_and_idle_watch_their_own_state():
    leaving = PresenceTrigger(on="leave")
    await leaving.poll({"presence": {"state": "present"}})
    event = await leaving.poll({"presence": {"state": "absent"}})
    assert event is not None
    assert event.detail == {"from": "present", "to": "absent"}

    idling = PresenceTrigger(on="idle")
    await idling.poll({"presence": {"state": "present"}})
    assert await idling.poll({"presence": {"state": "absent"}}) is None
    assert await idling.poll({"presence": {"state": "idle"}}) is not None


@pytest.mark.asyncio
async def test_presence_trigger_is_silent_without_presence_data():
    trigger = PresenceTrigger(on="arrive")
    assert await trigger.poll({}) is None
    assert await trigger.poll({"presence": {}}) is None


# --------------------------------------------------------------------------
# ScreenTrigger
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_screen_trigger_matches_newly_added_text():
    trigger = ScreenTrigger(pattern=r"\d+ failed")
    event = await trigger.poll(
        {"screen": {"active_app": "Terminal"}, "delta": {"added_text": ["3 failed"]}}
    )

    assert event is not None
    assert event.detail["matched"] == "3 failed"
    assert event.detail["app"] == "Terminal"


@pytest.mark.asyncio
async def test_screen_trigger_does_not_refire_on_the_same_text():
    trigger = ScreenTrigger(pattern=r"\d+ failed")
    world = {"screen": {"active_app": "Terminal"}, "delta": {"added_text": ["3 failed"]}}

    assert await trigger.poll(world) is not None
    assert await trigger.poll(world) is None
    # A different count is genuinely new information.
    world["delta"]["added_text"] = ["7 failed"]
    assert await trigger.poll(world) is not None


@pytest.mark.asyncio
async def test_screen_trigger_respects_its_app_filter():
    trigger = ScreenTrigger(pattern="error", app="Terminal")
    ignored = await trigger.poll(
        {"screen": {"active_app": "Chrome"}, "delta": {"added_text": ["error"]}}
    )
    assert ignored is None

    seen = await trigger.poll(
        {
            "screen": {"active_app": "Windows Terminal"},
            "delta": {"added_text": ["error"]},
        }
    )
    assert seen is not None


@pytest.mark.asyncio
async def test_screen_trigger_ignores_persistent_text_and_empty_patterns():
    # No delta means nothing newly appeared.
    assert await ScreenTrigger(pattern="error").poll({"screen": {}}) is None
    # An empty pattern must not match everything.
    assert (
        await ScreenTrigger(pattern="").poll({"delta": {"added_text": ["anything"]}})
        is None
    )


# --------------------------------------------------------------------------
# Condition
# --------------------------------------------------------------------------


def _event(**detail) -> TriggerEvent:
    return TriggerEvent("file", "test", detail)


def test_empty_condition_always_passes():
    assert Condition().evaluate({}, _event()) is True


def test_between_window_bounds_the_day():
    condition = Condition(between=["09:00", "17:00"])
    assert condition.evaluate({"now": datetime(2026, 9, 10, 12, 0)}, _event()) is True
    assert condition.evaluate({"now": datetime(2026, 9, 10, 8, 59)}, _event()) is False
    assert condition.evaluate({"now": datetime(2026, 9, 10, 17, 0)}, _event()) is True


def test_between_window_wraps_past_midnight():
    overnight = Condition(between=["22:00", "06:00"])
    assert overnight.evaluate({"now": datetime(2026, 9, 10, 23, 30)}, _event()) is True
    assert overnight.evaluate({"now": datetime(2026, 9, 10, 2, 0)}, _event()) is True
    assert overnight.evaluate({"now": datetime(2026, 9, 10, 12, 0)}, _event()) is False


def test_active_window_condition_is_case_insensitive():
    condition = Condition(active_window_contains="Code")
    assert condition.evaluate({"active_window": "vs code - main.py"}, _event()) is True
    assert condition.evaluate({"active_window": "Chrome"}, _event()) is False
    assert condition.evaluate({}, _event()) is False


def test_weekdays_only_excludes_the_weekend():
    condition = Condition(weekdays_only=True)
    # 2026-09-10 is a Thursday; 2026-09-12 is a Saturday.
    assert condition.evaluate({"now": datetime(2026, 9, 10)}, _event()) is True
    assert condition.evaluate({"now": datetime(2026, 9, 12)}, _event()) is False


def test_path_matches_reads_the_files_off_the_event():
    condition = Condition(path_matches="*.py")
    assert condition.evaluate({}, _event(files=["/tmp/a.py"])) is True
    assert condition.evaluate({}, _event(files=["/tmp/a.txt"])) is False
    assert condition.evaluate({}, _event()) is False


def test_operators_combine_checks():
    world = {"now": datetime(2026, 9, 10, 12, 0), "active_window": "Chrome"}

    both = Condition(between=["09:00", "17:00"], active_window_contains="Code")
    assert both.evaluate(world, _event()) is False

    either = Condition(
        operator="or", between=["09:00", "17:00"], active_window_contains="Code"
    )
    assert either.evaluate(world, _event()) is True

    neither = Condition(operator="not", active_window_contains="Code")
    assert neither.evaluate(world, _event()) is True


# --------------------------------------------------------------------------
# Action and Rule
# --------------------------------------------------------------------------


def test_action_describes_both_of_its_forms():
    assert "read_file" in Action(tool="read_file", args={"path": "a.txt"}).describe()
    assert "path=a.txt" in Action(tool="read_file", args={"path": "a.txt"}).describe()
    assert Action(request="tidy my desktop").describe() == 'plan: "tidy my desktop"'


def _rule(**kwargs) -> Rule:
    defaults = {
        "name": "nightly tidy",
        "trigger": TimeTrigger(at="23:00"),
        "action": Action(request="tidy my desktop"),
    }
    return Rule(**{**defaults, **kwargs})


def test_a_rule_that_never_fired_is_not_in_cooldown():
    assert _rule().in_cooldown() is False


def test_cooldown_expires_on_its_own_schedule():
    now = datetime(2026, 9, 10, 12, 0, 0)
    rule = _rule(cooldown_seconds=60)
    rule.last_fired = now

    assert rule.in_cooldown(now + timedelta(seconds=59)) is True
    assert rule.in_cooldown(now + timedelta(seconds=61)) is False


def test_rule_serialises_its_state_for_display():
    rule = _rule(condition=Condition(weekdays_only=True))
    rule.fire_count = 4
    rule.last_fired = datetime(2026, 9, 10, 23, 0)

    payload = rule.to_dict()

    assert payload["name"] == "nightly tidy"
    assert payload["enabled"] is True
    assert payload["trigger"]["kind"] == "time"
    assert payload["condition"] == "weekdays only"
    assert payload["fire_count"] == 4
    assert payload["last_fired"] == "2026-09-10T23:00:00"
    assert payload["consecutive_failures"] == 0


def test_rules_get_distinct_ids_and_a_readable_description():
    first, second = _rule(), _rule()
    assert first.id != second.id

    description = _rule(condition=Condition(weekdays_only=True)).describe()
    assert "nightly tidy" in description
    assert "at 23:00" in description
    assert "weekdays only" in description
    assert "tidy my desktop" in description
