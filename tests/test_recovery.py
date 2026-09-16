"""Recovery strategies, beyond the happy paths already covered elsewhere.

`test_live_brain.py` pins the core: signatures classify, destructive tools are
never auto-repaired, a missing file is searched for. This file covers what that
leaves open - every repairable/non-repairable kind, each repair strategy's
branches, and `adopt`, which is the one place a repair can rewrite the original
plan and so must refuse to do it on anything vague.
"""

import pytest

from jarvis.core.types import RiskLevel
from jarvis.tasks.engine import NEVER_RETRY
from jarvis.tasks.recovery import (
    Diagnosis,
    FailureKind,
    RecoveryPlanner,
    classify,
)
from jarvis.tasks.task import Step
from jarvis.tools.base import ExecutionStatus, Tool, ToolResult
from jarvis.tools.registry import ToolRegistry


class _T(Tool):
    risk = RiskLevel.SAFE
    category = "test"
    parameters = {"type": "object", "properties": {"x": {"type": "string"}}}

    def __init__(self, name, description):
        self.name, self.description = name, description
        super().__init__()

    async def run(self, args, ctx):
        return ToolResult.success(self.name)


TOOL_NAMES = (
    "search_files",
    "read_file",
    "list_windows",
    "get_active_window",
    "list_processes",
    "delete_file",
    "move_file",
    "run_powershell",
    "browser_download",
    "close_application",
    "type_text",
    "press_keys",
    "focus_window",
    "open_application",
    "create_file",
)


@pytest.fixture
def planner():
    registry = ToolRegistry()
    registry.register_all([_T(name, name) for name in TOOL_NAMES])
    return RecoveryPlanner(registry, never_repair=NEVER_RETRY)


def _step(tool, **args) -> Step:
    return Step(intent=f"do {tool}", tool=tool, args=args, index=0)


def _contradicted(detail="reality disagreed"):
    return type("V", (), {"contradicted": True, "detail": detail})()


# --------------------------------------------------------------------------
# Which failures are worth an alternative at all
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind",
    [
        FailureKind.NOT_FOUND,
        FailureKind.BAD_ARGUMENT,
        FailureKind.WRONG_STATE,
        FailureKind.UNVERIFIED,
    ],
)
def test_fixable_causes_are_repairable(kind):
    assert kind.repairable is True


@pytest.mark.parametrize(
    "kind",
    [
        FailureKind.PERMISSION,
        FailureKind.TIMEOUT,
        FailureKind.TRANSIENT,
        FailureKind.UNKNOWN,
    ],
)
def test_causes_with_no_alternative_route_are_not_repairable(kind):
    """A refusal or a timeout is not repaired by trying something clever."""
    assert kind.repairable is False


# --------------------------------------------------------------------------
# classify - the edges the existing suite leaves open
# --------------------------------------------------------------------------


def test_a_blocked_status_is_a_permission_failure():
    result = ToolResult.failure("t", "policy", ExecutionStatus.BLOCKED)

    assert classify(result) is FailureKind.PERMISSION


def test_a_timeout_in_the_message_is_recognised_without_the_status():
    assert classify(ToolResult.failure("t", "the operation timed out")) is (
        FailureKind.TIMEOUT
    )


def test_a_refusal_wins_over_other_wording_in_the_same_message():
    """Signatures are ordered most-specific-first, and refusal comes first."""
    result = ToolResult.failure("t", "declined: the file was not found")

    assert classify(result) is FailureKind.PERMISSION


def test_a_successful_result_with_no_verification_is_unknown():
    assert classify(ToolResult.success("t")) is FailureKind.UNKNOWN


def test_a_contradicted_verification_outranks_the_error_text():
    result = ToolResult.failure("t", "no such file")

    assert classify(result, _contradicted()) is FailureKind.UNVERIFIED


@pytest.mark.parametrize(
    "error, expected",
    [
        ("cannot find the path specified", FailureKind.NOT_FOUND),
        ("C:/x is not readable", FailureKind.NOT_FOUND),
        ("unexpected keyword 'colour'", FailureKind.BAD_ARGUMENT),
        ("unknown tool: teleport", FailureKind.BAD_ARGUMENT),
        ("not a valid selector", FailureKind.BAD_ARGUMENT),
        ("the file already exists", FailureKind.WRONG_STATE),
        ("the port is in use", FailureKind.WRONG_STATE),
        ("notepad is not running", FailureKind.WRONG_STATE),
    ],
)
def test_more_error_signatures_map_to_their_cause(error, expected):
    assert classify(ToolResult.failure("t", error)) is expected


# --------------------------------------------------------------------------
# Diagnosis as a value
# --------------------------------------------------------------------------


def test_a_diagnosis_with_neither_repair_nor_corrections_is_not_actionable():
    assert Diagnosis(FailureKind.UNKNOWN, "no idea").actionable is False


def test_a_diagnosis_describes_which_kind_of_fix_it_carries():
    with_repair = Diagnosis(
        FailureKind.NOT_FOUND, "gone", repair=[{"tool": "search_files"}]
    )
    with_args = Diagnosis(
        FailureKind.BAD_ARGUMENT, "unexpanded", corrected_args={"path": "/home/x"}
    )
    with_nothing = Diagnosis(FailureKind.TRANSIENT, "flaky")

    assert with_repair.describe() == "not_found: gone -> 1 repair step(s)"
    assert with_args.describe() == "bad_argument: unexpanded -> corrected arguments"
    assert with_nothing.describe() == "transient: flaky -> no alternative"


def test_a_repairable_diagnosis_still_expects_the_original_to_be_retried(planner):
    diagnosis = planner.diagnose(
        _step("read_file", path="C:/a/b/report.txt"),
        ToolResult.failure("read_file", "no such file"),
    )

    assert diagnosis.actionable is True
    assert diagnosis.retry_original is True


# --------------------------------------------------------------------------
# The destructive-tool guarantee, against the real NEVER_RETRY set
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tool", sorted(NEVER_RETRY))
def test_no_destructive_tool_is_ever_auto_repaired(planner, tool):
    """A half-applied destructive action is a decision for a person."""
    diagnosis = planner.diagnose(
        _step(tool, path="~/x.txt"), ToolResult.failure(tool, "no such file")
    )

    assert diagnosis.actionable is False
    assert diagnosis.retry_original is False
    assert "not auto-repairable" in diagnosis.reason


def test_a_blocked_repair_still_reports_the_real_cause(planner):
    diagnosis = planner.diagnose(
        _step("delete_file", path="x"),
        ToolResult.failure("delete_file", "denied", ExecutionStatus.DENIED),
    )

    assert diagnosis.kind is FailureKind.PERMISSION


def test_an_unverified_destructive_action_is_still_not_repaired(planner):
    diagnosis = planner.diagnose(
        _step("close_application", name="chrome"),
        ToolResult.success("close_application"),
        _contradicted("chrome is still running"),
    )

    assert diagnosis.kind is FailureKind.UNVERIFIED
    assert diagnosis.actionable is False


# --------------------------------------------------------------------------
# not_found
# --------------------------------------------------------------------------


def test_a_search_looks_one_directory_above_the_expected_parent(planner):
    diagnosis = planner.diagnose(
        _step("read_file", path="C:/projects/reports/q3.txt"),
        ToolResult.failure("read_file", "does not exist"),
    )
    repair = diagnosis.repair[0]

    assert repair["args"]["pattern"] == "q3.txt"
    assert "projects" in repair["args"]["directory"]
    assert repair["feeds"] == "path"


def test_a_bare_filename_is_searched_for_from_home(planner):
    diagnosis = planner.diagnose(
        _step("read_file", path="q3.txt"),
        ToolResult.failure("read_file", "does not exist"),
    )

    assert diagnosis.repair[0]["args"]["pattern"] == "q3.txt"


@pytest.mark.parametrize("key", ["path", "source", "directory"])
def test_the_search_target_can_come_from_any_path_argument(planner, key):
    diagnosis = planner.diagnose(
        _step("copy_file", **{key: "C:/a/b/thing.txt"}),
        ToolResult.failure("copy_file", "cannot find"),
    )

    assert diagnosis.repair[0]["args"]["pattern"] == "thing.txt"


def test_a_step_with_no_path_argument_has_nothing_to_search_for(planner):
    diagnosis = planner.diagnose(
        _step("open_application", name="notepad"),
        ToolResult.failure("open_application", "not found"),
    )

    assert diagnosis.actionable is False


def test_no_search_tool_means_no_search_strategy():
    bare = RecoveryPlanner(ToolRegistry())
    diagnosis = bare.diagnose(
        _step("read_file", path="C:/a/b.txt"),
        ToolResult.failure("read_file", "does not exist"),
    )

    assert diagnosis.kind is FailureKind.NOT_FOUND
    assert diagnosis.actionable is False


# --------------------------------------------------------------------------
# wrong_state
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["type_text", "press_keys"])
def test_typing_into_nothing_checks_the_focused_window_first(planner, tool):
    diagnosis = planner.diagnose(
        _step(tool, text="hello"), ToolResult.failure(tool, "no window is focused")
    )

    assert diagnosis.repair[0]["tool"] == "get_active_window"
    assert "focused window" in diagnosis.reason


def test_a_missing_window_is_answered_by_listing_the_real_ones(planner):
    diagnosis = planner.diagnose(
        _step("focus_window", title="Ledger"),
        ToolResult.failure("focus_window", "no window matching 'Ledger'"),
    )

    assert diagnosis.repair[0]["tool"] == "list_windows"


def test_an_unhandled_tool_in_the_wrong_state_gets_no_invented_strategy(planner):
    diagnosis = planner.diagnose(
        _step("read_file", path="x"), ToolResult.failure("read_file", "already exists")
    )

    assert diagnosis.kind is FailureKind.WRONG_STATE
    assert diagnosis.actionable is False


# --------------------------------------------------------------------------
# unverified
# --------------------------------------------------------------------------


def test_an_unconfirmed_write_is_answered_by_reading_the_file_back(planner):
    diagnosis = planner.diagnose(
        _step("create_file", path="C:/a/note.txt"),
        ToolResult.success("create_file"),
        _contradicted("contents differ"),
    )
    repair = diagnosis.repair[0]

    assert repair["tool"] == "read_file"
    assert repair["args"]["path"] == "C:/a/note.txt"
    assert diagnosis.reason == "contents differ"


def test_an_unconfirmed_focus_checks_what_is_actually_in_front(planner):
    diagnosis = planner.diagnose(
        _step("focus_window", title="Ledger"),
        ToolResult.success("focus_window"),
        _contradicted(),
    )

    assert diagnosis.repair[0]["tool"] == "get_active_window"


def test_an_unverified_tool_with_no_inspector_proposes_nothing(planner):
    diagnosis = planner.diagnose(
        _step("read_file", path="x"), ToolResult.success("read_file"), _contradicted()
    )

    assert diagnosis.kind is FailureKind.UNVERIFIED
    assert diagnosis.actionable is False


def test_a_repair_never_uses_a_tool_the_system_does_not_have():
    registry = ToolRegistry()
    registry.register_all([_T("open_application", "open")])
    planner = RecoveryPlanner(registry)

    diagnosis = planner.diagnose(
        _step("open_application", name="notepad"),
        ToolResult.success("open_application"),
        _contradicted(),
    )

    assert diagnosis.actionable is False


# --------------------------------------------------------------------------
# bad_argument
# --------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["path", "source", "destination", "directory"])
def test_an_unexpanded_home_path_is_corrected_wherever_it_appears(planner, key):
    diagnosis = planner.diagnose(
        _step("copy_file", **{key: "~/notes.txt"}),
        ToolResult.failure("copy_file", "invalid path"),
    )

    assert not diagnosis.corrected_args[key].startswith("~")
    assert diagnosis.corrected_args[key].endswith("notes.txt")


def test_other_arguments_are_left_exactly_as_they_were(planner):
    diagnosis = planner.diagnose(
        _step("create_file", path="~/notes.txt", content="~/not a path"),
        ToolResult.failure("create_file", "invalid"),
    )

    assert diagnosis.corrected_args["content"] == "~/not a path"


def test_arguments_with_nothing_to_fix_produce_no_correction(planner):
    diagnosis = planner.diagnose(
        _step("create_file", path="C:/already/absolute.txt"),
        ToolResult.failure("create_file", "invalid"),
    )

    assert diagnosis.kind is FailureKind.BAD_ARGUMENT
    assert diagnosis.corrected_args is None
    assert diagnosis.actionable is False


# --------------------------------------------------------------------------
# adopt - the only place a repair rewrites the plan
# --------------------------------------------------------------------------


def test_adopt_refuses_a_repair_that_did_not_succeed():
    found = ToolResult.failure("search_files", "nothing")

    assert RecoveryPlanner.adopt(_step("read_file", path="a"), {"feeds": "path"}, found) is None


@pytest.mark.parametrize("key", ["matches", "files", "results"])
def test_adopt_reads_any_of_the_result_shapes(key):
    found = ToolResult.success("search_files", output={key: ["C:/real/old.txt"]})

    adopted = RecoveryPlanner.adopt(_step("read_file", path="old.txt"), {"feeds": "path"}, found)

    assert adopted["path"] == "C:/real/old.txt"


def test_adopt_takes_the_first_match_and_keeps_the_other_arguments():
    found = ToolResult.success(
        "search_files", output={"matches": [{"path": "C:/first.txt"}, {"path": "C:/second.txt"}]}
    )
    step = _step("read_file", path="old.txt", encoding="utf-8")

    adopted = RecoveryPlanner.adopt(step, {"feeds": "path"}, found)

    assert adopted["path"] == "C:/first.txt"
    assert adopted["encoding"] == "utf-8"


def test_adopt_finds_nothing_in_an_empty_result():
    found = ToolResult.success("search_files", output={"matches": []})

    assert RecoveryPlanner.adopt(_step("read_file", path="a"), {"feeds": "path"}, found) is None


def test_adopt_ignores_output_that_is_not_a_mapping():
    found = ToolResult.success("search_files", output="C:/real/old.txt")

    assert RecoveryPlanner.adopt(_step("read_file", path="a"), {"feeds": "path"}, found) is None
