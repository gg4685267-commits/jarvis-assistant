"""AuditAnalyzer: mining a synthetic audit log for every kind of waste.

Builds a JSON-lines audit log in tmp_path covering each `Waste` kind, then
checks the analyser finds the right thing with the right recommendation. Also
covers the two safety properties that matter most for something that reads a
live, append-only log: a malformed line must never crash it, and an empty or
missing log must analyse cleanly to nothing.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from jarvis.optimize.analyzer import AuditAnalyzer, OptimizationReport, Waste

NOW = datetime.now()


def _ts(minutes_ago: float) -> str:
    return (NOW - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")


def _write(tmp_path: Path, lines: list, name: str = "audit.log") -> Path:
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _line(**kwargs) -> str:
    return json.dumps(kwargs, default=str)


def _build_full_log(tmp_path: Path) -> Path:
    lines = []

    # --- REPEATED_TOOL: same tool + identical args, 4 successful calls -----
    args = {"directory": "C:\\Downloads", "pattern": "*.pdf"}
    for i in range(4):
        lines.append(_line(
            ts=_ts(200 - i), event="tool_executed", tool="search_files", args=args,
            status="success", risk="safe", approval="automatic",
            task_id=f"task_repeat_{i}", detail="found 3 files", duration_ms=10.0,
        ))

    # --- REDUNDANT_PLANNER_STEP: same plan shape planned 3 separate times --
    for i in range(3):
        tid = f"plan_task_{i}"
        lines.append(_line(
            ts=_ts(190 - i), event="plan_created", task_id=tid,
            detail="2 steps: get_active_window; list_windows",
        ))
        lines.append(_line(
            ts=_ts(189 - i), event="task_succeeded", task_id=tid,
            status="succeeded", duration_ms=40.0,
        ))

    # --- UNNECESSARY_MODEL_CALL: arithmetic answered via full plan, 2x -----
    for i, (nums) in enumerate([(17, 4820), (42, 900)]):
        tid = f"arith_task_{i}"
        lines.append(_line(
            ts=_ts(180 - i), event="task_started", task_id=tid,
            detail=f"what is {nums[0]} percent of {nums[1]}",
        ))
        lines.append(_line(
            ts=_ts(179 - i), event="plan_created", task_id=tid, detail="1 steps: answer",
        ))
        lines.append(_line(
            ts=_ts(178 - i), event="tool_executed", tool="answer", task_id=tid,
            status="success", risk="safe", approval="automatic",
            detail="the answer", duration_ms=800.0,
        ))

    # --- REPEATED_RECOVERY: same tool refused 3 times ------------------------
    for i in range(3):
        lines.append(_line(
            ts=_ts(170 - i), event="tool_refused", tool="clipboard",
            args={"text": "x"}, status="failed",
            detail="missing required argument: action",
        ))

    # --- FAILED_AUTOMATION: same rule's tool fails/disabled twice ----------
    lines.append(_line(
        ts=_ts(160), event="automation_result", tool="app_open",
        status="failed", detail="failed: app not found",
    ))
    lines.append(_line(
        ts=_ts(159), event="automation_disabled", tool="app_open",
        detail="too many consecutive failures",
    ))

    # --- HIGH_COST_PERCEPTION: screenshot repeated with no change ----------
    for i in range(3):
        lines.append(_line(
            ts=_ts(150 - i), event="tool_executed", tool="screenshot",
            status="success", risk="safe", approval="automatic",
            detail="no visible change", duration_ms=300.0,
        ))

    # --- SLOW_PATH: a tool that is consistently slow (distinct args each
    # call, so this does not also collide with REPEATED_TOOL) ---------------
    for i in range(3):
        lines.append(_line(
            ts=_ts(140 - i), event="tool_executed", tool="app_open",
            args={"app": f"app_{i}"},
            status="success", risk="low", approval="automatic",
            detail="opened", duration_ms=5000.0 + i,
        ))

    return _write(tmp_path, lines)


def test_repeated_tool_detected(tmp_path):
    path = _build_full_log(tmp_path)
    findings = AuditAnalyzer().load(path).analyse()
    hit = next(
        f for f in findings
        if f.kind == Waste.REPEATED_TOOL and "search_files" in f.subject
    )
    assert hit.occurrences == 4
    assert "fast path" in hit.recommendation


def test_redundant_planner_step_detected(tmp_path):
    path = _build_full_log(tmp_path)
    findings = AuditAnalyzer().load(path).analyse()
    hit = next(f for f in findings if f.kind == Waste.REDUNDANT_PLANNER_STEP)
    assert hit.occurrences == 3
    assert "get_active_window" in hit.subject
    assert "Workflow" in hit.recommendation


def test_unnecessary_model_call_detected(tmp_path):
    path = _build_full_log(tmp_path)
    findings = AuditAnalyzer().load(path).analyse()
    hit = next(f for f in findings if f.kind == Waste.UNNECESSARY_MODEL_CALL)
    assert hit.occurrences == 2
    assert "percent" in hit.subject
    assert "calculator" in hit.recommendation


def test_repeated_recovery_detected(tmp_path):
    path = _build_full_log(tmp_path)
    findings = AuditAnalyzer().load(path).analyse()
    hit = next(f for f in findings if f.kind == Waste.REPEATED_RECOVERY)
    assert hit.subject == "clipboard"
    assert hit.occurrences == 3
    assert "failed automation" in hit.recommendation


def test_failed_automation_detected(tmp_path):
    path = _build_full_log(tmp_path)
    findings = AuditAnalyzer().load(path).analyse()
    hit = next(f for f in findings if f.kind == Waste.FAILED_AUTOMATION)
    assert hit.subject == "app_open"
    assert hit.occurrences == 2


def test_high_cost_perception_detected(tmp_path):
    path = _build_full_log(tmp_path)
    findings = AuditAnalyzer().load(path).analyse()
    hit = next(f for f in findings if f.kind == Waste.HIGH_COST_PERCEPTION)
    assert hit.subject == "screenshot"
    assert hit.occurrences == 2
    assert "no resulting change" in hit.recommendation


def test_slow_path_detected(tmp_path):
    path = _build_full_log(tmp_path)
    findings = AuditAnalyzer().load(path).analyse()
    hit = next(f for f in findings if f.kind == Waste.SLOW_PATH)
    assert hit.subject == "app_open"
    assert hit.occurrences >= 2
    assert "slow path" in hit.recommendation


def test_all_seven_kinds_present(tmp_path):
    path = _build_full_log(tmp_path)
    findings = AuditAnalyzer().load(path).analyse()
    kinds = {f.kind for f in findings}
    assert kinds == set(Waste)


def test_findings_sorted_by_impact_descending(tmp_path):
    path = _build_full_log(tmp_path)
    findings = AuditAnalyzer().load(path).analyse()
    assert len(findings) >= 2
    impacts = [f.impact_ms for f in findings]
    assert impacts == sorted(impacts, reverse=True)


def test_malformed_lines_are_skipped_not_fatal(tmp_path):
    lines = [
        "{this is not json",
        "",
        "   ",
        json.dumps({"no_event_field": True}),
        _line(ts=_ts(5), event="task_started", task_id="ok1", detail="hello"),
        "[1, 2, 3]",  # valid json, wrong shape (not an object)
    ]
    path = _write(tmp_path, lines)

    analyzer = AuditAnalyzer().load(path)
    # The one well-formed entry with an "event" key survives.
    assert len(analyzer.entries) == 1
    assert analyzer.entries[0]["event"] == "task_started"

    # analyse() must not raise on a log that is mostly garbage.
    findings = analyzer.analyse()
    assert findings == []


def test_empty_log_is_safe(tmp_path):
    path = tmp_path / "audit.log"
    path.write_text("", encoding="utf-8")

    analyzer = AuditAnalyzer().load(path)
    assert analyzer.entries == []
    assert analyzer.analyse() == []


def test_missing_log_file_is_safe(tmp_path):
    analyzer = AuditAnalyzer().load(tmp_path / "does_not_exist.log")
    assert analyzer.entries == []
    assert analyzer.analyse() == []


def test_below_threshold_never_becomes_a_finding(tmp_path):
    # Two identical successful tool calls - one short of REPEATED_TOOL_MIN (3).
    lines = [
        _line(
            ts=_ts(10), event="tool_executed", tool="search_files",
            args={"pattern": "*.txt"}, status="success", detail="found",
            duration_ms=5.0,
        ),
        _line(
            ts=_ts(9), event="tool_executed", tool="search_files",
            args={"pattern": "*.txt"}, status="success", detail="found",
            duration_ms=5.0,
        ),
    ]
    path = _write(tmp_path, lines)
    findings = AuditAnalyzer().load(path).analyse()
    assert findings == []


def test_report_renders_a_table_and_top_n(tmp_path):
    path = _build_full_log(tmp_path)
    report = AuditAnalyzer().load(path).report()
    assert isinstance(report, OptimizationReport)
    text = report.render()
    assert "KIND" in text and "RECOMMENDATION" in text
    assert len(report.top(2)) == 2
    assert report.top(2) == report.findings[:2]


def test_empty_report_renders_friendly_message():
    report = OptimizationReport([])
    assert "No waste" in report.render()
