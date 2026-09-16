"""Mine the audit log for waste and recommend concrete engineering fixes.

The audit log (`jarvis.permissions.audit.AuditLog`) is a JSON-lines trace of
every tool call, plan, recovery and automation firing - written to be
grep-able, not to be analysed. That is exactly what makes it useful here: it
is the ground truth of what JARVIS actually spent time doing, not what it was
designed to do. This module reads that trace the way a profiler reads a call
graph - looking for the same call made over and over, a plan shape that keeps
getting replanned instead of replayed, a tool that is slow every time, a
recovery loop that never resolves - and turns each pattern into a `Finding`
with a specific, actionable recommendation.

This module never changes anything. It only points. Turning a finding into an
actual code change, workflow, or automation is always a separate, human step.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("jarvis.optimize")

# ---- thresholds -------------------------------------------------------------
# Every detector requires more than one occurrence before it speaks up. A
# single slow call or a single failure is noise, not waste; the value of this
# module is in patterns a human would otherwise have to notice by hand.

REPEATED_TOOL_MIN = 3
REDUNDANT_PLAN_MIN = 3
UNNECESSARY_MODEL_CALL_MIN = 2
REPEATED_RECOVERY_MIN = 3
FAILED_AUTOMATION_MIN = 2
HIGH_COST_PERCEPTION_MIN = 2
SLOW_TOOL_MIN_COUNT = 2
SLOW_TOOL_AVG_MS = 1500.0
SLOW_TOOL_EXTREME_MS = 5000.0

_ARITH_WORD_RE = re.compile(r"percent|%|\bplus\b|\bminus\b|\btimes\b|divided", re.I)
_ARITH_SYMBOL_RE = re.compile(r"\d+\s*[+*/-]\s*\d+")
_PLAN_DETAIL_RE = re.compile(r"^\s*\d+\s+steps?:\s*(.*)$", re.I)
_DIGITS_RE = re.compile(r"\d+(\.\d+)?")


def _looks_arithmetic(text: str) -> bool:
    """Whether a request reads like pure arithmetic a calculator could answer.

    Deliberately loose: it does not try to parse the expression, only to
    notice the shape - an operator word or symbol together with at least two
    numbers - so it catches "17 percent of 4820" as readily as "12 + 7".
    """
    if _ARITH_SYMBOL_RE.search(text):
        return True
    return bool(_ARITH_WORD_RE.search(text)) and len(_DIGITS_RE.findall(text)) >= 2


class Waste(str, Enum):
    """The kinds of waste this analyser knows how to recognise."""

    SLOW_PATH = "slow_path"
    REPEATED_TOOL = "repeated_tool"
    REDUNDANT_PLANNER_STEP = "redundant_planner_step"
    UNNECESSARY_MODEL_CALL = "unnecessary_model_call"
    FAILED_AUTOMATION = "failed_automation"
    REPEATED_RECOVERY = "repeated_recovery"
    HIGH_COST_PERCEPTION = "high_cost_perception"


@dataclass
class Finding:
    """One recognised pattern of waste, with a concrete fix attached."""

    kind: Waste
    subject: str
    occurrences: int
    evidence: Tuple[str, ...]
    impact_ms: float
    recommendation: str
    confidence: float


def _parse_ts(value: Any) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _confidence(occurrences: int, base: float = 0.3, step: float = 0.12) -> float:
    """More recurrences deserve more trust, but never full certainty."""
    return round(min(0.95, base + step * occurrences), 3)


def _canonical_args(args: Optional[Dict[str, Any]]) -> str:
    try:
        return json.dumps(args or {}, sort_keys=True, default=str)
    except TypeError:
        return str(args)


def _is_perception_tool(tool: Optional[str]) -> bool:
    if not tool:
        return False
    lowered = tool.lower()
    return any(marker in lowered for marker in ("screen", "vision", "capture"))


class AuditAnalyzer:
    """Loads a JSON-lines audit log and mines it for waste findings."""

    def __init__(self) -> None:
        self.entries: List[Dict[str, Any]] = []

    def load(self, path: Path) -> "AuditAnalyzer":
        """Read the audit log defensively - a malformed line is skipped, never fatal."""
        path = Path(path)
        entries: List[Dict[str, Any]] = []
        if not path.is_file():
            logger.info(f"no audit log at {path}; analysing an empty trace")
            self.entries = entries
            return self

        try:
            raw_lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as e:
            logger.error(f"could not read audit log {path}: {e}")
            self.entries = entries
            return self

        skipped = 0
        for line in raw_lines:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(entry, dict) or "event" not in entry:
                skipped += 1
                continue
            entry["_ts"] = _parse_ts(entry.get("ts"))
            entries.append(entry)

        if skipped:
            logger.info(f"skipped {skipped} malformed audit line(s) in {path}")
        self.entries = entries
        return self

    def analyse(self, window_hours: int = 168) -> List[Finding]:
        """All findings in the trailing `window_hours`, most impactful first."""
        cutoff = datetime.now() - timedelta(hours=window_hours)
        window = [
            e for e in self.entries if e.get("_ts") is None or e["_ts"] >= cutoff
        ]

        findings: List[Finding] = []
        findings.extend(self._detect_repeated_tool(window))
        findings.extend(self._detect_redundant_planner_step(window))
        findings.extend(self._detect_unnecessary_model_call(window))
        findings.extend(self._detect_repeated_recovery(window))
        findings.extend(self._detect_failed_automation(window))
        findings.extend(self._detect_high_cost_perception(window))
        findings.extend(self._detect_slow_path(window))

        findings.sort(key=lambda f: f.impact_ms, reverse=True)
        return findings

    def report(self, window_hours: int = 168) -> "OptimizationReport":
        return OptimizationReport(self.analyse(window_hours))

    # ---- detectors -----------------------------------------------------

    @staticmethod
    def _task_durations(entries: List[Dict[str, Any]]) -> Dict[str, float]:
        durations: Dict[str, float] = {}
        for e in entries:
            if e.get("event") in ("task_succeeded", "task_failed"):
                task_id = e.get("task_id")
                duration = e.get("duration_ms")
                if task_id and isinstance(duration, (int, float)):
                    durations[task_id] = float(duration)
        return durations

    def _detect_repeated_tool(self, entries: List[Dict[str, Any]]) -> List[Finding]:
        """The same tool run with identical arguments, over and over."""
        groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for e in entries:
            if e.get("event") != "tool_executed" or e.get("status") != "success":
                continue
            tool = e.get("tool")
            if not tool:
                continue
            groups[(tool, _canonical_args(e.get("args")))].append(e)

        findings: List[Finding] = []
        for (tool, args_key), calls in groups.items():
            if len(calls) < REPEATED_TOOL_MIN:
                continue
            durations = [c["duration_ms"] for c in calls if isinstance(c.get("duration_ms"), (int, float))]
            impact = sum(durations) if durations else float(len(calls))
            evidence = tuple(f"{c.get('ts')} {tool}" for c in calls[:3])
            findings.append(
                Finding(
                    kind=Waste.REPEATED_TOOL,
                    subject=f"{tool}({args_key})",
                    occurrences=len(calls),
                    evidence=evidence,
                    impact_ms=impact,
                    recommendation=(
                        f"'{tool}' was called with identical arguments {len(calls)} times; "
                        "add a deterministic fast path that answers this exact call "
                        "without going through the planner."
                    ),
                    confidence=_confidence(len(calls)),
                )
            )
        return findings

    def _detect_redundant_planner_step(
        self, entries: List[Dict[str, Any]]
    ) -> List[Finding]:
        """The same plan shape gets (re)planned instead of replayed."""
        durations = self._task_durations(entries)
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in entries:
            if e.get("event") != "plan_created":
                continue
            detail = e.get("detail") or ""
            match = _PLAN_DETAIL_RE.match(detail)
            signature = match.group(1).strip() if match else detail.strip()
            if not signature:
                continue
            groups[signature].append(e)

        findings: List[Finding] = []
        for signature, plans in groups.items():
            if len(plans) < REDUNDANT_PLAN_MIN:
                continue
            impact = sum(durations.get(p.get("task_id"), 0.0) for p in plans)
            evidence = tuple(f"{p.get('ts')} task={p.get('task_id')}" for p in plans[:3])
            findings.append(
                Finding(
                    kind=Waste.REDUNDANT_PLANNER_STEP,
                    subject=signature,
                    occurrences=len(plans),
                    evidence=evidence,
                    impact_ms=impact,
                    recommendation=(
                        f"The plan '{signature}' has been (re)planned {len(plans)} times; "
                        "save it as a Workflow (jarvis.workflows) and replay it instead of "
                        "invoking the planner again."
                    ),
                    confidence=_confidence(len(plans)),
                )
            )
        return findings

    def _detect_unnecessary_model_call(
        self, entries: List[Dict[str, Any]]
    ) -> List[Finding]:
        """A planner+LLM round trip spent answering something deterministic."""
        requests: Dict[str, str] = {}
        plan_steps: Dict[str, List[str]] = {}
        answer_durations: Dict[str, float] = defaultdict(float)
        for e in entries:
            task_id = e.get("task_id")
            if not task_id:
                continue
            if e.get("event") == "task_started":
                requests[task_id] = e.get("detail") or ""
            elif e.get("event") == "plan_created":
                detail = e.get("detail") or ""
                match = _PLAN_DETAIL_RE.match(detail)
                tools = match.group(1).strip() if match else detail
                plan_steps[task_id] = [t.strip() for t in tools.split(";") if t.strip()]
            elif e.get("event") == "tool_executed" and e.get("tool") == "answer":
                if isinstance(e.get("duration_ms"), (int, float)):
                    answer_durations[task_id] += float(e["duration_ms"])

        groups: Dict[str, List[str]] = defaultdict(list)
        for task_id, steps in plan_steps.items():
            if steps != ["answer"]:
                continue
            request = requests.get(task_id, "")
            if not _looks_arithmetic(request):
                continue
            template = _DIGITS_RE.sub("#", request.lower())
            groups[template].append(task_id)

        findings: List[Finding] = []
        for template, task_ids in groups.items():
            if len(task_ids) < UNNECESSARY_MODEL_CALL_MIN:
                continue
            impact = sum(answer_durations.get(t, 0.0) for t in task_ids)
            evidence = tuple(task_ids[:3])
            findings.append(
                Finding(
                    kind=Waste.UNNECESSARY_MODEL_CALL,
                    subject=template,
                    occurrences=len(task_ids),
                    evidence=evidence,
                    impact_ms=impact,
                    recommendation=(
                        f"Requests shaped like '{template}' were planned and sent to the "
                        f"model {len(task_ids)} times to compute a deterministic answer; "
                        "add a calculator fast path that skips planning for this shape."
                    ),
                    confidence=_confidence(len(task_ids)),
                )
            )
        return findings

    def _detect_repeated_recovery(self, entries: List[Dict[str, Any]]) -> List[Finding]:
        """A tool that keeps needing recovery, task after task."""
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in entries:
            event = e.get("event")
            if event == "tool_refused" and e.get("tool"):
                groups[e["tool"]].append(e)
            elif event == "step_diagnosed":
                detail = e.get("detail") or ""
                tool = detail.split(":", 1)[0].strip()
                if tool:
                    groups[tool].append(e)

        findings: List[Finding] = []
        for tool, events in groups.items():
            if len(events) < REPEATED_RECOVERY_MIN:
                continue
            evidence = tuple(f"{e.get('ts')} {e.get('detail')}" for e in events[:3])
            findings.append(
                Finding(
                    kind=Waste.REPEATED_RECOVERY,
                    subject=tool,
                    occurrences=len(events),
                    evidence=evidence,
                    impact_ms=float(len(events)) * 500.0,
                    recommendation=(
                        f"'{tool}' has needed recovery or diagnosis {len(events)} times; "
                        "add argument validation up front, or treat this shape as a known "
                        "failed automation so the planner stops retrying it blindly."
                    ),
                    confidence=_confidence(len(events)),
                )
            )
        return findings

    def _detect_failed_automation(self, entries: List[Dict[str, Any]]) -> List[Finding]:
        """A rule whose action fails or gets disabled, repeatedly."""
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in entries:
            event = e.get("event")
            tool = e.get("tool")
            if not tool:
                continue
            if event == "automation_disabled" or (
                event == "automation_result" and e.get("status") == "failed"
            ):
                groups[tool].append(e)

        findings: List[Finding] = []
        for tool, events in groups.items():
            if len(events) < FAILED_AUTOMATION_MIN:
                continue
            evidence = tuple(f"{e.get('ts')} {e.get('event')}: {e.get('detail')}" for e in events[:3])
            findings.append(
                Finding(
                    kind=Waste.FAILED_AUTOMATION,
                    subject=tool,
                    occurrences=len(events),
                    evidence=evidence,
                    impact_ms=float(len(events)) * 1000.0,
                    recommendation=(
                        f"Automation(s) driving '{tool}' failed or were disabled "
                        f"{len(events)} times; fix the rule's condition/action or remove "
                        "it rather than leaving it to poll and fail unattended."
                    ),
                    confidence=_confidence(len(events)),
                )
            )
        return findings

    def _detect_high_cost_perception(
        self, entries: List[Dict[str, Any]]
    ) -> List[Finding]:
        """A screenshot/vision call repeated with no resulting state change."""
        last_detail: Dict[str, str] = {}
        no_change: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in entries:
            if e.get("event") != "tool_executed" or not _is_perception_tool(e.get("tool")):
                continue
            tool = e["tool"]
            detail = e.get("detail")
            if detail is not None and last_detail.get(tool) == detail:
                no_change[tool].append(e)
            if detail is not None:
                last_detail[tool] = detail

        findings: List[Finding] = []
        for tool, events in no_change.items():
            if len(events) < HIGH_COST_PERCEPTION_MIN:
                continue
            durations = [e["duration_ms"] for e in events if isinstance(e.get("duration_ms"), (int, float))]
            impact = sum(durations) if durations else float(len(events)) * 300.0
            evidence = tuple(f"{e.get('ts')} {e.get('detail')}" for e in events[:3])
            findings.append(
                Finding(
                    kind=Waste.HIGH_COST_PERCEPTION,
                    subject=tool,
                    occurrences=len(events),
                    evidence=evidence,
                    impact_ms=impact,
                    recommendation=(
                        f"'{tool}' was invoked {len(events)} times in a row with no "
                        "resulting change on screen; cache the last observation or gate "
                        "the capture behind a cheap change-detection check."
                    ),
                    confidence=_confidence(len(events)),
                )
            )
        return findings

    def _detect_slow_path(self, entries: List[Dict[str, Any]]) -> List[Finding]:
        """A tool that is consistently, or extremely, slow."""
        groups: Dict[str, List[float]] = defaultdict(list)
        for e in entries:
            if e.get("event") != "tool_executed":
                continue
            tool = e.get("tool")
            duration = e.get("duration_ms")
            if tool and isinstance(duration, (int, float)):
                groups[tool].append(float(duration))

        findings: List[Finding] = []
        for tool, durations in groups.items():
            avg = mean(durations)
            if len(durations) >= SLOW_TOOL_MIN_COUNT and avg >= SLOW_TOOL_AVG_MS:
                occurrences = len(durations)
                impact = sum(durations)
            elif max(durations) >= SLOW_TOOL_EXTREME_MS:
                occurrences = 1
                impact = max(durations)
            else:
                continue
            findings.append(
                Finding(
                    kind=Waste.SLOW_PATH,
                    subject=tool,
                    occurrences=occurrences,
                    evidence=(f"avg={avg:.0f}ms over {len(durations)} call(s), max={max(durations):.0f}ms",),
                    impact_ms=impact,
                    recommendation=(
                        f"'{tool}' averages {avg:.0f}ms per call; this is a slow path - "
                        "profile it, cache its result, or replace it with a lighter "
                        "alternative rather than paying this cost on every call."
                    ),
                    confidence=_confidence(occurrences),
                )
            )
        return findings


@dataclass
class OptimizationReport:
    """A compact, human-readable rendering of a set of findings."""

    findings: List[Finding]

    def top(self, n: int = 5) -> List[Finding]:
        return list(self.findings[:n])

    def render(self) -> str:
        if not self.findings:
            return "No waste findings in the analysed window."

        header = f"{'KIND':<24}{'SUBJECT':<32}{'N':>4}{'IMPACT_MS':>12}  RECOMMENDATION"
        lines = [header, "-" * len(header)]
        for f in self.findings:
            subject = f.subject if len(f.subject) <= 30 else f.subject[:27] + "..."
            lines.append(
                f"{f.kind.value:<24}{subject:<32}{f.occurrences:>4}{f.impact_ms:>12.0f}  {f.recommendation}"
            )
        return "\n".join(lines)
