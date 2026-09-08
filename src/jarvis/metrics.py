"""Execution metrics - the self-checking loop.

Every action produces an expectation and an observation, and the gap between
them is the only honest signal of whether this system is getting better or
worse. This records that gap.

Counters only, held in memory and optionally flushed to JSON. Deliberately not
a metrics backend: the point is that `jarvis health` can answer "is the planner
producing plans that work?" without any infrastructure.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("jarvis.metrics")


@dataclass
class Metrics:
    """Success, failure, and latency counters across the run."""

    tasks_total: int = 0
    tasks_succeeded: int = 0
    tasks_failed: int = 0
    tasks_cancelled: int = 0
    planner_errors: int = 0
    tool_calls: int = 0
    tool_failures: int = 0
    retries: int = 0
    verifications: int = 0
    verification_failures: int = 0
    verification_unverifiable: int = 0
    recoveries_attempted: int = 0
    recoveries_succeeded: int = 0
    task_latencies_ms: List[float] = field(default_factory=list)
    tool_latencies_ms: List[float] = field(default_factory=list)
    failures_by_tool: Counter = field(default_factory=Counter)
    calls_by_tool: Counter = field(default_factory=Counter)
    started_at: datetime = field(default_factory=datetime.now)

    # ---- recording ---------------------------------------------------------

    def record_task(self, task) -> None:
        self.tasks_total += 1
        status = task.status.value
        if status == "succeeded":
            self.tasks_succeeded += 1
        elif status == "cancelled":
            self.tasks_cancelled += 1
        else:
            self.tasks_failed += 1

        if task.duration_ms:
            self.task_latencies_ms.append(task.duration_ms)
        self.retries += sum(max(0, s.attempts - 1) for s in task.steps)

    def record_tool(self, tool: str, result) -> None:
        self.tool_calls += 1
        self.calls_by_tool[tool] += 1
        if result.duration_ms:
            self.tool_latencies_ms.append(result.duration_ms)
        if not result.ok:
            self.tool_failures += 1
            self.failures_by_tool[tool] += 1

    def record_verification(self, tool: str, verification) -> None:
        self.verifications += 1
        outcome = verification.outcome.value
        if outcome == "contradicted":
            self.verification_failures += 1
        elif outcome == "unverifiable":
            self.verification_unverifiable += 1

    def record_recovery(self, success: bool) -> None:
        self.recoveries_attempted += 1
        self.recoveries_succeeded += int(success)

    def record_planner_error(self) -> None:
        self.planner_errors += 1

    # ---- reporting ---------------------------------------------------------

    @staticmethod
    def _rate(numerator: int, denominator: int) -> float:
        return round(numerator / denominator, 4) if denominator else 0.0

    @staticmethod
    def _p50(values: List[float]) -> Optional[float]:
        return round(statistics.median(values), 1) if values else None

    @staticmethod
    def _p95(values: List[float]) -> Optional[float]:
        if not values:
            return None
        ordered = sorted(values)
        index = min(len(ordered) - 1, int(len(ordered) * 0.95))
        return round(ordered[index], 1)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "uptime_s": round((datetime.now() - self.started_at).total_seconds(), 1),
            "tasks": {
                "total": self.tasks_total,
                "succeeded": self.tasks_succeeded,
                "failed": self.tasks_failed,
                "cancelled": self.tasks_cancelled,
                "success_rate": self._rate(self.tasks_succeeded, self.tasks_total),
                "latency_p50_ms": self._p50(self.task_latencies_ms),
                "latency_p95_ms": self._p95(self.task_latencies_ms),
            },
            "tools": {
                "calls": self.tool_calls,
                "failures": self.tool_failures,
                "failure_rate": self._rate(self.tool_failures, self.tool_calls),
                "latency_p50_ms": self._p50(self.tool_latencies_ms),
                "worst": self.failures_by_tool.most_common(5),
                "busiest": self.calls_by_tool.most_common(5),
            },
            "verification": {
                "checked": self.verifications,
                "contradicted": self.verification_failures,
                "unverifiable": self.verification_unverifiable,
                "failure_rate": self._rate(
                    self.verification_failures, self.verifications
                ),
            },
            "recovery": {
                "attempted": self.recoveries_attempted,
                "succeeded": self.recoveries_succeeded,
                "rate": self._rate(self.recoveries_succeeded, self.recoveries_attempted),
            },
            "planner": {"errors": self.planner_errors},
            "retries": self.retries,
        }

    def save(self, path: Path) -> None:
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(self.snapshot(), indent=2, default=str), encoding="utf-8"
            )
        except Exception as e:
            logger.debug(f"metrics save failed: {e}")

    def render(self) -> str:
        s = self.snapshot()
        tasks, tools, verify = s["tasks"], s["tools"], s["verification"]
        lines = [
            f"Tasks       {tasks['succeeded']}/{tasks['total']} succeeded "
            f"({tasks['success_rate']:.0%} success)",
            f"Tools       {tools['calls']} calls, {tools['failures']} failed "
            f"({tools['failure_rate']:.0%} failure)",
            f"Verified    {verify['checked']} checked, "
            f"{verify['contradicted']} contradicted, "
            f"{verify['unverifiable']} unverifiable",
            f"Retries     {s['retries']}",
            f"Recovery    {s['recovery']['succeeded']}/{s['recovery']['attempted']} repaired",
            f"Planner     {s['planner']['errors']} errors",
        ]
        if tasks["latency_p50_ms"]:
            lines.append(
                f"Latency     task p50 {tasks['latency_p50_ms']:.0f}ms / "
                f"p95 {tasks['latency_p95_ms']:.0f}ms"
            )
        if tools["worst"]:
            lines.append(
                "Worst tools " + ", ".join(f"{t}({n})" for t, n in tools["worst"])
            )
        return "\n".join(lines)
