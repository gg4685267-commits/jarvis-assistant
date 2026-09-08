"""Session reconstruction: "what was I doing?" and "continue my work".

Both answers are assembled from recorded state - the timeline, task history,
step-level records, durable task snapshots, and semantic memory. Nothing here
invents a narrative: if there is no recorded activity, it says so.

"Continue my work" deliberately stops at *proposing* resumption. Replaying
side-effecting steps without the user looking is precisely the autonomy this
project gates, so this returns a plan to approve, never an execution.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger("jarvis.recall")


def _humanize(when: Optional[str]) -> str:
    """'about 20 minutes ago' from an ISO timestamp."""
    if not when:
        return "at an unknown time"
    try:
        moment = datetime.fromisoformat(str(when))
    except (ValueError, TypeError):
        return str(when)

    delta = datetime.now() - moment
    seconds = delta.total_seconds()
    if seconds < 90:
        return "just now"
    if seconds < 3600:
        return f"about {int(seconds // 60)} minutes ago"
    if seconds < 86400:
        return f"about {int(seconds // 3600)} hours ago"
    return f"{delta.days} days ago"


async def reconstruct(engine, hours: int = 12) -> Dict[str, Any]:
    """What the user was doing, from what was actually recorded."""
    memory = getattr(engine, "memory", None)
    since = datetime.now() - timedelta(hours=hours)

    tasks: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    if memory is not None:
        tasks = memory.recent_tasks(limit=8)
        events = memory.timeline(limit=25, since=since)
        try:
            failures = [
                {
                    "content": m.content,
                    "when": m.created_at.isoformat(),
                    "task_id": m.metadata.get("task_id"),
                }
                for m in await memory.recall(
                    "error failure could not", limit=5, entry_type="step_failure"
                )
            ]
        except Exception as e:
            logger.debug(f"failure recall failed: {e}")

    interrupted = engine.task_store.interrupted(limit=5)

    context = None
    try:
        context = await engine.context_engine.build(request="what was I doing")
    except Exception as e:
        logger.debug(f"context build failed: {e}")

    last_task = tasks[0] if tasks else None
    files = _files_touched(memory, last_task)

    summary = _summarize(last_task, interrupted, events, context, files)

    return {
        "summary": summary,
        "last_task": last_task,
        "recent_tasks": tasks,
        "interrupted": interrupted,
        "recent_events": events,
        "recent_failures": failures,
        "files": files,
        "context": context.to_dict() if context else None,
        "window": f"last {hours}h",
    }


def _files_touched(memory, last_task: Optional[Dict[str, Any]]) -> List[str]:
    """Files named in the steps of the most recent task."""
    if memory is None or not last_task:
        return []
    files: List[str] = []
    try:
        import json

        for step in memory.steps_for(last_task["task_id"]):
            args = json.loads(step.get("args") or "{}")
            for key in ("path", "source", "destination", "directory"):
                value = args.get(key)
                if value and str(value) not in files:
                    files.append(str(value))
    except Exception as e:
        logger.debug(f"file extraction failed: {e}")
    return files[:10]


def _summarize(last_task, interrupted, events, context, files) -> str:
    if not last_task and not interrupted and not events:
        return (
            "I have no record of recent activity. Nothing has run through me yet, "
            "so there is nothing to reconstruct."
        )

    parts: List[str] = []
    if last_task:
        parts.append(
            f"Your last request was \"{last_task.get('request')}\" "
            f"{_humanize(last_task.get('created_at'))}, which "
            f"{last_task.get('status')}."
        )
        if last_task.get("error"):
            parts.append(f"It stopped because: {last_task['error']}.")

    if interrupted:
        parts.append(
            f"{len(interrupted)} task(s) were left mid-flight: "
            + "; ".join(str(t.get("request"))[:60] for t in interrupted[:3])
            + "."
        )

    if files:
        parts.append("Files involved: " + ", ".join(files[:5]) + ".")

    if context and context.active_window:
        parts.append(f"You are currently in: {context.active_window}.")
    if context and context.project:
        parts.append(f"Project: {context.project}.")

    return " ".join(parts)


async def resumable(engine) -> Dict[str, Any]:
    """Unfinished work, plus the concrete steps that remain.

    Returns a proposal. Execution stays a user decision so autonomous
    resumption never gains authority a manual run would not have.
    """
    interrupted = engine.task_store.interrupted(limit=5)
    memory = getattr(engine, "memory", None)
    unfinished = memory.unfinished_tasks(limit=5) if memory is not None else []

    candidates: List[Dict[str, Any]] = []
    seen = set()

    for record in interrupted:
        state = record.get("state") or {}
        steps = state.get("steps", []) if isinstance(state, dict) else []
        remaining = [
            s
            for s in steps
            if s.get("status") in ("pending", "running", "failed", "skipped")
        ]
        candidates.append(
            {
                "task_id": record.get("task_id"),
                "request": record.get("request"),
                "intent": record.get("intent"),
                "status": record.get("status"),
                "when": _humanize(record.get("updated_at")),
                "completed_steps": [
                    s.get("intent") for s in steps if s.get("status") == "succeeded"
                ],
                "remaining_steps": [
                    {"tool": s.get("tool"), "intent": s.get("intent"), "args": s.get("args")}
                    for s in remaining
                ],
                "source": "interrupted",
            }
        )
        seen.add(record.get("task_id"))

    for record in unfinished:
        if record.get("task_id") in seen:
            continue
        candidates.append(
            {
                "task_id": record.get("task_id"),
                "request": record.get("request"),
                "intent": record.get("intent"),
                "status": record.get("status"),
                "when": _humanize(record.get("created_at")),
                "error": record.get("error"),
                "remaining_steps": [],
                "source": "history",
            }
        )

    context = None
    try:
        context = await engine.context_engine.build(request="continue my work")
    except Exception as e:
        logger.debug(f"context build failed: {e}")

    if not candidates:
        return {
            "resumable": False,
            "summary": "Nothing is unfinished. Every recorded task reached a terminal state.",
            "candidates": [],
            "context": context.to_dict() if context else None,
        }

    top = candidates[0]
    remaining = top.get("remaining_steps") or []
    summary = (
        f"You have {len(candidates)} unfinished item(s). The most recent is "
        f"\"{top['request']}\" ({top['status']}, {top['when']})."
    )
    if remaining:
        summary += (
            f" {len(remaining)} step(s) remain, starting with "
            f"{remaining[0]['tool']}. Approve to resume."
        )
    else:
        summary += " No step-level state was captured, so it would replan from scratch."

    return {
        "resumable": True,
        "summary": summary,
        "candidates": candidates,
        "context": context.to_dict() if context else None,
    }
