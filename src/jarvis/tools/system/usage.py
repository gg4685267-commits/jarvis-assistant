"""Answering 'what have I got open, and what am I actually using'."""

from __future__ import annotations

import asyncio
from typing import Any, Dict

from ...core.types import RiskLevel
from ..base import Tool, ToolContext, ToolResult


class AppUsageTool(Tool):
    name = "screen_time"
    description = (
        "How many apps are open, how long each has been used today, and how "
        "long each open app has gone unused. Use for 'what am I running', "
        "'what haven't I used', 'how long was I on Chrome today'."
    )
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = RiskLevel.SAFE
    category = "system"
    read_only = True

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        from ...upkeep.tracker import UsageTracker, get_tracker, windowed_apps

        tracker = get_tracker()
        live = tracker is not None
        if tracker is None:
            # No runtime watcher: report what is open now, without history.
            tracker = UsageTracker()
            apps = await asyncio.to_thread(windowed_apps)
            tracker.tick(apps.keys(), None, 0.0)

        report = tracker.report()
        report["history"] = live
        observation = (
            f"{report['apps_open']} apps open, "
            f"{report['apps_tracked_today']} used today"
            + ("" if live else " (usage history needs JARVIS running)")
        )
        return ToolResult.success(self.name, output=report, observation=observation)
