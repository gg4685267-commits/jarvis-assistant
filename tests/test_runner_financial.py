"""End to end: a payment tool call is refused by the runner and audited."""

from __future__ import annotations

import asyncio
import json

from jarvis.core.types import RiskLevel
from jarvis.permissions.audit import AuditLog
from jarvis.permissions.confirmation import PermissionManager
from jarvis.permissions.policy import (
    HARD_DENIED_CATEGORIES,
    PermissionLevel,
    PermissionPolicy,
)
from jarvis.safety.financial import FINANCIAL_BLOCKED_EVENT
from jarvis.tools.base import ExecutionStatus, Tool, ToolResult
from jarvis.tools.registry import ToolRegistry
from jarvis.tools.runner import ToolRunner


class ClickTool(Tool):
    name = "browser_click"
    description = "clicks"
    risk = RiskLevel.LOW
    category = "browser"

    def __init__(self):
        super().__init__()
        self.ran = False

    async def run(self, args, ctx):
        self.ran = True
        return ToolResult.success(self.name, observation="clicked")


def make_runner(tool, tmp_path, level=PermissionLevel.TRUSTED):
    registry = ToolRegistry()
    registry.register_all([tool])
    audit = AuditLog(tmp_path / "audit.log")
    runner = ToolRunner(
        registry=registry,
        policy=PermissionPolicy(level),
        permissions=PermissionManager(confirmation_handler=lambda *_: True),
        audit=audit,
    )
    return runner, audit


def test_pay_now_click_is_blocked_and_audited(tmp_path):
    tool = ClickTool()
    runner, _ = make_runner(tool, tmp_path)
    result = asyncio.run(
        runner.execute(
            "browser_click",
            {"text": "Pay now", "url": "https://shop.example.com/checkout/payment"},
        )
    )
    assert result.status is ExecutionStatus.BLOCKED
    assert tool.ran is False
    lines = [json.loads(line) for line in (tmp_path / "audit.log").read_text().splitlines()]
    assert any(entry.get("event") == FINANCIAL_BLOCKED_EVENT for entry in lines)
    assert FINANCIAL_BLOCKED_EVENT == "FINANCIAL_ACTION_BLOCKED"


def test_trusted_level_cannot_override():
    """No permission tier lowers the hard deny."""
    assert "financial_transaction" in HARD_DENIED_CATEGORIES
    decision = PermissionPolicy(PermissionLevel.TRUSTED).evaluate(
        RiskLevel.LOW, capability="financial_transaction"
    )
    assert decision.blocked is True


def test_ordinary_click_still_runs(tmp_path):
    tool = ClickTool()
    runner, _ = make_runner(tool, tmp_path)
    result = asyncio.run(runner.execute("browser_click", {"text": "Search"}))
    assert result.ok and tool.ran is True
