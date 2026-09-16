"""The single path through which any tool executes.

Every guard lives here rather than in individual tools, so a tool author cannot
forget one and a new tool is safe by construction. Order matters:

    emergency stop -> financial hard block -> registry lookup -> validation
    -> policy -> approval -> run

Approval is requested *after* validation so the user is never asked to approve
a malformed call, and *before* execution so nothing has happened yet if they
decline.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ..core.types import PermissionDecision, RiskLevel
from ..permissions.audit import AuditLog
from ..permissions.confirmation import PermissionManager
from ..permissions.policy import (
    EmergencyStop,
    EmergencyStopEngaged,
    PermissionPolicy,
)
from ..safety.financial import (
    FINANCIAL_BLOCKED_EVENT,
    FinancialGuard,
    action_from_tool_call,
)
from .base import ExecutionStatus, Tool, ToolContext, ToolResult
from .registry import ToolRegistry

logger = logging.getLogger("jarvis.tools.runner")


class ToolRunner:
    """Executes registered tools under policy."""

    def __init__(
        self,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        permissions: PermissionManager,
        audit: Optional[AuditLog] = None,
        emergency_stop: Optional[EmergencyStop] = None,
        financial_guard: Optional[FinancialGuard] = None,
    ):
        self.registry = registry
        self.policy = policy
        self.permissions = permissions
        self.audit = audit
        self.estop = emergency_stop or EmergencyStop()
        # Optional only so a caller can widen it; passing None still gets a
        # real guard, because "no guard" must not be reachable by omission.
        self.financial_guard = financial_guard or FinancialGuard()
        self.logger = logger

    async def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        ctx: Optional[ToolContext] = None,
    ) -> ToolResult:
        ctx = ctx or ToolContext()
        args = args or {}

        try:
            self.estop.check()
        except EmergencyStopEngaged as e:
            return self._refuse(tool_name, args, f"emergency stop: {e}", ExecutionStatus.BLOCKED)

        # The financial hard block sits ahead of the registry, the policy and
        # any approval prompt, so that nothing downstream - a permission level,
        # a confidence score, a replayed workflow - can reach past it.
        financial = self.financial_guard.evaluate(
            action_from_tool_call(tool_name, args)
        )
        if financial.is_hard_denied:
            self._record(
                FINANCIAL_BLOCKED_EVENT,
                tool_name,
                args,
                ExecutionStatus.BLOCKED.value,
                None,
                detail=f"{financial.reason} [{financial.matched_signal}]",
            )
            return self._refuse(
                tool_name,
                args,
                f"financial hard block: {financial.reason}",
                ExecutionStatus.BLOCKED,
            )

        tool = self.registry.get_executable(tool_name)
        if tool is None:
            # Either unknown, or declarative-only and not runnable here.
            known = self.registry.get_tool(tool_name)
            reason = (
                f"'{tool_name}' is not an executable tool"
                if known
                else f"unknown tool '{tool_name}'"
            )
            return self._refuse(tool_name, args, reason, ExecutionStatus.BLOCKED)

        error = tool.validate(args)
        if error:
            return self._refuse(tool_name, args, error, ExecutionStatus.FAILED)

        # A tool may refine its risk per invocation - `git status` and
        # `Remove-Item -Recurse` are the same tool but not the same danger.
        risk = tool.risk
        capability = getattr(tool, "capability", None)
        if hasattr(tool, "effective_risk"):
            risk = tool.effective_risk(args)
            if risk in (RiskLevel.SAFE, RiskLevel.LOW):
                # Genuinely safe invocations should not inherit the tool's
                # always-confirm capability tag.
                capability = None

        decision = self.policy.evaluate(
            risk,
            capability=capability,
            always_confirm=tool.always_confirm,
        )

        if decision.blocked:
            return self._refuse(
                tool_name, args, decision.reason, ExecutionStatus.BLOCKED
            )

        if decision.needs_user:
            approved = await self._request_approval(tool, args, decision.reason, risk)
            if not approved:
                return self._refuse(
                    tool_name,
                    args,
                    "not approved by user",
                    ExecutionStatus.DENIED,
                    approval="denied",
                )

        # Re-check: approval can take time, and the stop may have been hit.
        try:
            self.estop.check()
        except EmergencyStopEngaged as e:
            return self._refuse(
                tool_name, args, f"emergency stop: {e}", ExecutionStatus.BLOCKED
            )

        result = await tool.execute(args, ctx)
        self._record(
            "tool_executed",
            tool_name,
            args,
            result.status.value,
            tool.risk,
            approval="approved" if decision.needs_user else "automatic",
            task_id=ctx.task_id,
            detail=result.error or result.observation,
            duration_ms=result.duration_ms,
        )
        return result

    async def _request_approval(
        self,
        tool: Tool,
        args: Dict[str, Any],
        reason: str,
        risk: RiskLevel,
    ) -> bool:
        description = self._describe_action(tool, args, reason)
        self._record(
            "approval_requested", tool.name, args, None, risk, detail=description
        )

        decision = await self.permissions.request_confirmation(
            tool.name, args, risk, description
        )
        return decision == PermissionDecision.APPROVED

    @staticmethod
    def _describe_action(tool: Tool, args: Dict[str, Any], reason: str) -> str:
        """Plain statement of what is about to happen, for the approval prompt."""
        detail = ", ".join(f"{k}={v!r}" for k, v in list(args.items())[:4])
        return f"{tool.description.rstrip('.')} ({detail}) - {reason}"

    def _refuse(
        self,
        tool_name: str,
        args: Dict[str, Any],
        reason: str,
        status: ExecutionStatus,
        approval: Optional[str] = None,
    ) -> ToolResult:
        self.logger.warning(f"Refused {tool_name}: {reason}")
        self._record(
            "tool_refused",
            tool_name,
            args,
            status.value,
            None,
            approval=approval,
            detail=reason,
        )
        return ToolResult.failure(tool_name, reason, status)

    def _record(
        self,
        event: str,
        tool: str,
        args: Dict[str, Any],
        status: Optional[str],
        risk: Optional[RiskLevel],
        approval: Optional[str] = None,
        task_id: Optional[str] = None,
        detail: Optional[str] = None,
        duration_ms: Optional[float] = None,
    ) -> None:
        if self.audit is None:
            return
        self.audit.record(
            event=event,
            tool=tool,
            args=args,
            status=status,
            risk=risk.value if risk else None,
            approval=approval,
            task_id=task_id,
            detail=detail,
            duration_ms=duration_ms,
        )
