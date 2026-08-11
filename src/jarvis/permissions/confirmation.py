"""JARVIS Permission System - Confirmation gates for sensitive actions."""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, Optional

from ..core.types import PermissionDecision, RiskLevel, ToolCall


logger = logging.getLogger(__name__)


@dataclass
class ConfirmationRequest:
    """Request for user confirmation on a sensitive action."""
    id: str
    tool_name: str
    tool_args: Dict[str, Any]
    risk_level: RiskLevel
    description: str
    created_at: datetime = None
    expires_at: Optional[datetime] = None
    decision: Optional[PermissionDecision] = None
    decided_at: Optional[datetime] = None

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()

    @property
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at

    @property
    def is_decided(self) -> bool:
        return self.decision is not None


class PermissionManager:
    """Manages permission requests and confirmations."""

    def __init__(
        self,
        confirmation_handler: Optional[Callable[[ConfirmationRequest], bool]] = None,
        confirmation_timeout_seconds: int = 60,
    ):
        self.confirmation_handler = confirmation_handler
        self.confirmation_timeout = confirmation_timeout_seconds
        self.pending_requests: Dict[str, ConfirmationRequest] = {}
        self.logger = logging.getLogger("jarvis.permissions")

    def should_confirm(self, tool_name: str, risk_level: RiskLevel) -> bool:
        """Determine if a tool call should require confirmation."""
        return risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]

    def create_confirmation_request(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        risk_level: RiskLevel,
        description: str,
    ) -> ConfirmationRequest:
        """Create a new confirmation request."""
        from uuid import uuid4
        from datetime import timedelta

        request = ConfirmationRequest(
            id=str(uuid4()),
            tool_name=tool_name,
            tool_args=tool_args,
            risk_level=risk_level,
            description=description,
            expires_at=datetime.now() + timedelta(seconds=self.confirmation_timeout),
        )

        self.pending_requests[request.id] = request
        self.logger.warning(
            f"Confirmation required for {tool_name} ({risk_level}): {description}"
        )

        return request

    async def request_confirmation(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        risk_level: RiskLevel,
        description: str,
    ) -> PermissionDecision:
        """Request user confirmation (async, waits for response)."""
        request = self.create_confirmation_request(
            tool_name, tool_args, risk_level, description
        )

        if self.confirmation_handler:
            try:
                approved = await self._call_handler(request)
                request.decision = (
                    PermissionDecision.APPROVED
                    if approved
                    else PermissionDecision.DENIED
                )
            except asyncio.TimeoutError:
                request.decision = PermissionDecision.DENIED
                self.logger.warning(f"Confirmation timeout for {request.id}")
        else:
            # No handler set, defer the decision
            request.decision = PermissionDecision.DEFERRED
            self.logger.info(f"No confirmation handler, deferring decision for {request.id}")

        request.decided_at = datetime.now()
        return request.decision

    async def _call_handler(self, request: ConfirmationRequest) -> bool:
        """Call the confirmation handler with timeout."""
        loop = asyncio.get_event_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(None, self.confirmation_handler, request),
            timeout=self.confirmation_timeout,
        )

    def approve(self, request_id: str) -> bool:
        """Approve a confirmation request."""
        if request_id not in self.pending_requests:
            return False

        request = self.pending_requests[request_id]
        request.decision = PermissionDecision.APPROVED
        request.decided_at = datetime.now()
        self.logger.info(f"Approved: {request.tool_name}")
        return True

    def deny(self, request_id: str) -> bool:
        """Deny a confirmation request."""
        if request_id not in self.pending_requests:
            return False

        request = self.pending_requests[request_id]
        request.decision = PermissionDecision.DENIED
        request.decided_at = datetime.now()
        self.logger.warning(f"Denied: {request.tool_name}")
        return True

    def get_request(self, request_id: str) -> Optional[ConfirmationRequest]:
        """Get a confirmation request."""
        return self.pending_requests.get(request_id)

    def get_pending_requests(self) -> Dict[str, ConfirmationRequest]:
        """Get all pending requests."""
        return {
            rid: r
            for rid, r in self.pending_requests.items()
            if r.decision is None and not r.is_expired
        }

    def cleanup_expired(self) -> int:
        """Remove expired requests."""
        expired_ids = [
            rid for rid, r in self.pending_requests.items() if r.is_expired
        ]
        for rid in expired_ids:
            del self.pending_requests[rid]
        if expired_ids:
            self.logger.info(f"Cleaned up {len(expired_ids)} expired requests")
        return len(expired_ids)
