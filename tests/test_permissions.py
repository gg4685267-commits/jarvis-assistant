"""Tests for the permission system — confirmation gates on sensitive actions."""

import asyncio
from datetime import datetime, timedelta

import pytest

from jarvis.core.types import PermissionDecision, RiskLevel
from jarvis.permissions.confirmation import ConfirmationRequest, PermissionManager


@pytest.fixture
def manager() -> PermissionManager:
    return PermissionManager()


@pytest.mark.parametrize(
    "risk,expected",
    [
        (RiskLevel.SAFE, False),
        (RiskLevel.LOW, False),
        (RiskLevel.MEDIUM, False),
        (RiskLevel.HIGH, True),
        (RiskLevel.CRITICAL, True),
    ],
)
def test_should_confirm_by_risk(manager, risk, expected):
    assert manager.should_confirm("some_tool", risk) is expected


def test_request_is_tracked_as_pending(manager):
    request = manager.create_confirmation_request(
        "delete_file", {"path": "x.txt"}, RiskLevel.HIGH, "Delete x.txt"
    )

    assert request.id in manager.get_pending_requests()
    assert request.is_decided is False


def test_approve_marks_decision(manager):
    request = manager.create_confirmation_request(
        "delete_file", {"path": "x.txt"}, RiskLevel.HIGH, "Delete x.txt"
    )

    assert manager.approve(request.id) is True
    assert request.decision == PermissionDecision.APPROVED
    assert request.is_decided is True
    assert request.id not in manager.get_pending_requests()


def test_deny_marks_decision(manager):
    request = manager.create_confirmation_request(
        "shutdown", {}, RiskLevel.CRITICAL, "Shut down the machine"
    )

    assert manager.deny(request.id) is True
    assert request.decision == PermissionDecision.DENIED


def test_decide_on_unknown_request_returns_false(manager):
    assert manager.approve("no-such-id") is False
    assert manager.deny("no-such-id") is False


@pytest.mark.asyncio
async def test_no_handler_defers_rather_than_approving(manager):
    decision = await manager.request_confirmation(
        "delete_file", {"path": "x.txt"}, RiskLevel.HIGH, "Delete x.txt"
    )

    assert decision == PermissionDecision.DEFERRED
    assert decision != PermissionDecision.APPROVED


@pytest.mark.asyncio
async def test_handler_approval_is_honored():
    manager = PermissionManager(confirmation_handler=lambda request: True)

    decision = await manager.request_confirmation(
        "delete_file", {"path": "x.txt"}, RiskLevel.HIGH, "Delete x.txt"
    )

    assert decision == PermissionDecision.APPROVED


@pytest.mark.asyncio
async def test_handler_rejection_is_honored():
    manager = PermissionManager(confirmation_handler=lambda request: False)

    decision = await manager.request_confirmation(
        "delete_file", {"path": "x.txt"}, RiskLevel.HIGH, "Delete x.txt"
    )

    assert decision == PermissionDecision.DENIED


@pytest.mark.asyncio
async def test_handler_timeout_denies_rather_than_approves():
    def slow_handler(request):
        import time

        time.sleep(2)
        return True

    manager = PermissionManager(
        confirmation_handler=slow_handler, confirmation_timeout_seconds=1
    )

    decision = await manager.request_confirmation(
        "delete_file", {"path": "x.txt"}, RiskLevel.CRITICAL, "Delete x.txt"
    )

    assert decision == PermissionDecision.DENIED


def test_expired_request_is_not_pending(manager):
    request = manager.create_confirmation_request(
        "delete_file", {"path": "x.txt"}, RiskLevel.HIGH, "Delete x.txt"
    )
    request.expires_at = datetime.now() - timedelta(seconds=1)

    assert request.is_expired is True
    assert request.id not in manager.get_pending_requests()


def test_cleanup_expired_removes_stale_requests(manager):
    request = manager.create_confirmation_request(
        "delete_file", {"path": "x.txt"}, RiskLevel.HIGH, "Delete x.txt"
    )
    request.expires_at = datetime.now() - timedelta(seconds=1)

    assert manager.cleanup_expired() == 1
    assert manager.get_request(request.id) is None
