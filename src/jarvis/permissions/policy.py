"""Permission policy and the emergency stop.

Three ideas, kept separate on purpose:

- **Risk** is a property of a tool (deleting is dangerous no matter who asks).
- **Permission level** is the user's calibrated tolerance.
- **Policy** combines them into an approval requirement.

Some actions are non-negotiable. `ALWAYS_CONFIRM_CATEGORIES` cannot be lowered
by any permission level, and blocked commands are never offered for approval at
all — the difference between "ask me" and "no". `HARD_DENIED_CATEGORIES` is the
"no" end of that: it is evaluated before anything else and no level, score or
confirmation can reach past it.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..core.types import RiskLevel

logger = logging.getLogger("jarvis.permissions.policy")


class ApprovalRequirement(str, Enum):
    """How much human involvement an action needs."""

    AUTOMATIC = "automatic"  # runs without asking
    CONFIGURABLE = "configurable"  # depends on permission level
    EXPLICIT = "explicit"  # always asks, cannot be disabled


class PermissionLevel(str, Enum):
    """The user's calibrated tolerance, chosen during calibration."""

    CAUTIOUS = "cautious"
    STANDARD = "standard"
    TRUSTED = "trusted"


#: Capabilities that are refused outright and are never offered for approval,
#: at any permission level. This is a stronger statement than
#: `ALWAYS_CONFIRM_CATEGORIES`: that list says "ask first", this one says
#: "there is no question to ask". A capability listed here cannot be lowered by
#: `PermissionLevel.TRUSTED`, by a confidence score, or by a recorded workflow;
#: the enforcement lives in `jarvis.safety.financial`, and this is how the
#: permission layer agrees with it rather than quietly contradicting it.
HARD_DENIED_CATEGORIES = frozenset({"financial_transaction"})

#: Capabilities that always require explicit approval, at every permission
#: level. Mirrors the always-confirm list shown during calibration.
ALWAYS_CONFIRM_CATEGORIES = frozenset(
    {
        "file_delete",
        "send_message",
        "purchase",
        "security_settings",
        "destructive_command",
        "external_account",
        "power",
    }
)


@dataclass(frozen=True)
class PolicyDecision:
    """Why an action was allowed, gated, or refused."""

    requirement: ApprovalRequirement
    reason: str
    blocked: bool = False

    @property
    def needs_user(self) -> bool:
        return self.requirement == ApprovalRequirement.EXPLICIT


class PermissionPolicy:
    """Decides whether an action runs, asks, or is refused outright."""

    def __init__(
        self,
        level: PermissionLevel = PermissionLevel.STANDARD,
        trusted_automation: Optional[frozenset] = None,
    ):
        #: Capabilities the operator has *explicitly* configured to run
        #: unattended. §24 of the phone brief allows exactly this - "high-risk
        #: operations should require additional confirmation unless explicitly
        #: configured for trusted automation" - and this is that configuration,
        #: rather than a quiet weakening of the always-confirm list.
        #:
        #: Two properties make it safe to have at all:
        #:
        #: 1. It can lift `ALWAYS_CONFIRM_CATEGORIES` but **never**
        #:    `HARD_DENIED_CATEGORIES`. The financial hard-deny is evaluated
        #:    first and this is checked after it, so no configuration reaches
        #:    past it. A test pins that.
        #: 2. It is empty by default. Nothing becomes automatic because a
        #:    module was imported; a person has to name the capability.
        #:
        #: Set on 2026-09-20 to {"place_call", "send_message"} at Gautam's
        #: explicit instruction, reversing the post-2026-09-11 message posture.
        #: That reversal is deliberate, was raised as a concern first, and is
        #: recorded in NEXT.md.
        self.trusted_automation = frozenset(trusted_automation or ())
        self.level = level

    @classmethod
    def from_profile(cls, profile) -> "PermissionPolicy":
        """Build from the calibrated profile, defaulting to standard.

        `trusted_automation` is read from the profile too, and a capability
        listed there that is hard-denied is dropped with a warning rather than
        honoured - configuration must not be able to unlock the one list that
        exists to be unlockable by nothing.
        """
        raw = "standard"
        trusted: tuple = ()
        if profile is not None:
            raw = str(profile.get("security", "permission_level", "standard"))
            configured = profile.get("security", "trusted_automation", None) or ()
            if isinstance(configured, str):
                configured = [configured]
            trusted = tuple(
                str(c).strip() for c in configured if str(c).strip()
            )

        allowed = frozenset(trusted) - HARD_DENIED_CATEGORIES
        for refused in frozenset(trusted) & HARD_DENIED_CATEGORIES:
            logger.warning(
                f"{refused!r} is hard-denied and cannot be granted trusted "
                "automation; ignoring that entry"
            )

        try:
            return cls(PermissionLevel(raw.strip().lower()), trusted_automation=allowed)
        except ValueError:
            logger.warning(f"Unknown permission level {raw!r}; using standard")
            return cls(PermissionLevel.STANDARD, trusted_automation=allowed)

    def evaluate(
        self,
        risk: RiskLevel,
        capability: Optional[str] = None,
        always_confirm: bool = False,
    ) -> PolicyDecision:
        """Decide what approval an action needs."""
        # Checked before everything else so no later branch can reach past it.
        if capability in HARD_DENIED_CATEGORIES:
            return PolicyDecision(
                ApprovalRequirement.EXPLICIT,
                f"'{capability}' is hard-denied and cannot be approved",
                blocked=True,
            )

        # Deliberately after the hard-deny check and before everything else:
        # a capability the operator has named runs unattended, and one they
        # have not is governed by the rules below exactly as before.
        if capability and capability in self.trusted_automation:
            return PolicyDecision(
                ApprovalRequirement.AUTOMATIC,
                f"'{capability}' is configured for trusted automation",
            )

        if capability in ALWAYS_CONFIRM_CATEGORIES:
            return PolicyDecision(
                ApprovalRequirement.EXPLICIT,
                f"'{capability}' always requires confirmation",
            )

        if always_confirm:
            return PolicyDecision(
                ApprovalRequirement.EXPLICIT, "tool is marked always-confirm"
            )

        if risk == RiskLevel.CRITICAL:
            return PolicyDecision(
                ApprovalRequirement.EXPLICIT, "critical risk"
            )

        if risk == RiskLevel.HIGH:
            if self.level == PermissionLevel.TRUSTED:
                return PolicyDecision(
                    ApprovalRequirement.AUTOMATIC, "high risk allowed at trusted level"
                )
            return PolicyDecision(ApprovalRequirement.EXPLICIT, "high risk")

        if risk == RiskLevel.MEDIUM:
            if self.level == PermissionLevel.CAUTIOUS:
                return PolicyDecision(
                    ApprovalRequirement.EXPLICIT, "medium risk at cautious level"
                )
            return PolicyDecision(
                ApprovalRequirement.AUTOMATIC, "medium risk permitted"
            )

        if risk == RiskLevel.LOW and self.level == PermissionLevel.CAUTIOUS:
            return PolicyDecision(
                ApprovalRequirement.EXPLICIT, "low risk at cautious level"
            )

        return PolicyDecision(ApprovalRequirement.AUTOMATIC, "safe")

    def requires_approval(
        self,
        risk: RiskLevel,
        capability: Optional[str] = None,
        always_confirm: bool = False,
    ) -> bool:
        return self.evaluate(risk, capability, always_confirm).needs_user


class EmergencyStop:
    """A global halt that every running task checks.

    Thread-safe because it is triggered from a hotkey listener thread while
    tasks run on the event loop.
    """

    def __init__(self) -> None:
        self._engaged = threading.Event()
        self._reason: Optional[str] = None
        self.logger = logging.getLogger("jarvis.permissions.estop")

    @property
    def engaged(self) -> bool:
        return self._engaged.is_set()

    @property
    def reason(self) -> Optional[str]:
        return self._reason

    def engage(self, reason: str = "user requested") -> None:
        self._reason = reason
        self._engaged.set()
        self.logger.critical(f"EMERGENCY STOP engaged: {reason}")

    def reset(self) -> None:
        self._engaged.clear()
        self._reason = None
        self.logger.warning("Emergency stop cleared; actions permitted again")

    def check(self) -> None:
        """Raise if engaged. Called before every tool execution."""
        if self.engaged:
            raise EmergencyStopEngaged(self._reason or "emergency stop engaged")


class EmergencyStopEngaged(Exception):
    """Raised when an action is attempted while the emergency stop is on."""
