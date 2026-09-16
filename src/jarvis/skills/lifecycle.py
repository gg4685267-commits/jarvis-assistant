"""The ten-phase arc every application skill goes through.

`tools/apps` already draws one line that matters: reading is unattended,
sending always confirms. This module generalises that line into a full
lifecycle so it does not have to be re-derived, app by app, tool by tool:

    DISCOVER -> OPEN -> AUTHENTICATE -> READ -> SEARCH -> DRAFT -> PREPARE
        -> CONFIRM -> SEND -> VERIFY

Each phase carries a default policy - automatic, automatic-but-worth-logging,
must-ask-first, or refused outright - and an `AppSkill` consults that policy
on every call rather than deciding for itself. That is the point: the safety
boundary lives in one place (`PHASE_POLICY` plus the per-capability `risk`
override below), not copied into every handler that happens to send
something. A capability tagged `risk="financial"` is denied regardless of
which phase it sits in; a capability tagged `risk="outbound"` or `"public"`
is always confirmed, even if its phase would otherwise run automatically.

Financial denial is intentionally routed through `jarvis.safety.financial`
when that module is present, since a second agent is building the shared
financial-safety policy in parallel. The import is guarded: if that module is
not there yet (or its shape has changed underneath us), the fallback below
produces the exact same refusal, so this module never depends on load order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("jarvis.skills")

try:  # pragma: no cover - depends on a sibling module under parallel development
    from ..safety.financial import guard_financial_action as _external_financial_guard
except Exception:  # ImportError today; be generous about what else could go wrong
    _external_financial_guard = None  # type: ignore[assignment]


class Phase(str, Enum):
    """Where in an app-skill's arc a call sits."""

    DISCOVER = "discover"
    OPEN = "open"
    AUTHENTICATE = "authenticate"
    READ = "read"
    SEARCH = "search"
    DRAFT = "draft"
    PREPARE = "prepare"
    CONFIRM = "confirm"
    SEND = "send"
    VERIFY = "verify"


#: Phases in the order they naturally occur, for reporting and coverage math.
PHASE_ORDER: List[Phase] = list(Phase)


class PhasePolicy(str, Enum):
    """How much human involvement a phase needs before it runs."""

    AUTOMATIC = "automatic"
    #: Runs without asking, same as AUTOMATIC, but the effect is a reversible,
    #: private state change (e.g. a prepared-but-unsent draft) worth recording
    #: distinctly for later review rather than treating as a pure read.
    SAFE_AUTOMATIC = "safe_automatic"
    EXPLICIT_CONFIRMATION = "explicit_confirmation"
    DENY = "deny"


#: The default policy per phase. `AppSkill._policy_for` may escalate this for
#: an individual capability (never relax it) via `SkillCapability.risk`.
PHASE_POLICY: Dict[Phase, PhasePolicy] = {
    Phase.DISCOVER: PhasePolicy.AUTOMATIC,
    Phase.OPEN: PhasePolicy.AUTOMATIC,
    Phase.AUTHENTICATE: PhasePolicy.AUTOMATIC,
    Phase.READ: PhasePolicy.AUTOMATIC,
    Phase.SEARCH: PhasePolicy.AUTOMATIC,
    Phase.DRAFT: PhasePolicy.AUTOMATIC,
    Phase.PREPARE: PhasePolicy.SAFE_AUTOMATIC,
    Phase.CONFIRM: PhasePolicy.SAFE_AUTOMATIC,
    Phase.SEND: PhasePolicy.EXPLICIT_CONFIRMATION,
    Phase.VERIFY: PhasePolicy.AUTOMATIC,
}

#: Per-capability risk tags that escalate the phase's default policy.
#: "financial" always wins (DENY); "outbound"/"public" force at least a
#: confirmation, covering a phase whose *default* would otherwise be
#: automatic but whose specific handler publishes something outside the
#: user's own account.
_ESCALATING_RISK: Dict[str, PhasePolicy] = {
    "financial": PhasePolicy.DENY,
    "outbound": PhasePolicy.EXPLICIT_CONFIRMATION,
    "public": PhasePolicy.EXPLICIT_CONFIRMATION,
}

#: Order of severity, used to make sure a capability's risk tag can only ever
#: make a phase stricter than its default, never looser.
_SEVERITY = {
    PhasePolicy.AUTOMATIC: 0,
    PhasePolicy.SAFE_AUTOMATIC: 1,
    PhasePolicy.EXPLICIT_CONFIRMATION: 2,
    PhasePolicy.DENY: 3,
}


def _deny_financial(service: str, phase: Phase, capability_name: str) -> "PhaseResult":
    """The one path a financial action can take: refused, every time.

    Prefers `jarvis.safety.financial`'s own guard when it is importable, so
    that module's audit trail and policy text are the ones the user sees.
    Any failure to import or call it - including a signature mismatch, since
    that module is being written concurrently - falls back to a refusal that
    is worded and shaped identically, so behaviour never depends on which
    agent finished first.
    """
    reason = (
        f"{service}.{capability_name} touches money or financial instruments; "
        "this is never automatic and cannot be confirmed around"
    )
    if _external_financial_guard is not None:
        try:
            _external_financial_guard(service=service, phase=phase.value, action=capability_name, reason=reason)
        except Exception:
            logger.debug(
                "jarvis.safety.financial guard raised; using the internal deny",
                exc_info=True,
            )
    else:
        logger.info("financial action denied (no jarvis.safety.financial yet): %s", reason)
    return PhaseResult(phase=phase, ok=False, denied=True, reason=reason)


@dataclass
class PhaseResult:
    """What came out of asking a skill to run one phase."""

    phase: Phase
    ok: bool
    output: Any = None
    observation: str = ""
    needs_confirmation: bool = False
    denied: bool = False
    error: Optional[str] = None
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.reason and self.error:
            self.reason = self.error


@dataclass
class SkillCapability:
    """One phase's handler, and what it takes to invoke it."""

    phase: Phase
    name: str
    handler: Callable[..., Any]
    requires_auth: bool = True
    #: "normal" (use the phase's default policy), "outbound"/"public"
    #: (always confirm), or "financial" (always deny).
    risk: str = "normal"


class AppSkill:
    """Base for one app's implementation of the lifecycle.

    A subclass declares `service` and returns its `SkillCapability` list from
    `capabilities()`; everything else - policy lookup, the confirm/deny gate,
    bookkeeping for what is pending confirmation - is shared here so no
    per-app subclass has to re-derive it.
    """

    service: str = "unknown"

    def __init__(self) -> None:
        self._capabilities: Dict[Phase, SkillCapability] = {}
        #: kwargs from a `run()` that stopped at EXPLICIT_CONFIRMATION,
        #: keyed by phase, so a bare `confirm(phase)` can replay them.
        self._pending: Dict[Phase, Dict[str, Any]] = {}
        for capability in self.capabilities():
            self._capabilities[capability.phase] = capability

    def capabilities(self) -> List[SkillCapability]:
        """The phases this skill actually implements. Override per app."""
        return []

    def supports(self, phase: Phase) -> bool:
        return phase in self._capabilities

    def implemented_phases(self) -> List[Phase]:
        """Phases with a real handler, in lifecycle order. The coverage number."""
        return [phase for phase in PHASE_ORDER if phase in self._capabilities]

    def _policy_for(self, capability: SkillCapability) -> PhasePolicy:
        base = PHASE_POLICY.get(capability.phase, PhasePolicy.EXPLICIT_CONFIRMATION)
        escalation = _ESCALATING_RISK.get(capability.risk)
        if escalation is None:
            return base
        return escalation if _SEVERITY[escalation] > _SEVERITY[base] else base

    def run(self, phase: Phase, **kwargs: Any) -> PhaseResult:
        """Ask this skill to perform `phase`, subject to its policy.

        AUTOMATIC and SAFE_AUTOMATIC execute immediately. EXPLICIT_CONFIRMATION
        stops here - the handler is not called - and returns a result the
        caller must act on by calling `confirm(phase, ...)`. DENY never
        executes, from `run()` or from `confirm()`.
        """
        capability = self._capabilities.get(phase)
        if capability is None:
            return PhaseResult(
                phase=phase, ok=False,
                error=f"{self.service} has no {phase.value} capability",
            )

        policy = self._policy_for(capability)
        if policy is PhasePolicy.DENY:
            return _deny_financial(self.service, phase, capability.name)

        if policy is PhasePolicy.EXPLICIT_CONFIRMATION:
            self._pending[phase] = dict(kwargs)
            return PhaseResult(
                phase=phase, ok=False, needs_confirmation=True,
                observation=f"{self.service}.{capability.name} needs your confirmation before it runs",
                reason="explicit confirmation required",
            )

        return self._execute(capability, phase, kwargs)

    def confirm(self, phase: Phase, **kwargs: Any) -> PhaseResult:
        """Execute a phase that `run()` stopped at EXPLICIT_CONFIRMATION.

        Uses the kwargs given here if any, otherwise replays what `run()` was
        called with. A DENY phase stays denied - confirming is not a way
        around it. Confirming a phase that was never asked for, and that
        carries no kwargs of its own, is refused rather than guessed at.
        """
        capability = self._capabilities.get(phase)
        if capability is None:
            return PhaseResult(
                phase=phase, ok=False,
                error=f"{self.service} has no {phase.value} capability",
            )

        policy = self._policy_for(capability)
        if policy is PhasePolicy.DENY:
            return _deny_financial(self.service, phase, capability.name)

        call_kwargs = kwargs if kwargs else self._pending.pop(phase, None)
        if call_kwargs is None:
            return PhaseResult(
                phase=phase, ok=False,
                error=f"nothing pending confirmation for {self.service}.{capability.name}",
            )
        self._pending.pop(phase, None)
        return self._execute(capability, phase, call_kwargs)

    def _execute(self, capability: SkillCapability, phase: Phase, kwargs: Dict[str, Any]) -> PhaseResult:
        try:
            output = capability.handler(**kwargs)
        except Exception as exc:  # the handler's failure, not this module's
            logger.exception("%s.%s failed", self.service, capability.name)
            return PhaseResult(phase=phase, ok=False, error=str(exc))
        return PhaseResult(
            phase=phase, ok=True, output=output,
            observation=f"{self.service}.{capability.name} completed",
        )


class SkillRegistry:
    """Where every app's skill lives, and the coverage report used to claim
    "verified X/Y phases" honestly - counting only phases with a real handler."""

    def __init__(self) -> None:
        self._skills: Dict[str, AppSkill] = {}

    def register(self, skill: AppSkill) -> None:
        self._skills[skill.service] = skill

    def get(self, service: str) -> Optional[AppSkill]:
        return self._skills.get(service)

    def services(self) -> List[str]:
        return sorted(self._skills)

    def coverage(self) -> Dict[str, List[Phase]]:
        """Which phases each registered skill actually implements."""
        return {service: skill.implemented_phases() for service, skill in self._skills.items()}
