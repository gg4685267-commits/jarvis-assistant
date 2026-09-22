"""Executing model-written code without handing over the machine.

Four layers, because any single one of them has a hole and the only question is
whether the next layer catches it.

1. **Static analysis** (`analysis.analyse`) says what the code is *for*, before
   anything runs. Its output goes to the permission layer, not to the executor.
2. **Policy** refuses outright what must never run unattended - subprocess,
   dynamic evaluation, anything financial - and routes the rest to the
   project's existing confirmation machinery instead of inventing a second one.
3. **The interpreter** is smolagents' `LocalPythonExecutor`: an AST walker, not
   `exec`. There is no import of `os`, `socket` or `subprocess` to be had, and
   dunder traversal is refused at the interpreter level.
4. **Budget**: a wall-clock timeout and a cap on captured output, so a snippet
   cannot wedge the loop or hand back a gigabyte.

The desktop control the operator asked for happens through layer 3's
`additional_functions`: a curated namespace of *already-gated* callables. The
sandbox never sees `pyautogui`; it sees `click(...)`, and `click` is a function
that has already been through the permission gate. That inversion is the whole
design - capability comes from what is injected, never from what can be
imported.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from .analysis import ALWAYS_CONFIRM, NEVER_AUTOMATIC, Capability, Profile, analyse

logger = logging.getLogger("jarvis.codeact.sandbox")

#: Wall-clock ceiling for one snippet.
DEFAULT_TIMEOUT_S = 10

#: Cap on captured stdout, so a runaway print cannot exhaust memory.
MAX_OUTPUT_CHARS = 8000

#: Imports the sandbox permits on top of smolagents' safe base set. Chosen
#: because they compute and cannot reach outside the process.
SAFE_EXTRA_IMPORTS = (
    "math", "statistics", "json", "re", "datetime",
    "itertools", "collections", "decimal", "fractions",
)


class Decision(str, Enum):
    ALLOWED = "allowed"
    NEEDS_CONFIRMATION = "needs_confirmation"
    REFUSED = "refused"


@dataclass
class Verdict:
    """Whether a snippet may run, and the reason it can be argued with."""

    decision: Decision
    reason: str
    profile: Profile

    @property
    def runnable(self) -> bool:
        return self.decision is Decision.ALLOWED


@dataclass
class Execution:
    """What running a snippet actually did."""

    ok: bool
    result: Any = None
    stdout: str = ""
    error: str = ""
    elapsed_ms: float = 0.0
    verdict: Optional[Verdict] = None
    calls: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "result": repr(self.result)[:500],
            "stdout": self.stdout[:1000],
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "decision": self.verdict.decision.value if self.verdict else None,
            "reason": self.verdict.reason if self.verdict else "",
            "profile": self.verdict.profile.to_dict() if self.verdict else {},
            "gated_calls": self.calls,
        }


#: How a generated-code capability maps onto the project's own permission
#: vocabulary: (capability string understood by `permissions.policy`, risk).
#: Without this the bridge would be a second, parallel policy - which is how a
#: system ends up with two answers to "may this run".
_PROJECT_CAPABILITY: Dict[Capability, tuple] = {
    Capability.FINANCIAL: ("financial_transaction", "critical"),
    Capability.FILE_DELETE: ("file_delete", "critical"),
    Capability.MESSAGING: ("send_message", "high"),
    Capability.SUBPROCESS: ("destructive_command", "high"),
    Capability.NETWORK: ("external_account", "high"),
    Capability.FILE_WRITE: (None, "medium"),
    Capability.DESKTOP_INPUT: (None, "medium"),
    Capability.FILE_READ: (None, "low"),
    Capability.DYNAMIC: ("destructive_command", "critical"),
}


class PolicyBridge:
    """Maps a capability profile onto the project's existing permission model.

    Deliberately thin where a policy is attached: it translates, so there stays
    exactly one place where "may this run" is answered for the whole system.
    With no policy attached it falls back to the sets in `analysis`, which is a
    standalone default rather than a second opinion.

    **Trusted automation does not reach generated code.** `settings.yaml` lists
    `place_call` and `send_message` as trusted, and the permission layer will
    happily return AUTOMATIC for them. That decision was made about the operator
    asking JARVIS to message someone - not about a model-written snippet doing
    it unprompted, possibly shaped by a web page the assistant was reading.
    Honouring the lift here would silently widen a choice made in a different
    context, so the bridge takes the policy's refusals and ignores its
    permissions.
    """

    def __init__(
        self, policy: Optional[Any] = None, allow_confirmable: bool = False
    ) -> None:
        self.policy = policy
        #: When False, anything needing a human is refused rather than queued.
        #: False is the default because an unattended snippet has nobody to ask.
        self.allow_confirmable = allow_confirmable

    def _consult(self, profile: Profile) -> tuple:
        """Ask the real permission layer about each capability.

        Returns (blocked_reasons, confirm_reasons). Empty both means the policy
        had no objection - never that it granted anything.
        """
        if self.policy is None:
            return [], []

        from ..core.types import RiskLevel  # noqa: PLC0415 - optional at import

        blocked: List[str] = []
        confirm: List[str] = []
        for cap in sorted(profile.capabilities, key=lambda c: c.value):
            name, risk_name = _PROJECT_CAPABILITY.get(cap, (None, "medium"))
            try:
                decision = self.policy.evaluate(
                    RiskLevel(risk_name), capability=name
                )
            except Exception as e:  # noqa: BLE001 - a policy error must not open the gate
                logger.warning(f"permission policy raised for {cap.value}: {e}")
                confirm.append(f"{cap.value} (policy unavailable)")
                continue

            if getattr(decision, "blocked", False):
                blocked.append(f"{cap.value}: {decision.reason}")
            elif getattr(decision, "needs_user", False):
                confirm.append(f"{cap.value}: {decision.reason}")
            elif name and name in getattr(self.policy, "trusted_automation", ()):
                # The lift exists for the operator's own commands, not for code
                # the model wrote. Downgrade it back to a question.
                confirm.append(
                    f"{cap.value}: trusted automation is not extended to "
                    "generated code"
                )
        return blocked, confirm

    def judge(self, profile: Profile) -> Verdict:
        if profile.syntax_error:
            return Verdict(
                Decision.REFUSED,
                f"will not run unparsable code ({profile.syntax_error})",
                profile,
            )

        if profile.financial:
            return Verdict(
                Decision.REFUSED,
                "financial capability is hard denied; no confirmation unlocks it "
                "and this system exposes no override",
                profile,
            )

        if profile.escapes:
            return Verdict(
                Decision.REFUSED,
                f"sandbox escape attempt via {', '.join(sorted(set(profile.escapes)))}",
                profile,
            )

        blocked = profile.capabilities & NEVER_AUTOMATIC
        if blocked:
            names = ", ".join(sorted(c.value for c in blocked))
            return Verdict(
                Decision.REFUSED,
                f"capability never permitted from generated code: {names}",
                profile,
            )

        # The real permission layer, consulted rather than reimplemented. Its
        # refusals are binding; its permissions are not (see the class docstring).
        policy_blocked, policy_confirm = self._consult(profile)
        if policy_blocked:
            return Verdict(
                Decision.REFUSED,
                f"permission policy refused: {'; '.join(policy_blocked)}",
                profile,
            )

        confirmable = profile.capabilities & ALWAYS_CONFIRM
        if confirmable or profile.opaque or policy_confirm:
            reasons = [
                f"requires approval: {', '.join(sorted(c.value for c in confirmable))}"
            ] if confirmable else []
            if profile.opaque:
                reasons.append(
                    "static analysis could not resolve what this code does"
                )
            reasons.extend(policy_confirm)
            why = "; ".join(reasons)
            if not self.allow_confirmable:
                return Verdict(
                    Decision.REFUSED, why + " (no approver attached)", profile
                )
            return Verdict(Decision.NEEDS_CONFIRMATION, why, profile)

        return Verdict(Decision.ALLOWED, profile.describe(), profile)


class CodeSandbox:
    """Runs a snippet under analysis, policy, an AST interpreter, and a budget."""

    def __init__(
        self,
        tools: Optional[Dict[str, Callable]] = None,
        bridge: Optional[PolicyBridge] = None,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        extra_imports: tuple = SAFE_EXTRA_IMPORTS,
    ) -> None:
        self.tools = dict(tools or {})
        self.bridge = bridge or PolicyBridge()
        self.timeout_s = timeout_s
        self.extra_imports = list(extra_imports)
        self._executor = None
        #: Every gated tool call made by the last run, for the audit log.
        self.calls: List[str] = []

    def _wrap(self, name: str, fn: Callable) -> Callable:
        """Record every gated call, so the audit log can see inside the sandbox."""

        def recorded(*args, **kwargs):
            self.calls.append(name)
            return fn(*args, **kwargs)

        recorded.__name__ = name
        return recorded

    def _build(self):
        from smolagents.local_python_executor import (  # noqa: PLC0415
            LocalPythonExecutor,
        )

        executor = LocalPythonExecutor(
            additional_authorized_imports=self.extra_imports,
            max_print_outputs_length=MAX_OUTPUT_CHARS,
            timeout_seconds=self.timeout_s,
        )
        # `send_tools` is not optional and not only about tools: until it is
        # called the executor's static_tools is empty, so even `sum` and `len`
        # are refused as "not among the explicitly allowed tools". It merges the
        # supplied callables with smolagents' safe builtin set - which is also
        # the seam through which gated desktop control enters the sandbox.
        executor.send_tools(
            {name: self._wrap(name, fn) for name, fn in self.tools.items()}
        )
        return executor

    def check(self, code: str) -> Verdict:
        """Judge without running. Always available, never has side effects."""
        return self.bridge.judge(analyse(code))

    def run(self, code: str, approved: bool = False) -> Execution:
        """Analyse, judge, then execute only if permitted.

        `approved` is the human's yes, supplied by the caller after a
        NEEDS_CONFIRMATION verdict. It can promote a confirmable verdict; it can
        never promote a refusal, because a refusal is not a question.
        """
        self.calls = []
        verdict = self.check(code)

        if verdict.decision is Decision.REFUSED:
            return Execution(ok=False, error=verdict.reason, verdict=verdict)

        if verdict.decision is Decision.NEEDS_CONFIRMATION and not approved:
            return Execution(
                ok=False,
                error=f"awaiting approval: {verdict.reason}",
                verdict=verdict,
            )

        if self._executor is None:
            self._executor = self._build()

        started = time.perf_counter()
        try:
            output = self._executor(code)
            elapsed = (time.perf_counter() - started) * 1000.0
            return Execution(
                ok=True,
                result=getattr(output, "output", output),
                stdout=str(getattr(output, "logs", ""))[:MAX_OUTPUT_CHARS],
                elapsed_ms=elapsed,
                verdict=verdict,
                calls=list(self.calls),
            )
        except Exception as e:  # noqa: BLE001 - the interpreter raises many types
            elapsed = (time.perf_counter() - started) * 1000.0
            return Execution(
                ok=False,
                error=f"{type(e).__name__}: {e}",
                elapsed_ms=elapsed,
                verdict=verdict,
                calls=list(self.calls),
            )
