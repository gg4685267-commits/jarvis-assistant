"""Failure diagnosis and alternative strategies.

Retrying is the right move only when the failure was transient. Most real
failures are not: a path is wrong, a window is not focused, an argument was
rejected. Repeating those verbatim just fails again more slowly.

So this classifies *why* a step failed and proposes a different route to the
same goal - search for the file rather than re-reading a bad path, focus the
window rather than typing into nothing.

Two invariants this file must never break:

1. Repair steps are ordinary steps. They are validated against the registry and
   executed by the same runner, so they face the same permission gate.
2. Nothing in NEVER_RETRY is ever repaired automatically. A destructive action
   that may have half-happened is a decision for a person, not a heuristic.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("jarvis.recovery")


class FailureKind(str, Enum):
    """Why a step failed, which determines what to try instead."""

    NOT_FOUND = "not_found"          # a path/target does not exist
    BAD_ARGUMENT = "bad_argument"    # arguments rejected before execution
    WRONG_STATE = "wrong_state"      # the world was not ready for this action
    PERMISSION = "permission"        # refused or denied, not a bug
    TIMEOUT = "timeout"              # took too long, may succeed again
    TRANSIENT = "transient"          # generic failure worth one more attempt
    UNVERIFIED = "unverified"        # claimed success, reality disagreed
    # Added with the phone bridge. Both are deliberately NOT repairable:
    # swapping in a different step cannot plug a phone in, and cannot make an
    # Android build expose an API it does not have. The remedy is already in
    # the error text, and retrying would only delay showing it to the user.
    DEVICE_OFFLINE = "device_offline"  # the phone is not reachable
    UNSUPPORTED = "unsupported"        # this device cannot do or report this
    UNKNOWN = "unknown"

    @property
    def repairable(self) -> bool:
        """Whether an alternative strategy is worth attempting at all."""
        return self in _REPAIRABLE


_REPAIRABLE = frozenset(
    {
        FailureKind.NOT_FOUND,
        FailureKind.BAD_ARGUMENT,
        FailureKind.WRONG_STATE,
        FailureKind.UNVERIFIED,
    }
)

#: Error-text signatures, most specific first. Matching on the message is
#: unavoidable here: tools surface OS errors as strings.
_SIGNATURES: tuple[tuple[str, FailureKind], ...] = (
    # Phone signatures come first: "the phone bridge is offline" also contains
    # nothing that would match below, but "no phone is attached" would be read
    # as NOT_FOUND and sent to `search_files`, which is absurd for a phone.
    (r"phone bridge is offline|no phone is attached|adb is not installed|"
     r"not accepted this computer's key|device not found|"
     r"shell is not answering|phone is attached but",
     FailureKind.DEVICE_OFFLINE),
    (r"does not report|no supported way|cannot be verified and will not be "
     r"claimed|has no implementation on this transport",
     FailureKind.UNSUPPORTED),
    (r"denied|refused by policy|declined|not permitted", FailureKind.PERMISSION),
    (r"timed out|timeout", FailureKind.TIMEOUT),
    (r"no such file|does not exist|not found|cannot find|is not readable",
     FailureKind.NOT_FOUND),
    (r"missing required argument|must not be empty|invalid|unknown tool|"
     r"unexpected keyword|not a valid", FailureKind.BAD_ARGUMENT),
    (r"no window|not focused|not running|no active|already exists|in use",
     FailureKind.WRONG_STATE),
)


@dataclass
class Diagnosis:
    """What went wrong, and what to do about it."""

    kind: FailureKind
    reason: str
    #: Concrete alternative steps to run before re-attempting the original.
    repair: List[Dict[str, Any]] = field(default_factory=list)
    #: Replacement arguments for the original step, when the fix is the args.
    corrected_args: Optional[Dict[str, Any]] = None
    retry_original: bool = True

    @property
    def actionable(self) -> bool:
        return bool(self.repair) or self.corrected_args is not None

    def describe(self) -> str:
        what = (
            f"{len(self.repair)} repair step(s)"
            if self.repair
            else "corrected arguments"
            if self.corrected_args
            else "no alternative"
        )
        return f"{self.kind.value}: {self.reason} -> {what}"


def classify(result, verification=None) -> FailureKind:
    """Determine why a step failed, from its status and message."""
    status = getattr(getattr(result, "status", None), "value", "") or ""
    if status in ("denied", "blocked"):
        return FailureKind.PERMISSION
    if status == "timeout":
        return FailureKind.TIMEOUT
    if verification is not None and getattr(verification, "contradicted", False):
        return FailureKind.UNVERIFIED

    text = (getattr(result, "error", None) or "").lower()
    return next(
        (kind for pattern, kind in _SIGNATURES if re.search(pattern, text)),
        FailureKind.TRANSIENT if status == "failed" else FailureKind.UNKNOWN,
    )


class RecoveryPlanner:
    """Proposes an alternative route after a step fails.

    Strategies are deterministic and registry-checked. A strategy that would
    need a tool this system does not have simply does not fire, rather than
    producing a plan that fails later.
    """

    def __init__(self, registry, never_repair=frozenset()):
        self.registry = registry
        self.never_repair = never_repair
        self.logger = logger

    def _has(self, *tools: str) -> bool:
        return all(self.registry.get_tool(name) is not None for name in tools)

    def diagnose(self, step, result, verification=None) -> Diagnosis:
        """Classify the failure and propose a concrete alternative."""
        kind = classify(result, verification)
        detail = (getattr(result, "error", None) or "").strip() or (
            getattr(verification, "detail", "") if verification else ""
        )

        # A destructive action that may have partially applied is never
        # repaired automatically, whatever the cause looks like.
        if step.tool in self.never_repair:
            return Diagnosis(kind, f"{detail} (not auto-repairable)", retry_original=False)

        if kind == FailureKind.PERMISSION:
            return Diagnosis(kind, detail or "you declined", retry_original=False)

        if kind is FailureKind.DEVICE_OFFLINE:
            # The detail already carries the exact remedy from
            # `PhoneBridge._offline_detail`. Repeating the same command at a
            # phone that is not there is the definition of a silent failure
            # with extra steps.
            return Diagnosis(
                kind,
                detail or "the phone is not reachable",
                retry_original=False,
            )

        if kind is FailureKind.UNSUPPORTED:
            return Diagnosis(
                kind,
                detail or "this device cannot do that",
                retry_original=False,
            )

        handler = getattr(self, f"_repair_{kind.value}", None)
        diagnosis = handler(step, result, detail) if handler else None
        return diagnosis or Diagnosis(kind, detail or "no further detail")

    # ---- strategies --------------------------------------------------------

    def _repair_not_found(self, step, result, detail) -> Optional[Diagnosis]:
        """A path was wrong: search for the file by name and use what is found."""
        target = next(
            (step.args[key] for key in ("path", "source", "directory")
             if isinstance(step.args.get(key), str)),
            None,
        )
        if not target or not self._has("search_files"):
            return None

        candidate = Path(str(target))
        return Diagnosis(
            FailureKind.NOT_FOUND,
            f"{candidate.name} was not where the plan expected",
            repair=[
                {
                    "tool": "search_files",
                    "args": {"pattern": candidate.name, "directory": str(candidate.parent.parent)
                             if candidate.parent.parent.name else str(Path.home())},
                    "intent": f"locate {candidate.name}",
                    "expectation": f"a path ending in {candidate.name}",
                    "feeds": "path",
                }
            ],
        )

    def _repair_wrong_state(self, step, result, detail) -> Optional[Diagnosis]:
        """The world was not ready: put it in the right state, then retry."""
        if step.tool in ("type_text", "press_keys") and self._has("get_active_window"):
            return Diagnosis(
                FailureKind.WRONG_STATE,
                "input needs a focused window",
                repair=[{"tool": "get_active_window", "args": {},
                         "intent": "check which window has focus",
                         "expectation": "the intended window is in front"}],
            )
        if step.tool == "focus_window" and self._has("list_windows"):
            return Diagnosis(
                FailureKind.WRONG_STATE,
                "the requested window was not found",
                repair=[{"tool": "list_windows", "args": {},
                         "intent": "see what is actually open",
                         "expectation": "the real window titles"}],
            )
        return None

    def _repair_unverified(self, step, result, detail) -> Optional[Diagnosis]:
        """Claimed success, reality disagreed: look before trying again."""
        inspectors = {
            "open_application": ("list_windows", {}),
            "focus_window": ("get_active_window", {}),
            "create_file": ("read_file", {"path": step.args.get("path", "")}),
            "close_application": ("list_processes", {}),
        }
        choice = inspectors.get(step.tool)
        if not choice or not self._has(choice[0]):
            return None

        tool, args = choice
        return Diagnosis(
            FailureKind.UNVERIFIED,
            detail or f"{step.tool} could not be confirmed",
            repair=[{"tool": tool, "args": args,
                     "intent": f"inspect real state after {step.tool}",
                     "expectation": "actual state, to compare against the claim"}],
        )

    def _repair_bad_argument(self, step, result, detail) -> Optional[Diagnosis]:
        """Arguments were rejected: fix what is deterministically fixable."""
        corrected = {
            key: str(Path(value).expanduser())
            for key, value in step.args.items()
            if key in ("path", "source", "destination", "directory")
            and isinstance(value, str)
            and value.startswith("~")
        }
        if not corrected:
            return None
        return Diagnosis(
            FailureKind.BAD_ARGUMENT,
            "a path was not expanded",
            corrected_args={**step.args, **corrected},
        )

    # ---- applying a repair -------------------------------------------------

    @staticmethod
    def adopt(step, repair_step: Dict[str, Any], repair_result) -> Optional[Dict[str, Any]]:
        """Feed a repair step's finding back into the original step's arguments.

        Only fires for repairs that declared what they produce (`feeds`), so a
        diagnostic look-around never silently rewrites the plan.
        """
        field = repair_step.get("feeds")
        if not field or not getattr(repair_result, "ok", False):
            return None

        output = getattr(repair_result, "output", None)
        found = (
            output.get("matches") or output.get("files") or output.get("results")
            if isinstance(output, dict)
            else None
        )
        first = next(
            (m.get("path") if isinstance(m, dict) else m for m in (found or [])), None
        )
        return {**step.args, field: str(first)} if first else None
