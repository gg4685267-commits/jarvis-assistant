"""Tool execution primitives.

A Tool is the only thing the LLM can cause to happen. Everything here exists to
make that boundary explicit: typed arguments, a declared risk level, a hard
timeout, a cancellation path, and a structured result that says what actually
happened rather than what was intended.
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional

from ..core.types import RiskLevel

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 30.0


class ExecutionStatus(str, Enum):
    """Terminal state of a single tool execution."""

    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    DENIED = "denied"  # permission refused
    BLOCKED = "blocked"  # refused by policy, never offered to the user


@dataclass
class ToolResult:
    """What a tool execution actually produced.

    `observation` is deliberately separate from `output`: it is a short factual
    statement of resulting state, used by the verification loop to check the
    world matches expectation rather than trusting the return value.
    """

    tool: str
    status: ExecutionStatus
    output: Any = None
    error: Optional[str] = None
    observation: Optional[str] = None
    duration_ms: float = 0.0
    started_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == ExecutionStatus.SUCCESS

    def summary(self) -> str:
        if self.ok:
            return self.observation or f"{self.tool} completed"
        return f"{self.tool} {self.status.value}: {self.error or 'no detail'}"

    def for_llm(self) -> Dict[str, Any]:
        """Compact form fed back into the model."""
        payload: Dict[str, Any] = {"tool": self.tool, "status": self.status.value}
        if self.ok:
            payload["result"] = self.output
            if self.observation:
                payload["observed"] = self.observation
        else:
            payload["error"] = self.error or self.status.value
        return payload

    @classmethod
    def success(
        cls,
        tool: str,
        output: Any = None,
        observation: Optional[str] = None,
        **metadata: Any,
    ) -> "ToolResult":
        return cls(
            tool=tool,
            status=ExecutionStatus.SUCCESS,
            output=output,
            observation=observation,
            metadata=metadata,
        )

    @classmethod
    def failure(
        cls,
        tool: str,
        error: str,
        status: ExecutionStatus = ExecutionStatus.FAILED,
        **metadata: Any,
    ) -> "ToolResult":
        return cls(tool=tool, status=status, error=error, metadata=metadata)


class ToolError(Exception):
    """Raised by a tool when it cannot complete. Caught by the runner."""


class PolicyViolation(ToolError):
    """Raised when an action is refused outright, regardless of permission.

    This is distinct from needing confirmation: a policy violation is never
    presented to the user as an approvable choice.
    """


@dataclass
class ToolContext:
    """Ambient state a tool may consult during execution."""

    task_id: Optional[str] = None
    cancel_event: Optional[asyncio.Event] = None
    profile: Any = None
    dry_run: bool = False

    @property
    def cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise asyncio.CancelledError()

    def preference(self, section: str, key: str, default: Any = None) -> Any:
        if self.profile is None:
            return default
        value = self.profile.get(section, key, None)
        return default if value is None else value


class Tool(ABC):
    """Base class for every executable capability."""

    #: unique identifier the model calls
    name: str = ""
    #: shown to the model; be precise, this drives tool selection
    description: str = ""
    #: JSON schema for arguments
    parameters: Dict[str, Any] = {"type": "object", "properties": {}, "required": []}
    risk: RiskLevel = RiskLevel.SAFE
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    #: grouping used by `jarvis tools` and agent tool selection
    category: str = "general"
    #: force confirmation even when the risk level would not
    always_confirm: bool = False
    #: True when the tool only observes. Read-only tools are the only ones the
    #: engine may run concurrently: two reads cannot interfere, while two
    #: writes - or a read racing a write - can silently reorder reality.
    read_only: bool = False
    #: Python modules this tool imports at execution time. A registered tool
    #: whose dependency is absent is worse than a missing one: the planner
    #: builds a valid plan around it and only discovers the truth mid-execution.
    requires: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.logger = logging.getLogger(f"jarvis.tool.{self.name}")

    @classmethod
    def missing_dependencies(cls) -> tuple[str, ...]:
        """Declared imports that cannot actually be resolved here.

        Cached per class: import probing is cheap but this is consulted on
        every plan, and the answer cannot change within a process.
        """
        cached = cls.__dict__.get("_missing")
        if cached is not None:
            return cached

        import importlib.util

        missing = tuple(
            module
            for module in cls.requires
            if importlib.util.find_spec(module) is None
        )
        cls._missing = missing
        return missing

    @classmethod
    def runtime_available(cls) -> bool:
        """Whether this tool can actually run on this machine, right now."""
        return not cls.missing_dependencies()

    @abstractmethod
    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Perform the action. Raise ToolError on failure; the runner handles it."""

    def validate(self, args: Dict[str, Any]) -> Optional[str]:
        """Check arguments before execution. Return an error string, or None."""
        schema = self.parameters or {}
        for required in schema.get("required", []):
            if required not in args:
                return f"missing required argument: {required}"
            if args[required] in (None, ""):
                return f"argument '{required}' must not be empty"
        return None

    def describe(self) -> Dict[str, Any]:
        """Row used by `jarvis tools`."""
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "risk": self.risk.value,
            "confirms": self.needs_confirmation,
            "timeout_s": self.timeout_seconds,
        }

    @property
    def needs_confirmation(self) -> bool:
        return self.always_confirm or self.risk in (
            RiskLevel.HIGH,
            RiskLevel.CRITICAL,
        )

    def to_openai_format(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    # ---- execution wrapper -------------------------------------------------

    async def execute(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Run with validation, timeout, and cancellation enforced.

        Tools never manage their own timeout or exception reporting; doing it
        here means a badly written tool cannot hang the assistant.
        """
        started = time.perf_counter()

        error = self.validate(args)
        if error:
            return ToolResult.failure(self.name, error)

        if ctx.cancelled:
            return ToolResult.failure(
                self.name, "cancelled before start", ExecutionStatus.CANCELLED
            )

        try:
            result = await asyncio.wait_for(
                self.run(args, ctx), timeout=self.timeout_seconds
            )
        except asyncio.TimeoutError:
            result = ToolResult.failure(
                self.name,
                f"timed out after {self.timeout_seconds:g}s",
                ExecutionStatus.TIMEOUT,
            )
        except asyncio.CancelledError:
            result = ToolResult.failure(
                self.name, "cancelled", ExecutionStatus.CANCELLED
            )
        except PolicyViolation as e:
            result = ToolResult.failure(self.name, str(e), ExecutionStatus.BLOCKED)
        except ToolError as e:
            result = ToolResult.failure(self.name, str(e))
        except Exception as e:  # a tool bug must not take down the assistant
            self.logger.exception(f"{self.name} raised unexpectedly")
            result = ToolResult.failure(self.name, f"{type(e).__name__}: {e}")

        result.duration_ms = (time.perf_counter() - started) * 1000
        return result
