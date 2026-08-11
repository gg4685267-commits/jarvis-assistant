"""JARVIS Agent Framework - Base classes for pluggable agents."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .types import AgentType, TaskState, ToolResult


logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    """Configuration for an agent."""
    name: str
    agent_type: AgentType
    enabled: bool = True
    description: str = ""
    capabilities: List[str] = field(default_factory=list)
    tools: List[str] = field(default_factory=list)
    max_parallel_tasks: int = 1
    timeout_seconds: int = 30
    metadata: Dict[str, Any] = field(default_factory=dict)


class Agent(ABC):
    """Base class for all JARVIS agents."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.logger = logging.getLogger(f"jarvis.agent.{config.name}")
        self._active_tasks: Dict[str, TaskState] = {}

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def agent_type(self) -> AgentType:
        return self.config.agent_type

    @property
    def is_enabled(self) -> bool:
        return self.config.enabled

    @property
    def active_task_count(self) -> int:
        return len(self._active_tasks)

    def can_handle(self, command: str) -> bool:
        """Check if this agent can handle a command."""
        return self.config.enabled

    @abstractmethod
    async def execute(self, task_state: TaskState) -> TaskState:
        """Execute a task. Implementations must update task_state and return it."""
        pass

    @abstractmethod
    async def cancel(self, task_id: str) -> bool:
        """Cancel a running task."""
        pass

    @abstractmethod
    async def get_tools(self) -> List[Dict[str, Any]]:
        """Return list of tools this agent can use (OpenAI function format)."""
        pass

    async def execute_tool(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        task_state: TaskState,
    ) -> ToolResult:
        """Execute a single tool. Override for custom tool handling."""
        raise NotImplementedError(f"Agent {self.name} does not implement execute_tool")

    def before_execute(self, task_state: TaskState) -> None:
        """Hook called before task execution."""
        self._active_tasks[task_state.task_id] = task_state

    def after_execute(self, task_state: TaskState) -> None:
        """Hook called after task execution."""
        self._active_tasks.pop(task_state.task_id, None)

    def log_action(self, action: str, details: Optional[Dict[str, Any]] = None) -> None:
        """Log agent action with context."""
        msg = f"[{self.name}] {action}"
        if details:
            msg += f" | {details}"
        self.logger.info(msg)
