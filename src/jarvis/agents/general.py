"""JARVIS General Agent - Conversational and reasoning agent.

RETIRED: the unified path plans with jarvis.planner and executes via ToolRunner.
No entry point imports this module; it is kept only for reference.
"""

from typing import Any, Dict, List

from ..core.agent import Agent, AgentConfig
from ..core.types import AgentType, TaskState, ToolResult


class GeneralAgent(Agent):
    """General purpose reasoning and conversation agent."""

    def __init__(self):
        config = AgentConfig(
            name="general",
            agent_type=AgentType.GENERAL,
            description="General reasoning and conversation agent",
            capabilities=["conversation", "reasoning", "analysis"],
        )
        super().__init__(config)

    async def execute(self, task_state: TaskState) -> TaskState:
        """Execute a task through LLM reasoning."""
        self.before_execute(task_state)
        try:
            self.log_action("Processing command", {"command": task_state.command[:50]})
            # Main execution delegated to orchestrator
            return task_state
        finally:
            self.after_execute(task_state)

    async def cancel(self, task_id: str) -> bool:
        """Cancel a task."""
        return task_id in self._active_tasks

    async def get_tools(self) -> List[Dict[str, Any]]:
        """Return tools available to this agent."""
        return []

    async def execute_tool(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        task_state: TaskState,
    ) -> ToolResult:
        """Execute a tool."""
        return ToolResult(
            tool_call_id="",
            success=False,
            output="General agent does not execute tools directly",
            error="Not implemented",
            execution_time_ms=0,
        )
