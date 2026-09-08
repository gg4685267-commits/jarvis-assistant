"""JARVIS Orchestrator - Central command router and task execution.

RETIRED: superseded by jarvis.tasks.action_engine.ActionEngine.
No entry point imports this module; it is kept only for reference.
"""

import asyncio
import logging
from typing import Dict, List, Optional
from uuid import uuid4

from ..core.agent import Agent
from ..core.types import AgentType, ConversationMessage, ConversationRole, TaskState, TaskStatus
from ..llm.client import LMStudioClient
from ..memory.store import MemoryStore
from ..permissions.confirmation import PermissionManager
from ..tools.registry import ToolRegistry


logger = logging.getLogger(__name__)


class Orchestrator:
    """Central orchestration engine for JARVIS."""

    def __init__(
        self,
        llm_client: LMStudioClient,
        tool_registry: ToolRegistry,
        permission_manager: PermissionManager,
        memory_store: MemoryStore,
        max_parallel_tasks: int = 3,
        max_tool_iterations: int = 5,
    ):
        self.llm = llm_client
        self.tools = tool_registry
        self.permissions = permission_manager
        self.memory = memory_store
        self.max_parallel_tasks = max_parallel_tasks
        self.max_tool_iterations = max_tool_iterations
        self.logger = logging.getLogger("jarvis.orchestrator")

        self.agents: Dict[str, Agent] = {}
        self.active_tasks: Dict[str, TaskState] = {}
        self.conversation_history: List[ConversationMessage] = []

    def register_agent(self, agent: Agent) -> None:
        """Register an agent with the orchestrator."""
        self.agents[agent.name] = agent
        self.logger.info(f"Registered agent: {agent.name} ({agent.agent_type})")

    def unregister_agent(self, agent_name: str) -> bool:
        """Unregister an agent."""
        if agent_name in self.agents:
            del self.agents[agent_name]
            self.logger.info(f"Unregistered agent: {agent_name}")
            return True
        return False

    def select_agent(self, command: str, agent_type: Optional[AgentType] = None) -> Optional[Agent]:
        """Select the best agent for a command."""
        if agent_type:
            for agent in self.agents.values():
                if agent.agent_type == agent_type and agent.is_enabled:
                    return agent

        # Try matching against all agents
        for agent in self.agents.values():
            if agent.is_enabled and agent.can_handle(command):
                return agent

        # Fallback to general agent
        for agent in self.agents.values():
            if agent.agent_type == AgentType.GENERAL and agent.is_enabled:
                return agent

        return None

    async def execute_command(
        self,
        command: str,
        agent_type: Optional[AgentType] = None,
        conversation_context: Optional[List[ConversationMessage]] = None,
    ) -> TaskState:
        """Execute a natural language command."""
        task_id = str(uuid4())
        agent = self.select_agent(command, agent_type)

        if not agent:
            self.logger.error("No suitable agent found")
            task_state = TaskState(
                task_id=task_id,
                status=TaskStatus.FAILED,
                command=command,
                agent_type=agent_type or AgentType.GENERAL,
                error="No suitable agent found",
            )
            return task_state

        # Create task
        task_state = TaskState(
            task_id=task_id,
            status=TaskStatus.PENDING,
            command=command,
            agent_type=agent.agent_type,
        )

        # Initialize conversation
        if conversation_context:
            task_state.conversation_history = conversation_context
        else:
            task_state.conversation_history = self.conversation_history.copy()

        # Add user message
        task_state.conversation_history.append(
            ConversationMessage(role=ConversationRole.USER, content=command)
        )

        # Track task
        self.active_tasks[task_id] = task_state

        # Execute
        try:
            await self._execute_with_agent(task_state, agent)
        except Exception as e:
            self.logger.error(f"Task execution error: {e}")
            task_state.mark_failed(str(e))
        finally:
            # Update global conversation history
            for msg in task_state.conversation_history:
                if msg not in self.conversation_history:
                    self.conversation_history.append(msg)

            # Log to memory
            self.memory.add_to_history(task_state)

            # Clean up
            self.active_tasks.pop(task_id, None)

        return task_state

    async def _execute_with_agent(self, task_state: TaskState, agent: Agent) -> None:
        """Execute a task through an agent with tool-use loop."""
        task_state.mark_running()

        # Get agent tools
        agent_tools = await agent.get_tools()

        # Tool-use loop
        iterations = 0
        while iterations < self.max_tool_iterations:
            iterations += 1

            # Get LLM response
            response = await self.llm.chat_completion(
                messages=task_state.conversation_history,
                tools=agent_tools if agent_tools else None,
            )

            # Add assistant response
            assistant_msg = ConversationMessage(
                role=ConversationRole.ASSISTANT,
                content=response.get("content", ""),
                agent_id=agent.name,
            )
            task_state.conversation_history.append(assistant_msg)

            # Extract tool calls
            tool_calls = self.llm.extract_tool_calls(response)

            if not tool_calls:
                # No more tool calls, task is done
                task_state.mark_completed()
                self.logger.info(f"Task {task_state.task_id} completed")
                break

            # Execute each tool call
            for tool_call in tool_calls:
                task_state.tool_calls.append(tool_call)

                # Validate
                valid, error = self.tools.validate_tool_call(tool_call)
                if not valid:
                    self.logger.warning(f"Invalid tool call: {error}")
                    task_state.conversation_history.append(
                        ConversationMessage(
                            role=ConversationRole.SYSTEM,
                            content=f"Tool validation failed: {error}",
                        )
                    )
                    continue

                # Check permissions. The registry is authoritative here: it honors
                # both risk level and a tool's explicit requires_confirmation flag.
                tool = self.tools.get_tool(tool_call.tool_name)
                if self.tools.tool_needs_confirmation(tool_call.tool_name):
                    # Request confirmation
                    description = f"Execute {tool_call.tool_name} with args {tool_call.args}"
                    decision = await self.permissions.request_confirmation(
                        tool_call.tool_name,
                        tool_call.args,
                        tool.risk_level,
                        description,
                    )
                    if decision.value != "approved":
                        self.logger.warning(f"Tool execution denied: {tool_call.tool_name}")
                        task_state.conversation_history.append(
                            ConversationMessage(
                                role=ConversationRole.SYSTEM,
                                content=f"User declined to execute {tool_call.tool_name}",
                            )
                        )
                        continue

                # Execute
                try:
                    tool_result = await agent.execute_tool(
                        tool_call.tool_name,
                        tool_call.args,
                        task_state,
                    )
                    task_state.tool_results.append(tool_result)

                    # Add result to conversation
                    task_state.conversation_history.append(
                        ConversationMessage(
                            role=ConversationRole.SYSTEM,
                            content=f"Tool result: {tool_result.output}",
                        )
                    )
                except Exception as e:
                    self.logger.error(f"Tool execution failed: {e}")
                    task_state.conversation_history.append(
                        ConversationMessage(
                            role=ConversationRole.SYSTEM,
                            content=f"Tool execution error: {str(e)}",
                        )
                    )

        if task_state.status == TaskStatus.RUNNING:
            task_state.mark_failed("Max tool iterations exceeded")

    async def cancel_task(self, task_id: str) -> bool:
        """Cancel a running task."""
        if task_id not in self.active_tasks:
            return False

        task_state = self.active_tasks[task_id]
        task_state.mark_cancelled()
        self.logger.info(f"Task cancelled: {task_id}")
        return True

    def get_task(self, task_id: str) -> Optional[TaskState]:
        """Get task state."""
        return self.active_tasks.get(task_id)

    def get_active_tasks(self) -> Dict[str, TaskState]:
        """Get all active tasks."""
        return self.active_tasks.copy()

    async def health_check(self) -> Dict[str, bool]:
        """Check health of orchestrator components."""
        return {
            "llm": await self.llm.health_check(),
            "agents": len(self.agents) > 0,
            "tools": len(self.tools.tools) > 0,
        }
