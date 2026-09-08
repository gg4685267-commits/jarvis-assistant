"""RETIRED - Milestone-1 orchestrator tests.

The `jarvis.orchestrator.Orchestrator` + `GeneralAgent` path this exercised has
been superseded by the unified path (ActionEngine -> Planner -> TaskEngine ->
ToolRunner -> Verifier). Every security property asserted here is covered on the
live path by tests/test_action_engine.py:

  unregistered tool never executes  -> test_unknown_tool_is_blocked
  destructive blocked when denied   -> test_dangerous_tool_does_not_run_when_denied
  fails closed with no handler      -> test_no_approval_handler_fails_closed
  bounded loop / recorded in memory -> test_retries_are_bounded, test_memory_records_task

Kept as a record of the retired contract, not run.
"""

import pytest

pytest.skip(
    "Milestone-1 orchestrator retired; superseded by tests/test_action_engine.py",
    allow_module_level=True,
)

import pytest

from jarvis.core.agent import Agent, AgentConfig
from jarvis.core.types import (
    AgentType,
    ConversationRole,
    RiskLevel,
    TaskStatus,
    ToolResult,
)
from jarvis.llm.client import LMStudioClient
from jarvis.memory.store import MemoryStore
from jarvis.orchestrator.orchestrator import Orchestrator
from jarvis.permissions.confirmation import PermissionManager
from jarvis.tools.registry import ToolRegistry, ToolSchema


class StubLLM(LMStudioClient):
    """LLM that replays a scripted list of responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.model = "stub"

    async def chat_completion(self, messages, tools=None, tool_choice="auto"):
        self.calls.append({"messages": list(messages), "tools": tools})
        if self.responses:
            return self.responses.pop(0)
        return {"content": "done", "finish_reason": "stop", "tool_calls": []}

    async def health_check(self):
        return True


class RecordingAgent(Agent):
    """Agent that records which tools were actually executed."""

    def __init__(self, tools=None):
        super().__init__(
            AgentConfig(name="test_agent", agent_type=AgentType.GENERAL)
        )
        self.executed: list[str] = []
        self._tools = tools or []

    async def execute(self, task_state):
        return task_state

    async def cancel(self, task_id):
        return True

    async def get_tools(self):
        return self._tools

    async def execute_tool(self, tool_name, tool_args, task_state):
        self.executed.append(tool_name)
        return ToolResult(
            tool_call_id="",
            success=True,
            output=f"{tool_name} ok",
            execution_time_ms=1.0,
        )


def text_response(content):
    return {"content": content, "finish_reason": "stop", "tool_calls": []}


def tool_response(name, args=None):
    return {
        "content": "",
        "finish_reason": "tool_calls",
        "tool_calls": [{"id": "c1", "name": name, "args": args or {}}],
    }


def build(llm, agent, tools=(), handler=None):
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)

    orchestrator = Orchestrator(
        llm_client=llm,
        tool_registry=registry,
        permission_manager=PermissionManager(confirmation_handler=handler),
        memory_store=MemoryStore(db_path=":memory:"),
    )
    orchestrator.register_agent(agent)
    return orchestrator


def safe_tool(name="open_app"):
    return ToolSchema(
        name=name,
        description="Open an app",
        risk_level=RiskLevel.SAFE,
        requires_confirmation=False,
        parameters={"type": "object", "properties": {}, "required": []},
        agent_name="test_agent",
    )


def dangerous_tool(name="delete_file"):
    return ToolSchema(
        name=name,
        description="Delete a file",
        risk_level=RiskLevel.CRITICAL,
        requires_confirmation=True,
        parameters={"type": "object", "properties": {}, "required": []},
        agent_name="test_agent",
    )


@pytest.mark.asyncio
async def test_plain_reply_completes_without_tools():
    agent = RecordingAgent()
    orchestrator = build(StubLLM([text_response("Hello")]), agent)

    task = await orchestrator.execute_command("hi")

    assert task.status == TaskStatus.COMPLETED
    assert agent.executed == []
    assert task.conversation_history[-1].content == "Hello"


@pytest.mark.asyncio
async def test_safe_tool_executes_without_confirmation():
    agent = RecordingAgent()
    llm = StubLLM([tool_response("open_app"), text_response("Opened it")])
    orchestrator = build(llm, agent, tools=[safe_tool()])

    task = await orchestrator.execute_command("open notepad")

    assert task.status == TaskStatus.COMPLETED
    assert agent.executed == ["open_app"]


@pytest.mark.asyncio
async def test_destructive_tool_blocked_when_user_declines():
    agent = RecordingAgent()
    llm = StubLLM([tool_response("delete_file"), text_response("I did not delete it")])
    orchestrator = build(
        llm, agent, tools=[dangerous_tool()], handler=lambda request: False
    )

    task = await orchestrator.execute_command("delete my files")

    assert agent.executed == [], "declined tool must never execute"
    assert task.status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_destructive_tool_runs_only_after_approval():
    agent = RecordingAgent()
    llm = StubLLM([tool_response("delete_file"), text_response("Deleted")])
    orchestrator = build(
        llm, agent, tools=[dangerous_tool()], handler=lambda request: True
    )

    await orchestrator.execute_command("delete my files")

    assert agent.executed == ["delete_file"]


@pytest.mark.asyncio
async def test_destructive_tool_blocked_when_no_handler_configured():
    """With no confirmation UI wired up, sensitive actions must fail closed."""
    agent = RecordingAgent()
    llm = StubLLM([tool_response("delete_file"), text_response("Could not")])
    orchestrator = build(llm, agent, tools=[dangerous_tool()], handler=None)

    await orchestrator.execute_command("delete my files")

    assert agent.executed == []


@pytest.mark.asyncio
async def test_unregistered_tool_is_never_executed():
    agent = RecordingAgent()
    llm = StubLLM([tool_response("rm_rf_everything"), text_response("Not available")])
    orchestrator = build(llm, agent, tools=[safe_tool()])

    await orchestrator.execute_command("wipe the disk")

    assert agent.executed == []


@pytest.mark.asyncio
async def test_runaway_tool_loop_is_bounded_and_marked_failed():
    agent = RecordingAgent()
    llm = StubLLM([tool_response("open_app") for _ in range(20)])
    orchestrator = build(llm, agent, tools=[safe_tool()])
    orchestrator.max_tool_iterations = 3

    task = await orchestrator.execute_command("loop forever")

    assert task.status == TaskStatus.FAILED
    assert len(agent.executed) == 3


@pytest.mark.asyncio
async def test_task_recorded_in_memory_history():
    agent = RecordingAgent()
    orchestrator = build(StubLLM([text_response("Hi")]), agent)

    await orchestrator.execute_command("hello")

    assert len(orchestrator.memory.get_history()) == 1


@pytest.mark.asyncio
async def test_missing_agent_fails_cleanly():
    orchestrator = build(StubLLM([text_response("x")]), RecordingAgent())
    orchestrator.agents.clear()

    task = await orchestrator.execute_command("do something")

    assert task.status == TaskStatus.FAILED
    assert "No suitable agent" in task.error
