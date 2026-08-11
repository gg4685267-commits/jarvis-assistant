"""Tests for the planner.

The planner is where a hallucinating model gets caught. These check that an
invalid plan is rejected up front, before anything has been executed.
"""

from __future__ import annotations

import json

import pytest

from jarvis.core.types import RiskLevel
from jarvis.planner.planner import PlanError, Planner, extract_json
from jarvis.tools.base import Tool, ToolResult
from jarvis.tools.registry import ToolRegistry


class FakeTool(Tool):
    description = "does a thing"
    risk = RiskLevel.SAFE
    category = "test"
    parameters = {
        "type": "object",
        "properties": {"target": {"type": "string"}},
        "required": ["target"],
    }

    def __init__(self, name):
        self.name = name
        super().__init__()

    async def run(self, args, ctx):
        return ToolResult.success(self.name)


class StubLLM:
    def __init__(self, content):
        self.content = content

    async def chat_completion(self, messages, tools=None, tool_choice="auto"):
        return {"content": self.content, "tool_calls": []}


@pytest.fixture
def registry():
    reg = ToolRegistry()
    reg.register_all([FakeTool("open_application"), FakeTool("type_text")])
    return reg


def plan_json(steps, intent="do the thing"):
    return json.dumps({"intent": intent, "steps": steps})


# ---- json extraction -------------------------------------------------------


def test_extracts_plain_json():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extracts_json_from_a_fenced_block():
    assert extract_json('here you go:\n```json\n{"a": 1}\n```\nhope that helps') == {"a": 1}


def test_extracts_json_surrounded_by_prose():
    assert extract_json('Sure! {"a": 1} Let me know.') == {"a": 1}


@pytest.mark.parametrize("text", ["", "   ", "no json here at all"])
def test_missing_json_raises(text):
    with pytest.raises(PlanError):
        extract_json(text)


def test_malformed_json_raises():
    with pytest.raises(PlanError, match="invalid JSON"):
        extract_json('{"a": 1,,,}')


# ---- plan validation -------------------------------------------------------


@pytest.mark.asyncio
async def test_valid_plan_produces_steps(registry):
    llm = StubLLM(
        plan_json(
            [
                {
                    "intent": "open notepad",
                    "tool": "open_application",
                    "args": {"target": "notepad"},
                    "expectation": "notepad is open",
                }
            ]
        )
    )

    intent, steps = await Planner(llm, registry).plan("open notepad")

    assert intent == "do the thing"
    assert len(steps) == 1
    assert steps[0].tool == "open_application"
    assert steps[0].expectation == "notepad is open"
    assert steps[0].index == 0


@pytest.mark.asyncio
async def test_hallucinated_tool_is_rejected(registry):
    """The model inventing a tool must fail planning, not fail mid-execution."""
    llm = StubLLM(
        plan_json([{"intent": "hack", "tool": "delete_everything", "args": {}}])
    )

    with pytest.raises(PlanError, match="unknown tool"):
        await Planner(llm, registry).plan("do something")


@pytest.mark.asyncio
async def test_empty_plan_is_rejected(registry):
    llm = StubLLM(plan_json([]))

    with pytest.raises(PlanError, match="no steps"):
        await Planner(llm, registry).plan("do nothing")


@pytest.mark.asyncio
async def test_step_without_a_tool_is_rejected(registry):
    llm = StubLLM(plan_json([{"intent": "vague", "args": {}}]))

    with pytest.raises(PlanError, match="names no tool"):
        await Planner(llm, registry).plan("be vague")


@pytest.mark.asyncio
async def test_overlong_plan_is_rejected(registry):
    steps = [
        {"intent": f"step {i}", "tool": "open_application", "args": {}}
        for i in range(20)
    ]
    llm = StubLLM(plan_json(steps))

    with pytest.raises(PlanError, match="more than"):
        await Planner(llm, registry).plan("do too much")


@pytest.mark.asyncio
async def test_non_object_args_are_rejected(registry):
    llm = StubLLM(
        plan_json([{"intent": "x", "tool": "open_application", "args": "notepad"}])
    )

    with pytest.raises(PlanError, match="non-object args"):
        await Planner(llm, registry).plan("open notepad")


@pytest.mark.asyncio
async def test_empty_request_is_rejected(registry):
    with pytest.raises(PlanError, match="empty request"):
        await Planner(StubLLM("{}"), registry).plan("")


@pytest.mark.asyncio
async def test_catalog_lists_available_tools(registry):
    catalog = Planner(StubLLM("{}"), registry)._tool_catalog()

    assert "open_application" in catalog
    assert "type_text" in catalog
    assert "target*" in catalog, "required args should be marked"


@pytest.mark.asyncio
async def test_multi_step_plan_preserves_order(registry):
    llm = StubLLM(
        plan_json(
            [
                {"intent": "one", "tool": "open_application", "args": {"target": "a"}},
                {"intent": "two", "tool": "type_text", "args": {"target": "b"}},
            ]
        )
    )

    _, steps = await Planner(llm, registry).plan("two things")

    assert [s.index for s in steps] == [0, 1]
    assert [s.tool for s in steps] == ["open_application", "type_text"]
