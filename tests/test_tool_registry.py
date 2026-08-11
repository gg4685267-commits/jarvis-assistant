"""Tests for the tool registry — the security boundary for LLM-invoked actions."""

import pytest

from jarvis.core.types import RiskLevel, ToolCall
from jarvis.tools.registry import ToolRegistry, ToolSchema


def make_tool(
    name: str = "test_tool",
    risk: RiskLevel = RiskLevel.SAFE,
    requires_confirmation: bool = False,
    required: list[str] | None = None,
) -> ToolSchema:
    return ToolSchema(
        name=name,
        description=f"Test tool {name}",
        risk_level=risk,
        requires_confirmation=requires_confirmation,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": required if required is not None else [],
        },
        agent_name="test_agent",
    )


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()


def test_register_and_retrieve(registry):
    tool = make_tool("open_app")
    registry.register(tool)

    assert registry.get_tool("open_app") is tool
    assert registry.get_tool("nonexistent") is None


def test_unregister_removes_from_index(registry):
    registry.register(make_tool("open_app"))

    assert registry.unregister("open_app") is True
    assert registry.get_tool("open_app") is None
    assert registry.get_tools_by_agent("test_agent") == []
    assert registry.unregister("open_app") is False


def test_tools_by_agent(registry):
    registry.register(make_tool("a"))
    registry.register(make_tool("b"))

    names = {t.name for t in registry.get_tools_by_agent("test_agent")}
    assert names == {"a", "b"}


def test_openai_format_shape(registry):
    registry.register(make_tool("open_app"))

    schemas = registry.get_all_tools_for_llm()
    assert len(schemas) == 1
    assert schemas[0]["type"] == "function"
    assert schemas[0]["function"]["name"] == "open_app"
    assert "parameters" in schemas[0]["function"]


def test_validate_rejects_unknown_tool(registry):
    valid, error = registry.validate_tool_call(
        ToolCall(tool_name="ghost_tool", args={})
    )

    assert valid is False
    assert "not found" in error


def test_validate_rejects_missing_required_arg(registry):
    registry.register(make_tool("delete_file", required=["path"]))

    valid, error = registry.validate_tool_call(
        ToolCall(tool_name="delete_file", args={})
    )

    assert valid is False
    assert "path" in error


def test_validate_accepts_well_formed_call(registry):
    registry.register(make_tool("delete_file", required=["path"]))

    valid, error = registry.validate_tool_call(
        ToolCall(tool_name="delete_file", args={"path": "C:/tmp/x.txt"})
    )

    assert valid is True
    assert error is None


@pytest.mark.parametrize(
    "risk,expected",
    [
        (RiskLevel.SAFE, False),
        (RiskLevel.LOW, False),
        (RiskLevel.MEDIUM, False),
        (RiskLevel.HIGH, True),
        (RiskLevel.CRITICAL, True),
    ],
)
def test_confirmation_required_by_risk_level(registry, risk, expected):
    registry.register(make_tool(f"tool_{risk.value}", risk=risk))

    assert registry.tool_needs_confirmation(f"tool_{risk.value}") is expected


def test_explicit_confirmation_flag_overrides_low_risk(registry):
    registry.register(
        make_tool("send_message", risk=RiskLevel.LOW, requires_confirmation=True)
    )

    assert registry.tool_needs_confirmation("send_message") is True


def test_unknown_tool_does_not_claim_confirmation(registry):
    assert registry.tool_needs_confirmation("ghost_tool") is False
    assert registry.get_risk_level("ghost_tool") is None
