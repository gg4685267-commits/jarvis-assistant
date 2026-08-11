"""Central tool registry.

The registry is the security boundary: the model can only name a tool, and only
a registered name resolves to something executable. Anything else is discarded.

Two things live here. `Tool` instances are the executable capabilities added in
Milestone 2. `ToolSchema` is the lighter declarative form from Milestone 1,
still used by agents that supply their own handler; both are validated and
risk-checked identically.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

from ..core.types import RiskLevel, ToolCall
from .base import Tool

logger = logging.getLogger(__name__)


@dataclass
class ToolSchema:
    """Declarative tool definition backed by a plain handler."""

    name: str
    description: str
    risk_level: RiskLevel
    requires_confirmation: bool
    parameters: Dict[str, Any]
    agent_name: str
    handler: Optional[Callable] = None
    tags: List[str] = field(default_factory=list)
    timeout_seconds: float = 30.0

    def to_openai_format(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


Registrable = Union[Tool, ToolSchema]


class ToolRegistry:
    """Registry of everything the assistant is permitted to do."""

    def __init__(self) -> None:
        self.tools: Dict[str, Registrable] = {}
        self.tool_index: Dict[str, List[str]] = {}
        self.logger = logging.getLogger("jarvis.tools.registry")

    # ---- registration ------------------------------------------------------

    def register(self, tool: Registrable) -> None:
        if tool.name in self.tools:
            self.logger.warning(f"Tool {tool.name} already registered, replacing")

        self.tools[tool.name] = tool
        owner = self._owner(tool)
        self.tool_index.setdefault(owner, [])
        if tool.name not in self.tool_index[owner]:
            self.tool_index[owner].append(tool.name)

        self.logger.debug(f"Registered {tool.name} (risk={self._risk(tool).value})")

    def register_all(self, tools: List[Registrable]) -> None:
        for tool in tools:
            self.register(tool)

    def unregister(self, tool_name: str) -> bool:
        tool = self.tools.pop(tool_name, None)
        if tool is None:
            return False
        owner = self._owner(tool)
        if owner in self.tool_index and tool_name in self.tool_index[owner]:
            self.tool_index[owner].remove(tool_name)
        return True

    # ---- lookup ------------------------------------------------------------

    def get_tool(self, tool_name: str) -> Optional[Registrable]:
        return self.tools.get(tool_name)

    def get_executable(self, tool_name: str) -> Optional[Tool]:
        """Only returns tools that can actually be run by the runner."""
        tool = self.tools.get(tool_name)
        return tool if isinstance(tool, Tool) else None

    def get_tools_by_agent(self, agent_name: str) -> List[Registrable]:
        return [
            self.tools[n] for n in self.tool_index.get(agent_name, []) if n in self.tools
        ]

    def get_tools_by_category(self, category: str) -> List[Tool]:
        return [
            t
            for t in self.tools.values()
            if isinstance(t, Tool) and t.category == category
        ]

    def get_tools_by_risk(self, risk_level: RiskLevel) -> List[Registrable]:
        return [t for t in self.tools.values() if self._risk(t) == risk_level]

    @property
    def categories(self) -> List[str]:
        return sorted(
            {t.category for t in self.tools.values() if isinstance(t, Tool)}
        )

    # ---- model-facing ------------------------------------------------------

    def get_all_tools_for_llm(
        self,
        agent_names: Optional[List[str]] = None,
        categories: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if agent_names is not None:
            selected: List[Registrable] = []
            for agent in agent_names:
                selected.extend(self.get_tools_by_agent(agent))
        else:
            selected = list(self.tools.values())

        if categories is not None:
            selected = [
                t
                for t in selected
                if isinstance(t, Tool) and t.category in categories
            ]

        return [t.to_openai_format() for t in selected]

    # ---- validation and policy --------------------------------------------

    def validate_tool_call(self, tool_call: ToolCall) -> tuple[bool, Optional[str]]:
        tool = self.get_tool(tool_call.tool_name)
        if not tool:
            return False, f"Tool '{tool_call.tool_name}' not found in registry"

        if isinstance(tool, Tool):
            error = tool.validate(tool_call.args)
            return (False, error) if error else (True, None)

        schema = tool.parameters or {}
        for required in schema.get("required", []):
            if required not in tool_call.args:
                return False, f"Missing required parameter: {required}"
        return True, None

    def tool_needs_confirmation(self, tool_name: str) -> bool:
        tool = self.get_tool(tool_name)
        if tool is None:
            return False
        if isinstance(tool, Tool):
            return tool.needs_confirmation
        return tool.requires_confirmation or tool.risk_level in (
            RiskLevel.HIGH,
            RiskLevel.CRITICAL,
        )

    def get_risk_level(self, tool_name: str) -> Optional[RiskLevel]:
        tool = self.get_tool(tool_name)
        return self._risk(tool) if tool else None

    def get_timeout(self, tool_name: str) -> Optional[float]:
        tool = self.get_tool(tool_name)
        return tool.timeout_seconds if tool else None

    # ---- reporting ---------------------------------------------------------

    def list_tools(self) -> List[Dict[str, Any]]:
        rows = []
        for tool in self.tools.values():
            if isinstance(tool, Tool):
                rows.append(tool.describe())
            else:
                rows.append(
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "category": tool.agent_name,
                        "risk": tool.risk_level.value,
                        "confirms": self.tool_needs_confirmation(tool.name),
                        "timeout_s": tool.timeout_seconds,
                    }
                )
        return sorted(rows, key=lambda r: (r["category"], r["name"]))

    def export_schema(self) -> Dict[str, Any]:
        return {
            "tools": self.list_tools(),
            "categories": self.categories,
            "risk_levels": [r.value for r in RiskLevel],
            "total_tools": len(self.tools),
        }

    # ---- helpers -----------------------------------------------------------

    @staticmethod
    def _risk(tool: Registrable) -> RiskLevel:
        return tool.risk if isinstance(tool, Tool) else tool.risk_level

    @staticmethod
    def _owner(tool: Registrable) -> str:
        return tool.category if isinstance(tool, Tool) else tool.agent_name
