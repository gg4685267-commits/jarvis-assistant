"""Turns a natural-language request into an executable plan.

The model proposes; the registry disposes. A plan referencing an unknown tool
is rejected here rather than failing halfway through execution, so the user
finds out before anything has happened.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from ..core.types import ConversationMessage, ConversationRole
from ..tasks.task import Step
from ..tools.registry import ToolRegistry

logger = logging.getLogger("jarvis.planner")

MAX_STEPS = 12

PLANNER_SYSTEM_PROMPT = """You are the planning component of a desktop assistant.

Break the user's request into concrete steps, each using exactly one available tool.

Rules:
- Use ONLY tools from the provided list. Never invent a tool name.
- Prefer the fewest steps that genuinely accomplish the request.
- Focus a window before typing into it.
- To interact with a web page, prefer browser tools over mouse coordinates.
- For each step, state what should be true afterwards in "expectation".

Respond with JSON only, in exactly this shape:
{
  "intent": "one sentence describing what the user wants",
  "steps": [
    {"intent": "human readable step", "tool": "tool_name",
     "args": {...}, "expectation": "what should be true after"}
  ]
}"""


class PlanError(Exception):
    """Raised when a usable plan cannot be produced."""


def extract_json(text: str) -> Dict[str, Any]:
    """Pull a JSON object out of a model response that may include prose."""
    if not text or not text.strip():
        raise PlanError("planner returned nothing")

    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    candidate = fenced.group(1).strip() if fenced else text.strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise PlanError("planner response contained no JSON object")

    try:
        return json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as e:
        raise PlanError(f"planner produced invalid JSON: {e}")


class Planner:
    """Builds plans with the LLM, validated against the registry."""

    def __init__(self, llm, registry: ToolRegistry, max_steps: int = MAX_STEPS):
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps
        self.logger = logger

    async def plan(
        self, request: str, context: Optional[str] = None
    ) -> tuple[str, List[Step]]:
        """Return the understood intent and validated steps."""
        if not request or not request.strip():
            raise PlanError("empty request")

        messages = [
            ConversationMessage(
                role=ConversationRole.SYSTEM,
                content=f"{PLANNER_SYSTEM_PROMPT}\n\n{self._tool_catalog()}",
            )
        ]
        if context:
            messages.append(
                ConversationMessage(
                    role=ConversationRole.SYSTEM, content=f"Context:\n{context}"
                )
            )
        messages.append(
            ConversationMessage(role=ConversationRole.USER, content=request)
        )

        response = await self.llm.chat_completion(messages)
        payload = extract_json(response.get("content", ""))
        return self._build_steps(payload)

    def _build_steps(self, payload: Dict[str, Any]) -> tuple[str, List[Step]]:
        intent = str(payload.get("intent") or "").strip()
        raw_steps = payload.get("steps")

        if not isinstance(raw_steps, list) or not raw_steps:
            raise PlanError("plan contained no steps")
        if len(raw_steps) > self.max_steps:
            raise PlanError(
                f"plan has {len(raw_steps)} steps, more than the {self.max_steps} allowed"
            )

        steps: List[Step] = []
        for index, raw in enumerate(raw_steps):
            if not isinstance(raw, dict):
                raise PlanError(f"step {index + 1} is not an object")

            tool = str(raw.get("tool") or "").strip()
            if not tool:
                raise PlanError(f"step {index + 1} names no tool")
            if self.registry.get_tool(tool) is None:
                raise PlanError(
                    f"step {index + 1} uses unknown tool {tool!r}. "
                    f"Available: {', '.join(sorted(self.registry.tools))}"
                )

            args = raw.get("args") or {}
            if not isinstance(args, dict):
                raise PlanError(f"step {index + 1} has non-object args")

            steps.append(
                Step(
                    intent=str(raw.get("intent") or f"run {tool}"),
                    tool=tool,
                    args=args,
                    expectation=(str(raw["expectation"]) if raw.get("expectation") else None),
                    index=index,
                )
            )

        return intent, steps

    def _tool_catalog(self) -> str:
        """Compact tool listing for the prompt."""
        lines = ["Available tools:"]
        for row in self.registry.list_tools():
            flag = " [needs approval]" if row["confirms"] else ""
            lines.append(f"- {row['name']}: {row['description']}{flag}")

            tool = self.registry.get_tool(row["name"])
            properties = (tool.parameters or {}).get("properties", {})
            if properties:
                required = set((tool.parameters or {}).get("required", []))
                params = ", ".join(
                    f"{name}{'*' if name in required else ''}"
                    for name in properties
                )
                lines.append(f"    args: {params}")
        lines.append("(* = required)")
        return "\n".join(lines)
