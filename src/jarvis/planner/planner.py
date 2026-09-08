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

#: Constrained-decoding schema. Mirrors the prompt so the two cannot drift.
PLAN_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "plan",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "intent": {"type": "string"},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "intent": {"type": "string"},
                            "tool": {"type": "string"},
                            "args": {"type": "object"},
                            "expectation": {"type": "string"},
                        },
                        "required": ["intent", "tool", "args", "expectation"],
                    },
                },
            },
            "required": ["intent", "steps"],
        },
    },
}

#: Never pruned from the catalog: cheap, safe, and needed by most recoveries.
ESSENTIAL_TOOLS = frozenset(
    {"search_files", "read_file", "list_windows", "get_active_window"}
)

PLANNER_SYSTEM_PROMPT = """Plan a desktop task as tool calls.

Rules:
- Use ONLY the listed tools. Never invent a name or an argument.
- Fewest steps that actually work. No step "just to check".
- Use the real paths given in context; never guess a username or path.
- Focus a window before typing into it. Prefer browser tools over coordinates.
- "expectation" states what must be TRUE afterwards; it is verified.

JSON only:
{"intent":"what the user wants","steps":[{"intent":"...","tool":"...","args":{},"expectation":"..."}]}"""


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

    body = first_object(candidate)
    if body is None:
        raise PlanError("planner response contained no JSON object")

    try:
        return json.loads(body)
    except json.JSONDecodeError:
        pass

    try:
        return json.loads(repair_json(body))
    except json.JSONDecodeError as e:
        raise PlanError(f"planner produced invalid JSON: {e}")


def first_object(text: str) -> Optional[str]:
    """Return the first balanced JSON object in `text`.

    Slicing from the first "{" to the *last* "}" is the obvious approach and is
    wrong: small models routinely emit a correct plan and then keep talking
    ("The task is complete. The system is ready...") — sometimes for thousands
    of characters — and any stray brace in that epilogue corrupts the slice.
    Matching braces properly takes the plan and ignores whatever follows.

    Braces inside string literals are skipped, so a Windows path or a message
    containing "{" cannot end the object early.
    """
    start = text.find("{")
    if start == -1:
        return None

    depth, in_string, escaped = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    # Unbalanced: hand back the remainder so the repair path can try.
    return text[start:]


#: A lone backslash that is not the start of a valid JSON escape. Windows paths
#: are the usual culprit: models write "C:\Users\x", which is not legal JSON.
_LONE_BACKSLASH = re.compile(r'\\(?!["\\/bfnrtu])')
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def repair_json(text: str) -> str:
    """Fix the JSON mistakes models reliably make, without altering meaning.

    Only two, both purely syntactic: lone backslashes inside strings (Windows
    paths) and trailing commas. Anything more aggressive risks silently
    changing a plan, which is worse than rejecting it.

    `\\n` is treated as a path separator, not a newline. That is the right call
    *here specifically*: this function only runs after strict parsing already
    failed, and in text a parser rejected, "C:\\notes.txt" is overwhelmingly a
    Windows path rather than an intentional line break. Valid JSON never
    reaches this code.
    """
    out, in_string, index = [], False, 0
    while index < len(text):
        char = text[index]
        if in_string and char == "\\":
            following = text[index + 1] if index + 1 < len(text) else ""
            keep = following in '"\\/u'
            out.append(char + following if keep else "\\\\")
            index += 2 if keep else 1
            continue
        if char == '"':
            in_string = not in_string
        out.append(char)
        index += 1
    return _TRAILING_COMMA.sub(r"\1", "".join(out))


def normalise_request(text: str) -> str:
    """Lowercased words of a request, for checking what the user actually asked."""
    return " ".join(re.findall(r"[a-z]+", str(text).lower()))


class Planner:
    """Builds plans with the LLM, validated against the registry."""

    def __init__(self, llm, registry: ToolRegistry, max_steps: int = MAX_STEPS,
                 max_tools: int = 14):
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps
        #: Sending 27 full schemas costs tokens on every plan and buries the
        #: few that matter. Only the plausibly relevant ones are offered.
        self.max_tools = max_tools
        self._request = ""
        self.logger = logger

    async def plan(
        self, request: str, context: Optional[str] = None
    ) -> tuple[str, List[Step]]:
        """Return the understood intent and validated steps."""
        if not request or not request.strip():
            raise PlanError("empty request")
        self._request = request

        messages = [
            ConversationMessage(
                role=ConversationRole.SYSTEM,
                content=f"{PLANNER_SYSTEM_PROMPT}\n\n{self._tool_catalog(request)}",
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

        response = await self._ask(messages)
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

            # Models write the tool name the way they would call it in code.
            # "list_windows()" means the same tool as "list_windows"; rejecting
            # the plan over punctuation would be pedantry, not safety.
            tool = str(raw.get("tool") or "").strip().rstrip("()").strip()
            if not tool:
                raise PlanError(f"step {index + 1} names no tool")
            if self.registry.get_tool(tool) is None:
                raise PlanError(
                    f"step {index + 1} uses unknown tool {tool!r}. "
                    f"Available: {', '.join(sorted(self.registry.tools))}"
                )
            # Registered is not the same as runnable. Catching this here means
            # the user learns the plan was impossible before anything has run.
            if not self.registry.is_available(tool):
                missing = ", ".join(self.registry.get_tool(tool).missing_dependencies())
                raise PlanError(
                    f"step {index + 1} uses {tool!r}, which cannot run here "
                    f"(missing: {missing})"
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

        return intent, self.prune(steps, self._request)

    #: Tools that only observe. They change nothing, so a plan step using one
    #: whose result no later step consumes is pure latency.
    READ_ONLY = frozenset(
        {
            "list_windows", "get_active_window", "list_processes",
            "screenshot", "ui_elements",
        }
    )

    def prune(self, steps: List[Step], request: str = "") -> List[Step]:
        """Drop observation steps a small model adds out of habit.

        A 4B model reliably prefixes plans with "first, look at the windows" -
        harmless but slow, and each extra step is another chance to fail. Since
        every argument in a plan is a literal, an observation step's output is
        never consumed by a later step, so removing it cannot change what the
        plan does.

        Two guards keep this honest: a plan is never emptied, and a step the
        user actually asked for ("what windows are open") is kept.
        """
        if len(steps) <= 1:
            return steps

        asked = normalise_request(request)
        kept = [
            step
            for step in steps
            if step.tool not in self.READ_ONLY
            or any(word in asked for word in step.tool.split("_"))
        ]

        if not kept:
            return steps[:1]

        if len(kept) < len(steps):
            dropped = [s.tool for s in steps if s not in kept]
            self.logger.info(f"pruned {len(dropped)} observation-only step(s): {dropped}")

        for index, step in enumerate(kept):
            step.index = index
        return kept

    async def _ask(self, messages) -> Dict[str, Any]:
        """Request a plan, preferring schema-constrained decoding.

        A client that does not understand response_format (or a server that
        rejects it) still gets asked; the JSON repair path then covers it.
        """
        try:
            return await self.llm.chat_completion(messages, response_format=PLAN_SCHEMA)
        except TypeError:
            return await self.llm.chat_completion(messages)
        except Exception as e:
            if "response_format" not in str(e):
                raise
            self.logger.debug("provider rejected response_format; asking plainly")
            return await self.llm.chat_completion(messages)

    def _tool_catalog(self, request: str = "") -> str:
        """Compact, relevance-ordered tool listing.

        Descriptions are cut to their first sentence and arguments to names
        only: the model needs to know a tool exists and what it takes, not
        read its full documentation on every plan.
        """
        lines = ["Tools (* = required arg, ! = needs your approval):"]
        for row in self._relevant(request):
            schema = (self.registry.get_tool(row["name"]).parameters) or {}
            required = set(schema.get("required", []))
            args = ",".join(
                f"{name}{'*' if name in required else ''}"
                for name in schema.get("properties", {})
            )
            lines.append(
                f"- {row['name']}({args}){'!' if row['confirms'] else ''}: "
                f"{row['description'].split('. ')[0][:90]}"
            )
        return "\n".join(lines)

    def _relevant(self, request: str) -> List[Dict[str, Any]]:
        """Rank tools against the request, keeping the catalog small but complete.

        Scoring is lexical on purpose: it runs in microseconds with no model
        call, and a wrong guess only costs a replan, whereas an embedding
        round-trip would cost latency on every single request.
        """
        rows = self.registry.list_tools(available_only=True)
        if len(rows) <= self.max_tools or not request:
            return rows

        words = set(re.findall(r"[a-z]{3,}", request.lower()))
        ranked = sorted(
            rows,
            key=lambda row: sum(
                2 if word in row["name"] else 1
                for word in words
                if word in f"{row['name']} {row['description']}".lower()
            ),
            reverse=True,
        )
        # Keep a floor of safe, universally useful tools so a bad relevance
        # guess never boxes the planner into a corner.
        chosen = {row["name"]: row for row in ranked[: self.max_tools]}
        chosen.update({r["name"]: r for r in rows if r["name"] in ESSENTIAL_TOOLS})
        return sorted(chosen.values(), key=lambda row: (row["category"], row["name"]))
