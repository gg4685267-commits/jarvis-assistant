"""Turns a natural-language request into an executable plan.

The model proposes; the registry disposes. A plan referencing an unknown tool
is rejected here rather than failing halfway through execution, so the user
finds out before anything has happened.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..core.types import ConversationMessage, ConversationRole
from ..tasks.task import Step
from ..tools.registry import ToolRegistry

logger = logging.getLogger("jarvis.planner")

MAX_STEPS = 12

#: A plan is a few hundred tokens of JSON. Capping the budget bounds the worst
#: case: a small model that starts rambling otherwise generates for a minute and
#: a half before the cap stops it, and the truncated result is unusable anyway.
#: Failing in three seconds is strictly better than failing in eighty.
PLAN_TOKEN_BUDGET = 900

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

#: Values a model writes when it is guessing rather than knowing: angle-bracket
#: templates, "path/to/..." examples, and the stock usernames that appear when
#: it invents a home directory. Matching one means the plan cannot be executed
#: as written, whatever else is right about it.
PLACEHOLDER = re.compile(
    r"""
      < [a-z_][a-z0-9_ ]* >                    # <project_dir>, <your file>
    | \{ [a-z_][a-z0-9_]* \}                   # {project}, {path}
    | \b path [\\/] to [\\/]                    # path/to/file, path\to\file
    | \b your[-_]? (?: username|name|file|path ) \b
    | \b (?: CurrentUser | YourUserName ) \b   # invented Windows home dirs
    | \b (?: example|placeholder|somefile|filename )
        \. (?: txt|pdf|py|docx|json ) \b

    # Observed live: the model writes "C:/Users/USER/Desktop/..." when it does
    # not know the real account name. The path is syntactically valid, so
    # nothing downstream catches it - the file is simply created in the wrong
    # place and the step reports success.
    | \b Users [\\/] (?: USER | USERNAME | user | username | YourUser )
        (?= [\\/] | $ )

    # Observed live: "/tmp/screen_capture.png" on a Windows-only assistant.
    # Path.resolve() silently turns it into C:\tmp\..., so the screenshot is
    # written somewhere the user will never look.
    | ^ / (?: tmp | home | var | usr | etc | opt | mnt ) (?: / | $ )

    # Square-bracket fill-ins the model leaves for itself. Deliberately a
    # closed list: a bare [word] rule would reject legitimate text a user
    # actually asked to type.
    | \[ \s* (?: insert | your ) \b [^\]]* \]
    | \[ \s* (?: title | name | path | value | filename | file name
              | text | content | url | link | date | number )
        \s* \]
    """,
    re.IGNORECASE | re.VERBOSE | re.MULTILINE,
)

#: Never pruned from the catalog: cheap, safe, and needed by most recoveries.
#: `answer` is here because relevance ranking kept dropping it - and when it was
#: absent the model reached for whatever remained, typing "what is 17% of 4820"
#: into the clipboard rather than answering it. A tool the model cannot see is a
#: capability the system does not have.
ESSENTIAL_TOOLS = frozenset(
    {"search_files", "read_file", "list_windows", "get_active_window", "answer"}
)

PLANNER_SYSTEM_PROMPT = """Plan a desktop task as tool calls.

Rules:
- Use ONLY the listed tools. Never invent a name or an argument.
- Fewest steps that actually work. No step "just to check".
- Use the real paths given in context; never guess a username or path.
- Focus a window before typing into it. Prefer browser tools over coordinates.
- "expectation" states what must be TRUE afterwards; it is verified.

If the user is ASKING something rather than telling you to do something, use
the "answer" tool. Never type a question into a window.

To use what an earlier step found, write {{stepN.output}} in an argument -
N is the step's position, starting at 1. Do not guess a value you could
reference instead.

  [{"tool":"search_files","args":{"directory":"...","pattern":"*.pdf"}},
   {"tool":"answer","args":{"question":"which of these is biggest?",
                            "context":"{{step1.output}}"}}]

JSON only:
{"intent":"what the user wants","steps":[{"intent":"...","tool":"...","args":{},"expectation":"..."}]}"""

#: The worked example above, as the planner would hand it back. Seen live
#: 2026-10-06: the voice heard "cut all the youtube chrome to chrome", nothing
#: matched it, and the 4B model returned the example itself - list the PDFs in
#: Downloads, ask which is biggest - which ran cleanly and reported success.
EXAMPLE_TOOLS = ("search_files", "answer")
EXAMPLE_QUESTION = "which of these is biggest?"
#: A request using none of these words cannot have meant the example's plan.
EXAMPLE_WORDS = frozenset(
    {"pdf", "pdfs", "file", "files", "biggest", "largest", "big", "large", "size"}
)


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


#: Words that open a genuine question. "Can", "could" and "would" are absent on
#: purpose: "can you open notepad" is an instruction wearing a question mark.
INTERROGATIVES = frozenset(
    {"what", "whats", "who", "whose", "when", "where", "why", "which", "how"}
)

#: Politeness that turns an instruction into question shape without turning it
#: into a question.
POLITE_PREFIXES = ("can you", "could you", "would you", "will you", "please")


#: How much of a tool description the model is shown. Every tool pays this on
#: every plan, so it stays small - but not so small that the sentence naming a
#: tool's key argument gets cut in half.
DESCRIPTION_CHARS = 165

#: Abbreviations whose full stop does not end a sentence. `"...".split(". ")`
#: looked harmless and silently truncated `search_files` to "Find files
#: matching a glob pattern under a directory (e.g" - so the model never learned
#: the tool could sort by size, and answered "which PDF is biggest" with "I
#: cannot tell". A tool the model is shown incorrectly is worse than one it is
#: not shown at all.
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "approx.", "cf.")


def first_sentence(text: str) -> str:
    """The opening sentence of a description, without splitting an abbreviation."""
    body = " ".join(str(text or "").split())
    if not body:
        return ""

    guarded = body
    for index, abbreviation in enumerate(_ABBREVIATIONS):
        guarded = guarded.replace(abbreviation, f"\x00{index}\x00")

    head = re.split(r"(?<=[.!?])\s", guarded, maxsplit=1)[0]

    for index, abbreviation in enumerate(_ABBREVIATIONS):
        head = head.replace(f"\x00{index}\x00", abbreviation)

    return head[:DESCRIPTION_CHARS].rstrip()


def is_question(request: str) -> bool:
    """Whether the user is asking something rather than instructing."""
    raw = str(request).strip().lower()
    if not raw:
        return False
    if any(raw.startswith(prefix) for prefix in POLITE_PREFIXES):
        return False
    words = normalise_request(raw).split()
    if words and words[0] in INTERROGATIVES:
        return True
    return raw.endswith("?")


@dataclass(frozen=True)
class Gap:
    """A capability the request asked for and the plan did not provide."""

    action: str
    tools: frozenset


#: (action, request words that demand it, tools that can provide it).
#: Only verbs whose meaning is unambiguous belong here: a false alarm costs a
#: wasted round trip, and a table that fires on "open" or "get" would fire on
#: almost everything.
CAPABILITY_HINTS: tuple = (
    ("click something", {"click", "press", "tap"},
     frozenset({"ui_click", "mouse_click", "browser_click"})),
    ("type text", {"type", "enter"},
     frozenset({"type_text", "ui_set_text", "browser_type", "press_keys"})),
    ("highlight or annotate", {"highlight", "annotate", "underline"},
     frozenset({"pdf_annotate"})),
    ("summarise", {"summarise", "summarize", "summary"},
     frozenset({"summarize"})),
    ("delete", {"delete", "remove"}, frozenset({"delete_file"})),
    ("rename or move", {"rename", "move"}, frozenset({"move_file"})),
    ("copy", {"copy", "duplicate"}, frozenset({"copy_file"})),
)


#: Tool names a small model invents for tools that exist under another name.
#: Measured 2026-10-08: "open notepad and write buy milk" was planned with
#: `write_file`, and the whole plan was refused.
_TYPING_INVENTIONS = frozenset({
    "write_file", "write_text", "write", "type", "input_text", "enter_text",
    "keyboard_type", "type_into", "insert_text",
})
_OPENING_INVENTIONS = frozenset({
    "open_app", "launch_app", "launch_application", "start_app", "open", "launch",
})


def _translate_invented_tool(tool: str, raw: Dict[str, Any]) -> tuple:
    """Map an invented tool to the real one, only where the arguments make the
    meaning unambiguous; otherwise return it unchanged, to be refused."""
    args = raw.get("args") if isinstance(raw.get("args"), dict) else {}
    name = tool.lower()
    if name in _TYPING_INVENTIONS:
        text = args.get("text") or args.get("content") or args.get("value")
        path = args.get("path") or args.get("file") or args.get("filename") or args.get("file_path")
        if path and name == "write_file":
            fixed = ("create_file", {"path": path, "content": str(text or "")})
        elif text and not path:
            window = args.get("window") or args.get("app") or args.get("application")
            fixed = ("type_text", {"text": str(text), **({"window": str(window)} if window else {})})
        else:
            return tool, raw
    elif name in _OPENING_INVENTIONS:
        app = args.get("name") or args.get("app") or args.get("application")
        if not app:
            return tool, raw
        fixed = ("open_application", {"name": str(app)})
    else:
        return tool, raw
    logger.info(f"planner invented {tool!r}; using {fixed[0]!r}")
    return fixed[0], {**raw, "tool": fixed[0], "args": fixed[1]}


#: "send it to rahul on whatsapp", "rahul ko bhej do" - who the user named.
_SEND_TO = (
    re.compile(r"\bto (?:my )?(?P<name>[a-z][a-z .']{0,30}?)(?: on whatsapp| via whatsapp| on wa| please)?$"),
    re.compile(r"\bto (?:my )?(?P<name>[a-z][a-z .']{0,30}?) (?:on|via) (?:whatsapp|wa)\b"),
    re.compile(r"\b(?P<name>[a-z][a-z']{1,20}) ko (?:bhej|send|share)"),
)


def _ground_send_file(args: Dict[str, Any], request: str, log: Any) -> Dict[str, Any]:
    """Pull a file send back to what the user actually said.

    Measured 2026-10-08 with the 4B planner: for "send the word file i just
    made to rahul on whatsapp" it planned recipient "+919876543210" (an
    invented number) and file "C:\\Users\\John\\Documents\\my_report.docx"
    (an invented path). Neither would have sent anything - the tool refuses
    unknown contacts and missing files - but the task failed. Only values the
    request does not contain are replaced, and only with the request's words.
    """
    spoken = " ".join(str(request or "").lower().split())
    fixed = dict(args)
    recipient = str(args.get("recipient") or "").lower().strip()
    if not recipient or recipient not in spoken:
        for pattern in _SEND_TO:
            m = pattern.search(spoken)
            if m:
                fixed["recipient"] = m.group("name").strip()
                break
    wanted = str(args.get("file") or "")
    if "{{" not in wanted and not Path(wanted).is_file() and wanted.lower() not in spoken:
        fixed["file"] = spoken  # the user's own description of the file
    if fixed != args:
        log.info(f"grounded whatsapp_desktop_send_file args in the request: {fixed}")
    return fixed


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
        intent, steps = self._build_steps(extract_json(response.get("content", "")))

        # A plan that quietly does less than it was asked is the worst failure
        # mode available: it executes cleanly and reports success. One targeted
        # retry costs a few seconds; a silently incomplete plan costs trust.
        gap = self.missing_capability(request, steps) or self.unanswered_question(
            request, steps
        )
        if gap:
            self.logger.info(f"plan omitted {gap.action!r}; asking once more")
            messages.append(
                ConversationMessage(
                    role=ConversationRole.SYSTEM,
                    content=(
                        f"That plan does not {gap.action} anything. The request "
                        f"asks you to {gap.action}, so it needs a step using one "
                        f"of: {', '.join(sorted(gap.tools))}. Return the full "
                        f"corrected plan."
                    ),
                )
            )
            try:
                retry = await self._ask(messages)
                intent, steps = self._build_steps(
                    extract_json(retry.get("content", ""))
                )
            except PlanError as e:
                # The first plan was incomplete but valid; a broken retry is
                # worse than an incomplete plan, so keep what we had.
                self.logger.warning(f"repair attempt failed, keeping first plan: {e}")

        if self.echoes_the_example(request, steps):
            self.logger.info(f"plan is the prompt's own example; not running it for {request!r}")
            raise PlanError(
                "I did not understand that - nothing I can do matches it. "
                "Could you say it another way?"
            )
        return intent, steps

    def echoes_the_example(self, request: str, steps: List[Step]) -> bool:
        """The plan is the prompt's worked example, for a request that never asked for it.

        A small model that cannot map a request onto any tool copies the one
        plan it was shown. Running it does something unrelated and reports
        success, so the honest answer is to ask the user to rephrase.
        """
        if tuple(step.tool for step in steps) != EXAMPLE_TOOLS:
            return False
        question = str(steps[1].args.get("question", "")).strip().lower()
        if question != EXAMPLE_QUESTION:
            return False
        return not (set(normalise_request(request).split()) & EXAMPLE_WORDS)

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
        dropped: List[str] = []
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
                tool, raw = _translate_invented_tool(tool, raw)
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

            args = self._check_arguments(index, tool, args)
            args = self._strengthen(tool, args, self._request)

            missing = self.registry.get_tool(tool).validate(args)
            if missing is not None:
                # The step cannot run as written. Observed live: the model
                # emitted `clipboard({"text": ...})` with no `action`, which
                # died at execution and took the rest of the plan - including
                # the step that actually answered the question - down with it.
                # Dropping it here costs nothing a broken step would have
                # achieved, and the gap checks below still demand a replan if
                # what was dropped mattered.
                self.logger.info(
                    f"dropping step {index + 1} ({tool}): {missing}"
                )
                dropped.append(tool)
                continue

            steps.append(
                Step(
                    intent=str(raw.get("intent") or f"run {tool}"),
                    tool=tool,
                    args=args,
                    expectation=(str(raw["expectation"]) if raw.get("expectation") else None),
                    index=len(steps),
                )
            )

        if not steps:
            raise PlanError(
                "every step was unrunnable as written "
                f"({', '.join(dropped) or 'no usable steps'})"
            )

        return intent, self.prune(steps, self._request)

    #: Superlatives about files, and the ordering each one needs. A plain
    #: `search_files` answers "find my PDFs"; it cannot answer "find the
    #: biggest", because bare paths carry no sizes.
    SUPERLATIVES: tuple = (
        ("size", {"biggest", "largest", "smallest", "big", "large", "size", "heaviest"}),
        ("modified", {"newest", "latest", "oldest", "recent", "recently", "newer"}),
    )

    def _strengthen(self, tool: str, args: Dict[str, Any], request: str) -> Dict[str, Any]:
        """Supply an argument the request needs and the model left out.

        Prompting was not enough here. Told in the tool description that
        `sort_by='size'` was the only way to answer "which is biggest", the 4B
        model still called `search_files` with just a directory and a pattern,
        and the answer step then reported - accurately - that it had been given
        paths with no sizes in them. The request plainly asks for an ordering,
        so the ordering is supplied rather than hoped for.
        """
        if tool == "whatsapp_desktop_send_file":
            return _ground_send_file(args, request, self.logger)
        if tool != "search_files" or args.get("sort_by"):
            return args

        words = set(normalise_request(request).split())
        for order, triggers in self.SUPERLATIVES:
            if words & triggers:
                self.logger.info(
                    f"request asks for a superlative; sorting search_files by {order}"
                )
                return {**args, "sort_by": order}
        return args

    def unanswered_question(self, request: str, steps: List[Step]) -> Optional["Gap"]:
        """A question the plan does not actually answer.

        Observed live, twice, with different results from the same request:
        "what is 17 percent of 4820" was planned once as `type_text` and once
        as `clipboard`. Both executed cleanly, both reported success, and
        neither told the user anything. A small model reaches for whatever
        tool is in front of it, so prompting is not enough on its own.

        The test is deliberately two-sided, because either half alone would
        misfire. "Can you open notepad" is question-shaped but is an
        instruction, so polite forms are not treated as questions at all. "What
        windows are open" *is* a question, but `list_windows` genuinely answers
        it - so a plan that produces information anywhere is left alone. What
        remains is the real fault: a question whose plan only writes.
        """
        if not is_question(request):
            return None
        if not self.registry.is_available("answer"):
            return None

        for step in steps:
            if step.tool == "answer":
                return None
            tool = self.registry.get_tool(step.tool)
            if tool is not None and getattr(tool, "read_only", False):
                # Something in this plan looks at the world and reports back,
                # which is what the question asked for.
                return None

        return Gap(action="answer the question", tools=frozenset({"answer"}))

    def missing_capability(self, request: str, steps: List[Step]) -> Optional["Gap"]:
        """Whether the plan skipped something the request plainly asked for.

        Only fires on unambiguous evidence: the request contains a verb that
        maps to a specific capability, and no step provides it. Deliberately
        narrow - a false alarm here costs a wasted model round trip, so the
        table lists only verbs whose meaning is not in doubt.

        It cannot judge whether a plan is *good*, only whether it is obviously
        incomplete. That is enough to catch the case that matters.
        """
        words = set(normalise_request(request).split())
        used = {step.tool for step in steps}

        for action, triggers, capable in CAPABILITY_HINTS:
            if not (words & triggers):
                continue
            available = {t for t in capable if self.registry.is_available(t)}
            if available and not (used & capable):
                return Gap(action=action, tools=available)
        return None

    def _check_arguments(
        self, index: int, tool: str, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Clean a step's arguments, rejecting only what cannot be executed.

        The two problems are not equally serious, so they are not treated
        equally:

        - **Invented parameters** are dropped, not fatal. A model adding
          `filter` to a tool that takes none has still chosen the right tool
          for the right reason; failing the whole plan over a surplus word
          throws away good work. They are removed so nothing downstream is
          misled into thinking they applied, and logged so the noise is visible.

        - **Placeholder values** are fatal. `<project_dir>` is not a path that
          can be cleaned up into a real one - executing it produces a confusing
          filesystem error, and guessing what was meant would be worse. Better
          to say plainly that the plan does not know where to look.
        """
        for key, value in args.items():
            if isinstance(value, str) and PLACEHOLDER.search(value):
                raise PlanError(
                    f"step {index + 1} uses a placeholder for {key!r} "
                    f"({value[:50]!r}) instead of a real value"
                )

        schema = (self.registry.get_tool(tool).parameters or {})
        # An empty `properties` declares "takes nothing", which is different
        # from a tool that never declared a schema; only the latter is trusted
        # with whatever it was handed.
        if "properties" not in schema:
            return args

        allowed = set(schema["properties"])
        surplus = set(args) - allowed
        if surplus:
            self.logger.info(
                f"dropping {sorted(surplus)} from {tool!r}; it accepts "
                f"{sorted(allowed) or 'no arguments'}"
            )
        return {key: value for key, value in args.items() if key in allowed}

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
        harmless but slow, and each extra step is another chance to fail. An
        observation whose result nothing reads is pure latency.

        Three guards keep this honest: a plan is never emptied, a step the user
        actually asked for ("what windows are open") is kept, and a step some
        later step references is kept - dropping that one would delete the
        input its successor was written to consume.
        """
        if len(steps) <= 1:
            return steps

        from ..tasks.references import referenced_steps, renumber_references

        consumed: set[int] = set()
        for step in steps:
            consumed.update(referenced_steps(step.args))

        asked = normalise_request(request)
        kept = [
            step
            for step in steps
            if step.index + 1 in consumed
            or step.tool not in self.READ_ONLY
            or any(word in asked for word in step.tool.split("_"))
        ]

        if not kept:
            return steps[:1]

        if len(kept) < len(steps):
            dropped = [s.tool for s in steps if s not in kept]
            self.logger.info(f"pruned {len(dropped)} observation-only step(s): {dropped}")

        # Pruning renumbers what is left, so "{{step3.output}}" would quietly
        # come to mean a different step - the worst kind of breakage, since the
        # plan stays valid and executes against the wrong data. References are
        # rewritten to follow the steps they were pointing at.
        renumbered = {
            step.index + 1: position + 1 for position, step in enumerate(kept)
        }
        for step in kept:
            if any(referenced_steps(step.args)):
                step.args = renumber_references(step.args, renumbered)

        for index, step in enumerate(kept):
            step.index = index
        return kept

    async def _ask(self, messages) -> Dict[str, Any]:
        """Request a plan, preferring schema-constrained decoding.

        A client that does not understand response_format (or a server that
        rejects it) still gets asked; the JSON repair path then covers it.
        """
        try:
            return await self.llm.chat_completion(
                messages, response_format=PLAN_SCHEMA, max_tokens=PLAN_TOKEN_BUDGET
            )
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
                f"{first_sentence(row['description'])}"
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
