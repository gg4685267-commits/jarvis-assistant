"""Tests for the planner.

The planner is where a hallucinating model gets caught. These check that an
invalid plan is rejected up front, before anything has been executed.
"""

from __future__ import annotations

import json

import pytest

from jarvis.core.types import RiskLevel
from jarvis.planner.planner import PLACEHOLDER, PlanError, Planner, extract_json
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


# --- placeholder detection ------------------------------------------------
#
# Every case below was emitted by the live 4B model during a planning probe.
# Each one produces a syntactically valid plan that executes cleanly and does
# the wrong thing, which is exactly the failure the guard exists to stop.


@pytest.mark.parametrize(
    "value",
    [
        "C:/Users/USER/Desktop/demo.txt",
        r"C:\Users\USERNAME\Documents\notes.txt",
        "C:/Users/YourUser/Desktop",
        "/tmp/screen_capture.png",
        "/home/user/report.pdf",
        "The screen shows the active window titled: [title].",
        "[insert the summary here]",
        "<project_dir>/main.py",
        "path/to/file.txt",
        r"C:\Users\CurrentUser\Desktop",
    ],
)
def test_placeholder_is_detected(value):
    assert PLACEHOLDER.search(value), f"{value!r} should be rejected as a placeholder"


@pytest.mark.parametrize(
    "value",
    [
        r"C:\Users\Gautam Garg\Desktop\demo.txt",
        "C:/Users/Gautam Garg/Downloads",
        # A real account that merely starts with the same letters.
        r"C:\Users\usercentric\notes.txt",
        # Text the user genuinely asked to type must survive untouched.
        "Remember to file the [2026] tax return",
        "hello world",
        "notepad",
        "*.pdf",
        "https://example.com/search?q=weather",
    ],
)
def test_real_values_are_not_placeholders(value):
    assert not PLACEHOLDER.search(value), f"{value!r} is a real value, not a placeholder"


@pytest.mark.asyncio
async def test_plan_with_a_guessed_username_is_rejected(registry):
    """The live failure: a plan that writes to the wrong user's desktop."""
    llm = StubLLM(
        plan_json(
            [
                {
                    "intent": "write the file",
                    "tool": "open_application",
                    "args": {"target": "C:/Users/USER/Desktop/demo.txt"},
                }
            ]
        )
    )

    with pytest.raises(PlanError, match="placeholder"):
        await Planner(llm, registry).plan("put a file on my desktop")


# --- deterministic plan repair --------------------------------------------
#
# A 4B model does not reliably follow an instruction in a tool description.
# These cover the repairs that make it right anyway, each from an observed
# live failure.


class ClipboardLike(Tool):
    """A tool with a required argument the model kept forgetting."""

    name = "clipboard"
    description = "Read or write the clipboard."
    risk = RiskLevel.LOW
    category = "test"
    parameters = {
        "type": "object",
        "properties": {"action": {"type": "string"}, "text": {"type": "string"}},
        "required": ["action"],
    }

    async def run(self, args, ctx):
        return ToolResult.success(self.name)


class SearchLike(Tool):
    name = "search_files"
    description = "Find files, with sort_by for size or modified."
    risk = RiskLevel.SAFE
    category = "test"
    read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "directory": {"type": "string"},
            "pattern": {"type": "string"},
            "sort_by": {"type": "string"},
        },
        "required": ["directory"],
    }

    async def run(self, args, ctx):
        return ToolResult.success(self.name)


@pytest.fixture
def repair_registry():
    registry = ToolRegistry()
    registry.register_all([ClipboardLike(), SearchLike(), FakeTool("open_application")])
    return registry


@pytest.mark.asyncio
async def test_a_step_missing_a_required_argument_is_dropped(repair_registry):
    """The live failure: `clipboard` with no `action` died at execution and
    took the step that actually answered the question down with it."""
    llm = StubLLM(
        plan_json(
            [
                {"intent": "scratch", "tool": "clipboard", "args": {"text": "819.4"}},
                {"intent": "open it", "tool": "open_application", "args": {"target": "notepad"}},
            ]
        )
    )

    _, steps = await Planner(llm, repair_registry).plan("do the thing")

    assert [s.tool for s in steps] == ["open_application"]
    assert steps[0].index == 0, "the surviving step is renumbered"


@pytest.mark.asyncio
async def test_a_plan_of_only_unrunnable_steps_fails_loudly(repair_registry):
    llm = StubLLM(
        plan_json([{"intent": "scratch", "tool": "clipboard", "args": {"text": "x"}}])
    )

    with pytest.raises(PlanError, match="unrunnable"):
        await Planner(llm, repair_registry).plan("do the thing")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_text,expected",
    [
        ("which pdf is biggest", "size"),
        ("find the largest file in downloads", "size"),
        ("what is the smallest image here", "size"),
        ("show me the newest screenshot", "modified"),
        ("which file did I edit most recently", "modified"),
    ],
)
async def test_a_superlative_request_supplies_the_ordering(
    repair_registry, request_text, expected
):
    """Told to sort and asked which is biggest, the model still sent neither."""
    llm = StubLLM(
        plan_json(
            [{"intent": "find", "tool": "search_files", "args": {"directory": "D:/x"}}]
        )
    )

    _, steps = await Planner(llm, repair_registry).plan(request_text)

    assert steps[0].args["sort_by"] == expected


@pytest.mark.asyncio
async def test_an_ordinary_search_is_left_alone(repair_registry):
    llm = StubLLM(
        plan_json(
            [{"intent": "find", "tool": "search_files", "args": {"directory": "D:/x"}}]
        )
    )

    _, steps = await Planner(llm, repair_registry).plan("find my pdfs")

    assert "sort_by" not in steps[0].args


@pytest.mark.asyncio
async def test_an_ordering_the_model_chose_is_not_overridden(repair_registry):
    llm = StubLLM(
        plan_json(
            [
                {
                    "intent": "find",
                    "tool": "search_files",
                    "args": {"directory": "D:/x", "sort_by": "modified"},
                }
            ]
        )
    )

    _, steps = await Planner(llm, repair_registry).plan("which is biggest")

    assert steps[0].args["sort_by"] == "modified"


# --- tool descriptions reach the model intact -----------------------------


def test_an_abbreviation_does_not_truncate_a_description():
    """`"...".split(". ")` cut search_files at "(e.g" and the model never
    learned it could sort, so "which PDF is biggest" was unanswerable."""
    from jarvis.planner.planner import first_sentence

    text = "Find files by glob (e.g. '*.pdf' in Downloads), with sort_by. Second."

    assert first_sentence(text).endswith("with sort_by.")


def test_first_sentence_stops_at_the_first_real_full_stop():
    from jarvis.planner.planner import first_sentence

    assert first_sentence("One thing. Two thing. Three.") == "One thing."


def test_first_sentence_is_bounded():
    from jarvis.planner.planner import DESCRIPTION_CHARS, first_sentence

    assert len(first_sentence("word " * 200)) <= DESCRIPTION_CHARS


def test_the_catalog_shows_the_sort_hint_the_model_needs():
    """End to end: the real tool, the real renderer, the text the model sees."""
    from jarvis.tools.catalog import build_registry

    catalog = Planner(None, build_registry(include_browser=False))._tool_catalog(
        "which pdf is biggest"
    )
    line = next(l for l in catalog.splitlines() if l.startswith("- search_files"))

    assert "sort_by" in line
    assert "size" in line


# ---- the prompt's own example, echoed back ---------------------------------
#
# Seen live 2026-10-06: the voice heard "cut all the youtube chrome to chrome",
# nothing matched it, and the 4B planner returned the worked example from its
# own system prompt - list the PDFs in Downloads, ask which is biggest - which
# ran cleanly and reported success.


class AnswerLike(Tool):
    name = "answer"
    description = "Answer a question."
    risk = RiskLevel.SAFE
    category = "test"
    read_only = True
    parameters = {
        "type": "object",
        "properties": {"question": {"type": "string"}, "context": {}},
        "required": ["question"],
    }

    async def run(self, args, ctx):
        return ToolResult.success(self.name)


@pytest.fixture
def echo_registry():
    registry = ToolRegistry()
    registry.register_all([SearchLike(), AnswerLike()])
    return registry


ECHOED_EXAMPLE = plan_json([
    {"intent": "find the pdfs", "tool": "search_files",
     "args": {"directory": "C:/Users/Gautam Garg/Downloads", "pattern": "*.pdf"},
     "expectation": "pdfs listed"},
    {"intent": "pick the biggest", "tool": "answer",
     "args": {"question": "which of these is biggest?", "context": "{{step1.output}}"},
     "expectation": "answered"},
])


@pytest.mark.asyncio
async def test_the_prompt_example_echoed_for_an_unrelated_request_is_rejected(echo_registry):
    with pytest.raises(PlanError, match="did not understand"):
        await Planner(StubLLM(ECHOED_EXAMPLE), echo_registry).plan(
            "cut all the youtube chrome to chrome"
        )


@pytest.mark.asyncio
async def test_the_same_plan_is_kept_when_the_request_asks_for_it(echo_registry):
    _, steps = await Planner(StubLLM(ECHOED_EXAMPLE), echo_registry).plan(
        "which pdf in my downloads is the biggest"
    )

    assert [s.tool for s in steps] == ["search_files", "answer"]
