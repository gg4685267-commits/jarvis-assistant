"""Regression tests for the live-brain cycle.

These are deterministic: no test here needs a model running. The live loop is
proven separately by the end-to-end harness; these lock in the contracts that
made it work, so a future change cannot quietly break them.
"""

from __future__ import annotations

import json

import pytest

from jarvis.brain.models import (
    AnthropicProvider,
    LMStudioProvider,
    ModelRouter,
    OpenAIProvider,
    Status,
)
from jarvis.context.engine import ContextEngine
from jarvis.core.types import RiskLevel
from jarvis.planner.planner import (
    PLAN_SCHEMA,
    PlanError,
    Planner,
    extract_json,
    first_object,
    repair_json,
)
from jarvis.tasks.recovery import Diagnosis, FailureKind, RecoveryPlanner, classify
from jarvis.tasks.task import Step
from jarvis.tools.base import ExecutionStatus, Tool, ToolResult
from jarvis.tools.registry import ToolRegistry


# ---- provider status -------------------------------------------------------


class _FakeModels:
    def __init__(self, ids):
        self.data = [type("M", (), {"id": i})() for i in ids]


class _FakeClient:
    def __init__(self, ids=None, raises=False):
        self._ids, self._raises = ids or [], raises

    @property
    def models(self):
        client = self

        class _Models:
            async def list(self):
                if client._raises:
                    raise ConnectionError("refused")
                return _FakeModels(client._ids)

        return _Models()


def _lmstudio(ids=None, raises=False):
    provider = LMStudioProvider()
    provider._client = _FakeClient(ids, raises)
    return provider


@pytest.mark.asyncio
async def test_embedding_only_server_is_unsupported_not_available():
    """The live defect: an embedding-only server cannot chat, but looked up."""
    provider = _lmstudio(["text-embedding-nomic-embed-text-v1.5"])

    assert await provider.status() is Status.UNSUPPORTED
    assert await provider.available() is False
    assert "chat model" in provider.detail


@pytest.mark.asyncio
async def test_unreachable_server_is_unavailable():
    provider = _lmstudio(raises=True)
    assert await provider.status() is Status.UNAVAILABLE
    assert "no server" in provider.detail


@pytest.mark.asyncio
async def test_provider_follows_the_model_actually_loaded():
    """A stale config name must not make a working server look broken."""
    provider = _lmstudio(["qwen/qwen3-4b-2507"])
    provider.model = "qwen2.5-7b-instruct"  # no longer downloaded

    assert await provider.status() is Status.AVAILABLE
    assert provider.model == "qwen/qwen3-4b-2507"


@pytest.mark.asyncio
async def test_missing_key_is_misconfigured_not_unavailable():
    for provider in (AnthropicProvider(api_key=""), OpenAIProvider(api_key="")):
        assert await provider.status() is Status.MISCONFIGURED
        assert "not set" in provider.detail


@pytest.mark.asyncio
async def test_router_reports_status_per_provider():
    router = ModelRouter([_lmstudio(["text-embedding-x"]), OpenAIProvider(api_key="")])
    await router.refresh_availability()

    statuses = {p["name"]: p["status"] for p in router.describe()["providers"]}
    assert statuses["lmstudio"] == "unsupported"
    assert statuses["openai"] == "misconfigured"
    assert router.describe()["any_available"] is False


# ---- json contract ---------------------------------------------------------


def test_repairs_unescaped_windows_paths():
    """The live model emitted exactly this and broke json.loads."""
    broken = '{"path": "C:\\Users\\Gautam\\Desktop\\notes.txt"}'
    assert json.loads(repair_json(broken))["path"] == r"C:\Users\Gautam\Desktop\notes.txt"


def test_repair_preserves_structural_escapes():
    """Quotes, slashes and unicode must survive: they carry JSON structure."""
    assert json.loads(repair_json(r'{"a": "q\"q", "b": "a\\b", "c": "\u0041"}')) == {
        "a": 'q"q',
        "b": r"a\b",
        "c": "A",
    }


def test_repair_treats_backslash_r_as_a_path_separator():
    """The live regression: "...\\report.txt" must not become a carriage return.

    This is the documented trade-off - inside already-invalid JSON a letter
    escape is far more likely to be a Windows path than a control character.
    """
    assert json.loads(repair_json(r'{"p": "C:\temp\report.txt"}'))["p"] == (
        r"C:\temp\report.txt"
    )


def test_repair_strips_trailing_commas():
    assert json.loads(repair_json('{"a": [1, 2,], "b": 3,}')) == {"a": [1, 2], "b": 3}


def test_extract_json_recovers_a_broken_plan():
    """A whole plan carrying a raw Windows path still parses."""
    raw = r'{"intent":"x","steps":[{"tool":"create_file","args":{"path":"C:\Users\g\note.txt"}}]}'
    plan = extract_json(raw)

    assert plan["steps"][0]["args"]["path"] == r"C:\Users\g\note.txt"


def test_repair_is_only_a_fallback_for_already_broken_json():
    """Valid JSON must parse untouched, keeping real escapes intact."""
    assert extract_json('{"a": "one\\ntwo"}')["a"] == "one\ntwo"


def test_trailing_model_rambling_is_ignored():
    """The live failure: a valid plan followed by 9k chars of filler prose."""
    rambling = (
        '{"intent":"x","steps":[{"tool":"create_file","args":{"path":"a.txt"},'
        '"intent":"write","expectation":"exists"}]}'
        " The task is complete. The system is ready {done}. The file is verified."
    )
    plan = extract_json(rambling)

    assert plan["intent"] == "x"
    assert len(plan["steps"]) == 1


def test_first_object_ignores_braces_inside_strings():
    assert first_object('{"p": "C:/a{b}/c", "n": 1} trailing') == '{"p": "C:/a{b}/c", "n": 1}'


def test_first_object_handles_nesting():
    assert first_object('prose {"a": {"b": {"c": 1}}} more') == '{"a": {"b": {"c": 1}}}'


def test_first_object_returns_none_without_an_object():
    assert first_object("no json here at all") is None


def test_plan_schema_matches_the_prompt_contract():
    schema = PLAN_SCHEMA["json_schema"]["schema"]
    assert set(schema["required"]) == {"intent", "steps"}
    assert set(schema["properties"]["steps"]["items"]["required"]) == {
        "intent", "tool", "args", "expectation",
    }


# ---- token efficiency ------------------------------------------------------


class _T(Tool):
    risk = RiskLevel.SAFE
    category = "test"
    parameters = {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}

    def __init__(self, name, description):
        self.name, self.description = name, description
        super().__init__()

    async def run(self, args, ctx):
        return ToolResult.success(self.name)


@pytest.fixture
def big_registry():
    registry = ToolRegistry()
    registry.register_all(
        [_T(f"tool_{i}", f"does thing number {i}") for i in range(30)]
        + [_T("search_files", "find files by name"), _T("read_file", "read a file"),
           _T("list_windows", "list open windows"), _T("get_active_window", "focused window"),
           _T("browser_search", "search the web for a query")]
    )
    return registry


def test_catalog_is_pruned_for_large_registries(big_registry):
    planner = Planner(llm=None, registry=big_registry, max_tools=14)
    offered = planner._relevant("search the web for a query")

    assert len(offered) < len(big_registry.list_tools())
    assert any(row["name"] == "browser_search" for row in offered), "relevant tool dropped"


def test_essential_tools_are_never_pruned(big_registry):
    planner = Planner(llm=None, registry=big_registry, max_tools=5)
    names = {row["name"] for row in planner._relevant("something totally unrelated")}

    assert {"search_files", "read_file", "list_windows", "get_active_window"} <= names


def test_small_registries_are_not_pruned():
    registry = ToolRegistry()
    registry.register_all([_T("a", "x"), _T("b", "y")])
    assert len(Planner(llm=None, registry=registry)._relevant("anything")) == 2


def test_catalog_is_smaller_than_full_schemas(big_registry):
    planner = Planner(llm=None, registry=big_registry, max_tools=10)
    assert len(planner._tool_catalog("read a file")) < len(planner._tool_catalog(""))


# ---- failure classification ------------------------------------------------


@pytest.mark.parametrize(
    "error,expected",
    [
        ("no such file or directory", FailureKind.NOT_FOUND),
        ("C:\\x\\y does not exist", FailureKind.NOT_FOUND),
        ("missing required argument: path", FailureKind.BAD_ARGUMENT),
        ("no window matching 'foo'", FailureKind.WRONG_STATE),
        ("something odd happened", FailureKind.TRANSIENT),
    ],
)
def test_failures_are_classified_by_cause(error, expected):
    assert classify(ToolResult.failure("t", error)) is expected


def test_denied_and_timeout_classify_from_status():
    assert classify(ToolResult.failure("t", "x", ExecutionStatus.DENIED)) is FailureKind.PERMISSION
    assert classify(ToolResult.failure("t", "x", ExecutionStatus.TIMEOUT)) is FailureKind.TIMEOUT


def test_contradicted_verification_classifies_as_unverified():
    verification = type("V", (), {"contradicted": True, "detail": "file is absent"})()
    assert classify(ToolResult.success("t"), verification) is FailureKind.UNVERIFIED


# ---- recovery strategies ---------------------------------------------------


@pytest.fixture
def recovery():
    registry = ToolRegistry()
    registry.register_all(
        [_T(n, n) for n in ("search_files", "read_file", "list_windows",
                            "get_active_window", "list_processes", "delete_file")]
    )
    return RecoveryPlanner(registry, never_repair={"delete_file", "run_powershell"})


def test_missing_file_is_repaired_by_searching(recovery):
    step = Step(intent="read", tool="read_file", args={"path": "C:/a/b/report.txt"}, index=0)
    diagnosis = recovery.diagnose(step, ToolResult.failure("read_file", "no such file"))

    assert diagnosis.kind is FailureKind.NOT_FOUND
    assert diagnosis.repair[0]["tool"] == "search_files"
    assert diagnosis.repair[0]["args"]["pattern"] == "report.txt"
    assert diagnosis.repair[0]["feeds"] == "path"


def test_destructive_tools_are_never_auto_repaired(recovery):
    step = Step(intent="delete", tool="delete_file", args={"path": "x"}, index=0)
    diagnosis = recovery.diagnose(step, ToolResult.failure("delete_file", "no such file"))

    assert not diagnosis.actionable
    assert diagnosis.retry_original is False


def test_denied_actions_are_not_retried(recovery):
    step = Step(intent="read", tool="read_file", args={"path": "x"}, index=0)
    diagnosis = recovery.diagnose(
        step, ToolResult.failure("read_file", "denied", ExecutionStatus.DENIED)
    )

    assert diagnosis.kind is FailureKind.PERMISSION
    assert diagnosis.retry_original is False


def test_unexpanded_home_path_is_corrected(recovery):
    step = Step(intent="read", tool="read_file", args={"path": "~/notes.txt"}, index=0)
    diagnosis = recovery.diagnose(
        step, ToolResult.failure("read_file", "invalid path")
    )

    assert diagnosis.corrected_args is not None
    assert not diagnosis.corrected_args["path"].startswith("~")


def test_unverified_action_triggers_an_inspection(recovery):
    step = Step(intent="open", tool="open_application", args={"name": "notepad"}, index=0)
    verification = type("V", (), {"contradicted": True, "detail": "no window"})()
    diagnosis = recovery.diagnose(step, ToolResult.success("open_application"), verification)

    assert diagnosis.repair[0]["tool"] == "list_windows"


def test_strategy_does_not_fire_without_the_needed_tool():
    empty = RecoveryPlanner(ToolRegistry())
    step = Step(intent="read", tool="read_file", args={"path": "x/y.txt"}, index=0)

    assert not empty.diagnose(step, ToolResult.failure("read_file", "not found")).actionable


def test_adopt_feeds_a_found_path_into_the_original_step(recovery):
    step = Step(intent="read", tool="read_file", args={"path": "old.txt"}, index=0)
    found = ToolResult.success("search_files", output={"matches": [{"path": "C:/real/old.txt"}]})

    assert RecoveryPlanner.adopt(step, {"feeds": "path"}, found)["path"] == "C:/real/old.txt"


def test_adopt_ignores_repairs_that_declare_nothing(recovery):
    step = Step(intent="x", tool="read_file", args={"path": "a"}, index=0)
    result = ToolResult.success("list_windows", output={"matches": [{"path": "b"}]})

    assert RecoveryPlanner.adopt(step, {}, result) is None


# ---- context quality -------------------------------------------------------


@pytest.mark.asyncio
async def test_context_supplies_real_paths_not_placeholders():
    """The live model invented /home/yourusername until context carried paths."""
    context = await ContextEngine().build(request="save a file to my desktop")

    assert context.paths.get("home") and "yourusername" not in context.paths["home"]
    assert "Paths:" in context.render()


@pytest.mark.asyncio
async def test_context_render_stays_compact():
    """Token budget: context must summarise, not dump the database."""
    context = await ContextEngine().build(request="anything")
    assert len(context.render()) < 4000


# ---- memory quality: retrieval must influence decisions --------------------


def _backup_task(verified=True):
    from jarvis.tasks.task import StepStatus, Task

    task = Task(request="back up my notes")
    task.intent = "copy notes to the backup folder"
    for index, tool in enumerate(("search_files", "copy_file")):
        step = Step(intent=f"do {tool}", tool=tool, args={}, index=index)
        step.status, step.result = StepStatus.SUCCEEDED, ToolResult.success(tool)
        step.verification = "confirmed: checked" if verified else "unverifiable: no check"
        task.steps.append(step)
    task.succeed()
    return task


@pytest.mark.asyncio
async def test_successful_multistep_task_produces_a_procedural_memory(tmp_path):
    """Recording what happened is not enough; how it was done is the reusable part."""
    from jarvis.memory.embeddings import HashingEmbedder
    from jarvis.memory.store import MemoryStore

    memory = MemoryStore(db_path=str(tmp_path / "m.db"), embedder=HashingEmbedder())
    await memory.record_task(_backup_task())
    procedures = await memory.recall("back up notes", entry_type="procedural")

    assert procedures, "a verified multi-step task should teach a procedure"
    assert "search_files" in procedures[0].content


@pytest.mark.asyncio
async def test_unverified_success_teaches_no_procedure(tmp_path):
    # The planner reads procedures as hints; an unchecked one is a bad hint.
    from jarvis.memory.embeddings import HashingEmbedder
    from jarvis.memory.store import MemoryStore

    memory = MemoryStore(db_path=str(tmp_path / "m.db"), embedder=HashingEmbedder())
    await memory.record_task(_backup_task(verified=False))
    assert await memory.recall("back up notes", entry_type="procedural") == []


@pytest.mark.asyncio
async def test_trivial_readonly_tasks_are_not_remembered(tmp_path):
    """Memory full of list_windows noise recalls nothing useful."""
    from jarvis.memory.embeddings import HashingEmbedder
    from jarvis.memory.store import MemoryStore
    from jarvis.tasks.task import StepStatus, Task

    memory = MemoryStore(db_path=str(tmp_path / "m.db"), embedder=HashingEmbedder())
    task = Task(request="what windows are open")
    step = Step(intent="look", tool="list_windows", args={}, index=0)
    step.status, step.result = StepStatus.SUCCEEDED, ToolResult.success("list_windows")
    task.steps = [step]
    task.succeed()

    await memory.record_task(task)

    assert await memory.recall("windows open", entry_type="episodic") == []


@pytest.mark.asyncio
async def test_failures_are_remembered_even_when_trivial(tmp_path):
    """A failure always teaches something, however small the task."""
    from jarvis.memory.embeddings import HashingEmbedder
    from jarvis.memory.store import MemoryStore
    from jarvis.tasks.task import StepStatus, Task

    memory = MemoryStore(db_path=str(tmp_path / "m.db"), embedder=HashingEmbedder())
    task = Task(request="read the config")
    step = Step(intent="read it", tool="read_file", args={}, index=0)
    step.status = StepStatus.FAILED
    step.result = ToolResult.failure("read_file", "no such file: config.yaml")
    task.steps = [step]
    task.fail("step 1 failed")

    await memory.record_task(task)

    assert await memory.recall("config file missing", entry_type="step_failure")


@pytest.mark.asyncio
async def test_prior_work_reaches_the_planner_prompt(tmp_path):
    """The whole point: retrieval must change what the model is told.

    Task A happens -> produces memory -> Task B's context carries it -> the
    planner sees it. Without this chain, memory is a write-only database.
    """
    from jarvis.memory.embeddings import HashingEmbedder
    from jarvis.memory.store import MemoryStore
    from jarvis.tasks.task import StepStatus, Task

    memory = MemoryStore(db_path=str(tmp_path / "m.db"), embedder=HashingEmbedder())
    task = Task(request="export the quarterly revenue spreadsheet")
    task.intent = "export quarterly revenue"
    for index, tool in enumerate(("search_files", "copy_file")):
        step = Step(intent=f"{tool} step", tool=tool, args={}, index=index)
        step.status, step.result = StepStatus.SUCCEEDED, ToolResult.success(tool)
        task.steps.append(step)
    task.succeed()
    await memory.record_task(task)

    context = await ContextEngine(memory=memory).build(
        request="export the quarterly revenue again"
    )
    rendered = context.render()

    assert context.relevant_memories, "prior work did not surface"
    assert "quarterly revenue" in rendered.lower()
    assert "Relevant memories:" in rendered


@pytest.mark.asyncio
async def test_procedural_memory_is_prioritised_over_episodic(tmp_path):
    """How-to beats what-happened when the planner has limited room."""
    from jarvis.core.types import MemoryEntry
    from jarvis.memory.embeddings import HashingEmbedder
    from jarvis.memory.store import MemoryStore

    memory = MemoryStore(db_path=str(tmp_path / "m.db"), embedder=HashingEmbedder())
    for kind in ("episodic", "episodic", "episodic", "procedural"):
        await memory.store(
            MemoryEntry(entry_type=kind, content=f"{kind}: deploy the website build")
        )

    context = await ContextEngine(memory=memory).build(request="deploy the website build")
    kinds = [m["type"] for m in context.relevant_memories]

    assert "procedural" in kinds, "the how-to memory was crowded out"


# ---- execution-aware plan validation ---------------------------------------


def _planner():
    from jarvis.tools.catalog import build_registry

    return Planner(llm=None, registry=build_registry())


def test_invented_arguments_are_dropped_not_fatal():
    """A surplus argument means the model added a word, not that it chose the
    wrong tool. Dropping it keeps a good plan; failing would discard it."""
    planner = _planner()

    _, steps = planner._build_steps(
        {"intent": "x", "steps": [
            {"tool": "list_windows", "args": {"nonexistent_option": True}}]}
    )

    assert steps[0].tool == "list_windows"
    assert steps[0].args == {}, "the invented argument must not reach the tool"


def test_valid_arguments_survive_cleaning():
    planner = _planner()

    _, steps = planner._build_steps(
        {"intent": "x", "steps": [
            {"tool": "read_file",
             "args": {"path": "C:/real/a.txt", "max_bytes": 10, "bogus": 1}}]}
    )

    assert steps[0].args == {"path": "C:/real/a.txt", "max_bytes": 10}


def test_valid_arguments_are_accepted():
    planner = _planner()
    _, steps = planner._build_steps(
        {"intent": "x", "steps": [
            {"tool": "read_file", "args": {"path": "C:/real/file.txt"}}]}
    )
    assert steps[0].args["path"] == "C:/real/file.txt"


@pytest.mark.parametrize(
    "value",
    ["C:/Users/<project_dir>/x.txt", "path/to/file.txt",
     "C:/Users/yourusername/Desktop/a.txt", "C:/Users/CurrentUser/x.txt",
     "{project}/main.py"],
)
def test_placeholder_arguments_are_rejected(value):
    """When a model does not know a path it writes a template rather than
    admitting it. Executing that produces a confusing filesystem error."""
    planner = _planner()

    with pytest.raises(PlanError, match="placeholder"):
        planner._build_steps(
            {"intent": "x", "steps": [{"tool": "read_file", "args": {"path": value}}]}
        )


@pytest.mark.parametrize(
    "value",
    [r"C:\Users\Gautam Garg\Desktop\SEM 3 SYLLABUS.pdf",
     "C:/screate/jarvis-assistant/README.md", "report.pdf"],
)
def test_real_paths_are_not_mistaken_for_placeholders(value):
    """A false positive here would reject perfectly good plans."""
    planner = _planner()
    _, steps = planner._build_steps(
        {"intent": "x", "steps": [{"tool": "read_file", "args": {"path": value}}]}
    )
    assert steps[0].args["path"] == value


# ---- plan completeness ------------------------------------------------------


def _steps(*tools):
    from jarvis.tasks.task import Step

    return [Step(intent=t, tool=t, args={}, index=i) for i, t in enumerate(tools)]


def test_plan_that_drops_the_requested_action_is_detected():
    """The worst failure mode: it executes cleanly and reports success while
    doing less than was asked."""
    gap = _planner().missing_capability(
        "click the File menu in Notepad", _steps("open_application")
    )

    assert gap is not None and gap.action == "click something"
    assert "ui_click" in gap.tools


def test_complete_plan_reports_no_gap():
    assert _planner().missing_capability(
        "click the File menu in Notepad", _steps("open_application", "ui_click")
    ) is None


def test_no_gap_when_the_verb_was_never_requested():
    assert _planner().missing_capability("open notepad", _steps("open_application")) is None


@pytest.mark.parametrize(
    "request_text,tool",
    [
        ("summarise this document", "summarize"),
        ("highlight revenue in the pdf", "pdf_annotate"),
        ("delete that file", "delete_file"),
        ("copy the report to my desktop", "copy_file"),
    ],
)
def test_each_capability_gap_is_caught(request_text, tool):
    gap = _planner().missing_capability(request_text, _steps("list_windows"))

    assert gap is not None and tool in gap.tools


def test_gap_detection_ignores_tools_that_cannot_run():
    """Suggesting a tool the machine cannot execute would be worse than silence."""
    from jarvis.tools.registry import ToolRegistry

    planner = Planner(llm=None, registry=ToolRegistry())  # nothing registered

    assert planner.missing_capability("click the button", _steps()) is None
