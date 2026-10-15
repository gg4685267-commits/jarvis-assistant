"""hermes_delegate hands work to Hermes only with its hands tied, and always asks."""

import asyncio
import json
import sys
import textwrap

import pytest

from jarvis.tools.base import ToolContext
from jarvis.tools.hermes_delegate import (
    DEFAULT_TOOLSETS, SAFE_TOOLSETS, HermesDelegateTool, build_prompt,
)

# A stand-in for hermes.exe: records its arguments, writes a usage report, answers.
FAKE = textwrap.dedent('''
    import json, sys
    args = sys.argv[1:]
    if "--hang" in " ".join(args):
        import time; time.sleep(60)
    usage = args[args.index("--usage-file") + 1]
    open(usage, "w").write(json.dumps({"estimated_cost_usd": 0.1234, "api_calls": 3}))
    open(usage + ".args", "w").write(json.dumps(args))
    print("fake hermes says hi")
''')


@pytest.fixture()
def tool(tmp_path):
    script = tmp_path / "fake_hermes.py"
    script.write_text(FAKE, encoding="utf-8")
    return HermesDelegateTool(executable=[sys.executable, str(script)])


def run(tool, args):
    return asyncio.run(tool.run(args, ToolContext()))


def test_it_always_asks_the_owner_first():
    assert HermesDelegateTool.always_confirm is True


def test_no_dangerous_toolset_is_in_the_allow_list():
    for banned in ("terminal", "code_execution", "browser", "computer_use", "cronjob", "delegation", "mcp-jarvis"):
        assert banned not in SAFE_TOOLSETS


def test_a_successful_run_returns_the_answer_and_the_cost(tool):
    result = run(tool, {"task": "summarise my notes"})
    assert result.ok
    assert "fake hermes says hi" in result.observation
    assert "$0.12" in result.observation and "3 model calls" in result.observation


def test_default_toolsets_exclude_rea_and_everything_dangerous(tool):
    assert run(tool, {"task": "x"}).output["toolsets"] == list(DEFAULT_TOOLSETS)
    assert "mcp-rea" not in DEFAULT_TOOLSETS


def test_reverse_engineer_adds_only_rea(tool):
    toolsets = run(tool, {"task": "x", "reverse_engineer": True}).output["toolsets"]
    assert toolsets == [*DEFAULT_TOOLSETS, "mcp-rea"]


@pytest.mark.parametrize("bad", ["terminal", "code_execution", "browser", "computer_use", "mcp-jarvis", "nonsense"])
def test_a_forbidden_toolset_is_an_error_not_a_silent_drop(tool, bad):
    result = run(tool, {"task": "x", "toolsets": ["file", bad]})
    assert not result.ok
    assert bad in result.error and "not allowed" in result.error


def test_yolo_is_never_passed_and_the_vault_is_named(tool):
    import json as j
    import tempfile
    from pathlib import Path

    run(tool, {"task": "x"})
    files = sorted(Path(tempfile.gettempdir()).glob("jarvis-hermes-usage-*.json.args"))
    args = j.loads(files[-1].read_text())
    assert "--yolo" not in args
    assert "-z" in args and "-t" in args
    assert r"D:\jarvis-vault" in args[args.index("-z") + 1]
    for f in files:
        f.unlink(missing_ok=True)


def test_prompt_states_the_rules():
    prompt = build_prompt("do a thing", r"D:\v", reverse_engineer=False)
    assert "no terminal" in prompt and r"D:\v\Hermes" in prompt and "[unk]" in prompt
    assert "Task: do a thing" in prompt
    assert "REA" not in prompt


def test_empty_and_oversized_tasks_are_refused(tool):
    assert not run(tool, {"task": "  "}).ok
    assert not run(tool, {"task": "x" * 4001}).ok


def test_missing_hermes_is_reported():
    assert not run(HermesDelegateTool(executable=[]), {"task": "x"}).ok


def test_a_hung_hermes_is_stopped_and_reported(tool):
    result = run(tool, {"task": "--hang", "timeout_s": 1})
    assert not result.ok and "was stopped" in result.error


def test_bad_reasoning_level_is_refused(tool):
    assert not run(tool, {"task": "x", "reasoning": "ultra"}).ok


def test_dry_run_starts_nothing(tool):
    result = asyncio.run(tool.run({"task": "x"}, ToolContext(dry_run=True)))
    assert result.ok and "would ask Hermes" in result.observation
