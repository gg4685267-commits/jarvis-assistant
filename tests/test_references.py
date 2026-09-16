"""Tests for step-to-step data flow.

The failure these exist to prevent was observed live: asked to find the biggest
PDF in Downloads, the planner emitted `search_files` three times because no step
could read what an earlier step had found. Every case below is either that
shape, or a way the substitution could quietly produce the wrong value - which
is worse than failing, because the plan still executes and still reports success.
"""

from __future__ import annotations

import pytest

from jarvis.tasks.references import (
    REFERENCE,
    ReferenceError,
    referenced_steps,
    render,
    renumber_references,
    resolve,
    resolve_value,
)
from jarvis.tasks.task import Step
from jarvis.tools.base import ExecutionStatus, ToolResult


def step_with(output=None, observation=None, ok=True, error=None):
    step = Step(index=0, intent="x", tool="t", args={})
    step.result = (
        ToolResult.success("t", output=output, observation=observation)
        if ok
        else ToolResult.failure("t", error or "it broke")
    )
    return step


# ---- detection -----------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("{{step1.output}}", [1]),
        ("{{ step2 . output }}", [2]),
        ("{{step3.output.summary}}", [3]),
        ("a {{step1.output}} and {{step4.observation}}", [1, 4]),
        # The same step named twice is one dependency, not two.
        ("{{step2.output}} {{step2.error}}", [2]),
        ("no references here", []),
        # Near-misses that must not be read as references.
        ("{step1.output}", []),
        ("{{step.output}}", []),
        ("{{stepX.output}}", []),
    ],
)
def test_reference_detection(text, expected):
    assert referenced_steps({"a": text}) == expected


def test_non_string_arguments_are_ignored():
    assert referenced_steps({"n": 5, "flag": True, "items": ["{{step1.output}}"]}) == []


def test_a_reference_is_not_mistaken_for_a_placeholder():
    """The two syntaxes must not collide: one is a real value, one is a guess."""
    from jarvis.planner.planner import PLACEHOLDER

    assert not PLACEHOLDER.search("{{step1.output}}")
    assert not PLACEHOLDER.search("{{step12.output.path}}")


# ---- resolution ----------------------------------------------------------


def test_whole_argument_reference_keeps_the_native_type():
    """A tool whose schema wants a list must receive a list, not its JSON text."""
    steps = [step_with(output=["a.pdf", "b.pdf"])]

    assert resolve_value("{{step1.output}}", steps) == ["a.pdf", "b.pdf"]


def test_embedded_reference_is_rendered_as_text():
    steps = [step_with(output=["a.pdf", "b.pdf"])]

    assert resolve_value("found: {{step1.output}}", steps) == 'found: ["a.pdf", "b.pdf"]'


def test_dotted_path_reaches_into_a_dict_output():
    steps = [step_with(output={"summary": "all quiet", "chars": 12})]

    assert resolve_value("{{step1.output.summary}}", steps) == "all quiet"


def test_numeric_path_indexes_a_list_output():
    steps = [step_with(output=["first.pdf", "second.pdf"])]

    assert resolve_value("{{step1.output.1}}", steps) == "second.pdf"


def test_observation_and_status_are_reachable():
    steps = [step_with(output=None, observation="found 3 files")]

    assert resolve_value("{{step1.observation}}", steps) == "found 3 files"
    assert resolve_value("{{step1.status}}", steps) == "success"


def test_several_references_in_one_string():
    steps = [step_with(output="A", observation="obs-A"), step_with(output="B")]
    steps[1].index = 1

    assert resolve_value("{{step1.output}}+{{step2.output}}", steps) == "A+B"


# ---- failure is explained, never guessed ---------------------------------


def test_referencing_a_step_that_does_not_exist_is_reported():
    _, problem = resolve({"path": "{{step9.output}}"}, [step_with(output="x")])

    assert problem is not None
    assert "step 9 does not exist" in problem
    assert "'path'" in problem


def test_referencing_a_step_that_has_not_run_is_reported():
    pending = Step(index=1, intent="later", tool="t", args={})
    _, problem = resolve({"path": "{{step2.output}}"}, [step_with(output="x"), pending])

    assert problem is not None and "has not run yet" in problem


def test_referencing_a_failed_step_says_why_it_failed():
    _, problem = resolve(
        {"path": "{{step1.output}}"}, [step_with(ok=False, error="disk full")]
    )

    assert problem is not None
    assert "failed" in problem and "disk full" in problem


def test_missing_key_lists_what_was_actually_there():
    _, problem = resolve(
        {"c": "{{step1.output.missing}}"}, [step_with(output={"summary": "s", "n": 1})]
    )

    assert problem is not None
    assert "summary" in problem and "n" in problem


def test_unresolvable_arguments_are_left_untouched():
    """The originals are returned so the step fails on the plan, not on a mangle."""
    args = {"path": "{{step9.output}}", "other": "kept"}
    returned, problem = resolve(args, [])

    assert problem is not None
    assert returned == args


def test_unknown_field_names_the_valid_ones():
    _, problem = resolve({"a": "{{step1.result}}"}, [step_with(output="x")])

    assert problem is not None and "observation" in problem


# ---- rendering is bounded ------------------------------------------------


def test_rendered_output_is_capped():
    from jarvis.tasks.references import MAX_RENDERED_CHARS

    rendered = render("x" * (MAX_RENDERED_CHARS * 2))

    assert len(rendered) < MAX_RENDERED_CHARS + 100
    assert "chars total" in rendered


def test_unserialisable_output_still_renders():
    assert render(object()) != ""


# ---- renumbering ---------------------------------------------------------


def test_renumbering_follows_a_pruned_plan():
    """Pruning step 1 must move {{step2}} to {{step1}}, not leave it pointing off."""
    args = {"context": "{{step2.output}} and {{step3.observation}}"}

    moved = renumber_references(args, {2: 1, 3: 2})

    assert moved["context"] == "{{step1.output}} and {{step2.observation}}"


def test_renumbering_leaves_a_dropped_step_alone_to_fail_loudly():
    args = {"context": "{{step5.output}}"}

    assert renumber_references(args, {2: 1})["context"] == "{{step5.output}}"


def test_renumbering_preserves_the_dotted_path():
    moved = renumber_references({"a": "{{step4.output.summary}}"}, {4: 2})

    assert moved["a"] == "{{step2.output.summary}}"


def test_renumbering_ignores_non_strings():
    assert renumber_references({"n": 7}, {1: 2}) == {"n": 7}
