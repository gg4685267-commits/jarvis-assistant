"""The learned-procedure library: value semantics, durability, and replay.

`test_upgrades.py` covers the learning path - that a verified success becomes a
parameterised workflow and a repeat reinforces rather than duplicates. This
covers what that leaves: what a workflow *is* (confidence, signature, rendering,
serialisation), the SQLite store behind it, and replay, which must run learned
steps through the ordinary permission boundary rather than around it.
"""

import json
from types import SimpleNamespace

import pytest

from jarvis.tasks.task import Step, StepStatus, Task
from jarvis.tools.base import ToolResult
from jarvis.workflows import (
    Workflow,
    WorkflowRecorder,
    WorkflowStep,
    WorkflowStore,
    abstract,
)


def _task(request="open notepad and type hello", pairs=None, verified=True):
    task = Task(request=request)
    task.intent = request
    pairs = pairs or [
        ("open_application", {"name": "notepad"}),
        ("type_text", {"text": "hello"}),
    ]
    for index, (tool, args) in enumerate(pairs):
        step = Step(intent=f"step {index}", tool=tool, args=args, index=index)
        step.status = StepStatus.SUCCEEDED
        step.result = ToolResult.success(tool)
        step.verification = "confirmed: checked" if verified else "unverifiable: no independent check"
        task.steps.append(step)
    task.succeed()
    return task


def _workflow(**kwargs):
    defaults = {
        "name": "open and type",
        "request": "open notepad and type hello",
        "steps": [
            WorkflowStep("open_application", {"name": "notepad"}, "open it"),
            WorkflowStep("type_text", {"text": "{text}"}, "type it"),
        ],
        "variables": {"text": "hello"},
    }
    return Workflow(**{**defaults, **kwargs})


# --------------------------------------------------------------------------
# Confidence and signature
# --------------------------------------------------------------------------


def test_an_unused_workflow_is_optimistic_but_unproven():
    assert _workflow().confidence == 0.5


def test_confidence_is_the_observed_success_rate():
    assert _workflow(times_used=4, times_succeeded=3).confidence == 0.75


def test_a_workflow_that_never_works_has_no_confidence():
    assert _workflow(times_used=3, times_succeeded=0).confidence == 0.0


def test_the_signature_is_the_tool_sequence():
    assert _workflow().signature == "open_application -> type_text"


def test_an_empty_workflow_has_an_empty_signature():
    assert Workflow(name="empty", request="").signature == ""


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def test_rendering_without_values_uses_what_was_learned():
    rendered = _workflow().render()

    assert rendered[1].args["text"] == "hello"


def test_supplied_values_override_the_learned_ones():
    rendered = _workflow().render({"text": "goodbye"})

    assert rendered[1].args["text"] == "goodbye"
    # The original is untouched - rendering is not mutation.
    assert _workflow().variables["text"] == "hello"


def test_rendering_preserves_the_rest_of_the_step():
    rendered = _workflow().render({"text": "x"})

    assert rendered[1].tool == "type_text"
    assert rendered[1].intent == "type it"


def test_several_placeholders_in_one_argument_are_all_filled():
    workflow = Workflow(
        name="copy",
        request="copy",
        steps=[WorkflowStep("copy_file", {"cmd": "{source} -> {destination}"})],
        variables={"source": "a.txt", "destination": "b.txt"},
    )

    assert workflow.render()[0].args["cmd"] == "a.txt -> b.txt"


def test_non_string_arguments_pass_through_untouched():
    workflow = Workflow(
        name="wait",
        request="wait",
        steps=[WorkflowStep("wait", {"seconds": 5, "quiet": True, "tags": ["a"]})],
    )
    args = workflow.render()[0].args

    assert args["seconds"] == 5
    assert args["quiet"] is True
    assert args["tags"] == ["a"]


def test_an_unknown_placeholder_is_left_visible_rather_than_blanked():
    workflow = Workflow(
        name="x", request="x", steps=[WorkflowStep("t", {"path": "{missing}"})]
    )

    assert workflow.render()[0].args["path"] == "{missing}"


# --------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------


def test_to_dict_carries_the_derived_fields():
    payload = _workflow(times_used=3, times_succeeded=2).to_dict()

    assert payload["signature"] == "open_application -> type_text"
    assert payload["confidence"] == 0.667
    assert payload["created_at"].startswith("20")
    assert len(payload["steps"]) == 2


def test_a_workflow_survives_a_json_round_trip():
    original = _workflow(times_used=5, times_succeeded=4, source_task_id="t-9")

    restored = Workflow.from_dict(json.loads(json.dumps(original.to_dict())))

    assert restored.id == original.id
    assert restored.name == original.name
    assert restored.variables == original.variables
    assert restored.times_used == 5
    assert restored.times_succeeded == 4
    assert restored.source_task_id == "t-9"
    assert restored.signature == original.signature
    assert restored.created_at == original.created_at


def test_from_dict_fills_in_everything_optional():
    restored = Workflow.from_dict({"name": "bare"})

    assert restored.request == ""
    assert restored.steps == []
    assert restored.variables == {}
    assert restored.times_used == 0
    assert restored.id


def test_an_unreadable_timestamp_does_not_break_loading():
    restored = Workflow.from_dict({"name": "bare", "created_at": "not-a-date"})

    assert restored.created_at is not None


def test_steps_keep_their_expectations_through_serialisation():
    original = Workflow(
        name="x",
        request="x",
        steps=[WorkflowStep("read_file", {"path": "a"}, "read", "the contents")],
    )

    restored = Workflow.from_dict(original.to_dict())

    assert restored.steps[0].expectation == "the contents"
    assert restored.steps[0].intent == "read"


# --------------------------------------------------------------------------
# What becomes a variable
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key", ["path", "source", "destination", "directory", "url", "query", "text"]
)
def test_input_shaped_arguments_always_become_variables(key):
    workflow = abstract(_task(pairs=[("some_tool", {key: "whatever"})]))

    assert workflow.variables == {key: "whatever"}
    assert workflow.steps[0].args[key] == "{" + key + "}"


def test_a_fixed_choice_is_not_parameterised():
    """'notepad' is the procedure, not an input to it."""
    workflow = abstract(_task(pairs=[("open_application", {"name": "notepad"})]))

    assert workflow.variables == {}
    assert workflow.steps[0].args["name"] == "notepad"


def test_a_path_shaped_value_is_parameterised_whatever_it_is_called():
    workflow = abstract(_task(pairs=[("t", {"target": "C:/reports/q3.xlsx"})]))

    assert workflow.variables == {"target": "C:/reports/q3.xlsx"}


def test_empty_and_non_string_arguments_are_never_variables():
    workflow = abstract(
        _task(pairs=[("t", {"path": "   ", "count": 3, "flag": False})])
    )

    assert workflow.variables == {}


def test_a_repeated_argument_name_gets_a_numbered_variable():
    workflow = abstract(
        _task(
            pairs=[
                ("read_file", {"path": "C:/a.txt"}),
                ("read_file", {"path": "C:/b.txt"}),
            ]
        )
    )

    assert workflow.variables == {"path": "C:/a.txt", "path_2": "C:/b.txt"}
    assert workflow.steps[1].args["path"] == "{path_2}"


def test_the_originating_task_is_recorded():
    task = _task()

    assert abstract(task).source_task_id == task.id


def test_a_long_intent_is_truncated_into_a_name():
    workflow = abstract(_task(request="x" * 200))

    assert len(workflow.name) == 60


def test_a_task_with_no_steps_teaches_nothing():
    task = Task(request="nothing happened")
    task.succeed()

    assert abstract(task) is None


# --------------------------------------------------------------------------
# The store
# --------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    return WorkflowStore(tmp_path / "wf.db")


def test_the_store_creates_its_own_directory(tmp_path):
    nested = tmp_path / "deep" / "deeper" / "wf.db"

    WorkflowStore(nested)

    assert nested.parent.is_dir()


def test_a_saved_workflow_comes_back_whole(store):
    saved = store.save(_workflow(times_used=2, times_succeeded=1))

    loaded = store.get(saved.id)

    assert loaded.name == "open and type"
    assert loaded.variables == {"text": "hello"}
    assert loaded.times_used == 2
    assert [s.tool for s in loaded.steps] == ["open_application", "type_text"]


def test_an_unknown_id_is_absent_not_an_error(store):
    assert store.get("does-not-exist") is None


def test_saving_the_same_id_updates_rather_than_duplicates(store):
    workflow = _workflow()
    store.save(workflow)

    workflow.times_used = 9
    workflow.times_succeeded = 7
    store.save(workflow)

    assert len(store.all()) == 1
    assert store.get(workflow.id).times_used == 9


def test_workflows_are_found_by_their_tool_sequence(store):
    store.save(_workflow())

    found = store.by_signature("open_application -> type_text")

    assert found is not None
    assert found.name == "open and type"


def test_an_unknown_signature_finds_nothing(store):
    store.save(_workflow())

    assert store.by_signature("read_file -> delete_file") is None


def test_everything_saved_is_listed(store):
    store.save(_workflow(name="first"))
    store.save(
        Workflow(name="second", request="r", steps=[WorkflowStep("read_file", {})])
    )

    assert {w.name for w in store.all()} == {"first", "second"}


def test_an_empty_library_lists_nothing(store):
    assert store.all() == []


def test_deleting_reports_whether_anything_went(store):
    workflow = store.save(_workflow())

    assert store.delete(workflow.id) is True
    assert store.delete(workflow.id) is False
    assert store.get(workflow.id) is None


def test_the_library_outlives_the_process(tmp_path):
    path = tmp_path / "wf.db"
    saved = WorkflowStore(path).save(_workflow())

    reopened = WorkflowStore(path)

    assert reopened.get(saved.id).name == "open and type"


# --------------------------------------------------------------------------
# The recorder
# --------------------------------------------------------------------------


def test_a_first_sighting_is_learned_with_one_success(store):
    workflow = WorkflowRecorder(store).observe(_task())

    assert workflow.times_used == 1
    assert workflow.times_succeeded == 1
    assert store.get(workflow.id) is not None


def test_a_task_not_worth_learning_from_is_not_stored(store):
    task = _task()
    task.steps[1].status = StepStatus.FAILED
    task.fail("broke")

    assert WorkflowRecorder(store).observe(task) is None
    assert store.all() == []


def test_learning_is_written_to_the_timeline(store):
    recorded = []
    memory = SimpleNamespace(record_event=lambda **kw: recorded.append(kw))

    WorkflowRecorder(store, memory=memory).observe(_task())

    assert recorded[0]["kind"] == "workflow"
    assert "learned:" in recorded[0]["subject"]


def test_a_broken_timeline_does_not_lose_the_workflow(store):
    def explode(**kwargs):
        raise RuntimeError("timeline down")

    recorder = WorkflowRecorder(store, memory=SimpleNamespace(record_event=explode))

    workflow = recorder.observe(_task())

    assert workflow is not None
    assert store.get(workflow.id) is not None


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------


class FakeEngine:
    """Captures the task replay hands it, without executing anything."""

    def __init__(self, status="succeeded"):
        self.status = status
        self.ran = []

    async def run(self, task):
        self.ran.append(task)
        return SimpleNamespace(status=SimpleNamespace(value=self.status))


@pytest.mark.asyncio
async def test_replay_runs_the_rendered_steps_through_the_engine(store):
    engine = FakeEngine()
    workflow = store.save(_workflow())

    await WorkflowRecorder(store).replay(
        workflow, SimpleNamespace(engine=engine), {"text": "something new"}
    )

    replayed = engine.ran[0]
    assert [s.tool for s in replayed.steps] == ["open_application", "type_text"]
    assert replayed.steps[1].args["text"] == "something new"
    assert replayed.steps[1].index == 1


@pytest.mark.asyncio
async def test_a_successful_replay_raises_confidence(store):
    workflow = store.save(_workflow(times_used=1, times_succeeded=1))

    await WorkflowRecorder(store).replay(workflow, SimpleNamespace(engine=FakeEngine()))

    assert workflow.times_used == 2
    assert workflow.times_succeeded == 2
    assert store.get(workflow.id).times_used == 2


@pytest.mark.asyncio
async def test_a_failed_replay_counts_the_attempt_but_not_the_success(store):
    workflow = store.save(_workflow(times_used=1, times_succeeded=1))

    await WorkflowRecorder(store).replay(
        workflow, SimpleNamespace(engine=FakeEngine(status="failed"))
    )

    assert workflow.times_used == 2
    assert workflow.times_succeeded == 1
    assert workflow.confidence == 0.5


@pytest.mark.asyncio
async def test_replay_labels_the_task_as_a_replay(store):
    engine = FakeEngine()
    workflow = store.save(_workflow())

    await WorkflowRecorder(store).replay(workflow, SimpleNamespace(engine=engine))

    assert "replay workflow" in engine.ran[0].request
    assert engine.ran[0].intent == workflow.request


def test_unverified_success_is_not_learned():
    # 2026-10-05: "play some music" ran play_music twice, both "unverifiable",
    # and was saved as a workflow to replay. A guess is not a procedure.
    assert abstract(_task(verified=False)) is None


def test_one_unverified_step_spoils_the_run():
    task = _task()
    task.steps[1].verification = "unverifiable: no independent check"
    assert abstract(task) is None
