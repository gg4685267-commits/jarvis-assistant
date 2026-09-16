"""Session reconstruction: what was I doing, and what can be continued.

Two properties matter here. First, recall reports only what was recorded - with
an empty store it must say so rather than narrate something plausible. Second,
"continue my work" *proposes* and never executes: resuming side-effecting steps
without the user looking is exactly the autonomy this project gates.
"""

from datetime import datetime, timedelta

import pytest

from jarvis.recall import _humanize, reconstruct, resumable


# --------------------------------------------------------------------------
# Fakes - recall reads recorded state, so the state is all it needs
# --------------------------------------------------------------------------


class FakeEntry:
    """One semantic-memory hit, as recall() expects to receive it."""

    def __init__(self, content, created_at=None, metadata=None):
        self.content = content
        self.created_at = created_at or datetime(2026, 9, 10, 1, 24)
        self.metadata = metadata or {}


class FakeMemory:
    def __init__(
        self,
        tasks=None,
        events=None,
        failures=None,
        steps=None,
        unfinished=None,
        recall_error=None,
    ):
        self._tasks = tasks or []
        self._events = events or []
        self._failures = failures or []
        self._steps = steps or []
        self._unfinished = unfinished or []
        self._recall_error = recall_error

    def recent_tasks(self, limit=8):
        return self._tasks[:limit]

    def timeline(self, limit=25, since=None):
        return self._events[:limit]

    async def recall(self, query, limit=5, entry_type=None):
        if self._recall_error:
            raise self._recall_error
        return self._failures[:limit]

    def steps_for(self, task_id):
        return self._steps

    def unfinished_tasks(self, limit=5):
        return self._unfinished[:limit]


class FakeTaskStore:
    def __init__(self, interrupted=None):
        self._interrupted = interrupted or []

    def interrupted(self, limit=5):
        return self._interrupted[:limit]


class FakeContext:
    def __init__(self, active_window=None, project=None):
        self.active_window = active_window
        self.project = project

    def to_dict(self):
        return {"active_window": self.active_window, "project": self.project}


class FakeContextEngine:
    def __init__(self, context=None, error=None):
        self._context = context
        self._error = error
        self.requests = []

    async def build(self, request):
        self.requests.append(request)
        if self._error:
            raise self._error
        return self._context


class FakeEngine:
    """An engine that records any attempt to actually *do* something."""

    def __init__(self, memory=None, task_store=None, context_engine=None):
        if memory is not None:
            self.memory = memory
        self.task_store = task_store or FakeTaskStore()
        self.context_engine = context_engine or FakeContextEngine()
        self.executed = []

    async def execute(self, *args, **kwargs):
        self.executed.append((args, kwargs))

    async def run(self, *args, **kwargs):
        self.executed.append((args, kwargs))


def _task(**kwargs):
    base = {
        "task_id": "t1",
        "request": "open my notes",
        "status": "succeeded",
        "created_at": datetime.now().isoformat(),
    }
    return {**base, **kwargs}


# --------------------------------------------------------------------------
# _humanize
# --------------------------------------------------------------------------


def test_humanize_admits_when_it_does_not_know():
    assert _humanize(None) == "at an unknown time"
    assert _humanize("") == "at an unknown time"


def test_humanize_passes_through_unparseable_values():
    assert _humanize("last tuesday") == "last tuesday"


@pytest.mark.parametrize(
    "delta, expected",
    [
        (timedelta(seconds=5), "just now"),
        (timedelta(seconds=89), "just now"),
        (timedelta(minutes=20), "about 20 minutes ago"),
        (timedelta(hours=5), "about 5 hours ago"),
        (timedelta(days=3), "3 days ago"),
    ],
)
def test_humanize_scales_with_distance(delta, expected):
    moment = (datetime.now() - delta).isoformat()
    assert _humanize(moment) == expected


# --------------------------------------------------------------------------
# reconstruct
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconstruct_says_so_when_nothing_was_recorded():
    result = await reconstruct(FakeEngine())

    assert "no record of recent activity" in result["summary"]
    assert result["last_task"] is None
    assert result["recent_tasks"] == []
    assert result["interrupted"] == []
    assert result["files"] == []
    assert result["window"] == "last 12h"


@pytest.mark.asyncio
async def test_reconstruct_reports_the_last_request_and_its_outcome():
    memory = FakeMemory(tasks=[_task(request="summarise the PDF", status="succeeded")])
    result = await reconstruct(FakeEngine(memory=memory))

    assert "summarise the PDF" in result["summary"]
    assert "succeeded" in result["summary"]
    assert result["last_task"]["task_id"] == "t1"


@pytest.mark.asyncio
async def test_reconstruct_surfaces_why_a_task_stopped():
    memory = FakeMemory(
        tasks=[_task(status="failed", error="the model was unreachable")]
    )
    result = await reconstruct(FakeEngine(memory=memory))

    assert "It stopped because: the model was unreachable." in result["summary"]


@pytest.mark.asyncio
async def test_reconstruct_counts_work_left_mid_flight():
    store = FakeTaskStore(
        interrupted=[
            {"task_id": "a", "request": "rename the invoices"},
            {"task_id": "b", "request": "back up the photos"},
        ]
    )
    result = await reconstruct(FakeEngine(task_store=store))

    assert "2 task(s) were left mid-flight" in result["summary"]
    assert "rename the invoices" in result["summary"]
    assert len(result["interrupted"]) == 2


@pytest.mark.asyncio
async def test_reconstruct_lists_the_files_the_last_task_touched():
    memory = FakeMemory(
        tasks=[_task()],
        steps=[
            {"args": '{"path": "C:/notes/a.md"}'},
            {"args": '{"source": "C:/in/b.pdf", "destination": "C:/out/b.pdf"}'},
        ],
    )
    result = await reconstruct(FakeEngine(memory=memory))

    assert result["files"] == ["C:/notes/a.md", "C:/in/b.pdf", "C:/out/b.pdf"]
    assert "Files involved:" in result["summary"]


@pytest.mark.asyncio
async def test_reconstruct_deduplicates_and_caps_the_file_list():
    steps = [{"args": '{"path": "C:/same.txt"}'} for _ in range(3)]
    steps += [{"args": '{"path": "C:/f%d.txt"}' % i} for i in range(15)]
    memory = FakeMemory(tasks=[_task()], steps=steps)

    result = await reconstruct(FakeEngine(memory=memory))

    assert result["files"].count("C:/same.txt") == 1
    assert len(result["files"]) == 10


@pytest.mark.asyncio
async def test_reconstruct_tolerates_unreadable_step_arguments():
    memory = FakeMemory(
        tasks=[_task()], steps=[{"args": "not json at all"}, {"args": None}]
    )
    result = await reconstruct(FakeEngine(memory=memory))

    assert result["files"] == []
    assert "open my notes" in result["summary"]


@pytest.mark.asyncio
async def test_reconstruct_adds_where_the_user_currently_is():
    engine = FakeEngine(
        memory=FakeMemory(tasks=[_task()]),
        context_engine=FakeContextEngine(
            FakeContext(active_window="Excel - budget.xlsx", project="accounts")
        ),
    )
    result = await reconstruct(engine)

    assert "You are currently in: Excel - budget.xlsx." in result["summary"]
    assert "Project: accounts." in result["summary"]
    assert result["context"]["project"] == "accounts"


@pytest.mark.asyncio
async def test_reconstruct_survives_a_broken_context_engine():
    engine = FakeEngine(
        memory=FakeMemory(tasks=[_task()]),
        context_engine=FakeContextEngine(error=RuntimeError("no screen")),
    )
    result = await reconstruct(engine)

    assert result["context"] is None
    assert "open my notes" in result["summary"]


@pytest.mark.asyncio
async def test_reconstruct_reports_recorded_failures():
    memory = FakeMemory(
        tasks=[_task()],
        failures=[
            FakeEntry("could not open the file", metadata={"task_id": "t9"}),
        ],
    )
    result = await reconstruct(FakeEngine(memory=memory))

    assert result["recent_failures"][0]["content"] == "could not open the file"
    assert result["recent_failures"][0]["task_id"] == "t9"


@pytest.mark.asyncio
async def test_reconstruct_does_not_break_when_failure_recall_breaks():
    memory = FakeMemory(tasks=[_task()], recall_error=RuntimeError("index missing"))
    result = await reconstruct(FakeEngine(memory=memory))

    assert result["recent_failures"] == []
    assert "open my notes" in result["summary"]


@pytest.mark.asyncio
async def test_reconstruct_honours_the_requested_window():
    result = await reconstruct(FakeEngine(), hours=48)
    assert result["window"] == "last 48h"


# --------------------------------------------------------------------------
# resumable
# --------------------------------------------------------------------------


def _interrupted(**kwargs):
    base = {
        "task_id": "t7",
        "request": "rename the invoices",
        "intent": "file_batch",
        "status": "interrupted",
        "updated_at": datetime.now().isoformat(),
        "state": {
            "steps": [
                {"tool": "search_files", "intent": "find them", "status": "succeeded"},
                {
                    "tool": "move_file",
                    "intent": "rename each",
                    "status": "pending",
                    "args": {"source": "a", "destination": "b"},
                },
                {"tool": "read_file", "intent": "verify", "status": "failed"},
            ]
        },
    }
    return {**base, **kwargs}


@pytest.mark.asyncio
async def test_nothing_unfinished_is_reported_plainly():
    result = await resumable(FakeEngine(memory=FakeMemory()))

    assert result["resumable"] is False
    assert result["candidates"] == []
    assert "Nothing is unfinished" in result["summary"]


@pytest.mark.asyncio
async def test_resumable_splits_completed_from_remaining_steps():
    engine = FakeEngine(
        memory=FakeMemory(), task_store=FakeTaskStore(interrupted=[_interrupted()])
    )
    result = await resumable(engine)

    candidate = result["candidates"][0]
    assert result["resumable"] is True
    assert candidate["source"] == "interrupted"
    assert candidate["completed_steps"] == ["find them"]
    assert [s["tool"] for s in candidate["remaining_steps"]] == ["move_file", "read_file"]
    assert candidate["remaining_steps"][0]["args"] == {"source": "a", "destination": "b"}


@pytest.mark.asyncio
async def test_resumable_summary_names_the_next_step_and_asks_for_approval():
    engine = FakeEngine(
        memory=FakeMemory(), task_store=FakeTaskStore(interrupted=[_interrupted()])
    )
    result = await resumable(engine)

    assert "rename the invoices" in result["summary"]
    assert "2 step(s) remain" in result["summary"]
    assert "move_file" in result["summary"]
    assert "Approve to resume" in result["summary"]


@pytest.mark.asyncio
async def test_resumable_never_executes_anything():
    """The whole point: it returns a plan, it does not run one."""
    engine = FakeEngine(
        memory=FakeMemory(), task_store=FakeTaskStore(interrupted=[_interrupted()])
    )
    await resumable(engine)

    assert engine.executed == []


@pytest.mark.asyncio
async def test_history_only_candidates_admit_they_have_no_step_state():
    memory = FakeMemory(
        unfinished=[
            {
                "task_id": "h1",
                "request": "draft the email",
                "status": "failed",
                "error": "model unreachable",
                "created_at": datetime.now().isoformat(),
            }
        ]
    )
    result = await resumable(FakeEngine(memory=memory))

    candidate = result["candidates"][0]
    assert candidate["source"] == "history"
    assert candidate["remaining_steps"] == []
    assert candidate["error"] == "model unreachable"
    assert "No step-level state was captured" in result["summary"]


@pytest.mark.asyncio
async def test_a_task_in_both_stores_is_listed_once():
    memory = FakeMemory(
        unfinished=[
            {
                "task_id": "t7",
                "request": "rename the invoices",
                "status": "interrupted",
                "created_at": datetime.now().isoformat(),
            }
        ]
    )
    engine = FakeEngine(
        memory=memory, task_store=FakeTaskStore(interrupted=[_interrupted()])
    )
    result = await resumable(engine)

    assert len(result["candidates"]) == 1
    assert result["candidates"][0]["source"] == "interrupted"


@pytest.mark.asyncio
async def test_resumable_works_without_a_memory_store():
    engine = FakeEngine(task_store=FakeTaskStore(interrupted=[_interrupted()]))
    result = await resumable(engine)

    assert result["resumable"] is True
    assert len(result["candidates"]) == 1


@pytest.mark.asyncio
async def test_resumable_asks_context_for_the_right_thing():
    context_engine = FakeContextEngine(FakeContext(project="invoices"))
    engine = FakeEngine(memory=FakeMemory(), context_engine=context_engine)
    await resumable(engine)

    assert context_engine.requests == ["continue my work"]
