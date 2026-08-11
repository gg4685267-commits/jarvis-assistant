"""Tests for task state transitions."""

from jarvis.core.types import AgentType, TaskState, TaskStatus


def make_task() -> TaskState:
    return TaskState(
        task_id="t1",
        status=TaskStatus.PENDING,
        command="open notepad",
        agent_type=AgentType.GENERAL,
    )


def test_running_sets_started_at():
    task = make_task()
    task.mark_running()

    assert task.status == TaskStatus.RUNNING
    assert task.started_at is not None
    assert task.completed_at is None


def test_completed_sets_timestamps_and_duration():
    task = make_task()
    task.mark_running()
    task.mark_completed()

    assert task.status == TaskStatus.COMPLETED
    assert task.completed_at is not None
    assert task.duration is not None
    assert task.duration >= 0


def test_failed_records_error():
    task = make_task()
    task.mark_running()
    task.mark_failed("LM Studio unreachable")

    assert task.status == TaskStatus.FAILED
    assert task.error == "LM Studio unreachable"
    assert task.completed_at is not None


def test_cancelled_transition():
    task = make_task()
    task.mark_running()
    task.mark_cancelled()

    assert task.status == TaskStatus.CANCELLED
    assert task.completed_at is not None


def test_waiting_confirmation_transition():
    task = make_task()
    task.mark_running()
    task.waiting_confirmation()

    assert task.status == TaskStatus.WAITING_CONFIRMATION


def test_duration_is_none_before_completion():
    task = make_task()
    assert task.duration is None

    task.mark_running()
    assert task.duration is None
