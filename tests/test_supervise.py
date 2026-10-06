"""The supervisor restarts a crashed JARVIS, not a stopped one (2026-10-06)."""

from jarvis import supervise as sup
from jarvis.supervise import RestartPolicy, supervise


def run_with(codes, tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "LOG", tmp_path / "supervisor.log")
    seen, sleeps = [], []
    codes = iter(codes)

    def run(cmd):
        seen.append(cmd)
        return next(codes)

    t = iter(range(0, 10_000, 1))
    result = supervise(run=run, sleep=sleeps.append, clock=lambda: next(t))
    return result, seen, sleeps


def test_clean_exit_is_not_restarted(tmp_path, monkeypatch):
    result, seen, sleeps = run_with([0], tmp_path, monkeypatch)
    assert result == 0 and len(seen) == 1 and sleeps == []


def test_crash_is_restarted_with_growing_pauses(tmp_path, monkeypatch):
    # exit code 3221225477 is a Windows access violation (a native crash)
    result, seen, sleeps = run_with([1, 3221225477, 0], tmp_path, monkeypatch)
    assert result == 0 and len(seen) == 3
    assert sleeps == [3.0, 6.0]
    assert seen[0][-2:] == ["-m", "jarvis.main"]


def test_crash_loop_gives_up_instead_of_spinning(tmp_path, monkeypatch):
    result, seen, sleeps = run_with([1] * 20, tmp_path, monkeypatch)
    assert result == 1 and len(seen) == 5
    log = (tmp_path / "supervisor.log").read_text(encoding="utf-8")
    assert "giving up" in log


def test_old_crashes_are_forgiven():
    policy = RestartPolicy()
    for minute in range(10):  # one crash every 15 minutes, for hours
        assert policy.after_exit(1, minute * 900.0) == 3.0


def test_pause_is_capped():
    policy = RestartPolicy(max_crashes_in_window=100)
    delays = [policy.after_exit(1, i) for i in range(10)]
    assert max(delays) == 60.0
