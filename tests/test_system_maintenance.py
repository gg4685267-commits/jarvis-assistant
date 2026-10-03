"""Tests for the laptop maintenance tools.

Gautam asked for cleanup "only on my permission", so the properties pinned
here are the ones that make that safe: anything that changes the machine asks
first, cleaning never removes the folder it cleans or anything recent, and
stopping programs refuses Windows itself and JARVIS's own process.
"""

from __future__ import annotations

import os
import time

import pytest

from jarvis.core.types import RiskLevel
from jarvis.permissions.policy import PermissionLevel, PermissionPolicy
from jarvis.tools.base import PolicyViolation, ToolContext
from jarvis.tools.catalog import build_registry
from jarvis.tools.system import maintenance as m

OLD = time.time() - 10 * 3600


def _age(path, when=OLD):
    os.utime(path, (when, when))


@pytest.fixture
def junk(tmp_path):
    root = tmp_path / "Temp"
    root.mkdir()
    (root / "old.tmp").write_bytes(b"x" * 1000)
    _age(root / "old.tmp")
    nested = root / "old_dir"
    nested.mkdir()
    (nested / "inner.bin").write_bytes(b"y" * 3000)
    _age(nested)
    (root / "fresh.tmp").write_bytes(b"z" * 500)
    keep = root / "claude"
    keep.mkdir()
    (keep / "session.json").write_text("{}")
    _age(keep)
    return root


def test_clean_removes_old_entries_and_measures_what_went(junk):
    report = m.clean_directory(junk, min_age_seconds=3600)

    assert report.removed == 2
    assert report.freed_bytes == 4000
    assert not (junk / "old.tmp").exists()
    assert not (junk / "old_dir").exists()


def test_clean_leaves_recent_kept_and_the_folder_itself(junk):
    report = m.clean_directory(junk, min_age_seconds=3600)

    assert junk.is_dir()
    assert (junk / "fresh.tmp").exists()
    assert (junk / "claude" / "session.json").exists()
    assert report.skipped_recent == 1


def test_clean_missing_directory_is_a_no_op(tmp_path):
    report = m.clean_directory(tmp_path / "absent")
    assert report.removed == 0 and report.freed_bytes == 0


def test_clean_refuses_a_drive_root(tmp_path):
    root = tmp_path.anchor
    with pytest.raises(PolicyViolation):
        m.clean_directory(m.Path(root))


@pytest.mark.asyncio
async def test_clean_tool_dry_run_deletes_nothing(junk):
    tool = m.CleanJunkFilesTool(locations=[junk])
    result = await tool.run({}, ToolContext(dry_run=True))

    assert result.ok
    assert (junk / "old.tmp").exists()
    assert "would clear" in result.observation


@pytest.mark.asyncio
async def test_clean_tool_reports_freed_space(junk):
    tool = m.CleanJunkFilesTool(locations=[junk])
    result = await tool.run({"min_age_hours": 1}, ToolContext())

    assert result.ok
    assert result.output["freed_mb"] == round(4000 / m.MB, 1)
    assert not (junk / "old.tmp").exists()


def test_every_changing_tool_needs_permission():
    """'Only on my permission' - even at the most trusting level."""
    policy = PermissionPolicy(PermissionLevel.TRUSTED)
    for tool in (m.CleanJunkFilesTool(), m.StopBackgroundAppsTool()):
        assert tool.always_confirm
        assert policy.requires_approval(
            tool.risk, getattr(tool, "capability", None), tool.always_confirm
        )


def test_health_tool_is_read_only():
    tool = m.SystemHealthTool()
    assert tool.read_only and tool.risk == RiskLevel.SAFE


@pytest.mark.asyncio
async def test_stop_refuses_windows_processes():
    tool = m.StopBackgroundAppsTool()
    with pytest.raises(PolicyViolation):
        await tool.run({"names": ["explorer", "svchost.exe"]}, ToolContext())


@pytest.mark.asyncio
async def test_stop_dry_run_drops_protected_names():
    tool = m.StopBackgroundAppsTool()
    result = await tool.run(
        {"names": ["Explorer.exe", "notepad"]}, ToolContext(dry_run=True)
    )
    assert result.output == ["notepad.exe"]


def test_jarvis_own_process_is_never_stoppable():
    guarded = m.protected_pids()
    assert os.getpid() in guarded
    assert not m.is_stoppable("python.exe", os.getpid(), guarded)
    assert m.is_stoppable("chrome.exe", 999999, guarded)


def test_heavy_processes_are_grouped_and_ranked():
    heavy = m.heavy_processes(limit=5)
    assert 0 < len(heavy) <= 5
    sizes = [g["memory_mb"] for g in heavy]
    assert sizes == sorted(sizes, reverse=True)
    assert all(not g["can_stop"] for g in heavy if g["name"].lower() == "explorer.exe")


def test_suggestions_follow_the_numbers():
    heavy = [
        {"name": "svchost.exe", "memory_mb": 900, "can_stop": False},
        {"name": "chrome.exe", "memory_mb": 800, "can_stop": True},
    ]
    advice = m.suggestions(
        memory_percent=85,
        disk_free_gb=4,
        junk_mb=2048,
        battery={"percent": 40, "plugged_in": False},
        heavy=heavy,
    )
    text = " ".join(advice)
    assert "clean_junk_files" in text
    assert "chrome.exe" in text and "svchost" not in text
    assert "set_power_mode" in text
    assert "4.0 GB free" in text

    assert m.suggestions(30, 100, 10, {"percent": 90, "plugged_in": True}, heavy) == []


@pytest.mark.asyncio
async def test_power_mode_rejects_unknown_and_dry_runs():
    tool = m.SetPowerModeTool()
    with pytest.raises(m.ToolError):
        await tool.run({"mode": "turbo"}, ToolContext(dry_run=True))
    result = await tool.run({"mode": "Best power efficiency"}, ToolContext(dry_run=True))
    assert result.output == "best_power_efficiency"


def test_tools_are_in_the_catalog():
    registry = build_registry(include_browser=False)
    for name in ("system_health", "screen_time", "clean_junk_files", "stop_background_apps", "set_power_mode"):
        assert registry.get_executable(name) is not None


def test_reclaimable_counts_only_what_the_cleaner_would_remove(junk):
    """The health report must not promise space the cleaner then declines to free."""
    assert m.reclaimable_bytes(junk, min_age_seconds=3600) == 4000
    m.clean_directory(junk, min_age_seconds=3600)
    assert m.reclaimable_bytes(junk, min_age_seconds=3600) == 0


def test_memory_compression_is_protected():
    assert not m.is_stoppable("MemCompression", 999999, set())
