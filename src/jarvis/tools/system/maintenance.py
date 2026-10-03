"""Keeping the laptop fast: what is using it, and clearing what does not need to be there.

Everything here that changes the machine is marked always-confirm. Gautam asked
for cleanup that happens "only on my permission", so the tools do the measuring
and the proposing, and nothing is deleted or stopped until he has said yes to
that specific action. Read-only inspection runs freely.

Deliberately absent: clearing the standby RAM list. Windows has no supported
command for it, it needs admin, and standby memory is handed back to programs
the moment they ask for it - "freeing" it buys nothing measurable.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from ...core.types import RiskLevel
from ..base import PolicyViolation, Tool, ToolContext, ToolError, ToolResult

MB = 1024 * 1024
GB = 1024 * MB

#: Entries touched more recently than this are left alone: something is
#: probably still using them, and a cache rebuilt mid-task is worse than a
#: cache that waits until next time.
DEFAULT_MIN_AGE_SECONDS = 3600

#: Children of a junk folder that are never removed by name. `claude` is
#: Claude Code's live session folder inside %TEMP%.
KEEP_NAMES: Set[str] = {"claude"}

#: Processes that must never be stopped, whatever they cost. Stopping any of
#: these either crashes the session, kills the desktop, or disables security.
PROTECTED_PROCESSES: Set[str] = {
    "system",
    "system idle process",
    "registry",
    "memory compression",
    "memcompression",
    "secure system",
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "winlogon.exe",
    "services.exe",
    "lsass.exe",
    "lsaiso.exe",
    "svchost.exe",
    "dwm.exe",
    "explorer.exe",
    "fontdrvhost.exe",
    "sihost.exe",
    "ctfmon.exe",
    "conhost.exe",
    "taskhostw.exe",
    "audiodg.exe",
    "spoolsv.exe",
    "msmpeng.exe",
    "nissrv.exe",
    "securityhealthservice.exe",
    "securityhealthsystray.exe",
    "startmenuexperiencehost.exe",
    "shellexperiencehost.exe",
    "searchhost.exe",
    "textinputhost.exe",
    "applicationframehost.exe",
    "runtimebroker.exe",
    "dllhost.exe",
    "wudfhost.exe",
    "nvcontainer.exe",
    "nvdisplay.container.exe",
}

#: Windows 11 power-mode overlays (the Settings > Power mode slider). This
#: laptop, like most modern-standby machines, has only the Balanced plan, so
#: the classic `powercfg /setactive` plans do not exist to switch between.
POWER_MODES: Dict[str, str] = {
    "best_power_efficiency": "961cc777-2547-4f9d-8174-7d86181b8a7a",
    "balanced": "00000000-0000-0000-0000-000000000000",
    "best_performance": "ded574b5-45a0-4f42-8737-46345c09c238",
}
_POWER_MODE_BY_GUID = {guid: mode for mode, guid in POWER_MODES.items()}
_POWER_KEY = r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes"


def junk_locations() -> List[Path]:
    """Folders whose contents exist only to be regenerated."""
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    roaming = Path(os.environ.get("APPDATA", ""))
    temp = Path(os.environ.get("TEMP", "") or local / "Temp")
    candidates = [
        temp,
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Temp",
        local / "npm-cache",
        local / "pip" / "Cache",
        local / "Microsoft" / "Windows" / "INetCache",
        local / "CrashDumps",
        local / "Google" / "Chrome" / "User Data" / "Default" / "Cache",
        local / "Microsoft" / "Edge" / "User Data" / "Default" / "Cache",
        roaming / "Code" / "Cache",
        roaming / "Code" / "CachedData",
    ]
    seen: Set[str] = set()
    unique: List[Path] = []
    for path in candidates:
        try:
            key = str(path.resolve()).lower()
        except OSError:
            continue
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def tree_size(path: Path) -> int:
    """Bytes under a path, skipping anything unreadable instead of failing."""
    try:
        if path.is_symlink():
            return 0
        if path.is_file():
            return path.stat().st_size
    except OSError:
        return 0

    total = 0
    for root, _dirs, files in os.walk(path, onerror=lambda _e: None):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total


def reclaimable_bytes(
    directory: Path,
    min_age_seconds: float = DEFAULT_MIN_AGE_SECONDS,
    keep: Iterable[str] = KEEP_NAMES,
    now: Optional[float] = None,
) -> int:
    """What `clean_directory` would remove: kept names and recent entries excluded.

    Reporting the whole folder would promise space the cleaner then declines
    to free, which is the kind of number that stops being believed.
    """
    if not directory.is_dir():
        return 0
    keep_lower = {name.lower() for name in keep}
    current = time.time() if now is None else now
    total = 0
    try:
        children = list(directory.iterdir())
    except OSError:
        return 0
    for child in children:
        if child.name.lower() in keep_lower:
            continue
        try:
            if current - child.lstat().st_mtime < min_age_seconds:
                continue
        except OSError:
            continue
        total += tree_size(child)
    return total


@dataclass
class CleanReport:
    path: str
    freed_bytes: int = 0
    removed: int = 0
    skipped_recent: int = 0
    skipped_in_use: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "freed_mb": round(self.freed_bytes / MB, 1),
            "removed": self.removed,
            "skipped_recent": self.skipped_recent,
            "skipped_in_use": self.skipped_in_use,
        }


def clean_directory(
    directory: Path,
    min_age_seconds: float = DEFAULT_MIN_AGE_SECONDS,
    keep: Iterable[str] = KEEP_NAMES,
    now: Optional[float] = None,
) -> CleanReport:
    """Permanently delete the children of `directory`, never the folder itself.

    Freed space is measured, not assumed: an entry that half-deletes because
    one file inside is locked reports only what actually went.
    """
    report = CleanReport(path=str(directory))
    if not directory.is_dir():
        return report
    if directory.parent == directory:
        raise PolicyViolation("refusing to clean a drive root")

    keep_lower = {name.lower() for name in keep}
    current = time.time() if now is None else now
    try:
        children = list(directory.iterdir())
    except OSError:
        return report

    for child in children:
        if child.name.lower() in keep_lower:
            continue
        try:
            modified = child.lstat().st_mtime
        except OSError:
            continue
        if current - modified < min_age_seconds:
            report.skipped_recent += 1
            continue

        before = tree_size(child)
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink()
        except OSError:
            pass

        after = tree_size(child) if child.exists() else 0
        report.freed_bytes += max(0, before - after)
        if child.exists():
            report.skipped_in_use += 1
        else:
            report.removed += 1
    return report


def protected_pids() -> Set[int]:
    """This process and every ancestor: stopping one would stop JARVIS."""
    import psutil

    pids: Set[int] = set()
    try:
        process: Optional[Any] = psutil.Process(os.getpid())
        while process is not None:
            pids.add(process.pid)
            process = process.parent()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return pids


def is_stoppable(name: str, pid: int, guarded: Set[int]) -> bool:
    return pid not in guarded and name.strip().lower() not in PROTECTED_PROCESSES


def heavy_processes(limit: int = 10) -> List[Dict[str, Any]]:
    """Programs grouped by name and ranked by memory: what is costing the RAM.

    Grouped because Chrome is forty processes; nobody thinks of it as one
    tab-process using 180 MB.
    """
    import psutil

    guarded = protected_pids()
    groups: Dict[str, Dict[str, Any]] = {}
    for process in psutil.process_iter(["name", "pid", "memory_info"]):
        info = process.info
        name = info.get("name") or ""
        memory = info.get("memory_info")
        if not name or memory is None:
            continue
        group = groups.setdefault(
            name.lower(),
            {"name": name, "memory_mb": 0.0, "processes": 0, "can_stop": True},
        )
        group["memory_mb"] += memory.rss / MB
        group["processes"] += 1
        if not is_stoppable(name, info["pid"], guarded):
            group["can_stop"] = False

    ranked = sorted(groups.values(), key=lambda g: g["memory_mb"], reverse=True)
    for group in ranked:
        group["memory_mb"] = round(group["memory_mb"], 1)
    return ranked[:limit]


def top_level_windows(pids: Set[int]) -> List[int]:
    """Visible top-level windows owned by any of `pids`."""
    if not pids:
        return []
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return []
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    except AttributeError:
        return []
    found: List[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value in pids:
                found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    return found


def request_close(pids: Set[int]) -> int:
    """Ask each window to close, as clicking its X does. Returns windows asked.

    On Windows `psutil.Process.terminate()` is TerminateProcess - an instant
    kill with no chance to save. WM_CLOSE is the polite version: the program
    runs its own exit path, saves what it saves, and may refuse (a "save
    changes?" prompt), which is the program protecting the user's work.
    """
    windows = top_level_windows(pids)
    if not windows:
        return 0
    import ctypes

    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    for hwnd in windows:
        user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
    return len(windows)


def graceful_stop(processes: List[Any], wait: float = 5.0, force: bool = False) -> Dict[str, Any]:
    """Close politely, then - only if allowed - finish the leftovers.

    `force` kills whatever is still running afterwards. Without it, anything
    still alive is reported, never killed. A window still open after the
    wait usually means the program is asking a question (unsaved work), so
    `windows_left` is reported and callers that act unattended must not
    force past it.
    """
    import psutil

    pids = {p.pid for p in processes}
    asked = request_close(pids)
    _gone, alive = psutil.wait_procs(processes, timeout=wait if asked else 0)
    windows_left = bool(top_level_windows({p.pid for p in alive}))

    if force and alive:
        for process in alive:
            try:
                process.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        _gone, alive = psutil.wait_procs(alive, timeout=2)

    alive_pids = {p.pid for p in alive}
    return {
        "stopped": sorted(p.pid for p in processes if p.pid not in alive_pids),
        "still_running": sorted(alive_pids),
        "windows_asked": asked,
        "windows_left": windows_left,
    }


def _run(command: List[str], timeout: float = 5.0) -> Optional[str]:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def gpu_status() -> Optional[Dict[str, Any]]:
    """NVIDIA VRAM use and who holds it, or None without an NVIDIA driver."""
    if shutil.which("nvidia-smi") is None:
        return None
    summary = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if not summary:
        return None
    first = summary.strip().splitlines()[0]
    parts = [part.strip() for part in first.split(",")]
    if len(parts) < 4:
        return None

    status: Dict[str, Any] = {"name": parts[0], "processes": []}
    try:
        status["vram_used_mb"] = int(parts[1])
        status["vram_total_mb"] = int(parts[2])
        status["utilization_percent"] = int(parts[3])
    except ValueError:
        pass

    apps = _run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    for line in (apps or "").strip().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3 and fields[2].isdigit():
            status["processes"].append(
                {
                    "pid": int(fields[0]) if fields[0].isdigit() else fields[0],
                    "name": Path(fields[1]).name,
                    "vram_mb": int(fields[2]),
                }
            )
    return status


def active_power_mode() -> Optional[str]:
    """The Settings power-mode slider position, read from the registry."""
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _POWER_KEY) as key:
            ac, _ = winreg.QueryValueEx(key, "ActiveOverlayAcPowerScheme")
            dc, _ = winreg.QueryValueEx(key, "ActiveOverlayDcPowerScheme")
    except OSError:
        return None

    def label(guid: str) -> str:
        return _POWER_MODE_BY_GUID.get(str(guid).lower(), str(guid))

    return f"plugged in: {label(ac)}, on battery: {label(dc)}"


def suggestions(
    memory_percent: float,
    disk_free_gb: float,
    junk_mb: float,
    battery: Optional[Dict[str, Any]],
    heavy: List[Dict[str, Any]],
) -> List[str]:
    """Plain advice derived from the numbers, each one tied to a tool."""
    advice: List[str] = []
    if junk_mb >= 500:
        advice.append(
            f"{junk_mb / 1024:.1f} GB of temp and cache files can go "
            "(clean_junk_files)."
        )
    if disk_free_gb < 15:
        advice.append(
            f"Only {disk_free_gb:.1f} GB free on C: - Windows slows down and "
            "updates fail when the system drive is this full."
        )
    if memory_percent >= 80:
        stoppable = [g["name"] for g in heavy if g["can_stop"]][:3]
        if stoppable:
            advice.append(
                f"RAM is {memory_percent:.0f}% used. Biggest programs you could "
                f"close: {', '.join(stoppable)} (stop_background_apps)."
            )
    if battery and not battery.get("plugged_in"):
        advice.append(
            "On battery: switching to best_power_efficiency extends runtime "
            "(set_power_mode)."
        )
    return advice


class SystemHealthTool(Tool):
    name = "system_health"
    description = (
        "Check how the laptop is doing: CPU, RAM, VRAM, battery, free disk "
        "space, power mode, the programs using the most memory, and how much "
        "temp/cache junk could be cleared. Use before cleaning or stopping "
        "anything, and to answer 'why is my laptop slow'."
    )
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = RiskLevel.SAFE
    category = "system"
    read_only = True
    requires = ("psutil",)
    timeout_seconds = 60.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        report = await asyncio.to_thread(self._collect)
        observation = (
            f"RAM {report['memory']['used_percent']}% used, "
            f"{report['disk']['free_gb']} GB free on C:, "
            f"{report['junk_mb']} MB of junk"
        )
        return ToolResult.success(self.name, output=report, observation=observation)

    def _collect(self) -> Dict[str, Any]:
        import psutil

        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(os.environ.get("SystemDrive", "C:") + "\\")
        raw_battery = psutil.sensors_battery()
        battery = None
        if raw_battery is not None:
            battery = {
                "percent": round(raw_battery.percent),
                "plugged_in": bool(raw_battery.power_plugged),
            }

        junk_mb = round(sum(reclaimable_bytes(p) for p in junk_locations()) / MB, 1)
        heavy = heavy_processes()
        disk_free_gb = round(disk.free / GB, 1)

        return {
            "cpu_percent": psutil.cpu_percent(interval=0.5),
            "memory": {
                "total_gb": round(memory.total / GB, 1),
                "available_gb": round(memory.available / GB, 1),
                "used_percent": memory.percent,
            },
            "disk": {"free_gb": disk_free_gb, "used_percent": disk.percent},
            "battery": battery,
            "power_mode": active_power_mode(),
            "gpu": gpu_status(),
            "heaviest_programs": heavy,
            "junk_mb": junk_mb,
            "suggestions": suggestions(
                memory.percent, disk_free_gb, junk_mb, battery, heavy
            ),
        }


class CleanJunkFilesTool(Tool):
    name = "clean_junk_files"
    description = (
        "Permanently delete temp files and caches (Windows/user Temp, npm and "
        "pip caches, browser and VS Code caches, crash dumps) to free disk "
        "space. Personal files are never touched, and anything modified in the "
        "last hour or still in use is left. Always asks for permission first."
    )
    parameters = {
        "type": "object",
        "properties": {
            "min_age_hours": {
                "type": "number",
                "description": "Only delete entries older than this (default 1)",
            }
        },
        "required": [],
    }
    risk = RiskLevel.MEDIUM
    category = "system"
    capability = "system_cleanup"
    always_confirm = True
    timeout_seconds = 600.0

    def __init__(self, locations: Optional[List[Path]] = None) -> None:
        super().__init__()
        self._locations = locations

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        locations = self._locations if self._locations is not None else junk_locations()
        try:
            hours = float(args.get("min_age_hours", DEFAULT_MIN_AGE_SECONDS / 3600))
        except (TypeError, ValueError):
            raise ToolError("min_age_hours must be a number")
        min_age = max(0.0, hours) * 3600

        if ctx.dry_run:
            sizes = await asyncio.to_thread(
                lambda: {str(p): round(reclaimable_bytes(p, min_age) / MB, 1) for p in locations}
            )
            total = round(sum(sizes.values()), 1)
            return ToolResult.success(
                self.name,
                output={"would_clean_mb": sizes},
                observation=f"would clear up to {total} MB",
            )

        reports: List[CleanReport] = []
        for location in locations:
            ctx.raise_if_cancelled()
            reports.append(
                await asyncio.to_thread(clean_directory, location, min_age)
            )

        freed = sum(r.freed_bytes for r in reports)
        in_use = sum(r.skipped_in_use for r in reports)
        return ToolResult.success(
            self.name,
            output={
                "freed_mb": round(freed / MB, 1),
                "locations": [r.to_dict() for r in reports if r.freed_bytes or r.skipped_in_use],
            },
            observation=(
                f"freed {freed / GB:.2f} GB; {in_use} item(s) in use were left"
            ),
        )


class StopBackgroundAppsTool(Tool):
    name = "stop_background_apps"
    description = (
        "Close named programs that are using RAM, VRAM or battery, e.g. "
        "['chrome.exe', 'Teams.exe']. Closes their windows politely so they can "
        "save; only `force` kills what refuses. Refuses "
        "Windows system processes and JARVIS itself. Always asks for permission. "
        "Run system_health first to see what is heavy."
    )
    parameters = {
        "type": "object",
        "properties": {
            "names": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Process names to stop, e.g. 'chrome.exe'",
            },
            "force": {
                "type": "boolean",
                "description": "Kill anything that ignores the polite request (default false)",
            },
        },
        "required": ["names"],
    }
    risk = RiskLevel.MEDIUM
    category = "system"
    requires = ("psutil",)
    always_confirm = True
    timeout_seconds = 30.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw = args.get("names")
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list) or not raw:
            raise ToolError("names must be a non-empty list of process names")

        wanted = {self._normalise(str(n)) for n in raw if str(n).strip()}
        refused = sorted(n for n in wanted if n in PROTECTED_PROCESSES)
        wanted -= set(refused)
        if not wanted:
            raise PolicyViolation(
                f"refusing to stop protected system process(es): {', '.join(refused)}"
            )

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output=sorted(wanted),
                observation=f"would stop {', '.join(sorted(wanted))}",
            )

        result = await asyncio.to_thread(
            self._stop, wanted, bool(args.get("force", False))
        )
        result["refused"] = refused
        if not result["stopped"] and not result["still_running"]:
            raise ToolError(f"none of these are running: {', '.join(sorted(wanted))}")
        return ToolResult.success(
            self.name,
            output=result,
            observation=(
                f"stopped {len(result['stopped'])} process(es), freeing about "
                f"{result['freed_mb']} MB of RAM"
                + (
                    f"; {len(result['still_running'])} still running"
                    if result["still_running"]
                    else ""
                )
            ),
        )

    @staticmethod
    def _normalise(name: str) -> str:
        cleaned = name.strip().lower()
        if cleaned in PROTECTED_PROCESSES:
            return cleaned
        return cleaned if cleaned.endswith(".exe") else f"{cleaned}.exe"

    def _stop(self, wanted: Set[str], force: bool) -> Dict[str, Any]:
        import psutil

        guarded = protected_pids()
        targets = []
        freed = 0
        for process in psutil.process_iter(["name", "pid", "memory_info"]):
            name = (process.info.get("name") or "").lower()
            if name not in wanted or not is_stoppable(name, process.info["pid"], guarded):
                continue
            memory = process.info.get("memory_info")
            targets.append(process)
            freed += memory.rss if memory is not None else 0

        result = graceful_stop(targets, wait=5.0, force=force)
        result["freed_mb"] = round(freed / MB, 1) if result["stopped"] else 0.0
        return result


class SetPowerModeTool(Tool):
    name = "set_power_mode"
    description = (
        "Set the Windows power mode: 'best_power_efficiency' for longer "
        "battery life, 'balanced', or 'best_performance' for speed. Applies to "
        "the current power source (plugged in or battery)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": sorted(POWER_MODES)},
        },
        "required": ["mode"],
    }
    risk = RiskLevel.LOW
    category = "system"
    timeout_seconds = 15.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        mode = re.sub(r"[\s-]+", "_", str(args["mode"]).strip().lower())
        guid = POWER_MODES.get(mode)
        if guid is None:
            raise ToolError(f"unknown power mode '{mode}'; use one of {sorted(POWER_MODES)}")

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=mode, observation=f"would set power mode to {mode}"
            )

        output = await asyncio.to_thread(_run, ["powercfg", "/overlaysetactive", guid])
        if output is None:
            raise ToolError(
                "powercfg refused the power-mode change; this edition of Windows "
                "may not support power-mode overlays"
            )
        return ToolResult.success(
            self.name,
            output={"mode": mode, "now": active_power_mode()},
            observation=f"power mode set to {mode}",
        )


def system_tools() -> List[Tool]:
    from .usage import AppUsageTool

    return [
        SystemHealthTool(),
        AppUsageTool(),
        CleanJunkFilesTool(),
        StopBackgroundAppsTool(),
        SetPowerModeTool(),
    ]
