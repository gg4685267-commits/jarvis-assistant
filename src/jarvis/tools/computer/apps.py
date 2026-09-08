"""Application launch and termination."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...core.types import RiskLevel
from ..base import Tool, ToolContext, ToolError, ToolResult

#: Friendly names mapped to what actually launches them.
KNOWN_APPS: Dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "paint": "mspaint.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "powershell": "powershell.exe",
    "task manager": "taskmgr.exe",
    "control panel": "control.exe",
    "settings": "ms-settings:",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "firefox": "firefox.exe",
    "brave": "brave.exe",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "spotify": "spotify.exe",
    "discord": "discord.exe",
}


def resolve_app(name: str) -> Optional[str]:
    """Map a spoken app name to a launchable target."""
    cleaned = (name or "").strip().lower()
    if not cleaned:
        return None
    if cleaned in KNOWN_APPS:
        return KNOWN_APPS[cleaned]
    if shutil.which(cleaned):
        return cleaned
    for suffix in (".exe", ""):
        candidate = f"{cleaned}{suffix}"
        if shutil.which(candidate):
            return candidate
    return None


def find_start_menu_shortcut(name: str) -> Optional[Path]:
    """Look for a Start Menu shortcut matching the name."""
    cleaned = (name or "").strip().lower()
    if not cleaned:
        return None

    roots = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
        Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
    ]
    matches: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        try:
            for shortcut in root.rglob("*.lnk"):
                stem = shortcut.stem.lower()
                if stem == cleaned:
                    return shortcut
                if cleaned in stem:
                    matches.append(shortcut)
        except OSError:
            continue

    return min(matches, key=lambda p: len(p.stem)) if matches else None


class OpenApplicationTool(Tool):
    name = "open_application"
    description = (
        "Launch an application by name ('notepad', 'chrome'), or open a FILE "
        "with whatever program handles it - a PDF, a document, an image. Give "
        "the full path to open a file."
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Application name, or the full path of a file to open",
            },
            "arguments": {
                "type": "string",
                "description": "Optional command line arguments",
            },
        },
        "required": ["name"],
    }
    risk = RiskLevel.LOW
    category = "computer"
    timeout_seconds = 20.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args["name"]).strip()
        extra = str(args.get("arguments") or "").strip()

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=name, observation=f"would open {name}"
            )

        # A path to an existing file means "open this document", which is a
        # different job from launching a program: the OS already knows which
        # application handles it, and asking it is more reliable than guessing.
        document = Path(name).expanduser()
        if document.is_file():
            try:
                os.startfile(str(document))  # noqa: S606 - a user-named file
            except OSError as e:
                raise ToolError(f"could not open {document.name}: {e}")

            await asyncio.sleep(1.5)
            return ToolResult.success(
                self.name,
                output={"opened": str(document), "kind": "document"},
                observation=(
                    f"opened {document.name} in its default application"
                ),
            )

        target = resolve_app(name)
        launched_via = "path"

        if target is None:
            shortcut = find_start_menu_shortcut(name)
            if shortcut is None:
                raise ToolError(
                    f"could not find an application named '{name}'. "
                    "Try the exact name as it appears in the Start Menu."
                )
            target = str(shortcut)
            launched_via = "start menu"

        try:
            if target.endswith(".lnk") or target.startswith("ms-settings:"):
                os.startfile(target)  # noqa: S606 - resolved from a known list
            else:
                command = [target] + (extra.split() if extra else [])
                subprocess.Popen(
                    command,
                    shell=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except FileNotFoundError:
            raise ToolError(f"'{target}' could not be launched (not found)")
        except OSError as e:
            raise ToolError(f"could not launch '{name}': {e}")

        # Give the window a moment to appear so verification can observe it.
        await asyncio.sleep(1.2)

        return ToolResult.success(
            self.name,
            output={"app": name, "target": target},
            observation=f"launched {name} via {launched_via}",
        )


class CloseApplicationTool(Tool):
    name = "close_application"
    description = (
        "Close a running application by name. Asks for confirmation because "
        "unsaved work may be lost."
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Application or process name"},
            "force": {
                "type": "boolean",
                "description": "Force kill without letting it save (default false)",
            },
        },
        "required": ["name"],
    }
    risk = RiskLevel.MEDIUM
    category = "computer"
    requires = ("psutil",)
    always_confirm = True

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        import psutil

        name = str(args["name"]).strip().lower()
        force = bool(args.get("force", False))
        target = name if name.endswith(".exe") else f"{name}.exe"

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=name, observation=f"would close {name}"
            )

        closed = []
        for process in psutil.process_iter(["name", "pid"]):
            process_name = (process.info.get("name") or "").lower()
            if process_name != target and name not in process_name:
                continue
            try:
                process.kill() if force else process.terminate()
                closed.append(process.info["pid"])
            except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
                self.logger.debug(f"Could not close pid {process.info['pid']}: {e}")

        if not closed:
            raise ToolError(f"no running process matching '{name}'")

        await asyncio.sleep(0.6)
        return ToolResult.success(
            self.name,
            output={"closed_pids": closed},
            observation=f"closed {len(closed)} process(es) named {name}",
        )


class ListProcessesTool(Tool):
    name = "list_processes"
    description = "List currently running applications with visible windows."
    parameters = {
        "type": "object",
        "properties": {
            "filter": {"type": "string", "description": "Optional name filter"}
        },
        "required": [],
    }
    risk = RiskLevel.SAFE
    category = "computer"
    read_only = True
    requires = ("psutil",)

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        import psutil

        needle = str(args.get("filter") or "").strip().lower()
        seen = {}
        for process in psutil.process_iter(["name", "pid"]):
            process_name = process.info.get("name") or ""
            if needle and needle not in process_name.lower():
                continue
            seen.setdefault(process_name, process.info["pid"])

        names = sorted(seen)
        return ToolResult.success(
            self.name,
            output=names,
            observation=f"{len(names)} matching process names",
        )
