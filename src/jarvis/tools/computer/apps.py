"""Application launch and termination."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...core.types import RiskLevel
from ..base import Tool, ToolContext, ToolError, ToolResult
from . import open_targets

#: Friendly names mapped to what actually launches them.
KNOWN_APPS: Dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "paint": "mspaint.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    # What people actually say (2026-10-04: "open file manager" failed).
    "file manager": "explorer.exe",
    "files": "explorer.exe",
    "my files": "explorer.exe",
    "my computer": "explorer.exe",
    "this pc": "explorer.exe",
    "windows explorer": "explorer.exe",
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
    # Two Teams are installed side by side: the Start Menu shortcut starts the
    # retired "classic" Teams, which only shows an error window (2026-10-08).
    # The new one is a Store app with a fixed package name.
    "teams": r"shell:AppsFolder\MSTeams_8wekyb3d8bbwe!MSTeams",
    "microsoft teams": r"shell:AppsFolder\MSTeams_8wekyb3d8bbwe!MSTeams",
    "ms teams": r"shell:AppsFolder\MSTeams_8wekyb3d8bbwe!MSTeams",
    "discord": "discord.exe",
}


_TABS = re.compile(r"\btabs?\b|\bbrowser(?:s| windows?)?\b")
#: Default-browser ProgId (Windows' "UserChoice") -> its process.
_BROWSER_EXES = {"msedgehtm": "msedge.exe", "chromehtml": "chrome.exe", "firefoxurl": "firefox.exe",
                 "bravehtml": "brave.exe", "operastable": "opera.exe"}


def default_browser_exe() -> str:
    """The process of the user's default browser (Edge on Gautam's laptop)."""
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice",
        )
        prog_id = str(winreg.QueryValueEx(key, "ProgId")[0]).lower()
    except Exception:
        return "msedge.exe"
    for prefix, exe in _BROWSER_EXES.items():
        if prog_id.startswith(prefix):
            return exe
    return "msedge.exe"


def resolve_app(name: str) -> Optional[str]:
    """Map a spoken app name to a launchable target."""
    cleaned = (name or "").strip().lower()
    if not cleaned:
        return None
    if cleaned in KNOWN_APPS:
        known = KNOWN_APPS[cleaned]
        # The full path, so a `code.CMD` launcher is recognised as a script.
        if known.startswith(("ms-settings:", "shell:")):
            return known
        # Only a launcher script needs its full path, so `launch` can see it
        # is a script; a program keeps its plain name.
        found = shutil.which(known)
        return found if found and found.lower().endswith((".cmd", ".bat")) else known
    for suffix in ("", ".exe"):
        candidate = f"{cleaned}{suffix}"
        found = shutil.which(candidate)
        if found:
            return found if found.lower().endswith((".cmd", ".bat")) else candidate
    return None


def launch_target(name: str) -> Optional[str]:
    """Something launchable for an app name: a path, a .lnk, or None."""
    target = resolve_app(name)
    if target is None:
        shortcut = find_start_menu_shortcut(name)
        target = str(shortcut) if shortcut is not None else None
    return target


def launch(target: str, args: Sequence[str] = ()) -> None:
    """Start `target` with `args`, the way its kind needs.

    - `code.CMD` / `cursor.CMD` (editor command-line launchers) are scripts:
      CreateProcess cannot start them directly, so they run under cmd.exe with
      no console window. Measured 2026-10-08: "open vs code" and "open cursor"
      both failed with "could not be launched (not found)".
    - Shortcuts and ms-settings pages go through the shell.
    - Anything else is a program. Programs known to the shell's App Paths but
      not on PATH (chrome.exe, winword.exe) fall back to the shell too.
    """
    lowered = target.lower()
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if lowered.startswith("shell:"):
        subprocess.Popen(["explorer.exe", target], **quiet)
        return
    if lowered.endswith((".cmd", ".bat")):
        subprocess.Popen(
            ["cmd.exe", "/c", target, *args],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            **quiet,
        )
        return
    if lowered.endswith(".lnk") or lowered.startswith("ms-settings:"):
        if args:
            os.startfile(target, arguments=subprocess.list2cmdline(list(args)))  # noqa: S606
        else:
            os.startfile(target)  # noqa: S606 - resolved from a known list
        return
    try:
        subprocess.Popen([target, *args], shell=False, **quiet)
    except FileNotFoundError:
        if args:
            os.startfile(target, arguments=subprocess.list2cmdline(list(args)))  # noqa: S606
        else:
            os.startfile(target)  # noqa: S606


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


#: Microsoft Store apps (WhatsApp, Calculator, ...) have no .exe on PATH and
#: no Start Menu .lnk, so only Windows' own app list knows them. Reading it
#: takes PowerShell ~1 s, so it is cached; five minutes picks up new installs.
_STORE_TTL_SECONDS = 300.0
_store_cache: Tuple[float, List[Tuple[str, str]]] = (0.0, [])


def match_store_app(name: str, apps: Sequence[Tuple[str, str]]) -> Optional[str]:
    """The AppID whose title is `name`, else the shortest title with a word
    starting with it ("calc" -> Calculator). One or two letters never match
    partially: "x" is not Xbox."""
    cleaned = (name or "").strip().lower()
    if not cleaned:
        return None
    for title, app_id in apps:
        if title.lower() == cleaned:
            return app_id
    if len(cleaned) < 3:
        return None
    partial = [
        (title, app_id)
        for title, app_id in apps
        if any(word.startswith(cleaned) for word in title.lower().split())
    ]
    return min(partial, key=lambda p: len(p[0]))[1] if partial else None


def _load_store_apps() -> List[Tuple[str, str]]:
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        data = json.loads(done.stdout or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    if isinstance(data, dict):
        data = [data]
    return [
        (str(entry["Name"]), str(entry["AppID"]))
        for entry in data
        if isinstance(entry, dict) and entry.get("Name") and entry.get("AppID")
    ]


def find_store_app(name: str) -> Optional[str]:
    """The AppID of an installed Store app called `name`, or None."""
    global _store_cache
    loaded_at, apps = _store_cache
    if time.monotonic() - loaded_at > _STORE_TTL_SECONDS:
        apps = _load_store_apps()
        _store_cache = (time.monotonic(), apps)
    return match_store_app(name, apps)


def find_web_app(name: str) -> Any:
    """A website from the web-app catalog (tools/apps/catalog.py) by its
    exact name or alias - never by a name merely containing it."""
    from ..apps.catalog import ALIASES, APPS

    key = " ".join((name or "").lower().split())
    return APPS.get(ALIASES.get(key, key))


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

        try:
            understood = open_targets.understand(name, launch_target)
        except open_targets.NothingToOpen as e:
            raise ToolError(str(e))
        if understood is not None:
            return await self._open_understood(understood)

        target = resolve_app(name)
        launched_via = "path"

        if target is None:
            shortcut = find_start_menu_shortcut(name)
            if shortcut is not None:
                target = str(shortcut)
                launched_via = "start menu"

        if target is None:
            # An installed Store app wins over the website of the same name:
            # "open whatsapp" means the desktop app, not WhatsApp Web.
            app_id = find_store_app(name)
            if app_id is not None:
                return await self._open_store_app(name, app_id)
            # Nothing installed by that name, but it is a website people
            # say like an app: "open youtube".
            site = find_web_app(name)
            if site is not None:
                return await self._open_website(site)
            raise ToolError(
                f"could not find an application named '{name}'. "
                "Try the exact name as it appears in the Start Menu."
            )

        try:
            launch(target, extra.split() if extra else ())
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

    async def _open_understood(self, request: "open_targets.OpenRequest") -> ToolResult:
        try:
            if request.kind == "folder":
                launch("explorer.exe", [request.target])
            elif request.kind == "file":
                os.startfile(request.target)  # noqa: S606 - found on the user's disk
            elif request.kind == "in_app":
                launch(request.app, [request.target])
            else:  # settings
                launch(request.target)
        except OSError as e:
            raise ToolError(f"could not open {request.label}: {e}")
        await asyncio.sleep(1.2)
        return ToolResult.success(
            self.name,
            output={"opened": request.target, "kind": request.kind},
            observation=f"opened {request.label}",
        )

    async def _open_store_app(self, name: str, app_id: str) -> ToolResult:
        try:
            subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app_id}"])
        except OSError as e:
            raise ToolError(f"could not launch '{name}': {e}")
        await asyncio.sleep(1.2)
        return ToolResult.success(
            self.name,
            output={"app": name, "target": app_id, "kind": "store app"},
            observation=f"launched {name} (Store app)",
        )

    async def _open_website(self, site: Any) -> ToolResult:
        try:
            os.startfile(site.home)  # noqa: S606 - a URL from the fixed catalog
        except OSError as e:
            raise ToolError(f"could not open {site.name} in the browser: {e}")
        await asyncio.sleep(1.2)
        return ToolResult.success(
            self.name,
            output={"app": site.name, "target": site.home, "kind": "website"},
            observation=f"opened {site.name} in the browser",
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

        from ..system.maintenance import graceful_stop, is_stoppable, protected_pids

        name = str(args["name"]).strip().lower()
        force = bool(args.get("force", False))
        # "close all the tabs (rather than the terminal)" means his browser -
        # it used to look for a program literally called "all the tabs".
        if _TABS.search(name):
            name = default_browser_exe()[:-4]
        # "vs code" is Code.exe: the spoken name and the process name differ,
        # and KNOWN_APPS already knows the mapping.
        known = KNOWN_APPS.get(name, name)
        stem = known[:-4] if known.endswith(".exe") else known
        target = f"{stem}.exe"

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=name, observation=f"would close {name}"
            )

        guarded = protected_pids()
        matches = []
        for process in psutil.process_iter(["name", "pid"]):
            process_name = (process.info.get("name") or "").lower()
            if process_name != target and name not in process_name:
                continue
            if not is_stoppable(process_name, process.info["pid"], guarded):
                continue
            matches.append(process)

        if not matches:
            raise ToolError(f"no running process matching '{name}'")

        # Close the windows first, as the X button does, so the program can
        # save; `force` then finishes anything that is still running.
        outcome = await asyncio.to_thread(graceful_stop, matches, 5.0, force)
        closed = outcome["stopped"]
        if not closed:
            raise ToolError(
                f"{name} did not close - it may be asking to save something"
            )

        return ToolResult.success(
            self.name,
            output={"closed_pids": closed, "still_running": outcome["still_running"]},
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
