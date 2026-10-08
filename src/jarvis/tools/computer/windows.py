"""Window detection and focus."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from ...core.types import RiskLevel
from ..base import Tool, ToolContext, ToolError, ToolResult


def list_window_titles(visible_only: bool = True) -> List[str]:
    """Titles of open windows. Used by tools and by verification."""
    import pygetwindow

    try:
        windows = pygetwindow.getAllWindows()
    except Exception:
        return []

    titles = []
    for window in windows:
        title = (getattr(window, "title", "") or "").strip()
        if not title:
            continue
        if visible_only and not getattr(window, "visible", True):
            continue
        titles.append(title)
    return titles


def active_window_title() -> Optional[str]:
    import pygetwindow

    try:
        window = pygetwindow.getActiveWindow()
        return (getattr(window, "title", "") or "").strip() or None
    except Exception:
        return None


def active_window_process() -> Optional[str]:
    """Executable name of the program that owns the window in front."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        import psutil

        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return None
        pid = wt.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return psutil.Process(pid.value).name()
    except Exception:
        return None


def topmost_window(needle: str):
    """The highest window in stacking order whose title contains `needle` -
    after "open notepad", the one just opened, not an older Notepad holding
    some other file. Typing needs this; `find_window` prefers the shortest
    title, which can be exactly the wrong document."""
    import pygetwindow

    cleaned = (needle or "").strip().lower()
    if not cleaned:
        return None
    try:
        for window in pygetwindow.getAllWindows():  # EnumWindows order: top first
            if cleaned in (window.title or "").lower() and getattr(window, "visible", True):
                return window
    except Exception:
        return None
    return None


def find_window(needle: str):
    """Best matching window for a partial title, or None."""
    import pygetwindow

    cleaned = (needle or "").strip().lower()
    if not cleaned:
        return None

    try:
        windows = [w for w in pygetwindow.getAllWindows() if (w.title or "").strip()]
    except Exception:
        return None

    for window in windows:
        if window.title.strip().lower() == cleaned:
            return window

    matches = [w for w in windows if cleaned in w.title.lower()]
    return min(matches, key=lambda w: len(w.title)) if matches else None


class ListWindowsTool(Tool):
    name = "list_windows"
    description = "List the titles of all open windows on screen."
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = RiskLevel.SAFE
    category = "computer"
    read_only = True
    requires = ("win32gui",)

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        titles = list_window_titles()
        return ToolResult.success(
            self.name, output=titles, observation=f"{len(titles)} windows open"
        )


class GetActiveWindowTool(Tool):
    name = "get_active_window"
    description = "Get the title of the window currently in focus."
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = RiskLevel.SAFE
    category = "computer"
    read_only = True
    requires = ("win32gui",)

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        title = active_window_title()
        if title is None:
            raise ToolError("no active window detected")
        return ToolResult.success(
            self.name, output=title, observation=f"active window is {title!r}"
        )


class FocusWindowTool(Tool):
    name = "focus_window"
    description = (
        "Bring a window to the front by its title, or part of the title. "
        "Do this before sending keyboard input to a specific application."
    )
    parameters = {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Window title or fragment"}
        },
        "required": ["title"],
    }
    risk = RiskLevel.LOW
    category = "computer"
    requires = ("win32gui",)

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        needle = str(args["title"])

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=needle, observation=f"would focus {needle!r}"
            )

        window = find_window(needle)
        if window is None:
            available = list_window_titles()[:10]
            raise ToolError(
                f"no window matching {needle!r}. Open windows: {available}"
            )

        try:
            if getattr(window, "isMinimized", False):
                window.restore()
            window.activate()
        except Exception as e:
            # activate() is flaky on Windows when another app holds foreground
            try:
                window.minimize()
                window.restore()
            except Exception:
                raise ToolError(f"could not focus {window.title!r}: {e}")

        await asyncio.sleep(0.4)

        now_active = active_window_title()
        if now_active and needle.lower() not in now_active.lower():
            raise ToolError(
                f"tried to focus {needle!r} but {now_active!r} is in front"
            )

        return ToolResult.success(
            self.name,
            output=window.title,
            observation=f"focused {window.title!r}",
        )
