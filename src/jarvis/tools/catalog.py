"""Assembles the full tool catalog.

One place that knows what JARVIS can do. Adding a capability means writing a
Tool and listing it here — nothing else changes.
"""

from __future__ import annotations

from typing import List, Optional

from .base import Tool
from .browser.session import BrowserSession
from .browser.tools import browser_tools
from .computer.apps import (
    CloseApplicationTool,
    ListProcessesTool,
    OpenApplicationTool,
)
from .computer.input import (
    ClipboardTool,
    MouseClickTool,
    MouseMoveTool,
    PressKeysTool,
    ScreenshotTool,
    TypeTextTool,
)
from .computer.windows import (
    FocusWindowTool,
    GetActiveWindowTool,
    ListWindowsTool,
)
from .files.operations import (
    CopyFileTool,
    CreateFileTool,
    DeleteFileTool,
    MoveFileTool,
    ReadFileTool,
    SearchFilesTool,
)
from .registry import ToolRegistry
from .terminal.powershell import RunPowerShellTool


def computer_tools() -> List[Tool]:
    return [
        OpenApplicationTool(),
        CloseApplicationTool(),
        ListProcessesTool(),
        ListWindowsTool(),
        GetActiveWindowTool(),
        FocusWindowTool(),
        TypeTextTool(),
        PressKeysTool(),
        MouseMoveTool(),
        MouseClickTool(),
        ScreenshotTool(),
        ClipboardTool(),
    ]


def file_tools() -> List[Tool]:
    return [
        SearchFilesTool(),
        ReadFileTool(),
        CreateFileTool(),
        CopyFileTool(),
        MoveFileTool(),
        DeleteFileTool(),
    ]


def terminal_tools() -> List[Tool]:
    return [RunPowerShellTool()]


def all_tools(
    browser_session: Optional[BrowserSession] = None,
    include_browser: bool = True,
) -> List[Tool]:
    """Every tool JARVIS can execute."""
    tools = computer_tools() + file_tools() + terminal_tools()
    if include_browser:
        tools += browser_tools(browser_session)
    return tools


def build_registry(
    browser_session: Optional[BrowserSession] = None,
    include_browser: bool = True,
) -> ToolRegistry:
    """A registry populated with the full catalog."""
    registry = ToolRegistry()
    registry.register_all(all_tools(browser_session, include_browser))
    return registry
