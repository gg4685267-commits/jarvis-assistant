"""Assembles the full tool catalog.

One place that knows what JARVIS can do. Adding a capability means writing a
Tool and listing it here — nothing else changes.
"""

from __future__ import annotations

from typing import List, Optional

from .answer import AnswerTool
from .base import Tool
from .browser.session import BrowserSession
from .apps import app_tools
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
from .computer.ui import ui_tools
from .documents import document_tools
from .summarize import SummarizeTool
from .computer.windows import (
    FocusWindowTool,
    GetActiveWindowTool,
    ListWindowsTool,
)
from .files.operations import (
    CopyFileTool,
    CreateDirectoryTool,
    CreateFileTool,
    DeleteFileTool,
    MoveFileTool,
    ReadFileTool,
    SearchFilesTool,
)
from .registry import ToolRegistry
from .system import system_tools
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
        *ui_tools(),
    ]


def file_tools() -> List[Tool]:
    return [
        SearchFilesTool(),
        ReadFileTool(),
        CreateDirectoryTool(),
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
    llm=None,
    perception=None,
) -> List[Tool]:
    """Every tool JARVIS can execute.

    `llm` and `perception` are injected because the tools that need them must
    use the same router and live world-state the rest of the system does.
    """
    tools = computer_tools() + file_tools() + terminal_tools() + document_tools()
    tools += system_tools()
    tools.append(SummarizeTool(llm=llm, perception=perception))
    tools.append(AnswerTool(llm=llm))
    from .make_document import MakeDocumentTool

    tools.append(MakeDocumentTool(llm=llm))
    from .music import PlayMusicTool

    from .ask_ai import AskAITool
    from .web_search import WebSearchTool
    from .device_control import DeviceControlTool
    from .macros import RunMacroTool
    from .whatsapp_desktop import WhatsAppDesktopSendTool

    # Music never needs the automation browser: it opens his default browser.
    tools.append(PlayMusicTool())
    from .whatsapp_file import WhatsAppDesktopSendFileTool

    from .hermes_delegate import HermesDelegateTool

    tools += [AskAITool(), RunMacroTool(), WhatsAppDesktopSendTool(), WhatsAppDesktopSendFileTool(),
              WebSearchTool(), DeviceControlTool(), HermesDelegateTool()]
    if include_browser:
        # App skills ride on the same browser session.
        tools += browser_tools(browser_session) + app_tools(browser_session)
    return tools


def build_registry(
    browser_session: Optional[BrowserSession] = None,
    include_browser: bool = True,
    llm=None,
    perception=None,
) -> ToolRegistry:
    """A registry populated with the full catalog."""
    registry = ToolRegistry()
    registry.register_all(
        all_tools(browser_session, include_browser, llm=llm, perception=perception)
    )
    return registry
