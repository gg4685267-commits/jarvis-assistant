"""Real hardware tests: these actually open windows, type, and move the mouse.

Opt in with `pytest -m hardware`. They are excluded by default because they
take over the machine while running.

Everything here is verified independently: after typing into Notepad the test
reads the text back through the clipboard rather than trusting the tool's
return value.
"""

from __future__ import annotations

import asyncio

import pytest
import pytest_asyncio

from jarvis.core.types import RiskLevel
from jarvis.permissions.confirmation import PermissionManager
from jarvis.permissions.policy import PermissionLevel, PermissionPolicy
from jarvis.tools.base import ToolContext
from jarvis.tools.computer.apps import CloseApplicationTool, OpenApplicationTool
from jarvis.tools.computer.input import (
    ClipboardTool,
    MouseMoveTool,
    PressKeysTool,
    ScreenshotTool,
    TypeTextTool,
)
from jarvis.tools.computer.windows import (
    FocusWindowTool,
    ListWindowsTool,
    active_window_title,
    list_window_titles,
)
from jarvis.tools.registry import ToolRegistry
from jarvis.tools.runner import ToolRunner
from jarvis.verification.verifier import VerificationOutcome, Verifier

pytestmark = pytest.mark.hardware


@pytest.fixture
def runner():
    registry = ToolRegistry()
    registry.register_all(
        [
            OpenApplicationTool(),
            CloseApplicationTool(),
            FocusWindowTool(),
            ListWindowsTool(),
            TypeTextTool(),
            PressKeysTool(),
            MouseMoveTool(),
            ScreenshotTool(),
            ClipboardTool(),
        ]
    )
    return ToolRunner(
        registry=registry,
        policy=PermissionPolicy(PermissionLevel.STANDARD),
        permissions=PermissionManager(confirmation_handler=lambda r: True),
    )


@pytest_asyncio.fixture
async def notepad(runner):
    """Open Notepad for a test and close it afterwards, whatever happens."""
    await runner.execute("open_application", {"name": "notepad"})
    await asyncio.sleep(1.0)
    yield
    await runner.execute("close_application", {"name": "notepad", "force": True})
    await asyncio.sleep(0.5)


@pytest.mark.asyncio
async def test_list_windows_sees_real_windows(runner):
    result = await runner.execute("list_windows", {})

    assert result.ok
    assert len(result.output) > 0, "there should be at least one window open"


@pytest.mark.asyncio
async def test_open_application_actually_opens_notepad(runner):
    try:
        result = await runner.execute("open_application", {"name": "notepad"})
        assert result.ok, result.error

        await asyncio.sleep(1.2)
        titles = [t.lower() for t in list_window_titles()]
        assert any("notepad" in t for t in titles), (
            f"no Notepad window found; open windows: {titles[:10]}"
        )
    finally:
        await runner.execute("close_application", {"name": "notepad", "force": True})
        await asyncio.sleep(0.5)


@pytest.mark.asyncio
async def test_close_application_actually_closes_it(runner):
    import psutil

    await runner.execute("open_application", {"name": "notepad"})
    await asyncio.sleep(1.2)

    result = await runner.execute("close_application", {"name": "notepad", "force": True})
    assert result.ok, result.error

    await asyncio.sleep(0.8)
    running = [
        p for p in psutil.process_iter(["name"]) if p.info["name"] == "notepad.exe"
    ]
    assert not running, "notepad.exe is still running after close"


@pytest.mark.asyncio
async def test_focus_and_type_reaches_the_real_window(runner, notepad):
    """Type into Notepad, then read it back via select-all + copy."""
    focused = await runner.execute("focus_window", {"title": "Notepad"})
    assert focused.ok, focused.error

    marker = "jarvis hardware test 12345"
    typed = await runner.execute("type_text", {"text": marker})
    assert typed.ok, typed.error
    await asyncio.sleep(0.6)

    # Independently confirm the text landed, rather than trusting type_text.
    await runner.execute("clipboard", {"action": "write", "text": "sentinel"})
    await runner.execute("press_keys", {"keys": "ctrl+a"})
    await asyncio.sleep(0.2)
    await runner.execute("press_keys", {"keys": "ctrl+c"})
    await asyncio.sleep(0.5)

    clipboard = await runner.execute("clipboard", {"action": "read"})
    # Case-insensitive on purpose: modern Notepad autocapitalises the first
    # letter of a line, so an exact match would fail on the editor's behaviour
    # rather than on anything type_text got wrong.
    assert marker.lower() in str(clipboard.output).lower(), (
        f"expected {marker!r} in the document, clipboard held {clipboard.output!r}"
    )


@pytest.mark.asyncio
async def test_focus_window_fails_honestly_for_missing_window(runner):
    result = await runner.execute(
        "focus_window", {"title": "no such window zzzqqq"}
    )

    assert not result.ok
    assert "no window matching" in result.error


@pytest.mark.asyncio
async def test_mouse_move_reaches_the_requested_position(runner):
    import pyautogui

    result = await runner.execute("mouse_move", {"x": 400, "y": 300, "duration": 0.1})
    assert result.ok, result.error

    # The pointer can still be settling when the call returns - an animated
    # move, or another window grabbing focus, leaves it briefly short of the
    # target. Poll rather than sample once, so this asserts "the mouse got
    # there" instead of "the mouse got there within one scheduler tick".
    for _ in range(20):
        x, y = pyautogui.position()
        if abs(x - 400) <= 2 and abs(y - 300) <= 2:
            break
        await asyncio.sleep(0.05)

    assert abs(x - 400) <= 2 and abs(y - 300) <= 2, f"pointer ended at ({x}, {y})"


@pytest.mark.asyncio
async def test_mouse_move_rejects_offscreen_coordinates(runner):
    result = await runner.execute("mouse_move", {"x": 99999, "y": 99999})

    assert not result.ok
    assert "outside the screen" in result.error


@pytest.mark.asyncio
async def test_screenshot_writes_a_real_png(runner, tmp_path):
    target = tmp_path / "shot.png"

    result = await runner.execute("screenshot", {"path": str(target)})

    assert result.ok, result.error
    assert target.is_file()
    assert target.stat().st_size > 1000, "png looks too small to be a real capture"
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "not a valid PNG header"

    verification = Verifier().verify("screenshot", {"path": str(target)}, result)
    assert verification.outcome == VerificationOutcome.CONFIRMED


@pytest.mark.asyncio
async def test_clipboard_round_trip(runner):
    marker = "jarvis clipboard check 98765"

    write = await runner.execute("clipboard", {"action": "write", "text": marker})
    assert write.ok, write.error

    read = await runner.execute("clipboard", {"action": "read"})
    assert read.output == marker


@pytest.mark.asyncio
async def test_verifier_confirms_focus_against_the_real_desktop(runner, notepad):
    result = await runner.execute("focus_window", {"title": "Notepad"})
    assert result.ok

    verification = Verifier().verify("focus_window", {"title": "Notepad"}, result)

    assert verification.confirmed, (
        f"verifier disagreed; active window is {active_window_title()!r}"
    )
