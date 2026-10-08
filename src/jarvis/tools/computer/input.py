"""Keyboard, mouse, screenshot, and clipboard.

Keyboard and mouse input go wherever focus happens to be, so these are MEDIUM
risk rather than LOW: typing into the wrong window is not harmless.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict

from ...core.types import RiskLevel
from ..base import Tool, ToolContext, ToolError, ToolResult

#: Keys pyautogui accepts, restricted to a sane set for hotkeys.
MODIFIERS = {"ctrl", "alt", "shift", "win", "command", "option"}


def _pyautogui():
    import pyautogui

    # A hard stop: slamming the pointer into a corner aborts runaway automation.
    pyautogui.FAILSAFE = True
    return pyautogui


#: Programs whose window turns typed text into commands. Typing into one by
#: accident is the worst thing a keyboard tool can do, so it needs the window
#: named explicitly.
TERMINALS = frozenset({
    "windowsterminal.exe", "openconsole.exe", "conhost.exe", "cmd.exe",
    "powershell.exe", "pwsh.exe", "wt.exe", "mintty.exe", "bash.exe", "wsl.exe",
})


class TypeTextTool(Tool):
    name = "type_text"
    description = (
        "Type text with the keyboard into a window. Name the window ('Notepad', "
        "'Word') so the text cannot land anywhere else; without a name it types "
        "into the window in front, and never into a terminal."
    )
    parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "Text to type"},
            "window": {
                "type": "string",
                "description": "Title (or part of it) of the window to type into",
            },
            "interval": {
                "type": "number",
                "description": "Seconds between keystrokes (default 0.01)",
            },
        },
        "required": ["text"],
    }
    risk = RiskLevel.MEDIUM
    category = "computer"
    requires = ("pyautogui",)
    timeout_seconds = 60.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        from .windows import active_window_process, active_window_title

        text = str(args["text"])
        interval = float(args.get("interval", 0.01))
        wanted = str(args.get("window") or "").strip()
        if wanted and not ctx.dry_run:
            await self._bring_forward(wanted)
        target = active_window_title() or "unknown window"
        process = (active_window_process() or "").lower()
        if not wanted and process in TERMINALS:
            raise ToolError(
                f"the window in front is a terminal ({target!r}); I will not type "
                "into it unless it is named"
            )

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output=text,
                observation=f"would type {len(text)} chars into {target!r}",
            )

        pyautogui = _pyautogui()
        await asyncio.get_running_loop().run_in_executor(
            None, lambda: pyautogui.write(text, interval=interval)
        )

        return ToolResult.success(
            self.name,
            output={"typed": len(text)},
            observation=f"typed {len(text)} characters into {target!r}",
        )


    @staticmethod
    async def _bring_forward(wanted: str) -> None:
        """Focus the named window and confirm it is in front, or type nothing."""
        from .windows import active_window_title, topmost_window

        if wanted.lower() in (active_window_title() or "").lower():
            return  # already in front: the usual case right after opening it
        window = topmost_window(wanted)
        if window is None:
            raise ToolError(f"no window titled like {wanted!r} to type into")
        try:
            if getattr(window, "isMinimized", False):
                window.restore()
            window.activate()
        except Exception:
            pass  # activation can raise even when it worked; the check decides
        await asyncio.sleep(0.3)
        front = active_window_title() or ""
        if wanted.lower() not in front.lower():
            raise ToolError(f"could not bring {wanted!r} to the front (in front: {front!r}); typed nothing")


class PressKeysTool(Tool):
    name = "press_keys"
    description = (
        "Press a key or key combination, for example 'enter', 'ctrl+s', "
        "'alt+tab', 'ctrl+shift+escape'."
    )
    parameters = {
        "type": "object",
        "properties": {
            "keys": {
                "type": "string",
                "description": "Key or combination joined by '+'",
            }
        },
        "required": ["keys"],
    }
    risk = RiskLevel.MEDIUM
    category = "computer"
    requires = ("pyautogui",)

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        from .windows import active_window_title

        combo = str(args["keys"]).strip().lower()
        parts = [p.strip() for p in combo.split("+") if p.strip()]
        if not parts:
            raise ToolError("no keys given")

        target = active_window_title() or "unknown window"

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=combo, observation=f"would press {combo}"
            )

        pyautogui = _pyautogui()
        loop = asyncio.get_running_loop()

        try:
            if len(parts) == 1:
                await loop.run_in_executor(None, pyautogui.press, parts[0])
            else:
                await loop.run_in_executor(None, lambda: pyautogui.hotkey(*parts))
        except Exception as e:
            raise ToolError(f"could not press {combo!r}: {e}")

        return ToolResult.success(
            self.name,
            output=combo,
            observation=f"pressed {combo} in {target!r}",
        )


class MouseMoveTool(Tool):
    name = "mouse_move"
    description = "Move the mouse pointer to absolute screen coordinates."
    parameters = {
        "type": "object",
        "properties": {
            "x": {"type": "integer", "description": "X coordinate"},
            "y": {"type": "integer", "description": "Y coordinate"},
            "duration": {
                "type": "number",
                "description": "Seconds for the movement (default 0.2)",
            },
        },
        "required": ["x", "y"],
    }
    risk = RiskLevel.LOW
    category = "computer"
    requires = ("pyautogui",)

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        pyautogui = _pyautogui()
        width, height = pyautogui.size()
        x, y = int(args["x"]), int(args["y"])

        if not (0 <= x < width and 0 <= y < height):
            raise ToolError(
                f"({x}, {y}) is outside the screen ({width}x{height})"
            )

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=(x, y), observation=f"would move to ({x}, {y})"
            )

        duration = float(args.get("duration", 0.2))
        await asyncio.get_running_loop().run_in_executor(
            None, lambda: pyautogui.moveTo(x, y, duration=duration)
        )

        actual = pyautogui.position()
        return ToolResult.success(
            self.name,
            output={"x": actual.x, "y": actual.y},
            observation=f"pointer at ({actual.x}, {actual.y})",
        )


class MouseClickTool(Tool):
    name = "mouse_click"
    description = (
        "Click the mouse, optionally at specific coordinates. Clicking blind "
        "is risky, so prefer taking a screenshot first to confirm the target."
    )
    parameters = {
        "type": "object",
        "properties": {
            "x": {"type": "integer", "description": "Optional X coordinate"},
            "y": {"type": "integer", "description": "Optional Y coordinate"},
            "button": {
                "type": "string",
                "enum": ["left", "right", "middle"],
                "description": "Which button (default left)",
            },
            "clicks": {"type": "integer", "description": "Number of clicks (default 1)"},
        },
        "required": [],
    }
    risk = RiskLevel.MEDIUM
    category = "computer"
    requires = ("pyautogui",)

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        from .windows import active_window_title

        pyautogui = _pyautogui()
        button = str(args.get("button", "left"))
        clicks = int(args.get("clicks", 1))

        if button not in ("left", "right", "middle"):
            raise ToolError(f"unknown mouse button {button!r}")
        if not 1 <= clicks <= 3:
            raise ToolError("clicks must be between 1 and 3")

        x, y = args.get("x"), args.get("y")
        if x is not None and y is not None:
            width, height = pyautogui.size()
            x, y = int(x), int(y)
            if not (0 <= x < width and 0 <= y < height):
                raise ToolError(f"({x}, {y}) is outside the screen")
        else:
            x = y = None

        where = f"({x}, {y})" if x is not None else "current position"

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output=where,
                observation=f"would {button}-click at {where}",
            )

        await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: pyautogui.click(x=x, y=y, clicks=clicks, button=button),
        )
        await asyncio.sleep(0.3)

        return ToolResult.success(
            self.name,
            output={"x": x, "y": y, "button": button, "clicks": clicks},
            observation=(
                f"{button}-clicked at {where}; "
                f"active window is {active_window_title()!r}"
            ),
        )


class ScreenshotTool(Tool):
    name = "screenshot"
    description = (
        "Capture the screen to a PNG file and return its path. Use this to see "
        "what is on screen before clicking."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Optional output file path"}
        },
        "required": [],
    }
    risk = RiskLevel.LOW
    category = "computer"
    requires = ("mss",)

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        from datetime import datetime

        import mss
        import mss.tools

        raw_path = args.get("path")
        if raw_path:
            target = Path(raw_path)
        else:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            target = Path("data/screenshots") / f"screen-{stamp}.png"

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=str(target), observation="would capture screen"
            )

        target.parent.mkdir(parents=True, exist_ok=True)

        def capture() -> tuple[int, int]:
            with mss.MSS() as sct:
                monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                shot = sct.grab(monitor)
                mss.tools.to_png(shot.rgb, shot.size, output=str(target))
                return shot.size.width, shot.size.height

        width, height = await asyncio.get_running_loop().run_in_executor(None, capture)

        if not target.is_file():
            raise ToolError("screenshot file was not written")

        return ToolResult.success(
            self.name,
            output={"path": str(target), "width": width, "height": height},
            observation=f"captured {width}x{height} screenshot to {target.name}",
        )


class ClipboardTool(Tool):
    name = "clipboard"
    description = "Read the clipboard, or write text to it."
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["read", "write"],
                "description": "Whether to read or write",
            },
            "text": {"type": "string", "description": "Text to write (write only)"},
        },
        "required": ["action"],
    }
    risk = RiskLevel.LOW
    category = "computer"
    requires = ("pyperclip",)

    #: The Windows clipboard is a single global lock that any process can hold.
    #: A browser or editor grabbing it for a few milliseconds is normal, not an
    #: error, so contention is retried rather than reported as failure.
    _RETRIES = 5
    _BACKOFF = 0.08

    @classmethod
    async def _with_clipboard(cls, operation, what: str):
        """Run a clipboard operation, waiting out whoever else holds the lock."""
        import pyperclip

        last: Exception | None = None
        for attempt in range(cls._RETRIES):
            try:
                return operation()
            except Exception as e:  # pyperclip raises its own exception type
                last = e
                if "OpenClipboard" not in str(e) and "clipboard" not in str(e).lower():
                    raise
                await asyncio.sleep(cls._BACKOFF * (attempt + 1))

        raise ToolError(
            f"could not {what}: another application is holding the clipboard "
            f"({type(last).__name__})"
        )

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        import pyperclip

        action = str(args["action"]).lower()

        if action == "read":
            content = await self._with_clipboard(
                lambda: pyperclip.paste() or "", "read the clipboard"
            )
            return ToolResult.success(
                self.name,
                output=content,
                observation=f"read {len(content)} characters from the clipboard",
            )

        if action == "write":
            text = args.get("text")
            if text is None:
                raise ToolError("'text' is required when writing to the clipboard")
            if ctx.dry_run:
                return ToolResult.success(
                    self.name, output=text, observation="would write to clipboard"
                )

            await self._with_clipboard(
                lambda: pyperclip.copy(str(text)), "write to the clipboard"
            )
            written = await self._with_clipboard(
                lambda: pyperclip.paste(), "verify the clipboard"
            )
            if written != str(text):
                raise ToolError("clipboard did not accept the text")

            return ToolResult.success(
                self.name,
                output={"written": len(str(text))},
                observation=f"copied {len(str(text))} characters to the clipboard",
            )

        raise ToolError(f"unknown action {action!r}, expected 'read' or 'write'")
