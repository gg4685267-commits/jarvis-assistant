"""Control channels backed by the tools JARVIS already has.

The controller decides *which* channel handles an action; this module is
where those channels get their hands. Each one is a thin adapter over the
existing tool registry, run through the `ToolRunner`, so an action that goes
through the controller still meets the same permission policy, the same
financial hard block and the same audit log as any other tool call. Nothing
here bypasses anything - it only chooses the least intrusive tool that can
do the job.

The mapping is the honest part of the dual-control story:

- BROWSER  -> `browser_click` / `browser_type` / `browser_navigate` /
              `browser_extract`: Playwright drives its own page, never the
              user's cursor or keyboard.
- UIA      -> `ui_click` / `ui_set_text` / `ui_read`: UI Automation patterns
              on a named control, no cursor movement.
- WINDOW   -> `focus_window`: a window-level operation, still no synthetic
              input.
- OS_INPUT -> `mouse_click` / `type_text` / `press_keys`: the shared input
              stream. Only reached when nothing above can, and only under
              the arbitrator's lock.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from .controller import ComputerController, ControlAction, ControlMode

logger = logging.getLogger("jarvis.control")

#: kind -> (tool name, args builder) per channel. A kind missing from a
#: channel means "this channel cannot do that", which is what lets the
#: controller fall through to the next one.
ArgsBuilder = Callable[[ControlAction], Dict[str, Any]]


def _browser_target(action: ControlAction) -> Dict[str, Any]:
    target = action.target or ""
    # CSS-looking targets are selectors; anything else is visible text.
    if target and (target[0] in "#.[" or " " not in target and any(c in target for c in "#.>[")):
        return {"selector": target}
    return {"text": target}


BROWSER_TOOLS: Dict[str, tuple[str, ArgsBuilder]] = {
    "click": ("browser_click", _browser_target),
    "type": ("browser_type", lambda a: {"selector": a.target or "", "text": a.text or ""}),
    "navigate": ("browser_navigate", lambda a: {"url": a.target or ""}),
    "read": ("browser_extract", lambda a: {"what": "text"}),
}

UIA_TOOLS: Dict[str, tuple[str, ArgsBuilder]] = {
    "click": ("ui_click", lambda a: {"target": a.target or "", "window": a.window}),
    "type": ("ui_set_text", lambda a: {"field": a.target or "", "text": a.text or "", "window": a.window}),
    "read": ("ui_read", lambda a: {"window": a.window}),
}

WINDOW_TOOLS: Dict[str, tuple[str, ArgsBuilder]] = {
    "focus": ("focus_window", lambda a: {"title": a.window or a.target or a.app or ""}),
}

OS_INPUT_TOOLS: Dict[str, tuple[str, ArgsBuilder]] = {
    "click": ("mouse_click", lambda a: (
        {"x": a.coordinates[0], "y": a.coordinates[1]} if a.coordinates else {}
    )),
    "type": ("type_text", lambda a: {"text": a.text or ""}),
    "key": ("press_keys", lambda a: {"keys": a.text or a.target or ""}),
}


class ToolChannel:
    """One control channel, expressed as a set of registry tools.

    `execute` returns an awaitable rather than a result because every tool
    is async; `ComputerController.execute_async` awaits it while the channel
    (and, for OS input, the arbitrator's lock) is still held.
    """

    def __init__(self, mode: ControlMode, runner: Any, tools: Dict[str, tuple[str, ArgsBuilder]]):
        self.mode = mode
        self.runner = runner
        self.tools = tools

    def _tool_names(self) -> set[str]:
        return {name for name, _ in self.tools.values()}

    def available(self) -> bool:
        registry = getattr(self.runner, "registry", None)
        if registry is None:
            return False
        return any(registry.get_executable(name) is not None for name in self._tool_names())

    def supports(self, action: ControlAction) -> bool:
        entry = self.tools.get(action.kind)
        if entry is None:
            return False
        if self.mode is not ControlMode.OS_INPUT and action.coordinates is not None and not action.target:
            return False  # bare coordinates mean nothing to a semantic channel
        if self.mode is ControlMode.OS_INPUT and action.kind == "click" and action.coordinates is None:
            return False  # the OS channel cannot click a name, only a point
        registry = getattr(self.runner, "registry", None)
        return registry is not None and registry.get_executable(entry[0]) is not None

    def execute(self, action: ControlAction) -> Awaitable[Any]:
        tool_name, build = self.tools[action.kind]
        args = {k: v for k, v in build(action).items() if v is not None}
        logger.debug(f"{self.mode.value}: {tool_name} {args}")
        return self.runner.execute(tool_name, args)


def build_controller(runner: Any, arbitrator: Optional[Any] = None) -> ComputerController:
    """A controller whose channels are the registry's own tools."""
    return ComputerController(
        browser_channel=ToolChannel(ControlMode.BROWSER, runner, BROWSER_TOOLS),
        uia_channel=ToolChannel(ControlMode.UIA, runner, UIA_TOOLS),
        window_channel=ToolChannel(ControlMode.WINDOW, runner, WINDOW_TOOLS),
        os_input_fallback=ToolChannel(ControlMode.OS_INPUT, runner, OS_INPUT_TOOLS),
        arbitrator=arbitrator,
    )
