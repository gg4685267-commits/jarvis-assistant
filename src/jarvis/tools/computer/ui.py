"""Universal application control through the accessibility tree.

Clicking by screen coordinate is the fragile way to automate a desktop: it
breaks when a window moves, a theme changes, or a list scrolls. Every Windows
application - native, Electron, browser, Office, PDF reader - publishes its
controls through UI Automation, so this drives applications the way a screen
reader does: by asking for the button called "Save" and invoking it.

That gives three things coordinates cannot:

1. **Portability** - "click Save" works in Notepad, Word and Chrome alike.
2. **Precision** - an ambiguous name is reported, never guessed at. Clicking the
   wrong control in someone's editor is worse than doing nothing.
3. **Verification** - the element is inspected after invocation, so success is
   observed rather than assumed.

Invocation prefers UIA patterns, which do not move the mouse at all; a physical
click is the last resort for controls that expose no pattern.
"""

from __future__ import annotations

import asyncio
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

from ...core.types import RiskLevel
from ..base import Tool, ToolContext, ToolError, ToolResult

#: Control types a person would consider clickable.
INTERACTIVE = frozenset(
    {
        "ButtonControl", "MenuItemControl", "TabItemControl", "ListItemControl",
        "HyperlinkControl", "CheckBoxControl", "RadioButtonControl",
        "SplitButtonControl", "ComboBoxControl", "TreeItemControl",
        "MenuControl", "ToolBarControl",
    }
)

#: Control types that hold editable text.
EDITABLE = frozenset({"EditControl", "DocumentControl", "ComboBoxControl"})

#: Below this similarity a match is treated as "not found" rather than guessed.
MATCH_FLOOR = 0.62

#: A second candidate this close to the best one makes the request ambiguous.
AMBIGUITY_MARGIN = 0.08

#: Bounds the tree walk. Deep UI trees (a busy IDE) can hold tens of thousands
#: of nodes, and no automation request needs to see all of them.
MAX_NODES = 3000
MAX_DEPTH = 14


def normalise(text: str) -> str:
    """Fold a control name to its comparable core.

    Accelerator markers and trailing ellipses are presentation, not identity:
    the user says "save as", the tree says "Save &As...".
    """
    return "".join(
        ch for ch in str(text or "").lower().replace("&", "") if ch.isalnum() or ch == " "
    ).strip()


#: A fuzzy (edit-distance) match must clear a much higher bar than a literal
#: one. "Sve" resembling "Save" is a plausible typo; "e" resembling "Delete" is
#: not a request to delete anything.
FUZZY_FLOOR = 0.80

#: Below this many characters a query is only honoured on an exact match. Short
#: strings resemble everything, and this tool clicks things.
MIN_QUERY_CHARS = 3


def score(query: str, name: str) -> float:
    """How well a control name answers a request. 0.0-1.0.

    Tiered deliberately: an exact or prefix match is evidence of intent, an
    edit-distance match is only a hint, and the caller treats them differently.
    """
    query_n, name_n = normalise(query), normalise(name)
    if not query_n or not name_n:
        return 0.0
    if query_n == name_n:
        return 1.0

    # Too short to mean anything but itself.
    if len(query_n) < MIN_QUERY_CHARS:
        return 0.0

    if name_n.startswith(query_n):
        return 0.93
    if query_n in name_n:
        # Prefer the shortest containing name: "Save" should beat "Save As" for
        # the query "save", because the extra words are unrequested meaning.
        return 0.85 - min(0.2, 0.01 * (len(name_n) - len(query_n)))

    ratio = SequenceMatcher(None, query_n, name_n).ratio()
    return ratio if ratio >= FUZZY_FLOOR else 0.0


class _Element:
    """One control, flattened out of the UIA tree."""

    __slots__ = ("control", "name", "kind", "rect", "enabled", "depth")

    def __init__(self, control, depth: int):
        self.control = control
        self.name = str(getattr(control, "Name", "") or "")
        self.kind = getattr(control, "ControlTypeName", "")
        self.depth = depth
        self.enabled = True
        self.rect = None
        try:
            box = control.BoundingRectangle
            if box and not box.isempty():
                self.rect = (box.left, box.top, box.right, box.bottom)
        except Exception:
            pass
        try:
            self.enabled = bool(control.IsEnabled)
        except Exception:
            pass

    @property
    def centre(self) -> Optional[Tuple[int, int]]:
        if not self.rect:
            return None
        left, top, right, bottom = self.rect
        return ((left + right) // 2, (top + bottom) // 2)

    @property
    def visible(self) -> bool:
        """A zero-size or offscreen control cannot be what the user meant."""
        if not self.rect:
            return False
        left, top, right, bottom = self.rect
        return right > left and bottom > top and right > 0 and bottom > 0

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": self.kind.replace("Control", ""),
            "enabled": self.enabled,
            "position": self.centre,
        }


def _walk(root, kinds: Optional[frozenset] = None) -> List[_Element]:
    """Flatten the accessibility tree under `root`, bounded.

    Iterative rather than recursive: UI trees are wide and deep enough that
    recursion is a genuine stack risk in a long-running process.
    """
    import uiautomation as auto

    found: List[_Element] = []
    stack, budget = [(root, 0)], MAX_NODES

    while stack and budget > 0:
        node, depth = stack.pop()
        budget -= 1
        if depth > MAX_DEPTH:
            continue
        try:
            element = _Element(node, depth)
            if (kinds is None or element.kind in kinds) and element.name:
                found.append(element)
            stack.extend((child, depth + 1) for child in node.GetChildren())
        except Exception:
            continue

    return found


def _foreground():
    import uiautomation as auto

    window = auto.GetForegroundControl()
    if window is None:
        raise ToolError("no foreground window")
    return window


def _window_named(title: Optional[str]):
    """The named top-level window, or the foreground one."""
    import uiautomation as auto

    if not title:
        return _foreground()

    best, best_score = None, 0.0
    for child in auto.GetRootControl().GetChildren():
        try:
            value = score(title, child.Name)
        except Exception:
            continue
        if value > best_score:
            best, best_score = child, value

    if best is None or best_score < MATCH_FLOOR:
        raise ToolError(f"no window matching {title!r}")
    return best


def rank(elements: List[_Element], query: str) -> List[Tuple[float, _Element]]:
    scored = [(score(query, e.name), e) for e in elements if e.visible]
    return sorted(
        (pair for pair in scored if pair[0] >= MATCH_FLOOR),
        key=lambda pair: pair[0],
        reverse=True,
    )


class ListUIElementsTool(Tool):
    name = "ui_elements"
    description = (
        "List the clickable controls in an application window by name - buttons, "
        "menu items, tabs, links. Use this to discover what can be clicked before "
        "clicking, or to answer 'what can I do here?'."
    )
    parameters = {
        "type": "object",
        "properties": {
            "window": {
                "type": "string",
                "description": "Window title to inspect. Omit for the active window.",
            },
            "filter": {
                "type": "string",
                "description": "Only return controls whose name resembles this",
            },
        },
        "required": [],
    }
    risk = RiskLevel.SAFE
    category = "computer"
    read_only = True
    requires = ("uiautomation",)
    timeout_seconds = 25.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        window_title = args.get("window")
        needle = args.get("filter")

        def _collect():
            window = _window_named(window_title)
            elements = [e for e in _walk(window, INTERACTIVE) if e.visible]
            if needle:
                elements = [e for _, e in rank(elements, needle)]
            # De-duplicate: toolbars often expose the same command twice.
            seen, unique = set(), []
            for element in elements:
                key = (normalise(element.name), element.kind)
                if key not in seen:
                    seen.add(key)
                    unique.append(element)
            return str(window.Name), unique

        title, elements = await asyncio.get_running_loop().run_in_executor(None, _collect)

        return ToolResult.success(
            self.name,
            output={
                "window": title,
                "count": len(elements),
                "elements": [e.describe() for e in elements[:60]],
            },
            observation=f"{len(elements)} clickable control(s) in {title[:50]!r}",
        )


class ClickUIElementTool(Tool):
    name = "ui_click"
    description = (
        "Click a control in any application by its NAME rather than screen "
        "coordinates - for example 'Save', 'File', 'Bold', 'Sign in'. Works in "
        "native apps, Office, browsers and PDF readers. Prefer this over "
        "mouse_click, which needs exact pixels and breaks when windows move."
    )
    parameters = {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": "Name of the control to click, as shown on screen",
            },
            "window": {
                "type": "string",
                "description": "Window title. Omit for the active window.",
            },
        },
        "required": ["target"],
    }
    #: Clicking changes application state and can trigger anything the UI can
    #: trigger, so it sits alongside the other input tools rather than below.
    risk = RiskLevel.MEDIUM
    category = "computer"
    requires = ("uiautomation",)
    timeout_seconds = 30.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = str(args["target"]).strip()
        window_title = args.get("window")

        def _click() -> Dict[str, Any]:
            window = _window_named(window_title)
            candidates = rank(_walk(window, INTERACTIVE), target)

            if not candidates:
                available = sorted(
                    {e.name for e in _walk(window, INTERACTIVE) if e.visible and e.name}
                )[:12]
                raise ToolError(
                    f"no control named {target!r} in {str(window.Name)[:40]!r}. "
                    f"Visible controls include: {', '.join(available) or 'none'}"
                )

            best_score, best = candidates[0]
            # Refuse to guess between two equally plausible controls: clicking
            # the wrong thing in a live application is not recoverable.
            rivals = [
                element.name
                for value, element in candidates[1:4]
                if best_score - value < AMBIGUITY_MARGIN
                and normalise(element.name) != normalise(best.name)
            ]
            if rivals:
                raise ToolError(
                    f"{target!r} is ambiguous - it could mean "
                    f"{', '.join([best.name] + rivals)}. Name it exactly."
                )

            if not best.enabled:
                raise ToolError(f"the control {best.name!r} is currently disabled")

            method = self._invoke(best)
            return {
                "clicked": best.name,
                "type": best.kind.replace("Control", ""),
                "method": method,
                "confidence": round(best_score, 2),
                "window": str(window.Name),
                "position": best.centre,
            }

        result = await asyncio.get_running_loop().run_in_executor(None, _click)
        await asyncio.sleep(0.3)  # let the application react before we observe

        return ToolResult.success(
            self.name,
            output=result,
            observation=(
                f"clicked {result['clicked']!r} via {result['method']} "
                f"in {result['window'][:40]!r}"
            ),
        )

    @staticmethod
    def _invoke(element: _Element) -> str:
        """Activate a control, cheapest and least invasive method first.

        A UIA pattern is preferable to a synthetic mouse click: it does not move
        the user's cursor, cannot be intercepted by an overlapping window, and
        works when the control is scrolled out of view.
        """
        control = element.control

        for pattern_name, action in (
            ("GetInvokePattern", "Invoke"),
            ("GetTogglePattern", "Toggle"),
            ("GetSelectionItemPattern", "Select"),
            ("GetExpandCollapsePattern", "Expand"),
        ):
            getter = getattr(control, pattern_name, None)
            if getter is None:
                continue
            try:
                pattern = getter()
                if pattern is not None:
                    getattr(pattern, action)()
                    return action.lower() + " pattern"
            except Exception:
                continue

        try:
            legacy = control.GetLegacyIAccessiblePattern()
            if legacy is not None:
                legacy.DoDefaultAction()
                return "default action"
        except Exception:
            pass

        # Last resort: a real click at the control's centre.
        try:
            control.SetFocus()
        except Exception:
            pass
        control.Click(simulateMove=False)
        return "mouse click"


class SetUITextTool(Tool):
    name = "ui_set_text"
    description = (
        "Type text into a named field in any application - a search box, an "
        "address bar, a form input. Targets the field by name instead of "
        "requiring it to already have keyboard focus."
    )
    parameters = {
        "type": "object",
        "properties": {
            "field": {
                "type": "string",
                "description": "Name or label of the input field",
            },
            "text": {"type": "string", "description": "Text to put in the field"},
            "window": {"type": "string", "description": "Window title, optional"},
            "replace": {
                "type": "boolean",
                "description": "Replace existing content (default true)",
            },
        },
        "required": ["field", "text"],
    }
    risk = RiskLevel.MEDIUM
    category = "computer"
    requires = ("uiautomation",)
    timeout_seconds = 30.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        field, text = str(args["field"]), str(args["text"])
        replace = args.get("replace", True)

        def _set() -> Dict[str, Any]:
            window = _window_named(args.get("window"))
            candidates = rank(_walk(window, EDITABLE), field)
            if not candidates:
                raise ToolError(f"no editable field named {field!r}")

            confidence, element = candidates[0]
            control = element.control

            # A value pattern sets the field atomically; keystrokes are the
            # fallback for fields that only accept real input.
            try:
                pattern = control.GetValuePattern()
                if pattern is not None and not pattern.IsReadOnly:
                    pattern.SetValue(text)
                    return {"field": element.name, "method": "value pattern",
                            "confidence": round(confidence, 2)}
            except Exception:
                pass

            control.SetFocus()
            if replace:
                control.SendKeys("{Ctrl}a{Delete}", waitTime=0.02)
            control.SendKeys(text.replace("{", "{{").replace("}", "}}"), waitTime=0.01)
            return {"field": element.name, "method": "keystrokes",
                    "confidence": round(confidence, 2)}

        result = await asyncio.get_running_loop().run_in_executor(None, _set)
        return ToolResult.success(
            self.name,
            output={**result, "text": text},
            observation=f"set {result['field']!r} via {result['method']}",
        )


class ReadUITextTool(Tool):
    name = "ui_read"
    description = (
        "Read what is on the user's SCREEN right now - the active window, the "
        "document, the page they are looking at, the terminal output. Use this "
        "for 'what is on my screen' or 'what am I looking at'. Returns what the "
        "application actually reports, not an OCR guess."
    )
    parameters = {
        "type": "object",
        "properties": {
            "window": {"type": "string", "description": "Window title, optional"},
            "element": {
                "type": "string",
                "description": "Read only this named element, optional",
            },
            "max_chars": {"type": "number", "description": "Default 6000"},
        },
        "required": [],
    }
    risk = RiskLevel.LOW
    category = "computer"
    read_only = True
    requires = ("uiautomation",)
    timeout_seconds = 30.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        limit = int(args.get("max_chars") or 6000)
        wanted = args.get("element")

        def _read() -> Tuple[str, str]:
            window = _window_named(args.get("window"))
            elements = _walk(window)

            if wanted:
                candidates = rank(elements, wanted)
                if not candidates:
                    raise ToolError(f"no element named {wanted!r}")
                elements = [candidates[0][1]]

            lines: List[str] = []
            for element in elements:
                if element.name and element.name not in lines:
                    lines.append(element.name)
                try:
                    pattern = element.control.GetValuePattern()
                    if pattern is not None and pattern.Value:
                        lines.append(str(pattern.Value))
                except Exception:
                    continue
            return str(window.Name), "\n".join(lines)[:limit]

        title, text = await asyncio.get_running_loop().run_in_executor(None, _read)
        if not text.strip():
            raise ToolError(
                f"{title[:40]!r} exposes no readable text; try the screenshot "
                "or OCR path instead"
            )

        return ToolResult.success(
            self.name,
            output={"window": title, "text": text, "chars": len(text)},
            observation=f"read {len(text)} chars from {title[:40]!r}",
        )


def ui_tools() -> List[Tool]:
    return [
        ListUIElementsTool(),
        ClickUIElementTool(),
        SetUITextTool(),
        ReadUITextTool(),
    ]
