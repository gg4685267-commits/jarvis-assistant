"""The semantic control channel: drive applications without touching input.

A UI Automation pattern is not a simulated click. `InvokePattern.Invoke()` asks
the application to run the command behind a control, and `ValuePattern.SetValue()`
asks it to replace a field's text. Neither one moves the system cursor, neither
one puts a keystroke into the shared input queue, and neither one cares which
window has focus. That is the whole reason this channel exists: it is the only
way JARVIS can act on the machine while the user keeps typing in another window.

To be explicit about what that does *not* buy: there is still exactly one cursor
and one keyboard queue on Windows. This module does not create a second one. It
avoids them.

Three backends are tried in order, and every import is guarded so a machine
without any of them just reports `available() is False` rather than exploding:

1. `comtypes` + UIAutomationCore.dll - the COM interface itself, no wrapper.
2. `pywinauto` (uia backend) - a maintained wrapper, used when comtypes cannot
   generate its type library.
3. `uiautomation` - already a dependency of the computer tools, kept as a last
   resort so this channel still works where the other two are missing.

A control that exposes no usable pattern is reported as unhandled. This module
never falls back to a physical click: that decision belongs to the controller
and the arbitrator, not here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("jarvis.control")

#: Bounds every tree walk. A busy IDE publishes tens of thousands of nodes and
#: no single request needs to see them all.
DEFAULT_MAX_ITEMS = 200

#: UIA pattern ids used by the comtypes backend.
PATTERN_IDS: Dict[str, int] = {
    "Invoke": 10000,
    "Value": 10002,
    "ExpandCollapse": 10005,
    "SelectionItem": 10010,
    "Text": 10014,
    "Toggle": 10015,
    "LegacyIAccessible": 10018,
}

#: The control types worth naming. Anything else is reported by its raw id, so
#: an unusual control is still visible rather than silently dropped.
CONTROL_TYPES: Dict[int, str] = {
    50000: "Button", 50001: "Calendar", 50002: "CheckBox", 50003: "ComboBox",
    50004: "Edit", 50005: "Hyperlink", 50006: "Image", 50007: "ListItem",
    50008: "List", 50009: "Menu", 50010: "MenuBar", 50011: "MenuItem",
    50012: "ProgressBar", 50013: "RadioButton", 50014: "ScrollBar",
    50015: "Slider", 50016: "Spinner", 50017: "StatusBar", 50018: "Tab",
    50019: "TabItem", 50020: "Text", 50021: "ToolBar", 50022: "ToolTip",
    50023: "Tree", 50024: "TreeItem", 50025: "Custom", 50026: "Group",
    50027: "Thumb", 50028: "DataGrid", 50029: "DataItem", 50030: "Document",
    50031: "SplitButton", 50032: "Window", 50033: "Pane", 50034: "Header",
    50035: "HeaderItem", 50036: "Table", 50037: "TitleBar", 50038: "Separator",
}

_TREE_CHILDREN = 0x2
_TREE_DESCENDANTS = 0x4


@dataclass
class UIAElement:
    """One control, as this channel sees it.

    `patterns` is the honest part: it says what the application actually
    supports, so a caller can tell "I can set this field's value without the
    keyboard" from "this field only accepts real typing".
    """

    name: str
    control_type: str
    automation_id: str = ""
    window_title: str = ""
    patterns: Tuple[str, ...] = ()
    handle: Optional[int] = None
    #: The backing accessibility object. Never serialised, never compared.
    native: Any = field(default=None, repr=False, compare=False)

    @property
    def invokable(self) -> bool:
        return bool({"Invoke", "Toggle", "SelectionItem", "LegacyIAccessible"}
                    & set(self.patterns))

    @property
    def settable(self) -> bool:
        return "Value" in self.patterns

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": self.control_type,
            "automation_id": self.automation_id,
            "window": self.window_title,
            "patterns": list(self.patterns),
        }


def _score(query: str, candidate: str) -> float:
    """How well a control name answers a request. 0.0 means "not a match".

    Deliberately blunt: exact, prefix, then substring. Anything fuzzier and this
    channel starts guessing which button to press in someone's live application.
    """
    wanted = (query or "").strip().lower()
    actual = (candidate or "").strip().lower()
    if not wanted or not actual:
        return 0.0
    if wanted == actual:
        return 1.0
    if actual.startswith(wanted):
        return 0.9
    if wanted in actual:
        # Shorter containing names win: "Save" should beat "Save As" for "save".
        return max(0.5, 0.8 - 0.01 * (len(actual) - len(wanted)))
    return 0.0


class _Backend:
    """What every backend must be able to do. The null backend does nothing."""

    name = "none"

    def elements(self, window_title: Optional[str], max_items: int) -> List[UIAElement]:
        return []

    def invoke(self, element: UIAElement) -> bool:
        return False

    def set_value(self, element: UIAElement, text: str) -> bool:
        return False

    def read_text(self, element: UIAElement) -> Optional[str]:
        return None


class _ComtypesBackend(_Backend):
    """UI Automation through the COM interface, with no wrapper in between."""

    name = "comtypes"

    def __init__(self):
        import comtypes.client

        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen import UIAutomationClient as client

        self._client = client
        self._uia = comtypes.client.CreateObject(
            client.CUIAutomation, interface=client.IUIAutomation
        )

    def _wrap(self, native, window_title: str, with_patterns: bool) -> UIAElement:
        def _get(attribute, default=""):
            try:
                return getattr(native, attribute) or default
            except Exception:
                return default

        control_type = _get("CurrentControlType", 0)
        patterns: Tuple[str, ...] = ()
        if with_patterns:
            found = []
            for label, pattern_id in PATTERN_IDS.items():
                try:
                    if native.GetCurrentPattern(pattern_id):
                        found.append(label)
                except Exception:
                    continue
            patterns = tuple(found)

        handle = _get("CurrentNativeWindowHandle", 0)
        return UIAElement(
            name=str(_get("CurrentName")),
            control_type=CONTROL_TYPES.get(control_type, str(control_type)),
            automation_id=str(_get("CurrentAutomationId")),
            window_title=window_title,
            patterns=patterns,
            handle=int(handle) or None,
            native=native,
        )

    def _windows(self):
        condition = self._uia.CreateTrueCondition()
        found = self._uia.GetRootElement().FindAll(_TREE_CHILDREN, condition)
        return [found.GetElement(i) for i in range(found.Length)]

    def elements(self, window_title: Optional[str], max_items: int) -> List[UIAElement]:
        best, best_score = None, 0.0
        for window in self._windows():
            try:
                title = str(window.CurrentName or "")
            except Exception:
                continue
            value = 1.0 if not window_title else _score(window_title, title)
            if value > best_score:
                best, best_score = window, value
        if best is None:
            return []

        title = str(getattr(best, "CurrentName", "") or "")
        condition = self._uia.CreateTrueCondition()
        found = best.FindAll(_TREE_DESCENDANTS, condition)
        limit = min(found.Length, max_items)
        return [
            self._wrap(found.GetElement(i), title, with_patterns=False)
            for i in range(limit)
        ]

    def describe(self, element: UIAElement) -> UIAElement:
        """Re-read one element with its pattern list filled in."""
        if element.native is None:
            return element
        return self._wrap(element.native, element.window_title, with_patterns=True)

    def _pattern(self, element: UIAElement, label: str, interface: str):
        native = element.native
        if native is None:
            return None
        try:
            raw = native.GetCurrentPattern(PATTERN_IDS[label])
            if not raw:
                return None
            return raw.QueryInterface(getattr(self._client, interface))
        except Exception:
            return None

    def invoke(self, element: UIAElement) -> bool:
        for label, interface, action in (
            ("Invoke", "IUIAutomationInvokePattern", "Invoke"),
            ("Toggle", "IUIAutomationTogglePattern", "Toggle"),
            ("SelectionItem", "IUIAutomationSelectionItemPattern", "Select"),
            ("ExpandCollapse", "IUIAutomationExpandCollapsePattern", "Expand"),
            ("LegacyIAccessible", "IUIAutomationLegacyIAccessiblePattern",
             "DoDefaultAction"),
        ):
            pattern = self._pattern(element, label, interface)
            if pattern is None:
                continue
            try:
                getattr(pattern, action)()
                return True
            except Exception:
                continue
        return False

    def set_value(self, element: UIAElement, text: str) -> bool:
        pattern = self._pattern(element, "Value", "IUIAutomationValuePattern")
        if pattern is not None:
            try:
                pattern.SetValue(text)
                return True
            except Exception:
                pass
        legacy = self._pattern(
            element, "LegacyIAccessible", "IUIAutomationLegacyIAccessiblePattern"
        )
        if legacy is not None:
            try:
                legacy.SetValue(text)
                return True
            except Exception:
                pass
        return False

    def read_text(self, element: UIAElement) -> Optional[str]:
        pattern = self._pattern(element, "Text", "IUIAutomationTextPattern")
        if pattern is not None:
            try:
                return str(pattern.DocumentRange.GetText(-1))
            except Exception:
                pass
        value = self._pattern(element, "Value", "IUIAutomationValuePattern")
        if value is not None:
            try:
                return str(value.CurrentValue)
            except Exception:
                pass
        return element.name or None


class _PywinautoBackend(_Backend):
    """The same tree through pywinauto's uia backend."""

    name = "pywinauto"

    def __init__(self):
        from pywinauto import Desktop

        self._desktop = Desktop(backend="uia")

    @staticmethod
    def _wrap(control, window_title: str) -> UIAElement:
        info = getattr(control, "element_info", None)
        patterns = tuple(
            label
            for label, attribute in (
                ("Invoke", "iface_invoke"),
                ("Value", "iface_value"),
                ("Toggle", "iface_toggle"),
                ("SelectionItem", "iface_selection_item"),
                ("Text", "iface_text"),
            )
            if hasattr(control, attribute)
        )
        return UIAElement(
            name=str(getattr(control, "window_text", lambda: "")() or ""),
            control_type=str(getattr(info, "control_type", "") or ""),
            automation_id=str(getattr(info, "automation_id", "") or ""),
            window_title=window_title,
            patterns=patterns,
            handle=getattr(info, "handle", None),
            native=control,
        )

    def elements(self, window_title: Optional[str], max_items: int) -> List[UIAElement]:
        best, best_score, title = None, 0.0, ""
        for window in self._desktop.windows():
            try:
                name = window.window_text()
            except Exception:
                continue
            value = 1.0 if not window_title else _score(window_title, name)
            if value > best_score:
                best, best_score, title = window, value, name
        if best is None:
            return []
        return [self._wrap(c, title) for c in best.descendants()[:max_items]]

    def invoke(self, element: UIAElement) -> bool:
        control = element.native
        # Deliberately no `click_input()` fallback: that drives the real mouse,
        # which is exactly what this channel exists to avoid.
        for method in ("invoke", "select", "toggle", "expand"):
            action = getattr(control, method, None)
            if action is None:
                continue
            try:
                action()
                return True
            except Exception:
                continue
        return False

    def set_value(self, element: UIAElement, text: str) -> bool:
        control = element.native
        interface = getattr(control, "iface_value", None)
        if interface is not None:
            try:
                interface.SetValue(text)
                return True
            except Exception:
                pass
        setter = getattr(control, "set_edit_text", None) or getattr(
            control, "set_text", None
        )
        if setter is not None:
            try:
                setter(text)
                return True
            except Exception:
                pass
        return False

    def read_text(self, element: UIAElement) -> Optional[str]:
        control = element.native
        interface = getattr(control, "iface_text", None)
        if interface is not None:
            try:
                return str(interface.DocumentRange.GetText(-1))
            except Exception:
                pass
        try:
            return str(control.window_text())
        except Exception:
            return element.name or None


class _UIAutomationBackend(_Backend):
    """Last resort: the `uiautomation` package the computer tools already use."""

    name = "uiautomation"

    def __init__(self):
        import uiautomation

        self._auto = uiautomation

    @staticmethod
    def _patterns(control) -> Tuple[str, ...]:
        found = []
        for label, getter in (
            ("Invoke", "GetInvokePattern"),
            ("Value", "GetValuePattern"),
            ("Toggle", "GetTogglePattern"),
            ("SelectionItem", "GetSelectionItemPattern"),
            ("Text", "GetTextPattern"),
        ):
            try:
                if getattr(control, getter)() is not None:
                    found.append(label)
            except Exception:
                continue
        return tuple(found)

    def _wrap(self, control, window_title: str, with_patterns: bool) -> UIAElement:
        return UIAElement(
            name=str(getattr(control, "Name", "") or ""),
            control_type=str(getattr(control, "ControlTypeName", "") or "").replace(
                "Control", ""
            ),
            automation_id=str(getattr(control, "AutomationId", "") or ""),
            window_title=window_title,
            patterns=self._patterns(control) if with_patterns else (),
            handle=getattr(control, "NativeWindowHandle", None) or None,
            native=control,
        )

    def elements(self, window_title: Optional[str], max_items: int) -> List[UIAElement]:
        root = self._auto.GetRootControl()
        best, best_score = None, 0.0
        for child in root.GetChildren():
            try:
                name = str(child.Name or "")
            except Exception:
                continue
            value = 1.0 if not window_title else _score(window_title, name)
            if value > best_score:
                best, best_score = child, value
        if best is None:
            return []

        title = str(getattr(best, "Name", "") or "")
        found: List[UIAElement] = []
        stack = [(best, 0)]
        while stack and len(found) < max_items:
            node, depth = stack.pop()
            if depth > 14:
                continue
            try:
                found.append(self._wrap(node, title, with_patterns=False))
                stack.extend((child, depth + 1) for child in node.GetChildren())
            except Exception:
                continue
        return found

    def describe(self, element: UIAElement) -> UIAElement:
        if element.native is None:
            return element
        return self._wrap(element.native, element.window_title, with_patterns=True)

    def invoke(self, element: UIAElement) -> bool:
        control = element.native
        for getter, action in (
            ("GetInvokePattern", "Invoke"),
            ("GetTogglePattern", "Toggle"),
            ("GetSelectionItemPattern", "Select"),
            ("GetExpandCollapsePattern", "Expand"),
            ("GetLegacyIAccessiblePattern", "DoDefaultAction"),
        ):
            try:
                pattern = getattr(control, getter)()
                if pattern is not None:
                    getattr(pattern, action)()
                    return True
            except Exception:
                continue
        return False

    def set_value(self, element: UIAElement, text: str) -> bool:
        try:
            pattern = element.native.GetValuePattern()
            if pattern is not None and not getattr(pattern, "IsReadOnly", False):
                pattern.SetValue(text)
                return True
        except Exception:
            pass
        return False

    def read_text(self, element: UIAElement) -> Optional[str]:
        for getter, attribute in (
            ("GetValuePattern", "Value"),
            ("GetTextPattern", None),
        ):
            try:
                pattern = getattr(element.native, getter)()
                if pattern is None:
                    continue
                if attribute:
                    return str(getattr(pattern, attribute))
                return str(pattern.DocumentRange.GetText(-1))
            except Exception:
                continue
        return element.name or None


#: Detection order. comtypes first because it is the interface itself; the
#: wrappers only exist for machines where its type library cannot be built.
_BACKENDS = (
    ("comtypes", _ComtypesBackend),
    ("pywinauto", _PywinautoBackend),
    ("uiautomation", _UIAutomationBackend),
)


class UIAChannel:
    """Find and drive controls through the accessibility tree.

    Every method degrades to "nothing found" / "could not do it" rather than
    raising, because the caller (`ComputerController`) treats an unavailable
    channel as a routing decision, not an error.
    """

    def __init__(self, backend: str = "auto"):
        #: "auto" detects; a name pins one backend; "none" disables the channel
        #: outright, which is what tests use to keep COM out of the process.
        self._requested = backend
        self._backend: Optional[_Backend] = None
        self._detected = False
        self.logger = logger

    # ---- availability ------------------------------------------------------

    def _detect(self) -> _Backend:
        if self._requested == "none":
            return _Backend()
        for name, factory in _BACKENDS:
            if self._requested not in ("auto", name):
                continue
            try:
                backend = factory()
                self.logger.debug(f"UIA channel using the {name} backend")
                return backend
            except Exception as e:
                self.logger.debug(f"UIA backend {name} unavailable: {e}")
        return _Backend()

    def _ensure(self) -> _Backend:
        if not self._detected:
            self._backend = self._detect()
            self._detected = True
        return self._backend or _Backend()

    def available(self) -> bool:
        """True when some accessibility backend actually loaded."""
        return self._ensure().name != "none"

    @property
    def backend_name(self) -> str:
        return self._ensure().name

    # ---- reading -----------------------------------------------------------

    def list_elements(
        self, window_title: Optional[str] = None, max_items: int = DEFAULT_MAX_ITEMS
    ) -> List[UIAElement]:
        """Named controls in a window, bounded. Read-only and cursor-free."""
        try:
            return [e for e in self._ensure().elements(window_title, max_items) if e.name]
        except Exception as e:
            self.logger.debug(f"list_elements failed: {e}")
            return []

    def find_element(
        self,
        window_title: Optional[str] = None,
        name: Optional[str] = None,
        control_type: Optional[str] = None,
        automation_id: Optional[str] = None,
    ) -> Optional[UIAElement]:
        """The single best match, or None when nothing matches well enough.

        An automation id is an exact identity and wins outright; a display name
        is matched conservatively, because a near-miss here presses the wrong
        button in someone's application.
        """
        backend = self._ensure()
        if backend.name == "none":
            return None

        candidates = self.list_elements(window_title)
        if control_type:
            wanted = control_type.replace("Control", "").lower()
            candidates = [
                e for e in candidates
                if e.control_type.replace("Control", "").lower() == wanted
            ]

        if automation_id:
            for element in candidates:
                if element.automation_id == automation_id:
                    return self._describe(element)
            return None

        if not name:
            return self._describe(candidates[0]) if candidates else None

        best, best_score = None, 0.0
        for element in candidates:
            value = _score(name, element.name)
            if value > best_score:
                best, best_score = element, value
        return self._describe(best) if best is not None else None

    def _describe(self, element: UIAElement) -> UIAElement:
        """Fill in the pattern list for a chosen element, if the backend can."""
        backend = self._ensure()
        describe = getattr(backend, "describe", None)
        if describe is None:
            return element
        try:
            return describe(element)
        except Exception:
            return element

    def read_text(self, element: UIAElement) -> Optional[str]:
        """What the control says it contains - reported, not OCR'd."""
        try:
            return self._ensure().read_text(element)
        except Exception as e:
            self.logger.debug(f"read_text failed: {e}")
            return None

    # ---- acting ------------------------------------------------------------

    def invoke(self, element: UIAElement) -> bool:
        """Press a control through its pattern. The cursor does not move."""
        try:
            done = self._ensure().invoke(element)
        except Exception as e:
            self.logger.debug(f"invoke failed: {e}")
            return False
        if not done:
            self.logger.info(
                f"{element.name!r} exposes no invokable pattern "
                f"({', '.join(element.patterns) or 'none'})"
            )
        return done

    def set_value(self, element: UIAElement, text: str) -> bool:
        """Replace a field's contents. No keystroke enters the input queue."""
        try:
            done = self._ensure().set_value(element, text)
        except Exception as e:
            self.logger.debug(f"set_value failed: {e}")
            return False
        if not done:
            self.logger.info(
                f"{element.name!r} has no writable value pattern; it needs real typing"
            )
        return done

    # ---- reporting ---------------------------------------------------------

    def capability(self) -> Dict[str, Any]:
        """An honest statement of what this channel is and is not."""
        return {
            "backend": self.backend_name,
            "available": self.available(),
            "touches_shared_input_stream": False,
            "moves_cursor": False,
            "caveat": (
                "Only controls that publish UI Automation patterns can be driven "
                "this way. Anything else needs the OS input fallback, which does "
                "share the user's cursor and keyboard queue."
            ),
        }
