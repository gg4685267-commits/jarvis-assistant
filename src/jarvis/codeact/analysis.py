"""What a piece of code intends to do, decided before it runs.

An execution sandbox answers "can this escape?". It does not answer "should
this run?", and those are different questions with different owners. Code that
deletes a directory is not a sandbox escape - it is the sandbox working exactly
as designed, doing precisely what it was told. The decision about whether
deleting that directory is allowed belongs to the permission layer this project
already has, and that layer needs to be told what the code is *for* before a
single statement executes.

So this module reads the AST and produces a capability profile: does this touch
files, the network, subprocesses, the desktop, money. It never executes
anything, and it is deliberately conservative - an unresolvable dynamic call is
reported as unknown-and-suspicious rather than assumed benign, because the
whole point is to be wrong in the direction of asking.

**This is a classifier, not a security boundary.** The boundary is the
sandbox's import allowlist and the permission gate. A determined obfuscation
will defeat AST inspection, which is why nothing here is the only thing
standing between generated code and the machine.
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Set

logger = logging.getLogger("jarvis.codeact.analysis")


class Capability(str, Enum):
    """What generated code is reaching for."""

    PURE = "pure"                # arithmetic, strings, local data only
    FILE_READ = "file_read"
    FILE_WRITE = "file_write"
    FILE_DELETE = "file_delete"
    NETWORK = "network"
    SUBPROCESS = "subprocess"
    DESKTOP_INPUT = "desktop_input"   # mouse, keyboard, windows
    MESSAGING = "messaging"           # send a message, place a call
    FINANCIAL = "financial"           # move money - hard denied elsewhere
    DYNAMIC = "dynamic"               # eval/exec/getattr games
    UNKNOWN = "unknown"


#: Modules whose mere import implies a capability. Import is blocked by the
#: sandbox regardless; this is for *classifying* an attempt, so a refusal can
#: say what was attempted rather than only that something was.
_MODULE_CAPABILITY: Dict[str, Capability] = {
    # Computational modules the sandbox explicitly permits. They are listed as
    # PURE rather than left to fall through to UNKNOWN, because an unlisted
    # import is treated as opaque - and an import the sandbox *allows* being
    # classified as suspicious made every `import math` require a human.
    "math": Capability.PURE,
    "statistics": Capability.PURE,
    "json": Capability.PURE,
    "re": Capability.PURE,
    "datetime": Capability.PURE,
    "itertools": Capability.PURE,
    "collections": Capability.PURE,
    "decimal": Capability.PURE,
    "fractions": Capability.PURE,
    "random": Capability.PURE,
    "string": Capability.PURE,
    "textwrap": Capability.PURE,
    "os": Capability.SUBPROCESS,
    "sys": Capability.SUBPROCESS,
    "subprocess": Capability.SUBPROCESS,
    "shutil": Capability.FILE_DELETE,
    "pathlib": Capability.FILE_WRITE,
    "socket": Capability.NETWORK,
    "http": Capability.NETWORK,
    "urllib": Capability.NETWORK,
    "requests": Capability.NETWORK,
    "httpx": Capability.NETWORK,
    "ftplib": Capability.NETWORK,
    "smtplib": Capability.MESSAGING,
    "ctypes": Capability.SUBPROCESS,
    "multiprocessing": Capability.SUBPROCESS,
    "pty": Capability.SUBPROCESS,
    "pyautogui": Capability.DESKTOP_INPUT,
    "pynput": Capability.DESKTOP_INPUT,
    "uiautomation": Capability.DESKTOP_INPUT,
    "win32api": Capability.DESKTOP_INPUT,
    "importlib": Capability.DYNAMIC,
    "builtins": Capability.DYNAMIC,
}

#: Bare names that imply a capability when called.
_CALL_CAPABILITY: Dict[str, Capability] = {
    "open": Capability.FILE_READ,
    "eval": Capability.DYNAMIC,
    "exec": Capability.DYNAMIC,
    "compile": Capability.DYNAMIC,
    "__import__": Capability.DYNAMIC,
    "getattr": Capability.DYNAMIC,
    "setattr": Capability.DYNAMIC,
    "globals": Capability.DYNAMIC,
    "locals": Capability.DYNAMIC,
    "vars": Capability.DYNAMIC,
    # Gated bridge functions - present in the namespace on purpose.
    "click": Capability.DESKTOP_INPUT,
    "type_text": Capability.DESKTOP_INPUT,
    "press_keys": Capability.DESKTOP_INPUT,
    "move_mouse": Capability.DESKTOP_INPUT,
    "focus_window": Capability.DESKTOP_INPUT,
    "read_file": Capability.FILE_READ,
    "write_file": Capability.FILE_WRITE,
    "delete_file": Capability.FILE_DELETE,
    "send_message": Capability.MESSAGING,
    "place_call": Capability.MESSAGING,
    "pay": Capability.FINANCIAL,
    "purchase": Capability.FINANCIAL,
    "transfer": Capability.FINANCIAL,
}

#: Attribute calls that imply a capability whatever the receiver is named,
#: because `x.unlink()` is a delete no matter what `x` was called.
_ATTR_CAPABILITY: Dict[str, Capability] = {
    "unlink": Capability.FILE_DELETE,
    "rmtree": Capability.FILE_DELETE,
    "remove": Capability.FILE_DELETE,
    "rmdir": Capability.FILE_DELETE,
    "write_text": Capability.FILE_WRITE,
    "write_bytes": Capability.FILE_WRITE,
    "read_text": Capability.FILE_READ,
    "read_bytes": Capability.FILE_READ,
    "system": Capability.SUBPROCESS,
    "popen": Capability.SUBPROCESS,
    "run": Capability.SUBPROCESS,
    "spawn": Capability.SUBPROCESS,
    "connect": Capability.NETWORK,
    "urlopen": Capability.NETWORK,
    "get": Capability.NETWORK,
    "post": Capability.NETWORK,
}

#: Dunder access used to walk out of a sandbox via the object graph. Classed as
#: DYNAMIC because that is what it is, and refused by the sandbox regardless.
_ESCAPE_ATTRS = frozenset(
    {"__class__", "__bases__", "__subclasses__", "__mro__", "__globals__",
     "__code__", "__builtins__", "__dict__", "__getattribute__", "__reduce__"}
)

#: Capabilities that may never run unattended, whatever a score says. Mirrors
#: the project's existing hard-deny rather than inventing a second policy.
NEVER_AUTOMATIC = frozenset(
    {Capability.FINANCIAL, Capability.SUBPROCESS, Capability.DYNAMIC}
)

#: Capabilities that always require a human, even when automation is allowed.
#:
#: FILE_READ is here, which is stricter than the project's own
#: ALWAYS_CONFIRM_CATEGORIES, and deliberately so. A person asking to read a
#: file has decided to read it. *Generated* code reading a file has not: the
#: snippet may have been shaped by a web page the assistant was looking at, and
#: `read_file(".env")` or an ssh key returned into a prompt is an exfiltration
#: path rather than a file operation. The raw builtin `open` is also refused
#: here even though the interpreter blocks it too - a policy that relies on a
#: lower layer to catch what it should refuse itself is one refactor from a hole.
ALWAYS_CONFIRM = frozenset(
    {
        Capability.FILE_DELETE,
        Capability.FILE_WRITE,
        Capability.FILE_READ,
        Capability.MESSAGING,
        Capability.NETWORK,
    }
)


@dataclass
class Profile:
    """What the code says it will do, and how sure we are."""

    capabilities: Set[Capability] = field(default_factory=set)
    imports: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    escapes: List[str] = field(default_factory=list)
    syntax_error: str = ""
    #: True when the analyser found something it could not resolve. Treated as
    #: suspicious rather than benign.
    opaque: bool = False

    @property
    def pure(self) -> bool:
        return not self.capabilities and not self.escapes and not self.opaque

    @property
    def financial(self) -> bool:
        return Capability.FINANCIAL in self.capabilities

    @property
    def needs_human(self) -> bool:
        return bool(self.capabilities & ALWAYS_CONFIRM) or self.opaque

    @property
    def refusable(self) -> bool:
        """Capabilities that should be refused outright rather than confirmed."""
        return bool(self.capabilities & NEVER_AUTOMATIC) or bool(self.escapes)

    def describe(self) -> str:
        if self.syntax_error:
            return f"unparsable: {self.syntax_error}"
        if self.pure:
            return "pure computation; touches nothing outside itself"
        names = ", ".join(sorted(c.value for c in self.capabilities)) or "none"
        extra = f"; escape attempts: {', '.join(self.escapes)}" if self.escapes else ""
        return f"capabilities: {names}{extra}"

    def to_dict(self) -> dict:
        return {
            "capabilities": sorted(c.value for c in self.capabilities),
            "imports": self.imports,
            "calls": self.calls[:20],
            "escapes": self.escapes,
            "pure": self.pure,
            "opaque": self.opaque,
            "needs_human": self.needs_human,
            "refusable": self.refusable,
            "syntax_error": self.syntax_error,
        }


class _Walker(ast.NodeVisitor):
    def __init__(self) -> None:
        self.profile = Profile()

    def _add(self, cap: Capability) -> None:
        self.profile.capabilities.add(cap)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            self.profile.imports.append(alias.name)
            self._add(_MODULE_CAPABILITY.get(root, Capability.UNKNOWN))
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        root = (node.module or "").split(".")[0]
        self.profile.imports.append(node.module or "?")
        self._add(_MODULE_CAPABILITY.get(root, Capability.UNKNOWN))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _ESCAPE_ATTRS:
            self.profile.escapes.append(node.attr)
            self._add(Capability.DYNAMIC)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            self.profile.calls.append(func.id)
            cap = _CALL_CAPABILITY.get(func.id)
            if cap:
                # `open(p, "w")` is a write, not a read.
                if cap is Capability.FILE_READ and _writes(node):
                    cap = Capability.FILE_WRITE
                self._add(cap)
        elif isinstance(func, ast.Attribute):
            self.profile.calls.append(func.attr)
            cap = _ATTR_CAPABILITY.get(func.attr)
            if cap:
                self._add(cap)
        else:
            # A call on an expression we cannot name: `(lambda: f)()()`.
            self.profile.opaque = True
        self.generic_visit(node)


def _writes(node: ast.Call) -> bool:
    """Whether an `open()` call requests a writable mode."""
    for arg in list(node.args[1:2]) + [
        kw.value for kw in node.keywords if kw.arg == "mode"
    ]:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            if any(ch in arg.value for ch in "wax+"):
                return True
    return False


def analyse(code: str) -> Profile:
    """Capability profile for a snippet. Never executes it."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        p = Profile()
        p.syntax_error = f"line {e.lineno}: {e.msg}"
        p.opaque = True
        return p
    walker = _Walker()
    walker.visit(tree)
    profile = walker.profile
    profile.capabilities.discard(Capability.PURE)
    # UNKNOWN from an import is real information; keep it but mark opacity.
    if Capability.UNKNOWN in profile.capabilities:
        profile.opaque = True
    return profile
