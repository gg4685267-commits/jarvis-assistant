"""Code-driven tool execution: JARVIS writes Python, and the gate decides.

    from jarvis.codeact import CodeSandbox

    box = CodeSandbox(tools={"click": gated_click})
    box.run("sum(range(10))")                   # pure -> runs
    box.run("import os")                        # refused before execution

Capability comes from what is *injected*, never from what can be imported: the
sandbox cannot reach `pyautogui`, but it can call a `click` that has already
been through the permission gate. Financial capability is refused outright with
no override entry point, matching `safety.financial`.
"""

from __future__ import annotations

from .analysis import (
    ALWAYS_CONFIRM,
    NEVER_AUTOMATIC,
    Capability,
    Profile,
    analyse,
)
from .sandbox import (
    DEFAULT_TIMEOUT_S,
    MAX_OUTPUT_CHARS,
    SAFE_EXTRA_IMPORTS,
    CodeSandbox,
    Decision,
    Execution,
    PolicyBridge,
    Verdict,
)

__all__ = [
    "CodeSandbox",
    "PolicyBridge",
    "Decision",
    "Verdict",
    "Execution",
    "analyse",
    "Profile",
    "Capability",
    "NEVER_AUTOMATIC",
    "ALWAYS_CONFIRM",
    "DEFAULT_TIMEOUT_S",
    "MAX_OUTPUT_CHARS",
    "SAFE_EXTRA_IMPORTS",
]
