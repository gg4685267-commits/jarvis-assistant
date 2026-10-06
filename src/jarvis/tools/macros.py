"""Macros: one phrase, several steps - "Jarvis, macro alpha".

Gautam's "Macro Alpha" brief, minus the parts that were unsafe or unreal
(decrypting the vault into a web page; raw keystrokes into whatever window
is in front). A macro is a list of ordinary JARVIS tool calls kept in
`config/macros.json`:

    {"macros": [
      {"name": "alpha", "phrases": ["work setup"],
       "steps": [{"tool": "open_application", "args": {"name": "vs code"}},
                 {"tool": "play_music", "args": {"query": "work mode"}},
                 {"tool": "ask_ai", "args": {"question": "plan my day", "service": "claude"}}]}
    ]}

Every step runs through the same tool runner as a single command - same
permission policy, same approvals, same audit line. A macro is a shortcut for
saying several things, never a way around asking. The first failed step
stops the macro and says which one.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolResult

logger = logging.getLogger("jarvis.tool.macros")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = PROJECT_ROOT / "config" / "macros.json"
#: A macro cannot call macros (no loops) or anything that deletes or pays.
FORBIDDEN_IN_MACROS = {"run_macro", "delete_file", "run_powershell", "clean_junk_files"}


class MacroBook:
    def __init__(self, path: Path = DEFAULT_PATH) -> None:
        self.path = Path(path)
        self._mtime = -1.0
        self._macros: List[Dict[str, Any]] = []

    def macros(self) -> List[Dict[str, Any]]:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return []
        if mtime != self._mtime:  # edited: reload without a restart
            try:
                raw = json.loads(self.path.read_text("utf-8"))
                self._macros = [m for m in raw.get("macros", []) if isinstance(m, dict) and m.get("name")]
            except (OSError, ValueError) as e:
                logger.warning(f"macros file unreadable: {e}")
                self._macros = []
            self._mtime = mtime
        return self._macros

    def find(self, spoken: str) -> Optional[Dict[str, Any]]:
        key = _norm(spoken)
        for macro in self.macros():
            names = [macro["name"]] + list(macro.get("phrases") or [])
            if any(_norm(n) == key for n in names):
                return macro
        return None

    def phrases(self) -> List[str]:
        return [_norm(p) for m in self.macros() for p in (m.get("phrases") or [])]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", str(text).lower()).strip()


class RunMacroTool(Tool):
    name = "run_macro"
    description = "Run a saved macro (config/macros.json) by its name or phrase: several tool steps in order."
    parameters = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    risk = RiskLevel.LOW  # each step is still checked on its own
    category = "automation"
    timeout_seconds = 180.0

    def __init__(self, book: Optional[MacroBook] = None) -> None:
        self.book = book or MacroBook()
        self._run_step: Optional[Callable[[str, dict], Awaitable[Any]]] = None

    def bind(self, run_step: Callable[[str, dict], Awaitable[Any]]) -> None:
        """The engine's own run_tool: full policy for every step."""
        self._run_step = run_step

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        spoken = str(args.get("name") or "")
        macro = self.book.find(spoken)
        if macro is None:
            known = ", ".join(m["name"] for m in self.book.macros()) or "none yet"
            return ToolResult.failure(self.name, f"no macro called {spoken!r} (known: {known})")
        if self._run_step is None:
            return ToolResult.failure(self.name, "macros are not connected to the tool runner")
        steps = macro.get("steps") or []
        bad = [s.get("tool") for s in steps if s.get("tool") in FORBIDDEN_IN_MACROS]
        if bad:
            return ToolResult.failure(self.name, f"macro {macro['name']!r} uses tools macros may not run: {bad}")
        if ctx.dry_run:
            return ToolResult.success(self.name, output=steps, observation=f"would run {len(steps)} steps")
        done = []
        for number, step in enumerate(steps, 1):
            ctx.raise_if_cancelled()
            result = await self._run_step(str(step.get("tool")), dict(step.get("args") or {}))
            if not getattr(result, "ok", False):
                why = getattr(result, "error", "") or "failed"
                return ToolResult.failure(
                    self.name, f"macro {macro['name']!r} stopped at step {number} ({step.get('tool')}): {why}")
            done.append(getattr(result, "observation", "") or step.get("tool"))
        return ToolResult.success(self.name, output=done,
                                  observation=f"Macro {macro['name']} done: " + "; ".join(str(d) for d in done))
