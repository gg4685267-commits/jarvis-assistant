"""hermes_delegate: hand a larger task to the Hermes agent, with its hands tied.

Hermes (Nous Research's agent, installed on this laptop) reasons and plans well
over long tasks, with Obsidian notes and the REA reverse-engineering tools.
JARVIS hands it work through `hermes -z` (one-shot mode).

One-shot mode **auto-bypasses every approval prompt**, so nobody is there to say
no. That decides the design:

- Hermes only gets an allow-list of toolsets. No terminal, no code execution, no
  browser or computer control, no cron jobs, no sub-agents and no link back to
  JARVIS (which would let the two call each other in a loop). Asking for a
  toolset outside the list is an error, not a silent drop.
- `--yolo` is never passed.
- The tool always asks the owner first (`always_confirm`): it spends real money
  (a tiny read-only task measured about $0.16) and runs an agent.
- The cost Hermes reports is returned with every answer.
- Hermes hides environment values from the model, so the vault path is stated
  in the task itself rather than left for it to look up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolResult

logger = logging.getLogger("jarvis.tool.hermes_delegate")

#: Toolsets a delegated run may use. `mcp-rea` is Hermes's name for the REA
#: reverse-engineering server; it is opt-in (see `reverse_engineer`).
SAFE_TOOLSETS = ("web", "file", "skills", "todo", "memory", "session_search", "clarify", "mcp-rea")
DEFAULT_TOOLSETS = ("web", "file", "skills", "todo", "memory", "session_search", "clarify")
REASONING_LEVELS = ("low", "medium", "high")
DEFAULT_TIMEOUT_S = 600.0
MAX_TIMEOUT_S = 900.0
MAX_TASK_CHARS = 4000
MAX_OUTPUT_CHARS = 4000
DEFAULT_VAULT = r"D:\jarvis-vault"


def default_binary() -> List[str]:
    configured = os.environ.get("JARVIS_HERMES_BIN", "").strip()
    if configured:
        return [configured]
    local = os.environ.get("LOCALAPPDATA", "")
    candidate = Path(local) / "hermes" / "bin" / "hermes.exe" if local else None
    if candidate and candidate.is_file():
        return [str(candidate)]
    found = shutil.which("hermes")
    return [found] if found else []


def vault_path() -> str:
    return os.environ.get("JARVIS_VAULT", DEFAULT_VAULT)


def build_prompt(task: str, vault: str, reverse_engineer: bool) -> str:
    rules = [
        "You were handed this task by JARVIS, the owner's local assistant. You have no terminal in this session.",
        f"The Obsidian vault is at {vault}. Write notes only inside {vault}\\Hermes\\ and never put secrets in a note.",
        "Mark every claim in what you write as [obs] (seen directly), [inf] (inferred) or [unk] (unknown).",
        "Only analyse software the owner owns or may examine. Never help bypass DRM, license checks or anti-cheat.",
    ]
    if reverse_engineer:
        rules.append("The REA reverse-engineering tools are available; cite their evidence for every claim.")
    return "\n".join(rules) + f"\n\nTask: {task}"


class HermesDelegateTool(Tool):
    name = "hermes_delegate"
    description = (
        "Hand a larger research, planning or note-taking task to the Hermes agent, which can use the "
        "Obsidian vault and (when asked) the REA reverse-engineering tools. It cannot run commands or "
        "control the computer. Slow and costs money, so use it only for work JARVIS cannot do quickly itself."
    )
    parameters = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "What Hermes should do, in plain language"},
            "reverse_engineer": {"type": "boolean", "description": "Also allow the REA tools (software the owner owns)"},
            "toolsets": {"type": "array", "items": {"type": "string"},
                         "description": f"Subset of {list(SAFE_TOOLSETS)}; default is a safe set"},
            "reasoning": {"type": "string", "enum": list(REASONING_LEVELS)},
            "timeout_s": {"type": "number", "description": f"Seconds to wait, at most {int(MAX_TIMEOUT_S)}"},
        },
        "required": ["task"],
    }
    risk = RiskLevel.MEDIUM
    always_confirm = True  # spends money and runs an agent: never automatic
    category = "agent"
    timeout_seconds = MAX_TIMEOUT_S + 30

    def __init__(self, executable: Optional[Sequence[str]] = None) -> None:
        super().__init__()
        self.executable = list(executable) if executable is not None else default_binary()

    def _toolsets(self, args: Dict[str, Any]) -> List[str]:
        requested = args.get("toolsets")
        chosen = list(requested) if requested else list(DEFAULT_TOOLSETS)
        if args.get("reverse_engineer") and "mcp-rea" not in chosen:
            chosen.append("mcp-rea")
        refused = [t for t in chosen if t not in SAFE_TOOLSETS]
        if refused:
            raise ValueError(
                f"toolset(s) not allowed for a delegated run: {', '.join(map(str, refused))}. "
                f"Allowed: {', '.join(SAFE_TOOLSETS)}"
            )
        return chosen

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        task = str(args.get("task") or "").strip()
        if not task:
            return ToolResult.failure(self.name, "no task to hand over")
        if len(task) > MAX_TASK_CHARS:
            return ToolResult.failure(self.name, f"task too long (max {MAX_TASK_CHARS} characters)")
        try:
            toolsets = self._toolsets(args)
        except ValueError as e:
            return ToolResult.failure(self.name, str(e))
        reasoning = str(args.get("reasoning") or "low")
        if reasoning not in REASONING_LEVELS:
            return ToolResult.failure(self.name, f"reasoning must be one of {', '.join(REASONING_LEVELS)}")
        timeout = min(float(args.get("timeout_s") or DEFAULT_TIMEOUT_S), MAX_TIMEOUT_S)
        if not self.executable:
            return ToolResult.failure(self.name, "Hermes is not installed (set JARVIS_HERMES_BIN to hermes.exe)")

        vault = vault_path()
        prompt = build_prompt(task, vault, bool(args.get("reverse_engineer")))
        usage_file = Path(tempfile.gettempdir()) / f"jarvis-hermes-usage-{os.getpid()}-{id(self) & 0xFFFF}.json"
        command = [*self.executable, "-z", prompt, "-t", ",".join(toolsets), "--reasoning", reasoning,
                   "--usage-file", str(usage_file)]
        model = os.environ.get("JARVIS_HERMES_MODEL", "").strip()
        if model:
            command += ["-m", model]
        if Path(vault).is_dir():
            command += ["--in", vault]

        if ctx.dry_run:
            return ToolResult.success(self.name, output={"toolsets": toolsets},
                                      observation=f"would ask Hermes ({','.join(toolsets)})")

        process = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return ToolResult.failure(self.name, f"Hermes did not finish in {int(timeout)} s and was stopped")

        cost = self._cost(usage_file)
        text = out.decode("utf-8", errors="replace").strip()
        if process.returncode != 0 or not text:
            detail = (err.decode("utf-8", errors="replace").strip() or text or "no output")[:300]
            return ToolResult.failure(self.name, f"Hermes failed (exit {process.returncode}): {detail}{cost}")
        return ToolResult.success(
            self.name, output={"toolsets": toolsets, "text": text[:MAX_OUTPUT_CHARS]},
            observation=f"{text[:MAX_OUTPUT_CHARS]}{cost}",
        )

    @staticmethod
    def _cost(usage_file: Path) -> str:
        try:
            usage = json.loads(usage_file.read_text(encoding="utf-8"))
            usage_file.unlink(missing_ok=True)
            return f"\n(Hermes: about ${usage['estimated_cost_usd']:.2f}, {usage['api_calls']} model calls)"
        except (OSError, ValueError, KeyError, TypeError):
            return ""
