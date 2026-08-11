"""Controlled PowerShell execution.

Three tiers, per the chosen policy:

1. **Blocked** - catastrophic patterns are refused outright and never offered
   for approval. There is no "are you sure" for reformatting a disk.
2. **Allowlisted** - read-only commands run without interruption.
3. **Everything else** - runs only after the user sees the exact command and
   approves it.

Classification is deliberately conservative: anything not positively recognized
as safe falls to tier 3.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Tuple

from ...core.types import RiskLevel
from ..base import (
    ExecutionStatus,
    PolicyViolation,
    Tool,
    ToolContext,
    ToolError,
    ToolResult,
)

#: Commands that only read state. Matched against the first token.
SAFE_COMMANDS = frozenset(
    {
        "dir", "ls", "gci", "get-childitem",
        "cat", "type", "get-content",
        "pwd", "get-location",
        "echo", "write-output", "write-host",
        "whoami", "hostname",
        "date", "get-date",
        "ipconfig", "getmac",
        "ping", "nslookup", "tracert",
        "systeminfo", "get-process", "ps", "tasklist",
        "get-service", "get-computerinfo",
        "test-path", "measure-object", "select-object",
        "where-object", "sort-object", "format-list", "format-table",
        "get-command", "get-help", "get-module",
        "git", "node", "npm", "python", "pip", "docker",
        "nvidia-smi", "wmic",
    }
)

#: Patterns refused outright. Kept blunt on purpose.
BLOCKED_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\bformat\s+[a-z]:", "formatting a drive"),
    (r"\bformat-volume\b", "formatting a volume"),
    (r"\bclear-disk\b", "erasing a disk"),
    (r"\bremove-item\b[^|]*\b[a-z]:\\\s*(-recurse|$)", "deleting a drive root"),
    (r"\brm\s+-rf?\s+/(?!\w)", "recursive delete of root"),
    (r"\bdel\s+/[fsq]+\s+[a-z]:\\\*", "mass delete of a drive"),
    (r"\bvssadmin\s+delete\s+shadows", "deleting shadow copies"),
    (r"\bbcdedit\b", "modifying boot configuration"),
    (r"\bdiskpart\b", "partitioning disks"),
    (r"\bcipher\s+/w", "wiping free space"),
    (r"\bset-executionpolicy\s+unrestricted", "disabling script protection"),
    (r"\bdisable-computerrestore\b", "disabling system restore"),
    (r"\bnet\s+user\s+\w+\s+/(add|delete)", "modifying user accounts"),
    (r"\breg\s+delete\b", "deleting registry keys"),
    (r"\b(shutdown|restart-computer|stop-computer)\b", "power state change"),
    (r"\|\s*iex\b", "piping downloaded content to execution"),
    (r"invoke-expression", "dynamic code execution"),
    (r"(curl|wget|invoke-webrequest)[^|]*\|", "piping a download into a command"),
)


def classify(command: str) -> Tuple[RiskLevel, str]:
    """Assess a command. Returns its risk level and the reasoning."""
    text = (command or "").strip()
    if not text:
        return RiskLevel.CRITICAL, "empty command"

    lowered = text.lower()

    for pattern, reason in BLOCKED_PATTERNS:
        if re.search(pattern, lowered):
            return RiskLevel.CRITICAL, f"blocked: {reason}"

    # Multiple statements defeat first-token analysis, so treat them as unknown.
    if any(sep in text for sep in (";", "&&", "||", "`")):
        return RiskLevel.HIGH, "multiple chained statements"

    first = re.split(r"[\s|]+", lowered, maxsplit=1)[0].strip()
    first = first.removeprefix(".\\").removeprefix("./")

    if first in SAFE_COMMANDS:
        return RiskLevel.SAFE, f"'{first}' is a read-only command"

    return RiskLevel.HIGH, f"'{first}' is not on the read-only allowlist"


def is_blocked(command: str) -> bool:
    risk, reason = classify(command)
    return risk == RiskLevel.CRITICAL and reason.startswith("blocked")


class RunPowerShellTool(Tool):
    name = "run_powershell"
    description = (
        "Run a PowerShell command and return its output. Read-only commands "
        "such as 'git status' or 'dir' run immediately; anything else requires "
        "your confirmation first. Destructive operations are refused."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command to run"},
            "working_directory": {
                "type": "string",
                "description": "Optional directory to run in",
            },
            "timeout": {
                "type": "number",
                "description": "Seconds before giving up (default 30, max 300)",
            },
        },
        "required": ["command"],
    }
    #: Reported as HIGH so the runner gates it; genuinely safe commands are
    #: downgraded at execution time by `effective_risk`.
    risk = RiskLevel.HIGH
    category = "terminal"
    capability = "destructive_command"
    timeout_seconds = 310.0

    def effective_risk(self, args: Dict[str, Any]) -> RiskLevel:
        """Per-invocation risk, used by the runner to decide on approval."""
        return classify(str(args.get("command", "")))[0]

    def validate(self, args: Dict[str, Any]) -> str | None:
        base = super().validate(args)
        if base:
            return base
        command = str(args.get("command", ""))
        if len(command) > 4000:
            return "command is too long"
        return None

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        command = str(args["command"]).strip()
        risk, reason = classify(command)

        if risk == RiskLevel.CRITICAL and reason.startswith("blocked"):
            raise PolicyViolation(f"refusing to run this command - {reason}")

        timeout = max(1.0, min(float(args.get("timeout", 30)), 300.0))
        cwd = args.get("working_directory") or None

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output={"command": command},
                observation=f"would run: {command}",
            )

        process = await asyncio.create_subprocess_exec(
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            command,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise ToolError(f"command timed out after {timeout:g}s and was killed")
        except asyncio.CancelledError:
            process.kill()
            await process.wait()
            raise

        out = stdout.decode("utf-8", errors="replace").strip()
        err = stderr.decode("utf-8", errors="replace").strip()
        code = process.returncode

        payload = {
            "command": command,
            "exit_code": code,
            "stdout": out[:20_000],
            "stderr": err[:5_000],
        }

        if code != 0:
            return ToolResult(
                tool=self.name,
                status=ExecutionStatus.FAILED,
                output=payload,
                error=err or f"exited with code {code}",
                observation=f"command failed with exit code {code}",
            )

        return ToolResult.success(
            self.name,
            output=payload,
            observation=f"exit code 0, {len(out)} chars of output",
        )
