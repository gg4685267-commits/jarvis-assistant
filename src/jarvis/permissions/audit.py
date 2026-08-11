"""Append-only audit log.

Written as JSON lines so it stays greppable and survives partial writes. This
is how you find out what JARVIS did while you were not watching, so it records
refusals and denials too, not just successful actions.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("jarvis.audit")

#: Argument names whose values are replaced before being written.
REDACTED_KEYS = frozenset({"password", "token", "api_key", "secret", "otp", "pin"})
REDACTION = "***redacted***"


def redact(args: Dict[str, Any]) -> Dict[str, Any]:
    """Strip credential-shaped values from arguments before logging."""
    cleaned: Dict[str, Any] = {}
    for key, value in (args or {}).items():
        if any(marker in key.lower() for marker in REDACTED_KEYS):
            cleaned[key] = REDACTION
        elif isinstance(value, str) and len(value) > 500:
            cleaned[key] = value[:500] + f"...(+{len(value) - 500} chars)"
        else:
            cleaned[key] = value
    return cleaned


class AuditLog:
    """Thread-safe append-only action log."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        event: str,
        tool: Optional[str] = None,
        args: Optional[Dict[str, Any]] = None,
        status: Optional[str] = None,
        risk: Optional[str] = None,
        approval: Optional[str] = None,
        task_id: Optional[str] = None,
        detail: Optional[str] = None,
        duration_ms: Optional[float] = None,
    ) -> None:
        entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "event": event,
            "tool": tool,
            "args": redact(args) if args else None,
            "status": status,
            "risk": risk,
            "approval": approval,
            "task_id": task_id,
            "detail": detail,
            "duration_ms": round(duration_ms, 1) if duration_ms is not None else None,
        }
        line = json.dumps(
            {k: v for k, v in entry.items() if v is not None}, default=str
        )

        try:
            with self._lock, self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except Exception as e:
            logger.error(f"Could not write audit entry: {e}")

    def tail(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Most recent entries, newest last."""
        if not self.path.is_file():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except Exception as e:
            logger.error(f"Could not read audit log: {e}")
            return []

        entries = []
        for line in lines[-limit:]:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries
