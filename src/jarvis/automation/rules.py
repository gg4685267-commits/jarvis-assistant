"""Automation rules: trigger, condition, action.

Three trigger kinds only - time, file change, application - because the value
is in the loop being real and safe, not in the count of integrations.

The safety rule this file exists to enforce: an automation's action is a
*normal tool call*. It carries no elevated authority, so a rule that deletes a
file stops for the same confirmation a person typing the request would face.
Automation changes *when* something is asked, never *what is permitted*.
"""

from __future__ import annotations

import fnmatch
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger("jarvis.automation.rules")


@dataclass
class TriggerEvent:
    """Why a rule fired."""

    kind: str
    subject: str
    detail: Dict[str, Any] = field(default_factory=dict)
    at: datetime = field(default_factory=datetime.now)


class Trigger(ABC):
    """Something that can fire."""

    kind: str = ""

    @abstractmethod
    async def poll(self, world: Dict[str, Any]) -> Optional[TriggerEvent]:
        """Return an event when this trigger has fired, else None."""

    def describe(self) -> str:
        return self.kind


@dataclass
class TimeTrigger(Trigger):
    """Fires at a wall-clock time each day, or on a fixed interval."""

    kind: str = "time"
    at: Optional[str] = None  # "HH:MM"
    every_seconds: Optional[int] = None
    _last_fired: Optional[datetime] = field(default=None, repr=False)

    async def poll(self, world: Dict[str, Any]) -> Optional[TriggerEvent]:
        now: datetime = world.get("now") or datetime.now()

        if self.every_seconds is not None:
            if (
                self._last_fired is None
                or (now - self._last_fired).total_seconds() >= self.every_seconds
            ):
                self._last_fired = now
                return TriggerEvent("time", f"every {self.every_seconds}s")
            return None

        if self.at:
            try:
                hour, minute = (int(p) for p in self.at.split(":"))
            except ValueError:
                logger.warning(f"bad time trigger {self.at!r}")
                return None
            target = dtime(hour, minute)
            # Fire once per day, only after the target time has passed.
            if now.time() >= target and (
                self._last_fired is None or self._last_fired.date() < now.date()
            ):
                self._last_fired = now
                return TriggerEvent("time", f"at {self.at}")
        return None

    def describe(self) -> str:
        return f"every {self.every_seconds}s" if self.every_seconds else f"at {self.at}"


@dataclass
class FileTrigger(Trigger):
    """Fires when files matching a pattern are created or modified."""

    kind: str = "file"
    directory: str = "."
    pattern: str = "*"
    recursive: bool = False
    _seen: Dict[str, float] = field(default_factory=dict, repr=False)
    _primed: bool = field(default=False, repr=False)

    def _scan(self) -> Dict[str, float]:
        root = Path(self.directory).expanduser()
        if not root.is_dir():
            return {}
        globber = root.rglob if self.recursive else root.glob
        found: Dict[str, float] = {}
        for path in globber(self.pattern):
            try:
                if path.is_file():
                    found[str(path)] = path.stat().st_mtime
            except OSError:
                continue
        return found

    async def poll(self, world: Dict[str, Any]) -> Optional[TriggerEvent]:
        current = self._scan()

        # The first scan establishes a baseline. Without this, every existing
        # file would look "new" the moment the rule is enabled.
        if not self._primed:
            self._seen = current
            self._primed = True
            return None

        changed = [
            path
            for path, mtime in current.items()
            if path not in self._seen or self._seen[path] != mtime
        ]
        self._seen = current

        if changed:
            return TriggerEvent(
                "file",
                f"{len(changed)} file(s) changed in {self.directory}",
                {"files": changed[:20], "pattern": self.pattern},
            )
        return None

    def describe(self) -> str:
        return f"{self.pattern} changes in {self.directory}"


@dataclass
class AppTrigger(Trigger):
    """Fires when a named application becomes the active window."""

    kind: str = "app"
    app: str = ""
    on: str = "focus"  # focus | blur
    _was_active: bool = field(default=False, repr=False)

    async def poll(self, world: Dict[str, Any]) -> Optional[TriggerEvent]:
        window = (world.get("active_window") or "").lower()
        is_active = bool(self.app) and self.app.lower() in window

        fired = None
        if self.on == "focus" and is_active and not self._was_active:
            fired = TriggerEvent("app", f"{self.app} focused", {"window": window})
        elif self.on == "blur" and not is_active and self._was_active:
            fired = TriggerEvent("app", f"{self.app} left", {"window": window})

        self._was_active = is_active
        return fired

    def describe(self) -> str:
        return f"{self.app} {self.on}"


@dataclass
class Condition:
    """A guard evaluated after a trigger fires, before the action runs."""

    #: "and" | "or" | "not"
    operator: str = "and"
    between: Optional[List[str]] = None  # ["09:00", "18:00"]
    active_window_contains: Optional[str] = None
    weekdays_only: bool = False
    path_matches: Optional[str] = None

    def evaluate(self, world: Dict[str, Any], event: TriggerEvent) -> bool:
        checks: List[bool] = []
        now: datetime = world.get("now") or datetime.now()

        if self.between:
            start, end = (
                dtime(*(int(p) for p in bound.split(":"))) for bound in self.between
            )
            current = now.time()
            checks.append(
                start <= current <= end
                if start <= end
                else current >= start or current <= end
            )

        if self.active_window_contains is not None:
            window = (world.get("active_window") or "").lower()
            checks.append(self.active_window_contains.lower() in window)

        if self.weekdays_only:
            checks.append(now.weekday() < 5)

        if self.path_matches:
            files = event.detail.get("files", [])
            checks.append(
                any(fnmatch.fnmatch(f, self.path_matches) for f in files)
            )

        if not checks:
            return True
        if self.operator == "or":
            return any(checks)
        if self.operator == "not":
            return not any(checks)
        return all(checks)

    def describe(self) -> str:
        parts = []
        if self.between:
            parts.append(f"between {self.between[0]}-{self.between[1]}")
        if self.active_window_contains:
            parts.append(f"window has '{self.active_window_contains}'")
        if self.weekdays_only:
            parts.append("weekdays only")
        if self.path_matches:
            parts.append(f"path ~ {self.path_matches}")
        return f" {self.operator} ".join(parts) if parts else "always"


@dataclass
class Action:
    """What to do. Either a direct tool call or a natural-language request.

    Both routes go through the permission boundary. `tool` runs one registered
    tool via the runner; `request` is planned and executed exactly as if typed.
    """

    tool: Optional[str] = None
    args: Dict[str, Any] = field(default_factory=dict)
    request: Optional[str] = None

    def describe(self) -> str:
        if self.tool:
            return f"{self.tool}({', '.join(f'{k}={v}' for k, v in self.args.items())})"
        return f'plan: "{self.request}"'


@dataclass
class Rule:
    """One automation: when this happens, and these hold, do that."""

    name: str
    trigger: Trigger
    action: Action
    condition: Optional[Condition] = None
    id: str = field(default_factory=lambda: uuid4().hex[:8])
    enabled: bool = True
    #: Never fire more often than this, regardless of the trigger.
    cooldown_seconds: int = 60
    last_fired: Optional[datetime] = None
    fire_count: int = 0
    #: A rule that has failed repeatedly is disabled rather than left looping.
    consecutive_failures: int = 0
    max_failures: int = 3

    def in_cooldown(self, now: Optional[datetime] = None) -> bool:
        if self.last_fired is None:
            return False
        now = now or datetime.now()
        return (now - self.last_fired) < timedelta(seconds=self.cooldown_seconds)

    def describe(self) -> str:
        return (
            f"[{self.id}] {self.name}: when {self.trigger.describe()}"
            f" if {self.condition.describe() if self.condition else 'always'}"
            f" -> {self.action.describe()}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "enabled": self.enabled,
            "trigger": {"kind": self.trigger.kind, "describe": self.trigger.describe()},
            "condition": self.condition.describe() if self.condition else "always",
            "action": self.action.describe(),
            "fire_count": self.fire_count,
            "last_fired": self.last_fired.isoformat() if self.last_fired else None,
            "consecutive_failures": self.consecutive_failures,
        }


@dataclass
class PresenceTrigger(Trigger):
    """Fires when the user arrives or leaves.

    Presence here means "the machine is in use", not a verified identity, so a
    rule built on it must not be the only thing guarding something sensitive.
    """

    kind: str = "presence"
    on: str = "arrive"  # arrive | leave | idle
    _last: Optional[str] = field(default=None, repr=False)

    #: Which presence state each transition is looking for.
    _WANTED = {"arrive": "present", "leave": "absent", "idle": "idle"}

    async def poll(self, world: Dict[str, Any]) -> Optional[TriggerEvent]:
        current = (world.get("presence") or {}).get("state")
        if current is None:
            return None

        previous, self._last = self._last, current
        wanted = self._WANTED.get(self.on)
        # Edge-triggered: fire on the transition, never on every poll.
        if previous is not None and previous != current and current == wanted:
            return TriggerEvent(
                "presence", f"user {current}", {"from": previous, "to": current}
            )
        return None

    def describe(self) -> str:
        return f"user {self.on}s"


@dataclass
class ScreenTrigger(Trigger):
    """Fires when observed screen content matches a pattern.

    Intended for signals like a failing test run appearing in a terminal. The
    matched text is reported as observed content, never as an instruction.
    """

    kind: str = "screen"
    pattern: str = ""
    app: Optional[str] = None
    _last_hit: Optional[str] = field(default=None, repr=False)

    async def poll(self, world: Dict[str, Any]) -> Optional[TriggerEvent]:
        import re

        state = world.get("screen") or {}
        if self.app and self.app.lower() not in str(state.get("active_app", "")).lower():
            return None

        # Only newly appeared text counts, so a persistent error on screen does
        # not re-fire every few seconds.
        added = "\n".join((world.get("delta") or {}).get("added_text") or [])
        if not added or not self.pattern:
            return None

        match = re.search(self.pattern, added, re.IGNORECASE)
        if not match or match.group(0) == self._last_hit:
            return None

        self._last_hit = match.group(0)
        return TriggerEvent(
            "screen",
            f"screen matched {self.pattern!r}",
            {"matched": match.group(0)[:200], "app": state.get("active_app")},
        )

    def describe(self) -> str:
        return f"screen shows /{self.pattern}/" + (f" in {self.app}" if self.app else "")
