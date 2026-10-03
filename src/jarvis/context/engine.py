"""The context engine.

Planning quality is bounded by what the planner knows. This assembles one
structured snapshot - time, machine, screen, memory, recent activity - and
renders it as the prompt block the planner actually consumes.

Every source is optional and every source is allowed to fail. A context that
raises because the screen could not be read is worse than a context that says
"screen: unavailable", so each collector is individually guarded and records
what it could not gather rather than aborting the whole snapshot.

Privacy: screen and memory collection are opt-in via the calibrated profile.
If the user rejected screen watching during calibration, this never captures.
"""

from __future__ import annotations

import asyncio
import getpass
import logging
import platform
import socket
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from jarvis.perception.untrusted import Untrusted, fence

logger = logging.getLogger("jarvis.context")


@dataclass
class Context:
    """A structured snapshot of the moment a request was made."""

    timestamp: datetime = field(default_factory=datetime.now)
    user: Optional[str] = None
    device: Dict[str, Any] = field(default_factory=dict)
    active_window: Optional[str] = None
    active_application: Optional[str] = None
    screen_text: Optional[str] = None
    project: Optional[str] = None
    current_task: Optional[str] = None
    recent_tasks: List[Dict[str, Any]] = field(default_factory=list)
    recent_events: List[Dict[str, Any]] = field(default_factory=list)
    relevant_memories: List[Dict[str, Any]] = field(default_factory=list)
    conversation: List[str] = field(default_factory=list)
    #: Multimodal perception, when a perception runtime is attached.
    presence: Optional[Dict[str, Any]] = None
    voice_state: Optional[str] = None
    screen_delta: Optional[str] = None
    #: Fenced, untrusted screen content. Never merged with instructions.
    screen_observation: str = ""
    attention: Optional[str] = None
    #: Real paths on this machine. Without these a model invents
    #: "C:\Users\CurrentUser\Desktop" and every file step fails.
    paths: Dict[str, str] = field(default_factory=dict)
    unavailable: List[str] = field(default_factory=list)

    @property
    def time_of_day(self) -> str:
        hour = self.timestamp.hour
        if hour < 5:
            return "night"
        if hour < 12:
            return "morning"
        if hour < 17:
            return "afternoon"
        if hour < 21:
            return "evening"
        return "night"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "time_of_day": self.time_of_day,
            "user": self.user,
            "device": self.device,
            "active_window": self.active_window,
            "active_application": self.active_application,
            "screen_text": (self.screen_text or "")[:2000] or None,
            "project": self.project,
            "current_task": self.current_task,
            "recent_tasks": self.recent_tasks,
            "recent_events": self.recent_events,
            "relevant_memories": self.relevant_memories,
            "conversation": self.conversation,
            "presence": self.presence,
            "voice_state": self.voice_state,
            "screen_delta": self.screen_delta,
            "attention": self.attention,
            "paths": self.paths,
            "unavailable": self.unavailable,
        }

    def render(self) -> str:
        """The prompt block handed to the planner. Compact on purpose."""
        lines = [
            f"Time: {self.timestamp:%Y-%m-%d %H:%M} ({self.time_of_day})",
        ]
        if self.user:
            lines.append(f"User: {self.user}")
        if self.device:
            lines.append(
                f"Machine: {self.device.get('hostname', '?')} "
                f"({self.device.get('os', '?')})"
            )
        if self.paths:
            lines.append(
                "Paths: " + ", ".join(f"{k}={v}" for k, v in self.paths.items())
            )
        if self.active_window:
            lines.append(f"Active window: {self.active_window}")
        if self.active_application:
            lines.append(f"Active application: {self.active_application}")
        if self.project:
            lines.append(f"Project: {self.project}")
        if self.current_task:
            lines.append(f"Current task: {self.current_task}")

        if self.presence:
            lines.append(
                f"User: {self.presence.get('state')} "
                f"({self.presence.get('source')}, identity "
                f"{'verified' if self.presence.get('identity_verified') else 'unverified'})"
            )
        if self.voice_state and self.voice_state != "idle":
            lines.append(f"Voice: {self.voice_state}")
        if self.screen_delta:
            lines.append(f"Recent change: {self.screen_delta}")

        if self.relevant_memories:
            # Stored memories can hold text that originated on screen or on a
            # web page, so they cross the same boundary as live observations.
            lines.append("Relevant memories:")
            lines.append(
                fence(
                    *(
                        Untrusted(str(m["content"])[:180], "memory")
                        for m in self.relevant_memories[:5]
                    )
                )
            )

        if self.recent_tasks:
            lines.append("Recent tasks:")
            for task in self.recent_tasks[:5]:
                lines.append(
                    f"  - [{task.get('status')}] {str(task.get('request'))[:100]}"
                )

        if self.recent_events:
            # Subjects include window titles, which a web page controls.
            lines.append("Recent activity:")
            lines.append(
                fence(
                    *(
                        Untrusted(
                            f"{e.get('kind')}: {str(e.get('subject'))[:90]}",
                            "event",
                        )
                        for e in self.recent_events[:5]
                    )
                )
            )

        if self.conversation:
            lines.append("Conversation so far:")
            lines.extend(f"  {turn[:200]}" for turn in self.conversation[-4:])

        if self.unavailable:
            lines.append(f"(unavailable: {', '.join(self.unavailable)})")

        # Observed content goes last and stays fenced, so nothing above it can
        # be confused with instructions the user actually gave.
        if self.screen_observation:
            lines.extend(("", self.screen_observation))

        return "\n".join(lines)


class ContextEngine:
    """Assembles a Context from whatever sources are actually working."""

    def __init__(
        self,
        memory=None,
        perception=None,
        profile=None,
        project_root: Optional[Path] = None,
        bus=None,
    ):
        self.memory = memory
        self.perception = perception
        self.profile = profile
        self.project_root = Path(project_root) if project_root else None
        self.bus = bus
        self.conversation: List[str] = []
        self.logger = logger

    # ---- consent -----------------------------------------------------------

    def _allowed(self, section: str, key: str, default: bool = False) -> bool:
        """Honour the calibrated profile. Absent profile means the default."""
        if self.profile is None:
            return default
        value = self.profile.get(section, key, default)
        return bool(default if value is None else value)

    @property
    def screen_allowed(self) -> bool:
        return self._allowed("environment", "screen_perception", False)

    # ---- assembly ----------------------------------------------------------

    def add_turn(self, speaker: str, text: str) -> None:
        """Record a conversation turn so follow-up requests have referents."""
        self.conversation.append(f"{speaker}: {text}")
        del self.conversation[:-20]

    async def build(
        self,
        request: Optional[str] = None,
        current_task: Optional[str] = None,
        include_screen: Optional[bool] = None,
    ) -> Context:
        """Gather everything available. Never raises."""
        context = Context(current_task=current_task)

        self._collect_identity(context)
        await self._collect_screen(context, include_screen)
        await self._collect_memory(context, request)
        self._collect_activity(context)
        context.conversation = list(self.conversation)
        context.project = self._detect_project(context)

        return context

    def _collect_identity(self, context: Context) -> None:
        try:
            context.user = (
                self.profile.get("identity", "preferred_name", None)
                if self.profile
                else None
            ) or getpass.getuser()
            context.device = {
                "hostname": socket.gethostname(),
                "os": f"{platform.system()} {platform.release()}",
                "python": platform.python_version(),
            }
            home = Path.home()
            context.paths = {
                name: str(path)
                for name, path in (
                    ("home", home), ("desktop", home / "Desktop"),
                    ("documents", home / "Documents"), ("downloads", home / "Downloads"),
                    ("cwd", Path.cwd()),
                )
                if name in ("home", "cwd") or path.is_dir()
            }
        except Exception as e:
            self.logger.debug(f"identity collection failed: {e}")
            context.unavailable.append("identity")

    async def _collect_screen(
        self, context: Context, include_screen: Optional[bool]
    ) -> None:
        wanted = self.screen_allowed if include_screen is None else include_screen
        if not wanted:
            context.unavailable.append("screen (not permitted)")
            return
        if self.perception is None:
            context.unavailable.append("screen (no perception)")
            return

        try:
            if hasattr(self.perception, "read_screen"):
                await self._from_runtime(context)
            else:
                snapshot = await self.perception.capture()
                context.active_window = (
                    snapshot.active_window_title or snapshot.active_window
                )
                context.active_application = snapshot.active_window
        except Exception as e:
            self.logger.debug(f"screen collection failed: {e}")
            context.unavailable.append("screen")

    async def _from_runtime(self, context: Context) -> None:
        """Read live perception state rather than taking a fresh screenshot."""
        reading = await self.perception.read_screen()
        state = reading.get("state") or {}

        context.active_window = state.get("window_title")
        context.active_application = state.get("active_app")
        context.screen_observation = reading.get("observation", "")
        context.attention = (
            self.perception.governor.attention.value
            if hasattr(self.perception, "governor")
            else None
        )

        delta = reading.get("delta")
        if delta and delta.get("description") != "Nothing has changed on screen.":
            context.screen_delta = delta.get("description")

        presence = getattr(self.perception, "presence", None)
        if presence is not None and hasattr(presence, "state"):
            context.presence = presence.state.to_dict()

        voice = getattr(self.perception, "voice", None)
        if voice is not None:
            context.voice_state = voice.state.value

    async def _collect_memory(self, context: Context, request: Optional[str]) -> None:
        if self.memory is None or not request:
            return
        try:
            # Two targeted recalls rather than one broad one: "how is this
            # normally done" and "what went wrong last time" drive planning far
            # more than a generic similarity sweep, and asking for them by type
            # keeps both in the prompt instead of letting episodic noise crowd
            # them out of a single top-5.
            procedural, general = await asyncio.gather(
                self.memory.recall(request, limit=2, entry_type="procedural"),
                self.memory.recall(request, limit=3),
            )
            seen: set = set()
            context.relevant_memories = [
                {
                    "content": m.content,
                    "type": m.entry_type,
                    "score": round(m.relevance_score, 3),
                    "when": m.created_at.isoformat(),
                }
                for m in [*procedural, *general]
                if not (m.id in seen or seen.add(m.id))
            ]
        except Exception as e:
            self.logger.debug(f"memory recall failed: {e}")
            context.unavailable.append("memory")

    def _collect_activity(self, context: Context) -> None:
        if self.memory is None:
            return
        try:
            context.recent_tasks = [
                {
                    "request": row.get("request"),
                    "status": row.get("status"),
                    "when": row.get("created_at"),
                    "task_id": row.get("task_id"),
                }
                for row in self.memory.recent_tasks(limit=5)
            ]
            context.recent_events = self.memory.timeline(
                limit=8, since=datetime.now() - timedelta(hours=12)
            )
        except Exception as e:
            self.logger.debug(f"activity collection failed: {e}")
            context.unavailable.append("activity")

    def _detect_project(self, context: Context) -> Optional[str]:
        """Best guess at the project in play, from the window title or cwd."""
        title = context.active_window or ""
        for marker in (" - Visual Studio Code", " - VSCodium"):
            if marker in title:
                return title.split(marker)[0].split(" - ")[-1].strip()
        if self.project_root:
            return self.project_root.name
        return None
