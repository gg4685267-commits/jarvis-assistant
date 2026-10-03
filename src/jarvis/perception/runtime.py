"""The perception runtime: one async loop that keeps world-state current.

Everything else in JARVIS reads state; this is the only thing that writes it.
The loop is event-driven and cadence-governed rather than a busy poll: it sleeps
for whatever interval the resource governor permits, does the cheapest work that
attention level allows, and publishes only when something actually changed.

Publishing is where perception meets the rest of the system - significant
changes become EventBus events and, when meaningful, timeline memories. It never
calls the planner itself. Perception observes; acting stays behind the existing
permission path.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from .governor import Attention, ResourceGovernor
from .presence import Presence, PresenceTracker
from .screen import ScreenDelta, ScreenObserver, Source

logger = logging.getLogger("jarvis.perception.runtime")

#: A change must clear this to be worth an event. Tuned so that typing in one
#: window is quiet while switching applications is not.
SIGNIFICANT = 0.25


@dataclass
class WorldState:
    """Everything perception currently believes, in one object."""

    screen: Optional[Any] = None
    delta: Optional[ScreenDelta] = None
    presence: Optional[Any] = None
    voice: str = "idle"
    attention: str = "normal"
    updated_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "screen": self.screen.to_dict() if self.screen else None,
            "delta": self.delta.to_dict() if self.delta and self.delta.changed else None,
            "presence": self.presence.to_dict() if self.presence else None,
            "voice": self.voice,
            "attention": self.attention,
            "updated_at": self.updated_at.isoformat(),
        }


def redact_focus(text: str, keep_process: bool = True) -> str:
    """Apply `windows.DEFAULT_REDACTIONS` to a "process - title" string.

    FocusTracker already drops sensitive titles before writing windows.db,
    but this path wrote the raw "process - title" into the memory timeline -
    so a password-manager or banking window title was kept here even though
    it was redacted there. Same patterns, same rule: keep the process, drop
    the title. Text with no process part is dropped entirely.
    """
    from .windows import DEFAULT_REDACTIONS

    if not any(pattern.search(text or "") for pattern in DEFAULT_REDACTIONS):
        return text
    if keep_process and " - " in text:
        return text.split(" - ", 1)[0]
    return "[redacted]"


class PerceptionRuntime:
    """Keeps world-state fresh, cheaply, and publishes what matters."""

    def __init__(
        self,
        bus=None,
        memory=None,
        screen: Optional[ScreenObserver] = None,
        presence: Optional[PresenceTracker] = None,
        voice=None,
        governor: Optional[ResourceGovernor] = None,
    ):
        self.bus = bus
        self.memory = memory
        self.screen = screen or ScreenObserver(bus=bus)
        self.presence = presence or PresenceTracker()
        self.voice = voice
        self.governor = governor or ResourceGovernor()
        self.world = WorldState()
        self.logger = logger
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._subscribers: List[Callable] = []
        self.ticks = 0
        self.events_published = 0

    # ---- control -----------------------------------------------------------

    def subscribe(self, handler: Callable) -> Callable[[], None]:
        """Be told when the world changes significantly."""
        self._subscribers.append(handler)
        return lambda: self._subscribers.remove(handler)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())
        self.logger.info("Perception runtime started")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self.logger.info("Perception runtime stopped")

    def pause(self, reason: str = "user requested") -> Dict[str, Any]:
        """The privacy kill switch: stop watching, keep everything else alive.

        Screen, camera and microphone processing stop immediately. The task
        engine, memory and tools are untouched, so a paused JARVIS is still a
        working assistant - just a blind one.
        """
        self.governor.pause(reason)
        self.screen.paused = True
        return self.privacy_status()

    def resume(self) -> Dict[str, Any]:
        self.governor.resume()
        self.screen.paused = False
        return self.privacy_status()

    def privacy_status(self) -> Dict[str, Any]:
        """What is actually processing right now, in plain terms."""
        paused = self.governor.paused
        return {
            "screen": "PAUSED" if paused else f"ACTIVE ({self.governor.attention.value})",
            "microphone": (
                "PAUSED" if paused
                else ("ACTIVE" if self.voice and self.voice.state.value != "idle" else "IDLE")
            ),
            "camera": "OFF (no camera subsystem enabled)",
            "vision_model": "IDLE (escalation only)",
            "raw_media_retained": "none - digests and text only",
            "paused": paused,
        }

    # ---- the loop ----------------------------------------------------------

    async def tick(self) -> WorldState:
        """One perception cycle. Safe to call directly in tests."""
        presence = self.presence.update()
        attention = self.governor.decide(
            engaged=presence.state is Presence.PRESENT,
            task_active=self.world.voice not in ("idle", "cooldown"),
        )

        previous_presence = self.world.presence
        if not self.governor.paused:
            await self.screen.observe(upto=Source(attention.max_source))

        self.world = WorldState(
            screen=self.screen.current,
            delta=self.screen.last_delta,
            presence=presence,
            voice=self.voice.state.value if self.voice else "idle",
            attention=attention.value,
        )
        self.ticks += 1

        await self._publish(previous_presence)
        return self.world

    async def _publish(self, previous_presence) -> None:
        """Emit only what is worth another subsystem's attention."""
        delta = self.world.delta
        presence = self.world.presence

        if (
            previous_presence is not None
            and presence is not None
            and previous_presence.state is not presence.state
        ):
            await self._emit(
                "PERCEPTION_UPDATED",
                {"kind": "presence", "from": previous_presence.state.value,
                 "to": presence.state.value, **presence.to_dict()},
            )
            self._record("presence", f"user {presence.state.value}", presence.describe())

        if delta and delta.changed and delta.significance >= SIGNIFICANT:
            await self._emit(
                "PERCEPTION_UPDATED",
                {"kind": "screen", **delta.to_dict(),
                 "app": self.world.screen.active_app if self.world.screen else None},
            )
            if delta.application_changed:
                summary = self.world.screen.summary() if self.world.screen else "unknown"
                self._record(
                    "app_focus",
                    redact_focus(summary),
                    redact_focus(delta.describe(), keep_process=False),
                )

        for handler in list(self._subscribers):
            try:
                result = handler(self.world)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                self.logger.debug(f"perception subscriber failed: {e}")

    async def _emit(self, name: str, payload: Dict[str, Any]) -> None:
        if self.bus is None:
            return
        try:
            from ..events.bus import EventType

            await self.bus.emit(
                getattr(EventType, name), payload, source="perception"
            )
            self.events_published += 1
        except Exception as e:
            self.logger.debug(f"emit failed: {e}")

    def _record(self, kind: str, subject: str, detail: str) -> None:
        """Significant perception goes to the timeline, not every observation."""
        if self.memory is None:
            return
        try:
            self.memory.record_event(kind=kind, subject=subject, detail=detail)
        except Exception as e:
            self.logger.debug(f"timeline write failed: {e}")

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.logger.error(f"perception tick failed: {e}")
            await asyncio.sleep(self.governor.attention.interval)

    # ---- queries -----------------------------------------------------------

    async def read_screen(self) -> Dict[str, Any]:
        """"What is on my screen?" - answered from live state."""
        return await self.screen.describe()

    def what_changed(self, seconds: float = 60.0) -> str:
        """"What changed?" - answered from the temporal buffer, not a model."""
        delta = self.screen.since(seconds)
        return delta.describe() if delta else "I have not observed the screen yet."

    def status(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "ticks": self.ticks,
            "events_published": self.events_published,
            "history_depth": len(self.screen.history),
            "governor": self.governor.status(),
            "privacy": self.privacy_status(),
            "presence": self.presence.state.to_dict(),
            "capability": self.presence.capability,
        }
