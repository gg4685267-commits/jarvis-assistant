"""Event bus - the spine of the system.

Every subsystem emits here; the HUD subscribes. The rule that makes the HUD
trustworthy: a visual state exists only because an event caused it. Nothing in
the HUD animates on a timer or invents progress.

Publishing must never break the publisher. A slow or broken subscriber is
dropped from the delivery, not allowed to take down a running task.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger("jarvis.events")


class EventType(str, Enum):
    """Everything the HUD can observe."""

    # task lifecycle
    TASK_STARTED = "TASK_STARTED"
    TASK_PLANNED = "TASK_PLANNED"
    TASK_COMPLETED = "TASK_COMPLETED"
    TASK_FAILED = "TASK_FAILED"
    TASK_CANCELLED = "TASK_CANCELLED"
    TASK_STEERED = "TASK_STEERED"
    STATE_CHANGED = "STATE_CHANGED"
    RECOVERY_STARTED = "RECOVERY_STARTED"
    RECOVERY_COMPLETED = "RECOVERY_COMPLETED"

    # agents
    AGENT_STARTED = "AGENT_STARTED"
    AGENT_COMPLETED = "AGENT_COMPLETED"
    AGENT_FAILED = "AGENT_FAILED"

    # tools
    TOOL_STARTED = "TOOL_STARTED"
    TOOL_COMPLETED = "TOOL_COMPLETED"
    TOOL_FAILED = "TOOL_FAILED"

    # brain
    INTENT_RESOLVED = "INTENT_RESOLVED"
    PLAN_CREATED = "PLAN_CREATED"
    MODEL_SELECTED = "MODEL_SELECTED"
    VERIFICATION_RESULT = "VERIFICATION_RESULT"

    # world
    PERCEPTION_UPDATED = "PERCEPTION_UPDATED"
    MEMORY_UPDATED = "MEMORY_UPDATED"
    TELEMETRY_UPDATED = "TELEMETRY_UPDATED"

    # interaction
    CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"
    CONFIRMATION_RESOLVED = "CONFIRMATION_RESOLVED"
    VOICE_STATE_CHANGED = "VOICE_STATE_CHANGED"
    USER_SPOKE = "USER_SPOKE"
    PREDICTION_CREATED = "PREDICTION_CREATED"
    AUTOMATION_TRIGGERED = "AUTOMATION_TRIGGERED"
    SECURITY_BLOCKED = "SECURITY_BLOCKED"

    # system
    SYSTEM_ALERT = "SYSTEM_ALERT"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    LOG = "LOG"


class Severity(str, Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class Event:
    """A single thing that actually happened."""

    type: EventType
    payload: Dict[str, Any] = field(default_factory=dict)
    source: str = "system"
    severity: Severity = Severity.INFO
    task_id: Optional[str] = None
    id: str = field(default_factory=lambda: uuid4().hex[:12])
    timestamp: datetime = field(default_factory=datetime.now)
    #: monotonic sequence so the HUD can detect gaps and order reliably
    seq: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "seq": self.seq,
            "type": self.type.value,
            "payload": self.payload,
            "source": self.source,
            "severity": self.severity.value,
            "task_id": self.task_id,
            "timestamp": self.timestamp.isoformat(),
        }


Subscriber = Callable[[Event], Any]


class EventBus:
    """Async pub/sub with replay for late subscribers."""

    def __init__(self, history_size: int = 500):
        self._subscribers: Dict[Optional[EventType], List[Subscriber]] = {}
        self._queues: List[asyncio.Queue] = []
        self._history: Deque[Event] = deque(maxlen=history_size)
        self._seq = 0
        self._lock = asyncio.Lock()
        self.logger = logger

    # ---- subscription ------------------------------------------------------

    def subscribe(
        self, handler: Subscriber, event_type: Optional[EventType] = None
    ) -> Callable[[], None]:
        """Register a handler. Pass no type to receive everything.

        Returns a function that unsubscribes.
        """
        self._subscribers.setdefault(event_type, []).append(handler)

        def unsubscribe() -> None:
            handlers = self._subscribers.get(event_type, [])
            if handler in handlers:
                handlers.remove(handler)

        return unsubscribe

    def stream(self, maxsize: int = 1000) -> asyncio.Queue:
        """A queue fed every event. Used by WebSocket connections."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._queues.append(queue)
        return queue

    def close_stream(self, queue: asyncio.Queue) -> None:
        if queue in self._queues:
            self._queues.remove(queue)

    # ---- publishing --------------------------------------------------------

    async def publish(self, event: Event) -> Event:
        """Deliver to every subscriber. Never raises to the caller."""
        async with self._lock:
            self._seq += 1
            event.seq = self._seq

        self._history.append(event)

        for handler in self._subscribers.get(event.type, []):
            await self._deliver(handler, event)
        for handler in self._subscribers.get(None, []):
            await self._deliver(handler, event)

        # Queues are for transports (WebSocket). A full queue means a stalled
        # client; drop the event for that client rather than blocking the app.
        for queue in list(self._queues):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                self.logger.warning("Event stream full; dropping event for one client")

        return event

    async def emit(
        self,
        event_type: EventType,
        payload: Optional[Dict[str, Any]] = None,
        source: str = "system",
        severity: Severity = Severity.INFO,
        task_id: Optional[str] = None,
    ) -> Event:
        """Convenience wrapper around publish."""
        return await self.publish(
            Event(
                type=event_type,
                payload=payload or {},
                source=source,
                severity=severity,
                task_id=task_id,
            )
        )

    async def _deliver(self, handler: Subscriber, event: Event) -> None:
        try:
            result = handler(event)
            if asyncio.iscoroutine(result):
                await result
        except Exception as e:
            # A broken subscriber must not break the thing that emitted.
            self.logger.error(f"Subscriber failed on {event.type.value}: {e}")

    # ---- history -----------------------------------------------------------

    def history(
        self, limit: int = 100, event_type: Optional[EventType] = None
    ) -> List[Event]:
        """Recent events, oldest first. Lets a new HUD render current state."""
        events = list(self._history)
        if event_type is not None:
            events = [e for e in events if e.type == event_type]
        return events[-limit:]

    def clear_history(self) -> None:
        self._history.clear()

    @property
    def subscriber_count(self) -> int:
        return sum(len(v) for v in self._subscribers.values()) + len(self._queues)


#: Process-wide bus. Subsystems import this rather than threading one through
#: every constructor; tests build their own instance.
_bus: Optional[EventBus] = None


def get_bus() -> EventBus:
    global _bus
    if _bus is None:
        _bus = EventBus()
    return _bus


def set_bus(bus: EventBus) -> None:
    """Replace the global bus. Used by tests and by the HUD server."""
    global _bus
    _bus = bus
