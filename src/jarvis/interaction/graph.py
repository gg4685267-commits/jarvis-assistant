"""The Recent Interaction Graph: what just happened, answerable in microseconds.

§28E asks for single-digit-millisecond context lookup. The only way to get
there is to never do work at read time, so every slot §3 names
(`last_message_sent`, `last_call`, ...) is maintained as a direct reference
updated on write. Reading one is a dict lookup under a lock - no scan, no
query, no decode. Persistence exists for restart recovery and is deliberately
off the read path entirely.

**Why slots rather than a query over the timeline.** `MemoryStore.timeline()`
already stores activity and could answer these with `ORDER BY ts DESC LIMIT 1`.
It is not used here because that is a SQLite round trip - fine at 200 ms for
"what was I doing", far too slow for a fast lane whose entire budget is
smaller than the connection setup. This layer is the hot cache; the timeline
remains the durable record, and `MemoryStore` is written through to when one
is attached.

**Retention is a policy, not an accident.** §25 asks for configurable
retention and §18 for deletion controls. `retention_seconds` prunes on write,
`forget_person` removes one person's whole history, and `clear` empties
everything including the slots - a deletion control that leaves a dangling
`last_messaged` reference has not deleted anything that matters.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from .events import (
    CONTACT_KINDS,
    USER_INITIATED_KINDS,
    Direction,
    EventKind,
    InteractionEvent,
    Source,
)

logger = logging.getLogger("jarvis.interaction")

#: How many events stay in memory. Well past anything a resolver looks at -
#: the ladder in §4 never reaches beyond the most recent handful - but large
#: enough that "the person I emailed this morning" survives a busy afternoon.
DEFAULT_CAPACITY = 500

#: §25. A week of interaction history is enough to answer every temporal
#: reference the prompt lists and not a store worth stealing.
DEFAULT_RETENTION_SECONDS = 7 * 24 * 3600

#: Slot names. Public because the HUD and the resolver both address them by
#: name and a typo must fail loudly at import rather than silently return None.
SLOT_MESSAGE_SENT = "last_message_sent"
SLOT_MESSAGE_RECEIVED = "last_message_received"
SLOT_CONTACTED_PERSON = "last_contacted_person"
SLOT_WHATSAPP_CONVERSATION = "last_whatsapp_conversation"
SLOT_NOTIFICATION = "last_notification"
SLOT_CALL = "last_call"
SLOT_MISSED_CALL = "last_missed_call"
SLOT_CONTACT_INTERACTION = "last_contact_interaction"
SLOT_ACTIVE_APP = "last_active_app"
SLOT_ACTION = "last_action"
SLOT_FAILED_ACTION = "last_failed_action"

ALL_SLOTS = (
    SLOT_MESSAGE_SENT,
    SLOT_MESSAGE_RECEIVED,
    SLOT_CONTACTED_PERSON,
    SLOT_WHATSAPP_CONVERSATION,
    SLOT_NOTIFICATION,
    SLOT_CALL,
    SLOT_MISSED_CALL,
    SLOT_CONTACT_INTERACTION,
    SLOT_ACTIVE_APP,
    SLOT_ACTION,
    SLOT_FAILED_ACTION,
)


def _slots_for(event: InteractionEvent) -> List[str]:
    """Which slots this event updates. One event can fill several."""
    slots: List[str] = []
    kind = event.kind

    if kind is EventKind.MESSAGE_SENT:
        slots.append(SLOT_MESSAGE_SENT)
    elif kind is EventKind.MESSAGE_RECEIVED:
        slots.append(SLOT_MESSAGE_RECEIVED)
    elif kind is EventKind.NOTIFICATION:
        slots.append(SLOT_NOTIFICATION)
    elif kind in (EventKind.CALL_STARTED, EventKind.CALL_ANSWERED, EventKind.CALL_ENDED):
        slots.append(SLOT_CALL)
    elif kind is EventKind.CALL_MISSED:
        slots.append(SLOT_MISSED_CALL)
    elif kind is EventKind.APP_FOREGROUND:
        slots.append(SLOT_ACTIVE_APP)
    elif kind is EventKind.ACTION_PERFORMED:
        slots.append(SLOT_ACTION)
    elif kind is EventKind.ACTION_FAILED:
        slots.append(SLOT_FAILED_ACTION)

    if kind in CONTACT_KINDS and event.names_a_person:
        slots.append(SLOT_CONTACT_INTERACTION)
        # "Contacted" means the user reached out, not that someone reached
        # them. §4's ladder puts the outgoing message first for this reason.
        if event.direction is Direction.OUTGOING or kind in USER_INITIATED_KINDS:
            slots.append(SLOT_CONTACTED_PERSON)

    if event.source is Source.WHATSAPP and event.names_a_person:
        slots.append(SLOT_WHATSAPP_CONVERSATION)

    return slots


class InteractionGraph:
    """Recent interactions, with O(1) access to the ones a resolver needs."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        capacity: int = DEFAULT_CAPACITY,
        retention_seconds: float = DEFAULT_RETENTION_SECONDS,
        memory=None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.capacity = capacity
        self.retention_seconds = retention_seconds
        self.db_path = db_path
        self._clock = clock
        self._memory = memory
        self._lock = threading.RLock()
        self._events: deque = deque(maxlen=capacity)
        self._slots: Dict[str, InteractionEvent] = {}
        self._listeners: List[Callable[[InteractionEvent], None]] = []
        self._writes = 0
        if db_path:
            self._init_db()
            self._load()

    # ---- storage -----------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS interactions (
                        id TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        source TEXT NOT NULL,
                        entity TEXT,
                        entity_id TEXT,
                        direction TEXT,
                        application TEXT,
                        timestamp REAL NOT NULL,
                        confidence REAL,
                        device TEXT,
                        conversation_id TEXT,
                        content_summary TEXT,
                        redacted INTEGER DEFAULT 0,
                        meta TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_interactions_ts
                        ON interactions (timestamp DESC);
                    CREATE INDEX IF NOT EXISTS idx_interactions_entity
                        ON interactions (entity);
                    """
                )
        except Exception as e:  # pragma: no cover - disk failure
            logger.warning(f"interaction store unavailable, staying in memory: {e}")
            self.db_path = None

    def _load(self) -> None:
        """Rebuild memory and slots from disk. A restart must not lose context."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM interactions ORDER BY timestamp DESC LIMIT ?",
                    (self.capacity,),
                ).fetchall()
        except Exception as e:  # pragma: no cover - disk failure
            logger.debug(f"interaction reload skipped: {e}")
            return

        cutoff = self._clock() - self.retention_seconds
        restored = 0
        for row in reversed(rows):  # oldest first, so slots end up newest-wins
            data = dict(row)
            if data.get("timestamp", 0) < cutoff:
                continue
            try:
                data["meta"] = json.loads(data.get("meta") or "{}")
            except (TypeError, ValueError):
                data["meta"] = {}
            try:
                event = InteractionEvent.from_dict(data)
            except Exception:
                continue  # one bad row is skipped alone, never the file
            self._events.append(event)
            for slot in _slots_for(event):
                self._slots[slot] = event
            restored += 1
        if restored:
            logger.debug(f"restored {restored} interaction events")

    def _persist(self, event: InteractionEvent) -> None:
        if not self.db_path:
            return
        try:
            with self._connect() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO interactions
                       (id, kind, source, entity, entity_id, direction, application,
                        timestamp, confidence, device, conversation_id,
                        content_summary, redacted, meta)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        event.id,
                        event.kind.value,
                        event.source.value,
                        event.entity,
                        event.entity_id,
                        event.direction.value,
                        event.application,
                        event.timestamp,
                        event.confidence,
                        event.device,
                        event.conversation_id,
                        event.content_summary,
                        1 if event.redacted else 0,
                        json.dumps(event.meta, default=str),
                    ),
                )
        except Exception as e:
            logger.debug(f"interaction persist failed: {e}")

    def _prune(self) -> None:
        if not self.db_path or self.retention_seconds <= 0:
            return
        # Pruning every write would be a delete per event; every 50 keeps the
        # store bounded without making the write path pay for it each time.
        self._writes += 1
        if self._writes % 50:
            return
        try:
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM interactions WHERE timestamp < ?",
                    (self._clock() - self.retention_seconds,),
                )
        except Exception as e:  # pragma: no cover - disk failure
            logger.debug(f"interaction prune failed: {e}")

    # ---- writing -----------------------------------------------------------

    def record(self, event: InteractionEvent) -> InteractionEvent:
        """Take one observation. Updates slots, memory, disk and listeners."""
        with self._lock:
            self._events.append(event)
            for slot in _slots_for(event):
                existing = self._slots.get(slot)
                # Events can arrive out of order (a bridge reconnect replays a
                # backlog). A slot must hold the newest event, not the last
                # one delivered, or a replay rewrites "just now" as an hour ago.
                if existing is None or event.timestamp >= existing.timestamp:
                    self._slots[slot] = event
            listeners = list(self._listeners)

        self._persist(event)
        self._prune()

        if self._memory is not None:
            try:
                self._memory.record_event(
                    kind=f"interaction.{event.kind.value}",
                    subject=event.entity or event.application or event.source.value,
                    detail=event.describe(),
                    payload=event.to_dict(),
                )
            except Exception as e:
                logger.debug(f"timeline mirror failed: {e}")

        for listener in listeners:
            try:
                listener(event)
            except Exception as e:
                logger.debug(f"interaction listener failed: {e}")
        return event

    def subscribe(self, listener: Callable[[InteractionEvent], None]) -> Callable[[], None]:
        """Be told about every event. Returns an unsubscribe callable."""
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe

    # ---- reading (the hot path) -------------------------------------------

    def slot(self, name: str) -> Optional[InteractionEvent]:
        """One named slot. A dict lookup - this is what the fast lane calls."""
        with self._lock:
            event = self._slots.get(name)
        if event is None:
            return None
        if self.retention_seconds > 0 and event.age_seconds > self.retention_seconds:
            return None
        return event

    @property
    def last_message_sent(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_MESSAGE_SENT)

    @property
    def last_message_received(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_MESSAGE_RECEIVED)

    @property
    def last_contacted_person(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_CONTACTED_PERSON)

    @property
    def last_whatsapp_conversation(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_WHATSAPP_CONVERSATION)

    @property
    def last_notification(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_NOTIFICATION)

    @property
    def last_call(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_CALL)

    @property
    def last_missed_call(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_MISSED_CALL)

    @property
    def last_contact_interaction(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_CONTACT_INTERACTION)

    @property
    def last_active_app(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_ACTIVE_APP)

    @property
    def last_action(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_ACTION)

    @property
    def last_failed_action(self) -> Optional[InteractionEvent]:
        return self.slot(SLOT_FAILED_ACTION)

    def recent(
        self,
        limit: int = 20,
        *,
        kinds: Optional[Iterable[EventKind]] = None,
        sources: Optional[Iterable[Source]] = None,
        within_seconds: Optional[float] = None,
        with_person: bool = False,
    ) -> List[InteractionEvent]:
        """Recent events newest-first, filtered. Used by the reasoning path."""
        kind_set = frozenset(kinds) if kinds else None
        source_set = frozenset(sources) if sources else None
        cutoff = self._clock() - within_seconds if within_seconds else None

        out: List[InteractionEvent] = []
        with self._lock:
            for event in reversed(self._events):
                if cutoff is not None and event.timestamp < cutoff:
                    continue
                if kind_set is not None and event.kind not in kind_set:
                    continue
                if source_set is not None and event.source not in source_set:
                    continue
                if with_person and not event.names_a_person:
                    continue
                out.append(event)
                if len(out) >= limit:
                    break
        return out

    def people_seen(self, within_seconds: float = 3600.0) -> Dict[str, InteractionEvent]:
        """Most recent event per person in the window. Ambiguity detection."""
        seen: Dict[str, InteractionEvent] = {}
        for event in self.recent(
            limit=self.capacity, within_seconds=within_seconds, with_person=True
        ):
            key = (event.entity_id or event.entity or "").strip().lower()
            if key and key not in seen:
                seen[key] = event  # recent() is newest-first, so first wins
        return seen

    # ---- deletion controls (§18, §25) --------------------------------------

    def forget_person(self, name: str) -> int:
        """Remove everything about one person, slots included."""
        key = (name or "").strip().lower()
        if not key:
            return 0

        def matches(event: InteractionEvent) -> bool:
            return key in (
                (event.entity or "").strip().lower(),
                (event.entity_id or "").strip().lower(),
            )

        with self._lock:
            kept = [e for e in self._events if not matches(e)]
            removed = len(self._events) - len(kept)
            self._events.clear()
            self._events.extend(kept)
            for slot in list(self._slots):
                if matches(self._slots[slot]):
                    del self._slots[slot]
            # A slot emptied above may have an older valid occupant; rebuild
            # rather than leaving "nobody was ever messaged".
            for event in self._events:
                for slot in _slots_for(event):
                    existing = self._slots.get(slot)
                    if existing is None or event.timestamp >= existing.timestamp:
                        self._slots[slot] = event

        if self.db_path:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "DELETE FROM interactions "
                        "WHERE lower(entity) = ? OR lower(entity_id) = ?",
                        (key, key),
                    )
            except Exception as e:  # pragma: no cover - disk failure
                logger.debug(f"forget_person disk delete failed: {e}")
        return removed

    def clear(self) -> None:
        """Forget everything, including the slots."""
        with self._lock:
            self._events.clear()
            self._slots.clear()
        if self.db_path:
            try:
                with self._connect() as conn:
                    conn.execute("DELETE FROM interactions")
            except Exception as e:  # pragma: no cover - disk failure
                logger.debug(f"clear failed: {e}")

    # ---- introspection -----------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """What the HUD shows. Slot names to one-line descriptions."""
        with self._lock:
            slots = {
                name: (event.describe() if event else None)
                for name, event in (
                    (slot, self._slots.get(slot)) for slot in ALL_SLOTS
                )
            }
            return {
                "events": len(self._events),
                "capacity": self.capacity,
                "retention_seconds": self.retention_seconds,
                "persistent": bool(self.db_path),
                "slots": slots,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)
