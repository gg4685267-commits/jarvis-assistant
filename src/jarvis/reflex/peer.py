"""Shared state with a collaborating peer, and the transport it rides on.

The design in the research notes has two JARVIS instances exchanging light
telemetry over a WebRTC data channel, so each one's reflex arc can see whether
the other is talking or has just touched the shared repository.

`aiortc` is not installed on this machine, so no real WebRTC session is
created here. What *is* built is the part that outlives the transport choice:
the payload contract, the staleness rule, and a `PeerTransport` interface with
a working in-process implementation. Swapping in a data channel later means
writing one subclass, not reworking the reflex arc.

**Staleness is the rule that matters.** A peer's "is speaking" flag that
arrived four seconds ago is not information, it is a memory, and feeding it to
a predictor as though it were current is worse than feeding nothing - the net
learns to trust a signal that is routinely wrong. `PeerBus.state_of` returns
None past `STALE_AFTER_SECONDS` rather than the last thing it heard.

**The payload is a fixed, tiny allowlist.** `PeerState` carries a boolean for
voice activity, a coarse action id, a dirty flag and a file extension. No
message content, no transcripts, no screen contents, no file paths - a field
that is not in the dataclass cannot be sent by accident, which is a stronger
guarantee than a policy saying not to send it.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("jarvis.reflex.peer")

#: Beyond this, a peer update is history rather than state. Chosen to be a
#: little longer than a conversational pause and far shorter than a task.
STALE_AFTER_SECONDS = 3.0

#: Hard ceiling on one serialised update. A payload this size cannot be
#: smuggling a transcript.
MAX_PAYLOAD_BYTES = 512


@dataclass(frozen=True)
class PeerState:
    """Everything one instance is willing to tell another. The whole list."""

    peer_id: str
    speaking: bool = False
    last_action: Optional[int] = None
    repo_dirty: bool = False
    file_extension: str = ""
    sent_at: float = field(default_factory=time.time)

    def to_json(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        if len(blob.encode("utf-8")) > MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"peer payload is {len(blob)} bytes, over the {MAX_PAYLOAD_BYTES} "
                "limit; something is being sent that should not be"
            )
        return blob

    @classmethod
    def from_json(cls, blob: str) -> "PeerState":
        """Parse, keeping only known fields.

        Unknown keys are dropped rather than raising. A peer running a newer
        build will send fields this one has never heard of, and refusing the
        whole update over an extra key would make every upgrade a breakage.
        """
        raw = json.loads(blob)
        if not isinstance(raw, dict):
            raise ValueError("peer payload is not an object")
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def age(self, now: Optional[float] = None) -> float:
        return max(0.0, (now if now is not None else time.time()) - self.sent_at)

    def fresh(self, now: Optional[float] = None) -> bool:
        return self.age(now) <= STALE_AFTER_SECONDS


class PeerTransport(ABC):
    """How a `PeerState` gets to the other instance."""

    @abstractmethod
    def send(self, state: PeerState) -> None:
        """Publish local state. Must not block the reflex arc."""

    @abstractmethod
    def subscribe(self, handler: Callable[[PeerState], None]) -> None:
        """Register a callback for inbound peer state."""

    @property
    @abstractmethod
    def connected(self) -> bool:
        """Whether the channel is currently usable."""


class LoopbackTransport(PeerTransport):
    """In-process transport: delivers to handlers registered on the same object.

    Real enough to exercise the bus, the staleness rule and the payload
    contract without a network, and genuinely useful for running two agents on
    one machine.
    """

    def __init__(self) -> None:
        self._handlers: List[Callable[[PeerState], None]] = []
        self._lock = threading.Lock()
        self.sent: List[PeerState] = []

    def send(self, state: PeerState) -> None:
        blob = state.to_json()  # enforce the payload contract on the way out
        with self._lock:
            handlers = list(self._handlers)
            self.sent.append(state)
        parsed = PeerState.from_json(blob)
        for handler in handlers:
            try:
                handler(parsed)
            except Exception:  # pragma: no cover - a bad handler must not kill the bus
                logger.exception("peer handler failed")

    def subscribe(self, handler: Callable[[PeerState], None]) -> None:
        with self._lock:
            self._handlers.append(handler)

    @property
    def connected(self) -> bool:
        return True


class NullTransport(PeerTransport):
    """No peer. The honest default, and what this machine actually has."""

    def send(self, state: PeerState) -> None:
        return None

    def subscribe(self, handler: Callable[[PeerState], None]) -> None:
        return None

    @property
    def connected(self) -> bool:
        return False


class PeerBus:
    """Tracks peer state, and forgets it when it goes stale."""

    def __init__(self, transport: Optional[PeerTransport] = None) -> None:
        self.transport = transport or NullTransport()
        self._peers: Dict[str, PeerState] = {}
        self._lock = threading.Lock()
        self.transport.subscribe(self._on_state)

    def _on_state(self, state: PeerState) -> None:
        with self._lock:
            self._peers[state.peer_id] = state

    def publish(self, state: PeerState) -> None:
        self.transport.send(state)

    def state_of(self, peer_id: str, now: Optional[float] = None) -> Optional[PeerState]:
        """The peer's current state, or None when there isn't one worth having."""
        with self._lock:
            state = self._peers.get(peer_id)
        if state is None or not state.fresh(now):
            return None
        return state

    def any_speaking(self, now: Optional[float] = None) -> bool:
        """Whether any *fresh* peer is talking right now."""
        with self._lock:
            peers = list(self._peers.values())
        return any(p.speaking and p.fresh(now) for p in peers)

    def known_peers(self) -> List[str]:
        with self._lock:
            return sorted(self._peers)

    def prune(self, now: Optional[float] = None) -> int:
        """Drop stale entries. Returns how many went."""
        with self._lock:
            stale = [pid for pid, s in self._peers.items() if not s.fresh(now)]
            for pid in stale:
                del self._peers[pid]
        return len(stale)

    @property
    def connected(self) -> bool:
        return self.transport.connected
