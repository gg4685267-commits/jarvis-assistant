"""What a device is, what it may do, and how it proves it is itself."""

from __future__ import annotations

import hmac
import json
import logging
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("jarvis.devices")

#: A device that has not checked in for this long is treated as away, not gone -
#: the difference matters, because "gone" would discard its task state.
PRESENCE_TIMEOUT = timedelta(minutes=5)


class DeviceKind(str, Enum):
    LAPTOP = "laptop"
    PHONE = "phone"
    TABLET = "tablet"


class Capability(str, Enum):
    """What a device can be asked to do, not what it happens to have."""

    VOICE = "voice"
    SCREEN = "screen"
    CAMERA = "camera"
    NOTIFY = "notify"
    EXECUTE_TASKS = "execute_tasks"
    BROWSER = "browser"
    LOCATION = "location"


class Presence(str, Enum):
    HERE = "here"
    AWAY = "away"
    UNKNOWN = "unknown"


class Connectivity(str, Enum):
    ONLINE = "online"
    OFFLINE = "offline"
    METERED = "metered"


class SyncClass(str, Enum):
    """What may cross the wire between devices, in increasing sensitivity."""

    TASK_STATE = "task_state"
    EVENTS = "events"
    MEMORY_REFERENCE = "memory_reference"  # an id, never the content
    NOTIFICATION = "notification"
    RAW_MEDIA = "raw_media"  # screenshots, camera, microphone


#: Everything except raw media. Shipping a screenshot or a microphone buffer to
#: another device is a decision a person makes per-request, not a default.
DEFAULT_SYNC: Set[SyncClass] = {
    SyncClass.TASK_STATE,
    SyncClass.EVENTS,
    SyncClass.MEMORY_REFERENCE,
    SyncClass.NOTIFICATION,
}


class NotPaired(PermissionError):
    """Raised when an unpaired or unverified device asks for anything."""


@dataclass(frozen=True)
class DeviceIdentity:
    """Who a device claims to be, plus the secret that proves it."""

    device_id: str
    name: str
    kind: DeviceKind
    #: Never logged, never returned by `describe`, compared in constant time.
    secret: str = field(repr=False, default="")

    @classmethod
    def issue(cls, name: str, kind: DeviceKind) -> "DeviceIdentity":
        return cls(secrets.token_hex(8), name, kind, secrets.token_urlsafe(32))

    def verify(self, presented: str) -> bool:
        if not self.secret or not presented:
            return False
        return hmac.compare_digest(self.secret, presented)

    def describe(self) -> Dict[str, Any]:
        return {"device_id": self.device_id, "name": self.name, "kind": self.kind.value}


@dataclass
class TaskEndpoint:
    """Where a task can be handed to a device, and what it will accept."""

    device_id: str
    accepts: Set[Capability] = field(default_factory=set)
    max_concurrent: int = 1
    running: int = 0

    @property
    def free(self) -> bool:
        return self.running < self.max_concurrent

    def can_take(self, needs: Set[Capability]) -> bool:
        return self.free and needs.issubset(self.accepts)


@dataclass
class Device:
    identity: DeviceIdentity
    capabilities: Set[Capability] = field(default_factory=set)
    presence: Presence = Presence.UNKNOWN
    connectivity: Connectivity = Connectivity.OFFLINE
    paired: bool = False
    last_seen: Optional[datetime] = None
    sync_allowed: Set[SyncClass] = field(default_factory=lambda: set(DEFAULT_SYNC))
    endpoint: Optional[TaskEndpoint] = None

    def __post_init__(self) -> None:
        if self.endpoint is None:
            self.endpoint = TaskEndpoint(self.identity.device_id, set(self.capabilities))

    @property
    def reachable(self) -> bool:
        return self.paired and self.connectivity is Connectivity.ONLINE

    def may_sync(self, kind: SyncClass) -> bool:
        return self.paired and kind in self.sync_allowed

    def refresh_presence(self, now: Optional[datetime] = None) -> Presence:
        now = now or datetime.now()
        if self.last_seen is None:
            self.presence = Presence.UNKNOWN
        elif now - self.last_seen <= PRESENCE_TIMEOUT:
            self.presence = Presence.HERE
        else:
            self.presence = Presence.AWAY
        return self.presence

    def to_dict(self) -> Dict[str, Any]:
        return {
            **self.identity.describe(),
            "capabilities": sorted(c.value for c in self.capabilities),
            "presence": self.presence.value,
            "connectivity": self.connectivity.value,
            "paired": self.paired,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "sync_allowed": sorted(s.value for s in self.sync_allowed),
        }


class DeviceRegistry:
    """The devices this user has, and what each is allowed to be asked."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self.devices: Dict[str, Device] = {}
        self.logger = logger
        if self.path and self.path.exists():
            self.load()

    # ---- pairing -----------------------------------------------------------

    def pair(self, name: str, kind: DeviceKind, capabilities: Set[Capability]) -> Device:
        """Register a device the user is adding. Returns it with its secret."""
        device = Device(
            identity=DeviceIdentity.issue(name, kind),
            capabilities=set(capabilities),
            paired=True,
            last_seen=datetime.now(),
            presence=Presence.HERE,
        )
        self.devices[device.identity.device_id] = device
        self.logger.info(f"paired {kind.value} {name!r} ({device.identity.device_id})")
        self.save()
        return device

    def unpair(self, device_id: str) -> bool:
        removed = self.devices.pop(device_id, None) is not None
        if removed:
            self.save()
        return removed

    def authenticate(self, device_id: str, secret: str) -> Device:
        """Verify a device before it is allowed to do anything at all."""
        device = self.devices.get(device_id)
        if device is None or not device.paired:
            raise NotPaired(f"device {device_id!r} is not paired")
        if not device.identity.verify(secret):
            self.logger.warning(f"rejected bad secret for {device_id!r}")
            raise NotPaired(f"device {device_id!r} failed verification")
        device.last_seen = datetime.now()
        device.presence = Presence.HERE
        return device

    # ---- routing -----------------------------------------------------------

    def check_in(
        self, device_id: str, secret: str, connectivity: Connectivity = Connectivity.ONLINE
    ) -> Device:
        device = self.authenticate(device_id, secret)
        device.connectivity = connectivity
        return device

    def endpoints_for(self, needs: Set[Capability]) -> List[TaskEndpoint]:
        """Reachable devices that can take a task needing these capabilities."""
        out = []
        for device in self.devices.values():
            device.refresh_presence()
            if device.reachable and device.endpoint.can_take(needs):
                out.append(device.endpoint)
        return out

    def best_endpoint(self, needs: Set[Capability]) -> Optional[TaskEndpoint]:
        endpoints = self.endpoints_for(needs)
        if not endpoints:
            return None
        # Prefer the least loaded; ties go to the first registered.
        return min(endpoints, key=lambda e: e.running)

    def present(self) -> List[Device]:
        return [d for d in self.devices.values() if d.refresh_presence() is Presence.HERE]

    # ---- persistence -------------------------------------------------------

    def save(self) -> bool:
        """Persist devices. Secrets are never written to this file."""
        if self.path is None:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps([d.to_dict() for d in self.devices.values()], indent=2),
                encoding="utf-8",
            )
            return True
        except Exception as e:
            self.logger.warning(f"could not save devices: {e}")
            return False

    def load(self) -> int:
        """Reload devices. They must re-present their secret to act again."""
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as e:
            self.logger.warning(f"could not read devices: {e}")
            return 0

        for row in rows:
            identity = DeviceIdentity(
                device_id=row["device_id"], name=row["name"], kind=DeviceKind(row["kind"])
            )
            device = Device(
                identity=identity,
                capabilities={Capability(c) for c in row.get("capabilities", ())},
                paired=bool(row.get("paired")),
                sync_allowed={SyncClass(s) for s in row.get("sync_allowed", ())},
                connectivity=Connectivity.OFFLINE,
            )
            self.devices[identity.device_id] = device
        return len(rows)

    def summary(self) -> Dict[str, Any]:
        return {
            "devices": len(self.devices),
            "paired": sum(1 for d in self.devices.values() if d.paired),
            "present": len(self.present()),
            "kinds": sorted({d.identity.kind.value for d in self.devices.values()}),
        }
