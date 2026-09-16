"""Device abstractions for a future multi-device JARVIS. Abstractions only.

This is deliberately the smallest thing that makes cross-device work possible
later without deciding it now: what a device *is*, what it can do, whether it
is here, and where a task can be handed to it. There is no transport, no phone
application, and no synchronisation loop, because building those before laptop
autonomy is finished would be building on sand.

The one thing that is not deferred is the security posture, because it is much
harder to retrofit: devices authenticate with a shared secret compared in
constant time, an unpaired device can do nothing, and `may_sync` refuses to
hand sensitive media to another device by default.
"""

from __future__ import annotations

from .registry import (
    Capability,
    Connectivity,
    Device,
    DeviceIdentity,
    DeviceKind,
    DeviceRegistry,
    NotPaired,
    Presence,
    SyncClass,
    TaskEndpoint,
)

__all__ = [
    "Capability",
    "Connectivity",
    "Device",
    "DeviceIdentity",
    "DeviceKind",
    "DeviceRegistry",
    "NotPaired",
    "Presence",
    "SyncClass",
    "TaskEndpoint",
]
