"""Persistent perception: what JARVIS continuously knows about its world.

Not a screenshot-per-prompt pipeline. Observers maintain temporal state, publish
deltas, and hand the planner a compact summary of what is true *now* and what
just changed.
"""

from .governor import Attention, ResourceGovernor
from .presence import Presence, PresenceState, PresenceTracker
from .runtime import PerceptionRuntime
from .screen import ScreenDelta, ScreenObserver, ScreenState, Source
from .untrusted import Untrusted, fence

__all__ = [
    "Attention",
    "PerceptionRuntime",
    "Presence",
    "PresenceState",
    "PresenceTracker",
    "ResourceGovernor",
    "ScreenDelta",
    "ScreenObserver",
    "ScreenState",
    "Source",
    "Untrusted",
    "fence",
]
