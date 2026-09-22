"""The Recent Interaction Graph and the resolver that reads it.

`events` gives every source one shape. `graph` keeps the recent ones with O(1)
access to the slots a fast lane needs. `references` turns "him", "उसको" and
"एक बंदे को" into a named slot request. `resolver` scores the candidates and
decides between acting, confirming, disambiguating and asking.

The split exists so that adding a source (Telegram, email, a second phone)
touches `events` and nothing else, and so that the resolver can be tested
against a hand-built graph with no device anywhere near it.
"""

from __future__ import annotations

from .events import (
    CONTACT_KINDS,
    USER_INITIATED_KINDS,
    Direction,
    EventKind,
    InteractionEvent,
    Source,
    summarize,
)
from .graph import ALL_SLOTS, InteractionGraph
from .references import (
    ReferenceClass,
    ReferenceMatch,
    ReferenceTarget,
    channel_in,
    find,
    find_all,
    has_reference,
)
from .resolver import (
    ENRICH_THRESHOLD,
    EXECUTE_THRESHOLD,
    Candidate,
    ContextResolution,
    ContextualResolver,
    Decision,
)

__all__ = [
    "InteractionEvent",
    "EventKind",
    "Source",
    "Direction",
    "summarize",
    "CONTACT_KINDS",
    "USER_INITIATED_KINDS",
    "InteractionGraph",
    "ALL_SLOTS",
    "ReferenceTarget",
    "ReferenceClass",
    "ReferenceMatch",
    "find",
    "find_all",
    "has_reference",
    "channel_in",
    "ContextualResolver",
    "ContextResolution",
    "Candidate",
    "Decision",
    "EXECUTE_THRESHOLD",
    "ENRICH_THRESHOLD",
]
