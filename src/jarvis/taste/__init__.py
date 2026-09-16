"""JARVIS Taste - a unified personal-taste layer above raw memory.

Memory records what happened. Taste answers a different question: what does
this person *like*, based on what keeps happening. It sits above
`jarvis.memory`, watches the same kind of signals (an app opened, a site
visited, a choice made, a thing said explicitly), and turns repetition into
graded confidence a planner can lean on - without ever mistaking one data
point for a settled fact.

Public surface:

- `model` - the `Preference` record, its status lifecycle, and the
  SQLite-backed `PreferenceStore` that owns the confidence math.
- `observer` - `BehaviourObserver`, which turns raw signals into observations.
- `context` - `PreferenceContext` (planner injection, ranking) and
  `ProvenanceView` (an honest accounting of what is known vs merely guessed).
"""

from __future__ import annotations

from .context import PreferenceContext, ProvenanceView
from .model import Domain, Preference, PreferenceStatus, PreferenceStore
from .observer import BehaviourObserver

__all__ = [
    "Domain",
    "Preference",
    "PreferenceStatus",
    "PreferenceStore",
    "BehaviourObserver",
    "PreferenceContext",
    "ProvenanceView",
]
