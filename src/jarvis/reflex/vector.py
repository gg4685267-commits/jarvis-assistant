"""The state vector the reflex net reads.

This is the "Continuous-Categorical Combined Input Vector" from the research
notes, pinned to a fixed layout. Pinning matters more than the individual
choices: a net trained on one ordering is meaningless against another, so the
layout is a constant with a test asserting its width, not something callers
assemble ad hoc.

Three decisions worth knowing about:

**Time is cyclical, not linear.** 23:59 and 00:00 are one minute apart and
1439 units apart. Feeding raw minutes teaches the net a cliff at midnight that
does not exist, so the hour is projected onto sin/cos and the cliff disappears.

**Categories are one-hot, not integer-coded.** An `app_index` of 3 is not
"more" than 1, but a linear layer has no way to know that and will happily
learn an ordering out of the arithmetic. One-hot costs width and buys the
absence of a fiction.

**Peer fields are present but default to zero.** Nothing in this system speaks
WebRTC yet - see `peer.py` - so `peer_vad` and `peer_action` are a contract,
not a feature. They are in the layout because removing and re-adding them
later would invalidate every trained checkpoint; they are zero because
pretending to observe a peer that does not exist would be worse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from ..fastpath.intents import Intent

#: Verb buckets for the first word or two of an utterance. Deliberately coarse:
#: the reflex net is guessing which tool to warm, not parsing a sentence.
VERBS: Tuple[str, ...] = (
    "open", "send", "find", "copy", "close", "switch", "run", "read",
)

#: File extensions worth distinguishing in a shared workspace.
EXTENSIONS: Tuple[str, ...] = (".py", ".js", ".json", ".md", ".other")

#: Application slots. Bounded on purpose - an unbounded vocabulary means the
#: vector width changes as the user installs software, which silently breaks
#: every checkpoint trained before the change.
APP_SLOTS = 16

#: Peer action slots, mirroring the tool-id space closely enough to be useful
#: without coupling the two.
PEER_ACTION_SLOTS = 8

#: The label space: every intent the fast path can name, minus UNKNOWN. The
#: net predicts which of these to *prepare for*, never which to execute.
LABELS: Tuple[Intent, ...] = tuple(i for i in Intent if i is not Intent.UNKNOWN)

#: Section widths, in order. The vector is the concatenation of these.
LAYOUT: Tuple[Tuple[str, int], ...] = (
    ("time_sin_cos", 2),
    ("weekday", 7),
    ("active_app", APP_SLOTS),
    ("verb", len(VERBS) + 1),      # +1 for "none of these"
    ("peer_vad", 1),
    ("peer_action", PEER_ACTION_SLOTS),
    ("repo_dirty", 1),
    ("file_ext", len(EXTENSIONS)),
)

#: Total input width. Asserted in the tests so a layout edit cannot pass
#: unnoticed.
VECTOR_SIZE = sum(width for _, width in LAYOUT)


def _one_hot(index: Optional[int], size: int) -> List[float]:
    out = [0.0] * size
    if index is not None and 0 <= index < size:
        out[index] = 1.0
    return out


def app_slot(name: str, vocabulary: Sequence[str]) -> Optional[int]:
    """Which slot an application name occupies.

    A known application gets its stable position in `vocabulary`; anything
    else lands in the final slot. Hashing is avoided deliberately - a hash
    collision between two applications is untraceable, and the last slot
    honestly meaning "something else" is easier to debug than a slot that
    silently means two things.
    """
    if not name:
        return None
    lowered = name.strip().lower()
    for position, known in enumerate(vocabulary[: APP_SLOTS - 1]):
        if lowered == known:
            return position
    return APP_SLOTS - 1


def verb_slot(utterance: str) -> Optional[int]:
    """Bucket the leading verb of a partial transcript."""
    if not utterance:
        return None
    first = utterance.strip().lower().split(" ")[0] if utterance.strip() else ""
    for position, verb in enumerate(VERBS):
        if first == verb:
            return position
    return len(VERBS)


def extension_slot(path: str) -> Optional[int]:
    if not path:
        return None
    lowered = path.strip().lower()
    for position, ext in enumerate(EXTENSIONS[:-1]):
        if lowered.endswith(ext):
            return position
    return len(EXTENSIONS) - 1


@dataclass
class ReflexState:
    """Everything the reflex arc observes at one instant."""

    at: datetime = field(default_factory=datetime.now)
    active_app: str = ""
    #: The first word or two already transcribed. Partial by design - waiting
    #: for a full sentence defeats the purpose of a reflex.
    utterance_prefix: str = ""
    peer_speaking: bool = False
    peer_last_action: Optional[int] = None
    repo_dirty: bool = False
    active_file: str = ""

    def to_vector(self, vocabulary: Sequence[str] = ()) -> List[float]:
        """Flatten to the fixed layout. Pure, cheap, and allocation-light."""
        minutes = self.at.hour * 60 + self.at.minute
        radians = 2.0 * math.pi * minutes / 1440.0

        out: List[float] = [math.sin(radians), math.cos(radians)]
        out += _one_hot(self.at.weekday(), 7)
        out += _one_hot(app_slot(self.active_app, vocabulary), APP_SLOTS)
        out += _one_hot(verb_slot(self.utterance_prefix), len(VERBS) + 1)
        out += [1.0 if self.peer_speaking else 0.0]
        out += _one_hot(self.peer_last_action, PEER_ACTION_SLOTS)
        out += [1.0 if self.repo_dirty else 0.0]
        out += _one_hot(extension_slot(self.active_file), len(EXTENSIONS))
        return out

    def describe(self) -> Dict[str, object]:
        """A readable echo of the state, for logs and training records."""
        return {
            "at": self.at.isoformat(timespec="seconds"),
            "active_app": self.active_app,
            "utterance_prefix": self.utterance_prefix,
            "peer_speaking": self.peer_speaking,
            "repo_dirty": self.repo_dirty,
            "active_file": self.active_file,
        }


def section_of(name: str) -> Tuple[int, int]:
    """Where a named section starts and ends, for inspecting a vector."""
    offset = 0
    for section, width in LAYOUT:
        if section == name:
            return offset, offset + width
        offset += width
    raise KeyError(f"no section named {name!r}; have {[s for s, _ in LAYOUT]}")
