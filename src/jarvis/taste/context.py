"""JARVIS Taste - exposing learned preferences to the planner, honestly.

Two jobs live here, and they are kept separate on purpose:

- `PreferenceContext` is what a planner actually consumes: a short, relevant
  block of text to fold into a prompt, and a ranking helper for reordering
  candidate results by what this person tends to prefer. It only ever
  surfaces preferences the current request is actually about - injecting the
  full preference table into every prompt would be noise, and would leak
  inferred, possibly-wrong guesses into contexts that never asked for them.
- `ProvenanceView` is the accountability layer: for anyone (a user, a
  debugging session) asking "what do you think you know about me and why",
  it buckets every preference by how sure the system actually is, so an
  inference is never mistaken for a fact.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence

from .model import Domain, Preference, PreferenceStatus, PreferenceStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

#: Below this, a preference is thin enough (a bare OBSERVATION) that it is
#: not worth surfacing into a prompt uninvited - see module docstring.
MIN_SURFACE_CONFIDENCE = 0.3


def _tokens(text: str) -> set:
    return set(_TOKEN_RE.findall((text or "").lower()))


class PreferenceContext:
    """Planner-facing view over a `PreferenceStore`."""

    def __init__(self, store: PreferenceStore):
        self.store = store
        self.logger = logging.getLogger("jarvis.taste")

    def for_request(
        self,
        text: str,
        domains: Optional[Sequence[Domain]] = None,
        limit: int = 6,
        now: Optional[datetime] = None,
    ) -> str:
        """A compact block of preferences relevant to `text`, or "".

        Relevance is a plain keyword match between the request and each
        preference's subject/value - deliberately simple, and deliberately
        conservative: nothing surfaces unless a token actually overlaps, so
        an unrelated request gets nothing rather than a dump of unrelated
        inferences. `now` follows the same convention as `PreferenceStore`
        reads: defaults to wall-clock time, overridable for deterministic
        testing of recency decay.
        """
        request_tokens = _tokens(text)
        if not request_tokens:
            return ""

        candidates = self.store.all(now=now)
        relevant: List[Preference] = []
        for pref in candidates:
            if pref.confidence < MIN_SURFACE_CONFIDENCE:
                continue
            if pref.status == PreferenceStatus.CONTRADICTED:
                continue
            if domains is not None and pref.domain not in domains:
                continue
            haystack = _tokens(f"{pref.subject} {pref.value}")
            if haystack & request_tokens:
                relevant.append(pref)

        if not relevant:
            return ""

        relevant.sort(key=lambda p: p.confidence, reverse=True)
        lines = [
            f"- {p.subject} -> {p.value} "
            f"({p.status.value}, confidence {p.confidence:.2f})"
            for p in relevant[:limit]
        ]
        return "Known preferences relevant to this request:\n" + "\n".join(lines)

    def rank(
        self,
        candidates: Sequence[Any],
        key: Callable[[Any], Any],
        domain: Optional[Domain] = None,
        now: Optional[datetime] = None,
    ) -> List[Any]:
        """Reorder `candidates` by learned preference, highest confidence first.

        `key(item)` extracts the value to match against stored preference
        values (case-insensitive). Items with no matching preference keep
        their relative order and sort after anything that does match -
        unknown is not the same as disliked.
        """
        prefs = self.store.all(now=now)
        if domain is not None:
            prefs = [p for p in prefs if p.domain == domain]

        score: Dict[str, float] = {}
        for pref in prefs:
            if pref.status == PreferenceStatus.CONTRADICTED:
                continue
            value_key = str(pref.value).lower()
            score[value_key] = max(score.get(value_key, 0.0), pref.confidence)

        return sorted(
            candidates,
            key=lambda item: -score.get(str(key(item)).lower(), 0.0),
        )


class ProvenanceView:
    """An honest accounting of what is known, guessed, or out of date.

    Bucket assignment is priority-ordered and mutually exclusive per
    preference:

    1. STALE or CONTRADICTED            -> possibly_outdated (decayed/overtaken)
    2. source == "explicit"             -> explicitly_preferred (the user said so)
    3. STABLE, deliberately chosen      -> known (repeated, deliberate choices)
    4. STABLE, passively observed       -> observed (repeated passive behaviour)
    5. CANDIDATE                        -> inferred (a pattern is forming)
    6. OBSERVATION                      -> uncertain (a single/thin data point)

    Rules (5)-(6) are the ones that matter most: OBSERVATION and CANDIDATE
    can only ever land in `inferred` or `uncertain`, never in `known` - a
    thin or emerging pattern must never be presented as settled fact.
    """

    def __init__(self, store: PreferenceStore):
        self.store = store
        self.logger = logging.getLogger("jarvis.taste")

    def report(self, now: Optional[datetime] = None) -> Dict[str, List[Dict[str, Any]]]:
        buckets: Dict[str, List[Dict[str, Any]]] = {
            "known": [],
            "observed": [],
            "inferred": [],
            "explicitly_preferred": [],
            "uncertain": [],
            "possibly_outdated": [],
        }

        for pref in self.store.all(now=now):
            buckets[self._bucket_for(pref)].append(pref.to_dict())

        return buckets

    @staticmethod
    def _bucket_for(pref: Preference) -> str:
        if pref.status in (PreferenceStatus.STALE, PreferenceStatus.CONTRADICTED):
            return "possibly_outdated"
        if pref.source == "explicit":
            return "explicitly_preferred"
        if pref.status == PreferenceStatus.STABLE:
            return "known" if pref.source == "choice" else "observed"
        if pref.status == PreferenceStatus.CANDIDATE:
            return "inferred"
        return "uncertain"  # PreferenceStatus.OBSERVATION
