"""JARVIS Taste - turning raw behavioural signals into observations.

`PreferenceStore.observe` is deliberately low-level: a subject, a value, a
weight. Real signals are messier - a window-focus event fires the instant an
app opens and keeps firing while it stays focused, a site gets visited five
times in the same minute while someone reads a thread. `BehaviourObserver` is
the seam that turns that raw, bursty stream into the tidy, deduplicated
observations the confidence model expects to receive.

Weighting reflects how strong a signal each kind of event is:

- passive signals (an app opened, a site visited, a tool used) are ordinary
  inference, weight 1.0 - exactly like any other observation.
- a made choice is mildly stronger evidence than passive use, because it is
  comparative: something was picked over an alternative.
- an explicit statement ("I prefer dark mode") is the strongest signal there
  is and is recorded with `source="explicit"` so the provenance layer can
  always tell a stated preference from an inferred one, and so it climbs the
  confidence curve faster than passive repetition would.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, Optional, Sequence, Tuple

from .model import Domain, Preference, PreferenceStore

logger = logging.getLogger(__name__)

#: Evidence weight per signal kind. Explicit statements outrank inference by
#: design: one explicit statement already crosses into CANDIDATE territory,
#: something no single inferred observation can do.
INFERRED_WEIGHT = 1.0
CHOICE_WEIGHT = 1.5
EXPLICIT_WEIGHT = 3.0

#: A burst of the same signal within this many seconds counts as one event.
BURST_WINDOW_SECONDS = 10.0


class BehaviourObserver:
    """Converts raw signals into deduplicated `PreferenceStore` observations."""

    def __init__(self, store: PreferenceStore):
        self.store = store
        self.logger = logging.getLogger("jarvis.taste")
        self._last_seen: Dict[Tuple[str, str], datetime] = {}

    def _is_burst_repeat(self, key: Tuple[str, str], at: datetime) -> bool:
        """True if this signal is a repeat of the same key within the burst window.

        The window slides: each call (even a deduplicated one) refreshes the
        timestamp, so five firings spread across ten seconds collapse into
        one observation instead of leaking through once the window "expires"
        mid-burst.
        """
        last = self._last_seen.get(key)
        self._last_seen[key] = at
        return last is not None and (at - last).total_seconds() < BURST_WINDOW_SECONDS

    # ---- passive signals ----------------------------------------------

    def on_app_opened(
        self,
        name: str,
        domain: Domain = Domain.APPS,
        at: Optional[datetime] = None,
    ) -> Optional[Preference]:
        at = at or datetime.now()
        if self._is_burst_repeat(("app", name), at):
            return None
        return self.store.observe(
            "apps.opened", name, domain, source="inferred", weight=INFERRED_WEIGHT, at=at
        )

    def on_site_visited(
        self,
        url: str,
        domain: Domain = Domain.WEBSITES,
        at: Optional[datetime] = None,
    ) -> Optional[Preference]:
        at = at or datetime.now()
        if self._is_burst_repeat(("site", url), at):
            return None
        return self.store.observe(
            "sites.visited", url, domain, source="inferred", weight=INFERRED_WEIGHT, at=at
        )

    def on_tool_used(
        self,
        tool: str,
        domain: Domain = Domain.TOOLS,
        at: Optional[datetime] = None,
    ) -> Optional[Preference]:
        at = at or datetime.now()
        if self._is_burst_repeat(("tool", tool), at):
            return None
        return self.store.observe(
            "tools.used", tool, domain, source="inferred", weight=INFERRED_WEIGHT, at=at
        )

    # ---- comparative and explicit signals ------------------------------

    def on_choice_made(
        self,
        subject: str,
        chosen: str,
        rejected: Sequence[str] = (),
        domain: Domain = Domain.WORKFLOWS,
        at: Optional[datetime] = None,
    ) -> Optional[Preference]:
        """A choice among alternatives - stronger evidence than passive use.

        `rejected` is accepted for callers that already know the alternatives
        that were on offer, but a single pass-over is not recorded as
        negative evidence against them: only a value that itself accumulates
        repeated, chosen evidence earns a preference of its own, and only
        repeated *contradicting* choices are able to overtake an established
        rival (see `PreferenceStore._apply_contradiction`).
        """
        at = at or datetime.now()
        key = ("choice", f"{subject}:{chosen}")
        if self._is_burst_repeat(key, at):
            return None
        return self.store.observe(
            subject, chosen, domain, source="choice", weight=CHOICE_WEIGHT, at=at
        )

    def on_explicit_statement(
        self,
        subject: str,
        value: str,
        domain: Domain = Domain.WORK_HABITS,
        at: Optional[datetime] = None,
    ) -> Preference:
        """A directly stated preference. Never deduplicated or delayed."""
        at = at or datetime.now()
        return self.store.observe(
            subject, value, domain, source="explicit", weight=EXPLICIT_WEIGHT, at=at
        )
