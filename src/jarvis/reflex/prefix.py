"""Keeping the prompt prefix byte-identical so the KV cache can hit.

Prefix caching is not something a prompt asks for; it is something a prompt
either qualifies for or does not. Providers and local engines (PagedAttention,
radix trees) reuse the computed key/value tensors for a request whose leading
tokens exactly match a previous one. Exactly. One changed byte at position 40
throws away the cached work for every token after it.

Which makes the failure mode nasty: nothing errors. A timestamp in the system
header, a tool list built from a set, a dict that serialises in a different
order - and the prefix silently stops matching, latency quietly doubles, and
no log line says why. This module's job is to make that loud.

`PrefixCache` holds the static half, fingerprints it, and refuses to let it
drift: `assemble()` returns prefix + dynamic separately, and `record()`
notices when the fingerprint changes between turns and says so. The
`nondeterminism` check goes further and builds the same prefix twice from the
same inputs, which catches set-ordering and timestamp bugs before they reach
a provider.

This measures and protects cache *eligibility*. It does not implement a KV
cache - that lives in the inference engine, and no amount of Python here can
make a provider reuse tensors it has already discarded.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("jarvis.reflex.prefix")

#: Rough characters-per-token for English prose plus JSON schemas. Only used
#: for reporting; nothing depends on its accuracy.
CHARS_PER_TOKEN = 3.6


def _canonical(value: Any) -> str:
    """Serialise deterministically: sorted keys, stable separators, no spaces.

    `sort_keys` is the whole point. A tool schema built from a dict comprehension
    has no guaranteed order across processes, and an unsorted dump of it is a
    cache break that appears and disappears between runs.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def fingerprint(text: str) -> str:
    """A short, stable identity for a prefix."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class PrefixReport:
    """What happened to the cache across the turns observed so far."""

    turns: int = 0
    hits: int = 0
    breaks: int = 0
    prefix_tokens: int = 0
    break_reasons: List[str] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        # The first turn cannot hit - there is nothing to hit against - so it
        # is excluded from the denominator rather than counted as a miss.
        eligible = max(self.turns - 1, 0)
        return (self.hits / eligible) if eligible else 0.0

    @property
    def tokens_reused(self) -> int:
        return self.hits * self.prefix_tokens

    def describe(self) -> str:
        return (
            f"{self.turns} turns, {self.hits} cache-eligible "
            f"({self.hit_rate:.0%}), {self.breaks} breaks, "
            f"~{self.prefix_tokens} prefix tokens, "
            f"~{self.tokens_reused} tokens reused"
        )


class PrefixCache:
    """Assembles prompts as [immutable prefix][dynamic tail] and polices the seam."""

    def __init__(
        self,
        system: str,
        tools: Sequence[Dict[str, Any]] = (),
        *,
        separator: str = "\n\n",
    ) -> None:
        self.system = system
        #: Sorted by name so the caller's iteration order cannot leak in.
        self.tools = sorted(tools, key=lambda t: str(t.get("name", "")))
        self.separator = separator
        self._last: Optional[str] = None
        self.report = PrefixReport()
        self.report.prefix_tokens = self.estimated_tokens()

    # ---- assembly -----------------------------------------------------------

    def static_prefix(self) -> str:
        """The half that must never change. Built the same way every time."""
        parts = [self.system.strip()]
        for tool in self.tools:
            parts.append(_canonical(tool))
        return self.separator.join(parts)

    def assemble(self, dynamic: str) -> Tuple[str, str]:
        """Return (prefix, dynamic) rather than one joined string.

        Separated on purpose: a caller that receives one blob will eventually
        interpolate something into the middle of it, and that is exactly the
        edit this module exists to prevent.
        """
        return self.static_prefix(), dynamic

    def estimated_tokens(self) -> int:
        return int(len(self.static_prefix()) / CHARS_PER_TOKEN)

    # ---- policing -----------------------------------------------------------

    def record(self) -> bool:
        """Note one turn. True when the prefix was reusable, False on a break."""
        current = self.static_prefix()
        digest = fingerprint(current)
        self.report.turns += 1

        if self._last is None:
            self._last = digest
            return False

        if digest == self._last:
            self.report.hits += 1
            return True

        self.report.breaks += 1
        reason = f"prefix changed {self._last} -> {digest} at turn {self.report.turns}"
        self.report.break_reasons.append(reason)
        logger.warning("KV cache break: %s", reason)
        self._last = digest
        self.report.prefix_tokens = self.estimated_tokens()
        return False

    def nondeterminism(self, rounds: int = 3) -> Optional[str]:
        """Build the prefix repeatedly; report the first instability found.

        Catches the bugs that only show up across processes - unsorted
        collections, embedded clocks, object reprs carrying an address - by
        checking within one process first, where it is cheap.
        """
        first = self.static_prefix()
        for attempt in range(1, int(rounds)):
            again = self.static_prefix()
            if again != first:
                for position, (a, b) in enumerate(zip(first, again)):
                    if a != b:
                        return (
                            f"prefix is not deterministic: rebuild {attempt} "
                            f"differs at character {position} "
                            f"({a!r} vs {b!r})"
                        )
                return (
                    f"prefix is not deterministic: rebuild {attempt} differs in "
                    f"length ({len(first)} vs {len(again)})"
                )
        return None

    # ---- mutation -----------------------------------------------------------

    def set_tools(self, tools: Sequence[Dict[str, Any]]) -> bool:
        """Replace the tool list. True when this actually broke the prefix.

        Tool definitions are the largest part of the prefix and the part most
        likely to be rebuilt per turn out of habit. Returning whether the swap
        changed anything lets a caller notice it is paying for a rebuild that
        produced identical bytes.
        """
        before = self.static_prefix()
        self.tools = sorted(tools, key=lambda t: str(t.get("name", "")))
        changed = self.static_prefix() != before
        if changed:
            self.report.prefix_tokens = self.estimated_tokens()
        return changed
