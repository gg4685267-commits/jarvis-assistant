"""Deciding before the sentence ends.

The deterministic path on this machine routes a request in 10-16 microseconds.
That number is not worth improving. What sits in front of it is a human taking
one to three *seconds* to finish a sentence, and every millisecond of that is
spent waiting for information that, most of the time, arrived in the first two
words. "open chrome and then..." is already an open_app at character four.

So this module routes a *growing* transcript rather than a finished one, and
commits the moment the classification has stopped changing. The saving is not
microseconds off the decision, it is the entire tail of the utterance removed
from the critical path.

**What may be committed early is deliberately narrow.** Speculating means
doing something before the user finished asking, so it is allowed only where
being wrong costs nothing anyone notices:

- `open_app`, `open_website`, `switch_app`, `read_screen`, `search_files` -
  a window opens or a read happens that nobody asked for. Recoverable,
  visible, harmless.
- `close_app` is **excluded** even though it is DIRECT: closing an editor
  mid-speculation can lose unsaved work, and no latency win is worth that.
- `copy_text` is **excluded**: the clipboard is shared state with exactly one
  slot, and overwriting it destroys whatever the user had there.
- `send_message`, anything gated, anything high-risk, and anything denied are
  **never** speculated. They wait for the whole sentence and then for the
  permission layer, which this module cannot influence.

**Stability, not confidence, is the commit signal.** A classifier is confident
about "open" the instant it sees it, and equally confident about something else
two words later. Requiring the same answer across several consecutive updates
is what separates a decision from a reflex twitch, and it is cheap because each
re-classification costs six microseconds.

**Stability covers the arguments, not only the intent.** This was found by
measuring rather than by reasoning: "go to github.com to look at the pull
request" classifies as `open_website` at "go to github.com" and again at "go to
github.com to" - a stable intent across two updates, and a committed url of
`"github.com to"`, which is not a website. An intent that has settled while its
slot is still growing is not a decision, so the whole `(intent, args)` pair has
to hold still.

**Which is why there are two stages, not one.** Requiring stable arguments made
speculation almost never fire: `intents.py` anchors its patterns `^...$`, so a
partial transcript is not a prefix of a sentence to the classifier - it is a
different complete sentence, and the extracted slot keeps changing until the
utterance ends. Measured over ten representative utterances, argument-stable
commitment fired once and saved nothing.

So the useful early signal is the intent alone, and what it buys is *warming*,
not *acting*:

    WARM    stable intent, arguments still moving  -> start the subsystem
    COMMIT  intent and arguments both stable       -> hand over a tool call

Warming carries no target and therefore has no wrong target. Knowing the next
thing is `open_app` is enough to spin up the application launcher; which
application can arrive later and cost nothing extra. That is what "pre-warming
system handlers" actually means - warm the handler, not the action.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set

import json

from ..fastpath.intents import Intent
from ..fastpath.router import FastPathRouter, RouteDecision, Tier

logger = logging.getLogger("jarvis.reflex.stream")

#: Intents safe to act on before the user has finished speaking. Every one is
#: reversible, visible, and cheap to undo. See the module docstring for the
#: two DIRECT intents deliberately left out.
SPECULATABLE: Set[Intent] = {
    Intent.OPEN_APP,
    Intent.OPEN_WEBSITE,
    Intent.SWITCH_APP,
    Intent.READ_SCREEN,
    Intent.SEARCH_FILES,
}

#: Consecutive updates that must agree before committing. Two is enough to
#: reject a single-token flicker and cheap enough to stay invisible.
MIN_STABLE_UPDATES = 2

#: Never commit before this many characters, however stable. "o" classifies
#: as nothing, but a one-character agreement between two updates is not
#: evidence of anything either.
MIN_CHARS = 6


@dataclass
class Warm:
    """A stable intent, reached before its arguments settled.

    Carries no arguments on purpose: there is no target yet, so there is no
    wrong target. A warmer may start a subsystem; it may not act.
    """

    intent: Intent
    at_chars: int
    stable_for: int

    def describe(self) -> str:
        return f"warm {self.intent.value} at {self.at_chars} chars"


@dataclass
class Commit:
    """A decision reached before the utterance finished."""

    decision: RouteDecision
    at_chars: int
    stable_for: int
    speculative: bool

    def describe(self) -> str:
        kind = "speculative" if self.speculative else "committed"
        return (
            f"{kind} {self.decision.intent.value} at {self.at_chars} chars "
            f"(stable {self.stable_for})"
        )


@dataclass
class StreamReport:
    """What the speculation actually bought, and what it got wrong."""

    utterances: int = 0
    warmed_early: int = 0
    warm_chars_saved: int = 0
    warm_correct: int = 0
    warm_wrong: int = 0
    committed_early: int = 0
    correct: int = 0
    mispeculated: int = 0
    chars_saved: int = 0
    chars_total: int = 0

    @property
    def early_rate(self) -> float:
        return (self.committed_early / self.utterances) if self.utterances else 0.0

    @property
    def accuracy(self) -> float:
        decided = self.correct + self.mispeculated
        return (self.correct / decided) if decided else 0.0

    @property
    def warm_rate(self) -> float:
        return (self.warmed_early / self.utterances) if self.utterances else 0.0

    @property
    def warm_accuracy(self) -> float:
        seen = self.warm_correct + self.warm_wrong
        return (self.warm_correct / seen) if seen else 0.0

    @property
    def warm_saved_fraction(self) -> float:
        return (self.warm_chars_saved / self.chars_total) if self.chars_total else 0.0

    @property
    def saved_fraction(self) -> float:
        return (self.chars_saved / self.chars_total) if self.chars_total else 0.0

    def describe(self) -> str:
        return (
            f"{self.utterances} utterances | "
            f"WARM {self.warmed_early} ({self.warm_rate:.0%}), "
            f"{self.warm_accuracy:.0%} right, "
            f"{self.warm_saved_fraction:.0%} earlier | "
            f"COMMIT {self.committed_early} ({self.early_rate:.0%}), "
            f"{self.accuracy:.0%} right, {self.saved_fraction:.0%} earlier"
        )


class StreamingRouter:
    """Routes a transcript as it arrives, and commits when it stops changing.

    One instance handles one utterance: `feed()` per partial, `final()` once at
    the end. `reset()` starts the next. State is per-utterance by design -
    carrying stability counts across sentences would let the end of one commit
    the beginning of the next.
    """

    def __init__(
        self,
        router: Optional[FastPathRouter] = None,
        *,
        min_stable: int = MIN_STABLE_UPDATES,
        min_chars: int = MIN_CHARS,
        speculatable: Optional[Set[Intent]] = None,
    ) -> None:
        self.router = router or FastPathRouter()
        self.min_stable = int(min_stable)
        self.min_chars = int(min_chars)
        self.speculatable = set(
            SPECULATABLE if speculatable is None else speculatable
        )
        self.report = StreamReport()
        self._warmers: Dict[Intent, List[Callable[[Intent], None]]] = {}
        self.reset()

    @staticmethod
    def _key(decision: RouteDecision) -> str:
        """Identity of a decision: the intent *and* the slots it extracted."""
        args = json.dumps(decision.tool_args, sort_keys=True, default=str)
        return f"{decision.intent.value}|{args}"

    def reset(self) -> None:
        self._last_key: Optional[str] = None
        self._last_intent: Optional[Intent] = None
        self._stable = 0
        self._intent_stable = 0
        self._commit: Optional[Commit] = None
        self._warm: Optional[Warm] = None
        self._seen_chars = 0

    def on_warm(self, intent: Intent, warmer: Callable[[Intent], None]) -> None:
        """Register preparation to run when `intent` is committed early."""
        self._warmers.setdefault(intent, []).append(warmer)

    # ---- the stream ---------------------------------------------------------

    def feed(self, partial: str) -> Optional[Commit]:
        """Take a growing transcript. Returns a Commit the first time it fires."""
        text = str(partial or "")
        self._seen_chars = len(text)

        if self._commit is not None:
            return None  # already decided; later tokens are for `final()`

        if len(text.strip()) < self.min_chars:
            return None

        decision = self.router.route(text)

        # Stage one: the intent alone, enough to start a subsystem.
        if decision.intent is self._last_intent:
            self._intent_stable += 1
        else:
            self._last_intent = decision.intent
            self._intent_stable = 1

        if (
            self._warm is None
            and self._intent_stable >= self.min_stable
            and self._may_speculate(decision.intent)
        ):
            self._warm = Warm(decision.intent, len(text), self._intent_stable)
            self._fire_warmers(decision.intent)
            logger.debug("stream: %s", self._warm.describe())

        # Stage two: intent and arguments both settled.
        key = self._key(decision)
        if key != self._last_key:
            self._last_key = key
            self._stable = 1
            return None

        self._stable += 1
        if self._stable < self.min_stable:
            return None

        if not self._may_commit(decision):
            return None

        self._commit = Commit(
            decision=decision,
            at_chars=len(text),
            stable_for=self._stable,
            speculative=True,
        )
        logger.debug("stream: %s", self._commit.describe())
        return self._commit

    def _may_speculate(self, intent: Intent) -> bool:
        return intent in self.speculatable

    def _may_commit(self, decision: RouteDecision) -> bool:
        """Only reversible DIRECT work may run ahead of the full sentence."""
        if decision.tier is not Tier.DIRECT:
            return False
        if decision.intent not in self.speculatable:
            return False
        return decision.tool_name is not None

    def _fire_warmers(self, intent: Intent) -> None:
        for warmer in self._warmers.get(intent, []):
            try:
                warmer(intent)
            except Exception:  # a failed warm must never fail the utterance
                logger.exception("stream warmer for %s failed", intent.value)

    def final(self, complete: str) -> RouteDecision:
        """Route the finished utterance and score any speculation against it."""
        text = str(complete or "")
        truth = self.router.route(text)

        self.report.utterances += 1
        self.report.chars_total += len(text)

        if self._warm is not None:
            self.report.warmed_early += 1
            self.report.warm_chars_saved += max(0, len(text) - self._warm.at_chars)
            if self._warm.intent is truth.intent:
                self.report.warm_correct += 1
            else:
                self.report.warm_wrong += 1

        if self._commit is not None:
            self.report.committed_early += 1
            saved = max(0, len(text) - self._commit.at_chars)
            self.report.chars_saved += saved
            # Compared on intent AND arguments: opening the right kind of
            # thing at the wrong address is still a mispeculation.
            if self._key(self._commit.decision) == self._key(truth):
                self.report.correct += 1
            else:
                self.report.mispeculated += 1
                logger.info(
                    "mispeculated %s -> %s",
                    self._key(self._commit.decision), self._key(truth),
                )

        self.reset()
        return truth

    @property
    def commit(self) -> Optional[Commit]:
        return self._commit

    @property
    def warm(self) -> Optional[Warm]:
        return self._warm


def stream_words(utterance: str) -> Sequence[str]:
    """Split an utterance into the growing prefixes a transcriber would emit.

    A convenience for measuring and testing. Real partials arrive mid-word and
    get revised; this is the well-behaved case, which makes it an optimistic
    estimate of the saving rather than a pessimistic one.
    """
    words = str(utterance or "").split()
    return tuple(" ".join(words[: i + 1]) for i in range(len(words)))
