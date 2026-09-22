"""Every threshold in one file, because a threshold buried in a branch is a
threshold nobody can tune.

These are the T-values the policy gate reads. They live apart from the decision
engine on purpose: the engine produces *beliefs with confidences*, and this
file decides *what a confidence entitles you to do*. Keeping them separate is
what makes the gate auditable - you can read the entire authority model without
reading a line of inference code.

The asymmetry throughout is deliberate. Every threshold fails toward doing
nothing: an uncertain command is ignored, an uncertain target asks, an
uncertain completion waits. The only thing a low confidence can ever cause is
inaction, never a guess that acts.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# Decision thresholds
# ---------------------------------------------------------------------------

#: Below this, the utterance is not a command at all and is dropped silently.
#: Set low because the cost of missing a real command is a repeat, while the
#: cost of a false positive is an unwanted action.
IS_COMMAND_MIN: Final[float] = 0.50

#: Below this, we know it is a command but not which one. Wait for more words
#: rather than guessing an intent.
INTENT_MIN: Final[float] = 0.55

#: Below this, we cannot identify which element the user means, so we show
#: numbered overlays and let them pick. This is a *feature path*, not a failure
#: path - asking beats clicking the wrong thing.
TARGET_MIN: Final[float] = 0.45

#: At or above this, the sentence is considered finished and may be committed.
COMPLETE_MIN: Final[float] = 0.60

#: At or above this, the action is treated as destructive and needs a human.
DESTRUCTIVE_MIN: Final[float] = 0.50

#: Below this, the user is probably talking to a person, not to the assistant.
#: Applies only when no wake word was used; an explicit wake word bypasses it.
ADDRESSED_MIN: Final[float] = 0.55

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

#: Silence after which we commit whatever we have, regardless of `complete`.
SILENCE_COMMIT_MS: Final[int] = 900

#: Ignore partial transcripts that arrive faster than this. Speech APIs emit
#: several revisions per word; deciding on every one burns budget for nothing.
DEBOUNCE_MS: Final[int] = 120

#: Hard cap on concurrent decision passes. Two lets a fresh transcript start
#: before the previous finishes; three only adds contention.
MAX_IN_FLIGHT: Final[int] = 2

#: A decision that has not returned in this long is abandoned. The transcript
#: has almost certainly moved on.
DECISION_TIMEOUT_MS: Final[int] = 1200

#: Decision budget for the fast tier. Exceeding it is a telemetry event, not an
#: error - the answer is still used if it arrives before the commit.
FAST_BUDGET_MS: Final[int] = 350

# ---------------------------------------------------------------------------
# Targeting
# ---------------------------------------------------------------------------

#: Maximum elements pulled into a DOM snapshot. The snapshot goes into a prompt
#: and into a scoring loop; unbounded pages would blow both.
MAX_SNAPSHOT_ELEMENTS: Final[int] = 60

#: Maximum characters of text kept per element. Page-controlled text is
#: untrusted input, and a long one is either a layout accident or an attack.
MAX_ELEMENT_TEXT: Final[int] = 120

#: How many numbered overlays to show when the target is ambiguous.
MAX_OVERLAY_CHOICES: Final[int] = 9

#: Two candidates whose scores differ by less than this are a tie, and a tie
#: goes to the overlay rather than to the first one sorted.
TIE_MARGIN: Final[float] = 0.08
