"""The Conductor: speech in, a single browser action out, decided while you talk.

    mic -> partial transcripts -> seven parallel questions -> policy gate -> act

Wiring, in the project's existing parts wherever one exists:

    voice/ + speech/        already produce the audio and the transcript
    conductor/transcript    NEW - revision tracking, debounce, bounded in-flight
    conductor/questions     NEW - the seven, answered lexically or by a model
    conductor/targets       NEW - DOM snapshot to one element, through the fence
    conductor/gate          NEW - thresholds as code, no inference
    tools/browser/          already executes navigate / click / type via Playwright
    permissions/            already owns confirmation and the financial hard-deny

Two properties worth knowing before using it:

**It runs with no model.** The lexical answerer handles the whole of the common
path deterministically, which matters because no provider is currently
reachable on this machine. An `Escalator` slots in when one is.

**Page text is untrusted end to end.** Element labels reach a prompt only via
`Element.describe()`, which routes through `perception.untrusted.fence`.

    engine = DecisionEngine()
    stream = TranscriptStream()
    stream.push("go to youtube")
    d = await engine.decide(Situation(transcript="go to youtube", revision=1))
    d.verdict      # Verdict.ACT
"""

from __future__ import annotations

from .constants import (
    ADDRESSED_MIN,
    COMPLETE_MIN,
    DEBOUNCE_MS,
    DESTRUCTIVE_MIN,
    INTENT_MIN,
    IS_COMMAND_MIN,
    MAX_IN_FLIGHT,
    SILENCE_COMMIT_MS,
    TARGET_MIN,
)
from .engine import Decision, DecisionEngine, Escalator, Situation
from .gate import PolicyGate, Ruling, Verdict
from .questions import Answer, Beliefs, Intent, Lexical, Question
from .targets import Element, Match, Snapshot, overlay_prompt, phrase, resolve, score
from .transcript import InFlight, Partial, Pass, TranscriptStream

__all__ = [
    "IS_COMMAND_MIN",
    "INTENT_MIN",
    "TARGET_MIN",
    "COMPLETE_MIN",
    "DESTRUCTIVE_MIN",
    "ADDRESSED_MIN",
    "SILENCE_COMMIT_MS",
    "DEBOUNCE_MS",
    "MAX_IN_FLIGHT",
    "TranscriptStream",
    "Partial",
    "InFlight",
    "Pass",
    "Question",
    "Intent",
    "Answer",
    "Beliefs",
    "Lexical",
    "Element",
    "Snapshot",
    "Match",
    "resolve",
    "score",
    "phrase",
    "overlay_prompt",
    "PolicyGate",
    "Verdict",
    "Ruling",
    "DecisionEngine",
    "Situation",
    "Decision",
    "Escalator",
]
