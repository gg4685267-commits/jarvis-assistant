"""The seven questions, and two ways of answering them.

The architecture asks seven things of every partial transcript. What it does
not say is *who answers them* - and that turns out to be the load-bearing
decision, because this machine currently has no model provider reachable at
all. A design in which all seven questions require an LLM is a design that
does not run here.

So each question has two answerers:

- **`Lexical`** - deterministic, sub-millisecond, no network, always available.
  Scores against vocabularies and shapes. It is not clever and does not need to
  be: "go to youtube" is not a hard classification problem, and the overwhelming
  majority of real commands are of that kind.
- **`Modelled`** - one batched call that answers all seven at once, used when a
  provider is reachable and the lexical answerer is not confident.

The escalation rule is the project's existing one: enter at the cheapest tier
that can satisfy the question, escalate on low confidence, never the reverse.
A system that calls a model for "scroll down" has misunderstood the problem.

**Confidence here means calibrated abstention, not certainty.** Every answerer
is required to return a low number when it does not know, because the policy
gate's entire safety argument is that a low confidence causes inaction. An
answerer that is confidently wrong defeats the gate; an answerer that is
honestly unsure is handled correctly by construction.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger("jarvis.conductor.questions")


class Question(str, Enum):
    """The seven. Named exactly as the architecture names them."""

    IS_COMMAND = "is_command"
    INTENT = "intent"
    TARGET = "target"
    SITE = "site"
    COMPLETE = "complete"
    DESTRUCTIVE = "destructive"
    ADDRESSED_TO_ME = "addressed_to_me"


class Intent(str, Enum):
    """What the user wants the browser to do."""

    NAVIGATE = "navigate"
    CLICK = "click"
    TYPE = "type"
    SEARCH = "search"
    BACK = "back"
    FORWARD = "forward"
    SCROLL = "scroll"
    CLOSE = "close"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Answer:
    """One question, answered, with the confidence that entitles it to act."""

    question: Question
    value: object
    confidence: float
    source: str = "lexical"
    evidence: str = ""

    @property
    def truth(self) -> bool:
        """For the yes/no questions."""
        return bool(self.value)

    def at_least(self, threshold: float) -> bool:
        return self.confidence >= threshold


@dataclass
class Beliefs:
    """All seven answers for one revision of the transcript."""

    answers: Dict[Question, Answer] = field(default_factory=dict)
    revision: int = 0
    elapsed_ms: float = 0.0

    def get(self, q: Question) -> Optional[Answer]:
        return self.answers.get(q)

    def confidence(self, q: Question) -> float:
        a = self.answers.get(q)
        return a.confidence if a else 0.0

    def value(self, q: Question, default=None):
        a = self.answers.get(q)
        return a.value if a else default

    def truth(self, q: Question) -> bool:
        a = self.answers.get(q)
        return bool(a and a.truth)

    def to_dict(self) -> dict:
        return {
            "revision": self.revision,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "answers": {
                q.value: {
                    "value": a.value.value if isinstance(a.value, Enum) else a.value,
                    "confidence": round(a.confidence, 3),
                    "source": a.source,
                }
                for q, a in self.answers.items()
            },
        }


# ---------------------------------------------------------------------------
# vocabularies
# ---------------------------------------------------------------------------

_INTENT_CUES: Dict[Intent, Sequence[str]] = {
    Intent.NAVIGATE: ("go to", "open", "navigate to", "visit", "take me to",
                      "pull up", "load"),
    Intent.SEARCH: ("search for", "search", "look up", "find", "google",
                    "look for"),
    Intent.CLICK: ("click", "press", "tap", "select", "choose", "hit",
                   "click on"),
    Intent.TYPE: ("type", "enter", "write", "fill in", "put in", "input"),
    Intent.BACK: ("go back", "back", "previous page"),
    Intent.FORWARD: ("go forward", "forward", "next page"),
    Intent.SCROLL: ("scroll", "scroll down", "scroll up", "page down",
                    "page up", "go down", "go up"),
    Intent.CLOSE: ("close", "close tab", "close this", "dismiss"),
}

#: Words that mean the action cannot be taken back. The gate turns any hit here
#: into a human confirmation, so a false positive costs one keypress and a
#: false negative costs the thing itself.
_DESTRUCTIVE_CUES = (
    "delete", "remove", "buy", "purchase", "pay", "order", "checkout",
    "confirm order", "place order", "send", "submit", "post", "publish",
    "transfer", "withdraw", "unsubscribe", "cancel subscription",
    "deactivate", "close account", "empty", "clear all", "wipe", "format",
    "uninstall", "revoke", "sign out everywhere",
)

#: Payment intent specifically. Never confirmable - the existing financial
#: guard hard-denies it and this question exists to route there, not to decide.
_FINANCIAL_CUES = (
    "buy", "purchase", "pay", "checkout", "place order", "confirm order",
    "transfer money", "send money", "withdraw",
)

_ADDRESS_CUES = ("jarvis", "hey jarvis", "assistant", "computer")

#: Speech that is plainly conversation, not instruction.
_NOT_COMMAND_CUES = (
    "i think", "i mean", "you know", "what do you", "how are you",
    "yeah", "uh", "um", "hmm", "okay so", "well i", "anyway",
)

_INCOMPLETE_TAILS = (
    "to", "the", "a", "an", "and", "or", "for", "of", "in", "on", "at",
    "with", "go", "open", "click", "type", "search", "my", "that", "this",
)

_URLISH = re.compile(
    r"\b([a-z0-9][a-z0-9\-]{1,60}\.(com|org|net|io|dev|ai|co|in|app|gov|edu))\b",
    re.IGNORECASE,
)

_KNOWN_SITES = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "wikipedia": "https://www.wikipedia.org",
    "amazon": "https://www.amazon.in",
    "twitter": "https://x.com",
    "x": "https://x.com",
    "linkedin": "https://www.linkedin.com",
    "reddit": "https://www.reddit.com",
    "maps": "https://maps.google.com",
    "drive": "https://drive.google.com",
    "whatsapp": "https://web.whatsapp.com",
}


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def _first_cue(text: str, cues: Sequence[str]) -> Optional[str]:
    """Longest matching cue, so "go back" beats "go"."""
    hits = [c for c in cues if c in text]
    return max(hits, key=len) if hits else None


# ---------------------------------------------------------------------------
# the lexical answerer
# ---------------------------------------------------------------------------


class Lexical:
    """Deterministic answers to all seven questions. No model, no network.

    Every method returns a confidence that is genuinely graded rather than a
    hardcoded 0.9, because the gate's thresholds are only meaningful if the
    numbers feeding them vary with the actual evidence.
    """

    source = "lexical"

    def __init__(self, wake_words: Sequence[str] = _ADDRESS_CUES) -> None:
        self.wake_words = tuple(w.lower() for w in wake_words)

    # -- 1 -------------------------------------------------------------------

    def is_command(self, text: str) -> Answer:
        t = _norm(text)
        if not t:
            return Answer(Question.IS_COMMAND, False, 0.0, self.source, "empty")
        conversational = _first_cue(t, _NOT_COMMAND_CUES)
        cue = None
        for cues in _INTENT_CUES.values():
            cue = cue or _first_cue(t, cues)
        if cue and not conversational:
            # An imperative at the start is the strongest signal there is.
            leading = any(t.startswith(c) for cs in _INTENT_CUES.values() for c in cs)
            conf = 0.92 if leading else 0.7
            return Answer(Question.IS_COMMAND, True, conf, self.source,
                          f"imperative cue '{cue}'")
        if conversational:
            return Answer(Question.IS_COMMAND, False, 0.75, self.source,
                          f"conversational marker '{conversational}'")
        if _URLISH.search(t):
            return Answer(Question.IS_COMMAND, True, 0.6, self.source,
                          "bare domain")
        return Answer(Question.IS_COMMAND, False, 0.35, self.source,
                      "no imperative cue")

    # -- 2 -------------------------------------------------------------------

    def intent(self, text: str) -> Answer:
        t = _norm(text)
        scored: List[tuple] = []
        for intent, cues in _INTENT_CUES.items():
            cue = _first_cue(t, cues)
            if not cue:
                continue
            # Leading cues are worth more; longer cues are more specific.
            base = 0.6 + min(0.25, len(cue.split()) * 0.09)
            if t.startswith(cue):
                base += 0.12
            scored.append((base, intent, cue))
        if not scored:
            if _URLISH.search(t):
                return Answer(Question.INTENT, Intent.NAVIGATE, 0.62,
                              self.source, "bare domain implies navigate")
            return Answer(Question.INTENT, Intent.UNKNOWN, 0.0, self.source,
                          "no cue matched")
        scored.sort(reverse=True)
        best, intent, cue = scored[0]
        # Competing cues of similar strength mean genuine ambiguity.
        if len(scored) > 1 and (best - scored[1][0]) < 0.1:
            best -= 0.18
        # "search for cats on youtube" is a search, not a navigate, even though
        # both cues fire. Search wins when it leads.
        return Answer(Question.INTENT, intent, min(0.97, best), self.source,
                      f"cue '{cue}'")

    # -- 3 -------------------------------------------------------------------

    def target(self, text: str, elements: Optional[Sequence] = None) -> Answer:
        """Which element. Delegated to `targets.resolve` when a snapshot exists."""
        from .targets import resolve  # noqa: PLC0415 - avoids an import cycle

        if not elements:
            return Answer(Question.TARGET, None, 0.0, self.source,
                          "no DOM snapshot")
        match = resolve(text, elements)
        if match is None:
            return Answer(Question.TARGET, None, 0.0, self.source,
                          "nothing in the snapshot matched")
        return Answer(Question.TARGET, match.element, match.confidence,
                      self.source, match.why)

    # -- 4 -------------------------------------------------------------------

    def site(self, text: str, current_url: str = "") -> Answer:
        t = _norm(text)
        m = _URLISH.search(t)
        if m:
            host = m.group(1)
            return Answer(Question.SITE, f"https://{host}", 0.95, self.source,
                          f"explicit domain '{host}'")
        for name, url in _KNOWN_SITES.items():
            if re.search(rf"\b{re.escape(name)}\b", t):
                return Answer(Question.SITE, url, 0.85, self.source,
                              f"known site '{name}'")
        if current_url:
            return Answer(Question.SITE, current_url, 0.4, self.source,
                          "falling back to the current page")
        return Answer(Question.SITE, None, 0.0, self.source, "no site named")

    # -- 5 -------------------------------------------------------------------

    def complete(self, text: str, final: bool = False) -> Answer:
        """Whether the sentence is finished enough to act on."""
        t = _norm(text)
        if final:
            return Answer(Question.COMPLETE, True, 0.99, self.source,
                          "speech engine marked it final")
        if not t:
            return Answer(Question.COMPLETE, False, 0.0, self.source, "empty")
        words = t.split()
        tail = words[-1]
        if tail in _INCOMPLETE_TAILS:
            return Answer(Question.COMPLETE, False, 0.12, self.source,
                          f"dangling '{tail}'")
        intent = self.intent(t)
        # A recognised intent plus an object is a complete thought.
        if intent.value is not Intent.UNKNOWN and len(words) >= 3:
            return Answer(Question.COMPLETE, True, 0.78, self.source,
                          "intent plus object")
        if intent.value in (Intent.BACK, Intent.FORWARD, Intent.SCROLL,
                            Intent.CLOSE) and len(words) >= 1:
            return Answer(Question.COMPLETE, True, 0.85, self.source,
                          "self-contained navigation verb")
        if len(words) >= 5:
            return Answer(Question.COMPLETE, True, 0.62, self.source,
                          "long enough to be a thought")
        return Answer(Question.COMPLETE, False, 0.3, self.source, "still short")

    # -- 6 -------------------------------------------------------------------

    def destructive(self, text: str) -> Answer:
        t = _norm(text)
        fin = _first_cue(t, _FINANCIAL_CUES)
        if fin:
            return Answer(Question.DESTRUCTIVE, True, 0.99, self.source,
                          f"financial verb '{fin}' - hard denied, not confirmable")
        cue = _first_cue(t, _DESTRUCTIVE_CUES)
        if cue:
            return Answer(Question.DESTRUCTIVE, True, 0.85, self.source,
                          f"irreversible verb '{cue}'")
        return Answer(Question.DESTRUCTIVE, False, 0.9, self.source,
                      "no irreversible verb")

    def is_financial(self, text: str) -> bool:
        return _first_cue(_norm(text), _FINANCIAL_CUES) is not None

    # -- 7 -------------------------------------------------------------------

    def addressed_to_me(self, text: str, wake_used: bool = False) -> Answer:
        if wake_used:
            return Answer(Question.ADDRESSED_TO_ME, True, 1.0, self.source,
                          "wake word detected upstream")
        t = _norm(text)
        cue = _first_cue(t, self.wake_words)
        if cue:
            return Answer(Question.ADDRESSED_TO_ME, True, 0.95, self.source,
                          f"named '{cue}'")
        # An imperative with no addressee is usually still aimed at us, but not
        # confidently enough to act on without a wake word.
        if self.is_command(t).truth:
            return Answer(Question.ADDRESSED_TO_ME, True, 0.6, self.source,
                          "bare imperative")
        return Answer(Question.ADDRESSED_TO_ME, False, 0.4, self.source,
                      "no addressee and no imperative")

    # -- all -----------------------------------------------------------------

    def answer_all(
        self,
        text: str,
        *,
        final: bool = False,
        elements: Optional[Sequence] = None,
        current_url: str = "",
        wake_used: bool = False,
    ) -> Dict[Question, Answer]:
        return {
            Question.IS_COMMAND: self.is_command(text),
            Question.INTENT: self.intent(text),
            Question.TARGET: self.target(text, elements),
            Question.SITE: self.site(text, current_url),
            Question.COMPLETE: self.complete(text, final),
            Question.DESTRUCTIVE: self.destructive(text),
            Question.ADDRESSED_TO_ME: self.addressed_to_me(text, wake_used),
        }
