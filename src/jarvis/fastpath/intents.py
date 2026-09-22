"""Deterministic intent classification for the fast path.

Most requests JARVIS receives are the same handful of things said in slightly
different words: "open chrome", "go to github.com", "what's on my screen".
Routing every one of these through the LLM planner spends a full model round
trip reaching a decision a lookup table could make in microseconds. This
module is that lookup table - pure regex/keyword matching, no model call.

The one rule that matters more than coverage: a request this classifier is
not confident about must come back UNKNOWN with confidence 0.0. There is no
LLM in this loop to catch a wrong guess, so guessing is not an option - an
unmatched request falls through to a planning tier instead of being executed
on a hunch.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Pattern, Tuple

from ..tools.computer.apps import KNOWN_APPS
from .hinglish import to_english
from .phone_intents import match as phone_match

logger = logging.getLogger("jarvis.fastpath")


class Intent(str, Enum):
    OPEN_APP = "open_app"
    OPEN_WEBSITE = "open_website"
    READ_SCREEN = "read_screen"
    SEARCH_FILES = "search_files"
    COPY_TEXT = "copy_text"
    SWITCH_APP = "switch_app"
    CLOSE_APP = "close_app"
    RUN_WORKFLOW = "run_workflow"
    TASK_STATUS = "task_status"
    CONTINUE_TASK = "continue_task"
    SEND_MESSAGE = "send_message"
    PLAY = "play"
    # ---- phone (§9) -------------------------------------------------------
    # §9's MESSAGE_CONTACT is SEND_MESSAGE above, and its OPEN_APPLICATION is
    # OPEN_APP. Neither is duplicated: a second member meaning the same thing
    # is a second place to forget when a matcher changes.
    CALL_CONTACT = "call_contact"
    READ_NOTIFICATION = "read_notification"
    SUMMARIZE_NOTIFICATION = "summarize_notification"
    REPLY_TO_MESSAGE = "reply_to_message"
    SEARCH_CONTACT = "search_contact"
    CHECK_CALL_STATUS = "check_call_status"
    CHECK_MESSAGE_STATUS = "check_message_status"
    REPEAT_LAST_ACTION = "repeat_last_action"
    CANCEL_ACTION = "cancel_action"
    RETRY_ACTION = "retry_action"
    UNKNOWN = "unknown"


@dataclass
class IntentMatch:
    """The outcome of classifying one request."""

    intent: Intent
    confidence: float
    slots: Dict[str, str] = field(default_factory=dict)
    raw: str = ""


#: A wake word / call sign at the front of a request. Stripped before anything
#: else runs so "hey jarvis, open chrome" classifies the same as "open chrome".
_WAKE_RE = re.compile(r"^\s*(hey\s+|ok(?:ay)?\s+)?jarvis\b[,:\s]*", re.IGNORECASE)

#: Politeness that dresses up an instruction without changing what it asks
#: for. Removed rather than matched around, so every pattern below can assume
#: it is gone.
_FILLER_RE = re.compile(
    r"\b(please|kindly|can you|could you|would you|will you)\b", re.IGNORECASE
)

#: Everything kept after normalisation: letters, digits, whitespace, and the
#: handful of characters a URL or path needs (. / : -). Apostrophes are
#: dropped outright (not replaced with a space) so "what's" becomes "whats"
#: instead of splitting into two words.
#:
#: The Devanagari range is listed explicitly because `\w` does not cover it.
#: Python's `\w` matches Unicode *letters* but not combining marks, and Hindi
#: vowels are combining marks - so without this range "मेरा" normalised to
#: "म र" and every Hindi word was shredded into bare consonants. Recognised
#: commands are rewritten to English before this runs, but anything the
#: rewriter does not know still has to survive intact for the planner.
_PUNCT_RE = re.compile(r"[^\w\s./:\-ऀ-ॿ]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, wake-word- and filler-stripped, punctuation-trimmed text.

    Hindi and Hinglish are rewritten to English verb-initial form first; see
    `hinglish.to_english`. Pure English comes back from that call untouched,
    so the English path pays only a cheap Devanagari scan.
    """
    cleaned = to_english(str(text or ""))
    cleaned = _WAKE_RE.sub("", cleaned)
    cleaned = _FILLER_RE.sub(" ", cleaned)
    cleaned = cleaned.lower().replace("'", "")
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


#: A bare domain or URL, optionally with a path. Used both to recognise a
#: message that is nothing but a link, and to disambiguate the target of an
#: "open X" style command - a dotted, TLD-shaped token means a website even
#: when the verb in front of it ("open") is app-shaped.
_DOMAIN_RE = re.compile(
    r"^(?:https?://\S+|(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?)$"
)


def looks_like_web_target(target: str) -> bool:
    return bool(_DOMAIN_RE.match(target.strip()))


#: Whole-message keyword phrases: intents with no slot worth extracting,
#: where the wording itself *is* the signal. Order does not matter within a
#: group - these never overlap with each other.
_READ_SCREEN_PATTERNS: Tuple[Pattern, ...] = (
    re.compile(r"^whats on (my|the|this) screen$"),
    re.compile(r"^what is on (my|the|this) screen$"),
    re.compile(r"^whats on screen$"),
    re.compile(r"^what am i looking at$"),
    re.compile(r"^read (the |my )?screen$"),
    re.compile(r"^what does (the |my )?screen say$"),
    re.compile(r"^whats happening on (my|the) screen$"),
)

_TASK_STATUS_PATTERNS: Tuple[Pattern, ...] = (
    re.compile(r"^hows (that|the|my) task( going)?$"),
    re.compile(r"^hows it going$"),
    re.compile(r"^hows the task going$"),
    re.compile(r"^whats the status$"),
    re.compile(r"^whats the status of (that|the) task$"),
    re.compile(r"^status update$"),
    re.compile(r"^task status$"),
    re.compile(r"^is (it|that) done( yet)?$"),
    re.compile(r"^how far along( are we| is it)?$"),
)

_CONTINUE_TASK_PATTERNS: Tuple[Pattern, ...] = (
    re.compile(r"^keep going( with (that|it|the task))?$"),
    re.compile(r"^continue( that| with that| the task)?$"),
    re.compile(r"^resume( that| the task)?$"),
    re.compile(r"^carry on( with (that|it))?$"),
    re.compile(r"^go on( with (that|it))?$"),
)

#: Verb-plus-target patterns, each with a named capture for the slot the
#: router hands to its tool. These are checked after the whole-message
#: keyword phrases above so "run my morning routine" is caught here rather
#: than misread as an attempt to open an application named "my morning
#: routine".
_RUN_WORKFLOW_RE = re.compile(
    r"^(?:run|start|do) (?:my |the )?(?P<workflow>.+?) (?:routine|workflow)$"
)

_SWITCH_APP_RE = re.compile(
    r"^(?:switch(?: back)? to|go back to) (?:the )?(?P<app>.+)$"
)

_CLOSE_APP_RE = re.compile(
    r"^(?:close|quit|exit|kill|shut down) (?:the )?(?P<app>.+?)(?: app| application)?$"
)

_SEARCH_FILES_RE = re.compile(
    r"^(?:find|search for|search|locate) (?:me )?(?:the |my )?(?P<query>.+)$"
)

_COPY_TEXT_RE = re.compile(
    r"^(?:copy|put) (?P<text>.+?)(?: (?:to|on)(?: the)? clipboard)?$"
)

#: Addressing a person, not an application. Two forms, and the explicit one is
#: tried first: "tell rahul THAT ..." says exactly where the recipient stops,
#: while "text mummy im coming" does not, so the bare form takes a single token
#: and no more.
#:
#: That single token is often not a whole name - "message rahul sharma the file"
#: yields person="rahul", body="sharma the file". This regex cannot tell a
#: surname from the first word of a sentence, and it does not try: deciding
#: *who* was meant is `graph.people.PersonRegistry`'s job, where a bare first
#: name scores below the confidence floor and comes back as a question rather
#: than a recipient. Classification says only that someone was addressed.
_SEND_VERBS = r"(?:message|msg|text|whatsapp|tell|ping)"
_SEND_MESSAGE_THAT_RE = re.compile(
    rf"^{_SEND_VERBS} (?P<person>.+?) (?:that|saying|to say) (?P<message>.+)$"
)
_SEND_MESSAGE_BARE_RE = re.compile(
    rf"^{_SEND_VERBS} (?P<person>\S+) (?P<message>.+)$"
)

#: The same two forms against text that has NOT been normalised. The body of a
#: message is the one slot whose exact characters matter: normalisation turns
#: "I'll be there at 6:30!" into "ill be there at 6:30", and sending that would
#: be a small daily insult. Classification still happens on normalised text;
#: only the body is recovered from the raw string.
_RAW_SEND_THAT_RE = re.compile(
    rf"^\s*{_SEND_VERBS}\s+(?P<person>.+?)\s+(?:that|saying|to say)\s+(?P<message>.+)$",
    re.IGNORECASE,
)
_RAW_SEND_BARE_RE = re.compile(
    rf"^\s*{_SEND_VERBS}\s+(?P<person>\S+)\s+(?P<message>.+)$", re.IGNORECASE
)


#: Words that occupy the recipient position without naming a recipient.
#: "tell me a joke" is the one that matters - it is a request *to* JARVIS, not
#: a message *through* it, and reading "me" as a contact turns every such
#: request into an attempt to text somebody. Pronouns and indefinites can never
#: identify a specific conversation, so a recipient slot holding one is treated
#: as no match at all rather than as an unresolvable name.
_NOT_A_RECIPIENT = frozenset({
    "me", "myself", "us", "we", "i",
    "you", "yourself", "him", "her", "them", "it", "they",
    "everyone", "everybody", "anyone", "anybody",
    "someone", "somebody", "nobody", "no one",
})


def raw_message_body(raw: str) -> str:
    """Recover a message body from the untouched request, punctuation intact."""
    stripped = _WAKE_RE.sub("", str(raw or "")).strip()
    for pattern in (_RAW_SEND_THAT_RE, _RAW_SEND_BARE_RE):
        found = pattern.match(stripped)
        if found:
            return found.group("message").strip()
    return ""


#: Playing media. "on <site>" is captured separately because it decides which
#: URL is built, and a site name swallowed into the query searches YouTube for
#: the words "on spotify". The bare form has no site and takes the default.
_PLAY_ON_RE = re.compile(
    r"^(?:play|put on) (?P<query>.+?) (?:on|in) (?P<app>[a-z0-9 ]+)$"
)
_PLAY_RE = re.compile(r"^(?:play|put on) (?P<query>.+)$")

_GO_TO_RE = re.compile(r"^(?:go to|visit|navigate to|browse to) (?P<target>.+)$")

_OPEN_VERB_RE = re.compile(r"^(?:open|launch|start|run) (?P<target>.+)$")


def _known_app(name: str) -> bool:
    """Whether `name` resolves to something in the known-app table."""
    return name.strip().lower() in KNOWN_APPS


#: A slot longer than this, in words, is not a name - it is the rest of a
#: sentence the verb-plus-target regex swallowed. Without this guard, "open
#: chrome and then go to github.com and also find my resume" would capture
#: everything after "open" as a single (nonexistent) app name and route
#: straight to DIRECT execution with total confidence. Multi-clause requests
#: belong with the planner, not the fast path, and this is what keeps them
#: there: a slot this long or containing a conjunction is rejected outright,
#: which sends the whole request back to UNKNOWN rather than a wrong guess.
_MAX_SLOT_WORDS = 6
_MULTI_CLAUSE_MARKERS = frozenset({"and", "then", "after", "also", "next", "plus"})


def _slot_is_reasonable(value: str) -> bool:
    words = value.split()
    if not words or len(words) > _MAX_SLOT_WORDS:
        return False
    return not any(word in _MULTI_CLAUSE_MARKERS for word in words)


class IntentClassifier:
    """Pure regex/keyword intent matching. No model call, ever."""

    #: Below this, a match is not trusted enough to skip the LLM.
    MIN_CONFIDENCE = 0.6

    def classify(self, text: str) -> IntentMatch:
        raw = str(text or "")
        normalized = normalize(raw)
        if not normalized:
            return IntentMatch(Intent.UNKNOWN, 0.0, {}, raw)

        match = (
            self._match_bare_url(normalized)
            or self._match_keyword_phrases(normalized)
            # Phone intents are tested before PLAY and SEND_MESSAGE because
            # they share vocabulary with both: "लगा दो" is the play verb and
            # also the call verb, and "reply to him saying X" is shaped like a
            # message. They are tested *after* the keyword phrases so the
            # existing READ_SCREEN / TASK_STATUS / CONTINUE_TASK behaviour is
            # unchanged - "what's the status" stays a task question.
            or self._match_phone(normalized, raw)
            or self._match_play(normalized)
            or self._match_send_message(normalized)
            or self._match_run_workflow(normalized)
            or self._match_switch_app(normalized)
            or self._match_close_app(normalized)
            or self._match_search_files(normalized)
            or self._match_copy_text(normalized)
            or self._match_go_to(normalized)
            or self._match_open_verb(normalized)
        )
        if match is None:
            return IntentMatch(Intent.UNKNOWN, 0.0, {}, raw)

        intent, confidence, slots = match
        if intent is Intent.SEND_MESSAGE:
            body = raw_message_body(raw)
            if body:
                slots = {**slots, "message": body}
        return IntentMatch(intent, confidence, slots, raw)

    # ---- individual matchers ------------------------------------------------

    @staticmethod
    def _match_phone(
        text: str, raw: str
    ) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        """Delegate to `phone_intents`, which owns the patterns."""
        found = phone_match(text, raw)
        if found is None:
            return None
        name, confidence, slots = found
        return Intent(name), confidence, slots

    @staticmethod
    def _match_bare_url(text: str) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        if looks_like_web_target(text):
            return Intent.OPEN_WEBSITE, 0.9, {"url": text}
        return None

    @staticmethod
    def _match_keyword_phrases(
        text: str,
    ) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        for pattern in _READ_SCREEN_PATTERNS:
            if pattern.match(text):
                return Intent.READ_SCREEN, 0.9, {}
        for pattern in _TASK_STATUS_PATTERNS:
            if pattern.match(text):
                return Intent.TASK_STATUS, 0.9, {}
        for pattern in _CONTINUE_TASK_PATTERNS:
            if pattern.match(text):
                return Intent.CONTINUE_TASK, 0.9, {}
        return None

    @staticmethod
    def _match_play(text: str) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        """Match a request to play media, with or without a named site."""
        found = _PLAY_ON_RE.match(text)
        if found:
            query = found.group("query").strip()
            app = found.group("app").strip()
            if query and _slot_is_reasonable(query) and _slot_is_reasonable(app):
                return Intent.PLAY, 0.9, {"query": query, "app": app}

        found = _PLAY_RE.match(text)
        if found:
            query = found.group("query").strip()
            if query and _slot_is_reasonable(query):
                return Intent.PLAY, 0.8, {"query": query, "app": ""}
        return None

    @staticmethod
    def _match_send_message(
        text: str,
    ) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        """Match an instruction addressed to a person.

        Only the recipient is length-checked. A message body is prose and is
        allowed to run long - applying the slot guard to it would reject every
        sentence worth sending.
        """
        for pattern, confidence in (
            (_SEND_MESSAGE_THAT_RE, 0.85),
            (_SEND_MESSAGE_BARE_RE, 0.7),
        ):
            found = pattern.match(text)
            if not found:
                continue
            person = found.group("person").strip()
            message = found.group("message").strip()
            if not person or not message or not _slot_is_reasonable(person):
                continue
            if person.lower() in _NOT_A_RECIPIENT:
                continue
            return Intent.SEND_MESSAGE, confidence, {
                "person": person,
                "message": message,
            }
        return None

    @staticmethod
    def _match_run_workflow(
        text: str,
    ) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        found = _RUN_WORKFLOW_RE.match(text)
        if not found:
            return None
        workflow = found.group("workflow").strip()
        if not _slot_is_reasonable(workflow):
            return None
        return Intent.RUN_WORKFLOW, 0.85, {"workflow": workflow}

    @staticmethod
    def _match_switch_app(text: str) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        found = _SWITCH_APP_RE.match(text)
        if not found:
            return None
        app = found.group("app").strip()
        if not app or not _slot_is_reasonable(app):
            return None
        confidence = 0.9 if _known_app(app) else 0.8
        return Intent.SWITCH_APP, confidence, {"app": app}

    @staticmethod
    def _match_close_app(text: str) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        found = _CLOSE_APP_RE.match(text)
        if not found:
            return None
        app = found.group("app").strip()
        if not app or not _slot_is_reasonable(app):
            return None
        confidence = 0.9 if _known_app(app) else 0.8
        return Intent.CLOSE_APP, confidence, {"app": app}

    @staticmethod
    def _match_search_files(
        text: str,
    ) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        found = _SEARCH_FILES_RE.match(text)
        if not found:
            return None
        query = found.group("query").strip()
        if not query or not _slot_is_reasonable(query):
            return None
        return Intent.SEARCH_FILES, 0.85, {"query": query}

    @staticmethod
    def _match_copy_text(text: str) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        found = _COPY_TEXT_RE.match(text)
        if not found:
            return None
        content = found.group("text").strip()
        if not content or not _slot_is_reasonable(content):
            return None
        return Intent.COPY_TEXT, 0.85, {"text": content}

    @staticmethod
    def _match_go_to(text: str) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        found = _GO_TO_RE.match(text)
        if not found:
            return None
        target = found.group("target").strip()
        # A domain/URL is exempt from the word-count guard - "example.com" is
        # one word no matter how long its path is - but a bare, non-URL target
        # still has to look like a short name, not a runaway sentence.
        if not target:
            return None
        if not looks_like_web_target(target) and not _slot_is_reasonable(target):
            return None
        # These verbs are website-specific by design, so even a target with no
        # dot in it ("go to spotify web") still reads as a navigation request
        # rather than a launch request - just with less certainty than a
        # clearly domain-shaped target.
        confidence = 0.92 if looks_like_web_target(target) else 0.75
        return Intent.OPEN_WEBSITE, confidence, {"url": target}

    @staticmethod
    def _match_open_verb(text: str) -> Optional[Tuple[Intent, float, Dict[str, str]]]:
        found = _OPEN_VERB_RE.match(text)
        if not found:
            return None
        target = found.group("target").strip()
        if not target:
            return None
        if looks_like_web_target(target):
            return Intent.OPEN_WEBSITE, 0.92, {"url": target}
        if not _slot_is_reasonable(target):
            return None
        confidence = 0.9 if _known_app(target) else 0.7
        return Intent.OPEN_APP, confidence, {"app": target}
