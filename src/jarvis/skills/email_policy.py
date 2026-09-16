"""What matters in a mailbox, and what an email assistant may do about it.

Two different kinds of judgment live here, kept apart on purpose:

- `classify` and `summarise_thread` are about the mail itself - what it is,
  whether it needs a reply, whether it is sensitive. Both are deterministic
  keyword heuristics with no model call, so the same thread always produces
  the same answer and a test can pin exact output rather than shape.
- `EmailAssistantPolicy` is about what the assistant is allowed to do with
  that judgment. It is intentionally stateless: `may()` takes no history and
  keeps none, so there is no way for a hundred quietly-approved sends to make
  the hundred-and-first one automatic. Every send, reply-all, and forward
  confirms, every time, forever - the same non-negotiable shape as
  `SendAppTool` in `tools/apps/tools.py` and `Phase.SEND` in
  `skills/lifecycle.py`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Sequence, Tuple

logger = logging.getLogger("jarvis.skills")

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class MailPriority(str, Enum):
    """How much attention a piece of mail deserves."""

    URGENT = "urgent"
    IMPORTANT = "important"
    NORMAL = "normal"
    LOW = "low"
    NOISE = "noise"


@dataclass
class MailClassification:
    """The judgment `classify()` reaches about one message."""

    category: str
    priority: MailPriority
    needs_reply: bool
    #: Financial or security-related - flagged for stricter handling
    #: upstream, e.g. `SkillCapability(risk="financial")` in a real send path.
    sensitive: bool
    reasons: List[str] = field(default_factory=list)


#: Keyword tables kept short and literal on purpose - this is a heuristic
#: meant to be legible and testable, not a classifier chasing recall.
_SECURITY_KEYWORDS = (
    "password reset", "reset your password", "verification code", "login alert",
    "suspicious sign-in", "suspicious sign in", "two-factor", "2fa", "one-time code",
    "otp", "security alert", "unauthorized access", "unusual activity",
)
_FINANCIAL_KEYWORDS = (
    "invoice", "payment", "wire transfer", "bank account", "credit card",
    "billing", "refund", "past due", "balance due", "autopay", "subscription renews",
)
_NOISE_SENDER_PREFIXES = ("no-reply@", "noreply@", "newsletter@", "marketing@", "notifications@")
_NOISE_KEYWORDS = ("unsubscribe", "% off", "limited time", "sale ends", "special offer")
_URGENT_KEYWORDS = ("urgent", "asap", "action required", "immediately", "deadline today", "final notice")
_ASK_KEYWORDS = ("can you", "could you", "let me know", "please respond", "please reply", "rsvp", "would you")


def classify(
    subject: str,
    sender: str,
    body: str,
    *,
    known_contacts: Sequence[str] = (),
) -> MailClassification:
    """A deterministic read on one message. Same input, same answer, always."""
    subject_l = (subject or "").lower()
    body_l = (body or "").lower()
    sender_l = (sender or "").lower()
    text = f"{subject_l} {body_l}"
    known = {c.lower() for c in known_contacts}
    is_known = sender_l in known
    reasons: List[str] = []

    sensitive = False
    if any(k in text for k in _SECURITY_KEYWORDS):
        category = "security"
        sensitive = True
        reasons.append("security-related wording")
    elif any(k in text for k in _FINANCIAL_KEYWORDS):
        category = "financial"
        sensitive = True
        reasons.append("financial wording")
    elif (not is_known) and (
        any(sender_l.startswith(p) for p in _NOISE_SENDER_PREFIXES)
        or any(k in text for k in _NOISE_KEYWORDS)
    ):
        category = "notification"
        reasons.append("bulk-sender or promotional wording")
    elif is_known:
        category = "personal"
        reasons.append("sender is a known contact")
    else:
        category = "general"

    if category == "security":
        priority = MailPriority.URGENT
        reasons.append("security mail is treated as urgent")
    elif any(k in text for k in _URGENT_KEYWORDS):
        priority = MailPriority.URGENT
        reasons.append("urgent language in subject or body")
    elif category == "financial":
        priority = MailPriority.IMPORTANT
        reasons.append("financial mail defaults to important")
    elif category == "notification":
        priority = MailPriority.NOISE
        reasons.append("bulk or promotional mail")
    elif is_known:
        priority = MailPriority.IMPORTANT
        reasons.append("known contacts default to important")
    else:
        priority = MailPriority.NORMAL

    needs_reply = False
    if category != "notification":
        if "?" in body_l or "?" in subject_l or any(k in text for k in _ASK_KEYWORDS):
            needs_reply = True
            reasons.append("contains a question or an explicit ask")

    return MailClassification(
        category=category, priority=priority, needs_reply=needs_reply,
        sensitive=sensitive, reasons=reasons,
    )


def _first_sentence(text: str) -> str:
    collapsed = " ".join(text.split())
    if not collapsed:
        return ""
    return _SENTENCE_SPLIT.split(collapsed)[0]


def _find_ask(messages: Sequence[Dict[str, Any]]) -> str:
    """The most recent sentence that reads like a question or a request."""
    for message in reversed(messages):
        collapsed = " ".join(str(message.get("body") or "").split())
        for sentence in _SENTENCE_SPLIT.split(collapsed):
            if not sentence:
                continue
            if "?" in sentence or any(k in sentence.lower() for k in _ASK_KEYWORDS):
                return sentence.strip()
    return ""


def summarise_thread(messages: Sequence[Dict[str, Any]], max_chars: int = 600) -> str:
    """A deterministic thread summary: participants, the gist of each message
    in order, and the most recent ask. No model call - this has to be cheap
    enough to run on every thread in an inbox, and stable enough to diff.
    """
    if not messages:
        return "(empty thread)"

    participants: List[str] = []
    for message in messages:
        sender = str(message.get("sender") or message.get("from") or "unknown")
        if sender not in participants:
            participants.append(sender)

    lines = [f"Participants: {', '.join(participants)}."]
    for message in messages:
        body = str(message.get("body") or "").strip()
        if not body:
            continue
        sender = str(message.get("sender") or message.get("from") or "unknown")
        lines.append(f"{sender}: {_first_sentence(body)}")

    ask = _find_ask(messages)
    if ask:
        lines.append(f"Ask: {ask}")

    return " ".join(lines)[:max_chars]


#: Actions the assistant may take without asking - all read-only or confined
#: to a draft nobody else can see yet.
_AUTOMATIC_ACTIONS = frozenset({"read", "classify", "prioritise", "prioritize", "summarise", "summarize", "draft"})
#: Actions that leave the user's mailbox and reach someone else. Always
#: confirmed - this set is never consulted against any history.
_ALWAYS_CONFIRM_ACTIONS = frozenset({"send", "reply_all", "reply-all", "forward"})
_MONEY_OR_CREDENTIAL_KEYWORDS = (
    "password", "credential", "pay", "wire transfer", "bank account", "bank details",
    "credit card", "routing number", "social security", "ssn", "one-time code", "otp",
)


class EmailAssistantPolicy:
    """What the email assistant may do on its own.

    Stateless by design: `may()` takes no memory of prior calls and keeps
    none. A workflow that sent automatically nine times has no bearing on the
    tenth - the always-confirm set below is checked fresh every time,
    including when a caller explicitly claims the action "was already
    approved before" (accepted only so that claim can be proven not to work).
    """

    def may(
        self,
        action: str,
        *,
        note: str = "",
        previously_auto_approved: bool = False,
    ) -> Tuple[bool, str]:
        key = action.strip().lower().replace(" ", "_").replace("-", "_")
        haystack = f"{key} {note}".lower()

        if any(keyword in haystack for keyword in _MONEY_OR_CREDENTIAL_KEYWORDS):
            return False, f"{action!r} touches money or credentials; denied"

        if key in _ALWAYS_CONFIRM_ACTIONS:
            # `previously_auto_approved` is accepted and deliberately ignored:
            # no recorded history can license the next send on its own.
            return False, f"{action!r} always requires explicit confirmation"

        if key in _AUTOMATIC_ACTIONS:
            return True, f"{action!r} is read-only or reversible; automatic"

        return False, f"{action!r} is not a recognised email-assistant action; denied by default"
