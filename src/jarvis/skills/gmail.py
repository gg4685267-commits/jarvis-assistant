"""Gmail taken through the full lifecycle - the one app this is proven on.

Every other app skill in this package should look like this file: a
`MailBackend`-shaped (or equivalent) interface injected in, ten small handler
methods that each do one honest thing, and no network or credentials touched
directly. `FakeMailBackend` is not a mock bolted on for testing - it is the
backend, for as long as nobody has wired a real transport (IMAP, the Gmail
API, or the existing `tools/apps` browser session) behind the same protocol.
Swapping it for a real backend later should not require touching `GmailSkill`
at all, which is the actual point of separating the two.

AUTHENTICATE deliberately does not try to log in. It asks the backend for
session state and, if signed out, raises `AuthenticationRequired` - caught by
the lifecycle like any other handler failure, so the phase reports "not
signed in, go do that by hand" rather than the skill attempting credentials
it should never hold.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Protocol

from .lifecycle import AppSkill, Phase, SkillCapability

logger = logging.getLogger("jarvis.skills")


class AuthenticationRequired(Exception):
    """The session is signed out; a human has to sign in, not this skill."""


class MailBackend(Protocol):
    """What any mail transport must offer for `GmailSkill` to drive it."""

    def open_inbox(self) -> Dict[str, Any]:
        """Bring the inbox up and report session state (`signed_in`, ...)."""

    def list_threads(self) -> List[Dict[str, Any]]:
        ...

    def search(self, query: str) -> List[Dict[str, Any]]:
        ...

    def read_thread(self, thread_id: str) -> Dict[str, Any]:
        ...

    def create_draft(self, to: str, subject: str, body: str) -> Dict[str, Any]:
        ...

    def update_draft(self, draft_id: str, **fields: Any) -> Dict[str, Any]:
        ...

    def send(self, draft_id: str) -> Dict[str, Any]:
        ...

    def verify_sent(self, message_id: str) -> Dict[str, Any]:
        ...


#: A believable inbox, so `search` and `read` have something real to find
#: without any test having to seed data itself for the common case.
_DEFAULT_THREADS: List[Dict[str, Any]] = [
    {
        "id": "t-1",
        "subject": "Invoice #4471 due Friday",
        "sender": "billing@vendor.example",
        "snippet": "Your invoice for September is attached and due on the 12th.",
    },
    {
        "id": "t-2",
        "subject": "Lunch next week?",
        "sender": "sam@friend.example",
        "snippet": "Are you free Tuesday or Wednesday for lunch?",
    },
    {
        "id": "t-3",
        "subject": "Password reset requested",
        "sender": "security@service.example",
        "snippet": "We received a request to reset your password.",
    },
]


class FakeMailBackend:
    """An in-memory `MailBackend`, for tests and offline validation.

    Never touches a network or a real account. Behaviour is deliberately
    strict where a real mailbox would be: reading or searching while signed
    out raises, same as the browser-backed tools refuse to act on a page they
    are not signed into.
    """

    def __init__(
        self,
        signed_in: bool = True,
        threads: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.signed_in = signed_in
        self._threads: Dict[str, Dict[str, Any]] = {
            t["id"]: dict(t) for t in (threads if threads is not None else _DEFAULT_THREADS)
        }
        self._drafts: Dict[str, Dict[str, Any]] = {}
        self._sent: Dict[str, Dict[str, Any]] = {}
        self._next_draft = 1
        self._next_message = 1

    def _require_signed_in(self) -> None:
        if not self.signed_in:
            raise PermissionError("gmail: not signed in")

    def open_inbox(self) -> Dict[str, Any]:
        return {"signed_in": self.signed_in, "thread_count": len(self._threads)}

    def list_threads(self) -> List[Dict[str, Any]]:
        self._require_signed_in()
        return [dict(t) for t in self._threads.values()]

    def search(self, query: str) -> List[Dict[str, Any]]:
        self._require_signed_in()
        needle = query.lower()
        return [
            dict(t) for t in self._threads.values()
            if needle in t["subject"].lower() or needle in t["snippet"].lower()
        ]

    def read_thread(self, thread_id: str) -> Dict[str, Any]:
        self._require_signed_in()
        if thread_id not in self._threads:
            raise KeyError(f"no such thread: {thread_id}")
        return dict(self._threads[thread_id])

    def create_draft(self, to: str, subject: str, body: str) -> Dict[str, Any]:
        self._require_signed_in()
        draft_id = f"draft-{self._next_draft}"
        self._next_draft += 1
        draft = {"id": draft_id, "to": to, "subject": subject, "body": body, "prepared": False}
        self._drafts[draft_id] = draft
        return dict(draft)

    def update_draft(self, draft_id: str, **fields: Any) -> Dict[str, Any]:
        self._require_signed_in()
        if draft_id not in self._drafts:
            raise KeyError(f"no such draft: {draft_id}")
        self._drafts[draft_id].update(fields)
        self._drafts[draft_id]["prepared"] = True
        return dict(self._drafts[draft_id])

    def send(self, draft_id: str) -> Dict[str, Any]:
        self._require_signed_in()
        if draft_id not in self._drafts:
            raise KeyError(f"no such draft: {draft_id}")
        draft = self._drafts.pop(draft_id)
        message_id = f"msg-{self._next_message}"
        self._next_message += 1
        record = {**draft, "message_id": message_id, "sent": True}
        self._sent[message_id] = record
        return dict(record)

    def verify_sent(self, message_id: str) -> Dict[str, Any]:
        if message_id not in self._sent:
            return {"sent": False, "message_id": message_id}
        return {"sent": True, **self._sent[message_id]}


class GmailSkill(AppSkill):
    """Gmail, driven through every lifecycle phase against an injected backend."""

    service = "gmail"

    def __init__(self, backend: MailBackend) -> None:
        self.backend = backend
        super().__init__()

    def capabilities(self) -> List[SkillCapability]:
        return [
            SkillCapability(Phase.DISCOVER, "discover", self._discover, requires_auth=False),
            SkillCapability(Phase.OPEN, "open_inbox", self._open, requires_auth=False),
            SkillCapability(Phase.AUTHENTICATE, "check_session", self._authenticate, requires_auth=False),
            SkillCapability(Phase.READ, "read", self._read),
            SkillCapability(Phase.SEARCH, "search", self._search),
            SkillCapability(Phase.DRAFT, "create_draft", self._draft),
            SkillCapability(Phase.PREPARE, "prepare_draft", self._prepare),
            SkillCapability(Phase.CONFIRM, "preview", self._confirm),
            #: Outbound by nature; SEND is already EXPLICIT_CONFIRMATION by
            #: phase default, and this tag keeps it that way even if the
            #: default policy table were ever loosened.
            SkillCapability(Phase.SEND, "send", self._send, risk="outbound"),
            SkillCapability(Phase.VERIFY, "verify_sent", self._verify),
        ]

    # -- handlers, one honest thing each ----------------------------------

    def _discover(self) -> Dict[str, Any]:
        return {"service": self.service, "phases": [p.value for p in self.implemented_phases()]}

    def _open(self) -> Dict[str, Any]:
        return self.backend.open_inbox()

    def _authenticate(self) -> Dict[str, Any]:
        state = self.backend.open_inbox()
        if not state.get("signed_in"):
            raise AuthenticationRequired(
                "gmail is signed out; sign in once in JARVIS's browser and this will "
                "pick up where it left off"
            )
        return {"authenticated": True}

    def _read(self, thread_id: Optional[str] = None) -> Any:
        if thread_id:
            return self.backend.read_thread(thread_id)
        return self.backend.list_threads()

    def _search(self, query: str) -> Any:
        return self.backend.search(query)

    def _draft(self, to: str, subject: str, body: str) -> Dict[str, Any]:
        return self.backend.create_draft(to, subject, body)

    def _prepare(self, draft_id: str, **fields: Any) -> Dict[str, Any]:
        return self.backend.update_draft(draft_id, **fields)

    def _confirm(self, draft_id: str, to: str, subject: str, body: str) -> Dict[str, Any]:
        """Build the preview the user actually confirms against.

        Pure and side-effect free on purpose: this is the last look before
        SEND, so it must reflect exactly the kwargs it was given rather than
        re-reading mutable state that could have drifted.
        """
        return {
            "draft_id": draft_id, "to": to, "subject": subject, "body": body,
            "preview": f"To: {to}\nSubject: {subject}\n\n{body}",
        }

    def _send(self, draft_id: str) -> Dict[str, Any]:
        return self.backend.send(draft_id)

    def _verify(self, message_id: str) -> Dict[str, Any]:
        return self.backend.verify_sent(message_id)
