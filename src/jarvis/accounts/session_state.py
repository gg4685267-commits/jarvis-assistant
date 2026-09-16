"""Authentication-state detection and the account allowlist.

Two separate concerns live here, on purpose:

`SessionDetector` reads page signals (url/title/text/cookies/form fields) and
classifies what the browser is currently looking at - a sign-in form, a
signed-in session, an MFA challenge, a CAPTCHA, or a lockout. It is a pure
classifier: it never touches the page and never decides what to do next. When
the signals are ambiguous it returns `AuthState.UNKNOWN` rather than guessing,
because guessing wrong here (e.g. treating a lockout page as "signed in")
is how an agent ends up operating an account it should not.

`AuthorizedAccounts` is the allowlist gate. JARVIS may only ever operate a
service that a human has explicitly authorized here. This is enforced by
`require()` raising `NotAuthorized`, which callers (browser tools, the guided
creation flow) are expected to call before touching an authenticated page.

`AuthPause` is the hand-back-to-the-human primitive: MFA, CAPTCHA, and lockout
states never get "handled" by JARVIS. There is deliberately no method on this
class, or anywhere in this module, that accepts a solved code, a CAPTCHA
token, or similar - that capability does not exist here, so it cannot be
wired in by mistake later.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger("jarvis.accounts")

DEFAULT_AUTHORIZED_ACCOUNTS_PATH = Path("data/accounts/authorized_accounts.json")

#: States that require handing control back to a human. JARVIS must never
#: attempt to progress past one of these on its own.
PAUSE_STATES = frozenset({"mfa_required", "captcha_required", "account_locked"})


class AuthState(str, Enum):
    """What the current page appears to show about the account session."""

    SIGNED_OUT = "signed_out"
    SIGNED_IN = "signed_in"
    MFA_REQUIRED = "mfa_required"
    CAPTCHA_REQUIRED = "captcha_required"
    ACCOUNT_LOCKED = "account_locked"
    UNKNOWN = "unknown"


@dataclass
class AccountIdentity:
    """A single authorized account, as the user described it."""

    service: str
    display_name: str
    email: str
    detected_at: datetime
    state: AuthState
    confidence: float = 1.0


@dataclass
class PageSignals:
    """Cheap, already-extracted facts about a browser page.

    Deliberately not a live page handle: the detector should be testable
    without a browser, and callers decide what counts as "visible text" or
    an "element label" for their own DOM extraction.
    """

    url: str = ""
    title: str = ""
    visible_text: str = ""
    cookie_names: Sequence[str] = field(default_factory=tuple)
    form_field_names: Sequence[str] = field(default_factory=tuple)
    element_labels: Sequence[str] = field(default_factory=tuple)


# Marker phrases, lowercased. Order of the states they map to matters in
# SessionDetector.detect: lockout beats everything else, since it means
# no further action of any kind should be attempted.
_LOCKOUT_MARKERS = (
    "account disabled",
    "account suspended",
    "account locked",
    "too many attempts",
    "too many failed attempts",
    "temporarily locked",
    "unusual activity",
)

_CAPTCHA_MARKERS = (
    "i'm not a robot",
    "im not a robot",
    "hcaptcha",
    "recaptcha",
    "captcha",
    "prove you're human",
    "prove you are human",
)

_MFA_MARKERS = (
    "verification code",
    "authenticator app",
    "authenticator",
    "2-step",
    "2 step verification",
    "two-factor",
    "two factor",
    "one-time code",
    "one time passcode",
    "otp",
    "enter the code",
    "enter the 6-digit code",
    "we texted a code",
    "we sent a code",
)

_SIGNED_IN_MARKERS = (
    "sign out",
    "log out",
    "logout",
    "your account",
    "my account",
    "account menu",
    "switch account",
    "manage your account",
)

_SIGN_IN_MARKERS = (
    "sign in",
    "log in",
    "login",
    "forgot password",
    "forgot your password",
    "create an account",
    "don't have an account",
)

_PASSWORD_FIELD_MARKERS = ("password", "passwd", "pwd")
_IDENTIFIER_FIELD_MARKERS = ("email", "username", "user_name", "login", "identifier")


def _contains_any(haystack: str, markers: Sequence[str]) -> bool:
    return any(marker in haystack for marker in markers)


class SessionDetector:
    """Classifies `PageSignals` into an `AuthState`. Stateless and pure."""

    def detect(self, page_signals: PageSignals) -> AuthState:
        blob = " ".join(
            [
                page_signals.url or "",
                page_signals.title or "",
                page_signals.visible_text or "",
                " ".join(page_signals.element_labels or ()),
            ]
        ).lower()

        # Lockout first: it is a hard stop regardless of anything else on
        # the page (a locked-out page can still mention "password").
        if _contains_any(blob, _LOCKOUT_MARKERS):
            return AuthState.ACCOUNT_LOCKED

        if _contains_any(blob, _CAPTCHA_MARKERS):
            return AuthState.CAPTCHA_REQUIRED

        if _contains_any(blob, _MFA_MARKERS):
            return AuthState.MFA_REQUIRED

        if _contains_any(blob, _SIGNED_IN_MARKERS):
            return AuthState.SIGNED_IN

        field_names = [f.lower() for f in (page_signals.form_field_names or ())]
        has_password_field = any(
            _contains_any(name, _PASSWORD_FIELD_MARKERS) for name in field_names
        )
        has_identifier_field = any(
            _contains_any(name, _IDENTIFIER_FIELD_MARKERS) for name in field_names
        )
        if has_password_field or _contains_any(blob, _SIGN_IN_MARKERS):
            if has_password_field and has_identifier_field:
                return AuthState.SIGNED_OUT
            if _contains_any(blob, _SIGN_IN_MARKERS):
                return AuthState.SIGNED_OUT

        return AuthState.UNKNOWN


class NotAuthorized(Exception):
    """Raised when JARVIS is asked to operate a service not on the allowlist."""

    def __init__(self, service: str):
        super().__init__(
            f"{service!r} is not an authorized account - the user must "
            "explicitly authorize it (AuthorizedAccounts.authorize) before "
            "JARVIS can operate it."
        )
        self.service = service


class AuthorizedAccounts:
    """The explicit, user-granted allowlist of accounts JARVIS may operate.

    Persisted as JSON so authorization survives process restarts. Nothing
    secret is stored here - only the identity metadata needed to recognize
    the account (service, display name, email, last detected state).
    Credentials live in `CredentialVault`, never in this file.
    """

    def __init__(self, path: Path = DEFAULT_AUTHORIZED_ACCOUNTS_PATH):
        self.path = Path(path)
        self._records: Dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            logger.error(f"Could not read authorized accounts file: {e}")
            return
        self._records = raw if isinstance(raw, dict) else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.write_text(
                json.dumps(self._records, indent=2, default=str), encoding="utf-8"
            )
        except OSError as e:
            logger.error(f"Could not write authorized accounts file: {e}")

    def authorize(
        self, service: str, identity: AccountIdentity, granted_by: str = "user"
    ) -> None:
        """Add `service` to the allowlist. Overwrites any prior authorization."""
        self._records[service] = {
            "service": identity.service,
            "display_name": identity.display_name,
            "email": identity.email,
            "detected_at": identity.detected_at.isoformat(),
            "state": AuthState(identity.state).value,
            "confidence": identity.confidence,
            "granted_by": granted_by,
            "granted_at": datetime.now().isoformat(),
        }
        self._save()
        logger.info(f"Authorized account for service={service!r} by={granted_by!r}")

    def is_authorized(self, service: str) -> bool:
        return service in self._records

    def require(self, service: str) -> AccountIdentity:
        """Return the authorized identity for `service`, or raise `NotAuthorized`."""
        record = self._records.get(service)
        if record is None:
            raise NotAuthorized(service)
        return self._to_identity(record)

    def revoke(self, service: str) -> None:
        if service in self._records:
            del self._records[service]
            self._save()
            logger.info(f"Revoked authorization for service={service!r}")

    def list(self) -> List[AccountIdentity]:
        return [self._to_identity(r) for r in self._records.values()]

    @staticmethod
    def _to_identity(record: dict) -> AccountIdentity:
        return AccountIdentity(
            service=record["service"],
            display_name=record["display_name"],
            email=record["email"],
            detected_at=datetime.fromisoformat(record["detected_at"]),
            state=AuthState(record["state"]),
            confidence=record.get("confidence", 1.0),
        )


_PAUSE_INSTRUCTIONS = {
    AuthState.MFA_REQUIRED: (
        "This account is asking for a verification code (MFA/OTP). Please "
        "open the browser window, enter the code yourself, and tell JARVIS "
        "to resume once you are past this step. JARVIS will not read, guess, "
        "or submit this code."
    ),
    AuthState.CAPTCHA_REQUIRED: (
        "This page is showing a CAPTCHA challenge. Please open the browser "
        "window and complete it yourself, then tell JARVIS to resume. JARVIS "
        "will not attempt to solve or bypass CAPTCHAs."
    ),
    AuthState.ACCOUNT_LOCKED: (
        "This account appears to be locked or disabled. JARVIS is stopping "
        "here - please resolve this directly with the service (their "
        "recovery flow or support) before asking JARVIS to continue."
    ),
}


@dataclass
class AuthPause:
    """A stop signal handed back to the human for a state only they can clear.

    There is intentionally no method anywhere in this codebase that resolves
    a pause by supplying a solved challenge - no `solve()`, no CAPTCHA token
    field, no OTP input. Resuming a paused flow requires the human to clear
    the challenge in the browser themselves; JARVIS only learns about that
    indirectly, by re-detecting the page state afterward.
    """

    state: AuthState
    service: str
    instruction: str
    resume_token: str
    created_at: datetime

    @classmethod
    def for_state(cls, service: str, state: AuthState) -> "AuthPause":
        instruction = _PAUSE_INSTRUCTIONS.get(state)
        if instruction is None:
            raise ValueError(f"{state!r} does not require a human pause")
        return cls(
            state=state,
            service=service,
            instruction=instruction,
            resume_token=uuid.uuid4().hex,
            created_at=datetime.now(),
        )
