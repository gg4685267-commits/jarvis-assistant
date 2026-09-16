"""Authorized-account operation and guided account creation.

Everything under this package exists to keep two guarantees absolute:

1. JARVIS never operates a web account the user has not explicitly put on
   an allowlist (`AuthorizedAccounts`).
2. JARVIS never solves, bypasses, or automates around a human verification
   challenge (CAPTCHA, MFA/OTP, account lockout). Those states always hand
   control back to the user via an `AuthPause`.

Account creation (`creation.py`) is a guided state machine, not an
autonomous flow: it fills only fields the user supplied, refuses to
fabricate identity data, and always pauses for user review before any
credential is submitted.
"""

from __future__ import annotations

from .session_state import (
    AccountIdentity,
    AuthPause,
    AuthState,
    AuthorizedAccounts,
    NotAuthorized,
    PageSignals,
    SessionDetector,
)
from .credentials import (
    CredentialVault,
    VaultUnavailable,
    generate_password,
    suggest_usernames,
)
from .creation import (
    AccountCreationRefused,
    BulkCreationRefused,
    GuidedAccountCreation,
    SignupStep,
    StepInstruction,
)

__all__ = [
    "AccountIdentity",
    "AuthPause",
    "AuthState",
    "AuthorizedAccounts",
    "NotAuthorized",
    "PageSignals",
    "SessionDetector",
    "CredentialVault",
    "VaultUnavailable",
    "generate_password",
    "suggest_usernames",
    "AccountCreationRefused",
    "BulkCreationRefused",
    "GuidedAccountCreation",
    "SignupStep",
    "StepInstruction",
]
