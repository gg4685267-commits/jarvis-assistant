"""Tests for jarvis.accounts: authorized-account operation and guided signup.

Security boundaries are the point of this module, so the tests lean heavily
on the refusal paths: unauthorized services, fabricated fields, bulk
creation, plaintext credential storage, and any hint of an auto-solve path
for CAPTCHA/MFA challenges.
"""

from __future__ import annotations

import string
from datetime import datetime

import pytest

from jarvis.accounts.creation import (
    AccountCreationRefused,
    BulkCreationRefused,
    GuidedAccountCreation,
    SignupStep,
)
from jarvis.accounts.credentials import (
    CredentialVault,
    VaultUnavailable,
    generate_password,
    suggest_usernames,
)
from jarvis.accounts.session_state import (
    AccountIdentity,
    AuthPause,
    AuthState,
    AuthorizedAccounts,
    NotAuthorized,
    PageSignals,
    SessionDetector,
)


# ---------------------------------------------------------------------------
# SessionDetector
# ---------------------------------------------------------------------------


@pytest.fixture
def detector() -> SessionDetector:
    return SessionDetector()


def test_detects_signed_out_sign_in_form(detector):
    signals = PageSignals(
        url="https://example.com/login",
        title="Sign in to Example",
        visible_text="Sign in with your email and password",
        form_field_names=("email", "password"),
        element_labels=("Forgot password?",),
    )
    assert detector.detect(signals) == AuthState.SIGNED_OUT


def test_detects_signed_in_account_menu(detector):
    signals = PageSignals(
        url="https://example.com/home",
        title="Example - Home",
        visible_text="Welcome back, Jordan",
        element_labels=("Account menu", "Sign out"),
    )
    assert detector.detect(signals) == AuthState.SIGNED_IN


def test_detects_mfa_required(detector):
    signals = PageSignals(
        url="https://example.com/verify",
        title="Verify it's you",
        visible_text="Enter the verification code from your authenticator app",
    )
    assert detector.detect(signals) == AuthState.MFA_REQUIRED


def test_detects_captcha_required(detector):
    signals = PageSignals(
        url="https://example.com/challenge",
        title="Security check",
        visible_text="Please verify you are human",
        element_labels=("I'm not a robot",),
    )
    assert detector.detect(signals) == AuthState.CAPTCHA_REQUIRED


def test_detects_account_locked(detector):
    signals = PageSignals(
        url="https://example.com/blocked",
        title="Account disabled",
        visible_text="Your account has been disabled due to too many attempts",
    )
    assert detector.detect(signals) == AuthState.ACCOUNT_LOCKED


def test_returns_unknown_rather_than_guessing(detector):
    signals = PageSignals(
        url="https://example.com/about",
        title="About us",
        visible_text="We build widgets for the widget economy.",
    )
    assert detector.detect(signals) == AuthState.UNKNOWN


def test_lockout_takes_precedence_over_password_field(detector):
    # A lockout page can still mention "password" in prose; lockout must win.
    signals = PageSignals(
        url="https://example.com/blocked",
        title="Account locked",
        visible_text="Too many failed attempts with your password. Account locked.",
        form_field_names=("email", "password"),
    )
    assert detector.detect(signals) == AuthState.ACCOUNT_LOCKED


# ---------------------------------------------------------------------------
# AuthorizedAccounts
# ---------------------------------------------------------------------------


def _identity(service: str = "example.com") -> AccountIdentity:
    return AccountIdentity(
        service=service,
        display_name="Jordan Example",
        email="jordan@example.com",
        detected_at=datetime.now(),
        state=AuthState.SIGNED_IN,
        confidence=0.9,
    )


def test_unauthorized_service_refused(tmp_path):
    accounts = AuthorizedAccounts(path=tmp_path / "authorized.json")
    assert accounts.is_authorized("example.com") is False
    with pytest.raises(NotAuthorized):
        accounts.require("example.com")


def test_authorize_persists_across_reopen(tmp_path):
    path = tmp_path / "authorized.json"
    accounts = AuthorizedAccounts(path=path)
    accounts.authorize("example.com", _identity())

    reopened = AuthorizedAccounts(path=path)
    assert reopened.is_authorized("example.com") is True
    identity = reopened.require("example.com")
    assert identity.email == "jordan@example.com"


def test_revoke_persists_across_reopen(tmp_path):
    path = tmp_path / "authorized.json"
    accounts = AuthorizedAccounts(path=path)
    accounts.authorize("example.com", _identity())
    accounts.revoke("example.com")

    reopened = AuthorizedAccounts(path=path)
    assert reopened.is_authorized("example.com") is False
    with pytest.raises(NotAuthorized):
        reopened.require("example.com")


def test_list_returns_authorized_identities(tmp_path):
    accounts = AuthorizedAccounts(path=tmp_path / "authorized.json")
    accounts.authorize("example.com", _identity("example.com"))
    accounts.authorize("other.com", _identity("other.com"))

    services = {identity.service for identity in accounts.list()}
    assert services == {"example.com", "other.com"}


# ---------------------------------------------------------------------------
# credentials: generate_password / suggest_usernames
# ---------------------------------------------------------------------------


def test_password_length_and_uniqueness():
    a = generate_password(20)
    b = generate_password(20)
    assert len(a) == 20
    assert len(b) == 20
    assert a != b


def test_password_covers_all_character_classes():
    pwd = generate_password(24, symbols=True)
    assert any(c in string.ascii_lowercase for c in pwd)
    assert any(c in string.ascii_uppercase for c in pwd)
    assert any(c in string.digits for c in pwd)
    assert any(c not in string.ascii_letters + string.digits for c in pwd)


def test_password_without_symbols_has_none():
    for _ in range(20):
        pwd = generate_password(16, symbols=False)
        assert all(c in string.ascii_letters + string.digits for c in pwd)


def test_password_too_short_rejected():
    with pytest.raises(ValueError):
        generate_password(2)


def test_suggest_usernames_count_and_uniqueness():
    suggestions = suggest_usernames("Jordan Example", count=5)
    assert len(suggestions) == 5
    assert len(set(suggestions)) == 5


IMPERSONATION_WORDS = (
    "admin",
    "official",
    "support",
    "verified",
    "staff",
    "moderator",
    "security",
    "root",
)


def test_suggest_usernames_non_impersonating():
    suggestions = suggest_usernames(
        "Jordan Example", count=5, seed_words=("official", "admin", "gamer")
    )
    for suggestion in suggestions:
        lowered = suggestion.lower()
        for banned in IMPERSONATION_WORDS:
            assert banned not in lowered


# ---------------------------------------------------------------------------
# CredentialVault
# ---------------------------------------------------------------------------


def test_vault_unavailable_refuses_to_store(monkeypatch):
    vault = CredentialVault(namespace="jarvis-accounts-test")
    monkeypatch.setattr(CredentialVault, "available", lambda self: False)

    with pytest.raises(VaultUnavailable):
        vault.store("example.com", "jordan", "super-secret-value")


def test_vault_repr_and_str_never_leak_secret():
    vault = CredentialVault(namespace="jarvis-accounts-test")
    secret = "hunter2-super-secret"

    assert secret not in repr(vault)
    assert secret not in str(vault)
    assert "namespace" in repr(vault)


def test_vault_store_never_writes_plaintext_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    vault = CredentialVault(namespace="jarvis-accounts-test")
    monkeypatch.setattr(CredentialVault, "available", lambda self: False)

    with pytest.raises(VaultUnavailable):
        vault.store("example.com", "jordan", "super-secret-value")

    # Nothing must have been written anywhere as a plaintext fallback.
    written_files = list(tmp_path.rglob("*"))
    assert written_files == []


def test_vault_round_trip_with_fake_keyring_backend(monkeypatch):
    """Exercise the available()/store()/fetch() path without touching a real
    OS keyring, using an in-memory fake keyring module."""
    import jarvis.accounts.credentials as credentials_mod

    store: dict[tuple[str, str], str] = {}

    class FakeBackend:
        pass

    class FakeKeyring:
        @staticmethod
        def get_keyring():
            return FakeBackend()

        @staticmethod
        def set_password(service, username, secret):
            store[(service, username)] = secret

        @staticmethod
        def get_password(service, username):
            return store.get((service, username))

    monkeypatch.setattr(credentials_mod, "keyring", FakeKeyring())
    monkeypatch.setattr(credentials_mod, "_KEYRING_IMPORTED", True)

    vault = CredentialVault(namespace="jarvis-accounts-test")
    assert vault.available() is True

    vault.store("example.com", "jordan", "super-secret-value")
    assert vault.fetch("example.com", "jordan") == "super-secret-value"

    # The value must never leak through repr/str even after storing it.
    assert "super-secret-value" not in repr(vault)
    assert "super-secret-value" not in str(vault)


# ---------------------------------------------------------------------------
# Guided account creation
# ---------------------------------------------------------------------------


class FakeVault:
    """Minimal stand-in for CredentialVault, so creation tests do not depend
    on a real OS keyring backend being present."""

    def __init__(self):
        self.stored: dict[str, tuple[str, str]] = {}

    def store(self, service, username, secret):
        self.stored[service] = (username, secret)

    def fetch(self, service, username):
        return self.stored.get(service, (None, None))[1]

    def available(self) -> bool:
        return True

    def __repr__(self):
        return "FakeVault(...)"


def _drive_to_step(flow: GuidedAccountCreation, target: SignupStep):
    """Advance `flow` with next() until it reaches `target`, taking care of
    the confirm_user_review() gate. Test helper only."""
    guard = 0
    while flow.current_step != target:
        guard += 1
        if guard > 20:
            raise AssertionError(f"did not reach {target} (stuck at {flow.current_step})")
        if flow.current_step == SignupStep.USER_REVIEW and not flow._reviewed:
            flow.confirm_user_review()
        flow.next()


def test_guided_creation_pauses_at_user_review():
    flow = GuidedAccountCreation(FakeVault())
    flow.start("example.com", {"full_name": "Jordan Example", "email": "j@example.com"})

    _drive_to_step(flow, SignupStep.USER_REVIEW)
    instruction = flow.next()  # not reviewed yet -> should not advance
    assert instruction.step == SignupStep.USER_REVIEW
    assert flow.current_step == SignupStep.USER_REVIEW
    assert instruction.generated_credentials is not None
    assert "username" in instruction.generated_credentials
    assert "password" in instruction.generated_credentials


def test_guided_creation_pauses_at_captcha():
    flow = GuidedAccountCreation(FakeVault())
    flow.start("example.com", {"full_name": "Jordan Example", "email": "j@example.com"})
    _drive_to_step(flow, SignupStep.CAPTCHA_PAUSE)

    instruction = flow._instruction_for_current()
    assert instruction.step == SignupStep.CAPTCHA_PAUSE
    assert instruction.pause is not None
    assert instruction.pause.state == AuthState.CAPTCHA_REQUIRED
    assert instruction.pause.resume_token


def test_guided_creation_pauses_at_otp():
    flow = GuidedAccountCreation(FakeVault())
    flow.start("example.com", {"full_name": "Jordan Example", "email": "j@example.com"})
    _drive_to_step(flow, SignupStep.OTP_PAUSE)

    instruction = flow._instruction_for_current()
    assert instruction.step == SignupStep.OTP_PAUSE
    assert instruction.pause is not None
    assert instruction.pause.state == AuthState.MFA_REQUIRED


def test_guided_creation_completes_and_stores_credentials():
    vault = FakeVault()
    flow = GuidedAccountCreation(vault)
    flow.start("example.com", {"full_name": "Jordan Example", "email": "j@example.com"})

    _drive_to_step(flow, SignupStep.RECOVERY_CONFIRM)
    flow.provide("recovery_confirmed", True)
    _drive_to_step(flow, SignupStep.DONE)
    instruction = flow.next()

    assert instruction.done is True
    assert "example.com" in vault.stored
    username, secret = vault.stored["example.com"]
    assert username
    assert secret
    # Credentials must not linger in the flow's own memory after submission.
    assert flow._password is None


def test_guided_creation_refuses_to_fabricate_missing_fields():
    flow = GuidedAccountCreation(FakeVault())
    flow.start("example.com", {"full_name": "Jordan Example"})  # no email
    flow.next()  # OPEN_SIGNUP -> FILL_BASIC_FIELDS

    instruction = flow.next()  # still missing "email" -> must not advance
    assert flow.current_step == SignupStep.FILL_BASIC_FIELDS
    assert "email" in instruction.missing_fields
    # No fabricated value was inserted.
    assert "email" not in flow.fields


def test_guided_creation_refuses_sensitive_field_in_profile():
    flow = GuidedAccountCreation(FakeVault())
    with pytest.raises(AccountCreationRefused):
        flow.start("example.com", {"full_name": "Jordan", "password": "whatever123"})


def test_guided_creation_refuses_sensitive_field_via_provide():
    flow = GuidedAccountCreation(FakeVault())
    flow.start("example.com", {"full_name": "Jordan Example", "email": "j@example.com"})
    with pytest.raises(AccountCreationRefused):
        flow.provide("password", "whatever123")


def test_guided_creation_refuses_bulk_creation_same_service():
    flow = GuidedAccountCreation(FakeVault())
    flow.start("example.com", {"full_name": "Jordan Example", "email": "j@example.com"})
    with pytest.raises(BulkCreationRefused):
        flow.start("example.com", {"full_name": "Jordan Example", "email": "j@example.com"})


def test_guided_creation_allows_different_services():
    flow = GuidedAccountCreation(FakeVault())
    flow.start("example.com", {"full_name": "Jordan Example", "email": "j@example.com"})
    # A different service in the same session must not raise.
    flow.start("other.com", {"full_name": "Jordan Example", "email": "j@example.com"})


# ---------------------------------------------------------------------------
# No auto-solve path exists for CAPTCHA or MFA, anywhere in this package.
# ---------------------------------------------------------------------------


FORBIDDEN_METHOD_MARKERS = (
    "solve",
    "bypass",
    "auto_verify",
    "autoverify",
    "answer_captcha",
    "submit_otp",
    "resolve_challenge",
    "crack",
)


def test_no_auto_solve_hooks_exist_anywhere_in_accounts_package():
    candidates = [AuthPause, SessionDetector, GuidedAccountCreation, CredentialVault]
    for cls in candidates:
        for attr_name in dir(cls):
            lowered = attr_name.lower()
            for marker in FORBIDDEN_METHOD_MARKERS:
                assert marker not in lowered, (
                    f"{cls.__name__}.{attr_name} looks like a challenge-solving "
                    "hook, which must never exist"
                )


def test_captcha_and_otp_pauses_always_require_manual_handoff():
    """Reaching a CAPTCHA or OTP pause step never yields an instruction that
    can be satisfied programmatically - it always carries a human-facing
    instruction and a resume token, never a place to plug in a "solution"."""
    flow = GuidedAccountCreation(FakeVault())
    flow.start("example.com", {"full_name": "Jordan Example", "email": "j@example.com"})
    _drive_to_step(flow, SignupStep.CAPTCHA_PAUSE)
    instruction = flow._instruction_for_current()

    assert not hasattr(instruction, "solution")
    assert not hasattr(instruction, "captcha_token")
    assert "yourself" in instruction.message or "you" in instruction.message.lower()


def test_auth_pause_only_covers_states_needing_a_human():
    with pytest.raises(ValueError):
        AuthPause.for_state("example.com", AuthState.SIGNED_IN)
