"""Credential generation and OS-keyring-backed storage.

The security promise of this module is narrow and absolute: a secret that
passes through `CredentialVault` is either handed to the OS keyring, or it is
refused outright. There is no plaintext fallback file, and neither `__repr__`
nor `__str__` on the vault ever reflects a stored value, because a vault
object can end up in a log line or a debugger dump by accident and that must
stay safe.

`keyring` is an optional dependency: it is imported in a try/except so this
module (and the rest of `jarvis.accounts`) works on a machine where it is not
installed. When it is missing, or the machine has no real keyring backend
configured, `CredentialVault.store` raises `VaultUnavailable` rather than
silently writing the secret anywhere.
"""

from __future__ import annotations

import logging
import re
import secrets
import string
from typing import Optional, Sequence

logger = logging.getLogger("jarvis.accounts.credentials")

try:
    import keyring
    from keyring.errors import KeyringError

    _KEYRING_IMPORTED = True
except ImportError:  # pragma: no cover - exercised on machines without keyring
    keyring = None  # type: ignore[assignment]
    KeyringError = Exception  # type: ignore[assignment,misc]
    _KEYRING_IMPORTED = False


_SYMBOLS = "!@#$%^&*()-_=+[]{}"


def generate_password(length: int = 20, *, symbols: bool = True) -> str:
    """A random password built from `secrets`, guaranteeing every required
    character class (lower, upper, digit, and symbol unless disabled) is
    present at least once.
    """
    classes = [string.ascii_lowercase, string.ascii_uppercase, string.digits]
    if symbols:
        classes.append(_SYMBOLS)
    if length < len(classes):
        raise ValueError(
            f"length must be at least {len(classes)} to cover every "
            "required character class"
        )

    required = [secrets.choice(cls) for cls in classes]
    pool = "".join(classes)
    filler = [secrets.choice(pool) for _ in range(length - len(required))]

    chars = required + filler
    # Fisher-Yates shuffle using secrets so class-position isn't predictable.
    for i in range(len(chars) - 1, 0, -1):
        j = secrets.randbelow(i + 1)
        chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)


#: Words that would make a suggested username read as an official, verified,
#: or otherwise authoritative account rather than a personal one. Suggestions
#: never include these, whether generated here or supplied via seed_words.
_IMPERSONATION_MARKERS = (
    "admin",
    "administrator",
    "official",
    "verified",
    "support",
    "staff",
    "security",
    "moderator",
    "mod",
    "root",
    "system",
    "ceo",
    "founder",
    "owner",
    "helpdesk",
    "service",
    "team",
)

_NON_ALNUM = re.compile(r"[^a-z0-9]")


def _sanitize_word(word: str) -> str:
    return _NON_ALNUM.sub("", word.lower())


def _is_impersonating(word: str) -> bool:
    lowered = word.lower()
    return any(marker in lowered for marker in _IMPERSONATION_MARKERS)


def suggest_usernames(
    full_name: str, *, count: int = 5, seed_words: Sequence[str] = ()
) -> list[str]:
    """Safe username suggestions derived from `full_name` and `seed_words`.

    "Safe" here means: never a bare claim to authority or official status
    (no "admin", "support", "official", ...), and never suggested with the
    confidence of being unique or reserved - a numeric suffix is always
    appended precisely so it does not read as a claimed, verified handle.
    """
    parts = [_sanitize_word(p) for p in re.split(r"\s+", full_name.strip()) if p]
    parts = [p for p in parts if p]
    if not parts:
        parts = ["user"]

    first = parts[0]
    last = parts[-1] if len(parts) > 1 else ""
    initials = "".join(p[0] for p in parts)

    safe_seeds = [_sanitize_word(w) for w in seed_words if w]
    safe_seeds = [w for w in safe_seeds if w and not _is_impersonating(w)]

    bases = []
    if last:
        bases.append(first + last)
        bases.append(f"{first}.{last}")
        bases.append(initials + last)
    bases.append(first)
    bases.extend(safe_seeds)

    seen_bases: list[str] = []
    for base in bases:
        if base and base not in seen_bases:
            seen_bases.append(base)
    if not seen_bases:
        seen_bases = ["user"]

    suggestions: list[str] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = max(count * 20, 20)
    while len(suggestions) < count and attempts < max_attempts:
        base = seen_bases[attempts % len(seen_bases)]
        suffix = secrets.randbelow(9000) + 100
        candidate = f"{base}{suffix}"
        attempts += 1
        if candidate in seen or _is_impersonating(candidate):
            continue
        seen.add(candidate)
        suggestions.append(candidate)

    return suggestions


class VaultUnavailable(Exception):
    """Raised when a credential cannot be safely stored or retrieved.

    This is the refusal path, not an error to work around: it means either
    `keyring` is not installed or no real OS keyring backend is configured.
    Callers must not respond to this by writing the secret anywhere else.
    """


class CredentialVault:
    """Write-only-to-OS-keyring credential storage.

    Every secret is namespaced under `namespace:service` as the keyring
    "service name", with the account username as the keyring "username".
    Nothing is ever written to disk, logged, or kept in JARVIS memory by this
    class - if `keyring` cannot do the job, `store` refuses.
    """

    def __init__(self, namespace: str = "jarvis-accounts"):
        self.namespace = namespace

    def available(self) -> bool:
        """Whether a real, usable keyring backend is present."""
        if not _KEYRING_IMPORTED:
            return False
        try:
            backend = keyring.get_keyring()
        except Exception:
            return False
        # keyring falls back to a "fail"/"null" backend when nothing real is
        # configured; that backend accepts calls but cannot actually store
        # anything, so it must not be treated as available.
        backend_name = type(backend).__name__.lower()
        if "fail" in backend_name or "null" in backend_name:
            return False
        return True

    def _service_name(self, service: str) -> str:
        return f"{self.namespace}:{service}"

    def store(self, service: str, username: str, secret: str) -> None:
        if not self.available():
            raise VaultUnavailable(
                "No usable OS keyring backend is available on this machine. "
                "JARVIS refuses to store this credential in plaintext as a "
                "fallback - install/configure a keyring backend, or store "
                "this credential yourself."
            )
        try:
            keyring.set_password(self._service_name(service), username, secret)
        except KeyringError as e:
            raise VaultUnavailable(f"Keyring backend refused the write: {e}") from e
        logger.info(f"Stored credential for service={service!r}")

    def fetch(self, service: str, username: str) -> Optional[str]:
        if not _KEYRING_IMPORTED:
            raise VaultUnavailable("keyring is not installed on this machine.")
        try:
            return keyring.get_password(self._service_name(service), username)
        except KeyringError as e:
            raise VaultUnavailable(f"Keyring backend refused the read: {e}") from e

    def __repr__(self) -> str:
        return f"CredentialVault(namespace={self.namespace!r})"

    __str__ = __repr__
