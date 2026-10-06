"""Keeping his voiceprint his: encrypted at rest, and tamper-evident.

From Gautam's brief: "cryptography: encrypt the biometric vectors (AES-256)"
and "hashlib: ensure nobody alters the calibration profiles or thresholds".
Implemented as:

* one random 32-byte key, generated once, stored only as a Windows DPAPI
  blob (`CryptProtectData`, current user). Copy the folder to another PC,
  or log in as someone else, and the blob will not open;
* AES-256-GCM for the model file and enrollment recordings - authenticated,
  so a flipped bit fails to decrypt instead of loading garbage. The file
  name is bound in as associated data, so one file cannot be swapped for
  another;
* HMAC-SHA256 over the JSON the lock trusts (its thresholds). A file that
  fails the check keeps the lock *closed*.

Not done, on purpose: deriving the key from the voice itself. Embeddings
differ on every utterance and more when he is ill; a voice-derived key would
lock him out of his own profile.

Honest limit: DPAPI stops other accounts and other machines. Malware already
running as Gautam can ask DPAPI exactly as JARVIS does.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

MAGIC = b"JVLT1"
NONCE = 12
KEY_BYTES = 32


class VaultError(Exception):
    """Could not open something: wrong key, tampered or truncated data."""


#: DPAPI "optional entropy" (the brief's "entropy salt"): a second secret the
#: blob is bound to. Honest size of the gain: it is in this source file, so
#: it stops generic DPAPI-blob harvesters, not code written against JARVIS.
DPAPI_ENTROPY = b"JARVIS/voice-vault/v2/2026-10-04"


def dpapi_protect(data: bytes) -> bytes:
    import win32crypt

    return win32crypt.CryptProtectData(data, "JARVIS voice vault", DPAPI_ENTROPY, None, None, 0)


def dpapi_unprotect(blob: bytes) -> bytes:
    import win32crypt

    return win32crypt.CryptUnprotectData(blob, DPAPI_ENTROPY, None, None, 0)[1]


def dpapi_unprotect_legacy(blob: bytes) -> bytes:
    """Keys made before the entropy (2026-10-04 evening) - read once, then re-wrapped."""
    import win32crypt

    return win32crypt.CryptUnprotectData(blob, None, None, None, 0)[1]


def canonical(payload: Dict[str, Any]) -> bytes:
    body = {k: v for k, v in payload.items() if k != "hmac"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


class Vault:
    def __init__(
        self,
        key_file: Path,
        *,
        protect: Callable[[bytes], bytes] = dpapi_protect,
        unprotect: Callable[[bytes], bytes] = dpapi_unprotect,
        create: bool = True,
        legacy_unprotect: Optional[Callable[[bytes], bytes]] = None,
    ) -> None:
        self.key_file = Path(key_file)
        self.protect = protect
        self.unprotect = unprotect
        self.create = create
        if legacy_unprotect is None and unprotect is dpapi_unprotect:
            legacy_unprotect = dpapi_unprotect_legacy
        self.legacy_unprotect = legacy_unprotect
        self.migrated = False
        self._key: Optional[bytes] = None

    def _master(self) -> bytes:
        if self._key is not None:
            return self._key
        if self.key_file.is_file():
            blob = self.key_file.read_bytes()
            try:
                key = self.unprotect(blob)
            except Exception as e:
                key = self._migrate(blob, e)
        elif self.create:
            key = os.urandom(KEY_BYTES)
            self.key_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.key_file.with_suffix(".tmp")
            tmp.write_bytes(self.protect(key))
            os.replace(tmp, self.key_file)
        else:
            raise VaultError(f"no vault key at {self.key_file}")
        if len(key) != KEY_BYTES:
            raise VaultError("vault key has the wrong length")
        self._key = key
        return key

    def _migrate(self, blob: bytes, error: Exception) -> bytes:
        """An older key format: read it the old way, re-wrap it the new way."""
        if self.legacy_unprotect is None:
            raise VaultError(f"vault key unreadable: {error}") from error
        try:
            key = self.legacy_unprotect(blob)
        except Exception as e:
            raise VaultError(f"vault key unreadable: {error}") from e
        tmp = self.key_file.with_suffix(".tmp")
        tmp.write_bytes(self.protect(key))
        os.replace(tmp, self.key_file)
        self.migrated = True
        return key

    def _subkey(self, label: bytes) -> bytes:
        # Separate keys for encryption and signing, both from the one master.
        return hmac.new(self._master(), label, hashlib.sha256).digest()

    def encrypt(self, data: bytes, *, aad: bytes = b"") -> bytes:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        nonce = os.urandom(NONCE)
        return MAGIC + nonce + AESGCM(self._subkey(b"jarvis-voice-enc")).encrypt(nonce, data, aad)

    def decrypt(self, blob: bytes, *, aad: bytes = b"") -> bytes:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if not blob.startswith(MAGIC) or len(blob) < len(MAGIC) + NONCE + 16:
            raise VaultError("not a vault file")
        nonce = blob[len(MAGIC): len(MAGIC) + NONCE]
        try:
            return AESGCM(self._subkey(b"jarvis-voice-enc")).decrypt(nonce, blob[len(MAGIC) + NONCE:], aad)
        except InvalidTag as e:
            raise VaultError("vault file failed authentication (tampered, or another key)") from e

    def write(self, path: Path, data: bytes) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(self.encrypt(data, aad=path.name.encode("utf-8")))
        os.replace(tmp, path)

    def read(self, path: Path) -> bytes:
        path = Path(path)
        return self.decrypt(path.read_bytes(), aad=path.name.encode("utf-8"))

    def sign(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        digest = hmac.new(self._subkey(b"jarvis-voice-mac"), canonical(payload), hashlib.sha256).hexdigest()
        return {**{k: v for k, v in payload.items() if k != "hmac"}, "hmac": digest}

    def verify(self, payload: Dict[str, Any]) -> bool:
        claimed = payload.get("hmac")
        if not isinstance(claimed, str):
            return False
        expected = hmac.new(self._subkey(b"jarvis-voice-mac"), canonical(payload), hashlib.sha256).hexdigest()
        return hmac.compare_digest(claimed, expected)
