"""His voiceprint encrypted at rest, and thresholds nobody can quietly edit."""

import pytest

from jarvis.voice.vault import Vault, VaultError


def fake_protect(data):
    return b"P" + bytes(reversed(data))


def fake_unprotect(blob):
    if not blob.startswith(b"P"):
        raise ValueError("not ours")
    return bytes(reversed(blob[1:]))


def make(path, **kw):
    return Vault(path, protect=fake_protect, unprotect=fake_unprotect, **kw)


@pytest.fixture
def vault(tmp_path):
    return make(tmp_path / "vault.key")


def test_round_trip_and_fresh_nonce(vault):
    blob = vault.encrypt(b"voiceprint")
    assert b"voiceprint" not in blob
    assert vault.decrypt(blob) == b"voiceprint"
    assert vault.encrypt(b"voiceprint") != blob


def test_flipped_bit_is_refused(vault):
    blob = bytearray(vault.encrypt(b"voiceprint"))
    blob[-1] ^= 1
    with pytest.raises(VaultError):
        vault.decrypt(bytes(blob))


def test_a_file_cannot_be_renamed_into_another(vault, tmp_path):
    vault.write(tmp_path / "a.bin", b"secret")
    (tmp_path / "b.bin").write_bytes((tmp_path / "a.bin").read_bytes())
    assert vault.read(tmp_path / "a.bin") == b"secret"
    with pytest.raises(VaultError):
        vault.read(tmp_path / "b.bin")


def test_another_key_cannot_open(vault, tmp_path):
    blob = vault.encrypt(b"x")
    with pytest.raises(VaultError):
        make(tmp_path / "other.key").decrypt(blob)


def test_signed_json_catches_a_changed_threshold(vault):
    signed = vault.sign({"version": 2, "thresholds": {"p_accept": 0.97}})
    assert vault.verify(signed)
    signed["thresholds"]["p_accept"] = 0.0
    assert not vault.verify(signed)
    assert not vault.verify({"version": 2})


def test_key_is_created_once_and_reused(tmp_path):
    blob = make(tmp_path / "k").encrypt(b"x")
    assert make(tmp_path / "k").decrypt(blob) == b"x"


def test_missing_key_without_create_is_an_error(tmp_path):
    with pytest.raises(VaultError):
        make(tmp_path / "k", create=False).encrypt(b"x")


def test_unreadable_key_is_an_error(tmp_path):
    (tmp_path / "k").write_bytes(b"garbage")
    with pytest.raises(VaultError):
        make(tmp_path / "k").encrypt(b"x")


def test_real_dpapi_round_trip(tmp_path):
    pytest.importorskip("win32crypt")
    v = Vault(tmp_path / "k")
    assert v.decrypt(v.encrypt(b"his voice")) == b"his voice"
    assert len((tmp_path / "k").read_bytes()) > 32  # a DPAPI blob, never the bare key


def test_an_old_key_is_migrated_once_and_still_opens_old_files(tmp_path):
    """Keys from before the DPAPI entropy are re-wrapped on first use."""
    def old_protect(data):
        return b"OLD" + data

    def old_unprotect(blob):
        if not blob.startswith(b"OLD"):
            raise ValueError("not old")
        return blob[3:]

    old = Vault(tmp_path / "k", protect=old_protect, unprotect=old_unprotect)
    sealed = old.encrypt(b"his voiceprint")
    new = Vault(tmp_path / "k", protect=fake_protect, unprotect=fake_unprotect, legacy_unprotect=old_unprotect)
    assert new.decrypt(sealed) == b"his voiceprint"
    assert new.migrated and (tmp_path / "k").read_bytes().startswith(b"P")
    again = Vault(tmp_path / "k", protect=fake_protect, unprotect=fake_unprotect, legacy_unprotect=old_unprotect)
    assert again.decrypt(sealed) == b"his voiceprint" and not again.migrated


def test_real_dpapi_entropy_migration(tmp_path):
    pytest.importorskip("win32crypt")
    import win32crypt

    from jarvis.voice import vault as vault_module

    raw = b"k" * 32
    (tmp_path / "k").write_bytes(win32crypt.CryptProtectData(raw, "old", None, None, None, 0))
    v = Vault(tmp_path / "k")
    assert v._master() == raw and v.migrated
    # now bound to the entropy: the entropy-less call can no longer open it
    with pytest.raises(Exception):
        win32crypt.CryptUnprotectData((tmp_path / "k").read_bytes(), None, None, None, 0)
    assert vault_module.dpapi_unprotect((tmp_path / "k").read_bytes()) == raw
