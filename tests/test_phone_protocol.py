"""§24: pairing, signatures, replay protection, session expiry.

The transport is local today, which makes it tempting to test this lightly.
It is tested properly instead, because the whole reason the security model
lives in `protocol` rather than in `adb` is that it has to still be correct
when the transport becomes a socket on the LAN - and that is not the moment
to discover the signature does not cover the device id.
"""

from __future__ import annotations

import time

import pytest

from jarvis.phone.protocol import (
    CLOCK_SKEW_SECONDS,
    MAX_NONCES,
    Authenticator,
    CommandKind,
    Envelope,
    MUTATING_COMMANDS,
    ProtocolError,
    ReplayRejected,
    ReplayWindow,
    Session,
    SessionExpired,
    Unauthenticated,
    canonical,
    pair,
    sign,
    verify,
)


@pytest.fixture
def auth():
    session, _secret = pair("android-test")
    return Authenticator(session)


# ---- signing ---------------------------------------------------------------


def test_canonical_form_is_stable_across_key_order():
    """Both ends must produce identical bytes without sharing a serialiser."""
    a = canonical({"b": 2, "a": 1, "c": {"y": 2, "x": 1}})
    b = canonical({"c": {"x": 1, "y": 2}, "a": 1, "b": 2})
    assert a == b


def test_a_sealed_envelope_verifies(auth):
    envelope = auth.seal(CommandKind.PING.value, {"n": 1})
    assert auth.open(envelope) is envelope


def test_verify_rejects_an_empty_signature():
    assert verify("secret", {"a": 1}, "") is False
    assert verify("", {"a": 1}, sign("secret", {"a": 1})) is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", "place_call"),
        ("device_id", "someone-elses-phone"),
        ("session_id", "another-session"),
        ("nonce", "deadbeefdeadbeefdead"),
    ],
)
def test_tampering_with_any_covered_field_invalidates_the_signature(auth, field, value):
    """The signature covers the envelope, not just the payload.

    A signature over `body` alone would let an attacker who saw one command
    swap its `kind` and keep it valid - which is the difference between
    replaying a `ping` and placing a call.
    """
    envelope = auth.seal(CommandKind.PING.value, {"n": 1})
    setattr(envelope, field, value)
    with pytest.raises((Unauthenticated, ReplayRejected)):
        auth.open(envelope)


def test_tampering_with_the_body_invalidates_the_signature(auth):
    envelope = auth.seal(CommandKind.PLACE_CALL.value, {"number": "+911111111111"})
    envelope.body["number"] = "+919999999999"
    with pytest.raises(Unauthenticated):
        auth.open(envelope)


def test_an_envelope_signed_with_another_secret_is_refused():
    session, _ = pair("android-test")
    auth = Authenticator(session)

    impostor = Envelope(
        kind="ping",
        device_id=session.device_id,
        session_id=session.session_id,
    ).seal("not-the-right-secret")

    with pytest.raises(Unauthenticated, match="signature"):
        auth.open(impostor)


def test_an_envelope_from_a_different_device_is_refused(auth):
    other_session, other_secret = pair("someone-elses-phone")
    envelope = Envelope(
        kind="ping",
        device_id=other_session.device_id,
        session_id=other_session.session_id,
    ).seal(other_secret)

    with pytest.raises(Unauthenticated, match="device"):
        auth.open(envelope)


# ---- replay ----------------------------------------------------------------


def test_the_same_envelope_cannot_be_opened_twice(auth):
    envelope = auth.seal(CommandKind.PLACE_CALL.value, {"number": "+911111111111"})
    auth.open(envelope)
    with pytest.raises(ReplayRejected, match="already used"):
        auth.open(envelope)


def test_an_envelope_outside_the_clock_window_is_refused(auth):
    envelope = auth.seal(CommandKind.PING.value)
    envelope.timestamp = time.time() - (CLOCK_SKEW_SECONDS + 5)
    envelope.seal(auth.session.secret)
    with pytest.raises(ReplayRejected, match="out of step"):
        auth.open(envelope)


def test_an_envelope_from_the_future_is_refused_too(auth):
    envelope = auth.seal(CommandKind.PING.value)
    envelope.timestamp = time.time() + (CLOCK_SKEW_SECONDS + 5)
    envelope.seal(auth.session.secret)
    with pytest.raises(ReplayRejected):
        auth.open(envelope)


def test_an_envelope_with_no_nonce_is_refused():
    window = ReplayWindow()
    with pytest.raises(ReplayRejected, match="no nonce"):
        window.check("", time.time())


def test_a_flood_cannot_evict_a_live_nonce_and_enable_a_replay():
    """Saturation refuses; it never forgets a nonce still inside the window.

    The first implementation dropped the oldest half when it hit the cap, and
    this test is why it does not any more: with every nonce sharing a
    timestamp, "oldest half" included the one being protected, so flooding the
    window was a way to make a captured envelope replayable again.
    """
    window = ReplayWindow()
    now = time.time()
    protected = "a-nonce-still-inside-the-window"
    window.check(protected, now)

    with pytest.raises(ReplayRejected, match="saturated"):
        for i in range(MAX_NONCES + 10):
            window.check(f"flood-{i}", now)

    # The point of the whole exercise: it is still remembered.
    with pytest.raises(ReplayRejected, match="already used"):
        window.check(protected, now)


def test_the_window_stays_bounded():
    window = ReplayWindow()
    now = time.time()
    with pytest.raises(ReplayRejected):
        for i in range(MAX_NONCES * 2):
            window.check(f"n-{i}", now)
    assert len(window) <= MAX_NONCES


def test_nonces_older_than_the_window_are_forgotten_so_it_drains():
    """Saturation must be temporary, or one burst disables the bridge forever."""
    window = ReplayWindow(window_seconds=10)
    old = 1000.0
    for i in range(50):
        window.check(f"old-{i}", old, now=old)
    assert len(window) == 50

    later = old + 60
    window.check("fresh", later, now=later)
    assert len(window) == 1


# ---- sessions --------------------------------------------------------------


def test_an_expired_session_refuses_everything(auth):
    envelope = auth.seal(CommandKind.PING.value)
    auth.session.established = time.time() - (auth.session.ttl + 60)
    with pytest.raises(SessionExpired, match="re-pair"):
        auth.open(envelope)


def test_renewing_a_session_makes_it_usable_again(auth):
    auth.session.established = time.time() - (auth.session.ttl + 60)
    auth.session.renew()
    envelope = auth.seal(CommandKind.PING.value)
    assert auth.open(envelope) is envelope


def test_pair_returns_the_secret_exactly_once_and_keeps_it_out_of_repr():
    session, secret = pair("android-test")
    assert secret
    assert secret not in repr(session)
    assert session.secret == secret


def test_expiry_is_checked_before_the_signature(auth):
    """Order matters: a wrong device must not learn anything from timing.

    An expired session refuses a *correctly* signed envelope with the expiry
    message, so the signature check is not reached at all.
    """
    envelope = auth.seal(CommandKind.PING.value)
    envelope.signature = "0" * 64
    auth.session.established = time.time() - (auth.session.ttl + 60)
    with pytest.raises(SessionExpired):
        auth.open(envelope)


# ---- the envelope itself ---------------------------------------------------


def test_an_envelope_round_trips_through_json(auth):
    envelope = auth.seal(CommandKind.PLACE_CALL.value, {"number": "+919812345678"})
    rebuilt = Envelope.from_json(envelope.to_json())
    assert rebuilt.body == envelope.body
    assert rebuilt.signature == envelope.signature
    assert auth.open(rebuilt) is rebuilt


def test_malformed_input_raises_a_protocol_error_not_a_json_error():
    with pytest.raises(ProtocolError, match="not JSON"):
        Envelope.from_json("{not json")
    with pytest.raises(ProtocolError, match="not an object"):
        Envelope.from_dict(["a", "list"])
    with pytest.raises(ProtocolError, match="malformed"):
        Envelope.from_dict({"no": "kind"})


def test_confidentiality_is_not_claimed(auth):
    """HMAC authenticates; it does not encrypt, and nothing here says it does."""
    envelope = auth.seal(CommandKind.PING.value)
    assert envelope.confidential is False


def test_the_command_set_is_closed_and_mutations_are_marked():
    """An open command channel would be a remote shell with a friendly name."""
    assert CommandKind.PLACE_CALL in MUTATING_COMMANDS
    assert CommandKind.SET_MIC_MUTE in MUTATING_COMMANDS
    # Reads are not audited; auditing a state poll fifty times a minute
    # buries the one line that mattered.
    assert CommandKind.CALL_STATE not in MUTATING_COMMANDS
    assert CommandKind.PING not in MUTATING_COMMANDS
