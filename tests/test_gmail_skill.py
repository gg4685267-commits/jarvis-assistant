"""GmailSkill taken through the full lifecycle against FakeMailBackend.

DISCOVER -> OPEN -> AUTHENTICATE -> READ -> SEARCH -> DRAFT -> PREPARE
    -> CONFIRM -> SEND -> VERIFY

Proves two things end to end, against a fake backend that never touches a
network: SEND stops for confirmation and does not actually send until
`confirm()` is called, and VERIFY can tell the difference between "sent" and
"not sent".
"""

from __future__ import annotations

import pytest

from jarvis.skills.gmail import AuthenticationRequired, FakeMailBackend, GmailSkill
from jarvis.skills.lifecycle import Phase, SkillRegistry


def _skill(signed_in: bool = True) -> GmailSkill:
    return GmailSkill(FakeMailBackend(signed_in=signed_in))


# ---- the full arc, in order --------------------------------------------------


def test_full_lifecycle_discover_through_verify():
    skill = _skill()

    discover = skill.run(Phase.DISCOVER)
    assert discover.ok
    assert set(discover.output["phases"]) == {p.value for p in Phase}

    opened = skill.run(Phase.OPEN)
    assert opened.ok
    assert opened.output["signed_in"] is True

    authed = skill.run(Phase.AUTHENTICATE)
    assert authed.ok
    assert authed.output["authenticated"] is True

    read = skill.run(Phase.READ)
    assert read.ok
    assert len(read.output) >= 1

    searched = skill.run(Phase.SEARCH, query="invoice")
    assert searched.ok
    assert any("invoice" in t["subject"].lower() for t in searched.output)

    drafted = skill.run(Phase.DRAFT, to="a@example.com", subject="Hi", body="draft body")
    assert drafted.ok
    draft_id = drafted.output["id"]
    assert drafted.output["prepared"] is False

    prepared = skill.run(Phase.PREPARE, draft_id=draft_id, body="final body")
    assert prepared.ok
    assert prepared.output["prepared"] is True
    assert prepared.output["body"] == "final body"

    confirmed_preview = skill.run(
        Phase.CONFIRM, draft_id=draft_id, to="a@example.com", subject="Hi", body="final body"
    )
    assert confirmed_preview.ok, "CONFIRM is SAFE_AUTOMATIC and runs immediately"
    assert "final body" in confirmed_preview.output["preview"]

    # SEND: blocked until explicitly confirmed, and nothing was sent yet.
    blocked = skill.run(Phase.SEND, draft_id=draft_id)
    assert blocked.ok is False
    assert blocked.needs_confirmation is True

    unverified = skill.run(Phase.VERIFY, message_id="whatever-not-sent-yet")
    assert unverified.ok
    assert unverified.output["sent"] is False

    sent = skill.confirm(Phase.SEND, draft_id=draft_id)
    assert sent.ok is True
    assert sent.output["sent"] is True
    message_id = sent.output["message_id"]

    verified = skill.run(Phase.VERIFY, message_id=message_id)
    assert verified.ok
    assert verified.output["sent"] is True
    assert verified.output["message_id"] == message_id


def test_send_never_touches_the_backend_before_confirm():
    skill = _skill()
    drafted = skill.run(Phase.DRAFT, to="a@example.com", subject="Hi", body="x")
    draft_id = drafted.output["id"]

    skill.run(Phase.SEND, draft_id=draft_id)

    # The draft must still exist unsent on the backend - run() alone must not
    # have called backend.send().
    assert draft_id in skill.backend._drafts
    assert skill.backend._sent == {}


def test_send_requires_confirmation_at_the_lifecycle_level():
    from jarvis.skills.lifecycle import PHASE_POLICY, PhasePolicy

    assert PHASE_POLICY[Phase.SEND] is PhasePolicy.EXPLICIT_CONFIRMATION


# ---- authenticate pauses rather than logging in itself ----------------------


def test_authenticate_pauses_when_signed_out():
    skill = _skill(signed_in=False)

    result = skill.run(Phase.AUTHENTICATE)

    assert result.ok is False
    assert result.denied is False, "signed-out is a pause, not a policy denial"
    assert "sign" in (result.error or "").lower()


def test_authentication_required_is_a_real_exception_type():
    with pytest.raises(AuthenticationRequired):
        raise AuthenticationRequired("signed out")


def test_reading_while_signed_out_fails_honestly():
    skill = _skill(signed_in=False)

    result = skill.run(Phase.READ)

    assert result.ok is False
    assert "signed in" in (result.error or "").lower()


# ---- fake backend behaves like a real mailbox would --------------------------


def test_fake_backend_read_thread_by_id():
    backend = FakeMailBackend()
    threads = backend.list_threads()
    first = threads[0]

    fetched = backend.read_thread(first["id"])

    assert fetched == first


def test_fake_backend_unknown_draft_raises_keyerror():
    backend = FakeMailBackend()
    with pytest.raises(KeyError):
        backend.update_draft("no-such-draft", body="x")
    with pytest.raises(KeyError):
        backend.send("no-such-draft")


def test_fake_backend_verify_sent_false_for_unknown_message():
    backend = FakeMailBackend()
    assert backend.verify_sent("never-existed") == {"sent": False, "message_id": "never-existed"}


# ---- coverage: gmail implements all ten phases -------------------------------


def test_gmail_skill_implements_all_ten_phases():
    registry = SkillRegistry()
    registry.register(_skill())

    coverage = registry.coverage()

    assert len(coverage["gmail"]) == 10
    assert set(coverage["gmail"]) == set(Phase)
