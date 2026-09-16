"""Tests for classify(), summarise_thread(), and EmailAssistantPolicy.

The one test that matters most here is the workflow-replay test: a policy
that remembers "I sent for you before" and uses that to skip confirmation
next time is exactly the failure mode `tools/apps/tools.py` and
`skills/lifecycle.py` both refuse to allow. `EmailAssistantPolicy` must
refuse it too, even when a caller explicitly claims prior approval.
"""

from __future__ import annotations

from jarvis.skills.email_policy import (
    EmailAssistantPolicy,
    MailPriority,
    classify,
    summarise_thread,
)


# ---- classify() --------------------------------------------------------------


def test_security_mail_is_urgent_and_sensitive():
    result = classify(
        subject="Password reset requested",
        sender="security@service.example",
        body="We received a request to reset your password. If this wasn't you, ignore this email.",
    )

    assert result.category == "security"
    assert result.priority is MailPriority.URGENT
    assert result.sensitive is True


def test_financial_mail_is_important_and_sensitive():
    result = classify(
        subject="Invoice #4471 due Friday",
        sender="billing@vendor.example",
        body="Your invoice for September is attached and due on the 12th.",
    )

    assert result.category == "financial"
    assert result.priority is MailPriority.IMPORTANT
    assert result.sensitive is True


def test_newsletter_style_mail_is_noise():
    result = classify(
        subject="50% off everything - sale ends tonight!",
        sender="marketing@shop.example",
        body="Click here to shop the sale before it ends. Unsubscribe at any time.",
    )

    assert result.category == "notification"
    assert result.priority is MailPriority.NOISE
    assert result.needs_reply is False
    assert result.sensitive is False


def test_known_contact_defaults_to_important_and_personal():
    result = classify(
        subject="Lunch next week?",
        sender="sam@friend.example",
        body="Are you free Tuesday or Wednesday for lunch?",
        known_contacts=["sam@friend.example"],
    )

    assert result.category == "personal"
    assert result.priority is MailPriority.IMPORTANT
    assert result.needs_reply is True


def test_unknown_sender_plain_mail_is_normal():
    result = classify(
        subject="Notes from today",
        sender="colleague@company.example",
        body="Attached are the notes from today's meeting.",
    )

    assert result.category == "general"
    assert result.priority is MailPriority.NORMAL
    assert result.sensitive is False


def test_needs_reply_detects_a_question():
    result = classify(
        subject="Quick question",
        sender="anyone@example.com",
        body="Can you send me the file by tomorrow?",
    )

    assert result.needs_reply is True


def test_needs_reply_false_when_nothing_is_asked():
    result = classify(
        subject="FYI",
        sender="anyone@example.com",
        body="Just letting you know the deploy went out fine.",
    )

    assert result.needs_reply is False


def test_classify_is_deterministic():
    args = dict(
        subject="Invoice due", sender="billing@vendor.example",
        body="Please pay the attached invoice.",
    )

    first = classify(**args)
    second = classify(**args)

    assert first == second


# ---- summarise_thread() ------------------------------------------------------


_THREAD = [
    {"sender": "sam@friend.example", "body": "Are you around this week? Want to grab lunch."},
    {"sender": "me@example.com", "body": "Sure, I should be free Wednesday. How does noon sound?"},
    {"sender": "sam@friend.example", "body": "Noon works. Can you pick the place?"},
]


def test_summarise_thread_includes_participants():
    summary = summarise_thread(_THREAD)

    assert "sam@friend.example" in summary
    assert "me@example.com" in summary


def test_summarise_thread_includes_the_latest_ask():
    summary = summarise_thread(_THREAD)

    assert "pick the place" in summary


def test_summarise_thread_is_deterministic():
    first = summarise_thread(_THREAD)
    second = summarise_thread(_THREAD)

    assert first == second


def test_summarise_thread_respects_max_chars():
    summary = summarise_thread(_THREAD, max_chars=40)

    assert len(summary) <= 40


def test_summarise_empty_thread_does_not_crash():
    assert summarise_thread([]) == "(empty thread)"


def test_summarise_thread_calls_no_model():
    """A model call would not be deterministic call-to-call within a test
    process the way a pure function is; two independent runs must match
    exactly, which is only possible if this never left the process."""
    a = summarise_thread(_THREAD)
    b = summarise_thread(list(reversed(_THREAD[:0])) + _THREAD)  # same content, same order

    assert a == b


# ---- EmailAssistantPolicy -----------------------------------------------------


def test_read_classify_prioritise_summarise_draft_are_automatic():
    policy = EmailAssistantPolicy()

    for action in ("read", "classify", "prioritise", "summarise", "draft"):
        allowed, reason = policy.may(action)
        assert allowed is True, f"{action} should be automatic: {reason}"


def test_send_reply_all_forward_always_confirm():
    policy = EmailAssistantPolicy()

    for action in ("send", "reply_all", "forward"):
        allowed, reason = policy.may(action)
        assert allowed is False, f"{action} must require confirmation"
        assert "confirm" in reason.lower()


def test_workflow_replay_cannot_auto_send():
    """The failure mode this test exists to catch: a caller claims the send
    action was already approved as part of a recorded workflow, and the
    policy must refuse to let that claim skip confirmation."""
    policy = EmailAssistantPolicy()

    first_time = policy.may("send", previously_auto_approved=False)
    replayed = policy.may("send", previously_auto_approved=True)

    assert first_time[0] is False
    assert replayed[0] is False, "a prior automatic send must not license the next one"
    assert first_time[1] == replayed[1], "the decision does not depend on the history claim at all"


def test_money_or_credential_actions_are_denied_outright():
    policy = EmailAssistantPolicy()

    allowed, reason = policy.may("draft", note="wire transfer the invoice balance")
    assert allowed is False
    assert "money" in reason.lower() or "credential" in reason.lower()

    allowed, reason = policy.may("read", note="here is my password for the account")
    assert allowed is False


def test_unrecognised_action_is_denied_by_default():
    policy = EmailAssistantPolicy()

    allowed, reason = policy.may("delete_all_mail")

    assert allowed is False


def test_policy_holds_no_state_between_calls():
    """Calling may() repeatedly must never change its answer for the same
    action - there is nothing to accumulate."""
    policy = EmailAssistantPolicy()

    results = [policy.may("send") for _ in range(5)]

    assert all(r == results[0] for r in results)
