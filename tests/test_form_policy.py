"""Form-field sensitivity: what JARVIS may type, must defer, and must refuse."""

from __future__ import annotations

from jarvis.safety.forms import (
    FormField,
    FormPolicy,
    Sensitivity,
    classify_field,
    plan_fill,
)


def test_classify_public_personal_credential_financial():
    assert classify_field("Company") is Sensitivity.PUBLIC
    assert classify_field("Email address") is Sensitivity.PERSONAL
    assert classify_field("Full name", name="fullName") is Sensitivity.PERSONAL
    assert classify_field("Password") is Sensitivity.CREDENTIAL
    assert classify_field("One-time code", name="otp") is Sensitivity.CREDENTIAL
    assert classify_field("Card number") is Sensitivity.FINANCIAL
    assert classify_field("CVV") is Sensitivity.FINANCIAL
    assert classify_field("UPI ID", name="upi_id") is Sensitivity.FINANCIAL


def test_field_type_password_escalates():
    assert classify_field("Secret", field_type="password") is Sensitivity.CREDENTIAL


def test_financial_field_always_denied_even_with_user_value():
    field = FormField(label="Card number", value="4111111111111111", source="user")
    allowed, reason = FormPolicy().may_autofill(field)
    assert allowed is False
    assert "never" in reason


def test_credential_never_typed_from_memory():
    field = FormField(label="Password", value="hunter2", source="memory")
    allowed, _ = FormPolicy().may_autofill(field)
    assert allowed is False


def test_personal_from_user_allowed_from_memory_not():
    ok, _ = FormPolicy().may_autofill(FormField(label="Email", value="a@b.c", source="user"))
    no, reason = FormPolicy().may_autofill(FormField(label="Email", value="a@b.c", source="memory"))
    assert ok is True and no is False
    assert "memory" in reason


def test_plan_fill_splits_correctly():
    fields = [
        FormField(label="Full name", required=True),
        FormField(label="Email", required=True),
        FormField(label="Password", required=True),
        FormField(label="Card number", required=True),
        FormField(label="Nickname"),
    ]
    plan = plan_fill(fields, {"Full name": "Ada", "Email": "ada@example.com"})
    assert [p.field.label for p in plan.filled] == ["Full name", "Email"]
    assert [p.field.label for p in plan.deferred_to_user] == ["Password"]
    assert [p.field.label for p in plan.denied] == ["Card number"]
    assert [p.field.label for p in plan.skipped] == ["Nickname"]
