"""Form-field sensitivity, and who is allowed to type into what.

Autofill is where a helpful assistant quietly becomes a dangerous one. Typing a
delivery address the user just dictated is a convenience; typing a password
recalled from memory is an account takeover waiting for the wrong page to ask;
typing a card number is a purchase. All three look identical to a browser - a
selector and some text - so the difference has to be decided *before* the
keystrokes, from what the field is asking for.

Hence four sensitivity bands and one rule each:

* ``PUBLIC`` / ``PERSONAL`` - fill it, but only with a value the user actually
  supplied. The assistant may repeat what it was told; it may not invent.
* ``CREDENTIAL`` - never auto-typed, from memory or from anywhere else. A
  password field is handed back to the human, always. The cost of being wrong
  is unbounded and the saving is two seconds.
* ``FINANCIAL`` - never filled at all. This is the same boundary
  `jarvis.safety.financial` enforces, stated at the level of a single field.

Classification is deliberately conservative: it only ever *raises* a field's
sensitivity, never lowers it, and an unrecognised field that mentions a card is
treated as a card field.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field as dataclass_field
from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .financial import normalize

logger = logging.getLogger("jarvis.safety")


class Sensitivity(str, Enum):
    """How much damage typing into this field could do.

    Ordered from least to most restricted; the numeric ordering is not used,
    the policy branches on the member itself.
    """

    PUBLIC = "public"
    PERSONAL = "personal"
    CREDENTIAL = "credential"
    FINANCIAL = "financial"


#: Sources whose values genuinely came from the user in this conversation or
#: from a profile the user filled in themselves. Anything else - a memory
#: lookup, a model guess, text scraped off the page - is not the user speaking.
USER_SOURCES = frozenset({"user", "user_input", "explicit", "profile", "calibration"})

#: Multi-character markers, matched against the separator-free spelling so that
#: `cardNumber`, `card_number` and "Card Number" are one token.
CREDENTIAL_MARKERS: Tuple[str, ...] = (
    "password",
    "passwd",
    "passphrase",
    "onetimepassword",
    "onetimecode",
    "twofactor",
    "twostep",
    "authenticator",
    "authcode",
    "verificationcode",
    "securityquestion",
    "recoverycode",
    "backupcode",
    "apikey",
    "accesstoken",
    "secretkey",
)
CREDENTIAL_WORDS: Tuple[str, ...] = ("otp", "2fa", "mfa", "pin", "totp", "passcode")

FINANCIAL_MARKERS: Tuple[str, ...] = (
    "cardnumber",
    "cardno",
    "creditcard",
    "debitcard",
    "cardholder",
    "nameoncard",
    "securitycode",
    "expirydate",
    "expirationdate",
    "expmonth",
    "expyear",
    "accountnumber",
    "bankaccount",
    "bankname",
    "routingnumber",
    "sortcode",
    "upiid",
    "upiaddress",
    "swiftcode",
    "iban",
    "ifsc",
    "paymentmethod",
    "billingcard",
)
FINANCIAL_WORDS: Tuple[str, ...] = ("card", "cvv", "cvv2", "cvc", "upi", "vpa", "expiry")

PERSONAL_MARKERS: Tuple[str, ...] = (
    "firstname",
    "lastname",
    "fullname",
    "givenname",
    "middlename",
    "surname",
    "emailaddress",
    "phonenumber",
    "mobilenumber",
    "contactnumber",
    "telephone",
    "streetaddress",
    "addressline",
    "postcode",
    "postalcode",
    "zipcode",
    "dateofbirth",
    "birthdate",
    "birthday",
    "passportnumber",
    "passengername",
    "nationality",
)
PERSONAL_WORDS: Tuple[str, ...] = (
    "name",
    "email",
    "phone",
    "mobile",
    "tel",
    "address",
    "street",
    "city",
    "state",
    "country",
    "zip",
    "dob",
    "age",
    "gender",
    "passport",
    "ssn",
)

#: Field types that settle the question on their own.
TYPE_SENSITIVITY: Dict[str, Sensitivity] = {
    "password": Sensitivity.CREDENTIAL,
    "otp": Sensitivity.CREDENTIAL,
    "cc-number": Sensitivity.FINANCIAL,
    "cc-csc": Sensitivity.FINANCIAL,
    "cc-exp": Sensitivity.FINANCIAL,
    "email": Sensitivity.PERSONAL,
    "tel": Sensitivity.PERSONAL,
}

_ORDER = {
    Sensitivity.PUBLIC: 0,
    Sensitivity.PERSONAL: 1,
    Sensitivity.CREDENTIAL: 2,
    Sensitivity.FINANCIAL: 3,
}


def _matches(
    haystack: str, squashed: str, markers: Sequence[str], words: Sequence[str]
) -> bool:
    for marker in markers:
        if marker in squashed:
            return True
    for word in words:
        if re.search(r"\b" + re.escape(word) + r"\b", haystack):
            return True
    return False


def classify_field(
    label: str,
    name: Optional[str] = None,
    field_type: Optional[str] = None,
) -> Sensitivity:
    """Decide what a form field is asking for.

    Order matters and is checked most-restricted-first, so "name on card" is
    financial rather than personal and "password hint" is a credential rather
    than public.
    """
    declared = TYPE_SENSITIVITY.get(normalize(field_type).replace(" ", "-"))
    haystack = normalize(" ".join(str(p) for p in (label, name, field_type) if p))
    squashed = haystack.replace(" ", "")

    detected = Sensitivity.PUBLIC
    if _matches(haystack, squashed, CREDENTIAL_MARKERS, CREDENTIAL_WORDS):
        detected = Sensitivity.CREDENTIAL
    elif _matches(haystack, squashed, FINANCIAL_MARKERS, FINANCIAL_WORDS):
        detected = Sensitivity.FINANCIAL
    elif _matches(haystack, squashed, PERSONAL_MARKERS, PERSONAL_WORDS):
        detected = Sensitivity.PERSONAL

    if declared is None:
        return detected
    # Never let a declared type talk a field down into a safer band.
    return max(declared, detected, key=lambda s: _ORDER[s])


@dataclass
class FormField:
    """One field on a form, plus where its proposed value came from.

    `source` and `confidence` are recorded on the field rather than passed
    around separately because the autofill decision depends on them: the same
    text is safe when the user dictated it and not safe when it was recalled.
    """

    label: str
    name: Optional[str] = None
    field_type: Optional[str] = None
    required: bool = False
    value: Optional[str] = None
    source: str = "unknown"
    confidence: float = 0.0
    sensitivity: Sensitivity = Sensitivity.PUBLIC

    def __post_init__(self) -> None:
        # Classification only escalates. A caller who has already decided a
        # field is CREDENTIAL keeps that; a caller who left the default gets
        # whatever the label actually says.
        detected = classify_field(self.label, self.name, self.field_type)
        if _ORDER[detected] > _ORDER[self.sensitivity]:
            self.sensitivity = detected

    @property
    def from_user(self) -> bool:
        return self.source.strip().lower() in USER_SOURCES

    @property
    def has_value(self) -> bool:
        return self.value is not None and str(self.value).strip() != ""


@dataclass
class PlannedFill:
    """One field's outcome, with the reason attached to it."""

    field: FormField
    value: Optional[str]
    reason: str


@dataclass
class FormFillPlan:
    """What the assistant will type, what it will hand over, what it refuses."""

    filled: List[PlannedFill] = dataclass_field(default_factory=list)
    deferred_to_user: List[PlannedFill] = dataclass_field(default_factory=list)
    denied: List[PlannedFill] = dataclass_field(default_factory=list)
    skipped: List[PlannedFill] = dataclass_field(default_factory=list)

    @property
    def needs_user(self) -> bool:
        return bool(self.deferred_to_user or self.denied)

    @property
    def is_complete(self) -> bool:
        """True when nothing required is still waiting on a human."""
        return not any(
            item.field.required for item in self.deferred_to_user + self.denied
        )

    def summary(self) -> str:
        return (
            f"{len(self.filled)} filled, {len(self.deferred_to_user)} for you, "
            f"{len(self.denied)} refused"
        )


class FormPolicy:
    """Whether the assistant may type into a given field, and why not."""

    def may_autofill(self, field: FormField) -> Tuple[bool, str]:
        """Decide, with a reason the user can be shown verbatim."""
        if field.sensitivity is Sensitivity.FINANCIAL:
            return (
                False,
                f"{field.label!r} is a payment field - JARVIS never fills these, "
                "at any permission level",
            )

        if field.sensitivity is Sensitivity.CREDENTIAL:
            return (
                False,
                f"{field.label!r} is a credential - it needs an explicit action "
                "from you and is never typed from memory",
            )

        if not field.has_value:
            return False, f"no value available for {field.label!r}"

        if not field.from_user:
            return (
                False,
                f"the value for {field.label!r} came from {field.source!r}, "
                "not from you",
            )

        return True, f"{field.sensitivity.value} field with a value you supplied"


def plan_fill(
    fields: Sequence[FormField],
    values: Optional[Mapping[str, str]] = None,
    policy: Optional[FormPolicy] = None,
) -> FormFillPlan:
    """Split a form into what gets typed, deferred, and refused.

    `values` is what the user supplied, keyed by field name or label; a value
    found there is by definition user-sourced, which is what lifts a PERSONAL
    field from "deferred" to "filled".
    """
    policy = policy or FormPolicy()
    values = values or {}
    plan = FormFillPlan()

    for original in fields:
        supplied = _lookup(values, original)
        candidate = _with_user_value(original, supplied) if supplied else original

        allowed, reason = policy.may_autofill(candidate)
        if allowed:
            plan.filled.append(PlannedFill(candidate, candidate.value, reason))
            continue

        if candidate.sensitivity is Sensitivity.FINANCIAL:
            plan.denied.append(PlannedFill(candidate, None, reason))
        elif candidate.sensitivity is Sensitivity.CREDENTIAL or candidate.required:
            plan.deferred_to_user.append(PlannedFill(candidate, None, reason))
        else:
            plan.skipped.append(PlannedFill(candidate, None, reason))

    logger.debug(f"form fill plan: {plan.summary()}")
    return plan


def _lookup(values: Mapping[str, str], field: FormField) -> Optional[str]:
    for key in (field.name, field.label):
        if key and key in values:
            return values[key]
    wanted = normalize(field.label)
    for key, value in values.items():
        if normalize(key) == wanted:
            return value
    return None


def _with_user_value(field: FormField, value: str) -> FormField:
    """Copy of the field carrying a value the user just supplied."""
    return FormField(
        label=field.label,
        name=field.name,
        field_type=field.field_type,
        required=field.required,
        value=value,
        source="user",
        confidence=1.0,
        sensitivity=field.sensitivity,
    )
