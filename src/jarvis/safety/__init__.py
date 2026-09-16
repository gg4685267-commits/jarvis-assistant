"""JARVIS safety - the boundaries that hold regardless of permission level.

Everything under `jarvis.permissions` answers "should we ask the user?".
Everything here answers "is this off the table entirely?". The two are kept
apart on purpose: a guard that can be turned off by configuration is a
preference, not a guarantee, and money and credentials need a guarantee.
"""

from .financial import (
    ACTIVE_PAYMENT_PAGE_MARKERS,
    CONFIRM_PURCHASE_PHRASES,
    FINANCIAL_BLOCKED_EVENT,
    FINANCIAL_FIELD_MARKERS,
    PAYMENT_URL_MARKERS,
    PREPARATION_ALLOWED,
    ActionKind,
    FinancialAction,
    FinancialBlockedError,
    FinancialDecision,
    FinancialGuard,
    FinancialVerdict,
    action_from_tool_call,
    guard_financial_action,
    classify_action,
    looks_like_card_number,
    luhn_valid,
)
from .forms import (
    FormField,
    FormFillPlan,
    FormPolicy,
    PlannedFill,
    Sensitivity,
    classify_field,
    plan_fill,
)

__all__ = [
    "guard_financial_action",
    "ACTIVE_PAYMENT_PAGE_MARKERS",
    "CONFIRM_PURCHASE_PHRASES",
    "FINANCIAL_BLOCKED_EVENT",
    "FINANCIAL_FIELD_MARKERS",
    "PAYMENT_URL_MARKERS",
    "PREPARATION_ALLOWED",
    "ActionKind",
    "FinancialAction",
    "FinancialBlockedError",
    "FinancialDecision",
    "FinancialGuard",
    "FinancialVerdict",
    "FormField",
    "FormFillPlan",
    "FormPolicy",
    "PlannedFill",
    "Sensitivity",
    "action_from_tool_call",
    "classify_action",
    "classify_field",
    "looks_like_card_number",
    "luhn_valid",
    "plan_fill",
]
