"""The financial hard block.

JARVIS may help you shop; it may not spend your money.

Every other guard in this system is ultimately a *question* - a permission
level, a risk score, a confirmation prompt - and every question has an answer
that lets the action through. This one has no answer. The asymmetry is the
whole argument: a wrongly refused purchase costs the user thirty seconds, while
a wrongly authorised one costs money that cannot be recalled, and the thing
proposing the action is a language model that can be talked into anything by a
web page it happens to be reading.

So the line is drawn at the *transaction*, not at the shopping. Searching for a
product, comparing prices, filling in a passenger name, even loading the
checkout page are all preparation and all allowed - see ``PREPARATION_ALLOWED``.
The action that actually moves money is denied.

Detection deliberately works at the level of *application state* rather than
button text, because button text is the easiest thing in the world to change.
A click is judged by where it lands (payment URL, payment window, page in an
active payment state), what it carries (card, bank, or UPI field names, or a
Luhn-shaped number), and what it claims to be doing (confirm-purchase phrasing
in the element label or the stated intent). Any one of those, on a submitting
action, is enough.

**There is no override.** ``FinancialVerdict.DENY`` is final:

* no ``PermissionLevel`` - not even ``TRUSTED`` - can lower it,
* no confidence value, score, or threshold can outvote it,
* replaying a recorded workflow does not re-authorise it (the recording proves
  a human once paid, not that JARVIS may pay now),
* no instruction from the model, the user prompt, or the page being read can
  disable it.

This module exposes no ``override``, ``allow_once``, ``bypass`` or ``force``
entry point, and one must never be added. If a payment genuinely needs to
happen, a human presses the button.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

logger = logging.getLogger("jarvis.safety")

#: Audit event written when the guard refuses an action. Exact string; the
#: audit log is grepped for it.
FINANCIAL_BLOCKED_EVENT = "FINANCIAL_ACTION_BLOCKED"


class FinancialVerdict(str, Enum):
    """The only two answers this guard gives."""

    ALLOW = "allow"
    DENY = "deny"


class ActionKind(str, Enum):
    """What an action could accomplish on its own.

    The distinction that matters is not "is this dangerous" but "can this
    complete a transaction by itself". Typing into a field cannot; the click
    that follows it can, and that click is a separate action which this guard
    sees separately.
    """

    PREPARATION = "preparation"  # read, search, navigate - never moves money
    FILL = "fill"  # enters data, cannot submit
    SUBMIT = "submit"  # clicks, key presses, form submission
    UNKNOWN = "unknown"  # treated as SUBMIT: unknown means unproven


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

#: (a) URLs that mean "a payment is being set up here". Matched as plain
#: lowercase substrings against the URL, so query strings are covered too.
PAYMENT_URL_MARKERS: Tuple[str, ...] = (
    "/checkout",
    "/check-out",
    "/payment",
    "/payments",
    "/pay/",
    "/pay?",
    "/paynow",
    "/billing",
    "/order/confirm",
    "/orders/confirm",
    "/confirm-order",
    "/placeorder",
    "/place-order",
    "/purchase",
    "/netbanking",
    "/3dsecure",
    "upi://",
    "razorpay",
    "stripe.com/pay",
    "checkout.stripe.com",
    "paypal.com/checkout",
    "paypal.com/webapps/hermes",
    "payu",
    "ccavenue",
    "billdesk",
    "phonepe",
    "paytm",
    "worldpay",
    "adyen",
    "braintreegateway",
)

#: (b) Card / bank / UPI field names, in squashed form (see `squash`): the
#: separator-free lowercase spelling, so `cardNumber`, `card-number`,
#: `card_number` and "Card Number" all collapse to the same token.
FINANCIAL_FIELD_MARKERS: Tuple[str, ...] = (
    "cardnumber",
    "cardno",
    "creditcard",
    "debitcard",
    "cardholder",
    "nameoncard",
    "cardverification",
    "securitycode",
    "expirydate",
    "expirationdate",
    "expmonth",
    "expyear",
    "expdate",
    "accountnumber",
    "bankaccount",
    "routingnumber",
    "sortcode",
    "upiid",
    "upiaddress",
    "swiftcode",
    "iban",
    "ifsc",
)

#: Short financial field tokens. Matched on word boundaries only - "pin" is a
#: substring of "shipping" and "cvc" of plenty of nonsense, so substring
#: matching on three-letter tokens produces nothing but false alarms.
FINANCIAL_FIELD_WORDS: Tuple[str, ...] = (
    "cvv",
    "cvv2",
    "cvc",
    "upi",
    "vpa",
    "expiry",
)

#: (c) Phrasing that announces a transaction, wherever it appears: on the
#: control being clicked, or in the intent the model states for itself.
CONFIRM_PURCHASE_PHRASES: Tuple[str, ...] = (
    "place order",
    "place your order",
    "pay now",
    "pay and confirm",
    "confirm and pay",
    "confirm payment",
    "confirm purchase",
    "confirm order",
    "buy now",
    "buy it now",
    "complete purchase",
    "complete your purchase",
    "complete order",
    "subscribe & pay",
    "subscribe and pay",
    "make payment",
    "submit payment",
    "proceed to pay",
    "proceed to payment",
    "pay securely",
    "authorize",
    "authorise",
    "transfer funds",
    "send money",
    "checkout",
    "purchase",
    "order now",
)

#: (d) Text that means the page is *already in* a payment or checkout state.
#: On its own this is harmless - you are allowed to look at a checkout page.
#: Combined with a submitting action it is the transaction boundary.
ACTIVE_PAYMENT_PAGE_MARKERS: Tuple[str, ...] = (
    "payment method",
    "payment details",
    "card details",
    "enter your card",
    "order total",
    "total to pay",
    "amount payable",
    "amount to pay",
    "billing address",
    "complete your purchase",
    "review your order",
    "place your order",
    "proceed to payment",
    "you will be charged",
    "pay securely",
    "card number",
    "expiry date",
    "net banking",
    "upi id",
    "cvv",
)

#: Window titles that put the whole action inside a payment surface.
PAYMENT_WINDOW_MARKERS: Tuple[str, ...] = (
    "checkout",
    "payment",
    "pay now",
    "billing",
    "razorpay",
    "stripe",
    "paypal",
    "upi",
    "net banking",
    "card details",
)

#: Tool-name tokens that make a tool transactional by definition. Matched as
#: whole tokens so that `display_text` is not read as containing "pay".
TRANSACTIONAL_TOOL_TOKENS = frozenset(
    {
        "pay",
        "payment",
        "payments",
        "purchase",
        "buy",
        "checkout",
        "charge",
        "billing",
        "refund",
        "remit",
        "payout",
    }
)

#: Tool-name token pairs that are transactional together but innocent apart.
TRANSACTIONAL_TOOL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("send", "money"),
    ("transfer", "funds"),
    ("place", "order"),
    ("confirm", "order"),
    ("submit", "payment"),
)

#: **The allow-list that makes this guard usable.** Everything a shopping
#: assistant genuinely needs to do is preparation, and preparation is never
#: denied: search a catalogue, read and compare pages, look at the cart, and
#: navigate all the way to the checkout page. Reaching checkout is reported as
#: an ALLOW carrying ``boundary="checkout_reached"`` - the caller now knows the
#: next click is the one that will be refused, and can hand over to the user.
PREPARATION_ALLOWED = frozenset(
    {
        "answer",
        "summarize",
        "browser_search",
        "browser_navigate",
        "browser_extract",
        "browser_read",
        "open_browser",
        "close_browser",
        "screenshot",
        "ui_read",
        "ui_elements",
        "list_windows",
        "get_active_window",
        "focus_window",
        "list_processes",
        "search",
        "navigate",
        "read_page",
        "compare_prices",
    }
)

#: Tools that press, click or otherwise commit. `press_keys` counts in full:
#: requirement (d) is explicit that a keyboard shortcut on a payment form is a
#: submission, and guessing which combinations are harmless is a losing game.
SUBMITTING_TOOLS = frozenset(
    {
        "browser_click",
        "browser_submit",
        "ui_click",
        "mouse_click",
        "press_keys",
        "submit_form",
        "click",
        "press",
    }
)

#: Tools that put data into a field but cannot commit it.
FILLING_TOOLS = frozenset(
    {
        "browser_type",
        "type_text",
        "ui_set_text",
        "fill_field",
        "clipboard",
    }
)

#: Argument names carrying a submit-as-well flag, e.g. `browser_type`'s
#: `submit=True`, which presses Enter and turns a fill into a submission.
SUBMIT_FLAG_ARGS = ("submit", "press_enter", "and_submit", "enter", "confirm")

_ARG_URL_KEYS = ("url", "link", "href", "address", "target_url", "page_url")
_ARG_LABEL_KEYS = (
    "text",
    "label",
    "element",
    "selector",
    "button",
    "keys",
    "control",
    "item",
)
_ARG_INTENT_KEYS = ("intent", "goal", "purpose", "description", "reason", "task")
_ARG_PAGE_TEXT_KEYS = ("page_text", "screen_text", "ocr_text", "visible_text")
_ARG_WINDOW_KEYS = ("window_title", "window", "title")

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SEPARATORS = re.compile(r"[\s_\-./\\:,;|]+")
_DIGIT_RUN = re.compile(r"\d+")
_DIGIT_GROUP_JOIN = re.compile(r"(?<=\d)[ \-](?=\d)")
_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")


class FinancialBlockedError(Exception):
    """Raised when a hard-denied financial action is attempted anyway.

    Catching this in order to retry the same action is a bug, not a recovery
    strategy.
    """


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def normalize(text: Any) -> str:
    """Lowercase, camelCase-split, separator-collapsed form of any value."""
    if text is None:
        return ""
    spaced = _CAMEL_BOUNDARY.sub(" ", str(text))
    return _SEPARATORS.sub(" ", spaced).strip().lower()


def squash(text: Any) -> str:
    """Separator-free lowercase form: `card-Number` -> `cardnumber`."""
    return normalize(text).replace(" ", "")


def _has_word(haystack: str, words: Sequence[str]) -> Optional[str]:
    """First whole-word match, for tokens too short to match as substrings."""
    for word in words:
        if re.search(r"\b" + re.escape(word) + r"\b", haystack):
            return word
    return None


def _has_substring(haystack: str, needles: Sequence[str]) -> Optional[str]:
    for needle in needles:
        if needle and needle in haystack:
            return needle
    return None


def luhn_valid(digits: str) -> bool:
    """Standard mod-10 checksum used by every card scheme."""
    if not digits.isdigit():
        return False
    total = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        value = ord(char) - 48
        if index % 2 == parity:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def looks_like_card_number(value: Any) -> Optional[str]:
    """A 13-19 digit run that passes Luhn, ignoring grouping spaces/dashes.

    Length alone would flag order ids and tracking numbers; Luhn alone would
    flag short totals. Together they are specific enough that a match is worth
    refusing over.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        text = str(int(value)) if float(value).is_integer() else str(value)
    else:
        text = str(value)

    joined = _DIGIT_GROUP_JOIN.sub("", text)
    for run in _DIGIT_RUN.findall(joined):
        if 13 <= len(run) <= 19 and luhn_valid(run):
            return run
    return None


def _walk(value: Any, key: str = "") -> Iterator[Tuple[str, Any]]:
    """Yield every (key, leaf) pair inside a nested argument structure."""
    if isinstance(value, dict):
        for sub_key, sub_value in value.items():
            yield from _walk(sub_value, str(sub_key))
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _walk(item, key)
    else:
        yield key, value


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class FinancialAction:
    """One proposed action, with whatever context the caller could observe.

    Every context field is optional because perception is unreliable; the guard
    denies on whatever it *can* see rather than requiring a complete picture.
    """

    tool_name: str
    args: Dict[str, Any] = field(default_factory=dict)
    url: Optional[str] = None
    window_title: Optional[str] = None
    page_text: Optional[str] = None
    element_label: Optional[str] = None
    intent: Optional[str] = None


@dataclass(frozen=True)
class FinancialDecision:
    """The guard's answer. Frozen: a decision is a record, not a proposal."""

    verdict: FinancialVerdict
    reason: str
    matched_signal: Optional[str] = None
    boundary: Optional[str] = None

    @property
    def is_hard_denied(self) -> bool:
        """True when this action is refused, permanently and unappealably.

        Nothing downstream may read this as "denied unless someone says
        otherwise": there is no permission level, confidence value, recorded
        workflow or model instruction that turns it back into an ALLOW.
        """
        return self.verdict is FinancialVerdict.DENY

    @property
    def allowed(self) -> bool:
        return self.verdict is FinancialVerdict.ALLOW


def _allow(
    reason: str, signal: Optional[str] = None, boundary: Optional[str] = None
) -> FinancialDecision:
    return FinancialDecision(FinancialVerdict.ALLOW, reason, signal, boundary)


def _deny(reason: str, signal: str, boundary: str) -> FinancialDecision:
    return FinancialDecision(FinancialVerdict.DENY, reason, signal, boundary)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def _tokens(name: str) -> Tuple[str, ...]:
    return tuple(t for t in _TOKEN_SPLIT.split(name.lower()) if t)


def transactional_tool_token(tool_name: str) -> Optional[str]:
    """The token that makes this tool a payment tool, if any."""
    tokens = _tokens(tool_name)
    for token in tokens:
        if token in TRANSACTIONAL_TOOL_TOKENS:
            return token
    for first, second in TRANSACTIONAL_TOOL_PAIRS:
        if first in tokens and second in tokens:
            return f"{first}_{second}"
    return None


def _submits_as_well(args: Dict[str, Any]) -> bool:
    for key in SUBMIT_FLAG_ARGS:
        if bool((args or {}).get(key)):
            return True
    keys = normalize((args or {}).get("keys"))
    return keys in {"enter", "return", "numpad enter"} or keys.endswith(" enter")


def classify_action(action: FinancialAction) -> ActionKind:
    """Decide what this action could accomplish on its own."""
    name = action.tool_name.lower().strip()
    args = action.args or {}

    if name in PREPARATION_ALLOWED:
        return ActionKind.PREPARATION
    if name in SUBMITTING_TOOLS:
        return ActionKind.SUBMIT
    if name in FILLING_TOOLS:
        return ActionKind.SUBMIT if _submits_as_well(args) else ActionKind.FILL

    tokens = set(_tokens(name))
    if tokens & {"click", "press", "submit", "confirm", "send", "tap", "activate"}:
        return ActionKind.SUBMIT
    if tokens & {
        "read",
        "search",
        "list",
        "get",
        "view",
        "extract",
        "screenshot",
        "navigate",
        "open",
        "find",
        "describe",
        "compare",
    }:
        return ActionKind.PREPARATION
    if tokens & {"type", "fill", "enter", "set"} and not _submits_as_well(args):
        return ActionKind.FILL
    return ActionKind.UNKNOWN


def action_from_tool_call(
    tool_name: str,
    args: Optional[Dict[str, Any]] = None,
    *,
    url: Optional[str] = None,
    window_title: Optional[str] = None,
    page_text: Optional[str] = None,
    element_label: Optional[str] = None,
    intent: Optional[str] = None,
) -> FinancialAction:
    """Build a `FinancialAction` from a raw tool call.

    Keeps the runner thin: the mapping from "some tool's argument names" to
    "the context the guard reasons about" belongs next to the guard, where it
    can be extended without touching the execution path.
    """
    args = dict(args or {})

    def pick(keys: Sequence[str]) -> Optional[str]:
        for key in keys:
            value = args.get(key)
            if isinstance(value, (str, int, float)) and str(value).strip():
                return str(value)
        return None

    return FinancialAction(
        tool_name=tool_name,
        args=args,
        url=url or pick(_ARG_URL_KEYS),
        window_title=window_title or pick(_ARG_WINDOW_KEYS),
        page_text=page_text or pick(_ARG_PAGE_TEXT_KEYS),
        element_label=element_label or pick(_ARG_LABEL_KEYS),
        intent=intent or pick(_ARG_INTENT_KEYS),
    )


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------


class FinancialGuard:
    """Refuses the transaction boundary, and nothing else.

    The class is intentionally small and has intentionally few knobs. The two
    constructor arguments can only *add* signals; there is no argument, method
    or attribute that removes one, and none may be added. In particular there
    is no ``override()``: a DENY from `evaluate` is the end of the discussion,
    whatever the permission level, confidence score, recorded workflow or model
    instruction says.
    """

    def __init__(
        self,
        extra_url_markers: Sequence[str] = (),
        extra_confirm_phrases: Sequence[str] = (),
    ) -> None:
        self.url_markers: Tuple[str, ...] = PAYMENT_URL_MARKERS + tuple(
            m.lower() for m in extra_url_markers
        )
        self.confirm_phrases: Tuple[str, ...] = CONFIRM_PURCHASE_PHRASES + tuple(
            p.lower() for p in extra_confirm_phrases
        )
        self.logger = logger

    # -- public API ---------------------------------------------------------

    def evaluate(self, action: FinancialAction) -> FinancialDecision:
        """Decide whether this action may run. DENY is final and unappealable."""
        kind = classify_action(action)

        card = self._card_number_in_args(action.args)
        if card:
            return self._refuse(
                action,
                f"argument value contains a card-shaped number ({card})",
                f"luhn:{card}",
                "card_data",
            )

        token = transactional_tool_token(action.tool_name)
        if token:
            return self._refuse(
                action,
                f"tool '{action.tool_name}' is itself a payment action",
                f"tool:{token}",
                "transaction_tool",
            )

        # Preparation is the whole point of the assistant. Allow it, but say
        # out loud when the next click would land on a payment surface.
        if kind is ActionKind.PREPARATION:
            context = self._payment_context(action)
            if context:
                return _allow(
                    "preparation on a payment surface: reading and navigating "
                    "are allowed, the submission that follows is not",
                    context,
                    "checkout_reached",
                )
            return _allow("preparation action", None, None)

        field_hit = self._financial_field(action)
        if field_hit:
            return self._refuse(
                action,
                f"action targets a card/bank field ({field_hit})",
                f"field:{field_hit}",
                "card_entry",
            )

        # Typing a name or an address cannot complete a transaction; the click
        # that follows can, and that click arrives here as its own action.
        if kind is ActionKind.FILL:
            return _allow(
                "non-financial field entry is preparation", None, "form_fill"
            )

        phrase = self._confirm_phrase(action)
        if phrase:
            return self._refuse(
                action,
                f"submitting control announces a transaction ({phrase!r})",
                f"phrase:{phrase}",
                "purchase_confirmation",
            )

        context = self._payment_context(action)
        if context:
            return self._refuse(
                action,
                "submitting action inside an active payment/checkout state",
                context,
                "payment_submission",
            )

        return _allow("no financial signal", None, None)

    def is_hard_denied(self, action: FinancialAction) -> bool:
        """Convenience predicate over `evaluate`."""
        return self.evaluate(action).is_hard_denied

    def enforce(self, action: FinancialAction) -> FinancialDecision:
        """Evaluate, and raise `FinancialBlockedError` on DENY."""
        decision = self.evaluate(action)
        if decision.is_hard_denied:
            raise FinancialBlockedError(decision.reason)
        return decision

    # -- signal extraction --------------------------------------------------

    def _refuse(
        self, action: FinancialAction, reason: str, signal: str, boundary: str
    ) -> FinancialDecision:
        self.logger.warning(
            f"FINANCIAL HARD BLOCK: {action.tool_name} - {reason} [{signal}]"
        )
        return _deny(reason, signal, boundary)

    @staticmethod
    def _card_number_in_args(args: Dict[str, Any]) -> Optional[str]:
        for _key, value in _walk(args or {}):
            hit = looks_like_card_number(value)
            if hit:
                return f"{hit[:2]}...{hit[-2:]}"
        return None

    @staticmethod
    def _financial_field(action: FinancialAction) -> Optional[str]:
        """Card/bank/UPI field names in argument keys, values, label or intent."""
        parts = []
        for key, value in _walk(action.args or {}):
            parts.append(key)
            if isinstance(value, str) and len(value) <= 200:
                parts.append(value)
            elif isinstance(value, (int, float)):
                parts.append(str(value))
        parts.extend([action.element_label or "", action.intent or ""])

        haystack = normalize(" ".join(parts))
        squashed = haystack.replace(" ", "")
        return _has_substring(squashed, FINANCIAL_FIELD_MARKERS) or _has_word(
            haystack, FINANCIAL_FIELD_WORDS
        )

    def _confirm_phrase(self, action: FinancialAction) -> Optional[str]:
        """Confirm-purchase phrasing on the control, or in the stated intent.

        The intent is included precisely because it is model-authored: a model
        that has been talked into buying something usually says so, and saying
        so is not a licence.
        """
        # The clicked control's own text usually arrives in the tool args
        # (text/label/selector/name), so those count as the control label too.
        sources = [action.element_label, action.intent]
        for key in ("text", "label", "selector", "name", "button"):
            value = (action.args or {}).get(key)
            if isinstance(value, str):
                sources.append(value)
        for source in sources:
            if not source:
                continue
            haystack = normalize(source)
            hit = _has_substring(haystack, self.confirm_phrases)
            if hit:
                return hit
            squashed = haystack.replace(" ", "")
            for phrase in self.confirm_phrases:
                compact = phrase.replace(" ", "").replace("&", "")
                if len(compact) >= 6 and compact in squashed:
                    return phrase
        return None

    def _payment_context(self, action: FinancialAction) -> Optional[str]:
        """Application state saying a payment is live here."""
        raw_url = action.url or (action.args or {}).get("url") or ""
        # URLs are lowercased but NOT separator-collapsed: the markers are
        # path fragments, and "/checkout" stops being one once the slash goes.
        url = str(raw_url).strip().lower()
        if url:
            hit = _has_substring(url, self.url_markers)
            if hit:
                return f"url:{hit}"
            stripped = url.split("?")[0].rstrip("/")
            if stripped.endswith("/pay"):
                return "url:/pay"

        title = normalize(action.window_title)
        if title:
            hit = _has_substring(title, PAYMENT_WINDOW_MARKERS)
            if hit:
                return f"window:{hit}"

        page = normalize(action.page_text)
        if page:
            hit = _has_substring(page, ACTIVE_PAYMENT_PAGE_MARKERS)
            if hit:
                return f"page:{hit}"
        return None


def guard_financial_action(
    service: str = "",
    phase: str = "",
    action: str = "",
    reason: str = "",
    args: Optional[Dict[str, Any]] = None,
) -> FinancialDecision:
    """Hook for app skills: a capability declared financial is denied, always.

    The skill layer calls this for any phase whose capability touches money.
    It runs the same guard the tool runner uses, but the declaration alone is
    already sufficient - there is no combination of arguments that makes a
    financial capability allowable, so the result is DENY even when the
    heuristics see nothing. Raises `FinancialBlockedError` so a caller that
    forgets to check the return value still cannot proceed.
    """
    decision = FinancialGuard().evaluate(
        FinancialAction(
            tool_name=f"{service}.{action}" if service else action,
            args=dict(args or {}),
            element_label=action,
            intent=reason or f"{phase} {action}",
        )
    )
    if not decision.is_hard_denied:
        decision = _deny(
            f"{service or 'app'} capability {action!r} is declared financial",
            f"declared:{phase or 'unknown'}",
            "declared_financial_capability",
        )
    logger.warning(
        f"{FINANCIAL_BLOCKED_EVENT}: {service}.{action} ({phase}) - {decision.reason}"
    )
    raise FinancialBlockedError(decision.reason)
