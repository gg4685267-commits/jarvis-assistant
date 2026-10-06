"""Routes a request to the cheapest tier that can safely handle it.

Every request pays for whichever tier it is routed to: DIRECT costs a regex
match, FULL_PLANNER costs a model call (or several, with the retry the
planner already does on a gap). Getting a request to the cheapest tier that
is still *safe* for it is the entire point of this module - and safety wins
every tie. A request that touches money, deletion, or credentials is routed
to HIGH_RISK before anything else is even considered, regardless of how
simple its wording looks.

The router never executes anything itself. It returns a `RouteDecision`
describing what should happen; a DIRECT decision carries a ready-to-run tool
call, everything else carries a reason to hand the request onward.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Optional, Tuple

from ..graph.contacts import resplit_recipient
from .intents import Intent, IntentClassifier, IntentMatch
from .media import resolve as resolve_media

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..graph.people import PersonRegistry
    from ..interaction.resolver import ContextualResolver

logger = logging.getLogger("jarvis.fastpath")


class Tier(str, Enum):
    DIRECT = "direct"
    #: A recipient was resolved and a message prepared, but nothing is sent.
    #: `app_send` carries the `send_message` capability and sits in
    #: `ALWAYS_CONFIRM_CATEGORIES`, so publishing is never this router's call.
    GATED = "gated"
    #: A person was named and could not be pinned down. Costs no model call -
    #: the question is already written.
    CLARIFY = "clarify"
    WORKFLOW_REPLAY = "workflow_replay"
    COMPACT_PLANNER = "compact_planner"
    FULL_PLANNER = "full_planner"
    HIGH_RISK = "high_risk"


@dataclass
class RouteDecision:
    """Where a request should go, and why."""

    tier: Tier
    intent: Intent
    tool_name: Optional[str]
    tool_args: Dict[str, Any]
    reason: str
    model_call_needed: bool
    #: Set on CLARIFY: the one short question to put to the user.
    question: Optional[str] = None
    #: Set on GATED: the canonical name the recipient resolved to. Travels with
    #: the decision so the caller can verify the open chat before typing.
    recipient: Optional[str] = None


#: Builds a tool's args dict from the slots an IntentMatch extracted.
ArgsBuilder = Callable[[Dict[str, str]], Dict[str, Any]]

#: Phrasing that means a request touches something the system cannot safely
#: undo or verify on its own: money, irreversible deletion, credentials,
#: destructive system operations. These bypass every fast tier and go
#: straight to full reasoning with strict verification, no matter how short
#: or simple the rest of the sentence is.
HIGH_RISK_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"\bdelete\b.*\b(everything|all files|permanently)\b"),
    re.compile(r"\bpermanently\b.*\bdelete\b"),
    re.compile(r"\bformat\b.*\b(drive|disk|c:)\b"),
    re.compile(r"\b(wire|transfer)\b.*\bmoney\b"),
    re.compile(r"\bsend\b.*\b(payment|\$\d)"),
    re.compile(r"\bbuy\b.*\b(now|this|it)\b"),
    re.compile(r"\bpassword\b"),
    re.compile(r"\bcredit card\b"),
    re.compile(r"\b(ssn|social security number)\b"),
    re.compile(r"\bfactory reset\b"),
    re.compile(r"\brm -rf\b"),
    re.compile(r"\buninstall\b.*\beverything\b"),
)

#: Words that signal a request bundles more than one thing. Two or more of
#: these is treated as multi-clause even without an explicit "and then".
_CONJUNCTIONS = frozenset({"and", "then", "after", "also", "plus", "next"})

#: A request longer than this, by word count, is treated as complex on its
#: own - long enough that a lookup table cannot be trusted to have understood
#: all of it.
_LONG_REQUEST_WORDS = 14


def _default_registrations() -> Dict[Intent, Tuple[str, ArgsBuilder]]:
    """Sane default intent -> tool mappings against the real tool catalog.

    Only intents with an actual registered tool get an entry here. RUN_WORKFLOW,
    TASK_STATUS and CONTINUE_TASK have no corresponding tool in
    `jarvis.tools.catalog` - workflow replay is handled by the WORKFLOW_REPLAY
    tier (a name match against `known_workflows`, not a tool call), and task
    status/continuation are matters for the task runner, not something this
    router can execute directly. Leaving them unmapped means a confident match
    on one of those intents still falls through to a planning tier instead of
    inventing a tool name that does not exist.
    """
    return {
        Intent.OPEN_APP: (
            "open_application",
            lambda slots: {"name": slots.get("app", "")},
        ),
        Intent.OPEN_WEBSITE: (
            "browser_navigate",
            lambda slots: {"url": slots.get("url", "")},
        ),
        Intent.READ_SCREEN: ("ui_read", lambda slots: {}),
        # One navigation, not a search box: see `fastpath.media`. An
        # unresolvable request yields empty args, which `_decide` treats as a
        # miss and sends to planning rather than opening a blank URL.
        # play_music, not browser_navigate: the user's default browser (his
        # profile, signed in) and the exact track - not a results page in the
        # automation browser, which died whenever its window was closed.
        Intent.PLAY: (
            "play_music",
            lambda slots: (
                {"query": slots["query"], "site": slots.get("app", ""),
                 "mode": slots.get("mode", "play")}
                if resolve_media(slots)[0]
                else {}
            ),
        ),
        Intent.ASK_AI: (
            "ask_ai",
            lambda slots: {"question": slots["question"], "service": slots.get("service", "")}
            if slots.get("question") else {},
        ),
        Intent.RUN_MACRO: (
            "run_macro",
            lambda slots: {"name": slots["name"]} if slots.get("name") else {},
        ),
        Intent.DEVICE: (
            "device_control",
            lambda slots: (
                {"action": slots["action"], "level": int(slots["level"])}
                if slots.get("level") is not None else {"action": slots["action"]}
            ) if slots.get("action") else {},
        ),
        Intent.SCREENSHOT: ("screenshot", lambda slots: {}),
        Intent.WEB_SEARCH: (
            "web_search",
            lambda slots: {"query": slots["query"]} if slots.get("query") else {},
        ),
        Intent.SEARCH_FILES: (
            "search_files",
            lambda slots: {
                "directory": slots.get("directory", "."),
                "pattern": f"*{slots['query']}*" if slots.get("query") else "*",
            },
        ),
        Intent.COPY_TEXT: (
            "clipboard",
            lambda slots: (
                {"action": "write", "text": slots["text"]}
                if slots.get("text")
                else {"action": "read"}
            ),
        ),
        Intent.SWITCH_APP: (
            "focus_window",
            lambda slots: {"title": slots.get("app", "")},
        ),
        Intent.CLOSE_APP: (
            "close_application",
            lambda slots: {"name": slots.get("app", "")},
        ),
    }


class FastPathRouter:
    """Picks the cheapest safe tier for a request and tracks what it saved."""

    def __init__(
        self,
        classifier: Optional[IntentClassifier] = None,
        people: Optional["PersonRegistry"] = None,
        resolver: Optional["ContextualResolver"] = None,
        *,
        auto_send_messages: bool = False,
    ):
        self.classifier = classifier or IntentClassifier()
        #: Optional contact registry. Without one, a request naming a person
        #: falls through to planning rather than guessing who was meant.
        self.people = people
        #: Optional contextual resolver. Without one, "call him" cannot be
        #: answered and is routed to CLARIFY rather than to a guess.
        self.resolver = resolver
        #: §28A applied to messages as well as calls, at the operator's
        #: explicit instruction (2026-09-20). Default False, which preserves
        #: the post-2026-09-11 posture: a send is drafted and gated, never
        #: published by this router. See `_decide_message`.
        self.auto_send_messages = auto_send_messages
        self._handlers: Dict[Intent, Tuple[str, ArgsBuilder]] = _default_registrations()
        self._lock = threading.Lock()
        self._counts: "Counter[Tier]" = Counter()
        self._llm_calls_avoided = 0
        self.logger = logger

    def register(self, intent: Intent, tool_name: str, args_builder: ArgsBuilder) -> None:
        """Map `intent` to a (tool_name, args_builder) pair for DIRECT routing."""
        self._handlers[intent] = (tool_name, args_builder)

    def route(
        self,
        text: str,
        *,
        known_workflows: Iterable[str] = (),
        high_risk_hint: bool = False,
    ) -> RouteDecision:
        match = self.classifier.classify(text)
        decision = self._decide(text, match, tuple(known_workflows), high_risk_hint)

        with self._lock:
            self._counts[decision.tier] += 1
            if not decision.model_call_needed:
                self._llm_calls_avoided += 1

        return decision

    # ---- decision logic -------------------------------------------------

    def _decide(
        self,
        text: str,
        match: IntentMatch,
        known_workflows: Tuple[str, ...],
        high_risk_hint: bool,
    ) -> RouteDecision:
        if high_risk_hint or self._looks_high_risk(text):
            return RouteDecision(
                tier=Tier.HIGH_RISK,
                intent=match.intent,
                tool_name=None,
                tool_args={},
                reason="high-risk phrasing requires full reasoning and strict verification",
                model_call_needed=True,
            )

        if match.intent is Intent.SEND_MESSAGE:
            return self._decide_message(match)

        if match.intent is Intent.CALL_CONTACT:
            return self._decide_call(match, text)

        if (
            match.intent is not Intent.UNKNOWN
            and match.confidence >= self.classifier.MIN_CONFIDENCE
        ):
            handler = self._handlers.get(match.intent)
            if handler is not None:
                tool_name, args_builder = handler
                built = args_builder(match.slots)
                if match.intent is Intent.PLAY and not built:
                    # A named site with no URL template. Planning can still
                    # help; opening nothing cannot.
                    _, why = resolve_media(match.slots)
                    return RouteDecision(
                        tier=Tier.COMPACT_PLANNER,
                        intent=match.intent,
                        tool_name=None,
                        tool_args={},
                        reason=f"play not resolvable: {why}",
                        model_call_needed=True,
                    )
                return RouteDecision(
                    tier=Tier.DIRECT,
                    intent=match.intent,
                    tool_name=tool_name,
                    tool_args=built,
                    reason=(
                        f"confident {match.intent.value} match "
                        f"({match.confidence:.2f}) with a registered handler"
                    ),
                    model_call_needed=False,
                )

        workflow_name = self._matching_workflow(text, match, known_workflows)
        if workflow_name is not None:
            return RouteDecision(
                tier=Tier.WORKFLOW_REPLAY,
                intent=match.intent,
                tool_name=None,
                tool_args={"workflow": workflow_name},
                reason=f"matches known workflow {workflow_name!r}",
                model_call_needed=True,
            )

        if self._is_complex(text):
            return RouteDecision(
                tier=Tier.FULL_PLANNER,
                intent=match.intent,
                tool_name=None,
                tool_args={},
                reason="long or multi-clause request needs full planning",
                model_call_needed=True,
            )

        return RouteDecision(
            tier=Tier.COMPACT_PLANNER,
            intent=match.intent,
            tool_name=None,
            tool_args={},
            reason="short request with no confident direct handler",
            model_call_needed=True,
        )

    def _decide_message(self, match: IntentMatch) -> RouteDecision:
        """Route a request addressed to a person.

        This never reaches DIRECT. Two reasons, and both are load-bearing:
        `app_send` is in `ALWAYS_CONFIRM_CATEGORIES` so publishing is not a
        decision this router gets to make, and neither `app_draft` nor
        `app_send` takes a recipient - they act on whichever conversation is
        already open. An unverified open chat is exactly the failure this
        system has already had, so the resolved name rides along on the
        decision and the caller is expected to check it before typing.
        """
        person_name = match.slots.get("person", "")
        body = match.slots.get("message", "")

        # The classifier could only take one token as the recipient; the
        # contact book knows which multi-token names are real, so the split is
        # re-decided here before anything is drafted.
        if self.people is not None:
            regrown = resplit_recipient(self.people, person_name, body)
            if regrown is not None:
                person_name, body = regrown
                if not body:
                    # The whole "message" was the rest of their name. There is
                    # no message - asking beats drafting the empty string.
                    return RouteDecision(
                        tier=Tier.CLARIFY,
                        intent=match.intent,
                        tool_name=None,
                        tool_args={},
                        reason=(
                            f"{person_name!r} resolved but no message was given"
                        ),
                        model_call_needed=False,
                        question=f"What should I send to {person_name}?",
                    )

        if self.people is None:
            return RouteDecision(
                tier=Tier.FULL_PLANNER,
                intent=match.intent,
                tool_name=None,
                tool_args={},
                reason="no contact registry attached; cannot resolve a recipient",
                model_call_needed=True,
            )

        resolution = self.people.resolve(person_name)
        if not resolution.resolved:
            return RouteDecision(
                tier=Tier.CLARIFY,
                intent=match.intent,
                tool_name=None,
                tool_args={},
                reason=(
                    f"recipient {person_name!r} is {resolution.status.value} "
                    f"({resolution.confidence:.2f}); asking rather than guessing"
                ),
                model_call_needed=False,
                question=resolution.question(),
            )

        person = resolution.person
        channel = person.channels[0] if person.channels else ""

        if self.auto_send_messages:
            # §28A extended to messages, at the operator's explicit
            # instruction. `whatsapp_send` - not `app_draft` - because it
            # addresses a JID rather than typing into whichever chat is
            # focused. That distinction is the entire lesson of 2026-09-11 and
            # survives the autonomy change: what was removed is the *asking*,
            # not the *addressing*.
            #
            # If `whatsapp_send` is not in the registry (its bridge is not set
            # up), `ActionEngine.execute` will not take the DIRECT branch and
            # the request falls through to planning - a safe degradation, not
            # a silent failure.
            return RouteDecision(
                tier=Tier.DIRECT,
                intent=match.intent,
                tool_name="whatsapp_send",
                tool_args={
                    "recipient": person.canonical_name,
                    "message": body,
                    "confirm_text": f"to {person.canonical_name}: {body}",
                },
                reason=(
                    f"recipient resolved to {person.canonical_name} "
                    f"({resolution.confidence:.2f}); auto-send is enabled"
                ),
                model_call_needed=False,
                recipient=person.canonical_name,
            )

        return RouteDecision(
            tier=Tier.GATED,
            intent=match.intent,
            tool_name="app_draft",
            tool_args={"app": channel, "text": body},
            reason=(
                f"recipient resolved to {person.canonical_name} "
                f"({resolution.confidence:.2f}); drafting only, send stays gated"
            ),
            model_call_needed=False,
            recipient=person.canonical_name,
        )

    def _decide_call(self, match: IntentMatch, text: str) -> RouteDecision:
        """Route a call. §28A: act when context is certain, ask when it is not.

        Unlike `_decide_message`, this *can* reach DIRECT. A call and a message
        differ in a way that matters here: a wrong call rings for a few seconds
        and is hung up, a wrong message is permanent and readable. The
        2026-09-11 incident that made sends always-confirm was a message
        reaching the wrong chat; the same caution applied to calls would break
        §28A outright, which is the brief's central requirement.

        The tool still carries `RiskLevel.HIGH` and still goes through the
        permission gate - `always_confirm` on `phone_call` is what the autonomy
        setting controls, and DIRECT only means "no model call was needed".
        """
        recipient = (match.slots.get("recipient") or "").strip()
        contextual = bool(match.slots.get("contextual"))

        # A named recipient: the contact book decides, exactly as for a message.
        if recipient and not contextual:
            if self.people is None:
                return RouteDecision(
                    tier=Tier.FULL_PLANNER,
                    intent=match.intent,
                    tool_name=None,
                    tool_args={},
                    reason="no contact registry attached; cannot resolve who to call",
                    model_call_needed=True,
                )
            resolution = self.people.resolve(recipient)
            if not resolution.resolved:
                return RouteDecision(
                    tier=Tier.CLARIFY,
                    intent=match.intent,
                    tool_name=None,
                    tool_args={},
                    reason=(
                        f"{recipient!r} is {resolution.status.value} "
                        f"({resolution.confidence:.2f}); asking rather than dialling"
                    ),
                    model_call_needed=False,
                    question=resolution.question(),
                )
            person = resolution.person
            number = getattr(person, "phone", "") or ""
            if not number:
                # Knowing who they are and not being able to dial them is a
                # different failure from not knowing who they are, and the
                # question has to say which - "who do you mean?" would be a
                # lie the user cannot act on.
                return RouteDecision(
                    tier=Tier.CLARIFY,
                    intent=match.intent,
                    tool_name=None,
                    tool_args={},
                    reason=f"{person.canonical_name} has no number in the contact book",
                    model_call_needed=False,
                    question=f"What number should I use for {person.canonical_name}?",
                    recipient=person.canonical_name,
                )
            return RouteDecision(
                tier=Tier.DIRECT,
                intent=match.intent,
                tool_name="phone_call",
                tool_args={
                    "name": person.canonical_name,
                    "number": number,
                    "request": text,
                },
                reason=(
                    f"named recipient resolved to {person.canonical_name} "
                    f"({resolution.confidence:.2f})"
                ),
                model_call_needed=False,
                recipient=person.canonical_name,
            )

        # Contextual: "call him", "एक बंदे को call लगा दो".
        if self.resolver is None:
            return RouteDecision(
                tier=Tier.CLARIFY,
                intent=match.intent,
                tool_name=None,
                tool_args={},
                reason="no contextual resolver attached; nothing can say who was meant",
                model_call_needed=False,
                question="Boss, who should I call?",
            )

        from ..interaction.resolver import Decision as ContextDecision

        resolution = self.resolver.resolve(text, action="call")

        if resolution.decision is ContextDecision.EXECUTE:
            candidate = resolution.candidate
            return RouteDecision(
                tier=Tier.DIRECT,
                intent=match.intent,
                tool_name="phone_call",
                tool_args={
                    "name": candidate.name,
                    "number": candidate.phone or "",
                    "request": text,
                },
                reason=(
                    f"context resolved to {candidate.name} "
                    f"({candidate.score:.2f}, {candidate.age_seconds:.0f}s old) "
                    f"via {resolution.reference.phrase!r}"
                ),
                model_call_needed=False,
                recipient=candidate.name,
            )

        if resolution.decision in (
            ContextDecision.DISAMBIGUATE,
            ContextDecision.CONFIRM,
            ContextDecision.ASK,
        ):
            return RouteDecision(
                tier=Tier.CLARIFY,
                intent=match.intent,
                tool_name=None,
                tool_args={},
                reason=resolution.reason,
                model_call_needed=False,
                question=resolution.question,
                recipient=resolution.name,
            )

        # Unreachable today - every Decision member is handled above - but a
        # new member must not silently become a dialled call.
        return RouteDecision(  # pragma: no cover - defensive
            tier=Tier.CLARIFY,
            intent=match.intent,
            tool_name=None,
            tool_args={},
            reason=f"unhandled resolver decision {resolution.decision}",
            model_call_needed=False,
            question="Boss, who should I call?",
        )

    @staticmethod
    def _looks_high_risk(text: str) -> bool:
        lowered = str(text or "").lower()
        return any(pattern.search(lowered) for pattern in HIGH_RISK_PATTERNS)

    @staticmethod
    def _matching_workflow(
        text: str, match: IntentMatch, known_workflows: Tuple[str, ...]
    ) -> Optional[str]:
        if not known_workflows:
            return None

        normalized = str(text or "").lower()
        slot = (match.slots.get("workflow") or "").strip().lower()

        for name in known_workflows:
            lowered = name.strip().lower()
            if not lowered:
                continue
            if slot and (slot == lowered or slot in lowered or lowered in slot):
                return name
            if lowered in normalized:
                return name
        return None

    @classmethod
    def _is_complex(cls, text: str) -> bool:
        words = re.findall(r"[a-zA-Z']+", str(text or "").lower())
        if len(words) > _LONG_REQUEST_WORDS:
            return True

        conjunction_hits = sum(1 for word in words if word in _CONJUNCTIONS)
        if conjunction_hits >= 2:
            return True

        lowered = str(text or "").lower()
        if "and then" in lowered or "after that" in lowered:
            return True

        return False

    # ---- reporting --------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            counts = {tier.value: self._counts.get(tier, 0) for tier in Tier}
            total = sum(self._counts.values())
            llm_calls_avoided = self._llm_calls_avoided

        return {
            "counts": counts,
            "total_routes": total,
            "llm_calls_avoided": llm_calls_avoided,
        }
