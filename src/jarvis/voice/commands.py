"""The voice fast path: spoken commands that never reach a model.

`fastpath/router.py` already classifies typed requests into tiers and maps the
common ones onto real tools. Voice needs that, plus a category typing does not
have: commands that are *about the assistant itself* and have no tool behind
them at all - "what time is it", "pause perception", "stop", "what are you
doing". Those are answered or dispatched from here, in microseconds, because
routing them through a planner would be absurd.

So this module is a thin layer over the existing router, not a second one:

    voice text
      -> strip the wake word          (said to JARVIS, not part of the command)
      -> control command?             -> CONTROL   (a registered handler)
      -> spoken-answer command?       -> SPOKEN_REPLY (answered locally)
      -> FastPathRouter DIRECT?       -> TOOL      (no model call)
      -> anything else                -> PLANNER

Speech is messy in ways typing is not - "umm", "please", a trailing "thanks" -
so the text is cleaned before it reaches the shared router, which was written
for a keyboard.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple

from ..fastpath.intents import Intent
from ..fastpath.router import FastPathRouter, Tier

logger = logging.getLogger("jarvis.voice.commands")

#: Politeness and hesitation carry no intent but do confuse pattern matching.
_FILLER = re.compile(
    r"\b(um+|uh+|er+|hmm+|please|kindly|could you|can you|would you|"
    r"i want you to|i need you to|for me|thanks|thank you)\b",
    re.IGNORECASE,
)
_WAKE_PREFIX = re.compile(
    r"^\s*(hey\s+|ok\s+|okay\s+)?(jarvis|jervis|javis|service)\b[\s,.:;-]*",
    re.IGNORECASE,
)
_SPACE = re.compile(r"\s+")


class VoiceIntent(str, Enum):
    """Commands that belong to the assistant rather than to a tool."""

    TIME = "time"
    DATE = "date"
    PAUSE_PERCEPTION = "pause_perception"
    RESUME_PERCEPTION = "resume_perception"
    STOP_TASK = "stop_task"
    EMERGENCY_STOP = "emergency_stop"
    RELEASE_STOP = "release_stop"
    TASK_STATUS = "task_status"
    CONTINUE_TASK = "continue_task"
    REPEAT = "repeat"
    CANCEL = "cancel"
    IDENTIFY_SONG = "identify_song"
    SONG_LISTEN_ON = "song_listen_on"
    SONG_LISTEN_OFF = "song_listen_off"
    NONE = "none"


class RouteKind(str, Enum):
    SPOKEN_REPLY = "spoken_reply"  # answered here, spoken straight back
    CONTROL = "control"  # a registered runtime handler
    TOOL = "tool"  # a direct tool call, no model
    PLANNER = "planner"  # needs reasoning


@dataclass
class VoiceRoute:
    """Where a spoken command goes, and what it costs."""

    kind: RouteKind
    text: str
    intent: VoiceIntent = VoiceIntent.NONE
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = field(default_factory=dict)
    reply: Optional[str] = None
    reason: str = ""
    model_call_needed: bool = True
    #: The *fast path* intent, when one was classified. Distinct from
    #: `intent` above, which is the assistant-level command. Carried so a
    #: caller taking the tool shortcut can still feed the reflex arc the
    #: label it would have recorded had the request gone through
    #: `ActionEngine.execute` - the fastest path is the one the net most
    #: needs samples from, and re-deriving it would risk disagreeing.
    fastpath_intent: Optional[Intent] = None

    @property
    def instant(self) -> bool:
        """True when the answer needs neither a model nor a tool."""
        return self.kind in (RouteKind.SPOKEN_REPLY, RouteKind.CONTROL)


#: Phrasings for each assistant-level intent, ordered most specific first -
#: the order *is* the disambiguation. "cancel that" means abandon this turn,
#: so it sits above the looser STOP_TASK line, which also matches "cancel".
CONTROL_PATTERNS: Tuple[Tuple[VoiceIntent, re.Pattern], ...] = (
    # Songs first: "stop listening for songs" must not become STOP_TASK.
    (VoiceIntent.SONG_LISTEN_OFF, re.compile(r"\b(stop|disable|turn off|quit) (listening for|detecting|recogni[sz]ing) (songs?|singing|music)\b|\bstop song (detection|listening|recognition)\b")),
    (VoiceIntent.SONG_LISTEN_ON, re.compile(r"\b(start|enable|turn on|resume) (listening for|detecting|recogni[sz]ing) (songs?|singing|music)\b")),
    (VoiceIntent.IDENTIFY_SONG, re.compile(r"\b(what|which)( song| track| gaana)( is)? (this|that|playing)\b|\bwhat'?s this song\b|\b(find|identify|name|recogni[sz]e|shazam) (this|that|the) (song|track|tune)\b|\bye (kaun ?sa|konsa) (gaana|song) hai\b")),
    # "what is the ..." is anchored at the end: typed text says it in full, and
    # "what is the date of my exam" is a question about another day.
    (VoiceIntent.TIME, re.compile(r"\b(what'?s? the time|what time is it|time is it|tell me the time)\b|\bwhat is the time( now)?\??$")),
    (VoiceIntent.DATE, re.compile(r"\b(what'?s? (the )?date|what day is it|today'?s date)\b|\bwhat is (the )?date( today)?\??$")),
    (VoiceIntent.PAUSE_PERCEPTION, re.compile(r"\b(pause|stop|disable|turn off) (the )?(perception|screen watching|watching|monitoring)\b")),
    (VoiceIntent.RESUME_PERCEPTION, re.compile(r"\b(resume|start|enable|turn on) (the )?(perception|screen watching|watching|monitoring)\b")),
    (VoiceIntent.TASK_STATUS, re.compile(r"\b(show|what'?s?|check|how'?s) (the |my |your )?(current |active |that )?task|what are you (doing|working on)|task status\b")),
    # Releasing comes before stopping: "release the emergency stop" contains "stop".
    (VoiceIntent.RELEASE_STOP, re.compile(r"\b(release|clear|reset|lift|undo|remove|turn off|switch off|disable|cancel|end)( the)? (emergency stop|e ?stop|emergency|lockdown|lock down)\b|\b(resume everything|unfreeze|you can continue now)\b")),
    (VoiceIntent.EMERGENCY_STOP, re.compile(r"^(jarvis )?(emergency stop|stop everything|stop all( actions)?|abort everything|abort all|freeze)( now)?$")),
    # "resume the music" is a media key, not a task.
    (VoiceIntent.CONTINUE_TASK, re.compile(r"\b(continue|resume|keep going|carry on|pick up where)\b(?! (the )?(music|songs?|gaana|video|playback|track))")),
    (VoiceIntent.CANCEL, re.compile(r"\b(never ?mind|forget it|cancel that|ignore that)\b")),
    (VoiceIntent.REPEAT, re.compile(r"\b(say that again|repeat that|what did you say|come again)\b")),
    # The whole utterance, not any sentence containing "stop": on 2026-10-04
    # "stop the music" engaged the emergency stop and froze JARVIS, and so did
    # "bus stop near me". This one cancels running work and does NOT latch.
    (VoiceIntent.STOP_TASK, re.compile(r"^(jarvis )?(stop|abort|halt|cancel|ruko|ruk jao|bas|band karo|band kar do)( the| that| this)?( task| job| work| it| action)?( now| please)?$")),
)


def strip_wake_word(text: str) -> str:
    """Remove a leading address so the command stands on its own."""
    return _WAKE_PREFIX.sub("", str(text or ""), count=1).strip()


def clean(text: str) -> str:
    """Normalise spoken phrasing into something the shared router can read."""
    without_wake = strip_wake_word(text)
    without_filler = _FILLER.sub(" ", without_wake)
    return _SPACE.sub(" ", without_filler).strip(" ,.!?")


class VoiceCommandRouter:
    """Routes a spoken command to the cheapest thing that can answer it."""

    def __init__(
        self,
        fastpath: Optional[FastPathRouter] = None,
        clock: Callable[[], datetime] = datetime.now,
    ):
        self.fastpath = fastpath or FastPathRouter()
        self.clock = clock
        self.logger = logger
        self._handlers: Dict[VoiceIntent, Callable] = {}
        self._counts: Dict[RouteKind, int] = {kind: 0 for kind in RouteKind}
        self._model_calls_avoided = 0

    def register_control(self, intent: VoiceIntent, handler: Callable) -> None:
        """Attach the runtime's implementation of an assistant-level command."""
        self._handlers[intent] = handler

    def handler_for(self, intent: VoiceIntent) -> Optional[Callable]:
        return self._handlers.get(intent)

    # ---- routing -----------------------------------------------------------

    def route(self, text: str, *, known_workflows: Tuple[str, ...] = ()) -> VoiceRoute:
        spoken = clean(text)
        if not spoken:
            return self._count(
                VoiceRoute(RouteKind.SPOKEN_REPLY, text="", reply=None,
                           reason="nothing was said", model_call_needed=False)
            )

        intent = self._control_intent(spoken)
        if intent is not VoiceIntent.NONE:
            return self._count(self._control_route(intent, spoken))

        decision = self.fastpath.route(spoken, known_workflows=known_workflows)

        # A written question costs no model call and is the answer. Before
        # this, CLARIFY fell through to the branch below and was sent to the
        # planner - which on a machine with no model means the spoken request
        # simply failed instead of asking "Rahul or Aman?". SPOKEN_REPLY is
        # exactly the right shape: "answered here, spoken straight back".
        if decision.tier is Tier.CLARIFY and decision.question:
            return self._count(
                VoiceRoute(
                    RouteKind.SPOKEN_REPLY,
                    text=spoken,
                    reply=decision.question,
                    reason=decision.reason,
                    model_call_needed=False,
                    fastpath_intent=decision.intent,
                )
            )

        if decision.tier is Tier.DIRECT and decision.tool_name:
            return self._count(
                VoiceRoute(
                    RouteKind.TOOL, text=spoken, tool_name=decision.tool_name,
                    tool_args=dict(decision.tool_args),
                    reason=f"{decision.intent.value} -> {decision.tool_name}",
                    model_call_needed=False,
                    fastpath_intent=decision.intent,
                )
            )

        return self._count(
            VoiceRoute(RouteKind.PLANNER, text=spoken, reason=decision.reason,
                       model_call_needed=True, fastpath_intent=decision.intent)
        )

    def _control_intent(self, spoken: str) -> VoiceIntent:
        lowered = spoken.lower()
        for intent, pattern in CONTROL_PATTERNS:
            if pattern.search(lowered):
                return intent
        return VoiceIntent.NONE

    def _control_route(self, intent: VoiceIntent, spoken: str) -> VoiceRoute:
        if intent is VoiceIntent.TIME:
            now = self.clock()
            return VoiceRoute(
                RouteKind.SPOKEN_REPLY, text=spoken, intent=intent,
                reply=f"It's {now.strftime('%-I:%M %p') if _supports_dash() else now.strftime('%I:%M %p').lstrip('0')}.",
                reason="answered from the clock", model_call_needed=False,
            )
        if intent is VoiceIntent.DATE:
            now = self.clock()
            return VoiceRoute(
                RouteKind.SPOKEN_REPLY, text=spoken, intent=intent,
                reply=f"It's {now.strftime('%A, %B')} {now.day}.",
                reason="answered from the clock", model_call_needed=False,
            )
        return VoiceRoute(
            RouteKind.CONTROL, text=spoken, intent=intent,
            reason=f"runtime control: {intent.value}", model_call_needed=False,
        )

    def _count(self, route: VoiceRoute) -> VoiceRoute:
        self._counts[route.kind] += 1
        if not route.model_call_needed:
            self._model_calls_avoided += 1
        return route

    def stats(self) -> Dict[str, Any]:
        return {
            "routes": {kind.value: count for kind, count in self._counts.items()},
            "model_calls_avoided": self._model_calls_avoided,
            "total": sum(self._counts.values()),
        }


def _supports_dash() -> bool:
    """`%-I` is a glibc extension; Windows' strftime rejects it."""
    try:
        datetime.now().strftime("%-I")
        return True
    except ValueError:
        return False
