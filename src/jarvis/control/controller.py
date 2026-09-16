"""Routing one intent to the least invasive channel that can carry it.

"Click Save" can be done five ways, and they are not equivalent. The browser's
DOM, a UI Automation pattern and an application's own API all reach *inside*
the program and leave the user's cursor and keyboard queue untouched. Focusing
a window touches the desktop but not the input stream. Injecting a mouse click
touches the one shared input stream there is - the same cursor the user's hand
is on, the same queue their keystrokes arrive in.

There is no second cursor to route around that. Windows has exactly one, and
this module does not pretend otherwise. What it does is pick the highest
isolation channel that can actually do the job, in a fixed order:

    BROWSER > UIA > APP_NATIVE > WINDOW > OS_INPUT

and only the last one is ever arbitrated, because only the last one can collide
with the person sitting at the machine. When it is chosen, the gesture is bought
from `InputArbitrator` - acquired, performed atomically, released - and deferred
outright if the user is mid-sentence.

Channels are plain pluggable objects (`available()`, `supports(action)`,
`execute(action)`), so a browser session, a COM automation client or a stub in a
test all register the same way.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from ..core.types import RiskLevel
from .arbitrator import InputArbitrator
from .uia import UIAChannel, UIAElement

logger = logging.getLogger("jarvis.control")


class ControlMode(str, Enum):
    """How an action reaches the application."""

    BROWSER = "browser"        # DOM / CDP - inside the page
    UIA = "uia"                # accessibility patterns - inside the app
    APP_NATIVE = "app_native"  # the application's own API (COM, CLI, plugin)
    WINDOW = "window"          # window manager: focus, move, close
    OS_INPUT = "os_input"      # synthetic mouse and keyboard - the shared stream


class IsolationLevel(str, Enum):
    """How much of the user's machine an action disturbs."""

    #: Nothing the user can feel: no cursor movement, no keystrokes in the
    #: shared queue, no focus change.
    ISOLATED = "isolated"
    #: Confined to one window, but the user sees it (focus, position, z-order).
    WINDOW_SCOPED = "window_scoped"
    #: The one shared input stream. The user's cursor and keyboard queue.
    SHARED_INPUT = "shared_input"


#: Fixed and deliberate: highest isolation first, never re-ordered at runtime.
PRIORITY: Tuple[ControlMode, ...] = (
    ControlMode.BROWSER,
    ControlMode.UIA,
    ControlMode.APP_NATIVE,
    ControlMode.WINDOW,
    ControlMode.OS_INPUT,
)

ISOLATION_BY_MODE: Dict[ControlMode, IsolationLevel] = {
    ControlMode.BROWSER: IsolationLevel.ISOLATED,
    ControlMode.UIA: IsolationLevel.ISOLATED,
    ControlMode.APP_NATIVE: IsolationLevel.ISOLATED,
    ControlMode.WINDOW: IsolationLevel.WINDOW_SCOPED,
    ControlMode.OS_INPUT: IsolationLevel.SHARED_INPUT,
}

VERIFICATION_BY_MODE: Dict[ControlMode, str] = {
    ControlMode.BROWSER: "re-read the element from the DOM",
    ControlMode.UIA: "re-read the element's value or state through UI Automation",
    ControlMode.APP_NATIVE: "ask the application for the resulting state",
    ControlMode.WINDOW: "confirm the foreground window title",
    ControlMode.OS_INPUT: "screenshot or re-read the window; nothing was observed directly",
}

REASON_BY_MODE: Dict[ControlMode, str] = {
    ControlMode.BROWSER: "the page can be driven through the DOM, off the input stream",
    ControlMode.UIA: "the control publishes an accessibility pattern, so no cursor moves",
    ControlMode.APP_NATIVE: "the application exposes its own API for this",
    ControlMode.WINDOW: "this is a window operation, not an input operation",
    ControlMode.OS_INPUT: "no semantic channel can reach this; falling back to shared input",
}

#: Action kinds the controller understands. Kept as plain strings so a channel
#: can accept its own extras without a change here.
ACTION_KINDS = frozenset({"click", "type", "read", "navigate", "focus", "key"})

READ_ONLY_KINDS = frozenset({"read"})


class ControlError(RuntimeError):
    """No channel can carry this action, or the chosen one refused it."""


@dataclass
class ControlAction:
    """What the caller wants done, described semantically wherever possible."""

    kind: str
    #: A selector, a control name, a URL - whatever names the target to the
    #: channel that ends up handling it.
    target: Optional[str] = None
    window: Optional[str] = None
    text: Optional[str] = None
    #: Screen coordinates are a last resort and say so: only the OS_INPUT
    #: channel can use them, and only when nothing else could find the target.
    coordinates: Optional[Tuple[int, int]] = None
    app: Optional[str] = None

    def __post_init__(self) -> None:
        self.kind = str(self.kind or "").strip().lower()
        if not self.kind:
            raise ValueError("a control action needs a kind")

    @property
    def read_only(self) -> bool:
        return self.kind in READ_ONLY_KINDS

    def describe(self) -> str:
        where = self.window or self.app or "the foreground window"
        if self.target:
            return f"{self.kind} {self.target!r} in {where!r}"
        if self.coordinates is not None:
            return f"{self.kind} at {tuple(self.coordinates)} in {where!r}"
        return f"{self.kind} in {where!r}"


@dataclass
class ControlPlan:
    """The decision, before anything happens - inspectable and loggable."""

    control_mode: ControlMode
    target_window: Optional[str]
    target_element: Optional[str]
    isolation_level: IsolationLevel
    risk: RiskLevel
    verification: str
    reason: str

    @property
    def touches_shared_input(self) -> bool:
        return self.isolation_level is IsolationLevel.SHARED_INPUT

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.control_mode.value,
            "window": self.target_window,
            "element": self.target_element,
            "isolation": self.isolation_level.value,
            "risk": self.risk.value,
            "verification": self.verification,
            "reason": self.reason,
        }


@dataclass
class ControlResult:
    """What happened, including the honest "nothing, the user was busy" case."""

    ok: bool
    action: ControlAction
    plan: Optional[ControlPlan] = None
    output: Any = None
    observation: str = ""
    deferred: bool = False
    error: Optional[str] = None

    @property
    def mode(self) -> Optional[ControlMode]:
        return self.plan.control_mode if self.plan else None

    @property
    def isolation_level(self) -> Optional[IsolationLevel]:
        return self.plan.isolation_level if self.plan else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "deferred": self.deferred,
            "mode": self.mode.value if self.mode else None,
            "isolation": self.isolation_level.value if self.isolation_level else None,
            "observation": self.observation,
            "error": self.error,
        }


class UIAControlChannel:
    """Adapts `UIAChannel` to the controller's channel protocol.

    Thin on purpose: the semantics live in `uia.py`, and this only maps an
    action kind onto the right pattern call.
    """

    name = "uia"
    KINDS = frozenset({"click", "type", "read"})

    def __init__(self, uia: Optional[UIAChannel] = None):
        self.uia = uia if uia is not None else UIAChannel()

    def available(self) -> bool:
        return self.uia.available()

    def supports(self, action: ControlAction) -> bool:
        # A coordinate is not something the accessibility tree can act on.
        return action.kind in self.KINDS and bool(action.target or action.window)

    def execute(self, action: ControlAction) -> Any:
        element: Optional[UIAElement] = self.uia.find_element(
            window_title=action.window, name=action.target
        )
        if element is None:
            raise ControlError(
                f"no control named {action.target!r} in {action.window or 'the foreground window'}"
            )

        if action.kind == "read":
            return self.uia.read_text(element)

        if action.kind == "type":
            if not self.uia.set_value(element, action.text or ""):
                raise ControlError(f"{element.name!r} has no writable value pattern")
            return {"field": element.name, "method": "value pattern"}

        if not self.uia.invoke(element):
            raise ControlError(f"{element.name!r} exposes no invokable pattern")
        return {"clicked": element.name, "method": "invoke pattern"}


class ComputerController:
    """Picks a control channel per action, and guards the one shared channel.

    The priority order is fixed (`PRIORITY`) and not configurable, because the
    ordering *is* the safety property: a browser click and an injected click do
    the same thing to the application and very different things to the user.
    """

    def __init__(
        self,
        browser_channel: Any = None,
        uia_channel: Any = None,
        app_native_channel: Any = None,
        window_channel: Any = None,
        os_input_fallback: Any = None,
        arbitrator: Optional[InputArbitrator] = None,
        lock_timeout: float = 1.0,
    ):
        self._channels: Dict[ControlMode, Any] = {}
        self.register(ControlMode.BROWSER, browser_channel)
        self.register(ControlMode.UIA, _adapt_uia(uia_channel))
        self.register(ControlMode.APP_NATIVE, app_native_channel)
        self.register(ControlMode.WINDOW, window_channel)
        self.register(ControlMode.OS_INPUT, os_input_fallback)

        #: OS input is never unarbitrated, even if the caller forgot to pass one.
        self.arbitrator = arbitrator or InputArbitrator()
        self.lock_timeout = lock_timeout
        self._counts: Dict[ControlMode, int] = {mode: 0 for mode in PRIORITY}
        self.deferrals = 0
        self.logger = logger

    # ---- registration ------------------------------------------------------

    def register(self, mode: ControlMode, channel: Any) -> None:
        """Plug a channel in (or `None` to leave that mode unavailable)."""
        if channel is None:
            self._channels.pop(mode, None)
            return
        self._channels[mode] = channel

    def channels(self) -> Dict[str, bool]:
        """Which modes are registered and currently usable."""
        return {
            mode.value: bool(self._channels.get(mode) and self._alive(self._channels[mode]))
            for mode in PRIORITY
        }

    @staticmethod
    def _alive(channel: Any) -> bool:
        try:
            return bool(channel.available())
        except Exception:
            return False

    def _usable(self, channel: Any, action: ControlAction) -> bool:
        if not self._alive(channel):
            return False
        try:
            return bool(channel.supports(action))
        except Exception as e:
            logger.debug(f"channel {channel!r} rejected {action.kind!r}: {e}")
            return False

    # ---- planning ----------------------------------------------------------

    def plan(self, action: ControlAction) -> ControlPlan:
        """Choose the highest-isolation channel that can do this.

        Raises `ControlError` when nothing can: silently doing nothing, or
        silently dropping to the mouse, are both worse than saying so.
        """
        for mode in PRIORITY:
            channel = self._channels.get(mode)
            if channel is None or not self._usable(channel, action):
                continue
            return ControlPlan(
                control_mode=mode,
                target_window=action.window,
                target_element=action.target,
                isolation_level=ISOLATION_BY_MODE[mode],
                risk=_risk_for(mode, action),
                verification=VERIFICATION_BY_MODE[mode],
                reason=REASON_BY_MODE[mode],
            )

        raise ControlError(
            f"no control channel can {action.kind} {action.target or action.coordinates!r}"
            f" (registered: {', '.join(k.value for k in self._channels) or 'none'})"
        )

    # ---- execution ---------------------------------------------------------

    def execute(self, action: ControlAction) -> ControlResult:
        """Plan, then carry it out on the chosen channel."""
        try:
            plan = self.plan(action)
        except ControlError as e:
            return ControlResult(
                ok=False, action=action, observation=str(e), error=str(e)
            )

        if plan.control_mode is ControlMode.OS_INPUT:
            return self._execute_shared(plan, action)
        return self._run(plan, action)

    async def execute_async(self, action: ControlAction) -> ControlResult:
        """`execute` for channels whose work is a coroutine (the tool-backed ones).

        The awaitable is resolved while the channel is still "in use": for the
        OS_INPUT channel that means the arbitrator's lock is held across the
        whole gesture, not just across handing the coroutine back.
        """
        import inspect

        try:
            plan = self.plan(action)
        except ControlError as e:
            return ControlResult(ok=False, action=action, observation=str(e), error=str(e))

        if plan.control_mode is not ControlMode.OS_INPUT:
            result = self._run(plan, action)
            return await self._settle(result)

        lock = self.arbitrator.acquire(
            reason=action.describe(), timeout=self.lock_timeout, target_window=plan.target_window
        )
        if lock is None:
            allowed, why = self.arbitrator.may_inject(plan.target_window)
            reason = why if not allowed else "another JARVIS gesture holds the channel"
            self.deferrals += 1
            return ControlResult(
                ok=False, action=action, plan=plan, deferred=True, observation=f"deferred: {reason}"
            )
        with lock:
            return await self._settle(self._run(plan, action))

    @staticmethod
    async def _settle(result: ControlResult) -> ControlResult:
        import inspect

        if result.ok and inspect.isawaitable(result.output):
            try:
                result.output = await result.output
            except Exception as e:
                result.ok, result.error = False, str(e)
                result.observation = f"{result.observation}: {e}"
            else:
                ok = getattr(result.output, "ok", None)
                if ok is False:
                    result.ok = False
                    result.error = getattr(result.output, "error", None) or "tool failed"
        return result

    def _execute_shared(self, plan: ControlPlan, action: ControlAction) -> ControlResult:
        """The only path that can collide with the user, so the only guarded one."""
        lock = self.arbitrator.acquire(
            reason=action.describe(),
            timeout=self.lock_timeout,
            target_window=plan.target_window,
        )
        if lock is None:
            allowed, why = self.arbitrator.may_inject(plan.target_window)
            reason = why if not allowed else "another JARVIS gesture holds the channel"
            self.deferrals += 1
            self.logger.info(f"deferring {action.describe()}: {reason}")
            return ControlResult(
                ok=False,
                action=action,
                plan=plan,
                deferred=True,
                observation=f"deferred: {reason}",
            )

        # One atomic gesture, then the channel goes straight back to the user.
        with lock:
            return self._run(plan, action)

    def _run(self, plan: ControlPlan, action: ControlAction) -> ControlResult:
        channel = self._channels[plan.control_mode]
        # Counted before the call: an attempt that failed still used the channel,
        # and a breakdown that hid failures would flatter the report.
        self._counts[plan.control_mode] += 1
        try:
            output = channel.execute(action)
        except Exception as e:
            self.logger.warning(f"{plan.control_mode.value} channel failed: {e}")
            return ControlResult(
                ok=False,
                action=action,
                plan=plan,
                observation=f"{plan.control_mode.value} channel failed: {e}",
                error=str(e),
            )

        return ControlResult(
            ok=True,
            action=action,
            plan=plan,
            output=output,
            observation=(
                f"{action.kind} via {plan.control_mode.value} "
                f"({plan.isolation_level.value})"
            ),
        )

    # ---- reporting ---------------------------------------------------------

    def channel_breakdown(self) -> Dict[str, int]:
        """Executions per control mode. Every mode is listed, including zeros."""
        return {mode.value: self._counts[mode] for mode in PRIORITY}

    def report(self) -> Dict[str, Any]:
        """What actually happened, stated so it cannot be read as more than it is."""
        breakdown = self.channel_breakdown()
        total = sum(breakdown.values())
        isolated = sum(
            count
            for mode, count in self._counts.items()
            if ISOLATION_BY_MODE[mode] is IsolationLevel.ISOLATED
        )
        return {
            "channels": breakdown,
            "total_executions": total,
            "isolated_executions": isolated,
            "shared_input_executions": breakdown[ControlMode.OS_INPUT.value],
            "deferred": self.deferrals,
            "arbitrator": self.arbitrator.counters(),
            "caveat": (
                "Only the isolated channels leave the user alone. OS_INPUT shares "
                "one system cursor and one keyboard queue with them - there is no "
                "second cursor."
            ),
        }


def _risk_for(mode: ControlMode, action: ControlAction) -> RiskLevel:
    """Risk follows isolation, not the verb.

    Reading is safe everywhere. Acting inside an application is low risk because
    it is observable and scoped. Injecting input is medium, and injecting it at
    a coordinate nobody verified is high - that is a blind click on a live desktop.
    """
    if action.read_only:
        return RiskLevel.SAFE
    if mode is ControlMode.OS_INPUT:
        if action.coordinates is not None and not action.target:
            return RiskLevel.HIGH
        return RiskLevel.MEDIUM
    if mode is ControlMode.WINDOW:
        return RiskLevel.LOW
    return RiskLevel.LOW


def _adapt_uia(channel: Any) -> Any:
    """Let callers pass a raw `UIAChannel` and still get a controller channel."""
    if channel is None:
        return None
    if isinstance(channel, UIAChannel):
        return UIAControlChannel(channel)
    return channel
