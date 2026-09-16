"""Dual-channel computer control: semantic first, shared input last.

Two control channels share one machine - the user's physical keyboard and mouse,
and JARVIS. There is no second cursor on Windows and this package does not
invent one. Instead it prefers channels that reach into an application directly
(browser DOM, UI Automation, app APIs), which touch neither the system cursor
nor the keyboard queue, and arbitrates the single fallback that does.
"""

from .arbitrator import (
    InputArbitrator,
    InputChannel,
    InteractionLock,
    UserActivity,
    UserActivityProbe,
)
from .controller import (
    ComputerController,
    ControlAction,
    ControlError,
    ControlMode,
    ControlPlan,
    ControlResult,
    IsolationLevel,
    UIAControlChannel,
)
from .uia import UIAChannel, UIAElement

__all__ = [
    "ComputerController",
    "ControlAction",
    "ControlError",
    "ControlMode",
    "ControlPlan",
    "ControlResult",
    "InputArbitrator",
    "InputChannel",
    "InteractionLock",
    "IsolationLevel",
    "UIAChannel",
    "UIAControlChannel",
    "UIAElement",
    "UserActivity",
    "UserActivityProbe",
]
