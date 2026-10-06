"""device_control: pause, next song, volume, mute, lock - the instant commands.

Every one of these used to go to the planner and an 8B model, taking 2-17 s
for what is a single key press. Media actions press the Windows media keys,
so they reach whatever is playing (YouTube in the browser, Spotify) without
JARVIS having to find the window. "Set volume to 30" uses the Windows audio
endpoint directly (pycaw); the relative ones press the volume keys, which
Windows shows on its own volume overlay.

YouTube ignores the media *stop* key, so "stop the music" is a pause.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
from typing import Any, Callable, Dict

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolError, ToolResult

logger = logging.getLogger("jarvis.tool.device_control")

#: Windows virtual-key codes.
VK = {
    "mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "next": 0xB0,
    "previous": 0xB1,
    "play_pause": 0xB3,
}
#: One volume key press moves Windows' volume by 2%; "volume up" means ~10%.
VOLUME_STEPS = 5

SAYS = {
    "play_pause": "Done.",
    "next": "Next one.",
    "previous": "Previous one.",
    "volume_up": "Volume up.",
    "volume_down": "Volume down.",
    "mute": "Toggled mute.",
    "lock_screen": "Locking the screen.",
}

ACTIONS = tuple(SAYS) + ("set_volume",)


def press_key(code: int) -> None:
    KEYEVENTF_KEYUP = 0x0002
    user32 = ctypes.windll.user32
    user32.keybd_event(code, 0, 0, 0)
    user32.keybd_event(code, 0, KEYEVENTF_KEYUP, 0)


def set_master_volume(percent: int) -> None:
    from pycaw.pycaw import AudioUtilities

    speakers = AudioUtilities.GetSpeakers()
    endpoint = getattr(speakers, "EndpointVolume", None)
    if endpoint is None:  # older pycaw
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import IAudioEndpointVolume

        endpoint = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        endpoint = endpoint.QueryInterface(IAudioEndpointVolume)
    endpoint.SetMute(0, None)
    endpoint.SetMasterVolumeLevelScalar(percent / 100.0, None)


def lock_workstation() -> None:
    if not ctypes.windll.user32.LockWorkStation():
        raise OSError("LockWorkStation failed")


class DeviceControlTool(Tool):
    name = "device_control"
    description = ("Media and device keys: play_pause, next, previous, volume_up, volume_down, "
                   "mute, set_volume (level 0-100), lock_screen.")
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(ACTIONS)},
            "level": {"type": "integer", "description": "0-100, for set_volume"},
        },
        "required": ["action"],
    }
    risk = RiskLevel.LOW
    category = "system"
    timeout_seconds = 10.0

    def __init__(
        self,
        press: Callable[[int], None] = press_key,
        set_volume: Callable[[int], None] = set_master_volume,
        lock: Callable[[], None] = lock_workstation,
    ) -> None:
        super().__init__()
        self.press = press
        self.set_volume = set_volume
        self.lock = lock

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        action = str(args.get("action") or "").strip().lower()
        if action not in ACTIONS:
            raise ToolError(f"unknown action {action!r}; one of {', '.join(ACTIONS)}")
        if ctx.dry_run:
            return ToolResult.success(self.name, output={"action": action}, observation=f"would {action}")

        if action == "set_volume":
            try:
                level = int(args.get("level"))
            except (TypeError, ValueError):
                raise ToolError("set_volume needs a level from 0 to 100")
            level = max(0, min(100, level))
            await asyncio.to_thread(self.set_volume, level)
            return ToolResult.success(self.name, output={"action": action, "level": level},
                                      observation=f"Volume set to {level}%.")
        if action == "lock_screen":
            await asyncio.to_thread(self.lock)
        else:
            presses = VOLUME_STEPS if action in ("volume_up", "volume_down") else 1
            for _ in range(presses):
                await asyncio.to_thread(self.press, VK[action])
        return ToolResult.success(self.name, output={"action": action}, observation=SAYS[action])
