"""JARVIS Push-to-Talk Hotkey - Global hotkey listener."""

import asyncio
import logging
from typing import Callable, Optional

from pynput import keyboard


logger = logging.getLogger(__name__)

_MODIFIERS = {"shift", "ctrl", "alt", "cmd", "ctrl_l", "ctrl_r", "alt_l", "alt_r"}
_ALIASES = {"windows": "cmd", "win": "cmd", "super": "cmd", "control": "ctrl", "option": "alt"}


def to_pynput_hotkey(combo: str) -> str:
    """Convert a friendly combo like 'shift+j' to pynput's '<shift>+j' syntax."""
    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    # People say "windows + G"; pynput calls that key <cmd>.
    parts = [_ALIASES.get(p, p) for p in parts]
    return "+".join(f"<{p}>" if p in _MODIFIERS or len(p) > 1 else p for p in parts)


class PushToTalkHotkey:
    """Global hotkey listener for push-to-talk."""

    def __init__(
        self,
        hotkey_combo: str = "shift+j",
        on_pressed: Optional[Callable] = None,
    ):
        self.hotkey_combo = to_pynput_hotkey(hotkey_combo)
        self.on_pressed_callback = on_pressed
        self.logger = logging.getLogger("jarvis.hotkey.pushtotalk")
        self._listener: Optional[keyboard.GlobalHotKeys] = None

    def start(self) -> None:
        """Start listening for the hotkey. Blocks until stopped."""
        try:
            with keyboard.GlobalHotKeys({self.hotkey_combo: self._on_press}) as listener:
                self._listener = listener
                self.logger.info(f"Hotkey listener started: {self.hotkey_combo}")
                listener.join()
        except Exception as e:
            self.logger.error(f"Hotkey listener error: {e}")

    async def start_async(self) -> None:
        """Run the blocking listener on a worker thread."""
        await asyncio.get_running_loop().run_in_executor(None, self.start)

    def _on_press(self) -> None:
        self.logger.debug(f"Hotkey pressed: {self.hotkey_combo}")
        if self.on_pressed_callback:
            try:
                self.on_pressed_callback()
            except Exception as e:
                self.logger.error(f"Hotkey callback error: {e}")

    def stop(self) -> None:
        """Stop listening."""
        if self._listener:
            self._listener.stop()
            self.logger.info("Hotkey listener stopped")
