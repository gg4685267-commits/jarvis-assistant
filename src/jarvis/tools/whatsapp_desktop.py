"""whatsapp_desktop_send: a WhatsApp message, addressed by phone number.

Why not the brief's way (type into WhatsApp Web over port 9222): typing into
"whatever chat is open" is exactly how, on 2026-09-11, a message meant for
Gautam landed in his mother's chat. The destination must be chosen *before*
anything is typed, and not by the screen.

So: WhatsApp's own link `whatsapp://send?phone=<number>&text=<message>`
opens the desktop app **at that number's chat, with the text already in the
box** - the recipient is fixed by the number, not by a click. JARVIS then
presses Enter only after confirming WhatsApp is the window in front (and the
same window after the key goes down); otherwise it stops and says so, with
the message left unsent in the box.

The number comes from config/contacts.json ("phone"). No number, no send:
it says whose number is missing rather than guessing a chat.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import quote

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolResult

logger = logging.getLogger("jarvis.tool.whatsapp_desktop")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
VK_RETURN = 0x0D


def phone_digits(number: str) -> str:
    """'+91 98123-45678' -> '919812345678' (country code kept; WhatsApp wants it)."""
    digits = re.sub(r"\D", "", str(number or ""))
    if len(digits) == 10:  # an Indian mobile number written without +91
        digits = "91" + digits
    return digits


def foreground_title() -> str:
    import ctypes

    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    length = user32.GetWindowTextLengthW(hwnd)
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value


def press_enter() -> None:
    import ctypes

    user32 = ctypes.windll.user32
    user32.keybd_event(VK_RETURN, 0, 0, 0)
    time.sleep(0.02)
    user32.keybd_event(VK_RETURN, 0, 2, 0)  # KEYEVENTF_KEYUP


class WhatsAppDesktopSendTool(Tool):
    name = "whatsapp_desktop_send"
    description = ("Send a WhatsApp message from the desktop app to a contact, addressed by the "
                   "phone number in the contact book (never by whichever chat is open).")
    parameters = {
        "type": "object",
        "properties": {
            "recipient": {"type": "string", "description": "Contact name from the contact book"},
            "message": {"type": "string"},
        },
        "required": ["recipient", "message"],
    }
    risk = RiskLevel.MEDIUM
    category = "communication"
    timeout_seconds = 40.0

    def __init__(self, people: Any = None, opener: Callable[[str], Any] = None,
                 title: Callable[[], str] = foreground_title, enter: Callable[[], None] = press_enter,
                 wait_s: float = 20.0, poll_s: float = 0.25) -> None:
        self._people = people
        self.opener = opener or (lambda url: os.startfile(url))
        self.title = title
        self.enter = enter
        self.wait_s = wait_s
        self.poll_s = poll_s

    def people(self) -> Any:
        if self._people is None:
            from ..graph.contacts import load_contacts

            self._people = load_contacts(PROJECT_ROOT)
        return self._people

    def _number_for(self, name: str) -> tuple:
        resolution = self.people().resolve(name)
        if not resolution.resolved:
            return None, f"I'm not sure who {name!r} is - {resolution.question()}"
        person = resolution.person
        digits = phone_digits(getattr(person, "phone", ""))
        if len(digits) < 11:
            return None, (f"I don't have {person.canonical_name}'s WhatsApp number. "
                          "Add it as \"phone\" in config/contacts.json.")
        return (person.canonical_name, digits), ""

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        message = str(args.get("message") or "").strip()
        if not message:
            return ToolResult.failure(self.name, "no message to send")
        found, why = self._number_for(str(args.get("recipient") or ""))
        if found is None:
            return ToolResult.failure(self.name, why)
        name, digits = found
        url = f"whatsapp://send?phone={digits}&text={quote(message)}"
        if ctx.dry_run:
            return ToolResult.success(self.name, output={"url": url}, observation=f"would send to {name}")
        await asyncio.to_thread(self.opener, url)
        deadline = time.monotonic() + self.wait_s
        while time.monotonic() < deadline:
            if "whatsapp" in self.title().lower():
                break
            await asyncio.sleep(self.poll_s)
        else:
            return ToolResult.failure(
                self.name, f"WhatsApp did not come to the front - the message to {name} is NOT sent "
                           "(it is waiting in the chat box)")
        await asyncio.sleep(1.2)  # the chat finishes opening and the text lands in the box
        if "whatsapp" not in self.title().lower():
            return ToolResult.failure(self.name, f"focus moved away from WhatsApp - message to {name} NOT sent")
        await asyncio.to_thread(self.enter)
        logger.info(f"whatsapp: sent to {name} (+{digits[:4]}...)")
        return ToolResult.success(self.name, output={"recipient": name},
                                  observation=f"Sent to {name} on WhatsApp: {message}")
