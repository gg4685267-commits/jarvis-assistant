"""whatsapp_desktop_send_file: send a file (PDF, Word, photo) on WhatsApp desktop.

The rule from whatsapp_desktop_send holds: the chat is chosen by the
contact's phone number, never by whichever chat happens to be open (on
2026-09-11 a message meant for Gautam landed in his mother's chat).

1. `whatsapp://send?phone=<number>&text=<marker>` opens that number's chat
   with a marker in the message box.
2. The marker in the focused box proves the right chat has the keyboard.
3. The file is put on the clipboard the way Explorer's Copy does, and
   read back (clipboard_win); only then is the marker cleared and Ctrl+V
   pressed, which attaches it: WhatsApp opens its preview.
4. Enter sends. WhatsApp must still be in front before every key.

Delivery itself cannot be read back from the window, so the reply says the
file was sent, not that it was received. The user's clipboard text is put
back afterwards.

**Not yet run against the real app** when written (2026-10-08): no contact
had a phone number. The steps are each checked in tests with fakes.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import quote

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolResult
from .whatsapp_desktop import WhatsAppDesktopSendTool, _same_text, focused_text, foreground_title

logger = logging.getLogger("jarvis.tool.whatsapp_file")

VK_BACK, VK_CONTROL, VK_RETURN = 0x08, 0x11, 0x0D
VK_A, VK_V = 0x41, 0x56
#: WhatsApp's own limit for documents is 2 GB; past this, ask first instead.
MAX_BYTES = 100 * 1024 * 1024


def press(*keys: int) -> None:
    """Hold each key in order, release in reverse: press(VK_CONTROL, VK_V) is Ctrl+V."""
    import ctypes

    user32 = ctypes.windll.user32
    for key in keys:
        user32.keybd_event(key, 0, 0, 0)
        time.sleep(0.02)
    for key in reversed(keys):
        user32.keybd_event(key, 0, 2, 0)  # KEYEVENTF_KEYUP
        time.sleep(0.02)


def clipboard_text() -> Optional[str]:
    from . import clipboard_win

    return clipboard_win.get_text()


def set_clipboard_file(path: str) -> None:
    """The file itself on the clipboard, as Explorer's Copy puts it there -
    verified by reading it back (raises ClipboardError otherwise)."""
    from . import clipboard_win

    clipboard_win.set_files([path])


def set_clipboard_text(text: Optional[str]) -> None:
    from . import clipboard_win

    clipboard_win.restore_text(text)


def _path_in(value: Any) -> str:
    """The file a plan step points at. A whole earlier output ("{{step1.output}}"
    from make_document) arrives as a dict, or as its JSON text: use its path."""
    if isinstance(value, dict):
        return str(value.get("path") or "").strip()
    text = str(value or "").strip()
    if text.startswith("{"):
        import json

        try:
            data = json.loads(text)
        except ValueError:
            return text
        if isinstance(data, dict) and data.get("path"):
            return str(data["path"]).strip()
    return text


class WhatsAppDesktopSendFileTool(WhatsAppDesktopSendTool):
    name = "whatsapp_desktop_send_file"
    description = (
        "Send a file (PDF, Word document, photo) to a contact on WhatsApp desktop, addressed by the "
        "phone number in the contact book. `file` is a path, a file name, or a description such as "
        "'the latest pdf' or 'the word file I just made'."
    )
    parameters = {
        "type": "object",
        "properties": {
            "recipient": {"type": "string", "description": "Contact name from the contact book"},
            "file": {"type": "string", "description": "Path, file name, or description of the file"},
        },
        "required": ["recipient", "file"],
    }
    risk = RiskLevel.MEDIUM
    category = "communication"
    timeout_seconds = 60.0

    def __init__(self, *args: Any, keys: Callable[..., None] = press,
                 put_file: Callable[[str], None] = set_clipboard_file,
                 read_clip: Callable[[], str] = clipboard_text,
                 put_text: Callable[[str], None] = set_clipboard_text,
                 find: Optional[Callable[[str], Optional[Path]]] = None,
                 preview_s: float = 2.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.keys = keys
        self.put_file = put_file
        self.read_clip = read_clip
        self.put_text = put_text
        self.preview_s = preview_s
        if find is None:
            from .computer.open_targets import find_recent_file as find
        self.find = find

    def _in_front(self) -> bool:
        return "whatsapp" in self.title().lower()

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        wanted = _path_in(args.get("file"))
        path = self.find(wanted) if wanted else None
        if path is None:
            return ToolResult.failure(self.name, f"I could not find the file {wanted!r}, so nothing was sent")
        size = path.stat().st_size
        if size > MAX_BYTES:
            return ToolResult.failure(self.name, f"{path.name} is {size // 2**20} MB; I won't send that without asking")
        found, why = self._number_for(str(args.get("recipient") or ""))
        if found is None:
            return ToolResult.failure(self.name, why)
        name, digits = found
        marker = f"File: {path.name}"
        url = f"whatsapp://send?phone={digits}&text={quote(marker)}"
        if ctx.dry_run:
            return ToolResult.success(self.name, output={"file": str(path), "recipient": name},
                                      observation=f"would send {path.name} to {name}")

        await asyncio.to_thread(self.opener, url)
        deadline = time.monotonic() + self.wait_s
        while not self._in_front():
            if time.monotonic() > deadline:
                return ToolResult.failure(self.name, f"WhatsApp did not come to the front - {path.name} NOT sent")
            await asyncio.sleep(self.poll_s)

        # The marker in the focused box is the proof that this number's chat,
        # and no other, has the keyboard. Without it, nothing is pressed.
        deadline = time.monotonic() + self.confirm_s
        while True:
            await asyncio.sleep(self.poll_s)
            if not self._in_front():
                return ToolResult.failure(self.name, f"focus left WhatsApp - {path.name} NOT sent")
            if _same_text(await asyncio.to_thread(self.compose), marker):
                break
            if time.monotonic() > deadline:
                return ToolResult.failure(
                    self.name, f"I couldn't confirm {name}'s chat is open, so I did NOT attach anything")

        saved = await asyncio.to_thread(self.read_clip)
        try:
            # The file goes on the clipboard, read back and checked, BEFORE any
            # key: if that fails, Ctrl+V would paste whatever was there before
            # (on 2026-10-08 that was an API key) - so nothing is pressed.
            try:
                await asyncio.to_thread(self.put_file, str(path))
            except Exception as e:
                return ToolResult.failure(self.name, f"couldn't put {path.name} on the clipboard ({e}); nothing was pasted or sent")
            await asyncio.to_thread(self.keys, VK_CONTROL, VK_A)
            await asyncio.to_thread(self.keys, VK_BACK)
            if not self._in_front():
                return ToolResult.failure(self.name, f"focus left WhatsApp - {path.name} NOT sent")
            await asyncio.to_thread(self.keys, VK_CONTROL, VK_V)
            await asyncio.sleep(self.preview_s)  # WhatsApp shows the file's preview
            if not self._in_front():
                return ToolResult.failure(self.name, f"focus left WhatsApp - {path.name} NOT sent")
            await asyncio.to_thread(self.keys, VK_RETURN)
            await asyncio.sleep(min(1.0, self.preview_s))
        finally:
            await asyncio.to_thread(self.put_text, saved)

        logger.info(f"whatsapp: sent file {path.name} to {name} (+{digits[:4]}...)")
        return ToolResult.success(
            self.name,
            output={"recipient": name, "file": str(path), "bytes": size},
            observation=f"Sent {path.name} to {name} on WhatsApp",
        )
