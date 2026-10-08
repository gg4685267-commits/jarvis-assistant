"""The Windows clipboard, written only when the write can be read back.

On 2026-10-08 a WhatsApp send put text on the clipboard through
`powershell -Command "Set-Clipboard -Value $args[0]" <text>`. `-Command`
ignores trailing arguments, so the clipboard never changed - and Ctrl+V
pasted what was already there, which was the user's API key, into a
friend's message box. The send's own check refused to press Enter, and the
box was cleared, but the paste itself must never happen again.

So: the native clipboard API (pywin32), and every write is read back and
compared. A clipboard that does not hold exactly what was meant raises
ClipboardError, and callers paste nothing.
"""

from __future__ import annotations

import struct
import time
from typing import Iterable, List, Optional, Tuple


class ClipboardError(RuntimeError):
    """The clipboard could not be set to exactly the intended content."""


def _open(retries: int = 10, delay_s: float = 0.05) -> None:
    import win32clipboard

    for attempt in range(retries):
        try:
            win32clipboard.OpenClipboard()
            return
        except Exception:  # another program holds it for a moment
            if attempt == retries - 1:
                raise ClipboardError("the clipboard is busy")
            time.sleep(delay_s)


def get_text() -> Optional[str]:
    """Text on the clipboard, or None when it holds no text."""
    import win32clipboard

    _open()
    try:
        if win32clipboard.IsClipboardFormatAvailable(win32clipboard.CF_UNICODETEXT):
            return win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT)
        return None
    finally:
        win32clipboard.CloseClipboard()


def get_files() -> Tuple[str, ...]:
    import win32clipboard
    import win32con

    _open()
    try:
        if win32clipboard.IsClipboardFormatAvailable(win32con.CF_HDROP):
            return tuple(win32clipboard.GetClipboardData(win32con.CF_HDROP))
        return ()
    finally:
        win32clipboard.CloseClipboard()


def dropfiles(paths: Iterable[str]) -> bytes:
    """CF_HDROP payload: a DROPFILES header, then wide, double-NUL-ended paths."""
    header = struct.pack("<IiiII", 20, 0, 0, 0, 1)  # pFiles=20, pt=(0,0), fNC=0, fWide=1
    names = "\0".join(str(p) for p in paths) + "\0\0"
    return header + names.encode("utf-16-le")


def _normal(text: Optional[str]) -> str:
    # Windows may store \n as \r\n; nothing else may differ.
    return (text or "").replace("\r\n", "\n")


def set_text(text: str) -> None:
    import win32clipboard

    _open()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32clipboard.CF_UNICODETEXT, text)
    finally:
        win32clipboard.CloseClipboard()
    if _normal(get_text()) != _normal(text):
        raise ClipboardError("the clipboard did not take the text")


def set_files(paths: List[str]) -> None:
    import win32clipboard
    import win32con

    _open()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32con.CF_HDROP, dropfiles(paths))
    finally:
        win32clipboard.CloseClipboard()
    got = [p.lower() for p in get_files()]
    if got != [str(p).lower() for p in paths]:
        raise ClipboardError("the clipboard did not take the file")


def restore_text(text: Optional[str]) -> None:
    """Put the user's earlier text back; empty the clipboard if there was none,
    so nothing we placed there stays behind."""
    if text:
        set_text(text)
        return
    import win32clipboard

    _open()
    try:
        win32clipboard.EmptyClipboard()
    finally:
        win32clipboard.CloseClipboard()
