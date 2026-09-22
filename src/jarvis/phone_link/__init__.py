"""Read-only Phone Link context, via Windows UIA. No ADB, no writes.

`reader` walks the Phone Link window's accessibility tree and turns the text
already on screen into interaction events - the honest way to use "my phone is
mirrored on the PC" without an API that does not exist. It can read; it cannot
send a message or place a call, by construction. For actually *acting* on the
phone, that is the ADB bridge in `jarvis.phone`; this is the passive twin.
"""

from __future__ import annotations

from .reader import (
    DEFAULT_MAX_ITEMS,
    WINDOW_TITLES,
    PhoneLinkNotification,
    PhoneLinkReader,
    PhoneLinkSnapshot,
    ScrapedLine,
)

__all__ = [
    "PhoneLinkReader",
    "PhoneLinkSnapshot",
    "PhoneLinkNotification",
    "ScrapedLine",
    "WINDOW_TITLES",
    "DEFAULT_MAX_ITEMS",
]
