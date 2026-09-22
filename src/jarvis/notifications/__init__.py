"""Reading the phone's notifications without becoming noise.

`parser` reads one notification for who it is from and what kind it is.
`dedup` stops the same thing being said twice, which matters because
`dumpsys` re-reports everything still on the shade. `classifier` decides how
much it is worth interrupting for, and `pipeline` runs the three in the one
order that does not corrupt the classifier's memory - see its docstring.
"""

from __future__ import annotations

from .classifier import (
    Classification,
    Mode,
    NotificationClassifier,
    Priority,
    at_least,
)
from .dedup import DedupVerdict, Deduplicator, fingerprint
from .parser import Category, ParsedNotification, parse
from .pipeline import Announcement, NotificationPipeline

__all__ = [
    "parse",
    "ParsedNotification",
    "Category",
    "Deduplicator",
    "DedupVerdict",
    "fingerprint",
    "NotificationClassifier",
    "Classification",
    "Priority",
    "Mode",
    "at_least",
    "NotificationPipeline",
    "Announcement",
]
