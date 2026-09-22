"""`python -m jarvis.phone_link` - prove the reader extracts context passively.

Open Phone Link, make sure your phone is connected, then run this. It performs
one bounded read-only scrape and prints what it saw - window, backend, latency,
the content lines, the parsed notifications, and the interaction events it would
hand the graph. It presses nothing and sends nothing; the whole point is that a
scrape has no side effect on the phone or the app.

With no Phone Link window open (or no UIA backend), it says so plainly rather
than pretending - the same honesty the rest of the phone stack holds to.
"""

from __future__ import annotations

import json
import sys
import time

from .reader import PhoneLinkReader


def main() -> int:
    reader = PhoneLinkReader()

    print("Phone Link reader - passive UIA context extraction (read-only)")
    print("-" * 62)
    print(f"UIA backend         : {reader.backend}")
    print(f"UIA available       : {reader.available()}")

    if not reader.available():
        print("\nNo UIA backend is available on this machine, so there is nothing")
        print("to read. On Windows, install one of: comtypes, pywinauto, or the")
        print("uiautomation package. This is read-only either way - it can never")
        print("drive the phone.")
        return 1

    # Two scrapes: the second exercises the cached window title, so its latency
    # is the steady-state cost the design optimises for.
    first = reader.snapshot()
    t0 = time.perf_counter()
    second = reader.snapshot()
    warm_ms = (time.perf_counter() - t0) * 1000

    print(f"Window resolved     : {second.window_title!r}")
    print(f"First scrape        : {first.scrape_ms:.1f} ms")
    print(f"Cached-title scrape : {warm_ms:.1f} ms")

    if not second.window_title:
        print(f"\n{second.describe()}")
        print("Open Phone Link and connect your phone, then re-run.")
        return 1

    print(f"\nContent lines ({len(second.content_lines)}):")
    for line in second.content_lines[:40]:
        print(f"  | {line}")

    notes = reader.notifications(second)
    print(f"\nParsed notifications ({len(notes)}, heuristic, low-confidence):")
    for note in notes:
        print(f"  - [{note.app}] {note.sender}: {note.preview}  (conf {note.confidence})")

    events = reader.to_events(second)
    print(f"\nInteraction events it would emit ({len(events)}):")
    for event in events:
        print(f"  * {event.describe()}")

    print("\nSafety check: this run pressed nothing and sent nothing.")
    print(json.dumps(reader.snapshot_dict(), ensure_ascii=False)[:200] + " ...")
    return 0


if __name__ == "__main__":  # pragma: no cover - entry point
    sys.exit(main())
