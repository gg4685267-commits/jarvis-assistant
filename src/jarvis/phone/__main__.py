"""`python -m jarvis.phone` - set the phone leg up, and prove it works.

§29 asks for a startup self-check that names the exact remedy when something
fails. This is that check as a command, so it can be run before trusting
anything: `--describe` walks the chain, `--call` places one real call with
full verification, `--watch` streams what the phone reports.

Why a CLI at all, when `PhoneBridge.health()` exists: the same reason
`tools/whatsapp.py` has one. The bridge's assumptions about an external system
should be *checkable by a person* before the assistant depends on them, and a
loud mismatch at setup beats a quiet one at call time.

Nothing here is imported by the runtime.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Optional, Sequence

from ..interaction.graph import InteractionGraph
from ..notifications.pipeline import NotificationPipeline
from .adb import find_adb
from .bridge import PhoneBridge
from .calls import CallFastLane, CallProfile
from .protocol import CommandKind

SETUP = """
Setting up the phone bridge
---------------------------

1. Install Android platform-tools (this gives you `adb`):
     https://developer.android.com/tools/releases/platform-tools
   Unzip it and either put the folder on PATH, or set ADB_PATH to adb.exe.

2. On the phone: Settings > About phone > tap "Build number" seven times,
   then Settings > System > Developer options > USB debugging = ON.

3. Plug the phone in with a data cable. Unlock it. Tap "Allow" on the
   "Allow USB debugging?" prompt and tick "Always allow from this computer".

4. Check it:  python -m jarvis.phone --describe

Optional, to go wireless once USB works:
     adb tcpip 5555
     adb connect <phone-ip>:5555

What this grants: anything `adb shell` can do, which is a great deal. It is
the same access Android Studio has. Revoke it from Developer options >
"Revoke USB debugging authorisations".
"""


def _describe(bridge: PhoneBridge, as_json: bool) -> int:
    report = bridge.health()
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.healthy else 1

    from ..speech.status import diagnostics_line

    print("\nPhone bridge diagnostics")
    print("-" * 52)
    for check in report.checks:
        marker = "  " if "NOT" not in check and "no " not in check.lower() else "! "
        print(f"{marker}{check}")
    print("-" * 52)
    print(diagnostics_line(report))
    if report.remedy:
        print(f"\nRemedy: {report.remedy}")
    if not report.adb_present:
        print(SETUP)
    return 0 if report.healthy else 1


def _call(
    bridge: PhoneBridge,
    number: str,
    *,
    speaker: bool,
    mute: bool,
    profile: Optional[CallProfile] = None,
) -> int:
    """Place one real call and print the whole state machine.

    Deliberately requires an explicit number rather than resolving a contact:
    a setup command that guesses who to ring is not a setup command.

    `profile` is injectable so the tests can use short timeouts. Without it a
    failing dial spends the full six-second window spinning, which turns one
    test into the slowest in the suite.
    """
    if profile is None:
        profile = CallProfile(speaker=speaker, mute=mute)
    else:
        profile = CallProfile(
            speaker=speaker,
            mute=mute,
            dial_timeout=profile.dial_timeout,
            answer_timeout=profile.answer_timeout,
        )
    lane = CallFastLane(bridge, profile=profile)
    print(f"\nCalling {number} ...")
    attempt = lane.call(f"cli call {number}", number=number, name=number)

    print("\nExecution timeline")
    print("-" * 68)
    for line in attempt.timeline():
        print("  " + line)
    print("-" * 68)
    print(f"outcome : {attempt.outcome.value}")
    print(f"stage   : {attempt.stage.value}")
    if attempt.detail:
        print(f"detail  : {attempt.detail}")
    print("\nlatency (ms):")
    for name, value in attempt.spans.items():
        print(f"  {name:22s} {value:9.3f}")
    print(f"  {'TOTAL':22s} {attempt.total_ms:9.3f}")
    print(f"\n{lane.say(attempt)}")
    return 0 if attempt.ok else 1


def _watch(bridge: PhoneBridge, seconds: float) -> int:
    """Stream what the phone reports. §6's event pipeline, visible."""
    graph = bridge.graph or InteractionGraph()
    bridge.graph = graph

    def show(event) -> None:
        stamp = time.strftime("%H:%M:%S")
        print(f"  {stamp}  {event.describe()}")

    bridge.subscribe(show)
    if not bridge.start_events():
        print("could not start the event pump; run --describe first")
        return 1

    print(f"\nWatching the phone for {seconds:.0f}s. Ctrl-C to stop.\n")
    try:
        time.sleep(seconds)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.stop_events()

    print("\nContext slots now:")
    for name, description in graph.snapshot()["slots"].items():
        if description:
            print(f"  {name:28s} {description}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jarvis.phone",
        description="Set up and verify the JARVIS phone bridge.",
    )
    parser.add_argument("--describe", action="store_true", help="run the §29 health chain")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--setup", action="store_true", help="print setup instructions")
    parser.add_argument("--call", metavar="NUMBER", help="place one verified test call")
    parser.add_argument("--no-speaker", action="store_true", help="do not enable speakerphone")
    parser.add_argument("--no-mute", action="store_true", help="do not mute the microphone")
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="stream phone events")
    parser.add_argument(
        "--dial-timeout", type=float, default=None,
        help="seconds to wait for the phone to leave IDLE (default 6)",
    )
    parser.add_argument(
        "--answer-timeout", type=float, default=None,
        help="seconds to wait for an answer before stopping at 'ringing' (default 45)",
    )
    parser.add_argument("--serial", help="target a specific device serial")
    parser.add_argument("--connect", metavar="HOST:PORT", help="adb connect first")
    args = parser.parse_args(argv)

    if args.setup:
        print(SETUP)
        return 0

    if find_adb() is None and not args.json:
        print("adb is not installed or not on PATH.")
        print(SETUP)
        return 1

    from .adb import AdbClient

    bridge = PhoneBridge(
        AdbClient(serial=args.serial),
        graph=InteractionGraph(),
        notifications=NotificationPipeline(),
    )

    try:
        if args.connect:
            result = bridge.adb.connect_wireless(args.connect)
            print(result.text or result.stderr)

        if args.call:
            if _describe(bridge, as_json=False) != 0:
                print("\nRefusing to dial: the bridge is not healthy.")
                return 1
            profile = None
            if args.dial_timeout is not None or args.answer_timeout is not None:
                default = CallProfile()
                profile = CallProfile(
                    dial_timeout=args.dial_timeout or default.dial_timeout,
                    answer_timeout=args.answer_timeout or default.answer_timeout,
                )
            return _call(
                bridge,
                args.call,
                speaker=not args.no_speaker,
                mute=not args.no_mute,
                profile=profile,
            )

        if args.watch:
            return _watch(bridge, args.watch)

        return _describe(bridge, as_json=args.json)
    finally:
        bridge.close()


if __name__ == "__main__":  # pragma: no cover - entry point
    sys.exit(main())
