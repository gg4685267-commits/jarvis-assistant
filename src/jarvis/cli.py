"""JARVIS command line.

    jarvis calibrate        run first-run calibration
    jarvis recalibrate      redo calibration, optionally one section
    jarvis show-profile     print what JARVIS knows about you
    jarvis update-profile   change a single value
    jarvis reset-profile    discard the profile (history is kept)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from .calibration import build_engine
from .calibration.console import (
    ConsoleReviewer,
    Style,
    enable_utf8_output,
    render_profile,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _engine():
    return build_engine(PROJECT_ROOT)


def _coerce(raw: str):
    """Interpret a CLI value as JSON where possible, else keep it a string."""
    lowered = raw.strip().lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return raw


async def cmd_calibrate(args) -> int:
    engine = _engine()
    style = Style()

    if not engine.needs_calibration() and not args.force:
        print()
        print("  Already calibrated. Use 'recalibrate' to redo it, or --force.")
        print()
        return 1

    reviewer = ConsoleReviewer(style=style, animate=not args.no_animate)
    reviewer.banner(profile_exists=False)

    result = await engine.calibrate(reviewer)
    reviewer.summary(result.profile, result)
    return 1 if result.aborted else 0


async def cmd_recalibrate(args) -> int:
    engine = _engine()
    reviewer = ConsoleReviewer(animate=not args.no_animate)
    reviewer.banner(profile_exists=True)

    try:
        result = await engine.recalibrate(reviewer, section=args.section)
    except ValueError as e:
        print(f"\n  {e}\n")
        return 2

    reviewer.summary(result.profile, result)
    return 1 if result.aborted else 0


async def cmd_show_profile(args) -> int:
    profile = _engine().load_profile()
    if profile is None:
        print("\n  No profile yet. Run 'jarvis calibrate' first.\n")
        return 1

    if args.json:
        print(profile.model_dump_json(indent=2))
    else:
        render_profile(profile)
    return 0


async def cmd_update_profile(args) -> int:
    engine = _engine()
    try:
        profile = engine.update(args.section, args.key, _coerce(args.value))
    except ValueError as e:
        print(f"\n  {e}\n")
        return 2

    value = profile.get(args.section, args.key)
    print(f"\n  {args.section}.{args.key} = {value!r}   (profile v{profile.version})\n")
    return 0


async def cmd_reset_profile(args) -> int:
    engine = _engine()

    if not args.yes:
        print("\n  This discards your calibrated profile.")
        print("  A copy is archived and can be recovered from data/profile/history/.")
        try:
            answer = input("  Type 'reset' to confirm > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            answer = ""
        if answer != "reset":
            print("\n  Cancelled. Nothing changed.\n")
            return 1

    if engine.reset():
        print("\n  Profile reset. Run 'jarvis calibrate' to set it up again.\n")
        return 0

    print("\n  No profile to reset.\n")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jarvis", description="JARVIS assistant")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    calibrate = sub.add_parser("calibrate", help="run first-run calibration")
    calibrate.add_argument("--force", action="store_true", help="recalibrate even if done")
    calibrate.add_argument("--no-animate", action="store_true")
    calibrate.set_defaults(func=cmd_calibrate)

    recalibrate = sub.add_parser("recalibrate", help="redo calibration")
    recalibrate.add_argument(
        "--section", help="only this section, e.g. voice, security, environment"
    )
    recalibrate.add_argument("--no-animate", action="store_true")
    recalibrate.set_defaults(func=cmd_recalibrate)

    show = sub.add_parser("show-profile", help="print the stored profile")
    show.add_argument("--json", action="store_true", help="raw JSON")
    show.set_defaults(func=cmd_show_profile)

    update = sub.add_parser("update-profile", help="change one value")
    update.add_argument("section")
    update.add_argument("key")
    update.add_argument("value")
    update.set_defaults(func=cmd_update_profile)

    reset = sub.add_parser("reset-profile", help="discard the profile")
    reset.add_argument("--yes", action="store_true", help="skip the confirmation")
    reset.set_defaults(func=cmd_reset_profile)

    _add_action_commands(sub)
    return parser


def _add_action_commands(sub) -> None:
    """Action-engine commands. Handlers live in jarvis.commands.actions."""
    from .commands import actions

    def bind(handler):
        async def wrapped(args):
            return await handler(args, PROJECT_ROOT)

        return wrapped

    tools = sub.add_parser("tools", help="list everything JARVIS can do")
    tools.add_argument("--category", help="filter by category")
    tools.add_argument("--json", action="store_true")
    tools.set_defaults(func=bind(actions.cmd_tools))

    execute = sub.add_parser("execute", help="carry out a natural-language task")
    execute.add_argument("request", help='e.g. "open notepad and type hello"')
    execute.set_defaults(func=bind(actions.cmd_execute))

    task = sub.add_parser("task", help="inspect or cancel running tasks")
    task_sub = task.add_subparsers(dest="task_command", required=True)

    status = task_sub.add_parser("status", help="show running tasks")
    status.add_argument("task_id", nargs="?", help="specific task")
    status.set_defaults(func=bind(actions.cmd_task_status))

    cancel = task_sub.add_parser("cancel", help="cancel a running task")
    cancel.add_argument("task_id", nargs="?", help="specific task, or all")
    cancel.set_defaults(func=bind(actions.cmd_task_cancel))

    approve = sub.add_parser("approve", help="approve a pending action")
    approve.add_argument("request_id", nargs="?")
    approve.set_defaults(func=bind(actions.cmd_approve))

    deny = sub.add_parser("deny", help="deny a pending action")
    deny.add_argument("request_id", nargs="?")
    deny.set_defaults(func=bind(actions.cmd_deny))

    permissions = sub.add_parser("permissions", help="show the permission policy")
    permissions.set_defaults(func=bind(actions.cmd_permissions))

    estop = sub.add_parser("emergency-stop", help="halt all actions immediately")
    estop.add_argument("--clear", action="store_true", help="lift the stop")
    estop.add_argument("--reason", help="why")
    estop.set_defaults(func=bind(actions.cmd_emergency_stop))

    audit = sub.add_parser("audit", help="show the action log")
    audit.add_argument("--limit", type=int, default=30)
    audit.set_defaults(func=bind(actions.cmd_audit))

    recall = sub.add_parser(
        "what-was-i-doing", help="reconstruct what you were working on"
    )
    recall.add_argument("--hours", type=int, default=12)
    recall.set_defaults(func=bind(actions.cmd_recall))

    resume = sub.add_parser("continue", help="show unfinished work")
    resume.set_defaults(func=bind(actions.cmd_continue))

    workflows = sub.add_parser("workflows", help="list learned procedures")
    workflows.set_defaults(func=bind(actions.cmd_workflows))

    automations = sub.add_parser("automations", help="show automation rules")
    automations.add_argument(
        "--run-once", action="store_true", help="evaluate every rule once now"
    )
    automations.set_defaults(func=bind(actions.cmd_automations))

    health = sub.add_parser("health", help="metrics, memory, and providers")
    health.set_defaults(func=bind(actions.cmd_health))

    screen = sub.add_parser("screen", help="what is on screen right now")
    screen.add_argument("--changed", action="store_true", help="also say what changed")
    screen.add_argument("--since", type=float, default=60.0)
    screen.add_argument("--lines", type=int, default=15)
    screen.set_defaults(func=bind(actions.cmd_screen))

    watch = sub.add_parser("watch", help="run the perception loop and report changes")
    watch.add_argument("--seconds", type=float, default=30.0)
    watch.set_defaults(func=bind(actions.cmd_watch))

    privacy = sub.add_parser("privacy", help="what perception is processing")
    privacy.add_argument("--pause", action="store_true", help="stop all perception")
    privacy.add_argument("--resume", action="store_true")
    privacy.set_defaults(func=bind(actions.cmd_privacy))

    habits = sub.add_parser("habits", help="routine candidates learned from usage")
    habits.add_argument("--learn", action="store_true", help="scan recent activity now")
    habits.add_argument("--approve", metavar="ID")
    habits.add_argument("--reject", metavar="ID")
    habits.set_defaults(func=bind(actions.cmd_habits))


def main(argv=None) -> int:
    enable_utf8_output()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return asyncio.run(args.func(args))
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main())
