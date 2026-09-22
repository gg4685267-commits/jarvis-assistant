"""`python -m jarvis.selfaudit` - score the system, and optionally close gaps.

    python -m jarvis.selfaudit                 # score and show the gaps
    python -m jarvis.selfaudit --full          # include the 70s test probe
    python -m jarvis.selfaudit --json          # machine-readable, for CI
    python -m jarvis.selfaudit --upgrade       # apply what it may (needs --yes)
    python -m jarvis.selfaudit --history       # score over time

Exits non-zero when the score is below target, so CI can gate on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .criteria import Cost
from .gaps import plan, projected, rank, reachable_unattended
from .loop import LoopSettings, SelfUpgradeLoop
from .scorer import DEFAULT_GOAL, DEFAULT_TARGET, Scorer

_BAR = 28


def _bar(score: float, scale: float) -> str:
    filled = int(round(score / scale * _BAR)) if scale else 0
    return "#" * filled + "." * (_BAR - filled)


def _print_card(card, verbose: bool = True) -> None:
    print()
    print(f"  SCORE  {card.score:.2f} / {card.scale:.0f}   [{_bar(card.score, card.scale)}]")
    print(f"         target {card.target:.0f}   goal {card.goal:.0f}", end="")
    if card.perfect:
        print("   -- at goal")
    elif card.below_target:
        print(f"   -- {card.target - card.score:.2f} below target")
    else:
        print(f"   -- above target, {card.goal - card.score:.2f} from goal")
    print()

    print("  BY LEVEL")
    for level, slot in card.by_level().items():
        print(
            f"    L{level:<3} {slot['score']:>5.1f}%   "
            f"{slot['earned']:.2f}/{slot['possible']:.2f} pts   "
            f"({int(slot['n'])} criteria)"
        )
    print()

    if not verbose:
        return

    failing = card.failing
    if failing:
        print(f"  FAILING ({len(failing)})")
        for r in failing:
            print(f"    [{r.id}] L{r.criterion.level} {r.criterion.name}  -{r.shortfall:.2f}")
            print(f"          {r.measurement.evidence}")
        print()

    unknown = card.unknown
    if unknown:
        print(f"  UNKNOWN - excluded from the denominator ({len(unknown)})")
        for r in unknown:
            print(f"    [{r.id}] {r.criterion.name}: {r.measurement.evidence}")
        print()

    if card.skipped:
        print(f"  SKIPPED - too slow for this run ({len(card.skipped)})")
        print(f"    {', '.join(c.id for c in card.skipped)}   (use --full)")
        print()


def _print_plan(card) -> None:
    buckets = plan(card)
    ceiling = reachable_unattended(card)

    print("  WHAT CLOSES THE GAP, highest leverage first")
    print()
    for label, key in (
        ("AUTOMATIC - the loop can do these itself", "automatic"),
        ("PROPOSALS - need your yes; they edit source", "proposals"),
        ("HUMAN ONLY - no code closes these", "manual"),
    ):
        items = buckets[key]
        if not items:
            continue
        print(f"  {label}  ({len(items)})")
        for g in items:
            print(
                f"    [{g.id}] {g.name}  -{g.shortfall:.2f} pts  "
                f"{g.effort.value}  (leverage {g.leverage:.2f})"
            )
            print(f"          {g.remedy}")
        print()

    print(f"  Unattended ceiling: {ceiling:.2f} / {card.scale:.0f}")
    if ceiling < card.goal:
        need = buckets["manual"]
        print(
            f"  Reaching {card.goal:.0f} needs {len(need)} human decision(s). "
            "No amount of code closes them:"
        )
        for g in need[:5]:
            print(f"    - {g.name}: {g.remedy.split('.')[0]}.")
    print()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="jarvis.selfaudit",
        description="Score this system against its own definition of done.",
    )
    ap.add_argument("--full", action="store_true",
                    help="include slow probes (runs the whole suite)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--upgrade", action="store_true",
                    help="close the gaps the loop is permitted to close")
    ap.add_argument("--yes", action="store_true",
                    help="arm autonomy for this run; required by --upgrade")
    ap.add_argument("--target", type=float, default=DEFAULT_TARGET)
    ap.add_argument("--goal", type=float, default=DEFAULT_GOAL)
    ap.add_argument("--history", action="store_true", help="show score over time")
    ap.add_argument("--root", type=str, default=None)
    args = ap.parse_args(argv)

    root = Path(args.root) if args.root else None
    max_cost = Cost.SLOW if args.full else Cost.MEDIUM
    scorer = Scorer(root=root, target=args.target, goal=args.goal)

    if args.history:
        rows = scorer.history()
        if not rows:
            print("no history yet; run the scorer at least once")
            return 0
        for row in rows:
            import datetime

            when = datetime.datetime.fromtimestamp(row["at"]).strftime("%Y-%m-%d %H:%M")
            print(f"  {when}   {row['score']:>6.2f} / 20   "
                  f"failing: {len(row.get('failing', []))}")
        return 0

    if args.upgrade:
        if not args.yes:
            print(
                "--upgrade needs --yes. It writes new files (a backup, a CI "
                "workflow, an evals scaffold). It never edits existing source."
            )
            return 2
        settings = LoopSettings(
            autonomous_enabled=True,
            target=args.target,
            goal=args.goal,
            max_cost=max_cost,
            require_green=args.full,
        )
        loop = SelfUpgradeLoop(root=root, settings=settings, scorer=scorer)
        cycle = loop.run()
        if args.json:
            print(json.dumps(cycle.to_dict(), indent=2))
            return 0 if not cycle.before.below_target else 1
        _print_card(cycle.before, verbose=False)
        print(f"  APPLIED ({len(cycle.applied)})")
        for a in cycle.applied:
            print(f"    [{a.gap_id}] {a.action}: {a.detail}")
            for c in a.created:
                print(f"          + {c}")
        if not cycle.applied:
            print("    nothing - every remaining gap needs a person")
        print()
        if cycle.after:
            print(f"  RESCORED  {cycle.before.score:.2f} -> {cycle.after.score:.2f} "
                  f"({cycle.gained:+.2f})")
            print()
        if cycle.blocked_by_human:
            print(f"  BLOCKED ON YOU ({len(cycle.blocked_by_human)})")
            for g in cycle.blocked_by_human:
                print(f"    [{g.id}] {g.name}  -{g.shortfall:.2f}")
                print(f"          {g.remedy}")
            print()
        for note in cycle.notes:
            print(f"  note: {note}")
        return 0 if not (cycle.after or cycle.before).below_target else 1

    card = scorer.run(max_cost=max_cost)
    scorer.record(card)
    if args.json:
        payload = card.to_dict()
        payload["plan"] = {
            k: [
                {"id": g.id, "name": g.name, "shortfall": g.shortfall,
                 "effort": g.effort.value, "remedy": g.remedy}
                for g in v
            ]
            for k, v in plan(card).items()
        }
        payload["reachable_unattended"] = reachable_unattended(card)
        print(json.dumps(payload, indent=2))
        return 0 if not card.below_target else 1

    _print_card(card)
    _print_plan(card)
    return 0 if not card.below_target else 1


if __name__ == "__main__":
    sys.exit(main())
