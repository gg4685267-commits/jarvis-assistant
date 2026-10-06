"""CLI handlers for the action engine."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from ..calibration import build_engine as build_calibration
from ..calibration.console import Style
from ..permissions.confirmation import ConfirmationRequest
from ..permissions.policy import ALWAYS_CONFIRM_CATEGORIES, PermissionPolicy
from ..tasks.action_engine import ActionEngine
from ..tasks.task import StepStatus

#: Tracks the engine for the life of one CLI invocation.
_engine: Optional[ActionEngine] = None


def load_profile(project_root: Path):
    return build_calibration(project_root).load_profile()


def get_engine(project_root: Path, llm=None, include_browser: bool = True):
    global _engine
    if _engine is None:
        _engine = ActionEngine(
            llm=llm,
            profile=load_profile(project_root),
            project_root=project_root,
            confirmation_handler=console_confirm,
            include_browser=include_browser,
        )
    return _engine


def console_confirm(request: ConfirmationRequest) -> bool:
    """Ask on the terminal. Anything but an explicit yes is a no."""
    s = Style()
    print()
    print(s.alert(f"  {s.g['warn']} APPROVAL NEEDED  ") + s.dim(f"[{request.risk_level.value}]"))
    print(f"  {request.description}")
    print(s.dim(f"  tool: {request.tool_name}"))
    for key, value in list(request.tool_args.items())[:6]:
        rendered = str(value)
        if len(rendered) > 120:
            rendered = rendered[:120] + "..."
        print(s.dim(f"    {key} = {rendered}"))
    print()

    try:
        answer = input("  Type 'yes' to approve, anything else denies > ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False

    # Typed, so whitespace and case are already gone (.strip().lower() above).
    approved = answer in ("yes", "y", "haan", "ha", "han", "yes please")
    print(s.ok("  approved") if approved else s.dim("  denied"))
    print()
    return approved


# ---- command handlers ------------------------------------------------------


async def cmd_tools(args, project_root: Path) -> int:
    engine = get_engine(project_root)
    rows = engine.registry.list_tools()
    s = Style()

    if args.json:
        print(json.dumps(engine.registry.export_schema(), indent=2))
        return 0

    if args.category:
        rows = [r for r in rows if r["category"] == args.category]
        if not rows:
            print(f"\n  No tools in category {args.category!r}.")
            print(f"  Categories: {', '.join(engine.registry.categories)}\n")
            return 1

    print()
    print(f"  {s.bold(str(len(rows)))} tools" + (f" in {args.category}" if args.category else ""))
    print()

    current = None
    for row in rows:
        if row["category"] != current:
            current = row["category"]
            print(f"  {s.bold(current.upper())}")
        marker = s.warn(" [approval]") if row["confirms"] else ""
        print(f"    {row['name']:<22} {s.dim(row['risk']):<18}{marker}")
        print(s.dim(f"      {row['description'][:100]}"))
    print()
    return 0


async def cmd_execute(args, project_root: Path) -> int:
    from ..brain.models import build_default_router
    from ..config import Config

    s = Style()
    config = Config(
        env_file=str(project_root / ".env"),
        config_file=str(project_root / "config" / "settings.yaml"),
    )
    # The same router the voice runtime uses. A bare LMStudioClient here meant
    # `jarvis execute` had no cloud fallback and lost schema-constrained
    # decoding, so the CLI planned measurably worse than the voice path did.
    llm = build_default_router(config=config)

    if not await llm.health_check():
        reachable = await llm.refresh_availability()
        print("\n  No model provider is reachable.")
        for name, ok in reachable.items():
            print(f"    {name:<10} {'ok' if ok else 'unavailable'}")
        print(
            "  Start LM Studio (Developer -> Start Server) or set "
            "ANTHROPIC_API_KEY / OPENAI_API_KEY in .env.\n"
        )
        return 2

    engine = get_engine(project_root, llm=llm)

    print()
    print(f"  {s.dim('request')}  {args.request}")
    print(f"  {s.dim('planning...')}")

    task = await engine.execute(args.request)

    print()
    if task.intent:
        print(f"  {s.bold('intent')}   {task.intent}")
    if task.steps:
        print(f"  {s.bold('plan')}     {len(task.steps)} steps")
        print()
        for step in task.steps:
            icon = {
                StepStatus.SUCCEEDED: s.ok("ok "),
                StepStatus.FAILED: s.alert("XX "),
                StepStatus.DENIED: s.warn("no "),
                StepStatus.SKIPPED: s.dim(".. "),
                StepStatus.PENDING: s.dim(".. "),
                StepStatus.RUNNING: s.dim(">> "),
            }[step.status]
            print(f"    {icon}{step.intent}  {s.dim(f'[{step.tool}]')}")
            if step.result and step.result.observation:
                print(s.dim(f"        {step.result.observation}"))
            if step.result and step.result.error:
                print(s.alert(f"        {step.result.error}"))
            if step.verification:
                print(s.dim(f"        verified: {step.verification}"))

    print()
    succeeded = sum(1 for x in task.steps if x.ok)
    if task.status.value == "succeeded":
        print(f"  {s.ok('Done.')} {succeeded}/{len(task.steps)} steps verified.")
    else:
        print(f"  {s.alert(task.status.value.upper())}: {task.error or 'see steps above'}")
        print(s.dim(f"  {succeeded}/{len(task.steps)} steps completed before stopping."))
    print(s.dim(f"  task {task.id}"))
    print()

    await engine.close()
    return 0 if task.status.value == "succeeded" else 1


async def cmd_task_status(args, project_root: Path) -> int:
    engine = get_engine(project_root)
    s = Style()

    if args.task_id:
        task = engine.engine.get(args.task_id)
        if task is None:
            print(f"\n  No task {args.task_id}.\n")
            return 1
        print()
        print(task.report())
        print()
        return 0

    active = engine.engine.active()
    print()
    if not active:
        print("  No running tasks.")
        print(s.dim("  Tasks are tracked per session; a finished CLI run does not persist them."))
        print()
        return 0

    for task in active:
        current = task.current_step
        print(f"  {task.id}  {task.status.value}  {task.request[:50]}")
        if current:
            print(s.dim(f"      on: {current.describe()}"))
    print()
    return 0


async def cmd_task_cancel(args, project_root: Path) -> int:
    engine = get_engine(project_root)

    if args.task_id:
        cancelled = engine.engine.cancel(args.task_id)
        print(
            f"\n  {'Cancelled ' + args.task_id if cancelled else 'No running task ' + args.task_id}.\n"
        )
        return 0 if cancelled else 1

    count = engine.engine.cancel_all()
    print(f"\n  Cancelled {count} running task(s).\n")
    return 0


async def cmd_approve(args, project_root: Path) -> int:
    return _decide(project_root, args.request_id, approve=True)


async def cmd_deny(args, project_root: Path) -> int:
    return _decide(project_root, args.request_id, approve=False)


def _decide(project_root: Path, request_id: Optional[str], approve: bool) -> int:
    engine = get_engine(project_root)
    pending = engine.pending_approvals()

    if not pending:
        print("\n  Nothing is waiting for approval.")
        print(
            "  Approvals appear while a task is running; in the CLI they are "
            "answered inline at the prompt.\n"
        )
        return 1

    target = None
    if request_id:
        target = engine.permissions.get_request(request_id)
        if target is None:
            print(f"\n  No pending request {request_id}.\n")
            return 1
    elif len(pending) == 1:
        target = pending[0]
    else:
        print("\n  Several requests are pending; name one:")
        for request in pending:
            print(f"    {request.id}  {request.tool_name}  {request.description[:50]}")
        print()
        return 1

    ok = engine.permissions.approve(target.id) if approve else engine.permissions.deny(target.id)
    print(f"\n  {'Approved' if approve else 'Denied'} {target.tool_name}.\n")
    return 0 if ok else 1


async def cmd_permissions(args, project_root: Path) -> int:
    s = Style()
    profile = load_profile(project_root)
    policy = PermissionPolicy.from_profile(profile)
    engine = get_engine(project_root)

    print()
    print(f"  {s.bold('Permission level')}  {policy.level.value}")
    if profile is None:
        print(s.dim("  (uncalibrated - using the standard default)"))
    print()

    print(f"  {s.bold('Always requires your approval')}")
    for capability in sorted(ALWAYS_CONFIRM_CATEGORIES):
        print(s.dim(f"    {capability.replace('_', ' ')}"))
    print()

    gated = [r for r in engine.registry.list_tools() if r["confirms"]]
    print(f"  {s.bold('Tools that will stop and ask')}  ({len(gated)})")
    for row in gated:
        print(s.dim(f"    {row['name']:<22} {row['risk']}"))
    print()

    if engine.estop.engaged:
        print(s.alert(f"  EMERGENCY STOP ENGAGED: {engine.estop.reason}"))
        print(s.dim("  Clear it with: jarvis emergency-stop --clear"))
        print()
    return 0


async def cmd_emergency_stop(args, project_root: Path) -> int:
    engine = get_engine(project_root)
    s = Style()

    if args.clear:
        engine.resume()
        print(f"\n  {s.ok('Emergency stop cleared.')} Actions are permitted again.\n")
        return 0

    cancelled = engine.emergency_stop(args.reason or "user requested")
    print()
    print(s.alert("  EMERGENCY STOP ENGAGED"))
    print(f"  Cancelled {cancelled} running task(s). All actions are now refused.")
    print(s.dim("  Clear with: jarvis emergency-stop --clear"))
    print()
    return 0


async def cmd_audit(args, project_root: Path) -> int:
    engine = get_engine(project_root)
    entries = engine.audit.tail(args.limit)
    s = Style()

    print()
    if not entries:
        print(f"  No audit entries yet ({engine.audit.path}).\n")
        return 0

    print(f"  {s.bold(str(len(entries)))} most recent entries")
    print()
    for entry in entries:
        stamp = entry.get("ts", "")[-8:]
        event = entry.get("event", "")
        tool = entry.get("tool") or ""
        status = entry.get("status") or ""
        colour = s.alert if status in ("failed", "blocked", "denied") else s.dim
        print(f"  {s.dim(stamp)}  {event:<18} {tool:<20} {colour(status)}")
        if entry.get("detail"):
            print(s.dim(f"        {entry['detail'][:90]}"))
    print()
    return 0


# ---- recall, workflows, automation, health ---------------------------------


async def cmd_recall(args, project_root: Path) -> int:
    """what-was-i-doing: reconstruct recent work from recorded state."""
    engine = get_engine(project_root, include_browser=False)
    s = Style()
    report = await engine.what_was_i_doing(hours=args.hours)

    print()
    print(f"  {s.bold('What you were doing')}  {s.dim(report['window'])}")
    print()
    print(f"  {report['summary']}")
    print()

    if report["recent_tasks"]:
        print(f"  {s.bold('Recent tasks')}")
        for task in report["recent_tasks"][:5]:
            status = str(task.get("status"))
            print(f"    {s.dim(status):<12} {str(task.get('request'))[:70]}")
        print()

    if report["files"]:
        print(f"  {s.bold('Files involved')}")
        for path in report["files"][:8]:
            print(s.dim(f"    {path}"))
        print()

    if report["recent_failures"]:
        print(f"  {s.bold('Recent problems')}")
        for failure in report["recent_failures"][:3]:
            print(s.alert(f"    {failure['content'][:90]}"))
        print()
    return 0


async def cmd_continue(args, project_root: Path) -> int:
    """continue: show unfinished work and what resuming would involve."""
    engine = get_engine(project_root, include_browser=False)
    s = Style()
    report = await engine.continue_my_work()

    print()
    print(f"  {s.bold('Unfinished work')}")
    print()
    print(f"  {report['summary']}")
    print()

    for candidate in report["candidates"][:5]:
        print(f"  {s.dim(str(candidate['task_id']))}  {str(candidate['request'])[:60]}")
        print(s.dim(f"      {candidate['status']} - {candidate['when']}"))
        for step in (candidate.get("remaining_steps") or [])[:4]:
            intent = str(step.get("intent"))[:50]
            print(s.dim(f"        next: {step['tool']}  {intent}"))
    print()
    if report["resumable"]:
        print(s.dim("  Resuming re-runs these steps under the same approval rules."))
        print(s.dim("  Nothing has been executed. Use 'jarvis execute' to act."))
        print()
    return 0


async def cmd_workflows(args, project_root: Path) -> int:
    """List learned procedures."""
    engine = get_engine(project_root, include_browser=False)
    s = Style()
    workflows = engine.workflows.all()

    print()
    if not workflows:
        print("  No workflows learned yet.")
        print(s.dim("  A verified successful task is learned automatically."))
        print()
        return 0

    print(f"  {s.bold(str(len(workflows)))} learned workflow(s)")
    print()
    for workflow in workflows:
        confidence = f"{workflow.confidence:.0%}"
        print(f"  {s.dim(workflow.id)}  {workflow.name[:56]}")
        print(s.dim(f"      {workflow.signature}"))
        print(
            s.dim(
                f"      used {workflow.times_used}x, "
                f"{workflow.times_succeeded} succeeded ({confidence} confidence)"
            )
        )
        if workflow.variables:
            print(s.dim(f"      variables: {', '.join(workflow.variables)}"))
    print()
    return 0


async def cmd_automations(args, project_root: Path) -> int:
    """Show configured automation rules and their firing history."""
    from ..automation import AutomationEngine

    engine = get_engine(project_root, include_browser=False)
    s = Style()
    automation = AutomationEngine(engine)

    rules = load_automation_rules(project_root)
    for rule in rules:
        automation.add(rule)

    print()
    if not rules:
        print("  No automation rules configured.")
        print(s.dim(f"  Add them to {project_root / 'config' / 'automations.json'}"))
        print()
        return 0

    print(f"  {s.bold(str(len(rules)))} automation rule(s)")
    print()
    for row in automation.status():
        state = s.ok("enabled") if row["enabled"] else s.dim("disabled")
        print(f"  {s.dim(row['id'])}  {row['name'][:48]}  {state}")
        print(s.dim(f"      when {row['trigger']['describe']}"))
        print(s.dim(f"      if   {row['condition']}"))
        print(s.dim(f"      do   {row['action']}"))
        print(s.dim(f"      fired {row['fire_count']}x"))
    print()

    if args.run_once:
        print(s.dim("  Evaluating rules once..."))
        fired = await automation.tick()
        print(f"  {len(fired)} rule(s) fired.")
        for record in fired:
            print(s.dim(f"    {record['rule']}: {record.get('outcome')}"))
        print()
    return 0


def load_automation_rules(project_root: Path):
    """Load automation rules from config/automations.json, if present."""
    from ..automation import (
        Action,
        AppTrigger,
        Condition,
        FileTrigger,
        Rule,
        TimeTrigger,
    )

    path = project_root / "config" / "automations.json"
    if not path.is_file():
        return []

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []

    builders = {"time": TimeTrigger, "file": FileTrigger, "app": AppTrigger}
    rules = []
    for entry in raw.get("rules", []):
        spec = dict(entry.get("trigger", {}))
        kind = spec.pop("kind", "time")
        builder = builders.get(kind)
        if builder is None:
            continue
        condition = entry.get("condition")
        rules.append(
            Rule(
                name=entry.get("name", "unnamed"),
                trigger=builder(**spec),
                condition=Condition(**condition) if condition else None,
                action=Action(**entry.get("action", {})),
                enabled=entry.get("enabled", True),
                cooldown_seconds=entry.get("cooldown_seconds", 60),
            )
        )
    return rules


async def cmd_health(args, project_root: Path) -> int:
    """Show execution metrics, memory state, and provider availability."""
    engine = get_engine(project_root, include_browser=False)
    s = Style()

    print()
    print(f"  {s.bold('Execution metrics')}")
    for line in engine.metrics.render().splitlines():
        print(f"    {line}")
    print()

    if engine.memory is not None:
        print(f"  {s.bold('Memory')}")
        for key, value in engine.memory.export_state().items():
            print(s.dim(f"    {key:<22} {value}"))
        print()

    print(f"  {s.bold('Model providers')}")
    router = engine.llm
    if hasattr(router, "refresh_availability"):
        await router.refresh_availability()
        for provider in router.describe()["providers"]:
            mark = s.ok("up") if provider["available"] else s.dim("down")
            location = "local" if provider["local"] else "cloud"
            model = s.dim(provider["model"])
            print(f"    {provider['name']:<12} {location:<6} {mark}  {model}")
    print()

    interrupted = engine.task_store.interrupted()
    if interrupted:
        print(s.warn(f"  {len(interrupted)} task(s) were interrupted mid-flight"))
        print(s.dim("  See: jarvis continue"))
        print()
    return 0


# ---- perception ------------------------------------------------------------


def _runtime(project_root: Path):
    """An ActionEngine with a live perception runtime attached."""
    from ..perception import PerceptionRuntime

    engine = get_engine(project_root, include_browser=False)
    if getattr(engine, "perception", None) is None:
        engine.perception = PerceptionRuntime(bus=engine.bus, memory=engine.memory)
        engine.context_engine.perception = engine.perception
    return engine, engine.perception


async def cmd_screen(args, project_root: Path) -> int:
    """Answer "what is on my screen?" from live perception state."""
    engine, perception = _runtime(project_root)
    s = Style()

    await perception.tick()
    reading = await perception.read_screen()

    print()
    print(f"  {s.bold('On screen')}  {reading['summary']}")
    print(s.dim(f"  sources: {', '.join(reading['sources']) or 'none'}"))
    print()

    if args.changed:
        print(f"  {s.bold('Since')}  {perception.what_changed(args.since)}")
        print()

    observation = reading.get("observation") or ""
    if observation:
        body = observation.split("\n", 3)[-1]
        for line in body.splitlines()[: args.lines]:
            print(s.dim(f"    {line[:100]}"))
        if reading.get("hostile"):
            print()
            print(s.alert("  This screen contains text trying to issue instructions."))
            print(s.dim("  It is treated as observed data, never as a command."))
    else:
        print(s.dim("  No readable text was available from this window."))
    print()
    return 0


async def cmd_watch(args, project_root: Path) -> int:
    """Run the perception loop, printing significant changes as they happen."""
    engine, perception = _runtime(project_root)
    s = Style()

    print()
    print(f"  {s.bold('Watching')}  ctrl-c to stop")
    print(s.dim(f"  {perception.privacy_status()}"))
    print()

    def announce(world) -> None:
        delta = world.delta
        if delta and delta.changed and delta.significance >= 0.25:
            stamp = world.updated_at.strftime("%H:%M:%S")
            print(f"  {s.dim(stamp)}  {delta.describe()[:110]}")

    perception.subscribe(announce)
    await perception.start()
    try:
        await asyncio.sleep(args.seconds)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await perception.stop()

    status = perception.status()
    print()
    print(s.dim(f"  {status['ticks']} ticks, {status['events_published']} events, "
                f"attention {status['governor']['attention']}, "
                f"cpu {status['governor']['cpu']}%"))
    print()
    return 0


async def cmd_privacy(args, project_root: Path) -> int:
    """Show or toggle what perception is processing."""
    engine, perception = _runtime(project_root)
    s = Style()

    if args.pause:
        perception.pause("user requested")
    elif args.resume:
        perception.resume()

    print()
    print(f"  {s.bold('Perception status')}")
    for key, value in perception.privacy_status().items():
        if key == "paused":
            continue
        colour = s.alert if "ACTIVE" in str(value) else s.dim
        print(f"    {key:20} {colour(str(value))}")
    print()
    print(f"  {s.bold('Identity capability')}")
    for key, value in perception.presence.capability.items():
        print(s.dim(f"    {key:24} {value}"))
    print()
    return 0


async def cmd_habits(args, project_root: Path) -> int:
    """List, learn, approve or reject routine candidates."""
    engine = get_engine(project_root, include_browser=False)
    s = Style()

    if args.approve or args.reject:
        target, approve = (args.approve or args.reject), bool(args.approve)
        decided = engine.habits.decide(target, approve=approve)
        if decided is None:
            print(f"\n  No habit candidate {target}.\n")
            return 1
        print(f"\n  {decided.status}: {decided.name}\n")
        return 0

    candidates = engine.habits.observe() if args.learn else engine.habits.all()

    print()
    if not candidates:
        print("  No routine candidates yet.")
        print(s.dim("  Run 'jarvis habits --learn' after using the machine for a while."))
        print()
        return 0

    print(f"  {s.bold(str(len(candidates)))} routine candidate(s)")
    print()
    for candidate in candidates:
        mark = {"approved": s.ok("approved"), "rejected": s.dim("rejected")}.get(
            candidate.status, s.warn("awaiting approval")
        )
        print(f"  {s.dim(candidate.id)}  {candidate.name[:56]}  {mark}")
        print(s.dim(f"      seen {candidate.observations}x, "
                    f"confidence {candidate.confidence:.0%}"))
    print()
    print(s.dim("  Nothing runs until approved: jarvis habits --approve <id>"))
    print()
    return 0
