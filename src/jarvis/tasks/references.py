"""Let a step use what an earlier step found.

Until now every argument in a plan was a literal, so the model had to know the
whole answer before anything ran. Asked to find the biggest PDF in Downloads it
emitted `search_files` three times with three different hopeful expectations,
because there was no way to say "and now look at what that returned". Any task
of the form *find X, then do something with X* was unreachable.

A step argument may now contain `{{step2.output}}`, resolved against the steps
that already ran. The syntax is deliberately unlike anything in `PLACEHOLDER`:
a reference is a real value that has not arrived yet, and must not be mistaken
for a model inventing a path.

Supported forms::

    {{step1.output}}            the whole output
    {{step1.observation}}       the short factual statement
    {{step1.output.summary}}    a key inside a dict output
    {{step1.error}}             why it failed

Two resolution modes, and the difference matters. When an argument is *exactly*
one reference the referenced value is substituted whole, so a list stays a list
for a tool whose schema expects one. When a reference is embedded in a longer
string it is rendered as text, because that is the only thing it can be.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("jarvis.references")

#: `{{step3.output.name}}` - one-based step number, then a dotted path.
REFERENCE = re.compile(
    r"\{\{\s*step(?P<step>\d+)\s*\.\s*(?P<path>[a-zA-Z_][a-zA-Z0-9_.]*)\s*\}\}"
)

#: A rendered reference is fed to a model or a tool argument, so it cannot be
#: allowed to grow without bound.
MAX_RENDERED_CHARS = 8000


class ReferenceError(Exception):
    """Raised when a reference cannot be resolved to a real value."""


def has_reference(value: Any) -> bool:
    """Whether this value mentions an earlier step at all."""
    return isinstance(value, str) and bool(REFERENCE.search(value))


def referenced_steps(args: Dict[str, Any]) -> List[int]:
    """One-based step numbers an argument set depends on, in order."""
    found: List[int] = []
    for value in args.values():
        if isinstance(value, str):
            for match in REFERENCE.finditer(value):
                number = int(match.group("step"))
                if number not in found:
                    found.append(number)
    return sorted(found)


def render(value: Any) -> str:
    """Turn a resolved value into text a model or a tool can read."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    elif isinstance(value, (int, float, bool)):
        text = str(value)
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) > MAX_RENDERED_CHARS:
        text = text[:MAX_RENDERED_CHARS] + f"... [{len(text)} chars total]"
    return text


def _walk(value: Any, path: List[str]) -> Any:
    """Follow a dotted path into a nested result, or fail saying where."""
    current = value
    for index, key in enumerate(path):
        if isinstance(current, dict):
            if key not in current:
                available = ", ".join(sorted(current)[:8]) or "nothing"
                raise ReferenceError(
                    f"no {'.'.join(path[: index + 1])!r} in that result "
                    f"(it has: {available})"
                )
            current = current[key]
        elif isinstance(current, (list, tuple)) and key.isdigit():
            position = int(key)
            if position >= len(current):
                raise ReferenceError(
                    f"that result has only {len(current)} item(s), "
                    f"so there is no index {position}"
                )
            current = current[position]
        else:
            raise ReferenceError(
                f"cannot look up {key!r} inside a {type(current).__name__}"
            )
    return current


def _lookup(steps: List[Any], number: int, path: str) -> Any:
    """Resolve one `stepN.path` against the steps that have already run."""
    if number < 1 or number > len(steps):
        raise ReferenceError(
            f"step {number} does not exist (the plan has {len(steps)} steps)"
        )

    step = steps[number - 1]
    result = getattr(step, "result", None)
    if result is None:
        raise ReferenceError(f"step {number} has not run yet")

    parts = path.split(".")
    head, rest = parts[0], parts[1:]

    if head == "output":
        if not result.ok:
            raise ReferenceError(
                f"step {number} failed, so it produced no output "
                f"({result.error or 'no detail'})"
            )
        return _walk(result.output, rest)
    if head == "observation":
        return _walk(result.observation, rest)
    if head == "error":
        return _walk(result.error, rest)
    if head == "status":
        return result.status.value

    raise ReferenceError(
        f"{head!r} is not something a step exposes; "
        "use output, observation, error or status"
    )


def resolve_value(value: Any, steps: List[Any]) -> Any:
    """Substitute every reference in one argument value."""
    if not isinstance(value, str):
        return value

    whole = REFERENCE.fullmatch(value.strip())
    if whole is not None:
        # The argument is nothing but a reference, so hand over the real value
        # rather than a description of it. A tool expecting a list of paths
        # gets a list of paths.
        return _lookup(steps, int(whole.group("step")), whole.group("path"))

    def substitute(match: re.Match) -> str:
        found = _lookup(steps, int(match.group("step")), match.group("path"))
        return render(found)

    return REFERENCE.sub(substitute, value)


def resolve(args: Dict[str, Any], steps: List[Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """Resolve every reference in an argument set.

    Returns the resolved arguments and, when something could not be resolved,
    a plain-language reason. The reason is returned rather than raised so the
    engine can fail the step with a message the recovery planner can act on,
    which is more useful than an exception nobody reads.
    """
    resolved: Dict[str, Any] = {}
    for key, value in args.items():
        try:
            resolved[key] = resolve_value(value, steps)
        except ReferenceError as e:
            return args, f"argument {key!r} refers to an earlier step: {e}"
    return resolved, None


def renumber_references(args: Dict[str, Any], mapping: Dict[int, int]) -> Dict[str, Any]:
    """Rewrite step numbers after a plan is renumbered.

    Pruning removes steps and renumbers the rest, which would leave every
    reference pointing at whatever now occupies that position. `mapping` is
    old one-based number -> new one-based number; a reference to a step that
    no longer exists is left untouched, so it fails loudly at execution rather
    than silently reading the wrong step.
    """

    def rewrite(match: re.Match) -> str:
        old = int(match.group("step"))
        new = mapping.get(old, old)
        return "{{step%d.%s}}" % (new, match.group("path"))

    return {
        key: (REFERENCE.sub(rewrite, value) if isinstance(value, str) else value)
        for key, value in args.items()
    }
