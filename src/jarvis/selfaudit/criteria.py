"""What "good" actually means, expressed as probes that run.

The self-improvement loop in `jarvis.optimize.self_improve` can make a
registered function faster and prove it did. What it cannot do is tell you the
system is at 17 out of 20, because nothing in this project has ever defined
20. It optimizes a gradient with no notion of a target.

This module is that definition. Every criterion here is a *mechanized probe* -
a thing that runs and returns a number - never a judgement. If a criterion
cannot be checked by executing something, it does not belong in this file,
because a score assembled from opinions is a score that drifts.

Three rules the probes follow, and they are the whole reason to trust the
number:

1. **Absence is measured, not assumed.** "No CI" is `not (root/".github").exists()`,
   not a memory of there being no CI.
2. **Unknown is a distinct outcome from zero.** A probe that cannot run (the
   tool is missing, the network is down) returns `Measurement.unknown()`, which
   is excluded from the denominator rather than scored as failure. Scoring an
   unmeasurable thing as 0 makes the total a lie in the pessimistic direction,
   which is no better than lying optimistically.
3. **Expensive probes are opt-in.** Running the full suite costs 70 seconds. A
   scorer that takes 70 seconds is a scorer nobody runs, so `Cost.SLOW` probes
   are skipped unless asked for, and their absence is reported rather than
   silently treated as a pass.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("jarvis.selfaudit.criteria")

#: Repository root, derived from this file's location rather than the cwd, so
#: the scorer measures the project it ships inside and not wherever it was run.
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Cost(str, Enum):
    """How expensive a probe is to run."""

    FAST = "fast"      # filesystem / grep, milliseconds
    MEDIUM = "medium"  # spawns a process, seconds
    SLOW = "slow"      # runs the suite, over a minute


class Autonomy(str, Enum):
    """How far the upgrade loop may go to close this gap unattended.

    Deliberately conservative, and deliberately aligned with the boundaries
    already enforced in `optimize.self_improve`: nothing here may edit existing
    source without a human, because an autonomous system that rewrites its own
    working code is the failure mode the whole project is built to avoid.
    """

    #: Report only. The fix needs a decision a machine should not make.
    OBSERVE = "observe"
    #: Creates a NEW file that changes no existing behaviour (a CI workflow, a
    #: coverage config, a backup). Eligible for unattended application when the
    #: master switch is on and the suite is green.
    ADDITIVE = "additive"
    #: Edits existing source. Always a proposal, never unattended.
    MUTATING = "mutating"
    #: Touches a protected capability. Never automated under any configuration.
    SACRED = "sacred"


@dataclass(frozen=True)
class Measurement:
    """One probe's result.

    `score` is 0.0-1.0. `known` False means the probe could not run and this
    criterion is excluded from the denominator entirely.
    """

    score: float
    evidence: str
    known: bool = True

    @staticmethod
    def passed(evidence: str) -> "Measurement":
        return Measurement(1.0, evidence)

    @staticmethod
    def failed(evidence: str) -> "Measurement":
        return Measurement(0.0, evidence)

    @staticmethod
    def partial(score: float, evidence: str) -> "Measurement":
        return Measurement(max(0.0, min(1.0, score)), evidence)

    @staticmethod
    def unknown(evidence: str) -> "Measurement":
        return Measurement(0.0, evidence, known=False)


@dataclass(frozen=True)
class Criterion:
    """One mechanized definition of "good"."""

    id: str
    level: int
    name: str
    weight: float
    cost: Cost
    autonomy: Autonomy
    probe: Callable[[Path], Measurement]
    remedy: str
    #: Set when the remedy is something this system can write itself.
    remedy_action: Optional[str] = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _git(root: Path, *args: str, timeout: float = 15.0) -> Optional[str]:
    """Run a git command, or None when git is unavailable or fails."""
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug(f"git {args} failed: {e}")
        return None
    if out.returncode != 0:
        return None
    return out.stdout


#: The scorer's own package. Excluded from capability greps because this file
#: states, in plain English, the name of every capability it looks for - so a
#: naive grep over src/ finds "reranking" in the remedy text for the criterion
#: that checks for reranking, and the criterion passes by describing itself.
#: That is not a hypothetical: C11 passed spuriously from the moment it was
#: written until this exclusion was added, inflating every score by 0.75.
SELF_PACKAGE = ("jarvis", "selfaudit")


def _py_files(
    root: Path, sub: str = "src", exclude_self: bool = False
) -> List[Path]:
    base = root / sub
    if not base.exists():
        return []
    files = [p for p in base.rglob("*.py") if "__pycache__" not in p.parts]
    if exclude_self:
        files = [
            p for p in files
            if not all(part in p.parts for part in SELF_PACKAGE)
        ]
    return files


def _grep_count(root: Path, pattern: str, sub: str = "src") -> int:
    """Count matches in the system, never in the description of the system."""
    rx = re.compile(pattern, re.IGNORECASE)
    return sum(
        len(rx.findall(_read(p)))
        for p in _py_files(root, sub, exclude_self=True)
    )


# ---------------------------------------------------------------------------
# Level 1 - Foundation
# ---------------------------------------------------------------------------


def probe_deps_pinned(root: Path) -> Measurement:
    req = root / "requirements.txt"
    if not req.exists():
        return Measurement.failed("requirements.txt is absent")
    lines = [
        ln.strip()
        for ln in _read(req).splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines:
        return Measurement.failed("requirements.txt declares nothing")
    pinned = [ln for ln in lines if "==" in ln]
    ratio = len(pinned) / len(lines)
    return Measurement.partial(
        ratio, f"{len(pinned)}/{len(lines)} dependencies pinned with =="
    )


def probe_deps_installed(root: Path) -> Measurement:
    req = root / "requirements.txt"
    if not req.exists():
        return Measurement.unknown("no requirements.txt to check against")
    # Map the handful of distributions whose import name differs.
    alias = {
        "pyyaml": "yaml",
        "python-dotenv": "dotenv",
        "pymupdf": "fitz",
        "pywin32": "win32api",
        "pillow": "PIL",
        "pysilero-vad": "pysilero_vad",
        "faster-whisper": "faster_whisper",
    }
    missing: List[str] = []
    checked = 0
    for ln in _read(req).splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        dist = re.split(r"[<>=!\[]", ln)[0].strip().lower()
        if not dist:
            continue
        module = alias.get(dist, dist.replace("-", "_"))
        checked += 1
        try:
            if importlib.util.find_spec(module) is None:
                missing.append(dist)
        except (ImportError, ValueError):
            missing.append(dist)
    if checked == 0:
        return Measurement.unknown("no parsable dependencies")
    if missing:
        return Measurement.partial(
            1.0 - len(missing) / checked,
            f"declared but not importable: {', '.join(sorted(missing))}",
        )
    return Measurement.passed(f"all {checked} declared dependencies import")


def probe_no_empty_packages(root: Path) -> Measurement:
    src = root / "src" / "jarvis"
    if not src.exists():
        return Measurement.unknown("src/jarvis is absent")
    empty = []
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        if d.name == "__pycache__":
            continue
        code = sum(
            len(_read(p).strip()) for p in d.glob("*.py")
        )
        if code == 0:
            empty.append(d.name)
    if empty:
        return Measurement.failed(
            f"empty package directories read as capability: {', '.join(empty)}"
        )
    return Measurement.passed("no empty package directories")


# ---------------------------------------------------------------------------
# Level 2 - Core functionality
# ---------------------------------------------------------------------------


def probe_tests_green(root: Path) -> Measurement:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    try:
        out = subprocess.run(
            ["python", "-m", "pytest", "tests", "-q", "--no-header"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=900,
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return Measurement.unknown(f"could not run the suite: {e}")
    tail = (out.stdout or "").strip().splitlines()
    summary = tail[-1] if tail else "no output"
    if out.returncode == 0:
        return Measurement.passed(summary)
    return Measurement.failed(f"suite is RED: {summary}")


def probe_no_bare_except(root: Path) -> Measurement:
    n = 0
    for p in _py_files(root):
        n += len(re.findall(r"^\s*except\s*:", _read(p), re.MULTILINE))
    if n:
        return Measurement.failed(f"{n} bare 'except:' handlers")
    return Measurement.passed("zero bare except handlers")


def probe_no_dead_code(root: Path) -> Measurement:
    """Symbols that are built, tested, and reached by nothing that ships."""
    watched = ["PriorityScheduler"]
    dead = []
    for symbol in watched:
        in_src = any(
            symbol in _read(p)
            for p in _py_files(root)
            if "scheduler" not in p.parts[-2:]
        )
        defined = any(f"class {symbol}" in _read(p) for p in _py_files(root))
        if defined and not in_src:
            dead.append(symbol)
    if dead:
        return Measurement.failed(
            f"defined but called by nothing in src/: {', '.join(dead)}"
        )
    return Measurement.passed("no watched symbol is orphaned")


# ---------------------------------------------------------------------------
# Level 3 - Data and knowledge
# ---------------------------------------------------------------------------


def probe_schema_versioned(root: Path) -> Measurement:
    stores = [p for p in _py_files(root) if "_init_db" in _read(p)]
    if not stores:
        return Measurement.unknown("no store with _init_db found")
    versioned = [p for p in stores if "schema_version" in _read(p)]
    return Measurement.partial(
        len(versioned) / len(stores),
        f"{len(versioned)}/{len(stores)} stores carry a schema_version",
    )


def probe_backup_exists(root: Path) -> Measurement:
    """A backup that is absent, stale, or on the same disk is not a backup.

    The same-disk case is scored deliberately: a snapshot under the project
    survives a bad `git clean` or a wrong checkout, which is the most *likely*
    way this work gets lost, and does nothing at all about the drive failing,
    which is the most *total* way. Full credit requires a destination outside
    the project tree, and the partial score exists so the number cannot go
    green on a half-measure.
    """
    marker = root / ".selfaudit" / "last_backup.json"
    if not marker.exists():
        return Measurement.failed(
            "no backup has ever been recorded for data/ and logs/"
        )
    try:
        payload = json.loads(_read(marker))
        age_days = (time.time() - float(payload.get("at", 0))) / 86400
    except (ValueError, TypeError):
        return Measurement.failed("backup marker is unreadable")

    offsite = bool(payload.get("offsite"))
    where = payload.get("path", "unknown")

    if age_days > 7:
        return Measurement.partial(
            0.3, f"last backup was {age_days:.0f} days ago ({where})"
        )
    if not offsite:
        return Measurement.partial(
            0.6,
            f"snapshot is {age_days:.1f} days old but lives on the same disk "
            f"({where}); survives a bad checkout, not a drive failure",
        )
    return Measurement.passed(f"off-disk backup {age_days:.1f} days old ({where})")


# ---------------------------------------------------------------------------
# Level 4 - AI and intelligence
# ---------------------------------------------------------------------------


def probe_model_reachable(root: Path) -> Measurement:
    """Any provider at all. This is the blocker that gates four levels."""
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        if os.environ.get(key):
            return Measurement.passed(f"{key} is set")
    env_file = root / ".env"
    if env_file.exists():
        text = _read(env_file)
        for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
            if re.search(rf"^{key}=\S+", text, re.MULTILINE):
                return Measurement.passed(f"{key} present in .env")
    # Local last, because it costs a socket.
    import urllib.error
    import urllib.request

    # Both local servers JARVIS can use. Checking only LM Studio reported "no
    # provider" for weeks while Ollama was serving qwen3:8b to the planner.
    servers = (
        ("LM Studio", os.environ.get("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")),
        ("Ollama", os.environ.get("JARVIS_OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")),
    )
    errors, empty = [], []
    for label, base in servers:
        base = base.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=2) as r:
                payload = json.load(r)
        except (urllib.error.URLError, OSError, ValueError) as e:
            errors.append(f"{label}: {type(e).__name__}")
            continue
        ids = [m.get("id") for m in payload.get("data", []) if "embed" not in str(m.get("id", ""))]
        if ids:
            return Measurement.passed(f"{label} serving {ids[0]}")
        empty.append(label)
    if empty:
        return Measurement.partial(0.4, f"{', '.join(empty)} up but serving no chat model")
    return Measurement.failed(
        f"no provider reachable ({'; '.join(errors)}); the planner cannot run"
    )


def probe_real_embedder(root: Path) -> Measurement:
    """A hashed bag-of-words is a fallback, not semantic memory."""
    try:
        from ..memory import embeddings  # noqa: PLC0415 - optional at import time
    except ImportError as e:
        return Measurement.unknown(f"embeddings module unavailable: {e}")
    if os.environ.get(getattr(embeddings, "OFFLINE_ENV", "JARVIS_OFFLINE")):
        return Measurement.unknown("offline mode forced; probe would be a lie")
    try:
        embedder = embeddings.build_embedder()
    except Exception as e:  # noqa: BLE001 - a probe must never raise
        return Measurement.unknown(f"embedder probe failed: {e}")
    name = getattr(embedder, "name", "unknown")
    if name == "hashing":
        return Measurement.failed(
            "active embedder is 'hashing' - a 512-dim hashed bag of words, "
            "not a neural embedding"
        )
    return Measurement.passed(f"active embedder is '{name}'")


# ---------------------------------------------------------------------------
# Level 5 - Advanced intelligence
# ---------------------------------------------------------------------------


def _capability_probe(pattern: str, label: str) -> Callable[[Path], Measurement]:
    def probe(root: Path) -> Measurement:
        n = _grep_count(root, pattern)
        if n:
            return Measurement.passed(f"{label}: {n} references in src/")
        return Measurement.failed(f"{label}: zero references in src/")

    return probe


# ---------------------------------------------------------------------------
# Level 6 - User experience
# ---------------------------------------------------------------------------


def probe_accessibility(root: Path) -> Measurement:
    app = root / "src" / "jarvis" / "ui" / "app" / "src"
    if not app.exists():
        return Measurement.unknown("no frontend source tree")
    jsx = list(app.glob("*.jsx"))
    if not jsx:
        return Measurement.unknown("no JSX files")
    hits = sum(
        len(re.findall(r"aria-|role=|alt=|tabIndex", _read(p))) for p in jsx
    )
    lines = sum(len(_read(p).splitlines()) for p in jsx)
    # One accessibility affordance per 40 lines of JSX is a modest bar.
    target = max(1, lines // 40)
    return Measurement.partial(
        min(1.0, hits / target),
        f"{hits} accessibility attributes across {lines} LOC of JSX "
        f"(bar: {target})",
    )


def probe_frontend_tests(root: Path) -> Measurement:
    app = root / "src" / "jarvis" / "ui" / "app"
    if not app.exists():
        return Measurement.unknown("no frontend")
    found = [
        p
        for p in app.rglob("*.test.*")
        if "node_modules" not in p.parts
    ]
    found += [p for p in app.rglob("*.spec.*") if "node_modules" not in p.parts]
    if found:
        return Measurement.passed(f"{len(found)} frontend test files")
    return Measurement.failed("zero tests against the frontend source")


# ---------------------------------------------------------------------------
# Level 7 - Security and trust
# ---------------------------------------------------------------------------


def probe_no_secrets(root: Path) -> Measurement:
    rx = re.compile(
        r"(sk-[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_\-]{20,}"
        r"|api_key\s*=\s*[\"'][A-Za-z0-9]{16,}[\"'])"
    )
    hits = []
    for p in _py_files(root) + list((root / "config").glob("*")):
        if p.is_file() and rx.search(_read(p)):
            hits.append(str(p.relative_to(root)))
    if hits:
        return Measurement.failed(f"possible secret in: {', '.join(hits)}")
    return Measurement.passed("no secret literal in src/ or config/")


def probe_ws_origin_check(root: Path) -> Measurement:
    server = root / "src" / "jarvis" / "ui" / "server.py"
    if not server.exists():
        return Measurement.unknown("no HUD server")
    text = _read(server)
    if not re.search(r"websocket", text, re.IGNORECASE):
        return Measurement.unknown("no websocket endpoint")
    if re.search(r"origin", text, re.IGNORECASE):
        return Measurement.passed("the websocket endpoint inspects Origin")
    return Measurement.failed(
        "websocket has no Origin check; WebSockets bypass same-origin, so "
        "loopback binding does not prevent a cross-origin read"
    )


def probe_context_fenced(root: Path) -> Measurement:
    """Everything observed must enter a prompt through the fence.

    The boundary in `perception/untrusted.py` is only as good as its weakest
    call site, and `context/engine.py` renders three collections into the
    prompt. One of them is already fenced; this checks the other two.
    """
    engine = root / "src" / "jarvis" / "context" / "engine.py"
    if not engine.exists():
        return Measurement.unknown("no context engine")
    text = _read(engine)
    collections = ["relevant_memories", "recent_events"]
    fenced = []
    for name in collections:
        block = re.search(
            rf"if self\.{name}:.*?(?=\n\s*if self\.|\n\s*return)", text, re.DOTALL
        )
        if block and "fence(" in block.group(0):
            fenced.append(name)
    if len(fenced) == len(collections):
        return Measurement.passed("every observed collection is fenced")
    unfenced = [c for c in collections if c not in fenced]
    return Measurement.partial(
        len(fenced) / len(collections),
        f"rendered into the prompt UNFENCED: {', '.join(unfenced)} - "
        "window titles are attacker-controllable and reach the planner",
    )


# ---------------------------------------------------------------------------
# Level 8 - Quality and evaluation
# ---------------------------------------------------------------------------


def probe_coverage_tooling(root: Path) -> Measurement:
    have = importlib.util.find_spec("pytest_cov") is not None
    if have:
        return Measurement.passed("pytest-cov is installed")
    return Measurement.failed(
        "pytest-cov absent; test COUNT is known and coverage is not"
    )


def probe_eval_dataset(root: Path) -> Measurement:
    for candidate in ("evals", "eval", "datasets"):
        d = root / candidate
        if d.exists() and any(d.iterdir()):
            n = len(list(d.rglob("*")))
            return Measurement.passed(f"{candidate}/ holds {n} entries")
    return Measurement.failed(
        "no evaluation dataset; no claim about intelligence is falsifiable"
    )


# ---------------------------------------------------------------------------
# Level 9 - Production and scale
# ---------------------------------------------------------------------------


def probe_git_remote(root: Path) -> Measurement:
    out = _git(root, "remote", "-v")
    if out is None:
        return Measurement.unknown("git is unavailable or this is not a repo")
    if out.strip():
        first = out.strip().splitlines()[0].split()[0]
        return Measurement.passed(f"remote configured: {first}")
    return Measurement.failed(
        "NO GIT REMOTE - the entire project exists on one disk"
    )


def probe_working_tree(root: Path) -> Measurement:
    out = _git(root, "status", "--porcelain")
    if out is None:
        return Measurement.unknown("git unavailable")
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if not lines:
        return Measurement.passed("working tree clean")
    modified = sum(1 for ln in lines if ln.startswith(" M") or ln.startswith("M"))
    untracked = sum(1 for ln in lines if ln.startswith("??"))
    loc = 0
    files = _git(root, "ls-files", "--others", "--exclude-standard")
    if files:
        for rel in files.splitlines():
            if rel.endswith(".py"):
                loc += len(_read(root / rel).splitlines())
    return Measurement.failed(
        f"{modified} modified, {untracked} untracked paths; "
        f"{loc} LOC of Python has never been committed"
    )


def probe_ci_present(root: Path) -> Measurement:
    for candidate in (
        ".github/workflows",
        ".gitlab-ci.yml",
        "Jenkinsfile",
        ".circleci",
    ):
        p = root / candidate
        if p.exists():
            if p.is_dir() and not any(p.iterdir()):
                continue
            return Measurement.passed(f"{candidate} present")
    return Measurement.failed(
        "no CI; the suite only runs when a human remembers"
    )


# ---------------------------------------------------------------------------
# Level 10 - Research and excellence
# ---------------------------------------------------------------------------


def probe_self_audit_runs(root: Path) -> Measurement:
    """The recursive base case: this system can measure itself."""
    return Measurement.passed(
        "the scorer executes and produces a number the loop can act on"
    )


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def default_criteria() -> List[Criterion]:
    """The shipped definition of 20/20.

    Weights are deliberately uneven. A missing backup and a missing model are
    not the same size of problem as missing reranking, and a score that treats
    them equally would send the loop to work on the wrong thing.
    """
    return [
        # --- Level 1 ---
        Criterion(
            "C01", 1, "Dependencies pinned", 1.0, Cost.FAST, Autonomy.MUTATING,
            probe_deps_pinned,
            "Pin every requirement with == or adopt a lockfile.",
        ),
        Criterion(
            "C02", 1, "Declared dependencies installed", 1.0, Cost.FAST,
            Autonomy.OBSERVE, probe_deps_installed,
            "Install the missing distribution, or drop it from requirements.txt "
            "if the code already works around its absence.",
        ),
        Criterion(
            "C03", 1, "No empty package directories", 0.5, Cost.FAST,
            Autonomy.MUTATING, probe_no_empty_packages,
            "Delete the empty packages, or implement them. An empty directory "
            "reads as capability that is not there.",
        ),
        # --- Level 2 ---
        Criterion(
            "C04", 2, "Test suite green", 3.0, Cost.SLOW, Autonomy.OBSERVE,
            probe_tests_green,
            "Fix the failing tests before anything else is attempted.",
        ),
        Criterion(
            "C05", 2, "No bare except handlers", 1.0, Cost.FAST,
            Autonomy.MUTATING, probe_no_bare_except,
            "Replace each bare except with the narrowest exception that path "
            "can actually raise.",
        ),
        Criterion(
            "C06", 2, "No orphaned subsystems", 0.5, Cost.FAST,
            Autonomy.MUTATING, probe_no_dead_code,
            "Wire the scheduler into ActionEngine.execute, or remove it.",
        ),
        # --- Level 3 ---
        Criterion(
            "C07", 3, "Stores carry a schema version", 1.0, Cost.FAST,
            Autonomy.MUTATING, probe_schema_versioned,
            "Add a schema_version column and a migration path to each store; "
            "without one the next schema change is destructive.",
        ),
        Criterion(
            "C08", 3, "Recent backup of data/ and logs/", 3.0, Cost.FAST,
            Autonomy.ADDITIVE, probe_backup_exists,
            "Snapshot data/ and logs/ somewhere off this disk. They are "
            "gitignored, so pushing to a remote does not cover them.",
            remedy_action="write_backup",
        ),
        # --- Level 4 ---
        Criterion(
            "C09", 4, "A model provider is reachable", 3.0, Cost.MEDIUM,
            Autonomy.OBSERVE, probe_model_reachable,
            "Start LM Studio with a chat model loaded, or set one API key in "
            ".env. Four levels are unverifiable until a model answers.",
        ),
        Criterion(
            "C10", 4, "Semantic memory uses real embeddings", 1.5, Cost.MEDIUM,
            Autonomy.OBSERVE, probe_real_embedder,
            "Load an embedding model in LM Studio, or set an API key. Note "
            "that vectors already stored by the hashing embedder are not "
            "compatible and need a re-index.",
        ),
        # --- Level 5 ---
        Criterion(
            "C11", 5, "Reranking present", 0.75, Cost.FAST, Autonomy.MUTATING,
            _capability_probe(r"\brerank|cross[_\- ]?encoder", "reranking"),
            "Add a reranking pass over recall results before they reach the "
            "prompt.",
        ),
        Criterion(
            "C12", 5, "Hybrid retrieval present", 0.75, Cost.FAST,
            Autonomy.MUTATING,
            _capability_probe(r"\bbm25|hybrid[_\- ]?retriev", "hybrid retrieval"),
            "Fuse a lexical (BM25/FTS5) score with the dense score instead of "
            "using dense alone.",
        ),
        # --- Level 6 ---
        Criterion(
            "C13", 6, "Frontend accessibility", 0.75, Cost.FAST,
            Autonomy.MUTATING, probe_accessibility,
            "Add roles, labels and reduced-motion handling to the HUD.",
        ),
        Criterion(
            "C14", 6, "Frontend has tests", 0.75, Cost.FAST, Autonomy.ADDITIVE,
            probe_frontend_tests,
            "Add a test runner and cover the telemetry hooks and panels.",
        ),
        # --- Level 7 ---
        Criterion(
            "C15", 7, "No secrets in source", 2.0, Cost.FAST, Autonomy.SACRED,
            probe_no_secrets,
            "Remove the literal, rotate the credential, and move it to .env.",
        ),
        Criterion(
            "C16", 7, "WebSocket validates Origin", 2.0, Cost.FAST,
            Autonomy.MUTATING, probe_ws_origin_check,
            "Reject websocket upgrades whose Origin is not an allow-listed "
            "local origin, and require a shared token.",
        ),
        Criterion(
            "C17", 7, "All observed content is fenced", 2.5, Cost.FAST,
            Autonomy.MUTATING, probe_context_fenced,
            "Wrap relevant_memories and recent_events in fence() the way "
            "screen_observation already is. The helper exists.",
        ),
        # --- Level 8 ---
        Criterion(
            "C18", 8, "Coverage is measurable", 1.5, Cost.FAST, Autonomy.OBSERVE,
            probe_coverage_tooling,
            "pip install pytest-cov, then record a coverage number.",
        ),
        Criterion(
            "C19", 8, "Evaluation dataset exists", 1.5, Cost.FAST,
            Autonomy.ADDITIVE, probe_eval_dataset,
            "Create evals/ with labelled requests and expected plans, plus "
            "memory queries with expected recalls.",
            remedy_action="scaffold_evals",
        ),
        # --- Level 9 ---
        Criterion(
            "C20", 9, "Git remote configured", 4.0, Cost.MEDIUM,
            Autonomy.OBSERVE, probe_git_remote,
            "Create a private remote and push. This is the single highest "
            "severity gap in the system and it is not a code problem.",
        ),
        Criterion(
            "C21", 9, "Working tree committed", 2.0, Cost.MEDIUM,
            Autonomy.OBSERVE, probe_working_tree,
            "Commit the in-flight work. Untracked files are not in git at all "
            "and no push will save them.",
        ),
        Criterion(
            "C22", 9, "CI runs the suite", 2.0, Cost.FAST, Autonomy.ADDITIVE,
            probe_ci_present,
            "Add a workflow that runs the suite on every push.",
            remedy_action="write_ci",
        ),
        # --- Level 10 ---
        Criterion(
            "C23", 10, "System can score itself", 1.0, Cost.FAST,
            Autonomy.OBSERVE, probe_self_audit_runs,
            "Already satisfied by this module existing and running.",
        ),
    ]


#: Convenience lookup used by the loop and the CLI.
def by_id(criteria: Optional[List[Criterion]] = None) -> Dict[str, Criterion]:
    return {c.id: c for c in (criteria if criteria is not None else default_criteria())}
