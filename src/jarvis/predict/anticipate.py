"""Learn the user's patterns, keep them across restarts, and warm what is
likely next - without ever acting on a guess.

`Predictor` already counts what follows what and what happens when; it was
built and tested, but nothing fed it, it forgot everything on restart, and
nothing consumed its predictions. This module is that missing wiring:

    observe ──> Predictor (counts)  ──> predict ──> warmer (invisible prep)
       │                                               │
       └──> cognitive_cache.json (survives restarts)   └──> hit / miss score

**Warm, never act.** A warmer may only do something that is invisible to the
user and harmless if the guess is wrong: start the browser automation driver
(measured 4.9 s cold on this machine) without opening a window, keep a model
loaded. It must never open, send, type or click. `Prediction` still has no
execute method, and nothing here gives it one.

**Scored, not assumed.** Every warm is checked against what the user then
actually did before the prediction expired: a hit when the predicted subject
is observed, a miss when it expires unused. The hit rate is reported, so the
claim "it learned your patterns" is a number rather than a feeling.

**Privacy.** The cache stores `(time, kind, subject)` where subject is a tool
name ("browser_navigate") or an application name ("chrome"). No request
text, no URLs, no window titles, no message content.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .predictor import Prediction, Predictor, Signal

logger = logging.getLogger("jarvis.predict.anticipate")

#: How many signals the cache keeps. Patterns are rebuilt from these on load;
#: older behaviour ages out rather than outvoting what the user does now.
MAX_SIGNALS = 5000

#: A warm needs at least this confidence. Below it, preparing is mostly waste.
MIN_WARM_CONFIDENCE = 0.5

#: Save after this many new observations (and always at shutdown).
SAVE_EVERY = 20

#: Tools whose cost is the browser automation driver starting.
BROWSER_TOOLS = frozenset(
    {"browser_navigate", "browser_click", "browser_type", "browser_read", "browser_search"}
)

Warmer = Callable[[], Awaitable[Any]]


def default_warmer_for(kind: str, subject: str) -> Optional[str]:
    """Which registered warmer, if any, prepares for this subject."""
    if kind == "tool" and (subject in BROWSER_TOOLS or subject.startswith("browser_")):
        return "browser"
    return None


def signal_kind(prediction: Prediction) -> str:
    """The signal kind a prediction is about.

    Sequence predictions carry it in `kind`, but time-of-day ones do not -
    their kind is TIME_OF_DAY. `Predictor._phrase` always words a tool as
    "run X" and an app as "open X", so the wording recovers it for both.
    """
    if prediction.kind.value == "next_tool" or prediction.action.startswith("run "):
        return "tool"
    if prediction.action.startswith("replay the"):
        return "workflow"
    return "app"


class PatternStore:
    """`data/cognitive_cache.json`: the observed signals, written atomically."""

    VERSION = 1

    def __init__(self, path: Path, max_signals: int = MAX_SIGNALS) -> None:
        self.path = Path(path)
        self.max_signals = max_signals

    def load(self) -> List[Signal]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except Exception as e:
            # A corrupt cache costs the learned patterns, never the assistant.
            logger.warning(f"pattern cache unreadable, starting fresh: {e}")
            return []
        signals = []
        for row in raw.get("signals", []) if isinstance(raw, dict) else []:
            try:
                signals.append(
                    Signal(at=datetime.fromisoformat(row["at"]), kind=str(row["kind"]),
                           subject=str(row["subject"]))
                )
            except Exception:
                continue
        return signals[-self.max_signals:]

    def save(self, signals: List[Signal]) -> None:
        rows = [
            {"at": s.at.isoformat(timespec="seconds"), "kind": s.kind, "subject": s.subject}
            for s in signals[-self.max_signals:]
        ]
        payload = {"version": self.VERSION, "signals": rows}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write-then-rename: a crash mid-save leaves the previous file whole.
        fd, tmp = tempfile.mkstemp(prefix=".cognitive_cache.", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, separators=(",", ":"))
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


@dataclass
class _Pending:
    prediction: Prediction
    key: str
    warmed_at: datetime


class Anticipator:
    """Feeds the predictor, persists what it saw, warms, and keeps score."""

    def __init__(
        self,
        *,
        store: PatternStore,
        predictor: Optional[Predictor] = None,
        warmers: Optional[Dict[str, Warmer]] = None,
        warmer_for: Callable[[str, str], Optional[str]] = default_warmer_for,
        min_confidence: float = MIN_WARM_CONFIDENCE,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.store = store
        self.predictor = predictor or Predictor()
        self.warmers: Dict[str, Warmer] = dict(warmers or {})
        self.warmer_for = warmer_for
        self.min_confidence = min_confidence
        self.clock = clock

        self._signals: List[Signal] = []
        self._unsaved = 0
        self._pending: Dict[str, _Pending] = {}
        self._tasks: set = set()
        self.warms = 0
        self.hits = 0
        self.misses = 0
        self.warm_failures = 0

    # ---- learning ---------------------------------------------------------

    def load(self) -> int:
        """Rebuild the predictor from the cache. Returns how many signals."""
        signals = self.store.load()
        self.predictor.observe_all(signals)
        self._signals = list(signals)
        return len(signals)

    def observe(self, kind: str, subject: str) -> None:
        """Record one thing the user did. Synchronous and cheap; warms async."""
        subject = (subject or "").strip().lower()
        if not subject:
            return
        signal = Signal(at=self.clock(), kind=kind, subject=subject)
        self.predictor.observe(signal)
        self._signals.append(signal)
        del self._signals[: -self.store.max_signals]
        self._score(signal)

        self._unsaved += 1
        if self._unsaved >= SAVE_EVERY:
            self.save()
        self._spawn(self.maybe_warm())

    def save(self) -> None:
        try:
            self.store.save(self._signals)
            self._unsaved = 0
        except Exception as e:
            logger.warning(f"pattern cache not saved: {e}")

    # ---- warming and scoring -------------------------------------------------

    def _score(self, signal: Signal) -> None:
        pending = self._pending.pop(signal.key, None)
        if pending is not None:
            self.hits += 1

    def expire(self) -> None:
        """Count every warm whose prediction ran out unused as a miss."""
        now = self.clock()
        for key in [k for k, p in self._pending.items() if p.prediction.expired(now)]:
            del self._pending[key]
            self.misses += 1

    async def maybe_warm(self) -> List[str]:
        """Warm for each confident prediction not already warmed. Never raises."""
        self.expire()
        warmed = []
        for prediction in self.predictor.predict(now=self.clock(), limit=3):
            if prediction.confidence < self.min_confidence:
                continue
            kind = signal_kind(prediction)
            key = f"{kind}:{prediction.subject}"
            if key in self._pending:
                continue
            name = self.warmer_for(kind, prediction.subject)
            warmer = self.warmers.get(name) if name else None
            if warmer is None:
                continue
            self._pending[key] = _Pending(prediction, key, self.clock())
            self.warms += 1
            try:
                await warmer()
                warmed.append(name)
            except Exception as e:
                self.warm_failures += 1
                logger.debug(f"warmer {name!r} failed: {e}")
        return warmed

    async def tick(self) -> List[str]:
        """Periodic: time-of-day predictions need no new event to become due."""
        return await self.maybe_warm()

    def _spawn(self, coro: Awaitable[Any]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No loop (a sync caller, a test): there is nobody to warm for.
            coro.close()  # type: ignore[union-attr]
            return
        task = loop.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ---- reporting ------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        scored = self.hits + self.misses
        top = self.predictor.predict(now=self.clock(), limit=1)
        return {
            "observations": len(self._signals),
            "warms": self.warms,
            "hits": self.hits,
            "misses": self.misses,
            "pending": len(self._pending),
            "hit_rate": round(self.hits / scored, 3) if scored else None,
            "warm_failures": self.warm_failures,
            "next": top[0].to_dict() if top else None,
        }
