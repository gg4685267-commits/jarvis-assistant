"""Resource governance for an always-on perceiver.

Something that watches the screen forever must cost nearly nothing while the
user works. The governor sets an attention level, and every observer reads its
cadence from that rather than deciding independently.

Attention rises with engagement and falls with load, so the expensive levels are
spent when the user is actually interacting and skipped when the machine is busy
doing their real work.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional

logger = logging.getLogger("jarvis.perception.governor")


class Attention(str, Enum):
    """How closely to watch, and what that costs."""

    SLEEPING = "sleeping"  # paused entirely
    LOW = "low"            # window metadata only, slow cadence
    NORMAL = "normal"      # window + UI text
    HIGH = "high"          # + pixels, fast cadence (active task)

    @property
    def interval(self) -> float:
        return {"sleeping": 60.0, "low": 8.0, "normal": 3.0, "high": 1.0}[self.value]

    @property
    def max_source(self) -> int:
        """Highest escalation level this attention permits (see screen.Source)."""
        return {"sleeping": 0, "low": 0, "normal": 1, "high": 3}[self.value]


@dataclass
class Load:
    cpu: float = 0.0
    memory: float = 0.0
    sampled_at: datetime = field(default_factory=datetime.now)

    @property
    def strained(self) -> bool:
        return self.cpu > 85.0 or self.memory > 90.0


class ResourceGovernor:
    """Decides how much perception the machine can currently afford."""

    def __init__(self, busy_cpu: float = 85.0):
        self.busy_cpu = busy_cpu
        self.attention = Attention.NORMAL
        self.load = Load()
        self.paused = False
        self.degraded_reason: Optional[str] = None
        self.logger = logger

    def sample(self) -> Load:
        try:
            import psutil

            self.load = Load(
                cpu=psutil.cpu_percent(interval=None),
                memory=psutil.virtual_memory().percent,
            )
        except Exception as e:
            self.logger.debug(f"load sample failed: {e}")
        return self.load

    def decide(self, engaged: bool = False, task_active: bool = False) -> Attention:
        """Pick an attention level from load and what the user is doing."""
        if self.paused:
            self.attention, self.degraded_reason = Attention.SLEEPING, "perception paused"
            return self.attention

        load = self.sample()
        if load.strained:
            # The user's own work matters more than our watching it.
            self.attention = Attention.LOW
            self.degraded_reason = f"cpu {load.cpu:.0f}% / mem {load.memory:.0f}%"
        elif task_active:
            self.attention, self.degraded_reason = Attention.HIGH, None
        elif engaged:
            self.attention, self.degraded_reason = Attention.NORMAL, None
        else:
            self.attention, self.degraded_reason = Attention.LOW, None
        return self.attention

    def pause(self, reason: str = "user requested") -> None:
        self.paused = True
        self.attention = Attention.SLEEPING
        self.degraded_reason = reason
        self.logger.warning(f"Perception paused: {reason}")

    def resume(self) -> None:
        self.paused = False
        self.degraded_reason = None
        self.logger.info("Perception resumed")

    def status(self) -> Dict[str, Any]:
        return {
            "attention": self.attention.value,
            "interval_s": self.attention.interval,
            "max_source": self.attention.max_source,
            "cpu": round(self.load.cpu, 1),
            "memory": round(self.load.memory, 1),
            "paused": self.paused,
            "degraded": self.degraded_reason,
        }
