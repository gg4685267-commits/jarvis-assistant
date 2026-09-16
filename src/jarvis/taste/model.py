"""JARVIS Taste - the preference record and its confidence model.

The one rule this module exists to enforce: repetition earns confidence,
a single data point never does. Someone opening VS Code once means nothing.
Opening it every day for a week means something. The `Preference` lifecycle
- OBSERVATION -> CANDIDATE -> STABLE - is that progression made explicit, and
CONTRADICTED / STALE are the honest ways a preference can stop being true.

CONFIDENCE MODEL
-----------------
Confidence is a function of two things only: how much evidence has piled up
(`evidence_count`, a weighted count of observations) and how long ago the
most recent one was (`last_observed`, decayed with a configurable half-life).

    base_confidence(n) = CAP * (1 - e^(-n / SCALE))

With CAP=0.95 and SCALE=4.0 this gives the curve the rest of this module is
built around:

    n=1  -> 0.21   (OBSERVATION - clamped to never exceed 0.35)
    n=2  -> 0.37   (CANDIDATE)
    n=3  -> 0.50   (CANDIDATE)
    n=4  -> 0.60   (STABLE)
    n=8  -> 0.82
    n=10 -> 0.87   (approaches, never reaches, the 0.95 cap)

It is asymptotic by construction: no finite amount of evidence pushes
confidence to 1.0. A single observation is hard-capped at 0.35 regardless of
formula drift, because "I saw this once" must never read as a strong
preference no matter how the curve is tuned later.

Recency then discounts that base value exponentially:

    confidence(n, t) = base_confidence(n) * 0.5 ^ (days_since_last_observed / half_life)

so a preference nobody has reinforced in months quietly fades even though its
evidence count never changed. `expires_at` is set a few half-lives out from
`last_observed` as the point past which a preference is considered stale on
its face, independent of the live confidence computation.

CONTRADICTION
-------------
Subjects can hold more than one value (`editor` -> `vim` and `editor` ->
`emacs` both exist as separate rows). A newly observed value only threatens
an existing STABLE/CANDIDATE rival once it is itself *repeated* evidence
(evidence_count >= 2) and its confidence, at the moment of comparison,
exceeds the rival's currently decayed confidence. A single contradicting
observation can never satisfy the evidence_count >= 2 gate, so it can never
flip a STABLE preference - that gate is unconditional, not a product of the
confidence numbers. Once a rival is overtaken it is marked CONTRADICTED and
stays that way until it is itself observed again.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class PreferenceStatus(str, Enum):
    """Where a preference sits in its lifecycle."""

    OBSERVATION = "observation"
    CANDIDATE = "candidate"
    STABLE = "stable"
    STALE = "stale"
    CONTRADICTED = "contradicted"


class Domain(str, Enum):
    """The areas of a person's life taste can be learned about."""

    APPS = "apps"
    WEBSITES = "websites"
    CONTENT = "content"
    SHOPPING = "shopping"
    FOOD = "food"
    MUSIC = "music"
    COMMUNICATION_STYLE = "communication_style"
    WORK_HABITS = "work_habits"
    TOOLS = "tools"
    WORKFLOWS = "workflows"
    TIME = "time"
    VISUAL = "visual"
    TECHNICAL = "technical"


# ---- confidence model constants -------------------------------------------

CONFIDENCE_CAP = 0.95
EVIDENCE_SCALE = 4.0
OBSERVATION_MAX_CONFIDENCE = 0.35
CANDIDATE_MIN_EVIDENCE = 2.0
STABLE_MIN_EVIDENCE = 4.0
CONTRADICTION_MIN_EVIDENCE = 2.0
DEFAULT_HALF_LIFE_DAYS = 30.0
EXPIRE_HALF_LIVES = 3.0
STALE_CONFIDENCE_THRESHOLD = 0.15


def base_confidence(evidence_count: float) -> float:
    """Confidence from evidence alone, before recency decay.

    Asymptotic toward CONFIDENCE_CAP, never reaching it. Hard-clamped below
    OBSERVATION_MAX_CONFIDENCE while evidence is still single-tier (< 2), so
    a lone observation can never read as a strong preference.
    """
    evidence_count = max(0.0, evidence_count)
    conf = CONFIDENCE_CAP * (1 - math.exp(-evidence_count / EVIDENCE_SCALE))
    if evidence_count < CANDIDATE_MIN_EVIDENCE:
        conf = min(conf, OBSERVATION_MAX_CONFIDENCE)
    return conf


def decayed_confidence(
    evidence_count: float,
    last_observed: datetime,
    now: datetime,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> float:
    """Confidence as of `now`, discounting evidence for staleness."""
    base = base_confidence(evidence_count)
    if half_life_days <= 0:
        return base
    days_elapsed = max(0.0, (now - last_observed).total_seconds() / 86400.0)
    factor = 0.5 ** (days_elapsed / half_life_days)
    return base * factor


def status_for(
    evidence_count: float,
    confidence: float,
    previous_status: "PreferenceStatus",
) -> "PreferenceStatus":
    """Derive the current status from evidence, live confidence and history.

    CONTRADICTED is sticky - once a value has been overtaken it stays marked
    that way until it earns new evidence of its own. STALE is not sticky: it
    is a live read of decay on a previously-established (CANDIDATE/STABLE)
    preference, and clears the moment fresh evidence arrives.
    """
    if previous_status == PreferenceStatus.CONTRADICTED:
        return PreferenceStatus.CONTRADICTED
    if (
        confidence < STALE_CONFIDENCE_THRESHOLD
        and previous_status in (PreferenceStatus.CANDIDATE, PreferenceStatus.STABLE)
    ):
        return PreferenceStatus.STALE
    if evidence_count < CANDIDATE_MIN_EVIDENCE:
        return PreferenceStatus.OBSERVATION
    if evidence_count < STABLE_MIN_EVIDENCE:
        return PreferenceStatus.CANDIDATE
    return PreferenceStatus.STABLE


@dataclass
class Preference:
    """One learned (subject -> value) belief, with its evidence trail."""

    subject: str
    value: str
    domain: Domain
    confidence: float
    evidence_count: float
    source: str
    first_observed: datetime
    last_observed: datetime
    expires_at: datetime
    status: PreferenceStatus

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "value": self.value,
            "domain": self.domain.value,
            "confidence": self.confidence,
            "evidence_count": self.evidence_count,
            "source": self.source,
            "first_observed": self.first_observed.isoformat(),
            "last_observed": self.last_observed.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "status": self.status.value,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Preference":
        return cls(
            subject=data["subject"],
            value=data["value"],
            domain=Domain(data["domain"]),
            confidence=float(data["confidence"]),
            evidence_count=float(data["evidence_count"]),
            source=data["source"],
            first_observed=datetime.fromisoformat(data["first_observed"]),
            last_observed=datetime.fromisoformat(data["last_observed"]),
            expires_at=datetime.fromisoformat(data["expires_at"]),
            status=PreferenceStatus(data["status"]),
        )

    def is_stale(self, now: datetime) -> bool:
        """True once past `expires_at`, or already marked STALE outright."""
        return now >= self.expires_at or self.status == PreferenceStatus.STALE


class PreferenceStore:
    """SQLite-backed store for learned preferences.

    Same persistence style as `memory.store.MemoryStore`: a plain sqlite3
    file, one connection per call, best-effort error handling that logs
    rather than raises so a taste-layer hiccup never takes down a task.
    """

    def __init__(
        self,
        db_path: str = "./data/taste.db",
        half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    ):
        self.db_path = db_path
        self.half_life_days = half_life_days
        self.logger = logging.getLogger("jarvis.taste")
        self._lock = threading.Lock()
        self._init_db()

    # ---- schema -------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS preferences (
                        subject TEXT NOT NULL,
                        value TEXT NOT NULL,
                        domain TEXT,
                        evidence_count REAL,
                        source TEXT,
                        first_observed TEXT,
                        last_observed TEXT,
                        status TEXT,
                        PRIMARY KEY (subject, value)
                    );
                    CREATE INDEX IF NOT EXISTS idx_pref_subject
                        ON preferences(subject);
                    """
                )
            self.logger.info(f"Taste database ready: {self.db_path}")
        except Exception as e:
            self.logger.error(f"Taste DB initialization failed: {e}")

    # ---- writes ---------------------------------------------------------

    def observe(
        self,
        subject: str,
        value: str,
        domain: Domain,
        source: str,
        weight: float = 1.0,
        at: Optional[datetime] = None,
    ) -> Preference:
        """Record one piece of evidence for (subject -> value).

        Returns the resulting `Preference`, already accounting for evidence,
        decay-free-at-this-instant confidence, and any rivals it just
        overtook.
        """
        now = at or datetime.now()
        domain = domain if isinstance(domain, Domain) else Domain(domain)

        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM preferences WHERE subject = ? AND value = ?",
                (subject, value),
            ).fetchone()

            if row is None:
                evidence_count = max(0.0, weight)
                first_observed = now
                previous_status = PreferenceStatus.OBSERVATION
            else:
                evidence_count = row["evidence_count"] + max(0.0, weight)
                first_observed = datetime.fromisoformat(row["first_observed"])
                previous_status = PreferenceStatus(row["status"])
                if previous_status == PreferenceStatus.CONTRADICTED:
                    # Being observed again is a fresh start for this value.
                    previous_status = PreferenceStatus.OBSERVATION

            confidence = decayed_confidence(evidence_count, now, now, self.half_life_days)
            status = status_for(evidence_count, confidence, previous_status)
            expires_at = now + timedelta(days=self.half_life_days * EXPIRE_HALF_LIVES)

            conn.execute(
                """INSERT INTO preferences
                       (subject, value, domain, evidence_count, source,
                        first_observed, last_observed, status)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(subject, value) DO UPDATE SET
                       domain = excluded.domain,
                       evidence_count = excluded.evidence_count,
                       source = excluded.source,
                       last_observed = excluded.last_observed,
                       status = excluded.status""",
                (
                    subject,
                    value,
                    domain.value,
                    evidence_count,
                    source,
                    first_observed.isoformat(),
                    now.isoformat(),
                    status.value,
                ),
            )

            preference = Preference(
                subject=subject,
                value=value,
                domain=domain,
                confidence=confidence,
                evidence_count=evidence_count,
                source=source,
                first_observed=first_observed,
                last_observed=now,
                expires_at=expires_at,
                status=status,
            )
            self._apply_contradiction(conn, subject, value, preference, now)

        return preference

    def _apply_contradiction(
        self,
        conn: sqlite3.Connection,
        subject: str,
        value: str,
        preference: Preference,
        now: datetime,
    ) -> None:
        """Mark rival values for the same subject CONTRADICTED once overtaken.

        Gated by evidence_count >= CONTRADICTION_MIN_EVIDENCE unconditionally
        - a single observation cannot reach this branch's effect on a rival's
        status no matter how the confidence numbers land.
        """
        if preference.evidence_count < CONTRADICTION_MIN_EVIDENCE:
            return

        rivals = conn.execute(
            "SELECT * FROM preferences WHERE subject = ? AND value != ?",
            (subject, value),
        ).fetchall()

        for rival in rivals:
            rival_status = PreferenceStatus(rival["status"])
            if rival_status not in (PreferenceStatus.CANDIDATE, PreferenceStatus.STABLE):
                continue
            rival_confidence = decayed_confidence(
                rival["evidence_count"],
                datetime.fromisoformat(rival["last_observed"]),
                now,
                self.half_life_days,
            )
            if preference.confidence > rival_confidence:
                conn.execute(
                    "UPDATE preferences SET status = ? WHERE subject = ? AND value = ?",
                    (PreferenceStatus.CONTRADICTED.value, subject, rival["value"]),
                )

    def forget(self, subject: str, value: Optional[str] = None) -> int:
        """Delete a preference (or all values for a subject). Returns rows removed."""
        try:
            with self._lock, self._connect() as conn:
                if value is None:
                    cur = conn.execute(
                        "DELETE FROM preferences WHERE subject = ?", (subject,)
                    )
                else:
                    cur = conn.execute(
                        "DELETE FROM preferences WHERE subject = ? AND value = ?",
                        (subject, value),
                    )
                return cur.rowcount
        except Exception as e:
            self.logger.error(f"Forget failed for {subject!r}: {e}")
            return 0

    # ---- reads ------------------------------------------------------------

    def get(self, subject: str, now: Optional[datetime] = None) -> Optional[Preference]:
        """The best-supported current value for a subject, if any."""
        now = now or datetime.now()
        prefs = [
            self._row_to_preference(row, now)
            for row in self._rows_for_subject(subject)
        ]
        if not prefs:
            return None
        prefs.sort(key=lambda p: p.confidence, reverse=True)
        return prefs[0]

    def top(
        self,
        domain: Optional[Domain] = None,
        min_confidence: float = 0.5,
        limit: int = 10,
        now: Optional[datetime] = None,
    ) -> List[Preference]:
        """The highest-confidence preferences, optionally scoped to a domain."""
        now = now or datetime.now()
        prefs = [self._row_to_preference(row, now) for row in self._all_rows(domain)]
        prefs = [p for p in prefs if p.confidence >= min_confidence]
        prefs.sort(key=lambda p: p.confidence, reverse=True)
        return prefs[:limit]

    def all(self, now: Optional[datetime] = None) -> List[Preference]:
        """Every stored preference, live confidence recomputed as of `now`."""
        now = now or datetime.now()
        return [self._row_to_preference(row, now) for row in self._all_rows(None)]

    # ---- helpers ------------------------------------------------------

    def _rows_for_subject(self, subject: str) -> List[sqlite3.Row]:
        try:
            with self._connect() as conn:
                return conn.execute(
                    "SELECT * FROM preferences WHERE subject = ?", (subject,)
                ).fetchall()
        except Exception as e:
            self.logger.error(f"Read failed for subject {subject!r}: {e}")
            return []

    def _all_rows(self, domain: Optional[Domain]) -> List[sqlite3.Row]:
        try:
            with self._connect() as conn:
                if domain is not None:
                    return conn.execute(
                        "SELECT * FROM preferences WHERE domain = ?", (domain.value,)
                    ).fetchall()
                return conn.execute("SELECT * FROM preferences").fetchall()
        except Exception as e:
            self.logger.error(f"Read failed: {e}")
            return []

    def _row_to_preference(self, row: sqlite3.Row, now: datetime) -> Preference:
        last_observed = datetime.fromisoformat(row["last_observed"])
        first_observed = datetime.fromisoformat(row["first_observed"])
        evidence_count = row["evidence_count"]
        stored_status = PreferenceStatus(row["status"])
        confidence = decayed_confidence(
            evidence_count, last_observed, now, self.half_life_days
        )
        status = status_for(evidence_count, confidence, stored_status)
        expires_at = last_observed + timedelta(
            days=self.half_life_days * EXPIRE_HALF_LIVES
        )
        return Preference(
            subject=row["subject"],
            value=row["value"],
            domain=Domain(row["domain"]),
            confidence=confidence,
            evidence_count=evidence_count,
            source=row["source"],
            first_observed=first_observed,
            last_observed=last_observed,
            expires_at=expires_at,
            status=status,
        )
