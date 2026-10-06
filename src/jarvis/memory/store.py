"""JARVIS Memory - working memory, semantic recall, and the activity timeline.

One store, three jobs:

- **Working memory** - what is relevant right now, in process.
- **Semantic memory** - durable entries with embeddings, recalled by meaning
  rather than by substring.
- **Timeline** - what actually happened: tasks, steps, failures, events. This
  is what "what was I doing?" reads.

Recall degrades honestly. With an embedder it is semantic; without one it falls
back to token-overlap scoring, which still beats the substring match this
replaced. It never silently returns nothing because a model was unavailable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence

from ..core.types import MemoryEntry
from .embeddings import Embedder, build_embedder, cosine, tokenize

logger = logging.getLogger(__name__)

#: Entry types that carry durable meaning worth embedding.
DURABLE_TYPES = frozenset(
    {"task", "step_failure", "preference", "pattern", "knowledge", "workflow"}
)


class MemoryStore:
    """Working memory, semantic recall, and a durable activity timeline."""

    def __init__(
        self,
        db_path: str = "./data/memory.db",
        embedder: Optional[Embedder] = None,
        max_working_entries: int = 200,
    ):
        self.db_path = db_path
        self.logger = logging.getLogger("jarvis.memory")
        self.working_memory: List[MemoryEntry] = []
        self.semantic_memory: Dict[str, MemoryEntry] = {}
        self.task_history: List[Dict] = []
        self.conversation_summary: Optional[str] = None
        self.max_working_entries = max_working_entries
        self.embedder = embedder or build_embedder()
        self._lock = threading.Lock()
        self._init_db()

    # ---- schema ------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS memory_entries (
                        id TEXT PRIMARY KEY,
                        entry_type TEXT,
                        content TEXT,
                        created_at TIMESTAMP,
                        last_accessed TIMESTAMP,
                        relevance_score REAL,
                        tags TEXT,
                        metadata TEXT,
                        embedding TEXT
                    );
                    CREATE TABLE IF NOT EXISTS task_history (
                        task_id TEXT PRIMARY KEY,
                        request TEXT,
                        intent TEXT,
                        status TEXT,
                        created_at TIMESTAMP,
                        completed_at TIMESTAMP,
                        duration_ms REAL,
                        error TEXT,
                        context TEXT,
                        result TEXT
                    );
                    CREATE TABLE IF NOT EXISTS task_steps (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_id TEXT,
                        step_index INTEGER,
                        intent TEXT,
                        tool TEXT,
                        args TEXT,
                        status TEXT,
                        attempts INTEGER,
                        observation TEXT,
                        error TEXT,
                        verification TEXT,
                        duration_ms REAL,
                        created_at TIMESTAMP
                    );
                    CREATE TABLE IF NOT EXISTS timeline (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts TIMESTAMP,
                        kind TEXT,
                        subject TEXT,
                        detail TEXT,
                        task_id TEXT,
                        payload TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_timeline_ts ON timeline(ts);
                    CREATE INDEX IF NOT EXISTS idx_steps_task ON task_steps(task_id);
                    CREATE INDEX IF NOT EXISTS idx_entries_type
                        ON memory_entries(entry_type);
                    """
                )
            self.logger.info(f"Memory database ready: {self.db_path}")
        except Exception as e:
            self.logger.error(f"DB initialization failed: {e}")

    # ---- working memory ----------------------------------------------------

    def remember(self, entry: MemoryEntry) -> None:
        """Add to working memory, evicting the oldest when full."""
        self.working_memory.append(entry)
        if len(self.working_memory) > self.max_working_entries:
            del self.working_memory[: len(self.working_memory) - self.max_working_entries]

    def clear_working_memory(self) -> None:
        self.working_memory.clear()
        self.logger.info("Cleared working memory")

    # ---- durable / semantic memory -----------------------------------------

    async def store(self, entry: MemoryEntry) -> MemoryEntry:
        """Persist an entry, embedding it so it can be recalled by meaning."""
        if entry.embedding is None:
            try:
                entry.embedding = await self.embedder.embed(entry.content)
            except Exception as e:
                self.logger.warning(f"Embedding failed, storing without: {e}")

        self.semantic_memory[entry.id] = entry
        self._persist_entry(entry)
        return entry

    def semantic_store(self, entry: MemoryEntry) -> None:
        """Synchronous store. Embeds on a private loop when one is not running."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.store(entry))
            return
        # Inside a running loop: persist immediately, embed in the background.
        self.semantic_memory[entry.id] = entry
        self._persist_entry(entry)
        asyncio.ensure_future(self.store(entry))

    async def recall(
        self,
        query: str,
        limit: int = 5,
        entry_type: Optional[str] = None,
        since: Optional[datetime] = None,
        min_score: float = 0.05,
    ) -> List[MemoryEntry]:
        """Retrieve by meaning, with metadata and temporal filtering.

        Scores every candidate; returns only those clearing `min_score` so an
        unrelated query yields nothing rather than the least-bad match.
        """
        candidates = self._load_entries(entry_type=entry_type, since=since)
        if not candidates:
            return []

        try:
            query_vector = await self.embedder.embed(query)
        except Exception as e:
            self.logger.warning(f"Query embedding failed, using lexical: {e}")
            query_vector = None

        query_tokens = set(tokenize(query))
        scored: List[tuple[float, MemoryEntry]] = []

        for entry in candidates:
            # Entries embedded by a previous model have a different width.
            # Cosine would score those 0.0 and silently hide them, so anything
            # not comparable falls back to lexical scoring instead of vanishing.
            comparable = (
                query_vector
                and entry.embedding
                and len(entry.embedding) == len(query_vector)
            )
            score = (
                cosine(query_vector, entry.embedding)
                if comparable
                else self._lexical_score(query_tokens, entry.content)
            )
            if score >= min_score:
                entry.relevance_score = score
                scored.append((score, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = [entry for _, entry in scored[:limit]]
        self._touch(top)
        return top

    async def reembed(self) -> Dict[str, int]:
        """Re-embed stored entries whose vectors came from a different model.

        Switching embedders leaves old rows at the old width; recall then
        falls back to word overlap for them. This brings them up to the
        current model. Only the embedding column is rewritten.
        """
        probe = await self.embedder.embed("dimension probe")
        width = len(probe)
        done = skipped = failed = 0
        for entry in self._load_entries():
            if entry.embedding and len(entry.embedding) == width:
                skipped += 1
                continue
            try:
                vector = await self.embedder.embed(entry.content)
            except Exception as e:
                self.logger.warning(f"re-embed failed for {entry.id}: {e}")
                failed += 1
                continue
            entry.embedding = vector
            with self._lock, self._connect() as conn:
                conn.execute("UPDATE memory_entries SET embedding = ? WHERE id = ?",
                             (json.dumps(vector), entry.id))
            done += 1
        return {"reembedded": done, "already_current": skipped, "failed": failed, "width": width}

    def recall_sync(self, query: str, limit: int = 5, **kwargs) -> List[MemoryEntry]:
        """Blocking recall for callers outside async code."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.recall(query, limit, **kwargs))
        raise RuntimeError("recall_sync called from async code; await recall() instead")

    @staticmethod
    def _lexical_score(query_tokens: set, content: str) -> float:
        """Jaccard-style overlap. The fallback when no vector exists."""
        if not query_tokens:
            return 0.0
        content_tokens = set(tokenize(content))
        if not content_tokens:
            return 0.0
        overlap = query_tokens & content_tokens
        return len(overlap) / len(query_tokens | content_tokens) if overlap else 0.0

    def forget(self, entry_id: str) -> bool:
        self.working_memory = [e for e in self.working_memory if e.id != entry_id]
        self.semantic_memory.pop(entry_id, None)
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM memory_entries WHERE id = ?", (entry_id,))
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete entry: {e}")
            return False

    # ---- task + step recording ---------------------------------------------

    async def record_task(
        self, task, context: Optional[Dict[str, Any]] = None
    ) -> None:
        """Record a finished task, every step, and a recallable summary.

        Structured, not a log line: the steps are queryable, the failure is
        separable, and the summary is embedded so it can be recalled later.
        """
        payload = task.to_dict()
        started = getattr(task, "started_at", None) or getattr(task, "created_at", None)
        finished = getattr(task, "finished_at", None)

        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO task_history
                       (task_id, request, intent, status, created_at, completed_at,
                        duration_ms, error, context, result)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        task.id,
                        task.request,
                        task.intent,
                        task.status.value,
                        (started or datetime.now()).isoformat(),
                        finished.isoformat() if finished else None,
                        task.duration_ms,
                        task.error,
                        json.dumps(context or {}, default=str),
                        json.dumps(payload, default=str),
                    ),
                )
                for step in task.steps:
                    conn.execute(
                        """INSERT INTO task_steps
                           (task_id, step_index, intent, tool, args, status, attempts,
                            observation, error, verification, duration_ms, created_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            task.id,
                            step.index,
                            step.intent,
                            step.tool,
                            json.dumps(step.args, default=str),
                            step.status.value,
                            step.attempts,
                            step.result.observation if step.result else None,
                            step.result.error if step.result else None,
                            step.verification,
                            step.result.duration_ms if step.result else None,
                            datetime.now().isoformat(),
                        ),
                    )
        except Exception as e:
            self.logger.error(f"Failed to record task {task.id}: {e}")

        self.task_history.append(payload)
        self.record_event(
            kind="task",
            subject=task.request[:120],
            detail=f"{task.status.value}"
            + (f": {task.error}" if task.error else ""),
            task_id=task.id,
            payload=payload,
        )

        for entry in self._extract(task, context):
            await self.store(entry)

    def _extract(self, task, context: Optional[Dict[str, Any]]) -> List[MemoryEntry]:
        """Derive the memories worth keeping from one finished task.

        Typed on purpose, because the types are retrieved for different
        reasons: episodic answers "what happened", procedural answers "how is
        this normally done", and failures answer "what went wrong last time".

        Noise is dropped rather than stored. A single read-only step that
        succeeded teaches nothing, and an assistant whose memory fills with
        `list_windows` recalls nothing useful.
        """
        tools = [s.tool for s in task.steps]
        entries: List[MemoryEntry] = []
        shared = {"task_id": task.id, "status": task.status.value, **(context or {})}

        if not self._is_noise(task):
            entries.append(
                MemoryEntry(
                    entry_type="episodic",
                    content=self._task_summary(task),
                    metadata={**shared, "tools": tools},
                    tags=[task.status.value, *tools],
                )
            )

        # How the task was actually accomplished - the reusable part. Only
        # from verified runs: the planner reads these as hints, and unverified
        # "recipes" taught it that "send a WhatsApp text" was open + read.
        if (task.status.value == "succeeded" and len(task.steps) > 1
                and all(getattr(s, "verified", False) for s in task.steps)):
            recipe = " then ".join(f"{s.tool}({s.intent})" for s in task.steps)
            entries.append(
                MemoryEntry(
                    entry_type="procedural",
                    content=f"To {task.intent or task.request}: {recipe}",
                    metadata={**shared, "tools": tools},
                    tags=["procedure", *dict.fromkeys(tools)],
                )
            )

        entries.extend(
            MemoryEntry(
                entry_type="step_failure",
                content=f"{s.tool} failed while trying to {s.intent}: {s.result.error}",
                metadata={**shared, "tool": s.tool, "diagnosis": s.diagnosis},
                tags=["failure", s.tool],
            )
            for s in task.steps
            if s.result and s.result.error
        )
        return entries

    #: Read-only tools whose successful use is not worth remembering alone.
    NOISE_TOOLS = frozenset(
        {"list_windows", "get_active_window", "list_processes", "read_file", "screenshot"}
    )

    def _is_noise(self, task) -> bool:
        """A trivial, read-only, successful task teaches nothing."""
        return (
            task.status.value == "succeeded"
            and len(task.steps) <= 1
            and all(s.tool in self.NOISE_TOOLS for s in task.steps)
        )

    @staticmethod
    def _task_summary(task) -> str:
        tools = ", ".join(dict.fromkeys(s.tool for s in task.steps)) or "no tools"
        return (
            f"Request: {task.request}. Intent: {task.intent or 'unstated'}. "
            f"Outcome: {task.status.value} using {tools}."
            + (f" Error: {task.error}" if task.error else "")
        )

    # ---- timeline ----------------------------------------------------------

    def record_event(
        self,
        kind: str,
        subject: str,
        detail: Optional[str] = None,
        task_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append to the activity timeline."""
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """INSERT INTO timeline (ts, kind, subject, detail, task_id, payload)
                       VALUES (?,?,?,?,?,?)""",
                    (
                        datetime.now().isoformat(),
                        kind,
                        subject,
                        detail,
                        task_id,
                        json.dumps(payload or {}, default=str),
                    ),
                )
        except Exception as e:
            self.logger.debug(f"Timeline write failed: {e}")

    def timeline(
        self,
        limit: int = 50,
        since: Optional[datetime] = None,
        kind: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Most recent activity, newest first."""
        sql = "SELECT * FROM timeline WHERE 1=1"
        params: List[Any] = []
        if since:
            sql += " AND ts >= ?"
            params.append(since.isoformat())
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY ts DESC LIMIT ?"
        params.append(limit)

        try:
            with self._connect() as conn:
                return [dict(row) for row in conn.execute(sql, params).fetchall()]
        except Exception as e:
            self.logger.error(f"Timeline read failed: {e}")
            return []

    def recent_tasks(
        self, limit: int = 10, status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Recent tasks, newest first, optionally filtered by status."""
        sql = "SELECT * FROM task_history"
        params: List[Any] = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        try:
            with self._connect() as conn:
                return [dict(row) for row in conn.execute(sql, params).fetchall()]
        except Exception as e:
            self.logger.error(f"Task history read failed: {e}")
            return []

    def steps_for(self, task_id: str) -> List[Dict[str, Any]]:
        try:
            with self._connect() as conn:
                return [
                    dict(row)
                    for row in conn.execute(
                        "SELECT * FROM task_steps WHERE task_id = ? ORDER BY step_index",
                        (task_id,),
                    ).fetchall()
                ]
        except Exception as e:
            self.logger.error(f"Step read failed: {e}")
            return []

    def unfinished_tasks(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Tasks that did not reach success - the candidates to resume."""
        try:
            with self._connect() as conn:
                return [
                    dict(row)
                    for row in conn.execute(
                        """SELECT * FROM task_history
                           WHERE status IN ('failed','cancelled','running','pending')
                           ORDER BY created_at DESC LIMIT ?""",
                        (limit,),
                    ).fetchall()
                ]
        except Exception as e:
            self.logger.error(f"Unfinished read failed: {e}")
            return []

    # ---- conversation ------------------------------------------------------

    def get_conversation_summary(self) -> Optional[str]:
        return self.conversation_summary

    def set_conversation_summary(self, summary: str) -> None:
        self.conversation_summary = summary

    # ---- persistence helpers -----------------------------------------------

    def _persist_entry(self, entry: MemoryEntry) -> None:
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO memory_entries
                       (id, entry_type, content, created_at, last_accessed,
                        relevance_score, tags, metadata, embedding)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        entry.id,
                        entry.entry_type,
                        entry.content,
                        entry.created_at.isoformat(),
                        entry.last_accessed.isoformat() if entry.last_accessed else None,
                        entry.relevance_score,
                        json.dumps(entry.tags),
                        json.dumps(entry.metadata, default=str),
                        json.dumps(entry.embedding) if entry.embedding else None,
                    ),
                )
        except Exception as e:
            self.logger.error(f"Failed to persist entry: {e}")

    def _load_entries(
        self, entry_type: Optional[str] = None, since: Optional[datetime] = None
    ) -> List[MemoryEntry]:
        sql = "SELECT * FROM memory_entries WHERE 1=1"
        params: List[Any] = []
        if entry_type:
            sql += " AND entry_type = ?"
            params.append(entry_type)
        if since:
            sql += " AND created_at >= ?"
            params.append(since.isoformat())

        entries: List[MemoryEntry] = []
        try:
            with self._connect() as conn:
                for row in conn.execute(sql, params).fetchall():
                    entries.append(
                        MemoryEntry(
                            id=row["id"],
                            entry_type=row["entry_type"] or "general",
                            content=row["content"] or "",
                            embedding=json.loads(row["embedding"])
                            if row["embedding"]
                            else None,
                            metadata=json.loads(row["metadata"] or "{}"),
                            created_at=datetime.fromisoformat(row["created_at"]),
                            tags=json.loads(row["tags"] or "[]"),
                        )
                    )
        except Exception as e:
            self.logger.error(f"Entry load failed: {e}")

        # Working memory participates in recall too, so something just learned
        # is findable before it has been flushed anywhere.
        seen = {e.id for e in entries}
        entries.extend(e for e in self.working_memory if e.id not in seen)
        return entries

    def _touch(self, entries: Sequence[MemoryEntry]) -> None:
        if not entries:
            return
        now = datetime.now().isoformat()
        try:
            with self._lock, self._connect() as conn:
                conn.executemany(
                    "UPDATE memory_entries SET last_accessed = ? WHERE id = ?",
                    [(now, e.id) for e in entries],
                )
        except Exception as e:
            self.logger.debug(f"Touch failed: {e}")

    def export_state(self) -> Dict[str, Any]:
        with self._connect() as conn:
            counts = {
                table: conn.execute(f"SELECT COUNT(*) c FROM {table}").fetchone()["c"]
                for table in ("memory_entries", "task_history", "task_steps", "timeline")
            }
        return {
            "working_memory_size": len(self.working_memory),
            "embedder": self.embedder.name,
            "embedder_local": self.embedder.local,
            **counts,
        }
