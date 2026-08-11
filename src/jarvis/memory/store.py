"""JARVIS Memory System - Working, semantic, and task history."""

import json
import logging
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

from ..core.types import MemoryEntry, TaskState


logger = logging.getLogger(__name__)


class MemoryStore:
    """In-memory + persistent memory storage."""

    def __init__(self, db_path: str = "./data/memory.db"):
        self.db_path = db_path
        self.logger = logging.getLogger("jarvis.memory")
        self.working_memory: List[MemoryEntry] = []
        self.semantic_memory: Dict[str, MemoryEntry] = {}
        self.task_history: List[Dict] = []
        self.conversation_summary: Optional[str] = None
        self._init_db()

    def _init_db(self) -> None:
        """Initialize SQLite database for persistent storage."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Create tables
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_entries (
                    id TEXT PRIMARY KEY,
                    entry_type TEXT,
                    content TEXT,
                    created_at TIMESTAMP,
                    last_accessed TIMESTAMP,
                    relevance_score REAL,
                    tags TEXT
                )
            """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS task_history (
                    task_id TEXT PRIMARY KEY,
                    command TEXT,
                    status TEXT,
                    created_at TIMESTAMP,
                    completed_at TIMESTAMP,
                    result TEXT
                )
            """
            )

            conn.commit()
            conn.close()
            self.logger.info(f"Memory database initialized: {self.db_path}")
        except Exception as e:
            self.logger.error(f"DB initialization failed: {e}")

    def remember(self, entry: MemoryEntry) -> None:
        """Add to working memory."""
        self.working_memory.append(entry)
        self.logger.debug(f"Remembered: {entry.entry_type} | {entry.content[:50]}")

    def semantic_store(self, entry: MemoryEntry) -> None:
        """Store in semantic memory."""
        self.semantic_memory[entry.id] = entry
        self._persist_entry(entry)
        self.logger.info(f"Semantic stored: {entry.id}")

    def recall(self, query: str, limit: int = 5) -> List[MemoryEntry]:
        """Retrieve related memories (simple substring search for now)."""
        query_lower = query.lower()
        relevant = [
            e
            for e in self.working_memory
            if query_lower in e.content.lower() or any(
                q in e.content.lower() for q in query_lower.split()
            )
        ]
        return sorted(
            relevant, key=lambda x: x.relevance_score, reverse=True
        )[:limit]

    def forget(self, entry_id: str) -> bool:
        """Remove a memory entry."""
        self.working_memory = [e for e in self.working_memory if e.id != entry_id]
        self.semantic_memory.pop(entry_id, None)
        self._delete_entry(entry_id)
        self.logger.info(f"Forgot: {entry_id}")
        return True

    def add_to_history(self, task_state: TaskState) -> None:
        """Record task completion."""
        history_entry = {
            "task_id": task_state.task_id,
            "command": task_state.command,
            "status": task_state.status.value,
            "created_at": task_state.created_at.isoformat(),
            "completed_at": task_state.completed_at.isoformat()
            if task_state.completed_at
            else None,
            "duration_ms": task_state.duration,
        }
        self.task_history.append(history_entry)
        self._persist_task(history_entry)

    def get_history(self, limit: int = 50) -> List[Dict]:
        """Get task history."""
        return sorted(
            self.task_history,
            key=lambda x: x["created_at"],
            reverse=True,
        )[:limit]

    def get_conversation_summary(self) -> Optional[str]:
        """Get summary of current conversation."""
        return self.conversation_summary

    def set_conversation_summary(self, summary: str) -> None:
        """Update conversation summary."""
        self.conversation_summary = summary

    def clear_working_memory(self) -> None:
        """Clear transient working memory."""
        self.working_memory.clear()
        self.logger.info("Cleared working memory")

    def _persist_entry(self, entry: MemoryEntry) -> None:
        """Persist memory entry to database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute(
                """
                INSERT OR REPLACE INTO memory_entries
                (id, entry_type, content, created_at, last_accessed, relevance_score, tags)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    entry.id,
                    entry.entry_type,
                    entry.content,
                    entry.created_at.isoformat(),
                    entry.last_accessed.isoformat() if entry.last_accessed else None,
                    entry.relevance_score,
                    json.dumps(entry.tags),
                ),
            )

            conn.commit()
            conn.close()
        except Exception as e:
            self.logger.error(f"Failed to persist entry: {e}")

    def _persist_task(self, task_entry: Dict) -> None:
        """Persist task to history database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute(
                """
                INSERT OR REPLACE INTO task_history
                (task_id, command, status, created_at, completed_at, result)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                (
                    task_entry["task_id"],
                    task_entry["command"],
                    task_entry["status"],
                    task_entry["created_at"],
                    task_entry["completed_at"],
                    json.dumps(task_entry),
                ),
            )

            conn.commit()
            conn.close()
        except Exception as e:
            self.logger.error(f"Failed to persist task: {e}")

    def _delete_entry(self, entry_id: str) -> None:
        """Delete from persistent storage."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memory_entries WHERE id = ?", (entry_id,))
            conn.commit()
            conn.close()
        except Exception as e:
            self.logger.error(f"Failed to delete entry: {e}")

    def export_state(self) -> Dict:
        """Export current memory state."""
        return {
            "working_memory_size": len(self.working_memory),
            "semantic_memory_size": len(self.semantic_memory),
            "history_entries": len(self.task_history),
            "last_summary": self.conversation_summary,
        }
