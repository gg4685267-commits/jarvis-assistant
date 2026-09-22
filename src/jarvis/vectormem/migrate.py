"""Re-indexing the existing SQLite memory into the vector store.

The audit's finding was that 872 KB of accumulated memory had been embedded
with a hashed bag-of-words, and that enabling a real embedder later would
silently orphan all of it because no re-index path existed. This is that path.

Two properties it has to have:

**It reads text, never vectors.** The old embeddings are the thing being
replaced, so copying them across would import exactly the problem. Every entry
is re-embedded with the current backend.

**It is idempotent.** Point ids are derived from the source row id
(`store._stable_id`), so running the migration twice updates rather than
duplicates. A migration that must be run exactly once is a migration that will
be run twice.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("jarvis.vectormem.migrate")

#: Tables that plausibly hold rememberable text, in the order worth trying.
#: The schema is discovered rather than assumed, because the audit found seven
#: independent stores with no shared migration story and no version column.
_CANDIDATE_TABLES = ("memories", "memory", "entries", "semantic_memory")

_TEXT_COLUMNS = ("content", "text", "body", "summary")
_TYPE_COLUMNS = ("entry_type", "type", "kind")


@dataclass
class Migration:
    """What a re-index actually did."""

    scanned: int = 0
    migrated: int = 0
    skipped: int = 0
    table: str = ""
    errors: List[str] = field(default_factory=list)

    def describe(self) -> str:
        if not self.table:
            return "nothing to migrate: no recognisable memory table"
        return (
            f"re-indexed {self.migrated}/{self.scanned} rows from '{self.table}' "
            f"({self.skipped} skipped)"
        )

    def to_dict(self) -> dict:
        return {
            "table": self.table,
            "scanned": self.scanned,
            "migrated": self.migrated,
            "skipped": self.skipped,
            "errors": self.errors,
        }


def _columns(conn: sqlite3.Connection, table: str) -> List[str]:
    try:
        return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
    except sqlite3.Error:
        return []


def discover(db_path: str | Path) -> Tuple[str, Dict[str, str]]:
    """Find the table holding memory text, and which columns are which.

    Returns ("", {}) when nothing recognisable exists, which is a normal
    outcome rather than an error - a fresh install has no memory to migrate.
    """
    path = Path(db_path)
    if not path.exists():
        return "", {}
    try:
        conn = sqlite3.connect(str(path))
    except sqlite3.Error as e:
        logger.warning(f"cannot open {path}: {e}")
        return "", {}
    try:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        ]
        for table in list(_CANDIDATE_TABLES) + [n for n in names
                                                if n not in _CANDIDATE_TABLES]:
            if table not in names:
                continue
            cols = _columns(conn, table)
            text_col = next((c for c in _TEXT_COLUMNS if c in cols), None)
            if not text_col:
                continue
            mapping = {
                "id": "id" if "id" in cols else "",
                "content": text_col,
                "entry_type": next(
                    (c for c in _TYPE_COLUMNS if c in cols), ""
                ),
            }
            return table, mapping
        return "", {}
    finally:
        conn.close()


async def reindex(
    store,
    db_path: str | Path = "./data/memory.db",
    limit: Optional[int] = None,
) -> Migration:
    """Re-embed every stored memory into `store` under its current signature.

    `store` must already be open, so the signature - and therefore the target
    collection - is settled before a single vector is written.
    """
    report = Migration()
    table, mapping = discover(db_path)
    if not table:
        return report
    report.table = table

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cols = [c for c in (mapping["id"], mapping["content"],
                            mapping["entry_type"]) if c]
        sql = f"SELECT {', '.join(cols)} FROM {table}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        rows = list(conn.execute(sql))
    except sqlite3.Error as e:
        report.errors.append(f"read failed: {e}")
        return report
    finally:
        conn.close()

    batch: List[Tuple[str, str, Dict[str, Any], Optional[str]]] = []
    for row in rows:
        report.scanned += 1
        content = (row[mapping["content"]] or "").strip()
        if not content:
            report.skipped += 1
            continue
        entry_type = (
            row[mapping["entry_type"]] if mapping["entry_type"] else "general"
        ) or "general"
        source_id = str(row[mapping["id"]]) if mapping["id"] else None
        batch.append((content, str(entry_type), {"migrated_from": table}, source_id))

    if not batch:
        return report

    try:
        written = await store.add_many(batch)
        report.migrated = len(written)
    except Exception as e:  # noqa: BLE001 - a failed migration reports, never crashes
        report.errors.append(f"{type(e).__name__}: {e}")
        logger.warning(f"re-index failed: {e}")

    return report
