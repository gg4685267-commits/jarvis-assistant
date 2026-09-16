"""Entities and the relationships between them, each one backed by evidence.

The temptation with a knowledge graph is to let a model assert edges. That is
exactly how a personal assistant ends up confidently wrong about its user, so
this one cannot do it: `relate()` requires an evidence string, edges carry a
count of how many times they were observed, and `confident_edges()` filters to
the ones seen often enough to rely on. An edge asserted once is stored as an
observation, not as a fact - the same discipline the taste engine uses.

Kept deliberately small. SQLite, two tables, no traversal cleverness beyond
neighbours and a bounded path search, because the useful questions are shallow:

    which projects does the user work on          USER  -WORKS_ON->   PROJECT
    which applications does a project need        PROJECT -USES->     APPLICATION
    what does a workflow set off                  WORKFLOW -TRIGGERS-> TOOL
    what does a task produce                      TASK  -PRODUCES->   FILE
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("jarvis.graph")

#: An edge seen fewer times than this is an observation, not a fact.
CONFIDENT_OBSERVATIONS = 2


class EntityType(str, Enum):
    USER = "user"
    PERSON = "person"
    PROJECT = "project"
    TASK = "task"
    FILE = "file"
    APPLICATION = "application"
    WORKFLOW = "workflow"
    PREFERENCE = "preference"
    DEVICE = "device"
    ROUTINE = "routine"


class Relation(str, Enum):
    WORKS_ON = "works_on"
    USES = "uses"
    PREFERS = "prefers"
    PERFORMS = "performs"
    PRODUCES = "produces"
    TRIGGERS = "triggers"
    DEPENDS_ON = "depends_on"
    KNOWS = "knows"
    MEMBER_OF = "member_of"
    REACHABLE_AT = "reachable_at"


@dataclass(frozen=True)
class Node:
    type: EntityType
    name: str

    @property
    def id(self) -> str:
        return f"{self.type.value}:{self.name}"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.id


@dataclass
class Edge:
    source: Node
    relation: Relation
    target: Node
    observations: int = 1
    evidence: Tuple[str, ...] = ()
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None

    @property
    def confident(self) -> bool:
        return self.observations >= CONFIDENT_OBSERVATIONS

    def describe(self) -> str:
        return (
            f"{self.source.name} {self.relation.value} {self.target.name} "
            f"({self.observations}x)"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source.id,
            "relation": self.relation.value,
            "target": self.target.id,
            "observations": self.observations,
            "confident": self.confident,
            "evidence": list(self.evidence),
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
        }


class EvidenceRequired(ValueError):
    """Raised when something tries to assert a relationship it cannot support."""


class KnowledgeGraph:
    """Evidence-backed edges over entities the rest of the system already names."""

    def __init__(self, db_path: str = "./data/graph.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.logger = logger
        self._connect()

    def _connect(self) -> None:
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS nodes (
                   id TEXT PRIMARY KEY, type TEXT NOT NULL, name TEXT NOT NULL,
                   first_seen TEXT NOT NULL)"""
        )
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS edges (
                   source TEXT NOT NULL, relation TEXT NOT NULL, target TEXT NOT NULL,
                   observations INTEGER NOT NULL DEFAULT 1,
                   evidence TEXT NOT NULL DEFAULT '[]',
                   first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
                   PRIMARY KEY (source, relation, target))"""
        )
        self._db.execute("CREATE INDEX IF NOT EXISTS edges_source ON edges(source)")
        self._db.execute("CREATE INDEX IF NOT EXISTS edges_target ON edges(target)")
        self._db.commit()

    # ---- writing -----------------------------------------------------------

    def add(self, node: Node) -> Node:
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO nodes (id, type, name, first_seen) VALUES (?, ?, ?, ?)",
                (node.id, node.type.value, node.name, datetime.now().isoformat()),
            )
            self._db.commit()
        return node

    def relate(
        self,
        source: Node,
        relation: Relation,
        target: Node,
        evidence: str,
        *,
        at: Optional[datetime] = None,
    ) -> Edge:
        """Record one observation of a relationship. Evidence is mandatory.

        Calling this twice for the same triple strengthens the edge rather than
        duplicating it - that count is what separates a habit from a one-off.
        """
        if not str(evidence or "").strip():
            raise EvidenceRequired(
                f"refusing to assert {source.id} -{relation.value}-> {target.id} "
                "without evidence"
            )

        self.add(source)
        self.add(target)
        stamp = (at or datetime.now()).isoformat()

        with self._lock:
            row = self._db.execute(
                "SELECT observations, evidence FROM edges WHERE source=? AND relation=? AND target=?",
                (source.id, relation.value, target.id),
            ).fetchone()

            if row is None:
                self._db.execute(
                    "INSERT INTO edges (source, relation, target, observations, evidence,"
                    " first_seen, last_seen) VALUES (?, ?, ?, 1, ?, ?, ?)",
                    (source.id, relation.value, target.id, json.dumps([evidence]), stamp, stamp),
                )
                observations, seen = 1, [evidence]
            else:
                observations = int(row[0]) + 1
                seen = json.loads(row[1])
                if evidence not in seen:
                    seen.append(evidence)
                del seen[:-10]  # keep the graph small; the count is the signal
                self._db.execute(
                    "UPDATE edges SET observations=?, evidence=?, last_seen=?"
                    " WHERE source=? AND relation=? AND target=?",
                    (observations, json.dumps(seen), stamp, source.id, relation.value, target.id),
                )
            self._db.commit()

        return Edge(source, relation, target, observations, tuple(seen))

    def forget(self, source: Node, relation: Relation, target: Node) -> bool:
        with self._lock:
            cursor = self._db.execute(
                "DELETE FROM edges WHERE source=? AND relation=? AND target=?",
                (source.id, relation.value, target.id),
            )
            self._db.commit()
        return cursor.rowcount > 0

    # ---- reading -----------------------------------------------------------

    def _row_to_edge(self, row: Sequence[Any]) -> Edge:
        source_type, _, source_name = str(row[0]).partition(":")
        target_type, _, target_name = str(row[2]).partition(":")
        return Edge(
            source=Node(EntityType(source_type), source_name),
            relation=Relation(row[1]),
            target=Node(EntityType(target_type), target_name),
            observations=int(row[3]),
            evidence=tuple(json.loads(row[4])),
            first_seen=datetime.fromisoformat(row[5]),
            last_seen=datetime.fromisoformat(row[6]),
        )

    def edges(
        self,
        source: Optional[Node] = None,
        relation: Optional[Relation] = None,
        target: Optional[Node] = None,
        *,
        min_observations: int = 1,
    ) -> List[Edge]:
        clauses, params = ["observations >= ?"], [min_observations]
        if source is not None:
            clauses.append("source = ?")
            params.append(source.id)
        if relation is not None:
            clauses.append("relation = ?")
            params.append(relation.value)
        if target is not None:
            clauses.append("target = ?")
            params.append(target.id)

        rows = self._db.execute(
            "SELECT source, relation, target, observations, evidence, first_seen, last_seen"
            f" FROM edges WHERE {' AND '.join(clauses)} ORDER BY observations DESC",
            params,
        ).fetchall()
        return [self._row_to_edge(row) for row in rows]

    def confident_edges(self, **kwargs: Any) -> List[Edge]:
        """Only what has been seen enough times to be treated as true."""
        kwargs["min_observations"] = CONFIDENT_OBSERVATIONS
        return self.edges(**kwargs)

    def neighbours(self, node: Node, relation: Optional[Relation] = None) -> List[Node]:
        out = [edge.target for edge in self.edges(source=node, relation=relation)]
        out += [edge.source for edge in self.edges(target=node, relation=relation)]
        seen: Set[str] = set()
        unique = []
        for item in out:
            if item.id not in seen:
                seen.add(item.id)
                unique.append(item)
        return unique

    def path(self, start: Node, end: Node, max_depth: int = 4) -> List[Edge]:
        """Shortest evidence-backed connection, or an empty list if none."""
        queue: List[Tuple[Node, List[Edge]]] = [(start, [])]
        visited: Set[str] = {start.id}

        while queue:
            node, trail = queue.pop(0)
            if len(trail) >= max_depth:
                continue
            for edge in self.edges(source=node):
                if edge.target.id == end.id:
                    return trail + [edge]
                if edge.target.id not in visited:
                    visited.add(edge.target.id)
                    queue.append((edge.target, trail + [edge]))
        return []

    def summary(self) -> Dict[str, Any]:
        nodes = self._db.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        edges = self._db.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        confident = self._db.execute(
            "SELECT COUNT(*) FROM edges WHERE observations >= ?", (CONFIDENT_OBSERVATIONS,)
        ).fetchone()[0]
        return {"nodes": nodes, "edges": edges, "confident_edges": confident}

    def close(self) -> None:
        with self._lock:
            self._db.close()
