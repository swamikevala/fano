"""Embedded SQLite KnowledgeGraph, intrinsic compression fruitfulness, and circuit breakers.

Implements FANO-012:
- Project-isolated SQLite graph_nodes and graph_edges tables with synchronized
  in-memory adjacency cache and full rollback consistency on failed reconciliation.
- Explicit separation of solid proof edges (HARD_DEPENDENCY, VERIFIED_EVIDENCE,
  ESTABLISHES, REFUTED_BY) from dotted exploratory edges (RESONANCE_BRIDGE,
  CONCEPT_MENTION, SPAWNED_FROM).
- 1-2 hop filtered neighborhood traversal, 2-hop cross-domain STRUCTURAL_MOTIF
  bridge discovery, cycle-rejecting hard topological sort, ripple invalidation,
  and 'what disappears if removed' ablation impact.
- Intrinsic fruitfulness scoring strictly over PRE-EXISTING verified targets
  (compression net of definition cost, domain-entropy unification, edge-disjoint
  seed-lineage equivalence, verified obstruction rigidity, invariance intrinsicness,
  and unverified/unused debt penalty) + look-elsewhere numerical surprise bits.
- Four deterministic rabbit-hole circuit breakers (BAROQUE_FREEZE, STAGNATION_COOL
  with epitaph & reopen condition, LINEAGE_BUDGET_CAP, and OBSTRUCTION_PIVOT).
"""

from __future__ import annotations

import asyncio
import json
import math
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, AsyncIterator, Iterable, Sequence

from shared.errors import StoreError
from shared.store import StateStore


def _is_nonblank_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_utc_instant(ts: str) -> datetime | None:
    if not isinstance(ts, str) or not ts.strip():
        return None
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _created_at_not_after(target_ts: str, node_ts: str) -> bool:
    t_dt = _parse_utc_instant(target_ts)
    n_dt = _parse_utc_instant(node_ts)
    if t_dt is None or n_dt is None:
        return True
    return t_dt <= n_dt


class NodeKind(str, Enum):
    SEED = "seed"
    DEFINITION = "definition"
    AXIOM = "axiom"
    CONJECTURE = "conjecture"
    THEOREM = "theorem"
    OBSTRUCTION = "obstruction"
    EXPERIMENT = "experiment"
    SOURCE_PASSAGE = "source_passage"
    STRUCTURAL_MOTIF = "structural_motif"
    SECTION = "section"


class EdgeKind(str, Enum):
    # Solid proof / verification edges
    HARD_DEPENDENCY = "hard_dependency"      # source depends on target
    VERIFIED_EVIDENCE = "verified_evidence"  # target provides verified evidence for source
    ESTABLISHES = "establishes"              # target establishes source (or section->concept)
    REFUTED_BY = "refuted_by"                # source is refuted by verified obstruction target
    # Dotted contemplative / exploratory edges (never confer proof support)
    RESONANCE_BRIDGE = "resonance_bridge"
    CONCEPT_MENTION = "concept_mention"
    SPAWNED_FROM = "spawned_from"            # child -> parent lineage edge


HARD_EDGE_KINDS: frozenset[EdgeKind] = frozenset({
    EdgeKind.HARD_DEPENDENCY,
    EdgeKind.VERIFIED_EVIDENCE,
    EdgeKind.ESTABLISHES,
    EdgeKind.REFUTED_BY,
})

SUPPORT_DEPENDENCY_KINDS: frozenset[EdgeKind] = frozenset({
    EdgeKind.HARD_DEPENDENCY,
    EdgeKind.VERIFIED_EVIDENCE,
    EdgeKind.ESTABLISHES,
})

SOFT_EDGE_KINDS: frozenset[EdgeKind] = frozenset({
    EdgeKind.RESONANCE_BRIDGE,
    EdgeKind.CONCEPT_MENTION,
    EdgeKind.SPAWNED_FROM,
})


@dataclass(frozen=True)
class GraphNode:
    id: str
    project_id: str
    kind: NodeKind
    title: str
    domain: str | None = None
    verified: bool = False
    cost: float = 1.0
    baseline_cost: float | None = None
    created_seq: int = 0
    lineage_root_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class GraphEdge:
    project_id: str
    source_id: str
    target_id: str
    kind: EdgeKind
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""


@dataclass(frozen=True)
class CrossDomainBridge:
    left_node: GraphNode
    motif_node: GraphNode
    right_node: GraphNode


@dataclass(frozen=True)
class AblationReport:
    removed_node_id: str
    impacted_verified_theorems: tuple[str, ...]
    all_impacted_nodes: tuple[str, ...]
    lost_cross_domain_bridges: int


@dataclass(frozen=True)
class FruitfulnessReport:
    node_id: str
    compression: float
    unification: float
    equivalence: int
    rigidity: float
    intrinsicness: float
    debt: float
    score: float
    pre_existing_verified_targets: tuple[str, ...]


@dataclass(frozen=True)
class CircuitBreakerReport:
    lineage_root_id: str
    triggered: frozenset[str]
    epitaph: str | None
    reopen_condition: str | None
    can_spawn_repair: bool
    details: dict[str, Any]


_GRAPH_SCHEMA = """
CREATE TABLE IF NOT EXISTS graph_nodes (
    project_id TEXT NOT NULL,
    id TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    domain TEXT,
    verified INTEGER NOT NULL DEFAULT 0,
    cost REAL NOT NULL DEFAULT 1.0,
    baseline_cost REAL,
    created_seq INTEGER NOT NULL DEFAULT 0,
    reg_order INTEGER NOT NULL DEFAULT 0,
    lineage_root_id TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (project_id, id)
);

CREATE TABLE IF NOT EXISTS graph_edges (
    project_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    PRIMARY KEY (project_id, source_id, target_id, kind),
    FOREIGN KEY (project_id, source_id) REFERENCES graph_nodes(project_id, id) ON DELETE CASCADE,
    FOREIGN KEY (project_id, target_id) REFERENCES graph_nodes(project_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_graph_nodes_proj_kind ON graph_nodes(project_id, kind);
CREATE INDEX IF NOT EXISTS idx_graph_nodes_proj_lineage ON graph_nodes(project_id, lineage_root_id);
CREATE INDEX IF NOT EXISTS idx_graph_edges_proj_src ON graph_edges(project_id, source_id);
CREATE INDEX IF NOT EXISTS idx_graph_edges_proj_tgt ON graph_edges(project_id, target_id);
"""


def numerical_surprise_bits(null_probability: float, expressions_tried: int) -> float:
    """Compute look-elsewhere corrected surprise S = -log2(P_null) - log2(max(1, N_tried))."""
    if not isinstance(null_probability, (int, float)) or isinstance(null_probability, bool):
        raise ValueError("null_probability must be a finite number in (0, 1]")
    p = float(null_probability)
    if not math.isfinite(p) or p <= 0.0 or p > 1.0:
        raise ValueError("null_probability must satisfy 0 < p <= 1")
    if type(expressions_tried) is not int or expressions_tried < 0:
        raise ValueError("expressions_tried must be a non-negative integer")
    return -math.log2(p) - math.log2(max(1, expressions_tried))


def passes_surprise_gate(bits: float, threshold: float = 10.0) -> bool:
    """Require at least 10 bits of look-elsewhere corrected surprise."""
    return math.isfinite(bits) and bits >= threshold


class KnowledgeGraph:
    """Project-isolated SQLite + in-memory KnowledgeGraph attached to a StateStore."""

    def __init__(self, store: StateStore) -> None:
        self._store = store
        self._nodes: dict[str, dict[str, GraphNode]] = {}
        self._reg_orders: dict[str, dict[str, int]] = {}
        self._out_edges: dict[str, dict[str, dict[tuple[str, EdgeKind], GraphEdge]]] = {}
        self._in_edges: dict[str, dict[str, dict[tuple[str, EdgeKind], GraphEdge]]] = {}
        self._schema_ready = False

    def _in_same_task_tx(self) -> bool:
        return bool(
            getattr(self._store, "_in_tx", False)
            and getattr(self._store, "_owner", None) is asyncio.current_task()
        )

    async def _uninterruptible_reload(self, affected_projects: set[str]) -> None:
        """Drain cancellation until in-memory cache matches committed/rolled-back SQLite."""
        pending_cancel: BaseException | None = None
        for pid in affected_projects:
            if not _is_nonblank_str(pid):
                continue
            while True:
                try:
                    await self._reload_project_cache(pid)
                    break
                except asyncio.CancelledError as exc:
                    pending_cancel = exc
        if pending_cancel is not None:
            raise pending_cancel

    @asynccontextmanager
    async def _write_tx(self, affected_projects: set[str]) -> AsyncIterator[None]:
        """Run inside an atomic StateStore transaction and reload cache on commit or rollback."""
        joined_outer = self._in_same_task_tx()
        try:
            if joined_outer:
                yield
            else:
                async with self._store.transaction():
                    yield
        except BaseException:
            # If we owned the transaction, rollback has already completed; reload cache from SQLite
            if not joined_outer:
                await self._uninterruptible_reload(affected_projects)
            raise
        else:
            await self._uninterruptible_reload(affected_projects)

    async def ensure_schema(self) -> None:
        """Create graph_nodes and graph_edges tables idempotently and hydrate cache."""
        db = self._store._db
        if db is None:
            raise StoreError("StateStore is not connected")
        if not self._in_same_task_tx():
            async with self._store.transaction():
                for stmt in [s.strip() for s in _GRAPH_SCHEMA.split(";") if s.strip()]:
                    await db.execute(stmt)
        else:
            for stmt in [s.strip() for s in _GRAPH_SCHEMA.split(";") if s.strip()]:
                await db.execute(stmt)
        async with db.execute("PRAGMA table_info(graph_nodes)") as cur:
            cols = {row[1] for row in await cur.fetchall()}
        if "reg_order" not in cols:
            if not self._in_same_task_tx():
                async with self._store.transaction():
                    await db.execute("ALTER TABLE graph_nodes ADD COLUMN reg_order INTEGER NOT NULL DEFAULT 0")
            else:
                await db.execute("ALTER TABLE graph_nodes ADD COLUMN reg_order INTEGER NOT NULL DEFAULT 0")
        self._schema_ready = True
        await self.reload_all_caches()

    async def reload_all_caches(self) -> None:
        """Reload all persisted projects' nodes and edges from SQLite into memory."""
        db = self._store._db
        if db is None:
            raise StoreError("StateStore is not connected")
        self._nodes.clear()
        self._reg_orders.clear()
        self._out_edges.clear()
        self._in_edges.clear()

        async with db.execute("SELECT DISTINCT project_id FROM graph_nodes") as cur:
            pids = [row[0] for row in await cur.fetchall()]
        for pid in pids:
            await self._reload_project_cache(pid)

    async def _reload_project_cache(self, project_id: str) -> None:
        db = self._store._db
        if db is None:
            raise StoreError("StateStore is not connected")
        nodes_map: dict[str, GraphNode] = {}
        reg_map: dict[str, int] = {}
        out_map: dict[str, dict[tuple[str, EdgeKind], GraphEdge]] = {}
        in_map: dict[str, dict[tuple[str, EdgeKind], GraphEdge]] = {}

        async with db.execute(
            "SELECT project_id, id, kind, title, domain, verified, cost, baseline_cost, "
            "created_seq, lineage_root_id, metadata, created_at, updated_at, reg_order "
            "FROM graph_nodes WHERE project_id = ? ORDER BY reg_order ASC, created_seq ASC, id ASC",
            (project_id,),
        ) as cur:
            for r in await cur.fetchall():
                node = GraphNode(
                    id=r[1],
                    project_id=r[0],
                    kind=NodeKind(r[2]),
                    title=r[3],
                    domain=r[4],
                    verified=bool(r[5]),
                    cost=float(r[6]),
                    baseline_cost=float(r[7]) if r[7] is not None else None,
                    created_seq=int(r[8]),
                    lineage_root_id=r[9],
                    metadata=json.loads(r[10] or "{}"),
                    created_at=r[11],
                    updated_at=r[12],
                )
                nodes_map[node.id] = node
                reg_map[node.id] = int(r[13])
                out_map[node.id] = {}
                in_map[node.id] = {}

        async with db.execute(
            "SELECT project_id, source_id, target_id, kind, weight, metadata, created_at "
            "FROM graph_edges WHERE project_id = ?",
            (project_id,),
        ) as cur:
            for r in await cur.fetchall():
                edge = GraphEdge(
                    project_id=r[0],
                    source_id=r[1],
                    target_id=r[2],
                    kind=EdgeKind(r[3]),
                    weight=float(r[4]),
                    metadata=json.loads(r[5] or "{}"),
                    created_at=r[6],
                )
                if edge.source_id in out_map and edge.target_id in in_map:
                    out_map[edge.source_id][(edge.target_id, edge.kind)] = edge
                    in_map[edge.target_id][(edge.source_id, edge.kind)] = edge

        self._nodes[project_id] = nodes_map
        self._reg_orders[project_id] = reg_map
        self._out_edges[project_id] = out_map
        self._in_edges[project_id] = in_map

    async def _ensure_ready(self) -> None:
        if not self._schema_ready:
            await self.ensure_schema()

    def _validate_node(self, node: GraphNode) -> None:
        if not _is_nonblank_str(node.project_id) or not _is_nonblank_str(node.id):
            raise StoreError("GraphNode requires nonblank project_id and id")
        if not _is_nonblank_str(node.title):
            raise StoreError("GraphNode requires nonblank title")
        if node.cost < 0 or not math.isfinite(node.cost) or isinstance(node.cost, bool):
            raise StoreError("GraphNode cost must be finite and non-negative")
        if node.baseline_cost is not None and (
            isinstance(node.baseline_cost, bool)
            or not isinstance(node.baseline_cost, (int, float))
            or not math.isfinite(float(node.baseline_cost))
            or float(node.baseline_cost) < 0.0
        ):
            raise StoreError("GraphNode baseline_cost must be finite and non-negative when provided")
        if type(node.created_seq) is bool or not isinstance(node.created_seq, int) or node.created_seq < 0:
            raise StoreError("GraphNode created_seq must be a non-negative integer")
        for ts_field in (node.created_at, node.updated_at):
            if ts_field:
                try:
                    _parse_utc_instant(ts_field)
                except ValueError as exc:
                    raise StoreError(f"Invalid ISO timestamp on GraphNode: {ts_field!r}") from exc
        # Check cross-ID collision guard only within project; different projects are isolated

    async def upsert_node(self, node: GraphNode) -> GraphNode:
        await self._ensure_ready()
        self._validate_node(node)
        now_iso = datetime.now(timezone.utc).isoformat()
        created_at = node.created_at or now_iso
        updated_at = node.updated_at or now_iso
        async with self._write_tx({node.project_id}):
            db = self._store._db
            assert db is not None
            async with db.execute(
                "SELECT COALESCE(MAX(created_seq), 0), COALESCE(MAX(reg_order), 0) "
                "FROM graph_nodes WHERE project_id = ?",
                (node.project_id,),
            ) as cur:
                max_seq, max_reg = await cur.fetchone()
            next_reg = int(max_reg) + 1
            effective_seq = int(node.created_seq) if int(node.created_seq) > 0 else int(max_seq) + 1
            stored = GraphNode(
                id=node.id,
                project_id=node.project_id,
                kind=NodeKind(node.kind),
                title=node.title,
                domain=node.domain.strip() if isinstance(node.domain, str) and node.domain.strip() else None,
                verified=bool(node.verified),
                cost=float(node.cost),
                baseline_cost=float(node.baseline_cost) if node.baseline_cost is not None else None,
                created_seq=effective_seq,
                lineage_root_id=node.lineage_root_id,
                metadata=dict(node.metadata),
                created_at=created_at,
                updated_at=updated_at,
            )
            await db.execute(
                "INSERT INTO graph_nodes (project_id, id, kind, title, domain, verified, cost, "
                "baseline_cost, created_seq, reg_order, lineage_root_id, metadata, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(project_id, id) DO UPDATE SET "
                "kind=excluded.kind, title=excluded.title, domain=excluded.domain, "
                "verified=excluded.verified, cost=excluded.cost, baseline_cost=excluded.baseline_cost, "
                "lineage_root_id=COALESCE(excluded.lineage_root_id, graph_nodes.lineage_root_id), "
                "metadata=excluded.metadata, updated_at=excluded.updated_at",
                (
                    stored.project_id, stored.id, stored.kind.value, stored.title,
                    stored.domain, int(stored.verified), stored.cost, stored.baseline_cost,
                    stored.created_seq, next_reg, stored.lineage_root_id,
                    json.dumps(stored.metadata, sort_keys=True),
                    stored.created_at, stored.updated_at,
                ),
            )
        return self._nodes[node.project_id][node.id]

    async def _insert_edge_in_tx(self, edge: GraphEdge) -> None:
        if (
            not _is_nonblank_str(edge.project_id)
            or not _is_nonblank_str(edge.source_id)
            or not _is_nonblank_str(edge.target_id)
        ):
            raise StoreError("GraphEdge requires nonblank project_id, source_id, and target_id")
        if edge.source_id == edge.target_id and EdgeKind(edge.kind) in HARD_EDGE_KINDS:
            raise StoreError("Self-referential hard dependency edge is invalid")

        db = self._store._db
        assert db is not None
        # Verify both endpoints exist in THIS exact project (rejecting cross-project edges!)
        async with db.execute(
            "SELECT COUNT(*) FROM graph_nodes WHERE project_id = ? AND id IN (?, ?)",
            (edge.project_id, edge.source_id, edge.target_id),
        ) as cur:
            cnt = (await cur.fetchone())[0]
        expected_cnt = 1 if edge.source_id == edge.target_id else 2
        if cnt != expected_cnt:
            raise StoreError(
                f"Cross-project or missing endpoint for edge {edge.source_id} -> {edge.target_id} in {edge.project_id}"
            )

        now_iso = edge.created_at or datetime.now(timezone.utc).isoformat()
        await db.execute(
            "INSERT INTO graph_edges (project_id, source_id, target_id, kind, weight, metadata, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(project_id, source_id, target_id, kind) DO UPDATE SET "
            "weight=excluded.weight, metadata=excluded.metadata",
            (
                edge.project_id, edge.source_id, edge.target_id, EdgeKind(edge.kind).value,
                float(edge.weight), json.dumps(edge.metadata, sort_keys=True), now_iso,
            ),
        )

    async def upsert_edge(self, edge: GraphEdge) -> GraphEdge:
        await self._ensure_ready()
        async with self._write_tx({edge.project_id}):
            await self._insert_edge_in_tx(edge)
        return self._out_edges[edge.project_id][edge.source_id][(edge.target_id, EdgeKind(edge.kind))]

    async def sync_entity_edges(
        self,
        project_id: str,
        source_id: str,
        managed_kinds: Iterable[EdgeKind],
        desired_edges: Sequence[GraphEdge],
    ) -> list[GraphEdge]:
        """Atomically reconcile outgoing edges of managed_kinds for source_id.

        Deletes stale outgoing edges not present in desired_edges and upserts all
        desired_edges. On any error (such as a cross-project or missing target),
        both SQLite rows and the in-memory adjacency cache roll back cleanly.
        """
        await self._ensure_ready()
        if not _is_nonblank_str(project_id) or not _is_nonblank_str(source_id):
            raise StoreError("sync_entity_edges requires nonblank project_id and source_id")
        kinds_set = {EdgeKind(k) for k in managed_kinds}
        if not kinds_set:
            return self.get_outgoing_edges(project_id, source_id)

        async with self._write_tx({project_id}):
            db = self._store._db
            assert db is not None
            async with db.execute(
                "SELECT 1 FROM graph_nodes WHERE project_id = ? AND id = ?",
                (project_id, source_id),
            ) as cur:
                if await cur.fetchone() is None:
                    raise StoreError(f"Source node {source_id} not found in project {project_id}")

            for e in desired_edges:
                if e.project_id != project_id or e.source_id != source_id:
                    raise StoreError("Desired edge project_id/source_id mismatch in sync_entity_edges")
                if EdgeKind(e.kind) not in kinds_set:
                    raise StoreError(f"Edge kind {e.kind} outside managed_kinds")

            placeholders = ",".join("?" for _ in kinds_set)
            await db.execute(
                f"DELETE FROM graph_edges WHERE project_id = ? AND source_id = ? AND kind IN ({placeholders})",
                (project_id, source_id, *[k.value for k in kinds_set]),
            )
            for e in desired_edges:
                await self._insert_edge_in_tx(e)

        return [
            e for e in self.get_outgoing_edges(project_id, source_id)
            if e.kind in kinds_set
        ]

    # ── In-Memory Cached Queries ─────────────────────────────────────────────

    def get_node(self, project_id: str, node_id: str) -> GraphNode | None:
        return self._nodes.get(project_id, {}).get(node_id)

    def list_nodes(self, project_id: str, kind: NodeKind | None = None) -> list[GraphNode]:
        nodes = list(self._nodes.get(project_id, {}).values())
        if kind is not None:
            nodes = [n for n in nodes if n.kind == kind]
        return sorted(nodes, key=lambda n: (n.created_seq, n.id))

    def get_outgoing_edges(
        self,
        project_id: str,
        node_id: str,
        kinds: frozenset[EdgeKind] | set[EdgeKind] | None = None,
    ) -> list[GraphEdge]:
        raw = list(self._out_edges.get(project_id, {}).get(node_id, {}).values())
        if kinds is not None:
            raw = [e for e in raw if e.kind in kinds]
        return sorted(raw, key=lambda e: (e.target_id, e.kind.value))

    def get_incoming_edges(
        self,
        project_id: str,
        node_id: str,
        kinds: frozenset[EdgeKind] | set[EdgeKind] | None = None,
    ) -> list[GraphEdge]:
        raw = list(self._in_edges.get(project_id, {}).get(node_id, {}).values())
        if kinds is not None:
            raw = [e for e in raw if e.kind in kinds]
        return sorted(raw, key=lambda e: (e.source_id, e.kind.value))

    def get_neighborhood(
        self,
        project_id: str,
        node_id: str,
        *,
        max_hops: int = 1,
        include_hard: bool = True,
        include_soft: bool = True,
    ) -> list[GraphNode]:
        """Return 1..max_hops neighbors within project_id filtered by hard/soft edge sets."""
        if max_hops < 1 or node_id not in self._nodes.get(project_id, {}):
            return []
        allowed: set[EdgeKind] = set()
        if include_hard:
            allowed |= HARD_EDGE_KINDS
        if include_soft:
            allowed |= SOFT_EDGE_KINDS
        if not allowed:
            return []

        visited = {node_id}
        queue: deque[tuple[str, int]] = deque([(node_id, 0)])
        result_ids: list[str] = []

        while queue:
            curr, dist = queue.popleft()
            if dist >= max_hops:
                continue
            neighbors: list[str] = []
            for e in self.get_outgoing_edges(project_id, curr, allowed):
                neighbors.append(e.target_id)
            for e in self.get_incoming_edges(project_id, curr, allowed):
                neighbors.append(e.source_id)
            for nb in sorted(set(neighbors)):
                if nb not in visited and nb in self._nodes[project_id]:
                    visited.add(nb)
                    result_ids.append(nb)
                    queue.append((nb, dist + 1))

        return [self._nodes[project_id][nid] for nid in result_ids]

    def find_cross_domain_bridges(self, project_id: str) -> list[CrossDomainBridge]:
        """Discover 2-hop bridges across distinct nonblank domains via STRUCTURAL_MOTIF nodes."""
        proj_nodes = self._nodes.get(project_id, {})
        bridges: list[CrossDomainBridge] = []
        seen_triples: set[tuple[str, str, str]] = set()

        for motif in self.list_nodes(project_id, kind=NodeKind.STRUCTURAL_MOTIF):
            linked_ids: set[str] = set()
            for e in self.get_outgoing_edges(project_id, motif.id):
                linked_ids.add(e.target_id)
            for e in self.get_incoming_edges(project_id, motif.id):
                linked_ids.add(e.source_id)
            linked_ids.discard(motif.id)

            candidates = sorted(
                [
                    proj_nodes[nid]
                    for nid in linked_ids
                    if nid in proj_nodes
                    and proj_nodes[nid].kind != NodeKind.STRUCTURAL_MOTIF
                    and _is_nonblank_str(proj_nodes[nid].domain)
                ],
                key=lambda n: (n.domain or "", n.id),
            )
            for i, left in enumerate(candidates):
                for right in candidates[i + 1:]:
                    if left.domain != right.domain:
                        a, b = (left, right) if left.id < right.id else (right, left)
                        key = (a.id, motif.id, b.id)
                        if key not in seen_triples:
                            seen_triples.add(key)
                            bridges.append(CrossDomainBridge(a, motif, b))

        return bridges

    def topological_prerequisites(
        self,
        project_id: str,
        target_ids: Sequence[str] | None = None,
    ) -> list[str]:
        """Order prerequisites before dependents along HARD_DEPENDENCY edges.

        Convention: GraphEdge(source_id=dependent, target_id=prerequisite, kind=HARD_DEPENDENCY).
        Raises StoreError on any HARD_DEPENDENCY cycle; ignores soft RESONANCE_BRIDGE and
        CONCEPT_MENTION cycles completely.
        """
        proj_nodes = self._nodes.get(project_id, {})
        if target_ids is None:
            scope_ids = set(proj_nodes.keys())
        else:
            scope_ids = set()
            q = deque(target_ids)
            while q:
                nid = q.popleft()
                if nid not in proj_nodes:
                    raise StoreError(f"Unknown node {nid} in project {project_id}")
                if nid in scope_ids:
                    continue
                scope_ids.add(nid)
                for e in self.get_outgoing_edges(project_id, nid, frozenset({EdgeKind.HARD_DEPENDENCY})):
                    q.append(e.target_id)

        # In-degree = number of prerequisites still unscheduled for node u
        unmet_prereqs: dict[str, int] = {nid: 0 for nid in scope_ids}
        dependents_of: dict[str, list[str]] = {nid: [] for nid in scope_ids}

        for nid in scope_ids:
            for e in self.get_outgoing_edges(project_id, nid, frozenset({EdgeKind.HARD_DEPENDENCY})):
                if e.target_id in scope_ids:
                    unmet_prereqs[nid] += 1
                    dependents_of[e.target_id].append(nid)

        ready = sorted([nid for nid, deg in unmet_prereqs.items() if deg == 0])
        order: list[str] = []
        while ready:
            curr = ready.pop(0)
            order.append(curr)
            for dep in sorted(dependents_of[curr]):
                unmet_prereqs[dep] -= 1
                if unmet_prereqs[dep] == 0:
                    ready.append(dep)
                    ready.sort()

        if len(order) != len(scope_ids):
            raise StoreError("Cycle detected in HARD_DEPENDENCY graph")
        return order

    def ripple_invalidation(self, project_id: str, node_id: str) -> list[str]:
        """Return downstream node IDs transitively depending on node_id via hard support edges.

        Soft edges (RESONANCE_BRIDGE, CONCEPT_MENTION, SPAWNED_FROM) never propagate proof
        invalidation.
        """
        if node_id not in self._nodes.get(project_id, {}):
            return []
        impacted: set[str] = set()
        q: deque[str] = deque([node_id])
        while q:
            curr = q.popleft()
            # Incoming SUPPORT_DEPENDENCY_KINDS edges: source_id relies on target_id == curr
            for e in self.get_incoming_edges(project_id, curr, SUPPORT_DEPENDENCY_KINDS):
                if e.source_id != node_id and e.source_id not in impacted:
                    impacted.add(e.source_id)
                    q.append(e.source_id)
        return sorted(impacted)

    def ablation_impact(self, project_id: str, node_id: str) -> AblationReport:
        """Answer 'What disappears if we remove node_id?' using hard proof support only."""
        proj_nodes = self._nodes.get(project_id, {})
        if node_id not in proj_nodes:
            raise StoreError(f"Unknown node {node_id} in project {project_id}")

        impacted_ids = self.ripple_invalidation(project_id, node_id)
        impacted_theorems = sorted(
            nid for nid in impacted_ids
            if proj_nodes[nid].kind == NodeKind.THEOREM and proj_nodes[nid].verified
        )
        lost_bridges = sum(
            1 for b in self.find_cross_domain_bridges(project_id)
            if node_id in (b.left_node.id, b.motif_node.id, b.right_node.id)
        )
        return AblationReport(
            removed_node_id=node_id,
            impacted_verified_theorems=tuple(impacted_theorems),
            all_impacted_nodes=tuple(impacted_ids),
            lost_cross_domain_bridges=lost_bridges,
        )

    # ── Intrinsic Fruitfulness & Anti-Bloat Circuit Breakers ─────────────────

    def _count_disjoint_origin_paths(self, project_id: str, node_id: str) -> int:
        """Count edge-disjoint verified hard support paths from distinct origin lineages.

        Follows prerequisite flow (origin -> ... -> node_id, i.e. reverse of dependent->prereq
        SUPPORT_DEPENDENCY_KINDS edges) across strictly verified nodes using unit-capacity
        directed support edges (allowing shared intermediate vertices when no directed support
        edge is shared).
        """
        proj_nodes = self._nodes.get(project_id, {})
        target_node = proj_nodes.get(node_id)
        if target_node is None or not target_node.verified:
            return 0

        # Build forward DAG edges strictly across verified nodes along SUPPORT_DEPENDENCY_KINDS
        # preserving distinct typed support edges between the same endpoints!
        fwd: dict[str, list[str]] = {nid: [] for nid, n in proj_nodes.items() if n.verified}
        for nid, n in proj_nodes.items():
            if not n.verified:
                continue
            for e in self.get_outgoing_edges(project_id, nid, SUPPORT_DEPENDENCY_KINDS):
                tgt = proj_nodes.get(e.target_id)
                if tgt is not None and tgt.verified and e.target_id != nid:
                    fwd[e.target_id].append(e.source_id)

        # Group verified origin SEED / AXIOM nodes by distinct lineage_root_id (or own id)
        origins_by_lineage: dict[str, list[str]] = {}
        for n in proj_nodes.values():
            if n.id == node_id or not n.verified:
                continue
            if n.kind in (NodeKind.SEED, NodeKind.AXIOM):
                lin = n.lineage_root_id or n.id
                origins_by_lineage.setdefault(lin, []).append(n.id)

        if not origins_by_lineage:
            return 0

        # Tuple-tagged vertex namespace prevents collisions with arbitrary string GraphNode IDs
        SRC: tuple[str, ...] = ("SRC",)
        SNK: tuple[str, ...] = ("NODE", node_id)
        cap: dict[tuple[str, ...], dict[tuple[str, ...], int]] = {}

        def _add_edge(u: tuple[str, ...], v: tuple[str, ...], c: int = 1) -> None:
            cap.setdefault(u, {})[v] = cap.get(u, {}).get(v, 0) + c
            cap.setdefault(v, {}).setdefault(u, 0)

        for lin, origin_ids in origins_by_lineage.items():
            lin_node: tuple[str, ...] = ("LIN", lin)
            _add_edge(SRC, lin_node, 1)
            for oid in origin_ids:
                _add_edge(lin_node, ("NODE", oid), 1)

        for nid, n in proj_nodes.items():
            if not n.verified:
                continue
            for nxt in fwd.get(nid, ()):
                _add_edge(("NODE", nid), ("NODE", nxt), 1)

        flow = 0
        while True:
            parent: dict[tuple[str, ...], tuple[str, ...] | None] = {SRC: None}
            q: deque[tuple[str, ...]] = deque([SRC])
            while q and SNK not in parent:
                u = q.popleft()
                for v, rem in cap.get(u, {}).items():
                    if rem > 0 and v not in parent:
                        parent[v] = u
                        q.append(v)
            if SNK not in parent:
                break
            flow += 1
            cur = SNK
            while cur != SRC:
                prev = parent[cur]
                assert prev is not None
                cap[prev][cur] -= 1
                cap[cur][prev] += 1
                cur = prev

        return flow

    def compute_fruitfulness(self, project_id: str, node_id: str) -> FruitfulnessReport:
        """Compute intrinsic fruitfulness strictly from verified compression, reach, & debt."""
        proj_nodes = self._nodes.get(project_id, {})
        node = proj_nodes.get(node_id)
        if node is None:
            raise StoreError(f"Unknown node {node_id} in project {project_id}")

        hard_dependents = [proj_nodes[nid] for nid in self.ripple_invalidation(project_id, node_id)]
        all_verified_theorems = [
            n for n in hard_dependents
            if n.kind == NodeKind.THEOREM and n.verified
        ]
        # Pre-existing verified targets ONLY (must precede node in immutable registration order,
        # original created_seq, and created_at so neither post-hoc corollaries nor updates can game C!)
        proj_reg = self._reg_orders.get(project_id, {})
        node_reg = proj_reg.get(node.id, 0)
        pre_existing_targets = sorted(
            [
                t for t in all_verified_theorems
                if t.created_seq < node.created_seq
                and proj_reg.get(t.id, node_reg) < node_reg
                and _created_at_not_after(t.created_at, node.created_at)
            ],
            key=lambda t: t.id,
        )

        # 1. Compression net of definition cost (Decimal-exact signed aggregate delta before floor)
        gross_savings_dec = sum(
            (
                Decimal(str(t.baseline_cost if t.baseline_cost is not None else t.cost))
                - Decimal(str(t.cost))
                for t in pre_existing_targets
            ),
            start=Decimal("0"),
        )
        net_savings_dec = max(Decimal("0"), gross_savings_dec - Decimal(str(node.cost)))
        compression = math.log2(1.0 + float(net_savings_dec))

        # 2. Cross-domain Unification: exp(Shannon entropy H) across verified target domains
        target_domains = [t.domain for t in pre_existing_targets if _is_nonblank_str(t.domain)]
        if target_domains:
            counts = Counter(target_domains)
            total_dom = len(target_domains)
            entropy = -sum((c / total_dom) * math.log(c / total_dom) for c in counts.values())
            unification = math.exp(entropy)
        else:
            unification = 0.0

        # 3. Equivalence / Independent Convergence: disjoint origin lineage paths
        equivalence = self._count_disjoint_origin_paths(project_id, node_id)

        # 4. Perturbation Rigidity: verified OBSTRUCTION boundary neighbors via REFUTED_BY
        verified_obstructions: set[str] = set()
        for e in self.get_outgoing_edges(project_id, node_id, frozenset({EdgeKind.REFUTED_BY})):
            tgt = proj_nodes.get(e.target_id)
            if tgt is not None and tgt.kind == NodeKind.OBSTRUCTION and tgt.verified:
                verified_obstructions.add(tgt.id)
        for e in self.get_incoming_edges(project_id, node_id, frozenset({EdgeKind.REFUTED_BY})):
            src = proj_nodes.get(e.source_id)
            if src is not None and src.kind == NodeKind.OBSTRUCTION and src.verified:
                verified_obstructions.add(src.id)
        obs_count = len(verified_obstructions)
        rigidity = 1.0 - (1.0 / (1.0 + obs_count)) if obs_count > 0 else 0.0

        # 5. Intrinsicness: passed invariance checks fraction
        inv_checks = node.metadata.get("invariance_checks")
        if isinstance(inv_checks, dict) and inv_checks:
            passed = sum(1 for v in inv_checks.values() if v is True)
            intrinsicness = passed / len(inv_checks)
        else:
            intrinsicness = 0.0

        # 6. Debt / Bloat: unverified descendants + unused definitions
        spawned_descendants: set[str] = set()
        sq: deque[str] = deque([node_id])
        while sq:
            curr = sq.popleft()
            for e in self.get_incoming_edges(
                project_id,
                curr,
                SUPPORT_DEPENDENCY_KINDS | frozenset({EdgeKind.SPAWNED_FROM}),
            ):
                if e.source_id != node_id and e.source_id not in spawned_descendants:
                    spawned_descendants.add(e.source_id)
                    sq.append(e.source_id)

        unverified_desc = sum(
            1 for nid in spawned_descendants
            if not proj_nodes[nid].verified
        )
        _PRODUCTIVE_DOWNSTREAM_KINDS = (NodeKind.THEOREM, NodeKind.OBSTRUCTION, NodeKind.EXPERIMENT)
        unused_child_defs = sum(
            1 for nid in spawned_descendants
            if proj_nodes[nid].kind == NodeKind.DEFINITION
            and not any(
                proj_nodes[d].kind in _PRODUCTIVE_DOWNSTREAM_KINDS and proj_nodes[d].verified
                for d in self.ripple_invalidation(project_id, nid)
            )
        )
        own_has_verified_use = any(
            proj_nodes[d].kind in _PRODUCTIVE_DOWNSTREAM_KINDS and proj_nodes[d].verified
            for d in self.ripple_invalidation(project_id, node_id)
        )
        own_unused_def = (
            1.0
            if node.kind == NodeKind.DEFINITION and not own_has_verified_use
            else 0.0
        )
        debt = float(unverified_desc + unused_child_defs) + own_unused_def

        # Composite score: strictly excludes raw degree and soft resonance counts
        productive_core = (
            compression
            * max(1.0, unification)
            * (1.0 + 0.5 * equivalence)
            * (1.0 + 0.5 * rigidity)
            * (1.0 + 0.25 * intrinsicness)
        )
        structural_bonus = (
            0.20 * rigidity
            + 0.10 * intrinsicness
            + (0.25 * max(0, equivalence - 1) if node.verified else 0.0)
        )
        score = (productive_core + structural_bonus) / (1.0 + debt)
        if compression == 0.0 and debt > 0.0:
            score -= 0.15 * debt

        return FruitfulnessReport(
            node_id=node_id,
            compression=compression,
            unification=unification,
            equivalence=equivalence,
            rigidity=rigidity,
            intrinsicness=intrinsicness,
            debt=debt,
            score=score,
            pre_existing_verified_targets=tuple(t.id for t in pre_existing_targets),
        )

    def _is_node_refuted(self, project_id: str, node_id: str) -> bool:
        proj_nodes = self._nodes.get(project_id, {})
        node = proj_nodes.get(node_id)
        if node is None:
            return False
        if node.metadata.get("refuted") is True:
            return True
        for e in self.get_outgoing_edges(project_id, node_id, frozenset({EdgeKind.REFUTED_BY})):
            tgt = proj_nodes.get(e.target_id)
            if tgt is not None and tgt.kind == NodeKind.OBSTRUCTION and tgt.verified:
                return True
        return False

    def count_repair_children(self, project_id: str, refuted_node_id: str) -> int:
        """Count post-refutation repair children of a counterexample-refuted node."""
        if not self._is_node_refuted(project_id, refuted_node_id):
            return 0
        proj_nodes = self._nodes.get(project_id, {})
        proj_reg = self._reg_orders.get(project_id, {})
        refutation_regs = [
            proj_reg.get(e.target_id, 0)
            for e in self.get_outgoing_edges(project_id, refuted_node_id, frozenset({EdgeKind.REFUTED_BY}))
            if (tgt := proj_nodes.get(e.target_id)) is not None
            and tgt.kind == NodeKind.OBSTRUCTION
            and tgt.verified
        ]
        min_ref_reg = min(refutation_regs) if refutation_regs else 0

        count = 0
        for e in self.get_incoming_edges(project_id, refuted_node_id, frozenset({EdgeKind.SPAWNED_FROM})):
            ch = proj_nodes.get(e.source_id)
            if ch is None:
                continue
            if e.metadata.get("repair") is False or ch.metadata.get("repair") is False:
                continue
            if e.metadata.get("repair") is True or ch.metadata.get("repair") is True:
                count += 1
                continue
            if (
                ch.kind in (NodeKind.CONJECTURE, NodeKind.SEED, NodeKind.DEFINITION, NodeKind.AXIOM)
                and proj_reg.get(ch.id, 0) > min_ref_reg
            ):
                count += 1
        return count

    def can_spawn_repair_child(self, project_id: str, refuted_node_id: str) -> bool:
        """Allow at most 1 repair child for a counterexample-refuted node."""
        if not self._is_node_refuted(project_id, refuted_node_id):
            return True
        return self.count_repair_children(project_id, refuted_node_id) < 1

    def evaluate_circuit_breakers(
        self,
        project_id: str,
        lineage_root_id: str,
        *,
        total_allowance_spent: float = 0.0,
        lineage_allowance_spent: float = 0.0,
        recent_cycle_deltas: Sequence[float] = (),
        proposed_repair_parent_id: str | None = None,
    ) -> CircuitBreakerReport:
        """Evaluate all four deterministic rabbit-hole circuit breakers for a lineage."""
        proj_nodes = self._nodes.get(project_id, {})
        lineage_nodes = sorted(
            [
                n for n in proj_nodes.values()
                if n.id == lineage_root_id or n.lineage_root_id == lineage_root_id
            ],
            key=lambda n: (n.created_seq, n.id),
        )

        triggered: set[str] = set()

        # 1. BAROQUE_FREEZE: >=3 consecutive DEFINITION nodes with 0 verified downstream theorems.
        # An intermediate definition with >=1 verified downstream theorem resets the streak.
        _PRODUCTIVE_DOWNSTREAM_KINDS = (NodeKind.THEOREM, NodeKind.OBSTRUCTION, NodeKind.EXPERIMENT)
        consecutive_unused_defs = 0
        for n in lineage_nodes:
            if n.kind != NodeKind.DEFINITION:
                continue
            has_verified_use = any(
                proj_nodes[d].kind in _PRODUCTIVE_DOWNSTREAM_KINDS and proj_nodes[d].verified
                for d in self.ripple_invalidation(project_id, n.id)
            )
            if has_verified_use:
                consecutive_unused_defs = 0
            else:
                consecutive_unused_defs += 1
        if consecutive_unused_defs >= 3:
            triggered.add("BAROQUE_FREEZE")

        # 2. STAGNATION_COOL: >=3 trailing consecutive cycles with delta <= 0 (positive gain resets)
        stagnation_streak = 0
        for delta in recent_cycle_deltas:
            if float(delta) > 0.0:
                stagnation_streak = 0
            else:
                stagnation_streak += 1
        epitaph: str | None = None
        reopen_condition: str | None = None
        if stagnation_streak >= 3:
            triggered.add("STAGNATION_COOL")
            raw_title = proj_nodes[lineage_root_id].title if lineage_root_id in proj_nodes else lineage_root_id
            clean_title = " ".join(str(raw_title).split())
            epitaph = (
                f"Cooled '{clean_title}' after {stagnation_streak} consecutive cycles without verified fruitfulness gain."
            )
            reopen_condition = (
                "Reopen only upon new verified external/cross-domain evidence or explicit human steering."
            )

        # 3. LINEAGE_BUDGET_CAP: strictly > 10.0% of total allowance without verified compression gain
        max_compression = max(
            (self.compute_fruitfulness(project_id, n.id).compression for n in lineage_nodes),
            default=0.0,
        )
        budget_share = (
            float(lineage_allowance_spent) / float(total_allowance_spent)
            if total_allowance_spent > 0.0
            else 0.0
        )
        over_ten_pct = (
            Decimal(str(lineage_allowance_spent))
            > (Decimal(str(total_allowance_spent)) * Decimal("0.10"))
            if total_allowance_spent > 0.0
            else False
        )
        if over_ten_pct and max_compression <= 0.0:
            triggered.add("LINEAGE_BUDGET_CAP")

        # 4. OBSTRUCTION_PIVOT: permits 1st repair child of a refuted node, blocks >=2nd repair child
        can_spawn_repair = True
        for n in lineage_nodes:
            if self._is_node_refuted(project_id, n.id):
                existing_repairs = self.count_repair_children(project_id, n.id)
                if existing_repairs >= 2:
                    triggered.add("OBSTRUCTION_PIVOT")
                    can_spawn_repair = False
                elif existing_repairs == 1 and proposed_repair_parent_id == n.id:
                    triggered.add("OBSTRUCTION_PIVOT")
                    can_spawn_repair = False
                elif existing_repairs >= 1 and proposed_repair_parent_id is None:
                    # 1st already exists (valid), further repair spawns on this node disallowed
                    can_spawn_repair = False

        return CircuitBreakerReport(
            lineage_root_id=lineage_root_id,
            triggered=frozenset(triggered),
            epitaph=epitaph,
            reopen_condition=reopen_condition,
            can_spawn_repair=can_spawn_repair,
            details={
                "consecutive_unused_definitions": consecutive_unused_defs,
                "stagnation_streak": stagnation_streak,
                "budget_share": budget_share,
                "max_compression": max_compression,
            },
        )
