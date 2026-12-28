"""Comprehensive unit tests for shared.graph (FANO-012/r2)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from shared.errors import StoreError
from shared.graph import (
     EdgeKind,
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    NodeKind,
    numerical_surprise_bits,
    passes_surprise_gate,
)
from shared.store import StateStore


@pytest.fixture
async def graph_env(tmp_path: Path):
    db_path = tmp_path / "graph_test.db"
    store = StateStore(db_path)
    await store.connect()
    kg = KnowledgeGraph(store)
    await kg.ensure_schema()
    yield store, kg, db_path
    await store.close()


# ── 1. ISOLATION_AND_RECONCILE ───────────────────────────────────────────────


async def test_project_isolation_persistence_reconcile_and_rollback(graph_env) -> None:
    store, kg, db_path = graph_env

    n1 = await kg.upsert_node(GraphNode(id="n1", project_id="proj-a", kind=NodeKind.DEFINITION, title="Balanced Zero", domain="foundations", verified=True, created_seq=1))
    n2 = await kg.upsert_node(GraphNode(id="n2", project_id="proj-a", kind=NodeKind.THEOREM, title="Phase Persistence", domain="algebra", verified=True, created_seq=2))
    n3 = await kg.upsert_node(GraphNode(id="n3", project_id="proj-a", kind=NodeKind.CONJECTURE, title="Old Conjecture", domain="algebra", verified=False, created_seq=3))
    foreign = await kg.upsert_node(GraphNode(id="f1", project_id="proj-b", kind=NodeKind.THEOREM, title="Foreign Theorem", domain="algebra", verified=True, created_seq=1))

    assert n1.id == "n1" and foreign.project_id == "proj-b"
    assert [n.id for n in kg.list_nodes("proj-a")] == ["n1", "n2", "n3"]
    assert [n.id for n in kg.list_nodes("proj-b")] == ["f1"]

    # Cross-project edges are strictly rejected with StoreError
    with pytest.raises(StoreError):
        await kg.upsert_edge(GraphEdge(project_id="proj-a", source_id="n2", target_id="f1", kind=EdgeKind.HARD_DEPENDENCY))
    with pytest.raises(StoreError):
        await kg.upsert_edge(GraphEdge(project_id="proj-b", source_id="f1", target_id="n1", kind=EdgeKind.RESONANCE_BRIDGE))

    # Valid edges and stale-edge deletion via sync_entity_edges
    await kg.sync_entity_edges(
        "proj-a",
        "n2",
        [EdgeKind.HARD_DEPENDENCY, EdgeKind.CONCEPT_MENTION],
        [
            GraphEdge(project_id="proj-a", source_id="n2", target_id="n1", kind=EdgeKind.HARD_DEPENDENCY),
            GraphEdge(project_id="proj-a", source_id="n2", target_id="n3", kind=EdgeKind.CONCEPT_MENTION),
        ],
    )
    assert {(e.target_id, e.kind) for e in kg.get_outgoing_edges("proj-a", "n2")} == {
        ("n1", EdgeKind.HARD_DEPENDENCY),
        ("n3", EdgeKind.CONCEPT_MENTION),
    }

    # Reconcile removing stale n3 mention
    await kg.sync_entity_edges(
        "proj-a",
        "n2",
        [EdgeKind.HARD_DEPENDENCY, EdgeKind.CONCEPT_MENTION],
        [GraphEdge(project_id="proj-a", source_id="n2", target_id="n1", kind=EdgeKind.HARD_DEPENDENCY)],
    )
    assert [(e.target_id, e.kind) for e in kg.get_outgoing_edges("proj-a", "n2")] == [
        ("n1", EdgeKind.HARD_DEPENDENCY),
    ]

    # Mid-reconciliation exception (e.g. 2nd edge points to foreign node f1) rolls back BOTH SQLite and in-memory cache!
    with pytest.raises(StoreError):
        await kg.sync_entity_edges(
            "proj-a",
            "n2",
            [EdgeKind.HARD_DEPENDENCY, EdgeKind.CONCEPT_MENTION],
            [
                GraphEdge(project_id="proj-a", source_id="n2", target_id="n3", kind=EdgeKind.CONCEPT_MENTION),
                GraphEdge(project_id="proj-a", source_id="n2", target_id="f1", kind=EdgeKind.HARD_DEPENDENCY),
            ],
        )
    # In-memory cache still has the pre-failure edge n2 -> n1 and NOT n2 -> n3
    assert [(e.target_id, e.kind) for e in kg.get_outgoing_edges("proj-a", "n2")] == [
        ("n1", EdgeKind.HARD_DEPENDENCY),
    ]

    # Close and reopen StateStore: persisted rows match rolled-back state
    await store.close()
    reopened = StateStore(db_path)
    await reopened.connect()
    try:
        kg2 = KnowledgeGraph(reopened)
        await kg2.ensure_schema()
        assert [n.id for n in kg2.list_nodes("proj-a")] == ["n1", "n2", "n3"]
        assert [(e.target_id, e.kind) for e in kg2.get_outgoing_edges("proj-a", "n2")] == [
            ("n1", EdgeKind.HARD_DEPENDENCY),
        ]
    finally:
        await reopened.close()
    await store.connect()

    # Attempt 2 Finding 1 regression: Cancellation during post-commit cache hydration settles reload before propagating CancelledError!
    import asyncio
    kg_cancel = KnowledgeGraph(store)
    await kg_cancel.ensure_schema()
    orig_reload = kg_cancel._reload_project_cache
    cancel_armed = True

    async def cancel_once_reload(pid: str) -> None:
        nonlocal cancel_armed
        if cancel_armed:
            cancel_armed = False
            t = asyncio.current_task()
            assert t is not None
            t.cancel()
            await asyncio.sleep(0)  # raises CancelledError inside first reload attempt
        await orig_reload(pid)

    kg_cancel._reload_project_cache = cancel_once_reload  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        await kg_cancel.sync_entity_edges(
            "proj-a",
            "n2",
            [EdgeKind.HARD_DEPENDENCY],
            [GraphEdge(project_id="proj-a", source_id="n2", target_id="n3", kind=EdgeKind.HARD_DEPENDENCY)],
        )
    # In-memory cache MUST match committed SQLite edge n2 -> n3 immediately after CancelledError!
    assert [(e.target_id, e.kind) for e in kg_cancel.get_outgoing_edges("proj-a", "n2")] == [
        ("n3", EdgeKind.HARD_DEPENDENCY),
    ]


# ── 2. TOPOLOGY_AND_ABLATION ─────────────────────────────────────────────────


async def test_topology_neighborhood_bridges_and_soft_edge_exclusion(graph_env) -> None:
    _, kg, _ = graph_env

    await kg.upsert_node(GraphNode(id="ax", project_id="p1", kind=NodeKind.AXIOM, title="Triadic Selection", domain="finite_geometry", verified=True, created_seq=1))
    await kg.upsert_node(GraphNode(id="def1", project_id="p1", kind=NodeKind.DEFINITION, title="Symmetric Difference Triad", domain="finite_geometry", verified=True, created_seq=2))
    await kg.upsert_node(GraphNode(id="thm_hard", project_id="p1", kind=NodeKind.THEOREM, title="PG(2,2) Incidence Theorem", domain="finite_geometry", verified=True, created_seq=3))
    await kg.upsert_node(GraphNode(id="thm_evid", project_id="p1", kind=NodeKind.THEOREM, title="PG(2,2) Automorphism Order 168", domain="finite_geometry", verified=True, created_seq=3))
    await kg.upsert_node(GraphNode(id="thm_soft_only", project_id="p1", kind=NodeKind.THEOREM, title="Independent Theorem Mentioning Def1", domain="music", verified=True, created_seq=4))
    await kg.upsert_node(GraphNode(id="shaiva_src", project_id="p1", kind=NodeKind.SOURCE_PASSAGE, title="Pratyabhijna Three Roles", domain="kashmiri_shaivism", verified=True, created_seq=5))
    await kg.upsert_node(GraphNode(id="same_dom_peer", project_id="p1", kind=NodeKind.CONJECTURE, title="Second Geometry Note", domain="finite_geometry", verified=False, created_seq=6))
    await kg.upsert_node(GraphNode(id="motif", project_id="p1", kind=NodeKind.STRUCTURAL_MOTIF, title="2^3 - 1 Nonempty Role Selections", domain=None, verified=True, created_seq=7))

    # Foreign project motif control
    await kg.upsert_node(GraphNode(id="f_motif", project_id="p2", kind=NodeKind.STRUCTURAL_MOTIF, title="Foreign Motif", domain=None, verified=True, created_seq=1))
    await kg.upsert_node(GraphNode(id="f_a", project_id="p2", kind=NodeKind.SEED, title="FA", domain="d1", verified=True, created_seq=2))
    await kg.upsert_node(GraphNode(id="f_b", project_id="p2", kind=NodeKind.SEED, title="FB", domain="d2", verified=True, created_seq=3))
    await kg.upsert_edge(GraphEdge(project_id="p2", source_id="f_a", target_id="f_motif", kind=EdgeKind.RESONANCE_BRIDGE))
    await kg.upsert_edge(GraphEdge(project_id="p2", source_id="f_b", target_id="f_motif", kind=EdgeKind.RESONANCE_BRIDGE))

    # Hard dependency chain: thm_hard -> def1 -> ax, plus VERIFIED_EVIDENCE support thm_evid -> def1
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="def1", target_id="ax", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="thm_hard", target_id="def1", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="thm_evid", target_id="def1", kind=EdgeKind.VERIFIED_EVIDENCE))

    # Soft cycle on RESONANCE_BRIDGE / CONCEPT_MENTION must NOT break topological_prerequisites!
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="ax", target_id="thm_hard", kind=EdgeKind.RESONANCE_BRIDGE))
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="thm_soft_only", target_id="def1", kind=EdgeKind.CONCEPT_MENTION))
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="thm_soft_only", target_id="def1", kind=EdgeKind.RESONANCE_BRIDGE))

    # Cross-domain motif links: shaiva_src (kashmiri_shaivism) <-> motif <-> def1 & same_dom_peer (finite_geometry)
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="shaiva_src", target_id="motif", kind=EdgeKind.RESONANCE_BRIDGE))
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="def1", target_id="motif", kind=EdgeKind.RESONANCE_BRIDGE))
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="same_dom_peer", target_id="motif", kind=EdgeKind.RESONANCE_BRIDGE))

    topo = kg.topological_prerequisites("p1", ["thm_hard"])
    assert topo == ["ax", "def1", "thm_hard"]

    # Filtered 1-hop and 2-hop neighborhoods
    hard_1hop = {n.id for n in kg.get_neighborhood("p1", "def1", max_hops=1, include_hard=True, include_soft=False)}
    assert hard_1hop == {"ax", "thm_hard", "thm_evid"}
    soft_1hop = {n.id for n in kg.get_neighborhood("p1", "def1", max_hops=1, include_hard=False, include_soft=True)}
    assert soft_1hop == {"thm_soft_only", "motif"}
    soft_2hop = {n.id for n in kg.get_neighborhood("p1", "def1", max_hops=2, include_hard=False, include_soft=True)}
    assert {"thm_soft_only", "motif", "shaiva_src", "same_dom_peer"} <= soft_2hop

    # Cross-domain bridges: pairs shaiva_src with def1 and same_dom_peer, EXCLUDES (def1, same_dom_peer) same-domain and EXCLUDES foreign p2!
    bridges = kg.find_cross_domain_bridges("p1")
    bridge_pairs = {(b.left_node.id, b.right_node.id) for b in bridges}
    assert bridge_pairs == {("def1", "shaiva_src"), ("same_dom_peer", "shaiva_src")}
    assert all(b.motif_node.id == "motif" for b in bridges)

    # Ripple invalidation and ablation impact include HARD_DEPENDENCY + VERIFIED_EVIDENCE and exclude thm_soft_only!
    assert kg.ripple_invalidation("p1", "ax") == ["def1", "thm_evid", "thm_hard"]
    ablation = kg.ablation_impact("p1", "def1")
    assert ablation.impacted_verified_theorems == ("thm_evid", "thm_hard")
    assert "thm_soft_only" not in ablation.all_impacted_nodes
    assert ablation.lost_cross_domain_bridges == 1

    # Introducing an actual HARD_DEPENDENCY cycle raises StoreError
    await kg.upsert_edge(GraphEdge(project_id="p1", source_id="ax", target_id="thm_hard", kind=EdgeKind.HARD_DEPENDENCY))
    with pytest.raises(StoreError, match="Cycle"):
        kg.topological_prerequisites("p1", ["thm_hard"])


# ── 3. FRUITFULNESS_ANTI_BLOAT ───────────────────────────────────────────────


async def test_fruitfulness_component_isolation_and_anti_bloat_ranking(graph_env) -> None:
    _, kg, _ = graph_env

    # Pre-existing verified theorems across 3 domains (created_seq = 1..3, baseline_cost = 20, new cost = 6)
    for idx, dom in enumerate(("finite_geometry", "clifford_algebra", "music_svara"), start=1):
        await kg.upsert_node(GraphNode(
            id=f"pre_thm_{idx}", project_id="pf", kind=NodeKind.THEOREM,
            title=f"Landmark {idx}", domain=dom, verified=True,
            cost=6.0, baseline_cost=20.0, created_seq=idx,
            created_at="2026-01-01T01:00:00+00:00",
        ))
    # Matched 3 pre-existing theorems ALL in the SAME single domain (holding target count = 3 and compression identical!)
    for idx in (1, 2, 3):
        await kg.upsert_node(GraphNode(
            id=f"same_dom_thm_{idx}", project_id="pf", kind=NodeKind.THEOREM,
            title=f"Same Domain Landmark {idx}", domain="finite_geometry", verified=True,
            cost=6.0, baseline_cost=20.0, created_seq=idx,
            created_at="2026-01-01T01:00:00+00:00",
        ))
    # Pair of pre-existing theorems with signed cost increase (11->1 and 1->11, aggregate savings 0)
    await kg.upsert_node(GraphNode(id="signed_thm_a", project_id="pf", kind=NodeKind.THEOREM, title="Signed A", domain="d1", verified=True, cost=1.0, baseline_cost=11.0, created_seq=2, created_at="2026-01-01T01:00:00+00:00"))
    await kg.upsert_node(GraphNode(id="signed_thm_b", project_id="pf", kind=NodeKind.THEOREM, title="Signed B", domain="d2", verified=True, cost=11.0, baseline_cost=1.0, created_seq=2, created_at="2026-01-01T01:00:00+00:00"))
    # Timezone-offset theorem registered early in reg_order/seq but with temporally LATER UTC instant (05:00Z > 10:00+05:30 == 04:30Z)
    await kg.upsert_node(GraphNode(id="tz_later_thm", project_id="pf", kind=NodeKind.THEOREM, title="Later UTC Theorem", domain="d1", verified=True, cost=1.0, baseline_cost=20.0, created_seq=2, created_at="2026-01-01T05:00:00+00:00"))

    # Disjoint origin seeds from 2 distinct lineages vs shared bottleneck test
    await kg.upsert_node(GraphNode(id="seed_l1", project_id="pf", kind=NodeKind.SEED, title="Seed L1", domain="finite_geometry", verified=True, created_seq=1, lineage_root_id="L1"))
    await kg.upsert_node(GraphNode(id="seed_l2", project_id="pf", kind=NodeKind.SEED, title="Seed L2", domain="kashmiri_shaivism", verified=True, created_seq=1, lineage_root_id="L2"))

    # Concise multi-domain unifier definition (created_seq = 10, cost = 4.0)
    await kg.upsert_node(GraphNode(
        id="def_unifier", project_id="pf", kind=NodeKind.DEFINITION,
        title="Structured Zero Fiber", domain="foundations", verified=True,
        cost=4.0, created_seq=10,
        metadata={"invariance_checks": {"relabeling": True, "shared_drift": True, "clock_reparameterization": True, "coordinate_change": False}},
    ))
    for idx in (1, 2, 3):
        await kg.upsert_edge(GraphEdge(project_id="pf", source_id=f"pre_thm_{idx}", target_id="def_unifier", kind=EdgeKind.HARD_DEPENDENCY))
    # Two disjoint seed paths into def_unifier
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_unifier", target_id="seed_l1", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_unifier", target_id="seed_l2", kind=EdgeKind.HARD_DEPENDENCY))
    # One verified perturbation obstruction wall around def_unifier
    await kg.upsert_node(GraphNode(id="obs_wall", project_id="pf", kind=NodeKind.OBSTRUCTION, title="Dropped Balance Breaks Memory", domain="foundations", verified=True, created_seq=11))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_unifier", target_id="obs_wall", kind=EdgeKind.REFUTED_BY))

    rep_unifier = kg.compute_fruitfulness("pf", "def_unifier")
    # Net savings = 3 * (20 - 6) - 4 = 38 -> log2(39)
    assert rep_unifier.compression == pytest.approx(math.log2(39.0))
    assert rep_unifier.unification == pytest.approx(3.0)  # exp(ln 3) = 3 uniform domains
    assert rep_unifier.equivalence == 2
    assert rep_unifier.rigidity == pytest.approx(0.5)
    assert rep_unifier.intrinsicness == pytest.approx(0.75)
    assert rep_unifier.debt == pytest.approx(0.0)

    # Paired control A: 3 targets in 1 domain vs 3 targets across 3 domains (identical target count & compression, unification 1.0 vs 3.0!)
    await kg.upsert_node(GraphNode(id="def_1dom", project_id="pf", kind=NodeKind.DEFINITION, title="Single Domain Helper", domain="finite_geometry", verified=True, cost=4.0, created_seq=10, created_at="2026-01-01T02:00:00+00:00"))
    for idx in (1, 2, 3):
        await kg.upsert_edge(GraphEdge(project_id="pf", source_id=f"same_dom_thm_{idx}", target_id="def_1dom", kind=EdgeKind.HARD_DEPENDENCY))
    rep_1dom = kg.compute_fruitfulness("pf", "def_1dom")
    assert rep_1dom.compression == pytest.approx(rep_unifier.compression)
    assert rep_1dom.unification == pytest.approx(1.0)

    # Paired control B: High definition cost OR net-negative aggregate target cost (11->1 and 1->11 plus def cost 1) -> compression == 0.0!
    await kg.upsert_node(GraphNode(id="def_bloated_cost", project_id="pf", kind=NodeKind.DEFINITION, title="Huge Definition", domain="finite_geometry", verified=True, cost=50.0, created_seq=10))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="pre_thm_1", target_id="def_bloated_cost", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_bloated_cost").compression == 0.0

    await kg.upsert_node(GraphNode(id="def_signed_growth", project_id="pf", kind=NodeKind.DEFINITION, title="Cost Grower", domain="d1", verified=True, cost=1.0, created_seq=10, lineage_root_id="L_GROW"))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="signed_thm_a", target_id="def_signed_growth", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="signed_thm_b", target_id="def_signed_growth", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_signed_growth").compression == 0.0
    assert kg.evaluate_circuit_breakers("pf", "L_GROW", total_allowance_spent=100.0, lineage_allowance_spent=11.0).triggered == frozenset({"LINEAGE_BUDGET_CAP"})

    # Timezone-normalized created_at check: 2026-01-01T10:00:00+05:30 is 04:30 UTC < 05:00 UTC, so tz_later_thm is excluded!
    await kg.upsert_node(GraphNode(id="def_tz_earlier", project_id="pf", kind=NodeKind.DEFINITION, title="IST Earlier Def", domain="d1", verified=True, cost=1.0, created_seq=10, created_at="2026-01-01T10:00:00+05:30"))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="tz_later_thm", target_id="def_tz_earlier", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_tz_earlier").compression == 0.0

    # Paired control C: Shared edge bottleneck gives equivalence == 1, while shared vertex with ZERO shared edges gives equivalence == 2!
    await kg.upsert_node(GraphNode(id="bottleneck", project_id="pf", kind=NodeKind.DEFINITION, title="Shared Bottleneck", domain="foundations", verified=True, cost=1.0, created_seq=5))
    await kg.upsert_node(GraphNode(id="def_shared_path", project_id="pf", kind=NodeKind.DEFINITION, title="Downstream of Bottleneck", domain="foundations", verified=True, cost=1.0, created_seq=10))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="bottleneck", target_id="seed_l1", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="bottleneck", target_id="seed_l2", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_shared_path", target_id="bottleneck", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_shared_path").equivalence == 1

    await kg.upsert_node(GraphNode(id="shared_vtx_m", project_id="pf", kind=NodeKind.DEFINITION, title="Shared Vertex M", verified=True, cost=1.0, created_seq=5))
    await kg.upsert_node(GraphNode(id="branch_x", project_id="pf", kind=NodeKind.DEFINITION, title="Branch X", verified=True, cost=1.0, created_seq=6))
    await kg.upsert_node(GraphNode(id="branch_y", project_id="pf", kind=NodeKind.DEFINITION, title="Branch Y", verified=True, cost=1.0, created_seq=6))
    await kg.upsert_node(GraphNode(id="def_edge_disjoint", project_id="pf", kind=NodeKind.DEFINITION, title="Edge Disjoint Join", verified=True, cost=1.0, created_seq=10))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="shared_vtx_m", target_id="seed_l1", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="shared_vtx_m", target_id="seed_l2", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="branch_x", target_id="shared_vtx_m", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="branch_y", target_id="shared_vtx_m", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_edge_disjoint", target_id="branch_x", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_edge_disjoint", target_id="branch_y", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_edge_disjoint").equivalence == 2

    # Paired control D: Unverified seed origins and unverified intermediate nodes contribute ZERO equivalence!
    await kg.upsert_node(GraphNode(id="unver_seed_a", project_id="pf", kind=NodeKind.SEED, title="Unverified Seed A", verified=False, created_seq=1, lineage_root_id="UL_A"))
    await kg.upsert_node(GraphNode(id="unver_seed_b", project_id="pf", kind=NodeKind.SEED, title="Unverified Seed B", verified=False, created_seq=1, lineage_root_id="UL_B"))
    await kg.upsert_node(GraphNode(id="def_unver_origins", project_id="pf", kind=NodeKind.DEFINITION, title="Unverified Origins Def", verified=True, cost=4.0, created_seq=10))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="pre_thm_1", target_id="def_unver_origins", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_unver_origins", target_id="unver_seed_a", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_unver_origins", target_id="unver_seed_b", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_unver_origins").equivalence == 0

    await kg.upsert_node(GraphNode(id="unver_mid", project_id="pf", kind=NodeKind.DEFINITION, title="Unverified Intermediate", verified=False, cost=1.0, created_seq=6))
    await kg.upsert_node(GraphNode(id="def_via_unver_mid", project_id="pf", kind=NodeKind.DEFINITION, title="Via Unverified Mid", verified=True, cost=4.0, created_seq=10))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="unver_mid", target_id="seed_l1", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_via_unver_mid", target_id="unver_mid", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_via_unver_mid").equivalence == 0

    # Paired control E: Rigidity isolated — unverified OBSTRUCTION gives 0.0; verifying that OBSTRUCTION raises rigidity to 0.5
    await kg.upsert_node(GraphNode(id="def_rig_iso", project_id="pf", kind=NodeKind.DEFINITION, title="Rigidity Isolation Def", verified=True, cost=4.0, created_seq=10))
    await kg.upsert_node(GraphNode(id="obs_toggle", project_id="pf", kind=NodeKind.OBSTRUCTION, title="Candidate Counterexample", verified=False, created_seq=11))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="def_rig_iso", target_id="obs_toggle", kind=EdgeKind.REFUTED_BY))
    rep_rig_0 = kg.compute_fruitfulness("pf", "def_rig_iso")
    assert rep_rig_0.rigidity == pytest.approx(0.0)
    await kg.upsert_node(GraphNode(id="obs_toggle", project_id="pf", kind=NodeKind.OBSTRUCTION, title="Verified Counterexample", verified=True))
    rep_rig_1 = kg.compute_fruitfulness("pf", "def_rig_iso")
    assert rep_rig_1.rigidity == pytest.approx(0.5)
    assert rep_rig_1.score > rep_rig_0.score

    # Paired control F: Intrinsicness isolated — 0/2 vs 1/2 vs 2/2 invariance checks on identical structure
    await kg.upsert_node(GraphNode(id="def_inv_iso", project_id="pf", kind=NodeKind.DEFINITION, title="Intrinsicness Isolation Def", verified=True, cost=4.0, created_seq=10, metadata={"invariance_checks": {"relabeling": False, "clock_reparam": False}}))
    rep_inv_0 = kg.compute_fruitfulness("pf", "def_inv_iso")
    assert rep_inv_0.intrinsicness == pytest.approx(0.0)
    await kg.upsert_node(GraphNode(id="def_inv_iso", project_id="pf", kind=NodeKind.DEFINITION, title="Intrinsicness Isolation Def", verified=True, cost=4.0, metadata={"invariance_checks": {"relabeling": True, "clock_reparam": False}}))
    rep_inv_half = kg.compute_fruitfulness("pf", "def_inv_iso")
    assert rep_inv_half.intrinsicness == pytest.approx(0.5)
    await kg.upsert_node(GraphNode(id="def_inv_iso", project_id="pf", kind=NodeKind.DEFINITION, title="Intrinsicness Isolation Def", verified=True, cost=4.0, metadata={"invariance_checks": {"relabeling": True, "clock_reparam": True}}))
    rep_inv_full = kg.compute_fruitfulness("pf", "def_inv_iso")
    assert rep_inv_full.intrinsicness == pytest.approx(1.0)
    assert rep_inv_full.score > rep_inv_half.score > rep_inv_0.score

    # Paired control G: Debt isolated — separate unused-definition debt from unverified-descendant debt (including unverified OBSTRUCTION)
    await kg.upsert_node(GraphNode(id="def_debt_iso", project_id="pf", kind=NodeKind.DEFINITION, title="Debt Isolation Def", verified=True, cost=4.0, created_seq=10))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="pre_thm_1", target_id="def_debt_iso", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_debt_iso").debt == pytest.approx(0.0)
    await kg.upsert_node(GraphNode(id="child_unver_obs", project_id="pf", kind=NodeKind.OBSTRUCTION, title="Unverified Obstruction Child", verified=False, created_seq=11))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="child_unver_obs", target_id="def_debt_iso", kind=EdgeKind.SPAWNED_FROM))
    assert kg.compute_fruitfulness("pf", "def_debt_iso").debt == pytest.approx(1.0)
    await kg.upsert_node(GraphNode(id="child_unver_obs", project_id="pf", kind=NodeKind.OBSTRUCTION, title="Verified Obstruction Child", verified=True))
    assert kg.compute_fruitfulness("pf", "def_debt_iso").debt == pytest.approx(0.0)
    await kg.upsert_node(GraphNode(id="child_verified_unused_def", project_id="pf", kind=NodeKind.DEFINITION, title="Verified Unused Child Def", verified=True, created_seq=12))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="child_verified_unused_def", target_id="def_debt_iso", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_debt_iso").debt == pytest.approx(1.0)

    # Adversary 1: Baroque chain of 4 unverified definitions (1 own unused def + 3 unused child defs + 3 unverified descendants = exact 7.0)
    prev = "baroque_1"
    await kg.upsert_node(GraphNode(id=prev, project_id="pf", kind=NodeKind.DEFINITION, title="Baroque 1", domain="foundations", verified=False, cost=3.0, created_seq=12))
    for i in (2, 3, 4):
        cid = f"baroque_{i}"
        await kg.upsert_node(GraphNode(id=cid, project_id="pf", kind=NodeKind.DEFINITION, title=f"Baroque {i}", domain="foundations", verified=False, cost=3.0, created_seq=11 + i))
        await kg.upsert_edge(GraphEdge(project_id="pf", source_id=cid, target_id=prev, kind=EdgeKind.HARD_DEPENDENCY))
        prev = cid
    rep_baroque = kg.compute_fruitfulness("pf", "baroque_1")
    assert rep_baroque.debt == pytest.approx(7.0)

    # Adversary 2: Definition that only proves post-hoc self-invented corollaries (created_seq > def.created_seq)
    await kg.upsert_node(GraphNode(id="def_self_homework", project_id="pf", kind=NodeKind.DEFINITION, title="Self Homework Def", domain="foundations", verified=True, cost=2.0, created_seq=20))
    await kg.upsert_node(GraphNode(id="post_hoc_thm", project_id="pf", kind=NodeKind.THEOREM, title="Post-hoc Corollary", domain="foundations", verified=True, cost=2.0, baseline_cost=30.0, created_seq=21))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="post_hoc_thm", target_id="def_self_homework", kind=EdgeKind.HARD_DEPENDENCY))
    rep_self_hw = kg.compute_fruitfulness("pf", "def_self_homework")
    assert rep_self_hw.compression == 0.0

    # Regression for Finding 1: Re-upserting post_hoc_thm omitting created_seq (default 0) OR passing backdated created_seq=1
    # preserves original registration sequence (21) and CANNOT confer retroactive compression credit!
    updated_post_hoc = await kg.upsert_node(GraphNode(
        id="post_hoc_thm", project_id="pf", kind=NodeKind.THEOREM,
        title="Post-hoc Corollary Updated", domain="foundations", verified=True,
        cost=1.0, baseline_cost=30.0,  # default created_seq=0
    ))
    assert updated_post_hoc.created_seq == 21
    assert kg.compute_fruitfulness("pf", "def_self_homework").compression == 0.0
    assert kg.compute_fruitfulness("pf", "def_self_homework").pre_existing_verified_targets == ()

    backdated_update = await kg.upsert_node(GraphNode(
        id="post_hoc_thm", project_id="pf", kind=NodeKind.THEOREM,
        title="Post-hoc Corollary Backdate Attempt", domain="foundations", verified=True,
        cost=1.0, baseline_cost=30.0, created_seq=1,
    ))
    assert backdated_update.created_seq == 21
    assert kg.compute_fruitfulness("pf", "def_self_homework").compression == 0.0

    # Also verify a brand-new post-hoc theorem inserted after def_self_homework with omitted created_seq (0) or backdated seq=1 gets zero pre-existing credit
    auto_seq_post_hoc = await kg.upsert_node(GraphNode(
        id="post_hoc_thm_auto", project_id="pf", kind=NodeKind.THEOREM,
        title="Auto Seq Post-hoc", domain="foundations", verified=True,
        cost=1.0, baseline_cost=30.0,
    ))
    assert auto_seq_post_hoc.created_seq > 20
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="post_hoc_thm_auto", target_id="def_self_homework", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_node(GraphNode(
        id="post_hoc_thm_spoof", project_id="pf", kind=NodeKind.THEOREM,
        title="Spoofed Seq Post-hoc", domain="foundations", verified=True,
        cost=1.0, baseline_cost=30.0, created_seq=1,
    ))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="post_hoc_thm_spoof", target_id="def_self_homework", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "def_self_homework").compression == 0.0

    # Adversary 3: High-degree unverified resonance hub linked via soft edges to all 3 pre-existing theorems
    await kg.upsert_node(GraphNode(id="resonance_hub", project_id="pf", kind=NodeKind.CONJECTURE, title="Poetic Hub", domain="poetry", verified=False, cost=1.0, created_seq=10))
    for idx in (1, 2, 3):
        await kg.upsert_edge(GraphEdge(project_id="pf", source_id=f"pre_thm_{idx}", target_id="resonance_hub", kind=EdgeKind.RESONANCE_BRIDGE))
        await kg.upsert_edge(GraphEdge(project_id="pf", source_id=f"pre_thm_{idx}", target_id="resonance_hub", kind=EdgeKind.CONCEPT_MENTION))
    rep_hub = kg.compute_fruitfulness("pf", "resonance_hub")
    assert rep_hub.compression == 0.0 and rep_hub.unification == 0.0

    assert rep_unifier.score > rep_1dom.score > rep_self_hw.score
    assert rep_unifier.score > rep_hub.score
    assert rep_unifier.score > rep_baroque.score

    # Surprise bits boundary: < 10.0 rejected, == 10.0 accepted
    bits_exact_10 = numerical_surprise_bits(2 ** -12, 4)  # 12 - 2 = 10.0 bits
    assert bits_exact_10 == pytest.approx(10.0)
    assert passes_surprise_gate(bits_exact_10) is True

    bits_below_10 = numerical_surprise_bits(2 ** -11, 4)  # 11 - 2 = 9.0 bits
    assert bits_below_10 == pytest.approx(9.0)
    assert passes_surprise_gate(bits_below_10) is False

    # Zero-trial input uses max(1, expressions_tried) per frozen formula; negative raises ValueError
    assert numerical_surprise_bits(2 ** -10, 0) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        numerical_surprise_bits(2 ** -10, -1)

    # Synthetic vertex namespace collision & parallel typed-edge regressions
    for tricky_id in ("__SUPER_SRC__", "__LIN__:seed_l1"):
        await kg.upsert_node(GraphNode(id=tricky_id, project_id="pf", kind=NodeKind.DEFINITION, title=tricky_id, verified=True))
        assert kg.compute_fruitfulness("pf", tricky_id).equivalence == 0

    await kg.upsert_node(GraphNode(id="par_m", project_id="pf", kind=NodeKind.DEFINITION, title="Parallel M", verified=True))
    await kg.upsert_node(GraphNode(id="par_d", project_id="pf", kind=NodeKind.DEFINITION, title="Parallel D", verified=True))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="par_m", target_id="seed_l1", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="par_m", target_id="seed_l2", kind=EdgeKind.VERIFIED_EVIDENCE))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="par_d", target_id="par_m", kind=EdgeKind.HARD_DEPENDENCY))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="par_d", target_id="par_m", kind=EdgeKind.VERIFIED_EVIDENCE))
    assert kg.compute_fruitfulness("pf", "par_d").equivalence == 2

    # Decimal exact 0-gain boundary (2.2 - 2.0 - 0.2 == 0.0) & non-finite baseline_cost rejection
    with pytest.raises(StoreError):
        await kg.upsert_node(GraphNode(id="inf_base", project_id="pf", kind=NodeKind.THEOREM, title="Inf", verified=True, cost=1.0, baseline_cost=float("inf")))
    await kg.upsert_node(GraphNode(id="dec_thm", project_id="pf", kind=NodeKind.THEOREM, title="Decimal Thm", verified=True, cost=2.0, baseline_cost=2.2))
    await kg.upsert_node(GraphNode(id="dec_def", project_id="pf", kind=NodeKind.DEFINITION, title="Decimal Def", verified=True, cost=0.2))
    await kg.upsert_edge(GraphEdge(project_id="pf", source_id="dec_thm", target_id="dec_def", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.compute_fruitfulness("pf", "dec_def").compression == 0.0


# ── 4. BREAKERS ──────────────────────────────────────────────────────────────


async def test_circuit_breakers_positive_reset_and_boundary_controls(graph_env) -> None:
    _, kg, _ = graph_env

    # Lineage A: 3 consecutive unused definitions -> BAROQUE_FREEZE
    await kg.upsert_node(GraphNode(id="la_root", project_id="pb", kind=NodeKind.SEED, title="Lineage A", created_seq=1, lineage_root_id="la_root"))
    for i in (1, 2, 3):
        await kg.upsert_node(GraphNode(id=f"la_d{i}", project_id="pb", kind=NodeKind.DEFINITION, title=f"Unused Def {i}", created_seq=1 + i, lineage_root_id="la_root"))
    rep_baroque = kg.evaluate_circuit_breakers("pb", "la_root")
    assert rep_baroque.triggered == frozenset({"BAROQUE_FREEZE"})

    # Reset control: middle definition la_d2 gains a verified downstream theorem -> consecutive streak drops to 1 -> NO BAROQUE_FREEZE!
    await kg.upsert_node(GraphNode(id="la_thm", project_id="pb", kind=NodeKind.THEOREM, title="Verified Use of d2", verified=True, cost=3.0, baseline_cost=10.0, created_seq=10, lineage_root_id="la_root"))
    await kg.upsert_edge(GraphEdge(project_id="pb", source_id="la_thm", target_id="la_d2", kind=EdgeKind.HARD_DEPENDENCY))
    rep_baroque_reset = kg.evaluate_circuit_breakers("pb", "la_root")
    assert rep_baroque_reset.triggered == frozenset()

    # STAGNATION_COOL: fires on 3 non-positive cycles (including negative deltas) with single-line epitaph + reopen_condition
    await kg.upsert_node(GraphNode(id="la_multiline", project_id="pb", kind=NodeKind.SEED, title="Line 1\nLine 2", created_seq=1, lineage_root_id="la_multiline"))
    rep_multiline = kg.evaluate_circuit_breakers("pb", "la_multiline", recent_cycle_deltas=[0.0, 0.0, 0.0])
    assert rep_multiline.epitaph is not None and "\n" not in rep_multiline.epitaph and "Line 1 Line 2" in rep_multiline.epitaph

    rep_stag = kg.evaluate_circuit_breakers("pb", "la_root", recent_cycle_deltas=[0.0, -0.4, 0.0])
    assert rep_stag.triggered == frozenset({"STAGNATION_COOL"})
    assert rep_stag.epitaph is not None and "Lineage A" in rep_stag.epitaph and "\n" not in rep_stag.epitaph
    assert rep_stag.reopen_condition is not None

    # Positive gain breaking the streak does NOT fire STAGNATION_COOL
    rep_stag_reset = kg.evaluate_circuit_breakers("pb", "la_root", recent_cycle_deltas=[0.0, -0.2, 0.35, 0.0])
    assert rep_stag_reset.triggered == frozenset()

    # LINEAGE_BUDGET_CAP boundary controls on Lineage B (including float-rounding pairs 0.07/0.7 and 0.14/1.4!)
    await kg.upsert_node(GraphNode(id="lb_root", project_id="pb", kind=NodeKind.SEED, title="Lineage B", created_seq=1, lineage_root_id="lb_root"))
    # Exact 10.0% equality -> does NOT fire (even when 0.07 / 0.7 == 0.10000000000000002 in IEEE-754 float!)
    assert kg.evaluate_circuit_breakers("pb", "lb_root", total_allowance_spent=1000.0, lineage_allowance_spent=100.0).triggered == frozenset()
    assert kg.evaluate_circuit_breakers("pb", "lb_root", total_allowance_spent=0.7, lineage_allowance_spent=0.07).triggered == frozenset()
    assert kg.evaluate_circuit_breakers("pb", "lb_root", total_allowance_spent=1.4, lineage_allowance_spent=0.14).triggered == frozenset()
    # > 10.0% without verified compression -> FIRES
    assert kg.evaluate_circuit_breakers("pb", "lb_root", total_allowance_spent=1000.0, lineage_allowance_spent=100.01).triggered == frozenset({"LINEAGE_BUDGET_CAP"})
    # > 10.0% WITH pre-existing verified compression -> EXEMPT (does NOT fire!)
    await kg.upsert_node(GraphNode(id="pre_old_thm", project_id="pb", kind=NodeKind.THEOREM, title="Older Theorem", verified=True, cost=4.0, baseline_cost=15.0, created_seq=2))
    await kg.upsert_node(GraphNode(id="lb_good_def", project_id="pb", kind=NodeKind.DEFINITION, title="Compressive Def", verified=True, cost=2.0, created_seq=5, lineage_root_id="lb_root"))
    await kg.upsert_edge(GraphEdge(project_id="pb", source_id="pre_old_thm", target_id="lb_good_def", kind=EdgeKind.HARD_DEPENDENCY))
    assert kg.evaluate_circuit_breakers("pb", "lb_root", total_allowance_spent=1000.0, lineage_allowance_spent=250.0).triggered == frozenset()

    # OBSTRUCTION_PIVOT: pre-refutation experiments do NOT consume the 1st repair slot; 1st post-refutation repair is allowed and 2nd is blocked
    await kg.upsert_node(GraphNode(id="lc_root", project_id="pb", kind=NodeKind.SEED, title="Lineage C", created_seq=1, lineage_root_id="lc_root"))
    await kg.upsert_node(GraphNode(id="lc_conj", project_id="pb", kind=NodeKind.CONJECTURE, title="Refuted Claim", created_seq=2, lineage_root_id="lc_root"))
    await kg.upsert_node(GraphNode(id="lc_prior_exp", project_id="pb", kind=NodeKind.EXPERIMENT, title="Pre-refutation Experiment", verified=True, created_seq=2, lineage_root_id="lc_root"))
    await kg.upsert_edge(GraphEdge(project_id="pb", source_id="lc_prior_exp", target_id="lc_conj", kind=EdgeKind.SPAWNED_FROM))
    await kg.upsert_node(GraphNode(id="lc_obs", project_id="pb", kind=NodeKind.OBSTRUCTION, title="Counterexample Witness", verified=True, created_seq=3, lineage_root_id="lc_root"))
    await kg.upsert_edge(GraphEdge(project_id="pb", source_id="lc_conj", target_id="lc_obs", kind=EdgeKind.REFUTED_BY))

    assert kg.can_spawn_repair_child("pb", "lc_conj") is True
    assert kg.evaluate_circuit_breakers("pb", "lc_root", proposed_repair_parent_id="lc_conj").triggered == frozenset()
    # Add 1st repair child -> allowed, OBSTRUCTION_PIVOT does NOT fire
    await kg.upsert_node(GraphNode(id="lc_repair_1", project_id="pb", kind=NodeKind.CONJECTURE, title="Bounded Repair 1", created_seq=4, lineage_root_id="lc_root"))
    await kg.upsert_edge(GraphEdge(project_id="pb", source_id="lc_repair_1", target_id="lc_conj", kind=EdgeKind.SPAWNED_FROM))
    rep_1st = kg.evaluate_circuit_breakers("pb", "lc_root")
    assert rep_1st.triggered == frozenset()
    assert kg.can_spawn_repair_child("pb", "lc_conj") is False
    # Proposing or adding a 2nd repair child triggers OBSTRUCTION_PIVOT
    assert kg.evaluate_circuit_breakers("pb", "lc_root", proposed_repair_parent_id="lc_conj").triggered == frozenset({"OBSTRUCTION_PIVOT"})
    await kg.upsert_node(GraphNode(id="lc_repair_2", project_id="pb", kind=NodeKind.CONJECTURE, title="Excess Repair 2", created_seq=5, lineage_root_id="lc_root"))
    await kg.upsert_edge(GraphEdge(project_id="pb", source_id="lc_repair_2", target_id="lc_conj", kind=EdgeKind.SPAWNED_FROM))
    assert kg.evaluate_circuit_breakers("pb", "lc_root").triggered == frozenset({"OBSTRUCTION_PIVOT"})
