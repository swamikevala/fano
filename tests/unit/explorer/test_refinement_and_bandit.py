"""Offline Explorer checks using synthetic replies, real reviews, events and SQLite."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from explorer.src.engine import ExplorerEngine
from explorer.src.refinement import IterativeRefinementLoop
from explorer.src.review import ReviewPanel
from explorer.src.seed_manager import SeedManager
from shared.config import Config
from shared.events import EventBus
from shared.graph import EdgeKind, GraphEdge, GraphNode, KnowledgeGraph, NodeKind
from shared.models import Event, InsightStatus, SeedStatus, Verdict
from shared.store import StateStore
from shared.verification import is_insight_verified_for_current_statement, statement_digest
from tests.unit.explorer.test_explorer import (
    NOW,
    SAMPLE_PROJECT,
    TEST_CONFIG_DATA,
    make_config,
    make_consensus_result,
    make_insight,
    make_llm_response,
    make_seed,
    make_thread,
)

PID = SAMPLE_PROJECT.id


@pytest.fixture
async def db(store: StateStore) -> StateStore:
    await store.create_project(SAMPLE_PROJECT)
    return store


def incidence(first_line: list[int]) -> str:
    return json.dumps({
        "kind": "fano_incidence", "proposition": "fano_plane_pg22",
        "points": list(range(7)),
        "lines": [first_line, [1, 2, 4], [2, 3, 5], [3, 4, 6], [4, 5, 0], [5, 6, 1], [6, 0, 2]],
    })


async def add_claim(db, text, status=InsightStatus.EXTRACTED):
    seed = make_seed()
    thread = make_thread(seed.id)
    insight = make_insight(thread.id, text, status)
    await db.create_seed(seed)
    await db.create_thread(thread)
    await db.create_insight(insight)
    return seed, insight


def event(topic, **payload):
    return Event(topic, NOW, "test", payload, "corr")


class TestRefinementLoop:
    async def test_counterexample_repair_and_pivot(self, db):
        seed, claim = await add_claim(db, incidence([0, 1, 2]))
        consensus = AsyncMock()
        consensus.run.return_value = make_consensus_result(Verdict.ACCEPT)
        panel = ReviewPanel(consensus, db, EventBus(db))
        assert await panel.review(claim, SAMPLE_PROJECT) == InsightStatus.DISPUTED
        graph = KnowledgeGraph(db)
        llm = AsyncMock()
        corrected = incidence([0, 1, 3])
        llm.send.return_value = make_llm_response(corrected)
        loop = IterativeRefinementLoop(db, llm, panel, make_config(), graph)
        panel.review = AsyncMock(wraps=panel.review)

        result = await loop.refine(claim, SAMPLE_PROJECT)
        assert result.rounds == 1
        assert "point_pair_incidence" in llm.send.await_args.args[1]
        submitted = panel.review.await_args.args[0]
        assert submitted.id != claim.id
        assert submitted.review_record == {
            "refined_from": claim.id, "statement_digest": statement_digest(corrected),
        }
        assert submitted.blessed_at is None
        original = await db.get_insight(claim.id)
        assert original.text == claim.text
        assert original.review_record["verification"]["outcome"] == "counterexample"
        revised = await db.get_insight(result.insight.id)
        assert revised.review_record["refined_from"] == claim.id
        assert revised.review_record["statement_digest"] != original.review_record["statement_digest"]
        assert is_insight_verified_for_current_statement(revised)

        obstruction, = graph.list_nodes(PID, NodeKind.OBSTRUCTION)
        assert obstruction.verified
        assert obstruction.metadata["witness"] == original.review_record["verification"]["witness"]
        edge, = graph.get_outgoing_edges(PID, claim.id, {EdgeKind.REFUTED_BY})
        assert edge.target_id == obstruction.id
        child_id, = result.repair_seed_ids
        assert (await db.get_seed(child_id)).parent_seed_id == seed.id
        assert not graph.can_spawn_repair_child(PID, claim.id)
        report = graph.evaluate_circuit_breakers(PID, seed.id, proposed_repair_parent_id=claim.id)
        assert "OBSTRUCTION_PIVOT" in report.triggered

        # A fresh loop with a cold graph cache sees the existing repair.
        llm.send.return_value = make_llm_response(claim.text)
        retry = IterativeRefinementLoop(db, llm, panel, make_config())
        assert (await retry.refine(claim, SAMPLE_PROJECT)).repair_seed_ids == ()
        assert len(await db.list_seeds(PID)) == 2

    @pytest.mark.parametrize("rounds", [0, 1, 2])
    async def test_bound_and_final_review_counterexample(self, db, rounds):
        _, claim = await add_claim(db, "Initial claim", InsightStatus.INTERESTING)
        config = deepcopy(TEST_CONFIG_DATA)
        config["explorer"]["max_refinement_rounds"] = rounds
        llm = AsyncMock()
        llm.send.side_effect = [
            make_llm_response("First revision"), make_llm_response(incidence([0, 1, 2])),
        ]
        consensus = AsyncMock()
        consensus.run.return_value = make_consensus_result(Verdict.ACCEPT)
        panel = ReviewPanel(consensus, db, EventBus(db))
        loop = IterativeRefinementLoop(db, llm, panel, Config.from_dict(config))
        result = await loop.refine(claim, SAMPLE_PROJECT)
        assert result.rounds == rounds == llm.send.await_count == consensus.run.await_count
        assert len(result.repair_seed_ids) == (1 if rounds == 2 else 0)
        if rounds == 2:
            assert result.insight.status == InsightStatus.DISPUTED

    async def test_stale_witness_and_unchanged_reply(self, db):
        _, claim = await add_claim(db, incidence([0, 1, 2]))
        consensus = AsyncMock()
        consensus.run.return_value = make_consensus_result(Verdict.ACCEPT)
        panel = ReviewPanel(consensus, db, EventBus(db))
        await panel.review(claim, SAMPLE_PROJECT)
        await db.update_insight(claim.id, text="Different statement")
        llm = AsyncMock()
        llm.send.return_value = make_llm_response(" Different   statement ")
        graph = KnowledgeGraph(db)
        loop = IterativeRefinementLoop(db, llm, panel, make_config(), graph)
        assert (await loop.refine(claim, SAMPLE_PROJECT)).rounds == 0
        assert "point_pair_incidence" not in llm.send.await_args.args[1]
        await graph.ensure_schema()
        assert graph.list_nodes(PID) == []
        assert len(await db.list_seeds(PID)) == 1

    async def test_engine_uses_dissent_and_marks_even_empty_extractions(self, db):
        await db.create_seed(make_seed())
        llm = AsyncMock()
        exchange = make_llm_response("exchange")
        llm.send.side_effect = [
            *[exchange] * 4, make_llm_response("INSIGHT 1: Initial claim"),
            make_llm_response("Sharper claim"),
            *[exchange] * 4, make_llm_response(""),
            *[exchange] * 4, make_llm_response(""),
        ]
        consensus = AsyncMock()
        result = make_consensus_result(Verdict.UNCERTAIN)
        vote = replace(result.round_history[0].responses[0], reasoning="Missing boundary condition")
        history = [replace(result.round_history[0], responses=[vote])]
        consensus.run.side_effect = [
            replace(result, round_history=history), make_consensus_result(Verdict.ACCEPT),
        ]
        engine = ExplorerEngine(db, EventBus(db), llm, consensus, make_config())
        for expected in [4, 8, 12]:
            await engine.run_one_cycle()
            thread, = await db.list_threads(PID)
            assert len(await db.get_exchanges(thread.id)) == expected
        assert "Missing boundary condition" in llm.send.await_args_list[5].args[1]
        assert consensus.run.await_count == 2
        assert {i.text for i in await db.list_insights(PID)} == {"Initial claim", "Sharper claim"}


class TestBanditAndBreakers:
    async def test_verified_compression_beats_bloat_and_portfolio(self, db):
        fertile = make_seed(priority=6, exploration_count=2)
        bloated = make_seed(priority=9, exploration_count=1)
        frontier = replace(make_seed(priority=2), tags=["falsification"])
        resonance = replace(make_seed(priority=10), tags=["resonance"])
        for seed in [fertile, bloated, frontier, resonance]:
            await db.create_seed(seed)
        graph = KnowledgeGraph(db)
        await graph.upsert_node(GraphNode(
            "target", PID, NodeKind.THEOREM, "Earlier theorem", verified=True,
            baseline_cost=128, cost=2,
        ))
        await graph.upsert_node(GraphNode(
            "shortcut", PID, NodeKind.DEFINITION, "Shortcut", lineage_root_id=fertile.id,
        ))
        await graph.upsert_edge(GraphEdge(PID, "target", "shortcut", EdgeKind.HARD_DEPENDENCY))
        await graph.upsert_node(GraphNode(bloated.id, PID, NodeKind.SEED, "Verbose"))
        for index in range(8):
            await graph.upsert_node(GraphNode(str(index), PID, NodeKind.CONJECTURE, "Unverified"))
            await graph.upsert_edge(GraphEdge(PID, str(index), bloated.id, EdgeKind.SPAWNED_FROM))

        manager = SeedManager(db, EventBus(db), make_config())
        choices = [(await manager.select_next_seed(PID)).id for _ in range(20)]
        assert choices[0] == fertile.id
        assert Counter(choices) == {fertile.id: 12, frontier.id: 5, resonance.id: 3}

    async def test_ucb_and_endorsement(self, db):
        seed, claim = await add_claim(db, "Endorsed")
        await db.update_seed(seed.id, exploration_count=2)
        other = make_seed()
        await db.create_seed(other)
        bus = EventBus(db)
        engine = ExplorerEngine(db, bus, AsyncMock(), AsyncMock(), make_config())
        await engine.initialize()
        manager = SeedManager(db, bus, make_config())
        assert (await manager.select_next_seed(PID)).id == other.id
        await bus.publish(event("user.insight.endorsed", insight_id=claim.id))
        assert (await manager.select_next_seed(PID)).id == seed.id

    @pytest.mark.parametrize("reason", ["BAROQUE_FREEZE", "LINEAGE_BUDGET_CAP", "STAGNATION_COOL"])
    async def test_cooling_retires_lineage_and_preserves_notes(self, db, reason):
        root = replace(make_seed(), notes="original")
        sibling = replace(make_seed(), parent_seed_id=root.id)
        for seed in (root, sibling):
            await db.create_seed(seed)
        graph = KnowledgeGraph(db)
        manager = SeedManager(db, EventBus(db), make_config(), graph)
        if reason == "BAROQUE_FREEZE":
            for i in range(3):
                await graph.upsert_node(GraphNode(
                    str(i), PID, NodeKind.DEFINITION, "Unused", lineage_root_id=root.id,
                ))
        elif reason == "LINEAGE_BUDGET_CAP":
            await graph.upsert_node(GraphNode(
                root.id, PID, NodeKind.SEED, "Expensive",
                metadata={"total_allowance_spent": 100, "lineage_allowance_spent": 11},
            ))
        else:
            for _ in range(3):
                selected = await manager.select_next_seed(PID)
                await manager.record_exploration(selected.id)
                manager = SeedManager(db, EventBus(db), make_config())
        assert await manager.select_next_seed(PID) is None
        for seed in (root, sibling):
            saved = await db.get_seed(seed.id)
            assert saved.status == SeedStatus.RETIRED
            assert reason in saved.notes and "Reopen" in saved.notes
        assert "original" in (await db.get_seed(root.id)).notes

    @pytest.mark.parametrize("topic", ["user.insight.reconsider", "user.insight.reconsidered"])
    async def test_steering_reopens_cooled_seed_and_corrects_once(self, db, topic):
        seed, claim = await add_claim(db, "Earlier claim", InsightStatus.DISPUTED)
        graph = KnowledgeGraph(db)
        await graph.upsert_node(GraphNode(
            seed.id, PID, NodeKind.SEED, "Stalled", metadata={"recent_cycle_deltas": [0, -1, 0]},
        ))
        bus = EventBus(db)
        engine = ExplorerEngine(db, bus, AsyncMock(), AsyncMock(), make_config())
        await engine.initialize()
        manager = SeedManager(db, bus, make_config())
        assert await manager.select_next_seed(PID) is None
        await bus.publish(event(topic, insight_id=claim.id))
        assert (await db.get_insight(claim.id)).status == InsightStatus.EXTRACTED
        assert (await manager.select_next_seed(PID)).id == seed.id
        correction = event("user.seed.misunderstood", seed_id=seed.id, corrected_text="Corrected claim")
        await bus.publish(correction)
        await bus.publish(correction)
        assert (await db.get_seed(seed.id)).status == SeedStatus.RETIRED
        child, = await db.list_seeds(PID, status=SeedStatus.ACTIVE)
        assert child.parent_seed_id == seed.id
        assert child.priority == 10 and child.text == "Corrected claim"
        assert (await manager.select_next_seed(PID)).id == child.id
