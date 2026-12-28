"""Bounded revision of reviewed claims, preserving evidence on its original version."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from explorer.src.review import ReviewPanel
from shared.config import Config
from shared.graph import EdgeKind, GraphEdge, GraphNode, KnowledgeGraph, NodeKind
from shared.models import (
    ConsensusEngineInterface,
    ConsensusResult,
    ConsensusTaskInterface,
    Insight,
    InsightStatus,
    LLMClientInterface,
    Project,
    Seed,
    SeedStatus,
    SeedType,
    StateStoreInterface,
    Verdict,
    generate_id,
)
from shared.store import StateStore
from shared.verification import (
    VerificationRecord,
    is_valid_counterexample_record,
    statement_digest,
)


class ReviewConsensus(ConsensusEngineInterface):
    """Retain dissent from the engine's latest review without changing its verdict."""

    def __init__(self, consensus: ConsensusEngineInterface) -> None:
        self._consensus = consensus
        self.minority = ""

    async def run(
        self, task: ConsensusTaskInterface, backends: list[str] | None = None,
    ) -> ConsensusResult:
        self.minority = ""
        result = await self._consensus.run(task, backends) if backends else await self._consensus.run(task)
        if result.round_history:
            self.minority = "\n".join(
                f"{vote.backend}: {vote.reasoning}"
                for vote in result.round_history[-1].responses
                if vote.verdict != Verdict.ACCEPT
            )
        return result


@dataclass(frozen=True)
class RefinementOutcome:
    insight: Insight
    rounds: int
    repair_seed_ids: tuple[str, ...]


def _counterexample(insight: Insight) -> VerificationRecord | None:
    raw = (insight.review_record or {}).get("verification")
    if not isinstance(raw, dict) or raw.get("outcome") != "counterexample":
        return None
    try:
        record = VerificationRecord.from_dict(raw)
    except (KeyError, TypeError, ValueError):
        return None
    if is_valid_counterexample_record(record, insight_id=insight.id, statement_text=insight.text):
        return record
    return None


class IterativeRefinementLoop:
    def __init__(
        self,
        store: StateStoreInterface,
        llm_client: LLMClientInterface,
        review_panel: ReviewPanel,
        config: Config,
        graph: KnowledgeGraph | None = None,
    ) -> None:
        self._store = store
        self._llm = llm_client
        self._panel = review_panel
        self._graph = graph
        if graph is None and issubclass(type(store), StateStore):
            self._graph = KnowledgeGraph(store)
        self.max_rounds = int(config.get(
            "explorer.max_refinement_rounds",
            config.get("explorer.review_panel.max_refinement_rounds", 1),
        ))
        weights = config.get("explorer.model_weights.synthesis", {})
        self._backend = max(weights, key=weights.get) if weights else "gemini"

    async def refine(
        self, insight: Insight, project: Project, consensus: ReviewConsensus | None = None,
    ) -> RefinementOutcome:
        """ReviewPanel writes its decision to storage and returns only a status."""
        current = await self._store.get_insight(insight.id) or insight
        rounds = 0
        repairs = []
        seen = {statement_digest(current.text)}
        while current.status in (InsightStatus.DISPUTED, InsightStatus.INTERESTING):
            if current.project_id != project.id:
                break
            witness = _counterexample(current)
            if witness and self._graph:
                child = await self._record_obstruction(current, witness, self._graph)
                if child:
                    repairs.append(child)
            # A counterexample on the final review still needs its graph entry.
            if rounds >= self.max_rounds:
                break

            record = current.review_record or {}
            minority = consensus.minority if consensus else record.get("minority")
            critique = (
                f"Assessment: {current.status.value}, scores {current.evaluation_scores}.\n"
                f"Minority objections: {minority or 'Check the weakest assumptions and boundary cases.'}"
            )
            if witness:
                critique += f"\nCounterexample: {json.dumps(witness.witness)}"
            prompt = (
                f"Research goal: {project.goal}\nStatement: {current.text}\nCritique: {critique}\n"
                "As synthesizer, sharpen or repair the statement to address the critique. "
                "Preserve checkable specifications, correcting them where needed. "
                "Return only the complete revised statement."
            )
            response = await self._llm.send(self._backend, prompt, module="explorer")
            if not response.success or not response.text.strip():
                break
            text = response.text.strip()
            digest = statement_digest(text)
            if digest in seen:
                break
            seen.add(digest)

            # A new identity keeps the old statement, assessment and witness together.
            # Keep the extraction time so a revision cannot consume newer exchanges.
            parent_id = current.id
            revision = replace(
                current, id=generate_id(), text=text, status=InsightStatus.EXTRACTED,
                evaluation_scores={}, blessed_at=None, dispute_count=0, transient_failure_count=0,
                review_record={"statement_digest": digest, "refined_from": parent_id},
                updated_at=datetime.now(timezone.utc),
            )
            await self._store.create_insight(revision)
            await self._panel.review(revision, project)
            rounds += 1
            # The panel replaces the entire record. Restore only the version link.
            async with self._store.transaction():
                reviewed = await self._store.get_insight(revision.id)
                record = {**(reviewed.review_record or {}), "refined_from": parent_id}
                await self._store.update_insight(revision.id, review_record=record)
                current = replace(reviewed, review_record=record)
        return RefinementOutcome(current, rounds, tuple(repairs))

    async def _record_obstruction(
        self, insight: Insight, record: VerificationRecord, graph: KnowledgeGraph,
    ) -> str | None:
        pid = insight.project_id
        thread = await self._store.get_thread(insight.source_thread_id) if insight.source_thread_id else None
        parent = thread.seed_id if thread and thread.project_id == pid else None
        lineage = await self._store.get_seed_lineage(parent) if parent else []
        await graph.ensure_schema()
        root = lineage[-1].id if lineage else insight.id
        for ancestor in lineage:
            node = graph.get_node(pid, ancestor.id)
            if node and node.lineage_root_id:
                root = node.lineage_root_id
                break
        claim = graph.get_node(pid, insight.id)
        if claim is None:
            await graph.upsert_node(GraphNode(
                insight.id, pid, NodeKind.CONJECTURE, insight.text, lineage_root_id=root,
                metadata={"statement_digest": record.statement_digest},
            ))
        else:
            root = claim.lineage_root_id or root
        obstruction = f"obstruction:{insight.id}:{record.statement_digest}"
        await graph.upsert_node(GraphNode(
            obstruction, pid, NodeKind.OBSTRUCTION, "Counterexample to " + insight.text,
            verified=True, lineage_root_id=root, metadata=record.to_dict(),
        ))
        await graph.upsert_edge(GraphEdge(pid, insight.id, obstruction, EdgeKind.REFUTED_BY))
        if not graph.can_spawn_repair_child(pid, insight.id):
            return None

        # A stable primary key also bounds concurrent attempts and lets a retry
        # complete the graph links if the first attempt stopped after seed creation.
        child_id = f"repair:{insight.id}"
        now = datetime.now(timezone.utc)
        async with self._store.transaction():
            child = await self._store.get_seed(child_id)
            created = child is None
            if created:
                child = Seed(
                    id=child_id, project_id=pid, parent_seed_id=parent,
                    text=f"Repair this claim against {json.dumps(record.witness)}: {insight.text}",
                    type=SeedType.CONJECTURE, priority=9, tags=["repair", "falsification"],
                    confidence=None, source="counterexample", notes=obstruction,
                    status=SeedStatus.ACTIVE, modification_reason=obstruction,
                    exploration_count=0, created_at=now, updated_at=now,
                )
                await self._store.create_seed(child)
        await graph.upsert_node(GraphNode(
            child.id, pid, NodeKind.SEED, child.text, lineage_root_id=root, metadata={"repair": True},
        ))
        await graph.upsert_edge(GraphEdge(
            pid, child.id, insight.id, EdgeKind.SPAWNED_FROM, metadata={"repair": True},
        ))
        return child.id if created else None
