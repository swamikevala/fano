"""ExplorerEngine — main entry point for the Explorer module.

Implements ModuleInterface. Orchestrates: seeds -> threads -> exchanges ->
insight extraction -> consensus review.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone

from shared.config import Config
from shared.errors import LLMError
from shared.logging import get_logger
from shared.models import (
    ConsensusEngineInterface,
    Event,
    EventBusInterface,
    HealthStatus,
    InsightStatus,
    LLMClientInterface,
    ModuleInterface,
    SeedStatus,
    StateStoreInterface,
)
from explorer.src.insight_extractor import InsightExtractor
from explorer.src.refinement import IterativeRefinementLoop, ReviewConsensus
from explorer.src.review import ReviewPanel
from explorer.src.seed_manager import SeedManager
from explorer.src.thread_manager import ThreadManager

log = get_logger("explorer", "engine")


class ExplorerEngine(ModuleInterface):
    """Main entry point for the Explorer module."""

    def __init__(
        self,
        store: StateStoreInterface,
        event_bus: EventBusInterface,
        llm_client: LLMClientInterface,
        consensus: ConsensusEngineInterface,
        config: Config,
    ) -> None:
        self._store = store
        self._bus = event_bus
        self._llm = llm_client
        self._consensus = ReviewConsensus(consensus)
        self._config = config
        self._running = False

        self._seed_mgr = SeedManager(store, event_bus, config)
        self._thread_mgr = ThreadManager(store, llm_client, event_bus, config)
        self._extractor = InsightExtractor(store, llm_client, event_bus, config)
        def _default_verifier(ins: Insight):
            if str(config.get("llm.transport", "")) == "cli":
                from shared.sandbox_verifier import verify_insight_computational
                return verify_insight_computational(ins, llm_client=llm_client, allow_llm_codegen=True)
            from shared.verification import verify_structured_insight
            return verify_structured_insight(ins)

        self._review_panel = ReviewPanel(self._consensus, store, event_bus, verifier=_default_verifier)
        self._refinement = IterativeRefinementLoop(
            store, llm_client, self._review_panel, config, self._seed_mgr.graph,
        )

    @property
    def module_name(self) -> str:
        return "explorer"

    async def initialize(self) -> bool:
        """Subscribe to events and set up internal state."""
        self._bus.subscribe("user.seed.**", self._seed_mgr.handle_user_event)
        self._bus.subscribe("user.seed.misunderstood", self._seed_mgr.correct_misunderstanding)
        self._bus.subscribe("user.insight.endorsed", self._on_insight_endorsed)
        self._bus.subscribe("user.insight.dismissed", self._on_insight_dismissed)
        self._bus.subscribe("user.insight.reconsider", self._on_insight_reconsider)
        self._bus.subscribe("user.insight.reconsidered", self._on_insight_reconsider)
        self._bus.subscribe("researcher.evidence.supports", self._on_evidence)
        self._bus.subscribe("researcher.evidence.contradicts", self._on_evidence)
        log.info("explorer.engine.initialized")
        return True

    async def start(self) -> None:
        """Begin exploration loop."""
        self._running = True
        while self._running:
            try:
                await self.run_one_cycle()
            except Exception as exc:
                log.error("explorer.engine.cycle_error", error=str(exc))
            await asyncio.sleep(1.0)

    async def stop(self) -> None:
        """Mark module as stopped."""
        self._running = False
        log.info("explorer.engine.stopped")

    async def health_check(self) -> HealthStatus:
        """Return health status with active thread count."""
        project = self._config.project
        if project is None:
            return HealthStatus(module="explorer", healthy=False,
                                message="No project loaded", details={})
        threads = await self._thread_mgr.get_active_threads(project.id)
        return HealthStatus(
            module="explorer", healthy=True,
            message="OK", details={"active_threads": len(threads)},
        )

    async def run_one_cycle(self) -> None:
        """Execute one iteration of the exploration loop."""
        project = self._config.project
        if project is None:
            return

        # 1. Select seed
        seed = await self._seed_mgr.select_next_seed(project.id)
        if seed is None:
            return

        # 2. Create or resume thread
        active_threads = await self._thread_mgr.get_active_threads(project.id)
        thread = None
        for t in active_threads:
            if t.seed_id == seed.id:
                thread = t
                break
        if thread is None:
            thread = await self._thread_mgr.create_thread(seed, project)

        # 3. Run exchanges until chunk ready
        while not await self._thread_mgr.is_chunk_ready(thread):
            try:
                await self._thread_mgr.run_exchange(thread, project)
            except LLMError as exc:
                if not exc.is_transient:
                    raise
                log.warning(
                    "explorer.exchange.deferred", project_id=project.id,
                    thread_id=thread.id, backend=exc.backend, error=str(exc),
                )
                return
            thread = await self._store.get_thread(thread.id)

        # 4. Extract insights (or drain backlog of unreviewed EXTRACTED insights first)
        pending_extracted = await self._store.list_insights(project.id, status=InsightStatus.EXTRACTED)
        if len(pending_extracted) >= 4:
            insights = pending_extracted[:4]
        else:
            insights = await self._extractor.extract(thread, project)
            self._thread_mgr.mark_extracted(thread.id, thread.last_completed_sequence)

        # 5. Review each insight (isolating per-insight transient LLM failures)
        reviewed_pairs: list[tuple[ object, InsightStatus]] = []
        for insight in insights:
            try:
                status = await self._review_panel.review(insight, project)
                if status in (InsightStatus.DISPUTED, InsightStatus.INTERESTING):
                    await self._refinement.refine(insight, project, self._consensus)
                    refreshed = await self._store.get_insight(insight.id)
                    if refreshed is not None:
                        status = refreshed.status
                        insight = refreshed
                reviewed_pairs.append((insight, status))
            except Exception as exc:
                log.warning("explorer.insight_review.transient_error", insight_id=insight.id, error=str(exc))

        # 5b. Autonomous Mathematical Ladder: in live CLI mode, spawn one sharper child seed when a discovery or counterexample warrants climbing the next rung
        if str(self._config.get("llm.transport", "")) == "cli" and reviewed_pairs and project.seed_modification_enabled:
            await self._maybe_spawn_ladder_seed(seed, reviewed_pairs, project)

        # 6. Record exploration and check retirement
        await self._seed_mgr.record_exploration(seed.id)
        should, reason = await self._thread_mgr.should_retire(thread)
        if should:
            await self._thread_mgr.retire_thread(thread, reason)

    async def _maybe_spawn_ladder_seed(
        self,
        parent_seed,
        reviewed_pairs: list,
        project,
    ) -> None:
        """Climb the mathematical ladder by spawning at most one focused child seed per parent (depth <= 3)."""
        import os
        from shared.models import Confidence, Seed, SeedType, content_hash, generate_id
        if os.environ.get("FANO_OFFLINE_TEST") == "1":
            return
        try:
            all_seeds = await self._store.list_seeds(project.id)
            if any(s.parent_seed_id == parent_seed.id for s in all_seeds):
                return
            by_id = {s.id: s for s in all_seeds}
            depth = 0
            cur = parent_seed
            while cur and cur.parent_seed_id and cur.parent_seed_id in by_id and depth < 6:
                depth += 1
                cur = by_id[cur.parent_seed_id]
            if depth >= 3:
                return

            best_ins = None
            best_status = None
            for ins, st in reviewed_pairs:
                if st == InsightStatus.ATTESTED:
                    best_ins, best_status = ins, st
                    break
                avg_sc = (sum((ins.evaluation_scores or {}).values()) / max(1, len(ins.evaluation_scores or {})))
                if st in (InsightStatus.INTERESTING, InsightStatus.DISPUTED) and avg_sc >= 8.0 and best_ins is None:
                    best_ins, best_status = ins, st
            if best_ins is None:
                return

            prompt = (
                f"PROJECT GOAL:\n{project.goal[:900]}\n\n"
                f"PARENT SEED:\n{parent_seed.text}\n\n"
                f"NEWLY REVIEWED RESULT ({best_status.value.upper()}):\n{best_ins.text[:700]}\n\n"
                "Formulate ONE sharp, concrete follow-up mathematical question (<= 55 words) that climbs "
                "one rung further on the mathematical ladder — either extending this verified structure to "
                "an still-unmet existential constraint, or repairing the exact boundary obstruction uncovered. "
                "Reply with ONLY the single-paragraph seed question."
            )
            backends = self._llm.get_available_backends() if hasattr(self._llm, "get_available_backends") else ["gemini"]
            resp = await self._llm.send(backends[0] if backends else "gemini", prompt, module="explorer")
            child_txt = " ".join((resp.text or "").strip().strip('"').split())
            if len(child_txt) < 25 or len(child_txt) > 600:
                return
            seen_h = {content_hash(s.text) for s in all_seeds}
            if content_hash(child_txt) in seen_h:
                return
            now = datetime.now(timezone.utc)
            child = Seed(
                id=generate_id(),
                project_id=project.id,
                text=child_txt,
                type=SeedType.QUESTION,
                priority=min(10, max(8, parent_seed.priority)),
                tags=list(dict.fromkeys([*(parent_seed.tags or []), "ladder_evolution"])),
                confidence=Confidence.HIGH,
                source="autonomous_ladder",
                notes=f"Spawned from {best_status.value} insight {best_ins.id[:10]}",
                status=SeedStatus.ACTIVE,
                parent_seed_id=parent_seed.id,
                modification_reason=f"Ladder progression from {best_ins.id[:10]}",
                exploration_count=0,
                created_at=now,
                updated_at=now,
            )
            await self._store.create_seed(child)
            log.info("explorer.ladder.seed_spawned", parent_id=parent_seed.id, child_id=child.id)
        except Exception as exc:
            log.warning("explorer.ladder.spawn_skipped", error=str(exc))

    # ── Event handlers ───────────────────────────────────────

    async def _on_insight_endorsed(self, event: Event) -> None:
        insight_id = event.payload.get("insight_id")
        if not insight_id:
            return
        insight = await self._store.get_insight(insight_id)
        if insight and insight.source_thread_id:
            await self._thread_mgr.adjust_priority(insight.source_thread_id, +2)
            await self._steer_seed(insight.source_thread_id, "human_endorsed")

    async def _on_insight_dismissed(self, event: Event) -> None:
        insight_id = event.payload.get("insight_id")
        if not insight_id:
            return
        insight = await self._store.get_insight(insight_id)
        if insight and insight.source_thread_id:
            await self._thread_mgr.adjust_priority(insight.source_thread_id, -2)

    async def _on_insight_reconsider(self, event: Event) -> None:
        insight_id = event.payload.get("insight_id")
        if not insight_id:
            return
        insight = await self._store.get_insight(insight_id)
        if insight:
            await self._store.update_insight(insight_id, status=InsightStatus.EXTRACTED)
            if insight.source_thread_id:
                await self._steer_seed(insight.source_thread_id, "human_reopened")

    async def _steer_seed(self, thread_id: str, tag: str) -> None:
        thread = await self._store.get_thread(thread_id)
        if not thread:
            return
        seed = await self._store.get_seed(thread.seed_id)
        if not seed or tag in seed.tags:
            return
        changes = {}
        if tag == "human_reopened" and seed.status == SeedStatus.RETIRED:
            changes["status"] = SeedStatus.ACTIVE
            changes["exploration_count"] = 0
        await self._store.update_seed(seed.id, tags=[*seed.tags, tag], **changes)

    async def _on_evidence(self, event: Event) -> None:
        thread_id = event.payload.get("thread_id")
        if not thread_id:
            return
        delta = +1 if "supports" in event.topic else -1
        await self._thread_mgr.adjust_priority(thread_id, delta)
