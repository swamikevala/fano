"""SeedManager — manages seed lifecycle and modification proposals."""

from __future__ import annotations

import math
import uuid
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone

from shared.config import Config
from shared.graph import GraphNode, KnowledgeGraph, NodeKind
from shared.logging import get_logger
from shared.models import (
    Event,
    EventBusInterface,
    Seed,
    SeedModification,
    SeedStatus,
    SeedType,
    StateStoreInterface,
    generate_id,
)
from shared.store import StateStore

log = get_logger("explorer", "seed_manager")

# The other twelve turns in each project cycle go to mathematical seeds.
_FRONTIER_TURNS = {2, 6, 10, 14, 18}
_RESONANCE_TURNS = {4, 12, 19}
_RESONANCE = {"resonance", "contemplative"}
_FRONTIER = {"frontier", "falsification", "counterexample"}


class SeedManager:
    """Manages seed lifecycle and modification proposals."""

    def __init__(
        self,
        store: StateStoreInterface,
        event_bus: EventBusInterface,
        config: Config,
        graph: KnowledgeGraph | None = None,
    ) -> None:
        self._store = store
        self._bus = event_bus
        self._config = config
        self._max_reexplore = int(
            config.get("explorer.thread_retirement.max_reexplore_count", 3)
        )
        self.graph = graph
        # A mock with a StateStore spec can pass isinstance without a SQLite DB.
        if graph is None and issubclass(type(store), StateStore):
            self.graph = KnowledgeGraph(store)
        self._turns: dict[str, int] = defaultdict(int)
        self._starting_score: dict[str, float] = {}

    def _root(self, seed: Seed, seeds: dict[str, Seed]) -> str:
        """Prefer explicit graph lineage, following seed parents through retired ancestors."""
        visited = set()
        while seed.id not in visited:
            visited.add(seed.id)
            node = self.graph.get_node(seed.project_id, seed.id) if self.graph else None
            if node and node.lineage_root_id:
                return node.lineage_root_id
            if seed.parent_seed_id not in seeds:
                break
            seed = seeds[seed.parent_seed_id]
        return seed.id

    def _fruitfulness(self, project_id: str, root: str) -> float:
        """Reward the best compression in the lineage and charge its worst debt."""
        if self.graph is None:
            return 0.0
        scores = [
            self.graph.compute_fruitfulness(project_id, node.id).score
            for node in self.graph.list_nodes(project_id)
            if node.id == root or node.lineage_root_id == root
        ]
        return max(0.0, max(scores, default=0.0)) + min(0.0, min(scores, default=0.0))

    async def _cool(self, root: str, members: list[Seed]) -> set[str]:
        """Persist the reason on each affected seed and return the excluded IDs."""
        if self.graph is None:
            return set()
        pid = members[0].project_id
        node = self.graph.get_node(pid, root)
        data = node.metadata if node else {}
        # Spend is optional. Exploration counts alone cannot establish budget share.
        report = self.graph.evaluate_circuit_breakers(
            pid, root, recent_cycle_deltas=data.get("recent_cycle_deltas", ()),
            total_allowance_spent=data.get("total_allowance_spent", 0.0),
            lineage_allowance_spent=data.get("lineage_allowance_spent", 0.0),
        )
        reasons = report.triggered & {"BAROQUE_FREEZE", "STAGNATION_COOL", "LINEAGE_BUDGET_CAP"}
        if not reasons or data.get("human_reopened") is True:
            return set()
        epitaph = report.epitaph or f"Cooled lineage {root} without verified progress."
        reason = ", ".join(sorted(reasons))
        message = f"{reason}: {epitaph} {report.reopen_condition or 'Reopen with human steering.'}"
        excluded = set()
        for seed in members:
            if seed.status != SeedStatus.ACTIVE or "human_reopened" in seed.tags:
                continue
            notes = "\n".join(filter(None, (seed.notes, message)))
            await self._store.update_seed(seed.id, status=SeedStatus.RETIRED, notes=notes)
            excluded.add(seed.id)
        return excluded

    async def select_next_seed(self, project_id: str) -> Seed | None:
        """Rank eligible seeds by priority, verified fruitfulness and an exploration bonus."""
        if self.graph is None:
            seeds = await self._store.list_seeds(project_id, status=SeedStatus.ACTIVE)
            return next((s for s in seeds if s.exploration_count < self._max_reexplore), None)

        by_id = {s.id: s for s in await self._store.list_seeds(project_id)}
        if not any(s.status == SeedStatus.ACTIVE for s in by_id.values()):
            return None
        await self.graph.ensure_schema()
        groups = defaultdict(list)
        for seed in by_id.values():
            if seed.status == SeedStatus.ACTIVE:
                groups[self._root(seed, by_id)].append(seed)

        total = sum(s.exploration_count for s in by_id.values())
        scores = {}
        gains = {}
        for root, members in groups.items():
            cooled = await self._cool(root, members)
            gain = self._fruitfulness(project_id, root)
            for seed in members:
                if seed.id in cooled or seed.exploration_count >= self._max_reexplore:
                    continue
                bonus = math.sqrt(2 * math.log1p(total) / (1 + seed.exploration_count))
                endorsement = 2 if "human_endorsed" in seed.tags else 0
                scores[seed.id] = seed.priority + gain + bonus + endorsement
                gains[seed.id] = gain
        if not scores:
            return None

        turn = self._turns[project_id] % 20
        self._turns[project_id] += 1
        tags = {sid: {tag.casefold() for tag in by_id[sid].tags} for sid in scores}
        resonance = [sid for sid in scores if tags[sid] & _RESONANCE]
        math_seeds = [sid for sid in scores if not tags[sid] & _RESONANCE]
        frontier = [sid for sid in math_seeds if tags[sid] & _FRONTIER]
        if turn in _RESONANCE_TURNS and resonance:
            pool = resonance
        elif turn in _FRONTIER_TURNS and math_seeds:
            pool = frontier or math_seeds
            fewest = min(by_id[sid].exploration_count for sid in pool)
            pool = [sid for sid in pool if by_id[sid].exploration_count == fewest]
        else:
            pool = [sid for sid in math_seeds if not tags[sid] & _FRONTIER] or math_seeds or resonance
        selected = max(pool, key=scores.__getitem__)
        self._starting_score[selected] = gains[selected]
        return by_id[selected]

    async def record_exploration(self, seed_id: str) -> None:
        """Increment exploration_count. Transition to EXPLORED if at max."""
        seed = await self._store.get_seed(seed_id)
        if seed is None:
            return
        new_count = seed.exploration_count + 1
        updates: dict = {"exploration_count": new_count}
        cooled = set()
        if self.graph is not None and seed.status == SeedStatus.ACTIVE:
            pid = seed.project_id
            await self.graph.ensure_schema()
            by_id = {s.id: s for s in await self._store.list_seeds(pid)}
            root = self._root(seed, by_id)
            node = self.graph.get_node(pid, root) or GraphNode(
                root, pid, NodeKind.SEED, by_id.get(root, seed).text,
            )
            score = self._fruitfulness(pid, root)
            data = dict(node.metadata)
            previous = self._starting_score.pop(seed.id, data.get("last_score", 0.0))
            deltas = list(data.get("recent_cycle_deltas", ()))
            if "human_reopened" in seed.tags:
                deltas.clear()
                updates["tags"] = [tag for tag in seed.tags if tag != "human_reopened"]
            data.update(last_score=score, recent_cycle_deltas=[*deltas[-2:], score - previous])
            await self.graph.upsert_node(replace(node, metadata=data))
            members = [s for s in by_id.values() if self._root(s, by_id) == root]
            cooled = await self._cool(root, members)
        if seed.status == SeedStatus.ACTIVE and seed.id not in cooled and new_count >= self._max_reexplore:
            updates["status"] = SeedStatus.EXPLORED
        await self._store.update_seed(seed_id, **updates)

    async def propose_modification(
        self,
        seed: Seed,
        proposed_text: str,
        reasoning: str,
        proposing_thread_id: str,
        agreement_ratio: float,
    ) -> SeedModification:
        """Create a seed modification proposal."""
        now = datetime.now(timezone.utc)
        mod = SeedModification(
            id=generate_id(),
            seed_id=seed.id,
            original_text=seed.text,
            proposed_text=proposed_text,
            reasoning=reasoning,
            proposing_thread_id=proposing_thread_id,
            agreement_ratio=agreement_ratio,
            status="pending",
            child_seed_id=None,
            created_at=now,
            resolved_at=None,
        )

        if agreement_ratio < 0.66:
            mod = SeedModification(
                id=mod.id, seed_id=mod.seed_id,
                original_text=mod.original_text, proposed_text=mod.proposed_text,
                reasoning=mod.reasoning, proposing_thread_id=mod.proposing_thread_id,
                agreement_ratio=mod.agreement_ratio,
                status="rejected", child_seed_id=None,
                created_at=mod.created_at, resolved_at=now,
            )
            await self._store.create_seed_modification(mod)
            return mod

        project = await self._store.get_project(seed.project_id)
        require_approval = project.seed_modification_require_approval if project else True

        await self._store.create_seed_modification(mod)

        if require_approval:
            await self._bus.publish(Event(
                topic="explorer.seed.modification.proposed",
                timestamp=now, source="explorer.seed_manager",
                payload={"modification_id": mod.id, "seed_id": seed.id},
                correlation_id=str(uuid.uuid4()),
            ))
            return mod

        # Auto-approve
        return await self.approve_modification(seed.id, mod)

    async def approve_modification(self, seed_id: str, modification: SeedModification) -> SeedModification:
        """Apply an approved modification: evolve original, create child."""
        now = datetime.now(timezone.utc)
        await self._store.update_seed(seed_id, status=SeedStatus.EVOLVED)

        child = Seed(
            id=generate_id(),
            project_id=(await self._store.get_seed(seed_id)).project_id,
            text=modification.proposed_text,
            type=SeedType.CONJECTURE,
            priority=(await self._store.get_seed(seed_id)).priority,
            tags=[], confidence=None, source="seed_modification",
            notes=modification.reasoning,
            status=SeedStatus.ACTIVE,
            parent_seed_id=seed_id,
            modification_reason=modification.reasoning,
            exploration_count=0,
            created_at=now, updated_at=now,
        )
        await self._store.create_seed(child)

        await self._store.update_seed_modification(
            modification.id, status="approved", child_seed_id=child.id, resolved_at=now,
        )
        updated_mod = await self._store.get_seed_modification(modification.id)
        return updated_mod

    async def correct_misunderstanding(self, event: Event) -> None:
        """Replace a misunderstood seed once, preserving the original in its lineage."""
        payload = event.payload
        seed_id = payload.get("seed_id")
        text = payload.get("corrected_text") or payload.get("correction")
        if not seed_id or not isinstance(text, str) or not text.strip():
            return
        async with self._store.transaction():
            seed = await self._store.get_seed(seed_id)
            if not seed:
                return
            if payload.get("project_id", seed.project_id) != seed.project_id:
                return
            if seed.status == SeedStatus.RETIRED:
                # Cooled seeds may still be corrected. Replayed corrections are idempotent.
                siblings = await self._store.list_seeds(seed.project_id)
                if any(s.parent_seed_id == seed.id and s.source == event.topic for s in siblings):
                    return
            now = datetime.now(timezone.utc)
            child = replace(
                seed, id=generate_id(), text=text.strip(), priority=10,
                source="user.seed.misunderstood", status=SeedStatus.ACTIVE,
                tags=list(dict.fromkeys([*seed.tags, "human_reopened"])),
                parent_seed_id=seed.id, modification_reason=payload.get("reason") or "User correction",
                notes=None, exploration_count=0, created_at=now, updated_at=now,
            )
            await self._store.create_seed(child)
            await self._store.update_seed(seed.id, status=SeedStatus.RETIRED)

    async def handle_user_event(self, event: Event) -> None:
        """Handle user.seed.* events."""
        topic = event.topic
        payload = event.payload

        if topic == "user.seed.created":
            seed_data = payload.get("seed")
            if seed_data:
                await self._store.create_seed(seed_data)
        elif topic == "user.seed.prioritized":
            sid = payload.get("seed_id")
            pri = payload.get("priority")
            if sid and pri is not None:
                await self._store.update_seed(sid, priority=pri)
        elif topic == "user.seed.retired":
            sid = payload.get("seed_id")
            if sid:
                await self._store.update_seed(sid, status=SeedStatus.RETIRED)
        elif topic == "user.seed.modification.approved":
            mid = payload.get("modification_id")
            sid = payload.get("seed_id")
            if mid and sid:
                mod = await self._store.get_seed_modification(mid)
                if mod:
                    await self.approve_modification(sid, mod)
        elif topic == "user.seed.modification.rejected":
            mid = payload.get("modification_id")
            if mid:
                await self._store.update_seed_modification(mid, status="rejected")
