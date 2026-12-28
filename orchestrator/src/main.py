"""Orchestrator — facade for coordinating all engine modules.

Manages module lifecycle (register, start concurrently, stop cleanly, deterministic single-cycle
stepping), KnowledgeGraph synchronization, out-of-band heartbeat publication, QuotaAllocator
budget tracking, and RecoveryManager crash recovery.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from orchestrator.src.quota import QuotaAllocator
from orchestrator.src.recovery import RecoveryManager
from shared.graph import EdgeKind, GraphEdge, GraphNode, KnowledgeGraph, NodeKind
from shared.logging import get_logger
from shared.models import InsightStatus, SectionStatus, SeedStatus
from shared.store import StateStore

if TYPE_CHECKING:
    from shared.config import Config
    from shared.models import EventBusInterface, ModuleInterface, StateStoreInterface

log = get_logger("orchestrator", "main")


def write_heartbeat(heartbeat_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write an out-of-band JSON heartbeat file outside SQLite."""
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = heartbeat_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, heartbeat_path)


class Orchestrator:
    """Top-level coordinator for all registered engine modules."""

    def __init__(
        self,
        store: StateStoreInterface,
        event_bus: EventBusInterface,
        config: Config,
    ) -> None:
        self._store = store
        self._event_bus = event_bus
        self._config = config
        self._modules: list[ModuleInterface] = []
        self._module_names: set[str] = set()
        self._module_tasks: dict[str, asyncio.Task[Any]] = {}
        self._quota = QuotaAllocator(config=config, event_bus=event_bus)
        self._recovery = RecoveryManager(store=store, event_bus=event_bus)
        self._started = False
        self._cycles_completed = 0

    def register_module(self, module: ModuleInterface) -> None:
        """Register an engine module. Raises ValueError on duplicate module_name."""
        name = module.module_name
        if name in self._module_names:
            raise ValueError(f"Module '{name}' already registered")
        self._modules.append(module)
        self._module_names.add(name)
        log.info("orchestrator.module.registered", module_name=name)

    def _on_module_task_done(self, module_name: str, task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log.error(
                "orchestrator.module.crashed",
                module_name=module_name,
                error=str(exc),
            )

    async def start(self) -> None:
        """Start the orchestrator and all registered modules concurrently."""
        # 1. Initialize all modules
        for module in self._modules:
            log.info("orchestrator.module.initializing", module_name=module.module_name)
            await module.initialize()

        # 2. Run crash recovery
        await self._recovery.recover()

        # 3. Start all modules as supervised concurrent tasks (yielding once so each enters start())
        for module in self._modules:
            log.info("orchestrator.module.starting", module_name=module.module_name)
            task = asyncio.create_task(
                module.start(),
                name=f"fano-module-{module.module_name}",
            )
            task.add_done_callback(
                lambda t, mname=module.module_name: self._on_module_task_done(mname, t)
            )
            self._module_tasks[module.module_name] = task
        if self._module_tasks:
            await asyncio.sleep(0)

        # 4. Initialize quota tracking
        await self._quota.initialize()

        self._started = True
        log.info("orchestrator.started", module_count=len(self._modules))

    async def stop(self) -> None:
        """Stop all modules in reverse registration order and record checkpoint."""
        for module in reversed(self._modules):
            log.info("orchestrator.module.stopping", module_name=module.module_name)
            await module.stop()
            task = self._module_tasks.pop(module.module_name, None)
            if task is not None:
                if not task.done():
                    task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    log.warning(
                        "orchestrator.module.stop_task_error",
                        module_name=module.module_name,
                        error=str(exc),
                    )

        await self._recovery.checkpoint()
        self._started = False
        log.info("orchestrator.stopped")

    async def sync_knowledge_graph(self, project_id: str) -> dict[str, int]:
        """Project current StateStore entities into KnowledgeGraph idempotently."""
        if not isinstance(self._store, StateStore):
            return {"nodes": 0, "edges": 0}

        kg = KnowledgeGraph(self._store)
        await kg.ensure_schema()

        seeds = await self._store.list_seeds(project_id)
        for sd in seeds:
            await kg.upsert_node(GraphNode(
                id=f"seed:{sd.id}",
                project_id=project_id,
                kind=NodeKind.SEED,
                title=sd.text[:140],
                domain=(sd.tags[0] if sd.tags else "foundations"),
                verified=sd.status in (SeedStatus.ACTIVE, SeedStatus.EXPLORED),
                cost=1.0,
                lineage_root_id=f"seed:{sd.parent_seed_id or sd.id}",
                metadata={"seed_id": sd.id, "priority": sd.priority, "status": sd.status.value, "notes": sd.notes or ""},
                created_at=sd.created_at.isoformat(),
                updated_at=sd.updated_at.isoformat(),
            ))
            if sd.parent_seed_id:
                parent_nid = f"seed:{sd.parent_seed_id}"
                if kg.get_node(project_id, parent_nid) is not None:
                    await kg.upsert_edge(GraphEdge(
                        project_id=project_id,
                        source_id=f"seed:{sd.id}",
                        target_id=parent_nid,
                        kind=EdgeKind.SPAWNED_FROM,
                    ))

        threads = {t.id: t for t in await self._store.list_threads(project_id)}
        insights = await self._store.list_insights(project_id)
        for ins in insights:
            verified = ins.status in (InsightStatus.ATTESTED, InsightStatus.INCORPORATED)
            kind = NodeKind.THEOREM if verified else NodeKind.CONJECTURE
            lin_root = None
            if ins.source_thread_id and ins.source_thread_id in threads:
                lin_root = f"seed:{threads[ins.source_thread_id].seed_id}"
            await kg.upsert_node(GraphNode(
                id=f"insight:{ins.id}",
                project_id=project_id,
                kind=kind,
                title=ins.text[:140],
                domain=(ins.tags[0] if ins.tags else "mathematics"),
                verified=verified,
                cost=max(1.0, len(ins.text) / 180.0),
                baseline_cost=max(3.0, len(ins.text) / 60.0) if verified else None,
                lineage_root_id=lin_root,
                metadata={"insight_id": ins.id, "status": ins.status.value},
                created_at=ins.created_at.isoformat(),
                updated_at=ins.updated_at.isoformat(),
            ))
            desired_ins_edges: list[GraphEdge] = []
            if lin_root and kg.get_node(project_id, lin_root) is not None:
                desired_ins_edges.append(GraphEdge(
                    project_id=project_id,
                    source_id=f"insight:{ins.id}",
                    target_id=lin_root,
                    kind=EdgeKind.HARD_DEPENDENCY if verified else EdgeKind.SPAWNED_FROM,
                ))
            await kg.sync_entity_edges(
                project_id,
                f"insight:{ins.id}",
                (EdgeKind.HARD_DEPENDENCY, EdgeKind.SPAWNED_FROM),
                desired_ins_edges,
            )

        sections = await self._store.list_sections(project_id)
        for sec in sections:
            await kg.upsert_node(GraphNode(
                id=f"section:{sec.id}",
                project_id=project_id,
                kind=NodeKind.SECTION,
                title=sec.title or "Untitled Section",
                domain=(sec.establishes[0] if sec.establishes else "exposition"),
                verified=(sec.status == SectionStatus.STABLE),
                cost=2.0,
                metadata={"section_id": sec.id, "status": sec.status.value},
                created_at=sec.created_at.isoformat(),
                updated_at=sec.updated_at.isoformat(),
            ))
            if sec.source_insight_id and kg.get_node(project_id, f"insight:{sec.source_insight_id}") is not None:
                await kg.upsert_edge(GraphEdge(
                    project_id=project_id,
                    source_id=f"section:{sec.id}",
                    target_id=f"insight:{sec.source_insight_id}",
                    kind=EdgeKind.ESTABLISHES,
                ))

        findings = await self._store.list_findings(project_id)
        for fnd in findings:
            if fnd.finding_type == "obstruction":
                nkind = NodeKind.OBSTRUCTION
                ver = True
            elif fnd.finding_type == "established_theorem":
                nkind = NodeKind.THEOREM
                ver = True
            elif fnd.finding_type == "resonance_card":
                nkind = NodeKind.STRUCTURAL_MOTIF
                ver = False
            else:
                nkind = NodeKind.SOURCE_PASSAGE
                ver = fnd.confidence >= 0.8
            fnid = f"finding:{fnd.id}"
            await kg.upsert_node(GraphNode(
                id=fnid,
                project_id=project_id,
                kind=nkind,
                title=fnd.summary.splitlines()[0][:140] if fnd.summary else "Finding",
                domain=fnd.domain or "research",
                verified=ver,
                cost=2.0,
                baseline_cost=12.0 if nkind == NodeKind.THEOREM else None,
                metadata={"finding_id": fnd.id, "finding_type": fnd.finding_type or ""},
                created_at=fnd.created_at.isoformat(),
                updated_at=fnd.created_at.isoformat(),
            ))
            if fnd.related_insight_id and kg.get_node(project_id, f"insight:{fnd.related_insight_id}") is not None:
                ekind = (
                    EdgeKind.REFUTED_BY if fnd.finding_type in ("refutes", "obstruction")
                    else EdgeKind.RESONANCE_BRIDGE if fnd.finding_type == "resonance_card"
                    else EdgeKind.VERIFIED_EVIDENCE if ver
                    else EdgeKind.CONCEPT_MENTION
                )
                await kg.upsert_edge(GraphEdge(
                    project_id=project_id,
                    source_id=f"insight:{fnd.related_insight_id}",
                    target_id=fnid,
                    kind=ekind,
                ))

        all_nodes = kg.list_nodes(project_id)
        edge_count = sum(len(kg.get_outgoing_edges(project_id, n.id)) for n in all_nodes)
        return {"nodes": len(all_nodes), "edges": edge_count}

    async def run_cycle(self, *, heartbeat_path: Path | None = None) -> dict[str, Any]:
        """Execute one deterministic Explorer -> Researcher -> Documenter cycle + heartbeat."""
        project = self._config.project
        project_id = project.id if project else None
        actions: dict[str, Any] = {}

        for module in self._modules:
            if not getattr(module, "_initialized", False):
                await module.initialize()
                setattr(module, "_initialized", True)

        for module in self._modules:
            name = module.module_name
            if name == "explorer" and hasattr(module, "run_one_cycle"):
                await module.run_one_cycle()
                actions["explorer"] = "ran_one_cycle"
            elif name == "researcher" and hasattr(module, "_get_next_work_item"):
                processed = 0
                while processed < 3:
                    item = module._get_next_work_item()
                    if item is None:
                        break
                    await module._process_work_item(item)
                    processed += 1
                # Autopilot curiosity foraging: proactively download external math/Shaivism/Carnatic/Sanskrit sources!
                if project is not None and os.environ.get("FANO_OFFLINE_TEST") != "1":
                    try:
                        from researcher.src.forager import WebResearchForager
                        forager = WebResearchForager(self._store, self._config, getattr(module, "_llm", None))
                        actions["autopilot_forage"] = await forager.run_autopilot_step(project, max_results=2)
                    except Exception as exc:
                        log.warning("orchestrator.autopilot_forage.error", error=str(exc))
                actions["researcher_processed"] = processed
            elif name == "documenter" and project is not None and hasattr(module, "_planner"):
                items = await module._planner.plan_cycle(project.id)
                executed = 0
                for item in items[:3]:
                    await module._execute_item(item, project)
                    executed += 1
                base_doc_dir = Path(self._config.get("documenter.document_dir", "data/document"))
                doc_dir = base_doc_dir if project.id in ("fano-mathematics", "proj-1") else (base_doc_dir / project.id)
                await module._renderer.save(project, doc_dir)
                actions["documenter_executed"] = executed

        graph_stats = {"nodes": 0, "edges": 0}
        if project_id is not None:
            graph_stats = await self.sync_knowledge_graph(project_id)

        await self._recovery.checkpoint()
        self._cycles_completed += 1
        now = datetime.now(timezone.utc)
        summary = {
            "timestamp": now.timestamp(),
            "iso_time": now.isoformat(),
            "pid": os.getpid(),
            "project_id": project_id,
            "cycles_completed": self._cycles_completed,
            "actions": actions,
            "graph": graph_stats,
            "healthy": True,
        }
        if heartbeat_path is not None:
            write_heartbeat(heartbeat_path, summary)
        return summary

    async def get_status(self) -> dict[str, Any]:
        """Return health status of all modules, quota usage, and running state."""
        modules_status: dict[str, dict[str, Any]] = {}
        all_healthy = True

        for module in self._modules:
            health = await module.health_check()
            task = self._module_tasks.get(module.module_name)
            crashed = bool(task is not None and task.done() and not task.cancelled() and task.exception() is not None)
            is_healthy = health.healthy and not crashed
            msg = f"crashed: {task.exception()}" if crashed and task else health.message
            modules_status[module.module_name] = {
                "healthy": is_healthy,
                "message": msg,
                "details": health.details,
            }
            if not is_healthy:
                all_healthy = False
                log.warning(
                    "orchestrator.module.unhealthy",
                    module_name=module.module_name,
                    message=msg,
                    details=health.details,
                )

        return {
            "healthy": all_healthy,
            "modules": modules_status,
            "quota": {
                "remaining": self._quota.get_all_remaining(),
                "spend": self._quota.get_all_spend(),
            },
            "started": self._started,
            "cycles_completed": self._cycles_completed,
        }
