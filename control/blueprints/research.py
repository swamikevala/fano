"""Research blueprint — findings, sources, KnowledgeGraph map, ablation, touchstones & steering."""

from __future__ import annotations

import json
import math
from dataclasses import asdict

from flask import Blueprint, request

from control.async_utils import run_async
from orchestrator.src.main import Orchestrator
from orchestrator.src.touchstone import TouchstoneLadder
from shared.errors import StoreError
from shared.events import EventBus
from shared.graph import HARD_EDGE_KINDS, KnowledgeGraph
from shared.store import StateStore

from .helpers import check_project_access, err, get_config, get_store, ok, publish_event, serialize

bp = Blueprint("research_v2", __name__, url_prefix="/api/research")


@bp.route("/findings", methods=["GET"])
def list_findings():
    project_id = request.args.get("project_id")
    if not project_id:
        return err("project_id query parameter is required", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    store = get_store()
    findings = run_async(store.list_findings(project_id))
    return ok([serialize(f) for f in findings])


@bp.route("/sources", methods=["GET"])
def list_sources():
    project_id = request.args.get("project_id")
    if not project_id:
        return err("project_id query parameter is required", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    store = get_store()
    sources = run_async(store.list_sources(project_id))
    return ok([serialize(s) for s in sources])


@bp.route("/request", methods=["POST"])
def research_request():
    import os
    from flask import current_app
    body = request.get_json(silent=True) or {}
    project_id = body.get("project_id")
    query = body.get("query")
    if not project_id or not query:
        return err("project_id and query are required", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    publish_event("user.research.requested", {
        "project_id": project_id,
        "query": query,
        "domain": body.get("domain"),
    })

    foraged = None
    if os.environ.get("FANO_OFFLINE_TEST") != "1" and not current_app.config.get("TESTING"):
        try:
            from researcher.src.forager import WebResearchForager
            store = get_store()
            proj = run_async(store.get_project(project_id))
            if proj is not None:
                foraged = run_async(WebResearchForager(store, get_config()).run_autopilot_step(
                    proj, explicit_query=str(query), explicit_domain=body.get("domain"), max_results=2,
                ))
        except Exception:
            foraged = None

    return ok({"requested": True, "query": query, "foraged": foraged}, status=201)


@bp.route("/graph", methods=["GET"])
def knowledge_graph():
    """Return project-isolated KnowledgeGraph nodes (with fruitfulness brightness & radial SVG layout) and edges."""
    project_id = request.args.get("project_id")
    if not project_id:
        return err("project_id query parameter is required", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    store = get_store()
    if not isinstance(store, StateStore):
        return ok({"nodes": [], "edges": [], "bridges": []})

    config = get_config()
    orch = Orchestrator(store=store, event_bus=EventBus(store=store), config=config)
    run_async(orch.sync_knowledge_graph(project_id))

    kg = KnowledgeGraph(store)
    run_async(kg.ensure_schema())
    raw_nodes = kg.list_nodes(project_id)

    nodes_out = []
    edges_out = []
    total = max(1, len(raw_nodes))
    for idx, n in enumerate(raw_nodes):
        rep = kg.compute_fruitfulness(project_id, n.id)
        angle = (2.0 * math.pi * idx) / total
        radius = 120.0 if n.kind.value in ("axiom", "definition", "structural_motif") else (220.0 if n.verified else 300.0)
        x = round(420.0 + radius * math.cos(angle), 1)
        y = round(290.0 + radius * math.sin(angle), 1)
        cooled_epitaph = n.metadata.get("epitaph") or (
            n.metadata.get("notes", "") if "Cooled" in str(n.metadata.get("notes", "")) else ""
        )
        nodes_out.append({
            "id": n.id,
            "kind": n.kind.value,
            "title": n.title,
            "domain": n.domain or "foundations",
            "verified": n.verified,
            "fruitfulness": round(rep.score, 4),
            "compression": round(rep.compression, 4),
            "unification": round(rep.unification, 4),
            "debt": round(rep.debt, 2),
            "cooled": bool(cooled_epitaph),
            "epitaph": cooled_epitaph,
            "x": x,
            "y": y,
        })
        for e in kg.get_outgoing_edges(project_id, n.id):
            edges_out.append({
                "source_id": e.source_id,
                "target_id": e.target_id,
                "kind": e.kind.value,
                "solid": e.kind in HARD_EDGE_KINDS,
            })

    bridges = [
        {"left": b.left_node.title, "motif": b.motif_node.title, "right": b.right_node.title}
        for b in kg.find_cross_domain_bridges(project_id)
    ]
    return ok({"nodes": nodes_out, "edges": edges_out, "bridges": bridges})


@bp.route("/ablation/<path:node_id>", methods=["GET"])
def ablation(node_id: str):
    """Answer 'What disappears if we remove this node?' using hard proof dependencies only."""
    project_id = request.args.get("project_id")
    if not project_id:
        return err("project_id query parameter is required", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    store = get_store()
    if not isinstance(store, StateStore):
        return err("Graph store unavailable", "NOT_FOUND", 404)
    kg = KnowledgeGraph(store)
    run_async(kg.ensure_schema())
    try:
        rep = kg.ablation_impact(project_id, node_id)
        fruit = kg.compute_fruitfulness(project_id, node_id)
    except StoreError as exc:
        return err(str(exc), "NOT_FOUND", 404)
    return ok({
        "ablation": asdict(rep),
        "fruitfulness": asdict(fruit),
    })


@bp.route("/touchstones", methods=["GET", "POST"])
def touchstones():
    """Read or evaluate the Addition<->Multiplication & Foundational Touchstone Ladder."""
    project_id = request.args.get("project_id") or (request.get_json(silent=True) or {}).get("project_id")
    if not project_id:
        return err("project_id is required", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    store = get_store()
    ladder = TouchstoneLadder(store)
    if request.method == "POST":
        rep = run_async(ladder.evaluate(project_id)).to_dict()
    else:
        rep = run_async(ladder.get_latest(project_id))
        if rep is None:
            rep = run_async(ladder.evaluate(project_id)).to_dict()
    return ok(rep)


@bp.route("/steer", methods=["POST"])
def steer_action():
    """Collaborator-safe steering: Deepen, Rest, or 'You Misunderstood Me' skeleton correction."""
    from dataclasses import replace
    from datetime import datetime, timezone
    from shared.models import InsightStatus, SeedStatus, generate_id

    body = request.get_json(silent=True) or {}
    project_id = body.get("project_id")
    target_id = body.get("target_id")
    action = str(body.get("action", "")).lower()
    note = str(body.get("note", "")).strip()
    if not project_id or not target_id or action not in ("deepen", "rest", "misunderstood"):
        return err("project_id, target_id, and action (deepen|rest|misunderstood) are required", "VALIDATION_ERROR")
    if action == "misunderstood" and not note:
        return err("note (corrected statement) is required for misunderstood action", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    store = get_store()

    async def _persist_steer() -> str | None:
        seed = await store.get_seed(target_id)
        if seed and seed.project_id != project_id:
            seed = None
        insight = await store.get_insight(target_id) if seed is None else None
        if insight and insight.project_id != project_id:
            insight = None

        if action == "rest":
            if seed is not None:
                await store.update_seed(seed.id, status=SeedStatus.RETIRED)
                return seed.id
            if insight is not None:
                await store.update_insight(insight.id, status=InsightStatus.DISCARDED)
                return insight.id
        elif action == "deepen":
            if seed is not None:
                tags = list(dict.fromkeys([*seed.tags, "human_endorsed"]))
                await store.update_seed(seed.id, priority=10, tags=tags, status=SeedStatus.ACTIVE)
                return seed.id
            if insight is not None:
                if insight.source_thread_id:
                    thr = await store.get_thread(insight.source_thread_id)
                    if thr and thr.project_id == project_id:
                        await store.update_thread(thr.id, priority=min(10, thr.priority + 2))
                        parent_sd = await store.get_seed(thr.seed_id)
                        if parent_sd and parent_sd.project_id == project_id:
                            tags = list(dict.fromkeys([*parent_sd.tags, "human_endorsed"]))
                            await store.update_seed(parent_sd.id, priority=10, tags=tags)
                return insight.id
        elif action == "misunderstood":
            target_seed = seed
            if target_seed is None and insight is not None and insight.source_thread_id:
                thr = await store.get_thread(insight.source_thread_id)
                if thr and thr.project_id == project_id:
                    target_seed = await store.get_seed(thr.seed_id)
            if target_seed is not None and target_seed.project_id == project_id:
                now = datetime.now(timezone.utc)
                child = replace(
                    target_seed,
                    id=generate_id(),
                    text=note,
                    priority=10,
                    source="user.seed.misunderstood",
                    status=SeedStatus.ACTIVE,
                    tags=list(dict.fromkeys([*target_seed.tags, "human_reopened"])),
                    parent_seed_id=target_seed.id,
                    modification_reason="User correction",
                    notes=None,
                    exploration_count=0,
                    created_at=now,
                    updated_at=now,
                )
                async with store.transaction():
                    await store.create_seed(child)
                    await store.update_seed(target_seed.id, status=SeedStatus.RETIRED)
                return child.id
        return None

    applied_id = run_async(_persist_steer())
    topic_map = {
        "deepen": "user.insight.endorsed",
        "rest": "user.seed.retired",
        "misunderstood": "user.seed.misunderstood",
    }
    publish_event(topic_map[action], {
        "project_id": project_id,
        "insight_id": target_id,
        "seed_id": target_id,
        "corrected_text": note,
        "note": note,
    })
    return ok({"steered": True, "action": action, "target_id": target_id, "applied_id": applied_id})
