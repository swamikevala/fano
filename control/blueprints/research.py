"""Research blueprint — findings, sources, KnowledgeGraph map, ablation, touchstones & steering."""

from __future__ import annotations

import json
import math
from dataclasses import asdict

from flask import Blueprint, request

from control.async_utils import run_async
from control.math_render import math_truncate
from orchestrator.src.main import Orchestrator
from orchestrator.src.touchstone import TouchstoneLadder
from shared.errors import StoreError
from shared.events import EventBus
from shared.graph import HARD_EDGE_KINDS, KnowledgeGraph
from shared.store import StateStore

from .helpers import (
    check_project_access,
    err,
    get_config,
    get_store,
    is_current_user_owner,
    ok,
    ok_list,
    paginate,
    publish_event,
    serialize,
)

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
    owner_view = is_current_user_owner()
    findings = [
        f for f in run_async(store.list_findings(project_id))
        if owner_view or (f.domain != "private_local" and f.finding_type != "private_prior_note")
    ]
    findings.sort(
        key=lambda f: (
            0 if f.finding_type == "autopilot_discovery" else (1 if f.finding_type in ("established_theorem", "obstruction", "resonance_card") else 2),
            -f.created_at.timestamp(),
        )
    )
    total = len(findings)
    offset = max(0, request.args.get("offset", 0, type=int))
    limit = max(1, min(request.args.get("limit", 25, type=int), 200))
    full = request.args.get("full") == "1"
    max_chars = max(120, min(request.args.get("summary_chars", 360, type=int), 10000))

    items = []
    for f in paginate(findings, offset, limit):
        d = serialize(f)
        raw_summary = f.summary or ""
        if not full and len(raw_summary) > max_chars:
            d["summary"] = math_truncate(raw_summary, max_chars)
            d["summary_truncated"] = True
            d["summary_total_chars"] = len(raw_summary)
        else:
            d["summary_truncated"] = False
            d["summary_total_chars"] = len(raw_summary)
        items.append(d)

    return ok_list(items, total, offset, limit)


@bp.route("/sources", methods=["GET"])
def list_sources():
    project_id = request.args.get("project_id")
    if not project_id:
        return err("project_id query parameter is required", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    store = get_store()
    owner_view = is_current_user_owner()
    sources = [
        s for s in run_async(store.list_sources(project_id))
        if owner_view or s.domain != "private_local"
    ]
    sources.sort(
        key=lambda s: (
            0 if s.url.startswith(("http://", "https://")) else (1 if s.url.startswith("resonance://") or "#" in s.url else 2),
            -s.created_at.timestamp(),
        )
    )
    total = len(sources)
    offset = max(0, request.args.get("offset", 0, type=int))
    limit = max(1, min(request.args.get("limit", 30, type=int), 300))
    page = paginate(sources, offset, limit)
    return ok_list([serialize(s) for s in page], total, offset, limit)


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

    kg = KnowledgeGraph(store)
    run_async(kg.ensure_schema())
    raw_nodes = kg.list_nodes(project_id)
    if not raw_nodes or request.args.get("resync") == "1":
        config = get_config()
        orch = Orchestrator(store=store, event_bus=EventBus(store=store), config=config)
        run_async(orch.sync_knowledge_graph(project_id))
        kg = KnowledgeGraph(store)
        run_async(kg.ensure_schema())
        raw_nodes = kg.list_nodes(project_id)

    nodes_out = []
    edges_out = []
    # Group into concentric rings by structural role so the Living Map is clean and legible
    ring_buckets: dict[int, list] = {0: [], 1: [], 2: [], 3: []}
    for n in raw_nodes:
        kv = n.kind.value
        if kv in ("structural_motif", "axiom", "definition"):
            ring_buckets[0].append(n)
        elif kv in ("theorem", "section") or (n.verified and kv != "source_passage"):
            ring_buckets[1].append(n)
        elif kv in ("obstruction", "conjecture", "experiment", "seed"):
            ring_buckets[2].append(n)
        else:
            ring_buckets[3].append(n)

    ring_radii = {0: 85.0, 1: 168.0, 2: 245.0, 3: 305.0}
    coords: dict[str, tuple[float, float]] = {}
    for ring_idx, bucket in ring_buckets.items():
        b_len = max(1, len(bucket))
        rad = ring_radii[ring_idx]
        phase = ring_idx * 0.37
        for i, n in enumerate(bucket):
            ang = phase + (2.0 * math.pi * i) / b_len
            coords[n.id] = (round(420.0 + rad * math.cos(ang), 1), round(290.0 + rad * math.sin(ang), 1))

    for n in raw_nodes:
        # Compute full fruitfulness only for structural math nodes (skip 220+ raw corpus passage leaves)
        if n.kind.value != "source_passage":
            rep = kg.compute_fruitfulness(project_id, n.id)
            f_score, f_comp, f_unif, f_debt = round(rep.score, 4), round(rep.compression, 4), round(rep.unification, 4), round(rep.debt, 2)
        else:
            f_score, f_comp, f_unif, f_debt = 0.0, 0.0, 0.0, 0.0
        x, y = coords.get(n.id, (420.0, 290.0))
        cooled_epitaph = n.metadata.get("epitaph") or (
            n.metadata.get("notes", "") if "Cooled" in str(n.metadata.get("notes", "")) else ""
        )
        nodes_out.append({
            "id": n.id,
            "kind": n.kind.value,
            "title": n.title,
            "domain": n.domain or "foundations",
            "verified": n.verified,
            "fruitfulness": f_score,
            "compression": f_comp,
            "unification": f_unif,
            "debt": f_debt,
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
