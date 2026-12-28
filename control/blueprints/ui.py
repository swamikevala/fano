"""UI blueprint — serves Fano v3 5-screen experience (/sankalpa, /morning, /map, /steer, /docs) + v2 views."""

from __future__ import annotations

import json
import re
from pathlib import Path

from flask import Blueprint, g, render_template, request, session

from control.async_utils import run_async
from control.wiki import build_wiki_catalog, extract_insight_layers
from orchestrator.src.touchstone import TouchstoneLadder
from shared.graph import HARD_EDGE_KINDS, KnowledgeGraph
from shared.models import (
    AnnotationStatus,
    Finding,
    InsightStatus,
    ProjectStatus,
    SectionStatus,
    SeedStatus,
)
from shared.store import StateStore

from .helpers import check_project_access, get_allowed_projects, get_config, get_store, is_current_user_owner

bp = Blueprint("ui", __name__, url_prefix="")


def _accessible_active_projects(store) -> list:
    """Return all non-completed (ACTIVE or PAUSED) projects accessible to the current user."""
    user = getattr(g, "user", None)
    owner_id = user.id if user else None
    is_admin_owner = is_current_user_owner()
    allowed = get_allowed_projects()
    all_projs = [
        p for p in run_async(store.list_projects())
        if p.status in (ProjectStatus.ACTIVE, ProjectStatus.PAUSED)
    ]
    all_projs.sort(key=lambda p: (0 if p.status == ProjectStatus.ACTIVE else 1, p.created_at))
    return [
        p for p in all_projs
        if is_admin_owner or (
            ("*" in allowed or p.id in allowed)
            and (p.owner_id is None or (owner_id and p.owner_id == owner_id))
        )
    ]


def _resolve_active_project(store):
    accessible = _accessible_active_projects(store)
    by_id = {p.id: p for p in accessible}

    req_pid = (request.args.get("project_id") or "").strip()
    if req_pid and req_pid in by_id:
        session["active_project_id"] = req_pid
        return by_id[req_pid]

    sess_pid = session.get("active_project_id")
    if sess_pid and sess_pid in by_id:
        return by_id[sess_pid]

    if accessible:
        session["active_project_id"] = accessible[0].id
        return accessible[0]
    return None


@bp.app_context_processor
def inject_multi_project_nav():
    try:
        if not getattr(g, "user", None):
            return {
                "nav_projects": [],
                "active_nav_project_id": None,
                "active_nav_project_status": None,
                "active_nav_project_name": None,
                "project_share_map": {},
            }
        store = get_store()
        accessible = _accessible_active_projects(store)
        raw_saved = run_async(store.get_setting("quotas.project_allocations"))
        saved = json.loads(raw_saved) if raw_saved else {}
        all_projs = [p for p in run_async(store.list_projects()) if p.status in (ProjectStatus.ACTIVE, ProjectStatus.PAUSED)]
        w = {
            p.id: (max(0.0, float(saved.get(p.id, 100.0 if p.id == "fano-mathematics" else 25.0))) if p.status == ProjectStatus.ACTIVE else 0.0)
            for p in all_projs
        }
        tot = sum(w.values()) or 1.0
        share_map = {pid: (round((val / tot) * 100.0, 0) if val > 0 else 0) for pid, val in w.items()}
        by_id = {p.id: p for p in accessible}
        cur_pid = (request.args.get("project_id") or session.get("active_project_id") or (accessible[0].id if accessible else None))
        cur_proj = by_id.get(cur_pid or "") or (accessible[0] if accessible else None)
        return {
            "nav_projects": accessible,
            "active_nav_project_id": cur_proj.id if cur_proj else cur_pid,
            "active_nav_project_status": cur_proj.status.value if cur_proj else None,
            "active_nav_project_name": cur_proj.name if cur_proj else None,
            "project_share_map": share_map,
        }
    except Exception:
        return {
            "nav_projects": [],
            "active_nav_project_id": None,
            "active_nav_project_status": None,
            "active_nav_project_name": None,
            "project_share_map": {},
        }


def _is_owner(project) -> bool:
    return is_current_user_owner(project)


def _split_companion_and_proof(content: str) -> tuple[str, str]:
    if "---PROOF_ROOM---" in content:
        guide, proof = content.split("---PROOF_ROOM---", 1)
        return guide.strip(), proof.strip()
    return content.strip(), ""


@bp.route("/sankalpa")
def sankalpa() -> str:
    """Screen 1: Set the Sankalpa, Seed Garden, Allowance Slider & Safe-to-Leave Preflight."""
    store = get_store()
    config = get_config()
    project = _resolve_active_project(store)
    seeds = run_async(store.list_seeds(project.id)) if project else []
    findings = run_async(store.list_findings(project.id)) if project else []

    pct_raw = run_async(store.get_setting("quotas.weekly_allowance_pct"))
    allowance_pct = int(float(pct_raw)) if pct_raw is not None else int(config.get("quotas.weekly_allowance_pct", 90))
    silence_days = int(config.get("quotas.silence_days", 8))
    stop_req = (run_async(store.get_setting("daemon.stop_requested")) == "true")

    prior_theorems = sum(1 for f in findings if f.finding_type in ("established_theorem", "theorem"))
    prior_obstructions = sum(1 for f in findings if f.finding_type == "obstruction")
    resonance_cards = sum(1 for f in findings if f.finding_type == "resonance_card")
    private_notes = sum(1 for f in findings if f.finding_type in ("private_prior_note", "addition_multiplication"))

    return render_template(
        "sankalpa.html",
        project=project,
        seeds=seeds[:45],
        seed_total=len(seeds),
        active_seed_count=sum(1 for s in seeds if s.status == SeedStatus.ACTIVE),
        prior_theorems=prior_theorems,
        prior_obstructions=prior_obstructions,
        resonance_cards=resonance_cards,
        private_notes=private_notes,
        allowance_pct=allowance_pct,
        silence_days=silence_days,
        daily_slice_pct=round(allowance_pct / max(1, silence_days), 1),
        stop_requested=stop_req,
        is_owner=_is_owner(project),
    )


@bp.route("/morning")
def morning() -> str:
    """Screen 2: The Morning Edition — Companion-Guide Discoveries, Proof Room Drawers & Horizon."""
    store = get_store()
    project = _resolve_active_project(store)
    sections = run_async(store.list_sections(project.id)) if project else []
    insights = run_async(store.list_insights(project.id)) if project else []
    threads = run_async(store.list_threads(project.id)) if project else []
    findings = run_async(store.list_findings(project.id)) if project else []

    sections.sort(key=lambda s: s.order_index)
    insight_map = {i.id: i for i in insights}
    story_cards = []
    for sec in sections:
        guide_md, proof_md = _split_companion_and_proof(sec.content)
        src_ins = insight_map.get(sec.source_insight_id) if sec.source_insight_id else None
        ver_meta = (src_ins.review_record or {}).get("verification") if (src_ins and isinstance(src_ins.review_record, dict)) else None
        badge = "Verified" if (sec.status == SectionStatus.STABLE or (ver_meta and ver_meta.get("outcome") == "confirmed")) else "Companion Draft"
        if not proof_md and src_ins:
            proof_md = f"Source Insight ({src_ins.id}):\n{src_ins.text}"
            if ver_meta:
                proof_md += f"\n\nVerifier Certificate:\n{json.dumps(ver_meta, indent=2)}"
        story_cards.append({
            "section": sec,
            "guide_text": guide_md,
            "proof_text": proof_md,
            "badge": badge,
        })

    obstructions = [f for f in findings if f.finding_type in ("obstruction", "refutes")]
    disputed_insights = [i for i in insights if i.status == InsightStatus.DISPUTED]
    instructive_failure = None
    if disputed_insights:
        d0 = disputed_insights[0]
        wit = ((d0.review_record or {}).get("verification") or {}).get("witness") if isinstance(d0.review_record, dict) else None
        instructive_failure = {"title": "Refuted Conjecture Turned Into Boundary Wall", "body": d0.text, "witness": json.dumps(wit) if wit else None}
    elif obstructions:
        instructive_failure = {"title": "Verified Structural Obstruction", "body": obstructions[0].summary, "witness": None}

    touchstone = None
    if project and project.id == "fano-mathematics":
        ladder = TouchstoneLadder(store)
        touchstone = run_async(ladder.get_latest(project.id))
        if touchstone is None:
            touchstone = run_async(ladder.evaluate(project.id)).to_dict()

    refl_raw = run_async(store.get_setting(f"reflection.latest.{project.id}")) if project else None
    if refl_raw is None and project and project.id == "fano-mathematics":
        refl_raw = run_async(store.get_setting("reflection.latest"))
    latest_reflection = json.loads(refl_raw) if refl_raw else None

    verified_count = sum(1 for i in insights if i.status in (InsightStatus.ATTESTED, InsightStatus.INCORPORATED))
    resonances = [f for f in findings if f.finding_type == "resonance_card"]
    rank_order = {
        InsightStatus.ATTESTED: 0,
        InsightStatus.INCORPORATED: 1,
        InsightStatus.INTERESTING: 2,
        InsightStatus.EXTRACTED: 3,
    }
    emerging_insights = sorted(
        [i for i in insights if i.status in rank_order],
        key=lambda i: (rank_order.get(i.status, 9), -i.created_at.timestamp()),
    )[:8]

    return render_template(
        "morning.html",
        project=project,
        story_cards=story_cards,
        emerging_insights=emerging_insights,
        thread_count=len(threads),
        insight_count=len(insights),
        verified_count=verified_count,
        obstruction_count=len(obstructions) + len(disputed_insights),
        resonances=resonances[:6],
        instructive_failure=instructive_failure,
        touchstone=touchstone,
        latest_reflection=latest_reflection,
    )


@bp.route("/wiki")
@bp.route("/wiki/<slug>")
def wiki_view(slug: str | None = None) -> str:
    """Hybrid Living Research Wiki + Cross-Referenced Reading Spine."""
    store = get_store()
    project = _resolve_active_project(store)
    if not project:
        return render_template("wiki.html", project=None, catalog={"spine": [], "hubs": [], "resonances": [], "theorems": [], "obstructions": [], "insights": []}, current=None)
    catalog = run_async(build_wiki_catalog(store, project.id))
    articles = catalog["articles"]
    current = None
    if slug:
        current = articles.get(slug) or articles.get(catalog["title_to_slug"].get(slug.lower(), ""))
    if current is None:
        if catalog["spine"]:
            current = catalog["spine"][0]
        elif catalog["hubs"]:
            current = catalog["hubs"][0]
        elif articles:
            current = next(iter(articles.values()))
    return render_template("wiki.html", project=project, catalog=catalog, current=current)


@bp.route("/source/<source_id>")
def source_reader(source_id: str):
    """In-App Source Document Reader for downloaded external sources & harvested corpus passages."""
    from urllib.parse import unquote, urlparse
    store = get_store()
    source = run_async(store.get_source(source_id))
    if source is None:
        return ("Source not found", 404)
    denied = check_project_access(source.project_id)
    if denied:
        return ("Forbidden", 403)
    project = run_async(store.get_project(source.project_id))
    if source.domain == "private_local" and not _is_owner(project):
        return ("Forbidden", 403)

    all_findings = run_async(store.list_findings(source.project_id))
    src_findings = [f for f in all_findings if f.source_id == source.id]
    chunks = run_async(store.list_source_chunks(source.project_id, source_id=source.id)) if hasattr(store, "list_source_chunks") else []
    is_external = source.url.startswith(("http://", "https://"))

    local_excerpt = ""
    if source.url.startswith("file://") and not chunks:
        parsed = urlparse(source.url.split("!/")[0])
        fpath = Path(unquote(parsed.path))
        if fpath.is_file() and fpath.suffix.lower() in (".md", ".tex", ".txt") and fpath.resolve().is_relative_to(Path("/home/swami/balanced-cube")):
            if "factorization_brief" not in fpath.name.lower() or _is_owner(project):
                local_excerpt = fpath.read_text(encoding="utf-8", errors="replace")[:12000]

    return render_template(
        "source_detail.html",
        project=project,
        source=source,
        findings=src_findings,
        chunks=chunks,
        is_external=is_external,
        local_file_excerpt=local_excerpt,
    )


@bp.route("/map")
def living_map() -> str:
    """Screen 3: The Living Map — Interactive SVG KnowledgeGraph & Ablation Inspector."""
    store = get_store()
    project = _resolve_active_project(store)
    return render_template("map.html", project=project)


@bp.route("/steer")
def steer() -> str:
    """Screen 4: The Conversation — Deepen, Rest, or 'You Misunderstood Me'."""
    store = get_store()
    project = _resolve_active_project(store)
    insights = run_async(store.list_insights(project.id)) if project else []
    seeds = run_async(store.list_seeds(project.id)) if project else []
    active_seeds = [s for s in seeds if s.status == SeedStatus.ACTIVE][:20]
    promising_insights = [
        i for i in insights
        if i.status in (InsightStatus.INTERESTING, InsightStatus.ATTESTED, InsightStatus.DISPUTED)
    ][:20]
    return render_template(
        "steer.html",
        project=project,
        insights=promising_insights,
        seeds=active_seeds,
    )


@bp.route("/docs")
def docs_guide() -> str:
    """Screen 5: Built-in Getting Started, Architecture & Collaborator Guide."""
    store = get_store()
    project = _resolve_active_project(store)
    return render_template("docs.html", project=project)


@bp.route("/feedback")
def app_feedback_page() -> str:
    """Screen 6: App Feedback & Suggestions Board (owners + collaborators)."""
    store = get_store()
    project = _resolve_active_project(store)
    from_page = (request.args.get("from") or "").strip()[:200]
    return render_template(
        "feedback.html",
        project=project,
        from_page=from_page,
        is_owner=_is_owner(project),
    )


@bp.route("/seed/<seed_id>")
def seed_inspector(seed_id: str):
    """Deep Inspector for a Seed: all multi-model thread exchanges + per-model consensus review rounds."""
    store = get_store()
    seed = run_async(store.get_seed(seed_id))
    if seed is None:
        return ("Seed not found", 404)
    denied = check_project_access(seed.project_id)
    if denied:
        return ("Forbidden", 403)
    project = run_async(store.get_project(seed.project_id))

    all_seeds = run_async(store.list_seeds(seed.project_id))
    parent_seed = next((s for s in all_seeds if s.id == seed.parent_seed_id), None) if seed.parent_seed_id else None
    child_seeds = [s for s in all_seeds if s.parent_seed_id == seed.id]

    threads = [t for t in run_async(store.list_threads(seed.project_id)) if t.seed_id == seed.id]
    threads.sort(key=lambda t: t.created_at)

    thread_bundles = []
    total_exchanges = 0
    total_insights = 0
    for thr in threads:
        exs = run_async(store.get_exchanges(thr.id))
        exs.sort(key=lambda e: e.sequence)
        ins_list = run_async(store.get_insights_for_thread(thr.id))
        ins_list.sort(key=lambda i: i.created_at)
        total_exchanges += len(exs)
        total_insights += len(ins_list)
        enriched_ins = []
        for ins in ins_list:
            rec = ins.review_record if isinstance(ins.review_record, dict) else {}
            r_hist = rec.get("round_history") or (rec.get("assessment") or {}).get("round_history") or []
            layman, sig, formal = extract_insight_layers(ins)
            comments = run_async(store.get_insight_comments(ins.id)) if hasattr(store, "get_insight_comments") else []
            enriched_ins.append({
                "insight": ins,
                "layman": layman,
                "significance": sig,
                "formal": formal,
                "review_record": rec,
                "round_history": r_hist,
                "verification": rec.get("verification"),
                "comments": comments,
            })
        thread_bundles.append({
            "thread": thr,
            "exchanges": exs,
            "insights": enriched_ins,
        })

    return render_template(
        "seed_detail.html",
        project=project,
        seed=seed,
        parent_seed=parent_seed,
        child_seeds=child_seeds,
        thread_bundles=thread_bundles,
        total_exchanges=total_exchanges,
        total_insights=total_insights,
    )


@bp.route("/insight/<insight_id>")
def insight_inspector_redirect(insight_id: str):
    """Jump straight to the parent seed's debate & consensus review inspector anchored on this insight."""
    from flask import redirect
    store = get_store()
    ins = run_async(store.get_insight(insight_id))
    if ins is None:
        return ("Insight not found", 404)
    denied = check_project_access(ins.project_id)
    if denied:
        return ("Forbidden", 403)
    if ins.source_thread_id:
        thr = run_async(store.get_thread(ins.source_thread_id))
        if thr:
            return redirect(f"/seed/{thr.seed_id}#insight-{ins.id}")
    return redirect(f"/dashboard?project_id={ins.project_id}#insights")


@bp.route("/")
@bp.route("/dashboard")
def dashboard() -> str:
    """Serve the classic dashboard page (preserving v2 route compatibility)."""
    return render_template("dashboard.html")


@bp.route("/settings")
def settings() -> str:
    """Serve the settings page."""
    return render_template("settings.html")


@bp.route("/document")
def document() -> str:
    """Serve the document viewer with data from the store."""
    store = get_store()
    project = _resolve_active_project(store)
    project_id = project.id if project else None

    sections = []
    annotations = []
    if project_id:
        sections = run_async(store.list_sections(project_id))
        annotations = run_async(store.list_annotations(project_id))

    sections.sort(key=lambda s: s.order_index)
    section_map = {s.id: s for s in sections}

    stats = {
        "sections": len(sections),
        "stable": sum(1 for s in sections if s.status == SectionStatus.STABLE),
        "provisional": sum(1 for s in sections if s.status == SectionStatus.PROVISIONAL),
        "needs_work": sum(1 for s in sections if s.status == SectionStatus.NEEDS_WORK),
        "annotations": len(annotations),
        "reviews": sum(s.review_count for s in sections),
    }

    ann_counts = {
        "all": len(annotations),
        "open": sum(1 for a in annotations if a.status == AnnotationStatus.OPEN),
        "attempted": sum(1 for a in annotations if a.status == AnnotationStatus.ATTEMPTED),
        "resolved": sum(1 for a in annotations if a.status == AnnotationStatus.RESOLVED),
    }

    return render_template(
        "document.html",
        project=project,
        sections=sections,
        annotations=annotations,
        section_map=section_map,
        stats=stats,
        ann_counts=ann_counts,
    )
