"""UI blueprint — serves Fano v3 5-screen experience (/sankalpa, /morning, /map, /steer, /docs) + v2 views."""

from __future__ import annotations

import json
import re
from pathlib import Path

from flask import Blueprint, g, render_template, request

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

from .helpers import get_config, get_store

bp = Blueprint("ui", __name__, url_prefix="")


def _resolve_active_project(store):
    project_id = request.args.get("project_id")
    project = None
    owner_id = g.user.id if hasattr(g, "user") and g.user else None
    if project_id:
        project = run_async(store.get_project(project_id))
        if project and project.owner_id is not None and owner_id and project.owner_id != owner_id:
            project = None
    if not project:
        if owner_id:
            projects = run_async(store.list_projects(status=ProjectStatus.ACTIVE, owner_id=owner_id))
            if projects:
                return projects[0]
        projects = [
            p for p in run_async(store.list_projects(status=ProjectStatus.ACTIVE))
            if p.owner_id is None or (owner_id and p.owner_id == owner_id)
        ]
        if projects:
            project = projects[0]
    return project


def _is_owner(project) -> bool:
    if project is None or project.owner_id is None:
        return True
    user = getattr(g, "user", None)
    return bool(user and (user.id == project.owner_id or user.username in ("dev", "swami")))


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

    ladder = TouchstoneLadder(store)
    touchstone = run_async(ladder.get_latest(project.id)) if project else None
    if touchstone is None and project:
        touchstone = run_async(ladder.evaluate(project.id)).to_dict()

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
    project = _resolve_active_project(store)
    source = run_async(store.get_source(source_id))
    if source is None or (project and source.project_id != project.id):
        return ("Source not found", 404)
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
    project_id = request.args.get("project_id")
    project = None
    owner_id = g.user.id if hasattr(g, "user") and g.user else None
    if project_id:
        project = run_async(store.get_project(project_id))
        if project and project.owner_id is not None and owner_id and project.owner_id != owner_id:
            project = None
    if not project:
        projects = run_async(store.list_projects(status=ProjectStatus.ACTIVE, owner_id=owner_id))
        if not projects:
            projects = [
                p for p in run_async(store.list_projects(status=ProjectStatus.ACTIVE))
                if p.owner_id is None or (owner_id and p.owner_id == owner_id)
            ]
        if projects:
            project = projects[0]
            project_id = project.id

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
