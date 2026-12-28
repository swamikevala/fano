"""First-class `fano` CLI, Silence-Mode daemon, Cron Watchdog, Touchstone runner, and 1A Auto-Reflector."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from documenter.src.engine import DocumenterEngine
from documenter.src.renderer import Renderer
from explorer.src.engine import ExplorerEngine
from llm.src.client import LLMClient
from llm.src.consensus.engine import ConsensusEngine
from orchestrator.src.main import Orchestrator, write_heartbeat
from orchestrator.src.touchstone import TouchstoneLadder
from researcher.src.engine import ResearcherEngine
from shared.config import Config
from shared.events import EventBus
from shared.graph import KnowledgeGraph
from shared.logging import (
    capture_rca_incident,
    configure_file_logging,
    get_logger,
    summarize_operational_logs,
)
from shared.models import (
    Confidence,
    ConsensusConfig,
    EvaluationCriterion,
    InsightStatus,
    Project,
    ProjectStatus,
    ResearchDomain,
    Seed,
    SeedStatus,
    SeedType,
    Source,
    Finding,
    User,
    content_hash,
    generate_id,
)
from shared.store import StateStore

DEFAULT_V1_SEEDS: tuple[dict[str, Any], ...] = (
    {"type": "axiom", "priority": 9, "tags": ["fano", "three", "foundations"], "text": "First manifestation in three: three independent binary distinctions generate 2^3 - 1 = 7 active relational states and the unique Fano plane PG(2,2)."},
    {"type": "question", "priority": 10, "tags": ["structured_zero", "addition_multiplication"], "text": "Operational structured zero: when visible additive sums vanish (X+Y+Z=0), what minimal internal witness retains exact multiplicative prime depth across continuations?"},
    {"type": "conjecture", "priority": 9, "tags": ["resonance", "pratyabhijna", "fano"], "text": "Pramatr-Prameya-Pramana and nested reversible recording induce isomorphic seven-element incidence structures without presupposing an external clock."},
)


def _repo_root(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    env_root = os.environ.get("FANO_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def _load_config(root: Path, db_override: str | None = None, *, cli_transport: bool = False) -> tuple[Config, dict[str, Any], dict[str, Any]]:
    cfg_path = root / "config.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if db_override:
        raw.setdefault("database", {})["path"] = db_override
    else:
        db_rel = raw.get("database", {}).get("path", "data/research.db")
        if not Path(db_rel).is_absolute():
            raw.setdefault("database", {})["path"] = str(root / db_rel)
    doc_rel = raw.get("documenter", {}).get("document_dir", "data/document")
    if not Path(doc_rel).is_absolute():
        raw.setdefault("documenter", {})["document_dir"] = str(root / doc_rel)
    if cli_transport:
        raw.setdefault("llm", {})["transport"] = "cli"
    os.environ.setdefault(raw.get("llm", {}).get("api_key_env", "OPENROUTER_API_KEY"), "cli-subscription-mode")

    active_proj = raw.get("active_project", "fano-mathematics")
    proj_file = root / "projects" / f"{active_proj}.yaml"
    proj_raw = yaml.safe_load(proj_file.read_text(encoding="utf-8")) if proj_file.exists() else None
    return Config.from_dict(raw, proj_raw), raw, (proj_raw or {})


def _data_dir(config: Config, root: Path) -> Path:
    db_path = Path(config.get("database.path", str(root / "data" / "research.db")))
    d = db_path.parent
    d.mkdir(parents=True, exist_ok=True)
    return d


def _project_from_dict(proj_raw: dict[str, Any], owner_id: str | None = None) -> Project:
    now = datetime.now(timezone.utc)
    pid = proj_raw.get("id", "fano-mathematics")
    criteria = [
        EvaluationCriterion(
            name=c["name"], description=c.get("description", ""), weight=float(c.get("weight", 1.0))
        )
        for c in proj_raw.get("evaluation_criteria", [{"name": "rigor", "description": "Soundness", "weight": 1.0}])
    ]
    domains = [
        ResearchDomain(
            name=d["name"],
            keywords=list(d.get("keywords", [])),
            source_types=list(d.get("source_types", [])),
            extraction_patterns=list(d.get("extraction_patterns", [])),
        )
        for d in proj_raw.get("research_domains", [])
    ]
    return Project(
        id=pid,
        owner_id=owner_id,
        name=proj_raw.get("name", "Fano Mathematics"),
        goal=proj_raw.get("goal", "Re-axiomatize mathematics around structured zero."),
        context=proj_raw.get("context", ""),
        evaluation_criteria=criteria,
        exploration_guidance=proj_raw.get("exploration_guidance", ""),
        document_guidance=proj_raw.get("document_guidance", ""),
        seed_modification_enabled=bool(proj_raw.get("seed_modification_enabled", True)),
        seed_modification_require_approval=bool(proj_raw.get("seed_modification_require_approval", False)),
        research_domains=domains,
        status=ProjectStatus.ACTIVE,
        created_at=now,
        updated_at=now,
    )


def run_doctor(root: Path, config: Config) -> dict[str, Any]:
    """Verify runtime prerequisites: SQLite FTS5, bwrap, git, and configured CLI accounts."""
    fts5_ok = False
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        fts5_ok = True
    except sqlite3.OperationalError:
        fts5_ok = False
    finally:
        con.close()

    bwrap_bin = shutil.which("bwrap")
    git_bin = shutil.which("git")
    accounts_report = []
    for spec in config.get("llm.cli_accounts", []):
        bin_path = spec.get("binary", "")
        exists = Path(bin_path).is_file() and os.access(bin_path, os.X_OK)
        accounts_report.append({
            "account_id": spec.get("account_id"),
            "family": spec.get("family"),
            "tier": spec.get("tier", "primary"),
            "binary": bin_path,
            "available": exists,
        })

    primary_ready = any(a["available"] and a["tier"] == "primary" for a in accounts_report) or not accounts_report
    return {
        "healthy": fts5_ok and bool(git_bin) and primary_ready,
        "python": sys.version.split()[0],
        "sqlite_fts5": fts5_ok,
        "bwrap": bwrap_bin or "unavailable",
        "git": git_bin or "unavailable",
        "cli_accounts": accounts_report,
    }


async def bootstrap_project(
    store: StateStore,
    config: Config,
    proj_raw: dict[str, Any],
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Idempotently ensure owner user, active project, default/manifest seeds, and KnowledgeGraph."""
    owner = await store.get_user_by_username("dev")
    if owner is None:
        owner = User(
            id=generate_id(),
            username="dev",
            display_name="Swami (Owner)",
            created_at=datetime.now(timezone.utc),
        )
        await store.create_user(owner)

    proj = _project_from_dict(proj_raw, owner_id=None)
    existing_proj = await store.get_project(proj.id)
    if existing_proj is None:
        await store.create_project(proj)

    pct = await store.get_setting("quotas.weekly_allowance_pct")
    if pct is None:
        await store.set_setting("quotas.weekly_allowance_pct", str(config.get("quotas.weekly_allowance_pct", 90)))

    existing_seeds = await store.list_seeds(proj.id)
    seen_hashes = {content_hash(s.text) for s in existing_seeds}
    added_seeds = 0
    now = datetime.now(timezone.utc)
    for sd in DEFAULT_V1_SEEDS:
        h = content_hash(sd["text"])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        await store.create_seed(Seed(
            id=generate_id(),
            project_id=proj.id,
            text=sd["text"],
            type=SeedType(sd["type"]),
            priority=int(sd["priority"]),
            tags=list(sd["tags"]),
            confidence=Confidence.HIGH,
            source="fano_v1_bootstrap",
            notes=None,
            status=SeedStatus.ACTIVE,
            parent_seed_id=None,
            modification_reason=None,
            exploration_count=0,
            created_at=now,
            updated_at=now,
        ))
        added_seeds += 1

    manifest_counts = {}
    if manifest_path and manifest_path.exists():
        manifest_counts = await harvest_manifest_into_store(store, proj.id, manifest_path)

    kg_check = KnowledgeGraph(store)
    await kg_check.ensure_schema()
    existing_nodes = kg_check.list_nodes(proj.id)
    if not existing_nodes:
        orch = Orchestrator(store=store, event_bus=EventBus(store=store), config=config)
        graph_stats = await orch.sync_knowledge_graph(proj.id)
    else:
        graph_stats = {"nodes": len(existing_nodes), "edges": sum(len(kg_check.get_outgoing_edges(proj.id, n.id)) for n in existing_nodes)}
    return {
        "project_id": proj.id,
        "added_bootstrap_seeds": added_seeds,
        "manifest": manifest_counts,
        "graph": graph_stats,
    }


async def harvest_manifest_into_store(store: StateStore, project_id: str, manifest_path: Path) -> dict[str, int]:
    """Import a curated Balanced Cube JSON manifest idempotently into StateStore."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc)
    existing_seeds = {content_hash(s.text) for s in await store.list_seeds(project_id)}
    existing_sources = {s.url for s in await store.list_sources(project_id)}
    counts = {"seeds": 0, "theorems": 0, "obstructions": 0, "resonance_cards": 0}

    for sd in data.get("frontier_seeds", []):
        txt = f"{sd['title']}: {sd['text']}" if "title" in sd and not sd["text"].startswith(sd["title"]) else sd["text"]
        h = content_hash(txt)
        if h in existing_seeds:
            continue
        existing_seeds.add(h)
        st = sd.get("type", "question").lower()
        await store.create_seed(Seed(
            id=generate_id(),
            project_id=project_id,
            text=txt,
            type=SeedType(st if st in ("axiom", "conjecture", "question") else "question"),
            priority=max(1, min(10, int(sd.get("priority", 9)))),
            tags=list(sd.get("tags", [])),
            confidence=Confidence.HIGH,
            source=sd.get("source", "Balanced Cube Harvest"),
            notes=f"Touchstone: {sd.get('touchstone_target', '')}" if sd.get("touchstone_target") else None,
            status=SeedStatus.ACTIVE,
            parent_seed_id=None,
            modification_reason=None,
            exploration_count=0,
            created_at=now,
            updated_at=now,
        ))
        counts["seeds"] += 1

    for thm in data.get("established_theorems", []):
        url = f"file://{thm['source_path']}#{thm['id']}"
        if url in existing_sources:
            continue
        existing_sources.add(url)
        src = Source(
            id=generate_id(), project_id=project_id, url=url, domain=thm.get("domain", "balanced_cube"),
            title=f"[Established Theorem] {thm['title']}", trust_score=98, trust_tier="authoritative",
            content_hash=content_hash(thm["formal_statement"]), evaluated_at=now, created_at=now,
        )
        await store.create_source(src)
        await store.create_finding(Finding(
            id=generate_id(), project_id=project_id, source_id=src.id, finding_type="established_theorem",
            summary=f"{thm['plain_summary']}\n\nFormal: {thm['formal_statement']}",
            confidence=1.0, domain=thm.get("domain", "balanced_cube"), related_insight_id=None, created_at=now,
        ))
        counts["theorems"] += 1

    for obs in data.get("obstructions", []):
        url = f"file://{obs['source_path']}#{obs['id']}"
        if url in existing_sources:
            continue
        existing_sources.add(url)
        src = Source(
            id=generate_id(), project_id=project_id, url=url, domain="obstruction",
            title=f"[Verified Obstruction] {obs['title']}", trust_score=98, trust_tier="authoritative",
            content_hash=content_hash(obs["what_fails_and_why"]), evaluated_at=now, created_at=now,
        )
        await store.create_source(src)
        await store.create_finding(Finding(
            id=generate_id(), project_id=project_id, source_id=src.id, finding_type="obstruction",
            summary=obs["what_fails_and_why"], confidence=1.0, domain="obstruction", related_insight_id=None, created_at=now,
        ))
        counts["obstructions"] += 1

    for rc in data.get("resonance_cards", []):
        url = f"resonance://{rc['id']}"
        if url in existing_sources:
            continue
        existing_sources.add(url)
        src = Source(
            id=generate_id(), project_id=project_id, url=url, domain="contemplative_resonance",
            title=f"[Resonance Card] {rc['title']}", trust_score=92, trust_tier="authoritative",
            content_hash=content_hash(rc["relational_skeleton"]), evaluated_at=now, created_at=now,
        )
        await store.create_source(src)
        await store.create_finding(Finding(
            id=generate_id(), project_id=project_id, source_id=src.id, finding_type="resonance_card",
            summary=f"Skeleton: {rc['relational_skeleton']}\nPrediction: {rc['discriminating_prediction']}\nKill: {rc['kill_condition']}",
            confidence=0.9, domain="contemplative_resonance", related_insight_id=None, created_at=now,
        ))
        counts["resonance_cards"] += 1

    return counts


async def harvest_directory_into_store(
    store: StateStore,
    project_id: str,
    corpus_dir: Path,
    *,
    include_private: bool = False,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Harvest a local directory (and optional curated manifest) read-only into gitignored StateStore."""
    result: dict[str, Any] = {"corpus_dir": str(corpus_dir), "include_private": include_private}
    if manifest_path and manifest_path.exists():
        result["manifest"] = await harvest_manifest_into_store(store, project_id, manifest_path)

    # Delegate to researcher.src.harvester.PriorWorkHarvester when available on combined branch
    try:
        from researcher.src.harvester import PriorWorkHarvester  # type: ignore[import-not-found]
        harvester = PriorWorkHarvester(store)
        try:
            scan_res = await harvester.scan_corpus_directory(corpus_dir, project_id, include_private=include_private)
        except TypeError:
            scan_res = await harvester.scan_corpus_directory(corpus_dir, project_id)
        result["harvester_scan"] = scan_res
    except ImportError:
        # Standalone fallback for pre-merge worktree checks: index *.md/*.txt notes in corpus_dir
        now = datetime.now(timezone.utc)
        for p in sorted(corpus_dir.glob("*.md")):
            is_priv = "private" in p.name.lower() or "brief" in p.name.lower()
            if is_priv and not include_private:
                continue
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            url = p.as_uri()
            if await store.get_source_by_url(url, project_id) is None:
                dom = "private_local" if is_priv else "corpus"
                src = Source(
                    id=generate_id(), project_id=project_id, url=url, domain=dom,
                    title=p.name, trust_score=90, trust_tier="authoritative",
                    content_hash=content_hash(txt), evaluated_at=now, created_at=now,
                )
                await store.create_source(src)
                await store.create_finding(Finding(
                    id=generate_id(), project_id=project_id, source_id=src.id,
                    finding_type="private_prior_note" if is_priv else "source_passage",
                    summary=txt[:1200], confidence=0.9, domain=dom, related_insight_id=None, created_at=now,
                ))

    priv_sources = [s for s in await store.list_sources(project_id) if s.domain == "private_local"]
    if include_private and priv_sources:
        now = datetime.now(timezone.utc)
        seed_txt = (
            "Relational Carry & Witt-Residue Structure: Investigate how structured zero-sum additive "
            "carries preserve exact prime depth across higher-order Fermat and Witt continuations."
        )
        existing_hashes = {content_hash(s.text) for s in await store.list_seeds(project_id)}
        if content_hash(seed_txt) not in existing_hashes:
            await store.create_seed(Seed(
                id=generate_id(), project_id=project_id, text=seed_txt,
                type=SeedType.QUESTION, priority=10,
                tags=["private_local", "addition_multiplication", "witt_carry"],
                confidence=Confidence.HIGH, source="local_private_corpus",
                notes="Local private corpus note (gitignored in data/research.db).",
                status=SeedStatus.ACTIVE, parent_seed_id=None, modification_reason=None,
                exploration_count=0, created_at=now, updated_at=now,
            ))
        result["private_brief_loaded"] = True
    return result


async def select_next_project_weighted(store: StateStore) -> tuple[Project | None, float]:
    """Smooth Deficit Round-Robin (Weighted Fair Queuing) across all ACTIVE projects."""
    active = await store.list_projects(status=ProjectStatus.ACTIVE)
    if not active:
        return None, 0.0
    if len(active) == 1:
        return active[0], 100.0

    raw_alloc = await store.get_setting("quotas.project_allocations")
    saved_alloc: dict[str, float] = {}
    if raw_alloc:
        try:
            saved_alloc = {str(k): max(0.0, float(v)) for k, v in json.loads(raw_alloc).items()}
        except (ValueError, AttributeError):
            saved_alloc = {}

    weights: dict[str, float] = {
        p.id: saved_alloc.get(p.id, 100.0 if p.id == "fano-mathematics" else 25.0)
        for p in active
    }
    eligible = [p for p in active if weights.get(p.id, 0.0) > 0.0]
    if not eligible:
        eligible = [active[0]]
        weights[active[0].id] = 1.0

    total_w = sum(weights[p.id] for p in eligible) or 1.0
    raw_credits = await store.get_setting("daemon.project_credits")
    credits: dict[str, float] = {}
    if raw_credits:
        try:
            credits = {str(k): float(v) for k, v in json.loads(raw_credits).items()}
        except (ValueError, AttributeError):
            credits = {}

    for p in eligible:
        credits[p.id] = credits.get(p.id, 0.0) + (weights[p.id] / total_w)

    chosen = max(eligible, key=lambda p: (credits.get(p.id, 0.0), weights.get(p.id, 0.0)))
    credits[chosen.id] = round(credits.get(chosen.id, 0.0) - 1.0, 6)
    await store.set_setting("daemon.project_credits", json.dumps(credits))

    share_pct = round((weights[chosen.id] / total_w) * 100.0, 1)
    return chosen, share_pct


async def record_project_cycle_completion(store: StateStore, project_id: str) -> None:
    raw_counts = await store.get_setting("daemon.project_cycle_counts")
    counts: dict[str, int] = json.loads(raw_counts) if raw_counts else {}
    counts[project_id] = int(counts.get(project_id, 0)) + 1
    await store.set_setting("daemon.project_cycle_counts", json.dumps(counts))


def build_full_orchestrator(
    store: StateStore,
    config: Config,
    *,
    llm_client: Any | None = None,
) -> tuple[Orchestrator, EventBus]:
    """Wire EventBus, LLMClient, ConsensusEngine, Explorer, Researcher, Documenter, and Orchestrator."""
    bus = EventBus(store=store)

    def _live_setting(key: str, default: Any = None) -> Any:
        # Read synchronous cached override or config
        return config.get(key, default)

    llm = llm_client or LLMClient(config=config, event_bus=bus)
    c_cfg = ConsensusConfig(
        backends=list(config.get("consensus.backends", ["gemini", "chatgpt", "claude"])),
        max_rounds=int(config.get("consensus.max_rounds", 3)),
        min_valid_responses=int(config.get("consensus.min_valid_responses", 2)),
        max_retries_per_backend=int(config.get("consensus.max_retries_per_backend", 2)),
        convergence_threshold=float(config.get("consensus.convergence_threshold", 0.7)),
        decision_method=str(config.get("consensus.decision_method", "majority")),
        minimum_agreement=float(config.get("consensus.minimum_agreement", 0.66)),
    )
    consensus = ConsensusEngine(llm_client=llm, config=c_cfg)
    orch = Orchestrator(store=store, event_bus=bus, config=config)
    orch.register_module(ExplorerEngine(store, bus, llm, consensus, config))
    orch.register_module(ResearcherEngine(store, bus, llm, consensus, config))
    orch.register_module(DocumenterEngine(store, bus, llm, consensus, config))
    return orch, bus, llm


def _atomic_sqlite_backup(src_db: Path, dst_db: Path) -> None:
    """Create a WAL-consistent SQLite snapshot using sqlite3 online backup + atomic os.replace."""
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = dst_db.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()
    src_con = sqlite3.connect(str(src_db))
    dst_con = sqlite3.connect(str(tmp_db))
    try:
        src_con.backup(dst_con)
    finally:
        dst_con.close()
        src_con.close()
    os.replace(tmp_db, dst_db)


def _is_stop_requested_sync(data_dir: Path, db_path: Path) -> bool:
    if (data_dir / "stop_requested").exists():
        return True
    if db_path.exists():
        try:
            con = sqlite3.connect(str(db_path))
            try:
                row = con.execute("SELECT value FROM system_settings WHERE key='daemon.stop_requested'").fetchone()
                return bool(row and str(row[0]).lower() == "true")
            finally:
                con.close()
        except sqlite3.Error:
            # Fail closed on transient DB lock/read error during watchdog probe
            return True
    return False


async def run_reflection(
    store: StateStore,
    config: Config,
    root: Path,
    *,
    llm_client: Any | None = None,
    auto_deploy: bool = False,
) -> dict[str, Any]:
    """Run periodic 3-model autonomous reflection over research outputs & persistent edge-case backlog."""
    projects = await store.list_projects(status=ProjectStatus.ACTIVE)
    if not projects:
        return {"ok": False, "reason": "no_active_project"}
    project = projects[0]
    sections = await store.list_sections(project.id)
    insights = await store.list_insights(project.id)
    seeds = await store.list_seeds(project.id)
    ladder = TouchstoneLadder(store)
    touchstone = await ladder.get_latest(project.id)
    if touchstone is None:
        touchstone = (await ladder.evaluate(project.id)).to_dict()

    backlog_path = root / "docs" / "EDGE_CASE_BACKLOG.md"
    backlog_items: list[dict[str, Any]] = []
    if backlog_path.exists():
        m = re.search(r"```json\s*(\{.*?\})\s*```", backlog_path.read_text(encoding="utf-8"), re.DOTALL)
        if m:
            backlog_items = json.loads(m.group(1)).get("items", [])

    attested_cnt = sum(1 for i in insights if i.status in (InsightStatus.ATTESTED, InsightStatus.INCORPORATED))
    disputed_cnt = sum(1 for i in insights if i.status == InsightStatus.DISPUTED)
    retired_seed_objs = [s for s in seeds if s.status == SeedStatus.RETIRED]
    retired_seeds = len(retired_seed_objs)

    section_previews = "\n".join(
        f"- [{s.title}] ({s.status.value}): {s.content.partition('---PROOF_ROOM---')[0].strip()[:320]}"
        for s in sorted(sections, key=lambda x: x.order_index)[-3:]
    ) or "(no sections drafted yet)"
    cooled_previews = "\n".join(
        f"- Seed '{s.text[:90]}': {s.notes or 'retired'}"
        for s in retired_seed_objs[-3:]
    ) or "(no cooled lineages yet)"

    op_logs = summarize_operational_logs(root / "logs", root=root)
    raw_fb = await store.get_setting("app.feedback_items")
    fb_items: list[dict[str, Any]] = json.loads(raw_fb) if raw_fb else []
    open_fb = [f for f in fb_items if f.get("status") in ("open", "planned")]
    fb_preview = "\n".join(
        f"- [{f.get('category', 'general')}] ({f.get('author', 'user')} on {f.get('page_context') or 'app'}): {str(f.get('content', ''))[:240]}"
        for f in open_fb[-8:]
    ) or "(no open user feedback items)"

    prompt = (
        f"Fano v3 Autonomous Meta-Reflection Check for project '{project.name}'.\n"
        f"Sections written: {len(sections)} | Verified insights: {attested_cnt} | Disputed/Counterexamples: {disputed_cnt} | "
        f"Active seeds: {len(seeds) - retired_seeds} | Cooled/Retired seeds: {retired_seeds} | "
        f"Touchstone horizon score: {touchstone.get('overall_horizon_score', 0.0)}\n"
        f"Operational Log Health (git {op_logs['git_sha']}): healthy={op_logs['healthy']}, "
        f"http_5xx={op_logs['http']['error_5xx_count']}, slow_reqs={op_logs['http']['slow_request_count']}, "
        f"oversized_reqs={op_logs['http']['oversized_response_count']}, app_errors={op_logs['telemetry']['error_count']}, "
        f"rca_incidents={op_logs['incidents_rca']['total_recent']}\n"
        f"Open User & Collaborator App Feedback ({len(open_fb)}):\n{fb_preview}\n"
        f"Recent Companion-Guide Sections:\n{section_previews}\n"
        f"Recent Cooled/Retired Lineages:\n{cooled_previews}\n"
        f"Open persistent edge-case backlog items: {len([b for b in backlog_items if b.get('status') == 'open'])}\n"
        "Assess in 4 concise bullet points: (1) Companion-Guide clarity & mathematical depth, "
        "(2) Fruitfulness vs rabbit-hole balance, (3) Operational log health & user feedback items to incorporate next, "
        "(4) Top persistent backlog item to harden next."
    )

    panel_notes: list[str] = []
    if llm_client is not None:
        for backend in list(config.get("consensus.backends", ["gemini", "chatgpt", "claude"]))[:3]:
            resp = await llm_client.send(backend, prompt, module="orchestrator")
            if resp.success and resp.text.strip():
                panel_notes.append(f"### {backend}\n{resp.text.strip()}")
    consensus_reached = len(panel_notes) >= min(2, int(config.get("consensus.min_valid_responses", 2)))
    if not panel_notes:
        panel_notes.append(
            "### Deterministic Telemetry Assessment\n"
            f"- Companion Guide has {len(sections)} section(s) and {attested_cnt} verified insight(s).\n"
            f"- Touchstone Horizon score stands at {touchstone.get('overall_horizon_score', 0.0):.3f}.\n"
            f"- Next queued hardening item: {(backlog_items[0]['id'] + ' ' + backlog_items[0]['summary']) if backlog_items else 'none'}."
        )

    now = datetime.now(timezone.utc)
    ts_slug = now.strftime("%Y%m%d_%H%M%S")
    data_dir = _data_dir(config, root)
    refl_dir = data_dir / "reflections"
    refl_dir.mkdir(parents=True, exist_ok=True)

    backup_file: str | None = None
    if auto_deploy:
        db_file = Path(config.get("database.path", str(data_dir / "research.db")))
        if db_file.exists():
            bdir = data_dir / "backups"
            bpath = bdir / f"research_{ts_slug}.db"
            _atomic_sqlite_backup(db_file, bpath)
            backup_file = str(bpath)

    report_md = "\n\n".join([
        f"# Fano v3 Autonomous Reflection — {now.isoformat()}",
        f"- **Project**: `{project.id}`",
        f"- **Sections**: {len(sections)} | **Verified Insights**: {attested_cnt} | **Obstructions/Disputes**: {disputed_cnt}",
        f"- **Panel Consensus Reached**: `{consensus_reached}` ({len(panel_notes)} response(s))",
        f"- **Touchstone Horizon Score**: `{touchstone.get('overall_horizon_score', 0.0)}`",
        f"- **DB Backup Snapshot**: `{backup_file or 'not_requested'}`",
        *panel_notes,
    ]) + "\n"
    out_file = refl_dir / f"reflection_{ts_slug}.md"
    out_file.write_text(report_md, encoding="utf-8")

    summary = {
        "evaluated_at": now.isoformat(),
        "report_path": str(out_file),
        "sections": len(sections),
        "verified_insights": attested_cnt,
        "panel_responses": len(panel_notes),
        "consensus_reached": consensus_reached,
        "touchstone_score": touchstone.get("overall_horizon_score", 0.0),
        "open_backlog_count": len([b for b in backlog_items if b.get("status") == "open"]),
        "open_feedback_count": len(open_fb),
        "operational_health": {
            "git_sha": op_logs["git_sha"],
            "healthy": op_logs["healthy"],
            "http_5xx": op_logs["http"]["error_5xx_count"],
            "slow_requests": op_logs["http"]["slow_request_count"],
            "oversized_responses": op_logs["http"]["oversized_response_count"],
            "app_errors": op_logs["telemetry"]["error_count"],
            "rca_incidents": op_logs["incidents_rca"]["total_recent"],
        },
        "db_backup": backup_file,
        "auto_deploy": auto_deploy,
        "excerpt": panel_notes[0][:500],
    }
    await store.set_setting(f"reflection.latest.{project.id}", json.dumps(summary))
    if project.id == "fano-mathematics":
        await store.set_setting("reflection.latest", json.dumps(summary))
    return summary


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def check_watchdog(
    root: Path,
    config: Config,
    *,
    auto_restart: bool = False,
    spawner: Callable[[list[str]], int] | None = None,
    ui_checker: Callable[[str], bool] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Check out-of-band stop switch, daemon PID/heartbeat, log health, and UI liveness; restart if needed."""
    data_dir = _data_dir(config, root)
    db_path = Path(config.get("database.path", str(data_dir / "research.db")))

    if _is_stop_requested_sync(data_dir, db_path):
        return {
            "status": "paused_by_owner",
            "restarted_daemon": False,
            "restarted_ui": False,
            "stop_requested": True,
        }

    now_val = now_ts if now_ts is not None else time.time()
    max_age = float(config.get("daemon.max_heartbeat_age_seconds", 900))
    hb_path = data_dir / "heartbeat.json"
    pid_path = data_dir / "fano_daemon.pid"

    daemon_pid = int(pid_path.read_text().strip()) if pid_path.exists() and pid_path.read_text().strip().isdigit() else 0
    pid_ok = _pid_alive(daemon_pid)
    hb_ok = False
    hb_ts = 0.0
    hb_age: float | None = None
    if hb_path.exists():
        try:
            hb = json.loads(hb_path.read_text(encoding="utf-8"))
            hb_ts = float(hb.get("timestamp", 0.0))
            hb_age = max(0.0, now_val - hb_ts)
            hb_ok = hb_age <= max_age
        except (ValueError, OSError):
            hb_ok = False

    log_fatal = False
    daemon_log = root / "logs" / "daemon.log"
    if daemon_log.exists():
        try:
            if daemon_log.stat().st_mtime >= hb_ts:
                tail_txt = "\n".join(daemon_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
                if "CRITICAL" in tail_txt or "FATAL" in tail_txt:
                    log_fatal = True
        except OSError:
            pass

    daemon_healthy = pid_ok and hb_ok and not log_fatal

    host = str(config.get("control.host", "127.0.0.1"))
    port = int(config.get("control.port", 8080))
    ui_url = f"http://{host}:{port}/login"
    if ui_checker is not None:
        ui_healthy = ui_checker(ui_url)
    else:
        try:
            with urllib.request.urlopen(ui_url, timeout=3) as resp:
                ui_healthy = resp.status < 500
        except Exception:
            ui_healthy = False

    # Re-check durable owner stop after UI check to eliminate TOCTOU race before any spawn
    if _is_stop_requested_sync(data_dir, db_path):
        return {
            "status": "paused_by_owner",
            "restarted_daemon": False,
            "restarted_ui": False,
            "stop_requested": True,
        }

    def _default_spawn(cmd: list[str]) -> int:
        log_dir = root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        out = open(log_dir / "watchdog_spawn.log", "a", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(root), stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        return proc.pid

    launch = spawner or _default_spawn
    restarted_daemon = False
    restarted_ui = False
    restarted_tunnel = False
    fano_cmd = [sys.executable, "-m", "orchestrator.src.cli", "--root", str(root), "--db", str(db_path)]
    wlog_dir = root / "logs"
    wlog_dir.mkdir(parents=True, exist_ok=True)

    # Optional public Cloudflare tunnel supervision (when data/cloudflared_fano.yml is configured)
    cf_cfg = data_dir / "cloudflared_fano.yml"
    cf_pid_file = data_dir / "cloudflared_fano.pid"
    tunnel_configured = cf_cfg.exists() and Path("/usr/local/bin/cloudflared").exists()
    tunnel_healthy = True
    if tunnel_configured:
        cf_pid = int(cf_pid_file.read_text().strip()) if cf_pid_file.exists() and cf_pid_file.read_text().strip().isdigit() else 0
        tunnel_healthy = _pid_alive(cf_pid)

    # Capture pre-restart RCA dossier whenever daemon or UI is unhealthy!
    incident_reasons: list[str] = []
    if not pid_ok:
        incident_reasons.append(f"daemon_pid_not_alive(pid={daemon_pid})")
    if not hb_ok:
        incident_reasons.append(f"daemon_heartbeat_stale(age={hb_age})")
    if log_fatal:
        incident_reasons.append("daemon_log_contains_critical_or_fatal")
    if not ui_healthy:
        incident_reasons.append(f"ui_unreachable_or_5xx(url={ui_url})")
    if tunnel_configured and not tunnel_healthy:
        incident_reasons.append("cloudflared_public_tunnel_down")

    hb_snapshot = None
    if hb_path.exists():
        try:
            hb_snapshot = json.loads(hb_path.read_text(encoding="utf-8"))
        except Exception:
            hb_snapshot = None

    if auto_restart and not daemon_healthy:
        if pid_ok and daemon_pid > 0 and spawner is None:
            try:
                os.kill(daemon_pid, 15)
            except OSError:
                pass
        launch([*fano_cmd, "daemon", "start", "--foreground", "--watchdog-respawn"])
        restarted_daemon = True

    if auto_restart and not ui_healthy:
        launch([*fano_cmd, "ui", "--host", host, "--port", str(port)])
        restarted_ui = True

    if auto_restart and tunnel_configured and not tunnel_healthy and spawner is None:
        import pwd
        real_home = pwd.getpwuid(os.getuid()).pw_dir
        cf_out = open(wlog_dir / "cloudflared_fano.log", "a", encoding="utf-8")
        cf_env = {**os.environ, "HOME": real_home}
        cf_proc = subprocess.Popen(
            ["/usr/local/bin/cloudflared", "--no-autoupdate", "--config", str(cf_cfg), "tunnel", "run"],
            cwd=str(root),
            env=cf_env,
            stdout=cf_out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        cf_pid_file.write_text(f"{cf_proc.pid}\n", encoding="utf-8")
        restarted_tunnel = True

    if incident_reasons:
        capture_rca_incident(
            wlog_dir,
            root,
            incident_type="watchdog_service_down_or_degraded",
            reasons=incident_reasons,
            recovery_action={
                "auto_restart_enabled": auto_restart,
                "restarted_daemon": restarted_daemon,
                "restarted_ui": restarted_ui,
                "restarted_tunnel": restarted_tunnel,
            },
            heartbeat=hb_snapshot,
        )

    record = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": "healthy" if (daemon_healthy and ui_healthy and tunnel_healthy) else ("restarted" if (restarted_daemon or restarted_ui or restarted_tunnel) else "degraded"),
        "daemon_healthy": daemon_healthy,
        "log_healthy": not log_fatal,
        "ui_healthy": ui_healthy,
        "tunnel_healthy": tunnel_healthy,
        "heartbeat_age_seconds": hb_age,
        "restarted_daemon": restarted_daemon,
        "restarted_ui": restarted_ui,
        "restarted_tunnel": restarted_tunnel,
        "stop_requested": False,
    }
    with open(wlog_dir / "watchdog.log", "a", encoding="utf-8") as wf:
        wf.write(json.dumps(record) + "\n")
    return record


def build_cron_line(root: Path, db_path: Path) -> str:
    import pwd
    real_home = pwd.getpwuid(os.getuid()).pw_dir
    return (
        f"*/5 * * * * cd {root} && HOME={real_home} PYTHONPATH={root} {sys.executable} -m orchestrator.src.cli "
        f"--root {root} --db {db_path} watchdog check --auto-restart >> {root / 'logs' / 'cron_watchdog.log'} 2>&1 # fano-v3-watchdog"
    )


def install_watchdog_cron(root: Path, db_path: Path) -> str:
    line = build_cron_line(root, db_path)
    existing = ""
    proc = subprocess.run(["crontab", "-l"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode == 0:
        existing = proc.stdout
    kept = [ln for ln in existing.splitlines() if "fano-v3-watchdog" not in ln and ln.strip()]
    kept.append(line)
    new_cron = "\n".join(kept) + "\n"
    subprocess.run(["crontab", "-"], input=new_cron, text=True, check=True)
    return line


def acquire_daemon_lock(lock_path: Path):
    """Acquire nonblocking exclusive flock per framework.md §3.6; raise BlockingIOError if already held."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    return fh


async def _async_dispatch(args: argparse.Namespace, root: Path, config: Config, proj_raw: dict[str, Any]) -> int:
    db_path = Path(config.get("database.path", str(root / "data" / "research.db")))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = StateStore(db_path)
    await store.connect()
    try:
        if args.cmd == "bootstrap":
            mp = Path(args.manifest).resolve() if getattr(args, "manifest", None) else None
            res = await bootstrap_project(store, config, proj_raw, manifest_path=mp)
            print(json.dumps(res, indent=2))
            return 0

        if args.cmd == "harvest":
            projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            if not projects:
                await bootstrap_project(store, config, proj_raw)
                projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            mp = Path(args.manifest).resolve() if args.manifest else None
            res = await harvest_directory_into_store(
                store, projects[0].id, Path(args.path).resolve(),
                include_private=bool(args.include_private), manifest_path=mp,
            )
            orch = Orchestrator(store=store, event_bus=EventBus(store=store), config=config)
            res["graph"] = await orch.sync_knowledge_graph(projects[0].id)
            print(json.dumps(res, indent=2))
            return 0

        if args.cmd == "goal":
            projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            if not projects:
                await bootstrap_project(store, config, proj_raw)
                projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            proj = projects[0]
            if args.goal_action == "set":
                await store.update_project(proj.id, goal=args.text)
                proj = await store.get_project(proj.id)  # type: ignore[assignment]
            print(json.dumps({"project_id": proj.id, "name": proj.name, "goal": proj.goal}, indent=2))
            return 0

        if args.cmd == "seed":
            projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            if not projects:
                await bootstrap_project(store, config, proj_raw)
                projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            proj = projects[0]
            if args.seed_action == "add":
                now = datetime.now(timezone.utc)
                tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
                sd = Seed(
                    id=generate_id(), project_id=proj.id, text=args.text,
                    type=SeedType(args.type), priority=max(1, min(10, int(args.priority))),
                    tags=tags, confidence=Confidence.HIGH, source="cli_owner",
                    notes=None, status=SeedStatus.ACTIVE, parent_seed_id=None,
                    modification_reason=None, exploration_count=0, created_at=now, updated_at=now,
                )
                await store.create_seed(sd)
                print(json.dumps({"added_seed_id": sd.id, "priority": sd.priority, "type": sd.type.value}))
                return 0
            seeds = await store.list_seeds(proj.id)
            print(json.dumps([
                {"id": s.id, "priority": s.priority, "type": s.type.value, "status": s.status.value, "text": s.text[:120]}
                for s in seeds
            ], indent=2))
            return 0

        if args.cmd == "feedback":
            raw_fb = await store.get_setting("app.feedback_items")
            items = json.loads(raw_fb) if raw_fb else []
            if args.fb_action == "list":
                st = (args.status or "all").lower()
                filtered = items if st == "all" else [x for x in items if x.get("status") == st]
                print(json.dumps(filtered, indent=2, ensure_ascii=False))
                return 0
            if args.fb_action == "update":
                target = next((x for x in items if x.get("id") == args.id), None)
                if not target:
                    print(json.dumps({"ok": False, "error": "not_found"}))
                    return 1
                target["status"] = args.status
                if args.note is not None:
                    target["dev_note"] = args.note
                target["updated_at"] = datetime.now(timezone.utc).isoformat()
                await store.set_setting("app.feedback_items", json.dumps(items, ensure_ascii=False))
                print(json.dumps({"ok": True, "updated": target}, indent=2, ensure_ascii=False))
                return 0

        if args.cmd == "project":
            if args.proj_action == "list":
                projs = await store.list_projects()
                raw_alloc = await store.get_setting("quotas.project_allocations")
                saved_alloc = json.loads(raw_alloc) if raw_alloc else {}
                raw_cnt = await store.get_setting("daemon.project_cycle_counts")
                cnts = json.loads(raw_cnt) if raw_cnt else {}
                active_w = {
                    p.id: max(0.0, float(saved_alloc.get(p.id, 100.0 if p.id == "fano-mathematics" else 25.0)))
                    for p in projs if p.status == ProjectStatus.ACTIVE
                }
                tot_w = sum(active_w.values()) or 1.0
                print(json.dumps([
                    {
                        "id": p.id,
                        "name": p.name,
                        "status": p.status.value,
                        "weight": active_w.get(p.id, 0.0),
                        "share_pct": round((active_w.get(p.id, 0.0) / tot_w) * 100.0, 1) if p.status == ProjectStatus.ACTIVE else 0.0,
                        "cycles_completed": int(cnts.get(p.id, 0)),
                    }
                    for p in projs
                ], indent=2))
                return 0

            if args.proj_action == "create":
                if args.from_yaml:
                    yp = Path(args.from_yaml).resolve()
                    ydata = yaml.safe_load(yp.read_text(encoding="utf-8"))
                    proj = _project_from_dict(ydata, owner_id=None)
                else:
                    proj = _project_from_dict({
                        "id": args.id,
                        "name": args.name,
                        "goal": args.goal,
                        "context": args.context or "",
                    }, owner_id=None)
                existing_p = await store.get_project(proj.id)
                if existing_p is None:
                    await store.create_project(proj)
                if args.from_yaml:
                    now = datetime.now(timezone.utc)
                    seen_h = {content_hash(s.text) for s in await store.list_seeds(proj.id)}
                    for sd in ydata.get("starter_seeds", []):
                        h = content_hash(sd["text"])
                        if h in seen_h:
                            continue
                        seen_h.add(h)
                        await store.create_seed(Seed(
                            id=generate_id(),
                            project_id=proj.id,
                            text=sd["text"],
                            type=SeedType(sd.get("type", "question")),
                            priority=int(sd.get("priority", 9)),
                            tags=list(sd.get("tags", [])),
                            confidence=Confidence.HIGH,
                            source="project_bootstrap",
                            notes=None,
                            status=SeedStatus.ACTIVE,
                            parent_seed_id=None,
                            modification_reason=None,
                            exploration_count=0,
                            created_at=now,
                            updated_at=now,
                        ))
                orch = Orchestrator(store=store, event_bus=EventBus(store=store), config=config)
                g_stats = await orch.sync_knowledge_graph(proj.id)
                print(json.dumps({"created_or_loaded": proj.id, "name": proj.name, "graph": g_stats}, indent=2))
                return 0

            if args.proj_action == "allocate":
                raw_alloc = await store.get_setting("quotas.project_allocations")
                alloc_map = json.loads(raw_alloc) if raw_alloc else {}
                for pair in args.shares:
                    if "=" not in pair:
                        raise SystemExit(f"Expected project_id=percent, got: {pair}")
                    pid, val_s = pair.split("=", 1)
                    alloc_map[pid.strip()] = max(0.0, float(val_s))
                if sum(alloc_map.values()) <= 0.0:
                    raise SystemExit("Total allocation across projects must be > 0")
                await store.set_setting("quotas.project_allocations", json.dumps(alloc_map))
                await store.set_setting("daemon.project_credits", "{}")
                tot = sum(alloc_map.values())
                norm = {k: round((v / tot) * 100.0, 1) for k, v in alloc_map.items()}
                print(json.dumps({"allocations": alloc_map, "normalized_share_pct": norm}, indent=2))
                return 0

        if args.cmd == "user":
            from werkzeug.security import generate_password_hash
            raw_accts = await store.get_setting("auth.local_accounts")
            accts = json.loads(raw_accts) if raw_accts else {}
            if args.user_action == "list":
                print(json.dumps({
                    u: {
                        "role": v.get("role"),
                        "display_name": v.get("display_name"),
                        "allowed_projects": v.get("allowed_projects", ["*"]),
                    }
                    for u, v in accts.items()
                }, indent=2))
                return 0
            if args.user_action == "remove":
                accts.pop(args.username.strip().lower(), None)
                await store.set_setting("auth.local_accounts", json.dumps(accts))
                print(json.dumps({"removed": args.username.strip().lower()}))
                return 0
            if args.user_action == "set":
                uname = args.username.strip().lower()
                dname = args.display_name or args.username.strip()
                raw_projs = (getattr(args, "projects", None) or "").strip()
                if args.role == "owner" or not raw_projs or raw_projs == "*":
                    allowed_projs = ["*"]
                else:
                    allowed_projs = [p.strip() for p in raw_projs.split(",") if p.strip()]
                accts[uname] = {
                    "password_hash": generate_password_hash(args.password),
                    "role": args.role,
                    "display_name": dname,
                    "allowed_projects": allowed_projs,
                }
                await store.set_setting("auth.local_accounts", json.dumps(accts))
                existing_u = await store.get_user_by_username(uname)
                if existing_u is None:
                    await store.create_user(User(
                        id=generate_id(),
                        username=uname,
                        display_name=dname,
                        created_at=datetime.now(timezone.utc),
                    ))
                print(json.dumps({"configured_user": uname, "role": args.role, "display_name": dname, "allowed_projects": allowed_projs}))
                return 0

        if args.cmd == "allowance":
            if args.allowance_action == "set":
                pct = max(0, min(99, int(args.percent)))
                await store.set_setting("quotas.weekly_allowance_pct", str(pct))
            cur = await store.get_setting("quotas.weekly_allowance_pct") or str(config.get("quotas.weekly_allowance_pct", 90))
            days = int(config.get("quotas.silence_days", 8))
            print(json.dumps({
                "weekly_allowance_pct": int(float(cur)),
                "silence_days": days,
                "daily_runway_pct_of_weekly": round(float(cur) / max(1, days), 2),
            }, indent=2))
            return 0

        if args.cmd == "touchstone":
            projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            if not projects:
                await bootstrap_project(store, config, proj_raw)
                projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            ladder = TouchstoneLadder(store)
            if args.ts_action == "status":
                rep = await ladder.get_latest(projects[0].id) or (await ladder.evaluate(projects[0].id)).to_dict()
            else:
                rep = (await ladder.evaluate(projects[0].id)).to_dict()
            print(json.dumps(rep, indent=2))
            return 0

        if args.cmd == "reflect":
            has_real_key = os.environ.get(config.get("llm.api_key_env", "OPENROUTER_API_KEY"), "") not in ("", "cli-subscription-mode")
            refl_llm = LLMClient(config=config, event_bus=EventBus(store=store)) if (config.get("llm.transport") == "cli" or has_real_key) else None
            res = await run_reflection(store, config, root, llm_client=refl_llm, auto_deploy=bool(args.auto_deploy))
            print(json.dumps(res, indent=2))
            return 0

        if args.cmd == "render":
            projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            if not projects:
                await bootstrap_project(store, config, proj_raw)
                projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            out_dir = Path(config.get("documenter.document_dir", str(root / "data" / "document")))
            renderer = Renderer(store, config)
            await renderer.save(projects[0], out_dir)
            print(json.dumps({"rendered_to": str(out_dir / "main.md")}))
            return 0

        if args.cmd == "step":
            projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            if not projects:
                await bootstrap_project(store, config, proj_raw)
                projects = await store.list_projects(status=ProjectStatus.ACTIVE)
            explicit_pid = getattr(args, "project", None)
            if explicit_pid:
                chosen = await store.get_project(explicit_pid)
                if chosen is None:
                    raise SystemExit(f"Project not found: {explicit_pid}")
                share_pct = 100.0
            else:
                chosen, share_pct = await select_next_project_weighted(store)
                if chosen is None:
                    chosen = projects[0]
            config._project = chosen
            orch, _, _ = build_full_orchestrator(store, config)
            hb_path = _data_dir(config, root) / "heartbeat.json"
            summary = await orch.run_cycle(heartbeat_path=hb_path)
            await record_project_cycle_completion(store, chosen.id)
            summary["allocated_share_pct"] = share_pct
            print(json.dumps(summary, indent=2))
            return 0

        if args.cmd == "daemon":
            data_dir = _data_dir(config, root)
            stop_file = data_dir / "stop_requested"
            pid_file = data_dir / "fano_daemon.pid"
            lock_file = data_dir / "fano_daemon.lock"
            hb_file = data_dir / "heartbeat.json"

            if args.daemon_action == "stop":
                stop_file.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
                await store.set_setting("daemon.stop_requested", "true")
                pid = int(pid_file.read_text().strip()) if pid_file.exists() and pid_file.read_text().strip().isdigit() else 0
                if _pid_alive(pid):
                    try:
                        os.kill(pid, 15)
                    except OSError:
                        pass
                print(json.dumps({"stopped": True, "pid": pid}))
                return 0

            if args.daemon_action == "status":
                pid = int(pid_file.read_text().strip()) if pid_file.exists() and pid_file.read_text().strip().isdigit() else 0
                stop_req = stop_file.exists() or ((await store.get_setting("daemon.stop_requested")) == "true")
                hb = json.loads(hb_file.read_text(encoding="utf-8")) if hb_file.exists() else None
                pct = await store.get_setting("quotas.weekly_allowance_pct") or str(config.get("quotas.weekly_allowance_pct", 90))
                print(json.dumps({
                    "running": _pid_alive(pid) and not stop_req,
                    "pid": pid,
                    "stop_requested": stop_req,
                    "weekly_allowance_pct": int(float(pct)),
                    "heartbeat": hb,
                }, indent=2))
                return 0

            if args.daemon_action == "start":
                if getattr(args, "watchdog_respawn", False):
                    if stop_file.exists() or (await store.get_setting("daemon.stop_requested")) == "true":
                        print(json.dumps({"started": False, "reason": "paused_by_owner"}))
                        return 0

                if not args.foreground:
                    if not getattr(args, "watchdog_respawn", False):
                        if stop_file.exists():
                            stop_file.unlink()
                        await store.set_setting("daemon.stop_requested", "false")
                    log_dir = root / "logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    out = open(log_dir / "daemon.log", "a", encoding="utf-8")
                    cmd = [sys.executable, "-m", "orchestrator.src.cli", "--root", str(root), "--db", str(db_path), "daemon", "start", "--foreground"]
                    if args.max_cycles:
                        cmd.extend(["--max-cycles", str(args.max_cycles)])
                    proc = subprocess.Popen(cmd, cwd=str(root), stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                    print(json.dumps({"started_background": True, "pid": proc.pid, "log": str(log_dir / "daemon.log")}))
                    return 0

                configure_file_logging(root / "logs", service="daemon", root=root)
                dlog = get_logger("orchestrator", "daemon")
                try:
                    lock_fh = acquire_daemon_lock(lock_file)
                except BlockingIOError:
                    print(json.dumps({"started": False, "reason": "daemon_lock_already_held"}))
                    return 1

                pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
                try:
                    if getattr(args, "watchdog_respawn", False):
                        if stop_file.exists() or (await store.get_setting("daemon.stop_requested")) == "true":
                            print(json.dumps({"started": False, "reason": "paused_by_owner"}))
                            return 0
                    else:
                        if stop_file.exists():
                            stop_file.unlink()
                        await store.set_setting("daemon.stop_requested", "false")

                    projects = await store.list_projects(status=ProjectStatus.ACTIVE)
                    if not projects:
                        await bootstrap_project(store, config, proj_raw)
                        projects = await store.list_projects(status=ProjectStatus.ACTIVE)
                    shared_bus = EventBus(store=store)
                    shared_llm = LLMClient(config=config, event_bus=shared_bus)
                    orchestrators_by_pid: dict[str, Orchestrator] = {}
                    ladder = TouchstoneLadder(store)

                    def _get_isolated_orchestrator(proj_obj: Project) -> Orchestrator:
                        import copy
                        if proj_obj.id not in orchestrators_by_pid:
                            proj_cfg = copy.copy(config)
                            proj_cfg._project = proj_obj
                            orch_inst, _, _ = build_full_orchestrator(store, proj_cfg, llm_client=shared_llm)
                            orchestrators_by_pid[proj_obj.id] = orch_inst
                        else:
                            orchestrators_by_pid[proj_obj.id]._config._project = proj_obj
                        return orchestrators_by_pid[proj_obj.id]

                    cycle_sleep = float(config.get("daemon.cycle_interval_seconds", 45))
                    ts_every = max(1, int(config.get("daemon.touchstone_every_n_cycles", 4)))
                    refl_every = max(1, int(config.get("daemon.reflect_every_n_cycles", 8)))
                    auto_dep = bool(config.get("daemon.auto_deploy_reflections", True))

                    write_heartbeat(hb_file, {
                        "timestamp": time.time(),
                        "iso_time": datetime.now(timezone.utc).isoformat(),
                        "pid": os.getpid(),
                        "status": "starting",
                        "healthy": True,
                    })

                    cycles = 0
                    while True:
                        if stop_file.exists() or (await store.get_setting("daemon.stop_requested")) == "true":
                            break
                        pct_str = await store.get_setting("quotas.weekly_allowance_pct")
                        if pct_str is not None:
                            config._data.setdefault("quotas", {})["weekly_allowance_pct"] = float(pct_str)
                            if float(pct_str) <= 0.0:
                                write_heartbeat(hb_file, {"timestamp": time.time(), "pid": os.getpid(), "status": "allowance_zero_idle", "healthy": True})
                                if args.max_cycles and cycles >= args.max_cycles:
                                    break
                                await asyncio.sleep(min(cycle_sleep, 5.0))
                                continue

                        try:
                            t0 = time.perf_counter()
                            chosen_proj, proj_share = await select_next_project_weighted(store)
                            if chosen_proj is None:
                                all_act = await store.list_projects(status=ProjectStatus.ACTIVE)
                                if not all_act:
                                    await asyncio.sleep(min(cycle_sleep, 10.0))
                                    continue
                                chosen_proj = all_act[0]
                            orch = _get_isolated_orchestrator(chosen_proj)

                            async def _pulse_hb(c_num: int, pid_name: str) -> None:
                                while True:
                                    await asyncio.sleep(45.0)
                                    write_heartbeat(hb_file, {
                                        "timestamp": time.time(),
                                        "iso_time": datetime.now(timezone.utc).isoformat(),
                                        "pid": os.getpid(),
                                        "project_id": pid_name,
                                        "status": f"running_cycle_{c_num}_{pid_name}",
                                        "healthy": True,
                                    })

                            hb_task = asyncio.create_task(_pulse_hb(cycles + 1, chosen_proj.id))
                            try:
                                cycle_summary = await asyncio.wait_for(
                                    orch.run_cycle(heartbeat_path=hb_file),
                                    timeout=float(config.get("daemon.max_cycle_duration_seconds", 2700)),
                                )
                            finally:
                                hb_task.cancel()
                            await record_project_cycle_completion(store, chosen_proj.id)
                            cycles += 1
                            dlog.info(
                                "daemon.cycle.completed",
                                cycle=cycles,
                                project_id=chosen_proj.id,
                                project_share_pct=proj_share,
                                duration_sec=round(time.perf_counter() - t0, 2),
                                actions=cycle_summary,
                            )
                            if cycles % ts_every == 0 and chosen_proj.id == "fano-mathematics":
                                await ladder.evaluate(chosen_proj.id)
                            if cycles % refl_every == 0:
                                refl_client = shared_llm if config.get("llm.transport") == "cli" else None
                                await run_reflection(store, config, root, llm_client=refl_client, auto_deploy=auto_dep)
                        except Exception as exc:
                            import traceback as _tb
                            tb_str = _tb.format_exc()[-4000:]
                            dlog.error("daemon.cycle.exception", cycle=cycles + 1, error=str(exc), exc_type=type(exc).__name__, traceback=tb_str)
                            capture_rca_incident(
                                root / "logs",
                                root,
                                incident_type="daemon_cycle_exception",
                                reasons=[f"{type(exc).__name__}: {exc}"],
                                recovery_action={"recovered_in_loop": True, "cycle": cycles + 1},
                                extra={"traceback": tb_str},
                            )
                            sys.stderr.write(f"[daemon cycle warning] {type(exc).__name__}: {exc}\n")
                            sys.stderr.flush()
                            write_heartbeat(hb_file, {
                                "timestamp": time.time(),
                                "iso_time": datetime.now(timezone.utc).isoformat(),
                                "pid": os.getpid(),
                                "status": f"recovered_from_{type(exc).__name__}",
                                "healthy": True,
                            })
                        if args.max_cycles and cycles >= args.max_cycles:
                            break
                        await asyncio.sleep(cycle_sleep)
                finally:
                    lock_fh.close()
                return 0
    finally:
        await store.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fano", description="Fano v3 Autonomous Research & Companion-Guide CLI")
    p.add_argument("--root", default=None, help="Repository root directory")
    p.add_argument("--db", default=None, help="Override SQLite database path")
    p.add_argument("--cli-transport", action="store_true", help="Enable local subscription CLI pool transport")

    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="Check SQLite FTS5, bwrap, git, and subscription CLI binaries")

    bp = sub.add_parser("bootstrap", help="Initialize active project, default seeds, and KnowledgeGraph")
    bp.add_argument("--manifest", default=None, help="Optional curated harvest JSON manifest")

    hp = sub.add_parser("harvest", help="Harvest prior-work corpus read-only into local StateStore")
    hp.add_argument("path", help="Corpus root directory (e.g. /home/swami/balanced-cube)")
    hp.add_argument("--manifest", default=None, help="Optional curated JSON manifest")
    hp.add_argument("--include-private", action="store_true", help="Include local private research brief in gitignored DB")

    gp = sub.add_parser("goal", help="Show or update the North-Star project goal")
    gsub = gp.add_subparsers(dest="goal_action", required=True)
    gsub.add_parser("show")
    gset = gsub.add_parser("set")
    gset.add_argument("text", help="New North-Star research goal")

    sp = sub.add_parser("seed", help="List or plant research seeds")
    ssub = sp.add_subparsers(dest="seed_action", required=True)
    ssub.add_parser("list")
    sadd = ssub.add_parser("add")
    sadd.add_argument("text", help="Seed statement or question")
    sadd.add_argument("--type", default="question", choices=["axiom", "conjecture", "question"])
    sadd.add_argument("--priority", type=int, default=9)
    sadd.add_argument("--tags", default="")

    ap = sub.add_parser("allowance", help="Show or set live weekly subscription allowance percentage (0-99)")
    asub = ap.add_subparsers(dest="allowance_action", required=True)
    asub.add_parser("show")
    aset = asub.add_parser("set")
    aset.add_argument("percent", type=int)

    stp = sub.add_parser("step", help="Execute one deterministic Explorer->Researcher->Documenter cycle")
    stp.add_argument("--live-cli", action="store_true", help="Use real local subscription CLI pool")
    stp.add_argument("--project", default=None, help="Optional project_id override (otherwise uses weighted allocation)")

    dp = sub.add_parser("daemon", help="Manage continuous background Silence-Mode research daemon")
    dsub = dp.add_subparsers(dest="daemon_action", required=True)
    dstart = dsub.add_parser("start")
    dstart.add_argument("--foreground", action="store_true")
    dstart.add_argument("--watchdog-respawn", action="store_true")
    dstart.add_argument("--max-cycles", type=int, default=0)
    dsub.add_parser("stop")
    dsub.add_parser("status")

    wp = sub.add_parser("watchdog", help="Check daemon/UI health and auto-restart or install 5-min cron")
    wp.add_argument("watchdog_action", nargs="?", default="check", choices=["check"])
    wp.add_argument("--auto-restart", action="store_true")
    wp.add_argument("--print-cron", action="store_true")
    wp.add_argument("--install-cron", action="store_true")

    tp = sub.add_parser("touchstone", help="Run or inspect the Addition<->Multiplication Touchstone Ladder")
    tp.add_argument("ts_action", nargs="?", default="run", choices=["run", "status"])

    rp = sub.add_parser("reflect", help="Run 3-model autonomous reflection over research outputs & backlog")
    rp.add_argument("--auto-deploy", action="store_true")

    sub.add_parser("render", help="Render Companion Guide main.md and Proof Room appendices")

    lp = sub.add_parser("logs", help="Inspect structured operational telemetry & post-deployment RCA incidents")
    lp.add_argument("logs_action", nargs="?", default="summary", choices=["summary", "rca"])

    usrp = sub.add_parser("user", help="Manage hashed password accounts for public collaborator hosting")
    usrsub = usrp.add_subparsers(dest="user_action", required=True)
    usrsub.add_parser("list")
    urm = usrsub.add_parser("remove")
    urm.add_argument("username")
    uset = usrsub.add_parser("set")
    uset.add_argument("username")
    uset.add_argument("password")
    uset.add_argument("--role", default="collaborator", choices=["owner", "collaborator"])
    uset.add_argument("--display-name", default=None)
    uset.add_argument("--projects", default=None, help="Comma-separated project IDs this collaborator may access (or * for all)")

    prjp = sub.add_parser("project", help="List, create, or allocate compute % across concurrent research projects")
    prjsub = prjp.add_subparsers(dest="proj_action", required=True)
    prjsub.add_parser("list")
    pcr = prjsub.add_parser("create")
    pcr.add_argument("--from-yaml", default=None, help="Create project & starter seeds from YAML file")
    pcr.add_argument("--id", default=None)
    pcr.add_argument("--name", default=None)
    pcr.add_argument("--goal", default=None)
    pcr.add_argument("--context", default="")
    pall = prjsub.add_parser("allocate")
    pall.add_argument("shares", nargs="+", help="Project resource weights, e.g. fano-mathematics=75 black-holes-research=25")

    fbp = sub.add_parser("feedback", help="Inspect and update user/collaborator app feedback items")
    fbsub = fbp.add_subparsers(dest="fb_action", required=True)
    fbl = fbsub.add_parser("list")
    fbl.add_argument("--status", default="open", choices=["all", "open", "planned", "implemented", "archived"])
    fbu = fbsub.add_parser("update")
    fbu.add_argument("id")
    fbu.add_argument("--status", required=True, choices=["open", "planned", "implemented", "archived"])
    fbu.add_argument("--note", default=None)

    up = sub.add_parser("ui", help="Run the Fano v3 Web UI on 127.0.0.1:8080")
    up.add_argument("--host", default="127.0.0.1")
    up.add_argument("--port", type=int, default=8080)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = _repo_root(args.root)
    use_cli = bool(args.cli_transport or getattr(args, "live_cli", False) or (args.cmd == "daemon" and getattr(args, "daemon_action", "") == "start" and os.environ.get("FANO_OFFLINE_TEST") != "1"))
    config, raw_cfg, proj_raw = _load_config(root, args.db, cli_transport=use_cli)
    db_path = Path(config.get("database.path", str(root / "data" / "research.db")))

    if args.cmd == "doctor":
        rep = run_doctor(root, config)
        print(json.dumps(rep, indent=2))
        return 0 if rep["healthy"] else 1

    if args.cmd == "logs":
        diag = summarize_operational_logs(root / "logs", root=root)
        if args.logs_action == "rca":
            print(json.dumps(diag["incidents_rca"], indent=2))
        else:
            print(json.dumps(diag, indent=2))
        return 0

    if args.cmd == "watchdog":
        if args.print_cron:
            print(build_cron_line(root, db_path))
            return 0
        if args.install_cron:
            installed = install_watchdog_cron(root, db_path)
            print(json.dumps({"installed_cron": installed}))
            return 0
        rep = check_watchdog(root, config, auto_restart=bool(args.auto_restart))
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "ui":
        from control.async_utils import run_async
        from control.server import create_app
        store = StateStore(db_path)
        run_async(store.connect())
        run_async(bootstrap_project(store, config, proj_raw))
        bus = EventBus(store=store)
        app = create_app(store=store, event_bus=bus, config=config)
        app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)
        return 0

    return asyncio.run(_async_dispatch(args, root, config, proj_raw))


if __name__ == "__main__":
    raise SystemExit(main())
