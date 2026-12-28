"""Status blueprint — system health, live allowance pacing, preflight & daemon controls."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from flask import Blueprint, current_app, g, request

from control.async_utils import run_async
from shared.logging import summarize_operational_logs
from shared.models import ProjectStatus

from .helpers import check_project_access, err, get_allowed_projects, get_config, get_store, is_current_user_owner, ok, ok_list, paginate, publish_event, require_owner_access, serialize

bp = Blueprint("status_v2", __name__, url_prefix="/api/status")


def _require_project_owner() -> tuple | None:
    """Ensure only the project owner (never a collaborator/viewer) can alter allowance or scheduling."""
    store = get_store()
    projects = run_async(store.list_projects(status=ProjectStatus.ACTIVE))
    proj = projects[0] if projects else None
    return require_owner_access(proj)


@bp.route("", methods=["GET"])
def status():
    """Return module health overview + current allowance & daemon stop switch."""
    store = get_store()
    config = get_config()
    pct_raw = run_async(store.get_setting("quotas.weekly_allowance_pct"))
    pct = int(float(pct_raw)) if pct_raw is not None else int(config.get("quotas.weekly_allowance_pct", 90))
    db_path_str = str(config.get("database.path", ""))
    data_dir = Path(db_path_str).parent if db_path_str and db_path_str != ":memory:" else None
    file_stop = bool(data_dir and (data_dir / "stop_requested").exists())
    stop_req = file_stop or (run_async(store.get_setting("daemon.stop_requested")) == "true")

    daemon_running = False
    if data_dir and not stop_req:
        pid_file = data_dir / "fano_daemon.pid"
        hb_file = data_dir / "heartbeat.json"
        if pid_file.exists() and pid_file.read_text().strip().isdigit():
            try:
                os.kill(int(pid_file.read_text().strip()), 0)
                if hb_file.exists():
                    hb = json.loads(hb_file.read_text(encoding="utf-8"))
                    daemon_running = (time.time() - float(hb.get("timestamp", 0.0))) <= float(config.get("daemon.max_heartbeat_age_seconds", 900))
            except (OSError, ValueError):
                daemon_running = False

    eng_msg = "Paused" if stop_req else ("Running" if daemon_running else "Idle (Daemon not started)")
    data = {
        "modules": {
            "control": {"healthy": True, "message": "Control panel running"},
            "explorer": {"healthy": not stop_req, "message": eng_msg},
            "documenter": {"healthy": not stop_req, "message": eng_msg},
            "researcher": {"healthy": not stop_req, "message": eng_msg},
        },
        "daemon_running": daemon_running,
        "weekly_allowance_pct": pct,
        "stop_requested": stop_req,
    }
    return ok(data)


@bp.route("/project-allocations", methods=["GET", "PUT", "POST"])
def project_allocations():
    """Read or update owner-only resource allocation percentages across active & paused projects."""
    store = get_store()
    all_projects = [
        p for p in run_async(store.list_projects())
        if p.status in (ProjectStatus.ACTIVE, ProjectStatus.PAUSED)
    ]

    if request.method in ("PUT", "POST"):
        denied = _require_project_owner()
        if denied:
            return denied
        body = request.get_json(silent=True) or {}
        raw_map = body.get("allocations")
        if not isinstance(raw_map, dict) or not raw_map:
            return err("allocations object {project_id: percent} is required", "VALIDATION_ERROR")
        cleaned: dict[str, float] = {}
        for pid, val in raw_map.items():
            try:
                fval = max(0.0, float(val))
            except (TypeError, ValueError):
                return err(f"Invalid allocation for {pid}", "VALIDATION_ERROR")
            cleaned[str(pid)] = round(fval, 2)
        if sum(cleaned.values()) <= 0.0:
            return err("At least one project must have an allocation > 0%", "VALIDATION_ERROR")
        run_async(store.set_setting("quotas.project_allocations", json.dumps(cleaned)))
        run_async(store.set_setting("daemon.project_credits", "{}"))
        publish_event("system.project_allocations.updated", {"allocations": cleaned})

    raw_saved = run_async(store.get_setting("quotas.project_allocations"))
    saved_map: dict[str, float] = {}
    if raw_saved:
        try:
            saved_map = {str(k): max(0.0, float(v)) for k, v in json.loads(raw_saved).items()}
        except (ValueError, AttributeError):
            saved_map = {}

    raw_cycles = run_async(store.get_setting("daemon.project_cycle_counts"))
    cycle_counts: dict[str, int] = json.loads(raw_cycles) if raw_cycles else {}

    weights: dict[str, float] = {}
    active_weights: dict[str, float] = {}
    for p in all_projects:
        w_val = saved_map.get(p.id, 100.0 if p.id == "fano-mathematics" else 25.0)
        weights[p.id] = w_val
        active_weights[p.id] = w_val if p.status == ProjectStatus.ACTIVE else 0.0
    total_active_w = sum(active_weights.values()) or 1.0

    allowed = get_allowed_projects()
    owner_view = is_current_user_owner()
    rows = []
    for p in all_projects:
        if not owner_view and "*" not in allowed and p.id not in allowed:
            continue
        eff_share = round((active_weights[p.id] / total_active_w) * 100.0, 1) if p.status == ProjectStatus.ACTIVE else 0.0
        rows.append({
            "project_id": p.id,
            "name": p.name,
            "status": p.status.value,
            "weight": round(weights[p.id], 2),
            "share_pct": eff_share,
            "cycles_completed": int(cycle_counts.get(p.id, 0)),
        })
    return ok({"projects": rows, "is_owner": owner_view})


@bp.route("/allowance", methods=["GET", "PUT", "POST"])
def allowance():
    """Read or update live weekly_allowance_pct (owner-only on PUT/POST)."""
    store = get_store()
    config = get_config()
    if request.method in ("PUT", "POST"):
        denied = _require_project_owner()
        if denied:
            return denied
        body = request.get_json(silent=True) or {}
        if "weekly_allowance_pct" not in body:
            return err("weekly_allowance_pct is required", "VALIDATION_ERROR")
        try:
            pct = int(body["weekly_allowance_pct"])
        except (TypeError, ValueError):
            return err("weekly_allowance_pct must be an integer 0..99", "VALIDATION_ERROR")
        if pct < 0 or pct > 99:
            return err("weekly_allowance_pct must be between 0 and 99", "VALIDATION_ERROR")
        run_async(store.set_setting("quotas.weekly_allowance_pct", str(pct)))
        publish_event("system.allowance.updated", {"weekly_allowance_pct": pct})

    pct_raw = run_async(store.get_setting("quotas.weekly_allowance_pct"))
    cur = int(float(pct_raw)) if pct_raw is not None else int(config.get("quotas.weekly_allowance_pct", 90))
    days = int(config.get("quotas.silence_days", 8))
    return ok({
        "weekly_allowance_pct": cur,
        "silence_days": days,
        "daily_runway_pct": round(cur / max(1, days), 2),
    })


@bp.route("/daemon", methods=["POST"])
def daemon_control():
    """Owner-only pause/resume switch for continuous background Silence Mode."""
    denied = _require_project_owner()
    if denied:
        return denied
    body = request.get_json(silent=True) or {}
    action = str(body.get("action", "")).lower()
    if action not in ("start", "resume", "pause", "stop"):
        return err("action must be start, resume, pause, or stop", "VALIDATION_ERROR")

    store = get_store()
    config = get_config()
    stop_val = "false" if action in ("start", "resume") else "true"
    run_async(store.set_setting("daemon.stop_requested", stop_val))
    db_path_str = str(config.get("database.path", ""))
    if db_path_str and db_path_str != ":memory:":
        stop_file = Path(db_path_str).parent / "stop_requested"
        if stop_val == "true":
            stop_file.parent.mkdir(parents=True, exist_ok=True)
            stop_file.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
        elif stop_file.exists():
            stop_file.unlink()
    if "weekly_allowance_pct" in body:
        pct = max(0, min(99, int(body["weekly_allowance_pct"])))
        run_async(store.set_setting("quotas.weekly_allowance_pct", str(pct)))
    publish_event(f"system.daemon.{action}", {"stop_requested": stop_val == "true"})
    return ok({"action": action, "stop_requested": stop_val == "true"})


@bp.route("/preflight", methods=["GET"])
def preflight():
    """Return 'Safe to Leave' preflight checklist for 8-day unattended Silence Mode."""
    store = get_store()
    config = get_config()
    projects = run_async(store.list_projects(status=ProjectStatus.ACTIVE))
    project = projects[0] if projects else None
    seeds = run_async(store.list_seeds(project.id)) if project else []

    fts5_ok = False
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        fts5_ok = True
    except sqlite3.OperationalError:
        fts5_ok = False
    finally:
        con.close()

    cli_accounts = config.get("llm.cli_accounts", [])
    avail_clis = [a["account_id"] for a in cli_accounts if Path(a.get("binary", "")).is_file()]
    pct_raw = run_async(store.get_setting("quotas.weekly_allowance_pct"))
    pct = int(float(pct_raw)) if pct_raw is not None else int(config.get("quotas.weekly_allowance_pct", 90))

    checks = [
        {"name": "North-Star Sankalpa & Active Project", "ok": bool(project and project.goal.strip()), "detail": project.name if project else "Missing"},
        {"name": "Seed Garden Populated", "ok": len(seeds) >= 3, "detail": f"{len(seeds)} seeds ready"},
        {"name": "SQLite WAL + FTS5 Search", "ok": fts5_ok, "detail": "FTS5 enabled" if fts5_ok else "Unavailable"},
        {"name": "Bubblewrap Verifier Sandbox", "ok": bool(shutil.which("bwrap")), "detail": shutil.which("bwrap") or "Not found"},
        {"name": "Subscription CLI Pools", "ok": len(avail_clis) >= 2 or not cli_accounts, "detail": ", ".join(avail_clis) or "Configured"},
        {"name": "Weekly Allowance Pacing Guard", "ok": 1 <= pct <= 95, "detail": f"{pct}% weekly ceiling"},
    ]
    return ok({"ready": all(c["ok"] for c in checks), "checks": checks})


@bp.route("/metrics", methods=["GET"])
def metrics():
    name = request.args.get("name")
    if not name:
        return err("name query parameter is required", "VALIDATION_ERROR")

    store = get_store()
    rows = run_async(store.query_metrics(name))
    return ok(rows)


@bp.route("/events", methods=["GET"])
def events():
    store = get_store()
    topic = request.args.get("topic")
    project_id = (request.args.get("project_id") or "").strip()
    if project_id:
        denied = check_project_access(project_id)
        if denied:
            return denied

    rows = run_async(store.list_events(topic=topic))
    if project_id:
        rows = [
            e for e in rows
            if isinstance(e.payload, dict) and e.payload.get("project_id") == project_id
        ]
    elif not is_current_user_owner():
        allowed = get_allowed_projects()
        if "*" not in allowed:
            rows = [
                e for e in rows
                if isinstance(e.payload, dict) and e.payload.get("project_id") in allowed
            ]

    rows_newest = list(reversed(rows))
    total = len(rows_newest)
    offset = max(0, request.args.get("offset", 0, type=int))
    limit = max(1, min(request.args.get("limit", 25, type=int), 200))
    page = paginate(rows_newest, offset, limit)
    return ok_list([serialize(e) for e in page], total, offset, limit)


@bp.route("/diagnostics", methods=["GET"])
def diagnostics():
    """Owner-only operational telemetry & post-deployment RCA summary."""
    denied = _require_project_owner()
    if denied:
        return denied
    config = get_config()
    ldir_cfg = current_app.config.get("LOG_DIR")
    if ldir_cfg:
        log_dir = Path(ldir_cfg)
    else:
        db_p = str(config.get("database.path", ""))
        log_dir = (Path(db_p).resolve().parent.parent / "logs") if (db_p and db_p != ":memory:") else Path("logs")
    return ok(summarize_operational_logs(log_dir))
