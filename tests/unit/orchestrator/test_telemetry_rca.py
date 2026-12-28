"""Unit tests for structured telemetry logging, HTTP anomaly tracking, and watchdog RCA dossiers."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from control.server import create_app
from orchestrator.src.cli import check_watchdog, select_next_project_weighted
from shared.config import Config
from shared.events import EventBus
from shared.logging import summarize_operational_logs
from shared.models import EvaluationCriterion, Project, ProjectStatus, User
from shared.store import StateStore


def _minimal_cfg(db_path: Path) -> Config:
    from orchestrator.src.cli import _load_config
    repo_root = Path(__file__).resolve().parents[3]
    cfg, _, _ = _load_config(repo_root, str(db_path))
    return cfg


def test_watchdog_writes_rca_incident_bundle_on_service_down(tmp_path: Path) -> None:
    root = tmp_path
    (root / "data").mkdir(parents=True)
    (root / "logs" / "daemon.log").parent.mkdir(parents=True)
    (root / "logs" / "daemon.log").write_text("Traceback: ImportError: broken deployment\n", encoding="utf-8")

    cfg = _minimal_cfg(root / "data" / "research.db")
    spawned: list[list[str]] = []
    rec = check_watchdog(
        root,
        cfg,
        auto_restart=True,
        spawner=lambda cmd: spawned.append(cmd) or 4321,
        ui_checker=lambda _url: False,
    )
    assert rec["restarted_daemon"] is True
    assert rec["restarted_ui"] is True

    rca_path = root / "logs" / "incidents_rca.jsonl"
    assert rca_path.exists()
    incidents = [json.loads(ln) for ln in rca_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(incidents) == 1
    inc = incidents[0]
    assert inc["incident_type"] == "watchdog_service_down_or_degraded"
    assert any("daemon_pid_not_alive" in r for r in inc["reasons"])
    assert any("ui_unreachable_or_5xx" in r for r in inc["reasons"])
    assert "ImportError: broken deployment" in "\n".join(inc["daemon_log_tail"])
    assert inc["recovery_action"]["restarted_daemon"] is True
    assert inc["recovery_action"]["restarted_ui"] is True


def test_http_telemetry_and_diagnostics_endpoint(tmp_path: Path) -> None:
    loop = asyncio.new_event_loop()
    db_path = tmp_path / "data" / "research.db"
    db_path.parent.mkdir(parents=True)
    log_dir = tmp_path / "logs"

    store = StateStore(db_path)
    loop.run_until_complete(store.connect())
    now = datetime.now(timezone.utc)
    owner = User(id="u-owner", username="swami", display_name="Swami", created_at=now)
    loop.run_until_complete(store.create_user(owner))
    proj = Project(
        id="p1",
        owner_id=owner.id,
        name="P1",
        goal="Goal",
        context="",
        evaluation_criteria=[EvaluationCriterion("rigor", "Soundness", 1.0)],
        exploration_guidance="",
        document_guidance="",
        seed_modification_enabled=True,
        seed_modification_require_approval=False,
        research_domains=[],
        status=ProjectStatus.ACTIVE,
        created_at=now,
        updated_at=now,
    )
    loop.run_until_complete(store.create_project(proj))

    cfg = _minimal_cfg(db_path)
    app = create_app(store=store, event_bus=EventBus(store=store), config=cfg)
    app.config["LOG_DIR"] = str(log_dir)

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_id"] = owner.id

    resp = client.get("/api/status")
    assert resp.status_code == 200

    diag_resp = client.get("/api/status/diagnostics")
    assert diag_resp.status_code == 200
    diag = diag_resp.get_json()["data"]
    assert diag["http"]["sampled_requests"] >= 1
    assert diag["healthy"] is True

    summary = summarize_operational_logs(log_dir)
    assert summary["http"]["sampled_requests"] >= 2
    loop.run_until_complete(store.close())
    loop.close()


def test_multi_project_weighted_scheduler_and_scoped_collaborator(tmp_path: Path) -> None:
    loop = asyncio.new_event_loop()
    db_path = tmp_path / "data" / "research.db"
    db_path.parent.mkdir(parents=True)
    store = StateStore(db_path)
    loop.run_until_complete(store.connect())
    now = datetime.now(timezone.utc)

    owner = User(id="u-swami", username="swami", display_name="Swami", created_at=now)
    sravanth = User(id="u-sravanth", username="sravanth", display_name="Sravanth", created_at=now)
    loop.run_until_complete(store.create_user(owner))
    loop.run_until_complete(store.create_user(sravanth))

    for pid, name in [("fano-mathematics", "Fano Math"), ("black-holes-research", "Black Holes")]:
        loop.run_until_complete(store.create_project(Project(
            id=pid,
            owner_id=None,
            name=name,
            goal=f"Goal for {name}",
            context="",
            evaluation_criteria=[EvaluationCriterion("rigor", "Soundness", 1.0)],
            exploration_guidance="",
            document_guidance="",
            seed_modification_enabled=True,
            seed_modification_require_approval=False,
            research_domains=[],
            status=ProjectStatus.ACTIVE,
            created_at=now,
            updated_at=now,
        )))

    loop.run_until_complete(store.set_setting(
        "quotas.project_allocations",
        json.dumps({"fano-mathematics": 80, "black-holes-research": 20}),
    ))

    picks = []
    for _ in range(5):
        chosen, _ = loop.run_until_complete(select_next_project_weighted(store))
        assert chosen is not None
        picks.append(chosen.id)
    assert picks.count("fano-mathematics") == 4
    assert picks.count("black-holes-research") == 1

    cfg = _minimal_cfg(db_path)
    app = create_app(store=store, event_bus=EventBus(store=store), config=cfg)

    collab_client = app.test_client()
    with collab_client.session_transaction() as sess:
        sess["user_id"] = sravanth.id
        sess["user_role"] = "collaborator"
        sess["allowed_projects"] = ["black-holes-research"]

    projs_resp = collab_client.get("/api/projects")
    assert [p["id"] for p in projs_resp.get_json()["data"]] == ["black-holes-research"]
    assert collab_client.get("/api/projects/fano-mathematics").status_code == 403
    assert collab_client.put("/api/status/project-allocations", json={"allocations": {"black-holes-research": 100}}).status_code == 403

    owner_client = app.test_client()
    with owner_client.session_transaction() as sess:
        sess["user_id"] = owner.id
        sess["user_role"] = "owner"
    assert owner_client.put(
        "/api/status/project-allocations",
        json={"allocations": {"fano-mathematics": 75, "black-holes-research": 25}},
    ).status_code == 200

    # Strict cross-project isolation: live.current_activity & /api/status/events never leak across projects
    loop.run_until_complete(store.set_setting(
        "live.current_activity.black-holes-research",
        json.dumps({"project_id": "black-holes-research", "label": "BH Review", "detail": "Bekenstein-Hawking entropy"}),
    ))
    fano_act = owner_client.get("/api/research/activity?project_id=fano-mathematics").get_json()["data"]
    assert fano_act["current_activity"] is None
    assert "Hawking" not in json.dumps(fano_act)

    bh_act = owner_client.get("/api/research/activity?project_id=black-holes-research").get_json()["data"]
    assert bh_act["current_activity"]["detail"] == "Bekenstein-Hawking entropy"

    loop.run_until_complete(store.close())
    loop.close()
