"""Unit tests for Fano v3 5-screen Web UI (/sankalpa, /morning, /map, /steer, /docs) & owner-only scheduling."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from control.server import create_app
from shared.config import Config
from shared.events import EventBus
from shared.models import (
    EvaluationCriterion,
    Project,
    ProjectStatus,
    ResearchDomain,
    Section,
    SectionStatus,
    Seed,
    SeedStatus,
    SeedType,
    User,
)
from shared.store import StateStore


@pytest.fixture
def ui_env(tmp_path: Path):
    import asyncio

    db_path = tmp_path / "ui_v3.db"
    store = StateStore(db_path)
    asyncio.run(store.connect())
    now = datetime.now(timezone.utc)

    owner = User(id="u-owner", username="dev", display_name="Swami", created_at=now)
    collab = User(id="u-collab", username="collaborator", display_name="Collaborator", created_at=now)
    asyncio.run(store.create_user(owner))
    asyncio.run(store.create_user(collab))

    # Shared project (owner_id=None so collaborators can view & plant seeds, while status.py restricts allowance/daemon to 'dev'/'swami')
    proj = Project(
        id="fano-mathematics",
        owner_id=None,
        name="Beyond Accountancy Zero",
        goal="Re-axiomatize mathematics around structured zero.",
        context="Balanced Cube & Recognition",
        evaluation_criteria=[EvaluationCriterion("rigor", "Soundness", 1.0)],
        exploration_guidance="Explore.",
        document_guidance="Companion Guide.",
        seed_modification_enabled=True,
        seed_modification_require_approval=False,
        research_domains=[ResearchDomain("foundations", ["Fano"], ["paper"])],
        status=ProjectStatus.ACTIVE,
        created_at=now,
        updated_at=now,
    )
    asyncio.run(store.create_project(proj))
    asyncio.run(store.create_seed(Seed(
        id="seed-1", project_id=proj.id, text="Three roles generate 7 active states.",
        type=SeedType.AXIOM, priority=10, tags=["fano"], confidence=None,
        source="test", notes=None, status=SeedStatus.ACTIVE, parent_seed_id=None,
        modification_reason=None, exploration_count=0, created_at=now, updated_at=now,
    )))
    asyncio.run(store.create_section(Section(
        id="sec-1", project_id=proj.id, title="When Zero Remembers Its Turn",
        content="Imagine two runners on a circular track.\n---PROOF_ROOM---\nTheorem 1.1 formal proof.",
        status=SectionStatus.STABLE, order_index=1, establishes=["structured_zero"],
        requires=[], source_insight_id=None, review_count=1, last_reviewed_at=now,
        created_at=now, updated_at=now,
    )))

    import os
    os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
    cfg = Config.from_dict({
        "llm": {"api_key_env": "OPENROUTER_API_KEY", "models": {"claude": "c"}},
        "consensus": {"backends": ["claude"]},
        "quotas": {"weekly_allowance_pct": 90, "silence_days": 8, "daily_budget_usd": 10.0, "per_module_weights": {"explorer": 50}},
        "auth": {"dev_mode": True, "secret_key": "test-secret"},
    })
    bus = EventBus(store=store)
    app = create_app(store=store, event_bus=bus, config=cfg)
    app.testing = True
    yield app, store, owner, collab
    asyncio.run(store.close())


def test_five_screens_render_with_visible_docs_link_and_graph_apis(ui_env) -> None:
    app, _store, owner, _collab = ui_env
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_id"] = owner.id

    for route, marker in (
        ("/sankalpa", "Set the Sankalpa"),
        ("/morning", "Show me why (Proof Room"),
        ("/wiki", "Living Research Wiki"),
        ("/map", "The Living KnowledgeGraph"),
        ("/steer", "You Misunderstood Me"),
        ("/docs", "Getting Started Guide"),
    ):
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"
        html = resp.get_data(as_text=True)
        assert marker in html
        assert 'href="/docs"' in html  # Visible Guide & Docs link on every screen!
        assert "mathjax@3/es5/tex-chtml.js" in html  # MathOverflow-style MathJax 3 loaded everywhere!

    from control.math_render import math_truncate, render_math_markdown
    rendered = str(render_math_markdown("For $0 < x < y$, verify $N_{\\text{bal}}(2m) = r_2(m)\\,r_6(m)$."))
    assert "N_{\\text{bal}}(2m) = r_2(m)\\,r_6(m)" in rendered
    assert "0 &lt; x &lt; y" in rendered
    assert "<em>" not in rendered
    trunc = math_truncate("Prefix text before formula $\\Phi_n(Q,R) = X^n + Y^n + Z^n$ and trailing words", 35)
    assert trunc.count("$") in (0, 2)

    # Graph, ablation, touchstone, and preflight endpoints
    g_resp = client.get("/api/research/graph?project_id=fano-mathematics")
    assert g_resp.status_code == 200
    g_data = g_resp.get_json()["data"]
    assert len(g_data["nodes"]) >= 2

    ab_resp = client.get("/api/research/ablation/seed:seed-1?project_id=fano-mathematics")
    assert ab_resp.status_code == 200
    assert "ablation" in ab_resp.get_json()["data"]

    ts_resp = client.get("/api/research/touchstones?project_id=fano-mathematics")
    assert ts_resp.status_code == 200
    assert len(ts_resp.get_json()["data"]["rungs"]) == 3

    pf_resp = client.get("/api/status/preflight")
    assert pf_resp.status_code == 200
    assert len(pf_resp.get_json()["data"]["checks"]) >= 5


def test_owner_vs_collaborator_allowance_and_scheduling_permissions(ui_env) -> None:
    app, _store, owner, collab = ui_env
    client = app.test_client()

    # Owner CAN update weekly_allowance_pct and daemon scheduling
    with client.session_transaction() as sess:
        sess["user_id"] = owner.id
    r_own = client.put("/api/status/allowance", json={"weekly_allowance_pct": 20})
    assert r_own.status_code == 200
    assert r_own.get_json()["data"]["weekly_allowance_pct"] == 20

    # Collaborator CANNOT update weekly_allowance_pct or daemon scheduling (403 FORBIDDEN),
    # yet CAN plant research seeds and send steering signals!
    with client.session_transaction() as sess:
        sess["user_id"] = collab.id
    r_forbid_allow = client.put("/api/status/allowance", json={"weekly_allowance_pct": 95})
    assert r_forbid_allow.status_code == 403

    r_forbid_daemon = client.post("/api/status/daemon", json={"action": "pause"})
    assert r_forbid_daemon.status_code == 403

    r_collab_seed = client.post("/api/seeds", json={
        "project_id": "fano-mathematics",
        "text": "Collaborator conjecture on Fano incidence.",
        "type": "conjecture",
        "priority": 7,
    })
    assert r_collab_seed.status_code == 201

    r_collab_steer = client.post("/api/research/steer", json={
        "project_id": "fano-mathematics",
        "target_id": "seed-1",
        "action": "deepen",
    })
    assert r_collab_steer.status_code == 200
    assert r_collab_steer.get_json()["data"]["applied_id"] == "seed-1"

    # Misunderstood action creates a priority-10 corrected child seed and retires the old seed in SQLite
    r_mis = client.post("/api/research/steer", json={
        "project_id": "fano-mathematics",
        "target_id": "seed-1",
        "action": "misunderstood",
        "note": "Clarified relational carry seed without external clock.",
    })
    assert r_mis.status_code == 200
    child_id = r_mis.get_json()["data"]["applied_id"]
    assert child_id is not None and child_id != "seed-1"

    # Rest action retires the child seed directly in SQLite
    r_rest = client.post("/api/research/steer", json={
        "project_id": "fano-mathematics",
        "target_id": child_id,
        "action": "rest",
    })
    assert r_rest.status_code == 200
    assert r_rest.get_json()["data"]["applied_id"] == child_id
