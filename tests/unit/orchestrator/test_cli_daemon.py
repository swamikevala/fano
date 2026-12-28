"""Offline unit tests for `fano` CLI, cron watchdog, TouchstoneLadder, and 3-model reflection."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from orchestrator.src.cli import (
    acquire_daemon_lock,
    build_cron_line,
    check_watchdog,
    main as fano_main,
    run_reflection,
    _load_config,
)
from orchestrator.src.touchstone import (
    HELD_OUT_ZERO_SUM_TRIADS,
    TouchstoneLadder,
    evaluate_held_out_triad_probe,
    verify_balanced_gaussian_representation_counts,
    verify_triadic_discriminant_cubic_law,
    verify_triadic_fermat_carry_prime_depth,
)
from shared.models import LLMResponse, TokenUsage
from shared.store import StateStore


def _setup_temp_root(tmp_path: Path) -> tuple[Path, Path]:
    repo_src = Path(__file__).resolve().parents[3]
    root = tmp_path / "fano_root"
    (root / "projects").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)
    (root / "config.yaml").write_text((repo_src / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (root / "projects" / "fano-mathematics.yaml").write_text(
        (repo_src / "projects" / "fano-mathematics.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    if (repo_src / "docs" / "EDGE_CASE_BACKLOG.md").exists():
        (root / "docs" / "EDGE_CASE_BACKLOG.md").write_text(
            (repo_src / "docs" / "EDGE_CASE_BACKLOG.md").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    db_path = root / "data" / "research.db"
    return root, db_path


def test_cli_bootstrap_goal_seed_allowance_touchstone_and_render(tmp_path: Path, capsys) -> None:
    root, db_path = _setup_temp_root(tmp_path)

    assert fano_main(["--root", str(root), "--db", str(db_path), "bootstrap"]) == 0
    boot = json.loads(capsys.readouterr().out)
    assert boot["project_id"] == "fano-mathematics"
    assert boot["added_bootstrap_seeds"] >= 3

    assert fano_main(["--root", str(root), "--db", str(db_path), "goal", "set", "Re-axiomatize zero via relational carry."]) == 0
    g_out = json.loads(capsys.readouterr().out)
    assert "relational carry" in g_out["goal"]

    # Re-running bootstrap (e.g. on UI launch) MUST NOT overwrite the owner's saved Sankalpa goal!
    assert fano_main(["--root", str(root), "--db", str(db_path), "bootstrap"]) == 0
    capsys.readouterr()
    assert fano_main(["--root", str(root), "--db", str(db_path), "goal", "show"]) == 0
    assert "relational carry" in json.loads(capsys.readouterr().out)["goal"]

    assert fano_main(["--root", str(root), "--db", str(db_path), "seed", "add", "Test triadic Witt carry.", "--type", "conjecture", "--priority", "10", "--tags", "triad,carry"]) == 0
    capsys.readouterr()

    assert fano_main(["--root", str(root), "--db", str(db_path), "seed", "list"]) == 0
    seeds = json.loads(capsys.readouterr().out)
    assert any("Test triadic Witt carry." in s["text"] for s in seeds)

    assert fano_main(["--root", str(root), "--db", str(db_path), "allowance", "set", "90"]) == 0
    a90 = json.loads(capsys.readouterr().out)
    assert a90["weekly_allowance_pct"] == 90

    assert fano_main(["--root", str(root), "--db", str(db_path), "allowance", "set", "20"]) == 0
    a20 = json.loads(capsys.readouterr().out)
    assert a20["weekly_allowance_pct"] == 20

    assert fano_main(["--root", str(root), "--db", str(db_path), "touchstone", "run"]) == 0
    ts = json.loads(capsys.readouterr().out)
    assert ts["overall_horizon_score"] > 0.0
    assert len(ts["rungs"]) == 3
    assert ts["rungs"][0]["passed_checks"] == 3

    assert fano_main(["--root", str(root), "--db", str(db_path), "render"]) == 0
    rend = json.loads(capsys.readouterr().out)
    assert Path(rend["rendered_to"]).is_file()


def test_harvest_private_brief_and_nonblocking_daemon_lock(tmp_path: Path, capsys) -> None:
    root, db_path = _setup_temp_root(tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "PRIVATE_BRIEF.md").write_text(
        "# Private Addition-Multiplication Note\n\n"
        "Structured zero-sum carries preserve prime depth across Witt lifts.\n",
        encoding="utf-8",
    )

    assert fano_main(["--root", str(root), "--db", str(db_path), "harvest", str(corpus), "--include-private"]) == 0
    hout = json.loads(capsys.readouterr().out)
    assert hout.get("private_brief_loaded") is True

    # Nonblocking daemon lock refuses a second concurrent holder cleanly
    lock_file = root / "data" / "fano_daemon.lock"
    fh = acquire_daemon_lock(lock_file)
    try:
        with pytest.raises(BlockingIOError):
            acquire_daemon_lock(lock_file)
    finally:
        fh.close()


def test_watchdog_restarts_stale_daemon_and_respects_owner_stop(tmp_path: Path) -> None:
    root, db_path = _setup_temp_root(tmp_path)
    config, _, _ = _load_config(root, str(db_path))
    data_dir = db_path.parent
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stale heartbeat + dead PID -> watchdog restarts daemon & UI
    (data_dir / "heartbeat.json").write_text(json.dumps({"timestamp": 100.0}), encoding="utf-8")
    spawned: list[list[str]] = []
    rep = check_watchdog(
        root, config, auto_restart=True,
        spawner=lambda cmd: spawned.append(cmd) or 4242,
        ui_checker=lambda _url: False,
        now_ts=2000.0,
    )
    assert rep["restarted_daemon"] is True
    assert rep["restarted_ui"] is True
    assert len(spawned) == 2

    # 2. Durable owner stop switch -> watchdog NEVER restarts!
    (data_dir / "stop_requested").write_text("paused\n", encoding="utf-8")
    spawned.clear()
    rep_paused = check_watchdog(
        root, config, auto_restart=True,
        spawner=lambda cmd: spawned.append(cmd) or 4242,
        ui_checker=lambda _url: False,
        now_ts=2000.0,
    )
    assert rep_paused["status"] == "paused_by_owner"
    assert rep_paused["restarted_daemon"] is False
    assert spawned == []

    cron_line = build_cron_line(root, db_path)
    assert "*/5 * * * *" in cron_line and "watchdog check --auto-restart" in cron_line


def test_touchstone_ladder_and_autonomous_reflection_with_db_backup(tmp_path: Path) -> None:
    import asyncio

    ok1, _ = verify_triadic_fermat_carry_prime_depth()
    ok2, _ = verify_triadic_discriminant_cubic_law()
    ok3, _ = verify_balanced_gaussian_representation_counts()
    assert ok1 and ok2 and ok3

    # Exact quadratic norm invariant X^2 + X*Y + Y^2 passes >=10.0 surprise-bit gate; constant 1 scores 0 bits
    hits0, _, bits0, gate0 = evaluate_held_out_triad_probe(lambda _x, _y, _z: 1, expressions_tried=10)
    assert hits0 == 0 and bits0 == 0.0 and gate0 is False

    hits_all, total_tr, bits_all, gate_all = evaluate_held_out_triad_probe(
        lambda x, y, _z: x * x + x * y + y * y,
        expressions_tried=4,
    )
    assert hits_all == total_tr and bits_all >= 10.0 and gate_all is True

    root, db_path = _setup_temp_root(tmp_path)
    assert fano_main(["--root", str(root), "--db", str(db_path), "bootstrap"]) == 0
    config, _, _ = _load_config(root, str(db_path))

    class _FakeLLM:
        async def send(self, backend: str, prompt: str, **kw):
            return LLMResponse(
                success=True,
                text=f"[{backend}] Companion clarity strong; prioritize EDGE-001 next.",
                backend=backend,
                model=f"{backend}-test",
                token_usage=TokenUsage(10, 10, 20, 0.0),
                error=None,
            )

    async def _run_checks() -> None:
        store = StateStore(db_path)
        await store.connect()
        try:
            ladder = TouchstoneLadder(store)
            ts_rep = await ladder.evaluate("fano-mathematics")
            assert ts_rep.overall_horizon_score > 0.0

            refl = await run_reflection(store, config, root, llm_client=_FakeLLM(), auto_deploy=True)
            assert Path(refl["report_path"]).is_file()
            assert refl["db_backup"] is not None and Path(refl["db_backup"]).is_file()
            assert refl["open_backlog_count"] >= 1
        finally:
            await store.close()

    asyncio.run(_run_checks())
