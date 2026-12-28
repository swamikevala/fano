"""Minimal structured logging helper for v2 modules.

Provides a logger that accepts arbitrary keyword arguments as
structured context (e.g. ``log.info("event", key=value)``).
Extra kwargs are stored in the LogRecord's ``extra`` dict.
"""

from __future__ import annotations

import json
import logging as _logging
import os
import subprocess
import traceback
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any


_RESERVED = set(vars(_logging.LogRecord("", 0, "", 0, "", (), None))) | {
    "message", "asctime", "structured_data",
}
_CONFIGURED_SERVICES: set[tuple[str, str]] = set()
_CACHED_GIT_SHA: str | None = None


def current_git_sha(root: Path | None = None) -> str:
    """Return short git commit SHA for correlating logs & RCA incidents with deployments."""
    global _CACHED_GIT_SHA
    if _CACHED_GIT_SHA and root is None:
        return _CACHED_GIT_SHA
    cwd = str(root or Path(__file__).resolve().parents[1])
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if root is None:
            _CACHED_GIT_SHA = out
        return out or "unknown"
    except Exception:
        return "unknown"


def recent_git_commits(root: Path, count: int = 5) -> list[str]:
    """Return the last N git commit one-liners for post-deployment crash RCA."""
    try:
        out = subprocess.check_output(
            ["git", "log", f"-n{count}", "--oneline"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except Exception:
        return []


class _JSONLFormatter(_logging.Formatter):
    def __init__(self, service: str, git_sha: str) -> None:
        super().__init__()
        self._service = service
        self._git_sha = git_sha

    def format(self, record: _logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "service": self._service,
            "git_sha": self._git_sha,
            "pid": record.process,
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        sdata = getattr(record, "structured_data", None)
        if isinstance(sdata, dict) and sdata:
            payload["data"] = {k: (v if isinstance(v, (str, int, float, bool, type(None), list, dict)) else str(v)) for k, v in sdata.items()}
        if record.exc_info:
            payload["traceback"] = "".join(traceback.format_exception(*record.exc_info))[-4000:]
        return json.dumps(payload, ensure_ascii=False)


def configure_file_logging(log_dir: Path, service: str, root: Path | None = None) -> None:
    """Attach rotating JSONL telemetry and human-readable log handlers idempotently."""
    log_dir.mkdir(parents=True, exist_ok=True)
    key = (str(log_dir.resolve()), service)
    if key in _CONFIGURED_SERVICES:
        return
    _CONFIGURED_SERVICES.add(key)

    sha = current_git_sha(root)
    root_logger = _logging.getLogger()
    if root_logger.level == _logging.NOTSET or root_logger.level > _logging.INFO:
        root_logger.setLevel(_logging.INFO)

    jsonl_handler = RotatingFileHandler(
        log_dir / "app_telemetry.jsonl",
        maxBytes=15 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    jsonl_handler.setLevel(_logging.INFO)
    jsonl_handler.setFormatter(_JSONLFormatter(service=service, git_sha=sha))
    root_logger.addHandler(jsonl_handler)

    text_handler = RotatingFileHandler(
        log_dir / f"{service}_structured.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    text_handler.setLevel(_logging.INFO)
    text_handler.setFormatter(
        _logging.Formatter(f"%(asctime)s [{service}:{sha}] %(levelname)s %(name)s: %(message)s")
    )
    root_logger.addHandler(text_handler)


def append_jsonl_bounded(path: Path, record: dict[str, Any], max_bytes: int = 15 * 1024 * 1024) -> None:
    """Append one JSONL record with lightweight size-based rotation (.1 backup)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists() and path.stat().st_size >= max_bytes:
            backup = path.with_suffix(path.suffix + ".1")
            os.replace(path, backup)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _tail_lines(path: Path, n: int = 40) -> list[str]:
    if not path.exists():
        return []
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def _tail_jsonl(path: Path, n: int = 100) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in _tail_lines(path, n):
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except ValueError:
            continue
    return out


def capture_rca_incident(
    log_dir: Path,
    root: Path,
    *,
    incident_type: str,
    reasons: list[str],
    recovery_action: dict[str, Any],
    heartbeat: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture a full Root-Cause Analysis (RCA) snapshot when watchdog or daemon detects a fault."""
    http_recent = _tail_jsonl(log_dir / "http_requests.jsonl", 120)
    http_anomalies = [
        r for r in http_recent
        if int(r.get("status", 200)) >= 500 or r.get("slow_warning") or r.get("oversized_warning")
    ][-15:]
    telemetry_recent = _tail_jsonl(log_dir / "app_telemetry.jsonl", 200)
    app_errors = [
        r for r in telemetry_recent
        if r.get("level") in ("WARNING", "ERROR", "CRITICAL")
    ][-20:]

    incident: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "incident_type": incident_type,
        "reasons": reasons,
        "git_sha": current_git_sha(root),
        "recent_commits": recent_git_commits(root, 5),
        "recovery_action": recovery_action,
        "heartbeat_snapshot": heartbeat,
        "http_anomalies": http_anomalies,
        "app_errors": app_errors,
        "daemon_log_tail": _tail_lines(log_dir / "daemon.log", 40),
        "ui_spawn_log_tail": _tail_lines(log_dir / "watchdog_spawn.log", 40),
    }
    if extra:
        incident.update(extra)
    append_jsonl_bounded(log_dir / "incidents_rca.jsonl", incident)
    return incident


def summarize_operational_logs(log_dir: Path, root: Path | None = None) -> dict[str, Any]:
    """Summarize HTTP latency/payload health, app warnings/errors, and watchdog RCA incidents."""
    http_rows = _tail_jsonl(log_dir / "http_requests.jsonl", 400)
    http_5xx = [r for r in http_rows if int(r.get("status", 200)) >= 500]
    slow_reqs = [r for r in http_rows if r.get("slow_warning")]
    oversized_reqs = [r for r in http_rows if r.get("oversized_warning")]

    tel_rows = _tail_jsonl(log_dir / "app_telemetry.jsonl", 400)
    tel_errors = [r for r in tel_rows if r.get("level") in ("ERROR", "CRITICAL")]
    tel_warnings = [r for r in tel_rows if r.get("level") == "WARNING"]

    incidents = _tail_jsonl(log_dir / "incidents_rca.jsonl", 25)
    watchdogs = _tail_jsonl(log_dir / "watchdog.log", 25)

    avg_ms = round(sum(float(r.get("duration_ms", 0.0)) for r in http_rows) / len(http_rows), 2) if http_rows else 0.0
    max_bytes = max((int(r.get("response_bytes", 0)) for r in http_rows), default=0)

    return {
        "git_sha": current_git_sha(root),
        "log_dir": str(log_dir),
        "healthy": len(http_5xx) == 0 and len(tel_errors) == 0,
        "http": {
            "sampled_requests": len(http_rows),
            "avg_duration_ms": avg_ms,
            "max_response_bytes": max_bytes,
            "error_5xx_count": len(http_5xx),
            "slow_request_count": len(slow_reqs),
            "oversized_response_count": len(oversized_reqs),
            "recent_5xx": http_5xx[-5:],
            "recent_slow": slow_reqs[-5:],
            "recent_oversized": oversized_reqs[-5:],
        },
        "telemetry": {
            "sampled_events": len(tel_rows),
            "error_count": len(tel_errors),
            "warning_count": len(tel_warnings),
            "recent_errors": tel_errors[-8:],
        },
        "incidents_rca": {
            "total_recent": len(incidents),
            "latest": incidents[-5:],
        },
        "watchdog_recent": watchdogs[-5:],
    }


class _StructuredLogger(_logging.Logger):
    """Logger subclass that accepts structured keyword arguments."""

    def _log(
        self,
        level: int,
        msg: object,
        args: tuple,  # type: ignore[override]
        exc_info: object = None,
        stack_info: bool = False,
        stacklevel: int = 1,
        extra: dict | None = None,
        **kwargs: object,
    ) -> None:
        if kwargs:
            extra = dict(extra or {})
            extra["structured_data"] = dict(kwargs)
            for key, value in kwargs.items():
                while key in _RESERVED or key in extra:
                    key = f"ctx_{key}"
                extra[key] = value
        super()._log(
            level, msg, args,
            exc_info=exc_info,
            stack_info=stack_info,
            stacklevel=stacklevel,
            extra=extra,
        )


_logging.setLoggerClass(_StructuredLogger)


def get_logger(component: str, module: str) -> _StructuredLogger:
    """Return a structured logger namespaced as ``component.module``."""
    return _logging.getLogger(f"{component}.{module}")  # type: ignore[return-value]
