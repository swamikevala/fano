"""Control Panel Server v2 — Flask app translating HTTP to events and state reads.

This module provides the application factory. The control panel contains
NO business logic; it translates HTTP requests to EventBus events and
StateStore reads to JSON envelopes.
"""

from __future__ import annotations

import logging as _logging
import os
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

from flask import Flask, g, jsonify, request
from shared.logging import append_jsonl_bounded, configure_file_logging, current_git_sha, get_logger

if TYPE_CHECKING:
    from shared.config import Config
    from shared.models import EventBusInterface, StateStoreInterface


# Suppress noisy warnings on Windows
warnings.filterwarnings("ignore", category=ResourceWarning, message="unclosed transport")
if sys.platform == "win32":
    def _quiet_unraisablehook(unraisable):
        if unraisable.exc_type is ValueError and "closed pipe" in str(unraisable.exc_value):
            return
        sys.__unraisablehook__(unraisable)
    sys.unraisablehook = _quiet_unraisablehook


logger = get_logger("control", "server")


class _StatusLogFilter(_logging.Filter):
    _NOISY = ["/api/status", "/health"]

    def filter(self, record: _logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(ep in msg for ep in self._NOISY)


_logging.getLogger("werkzeug").addFilter(_StatusLogFilter())


# ── Application factory ─────────────────────────────────────


def create_app(
    store: StateStoreInterface,
    event_bus: EventBusInterface,
    config: Config,
) -> Flask:
    """Create Flask app with all v2 blueprints registered.

    Args:
        store: Initialised StateStore (already connected).
        event_bus: EventBus instance for publishing user actions.
        config: Validated Config object.

    Returns:
        Configured Flask application.
    """
    app = Flask(__name__)

    # Secret key for session cookies (auto-generate & persist cryptographic secret in DB if placeholder)
    import secrets
    from control.async_utils import run_async
    secret = config.get("auth.secret_key", "") if hasattr(config, "get") else ""
    if not secret or secret == "change-me-in-production":
        try:
            saved_secret = run_async(store.get_setting("auth.session_secret_key"))
            if not saved_secret:
                saved_secret = secrets.token_hex(32)
                run_async(store.set_setting("auth.session_secret_key", saved_secret))
            secret = saved_secret
        except Exception:
            secret = secrets.token_hex(32)
    app.secret_key = secret
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    # Stash dependencies where blueprints can reach them
    app.config["state_store"] = store
    app.config["event_bus"] = event_bus
    app.config["app_config"] = config

    # Configure structured operational & HTTP request logging when backed by an on-disk DB (or explicit LOG_DIR)
    db_path_cfg = str(config.get("database.path", "")) if hasattr(config, "get") else ""
    log_dir: Path | None = None
    if app.config.get("LOG_DIR"):
        log_dir = Path(app.config["LOG_DIR"])
    elif db_path_cfg and db_path_cfg != ":memory:":
        log_dir = Path(db_path_cfg).resolve().parent.parent / "logs"
    if log_dir is not None:
        app.config["LOG_DIR"] = str(log_dir)
        configure_file_logging(log_dir, service="ui")

    # Register MathOverflow-grade MathJax + Markdown Jinja2 filters
    from control.math_render import math_truncate, render_math_inline, render_math_markdown
    app.jinja_env.filters["math_md"] = render_math_markdown
    app.jinja_env.filters["math_inline"] = render_math_inline
    app.jinja_env.filters["math_truncate"] = math_truncate

    # Import blueprints here (after module fully loads) to avoid circular deps
    from control.blueprints import (
        annotations_bp,
        auth_bp,
        document_bp,
        feedback_bp,
        insights_bp,
        projects_bp,
        research_bp,
        seeds_bp,
        settings_bp,
        status_bp,
        ui_bp,
    )

    # Register auth blueprint first
    app.register_blueprint(auth_bp)

    # Register v2 API blueprints
    app.register_blueprint(projects_bp)
    app.register_blueprint(seeds_bp)
    app.register_blueprint(insights_bp)
    app.register_blueprint(document_bp)
    app.register_blueprint(annotations_bp)
    app.register_blueprint(feedback_bp)
    app.register_blueprint(research_bp)
    app.register_blueprint(settings_bp)
    app.register_blueprint(status_bp)

    # Register UI page routes
    app.register_blueprint(ui_bp)

    # Auth + request-timing middleware
    @app.before_request
    def enforce_auth():
        g._req_started_at = time.perf_counter()
        skip_prefixes = ("/login", "/static")
        if any(request.path.startswith(p) for p in skip_prefixes):
            return None
        from control.blueprints.helpers import require_auth
        return require_auth()

    @app.after_request
    def record_http_telemetry(response):
        ldir = app.config.get("LOG_DIR")
        if ldir and not request.path.startswith("/static"):
            started = getattr(g, "_req_started_at", None)
            dur_ms = round((time.perf_counter() - started) * 1000.0, 2) if started else 0.0
            resp_bytes = response.calculate_content_length() or 0
            slow = dur_ms >= 500.0
            oversized = resp_bytes >= 250_000
            rec = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "git_sha": current_git_sha(),
                "method": request.method,
                "path": request.path,
                "query": request.query_string.decode("utf-8", errors="replace")[:240],
                "status": response.status_code,
                "duration_ms": dur_ms,
                "response_bytes": resp_bytes,
                "slow_warning": slow,
                "oversized_warning": oversized,
            }
            err_tb = getattr(g, "_unhandled_traceback", None)
            if err_tb:
                rec["traceback"] = err_tb
            append_jsonl_bounded(Path(ldir) / "http_requests.jsonl", rec)
            if slow or oversized or response.status_code >= 500:
                logger.warning(
                    "control.http.anomaly",
                    path=request.path,
                    status=response.status_code,
                    duration_ms=dur_ms,
                    response_bytes=resp_bytes,
                )
        return response

    # Global error handler for unhandled exceptions
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"ok": False, "error": "Resource not found", "code": "NOT_FOUND"}), 404

    @app.errorhandler(500)
    def internal_error(e):
        tb = traceback.format_exc()[-4000:]
        g._unhandled_traceback = tb
        logger.error("control.http.internal_error", path=request.path, error=str(e), traceback=tb)
        return jsonify({"ok": False, "error": "Internal server error", "code": "INTERNAL_ERROR"}), 500

    return app
