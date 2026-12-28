"""Shared helpers for v2 control panel blueprints.

Provides access to dependencies (store, bus, config) and standard
JSON envelope formatting.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from flask import current_app, g, jsonify, redirect, request, session, url_for

from control.async_utils import run_async
from shared.models import Event, generate_id


# ── Dependency access ────────────────────────────────────────


def get_store():
    """Return the StateStore from the current Flask app."""
    return current_app.config["state_store"]


def get_bus():
    """Return the EventBus from the current Flask app."""
    return current_app.config["event_bus"]


def get_config():
    """Return the Config from the current Flask app."""
    return current_app.config["app_config"]


# ── JSON envelope helpers ────────────────────────────────────


def ok(data: Any, status: int = 200, **extra) -> tuple:
    """Return a success envelope: {"ok": true, "data": ...}."""
    body: dict[str, Any] = {"ok": True, "data": data}
    body.update(extra)
    return jsonify(body), status


def ok_list(items: list[Any], total: int, offset: int, limit: int) -> tuple:
    """Return a paginated list envelope."""
    return jsonify({
        "ok": True,
        "data": items,
        "total": total,
        "offset": offset,
        "limit": limit,
    }), 200


def err(message: str, code: str, status: int = 400) -> tuple:
    """Return an error envelope: {"ok": false, "error": ..., "code": ...}."""
    return jsonify({"ok": False, "error": message, "code": code}), status


# ── Pagination ───────────────────────────────────────────────


def get_pagination() -> tuple[int, int]:
    """Extract offset and limit from query string (defaults: 0, 20)."""
    offset = request.args.get("offset", 0, type=int)
    limit = request.args.get("limit", 20, type=int)
    return offset, limit


def paginate(items: list, offset: int, limit: int) -> list:
    """Slice a list according to offset/limit."""
    return items[offset: offset + limit]


# ── Serialization ────────────────────────────────────────────


def _serialize_value(v: Any) -> Any:
    """Recursively convert dataclass-unfriendly types to JSON-safe values."""
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: _serialize_value(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_serialize_value(item) for item in v]
    if hasattr(v, "value"):  # Enum
        return v.value
    return v


def serialize(obj: Any) -> dict:
    """Convert a frozen dataclass to a JSON-safe dict."""
    raw = asdict(obj)
    return {k: _serialize_value(v) for k, v in raw.items()}


# ── Event publishing ─────────────────────────────────────────


def publish_event(topic: str, payload: dict, source: str = "control") -> None:
    """Publish an event through the EventBus (sync wrapper)."""
    bus = get_bus()
    event = Event(
        topic=topic,
        timestamp=datetime.now(timezone.utc),
        source=source,
        payload=payload,
        correlation_id=generate_id(),
    )
    run_async(bus.publish(event))


# ── Auth helpers ──────────────────────────────────────────────


def get_current_user():
    """Load the current user from session, caching in g.user."""
    if hasattr(g, "user"):
        return g.user
    user_id = session.get("user_id")
    if not user_id:
        g.user = None
        return None
    store = get_store()
    g.user = run_async(store.get_user(user_id))
    return g.user


def require_auth():
    """Check auth; return a response tuple if unauthorized, or None if OK."""
    user = get_current_user()
    if user is not None:
        return None
    if request.path.startswith("/api/"):
        return err("Authentication required", "UNAUTHORIZED", 401)
    return redirect(url_for("auth.login_page"))


def is_current_user_owner(project=None) -> bool:
    """Return True if the logged-in user has owner privileges (not a collaborator guest)."""
    user = get_current_user()
    if user is None:
        return False
    role = session.get("user_role")
    if role == "collaborator":
        return False
    if role == "owner":
        return True
    if user.username in ("dev", "swami", "admin"):
        return True
    if project is not None and getattr(project, "owner_id", None) is not None:
        return project.owner_id == user.id
    return False


def require_owner_access(project=None):
    """Return a 403 error response if the current user is a collaborator rather than owner."""
    if get_current_user() is None:
        return err("Authentication required", "UNAUTHORIZED", 401)
    if not is_current_user_owner(project):
        return err("Owner permission required for this action", "FORBIDDEN", 403)
    return None


def get_allowed_projects() -> list[str]:
    """Return list of project IDs the current session may access, or ['*'] for unrestricted/owner."""
    if is_current_user_owner():
        return ["*"]
    allowed = session.get("allowed_projects")
    if isinstance(allowed, list) and allowed:
        return [str(x) for x in allowed if x]
    return ["*"]


def check_project_access(project_id: str):
    """Verify the current user owns (or is granted collaborator access to) project."""
    store = get_store()
    project = run_async(store.get_project(project_id))
    if project is None:
        return err("Project not found", "NOT_FOUND", 404)
    if is_current_user_owner(project):
        return None
    allowed = get_allowed_projects()
    if "*" not in allowed and project_id not in allowed:
        return err("Access denied for this project", "FORBIDDEN", 403)
    if project.owner_id is not None and project.owner_id != g.user.id:
        return err("Access denied", "FORBIDDEN", 403)
    return None
