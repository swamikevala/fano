"""App Feedback blueprint — allows owners and collaborators to submit product/UI/math suggestions."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from flask import Blueprint, g, request, session

from control.async_utils import run_async
from shared.models import generate_id

from .helpers import err, get_allowed_projects, get_store, is_current_user_owner, ok, publish_event, require_owner_access

bp = Blueprint("feedback_v3", __name__, url_prefix="/api/feedback")

FEEDBACK_SETTING_KEY = "app.feedback_items"
VALID_CATEGORIES = ("ui_ux", "research_direction", "math_exposition", "feature_idea", "bug_report")
VALID_STATUSES = ("open", "planned", "implemented", "archived")


def load_feedback_items(store) -> list[dict]:
    raw = run_async(store.get_setting(FEEDBACK_SETTING_KEY))
    if not raw:
        return []
    try:
        items = json.loads(raw)
        return items if isinstance(items, list) else []
    except ValueError:
        return []


def save_feedback_items(store, items: list[dict]) -> None:
    run_async(store.set_setting(FEEDBACK_SETTING_KEY, json.dumps(items, ensure_ascii=False)))


@bp.route("", methods=["GET"])
def list_feedback():
    store = get_store()
    status_filter = (request.args.get("status") or "").strip().lower()
    project_filter = (request.args.get("project_id") or "").strip()
    items = load_feedback_items(store)
    if not is_current_user_owner():
        allowed = get_allowed_projects()
        uname = g.user.username if getattr(g, "user", None) else ""
        if "*" not in allowed:
            items = [
                it for it in items
                if it.get("project_id") in allowed or it.get("author_username") == uname
            ]
    if project_filter:
        items = [it for it in items if not it.get("project_id") or it.get("project_id") == project_filter]
    if status_filter and status_filter != "all":
        items = [it for it in items if it.get("status") == status_filter]
    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return ok(items)


@bp.route("", methods=["POST"])
def create_feedback():
    body = request.get_json(silent=True) or {}
    content = str(body.get("content") or "").strip()
    if not content:
        return err("Feedback content is required", "VALIDATION_ERROR")
    if len(content) > 8000:
        return err("Feedback content must be <= 8000 characters", "VALIDATION_ERROR")

    category = str(body.get("category") or "feature_idea").strip().lower()
    if category not in VALID_CATEGORIES:
        category = "feature_idea"
    page_context = str(body.get("page_context") or "").strip()[:240]

    user = getattr(g, "user", None)
    author = user.display_name if user else "Guest"
    author_username = user.username if user else "guest"
    role = "owner" if is_current_user_owner() else "collaborator"
    now = datetime.now(timezone.utc).isoformat()

    proj_id = str(body.get("project_id") or session.get("active_project_id") or "").strip()
    item = {
        "id": generate_id(),
        "project_id": proj_id,
        "author": author,
        "author_username": author_username,
        "role": role,
        "category": category,
        "page_context": page_context,
        "content": content,
        "status": "open",
        "dev_note": "",
        "created_at": now,
        "updated_at": now,
    }
    store = get_store()
    items = load_feedback_items(store)
    items.append(item)
    save_feedback_items(store, items)

    publish_event("user.app_feedback.created", {
        "feedback_id": item["id"],
        "author": author_username,
        "category": category,
        "page_context": page_context,
    })
    return ok(item, status=201)


@bp.route("/<feedback_id>", methods=["PUT"])
def update_feedback(feedback_id: str):
    denied = require_owner_access()
    if denied:
        return denied
    body = request.get_json(silent=True) or {}
    store = get_store()
    items = load_feedback_items(store)
    target = next((it for it in items if it.get("id") == feedback_id), None)
    if target is None:
        return err("Feedback item not found", "NOT_FOUND", 404)

    new_status = str(body.get("status") or target["status"]).strip().lower()
    if new_status not in VALID_STATUSES:
        return err(f"Invalid status: {new_status}", "VALIDATION_ERROR")
    target["status"] = new_status
    if "dev_note" in body:
        target["dev_note"] = str(body.get("dev_note") or "").strip()[:2000]
    target["updated_at"] = datetime.now(timezone.utc).isoformat()
    save_feedback_items(store, items)
    return ok(target)


@bp.route("/<feedback_id>", methods=["DELETE"])
def delete_feedback(feedback_id: str):
    store = get_store()
    items = load_feedback_items(store)
    target = next((it for it in items if it.get("id") == feedback_id), None)
    if target is None:
        return err("Feedback item not found", "NOT_FOUND", 404)

    user = getattr(g, "user", None)
    uname = user.username if user else ""
    if not is_current_user_owner() and target.get("author_username") != uname:
        return err("You can only delete feedback items you submitted", "FORBIDDEN", 403)

    kept = [it for it in items if it.get("id") != feedback_id]
    save_feedback_items(store, kept)
    return ok({"deleted": True, "id": feedback_id})
