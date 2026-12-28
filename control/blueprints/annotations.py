"""Annotations blueprint — CRUD for annotations (v2 API)."""

from __future__ import annotations

from datetime import datetime, timezone

from flask import Blueprint, request

from control.async_utils import run_async
from shared.errors import StoreError
from shared.models import (
    Annotation,
    AnnotationStatus,
    AnnotationType,
    generate_id,
)

from .helpers import (
    check_project_access,
    err,
    get_store,
    ok,
    publish_event,
    serialize,
)

bp = Blueprint("annotations_v2", __name__, url_prefix="/api")


@bp.route("/annotations", methods=["GET"])
def list_annotations():
    project_id = request.args.get("project_id")
    if not project_id:
        return err("project_id query parameter is required", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    store = get_store()
    status_filter = request.args.get("status")
    ans = None
    if status_filter:
        try:
            ans = AnnotationStatus(status_filter)
        except ValueError:
            return err(f"Invalid status: {status_filter}", "VALIDATION_ERROR")

    annotations = run_async(store.list_annotations(project_id, status=ans))
    return ok([serialize(a) for a in annotations])


@bp.route("/annotations/<annotation_id>", methods=["GET"])
def get_annotation(annotation_id: str):
    store = get_store()
    annotation = run_async(store.get_annotation(annotation_id))
    if annotation is None:
        return err("Annotation not found", "NOT_FOUND", 404)
    denied = check_project_access(annotation.project_id)
    if denied:
        return denied
    return ok(serialize(annotation))


@bp.route("/annotations", methods=["POST"])
def create_annotation():
    raw_body = request.get_json(silent=True)
    if raw_body is None:
        body = {}
    elif not isinstance(raw_body, dict):
        return err("Request body must be a JSON object", "VALIDATION_ERROR")
    else:
        body = raw_body

    project_id = body.get("project_id")
    if not isinstance(project_id, str) or not project_id.strip():
        return err("project_id is required", "VALIDATION_ERROR")
    denied = check_project_access(project_id)
    if denied:
        return denied

    content = body.get("content", "")
    if not isinstance(content, str):
        return err("content must be a string", "VALIDATION_ERROR")

    type_str = body.get("type", "comment")
    if not isinstance(type_str, str):
        return err(f"Invalid annotation type: {type_str}", "VALIDATION_ERROR")
    try:
        ann_type = AnnotationType(type_str)
    except ValueError:
        return err(f"Invalid annotation type: {type_str}", "VALIDATION_ERROR")

    store = get_store()
    section_id = body.get("section_id")
    if section_id is not None:
        if not isinstance(section_id, str) or not section_id.strip():
            return err("section_id must be a non-empty string or null", "VALIDATION_ERROR")
        section = run_async(store.get_section(section_id))
        if section is None or section.project_id != project_id or not section.id.strip():
            return err("Section does not belong to project", "VALIDATION_ERROR")

    now = datetime.now(timezone.utc)
    annotation = Annotation(
        id=generate_id(),
        project_id=project_id,
        type=ann_type,
        section_id=section_id,
        content=content,
        status=AnnotationStatus.OPEN,
        attempt_count=0,
        last_attempted_at=None,
        created_at=now,
        resolved_at=None,
    )
    try:
        run_async(store.create_annotation(annotation))
    except StoreError:
        return err("Section does not belong to project", "VALIDATION_ERROR")

    publish_event("user.annotation.created", {
        "annotation_id": annotation.id,
        "project_id": project_id,
        "type": type_str,
    })

    return ok(serialize(annotation), status=201)


@bp.route("/annotations/<annotation_id>", methods=["DELETE"])
def delete_annotation(annotation_id: str):
    store = get_store()
    annotation = run_async(store.get_annotation(annotation_id))
    if annotation is None:
        return err("Annotation not found", "NOT_FOUND", 404)
    denied = check_project_access(annotation.project_id)
    if denied:
        return denied

    try:
        run_async(store.delete_annotation(annotation_id))
    except StoreError as exc:
        return err(str(exc), "NOT_FOUND", 404)

    publish_event("user.annotation.deleted", {
        "annotation_id": annotation_id,
        "project_id": annotation.project_id,
    })
    return ok({"deleted": True, "id": annotation_id})
