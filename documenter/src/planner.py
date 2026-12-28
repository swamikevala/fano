"""Planner — decides what work to do each documenter cycle.

Priority order:
    1. Open annotations (type=comment)
    2. Attested insights not yet incorporated
    3. Sections needing review
    4. Suggestions (type=suggestion)

Tracks actual LLM call ratio vs target (default 70% new / 30% review).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from shared.models import (
    AnnotationStatus,
    AnnotationType,
    Insight,
    InsightStatus,
    Section,
    SectionStatus,
    WorkItem,
)
from shared.verification import is_insight_verified_for_current_statement, statement_digest

if TYPE_CHECKING:
    from shared.config import Config
    from shared.models import StateStoreInterface

# Priority levels (higher = do first)
PRIORITY_ANNOTATION = 100
PRIORITY_INSIGHT = 50
PRIORITY_REVIEW = 20
PRIORITY_SUGGESTION = 10


def needs_review(section: Section) -> bool:
    return section.status != SectionStatus.STABLE or (
        section.last_reviewed_at is not None and section.updated_at > section.last_reviewed_at
    )


class Planner:
    """Plans documenter work cycles with ratio-aware allocation."""

    def __init__(self, store: StateStoreInterface, config: Config) -> None:
        self._store = store
        self._config = config
        self._new_calls: int = 0
        self._review_calls: int = 0
        self.new_invocations = 0
        self.review_invocations = 0
        self.completed_reviews = 0
        self._digest_required: set[str] = set()

    def passes_attestation_gate(self, insight: Insight, payload: dict | None = None) -> bool:
        """A digest-bearing event must not fall through to legacy polling."""
        if payload is not None and "statement_digest" in payload:
            self._digest_required.add(insight.id)
            if statement_digest(insight.text) != payload["statement_digest"]:
                return False
        if (insight.id in self._digest_required
                or isinstance(insight.review_record, dict) and "verification" in insight.review_record
                or self._config.get("documenter.require_verified_attestation", False) is True):
            return is_insight_verified_for_current_statement(insight)
        return True

    @property
    def llm_invocations(self) -> int:
        return self.new_invocations + self.review_invocations

    def record_invocation(self, category: str) -> None:
        if category == "new":
            self.new_invocations += 1
        else:
            self.review_invocations += 1

    def _target_new_ratio(self) -> float:
        ratio = self._config.get("documenter.work_allocation.new_ratio", None)
        if ratio is not None:
            return ratio
        return self._config.get("documenter.work_allocation.new_material_percent", 70) / 100.0

    def _current_new_ratio(self) -> float:
        total = self.llm_invocations
        if total == 0:
            return self._target_new_ratio()
        return self.new_invocations / total

    def record_call(self, category: str) -> None:
        """Legacy work-item notifications, separate from actual client invocations."""
        if category == "new":
            self._new_calls += 1
        else:
            self._review_calls += 1

    async def plan_cycle(self, project_id: str) -> list[WorkItem]:
        """Plan the next work cycle. Returns ordered list of WorkItems."""
        items: list[WorkItem] = []

        # 1. Open comment annotations (highest priority)
        open_annotations = await self._store.list_annotations(
            project_id, status=AnnotationStatus.OPEN,
        )
        for ann in open_annotations:
            if ann.type == AnnotationType.COMMENT:
                items.append(WorkItem(
                    type="annotation", entity_id=ann.id,
                    priority=PRIORITY_ANNOTATION,
                ))

        # 2. Attested insights (and optionally consensus-accepted INTERESTING syntheses) not yet incorporated
        attested = await self._store.list_insights(
            project_id, status=InsightStatus.ATTESTED,
        )
        for ins in attested:
            if not self.passes_attestation_gate(ins):
                continue
            items.append(WorkItem(
                type="insight", entity_id=ins.id,
                priority=PRIORITY_INSIGHT,
            ))
        if self._config.get("documenter.incorporate_consensus_interesting", False) is True:
            interesting = await self._store.list_insights(
                project_id, status=InsightStatus.INTERESTING,
            )
            for ins in interesting:
                if ins.incorporated_at is None and ins.incorporated_in_section is None:
                    items.append(WorkItem(
                        type="insight", entity_id=ins.id,
                        priority=PRIORITY_INSIGHT - 5,
                    ))

        # 3. Sections needing review
        sections = await self._store.list_sections(project_id)
        protected = {a.section_id for a in open_annotations if a.type == AnnotationType.PROTECTED}
        for sec in sections:
            if sec.id in protected or not needs_review(sec):
                continue
            items.append(WorkItem(
                type="review", entity_id=sec.id,
                priority=PRIORITY_REVIEW,
            ))

        # 4. Suggestion annotations
        for ann in open_annotations:
            if ann.type == AnnotationType.SUGGESTION:
                items.append(WorkItem(
                    type="suggestion", entity_id=ann.id,
                    priority=PRIORITY_SUGGESTION,
                ))

        # Rebalance: if drifting >10% from target, boost underrepresented
        target = self._target_new_ratio()
        current = self._current_new_ratio()
        if current > target + 0.1:
            # Too much new — boost review priorities
            items = [
                WorkItem(i.type, i.entity_id,
                         i.priority + 30 if i.type == "review" else i.priority)
                for i in items
            ]
        elif current < target - 0.1:
            # Too much review — boost insight priorities
            items = [
                WorkItem(i.type, i.entity_id,
                         i.priority + 30 if i.type == "insight" else i.priority)
                for i in items
            ]

        # Sort by priority descending
        items.sort(key=lambda w: w.priority, reverse=True)
        return items
