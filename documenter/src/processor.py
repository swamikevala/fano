"""Processor — incorporates insights and addresses annotations.

Insight preparation precedes a short transaction for the resulting writes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from llm.src.consensus.parsing import parse_review_response
from shared.errors import LLMError, StoreError
from shared.logging import get_logger
from shared.models import (
    AnnotationStatus, AnnotationType, Concept, ConsensusTaskInterface, InsightStatus,
    Section, SectionStatus, Verdict, generate_id,
)
from documenter.src.annotations import AnnotationHandler, _is_nonblank_str
from documenter.src.context import canonicalize
from documenter.src.prompts import (
    DEDUP_CHECK, DRAFT_SECTION, EVALUATE_DRAFT, EVALUATE_REVISION, REVISE_SECTION,
)

if TYPE_CHECKING:
    from shared.config import Config
    from shared.models import (
        Annotation, ConsensusEngineInterface, EvaluationCriterion, EventBusInterface,
        Insight, LLMClientInterface, ParsedResponse, Project, RoundResult, StateStoreInterface,
    )
    from documenter.src.context import ContextBuilder

logger = get_logger("documenter", "processor")


@dataclass(frozen=True)
class _Draft:
    text: str
    prerequisites: list[str]
    concepts: list[str]


class _EditorialReviewTask(ConsensusTaskInterface):
    def __init__(self, project: Project, template: str, **fields: str) -> None:
        self._criteria = list(project.evaluation_criteria)
        criteria = "\n".join(
            f"- {c.name} (weight {c.weight}): {c.description}" for c in self._criteria
        )
        self._prompt = template.format(goal=project.goal, criteria=criteria, **fields)

    def get_prompt(self, round_num: int, prior_rounds: list[RoundResult], backend: str) -> str:
        prior = "\n".join(
            f"{response.backend}: {response.reasoning}"
            for previous in prior_rounds for response in previous.responses
            if response.reasoning
        )
        if prior:
            return f"{self._prompt}\nPrevious reviewer reasoning:\n{prior}"
        return self._prompt

    def parse_response(self, text: str) -> ParsedResponse:
        return parse_review_response(text, [c.name for c in self._criteria])

    def get_evaluation_criteria(self) -> list[EvaluationCriterion]:
        return list(self._criteria)


class DraftReviewTask(_EditorialReviewTask):
    def __init__(self, project: Project, insight: Insight, proposal: str) -> None:
        super().__init__(project, EVALUATE_DRAFT, source=insight.text, proposal=proposal)


class RevisionReviewTask(_EditorialReviewTask):
    def __init__(self, project: Project, section: Section, annotation: Annotation, proposal: str) -> None:
        super().__init__(
            project, EVALUATE_REVISION, title=section.title, original=section.content,
            source=annotation.content, proposal=proposal,
        )


class Processor:
    """Processes work items: incorporates insights, addresses annotations."""

    def __init__(
        self, store: StateStoreInterface, llm_client: LLMClientInterface,
        consensus: ConsensusEngineInterface, event_bus: EventBusInterface,
        context_builder: ContextBuilder, config: Config,
    ) -> None:
        self._store = store
        self._llm = llm_client
        self._consensus = consensus
        self._event_bus = event_bus
        self._ctx = context_builder
        self._config = config

    def _max_disputes(self) -> int:
        return self._config.get("documenter.max_disputes_before_shelve", 3)

    def _max_ann_attempts(self) -> int:
        return self._config.get("documenter.max_annotation_attempts",
               self._config.get("documenter.max_comment_attempts", 3))

    async def _eligible_snapshot(self, insight: Insight, project: Project) -> Insight | None:
        current = await self._store.get_insight(insight.id)
        if (current is None or current.project_id != project.id
                or current.status != InsightStatus.ATTESTED
                or current.incorporated_at is not None
                or current.incorporated_in_section is not None
                or current != insight):
            return None
        return current

    async def incorporate_insight(self, insight: Insight, project: Project) -> None:
        """Prepare without write ownership, then apply only to the same snapshot."""
        snapshot = await self._eligible_snapshot(insight, project)
        if snapshot is None:
            return
        try:
            outcome = await self._prepare_incorporation(snapshot, project)
        except LLMError as exc:
            if not exc.is_transient:
                raise
            outcome = {
                "transient_failure_count": snapshot.transient_failure_count + 1,
                "status": InsightStatus.TRANSIENT_FAILURE,
            }

        async with self._store.transaction():
            if await self._eligible_snapshot(snapshot, project) is None:
                return
            if isinstance(outcome, _Draft):
                await self._save_draft(snapshot, project, outcome)
            else:
                await self._store.update_insight(snapshot.id, **outcome)

    async def _prepare_incorporation(self, insight: Insight, project: Project) -> _Draft | dict[str, object]:
        context = await self._ctx.build_for_insight(insight, project)
        sections = await self._store.list_sections(project.id)
        sec_text = "\n".join(f"### {s.title}\n{s.content}" for s in sections) or "(none)"

        # 1. DEDUP
        dedup_resp = await self._llm.send_structured(
            "claude", DEDUP_CHECK.format(insight_text=insight.text, sections_text=sec_text), schema={},
        )
        data = _parse_json(dedup_resp.text)
        if data.get("is_duplicate", False):
            return {"status": InsightStatus.INCORPORATED}

        # 2. DRAFT
        draft_resp = await self._llm.send(
            "claude", DRAFT_SECTION.format(
                goal=project.goal, insight_text=insight.text, context=context,
            ),
        )

        # 3. EVALUATE
        task = DraftReviewTask(project, insight, draft_resp.text)
        result = await self._consensus.run(task=task, backends=None)
        if result.verdict != Verdict.ACCEPT:
            new_d = insight.dispute_count + 1
            status = InsightStatus.SHELVED if new_d >= self._max_disputes() else InsightStatus.DISPUTED
            return {"dispute_count": new_d, "status": status}
        return _Draft(draft_resp.text, data.get("prerequisites", []), data.get("concepts", []))

    async def _save_draft(self, insight: Insight, project: Project, draft: _Draft) -> None:
        prereqs = draft.prerequisites
        for name in prereqs:
            canon = canonicalize(name)
            if not await self._store.get_concept(canon, project.id):
                await self._store.create_concept(Concept(
                    name=name, canonical_name=canon,
                    established_in_section=None, project_id=project.id, domain=None,
                ))

        sections = await self._store.list_sections(project.id)
        sid, now = generate_id(), datetime.now(timezone.utc)
        concepts = draft.concepts
        title = draft.text.split("\n")[0].strip("# ").strip() or "New Section"
        section = Section(
            id=sid, project_id=project.id, title=title, content=draft.text,
            status=SectionStatus.PROVISIONAL, order_index=len(sections),
            establishes=[canonicalize(c) for c in concepts],
            requires=[canonicalize(p) for p in prereqs],
            source_insight_id=insight.id, review_count=0,
            last_reviewed_at=None, created_at=now, updated_at=now,
        )
        await self._store.create_section(section)
        for c in concepts:
            canon = canonicalize(c)
            if not await self._store.get_concept(canon, project.id):
                await self._store.create_concept(Concept(
                    name=c, canonical_name=canon, established_in_section=sid,
                    project_id=project.id, domain=None,
                ))
        await self._store.update_insight(
            insight.id, status=InsightStatus.INCORPORATED,
            incorporated_at=now, incorporated_in_section=sid,
        )

    def _validate_annotation_inputs(self, annotation: Annotation, project: Project) -> None:
        if (not _is_nonblank_str(project.id)
                or not _is_nonblank_str(annotation.id)
                or not _is_nonblank_str(annotation.project_id)
                or annotation.project_id != project.id):
            raise StoreError("Annotation and project require matching nonblank identifiers")
        if annotation.section_id is not None and not _is_nonblank_str(annotation.section_id):
            raise StoreError("Annotation section_id must be None or a nonblank string")

    async def _check_annotation_snapshot_in_tx(
        self,
        annotation: Annotation,
        project: Project,
        expected_section: Section | None = None,
    ) -> tuple[Section | None, set[str]]:
        persisted_ann = await self._store.get_annotation(annotation.id)
        if (persisted_ann is None
                or persisted_ann != annotation
                or persisted_ann.project_id != project.id):
            raise StoreError("Annotation missing or modified")
        if annotation.section_id is None:
            return None, set()
        section = await self._store.get_section(annotation.section_id)
        if (section is None
                or not _is_nonblank_str(section.id)
                or section.project_id != project.id):
            raise StoreError("Annotation target section missing or belongs to another project")
        if expected_section is not None and section != expected_section:
            raise StoreError("Annotation target section modified")
        protected = await AnnotationHandler(self._store, self._event_bus).get_protected_sections(project.id)
        return section, protected

    async def address_annotation(self, annotation: Annotation, project: Project) -> None:
        """Address a user annotation with pre-delegation and commit snapshot revalidation."""
        self._validate_annotation_inputs(annotation, project)

        async with self._store.transaction():
            section, protected = await self._check_annotation_snapshot_in_tx(annotation, project)

        if annotation.type == AnnotationType.PROTECTED:
            return
        if section is None or annotation.section_id in protected:
            return

        context = await self._ctx.build_for_annotation(annotation, project)

        async with self._store.transaction():
            _, protected = await self._check_annotation_snapshot_in_tx(
                annotation, project, expected_section=section,
            )
        if section.id in protected:
            return

        revision_resp = await self._llm.send("claude", REVISE_SECTION.format(
            goal=project.goal, section_title=section.title,
            section_content=section.content,
            annotation_content=annotation.content, context=context,
        ))

        async with self._store.transaction():
            _, protected = await self._check_annotation_snapshot_in_tx(
                annotation, project, expected_section=section,
            )
        if section.id in protected:
            return

        task = RevisionReviewTask(project, section, annotation, revision_resp.text)
        result = await self._consensus.run(task=task, backends=None)
        now = datetime.now(timezone.utc)

        async with self._store.transaction():
            _, latest_protected = await self._check_annotation_snapshot_in_tx(
                annotation, project, expected_section=section,
            )
            if section.id in latest_protected:
                return
            if result.verdict == Verdict.ACCEPT:
                await self._store.update_section(section.id, content=revision_resp.text)
                await self._store.update_annotation(
                    annotation.id, status=AnnotationStatus.RESOLVED,
                    resolved_at=now, attempt_count=annotation.attempt_count + 1,
                    last_attempted_at=now,
                )
            else:
                new_att = annotation.attempt_count + 1
                status = (AnnotationStatus.NEEDS_HUMAN_REVIEW if new_att >= self._max_ann_attempts()
                          else AnnotationStatus.ATTEMPTED)
                await self._store.update_annotation(
                    annotation.id, status=status, attempt_count=new_att, last_attempted_at=now,
                )


def _parse_json(text: str) -> dict:
    """Parse JSON from LLM response, handling markdown code fences."""
    text = text.strip()
    if text.startswith("```"):
        lines = [l for l in text.split("\n") if not l.strip().startswith("```")]
        text = "\n".join(lines)
    defaults = {"is_duplicate": False, "prerequisites": [], "concepts": []}
    try:
        result = json.loads(text)
        return {**defaults, **result}
    except json.JSONDecodeError:
        return defaults
