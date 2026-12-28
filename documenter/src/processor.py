"""Processor — incorporates insights and addresses annotations.

Insight preparation precedes a short transaction for the resulting writes.
"""
from __future__ import annotations

import json
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from llm.src.consensus.engine import ConsensusEngine
from llm.src.consensus.parsing import parse_review_response
from shared.errors import LLMError, StoreError
from shared.logging import get_logger
from shared.models import (
    AnnotationStatus, AnnotationType, Concept, ConsensusTaskInterface, InsightStatus,
    Section, SectionStatus, Verdict, generate_id,
)
from documenter.src.annotations import AnnotationHandler, _is_nonblank_str
from documenter.src.context import canonicalize
from documenter.src.planner import Planner, needs_review
from documenter.src.prompts import (
    BLIND_READER, CLARIFY_GUIDE, DEDUP_CHECK, DRAFT_SECTION, EVALUATE_DRAFT,
    EVALUATE_REVISION, PROOF_ROOM_MARKER, REVIEW_SECTION, REVISE_SECTION,
)

if TYPE_CHECKING:
    from shared.config import Config
    from shared.models import (
        Annotation, ConsensusEngineInterface, ConsensusResult, EvaluationCriterion, EventBusInterface,
        Insight, LLMClientInterface, LLMResponse, ParsedResponse, Project, RoundResult, StateStoreInterface,
    )
    from documenter.src.context import ContextBuilder

logger = get_logger("documenter", "processor")


class _CountingClient:
    """Count sends at the client boundary, including failed attempts."""

    def __init__(self, client: LLMClientInterface, planner: Planner, category: str) -> None:
        self._client = client
        self._planner = planner
        self._category = category

    async def send(self, backend: str, prompt: str, **kwargs: object) -> LLMResponse:
        self._planner.record_invocation(self._category)
        return await self._client.send(backend, prompt, **kwargs)

    async def send_structured(self, backend: str, prompt: str, schema: dict) -> LLMResponse:
        self._planner.record_invocation(self._category)
        return await self._client.send_structured(backend, prompt, schema=schema)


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
    def __init__(self, project: Project, section: Section, annotation: Annotation | None, proposal: str) -> None:
        super().__init__(
            project, EVALUATE_REVISION, title=section.title, original=section.content,
            source=annotation.content if annotation else "Improve accuracy, clarity and consistency.",
            proposal=proposal,
        )


class BlindReaderTask:
    """Use a fresh prompt containing only the public guide, then revise at most once."""

    async def run(self, client: _CountingClient, draft: str) -> str:
        guide, marker, proof = draft.partition(PROOF_ROOM_MARKER)
        response = await client.send_structured(
            "claude", BLIND_READER.format(guide=guide),
            schema={
                "type": "object",
                "properties": {
                    "understood": {"type": "boolean"},
                    "undefined_jargon": {"type": "array", "items": {"type": "string"}},
                    "feedback": {"type": "string"},
                },
                "required": ["understood", "undefined_jargon"],
            },
        )
        report = _json_object(response.text)
        if not report.get("undefined_jargon") and report.get("understood") is not False:
            return draft
        revision = await client.send(
            "claude", CLARIFY_GUIDE.format(guide=guide, feedback=response.text),
        )
        clarified = revision.text.partition(PROOF_ROOM_MARKER)[0].rstrip()
        if getattr(revision, "success", True) is False or not clarified:
            return draft
        return clarified + ("\n\n" + marker + proof if marker else "")


class Processor:
    """Processes work items: incorporates insights, addresses annotations."""

    def __init__(
        self, store: StateStoreInterface, llm_client: LLMClientInterface,
        consensus: ConsensusEngineInterface, event_bus: EventBusInterface,
        context_builder: ContextBuilder, config: Config,
        planner: Planner | None = None,
    ) -> None:
        self._store = store
        self._planner = planner or Planner(store, config)
        self._new_llm = _CountingClient(llm_client, self._planner, "new")
        self._review_llm = _CountingClient(llm_client, self._planner, "review")
        self._consensus = consensus
        self._event_bus = event_bus
        self._ctx = context_builder
        self._config = config

    async def _evaluate(self, task: _EditorialReviewTask, category: str) -> ConsensusResult:
        consensus = self._consensus
        if isinstance(consensus, ConsensusEngine):
            # The engine may be shared with other modules. Instrument only this run,
            # including parallel backends, retries and responses discarded by parsing.
            consensus = copy(consensus)
            consensus._client = _CountingClient(consensus._client, self._planner, category)
        return await consensus.run(task=task, backends=None)

    def _max_disputes(self) -> int:
        return self._config.get("documenter.max_disputes_before_shelve", 3)

    def _max_ann_attempts(self) -> int:
        return self._config.get("documenter.max_annotation_attempts",
               self._config.get("documenter.max_comment_attempts", 3))

    async def _eligible_snapshot(self, insight: Insight, project: Project) -> Insight | None:
        current = await self._store.get_insight(insight.id)
        allow_interesting = (self._config.get("documenter.incorporate_consensus_interesting", False) is True)
        allowed_statuses = (InsightStatus.ATTESTED, InsightStatus.INTERESTING) if allow_interesting else (InsightStatus.ATTESTED,)
        if (current is None or current.project_id != project.id
                or current.status not in allowed_statuses
                or current.incorporated_at is not None
                or current.incorporated_in_section is not None
                or current != insight):
            return None
        if current.status == InsightStatus.ATTESTED and not self._planner.passes_attestation_gate(current):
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
        dedup_resp = await self._new_llm.send_structured(
            "claude", DEDUP_CHECK.format(insight_text=insight.text, sections_text=sec_text), schema={},
        )
        data = _parse_json(dedup_resp.text)
        if data.get("is_duplicate", False):
            return {"status": InsightStatus.INCORPORATED}

        # 2. DRAFT
        verification = "No independent verification supplied."
        if isinstance(insight.review_record, dict) and "verification" in insight.review_record:
            evidence = insight.review_record["verification"]["evidence"]
            verification = f"Confirmed for {evidence.get('domain', '')}. {evidence.get('limitations', '')}"
        draft_resp = await self._new_llm.send(
            "claude", DRAFT_SECTION.format(
                goal=project.goal, insight_text=insight.text, context=context,
                verification=verification,
            ),
        )
        draft = draft_resp.text
        if self._config.get("documenter.blind_reader_enabled", False) is True:
            draft = await BlindReaderTask().run(self._new_llm, draft)

        # 3. EVALUATE
        task = DraftReviewTask(project, insight, draft)
        result = await self._evaluate(task, "new")
        if result.verdict != Verdict.ACCEPT:
            new_d = insight.dispute_count + 1
            status = InsightStatus.SHELVED if new_d >= self._max_disputes() else InsightStatus.DISPUTED
            return {"dispute_count": new_d, "status": status}
        return _Draft(draft, data.get("prerequisites", []), data.get("concepts", []))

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
        guide = draft.text.partition(PROOF_ROOM_MARKER)[0]
        title = guide.partition("\n")[0].strip("# ").strip() or "New Section"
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

    async def _reviewable_in_tx(self, section: Section, project: Project) -> bool:
        if await self._store.get_section(section.id) != section:
            return False
        handler = AnnotationHandler(self._store, self._event_bus)
        return section.id not in await handler.get_protected_sections(project.id)

    async def review_section(self, section: Section, project: Project) -> bool:
        """Return True only after committing a review of the unchanged snapshot."""
        if not isinstance(section, Section) or section.project_id != project.id or not needs_review(section):
            return False
        async with self._store.transaction():
            if not await self._reviewable_in_tx(section, project):
                return False
            sections = await self._store.list_sections(project.id)
        context = "\n\n".join(
            f"### {s.title}\n{s.content}" for s in sections
            if s.project_id == project.id and abs(s.order_index - section.order_index) == 1
        )
        response = await self._review_llm.send("claude", REVIEW_SECTION.format(
            goal=project.goal, section_title=section.title,
            section_content=section.content, context=context or "(none)",
        ))
        if getattr(response, "success", True) is False or not _is_nonblank_str(response.text):
            return False
        changes = {}
        if response.text.strip() != "NO_CHANGES":
            async with self._store.transaction():
                if not await self._reviewable_in_tx(section, project):
                    return False
            task = RevisionReviewTask(project, section, None, response.text)
            result = await self._evaluate(task, "review")
            if result.verdict != Verdict.ACCEPT:
                return False
            changes["content"] = response.text

        async with self._store.transaction():
            if not await self._reviewable_in_tx(section, project):
                return False
            now = datetime.now(timezone.utc)
            await self._store.update_section(
                section.id, status=SectionStatus.STABLE, review_count=section.review_count + 1,
                last_reviewed_at=now, updated_at=now, **changes,
            )
        return True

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

        revision_resp = await self._review_llm.send("claude", REVISE_SECTION.format(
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
        result = await self._evaluate(task, "review")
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


def _json_object(text: str) -> dict:
    """Parse JSON from LLM response, handling markdown code fences."""
    text = text.strip()
    if text.startswith("```"):
        lines = [l for l in text.split("\n") if not l.strip().startswith("```")]
        text = "\n".join(lines)
    try:
        result = json.loads(text)
        return result if isinstance(result, dict) else {}
    except json.JSONDecodeError:
        return {}


def _parse_json(text: str) -> dict:
    """Apply deduplication defaults independently of other JSON prompts."""
    return {"is_duplicate": False, "prerequisites": [], "concepts": [], **_json_object(text)}
