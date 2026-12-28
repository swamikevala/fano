"""ReviewPanel — consensus assessment + independent verification gate for insights."""

from __future__ import annotations

import inspect
import uuid
from datetime import datetime, timezone
from typing import Awaitable, Callable

from llm.src.consensus.parsing import parse_review_response
from shared.errors import ConsensusError, StoreError
from shared.logging import get_logger
from shared.models import (
    ConsensusEngineInterface,
    ConsensusTaskInterface,
    EvaluationCriterion,
    Event,
    EventBusInterface,
    Insight,
    InsightStatus,
    ParsedResponse,
    Project,
    RoundResult,
    StateStoreInterface,
    Verdict,
)
from shared.verification import (
    VerificationOutcome,
    VerificationRecord,
    is_valid_attestation_record,
    is_valid_counterexample_record,
    statement_digest,
    verify_structured_insight,
)

log = get_logger("explorer", "review_panel")

VerifierCallable = Callable[
    [Insight],
    VerificationRecord | None | Awaitable[VerificationRecord | None],
]


class InsightReviewTask(ConsensusTaskInterface):
    """Consensus task for reviewing an insight against project criteria."""

    def __init__(self, insight: Insight, project: Project, illuminating_block: str = "") -> None:
        self._insight = insight
        self._project = project
        self._illuminating_block = illuminating_block

    def get_prompt(
        self, round_num: int, prior_rounds: list[RoundResult], backend: str,
    ) -> str:
        """Build review prompt."""
        criteria_text = "\n".join(
            f"- {c.name} (weight {c.weight}): {c.description}"
            for c in self._project.evaluation_criteria
        )
        sg_sec = f"\n{self._illuminating_block}\n\n" if self._illuminating_block else ""
        prompt = (
            "You are reviewing a proposed insight for a research project.\n\n"
            f"PROJECT GOAL: {self._project.goal}\n"
            f"PROJECT CONTEXT: {self._project.context}\n"
            f"{sg_sec}"
            f"EVALUATION CRITERIA:\n{criteria_text}\n"
            f"EXPLORATION GUIDANCE: {self._project.exploration_guidance}\n\n"
            f"The insight to review:\n{self._insight.text}\n\n"
            "Rate on each criterion (1-10) with reasoning.\n"
            "Give overall verdict: accept / reject / uncertain.\n"
            'Respond in JSON: {"verdict": ..., "scores": {...}, "reasoning": ...}'
        )
        if round_num > 1 and prior_rounds:
            prior_text = self._format_prior_rounds(prior_rounds)
            prompt += (
                f"\n\nPrevious round results:\n{prior_text}\n"
                "Reconsider your position in light of other reviewers' reasoning."
            )
        return prompt

    def parse_response(self, text: str) -> ParsedResponse:
        """Delegate to shared parsing."""
        criteria_names = [c.name for c in self._project.evaluation_criteria]
        return parse_review_response(text, criteria_names)

    def get_evaluation_criteria(self) -> list[EvaluationCriterion]:
        """Return project evaluation criteria."""
        return list(self._project.evaluation_criteria)

    @staticmethod
    def _format_prior_rounds(rounds: list[RoundResult]) -> str:
        parts = []
        for rr in rounds:
            for resp in rr.responses:
                parts.append(
                    f"[{resp.backend}] verdict={resp.verdict.value}, "
                    f"reasoning={resp.reasoning[:200]}"
                )
        return "\n".join(parts)


class ReviewPanel:
    """Runs consensus assessment and independent mathematical verification."""

    def __init__(
        self,
        consensus: ConsensusEngineInterface,
        store: StateStoreInterface,
        event_bus: EventBusInterface,
        verifier: VerifierCallable | None = None,
    ) -> None:
        self._consensus = consensus
        self._store = store
        self._bus = event_bus
        self._verifier: VerifierCallable = verifier or verify_structured_insight

    async def _run_verifier(self, insight: Insight) -> VerificationRecord | None:
        try:
            res = self._verifier(insight)
            if inspect.isawaitable(res):
                return await res
            return res
        except Exception as exc:
            log.error(
                "explorer.review.verifier_failed",
                insight_id=insight.id,
                error=str(exc),
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            digest = statement_digest(insight.text)
            from shared.verification import EvidenceKind, EvidenceRecord
            ev = EvidenceRecord(
                kind=EvidenceKind.REPLAYED_COMPUTATION,
                statement_digest=digest,
                domain="verifier_exception",
                assumptions=(),
                dependencies=(),
                source_insight_id=insight.id,
                details={"error": str(exc)},
                limitations="Verifier raised an unexpected exception.",
                created_at=now_iso,
            )
            return VerificationRecord(
                outcome=VerificationOutcome.EXECUTION_FAILURE,
                statement_digest=digest,
                verifier="review_panel_guard",
                evidence=ev,
                witness=None,
                verified_at=now_iso,
            )

    async def review(self, insight: Insight, project: Project) -> InsightStatus:
        """Assess an insight via consensus and require verified evidence for attestation."""
        import json as _json
        await self._store.update_insight(insight.id, status=InsightStatus.REVIEWING)
        try:
            await self._store.set_setting(f"live.current_activity.{project.id}", _json.dumps({
                "project_id": project.id,
                "stage": "reviewing_insight",
                "label": "3-Model Consensus Panel Reviewing Insight",
                "detail": insight.text[:220],
                "insight_id": insight.id,
                "thread_id": insight.source_thread_id,
                "link": f"/insight/{insight.id}",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }))
        except Exception:
            pass
        sg_block = ""
        if project.id == "fano-mathematics":
            try:
                from researcher.src.sadhguru_truths import retrieve_sadhguru_truths_prompt_block
                sg_block = await retrieve_sadhguru_truths_prompt_block(
                    self._store, project.id, insight.text, max_gems=2, max_excerpts=1,
                )
            except Exception:
                sg_block = ""
        task = InsightReviewTask(insight, project, illuminating_block=sg_block)

        try:
            result = await self._consensus.run(task)
        except ConsensusError as exc:
            log.error("explorer.review.consensus_failed",
                      insight_id=insight.id, error=str(exc))
            await self._store.update_insight(
                insight.id, status=InsightStatus.TRANSIENT_FAILURE,
                transient_failure_count=insight.transient_failure_count + 1,
            )
            return InsightStatus.TRANSIENT_FAILURE

        assessed_digest = statement_digest(insight.text)
        round_history_data = [
            {
                "round_num": rr.round_num,
                "is_converged": rr.is_converged,
                "verdict": rr.verdict.value if rr.verdict else None,
                "responses": [
                    {
                        "backend": r.backend,
                        "verdict": r.verdict.value,
                        "scores": dict(r.scores),
                        "reasoning": r.reasoning,
                    }
                    for r in rr.responses
                ],
            }
            for rr in (getattr(result, "round_history", None) or [])
        ]
        assessment = {
            "rounds": result.rounds_completed,
            "confidence": result.confidence,
            "verdict": result.verdict.value,
            "statement_digest": assessed_digest,
            "round_history": round_history_data,
        }

        verification: VerificationRecord | None = None
        if result.verdict == Verdict.ACCEPT:
            verification = await self._run_verifier(insight)

        now = datetime.now(timezone.utc)

        async with self._store.transaction():
            persisted = await self._store.get_insight(insight.id)
            current = persisted if isinstance(persisted, Insight) else insight
            current_digest = statement_digest(current.text)

            if current_digest != assessed_digest and self._verifier is verify_structured_insight:
                verification = verify_structured_insight(current)
            elif current_digest != assessed_digest:
                verification = None

            prior_meta = {}
            if isinstance(current.review_record, dict):
                for k in ("layman_summary", "significance", "refined_from"):
                    if current.review_record.get(k):
                        prior_meta[k] = current.review_record[k]
            review_record: dict = {
                **prior_meta,
                **assessment,
                "assessment": assessment,
            }
            if verification is not None and verification.statement_digest == current_digest:
                review_record["verification"] = verification.to_dict()

            if result.verdict == Verdict.REJECT:
                status = InsightStatus.DISCARDED
                blessed_at = None
            elif result.verdict != Verdict.ACCEPT:
                status = InsightStatus.DISPUTED
                blessed_at = None
            elif (
                verification is not None
                and is_valid_counterexample_record(
                    verification,
                    insight_id=current.id,
                    statement_text=current.text,
                )
            ):
                status = InsightStatus.DISPUTED
                blessed_at = None
            elif (
                verification is not None
                and current_digest == assessed_digest
                and is_valid_attestation_record(
                    verification,
                    insight_id=current.id,
                    statement_text=current.text,
                )
            ):
                status = InsightStatus.ATTESTED
                blessed_at = now
            else:
                # Agreement without confirmed current-statement mathematical evidence
                # never promotes to ATTESTED; route to INTERESTING for research.
                status = InsightStatus.INTERESTING
                blessed_at = None

            await self._store.update_insight(
                current.id,
                status=status,
                evaluation_scores=result.scores,
                review_record=review_record,
                blessed_at=blessed_at,
            )

        event_suffix = {
            InsightStatus.ATTESTED: "attested",
            InsightStatus.INTERESTING: "interesting",
            InsightStatus.DISCARDED: "discarded",
            InsightStatus.DISPUTED: "disputed",
        }.get(status, "reviewed")

        await self._bus.publish(Event(
            topic=f"explorer.insight.{event_suffix}",
            timestamp=now,
            source="explorer.review_panel",
            payload={
                "project_id": project.id,
                "insight_id": insight.id,
                "verdict": result.verdict.value,
                "statement_digest": current_digest,
            },
            correlation_id=str(uuid.uuid4()),
        ))

        return status

    async def attest_verified_insight(
        self,
        insight_id: str,
        verification: VerificationRecord,
    ) -> bool:
        """Promote an insight to ATTESTED iff verification confirms its current text;
        persist DISPUTED + witness + disputed event if verification is a valid COUNTEREXAMPLE.
        """
        now = datetime.now(timezone.utc)
        promoted = False
        disputed = False
        current_digest = ""

        async with self._store.transaction():
            persisted = await self._store.get_insight(insight_id)
            if persisted is None:
                raise StoreError(f"Insight not found: {insight_id}")

            current_digest = statement_digest(persisted.text)
            if is_valid_counterexample_record(
                verification,
                insight_id=persisted.id,
                statement_text=persisted.text,
            ):
                existing_record = dict(persisted.review_record) if isinstance(persisted.review_record, dict) else {}
                existing_record["verification"] = verification.to_dict()
                await self._store.update_insight(
                    persisted.id,
                    status=InsightStatus.DISPUTED,
                    blessed_at=None,
                    review_record=existing_record,
                )
                disputed = True
            elif is_valid_attestation_record(
                verification,
                insight_id=persisted.id,
                statement_text=persisted.text,
            ):
                existing_record = dict(persisted.review_record) if isinstance(persisted.review_record, dict) else {}
                existing_record["verification"] = verification.to_dict()
                await self._store.update_insight(
                    persisted.id,
                    status=InsightStatus.ATTESTED,
                    blessed_at=now,
                    review_record=existing_record,
                )
                promoted = True
            else:
                return False

        if disputed:
            await self._bus.publish(Event(
                topic="explorer.insight.disputed",
                timestamp=now,
                source="explorer.review_panel",
                payload={
                    "insight_id": insight_id,
                    "verdict": Verdict.REJECT.value,
                    "statement_digest": current_digest,
                },
                correlation_id=str(uuid.uuid4()),
            ))
            return False

        if promoted:
            await self._bus.publish(Event(
                topic="explorer.insight.attested",
                timestamp=now,
                source="explorer.review_panel",
                payload={
                    "insight_id": insight_id,
                    "verdict": Verdict.ACCEPT.value,
                    "statement_digest": current_digest,
                },
                correlation_id=str(uuid.uuid4()),
            ))
            return True

        return False
