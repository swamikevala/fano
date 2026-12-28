"""Unit tests for Sadhguru Truths ingestion & illuminating prompt block retrieval."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from researcher.src.sadhguru_truths import (
    CANONICAL_SADHGURU_TRUTHS,
    ingest_sadhguru_truths_corpus,
    retrieve_sadhguru_truths_prompt_block,
)
from shared.models import EvaluationCriterion, Project, ProjectStatus
from shared.store import StateStore


def test_sadhguru_truths_retrieval_scoped_to_fano_mathematics() -> None:
    loop = asyncio.new_event_loop()
    store = StateStore(":memory:")
    loop.run_until_complete(store.connect())
    now = datetime.now(timezone.utc)
    for pid in ("fano-mathematics", "black-holes-research"):
        loop.run_until_complete(store.create_project(Project(
            id=pid,
            owner_id=None,
            name=pid,
            goal="Goal",
            context="",
            evaluation_criteria=[EvaluationCriterion("rigor", "Soundness", 1.0)],
            exploration_guidance="",
            document_guidance="",
            seed_modification_enabled=True,
            seed_modification_require_approval=False,
            research_domains=[],
            status=ProjectStatus.ACTIVE,
            created_at=now,
            updated_at=now,
        )))

    block = loop.run_until_complete(retrieve_sadhguru_truths_prompt_block(
        store,
        "fano-mathematics",
        "Ida Pingala clockwise anticlockwise opposite spins in Cl(0,3) and centrifugal tangent",
    ))
    assert "ILLUMINATING SADHGURU TRUTHS" in block
    assert "DO NOT DEBATE OR DISMISS" in block
    assert "Ida" in block

    # Strictly empty for non-Fano projects (hermetic project isolation)
    bh_block = loop.run_until_complete(retrieve_sadhguru_truths_prompt_block(
        store,
        "black-holes-research",
        "event horizon entropy",
    ))
    assert bh_block == ""
    assert len(CANONICAL_SADHGURU_TRUTHS) == 16

    loop.run_until_complete(store.close())
    loop.close()
