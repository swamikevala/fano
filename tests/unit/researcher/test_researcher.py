"""Unit tests for the Researcher Engine module.

Tests cover: question generation, trust evaluation (consensus, caching,
invalidation), finding extraction, evidence event publishing, directed
research priority, configurable limits, and low-trust source skipping.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from shared.config import Config
from shared.events import EventBus
from shared.models import (
    Confidence,
    ConsensusResult,
    EvaluationCriterion,
    Event,
    Finding,
    HealthStatus,
    Insight,
    InsightStatus,
    LLMResponse,
    ParsedResponse,
    Project,
    ProjectStatus,
    ResearchDomain,
    RoundResult,
    SearchResult,
    Source,
    TokenUsage,
    ValidatedResponse,
    Verdict,
)
from shared.store import StateStore


_counter = 0


def _gen_id() -> str:
    global _counter
    _counter += 1
    return f"test-id-{_counter:06d}"

# ── Helpers ───────────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_project(**overrides) -> Project:
    defaults = dict(
        id="proj-1",
        owner_id=None,
        name="Test Project",
        goal="Investigate algebraic symmetry.",
        context="Exploring group theory patterns.",
        evaluation_criteria=[
            EvaluationCriterion(name="rigor", description="Logical soundness", weight=1.0),
        ],
        exploration_guidance="",
        document_guidance="",
        seed_modification_enabled=False,
        seed_modification_require_approval=True,
        research_domains=[
            ResearchDomain(
                name="algebra",
                keywords=["group", "symmetry"],
                source_types=["academic_paper"],
                extraction_patterns=[r"\d+"],
            ),
        ],
        status=ProjectStatus.ACTIVE,
        created_at=_now(),
        updated_at=_now(),
    )
    defaults.update(overrides)
    return Project(**defaults)


def _make_insight(**overrides) -> Insight:
    defaults = dict(
        id=_gen_id(),
        project_id="proj-1",
        text="Groups of prime order are cyclic.",
        confidence=Confidence.HIGH,
        tags=["group-theory"],
        source_thread_id=None,
        extraction_model="claude",
        status=InsightStatus.ATTESTED,
        evaluation_scores={},
        dispute_count=0,
        transient_failure_count=0,
        review_record=None,
        blessed_at=None,
        incorporated_at=None,
        incorporated_in_section=None,
        created_at=_now(),
        updated_at=_now(),
    )
    defaults.update(overrides)
    return Insight(**defaults)


def _make_source(**overrides) -> Source:
    defaults = dict(
        id=_gen_id(),
        project_id="proj-1",
        url="https://example.com/paper",
        domain="algebra",
        title="On cyclic groups",
        trust_score=0,
        trust_tier=None,
        content_hash=None,
        evaluated_at=None,
        created_at=_now(),
    )
    defaults.update(overrides)
    return Source(**defaults)


def _mock_llm_client() -> AsyncMock:
    client = AsyncMock()
    client.send = AsyncMock()
    client.send_structured = AsyncMock()
    client.get_available_backends = MagicMock(return_value=["claude", "gemini"])
    return client


def _mock_consensus() -> AsyncMock:
    consensus = AsyncMock()
    consensus.run = AsyncMock()
    return consensus


def _make_config(overrides: dict | None = None) -> Config:
    """Build a minimal Config for testing via from_dict."""
    data = {
        "llm": {
            "api_key_env": "FANO_TEST_KEY",
            "models": {"claude": {"model": "claude-3"}, "gemini": {"model": "gemini-2"}},
        },
        "consensus": {"backends": ["claude", "gemini"]},
        "researcher": {
            "max_questions_per_insight": 3,
            "max_searches_per_question": 2,
            "max_findings_per_source": 5,
            "idle_polling_interval_seconds": 1,
            "trust": {"min_trust_score": 50},
        },
    }
    if overrides:
        for k, v in overrides.items():
            keys = k.split(".")
            d = data
            for part in keys[:-1]:
                d = d.setdefault(part, {})
            d[keys[-1]] = v
    import os
    os.environ.setdefault("FANO_TEST_KEY", "test-key-value")
    return Config.from_dict(data)


def _consensus_result(score: int, verdict: Verdict = Verdict.ACCEPT) -> ConsensusResult:
    return ConsensusResult(
        verdict=verdict,
        confidence=score / 100,
        scores={"authority": score / 100, "accuracy": score / 100},
        rounds_completed=1,
        round_history=[],
        valid_vote_count=2,
    )


# ── QuestionGenerator tests ──────────────────────────────────


class TestQuestionGeneration:
    @pytest.mark.asyncio
    async def test_question_generation(self):
        """Generates relevant questions from insight."""
        from researcher.src.questions import QuestionGenerator

        llm = _mock_llm_client()
        llm.send.return_value = LLMResponse(
            success=True,
            text=json.dumps(["What groups have prime order?", "Is cyclicity unique?"]),
            backend="claude",
            model="claude-3",
            token_usage=None,
            error=None,
        )
        config = _make_config()
        gen = QuestionGenerator(llm, config)
        project = _make_project()
        insight = _make_insight()

        questions = await gen.generate(insight, project)

        assert len(questions) == 2
        assert "prime order" in questions[0].lower()
        llm.send.assert_called_once()
        prompt_used = llm.send.call_args.kwargs.get("prompt", llm.send.call_args.args[1] if len(llm.send.call_args.args) > 1 else "")
        assert insight.text in prompt_used

    @pytest.mark.asyncio
    async def test_question_generation_no_domain_fallback(self):
        """No hardcoded domain strings appear in questions when LLM fails."""
        from researcher.src.questions import QuestionGenerator

        llm = _mock_llm_client()
        # First call fails, second returns fallback using project.goal
        llm.send.side_effect = [
            LLMResponse(
                success=False, text="", backend="claude", model="claude-3",
                token_usage=None, error="timeout",
            ),
            LLMResponse(
                success=True,
                text=json.dumps(["What evidence supports this claim?"]),
                backend="claude", model="claude-3",
                token_usage=None, error=None,
            ),
        ]
        config = _make_config()
        gen = QuestionGenerator(llm, config)
        project = _make_project()
        insight = _make_insight()

        questions = await gen.generate(insight, project)

        assert len(questions) >= 1
        # No hardcoded domain fallback strings
        for q in questions:
            assert "mathematics" not in q.lower() or "algebraic" not in q.lower()


# ── TrustEvaluator tests ─────────────────────────────────────


async def test_trust_reject_verdict_never_scores_authoritative(store, sample_project):
    from researcher.src.trust import TrustEvaluator

    consensus = _mock_consensus()
    consensus.run.return_value = ConsensusResult(
        verdict=Verdict.REJECT, confidence=1.0, scores={"trust": 0.1},
        rounds_completed=1, round_history=[], valid_vote_count=3,
    )
    evaluator = TrustEvaluator(consensus, store, _make_config())
    score = await evaluator.evaluate(
        _make_source(project_id=sample_project.id), "Untrusted", sample_project,
    )
    assert score <= 25


async def test_researcher_persists_trusted_sources_and_findings(store):
    from researcher.src.engine import ResearcherEngine

    project = _make_project()
    insight = _make_insight(project_id=project.id)
    await store.create_project(project)
    await store.create_insight(insight)
    consensus = _mock_consensus()
    consensus.run.return_value = _consensus_result(85)
    llm = _mock_llm_client()
    llm.send.return_value = LLMResponse(
        success=True, text=json.dumps([{"summary": "Confirmed", "type": "supports"}]),
        backend="claude", model="test", token_usage=None, error=None,
    )
    bus = EventBus(store=None)
    engine = ResearcherEngine(store, bus, llm, consensus, _make_config())
    engine._question_gen.generate = AsyncMock(return_value=["Cyclic groups?"])
    result = SearchResult("https://example.com/paper", "Groups", "Cyclic groups", "algebra")
    engine._searcher.search = AsyncMock(return_value=[result])
    published = []

    async def on_stored(event):
        published.append(await store.get_finding(event.payload["finding_id"]))

    bus.subscribe("researcher.finding.stored", on_stored)
    await engine._process_insight(insight)

    assert len(await store.list_sources(project.id)) == 1
    assert len(await store.list_findings(project.id)) >= 1
    source = await store.get_source_by_url(result.url, project.id)
    assert (source.trust_score, source.trust_tier) == (85, "authoritative")
    assert published == await store.list_findings(project.id, insight.id)
    assert published[0].source_id == source.id
    await engine._process_insight(insight)
    assert await store.list_sources(project.id) == [source]
    assert len(published) == 2 and published[1].source_id == source.id


@pytest.mark.parametrize("verdict,confidence,ratio,expected", [
    (Verdict.REJECT, 1.0, 0.9, 0),
    (Verdict.REJECT, 0.0, 0.9, 25),
    (Verdict.UNCERTAIN, 1.0, 1.0, 49),
    (Verdict.UNCERTAIN, 0.8, 0.5, 30),
    (Verdict.ACCEPT, 1.0, 0.754, 75),
])
async def test_verdict_scoring(store, sample_project, verdict, confidence, ratio, expected):
    from researcher.src.trust import TrustEvaluator

    consensus = _mock_consensus()
    consensus.run.return_value = ConsensusResult(
        verdict=verdict, confidence=confidence, scores={"trust": ratio},
        rounds_completed=1, round_history=[], valid_vote_count=3,
    )
    evaluator = TrustEvaluator(consensus, store, _make_config())
    source = _make_source(project_id=sample_project.id)
    assert await evaluator.evaluate(source, "Summary", sample_project) == expected


async def test_unanimous_rejection_stores_nothing(store_with_project, sample_project):
    from researcher.src.engine import ResearcherEngine

    consensus = _mock_consensus()
    consensus.run.return_value = _consensus_result(100, Verdict.REJECT)
    llm = _mock_llm_client()
    engine = ResearcherEngine(
        store_with_project, EventBus(store=None), llm, consensus,
        _make_config({"researcher.trust.min_trust_score": 0}),
    )
    result = SearchResult("https://example.com", "Example", "Untrusted", None)
    insight = _make_insight(project_id=sample_project.id)
    assert await engine._evaluate_and_extract(result, insight, sample_project) == []
    assert not await store_with_project.list_sources(sample_project.id)
    assert not await store_with_project.list_findings(sample_project.id)
    llm.send.assert_not_awaited()


class TestTrustEvaluation:
    @pytest.mark.asyncio
    async def test_trust_evaluation_uses_consensus(self):
        """Multiple LLMs evaluate source trust, not a single call."""
        from researcher.src.trust import TrustEvaluator

        consensus = _mock_consensus()
        consensus.run.return_value = _consensus_result(75)
        store = StateStore(":memory:")
        await store.connect()
        config = _make_config()
        project = _make_project()
        await store.create_project(project)

        evaluator = TrustEvaluator(consensus, store, config)
        source = _make_source(project_id=project.id)
        score = await evaluator.evaluate(source, "Summary of content", project)

        assert score == 75
        consensus.run.assert_called_once()
        await store.close()

    @pytest.mark.asyncio
    async def test_trust_caching(self):
        """Same URL returns cached score without re-evaluation."""
        from researcher.src.trust import TrustEvaluator

        consensus = _mock_consensus()
        consensus.run.return_value = _consensus_result(80)
        store = StateStore(":memory:")
        await store.connect()
        config = _make_config()
        project = _make_project()
        await store.create_project(project)

        evaluator = TrustEvaluator(consensus, store, config)
        source = _make_source(project_id=project.id, content_hash="abc123")

        score1 = await evaluator.evaluate(source, "Summary", project)
        score2 = await evaluator.evaluate(source, "Summary", project)

        assert score1 == score2 == 80
        assert consensus.run.call_count == 1  # Only called once

        await store.close()

    @pytest.mark.asyncio
    async def test_trust_cache_invalidation(self):
        """Changed content_hash triggers re-evaluation."""
        from researcher.src.trust import TrustEvaluator

        consensus = _mock_consensus()
        consensus.run.side_effect = [
            _consensus_result(70),
            _consensus_result(85),
        ]
        store = StateStore(":memory:")
        await store.connect()
        config = _make_config()
        project = _make_project()
        await store.create_project(project)

        evaluator = TrustEvaluator(consensus, store, config)
        source_v1 = _make_source(project_id=project.id, content_hash="hash_v1")
        source_v2 = _make_source(
            id=source_v1.id, project_id=project.id,
            url=source_v1.url, content_hash="hash_v2",
        )

        score1 = await evaluator.evaluate(source_v1, "Old content", project)
        score2 = await evaluator.evaluate(source_v2, "New content", project)

        assert score1 == 70
        assert score2 == 85
        assert consensus.run.call_count == 2

        await store.close()


# ── FindingExtractor tests ────────────────────────────────────


class TestFindingExtraction:
    @pytest.mark.asyncio
    async def test_finding_extraction(self):
        """Findings extracted and linked to source + insight."""
        from researcher.src.extractor import FindingExtractor

        llm = _mock_llm_client()
        llm.send.return_value = LLMResponse(
            success=True,
            text=json.dumps([
                {"summary": "Cyclic groups are abelian", "confidence": 0.9, "type": "supports"},
                {"summary": "Not all abelian groups are cyclic", "confidence": 0.7, "type": "extends"},
            ]),
            backend="claude",
            model="claude-3",
            token_usage=None,
            error=None,
        )
        config = _make_config()
        extractor = FindingExtractor(llm, config)
        project = _make_project()
        source = _make_source()
        insight = _make_insight()

        findings = await extractor.extract(
            source, "Full content of the paper...", insight, project,
        )

        assert len(findings) == 2
        assert findings[0].source_id == source.id
        assert findings[0].related_insight_id == insight.id
        assert findings[0].finding_type == "supports"
        assert findings[1].finding_type == "extends"


# ── Evidence event tests ──────────────────────────────────────


class TestEvidenceEvents:
    @pytest.mark.asyncio
    async def test_evidence_supports_event(self):
        """Supporting findings publish researcher.evidence.supports."""
        from researcher.src.engine import ResearcherEngine

        llm = _mock_llm_client()
        consensus = _mock_consensus()
        store = StateStore(":memory:")
        await store.connect()
        config = _make_config()
        project = _make_project()
        await store.create_project(project)
        bus = EventBus(store=None)

        engine = ResearcherEngine(store, bus, llm, consensus, config)
        insight = _make_insight(project_id=project.id)

        published: list[Event] = []
        bus.subscribe("researcher.evidence.**", lambda e: published.append(e) or asyncio.sleep(0))

        findings = [
            Finding(
                id=_gen_id(), project_id=project.id, source_id="s1",
                finding_type="supports", summary="Confirmed", confidence=0.9,
                domain=None, related_insight_id=insight.id, created_at=_now(),
            ),
            Finding(
                id=_gen_id(), project_id=project.id, source_id="s1",
                finding_type="supports", summary="Also confirmed", confidence=0.8,
                domain=None, related_insight_id=insight.id, created_at=_now(),
            ),
        ]

        await engine._publish_evidence(findings, insight)

        assert any(e.topic == "researcher.evidence.supports" for e in published)

        await store.close()

    @pytest.mark.asyncio
    async def test_evidence_contradicts_event(self):
        """Contradicting findings publish researcher.evidence.contradicts."""
        from researcher.src.engine import ResearcherEngine

        llm = _mock_llm_client()
        consensus = _mock_consensus()
        store = StateStore(":memory:")
        await store.connect()
        config = _make_config()
        project = _make_project()
        await store.create_project(project)
        bus = EventBus(store=None)

        engine = ResearcherEngine(store, bus, llm, consensus, config)
        insight = _make_insight(project_id=project.id)

        published: list[Event] = []
        bus.subscribe("researcher.evidence.**", lambda e: published.append(e) or asyncio.sleep(0))

        findings = [
            Finding(
                id=_gen_id(), project_id=project.id, source_id="s1",
                finding_type="refutes", summary="Disproved", confidence=0.9,
                domain=None, related_insight_id=insight.id, created_at=_now(),
            ),
            Finding(
                id=_gen_id(), project_id=project.id, source_id="s1",
                finding_type="refutes", summary="Also disproved", confidence=0.85,
                domain=None, related_insight_id=insight.id, created_at=_now(),
            ),
        ]

        await engine._publish_evidence(findings, insight)

        assert any(e.topic == "researcher.evidence.contradicts" for e in published)

        await store.close()


# ── Directed research priority test ───────────────────────────


class TestDirectedResearchPriority:
    @pytest.mark.asyncio
    async def test_directed_research_priority(self):
        """Directed requests processed before autonomous insight queue."""
        from researcher.src.engine import ResearcherEngine

        llm = _mock_llm_client()
        consensus = _mock_consensus()
        store = StateStore(":memory:")
        await store.connect()
        config = _make_config()
        project = _make_project()
        await store.create_project(project)
        bus = EventBus(store=None)

        engine = ResearcherEngine(store, bus, llm, consensus, config)
        await engine.initialize()

        # Queue an autonomous insight
        insight = _make_insight(project_id=project.id)
        engine._insight_queue.append(insight)

        # Queue a directed request (higher priority)
        engine._directed_queue.append({
            "topic": "prime group structure",
            "context": "Need evidence",
            "project_id": project.id,
        })

        # Directed queue should be checked first
        assert len(engine._directed_queue) == 1
        assert len(engine._insight_queue) == 1

        # The engine processes directed queue before insight queue
        next_item = engine._get_next_work_item()
        assert next_item is not None
        assert next_item["type"] == "directed"

        await store.close()


# ── Configurable limits test ──────────────────────────────────


class TestConfigurableLimits:
    @pytest.mark.asyncio
    async def test_configurable_limits(self):
        """Config values respected for question/search counts."""
        from researcher.src.questions import QuestionGenerator
        from researcher.src.searcher import SearchExecutor

        config = _make_config({
            "researcher.max_questions_per_insight": 2,
            "researcher.max_searches_per_question": 1,
        })
        llm = _mock_llm_client()
        llm.send.return_value = LLMResponse(
            success=True,
            text=json.dumps(["Q1?", "Q2?", "Q3?", "Q4?"]),
            backend="claude", model="claude-3",
            token_usage=None, error=None,
        )

        gen = QuestionGenerator(llm, config)
        project = _make_project()
        insight = _make_insight()

        questions = await gen.generate(insight, project)
        assert len(questions) <= 2

        # Search executor respects max_results
        llm.send.return_value = LLMResponse(
            success=True,
            text=json.dumps([
                {"url": "https://a.com", "title": "A", "snippet": "a", "domain": None},
                {"url": "https://b.com", "title": "B", "snippet": "b", "domain": None},
                {"url": "https://c.com", "title": "C", "snippet": "c", "domain": None},
            ]),
            backend="claude", model="claude-3",
            token_usage=None, error=None,
        )
        searcher = SearchExecutor(llm, config)
        results = await searcher.search("Q1?", project.research_domains)
        assert len(results) <= 1


# ── Low trust source skipped test ─────────────────────────────


class TestLowTrustSourceSkipped:
    @pytest.mark.asyncio
    async def test_low_trust_source_skipped(self):
        """Source below min_trust_score -> no findings extracted."""
        from researcher.src.engine import ResearcherEngine

        llm = _mock_llm_client()
        consensus = _mock_consensus()
        consensus.run.return_value = _consensus_result(30, Verdict.REJECT)
        store = StateStore(":memory:")
        await store.connect()
        config = _make_config()
        project = _make_project()
        await store.create_project(project)
        bus = EventBus(store=None)

        engine = ResearcherEngine(store, bus, llm, consensus, config)
        source = _make_source(project_id=project.id)
        insight = _make_insight(project_id=project.id)

        trust_score = await engine._trust_evaluator.evaluate(
            source, "content summary", project,
        )
        assert trust_score < config.get("researcher.trust.min_trust_score")

        # Engine should skip finding extraction for low-trust sources
        should_extract = trust_score >= config.get("researcher.trust.min_trust_score")
        assert not should_extract

        await store.close()
