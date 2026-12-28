"""Tests for the Explorer Engine module (Design Spec Section 8.9)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from shared.config import Config
from shared.errors import ConsensusError, LLMError
from shared.events import EventBus
from shared.models import (
    Confidence,
    ConsensusResult,
    EvaluationCriterion,
    Event,
    Exchange,
    ExchangeRole,
    Insight,
    InsightStatus,
    LLMResponse,
    ParsedResponse,
    Project,
    ProjectStatus,
    ResearchDomain,
    RoundResult,
    Seed,
    SeedStatus,
    SeedType,
    Thread,
    ThreadStatus,
    TokenUsage,
    ValidatedResponse,
    Verdict,
)
from shared.store import StateStore
from ulid import ULID


def _gen_id() -> str:
    return str(ULID())

# ── Helpers ──────────────────────────────────────────────────

NOW = datetime.now(timezone.utc)

SAMPLE_PROJECT = Project(
    id="proj-001",
    owner_id=None,
    name="Test Project",
    goal="Explore test hypotheses.",
    context="Test context.",
    evaluation_criteria=[
        EvaluationCriterion(name="rigor", description="Logical soundness", weight=1.0),
        EvaluationCriterion(name="depth", description="Structural depth", weight=0.8),
    ],
    exploration_guidance="Follow curiosity.",
    document_guidance="Write clearly.",
    seed_modification_enabled=True,
    seed_modification_require_approval=False,
    research_domains=[ResearchDomain(name="math", keywords=["math"], source_types=["paper"])],
    status=ProjectStatus.ACTIVE,
    created_at=NOW,
    updated_at=NOW,
)

import os
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

TEST_CONFIG_DATA = {
    "llm": {
        "api_key_env": "OPENROUTER_API_KEY",
        "models": {"gemini": "google/gemini-flash", "claude": "anthropic/claude-sonnet"},
        "default_timeout_seconds": 30,
    },
    "consensus": {
        "backends": ["gemini", "claude"],
        "convergence_threshold": 0.7,
        "minimum_agreement": 0.66,
    },
    "explorer": {
        "max_active_threads": 3,
        "min_exchanges_for_chunk": 4,
        "max_exchanges_per_thread": 12,
        "thread_retirement": {
            "max_idle_hours": 48,
            "max_reexplore_count": 3,
        },
        "model_weights": {
            "exploration": {"gemini": 1.0},
            "critique": {"claude": 1.0},
            "synthesis": {"gemini": 0.5, "claude": 0.5},
        },
    },
}

TEST_PROJECT_DATA = {
    "id": SAMPLE_PROJECT.id,
    "name": SAMPLE_PROJECT.name,
    "goal": SAMPLE_PROJECT.goal,
    "context": SAMPLE_PROJECT.context,
    "evaluation_criteria": [
        {"name": "rigor", "description": "Logical soundness", "weight": 1.0},
        {"name": "depth", "description": "Structural depth", "weight": 0.8},
    ],
    "exploration_guidance": SAMPLE_PROJECT.exploration_guidance,
    "document_guidance": SAMPLE_PROJECT.document_guidance,
    "seed_modification_enabled": True,
    "seed_modification_require_approval": False,
    "research_domains": [{"name": "math", "keywords": ["math"], "source_types": ["paper"]}],
    "status": "active",
    "created_at": NOW.isoformat(),
    "updated_at": NOW.isoformat(),
}


def make_config() -> Config:
    return Config.from_dict(TEST_CONFIG_DATA, project_data=TEST_PROJECT_DATA)


def make_seed(priority: int = 7, exploration_count: int = 0, status: SeedStatus = SeedStatus.ACTIVE) -> Seed:
    return Seed(
        id=_gen_id(), project_id=SAMPLE_PROJECT.id,
        text=f"Seed hypothesis (priority={priority})",
        type=SeedType.CONJECTURE, priority=priority, tags=["test"],
        confidence=Confidence.MEDIUM, source="test", notes=None,
        status=status, parent_seed_id=None, modification_reason=None,
        exploration_count=exploration_count,
        created_at=NOW, updated_at=NOW,
    )


def make_thread(seed_id: str, exchange_count: int = 0, priority: int = 5) -> Thread:
    return Thread(
        id=_gen_id(), project_id=SAMPLE_PROJECT.id, seed_id=seed_id,
        status=ThreadStatus.ACTIVE, priority=priority,
        exchange_count=exchange_count, last_completed_sequence=exchange_count,
        created_at=NOW, updated_at=NOW, retired_at=None, retire_reason=None,
    )


def make_exchange(thread_id: str, seq: int, role: ExchangeRole) -> Exchange:
    return Exchange(
        id=_gen_id(), thread_id=thread_id, sequence=seq,
        role=role, model="gemini",
        prompt=f"prompt-{seq}", response=f"response-{seq}",
        created_at=NOW,
    )


def make_insight(thread_id: str, text: str = "A test insight", status: InsightStatus = InsightStatus.EXTRACTED) -> Insight:
    return Insight(
        id=_gen_id(), project_id=SAMPLE_PROJECT.id,
        text=text, confidence=Confidence.HIGH, tags=["test"],
        source_thread_id=thread_id, extraction_model="gemini",
        status=status, evaluation_scores={}, dispute_count=0,
        transient_failure_count=0, review_record=None,
        blessed_at=None, incorporated_at=None, incorporated_in_section=None,
        created_at=NOW, updated_at=NOW,
    )


def make_llm_response(text: str = "response") -> LLMResponse:
    return LLMResponse(
        success=True, text=text, backend="gemini", model="google/gemini-flash",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30, estimated_cost_usd=0.001),
        error=None,
    )


def make_consensus_result(verdict: Verdict, confidence: float = 1.0) -> ConsensusResult:
    vr = ValidatedResponse(backend="gemini", verdict=verdict, scores={"rigor": 8.0}, reasoning="Good", raw_text="ok")
    rr = RoundResult(round_num=1, responses=[vr], is_converged=True, verdict=verdict)
    return ConsensusResult(
        verdict=verdict, confidence=confidence, scores={"rigor": 8.0},
        rounds_completed=1, round_history=[rr], valid_vote_count=1,
    )


@pytest.fixture
async def store() -> StateStore:
    s = StateStore(":memory:")
    await s.connect()
    await s.create_project(SAMPLE_PROJECT)
    yield s
    await s.close()


@pytest.fixture
def event_bus() -> EventBus:
    return EventBus(store=None)


@pytest.fixture
def mock_llm() -> AsyncMock:
    client = AsyncMock()
    client.send = AsyncMock(return_value=make_llm_response())
    client.get_available_backends = MagicMock(return_value=["gemini", "claude"])
    return client


@pytest.fixture
def mock_consensus() -> AsyncMock:
    engine = AsyncMock()
    engine.run = AsyncMock(return_value=make_consensus_result(Verdict.ACCEPT))
    return engine


@pytest.fixture
def config() -> Config:
    return make_config()


# ═══════════════════════════════════════════════════════════════
# SeedManager Tests
# ═══════════════════════════════════════════════════════════════

class TestSeedManager:

    async def test_select_seed_highest_priority(self, store: StateStore, event_bus: EventBus, config: Config) -> None:
        from explorer.src.seed_manager import SeedManager

        low = make_seed(priority=3)
        high = make_seed(priority=9)
        await store.create_seed(low)
        await store.create_seed(high)

        sm = SeedManager(store, event_bus, config)
        selected = await sm.select_next_seed(SAMPLE_PROJECT.id)
        assert selected is not None
        assert selected.id == high.id

    async def test_select_seed_skips_exhausted(self, store: StateStore, event_bus: EventBus, config: Config) -> None:
        from explorer.src.seed_manager import SeedManager

        exhausted = make_seed(priority=10, exploration_count=3)
        available = make_seed(priority=5, exploration_count=0)
        await store.create_seed(exhausted)
        await store.create_seed(available)

        sm = SeedManager(store, event_bus, config)
        selected = await sm.select_next_seed(SAMPLE_PROJECT.id)
        assert selected is not None
        assert selected.id == available.id

    async def test_seed_modification_auto_approve(self, store: StateStore, event_bus: EventBus, config: Config) -> None:
        from explorer.src.seed_manager import SeedManager

        seed = make_seed(priority=7)
        await store.create_seed(seed)
        # Need a real thread in DB for foreign key constraint
        thread = make_thread(seed.id)
        await store.create_thread(thread)
        sm = SeedManager(store, event_bus, config)

        mod = await sm.propose_modification(
            seed=seed,
            proposed_text="Refined hypothesis",
            reasoning="Better formulation",
            proposing_thread_id=thread.id,
            agreement_ratio=0.9,
        )
        # Auto-approve: project does not require approval and ratio >= 0.66
        assert mod.status == "approved"
        assert mod.child_seed_id is not None
        # Original seed should be EVOLVED
        updated_seed = await store.get_seed(seed.id)
        assert updated_seed.status == SeedStatus.EVOLVED


# ═══════════════════════════════════════════════════════════════
# ThreadManager Tests
# ═══════════════════════════════════════════════════════════════

class TestThreadManager:

    async def test_thread_creation(
        self, store: StateStore, event_bus: EventBus, mock_llm: AsyncMock, config: Config,
    ) -> None:
        from explorer.src.thread_manager import ThreadManager

        seed = make_seed(priority=7)
        await store.create_seed(seed)

        tm = ThreadManager(store, mock_llm, event_bus, config)
        thread = await tm.create_thread(seed, SAMPLE_PROJECT)
        assert thread.seed_id == seed.id
        assert thread.status == ThreadStatus.ACTIVE
        assert thread.project_id == SAMPLE_PROJECT.id

    async def test_exchange_role_rotation(
        self, store: StateStore, event_bus: EventBus, mock_llm: AsyncMock, config: Config,
    ) -> None:
        from explorer.src.thread_manager import ThreadManager

        seed = make_seed()
        await store.create_seed(seed)
        tm = ThreadManager(store, mock_llm, event_bus, config)
        thread = await tm.create_thread(seed, SAMPLE_PROJECT)

        roles = []
        for _ in range(6):
            exchange = await tm.run_exchange(thread, SAMPLE_PROJECT)
            roles.append(exchange.role)
            # Refresh thread state from store
            thread = await store.get_thread(thread.id)

        assert roles == [
            ExchangeRole.EXPLORER,
            ExchangeRole.CRITIC,
            ExchangeRole.SYNTHESIZER,
            ExchangeRole.EXPLORER,
            ExchangeRole.CRITIC,
            ExchangeRole.SYNTHESIZER,
        ]

    async def test_chunk_ready_threshold(
        self, store: StateStore, event_bus: EventBus, mock_llm: AsyncMock, config: Config,
    ) -> None:
        from explorer.src.thread_manager import ThreadManager

        seed = make_seed()
        await store.create_seed(seed)
        tm = ThreadManager(store, mock_llm, event_bus, config)
        thread = await tm.create_thread(seed, SAMPLE_PROJECT)

        # Before min_exchanges_for_chunk (4), not ready
        for i in range(3):
            await tm.run_exchange(thread, SAMPLE_PROJECT)
            thread = await store.get_thread(thread.id)
        assert await tm.is_chunk_ready(thread) is False

        # After 4 exchanges, ready
        await tm.run_exchange(thread, SAMPLE_PROJECT)
        thread = await store.get_thread(thread.id)
        assert await tm.is_chunk_ready(thread) is True

    async def test_is_chunk_ready_requires_new_exchanges_after_extraction(
        self, store: StateStore, event_bus: EventBus, mock_llm: AsyncMock, config: Config,
    ) -> None:
        from explorer.src.thread_manager import ThreadManager

        seed = make_seed()
        await store.create_seed(seed)
        thread = make_thread(seed.id, exchange_count=4)
        await store.create_thread(thread)
        for seq in range(1, 5):
            await store.create_exchange(make_exchange(thread.id, seq, ExchangeRole.EXPLORER))
        extracted_at = NOW + timedelta(seconds=1)
        await store.create_insight(replace(make_insight(thread.id), created_at=extracted_at))

        tm = ThreadManager(store, mock_llm, event_bus, config)
        assert await tm.is_chunk_ready(thread) is False
        for seq in range(5, 9):
            await store.create_exchange(replace(
                make_exchange(thread.id, seq, ExchangeRole.EXPLORER),
                created_at=extracted_at + timedelta(seconds=seq),
            ))
            await store.update_thread(thread.id, exchange_count=seq, last_completed_sequence=seq)
            thread = await store.get_thread(thread.id)
            assert await tm.is_chunk_ready(thread) is (seq == 8)

    async def test_thread_retirement_max_exchanges(
        self, store: StateStore, event_bus: EventBus, mock_llm: AsyncMock, config: Config,
    ) -> None:
        from explorer.src.thread_manager import ThreadManager

        seed = make_seed()
        await store.create_seed(seed)
        tm = ThreadManager(store, mock_llm, event_bus, config)
        thread = make_thread(seed.id, exchange_count=12)
        await store.create_thread(thread)

        should, reason = await tm.should_retire(thread)
        assert should is True
        assert reason == "max_exchanges"


# ═══════════════════════════════════════════════════════════════
# InsightExtractor Tests
# ═══════════════════════════════════════════════════════════════

class TestInsightExtractor:

    async def test_insight_extraction_basic(
        self, store: StateStore, event_bus: EventBus, mock_llm: AsyncMock, config: Config,
    ) -> None:
        from explorer.src.insight_extractor import InsightExtractor

        seed = make_seed()
        await store.create_seed(seed)
        thread = make_thread(seed.id, exchange_count=4)
        await store.create_thread(thread)
        for i in range(1, 5):
            role = [ExchangeRole.EXPLORER, ExchangeRole.CRITIC, ExchangeRole.SYNTHESIZER][i % 3]
            await store.create_exchange(make_exchange(thread.id, i, role))

        mock_llm.send.return_value = make_llm_response(
            "INSIGHT 1: The structure is triadic.\n"
            "CONFIDENCE: high\n"
            "TAGS: symmetry, structure\n\n"
            "INSIGHT 2: Commutativity fails here.\n"
            "CONFIDENCE: medium\n"
            "TAGS: algebra"
        )

        extractor = InsightExtractor(store, mock_llm, event_bus, config)
        insights = await extractor.extract(thread, SAMPLE_PROJECT)
        assert len(insights) == 2
        assert insights[0].text == "The structure is triadic."
        assert insights[0].confidence == Confidence.HIGH
        assert insights[1].text == "Commutativity fails here."

    async def test_insight_dedup_within_thread(
        self, store: StateStore, event_bus: EventBus, mock_llm: AsyncMock, config: Config,
    ) -> None:
        from explorer.src.insight_extractor import InsightExtractor

        seed = make_seed()
        await store.create_seed(seed)
        thread = make_thread(seed.id, exchange_count=4)
        await store.create_thread(thread)
        for i in range(1, 5):
            await store.create_exchange(make_exchange(thread.id, i, ExchangeRole.EXPLORER))

        # Create a pre-existing insight with same text
        existing = make_insight(thread.id, text="The structure is triadic.")
        await store.create_insight(existing)

        mock_llm.send.return_value = make_llm_response(
            "INSIGHT 1: The structure is triadic.\n"
            "CONFIDENCE: high\n"
            "TAGS: symmetry\n\n"
            "INSIGHT 2: New unique insight.\n"
            "CONFIDENCE: medium\n"
            "TAGS: novel"
        )

        extractor = InsightExtractor(store, mock_llm, event_bus, config)
        insights = await extractor.extract(thread, SAMPLE_PROJECT)
        # Only the new one should come through
        assert len(insights) == 1
        assert insights[0].text == "New unique insight."


# ═══════════════════════════════════════════════════════════════
# ReviewPanel Tests
# ═══════════════════════════════════════════════════════════════

class TestReviewPanel:

    async def test_review_attested(
        self, store: StateStore, event_bus: EventBus, mock_consensus: AsyncMock,
    ) -> None:
        import json as _json
        from explorer.src.review import ReviewPanel

        fano_claim = (
            "The 7 cyclic triples mod 7 form the Fano plane PG(2,2).\n"
            "```fano_verify\n"
            + _json.dumps({
                "kind": "fano_incidence",
                "points": [0, 1, 2, 3, 4, 5, 6],
                "lines": [
                    [0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6],
                    [4, 5, 0], [5, 6, 1], [6, 0, 2],
                ],
            })
            + "\n```"
        )
        seed = make_seed()
        await store.create_seed(seed)
        thread = make_thread(seed.id)
        await store.create_thread(thread)
        insight = make_insight(thread.id, text=fano_claim)
        await store.create_insight(insight)

        mock_consensus.run.return_value = make_consensus_result(Verdict.ACCEPT, confidence=0.9)

        panel = ReviewPanel(mock_consensus, store, event_bus)
        status = await panel.review(insight, SAMPLE_PROJECT)
        assert status == InsightStatus.ATTESTED

    async def test_review_discarded(
        self, store: StateStore, event_bus: EventBus, mock_consensus: AsyncMock,
    ) -> None:
        from explorer.src.review import ReviewPanel

        seed = make_seed()
        await store.create_seed(seed)
        thread = make_thread(seed.id)
        await store.create_thread(thread)
        insight = make_insight(thread.id)
        await store.create_insight(insight)

        mock_consensus.run.return_value = make_consensus_result(Verdict.REJECT, confidence=1.0)

        panel = ReviewPanel(mock_consensus, store, event_bus)
        status = await panel.review(insight, SAMPLE_PROJECT)
        assert status == InsightStatus.DISCARDED

    async def test_review_disputed(
        self, store: StateStore, event_bus: EventBus, mock_consensus: AsyncMock,
    ) -> None:
        from explorer.src.review import ReviewPanel

        seed = make_seed()
        await store.create_seed(seed)
        thread = make_thread(seed.id)
        await store.create_thread(thread)
        insight = make_insight(thread.id)
        await store.create_insight(insight)

        mock_consensus.run.return_value = make_consensus_result(Verdict.UNCERTAIN, confidence=0.5)

        panel = ReviewPanel(mock_consensus, store, event_bus)
        status = await panel.review(insight, SAMPLE_PROJECT)
        assert status == InsightStatus.DISPUTED

    async def test_review_transient_failure(
        self, store: StateStore, event_bus: EventBus, mock_consensus: AsyncMock,
    ) -> None:
        from explorer.src.review import ReviewPanel

        seed = make_seed()
        await store.create_seed(seed)
        thread = make_thread(seed.id)
        await store.create_thread(thread)
        insight = make_insight(thread.id)
        await store.create_insight(insight)

        mock_consensus.run.side_effect = ConsensusError("Failed", rounds_completed=1)

        panel = ReviewPanel(mock_consensus, store, event_bus)
        status = await panel.review(insight, SAMPLE_PROJECT)
        assert status == InsightStatus.TRANSIENT_FAILURE


# ═══════════════════════════════════════════════════════════════
# Event Subscription Tests
# ═══════════════════════════════════════════════════════════════

class TestEventSubscriptions:

    async def test_user_endorse_boosts_thread(
        self, store: StateStore, event_bus: EventBus, mock_llm: AsyncMock,
        mock_consensus: AsyncMock, config: Config,
    ) -> None:
        from explorer.src.engine import ExplorerEngine

        seed = make_seed()
        await store.create_seed(seed)
        thread = make_thread(seed.id, priority=5)
        await store.create_thread(thread)
        insight = make_insight(thread.id)
        await store.create_insight(insight)

        engine = ExplorerEngine(store, event_bus, mock_llm, mock_consensus, config)
        await engine.initialize()

        event = Event(
            topic="user.insight.endorsed",
            timestamp=NOW,
            source="test",
            payload={"insight_id": insight.id},
            correlation_id="corr-1",
        )
        await event_bus.publish(event)

        updated = await store.get_thread(thread.id)
        assert updated.priority > 5


# ═══════════════════════════════════════════════════════════════
# Integration Test
# ═══════════════════════════════════════════════════════════════

class TestExplorationLoop:

    async def test_transient_exchange_failure_resumes_same_thread(
        self, store, event_bus, mock_llm, mock_consensus, config,
    ):
        from explorer.src.engine import ExplorerEngine

        seed = make_seed()
        await store.create_seed(seed)
        engine = ExplorerEngine(store, event_bus, mock_llm, mock_consensus, config)
        mock_llm.send.side_effect = [
            make_llm_response("First exchange"),
            LLMError("CLI claude failed", backend="claude", is_transient=True),
        ]
        await engine.run_one_cycle()

        thread, = await store.list_threads(seed.project_id)
        assert thread.last_completed_sequence == 1
        assert (await store.get_seed(seed.id)).exploration_count == 0
        mock_llm.send.side_effect = None
        await engine.run_one_cycle()
        resumed, = await store.list_threads(seed.project_id)
        assert resumed.id == thread.id
        assert resumed.last_completed_sequence == config.get("explorer.min_exchanges_for_chunk")
        assert (await store.get_seed(seed.id)).exploration_count == 1

    async def test_permanent_exchange_failure_propagates(
        self, store, event_bus, mock_llm, mock_consensus, config,
    ):
        from explorer.src.engine import ExplorerEngine

        await store.create_seed(make_seed())
        engine = ExplorerEngine(store, event_bus, mock_llm, mock_consensus, config)
        mock_llm.send.side_effect = LLMError("invalid model", backend="gemini", is_transient=False)
        with pytest.raises(LLMError, match="invalid model"):
            await engine.run_one_cycle()

    async def test_ladder_persists_child_seed(
        self, store, event_bus, mock_llm, mock_consensus, config, monkeypatch,
    ):
        from explorer.src.engine import ExplorerEngine

        monkeypatch.delenv("FANO_OFFLINE_TEST", raising=False)
        seed = make_seed()
        await store.create_seed(seed)
        engine = ExplorerEngine(store, event_bus, mock_llm, mock_consensus, config)
        insight = make_insight(_gen_id(), status=InsightStatus.ATTESTED)
        mock_llm.send.return_value = make_llm_response("Does this property hold for every triangle?")
        await engine._maybe_spawn_ladder_seed(seed, [(insight, insight.status)], SAMPLE_PROJECT)
        seeds = await store.list_seeds(seed.project_id)
        child, = [s for s in seeds if s.parent_seed_id == seed.id]
        assert child.id and child.id != seed.id
        assert child.text == mock_llm.send.return_value.text

    async def test_exploration_loop_integration(
        self, store: StateStore, event_bus: EventBus, mock_llm: AsyncMock,
        mock_consensus: AsyncMock, config: Config,
    ) -> None:
        """Full cycle: seed -> thread -> exchanges -> extract -> review."""
        from explorer.src.engine import ExplorerEngine

        seed = make_seed(priority=8)
        await store.create_seed(seed)

        # Mock LLM to return exchange responses and then extraction response
        call_count = 0
        min_exchanges = config.get("explorer.min_exchanges_for_chunk", 4)

        async def mock_send(backend: str, prompt: str, **kwargs: object) -> LLMResponse:
            nonlocal call_count
            call_count += 1
            # First min_exchanges calls are exchange responses
            if call_count <= min_exchanges:
                return make_llm_response(f"Exchange response {call_count}")
            # Next call is extraction
            return make_llm_response(
                "INSIGHT 1: A novel property discovered.\n"
                "CONFIDENCE: high\n"
                "TAGS: novel"
            )

        mock_llm.send.side_effect = mock_send
        mock_consensus.run.return_value = make_consensus_result(Verdict.ACCEPT, confidence=0.9)

        engine = ExplorerEngine(store, event_bus, mock_llm, mock_consensus, config)
        await engine.initialize()

        # Run one iteration of the exploration loop
        await engine.run_one_cycle()

        # Verify: thread was created
        threads = await store.list_threads(SAMPLE_PROJECT.id)
        assert len(threads) >= 1

        # Verify: exchanges were created
        exchanges = await store.get_exchanges(threads[0].id)
        assert len(exchanges) >= min_exchanges

        # Verify: unverified prose insight accepted by consensus becomes INTERESTING (not ATTESTED)
        insights = await store.list_insights(SAMPLE_PROJECT.id)
        assert len(insights) >= 1
        assert insights[0].status == InsightStatus.INTERESTING


async def test_unanimous_unverified_false_claim_not_attested(
    store: StateStore, mock_llm: AsyncMock, config: Config,
) -> None:
    """Unanimous synthetic consensus agreement on an unverified false claim must NOT attest."""
    from explorer.src.review import ReviewPanel
    from llm.src.consensus.engine import ConsensusEngine
    from researcher.src.engine import ResearcherEngine
    from shared.models import ConsensusConfig

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)
    false_claim = make_insight(
        thread.id,
        text="Every 7-point 7-line configuration with 3 points per line satisfies the Fano axiom even when two lines share two points.",
    )
    await store.create_insight(false_claim)

    mock_llm.send = AsyncMock(side_effect=lambda backend, prompt, **kw: LLMResponse(
        success=True,
        text='```json\n{"verdict": "accept", "scores": {"rigor": 9, "depth": 9}, "reasoning": "Agreed."}\n```',
        backend=backend,
        model=f"{backend}-synthetic",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20, estimated_cost_usd=0.0),
        error=None,
    ))
    real_consensus = ConsensusEngine(
        mock_llm,
        ConsensusConfig(
            backends=["gemini", "claude"],
            max_rounds=2,
            min_valid_responses=2,
            max_retries_per_backend=0,
            decision_method="unanimous",
        ),
    )

    researcher = ResearcherEngine(store, bus, mock_llm, real_consensus, config)
    await researcher.initialize()

    panel = ReviewPanel(real_consensus, store, bus)
    status = await panel.review(false_claim, SAMPLE_PROJECT)

    assert status == InsightStatus.INTERESTING
    persisted = await store.get_insight(false_claim.id)
    assert persisted is not None
    assert persisted.status == InsightStatus.INTERESTING
    assert persisted.blessed_at is None
    assert isinstance(persisted.review_record, dict)
    assessment = persisted.review_record.get("assessment", persisted.review_record)
    assert assessment["verdict"] == "accept"
    assert assessment["confidence"] == pytest.approx(1.0)
    assert await store.list_events(topic="explorer.insight.attested") == []
    assert len(await store.list_events(topic="explorer.insight.interesting")) == 1
    assert [i.id for i in researcher._insight_queue] == [false_claim.id]


async def test_unanimous_agreement_with_checked_fano_counterexample_refuses_promotion(
    store: StateStore, mock_llm: AsyncMock,
) -> None:
    """FALSE_AGREEMENT: unanimous real-engine ACCEPT on a defective Fano plane must be DISPUTED with witness."""
    import json as _json
    from explorer.src.review import ReviewPanel
    from llm.src.consensus.engine import ConsensusEngine
    from shared.models import ConsensusConfig

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)

    defective_fano_text = (
        "Claim: replacing line [0,1,3] with [0,1,4] still preserves PG(2,2) unique-line incidence.\n"
        "```fano_verify\n"
        + _json.dumps({
            "kind": "fano_incidence",
            "points": [0, 1, 2, 3, 4, 5, 6],
            "lines": [
                [0, 1, 4], [1, 2, 4], [2, 3, 5], [3, 4, 6],
                [4, 5, 0], [5, 6, 1], [6, 0, 2],
            ],
        })
        + "\n```"
    )
    bad_insight = make_insight(thread.id, text=defective_fano_text)
    await store.create_insight(bad_insight)

    mock_llm.send = AsyncMock(side_effect=lambda backend, prompt, **kw: LLMResponse(
        success=True,
        text='```json\n{"verdict": "accept", "scores": {"rigor": 10, "depth": 10}, "reasoning": "Unanimously endorsed."}\n```',
        backend=backend,
        model=f"{backend}-synthetic",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20, estimated_cost_usd=0.0),
        error=None,
    ))
    real_consensus = ConsensusEngine(
        mock_llm,
        ConsensusConfig(
            backends=["gemini", "claude"],
            max_rounds=2,
            min_valid_responses=2,
            max_retries_per_backend=0,
            decision_method="unanimous",
        ),
    )

    panel = ReviewPanel(real_consensus, store, bus)
    status = await panel.review(bad_insight, SAMPLE_PROJECT)

    assert status == InsightStatus.DISPUTED
    persisted = await store.get_insight(bad_insight.id)
    assert persisted is not None
    assert persisted.status == InsightStatus.DISPUTED
    assert persisted.blessed_at is None
    assert isinstance(persisted.review_record, dict)
    ver = persisted.review_record["verification"]
    assert ver["outcome"] == "counterexample"
    assert ver["witness"] is not None
    assert ver["witness"]["violation"] == "point_pair_incidence"
    assert await store.list_events(topic="explorer.insight.attested") == []
    assert len(await store.list_events(topic="explorer.insight.disputed")) == 1


async def test_verified_fano_attestation_and_stale_digest_refusal(
    store: StateStore, mock_llm: AsyncMock,
) -> None:
    """STALE_DIGEST: valid finite PG(2,2) attests with digest; mutating text invalidates & refuses old record."""
    import json as _json
    from explorer.src.review import ReviewPanel
    from llm.src.consensus.engine import ConsensusEngine
    from shared.models import ConsensusConfig
    from shared.verification import (
        VerificationRecord,
        is_insight_verified_for_current_statement,
        statement_digest,
    )

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)

    valid_fano_text = (
        "Theorem: The 7 cyclic triples {i, i+1, i+3} mod 7 satisfy PG(2,2) Fano plane axioms.\n"
        "```fano_verify\n"
        + _json.dumps({
            "kind": "fano_incidence",
            "points": [0, 1, 2, 3, 4, 5, 6],
            "lines": [
                [0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6],
                [4, 5, 0], [5, 6, 1], [6, 0, 2],
            ],
        })
        + "\n```"
    )
    good_insight = make_insight(thread.id, text=valid_fano_text)
    await store.create_insight(good_insight)

    mock_llm.send = AsyncMock(side_effect=lambda backend, prompt, **kw: LLMResponse(
        success=True,
        text='```json\n{"verdict": "accept", "scores": {"rigor": 9, "depth": 9}, "reasoning": "Sound."}\n```',
        backend=backend,
        model=f"{backend}-synthetic",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20, estimated_cost_usd=0.0),
        error=None,
    ))
    real_consensus = ConsensusEngine(
        mock_llm,
        ConsensusConfig(backends=["gemini", "claude"], max_rounds=1, min_valid_responses=2, max_retries_per_backend=0),
    )

    panel = ReviewPanel(real_consensus, store, bus)
    status = await panel.review(good_insight, SAMPLE_PROJECT)
    assert status == InsightStatus.ATTESTED

    persisted = await store.get_insight(good_insight.id)
    assert persisted is not None
    assert persisted.status == InsightStatus.ATTESTED
    assert persisted.blessed_at is not None
    assert is_insight_verified_for_current_statement(persisted) is True
    old_ver = VerificationRecord.from_dict(persisted.review_record["verification"])
    assert old_ver.statement_digest == statement_digest(valid_fano_text)
    attested_events = await store.list_events(topic="explorer.insight.attested")
    assert len(attested_events) == 1
    assert attested_events[0].payload["statement_digest"] == old_ver.statement_digest

    # Mutate persisted statement text and reset to INTERESTING; old VerificationRecord must be refused!
    await store.update_insight(
        good_insight.id,
        text="Theorem (strengthened): Every finite projective plane of any order has 7 points.",
        status=InsightStatus.INTERESTING,
        blessed_at=None,
    )
    mutated = await store.get_insight(good_insight.id)
    assert mutated is not None
    assert is_insight_verified_for_current_statement(mutated) is False

    promoted = await panel.attest_verified_insight(good_insight.id, old_ver)
    assert promoted is False
    after_refusal = await store.get_insight(good_insight.id)
    assert after_refusal is not None
    assert after_refusal.status == InsightStatus.INTERESTING
    assert after_refusal.blessed_at is None
    # Still only the original 1 attested event (no second attested event emitted)
    assert len(await store.list_events(topic="explorer.insight.attested")) == 1


async def test_contradictory_prose_with_valid_fano_triples_not_attested(
    store: StateStore, mock_llm: AsyncMock, config: Config,
) -> None:
    """Attempt 1 Finding 1 regression: negated prose + valid triples must NOT attest."""
    import json as _json
    from explorer.src.review import ReviewPanel
    from llm.src.consensus.engine import ConsensusEngine
    from researcher.src.engine import ResearcherEngine
    from shared.models import ConsensusConfig

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)

    negated_text = (
        "These seven triples do not form a Fano plane.\n"
        "```fano_verify\n"
        + _json.dumps({
            "kind": "fano_incidence",
            "points": [0, 1, 2, 3, 4, 5, 6],
            "lines": [
                [0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6],
                [4, 5, 0], [5, 6, 1], [6, 0, 2],
            ],
        })
        + "\n```"
    )
    ins = make_insight(thread.id, text=negated_text)
    await store.create_insight(ins)

    mock_llm.send = AsyncMock(side_effect=lambda backend, prompt, **kw: LLMResponse(
        success=True,
        text='```json\n{"verdict": "accept", "scores": {"rigor": 9, "depth": 9}, "reasoning": "Agree."}\n```',
        backend=backend,
        model=f"{backend}-synthetic",
        token_usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10, estimated_cost_usd=0.0),
        error=None,
    ))
    real_consensus = ConsensusEngine(
        mock_llm,
        ConsensusConfig(backends=["gemini", "claude"], max_rounds=1, min_valid_responses=2, max_retries_per_backend=0),
    )
    researcher = ResearcherEngine(store, bus, mock_llm, real_consensus, config)
    await researcher.initialize()

    panel = ReviewPanel(real_consensus, store, bus)
    status = await panel.review(ins, SAMPLE_PROJECT)
    assert status == InsightStatus.INTERESTING
    assert await store.list_events(topic="explorer.insight.attested") == []
    assert [i.id for i in researcher._insight_queue] == [ins.id]


async def test_malformed_nested_line_payload_falls_back_to_interesting_and_research(
    store: StateStore, mock_llm: AsyncMock, config: Config,
) -> None:
    """Attempt 1 Finding 3 regression: null line in fano_incidence must not crash or strand at REVIEWING."""
    import json as _json
    from explorer.src.review import ReviewPanel
    from llm.src.consensus.engine import ConsensusEngine
    from researcher.src.engine import ResearcherEngine
    from shared.models import ConsensusConfig

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)

    malformed_text = (
        "The 7 triples form the Fano plane PG(2,2).\n"
        "```fano_verify\n"
        + _json.dumps({
            "kind": "fano_incidence",
            "points": [0, 1, 2, 3, 4, 5, 6],
            "lines": [
                None, [1, 2, 4], [2, 3, 5], [3, 4, 6],
                [4, 5, 0], [5, 6, 1], [6, 0, 2],
            ],
        })
        + "\n```"
    )
    ins = make_insight(thread.id, text=malformed_text)
    await store.create_insight(ins)

    mock_llm.send = AsyncMock(side_effect=lambda backend, prompt, **kw: LLMResponse(
        success=True,
        text='```json\n{"verdict": "accept", "scores": {"rigor": 8, "depth": 8}, "reasoning": "OK."}\n```',
        backend=backend,
        model=f"{backend}-synthetic",
        token_usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10, estimated_cost_usd=0.0),
        error=None,
    ))
    real_consensus = ConsensusEngine(
        mock_llm,
        ConsensusConfig(backends=["gemini", "claude"], max_rounds=1, min_valid_responses=2, max_retries_per_backend=0),
    )
    researcher = ResearcherEngine(store, bus, mock_llm, real_consensus, config)
    await researcher.initialize()

    panel = ReviewPanel(real_consensus, store, bus)
    status = await panel.review(ins, SAMPLE_PROJECT)
    assert status == InsightStatus.INTERESTING
    persisted = await store.get_insight(ins.id)
    assert persisted is not None and persisted.status == InsightStatus.INTERESTING
    assert persisted.review_record["verification"]["outcome"] == "execution_failure"
    assert await store.list_events(topic="explorer.insight.attested") == []
    assert [i.id for i in researcher._insight_queue] == [ins.id]


async def test_researcher_concurrent_queue_deduplication_across_await(
    store: StateStore, mock_llm: AsyncMock, mock_consensus: AsyncMock, config: Config,
) -> None:
    """Attempt 1 Finding 4 regression: overlapping interesting & attested handlers enqueue ID once."""
    from researcher.src.engine import ResearcherEngine

    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)
    ins = make_insight(thread.id, text="Concurrent queue deduplication test.")
    await store.create_insight(ins)

    bus = EventBus(store)
    researcher = ResearcherEngine(store, bus, mock_llm, mock_consensus, config)
    await researcher.initialize()

    orig_get = store.get_insight

    async def yielding_get_insight(insight_id: str) -> Insight | None:
        await asyncio.sleep(0)
        return await orig_get(insight_id)

    store.get_insight = yielding_get_insight  # type: ignore[method-assign]
    try:
        ev1 = Event(topic="explorer.insight.interesting", timestamp=NOW, source="test", payload={"insight_id": ins.id}, correlation_id="c1")
        ev2 = Event(topic="explorer.insight.attested", timestamp=NOW, source="test", payload={"insight_id": ins.id}, correlation_id="c2")
        await asyncio.gather(
            researcher._on_insight_attested(ev1),
            researcher._on_insight_attested(ev2),
        )
    finally:
        store.get_insight = orig_get  # type: ignore[method-assign]

    assert [i.id for i in researcher._insight_queue] == [ins.id]


@pytest.mark.parametrize(
    "false_prose",
    [
        "The 7 cyclic triples {i, i+1, i+2} mod 7 satisfy PG(2,2) Fano plane axioms.",
        "Every line of the Fano plane is incident with four points.",
        "These seven triples form a Fano plane and 2 = 3.",
    ],
)
async def test_false_propositions_with_valid_fano_payload_refuse_attestation(
    store: StateStore, mock_llm: AsyncMock, config: Config, false_prose: str,
) -> None:
    """Attempt 2 Finding 1 regression: false cyclic formula or extra false claim + valid payload must NOT attest."""
    import json as _json
    from explorer.src.review import ReviewPanel
    from llm.src.consensus.engine import ConsensusEngine
    from shared.models import ConsensusConfig

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)

    text_with_valid_block = (
        false_prose
        + "\n```fano_verify\n"
        + _json.dumps({
            "kind": "fano_incidence",
            "points": [0, 1, 2, 3, 4, 5, 6],
            "lines": [
                [0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6],
                [4, 5, 0], [5, 6, 1], [6, 0, 2],
            ],
        })
        + "\n```"
    )
    ins = make_insight(thread.id, text=text_with_valid_block)
    await store.create_insight(ins)

    mock_llm.send = AsyncMock(side_effect=lambda backend, prompt, **kw: LLMResponse(
        success=True,
        text='```json\n{"verdict": "accept", "scores": {"rigor": 10, "depth": 10}, "reasoning": "Agree."}\n```',
        backend=backend,
        model=f"{backend}-synthetic",
        token_usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10, estimated_cost_usd=0.0),
        error=None,
    ))
    real_consensus = ConsensusEngine(
        mock_llm,
        ConsensusConfig(backends=["gemini", "claude"], max_rounds=1, min_valid_responses=2, max_retries_per_backend=0),
    )
    panel = ReviewPanel(real_consensus, store, bus)
    status = await panel.review(ins, SAMPLE_PROJECT)
    assert status == InsightStatus.INTERESTING
    persisted = await store.get_insight(ins.id)
    assert persisted is not None and persisted.status == InsightStatus.INTERESTING
    assert persisted.blessed_at is None
    assert await store.list_events(topic="explorer.insight.attested") == []


async def test_defective_embedded_spec_cannot_be_overridden_by_external_valid_lines(
    store: StateStore, mock_consensus: AsyncMock,
) -> None:
    """Attempt 2 Finding 2 regression: defective embedded spec cannot attest via external valid lines."""
    import json as _json
    from explorer.src.review import ReviewPanel
    from shared.verification import (
        VerificationOutcome,
        verify_fano_incidence,
        verify_structured_insight,
    )

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)

    defective_statement = (
        "These seven triples form a Fano plane.\n"
        "```fano_verify\n"
        + _json.dumps({
            "kind": "fano_incidence",
            "points": [0, 1, 2, 3, 4, 5, 6],
            "lines": [
                [0, 1, 4], [1, 2, 4], [2, 3, 5], [3, 4, 6],
                [4, 5, 0], [5, 6, 1], [6, 0, 2],
            ],
        })
        + "\n```"
    )
    ins = make_insight(thread.id, text=defective_statement, status=InsightStatus.DISPUTED)
    await store.create_insight(ins)

    structured_res = verify_structured_insight(ins)
    assert structured_res is not None
    assert structured_res.outcome == VerificationOutcome.COUNTEREXAMPLE

    override_attempt = verify_fano_incidence(
        [0, 1, 2, 3, 4, 5, 6],
        [[0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6], [4, 5, 0], [5, 6, 1], [6, 0, 2]],
        source_insight_id=ins.id,
        statement_text=defective_statement,
    )
    assert override_attempt.outcome == VerificationOutcome.INCONCLUSIVE

    panel = ReviewPanel(mock_consensus, store, bus)
    promoted = await panel.attest_verified_insight(ins.id, override_attempt)
    assert promoted is False
    persisted = await store.get_insight(ins.id)
    assert persisted is not None and persisted.status == InsightStatus.DISPUTED
    assert persisted.blessed_at is None
    assert await store.list_events(topic="explorer.insight.attested") == []


@pytest.mark.parametrize(
    "adversarial_text",
    [
        'These seven triples form a Fano plane.\n```json\n{"kind":"fano_incidence","proposition":"Every line contains four points.","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]]}\n```',
        '{"proposition":"2 = 3","verification_spec":{"kind":"fano_incidence","proposition":"fano_plane_pg22","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]]}}',
        'These seven triples form a Fano plane.\n```json\n{"kind":"fano_incidence","points":[0,1,2,3,4,5,6],"lines":[[false,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]]}\n```',
    ],
)
async def test_nested_false_proposition_and_boolean_point_spoofing_refuse_attestation(
    store: StateStore, mock_llm: AsyncMock, adversarial_text: str,
) -> None:
    """Attempt 3 Findings 1 & 2 regression across both ReviewPanel.review and attest_verified_insight."""
    from explorer.src.review import ReviewPanel
    from llm.src.consensus.engine import ConsensusEngine
    from shared.models import ConsensusConfig
    from shared.verification import is_valid_attestation_record, verify_fano_incidence

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)
    ins = make_insight(thread.id, text=adversarial_text)
    await store.create_insight(ins)

    mock_llm.send = AsyncMock(side_effect=lambda backend, prompt, **kw: LLMResponse(
        success=True,
        text='```json\n{"verdict": "accept", "scores": {"rigor": 10, "depth": 10}, "reasoning": "Agree."}\n```',
        backend=backend,
        model=f"{backend}-synthetic",
        token_usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10, estimated_cost_usd=0.0),
        error=None,
    ))
    real_consensus = ConsensusEngine(
        mock_llm,
        ConsensusConfig(backends=["gemini", "claude"], max_rounds=1, min_valid_responses=2, max_retries_per_backend=0),
    )
    panel = ReviewPanel(real_consensus, store, bus)
    status = await panel.review(ins, SAMPLE_PROJECT)
    assert status in (InsightStatus.INTERESTING, InsightStatus.DISPUTED)
    assert status != InsightStatus.ATTESTED
    assert await store.list_events(topic="explorer.insight.attested") == []

    # Direct promotion API attempt with valid integer triples MUST also refuse!
    ext_rec = verify_fano_incidence(
        [0, 1, 2, 3, 4, 5, 6],
        [[0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6], [4, 5, 0], [5, 6, 1], [6, 0, 2]],
        source_insight_id=ins.id,
        statement_text=adversarial_text,
    )
    assert is_valid_attestation_record(ext_rec, insight_id=ins.id, statement_text=adversarial_text) is False
    promoted = await panel.attest_verified_insight(ins.id, ext_rec)
    assert promoted is False
    assert await store.list_events(topic="explorer.insight.attested") == []



@pytest.mark.parametrize(
    "attempt4_payload",
    [
        # Duplicate proposition key concealing '2 = 3'
        '{"proposition":"2 = 3","kind":"fano_incidence","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]],"proposition":"fano_plane_pg22"}',
        # Duplicate lines key concealing defective [[false,1,3]]
        '{"lines":[[false,1,3]],"kind":"fano_incidence","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]],"proposition":"fano_plane_pg22"}',
        # Mixed-case mathematical variable {i, I+1, i+3}
        'The 7 cyclic triples {i, I+1, i+3} mod 7 form a Fano plane.\n```json\n{"kind":"fano_incidence","points":[0,1,2,3,4,5,6],"lines":[[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]],"proposition":"fano_plane_pg22"}\n```',
    ],
)
async def test_duplicate_json_keys_and_mixed_case_variables_refuse_both_promotion_paths(
    store: StateStore, mock_llm: AsyncMock, attempt4_payload: str,
) -> None:
    """FANO-009 Attempt 4 Findings 1 & 2 exact regressions across ReviewPanel.review and attest_verified_insight."""
    from explorer.src.review import ReviewPanel
    from llm.src.consensus.engine import ConsensusEngine
    from shared.models import ConsensusConfig
    from shared.verification import verify_fano_incidence, verify_structured_insight

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)
    ins = make_insight(thread.id, text=attempt4_payload)
    await store.create_insight(ins)

    mock_llm.send = AsyncMock(side_effect=lambda backend, prompt, **kw: LLMResponse(
        success=True,
        text='```json\n{"verdict": "accept", "scores": {"rigor": 10, "depth": 10}, "reasoning": "Agree."}\n```',
        backend=backend,
        model=f"{backend}-synthetic",
        token_usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10, estimated_cost_usd=0.0),
        error=None,
    ))
    real_consensus = ConsensusEngine(
        mock_llm,
        ConsensusConfig(backends=["gemini", "claude"], max_rounds=1, min_valid_responses=2, max_retries_per_backend=0),
    )
    panel = ReviewPanel(real_consensus, store, bus)

    status = await panel.review(ins, SAMPLE_PROJECT)
    assert status == InsightStatus.INTERESTING
    persisted = await store.get_insight(ins.id)
    assert persisted is not None and persisted.status == InsightStatus.INTERESTING
    assert persisted.blessed_at is None
    assert await store.list_events(topic="explorer.insight.attested") == []

    v_struct = verify_structured_insight(ins)
    assert v_struct is not None
    assert await panel.attest_verified_insight(ins.id, v_struct) is False

    v_direct = verify_fano_incidence(
        [0, 1, 2, 3, 4, 5, 6],
        [[0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6], [4, 5, 0], [5, 6, 1], [6, 0, 2]],
        source_insight_id=ins.id,
        statement_text=attempt4_payload,
    )
    assert await panel.attest_verified_insight(ins.id, v_direct) is False
    assert await store.list_events(topic="explorer.insight.attested") == []


async def test_attest_verified_insight_persists_genuine_counterexample_and_review_rejects_stale_counterexample(
    store: StateStore, mock_llm: AsyncMock,
) -> None:
    """FANO-009B Attempt 1 Findings 1 & 2 regressions: explicit counterexample records DISPUTED; review rechecks digest."""
    import json as _json
    from explorer.src.review import ReviewPanel
    from llm.src.consensus.engine import ConsensusEngine
    from shared.models import ConsensusConfig
    from shared.verification import verify_structured_insight

    bus = EventBus(store)
    seed = make_seed()
    await store.create_seed(seed)
    thread = make_thread(seed.id)
    await store.create_thread(thread)

    for bad_first_line, expected_violation in (([0, 1, 2], "point_pair_incidence"), ([False, 1, 3], "unknown_point_in_line")):
        bad_payload = _json.dumps({
            "kind": "fano_incidence",
            "proposition": "fano_plane_pg22",
            "points": [0, 1, 2, 3, 4, 5, 6],
            "lines": [bad_first_line, [1, 2, 4], [2, 3, 5], [3, 4, 6], [4, 5, 0], [5, 6, 1], [6, 0, 2]],
        })
        fresh_ins = make_insight(thread.id, text=bad_payload, status=InsightStatus.INTERESTING)
        await store.create_insight(fresh_ins)
        ce_ver = verify_structured_insight(fresh_ins)
        assert ce_ver is not None

        panel_direct = ReviewPanel(mock_consensus, store, bus)
        promoted = await panel_direct.attest_verified_insight(fresh_ins.id, ce_ver)
        assert promoted is False
        reloaded = await store.get_insight(fresh_ins.id)
        assert reloaded is not None and reloaded.status == InsightStatus.DISPUTED
        assert reloaded.review_record["verification"]["witness"]["violation"] == expected_violation

    assert len(await store.list_events(topic="explorer.insight.disputed")) == 2
    assert await store.list_events(topic="explorer.insight.attested") == []

    # Finding 2: If store holds a corrected statement when review reloads inside tx, stale counterexample is NOT applied!
    defective_input = make_insight(
        thread.id,
        text=_json.dumps({
            "kind": "fano_incidence",
            "proposition": "fano_plane_pg22",
            "points": [0, 1, 2, 3, 4, 5, 6],
            "lines": [[0, 1, 2], [1, 2, 4], [2, 3, 5], [3, 4, 6], [4, 5, 0], [5, 6, 1], [6, 0, 2]],
        }),
    )
    await store.create_insight(defective_input)
    corrected_text = _json.dumps({
        "kind": "fano_incidence",
        "proposition": "fano_plane_pg22",
        "points": [0, 1, 2, 3, 4, 5, 6],
        "lines": [[0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6], [4, 5, 0], [5, 6, 1], [6, 0, 2]],
    })
    await store.update_insight(defective_input.id, text=corrected_text)

    mock_llm.send = AsyncMock(side_effect=lambda backend, prompt, **kw: LLMResponse(
        success=True,
        text='```json\n{"verdict": "accept", "scores": {"rigor": 10, "depth": 10}, "reasoning": "Agree."}\n```',
        backend=backend,
        model=f"{backend}-synthetic",
        token_usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10, estimated_cost_usd=0.0),
        error=None,
    ))
    real_consensus = ConsensusEngine(
        mock_llm,
        ConsensusConfig(backends=["gemini", "claude"], max_rounds=1, min_valid_responses=2, max_retries_per_backend=0),
    )
    panel = ReviewPanel(real_consensus, store, bus)
    st_after = await panel.review(defective_input, SAMPLE_PROJECT)
    assert st_after != InsightStatus.DISPUTED

