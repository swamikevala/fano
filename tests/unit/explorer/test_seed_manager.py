"""Tests for SeedManager."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest
from ulid import ULID

from explorer.src.seed_manager import SeedManager
from shared.config import Config
from shared.models import (
    Confidence,
    EvaluationCriterion,
    Event,
    Project,
    ProjectStatus,
    ResearchDomain,
    Seed,
    SeedModification,
    SeedStatus,
    SeedType,
)


def _gen_id() -> str:
    return str(ULID())


NOW = datetime.now(timezone.utc)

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


def make_project(require_approval: bool = False) -> Project:
    return Project(
        id=SAMPLE_PROJECT.id,
        owner_id=SAMPLE_PROJECT.owner_id,
        name=SAMPLE_PROJECT.name,
        goal=SAMPLE_PROJECT.goal,
        context=SAMPLE_PROJECT.context,
        evaluation_criteria=SAMPLE_PROJECT.evaluation_criteria,
        exploration_guidance=SAMPLE_PROJECT.exploration_guidance,
        document_guidance=SAMPLE_PROJECT.document_guidance,
        seed_modification_enabled=SAMPLE_PROJECT.seed_modification_enabled,
        seed_modification_require_approval=require_approval,
        research_domains=SAMPLE_PROJECT.research_domains,
        status=SAMPLE_PROJECT.status,
        created_at=NOW,
        updated_at=NOW,
    )


def make_seed(
    priority: int = 7,
    exploration_count: int = 0,
    status: SeedStatus = SeedStatus.ACTIVE,
) -> Seed:
    return Seed(
        id=_gen_id(),
        project_id=SAMPLE_PROJECT.id,
        text=f"Seed hypothesis (priority={priority})",
        type=SeedType.CONJECTURE,
        priority=priority,
        tags=["test"],
        confidence=Confidence.MEDIUM,
        source="test",
        notes=None,
        status=status,
        parent_seed_id=None,
        modification_reason=None,
        exploration_count=exploration_count,
        created_at=NOW,
        updated_at=NOW,
    )


def make_modification(seed: Seed, status: str = "pending") -> SeedModification:
    return SeedModification(
        id=_gen_id(),
        seed_id=seed.id,
        original_text=seed.text,
        proposed_text="Refined hypothesis",
        reasoning="Better formulation",
        proposing_thread_id=_gen_id(),
        agreement_ratio=0.9,
        status=status,
        child_seed_id=None,
        created_at=NOW,
        resolved_at=None,
    )


def make_event(topic: str, payload: dict) -> Event:
    return Event(
        topic=topic,
        timestamp=NOW,
        source="test",
        payload=payload,
        correlation_id=_gen_id(),
    )


@pytest.fixture
def config() -> Config:
    return make_config()


@pytest.fixture
def store() -> MagicMock:
    mock_store = MagicMock()
    mock_store.list_seeds = AsyncMock()
    mock_store.get_seed = AsyncMock()
    mock_store.update_seed = AsyncMock()
    mock_store.get_project = AsyncMock()
    mock_store.create_seed_modification = AsyncMock()
    mock_store.update_seed_modification = AsyncMock()
    mock_store.get_seed_modification = AsyncMock()
    mock_store.create_seed = AsyncMock()
    return mock_store


@pytest.fixture
def event_bus() -> MagicMock:
    mock_bus = MagicMock()
    mock_bus.publish = AsyncMock()
    return mock_bus


class TestSeedManager:

    async def test_select_next_seed_selects_highest_priority_active_below_max(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        exhausted = make_seed(priority=10, exploration_count=3)
        selected_seed = make_seed(priority=9, exploration_count=2)
        lower_priority = make_seed(priority=4, exploration_count=0)
        store.list_seeds.return_value = [exhausted, selected_seed, lower_priority]

        manager = SeedManager(store, event_bus, config)

        result = await manager.select_next_seed(SAMPLE_PROJECT.id)

        assert result == selected_seed
        store.list_seeds.assert_awaited_once_with(SAMPLE_PROJECT.id, status=SeedStatus.ACTIVE)

    async def test_select_next_seed_returns_none_when_all_seeds_are_exhausted(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        store.list_seeds.return_value = [
            make_seed(priority=10, exploration_count=3),
            make_seed(priority=8, exploration_count=4),
        ]

        manager = SeedManager(store, event_bus, config)

        result = await manager.select_next_seed(SAMPLE_PROJECT.id)

        assert result is None

    @pytest.mark.parametrize(
        ("starting_count", "expected_status"),
        [
            (1, None),
            (2, SeedStatus.EXPLORED),
        ],
    )
    async def test_record_exploration_updates_count_and_status_when_needed(
        self,
        store: MagicMock,
        event_bus: MagicMock,
        config: Config,
        starting_count: int,
        expected_status: SeedStatus | None,
    ) -> None:
        seed = make_seed(exploration_count=starting_count)
        store.get_seed.return_value = seed

        manager = SeedManager(store, event_bus, config)

        await manager.record_exploration(seed.id)

        expected_updates: dict[str, int | SeedStatus] = {"exploration_count": starting_count + 1}
        if expected_status is not None:
            expected_updates["status"] = expected_status
        store.update_seed.assert_awaited_once_with(seed.id, **expected_updates)

    async def test_record_exploration_returns_when_seed_is_missing(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        store.get_seed.return_value = None
        manager = SeedManager(store, event_bus, config)

        await manager.record_exploration(_gen_id())

        store.update_seed.assert_not_awaited()

    async def test_propose_modification_rejects_when_agreement_below_threshold(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        seed = make_seed()
        manager = SeedManager(store, event_bus, config)

        result = await manager.propose_modification(
            seed=seed,
            proposed_text="Refined hypothesis",
            reasoning="Better formulation",
            proposing_thread_id=_gen_id(),
            agreement_ratio=0.65,
        )

        assert result.status == "rejected"
        assert result.resolved_at is not None
        store.create_seed_modification.assert_awaited_once_with(result)
        event_bus.publish.assert_not_awaited()
        store.get_project.assert_not_awaited()

    async def test_propose_modification_creates_pending_and_publishes_when_approval_required(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        seed = make_seed()
        store.get_project.return_value = make_project(require_approval=True)
        manager = SeedManager(store, event_bus, config)

        result = await manager.propose_modification(
            seed=seed,
            proposed_text="Refined hypothesis",
            reasoning="Better formulation",
            proposing_thread_id=_gen_id(),
            agreement_ratio=0.66,
        )

        assert result.status == "pending"
        assert result.resolved_at is None
        store.create_seed_modification.assert_awaited_once_with(result)
        event_bus.publish.assert_awaited_once()
        published_event = event_bus.publish.await_args.args[0]
        assert published_event.topic == "explorer.seed.modification.proposed"
        assert published_event.source == "explorer.seed_manager"
        assert published_event.payload == {"modification_id": result.id, "seed_id": seed.id}
        assert published_event.timestamp.tzinfo is not None

    async def test_propose_modification_auto_approves_when_project_does_not_require_it(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        seed = make_seed()
        pending_modification = make_modification(seed)
        approved_modification = SeedModification(
            id=pending_modification.id,
            seed_id=pending_modification.seed_id,
            original_text=pending_modification.original_text,
            proposed_text=pending_modification.proposed_text,
            reasoning=pending_modification.reasoning,
            proposing_thread_id=pending_modification.proposing_thread_id,
            agreement_ratio=pending_modification.agreement_ratio,
            status="approved",
            child_seed_id=_gen_id(),
            created_at=pending_modification.created_at,
            resolved_at=NOW,
        )
        store.get_project.return_value = make_project(require_approval=False)
        manager = SeedManager(store, event_bus, config)
        manager.approve_modification = AsyncMock(return_value=approved_modification)

        result = await manager.propose_modification(
            seed=seed,
            proposed_text=pending_modification.proposed_text,
            reasoning=pending_modification.reasoning,
            proposing_thread_id=pending_modification.proposing_thread_id,
            agreement_ratio=pending_modification.agreement_ratio,
        )

        assert result == approved_modification
        store.create_seed_modification.assert_awaited_once()
        manager.approve_modification.assert_awaited_once()
        approve_args = manager.approve_modification.await_args.args
        assert approve_args[0] == seed.id
        assert isinstance(approve_args[1], SeedModification)
        assert approve_args[1].status == "pending"
        event_bus.publish.assert_not_awaited()

    async def test_approve_modification_evolves_seed_creates_child_and_updates_modification(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        seed = make_seed(priority=8)
        modification = make_modification(seed)
        approved_modification = SeedModification(
            id=modification.id,
            seed_id=modification.seed_id,
            original_text=modification.original_text,
            proposed_text=modification.proposed_text,
            reasoning=modification.reasoning,
            proposing_thread_id=modification.proposing_thread_id,
            agreement_ratio=modification.agreement_ratio,
            status="approved",
            child_seed_id=_gen_id(),
            created_at=modification.created_at,
            resolved_at=NOW,
        )
        store.get_seed.side_effect = [seed, seed]
        store.get_seed_modification.return_value = approved_modification
        manager = SeedManager(store, event_bus, config)

        result = await manager.approve_modification(seed.id, modification)

        assert result == approved_modification
        store.update_seed.assert_awaited_once_with(seed.id, status=SeedStatus.EVOLVED)
        store.create_seed.assert_awaited_once()
        child_seed = store.create_seed.await_args.args[0]
        assert isinstance(child_seed, Seed)
        assert child_seed.project_id == seed.project_id
        assert child_seed.text == modification.proposed_text
        assert child_seed.priority == seed.priority
        assert child_seed.status == SeedStatus.ACTIVE
        assert child_seed.parent_seed_id == seed.id
        assert child_seed.modification_reason == modification.reasoning
        assert child_seed.source == "seed_modification"
        store.update_seed_modification.assert_awaited_once_with(
            modification.id,
            status="approved",
            child_seed_id=child_seed.id,
            resolved_at=ANY,
        )

    async def test_handle_user_event_creates_seed(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        seed = make_seed()
        manager = SeedManager(store, event_bus, config)

        await manager.handle_user_event(make_event("user.seed.created", {"seed": seed}))

        store.create_seed.assert_awaited_once_with(seed)

    async def test_handle_user_event_prioritizes_seed(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        seed = make_seed()
        manager = SeedManager(store, event_bus, config)

        await manager.handle_user_event(
            make_event("user.seed.prioritized", {"seed_id": seed.id, "priority": 9})
        )

        store.update_seed.assert_awaited_once_with(seed.id, priority=9)

    async def test_handle_user_event_retires_seed(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        seed = make_seed()
        manager = SeedManager(store, event_bus, config)

        await manager.handle_user_event(make_event("user.seed.retired", {"seed_id": seed.id}))

        store.update_seed.assert_awaited_once_with(seed.id, status=SeedStatus.RETIRED)

    async def test_handle_user_event_approves_modification(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        seed = make_seed()
        modification = make_modification(seed)
        store.get_seed_modification.return_value = modification
        manager = SeedManager(store, event_bus, config)
        manager.approve_modification = AsyncMock(return_value=modification)

        await manager.handle_user_event(
            make_event(
                "user.seed.modification.approved",
                {"seed_id": seed.id, "modification_id": modification.id},
            )
        )

        store.get_seed_modification.assert_awaited_once_with(modification.id)
        manager.approve_modification.assert_awaited_once_with(seed.id, modification)

    async def test_handle_user_event_rejects_modification(
        self, store: MagicMock, event_bus: MagicMock, config: Config,
    ) -> None:
        modification = make_modification(make_seed())
        manager = SeedManager(store, event_bus, config)

        await manager.handle_user_event(
            make_event(
                "user.seed.modification.rejected",
                {"modification_id": modification.id},
            )
        )

        store.update_seed_modification.assert_awaited_once_with(modification.id, status="rejected")
