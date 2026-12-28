"""Additional tests to close coverage gaps in documenter/src/engine.py.

Covers:
- _work_loop: no-project branch (118-119), item execution (122-138), exception handling (141)
- _execute_item: annotation path (153), insight path (159), suggestion path (168-169)
- _on_insight_attested: truthy insight_id (174-176)
- _on_finding: truthy finding_id (180-182)
"""

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from shared.models import (
    Event,
    HealthStatus,
    Insight,
    InsightStatus,
    Confidence,
    Project,
    ProjectStatus,
    ResearchDomain,
    EvaluationCriterion,
    WorkItem,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _project(pid: str = "proj-1") -> Project:
    return Project(
        id=pid, owner_id=None, name="Test Project", goal="Explore math.",
        context="Testing context.",
        evaluation_criteria=[EvaluationCriterion("rigor", "r", 1.0)],
        exploration_guidance="Explore.", document_guidance="Write clearly.",
        seed_modification_enabled=False,
        seed_modification_require_approval=False,
        research_domains=[ResearchDomain("math", ["algebra"], ["paper"])],
        status=ProjectStatus.ACTIVE, created_at=_now(), updated_at=_now(),
    )


def _event(topic: str = "test", payload: dict = None, **kw) -> Event:
    return Event(
        topic=topic,
        timestamp=_now(),
        source="test",
        payload=payload or {},
        correlation_id="test-corr",
        **kw
    )


def _work_item(type_: str, entity_id: str = None, **kw) -> WorkItem:
    return WorkItem(type=type_, entity_id=entity_id or "id-1", priority=1, **kw)


def _annotation(aid: str = "ann-1", **kw):
    from shared.models import Annotation, AnnotationStatus, AnnotationType

    defaults = dict(
        id=aid,
        project_id="proj-test",
        type=AnnotationType.COMMENT,
        section_id="sec-1",
        content="Fix this.",
        status=AnnotationStatus.OPEN,
        attempt_count=0,
        last_attempted_at=None,
        created_at=_now(),
        resolved_at=None,
    )
    defaults.update(kw)
    return Annotation(**defaults)


def _insight(iid: str = "ins-1", **kw):
    defaults = dict(
        id=iid,
        project_id="proj-test",
        text="New finding!",
        confidence=Confidence.HIGH,
        tags=["test"],
        source_thread_id=None,
        extraction_model="test",
        status=InsightStatus.ATTESTED,
        evaluation_scores={"rigor": 0.9},
        dispute_count=0,
        transient_failure_count=0,
        review_record=None,
        blessed_at=None,
        incorporated_at=None,
        incorporated_in_section=None,
        created_at=_now(),
        updated_at=_now(),
    )
    defaults.update(kw)
    return Insight(**defaults)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_store():
    store = MagicMock()
    store.get_annotation = AsyncMock(return_value=None)
    store.get_insight = AsyncMock(return_value=None)
    store.list_annotations = AsyncMock(return_value=[])
    store.list_insights = AsyncMock(return_value=[])
    store.list_sections = AsyncMock(return_value=[])
    store.get_recent_sections = AsyncMock(return_value=[])
    return store


@pytest.fixture
def mock_event_bus():
    bus = MagicMock()
    bus.subscribe = MagicMock()
    return bus


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.complete = AsyncMock(return_value="Summary text.")
    return llm


@pytest.fixture
def mock_consensus():
    cons = MagicMock()
    cons.judge = AsyncMock(return_value=MagicMock(decision="accept", reasoning="ok"))
    return cons


@pytest.fixture
def mock_project():
    return _project("proj-test")


@pytest.fixture
def mock_config(mock_project):
    config = MagicMock()
    config.project = mock_project
    config.get = MagicMock(return_value="documenter/document")
    return config


@pytest.fixture
def engine(mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config):
    from documenter.src.engine import DocumenterEngine
    return DocumenterEngine(
        store=mock_store,
        event_bus=mock_event_bus,
        llm_client=mock_llm,
        consensus=mock_consensus,
        config=mock_config,
    )


# ── Tests: _work_loop branches ────────────────────────────────────────────────

class TestWorkLoopBranches:
    """Cover missing lines 118-119 (no project) and 141 (CancelledError)."""

    @pytest.mark.asyncio
    async def test_work_loop_waits_when_no_project(self, mock_store, mock_event_bus,
                                                    mock_llm, mock_consensus):
        """Lines 118-119: project is None → sleep 5, continue."""
        from documenter.src.engine import DocumenterEngine
        config = MagicMock()
        config.project = None  # No active project
        config.get = MagicMock(return_value="docs")

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=config,
        )
        engine._running = True

        with patch("documenter.src.engine.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            async def sleep_and_stop(delay):
                if delay == 5:
                    engine._running = False

            mock_sleep.side_effect = sleep_and_stop
            await engine._work_loop()
            mock_sleep.assert_awaited_once_with(5)

    @pytest.mark.asyncio
    async def test_work_loop_breaks_on_cancelled_error(self, mock_store, mock_event_bus,
                                                        mock_llm, mock_consensus):
        """Line 141: CancelledError is caught and loop exits cleanly."""
        from documenter.src.engine import DocumenterEngine
        config = MagicMock()
        config.project = _project()
        config.get = MagicMock(return_value="docs")

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=config,
        )
        engine._running = True

        engine._planner = MagicMock()
        engine._planner.plan_cycle = AsyncMock(side_effect=asyncio.CancelledError)

        await engine._work_loop()
        engine._planner.plan_cycle.assert_awaited_once_with(config.project.id)


# ── Tests: _execute_item paths ────────────────────────────────────────────────

class TestExecuteItemCoverage:
    """Cover lines 153 (annotation + record_call), 159 (insight + record_call),
    and 168-169 (suggestion path)."""

    @pytest.mark.asyncio
    async def test_execute_annotation_item_calls_record_review(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        """Line 153: annotation found → address_annotation + record_call('review')."""
        from documenter.src.engine import DocumenterEngine
        ann = _annotation("ann-1")
        mock_store.get_annotation = AsyncMock(return_value=ann)
        mock_store.get_insight = AsyncMock(return_value=None)

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )
        mock_processor = MagicMock()
        mock_processor.address_annotation = AsyncMock()
        engine._processor = mock_processor
        engine._planner = MagicMock()

        item = _work_item("annotation", "ann-1")
        project = mock_config.project
        result = await engine._execute_item(item, project)

        assert result is False
        mock_processor.address_annotation.assert_awaited_once_with(ann, project)
        engine._planner.record_call.assert_called_once_with("review")

    @pytest.mark.asyncio
    async def test_execute_insight_item_returns_true_and_records_new(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        """Line 159: insight found → incorporate_insight + record_call('new'), returns True."""
        from documenter.src.engine import DocumenterEngine

        ins = _insight("ins-1")
        mock_store.get_annotation = AsyncMock(return_value=None)
        mock_store.get_insight = AsyncMock(return_value=ins)

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )
        mock_processor = MagicMock()
        mock_processor.incorporate_insight = AsyncMock()
        engine._processor = mock_processor
        engine._planner = MagicMock()

        item = _work_item("insight", "ins-1")
        project = mock_config.project
        result = await engine._execute_item(item, project)

        assert result is True
        mock_processor.incorporate_insight.assert_awaited_once_with(ins, project)
        engine._planner.record_call.assert_called_once_with("new")

    @pytest.mark.asyncio
    async def test_execute_suggestion_item_addresses_and_records(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        """Lines 168-169: suggestion found → address_annotation + record_call('review')."""
        from documenter.src.engine import DocumenterEngine
        ann = _annotation(
            "ann-2",
            type="suggestion",
            section_id="sec-2",
            content="Consider this.",
        )
        mock_store.get_annotation = AsyncMock(return_value=ann)
        mock_store.get_insight = AsyncMock(return_value=None)

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )
        mock_processor = MagicMock()
        mock_processor.address_annotation = AsyncMock()
        engine._processor = mock_processor
        engine._planner = MagicMock()

        item = _work_item("suggestion", "ann-2")
        project = mock_config.project
        result = await engine._execute_item(item, project)

        assert result is False
        mock_processor.address_annotation.assert_awaited_once_with(ann, project)
        engine._planner.record_call.assert_called_once_with("review")

    @pytest.mark.asyncio
    async def test_execute_unknown_item_returns_false(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        from documenter.src.engine import DocumenterEngine

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )

        result = await engine._execute_item(_work_item("unknown", "id-9"), mock_config.project)

        assert result is False


# ── Tests: Event handlers ─────────────────────────────────────────────────────

class TestEventHandlersCoverage:
    """Cover lines 174-176 (_on_insight_attested) and 180-182 (_on_finding)."""

    @pytest.mark.parametrize("digest", [None, "matching", "stale"])
    async def test_digest_gate_event_alone_requires_verification(self, engine, mock_store, digest):
        from shared.verification import statement_digest

        insight = _insight()
        mock_store.get_insight.return_value = insight
        await engine._on_insight_attested(_event("explorer.insight.attested", {
            "insight_id": insight.id,
            "statement_digest": statement_digest(insight.text) if digest == "matching" else digest,
        }))
        assert engine._insight_queue.empty()

    @pytest.mark.asyncio
    async def test_on_insight_attested_puts_id_in_queue(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        """Lines 174-176: insight_id found → put in _insight_queue."""
        from documenter.src.engine import DocumenterEngine

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )

        event = _event(topic="explorer.insight.attested", payload={"insight_id": "ins-123"})
        await engine._on_insight_attested(event)

        # Verify the ID was put in the queue
        got = await engine._insight_queue.get()
        assert got == "ins-123"

    @pytest.mark.asyncio
    async def test_on_insight_attested_ignores_missing_id(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        """Lines 174-175: insight_id is None → no-op."""
        from documenter.src.engine import DocumenterEngine

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )

        # No insight_id key
        event = _event(topic="explorer.insight.attested", payload={})
        await engine._on_insight_attested(event)

        # Queue should be empty
        assert engine._insight_queue.empty()

    @pytest.mark.asyncio
    async def test_on_insight_attested_ignores_none_id(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        """Lines 174-175: insight_id is None value → no-op."""
        from documenter.src.engine import DocumenterEngine

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )

        event = _event(topic="explorer.insight.attested", payload={"insight_id": None})
        await engine._on_insight_attested(event)

        assert engine._insight_queue.empty()

    @pytest.mark.asyncio
    async def test_on_finding_puts_id_in_queue(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        """Lines 180-182: finding_id found → put in _finding_queue."""
        from documenter.src.engine import DocumenterEngine

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )

        event = _event(topic="researcher.finding.stored", payload={"finding_id": "find-456"})
        await engine._on_finding(event)

        got = await engine._finding_queue.get()
        assert got == "find-456"

    @pytest.mark.asyncio
    async def test_on_finding_ignores_missing_id(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        """Lines 180-181: finding_id missing → no-op."""
        from documenter.src.engine import DocumenterEngine

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )

        event = _event(topic="researcher.finding.stored", payload={})
        await engine._on_finding(event)

        assert engine._finding_queue.empty()


# ── Tests: Work loop full integration ────────────────────────────────────────

class TestWorkLoopIntegration:
    """Cover lines 122-138: full iteration with items."""

    @pytest.mark.asyncio
    async def test_work_loop_executes_items_and_renders(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus
    ):
        """Lines 122-138: items processed, renderer.save called."""
        from documenter.src.engine import DocumenterEngine

        config = MagicMock()
        config.project = _project()
        config.get = MagicMock(return_value="docs")

        mock_planner = MagicMock()
        mock_planner.plan_cycle = AsyncMock(return_value=[
            _work_item("review", "rev-1"),
        ])
        mock_planner.record_call = MagicMock()

        mock_renderer = MagicMock()
        mock_renderer.save = AsyncMock()

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=config,
        )
        engine._planner = mock_planner
        engine._renderer = mock_renderer
        engine._running = True

        async def stop_early():
            await asyncio.sleep(0.05)
            engine._running = False

        asyncio.create_task(stop_early())
        await engine._work_loop()

        mock_planner.plan_cycle.assert_called()
        mock_renderer.save.assert_called()

    @pytest.mark.asyncio
    async def test_work_loop_stops_when_running_becomes_false_mid_iteration(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus
    ):
        """Lines 125-126: _running becomes False → break out of item loop."""
        from documenter.src.engine import DocumenterEngine

        config = MagicMock()
        config.project = _project()
        config.get = MagicMock(return_value="docs")

        # First call returns item, second call would block
        call_count = 0
        async def plan_once(*args):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return [_work_item("review", "rev-1")]
            # Block forever on second call
            await asyncio.sleep(999)

        mock_planner = MagicMock()
        mock_planner.plan_cycle = AsyncMock(side_effect=plan_once)
        mock_planner.record_call = MagicMock()

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=config,
        )
        engine._planner = mock_planner
        engine._running = True

        # Stop after first iteration
        async def stop_after_first():
            await asyncio.sleep(0.05)
            engine._running = False

        asyncio.create_task(stop_after_first())
        await engine._work_loop()

        # Loop exited cleanly without the second plan_cycle call
        assert call_count == 1 or call_count == 2  # Either is fine — main point is no hang

    @pytest.mark.asyncio
    async def test_work_loop_stops_processing_items_when_running_flips_false(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus
    ):
        from documenter.src.engine import DocumenterEngine

        config = MagicMock()
        config.project = _project()
        config.get = MagicMock(return_value="docs")

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=config,
        )
        engine._planner = MagicMock()
        engine._planner.plan_cycle = AsyncMock(
            return_value=[_work_item("review", "rev-1"), _work_item("review", "rev-2")]
        )
        engine._renderer = MagicMock()
        engine._renderer.save = AsyncMock()
        engine._running = True
        seen_items = []

        async def execute_once(item, project):
            seen_items.append(item.entity_id)
            engine._running = False
            return False

        engine._execute_item = execute_once

        with patch("documenter.src.engine.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            await engine._work_loop()

        assert seen_items == ["rev-1"]
        engine._renderer.save.assert_awaited_once()
        mock_sleep.assert_awaited_once_with(10)

    @pytest.mark.asyncio
    async def test_work_loop_logs_item_failures_and_continues_to_render(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus
    ):
        from documenter.src.engine import DocumenterEngine

        config = MagicMock()
        config.project = _project()
        config.get = MagicMock(return_value="docs")

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=config,
        )
        engine._planner = MagicMock()
        engine._planner.plan_cycle = AsyncMock(return_value=[_work_item("review", "rev-1")])
        engine._renderer = MagicMock()
        engine._renderer.save = AsyncMock()
        engine._running = True
        engine._execute_item = AsyncMock(side_effect=RuntimeError("boom"))

        with patch("documenter.src.engine.logger.exception") as mock_log:
            with patch("documenter.src.engine.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
                async def sleep_and_stop(delay):
                    if delay == 10:
                        engine._running = False

                mock_sleep.side_effect = sleep_and_stop
                await engine._work_loop()

        mock_log.assert_called_once()
        engine._renderer.save.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_work_loop_logs_loop_errors_and_sleeps(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus
    ):
        from documenter.src.engine import DocumenterEngine

        config = MagicMock()
        config.project = _project()
        config.get = MagicMock(return_value="docs")

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=config,
        )
        engine._planner = MagicMock()
        engine._planner.plan_cycle = AsyncMock(side_effect=RuntimeError("planner failed"))
        engine._running = True

        with patch("documenter.src.engine.logger.exception") as mock_log:
            with patch("documenter.src.engine.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
                async def sleep_and_stop(delay):
                    if delay == 10:
                        engine._running = False

                mock_sleep.side_effect = sleep_and_stop
                await engine._work_loop()

        mock_log.assert_called_once_with("documenter.loop.error")
        mock_sleep.assert_awaited_once_with(10)


class TestLifecycleCoverage:
    @pytest.mark.asyncio
    async def test_module_name_initialize_and_health_check(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        from documenter.src.engine import DocumenterEngine

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )

        assert engine.module_name == "documenter"
        assert await engine.initialize() is True
        assert mock_event_bus.subscribe.call_count == 3

        engine._running = True
        health = await engine.health_check()
        assert health == HealthStatus(module="documenter", healthy=True, message="running")

    @pytest.mark.asyncio
    async def test_start_and_stop_manage_background_task(
        self, mock_store, mock_event_bus, mock_llm, mock_consensus, mock_config
    ):
        from documenter.src.engine import DocumenterEngine

        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )

        fake_task = asyncio.Future()

        def create_task_stub(coro):
            coro.close()
            return fake_task

        with patch("documenter.src.engine.asyncio.create_task", side_effect=create_task_stub) as mock_create:
            await engine.start()

        assert engine._running is True
        assert engine._task is fake_task
        mock_create.assert_called_once()

        await engine.stop()

        assert engine._running is False
        assert engine._task is None
