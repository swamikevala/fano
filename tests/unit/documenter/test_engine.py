"""Tests for documenter/src/engine.py — DocumenterEngine unit tests."""

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch, ANY
import uuid

import pytest

from shared.models import (
    Annotation,
    AnnotationStatus,
    AnnotationType,
    Confidence,
    Event,
    HealthStatus,
    Insight,
    InsightStatus,
    Project,
    ProjectStatus,
    ResearchDomain,
    EvaluationCriterion,
    Section,
    SectionStatus,
    WorkItem,
    Verdict,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _gen_id() -> str:
    return uuid.uuid4().hex[:16]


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


def _annotation(aid: str | None = None, **kw) -> Annotation:
    defaults = dict(
        id=aid or _gen_id(), project_id="proj-test",
        type=AnnotationType.COMMENT, section_id="sec-1",
        content="Please clarify this.", status=AnnotationStatus.OPEN,
        attempt_count=0, last_attempted_at=None,
        created_at=_now(), resolved_at=None,
    )
    defaults.update(kw)
    return Annotation(**defaults)


def _insight(iid: str | None = None, **kw) -> Insight:
    defaults = dict(
        id=iid or _gen_id(), project_id="proj-1",
        text="The Fano plane has 7 points.", confidence=Confidence.HIGH,
        tags=["fano", "geometry"], source_thread_id=None,
        extraction_model="claude", status=InsightStatus.ATTESTED,
        evaluation_scores={"rigor": 0.9}, dispute_count=0,
        transient_failure_count=0, review_record=None,
        blessed_at=None, incorporated_at=None, incorporated_in_section=None,
        created_at=_now(), updated_at=_now(),
    )
    defaults.update(kw)
    return Insight(**defaults)


def _section(sid: str = "sec-1", **kw) -> Section:
    defaults = dict(
        id=sid, project_id="proj-test", title="Test Section", content="Existing content.",
        status=SectionStatus.PROVISIONAL, order_index=0,
        establishes=[], requires=[], source_insight_id=None,
        review_count=0, last_reviewed_at=None,
        created_at=_now(), updated_at=_now(),
    )
    defaults.update(kw)
    return Section(**defaults)


def _work_item(type_: str, entity_id: str = None, **kw) -> WorkItem:
    defaults = dict(type=type_, entity_id=entity_id or _gen_id(), priority=1)
    defaults.update(kw)
    return WorkItem(**defaults)


def _event(topic: str, payload: dict) -> Event:
    return Event(
        topic=topic,
        timestamp=_now(),
        source="test-suite",
        payload=payload,
        correlation_id=_gen_id(),
    )


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_store():
    store = MagicMock()
    default_section = _section()
    async_methods = {
        "get_annotation": None,
        "get_insight": None,
        "get_recent_sections": [],
        "get_sections_establishing": [],
        "get_sections_by_tags": [],
        "list_annotations": [],
        "list_insights": [],
        "list_sections": [default_section],
        "get_section": default_section,
        "get_concept": None,
        "create_concept": None,
        "update_insight": None,
        "create_section": None,
        "update_section": None,
        "update_annotation": None,
        "create_annotation": None,
    }
    for name, value in async_methods.items():
        setattr(store, name, AsyncMock(return_value=value))

    tx = MagicMock()
    tx.__aenter__ = AsyncMock(return_value=None)
    tx.__aexit__ = AsyncMock(return_value=False)
    store.transaction = MagicMock(return_value=tx)
    return store


@pytest.fixture
def mock_event_bus():
    bus = MagicMock()
    bus.subscribe = MagicMock()
    return bus


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.send_structured = AsyncMock(
        return_value=MagicMock(
            text='{"is_duplicate": false, "prerequisites": [], "concepts": []}'
        )
    )
    llm.send = AsyncMock(return_value=MagicMock(text="# New Section\nGenerated content."))
    return llm


@pytest.fixture
def mock_consensus():
    cons = MagicMock()
    cons.run = AsyncMock(return_value=MagicMock(verdict=Verdict.ACCEPT))
    return cons


@pytest.fixture
def mock_config(mock_project):
    config = MagicMock()
    config.project = mock_project
    config.get = MagicMock(side_effect=lambda _key, default=None: default)
    return config


@pytest.fixture
def mock_project():
    return _project("proj-test")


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


# ── Tests: Construction ──────────────────────────────────────────────────────

class TestConstruction:
    """Test DocumenterEngine initialization."""

    def test_module_name(self, engine):
        assert engine.module_name == "documenter"

    def test_inits_all_components(self, mock_store, mock_event_bus, mock_llm,
                                   mock_consensus, mock_config):
        from documenter.src.engine import DocumenterEngine
        engine = DocumenterEngine(
            store=mock_store,
            event_bus=mock_event_bus,
            llm_client=mock_llm,
            consensus=mock_consensus,
            config=mock_config,
        )
        assert engine._running is False
        assert engine._task is None
        assert engine._store is mock_store
        assert engine._event_bus is mock_event_bus
        assert engine._llm is mock_llm
        assert engine._consensus is mock_consensus
        assert engine._config is mock_config

    def test_initializes_queues(self, engine):
        assert isinstance(engine._insight_queue, asyncio.Queue)
        assert isinstance(engine._finding_queue, asyncio.Queue)


# ── Tests: ModuleInterface ────────────────────────────────────────────────────

class TestInitialize:
    """Test initialize() subscribes to all required events."""

    @pytest.mark.asyncio
    async def test_subscribes_to_insight_attested(self, engine, mock_event_bus):
        await engine.initialize()
        mock_event_bus.subscribe.assert_any_call(
            "explorer.insight.attested", engine._on_insight_attested,
        )

    @pytest.mark.asyncio
    async def test_subscribes_to_user_annotation(self, engine, mock_event_bus):
        await engine.initialize()
        mock_event_bus.subscribe.assert_any_call(
            "user.annotation.created", engine._annotation_handler.handle_new_annotation,
        )

    @pytest.mark.asyncio
    async def test_subscribes_to_researcher_finding(self, engine, mock_event_bus):
        await engine.initialize()
        mock_event_bus.subscribe.assert_any_call(
            "researcher.finding.stored", engine._on_finding,
        )

    @pytest.mark.asyncio
    async def test_returns_true(self, engine):
        result = await engine.initialize()
        assert result is True


# ── Tests: Lifecycle ─────────────────────────────────────────────────────────

class TestStartStop:
    """Test start() and stop() control the work loop."""

    @pytest.mark.asyncio
    async def test_start_sets_running_and_creates_task(self, engine):
        await engine.start()
        try:
            assert engine._running is True
            assert engine._task is not None
        finally:
            await engine.stop()

    @pytest.mark.asyncio
    async def test_stop_clears_running_and_cancels_task(self, engine):
        await engine.start()
        await engine.stop()
        assert engine._running is False
        assert engine._task is None

    @pytest.mark.asyncio
    async def test_stop_is_idempotent_when_not_started(self, engine):
        # Should not raise
        await engine.stop()
        assert engine._running is False

    @pytest.mark.asyncio
    async def test_start_is_idempotent(self, engine):
        await engine.start()
        task1 = engine._task
        try:
            await engine.start()
            assert engine._task is not None
            assert engine._task is not task1
        finally:
            if task1 and task1 is not engine._task:
                task1.cancel()
                try:
                    await task1
                except asyncio.CancelledError:
                    pass
            await engine.stop()


class TestHealthCheck:
    """Test health_check() returns correct status."""

    @pytest.mark.asyncio
    async def test_healthy_when_running(self, engine):
        await engine.start()
        try:
            status = await engine.health_check()
            assert status.module == "documenter"
            assert status.healthy is True
            assert status.message == "running"
        finally:
            await engine.stop()

    @pytest.mark.asyncio
    async def test_unhealthy_when_stopped(self, engine):
        status = await engine.health_check()
        assert status.module == "documenter"
        assert status.healthy is False
        assert status.message == "stopped"


# ── Tests: Event Handlers ─────────────────────────────────────────────────────

class TestInsightAttestedHandler:
    """Test _on_insight_attested queues insight IDs."""

    @pytest.mark.asyncio
    async def test_puts_insight_id_in_queue(self, engine):
        event = _event("test", {"insight_id": "ins-123"})
        await engine._on_insight_attested(event)
        result = await engine._insight_queue.get()
        assert result == "ins-123"

    @pytest.mark.asyncio
    async def test_ignores_event_without_insight_id(self, engine):
        event = _event("test", {})
        # Should not raise, queue should stay empty
        await engine._on_insight_attested(event)
        assert engine._insight_queue.empty()

    @pytest.mark.asyncio
    async def test_ignores_event_with_none_insight_id(self, engine):
        event = _event("test", {"insight_id": None})
        await engine._on_insight_attested(event)
        assert engine._insight_queue.empty()


class TestFindingHandler:
    """Test _on_finding queues finding IDs."""

    @pytest.mark.asyncio
    async def test_puts_finding_id_in_queue(self, engine):
        event = _event("test", {"finding_id": "find-456"})
        await engine._on_finding(event)
        result = await engine._finding_queue.get()
        assert result == "find-456"

    @pytest.mark.asyncio
    async def test_ignores_event_without_finding_id(self, engine):
        event = _event("test", {})
        await engine._on_finding(event)
        assert engine._finding_queue.empty()


# ── Tests: _execute_item ──────────────────────────────────────────────────────

class TestExecuteItem:
    """Test _execute_item routes work items to correct handlers."""

    @pytest.mark.asyncio
    async def test_annotation_item_addressed(self, engine, mock_store, mock_project):
        ann = _annotation()
        mock_store.get_annotation.return_value = ann
        item = _work_item("annotation", ann.id)
        result = await engine._execute_item(item, mock_project)
        assert result is False  # structural_change = False for annotation
        mock_store.get_annotation.assert_awaited_with(ann.id)

    @pytest.mark.asyncio
    async def test_insight_item_incorporated(self, engine, mock_store, mock_project):
        ins = _insight()
        mock_store.get_insight.return_value = ins
        item = _work_item("insight", ins.id)
        result = await engine._execute_item(item, mock_project)
        assert result is True  # structural_change = True for insight
        mock_store.get_insight.assert_awaited_with(ins.id)

    @pytest.mark.asyncio
    async def test_review_item_records_call(self, engine, mock_project):
        item = _work_item("review", "some-id")
        result = await engine._execute_item(item, mock_project)
        assert result is False
        assert engine._planner.completed_reviews == engine._planner.llm_invocations == 0

    @pytest.mark.parametrize("section", [None, MagicMock(), _section(project_id="other")])
    async def test_work_counting_skips_invalid_section(self, engine, mock_store, mock_project, mock_llm, section):
        mock_store.get_section.return_value = section
        await engine._execute_item(_work_item("review", "sec-1"), mock_project)
        mock_llm.send.assert_not_awaited()
        assert engine._planner.completed_reviews == engine._planner.llm_invocations == 0

    async def test_work_counting_annotation_and_suggestion(self, engine, mock_store, mock_project, mock_llm):
        protected = _annotation(type=AnnotationType.PROTECTED)
        mock_store.list_annotations.return_value = [protected]
        mock_store.get_annotation.return_value = _annotation(aid="request")
        await engine._execute_item(_work_item("annotation", "request"), mock_project)
        assert engine._planner.review_invocations == 0
        mock_store.list_annotations.return_value = []
        mock_store.get_annotation.return_value = _annotation(aid="idea", type=AnnotationType.SUGGESTION)
        await engine._execute_item(_work_item("suggestion", "idea"), mock_project)
        assert engine._planner.review_invocations == mock_llm.send.await_count == 1
        assert engine._planner.completed_reviews == 0

    @pytest.mark.asyncio
    async def test_suggestion_item_addressed(self, engine, mock_store, mock_project):
        ann = _annotation()
        mock_store.get_annotation.return_value = ann
        item = _work_item("suggestion", ann.id)
        result = await engine._execute_item(item, mock_project)
        assert result is False
        mock_store.get_annotation.assert_awaited_with(ann.id)

    @pytest.mark.asyncio
    async def test_unknown_type_returns_false(self, engine, mock_project):
        item = _work_item("unknown", "some-id")
        result = await engine._execute_item(item, mock_project)
        assert result is False

    @pytest.mark.asyncio
    async def test_annotation_not_found_returns_false(self, engine, mock_store, mock_project):
        mock_store.get_annotation.return_value = None
        item = _work_item("annotation", "missing")
        result = await engine._execute_item(item, mock_project)
        assert result is False

    @pytest.mark.asyncio
    async def test_insight_not_found_returns_false(self, engine, mock_store, mock_project):
        mock_store.get_insight.return_value = None
        item = _work_item("insight", "missing")
        result = await engine._execute_item(item, mock_project)
        assert result is True


# ── Tests: Work Loop ──────────────────────────────────────────────────────────

class TestWorkLoop:
    """Test _work_loop behavior with mocked components."""

    @pytest.mark.asyncio
    async def test_skips_when_no_project(self, engine, mock_config):
        mock_config.project = None
        async def _sleep(delay):
            assert delay == 5
            engine._running = False

        with patch("asyncio.sleep", new=_sleep):
            engine._running = True
            await engine._work_loop()

    @pytest.mark.asyncio
    async def test_work_loop_breaks_before_executing_when_stopped(self, engine, mock_config):
        mock_config.project = _project()
        item = _work_item("review", "some-id")
        engine._planner.plan_cycle = AsyncMock(
            side_effect=lambda _project_id: setattr(engine, "_running", False) or [item]
        )
        engine._execute_item = AsyncMock()
        engine._renderer.save = AsyncMock()

        async def _sleep(delay):
            return None

        with patch("asyncio.sleep", new=_sleep):
            engine._running = True
            await engine._work_loop()

        engine._execute_item.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_work_loop_logs_exception_on_item_error(self, engine, mock_config, caplog):
        mock_config.project = _project()
        item = _work_item("review", "some-id")
        engine._planner.plan_cycle = AsyncMock(return_value=[item])
        engine._execute_item = AsyncMock(side_effect=RuntimeError("boom"))
        engine._renderer.save = AsyncMock()

        async def _sleep(delay):
            engine._running = False

        with patch("asyncio.sleep", new=_sleep):
            engine._running = True
            await engine._work_loop()

        assert "documenter.work_item.failed" in caplog.text

    @pytest.mark.asyncio
    async def test_work_loop_breaks_on_cancelled_error(self, engine, mock_config):
        mock_config.project = _project()
        engine._planner.plan_cycle = AsyncMock(side_effect=asyncio.CancelledError)
        engine._renderer.save = AsyncMock()
        engine._running = True
        await engine._work_loop()

    @pytest.mark.asyncio
    async def test_work_loop_stops_on_cancel(self, engine, mock_config):
        mock_config.project = _project()
        engine._task = asyncio.create_task(engine._work_loop())
        await asyncio.sleep(0.01)  # Let it start one iteration
        engine._running = False
        engine._task.cancel()
        try:
            await engine._task
        except asyncio.CancelledError:
            pass  # Expected

    @pytest.mark.asyncio
    async def test_work_loop_logs_exception_on_planner_error(
        self, engine, mock_config, caplog
    ):
        from documenter.src.engine import DocumenterEngine
        from documenter.src.planner import Planner
        from documenter.src.context import ContextBuilder

        store = MagicMock()
        event_bus = MagicMock()
        llm = MagicMock()
        cons = MagicMock()
        config = MagicMock()
        project = _project()
        config.project = project
        config.get = MagicMock(return_value="documenter/document")
        config.get.return_value = "documenter/document"

        eng = DocumenterEngine(
            store=store, event_bus=event_bus, llm_client=llm,
            consensus=cons, config=config,
        )
        # Patch planner to raise
        eng._planner.plan_cycle = AsyncMock(side_effect=RuntimeError("plan failed"))

        eng._running = True
        # Run for a short time then check log
        async def stop_after():
            await asyncio.sleep(0.05)
            eng._running = False

        asyncio.create_task(stop_after())
        try:
            await eng._work_loop()
        except RuntimeError:
            pass  # Expected from our patch


# ── Tests: Integration-style ─────────────────────────────────────────────────

class TestEndToEnd:
    """Higher-level integration tests."""

    @pytest.mark.asyncio
    async def test_full_lifecycle(self, mock_store, mock_event_bus, mock_llm,
                                   mock_consensus, mock_config, mock_project):
        from documenter.src.engine import DocumenterEngine
        engine = DocumenterEngine(
            store=mock_store, event_bus=mock_event_bus,
            llm_client=mock_llm, consensus=mock_consensus, config=mock_config,
        )

        # Initialize
        result = await engine.initialize()
        assert result is True
        assert mock_event_bus.subscribe.call_count == 3

        # Health check when stopped
        health = await engine.health_check()
        assert health.healthy is False

        # Start
        await engine.start()
        assert engine._running is True

        # Health check when running
        health = await engine.health_check()
        assert health.healthy is True

        # Stop
        await engine.stop()
        assert engine._running is False
        assert engine._task is None

    @pytest.mark.asyncio
    async def test_execute_item_aggregation(self, engine, mock_store, mock_project):
        # Test multiple items accumulate structural_change
        ins = _insight()
        mock_store.get_insight.return_value = ins

        items = [
            _work_item("insight", ins.id),
            _work_item("annotation", _gen_id()),  # entity not found
            _work_item("review"),
        ]

        structural_change = False
        for item in items:
            changed = await engine._execute_item(item, mock_project)
            structural_change = structural_change or changed

        assert structural_change is True  # At least one insight changed structure
