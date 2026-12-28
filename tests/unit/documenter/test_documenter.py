"""Tests for the Documenter Engine — Section 9 of Design Spec."""

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import DEFAULT, AsyncMock, MagicMock, patch

import uuid

import pytest

from shared.errors import LLMError
from shared.events import EventBus
from shared.models import (
    Annotation,
    AnnotationStatus,
    AnnotationType,
    Confidence,
    ConsensusResult,
    EvaluationCriterion,
    Event,
    HealthStatus,
    Insight,
    InsightStatus,
    LLMResponse,
    Project,
    ProjectStatus,
    ResearchDomain,
    RoundResult,
    Section,
    SectionStatus,
    TokenUsage,
    Verdict,
    WorkItem,
)
from shared.store import StateStore


def _gen_id() -> str:
    return uuid.uuid4().hex[:16]

# ── Helpers ──────────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _project(pid: str = "proj-1") -> Project:
    now = _now()
    return Project(
        id=pid, owner_id=None, name="Test Project", goal="Explore math.",
        context="Testing context.",
        evaluation_criteria=[EvaluationCriterion("rigor", "r", 1.0)],
        exploration_guidance="Explore.", document_guidance="Write clearly.",
        seed_modification_enabled=False,
        seed_modification_require_approval=False,
        research_domains=[ResearchDomain("math", ["algebra"], ["paper"])],
        status=ProjectStatus.ACTIVE, created_at=now, updated_at=now,
    )


def _insight(project_id: str = "proj-1", iid: str | None = None, **kw) -> Insight:
    now = _now()
    defaults = dict(
        id=iid or _gen_id(), project_id=project_id,
        text="The Fano plane has 7 points.", confidence=Confidence.HIGH,
        tags=["fano", "geometry"], source_thread_id=None,
        extraction_model="claude", status=InsightStatus.ATTESTED,
        evaluation_scores={"rigor": 0.9}, dispute_count=0,
        transient_failure_count=0, review_record=None,
        blessed_at=None, incorporated_at=None, incorporated_in_section=None,
        created_at=now, updated_at=now,
    )
    defaults.update(kw)
    return Insight(**defaults)


def _section(project_id: str = "proj-1", sid: str | None = None, **kw) -> Section:
    now = _now()
    defaults = dict(
        id=sid or _gen_id(), project_id=project_id,
        title="Section", content="Body text.", status=SectionStatus.PROVISIONAL,
        order_index=0, establishes=["concept_a"], requires=[],
        source_insight_id=None, review_count=0, last_reviewed_at=None,
        created_at=now, updated_at=now,
    )
    defaults.update(kw)
    return Section(**defaults)


def _annotation(project_id: str = "proj-1", aid: str | None = None, **kw) -> Annotation:
    now = _now()
    defaults = dict(
        id=aid or _gen_id(), project_id=project_id,
        type=AnnotationType.COMMENT, section_id="sec-1",
        content="Please clarify this.", status=AnnotationStatus.OPEN,
        attempt_count=0, last_attempted_at=None, created_at=now, resolved_at=None,
    )
    defaults.update(kw)
    return Annotation(**defaults)


def _make_llm_response(text: str = "Generated content") -> LLMResponse:
    return LLMResponse(
        success=True, text=text, backend="claude", model="claude-3",
        token_usage=TokenUsage(100, 50, 150, 0.01), error=None,
    )


def _make_consensus(verdict: Verdict = Verdict.ACCEPT) -> ConsensusResult:
    return ConsensusResult(
        verdict=verdict, confidence=0.9, scores={"rigor": 0.9},
        rounds_completed=1, round_history=[
            RoundResult(round_num=1, responses=[], is_converged=True, verdict=verdict)
        ], valid_vote_count=2,
    )


def _mock_llm() -> AsyncMock:
    llm = AsyncMock()
    llm.send.return_value = _make_llm_response()
    llm.send_structured.return_value = _make_llm_response(
        '{"is_duplicate": false, "prerequisites": [], "concepts": ["fano_plane"]}'
    )
    llm.get_available_backends.return_value = ["claude", "gemini"]
    return llm


def _mock_consensus(verdict: Verdict = Verdict.ACCEPT) -> AsyncMock:
    consensus = AsyncMock()
    consensus.run.return_value = _make_consensus(verdict)
    return consensus


# ── Fixtures ─────────────────────────────────────────────────


@pytest.fixture
async def store():
    s = StateStore(":memory:")
    await s.connect()
    yield s
    await s.close()


@pytest.fixture
async def loaded_store(store: StateStore):
    """Store with project, sections, annotations, and insights."""
    await store.create_project(_project())
    return store


@pytest.fixture
def event_bus():
    return EventBus(store=None)


# ── Planner Tests ────────────────────────────────────────────


async def test_review_item_executes_real_review_and_retires_unchanged_section(loaded_store, event_bus):
    from documenter.src.engine import DocumenterEngine
    from shared.config import Config

    project = _project()
    sec = _section()
    await loaded_store.create_section(sec)
    llm = _mock_llm()
    llm.send.return_value = _make_llm_response("NO_CHANGES")
    engine = DocumenterEngine(loaded_store, event_bus, llm, _mock_consensus(), Config())

    await engine._execute_item(WorkItem("review", sec.id, 20), project)
    saved = await loaded_store.get_section(sec.id)
    pending = [i for i in await engine._planner.plan_cycle(project.id) if i.type == "review"]
    assert llm.send.call_count == 1, (saved.status, saved.review_count, pending)
    assert saved.status == SectionStatus.STABLE
    assert saved.review_count == 1
    assert pending == []


@pytest.mark.parametrize("outcome", [
    "protected", "missing", "no_change", "accept", "reject", "failed", "error", "retry", "exhausted",
])
async def test_work_counting(loaded_store, event_bus, outcome):
    from documenter.src.engine import DocumenterEngine
    from llm.src.consensus.engine import ConsensusEngine
    from shared.config import Config
    from shared.errors import InsufficientResponsesError
    from shared.models import ConsensusConfig

    section = _section()
    project = _project()
    if outcome != "missing":
        await loaded_store.create_section(section)
    if outcome == "protected":
        await loaded_store.create_annotation(_annotation(section_id=section.id, type=AnnotationType.PROTECTED))

    writer, reviewers = _mock_llm(), _mock_llm()
    writer.send.return_value = _make_llm_response("Revised guide")
    if outcome == "no_change":
        writer.send.return_value = _make_llm_response("  NO_CHANGES\n")
    elif outcome == "failed":
        writer.send.return_value = replace(_make_llm_response("NO_CHANGES"), success=False)
    elif outcome == "error":
        writer.send.side_effect = LLMError("busy", "claude", True)
    vote = "reject" if outcome == "reject" else "accept"
    valid = _make_llm_response('{"verdict":"' + vote + '"}')
    invalid = _make_llm_response("invalid")
    reviewers.send.side_effect = (
        ([invalid, RuntimeError("offline")] if outcome in ("retry", "exhausted") else [])
        + ([invalid, invalid] if outcome == "exhausted" else [valid, valid])
    )
    consensus = ConsensusEngine(reviewers, ConsensusConfig(
        backends=["one", "two"], max_rounds=1, max_retries_per_backend=1,
    ))
    engine = DocumenterEngine(loaded_store, event_bus, writer, consensus, Config())
    item = WorkItem("review", section.id, 20)
    if outcome in ("error", "exhausted"):
        with pytest.raises(LLMError if outcome == "error" else InsufficientResponsesError):
            await engine._execute_item(item, project)
    else:
        await engine._execute_item(item, project)

    planner = engine._planner
    calls = writer.send.await_count + reviewers.send.await_count
    assert calls == {"protected": 0, "missing": 0, "accept": 3, "reject": 3,
                     "retry": 5, "exhausted": 5}.get(outcome, 1)
    assert planner.llm_invocations == planner.review_invocations == calls
    assert planner.new_invocations == 0
    assert consensus._client is reviewers
    saved = await loaded_store.get_section(section.id)
    completed = outcome in ("accept", "retry", "no_change")
    assert planner.completed_reviews == int(completed)
    if completed:
        assert saved.review_count == 1 and saved.status == SectionStatus.STABLE
        assert saved.last_reviewed_at == saved.updated_at
        assert saved.content == (section.content if outcome == "no_change" else "Revised guide")
        assert await planner.plan_cycle(project.id) == []
        await engine._execute_item(item, project)
        assert planner.llm_invocations == calls and planner.completed_reviews == 1
        await loaded_store.update_section(section.id, content="Later edit",
                                          updated_at=saved.updated_at + timedelta(seconds=1))
        assert [i.entity_id for i in await planner.plan_cycle(project.id)] == [section.id]
    elif outcome != "missing":
        assert saved == section


@pytest.mark.parametrize("race", ["edit", "protect"])
async def test_work_counting_review_snapshot(loaded_store, event_bus, race):
    from documenter.src.engine import DocumenterEngine
    from shared.config import Config

    section = _section()
    await loaded_store.create_section(section)
    llm, consensus = _mock_llm(), _mock_consensus()

    async def review(backend, prompt):
        assert loaded_store._owner is not asyncio.current_task()
        assert section.content in prompt and "NO_CHANGES" in prompt
        if race == "edit":
            await loaded_store.update_section(section.id, content="Concurrent edit")
            return _make_llm_response("NO_CHANGES")
        return _make_llm_response("Proposed edit")

    async def protect(task, backends):
        assert loaded_store._owner is not asyncio.current_task()
        assert "Proposed edit" in task.get_prompt(1, [], "one")
        await loaded_store.create_annotation(_annotation(section_id=section.id, type=AnnotationType.PROTECTED))
        return _make_consensus()

    llm.send.side_effect = review
    consensus.run.side_effect = protect
    engine = DocumenterEngine(loaded_store, event_bus, llm, consensus, Config())
    await engine._execute_item(WorkItem("review", section.id, 20), _project())
    saved = await loaded_store.get_section(section.id)
    assert saved.content == ("Concurrent edit" if race == "edit" else section.content)
    assert engine._planner.completed_reviews == saved.review_count == 0
    assert engine._planner.llm_invocations == 1
    assert consensus.run.await_count == int(race == "protect")


async def test_work_counting_allocation(loaded_store, event_bus):
    from documenter.src.engine import DocumenterEngine
    from llm.src.consensus.engine import ConsensusEngine
    from shared.config import Config
    from shared.models import ConsensusConfig

    project = _project()
    allocation = {"new_material_percent": 45}
    config = Config()
    config._data = {"documenter": {"work_allocation": allocation}}
    insight = _insight()
    await loaded_store.create_insight(insight)
    llm = _mock_llm()
    vote = _make_llm_response('{"verdict":"accept"}')
    llm.send.side_effect = [_make_llm_response("Draft"), vote, vote, _make_llm_response("NO_CHANGES")]
    consensus = ConsensusEngine(llm, ConsensusConfig(backends=["one", "two"]))
    engine = DocumenterEngine(loaded_store, event_bus, llm, consensus, config)
    planner = engine._planner
    assert planner._target_new_ratio() == 0.45
    allocation["new_ratio"] = 0.6
    assert planner._target_new_ratio() == 0.6
    await engine._execute_item(WorkItem("insight", insight.id, 50), project)
    review, = await planner.plan_cycle(project.id)
    assert review.type == "review" and review.priority > 20
    await engine._execute_item(review, project)
    assert planner.llm_invocations == llm.send.await_count + llm.send_structured.await_count == 5
    assert planner.new_invocations == 4 and planner.review_invocations == 1
    assert planner.completed_reviews == 1 and planner._current_new_ratio() == 0.8


class TestPlanner:
    async def test_plan_annotations_first(self, loaded_store, event_bus):
        """Annotations are prioritized above insights."""
        from documenter.src.planner import Planner
        from shared.config import Config

        store = loaded_store
        # Create section referenced by annotation (FK constraint)
        await store.create_section(_section(sid="sec-1"))
        # Create an annotation and an insight
        ann = _annotation(aid="ann-1", section_id="sec-1")
        await store.create_annotation(ann)
        ins = _insight(iid="ins-1")
        await store.create_insight(ins)

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"work_allocation": {"new_ratio": 0.7}}}
        cfg._project = None

        planner = Planner(store, cfg)
        items = await planner.plan_cycle("proj-1")

        assert len(items) >= 2
        annotation_items = [i for i in items if i.type == "annotation"]
        insight_items = [i for i in items if i.type == "insight"]
        assert len(annotation_items) >= 1
        assert len(insight_items) >= 1
        # Annotations come first (higher priority)
        assert annotation_items[0].priority > insight_items[0].priority

    async def test_plan_work_allocation(self, loaded_store, event_bus):
        """Planner tracks work ratios and produces balanced plan."""
        from documenter.src.planner import Planner
        from shared.config import Config

        store = loaded_store
        # Create multiple insights
        for i in range(5):
            await store.create_insight(_insight(iid=f"ins-{i}"))

        # Create sections that could be reviewed
        for i in range(3):
            await store.create_section(_section(sid=f"sec-{i}", order_index=i))

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"work_allocation": {"new_ratio": 0.7}}}
        cfg._project = None

        planner = Planner(store, cfg)
        items = await planner.plan_cycle("proj-1")

        # Should contain both insight and review items
        types = {i.type for i in items}
        assert "insight" in types or "review" in types
        assert len(items) > 0


# ── Processor Tests ──────────────────────────────────────────


class TestProcessor:
    @pytest.mark.parametrize(("local", "foreign"), [("alpha", "beta"), ("beta", "alpha")])
    async def test_project_context_excludes_foreign_sections(self, store, event_bus, local, foreign):
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        raw_tag = "The Shared Topic"
        # Only the dependency lookup matches the canonical form. Both matches
        # predate the two unrelated sections selected by the recent lookup.
        topics = ["shared_topic", raw_tag, "recent_one", "recent_two"]
        for pid in (foreign, local):
            await store.create_project(_project(pid))
            for index, topic in enumerate(topics):
                await store.create_section(_section(
                    pid, order_index=index, establishes=[topic], content=f"MARK-{pid}-{index}",
                ))

        cfg = Config.__new__(Config)
        cfg._data = {}
        cfg._project = None
        llm = _mock_llm()
        processor = Processor(store, llm, _mock_consensus(), event_bus, ContextBuilder(store, cfg), cfg)
        insight = _insight(local, tags=[raw_tag])
        await store.create_insight(insight)
        await processor.incorporate_insight(insight, _project(local))

        llm.send.assert_awaited_once()
        prompt = llm.send.await_args.args[1]
        assert "CONTEXT (relevant existing sections):" in prompt
        for index in range(len(topics)):
            assert prompt.count(f"MARK-{local}-{index}") == 1
        assert f"MARK-{foreign}-" not in prompt

    async def test_incorporate_insight_full_pipeline(self, loaded_store, event_bus):
        """Full pipeline: dedup -> prerequisites -> draft -> evaluate -> add."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        consensus = _mock_consensus(Verdict.ACCEPT)

        cfg = Config.__new__(Config)
        cfg._data = {
            "documenter": {
                "context": {"max_tokens": 8000},
                "max_disputes_before_shelve": 3,
            }
        }
        cfg._project = None

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        ins = _insight(iid="ins-full")
        await store.create_insight(ins)

        await processor.incorporate_insight(ins, project)

        # Insight should be INCORPORATED
        updated = await store.get_insight("ins-full")
        assert updated.status == InsightStatus.INCORPORATED

        # A section should have been created
        sections = await store.list_sections("proj-1")
        assert len(sections) >= 1

    async def test_incorporate_duplicate_skipped(self, loaded_store, event_bus):
        """Already-represented insight marked INCORPORATED without new section."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        # Make dedup check say it IS a duplicate
        llm.send_structured.return_value = _make_llm_response(
            '{"is_duplicate": true, "prerequisites": [], "concepts": []}'
        )
        consensus = _mock_consensus()

        cfg = Config.__new__(Config)
        cfg._data = {
            "documenter": {
                "context": {"max_tokens": 8000},
                "max_disputes_before_shelve": 3,
            }
        }
        cfg._project = None

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        ins = _insight(iid="ins-dup")
        await store.create_insight(ins)

        await processor.incorporate_insight(ins, project)

        updated = await store.get_insight("ins-dup")
        assert updated.status == InsightStatus.INCORPORATED

        # No new sections created
        sections = await store.list_sections("proj-1")
        assert len(sections) == 0

    async def test_incorporate_transient_failure_retries(self, loaded_store, event_bus):
        """API error -> transient_failure_count incremented, not dispute_count."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        # Make the draft step fail with a transient error
        llm.send.side_effect = LLMError("timeout", backend="claude", is_transient=True)
        consensus = _mock_consensus()

        cfg = Config.__new__(Config)
        cfg._data = {
            "documenter": {
                "context": {"max_tokens": 8000},
                "max_disputes_before_shelve": 3,
            }
        }
        cfg._project = None

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        ins = _insight(iid="ins-transient")
        await store.create_insight(ins)

        await processor.incorporate_insight(ins, project)

        updated = await store.get_insight("ins-transient")
        assert updated.transient_failure_count == 1
        assert updated.dispute_count == 0
        assert updated.status == InsightStatus.TRANSIENT_FAILURE

    async def test_incorporate_dispute_shelves(self, loaded_store, event_bus):
        """Max disputes -> SHELVED status."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        consensus = _mock_consensus(Verdict.REJECT)

        cfg = Config.__new__(Config)
        cfg._data = {
            "documenter": {
                "context": {"max_tokens": 8000},
                "max_disputes_before_shelve": 2,
            }
        }
        cfg._project = None

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        # Insight already at max disputes - 1
        ins = _insight(iid="ins-dispute", dispute_count=1)
        await store.create_insight(ins)

        await processor.incorporate_insight(ins, project)

        updated = await store.get_insight("ins-dispute")
        assert updated.status == InsightStatus.SHELVED
        assert updated.dispute_count == 2

    async def test_address_comment(self, loaded_store, event_bus):
        """Annotation -> revised section -> annotation RESOLVED."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        consensus = _mock_consensus(Verdict.ACCEPT)

        cfg = Config.__new__(Config)
        cfg._data = {
            "documenter": {
                "context": {"max_tokens": 8000},
                "max_annotation_attempts": 3,
                "max_disputes_before_shelve": 3,
            }
        }
        cfg._project = None

        # Create a section to annotate
        sec = _section(sid="sec-1", content="Original content.")
        await store.create_section(sec)

        # Create annotation
        ann = _annotation(aid="ann-1", section_id="sec-1")
        await store.create_annotation(ann)

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        await processor.address_annotation(ann, project)

        updated_ann = await store.get_annotation("ann-1")
        assert updated_ann.status == AnnotationStatus.RESOLVED

    async def test_address_comment_max_attempts(self, loaded_store, event_bus):
        """3 failed attempts -> NEEDS_HUMAN_REVIEW."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        consensus = _mock_consensus(Verdict.REJECT)

        cfg = Config.__new__(Config)
        cfg._data = {
            "documenter": {
                "context": {"max_tokens": 8000},
                "max_annotation_attempts": 3,
                "max_disputes_before_shelve": 3,
            }
        }
        cfg._project = None

        sec = _section(sid="sec-1")
        await store.create_section(sec)

        # Annotation already at max_attempts - 1
        ann = _annotation(aid="ann-maxed", section_id="sec-1", attempt_count=2)
        await store.create_annotation(ann)

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        await processor.address_annotation(ann, project)

        updated = await store.get_annotation("ann-maxed")
        assert updated.status == AnnotationStatus.NEEDS_HUMAN_REVIEW

    async def test_protected_section_not_modified(self, loaded_store, event_bus):
        """Processor skips sections with PROTECTED annotation."""
        from documenter.src.annotations import AnnotationHandler
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        consensus = _mock_consensus(Verdict.ACCEPT)

        cfg = Config.__new__(Config)
        cfg._data = {
            "documenter": {
                "context": {"max_tokens": 8000},
                "max_annotation_attempts": 3,
                "max_disputes_before_shelve": 3,
            }
        }
        cfg._project = None

        sec = _section(sid="sec-protected", content="Do not touch.")
        await store.create_section(sec)

        # Create a PROTECTED annotation on the section
        prot = _annotation(
            aid="prot-1", section_id="sec-protected",
            type=AnnotationType.PROTECTED, status=AnnotationStatus.OPEN,
        )
        await store.create_annotation(prot)

        # Create a COMMENT annotation on the same section
        ann = _annotation(aid="ann-prot", section_id="sec-protected")
        await store.create_annotation(ann)

        handler = AnnotationHandler(store, event_bus)
        protected = await handler.get_protected_sections("proj-1")
        assert "sec-protected" in protected

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        await processor.address_annotation(ann, project)

        # Section content should not have changed
        updated_sec = await store.get_section("sec-protected")
        assert updated_sec.content == "Do not touch."


# ── ContextBuilder Tests ─────────────────────────────────────


class TestContextBuilder:
    async def test_context_builder_token_budget(self, loaded_store):
        """Context truncated to max_tokens."""
        from documenter.src.context import ContextBuilder
        from shared.config import Config

        store = loaded_store

        # Create sections with long content
        for i in range(10):
            await store.create_section(
                _section(sid=f"sec-{i}", order_index=i,
                         content="x " * 500, establishes=[f"concept_{i}"])
            )

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"context": {"max_tokens": 200}}}
        cfg._project = None

        builder = ContextBuilder(store, cfg)
        ins = _insight()
        project = _project()

        ctx = await builder.build_for_insight(ins, project, max_tokens=200)
        estimated_tokens = builder.estimate_tokens(ctx)
        assert estimated_tokens <= 200

    async def test_context_builder_dedup(self, loaded_store):
        """Same section not included twice in context."""
        from documenter.src.context import ContextBuilder
        from shared.config import Config

        store = loaded_store
        # Create section that is both recent and tag-related
        sec = _section(
            sid="sec-overlap", order_index=0,
            content="Overlap content.", establishes=["fano"],
        )
        await store.create_section(sec)

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"context": {"max_tokens": 8000}}}
        cfg._project = None

        builder = ContextBuilder(store, cfg)
        ins = _insight(tags=["fano"])
        project = _project()

        ctx = await builder.build_for_insight(ins, project)
        # The section content should appear exactly once
        assert ctx.count("Overlap content.") == 1


# ── Renderer Tests ───────────────────────────────────────────


def _verified_fano(text="The 7 cyclic difference triples mod 7 form PG(2,2)."):
    from shared.verification import VerificationOutcome, verify_fano_incidence

    record = verify_fano_incidence(
        list(range(7)), [[i, (i + 1) % 7, (i + 3) % 7] for i in range(7)],
        source_insight_id="finite", statement_text=text,
    )
    assert record.outcome == VerificationOutcome.CONFIRMED
    return _insight(iid="finite", text=text, review_record={"verification": record.to_dict()})


async def test_digest_gate_replay_and_fresh_incorporation(loaded_store, event_bus):
    from documenter.src.engine import DocumenterEngine
    from shared.config import Config
    from shared.verification import statement_digest

    project = _project()
    llm = _mock_llm()
    engine = DocumenterEngine(loaded_store, event_bus, llm, _mock_consensus(), Config())
    await engine.initialize()
    original = _verified_fano()
    await loaded_store.create_insight(original)
    event = Event("explorer.insight.attested", _now(), "explorer", {
        "insight_id": original.id, "statement_digest": statement_digest(original.text),
    }, _gen_id())
    await event_bus.publish(event)
    assert engine._insight_queue.get_nowait() == original.id
    item, = await engine._planner.plan_cycle(project.id)

    fresh = _verified_fano("The seven cyclic triples mod 7 form a Fano plane.")
    await loaded_store.update_insight(original.id, text=fresh.text)
    mutated = await loaded_store.get_insight(original.id)
    await event_bus.publish(event)
    await engine._on_insight_attested(replace(event, payload={"insight_id": original.id}))
    assert engine._insight_queue.empty()
    assert await engine._planner.plan_cycle(project.id) == []
    await engine._processor.incorporate_insight(mutated, project)
    await engine._execute_item(item, project)
    assert await loaded_store.list_sections(project.id) == []
    assert await loaded_store.get_insight(original.id) == mutated
    assert engine._planner.llm_invocations == 0
    llm.send_structured.assert_not_awaited()

    await loaded_store.update_insight(original.id, review_record=fresh.review_record)
    await event_bus.publish(event)
    assert engine._insight_queue.empty()
    current = replace(event, payload={"insight_id": fresh.id, "statement_digest": statement_digest(fresh.text)})
    await event_bus.publish(current)
    assert engine._insight_queue.get_nowait() == fresh.id
    item, = await engine._planner.plan_cycle(project.id)
    await engine._execute_item(item, project)
    saved, = await loaded_store.list_sections(project.id)
    assert saved.source_insight_id == fresh.id
    assert (await loaded_store.get_insight(fresh.id)).status == InsightStatus.INCORPORATED
    assert engine._planner.new_invocations == 2
    assert engine._planner.completed_reviews == 0


@pytest.mark.parametrize("strict,record,digest", [
    (True, None, False), (False, {"verification": None}, False), (False, None, True),
])
async def test_digest_gate_missing_evidence(loaded_store, event_bus, strict, record, digest):
    from documenter.src.engine import DocumenterEngine
    from shared.config import Config
    from shared.verification import statement_digest

    config = Config()
    config._data = {"documenter": {"require_verified_attestation": strict}}
    engine = DocumenterEngine(loaded_store, event_bus, _mock_llm(), _mock_consensus(), config)
    insight = _insight(review_record=record)
    await loaded_store.create_insight(insight)
    payload = {"insight_id": insight.id}
    if digest:
        payload["statement_digest"] = statement_digest(insight.text)
    await engine._on_insight_attested(Event("explorer.insight.attested", _now(), "explorer", payload, _gen_id()))
    assert engine._insight_queue.empty()
    assert await engine._planner.plan_cycle(insight.project_id) == []
    await engine._processor.incorporate_insight(insight, _project())
    assert engine._planner.llm_invocations == 0
    assert await loaded_store.list_sections(insight.project_id) == []


@pytest.mark.parametrize("report,revise", [
    ('{"understood":true,"undefined_jargon":["incidence"]}', True),
    ('{"understood":false,"undefined_jargon":[]}', True),
    ('{"understood":true,"undefined_jargon":[]}', False),
])
async def test_companion_and_blind_reader(loaded_store, event_bus, tmp_path, report, revise):
    from documenter.src.engine import DocumenterEngine
    from shared.config import Config
    from shared.verification import statement_digest

    project = _project()
    config = Config()
    config._data = {"documenter": {"blind_reader_enabled": True}}
    llm, consensus = _mock_llm(), _mock_consensus()
    engine = DocumenterEngine(loaded_store, event_bus, llm, consensus, config)
    insight = _verified_fano()
    await loaded_store.create_insight(insight)
    dense = "# Seven dots\nConsider incidence."
    clear = "# Seven dots\nIncidence means a dot sits on a line.\n\nA --- B --- C"
    proof = "Formal proof: enumerate the 21 pairs."
    suffix = "\n\n---PROOF_ROOM---\n" + proof
    llm.send_structured.side_effect = [_make_llm_response("{}"), _make_llm_response(report)]
    llm.send.side_effect = [_make_llm_response(dense + suffix), _make_llm_response(clear)]
    await engine._execute_item(WorkItem("insight", insight.id, 50), project)
    draft_prompt = llm.send.await_args_list[0].args[1]
    for requirement in ("Everyday Intuitive Anchor", "Concrete Worked Example", "ASCII/Mermaid",
                        "Where the Analogy Breaks", "Honest Verification Badge", "---PROOF_ROOM---"):
        assert requirement in draft_prompt
    blind = llm.send_structured.await_args.args[1]
    assert dense in blind
    for excluded in (proof, "---PROOF_ROOM---", project.goal, insight.text):
        assert excluded not in blind
    assert llm.send.await_count == 1 + int(revise)
    assert engine._planner.new_invocations == 3 + int(revise)
    if revise:
        assert report in llm.send.await_args.args[1]
    section, = await loaded_store.list_sections(project.id)
    assert section.content == (clear if revise else dense) + suffix
    assert section.content in consensus.run.await_args.kwargs["task"].get_prompt(1, [], "one")

    await engine._renderer.save(project, tmp_path)
    main = (tmp_path / "main.md").read_text()
    path = f"appendix/sec-{section.id}.md"
    assert "Companion Guide" in main and f"[Proof Room]({path})" in main
    assert ("a dot sits on a line" if revise else "Consider incidence") in main
    assert proof not in main and "---PROOF_ROOM---" not in main and main.count("Seven dots") == 1
    dossier = (tmp_path / path).read_text()
    for detail in (proof, insight.id, insight.text, statement_digest(insight.text),
                   "fano_pg22_exhaustive_v1", "checked_point_pairs", "confirmed", "../main.md"):
        assert detail in dossier
    await loaded_store.update_insight(insight.id, text="Different claim")
    await engine._renderer.save(project, tmp_path)
    assert "stale or invalid" in (tmp_path / path).read_text()


class TestRenderer:
    async def test_render_ordered(self, loaded_store):
        """Sections rendered in order_index sequence."""
        from documenter.src.renderer import Renderer
        from shared.config import Config

        store = loaded_store
        await store.create_section(_section(sid="s3", title="Third", order_index=3))
        await store.create_section(_section(sid="s1", title="First", order_index=1))
        await store.create_section(_section(sid="s2", title="Second", order_index=2))

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"document_dir": "/tmp/doc"}}
        cfg._project = None

        renderer = Renderer(store, cfg)
        project = _project()
        md = await renderer.render(project)

        pos_first = md.index("First")
        pos_second = md.index("Second")
        pos_third = md.index("Third")
        assert pos_first < pos_second < pos_third

    async def test_render_no_inline_annotations(self, loaded_store):
        """Annotations not baked into markdown."""
        from documenter.src.renderer import Renderer
        from shared.config import Config

        store = loaded_store
        await store.create_section(_section(sid="s1", order_index=1))
        ann = _annotation(aid="ann-1", section_id="s1", content="Please fix this")
        await store.create_annotation(ann)

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"document_dir": "/tmp/doc"}}
        cfg._project = None

        renderer = Renderer(store, cfg)
        project = _project()
        md = await renderer.render(project)

        assert "Please fix this" not in md

    async def test_save_archives_when_content_changes(self, loaded_store, tmp_path):
        """Changed content writes both main.md and a timestamped archive copy."""
        from documenter.src.renderer import Renderer
        from shared.config import Config

        store = loaded_store
        await store.create_section(_section(sid="s1", title="Updated", content="New body."))

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"document_dir": str(tmp_path)}}
        cfg._project = None

        renderer = Renderer(store, cfg)
        project = _project()
        output_dir = tmp_path / "document"
        output_dir.mkdir()
        (output_dir / "main.md").write_text("old content", encoding="utf-8")

        fixed_now = datetime(2026, 4, 10, 12, 30, 45, tzinfo=timezone.utc)
        with patch("documenter.src.renderer.datetime") as mock_datetime:
            mock_datetime.now.return_value = fixed_now
            await renderer.save(project, output_dir)

        expected_md = await renderer.render(project)
        archive_path = output_dir / "archive" / "document_20260410_123045.md"

        assert (output_dir / "main.md").read_text(encoding="utf-8") == expected_md
        assert archive_path.read_text(encoding="utf-8") == expected_md

    async def test_save_skips_archive_when_content_is_unchanged(self, loaded_store, tmp_path):
        """Unchanged content updates main.md without creating an archive copy."""
        from documenter.src.renderer import Renderer
        from shared.config import Config

        store = loaded_store
        await store.create_section(_section(sid="s1", title="Stable", content="Same body."))

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"document_dir": str(tmp_path)}}
        cfg._project = None

        renderer = Renderer(store, cfg)
        project = _project()
        output_dir = tmp_path / "document"

        expected_md = await renderer.render(project)
        output_dir.mkdir()
        (output_dir / "main.md").write_text(expected_md, encoding="utf-8")

        await renderer.save(project, output_dir)

        assert (output_dir / "main.md").read_text(encoding="utf-8") == expected_md
        assert not (output_dir / "archive").exists()


# ── Canonicalization Tests ───────────────────────────────────


class TestCanonicalization:
    def test_concept_canonicalization(self):
        """'The Fano Plane' -> 'fano_plane'."""
        from documenter.src.context import canonicalize

        assert canonicalize("The Fano Plane") == "fano_plane"
        assert canonicalize("Fano plane") == "fano_plane"
        assert canonicalize("market entry strategy") == "market_entry_strategy"
        assert canonicalize("Market-Entry Strategy") == "market_entry_strategy"
        assert canonicalize("  A big idea  ") == "big_idea"
        assert canonicalize("an example") == "example"


# ── Annotation Handler Tests ────────────────────────────────


class TestAnnotationHandler:
    async def test_handle_new_annotation(self, loaded_store, event_bus):
        """AnnotationHandler creates annotation from event."""
        from documenter.src.annotations import AnnotationHandler

        store = loaded_store
        # Create the section referenced by the annotation
        await store.create_section(_section(sid="sec-1"))

        handler = AnnotationHandler(store, event_bus)
        event = Event(
            topic="user.annotation.created",
            timestamp=_now(), source="test",
            payload={
                "annotation_id": "ann-evt-1",
                "project_id": "proj-1",
                "type": "comment",
                "section_id": "sec-1",
                "content": "Needs more detail.",
            },
            correlation_id="corr-1",
        )

        await handler.handle_new_annotation(event)

        ann = await store.get_annotation("ann-evt-1")
        assert ann is not None
        assert ann.status == AnnotationStatus.OPEN
        assert ann.type == AnnotationType.COMMENT


# ── Transaction Rollback Test ────────────────────────────────


class TestTransaction:
    async def test_transaction_rollback(self, loaded_store, event_bus):
        """Failure mid-incorporate -> all changes reverted."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        # Draft succeeds, but consensus raises an unexpected error
        consensus = AsyncMock()
        consensus.run.side_effect = RuntimeError("Unexpected crash")

        cfg = Config.__new__(Config)
        cfg._data = {
            "documenter": {
                "context": {"max_tokens": 8000},
                "max_disputes_before_shelve": 3,
            }
        }
        cfg._project = None

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        ins = _insight(iid="ins-rollback")
        await store.create_insight(ins)

        with pytest.raises(RuntimeError):
            await processor.incorporate_insight(ins, project)

        # No sections should have been committed
        sections = await store.list_sections("proj-1")
        assert len(sections) == 0

        # Insight status should be unchanged (not INCORPORATED)
        updated = await store.get_insight("ins-rollback")
        assert updated.status == InsightStatus.ATTESTED


# ── Tests: _parse_json fallback paths ────────────────────────────────────────

class TestParseJsonFallback:
    """Cover processor.py lines 176-177 (JSONDecodeError → safe fallback)."""

    def test_parse_json_strips_markdown_fence(self):
        from documenter.src.processor import _parse_json

        result = _parse_json('```json\n{"is_duplicate": true, "prerequisites": ["a"]}\n```')
        assert result == {"is_duplicate": True, "prerequisites": ["a"], "concepts": []}

    def test_parse_json_strips_plain_fence(self):
        from documenter.src.processor import _parse_json

        result = _parse_json('```\n{"is_duplicate": false, "concepts": ["b", "c"]}\n```')
        assert result == {"is_duplicate": False, "prerequisites": [], "concepts": ["b", "c"]}

    def test_parse_json_passes_valid_json(self):
        from documenter.src.processor import _parse_json

        result = _parse_json('{"is_duplicate": true, "prerequisites": ["x"]}')
        assert result == {"is_duplicate": True, "prerequisites": ["x"], "concepts": []}

    def test_parse_json_falls_back_on_malformed_json(self):
        from documenter.src.processor import _parse_json

        result = _parse_json('not valid json at all')
        assert result == {"is_duplicate": False, "prerequisites": [], "concepts": []}

    def test_parse_json_falls_back_on_fence_with_malformed_content(self):
        from documenter.src.processor import _parse_json

        result = _parse_json('```json\nbroken: json [[[\n```')
        assert result == {"is_duplicate": False, "prerequisites": [], "concepts": []}

    def test_parse_json_strips_fence_then_falls_back_on_malformed(self):
        from documenter.src.processor import _parse_json

        result = _parse_json('```\ntrash content here\n```')
        assert result == {"is_duplicate": False, "prerequisites": [], "concepts": []}

    def test_parse_json_strips_whitespace(self):
        from documenter.src.processor import _parse_json

        result = _parse_json('  \n{"is_duplicate": true}  \n')
        assert result == {"is_duplicate": True, "prerequisites": [], "concepts": []}

    async def test_incorporate_non_transient_error_propagates(self, loaded_store, event_bus):
        """Non-transient LLMError is re-raised, not swallowed (line 69)."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        # Non-transient error: the `raise` at line 69
        llm.send.side_effect = LLMError("auth failed", backend="claude", is_transient=False)
        consensus = _mock_consensus()

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"context": {"max_tokens": 8000}, "max_disputes_before_shelve": 3}}
        cfg._project = None

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        ins = _insight(iid="ins-nontransient")
        await store.create_insight(ins)

        with pytest.raises(LLMError) as exc_info:
            await processor.incorporate_insight(ins, project)
        assert exc_info.value.is_transient is False

    async def test_incorporate_creates_prerequisite_concepts(self, loaded_store, event_bus):
        """Dedup returning prerequisites triggers concept creation (lines 88-90)."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        # Dedup response includes a prerequisite not yet in the store
        llm.send_structured.return_value = _make_llm_response(
            '{"is_duplicate": false, "prerequisites": ["Euler characteristic"], "concepts": []}'
        )
        consensus = _mock_consensus(Verdict.ACCEPT)

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"context": {"max_tokens": 8000}, "max_disputes_before_shelve": 3}}
        cfg._project = None

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        ins = _insight(iid="ins-prereq")
        await store.create_insight(ins)

        await processor.incorporate_insight(ins, project)

        # Concept should have been created for the prerequisite
        concept = await store.get_concept("euler_characteristic", project.id)
        assert concept is not None
        assert concept.name == "Euler characteristic"

    async def test_address_protected_annotation_type_skips(self, loaded_store, event_bus):
        """Annotation with type PROTECTED returns early (line 138)."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        consensus = _mock_consensus()

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"context": {"max_tokens": 8000}}}
        cfg._project = None

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        # Create the section FK needed before inserting annotation
        await store.create_section(_section(sid="sec-protec"))
        # PROTECTED type annotation — should return without calling LLM
        ann = _annotation(aid="ann-protected", type=AnnotationType.PROTECTED, section_id="sec-protec")
        await store.create_annotation(ann)

        await processor.address_annotation(ann, project)

        # No LLM call should have been made
        llm.send.assert_not_called()

        # No LLM call should have been made
        llm.send.assert_not_called()

    async def test_address_annotation_no_section_skips(self, loaded_store, event_bus):
        """Annotation with no section_id returns early (line 145)."""
        from documenter.src.context import ContextBuilder
        from documenter.src.processor import Processor
        from shared.config import Config

        store = loaded_store
        llm = _mock_llm()
        consensus = _mock_consensus()

        cfg = Config.__new__(Config)
        cfg._data = {"documenter": {"context": {"max_tokens": 8000}}}
        cfg._project = None

        ctx_builder = ContextBuilder(store, cfg)
        processor = Processor(store, llm, consensus, event_bus, ctx_builder, cfg)
        project = _project()

        # Annotation with no section_id — should return at line 145
        ann = _annotation(aid="ann-nosection", section_id=None)
        await store.create_annotation(ann)

        await processor.address_annotation(ann, project)

        # No LLM call should have been made
        llm.send.assert_not_called()


@pytest.fixture
async def incorporation(tmp_path, event_bus):
    from documenter.src.context import ContextBuilder
    from documenter.src.processor import Processor
    from shared.config import Config

    store = StateStore(tmp_path / "document.db")
    await store.connect()
    try:
        project = _project()
        await store.create_project(project)
        cfg = Config.__new__(Config)
        cfg._data = {}
        cfg._project = None
        llm = _mock_llm()
        llm.send_structured.return_value = _make_llm_response(
            '{"prerequisites": ["Base Topic"], "concepts": ["New Topic"]}'
        )
        consensus = _mock_consensus()
        processor = Processor(store, llm, consensus, event_bus, ContextBuilder(store, cfg), cfg)
        yield store, project, processor, llm, consensus
    finally:
        await store.close()


async def _assert_no_document(store, project):
    assert await store.list_sections(project.id) == []
    assert await store.list_concepts(project.id) == []


async def test_transient_draft_leaves_no_prerequisite(incorporation):
    store, project, processor, llm, consensus = incorporation
    ins = _insight(dispute_count=1, transient_failure_count=2)
    await store.create_insight(ins)
    llm.send.side_effect = LLMError("busy", backend="claude", is_transient=True)
    await processor.incorporate_insight(ins, project)
    llm.send.assert_awaited_once()
    consensus.run.assert_not_awaited()
    current = await store.get_insight(ins.id)
    assert current == replace(ins, status=InsightStatus.TRANSIENT_FAILURE,
                              transient_failure_count=3, updated_at=current.updated_at)
    assert await store.get_concept("base_topic", project.id) is None
    await _assert_no_document(store, project)


async def test_model_preparation_releases_write_scope(incorporation):
    store, project, processor, llm, consensus = incorporation
    ins = _insight()
    await store.create_insight(ins)

    async def check_scope(*args, **kwargs):
        assert store._owner is not asyncio.current_task()
        return DEFAULT

    for callback in (llm.send_structured, llm.send, consensus.run):
        callback.side_effect = check_scope
    await processor.incorporate_insight(ins, project)
    consensus.run.assert_awaited_once()


@pytest.mark.parametrize("case", ["missing", "foreign", "stale", "status", "time", "section"])
async def test_eligibility(incorporation, case):
    store, project, processor, llm, consensus = incorporation
    fields = {
        "foreign": {"project_id": "other"},
        "status": {"status": InsightStatus.DISPUTED},
        "time": {"incorporated_at": _now()},
        "section": {"incorporated_in_section": "linked"},
    }
    await store.create_project(_project("other"))
    ins = _insight(**fields.get(case, {}))
    if case != "missing":
        await store.create_insight(ins)
    supplied = replace(ins, tags=["changed"]) if case == "stale" else ins
    await processor.incorporate_insight(supplied, project)
    llm.send_structured.assert_not_awaited()
    llm.send.assert_not_awaited()
    consensus.run.assert_not_awaited()
    assert await store.get_insight(ins.id) == (None if case == "missing" else ins)
    await _assert_no_document(store, project)


@pytest.mark.parametrize("count,status", [
    (0, InsightStatus.INCORPORATED), (1, InsightStatus.DISPUTED), (2, InsightStatus.SHELVED),
])
async def test_outcomes(incorporation, count, status):
    store, project, processor, llm, consensus = incorporation
    ins = _insight(dispute_count=count)
    await store.create_insight(ins)
    if status == InsightStatus.INCORPORATED:
        llm.send_structured.return_value = _make_llm_response('{"is_duplicate": true}')
    else:
        consensus.run.return_value = _make_consensus(Verdict.REJECT)
        count += 1
    await processor.incorporate_insight(ins, project)
    if status == InsightStatus.INCORPORATED:
        llm.send.assert_not_awaited()
        consensus.run.assert_not_awaited()
    current = await store.get_insight(ins.id)
    assert current == replace(ins, status=status, dispute_count=count, updated_at=current.updated_at)
    await _assert_no_document(store, project)


@pytest.mark.parametrize("error", [
    LLMError("fatal", backend="claude", is_transient=False), RuntimeError("unexpected"),
    asyncio.CancelledError(),
])
async def test_outcomes_propagate(incorporation, error):
    store, project, processor, llm, consensus = incorporation
    ins = _insight()
    await store.create_insight(ins)
    consensus.run.side_effect = error
    with pytest.raises(type(error)) as caught:
        await processor.incorporate_insight(ins, project)
    assert caught.value is error
    assert await store.get_insight(ins.id) == ins
    await _assert_no_document(store, project)


@pytest.mark.parametrize("change", [
    "text", "timestamp", "status", "foreign", "incorporated", "duplicate", "reject", "shelve", "transient",
])
async def test_stale_preparation(incorporation, change):
    store, project, processor, llm, consensus = incorporation
    await store.create_project(_project("other"))
    ins = _insight(dispute_count=2 if change == "shelve" else 0)
    await store.create_insight(ins)
    changes = {
        "text": dict(text="edited", updated_at=ins.updated_at),
        "timestamp": dict(updated_at=ins.updated_at + timedelta(seconds=1)),
        "status": dict(status=InsightStatus.SHELVED),
        "foreign": dict(project_id="other"),
        "incorporated": dict(status=InsightStatus.INCORPORATED, incorporated_at=_now()),
    }
    newer = None

    async def invalidate(*args, **kwargs):
        nonlocal newer
        fields = changes.get(change, dict(dispute_count=7, transient_failure_count=5,
                                          updated_at=ins.updated_at))
        await store.update_insight(ins.id, **fields)
        newer = await store.get_insight(ins.id)
        assert newer == replace(ins, updated_at=newer.updated_at, **{
            k: v for k, v in fields.items() if k != "updated_at"
        })
        if "updated_at" in fields:
            assert newer.updated_at == fields["updated_at"]
        if change == "duplicate":
            return _make_llm_response('{"is_duplicate": true}')
        if change == "transient":
            raise LLMError("busy", backend="claude", is_transient=True)
        return _make_consensus(Verdict.REJECT if change in ("reject", "shelve") else Verdict.ACCEPT)

    callback = llm.send_structured if change == "duplicate" else consensus.run
    callback.side_effect = invalidate
    await processor.incorporate_insight(ins, project)
    callback.assert_awaited_once()
    llm.send_structured.assert_awaited_once()
    assert await store.get_insight(ins.id) == newer
    await _assert_no_document(store, project)
    await _assert_no_document(store, _project("other"))


@pytest.mark.parametrize("phase", ["dedup", "draft", "consensus"])
async def test_concurrent_writer(incorporation, phase):
    store, project, processor, llm, consensus = incorporation
    ins = _insight()
    await store.create_insight(ins)
    paused, resume = asyncio.Event(), asyncio.Event()

    async def wait_for_writer(*args, **kwargs):
        paused.set()
        await resume.wait()
        return DEFAULT

    callbacks = {"dedup": llm.send_structured, "draft": llm.send, "consensus": consensus.run}
    callbacks[phase].side_effect = wait_for_writer
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        tasks.create_task(processor.incorporate_insight(ins, project))
        await paused.wait()
        await _assert_no_document(store, project)
        other = _section()
        await store.create_section(other)
        assert await store.get_section(other.id) == other
        resume.set()
    first, second = await store.list_sections(project.id)
    assert first == other
    assert second.order_index == 1 and second.source_insight_id == ins.id


async def test_concurrent_consensus_child(incorporation):
    store, project, processor, llm, consensus = incorporation
    ins = _insight()
    await store.create_insight(ins)
    event = Event("review", _now(), "test", {}, _gen_id())

    async def publish(*args, **kwargs):
        await asyncio.create_task(store.persist_event(event))
        return DEFAULT

    consensus.run.side_effect = publish
    async with asyncio.timeout(5):
        await processor.incorporate_insight(ins, project)
    assert await store.list_events() == [event]


async def test_concurrent_incorporations(incorporation):
    store, project, processor, llm, consensus = incorporation
    ins = _insight()
    await store.create_insight(ins)
    ready = asyncio.Barrier(2)

    async def synchronize(*args, **kwargs):
        await ready.wait()
        return DEFAULT

    consensus.run.side_effect = synchronize
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        for _ in range(2):
            tasks.create_task(processor.incorporate_insight(ins, project))
    assert consensus.run.await_count == 2
    section, = await store.list_sections(project.id)
    assert section.source_insight_id == ins.id
    assert (await store.get_insight(ins.id)).incorporated_in_section == section.id


@pytest.mark.parametrize("stage", ["prerequisite", "cancel", "section", "established"])
async def test_atomic_rollback(incorporation, monkeypatch, stage):
    store, project, processor, llm, consensus = incorporation
    ins = _insight()
    await store.create_insight(ins)
    independent, subsequent = _insight(), _insight()
    await store.create_insight(independent)
    written, resume = asyncio.Event(), asyncio.Event()
    method = "create_section" if stage == "section" else "create_concept"
    original = getattr(store, method)

    async def interrupt(record):
        await original(record)
        if stage == "established" and record.established_in_section is None:
            return
        written.set()
        await resume.wait()
        raise RuntimeError("after insert")

    monkeypatch.setattr(store, method, interrupt)
    async with asyncio.timeout(5):
        task = asyncio.create_task(processor.incorporate_insight(ins, project))
        try:
            await written.wait()
            assert store._owner is task
            if stage == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                resume.set()
                with pytest.raises(RuntimeError, match="after insert"):
                    await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await store.create_insight(subsequent)
        await store.close()
        await store.connect()
    await _assert_no_document(store, project)
    for expected in (ins, independent, subsequent):
        assert await store.get_insight(expected.id) == expected


async def test_atomic_success(incorporation):
    store, project, processor, llm, consensus = incorporation
    ins = _insight()
    await store.create_insight(ins)
    await processor.incorporate_insight(ins, project)
    await store.close()
    await store.connect()
    section, = await store.list_sections(project.id)
    assert section.source_insight_id == ins.id
    assert section.requires == ["base_topic"]
    assert section.establishes == ["new_topic"]
    assert (await store.get_concept("base_topic", project.id)).established_in_section is None
    assert (await store.get_concept("new_topic", project.id)).established_in_section == section.id
    current = await store.get_insight(ins.id)
    assert current.incorporated_at is not None
    assert current == replace(ins, status=InsightStatus.INCORPORATED, incorporated_at=current.incorporated_at,
                              incorporated_in_section=section.id, updated_at=current.updated_at)


def _recording_store_double():
    dbl = MagicMock()
    dbl.get_section = AsyncMock(return_value=None)
    dbl.get_annotation = AsyncMock(return_value=None)
    dbl.list_sections = AsyncMock(return_value=[])
    dbl.list_annotations = AsyncMock(return_value=[])
    dbl.create_annotation = AsyncMock(return_value=None)
    dbl.update_section = AsyncMock(return_value=None)
    dbl.update_annotation = AsyncMock(return_value=None)
    tx = MagicMock()
    tx.__aenter__ = AsyncMock(return_value=None)
    tx.__aexit__ = AsyncMock(return_value=False)
    dbl.transaction = MagicMock(return_value=tx)
    return dbl


async def test_handler_rejects_invalid_and_foreign_annotations(event_bus):
    from documenter.src.annotations import AnnotationHandler
    from shared.errors import StoreError

    bad_required = (None, "", "   ", "\t\n", "\u00a0", False, 0, [], {})
    bad_sections = ("", "   ", "\t", "\n", "\u00a0", False, 0, [], {}, ["sec-a"], {"id": "sec-a"})

    # Foreign section rejection in both directions (RED failure point on base)
    for local, foreign in (("alpha", "beta"), ("beta", "alpha")):
        dbl = _recording_store_double()
        dbl.get_section.return_value = _section(foreign, sid=f"sec-{foreign}")
        handler = AnnotationHandler(dbl, event_bus)
        ev = Event("user.annotation.created", _now(), "test", {
            "annotation_id": f"ann-{local}",
            "project_id": local,
            "type": "comment",
            "section_id": f"sec-{foreign}",
            "content": "foreign",
        }, "corr-1")
        with pytest.raises(StoreError):
            await handler.handle_new_annotation(ev)
        dbl.create_annotation.assert_not_awaited()

    # Nonexistent section_id
    dbl = _recording_store_double()
    dbl.get_section.return_value = None
    handler = AnnotationHandler(dbl, event_bus)
    with pytest.raises(StoreError):
        await handler.handle_new_annotation(Event("user.annotation.created", _now(), "test", {
            "annotation_id": "ann-missing",
            "project_id": "alpha",
            "section_id": "no-such-sec",
        }, "corr-2"))
    dbl.create_annotation.assert_not_awaited()

    # Non-dict payloads
    for bad_payload in (None, [], "raw", 123):
        dbl = _recording_store_double()
        handler = AnnotationHandler(dbl, event_bus)
        ev = Event("user.annotation.created", _now(), "test", {}, "corr-3")
        object.__setattr__(ev, "payload", bad_payload)
        with pytest.raises(StoreError):
            await handler.handle_new_annotation(ev)
        dbl.get_section.assert_not_awaited()
        dbl.create_annotation.assert_not_awaited()

    # Malformed required annotation_id / project_id
    for bad in bad_required:
        for field in ("annotation_id", "project_id"):
            dbl = _recording_store_double()
            dbl.get_section.return_value = _section("alpha", sid="sec-a")
            handler = AnnotationHandler(dbl, event_bus)
            payload = {"annotation_id": "ann-ok", "project_id": "alpha", "section_id": "sec-a"}
            payload[field] = bad
            with pytest.raises(StoreError):
                await handler.handle_new_annotation(Event("user.annotation.created", _now(), "test", payload, "c"))
            dbl.get_section.assert_not_awaited()
            dbl.create_annotation.assert_not_awaited()

    # Malformed section_id must not call get_section even if double would return a local section
    for bad_sec in bad_sections:
        dbl = _recording_store_double()
        dbl.get_section.return_value = _section("alpha", sid="sec-a")
        handler = AnnotationHandler(dbl, event_bus)
        with pytest.raises(StoreError):
            await handler.handle_new_annotation(Event("user.annotation.created", _now(), "test", {
                "annotation_id": "ann-ok",
                "project_id": "alpha",
                "section_id": bad_sec,
            }, "c"))
        dbl.get_section.assert_not_awaited()
        dbl.create_annotation.assert_not_awaited()

    # Valid local section_id and valid section_id=None controls
    dbl = _recording_store_double()
    dbl.get_section.return_value = _section("alpha", sid="sec-a")
    handler = AnnotationHandler(dbl, event_bus)
    await handler.handle_new_annotation(Event("user.annotation.created", _now(), "test", {
        "annotation_id": "ann-local",
        "project_id": "alpha",
        "section_id": "sec-a",
        "content": "ok",
    }, "c"))
    dbl.create_annotation.assert_awaited_once()

    dbl_none = _recording_store_double()
    handler_none = AnnotationHandler(dbl_none, event_bus)
    await handler_none.handle_new_annotation(Event("user.annotation.created", _now(), "test", {
        "annotation_id": "ann-none",
        "project_id": "alpha",
        "section_id": None,
        "content": "ok-wide",
    }, "c"))
    dbl_none.get_section.assert_not_awaited()
    dbl_none.create_annotation.assert_awaited_once()


async def test_context_rejects_invalid_and_foreign_annotations(tmp_path):
    from documenter.src.context import ContextBuilder
    from shared.config import Config
    from shared.errors import StoreError

    cfg = Config.__new__(Config)
    cfg._data = {"documenter": {"context": {"max_tokens": 8000}}}
    cfg._project = None

    # Bidirectional foreign section rejection via recording double (RED failure point on base)
    for local, foreign in (("alpha", "beta"), ("beta", "alpha")):
        dbl = _recording_store_double()
        ann_f = _annotation(local, aid=f"ann-{local}", section_id=f"sec-{foreign}")
        dbl.get_annotation.return_value = ann_f
        dbl.get_section.return_value = _section(foreign, sid=f"sec-{foreign}", content=f"FOREIGN-{foreign}")
        builder = ContextBuilder(dbl, cfg)
        with pytest.raises(StoreError):
            await builder.build_for_annotation(ann_f, _project(local))

    # (a) Malformed section_id and required IDs perform zero store lookups
    bad_required = (None, "", "   ", "\t\n", "\u00a0", False, 0, [], {})
    bad_sections = ("", "   ", "\t", "\n", "\u00a0", False, 0, [], {}, ["sec-a"], {"id": "sec-a"})
    for bad_sec in bad_sections:
        dbl = _recording_store_double()
        ann_bad = _annotation("alpha", aid="ann-bad-sec", section_id=bad_sec)
        dbl.get_annotation.return_value = ann_bad
        dbl.get_section.return_value = _section("alpha", sid="sec-a")
        builder = ContextBuilder(dbl, cfg)
        with pytest.raises(StoreError):
            await builder.build_for_annotation(ann_bad, _project("alpha"))
        dbl.get_annotation.assert_not_awaited()
        dbl.get_section.assert_not_awaited()

    for bad_req in bad_required:
        for target in ("proj", "ann_id", "ann_proj"):
            dbl = _recording_store_double()
            builder = ContextBuilder(dbl, cfg)
            proj = _project(bad_req) if target == "proj" else _project("alpha")
            ann = _annotation(
                bad_req if target == "ann_proj" else "alpha",
                id=bad_req if target == "ann_id" else "ann-1",
                section_id="sec-a",
            )
            with pytest.raises(StoreError):
                await builder.build_for_annotation(ann, proj)
            dbl.get_annotation.assert_not_awaited()
            dbl.get_section.assert_not_awaited()

    # Mismatched annotation.project_id with local section, and nonexistent non-null section_id
    dbl_mismatch = _recording_store_double()
    ann_mis = _annotation("beta", aid="ann-mis", section_id="sec-a")
    dbl_mismatch.get_annotation.return_value = ann_mis
    dbl_mismatch.get_section.return_value = _section("alpha", sid="sec-a")
    with pytest.raises(StoreError):
        await ContextBuilder(dbl_mismatch, cfg).build_for_annotation(ann_mis, _project("alpha"))

    dbl_missing = _recording_store_double()
    ann_miss_sec = _annotation("alpha", aid="ann-miss-sec", section_id="missing-sec")
    dbl_missing.get_annotation.return_value = ann_miss_sec
    dbl_missing.get_section.return_value = None
    with pytest.raises(StoreError):
        await ContextBuilder(dbl_missing, cfg).build_for_annotation(ann_miss_sec, _project("alpha"))

    # (b), (c), (e) Real StateStore: unpersisted annotation, rebound annotation, and malformed neighbor exclusion
    real_store = StateStore(tmp_path / "ctx.db")
    await real_store.connect()
    try:
        proj_a = _project("alpha")
        await real_store.create_project(proj_a)
        await real_store.create_section(_section("alpha", sid="sec-prev", order_index=0, content="VALID-PREV"))
        await real_store.create_section(_section("alpha", sid="sec-a1", order_index=1, content="VALID-TARGET"))
        await real_store.create_section(_section("alpha", sid="\u00a0", order_index=2, content="SENTINEL-WS-NEIGHBOR"))
        await real_store.create_section(_section("alpha", sid="sec-a2", order_index=3, content="VALID-NEXT"))

        real_builder = ContextBuilder(real_store, cfg)

        # Unpersisted annotation with real local section
        unpersisted = _annotation("alpha", aid="ann-unpersisted", section_id="sec-a1")
        with pytest.raises(StoreError):
            await real_builder.build_for_annotation(unpersisted, proj_a)

        # Persisted annotation rebound from sec-a1 to sec-a2 while retaining original argument
        persisted = _annotation("alpha", aid="ann-rebound", section_id="sec-a1", content="TARGET-NOTE")
        await real_store.create_annotation(persisted)
        ctx_ok = await real_builder.build_for_annotation(persisted, proj_a)
        assert "SENTINEL-WS-NEIGHBOR" not in ctx_ok
        assert "VALID-PREV" in ctx_ok
        assert "VALID-TARGET" in ctx_ok
        assert "VALID-NEXT" in ctx_ok
        assert "TARGET-NOTE" in ctx_ok

        await real_store.update_annotation(persisted.id, section_id="sec-a2")
        with pytest.raises(StoreError):
            await real_builder.build_for_annotation(persisted, proj_a)

        # Valid persisted project-wide annotation control
        wide = _annotation("alpha", aid="ann-wide", section_id=None, content="WIDE-NOTE")
        await real_store.create_annotation(wide)
        ctx_wide = await real_builder.build_for_annotation(wide, proj_a)
        assert "WIDE-NOTE" in ctx_wide
    finally:
        await real_store.close()


async def test_processor_annotation_ownership_and_atomic_revalidation(tmp_path, event_bus):
    from documenter.src.context import ContextBuilder
    from documenter.src.processor import Processor
    from shared.config import Config
    from shared.errors import StoreError

    cfg = Config.__new__(Config)
    cfg._data = {"documenter": {"context": {"max_tokens": 8000}, "max_annotation_attempts": 3}}
    cfg._project = None

    # (a) Pre-delegation rejections with recording store and recording context double (RED failure point on base)
    for local, foreign in (("alpha", "beta"), ("beta", "alpha")):
        for ann_type in (AnnotationType.COMMENT, AnnotationType.PROTECTED):
            dbl = _recording_store_double()
            ann_f = _annotation(local, aid=f"ann-{local}-{ann_type.value}", type=ann_type, section_id=f"sec-{foreign}")
            dbl.get_annotation.return_value = ann_f
            dbl.get_section.return_value = _section(foreign, sid=f"sec-{foreign}")
            ctx_dbl = MagicMock()
            ctx_dbl.build_for_annotation = AsyncMock(return_value="ctx")
            llm = _mock_llm()
            cons = _mock_consensus(Verdict.ACCEPT)
            proc = Processor(dbl, llm, cons, event_bus, ctx_dbl, cfg)
            with pytest.raises(StoreError):
                await proc.address_annotation(ann_f, _project(local))
            ctx_dbl.build_for_annotation.assert_not_awaited()
            llm.send.assert_not_awaited()
            cons.run.assert_not_awaited()
            dbl.update_section.assert_not_awaited()
            dbl.update_annotation.assert_not_awaited()

    # Mismatched annotation.project_id (including PROTECTED), missing/stale persisted annotation, nonexistent section
    for ann_type in (AnnotationType.COMMENT, AnnotationType.PROTECTED):
        dbl = _recording_store_double()
        ann_mis = _annotation("beta", aid="ann-mis", type=ann_type, section_id="sec-a")
        dbl.get_annotation.return_value = ann_mis
        dbl.get_section.return_value = _section("alpha", sid="sec-a")
        ctx_dbl = MagicMock()
        ctx_dbl.build_for_annotation = AsyncMock(return_value="ctx")
        llm, cons = _mock_llm(), _mock_consensus()
        proc = Processor(dbl, llm, cons, event_bus, ctx_dbl, cfg)
        with pytest.raises(StoreError):
            await proc.address_annotation(ann_mis, _project("alpha"))
        ctx_dbl.build_for_annotation.assert_not_awaited()
        llm.send.assert_not_awaited()
        cons.run.assert_not_awaited()
        dbl.update_section.assert_not_awaited()
        dbl.update_annotation.assert_not_awaited()

    for persisted_val in (None, _annotation("alpha", aid="ann-stale", section_id="sec-other"), "missing-sec"):
        dbl = _recording_store_double()
        ann_in = _annotation("alpha", aid="ann-stale", section_id="sec-a")
        dbl.get_annotation.return_value = ann_in if persisted_val == "missing-sec" else persisted_val
        dbl.get_section.return_value = None if persisted_val == "missing-sec" else _section("alpha", sid="sec-a")
        ctx_dbl = MagicMock()
        ctx_dbl.build_for_annotation = AsyncMock(return_value="ctx")
        llm, cons = _mock_llm(), _mock_consensus()
        proc = Processor(dbl, llm, cons, event_bus, ctx_dbl, cfg)
        with pytest.raises(StoreError):
            await proc.address_annotation(ann_in, _project("alpha"))
        ctx_dbl.build_for_annotation.assert_not_awaited()
        llm.send.assert_not_awaited()
        cons.run.assert_not_awaited()
        dbl.update_section.assert_not_awaited()
        dbl.update_annotation.assert_not_awaited()

    # Malformed required IDs and malformed section_ids perform zero get_section, delegation, or write calls
    for bad_sec in ("", "   ", "\t", "\n", "\u00a0", False, 0, [], {}):
        dbl = _recording_store_double()
        ann_bad = _annotation("alpha", aid="ann-bad", section_id=bad_sec)
        dbl.get_annotation.return_value = ann_bad
        dbl.get_section.return_value = _section("alpha", sid="sec-a")
        ctx_dbl = MagicMock()
        ctx_dbl.build_for_annotation = AsyncMock(return_value="ctx")
        llm, cons = _mock_llm(), _mock_consensus()
        proc = Processor(dbl, llm, cons, event_bus, ctx_dbl, cfg)
        with pytest.raises(StoreError):
            await proc.address_annotation(ann_bad, _project("alpha"))
        dbl.get_annotation.assert_not_awaited()
        dbl.get_section.assert_not_awaited()
        ctx_dbl.build_for_annotation.assert_not_awaited()
        llm.send.assert_not_awaited()
        cons.run.assert_not_awaited()
        dbl.update_section.assert_not_awaited()
        dbl.update_annotation.assert_not_awaited()

    for bad_req in (None, "", "   ", "\t\n", "\u00a0", False, 0, [], {}):
        for target in ("proj", "ann_id", "ann_proj"):
            dbl = _recording_store_double()
            ctx_dbl = MagicMock()
            ctx_dbl.build_for_annotation = AsyncMock(return_value="ctx")
            llm, cons = _mock_llm(), _mock_consensus()
            proc = Processor(dbl, llm, cons, event_bus, ctx_dbl, cfg)
            proj = _project(bad_req) if target == "proj" else _project("alpha")
            ann = _annotation(
                bad_req if target == "ann_proj" else "alpha",
                id=bad_req if target == "ann_id" else "ann-ok",
                section_id="sec-a",
            )
            with pytest.raises(StoreError):
                await proc.address_annotation(ann, proj)
            dbl.get_annotation.assert_not_awaited()
            dbl.get_section.assert_not_awaited()
            ctx_dbl.build_for_annotation.assert_not_awaited()
            llm.send.assert_not_awaited()
            cons.run.assert_not_awaited()
            dbl.update_section.assert_not_awaited()
            dbl.update_annotation.assert_not_awaited()

    # Valid local PROTECTED type, valid local protected target section, and valid local section_id=None skip controls
    for skip_case in ("protected_type", "protected_target", "none_section"):
        dbl = _recording_store_double()
        ann_skip = _annotation(
            "alpha",
            aid=f"ann-{skip_case}",
            type=AnnotationType.PROTECTED if skip_case == "protected_type" else AnnotationType.COMMENT,
            section_id=None if skip_case == "none_section" else "sec-a",
        )
        dbl.get_annotation.return_value = ann_skip
        dbl.get_section.return_value = _section("alpha", sid="sec-a")
        if skip_case == "protected_target":
            dbl.list_annotations.return_value = [
                _annotation("alpha", aid="prot-lock", type=AnnotationType.PROTECTED, section_id="sec-a"),
            ]
        ctx_dbl = MagicMock()
        ctx_dbl.build_for_annotation = AsyncMock(return_value="ctx")
        llm, cons = _mock_llm(), _mock_consensus()
        proc = Processor(dbl, llm, cons, event_bus, ctx_dbl, cfg)
        await proc.address_annotation(ann_skip, _project("alpha"))
        ctx_dbl.build_for_annotation.assert_not_awaited()
        llm.send.assert_not_awaited()
        cons.run.assert_not_awaited()
        dbl.update_section.assert_not_awaited()
        dbl.update_annotation.assert_not_awaited()

    # Real StateStore scenarios (b) through (h)
    store = StateStore(tmp_path / "proc_ann.db")
    await store.connect()
    try:
        proj_a = _project("alpha")
        proj_b = _project("beta")
        await store.create_project(proj_a)
        await store.create_project(proj_b)

        # (b) Pre-context rebind paused right before real build_for_annotation
        await store.create_section(_section("alpha", sid="sec-b1", content="ORIG-B1"))
        await store.create_section(_section("alpha", sid="sec-b2", content="ORIG-B2"))
        ann_b = _annotation("alpha", aid="ann-b", section_id="sec-b1")
        await store.create_annotation(ann_b)
        real_ctx = ContextBuilder(store, cfg)
        orig_build = real_ctx.build_for_annotation
        expected_ann_b = None

        async def pre_ctx_rebind(a, p):
            nonlocal expected_ann_b
            await store.update_annotation(ann_b.id, section_id="sec-b2")
            expected_ann_b = await store.get_annotation(ann_b.id)
            return await orig_build(a, p)

        ctx_wrap_b = MagicMock()
        ctx_wrap_b.build_for_annotation = AsyncMock(side_effect=pre_ctx_rebind)
        llm_b, cons_b = _mock_llm(), _mock_consensus(Verdict.ACCEPT)
        proc_b = Processor(store, llm_b, cons_b, event_bus, ctx_wrap_b, cfg)
        with patch.object(store, "update_section", wraps=store.update_section) as spy_sec_b, \
                patch.object(store, "update_annotation", wraps=store.update_annotation) as spy_ann_b:
            with pytest.raises(StoreError):
                await proc_b.address_annotation(ann_b, proj_a)
            assert spy_sec_b.await_count == 0
            assert spy_ann_b.await_count == 1  # strictly the test's own pre_ctx_rebind call
        llm_b.send.assert_not_awaited()
        cons_b.run.assert_not_awaited()
        assert (await store.get_section("sec-b1")).content == "ORIG-B1"
        assert (await store.get_section("sec-b2")).content == "ORIG-B2"
        assert await store.get_annotation(ann_b.id) == expected_ann_b
        assert expected_ann_b.status == AnnotationStatus.OPEN and expected_ann_b.attempt_count == 0

        # (c) Post-context wrapper barrier: after ContextBuilder transaction finishes, rebind & move section
        await store.create_section(_section("alpha", sid="sec-c1", content="ORIG-C1"))
        await store.create_section(_section("alpha", sid="sec-c2", content="ORIG-C2"))
        ann_c = _annotation("alpha", aid="ann-c", section_id="sec-c1")
        await store.create_annotation(ann_c)
        expected_ann_c = None

        async def post_ctx_rebind_and_move(a, p):
            nonlocal expected_ann_c
            rendered = await orig_build(a, p)
            await store.update_annotation(ann_c.id, section_id="sec-c2")
            expected_ann_c = await store.get_annotation(ann_c.id)
            await store.update_section("sec-c1", project_id="beta")
            return rendered

        ctx_wrap_c = MagicMock()
        ctx_wrap_c.build_for_annotation = AsyncMock(side_effect=post_ctx_rebind_and_move)
        llm_c, cons_c = _mock_llm(), _mock_consensus(Verdict.ACCEPT)
        proc_c = Processor(store, llm_c, cons_c, event_bus, ctx_wrap_c, cfg)
        with patch.object(store, "update_section", wraps=store.update_section) as spy_sec_c, \
                patch.object(store, "update_annotation", wraps=store.update_annotation) as spy_ann_c:
            with pytest.raises(StoreError):
                await proc_c.address_annotation(ann_c, proj_a)
            assert spy_sec_c.await_count == 1  # strictly the test's own move call
            assert spy_ann_c.await_count == 1  # strictly the test's own rebind call
        llm_c.send.assert_not_awaited()
        cons_c.run.assert_not_awaited()
        assert (await store.get_section("sec-c1")).project_id == "beta"
        assert (await store.get_section("sec-c1")).content == "ORIG-C1"
        assert (await store.get_section("sec-c2")).content == "ORIG-C2"
        assert await store.get_annotation(ann_c.id) == expected_ann_c
        assert expected_ann_c.status == AnnotationStatus.OPEN and expected_ann_c.attempt_count == 0

        # (d) Post-revision rebind inside llm.send blocks consensus.run and writes
        await store.create_section(_section("alpha", sid="sec-d1", content="ORIG-D1"))
        await store.create_section(_section("alpha", sid="sec-d2", content="ORIG-D2"))
        ann_d = _annotation("alpha", aid="ann-d", section_id="sec-d1")
        await store.create_annotation(ann_d)
        llm_d, cons_d = _mock_llm(), _mock_consensus(Verdict.ACCEPT)
        expected_ann_d = None

        async def revise_then_rebind(*args, **kwargs):
            nonlocal expected_ann_d
            assert store._owner is not asyncio.current_task()
            await store.update_annotation(ann_d.id, section_id="sec-d2")
            expected_ann_d = await store.get_annotation(ann_d.id)
            return _make_llm_response("STALE-D1")

        llm_d.send.side_effect = revise_then_rebind
        proc_d = Processor(store, llm_d, cons_d, event_bus, ContextBuilder(store, cfg), cfg)
        with patch.object(store, "update_section", wraps=store.update_section) as spy_sec_d, \
                patch.object(store, "update_annotation", wraps=store.update_annotation) as spy_ann_d:
            with pytest.raises(StoreError):
                await proc_d.address_annotation(ann_d, proj_a)
            assert spy_sec_d.await_count == 0
            assert spy_ann_d.await_count == 1  # strictly the test's own rebind call
        llm_d.send.assert_awaited_once()
        cons_d.run.assert_not_awaited()
        assert (await store.get_section("sec-d1")).content == "ORIG-D1"
        assert (await store.get_section("sec-d2")).content == "ORIG-D2"
        assert await store.get_annotation(ann_d.id) == expected_ann_d
        assert expected_ann_d.status == AnnotationStatus.OPEN and expected_ann_d.attempt_count == 0

        # (e) Model and consensus callbacks run outside store._owner write scope on clean run
        await store.create_section(_section("alpha", sid="sec-e1", content="ORIG-E1"))
        ann_e = _annotation("alpha", aid="ann-e", section_id="sec-e1")
        await store.create_annotation(ann_e)
        llm_e, cons_e = _mock_llm(), _mock_consensus(Verdict.ACCEPT)

        async def check_llm_scope(*args, **kwargs):
            assert store._owner is not asyncio.current_task()
            return _make_llm_response("CLEAN-E1")

        async def check_cons_scope(*args, **kwargs):
            assert store._owner is not asyncio.current_task()
            return _make_consensus(Verdict.ACCEPT)

        llm_e.send.side_effect = check_llm_scope
        cons_e.run.side_effect = check_cons_scope
        proc_e = Processor(store, llm_e, cons_e, event_bus, ContextBuilder(store, cfg), cfg)
        await proc_e.address_annotation(ann_e, proj_a)
        assert (await store.get_section("sec-e1")).content == "CLEAN-E1"
        assert (await store.get_annotation("ann-e")).status == AnnotationStatus.RESOLVED

        # (f) Carried FANO-002/r3#3 race during consensus.run
        await store.create_section(_section("alpha", sid="sec-f1", content="ORIG-F1"))
        await store.create_section(_section("alpha", sid="sec-f2", content="ORIG-F2"))
        ann_f1 = _annotation("alpha", aid="ann-f1", section_id="sec-f1")
        await store.create_annotation(ann_f1)
        llm_f, cons_f = _mock_llm(), _mock_consensus(Verdict.ACCEPT)
        llm_f.send.return_value = _make_llm_response("STALE-CROSS-PROJECT-WRITE")
        expected_ann_f = None

        async def consensus_rebind_and_move(*args, **kwargs):
            nonlocal expected_ann_f
            await store.update_annotation(ann_f1.id, section_id="sec-f2")
            expected_ann_f = await store.get_annotation(ann_f1.id)
            await store.update_section("sec-f1", project_id="beta")
            return _make_consensus(Verdict.ACCEPT)

        cons_f.run.side_effect = consensus_rebind_and_move
        proc_f = Processor(store, llm_f, cons_f, event_bus, ContextBuilder(store, cfg), cfg)
        with patch.object(store, "update_section", wraps=store.update_section) as spy_sec_f, \
                patch.object(store, "update_annotation", wraps=store.update_annotation) as spy_ann_f:
            with pytest.raises(StoreError):
                await proc_f.address_annotation(ann_f1, proj_a)
            assert spy_sec_f.await_count == 1  # strictly the test's own move call
            assert spy_ann_f.await_count == 1  # strictly the test's own rebind call
        assert (await store.get_section("sec-f1")).project_id == "beta"
        assert (await store.get_section("sec-f1")).content == "ORIG-F1"
        assert (await store.get_section("sec-f2")).content == "ORIG-F2"
        assert await store.get_annotation(ann_f1.id) == expected_ann_f
        assert expected_ann_f.status == AnnotationStatus.OPEN and expected_ann_f.attempt_count == 0

        # (g) Concurrent PROTECTED annotation added during consensus skips commit without overwrite
        await store.create_section(_section("alpha", sid="sec-g1", content="ORIG-G1"))
        ann_g = _annotation("alpha", aid="ann-g", section_id="sec-g1")
        await store.create_annotation(ann_g)
        llm_g, cons_g = _mock_llm(), _mock_consensus(Verdict.ACCEPT)
        llm_g.send.return_value = _make_llm_response("OVERWRITE-PROTECTED")

        async def consensus_add_protection(*args, **kwargs):
            await store.create_annotation(
                _annotation("alpha", aid="prot-g", type=AnnotationType.PROTECTED, section_id="sec-g1")
            )
            return _make_consensus(Verdict.ACCEPT)

        cons_g.run.side_effect = consensus_add_protection
        proc_g = Processor(store, llm_g, cons_g, event_bus, ContextBuilder(store, cfg), cfg)
        await proc_g.address_annotation(ann_g, proj_a)
        assert (await store.get_section("sec-g1")).content == "ORIG-G1"
        assert (await store.get_annotation("ann-g")).status == AnnotationStatus.OPEN

        # (h) Atomic rollback when update_annotation fails after update_section inside commit transaction
        await store.create_section(_section("alpha", sid="sec-h1", content="ORIG-H1"))
        ann_h = _annotation("alpha", aid="ann-h", section_id="sec-h1")
        await store.create_annotation(ann_h)
        llm_h, cons_h = _mock_llm(), _mock_consensus(Verdict.ACCEPT)
        llm_h.send.return_value = _make_llm_response("PARTIAL-H1")
        orig_update_ann = store.update_annotation

        async def fail_update_ann(*args, **kwargs):
            raise RuntimeError("injected after update_section")

        store.update_annotation = fail_update_ann
        try:
            proc_h = Processor(store, llm_h, cons_h, event_bus, ContextBuilder(store, cfg), cfg)
            with pytest.raises(RuntimeError, match="injected after update_section"):
                await proc_h.address_annotation(ann_h, proj_a)
        finally:
            store.update_annotation = orig_update_ann

        await store.close()
        await store.connect()
        assert (await store.get_section("sec-h1")).content == "ORIG-H1"
        assert (await store.get_annotation("ann-h")).status == AnnotationStatus.OPEN
        assert (await store.get_annotation("ann-h")).attempt_count == 0
    finally:
        await store.close()


async def test_uncertain_draft_is_not_saved(incorporation):
    store, project, processor, _, consensus = incorporation
    insight = _insight()
    await store.create_insight(insight)
    consensus.run.return_value = _make_consensus(Verdict.UNCERTAIN)
    await processor.incorporate_insight(insight, project)
    assert await store.list_sections(project.id) == []
    assert await store.list_concepts(project.id) == []


async def test_documenter_supplies_review_tasks(incorporation):
    from shared.models import ConsensusTaskInterface

    store, project, processor, _, consensus = incorporation
    insight = _insight()
    await store.create_insight(insight)
    await processor.incorporate_insight(insight, project)
    section, = await store.list_sections(project.id)
    annotation = _annotation(section_id=section.id)
    await store.create_annotation(annotation)
    await processor.address_annotation(annotation, project)
    draft, revision = [call.kwargs["task"] for call in consensus.run.await_args_list]
    assert draft is not None and revision is not None
    for task, name in [(draft, "DraftReviewTask"), (revision, "RevisionReviewTask")]:
        assert isinstance(task, ConsensusTaskInterface)
        assert type(task).__name__ == name
        assert task.get_evaluation_criteria() == project.evaluation_criteria
        assert task.parse_response('{"verdict":"accept","scores":{"rigor":1,"extra":2}}').scores == {"rigor": 1}


def test_tokenizer_failure_is_cached():
    from documenter.src.context import ContextBuilder

    with patch("tiktoken.get_encoding", side_effect=OSError("offline")) as load:
        builder = ContextBuilder(MagicMock(), MagicMock())
        load.assert_not_called()
        for text in ["abc", "0123456789", ""]:
            assert builder.estimate_tokens(text) == len(text) // 4
        load.assert_called_once_with("cl100k_base")
        assert ContextBuilder(MagicMock(), MagicMock()).estimate_tokens("abcd") == 1
        assert load.call_count == 2


def test_tokenizer_success_is_cached():
    from documenter.src.context import ContextBuilder

    with patch("tiktoken.get_encoding") as load:
        load.return_value.encode.side_effect = [[1, 2], ValueError(), [3]]
        builder = ContextBuilder(MagicMock(), MagicMock())
        load.assert_not_called()
        assert [builder.estimate_tokens("abc") for _ in range(3)] == [2, 0, 1]
        load.assert_called_once_with("cl100k_base")


@pytest.mark.parametrize("revision", [False, True])
@pytest.mark.parametrize(("vote", "count"), [
    ("accept", 0), ("reject", 0), ("reject", 2),
    ("uncertain", 0), ("uncertain", 2), ("invalid", 0),
])
async def test_editorial_consensus(incorporation, revision, vote, count):
    from llm.src.consensus.engine import ConsensusEngine
    from shared.errors import InsufficientResponsesError
    from shared.models import ConsensusConfig

    store, project, processor, writer, _ = incorporation
    project = replace(project, evaluation_criteria=[
        EvaluationCriterion("precision", "Check every claim", 0.65),
        EvaluationCriterion("style", "Check readability", 0.35),
    ])
    proposal = "# Candidate\n  {exact text}\n" + "detail " * 5000 + "end.  \n"
    writer.send.return_value = _make_llm_response(proposal)
    reviewers = _mock_llm()
    processor._consensus = ConsensusEngine(reviewers, ConsensusConfig(
        backends=["one", "two"], max_rounds=2, max_retries_per_backend=0,
    ))
    first = '{"verdict":"accept","reasoning":"Check premise A"}'
    second = '{"verdict":"reject","reasoning":"Check premise B"}'
    final = '{"verdict":"' + vote + '","scores":{"precision":0.8},"reasoning":"I cannot add more"}'
    reviewers.send.side_effect = [
        _make_llm_response(reply) for reply in
        ([first, '{"reasoning":"Verdict: accept now"}'] if vote == "invalid"
         else [first, second, final, final])
    ]
    if revision:
        section = _section(title="Original title", content="prior " * 6000 + "original end")
        await store.create_section(section)
        annotation = _annotation(section_id=section.id, attempt_count=count)
        await store.create_annotation(annotation)
        source = annotation.content
        action = processor.address_annotation(annotation, project)
    else:
        insight = _insight(dispute_count=count)
        await store.create_insight(insight)
        source = insight.text
        action = processor.incorporate_insight(insight, project)

    if vote == "invalid":
        with pytest.raises(InsufficientResponsesError):
            await action
    else:
        await action

    reviews = reviewers.send.await_args_list
    assert [call.args[0] for call in reviews] == ["one", "two"] * (1 if vote == "invalid" else 2)
    for index, call in enumerate(reviews):
        prompt = call.args[1]
        for part in [proposal, source, project.goal, "accept", "reject", "uncertain",
                     "JSON", "scores", "reasoning"]:
            assert part in prompt
        for criterion in project.evaluation_criteria:
            assert criterion.name in prompt and criterion.description in prompt
            assert str(criterion.weight) in prompt
        if revision:
            assert section.title in prompt and section.content in prompt
        if index >= 2:
            assert "Check premise A" in prompt and "Check premise B" in prompt

    if revision:
        saved = await store.get_section(section.id)
        current = await store.get_annotation(annotation.id)
        assert current.attempt_count == count + (vote != "invalid")
        if vote == "accept":
            assert saved.content == proposal
            assert current.status == AnnotationStatus.RESOLVED
        else:
            assert saved == section
            if vote == "invalid":
                assert current == annotation
            else:
                assert current.status == (AnnotationStatus.NEEDS_HUMAN_REVIEW if count == 2
                                          else AnnotationStatus.ATTEMPTED)
    else:
        current = await store.get_insight(insight.id)
        if vote == "accept":
            saved, = await store.list_sections(project.id)
            assert saved.content == proposal
            assert current.incorporated_in_section == saved.id
        else:
            await _assert_no_document(store, project)
            if vote == "invalid":
                assert current == insight
            else:
                assert current.dispute_count == count + 1
                assert current.status == (InsightStatus.SHELVED if count == 2 else InsightStatus.DISPUTED)
