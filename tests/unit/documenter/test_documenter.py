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
