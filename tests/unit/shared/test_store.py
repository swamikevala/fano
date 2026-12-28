"""Tests for shared.store — StateStore (SQLite backend)."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from unittest.mock import patch

import pytest

from shared.errors import StoreError
from shared.models import (
    Annotation,
    AnnotationStatus,
    AnnotationType,
    CommentType,
    Concept,
    Confidence,
    EvaluationCriterion,
    Event,
    Exchange,
    ExchangeRole,
    Finding,
    Insight,
    InsightComment,
    InsightStatus,
    Project,
    ProjectStatus,
    ResearchDomain,
    ResonanceCardRecord,
    Section,
    SectionStatus,
    Seed,
    SeedModification,
    SeedStatus,
    SeedType,
    Source,
    SourceChunk,
    Thread,
    ThreadStatus,
    User,
    generate_id,
    verify_quote_in_chunk,
)
from shared.store import StateStore


# ── helpers ──────────────────────────────────────────────────

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _project(pid: str = "proj-1", **kw) -> Project:
    now = _now()
    defaults = dict(
        id=pid, owner_id=None, name="P", goal="G", context="C",
        evaluation_criteria=[EvaluationCriterion("rigor", "r", 1.0)],
        exploration_guidance="EG", document_guidance="DG",
        seed_modification_enabled=True,
        seed_modification_require_approval=False,
        research_domains=[ResearchDomain("d", ["k"], ["s"])],
        status=ProjectStatus.ACTIVE,
        created_at=now, updated_at=now,
    )
    defaults.update(kw)
    return Project(**defaults)


def _seed(project_id: str = "proj-1", sid: str | None = None, **kw) -> Seed:
    now = _now()
    defaults = dict(
        id=sid or generate_id(), project_id=project_id,
        text="seed text", type=SeedType.CONJECTURE, priority=5,
        tags=["a", "b"], confidence=Confidence.MEDIUM,
        source="test", notes=None, status=SeedStatus.ACTIVE,
        parent_seed_id=None, modification_reason=None,
        exploration_count=0, created_at=now, updated_at=now,
    )
    defaults.update(kw)
    return Seed(**defaults)


def _thread(project_id: str = "proj-1", seed_id: str = "s1",
            tid: str | None = None, **kw) -> Thread:
    now = _now()
    defaults = dict(
        id=tid or generate_id(), project_id=project_id, seed_id=seed_id,
        status=ThreadStatus.ACTIVE, priority=5, exchange_count=0,
        last_completed_sequence=0, created_at=now, updated_at=now,
        retired_at=None, retire_reason=None,
    )
    defaults.update(kw)
    return Thread(**defaults)


def _exchange(thread_id: str = "t1", eid: str | None = None, **kw) -> Exchange:
    now = _now()
    defaults = dict(
        id=eid or generate_id(), thread_id=thread_id, sequence=1,
        role=ExchangeRole.EXPLORER, model="gemini",
        prompt="p", response="r", created_at=now,
    )
    defaults.update(kw)
    return Exchange(**defaults)


def _insight(project_id: str = "proj-1", thread_id: str | None = None,
             iid: str | None = None, **kw) -> Insight:
    now = _now()
    defaults = dict(
        id=iid or generate_id(), project_id=project_id,
        text="insight text", confidence=Confidence.HIGH,
        tags=["x"], source_thread_id=thread_id, extraction_model="claude",
        status=InsightStatus.EXTRACTED, evaluation_scores={"rigor": 0.9},
        dispute_count=0, transient_failure_count=0, review_record=None,
        blessed_at=None, incorporated_at=None, incorporated_in_section=None,
        created_at=now, updated_at=now,
    )
    defaults.update(kw)
    return Insight(**defaults)


def _comment(insight_id: str = "i1", cid: str | None = None, **kw) -> InsightComment:
    now = _now()
    defaults = dict(
        id=cid or generate_id(), insight_id=insight_id,
        comment_type=CommentType.ENDORSE, content="good", created_at=now,
    )
    defaults.update(kw)
    return InsightComment(**defaults)


def _section(project_id: str = "proj-1", sid: str | None = None, **kw) -> Section:
    now = _now()
    defaults = dict(
        id=sid or generate_id(), project_id=project_id,
        title="Section Title", content="body", status=SectionStatus.PROVISIONAL,
        order_index=0, establishes=["concept_a"], requires=["concept_b"],
        source_insight_id=None, review_count=0, last_reviewed_at=None,
        created_at=now, updated_at=now,
    )
    defaults.update(kw)
    return Section(**defaults)


def _concept(project_id: str = "proj-1", **kw) -> Concept:
    defaults = dict(
        name="Concept A", canonical_name="concept_a",
        established_in_section=None, project_id=project_id, domain=None,
    )
    defaults.update(kw)
    return Concept(**defaults)


def _annotation(project_id: str = "proj-1", aid: str | None = None, **kw) -> Annotation:
    now = _now()
    defaults = dict(
        id=aid or generate_id(), project_id=project_id,
        type=AnnotationType.COMMENT, section_id=None, content="note",
        status=AnnotationStatus.OPEN, attempt_count=0,
        last_attempted_at=None, created_at=now, resolved_at=None,
    )
    defaults.update(kw)
    return Annotation(**defaults)


def _source(project_id: str = "proj-1", sid: str | None = None, **kw) -> Source:
    now = _now()
    defaults = dict(
        id=sid or generate_id(), project_id=project_id,
        url="https://example.com", domain="example.com",
        title="Example", trust_score=50, trust_tier=None,
        content_hash=None, evaluated_at=None, created_at=now,
    )
    defaults.update(kw)
    return Source(**defaults)


def _finding(project_id: str = "proj-1", fid: str | None = None, **kw) -> Finding:
    now = _now()
    defaults = dict(
        id=fid or generate_id(), project_id=project_id,
        source_id=None, finding_type=None, summary="found something",
        confidence=0.7, domain=None, related_insight_id=None,
        created_at=now,
    )
    defaults.update(kw)
    return Finding(**defaults)


def _seed_modification(seed_id: str = "s1", mid: str | None = None, **kw) -> SeedModification:
    now = _now()
    defaults = dict(
        id=mid or generate_id(), seed_id=seed_id,
        original_text="old", proposed_text="new", reasoning="because",
        proposing_thread_id="t1", agreement_ratio=0.8,
        status="pending", child_seed_id=None,
        created_at=now, resolved_at=None,
    )
    defaults.update(kw)
    return SeedModification(**defaults)


# ── fixtures ─────────────────────────────────────────────────

@pytest.fixture
async def store():
    s = StateStore(":memory:")
    await s.connect()
    yield s
    await s.close()


@pytest.fixture
async def loaded_store(store: StateStore):
    """Store pre-loaded with a project, seed, thread, and insight."""
    p = _project()
    await store.create_project(p)
    s = _seed(sid="s1")
    await store.create_seed(s)
    t = _thread(seed_id="s1", tid="t1")
    await store.create_thread(t)
    i = _insight(thread_id="t1", iid="i1")
    await store.create_insight(i)
    return store


# ── connection ───────────────────────────────────────────────

async def test_connect_creates_tables(store: StateStore):
    tables_sql = "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    async with store._db.execute(tables_sql) as cur:
        rows = await cur.fetchall()
    names = {r[0] for r in rows}
    expected = {
        "projects", "seeds", "threads", "exchanges", "insights",
        "insight_dependencies", "insight_comments", "sections",
        "concepts", "annotations", "sources", "findings",
        "events", "metrics", "seed_modifications",
    }
    assert expected.issubset(names), f"Missing tables: {expected - names}"


async def test_connect_idempotent(store: StateStore):
    await store.connect()
    await store.connect()
    # Should not raise; tables already exist


# ── CRUD: projects ───────────────────────────────────────────

async def test_crud_project(store: StateStore):
    p = _project()
    await store.create_project(p)

    got = await store.get_project(p.id)
    assert got is not None
    assert got.name == p.name
    assert got.evaluation_criteria == p.evaluation_criteria
    assert got.research_domains == p.research_domains

    await store.update_project(p.id, name="Updated", status=ProjectStatus.PAUSED)
    got2 = await store.get_project(p.id)
    assert got2.name == "Updated"
    assert got2.status == ProjectStatus.PAUSED

    projects = await store.list_projects()
    assert len(projects) == 1

    projects_filtered = await store.list_projects(status=ProjectStatus.ACTIVE)
    assert len(projects_filtered) == 0


# ── CRUD: seeds ──────────────────────────────────────────────

async def test_crud_seed(store: StateStore):
    await store.create_project(_project())
    s = _seed(sid="seed-1")
    await store.create_seed(s)

    got = await store.get_seed("seed-1")
    assert got is not None
    assert got.tags == ["a", "b"]
    assert got.type == SeedType.CONJECTURE

    await store.update_seed("seed-1", priority=9, status=SeedStatus.EXPLORED)
    got2 = await store.get_seed("seed-1")
    assert got2.priority == 9
    assert got2.status == SeedStatus.EXPLORED

    seeds = await store.list_seeds("proj-1")
    assert len(seeds) == 1

    seeds_active = await store.list_seeds("proj-1", status=SeedStatus.ACTIVE)
    assert len(seeds_active) == 0


# ── CRUD: threads ────────────────────────────────────────────

async def test_crud_thread(store: StateStore):
    await store.create_project(_project())
    await store.create_seed(_seed(sid="s1"))
    t = _thread(seed_id="s1", tid="t1")
    await store.create_thread(t)

    got = await store.get_thread("t1")
    assert got is not None
    assert got.status == ThreadStatus.ACTIVE

    await store.update_thread("t1", status=ThreadStatus.STALLED, retire_reason="stuck")
    got2 = await store.get_thread("t1")
    assert got2.status == ThreadStatus.STALLED
    assert got2.retire_reason == "stuck"

    threads = await store.list_threads("proj-1")
    assert len(threads) == 1


# ── CRUD: exchanges ──────────────────────────────────────────

async def test_crud_exchange(store: StateStore):
    await store.create_project(_project())
    await store.create_seed(_seed(sid="s1"))
    await store.create_thread(_thread(seed_id="s1", tid="t1"))
    e = _exchange(thread_id="t1", eid="e1")
    await store.create_exchange(e)

    exchanges = await store.get_exchanges("t1")
    assert len(exchanges) == 1
    assert exchanges[0].role == ExchangeRole.EXPLORER


# ── CRUD: insights ───────────────────────────────────────────

async def test_crud_insight(loaded_store: StateStore):
    store = loaded_store
    got = await store.get_insight("i1")
    assert got is not None
    assert got.evaluation_scores == {"rigor": 0.9}

    await store.update_insight("i1", status=InsightStatus.ATTESTED)
    got2 = await store.get_insight("i1")
    assert got2.status == InsightStatus.ATTESTED

    insights = await store.list_insights("proj-1")
    assert len(insights) == 1

    insights_for_thread = await store.get_insights_for_thread("t1")
    assert len(insights_for_thread) == 1


# ── CRUD: insight_comments ───────────────────────────────────

async def test_crud_insight_comment(loaded_store: StateStore):
    store = loaded_store
    c = _comment(insight_id="i1", cid="c1")
    await store.create_insight_comment(c)

    comments = await store.get_insight_comments("i1")
    assert len(comments) == 1
    assert comments[0].comment_type == CommentType.ENDORSE


# ── CRUD: seed_modifications ────────────────────────────────

async def test_crud_seed_modification(loaded_store: StateStore):
    store = loaded_store
    m = _seed_modification(seed_id="s1", mid="m1")
    await store.create_seed_modification(m)

    got = await store.get_seed_modification("m1")
    assert got is not None
    assert got.status == "pending"

    await store.update_seed_modification("m1", status="approved")
    got2 = await store.get_seed_modification("m1")
    assert got2.status == "approved"

    pending = await store.list_pending_modifications("proj-1")
    assert len(pending) == 0  # it's approved now


# ── CRUD: sections ───────────────────────────────────────────

async def test_crud_section(store: StateStore):
    await store.create_project(_project())
    sec = _section(sid="sec-1")
    await store.create_section(sec)

    got = await store.get_section("sec-1")
    assert got is not None
    assert got.establishes == ["concept_a"]
    assert got.title == "Section Title"

    await store.update_section("sec-1", content="updated body", status=SectionStatus.STABLE)
    got2 = await store.get_section("sec-1")
    assert got2.content == "updated body"
    assert got2.status == SectionStatus.STABLE

    sections = await store.list_sections("proj-1")
    assert len(sections) == 1


async def test_get_recent_sections(store: StateStore):
    await store.create_project(_project())
    for i in range(5):
        await store.create_section(_section(sid=f"sec-{i}", order_index=i))
    recent = await store.get_recent_sections("proj-1", limit=2)
    assert len(recent) == 2


@pytest.fixture
async def matching_sections(store):
    for pid in ("alpha", "beta"):
        await store.create_project(_project(pid))
        for suffix, index in [("a", 3), ("d", 2), ("c", 2), ("b", 1), ("x", 0)]:
            await store.create_section(_section(
                pid, sid=f"{pid}-{suffix}", order_index=index,
                establishes=["other" if suffix == "x" else "shared"],
            ))
    return store


async def test_establishing_project_isolation(matching_sections):
    store = matching_sections
    for pid in ("alpha", "beta"):
        sections = await store.get_sections_establishing(pid, ["shared"])
        assert [s.id for s in sections] == [f"{pid}-{key}" for key in "bcda"]
        assert await store.get_sections_establishing(pid, ["missing"]) == []
        assert await store.get_sections_establishing(pid, []) == []


async def test_tag_project_isolation(matching_sections):
    store = matching_sections
    # All four alpha matches were inserted before the first beta match.
    for pid in ("beta", "alpha"):
        expected = [f"{pid}-{key}" for key in "bcda"]
        sections = await store.get_sections_by_tags(pid, ["shared"])
        assert [s.id for s in sections] == expected[:3]
        for limit in (1, 4):
            sections = await store.get_sections_by_tags(pid, ["shared"], limit=limit)
            assert [s.id for s in sections] == expected[:limit]
        assert await store.get_sections_by_tags(pid, ["missing"]) == []


async def test_get_sections_establishing(store: StateStore):
    await store.create_project(_project())
    await store.create_section(_section(sid="sec-1", establishes=["concept_a", "concept_b"]))
    await store.create_section(_section(sid="sec-2", establishes=["concept_c"]))

    results = await store.get_sections_establishing("proj-1", ["concept_a"])
    assert len(results) >= 1
    assert any(s.id == "sec-1" for s in results)


# ── CRUD: concepts ───────────────────────────────────────────

async def test_crud_concept(store: StateStore):
    await store.create_project(_project())
    c = _concept()
    await store.create_concept(c)

    got = await store.get_concept("concept_a", "proj-1")
    assert got is not None
    assert got.name == "Concept A"

    concepts = await store.list_concepts("proj-1")
    assert len(concepts) == 1


# ── CRUD: annotations ───────────────────────────────────────

async def test_crud_annotation(store: StateStore):
    await store.create_project(_project())
    a = _annotation(aid="a1")
    await store.create_annotation(a)

    got = await store.get_annotation("a1")
    assert got is not None

    await store.update_annotation("a1", status=AnnotationStatus.RESOLVED)
    got2 = await store.get_annotation("a1")
    assert got2.status == AnnotationStatus.RESOLVED

    anns = await store.list_annotations("proj-1")
    assert len(anns) == 1

    anns_open = await store.list_annotations("proj-1", status=AnnotationStatus.OPEN)
    assert len(anns_open) == 0


# ── CRUD: sources ────────────────────────────────────────────

async def test_crud_source(store: StateStore):
    await store.create_project(_project())
    s = _source(sid="src-1")
    await store.create_source(s)

    got = await store.get_source("src-1")
    assert got is not None
    assert got.url == "https://example.com"

    got_by_url = await store.get_source_by_url("https://example.com", "proj-1")
    assert got_by_url is not None

    sources = await store.list_sources("proj-1")
    assert len(sources) == 1


# ── CRUD: findings ───────────────────────────────────────────

async def test_crud_finding(store: StateStore):
    await store.create_project(_project())
    f = _finding(fid="f1")
    await store.create_finding(f)

    got = await store.get_finding("f1")
    assert got is not None

    findings = await store.list_findings("proj-1")
    assert len(findings) == 1


# ── CRUD: events ─────────────────────────────────────────────

async def test_crud_event(store: StateStore):
    now = _now()
    e = Event(
        topic="explorer.insight.attested",
        timestamp=now, source="test",
        payload={"insight_id": "i1"}, correlation_id="corr-1",
    )
    await store.persist_event(e)

    events = await store.list_events()
    assert len(events) == 1
    assert events[0].payload == {"insight_id": "i1"}

    events_filtered = await store.list_events(topic="explorer.insight.attested")
    assert len(events_filtered) == 1

    events_empty = await store.list_events(topic="nonexistent")
    assert len(events_empty) == 0


# ── CRUD: metrics ────────────────────────────────────────────

async def test_crud_metric(store: StateStore):
    await store.create_project(_project())
    await store.record_metric("proj-1", "tokens_used", 150.0, {"model": "gemini"})

    metrics = await store.query_metrics("tokens_used")
    assert len(metrics) == 1
    assert metrics[0]["value"] == 150.0
    assert metrics[0]["labels"] == {"model": "gemini"}


# ── transactions ─────────────────────────────────────────────

async def test_transaction_commit(store: StateStore):
    async with store.transaction():
        await store.create_project(_project())
    got = await store.get_project("proj-1")
    assert got is not None


async def test_transaction_rollback(store: StateStore):
    with pytest.raises(ValueError):
        async with store.transaction():
            await store.create_project(_project())
            raise ValueError("boom")

    got = await store.get_project("proj-1")
    assert got is None


# ── concurrent reads ─────────────────────────────────────────

async def test_concurrent_reads(store: StateStore):
    await store.create_project(_project())
    await store.create_seed(_seed(sid="s1"))

    async def read_seed():
        return await store.get_seed("s1")

    results = await asyncio.gather(read_seed(), read_seed(), read_seed())
    assert all(r is not None for r in results)
    assert all(r.id == "s1" for r in results)


# ── get nonexistent returns None ─────────────────────────────

async def test_get_nonexistent_returns_none(store: StateStore):
    assert await store.get_project("nope") is None
    assert await store.get_seed("nope") is None
    assert await store.get_thread("nope") is None
    assert await store.get_insight("nope") is None
    assert await store.get_section("nope") is None
    assert await store.get_annotation("nope") is None
    assert await store.get_source("nope") is None
    assert await store.get_finding("nope") is None
    assert await store.get_seed_modification("nope") is None
    assert await store.get_concept("nope", "proj-1") is None


# ── update nonexistent raises ────────────────────────────────

async def test_update_nonexistent_raises(store: StateStore):
    with pytest.raises(StoreError):
        await store.update_project("nope", name="X")
    with pytest.raises(StoreError):
        await store.update_seed("nope", priority=1)
    with pytest.raises(StoreError):
        await store.update_thread("nope", priority=1)
    with pytest.raises(StoreError):
        await store.update_insight("nope", status=InsightStatus.ATTESTED)
    with pytest.raises(StoreError):
        await store.update_section("nope", content="X")
    with pytest.raises(StoreError):
        await store.update_annotation("nope", status=AnnotationStatus.RESOLVED)
    with pytest.raises(StoreError):
        await store.update_seed_modification("nope", status="approved")


# ── JSON roundtrip ───────────────────────────────────────────

async def test_json_roundtrip(store: StateStore):
    p = _project(
        evaluation_criteria=[
            EvaluationCriterion("rigor", "Logical soundness", 1.0),
            EvaluationCriterion("depth", "Structural depth", 0.8),
        ],
        research_domains=[
            ResearchDomain("math", ["algebra", "topology"], ["paper", "arxiv"]),
        ],
    )
    await store.create_project(p)
    got = await store.get_project(p.id)

    assert len(got.evaluation_criteria) == 2
    assert got.evaluation_criteria[0].name == "rigor"
    assert got.evaluation_criteria[1].weight == 0.8
    assert got.research_domains[0].keywords == ["algebra", "topology"]

    # Seed tags
    await store.create_seed(_seed(sid="s1", tags=["alpha", "beta", "gamma"]))
    s = await store.get_seed("s1")
    assert s.tags == ["alpha", "beta", "gamma"]

    # Insight evaluation_scores and review_record
    await store.create_seed(_seed(sid="s2"))
    await store.create_thread(_thread(seed_id="s2", tid="t1"))
    review = {"round_1": {"votes": [{"backend": "claude", "verdict": "accept"}]}}
    i = _insight(thread_id="t1", iid="i1",
                 evaluation_scores={"rigor": 0.95, "depth": 0.7},
                 review_record=review)
    await store.create_insight(i)
    got_i = await store.get_insight("i1")
    assert got_i.evaluation_scores == {"rigor": 0.95, "depth": 0.7}
    assert got_i.review_record == review

    # Section establishes/requires
    sec = _section(sid="sec-1", establishes=["c1", "c2"], requires=["c3"])
    await store.create_section(sec)
    got_sec = await store.get_section("sec-1")
    assert got_sec.establishes == ["c1", "c2"]
    assert got_sec.requires == ["c3"]

    # Event payload
    e = Event(topic="t", timestamp=_now(), source="test",
              payload={"key": [1, 2, 3]}, correlation_id="c")
    await store.persist_event(e)
    events = await store.list_events(topic="t")
    assert events[0].payload == {"key": [1, 2, 3]}


# ── list filtering ───────────────────────────────────────────

async def test_list_filtering(store: StateStore):
    await store.create_project(_project("p1"))
    await store.create_project(_project("p2"))

    await store.create_seed(_seed("p1", sid="s1", status=SeedStatus.ACTIVE))
    await store.create_seed(_seed("p1", sid="s2", status=SeedStatus.EXPLORED))
    await store.create_seed(_seed("p2", sid="s3", status=SeedStatus.ACTIVE))

    all_p1 = await store.list_seeds("p1")
    assert len(all_p1) == 2

    active_p1 = await store.list_seeds("p1", status=SeedStatus.ACTIVE)
    assert len(active_p1) == 1
    assert active_p1[0].id == "s1"

    all_p2 = await store.list_seeds("p2")
    assert len(all_p2) == 1

    # Insight filtering
    await store.create_thread(_thread("p1", "s1", tid="t1"))
    await store.create_insight(_insight("p1", "t1", iid="i1", status=InsightStatus.EXTRACTED))
    await store.create_insight(_insight("p1", "t1", iid="i2", status=InsightStatus.ATTESTED))

    all_insights = await store.list_insights("p1")
    assert len(all_insights) == 2

    attested = await store.list_insights("p1", status=InsightStatus.ATTESTED)
    assert len(attested) == 1
    assert attested[0].id == "i2"


# ── seed lineage ─────────────────────────────────────────────

async def test_seed_lineage(store: StateStore):
    await store.create_project(_project())

    grandparent = _seed(sid="sg")
    await store.create_seed(grandparent)

    parent = _seed(sid="sp", parent_seed_id="sg")
    await store.create_seed(parent)

    child = _seed(sid="sc", parent_seed_id="sp")
    await store.create_seed(child)

    lineage = await store.get_seed_lineage("sc")
    ids = [s.id for s in lineage]
    assert ids == ["sc", "sp", "sg"]


# ── foreign key enforcement ──────────────────────────────────

async def test_foreign_key_enforcement(store: StateStore):
    with pytest.raises(StoreError):
        await store.create_seed(
            _seed(project_id="nonexistent-project", sid="bad-seed")
        )


# ── User CRUD ────────────────────────────────────────────────


def _user(uid: str = "user-1", **kw) -> User:
    now = _now()
    defaults = dict(
        id=uid, username="alice",
        display_name="Alice Doe", created_at=now,
    )
    defaults.update(kw)
    return User(**defaults)


async def test_create_and_get_user(store: StateStore):
    user = _user()
    await store.create_user(user)
    fetched = await store.get_user("user-1")
    assert fetched is not None
    assert fetched.username == "alice"
    assert fetched.display_name == "Alice Doe"


async def test_get_user_by_username(store: StateStore):
    user = _user(uid="user-2", username="bob")
    await store.create_user(user)
    fetched = await store.get_user_by_username("bob")
    assert fetched is not None
    assert fetched.id == "user-2"


async def test_get_user_not_found(store: StateStore):
    result = await store.get_user("nonexistent")
    assert result is None


async def test_get_user_by_username_not_found(store: StateStore):
    result = await store.get_user_by_username("nobody")
    assert result is None


async def test_project_with_owner_id(store: StateStore):
    user = _user(uid="owner-1", username="owner")
    await store.create_user(user)
    project = _project(pid="proj-owned", owner_id="owner-1")
    await store.create_project(project)
    fetched = await store.get_project("proj-owned")
    assert fetched is not None
    assert fetched.owner_id == "owner-1"


async def test_list_projects_filtered_by_owner(store: StateStore):
    user_a = _user(uid="u-a", username="user_a")
    user_b = _user(uid="u-b", username="user_b")
    await store.create_user(user_a)
    await store.create_user(user_b)
    await store.create_project(_project(pid="p-a", owner_id="u-a"))
    await store.create_project(_project(pid="p-b", owner_id="u-b"))
    await store.create_project(_project(pid="p-c", owner_id="u-a"))

    a_projects = await store.list_projects(owner_id="u-a")
    assert len(a_projects) == 2
    assert {p.id for p in a_projects} == {"p-a", "p-c"}

    b_projects = await store.list_projects(owner_id="u-b")
    assert len(b_projects) == 1
    assert b_projects[0].id == "p-b"


# ── Write ownership and settlement ───────────────────────────

@pytest.fixture
async def disk_store(tmp_path):
    db = StateStore(tmp_path / "ownership.db")
    await db.connect()
    try:
        yield db
    finally:
        async with asyncio.timeout(5):
            await db.close()


async def _reopen(db):
    await db.close()
    await db.connect()


@asynccontextmanager
async def _running(operation):
    attempted = asyncio.Event()

    async def run():
        attempted.set()
        return await operation

    task = asyncio.create_task(run())
    try:
        async with asyncio.timeout(5):
            await attempted.wait()
            # Give any immediately scheduled database operation a turn.
            await asyncio.sleep(0)
            yield task
    finally:
        task.cancel()
        async with asyncio.timeout(5):
            await asyncio.gather(task, return_exceptions=True)


async def _partial(db, ready):
    async with db.transaction():
        await db.set_setting("partial", "yes")
        ready.set()
        await asyncio.Event().wait()


async def test_transaction_preserves_independent_writer(disk_store):
    db = disk_store
    ready, release = asyncio.Event(), asyncio.Event()

    async def abort():
        async with db.transaction():
            await db.set_setting("partial", "yes")
            ready.set()
            await release.wait()
            raise ValueError("abort")

    async with _running(abort()) as owner:
        await ready.wait()
        async with _running(db.set_setting("independent", "yes")) as writer:
            await db.get_setting("partial")
            release.set()
            with pytest.raises(ValueError, match="abort"):
                await owner
            await writer
    await _reopen(db)
    assert await db.get_setting("independent") == "yes"
    assert await db.get_setting("partial") is None


async def test_cancelled_transaction_discards_partial_write(disk_store):
    db = disk_store
    ready = asyncio.Event()
    async with _running(_partial(db, ready)) as owner:
        await ready.wait()
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
    await db.set_setting("later", "yes")
    await _reopen(db)
    assert await db.get_setting("later") == "yes"
    assert await db.get_setting("partial") is None


async def _contend(db, route):
    if route == "insert":
        await db.create_project(_project("new"))
    elif route == "update":
        await db.update_project("proj-1", name="changed")
    elif route == "event":
        await db.persist_event(Event(topic="test", timestamp=_now(), source="test",
                                     payload={}, correlation_id="corr"))
    elif route == "metric":
        await db.record_metric("proj-1", "hits", 1)
    elif route == "transaction":
        async with db.transaction():
            await db.set_setting("other", "yes")
    else:
        await db.set_setting("other", "yes")


@pytest.mark.parametrize("route", ["insert", "update", "setting", "event", "metric", "transaction"])
@pytest.mark.parametrize("outcome", ["commit", "raise", "cancel"])
async def test_writer_matrix(disk_store, route, outcome):
    db = disk_store
    await db.create_project(_project())
    ready, release = asyncio.Event(), asyncio.Event()

    async def own():
        async with db.transaction():
            await db.set_setting("owner", "yes")
            ready.set()
            await release.wait()
            if outcome == "raise":
                raise ValueError("abort")

    async with _running(own()) as owner:
        await ready.wait()
        with patch.object(db._db, "execute", wraps=db._db.execute) as execute, \
                patch.object(db._db, "commit", wraps=db._db.commit) as commit:
            async with _running(_contend(db, route)) as writer:
                execute.assert_not_called()
                commit.assert_not_called()
                assert not writer.done()
                if outcome == "cancel":
                    owner.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await owner
                else:
                    release.set()
                    if outcome == "raise":
                        with pytest.raises(ValueError, match="abort"):
                            await owner
                    else:
                        await owner
                await writer

    await db.set_setting("later", "yes")
    await _reopen(db)
    assert await db.get_setting("owner") == ("yes" if outcome == "commit" else None)
    assert await db.get_setting("later") == "yes"
    if route == "insert":
        assert await db.get_project("new")
    elif route == "update":
        assert (await db.get_project("proj-1")).name == "changed"
    elif route == "event":
        assert [e.topic for e in await db.list_events()] == ["test"]
    elif route == "metric":
        assert [m["value"] for m in await db.query_metrics("hits")] == [1]
    else:
        assert await db.get_setting("other") == "yes"


@asynccontextmanager
async def _paused(db, method, *, before=False, fail=False):
    entered, release = asyncio.Event(), asyncio.Event()
    real = getattr(db._db, method)

    async def pause(*args, **kwargs):
        if entered.is_set():
            return await real(*args, **kwargs)
        if not before:
            result = await real(*args, **kwargs)
        entered.set()
        async with asyncio.timeout(4):
            await release.wait()
        if fail:
            raise RuntimeError("injected failure")
        return await real(*args, **kwargs) if before else result

    with patch.object(db._db, method, pause):
        try:
            yield entered, release
        finally:
            release.set()


@pytest.mark.parametrize("phase", ["begin", "dml", "commit", "failure"])
async def test_settlement_matrix(disk_store, phase):
    db = disk_store

    async def write():
        if phase == "begin":
            async with db.transaction():
                pytest.fail("cancelled BEGIN yielded")
        else:
            await db.set_setting("first", "yes")

    method = "commit" if phase == "commit" else "execute"
    async with _paused(db, method, fail=phase == "failure") as (entered, release):
        async with _running(write()) as owner:
            await entered.wait()
            if phase != "failure":
                owner.cancel()
                await asyncio.sleep(0)
            with patch.object(db._db, "execute", wraps=db._db.execute) as execute:
                async with _running(db.set_setting("other", "yes")) as writer:
                    execute.assert_not_called()
                    assert not owner.done() and not writer.done()
                    release.set()
                    with pytest.raises(StoreError if phase == "failure" else asyncio.CancelledError):
                        await owner
                    await writer
    assert not db._db.in_transaction
    await _reopen(db)
    assert await db.get_setting("first") == ("yes" if phase == "commit" else None)
    assert await db.get_setting("other") == "yes"


async def test_cancel_waiter_and_repeated_cancel_during_rollback(disk_store):
    db = disk_store
    ready = asyncio.Event()
    async with _running(_partial(db, ready)) as owner:
        await ready.wait()
        async with _running(db.set_setting("waiting", "yes")) as waiter:
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        async with _paused(db, "rollback", before=True) as (entered, release):
            owner.cancel()
            await entered.wait()
            owner.cancel()
            with patch.object(db._db, "execute", wraps=db._db.execute) as execute:
                async with _running(db.set_setting("later", "yes")) as writer:
                    execute.assert_not_called()
                    assert not writer.done() and not owner.done()
                    assert db._db.in_transaction
                    release.set()
                    with pytest.raises(asyncio.CancelledError):
                        await owner
                    await writer
    await _reopen(db)
    assert await db.list_settings() == {"later": "yes"}


async def test_settlement_rollback_failure(disk_store):
    db = disk_store
    ready = asyncio.Event()
    async with _running(_partial(db, ready)) as owner:
        await ready.wait()
        with patch.object(db._db, "rollback", side_effect=RuntimeError("broken")):
            owner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await owner
    with pytest.raises(StoreError):
        await db.set_setting("unsafe", "yes")
    await _reopen(db)
    await db.set_setting("safe", "yes")
    assert await db.list_settings() == {"safe": "yes"}


async def test_compat_statement_errors_and_nesting(disk_store):
    db = disk_store
    await db.create_project(_project())
    with pytest.raises(StoreError):
        await db.create_project(_project())
    assert not db._db.in_transaction
    with pytest.raises(StoreError, match="not found"):
        await db.update_project("missing", name="x")
    async with db.transaction():
        await db.set_setting("first", "yes")
        with pytest.raises(StoreError):
            async with db.transaction():
                pytest.fail("nested transaction")
        with pytest.raises(StoreError):
            await db.create_project(_project())
        await db.set_setting("second", "yes")
    await _reopen(db)
    assert await db.list_settings() == {"first": "yes", "second": "yes"}


@pytest.mark.parametrize("method", ["connect", "close"])
async def test_compat_lifecycle(disk_store, method):
    db = disk_store
    ready = asyncio.Event()
    async with _running(_partial(db, ready)) as owner:
        await ready.wait()
        async with _running(getattr(db, method)()) as lifecycle:
            assert db._db.in_transaction
            owner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await owner
            try:
                await lifecycle
            except StoreError:
                pass
    await _reopen(db)
    assert await db.get_setting("partial") is None


async def test_compat_foreign_loop(disk_store):
    db = disk_store

    def write(key):
        asyncio.run(db.set_setting(key, "yes"))

    async with asyncio.timeout(5):
        async with db.transaction():
            with pytest.raises(StoreError):
                await asyncio.to_thread(write, "foreign")
        await asyncio.to_thread(write, "sequential")
        await db.set_setting("local", "yes")
    await _reopen(db)
    assert await db.list_settings() == {"sequential": "yes", "local": "yes"}


async def test_store_rejects_foreign_section_annotation(disk_store):
    db = disk_store
    for pid in ("alpha", "beta"):
        await db.create_project(_project(pid))
        await db.create_section(_section(pid, sid=f"sec-{pid}"))

    # (a) Bidirectional foreign & missing section checks on create and update
    for local, foreign in (("alpha", "beta"), ("beta", "alpha")):
        with pytest.raises(StoreError):
            await db.create_annotation(_annotation(local, aid=f"bad-create-{local}", section_id=f"sec-{foreign}"))
        assert await db.get_annotation(f"bad-create-{local}") is None

        with pytest.raises(StoreError):
            await db.create_annotation(_annotation(local, aid=f"bad-missing-{local}", section_id="no-such-sec"))
        assert await db.get_annotation(f"bad-missing-{local}") is None

        ok_local = _annotation(local, aid=f"ok-local-{local}", section_id=f"sec-{local}")
        ok_none = _annotation(local, aid=f"ok-none-{local}", section_id=None)
        await db.create_annotation(ok_local)
        await db.create_annotation(ok_none)

        with pytest.raises(StoreError):
            await db.update_annotation(ok_local.id, section_id=f"sec-{foreign}")
        with pytest.raises(StoreError):
            await db.update_annotation(ok_local.id, section_id="no-such-sec")
        with pytest.raises(StoreError):
            await db.update_annotation(ok_local.id, project_id=foreign)
        with pytest.raises(StoreError):
            await db.update_annotation(ok_local.id, project_id=foreign, section_id=f"sec-{local}")

        reread = await db.get_annotation(ok_local.id)
        assert reread is not None
        assert (reread.project_id, reread.section_id) == (local, f"sec-{local}")

        # Valid simultaneous rebind + valid inherited-project rebind + valid null reset
        await db.update_annotation(ok_local.id, project_id=foreign, section_id=f"sec-{foreign}")
        assert (await db.get_annotation(ok_local.id)).project_id == foreign
        await db.update_annotation(ok_local.id, project_id=local, section_id=f"sec-{local}")

        await db.update_annotation(ok_none.id, section_id=f"sec-{local}")
        assert (await db.get_annotation(ok_none.id)).section_id == f"sec-{local}"
        await db.update_annotation(ok_none.id, section_id=None)
        assert (await db.get_annotation(ok_none.id)).section_id is None

    # (b) Required id and project_id reject None, whitespace and non-strings on create and update
    before_anns = (await db.list_annotations("alpha"), await db.list_annotations("beta"))
    before_secs = (await db.list_sections("alpha"), await db.list_sections("beta"))
    for bad_req in (None, "", "   ", "\t\n", "\u00a0", False, 0, [], {}):
        with pytest.raises(StoreError):
            await db.create_annotation(_annotation("alpha", id=bad_req, section_id="sec-alpha"))
        with pytest.raises(StoreError):
            await db.create_annotation(_annotation("alpha", id=bad_req, section_id=None))
        with pytest.raises(StoreError):
            await db.create_annotation(_annotation(bad_req, aid="bad-proj-sec", section_id="sec-alpha"))
        with pytest.raises(StoreError):
            await db.create_annotation(_annotation(bad_req, aid="bad-proj-none", section_id=None))
        with pytest.raises(StoreError):
            await db.update_annotation("ok-local-alpha", id=bad_req)
        with pytest.raises(StoreError):
            await db.update_annotation("ok-local-alpha", project_id=bad_req)
        with pytest.raises(StoreError):
            await db.update_section("sec-alpha", id=bad_req)
        with pytest.raises(StoreError):
            await db.update_section("sec-alpha", project_id=bad_req)
    assert (await db.list_annotations("alpha"), await db.list_annotations("beta")) == before_anns
    assert (await db.list_sections("alpha"), await db.list_sections("beta")) == before_secs

    # (c) Whitespace/non-string section_ids, same-project whitespace-ID sections, and inherited invalid IDs
    await db.create_section(_section("alpha", sid="\t"))
    await db.create_section(_section("beta", sid="\u00a0"))
    for bad_sec in ("", "   ", "\t", "\n", "\u00a0", False, 0, ["sec-alpha"], {"id": "sec-alpha"}):
        with pytest.raises(StoreError):
            await db.create_annotation(_annotation("alpha", aid="bad-sec-create", section_id=bad_sec))
        assert await db.get_annotation("bad-sec-create") is None
        with pytest.raises(StoreError):
            await db.update_annotation("ok-none-alpha", section_id=bad_sec)
        assert (await db.get_annotation("ok-none-alpha")).section_id is None

    now_iso = _now().isoformat()
    # Legacy rows with inherited whitespace section_id on project-only update_annotation
    for idx, ws_sid in enumerate(("\t", "\u00a0")):
        target_proj = "alpha" if idx == 0 else "beta"
        src_proj = "beta" if idx == 0 else "alpha"
        leg_id = f"legacy-ws-sec-{idx}"
        await db._db.execute(
            "INSERT INTO annotations (id, project_id, type, section_id, content, status, attempt_count, created_at) "
            "VALUES (?, ?, 'comment', ?, 'legacy', 'open', 0, ?)",
            (leg_id, src_proj, ws_sid, now_iso),
        )
        await db._db.commit()
        with pytest.raises(StoreError):
            await db.update_annotation(leg_id, project_id=target_proj)
        assert (await db.get_annotation(leg_id)).project_id == src_proj

    # Valid inherited-section control on project-only update_annotation
    await db._db.execute(
        "INSERT INTO annotations (id, project_id, type, section_id, content, status, attempt_count, created_at) "
        "VALUES ('legacy-valid-sec', 'alpha', 'comment', 'sec-beta', 'legacy', 'open', 0, ?)",
        (now_iso,),
    )
    await db._db.commit()
    await db.update_annotation("legacy-valid-sec", project_id="beta")
    assert (await db.get_annotation("legacy-valid-sec")).project_id == "beta"

    # Legacy rows with inherited whitespace project_id on section-only update_annotation
    for idx, ws_pid in enumerate(("\t", "\u00a0")):
        sec_for_ws = f"sec-ws-proj-{idx}"
        ann_for_ws = f"ann-ws-proj-{idx}"
        await db._db.execute(
            "INSERT INTO projects (id, name, goal, context, evaluation_criteria, exploration_guidance, "
            "document_guidance, research_domains, status, created_at, updated_at) "
            "VALUES (?, 'WS', 'g', 'c', '[]', 'e', 'd', '[]', 'active', ?, ?)",
            (ws_pid, now_iso, now_iso),
        )
        await db._db.execute(
            "INSERT INTO sections (id, project_id, title, content, status, order_index, establishes, requires, "
            "review_count, created_at, updated_at) VALUES (?, ?, 'T', 'C', 'provisional', 0, '[]', '[]', 0, ?, ?)",
            (sec_for_ws, ws_pid, now_iso, now_iso),
        )
        await db._db.execute(
            "INSERT INTO annotations (id, project_id, type, section_id, content, status, attempt_count, created_at) "
            "VALUES (?, ?, 'comment', NULL, 'legacy', 'open', 0, ?)",
            (ann_for_ws, ws_pid, now_iso),
        )
        await db._db.commit()
        with pytest.raises(StoreError):
            await db.update_annotation(ann_for_ws, section_id=sec_for_ws)
        assert (await db.get_annotation(ann_for_ws)).section_id is None

    # (d) update_section cross-project move blocked when referenced, allowed when unreferenced
    with pytest.raises(StoreError):
        await db.update_section("sec-alpha", project_id="beta")
    assert (await db.get_section("sec-alpha")).project_id == "alpha"

    await db.update_section("sec-alpha", project_id="alpha", title="Still Alpha")
    assert (await db.get_section("sec-alpha")).title == "Still Alpha"

    await db.create_section(_section("alpha", sid="sec-unreferenced"))
    await db.update_section("sec-unreferenced", project_id="beta")
    assert (await db.get_section("sec-unreferenced")).project_id == "beta"

    # (e) Settlement & concurrent writer survival on top of FANO-003
    with pytest.raises(StoreError):
        await db.create_annotation(_annotation("alpha", aid="standalone-rej", section_id="sec-beta"))
    assert not db._db.in_transaction
    async with db.transaction():
        await db.set_setting("tx_after_reject", "ok")
        await db.set_setting("owner_kept", "yes")
        with pytest.raises(StoreError):
            await db.create_annotation(_annotation("alpha", aid="in-tx-rej", section_id="sec-beta"))

    async with _paused(db, "execute") as (entered, release):
        async with _running(
            db.create_annotation(_annotation("alpha", aid="paused-rej", section_id="sec-beta"))
        ) as bad_task:
            await entered.wait()
            async with _running(db.set_setting("contender_survived", "yes")) as contender:
                assert not contender.done()
                release.set()
                with pytest.raises(StoreError):
                    await bad_task
                await contender

    await _reopen(db)
    assert await db.get_setting("tx_after_reject") == "ok"
    assert await db.get_setting("owner_kept") == "yes"
    assert await db.get_setting("contender_survived") == "yes"
    assert await db.get_annotation("in-tx-rej") is None
    assert await db.get_annotation("paused-rej") is None


def _chunk(source, index, text):
    return SourceChunk(
        generate_id(), source.id, source.project_id, index, f"page {index + 1}",
        text, sha256(text.encode()).hexdigest(), _now(),
    )


class TestSourceChunksAndCards:
    async def test_persistent_index_tracks_chunk_changes(self, disk_store):
        store = disk_store
        await store.create_project(_project())
        source = _source()
        await store.create_source(source)
        chunk = _chunk(source, 0, "original")
        await store.create_source_chunk(chunk)
        await _reopen(store)
        assert await store.search_source_chunks("proj-1", "original") == [chunk]
        await store._execute_write("UPDATE source_chunks SET text=? WHERE id=?", ("changed", chunk.id))
        assert await store.search_source_chunks("proj-1", "original") == []
        assert await store.search_source_chunks("proj-1", "changed") == [replace(chunk, text="changed")]
        await store._execute_write("DELETE FROM source_chunks WHERE id=?", (chunk.id,))
        assert await store._get_row("source_chunks_fts", "chunk_id=?", (chunk.id,)) is None

    async def test_project_scope_and_ranking(self, loaded_store):
        store = loaded_store
        await store.create_project(_project("other"))
        local, foreign = _source(), _source("other")
        await store.create_source(local)
        await store.create_source(foreign)
        weak = _chunk(local, 0, "diagram in a long explanation of a line")
        strong = _chunk(local, 1, "diagram diagram diagram")
        private = _chunk(foreign, 0, "diagram diagram diagram diagram secret")
        for chunk in (strong, private, weak):
            await store.create_source_chunk(chunk)
        with pytest.raises(StoreError):
            await store.create_source_chunk(replace(_chunk(local, 2, "leak"), project_id="other"))
        assert await store.list_source_chunks(local.project_id) == [weak, strong]
        assert await store.list_source_chunks("other", local.id) == []
        assert await store.search_source_chunks(local.project_id, "diagram") == [strong, weak]
        assert await store.search_source_chunks(local.project_id, "diagram", limit=1) == [strong]
        assert await store.search_source_chunks(local.project_id, "secret") == []
        assert await store.search_source_chunks("other", "diagram") == [private]
        assert await store.search_source_chunks("other", "leak") == []

    async def test_fts_literals_and_rollback(self, loaded_store):
        store = loaded_store
        source = _source()
        await store.create_source(source)
        chunk = _chunk(source, 0, "शिव शक्ति x² + y = α")
        with pytest.raises(RuntimeError):
            async with store.transaction():
                await store.create_source_chunk(chunk)
                assert await store.search_source_chunks("proj-1", "शिव") == [chunk]
                raise RuntimeError
        assert await store.search_source_chunks("proj-1", "शिव") == []
        await store.create_source_chunk(chunk)
        for query in ('"शिव":', "शक्ति", "x² + y = α", "page:1", "शिव\x00*"):
            assert await store.search_source_chunks("proj-1", query) == [chunk]
        for query in ("", " :*()!? ", "शव", "शक्त", 'शिव" OR secret --', "NOT"):
            assert await store.search_source_chunks("proj-1", query) == []
        assert verify_quote_in_chunk("शिव शक्ति", (await store.list_source_chunks("proj-1"))[0].text)

    async def test_resonance_card(self, loaded_store):
        store = loaded_store
        await store.create_project(_project("other"))
        await store.create_insight(_insight("other", iid="foreign"))
        card = ResonanceCardRecord(
            "card", "proj-1", "Incidence", "Source, p. 2", "geometry", "point on line",
            ["α", "β"], "One intersection", "Disjoint lines", "draft", None, None, _now(),
        )
        with pytest.raises(StoreError):
            await store.create_resonance_card(replace(card, target_insight_id="foreign"))
        await store.create_resonance_card(card)
        assert await store.get_resonance_card(card.id, "proj-1") == card
        assert await store.get_resonance_card(card.id, "other") is None
        assert await store.list_resonance_cards("other") == []
        with pytest.raises(StoreError):
            await store.update_resonance_card(card.id, "other", status="accepted")
        for changes in ({"target_insight_id": "foreign"}, {"id": "new"}, {"title=? --": "x"}):
            with pytest.raises(StoreError):
                await store.update_resonance_card(card.id, "proj-1", **changes)
        assert await store.list_resonance_cards("proj-1") == [card]
        changes = dict(status="reviewed", blind_verdict="pass", target_insight_id="i1",
                       mathematical_candidates=["γ"])
        await store.update_resonance_card(card.id, "proj-1", **changes)
        assert await store.list_resonance_cards("proj-1", "draft") == []
        assert await store.list_resonance_cards("proj-1", "reviewed") == [replace(card, **changes)]

    async def test_system_metric(self, store):
        await store.record_metric(None, "system", 1.0)
        assert (await store.query_metrics("system"))[0]["project_id"] is None


@pytest.mark.parametrize("quote, expected", [
    ("Śiva 42", True), ("\tŚiva\n  42\u00a0शिव ", True),
    ("", False), (" \n ", False), ("Śiva 43", False), ("Śiva invented", False),
    ("śiva 42", False), ("Siva", False), ("शव", False),
])
def test_verify_quote_in_chunk(quote, expected):
    assert verify_quote_in_chunk(quote, "Before Śiva 42\nशिव after") is expected
