"""Offline checks for prior work ingestion and the blinded resonance loop."""

from dataclasses import asdict, replace
from io import BytesIO
import json
from unittest.mock import AsyncMock, Mock
from zipfile import ZipFile

import pytest
import yaml

from researcher.src.harvester import PriorWorkHarvester
from researcher.src.resonance import BlindedResonanceEngine, ResonanceProposal
from researcher.src.searcher import SearchExecutor
from shared.graph import EdgeKind, KnowledgeGraph, NodeKind
from shared.models import LLMResponse, SeedType


@pytest.fixture
def proposal():
    return ResonanceProposal(
        source_citation="Kshemaraja, Pratyabhijna, Shiva Sutra (Sanskrit), Sadhguru",
        relational_skeleton="A rotation permutes three labels while preserving adjacency.",
        mathematical_candidates=[
            "Kṣemarāja cyclic action", "Śiva Kashmiri Shaivism permutation representation",
            "Sadhguru baseline quotient identifying all labels",
        ],
        discriminating_prediction="The sacred action has three distinct images of each label.",
        kill_condition="Refute if a Pratyabhijñā label has a singleton orbit.",
    )


@pytest.fixture
def client():
    llm = Mock()
    llm.get_available_backends.return_value = ["offline"]
    llm.send = AsyncMock()
    return llm


def reply(data):
    return LLMResponse(
        success=True, text=json.dumps(data), backend="offline", model="test",
        token_usage=None, error=None,
    )


def edges(graph, pid):
    return [edge for node in graph.list_nodes(pid) for edge in graph.get_outgoing_edges(pid, node.id)]


class TestHarvester:
    async def test_curated_manifest(self, tmp_path, store_with_project, sample_project, proposal):
        store = store_with_project
        pid = sample_project.id
        store.create_resonance_card = AsyncMock()
        graph = KnowledgeGraph(store)
        path = tmp_path / "curated.yaml"
        manifest = {
            "established_theorems": [
                {"title": "Triangles", "statement": "Triangles have three edges."},
                {"title": "Cycles", "statement": "Cycles are connected."},
            ],
            "obstructions": [{"statement": "A loop prevents proper coloring."}],
            "resonance_cards": [asdict(proposal)],
            "frontier_seeds": [{"text": "Which graphs are rigid?", "type": "question"}],
        }
        path.write_text(yaml.safe_dump(manifest))
        for _ in range(2):
            await PriorWorkHarvester(store, graph).load_curated_manifest(path, pid)
            sources = await store.list_sources(pid)
            findings = await store.list_findings(pid)
            assert len(sources) == len(findings) == 4
            assert {f.source_id for f in findings} == {s.id for s in sources}
            assert sum(s.trust_tier == "authoritative" for s in sources) == 3
            assert len(await store.list_seeds(pid)) == 1
            nodes = graph.list_nodes(pid)
            assert len(nodes) == 6
            assert [n.kind for n in nodes if n.verified] == [
                NodeKind.THEOREM, NodeKind.THEOREM, NodeKind.OBSTRUCTION,
            ]
            assert {n.kind for n in nodes if not n.verified} == {
                NodeKind.SEED, NodeKind.SOURCE_PASSAGE, NodeKind.STRUCTURAL_MOTIF,
            }
            assert [e.kind for e in edges(graph, pid)] == [EdgeKind.RESONANCE_BRIDGE]
        store.create_resonance_card.assert_awaited_once()

    async def test_seed_content_hash(self, tmp_path, store_with_project, sample_project):
        pid = sample_project.id
        graph = KnowledgeGraph(store_with_project)
        harvester = PriorWorkHarvester(store_with_project, graph)
        await harvester.import_v1_seeds({"text": "Three points"}, pid)
        path = tmp_path / "legacy.yaml"
        path.write_text("seeds:\n  - text: THREE   points\n  - text: Four points\n    priority: 8\n")
        await harvester.import_v1_seeds(path, pid)
        await harvester.import_v1_seeds(path, pid)
        seeds = await store_with_project.list_seeds(pid)
        assert [(s.text, s.priority) for s in seeds] == [("Four points", 8), ("Three points", 5)]
        assert {n.id for n in graph.list_nodes(pid, NodeKind.SEED)} == {s.id for s in seeds}

    async def test_read_only_corpus(self, tmp_path, store_with_project, sample_project, client):
        store = store_with_project
        pid = sample_project.id
        graph = KnowledgeGraph(store)
        harvester = PriorWorkHarvester(store, graph)
        private = "FACTORIZATION_BRIEF.md"
        (tmp_path / private).write_text("synthetic reserved marker")
        (tmp_path / "alias.txt").symlink_to(tmp_path / private)
        (tmp_path / "notes.md").write_text("triangle")
        (tmp_path / "notes.tex").write_text("square")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "notes.txt").write_text("pentagon")
        data = BytesIO()
        with ZipFile(data, "w") as odt:
            odt.writestr("content.xml", '<body xmlns:text="urn:test"><text:p>hexagon</text:p></body>')
        (tmp_path / "notes.odt").write_bytes(data.getvalue())
        with ZipFile(tmp_path / "papers.zip", "w") as archive:
            archive.writestr("more/notes.md", "heptagon")
            archive.writestr("more/" + private, "synthetic reserved archive")
            archive.writestr("more/skip.bin", "unrelated")

        def snapshot():
            return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in tmp_path.rglob("*")}

        before = snapshot()
        for _ in range(2):
            await harvester.scan_corpus_directory(tmp_path, pid)
            assert len(await store.list_sources(pid)) == 5
            assert sorted(f.summary for f in await store.list_findings(pid)) == [
                "heptagon", "hexagon", "pentagon", "square", "triangle",
            ]
        await harvester.scan_corpus_directory(tmp_path, pid, include_private=True)
        assert snapshot() == before
        assert len(graph.list_nodes(pid)) == 5
        private_sources = [s for s in await store.list_sources(pid) if s.domain == "private_local"]
        assert len(private_sources) == 2
        findings = [f for f in await store.list_findings(pid) if f.finding_type == "addition_multiplication"]
        assert {f.source_id for f in findings} == {s.id for s in private_sources}
        store.search_source_chunks = AsyncMock(return_value=[
            {"source_id": private_sources[0].id, "text": "reserved"},
        ])
        client.send.return_value = reply([])
        searcher = SearchExecutor(client, {}, store)
        assert await searcher.search("reserved", [], project_id=pid) == []
        assert "synthetic" not in client.send.call_args.kwargs["prompt"]

    async def test_local_before_simulation(self, tmp_path, store_with_project, sample_project, client):
        store = store_with_project
        pid = sample_project.id
        path = tmp_path / "local.yaml"
        path.write_text("established_theorems: [Every polygon has vertices]\n"
                        "obstructions: [A loop prevents proper coloring]\n")
        await PriorWorkHarvester(store).load_curated_manifest(path, pid)
        searcher = SearchExecutor(client, {}, store)
        hits = await searcher.search("Which polygon?", [], project_id=pid)
        assert [h.snippet for h in hits] == ["Every polygon has vertices"]
        hits = await searcher.search("What prevents coloring?", [], project_id=pid)
        assert [h.snippet for h in hits] == ["A loop prevents proper coloring"]
        source = await store.get_source_by_url(hits[0].url, pid)
        store.search_source_chunks = AsyncMock(return_value=[
            {"source_id": source.id, "text": "A related partition"},
        ])
        hits = await searcher.search("partition", [], project_id=pid)
        assert [h.snippet for h in hits] == ["A related partition"]
        client.send.assert_not_awaited()
        store.search_source_chunks.return_value = []
        client.send.return_value = reply([])
        assert await searcher.search("unrelated", [], project_id=pid) == []
        client.send.assert_awaited_once()


class TestBlindedResonance:
    @pytest.mark.parametrize("changes", [
        {"source_citation": " "}, {"relational_skeleton": ""},
        {"relational_skeleton": "Sadhguru permutes three labels"},
        {"mathematical_candidates": ["one", "baseline"]},
        {"mathematical_candidates": ["one", "two", "three"]},
        {"mathematical_candidates": ["one", "one", "baseline"]},
        {"discriminating_prediction": ""}, {"kill_condition": " "},
    ])
    async def test_validation(self, changes, proposal, client, store_with_project, sample_project):
        engine = BlindedResonanceEngine(store_with_project, client, {})
        with pytest.raises(ValueError):
            await engine.evaluate(replace(proposal, **changes), sample_project.id)
        client.send.assert_not_awaited()

    async def test_survival(self, proposal, client, store_with_project, sample_project):
        store = store_with_project
        pid = sample_project.id
        graph = KnowledgeGraph(store)
        client.send.return_value = reply({"status": "survived", "reason": "Distinct orbits"})
        result = await BlindedResonanceEngine(store, client, {}, graph).evaluate(proposal, pid)
        prompt = client.send.call_args.kwargs["prompt"].casefold()
        for term in ("kshemaraja", "kṣemarāja", "sadhguru", "pratyabhijna", "pratyabhijñā",
                     "shiva", "śiva", "sutra", "sanskrit", "sacred", "kashmiri", "shaivism"):
            assert term not in prompt
        assert "refute" in prompt and "baseline suffices" in prompt
        assert "permutation representation" in prompt and "singleton orbit" in prompt
        seed, = await store.list_seeds(pid)
        assert result.status == "survived" and result.seeds == (seed,)
        assert seed.type in (SeedType.CONJECTURE, SeedType.QUESTION)
        assert proposal.discriminating_prediction in seed.text and proposal.kill_condition in seed.text
        assert not await store.list_insights(pid)
        assert all(not n.verified for n in graph.list_nodes(pid))
        assert len(graph.find_cross_domain_bridges(pid)) == 1
        assert {e.kind for e in edges(graph, pid)} == {EdgeKind.RESONANCE_BRIDGE}

    async def test_refutation(self, proposal, client, store_with_project, sample_project):
        store = store_with_project
        pid = sample_project.id
        graph = KnowledgeGraph(store)
        client.send.return_value = reply({"status": "refuted", "reason": "Baseline suffices"})
        result = await BlindedResonanceEngine(store, client, {}, graph).evaluate(proposal, pid)
        assert result.status == "refuted" and not result.seeds
        assert not await store.list_seeds(pid)
        finding, = await store.list_findings(pid)
        assert json.loads(finding.summary)["status"] == "refuted"
        assert not edges(graph, pid)

    async def test_ambiguous_reply(self, proposal, client, store_with_project, sample_project):
        client.send.return_value = reply({"status": "unknown"})
        with pytest.raises(ValueError, match="verdict"):
            await BlindedResonanceEngine(store_with_project, client, {}).evaluate(proposal, sample_project.id)
        assert not await store_with_project.list_seeds(sample_project.id)
