"""Read-only ingestion of curated prior work, corpus passages and legacy seeds."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Iterator
from xml.etree import ElementTree
from zipfile import ZipFile

import yaml

from shared.graph import EdgeKind, GraphEdge, GraphNode, KnowledgeGraph, NodeKind
from shared.models import (
    Confidence, Finding, ResonanceCardRecord, Seed, SeedStatus, SeedType, Source,
    StateStoreInterface, content_hash, generate_id,
)

_PRIVATE_NAMES = {"factorization_brief.md", "private_brief.md"}
_TEXT = {".md", ".tex", ".txt"}


def _is_private(name: str) -> bool:
    return name.replace("\\", "/").split("/")[-1].casefold() in _PRIVATE_NAMES


def _yaml(path: str | Path) -> Any:
    path = Path(path)
    if _is_private(path.name) or _is_private(path.resolve().name):
        raise ValueError("A private passage cannot be used as a manifest")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _passage(data: bytes, suffix: str) -> str:
    if suffix != ".odt":
        return data.decode("utf-8-sig").strip()
    with ZipFile(BytesIO(data)) as odt:
        root = ElementTree.fromstring(odt.read("content.xml"))
    return "\n".join(
        "".join(p.itertext()) for p in root.iter()
        if p.tag.rsplit("}", 1)[-1] in {"p", "h"}
    ).strip()


def _documents(root: Path, include_private: bool) -> Iterator[tuple[str, str, str]]:
    """Yield URL, title and text. Filter private names before opening each member."""
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        suffix = path.suffix.casefold()
        if suffix == ".zip":
            with ZipFile(path) as archive:
                for member in archive.infolist():
                    name = member.filename
                    ext = Path(name).suffix.casefold()
                    if member.is_dir() or ext not in _TEXT | {".odt"}:
                        continue
                    if _is_private(name) and not include_private:
                        continue
                    yield f"{path.as_uri()}!/{name}", name, _passage(archive.read(member), ext)
        elif suffix in _TEXT | {".odt"} and (include_private or not _is_private(path.name)):
            yield path.as_uri(), path.name, _passage(path.read_bytes(), suffix)


async def record_passage(
    store: StateStoreInterface, project_id: str, url: str, title: str,
    text: str, kind: str, domain: str, *, verified: bool = False,
) -> tuple[Finding, bool]:
    """Reuse a source by project and URL. Separate distinct claims from the same source."""
    now = datetime.now(timezone.utc)
    source = await store.get_source_by_url(url, project_id)
    if source is None:
        source = Source(
            id=generate_id(), project_id=project_id, url=url, title=title, domain=domain,
            trust_score=100 if verified else 0, trust_tier="authoritative" if verified else None,
            content_hash=content_hash(text), evaluated_at=now if verified else None, created_at=now,
        )
        await store.create_source(source)
    finding_id = f"{source.id}:{kind}:{content_hash(text)}"
    previous = await store.get_finding(finding_id)
    if previous:
        return previous, False
    finding = Finding(
        id=finding_id, project_id=project_id, source_id=source.id, finding_type=kind,
        summary=text, confidence=1.0 if verified else 0.0, domain=domain,
        related_insight_id=None, created_at=now,
    )
    await store.create_finding(finding)
    return finding, True


async def record_card(
    store: StateStoreInterface, graph: KnowledgeGraph | None, project_id: str,
    card: dict[str, Any], status: str, seed: Seed | None = None,
) -> None:
    citation = card["source_citation"]
    skeleton = card["relational_skeleton"]
    record = dict(card, project_id=project_id, status=status)
    if seed:
        record["seed_id"] = seed.id
    finding, created = await record_passage(
        store, project_id, f"resonance://{content_hash(citation)}", citation,
        json.dumps(record, sort_keys=True, ensure_ascii=False), "resonance_card", "contemplative",
    )
    if created and hasattr(store, "create_resonance_card"):
        await store.create_resonance_card(ResonanceCardRecord(
            id=finding.id,
            project_id=project_id,
            title=str(card.get("title") or citation[:120]),
            source_citation=citation,
            domain=str(card.get("domain") or "contemplative"),
            relational_skeleton=skeleton,
            mathematical_candidates=list(card.get("mathematical_candidates", [])),
            discriminating_prediction=str(card.get("discriminating_prediction", "")),
            kill_condition=str(card.get("kill_condition", "")),
            status=status,
            blind_verdict=str(card.get("reason") or status),
            target_insight_id=card.get("target_insight_id"),
            created_at=finding.created_at,
        ))
    if graph is None or status == "refuted":
        return
    passage_id = finding.source_id
    motif_id = f"motif:{content_hash(skeleton)}"
    await graph.upsert_node(GraphNode(
        passage_id, project_id, NodeKind.SOURCE_PASSAGE, citation, domain="contemplative",
    ))
    await graph.upsert_node(GraphNode(
        motif_id, project_id, NodeKind.STRUCTURAL_MOTIF, skeleton,
    ))
    await graph.upsert_edge(GraphEdge(project_id, passage_id, motif_id, EdgeKind.RESONANCE_BRIDGE))
    if seed:
        await graph.upsert_node(GraphNode(
            seed.id, project_id, NodeKind.SEED, seed.text, domain="mathematics",
        ))
        await graph.upsert_edge(GraphEdge(project_id, seed.id, motif_id, EdgeKind.RESONANCE_BRIDGE))


class PriorWorkHarvester:
    def __init__(self, store: StateStoreInterface, graph: KnowledgeGraph | None = None):
        self.store = store
        self.graph = graph

    async def load_curated_manifest(self, manifest_path: str | Path, project_id: str) -> None:
        """Only explicit theorem and obstruction sections confer verified status."""
        manifest = _yaml(manifest_path)
        for section, kind in (
            ("established_theorems", NodeKind.THEOREM),
            ("obstructions", NodeKind.OBSTRUCTION),
        ):
            for entry in manifest.get(section, []):
                item = {"statement": entry} if isinstance(entry, str) else entry
                text = (item.get("statement") or item.get("text") or item.get("summary")
                        or item.get("description") or item.get("title") or "").strip()
                if not text:
                    raise ValueError(f"Missing statement in {section}")
                title = item.get("title") or item.get("name") or text
                url = item.get("url") or item.get("source") or f"prior://{kind.value}/{content_hash(text)}"
                domain = item.get("domain") or "mathematics"
                finding, _ = await record_passage(
                    self.store, project_id, url, title, text, kind.value, domain, verified=True,
                )
                if self.graph:
                    await self.graph.upsert_node(GraphNode(
                        finding.id, project_id, kind, title, domain=domain, verified=True,
                        metadata={"source_id": finding.source_id, "statement": text},
                    ))
        for card in manifest.get("resonance_cards", []):
            await record_card(self.store, self.graph, project_id, card, "curated")
        await self.import_v1_seeds(manifest.get("frontier_seeds", []), project_id)

    async def scan_corpus_directory(
        self, root_path: str | Path, project_id: str, *, include_private: bool = False,
    ) -> None:
        root = Path(root_path).resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        for url, title, text in _documents(root, include_private):
            if not text:
                continue
            private = _is_private(title)
            finding, _ = await record_passage(
                self.store, project_id, url, title, text,
                "addition_multiplication" if private else "source_passage",
                "private_local" if private else "corpus",
            )
            if self.graph and not private:
                await self.graph.upsert_node(GraphNode(
                    finding.id, project_id, NodeKind.SOURCE_PASSAGE, title, domain="corpus",
                    metadata={"source_id": finding.source_id},
                ))

    async def import_v1_seeds(
        self, seeds: str | Path | dict | list, project_id: str,
    ) -> list[Seed]:
        """Accept a YAML file, a seeds mapping, a single dictionary or a list."""
        if isinstance(seeds, (str, Path)):
            seeds = _yaml(seeds)
        if isinstance(seeds, dict):
            seeds = seeds.get("seeds", [seeds])
        known = {content_hash(s.text): s for s in await self.store.list_seeds(project_id)}
        imported = []
        for entry in seeds:
            item = {"text": entry} if isinstance(entry, str) else entry
            text = item["text"].strip()
            if not text:
                raise ValueError("Blank seed text")
            key = content_hash(text)
            if key not in known:
                now = datetime.now(timezone.utc)
                seed = Seed(
                    id=generate_id(), project_id=project_id, text=text,
                    type=SeedType(item.get("type", "conjecture").lower()),
                    priority=item.get("priority", 5), tags=item.get("tags", []),
                    confidence=Confidence(item["confidence"].lower()) if item.get("confidence") else None,
                    source=item.get("source", "prior_work"), notes=item.get("notes"),
                    status=SeedStatus.ACTIVE, parent_seed_id=None, modification_reason=None,
                    exploration_count=0, created_at=now, updated_at=now,
                )
                await self.store.create_seed(seed)
                known[key] = seed
                imported.append(seed)
            if self.graph:
                seed = known[key]
                await self.graph.upsert_node(GraphNode(
                    seed.id, project_id, NodeKind.SEED, seed.text, domain="mathematics",
                ))
        return imported
