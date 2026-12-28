"""Autopilot Multi-Domain Web Research Forager.

Proactively identifies mathematical and cross-domain contemplative/musical/grammatical
knowledge gaps during autonomous cycles, queries public literature APIs (arXiv Atom API,
Wikipedia/MediaWiki API, Wikisource API) without requiring paid search keys, downloads
and chunks full pages via SSRF-safe ExternalSourceDownloader into SQLite FTS5
(source_chunks), and records structured Findings with full provenance.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus
from xml.etree import ElementTree as ET

from researcher.src.downloader import ExternalSourceDownloader
from shared.config import Config
from shared.logging import get_logger
from shared.models import (
    Finding,
    Insight,
    LLMClientInterface,
    Project,
    Source,
    SourceChunk,
    StateStoreInterface,
    content_hash,
    generate_id,
)

log = get_logger("researcher", "forager")

# Curated multi-domain autopilot seed queries ensuring fertile rotation across
# mathematics, Kashmiri Shaivism, Carnatic Shruti/Svara, Panini/Sanskrit, and Riemann
AUTOPILOT_CURIOSITY_TRACKS: tuple[dict[str, str], ...] = (
    {
        "track": "cl03_balanced_cube_and_hidden_zero",
        "provider": "arxiv",
        "query": "all:\"Clifford algebra\" AND (all:\"Cl(0,3)\" OR all:\"biquaternion\" OR all:\"Fano plane\")",
        "rationale": "Investigate Cl(0,3) Clifford product grades, rotors, and hidden bivector/pseudoscalar structure behind vanishing scalar projections.",
    },
    {
        "track": "primes_235_time_and_svara",
        "provider": "wikipedia",
        "query": "Hindu units of time muhurta ghatika truti prana",
        "rationale": "Examine why Vedic/scriptural time units factor exclusively into primes {2, 3, 5} and how cyclic rotational time links to 5-limit svara ratios.",
    },
    {
        "track": "primes_235_time_and_svara",
        "provider": "wikipedia",
        "query": "Five-limit tuning just intonation svara shruti ratios",
        "rationale": "Connect {2,3,5}-smooth musical svara frequency lattices (2^a 3^b 5^c) to rotational closure and comma drift.",
    },
    {
        "track": "subtle_energy_body_nadis_chakras",
        "provider": "wikipedia",
        "query": "Nadi yoga Ida Pingala Sushumna 72000 chakras",
        "rationale": "Study the triadic Ida-Pingala-Susumna axis, 7 primary chakras, and 72,000 = 2^6 * 3^2 * 5^3 nadi branching architecture.",
    },
    {
        "track": "kashmiri_shaivism_pratyabhijna",
        "provider": "wikipedia",
        "query": "Pratyabhijñāhṛdayam Kshemaraja recognition philosophy",
        "rationale": "Explore Kṣemarāja's self-recognition (Pratyabhijñā) — how consciousness knows itself through Knower-Knowing-Known.",
    },
    {
        "track": "carnatic_music_shruti",
        "provider": "wikipedia",
        "query": "Shruti Indian classical music 22 microtones",
        "rationale": "Examine 22-śruti tuning ratios, Bharata's Dhruva-Chala vīṇā comma, and cyclic octave return.",
    },
    {
        "track": "addition_and_multiplication",
        "provider": "arxiv",
        "query": "all:\"Fermat quotient\" AND all:\"zero-sum\" OR all:\"Witt vector\"",
        "rationale": "Compare our triadic carry polynomial Φ_n(Q,R) with Fermat quotients and Witt vector carries.",
    },
    {
        "track": "sanskrit_and_panini",
        "provider": "wikipedia",
        "query": "Shiva Sutras Panini pratyahara formal language",
        "rationale": "Investigate Pāṇini's Māheśvara Sūtra interval compression and grammatical zero (lopa).",
    },
    {
        "track": "carnatic_melakarta",
        "provider": "wikipedia",
        "query": "Melakarta Katapayadi system 72 ragas combinatorics",
        "rationale": "Analyze the 72-Melakarta combinatorial lattice and Kaṭapayādi positional encoding.",
    },
    {
        "track": "relational_foundations",
        "provider": "arxiv",
        "query": "all:\"Fano plane\" AND all:\"octonions\" OR all:\"Clifford algebra\"",
        "rationale": "Connect 7-element Fano plane PG(2,2) orientations to Cl(3,0) and division-algebra triads.",
    },
    {
        "track": "kashmiri_shaivism_spanda",
        "provider": "wikipedia",
        "query": "Spandakarika Vasugupta Shiva Sutras vibration",
        "rationale": "Study Spanda (subtle clock-free pulsation/return) and Śiva Sūtra triadic manifestation.",
    },
    {
        "track": "riemann_and_spectral_balance",
        "provider": "arxiv",
        "query": "all:\"Epstein zeta\" AND all:\"Gaussian integers\" OR all:\"representation numbers\"",
        "rationale": "Relate balanced sum-of-squares Dirichlet quotients N_bal(2m)=r_2(m)r_6(m) to Hecke/Epstein zeta series.",
    },
    {
        "track": "sanskrit_pingala",
        "provider": "wikipedia",
        "query": "Pingala Chandas shastra binary combinatorics Meru Prastara",
        "rationale": "Connect Piṅgala's binary recursion and cyclic return to relational carry representations.",
    },
    {
        "track": "yogic_cosmology_sunya",
        "provider": "wikipedia",
        "query": "Shunya zero Indian mathematics Pingala Brahmagupta",
        "rationale": "Contrast operational/relational Śūnya and Pūrṇa with modern scalar accountancy zero.",
    },
)


class WebResearchForager:
    """Autonomous multi-domain external source discoverer and SSRF-safe downloader."""

    def __init__(
        self,
        store: StateStoreInterface,
        config: Config,
        llm_client: LLMClientInterface | None = None,
        cache_dir: Path | None = None,
        downloader: ExternalSourceDownloader | None = None,
    ) -> None:
        self._store = store
        self._config = config
        self._llm = llm_client
        db_path = Path(str(config.get("database.path", "data/research.db")))
        base_dir = cache_dir or (db_path.parent if str(db_path) != ":memory:" else Path("/tmp/fano_source_cache"))
        self._downloader = downloader or ExternalSourceDownloader(base_dir / "source_cache")

    async def _choose_next_forage_spec(self, project: Project) -> dict[str, str]:
        """Select a non-duplicate mathematical or contemplative/musical/grammatical web query."""
        setting_key = f"forager.seen_queries.{project.id}"
        raw_seen = await self._store.get_setting(setting_key)
        seen: list[str] = json.loads(raw_seen) if raw_seen else []
        seen_set = {q.lower().strip() for q in seen}

        # First work through any unseen curated cross-domain & math tracks (for fano-mathematics),
        # or project-configured research_domains tracks (for any other project such as Black Holes!).
        if project.id == "fano-mathematics":
            candidate_tracks = list(AUTOPILOT_CURIOSITY_TRACKS)
        else:
            candidate_tracks = []
            for d_idx, rd in enumerate(project.research_domains or []):
                kw_phrase = " ".join(rd.keywords[:4]) if rd.keywords else rd.name.replace("_", " ")
                candidate_tracks.append({
                    "track": rd.name,
                    "provider": "arxiv",
                    "query": f"all:{kw_phrase}",
                    "rationale": f"Explore primary arXiv literature for {rd.name} ({kw_phrase}).",
                })
                candidate_tracks.append({
                    "track": rd.name,
                    "provider": "wikipedia",
                    "query": kw_phrase,
                    "rationale": f"Build conceptual background and cross-links for {rd.name}.",
                })

        for spec in candidate_tracks:
            if spec["query"].lower().strip() not in seen_set:
                seen.append(spec["query"])
                await self._store.set_setting(setting_key, json.dumps(seen[-200:]))
                return dict(spec)

        # Once baseline tracks are covered, formulate dynamic gap-driven queries from recent insights
        insights = await self._store.list_insights(project.id)
        turn_idx = len(seen)
        use_arxiv = (turn_idx % 2 == 0)
        provider = "arxiv" if use_arxiv else "wikipedia"
        domains = project.research_domains or []
        dom = domains[turn_idx % len(domains)].name if domains else ("addition_and_multiplication" if use_arxiv else "kashmiri_shaivism_pratyabhijna")

        if self._llm is not None and insights:
            latest = insights[-1].text[:260]
            prompt = (
                f"Given our research insight: '{latest}' for project '{project.name}' (domain '{dom}'), "
                f"propose ONE concise 4-to-7 word search query for {'arXiv research papers' if use_arxiv else 'encyclopedic reference articles'} "
                "that could reveal a key theorem, physical mechanism, or literature precedent. Reply with ONLY the raw query text."
            )
            try:
                backends = self._llm.get_available_backends() if hasattr(self._llm, "get_available_backends") else ["gemini"]
                resp = await self._llm.send(backends[0] if backends else "gemini", prompt, module="researcher")
                q = re.sub(r"[\"'`\n]+", " ", resp.text).strip()[:90]
                if q and q.lower() not in seen_set:
                    seen.append(q)
                    await self._store.set_setting(setting_key, json.dumps(seen[-200:]))
                    return {
                        "track": dom,
                        "provider": provider,
                        "query": q,
                        "rationale": f"Autopilot curiosity query sparked by insight {insights[-1].id[:8]}.",
                    }
            except Exception as exc:
                log.warning("researcher.forager.llm_query_fallback", error=str(exc))

        pool = candidate_tracks or list(AUTOPILOT_CURIOSITY_TRACKS)
        fallback = pool[turn_idx % len(pool)]
        return dict(fallback)

    async def discover_urls(self, provider: str, query: str, max_results: int = 2) -> list[dict[str, str]]:
        """Query arXiv Atom API or Wikipedia MediaWiki API via SSRF-safe ExternalSourceDownloader."""
        discovered: list[dict[str, str]] = []
        if provider == "arxiv":
            api_url = f"https://export.arxiv.org/api/query?search_query={quote_plus(query)}&start=0&max_results={max_results}"
            doc = await self._downloader.download(api_url)
            raw_xml = doc.cache_path.read_bytes().decode("utf-8", errors="replace")
            root = ET.fromstring(raw_xml)
            for entry in root.findall("{http://www.w3.org/2005/Atom}entry")[:max_results]:
                id_el = entry.find("{http://www.w3.org/2005/Atom}id")
                title_el = entry.find("{http://www.w3.org/2005/Atom}title")
                sum_el = entry.find("{http://www.w3.org/2005/Atom}summary")
                if id_el is not None and id_el.text:
                    abs_url = id_el.text.strip().replace("http://arxiv.org/", "https://arxiv.org/")
                    discovered.append({
                        "url": abs_url,
                        "title": f"[arXiv] {' '.join((title_el.text or '').split())}" if title_el is not None else abs_url,
                        "snippet": " ".join((sum_el.text or "").split()) if sum_el is not None else "",
                    })
        else:
            api_url = (
                "https://en.wikipedia.org/w/api.php?action=query&list=search"
                f"&srsearch={quote_plus(query)}&srlimit={max_results}&format=json&utf8=1"
            )
            doc = await self._downloader.download(api_url)
            payload = json.loads(doc.cache_path.read_bytes().decode("utf-8", errors="replace"))
            for item in payload.get("query", {}).get("search", [])[:max_results]:
                page_title = item.get("title", "").strip()
                if not page_title:
                    continue
                clean_snip = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
                wiki_url = f"https://en.wikipedia.org/wiki/{quote_plus(page_title.replace(' ', '_'))}"
                # Fetch clean plain-text extract via MediaWiki extracts API for clean chunking
                extract_api = (
                    "https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
                    f"&explaintext=1&titles={quote_plus(page_title)}&format=json&utf8=1"
                )
                discovered.append({
                    "url": wiki_url,
                    "download_url": extract_api,
                    "title": f"[External Source] {page_title}",
                    "snippet": clean_snip,
                })
        return discovered

    async def ingest_external_url(
        self,
        project_id: str,
        *,
        public_url: str,
        download_url: str | None = None,
        title: str,
        domain: str,
        rationale: str,
        fallback_snippet: str = "",
    ) -> dict[str, Any] | None:
        """Download full text via ExternalSourceDownloader, chunk into FTS5, and persist Source + Finding."""
        existing = await self._store.get_source_by_url(public_url, project_id)
        if existing is not None:
            return {"source_id": existing.id, "url": public_url, "already_exists": True}

        fetch_target = download_url or public_url
        doc = await self._downloader.download(fetch_target)
        extracted_chunks: list[tuple[str, str]] = []

        if download_url and "action=query&prop=extracts" in download_url:
            payload = json.loads(doc.cache_path.read_bytes().decode("utf-8", errors="replace"))
            pages = payload.get("query", {}).get("pages", {})
            full_txt = "\n\n".join(p.get("extract", "") for p in pages.values() if p.get("extract")).strip()
            if full_txt:
                for idx in range(0, min(len(full_txt), 24000), 2400):
                    seg = full_txt[idx:idx + 2400].strip()
                    if seg:
                        extracted_chunks.append((f"wikipedia#char={idx}", seg))
        if not extracted_chunks:
            extracted_chunks = [(ch.locator, ch.text) for ch in doc.chunks[:10] if ch.text.strip()]

        now = datetime.now(timezone.utc)
        trust = 85 if "arxiv.org" in public_url else 78
        src = Source(
            id=generate_id(),
            project_id=project_id,
            url=public_url,
            domain=domain,
            title=title,
            trust_score=trust,
            trust_tier="trusted",
            content_hash=doc.sha256[:16],
            evaluated_at=now,
            created_at=now,
        )
        await self._store.create_source(src)

        if hasattr(self._store, "create_source_chunk"):
            for idx, (loc, txt) in enumerate(extracted_chunks):
                await self._store.create_source_chunk(SourceChunk(
                    id=f"{src.id}:chunk:{idx}",
                    source_id=src.id,
                    project_id=project_id,
                    chunk_index=idx,
                    locator=loc,
                    text=txt,
                    sha256=content_hash(txt),
                    created_at=now,
                ))

        lead_excerpt = (extracted_chunks[0][1][:900] if extracted_chunks else fallback_snippet).strip()
        summary = (
            f"**Autopilot Discovery ({domain}):** {rationale}\n\n"
            f"**Extracted Passage:** {lead_excerpt}"
        )
        finding = Finding(
            id=generate_id(),
            project_id=project_id,
            source_id=src.id,
            finding_type="autopilot_discovery",
            summary=summary,
            confidence=round(trust / 100.0, 2),
            domain=domain,
            related_insight_id=None,
            created_at=now,
        )
        await self._store.create_finding(finding)
        return {
            "source_id": src.id,
            "finding_id": finding.id,
            "url": public_url,
            "title": title,
            "chunks_stored": len(extracted_chunks),
        }

    async def run_autopilot_step(
        self,
        project: Project,
        *,
        explicit_query: str | None = None,
        explicit_domain: str | None = None,
        max_results: int = 2,
    ) -> dict[str, Any]:
        """Run one bounded autonomous web research step (skipped in FANO_OFFLINE_TEST=1)."""
        if os.environ.get("FANO_OFFLINE_TEST") == "1":
            return {"skipped": "offline_test_mode"}

        if explicit_query:
            dom = explicit_domain or "directed_research"
            prov = "arxiv" if any(k in explicit_query.lower() for k in ("theorem", "zeta", "prime", "fano", "clifford", "triad", "witt")) else "wikipedia"
            spec = {
                "track": dom,
                "provider": prov,
                "query": explicit_query,
                "rationale": f"Research query for '{explicit_query}'.",
            }
        else:
            spec = await self._choose_next_forage_spec(project)

        try:
            await self._store.set_setting(f"live.current_activity.{project.id}", json.dumps({
                "project_id": project.id,
                "stage": "foraging_external_sources",
                "label": f"Reading External Literature ({spec['provider']} · {spec['track']})",
                "detail": f"Query: {spec['query']} — {spec['rationale']}",
                "query": spec["query"],
                "domain": spec["track"],
                "link": "/dashboard#research",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }))
        except Exception:
            pass

        ingested: list[dict[str, Any]] = []
        try:
            candidates = await self.discover_urls(spec["provider"], spec["query"], max_results=max_results)
            for cand in candidates:
                res = await self.ingest_external_url(
                    project.id,
                    public_url=cand["url"],
                    download_url=cand.get("download_url"),
                    title=cand["title"],
                    domain=spec["track"],
                    rationale=spec["rationale"],
                    fallback_snippet=cand.get("snippet", ""),
                )
                if res:
                    ingested.append(res)
        except Exception as exc:
            log.warning("researcher.forager.step_error", query=spec["query"], error=str(exc))
            return {"ok": False, "query": spec["query"], "track": spec["track"], "error": str(exc)}

        return {
            "ok": True,
            "origin": "manual" if explicit_query else "autopilot",
            "track": spec["track"],
            "provider": spec["provider"],
            "query": spec["query"],
            "ingested": ingested,
        }
