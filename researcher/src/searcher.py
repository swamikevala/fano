"""Search local prior work before simulating an external search."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from shared.logging import get_logger
from shared.models import SearchResult
from researcher.src.prompts import SEARCH_SIMULATION

if TYPE_CHECKING:
    from shared.config import Config
    from shared.models import LLMClientInterface, ResearchDomain, StateStoreInterface

logger = get_logger("researcher", "searcher")


def _format_domains(domains: list[ResearchDomain]) -> str:
    if not domains:
        return "General"
    parts = []
    for d in domains:
        kw = ", ".join(d.keywords) if d.keywords else "general"
        parts.append(f"{d.name} ({kw})")
    return "; ".join(parts)


def _terms(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}", text.casefold())) - {
        "the", "and", "are", "for", "from", "with", "can", "does", "what",
        "which", "how", "that", "this", "there", "about", "theorem", "obstruction",
    }


class SearchExecutor:

    def __init__(
        self, llm_client: LLMClientInterface, config: Config,
        store: StateStoreInterface | None = None,
    ) -> None:
        self._llm = llm_client
        self._config = config
        self._store = store

    async def search(
        self,
        question: str,
        domains: list[ResearchDomain],
        max_results: int | None = None,
        *,
        project_id: str | None = None,
    ) -> list[SearchResult]:
        """Execute a search for a research question."""
        limit = max_results or self._config.get(
            "researcher.max_searches_per_question", 5,
        )
        if self._store and project_id:
            local = await self._search_local(project_id, question, limit)
            if local:
                return local
        prompt = SEARCH_SIMULATION.format(
            question=question,
            formatted_domains=_format_domains(domains),
            max_results=limit,
        )
        backends = self._llm.get_available_backends()
        backend = backends[0] if backends else "claude"

        resp = await self._llm.send(backend, prompt=prompt)
        if not resp.success:
            logger.warning("researcher.search.failed", error=resp.error)
            return []

        results = self._parse_results(resp.text)
        return results[:limit]

    async def _search_local(self, project_id: str, question: str, limit: int) -> list[SearchResult]:
        store = self._store
        assert store is not None
        sources = {
            s.id: s for s in await store.list_sources(project_id)
            if s.domain != "private_local"
        }
        terms = _terms(question)
        matches = []
        for finding in await store.list_findings(project_id):
            source = sources.get(finding.source_id)
            # Never feed extracted evidence or tentative card records back as prior work.
            if not source or finding.related_insight_id or finding.finding_type not in {
                "theorem", "established_theorem", "obstruction", "source_passage",
            }:
                continue
            title = source.title or source.url
            overlap = terms & _terms(f"{title} {finding.summary}")
            if overlap:
                matches.append((len(overlap), SearchResult(
                    source.url, title, finding.summary, source.domain,
                )))
        matches.sort(key=lambda pair: pair[0], reverse=True)
        results = [result for _, result in matches[:limit]]
        if len(results) < limit and hasattr(store, "search_source_chunks"):
            chunks = await store.search_source_chunks(project_id, question, limit=limit)
            seen = {result.url for result in results}
            for chunk in chunks:
                if isinstance(chunk, dict):
                    source = sources.get(chunk.get("source_id"))
                    text = chunk.get("text") or chunk.get("content")
                else:
                    source = sources.get(chunk.source_id)
                    text = getattr(chunk, "text", None) or getattr(chunk, "content", None)
                if source and text and source.url not in seen:
                    results.append(SearchResult(source.url, source.title or source.url, text, source.domain))
                    seen.add(source.url)
        return results[:limit]

    @staticmethod
    def _parse_results(text: str) -> list[SearchResult]:
        """Parse JSON array of search result objects from LLM response."""
        try:
            parsed = json.loads(text.strip())
            if not isinstance(parsed, list):
                return []
            results = []
            for item in parsed:
                if isinstance(item, dict) and "url" in item and "title" in item:
                    results.append(SearchResult(
                        url=item["url"],
                        title=item["title"],
                        snippet=item.get("snippet", ""),
                        domain=item.get("domain"),
                    ))
            return results
        except (json.JSONDecodeError, TypeError):
            logger.warning("researcher.search.parse_failed")
            return []
