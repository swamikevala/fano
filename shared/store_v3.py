"""Project-scoped source and resonance operations for StateStore."""

from dataclasses import asdict, fields as dataclass_fields
import json
import unicodedata

from shared.errors import StoreError
from shared.models import ResonanceCardRecord, SourceChunk
from shared.store_hydrate import hydrate_resonance_card, hydrate_source_chunk


_CARD_FIELDS = {f.name for f in dataclass_fields(ResonanceCardRecord)} - {
    "id", "project_id", "created_at",
}


def _match_query(query: str) -> str:
    """Quote literal words, including combining marks, with implicit FTS AND."""
    chars = []
    for char in query:
        category = unicodedata.category(char)
        chars.append(char if category[0] in "LNM" or category == "Co" else " ")
    return " ".join(f'"{word}"' for word in dict.fromkeys("".join(chars).split()))


class SourceStoreMixin:
    async def create_source_chunk(self, chunk: SourceChunk) -> None:
        await self._insert("source_chunks", asdict(chunk))

    async def list_source_chunks(
        self, project_id: str, source_id: str | None = None,
    ) -> list[SourceChunk]:
        where, params = "project_id=?", (project_id,)
        if source_id is not None:
            where += " AND source_id=?"
            params += (source_id,)
        rows = await self._get_rows("source_chunks", where, params, order="source_id, chunk_index")
        return [hydrate_source_chunk(row) for row in rows]

    async def search_source_chunks(
        self, project_id: str, query: str, limit: int = 20,
    ) -> list[SourceChunk]:
        match = _match_query(query)
        if not match or limit <= 0:
            return []
        sql = """
            SELECT c.* FROM source_chunks_fts AS f
            JOIN source_chunks AS c ON c.id=f.chunk_id AND c.project_id=f.project_id
            WHERE source_chunks_fts MATCH ? AND f.project_id=? AND c.project_id=?
            ORDER BY bm25(source_chunks_fts), c.source_id, c.chunk_index
            LIMIT ?
        """
        async with self._db.execute(sql, (match, project_id, project_id, limit)) as cur:
            return [hydrate_source_chunk(dict(row)) for row in await cur.fetchall()]

    async def create_resonance_card(self, card: ResonanceCardRecord) -> None:
        await self._insert("resonance_cards", asdict(card))

    async def get_resonance_card(
        self, card_id: str, project_id: str,
    ) -> ResonanceCardRecord | None:
        row = await self._get_row("resonance_cards", "id=? AND project_id=?", (card_id, project_id))
        return hydrate_resonance_card(row) if row else None

    async def list_resonance_cards(
        self, project_id: str, status: str | None = None,
    ) -> list[ResonanceCardRecord]:
        where, params = "project_id=?", (project_id,)
        if status is not None:
            where += " AND status=?"
            params += (status,)
        rows = await self._get_rows("resonance_cards", where, params, order="created_at, id")
        return [hydrate_resonance_card(row) for row in rows]

    async def update_resonance_card(self, card_id: str, project_id: str, **fields: object) -> None:
        if not fields:
            return
        if fields.keys() - _CARD_FIELDS:
            raise StoreError("Unknown or immutable resonance card field")
        if "mathematical_candidates" in fields:
            fields["mathematical_candidates"] = json.dumps(fields["mathematical_candidates"])
        assignments = ", ".join(f"{key}=?" for key in fields)
        await self._execute_write(
            f"UPDATE resonance_cards SET {assignments} WHERE id=? AND project_id=?",
            (*fields.values(), card_id, project_id),
            missing=f"Resonance card {card_id} not found",
        )
