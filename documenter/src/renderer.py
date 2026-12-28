"""Renderer — generates markdown document from database state.

Annotations are NOT baked into the markdown. They are displayed
by the control panel at view time.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from documenter.src.prompts import PROOF_ROOM_MARKER
from shared.models import Insight, Section
from shared.verification import VerificationRecord, is_valid_attestation_record, statement_digest

if TYPE_CHECKING:
    from shared.config import Config
    from shared.models import Project, StateStoreInterface


class Renderer:
    """Renders the document as markdown from sections in the store."""

    def __init__(self, store: StateStoreInterface, config: Config) -> None:
        self._store = store
        self._config = config

    @staticmethod
    def _filename(section: Section) -> str:
        return f"sec-{quote(section.id, safe='')}.md"

    def _guide(self, project: Project, sections: list[Section]) -> str:
        parts = [f"# {project.name}", f"> {project.goal}", "## Companion Guide"]
        for section in sorted(sections, key=lambda s: s.order_index):
            guide = section.content.partition(PROOF_ROOM_MARKER)[0].strip()
            title, _, body = guide.partition("\n")
            if title.startswith("#") and title.strip("# ").strip() == section.title:
                guide = body.lstrip()
            parts.append(f"## {section.title}")
            if guide:
                parts.append(guide)
            parts.append(f"[Proof Room](appendix/{quote(self._filename(section))})")
        return "\n\n".join(parts) + "\n"

    async def render(self, project: Project) -> str:
        """Render the Companion Guide without annotations or formal proofs."""
        return self._guide(project, await self._store.list_sections(project.id))

    async def _dossier(self, section: Section) -> str:
        proof = section.content.partition(PROOF_ROOM_MARKER)[2].strip()
        parts = [
            f"# Proof Room — {section.title}", "[Companion Guide](../main.md)",
            proof or "No formal proof supplied.", "## Source and verification",
        ]
        source = None
        if section.source_insight_id:
            source = await self._store.get_insight(section.source_insight_id)
        if (isinstance(source, Insight) and source.project_id == section.project_id
                and source.id == section.source_insight_id):
            parts.extend([
                f"Source insight `{source.id}`", source.text,
                f"Current statement_digest `{statement_digest(source.text)}`",
            ])
            if isinstance(source.review_record, dict) and "verification" in source.review_record:
                try:
                    record = VerificationRecord.from_dict(source.review_record["verification"])
                    valid = is_valid_attestation_record(
                        record, insight_id=source.id, statement_text=source.text,
                    )
                except (KeyError, TypeError, ValueError):
                    valid = False
                if valid:
                    parts.append("Verification applies only to the source statement.")
                    parts.append("```json\n" + json.dumps(record.to_dict(), indent=2) + "\n```")
                else:
                    parts.append("Verification is stale or invalid for the current statement.")
            else:
                parts.append("No independent verification supplied.")
        else:
            parts.append("No source insight available for verification.")
        return "\n\n".join(parts) + "\n"

    async def save(self, project: Project, output_dir: Path) -> None:
        """Render and write to output_dir/main.md.

        Also archives to output_dir/archive/ with timestamp if content changed.
        """
        sections = await self._store.list_sections(project.id)
        md = self._guide(project, sections)
        appendix = output_dir / "appendix"
        appendix.mkdir(parents=True, exist_ok=True)
        for section in sections:
            dossier = await self._dossier(section)
            (appendix / self._filename(section)).write_text(dossier, encoding="utf-8")
        main_path = output_dir / "main.md"

        # Check if content changed
        existing_hash = ""
        if main_path.exists():
            existing_hash = hashlib.sha256(
                main_path.read_text(encoding="utf-8").encode()
            ).hexdigest()

        new_hash = hashlib.sha256(md.encode()).hexdigest()

        main_path.write_text(md, encoding="utf-8")

        if new_hash != existing_hash:
            archive_dir = output_dir / "archive"
            archive_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            archive_path = archive_dir / f"document_{ts}.md"
            archive_path.write_text(md, encoding="utf-8")
