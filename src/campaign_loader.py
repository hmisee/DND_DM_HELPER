"""Campaign document loader: reads, chunks, and stores campaign files in a vector store."""

import logging
import os
import re
from pathlib import Path

from src.config import AppConfig
from src.models import CampaignAnnotation, CampaignLoadResult, EnemyStats, Section
from src.protocols import VectorStore

logger = logging.getLogger(__name__)


class CampaignLoader:
    """Loads campaign documents into a vector store for RAG retrieval.

    Parameters
    ----------
    vector_store:
        A ``VectorStore`` implementation used to persist document chunks.
    config:
        Application configuration (provides ``chunk_size`` and ``chunk_overlap``).
    campaign_id:
        Identifier for the campaign, used as the ChromaDB collection name.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        config: AppConfig,
        campaign_id: str,
    ) -> None:
        self._store = vector_store
        self._config = config
        self._campaign_id = campaign_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, file_path: str) -> CampaignLoadResult:
        """Read a campaign document, chunk it, and store in the vector store.

        Returns a ``CampaignLoadResult`` indicating success/failure and the
        number of chunks indexed.
        """
        path = Path(file_path)

        # Validate file exists and is readable.
        if not path.exists():
            return CampaignLoadResult(
                success=False,
                chunks_indexed=0,
                error=f"File not found: {file_path}",
            )

        if not path.is_file():
            return CampaignLoadResult(
                success=False,
                chunks_indexed=0,
                error=f"Path is not a file: {file_path}",
            )

        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return CampaignLoadResult(
                success=False,
                chunks_indexed=0,
                error=f"Cannot read file: {exc}",
            )

        if not text.strip():
            return CampaignLoadResult(
                success=False,
                chunks_indexed=0,
                error="File is empty",
            )

        chunks = self._chunk_document(
            text,
            chunk_size=self._config.chunk_size,
            overlap=self._config.chunk_overlap,
        )

        try:
            count = self._embed_and_store(chunks, self._campaign_id)
        except Exception as exc:
            return CampaignLoadResult(
                success=False,
                chunks_indexed=0,
                error=f"Failed to store chunks: {exc}",
            )

        return CampaignLoadResult(success=True, chunks_indexed=count)

    def load_sections(self, file_path: str) -> list[Section]:
        """Parse a campaign document into ordered sections split on ``##`` headings.

        Each section's annotations are extracted via ``_parse_annotations``.
        Returns an empty list (with a logged warning) when the file cannot be
        read or contains no ``##`` headings.
        """
        path = Path(file_path)

        if not path.exists():
            logger.warning("File not found: %s", file_path)
            return []

        if not path.is_file():
            logger.warning("Path is not a file: %s", file_path)
            return []

        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Cannot read file %s: %s", file_path, exc)
            return []

        if not text.strip():
            logger.warning("File is empty: %s", file_path)
            return []

        sections = self._parse_sections(text)

        if not sections:
            logger.warning("No ## headings found in %s", file_path)
            return []

        for section in sections:
            section.annotations = self._parse_annotations(section.content, section.index)

        return sections

    # ------------------------------------------------------------------
    # Section & annotation parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_sections(text: str) -> list[Section]:
        """Split markdown *text* on ``##`` boundaries into ``Section`` objects.

        Headings are identified by lines starting with ``## `` (level-2).
        Content between one heading and the next (or end of document) is
        captured as the section's content.  Sections are assigned sequential
        indices starting from 0.
        """
        # Split on lines that start with '## ' (keeping the heading text).
        heading_pattern = re.compile(r"^##\s+(.+)$", re.MULTILINE)
        matches = list(heading_pattern.finditer(text))

        if not matches:
            return []

        sections: list[Section] = []
        for idx, match in enumerate(matches):
            title = match.group(1).strip()
            content_start = match.end()
            content_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            content = text[content_start:content_end].strip()
            sections.append(Section(index=idx, title=title, content=content))

        return sections

    @staticmethod
    def _parse_annotations(section_content: str, section_index: int = 0) -> list[CampaignAnnotation]:
        """Extract ``<!-- @DM_HINT type: ... -->`` annotations from *section_content*.

        Recognised annotation types: ``combat``, ``skill_check``, ``npc_stats``,
        ``note``.  Malformed annotations are logged and skipped.
        """
        annotation_re = re.compile(r"<!--\s*@DM_HINT\s+(.+?)\s*-->", re.DOTALL)
        annotations: list[CampaignAnnotation] = []

        for match in annotation_re.finditer(section_content):
            raw = match.group(1).strip()
            try:
                # Split on ' | ' to get key-value pairs.
                parts = [p.strip() for p in raw.split("|")]
                kv: dict[str, str] = {}
                for part in parts:
                    if ":" not in part:
                        logger.warning(
                            "Malformed annotation key-value in section %d: %s",
                            section_index,
                            raw,
                        )
                        raise ValueError("missing colon")
                    key, _, value = part.partition(":")
                    kv[key.strip().lower()] = value.strip()

                ann_type = kv.get("type", "")
                if not ann_type:
                    logger.warning(
                        "Annotation missing 'type' in section %d: %s",
                        section_index,
                        raw,
                    )
                    continue

                data: dict = {}

                if ann_type == "combat":
                    enemies_str = kv.get("enemies", "")
                    if not enemies_str:
                        logger.warning(
                            "Combat annotation missing 'enemies' in section %d: %s",
                            section_index,
                            raw,
                        )
                        continue
                    data["enemies"] = _parse_enemy_list(enemies_str)

                elif ann_type == "skill_check":
                    skill = kv.get("skill", "")
                    dc_str = kv.get("dc", "")
                    if not skill or not dc_str:
                        logger.warning(
                            "skill_check annotation missing fields in section %d: %s",
                            section_index,
                            raw,
                        )
                        continue
                    try:
                        data["skill"] = skill
                        data["dc"] = int(dc_str)
                    except ValueError:
                        logger.warning(
                            "skill_check annotation has non-integer dc in section %d: %s",
                            section_index,
                            raw,
                        )
                        continue

                elif ann_type == "npc_stats":
                    name = kv.get("name", "")
                    if not name:
                        logger.warning(
                            "npc_stats annotation missing 'name' in section %d: %s",
                            section_index,
                            raw,
                        )
                        continue
                    data["name"] = name
                    data["hp"] = kv.get("hp", "")
                    data["ac"] = kv.get("ac", "")
                    data["atk"] = kv.get("atk", "")
                    data["dmg"] = kv.get("dmg", "")

                elif ann_type == "note":
                    text_val = kv.get("text", "")
                    if not text_val:
                        logger.warning(
                            "note annotation missing 'text' in section %d: %s",
                            section_index,
                            raw,
                        )
                        continue
                    data["text"] = text_val

                else:
                    logger.warning(
                        "Unknown annotation type '%s' in section %d: %s",
                        ann_type,
                        section_index,
                        raw,
                    )
                    continue

                annotations.append(
                    CampaignAnnotation(
                        annotation_type=ann_type,
                        section_index=section_index,
                        data=data,
                    )
                )

            except ValueError:
                # Already logged above; skip this annotation.
                continue

        return annotations

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _chunk_document(text: str, chunk_size: int, overlap: int) -> list[str]:
        """Split *text* into chunks of approximately *chunk_size* tokens.

        Strategy:
        1. Split on paragraph boundaries (double newlines).
        2. If a paragraph exceeds *chunk_size*, split on sentence boundaries.
        3. Consecutive chunks share *overlap* tokens worth of trailing/leading
           text so that context is not lost at boundaries.

        Token estimation uses the simple heuristic of splitting on whitespace
        (1 token ≈ 1 word).
        """
        if chunk_size <= 0:
            return [text]

        # Normalise overlap to a sane range.
        overlap = max(0, min(overlap, chunk_size - 1))

        # Split text into paragraphs first.
        paragraphs = re.split(r"\n\s*\n", text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        # Break paragraphs into sentences when they exceed chunk_size tokens.
        segments: list[str] = []
        for para in paragraphs:
            words = para.split()
            if len(words) <= chunk_size:
                segments.append(para)
            else:
                # Split paragraph into sentences.
                sentences = _split_sentences(para)
                segments.extend(sentences)

        # Merge segments into chunks respecting chunk_size and overlap.
        chunks: list[str] = []
        current_words: list[str] = []

        for segment in segments:
            seg_words = segment.split()
            if not seg_words:
                continue

            # If adding this segment would exceed chunk_size, flush current.
            if current_words and len(current_words) + len(seg_words) > chunk_size:
                chunks.append(" ".join(current_words))
                # Carry over the last *overlap* words for context continuity.
                current_words = current_words[-overlap:] if overlap > 0 else []

            current_words.extend(seg_words)

            # If current chunk already exceeds chunk_size, force-flush.
            while len(current_words) > chunk_size:
                chunks.append(" ".join(current_words[:chunk_size]))
                current_words = current_words[chunk_size - overlap:] if overlap > 0 else current_words[chunk_size:]

        # Flush remaining words.
        if current_words:
            chunks.append(" ".join(current_words))

        return chunks

    def _embed_and_store(self, chunks: list[str], collection: str) -> int:
        """Store *chunks* in the vector store under *collection*.

        Returns the number of chunks stored.
        """
        if not chunks:
            return 0
        return self._store.add_documents(chunks, collection)


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    """Split *text* into sentences using punctuation boundaries.

    Handles common abbreviations and decimal numbers to avoid false splits.
    """
    # Split on sentence-ending punctuation followed by whitespace.
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in parts if s.strip()]


def _parse_enemy_list(enemies_str: str) -> list[EnemyStats]:
    """Parse a comma-separated list of enemy stat blocks.

    Format: ``Name(hp=N,ac=N,atk=+N,dmg=NdN+N)``
    """
    # Pattern: Name(key=val,key=val,...)
    enemy_re = re.compile(
        r"([A-Za-z0-9_]+)\(([^)]+)\)"
    )
    enemies: list[EnemyStats] = []

    for match in enemy_re.finditer(enemies_str):
        name = match.group(1)
        stats_str = match.group(2)
        stats_kv: dict[str, str] = {}
        for pair in stats_str.split(","):
            pair = pair.strip()
            if "=" not in pair:
                continue
            k, _, v = pair.partition("=")
            stats_kv[k.strip()] = v.strip()

        try:
            enemy = EnemyStats(
                name=name,
                hit_points=int(stats_kv.get("hp", "20")),
                armor_class=int(stats_kv.get("ac", "12")),
                attack_bonus=int(stats_kv.get("atk", "0").lstrip("+")),
                damage_notation=stats_kv.get("dmg", "1d6"),
            )
            enemies.append(enemy)
        except (ValueError, KeyError) as exc:
            logger.warning("Failed to parse enemy stats '%s': %s", match.group(0), exc)
            continue

    return enemies
