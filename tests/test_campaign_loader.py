"""Tests for the CampaignLoader class."""

import os
import tempfile

import pytest

from src.campaign_loader import CampaignLoader
from src.config import AppConfig
from src.models import CampaignLoadResult


# ---------------------------------------------------------------------------
# In-memory VectorStore test double
# ---------------------------------------------------------------------------

class InMemoryVectorStore:
    """Minimal VectorStore implementation backed by a dict for testing."""

    def __init__(self) -> None:
        self.collections: dict[str, list[str]] = {}

    def add_documents(self, texts: list[str], collection: str) -> int:
        self.collections.setdefault(collection, []).extend(texts)
        return len(texts)

    def query(self, query_text: str, collection: str, top_k: int) -> list[str]:
        docs = self.collections.get(collection, [])
        return docs[:top_k]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(chunk_size=20, chunk_overlap=4)


@pytest.fixture
def loader(store: InMemoryVectorStore, config: AppConfig) -> CampaignLoader:
    return CampaignLoader(vector_store=store, config=config, campaign_id="test-campaign")


# ---------------------------------------------------------------------------
# load() – happy path
# ---------------------------------------------------------------------------

class TestLoadHappyPath:
    def test_load_small_file(self, loader: CampaignLoader, store: InMemoryVectorStore, tmp_path):
        doc = tmp_path / "campaign.md"
        doc.write_text("A short campaign document.", encoding="utf-8")

        result = loader.load(str(doc))

        assert result.success is True
        assert result.chunks_indexed >= 1
        assert result.error is None
        assert "test-campaign" in store.collections

    def test_load_reports_chunk_count(self, loader: CampaignLoader, store: InMemoryVectorStore, tmp_path):
        # Create a document large enough to produce multiple chunks (chunk_size=20 words).
        words = " ".join(f"word{i}" for i in range(60))
        doc = tmp_path / "big.md"
        doc.write_text(words, encoding="utf-8")

        result = loader.load(str(doc))

        assert result.success is True
        assert result.chunks_indexed > 1
        assert result.chunks_indexed == len(store.collections["test-campaign"])


# ---------------------------------------------------------------------------
# load() – error paths
# ---------------------------------------------------------------------------

class TestLoadErrors:
    def test_file_not_found(self, loader: CampaignLoader):
        result = loader.load("/nonexistent/path/campaign.md")

        assert result.success is False
        assert result.chunks_indexed == 0
        assert "not found" in result.error.lower()

    def test_path_is_directory(self, loader: CampaignLoader, tmp_path):
        result = loader.load(str(tmp_path))

        assert result.success is False
        assert "not a file" in result.error.lower()

    def test_empty_file(self, loader: CampaignLoader, tmp_path):
        doc = tmp_path / "empty.md"
        doc.write_text("", encoding="utf-8")

        result = loader.load(str(doc))

        assert result.success is False
        assert "empty" in result.error.lower()

    def test_unreadable_file(self, loader: CampaignLoader, tmp_path):
        doc = tmp_path / "binary.md"
        doc.write_bytes(b"\x80\x81\x82\x83" * 100)

        result = loader.load(str(doc))

        # Should either succeed (if decoded) or return an error – not crash.
        assert isinstance(result, CampaignLoadResult)

    def test_vector_store_failure(self, config: AppConfig, tmp_path):
        class FailingStore:
            def add_documents(self, texts, collection):
                raise RuntimeError("connection lost")
            def query(self, query_text, collection, top_k):
                return []

        loader = CampaignLoader(
            vector_store=FailingStore(),
            config=config,
            campaign_id="fail-campaign",
        )
        doc = tmp_path / "ok.md"
        doc.write_text("Some content here.", encoding="utf-8")

        result = loader.load(str(doc))

        assert result.success is False
        assert "store" in result.error.lower() or "connection" in result.error.lower()


# ---------------------------------------------------------------------------
# _chunk_document() – unit tests
# ---------------------------------------------------------------------------

class TestChunkDocument:
    def test_short_text_single_chunk(self):
        text = "Hello world."
        chunks = CampaignLoader._chunk_document(text, chunk_size=50, overlap=5)
        assert len(chunks) == 1
        assert chunks[0] == "Hello world."

    def test_splits_on_paragraph_boundaries(self):
        para1 = " ".join(f"a{i}" for i in range(10))
        para2 = " ".join(f"b{i}" for i in range(10))
        text = f"{para1}\n\n{para2}"

        chunks = CampaignLoader._chunk_document(text, chunk_size=12, overlap=2)

        # Each paragraph is 10 words, chunk_size=12, so they should be separate chunks.
        assert len(chunks) >= 2

    def test_overlap_between_chunks(self):
        words = " ".join(f"w{i}" for i in range(30))
        chunks = CampaignLoader._chunk_document(words, chunk_size=10, overlap=3)

        # Verify overlap: last 3 words of chunk N should appear at start of chunk N+1.
        for i in range(len(chunks) - 1):
            prev_words = chunks[i].split()
            next_words = chunks[i + 1].split()
            tail = prev_words[-3:]
            head = next_words[:3]
            assert tail == head, f"Chunk {i} tail {tail} != chunk {i+1} head {head}"

    def test_no_empty_chunks(self):
        text = "One.\n\n\n\nTwo.\n\nThree."
        chunks = CampaignLoader._chunk_document(text, chunk_size=50, overlap=2)
        for chunk in chunks:
            assert chunk.strip() != ""

    def test_all_content_preserved(self):
        words = [f"w{i}" for i in range(50)]
        text = " ".join(words)
        chunks = CampaignLoader._chunk_document(text, chunk_size=10, overlap=2)

        # Every original word should appear in at least one chunk.
        all_chunk_words = set()
        for chunk in chunks:
            all_chunk_words.update(chunk.split())
        for w in words:
            assert w in all_chunk_words, f"Word {w} missing from chunks"
