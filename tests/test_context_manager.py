"""Tests for the ContextManager class."""

import json

import pytest

from src.config import AppConfig
from src.context_manager import ContextManager, SYSTEM_PROMPT, _estimate_tokens
from src.errors import VectorStoreError
from src.models import AssembledPrompt, MoodTag, NarrativeResponse, Transcript


# ---------------------------------------------------------------------------
# In-memory VectorStore test double
# ---------------------------------------------------------------------------

class InMemoryVectorStore:
    """Minimal VectorStore backed by a dict for testing."""

    def __init__(self, docs: dict[str, list[str]] | None = None) -> None:
        self.collections: dict[str, list[str]] = docs or {}

    def add_documents(self, texts: list[str], collection: str) -> int:
        self.collections.setdefault(collection, []).extend(texts)
        return len(texts)

    def query(self, query_text: str, collection: str, top_k: int) -> list[str]:
        docs = self.collections.get(collection, [])
        return docs[:top_k]


class FailingVectorStore:
    """VectorStore that always raises on query."""

    def add_documents(self, texts: list[str], collection: str) -> int:
        return 0

    def query(self, query_text: str, collection: str, top_k: int) -> list[str]:
        raise RuntimeError("connection lost")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store() -> InMemoryVectorStore:
    return InMemoryVectorStore({"test-campaign": [
        "The village of Barovia is shrouded in mist.",
        "Castle Ravenloft looms on the hilltop.",
        "Strahd is the lord of Barovia.",
        "The Vistani travel freely through the mists.",
        "The church in the village is in disrepair.",
    ]})


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(
        top_k_chunks=3,
        token_limit=4096,
        summary_token_budget=1024,
    )


@pytest.fixture
def cm(store: InMemoryVectorStore, config: AppConfig) -> ContextManager:
    return ContextManager(vector_store=store, config=config, campaign_id="test-campaign")


def _transcript(text: str = "I search the room for traps") -> Transcript:
    return Transcript(text=text, duration_seconds=2.0, confidence=0.95)


# ---------------------------------------------------------------------------
# _retrieve_chunks
# ---------------------------------------------------------------------------

class TestRetrieveChunks:
    def test_returns_up_to_top_k(self, cm: ContextManager):
        chunks = cm._retrieve_chunks("village", top_k=3)
        assert len(chunks) == 3

    def test_returns_fewer_when_collection_small(self):
        store = InMemoryVectorStore({"tiny": ["one chunk"]})
        config = AppConfig(top_k_chunks=5)
        cm = ContextManager(vector_store=store, config=config, campaign_id="tiny")
        chunks = cm._retrieve_chunks("query", top_k=5)
        assert len(chunks) == 1

    def test_raises_vector_store_error_on_failure(self):
        config = AppConfig()
        cm = ContextManager(vector_store=FailingVectorStore(), config=config, campaign_id="x")
        with pytest.raises(VectorStoreError):
            cm._retrieve_chunks("query", top_k=3)


# ---------------------------------------------------------------------------
# _truncate_summary
# ---------------------------------------------------------------------------

class TestTruncateSummary:
    def test_empty_summary_returns_empty(self, cm: ContextManager):
        assert cm._truncate_summary(100) == ""

    def test_short_summary_unchanged(self, cm: ContextManager):
        cm._summary = "A short summary."
        result = cm._truncate_summary(1024)
        assert result == "A short summary."

    def test_long_summary_truncated(self, cm: ContextManager):
        cm._summary = "word " * 2000  # ~10000 chars
        result = cm._truncate_summary(10)  # 10 tokens ≈ 40 chars
        assert len(result) <= 40


# ---------------------------------------------------------------------------
# build_prompt
# ---------------------------------------------------------------------------

class TestBuildPrompt:
    def test_returns_assembled_prompt(self, cm: ContextManager):
        prompt = cm.build_prompt(_transcript())
        assert isinstance(prompt, AssembledPrompt)
        assert prompt.system_prompt == SYSTEM_PROMPT
        assert prompt.player_transcript == "I search the room for traps"

    def test_includes_retrieved_chunks(self, cm: ContextManager):
        prompt = cm.build_prompt(_transcript())
        assert len(prompt.retrieved_chunks) == 3

    def test_includes_summary(self, cm: ContextManager):
        cm._summary = "Previously the party entered the tavern."
        prompt = cm.build_prompt(_transcript())
        assert "tavern" in prompt.session_summary

    def test_graceful_degradation_on_store_failure(self):
        config = AppConfig(top_k_chunks=3)
        cm = ContextManager(
            vector_store=FailingVectorStore(), config=config, campaign_id="x"
        )
        prompt = cm.build_prompt(_transcript())
        assert prompt.retrieved_chunks == []
        assert prompt.player_transcript == "I search the room for traps"


# ---------------------------------------------------------------------------
# update_summary
# ---------------------------------------------------------------------------

class TestUpdateSummary:
    def test_summary_contains_player_input(self, cm: ContextManager):
        t = _transcript("I open the chest")
        r = NarrativeResponse(narrative_text="The chest creaks open.")
        cm.update_summary(t, r)
        assert "I open the chest" in cm.summary

    def test_summary_contains_dm_response(self, cm: ContextManager):
        t = _transcript("I open the chest")
        r = NarrativeResponse(narrative_text="The chest creaks open.")
        cm.update_summary(t, r)
        assert "The chest creaks open" in cm.summary

    def test_multiple_exchanges_accumulated(self, cm: ContextManager):
        for i in range(3):
            t = _transcript(f"Action {i}")
            r = NarrativeResponse(narrative_text=f"Response {i}")
            cm.update_summary(t, r)
        assert len(cm.exchanges) == 3

    def test_summary_respects_token_budget(self):
        config = AppConfig(summary_token_budget=10)  # very small budget
        store = InMemoryVectorStore()
        cm = ContextManager(vector_store=store, config=config, campaign_id="c")
        for i in range(20):
            t = _transcript(f"Long player action number {i} with extra words")
            r = NarrativeResponse(narrative_text=f"Long DM response number {i} with extra words")
            cm.update_summary(t, r)
        # Summary should be bounded by the token budget
        assert _estimate_tokens(cm.summary) <= config.summary_token_budget + 50  # small margin for last exchange


# ---------------------------------------------------------------------------
# save_session / load_session
# ---------------------------------------------------------------------------

class TestSessionPersistence:
    def test_save_and_load_round_trip(self, cm: ContextManager, tmp_path):
        cm._config.session_dir = str(tmp_path)
        t = _transcript("I search for traps")
        r = NarrativeResponse(narrative_text="You find a tripwire.", mood_tag=MoodTag.MYSTERY)
        cm.update_summary(t, r)

        cm.save_session("session-001")
        # Create a fresh ContextManager and load.
        cm2 = ContextManager(
            vector_store=InMemoryVectorStore(),
            config=AppConfig(session_dir=str(tmp_path)),
            campaign_id="other",
        )
        cm2.load_session("session-001")

        assert cm2.summary == cm.summary
        assert len(cm2.exchanges) == 1
        assert cm2.exchanges[0]["player_input"] == "I search for traps"

    def test_save_creates_json_file(self, cm: ContextManager, tmp_path):
        cm._config.session_dir = str(tmp_path)
        cm.save_session("sess-42")
        path = tmp_path / "sess-42.json"
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["session_id"] == "sess-42"
        assert data["campaign_id"] == "test-campaign"

    def test_load_nonexistent_raises(self, cm: ContextManager, tmp_path):
        cm._config.session_dir = str(tmp_path)
        with pytest.raises(FileNotFoundError):
            cm.load_session("does-not-exist")

    def test_session_json_has_required_fields(self, cm: ContextManager, tmp_path):
        cm._config.session_dir = str(tmp_path)
        t = _transcript("Hello")
        r = NarrativeResponse(narrative_text="Greetings.")
        cm.update_summary(t, r)
        cm.save_session("fields-test")

        data = json.loads((tmp_path / "fields-test.json").read_text())
        assert "session_id" in data
        assert "campaign_id" in data
        assert "summary" in data
        assert "exchanges" in data
        assert "created_at" in data
        assert "updated_at" in data


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

class TestEstimateTokens:
    def test_empty_string(self):
        assert _estimate_tokens("") == 1  # minimum 1

    def test_short_string(self):
        # "hello" = 5 chars → 5//4 = 1
        assert _estimate_tokens("hello") == 1

    def test_longer_string(self):
        # 100 chars → 25 tokens
        assert _estimate_tokens("a" * 100) == 25
