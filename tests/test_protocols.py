"""Tests for Protocol interfaces in src/protocols.py."""

from src.models import AssembledPrompt, Transcript
from src.protocols import LLMProvider, STTProvider, TTSProvider, VectorStore


class FakeSTT:
    """Minimal STTProvider implementation for testing."""

    def __init__(self) -> None:
        self._listening = False

    def start_listening(self) -> None:
        self._listening = True

    def stop_listening(self) -> Transcript:
        self._listening = False
        return Transcript(text="hello", duration_seconds=1.0, confidence=0.9)

    def is_listening(self) -> bool:
        return self._listening


class FakeLLM:
    """Minimal LLMProvider implementation for testing."""

    def generate(self, prompt: AssembledPrompt) -> str:
        return "response"


class FakeTTS:
    """Minimal TTSProvider implementation for testing."""

    def __init__(self) -> None:
        self._speaking = False
        self._voice = "default"

    def speak(self, text: str) -> None:
        self._speaking = True

    def set_voice(self, voice_id: str) -> None:
        self._voice = voice_id

    def is_speaking(self) -> bool:
        return self._speaking


class FakeVectorStore:
    """Minimal VectorStore implementation for testing."""

    def add_documents(self, texts: list[str], collection: str) -> int:
        return len(texts)

    def query(self, query_text: str, collection: str, top_k: int) -> list[str]:
        return []


class TestProtocolRuntimeChecks:
    """Verify that concrete implementations satisfy runtime_checkable protocols."""

    def test_fake_stt_is_stt_provider(self) -> None:
        assert isinstance(FakeSTT(), STTProvider)

    def test_fake_llm_is_llm_provider(self) -> None:
        assert isinstance(FakeLLM(), LLMProvider)

    def test_fake_tts_is_tts_provider(self) -> None:
        assert isinstance(FakeTTS(), TTSProvider)

    def test_fake_vector_store_is_vector_store(self) -> None:
        assert isinstance(FakeVectorStore(), VectorStore)

    def test_plain_object_is_not_stt_provider(self) -> None:
        assert not isinstance(object(), STTProvider)

    def test_plain_object_is_not_llm_provider(self) -> None:
        assert not isinstance(object(), LLMProvider)

    def test_plain_object_is_not_tts_provider(self) -> None:
        assert not isinstance(object(), TTSProvider)

    def test_plain_object_is_not_vector_store(self) -> None:
        assert not isinstance(object(), VectorStore)
