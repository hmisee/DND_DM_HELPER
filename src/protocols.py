"""Protocol interfaces for swappable subsystem implementations.

Each major subsystem exposes a runtime-checkable Protocol so concrete
implementations can be swapped for test doubles without inheritance.
"""

from typing import Protocol, runtime_checkable

from src.models import AssembledPrompt, Transcript


@runtime_checkable
class STTProvider(Protocol):
    """Speech-to-text provider interface."""

    def start_listening(self) -> None: ...
    def stop_listening(self) -> Transcript: ...
    def is_listening(self) -> bool: ...


@runtime_checkable
class LLMProvider(Protocol):
    """Large language model provider interface."""

    def generate(self, prompt: AssembledPrompt) -> str: ...


@runtime_checkable
class TTSProvider(Protocol):
    """Text-to-speech provider interface."""

    def speak(self, text: str) -> None: ...
    def set_voice(self, voice_id: str) -> None: ...
    def is_speaking(self) -> bool: ...


@runtime_checkable
class VectorStore(Protocol):
    """Vector database interface for document storage and retrieval."""

    def add_documents(self, texts: list[str], collection: str) -> int: ...
    def query(self, query_text: str, collection: str, top_k: int) -> list[str]: ...
