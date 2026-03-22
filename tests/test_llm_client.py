"""Unit tests for the LLM Client."""

from unittest.mock import patch, MagicMock

import pytest
import requests

from src.config import AppConfig
from src.context_manager import SYSTEM_PROMPT
from src.errors import LLMConnectionError
from src.llm_client import LLMClient
from src.models import AssembledPrompt
from src.protocols import LLMProvider


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(ollama_url="http://localhost:11434", ollama_model="llama3")


@pytest.fixture
def client(config: AppConfig) -> LLMClient:
    return LLMClient(config)


@pytest.fixture
def sample_prompt() -> AssembledPrompt:
    return AssembledPrompt(
        system_prompt=SYSTEM_PROMPT,
        session_summary="The party entered the dungeon.",
        retrieved_chunks=["A dark corridor stretches ahead."],
        player_transcript="I search for traps.",
    )


class TestLLMClientProtocol:
    """Verify LLMClient satisfies the LLMProvider protocol."""

    def test_implements_llm_provider(self, client: LLMClient) -> None:
        assert isinstance(client, LLMProvider)


class TestBuildSystemPrompt:
    """Test _build_system_prompt returns structured format instructions."""

    def test_contains_narrative_marker(self, client: LLMClient) -> None:
        prompt = client._build_system_prompt()
        assert "[NARRATIVE]" in prompt

    def test_contains_npc_marker(self, client: LLMClient) -> None:
        prompt = client._build_system_prompt()
        assert "[NPC:" in prompt

    def test_contains_mood_marker(self, client: LLMClient) -> None:
        prompt = client._build_system_prompt()
        assert "[MOOD:" in prompt

    def test_contains_roll_marker(self, client: LLMClient) -> None:
        prompt = client._build_system_prompt()
        assert "[ROLL:" in prompt

    def test_contains_combat_start_marker(self, client: LLMClient) -> None:
        prompt = client._build_system_prompt()
        assert "[COMBAT_START:" in prompt

    def test_contains_combat_end_marker(self, client: LLMClient) -> None:
        prompt = client._build_system_prompt()
        assert "[COMBAT_END]" in prompt

    def test_returns_system_prompt_constant(self, client: LLMClient) -> None:
        assert client._build_system_prompt() == SYSTEM_PROMPT


class TestGenerate:
    """Test generate() HTTP interaction with Ollama."""

    @patch("src.llm_client.requests.post")
    def test_successful_response(
        self,
        mock_post: MagicMock,
        client: LLMClient,
        sample_prompt: AssembledPrompt,
    ) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "response": "[NARRATIVE]\nThe floor creaks beneath your feet."
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = client.generate(sample_prompt)

        assert result == "[NARRATIVE]\nThe floor creaks beneath your feet."
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
        assert payload["model"] == "llama3"
        assert payload["stream"] is False
        assert payload["system"] == SYSTEM_PROMPT

    @patch("src.llm_client.requests.post")
    def test_connection_error_raises_llm_connection_error(
        self,
        mock_post: MagicMock,
        client: LLMClient,
        sample_prompt: AssembledPrompt,
    ) -> None:
        mock_post.side_effect = requests.ConnectionError("Connection refused")

        with pytest.raises(LLMConnectionError) as exc_info:
            client.generate(sample_prompt)

        assert "http://localhost:11434" in str(exc_info.value)
        assert exc_info.value.url == "http://localhost:11434"

    @patch("src.llm_client.requests.post")
    def test_http_error_raises_llm_connection_error(
        self,
        mock_post: MagicMock,
        client: LLMClient,
        sample_prompt: AssembledPrompt,
    ) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = requests.HTTPError("500 Server Error")
        mock_post.return_value = mock_response

        with pytest.raises(LLMConnectionError):
            client.generate(sample_prompt)

    @patch("src.llm_client.requests.post")
    def test_empty_response_field(
        self,
        mock_post: MagicMock,
        client: LLMClient,
        sample_prompt: AssembledPrompt,
    ) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {}
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = client.generate(sample_prompt)
        assert result == ""
