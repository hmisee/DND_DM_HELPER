"""Tests for the custom exception hierarchy."""

import pytest

from src.errors import (
    AudioInputError,
    CampaignNotFoundError,
    CombatError,
    DiceNotationError,
    DMAIError,
    LLMConnectionError,
    SpotifyAuthError,
    VectorStoreError,
)


class TestErrorHierarchy:
    """All custom errors inherit from DMAIError."""

    @pytest.mark.parametrize(
        "error_cls",
        [
            AudioInputError,
            VectorStoreError,
            LLMConnectionError,
            CampaignNotFoundError,
            SpotifyAuthError,
            CombatError,
            DiceNotationError,
        ],
    )
    def test_subclass_of_dmai_error(self, error_cls):
        assert issubclass(error_cls, DMAIError)

    def test_dmai_error_is_exception(self):
        assert issubclass(DMAIError, Exception)

    def test_catch_all_via_base(self):
        """All specific errors can be caught with a single DMAIError handler."""
        with pytest.raises(DMAIError):
            raise AudioInputError("no mic")

        with pytest.raises(DMAIError):
            raise LLMConnectionError("http://localhost:11434")

        with pytest.raises(DMAIError):
            raise DiceNotationError("bad")


class TestLLMConnectionError:
    def test_stores_url(self):
        err = LLMConnectionError("http://localhost:11434")
        assert err.url == "http://localhost:11434"

    def test_message_contains_url(self):
        err = LLMConnectionError("http://example.com:1234")
        assert "http://example.com:1234" in str(err)
        assert "Cannot reach Ollama" in str(err)


class TestDiceNotationError:
    def test_stores_notation(self):
        err = DiceNotationError("99d99+99")
        assert err.notation == "99d99+99"

    def test_message_contains_notation(self):
        err = DiceNotationError("abc")
        assert "abc" in str(err)
        assert "Invalid dice notation" in str(err)


class TestSimpleErrors:
    """Errors without custom __init__ accept a message string."""

    def test_audio_input_error(self):
        err = AudioInputError("Microphone not found")
        assert str(err) == "Microphone not found"

    def test_vector_store_error(self):
        err = VectorStoreError("ChromaDB unreachable")
        assert str(err) == "ChromaDB unreachable"

    def test_campaign_not_found_error(self):
        err = CampaignNotFoundError("curse-of-strahd")
        assert str(err) == "curse-of-strahd"

    def test_spotify_auth_error(self):
        err = SpotifyAuthError("OAuth denied")
        assert str(err) == "OAuth denied"

    def test_combat_error(self):
        err = CombatError("Invalid target: Ghost")
        assert str(err) == "Invalid target: Ghost"
