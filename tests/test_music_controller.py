"""Unit tests for the MusicController."""

import time
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
import requests

from src.config import AppConfig
from src.music_controller import (
    MusicController,
    _SPOTIFY_PAUSE_URL,
    _SPOTIFY_PLAY_URL,
    _SPOTIFY_SEARCH_URL,
)
from src.spotify_client import SpotifyClient


@pytest.fixture
def mock_spotify() -> MagicMock:
    """Return a mock SpotifyClient that is authenticated with a token."""
    client = MagicMock(spec=SpotifyClient)
    client.is_authenticated.return_value = True
    client.access_token = "test-token-123"
    return client


@pytest.fixture
def controller(mock_spotify: MagicMock) -> MusicController:
    return MusicController(mock_spotify)


def _mock_search_response(uri: str = "spotify:playlist:abc123") -> MagicMock:
    """Build a mock response for a successful playlist search."""
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "playlists": {
            "items": [{"uri": uri}],
        }
    }
    resp.raise_for_status = MagicMock()
    return resp


def _mock_empty_search_response() -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"playlists": {"items": []}}
    resp.raise_for_status = MagicMock()
    return resp


def _mock_play_response(status: int = 204) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.raise_for_status = MagicMock()
    return resp


class TestSetMood:
    """Test set_mood behaviour."""

    @patch("src.music_controller.requests.put")
    @patch("src.music_controller.requests.get")
    def test_set_mood_changes_playlist(
        self,
        mock_get: MagicMock,
        mock_put: MagicMock,
        controller: MusicController,
    ) -> None:
        mock_get.return_value = _mock_search_response()
        mock_put.return_value = _mock_play_response()

        controller.set_mood("combat")

        mock_get.assert_called_once()
        mock_put.assert_called_once()
        assert controller._current_mood == "combat"

    @patch("src.music_controller.requests.put")
    @patch("src.music_controller.requests.get")
    def test_set_mood_idempotent_same_mood(
        self,
        mock_get: MagicMock,
        mock_put: MagicMock,
        controller: MusicController,
    ) -> None:
        """Calling set_mood twice with the same tag should only trigger one search."""
        mock_get.return_value = _mock_search_response()
        mock_put.return_value = _mock_play_response()

        controller.set_mood("tavern")
        controller.set_mood("tavern")

        # Only one search + one play call
        assert mock_get.call_count == 1
        assert mock_put.call_count == 1

    @patch("src.music_controller.requests.put")
    @patch("src.music_controller.requests.get")
    def test_set_mood_different_mood_triggers_new_search(
        self,
        mock_get: MagicMock,
        mock_put: MagicMock,
        controller: MusicController,
    ) -> None:
        mock_get.return_value = _mock_search_response()
        mock_put.return_value = _mock_play_response()

        controller.set_mood("combat")
        controller.set_mood("tavern")

        assert mock_get.call_count == 2
        assert mock_put.call_count == 2
        assert controller._current_mood == "tavern"

    def test_set_mood_skips_when_not_authenticated(
        self,
        controller: MusicController,
        mock_spotify: MagicMock,
    ) -> None:
        mock_spotify.is_authenticated.return_value = False

        controller.set_mood("combat")

        assert controller._current_mood is None

    @patch("src.music_controller.requests.get")
    def test_set_mood_no_playlist_found(
        self,
        mock_get: MagicMock,
        controller: MusicController,
    ) -> None:
        mock_get.return_value = _mock_empty_search_response()

        controller.set_mood("combat")

        # Mood should NOT be updated when no playlist is found
        assert controller._current_mood is None

    @patch("src.music_controller.requests.put")
    @patch("src.music_controller.requests.get")
    def test_set_mood_no_active_device(
        self,
        mock_get: MagicMock,
        mock_put: MagicMock,
        controller: MusicController,
    ) -> None:
        mock_get.return_value = _mock_search_response()
        not_found = MagicMock()
        not_found.status_code = 404
        not_found.raise_for_status = MagicMock()
        mock_put.return_value = not_found

        controller.set_mood("combat")

        # Mood should NOT be updated when no device is available
        assert controller._current_mood is None


class TestSearchPlaylist:
    """Test _search_playlist query construction."""

    @patch("src.music_controller.requests.get")
    def test_search_query_contains_mood_and_keywords(
        self,
        mock_get: MagicMock,
        controller: MusicController,
    ) -> None:
        mock_get.return_value = _mock_search_response()

        controller._search_playlist("combat")

        call_kwargs = mock_get.call_args
        params = call_kwargs.kwargs.get("params") or call_kwargs[1].get("params")
        query = params["q"]
        assert "combat" in query
        assert "D&D" in query or "RPG" in query

    @patch("src.music_controller.requests.get")
    def test_search_query_contains_genre_keywords(
        self,
        mock_get: MagicMock,
        controller: MusicController,
    ) -> None:
        mock_get.return_value = _mock_search_response()

        controller._search_playlist("mystery")

        call_kwargs = mock_get.call_args
        params = call_kwargs.kwargs.get("params") or call_kwargs[1].get("params")
        query = params["q"]
        assert "mystery" in query
        assert "fantasy" in query
        assert "ambient" in query
        assert "medieval" in query
        assert "RPG" in query
        assert "soundtrack" in query

    @patch("src.music_controller.requests.get")
    def test_search_returns_none_when_no_results(
        self,
        mock_get: MagicMock,
        controller: MusicController,
    ) -> None:
        mock_get.return_value = _mock_empty_search_response()

        result = controller._search_playlist("combat")

        assert result is None

    def test_search_returns_none_when_not_authenticated(
        self,
        controller: MusicController,
        mock_spotify: MagicMock,
    ) -> None:
        mock_spotify.access_token = None

        result = controller._search_playlist("combat")

        assert result is None

    @patch("src.music_controller.requests.get")
    def test_search_returns_playlist_uri(
        self,
        mock_get: MagicMock,
        controller: MusicController,
    ) -> None:
        mock_get.return_value = _mock_search_response("spotify:playlist:xyz789")

        result = controller._search_playlist("tavern")

        assert result == "spotify:playlist:xyz789"


class TestStop:
    """Test stop playback."""

    @patch("src.music_controller.requests.put")
    def test_stop_halts_playback(
        self,
        mock_put: MagicMock,
        controller: MusicController,
    ) -> None:
        controller._current_mood = "combat"
        mock_put.return_value = _mock_play_response(204)

        controller.stop()

        mock_put.assert_called_once()
        assert controller._current_mood is None

    @patch("src.music_controller.requests.put")
    def test_stop_calls_pause_endpoint(
        self,
        mock_put: MagicMock,
        controller: MusicController,
    ) -> None:
        mock_put.return_value = _mock_play_response(204)

        controller.stop()

        call_args = mock_put.call_args
        assert _SPOTIFY_PAUSE_URL in call_args[0] or call_args.kwargs.get("url") == _SPOTIFY_PAUSE_URL or call_args[0][0] == _SPOTIFY_PAUSE_URL

    def test_stop_skips_when_not_authenticated(
        self,
        controller: MusicController,
        mock_spotify: MagicMock,
    ) -> None:
        mock_spotify.is_authenticated.return_value = False

        controller.stop()  # Should not raise

    @patch("src.music_controller.requests.put")
    def test_stop_handles_no_active_device(
        self,
        mock_put: MagicMock,
        controller: MusicController,
    ) -> None:
        controller._current_mood = "combat"
        not_found = MagicMock()
        not_found.status_code = 404
        not_found.raise_for_status = MagicMock()
        mock_put.return_value = not_found

        controller.stop()

        # Mood should remain since stop didn't succeed
        assert controller._current_mood == "combat"
