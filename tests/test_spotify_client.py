"""Unit tests for the Spotify Client."""

import time
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.config import AppConfig
from src.spotify_client import SpotifyClient, _TOKEN_URL


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(
        spotify_client_id="test-client-id",
        spotify_client_secret="test-client-secret",
        spotify_redirect_uri="http://localhost:8888/callback",
    )


@pytest.fixture
def client(config: AppConfig) -> SpotifyClient:
    return SpotifyClient(config)


class TestAuthenticate:
    """Test the OAuth authentication flow."""

    @patch("src.spotify_client.SpotifyClient._exchange_code")
    @patch("src.spotify_client.SpotifyClient._get_auth_code")
    def test_successful_auth(
        self,
        mock_get_code: MagicMock,
        mock_exchange: MagicMock,
        client: SpotifyClient,
    ) -> None:
        mock_get_code.return_value = "test-auth-code"
        mock_exchange.return_value = True

        result = client.authenticate()

        assert result is True
        mock_get_code.assert_called_once()
        mock_exchange.assert_called_once_with("test-auth-code")

    @patch("src.spotify_client.SpotifyClient._get_auth_code")
    def test_auth_returns_false_when_no_code(
        self,
        mock_get_code: MagicMock,
        client: SpotifyClient,
    ) -> None:
        mock_get_code.return_value = None

        result = client.authenticate()

        assert result is False

    @patch("src.spotify_client.SpotifyClient._get_auth_code")
    def test_auth_returns_false_on_exception(
        self,
        mock_get_code: MagicMock,
        client: SpotifyClient,
    ) -> None:
        mock_get_code.side_effect = RuntimeError("network error")

        result = client.authenticate()

        assert result is False


class TestExchangeCode:
    """Test token exchange via the token endpoint."""

    @patch("src.spotify_client.requests.post")
    def test_successful_token_exchange(
        self,
        mock_post: MagicMock,
        client: SpotifyClient,
    ) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "access_token": "access-123",
            "refresh_token": "refresh-456",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = client._exchange_code("auth-code-789")

        assert result is True
        assert client._access_token == "access-123"
        assert client._refresh_token_value == "refresh-456"
        assert client._expires_at > time.time()

    @patch("src.spotify_client.requests.post")
    def test_token_exchange_http_error(
        self,
        mock_post: MagicMock,
        client: SpotifyClient,
    ) -> None:
        mock_post.side_effect = requests.HTTPError("400 Bad Request")

        result = client._exchange_code("bad-code")

        assert result is False
        assert client._access_token is None

    @patch("src.spotify_client.requests.post")
    def test_token_exchange_missing_access_token(
        self,
        mock_post: MagicMock,
        client: SpotifyClient,
    ) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {"refresh_token": "refresh-456"}
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = client._exchange_code("auth-code")

        assert result is False


class TestRefreshToken:
    """Test automatic token refresh."""

    @patch("src.spotify_client.requests.post")
    def test_successful_refresh(
        self,
        mock_post: MagicMock,
        client: SpotifyClient,
    ) -> None:
        client._refresh_token_value = "refresh-456"
        client._access_token = "old-access"

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "access_token": "new-access-789",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = client.refresh_token()

        assert result is True
        assert client._access_token == "new-access-789"
        assert client._expires_at > time.time()

    @patch("src.spotify_client.requests.post")
    def test_refresh_updates_refresh_token_if_provided(
        self,
        mock_post: MagicMock,
        client: SpotifyClient,
    ) -> None:
        client._refresh_token_value = "old-refresh"

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "access_token": "new-access",
            "refresh_token": "new-refresh",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        client.refresh_token()

        assert client._refresh_token_value == "new-refresh"

    def test_refresh_returns_false_without_refresh_token(
        self,
        client: SpotifyClient,
    ) -> None:
        result = client.refresh_token()

        assert result is False

    @patch("src.spotify_client.requests.post")
    def test_refresh_returns_false_on_http_error(
        self,
        mock_post: MagicMock,
        client: SpotifyClient,
    ) -> None:
        client._refresh_token_value = "refresh-456"
        mock_post.side_effect = requests.HTTPError("401 Unauthorized")

        result = client.refresh_token()

        assert result is False


class TestIsAuthenticated:
    """Test authentication status checks."""

    def test_not_authenticated_initially(self, client: SpotifyClient) -> None:
        assert client.is_authenticated() is False

    def test_authenticated_with_valid_token(self, client: SpotifyClient) -> None:
        client._access_token = "access-123"
        client._expires_at = time.time() + 3600

        assert client.is_authenticated() is True

    @patch("src.spotify_client.SpotifyClient.refresh_token")
    def test_auto_refresh_on_expired_token(
        self,
        mock_refresh: MagicMock,
        client: SpotifyClient,
    ) -> None:
        client._access_token = "expired-access"
        client._expires_at = time.time() - 10  # expired

        mock_refresh.return_value = True

        assert client.is_authenticated() is True
        mock_refresh.assert_called_once()

    @patch("src.spotify_client.SpotifyClient.refresh_token")
    def test_not_authenticated_when_refresh_fails(
        self,
        mock_refresh: MagicMock,
        client: SpotifyClient,
    ) -> None:
        client._access_token = "expired-access"
        client._expires_at = time.time() - 10

        mock_refresh.return_value = False

        assert client.is_authenticated() is False


class TestAccessTokenProperty:
    """Test the access_token property."""

    def test_returns_none_when_not_authenticated(self, client: SpotifyClient) -> None:
        assert client.access_token is None

    def test_returns_token_when_authenticated(self, client: SpotifyClient) -> None:
        client._access_token = "access-123"
        client._expires_at = time.time() + 3600

        assert client.access_token == "access-123"
