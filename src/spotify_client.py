"""Spotify OAuth client for the Dungeon Master AI system.

Handles OAuth 2.0 Authorization Code flow to obtain access and refresh
tokens for the Spotify Web API.  Tokens are stored in memory for the
duration of the session and automatically refreshed when they expire.
"""

import base64
import logging
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlencode, urlparse

import requests

from src.config import AppConfig
from src.errors import SpotifyAuthError

logger = logging.getLogger(__name__)

_AUTH_URL = "https://accounts.spotify.com/authorize"
_TOKEN_URL = "https://accounts.spotify.com/api/token"
_SCOPES = "user-modify-playback-state user-read-playback-state streaming"


class SpotifyClient:
    """Authenticated Spotify Web API client.

    Manages the OAuth 2.0 Authorization Code flow, token storage, and
    automatic token refresh.
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._access_token: Optional[str] = None
        self._refresh_token_value: Optional[str] = None
        self._expires_at: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def authenticate(self) -> bool:
        """Run the OAuth 2.0 Authorization Code flow.

        Opens the user's browser to the Spotify authorization page and
        starts a temporary local HTTP server to capture the callback.
        Returns ``True`` on success, ``False`` on failure (with a logged
        warning).
        """
        try:
            auth_code = self._get_auth_code()
            if auth_code is None:
                logger.warning("Spotify OAuth flow did not return an authorization code")
                return False
            return self._exchange_code(auth_code)
        except SpotifyAuthError:
            raise
        except Exception as exc:
            logger.warning("Spotify OAuth flow failed: %s", exc)
            return False

    def refresh_token(self) -> bool:
        """Refresh the access token using the stored refresh token.

        Returns ``True`` on success, ``False`` on failure (with a logged
        warning).
        """
        if self._refresh_token_value is None:
            logger.warning("No refresh token available")
            return False

        try:
            data = {
                "grant_type": "refresh_token",
                "refresh_token": self._refresh_token_value,
            }
            headers = self._auth_header()
            response = requests.post(_TOKEN_URL, data=data, headers=headers, timeout=10)
            response.raise_for_status()
            token_data = response.json()
            self._access_token = token_data["access_token"]
            self._expires_at = time.time() + token_data.get("expires_in", 3600)
            # Spotify may issue a new refresh token; update if present.
            if "refresh_token" in token_data:
                self._refresh_token_value = token_data["refresh_token"]
            return True
        except Exception as exc:
            logger.warning("Spotify token refresh failed: %s", exc)
            return False

    def is_authenticated(self) -> bool:
        """Return whether a valid (non-expired) access token is available.

        If the token has expired but a refresh token exists, an automatic
        refresh is attempted.
        """
        if self._access_token is None:
            return False
        if time.time() >= self._expires_at:
            return self.refresh_token()
        return True

    @property
    def access_token(self) -> Optional[str]:
        """Return the current access token, or ``None`` if not authenticated."""
        if self.is_authenticated():
            return self._access_token
        return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _auth_header(self) -> dict[str, str]:
        """Build the Basic-auth header for the token endpoint."""
        client_id = self._config.spotify_client_id
        client_secret = self._config.spotify_client_secret
        credentials = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
        return {"Authorization": f"Basic {credentials}"}

    def _get_auth_code(self) -> Optional[str]:
        """Open the browser and capture the authorization code via callback."""
        redirect = self._config.spotify_redirect_uri
        parsed = urlparse(redirect)
        port = parsed.port or 8888

        auth_code: Optional[str] = None
        error_msg: Optional[str] = None

        class _CallbackHandler(BaseHTTPRequestHandler):
            """Tiny handler that captures the ``code`` query parameter."""

            def do_GET(self) -> None:  # noqa: N802
                nonlocal auth_code, error_msg
                qs = parse_qs(urlparse(self.path).query)
                if "error" in qs:
                    error_msg = qs["error"][0]
                elif "code" in qs:
                    auth_code = qs["code"][0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<html><body><p>Authorization complete. You may close this tab.</p></body></html>")

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                """Suppress default stderr logging from the HTTP server."""
                pass

        server = HTTPServer(("127.0.0.1", port), _CallbackHandler)
        server.timeout = 120  # wait up to 2 minutes for the callback

        params = urlencode({
            "client_id": self._config.spotify_client_id,
            "response_type": "code",
            "redirect_uri": redirect,
            "scope": _SCOPES,
        })
        authorize_url = f"{_AUTH_URL}?{params}"

        # Open browser in a thread so we don't block before starting the server.
        threading.Thread(target=webbrowser.open, args=(authorize_url,), daemon=True).start()

        server.handle_request()  # blocks until one request arrives or timeout
        server.server_close()

        if error_msg:
            logger.warning("Spotify authorization denied: %s", error_msg)
            return None

        return auth_code

    def _exchange_code(self, code: str) -> bool:
        """Exchange an authorization code for access + refresh tokens."""
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self._config.spotify_redirect_uri,
        }
        headers = self._auth_header()

        try:
            response = requests.post(_TOKEN_URL, data=data, headers=headers, timeout=10)
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Spotify token exchange failed: %s", exc)
            return False

        token_data = response.json()
        self._access_token = token_data.get("access_token")
        self._refresh_token_value = token_data.get("refresh_token")
        self._expires_at = time.time() + token_data.get("expires_in", 3600)

        if self._access_token is None:
            logger.warning("Spotify token response missing access_token")
            return False

        return True
