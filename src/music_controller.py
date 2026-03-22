"""Music controller for the Dungeon Master AI system.

Selects and plays background music via the Spotify Web API based on
mood tags extracted from LLM narration responses.
"""

import logging
from typing import Optional

import requests

from src.spotify_client import SpotifyClient

logger = logging.getLogger(__name__)

_SPOTIFY_SEARCH_URL = "https://api.spotify.com/v1/search"
_SPOTIFY_PLAY_URL = "https://api.spotify.com/v1/me/player/play"
_SPOTIFY_PAUSE_URL = "https://api.spotify.com/v1/me/player/pause"


class MusicController:
    """Controls background music playback via Spotify based on mood tags.

    Uses the SpotifyClient for authentication and the Spotify Web API
    for playlist search and playback control.
    """

    def __init__(self, spotify_client: SpotifyClient, fallback_playlists: dict[str, str] | None = None) -> None:
        self._spotify = spotify_client
        self._current_mood: Optional[str] = None
        self._fallback_playlists: dict[str, str] = fallback_playlists or {}

    _GENRE_KEYWORDS = ("fantasy", "rpg", "d&d", "medieval", "dungeon", "ambient")

    def _search_playlist(self, mood: str) -> Optional[str]:
        """Search Spotify for a playlist matching the mood.

        Constructs a query combining the mood tag with genre-specific
        keywords and returns the URI of the first matching playlist.
        Validates that the result playlist name contains at least one
        genre keyword; falls back to ``_fallback_playlists`` if
        validation fails or no results are found.
        """
        query = f"{mood} fantasy ambient medieval RPG soundtrack"
        token = self._spotify.access_token
        if token is None:
            logger.warning("Spotify not authenticated — cannot search playlists")
            return None

        headers = {"Authorization": f"Bearer {token}"}
        params = {"q": query, "type": "playlist", "limit": 1}

        try:
            response = requests.get(
                _SPOTIFY_SEARCH_URL,
                headers=headers,
                params=params,
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()
            items = data.get("playlists", {}).get("items", [])
            if not items:
                logger.warning("No Spotify playlist found for mood '%s'", mood)
                return self._fallback_playlists.get(mood)

            result = items[0]
            playlist_name = result.get("name", "")

            # If a name is present, validate it contains at least one genre keyword.
            # If name is missing/empty, skip validation and use the URI directly.
            if playlist_name:
                name_lower = playlist_name.lower()
                if not any(kw in name_lower for kw in self._GENRE_KEYWORDS):
                    logger.warning(
                        "Playlist '%s' does not match genre keywords for mood '%s'",
                        playlist_name,
                        mood,
                    )
                    return self._fallback_playlists.get(mood)

            return result.get("uri")
        except Exception as exc:
            logger.warning("Spotify playlist search failed: %s", exc)
            return None

    def set_mood(self, mood_tag: str) -> None:
        """Set the background music mood.

        If the mood has not changed since the last call, this is a no-op
        (idempotent). Otherwise, searches for a matching playlist and
        starts playback on the user's active Spotify device.
        """
        if mood_tag == self._current_mood:
            return

        if not self._spotify.is_authenticated():
            logger.warning("Spotify not authenticated — skipping mood change")
            return

        playlist_uri = self._search_playlist(mood_tag)
        if playlist_uri is None:
            # No playlist found — keep current playback, don't update mood
            return

        token = self._spotify.access_token
        if token is None:
            logger.warning("Spotify not authenticated — cannot start playback")
            return

        headers = {"Authorization": f"Bearer {token}"}
        body = {"context_uri": playlist_uri}

        try:
            response = requests.put(
                _SPOTIFY_PLAY_URL,
                headers=headers,
                json=body,
                timeout=10,
            )
            if response.status_code == 404:
                logger.warning("No active Spotify device found")
                return
            response.raise_for_status()
            self._current_mood = mood_tag
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                logger.warning("No active Spotify device found")
            else:
                logger.warning("Spotify playback failed: %s", exc)
        except Exception as exc:
            logger.warning("Spotify playback failed: %s", exc)

    def stop(self) -> None:
        """Stop the current Spotify playback."""
        if not self._spotify.is_authenticated():
            logger.warning("Spotify not authenticated — cannot stop playback")
            return

        token = self._spotify.access_token
        if token is None:
            logger.warning("Spotify not authenticated — cannot stop playback")
            return

        headers = {"Authorization": f"Bearer {token}"}

        try:
            response = requests.put(
                _SPOTIFY_PAUSE_URL,
                headers=headers,
                timeout=10,
            )
            if response.status_code == 404:
                logger.warning("No active Spotify device found")
                return
            response.raise_for_status()
            self._current_mood = None
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                logger.warning("No active Spotify device found")
            else:
                logger.warning("Spotify stop failed: %s", exc)
        except Exception as exc:
            logger.warning("Spotify stop failed: %s", exc)
