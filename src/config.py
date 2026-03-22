"""Application configuration loaded from environment variables and optional YAML config file."""

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

from dotenv import dotenv_values


@dataclass
class AppConfig:
    """Central configuration for the Dungeon Master AI system."""

    # Ollama
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"

    # STT
    whisper_model_size: str = "medium"
    vad_threshold: float = 0.01
    max_utterance_seconds: int = 30

    # Context
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k_chunks: int = 5
    token_limit: int = 4096
    summary_token_budget: int = 1024

    # TTS
    tts_voice: str = "af_heart"

    # Spotify
    spotify_client_id: str = ""
    spotify_client_secret: str = ""
    spotify_redirect_uri: str = "http://127.0.0.1:8888/callback"

    # Session
    session_dir: str = "data/sessions"

    # v2 additions
    party_config_path: str = ""
    fallback_playlist_combat: str = ""
    fallback_playlist_tavern: str = ""
    fallback_playlist_exploration: str = ""
    fallback_playlist_mystery: str = ""
    fallback_playlist_dramatic: str = ""
    fallback_playlist_calm: str = ""


# Mapping from environment variable names to AppConfig field names.
_ENV_TO_FIELD: dict[str, str] = {
    "OLLAMA_URL": "ollama_url",
    "OLLAMA_MODEL": "ollama_model",
    "WHISPER_MODEL_SIZE": "whisper_model_size",
    "VAD_THRESHOLD": "vad_threshold",
    "MAX_UTTERANCE_SECONDS": "max_utterance_seconds",
    "CHUNK_SIZE": "chunk_size",
    "CHUNK_OVERLAP": "chunk_overlap",
    "TOP_K_CHUNKS": "top_k_chunks",
    "TOKEN_LIMIT": "token_limit",
    "SUMMARY_TOKEN_BUDGET": "summary_token_budget",
    "TTS_VOICE": "tts_voice",
    "SPOTIFY_CLIENT_ID": "spotify_client_id",
    "SPOTIFY_CLIENT_SECRET": "spotify_client_secret",
    "SPOTIFY_REDIRECT_URI": "spotify_redirect_uri",
    "SESSION_DIR": "session_dir",
    "PARTY_CONFIG_PATH": "party_config_path",
    "FALLBACK_PLAYLIST_COMBAT": "fallback_playlist_combat",
    "FALLBACK_PLAYLIST_TAVERN": "fallback_playlist_tavern",
    "FALLBACK_PLAYLIST_EXPLORATION": "fallback_playlist_exploration",
    "FALLBACK_PLAYLIST_MYSTERY": "fallback_playlist_mystery",
    "FALLBACK_PLAYLIST_DRAMATIC": "fallback_playlist_dramatic",
    "FALLBACK_PLAYLIST_CALM": "fallback_playlist_calm",
}

# Field name → expected type, built once from the dataclass definition.
_FIELD_TYPES: dict[str, type] = {f.name: f.type for f in fields(AppConfig)}


def _cast_value(field_name: str, raw: str) -> object:
    """Cast a raw string value to the type expected by *field_name*."""
    target = _FIELD_TYPES.get(field_name, str)
    if target is float or target == "float":
        return float(raw)
    if target is int or target == "int":
        return int(raw)
    return raw


def load_config(
    yaml_path: Optional[str] = None,
    env_file: Optional[str] = None,
) -> AppConfig:
    """Build an ``AppConfig`` by layering defaults → YAML file → env vars.

    Priority (highest wins): environment variables > YAML file > dataclass defaults.

    Parameters
    ----------
    yaml_path:
        Path to an optional YAML configuration file.  Ignored when *None* or
        when the file does not exist.
    env_file:
        Path to a ``.env`` file.  Defaults to ``.env`` in the current working
        directory.
    """
    # 1. Start with dataclass defaults.
    overrides: dict[str, object] = {}

    # 2. Layer YAML values (if a file is provided and exists).
    if yaml_path:
        yaml_file = Path(yaml_path)
        if yaml_file.is_file():
            try:
                import yaml  # optional dependency

                with open(yaml_file, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh) or {}
                if isinstance(data, dict):
                    valid_fields = {f.name for f in fields(AppConfig)}
                    for key, value in data.items():
                        if key in valid_fields:
                            overrides[key] = value
            except ImportError:
                pass  # PyYAML not installed – skip YAML loading silently.

    # 3. Layer environment variables (highest priority).
    # Read .env file values without polluting os.environ, then merge with
    # real environment variables (real env wins over .env file).
    dotenv_vars = dotenv_values(dotenv_path=env_file or ".env")

    for env_var, field_name in _ENV_TO_FIELD.items():
        # Real env var takes precedence over .env file value.
        value = os.environ.get(env_var) or dotenv_vars.get(env_var)
        if value is not None:
            overrides[field_name] = _cast_value(field_name, value)

    return AppConfig(**overrides)
