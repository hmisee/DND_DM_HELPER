"""Tests for src/config.py – AppConfig loading from defaults, env vars, and YAML."""

import os
import textwrap
from pathlib import Path

import pytest

from src.config import AppConfig, load_config


class TestAppConfigDefaults:
    """AppConfig should have sensible defaults for every field."""

    def test_default_ollama_url(self):
        cfg = AppConfig()
        assert cfg.ollama_url == "http://localhost:11434"

    def test_default_ollama_model(self):
        cfg = AppConfig()
        assert cfg.ollama_model == "llama3"

    def test_default_session_dir(self):
        cfg = AppConfig()
        assert cfg.session_dir == "data/sessions"

    def test_default_spotify_fields_empty(self):
        cfg = AppConfig()
        assert cfg.spotify_client_id == ""
        assert cfg.spotify_client_secret == ""


class TestLoadConfigFromEnv:
    """Environment variables should override defaults."""

    def test_env_overrides_ollama_model(self, monkeypatch, tmp_path):
        monkeypatch.setenv("OLLAMA_MODEL", "mistral")
        # Use an empty .env so python-dotenv doesn't load the real one.
        empty_env = tmp_path / ".env"
        empty_env.write_text("")
        cfg = load_config(env_file=str(empty_env))
        assert cfg.ollama_model == "mistral"

    def test_env_overrides_float_field(self, monkeypatch, tmp_path):
        monkeypatch.setenv("VAD_THRESHOLD", "0.8")
        empty_env = tmp_path / ".env"
        empty_env.write_text("")
        cfg = load_config(env_file=str(empty_env))
        assert cfg.vad_threshold == 0.8

    def test_env_overrides_int_field(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CHUNK_SIZE", "1024")
        empty_env = tmp_path / ".env"
        empty_env.write_text("")
        cfg = load_config(env_file=str(empty_env))
        assert cfg.chunk_size == 1024


class TestLoadConfigFromYAML:
    """YAML file values should override defaults but be overridden by env vars."""

    def test_yaml_overrides_defaults(self, tmp_path, monkeypatch):
        # Clear ALL env vars that map to AppConfig fields.
        for env_var in [
            "OLLAMA_MODEL", "OLLAMA_URL", "WHISPER_MODEL_SIZE",
            "VAD_THRESHOLD", "MAX_UTTERANCE_SECONDS", "CHUNK_SIZE",
            "CHUNK_OVERLAP", "TOP_K_CHUNKS", "TOKEN_LIMIT",
            "SUMMARY_TOKEN_BUDGET", "TTS_VOICE", "SPOTIFY_CLIENT_ID",
            "SPOTIFY_CLIENT_SECRET", "SPOTIFY_REDIRECT_URI", "SESSION_DIR",
        ]:
            monkeypatch.delenv(env_var, raising=False)

        yaml_file = tmp_path / "config.yaml"
        yaml_file.write_text(textwrap.dedent("""\
            ollama_model: phi3
            chunk_size: 256
        """))
        empty_env = tmp_path / ".env"
        empty_env.write_text("")

        cfg = load_config(yaml_path=str(yaml_file), env_file=str(empty_env))
        assert cfg.ollama_model == "phi3"
        assert cfg.chunk_size == 256

    def test_env_overrides_yaml(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OLLAMA_MODEL", "gemma")

        yaml_file = tmp_path / "config.yaml"
        yaml_file.write_text("ollama_model: phi3\n")
        empty_env = tmp_path / ".env"
        empty_env.write_text("")

        cfg = load_config(yaml_path=str(yaml_file), env_file=str(empty_env))
        assert cfg.ollama_model == "gemma"

    def test_missing_yaml_file_ignored(self, tmp_path, monkeypatch):
        for env_var in [
            "OLLAMA_MODEL", "OLLAMA_URL", "WHISPER_MODEL_SIZE",
            "VAD_THRESHOLD", "MAX_UTTERANCE_SECONDS", "CHUNK_SIZE",
            "CHUNK_OVERLAP", "TOP_K_CHUNKS", "TOKEN_LIMIT",
            "SUMMARY_TOKEN_BUDGET", "TTS_VOICE", "SPOTIFY_CLIENT_ID",
            "SPOTIFY_CLIENT_SECRET", "SPOTIFY_REDIRECT_URI", "SESSION_DIR",
        ]:
            monkeypatch.delenv(env_var, raising=False)
        empty_env = tmp_path / ".env"
        empty_env.write_text("")

        cfg = load_config(yaml_path="/nonexistent/config.yaml", env_file=str(empty_env))
        assert cfg.ollama_model == "llama3"  # default

    def test_yaml_ignores_unknown_keys(self, tmp_path, monkeypatch):
        for env_var in [
            "OLLAMA_MODEL", "OLLAMA_URL", "WHISPER_MODEL_SIZE",
            "VAD_THRESHOLD", "MAX_UTTERANCE_SECONDS", "CHUNK_SIZE",
            "CHUNK_OVERLAP", "TOP_K_CHUNKS", "TOKEN_LIMIT",
            "SUMMARY_TOKEN_BUDGET", "TTS_VOICE", "SPOTIFY_CLIENT_ID",
            "SPOTIFY_CLIENT_SECRET", "SPOTIFY_REDIRECT_URI", "SESSION_DIR",
        ]:
            monkeypatch.delenv(env_var, raising=False)

        yaml_file = tmp_path / "config.yaml"
        yaml_file.write_text("unknown_key: 42\nollama_model: phi3\n")
        empty_env = tmp_path / ".env"
        empty_env.write_text("")

        cfg = load_config(yaml_path=str(yaml_file), env_file=str(empty_env))
        assert cfg.ollama_model == "phi3"


class TestLoadConfigFromDotenv:
    """The .env file should be loaded and its values used."""

    def test_dotenv_file_values_applied(self, tmp_path, monkeypatch):
        # Ensure no real env vars interfere.
        monkeypatch.delenv("OLLAMA_MODEL", raising=False)
        monkeypatch.delenv("OLLAMA_URL", raising=False)

        env_file = tmp_path / ".env"
        env_file.write_text("OLLAMA_MODEL=codellama\n")

        cfg = load_config(env_file=str(env_file))
        assert cfg.ollama_model == "codellama"
