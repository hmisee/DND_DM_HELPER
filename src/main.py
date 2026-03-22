"""CLI entry point for the Dungeon Master AI system.

Provides ``start`` and ``resume`` commands that initialise all subsystems
and run the interactive event loop.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import click

from src.campaign_loader import CampaignLoader
from src.combat_tracker import CombatTracker
from src.config import AppConfig, load_config
from src.context_manager import ContextManager
from src.dice_roller import DiceRoller
from src.errors import CampaignNotFoundError
from src.llm_client import LLMClient
from src.models import NarrativeResponse, PartyConfig, PlayerCharacter, Session
from src.music_controller import MusicController
from src.protocols import VectorStore
from src.response_parser import ResponseParser
from src.session_manager import SessionManager
from src.spotify_client import SpotifyClient
from src.stt_engine import STTEngine
from src.tts_engine import TTSEngine

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# ChromaDB VectorStore adapter
# ------------------------------------------------------------------

class ChromaVectorStore:
    """Thin adapter around ChromaDB that satisfies the ``VectorStore`` protocol."""

    def __init__(self) -> None:
        try:
            import chromadb  # type: ignore[import-untyped]
            self._client = chromadb.Client()
        except ImportError:
            logger.warning("chromadb is not installed — using in-memory fallback")
            self._client = None
        except Exception as exc:
            logger.warning("Failed to initialise ChromaDB: %s", exc)
            self._client = None

    def add_documents(self, texts: list[str], collection: str) -> int:
        """Store *texts* in the named ChromaDB collection."""
        if self._client is None:
            return 0
        col = self._client.get_or_create_collection(name=collection)
        ids = [f"{collection}_chunk_{i}" for i in range(len(texts))]
        col.add(documents=texts, ids=ids)
        return len(texts)

    def query(self, query_text: str, collection: str, top_k: int) -> list[str]:
        """Retrieve the *top_k* most relevant chunks from *collection*."""
        if self._client is None:
            return []
        try:
            col = self._client.get_or_create_collection(name=collection)
            results = col.query(query_texts=[query_text], n_results=top_k)
            documents = results.get("documents", [[]])
            return documents[0] if documents else []
        except Exception as exc:
            logger.warning("ChromaDB query failed: %s", exc)
            return []


# ------------------------------------------------------------------
# Component initialisation
# ------------------------------------------------------------------

def _build_fallback_playlists(config: AppConfig) -> dict[str, str] | None:
    """Build a fallback playlists dict from config fields."""
    fallback_playlists: dict[str, str] = {}
    for mood in ["combat", "tavern", "exploration", "mystery", "dramatic", "calm"]:
        uri = getattr(config, f"fallback_playlist_{mood}", "")
        if uri:
            fallback_playlists[mood] = uri
    return fallback_playlists or None


def _load_party_config(path: str) -> PartyConfig | None:
    """Load party config from a JSON file. Returns None if path is empty or file is missing."""
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        characters = [
            PlayerCharacter(
                name=c["name"],
                armor_class=c["armor_class"],
                max_hit_points=c["max_hit_points"],
            )
            for c in data.get("characters", [])
        ]
        return PartyConfig(characters=characters) if characters else None
    except Exception as exc:
        logger.warning("Failed to load party config from '%s': %s", path, exc)
        return None


def _build_components(
    config: AppConfig,
    campaign_id: str,
) -> tuple[SessionManager, STTEngine]:
    """Instantiate all subsystem components and return the SessionManager and STTEngine."""

    # Vector store
    vector_store = ChromaVectorStore()

    # Spotify (optional — failure is non-fatal)
    spotify_client = SpotifyClient(config)
    try:
        if config.spotify_client_id and config.spotify_client_secret:
            authenticated = spotify_client.authenticate()
            if not authenticated:
                click.echo("⚠️  Spotify authentication failed — continuing without music")
        else:
            click.echo("ℹ️  Spotify credentials not configured — music disabled")
    except Exception as exc:
        click.echo(f"⚠️  Spotify error: {exc} — continuing without music")

    music_controller = MusicController(spotify_client, fallback_playlists=_build_fallback_playlists(config))

    # Campaign loader & context manager
    campaign_loader = CampaignLoader(vector_store, config, campaign_id)
    context_manager = ContextManager(vector_store, config, campaign_id)

    # LLM
    llm_client = LLMClient(config)

    # Response parser
    response_parser = ResponseParser()

    # STT (may fail if hardware unavailable)
    stt_engine = STTEngine(config)

    # TTS (may fail if Kokoro unavailable)
    tts_engine = TTSEngine(config)

    # Combat & dice
    dice_roller = DiceRoller()
    combat_tracker = CombatTracker(dice_roller)

    session_manager = SessionManager(
        campaign_loader=campaign_loader,
        context_manager=context_manager,
        stt_engine=stt_engine,
        llm_client=llm_client,
        response_parser=response_parser,
        tts_engine=tts_engine,
        music_controller=music_controller,
        combat_tracker=combat_tracker,
        dice_roller=dice_roller,
    )

    return session_manager, stt_engine


# ------------------------------------------------------------------
# Display helpers
# ------------------------------------------------------------------

def _display_response(response: NarrativeResponse, session_manager: SessionManager = None) -> None:
    """Print a parsed narrative response to the console."""
    if session_manager and session_manager._last_dice_roll:
        dr = session_manager._last_dice_roll
        click.echo(f"\n🎲 Dice: {dr.notation} → {dr.individual_rolls} + {dr.modifier} = {dr.total}")
    click.echo(f"\n🎲 DM: {response.narrative_text}")
    for npc_name, dialogue in response.npc_lines:
        click.echo(f"   {npc_name}: \"{dialogue}\"")
    if response.skill_check is not None:
        skill_name, dc = response.skill_check
        click.echo(f"🎯 Skill Check: {skill_name} (DC {dc})")
    if response.section_complete:
        click.echo("📖 Section complete — advancing to next scene")
    if response.is_off_script_extended:
        click.echo("🗺️ Off-script mode (extended)")
    elif response.is_off_script:
        click.echo("🗺️ Off-script mode")


# ------------------------------------------------------------------
# Event loop
# ------------------------------------------------------------------

def _run_event_loop(session_manager: SessionManager, stt_engine: STTEngine) -> None:
    """Main interactive loop: listen → transcribe → process → display → repeat."""
    while True:
        click.echo("\n🎤 Listening... (press Enter when done speaking, Ctrl+C to end session)")
        try:
            stt_engine.start_listening()
        except Exception as exc:
            click.echo(f"⚠️  Microphone error: {exc}")
            click.echo("Falling back to text input.")
            text = click.prompt("You", default="", show_default=False)
            if not text.strip():
                continue
            from src.models import Transcript
            transcript = Transcript(text=text, duration_seconds=0.0, confidence=1.0)
            response = session_manager.process_turn(transcript)
            _display_response(response, session_manager)
            continue

        # Wait for user to press Enter to stop recording
        try:
            input()  # blocks until Enter
        except EOFError:
            pass

        try:
            transcript = stt_engine.stop_listening()
        except Exception as exc:
            click.echo(f"⚠️  Transcription error: {exc}")
            continue

        if not transcript.text.strip():
            click.echo("(no speech detected)")
            continue

        click.echo(f"\n📝 You said: {transcript.text}")
        response = session_manager.process_turn(transcript)
        _display_response(response, session_manager)


# ------------------------------------------------------------------
# CLI commands
# ------------------------------------------------------------------

@click.group()
def cli() -> None:
    """Dungeon Master AI — local tabletop RPG narration system."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@cli.command()
@click.argument("campaign_file", type=click.Path(exists=True))
@click.option("--config", "config_file", default=None, help="Path to YAML config file")
def start(campaign_file: str, config_file: Optional[str]) -> None:
    """Start a new session with the given campaign file."""
    config = load_config(yaml_path=config_file)
    campaign_id = Path(campaign_file).stem

    click.echo(f"⚔️  Loading campaign: {campaign_file}")
    session_manager, stt_engine = _build_components(config, campaign_id)

    try:
        party_config = _load_party_config(config.party_config_path)
        session, opening = session_manager.start_session(campaign_file, party_config=party_config)
    except CampaignNotFoundError as exc:
        click.echo(f"❌ {exc}")
        sys.exit(1)

    click.echo(f"✅ Session started (ID: {session.session_id})")
    _display_response(opening)

    try:
        _run_event_loop(session_manager, stt_engine)
    except KeyboardInterrupt:
        click.echo("\n\n⚔️  Ending session...")
        session_manager.end_session()
        click.echo("Session saved. Until next time, adventurer!")


@cli.command()
@click.argument("session_id")
@click.option("--config", "config_file", default=None, help="Path to YAML config file")
def resume(session_id: str, config_file: Optional[str]) -> None:
    """Resume a previously saved session."""
    config = load_config(yaml_path=config_file)

    click.echo(f"⚔️  Resuming session: {session_id}")
    # Use a placeholder campaign_id; resume_session will restore the real one
    session_manager, stt_engine = _build_components(config, campaign_id="")

    try:
        session = session_manager.resume_session(session_id)
    except FileNotFoundError as exc:
        click.echo(f"❌ Session not found: {exc}")
        sys.exit(1)

    click.echo(f"✅ Session resumed (ID: {session.session_id})")

    try:
        _run_event_loop(session_manager, stt_engine)
    except KeyboardInterrupt:
        click.echo("\n\n⚔️  Ending session...")
        session_manager.end_session()
        click.echo("Session saved. Until next time, adventurer!")


if __name__ == "__main__":
    cli()
