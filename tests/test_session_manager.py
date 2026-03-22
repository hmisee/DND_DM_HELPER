"""Unit tests for the SessionManager orchestrator."""

import unittest
from unittest.mock import MagicMock, patch

from src.combat_tracker import CombatTracker
from src.context_manager import ContextManager
from src.dice_roller import DiceRoller
from src.errors import CampaignNotFoundError
from src.llm_client import LLMClient
from src.models import (
    AssembledPrompt,
    CampaignLoadResult,
    CombatState,
    Combatant,
    DiceResult,
    MoodTag,
    NarrativeResponse,
    Session,
    Transcript,
)
from src.music_controller import MusicController
from src.response_parser import ResponseParser
from src.session_manager import SessionManager
from src.stt_engine import STTEngine
from src.tts_engine import TTSEngine


def _make_manager(**overrides) -> tuple[SessionManager, dict[str, MagicMock]]:
    """Create a SessionManager with all-mock dependencies.

    Returns the manager and a dict of named mocks for assertion.
    """
    mocks = {
        "campaign_loader": MagicMock(spec=["load"]),
        "context_manager": MagicMock(spec=ContextManager),
        "stt_engine": MagicMock(spec=STTEngine),
        "llm_client": MagicMock(spec=LLMClient),
        "response_parser": MagicMock(spec=ResponseParser),
        "tts_engine": MagicMock(spec=TTSEngine),
        "music_controller": MagicMock(spec=MusicController),
        "combat_tracker": MagicMock(spec=CombatTracker),
        "dice_roller": MagicMock(spec=DiceRoller),
    }
    mocks.update(overrides)

    mgr = SessionManager(
        campaign_loader=mocks["campaign_loader"],
        context_manager=mocks["context_manager"],
        stt_engine=mocks["stt_engine"],
        llm_client=mocks["llm_client"],
        response_parser=mocks["response_parser"],
        tts_engine=mocks["tts_engine"],
        music_controller=mocks["music_controller"],
        combat_tracker=mocks["combat_tracker"],
        dice_roller=mocks["dice_roller"],
    )
    return mgr, mocks


class TestStartSession(unittest.TestCase):
    """Tests for SessionManager.start_session."""

    def test_start_session_creates_active_session(self):
        mgr, mocks = _make_manager()
        mocks["campaign_loader"].load.return_value = CampaignLoadResult(
            success=True, chunks_indexed=5
        )
        prompt = AssembledPrompt(
            system_prompt="sys", session_summary="", retrieved_chunks=[], player_transcript=""
        )
        mocks["context_manager"].build_prompt.return_value = prompt
        mocks["llm_client"].generate.return_value = "[NARRATIVE]\nWelcome, adventurer."
        mocks["response_parser"].parse.return_value = NarrativeResponse(
            narrative_text="Welcome, adventurer."
        )

        session, opening = mgr.start_session("campaign.md")

        self.assertIsInstance(session, Session)
        self.assertTrue(session.is_active)
        self.assertEqual(session.campaign_id, "campaign.md")
        self.assertTrue(len(session.session_id) > 0)
        self.assertEqual(opening.narrative_text, "Welcome, adventurer.")

    def test_start_session_raises_campaign_not_found(self):
        mgr, mocks = _make_manager()
        mocks["campaign_loader"].load.return_value = CampaignLoadResult(
            success=False, chunks_indexed=0, error="File not found"
        )

        with self.assertRaises(CampaignNotFoundError):
            mgr.start_session("nonexistent.md")

    def test_start_session_generates_opening_narration(self):
        mgr, mocks = _make_manager()
        mocks["campaign_loader"].load.return_value = CampaignLoadResult(
            success=True, chunks_indexed=3
        )
        prompt = AssembledPrompt(
            system_prompt="sys", session_summary="", retrieved_chunks=[], player_transcript=""
        )
        mocks["context_manager"].build_prompt.return_value = prompt
        mocks["llm_client"].generate.return_value = "[NARRATIVE]\nThe adventure begins."
        mocks["response_parser"].parse.return_value = NarrativeResponse(
            narrative_text="The adventure begins.", mood_tag=MoodTag.EXPLORATION
        )

        mgr.start_session("campaign.md")

        mocks["llm_client"].generate.assert_called_once()
        mocks["response_parser"].parse.assert_called_once_with("[NARRATIVE]\nThe adventure begins.")
        mocks["tts_engine"].speak.assert_any_call("The adventure begins.")
        mocks["music_controller"].set_mood.assert_called_once_with("exploration")


class TestEndSession(unittest.TestCase):
    """Tests for SessionManager.end_session."""

    def test_end_session_persists_summary_and_stops_music(self):
        mgr, mocks = _make_manager()
        # Start a session first.
        mocks["campaign_loader"].load.return_value = CampaignLoadResult(
            success=True, chunks_indexed=2
        )
        prompt = AssembledPrompt(
            system_prompt="sys", session_summary="", retrieved_chunks=[], player_transcript=""
        )
        mocks["context_manager"].build_prompt.return_value = prompt
        mocks["llm_client"].generate.return_value = "[NARRATIVE]\nHello."
        mocks["response_parser"].parse.return_value = NarrativeResponse(
            narrative_text="Hello."
        )
        session, _ = mgr.start_session("campaign.md")

        mgr.end_session()

        mocks["context_manager"].save_session.assert_called_once_with(session.session_id)
        mocks["music_controller"].stop.assert_called_once()
        self.assertFalse(session.is_active)


class TestResumeSession(unittest.TestCase):
    """Tests for SessionManager.resume_session."""

    def test_resume_session_loads_saved_session(self):
        mgr, mocks = _make_manager()
        mocks["context_manager"].summary = "Previously the party fought goblins."

        session = mgr.resume_session("test-session-id")

        mocks["context_manager"].load_session.assert_called_once_with("test-session-id")
        self.assertTrue(session.is_active)
        self.assertEqual(session.session_id, "test-session-id")
        self.assertEqual(session.summary, "Previously the party fought goblins.")


class TestProcessTurn(unittest.TestCase):
    """Tests for SessionManager.process_turn."""

    def _setup_basic_turn(self, mocks, raw_response, parsed_response):
        """Configure mocks for a basic turn flow."""
        prompt = AssembledPrompt(
            system_prompt="sys",
            session_summary="summary",
            retrieved_chunks=["chunk1"],
            player_transcript="I search the room.",
        )
        mocks["context_manager"].build_prompt.return_value = prompt
        mocks["llm_client"].generate.return_value = raw_response
        mocks["response_parser"].parse.return_value = parsed_response
        mocks["combat_tracker"].is_in_combat.return_value = False
        return prompt

    def test_process_turn_full_pipeline(self):
        mgr, mocks = _make_manager()
        raw = "[NARRATIVE]\nYou find a dusty tome.\n\n[MOOD:mystery]"
        parsed = NarrativeResponse(
            narrative_text="You find a dusty tome.", mood_tag=MoodTag.MYSTERY
        )
        self._setup_basic_turn(mocks, raw, parsed)
        transcript = Transcript(text="I search the room.", duration_seconds=2.0, confidence=0.9)

        result = mgr.process_turn(transcript)

        mocks["context_manager"].build_prompt.assert_called_once_with(transcript)
        mocks["llm_client"].generate.assert_called_once()
        mocks["response_parser"].parse.assert_called_once_with(raw)
        mocks["tts_engine"].speak.assert_called_once_with("You find a dusty tome.")
        mocks["music_controller"].set_mood.assert_called_once_with("mystery")
        mocks["context_manager"].update_summary.assert_called_once_with(transcript, parsed)
        self.assertEqual(result, parsed)

    def test_process_turn_handles_combat_start(self):
        mgr, mocks = _make_manager()
        raw = "[NARRATIVE]\nGoblins attack!\n\n[COMBAT_START:Goblin1,Goblin2]"
        parsed = NarrativeResponse(narrative_text="Goblins attack!")
        self._setup_basic_turn(mocks, raw, parsed)
        transcript = Transcript(text="I open the door.", duration_seconds=1.5, confidence=0.95)

        mgr.process_turn(transcript)

        mocks["combat_tracker"].start_combat.assert_called_once()
        combatants = mocks["combat_tracker"].start_combat.call_args[0][0]
        self.assertEqual(len(combatants), 2)
        self.assertEqual(combatants[0].name, "Goblin1")
        self.assertEqual(combatants[1].name, "Goblin2")

    def test_process_turn_handles_combat_end(self):
        mgr, mocks = _make_manager()
        raw = "[NARRATIVE]\nThe last goblin falls.\n\n[COMBAT_END]"
        parsed = NarrativeResponse(narrative_text="The last goblin falls.")
        self._setup_basic_turn(mocks, raw, parsed)
        transcript = Transcript(text="I strike the goblin.", duration_seconds=1.0, confidence=0.9)

        mgr.process_turn(transcript)

        mocks["combat_tracker"].end_combat.assert_called_once()

    def test_process_turn_handles_dice_roll_and_reprompts(self):
        mgr, mocks = _make_manager()
        # First LLM call returns a roll marker; second returns final narrative.
        raw_with_roll = "[NARRATIVE]\nYou swing your sword.\n\n[ROLL:1d20+5]"
        raw_final = "[NARRATIVE]\nYour sword strikes true! 18 total."
        parsed = NarrativeResponse(narrative_text="Your sword strikes true! 18 total.")

        prompt = AssembledPrompt(
            system_prompt="sys",
            session_summary="",
            retrieved_chunks=[],
            player_transcript="I attack the goblin.",
        )
        mocks["context_manager"].build_prompt.return_value = prompt
        mocks["llm_client"].generate.side_effect = [raw_with_roll, raw_final]
        mocks["response_parser"].parse.return_value = parsed
        mocks["combat_tracker"].is_in_combat.return_value = False
        mocks["dice_roller"].roll.return_value = DiceResult(
            notation="1d20+5", individual_rolls=[13], modifier=5, total=18
        )

        transcript = Transcript(text="I attack the goblin.", duration_seconds=1.5, confidence=0.9)
        result = mgr.process_turn(transcript)

        mocks["dice_roller"].roll.assert_called_once_with("1d20+5")
        self.assertEqual(mocks["llm_client"].generate.call_count, 2)
        self.assertEqual(result.narrative_text, "Your sword strikes true! 18 total.")

    def test_process_turn_includes_combat_state_in_prompt(self):
        mgr, mocks = _make_manager()
        raw = "[NARRATIVE]\nThe goblin lunges."
        parsed = NarrativeResponse(narrative_text="The goblin lunges.")

        prompt = AssembledPrompt(
            system_prompt="sys",
            session_summary="",
            retrieved_chunks=[],
            player_transcript="I dodge.",
        )
        mocks["context_manager"].build_prompt.return_value = prompt
        mocks["llm_client"].generate.return_value = raw
        mocks["response_parser"].parse.return_value = parsed
        mocks["combat_tracker"].is_in_combat.return_value = True

        combat_state = CombatState(
            combatants=[
                Combatant(name="Hero", hit_points=30, max_hit_points=30, armor_class=15, initiative=18, is_player=True),
                Combatant(name="Goblin", hit_points=10, max_hit_points=10, armor_class=12, initiative=8),
            ],
            current_turn_index=0,
            round_number=1,
            is_active=True,
        )
        mocks["combat_tracker"].get_state.return_value = combat_state

        transcript = Transcript(text="I dodge.", duration_seconds=1.0, confidence=0.9)
        mgr.process_turn(transcript)

        # The prompt's player_transcript should have been augmented with combat state.
        self.assertIn("Combat Round 1", prompt.player_transcript)
        self.assertIn("Hero", prompt.player_transcript)
        self.assertIn("Goblin", prompt.player_transcript)

    def test_process_turn_graceful_tts_failure(self):
        mgr, mocks = _make_manager()
        raw = "[NARRATIVE]\nA quiet room."
        parsed = NarrativeResponse(narrative_text="A quiet room.")
        self._setup_basic_turn(mocks, raw, parsed)
        mocks["tts_engine"].speak.side_effect = RuntimeError("TTS unavailable")

        transcript = Transcript(text="I look around.", duration_seconds=1.0, confidence=0.9)

        # Should not raise — graceful degradation.
        result = mgr.process_turn(transcript)

        self.assertEqual(result.narrative_text, "A quiet room.")
        mocks["context_manager"].update_summary.assert_called_once()


if __name__ == "__main__":
    unittest.main()
