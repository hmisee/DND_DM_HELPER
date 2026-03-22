"""Session manager: central orchestrator for the Dungeon Master AI system.

Wires together all subsystems (STT, Context, LLM, Parser, TTS, Music,
Combat, Dice) and manages the session lifecycle.
"""

import logging
import random
import re
import uuid
from typing import Any, Callable, Optional

from src.campaign_loader import CampaignLoader
from src.combat_tracker import CombatTracker
from src.context_manager import ContextManager
from src.dice_roller import DiceRoller
from src.errors import CampaignNotFoundError
from src.llm_client import LLMClient
from src.models import (
    Combatant,
    CombatRoundAction,
    CombatRoundSummary,
    EnemyStats,
    MoodTag,
    NarrativeResponse,
    PartyConfig,
    Session,
    SkillCheckResult,
    Transcript,
)
from src.music_controller import MusicController
from src.response_parser import ResponseParser
from src.stt_engine import STTEngine
from src.tts_engine import TTSEngine

logger = logging.getLogger(__name__)

# Regex patterns for markers the SessionManager handles directly from raw LLM output.
_ROLL_RE = re.compile(r"\[ROLL:([^\]]+)\]", re.IGNORECASE)
_COMBAT_START_RE = re.compile(r"\[COMBAT_START:([^\]]+)\]", re.IGNORECASE)
_COMBAT_END_RE = re.compile(r"\[COMBAT_END\]", re.IGNORECASE)
_SKILL_CHECK_RE = re.compile(r"\[SKILL_CHECK:([^:]+):(\d+)\]", re.IGNORECASE)

# Regex for detecting player attack declarations.
_PLAYER_ATTACK_RE = re.compile(
    r"\b(?:I\s+)?(?:attack|strike|swing|slash|stab|hit|shoot|fire\s+at|charge)\b",
    re.IGNORECASE,
)


class SessionManager:
    """Central orchestrator that manages session lifecycle and turn processing."""

    def __init__(
        self,
        campaign_loader: CampaignLoader,
        context_manager: ContextManager,
        stt_engine: STTEngine,
        llm_client: LLMClient,
        response_parser: ResponseParser,
        tts_engine: TTSEngine,
        music_controller: MusicController,
        combat_tracker: CombatTracker,
        dice_roller: DiceRoller,
        input_callback: Optional[Callable[[str], str]] = None,
    ) -> None:
        self._campaign_loader = campaign_loader
        self._context_manager = context_manager
        self._stt_engine = stt_engine
        self._llm_client = llm_client
        self._response_parser = response_parser
        self._tts_engine = tts_engine
        self._music_controller = music_controller
        self._combat_tracker = combat_tracker
        self._dice_roller = dice_roller
        self._session: Optional[Session] = None
        self._last_dice_roll: Optional[Any] = None
        self._input_callback: Optional[Callable[[str], str]] = input_callback
        self._party_config: Optional[PartyConfig] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_session(
        self, campaign_id: str, party_config: Optional[PartyConfig] = None
    ) -> tuple[Session, NarrativeResponse]:
        """Load campaign context, create a session, and generate opening narration.

        Tries section-based loading (v2) first. Falls back to the legacy
        ``load()`` path when ``load_sections`` is not available on the
        campaign loader (e.g. in tests that mock only ``load``).

        Returns:
            A tuple of (Session, NarrativeResponse) so the caller can display the opening.

        Raises:
            CampaignNotFoundError: If the campaign file cannot be loaded.
        """
        self._party_config = party_config

        # v2 path: section-based loading.
        if hasattr(self._campaign_loader, "load_sections"):
            try:
                sections = self._campaign_loader.load_sections(campaign_id)
                if sections:
                    self._context_manager.set_sections(sections)
                    if party_config is not None:
                        self._context_manager.set_party_config(party_config)
                else:
                    raise CampaignNotFoundError(
                        f"Campaign not found or contains no sections: {campaign_id}"
                    )
            except CampaignNotFoundError:
                raise
            except Exception:
                # Fall through to legacy path on unexpected errors.
                self._load_legacy(campaign_id)
        else:
            # Legacy path: tests that mock only load().
            self._load_legacy(campaign_id)

        session_id = str(uuid.uuid4())
        self._session = Session(
            session_id=session_id,
            campaign_id=campaign_id,
            is_active=True,
        )

        # Generate opening narration with an empty transcript.
        opening_transcript = Transcript(text="", duration_seconds=0.0, confidence=1.0)
        prompt = self._context_manager.build_prompt(opening_transcript)
        raw_response = self._llm_client.generate(prompt)
        parsed = self._response_parser.parse(raw_response)

        # Speak the full opening narration (graceful degradation).
        self._speak_response(parsed)

        # Set initial mood if present.
        if parsed.mood_tag is not None:
            try:
                self._music_controller.set_mood(parsed.mood_tag.value)
            except Exception as exc:
                logger.warning("Music controller failed during opening: %s", exc)

        return self._session, parsed

    def _load_legacy(self, campaign_id: str) -> None:
        """Fall back to the v1 ``load()`` path."""
        result = self._campaign_loader.load(campaign_id)
        if not result.success:
            raise CampaignNotFoundError(
                f"Campaign not found or failed to load: {result.error}"
            )

    def end_session(self) -> None:
        """Persist session summary, stop music, and mark session inactive."""
        if self._session is None:
            return

        self._context_manager.save_session(self._session.session_id)

        try:
            self._music_controller.stop()
        except Exception as exc:
            logger.warning("Music controller failed during session end: %s", exc)

        self._session.is_active = False

    def resume_session(self, session_id: str) -> Session:
        """Load a saved session and restore context.

        Returns:
            The restored Session object.
        """
        self._context_manager.load_session(session_id)
        self._session = Session(
            session_id=session_id,
            campaign_id="",  # Will be restored from context manager
            summary=self._context_manager.summary,
            is_active=True,
        )
        return self._session

    def process_turn(self, transcript: Transcript) -> NarrativeResponse:
        """Process a single player turn through the full pipeline.

        Extended v2 flow:
        1. Check if player input is an attack declaration → player-initiated combat
        2. Build prompt with current section + already-narrated + party
        3. Generate LLM response
        4. Handle [ROLL:notation] markers — roll dice, re-prompt LLM
        5. Handle [COMBAT_START:enemies] markers (NPC-initiated combat)
        6. Parse response
        7. Handle [SECTION_COMPLETE] → advance chapter pointer
        8. Handle [SKILL_CHECK:skill:DC] → prompt player, resolve
        9. Handle [OFF_SCRIPT] → enter/increment/exit off-script mode
        10. Speak narrative, set mood, update summary
        """
        self._last_dice_roll = None

        # 1. Detect player-initiated combat.
        if _PLAYER_ATTACK_RE.search(transcript.text) and not self._combat_tracker.is_in_combat():
            self._handle_player_initiated_combat()

        # 2. Build prompt, including combat state if active.
        prompt = self._context_manager.build_prompt(transcript)
        if self._combat_tracker.is_in_combat():
            combat_state = self._combat_tracker.get_state()
            prompt.player_transcript = (
                f"{combat_state.to_context_string()}\n\n{prompt.player_transcript}"
            )

        # 3. Generate LLM response.
        raw_response = self._llm_client.generate(prompt)

        # 4. Handle dice roll markers — roll and re-prompt with result.
        raw_response = self._handle_dice_rolls(raw_response, prompt)

        # 5. Handle NPC-initiated combat markers from the raw response.
        self._handle_combat_markers(raw_response)

        # 6. Parse the final response.
        parsed = self._response_parser.parse(raw_response)

        # 7. Handle [SECTION_COMPLETE] → advance chapter pointer.
        if parsed.section_complete:
            self._context_manager.advance_section()

        # 8. Handle [SKILL_CHECK:skill:DC] → prompt player, resolve.
        if parsed.skill_check is not None:
            skill_name, dc = parsed.skill_check
            self._handle_skill_check(skill_name, dc)

        # 9. Handle [OFF_SCRIPT] → enter/increment/exit off-script mode.
        is_currently_off_script = getattr(
            self._context_manager, "_is_off_script", False
        )
        if parsed.is_off_script:
            if not is_currently_off_script:
                self._context_manager.enter_off_script()
            else:
                self._context_manager.increment_off_script()
        elif is_currently_off_script:
            self._context_manager.exit_off_script()

        # 10. Speak full response including NPC lines (graceful degradation).
        self._speak_response(parsed)

        # Set mood if present.
        if parsed.mood_tag is not None:
            try:
                self._music_controller.set_mood(parsed.mood_tag.value)
            except Exception as exc:
                logger.warning("Music controller failed: %s", exc)

        # Update session summary.
        self._context_manager.update_summary(transcript, parsed)

        return parsed

    # ------------------------------------------------------------------
    # Combat helpers (v2)
    # ------------------------------------------------------------------

    def _handle_player_initiated_combat(self) -> None:
        """Start combat from a player attack declaration using section annotations."""
        logger.info("Player-initiated combat detected")

        combatants: list[Combatant] = []

        # Try to get enemies from current section's combat annotations.
        try:
            sections = getattr(self._context_manager, "_sections", [])
            pointer = getattr(self._context_manager, "_chapter_pointer", 0)
            if sections:
                current_section = sections[pointer]
                for ann in current_section.annotations:
                    if ann.annotation_type == "combat":
                        for enemy in ann.data.get("enemies", []):
                            combatants.append(
                                Combatant(
                                    name=enemy.name,
                                    hit_points=enemy.hit_points,
                                    max_hit_points=enemy.hit_points,
                                    armor_class=enemy.armor_class,
                                    attack_bonus=enemy.attack_bonus,
                                    damage_notation=enemy.damage_notation,
                                )
                            )
        except (AttributeError, IndexError):
            pass

        if not combatants:
            # No annotations available; combat will be triggered by LLM via
            # [COMBAT_START] marker instead.
            return

        # Add player combatants from party config.
        combatants.extend(self._build_player_combatants())

        try:
            self._combat_tracker.start_combat(combatants)
        except Exception as exc:
            logger.warning("Failed to start player-initiated combat: %s", exc)

    def _build_player_combatants(self) -> list[Combatant]:
        """Create player Combatant entries from party config with collected initiatives."""
        if self._party_config is None:
            return []

        initiatives = self._collect_initiatives()

        player_combatants: list[Combatant] = []
        for pc in self._party_config.characters:
            init_val = initiatives.get(pc.name, 10)
            player_combatants.append(
                Combatant(
                    name=pc.name,
                    hit_points=pc.max_hit_points,
                    max_hit_points=pc.max_hit_points,
                    armor_class=pc.armor_class,
                    initiative=init_val,
                    is_player=True,
                )
            )
        return player_combatants

    def _collect_initiatives(self) -> dict[str, int]:
        """Prompt each player character for their initiative roll.

        If ``_input_callback`` is set, uses it to prompt each player.
        Otherwise, uses TTS to announce and prompts via text.
        Re-prompts up to 3 times for non-numeric input; uses default 10
        if all attempts fail.

        Returns:
            A dict mapping character name to initiative value.
        """
        if self._party_config is None:
            return {}

        initiatives: dict[str, int] = {}

        # Announce initiative.
        try:
            self._tts_engine.speak("Roll for initiative!")
        except Exception as exc:
            logger.warning("TTS failed for initiative announcement: %s", exc)

        for pc in self._party_config.characters:
            prompt_text = f"{pc.name}, what is your initiative roll?"
            value: Optional[int] = None

            for attempt in range(3):
                try:
                    if self._input_callback is not None:
                        raw = self._input_callback(prompt_text)
                    else:
                        # Speak the prompt and use STT for input.
                        try:
                            self._tts_engine.speak(prompt_text)
                        except Exception:
                            pass
                        raw = str(10)  # Default when no input mechanism
                    value = int(raw.strip())
                    break
                except (ValueError, TypeError):
                    prompt_text = f"Please enter a number for {pc.name}'s initiative:"
                    continue

            initiatives[pc.name] = value if value is not None else 10

        return initiatives

    def _run_combat_round(self) -> CombatRoundSummary:
        """Process one full combat round programmatically.

        For each combatant in turn order:
        - If player: prompt for action, resolve attack
        - If enemy: resolve attack against a random player

        Returns:
            A CombatRoundSummary for LLM narration.
        """
        actions: list[CombatRoundAction] = []
        state = self._combat_tracker.get_state()

        for combatant in state.combatants:
            if combatant.is_defeated:
                continue

            if combatant.is_player:
                # Prompt player for action.
                prompt_text = f"{combatant.name}, what do you do? (attack <target>)"
                target_name: Optional[str] = None

                if self._input_callback is not None:
                    raw = self._input_callback(prompt_text)
                    # Extract target from input like "attack Goblin1".
                    parts = raw.strip().split(maxsplit=1)
                    if len(parts) > 1:
                        target_name = parts[1]
                else:
                    try:
                        self._tts_engine.speak(prompt_text)
                    except Exception:
                        pass

                if target_name is None:
                    # Pick a random non-defeated enemy.
                    enemies = [
                        c for c in state.combatants
                        if not c.is_player and not c.is_defeated
                    ]
                    if enemies:
                        target_name = random.choice(enemies).name

                if target_name:
                    try:
                        action = self._combat_tracker.resolve_attack(
                            combatant.name, target_name
                        )
                        actions.append(action)
                    except Exception as exc:
                        logger.warning("Attack resolution failed: %s", exc)
            else:
                # Enemy attacks a random player.
                players = [
                    c for c in state.combatants
                    if c.is_player and not c.is_defeated
                ]
                if players:
                    target = random.choice(players)
                    try:
                        action = self._combat_tracker.resolve_attack(
                            combatant.name, target.name
                        )
                        actions.append(action)
                    except Exception as exc:
                        logger.warning("Enemy attack resolution failed: %s", exc)

        summary = self._combat_tracker.build_round_summary(actions)
        return summary

    # ------------------------------------------------------------------
    # Skill check helpers (v2)
    # ------------------------------------------------------------------

    def _handle_skill_check(self, skill_name: str, dc: int) -> SkillCheckResult:
        """Prompt player for a skill check roll and resolve it.

        Re-prompts up to 3 times for non-numeric input. Auto-fails
        (roll=0) if all attempts fail.

        Returns:
            A SkillCheckResult with the outcome.
        """
        prompt_text = f"Roll a {skill_name} check (DC {dc}):"
        roll_value: Optional[int] = None

        for attempt in range(3):
            try:
                if self._input_callback is not None:
                    raw = self._input_callback(prompt_text)
                else:
                    try:
                        self._tts_engine.speak(prompt_text)
                    except Exception:
                        pass
                    raw = str(0)  # Auto-fail when no input mechanism
                roll_value = int(raw.strip())
                break
            except (ValueError, TypeError):
                prompt_text = f"Please enter a number for your {skill_name} check:"
                continue

        if roll_value is None:
            roll_value = 0  # Auto-fail

        passed = roll_value >= dc
        return SkillCheckResult(
            skill_name=skill_name,
            player_roll=roll_value,
            dc=dc,
            passed=passed,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _speak_response(self, parsed: NarrativeResponse) -> None:
        """Speak the full response: narrative text followed by NPC dialogue lines."""
        try:
            self._tts_engine.speak(parsed.narrative_text)
            for npc_name, dialogue in parsed.npc_lines:
                self._tts_engine.speak(f"{npc_name} says: {dialogue}")
        except Exception as exc:
            logger.warning("TTS failed: %s", exc)

    def _handle_dice_rolls(self, raw_response: str, prompt) -> str:
        """Detect [ROLL:notation] markers, roll dice, and re-prompt LLM with results."""
        match = _ROLL_RE.search(raw_response)
        if match is None:
            return raw_response

        notation = match.group(1).strip()
        if not notation or notation.lower() == "none":
            return raw_response

        # LLM sometimes includes results like "1d20+5 = 12" — extract just the notation
        if "=" in notation:
            notation = notation.split("=")[0].strip()

        try:
            dice_result = self._dice_roller.roll(notation)
        except Exception as exc:
            logger.warning("Dice roll failed for '%s': %s", notation, exc)
            return raw_response

        logger.info("🎲 Dice roll: %s = %s (rolls: %s, modifier: %s)",
                     dice_result.notation, dice_result.total,
                     dice_result.individual_rolls, dice_result.modifier)
        self._last_dice_roll = dice_result

        # Inject the dice result into the prompt and re-generate.
        roll_info = (
            f"Dice roll result: {dice_result.notation} = "
            f"{dice_result.individual_rolls} + {dice_result.modifier} = {dice_result.total}"
        )
        prompt.player_transcript = f"{prompt.player_transcript}\n\n{roll_info}"
        return self._llm_client.generate(prompt)

    def _handle_combat_markers(self, raw_response: str) -> None:
        """Detect and process [COMBAT_START:...] and [COMBAT_END] markers."""
        start_match = _COMBAT_START_RE.search(raw_response)
        if start_match and not self._combat_tracker.is_in_combat():
            logger.info("NPC-initiated combat detected")
            enemy_names = [
                name.strip() for name in start_match.group(1).split(",")
            ]

            combatants: list[Combatant] = []

            # Try to use annotated stats from current section.
            annotated_enemies: dict[str, EnemyStats] = {}
            try:
                sections = getattr(self._context_manager, "_sections", [])
                pointer = getattr(self._context_manager, "_chapter_pointer", 0)
                if sections:
                    current_section = sections[pointer]
                    for ann in current_section.annotations:
                        if ann.annotation_type == "combat":
                            for enemy in ann.data.get("enemies", []):
                                annotated_enemies[enemy.name] = enemy
            except (AttributeError, IndexError):
                pass

            for name in enemy_names:
                if not name:
                    continue
                if name in annotated_enemies:
                    es = annotated_enemies[name]
                    combatants.append(
                        Combatant(
                            name=es.name,
                            hit_points=es.hit_points,
                            max_hit_points=es.hit_points,
                            armor_class=es.armor_class,
                            attack_bonus=es.attack_bonus,
                            damage_notation=es.damage_notation,
                        )
                    )
                else:
                    combatants.append(
                        Combatant(
                            name=name,
                            hit_points=20,
                            max_hit_points=20,
                            armor_class=12,
                        )
                    )

            # Add player combatants from party config.
            if self._party_config is not None:
                combatants.extend(self._build_player_combatants())

            if combatants:
                try:
                    self._combat_tracker.start_combat(combatants)
                except Exception as exc:
                    logger.warning("Failed to start combat: %s", exc)

        if _COMBAT_END_RE.search(raw_response):
            try:
                self._combat_tracker.end_combat()
            except Exception as exc:
                logger.warning("Failed to end combat: %s", exc)
