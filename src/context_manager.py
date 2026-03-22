"""Context Manager: assembles prompts via RAG retrieval and manages session persistence."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.config import AppConfig
from src.errors import VectorStoreError
from src.models import (
    AssembledPrompt,
    MoodTag,
    NarrativeResponse,
    PartyConfig,
    PlayerCharacter,
    Section,
    Transcript,
)
from src.protocols import VectorStore

logger = logging.getLogger(__name__)

# System prompt instructing the LLM to respond in the structured format.
SYSTEM_PROMPT = (
    "You are a Dungeon Master for a tabletop RPG session. "
    "Narrate the story, describe scenes, voice NPCs, and make game rulings.\n\n"
    "You MUST respond using the following structured format:\n\n"
    "[NARRATIVE]\n"
    "Your main narration and scene description goes here.\n\n"
    "[NPC:CharacterName]\n"
    "\"Dialogue spoken by the NPC.\"\n\n"
    "[MOOD:tag]\n"
    "Where tag is one of: combat, tavern, exploration, mystery, dramatic, calm\n\n"
    "Rules:\n"
    "- [NARRATIVE] is REQUIRED in every response.\n"
    "- [NPC:name] is optional and repeatable for each speaking NPC.\n"
    "- [MOOD:tag] is optional. Include it only when the scene mood changes.\n"
    "- [ROLL:notation] is optional. Use standard D&D notation like [ROLL:1d20+5]. "
    "Do NOT use [ROLL:None] or [ROLL:unknown]. Only use it with valid dice notation.\n"
    "- [COMBAT_START:enemy1,enemy2,...] is REQUIRED when enemies attack or combat begins. "
    "List all enemy names separated by commas. Example: [COMBAT_START:Goblin1,Goblin2,Goblin3,Goblin4]. "
    "You MUST use this marker whenever a fight, ambush, or hostile encounter starts.\n"
    "- [COMBAT_END] is REQUIRED when combat ends (all enemies defeated, fled, or surrendered).\n\n"
    "IMPORTANT: When the campaign describes an ambush, attack, or hostile encounter, "
    "you MUST include [COMBAT_START:...] with the enemy names. Do not just narrate the fight — "
    "use the marker so the combat system can track initiative, HP, and turns.\n\n"
    "CRITICAL: NEVER repeat a scene description you already gave. When a player responds, "
    "advance the story based on their action. Do not re-describe what has already been narrated. "
    "The [SUMMARY] section contains what has already happened — build on it, don't repeat it. "
    "The [CONTEXT] section is reference material from the campaign document — use it for facts "
    "and details but do NOT read it back verbatim. Paraphrase and adapt it to the current moment."
)


def _estimate_tokens(text: str) -> int:
    """Estimate token count using ~1 token per 4 characters heuristic."""
    return max(1, len(text) // 4)


class ContextManager:
    """Assembles LLM prompts from RAG chunks, session summary, and transcript.

    Also handles session persistence (save/load) as JSON files.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        config: AppConfig,
        campaign_id: str,
    ) -> None:
        self._store = vector_store
        self._config = config
        self._campaign_id = campaign_id
        self._summary: str = ""
        self._exchanges: list[dict] = []
        # v2 state
        self._sections: list[Section] = []
        self._chapter_pointer: int = 0
        self._recent_narrations: list[str] = []
        self._party_config: Optional[PartyConfig] = None
        self._off_script_turns: int = 0
        self._is_off_script: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_prompt(self, transcript: Transcript) -> AssembledPrompt:
        """Assemble a prompt from session summary, current section content, and transcript.

        When sections are loaded (v2 mode), uses the chapter pointer to include
        the current section content instead of RAG retrieval. Falls back to RAG
        retrieval when no sections are loaded (backward compatibility).
        """
        if self._sections:
            # v2 path: use chapter pointer for current section content.
            current = self._sections[self._chapter_pointer]
            chunks = [current.content]

            # Build extended system prompt with v2 additions.
            system_prompt = self._build_v2_system_prompt(current)
        else:
            # v1 fallback: RAG retrieval.
            try:
                chunks = self._retrieve_chunks(
                    transcript.text, self._config.top_k_chunks
                )
            except Exception as exc:
                logger.warning("Vector store query failed, proceeding without chunks: %s", exc)
                chunks = []
            system_prompt = SYSTEM_PROMPT

        # Truncate summary to its dedicated budget.
        summary = self._truncate_summary(self._config.summary_token_budget)

        return AssembledPrompt(
            system_prompt=system_prompt,
            session_summary=summary,
            retrieved_chunks=chunks,
            player_transcript=transcript.text,
        )

    def update_summary(
        self, transcript: Transcript, response: NarrativeResponse
    ) -> None:
        """Append the latest exchange to the rolling session summary.

        Stores the raw exchange and rebuilds the summary string so it always
        contains the most recent interactions. DM responses are prefixed with
        [NARRATED] in stored exchanges. The last 3 DM responses are tracked
        in ``_recent_narrations`` (without the [NARRATED] prefix).
        """
        mood_value = response.mood_tag.value if response.mood_tag else None
        exchange = {
            "player_input": transcript.text,
            "dm_response": f"[NARRATED] {response.narrative_text}",
            "mood_tag": mood_value,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._exchanges.append(exchange)

        # Track last 3 DM responses (original text, without [NARRATED] prefix).
        self._recent_narrations.append(response.narrative_text)
        if len(self._recent_narrations) > 3:
            self._recent_narrations = self._recent_narrations[-3:]

        # Rebuild summary from exchanges, keeping the most recent ones that
        # fit within the summary token budget.
        lines: list[str] = []
        for ex in reversed(self._exchanges):
            line = f"Player: {ex['player_input']}\nDM: {ex['dm_response']}"
            candidate = line if not lines else line + "\n---\n" + "\n---\n".join(reversed(lines))
            if _estimate_tokens(candidate) > self._config.summary_token_budget:
                break
            lines.append(line)

        # lines were collected in reverse; flip back to chronological order.
        lines.reverse()
        self._summary = "\n---\n".join(lines)

    def save_session(self, session_id: str) -> None:
        """Persist the current session state to a JSON file in ``session_dir``."""
        session_dir = Path(self._config.session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)

        now = datetime.now(timezone.utc).isoformat()

        # Serialize party config if present.
        party_config_data = None
        if self._party_config is not None:
            party_config_data = {
                "characters": [
                    {
                        "name": pc.name,
                        "armor_class": pc.armor_class,
                        "max_hit_points": pc.max_hit_points,
                    }
                    for pc in self._party_config.characters
                ]
            }

        data = {
            "session_id": session_id,
            "campaign_id": self._campaign_id,
            "summary": self._summary,
            "exchanges": self._exchanges,
            "created_at": self._exchanges[0]["timestamp"] if self._exchanges else now,
            "updated_at": now,
            # v2 state
            "chapter_pointer": self._chapter_pointer,
            "party_config": party_config_data,
            "off_script": {
                "active": self._is_off_script,
                "consecutive_turns": self._off_script_turns,
            },
        }

        file_path = session_dir / f"{session_id}.json"
        file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_session(self, session_id: str) -> None:
        """Load a previously saved session from disk, restoring summary and exchanges."""
        file_path = Path(self._config.session_dir) / f"{session_id}.json"

        if not file_path.is_file():
            raise FileNotFoundError(f"Session file not found: {file_path}")

        data = json.loads(file_path.read_text(encoding="utf-8"))
        self._summary = data.get("summary", "")
        self._exchanges = data.get("exchanges", [])
        self._campaign_id = data.get("campaign_id", self._campaign_id)

        # Restore v2 state (handle missing keys gracefully with defaults).
        self._chapter_pointer = data.get("chapter_pointer", 0)

        party_data = data.get("party_config")
        if party_data is not None:
            self._party_config = PartyConfig(
                characters=[
                    PlayerCharacter(
                        name=c["name"],
                        armor_class=c["armor_class"],
                        max_hit_points=c["max_hit_points"],
                    )
                    for c in party_data.get("characters", [])
                ]
            )
        else:
            self._party_config = None

        off_script_data = data.get("off_script", {})
        self._is_off_script = off_script_data.get("active", False)
        self._off_script_turns = off_script_data.get("consecutive_turns", 0)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def summary(self) -> str:
        """Current rolling session summary."""
        return self._summary

    @property
    def exchanges(self) -> list[dict]:
        """List of recorded exchanges."""
        return list(self._exchanges)

    @property
    def current_section(self) -> tuple[int, str]:
        """Return (index, title) of the current section."""
        if not self._sections:
            return (0, "")
        sec = self._sections[self._chapter_pointer]
        return (sec.index, sec.title)

    # ------------------------------------------------------------------
    # Section management (v2)
    # ------------------------------------------------------------------

    def set_sections(self, sections: list[Section]) -> None:
        """Initialize sections and reset chapter pointer to 0."""
        self._sections = sections
        self._chapter_pointer = 0

    def advance_section(self) -> bool:
        """Advance chapter pointer to the next section.

        Returns True if the pointer was advanced, False if already at the last
        section (pointer remains unchanged and a warning is logged).
        """
        if self._chapter_pointer >= len(self._sections) - 1:
            logger.warning(
                "Cannot advance past last section (index %d).", self._chapter_pointer
            )
            return False
        self._chapter_pointer += 1
        return True

    # ------------------------------------------------------------------
    # Off-script and party config (v2)
    # ------------------------------------------------------------------

    def set_party_config(self, party: PartyConfig) -> None:
        """Store party configuration for inclusion in prompts."""
        self._party_config = party

    def enter_off_script(self) -> None:
        """Enter off-script mode."""
        self._is_off_script = True
        self._off_script_turns = 1

    def exit_off_script(self) -> None:
        """Exit off-script mode."""
        self._is_off_script = False
        self._off_script_turns = 0

    def increment_off_script(self) -> None:
        """Increment the consecutive off-script turn counter."""
        self._off_script_turns += 1

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _retrieve_chunks(self, query: str, top_k: int) -> list[str]:
        """Query the vector store for the most relevant campaign chunks."""
        try:
            return self._store.query(query, self._campaign_id, top_k)
        except Exception as exc:
            raise VectorStoreError(f"Chunk retrieval failed: {exc}") from exc

    def _truncate_summary(self, token_budget: int) -> str:
        """Return the session summary truncated to fit within *token_budget* tokens."""
        if not self._summary:
            return ""

        char_budget = token_budget * 4  # ~1 token per 4 chars
        if len(self._summary) <= char_budget:
            return self._summary

        # Truncate to char budget, trying to break at a word boundary.
        truncated = self._summary[:char_budget]
        last_space = truncated.rfind(" ")
        if last_space > char_budget // 2:
            truncated = truncated[:last_space]
        return truncated

    def _build_v2_system_prompt(self, current_section: Section) -> str:
        """Build an extended system prompt with v2 additions.

        Starts from the base SYSTEM_PROMPT and appends:
        - Anti-repetition instructions
        - [ALREADY_NARRATED] block with last 3 DM responses
        - Party roster when party_config is set
        - Note-type annotations from the current section
        - [SECTION_COMPLETE] marker instructions
        - [SKILL_CHECK:skill_name:DC] instructions
        - [OFF_SCRIPT] instructions
        - Combat narration-only instructions
        - Annotated DC instructions
        - Off-script mode instructions (when active)
        """
        parts: list[str] = [SYSTEM_PROMPT]

        # Current section header — tells the LLM exactly where we are.
        parts.append(
            f"\n\n[CURRENT_SECTION] Section {current_section.index}: "
            f"\"{current_section.title}\"\n"
            "You are narrating THIS section of the campaign. The [CONTEXT] "
            "block contains the full text for this section. Stay faithful to "
            "its content: narrate the events, locations, and NPCs described "
            "there. Do NOT skip ahead to later sections and do NOT invent "
            "events or locations not present in the section text."
        )

        # NPC guidance — prefer campaign characters but allow improvisation.
        parts.append(
            "\n\nNPC GUIDANCE: Prefer NPC names that appear in the [CONTEXT] "
            "section. You MAY invent minor NPCs when it serves the narrative "
            "(e.g. a tavern keeper, a passing traveler) but do NOT introduce "
            "major characters or quest-givers that contradict the campaign. "
            "When off-script, feel free to improvise NPCs as needed to keep "
            "the story flowing."
        )

        # Section pacing — prevent premature SECTION_COMPLETE.
        parts.append(
            "\n\nSECTION PACING: Do NOT emit [SECTION_COMPLETE] until the "
            "key events of the current section have actually been narrated "
            "and resolved with the player. For example, if the section "
            "describes an ambush, the ambush must actually happen before the "
            "section is complete. Simply traveling or chatting is not enough "
            "to complete a section that contains combat or skill checks."
        )

        # Anti-repetition instructions.
        parts.append(
            "\n\nANTI-REPETITION: Do NOT repeat or paraphrase any content from "
            "the [ALREADY_NARRATED] section. That content has already been "
            "delivered to the player. Always advance the story forward."
        )

        # [ALREADY_NARRATED] block with last 3 DM responses.
        if self._recent_narrations:
            narrated_block = "\n".join(self._recent_narrations)
            parts.append(f"\n\n[ALREADY_NARRATED]\n{narrated_block}")

        # Party roster.
        if self._party_config is not None:
            roster_lines = ["[PARTY_ROSTER]"]
            for pc in self._party_config.characters:
                roster_lines.append(
                    f"- {pc.name}: AC {pc.armor_class}, HP {pc.max_hit_points}"
                )
            parts.append("\n\n" + "\n".join(roster_lines))

        # Note-type annotations from current section as DM guidance.
        note_annotations = [
            a for a in current_section.annotations
            if a.annotation_type == "note"
        ]
        if note_annotations:
            notes_lines = ["[DM_NOTES]"]
            for ann in note_annotations:
                notes_lines.append(f"- {ann.data.get('text', '')}")
            parts.append("\n\n" + "\n".join(notes_lines))

        # Combat annotations — tell the LLM this section has a fight.
        combat_annotations = [
            a for a in current_section.annotations
            if a.annotation_type == "combat"
        ]
        if combat_annotations:
            enemies = combat_annotations[0].data.get("enemies", [])
            enemy_names = ", ".join(e.name for e in enemies) if enemies else "enemies"
            parts.append(
                f"\n\n[SECTION_COMBAT] This section contains a combat encounter "
                f"with: {enemy_names}. You MUST trigger [COMBAT_START:{enemy_names}] "
                f"when the fight begins. Do NOT mark the section complete until "
                f"combat has been initiated."
            )

        # Skill check annotations — tell the LLM what checks are expected.
        skill_annotations = [
            a for a in current_section.annotations
            if a.annotation_type == "skill_check"
        ]
        if skill_annotations:
            checks_lines = ["[SECTION_SKILL_CHECKS] This section expects these skill checks:"]
            for ann in skill_annotations:
                skill = ann.data.get("skill", "?")
                dc = ann.data.get("dc", "?")
                checks_lines.append(f"- {skill} DC {dc}")
            checks_lines.append(
                "Trigger these checks at the appropriate narrative moment "
                "using [SKILL_CHECK:skill_name:DC]."
            )
            parts.append("\n\n" + "\n".join(checks_lines))

        # [SECTION_COMPLETE] marker instructions.
        parts.append(
            "\n\n[SECTION_COMPLETE] INSTRUCTIONS: Include [SECTION_COMPLETE] "
            "ONLY when ALL key events described in the current section's "
            "[CONTEXT] have been narrated and resolved with the player. "
            "If the section describes combat, the combat must have started "
            "(via [COMBAT_START]) before the section can be complete. "
            "If the section describes a skill check, it must have been "
            "triggered. Do NOT use [SECTION_COMPLETE] just because the "
            "player wants to move on — the section's content must actually "
            "be played through first."
        )

        # [SKILL_CHECK:skill_name:DC] instructions.
        parts.append(
            "\n\n[SKILL_CHECK] INSTRUCTIONS: When the campaign specifies a DC "
            "for a player action, use [SKILL_CHECK:skill_name:DC] (e.g. "
            "[SKILL_CHECK:Perception:12]) and wait for the player's roll result "
            "before narrating the outcome."
        )

        # Annotated DC instructions.
        parts.append(
            "\n\nANNOTATED DC: When the campaign document provides a specific DC "
            "value for a skill check, you MUST use that exact DC value in the "
            "[SKILL_CHECK:skill_name:DC] marker. Do not invent your own DC."
        )

        # [OFF_SCRIPT] instructions.
        parts.append(
            "\n\n[OFF_SCRIPT] INSTRUCTIONS: When the player's action diverges "
            "from the content available in the current section, include "
            "[OFF_SCRIPT] in your response."
        )

        # Combat narration-only instructions.
        parts.append(
            "\n\nCOMBAT NARRATION: When you receive a Combat_Round_Summary, "
            "produce ONLY a short narrative description of the round's events. "
            "Do NOT alter any mechanical outcomes (damage, HP, hit/miss). The "
            "combat system handles all mechanics — you only narrate."
        )

        # Off-script mode instructions (when active).
        if self._is_off_script:
            if self._off_script_turns <= 2:
                parts.append(
                    "\n\n[OFF_SCRIPT_GUIDANCE] The player has gone off-script. "
                    "Acknowledge their choice, improvise briefly using the "
                    "current section's context and tone, and gently guide the "
                    "player back toward the available campaign content."
                )
            else:
                parts.append(
                    "\n\n[OFF_SCRIPT_GUIDANCE] The player has been off-script "
                    "for multiple turns. Improvise freely using general D&D "
                    "knowledge and setting-appropriate content. Include "
                    "[OFF_SCRIPT:extended] in your response to note that the "
                    "session is operating outside written material."
                )

        return "".join(parts)
