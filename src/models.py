"""Shared data models for the Dungeon Master AI system."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class MoodTag(Enum):
    """Music mood tags for scene atmosphere."""

    COMBAT = "combat"
    TAVERN = "tavern"
    EXPLORATION = "exploration"
    MYSTERY = "mystery"
    DRAMATIC = "dramatic"
    CALM = "calm"


@dataclass
class Transcript:
    """Result of speech-to-text transcription."""

    text: str
    duration_seconds: float
    confidence: float


@dataclass
class CampaignLoadResult:
    """Outcome of loading a campaign document into the vector store."""

    success: bool
    chunks_indexed: int
    error: Optional[str] = None


@dataclass
class AssembledPrompt:
    """Prompt assembled by the Context Manager for the LLM."""

    system_prompt: str
    session_summary: str
    retrieved_chunks: list[str]
    player_transcript: str

    def to_text(self, token_limit: int) -> str:
        """Render prompt sections into a single string within token budget.

        Uses a simple word-count approximation for tokens: ~1 token per 4 chars.
        Sections are included in priority order: system prompt, player transcript,
        retrieved chunks, then session summary. If the budget is exceeded, the
        session summary is truncated first, then chunks are dropped from the end.
        """
        char_limit = token_limit * 4

        sections: list[str] = []

        # System prompt is always included (highest priority).
        system_section = f"[SYSTEM]\n{self.system_prompt}"
        sections.append(system_section)

        # Player transcript is always included (second priority).
        transcript_section = f"[PLAYER]\n{self.player_transcript}"
        sections.append(transcript_section)

        # Calculate remaining budget after mandatory sections.
        mandatory_len = sum(len(s) for s in sections) + 2  # +2 for join newlines
        remaining = char_limit - mandatory_len

        # Add retrieved chunks (third priority), dropping from end if over budget.
        chunks_section = ""
        if self.retrieved_chunks:
            included_chunks: list[str] = []
            for chunk in self.retrieved_chunks:
                candidate = chunk if not included_chunks else f"\n{chunk}"
                if len(chunks_section) + len(candidate) + len("[CONTEXT]\n") <= remaining:
                    included_chunks.append(chunk)
                    chunks_section = "[CONTEXT]\n" + "\n".join(included_chunks)
                else:
                    break
            if included_chunks:
                remaining -= len(chunks_section)

        # Add session summary (lowest priority), truncated to fit.
        summary_section = ""
        if self.session_summary:
            prefix = "[SUMMARY]\n"
            available = remaining - len(prefix)
            if available > 0:
                truncated = self.session_summary[:available]
                summary_section = prefix + truncated

        # Assemble final text.
        parts = sections[:]
        if summary_section:
            parts.append(summary_section)
        if chunks_section:
            parts.append(chunks_section)
        parts.append(sections[1])  # player transcript at the end for recency

        # Rebuild: system, summary, context, player (logical order).
        ordered: list[str] = [sections[0]]  # system
        if summary_section:
            ordered.append(summary_section)
        if chunks_section:
            ordered.append(chunks_section)
        ordered.append(sections[1])  # player

        result = "\n\n".join(ordered)

        # Final safety truncation to hard char limit.
        if len(result) > char_limit:
            result = result[:char_limit]

        return result


@dataclass
class NarrativeResponse:
    """Parsed LLM response containing narration, mood, and NPC dialogue."""

    narrative_text: str
    mood_tag: Optional[MoodTag] = None
    npc_lines: list[tuple[str, str]] = field(default_factory=list)  # (npc_name, dialogue)
    section_complete: bool = False
    skill_check: Optional[tuple[str, int]] = None  # (skill_name, dc)
    is_off_script: bool = False
    is_off_script_extended: bool = False


@dataclass
class Session:
    """Represents a single play session."""

    session_id: str
    campaign_id: str
    summary: str = ""
    is_active: bool = True


@dataclass
class Combatant:
    """An entity participating in combat."""

    name: str
    hit_points: int
    max_hit_points: int
    armor_class: int
    initiative: int = 0
    is_player: bool = False
    conditions: list[str] = field(default_factory=list)
    is_defeated: bool = False
    attack_bonus: int = 0
    damage_notation: str = "1d6"


@dataclass
class CombatState:
    """Snapshot of the current combat encounter."""

    combatants: list[Combatant]
    current_turn_index: int
    round_number: int
    is_active: bool

    def active_combatant(self) -> Combatant:
        """Return the combatant whose turn it currently is."""
        return self.combatants[self.current_turn_index]

    def to_context_string(self) -> str:
        """Render combat state as text for inclusion in LLM prompt.

        Contains the name and HP of every non-defeated combatant.
        """
        lines = [f"Combat Round {self.round_number}:"]
        for c in self.combatants:
            if not c.is_defeated:
                lines.append(f"  {c.name}: {c.hit_points}/{c.max_hit_points} HP")
        active = self.active_combatant()
        lines.append(f"Current turn: {active.name}")
        return "\n".join(lines)


@dataclass
class DiceResult:
    """Result of a dice roll."""

    notation: str
    individual_rolls: list[int]
    modifier: int
    total: int


@dataclass
class Section:
    """A single section of a campaign document, split on ## headings."""

    index: int
    title: str
    content: str
    annotations: list['CampaignAnnotation'] = field(default_factory=list)


@dataclass
class CampaignAnnotation:
    """A structured annotation extracted from a campaign document."""

    annotation_type: str  # "combat", "skill_check", "npc_stats", "note"
    section_index: int
    data: dict


@dataclass
class EnemyStats:
    """Enemy stat block parsed from a combat annotation."""

    name: str
    hit_points: int = 20
    armor_class: int = 12
    attack_bonus: int = 0
    damage_notation: str = "1d6"


@dataclass
class PlayerCharacter:
    """A player character from the party configuration."""

    name: str
    armor_class: int
    max_hit_points: int


@dataclass
class PartyConfig:
    """Party configuration for a session."""

    characters: list[PlayerCharacter]


@dataclass
class CombatRoundAction:
    """A single action taken during a combat round."""

    actor: str
    action_type: str  # "attack", "spell", "disengage", etc.
    target: str
    attack_roll: Optional[int] = None
    damage_roll: Optional[int] = None
    hit: Optional[bool] = None
    description: str = ""


@dataclass
class CombatRoundSummary:
    """Summary of one complete combat round for LLM narration."""

    round_number: int
    actions: list[CombatRoundAction]
    combatant_status: list[tuple[str, int, int]]  # (name, current_hp, max_hp)


@dataclass
class SkillCheckResult:
    """Result of a player-initiated skill check."""

    skill_name: str
    player_roll: int
    dc: int
    passed: bool
