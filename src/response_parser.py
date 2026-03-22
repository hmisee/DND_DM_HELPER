"""Response parser for structured LLM output.

Parses and formats the structured marker format used by the LLM:
    [NARRATIVE], [NPC:name], [MOOD:tag], [ROLL:notation],
    [COMBAT_START:enemies], [COMBAT_END],
    [SECTION_COMPLETE], [SKILL_CHECK:skill:DC],
    [OFF_SCRIPT], [OFF_SCRIPT:extended].
"""

import difflib
import logging
import re
from typing import Optional

from src.models import MoodTag, NarrativeResponse

logger = logging.getLogger(__name__)

# Regex patterns for each marker type.
_NARRATIVE_RE = re.compile(r"\[NARRATIVE\]", re.IGNORECASE)
_NPC_RE = re.compile(r"\[NPC:([^\]]+)\]", re.IGNORECASE)
_MOOD_RE = re.compile(r"\[MOOD:([^\]]+)\]", re.IGNORECASE)
_ROLL_RE = re.compile(r"\[ROLL:([^\]]+)\]", re.IGNORECASE)
_COMBAT_START_RE = re.compile(r"\[COMBAT_START:([^\]]+)\]", re.IGNORECASE)
_COMBAT_END_RE = re.compile(r"\[COMBAT_END\]", re.IGNORECASE)
_SECTION_COMPLETE_RE = re.compile(r"\[SECTION_COMPLETE\]", re.IGNORECASE)
_SKILL_CHECK_RE = re.compile(r"\[SKILL_CHECK:([^:]+):(\d+)\]", re.IGNORECASE)
_OFF_SCRIPT_RE = re.compile(r"\[OFF_SCRIPT(?::extended)?\]", re.IGNORECASE)
_OFF_SCRIPT_EXTENDED_RE = re.compile(r"\[OFF_SCRIPT:extended\]", re.IGNORECASE)

# All marker patterns used to split sections.
_ANY_MARKER_RE = re.compile(
    r"(\[NARRATIVE\]|\[NPC:[^\]]+\]|\[MOOD:[^\]]+\]"
    r"|\[ROLL:[^\]]+\]|\[COMBAT_START:[^\]]+\]|\[COMBAT_END\]"
    r"|\[SECTION_COMPLETE\]|\[SKILL_CHECK:[^:]+:\d+\]"
    r"|\[OFF_SCRIPT(?::extended)?\])",
    re.IGNORECASE,
)


class ResponseParser:
    """Parses structured LLM responses into ``NarrativeResponse`` objects."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, raw_response: str) -> NarrativeResponse:
        """Extract markers from an LLM response string.

        If the response does not contain a ``[NARRATIVE]`` marker it is
        treated as a malformed response: the full text becomes the
        narrative and no mood or NPC lines are extracted.
        """
        if not _NARRATIVE_RE.search(raw_response):
            logger.warning("Malformed LLM response (no [NARRATIVE] marker)")
            return NarrativeResponse(narrative_text=raw_response)

        narrative_text = ""
        npc_lines: list[tuple[str, str]] = []
        mood_tag: Optional[MoodTag] = None

        # Split the response on markers, keeping the delimiters.
        parts = _ANY_MARKER_RE.split(raw_response)

        current_marker: Optional[str] = None
        for part in parts:
            stripped = part.strip()
            if not stripped:
                continue

            # Check if this part is a marker.
            if _ANY_MARKER_RE.fullmatch(stripped):
                current_marker = stripped

                # Some markers carry all their info in the tag itself
                # (no trailing content needed).
                if (m := _MOOD_RE.fullmatch(stripped)):
                    mood_tag = self._parse_mood(m.group(1).strip())
                continue

            # Process content that follows the current marker.
            if current_marker is None:
                continue

            if _NARRATIVE_RE.fullmatch(current_marker):
                narrative_text = self._clean_text(part)
            elif (m := _NPC_RE.fullmatch(current_marker)):
                npc_name = m.group(1).strip()
                dialogue = self._clean_text(part)
                if npc_name:
                    npc_lines.append((npc_name, dialogue))

        # Detect new markers from the raw response text.
        section_complete = bool(_SECTION_COMPLETE_RE.search(raw_response))

        skill_check: Optional[tuple[str, int]] = None
        skill_match = _SKILL_CHECK_RE.search(raw_response)
        if skill_match:
            skill_check = (skill_match.group(1).strip(), int(skill_match.group(2)))

        is_off_script = bool(_OFF_SCRIPT_RE.search(raw_response))
        is_off_script_extended = bool(_OFF_SCRIPT_EXTENDED_RE.search(raw_response))

        return NarrativeResponse(
            narrative_text=narrative_text,
            mood_tag=mood_tag,
            npc_lines=npc_lines,
            section_complete=section_complete,
            skill_check=skill_check,
            is_off_script=is_off_script,
            is_off_script_extended=is_off_script_extended,
        )

    def format(self, response: NarrativeResponse) -> str:
        """Serialize a ``NarrativeResponse`` back to the structured text format.

        The output is designed so that ``parse(format(r))`` produces an
        equivalent ``NarrativeResponse``.
        """
        sections: list[str] = []

        sections.append(f"[NARRATIVE]\n{response.narrative_text}")

        for npc_name, dialogue in response.npc_lines:
            sections.append(f"[NPC:{npc_name}]\n{dialogue}")

        if response.mood_tag is not None:
            sections.append(f"[MOOD:{response.mood_tag.value}]")

        if response.section_complete:
            sections.append("[SECTION_COMPLETE]")

        if response.skill_check is not None:
            skill_name, dc = response.skill_check
            sections.append(f"[SKILL_CHECK:{skill_name}:{dc}]")

        if response.is_off_script_extended:
            sections.append("[OFF_SCRIPT:extended]")
        elif response.is_off_script:
            sections.append("[OFF_SCRIPT]")

        return "\n\n".join(sections)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(text: str) -> str:
        """Strip leading/trailing whitespace from a content block."""
        return text.strip()

    @staticmethod
    def _parse_mood(value: str) -> Optional[MoodTag]:
        """Convert a mood string to a ``MoodTag`` enum, or ``None``.

        Falls back to fuzzy matching against known mood values so that
        minor LLM typos (e.g. ``exporation`` → ``exploration``) still
        resolve to a valid tag.
        """
        normalised = value.lower()
        try:
            return MoodTag(normalised)
        except ValueError:
            valid = [m.value for m in MoodTag]
            close = difflib.get_close_matches(normalised, valid, n=1, cutoff=0.75)
            if close:
                logger.info("Fuzzy-matched mood tag '%s' -> '%s'", value, close[0])
                return MoodTag(close[0])
            logger.warning("Unknown mood tag: %s", value)
            return None
