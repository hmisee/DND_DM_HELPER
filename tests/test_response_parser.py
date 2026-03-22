"""Unit tests for the ResponseParser class."""

import pytest

from src.models import MoodTag, NarrativeResponse
from src.response_parser import ResponseParser


@pytest.fixture
def parser() -> ResponseParser:
    return ResponseParser()


# ------------------------------------------------------------------
# parse() — well-formed responses
# ------------------------------------------------------------------


class TestParseWellFormed:
    """Tests for parsing well-formed LLM responses."""

    def test_narrative_only(self, parser: ResponseParser) -> None:
        raw = "[NARRATIVE]\nThe torchlight flickers."
        result = parser.parse(raw)
        assert result.narrative_text == "The torchlight flickers."
        assert result.mood_tag is None
        assert result.npc_lines == []

    def test_narrative_with_mood(self, parser: ResponseParser) -> None:
        raw = "[NARRATIVE]\nA dark corridor stretches ahead.\n\n[MOOD:mystery]"
        result = parser.parse(raw)
        assert result.narrative_text == "A dark corridor stretches ahead."
        assert result.mood_tag == MoodTag.MYSTERY

    def test_narrative_with_npc(self, parser: ResponseParser) -> None:
        raw = (
            "[NARRATIVE]\nYou enter the tavern.\n\n"
            '[NPC:Gundren]\n"Welcome, adventurers!"'
        )
        result = parser.parse(raw)
        assert result.narrative_text == "You enter the tavern."
        assert len(result.npc_lines) == 1
        assert result.npc_lines[0] == ("Gundren", '"Welcome, adventurers!"')

    def test_multiple_npcs(self, parser: ResponseParser) -> None:
        raw = (
            "[NARRATIVE]\nThe council gathers.\n\n"
            '[NPC:Elara]\n"We must act now."\n\n'
            '[NPC:Borin]\n"I agree."'
        )
        result = parser.parse(raw)
        assert len(result.npc_lines) == 2
        assert result.npc_lines[0][0] == "Elara"
        assert result.npc_lines[1][0] == "Borin"

    def test_full_response(self, parser: ResponseParser) -> None:
        raw = (
            "[NARRATIVE]\nThe torchlight flickers as you step into the ancient chamber...\n\n"
            '[NPC:Gundren]\n"Welcome, adventurers! I\'ve been expecting you."\n\n'
            "[MOOD:mystery]"
        )
        result = parser.parse(raw)
        assert "torchlight flickers" in result.narrative_text
        assert result.mood_tag == MoodTag.MYSTERY
        assert result.npc_lines[0][0] == "Gundren"

    def test_all_mood_tags(self, parser: ResponseParser) -> None:
        for mood in MoodTag:
            raw = f"[NARRATIVE]\nScene.\n\n[MOOD:{mood.value}]"
            result = parser.parse(raw)
            assert result.mood_tag == mood

    def test_unknown_mood_returns_none(self, parser: ResponseParser) -> None:
        raw = "[NARRATIVE]\nScene.\n\n[MOOD:unknown_mood]"
        result = parser.parse(raw)
        assert result.mood_tag is None

    def test_roll_marker_ignored_in_narrative(self, parser: ResponseParser) -> None:
        raw = "[NARRATIVE]\nRoll for initiative.\n\n[ROLL:1d20+5]"
        result = parser.parse(raw)
        assert result.narrative_text == "Roll for initiative."

    def test_combat_markers_ignored(self, parser: ResponseParser) -> None:
        raw = "[NARRATIVE]\nCombat begins!\n\n[COMBAT_START:goblin,orc]\n\n[COMBAT_END]"
        result = parser.parse(raw)
        assert result.narrative_text == "Combat begins!"


# ------------------------------------------------------------------
# parse() — malformed responses
# ------------------------------------------------------------------


class TestParseMalformed:
    """Malformed responses (no [NARRATIVE] marker) become plain narrative."""

    def test_plain_text(self, parser: ResponseParser) -> None:
        raw = "Just some plain text without markers."
        result = parser.parse(raw)
        assert result.narrative_text == raw
        assert result.mood_tag is None
        assert result.npc_lines == []

    def test_empty_string(self, parser: ResponseParser) -> None:
        result = parser.parse("")
        assert result.narrative_text == ""
        assert result.mood_tag is None
        assert result.npc_lines == []

    def test_only_mood_marker(self, parser: ResponseParser) -> None:
        raw = "[MOOD:combat]\nSome text."
        result = parser.parse(raw)
        assert result.narrative_text == raw
        assert result.mood_tag is None

    def test_only_npc_marker(self, parser: ResponseParser) -> None:
        raw = '[NPC:Gundren]\n"Hello!"'
        result = parser.parse(raw)
        assert result.narrative_text == raw
        assert result.mood_tag is None
        assert result.npc_lines == []


# ------------------------------------------------------------------
# format()
# ------------------------------------------------------------------


class TestFormat:
    """Tests for serializing NarrativeResponse back to structured text."""

    def test_narrative_only(self, parser: ResponseParser) -> None:
        resp = NarrativeResponse(narrative_text="A quiet room.")
        formatted = parser.format(resp)
        assert formatted == "[NARRATIVE]\nA quiet room."

    def test_with_mood(self, parser: ResponseParser) -> None:
        resp = NarrativeResponse(narrative_text="Scene.", mood_tag=MoodTag.COMBAT)
        formatted = parser.format(resp)
        assert "[NARRATIVE]\nScene." in formatted
        assert "[MOOD:combat]" in formatted

    def test_with_npc(self, parser: ResponseParser) -> None:
        resp = NarrativeResponse(
            narrative_text="Tavern.",
            npc_lines=[("Gundren", '"Hello!"')],
        )
        formatted = parser.format(resp)
        assert "[NPC:Gundren]" in formatted
        assert '"Hello!"' in formatted


# ------------------------------------------------------------------
# Round-trip: format → parse
# ------------------------------------------------------------------


class TestRoundTrip:
    """format(r) → parse should produce an equivalent NarrativeResponse."""

    def test_narrative_only_roundtrip(self, parser: ResponseParser) -> None:
        original = NarrativeResponse(narrative_text="The door creaks open.")
        result = parser.parse(parser.format(original))
        assert result.narrative_text == original.narrative_text
        assert result.mood_tag == original.mood_tag
        assert result.npc_lines == original.npc_lines

    def test_full_roundtrip(self, parser: ResponseParser) -> None:
        original = NarrativeResponse(
            narrative_text="You see a dragon.",
            mood_tag=MoodTag.DRAMATIC,
            npc_lines=[("Wizard", '"Run!"')],
        )
        result = parser.parse(parser.format(original))
        assert result.narrative_text == original.narrative_text
        assert result.mood_tag == original.mood_tag
        assert result.npc_lines == original.npc_lines
