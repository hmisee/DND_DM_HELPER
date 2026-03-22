"""Tests for shared data models."""

from src.models import (
    AssembledPrompt,
    CampaignLoadResult,
    Combatant,
    CombatState,
    DiceResult,
    MoodTag,
    NarrativeResponse,
    Session,
    Transcript,
)


class TestMoodTag:
    def test_all_values_exist(self):
        assert MoodTag.COMBAT.value == "combat"
        assert MoodTag.TAVERN.value == "tavern"
        assert MoodTag.EXPLORATION.value == "exploration"
        assert MoodTag.MYSTERY.value == "mystery"
        assert MoodTag.DRAMATIC.value == "dramatic"
        assert MoodTag.CALM.value == "calm"

    def test_enum_count(self):
        assert len(MoodTag) == 6


class TestTranscript:
    def test_creation(self):
        t = Transcript(text="hello", duration_seconds=1.5, confidence=0.95)
        assert t.text == "hello"
        assert t.duration_seconds == 1.5
        assert t.confidence == 0.95


class TestCampaignLoadResult:
    def test_success(self):
        r = CampaignLoadResult(success=True, chunks_indexed=10)
        assert r.success is True
        assert r.chunks_indexed == 10
        assert r.error is None

    def test_failure(self):
        r = CampaignLoadResult(success=False, chunks_indexed=0, error="File not found")
        assert r.success is False
        assert r.error == "File not found"


class TestAssembledPrompt:
    def _make_prompt(self, **kwargs):
        defaults = {
            "system_prompt": "You are a DM.",
            "session_summary": "The party entered a cave.",
            "retrieved_chunks": ["Chunk about goblins.", "Chunk about treasure."],
            "player_transcript": "I search for traps.",
        }
        defaults.update(kwargs)
        return AssembledPrompt(**defaults)

    def test_to_text_contains_all_sections(self):
        prompt = self._make_prompt()
        text = prompt.to_text(token_limit=4096)
        assert "[SYSTEM]" in text
        assert "You are a DM." in text
        assert "[SUMMARY]" in text
        assert "The party entered a cave." in text
        assert "[CONTEXT]" in text
        assert "Chunk about goblins." in text
        assert "[PLAYER]" in text
        assert "I search for traps." in text

    def test_to_text_respects_token_limit(self):
        # With a very small token limit, the output should be truncated.
        prompt = self._make_prompt(
            session_summary="A" * 5000,
            retrieved_chunks=["B" * 5000],
        )
        text = prompt.to_text(token_limit=100)
        # 100 tokens ≈ 400 chars
        assert len(text) <= 400

    def test_to_text_empty_summary(self):
        prompt = self._make_prompt(session_summary="")
        text = prompt.to_text(token_limit=4096)
        assert "[SUMMARY]" not in text
        assert "[SYSTEM]" in text
        assert "[PLAYER]" in text

    def test_to_text_empty_chunks(self):
        prompt = self._make_prompt(retrieved_chunks=[])
        text = prompt.to_text(token_limit=4096)
        assert "[CONTEXT]" not in text

    def test_to_text_drops_chunks_when_over_budget(self):
        # Large chunks that won't all fit in a small budget.
        chunks = [f"Chunk {i} " + "x" * 200 for i in range(10)]
        prompt = self._make_prompt(retrieved_chunks=chunks, session_summary="")
        text = prompt.to_text(token_limit=200)  # 800 chars
        # Should include system + player + some chunks, not all 10.
        included = sum(1 for i in range(10) if f"Chunk {i}" in text)
        assert included < 10


class TestNarrativeResponse:
    def test_defaults(self):
        r = NarrativeResponse(narrative_text="The door opens.")
        assert r.mood_tag is None
        assert r.npc_lines == []

    def test_with_npc_lines(self):
        r = NarrativeResponse(
            narrative_text="You enter the tavern.",
            mood_tag=MoodTag.TAVERN,
            npc_lines=[("Barkeep", "What'll it be?")],
        )
        assert r.npc_lines[0] == ("Barkeep", "What'll it be?")


class TestSession:
    def test_defaults(self):
        s = Session(session_id="abc", campaign_id="strahd")
        assert s.summary == ""
        assert s.is_active is True


class TestCombatant:
    def test_defaults(self):
        c = Combatant(name="Goblin", hit_points=7, max_hit_points=7, armor_class=15)
        assert c.initiative == 0
        assert c.is_player is False
        assert c.conditions == []
        assert c.is_defeated is False


class TestCombatState:
    def _make_state(self):
        combatants = [
            Combatant(name="Fighter", hit_points=40, max_hit_points=40, armor_class=18, initiative=15, is_player=True),
            Combatant(name="Goblin", hit_points=7, max_hit_points=7, armor_class=15, initiative=10),
            Combatant(name="Dead Orc", hit_points=0, max_hit_points=15, armor_class=13, initiative=5, is_defeated=True),
        ]
        return CombatState(combatants=combatants, current_turn_index=0, round_number=1, is_active=True)

    def test_active_combatant(self):
        state = self._make_state()
        assert state.active_combatant().name == "Fighter"

    def test_active_combatant_second_turn(self):
        state = self._make_state()
        state.current_turn_index = 1
        assert state.active_combatant().name == "Goblin"

    def test_to_context_string_contains_active_combatants(self):
        state = self._make_state()
        text = state.to_context_string()
        assert "Fighter" in text
        assert "40/40 HP" in text
        assert "Goblin" in text
        assert "7/7 HP" in text

    def test_to_context_string_excludes_defeated(self):
        state = self._make_state()
        text = state.to_context_string()
        # Dead Orc should not appear in the HP listing.
        lines = text.split("\n")
        hp_lines = [l for l in lines if "HP" in l]
        assert not any("Dead Orc" in l for l in hp_lines)

    def test_to_context_string_shows_round(self):
        state = self._make_state()
        text = state.to_context_string()
        assert "Round 1" in text

    def test_to_context_string_shows_current_turn(self):
        state = self._make_state()
        text = state.to_context_string()
        assert "Current turn: Fighter" in text


class TestDiceResult:
    def test_creation(self):
        r = DiceResult(notation="2d6+3", individual_rolls=[4, 5], modifier=3, total=12)
        assert r.total == 12
        assert len(r.individual_rolls) == 2
