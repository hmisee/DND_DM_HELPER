"""Tests for the CombatTracker class."""

from unittest.mock import MagicMock, patch

import pytest

from src.combat_tracker import CombatTracker
from src.dice_roller import DiceRoller
from src.errors import CombatError
from src.models import Combatant, DiceResult


def _make_combatant(name: str, hp: int = 20, ac: int = 15, is_player: bool = False) -> Combatant:
    return Combatant(name=name, hit_points=hp, max_hit_points=hp, armor_class=ac, is_player=is_player)


class TestStartCombat:
    def test_rolls_initiative_and_sorts_descending(self):
        roller = DiceRoller()
        # Patch roll_initiative to return deterministic values.
        results = iter([
            DiceResult(notation="1d20+0", individual_rolls=[10], modifier=0, total=10),
            DiceResult(notation="1d20+0", individual_rolls=[18], modifier=0, total=18),
            DiceResult(notation="1d20+0", individual_rolls=[5], modifier=0, total=5),
        ])
        roller.roll_initiative = MagicMock(side_effect=results)

        tracker = CombatTracker(dice_roller=roller)
        combatants = [_make_combatant("A"), _make_combatant("B"), _make_combatant("C")]
        tracker.start_combat(combatants)

        state = tracker.get_state()
        initiatives = [c.initiative for c in state.combatants]
        assert initiatives == [18, 10, 5]
        assert state.combatants[0].name == "B"
        assert state.round_number == 1
        assert state.is_active is True

    def test_raises_if_already_active(self):
        tracker = CombatTracker()
        combatants = [_make_combatant("A")]
        with patch.object(DiceRoller, "roll_initiative", return_value=DiceResult("1d20+0", [10], 0, 10)):
            tracker.start_combat(combatants)
            with pytest.raises(CombatError, match="already active"):
                tracker.start_combat(combatants)

    def test_raises_on_empty_combatants(self):
        tracker = CombatTracker()
        with pytest.raises(CombatError, match="no combatants"):
            tracker.start_combat([])


class TestNextTurn:
    def _start_tracker(self, names: list[str]) -> CombatTracker:
        """Helper: start combat with deterministic descending initiative."""
        roller = DiceRoller()
        results = [
            DiceResult("1d20+0", [20 - i], 0, 20 - i) for i in range(len(names))
        ]
        roller.roll_initiative = MagicMock(side_effect=results)
        tracker = CombatTracker(dice_roller=roller)
        tracker.start_combat([_make_combatant(n) for n in names])
        return tracker

    def test_advances_through_order(self):
        tracker = self._start_tracker(["A", "B", "C"])
        # Initial turn is index 0 (A). next_turn should go to B then C.
        assert tracker.next_turn().name == "B"
        assert tracker.next_turn().name == "C"

    def test_wraps_around_and_increments_round(self):
        tracker = self._start_tracker(["A", "B"])
        assert tracker.get_state().round_number == 1
        tracker.next_turn()  # B
        turn = tracker.next_turn()  # wraps to A, round 2
        assert turn.name == "A"
        assert tracker.get_state().round_number == 2

    def test_skips_defeated_combatants(self):
        tracker = self._start_tracker(["A", "B", "C"])
        # Defeat B (index 1)
        tracker.apply_damage("B", 20)
        turn = tracker.next_turn()
        assert turn.name == "C"

    def test_raises_outside_combat(self):
        tracker = CombatTracker()
        with pytest.raises(CombatError, match="not active"):
            tracker.next_turn()


class TestApplyDamage:
    def _start_tracker(self) -> CombatTracker:
        roller = DiceRoller()
        roller.roll_initiative = MagicMock(
            return_value=DiceResult("1d20+0", [10], 0, 10)
        )
        tracker = CombatTracker(dice_roller=roller)
        tracker.start_combat([_make_combatant("Goblin", hp=10)])
        return tracker

    def test_reduces_hp(self):
        tracker = self._start_tracker()
        result = tracker.apply_damage("Goblin", 3)
        assert result.hit_points == 7
        assert result.is_defeated is False

    def test_marks_defeated_at_zero(self):
        tracker = self._start_tracker()
        result = tracker.apply_damage("Goblin", 10)
        assert result.hit_points == 0
        assert result.is_defeated is True

    def test_hp_does_not_go_below_zero(self):
        tracker = self._start_tracker()
        result = tracker.apply_damage("Goblin", 999)
        assert result.hit_points == 0
        assert result.is_defeated is True

    def test_raises_for_unknown_target(self):
        tracker = self._start_tracker()
        with pytest.raises(CombatError, match="not found"):
            tracker.apply_damage("Dragon", 5)

    def test_raises_outside_combat(self):
        tracker = CombatTracker()
        with pytest.raises(CombatError, match="not active"):
            tracker.apply_damage("Goblin", 5)

    def test_raises_for_negative_damage(self):
        tracker = self._start_tracker()
        with pytest.raises(CombatError, match="non-negative"):
            tracker.apply_damage("Goblin", -1)


class TestEndCombat:
    def test_resets_state(self):
        roller = DiceRoller()
        roller.roll_initiative = MagicMock(
            return_value=DiceResult("1d20+0", [10], 0, 10)
        )
        tracker = CombatTracker(dice_roller=roller)
        tracker.start_combat([_make_combatant("A")])
        assert tracker.is_in_combat() is True

        tracker.end_combat()
        assert tracker.is_in_combat() is False

    def test_raises_outside_combat(self):
        tracker = CombatTracker()
        with pytest.raises(CombatError, match="not active"):
            tracker.end_combat()


class TestGetStateAndIsInCombat:
    def test_is_in_combat_false_initially(self):
        tracker = CombatTracker()
        assert tracker.is_in_combat() is False

    def test_get_state_raises_outside_combat(self):
        tracker = CombatTracker()
        with pytest.raises(CombatError, match="not active"):
            tracker.get_state()

    def test_get_state_returns_snapshot(self):
        roller = DiceRoller()
        roller.roll_initiative = MagicMock(
            return_value=DiceResult("1d20+0", [15], 0, 15)
        )
        tracker = CombatTracker(dice_roller=roller)
        tracker.start_combat([_make_combatant("Hero", hp=30)])

        state = tracker.get_state()
        assert state.is_active is True
        assert state.round_number == 1
        assert len(state.combatants) == 1
        assert state.combatants[0].name == "Hero"
