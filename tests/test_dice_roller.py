"""Unit tests for the DiceRoller class."""

import pytest

from src.dice_roller import DiceRoller
from src.errors import DiceNotationError
from src.models import DiceResult


@pytest.fixture
def roller():
    return DiceRoller()


class TestParseNotation:
    """Tests for _parse_notation static method."""

    def test_simple_notation(self):
        assert DiceRoller._parse_notation("1d20") == (1, 20, 0)

    def test_positive_modifier(self):
        assert DiceRoller._parse_notation("2d6+3") == (2, 6, 3)

    def test_negative_modifier(self):
        assert DiceRoller._parse_notation("3d8-2") == (3, 8, -2)

    def test_large_dice(self):
        assert DiceRoller._parse_notation("1d100") == (1, 100, 0)

    def test_whitespace_stripped(self):
        assert DiceRoller._parse_notation("  1d20+5  ") == (1, 20, 5)

    def test_case_insensitive(self):
        assert DiceRoller._parse_notation("2D6+1") == (2, 6, 1)

    def test_invalid_empty_string(self):
        with pytest.raises(DiceNotationError):
            DiceRoller._parse_notation("")

    def test_invalid_no_d(self):
        with pytest.raises(DiceNotationError):
            DiceRoller._parse_notation("20")

    def test_invalid_garbage(self):
        with pytest.raises(DiceNotationError):
            DiceRoller._parse_notation("abc")

    def test_invalid_zero_dice(self):
        with pytest.raises(DiceNotationError):
            DiceRoller._parse_notation("0d6")

    def test_invalid_zero_sides(self):
        with pytest.raises(DiceNotationError):
            DiceRoller._parse_notation("1d0")


class TestRoll:
    """Tests for the roll method."""

    def test_roll_returns_dice_result(self, roller):
        result = roller.roll("1d20")
        assert isinstance(result, DiceResult)

    def test_roll_correct_number_of_dice(self, roller):
        result = roller.roll("3d6")
        assert len(result.individual_rolls) == 3

    def test_roll_values_in_range(self, roller):
        result = roller.roll("5d8+2")
        for r in result.individual_rolls:
            assert 1 <= r <= 8

    def test_roll_modifier_applied(self, roller):
        result = roller.roll("1d6+10")
        assert result.modifier == 10
        assert result.total == sum(result.individual_rolls) + 10

    def test_roll_negative_modifier(self, roller):
        result = roller.roll("2d6-3")
        assert result.modifier == -3
        assert result.total == sum(result.individual_rolls) - 3

    def test_roll_no_modifier(self, roller):
        result = roller.roll("1d20")
        assert result.modifier == 0
        assert result.total == sum(result.individual_rolls)

    def test_roll_notation_preserved(self, roller):
        result = roller.roll("2d6+3")
        assert result.notation == "2d6+3"

    def test_roll_invalid_notation_raises(self, roller):
        with pytest.raises(DiceNotationError):
            roller.roll("invalid")


class TestConvenienceMethods:
    """Tests for roll_initiative and roll_attack."""

    def test_initiative_positive_modifier(self, roller):
        result = roller.roll_initiative(5)
        assert len(result.individual_rolls) == 1
        assert 1 <= result.individual_rolls[0] <= 20
        assert result.modifier == 5

    def test_initiative_negative_modifier(self, roller):
        result = roller.roll_initiative(-2)
        assert result.modifier == -2

    def test_initiative_zero_modifier(self, roller):
        result = roller.roll_initiative(0)
        assert result.modifier == 0

    def test_attack_positive_modifier(self, roller):
        result = roller.roll_attack(3)
        assert len(result.individual_rolls) == 1
        assert 1 <= result.individual_rolls[0] <= 20
        assert result.modifier == 3

    def test_attack_negative_modifier(self, roller):
        result = roller.roll_attack(-1)
        assert result.modifier == -1

    def test_attack_zero_modifier(self, roller):
        result = roller.roll_attack(0)
        assert result.modifier == 0
