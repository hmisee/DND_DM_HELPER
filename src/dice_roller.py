"""Dice rolling subsystem for the Dungeon Master AI."""

import random
import re

from src.errors import DiceNotationError
from src.models import DiceResult


class DiceRoller:
    """Handles all randomized dice rolls using standard dice notation."""

    _NOTATION_RE = re.compile(r"^(\d*)d(\d+)([+-]\d+)?$", re.IGNORECASE)

    @staticmethod
    def _parse_notation(notation: str) -> tuple[int, int, int]:
        """Parse standard dice notation ``NdS+M`` into (num_dice, sides, modifier).

        Args:
            notation: A string like ``"2d6+3"``, ``"1d20-1"``, or ``"1d20"``.

        Returns:
            A tuple of (number_of_dice, sides, modifier).

        Raises:
            DiceNotationError: If *notation* does not match the expected format
                or contains non-positive values for dice count / sides.
        """
        match = DiceRoller._NOTATION_RE.match(notation.strip())
        if not match:
            raise DiceNotationError(notation)

        num_dice = int(match.group(1)) if match.group(1) else 1
        sides = int(match.group(2))
        modifier = int(match.group(3)) if match.group(3) else 0

        if num_dice < 1 or sides < 1:
            raise DiceNotationError(notation)

        return num_dice, sides, modifier

    def roll(self, notation: str) -> DiceResult:
        """Roll dice according to standard notation and return the result.

        Args:
            notation: Dice notation string (e.g. ``"2d6+3"``).

        Returns:
            A :class:`DiceResult` with individual rolls, modifier, and total.

        Raises:
            DiceNotationError: If the notation is invalid.
        """
        num_dice, sides, modifier = self._parse_notation(notation)

        individual_rolls = [random.randint(1, sides) for _ in range(num_dice)]
        total = sum(individual_rolls) + modifier

        return DiceResult(
            notation=notation.strip(),
            individual_rolls=individual_rolls,
            modifier=modifier,
            total=total,
        )

    def roll_initiative(self, modifier: int = 0) -> DiceResult:
        """Roll initiative (1d20 + modifier).

        Args:
            modifier: The initiative modifier to add to the roll.

        Returns:
            A :class:`DiceResult` for the initiative roll.
        """
        notation = f"1d20+{modifier}" if modifier >= 0 else f"1d20{modifier}"
        return self.roll(notation)

    def roll_attack(self, modifier: int = 0) -> DiceResult:
        """Roll an attack (1d20 + modifier).

        Args:
            modifier: The attack modifier to add to the roll.

        Returns:
            A :class:`DiceResult` for the attack roll.
        """
        notation = f"1d20+{modifier}" if modifier >= 0 else f"1d20{modifier}"
        return self.roll(notation)
