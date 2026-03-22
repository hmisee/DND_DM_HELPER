"""Combat encounter management for the Dungeon Master AI."""

from src.dice_roller import DiceRoller
from src.errors import CombatError
from src.models import Combatant, CombatRoundAction, CombatRoundSummary, CombatState


class CombatTracker:
    """Manages combat state including initiative order, HP, and turn progression."""

    def __init__(self, dice_roller: DiceRoller | None = None) -> None:
        self._dice_roller = dice_roller or DiceRoller()
        self._initiative_order: list[Combatant] = []
        self._current_turn: int = 0
        self._round_number: int = 0
        self._active: bool = False

    def start_combat(self, combatants: list[Combatant]) -> None:
        """Roll initiative for each combatant and begin combat.

        Player combatants with a pre-set initiative (is_player=True and
        initiative > 0) keep their reported value. All other combatants
        have initiative rolled via the DiceRoller.

        Args:
            combatants: The participants in this encounter.

        Raises:
            CombatError: If combat is already active or no combatants provided.
        """
        if self._active:
            raise CombatError("Combat is already active")
        if not combatants:
            raise CombatError("Cannot start combat with no combatants")

        for combatant in combatants:
            if combatant.is_player and combatant.initiative > 0:
                # Preserve player-reported initiative.
                continue
            result = self._dice_roller.roll_initiative()
            combatant.initiative = result.total

        # Sort descending by initiative.
        self._initiative_order = sorted(
            combatants, key=lambda c: c.initiative, reverse=True
        )
        self._current_turn = 0
        self._round_number = 1
        self._active = True

    def next_turn(self) -> Combatant:
        """Advance to the next non-defeated combatant.

        Wraps around to the beginning of the initiative order and increments
        the round number when a full cycle completes.

        Returns:
            The combatant whose turn it now is.

        Raises:
            CombatError: If combat is not active or all combatants are defeated.
        """
        if not self._active:
            raise CombatError("Cannot advance turn: combat is not active")

        active_combatants = [c for c in self._initiative_order if not c.is_defeated]
        if not active_combatants:
            raise CombatError("All combatants are defeated")

        # Move to the next index, wrapping around.
        total = len(self._initiative_order)
        start = self._current_turn
        for i in range(1, total + 1):
            idx = (start + i) % total
            if idx == 0 and i > 0:
                self._round_number += 1
            if not self._initiative_order[idx].is_defeated:
                self._current_turn = idx
                return self._initiative_order[idx]

        # Should not reach here given the active_combatants check above.
        raise CombatError("All combatants are defeated")  # pragma: no cover

    def apply_damage(self, target: str, amount: int) -> Combatant:
        """Apply damage to a combatant by name.

        Reduces HP by *amount* (minimum 0). Marks the combatant as defeated
        when HP reaches 0.

        Args:
            target: The name of the combatant to damage.
            amount: The amount of damage to apply (must be positive).

        Returns:
            The updated combatant.

        Raises:
            CombatError: If combat is not active, target not found, or amount invalid.
        """
        if not self._active:
            raise CombatError("Cannot apply damage: combat is not active")
        if amount < 0:
            raise CombatError("Damage amount must be non-negative")

        for combatant in self._initiative_order:
            if combatant.name == target:
                combatant.hit_points = max(0, combatant.hit_points - amount)
                if combatant.hit_points == 0:
                    combatant.is_defeated = True
                return combatant

        raise CombatError(f"Combatant '{target}' not found")

    def end_combat(self) -> None:
        """End the current combat encounter and reset state.

        Raises:
            CombatError: If combat is not active.
        """
        if not self._active:
            raise CombatError("Combat is not active")

        self._initiative_order = []
        self._current_turn = 0
        self._round_number = 0
        self._active = False

    def get_state(self) -> CombatState:
        """Return a snapshot of the current combat state.

        Returns:
            A :class:`CombatState` reflecting the current encounter.

        Raises:
            CombatError: If combat is not active.
        """
        if not self._active:
            raise CombatError("Cannot get state: combat is not active")

        return CombatState(
            combatants=list(self._initiative_order),
            current_turn_index=self._current_turn,
            round_number=self._round_number,
            is_active=self._active,
        )

    def resolve_attack(self, attacker: str, target: str) -> CombatRoundAction:
        """Resolve an attack from one combatant against another.

        Rolls 1d20 + attacker's attack_bonus, compares against target's AC.
        On a hit, rolls attacker's damage_notation and applies damage.

        Args:
            attacker: Name of the attacking combatant.
            target: Name of the target combatant.

        Returns:
            A CombatRoundAction with all fields populated.

        Raises:
            CombatError: If combat is not active or combatant names not found.
        """
        if not self._active:
            raise CombatError("Cannot resolve attack: combat is not active")

        attacker_combatant = None
        target_combatant = None
        for c in self._initiative_order:
            if c.name == attacker:
                attacker_combatant = c
            if c.name == target:
                target_combatant = c

        if attacker_combatant is None:
            raise CombatError(f"Attacker '{attacker}' not found")
        if target_combatant is None:
            raise CombatError(f"Target '{target}' not found")

        attack_result = self._dice_roller.roll_attack(attacker_combatant.attack_bonus)
        hit = attack_result.total >= target_combatant.armor_class

        damage_total = None
        if hit:
            damage_result = self._dice_roller.roll(attacker_combatant.damage_notation)
            damage_total = damage_result.total
            self.apply_damage(target, damage_total)

        description = (
            f"{attacker} attacks {target} with a roll of {attack_result.total} "
            f"vs AC {target_combatant.armor_class}: "
            f"{'hit' if hit else 'miss'}"
        )
        if hit and damage_total is not None:
            description += f" for {damage_total} damage"

        return CombatRoundAction(
            actor=attacker_combatant.name,
            action_type="attack",
            target=target_combatant.name,
            attack_roll=attack_result.total,
            hit=hit,
            damage_roll=damage_total,
            description=description,
        )

    def build_round_summary(self, actions: list[CombatRoundAction]) -> CombatRoundSummary:
        """Assemble a structured summary of one combat round.

        Args:
            actions: The list of actions taken during this round.

        Returns:
            A CombatRoundSummary with round number, actions, and combatant status.

        Raises:
            CombatError: If combat is not active.
        """
        if not self._active:
            raise CombatError("Cannot build round summary: combat is not active")

        combatant_status = [
            (c.name, c.hit_points, c.max_hit_points)
            for c in self._initiative_order
            if not c.is_defeated
        ]

        return CombatRoundSummary(
            round_number=self._round_number,
            actions=actions,
            combatant_status=combatant_status,
        )

    def is_in_combat(self) -> bool:
        """Return whether a combat encounter is currently active."""
        return self._active
