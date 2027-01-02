"""通用与重击主控的连招。"""

from .actions import CombatActions, Rotation


class General(Rotation):
    key = "general"
    label = "通用主控（普攻 + E/Q 常规循环）"

    def step(self, combat: CombatActions) -> None:
        if combat.simplified:
            combat.basic(3)
            if combat.round_no % 8 == 0:
                combat.skill(after=0.15)
            if combat.round_no % 6 == 0:
                combat.ultimate(after=0.60)
        else:
            combat.skill(after=0.16)
            combat.basic(4)
            combat.evade(dodge=combat.round_no % 2 == 0)
            if combat.round_no % 3 == 0:
                combat.ultimate(after=0.60)


class HeavyLoop(Rotation):
    key = "heavy_loop"
    label = "重击型主控（3A + 长按重击 + E/Q 循环）"

    def step(self, combat: CombatActions) -> None:
        if combat.round_no % 2 == 0:
            combat.advance(0.24)
        combat.basic(3)
        combat.heavy(0.55)
        if combat.round_no % 3 == 0:
            combat.skill(after=0.14)
        if combat.round_no % 5 == 0:
            combat.ultimate(after=0.55)
