"""灰姑娘的淬火、齐射和近战循环。"""

import logging

from .actions import CombatActions, Rotation

log = logging.getLogger("svhp")


class Cinderella(Rotation):
    key = "cinderella"
    label = "灰姑娘（高覆盖平A+重击；开Q 22s 锁防提前退出，不乱按E）"

    def step(self, combat: CombatActions) -> None:
        in_quench = combat.last_q is not None and combat.now - combat.last_q < 22.0
        if combat.round_no % 2 == 0:
            combat.advance(0.35)
        combat.basic(6)
        combat.heavy(0.48)
        # 齐射会后跃，限制频率并立即冲回近战距离。
        if combat.last_e is None or combat.now - combat.last_e >= 10.0:
            combat.skill()
            combat.advance(0.45, dash=True)
        if in_quench:
            combat.wait(0.08)
        elif combat.round_no >= 2 and (combat.last_q is None or combat.now - combat.last_q >= 24.0):
            log.info("希尔伯特旅馆：灰姑娘开启大招 Q，锁定 22s 淬火「6A + 重击 + 10s E 齐射后冲回」循环（防提前二段Q）")
            combat.ultimate(after=0.45)
