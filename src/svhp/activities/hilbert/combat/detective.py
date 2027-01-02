"""侦探主控的弹药、重力势能识别与输出循环。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np

from svhp.config import REF_HEIGHT, REF_WIDTH

from .actions import CombatActions, Rotation

log = logging.getLogger("svhp")

DetectiveAction = Literal["A", "E", "hold", "advance", "Q"]
DetectiveCard = Literal["猎狼时节", "猎鹿时节"]
_BURST: tuple[DetectiveAction, ...] = ("E", "E", "A", "E")


def detective_card_from_text(text: str) -> DetectiveCard | None:
    """只读取已选礼宾卡，兼容卡名和描述被 OCR 分行。"""
    text = "".join(text.split())
    if "猎狼时节" in text or ("侦探" in text and "未释放蓄力射击" in text):
        return "猎狼时节"
    if "猎鹿时节" in text or ("侦探" in text and "更改为连续射击" in text):
        return "猎鹿时节"
    return None


@dataclass(frozen=True)
class DetectiveHud:
    ammo: int
    charged: bool
    q_ready: bool = False


def read_detective_hud(image: np.ndarray) -> DetectiveHud | None:
    """读取标准客户区下方的六枚斜弹标记及势能条，动画或遮挡时放弃判定。"""
    if image.shape != (REF_HEIGHT, REF_WIDTH, 3):
        return None
    # 弹药由左向右填充，亮白为有弹，深蓝为空槽。
    slots = np.array([image[964:969, x - 2:x + 3].mean(axis=(0, 1)) for x in range(811, 902, 18)])
    lit = slots.min(axis=1) > 165
    empty = (slots[:, 0] < 105) & (slots[:, 0] > slots[:, 1] + 8)
    if not (lit | empty).all() or (lit[1:] & ~lit[:-1]).any():
        return None
    # 同时检查势能条主体和右端，排除未满时移动的高亮光点。
    bar = image[982:987, 805:1120]
    bright = (bar[:, :, 0] > 185) & (bar[:, :, 1] > 115)
    # 条体应呈蓝紫色，过滤转场白屏与大面积高亮特效。
    if bar[:, :, 0].mean() <= bar[:, :, 1].mean() + 4:
        return None
    charged = bright.mean() > 0.93 and bright[:, -20:].mean() > 0.82
    # 冷却数字也呈白色，但只在图标中线。就绪的侦探剪影上下两端都会点亮。
    icon = image[952:998, 1729:1777].min(axis=2) > 203
    q_ready = icon[:10].sum() >= 24 and icon[-10:].sum() >= 24 and icon.sum() >= 200
    return DetectiveHud(int(lit.sum()), bool(charged), bool(q_ready))


@dataclass
class DetectiveRotation(Rotation):
    key = "detective"
    label = "侦探（主角 · EEA 补弹 + 长按 E 贯穿射击）"

    card: DetectiveCard | None = None
    burst_index: int = 0
    last_hold: float = -1e9
    last_advance: float = -1e9

    def on_card(self, text: str) -> None:
        picked = detective_card_from_text(text)
        if picked:
            self.card = picked

    def step(self, combat: CombatActions) -> None:
        hud = read_detective_hud(combat.image)
        action = self.choose(hud, combat.now, combat.last_q)
        log.debug("侦探 %s %s", hud, action)
        if action in ("A", "advance"):
            if action == "advance":
                combat.advance(0.25)
            combat.basic(gap=0.14)
        elif action == "hold":
            log.info("侦探：重力势能已满，长按 E 贯穿射击")
            combat.skill(hold=0.62, after=0.23)
        elif action == "Q":
            combat.ultimate(after=0.23)
        else:
            combat.skill(after=0.23)

    def choose(self, hud: DetectiveHud | None, now: float, last_q: float | None) -> DetectiveAction:
        """每次只规划下一次输入，打断后重新看资源，不连续盲发整套。"""
        if hud is None:
            self.burst_index = 0
            return "A"
        # 猎狼依赖持续不放蓄力射击，猎鹿会把技能替换为连射并自动补弹。
        if self.card is None and hud.charged and now - self.last_hold >= 1.6:
            self.burst_index = 0
            self.last_hold = now
            return "hold"
        if hud.q_ready and (last_q is None or now - last_q >= 3.0):
            self.burst_index = 0
            return "Q"
        if self.card == "猎鹿时节" and hud.ammo:
            return "E"
        # 起手至少三发。连段中允许用最后一发接第三段，避免刚补弹就反复打第一段。
        if not hud.ammo or (self.burst_index == 0 and hud.ammo < 3):
            self.burst_index = 0
            if now - self.last_advance >= 2.0:
                self.last_advance = now
                return "advance"
            return "A"
        action = _BURST[self.burst_index]
        self.burst_index = (self.burst_index + 1) % len(_BURST)
        return action
