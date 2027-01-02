"""共用战斗动作。统一统计输入、检测红黄光和释放按住的键。"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from svhp.capture import CaptureError

from ..vision import detect_hilbert_defend_prompt

if TYPE_CHECKING:
    import numpy as np

    from svhp.capture import CapturedFrame
    from svhp.engine import BotContext

    from ..replay import CombatTrace

log = logging.getLogger("svhp")


class _Defended(Exception):
    """当前连招已被防御打断，交还主循环重新判断战况。"""


class Rotation(ABC):
    """每场战斗创建一个实例，先按顺序传入本轮已选卡，再逐次执行连招。"""

    key: str
    label: str

    def on_card(self, text: str) -> None:
        """可选。只处理会改变本角色战斗逻辑的卡片。"""

    @abstractmethod
    def step(self, combat: CombatActions) -> None:
        """执行一段连招。通过 combat 发出动作，成功防御会自动中断剩余动作。"""


@dataclass
class CombatActions:
    ctx: BotContext
    auto_defend: bool
    trace: CombatTrace | None = None
    round_no: int = 0
    simplified: bool = False
    last_e: float | None = None
    last_q: float | None = None

    @property
    def now(self) -> float:
        return self.ctx._clock()

    @property
    def image(self) -> np.ndarray:
        # 锁定、协战和防御轮询可能已取得更新的画面。
        frame = self.ctx.last_frame or self.ctx.grab()
        return frame.image

    def run_combo(self, rotation: Rotation) -> None:
        self.round_no += 1
        if self.trace is not None:
            self.trace.combo_rounds = self.round_no
        try:
            rotation.step(self)
        except _Defended:
            # 只结束这一段连招。F8、超时和抓帧异常继续向上传递。
            return

    def defend(self, frame: CapturedFrame) -> bool:
        if not self.auto_defend:
            return False
        prompt = detect_hilbert_defend_prompt(frame.image, self.ctx.ocr)
        if not prompt:
            return False
        self._counter(prompt)
        return True

    def _counter(self, prompt: str) -> None:
        cooldown = 0.0 if self.ctx.dry_run else 0.06
        if prompt == "dodge":
            if self.trace is not None:
                self.trace.dodges += 1
            log.info("希尔伯特旅馆：子弹时间红光 -> Shift 闪避")
            self.ctx.press("SHIFT", hold_s=0.035, cooldown_s=cooldown)
        else:
            if self.trace is not None:
                self.trace.parries += 1
            log.info("希尔伯特旅馆：子弹时间黄光 -> 右键化解")
            self._click("right", cooldown)
        self._click("left", 0.0 if self.ctx.dry_run else 0.08)

    def _poll(self, seconds: float) -> str | None:
        """只检查提示，确保长按动作先松键再反击。"""
        if seconds <= 0 or self.ctx.dry_run:
            return None
        if not self.auto_defend:
            self.ctx.sleep(seconds)
            return None
        deadline = self.now + seconds
        while True:
            self.ctx.check_stop()
            try:
                frame = self.ctx.grab()
            except CaptureError:
                pass
            else:
                prompt = detect_hilbert_defend_prompt(frame.image, self.ctx.ocr)
                if prompt:
                    return prompt
            remaining = deadline - self.now
            if remaining <= 0:
                return None
            self.ctx.sleep(min(0.016, remaining))

    def wait_or_defend(self, seconds: float) -> bool:
        prompt = self._poll(seconds)
        if not prompt:
            return False
        self._counter(prompt)
        return True

    def wait(self, seconds: float) -> None:
        if self.wait_or_defend(seconds):
            raise _Defended

    def _hold(self, down: Callable[[], None], up: Callable[[], None], seconds: float, *, dash: bool = False) -> None:
        if seconds <= 0:
            return
        self.ctx._guard_live_input()
        down()
        try:
            if dash:
                self.ctx.press("SHIFT", hold_s=0.035, cooldown_s=0.0)
            prompt = self._poll(seconds)
        finally:
            up()
        if prompt:
            self._counter(prompt)
            raise _Defended

    def _click(self, button: str, cooldown: float = 0.0) -> None:
        self.ctx.click_norm(0.5, 0.5, button=button, cooldown_s=cooldown, instant=True, hold_s=0.035)

    def basic(self, count: int = 1, *, gap: float = 0.12) -> None:
        for _ in range(count):
            self._click("left")
            if self.trace is not None:
                self.trace.basic_attacks += 1
            self.wait(gap)

    def heavy(self, seconds: float) -> None:
        if self.trace is not None:
            self.trace.heavy_attacks += 1
        backend = self.ctx.input
        if not hasattr(backend, "mouse_down") or not hasattr(backend, "mouse_up"):
            self.ctx.click_norm(0.5, 0.5, button="left", cooldown_s=0.0, instant=True, hold_s=seconds)
            return
        self._hold(lambda: backend.mouse_down(button="left"), lambda: backend.mouse_up(button="left"), seconds)

    def advance(self, seconds: float, *, dash: bool = False) -> None:
        backend = self.ctx.input
        self._hold(lambda: backend.key_down("W"), lambda: backend.key_up("W"), seconds, dash=dash)

    def evade(self, *, dodge: bool) -> None:
        if dodge:
            self.ctx.press("SHIFT", hold_s=0.04, cooldown_s=0.0)
        else:
            self._click("right")
        self.wait(0.12)

    def skill(self, *, hold: float = 0.0, after: float = 0.0) -> None:
        if hold > 0:
            # 复盘按起手计数，即便蓄力中途防御，也保留这次输入。
            if self.trace is not None:
                self.trace.e_casts += 1
            backend = self.ctx.input
            self._hold(lambda: backend.key_down("E"), lambda: backend.key_up("E"), hold)
        else:
            self.ctx.press("E", hold_s=0.04, cooldown_s=0.0)
            if self.trace is not None:
                self.trace.e_casts += 1
        self.last_e = self.now
        self.wait(after)

    def ultimate(self, *, after: float) -> None:
        self.ctx.press("Q", hold_s=0.04, cooldown_s=0.0)
        self.last_q = self.now
        if self.trace is not None:
            self.trace.mark_q_cast(self.last_q)
        self.wait(after)
