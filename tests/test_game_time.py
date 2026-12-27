from __future__ import annotations

import numpy as np

from svhp.capture import BlackFrameError, CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext
from svhp.input import DryRunInput
from svhp.tasks.game_time import (
    ROI_MENU_CLOCK,
    ROI_TIME_CONFIRM,
    ROI_TIME_TARGET,
    ROI_TIME_TITLE,
    ensure_night_time_for_stamina,
    is_night_time,
    parse_clock_hm,
)
from svhp.tasks.nav import ROI_HUD_KEYS, ROI_MENU_REP, ROI_MENU_UNSTUCK
from svhp.vision import OcrBox


def _box(text: str, cx: int, cy: int, conf: float = 0.99) -> OcrBox:
    return OcrBox(text, conf, ((cx - 30, cy - 12), (cx + 30, cy - 12), (cx + 30, cy + 12), (cx - 30, cy + 12)))


def _fast_clock():
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))

    return _sleep, (lambda: now[0])


class _DummySource:
    def __init__(self) -> None:
        self._img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.black_frames = 0

    def grab(self) -> CapturedFrame:
        if self.black_frames > 0:
            self.black_frames -= 1
            raise BlackFrameError("时间流逝过场黑屏")
        return CapturedFrame(self._img, self._img, CanvasTransform((0, 0), (1920, 1080)), "fake")


def test_parse_clock_hm_and_night_window():
    assert parse_clock_hm([_box("1:22", 1474, 201)]) == (1, 22)
    assert parse_clock_hm([_box("1日后深夜 0:00", 714, 556)]) == (0, 0)
    assert parse_clock_hm([_box("次日 00:00", 986, 692)]) == (0, 0)
    assert parse_clock_hm([_box("23：59", 1580, 625)]) == (23, 59)
    assert parse_clock_hm([_box("无效99:88", 100, 100)]) is None

    # 深夜免调窗口：22:00 ~ 03:59
    for h in (22, 23, 0, 1, 2, 3):
        assert is_night_time(h, 0) is True
        assert is_night_time(h, 59) is True
    # 白天/黄昏需调时间：04:00 ~ 21:59
    for h in (4, 8, 12, 17, 21):
        assert is_night_time(h, 0) is False
        assert is_night_time(h, 59) is False


def test_ensure_night_time_skips_when_already_night():
    """Esc 菜单读取到 1:22（处于 22:00~03:59 深夜）时，直接跳过且零点击/零拖动。"""

    class _NightMenuOcr:
        def read(self, _img, *, roi=None, use_cache=None):
            if roi == ROI_MENU_REP:
                return [_box("声望", 960, 275)]
            if roi == ROI_MENU_UNSTUCK:
                return [_box("脱离卡死", 1560, 670)]
            if roi == ROI_MENU_CLOCK:
                return [_box("1:22", 1474, 201)]
            return []

    inp = DryRunInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_NightMenuOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = ensure_night_time_for_stamina(ctx)
    assert "1:22" in msg and "跳过" in msg
    assert inp.actions == []


def test_ensure_night_time_daytime_drag_overshoot_backtrack_and_confirm():
    """白天 14:20 触发调时间：向上拖过头到 2:00 后自动向下回退至 0:00，点击确认并容忍过场黑屏回大世界。"""
    src = _DummySource()
    sim = {"page": "hud", "target_h": 15, "up_drags": 0, "down_drags": 0}

    class _SimOcr:
        def read(self, _img, *, roi=None, use_cache=None):
            p = sim["page"]
            if p == "hud" and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            if p == "menu":
                if roi == ROI_MENU_REP:
                    return [_box("声望", 960, 275)]
                if roi == ROI_MENU_UNSTUCK:
                    return [_box("脱离卡死", 1560, 670)]
                if roi == ROI_MENU_CLOCK:
                    return [_box("14:20", 1474, 201)]
            if p == "time":
                if roi == ROI_TIME_TITLE:
                    return [_box("时间", 125, 66)]
                if roi == ROI_TIME_CONFIRM:
                    return [_box("确认", 1384, 988)]
                if roi == ROI_TIME_TARGET:
                    return [_box(f"{sim['target_h']}:00", 1580, 625)]
            return []

    class _SimInp(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "ESC" and sim["page"] == "hud":
                sim["page"] = "menu"

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if sim["page"] == "menu" and 1360 <= x <= 1600 and 150 <= y <= 250:
                sim["page"] = "time"
            elif sim["page"] == "time" and 1200 <= x <= 1600 and y >= 920:
                assert sim["target_h"] == 0, f"未对准 0:00 就点击确认: {sim['target_h']}"
                src.black_frames = 3  # 模拟时间流逝过场黑屏
                sim["page"] = "hud"

        def drag(self, x0: int, y0: int, x1: int, y1: int, *, duration_s: float = 0.35, steps: int = 12) -> None:
            super().drag(x0, y0, x1, y1, duration_s=duration_s, steps=steps)
            dy = y0 - y1  # 正值=向上拖（时间增加），负值=向下拖（回退减少）
            if dy > 0:
                sim["up_drags"] += 1
                # 第 1 次从 15 -> 20，第 2 次故意模拟用力过猛冲过 0:00 变成 2:00，测试自动回退
                if sim["up_drags"] == 1:
                    sim["target_h"] = 20
                else:
                    sim["target_h"] = 2
            else:
                sim["down_drags"] += 1
                # 向下回退：2 -> 0
                sim["target_h"] = max(0, sim["target_h"] - 2)

    inp = _SimInp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(src, ocr=_SimOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = ensure_night_time_for_stamina(ctx)
    assert "14:20" in msg and "0:00" in msg
    assert sim["up_drags"] == 2 and sim["down_drags"] == 1
    assert sim["page"] == "hud" and src.black_frames == 0
