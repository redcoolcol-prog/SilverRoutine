from __future__ import annotations

import numpy as np

from svhp.capture import CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext
from svhp.input import DryRunInput
from svhp.tasks.combat_setup import (
    COMBAT_TAB_NORM,
    ROI_SETTINGS_LABELS,
    ROI_SETTINGS_TITLE,
    ROI_SETTINGS_VALUES,
    detect_settings_tab,
    ensure_simplified_combat_settings,
    read_visible_setting_rows,
)
from svhp.tasks.nav import MENU_SHORTCUTS, ROI_HUD_KEYS, ROI_MENU_REP, ROI_MENU_UNSTUCK
from svhp.vision import OcrBox


class _DummySource:
    def __init__(self) -> None:
        self._img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def grab(self) -> CapturedFrame:
        return CapturedFrame(self._img, self._img, CanvasTransform((0, 0), (1920, 1080)), "fake")


def _fast_clock():
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))

    return _sleep, (lambda: now[0])


def _box(text: str, cx: int, cy: int, conf: float = 0.99) -> OcrBox:
    return OcrBox(text, conf, ((cx - 40, cy - 14), (cx + 40, cy - 14), (cx + 40, cy + 14), (cx - 40, cy + 14)))


def test_simplified_combat_enables_missing_items_including_after_scroll():
    """模拟首次用户：操作模式=经典模式、辅助化解=关、滚屏后自动释放切人=关 -> 自动切简化模式并全部开启。"""
    state = {
        "page": "hud",
        "scrolled": False,
        "dropdown": None,  # (item_name, anchor_y)
        "values": {
            "操作模式": "经典模式",
            "辅助化解": "关",
            "进攻辅助": "开",
            "自动释放处决": "开",
            "自动释放大招": "开",
            "自动释放切人": "关",
        },
    }

    top_rows = [
        ("操作模式", 545),
        ("辅助化解", 643),
        ("进攻辅助", 740),
        ("自动释放处决", 837),
        ("自动释放大招", 934),
    ]
    bot_rows = [
        ("进攻辅助", 140),
        ("自动释放处决", 232),
        ("自动释放大招", 330),
        ("自动释放切人", 427),
    ]

    class _Ocr:
        def read(self, _img, *, roi=None):
            p = state["page"]
            if p == "hud" and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            if p == "menu":
                if roi == ROI_MENU_REP:
                    return [_box("声望", 960, 275)]
                if roi == ROI_MENU_UNSTUCK:
                    return [_box("脱离卡死", 1560, 670)]
            if p == "settings_video" and roi == ROI_SETTINGS_TITLE:
                return [_box("设置", 128, 49), _box("图像", 134, 76)]
            if p == "settings_combat":
                if roi == ROI_SETTINGS_TITLE:
                    return [_box("设置", 129, 49), _box("战斗", 134, 78)]
                cur_rows = bot_rows if state["scrolled"] else top_rows
                if roi == ROI_SETTINGS_LABELS:
                    return [_box(name, 140, y) for name, y in cur_rows]
                if roi == ROI_SETTINGS_VALUES:
                    return [_box(state["values"][name], 1630, y) for name, y in cur_rows]
                # 展开的下拉列表 ROI
                if state["dropdown"] is not None and roi is not None and roi[0] >= 0.70:
                    item_name, ay = state["dropdown"]
                    if item_name == "操作模式":
                        return [_box("经典模式", 1630, ay), _box("简化模式", 1630, ay + 55)]
                    return [_box("关", 1630, ay), _box("开", 1630, ay + 55)]
            return []

    class _Inp(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "ESC":
                if state["page"] == "hud":
                    state["page"] = "menu"
                elif state["page"] in ("settings_video", "settings_combat"):
                    state["page"] = "menu"
                elif state["page"] == "menu":
                    state["page"] = "hud"

        def scroll(self, x: int, y: int, clicks: int) -> None:
            super().scroll(x, y, clicks)
            if state["page"] == "settings_combat" and clicks < 0:
                state["scrolled"] = True

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            p = state["page"]
            if p == "menu":
                gx = int(MENU_SHORTCUTS["settings"][0] * 1920)
                if abs(x - gx) <= 25:
                    state["page"] = "settings_video"
            elif p == "settings_video":
                tx = int(COMBAT_TAB_NORM[0] * 1920)
                if abs(x - tx) <= 25 and y <= 120:
                    state["page"] = "settings_combat"
            elif p == "settings_combat":
                if state["dropdown"] is not None:
                    item_name, ay = state["dropdown"]
                    if abs(y - (ay + 55)) <= 20:
                        state["values"][item_name] = "简化模式" if item_name == "操作模式" else "开"
                    state["dropdown"] = None
                    return
                cur_rows = bot_rows if state["scrolled"] else top_rows
                for name, ry in cur_rows:
                    if x >= 1450 and abs(y - ry) <= 25:
                        state["dropdown"] = (name, ry)
                        return

    ocr = _Ocr()
    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)

    summary = ensure_simplified_combat_settings(ctx)
    assert state["values"] == {
        "操作模式": "简化模式",
        "辅助化解": "开",
        "进攻辅助": "开",
        "自动释放处决": "开",
        "自动释放大招": "开",
        "自动释放切人": "开",
    }
    assert "操作模式=简化模式" in summary
    assert "辅助化解=开" in summary
    assert "自动释放切人=开" in summary
    assert state["page"] == "hud"
    assert any(a["kind"] == "scroll" and a["clicks"] < 0 for a in inp.actions)


def test_simplified_combat_already_all_enabled_makes_no_dropdown_clicks():
    """6 项全部已开启时，仅核验并滚屏确认「自动释放切人」，绝不误点任何下拉框。"""
    state = {"page": "settings_combat", "scrolled": False}

    class _AllOnOcr:
        def read(self, _img, *, roi=None):
            if state["page"] == "hud" and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            if state["page"] == "settings_combat":
                if roi == ROI_SETTINGS_TITLE:
                    return [_box("设置", 129, 49), _box("战斗", 134, 78)]
                rows = (
                    [("自动释放切人", 427, "开")]
                    if state["scrolled"]
                    else [
                        ("操作模式", 545, "简化模式"),
                        ("辅助化解", 643, "开"),
                        ("进攻辅助", 740, "开"),
                        ("自动释放处决", 837, "开"),
                        ("自动释放大招", 934, "开"),
                    ]
                )
                if roi == ROI_SETTINGS_LABELS:
                    return [_box(n, 140, y) for n, y, _ in rows]
                if roi == ROI_SETTINGS_VALUES:
                    return [_box(v, 1630, y) for _, y, v in rows]
            return []

    class _Inp(DryRunInput):
        def scroll(self, x: int, y: int, clicks: int) -> None:
            super().scroll(x, y, clicks)
            state["scrolled"] = True

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "ESC":
                state["page"] = "hud"

    ocr = _AllOnOcr()
    assert detect_settings_tab(np.zeros((1080, 1920, 3), dtype=np.uint8), ocr) == "战斗"
    assert read_visible_setting_rows(np.zeros((1080, 1920, 3), dtype=np.uint8), ocr)["操作模式"][0] == "简化模式"

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    summary = ensure_simplified_combat_settings(ctx)
    assert "已全部就绪" in summary
    assert not any(a["kind"] == "click" for a in inp.actions)
    assert state["page"] == "hud"


def test_combat_tab_coord_and_e_key_fallback():
    """验证战斗页签实拍新坐标 (0.637, 0.058) 及直点未命中时按 E 逐页翻到「战斗」的兜底路径。"""
    assert COMBAT_TAB_NORM == (0.637, 0.058)

    tabs = ["图像", "声音", "控制", "键鼠", "手柄", "语言", "账户", "战斗"]
    state = {"idx": 0, "scrolled": False, "in_hud": False}

    class _FallbackOcr:
        def read(self, _img, *, roi=None):
            if state["in_hud"] and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            if roi == ROI_SETTINGS_TITLE:
                return [_box("设置", 129, 49), _box(tabs[state["idx"]], 134, 78)]
            if tabs[state["idx"]] == "战斗":
                rows = (
                    [("自动释放切人", 427, "开")]
                    if state["scrolled"]
                    else [
                        ("操作模式", 545, "简化模式"),
                        ("辅助化解", 643, "开"),
                        ("进攻辅助", 740, "开"),
                        ("自动释放处决", 837, "开"),
                        ("自动释放大招", 934, "开"),
                    ]
                )
                if roi == ROI_SETTINGS_LABELS:
                    return [_box(n, 140, y) for n, y, _ in rows]
                if roi == ROI_SETTINGS_VALUES:
                    return [_box(v, 1630, y) for _, y, v in rows]
            return []

    class _Inp(DryRunInput):
        # 故意忽略 click，模拟页签偏移导致直点未命中，同时 Q 在首个页签不循环
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            k = key.upper()
            if k == "E" and state["idx"] < len(tabs) - 1:
                state["idx"] += 1
            elif k == "ESC":
                state["in_hud"] = True

        def scroll(self, x: int, y: int, clicks: int) -> None:
            super().scroll(x, y, clicks)
            state["scrolled"] = True

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_FallbackOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    summary = ensure_simplified_combat_settings(ctx)
    assert "已全部就绪" in summary
    assert state["idx"] == len(tabs) - 1
    assert any(a["kind"] == "press" and a["key"] == "E" for a in inp.actions)
