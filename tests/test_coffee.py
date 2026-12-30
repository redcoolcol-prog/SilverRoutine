from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

import svhp.activities as act_mod
from svhp.activities import ActivityHost, discover_activities, get_activity
from svhp.activities.coffee import (
    DEFAULT_LAYOUT,
    CoffeeConfig,
    CoffeePanel,
    ShelfLibrary,
    detect_coffee_page,
    extract_active_order_slots,
    is_slot_locked,
    load_coffee_config,
    match_order_slots,
    parse_claim_cost,
    parse_order,
    parse_ticket_count,
    run_coffee,
    save_coffee_config,
)
from svhp.capture import BlackFrameError, CapturedFrame
from svhp.coords import CanvasTransform, norm_to_pixel_rect
from svhp.engine import BotContext, StopRequested, get_task
from svhp.input import DryRunInput
from svhp.vision import OcrBox


def _fast_time_kwargs() -> dict:
    now = [0.0]
    return {
        "sleep_fn": lambda dt: now.__setitem__(0, now[0] + max(0.0, float(dt))),
        "clock_fn": lambda: now[0],
    }


# ---------- 合成图像与假 OCR 辅助工具 ----------


def _draw_item_icon(size: int, item_id: str) -> np.ndarray:
    """在统一 128×128 母图上绘制图标并等比缩放，模拟游戏内同一套美术原图。"""
    base = 128
    img = np.full((base, base, 3), (38, 34, 30), dtype=np.uint8)
    c = base // 2
    r = int(base * 0.36)

    if item_id == "bean_fruity":
        # 橙袋
        cv2.rectangle(img, (c - r, c - r), (c + r, c + r), (20, 128, 240), -1)
        cv2.circle(img, (c, c - 4), r // 2, (40, 190, 255), -1)
        cv2.line(img, (c - r + 6, c + r - 8), (c + r - 6, c + r - 8), (15, 70, 150), 4)
    elif item_id == "bean_wine":
        # 蓝袋
        cv2.rectangle(img, (c - r, c - r), (c + r, c + r), (225, 110, 35), -1)
        cv2.circle(img, (c, c), r // 2, (250, 180, 90), -1)
        cv2.line(img, (c - r + 6, c - r + 8), (c + r - 6, c - r + 8), (140, 60, 20), 4)
    elif item_id == "bean_woody":
        # 绿袋
        cv2.rectangle(img, (c - r, c - r), (c + r, c + r), (55, 175, 55), -1)
        pts = np.array([[c, c - r + 6], [c - r + 8, c + r - 8], [c + r - 8, c + r - 8]])
        cv2.fillPoly(img, [pts], (95, 225, 120))
    elif item_id == "cup_small":
        cv2.rectangle(img, (c - 16, c - 6), (c + 16, c + r - 2), (210, 210, 215), -1)
        cv2.rectangle(img, (c - 20, c - 14), (c + 20, c - 6), (155, 155, 165), -1)
    elif item_id == "cup_medium":
        cv2.rectangle(img, (c - 24, c - 20), (c + 24, c + r - 2), (185, 170, 145), -1)
        cv2.rectangle(img, (c - 28, c - 28), (c + 28, c - 18), (120, 105, 85), -1)
    elif item_id == "cup_large":
        cv2.rectangle(img, (c - 30, c - r + 2), (c + 30, c + r), (150, 115, 90), -1)
        cv2.rectangle(img, (c - 34, c - r - 6), (c + 34, c - r + 6), (235, 200, 150), -1)
    elif item_id == "base_milk":
        cv2.rectangle(img, (c - 22, c - r + 6), (c + 22, c + r - 4), (242, 240, 232), -1)
        cv2.rectangle(img, (c - 22, c - 6), (c + 22, c + 12), (220, 165, 95), -1)
    elif item_id == "base_ice":
        cv2.rectangle(img, (c - 28, c - 28), (c - 2, c - 2), (245, 225, 150), -1)
        cv2.rectangle(img, (c + 2, c - 14), (c + 28, c + 12), (235, 205, 120), -1)
        cv2.rectangle(img, (c - 14, c + 6), (c + 12, c + 32), (255, 240, 185), -1)
    elif item_id == "base_water":
        cv2.circle(img, (c, c + 8), r // 2 + 6, (235, 155, 55), -1)
        cv2.ellipse(img, (c, c - 12), (14, 24), 0, 0, 360, (245, 190, 95), -1)
    elif item_id == "syrup_vanilla":
        cv2.rectangle(img, (c - 16, c - r + 8), (c + 16, c + r - 4), (175, 220, 245), -1)
        cv2.circle(img, (c, c + 6), 12, (100, 175, 225), -1)
    elif item_id == "syrup_hazelnut":
        cv2.rectangle(img, (c - 16, c - r + 8), (c + 16, c + r - 4), (70, 95, 165), -1)
        cv2.circle(img, (c, c + 6), 12, (110, 145, 215), -1)
    elif item_id == "syrup_caramel":
        cv2.rectangle(img, (c - 16, c - r + 8), (c + 16, c + r - 4), (35, 120, 215), -1)
        cv2.circle(img, (c, c + 6), 12, (65, 175, 250), -1)
    elif item_id == "topping_cream":
        cv2.ellipse(img, (c, c + 14), (30, 16), 0, 0, 360, (240, 242, 248), -1)
        cv2.ellipse(img, (c, c), (22, 14), 0, 0, 360, (250, 250, 255), -1)
        cv2.circle(img, (c, c - 14), 10, (180, 180, 250), -1)
    if size == base:
        return img
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def _draw_locked_slot(size: int) -> np.ndarray:
    """按统一 140×140 母图等比例绘制带暗灰低饱和蒙层与居中白色锁头的未解锁货架槽位。"""
    base = 140
    img = np.full((base, base, 3), (42, 42, 42), dtype=np.uint8)
    c = base // 2
    # 白色锁环
    cv2.ellipse(img, (c, c - 10), (14, 16), 0, 180, 360, (242, 242, 242), 5)
    # 白色锁身
    cv2.rectangle(img, (c - 18, c - 6), (c + 18, c + 22), (245, 245, 245), -1)
    if size == base:
        return img
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def _paste_icon(canvas: np.ndarray, rect: tuple[int, int, int, int], icon: np.ndarray) -> None:
    x0, y0, x1, y1 = rect
    resized = cv2.resize(icon, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    canvas[y0:y1, x0:x1] = resized


def _make_shelf_frame(
    step: int,
    *,
    locked_ids: set[str] | None = None,
    orders: list[list[str] | str] | None = None,
) -> np.ndarray:
    """构造 1920×1080 合成制作画面（含右侧货架与左侧顾客订单队列）。"""
    img = np.full((1080, 1920, 3), (20, 20, 24), dtype=np.uint8)
    locked = locked_ids or set()
    slots = DEFAULT_LAYOUT.step1_slots if step == 1 else DEFAULT_LAYOUT.step2_slots
    for slot in slots:
        w = slot.rect[2] - slot.rect[0]
        if slot.item_id in locked:
            icon = _draw_locked_slot(w)
        else:
            icon = _draw_item_icon(w, slot.item_id)
        _paste_icon(img, slot.rect, icon)

    for idx, order in enumerate(orders or []):
        cx0, cy0, cx1, cy1 = DEFAULT_LAYOUT.order_card_rects[idx]
        # 订单卡片底色（有对比度以便 is_order_card_present 识别）
        cv2.rectangle(img, (cx0, cy0), (cx1, cy1), (55, 50, 46), -1)
        cv2.rectangle(img, (cx0, cy0), (cx1, cy1), (185, 160, 110), 2)
        # 左侧头像区域
        cv2.circle(img, (cx0 + 62, cy0 + 70), 38, (140, 120, 100), -1)
        if order == "completed":
            cv2.putText(img, "This is delicious!", (cx0 + 130, cy0 + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 220, 140), 2)
            continue
        s_rects = DEFAULT_LAYOUT.order_slot_rects(idx)
        for s_idx, item_id in enumerate(order):
            sr = s_rects[s_idx]
            sw = sr[2] - sr[0]
            icon = _draw_item_icon(sw, item_id)
            _paste_icon(img, sr, icon)
    return img


class _ScriptedOcr:
    """按 ROI 返回预设文字框的假 OCR 替身（绝不加载 RapidOCR）。"""

    def __init__(self, entries: list[tuple[str, tuple[int, int, int, int], float]] | None = None) -> None:
        self.entries = entries or []

    def read(self, image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
        h, w = image.shape[:2]
        if roi is not None:
            rx0, ry0, rx1, ry1 = norm_to_pixel_rect(roi, w, h)
        else:
            rx0, ry0, rx1, ry1 = 0, 0, w, h
        out: list[OcrBox] = []
        for text, (x0, y0, x1, y1), conf in self.entries:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                pts = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
                out.append(OcrBox(text=text, confidence=conf, box=pts))
        return out


class _SequenceSource:
    """按帧序列回放 (image, ocr_entries) 的离线帧源。"""

    def __init__(self, steps: list[tuple[np.ndarray, list[tuple[str, tuple[int, int, int, int], float]]]], ocr: _ScriptedOcr) -> None:
        self.steps = steps
        self.ocr = ocr
        self.idx = 0

    def grab(self) -> CapturedFrame:
        cur = self.steps[min(self.idx, len(self.steps) - 1)]
        img, entries = cur
        self.ocr.entries = entries
        self.idx = min(self.idx + 1, len(self.steps) - 1)
        return CapturedFrame(
            image=img,
            client_image=img,
            transform=CanvasTransform.identity(1920, 1080),
            source="test",
        )

    def close(self) -> None:
        pass


class _StickySource:
    """返回单个固定画面，且每次调用 advance() 手动推进一帧，便于精确验证每一步动作。"""

    def __init__(self, frames: list[tuple[np.ndarray, list[tuple[str, tuple[int, int, int, int], float]]]], ocr: _ScriptedOcr) -> None:
        self.frames = frames
        self.ocr = ocr
        self.idx = 0

    def advance(self) -> None:
        if self.idx < len(self.frames) - 1:
            self.idx += 1

    def grab(self) -> CapturedFrame:
        img, entries = self.frames[self.idx]
        self.ocr.entries = entries
        return CapturedFrame(
            image=img,
            client_image=img,
            transform=CanvasTransform.identity(1920, 1080),
            source="test",
        )

    def close(self) -> None:
        pass


def _step_label_ocr(step: int) -> list[tuple[str, tuple[int, int, int, int], float]]:
    if step == 1:
        return [("Step1 咖啡豆&杯型", (900, 960, 1180, 1005), 0.99)]
    return [("Step2 配料选择", (900, 960, 1160, 1005), 0.99)]


def _completed_card_ocr(card_idx: int) -> list[tuple[str, tuple[int, int, int, int], float]]:
    x0, y0, x1, y1 = DEFAULT_LAYOUT.order_card_rects[card_idx]
    return [("This is delicious!", (x0 + 140, y0 + 50, x1 - 40, y0 + 95), 0.98)]


# ---------- 1. 自校准匹配与锁头过滤 ----------


def test_lock_detection_and_auto_unlock_calibration():
    locked_patch = _draw_locked_slot(140)
    assert is_slot_locked(locked_patch) is True

    # 牛奶/雪顶等浅色图标不应被误判为锁头
    for item_id in ("base_milk", "topping_cream", "bean_fruity", "cup_small"):
        assert is_slot_locked(_draw_item_icon(140, item_id)) is False

    # 模拟低级关卡：糖浆 3 格与雪顶带锁
    step2_locked = _make_shelf_frame(2, locked_ids={"syrup_vanilla", "syrup_hazelnut", "syrup_caramel", "topping_cream"})
    lib = ShelfLibrary()
    added = lib.calibrate_step2(step2_locked)
    assert set(added) == {"base_milk", "base_ice", "base_water"}
    assert {"syrup_vanilla", "syrup_hazelnut", "syrup_caramel", "topping_cream"}.issubset(lib.locked_ids)

    # 模拟新关卡解锁琥珀焦糖糖浆：无需改代码或维护模板，重新校准即可自动识别
    step2_unlocked = _make_shelf_frame(2, locked_ids={"syrup_vanilla", "syrup_hazelnut", "topping_cream"})
    added2 = lib.calibrate_step2(step2_unlocked)
    assert "syrup_caramel" in added2
    assert "syrup_caramel" not in lib.locked_ids


def test_self_calibrated_order_matching_all_cases():
    lib = ShelfLibrary()
    lib.calibrate_step1(_make_shelf_frame(1))
    lib.calibrate_step2(_make_shelf_frame(2, locked_ids={"syrup_vanilla", "syrup_hazelnut"}))

    # Case A: 单图标无配料订单（仅果香豆）
    f_single = _make_shelf_frame(1, orders=[["bean_fruity"]])
    p_single = parse_order(f_single, lib, _ScriptedOcr(), min_score=0.60)
    assert p_single is not None
    assert [m.item.item_id for m in p_single.step1_items] == ["bean_fruity"]
    assert p_single.step2_items == ()
    assert p_single.all_matched

    # Case B: 多配料订单（酒香豆 + 大杯 + 牛奶 + 冰块 + 琥珀焦糖）
    want = ["bean_wine", "cup_large", "base_milk", "base_ice", "syrup_caramel"]
    f_multi = _make_shelf_frame(1, orders=[want])
    p_multi = parse_order(f_multi, lib, _ScriptedOcr(), min_score=0.60)
    assert p_multi is not None
    assert [m.item.item_id for m in p_multi.step1_items] == ["bean_wine", "cup_large"]
    assert [m.item.item_id for m in p_multi.step2_items] == ["base_milk", "base_ice", "syrup_caramel"]
    assert p_multi.all_matched

    # Case C: 顶部卡片为 This is delicious! 已完成过渡单 -> 跳过并精准匹配第 2 张卡
    want2 = ["bean_woody", "cup_medium", "base_water", "topping_cream"]
    f_skip = _make_shelf_frame(1, orders=["completed", want2])
    ocr = _ScriptedOcr(_completed_card_ocr(0))
    active = extract_active_order_slots(f_skip, ocr)
    assert active is not None and active.card_index == 1
    p_skip = match_order_slots(active, lib, min_score=0.60)
    assert [m.item.item_id for m in p_skip.step1_items] == ["bean_woody", "cup_medium"]
    assert [m.item.item_id for m in p_skip.step2_items] == ["base_water", "topping_cream"]


# ---------- 2. 页面检测与票券/消耗解析 ----------


def test_detect_pages_and_ticket_cost_parsing():
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)

    ocr_s1 = _ScriptedOcr(_step_label_ocr(1))
    assert detect_coffee_page(blank, ocr_s1).page == "step1"

    ocr_s2 = _ScriptedOcr(_step_label_ocr(2))
    assert detect_coffee_page(blank, ocr_s2).page == "step2"

    ocr_stage = _ScriptedOcr([
        ("日常营业", (700, 80, 850, 120), 0.99),
        ("开始制作", (1520, 930, 1740, 985), 0.99),
        ("空闲行程 240/300", (1480, 50, 1760, 95), 0.98),
    ])
    assert detect_coffee_page(blank, ocr_stage).page == "stage_select"
    assert parse_ticket_count(blank, ocr_stage) == (240, 300)

    ocr_claim = _ScriptedOcr([
        ("营业完成", (850, 190, 1080, 250), 0.99),
        ("消耗: 6", (1200, 800, 1360, 845), 0.97),
        ("跳过", (620, 890, 740, 940), 0.99),
        ("领取奖励", (1200, 890, 1400, 940), 0.99),
        ("空闲行程 3/300", (1480, 50, 1760, 95), 0.98),
    ])
    assert detect_coffee_page(blank, ocr_claim).page == "claim_result"
    assert parse_ticket_count(blank, ocr_claim) == (3, 300)
    assert parse_claim_cost(blank, ocr_claim) == 6

    ocr_post = _ScriptedOcr([
        ("退出", (620, 890, 740, 940), 0.99),
        ("重新挑战", (1200, 890, 1420, 940), 0.99),
    ])
    assert detect_coffee_page(blank, ocr_post).page == "post_result"

    ocr_pause = _ScriptedOcr([("继续游戏", (860, 480, 1060, 530), 0.99)])
    assert detect_coffee_page(blank, ocr_pause).page == "paused"

    assert detect_coffee_page(blank, _ScriptedOcr()).page == "unknown"


# ---------- 3. 完整流水线步进与票券安全/连刷 ----------


def _slot_center(item_id: str) -> tuple[int, int]:
    for slot in DEFAULT_LAYOUT.step1_slots + DEFAULT_LAYOUT.step2_slots:
        if slot.item_id == item_id:
            return slot.center
    raise KeyError(item_id)


def test_runner_full_two_step_pipeline_and_first_cup_auto_calibration():
    ocr = _ScriptedOcr()
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)

    order1 = ["bean_fruity", "cup_medium", "base_milk", "base_ice"]
    f_s1 = _make_shelf_frame(1, orders=[order1])
    f_s2 = _make_shelf_frame(2, orders=[order1])
    claim_entries = [
        ("营业完成", (850, 190, 1080, 250), 0.99),
        ("消耗: 6", (1200, 800, 1360, 845), 0.97),
        ("跳过", (620, 890, 740, 940), 0.99),
        ("领取奖励", (1200, 890, 1400, 940), 0.99),
        ("空闲行程 30/300", (1480, 50, 1760, 95), 0.98),
    ]
    post_entries = [
        ("退出", (620, 890, 740, 940), 0.99),
        ("重新挑战", (1200, 890, 1420, 940), 0.99),
        ("空闲行程 24/300", (1480, 50, 1760, 95), 0.98),
    ]

    # 帧序：Step1(取杯1) -> Step2(出杯1，同时自校准Step2) -> claim_result -> post_result
    frames = [
        (f_s1, _step_label_ocr(1)),
        (f_s2, _step_label_ocr(2)),
        (blank, claim_entries),
        (blank, post_entries),
    ]
    source = _StickySource(frames, ocr)

    class _AdvancingDryInput(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            # 点领取奖励后推进到 post_result
            if (x, y) == (1300, 915):
                source.advance()

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "SPACE":
                source.advance()

    backend = _AdvancingDryInput()
    ctx = BotContext(
        source,
        ocr=ocr,
        input_backend=backend,
        dry_run=False,  # 使用 DryRunInput 替身走完完整状态机转移，绝无真实输入
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    summary = run_coffee(ctx, CoffeeConfig(start_mode="in_game", claim_reward=True, max_rounds=1))
    assert "出杯 1 杯" in summary
    assert "领奖 1 次" in summary

    # 核对动作序列：果香豆 -> 中杯 -> SPACE -> 牛奶 -> 冰块 -> SPACE -> 领取奖励 -> 退出
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    presses = [a["key"] for a in backend.actions if a["kind"] == "press"]
    assert presses == ["SPACE", "SPACE"]
    assert clicks[:4] == [
        _slot_center("bean_fruity"),
        _slot_center("cup_medium"),
        _slot_center("base_milk"),
        _slot_center("base_ice"),
    ]
    assert clicks[4] == (1300, 915)  # 领取奖励
    assert clicks[5] == (680, 915)   # 退出


def test_claim_safety_skip_when_insufficient_tickets_and_never_click_plus():
    ocr = _ScriptedOcr()
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    claim_low = [
        ("营业完成", (850, 190, 1080, 250), 0.99),
        ("消耗: 6", (1200, 800, 1360, 845), 0.97),
        ("跳过", (620, 890, 740, 940), 0.99),
        ("领取奖励", (1200, 890, 1400, 940), 0.99),
        ("空闲行程 3/300", (1480, 50, 1760, 95), 0.98),
    ]
    post_entries = [
        ("退出", (620, 890, 740, 940), 0.99),
        ("重新挑战", (1200, 890, 1420, 940), 0.99),
    ]
    source = _SequenceSource([(blank, claim_low), (blank, post_entries)], ocr)
    backend = DryRunInput()
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())

    summary = run_coffee(ctx, CoffeeConfig(claim_reward=True, max_rounds=3))
    assert "跳过 1 次" in summary
    assert "领奖 0 次" in summary
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 第 1 点必须是「跳过」(680, 915)，第 2 点因票券不足必须是「退出」(680, 915)
    assert clicks == [(680, 915), (680, 915)]
    # 严禁触碰右上角票券区域（+ 号）
    assert all(not (x > 1400 and y < 200) for x, y in clicks)


def test_retry_multi_rounds_and_f8_stop():
    ocr = _ScriptedOcr()
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    post_ok = [
        ("退出", (620, 890, 740, 940), 0.99),
        ("重新挑战", (1200, 890, 1420, 940), 0.99),
        ("空闲行程 120/300", (1480, 50, 1760, 95), 0.98),
    ]
    source = _SequenceSource([(blank, post_ok), (blank, post_ok)], ocr)
    backend = DryRunInput()
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    summary = run_coffee(ctx, CoffeeConfig(claim_reward=True, max_rounds=2, auto_advance_stage=False))
    assert "2 轮" in summary
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert clicks == [(1310, 915), (680, 915)]  # 关闭自动推关时：第 1 轮重新挑战，第 2 轮退出

    # 开启日常自动推关：第 1 轮结束后应点「退出」(680, 915) 返回选关页自动推下一新关，而不是原地重刷
    source_adv = _SequenceSource([(blank, post_ok), (blank, post_ok)], ocr)
    backend_adv = DryRunInput()
    ctx_adv = BotContext(source_adv, ocr=ocr, input_backend=backend_adv, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    summary_adv = run_coffee(ctx_adv, CoffeeConfig(tab="日常营业", auto_advance_stage=True, claim_reward=True, max_rounds=2))
    assert "2 轮" in summary_adv
    clicks_adv = [(a["x"], a["y"]) for a in backend_adv.actions if a["kind"] == "click"]
    assert clicks_adv == [(680, 915), (680, 915)]

    # F8 急停立即中止
    ctx_stop = BotContext(source, ocr=ocr, input_backend=DryRunInput(), dry_run=True, stop_check=lambda: True)
    with pytest.raises(StopRequested):
        run_coffee(ctx_stop, CoffeeConfig())


# ---------- 4. 插件自动发现与面板配置持久化 ----------


def test_discover_registers_coffee_and_panel_prefs_roundtrip():
    act_mod._ACTIVITIES.pop("coffee", None)
    act_mod._DISCOVERED_MODULES.discard("svhp.activities.coffee")
    import importlib
    import sys

    sys.modules.pop("svhp.activities.coffee", None)
    importlib.invalidate_caches()

    found = discover_activities()
    assert any(s.id == "coffee" for s in found)
    spec = get_activity("coffee")
    assert spec.name == "咖啡工坊"
    assert spec.mode == "auto"
    assert get_task("coffee").name == "咖啡工坊"

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as td:
        host = ActivityHost(data_dir=Path(td))
        panel = CoffeePanel(host)
        try:
            panel.cmb_start_mode.setCurrentIndex(1)  # navigate
            panel.cmb_tab.setCurrentIndex(0)         # 日常营业
            panel.chk_auto_advance.setChecked(True)
            panel.chk_claim.setChecked(False)
            panel.spn_rounds.setValue(4)
            saved = panel.save_config()
            assert saved.start_mode == "navigate"
            assert saved.tab == "日常营业"
            assert saved.auto_advance_stage is True
            assert saved.stage_name == ""
            assert saved.claim_reward is False
            assert saved.max_rounds == 4

            # 切至峰值营业时日常推关复选框自动取消勾选并禁用，配置中 auto_advance_stage 置 False
            panel.cmb_tab.setCurrentIndex(1)
            assert panel.chk_auto_advance.isEnabled() is False
            assert panel.chk_auto_advance.isChecked() is False
            saved_peak = panel.save_config()
            assert saved_peak.tab == "峰值营业"
            assert saved_peak.auto_advance_stage is False

            # 切回日常营业时恢复启用，并还原用户此前在日常模式下的勾选状态
            panel.cmb_tab.setCurrentIndex(0)
            assert panel.chk_auto_advance.isEnabled() is True
            assert panel.chk_auto_advance.isChecked() is True
            # 再切回峰值营业以继续测试持久化
            panel.cmb_tab.setCurrentIndex(1)
            assert panel.chk_auto_advance.isChecked() is False
            saved_peak = panel.save_config()

            loaded = load_coffee_config(host.prefs_path("coffee"))
            assert loaded == saved_peak

            # 直接测试独立 save/load 容错
            save_coffee_config(host.prefs_path("coffee"), CoffeeConfig(max_rounds=2))
            assert load_coffee_config(host.prefs_path("coffee")).max_rounds == 2
        finally:
            panel.shutdown()
            panel.close()
            app.processEvents()


def test_coffee_teleport_takeover_walks_forward_and_enters_stage_select():
    from svhp.activities.coffee.runner import _navigate_to_stage_select

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    clock = {"t": 0.0}

    def _sleep(dt: float) -> None:
        clock["t"] += dt

    ocr = _ScriptedOcr()

    class _CoffeeNavSource:
        def __init__(self) -> None:
            self.step = 0

        def grab(self) -> CapturedFrame:
            idx = self.step
            self.step += 1
            if idx == 0:
                # 大地图右侧详情栏「快速移动」
                ocr.entries = [("快速移动", (1520, 960, 1740, 1010), 0.99)]
            elif idx == 1:
                raise BlackFrameError("咖啡工坊传送过场黑屏")
            elif 2 <= idx <= 7:
                # 落地回大世界 HUD，离柜台还有几步距离
                ocr.entries = [
                    ("功能轮盘", (1750, 950, 1890, 995), 0.99),
                    ("冲刺", (1760, 895, 1880, 935), 0.99),
                    ("咖啡工坊", (880, 290, 1020, 330), 0.98),
                ]
            else:
                ocr.entries = [
                    ("日常营业", (700, 80, 850, 120), 0.99),
                    ("开始制作", (1520, 930, 1740, 985), 0.99),
                ]
            return CapturedFrame(
                image=blank,
                client_image=blank,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    backend = DryRunInput()
    ctx = BotContext(
        _CoffeeNavSource(),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=_sleep,
        clock_fn=lambda: clock["t"],
    )
    _navigate_to_stage_select(ctx, DEFAULT_LAYOUT, timeout_s=15.0)
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (1630, 985) in clicks
    assert any(a["kind"] == "key_down" and str(a["key"]).lower() == "w" for a in backend.actions)
    assert any(a["kind"] == "key_up" and str(a["key"]).lower() == "w" for a in backend.actions)
    assert any(a["kind"] == "press" and str(a["key"]).lower() == "f" for a in backend.actions)


def test_real_layout_stage_select_recognition_and_navigate_foolproof_takeover():
    """回归实机 Bug：左上角「日常营业/峰值营业」选关页必须稳定识别，且选了大世界导航模式时已在选关页须直接接管不报错。"""
    canvas = np.full((1080, 1920, 3), (26, 26, 28), dtype=np.uint8)
    # 模拟实机选关页：左上「日常营业」亮白激活底色 + 左侧 1~4 亮米色已解锁卡 + 5~6 深灰锁定卡
    cv2.rectangle(canvas, (100, 95), (255, 148), (220, 218, 212), -1)  # 日常营业亮白笔刷
    for y0 in (195, 300, 405, 515):
        cv2.rectangle(canvas, (55, y0), (460, y0 + 82), (170, 158, 138), -1)  # 已解锁亮米色
    for y0 in (625, 730):
        cv2.rectangle(canvas, (55, y0), (460, y0 + 82), (72, 72, 72), -1)     # 未解锁深灰带锁

    ocr = _ScriptedOcr([
        ("咖啡工坊", (106, 46, 212, 81), 1.0),
        ("日常营业", (124, 101, 236, 143), 1.0),
        ("峰值营业", (370, 103, 476, 139), 0.998),
        ("入门指南", (78, 208, 188, 252), 1.0),
        ("小杯、中杯、大杯？", (78, 314, 298, 359), 0.97),
        ("苦中亦有甜", (78, 530, 212, 572), 1.0),
        ("大胆的新尝试", (82, 637, 236, 677), 1.0),
        ("开始制作", (1618, 913, 1718, 949), 1.0),
        ("47/300", (1634, 40, 1758, 79), 0.994),
    ])

    # 1) 实机左上坐标必须准确识别为 stage_select 并正确读票券
    assert detect_coffee_page(canvas, ocr).page == "stage_select"
    assert parse_ticket_count(canvas, ocr) == (47, 300)

    # 2) 起步方式选了 "navigate"（大世界自动导航进本），但画面已在选关页：
    #    必须直接无缝接管（日常自动推关选中最新已解锁关卡「苦中亦有甜」并点击「开始制作」），绝不走 Esc 菜单报错！
    backend = DryRunInput()
    source = _SequenceSource([(canvas, ocr.entries)], ocr)
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=True, stop_check=lambda: False)
    summary = run_coffee(ctx, CoffeeConfig(start_mode="navigate", tab="日常营业", stage_name="", auto_advance_stage=True))
    assert "开始制作" in summary
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 「日常营业」已亮白选中跳过重复点击，依次点选最新已解锁关「苦中亦有甜」(145, 551) 与「开始制作」(1668, 931)
    assert clicks == [(145, 551), (1668, 931)]

    # 3) 防呆：指定未解锁锁关（「大胆的新尝试」灰色底）时绝不点击锁关；指定标点简写（「小杯中杯大杯」）可容错选中
    backend2 = DryRunInput()
    ctx2 = BotContext(source, ocr=ocr, input_backend=backend2, dry_run=True, stop_check=lambda: False)
    run_coffee(ctx2, CoffeeConfig(start_mode="in_game", tab="日常营业", stage_name="大胆的新尝试"))
    clicks2 = [(a["x"], a["y"]) for a in backend2.actions if a["kind"] == "click"]
    assert all(not (60 <= x <= 260 and 625 <= y <= 700) for x, y in clicks2)

    backend3 = DryRunInput()
    ctx3 = BotContext(source, ocr=ocr, input_backend=backend3, dry_run=True, stop_check=lambda: False)
    run_coffee(ctx3, CoffeeConfig(start_mode="in_game", tab="日常营业", stage_name="小杯中杯大杯"))
    clicks3 = [(a["x"], a["y"]) for a in backend3.actions if a["kind"] == "click"]
    assert clicks3[0] == (188, 336)  # 容错选中「小杯、中杯、大杯？」
    assert clicks3[-1] == (1668, 931)

    # 4) 防呆：若当前停在未解锁灰色关卡导致缺少「开始制作」按钮，仍判为 stage_select 并自动点选最高已解锁关卡
    ocr_locked_view = _ScriptedOcr([e for e in ocr.entries if e[0] != "开始制作"])
    assert detect_coffee_page(canvas, ocr_locked_view).page == "stage_select"
    from svhp.activities.coffee.vision import find_fallback_unlocked_stage

    fb = find_fallback_unlocked_stage(canvas, ocr_locked_view)
    assert fb is not None
    assert fb.label == "苦中亦有甜"


def test_indoor_coffee_cafe_hud_walks_forward_and_never_clicks_3d_beacon():
    """回归实机 Bug：室内咖啡馆右下角为「抓取/观察/奔跑/功能轮盘」（无室外冲刺/跳跃），
    且画面中央有 3D 浮标「咖啡工坊」——此时再点出发执行必须直接走近按 F 进本，
    绝不能把 3D 浮标当成活动列表按钮点击导致等待「快速移动按钮」超时！
    """
    from svhp.activities.coffee.runner import _navigate_to_stage_select

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    clock = {"t": 0.0}

    def _sleep(dt: float) -> None:
        clock["t"] += dt

    ocr = _ScriptedOcr()

    stage = {"val": 0}

    class _IndoorCafeSource:
        def grab(self) -> CapturedFrame:
            if stage["val"] == 0:
                # 传送落地停在咖啡馆内（距离柜台 1~2 步），仅有室内 HUD + 中央「咖啡工坊」3D 浮标
                ocr.entries = [
                    ("抓取", (1790, 895, 1860, 920), 1.0),
                    ("观察", (1790, 930, 1860, 955), 1.0),
                    ("奔跑", (1770, 965, 1840, 990), 1.0),
                    ("功能轮盘", (1745, 1005, 1845, 1030), 1.0),
                    ("咖啡工坊", (780, 410, 900, 455), 1.0),
                ]
            elif stage["val"] == 1:
                # 真正按 W 前进 1 步后，交互区出现「[F] 咖啡工坊」
                ocr.entries = [
                    ("抓取", (1790, 895, 1860, 920), 1.0),
                    ("奔跑", (1770, 965, 1840, 990), 1.0),
                    ("功能轮盘", (1745, 1005, 1845, 1030), 1.0),
                    ("咖啡工坊", (1050, 540, 1150, 580), 1.0),
                ]
            else:
                ocr.entries = [
                    ("咖啡工坊", (106, 46, 212, 81), 1.0),
                    ("日常营业", (124, 101, 236, 143), 1.0),
                    ("峰值营业", (370, 103, 476, 139), 0.998),
                    ("开始制作", (1618, 913, 1718, 949), 1.0),
                ]
            return CapturedFrame(
                image=blank,
                client_image=blank,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    class _SimWalkInput(DryRunInput):
        def key_up(self, key: str) -> None:
            super().key_up(key)
            if key.lower() == "w" and stage["val"] == 0:
                stage["val"] = 1

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.lower() == "f" and stage["val"] == 1:
                stage["val"] = 2

    backend = _SimWalkInput()
    ctx = BotContext(
        _IndoorCafeSource(),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=_sleep,
        clock_fn=lambda: clock["t"],
    )
    _navigate_to_stage_select(ctx, DEFAULT_LAYOUT, timeout_s=15.0)

    # 绝不能点击画面中央的 3D 浮标「咖啡工坊」，也不应按 ESC 重走传送，而是直接按 W 前进 + 按 F 进本
    clicks = [a for a in backend.actions if a["kind"] == "click"]
    assert clicks == []
    assert any(a["kind"] == "key_down" and str(a["key"]).lower() == "w" for a in backend.actions)
    assert any(a["kind"] == "press" and str(a["key"]).lower() == "f" for a in backend.actions)


def test_step1_never_presses_space_when_order_sliding_in_empty():
    """验证自查加固：Step 1 订单卡片尚在滑入过渡动画（未匹配到任何有效豆子/杯型）时，绝不空选盲按 SPACE。"""
    ocr = _ScriptedOcr()
    # 右侧货架正常，但左侧无有效订单图标
    empty_s1 = _make_shelf_frame(1, orders=[])
    source = _SequenceSource([(empty_s1, _step_label_ocr(1))], ocr)
    backend = DryRunInput()
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    run_coffee(ctx, CoffeeConfig(start_mode="in_game"), max_loops=3)
    assert backend.actions == []


def test_shelf_gold_dot_skips_already_selected_slot_preventing_toggle_loop():
    """回归实机 Bug：木香型已被点亮右上角金圈 ◎，中杯因点太快仅悬停灰圈未选中时，
    下一帧必须跳过已金圈选中的木香型（绝不重复点反选）而只补点中杯！
    """
    from svhp.activities.coffee.vision import is_shelf_slot_selected

    ocr = _ScriptedOcr()
    frame = _make_shelf_frame(1, orders=[["bean_woody", "cup_medium"]])
    # 先校准干净货架
    lib = ShelfLibrary()
    lib.calibrate_step1(frame)

    # 在「木香型」右上角绘制柔金高光圆点 ◎（BGR 对应实机柔金 H≈23, S≈137, V≈248）
    woody_slot = next(s for s in DEFAULT_LAYOUT.step1_slots if s.item_id == "bean_woody")
    med_slot = next(s for s in DEFAULT_LAYOUT.step1_slots if s.item_id == "cup_medium")
    cv2.circle(frame, (woody_slot.rect[2] - 7, woody_slot.rect[1] + 7), 5, (115, 215, 248), -1)
    # 在「中杯」右上角绘制灰白悬停亮圈（无金色，不应被误判为已选中）
    cv2.circle(frame, (med_slot.rect[2] - 7, med_slot.rect[1] + 7), 5, (168, 168, 168), -1)

    assert is_shelf_slot_selected(frame, woody_slot) is True
    assert is_shelf_slot_selected(frame, med_slot) is False

    source = _SequenceSource([(frame, _step_label_ocr(1))], ocr)
    backend = DryRunInput()
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=True, stop_check=lambda: False)
    run_coffee(ctx, CoffeeConfig(start_mode="in_game"), library=lib, max_loops=1)

    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 必须跳过已金圈选中的木香型，只补点中杯！
    assert woody_slot.center not in clicks
    assert clicks == [med_slot.center]


def _make_qte_frame(target_center_y: int, pointer_y: int | None) -> np.ndarray:
    """合成 1920×1080 Step 4 牛奶打发 QTE 画面（黑色轨道 + 亮金核心靶区 + 左侧暖白发光箭头）。"""
    img = np.full((1080, 1920, 3), (65, 85, 110), dtype=np.uint8)
    # 黑色圆角轨道条
    cv2.rectangle(img, (1259, 280), (1296, 785), (12, 12, 14), -1)
    # 亮金核心靶区（BGR=(120, 205, 240) -> HSV H≈22, S≈128, V≈240）
    cv2.rectangle(img, (1260, target_center_y - 26), (1295, target_center_y + 26), (120, 205, 240), -1)
    if pointer_y is not None:
        # 左侧暖白发光指针箭头 '>'（横跨 wing x=1236..1255 与 tip x=1255..1263）
        pts = np.array([[1240, pointer_y - 12], [1262, pointer_y], [1240, pointer_y + 12]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (210, 242, 252))
    return img


def test_qte_vertical_bar_detection_and_closed_loop_space_control():
    """验证咖啡工坊 Step 3/4 竖直 QTE 轨道像素检测与高频 Space 闭环控条（下方按住、上方松开、结束必定松键）。"""
    from svhp.activities.coffee.runner import _handle_qte
    from svhp.activities.coffee.vision import detect_coffee_qte

    f_low = _make_qte_frame(target_center_y=400, pointer_y=520)   # 指针在下方 -> 应按住 SPACE 上推
    f_high = _make_qte_frame(target_center_y=400, pointer_y=360)  # 指针偏上方 -> 应松开 SPACE 回落
    f_done = np.full((1080, 1920, 3), (65, 85, 110), dtype=np.uint8)  # 轨道消失 -> 退出 QTE

    r_low = detect_coffee_qte(f_low)
    assert r_low is not None
    assert abs(r_low.target_center_y - 400) <= 3
    assert r_low.pointer_y is not None and abs(r_low.pointer_y - 520) <= 5
    assert detect_coffee_page(f_low, _ScriptedOcr(), fast_making=True).page == "qte"
    assert detect_coffee_qte(f_done) is None

    ocr = _ScriptedOcr()
    seq_frames = [
        (f_low, []),
        (f_high, []),
        (f_done, []),
        (f_done, []),
        (f_done, []),
    ]
    source = _SequenceSource(seq_frames, ocr)
    clock = {"t": 0.0}
    backend = DryRunInput()
    ctx = BotContext(
        source,
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda dt: clock.__setitem__("t", clock["t"] + dt),
        clock_fn=lambda: clock["t"],
    )
    first = ctx.grab()
    ok = _handle_qte(ctx, first, DEFAULT_LAYOUT, max_duration_s=5.0, poll_s=0.04)
    assert ok is True
    key_events = [(a["kind"], str(a["key"]).lower()) for a in backend.actions if a["kind"] in ("key_down", "key_up")]
    # 必须先按下 space 抬升，再在指针冲到上方时松开 space，且最终成对释放不卡键
    assert key_events == [("key_down", "space"), ("key_up", "space")]


def test_daily_stage_star_counting_and_next_stage_progression():
    """回归日常营业解锁新关后误重打第 2 关 Bug：
    1) count_stage_card_stars 精确区分 3 星已通关卡与 0 星新关卡；
    2) find_next_daily_stage 优先选中 0 星未通关新关，绝不回头点已 3 星的前置关；
    3) 当所有日常关卡均已解锁且全部 3 星时返回 all_3star=True，方便 runner 优雅收尾并提示峰值营业已解锁。
    """
    from svhp.activities.coffee.vision import count_stage_card_stars, find_next_daily_stage

    def _draw_stage_list_img(cards: list[tuple[int, bool, int]]) -> np.ndarray:
        """合成 1920x1080 选关左栏卡片：cards=[(cy, unlocked, stars), ...]。"""
        img = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        for cy, unlocked, stars in cards:
            bg = (210, 224, 232) if unlocked else (72, 74, 78)
            cv2.rectangle(img, (55, cy - 35), (460, cy + 52), bg, -1)
            # 在星区 (x=75..190, y=cy+18..cy+46) 绘制 3 颗星：已点亮为深黑褐实心圆，未点亮为浅灰空心圆
            for k in range(3):
                sx = 94 + k * 38
                sy = cy + 32
                if k < stars:
                    cv2.circle(img, (sx, sy), 10, (35, 38, 42), -1)
                else:
                    cv2.circle(img, (sx, sy), 10, (175, 180, 185), 2)
        return img

    # 场景 A：第 1、2 关已 3 星，第 3 关刚解锁 0 星，第 4 关未解锁带锁
    img_prog = _draw_stage_list_img([
        (265, True, 3),
        (372, True, 3),
        (479, True, 0),
        (586, False, 0),
    ])
    assert count_stage_card_stars(img_prog, 265) == 3
    assert count_stage_card_stars(img_prog, 372) == 3
    assert count_stage_card_stars(img_prog, 479) == 0

    ocr_prog = _ScriptedOcr([
        ("入门指南", (80, 250, 240, 280), 0.99),
        ("小杯、中杯、大杯？", (80, 357, 320, 387), 0.99),
        ("奶与咖的交织", (80, 464, 280, 494), 0.99),
        ("苦中亦有甜", (80, 571, 280, 601), 0.99),
    ])
    pick, all_3 = find_next_daily_stage(img_prog, ocr_prog)
    assert pick is not None
    assert pick.label == "奶与咖的交织"
    assert all_3 is False

    # 场景 B：全部 3 个关卡均已解锁且全 3 星通关
    img_all3 = _draw_stage_list_img([
        (265, True, 3),
        (372, True, 3),
        (479, True, 3),
    ])
    ocr_all3 = _ScriptedOcr([
        ("入门指南", (80, 250, 240, 280), 0.99),
        ("小杯、中杯、大杯？", (80, 357, 320, 387), 0.99),
        ("奶与咖的交织", (80, 464, 280, 494), 0.99),
    ])
    pick_all, all_3_done = find_next_daily_stage(img_all3, ocr_all3)
    assert pick_all is not None
    assert all_3_done is True


def test_peak_mode_order_without_cup_only_selects_bean_and_skips_if_gold_dot_lit():
    """回归峰值营业订单仅含「果香豆 + 牛奶」（无杯型要求）：
    1) 果香豆未选时：只点果香豆并按 Space，绝不擅自多选杯型以免做错单；
    2) 果香豆已被金圈选中时（实机坐标 x1-13, y0+14）：跳过重复点击防反选、不点杯型，直接按 Space 进 Step 2！
    """
    from svhp.activities.coffee.vision import is_shelf_slot_selected

    ocr = _ScriptedOcr()
    frame_clean = _make_shelf_frame(1, orders=[["bean_fruity", "ing_milk"]])
    lib = ShelfLibrary()
    lib.calibrate_step1(frame_clean)

    fruity_slot = next(s for s in DEFAULT_LAYOUT.step1_slots if s.item_id == "bean_fruity")
    cup_centers = {s.center for s in DEFAULT_LAYOUT.step1_slots if s.category == "cup"}

    # 场景 1：果香豆尚未选中 -> 只点果香豆 + Space，绝不乱选杯型
    b1 = DryRunInput()
    ctx1 = BotContext(_SequenceSource([(frame_clean, _step_label_ocr(1))], ocr), ocr=ocr, input_backend=b1, dry_run=True, stop_check=lambda: False)
    run_coffee(ctx1, CoffeeConfig(start_mode="in_game", tab="峰值营业"), library=lib, max_loops=1)
    clicks1 = [(a["x"], a["y"]) for a in b1.actions if a["kind"] == "click"]
    assert clicks1 == [fruity_slot.center]
    assert not (set(clicks1) & cup_centers)
    assert "SPACE" in [a["key"] for a in b1.actions if a["kind"] == "press"]

    # 场景 2：果香豆右上角实机亮金圈已点亮 -> 不再重复点果香豆反选、也不乱选杯型，直接按 Space！
    frame_sel = frame_clean.copy()
    cv2.circle(frame_sel, (fruity_slot.rect[2] - 13, fruity_slot.rect[1] + 14), 7, (115, 215, 248), -1)
    assert is_shelf_slot_selected(frame_sel, fruity_slot) is True

    b2 = DryRunInput()
    ctx2 = BotContext(_SequenceSource([(frame_sel, _step_label_ocr(1))], ocr), ocr=ocr, input_backend=b2, dry_run=True, stop_check=lambda: False)
    run_coffee(ctx2, CoffeeConfig(start_mode="in_game", tab="峰值营业"), library=lib, max_loops=1)
    clicks2 = [(a["x"], a["y"]) for a in b2.actions if a["kind"] == "click"]
    assert clicks2 == []
    assert "SPACE" in [a["key"] for a in b2.actions if a["kind"] == "press"]


def test_peak_summary_banner_clicks_continue_to_enable_multi_round():
    """回归峰值营业连刷 2 轮只打 1 轮 Bug：
    营业结束后先弹「营业完成 · 经营评分 · 点击空白处继续」战报屏，必须识别为 summary_banner 并点击空白处继续，
    才能顺利进入结算领奖/重新挑战页完成第 2 轮！
    """
    ocr = _ScriptedOcr()
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    entries_summary = [
        ("营业完成", (860, 210, 1060, 260), 0.99),
        ("点击空白处继续", (840, 955, 1080, 995), 0.98),
    ]
    ocr.entries = entries_summary
    st = detect_coffee_page(img, ocr)
    assert st.page == "summary_banner"

    entries_post = [
        ("退出", (560, 860, 720, 920), 0.99),
        ("重新挑战", (1120, 860, 1340, 920), 0.99),
    ]
    source = _SequenceSource([(img, entries_summary), (img, entries_post)], ocr)
    backend = DryRunInput()
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=False, **_fast_time_kwargs(), stop_check=lambda: False)
    run_coffee(ctx, CoffeeConfig(start_mode="in_game", tab="峰值营业", max_rounds=2), max_loops=2)
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 第 1 步点击空白处继续，第 2 步命中「重新挑战」开启第 2 轮
    assert len(clicks) == 2
    assert clicks[0] == (960, 918)
    assert 1120 <= clicks[1][0] <= 1340


def test_claim_cost_with_icon_noise_and_strict_max_rounds_stop_at_stage_select():
    """回归实机 Bug：
    1) 「消耗：[图标] 15」中间夹杂图标被 OCR 认出杂字符或拆成两块时，parse_claim_cost 仍必须准确提取 15 并领取奖励；
    2) 设连刷 3 轮时，即便结算跳过/领奖后直接返回选关页（不经过 post_result），也必须在满 3 轮后硬停，绝不无限连刷！
    """
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 1) 图标噪声与拆行消耗识别
    ocr_noise = _ScriptedOcr([("消耗：I 15", (1180, 840, 1340, 875), 0.96)])
    assert parse_claim_cost(img, ocr_noise) == 15
    ocr_split = _ScriptedOcr([
        ("消耗：", (1180, 840, 1250, 875), 0.95),
        ("30", (1290, 840, 1340, 875), 0.98),
    ])
    assert parse_claim_cost(img, ocr_split) == 30

    # 2) 模拟 2 轮连刷：每轮只经过 summary_banner -> claim_result（直返 stage_select，不走 post_result）
    #    满 2 轮回到 stage_select 时必须立刻停止，绝不再点第 3 次「开始制作」！
    ocr = _ScriptedOcr()
    e_stage = [
        ("日常营业", (120, 70, 260, 110), 0.99),
        ("峰值营业", (320, 70, 460, 110), 0.99),
        ("开始制作", (1520, 920, 1740, 980), 0.99),
    ]
    e_sum = [
        ("营业完成", (860, 210, 1060, 260), 0.99),
        ("点击空白处继续", (840, 955, 1080, 995), 0.98),
    ]
    e_claim = [
        ("营业完成", (860, 210, 1060, 260), 0.99),
        ("69/300", (1660, 45, 1780, 85), 0.99),
        ("消耗：| 15", (1180, 840, 1340, 875), 0.97),
        ("跳过", (600, 890, 760, 940), 0.99),
        ("领取奖励", (1150, 890, 1360, 940), 0.99),
    ]
    seq = [
        (img, e_stage),  # 开第 1 轮（进入选关页 + 0.85s 落稳重抓 + 切峰值页签重抓）
        (img, e_stage),
        (img, e_stage),
        (img, e_sum),    # 第 1 轮战报 (rounds_done=1)
        (img, e_claim),  # 第 1 轮领奖 (claims_done=1)
        (img, e_stage),  # 开第 2 轮
        (img, e_stage),
        (img, e_stage),
        (img, e_sum),    # 第 2 轮战报 (rounds_done=2)
        (img, e_claim),  # 第 2 轮领奖 (claims_done=2)
        (img, e_stage),  # 满 2 轮回到选关页 -> 必须立刻硬停，绝不再点开始制作！
    ]
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource(seq, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        **_fast_time_kwargs(),
        stop_check=lambda: False,
    )
    summary = run_coffee(ctx, CoffeeConfig(start_mode="in_game", tab="峰值营业", claim_reward=True, max_rounds=2), max_loops=20)
    assert "2 轮" in summary
    assert "领奖 2 次" in summary
    # 确认只点了 2 次「开始制作」，第 3 次绝未触发！
    start_clicks = [a for a in backend.actions if a["kind"] == "click" and 1520 <= a["x"] <= 1740 and 920 <= a["y"] <= 980]
    assert len(start_clicks) == 2


def test_coffee_default_navigate_and_in_game_menu_guard():
    """新装默认 start_mode 为 navigate；显式选 in_game 却停在 Esc 菜单时立即明确提示，绝不空转 30 帧。"""
    assert CoffeeConfig().start_mode == "navigate"
    assert CoffeeConfig.from_dict({}).start_mode == "navigate"

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    menu_entries = [
        ("声望", (920, 260, 1000, 290), 0.99),
        ("脱离卡死", (1510, 655, 1610, 685), 0.99),
    ]
    ocr = _ScriptedOcr()
    src = _SequenceSource([(img, menu_entries)], ocr)
    ctx = BotContext(src, ocr=ocr, input_backend=DryRunInput(), dry_run=False, **_fast_time_kwargs(), stop_check=lambda: False)
    summary = run_coffee(ctx, CoffeeConfig(start_mode="in_game"), max_loops=50)
    assert "大世界/Esc菜单界面" in summary
    assert src.idx <= 1


def test_coffee_tolerates_black_frames_and_slow_transitions():
    """切图黑屏加载与长达 ~15 秒的过场动画（超过 30 帧）不得过早判超时或中止。"""
    assert CoffeeConfig().round_timeout_s >= 240.0
    assert CoffeeConfig().nav_timeout_s >= 30.0

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _ScriptedOcr()
    e_sum = [("营业完成", (840, 120, 1080, 180), 0.99)]
    e_post = [
        ("重新挑战", (1120, 910, 1280, 960), 0.99),
        ("退出", (660, 910, 780, 960), 0.99),
    ]

    class _SlowLoadingSource:
        kind = "wgc"

        def __init__(self) -> None:
            self.n = 0

        def grab(self) -> CapturedFrame:
            self.n += 1
            if self.n <= 5:
                raise BlackFrameError("切图黑屏加载")
            if self.n <= 45:
                # 40 帧 unknown（每帧 sleep 0.25s = 10s < 25s），必须耐心等待而不是 30 帧就早退
                ocr.entries = []
            elif self.n == 46:
                ocr.entries = e_sum
            else:
                ocr.entries = e_post
            tf = CanvasTransform(client_origin=(0, 0), client_size=(1920, 1080))
            return CapturedFrame(image=img, client_image=img, transform=tf, source="wgc")

        def close(self) -> None:
            pass

    ctx = BotContext(
        _SlowLoadingSource(),
        ocr=ocr,
        input_backend=DryRunInput(),
        dry_run=False,
        **_fast_time_kwargs(),
        stop_check=lambda: False,
    )
    summary = run_coffee(ctx, CoffeeConfig(start_mode="in_game", max_rounds=1), max_loops=80)
    assert "1 轮" in summary
    assert "未识别到咖啡工坊界面" not in summary


def test_coffee_active_round_over_120s_does_not_timeout():
    """实机营业超过旧 120s 阈值（例如 150s 才进结算）应顺利完成，不误报单轮超时。"""
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _ScriptedOcr()
    now = [0.0]

    def fake_sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))

    e_sum = [("营业完成", (840, 120, 1080, 180), 0.99)]
    e_post = [
        ("重新挑战", (1120, 910, 1280, 960), 0.99),
        ("退出", (660, 910, 780, 960), 0.99),
    ]

    class _LongRoundSource:
        kind = "wgc"

        def __init__(self) -> None:
            self.n = 0

        def grab(self) -> CapturedFrame:
            self.n += 1
            if self.n == 1:
                # 模拟一局制作耗到第 150 秒刚进入过场动画
                now[0] = 150.0
                ocr.entries = []
            elif self.n == 2:
                ocr.entries = e_sum
            else:
                ocr.entries = e_post
            tf = CanvasTransform(client_origin=(0, 0), client_size=(1920, 1080))
            return CapturedFrame(image=img, client_image=img, transform=tf, source="wgc")

        def close(self) -> None:
            pass

    ctx = BotContext(
        _LongRoundSource(),
        ocr=ocr,
        input_backend=DryRunInput(),
        dry_run=False,
        sleep_fn=fake_sleep,
        clock_fn=lambda: now[0],
        stop_check=lambda: False,
    )
    summary = run_coffee(ctx, CoffeeConfig(start_mode="in_game", max_rounds=1), max_loops=20)
    assert "1 轮" in summary


def test_fast_clear_early_exit_heat_qte_and_fixed_stage_retry():
    """回归视频+群友速刷策略：
    1) Step 3 布粉（火候控制）识别为 heat_qte，速刷轻按 Space 瞬过，不误入牛奶打发控条卡死；
    2) 完整出杯满 fast_clear_cups 后回到 Step 1 立刻按 Esc -> 暂停左下「退出经营」-> 弹窗「确认」提前结算；
    3) 结算页兼容「跳过并退出 / 重新挑战 / 领取奖励」；指定第 5 关「大胆的新尝试」连刷时直接点「重新挑战」不回选关页。
    """
    ocr = _ScriptedOcr()
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    order = ["bean_fruity", "cup_medium", "base_milk"]
    f_s1 = _make_shelf_frame(1, orders=[order])
    f_s2 = _make_shelf_frame(2, orders=[order])

    heat_entries = [
        ("Step3 布粉", (60, 860, 260, 910), 0.99),
        ("火候控制", (1660, 890, 1820, 935), 0.99),
        ("精确火候", (1180, 440, 1340, 480), 0.98),
    ]
    pause_entries = [
        ("暂停中", (40, 70, 200, 120), 0.99),
        ("继续制作", (80, 820, 220, 860), 0.99),
        ("退出经营", (80, 895, 220, 935), 0.99),
    ]
    confirm_entries = [
        ("结束经营", (880, 420, 1040, 460), 0.99),
        ("是否结束当前的日常营业关卡？", (760, 500, 1160, 540), 0.98),
        ("取消", (760, 585, 880, 625), 0.99),
        ("确认", (1040, 585, 1160, 625), 0.99),
    ]
    claim_entries = [
        ("营业完成", (860, 210, 1060, 260), 0.99),
        ("255/300", (1700, 45, 1840, 85), 0.99),
        ("消耗：20", (1150, 820, 1320, 860), 0.99),
        ("跳过并退出", (560, 885, 760, 930), 0.99),
        ("重新挑战", (860, 885, 1060, 930), 0.99),
        ("领取奖励", (1150, 885, 1350, 930), 0.99),
    ]
    post_entries = [
        ("退出", (560, 885, 760, 930), 0.99),
        ("重新挑战", (860, 885, 1060, 930), 0.99),
    ]

    # 先验证各新增页面识别准确
    assert detect_coffee_page(blank, _ScriptedOcr(heat_entries), fast_making=True).page == "heat_qte"
    assert detect_coffee_page(blank, _ScriptedOcr(pause_entries)).page == "paused"
    assert detect_coffee_page(blank, _ScriptedOcr(confirm_entries)).page == "exit_confirm"
    assert detect_coffee_page(blank, _ScriptedOcr(claim_entries)).page == "claim_result"

    # 模拟 1 轮极速清票（设 fast_clear_cups=2 方便单测验证完整 2 杯 + 回到 Step 1 才早退）：
    # 第 1 杯: Step1 -> Step2 -> heat_qte
    # 第 2 杯: Step1 -> Step2 -> heat_qte
    # 第 2 杯完成后回到 Step1 -> 触发 Esc -> paused(点退出经营) -> exit_confirm(点确认) -> claim_result(领奖) -> post_result(退出)
    frames = [
        (f_s1, _step_label_ocr(1)),
        (f_s2, _step_label_ocr(2)),
        (blank, heat_entries),
        (f_s1, _step_label_ocr(1)),
        (f_s2, _step_label_ocr(2)),
        (blank, heat_entries),
        (f_s1, _step_label_ocr(1)),  # 确认 2 杯均已出杯，按 Esc 早退
        (blank, pause_entries),
        (blank, confirm_entries),
        (blank, claim_entries),
        (blank, post_entries),
    ]
    source = _StickySource(frames, ocr)

    class _FastClearInput(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() in ("SPACE", "ESC"):
                source.advance()

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            # 点「退出经营」(150, 915) /「确认」(1100, 605) /「领取奖励」(1250, 908) 时推进帧
            if (x, y) in ((150, 915), (1100, 605), (1250, 908)):
                source.advance()

    backend = _FastClearInput()
    ctx = BotContext(
        source,
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    cfg = CoffeeConfig(
        start_mode="in_game",
        tab="日常营业",
        stage_name="大胆的新尝试",
        auto_advance_stage=False,
        fast_clear=True,
        fast_clear_cups=2,
        skip_heat_qte=True,
        claim_reward=True,
        max_rounds=1,
    )
    summary = run_coffee(ctx, cfg)
    assert "出杯 2 杯" in summary
    assert "领奖 1 次" in summary
    assert "早退结算 1 次" in summary

    presses = [a["key"] for a in backend.actions if a["kind"] == "press"]
    # 2 杯各 3 次 SPACE（Step1 + Step2 + heat_qte 瞬过），满 2 杯后按 1 次 ESC 退出经营
    assert presses == ["SPACE", "SPACE", "SPACE", "SPACE", "SPACE", "SPACE", "ESC"]
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (150, 915) in clicks   # 暂停左下「退出经营」
    assert (1100, 605) in clicks  # 弹窗「确认」
    assert (1250, 908) in clicks  # 「领取奖励」

    # 额外验证：指定固定关卡「大胆的新尝试」连刷 2 轮时，即便 auto_advance_stage=True，
    # 结果页也必须直接点「重新挑战」(960, 908) 而不是点「退出」(660, 908) 绕回选关页！
    b_retry = DryRunInput()
    src_retry = _SequenceSource([(blank, post_entries), (blank, post_entries)], ocr)
    ctx_retry = BotContext(src_retry, ocr=ocr, input_backend=b_retry, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    run_coffee(
        ctx_retry,
        CoffeeConfig(tab="日常营业", stage_name="大胆的新尝试", auto_advance_stage=True, max_rounds=2),
    )
    retry_clicks = [(a["x"], a["y"]) for a in b_retry.actions if a["kind"] == "click"]
    assert retry_clicks == [(960, 908), (660, 908)]


def test_skip_and_exit_low_tickets_stops_at_stage_select_without_restarting():
    """回归：结算页票券不足点击「跳过并退出」直返选关页后，必须立即硬停，绝不再次点「开始制作」。"""
    ocr = _ScriptedOcr()
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    claim_low = [
        ("营业完成", (860, 210, 1060, 260), 0.99),
        ("10/300", (1700, 45, 1840, 85), 0.99),
        ("消耗：20", (1150, 820, 1320, 860), 0.99),
        ("跳过并退出", (560, 885, 760, 930), 0.99),
        ("领取奖励", (1150, 885, 1350, 930), 0.99),
    ]
    stage_entries = [
        ("日常营业", (120, 70, 260, 110), 0.99),
        ("峰值营业", (320, 70, 460, 110), 0.99),
        ("开始制作", (1520, 920, 1740, 980), 0.99),
    ]
    src = _SequenceSource([(blank, claim_low), (blank, stage_entries)], ocr)
    backend = DryRunInput()
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    summary = run_coffee(ctx, CoffeeConfig(start_mode="in_game", claim_reward=True, max_rounds=5))
    assert "跳过 1 次" in summary
    assert "空闲行程不足" in summary
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 只点了「跳过并退出」，返回选关页后绝不再点「开始制作」
    assert clicks == [(660, 908)]


def test_coffee_panel_stage_selector_and_fast_clear_controls():
    """验证咖啡工坊面板的日常关卡快捷选择（第 5 关群友推荐 / 第 7 关视频推荐）与极速清票配置持久化。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as td:
        host = ActivityHost(data_dir=Path(td))
        panel = CoffeePanel(host)
        try:
            idx_5 = panel.cmb_stage.findData("大胆的新尝试")
            idx_7 = panel.cmb_stage.findData("理论与实践")
            assert idx_5 > 0 and idx_7 > 0
            # 日常关卡文案不含“群友 / 视频”等非正式字样
            all_stage_texts = [panel.cmb_stage.itemText(i) for i in range(panel.cmb_stage.count())]
            assert all(("群友" not in t and "视频" not in t) for t in all_stage_texts)

            # 选中第 5 关「大胆的新尝试」+ 极速清票 5 杯：隐藏连刷轮数与普通出发按钮，显示「清完余下空闲行程」
            panel.cmb_stage.setCurrentIndex(idx_5)
            panel.chk_fast_clear.setChecked(True)
            panel.spn_fast_cups.setValue(5)
            # 选中固定关卡时推关策略应自动禁用
            assert panel.chk_auto_advance.isEnabled() is False
            assert panel.chk_auto_advance.isChecked() is False
            assert panel.spn_rounds.isHidden() is True
            assert panel.btn_start.isHidden() is True
            assert panel.btn_clear_all.isHidden() is False

            cfg = panel.save_config()
            assert cfg.stage_name == "大胆的新尝试"
            assert cfg.fast_clear is True
            assert cfg.clear_all_tickets is True
            assert cfg.fast_clear_cups == 5
            assert cfg.auto_advance_stage is False
            assert load_coffee_config(host.prefs_path("coffee")) == cfg

            # 关闭极速清票时恢复显示连刷轮数与出发执行按钮
            panel.chk_fast_clear.setChecked(False)
            assert panel.spn_rounds.isHidden() is False
            assert panel.btn_start.isHidden() is False
            assert panel.current_config().clear_all_tickets is False
            panel.chk_fast_clear.setChecked(True)

            # 切换至峰值营业时自动禁用关卡选择与极速清票、恢复连刷轮数，切回日常营业后恢复
            panel.cmb_tab.setCurrentIndex(1)
            assert panel.cmb_stage.isEnabled() is False
            assert panel.chk_fast_clear.isEnabled() is False
            assert panel.chk_fast_clear.isChecked() is False
            assert panel.spn_fast_cups.isEnabled() is False
            assert panel.spn_rounds.isHidden() is False
            assert panel.btn_start.isHidden() is False
            assert panel.current_config().fast_clear is False

            panel.cmb_tab.setCurrentIndex(0)
            assert panel.cmb_stage.isEnabled() is True
            assert panel.chk_fast_clear.isEnabled() is True
            assert panel.chk_fast_clear.isChecked() is True
            assert panel.spn_fast_cups.isEnabled() is True
            assert panel.spn_rounds.isHidden() is True
        finally:
            panel.shutdown()
            panel.close()
            app.processEvents()


def test_completed_porcelain_cup_filtering_and_revenue_streak_guard():
    """回归实机第七关早退挑战失败 Bug：
    1) 已完成点赞卡槽位 0 的纯白瓷盘成品杯，即使未跑 OCR（check_completed=False）也必须立刻被过滤，绝不误认成果香豆；
    2) 花体英文错拼 "This is elciious!" 也能被识别为已完成过渡卡跳过；
    3) parse_revenue 准确解析右上角营收（自动忽略 x/300 票券），若某杯出杯后营收未涨（错单断连击），
       必须将连续成功杯数归零并继续补做，绝不带着断连击早退导致挑战失败！
    """
    from svhp.activities.coffee import parse_revenue
    from svhp.activities.coffee.vision import is_order_card_completed

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert parse_revenue(blank, _ScriptedOcr([("EOD 378", (1750, 40, 1880, 85), 0.98)])) == 378
    assert parse_revenue(blank, _ScriptedOcr([("255/300", (1700, 40, 1860, 85), 0.99)])) is None

    # 1) 卡片 0 为白瓷高光咖啡杯（模拟 This is delicious! 成品杯），卡片 1 为真实酒香豆 + 大杯
    f_trans = _make_shelf_frame(1, orders=["completed", ["bean_wine", "cup_large"]])
    s0_x0, s0_y0, s0_x1, s0_y1 = DEFAULT_LAYOUT.order_slot_rects(0)[0]
    # 在槽位 0 画纯白高光瓷盘与咖啡杯（高 V 低 S）
    cv2.ellipse(f_trans, ((s0_x0 + s0_x1) // 2, (s0_y0 + s0_y1) // 2 + 8), (34, 24), 0, 0, 360, (242, 242, 245), -1)
    cv2.circle(f_trans, ((s0_x0 + s0_x1) // 2, (s0_y0 + s0_y1) // 2 - 2), 18, (35, 90, 165), -1)

    # 即使 check_completed=False 且无 OCR，也必须自动跳过卡片 0（白瓷杯）直接定位卡片 1
    active = extract_active_order_slots(f_trans, None, check_completed=False)
    assert active is not None and active.card_index == 1

    # 花体错拼 "This is elciious!" OCR 拦截
    c0_rect = DEFAULT_LAYOUT.order_card_rects[0]
    ocr_typo = _ScriptedOcr([("This is elciious!", (c0_rect[0] + 150, c0_rect[1] + 55, c0_rect[2] - 40, c0_rect[1] + 95), 0.88)])
    plain_card = np.full((160, 620, 3), (45, 42, 40), dtype=np.uint8)
    assert is_order_card_completed(plain_card, ocr_typo, card_roi=(0.01, 0.18, 0.35, 0.34), full_image=blank) is True

    # 2) 营收验真防断连击：fast_clear_cups=2，第 1 杯成功(0->60)，第 2 杯错单未涨分(仍 60 -> 连击归零)，
    #    必须继续补做第 3 杯(60->180, 连击=1) 和第 4 杯(180->378, 连击=2) 后才按 Esc 早退！
    ocr = _ScriptedOcr()
    order = ["bean_fruity", "cup_medium", "base_milk"]
    f_s1 = _make_shelf_frame(1, orders=[order])
    f_s2 = _make_shelf_frame(2, orders=[order])

    def _s1_with_rev(rev: int):
        return _step_label_ocr(1) + [(str(rev), (1780, 45, 1880, 85), 0.99)]

    pause_entries = [("退出经营", (80, 895, 220, 935), 0.99)]
    confirm_entries = [
        ("结束经营", (880, 420, 1040, 460), 0.99),
        ("确认", (1040, 585, 1160, 625), 0.99),
    ]
    post_entries = [("退出", (560, 885, 760, 930), 0.99), ("重新挑战", (860, 885, 1060, 930), 0.99)]

    frames = [
        (f_s1, _s1_with_rev(0)),    # 第 1 杯开始 (rev=0)
        (f_s2, _step_label_ocr(2)),
        (f_s1, _s1_with_rev(60)),   # 第 1 杯成功 (rev=60, streak=1) -> 开始第 2 杯
        (f_s2, _step_label_ocr(2)),
        (f_s1, _s1_with_rev(60)),   # 第 2 杯错单未涨分 (rev=60 -> streak 归零！绝不早退) -> 补做第 3 杯
        (f_s2, _step_label_ocr(2)),
        (f_s1, _s1_with_rev(180)),  # 第 3 杯成功 (rev=180, streak=1) -> 补做第 4 杯
        (f_s2, _step_label_ocr(2)),
        (f_s1, _s1_with_rev(378)),  # 第 4 杯成功 (rev=378, streak=2 >= 2) -> 此时才按 Esc 早退！
        (blank, pause_entries),
        (blank, confirm_entries),
        (blank, post_entries),
    ]
    source = _StickySource(frames, ocr)

    class _StreakInput(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() in ("SPACE", "ESC"):
                source.advance()

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if (x, y) in ((150, 915), (1100, 605)):
                source.advance()

    backend = _StreakInput()
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    summary = run_coffee(
        ctx,
        CoffeeConfig(start_mode="in_game", tab="日常营业", stage_name="理论与实践", fast_clear=True, fast_clear_cups=2, max_rounds=1),
    )
    assert "出杯 4 杯" in summary
    assert "早退结算 1 次" in summary
    presses = [a["key"] for a in backend.actions if a["kind"] == "press"]
    # 必须完整做了 4 杯（8 次 SPACE）拿满连续 2 次涨分，最后才按 1 次 ESC
    assert presses == ["SPACE"] * 8 + ["ESC"]


def test_overflow_tickets_above_300_claim_and_clear_all_tickets_mode():
    """回归评论区反馈：
    1) 补充空闲行程后溢出上限（如 420/300、1200/300）必须准确识别并正常领奖，绝不返回 None 误触发跳过；
    2) clear_all_tickets=True 无视 max_rounds=1，持续连刷直到余下票券 < 单次消耗后自动退出收尾；
    3) 选关页余量为 0/300 时，clear_all_tickets 直接安全结束绝不白开局；
    4) 第 7 关「理论与实践」中途断过连击但营收达到 >= 1000 时，立即满足目标 1 提前结算。
    """
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert parse_ticket_count(blank, _ScriptedOcr([("420/300", (1660, 45, 1840, 85), 0.99)])) == (420, 300)
    assert parse_ticket_count(blank, _ScriptedOcr([("1200/300", (1660, 45, 1860, 85), 0.99)])) == (1200, 300)

    # 1) 溢出 420/300 正常领奖（不跳过）
    ocr = _ScriptedOcr()
    claim_420 = [
        ("营业完成", (860, 210, 1060, 260), 0.99),
        ("420/300", (1680, 45, 1840, 85), 0.99),
        ("消耗：20", (1150, 820, 1320, 860), 0.99),
        ("跳过并退出", (560, 886, 760, 930), 0.99),
        ("重新挑战", (860, 886, 1060, 930), 0.99),
        ("领取奖励", (1150, 886, 1350, 930), 0.99),
    ]
    post_400 = [
        ("400/300", (1680, 45, 1840, 85), 0.99),
        ("退出", (560, 886, 760, 930), 0.99),
        ("重新挑战", (860, 886, 1060, 930), 0.99),
    ]
    b1 = DryRunInput()
    ctx1 = BotContext(_SequenceSource([(blank, claim_420), (blank, post_400)], ocr), ocr=ocr, input_backend=b1, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    s1 = run_coffee(ctx1, CoffeeConfig(start_mode="in_game", claim_reward=True, max_rounds=1))
    assert "领奖 1 次" in s1 and "跳过 0 次" in s1
    assert [(a["x"], a["y"]) for a in b1.actions if a["kind"] == "click"] == [(1250, 908), (660, 908)]

    # 2) clear_all_tickets=True（哪怕 max_rounds=1）：初始 45/300 消耗 20 -> 连刷 2 轮领奖 2 次，剩 5 < 20 自动点退出！
    claim_45 = [e if e[0] != "420/300" else ("45/300", e[1], e[2]) for e in claim_420]
    post_25 = [e if e[0] != "400/300" else ("25/300", e[1], e[2]) for e in post_400]
    claim_25 = [e if e[0] != "420/300" else ("25/300", e[1], e[2]) for e in claim_420]
    post_5 = [e if e[0] != "400/300" else ("5/300", e[1], e[2]) for e in post_400]
    b2 = DryRunInput()
    ctx2 = BotContext(
        _SequenceSource([(blank, claim_45), (blank, post_25), (blank, claim_25), (blank, post_5)], ocr),
        ocr=ocr,
        input_backend=b2,
        dry_run=False,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    s2 = run_coffee(
        ctx2,
        CoffeeConfig(start_mode="in_game", tab="日常营业", stage_name="理论与实践", clear_all_tickets=True, max_rounds=1),
    )
    assert "2 轮" in s2 and "领奖 2 次" in s2 and "余下空闲行程已清理完毕" in s2
    assert [(a["x"], a["y"]) for a in b2.actions if a["kind"] == "click"] == [
        (1250, 908),  # 第 1 轮领奖 (45 -> 25)
        (960, 908),   # 重新挑战
        (1250, 908),  # 第 2 轮领奖 (25 -> 5)
        (660, 908),   # 剩 5 < 20，点退出收尾
    ]

    # 3) 选关页余量 0/300：clear_all_tickets 立即安全退出，绝不点开始制作
    stage_0 = [
        ("日常营业", (120, 70, 260, 110), 0.99),
        ("峰值营业", (320, 70, 460, 110), 0.99),
        ("0/300", (1680, 45, 1840, 85), 0.99),
        ("开始制作", (1520, 920, 1740, 980), 0.99),
    ]
    b3 = DryRunInput()
    ctx3 = BotContext(_SequenceSource([(blank, stage_0), (blank, stage_0)], ocr), ocr=ocr, input_backend=b3, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    s3 = run_coffee(ctx3, CoffeeConfig(start_mode="in_game", clear_all_tickets=True))
    assert "余下空闲行程已清理完毕" in s3
    assert b3.actions == []

    # 4) 第 7 关中途断过连击（连击仅 1 < 5）但累计营收达到 1026 >= 1000 时，立即满足目标 1 提前结算！
    order = ["bean_fruity", "cup_medium", "base_milk"]
    f_s1 = _make_shelf_frame(1, orders=[order])
    f_s2 = _make_shelf_frame(2, orders=[order])
    pause_entries = [("退出经营", (80, 895, 220, 935), 0.99)]
    confirm_entries = [("结束经营", (880, 420, 1040, 460), 0.99), ("确认", (1040, 585, 1160, 625), 0.99)]
    frames_rev = [
        (f_s1, _step_label_ocr(1) + [("786", (1780, 45, 1880, 85), 0.99)]),
        (f_s2, _step_label_ocr(2)),
        (f_s1, _step_label_ocr(1) + [("1026", (1780, 45, 1880, 85), 0.99)]),  # 连击=1 < 5，但营收 1026 >= 1000 -> 立刻早退！
        (blank, pause_entries),
        (blank, confirm_entries),
        (blank, post_5),
    ]
    src_rev = _StickySource(frames_rev, ocr)

    class _RevInput(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() in ("SPACE", "ESC"):
                src_rev.advance()

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if (x, y) in ((150, 915), (1100, 605)):
                src_rev.advance()

    b4 = _RevInput()
    ctx4 = BotContext(src_rev, ocr=ocr, input_backend=b4, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    s4 = run_coffee(
        ctx4,
        CoffeeConfig(start_mode="in_game", tab="日常营业", stage_name="理论与实践", fast_clear=True, fast_clear_cups=5, max_rounds=1),
    )
    assert "早退结算 1 次" in s4
    assert [a["key"] for a in b4.actions if a["kind"] == "press"] == ["SPACE", "SPACE", "ESC"]


def test_order_slot_contiguous_cutoff_and_delayed_calibration_after_fade_in():
    """回归实机突然识别不了杯型 + 乱点牛奶 Bug：
    1) 订单槽位严格自左向右连续截断：slot 0/1 有图标、slot 2/3 为空暗底、slot 4 为卡片右端亮背景光斑时，
       必须在 slot 2 截断，绝不越界读取 slot 4 误认成牛奶；
    2) 开局入场淡入帧尚无订单时，绝不提前锁定 Step 1 货架模板，待真实订单与清晰货架出现后才校准并精准识别杯型！
    """
    # 1) 连续截断测试：构造只有 2 个图标（果香豆 + 中杯）的订单，并在 slot 4 放入亮白牛奶状光斑
    f_card = _make_shelf_frame(1, orders=[["bean_fruity", "cup_medium"]])
    s4 = DEFAULT_LAYOUT.order_slot_rects(0)[4]
    _paste_icon(f_card, s4, _draw_item_icon(s4[2] - s4[0], "base_milk"))
    active = extract_active_order_slots(f_card, None, check_completed=False)
    assert active is not None
    assert [idx for idx, _ in active.slot_patches] == [0, 1]

    # 2) 开局淡入过渡帧（右侧货架半黑模糊且左侧无订单）不得锁死校准；下一帧真实订单与清晰货架出现后必须精准点出豆子+中杯
    f_fade = (_make_shelf_frame(1, orders=[]) * 0.25).astype(np.uint8)
    f_real = _make_shelf_frame(1, orders=[["bean_fruity", "cup_medium"]])
    ocr = _ScriptedOcr()
    src = _SequenceSource(
        [
            (f_fade, _step_label_ocr(1)),
            (f_real, _step_label_ocr(1)),
            (f_real, _step_label_ocr(1)),  # 首次校准 0.25s 落稳重抓帧
            (f_real, _step_label_ocr(1)),
        ],
        ocr,
    )
    backend = DryRunInput()
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    run_coffee(ctx, CoffeeConfig(start_mode="in_game"), max_loops=2)
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert clicks[:2] == [_slot_center("bean_fruity"), _slot_center("cup_medium")]









