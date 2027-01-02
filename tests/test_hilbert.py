from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from svhp.activities import ActivityHost, discover_activities, get_activity
from svhp.activities.hilbert import (
    DEFAULT_LAYOUT,
    HilbertConfig,
    HilbertPanel,
    choose_best_card_index,
    choose_best_recommend_row,
    choose_best_unlocked_difficulty,
    detect_hilbert_page,
    detect_lobby_reward_red_dots,
    detect_near_golden_portal,
    find_claimable_points_slots,
    find_claimable_weekly_slots,
    find_door_labels,
    find_golden_door_blobs,
    find_interact_prompt,
    has_refill_risk,
    is_difficulty_locked,
    load_hilbert_config,
    parse_incentive_stamina,
    parse_room_progress,
    parse_shop_items,
    run_hilbert,
    save_hilbert_config,
)
from svhp.capture import CapturedFrame, CaptureError
from svhp.coords import CanvasTransform, norm_to_pixel_rect
from svhp.engine import BotContext, StopRequested, TaskTimeoutError, get_task
from svhp.errors import classify_error
from svhp.input import DryRunInput
from svhp.vision import OcrBox


def _fast_time_kwargs() -> dict:
    now = [0.0]
    return {
        "sleep_fn": lambda dt: now.__setitem__(0, now[0] + max(0.0, float(dt))),
        "clock_fn": lambda: now[0],
    }


def _blank_frame() -> np.ndarray:
    return np.full((1080, 1920, 3), (24, 24, 28), dtype=np.uint8)


class _ScriptedOcr:
    """离线假 OCR：按 ROI 过滤预设文字框，不加载 RapidOCR。"""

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

    def __init__(
        self,
        steps: list[tuple[np.ndarray, list[tuple[str, tuple[int, int, int, int], float]]]],
        ocr: _ScriptedOcr,
    ) -> None:
        self.steps = steps
        self.ocr = ocr
        self.idx = 0

    def grab(self) -> CapturedFrame:
        img, entries = self.steps[min(self.idx, len(self.steps) - 1)]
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


def _box(cx: int, cy: int, w: int = 80, h: int = 32) -> tuple[int, int, int, int]:
    return (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2)


# ---------- 1. 注册、配置与错误码 ----------


def test_hilbert_registration_and_no_eager_pyside6():
    specs = discover_activities()
    assert any(s.id == "hilbert" for s in specs)
    spec = get_activity("hilbert")
    assert spec.name == "希尔伯特旅馆"
    assert spec.mode == "auto"
    assert spec.order == 40
    assert get_task("hilbert").name == "希尔伯特旅馆"

    # CLI 发现与导入不应拉起 PySide6
    script = (
        "import sys; "
        "import svhp.activities.hilbert; "
        "from svhp.activities import discover_activities; "
        "specs = discover_activities(); "
        "assert 'PySide6' not in sys.modules; "
        "assert 'hilbert' in {s.id for s in specs}; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "OK" in proc.stdout


def test_hilbert_config_roundtrip_and_validation():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "activities" / "hilbert.json"
        # 缺失文件回退默认
        assert load_hilbert_config(p) == HilbertConfig()

        cfg = HilbertConfig(
            start_mode="in_game",
            play_mode="floor1_farm",
            tier_name="辉煌岁月层级",
            difficulty=2,
            max_rounds=5,
            door_preset="combat_high",
            card_strategy="first",
            supply_heal=True,
            supply_buy=False,
            incentive_mode="single",
            auto_claim_rewards=False,
            auto_defend=True,
        )
        save_hilbert_config(p, cfg)
        loaded = load_hilbert_config(p)
        assert loaded == cfg
        assert loaded.door_priority[1] == "精英战斗"

        # 损坏 JSON 安全回退
        p.write_text("{bad json", encoding="utf-8")
        assert load_hilbert_config(p) == HilbertConfig()

    with pytest.raises(ValueError):
        HilbertConfig(play_mode="invalid")
    with pytest.raises(ValueError):
        HilbertConfig(max_rounds=0)
    with pytest.raises(ValueError):
        HilbertConfig(incentive_mode="buy_crystal")


def test_hilbert_error_classification():
    assert classify_error("希尔伯特旅馆单轮运行超时").code == "SR-5005"
    assert classify_error("退房离店失败").code == "SR-5005"
    assert classify_error("未知异常", task_id="hilbert").code == "SR-5005"


# ---------- 2. 视觉识别核心特征与安全硬拦截 ----------


def test_vision_page_detection_and_refill_hard_block():
    img = _blank_frame()

    # 1) 消费/买精力硬拦截最高优先
    ocr_refill = _ScriptedOcr([("补充精力", _box(960, 460), 0.98)])
    assert has_refill_risk(img, ocr_refill) is True
    assert detect_hilbert_page(img, ocr_refill).page == "refill_blocked"

    # 2) 通用教程弹窗
    ocr_tut = _ScriptedOcr([
        ("希尔伯特旅馆-住宿激励", _box(720, 176), 0.99),
        ("确定", _box(961, 1010), 0.99),
    ])
    assert detect_hilbert_page(img, ocr_tut).page == "tutorial"

    # 3) 已获得 / 获得纪念品单卡弹窗
    ocr_obt = _ScriptedOcr([
        ("获得纪念品", _box(960, 60), 0.99),
        ("点击空白处关闭", _box(960, 888), 0.99),
    ])
    assert detect_hilbert_page(img, ocr_obt).page == "obtained"

    # 4) 四类战斗 HUD（普通 / 精英 / 无尽 / 首领）
    for obj_txt in ("击败所有敌人：2/6", "击败所有敌人：0/1", "限时击败更多的敌人", "击败雷可司·督察"):
        ocr_c = _ScriptedOcr([
            (obj_txt, _box(150, 270), 0.99),
            ("简化模式", _box(1860, 508), 0.98),
        ])
        assert detect_hilbert_page(img, ocr_c).page == "combat"

    # 5) 过滤「钩索」，只提取合法门牌
    ocr_doors = _ScriptedOcr([
        ("F 钩索", _box(960, 240), 0.99),
        ("战斗·困难", _box(720, 410), 0.98),
        ("补给商店", _box(1180, 410), 0.98),
    ])
    doors = find_door_labels(img, ocr_doors)
    assert [d.kind for d in doors] == ["战斗·困难", "补给商店"]

    # 6) 中央交互提示严格过滤钩索
    ocr_prompt = _ScriptedOcr([("开启战斗", _box(1097, 563), 0.99)])
    assert find_interact_prompt(img, ocr_prompt) == "开启战斗"
    ocr_hook = _ScriptedOcr([("钩索", _box(1097, 563), 0.99)])
    assert find_interact_prompt(img, ocr_hook) is None


def test_vision_pure_pixel_heuristics():
    # 1) 催化剂主控适配底部高亮检测（第 2 张带高对比适配条）
    img_cat = np.full((1080, 1920, 3), (120, 110, 100), dtype=np.uint8)
    cx1 = DEFAULT_LAYOUT.card_centers_x[1]
    img_cat[690:760, cx1 - 120:cx1] = (15, 15, 15)
    img_cat[690:760, cx1:cx1 + 120] = (240, 240, 240)
    assert choose_best_card_index(img_cat, "催化剂选择", strategy="smart") == 1
    assert choose_best_card_index(img_cat, "催化剂选择", strategy="first") == 0

    # 2) 礼宾卡稀有度（紫 > 蓝，金 > 紫）
    img_cc = np.full((1080, 1920, 3), (110, 95, 70), dtype=np.uint8)
    cx2 = DEFAULT_LAYOUT.card_centers_x[2]
    # HSV H=24(金) -> BGR 约 (40, 190, 230)
    img_cc[320:420, cx2 - 110:cx2 + 110] = (40, 190, 230)
    assert choose_best_card_index(img_cc, "礼宾卡选择", strategy="smart") == 2

    # 3) 推荐搭档：第 3 行 3 个彩色已拥有，第 1 行灰白未拥有
    img_rec = np.full((1080, 1920, 3), (90, 90, 90), dtype=np.uint8)
    ry2 = DEFAULT_LAYOUT.rec_row_ys[2]
    for px in DEFAULT_LAYOUT.rec_helper_xs:
        img_rec[ry2 - 28:ry2 + 28, px - 28:px + 28] = (30, 120, 240)
    assert choose_best_recommend_row(img_rec) == 2

    # 4) 大厅红点（仅检每周报酬与积分兑换，忽略会员特权）
    img_lobby = _blank_frame()
    # 在会员特权区域画红点（应忽略），在每周报酬与积分兑换区画红点（应检出）
    cv2.circle(img_lobby, (180, 186), 8, (30, 30, 240), -1)
    assert detect_lobby_reward_red_dots(img_lobby) == (False, False)
    cv2.circle(img_lobby, (180, 291), 8, (30, 30, 240), -1)
    cv2.circle(img_lobby, (136, 395), 8, (30, 30, 240), -1)
    assert detect_lobby_reward_red_dots(img_lobby) == (True, True)

    # 5) 每周报酬与积分兑换亮金可领 vs 绿勾已领
    img_wk = _blank_frame()
    wx0 = DEFAULT_LAYOUT.weekly_col_x0
    img_wk[380:408, wx0:wx0 + 135] = (50, 185, 220)  # 第 0 档亮金达成
    assert len(find_claimable_weekly_slots(img_wk)) == 1
    img_wk[430:500, wx0 + 20:wx0 + 110] = (40, 200, 70)  # 覆盖绿色对勾
    assert find_claimable_weekly_slots(img_wk) == []

    img_pt = _blank_frame()
    px0 = DEFAULT_LAYOUT.points_slot_x0
    img_pt[913:941, px0:px0 + 149] = (50, 185, 220)  # 第 1 档亮金达成
    assert len(find_claimable_points_slots(img_pt)) == 1
    img_pt[770:880, px0 + 20:px0 + 120] = (40, 200, 70)  # 覆盖绿色对勾
    assert find_claimable_points_slots(img_pt) == []

    # 6) 远距金光门洞检测
    img_far = _blank_frame()
    cv2.rectangle(img_far, (1120, 380), (1180, 500), (45, 195, 230), -1)
    blobs = find_golden_door_blobs(img_far)
    assert blobs and 1110 <= blobs[0][1] <= 1190

    # 7) 难度锁定检测（难度 I 亮起未锁，难度 IV 全暗已锁）
    img_diff = _blank_frame()
    d1x, d1y = DEFAULT_LAYOUT.tier_diff_centers[0]
    img_diff[d1y - 20:d1y + 20, d1x - 50:d1x + 50] = (230, 230, 230)
    assert is_difficulty_locked(img_diff, 1) is False
    assert is_difficulty_locked(img_diff, 4) is True


def test_parse_shop_items_and_incentive_stamina():
    img = _blank_frame()
    ocr = _ScriptedOcr([
        ("已售罄", _box(122, 271), 0.99),
        ("180", _box(122, 384), 0.99),
        ("180", _box(296, 384), 0.99),
        ("720", _box(122, 664), 0.99),
        ("300", _box(122, 943), 0.99),
        ("124/240", _box(1760, 60), 0.99),
        ("进度", _box(77, 131), 0.99),
        ("5/12", _box(82, 165), 0.99),
    ])
    items = parse_shop_items(img, ocr)
    assert [(i.category, i.price, i.sold_out) for i in items] == [
        ("催化剂", 180, True),
        ("催化剂", 180, False),
        ("礼宾卡", 720, False),
        ("纪念品", 300, False),
    ]
    assert parse_incentive_stamina(img, ocr) == (124, 240)
    assert parse_room_progress(img, ocr) == (5, 12)


def test_shop_seven_columns_and_continuation_row_use_rarity_before_score():
    """首屏最右列的金卡、下一行的紫卡、左边高分蓝卡应该按品质购买。"""
    from svhp.activities.hilbert.profiles import ShopItemEvaluation
    from svhp.activities.hilbert.runner import HilbertStats, _handle_shop

    img = _blank_frame()
    lines = [("2252", _box(1680, 60), 0.99), ("购买", _box(1662, 990), 0.99),
             ("礼宾卡", _box(85, 420), 0.99), ("纪念品", _box(85, 944), 0.99)]
    data = [
        (122, 540, 664, "蓝", (149, 130, 90), 120, 100),
        (1166, 540, 664, "金", (93, 176, 207), 360, 10),
        (818, 815, 910, "紫", (143, 96, 112), 180, 40),
    ]
    for x, y, price_y, color, bgr, price, _ in data:
        img[y + 35:y + 88, x - 72:x + 72] = bgr
        lines += [(color + "卡", _box(x, price_y - 42), 0.99), (str(price), _box(x, price_y), 0.99)]
    ocr = _ScriptedOcr(lines)
    items = parse_shop_items(img, ocr)
    assert [(i.category, i.name, i.rarity) for i in items] == [
        ("礼宾卡", "蓝卡", "蓝"), ("礼宾卡", "金卡", "金"), ("礼宾卡", "紫卡", "紫"),
    ]
    cache = {
        (it.row, it.col): ShopItemEvaluation((it.row, it.col), it.name, it.category, it.rarity,
                                             it.price, row[-1], True, "测试")
        for it, row in zip(items, data)
    }
    for expected in [(1, 6), (2, 4), (1, 0)]:
        ctx = BotContext(_SequenceSource([(img, lines)], ocr), ocr=ocr,
                         input_backend=DryRunInput(), dry_run=True, **_fast_time_kwargs())
        act, result = _handle_shop(ctx, ctx.grab(), DEFAULT_LAYOUT, HilbertStats(), inspected_cache=cache)
        assert act == "bought" and result == (expected, 2252)
        lines.append(("已售罄", _box(DEFAULT_LAYOUT.shop_col_xs[expected[1]], DEFAULT_LAYOUT.shop_row_ys[expected[0]]), 0.99))


def test_lobby_red_dots_ignore_wood_grain_and_wait_for_points_animation():
    from svhp.activities.hilbert.runner import _settle_reward_page

    img = _blank_frame()
    img[262:312, 148:159] = (49, 90, 168)
    img[373:377, 111:175] = (25, 35, 180)
    cv2.circle(img, (180, 188), 8, (36, 69, 236), -1)
    assert detect_lobby_reward_red_dots(img) == (False, False)
    cv2.circle(img, (151, 397), 7, (36, 69, 236), -1)
    assert detect_lobby_reward_red_dots(img) == (False, True)
    title = ("积分兑换", _box(175, 66), 0.99)
    ready = [title, ("29", _box(335, 526), 0.99), ("积分等级", _box(336, 606), 0.99)]
    ocr = _ScriptedOcr()
    src = _SequenceSource([(img, [title]), (img, [title]), (img, ready)], ocr)
    ctx = BotContext(src, ocr=ocr, input_backend=DryRunInput(), dry_run=True, **_fast_time_kwargs())
    frame = _settle_reward_page(ctx, ctx.grab(), "points_exchange", DEFAULT_LAYOUT)
    assert frame is not None and ocr.entries == ready


# ---------- 3. 状态机离线全流程演练（严禁发真输入） ----------


def test_runner_floor1_farm_and_post_reward_claim_dryrun():
    """验证第 1 关速刷退本 + 层级页点右上角返回 + 大厅红点自动领奖完整链路。"""
    img_lobby_rd = _blank_frame()
    cv2.circle(img_lobby_rd, (180, 291), 8, (30, 30, 240), -1)  # 每周报酬红点
    img_weekly_claim = _blank_frame()
    wx0 = DEFAULT_LAYOUT.weekly_col_x0
    img_weekly_claim[380:408, wx0:wx0 + 135] = (50, 185, 220)  # 500 档可领
    img_clean = _blank_frame()

    steps = [
        # 1) 通用首次教程弹窗 -> 点击确定
        (img_clean, [("希尔伯特旅馆-住宿激励", _box(720, 176), 0.99), ("确定", _box(961, 1010), 0.99)]),
        # 2) 第 1 关打完后进入选门态（进度 1/12） -> floor1_farm 触发按 Esc
        (img_clean, [("进度", _box(77, 131), 0.99), ("1/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99)]),
        # 3) 暂停中 -> 点击退出战斗
        (img_clean, [("暂停中", _box(177, 94), 0.99), ("继续", _box(167, 807), 0.99), ("退出战斗", _box(190, 985), 0.99)]),
        # 4) 住宿中止总战报 -> 1/1 轮完成点退出
        (img_clean, [("住宿中止", _box(960, 58), 0.99), ("退出", _box(794, 988), 0.99), ("重新挑战", _box(1128, 988), 0.99)]),
    ]
    ocr = _ScriptedOcr()
    src = _SequenceSource(steps, ocr)
    backend = DryRunInput()
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())

    cfg = HilbertConfig(start_mode="in_game", play_mode="floor1_farm", max_rounds=1)
    summary = run_hilbert(ctx, cfg, max_loops=10)
    assert "1 轮" in summary
    # 验证关键动作：点确定、按 ESC、点退出战斗、点退出
    keys = [a.get("key") for a in backend.actions if a["kind"] == "press"]
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert "ESC" in keys
    assert (961, 1010) in clicks
    assert (190, 985) in clicks
    assert (794, 988) in clicks

    # 另测收尾：层级页点右上角返回箭头 -> 大厅检测到每周报酬红点 -> 领取并关闭
    post_steps = [
        # 层级页（已满轮 -> 点右上角返回箭头 1851,62）
        (img_clean, [("辉煌岁月层级", _box(1515, 116), 0.99), ("推荐队伍等级", _box(1505, 198), 0.99), ("登记入住", _box(1640, 988), 0.99)]),
        # 大厅带每周报酬红点 -> 点击 128, 314
        (img_lobby_rd, [("辉煌岁月层级", _box(1235, 984), 0.99)]),
        # 每周报酬有可领档 -> 点击领取
        (img_weekly_claim, [("每周报酬", _box(677, 346), 0.99), ("功绩进度", _box(1605, 758), 0.99)]),
        # 已获得弹窗 -> 点击空白关闭
        (img_clean, [("已获得", _box(960, 233), 0.99), ("点击空白区域关闭", _box(961, 991), 0.99)]),
        # 每周报酬无可领 -> 点空白关闭回大厅
        (img_clean, [("每周报酬", _box(677, 346), 0.99), ("功绩进度", _box(1605, 758), 0.99)]),
        # 大厅无红点 -> 安全结束
        (img_clean, [("辉煌岁月层级", _box(1235, 984), 0.99)]),
    ]
    ocr2 = _ScriptedOcr()
    src2 = _SequenceSource(post_steps, ocr2)
    backend2 = DryRunInput()
    ctx2 = BotContext(src2, ocr=ocr2, input_backend=backend2, dry_run=True, **_fast_time_kwargs())
    # 直接在 max_rounds=1 且先过一帧退房离店页（但这里让 dry_run 演示：先把 rounds_done 推到 1 需要实机标志，使用 dry_run=False + DryRunInput！）
    ctx2_sim = BotContext(
        _SequenceSource(
            [
                (img_clean, [("退房离店", _box(960, 58), 0.99), ("退出", _box(794, 988), 0.99), ("重新挑战", _box(1128, 988), 0.99)]),
                *post_steps,
            ],
            ocr2,
        ),
        ocr=ocr2,
        input_backend=backend2,
        dry_run=False,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    summary2 = run_hilbert(ctx2_sim, HilbertConfig(start_mode="in_game", max_rounds=1, auto_claim_rewards=True), max_loops=15)
    assert "领奖 1 次" in summary2
    clicks2 = [(a["x"], a["y"]) for a in backend2.actions if a["kind"] == "click"]
    assert DEFAULT_LAYOUT.top_right_back_pos in clicks2
    assert DEFAULT_LAYOUT.lobby_weekly_click_pos in clicks2


def test_runner_incentive_safety_and_refill_block_and_f8_stop():
    """验证住宿激励精力不足必点放弃、买精力弹窗立即硬拦截、以及 F8 急停生效。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()

    # 1) 住宿激励设为双倍(120)，但当前精力仅 90/240 -> 强制点「放弃」
    src1 = _SequenceSource(
        [
            (img, [("90/240", _box(1760, 60), 0.99), ("放弃", _box(617, 760), 0.99), ("单倍领取", _box(1005, 760), 0.99), ("双倍领取", _box(1355, 758), 0.99)]),
            (img, [("补充精力", _box(960, 480), 0.99)]),
        ],
        ocr,
    )
    ctx1 = BotContext(src1, ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())
    res = run_hilbert(ctx1, HilbertConfig(start_mode="in_game", incentive_mode="double"), max_loops=5)
    assert "硬拦截" in res
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (617, 760) in clicks
    assert (1355, 758) not in clicks

    # 2) F8 急停立刻抛出 StopRequested
    ctx_stop = BotContext(src1, ocr=ocr, input_backend=DryRunInput(), dry_run=True, stop_check=lambda: True, **_fast_time_kwargs())
    with pytest.raises(StopRequested):
        run_hilbert(ctx_stop, HilbertConfig(start_mode="in_game"))


def test_runner_shop_buy_and_sidestep_and_card_recast():
    """验证商店自动买得起就买 → Esc 退出 → 左移绕开 NPC，以及催化剂重塑与三选一。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    steps = [
        # 催化剂重塑
        (img, [("催化剂重塑", _box(171, 64), 0.99), ("确认", _box(1717, 987), 0.99)]),
        # 商店：余额 200，催化剂价格 180 未售罄 -> 点击购买
        (img, [("商店", _box(135, 64), 0.99), ("200", _box(1682, 60), 0.99), ("180", _box(122, 384), 0.99), ("购买", _box(1663, 988), 0.99)]),
        # 买完后余额 20 -> 买不起按 ESC 退出商店
        (img, [("商店", _box(135, 64), 0.99), ("20", _box(1682, 60), 0.99), ("180", _box(122, 384), 0.99), ("购买", _box(1663, 988), 0.99)]),
        # 退回补给房 -> 自动向左绕开 NPC (A + W)
        (img, [("进度", _box(77, 131), 0.99), ("4/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99)]),
        # 触发急停停止演练
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())
    summary = run_hilbert(ctx, HilbertConfig(start_mode="in_game", supply_buy=True), max_loops=10)
    assert "选卡 0 次 / 重塑 1 次" in summary
    assert "商店购入 1 件" in summary
    key_downs = [a.get("key") for a in backend.actions if a["kind"] == "key_down"]
    # 退出商店后改为 S 后退 + D 右移绕开左侧餐桌与 NPC
    assert "S" in key_downs and "D" in key_downs
    assert "W" in key_downs


def test_recast_title_lingers_after_confirm_without_pressing_f_or_counting_twice():
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    image = _blank_frame()
    title = [("催化剂重塑", _box(171, 64), 0.99)]
    steps = [(image, [*title, ("确认", _box(1717, 987), 0.99)]), (image, title), (image, title)]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=True,
                     **_fast_time_kwargs())
    result = run_hilbert(ctx, HilbertConfig(start_mode="in_game"), max_loops=len(steps))
    assert "选卡 0 次 / 重塑 1 次" in result
    assert [a["kind"] for a in backend.actions] == ["click", "click"]


def test_runner_door_closed_loop_align_and_backout_and_unstuck():
    """验证闭环先对准再前进、贴门极高偏斜自动 S 后退 + 侧移、以及多次受阻调用「脱离卡死」。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()

    # 1) 顶部极高门牌（图 1 实测 y≈62）必须能被 find_door_labels 检出
    ocr_top = _ScriptedOcr([("战斗", _box(1551, 62), 0.99)])
    top_doors = find_door_labels(img, ocr_top)
    assert len(top_doors) == 1 and top_doors[0].kind == "战斗"

    # 2) 先对准、再前进：第 1 帧门牌偏右 (x=1360) 只转视角不按 W；第 2 帧对正中距中轴线 (x=885≈0.46) 才按 W
    backend1 = DryRunInput()
    hud_door = [
        ("进度", _box(77, 131), 0.99),
        ("1/8", _box(82, 165), 0.99),
        ("选择一扇门进入下一房间", _box(182, 304), 0.99),
    ]
    steps_align = [
        (img, [*hud_door, ("战斗", _box(1360, 260), 0.99)]),
        (img, [*hud_door, ("战斗", _box(885, 260), 0.99)]),
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx1 = BotContext(_SequenceSource(steps_align, ocr), ocr=ocr, input_backend=backend1, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx1, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=6)
    kinds_seq = [(a["kind"], a.get("key") or a.get("dx")) for a in backend1.actions if a["kind"] in ("move_rel", "key_down")]
    # 第一个动作一定是向右转视角，直到下一拍对正才出现 W
    assert kinds_seq[0][0] == "move_rel" and kinds_seq[0][1] > 0
    assert any(k == "key_down" and v == "W" for k, v in kinds_seq)

    # 3) 远距正常前进两步（即使门牌 y 几乎不变、场中存在 [F]钩索干扰字）绝不按 F 钩索、绝不误触发 S 倒退！
    backend_gr = DryRunInput()
    far_door_with_grapple = [*hud_door, ("F钩索", _box(574, 190), 0.92), ("战斗", _box(885, 290), 0.99)]
    steps_gr = [
        (img, far_door_with_grapple),  # 忽略钩索 -> 正常按 W 前进
        (img, far_door_with_grapple),  # 第 2 步 W 前进，不误判卡墙按 S！
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx_gr = BotContext(_SequenceSource(steps_gr, ocr), ocr=ocr, input_backend=backend_gr, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx_gr, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=6)
    presses_gr = [a.get("key") for a in backend_gr.actions if a["kind"] == "press"]
    kd_gr = [a.get("key") for a in backend_gr.actions if a["kind"] == "key_down"]
    assert "F" not in presses_gr
    assert kd_gr.count("W") == 2
    assert "S" not in kd_gr

    # 3b) 物理撞家具/长桌测试（左右场景纹丝不动，即便中左角色飘长发，也能立刻触发 1 阶跳跃越障 -> 2 阶 S+D 大步绕开 -> 3 阶 S+A 反向大绕！）
    rng = np.random.default_rng(7)
    wall_base = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 在左外侧与右半屏画高对比场景柱子纹理（静止不变）
    for x in range(80, 360, 40):
        cv2.rectangle(wall_base, (x, 260), (x + 18, 840), (140, 130, 120), -1)
    for x in range(1020, 1760, 60):
        cv2.rectangle(wall_base, (x, 260), (x + 24, 840), (150, 140, 130), -1)
    wall_frames = []
    for _ in range(5):
        wf = wall_base.copy()
        wf[360:920, 420:880] = rng.integers(0, 255, size=(560, 460, 3), dtype=np.uint8)
        wall_frames.append(wf)
    stagnant_door = [*hud_door, ("商店", _box(885, 290), 0.99)]
    backend_stag = DryRunInput()
    ctx_stag = BotContext(
        _SequenceSource(
            [
                (wall_frames[0], stagnant_door),  # 第 1 步 W 撞长桌
                (wall_frames[1], stagnant_door),  # diff=0 < 2.2 -> 当拍立刻触发第 1 阶：W + SPACE 跳越 + D 侧滑
                (wall_frames[2], stagnant_door),  # 再次 W 仍撞长桌
                (wall_frames[3], stagnant_door),  # diff=0 -> 第 2 阶：纯 S 大步后退 + A 反向大绕（绝不盲目 W 回扎）
                (img, [("补充精力", _box(960, 480), 0.99)]),
            ],
            ocr,
        ),
        ocr=ocr,
        input_backend=backend_stag,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx_stag, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=8)
    presses_stag = [a.get("key") for a in backend_stag.actions if a["kind"] == "press"]
    kd_stag = [a.get("key") for a in backend_stag.actions if a["kind"] == "key_down"]
    assert "SPACE" in presses_stag
    assert "S" in kd_stag
    assert "D" in kd_stag and "A" in kd_stag

    # 4) 贴脸巨型金门一门之隔（图 1 场景：金门在人物右侧 x=0.49..0.82）-> 自动执行 S 微退 + D 右移 + W 直穿！
    img_giant = np.full((1080, 1920, 3), (20, 20, 24), dtype=np.uint8)
    # 底部亮金雾气门槛 x=940..1580, y=760..980（HSV H≈24, S≈150, V≈210 -> BGR (60, 165, 210)）
    cv2.rectangle(img_giant, (940, 760), (1580, 980), (60, 165, 210), -1)
    # 左右垂直金光门边
    cv2.rectangle(img_giant, (940, 220), (985, 760), (50, 145, 190), -1)
    cv2.rectangle(img_giant, (1535, 220), (1580, 760), (50, 145, 190), -1)
    portal = detect_near_golden_portal(img_giant)
    assert portal is not None and portal.is_close_giant is True and portal.cx_norm > 0.60

    backend_p = DryRunInput()
    ctx_p = BotContext(
        _SequenceSource(
            [
                (img, [*hud_door, ("战斗", _box(920, 240), 0.99)]),  # 先靠近门牌置位 approached_door_recently，防砖墙/灯光误触发
                (img_giant, hud_door),
                (img, [("补充精力", _box(960, 480), 0.99)]),
            ],
            ocr,
        ),
        ocr=ocr,
        input_backend=backend_p,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx_p, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=5)
    kd_p = [a.get("key") for a in backend_p.actions if a["kind"] == "key_down"]
    assert kd_p[-3:] == ["S", "D", "W"]

    # 4b) 屏幕左边缘半入镜金门（图 2 场景：金门贴左缘 x=0.06..0.26）-> 自动向左转视角 (dx < 0) 把门转正！
    img_left_edge = np.full((1080, 1920, 3), (20, 20, 24), dtype=np.uint8)
    cv2.rectangle(img_left_edge, (120, 620), (500, 920), (60, 165, 210), -1)  # 左下金雾门槛
    cv2.rectangle(img_left_edge, (40, 80), (360, 220), (50, 145, 190), -1)    # 左上金门弧光
    p_left = detect_near_golden_portal(img_left_edge)
    assert p_left is not None and p_left.edge_side == "left"

    backend_l = DryRunInput()
    ctx_l = BotContext(
        _SequenceSource(
            [
                (img, [*hud_door, ("战斗", _box(920, 240), 0.99)]),
                (img_left_edge, hud_door),
                (img, [("补充精力", _box(960, 480), 0.99)]),
            ],
            ocr,
        ),
        ocr=ocr,
        input_backend=backend_l,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx_l, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=5)
    moves_l = [a.get("dx") for a in backend_l.actions if a["kind"] == "move_rel"]
    assert moves_l and all(dx < 0 for dx in moves_l)

    # 5) 卡门框贴边态（门牌 y=62 极高且偏右 x=1551）：先经历 4 阶物理 S+D / S+A 退避绕障，仅第 5 阶才作为最后兜底按 Esc -> 点「脱离卡死」
    backend2 = DryRunInput()
    stuck_door = [*hud_door, ("战斗", _box(1551, 62), 0.99)]
    steps_stuck = [
        (img, stuck_door),  # 1 阶门框脱困 -> 纯 S + D
        (img, stuck_door),  # 2 阶门框脱困 -> 纯 S + A
        (img, stuck_door),  # 3 阶门框脱困 -> 纯 S + D
        (img, stuck_door),  # 4 阶门框脱困 -> 纯 S + A
        (img, stuck_door),  # 5 阶极限死锁 -> 最后兜底按 ESC
        (img, [("暂停中", _box(177, 94), 0.99), ("继续", _box(167, 807), 0.99), ("脱离卡死", _box(1786, 986), 0.99)]),
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx2 = BotContext(_SequenceSource(steps_stuck, ocr), ocr=ocr, input_backend=backend2, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx2, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=12)
    kd2 = [a.get("key") for a in backend2.actions if a["kind"] == "key_down"]
    presses2 = [a.get("key") for a in backend2.actions if a["kind"] == "press"]
    clicks2 = [(a["x"], a["y"]) for a in backend2.actions if a["kind"] == "click"]
    assert kd2.count("S") == 4
    assert kd2.count("D") == 2
    assert kd2.count("A") == 2
    assert "ESC" in presses2
    assert (1786, 986) in clicks2


def test_runner_post_combat_navigates_directly_without_unstuck():
    """战后选完奖励进入选门态 -> 绝不滥用脱离卡死，直接原地按优先级对准目标门并用组合键/直行穿门。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    hud_2 = [
        ("进度", _box(77, 131), 0.99),
        ("2/12", _box(82, 165), 0.99),
        ("选择一扇门进入下一房间", _box(182, 304), 0.99),
    ]
    steps = [
        # 1) 战后选卡领取奖励
        (img, [("礼宾卡选择", _box(171, 64), 0.99), ("确认", _box(1717, 987), 0.99)]),
        # 2) 进入 2/12 选门态面对两扇门（左随机事件、右战斗大幅偏右 x=1340）-> 直接向右转向对准「战斗」，绝不按 ESC！
        (img, [*hud_2, ("随机事件", _box(620, 320), 0.99), ("战斗", _box(1340, 320), 0.99)]),
        # 3) 中等偏右（x=1100, dx≈+0.108, y=320）-> 远中距直接组合键斜跑 W+D 边靠近边对正
        (img, [*hud_2, ("战斗", _box(1100, 320), 0.99)]),
        # 4) 对正中轴 -> 按 W 直行穿门
        (img, [*hud_2, ("战斗", _box(885, 270), 0.99)]),
        # 5) 终止演练
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=10)

    # 1) 全程绝不点「脱离卡死」，仅终止帧 refill_blocked 有 1 次 ESC
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    presses = [a.get("key") for a in backend.actions if a["kind"] == "press"]
    assert (1786, 986) not in clicks
    assert presses.count("ESC") == 1

    # 2) 导航动作序列：大/中偏斜均先旋转视角把门牌文字居中（不斜跑卡门框）-> 居中后纯 W 直行
    nav_seq = [(a["kind"], a.get("key") or a.get("dx")) for a in backend.actions if a["kind"] in ("move_rel", "key_down", "key_up")]
    assert nav_seq[0][0] == "move_rel" and nav_seq[0][1] > 0
    kd_pairs = [(a["kind"], a["key"]) for a in backend.actions if a["kind"] in ("key_down", "key_up")]
    assert kd_pairs[:2] == [("key_down", "W"), ("key_up", "W")]


def test_runner_no_door_scans_then_repositions_before_ever_unstuck():
    """视野找不到门时，先微左看防人物头遮挡 -> 环视扫完一圈 -> 4 向换位探索绕开柱子/墙角，绝不一找不到门就脱离卡死。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    hud_2 = [
        ("进度", _box(77, 131), 0.99),
        ("2/12", _box(82, 165), 0.99),
        ("选择一扇门进入下一房间", _box(182, 304), 0.99),
    ]
    # 10 帧持续看不到门：第 1 帧先微左看(dx<0)，第 2..9 帧右转环视，第 10 帧触发换位探索(S 后退)，全程零 ESC！
    steps = [(img, hud_2) for _ in range(10)] + [(img, [("补充精力", _box(960, 480), 0.99)])]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=14)

    presses = [a.get("key") for a in backend.actions if a["kind"] == "press"]
    moves = [a["dx"] for a in backend.actions if a["kind"] == "move_rel"]
    key_downs = [a["key"] for a in backend.actions if a["kind"] == "key_down"]
    # 第 1 步必先向左微看 (dx < 0)，随后向右扫，扫完一圈后通过 S 换位探索，期间零 ESC 脱离卡死！
    assert moves[0] < 0
    assert any(dx > 0 for dx in moves[1:])
    assert "S" in key_downs
    assert presses.count("ESC") == 1  # 仅末尾终止帧 refill_blocked 的 1 次 ESC


def test_door_scan_probes_while_turning_and_recovers_on_timeout():
    """第七房全程无竖线时，不连续盲调俯仰，超时中断试探也能回正换位。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    clock = _fast_time_kwargs()
    ctx = BotContext(_SequenceSource([(img, [])], ocr), ocr=ocr, input_backend=backend, dry_run=True, **clock)
    nav = DoorNavigator(camera_wide=True, survey_pending=True)

    def step():
        return nav.step(ctx, ctx.grab(), door_priority=("战斗",), layout=DEFAULT_LAYOUT)

    for _ in range(3):
        assert step() == "continued"
    moves = [a for a in backend.actions if a["kind"] == "move_rel"]
    assert all(a["dx"] for a in moves)
    assert sum(a["dy"] for a in moves) == nav.probe_offset < 0
    assert max(max(abs(a["dx"]), abs(a["dy"])) for a in moves) <= 480
    clock["sleep_fn"](5.01)
    assert step() == "continued"
    assert sum(a["dy"] for a in backend.actions if a["kind"] == "move_rel") == 0
    assert [a["key"] for a in backend.actions if a["kind"] == "key_down"] == ["S"]
    assert nav.scan_started_at is None and nav.scan_step == nav.probe_offset == 0
    assert nav.reposition_step == 1 and nav.unstuck_used_in_room == 0

    # 换位后继续沿原方向扫，下探另一侧。新房不继承试探偏移或超时。
    for _ in range(2):
        assert step() == "continued"
    assert nav.probe_offset > 0
    nav.reset_room()
    assert nav.scan_started_at is None and nav.probe_offset == nav.reposition_step == 0


def test_door_scan_keeps_measured_pitch_when_wall_clears(monkeypatch):
    """试探时发现竖线，随后的环视与换位都不能再撤销已确认的俯角。"""
    from svhp.activities.hilbert import door_nav

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(_SequenceSource([(img, [])], ocr), ocr=ocr, input_backend=backend,
                     dry_run=True, **_fast_time_kwargs())
    nav = door_nav.DoorNavigator(camera_wide=True, scan_step=2, probe_offset=-1440)
    monkeypatch.setattr(door_nav, "estimate_pitch", lambda image: 5.0)
    nav.step(ctx, ctx.grab(), door_priority=("战斗",), layout=DEFAULT_LAYOUT)
    assert nav.pitch_deg == 5.0 and nav.probe_offset == 0
    nav._reposition_to_find_doors(ctx)
    assert nav.pitch_deg is None
    assert not any(a.get("dy") for a in backend.actions)


def test_door_on_scan_deadline_takes_priority_over_reposition():
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    clock = _fast_time_kwargs()
    ctx = BotContext(_SequenceSource([(img, [("战斗", _box(920, 380), 0.99)])], ocr),
                     ocr=ocr, input_backend=backend, dry_run=True, **clock)
    nav = DoorNavigator(camera_wide=True, scan_step=3, probe_offset=-2880, scan_started_at=0.0)
    clock["sleep_fn"](6.0)
    nav.step(ctx, ctx.grab(), door_priority=("战斗",), layout=DEFAULT_LAYOUT)
    assert nav.last_target_kind == "战斗" and nav.scan_started_at is None
    assert nav.probe_offset == nav.reposition_step == 0
    assert [a["key"] for a in backend.actions if a["kind"] == "key_down"] == ["W"]


def test_runner_door_right_ahead_never_interrupted_by_timeout():
    """门就在眼前（y<=0.24）或常规耗时（30s）绝不触发脱离卡死；仅门不在眼前且超 75s 极端死锁才触发最后兜底。"""
    img_a = np.full((1080, 1920, 3), (30, 30, 35), dtype=np.uint8)
    img_b = np.full((1080, 1920, 3), (75, 70, 65), dtype=np.uint8)  # 制造正常移动帧差避免触发撞墙检测
    hud_2 = [
        ("进度", _box(77, 131), 0.99),
        ("2/12", _box(82, 165), 0.99),
        ("选择一扇门进入下一房间", _box(182, 304), 0.99),
    ]

    # 场景 A：门就在眼前 (x=885, y=180, y_norm=0.167 <= 0.24)，时钟直接跳过 80s -> 宽限并继续 W 穿门，不按 ESC
    ocr1 = _ScriptedOcr()
    backend1 = DryRunInput()
    t1 = [0.0]

    def _clock1() -> float:
        t1[0] += 40.0
        return t1[0]

    ctx1 = BotContext(
        _SequenceSource(
            [
                (img_a, [*hud_2, ("战斗", _box(885, 180), 0.99)]),
                (img_b, [*hud_2, ("战斗", _box(885, 175), 0.99)]),
                (img_a, [("补充精力", _box(960, 480), 0.99)]),
            ],
            ocr1,
        ),
        ocr=ocr1,
        input_backend=backend1,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
        clock_fn=_clock1,
    )
    run_hilbert(ctx1, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=6)
    kd1 = [a.get("key") for a in backend1.actions if a["kind"] == "key_down"]
    presses1 = [a.get("key") for a in backend1.actions if a["kind"] == "press"]
    assert kd1.count("W") == 2
    assert presses1.count("ESC") == 1  # 仅终止帧 refill_blocked 的 1 次 ESC，选门期间零误触

    # 场景 B：门不在眼前且单房耗时仅 30s -> 正常环视不按 ESC；超 75s 极端死锁才触发最后兜底脱离卡死
    ocr2 = _ScriptedOcr()
    backend2 = DryRunInput()
    t2 = [0.0]

    def _clock2() -> float:
        t2[0] += 30.0
        return t2[0]

    ctx2 = BotContext(
        _SequenceSource(
            [
                (img_a, hud_2),  # t=30 -> 进入记录
                (img_b, hud_2),  # t=60 (经过 30s < 75s) -> 仅环视，不触发 ESC
                (img_a, hud_2),  # t=90 (经过 60s < 75s) -> 仅环视，不触发 ESC
                (img_b, hud_2),  # t=120 (经过 90s >= 75s) -> 极端死锁最后兜底按 ESC
                (img_a, [("暂停中", _box(177, 94), 0.99), ("脱离卡死", _box(1786, 986), 0.99)]),
                (img_b, [("补充精力", _box(960, 480), 0.99)]),
            ],
            ocr2,
        ),
        ocr=ocr2,
        input_backend=backend2,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
        clock_fn=_clock2,
    )
    run_hilbert(ctx2, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=10)
    clicks2 = [(a["x"], a["y"]) for a in backend2.actions if a["kind"] == "click"]
    moves2 = [a["dx"] for a in backend2.actions if a["kind"] == "move_rel"]
    assert len(moves2) >= 2  # 前 60s 内都在正常环视寻门
    assert (1786, 986) in clicks2


def test_runner_door_low_sensitivity_strafe_and_semi_open_portal():
    """回归：近距偏斜直接用 D 横移对正（不依赖鼠标灵敏度、不撞门扇）+ 临门门牌消失不乱扫 + 半透明单侧金门检出。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()
    hud_door = [
        ("进度", _box(77, 131), 0.99),
        ("1/8", _box(82, 165), 0.99),
        ("选择一扇门进入下一房间", _box(182, 304), 0.99),
    ]

    # 1) 半透明贴脸巨门（上腔深暗、下腔透出亮棕色木地板、仅右侧单柱金光门框、底部流淌金雾右溢）必须精准检出
    img_semi = np.full((1080, 1920, 3), (38, 42, 52), dtype=np.uint8)
    cv2.rectangle(img_semi, (985, 110), (1250, 480), (24, 30, 38), -1)
    cv2.rectangle(img_semi, (985, 480), (1250, 800), (58, 92, 138), -1)
    cv2.rectangle(img_semi, (1232, 110), (1252, 800), (50, 145, 195), -1)
    cv2.rectangle(img_semi, (985, 800), (1330, 1025), (60, 165, 210), -1)
    p_semi = detect_near_golden_portal(img_semi)
    assert p_semi is not None and p_semi.is_close_giant is True and p_semi.cx_norm > 0.55

    # 2) 近距 y=0.22 偏右（模拟图三日志 x=0.573, dx=+0.133）：直接用 D 横移平移身体对正门洞，对正后 W 前进，
    #    门牌升出屏幕顶后走临门接力 W 直穿，全程无原地乱扫与 ESC！
    backend1 = DryRunInput()
    steps_low = [
        (img, [*hud_door, ("战斗", _box(1100, 238), 0.99)]),  # 近距偏右 -> 直接 D 横移平移对正！
        (img, [*hud_door, ("战斗", _box(902, 238), 0.99)]),   # 居中 0.47 -> 按 W 前进并置位 approached_door_recently
        (img, hud_door),                                       # 门牌升出屏幕顶 -> 临门接力直穿 W，绝不原地水平乱扫！
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx1 = BotContext(_SequenceSource(steps_low, ocr), ocr=ocr, input_backend=backend1, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx1, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=8)
    nav_actions = [(a["kind"], a.get("key") or a.get("dx")) for a in backend1.actions if a["kind"] in ("move_rel", "key_down")]
    assert nav_actions[0][0] == "move_rel" and nav_actions[0][1] > 0
    assert nav_actions[1:] == [("key_down", "W"), ("key_down", "W")]


def test_runner_pre_interact_overshoot_backtrack_and_obstacle_jump_bypass():
    """回归：随机事件房走过头（任务框仍提示与目标交互但浮标消失）时立刻 S 回退找回目标而非继续 W 顶锁门；遇矮桌挡路自动跳跃/大弧绕行。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()
    hud_event = [
        ("进度", _box(77, 131), 0.99),
        ("7/8", _box(82, 165), 0.99),
        ("与目标交互后进行随机事件", _box(182, 304), 0.99),
    ]

    # 1) 模拟图 1 -> 图 3 -> 图 2：第 1 帧看到随机事件 (x=700≈0.365) 短步 W 贴近 -> 第 2 帧走过头浮标消失 ->
    #    立刻按 S 回退找回（绝不继续按 W 撞红叉门！）-> 第 3 帧出现 [F] 开启事件 -> 立刻按 F！
    backend1 = DryRunInput()
    steps_overshoot = [
        (img, [*hud_event, ("随机事件", _box(930, 295), 0.99)]),
        (img, hud_event),  # 走过头：任务框仍显示「与目标交互后进行随机事件」，但 beacon 消失！
        (img, [*hud_event, ("开启事件", _box(1097, 563), 0.99)]),
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx1 = BotContext(_SequenceSource(steps_overshoot, ocr), ocr=ocr, input_backend=backend1, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx1, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=8)
    kd1 = [a["key"] for a in backend1.actions if a["kind"] == "key_down"]
    presses1 = [a["key"] for a in backend1.actions if a["kind"] == "press"]
    # 第 1 步短步 W 靠近，第 2 步走过头立刻按 S 回退（不是 W！），第 3 步按 F 开启事件
    assert kd1 == ["W", "S"]
    assert "F" in presses1

    # 2) 随机事件房被矮茶几/前台桌挡住（纯场景帧差静止）：第 1 阶尝试 W+SPACE 跳越+侧绕，第 2 阶 S 后退+反侧大弧线绕行
    wall_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for x in range(80, 360, 40):
        cv2.rectangle(wall_img, (x, 260), (x + 18, 840), (145, 135, 125), -1)
    for x in range(1020, 1760, 60):
        cv2.rectangle(wall_img, (x, 260), (x + 24, 840), (155, 145, 135), -1)
    backend2 = DryRunInput()
    stuck_event = [*hud_event, ("随机事件", _box(930, 295), 0.99)]
    steps_blocked = [
        (wall_img, stuck_event),  # 第 1 步 W 逼近撞茶几
        (wall_img, stuck_event),  # 静止 -> 1 阶 W+SPACE 跳越 + 侧绕
        (wall_img, stuck_event),  # 再次 W 逼近仍受阻
        (wall_img, stuck_event),  # 静止 -> 2 阶 S 后退 + 反侧大弧绕行
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx2 = BotContext(_SequenceSource(steps_blocked, ocr), ocr=ocr, input_backend=backend2, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx2, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=8)
    kd2 = [a["key"] for a in backend2.actions if a["kind"] == "key_down"]
    presses2 = [a["key"] for a in backend2.actions if a["kind"] == "press"]
    assert "SPACE" in presses2
    assert "S" in kd2
    assert ("A" in kd2) and ("D" in kd2)


def test_runner_todo_card_never_clicks_weekly_points_and_waits_after_reward():
    """回归：待办事项大卡绝不误点左上「每周积分」；旅馆内领奖（选卡/重塑/获得弹窗/激励领取）后均静候 2.5s；大世界启动走轻量快检。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()

    # 1) 待办事项页同时存在「每周积分810/3000」(conf=1.0, y=356) 与「希尔伯特旅馆」(conf=1.0, y=691) -> 必点 (574, 691) 绝不点 (411, 356)
    todo_tabs = [
        ("城中漫游", _box(398, 238), 1.0),
        ("历练", _box(665, 238), 1.0),
        ("希尔伯特旅馆", _box(954, 238), 1.0),
    ]
    todo_card_with_title = [
        *todo_tabs,
        ("每周积分810/3000", _box(411, 356), 1.0),
        ("希尔伯特旅馆", _box(574, 691), 1.0),
        ("积分兑换", _box(420, 766), 1.0),
    ]
    todo_card_no_title = [
        *todo_tabs,
        ("每周积分810/3000", _box(411, 356), 1.0),
        ("积分兑换", _box(420, 766), 1.0),
    ]
    backend1 = DryRunInput()
    ctx1 = BotContext(
        _SequenceSource(
            [
                (img, todo_card_with_title),
                (img, todo_card_no_title),
                (img, [("补充精力", _box(960, 480), 0.99)]),
            ],
            ocr,
        ),
        ocr=ocr,
        input_backend=backend1,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx1, HilbertConfig(start_mode="in_game"), max_loops=6)
    clicks1 = [(a["x"], a["y"]) for a in backend1.actions if a["kind"] == "click"]
    assert (411, 356) not in clicks1
    assert (420, 766) not in clicks1
    assert (574, 691) in clicks1
    assert DEFAULT_LAYOUT.todo_card_enter_pos in clicks1

    # 2) 旅馆内领奖（三选一选卡、催化剂重塑、获得弹窗、住宿激励领取）后均静候 2.5s
    slept: list[float] = []
    now = [0.0]

    def _sleep(dt: float) -> None:
        slept.append(float(dt))
        now[0] += max(0.0, float(dt))

    backend2 = DryRunInput()
    ctx2 = BotContext(
        _SequenceSource(
            [
                (img, [("礼宾卡选择", _box(171, 64), 0.99), ("确认", _box(1717, 987), 0.99)]),
                (img, [("催化剂重塑", _box(171, 64), 0.99), ("确认", _box(1717, 987), 0.99)]),
                (img, [("获得纪念品", _box(960, 60), 0.99), ("点击空白处关闭", _box(960, 888), 0.99)]),
                (img, [("120/240", _box(1760, 60), 0.99), ("放弃", _box(617, 760), 0.99), ("单倍领取", _box(1005, 760), 0.99), ("双倍领取", _box(1355, 758), 0.99)]),
                (img, [("补充精力", _box(960, 480), 0.99)]),
            ],
            ocr,
        ),
        ocr=ocr,
        input_backend=backend2,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=_sleep,
        clock_fn=lambda: now[0],
    )
    run_hilbert(ctx2, HilbertConfig(start_mode="in_game", incentive_mode="single"), max_loops=8)
    # 4 次旅馆内领奖动作，每次至少等待 1.5s（总计 >= 6.0s 且不超过 8.0s）
    assert 6.0 <= sum(slept) <= 8.0

    # 3) 大世界 HUD 启动走轻量快检（避免 16+ 次无效旅馆外层 ROI OCR 拖慢启动）
    class _CountingOcr(_ScriptedOcr):
        def __init__(self, entries):
            super().__init__(entries)
            self.calls = 0

        def read(self, image, *, roi=None, use_cache=None):
            self.calls += 1
            return super().read(image, roi=roi, use_cache=use_cache)

    hud_ocr = _CountingOcr([
        ("功能轮盘", _box(1800, 900), 0.99),
        ("冲刺", _box(1800, 940), 0.99),
        ("跳跃", _box(1800, 980), 0.99),
    ])
    backend3 = DryRunInput()
    ctx3 = BotContext(
        _SequenceSource([(img, hud_ocr.entries)], hud_ocr),
        ocr=hud_ocr,
        input_backend=backend3,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    res3 = run_hilbert(ctx3, HilbertConfig(start_mode="navigate"), max_loops=3)
    assert "自动导航" in res3
    assert hud_ocr.calls <= 8


def test_runner_door_memory_recall_and_angled_close_door_fix():
    """回归：图一斜看贴门(x=0.304, y=0.110)先微退+左转正对门洞防撞右门柱；图二丢视野后靠 DoorMemory 一键左转回看，绝不原地瞎转圈！"""
    img = _blank_frame()
    ocr = _ScriptedOcr()
    hud_3 = [
        ("进度", _box(77, 131), 0.99),
        ("3/8", _box(82, 165), 0.99),
        ("选择一扇门进入下一房间", _box(182, 304), 0.99),
    ]

    # 1) 第 1 帧模拟图一：补给商店在左上方 (675, 119 -> x=0.352, y=0.110, 相对实测 target=0.472 为 dx=-0.120)，镜头斜对着右墙 -> 必先 S 微退 + 左转视角 (dx < 0)
    #    第 2 帧模拟图二：门牌丢失 -> DoorMemory 已记住门在左前方，直接 S 微退 + 左转一键回看，绝不向右转圈！
    backend1 = DryRunInput()
    steps = [
        (img, [*hud_3, ("补给商店", _box(675, 119), 0.99)]),
        (img, hud_3),
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx1 = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend1, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx1, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=6)
    kd1 = [a["key"] for a in backend1.actions if a["kind"] == "key_down"]
    moves1 = [a["dx"] for a in backend1.actions if a["kind"] == "move_rel"]
    # 两次动作均先微退防贴柱，且全程向左转正/回看门洞（无盲目 W 撞柱、无向右乱扫）
    assert "W" not in kd1
    assert kd1.count("S") == 2
    assert len(moves1) >= 2 and all(dx < 0 for dx in moves1)

    # 2) 领奖 1.5s 后进入选门态且首帧无门（即使墙上有金色壁灯）-> 先原地不动转视角扫到门后才开始 W 移动！
    img_lamp = _blank_frame()
    cv2.rectangle(img_lamp, (1040, 260), (1095, 340), (45, 195, 230), -1)  # 模拟图一右侧墙面金色壁灯干扰
    backend2 = DryRunInput()
    steps_survey = [
        (img, [("礼宾卡选择", _box(171, 64), 0.99), ("确认", _box(1717, 987), 0.99)]),
        (img_lamp, hud_3),                                    # 刚领完奖首帧无门 -> 原地不动先转视角扫，绝不追壁灯按 W！
        (img, [*hud_3, ("战斗", _box(885, 290), 0.99)]),       # 扫到门后立刻结束原地初扫，对正按 W 移动
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx2 = BotContext(_SequenceSource(steps_survey, ocr), ocr=ocr, input_backend=backend2, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx2, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=8)
    nav2 = [(a["kind"], a.get("key") or a.get("dx")) for a in backend2.actions if a["kind"] in ("move_rel", "key_down")]
    # 第一个导航动作必是原地转视角（不追壁灯按 W），扫到门后才出现 W
    assert nav2[0][0] == "move_rel"
    assert nav2[-1] == ("key_down", "W")


def test_weekly_and_points_partial_bar_not_claimable_and_retry_guard():
    """回归：半截金色进度条（如每周报酬 1500 档半满或积分兑换未满级）绝不误判为可领；积分兑换支持左侧「积分等级」双锚点；同格连点 3 次无变化自动防死循环退出。"""
    # 1) 每周报酬：第 0 档全满亮金(可领)，第 1 档仅左半截亮金(55% 未满，如 1260/3000 时的 1500 档) -> 仅返回第 0 档！
    img_wk = _blank_frame()
    wx0 = DEFAULT_LAYOUT.weekly_col_x0
    wx1 = wx0 + DEFAULT_LAYOUT.weekly_col_step
    img_wk[380:408, wx0:wx0 + 135] = (50, 185, 220)        # 全满达成
    img_wk[380:408, wx1:wx1 + 78] = (50, 185, 220)         # 仅左半截未满（最右端暗灰）
    wk_slots = find_claimable_weekly_slots(img_wk)
    assert len(wk_slots) == 1 and wk_slots[0][0] == (wx0 + wx0 + 135) // 2

    # 2) 积分兑换：第 0 档全满亮金(可领)，第 1 档左 70% 亮金未填满右尾 -> 仅返回第 0 档！
    img_pt = _blank_frame()
    px0 = DEFAULT_LAYOUT.points_slot_x0
    px1 = px0 + DEFAULT_LAYOUT.points_slot_step
    img_pt[913:941, px0:px0 + 149] = (50, 185, 220)        # 全满达成
    img_pt[913:941, px1:px1 + 95] = (50, 185, 220)         # 左 64% 未满（最右尾暗灰）
    pt_slots = find_claimable_points_slots(img_pt)
    assert len(pt_slots) == 1 and pt_slots[0][0] == (px0 + px0 + 149) // 2

    # 3) 积分兑换左侧「积分等级」双锚点识别（即使左上小字被监控 OSD 干扰也能精准识别）
    ocr_hero = _ScriptedOcr([("积分等级", _box(338, 606), 0.99)])
    assert detect_hilbert_page(img_pt, ocr_hero).page == "points_exchange"

    # 4) 同格连续点击 3 次后画面仍不变 -> 自动放弃并点击右上角返回箭头回大厅，绝不死循环
    ocr_loop = _ScriptedOcr()
    backend = DryRunInput()
    steps = [
        (img_pt, [("积分等级", _box(338, 606), 0.99)]),
        (img_pt, [("积分等级", _box(338, 606), 0.99)]),
        (img_pt, [("积分等级", _box(338, 606), 0.99)]),
        (img_pt, [("积分等级", _box(338, 606), 0.99)]),  # 第 4 拍触发防死循环 -> 点击右上角返回箭头
        (_blank_frame(), [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx = BotContext(_SequenceSource(steps, ocr_loop), ocr=ocr_loop, input_backend=backend, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", auto_claim_rewards=True), max_loops=8)
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert clicks.count(pt_slots[0]) == 3
    assert DEFAULT_LAYOUT.top_right_back_pos in clicks


    # 5) 数字硬比对：每周报酬功绩 1460/3000，即使 1500 档顶条 99% 全金且无绿勾，因 1460 < 1500 绝不可领！
    img_wk_num = _blank_frame()
    for i in range(3):
        cx0 = DEFAULT_LAYOUT.weekly_col_x0 + i * DEFAULT_LAYOUT.weekly_col_step
        img_wk_num[380:408, cx0:cx0 + 135] = (50, 185, 220)  # 500/1000/1500 全部画满金
        if i < 2:
            img_wk_num[430:500, cx0 + 20:cx0 + 110] = (40, 200, 70)  # 500/1000 已领绿勾
    ocr_wk_1460 = _ScriptedOcr([
        ("1460", _box(1670, 794), 1.0),
        ("/3000", _box(1771, 812), 1.0),
        ("500", _box(588, 412), 1.0),
        ("1000", _box(738, 412), 1.0),
        ("1500", _box(888, 412), 1.0),
    ])
    assert find_claimable_weekly_slots(img_wk_num, ocr_wk_1460) == []
    # 若功绩达到 1500/3000，则 1500 档立刻变为可领！
    ocr_wk_1500 = _ScriptedOcr([
        ("1500", _box(1670, 794), 1.0),
        ("/3000", _box(1771, 812), 1.0),
        ("500", _box(588, 412), 1.0),
        ("1000", _box(738, 412), 1.0),
        ("1500", _box(888, 412), 1.0),
    ])
    assert len(find_claimable_weekly_slots(img_wk_num, ocr_wk_1500)) == 1

    # 6) 积分兑换等级数字硬比对：当前等级 2，即使第 3 格全金也不得领取；道具详情弹窗自动按 Esc 关闭
    img_pt_num = _blank_frame()
    for i in range(3):
        qx0 = DEFAULT_LAYOUT.points_slot_x0 + i * DEFAULT_LAYOUT.points_slot_step
        img_pt_num[913:941, qx0:qx0 + 149] = (50, 185, 220)
    ocr_pt_lv2 = _ScriptedOcr([("2", _box(338, 526), 1.0), ("积分等级", _box(336, 606), 1.0)])
    assert len(find_claimable_points_slots(img_pt_num, ocr_pt_lv2)) == 2
    ocr_detail = _ScriptedOcr([("道具详情", _box(544, 244), 0.99)])
    assert detect_hilbert_page(_blank_frame(), ocr_detail).page == "item_detail"


def test_fast_in_run_ocr_pruning_and_silent_wait_heartbeat(caplog):
    """验证局内 fast_in_run OCR 剪枝跳过外层 ROI 提速、连续 4 拍后自动全量兜底接管外层页，以及静默等待超 4s 输出低频心跳日志。"""
    import logging

    class _CountingOcr(_ScriptedOcr):
        def __init__(self, entries=None):
            super().__init__(entries or [])
            self.calls = 0

        def read(self, image, *, roi=None, use_cache=None):
            self.calls += 1
            return super().read(image, roi=roi, use_cache=use_cache)

    img = _blank_frame()
    # 1) 对比 unknown 过场帧下 fast_in_run=True vs False 的 OCR 调用次数：剪枝至少减少 7 次外层无效 OCR
    ocr_fast = _CountingOcr([])
    assert detect_hilbert_page(img, ocr_fast, fast_in_run=True).page == "unknown"
    ocr_full = _CountingOcr([])
    assert detect_hilbert_page(img, ocr_full, fast_in_run=False).page == "unknown"
    assert ocr_fast.calls <= 10
    assert ocr_full.calls - ocr_fast.calls >= 8

    # 2) 主循环处于局内（选完卡进入 in_run=True）后持续过场 unknown 超过 5s -> 输出心跳日志（不刷屏）；
    #    且第 4 拍 unknown 自动切回全量扫描，无缝识别并接管意外退出的大厅页！
    t = [0.0]

    def _clock() -> float:
        return t[0]

    def _sleep(dt: float) -> None:
        t[0] += max(0.0, float(dt))

    ocr_run = _ScriptedOcr()
    lobby_frame = [("辉煌岁月层级", _box(1235, 984), 0.99)]
    steps = [
        # 进局内（选卡）
        (img, [("礼宾卡选择", _box(171, 64), 0.99), ("确认", _box(1717, 987), 0.99)]),
        # 持续 4 帧 unknown 过场（unknown_streak 累至 4），同时推进时钟触发心跳
        (img, []),
        (img, []),
        (img, []),
        (img, []),
        # 第 5 帧（unknown_streak=4 触发全量探测）意外退回大厅 -> 自动识别大厅并点选层级
        (img, lobby_frame),
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    # 自定义每次 grab 时时钟递增 2.2s，确保在 unknown 期间跨越 4.0s 心跳门槛
    class _SteppingSource(_SequenceSource):
        def grab(self):
            t[0] += 2.2
            return super().grab()

    backend = DryRunInput()
    ctx = BotContext(
        _SteppingSource(steps, ocr_run),
        ocr=ocr_run,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=_sleep,
        clock_fn=_clock,
    )
    with caplog.at_level(logging.INFO, logger="svhp"):
        run_hilbert(ctx, HilbertConfig(start_mode="in_game", max_rounds=1), max_loops=8)

    heartbeats = [r.message for r in caplog.records if "等待界面加载稳定" in r.message]
    assert len(heartbeats) == 1  # 超过 4s 输出 1 条心跳，绝不刷屏
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (1235, 984) in clicks  # 第 4 拍全量探测成功接管大厅页


def test_runner_navigate_mode_never_retriggers_world_nav_on_transition_frame():
    """在 navigate 模式下从旅馆局内接管：按 F 开启战斗后出现过场 unknown 帧，绝不能误触发大世界导航报错。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    steps = [
        # 第 1 帧：局内开战前按 F 激活
        (img, [("进度", _box(77, 131), 0.99), ("1/8", _box(82, 165), 0.99), ("与目标交互后开启战斗", _box(175, 304), 0.99), ("开启战斗", _box(1097, 563), 0.99)]),
        # 第 2 帧：按 F 后的短暂过场加载帧（unknown，无 OCR 文字）
        (img, []),
        # 第 3 帧：正式进入战斗
        (img, [("击败所有敌人：0/6", _box(162, 271), 0.99), ("简化模式", _box(1860, 508), 0.99)]),
    ]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())
    summary = run_hilbert(ctx, HilbertConfig(start_mode="navigate", play_mode="full_run"), max_loops=6)
    assert "演练战斗完成" in summary
    presses = [a.get("key") for a in backend.actions if a["kind"] == "press"]
    assert "F" in presses
    assert "ESC" not in presses


# ---------- 4. GUI 面板离线测试 ----------


def test_hilbert_panel_prefs_and_callbacks():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    started: list[str] = []
    stopped: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        host = ActivityHost(
            data_dir=Path(td),
            run_auto_activity=lambda aid, name, _fn, on_done=None: (
                started.append(f"{aid}:{name}"),
                on_done(True, "测试完成") if on_done else None,
                True,
            )[-1],
            request_stop=lambda: stopped.append("stop"),
        )
        panel = HilbertPanel(host)
        try:
            assert panel.current_config().tier_name == "辉煌岁月层级"
            assert panel.current_config().incentive_mode == "skip"
            assert panel.current_config().ensure_simplified_combat is True
            assert panel.cmb_card_strategy.count() == 4
            panel.spn_rounds.setValue(3)
            panel.cmb_play_mode.setCurrentIndex(panel.cmb_play_mode.findData("floor1_farm"))
            panel.cmb_card_strategy.setCurrentIndex(panel.cmb_card_strategy.findData("smart_damage"))
            panel.chk_ensure_simplified.setChecked(False)
            panel.btn_start.click()
            assert started == ["hilbert:希尔伯特旅馆"]
            assert "已完成：测试完成" in panel.lbl_status.text()

            panel.set_busy(True)
            assert not panel.btn_start.isEnabled()
            panel.set_busy(False)
            assert panel.btn_start.isEnabled()

            panel._on_stop()
            assert stopped == ["stop"]
            panel.shutdown()
        finally:
            panel.close()
            app.processEvents()

        saved = load_hilbert_config(host.prefs_path("hilbert"))
        assert saved.max_rounds == 3
        assert saved.play_mode == "floor1_farm"
        assert saved.card_strategy == "smart_damage"
        assert saved.ensure_simplified_combat is False

    # 验证希尔伯特旅馆专属图标「拱门与黄铜钥匙」可正常渲染且与通用齿轮图标明显不同
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter
    from svhp.gui.widgets import paint_feature_icon

    def _render_icon(icon_id: str) -> bytes:
        im = QImage(48, 48, QImage.Format.Format_ARGB32)
        im.fill(QColor(0, 0, 0, 0))
        p = QPainter(im)
        paint_feature_icon(p, QRectF(4, 4, 40, 40), icon_id, QColor("#E2C58A"), active=True)
        p.end()
        return bytes(im.constBits())

    hilbert_bytes = _render_icon("hilbert")
    assert any(b != 0 for b in hilbert_bytes)
    assert hilbert_bytes != _render_icon("auto")


# ---------- 5. 抗 HDR/滤镜偏色加固、4 档选卡策略、防串层/降级/防死循环与精准归因 ----------


def test_hdr_and_filter_robustness_for_reddot_lock_portal_checkmark_and_cards():
    """验证 Win11 Auto-HDR 洗白/抬亮/低饱和与偏暗滤镜下的纯视觉检测稳健性。"""
    # 1) 红点检测：HDR 洗白抬亮底色 (82,82,86)，红点降饱和为 BGR (110, 115, 196)（HSV S≈112 < 130）仍须检出
    img_hdr_rd = np.full((1080, 1920, 3), (82, 82, 86), dtype=np.uint8)
    cv2.circle(img_hdr_rd, (180, 291), 8, (110, 115, 196), -1)  # 每周报酬红点
    cv2.circle(img_hdr_rd, (136, 395), 8, (112, 116, 194), -1)  # 积分兑换红点
    assert detect_lobby_reward_red_dots(img_hdr_rd) == (True, True)
    # 中性灰/泛黄背景不应误报红点
    img_hdr_no_rd = np.full((1080, 1920, 3), (120, 145, 152), dtype=np.uint8)
    assert detect_lobby_reward_red_dots(img_hdr_no_rd) == (False, False)

    # 2) 难度判锁 + choose_best_unlocked_difficulty：
    #    - 槽 1..3：HDR 抬亮已解锁（底 V=145 + 高亮字 V=242）
    #    - 槽 4：HDR 整体抬亮未解锁灰卡（底 V=176 + 灰锁 V=192，平坦低对比 -> 必须判为锁定！）
    #    - 槽 5：暗底未解锁
    img_hdr_diff = np.full((1080, 1920, 3), (145, 145, 145), dtype=np.uint8)
    for d in (1, 2, 3):
        dx, dy = DEFAULT_LAYOUT.tier_diff_centers[d - 1]
        img_hdr_diff[dy - 18:dy + 18, dx - 48:dx + 48] = (242, 242, 242)
    d4x, d4y = DEFAULT_LAYOUT.tier_diff_centers[3]
    img_hdr_diff[d4y - 35:d4y + 35, d4x - 95:d4x + 95] = (176, 176, 176)
    img_hdr_diff[d4y - 12:d4y + 12, d4x - 20:d4x + 20] = (192, 192, 192)
    d5x, d5y = DEFAULT_LAYOUT.tier_diff_centers[4]
    img_hdr_diff[d5y - 35:d5y + 35, d5x - 95:d5x + 95] = (40, 40, 40)

    assert is_difficulty_locked(img_hdr_diff, 3) is False
    assert is_difficulty_locked(img_hdr_diff, 4) is True
    assert is_difficulty_locked(img_hdr_diff, 5) is True
    assert choose_best_unlocked_difficulty(img_hdr_diff, 0) == 3
    assert choose_best_unlocked_difficulty(img_hdr_diff, 4) == 3
    assert choose_best_unlocked_difficulty(img_hdr_diff, 2) == 2

    # 偏暗滤镜下已解锁卡（底 V=14，字 V=136 < 165）仍须判为未锁
    img_dark_diff = np.full((1080, 1920, 3), (14, 14, 14), dtype=np.uint8)
    d2x, d2y = DEFAULT_LAYOUT.tier_diff_centers[1]
    img_dark_diff[d2y - 16:d2y + 16, d2x - 40:d2x + 40] = (136, 136, 136)
    assert is_difficulty_locked(img_dark_diff, 2) is False
    assert is_difficulty_locked(img_dark_diff, 3) is True
    assert choose_best_unlocked_difficulty(_blank_frame(), 0) is None

    # 3) 金光门洞：HDR 抬黑洗白帧下远距与贴脸巨门均能检出，且 H=13 淡黄棋盘地砖严格隔绝
    img_hdr_far = np.full((1080, 1920, 3), (78, 78, 82), dtype=np.uint8)
    # 模拟 HDR 洗白金光门幕（H=21, S≈72, V=215 -> BGR (154, 196, 215)）
    cv2.rectangle(img_hdr_far, (1120, 380), (1185, 510), (154, 196, 215), -1)
    blobs_hdr = find_golden_door_blobs(img_hdr_far)
    assert blobs_hdr and 1110 <= blobs_hdr[0][1] <= 1195

    img_hdr_portal = np.full((1080, 1920, 3), (74, 74, 78), dtype=np.uint8)
    # 底部洗白金雾（H≈22, S≈102, V≈218 -> BGR (131, 190, 218)），两侧洗白金框，门洞上腔抬黑 V=78
    cv2.rectangle(img_hdr_portal, (940, 760), (1580, 980), (131, 190, 218), -1)
    cv2.rectangle(img_hdr_portal, (940, 220), (990, 760), (125, 175, 200), -1)
    cv2.rectangle(img_hdr_portal, (1530, 220), (1580, 760), (125, 175, 200), -1)
    portal_hdr = detect_near_golden_portal(img_hdr_portal)
    assert portal_hdr is not None and portal_hdr.is_close_giant is True

    # 淡黄棋盘地砖（HSV H=13 < 15 -> BGR (120, 152, 195)）绝不误判成金门
    img_tile = np.full((1080, 1920, 3), (74, 74, 78), dtype=np.uint8)
    cv2.rectangle(img_tile, (940, 760), (1580, 980), (120, 152, 195), -1)
    cv2.rectangle(img_tile, (940, 220), (990, 760), (115, 145, 185), -1)
    cv2.rectangle(img_tile, (1530, 220), (1580, 760), (115, 145, 185), -1)
    assert detect_near_golden_portal(img_tile) is None

    # 4) 领奖绿勾：HDR 低饱和绿勾（BGR (145, 202, 148), S≈72 < 80）仍识别为已领不重复点
    img_wk_hdr = _blank_frame()
    wx0 = DEFAULT_LAYOUT.weekly_col_x0
    img_wk_hdr[380:408, wx0:wx0 + 135] = (50, 185, 220)
    img_wk_hdr[430:500, wx0 + 20:wx0 + 110] = (145, 202, 148)
    assert find_claimable_weekly_slots(img_wk_hdr) == []

    img_pt_hdr = _blank_frame()
    px0 = DEFAULT_LAYOUT.points_slot_x0
    img_pt_hdr[913:941, px0:px0 + 149] = (50, 185, 220)
    img_pt_hdr[770:880, px0 + 20:px0 + 120] = (145, 202, 148)
    assert find_claimable_points_slots(img_pt_hdr) == []

    # 5) 选卡视觉判据 HDR 抗洗白：催化剂适配条抬黑到 V=80..190（无 <60 也无 >200）仍靠对比度选中；
    #    礼宾卡低饱和暖金（S≈54 < 70）仍靠相对色差选出金卡
    img_cat_hdr = np.full((1080, 1920, 3), (138, 138, 138), dtype=np.uint8)
    cx2 = DEFAULT_LAYOUT.card_centers_x[2]
    img_cat_hdr[690:760, cx2 - 120:cx2] = (82, 82, 82)
    img_cat_hdr[690:760, cx2:cx2 + 120] = (192, 192, 192)
    assert choose_best_card_index(img_cat_hdr, "催化剂选择", strategy="smart") == 2

    img_cc_hdr = np.full((1080, 1920, 3), (130, 130, 132), dtype=np.uint8)
    cx1 = DEFAULT_LAYOUT.card_centers_x[1]
    # 低饱和暖金 BGR (156, 188, 204): H=20, S=60 < 70, R-B=48, G-B=32
    img_cc_hdr[320:420, cx1 - 110:cx1 + 110] = (156, 188, 204)
    assert choose_best_card_index(img_cc_hdr, "礼宾卡选择", strategy="smart") == 1


def test_card_strategy_4_tiers_fusion_and_legacy_config_compat():
    """验证 4 档选卡策略（smart_damage / smart / smart_survival / first）关键词+视觉融合与旧配置兼容。"""
    img = np.full((1080, 1920, 3), (110, 100, 90), dtype=np.uint8)
    c0, c1, c2 = DEFAULT_LAYOUT.card_centers_x
    ocr_cards = _ScriptedOcr([
        ("普通补给", _box(c0, 500), 0.99),
        ("暴击伤害与易伤破盾提升", _box(c1, 500), 0.99),
        ("全队护盾与生命回复减伤", _box(c2, 500), 0.99),
    ])

    assert choose_best_card_index(img, "礼宾卡选择", strategy="smart_damage", ocr=ocr_cards) == 1
    assert choose_best_card_index(img, "礼宾卡选择", strategy="smart_survival", ocr=ocr_cards) == 2
    assert choose_best_card_index(img, "礼宾卡选择", strategy="first", ocr=ocr_cards) == 0

    # smart（均衡智能）结合稀有度视觉：若卡 0 为金色礼宾卡，视觉稀有度仍主导选卡 0
    img_gold0 = img.copy()
    img_gold0[320:420, c0 - 110:c0 + 110] = (40, 190, 230)
    assert choose_best_card_index(img_gold0, "礼宾卡选择", strategy="smart", ocr=ocr_cards) == 0

    # 旧 JSON 配置（缺少 ensure_simplified_combat 字段，使用旧 card_strategy）平滑加载
    legacy_cfg = HilbertConfig.from_dict({"card_strategy": "smart", "tier_name": "摩登时代层级"})
    assert legacy_cfg.card_strategy == "smart"
    assert legacy_cfg.ensure_simplified_combat is True
    for s in ("smart_damage", "smart", "smart_survival", "first"):
        assert HilbertConfig(card_strategy=s).card_strategy == s


def test_lobby_tier_no_cross_tier_misclick_and_difficulty_auto_downgrade(caplog):
    """验证大厅选「窃语与秘辛/摩登时代」绝不串层误点「辉煌岁月」，且难度自动选最高/未解锁降级。"""
    import logging

    img_clean = _blank_frame()
    ocr = _ScriptedOcr()

    # 1) 选「窃语与秘辛层级」且 OCR 仅出短名「窃语与秘辛」同时存在「辉煌岁月层级」-> 必点「窃语与秘辛」
    backend1 = DryRunInput()
    steps1 = [
        (
            img_clean,
            [
                ("辉煌岁月层级", _box(1235, 984), 0.99),
                ("窃语与秘辛", _box(1520, 910), 0.98),
            ],
        ),
        (img_clean, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx1 = BotContext(_SequenceSource(steps1, ocr), ocr=ocr, input_backend=backend1, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx1, HilbertConfig(start_mode="in_game", tier_name="窃语与秘辛层级"), max_loops=4)
    clicks1 = [(a["x"], a["y"]) for a in backend1.actions if a["kind"] == "click"]
    assert (1520, 910) in clicks1
    assert (1235, 984) not in clicks1

    # 2) 选「摩登时代层级」但大厅仅 OCR 出「辉煌岁月层级」-> 前 2 拍重试绝不误点辉煌岁月，第 3 拍用摩登时代专属兜底
    backend2 = DryRunInput()
    lobby_only_glory = [("辉煌岁月层级", _box(1235, 984), 0.99)]
    steps2 = [
        (img_clean, lobby_only_glory),
        (img_clean, lobby_only_glory),
        (img_clean, lobby_only_glory),
        (img_clean, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx2 = BotContext(_SequenceSource(steps2, ocr), ocr=ocr, input_backend=backend2, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx2, HilbertConfig(start_mode="in_game", tier_name="摩登时代层级"), max_loops=6)
    clicks2 = [(a["x"], a["y"]) for a in backend2.actions if a["kind"] == "click"]
    assert (1235, 984) not in clicks2
    assert dict(DEFAULT_LAYOUT.lobby_tier_fallback_pos)["摩登时代层级"] in clicks2

    # 3) 层级难度真降级：仅难度 1..3 已解锁，设 difficulty=4 -> 自动降级并点击难度 3，日志明确播报
    img_diff3 = _blank_frame()
    for d in (1, 2, 3):
        dx, dy = DEFAULT_LAYOUT.tier_diff_centers[d - 1]
        img_diff3[dy - 20:dy + 20, dx - 50:dx + 50] = (230, 230, 230)
    tier_ocr = [
        ("辉煌岁月层级", _box(1515, 116), 0.99),
        ("推荐队伍等级", _box(1505, 198), 0.99),
        ("登记入住", _box(1640, 988), 0.99),
    ]
    backend3 = DryRunInput()
    ctx3 = BotContext(
        _SequenceSource([(img_diff3, tier_ocr)], ocr),
        ocr=ocr,
        input_backend=backend3,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    with caplog.at_level(logging.WARNING, logger="svhp"):
        run_hilbert(ctx3, HilbertConfig(start_mode="in_game", difficulty=4), max_loops=4)
    clicks3 = [(a["x"], a["y"]) for a in backend3.actions if a["kind"] == "click"]
    assert DEFAULT_LAYOUT.tier_diff_centers[2] in clicks3
    assert DEFAULT_LAYOUT.tier_diff_centers[3] not in clicks3
    assert any("目标难度 4 未解锁，已自动降级为难度 3" in r.message for r in caplog.records)

    # 4) difficulty=0 自动选择最高已解锁难度 3
    backend4 = DryRunInput()
    ctx4 = BotContext(
        _SequenceSource([(img_diff3, tier_ocr)], ocr),
        ocr=ocr,
        input_backend=backend4,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx4, HilbertConfig(start_mode="in_game", difficulty=0), max_loops=4)
    clicks4 = [(a["x"], a["y"]) for a in backend4.actions if a["kind"] == "click"]
    assert DEFAULT_LAYOUT.tier_diff_centers[2] in clicks4


def test_capture_error_transient_recovery_and_exceed_limit():
    """验证瞬时 CaptureError 连续 1~2 次自动恢复，连续超上限（第 4 次）才向上抛出。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()

    class _FlakySource:
        def __init__(self, fail_times: int) -> None:
            self.fail_times = fail_times
            self.calls = 0

        def grab(self) -> CapturedFrame:
            self.calls += 1
            if self.calls <= self.fail_times:
                raise CaptureError(f"瞬时抓帧抖动 #{self.calls}")
            ocr.entries = [("补充精力", _box(960, 480), 0.99)]
            return CapturedFrame(
                image=img,
                client_image=img,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    # 1) 连续 2 次瞬时 CaptureError 后恢复，正常走到硬拦截安全结束
    src_ok = _FlakySource(fail_times=2)
    ctx_ok = BotContext(src_ok, ocr=ocr, input_backend=DryRunInput(), dry_run=True, **_fast_time_kwargs())
    res = run_hilbert(ctx_ok, HilbertConfig(start_mode="in_game"), max_loops=6)
    assert "硬拦截" in res
    assert src_ok.calls == 3

    # 2) 连续 4 次 CaptureError（超过上限 3 次）向上抛出 CaptureError
    src_fail = _FlakySource(fail_times=5)
    ctx_fail = BotContext(src_fail, ocr=ocr, input_backend=DryRunInput(), dry_run=True, **_fast_time_kwargs())
    with pytest.raises(CaptureError, match="瞬时抓帧抖动"):
        run_hilbert(ctx_fail, HilbertConfig(start_mode="in_game"), max_loops=8)
    assert src_fail.calls == 4

    # 3) 战斗循环内偶发 1 次 CaptureError 自动恢复继续完成演练战斗
    class _CombatFlakySource:
        def __init__(self) -> None:
            self.calls = 0

        def grab(self) -> CapturedFrame:
            self.calls += 1
            if self.calls == 2:
                raise CaptureError("战斗中瞬时抓帧抖动")
            ocr.entries = [
                ("击败所有敌人：0/4", _box(162, 271), 0.99),
                ("简化模式", _box(1860, 508), 0.99),
            ]
            return CapturedFrame(
                image=img,
                client_image=img,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    src_c = _CombatFlakySource()
    ctx_c = BotContext(src_c, ocr=ocr, input_backend=DryRunInput(), dry_run=True, **_fast_time_kwargs())
    res_c = run_hilbert(ctx_c, HilbertConfig(start_mode="in_game"), max_loops=4)
    assert "演练战斗完成" in res_c
    assert src_c.calls == 3


def test_shop_slot_guard_card_confirm_retry_and_event_choice_fallback():
    """验证商店单格购买无反应防死循环、选卡确认防吞击补点、随机事件同选项卡住自动切下一选项。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()

    # 1) 商店单格防死循环：两格催化剂价格均 180，余额一直 200 不扣减 -> 第 1 格最多试 2 次后自动跳过转买第 2 格，第 2 格试 2 次后按 ESC 退出
    shop_stuck = [
        ("商店", _box(135, 64), 0.99),
        ("200", _box(1682, 60), 0.99),
        ("180", _box(122, 384), 0.99),
        ("180", _box(296, 384), 0.99),
        ("购买", _box(1663, 988), 0.99),
    ]
    backend_shop = DryRunInput()
    steps_shop = [(img, shop_stuck) for _ in range(5)] + [(img, [("补充精力", _box(960, 480), 0.99)])]
    ctx_shop = BotContext(_SequenceSource(steps_shop, ocr), ocr=ocr, input_backend=backend_shop, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx_shop, HilbertConfig(start_mode="in_game", supply_buy=True), max_loops=8)
    clicks_shop = [(a["x"], a["y"]) for a in backend_shop.actions if a["kind"] == "click"]
    presses_shop = [a.get("key") for a in backend_shop.actions if a["kind"] == "press"]
    assert clicks_shop.count((122, 270)) == 2
    assert clicks_shop.count((296, 270)) == 2
    assert "ESC" in presses_shop

    # 2) 随机事件同选项卡住：同一组选项连续点击 3 次 choices[0] 无进展 -> 第 4 拍自动顺延点击 choices[1]
    evt_stuck = [
        ("进度", _box(77, 131), 0.99),
        ("5/12", _box(82, 165), 0.99),
        ("躲在窗帘后", _box(1440, 500), 0.99),
        ("钻进床底", _box(1440, 600), 0.99),
    ]
    backend_evt = DryRunInput()
    steps_evt = [(img, evt_stuck) for _ in range(4)] + [(img, [("补充精力", _box(960, 480), 0.99)])]
    ctx_evt = BotContext(_SequenceSource(steps_evt, ocr), ocr=ocr, input_backend=backend_evt, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx_evt, HilbertConfig(start_mode="in_game"), max_loops=8)
    clicks_evt = [(a["x"], a["y"]) for a in backend_evt.actions if a["kind"] == "click"]
    assert clicks_evt[:4] == [(1440, 500), (1440, 500), (1440, 500), (1440, 600)]

    # 3) 连续三帧同一牌面可补选，但每次只确认一次，不向下一组牌补发 F。
    assert DEFAULT_LAYOUT.card_click_y <= 380, "card_click_y 必须落在顶部图标安全区，避开 y>=450 的蓝色词条超链接"
    assert DEFAULT_LAYOUT.recast_card_pos[1] <= 380
    card_frame = [("礼宾卡选择", _box(171, 64), 0.99), ("确认", _box(1717, 987), 0.99)]
    backend_card = DryRunInput()
    steps_card = [
        (img, card_frame),
        (img, card_frame),
        (img, card_frame),
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx_card = BotContext(_SequenceSource(steps_card, ocr), ocr=ocr, input_backend=backend_card, dry_run=True, **_fast_time_kwargs())
    summary_card = run_hilbert(ctx_card, HilbertConfig(start_mode="in_game"), max_loops=8)
    presses_card = [a.get("key") for a in backend_card.actions if a["kind"] == "press"]
    clicks_card = [(a["x"], a["y"]) for a in backend_card.actions if a["kind"] == "click"]
    assert "F" not in presses_card
    assert clicks_card.count((1717, 987)) == 3
    assert clicks_card.count((DEFAULT_LAYOUT.card_centers_x[0], DEFAULT_LAYOUT.card_click_y)) == 3
    assert "选卡 1 次" in summary_card


def test_subpage_generalized_start_simplified_guard_and_failure_attribution(monkeypatch):
    """验证任意子页面安全退回起步、简化战斗护航单轮仅检一次、精准失败归因与 pipeline_hilbert 错误码归类。"""
    import svhp.activities.hilbert.runner as runner_mod

    img = _blank_frame()
    ocr = _ScriptedOcr()

    # 1) 从任意非旅馆子页面（如城市地产）起步 -> 安全按 ESC 退回大世界 HUD 后走导航；不误伤风险弹窗
    backend_sub = DryRunInput()
    steps_sub = [
        (img, [("城市地产", _box(150, 60), 0.99)]),  # 非旅馆非 HUD 子页面 -> 安全按 ESC
        (img, [("功能轮盘", _box(1800, 900), 0.99), ("冲刺", _box(1800, 940), 0.99), ("跳跃", _box(1800, 980), 0.99)]),
    ]
    ctx_sub = BotContext(_SequenceSource(steps_sub, ocr), ocr=ocr, input_backend=backend_sub, dry_run=True, **_fast_time_kwargs())
    res_sub = run_hilbert(ctx_sub, HilbertConfig(start_mode="navigate"), max_loops=5)
    assert "自动导航" in res_sub
    assert [a.get("key") for a in backend_sub.actions if a["kind"] == "press"][0] == "ESC"

    # 2) 大世界冷启动（非 dry_run）核验简化战斗：超时不阻塞，安全回 HUD 后继续进本
    guard_calls = {"check": 0, "back": 0, "nav": 0}
    monkeypatch.setattr(
        runner_mod,
        "ensure_simplified_combat_settings",
        lambda _ctx: (guard_calls.__setitem__("check", guard_calls["check"] + 1), (_ for _ in ()).throw(TaskTimeoutError("设置页超时")))[1],
    )
    monkeypatch.setattr(
        runner_mod,
        "back_to_hud",
        lambda _ctx, max_esc=4: guard_calls.__setitem__("back", guard_calls["back"] + 1),
    )
    monkeypatch.setattr(
        runner_mod,
        "_navigate_from_world",
        lambda *_a, **_kw: guard_calls.__setitem__("nav", guard_calls["nav"] + 1),
    )
    steps_guard = [
        (img, [("功能轮盘", _box(1800, 900), 0.99), ("冲刺", _box(1800, 940), 0.99), ("跳跃", _box(1800, 980), 0.99)]),
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx_guard = BotContext(
        _SequenceSource(steps_guard, ocr),
        ocr=ocr,
        input_backend=DryRunInput(),
        dry_run=False,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx_guard, HilbertConfig(start_mode="navigate", ensure_simplified_combat=True), max_loops=5)
    assert guard_calls == {"check": 1, "back": 1, "nav": 1}

    # 3) 精准失败归因：超时与连续 unknown 均包含具体卡住阶段、房间进度与排查提示
    hud_room5 = [
        ("进度", _box(77, 131), 0.99),
        ("5/12", _box(82, 165), 0.99),
        ("选择一扇门进入下一房间", _box(182, 304), 0.99),
        ("战斗", _box(885, 270), 0.99),
    ]
    steps_unk = [(img, hud_room5)] + [(img, []) for _ in range(25)]
    ctx_unk = BotContext(_SequenceSource(steps_unk, ocr), ocr=ocr, input_backend=DryRunInput(), dry_run=True, **_fast_time_kwargs())
    summary_unk = run_hilbert(ctx_unk, HilbertConfig(start_mode="in_game"), max_loops=30)
    assert "房间 5/12 选门寻路" in summary_unk
    assert "房间进度：5/12" in summary_unk
    assert "排查提示：" in summary_unk

    t_to = [0.0]

    def _clock_to() -> float:
        t_to[0] += 120.0
        return t_to[0]

    ctx_to = BotContext(
        _SequenceSource([(img, hud_room5), (img, []), (img, [])], ocr),
        ocr=ocr,
        input_backend=DryRunInput(),
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
        clock_fn=_clock_to,
    )
    with pytest.raises(TaskTimeoutError) as exc_info:
        run_hilbert(ctx_to, HilbertConfig(start_mode="in_game", round_timeout_s=60.0), max_loops=5)
    assert "房间 5/12 选门寻路" in str(exc_info.value)
    assert "房间进度：5/12" in str(exc_info.value)

    # 4) 错误码归类：pipeline_hilbert 触发「补充精力」硬拦截必归类为 SR-5005，不得误归为 SR-4002
    assert classify_error("检测到补充精力/购买提示，已硬拦截并安全停止", task_id="pipeline_hilbert").code == "SR-5005"
    assert classify_error("希尔伯特旅馆：补充精力硬拦截", task_id="daily").code == "SR-5005"
    assert classify_error("检测到补充精力/购买提示", task_id="pipeline_stamina").code == "SR-4002"


def test_floor1_farm_settle_confirm_popup_clicks_confirm_and_full_run_clicks_cancel():
    """实机反馈回归：仅刷第 1 关点「退出战斗」后弹出「客房寻珍 · 当前进度可获得以上奖励，是否结算?」必须点确认继续结算。"""
    img = _blank_frame()
    ocr = _ScriptedOcr()

    settle_items = [
        ("客房寻珍", _box(320, 220), 0.99),
        ("当前进度可获得以上奖励，是否结算?", _box(960, 620), 0.99),
        ("取消", _box(740, 845), 0.99),
        ("确认", _box(1180, 845), 0.99),
    ]
    ocr.entries = settle_items
    # 即使在 fast_in_run=True 局内剪枝模式下也必须稳定识别为 settle_confirm
    st = detect_hilbert_page(img, ocr, fast_in_run=True)
    assert st.page == "settle_confirm"

    # 1) floor1_farm 速刷模式：自动点击右侧「确认」(1180, 845)，绝不点「取消」(740, 845)
    backend_f1 = DryRunInput()
    steps_f1 = [
        (img, [("暂停中", _box(120, 64), 0.99), ("退出战斗", _box(190, 960), 0.99)]),
        (img, settle_items),
        (img, [("住宿中止", _box(960, 80), 0.99), ("重新挑战", _box(1150, 988), 0.99), ("退出", _box(760, 988), 0.99)]),
    ]
    ctx_f1 = BotContext(
        _SequenceSource(steps_f1, ocr),
        ocr=ocr,
        input_backend=backend_f1,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx_f1, HilbertConfig(start_mode="in_game", play_mode="floor1_farm", max_rounds=1), max_loops=6)
    clicks_f1 = [(a["x"], a["y"]) for a in backend_f1.actions if a["kind"] == "click"]
    assert (190, 960) in clicks_f1
    assert (1180, 845) in clicks_f1
    assert (740, 845) not in clicks_f1

    # 2) full_run 非主动退本状态下意外看到「是否结算?」弹窗：安全点击左侧「取消」(740, 845)
    backend_full = DryRunInput()
    steps_full = [
        (img, settle_items),
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx_full = BotContext(
        _SequenceSource(steps_full, ocr),
        ocr=ocr,
        input_backend=backend_full,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx_full, HilbertConfig(start_mode="in_game", play_mode="full_run", max_rounds=1), max_loops=4)
    clicks_full = [(a["x"], a["y"]) for a in backend_full.actions if a["kind"] == "click"]
    assert (740, 845) in clicks_full
    assert (1180, 845) not in clicks_full


def test_tier_select_resume_room():
    """验证层级页存在未结算进度（「续订客房」/「终止并结算」）时可识别并优先点击「续订客房」恢复局内。"""
    from svhp.activities.hilbert.runner import _handle_tier_select

    img = _blank_frame()
    entries = [
        ("辉煌岁月层级", _box(1515, 116), 0.99),
        ("终止并结算", _box(1420, 988), 0.99),
        ("续订客房", _box(1680, 988), 0.99),
    ]
    ocr = _ScriptedOcr(entries)
    assert detect_hilbert_page(img, ocr).page == "tier_select"

    backend = DryRunInput()
    src = _SequenceSource([(img, entries)], ocr)
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())
    frame = ctx.grab()
    res = _handle_tier_select(ctx, frame, HilbertConfig(difficulty=2), DEFAULT_LAYOUT, exiting_to_lobby=False)
    assert res == "checkin"
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert clicks == [(1680, 988)]


def test_hilbert_combat_hot_path_skips_full_page_ocr_and_interrupts_combo():
    """验证旅馆战斗热路径不再每轮扫描大弹窗 ROI，且连招中途遇红光闪避立即打断。"""
    from svhp.activities.hilbert.runner import _run_hilbert_combat
    from svhp.tasks.stamina import ROI_DEFEND_PROMPT

    img = _blank_frame()
    roi_counts: dict[tuple[float, ...], int] = {}

    def _poly(cx: int, cy: int) -> tuple[tuple[int, int], ...]:
        x0, y0, x1, y1 = _box(cx, cy)
        return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))

    class _HotPathOcr:
        def __init__(self) -> None:
            self.left_clicks = 0
            self.dodged = False
            self.combat_done = False

        def read(self, _img, *, roi=None):
            if roi is not None:
                roi_counts[roi] = roi_counts.get(roi, 0) + 1
            if roi == DEFAULT_LAYOUT.roi_combat_obj:
                return [] if self.combat_done else [OcrBox("击败所有敌人：2/6", 0.99, _poly(150, 270))]
            if roi == DEFAULT_LAYOUT.roi_combat_hints:
                return [] if self.combat_done else [OcrBox("简化模式", 0.99, _poly(1860, 508))]
            if roi == DEFAULT_LAYOUT.roi_top_left_title and self.combat_done:
                return [OcrBox("礼宾卡选择", 0.99, _poly(171, 64))]
            if roi == ROI_DEFEND_PROMPT and self.left_clicks >= 4 and not self.dodged:
                return [OcrBox("闪避", 0.99, _poly(960, 680))]
            return []

    ocr = _HotPathOcr()

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if button == "left" and not ocr.dodged:
                ocr.left_clicks += 1

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "SHIFT":
                ocr.dodged = True
                ocr.combat_done = True

    class _StaticSrc:
        kind = "test"

        def grab(self) -> CapturedFrame:
            return CapturedFrame(image=img, client_image=img, transform=CanvasTransform.identity(1920, 1080), source="test")

        def close(self) -> None:
            pass

    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += float(dt)

    inp = _Inp()
    ctx = BotContext(_StaticSrc(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=_sleep, clock_fn=lambda: now[0])
    out = _run_hilbert_combat(ctx, HilbertConfig(auto_defend=True), DEFAULT_LAYOUT)

    assert out == "card_select"
    assert ocr.dodged is True
    # 第 1 轮打完 3 下左键，第 2 轮仅打第 1 下左键（累计第 4 下）即被红光打断立刻按 Shift，绝不会打完第 5/6 下
    assert ocr.left_clicks == 4
    # 右侧「简化模式」标志入战缓存 1 次 + 离战兜底 1 次（绝不每轮重复扫描）
    assert roi_counts.get(DEFAULT_LAYOUT.roi_combat_hints, 0) <= 2
    # 大弹窗 ROI 仅入战首次 + 离战确认时扫描（共 2 次），跨多轮战斗期间 0 次扫描
    assert roi_counts.get(DEFAULT_LAYOUT.roi_center_popup, 0) <= 2


def test_in_game_mode_does_not_abort_on_transient_hud_frame_during_room_transition(monkeypatch):
    """回归：局内穿门过场帧右下先出现探索键位（被 detect_page 误判 hud）时，in_run 状态下绝不得误中止。"""
    import svhp.activities.hilbert.runner as runner_mod
    from svhp.tasks.nav import PageResult

    img = _blank_frame()
    ocr = _ScriptedOcr()
    monkeypatch.setattr(runner_mod, "detect_page", lambda *_a, **_kw: PageResult("hud", "mock-hud", ("跳跃",)))

    # 帧1: 局内选卡（置 in_run=True）；帧2: 穿门过场 unknown（detect_page 返回 hud，不得中止）；帧3: 进入选卡后的下一正常状态/风险拦截结束
    steps = [
        (img, [("礼宾卡选择", _box(171, 64), 0.99), ("确认", _box(1717, 987), 0.99)]),
        (img, []),
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    backend = DryRunInput()
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=False, **_fast_time_kwargs())
    summary = run_hilbert(ctx, HilbertConfig(start_mode="in_game"), max_loops=6)
    assert "当前处于大世界" not in summary
    assert "补充精力" in summary


def test_door_nav_gain_no_cross_door_explosion_and_fast_sprint_entry():
    """回归：跨门求差不得导致灵敏度增益暴涨到 18000+，且闭环冲刺穿门在离场后秒松 W 返回 entered。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    nav = DoorNavigator(px_per_norm=3200.0)
    nav.prev_align_dx = 0.25
    nav.prev_align_turn = 1000
    nav.prev_align_kind = "战斗"
    # 下一帧换成了另一扇门「随机事件」且 dx 几乎不变 -> 绝不能触发 *=1.25/1.75 增益爆炸
    nav._update_turn_gain(0.249, door_kind="随机事件")
    assert nav.px_per_norm == 3200.0

    # 即便同门连续低响应，上限也严格锁在 14000（兼容高 DPI/低灵敏度与指针加速，同时杜绝无限暴涨）
    for _ in range(10):
        nav.prev_align_dx = 0.25
        nav.prev_align_turn = 1000
        nav.prev_align_kind = "战斗"
        nav._update_turn_gain(0.249, door_kind="战斗")
    assert nav.px_per_norm <= 14000.0

    # 闭环冲刺：第 1 帧仍见门牌，第 2 帧穿门离场（选择一扇门消失）-> 立刻松开 W 返回 entered
    img = _blank_frame()
    ocr = _ScriptedOcr()
    hud_door = [("进度", _box(77, 131), 0.99), ("3/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99)]
    steps = [
        (img, [*hud_door, ("战斗", _box(920, 300), 0.99)]),
        (img, [("进度", _box(77, 131), 0.99), ("4/12", _box(82, 165), 0.99), ("与目标交互后开启战斗", _box(182, 304), 0.99)]),
    ]
    now = [0.0]

    def _clock() -> float:
        now[0] += 0.35
        return now[0]

    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
        clock_fn=_clock,
    )
    frame0 = ctx.grab()
    res = nav.step(ctx, frame0, door_priority=("战斗",), layout=DEFAULT_LAYOUT)
    assert res == "entered"
    kd = [a["key"] for a in backend.actions if a["kind"] == "key_down"]
    ku = [a["key"] for a in backend.actions if a["kind"] == "key_up"]
    presses = [a["key"] for a in backend.actions if a["kind"] == "press"]
    assert "W" in kd and "W" in ku
    assert "SHIFT" in presses


def test_checkout_room_recognized_even_when_beacon_overlaps_hud_text():
    """回归：终局 12/12 房中「退房离店」浮标恰好遮挡左上「交互后结算本局」导致错字时，仍能通过副行/满进度精准判为 room_checkout。"""
    img = _blank_frame()
    ocr = _ScriptedOcr([
        ("进度", _box(77, 133), 1.0),
        ("12/12", _box(93, 167), 1.0),
        ("交互后结景床店", _box(171, 299), 0.89),
        ("(可选)消耗精力换取奖励", _box(202, 334), 0.99),
    ])
    assert detect_hilbert_page(img, ocr, fast_in_run=True).page == "room_checkout"


def test_detect_hilbert_page_parallel_high_perf_preserves_priority():
    """验证高性能并行两段式 detect_hilbert_page 保持与顺序版完全一致的优先级（含 refill_blocked 最高优先级）。"""
    import queue
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from svhp.config import is_high_performance_mode, set_performance_mode
    from svhp.vision import OcrEngine

    prev = is_high_performance_mode()
    set_performance_mode(True)
    try:
        def _make_ocr(entries):
            ocr = OcrEngine(cache_enabled=False)

            def _mock_infer_with_engine(_eng, _target, ox, oy, *, scale=1.0):
                th, tw = _target.shape[:2]
                rx0, ry0, rx1, ry1 = ox, oy, ox + tw, oy + th
                out = []
                for text, (x0, y0, x1, y1), conf in entries:
                    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                    if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                        out.append(OcrBox(text=text, confidence=conf, box=((x0, y0), (x1, y0), (x1, y1), (x0, y1))))
                return out

            q: queue.Queue = queue.Queue()
            q.put(SimpleNamespace())
            q.put(SimpleNamespace())
            ocr._pool_engines = q
            ocr._pool_executor = ThreadPoolExecutor(max_workers=2)
            ocr._engine = SimpleNamespace()
            ocr._infer_with_engine = _mock_infer_with_engine  # type: ignore[method-assign]
            return ocr

        img = _blank_frame()
        # 1. refill_blocked 即使与选卡标题同时出现也必须最高优先级拦截
        o1 = _make_ocr([
            ("补充精力", _box(960, 500), 0.99),
            ("催化剂选择", _box(180, 60), 0.99),
        ])
        try:
            assert detect_hilbert_page(img, o1).page == "refill_blocked"
        finally:
            o1._pool_executor.shutdown(wait=True)

        # 2. card_select 命中
        o2 = _make_ocr([("礼宾卡选择", _box(180, 60), 0.99)])
        try:
            st = detect_hilbert_page(img, o2)
            assert st.page == "card_select"
            assert st.hits == ("礼宾卡选择",)
        finally:
            o2._pool_executor.shutdown(wait=True)

        # 3. room_door_select 命中
        o3 = _make_ocr([
            ("进度", _box(77, 131), 0.99),
            ("3/12", _box(82, 165), 0.99),
            ("选择一扇门进入下一房间", _box(182, 304), 0.99),
        ])
        try:
            assert detect_hilbert_page(img, o3, fast_in_run=True).page == "room_door_select"
        finally:
            o3._pool_executor.shutdown(wait=True)

        # 4. 终局 12/12 退房遮挡错字兜底
        o4 = _make_ocr([
            ("进度", _box(77, 133), 1.0),
            ("12/12", _box(93, 167), 1.0),
            ("交互后结景床店", _box(171, 299), 0.89),
        ])
        try:
            assert detect_hilbert_page(img, o4, fast_in_run=True).page == "room_checkout"
        finally:
            o4._pool_executor.shutdown(wait=True)
    finally:
        set_performance_mode(prev)


def test_elite_room_optional_stamina_line_not_misclassified_as_checkout():
    """回归：精英房 5/12 同时显示「选择一扇门进入下一房间」和「(可选)消耗精力换取奖励」时，均衡与高性能模式都必须判为 room_door_select。"""
    import queue
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from svhp.config import is_high_performance_mode, set_performance_mode
    from svhp.vision import OcrEngine

    entries = [
        ("进度", _box(76, 132), 1.0),
        ("5/12", _box(84, 167), 1.0),
        ("选择一扇门进入下一房间", _box(192, 306), 1.0),
        ("(可选)消耗精力换取奖励", _box(204, 334), 1.0),
    ]
    img = _blank_frame()
    # 均衡模式
    assert detect_hilbert_page(img, _ScriptedOcr(entries), fast_in_run=True).page == "room_door_select"
    # 高性能并行模式
    prev = is_high_performance_mode()
    set_performance_mode(True)
    try:
        ocr = OcrEngine(cache_enabled=False)

        def _mock_infer(_eng, _target, ox, oy, *, scale=1.0):
            th, tw = _target.shape[:2]
            rx0, ry0, rx1, ry1 = ox, oy, ox + tw, oy + th
            return [
                OcrBox(text=t, confidence=c, box=((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
                for t, (x0, y0, x1, y1), c in entries
                if rx0 <= (x0 + x1) // 2 <= rx1 and ry0 <= (y0 + y1) // 2 <= ry1
            ]

        q: queue.Queue = queue.Queue()
        q.put(SimpleNamespace())
        q.put(SimpleNamespace())
        ocr._pool_engines = q
        ocr._pool_executor = ThreadPoolExecutor(max_workers=2)
        ocr._engine = SimpleNamespace()
        ocr._infer_with_engine = _mock_infer  # type: ignore[method-assign]
        try:
            assert detect_hilbert_page(img, ocr, fast_in_run=True).page == "room_door_select"
        finally:
            ocr._pool_executor.shutdown(wait=True)
    finally:
        set_performance_mode(prev)


def test_door_nav_centers_door_text_before_sprinting():
    """验证首次看到中等偏斜门牌（|dx|=0.11, y=0.30）时，必须先旋转视角把文字居中，而不是直接斜跑卡门框。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    # target_x = 0.470 -> x=0.580*1920=1114 => dx = +0.11
    ocr = _ScriptedOcr([("战斗", _box(1114, 324), 0.99)])
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource([(img, ocr.entries)], ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=True,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    nav = DoorNavigator()
    res = nav.step(ctx, ctx.grab(), door_priority=("战斗",), layout=DEFAULT_LAYOUT)
    assert res == "continued"
    assert any(a["kind"] == "move_rel" and a["dx"] > 0 for a in backend.actions)
    assert not any(a["kind"] == "key_down" and a["key"] == "W" for a in backend.actions)


def test_door_nav_sprint_opens_supply_shop_on_interact_prompt():
    """验证接近商人时按住 W 交互，打开商店后释放 W。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    hud_door = [("进度", _box(77, 131), 0.99), ("4/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99)]
    steps = [
        (img, [*hud_door, ("补给商店", _box(893, 300), 0.99)]),
        (img, [*hud_door, ("补给商店", _box(893, 250), 0.99), ("购买", _box(1060, 560), 0.99)]),
    ]
    ocr = _ScriptedOcr()
    now = [0.0]

    def _clock() -> float:
        now[0] += 0.30
        return now[0]

    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
        clock_fn=_clock,
    )
    nav = DoorNavigator()
    res = nav.step(
        ctx,
        ctx.grab(),
        door_priority=("补给商店", "战斗"),
        layout=DEFAULT_LAYOUT,
        watch_shop_interact=True,
    )
    assert res == "shop_opened"
    assert any(a["kind"] == "key_up" and a["key"] == "W" for a in backend.actions)
    assert any(a["kind"] == "press" and a["key"] == "F" for a in backend.actions)


def test_card_rarity_gold_beats_purple_beats_blue_even_with_keywords():
    """验证三类选卡（催化剂/礼宾卡/纪念品）均严格按 金色 > 紫色 > 蓝色 优先，不被低品质关键词反超。"""
    from svhp.activities.hilbert.vision import detect_card_rarities

    img = _blank_frame()
    # BGR: 左卡蓝 (220, 120, 40)，中卡金 (40, 195, 240)，右卡紫 (195, 70, 155)
    for cx, color in zip(DEFAULT_LAYOUT.card_centers_x, [(220, 120, 40), (40, 195, 240), (195, 70, 155)]):
        img[215:275, cx - 120:cx + 120] = color

    assert detect_card_rarities(img) == ("蓝", "金", "紫")

    # 故意给蓝卡塞入多个高权重输出关键词，金色卡仍必须胜出
    ocr_blue_kw = _ScriptedOcr([
        ("伤害提升 暴击率 暴击伤害 攻击力 易伤 破盾", _box(DEFAULT_LAYOUT.card_centers_x[0], 540), 0.99),
        ("普通效果", _box(DEFAULT_LAYOUT.card_centers_x[1], 540), 0.99),
    ])
    for kind in ("催化剂选择", "礼宾卡选择", "纪念品选择"):
        assert choose_best_card_index(img, kind, strategy="smart_damage", ocr=ocr_blue_kw) == 1

    # 将中卡改成灰色（未知），则右卡紫色必须击败左卡蓝色
    img2 = img.copy()
    cx_mid = DEFAULT_LAYOUT.card_centers_x[1]
    img2[215:275, cx_mid - 120:cx_mid + 120] = (50, 50, 50)
    assert detect_card_rarities(img2) == ("蓝", "未知", "紫")
    for kind in ("催化剂选择", "礼宾卡选择", "纪念品选择"):
        assert choose_best_card_index(img2, kind, strategy="smart_damage", ocr=ocr_blue_kw) == 2


@pytest.mark.parametrize("strategy", ["smart", "smart_damage", "smart_survival"])
def test_catalyst_fit_and_build_score_cannot_override_rarity(monkeypatch, strategy):
    """构筑极度偏好左卡，左卡另有适配条时，仍须选高一档的右卡。"""
    import svhp.activities.hilbert.profiles as profiles

    def score(text, *args, **kwargs):
        return (100 if "普攻" in text else -100), []

    monkeypatch.setattr(profiles, "score_text_for_profile", score)
    img = np.full((1080, 1920, 3), 90, dtype=np.uint8)
    left, _, right = DEFAULT_LAYOUT.card_centers_x
    img[690:760, left - 130:left + 130] = 245
    ocr = _ScriptedOcr([
        ("普攻伤害 暴击率 易伤", _box(left, 500), 0.99),
        ("治疗", _box(right, 500), 0.99),
    ])
    blue, purple, gold = (149, 130, 90), (143, 96, 112), (93, 176, 207)
    for weaker, stronger in ((blue, purple), (purple, gold)):
        img[395:455, left - 130:left + 130] = weaker
        img[395:455, right - 130:right + 130] = stronger
        assert choose_best_card_index(
            img, "催化剂选择", strategy=strategy, ocr=ocr, build_profile="cinderella",
        ) == 2


def test_two_consecutive_rewards_of_same_type_are_scored_separately():
    """上一轮的确认动画后可紧接下一轮礼宾卡，不能补点旧卡位或漏记选择。"""
    left, mid, right = DEFAULT_LAYOUT.card_centers_x
    blue, purple, gold = (149, 130, 90), (143, 96, 112), (93, 176, 207)
    steps = []
    for colors, highlight in [((gold, gold, gold), left), ((blue, purple, blue), left),
                              ((blue, blue, blue), mid), ((blue, blue, blue), right)]:
        img = _blank_frame()
        for cx, color in zip(DEFAULT_LAYOUT.card_centers_x, colors):
            img[395:455, cx - 130:cx + 130] = color
        steps.append((img, [
            ("礼宾卡选择", _box(171, 64), 0.99), ("确认", _box(1717, 987), 0.99),
            ("普攻伤害 暴击率 暴击伤害", _box(highlight, 520), 0.99),
        ]))
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())
    records = []
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", card_strategy="smart_damage"),
                max_loops=len(steps), telemetry_sink=records)
    assert [(r["chosen_slot"], r["chosen_rarity"]) for r in records] == [(1, "金"), (2, "紫"), (2, "蓝"), (3, "蓝")]
    assert [a["x"] for a in backend.actions if a["kind"] == "click" and a["y"] == DEFAULT_LAYOUT.card_click_y] == [
        left, mid, mid, right,
    ]


def test_wait_for_card_offer_rejects_animation_room_and_changed_title():
    """翻牌时等确认按钮，退场后只要原页面消失就不能再点击。"""
    from svhp.activities.hilbert.runner import _wait_for_card_offer

    img = _blank_frame()
    for cx in DEFAULT_LAYOUT.card_centers_x:
        img[395:455, cx - 135:cx + 135] = (149, 130, 90)
    title = ("礼宾卡选择", _box(171, 64), 0.99)
    confirm = ("确认", _box(1717, 987), 0.99)
    for next_entries in ([title, confirm], [("纪念品选择", _box(171, 64), 0.99), confirm],
                         [("选择一扇门进入下一房间", _box(182, 304), 0.99)], [title]):
        ocr = _ScriptedOcr()
        backend = DryRunInput()
        src = _SequenceSource([(img, [title]), (img, [title]), (img, next_entries)], ocr)
        ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())
        settled = _wait_for_card_offer(ctx, ctx.grab(), DEFAULT_LAYOUT, "礼宾卡选择")
        assert (settled is not None) == (next_entries == [title, confirm])
        assert backend.actions == []


def test_combat_preset_config_and_cinderella_rotation():
    """验证 HilbertConfig.combat_preset 持久化与灰姑娘 22s 淬火锁 6A+重击循环（不提前二段 Q、不乱长按 E）。"""
    from svhp.activities.hilbert.runner import _run_hilbert_combat

    cfg = HilbertConfig(combat_preset="cinderella")
    restored = HilbertConfig.from_dict(cfg.to_dict())
    assert restored.combat_preset == "cinderella"
    assert HilbertConfig.from_dict({"combat_preset": "unknown"}).combat_preset == "general"

    img = _blank_frame()
    combat_hud = [("击败所有敌人: 0/3", _box(160, 280), 0.99), ("简化模式", _box(1800, 500), 0.99)]
    end_hud = [("催化剂选择", _box(180, 60), 0.99)]
    # 模拟足够多轮（约 18s < 22s 锁）验证：仅 1 次 Q、零长按 E、淬火期零 E、持续 6A + 重击
    steps = [(img, combat_hud)] * 12 + [(img, end_hud)]
    ocr = _ScriptedOcr()
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += float(dt)

    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=_sleep,
        clock_fn=lambda: now[0],
    )
    res = _run_hilbert_combat(
        ctx,
        HilbertConfig(combat_preset="cinderella", auto_defend=False, helper_skill_interval_s=0.0),
        DEFAULT_LAYOUT,
        max_combat_s=40.0,
    )
    assert res == "card_select"
    q_presses = [a for a in backend.actions if a["kind"] == "press" and a["key"] == "Q"]
    assert len(q_presses) == 1  # 22s 淬火锁内绝不提前二段 Q
    heavy_downs = [a for a in backend.actions if a["kind"] == "mouse_down" and a["button"] == "left"]
    heavy_ups = [a for a in backend.actions if a["kind"] == "mouse_up" and a["button"] == "left"]
    assert len(heavy_downs) >= 3 and len(heavy_downs) == len(heavy_ups)
    # 全程无长按 E 扫射，且开 Q 后按 >=6.0s 冷却最多轻点少量单发 E 倾泻满炽烬/火海流淌（绝不连按机枪 E）
    assert not any(a["kind"] == "key_down" and a["key"] == "E" for a in backend.actions)
    first_q_idx = next(i for i, a in enumerate(backend.actions) if a["kind"] == "press" and a["key"] == "Q")
    e_after_q = [a for a in backend.actions[first_q_idx + 1:] if a["kind"] == "press" and a["key"] == "E"]
    assert len(e_after_q) <= 3


def test_door_nav_straight_through_near_door_and_backup_instead_of_spin():
    """验证：(1) 近门小偏斜（y=0.18, dx=+0.06）纯 W 直穿不左右乱拐；(2) 临门接力 2/2 失败先后退 S 0.65s 拉视野，不原地转 360°。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    hud_door = [("进度", _box(77, 131), 0.99), ("2/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99)]
    # 1) 近门 y=0.18 (194, 左越肩 target=0.436), x=0.484 (930) -> dx=+0.048 <= 0.065 -> 纯 W 直穿，绝不按 A/D！
    steps = [
        (img, [*hud_door, ("战斗", _box(930, 194), 0.99)]),
        (img, [("进度", _box(77, 131), 0.99), ("3/12", _box(82, 165), 0.99), ("与目标交互后开启战斗", _box(182, 304), 0.99)]),
    ]
    ocr = _ScriptedOcr()
    now = [0.0]

    def _clock() -> float:
        now[0] += 0.30
        return now[0]

    backend1 = DryRunInput()
    ctx1 = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend1, dry_run=False, stop_check=lambda: False, sleep_fn=lambda _dt: None, clock_fn=_clock)
    nav1 = DoorNavigator()
    assert nav1.step(ctx1, ctx1.grab(), door_priority=("战斗",), layout=DEFAULT_LAYOUT) == "entered"
    assert not any(a["kind"] == "key_down" and a["key"] in ("A", "D") for a in backend1.actions)

    # 2) 临门接力 2/2 仍无门牌 -> 必须执行 S 后退拉视野，绝不触发 move_rel 转圈
    backend2 = DryRunInput()
    ctx2 = BotContext(_SequenceSource([(img, hud_door)], ocr), ocr=ocr, input_backend=backend2, dry_run=True, stop_check=lambda: False, **_fast_time_kwargs())
    nav2 = DoorNavigator()
    nav2.approached_door_recently = True
    nav2.blind_approach_tries = 2
    assert nav2.step(ctx2, ctx2.grab(), door_priority=("战斗",), layout=DEFAULT_LAYOUT) == "continued"
    assert any(a["kind"] == "key_down" and a["key"] == "S" for a in backend2.actions)
    assert not any(a["kind"] == "move_rel" for a in backend2.actions)


def _draw_highlighted_interact_row(img, rx0: int, ry0: int, rx1: int, ry1: int) -> None:
    """绘制与实机一致的 `[F]` 金框高亮行与左侧白色按键标。"""
    import cv2

    cv2.rectangle(img, (rx0 - 70, ry0 - 16), (rx1 + 110, ry1 + 16), (110, 175, 220), 4)
    cv2.rectangle(img, (rx0 - 150, ry0 - 8), (rx0 - 105, ry1 + 8), (240, 240, 240), -1)


def test_multi_option_interact_prompt_detects_selected_row():
    """验证双行 `[F]` 交互列表能通过金框+白标区分选中行（兼容「恢复生命值」上行与「购买」下行）。"""
    from svhp.activities.hilbert.vision import find_interact_prompt_options

    row1_box = (1056, 512, 1168, 541)
    row2_box = (1056, 587, 1107, 616)
    ocr = _ScriptedOcr()
    ocr.entries = [
        ("恢复生命值", row1_box, 0.99),
        ("购买", row2_box, 0.99),
    ]

    img1 = _blank_frame()
    _draw_highlighted_interact_row(img1, 1056, 512, 1168, 541)
    opts1 = find_interact_prompt_options(img1, ocr)
    assert [(o.label, o.selected) for o in opts1] == [("恢复生命值", True), ("购买", False)]
    assert find_interact_prompt(img1, ocr) == "恢复生命值"

    img2 = _blank_frame()
    _draw_highlighted_interact_row(img2, 1056, 587, 1107, 616)
    opts2 = find_interact_prompt_options(img2, ocr)
    assert [(o.label, o.selected) for o in opts2] == [("恢复生命值", False), ("购买", True)]
    assert find_interact_prompt(img2, ocr) == "购买"


def test_select_and_press_interact_scrolls_wheel_to_buy():
    """验证「购买」在第二行未选中时，会先发 scroll_wheel(-1) 切换高亮再按 F。"""
    from svhp.activities.hilbert.door_nav import select_and_press_interact

    row1_box = (1056, 512, 1168, 541)
    row2_box = (1056, 587, 1107, 616)
    img_row1 = _blank_frame()
    _draw_highlighted_interact_row(img_row1, 1056, 512, 1168, 541)
    img_row2 = _blank_frame()
    _draw_highlighted_interact_row(img_row2, 1056, 587, 1107, 616)

    lines = [("恢复生命值", row1_box, 0.99), ("购买", row2_box, 0.99)]
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource([(img_row1, lines), (img_row2, lines)], ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    ok = select_and_press_interact(ctx, "购买", DEFAULT_LAYOUT)
    assert ok is True
    scrolls = [a for a in backend.actions if a["kind"] == "scroll_wheel"]
    presses = [a for a in backend.actions if a["kind"] == "press" and a["key"] == "F"]
    assert scrolls == [{"kind": "scroll_wheel", "clicks": -1}]
    assert len(presses) == 1
    assert backend.actions.index(scrolls[0]) < backend.actions.index(presses[0])


def test_door_nav_supply_shop_walks_without_shift_and_wheel_selects_row2_buy():
    """验证走向「补给商店」时不按 Shift 冲刺，遇双行提示时滚轮选中「购买」再按 F。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    row1_box = (1056, 512, 1168, 541)
    row2_box = (1056, 587, 1107, 616)
    img_row1 = _blank_frame()
    _draw_highlighted_interact_row(img_row1, 1056, 512, 1168, 541)
    img_row2 = _blank_frame()
    _draw_highlighted_interact_row(img_row2, 1056, 587, 1107, 616)

    hud_door = [("进度", _box(77, 131), 0.99), ("4/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99)]
    dual_lines = [*hud_door, ("补给商店", _box(900, 320), 0.99), ("恢复生命值", row1_box, 0.99), ("购买", row2_box, 0.99)]
    steps = [
        (img_row1, dual_lines),
        (img_row2, dual_lines),
    ]
    ocr = _ScriptedOcr()
    now = [0.0]

    def _clock() -> float:
        now[0] += 0.25
        return now[0]

    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
        clock_fn=_clock,
    )
    nav = DoorNavigator()
    res = nav._sprint_toward_door(
        ctx,
        target_kind="补给商店",
        init_y_norm=0.30,
        init_dx_norm=0.0,
        door_priority=("补给商店", "战斗"),
        layout=DEFAULT_LAYOUT,
        watch_shop_interact=True,
        watch_heal_interact=True,
    )
    assert res == "shop_opened"
    assert not any(a["kind"] == "press" and a["key"] == "SHIFT" for a in backend.actions)
    assert any(a["kind"] == "scroll_wheel" and a["clicks"] == -1 for a in backend.actions)
    assert any(a["kind"] == "press" and a["key"] == "F" for a in backend.actions)


def test_build_profiles_cinderella_scoring_and_trap_veto():
    """验证灰姑娘构筑评分：跳过纯治疗低收益「日出红」，推荐核心输出/前期经济，硬否决负收益陷阱。"""
    from svhp.activities.hilbert.profiles import evaluate_shop_item, resolve_build_profile
    from svhp.activities.hilbert.vision import ShopSlotItem

    prof = resolve_build_profile("auto", combat_preset="cinderella")
    assert prof.id == "cinderella"

    unaffordable_gold = ShopSlotItem("礼宾卡", 1, 0, (122, 540), 720, False, name="狩猎的骑士", rarity="金", rarity_tier=3)
    heal_cat = ShopSlotItem("催化剂", 0, 0, (122, 270), 180, False, name="日出红", rarity="未知", rarity_tier=0)
    crit_card = ShopSlotItem("礼宾卡", 1, 1, (296, 540), 120, False, name="焚焰连击", rarity="蓝", rarity_tier=1)
    econ_souvenir = ShopSlotItem("纪念品", 2, 0, (122, 815), 180, False, name="启动资金", rarity="蓝", rarity_tier=1)
    trap_item = ShopSlotItem("纪念品", 2, 1, (296, 815), 100, False, name="贪婪契约", rarity="紫", rarity_tier=2)
    all_items = [heal_cat, unaffordable_gold, crit_card, econ_souvenir, trap_item]

    ev_heal = evaluate_shop_item(
        prof,
        heal_cat,
        detail_title="日出红",
        detail_desc="释放奇袭技时，主控角色每秒获得等效于最大生命值上限1.5%的治疗量。",
        room_progress=(4, 12),
        currency=530,
        all_items=all_items,
    )
    assert ev_heal.buy is False

    ev_crit = evaluate_shop_item(
        prof,
        crit_card,
        detail_title="焚焰连击",
        detail_desc="普攻伤害提高30%，暴击伤害提高40%，燃烧目标额外造成最终伤害。",
        room_progress=(4, 12),
        currency=530,
        all_items=all_items,
    )
    assert ev_crit.buy is True and ev_crit.score > ev_heal.score

    ev_econ_early = evaluate_shop_item(
        prof,
        econ_souvenir,
        detail_title="启动资金",
        detail_desc="每层战斗额外获得招待券。",
        room_progress=(4, 12),
        currency=530,
        all_items=all_items,
    )
    assert ev_econ_early.buy is True

    ev_trap = evaluate_shop_item(
        prof,
        trap_item,
        detail_title="贪婪契约",
        detail_desc="最终伤害提高10%，但降低招待券收益且商品价格提高50%。",
        room_progress=(4, 12),
        currency=530,
        all_items=all_items,
    )
    assert ev_trap.buy is False and "避坑负收益" in ev_trap.reason


def test_build_profiles_external_json_extensibility(tmp_path):
    """验证外部 JSON 可零代码新增/继承角色构筑模板并被 config/resolve 识别。"""
    import json

    from svhp.activities.hilbert.profiles import (
        list_build_profile_options,
        load_build_profiles,
        resolve_build_profile,
    )

    ext = tmp_path / "hilbert_profiles.json"
    ext.write_text(
        json.dumps(
            {
                "profiles": [
                    {
                        "id": "crimson_rose",
                        "display_name": "红蔷薇 · 燃烧辅助直伤",
                        "extends": "cinderella",
                        "min_buy_score": 4.0,
                        "favorite_items": [["蔷薇徽章", 6.5]],
                        "avoid_keywords": [["某负面词条", -9.0]],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    profiles = load_build_profiles([ext])
    assert "crimson_rose" in profiles
    prof = resolve_build_profile("crimson_rose", combat_preset="general", profiles=profiles)
    assert prof.combat_preset == "cinderella"
    assert dict(prof.favorite_items)["蔷薇徽章"] == 6.5
    assert dict(prof.favorite_items)["烈焰盐"] == 5.5  # 继承自 cinderella
    assert dict(prof.avoid_keywords)["某负面词条"] == -9.0
    assert any(k == "crimson_rose" and "扩展" in lbl for k, lbl in list_build_profile_options(profiles))
    cfg = HilbertConfig.from_dict({"build_profile": "crimson_rose"})
    assert cfg.build_profile == "crimson_rose"


def test_shop_catalog_only_uses_purchasable_names_and_exact_levels():
    import csv
    from collections import Counter
    from dataclasses import replace
    from pathlib import Path
    from svhp.activities.hilbert import shop_catalog
    from svhp.activities.hilbert.vision import ShopSlotItem

    path = Path(shop_catalog.__file__).with_name("shop_catalog.csv")
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len({(r["类别"], r["名称"]) for r in rows}) == 162
    assert Counter(r["类别"] for r in rows if r["来源"] == "商店") == {"礼宾卡": 96, "纪念品": 25}
    for r in rows:
        item = ShopSlotItem(r["类别"], 1, 0, (122, 540), 126, False, r["名称"], r["品质"])
        expected = r["效果摘要"] if r["来源"] == "商店" else None
        assert shop_catalog.shop_effect(item) == expected
        if r["别名"]:
            assert shop_catalog.shop_effect(replace(item, name=r["别名"])) == expected

    img = _blank_frame()
    ocr = _ScriptedOcr([
        ("Lv.1", _box(122, 190), 0.99), ("Lv.2", _box(296, 190), 0.99),
        ("Lv.3", _box(470, 190), 0.99), ("Lv.1", _box(644, 190), 0.40),
        *[("寒水方", _box(x, 344), 0.99) for x in (122, 296, 470, 644)],
        *[("126", _box(x, 384), 0.99) for x in (122, 296, 470, 644)],
    ])
    items = parse_shop_items(img, ocr)
    assert [it.level for it in items] == [1, 2, 3, None]
    effects = [shop_catalog.shop_effect(it) for it in items]
    assert all(s in e for s, e in zip(("10%", "15%", "22.5%"), effects[:3]))
    assert effects[-1] is None
    assert not shop_catalog.shop_effect(replace(items[0], category="礼宾卡"))


def test_shop_scores_list_without_inspection_then_rechecks_discounted_purchase(monkeypatch):
    from svhp.activities.hilbert import runner

    def no_inspection(*args, **kwargs):
        pytest.fail("图鉴已收录的商品不应逐个读取详情")

    monkeypatch.setattr(runner, "parse_shop_item_detail", no_inspection)
    img = _blank_frame()
    # 先选打折金卡，余额变化后根据新的预算重算，不能把原来的可买状态带到下一帧。
    img[575:628, 224:368] = (93, 176, 207)
    img[575:628, 50:194] = (143, 96, 112)
    shop = [
        ("Lv.1", _box(122, 190), 0.99), ("寒水方", _box(122, 344), 0.99), ("126", _box(122, 384), 0.99),
        ("开幕示威", _box(122, 622), 0.99), ("126", _box(122, 664), 0.99),
        ("冰镇潘趣", _box(296, 622), 0.99), ("252", _box(296, 664), 0.99),
        ("翻倍的筹码", _box(122, 896), 0.99), ("210", _box(122, 943), 0.99),
        ("购买", _box(1662, 990), 0.99),
    ]
    initial = [*shop, ("300", _box(1680, 60), 0.99)]
    selected = [*initial, ("冰镇潘趣", _box(1460, 166), 0.99), ("252", _box(1620, 910), 0.99)]
    after = [*shop, ("48", _box(1680, 60), 0.99), ("已售罄", _box(296, 550), 0.99)]
    ocr, backend = _ScriptedOcr(), DryRunInput()
    src = _SequenceSource([(img, x) for x in (initial, selected, after)], ocr)
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    stats, inspected = runner.HilbertStats(), {}
    act, pending = runner._handle_shop(ctx, ctx.grab(), DEFAULT_LAYOUT, stats, inspected_cache=inspected)
    assert (act, pending) == ("bought", ((1, 1), 300))
    assert len(inspected) == 4 and inspected[0, 0].level == 1
    assert [(a["x"], a["y"]) for a in backend.actions] == [(296, 540), (1662, 990)]
    act, _ = runner._handle_shop(ctx, ctx.grab(), DEFAULT_LAYOUT, stats, inspected_cache=inspected, pending_purchase=pending)
    assert act == "exited" and stats.shop_buys == 1


@pytest.mark.parametrize("title, price", [("另一件商品", "360"), ("冰镇潘趣", "已售罄"), ("冰镇潘趣", "720")])
def test_shop_skips_stale_or_changed_detail(title, price):
    from svhp.activities.hilbert.runner import HilbertStats, _handle_shop

    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    shop = [("500", _box(1680, 60), 0.99), ("冰镇潘趣", _box(122, 622), 0.99),
            ("360", _box(122, 664), 0.99), ("购买", _box(1662, 990), 0.99)]
    selected = [*shop, (title, _box(1460, 166), 0.99), (price, _box(1620, 910), 0.99)]
    src = _SequenceSource([(img, shop), (img, selected)], ocr)
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    stats = HilbertStats()
    _handle_shop(ctx, ctx.grab(), DEFAULT_LAYOUT, stats)
    assert stats.shop_buys == 0
    assert [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"] == [(122, 540)]


def test_smart_shop_inspects_skips_low_synergy_and_buys_best_item():
    """验证智能商店逐格检视右侧详情，跳过低收益「日出红」，只购高契合礼宾卡并保留剩余招待券退出。"""
    from svhp.activities.hilbert.runner import HilbertStats, _handle_shop

    img_list = _blank_frame()
    list_lines = [
        ("530", _box(1680, 60), 0.99),
        ("日出红", _box(122, 344), 0.99),
        ("180", _box(122, 384), 0.99),
        ("焚焰强袭", _box(296, 622), 0.99),
        ("120", _box(296, 664), 0.99),
        ("购买", _box(1662, 990), 0.99),
    ]
    detail_heal = [*list_lines, ("日出红", _box(1464, 168), 0.99), ("释放奇袭技时每秒获得治疗量。", _box(1600, 384), 0.99)]
    detail_dmg = [*list_lines, ("焚焰强袭", _box(1464, 168), 0.99), ("普攻伤害提高，暴击伤害提高，燃烧易伤。", _box(1600, 384), 0.99)]
    list_after_buy = [
        ("410", _box(1680, 60), 0.99),
        ("日出红", _box(122, 344), 0.99),
        ("180", _box(122, 384), 0.99),
        ("已售罄", _box(296, 551), 0.99),
        ("120", _box(296, 664), 0.99),
    ]

    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource([(img_list, list_lines), (img_list, detail_heal), (img_list, detail_dmg), (img_list, list_after_buy)], ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    cfg = HilbertConfig(combat_preset="cinderella", build_profile="auto")
    stats = HilbertStats()
    cache = {}
    act1, pending = _handle_shop(ctx, ctx.grab(), DEFAULT_LAYOUT, stats, cfg=cfg, room_progress=(4, 12), inspected_cache=cache)
    # 先检视了 (0,0) 与 (1,1)，但只买了 (1,1)
    assert act1 == "bought"
    assert pending == ((1, 1), 530)
    assert cache[(0, 0)].buy is False
    assert cache[(1, 1)].buy is True

    # 购买完成后仅剩低收益「日出红」，应保留 410 券直接按 Esc 退出！
    act2, _ = _handle_shop(ctx, ctx.grab(), DEFAULT_LAYOUT, stats, cfg=cfg, room_progress=(4, 12), pending_purchase=pending, inspected_cache=cache)
    assert act2 == "exited"
    assert stats.shop_buys == 1
    assert any(a["kind"] == "press" and a["key"] == "ESC" for a in backend.actions)


def test_choose_best_card_index_uses_build_profile_within_same_tier():
    """验证同品质下 build_profile='cinderella' 优先选普攻/暴击/燃烧，且仍严格保持 金>紫>蓝。"""
    import cv2

    from svhp.activities.hilbert.vision import choose_best_card_index

    img = _blank_frame()
    for cx in DEFAULT_LAYOUT.card_centers_x:
        cv2.rectangle(img, (cx - 120, 220), (cx + 120, 440), (200, 120, 60), -1)  # 三张同为蓝色
    ocr = _ScriptedOcr([
        ("治疗量提升，受击时恢复生命。", (420, 500, 580, 600), 0.99),
        ("普攻与重击最终伤害提高，暴击率提升。", (880, 500, 1040, 600), 0.99),
        ("低频技能伤害小幅提升。", (1340, 500, 1500, 600), 0.99),
    ])
    idx = choose_best_card_index(img, "礼宾卡选择", strategy="smart", ocr=ocr, build_profile="cinderella")
    assert idx == 1

    # 第一张升为金色 -> 即使词条普通仍硬优先金卡！
    cx0 = DEFAULT_LAYOUT.card_centers_x[0]
    cv2.rectangle(img, (cx0 - 120, 220), (cx0 + 120, 440), (60, 200, 240), -1)
    idx_gold = choose_best_card_index(img, "礼宾卡选择", strategy="smart", ocr=ocr, build_profile="cinderella")
    assert idx_gold == 0


def test_card_rarity_ignores_yellow_center_icon():
    """验证卡片中央圆形黄色图标（如「焦化铜」雷电徽章）不会将蓝卡误判为金卡。"""
    import cv2

    from svhp.activities.hilbert.vision import detect_card_rarities

    img = _blank_frame()
    cx0 = DEFAULT_LAYOUT.card_centers_x[0]
    # 蓝色标题渐变带（蓝卡真实底色）+ 中央亮黄图标圆盘
    cv2.rectangle(img, (cx0 - 135, 395), (cx0 + 135, 455), (210, 140, 65), -1)
    cv2.circle(img, (cx0, 340), 55, (45, 205, 235), -1)
    # 第二张为真正金色卡片
    cx1 = DEFAULT_LAYOUT.card_centers_x[1]
    cv2.rectangle(img, (cx1 - 135, 210), (cx1 + 135, 265), (70, 205, 240), -1)
    cv2.rectangle(img, (cx1 - 135, 395), (cx1 + 135, 455), (70, 205, 240), -1)
    assert detect_card_rarities(img) == ("蓝", "金", "未知")


def test_damage_formula_diminishing_returns_and_crit_cap():
    """验证独立乘区公式：高 ATK% 稀释时优先未稀释最终伤害/易伤；暴击率满 100% 后额外暴击率收益为 0。"""
    from svhp.activities.hilbert.profiles import DamageFormulaState, marginal_dps_gain

    st_atk = DamageFormulaState(atk_pct=1.80, dmg_pct=0.40, crit_rate=1.00, crit_dmg=1.20)
    g_atk = marginal_dps_gain(st_atk, "攻击力提高30%")
    g_final = marginal_dps_gain(st_atk, "最终伤害提高20%")
    g_vuln = marginal_dps_gain(st_atk, "易伤20%")
    g_cr = marginal_dps_gain(st_atk, "暴击率提高25%")
    g_cd = marginal_dps_gain(st_atk, "暴击伤害提高40%")
    assert g_final > g_atk
    assert g_vuln > g_atk
    assert g_cr == 0.0
    assert g_cd > g_cr


def test_telemetry_records_card_and_shop_offers_and_choices():
    """验证 telemetry_sink 完整记录三选一待选/选中项以及商店所有候选与购买结果。"""
    from svhp.activities.hilbert.runner import HilbertStats, _handle_card_select

    img = _blank_frame()
    ocr = _ScriptedOcr([
        ("治疗量提升。", (420, 500, 580, 600), 0.99),
        ("最终伤害提高25%，暴击伤害提高30%。", (880, 500, 1040, 600), 0.99),
        ("确认", _box(1715, 990), 0.99),
    ])
    backend = DryRunInput()
    ctx = BotContext(_SequenceSource([(img, ocr.entries)], ocr), ocr=ocr, input_backend=backend, dry_run=True, stop_check=lambda: False, **_fast_time_kwargs())
    from svhp.activities.hilbert.profiles import DamageFormulaState, resolve_build_profile

    sink: list[dict] = []
    stats = HilbertStats()
    cfg = HilbertConfig(combat_preset="cinderella", build_profile="auto")
    prof = resolve_build_profile(cfg.build_profile, combat_preset=cfg.combat_preset)
    st = DamageFormulaState.from_profile(prof)
    picked = _handle_card_select(
        ctx,
        ctx.grab(),
        cfg,
        DEFAULT_LAYOUT,
        stats,
        card_kind="礼宾卡选择",
        build_profile=prof,
        room_progress=(5, 12),
        stat_state=st,
        telemetry_sink=sink,
    )
    assert picked == 1
    assert len(sink) == 1
    rec = sink[0]
    assert rec["kind"] == "card_select"
    assert rec["chosen_slot"] == 2
    assert len(rec["offered"]) == 3
    assert rec["offered"][1]["dps_gain_pct"] > rec["offered"][0]["dps_gain_pct"]


def test_detect_and_handle_combat_failed_retries_once_then_settles():
    """验证战斗失败页识别（y=0.224），首次点「重新挑战」，二次失败点「终止并结算」。"""
    img = _blank_frame()
    failed_entries = [
        ("战斗失败", _box(959, 242), 0.99),
        ("终止并结算", _box(705, 988), 0.99),
        ("重新挑战", _box(1214, 989), 0.99),
    ]
    ocr = _ScriptedOcr(failed_entries)
    assert detect_hilbert_page(img, ocr).page == "combat_failed"

    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource([(img, failed_entries), (img, failed_entries)], ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", auto_claim_rewards=False), max_loops=2)
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert clicks == [(1214, 989), (705, 988)]


def test_cinderella_combat_locks_once_and_steps_forward():
    """验证灰姑娘战斗仅在开战锁定一次中键（不反复关锁），并周期性前压 W 贴近远程怪。"""
    from svhp.activities.hilbert.runner import _run_hilbert_combat

    img = _blank_frame()
    combat_hud = [("击败所有敌人: 0/3", _box(160, 280), 0.99), ("简化模式", _box(1800, 500), 0.99)]
    end_hud = [("催化剂选择", _box(180, 60), 0.99)]
    steps = [(img, combat_hud)] * 10 + [(img, end_hud)]
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += float(dt)

    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=_sleep,
        clock_fn=lambda: now[0],
    )
    res = _run_hilbert_combat(ctx, HilbertConfig(combat_preset="cinderella", auto_defend=False), DEFAULT_LAYOUT, max_combat_s=40.0)
    assert res == "card_select"
    middles = [a for a in backend.actions if a["kind"] == "click" and a["button"] == "middle"]
    w_downs = [a for a in backend.actions if a["kind"] == "key_down" and a["key"] == "W"]
    assert len(middles) == 1
    assert len(w_downs) >= 2
    # 每次 E 后跃齐射后紧跟 W + Shift 冲刺贴回近战距离
    first_e_idx = next(i for i, a in enumerate(backend.actions) if a["kind"] == "press" and a["key"] == "E")
    after_e = backend.actions[first_e_idx + 1 : first_e_idx + 4]
    assert any(a["kind"] == "key_down" and a["key"] == "W" for a in after_e)
    assert any(a["kind"] == "press" and a["key"] == "SHIFT" for a in after_e)


def test_door_nav_supply_shop_no_blind_relay_steps_back_and_opens():
    """验证「补给商店」标签升出顶边后禁止盲目 W 接力穿人，会微退 S 并检测打开 [F] 购买。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    row2_box = (1056, 587, 1107, 616)
    img_no_prompt = _blank_frame()
    img_buy = _blank_frame()
    _draw_highlighted_interact_row(img_buy, 1056, 587, 1107, 616)

    hud_door = [("进度", _box(77, 131), 0.99), ("4/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99)]
    steps = [
        (img_no_prompt, hud_door),
        (img_buy, [*hud_door, ("购买", row2_box, 0.99)]),
    ]
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    nav = DoorNavigator()
    nav.approached_door_recently = True
    nav.last_target_kind = "补给商店"
    res = nav.step(ctx, ctx.grab(), door_priority=("补给商店", "战斗"), layout=DEFAULT_LAYOUT, watch_shop_interact=True)
    assert res == "shop_opened"
    assert not any(a["kind"] == "key_down" and a["key"] == "W" for a in backend.actions)
    assert any(a["kind"] == "key_down" and a["key"] == "S" for a in backend.actions)
    assert any(a["kind"] == "press" and a["key"] == "F" for a in backend.actions)


def test_detect_settle_confirm_page():
    """验证终止并结算二次确认弹窗识别为 settle_confirm。"""
    img = _blank_frame()
    entries = [
        ("当前进度可获得以上奖励，是否结算？", _box(960, 500), 0.99),
        ("取消", _box(788, 763), 0.99),
        ("确认", _box(1133, 764), 0.99),
    ]
    assert detect_hilbert_page(img, _ScriptedOcr(entries)).page == "settle_confirm"


def test_find_blue_checkout_portal_1080p_and_4k():
    """验证 12/12 远距淡蓝「退房离店」传送门矩形纯视觉检出（兼容 1080p/4K，无蓝门返回 None）。"""
    from svhp.activities.hilbert.vision import find_blue_checkout_portal

    img = _blank_frame()
    assert find_blue_checkout_portal(img) is None
    # BGR 淡蓝紫发光矩形 (230, 170, 140) -> H≈108, S≈100, V≈230
    img[410:470, 980:1012] = (230, 170, 140)
    pt = find_blue_checkout_portal(img)
    assert pt is not None and 980 <= pt[0] <= 1012 and 410 <= pt[1] <= 470
    # 4K 缩放验证
    img4k = cv2.resize(img, (3840, 2160), interpolation=cv2.INTER_NEAREST)
    pt4k = find_blue_checkout_portal(img4k)
    assert pt4k is not None and 1960 <= pt4k[0] <= 2024 and 820 <= pt4k[1] <= 940


def test_runner_watch_shop_only_inside_shop_interior(monkeypatch):
    """验证 3/12 门外「补给商店」出口门不会开启 watch_shop_interact（正常直穿进房），4/12 房内才开启防穿人模式。"""
    import svhp.activities.hilbert.runner as runner_mod

    seen_watch: list[bool] = []

    def _fake_step(self, ctx, frame, *, door_priority, layout, ignore_supply_shop=False, watch_shop_interact=False, watch_heal_interact=False):
        seen_watch.append(bool(watch_shop_interact))
        return "continued"

    monkeypatch.setattr(runner_mod.DoorNavigator, "step", _fake_step)
    img = _blank_frame()
    ocr = _ScriptedOcr()
    frame_3 = (img, [("进度", _box(77, 131), 0.99), ("3/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99), ("补给商店", _box(900, 300), 0.99)])
    frame_4 = (img, [("进度", _box(77, 131), 0.99), ("4/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99), ("补给商店", _box(900, 300), 0.99)])
    # 3/12 立即直穿，4/12 优先寻店。找店次数耗尽后仍须带着交互检测进入导航。
    steps = [frame_3] + [frame_4] * (runner_mod._SHOP_NPC_MAX_ATTEMPTS + 1)
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=DryRunInput(),
        dry_run=True,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", supply_buy=True, auto_claim_rewards=False), max_loops=len(steps))
    assert seen_watch == [False, True]


def test_damage_formula_mechanic_god_cards_and_no_catalyst_false_lv():
    """验证机制型神卡等效乘区与双词条解析，且催化剂「角色等级*2」缩放文本不会误判为等级提升。"""
    from svhp.activities.hilbert.profiles import parse_stat_deltas_from_text

    assert parse_stat_deltas_from_text("冰镇潘趣 所有伤害均被视为暴击。").get("crit_rate", 0.0) >= 1.0
    d_lv = parse_stat_deltas_from_text("隐秘的成长 战斗开始时，参与伤害结算的[角色等级]系数均提升1级。")
    assert d_lv.get("mult_pct") == pytest.approx(0.12)
    assert parse_stat_deltas_from_text("双重奇袭 全队角色释放奇袭技时，均被视为释放2次。").get("final_dmg_pct") == pytest.approx(0.14)
    assert parse_stat_deltas_from_text("火中锻剑 灰姑娘同时处于[临时淬火状态]和[淬火状态]时，每次攻击额外造成真实伤害。").get("final_dmg_pct") == pytest.approx(0.28)
    d_knight = parse_stat_deltas_from_text("狩猎的骑士 每击败1个敌人，暴击率和暴击伤害永久提升10%。")
    assert d_knight.get("crit_rate", 0.0) > 0.0 and d_knight.get("crit_dmg", 0.0) > 0.0
    # 焦化铜的「角色等级*2」是伤害系数公式，不是等级+2！
    d_copper = parse_stat_deltas_from_text("焦化铜 击晕敌人时造成（角色等级*2*[破韧增势]+250%攻击力）电激伤害。")
    assert d_copper.get("mult_pct", 0.0) == 0.0


def test_card_and_shop_rarity_16_9_multi_res():
    """验证 detect_card_rarities 与 _detect_shop_tile_rarity 在 1080p / 2K / 4K 下结果完全一致。"""
    from svhp.activities.hilbert.vision import _detect_shop_tile_rarity, detect_card_rarities

    img = _blank_frame()
    for cx, color in zip(DEFAULT_LAYOUT.card_centers_x, [(220, 120, 40), (40, 195, 240), (195, 70, 155)]):
        img[215:275, cx - 120:cx + 120] = color
    img[270 + 40:270 + 82, 122 - 60:122 + 60] = (40, 195, 240)  # 商店格 (122,270) 金色底部色光

    for (w, h) in ((1920, 1080), (2560, 1440), (3840, 2160)):
        scaled = img if (w, h) == (1920, 1080) else cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
        assert detect_card_rarities(scaled) == ("蓝", "金", "紫")
        assert _detect_shop_tile_rarity(scaled, 122, 270) == (3, "金")


def test_door_nav_rechecks_buy_when_only_upper_heal_row_visible():
    """验证补给房内只见上排「恢复生命值」，滞后 1 帧叠出「购买」时优先滚轮选中打开商店。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    row1_box = (1056, 512, 1168, 541)
    row2_box = (1056, 587, 1107, 616)
    img_row1 = _blank_frame()
    _draw_highlighted_interact_row(img_row1, 1056, 512, 1168, 541)
    img_row2 = _blank_frame()
    _draw_highlighted_interact_row(img_row2, 1056, 587, 1107, 616)

    hud_door = [("进度", _box(77, 131), 0.99), ("4/12", _box(82, 165), 0.99), ("选择一扇门进入下一房间", _box(182, 304), 0.99)]
    steps = [
        (img_row1, [*hud_door, ("补给商店", _box(900, 320), 0.99), ("恢复生命值", row1_box, 0.99)]),
        (img_row1, [*hud_door, ("补给商店", _box(900, 320), 0.99), ("恢复生命值", row1_box, 0.99), ("购买", row2_box, 0.99)]),
        (img_row2, [*hud_door, ("补给商店", _box(900, 320), 0.99), ("恢复生命值", row1_box, 0.99), ("购买", row2_box, 0.99)]),
    ]
    ocr = _ScriptedOcr()
    now = [0.0]

    def _clock() -> float:
        now[0] += 0.25
        return now[0]

    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
        clock_fn=_clock,
    )
    nav = DoorNavigator()
    res = nav._sprint_toward_door(
        ctx,
        target_kind="补给商店",
        init_y_norm=0.30,
        init_dx_norm=0.0,
        door_priority=("补给商店", "战斗"),
        layout=DEFAULT_LAYOUT,
        watch_shop_interact=True,
        watch_heal_interact=True,
    )
    assert res == "shop_opened"
    assert any(a["kind"] == "scroll_wheel" and a["clicks"] == -1 for a in backend.actions)
    assert any(a["kind"] == "press" and a["key"] == "F" for a in backend.actions)


def test_incentive_approach_watches_interact_and_presses_f():
    """验证开启住宿激励后，走近宝箱期间一旦出现 [F] 住宿激励 立即停步按 F（绝不走过头）。"""
    img = _blank_frame()
    hud_door = [
        ("进度", _box(77, 131), 0.99),
        ("5/12", _box(82, 165), 0.99),
        ("选择一扇门进入下一房间", _box(182, 304), 0.99),
    ]
    steps = [
        (img, [*hud_door, ("住宿激励", _box(900, 320), 0.99)]),
        (img, [*hud_door, ("住宿激励", _box(1060, 560), 0.99)]),
    ]
    ocr = _ScriptedOcr()
    now = [0.0]

    def _clock() -> float:
        now[0] += 0.12
        return now[0]

    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
        clock_fn=_clock,
    )
    run_hilbert(
        ctx,
        HilbertConfig(start_mode="in_game", incentive_mode="double", auto_claim_rewards=False),
        max_loops=1,
    )
    assert any(a["kind"] == "key_down" and a["key"] == "W" for a in backend.actions)
    assert any(a["kind"] == "key_up" and a["key"] == "W" for a in backend.actions)
    assert any(a["kind"] == "press" and a["key"] == "F" for a in backend.actions)


def test_elite_chest_disappearing_cannot_trigger_next_door():
    """看见可选奖励后，浮标短暂消失也不能直接冲进下一房。"""
    hud = [("进度", _box(77, 131), 0.99), ("5/12", _box(82, 165), 0.99),
           ("选择一扇门进入下一房间", _box(182, 304), 0.99), ("战斗", _box(922, 320), 0.99)]
    img = _blank_frame()
    frames = [(img, [*hud, ("消耗精力换取奖励", _box(190, 335), 0.99)])] + [(img, hud)] * 8
    backend = DryRunInput()
    ocr = _ScriptedOcr()
    ctx = BotContext(_SequenceSource(frames, ocr), ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())
    result = run_hilbert(ctx, HilbertConfig(start_mode="in_game", incentive_mode="double"), max_loops=len(frames))
    assert "保留奖励" in result
    assert not any(a.get("key") in ("W", "F") for a in backend.actions)


def test_door_to_supply_room_stops_when_both_have_same_task():
    """3 和 4 房任务相同，房号变化当帧应停止穿门接力。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    lines = [("进度", _box(77, 131), 0.99), ("4/12", _box(82, 165), 0.99),
             ("选择一扇门进入下一房间", _box(182, 304), 0.99)]
    backend = DryRunInput()
    ocr = _ScriptedOcr()
    ctx = BotContext(_SequenceSource([(_blank_frame(), lines)], ocr), ocr=ocr,
                     input_backend=backend, dry_run=True, **_fast_time_kwargs())
    nav = DoorNavigator(room_progress=(3, 12), approached_door_recently=True, last_target_kind="补给商店")
    assert nav.step(ctx, ctx.grab(), door_priority=("补给商店",), layout=DEFAULT_LAYOUT) == "entered"
    assert nav.room_progress == (4, 12) and not backend.actions


def test_checkout_searches_for_incentive_before_exiting_when_enabled():
    """验证终局房开启住宿激励且未领取时，遇到 [F] 退房离店 会先向右微移寻找宝箱 3 次，再允许退房。"""
    img = _blank_frame()
    checkout_prompt = [
        ("进度", _box(77, 131), 0.99),
        ("12/12", _box(93, 167), 0.99),
        ("交互后结算本局", _box(150, 306), 0.99),
        ("退房离店", _box(1060, 560), 0.99),
    ]
    steps = [(img, checkout_prompt)] * 4
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource(steps, ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=True,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    run_hilbert(
        ctx,
        HilbertConfig(start_mode="in_game", incentive_mode="double", auto_claim_rewards=False),
        max_loops=4,
    )
    d_downs = [a for a in backend.actions if a["kind"] == "key_down" and a["key"] == "D"]
    f_presses = [a for a in backend.actions if a["kind"] == "press" and a["key"] == "F"]
    assert len(d_downs) == 3
    assert len(f_presses) == 1
    assert backend.actions.index(d_downs[-1]) < backend.actions.index(f_presses[0])


def test_door_target_x_norm_left_tps_parallax():
    """验证实测左越肩 TPS 视差曲线：中远距 0.490，中距平滑左移，近距保守收敛至 0.472。"""
    from svhp.activities.hilbert.door_nav import door_target_x_norm

    assert door_target_x_norm(0.35) == pytest.approx(0.490)
    assert door_target_x_norm(0.28) == pytest.approx(0.490)
    assert door_target_x_norm(0.20) == pytest.approx(0.481)
    assert door_target_x_norm(0.12) == pytest.approx(0.472)
    assert door_target_x_norm(0.08) == pytest.approx(0.472)


def test_checkout_reward_before_exit_with_two_markers():
    """同时出现宝箱和出口时，先向右侧宝箱转向，再领双倍，最后才允许向门交互。"""
    img = _blank_frame()
    hud = [
        ("进度", _box(77, 131), 0.99), ("12/12", _box(93, 167), 0.99),
        ("交互后结算本局", _box(150, 306), 0.99),
    ]
    active = [*hud, ("(可选) 消耗精力换取奖励", _box(179, 333), 0.99)]
    chest = ("住宿激励", _box(1250, 328), 0.99)
    door = ("退房离店", _box(648, 298), 0.99)
    entries = [
        [*active, door, chest],
        [*active, ("住宿激励", _box(1060, 560), 0.99)],
        [
            ("124/240", _box(1760, 60), 0.99),
            ("放弃", _box(617, 760), 0.99),
            ("单倍领取", _box(1005, 760), 0.99),
            ("双倍领取", _box(1355, 758), 0.99),
        ],
        [*hud, ("退房离店", _box(1060, 560), 0.99)],
    ]
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource([(img, lines) for lines in entries], ocr), ocr=ocr,
        input_backend=backend, dry_run=True, **_fast_time_kwargs(),
    )
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", incentive_mode="double"), max_loops=len(entries))
    turns = [a["dx"] for a in backend.actions if a["kind"] == "move_rel"]
    assert turns and min(turns) > 0
    actions = [a for a in backend.actions if a["kind"] in ("press", "click")]
    assert [a["kind"] for a in actions] == ["press", "click", "press"]
    assert actions[0]["key"] == actions[2]["key"] == "F"
    assert (actions[1]["x"], actions[1]["y"]) == (1355, 758)


def test_checkout_cannot_skip_advertised_reward_after_three_misses():
    img = _blank_frame()
    prompt = [
        ("进度", _box(77, 131), 0.99),
        ("12/12", _box(93, 167), 0.99), ("交互后结算本局", _box(150, 306), 0.99),
        ("退房离店", _box(1060, 560), 0.99),
    ]
    first = [*prompt, ("消耗精力换取奖励", _box(179, 333), 0.99)]
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource([(img, first), (img, prompt)], ocr), ocr=ocr,
        input_backend=backend, dry_run=True, **_fast_time_kwargs(),
    )
    result = run_hilbert(ctx, HilbertConfig(start_mode="in_game", incentive_mode="double"), max_loops=9)
    assert "保留奖励" in result
    assert not any(a.get("key") == "F" for a in backend.actions)


@pytest.mark.parametrize("duration", [0.08, 0.4])
@pytest.mark.parametrize("target", ["购买", "恢复生命值", "住宿激励", "开启战斗"])
def test_press_f_immediately_on_single_frame_prompt(target, duration):
    """运动中提示只出现一帧，补给在松键前按 F，其他交互仍先停步。"""
    from svhp.activities.hilbert.door_nav import move_watching_interact

    timings = _fast_time_kwargs()
    stamps = []

    class TimedInput(DryRunInput):
        def key_up(self, key):
            stamps.append(timings["clock_fn"]())
            super().key_up(key)

        def press(self, key, *, hold_s=0.05):
            stamps.append(timings["clock_fn"]())
            super().press(key, hold_s=hold_s)

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = TimedInput()
    source = _SequenceSource([(img, [(target, _box(1060, 560), 0.99)]), (img, []), (img, [])], ocr)
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **timings)
    hit = move_watching_interact(ctx, ("W",), duration, (target,), DEFAULT_LAYOUT, poll_s=0.08, press_on_hit=True)
    assert hit == target and source.idx == 1
    assert stamps == [0.08, 0.08]
    order = [("key_up", "W"), ("press", "F")]
    if target in ("购买", "恢复生命值"):
        order.reverse()
    assert [(a["kind"], a["key"]) for a in backend.actions] == [("key_down", "W"), *order]


def test_short_interact_prompt_returns_immediately_on_detection():
    """提示只出现一帧，命中时立即松键并返回，不等下一帧或后退。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    steps = [(img, []), (img, [("退房离店", _box(1060, 560), 0.99)]), (img, [])]
    ctx = BotContext(
        _SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=False,
        stop_check=lambda: False, **_fast_time_kwargs(),
    )
    result = DoorNavigator().approach_interaction(ctx, ctx.grab(), (908, 190), ("退房离店",), DEFAULT_LAYOUT)
    assert result == "退房离店"
    assert [(a["kind"], a["key"]) for a in backend.actions if a["kind"].startswith("key_")] == [
        ("key_down", "W"), ("key_up", "W"),
    ]
    # 退房仍交由上层检查奖励是否已处理。
    assert not any(a.get("key") == "F" for a in backend.actions)


@pytest.mark.parametrize("progress,task,expected", [
    ("10/12", "选择一扇门进入下一房间", "entered"),
    ("9/12", "与目标交互后开启战斗", "entered"),
    ("", "", "continued"),
    ("9/12", "选择一扇门进入下一房间", "continued"),
])
def test_sprint_needs_evidence_of_entry(progress, task, expected):
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    steps = [(img, [(progress, _box(93, 167), 0.99), (task, _box(160, 306), 0.99)])]
    ctx = BotContext(
        _SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=False,
        stop_check=lambda: False, **_fast_time_kwargs(),
    )
    nav = DoorNavigator(room_progress=(9, 12))
    result = nav._sprint_toward_door(
        ctx, target_kind="补给商店", init_y_norm=0.16, init_dx_norm=0.01,
        door_priority=("补给商店",), layout=DEFAULT_LAYOUT,
    )
    assert result == expected
    assert [a["kind"] for a in backend.actions if a.get("key") == "W"] == ["key_down", "key_up"]


@pytest.mark.parametrize("stop_at", [0.20, None])
def test_duplicate_wgc_frames_and_f8_release_w(stop_at):
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    img[:, ::40] = 245
    frame = CapturedFrame(img, img, CanvasTransform.identity(1920, 1080), "wgc", timestamp=1.0)

    class RepeatSource:
        def grab(self):
            return frame

    time_args = _fast_time_kwargs()
    backend = DryRunInput()
    ctx = BotContext(
        RepeatSource(), ocr=_ScriptedOcr(), input_backend=backend, dry_run=False,
        stop_check=lambda: stop_at is not None and time_args["clock_fn"]() >= stop_at, **time_args,
    )

    def run():
        return DoorNavigator()._sprint_toward_door(
            ctx, target_kind="战斗", init_y_norm=0.36, init_dx_norm=0.0,
            door_priority=("战斗",), layout=DEFAULT_LAYOUT,
        )

    if stop_at is not None:
        with pytest.raises(StopRequested):
            run()
    else:
        assert run() == "continued"
        assert 0.35 <= time_args["clock_fn"]() < 0.4
    assert [a["kind"] for a in backend.actions if a.get("key") == "W"] == ["key_down", "key_up"]


def test_direct_combat_entry_needs_banner_after_empty_transition():
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    for banner, expected in [("战斗开始", "entered"), ("", "continued")]:
        ocr = _ScriptedOcr()
        backend = DryRunInput()
        timer = _fast_time_kwargs()

        class DelayedBanner:
            def grab(self):
                if backend.actions[-1] == {"kind": "key_up", "key": "W"}:
                    assert timer["clock_fn"]() >= 0.12
                    ocr.entries = [(banner, _box(960, 315), 0.99)]
                return CapturedFrame(img, img, CanvasTransform.identity(1920, 1080), "image")

        ctx = BotContext(
            DelayedBanner(), ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **timer,
        )
        nav = DoorNavigator(room_progress=(8, 12), approached_door_recently=True)
        assert nav._sprint_toward_door(
            ctx, target_kind="战斗", init_y_norm=0.10, init_dx_norm=0.01,
            door_priority=("战斗",), layout=DEFAULT_LAYOUT,
        ) == expected
        assert nav.room_progress == ((9, 12) if banner else (8, 12))


def test_zoom_once_per_room_never_conflicts_with_interact_list():
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    frame = CapturedFrame(img, img, CanvasTransform.identity(1920, 1080), "wgc")
    ocr = _ScriptedOcr([("恢复生命值", _box(1060, 560), 0.99)])
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource([(img, [])], ocr), ocr=ocr, input_backend=backend, dry_run=False,
        stop_check=lambda: False, **_fast_time_kwargs(),
    )
    nav = DoorNavigator()
    nav._prepare_camera(ctx, frame, DEFAULT_LAYOUT)
    assert not backend.actions and not nav.camera_wide
    ocr.entries = []
    nav._prepare_camera(ctx, frame, DEFAULT_LAYOUT)
    nav._prepare_camera(ctx, frame, DEFAULT_LAYOUT)
    assert nav.camera_wide
    assert [a["clicks"] for a in backend.actions if a["kind"] == "scroll_wheel"] == [-1] * 12
    nav.reset_room()
    assert not nav.camera_wide and nav.pitch_deg is None


def test_near_target_disappearing_does_not_switch_to_another_label():
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(
        _SequenceSource([(img, [("随机事件", _box(1470, 348), 0.99)])], ocr),
        ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs(),
    )
    nav = DoorNavigator(approached_door_recently=True, last_target_kind="战斗", last_door_dx=0.01)
    nav.step(ctx, ctx.grab(), door_priority=("随机事件", "战斗"), layout=DEFAULT_LAYOUT)
    assert [a.get("key") for a in backend.actions] == ["W", "W"]
    assert nav.last_target_kind == "战斗"


@pytest.mark.parametrize("task", [
    ("选择", "扇门进入下·房间"), ("选择·扇门进入下一房间",), ("选择一扇门",),
])
def test_split_door_task_consistent_in_exploration_and_sprint(task):
    from svhp.activities.hilbert.door_nav import _read_door_status
    from svhp.activities.hilbert.vision import is_still_door_select

    img = _blank_frame()
    entries = [("进度", _box(82, 131), 0.99), ("4/12", _box(82, 165), 0.99)]
    entries.extend((part, _box(115 + i * 87, 305), 0.99) for i, part in enumerate(task))
    ocr = _ScriptedOcr(entries)
    assert detect_hilbert_page(img, ocr).page == "room_door_select"
    assert is_still_door_select(img, ocr)
    assert _read_door_status(img, ocr, DEFAULT_LAYOUT, watch_interact=False)[:3] == (True, False, (4, 12))


@pytest.mark.parametrize("returns", [True, False])
def test_one_missing_priority_frame_does_not_turn_to_neighbor_or_require_recovery(returns):
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    event = ("随机事件", _box(1307, 371), 0.99)
    battle = ("战斗", _box(936, 390), 0.99)
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    steps = [(img, [event]), (img, [battle, event] if returns else [event])]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=True,
                     **_fast_time_kwargs())
    nav = DoorNavigator(prev_align_kind="战斗", last_target_kind="战斗", prev_align_turn=434, align_tries=5)
    for i in range(2):
        nav.step(ctx, ctx.grab(), door_priority=("战斗", "随机事件"), layout=DEFAULT_LAYOUT)
        if i == 0:
            assert backend.actions == []
    assert nav.recovery_count == 0
    assert nav.last_target_kind == ("战斗" if returns else "随机事件")
    assert backend.actions[0]["kind"] == ("key_down" if returns else "move_rel")


@pytest.mark.parametrize("progress,expected", [("1/12", "stuck"), ("2/12", "entered"), ("", "continued")])
def test_near_door_loss_uses_same_room_and_elapsed_motion(progress, expected):
    """门牌贴顶后只在原房、场景持续停滞时提前绕门扇，优先确认新房。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    img[:, ::15] = 160
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    timer = _fast_time_kwargs()
    hud = [("选择一扇门进入下一房间", _box(180, 304), 0.99)]
    steps = [(img, hud), (img + 3, [*hud, (progress, _box(92, 166), 0.99)])]

    class SlowFrames(_SequenceSource):
        def grab(self):
            timer["sleep_fn"](0.39)
            return super().grab()

    ctx = BotContext(SlowFrames(steps, ocr), ocr=ocr, input_backend=backend, dry_run=False,
                     stop_check=lambda: False, **timer)
    nav = DoorNavigator(room_progress=(1, 12), approached_door_recently=True)
    assert nav._sprint_toward_door(
        ctx, target_kind="战斗", init_y_norm=0.10, init_dx_norm=0.025,
        door_priority=("战斗",), layout=DEFAULT_LAYOUT, max_duration_s=1.0,
    ) == expected
    assert [a["kind"] for a in backend.actions if a.get("key") == "W"] == ["key_down", "key_up"]
    if expected == "stuck":
        assert timer["clock_fn"]() < 1 and nav.last_door_dx == 0.025


def test_blocked_near_door_keeps_last_direction_before_any_portal_fallback():
    from svhp.activities.hilbert.door_nav import DoorNavigator, frame_scene_thumb

    img = _blank_frame()
    img[:, ::15] = 160
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    ctx = BotContext(_SequenceSource([(img, [("1/12", _box(92, 166), 0.99)])], ocr), ocr=ocr,
                     input_backend=backend, dry_run=True, **_fast_time_kwargs())
    nav = DoorNavigator(approached_door_recently=True, last_target_kind="战斗", last_door_dx=-0.063,
                        room_progress=(1, 12), blind_approach_tries=1, prev_nav_thumb=frame_scene_thumb(img + 3))
    nav.step(ctx, ctx.grab(), door_priority=("战斗",), layout=DEFAULT_LAYOUT)
    assert [a["key"] for a in backend.actions if a["kind"] == "key_down"] == ["S", "A"]


def test_near_door_backstep_remeasures_before_turning():
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    steps = [
        (img, [("首领战斗", _box(601, 49), 0.99)]),
        (img, [("首领战斗", _box(1020, 193), 0.99)]),
    ]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=False,
                     stop_check=lambda: False, **_fast_time_kwargs())
    nav = DoorNavigator(camera_wide=True, pitch_deg=7)
    nav.step(ctx, ctx.grab(), door_priority=("首领战斗",), layout=DEFAULT_LAYOUT)
    assert [(a["kind"], a.get("key")) for a in backend.actions] == [("key_down", "S"), ("key_up", "S")]
    nav.step(ctx, ctx.grab(), door_priority=("首领战斗",), layout=DEFAULT_LAYOUT)
    assert nav.prev_align_turn > 0 and nav.px_per_norm == 4800
    assert all(a["dx"] > 0 for a in backend.actions if a["kind"] == "move_rel")


def test_supply_npc_precedes_visible_battle_exit_only_when_shopping():
    from svhp.activities.hilbert.door_nav import DoorNavigator

    entries = [("补给商店", _box(704, 222), 0.99), ("战斗", _box(1230, 289), 0.99)]
    for watch, target in ((True, "补给商店"), (False, "战斗")):
        ocr = _ScriptedOcr()
        ctx = BotContext(_SequenceSource([(_blank_frame(), entries)], ocr), ocr=ocr,
                         input_backend=DryRunInput(), dry_run=True, **_fast_time_kwargs())
        nav = DoorNavigator()
        nav.step(ctx, ctx.grab(), door_priority=("战斗", "补给商店"),
                 layout=DEFAULT_LAYOUT, watch_shop_interact=watch)
        assert nav.last_target_kind == target


@pytest.mark.parametrize("label,x,confidence,expected", [
    ("选择一扇门进入下一房间补给商店", 217, 0.99, True),
    ("辉煌岁月层披雄商店", 156, 0.82, True),
    ("补给商店", 1688, 0.99, True),
    ("商店", 965, 0.99, False),
    ("商店", 145, 0.50, False),
    ("选择一扇门进入下一房间", 155, 0.99, False),
])
def test_merchant_under_hud_only_used_to_turn(label, x, confidence, expected):
    from svhp.activities.hilbert.vision import find_supply_merchant

    img = _blank_frame()
    ocr = _ScriptedOcr([(label, _box(x, 252), confidence)])
    merchant = find_supply_merchant(img, ocr)
    assert (merchant is not None) == expected
    if merchant:
        assert merchant.center == (x, 252)
        assert not find_interact_prompt(img, ocr)


@pytest.mark.parametrize("label", ["战斗", "精英战斗", "战斗·无尽", "战斗·困难", "首领战斗", "随机事件"])
def test_pre_interact_holds_forward_and_presses_before_prompt(label):
    """先见浮标，两帧后才出现交互栏。所有战斗及事件的首按都发生在下一帧之前。"""
    from svhp.activities.hilbert.door_nav import PreInteractNavigator

    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    event = label == "随机事件"
    action = "开启事件" if event else "开启战斗"
    task = "与目标交互后进行随机事件" if event else "与目标交互后开启战斗"
    waiting = [(task, _box(181, 301), 0.99), (label, _box(945, 267), 0.99)]
    steps = [(img, waiting)] * 3 + [(img, [*waiting, (action, _box(1090, 562), 0.99)]), (img, [])]
    src = _SequenceSource(steps, ocr)
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    nav = PreInteractNavigator()
    nav.step(ctx, ctx.grab(), layout=DEFAULT_LAYOUT)
    assert not nav.seen_beacon and src.idx == 4
    assert [(a["kind"], a.get("key")) for a in backend.actions] == [
        ("key_down", "W"), *[("press", "F")] * 4, ("key_up", "W"),
    ]


@pytest.mark.parametrize("target,task", [
    ("住宿激励", "选择一扇门进入下一房间"),
    ("恢复生命值", "选择一扇门进入下一房间"),
    ("退房离店", "交互后结算本局"),
])
def test_enabled_world_target_prepress_in_runner(target, task):
    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    room = {"住宿激励": 5, "恢复生命值": 4, "退房离店": 12}[target]
    waiting = [("进度", _box(76, 131), 0.99), (f"{room}/12", _box(85, 165), 0.99),
               (task, _box(182, 304), 0.99), (target, _box(925, 302), 0.99)]
    steps = [(img, waiting)] * 3 + [(img, [*waiting, (target, _box(1090, 562), 0.99)]), (img, [])]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend,
                     dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    cfg = HilbertConfig(start_mode="in_game", supply_buy=False, supply_heal=True,
                        incentive_mode="single" if target == "住宿激励" else "skip")
    run_hilbert(ctx, cfg, max_loops=1)
    assert [(a["kind"], a.get("key")) for a in backend.actions] == [
        ("key_down", "W"), *[("press", "F")] * 4, ("key_up", "W"),
    ]


def test_beacon_tracking_keeps_w_down_past_first_step_then_stops():
    """浮标仍在前方时跨过原来的 0.95 秒步长，过后只松一次 W。"""
    from svhp.activities.hilbert.door_nav import PreInteractNavigator

    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    cv2.putText(img, "AB", (930, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.77, (235, 235, 235), 2, cv2.LINE_AA)
    waiting = [("与目标交互后开启战斗", _box(181, 301), 0.99), ("精英战斗", _box(946, 272), 0.99)]
    steps = [(img, waiting)] * 16 + [(img, [("击败全部敌人", _box(181, 301), 0.99)]), (img, [])]
    src = _SequenceSource(steps, ocr)
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    PreInteractNavigator().step(ctx, ctx.grab(), layout=DEFAULT_LAYOUT)
    assert src.idx == 17
    assert [(a["kind"], a.get("key")) for a in backend.actions] == [
        ("key_down", "W"), *[("press", "F")] * 16, ("key_up", "W"),
    ]


def test_prepress_stops_on_task_change_without_visible_prompt():
    from svhp.activities.hilbert.door_nav import PreInteractNavigator

    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    steps = [(img, [("精英战斗", _box(943, 265), 0.99)]), (img, [("击败全部敌人", _box(186, 301), 0.99)])]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend,
                     dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    PreInteractNavigator().step(ctx, ctx.grab(), layout=DEFAULT_LAYOUT)
    assert [(a["kind"], a.get("key")) for a in backend.actions] == [
        ("key_down", "W"), ("press", "F"), ("key_up", "W"),
    ]


def test_ambiguous_checkout_never_prepresses_past_pending_chest():
    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    waiting = [("进度", _box(76, 131), 0.99), ("12/12", _box(85, 165), 0.99),
               ("交互后结算本局", _box(182, 304), 0.99), ("住宿激励", _box(926, 300), 0.99),
               ("退房离店", _box(650, 300), 0.99)]
    steps = [(img, waiting), (img, [*waiting, ("退房离店", _box(1090, 562), 0.99)])]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend,
                     dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", incentive_mode="double"), max_loops=1)
    assert [a.get("key") for a in backend.actions] == ["W", "W"]


def test_supply_heal_fallback_reuses_beacon_scan_and_prefers_merchant():
    from svhp.activities.hilbert.vision import find_supply_merchant

    class CountOcr(_ScriptedOcr):
        calls = 0

        def read(self, image, **kwargs):
            self.calls += 1
            return super().read(image, **kwargs)

    img = _blank_frame()
    ocr = CountOcr([("恢复生命值", _box(820, 322), 0.99)])
    assert find_supply_merchant(img, ocr) is None
    assert find_supply_merchant(img, ocr, heal_fallback=True).label == "恢复生命值"
    ocr.entries.append(("补给商店", _box(1020, 286), 0.96))
    assert find_supply_merchant(img, ocr, heal_fallback=True).label == "补给商店"
    assert ocr.calls == 3


def test_runner_heal_then_approach_merchant_without_another_page_scan():
    """在主流程的一拍内完成回血、看到商人即预按、提示出现时确认，不在开店动画中倒退。"""
    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    hud = [("进度", _box(77, 131), 0.99), ("4/12", _box(82, 165), 0.99),
           ("选择一扇门进入下一房间", _box(182, 304), 0.99)]
    merchant = [*hud, ("补给商店", _box(878, 302), 0.99)]
    steps = [
        (img, [*hud, ("恢复生命值", _box(1080, 560), 0.99)]),
        (img, merchant), (img, merchant), (img, merchant),
        (img, [*merchant, ("购买", _box(1080, 560), 0.99)]),
        (img, hud), (img, [("商店", _box(135, 52), 0.99)]),
    ]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=False,
                     stop_check=lambda: False, **_fast_time_kwargs())
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", supply_buy=True, supply_heal=True), max_loops=1)
    assert [(a["kind"], a.get("key")) for a in backend.actions] == [
        ("press", "F"), ("key_down", "W"), *[("press", "F")] * 4, ("key_up", "W"),
    ]


@pytest.mark.parametrize("sim", [True, False])
def test_supply_exit_and_simulation_never_prepress_f(sim):
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    ctx = BotContext(_SequenceSource([(img, [])], ocr), ocr=ocr, input_backend=backend,
                     dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    DoorNavigator(room_progress=(3, 12))._sprint_toward_door(
        ctx, target_kind="补给商店", init_y_norm=0.35, init_dx_norm=0.0, door_priority=("补给商店",),
        layout=DEFAULT_LAYOUT, watch_shop_interact=sim, watch_heal_interact=True,
        stop_y_norm=0.25 if sim else None,
    )
    assert all(a.get("key") != "F" for a in backend.actions)


def test_disabled_heal_already_visible_prevents_merchant_prepress():
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    entries = [("补给商店", _box(878, 302), 0.99), ("恢复生命值", _box(1080, 560), 0.99)]
    ctx = BotContext(_SequenceSource([(img, entries)], ocr), ocr=ocr, input_backend=backend,
                     dry_run=False, stop_check=lambda: False, **_fast_time_kwargs())
    DoorNavigator().step(ctx, ctx.grab(), door_priority=("补给商店",), layout=DEFAULT_LAYOUT,
                         watch_shop_interact=True, watch_heal_interact=False)
    assert [a.get("key") for a in backend.actions] == ["W", "W"]


def test_close_merchant_on_right_strafes_and_buys_on_first_prompt():
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    steps = [
        (img, [("补给商店", _box(960, 244), 0.99), ("战斗", _box(1440, 243), 0.99)]),
        (img, [("购买", _box(1070, 551), 0.99)]),
        (img, []),
    ]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=False,
                     stop_check=lambda: False, **_fast_time_kwargs())
    result = DoorNavigator().step(ctx, ctx.grab(), door_priority=("战斗", "补给商店"), layout=DEFAULT_LAYOUT,
                                  watch_shop_interact=True)
    assert result == "shop_opened"
    assert [(a["kind"], a.get("key")) for a in backend.actions] == [
        ("key_down", "D"), ("press", "F"), ("press", "F"), ("key_up", "D"),
    ]


@pytest.mark.parametrize("state,keys", [
    ("shop", []), ("transition", []), ("still_near", ["F"]), ("hud_lingers", []),
])
def test_shop_approach_retries_only_after_confirmed_room_and_prompt(state, keys):
    from svhp.activities.hilbert.runner import _after_shop_approach

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    hud = [("选择一扇门进入下一房间", _box(150, 304), 0.99)]
    prompt = ("购买", _box(1080, 552), 0.99)
    shop = [("商店", _box(135, 64), 0.99), ("购买", _box(1663, 988), 0.99)]
    start = {"shop": shop, "transition": [], "still_near": [*hud, prompt], "hud_lingers": hud}[state]
    steps = [(img, start), (img, shop), (img, shop)]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=False,
                     stop_check=lambda: False, **_fast_time_kwargs())
    assert _after_shop_approach(ctx, DEFAULT_LAYOUT) is not None
    assert [a.get("key") for a in backend.actions] == keys


@pytest.mark.parametrize("label,result", [("购买", "shop_opened"), ("恢复生命值", "healed")])
def test_supply_prompt_on_current_frame_precedes_navigation(monkeypatch, label, result):
    """第 10 房当前帧已有 F 时，不能先给出口或商人浮标转向，更不能先走一步。"""
    from svhp.activities.hilbert import door_nav

    def unexpected(*args, **kwargs):
        pytest.fail("当前帧已经有补给提示，不应继续读门牌")

    monkeypatch.setattr(door_nav, "read_nav_labels", unexpected)
    entries = [(label, _box(1080, 564), 0.99), ("战斗", _box(938, 300), 0.99)]
    img = _blank_frame()
    ocr, backend = _ScriptedOcr(), DryRunInput()
    src = _SequenceSource([(img, entries), (img, [])], ocr)
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False,
                     stop_check=lambda: False, **_fast_time_kwargs())
    nav = door_nav.DoorNavigator(room_progress=(10, 12), room_entered_at=-80.0)
    action = nav.step(ctx, ctx.grab(), layout=DEFAULT_LAYOUT, door_priority=("战斗",),
                      watch_shop_interact=True, watch_heal_interact=True)
    assert action == result and src.idx == 1
    assert [(a["kind"], a["key"]) for a in backend.actions] == [("press", "F")]


@pytest.mark.parametrize("buy,heal,expected", [
    (True, True, "购买"), (False, True, "恢复生命值"), (True, False, "购买"), (False, False, None),
])
def test_supply_priority_respects_enabled_options(buy, heal, expected):
    from svhp.activities.hilbert.door_nav import supply_target
    from svhp.activities.hilbert.vision import InteractPromptOption

    options = [InteractPromptOption("恢复生命值", True, 1.0, (1110, 526)),
               InteractPromptOption("购买", False, 0.1, (1080, 602))]
    assert supply_target(options, buy=buy, heal=heal) == expected
    assert supply_target([InteractPromptOption("领取奖励", True, 1.0, (1110, 560))], buy=buy, heal=heal) is None


@pytest.mark.parametrize("label,result", [("购买", "shop_opened"), ("恢复生命值", "healed")])
def test_supply_sprint_consumes_one_frame_before_hud_poll(monkeypatch, label, result):
    from svhp.activities.hilbert import door_nav

    def unexpected(*args, **kwargs):
        pytest.fail("先处理 F，不等下一次任务栏识别")

    monkeypatch.setattr(door_nav, "_read_door_status", unexpected)
    img = _blank_frame()
    ocr, backend = _ScriptedOcr(), DryRunInput()
    src = _SequenceSource([(img, [(label, _box(1080, 564), 0.99)]), (img, [])], ocr)
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False,
                     stop_check=lambda: False, **_fast_time_kwargs())
    action = door_nav.DoorNavigator()._sprint_toward_door(
        ctx, target_kind="补给商店", init_y_norm=0.3, init_dx_norm=0.0,
        door_priority=("补给商店",), layout=DEFAULT_LAYOUT, watch_shop_interact=True, watch_heal_interact=True,
    )
    assert action == result and src.idx == 1
    assert [(a["kind"], a["key"]) for a in backend.actions] == [
        ("key_down", "W"), ("press", "F"), ("press", "F"), ("key_up", "W"),
    ]


@pytest.mark.parametrize("center,key", [((960, 400), "W"), ((450, 218), "A"), ((1020, 218), "D")])
def test_merchant_spams_f_before_first_grab_and_until_step_ends(center, key):
    """全程没有交互提示，仍从移动第一刻开始连按，不把预按算作购买成功。"""
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img, ocr, clock = _blank_frame(), _ScriptedOcr(), _fast_time_kwargs()
    source = _SequenceSource([(img, [])] * 14, ocr)
    pressed = []

    class TimedInput(DryRunInput):
        def press(self, key, *, hold_s=0.05):
            pressed.append((clock["clock_fn"](), source.idx))
            super().press(key, hold_s=hold_s)
            clock["sleep_fn"](hold_s)

    backend = TimedInput()
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **clock)
    frame = ctx.grab()
    assert DoorNavigator().approach_interaction(
        ctx, frame, center, ("购买",), DEFAULT_LAYOUT, press_on_hit=True,
    ) is None
    assert len(pressed) >= (7 if key == "W" else 2)
    assert pressed[0] == (0.0, 1)
    assert [t for t, _ in pressed] == pytest.approx([i * 0.09 for i in range(len(pressed))])
    assert [(a["kind"], a.get("key")) for a in backend.actions] == [
        ("key_down", key), *[("press", "F")] * len(pressed), ("key_up", key),
    ]


@pytest.mark.parametrize("stop", ["店内", "急停", "失焦", "黑帧"])
def test_merchant_prepress_stops_and_releases_direction(stop):
    from svhp.activities.hilbert.door_nav import DoorNavigator
    from svhp.capture import BlackFrameError

    img, ocr, backend = _blank_frame(), _ScriptedOcr(), DryRunInput()
    source = _SequenceSource([(img, [("商店", _box(134, 40), 0.98)] if stop == "店内" else [])] * 3, ocr)
    ctx = BotContext(source, ocr=ocr, input_backend=backend, dry_run=False,
                     stop_check=lambda: stop == "急停" and source.idx > 0,
                     foreground_check=lambda: stop != "失焦" or source.idx == 0, **_fast_time_kwargs())
    if stop == "黑帧":
        def black_frame():
            raise BlackFrameError("过场")
        source.grab = black_frame

    def approach():
        return DoorNavigator()._sprint_toward_door(
            ctx, target_kind="补给商店", init_y_norm=0.4, init_dx_norm=0.0, door_priority=("补给商店",),
            layout=DEFAULT_LAYOUT, watch_shop_interact=True,
        )

    if stop in ("急停", "失焦"):
        with pytest.raises(StopRequested):
            approach()
    else:
        assert approach() == "continued"
    assert [(a["kind"], a.get("key")) for a in backend.actions] == [
        ("key_down", "W"), ("press", "F"), ("key_up", "W"),
    ]


@pytest.mark.parametrize("label", ["购买", "恢复生命值"])
@pytest.mark.parametrize("next_state", ["same", "changed", "gone", "new_page", "stale"])
def test_supply_retry_requires_fresh_frame_and_same_selected_action(label, next_state):
    from svhp.activities.hilbert.runner import _after_shop_approach
    from svhp.activities.hilbert.door_nav import select_and_press_interact

    img = _blank_frame()
    hud = [("选择一扇门进入下一房间", _box(160, 305), 0.99)]
    other = "购买" if label == "恢复生命值" else "恢复生命值"
    prompt = (label, _box(1080, 564), 0.99)
    after = {
        "same": [*hud, prompt],
        "changed": [*hud, (other, _box(1080, 564), 0.99)],
        "gone": [],
        "new_page": [prompt],
        "stale": [*hud, prompt],
    }[next_state]
    ocr, backend = _ScriptedOcr(), DryRunInput()
    src = _SequenceSource([(img, [*hud, prompt]), (img, after), (img, after)], ocr)
    clock = _fast_time_kwargs()
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False, stop_check=lambda: False, **clock)
    assert select_and_press_interact(ctx, label, DEFAULT_LAYOUT)
    if next_state == "stale":
        old = ctx.last_frame
        src.grab = lambda: CapturedFrame(img, img, old.transform, "wgc", timestamp=old.timestamp)
    _after_shop_approach(ctx, DEFAULT_LAYOUT, label)
    assert [a.get("key") for a in backend.actions] == ["F"] * (2 if next_state == "same" else 1)
    assert clock["clock_fn"]() < 0.3


@pytest.mark.parametrize("transition", ["event", "heal"])
def test_new_room_drops_previous_door_timeout(monkeypatch, transition):
    """第 3 房事件与第 10 房回血都会提前更新房号，新房不能沿用上一房的 75 秒计时。"""
    from svhp.activities.hilbert import runner

    img = _blank_frame()
    ocr, backend = _ScriptedOcr(), DryRunInput()
    clock = _fast_time_kwargs()
    door = "选择一扇门进入下一房间"

    def page(n, task):
        return img, [("进度", _box(77, 131), 0.99), (f"{n}/12", _box(82, 165), 0.99),
                     (task, _box(182, 304), 0.99)]

    if transition == "event":
        frames = [page(2, door), page(3, "与目标交互后进行随机事件"), page(3, door)]
    else:
        frames = [page(9, door), page(10, door), page(10, door)]
    ctx = BotContext(_SequenceSource(frames, ocr), ocr=ocr, input_backend=backend,
                     dry_run=transition == "event", stop_check=lambda: False, **clock)
    seen = []

    def observe(nav, ctx, frame, **kwargs):
        seen.append((nav.room_progress[0], nav.room_entered_at))
        nav.room_entered_at = ctx._clock()
        clock["sleep_fn"](76.0)
        if transition == "heal" and len(seen) == 1:
            return "healed"
        return "entered"

    monkeypatch.setattr(runner.DoorNavigator, "step", observe)
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", supply_buy=False), max_loops=3 if transition == "event" else 2)
    assert seen == ([(2, None), (3, None)] if transition == "event" else [(9, None), (10, None)])


def test_after_shopping_unlock_npc_and_aim_at_exit():
    from svhp.activities.hilbert.door_nav import DoorNavigator

    img = _blank_frame()
    ocr = _ScriptedOcr()
    backend = DryRunInput()
    entries = [("补给商店", _box(704, 222), 0.99), ("战斗", _box(1230, 289), 0.99)]
    ctx = BotContext(
        _SequenceSource([(img, entries)], ocr), ocr=ocr,
        input_backend=backend, dry_run=True, **_fast_time_kwargs(),
    )
    nav = DoorNavigator(approached_door_recently=True, last_target_kind="补给商店", unstuck_used_in_room=1)
    nav.step(
        ctx, ctx.grab(), door_priority=("补给商店", "战斗"), layout=DEFAULT_LAYOUT, ignore_supply_shop=True,
    )
    assert nav.last_target_kind == "战斗" and nav.unstuck_used_in_room == 1
    assert backend.actions and all(a["kind"] == "move_rel" and a["dx"] > 0 for a in backend.actions)


def test_checkout_back_of_blue_portal_triggers_bypass_then_unstuck_and_exits():
    """回归：12/12 终局走到蓝门背面（无退房浮标、仅有蓝门色块与门顶钩索提示）时，
    应先执行分级物理绕门（右绕/左绕/大退并冷却蓝门盲吸），穷尽后自动 ESC→脱离卡死复位并成功退房。"""
    blue_img = _blank_frame()
    # 在画面正中绘制 12/12 发光蓝门矩形（BGR: 高 B/G）
    blue_img[300:640, 860:1040] = (235, 175, 45)
    plain_img = _blank_frame()

    hud = [
        ("进度", _box(77, 131), 0.99),
        ("12/12", _box(93, 167), 0.99),
        ("交互后结算本局", _box(150, 306), 0.99),
    ]
    back_of_door = [*hud, ("钩索", _box(940, 220), 0.95)]
    pause_menu = [
        ("暂停中", _box(160, 80), 0.99),
        ("继续", _box(190, 860), 0.99),
        ("退出战斗", _box(190, 985), 0.99),
        ("脱离卡死", _box(1786, 986), 0.99),
    ]
    front_prompt = [*hud, ("退房离店", _box(1060, 560), 0.99)]

    state = {"phase": "back"}

    class _DynamicCheckoutSource:
        def __init__(self, ocr_ref: _ScriptedOcr) -> None:
            self._ocr = ocr_ref
            self.frames = 0

        def grab(self) -> CapturedFrame:
            self.frames += 1
            if state["phase"] == "back":
                img, lines = blue_img, back_of_door
            elif state["phase"] == "pause":
                img, lines = plain_img, pause_menu
            else:
                img, lines = plain_img, front_prompt
            self._ocr.entries = lines
            return CapturedFrame(
                image=img,
                client_image=img,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    class _ReactorInput(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key == "ESC" and state["phase"] == "back":
                state["phase"] = "pause"

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["phase"] == "pause" and x >= 1600 and y >= 900:
                state["phase"] = "front"

    ocr = _ScriptedOcr()
    backend = _ReactorInput()
    ctx = BotContext(
        _DynamicCheckoutSource(ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=True,
        stop_check=lambda: False,
        **_fast_time_kwargs(),
    )
    run_hilbert(
        ctx,
        HilbertConfig(start_mode="in_game", incentive_mode="skip", auto_claim_rewards=False),
        max_loops=25,
    )

    held_keys = [a["key"] for a in backend.actions if a["kind"] == "key_down"]
    pressed_keys = [a["key"] for a in backend.actions if a["kind"] == "press"]
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]

    # 1) 分级物理绕门：依次执行过右绕 (S+D) 与左绕 (S+A)
    assert "S" in held_keys and "D" in held_keys and "A" in held_keys
    # 2) 穷尽 3 轮绕门后主动按 ESC 并点击「脱离卡死」复位
    assert "ESC" in pressed_keys
    assert any(x >= 1600 and y >= 900 for x, y in clicks)
    # 3) 复位到达门正面后按 F 退房（此前绝未在门背面误按 F 触发钩索）
    assert "F" in pressed_keys
    assert pressed_keys.index("ESC") < pressed_keys.index("F")


def test_checkout_timeout_triggers_pause_unstuck_escape():
    """回归：12/12 终局大厅累计超过 45s 仍未触发退房时，自动触发 ESC→脱离卡死复位。"""
    img = _blank_frame()
    hud = [
        ("进度", _box(77, 131), 0.99),
        ("12/12", _box(93, 167), 0.99),
        ("交互后结算本局", _box(150, 306), 0.99),
    ]
    pause_menu = [
        ("暂停中", _box(160, 80), 0.99),
        ("继续", _box(190, 860), 0.99),
        ("脱离卡死", _box(1786, 986), 0.99),
    ]
    front_prompt = [*hud, ("退房离店", _box(1060, 560), 0.99)]

    t_box = [0.0]

    def _clock() -> float:
        t_box[0] += 8.0
        return t_box[0]

    state = {"phase": "lost"}

    class _Src:
        def __init__(self, ocr_ref: _ScriptedOcr) -> None:
            self._ocr = ocr_ref

        def grab(self) -> CapturedFrame:
            lines = hud if state["phase"] == "lost" else (pause_menu if state["phase"] == "pause" else front_prompt)
            self._ocr.entries = lines
            return CapturedFrame(
                image=img,
                client_image=img,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    class _Inp(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key == "ESC" and state["phase"] == "lost":
                state["phase"] = "pause"

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["phase"] == "pause" and x >= 1600 and y >= 900:
                state["phase"] = "front"

    ocr = _ScriptedOcr()
    backend = _Inp()
    ctx = BotContext(
        _Src(ocr),
        ocr=ocr,
        input_backend=backend,
        dry_run=True,
        stop_check=lambda: False,
        sleep_fn=lambda _s: None,
        clock_fn=_clock,
    )
    run_hilbert(
        ctx,
        HilbertConfig(start_mode="in_game", incentive_mode="skip", auto_claim_rewards=False),
        max_loops=12,
    )
    pressed = [a["key"] for a in backend.actions if a["kind"] == "press"]
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert "ESC" in pressed
    assert any(x >= 1600 and y >= 900 for x, y in clicks)
    assert "F" in pressed
    assert pressed.index("ESC") < pressed.index("F")
