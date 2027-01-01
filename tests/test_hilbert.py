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
    assert "选卡 1 次" in summary
    assert "商店购入 1 件" in summary
    key_downs = [a.get("key") for a in backend.actions if a["kind"] == "key_down"]
    assert "A" in key_downs
    assert "W" in key_downs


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
        _SequenceSource([(img_giant, hud_door), (img, [("补充精力", _box(960, 480), 0.99)])], ocr),
        ocr=ocr,
        input_backend=backend_p,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx_p, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=4)
    kd_p = [a.get("key") for a in backend_p.actions if a["kind"] == "key_down"]
    assert kd_p[:3] == ["S", "D", "W"]

    # 4b) 屏幕左边缘半入镜金门（图 2 场景：金门贴左缘 x=0.06..0.26）-> 自动向左转视角 (dx < 0) 把门转正！
    img_left_edge = np.full((1080, 1920, 3), (20, 20, 24), dtype=np.uint8)
    cv2.rectangle(img_left_edge, (120, 620), (500, 920), (60, 165, 210), -1)  # 左下金雾门槛
    cv2.rectangle(img_left_edge, (40, 80), (360, 220), (50, 145, 190), -1)    # 左上金门弧光
    p_left = detect_near_golden_portal(img_left_edge)
    assert p_left is not None and p_left.edge_side == "left"

    backend_l = DryRunInput()
    ctx_l = BotContext(
        _SequenceSource([(img_left_edge, hud_door), (img, [("补充精力", _box(960, 480), 0.99)])], ocr),
        ocr=ocr,
        input_backend=backend_l,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    run_hilbert(ctx_l, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=4)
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

    # 2) 导航动作序列：大偏斜先右转视角 -> 中偏斜组合键 W+D 斜跑 -> 对正后纯 W 直行
    nav_seq = [(a["kind"], a.get("key") or a.get("dx")) for a in backend.actions if a["kind"] in ("move_rel", "key_down", "key_up")]
    assert nav_seq[0][0] == "move_rel" and nav_seq[0][1] > 0
    # 校验组合键 W+D 按下并逆序释放 D -> W
    kd_pairs = [(a["kind"], a["key"]) for a in backend.actions if a["kind"] in ("key_down", "key_up")]
    assert ("key_down", "W") in kd_pairs and ("key_down", "D") in kd_pairs
    w_idx = kd_pairs.index(("key_down", "W"))
    assert kd_pairs[w_idx:w_idx + 4] == [("key_down", "W"), ("key_down", "D"), ("key_up", "D"), ("key_up", "W")]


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
    # 8 帧持续看不到门：第 1 帧先微左看(dx<0)，第 2..7 帧右转环视，第 8 帧触发挥换位探索(S 后退)，全程零 ESC！
    steps = [(img, hud_2) for _ in range(8)] + [(img, [("补充精力", _box(960, 480), 0.99)])]
    ctx = BotContext(_SequenceSource(steps, ocr), ocr=ocr, input_backend=backend, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=12)

    presses = [a.get("key") for a in backend.actions if a["kind"] == "press"]
    moves = [a["dx"] for a in backend.actions if a["kind"] == "move_rel"]
    key_downs = [a["key"] for a in backend.actions if a["kind"] == "key_down"]
    # 第 1 步必先向左微看 (dx < 0)，随后向右扫，扫完一圈后通过 S 换位探索，期间零 ESC 脱离卡死！
    assert moves[0] < 0
    assert any(dx > 0 for dx in moves[1:])
    assert "S" in key_downs
    assert presses.count("ESC") == 1  # 仅末尾终止帧 refill_blocked 的 1 次 ESC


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
        (img, [*hud_door, ("战斗", _box(845, 238), 0.99)]),   # 对正 0.44 -> 按 W 前进并置位 approached_door_recently
        (img, hud_door),                                       # 门牌升出屏幕顶 -> 临门接力直穿 W，绝不原地水平乱扫！
        (img, [("补充精力", _box(960, 480), 0.99)]),
    ]
    ctx1 = BotContext(_SequenceSource(steps_low, ocr), ocr=ocr, input_backend=backend1, dry_run=True, **_fast_time_kwargs())
    run_hilbert(ctx1, HilbertConfig(start_mode="in_game", play_mode="full_run"), max_loops=8)
    nav_actions = [(a["kind"], a.get("key") or a.get("dx")) for a in backend1.actions if a["kind"] in ("move_rel", "key_down")]
    assert nav_actions == [("key_down", "D"), ("key_down", "W"), ("key_down", "W")]
    assert not any(k == "move_rel" for k, _ in nav_actions)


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
        (img, [*hud_event, ("随机事件", _box(700, 295), 0.99)]),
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
    stuck_event = [*hud_event, ("随机事件", _box(700, 295), 0.99)]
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

    # 1) 第 1 帧模拟图一：补给商店在左上方 (584, 119 -> x=0.304, y=0.110)，镜头斜对着右墙 -> 必先 S 微退 + 左转视角 (dx < 0)
    #    第 2 帧模拟图二：门牌丢失 -> DoorMemory 已记住门在左前方，直接 S 微退 + 左转一键回看，绝不向右转圈！
    backend1 = DryRunInput()
    steps = [
        (img, [*hud_3, ("补给商店", _box(584, 119), 0.99)]),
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

    # 3) 选卡确认防吞击：连续 3 帧停留在「礼宾卡选择」-> 第 1 帧正常选卡确认，第 2~3 帧补点确认 + 按 F，不虚增 cards_picked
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
    assert presses_card.count("F") == 2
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
