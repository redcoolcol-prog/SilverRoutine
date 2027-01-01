"""自动送礼模块单元测试（纯离线仿真 + DryRunInput，绝不发送真实键鼠输入）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import svhp.tasks  # noqa: F401
from svhp.capture import CapturedFrame, FrameSource, ImageFileSource
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, get_task, list_tasks
from svhp.gui.prefs import LauncherPrefs, load_launcher_prefs, save_launcher_prefs
from svhp.input import DryRunInput
from svhp.pipeline import format_item_summary, normalize_item_params, PipelineItem
from svhp.tasks.daily import DAILY_STEPS
from svhp.tasks.gift import (
    ROI_COMPANION_GIFT_BTN,
    ROI_COMPANION_HEADER,
    ROI_COMPANION_PROGRESS,
    ROI_DIALOG_CONFIRM,
    ROI_DIALOG_PROMPT,
    ROI_GIFT_ACTIONS,
    ROI_GIFT_DETAIL,
    ROI_GIFT_PREVIEW,
    ROI_GIFT_TARGET_NAME,
    ROI_GIFT_TITLE,
    ROI_INTERACT_PANEL,
    ROI_RECEIVED_HINT,
    ROI_RECEIVED_TITLE,
    ROI_TALK_MENU,
    ROI_TOP_BANNER,
    ROI_WORLD_OPTIONS,
    detect_gift_cards,
    is_occupied_banner,
    is_option_row_highlighted,
    run_gift,
)
from svhp.tasks.gift_data import (
    GiftConfig,
    canonical_companion_name,
    compute_person_need,
    format_gift_config_summary,
    names_match,
    normalize_gift_config,
    parse_name_list,
)
from svhp.tasks.nav import ROI_HUD_KEYS, ROI_MENU_LEFT, ROI_MENU_REP, ROI_MENU_RIGHT, ROI_MENU_UNSTUCK
from svhp.vision import OcrBox


def _box(text: str, cx: int, cy: int, conf: float = 0.99) -> OcrBox:
    return OcrBox(
        text=text,
        confidence=conf,
        box=((cx - 24, cy - 12), (cx + 24, cy - 12), (cx + 24, cy + 12), (cx - 24, cy + 12)),
    )


def _paint_gold_highlight(img: np.ndarray, cy: int) -> None:
    """在指定交互行上下各画一条暖金色高亮线（BGR）。"""
    img[cy - 28:cy - 25, 1005:1290] = (40, 185, 225)
    img[cy + 25:cy + 28, 1005:1290] = (40, 185, 225)


def _paint_gift_card(
    img: np.ndarray,
    idx: int,
    *,
    usable: bool = True,
    liked: bool = False,
    selected: bool = False,
    bar_y: int = 962,
) -> None:
    """在标准 1920×1080 画布左下绘制合成礼物卡片特征（品质亮条、粉红爱心、选中白框/减号）。"""
    cx = 112 + idx * 96
    x0, x1 = cx - 40, cx + 40
    y_top = bar_y - 80
    # 卡片底色
    img[y_top:bar_y, x0:x1] = (45, 45, 50)
    # 底部品质亮条（金色 vs 灰暗禁用）
    if usable:
        img[bar_y - 2:bar_y + 3, x0 + 6:x1 - 6] = (90, 195, 235)
    else:
        img[bar_y - 2:bar_y + 3, x0 + 6:x1 - 6] = (45, 68, 72)
    # 左上红粉爱心
    if liked:
        img[y_top + 6:y_top + 22, x0 + 10:x0 + 28] = (115, 110, 240)
    # 选中态边框与右上角白色圆底减号
    if selected:
        img[y_top + 10:bar_y - 10, x0 - 1:x0 + 2] = (235, 235, 235)
        img[y_top:y_top + 18, x1 - 22:x1 - 4] = (240, 240, 240)


# ======================================================================
# 1. 纯数据规则与配置测试
# ======================================================================

def test_gift_data_name_and_config_normalization():
    assert canonical_companion_name("阿芙") == "阿芙"
    assert canonical_companion_name("馨西亚二世") == "馨西亚二世"
    assert canonical_companion_name("【厄什栗】") == "厄什栗"
    assert canonical_companion_name("新角色甲") == "新角色甲"
    assert names_match("馨西亚二世", "馨西亚二世")
    assert names_match("馨西亚二世", "馨西亚二")
    assert not names_match("阿芙", "考狄莱")

    parsed = parse_name_list("阿芙、厄什栗, 考狄莱 阿芙")
    assert parsed == ("阿芙", "厄什栗", "考狄莱")

    cfg = normalize_gift_config({
        "max_people": 99,
        "each_count": 0,
        "allow_normal_gift": False,
        "target_names": "阿芙, 馨西亚二世",
        "skip_names": ["考狄莱"],
    })
    assert cfg.max_people == 4
    assert cfg.each_count == 1
    assert cfg.allow_normal_gift is False
    assert cfg.target_names == ("阿芙", "馨西亚二世")
    assert cfg.skip_names == ("考狄莱",)
    assert "仅送喜欢/专属" in format_gift_config_summary(cfg)


def test_compute_person_need_handles_bonus_and_manual_gifts():
    # 正常满额：3/3 (+0), 全局 12 -> 3
    assert compute_person_need(3, 3, 0, 12) == 3
    # 今天已经手动送过 1 件（剩 2/3），目标每人 2 件 -> 还需 1 件
    assert compute_person_need(2, 2, 0, 12) == 1
    # 今天已经手动送过 2 件（剩 1/3），目标每人 2 件 -> 已达标 0 件
    assert compute_person_need(2, 1, 0, 12) == 0
    # 触发「兴致很高」额外 +1 次：显示 2/3 (+1)，全局 10 -> 目标满额时把 2 次都送完
    assert compute_person_need(3, 2, 1, 10) == 2
    # 受全局今日剩余限制
    assert compute_person_need(3, 3, 0, 2) == 2
    assert compute_person_need(3, 3, 0, 0) == 0


def test_gift_registered_in_tasks_and_daily_before_todo():
    ids = [t.id for t in list_tasks()]
    assert "gift" in ids
    step_ids = [s.id for s in DAILY_STEPS]
    assert "gift" in step_ids
    assert step_ids.index("gift") < step_ids.index("todo")


def test_gift_prefs_and_pipeline_params(tmp_path: Path):
    prefs_file = tmp_path / "launcher_prefs.json"
    cfg = GiftConfig(max_people=2, each_count=2, allow_normal_gift=False, target_names=("阿芙", "厄什栗"))
    save_launcher_prefs(LauncherPrefs(selected_steps=["stamina", "gift", "todo"], gift=cfg), prefs_file)
    loaded = load_launcher_prefs([s.id for s in DAILY_STEPS], prefs_file)
    assert loaded.gift == cfg

    norm = normalize_item_params("gift", {"mode": "custom", "max_people": 3, "each_count": 2, "allow_normal_gift": False})
    assert norm["mode"] == "custom" and norm["max_people"] == 3 and norm["allow_normal_gift"] is False
    item = PipelineItem(uid="it_gift", task_id="gift", params=norm)
    assert "仅送喜欢/专属" in format_item_summary(item)


# ======================================================================
# 2. 像素特征检测（卡片与选项高亮）与离线演练
# ======================================================================

def test_synthetic_card_and_option_highlight_detection():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _paint_gift_card(img, 0, usable=True, liked=True, selected=True)
    _paint_gift_card(img, 1, usable=True, liked=False, selected=False)
    _paint_gift_card(img, 2, usable=False, liked=False, selected=False)

    cards = detect_gift_cards(img)
    assert len(cards) == 3
    assert cards[0].usable and cards[0].liked and cards[0].selected
    assert cards[1].usable and (not cards[1].liked) and (not cards[1].selected)
    assert not cards[2].usable

    _paint_gold_highlight(img, 624)
    assert is_option_row_highlighted(img, 624)
    assert not is_option_row_highlighted(img, 546)
    assert is_occupied_banner("阿芙已被任务占用，请取消任务追踪后再试", "阿芙")
    assert not is_occupied_banner("阿芙已被任务占用，请取消任务追踪后再试", "考狄莱")


def test_gift_dry_run_never_sends_real_input():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class CompanionOcr:
        def read(self, image, *, roi=None, use_cache=None):
            if roi == ROI_COMPANION_GIFT_BTN:
                return [_box("赠礼", 828, 254)]
            if roi == ROI_COMPANION_HEADER:
                return [_box("侧写", 130, 52), _box("阿芙", 136, 82)]
            if roi == ROI_COMPANION_PROGRESS:
                return [_box("(682/1200)", 685, 458)]
            return []

    dry = DryRunInput()
    ctx = BotContext(ImageFileSource(img), ocr=CompanionOcr(), input_backend=dry, dry_run=True)
    msg = get_task("gift").fn(ctx)
    assert "[演练]" in msg and "阿芙" in msg
    assert dry.actions == []


# ======================================================================
# 3. 完整离线状态机仿真测试（全流程 + 仅送喜欢/专属撤回普通礼）
# ======================================================================

class _GiftWorldSim:
    """模拟游戏内从大世界 → 同谋 → 传送 → 交互/对话 → 送礼 → 结算的完整状态机。"""

    def __init__(
        self,
        companions: list[dict],
        *,
        total_left: int = 12,
        start_state: str = "hud",
    ) -> None:
        self.companions = companions
        self.comp_idx = 0
        self.state = start_state  # hud | menu | companion | dialog | world | interact | talk | gift | received
        self.total_left = total_left
        self.banner = ""
        self.dialogue_selected = False
        self.force_interact_once = False
        self.current_gift_cards: list[dict] = []
        self.selected_counts: list[int] = []
        self.preview_bonus = 0
        self.last_detail = ""
        self.give_history: list[tuple[str, int, int]] = []  # (name, count, bonus)

    @property
    def cur(self) -> dict:
        return self.companions[self.comp_idx]

    def build_frame(self) -> np.ndarray:
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        if self.state == "world":
            _paint_gold_highlight(img, 624 if self.dialogue_selected else 546)
        elif self.state == "gift":
            for i, card in enumerate(self.current_gift_cards):
                _paint_gift_card(
                    img,
                    i,
                    usable=card["usable"],
                    liked=card["liked"],
                    selected=self.selected_counts[i] > 0,
                )
        return img


class _SimSource(FrameSource):
    kind = "sim"

    def __init__(self, sim: _GiftWorldSim) -> None:
        self.sim = sim

    def grab(self) -> CapturedFrame:
        img = self.sim.build_frame()
        return CapturedFrame(image=img, client_image=img, transform=CanvasTransform((0, 0), (1920, 1080)), source="sim")

    def close(self) -> None:
        return None


class _SimOcr:
    def __init__(self, sim: _GiftWorldSim) -> None:
        self.sim = sim

    def read(self, image, *, roi=None, use_cache=None):
        s = self.sim
        # 局部放大后的送礼次数区（roi=None 且尺寸为 2x ROI_GIFT_COUNTS）
        if roi is None and s.state == "gift":
            left = s.cur["left"]
            bonus = s.cur.get("bonus_left", 0)
            return [_box(f"{left}/3 (+{bonus}) 今日可赠送：{s.total_left}", 100, 50)]

        if s.state == "hud" and roi == ROI_HUD_KEYS:
            return [_box("冲刺", 1800, 960), _box("缓行", 1800, 1000)]

        if s.state == "menu":
            if roi == ROI_MENU_REP:
                return [_box("声望", 960, 220)]
            if roi == ROI_MENU_UNSTUCK:
                return [_box("脱离卡死", 1560, 660)]
            if roi == ROI_MENU_LEFT:
                return [_box("待办事项", 520, 480)]
            if roi == ROI_MENU_RIGHT:
                return [_box("同谋", 1130, 560)]

        if s.state in ("companion", "dialog"):
            if roi == ROI_TOP_BANNER and s.banner:
                return [_box(s.banner, 960, 160)]
            if s.state == "companion":
                if roi == ROI_COMPANION_GIFT_BTN:
                    return [_box("赠礼", 828, 254)]
                if roi == ROI_COMPANION_HEADER:
                    return [_box("侧写", 130, 52), _box(s.cur["name"], 145, 82)]
                if roi == ROI_COMPANION_PROGRESS and s.cur.get("has_progress", True):
                    return [_box("(300/800)", 685, 458)]
            if s.state == "dialog":
                if roi == ROI_DIALOG_PROMPT:
                    return [_box(f"是否返回事务所，向{s.cur['name']}赠送礼物?", 960, 540)]
                if roi == ROI_DIALOG_CONFIRM:
                    return [_box("确认", 1134, 664)]

        if s.state == "world":
            if roi == ROI_HUD_KEYS:
                return [_box("冲刺", 1800, 960), _box("缓行", 1800, 1000)]
            if roi == ROI_WORLD_OPTIONS and not s.cur.get("missing_npc", False):
                return [_box("互动", 1084, 546), _box("对话", 1084, 624)]

        if s.state == "interact":
            if roi == ROI_INTERACT_PANEL:
                return [_box("同行", 1400, 320), _box("牵手", 1600, 320)]

        if s.state == "talk":
            if roi == ROI_TALK_MENU:
                return [_box("赠送礼物", 1496, 582), _box("离开", 1476, 738)]

        if s.state == "gift":
            if roi == ROI_GIFT_TITLE:
                return [_box("赠送礼物", 160, 68)]
            if roi == ROI_GIFT_TARGET_NAME:
                return [_box(s.cur["name"], 1560, 240)]
            if roi == ROI_GIFT_PREVIEW:
                txt = f"+{s.preview_bonus} 300/800" if s.preview_bonus > 0 else "300/800"
                return [_box(txt, 1740, 300)]
            if roi == ROI_GIFT_DETAIL and s.last_detail:
                return [_box(s.last_detail, 300, 700)]
            if roi == ROI_GIFT_ACTIONS:
                if sum(s.selected_counts) > 0:
                    return [_box("清空选择", 1490, 1024), _box("赠送", 1752, 1024)]
                return [_box("请选择要赠送的礼物", 1760, 1028)]
            if roi == ROI_TOP_BANNER and s.banner:
                return [_box(s.banner, 960, 160)]

        if s.state == "received":
            if roi == ROI_RECEIVED_TITLE:
                return [_box("已获得", 960, 230)]
            if roi == ROI_RECEIVED_HINT:
                return [_box("点击空白区域关闭", 960, 990)]

        return []


class _SimInput(DryRunInput):
    def __init__(self, sim: _GiftWorldSim) -> None:
        super().__init__()
        self.sim = sim

    def press(self, key: str, *, hold_s: float = 0.05) -> None:
        super().press(key, hold_s=hold_s)
        k = key.upper()
        s = self.sim
        if k == "ESC":
            if s.state in ("hud", "world"):
                s.state = "menu"
            elif s.state in ("menu", "companion", "gift", "talk"):
                s.state = "hud"
            elif s.state == "interact":
                s.state = "world"
        elif k == "E" and s.state == "companion":
            s.comp_idx = (s.comp_idx + 1) % len(s.companions)
            s.banner = ""
        elif k == "F" and s.state == "world":
            if s.force_interact_once:
                s.force_interact_once = False
                s.state = "interact"
                s.dialogue_selected = False
            elif s.dialogue_selected:
                s.state = "talk"

    def scroll(self, x: int, y: int, clicks: int) -> None:
        super().scroll(x, y, clicks)
        if self.sim.state == "world" and clicks < 0:
            self.sim.dialogue_selected = True

    def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
        super().click(x, y, button=button, hold_s=hold_s)
        s = self.sim
        if s.state == "menu" and 1050 <= x <= 1220 and 500 <= y <= 620:
            s.state = "companion"
            s.banner = ""
        elif s.state == "companion" and 760 <= x <= 900 and 200 <= y <= 320:
            if s.cur.get("occupied", False):
                s.banner = f"{s.cur['name']}已被任务占用，请取消任务追踪后再试"
            else:
                s.state = "dialog"
                s.banner = ""
        elif s.state == "dialog" and 1050 <= x <= 1250 and 600 <= y <= 720:
            s.state = "world"
            s.dialogue_selected = False
        elif s.state == "talk" and 1400 <= x <= 1620 and 530 <= y <= 660:
            s.state = "gift"
            s.current_gift_cards = [dict(c) for c in s.cur["cards"]]
            s.selected_counts = [0] * len(s.current_gift_cards)
            s.preview_bonus = 0
            s.last_detail = ""
            s.banner = ""
        elif s.state == "gift":
            # 清空选择
            if 1420 <= x <= 1560 and 980 <= y <= 1060:
                s.selected_counts = [0] * len(s.current_gift_cards)
                s.preview_bonus = 0
                s.last_detail = ""
                return
            # 赠送
            if 1680 <= x <= 1850 and 980 <= y <= 1060 and sum(s.selected_counts) > 0:
                sent = sum(s.selected_counts)
                s.cur["left"] = max(0, s.cur["left"] - sent)
                s.total_left = max(0, s.total_left - sent)
                s.give_history.append((s.cur["name"], sent, s.preview_bonus))
                s.selected_counts = [0] * len(s.current_gift_cards)
                s.preview_bonus = 0
                if s.cur.get("trigger_received", False):
                    s.cur["trigger_received"] = False
                    s.state = "received"
                return
            # 卡片右上减号 / 卡片主体点击
            for i, card in enumerate(s.current_gift_cards):
                cx = 112 + i * 96
                if cx + 15 <= x <= cx + 45 and 875 <= y <= 910 and s.selected_counts[i] > 0:
                    s.selected_counts[i] -= 1
                    s.preview_bonus = max(0, s.preview_bonus - card["value"])
                    return
                if cx - 40 <= x <= cx + 40 and 880 <= y <= 965 and card["usable"]:
                    if sum(s.selected_counts) >= s.cur["left"]:
                        s.banner = f"{s.cur['name']}今日收不下更多的礼物了"
                        return
                    if s.selected_counts[i] < card["stock"]:
                        s.selected_counts[i] += 1
                        s.preview_bonus += card["value"]
                        s.last_detail = card.get("detail", "普通礼物")
                    return
        elif s.state == "received" and y >= 900:
            s.state = "gift"


def test_gift_live_flow_skips_max_occupied_handles_interact_and_received():
    sim = _GiftWorldSim(
        [
            {"name": "阿芙", "has_progress": False, "left": 3, "cards": []},  # 满级跳过
            {"name": "考狄莱", "occupied": True, "left": 3, "cards": []},     # 任务占用跳过
            {
                "name": "馨西亚二世",
                "left": 3,
                "trigger_received": True,
                "cards": [
                    {"usable": True, "liked": False, "stock": 1, "value": 1000, "detail": "特别顾问聘请书 对馨西亚有特别的意义"},
                    {"usable": True, "liked": False, "stock": 5, "value": 200, "detail": "永生花束 可作为礼物赠送"},
                ],
            },
            {
                "name": "厄什栗",
                "left": 3,
                "cards": [
                    {"usable": True, "liked": True, "stock": 3, "value": 400, "detail": "永生花束 可作为礼物赠送"},
                ],
            },
        ],
        total_left=6,
    )
    sim.force_interact_once = True  # 模拟首次误入互动面板自动 Esc 退回重选

    t = [0.0]

    def fake_sleep(sec: float) -> None:
        t[0] += max(0.05, sec)

    ctx = BotContext(
        _SimSource(sim),
        ocr=_SimOcr(sim),
        input_backend=_SimInput(sim),
        dry_run=False,
        sleep_fn=fake_sleep,
        clock_fn=lambda: t[0],
    )
    summary = run_gift(ctx, gift_config=GiftConfig(max_people=2, each_count=3, allow_normal_gift=True))
    assert "[实机] 自动送礼完成" in summary
    assert sim.give_history == [("馨西亚二世", 3, 1400), ("厄什栗", 3, 1200)]
    assert sim.total_left == 0
    assert sim.state == "hud"
    assert "阿芙默契已满级跳过" in summary
    assert "考狄莱正被任务占用" in summary


def test_gift_only_liked_or_exclusive_reverts_normal_gift():
    sim = _GiftWorldSim(
        [
            {
                "name": "馨西亚二世",
                "left": 3,
                "cards": [
                    {"usable": True, "liked": False, "stock": 1, "value": 1000, "detail": "特别顾问聘请书 对馨西亚有特别的意义"},
                    {"usable": True, "liked": False, "stock": 5, "value": 200, "detail": "永生花束 可作为礼物赠送"},
                ],
            },
        ],
        total_left=12,
    )
    t = [0.0]

    def fake_sleep(sec: float) -> None:
        t[0] += max(0.05, sec)

    ctx = BotContext(
        _SimSource(sim),
        ocr=_SimOcr(sim),
        input_backend=_SimInput(sim),
        dry_run=False,
        sleep_fn=fake_sleep,
        clock_fn=lambda: t[0],
    )
    summary = run_gift(
        ctx,
        gift_config=GiftConfig(max_people=1, each_count=3, allow_normal_gift=False),
    )
    # 专属礼（+1000）应保留并送出 1 件，普通永生花束（+200）被试探识别后自动撤回不送出
    assert sim.give_history == [("馨西亚二世", 1, 1000)]
    assert sim.total_left == 11
    assert "馨西亚二世 1 件" in summary


def test_gift_stops_after_two_consecutive_missing_npcs():
    sim = _GiftWorldSim(
        [
            {"name": "阿芙", "left": 3, "missing_npc": True, "cards": []},
            {"name": "考狄莱", "left": 3, "missing_npc": True, "cards": []},
        ],
        total_left=12,
    )
    t = [0.0]

    def fake_sleep(sec: float) -> None:
        t[0] += max(0.5, sec)

    ctx = BotContext(
        _SimSource(sim),
        ocr=_SimOcr(sim),
        input_backend=_SimInput(sim),
        dry_run=False,
        sleep_fn=fake_sleep,
        clock_fn=lambda: t[0],
    )
    with pytest.raises(RuntimeError, match="连续 2 位角色未能进入送礼对话"):
        run_gift(ctx, gift_config=GiftConfig(max_people=2))


# ======================================================================
# 4. 自动买礼预算规划与内幕交换安全购买测试
# ======================================================================

def test_gift_budget_and_purchase_planner():
    from svhp.tasks.gift_data import ShopGiftItem, compute_coin_budget, plan_gift_purchases

    assert compute_coin_budget(911722, reserve=100000, limit=30000, spent=0) == 30000
    assert compute_coin_budget(115000, reserve=100000, limit=30000, spent=0) == 15000
    assert compute_coin_budget(911722, reserve=100000, limit=30000, spent=20000) == 10000
    assert compute_coin_budget(911722, reserve=100000, limit=0, spent=0) == 811722

    shop = [
        ShopGiftItem("观赏型液银生物", 10000),
        ShopGiftItem("大耳免奶糖", 2000),        # 模拟 OCR 将「兔」识别为「免」
        ShopGiftItem("自律机械猫咪玩偶", 2000),
        ShopGiftItem("永生花束", 10000),
    ]
    liked = ["观赏型液银生物", "大耳兔奶糖", "自律机械猫咪玩偶"]

    # 预算充足 + best：全买金礼 3 件 = 30000
    p1 = plan_gift_purchases(liked, shop, need=3, budget=30000, priority="best")
    assert sum(q for _, q in p1) == 3
    assert sum(it.price * q for it, q in p1) == 30000
    assert p1[0][0].name == "观赏型液银生物"

    # 预算仅 15000 + best：先凑满 3 件 -> 1 金 + 2 紫 = 14000
    p2 = plan_gift_purchases(liked, shop, need=3, budget=15000, priority="best")
    assert sum(q for _, q in p2) == 3
    assert sum(it.price * q for it, q in p2) == 14000

    # cheap 模式：全买紫礼 3 件 = 6000
    p3 = plan_gift_purchases(liked, shop, need=3, budget=30000, priority="cheap")
    assert sum(q for _, q in p3) == 3
    assert sum(it.price * q for it, q in p3) == 6000

    # 预算不足 1 件紫礼：不买
    assert plan_gift_purchases(liked, shop, need=3, budget=1500, priority="best") == []


def test_gift_shop_restock_and_auto_buy_end_to_end():
    from svhp.tasks.gift_shop import (
        ROI_DETAIL_NAME,
        ROI_DETAIL_OWNED,
        ROI_DETAIL_TITLE,
        ROI_DETAIL_TRADE,
        ROI_GOT_HINT,
        ROI_GOT_TITLE,
        ROI_ORDER_CONFIRM,
        ROI_ORDER_COUNT,
        ROI_ORDER_NAME,
        ROI_ORDER_TITLE,
        ROI_ORDER_TOTAL,
        ROI_RECORD_GUIDE,
        ROI_SHOP_COINS,
        ROI_SHOP_GRID,
        ROI_SHOP_TABS,
        ROI_SHOP_TITLE,
        restock_liked_gifts_from_companion,
    )

    class _ShopSim:
        def __init__(self) -> None:
            self.page = "companion"  # companion | record | detail | shop_mat | shop_gift | order | got
            self.detail_idx = 0
            self.liked = ["观赏型液银生物", "大耳兔奶糖"]
            self.coins = 50000
            self.order_name = ""
            self.order_unit = 0
            self.order_count = 1
            self.bought_log: list[tuple[str, int, int]] = []

    sim = _ShopSim()
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _ShopSrc(FrameSource):
        kind = "sim"

        def grab(self) -> CapturedFrame:
            return CapturedFrame(image=img, client_image=img, transform=CanvasTransform((0, 0), (1920, 1080)), source="sim")

        def close(self) -> None:
            return None

    class _ShopOcr:
        def read(self, image, *, roi=None, use_cache=None):
            if sim.page == "companion":
                if roi == ROI_COMPANION_GIFT_BTN:
                    return [_box("赠礼", 828, 254)]
                if roi == ROI_COMPANION_HEADER:
                    return [_box("侧写", 130, 52), _box("阿芙", 136, 82)]
            elif sim.page == "record":
                if roi == ROI_RECORD_GUIDE:
                    return [_box("送礼指南", 274, 288)]
            elif sim.page == "detail":
                if roi == ROI_DETAIL_TITLE:
                    return [_box("道具详情", 545, 245)]
                if roi == ROI_DETAIL_NAME:
                    return [_box(sim.liked[sim.detail_idx], 938, 311)]
                if roi == ROI_DETAIL_OWNED:
                    return [_box("当前拥有数量", 646, 596), _box("0", 647, 630)]
                if roi == ROI_DETAIL_TRADE:
                    return [_box("内幕交换", 904, 549)]
            elif sim.page in ("shop_mat", "shop_gift"):
                if roi == ROI_SHOP_TITLE:
                    return [_box("内幕交换", 159, 78)]
                if roi == ROI_SHOP_TABS:
                    return [_box("素材", 165, 151), _box("礼物", 393, 150)]
                if roi == ROI_SHOP_COINS:
                    return [_box(str(sim.coins), 1659, 60)]
                if roi == ROI_SHOP_GRID and sim.page == "shop_gift":
                    return [
                        _box("10000", 946, 394),
                        _box("观赏型液银生物", 944, 464),
                        _box("2000", 149, 700),
                        _box("大耳兔奶糖", 147, 770),
                    ]
            elif sim.page == "order":
                if roi == ROI_ORDER_TITLE:
                    return [_box("道具详情", 545, 291)]
                if roi == ROI_ORDER_NAME:
                    return [_box(sim.order_name, 899, 352)]
                if roi == ROI_ORDER_COUNT:
                    return [_box(f"兑换数量：{sim.order_count}", 912, 591)]
                if roi == ROI_ORDER_TOTAL:
                    return [_box(str(sim.order_unit * sim.order_count), 1357, 590)]
                if roi == ROI_ORDER_CONFIRM:
                    return [_box("确认", 1132, 762)]
            elif sim.page == "got":
                if roi == ROI_GOT_TITLE:
                    return [_box("已获得", 960, 233)]
                if roi == ROI_GOT_HINT:
                    return [_box("点击空白区域关闭", 960, 991)]
            return []

    class _ShopIn(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if sim.page == "companion" and x < 160 and 420 <= y <= 520:
                sim.page = "record"
            elif sim.page == "record" and 240 <= x <= 340 and 320 <= y <= 410:
                sim.page = "detail"
                sim.detail_idx = 0
            elif sim.page == "detail":
                if x >= 1760 and y >= 850:
                    sim.detail_idx = (sim.detail_idx + 1) % len(sim.liked)
                elif 820 <= x <= 1020 and 500 <= y <= 600:
                    sim.page = "shop_mat"
            elif sim.page == "shop_mat" and 340 <= x <= 450 and 120 <= y <= 180:
                sim.page = "shop_gift"
            elif sim.page == "shop_gift":
                if 860 <= x <= 1040 and 200 <= y <= 480:
                    sim.page = "order"
                    sim.order_name = "观赏型液银生物"
                    sim.order_unit = 10000
                    sim.order_count = 1
                elif 60 <= x <= 240 and 500 <= y <= 780:
                    sim.page = "order"
                    sim.order_name = "大耳兔奶糖"
                    sim.order_unit = 2000
                    sim.order_count = 1
            elif sim.page == "order":
                if 1250 <= x <= 1330 and 610 <= y <= 675:
                    sim.order_count += 1
                elif 1060 <= x <= 1200 and 720 <= y <= 800:
                    cost = sim.order_unit * sim.order_count
                    sim.coins -= cost
                    sim.bought_log.append((sim.order_name, sim.order_count, cost))
                    sim.page = "got"
            elif sim.page == "got" and y >= 900:
                sim.page = "shop_gift"

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "ESC" and sim.page in ("shop_gift", "shop_mat"):
                sim.page = "companion"

    t = [0.0]
    ctx = BotContext(
        _ShopSrc(),
        ocr=_ShopOcr(),
        input_backend=_ShopIn(),
        dry_run=False,
        sleep_fn=lambda dt: t.__setitem__(0, t[0] + max(0.05, dt)),
        clock_fn=lambda: t[0],
    )
    # 50000 古董币，保底留 35000 -> 预算 15000 -> 应买 1 个金礼(10000) + 2 个紫礼(4000) = 14000，余额变 36000
    res = restock_liked_gifts_from_companion(
        ctx,
        "阿芙",
        need=3,
        cfg=GiftConfig(auto_buy=True, buy_priority="best", coin_reserve=35000, coin_limit=30000),
    )
    assert res.total_bought == 3
    assert res.spent_coins == 14000
    assert sim.coins == 36000
    assert res.bought_counts == {"观赏型液银生物": 1, "大耳兔奶糖": 2}
    assert sim.page == "companion"


def test_record_tab_never_false_max_level_and_missing_trade_turns_page():
    """回归：停在「记录」页签不误判满级；送礼指南末件无内幕交换入口时自动翻回有入口项。"""
    from svhp.tasks.gift import inspect_companion_page
    from svhp.tasks.gift_shop import (
        ROI_DETAIL_NAME,
        ROI_DETAIL_OWNED,
        ROI_DETAIL_TITLE,
        ROI_DETAIL_TRADE,
        ROI_GOT_HINT,
        ROI_GOT_TITLE,
        ROI_ORDER_CONFIRM,
        ROI_ORDER_COUNT,
        ROI_ORDER_NAME,
        ROI_ORDER_TITLE,
        ROI_ORDER_TOTAL,
        ROI_RECORD_GUIDE,
        ROI_SHOP_COINS,
        ROI_SHOP_GRID,
        ROI_SHOP_TABS,
        ROI_SHOP_TITLE,
        restock_liked_gifts_from_companion,
    )

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _RecordTabOcr:
        def read(self, image, *, roi=None, use_cache=None):
            if roi == ROI_COMPANION_GIFT_BTN:
                return [_box("赠礼", 828, 254)]
            if roi == ROI_COMPANION_HEADER:
                return [_box("记录", 130, 52), _box("阿芙", 136, 82)]
            return []

    st = inspect_companion_page(img, _RecordTabOcr())
    assert st.ready and st.tab == "记录" and not st.has_progress

    # 模拟 2 件喜欢礼：第 1 件有「内幕交换」，第 2 件（末件）无「内幕交换」
    class _Sim2:
        page = "record"
        idx = 0
        coins = 20000
        items = [("观赏型液银生物", True), ("限定纪念徽章", False)]

    s2 = _Sim2()

    class _Src2(FrameSource):
        kind = "sim"

        def grab(self) -> CapturedFrame:
            return CapturedFrame(image=img, client_image=img, transform=CanvasTransform((0, 0), (1920, 1080)), source="sim")

        def close(self) -> None:
            return None

    class _Ocr2:
        def read(self, image, *, roi=None, use_cache=None):
            if s2.page == "record" and roi == ROI_RECORD_GUIDE:
                return [_box("送礼指南", 274, 288)]
            if s2.page == "detail":
                name, has_trade = s2.items[s2.idx]
                if roi == ROI_DETAIL_TITLE:
                    return [_box("道具详情", 545, 245)]
                if roi == ROI_DETAIL_NAME:
                    return [_box(name, 938, 311)]
                if roi == ROI_DETAIL_OWNED:
                    return [_box("当前拥有数量", 646, 596), _box("0", 647, 630)]
                if roi == ROI_DETAIL_TRADE and has_trade:
                    return [_box("内幕交换", 904, 549)]
            if s2.page == "shop_gift":
                if roi == ROI_SHOP_TITLE:
                    return [_box("内幕交换", 159, 78)]
                if roi == ROI_SHOP_TABS:
                    return [_box("礼物", 393, 150)]
                if roi == ROI_SHOP_COINS:
                    return [_box(str(s2.coins), 1659, 60)]
                if roi == ROI_SHOP_GRID:
                    return [_box("10000", 946, 394), _box("观赏型液银生物", 944, 464)]
            if s2.page == "order":
                if roi == ROI_ORDER_TITLE:
                    return [_box("道具详情", 545, 291)]
                if roi == ROI_ORDER_NAME:
                    return [_box("观赏型液银生物", 899, 352)]
                if roi == ROI_ORDER_COUNT:
                    return [_box("兑换数量：1", 912, 591)]
                if roi == ROI_ORDER_TOTAL:
                    return [_box("10000", 1357, 590)]
                if roi == ROI_ORDER_CONFIRM:
                    return [_box("确认", 1132, 762)]
            if s2.page == "got":
                if roi == ROI_GOT_TITLE:
                    return [_box("已获得", 960, 233)]
                if roi == ROI_GOT_HINT:
                    return [_box("点击空白区域关闭", 960, 991)]
            return []

    class _In2(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if s2.page == "record":
                s2.page = "detail"
                s2.idx = 0
            elif s2.page == "detail":
                if x >= 1760 and y >= 850:
                    s2.idx = (s2.idx + 1) % len(s2.items)
                elif 820 <= x <= 1020 and 500 <= y <= 600:
                    # 只有停在有内幕交换入口的第 0 项时点击才应生效
                    assert s2.items[s2.idx][1] is True
                    s2.page = "shop_gift"
            elif s2.page == "shop_gift" and 860 <= x <= 1040 and 200 <= y <= 480:
                s2.page = "order"
            elif s2.page == "order" and 1060 <= x <= 1200 and 720 <= y <= 800:
                s2.coins -= 10000
                s2.page = "got"
            elif s2.page == "got" and y >= 900:
                s2.page = "shop_gift"

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "ESC":
                s2.page = "done"

    t = [0.0]
    ctx = BotContext(
        _Src2(),
        ocr=_Ocr2(),
        input_backend=_In2(),
        dry_run=False,
        sleep_fn=lambda dt: t.__setitem__(0, t[0] + max(0.05, dt)),
        clock_fn=lambda: t[0],
    )
    res = restock_liked_gifts_from_companion(
        ctx,
        "阿芙",
        need=1,
        cfg=GiftConfig(auto_buy=True, buy_priority="best", coin_reserve=0, coin_limit=30000),
    )
    assert res.total_bought == 1 and res.spent_coins == 10000 and s2.coins == 10000


