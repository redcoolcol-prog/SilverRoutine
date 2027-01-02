from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from svhp.activities import discover_activities, get_activity
from svhp.activities.base import ActivityHost
from svhp.activities.redvine.rules import (
    SUITS,
    Card,
    DeckTracker,
    ShopOffer,
    TableState,
    classify_hand,
    parse_drink_upgrade,
    parse_informant_effect,
    parse_rank,
    parse_wax_instruction,
    score_hand,
    score_owned_informant,
)
from svhp.activities.redvine.runner import (
    RedvineAdvisorSession,
    RedvineConfig,
    _navigate_from_world,
    _scan_and_prune_informants,
    _select_and_verify_cards,
    _should_use_wax_now,
    _try_use_wax_seals,
    compute_advisor_geometry,
    load_redvine_config,
    run_redvine,
    run_redvine_task,
    save_redvine_config,
)
from svhp.activities.redvine.solver import recommend_action, recommend_shop
from svhp.activities.redvine.vision import (
    REDVINE_ROIS,
    SHOP_CARD_ROIS,
    STAGE_DIFFICULTY_POINTS,
    classify_suit_hsv,
    detect_card_slots,
    detect_hand_cards,
    detect_redvine_page,
    is_result_victory,
    parse_char_progress,
    parse_informant_popup,
    parse_result_tickets,
    parse_shop_offers,
    parse_stage_selected_difficulty,
    parse_stage_tickets,
    parse_table_hud,
    parse_wax_popup,
    recognize_rank,
)
from svhp.capture import BlackFrameError, CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, StopRequested, TaskTimeoutError, get_task
from svhp.input import DryRunInput
from svhp.vision import OcrBox


class _StaticSource:
    def __init__(self, image: np.ndarray) -> None:
        self._image = image

    def grab(self) -> CapturedFrame:
        return CapturedFrame(
            image=self._image,
            client_image=self._image,
            transform=CanvasTransform.identity(1920, 1080),
            source="test",
        )

    def close(self) -> None:
        pass


class _SeqSource:
    def __init__(self, images: list[np.ndarray]) -> None:
        self._images = images
        self._idx = 0

    def grab(self) -> CapturedFrame:
        img = self._images[min(self._idx, len(self._images) - 1)]
        self._idx += 1
        return CapturedFrame(
            image=img,
            client_image=img,
            transform=CanvasTransform.identity(1920, 1080),
            source="test",
        )

    def close(self) -> None:
        pass


class _FakeOcr:
    """按 ROI 返回预设文本的假 OCR（零外部推理依赖）。"""

    def __init__(self, mapping: dict[tuple[float, ...], list[OcrBox]] | None = None) -> None:
        self.mapping = mapping or {}

    def read(self, image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
        if roi is None:
            return []
        key = tuple(round(float(v), 4) for v in roi)
        return list(self.mapping.get(key, []))


def _roi_key(name: str) -> tuple[float, ...]:
    return tuple(round(float(v), 4) for v in REDVINE_ROIS[name])


def _ocr_box(text: str, x: int, y: int, conf: float = 0.99) -> OcrBox:
    return OcrBox(text=text, confidence=conf, box=((x - 30, y - 14), (x + 30, y - 14), (x + 30, y + 14), (x - 30, y + 14)))


def _c(rank: int, suit: str) -> Card:
    return Card(rank=rank, suit=suit)


def _synth_hand_canvas(
    suits: list[str],
    *,
    selected_indices: set[int] | None = None,
    width: int = 1920,
    height: int = 1080,
) -> np.ndarray:
    """合成一张含底部纯白底竖牌与正交 HSV 花色图案的 1920×1080 测试帧。"""
    canvas = np.full((height, width, 3), (38, 28, 24), dtype=np.uint8)
    selected_indices = selected_indices or set()
    # BGR 正交颜色（对应深蓝八芒星 / 金色弯月 / 青绿孔雀羽 / 暗红玫瑰）
    suit_bgr = {
        "star": (205, 95, 25),     # 深蓝（H≈108）
        "moon": (42, 195, 232),    # 金黄（H≈24）
        "feather": (150, 190, 45), # 青绿（H≈82）
        "rose": (55, 48, 200),     # 暗红（H≈2）
    }
    n = len(suits)
    card_w, card_h = 110, 174
    gap = 18
    total_w = n * card_w + (n - 1) * gap
    start_x = (width - total_w) // 2
    base_y = 804

    for i, suit in enumerate(suits):
        x0 = start_x + i * (card_w + gap)
        y0 = base_y - (44 if i in selected_indices else 0)
        x1, y1 = x0 + card_w, y0 + card_h
        # 纯白底卡片
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (248, 248, 246), thickness=-1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (190, 190, 190), thickness=2)
        # 左上角黑色模拟点数块
        cv2.rectangle(canvas, (x0 + 10, y0 + 10), (x0 + 34, y0 + 36), (25, 25, 25), thickness=-1)
        # 中部正交花色几何图标
        cx, cy = (x0 + x1) // 2, y0 + int(card_h * 0.56)
        cv2.circle(canvas, (cx, cy), 30, suit_bgr[suit], thickness=-1)
    return canvas


def _fast_time_kwargs() -> dict:
    now = [0.0]
    return {
        "sleep_fn": lambda dt: now.__setitem__(0, now[0] + max(0.0, float(dt))),
        "clock_fn": lambda: now[0],
    }


# ---------- 1. 牌型、词条解析与计分 ----------

@pytest.mark.parametrize(
    ("cards", "expected_type", "scoring_len"),
    [
        ([_c(10, "star"), _c(11, "star"), _c(12, "star"), _c(13, "star"), _c(14, "star")], "straight_flush", 5),
        ([_c(9, "star"), _c(9, "moon"), _c(9, "feather"), _c(9, "rose"), _c(2, "star")], "four_of_a_kind", 4),
        ([_c(13, "star"), _c(13, "moon"), _c(13, "rose"), _c(4, "star"), _c(4, "feather")], "full_house", 5),
        ([_c(2, "rose"), _c(5, "rose"), _c(8, "rose"), _c(11, "rose"), _c(14, "rose")], "flush", 5),
        ([_c(14, "star"), _c(2, "moon"), _c(3, "feather"), _c(4, "rose"), _c(5, "star")], "straight", 5),
        ([_c(7, "star"), _c(7, "moon"), _c(7, "rose"), _c(3, "feather"), _c(12, "star")], "three_of_a_kind", 3),
        ([_c(11, "star"), _c(11, "moon"), _c(6, "feather"), _c(6, "rose"), _c(14, "star")], "two_pair", 4),
        ([_c(8, "star"), _c(8, "moon"), _c(3, "feather"), _c(5, "rose"), _c(12, "star")], "one_pair", 2),
        ([_c(2, "star"), _c(5, "moon"), _c(9, "feather"), _c(12, "rose"), _c(14, "star")], "high_card", 1),
    ],
)
def test_classify_all_nine_hand_types(cards, expected_type, scoring_len):
    ev = classify_hand(cards)
    assert ev.hand_type == expected_type
    assert len(ev.scoring_cards) == scoring_len


def test_informant_regex_and_scoring_formula():
    eff_pair = parse_informant_effect("耳语者", "打出包含成对时，+40传闻，+4可信度")
    assert eff_pair.required_hand == "one_pair"
    assert eff_pair.add_rumor == 40
    assert eff_pair.add_cred == 4.0

    eff_mult = parse_informant_effect("魅影", "打出同花时，×1.5可信度")
    assert eff_mult.required_hand == "flush"
    assert eff_mult.mult_cred == pytest.approx(1.5)

    eff_suit = parse_informant_effect("玫瑰密探", "每张玫瑰花色牌计分时+3可信度")
    assert eff_suit.required_suit == "rose"
    assert eff_suit.trigger_scope == "per_card"
    assert eff_suit.add_cred == 3.0

    st = TableState(target_score=500, informants=[eff_pair, eff_suit])
    st.apply_drink_upgrade("one_pair", add_rumor=15, add_cred=1.0)
    bd = score_hand([_c(10, "rose"), _c(10, "star")], st)
    # base(30+15=45, 2+1=3) + cards(10+10=20) + eff_pair(+40, +4) + eff_suit(1 rose -> +3)
    assert bd.total_rumor == 105
    assert bd.total_cred == pytest.approx(10.0)
    assert bd.total_score == 1050


def test_parse_rank_aliases():
    assert parse_rank("A") == 14
    assert parse_rank("K") == 13
    assert parse_rank("Q") == 12
    assert parse_rank("J") == 11
    assert parse_rank("I0") == 10
    assert parse_rank("l0") == 10
    assert parse_rank("7") == 7
    assert parse_rank("2") == 2


# ---------- 2. Solver 算牌、弃牌期望与商店推荐 ----------

def test_solver_one_hit_kill_and_endgame_forced_play():
    hand = [_c(14, "star"), _c(14, "moon"), _c(14, "feather"), _c(9, "rose"), _c(5, "star"), _c(2, "moon")]
    st_kill = TableState(my_score=200, target_score=350, plays_left=3, discards_left=2)
    t0 = time.perf_counter()
    rec = recommend_action(hand, DeckTracker(), st_kill)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 25.0
    assert rec.action == "play"
    assert rec.win_now is True
    assert rec.hand_type == "three_of_a_kind"

    # 无弃牌次数时：直接打出最高分
    st_no_disc = TableState(my_score=0, target_score=9999, plays_left=1, discards_left=0)
    rec_no_disc = recommend_action(hand, DeckTracker(), st_no_disc)
    assert rec_no_disc.action == "play"
    assert "无剩余弃牌" in rec_no_disc.reason

    # 仅剩 1 次出牌但手里还有免费弃牌、且当前分必输：应利用弃牌拼大牌翻盘，而非直接自杀出牌
    st_last_try = TableState(my_score=0, target_score=9999, plays_left=1, discards_left=3)
    rec_last_try = recommend_action(hand, DeckTracker(), st_last_try)
    assert rec_last_try.action == "discard"


def test_solver_discards_weak_high_card_and_pads_when_no_discards():
    # 一手纯散牌（仅单牌 K，无对子无顺子无同花）
    junk_hand = [
        _c(13, "star"), _c(10, "moon"), _c(8, "feather"), _c(6, "rose"),
        _c(4, "star"), _c(3, "moon"), _c(2, "feather"),
    ]
    # 1) 有弃牌次数时，绝不傻打一张单牌，必须弃牌换大牌
    st_with_disc = TableState(my_score=0, target_score=300, plays_left=4, discards_left=2)
    rec1 = recommend_action(junk_hand, DeckTracker(), st_with_disc)
    assert rec1.action == "discard"

    # 2) 无弃牌次数且还剩 >=2 次出牌，被迫打单牌时顺带垫出无用低牌换更多新牌
    st_no_disc = TableState(my_score=0, target_score=300, plays_left=3, discards_left=0)
    rec2 = recommend_action(junk_hand, DeckTracker(), st_no_disc)
    assert rec2.action == "play"
    assert len(rec2.indices) == 5


def test_shop_early_game_buys_informant_instead_of_hoarding():
    offers = [
        ShopOffer(0, "密探", "打出同花时+4可信度", price=6, kind="informant"),
        ShopOffer(1, "特调咖啡", "提升同花等级+1", price=4, kind="drink"),
    ]
    # 第 1 回合刚结束：15 线索、0/5 知情者，哪怕开启保息也应买下核心知情者与饮品建立战力
    st_early = TableState(clues=15, informants_used=0, informants_cap=5, wax_used=0, wax_cap=2)
    srec = recommend_shop(offers, 15, st_early, keep_interest=True)
    assert len(srec.buy_order) >= 1
    assert any(o.kind == "informant" for o in srec.buy_order)


def test_solver_prefers_discard_for_four_flush_draw():
    hand = [
        _c(2, "star"), _c(5, "star"), _c(9, "star"), _c(12, "star"),
        _c(3, "moon"), _c(7, "feather"), _c(10, "rose"), _c(4, "moon"),
    ]
    tracker = DeckTracker()
    tracker.observe_hand(hand)
    st = TableState(my_score=0, target_score=600, plays_left=3, discards_left=2)
    rec = recommend_action(hand, tracker, st)
    assert rec.action == "discard"
    assert rec.discard_draw_prob > 0.5
    # 不应弃掉已经凑齐的 4 张 star 牌（下标 0..3）
    assert all(i >= 4 for i in rec.indices)


def test_deck_tracker_remaining_counts():
    tracker = DeckTracker()
    assert tracker.remaining_count == 52
    tracker.observe_hand([_c(14, "star"), _c(13, "star"), _c(2, "rose")])
    # 重复观测同一手牌应幂等
    tracker.observe_hand([_c(14, "star"), _c(13, "star"), _c(2, "rose")])
    assert tracker.remaining_count == 49
    sc = tracker.suit_counts()
    assert sc["star"] == 11
    assert sc["rose"] == 12
    assert sc["moon"] == 13
    tracker.reset_round()
    assert tracker.remaining_count == 52


def test_recommend_shop_respects_interest_and_slot_caps():
    offers = [
        ShopOffer(0, "贵宾酒保", "打出同花时+6可信度", price=8, kind="informant"),
        ShopOffer(1, "特调咖啡", "提升同花等级+1", price=4, kind="drink"),
        ShopOffer(2, "神秘火漆", "取悦：赋予x1.5可信度", price=5, kind="wax"),
        ShopOffer(3, "普通小物件", "无明显增益", price=7, kind="unknown"),
    ]
    # 余额 26，开启保 25 利息时不应为了低价普通卡跌破 25（高价值核心卡可破例）
    st_normal = TableState(clues=26, informants_used=1, informants_cap=5, wax_used=0, wax_cap=2)
    srec = recommend_shop(offers, 26, st_normal, keep_interest=True)
    assert srec.keep_reserve == 25
    assert srec.should_reroll is False
    assert all(o.slot_index != 3 for o in srec.buy_order)

    # 槽位已满时自动过滤新知情者与新火漆
    st_full = TableState(clues=40, informants_used=5, informants_cap=5, wax_used=2, wax_cap=2)
    srec_full = recommend_shop(offers, 40, st_full, keep_interest=True)
    bought_kinds = {o.kind for o in srec_full.buy_order}
    assert "informant" not in bought_kinds
    assert "wax" not in bought_kinds
    assert "drink" in bought_kinds


# ---------- 3. 纯视觉手牌分割、HSV 花色与选中态 ----------

def test_synthetic_hand_segmentation_hsv_suits_and_selection():
    expected_suits = ["star", "moon", "feather", "rose", "star", "moon", "feather", "rose"]
    canvas = _synth_hand_canvas(expected_suits, selected_indices={2, 5})
    slots = detect_card_slots(canvas)
    assert len(slots) == 8
    detected_suits = [s[1] for s in slots]
    assert detected_suits == expected_suits
    assert all(s[2] >= 0.90 for s in slots)
    detected_selected = {i for i, s in enumerate(slots) if s[3]}
    assert detected_selected == {2, 5}

    # 注入点数匹配器验证端到端 detect_hand_cards
    ranks = [14, 14, 13, 13, 13, 8, 5, 2]
    seq = iter(ranks)
    hand_cards = detect_hand_cards(canvas, rank_matcher=lambda _patch: (next(seq), 0.98))
    assert len(hand_cards) == 8
    assert [hc.card.rank for hc in hand_cards] == ranks
    assert [hc.card.suit for hc in hand_cards] == expected_suits
    assert [hc.slot_index for hc in hand_cards if hc.selected] == [2, 5]


def test_classify_suit_hsv_single_patches():
    for suit, bgr in (
        ("star", (200, 90, 20)),
        ("moon", (40, 190, 230)),
        ("feather", (145, 190, 40)),
        ("rose", (50, 45, 205)),
    ):
        patch = np.full((180, 120, 3), 245, dtype=np.uint8)
        cv2.circle(patch, (60, 100), 28, bgr, -1)
        got, conf = classify_suit_hsv(patch)
        assert got == suit
        assert conf > 0.9


# ---------- 4. 全自动离线回放安全闭环与 F8 急停 ----------

def test_run_redvine_stage_select_stops_when_tickets_low():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _FakeOcr({
        _roi_key("stage_footer"): [_ocr_box("开始竞秘 5/次", 1460, 940)],
        _roi_key("stage_tickets"): [_ocr_box("3/300", 1480, 72)],
    })
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(claim_rewards=True))
    assert "票券不足" in msg
    assert len(backend.actions) == 0  # 严禁点击 '+' 或开始


def test_run_redvine_result_claim_skips_when_tickets_insufficient():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _FakeOcr({
        _roi_key("result_footer"): [
            _ocr_box("领取奖励", 1120, 900),
            _ocr_box("跳过", 820, 900),
            _ocr_box("退出", 520, 900),
        ],
        _roi_key("result_center"): [_ocr_box("空闲行程 2/300 消耗 5", 960, 520)],
    })
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(claim_rewards=True, loops=1))
    assert "跳过" in msg
    # 点击坐标必须是「跳过」(820, 900) 与「退出」(520, 900)，绝不是「领取奖励」(1120, 900)
    xs = [a["x"] for a in backend.actions if a["kind"] == "click"]
    assert 820 in xs
    assert 1120 not in xs


def test_run_redvine_result_claim_skips_when_tickets_unknown():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _FakeOcr({
        _roi_key("result_footer"): [
            _ocr_box("领取奖励", 1120, 900),
            _ocr_box("跳过", 820, 900),
            _ocr_box("退出", 520, 900),
        ],
        # 余量文本缺失/无法识别时必须 fail-closed 强制跳过
        _roi_key("result_center"): [_ocr_box("本次结算完成", 960, 520)],
    })
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(claim_rewards=True, loops=1))
    assert "跳过" in msg
    xs = [a["x"] for a in backend.actions if a["kind"] == "click"]
    assert 820 in xs
    assert 1120 not in xs


def test_redvine_shop_reuses_cached_table_slot_caps():
    table_canvas = _synth_hand_canvas(["star", "star", "star", "star", "star", "moon"])
    shop_canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    card0_roi = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[0])
    card1_roi = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[1])
    card2_roi = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[2])

    class _ModeOcr:
        def __init__(self) -> None:
            self.table_map = {
                _roi_key("hud_actions"): [_ocr_box("弃牌(2)", 740, 990), _ocr_box("出牌(3)", 1160, 990)],
                _roi_key("hud_top_right"): [_ocr_box("我方:0 回合 1/8 对方:150", 1680, 80)],
                _roi_key("hud_clues"): [_ocr_box("40", 180, 120)],
                _roi_key("hud_deck_count"): [_ocr_box("46/52", 1680, 960)],
                _roi_key("hud_informants"): [_ocr_box("知情者 5/5", 160, 420)],
                _roi_key("hud_wax"): [_ocr_box("火漆 2/2", 1760, 420)],
            }
            self.shop_map = {
                _roi_key("shop_title"): [_ocr_box("桌边服务", 960, 100)],
                _roi_key("shop_footer"): [_ocr_box("更换", 700, 950), _ocr_box("下一回合", 1220, 950)],
                _roi_key("shop_clues"): [_ocr_box("40", 180, 110)],
                card0_roi: [_ocr_box("耳语者", 640, 260), _ocr_box("打出同花时×1.5可信度", 640, 360), _ocr_box("8 购买", 640, 480)],
                card1_roi: [_ocr_box("神秘火漆", 1200, 260), _ocr_box("取悦：赋予×1.5可信度", 1200, 360), _ocr_box("5 购买", 1200, 480)],
                card2_roi: [_ocr_box("特调咖啡", 640, 580), _ocr_box("提升同花等级+1", 640, 680), _ocr_box("4 购买", 640, 760)],
            }
            self.mode = "table"

        def read(self, image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
            if roi is None:
                return []
            key = tuple(round(float(v), 4) for v in roi)
            data = self.table_map if self.mode == "table" else self.shop_map
            return list(data.get(key, []))

    # 1. RedvineAdvisorSession 复用最近一次 table 槽位占用，满槽不推荐购买知情者与火漆
    adv_ocr = _ModeOcr()
    session = RedvineAdvisorSession(keep_interest=True)
    session._ocr = adv_ocr
    snap_table = session.analyze_frame(table_canvas)
    assert snap_table.page == "table"
    adv_ocr.mode = "shop"
    snap_shop = session.analyze_frame(shop_canvas)
    assert snap_shop.page == "shop"
    assert snap_shop.shop_rec is not None
    bought_kinds = {o.kind for o in snap_shop.shop_rec.buy_order}
    assert "informant" not in bought_kinds
    assert "wax" not in bought_kinds
    assert "drink" in bought_kinds

    # 2. run_redvine 跨帧复用槽位占用，满槽不点击知情者与火漆购买按钮
    run_ocr = _ModeOcr()
    seq_idx = 0

    class _SwitchSource(_SeqSource):
        def grab(self) -> CapturedFrame:
            nonlocal seq_idx
            run_ocr.mode = "table" if seq_idx == 0 else "shop"
            seq_idx += 1
            return super().grab()

    ranks = iter([2, 5, 8, 11, 14, 3])
    backend = DryRunInput()
    ctx = BotContext(_SwitchSource([table_canvas, shop_canvas]), ocr=run_ocr, input_backend=backend, dry_run=True)
    with pytest.raises(StopRequested):
        run_redvine(
            ctx,
            RedvineConfig(auto_speed_up=False, keep_interest=True),
            rank_matcher=lambda _p: (next(ranks), 0.99),
            max_steps=2,
            single_step=False,
        )
    # 绝不能点击耳语者 (640, 480) 或火漆 (1200, 480) 的购买点，只应点击饮料 (640, 760)
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (640, 480) not in click_pts
    assert (1200, 480) not in click_pts
    assert (640, 760) in click_pts


def test_run_redvine_table_selects_and_plays_offline():
    canvas = _synth_hand_canvas(["star", "star", "star", "star", "star", "moon"])
    ocr = _FakeOcr({
        _roi_key("hud_actions"): [_ocr_box("弃牌(2)", 740, 990), _ocr_box("出牌(3)", 1160, 990)],
        _roi_key("hud_top_right"): [_ocr_box("我方:0 回合 1/8 对方:150", 1680, 80)],
        _roi_key("hud_clues"): [_ocr_box("10", 180, 120)],
        _roi_key("hud_deck_count"): [_ocr_box("46/52", 1680, 960)],
    })
    ranks = iter([2, 5, 8, 11, 14, 3])
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(canvas), ocr=ocr, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(auto_speed_up=False), rank_matcher=lambda _p: (next(ranks), 0.99))
    assert "同花" in msg
    assert "出牌" in msg
    assert len(backend.actions) >= 2  # 选牌 + 点出牌


def test_run_redvine_shop_and_stop_hotkey():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    card0_roi = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[0])
    ocr = _FakeOcr({
        _roi_key("shop_title"): [_ocr_box("桌边服务", 960, 100)],
        _roi_key("shop_footer"): [_ocr_box("更换", 700, 950), _ocr_box("下一回合", 1220, 950)],
        _roi_key("shop_clues"): [_ocr_box("20", 180, 110)],
        card0_roi: [_ocr_box("耳语者", 640, 260), _ocr_box("打出同花时×1.5可信度", 640, 360), _ocr_box("8 购买", 640, 480)],
    })
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(keep_interest=True))
    assert "耳语者" in msg
    assert "下一回合" in msg
    assert len(backend.actions) >= 2

    # F8 急停即时中断
    ctx_stop = BotContext(_StaticSource(img), ocr=ocr, input_backend=DryRunInput(), dry_run=True, stop_check=lambda: True)
    with pytest.raises(StopRequested):
        run_redvine(ctx_stop)


def test_config_roundtrip(tmp_path: Path):
    path = tmp_path / "activities" / "redvine.json"
    cfg = RedvineConfig(
        entry_mode="world",
        difficulty=6,
        claim_rewards=False,
        loops=5,
        auto_advance=True,
        keep_interest=False,
        auto_speed_up=False,
    )
    save_redvine_config(path, cfg)
    loaded = load_redvine_config(path)
    assert loaded == cfg
    assert RedvineConfig().keep_interest is False


def test_discover_redvine_and_panel_shutdown(tmp_path: Path):
    specs = discover_activities()
    ids = [s.id for s in specs]
    assert "redvine" in ids
    spec = get_activity("redvine")
    assert spec.name == "红藤秘弈"
    assert spec.mode == "hybrid"
    assert spec.order == 20
    assert spec.run_task is run_redvine_task
    assert spec.create_panel is not None
    assert get_task("redvine").name == "红藤秘弈"

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    PySide6 = pytest.importorskip("PySide6.QtWidgets")
    app = PySide6.QApplication.instance() or PySide6.QApplication([])
    assert app is not None
    host = ActivityHost(data_dir=tmp_path)
    panel = spec.create_panel(host)
    assert not hasattr(panel, "chk_interest")
    assert hasattr(panel, "chk_auto_advance")
    assert hasattr(panel, "chk_retry_on_fail")
    # 默认未开启自动闯关时，「失败后重试当前关卡」必须处于不可点击禁用状态
    assert not panel.chk_auto_advance.isChecked()
    assert not panel.chk_retry_on_fail.isEnabled()
    panel.chk_auto_advance.setChecked(True)
    assert not panel.spn_loops.isEnabled()
    assert panel.chk_retry_on_fail.isEnabled()
    panel.chk_retry_on_fail.setChecked(True)
    assert panel.current_config().auto_advance is True
    assert panel.current_config().retry_on_fail is True
    assert panel.current_config().keep_interest is False
    # 取消自动闯关后，自动取消勾选并重新禁用失败重试选项
    panel.chk_auto_advance.setChecked(False)
    assert panel.spn_loops.isEnabled()
    assert not panel.chk_retry_on_fail.isEnabled()
    assert not panel.chk_retry_on_fail.isChecked()
    assert panel.current_config().retry_on_fail is False
    panel.set_busy(True)
    assert not panel.btn_auto_start.isEnabled()
    assert panel.btn_advisor.isEnabled()
    panel.set_busy(False)
    assert panel.btn_auto_start.isEnabled()
    panel.shutdown()


# ---------- 5. 实机联调回归：大地图快速移动接管、横幅与「点击空白处继续」 ----------

def test_map_teleport_roi_and_direct_takeover_from_map():
    # 实机「快速移动」按钮位于右侧详情栏底端（约 x∈[0.70,0.98], y∈[0.85,0.98]）
    x0, y0, x1, y1 = REDVINE_ROIS["map_teleport"]
    assert x0 <= 0.70 and x1 >= 0.98
    assert y0 <= 0.85 and y1 >= 0.97

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 模拟当前停在大地图侧栏页：既不是 hud/menu，也无红藤牌桌特征，仅右下角有「快速移动」
    ocr = _FakeOcr({
        _roi_key("map_teleport"): [_ocr_box("快速移动", 1620, 985)],
    })
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=True)
    ok = _navigate_from_world(ctx, RedvineConfig(entry_mode="world"))
    assert ok is True
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (1620, 985) in click_pts
    presses = [str(a["key"]).lower() for a in backend.actions if a["kind"] == "press"]
    assert "f" in presses


def test_navigate_from_world_waits_teleport_and_retries_f(monkeypatch):
    from svhp.tasks import nav as nav_mod

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    clock = {"t": 0.0}

    def _now() -> float:
        return clock["t"]

    def _sleep(dt: float) -> None:
        clock["t"] += dt

    class _TeleportSeqSource:
        """帧序：地图侧栏 -> 黑屏过场 -> 大世界 HUD(第1次) -> 大世界 HUD(第2次) -> 红藤横幅页。"""

        def __init__(self) -> None:
            self.step = 0

        def grab(self) -> CapturedFrame:
            idx = self.step
            self.step += 1
            if idx == 1:
                raise BlackFrameError("传送过场黑屏")
            return CapturedFrame(
                image=img,
                client_image=img,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    src = _TeleportSeqSource()
    hud_roi = tuple(round(float(v), 4) for v in nav_mod.ROI_HUD_KEYS)

    class _StepOcr:
        def read(self, image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
            if roi is None:
                return []
            key = tuple(round(float(v), 4) for v in roi)
            if src.step <= 1 and key == _roi_key("map_teleport"):
                return [_ocr_box("快速移动", 1620, 985)]
            if src.step in (3, 4) and key == hud_roi:
                return [_ocr_box("功能轮盘", 1800, 920), _ocr_box("跳跃", 1850, 960)]
            if src.step >= 5 and key == _roi_key("banner_center"):
                return [_ocr_box("回合开始", 440, 520)]
            return []

    backend = DryRunInput()
    # 使用 dry_run=False + DryRunInput（零真输入）完整验证传送等待、黑屏容忍与间歇按 F
    ctx = BotContext(src, ocr=_StepOcr(), input_backend=backend, dry_run=False, sleep_fn=_sleep, clock_fn=_now)
    assert _navigate_from_world(ctx, RedvineConfig(entry_mode="world"), teleport_timeout_s=10.0) is True
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert click_pts == [(1620, 985)]
    f_presses = [a for a in backend.actions if a["kind"] == "press" and str(a["key"]).lower() == "f"]
    assert len(f_presses) >= 1


def test_navigate_from_world_teleport_timeout_raises_clear_error():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    clock = {"t": 0.0}

    class _OnlyMapOcr:
        def __init__(self) -> None:
            self.called = 0

        def read(self, image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
            self.called += 1
            if roi is None:
                return []
            key = tuple(round(float(v), 4) for v in roi)
            if self.called <= 3 and key == _roi_key("map_teleport"):
                return [_ocr_box("快速移动", 1620, 985)]
            return []

    backend = DryRunInput()
    ctx = BotContext(
        _StaticSource(img),
        ocr=_OnlyMapOcr(),
        input_backend=backend,
        dry_run=False,
        sleep_fn=lambda dt: clock.__setitem__("t", clock["t"] + dt),
        clock_fn=lambda: clock["t"],
    )
    with pytest.raises(TaskTimeoutError, match="快速移动进入红藤秘弈超时"):
        _navigate_from_world(ctx, RedvineConfig(entry_mode="world"), teleport_timeout_s=2.0)


def test_world_nav_not_skipped_after_leading_black_frame():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _BlackThenMapSource:
        def __init__(self) -> None:
            self.n = 0

        def grab(self) -> CapturedFrame:
            self.n += 1
            if self.n == 1:
                raise BlackFrameError("首帧黑屏")
            return CapturedFrame(
                image=img,
                client_image=img,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    ocr = _FakeOcr({
        _roi_key("map_teleport"): [_ocr_box("快速移动", 1620, 985)],
    })
    backend = DryRunInput()
    ctx = BotContext(
        _BlackThenMapSource(),
        ocr=ocr,
        input_backend=backend,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    msg = run_redvine(ctx, RedvineConfig(entry_mode="world"), max_steps=3, single_step=True)
    assert "大世界导航" in msg
    assert any(a["kind"] == "click" and (a["x"], a["y"]) == (1620, 985) for a in backend.actions)


def test_round_banner_wide_roi_and_blank_continue_click():
    # 验证 banner_center 已放宽以完整覆盖实机左侧「回合开始」（x≈0.189~0.279）和右侧得分
    bx0, _by0, bx1, _by1 = REDVINE_ROIS["banner_center"]
    assert bx0 <= 0.15 and bx1 >= 0.88

    # 验证 blank_continue 覆盖底部「点击空白处继续」（y≈0.89~0.96）
    cx0, cy0, cx1, cy1 = REDVINE_ROIS["blank_continue"]
    assert cx0 <= 0.40 and cx1 >= 0.60 and cy0 <= 0.88 and cy1 >= 0.96

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 场景 1：仅底部识别出「点击空白处继续」也必须判定为 round_banner 并点击空白处继续
    ocr_blank = _FakeOcr({
        _roi_key("blank_continue"): [_ocr_box("点击空白处继续", 960, 1000)],
    })
    page_res = detect_redvine_page(img, ocr_blank)
    assert page_res.page == "round_banner"
    assert "continue" in page_res.buttons

    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr_blank, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig())
    assert "点击空白处继续" in msg
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert len(clicks) == 1


def test_detect_page_no_false_challenge_or_speed_match():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 漏识「跳过/领取奖励」时，单独的「重新挑战」绝不能误判成角色选择页
    ocr_retry_only = _FakeOcr({
        _roi_key("stage_footer"): [_ocr_box("重新挑战", 1480, 940)],
    })
    assert detect_redvine_page(img, ocr_retry_only).page == "unknown"

    # 非倍速文字里的单字母 'x' 不得误命中倍速按钮
    ocr_bad_speed = _FakeOcr({
        _roi_key("hud_actions"): [_ocr_box("出牌(3)", 1160, 990)],
        _roi_key("hud_speed"): [_ocr_box("Exit", 260, 50)],
    })
    res_bad = detect_redvine_page(img, ocr_bad_speed)
    assert res_bad.page == "table"
    assert "speed" not in res_bad.buttons

    # 合法倍速文本正常命中
    ocr_ok_speed = _FakeOcr({
        _roi_key("hud_actions"): [_ocr_box("出牌(3)", 1160, 990)],
        _roi_key("hud_speed"): [_ocr_box("1.0x", 260, 50)],
    })
    res_ok = detect_redvine_page(img, ocr_ok_speed)
    assert "speed" in res_ok.buttons


def test_advisor_resets_tracker_on_stage_or_result_page():
    table_canvas = _synth_hand_canvas(["star", "moon", "feather"])
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    session = RedvineAdvisorSession()
    session._tracker.observe_hand([_c(14, "star"), _c(13, "star")])
    session._last_round = 3
    session._last_slot_state = (5, 5, 2, 2)

    session._ocr = _FakeOcr({_roi_key("stage_footer"): [_ocr_box("开始竞秘", 1460, 940)]})
    snap = session.analyze_frame(blank)
    assert snap.page == "stage_select"
    assert session._tracker.remaining_count == 52
    assert session._last_round == 0
    assert session._last_slot_state is None
    _ = table_canvas


def test_table_roi_calibration_and_contiguous_hand_split():
    # 实机牌桌锚点验证：「弃牌/出牌」位于 y≈0.622~0.660，「重置/点数」位于 x≈0.171, y≈0.735~0.846
    ax0, ay0, ax1, ay1 = REDVINE_ROIS["hud_actions"]
    assert ax0 <= 0.30 and ax1 >= 0.70 and ay0 <= 0.60 and ay1 >= 0.68
    hx0, hy0, hx1, hy1 = REDVINE_ROIS["hand_area"]
    assert hx0 <= 0.25 and hx1 >= 0.75 and 0.66 <= hy0 <= 0.70 and hy1 >= 0.91
    assert REDVINE_ROIS["hud_clues"][1] <= 0.04 and REDVINE_ROIS["hud_clues"][2] >= 0.22
    assert REDVINE_ROIS["hud_informants"][1] <= 0.11 and REDVINE_ROIS["hud_informants"][2] >= 0.20
    assert REDVINE_ROIS["hud_wax"][0] <= 0.80

    # 合成 8 张紧挨无缝隙（gap=0）的白底手牌，验证均匀等分不切歪花色
    suits = ["rose", "rose", "rose", "feather", "rose", "star", "feather", "moon"]
    suit_bgr = {
        "star": (205, 95, 25),
        "moon": (42, 195, 232),
        "feather": (150, 190, 45),
        "rose": (55, 48, 200),
    }
    canvas = np.full((1080, 1920, 3), (38, 28, 24), dtype=np.uint8)
    card_w, card_h = 111, 174
    start_x = 526
    base_y = 804
    for i, suit in enumerate(suits):
        x0 = start_x + i * card_w
        cv2.rectangle(canvas, (x0, base_y), (x0 + card_w, base_y + card_h), (248, 248, 246), -1)
        cv2.circle(canvas, (x0 + card_w // 2, base_y + int(card_h * 0.56)), 26, suit_bgr[suit], -1)

    ocr = _FakeOcr({_roi_key("hud_hand_count"): [_ocr_box("8/8", 960, 1005)]})
    seq = iter([12, 11, 9, 9, 6, 5, 4, 3])
    cards = detect_hand_cards(canvas, ocr=ocr, rank_matcher=lambda _p: (next(seq), 0.99))
    assert len(cards) == 8
    assert [c.card.suit for c in cards] == suits
    assert [c.card.rank for c in cards] == [12, 11, 9, 9, 6, 5, 4, 3]
    widths = [c.rect[2] - c.rect[0] for c in cards]
    assert max(widths) - min(widths) <= 2


def test_rec_only_restores_rapidocr_engine_params():
    """防止 RapidOCR.__call__(use_det=False) 持久篡改实例属性导致后续所有页面识别失明。"""

    class _StatefulRapidOcr:
        def __init__(self) -> None:
            self.use_det = True
            self.use_cls = False
            self.use_rec = True

        def update_params(self, *, use_det=None, use_cls=None, use_rec=None) -> None:
            if use_det is not None:
                self.use_det = use_det
            if use_cls is not None:
                self.use_cls = use_cls
            if use_rec is not None:
                self.use_rec = use_rec

        def __call__(self, img, *, use_det=None, use_cls=None, use_rec=None):
            self.update_params(use_det=use_det, use_cls=use_cls, use_rec=use_rec)

            class _Out:
                txts = ("J",)
                scores = (0.95,)

            return _Out()

    class _WrapperOcr:
        def __init__(self) -> None:
            self.eng = _StatefulRapidOcr()

        def _load(self):
            return self.eng

        def read(self, image, *, roi=None, use_cache=None):
            return []

    patch = np.full((174, 111, 3), 248, dtype=np.uint8)
    cv2.rectangle(patch, (10, 10), (26, 36), (20, 20, 20), -1)
    wrapper = _WrapperOcr()
    rank, conf = recognize_rank(patch, ocr=wrapper)
    assert rank == 11
    assert conf == pytest.approx(0.95)
    # 关键断言：调用完毕后 use_det 必须恢复为 True
    assert wrapper.eng.use_det is True
    assert wrapper.eng.use_cls is False
    assert wrapper.eng.use_rec is True


def test_result_claim_reads_top_right_tickets_and_ignores_1_of_1_chest():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _FakeOcr({
        # 实机结算页：中间宝箱下写 '1/1'，右上角才是真实票券 '296/300+'，底部写 '消耗：5' 与三按钮
        _roi_key("result_tickets"): [_ocr_box("296/300+", 1800, 60)],
        _roi_key("result_center"): [_ocr_box("1/1", 960, 600), _ocr_box("获得道具", 960, 400)],
        _roi_key("result_footer"): [
            _ocr_box("消耗：5", 1310, 935),
            _ocr_box("退出", 625, 985),
            _ocr_box("重新挑战", 975, 985),
            _ocr_box("领取奖励", 1310, 985),
        ],
    })
    cur, cost = parse_result_tickets(img, ocr)
    assert cur == 296
    assert cost == 5

    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(claim_rewards=True, loops=1))
    assert "领取奖励" in msg
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 必须点击「领取奖励」(1310, 985)，绝不点击右上角票券 '+' 区
    assert (1310, 985) in click_pts
    assert all(pt[0] < 1700 for pt in click_pts)


def test_stage_select_clicks_left_column_difficulty_even_when_ocr_misreads():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 模拟实机图 2：左侧难度 II 被 OCR 误识为 'III'，但应依然通过实测左侧坐标准确点中 II 行
    ocr = _FakeOcr({
        _roi_key("stage_difficulties"): [_ocr_box("III", 165, 290), _ocr_box("VI", 165, 731)],
        _roi_key("stage_tickets"): [_ocr_box("292/300", 1690, 60)],
        _roi_key("stage_footer"): [_ocr_box("5/次", 1855, 782), _ocr_box("开始竞秘", 1668, 987)],
    })
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(difficulty=2, claim_rewards=True))
    assert "难度 II" in msg
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert len(clicks) == 2
    # 第一下点击必须是左侧难度 II (x≈165, y≈289)，第二下点击是「开始竞秘」(1668, 987)
    exp_x = int(round(STAGE_DIFFICULTY_POINTS[1][0] * 1920))
    exp_y = int(round(STAGE_DIFFICULTY_POINTS[1][1] * 1080))
    assert abs(clicks[0][0] - exp_x) <= 5
    assert abs(clicks[0][1] - exp_y) <= 5
    assert clicks[1] == (1668, 987)


def test_contiguous_hand_ignores_corrupted_expected_count_3_of_8():
    # 还原核心实机 Bug：8 张无缝紧挨白牌（总宽 888px），但底部 '8/8' 被误识成 '3/8'
    suits = ["rose", "star", "moon", "feather", "rose", "star", "moon", "feather"]
    suit_bgr = {
        "star": (205, 95, 25),
        "moon": (42, 195, 232),
        "feather": (150, 190, 45),
        "rose": (55, 48, 200),
    }
    canvas = np.full((1080, 1920, 3), (38, 28, 24), dtype=np.uint8)
    card_w, card_h = 111, 174
    start_x = 526
    base_y = 804
    for i, suit in enumerate(suits):
        x0 = start_x + i * card_w
        cv2.rectangle(canvas, (x0, base_y), (x0 + card_w, base_y + card_h), (248, 248, 246), -1)
        cv2.circle(canvas, (x0 + card_w // 2, base_y + int(card_h * 0.56)), 26, suit_bgr[suit], -1)

    ocr_bad_cnt = _FakeOcr({_roi_key("hud_hand_count"): [_ocr_box("3/8", 960, 1005)]})
    seq = iter([14, 13, 12, 11, 9, 8, 6, 3])
    cards = detect_hand_cards(canvas, ocr=ocr_bad_cnt, rank_matcher=lambda _p: (next(seq), 0.99))
    # 物理宽度校验必须拒绝错误的 3，按标准单卡宽切出完整 8 张牌
    assert len(cards) == 8
    assert [c.card.suit for c in cards] == suits


def test_shop_filters_out_banner_title_and_solver_discards_two_junk_cards():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    card0_roi = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[0])
    ocr = _FakeOcr({
        _roi_key("shop_clues"): [_ocr_box("20", 384, 58)],
        card0_roi: [_ocr_box("桌边服务", 640, 230), _ocr_box("耳语者", 640, 280), _ocr_box("打出同花时+4可信度", 640, 360), _ocr_box("6 购买", 640, 470)],
    })
    offers, clues = parse_shop_offers(img, ocr)
    assert clues == 20
    assert len(offers) == 1
    assert offers[0].name == "耳语者"

    # 仅剩 2 张低牌且还有免费弃牌、分数远低于目标时，应能弃牌而不是强行打出
    two_junk = [_c(10, "star"), _c(4, "moon")]
    st = TableState(my_score=0, target_score=300, plays_left=3, discards_left=2)
    rec = recommend_action(two_junk, DeckTracker(), st)
    assert rec.action == "discard"
    assert len(rec.indices) >= 1


def test_auto_advance_char_progress_victory_and_switch_character():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # 1) 角色页已通关 3/8 -> 自动定位下一关难度 IV 并点「挑战」
    ocr_char_unlocked = _FakeOcr({
        _roi_key("stage_footer"): [_ocr_box("挑战", 1680, 945), _ocr_box("已通关3/8", 1680, 990)],
        _roi_key("char_select_left"): [_ocr_box("秘密交易", 170, 970)],
    })
    assert parse_char_progress(img, ocr_char_unlocked) == (3, 8)
    backend1 = DryRunInput()
    ctx1 = BotContext(_StaticSource(img), ocr=ocr_char_unlocked, input_backend=backend1, dry_run=True)
    msg1 = run_redvine(ctx1, RedvineConfig(auto_advance=True, difficulty=1))
    assert "难度 IV" in msg1

    # 2) 未解锁角色页 -> 识别为 character_select 且自动按 E 切下一角色
    ocr_char_locked = _FakeOcr({
        _roi_key("char_select_left"): [_ocr_box("秘密交易", 170, 970)],
        _roi_key("stage_footer"): [_ocr_box("知名度4级且通关红蔷薇难度V", 1680, 945)],
    })
    assert detect_redvine_page(img, ocr_char_locked).page == "character_select"
    backend2 = DryRunInput()
    ctx2 = BotContext(_StaticSource(img), ocr=ocr_char_locked, input_backend=backend2, dry_run=True)
    msg2 = run_redvine(ctx2, RedvineConfig(auto_advance=True))
    assert "切换下一角色" in msg2
    assert any(a["kind"] == "press" and str(a["key"]).lower() == "e" for a in backend2.actions)

    # 3) 结算页通关 -> 领奖并退回选关页推进难度 IV；结算页失败 -> 安全停止
    ocr_win = _FakeOcr({
        _roi_key("result_tickets"): [_ocr_box("200/300+", 1800, 60)],
        _roi_key("result_center"): [_ocr_box("竞秘成功", 960, 200)],
        _roi_key("result_footer"): [
            _ocr_box("消耗：40", 1310, 935),
            _ocr_box("退出", 625, 985),
            _ocr_box("重新挑战", 975, 985),
            _ocr_box("领取奖励", 1310, 985),
        ],
    })
    assert is_result_victory(img, ocr_win) is True
    backend3 = DryRunInput()
    ctx3 = BotContext(_StaticSource(img), ocr=ocr_win, input_backend=backend3, dry_run=True)
    msg3 = run_redvine(ctx3, RedvineConfig(auto_advance=True, difficulty=3, loops=1))
    assert "难度 IV" in msg3
    click_pts = [(a["x"], a["y"]) for a in backend3.actions if a["kind"] == "click"]
    assert (1310, 985) in click_pts  # 领取奖励
    assert (625, 985) in click_pts   # 退出回选关页，而不是点重新挑战 (975, 985)
    assert (975, 985) not in click_pts

    ocr_fail = _FakeOcr({
        _roi_key("result_tickets"): [_ocr_box("200/300+", 1800, 60)],
        _roi_key("result_center"): [_ocr_box("竞秘失败", 960, 200)],
        _roi_key("result_footer"): [
            _ocr_box("消耗：5", 1310, 935),
            _ocr_box("退出", 625, 985),
            _ocr_box("重新挑战", 975, 985),
            _ocr_box("领取奖励", 1310, 985),
        ],
    })
    assert is_result_victory(img, ocr_fail) is False
    backend4 = DryRunInput()
    ctx4 = BotContext(_StaticSource(img), ocr=ocr_fail, input_backend=backend4, dry_run=True)
    msg4 = run_redvine(ctx4, RedvineConfig(auto_advance=True, difficulty=4))
    assert "挑战失败" in msg4


def test_teleport_landing_walks_forward_before_retry_f():
    from svhp.tasks import nav as nav_mod

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    clock = {"t": 0.0}

    def _sleep(dt: float) -> None:
        clock["t"] += dt

    class _WalkSeqSource:
        def __init__(self) -> None:
            self.step = 0

        def grab(self) -> CapturedFrame:
            self.step += 1
            return CapturedFrame(
                image=img,
                client_image=img,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    src = _WalkSeqSource()
    hud_roi = tuple(round(float(v), 4) for v in nav_mod.ROI_HUD_KEYS)

    class _WalkOcr:
        def read(self, image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
            if roi is None:
                return []
            key = tuple(round(float(v), 4) for v in roi)
            if src.step <= 1 and key == _roi_key("map_teleport"):
                return [_ocr_box("快速移动", 1620, 985)]
            # 落地后前几帧停在大世界 HUD（距离牌桌太远，第 1 次按 F 进不去，需往前走 W）
            if 2 <= src.step <= 7:
                if key == hud_roi:
                    return [_ocr_box("功能轮盘", 1800, 960), _ocr_box("冲刺", 1820, 910)]
                if key == _roi_key("world_beacon"):
                    return [_ocr_box("红藤秘弈", 940, 310)]
            if src.step >= 8 and key == _roi_key("stage_footer"):
                return [_ocr_box("挑战", 1680, 945)]
            return []

    backend = DryRunInput()
    ctx = BotContext(src, ocr=_WalkOcr(), input_backend=backend, dry_run=False, sleep_fn=_sleep, clock_fn=lambda: clock["t"])
    assert _navigate_from_world(ctx, RedvineConfig(entry_mode="world"), teleport_timeout_s=15.0) is True
    # 必须触发了往前走 W（key_down + key_up）并按了 F
    assert any(a["kind"] == "key_down" and str(a["key"]).lower() == "w" for a in backend.actions)
    assert any(a["kind"] == "key_up" and str(a["key"]).lower() == "w" for a in backend.actions)
    assert any(a["kind"] == "press" and str(a["key"]).lower() == "f" for a in backend.actions)


def test_skip_endless_redvine_clicks_settle_button():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _FakeOcr({
        _roi_key("banner_center"): [_ocr_box("竞秘成功", 260, 520), _ocr_box("回合12/12", 260, 570)],
        _roi_key("banner_footer"): [_ocr_box("结算", 560, 940), _ocr_box("红藤尽头", 1180, 940)],
    })
    res = detect_redvine_page(img, ocr)
    assert res.page == "round_banner"
    assert "settle" in res.buttons
    assert "endless" in res.buttons

    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(auto_advance=True))
    assert "结算" in msg
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 必须点「结算」(560, 940)，绝不点「红藤尽头」(1180, 940)
    assert (560, 940) in click_pts
    assert (1180, 940) not in click_pts


def test_wax_seal_instruction_and_auto_use():
    inst_hold = parse_wax_instruction("熄迹", "为1张选定传闻添加蛰伏印记（此传闻留在手牌中时，x1.5可信度）")
    assert inst_hold.need_cards == 1
    assert inst_hold.effect_kind == "hold_buff"
    assert inst_hold.target_mode == "hold_keep"

    inst_play = parse_wax_instruction("愉悦", "为1张选定传闻添加愉悦效果，打出计分时+4可信度")
    assert inst_play.need_cards == 1
    assert inst_play.effect_kind == "play_buff"
    assert inst_play.target_mode == "highest"

    inst_stone = parse_wax_instruction("混沌", "为1张选定传闻添加混沌印记（无点数与花色，+50传闻）")
    assert inst_stone.need_cards == 1
    assert inst_stone.effect_kind == "stone_transform"
    assert inst_stone.target_mode == "lowest"

    inst_destroy = parse_wax_instruction("衰变", "摧毁选定的2张传闻")
    assert inst_destroy.need_cards == 2
    assert inst_destroy.effect_kind == "destroy"
    assert inst_destroy.target_mode == "lowest"

    inst_suit = parse_wax_instruction("炼金", "将选定的3张牌变为玫瑰花色")
    assert inst_suit.need_cards == 3
    assert inst_suit.effect_kind == "suit_convert"
    assert inst_suit.target_mode == "non_suit"
    assert inst_suit.target_suit == "rose"

    # 1) 牌桌点击火漆弹窗「使用」（不提前选牌，切入专属选牌页）
    canvas = _synth_hand_canvas(["star", "moon", "rose"])
    ocr_pop = _FakeOcr({
        _roi_key("wax_popup"): [
            _ocr_box("熄迹", 1380, 380),
            _ocr_box("为1张选定传闻添加蛰伏印记", 1380, 445),
            _ocr_box("使用", 1570, 405),
            _ocr_box("出售", 1620, 345),
        ],
    })
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(canvas), ocr=ocr_pop, input_backend=backend, dry_run=False, **_fast_time_kwargs())
    ctx.grab()
    st = TableState(wax_used=1, wax_cap=2)
    used = _try_use_wax_seals(ctx, st)
    assert used is not None
    assert used.effect_kind == "hold_buff"
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (1570, 405) in click_pts
    assert (1620, 345) not in click_pts

    # 2) 火漆专属选牌确认页（wax_select）：识别提示文案 -> 选最高牌 A -> 点击「确认」
    wax_canvas = np.full((1080, 1920, 3), (38, 28, 24), dtype=np.uint8)
    suit_bgr = {"star": (205, 95, 25), "moon": (42, 195, 232), "rose": (55, 48, 200)}
    for i, s in enumerate(("star", "moon", "rose")):
        x0 = 760 + i * 130
        cv2.rectangle(wax_canvas, (x0, 756), (x0 + 110, 930), (248, 248, 246), -1)
        cv2.circle(wax_canvas, (x0 + 55, 850), 26, suit_bgr[s], -1)

    ocr_sel = _FakeOcr({
        _roi_key("wax_select_footer"): [_ocr_box("取消", 710, 988), _ocr_box("确认", 1210, 988)],
        _roi_key("wax_select_prompt"): [_ocr_box("为1张选定传闻添加愉悦效果", 960, 615)],
        _roi_key("hud_hand_count"): [_ocr_box("3/8", 960, 1005)],
    })
    assert detect_redvine_page(wax_canvas, ocr_sel).page == "wax_select"
    seq = iter([14, 7, 3])
    backend2 = DryRunInput()
    ctx2 = BotContext(_StaticSource(wax_canvas), ocr=ocr_sel, input_backend=backend2, dry_run=True)
    msg = run_redvine(ctx2, RedvineConfig(), rank_matcher=lambda _p: (next(seq), 0.99))
    assert "火漆选牌" in msg
    assert "确认" in msg
    sel_clicks = [(a["x"], a["y"]) for a in backend2.actions if a["kind"] == "click"]
    # 第 1 下选中最高牌 A (x=815)，第 2 下点击「确认」(1210, 988)，绝不点「取消」(710, 988)
    assert len(sel_clicks) == 2
    assert abs(sel_clicks[0][0] - 815) <= 6
    assert sel_clicks[1] == (1210, 988)


def test_informant_scan_and_prune_only_weak_common_when_full():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 评分检验：普通低传闻 < 4.5 可出售，乘算或史诗绝不出售
    weak_eff = parse_informant_effect("弃子之冠", "计分时，每有1张不计分的传闻+20传闻")
    strong_eff = parse_informant_effect("魅影", "打出同花时×1.5可信度")
    assert score_owned_informant(weak_eff, rarity_text="普通") < 4.5
    assert score_owned_informant(strong_eff, rarity_text="稀有") > 20.0

    # 模拟 5/5 满槽：slot 0 是低效普通卡，其余 4 槽是强力乘算/史诗卡
    popups = [
        [_ocr_box("出售", 510, 185), _ocr_box("弃子之冠", 545, 225), _ocr_box("普通", 545, 250), _ocr_box("计分时+20传闻", 545, 310)],
        [_ocr_box("出售", 510, 250), _ocr_box("强卡1", 545, 290), _ocr_box("稀有", 545, 315), _ocr_box("×1.5可信度", 545, 360)],
        [_ocr_box("出售", 510, 310), _ocr_box("强卡2", 545, 350), _ocr_box("史诗", 545, 375), _ocr_box("+10传闻", 545, 420)],
        [_ocr_box("出售", 510, 370), _ocr_box("强卡3", 545, 410), _ocr_box("稀有", 545, 435), _ocr_box("×2可信度", 545, 480)],
        [_ocr_box("出售", 510, 430), _ocr_box("强卡4", 545, 470), _ocr_box("传说", 545, 495), _ocr_box("+50传闻", 545, 540)],
        # 第 6 次抓帧：回点 slot 0 执行出售
        [_ocr_box("出售", 510, 185), _ocr_box("弃子之冠", 545, 225), _ocr_box("普通", 545, 250), _ocr_box("计分时+20传闻", 545, 310)],
    ]

    class _PopupOcr:
        def __init__(self) -> None:
            self.idx = 0

        def read(self, image, *, roi=None, use_cache=None):
            if roi is not None and tuple(round(float(v), 4) for v in roi) == _roi_key("informant_popup"):
                res = popups[min(self.idx, len(popups) - 1)]
                self.idx += 1
                return list(res)
            return []

    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=_PopupOcr(), input_backend=backend, dry_run=False, **_fast_time_kwargs())
    ctx.grab()
    st = TableState(informants_used=5, informants_cap=5, clues=20)
    kept, sold = _scan_and_prune_informants(ctx, st, allow_sell=True)
    assert sold is True
    assert len(kept) == 4
    assert all(e.name != "弃子之冠" for e in kept)
    # 必须点击了 slot 0 的出售按钮 (510, 185)
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (510, 185) in click_pts


def test_stage_select_resumes_in_progress_game_and_syncs_difficulty():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _FakeOcr({
        _roi_key("stage_footer"): [
            _ocr_box("当前进度5/12", 1667, 920),
            _ocr_box("结算", 1558, 990),
            _ocr_box("继续游戏", 1778, 988),
        ],
        _roi_key("stage_selected_diff"): [_ocr_box("圆桌小厅", 1508, 128), _ocr_box("难度V", 1488, 158)],
    })
    assert parse_stage_selected_difficulty(img, ocr) == 5
    res = detect_redvine_page(img, ocr)
    assert res.page == "stage_select"
    assert "resume" in res.buttons
    assert "settle" in res.buttons

    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(auto_advance=True, difficulty=1))
    assert "继续游戏" in msg
    assert "难度 V" in msg
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 必须点「继续游戏」(1778, 988)，绝不点「结算」(1558, 990) 放弃进度
    assert click_pts == [(1778, 988)]


def test_five_selected_cards_detection_and_no_wasted_flush_discard():
    # 1) 8 张牌同时选中 5 张（如 5 张同花），未选中基线不得落进选中牌高度导致全部翻转为 False
    suits = ["feather", "feather", "feather", "feather", "feather", "moon", "star", "rose"]
    canvas_5sel = _synth_hand_canvas(suits, selected_indices={0, 1, 2, 3, 4})
    slots = detect_card_slots(canvas_5sel)
    assert len(slots) == 8
    assert {i for i, s in enumerate(slots) if s[3]} == {0, 1, 2, 3, 4}

    # 2) 手里已有 5 张现成同花时，哪怕目标分很高(16000)也应直接打出同花，绝不浪费弃牌去“补高同花”
    hand = [
        _c(11, "moon"), _c(11, "feather"), _c(9, "feather"), _c(8, "feather"),
        _c(7, "moon"), _c(7, "feather"), _c(6, "star"), _c(2, "feather"),
    ]
    st = TableState(my_score=0, target_score=16000, plays_left=4, discards_left=2)
    rec = recommend_action(hand, DeckTracker(), st)
    assert rec.action == "play"
    assert rec.hand_type == "flush"
    assert len(rec.indices) == 5

    # 3) 火漆中文数字解析
    assert parse_wax_instruction("炼金", "将两张选定传闻变为玫瑰花色").need_cards == 2
    assert parse_wax_instruction("衰变", "摧毁最多三张传闻").need_cards == 3

    # 4) 实机选牌核验：模拟第 1 次选牌漏点 1 张，核验逻辑必须自动纠偏补选该槽位
    c_none = _synth_hand_canvas(suits, selected_indices=set())
    c_partial = _synth_hand_canvas(suits, selected_indices={0, 1, 2, 3})  # 漏选了槽位 4
    c_full = _synth_hand_canvas(suits, selected_indices={0, 1, 2, 3, 4})
    seq = iter([14, 13, 12, 11, 9, 7, 6, 3])
    hc_list = detect_hand_cards(c_none, rank_matcher=lambda _p: (next(seq), 0.99))
    backend = DryRunInput()
    ctx = BotContext(
        _SeqSource([c_none, c_partial, c_full]),
        ocr=_FakeOcr(),
        input_backend=backend,
        dry_run=False,
        **_fast_time_kwargs(),
    )
    f0 = ctx.grab()
    ok = _select_and_verify_cards(
        ctx,
        f0,
        hc_list,
        (0, 1, 2, 3, 4),
        {},
        hand_roi=REDVINE_ROIS["hand_area"],
    )
    assert ok is True
    # 前 5 下为初选 0..4，第 6 下为纠偏补选漏掉的槽位 4
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert len(click_pts) == 6
    assert abs(click_pts[-1][0] - hc_list[4].center[0]) <= 3


def test_two_stage_victory_result_claim_then_exit_without_double_count():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 阶段 1：图 1 胜利领奖页（仅含「跳过 / 领取奖励」，无退出/重开）
    stage1_map = {
        _roi_key("result_tickets"): [_ocr_box("118/300+", 1800, 60)],
        _roi_key("result_center"): [_ocr_box("竞秘成功", 960, 200), _ocr_box("15/15", 960, 580)],
        _roi_key("result_footer"): [
            _ocr_box("消耗：75", 1214, 935),
            _ocr_box("跳过", 706, 990),
            _ocr_box("领取奖励", 1214, 990),
        ],
    }
    # 阶段 2：领完奖后的终结页（仅含「退出 / 重新挑战」，无领取/跳过）
    stage2_map = {
        _roi_key("result_footer"): [
            _ocr_box("退出", 625, 990),
            _ocr_box("重新挑战", 1214, 990),
        ],
    }
    # 阶段 3：回到选关页，验证自动闯关推进到了难度 VI（而非重复 +1 跳到 VII）
    stage3_map = {
        _roi_key("stage_tickets"): [_ocr_box("43/300", 1689, 61)],
        _roi_key("stage_footer"): [_ocr_box("5/次", 1856, 782), _ocr_box("开始竞秘", 1668, 988)],
    }

    # 先验证单帧识别：阶段 2 仅「退出 + 重新挑战」必须识别为 result_claim
    res2 = detect_redvine_page(img, _FakeOcr(stage2_map))
    assert res2.page == "result_claim"
    assert "exit" in res2.buttons and "retry" in res2.buttons

    class _ThreeStageOcr:
        def __init__(self) -> None:
            self.stage = 1

        def read(self, image, *, roi=None, use_cache=None):
            if roi is None:
                return []
            key = tuple(round(float(v), 4) for v in roi)
            m = stage1_map if self.stage == 1 else (stage2_map if self.stage == 2 else stage3_map)
            return list(m.get(key, []))

    ocr = _ThreeStageOcr()

    class _AdvancingBackend(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if (x, y) == (1214, 990) and ocr.stage == 1:
                ocr.stage = 2
            elif (x, y) == (625, 990) and ocr.stage == 2:
                ocr.stage = 3

    backend = _AdvancingBackend()
    ctx = BotContext(_StaticSource(img), ocr=ocr, input_backend=backend, dry_run=False, **_fast_time_kwargs())
    with pytest.raises(StopRequested):
        # 跑 3 步：领奖 -> 退出 -> 选难度 VI + 开始竞秘（然后触发 max_steps=3 安全退出）
        run_redvine(ctx, RedvineConfig(auto_advance=True, difficulty=5, claim_rewards=True), max_steps=3, single_step=False)

    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (1214, 990) in click_pts  # 阶段 1 点「领取奖励」
    assert (625, 990) in click_pts   # 阶段 2 点「退出」
    # 阶段 3 必须点击难度 VI (index=5) 的左侧坐标，而非重复 +1 跳到难度 VII
    exp_x = int(round(STAGE_DIFFICULTY_POINTS[5][0] * 1920))
    exp_y = int(round(STAGE_DIFFICULTY_POINTS[5][1] * 1080))
    assert any(abs(px - exp_x) <= 5 and abs(py - exp_y) <= 5 for px, py in click_pts)


def test_shop_card_with_round_start_text_is_not_misclassified_as_banner():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 还原图 2 实机 Bug：商店卡「混沌召唤」描述含「回合开始时，增加1张混沌印记传闻到牌组中」
    ocr = _FakeOcr({
        _roi_key("banner_center"): [_ocr_box("回合开始时，增加1张混沌印记传闻到牌组", 760, 340)],
        _roi_key("shop_title"): [_ocr_box("桌边服务", 510, 250)],
        _roi_key("shop_footer"): [_ocr_box("更换", 748, 968), _ocr_box("下一回合", 1205, 967)],
    })
    res = detect_redvine_page(img, ocr)
    assert res.page == "shop"
    assert "next_round" in res.buttons

    # 即使没有 shop_title / shop_footer，长句「回合开始时...」也不得触发精确匹配的 round_banner
    ocr_only_desc = _FakeOcr({
        _roi_key("banner_center"): [_ocr_box("回合开始时，增加1张混沌印记传闻到牌组", 760, 340)],
    })
    assert detect_redvine_page(img, ocr_only_desc).page == "unknown"


def test_twelve_hand_types_full_house_beats_two_pair_and_drink_upgrade():
    # 1) 高阶隐藏牌型：五条 / 同花葫芦 / 同花五条
    assert classify_hand([_c(14, "rose")] * 5).hand_type == "flush_five"
    assert classify_hand([_c(13, "star"), _c(13, "star"), _c(13, "star"), _c(9, "star"), _c(9, "star")]).hand_type == "flush_house"
    assert classify_hand([_c(12, "star"), _c(12, "moon"), _c(12, "feather"), _c(12, "rose"), _c(12, "star")]).hand_type == "five_of_a_kind"

    # 2) 手牌同时可组「三二互补（葫芦）」与「双发（两对）」时，必选三二互补而非低分双发
    hand = [
        _c(11, "star"), _c(11, "moon"), _c(11, "rose"),
        _c(7, "feather"), _c(7, "moon"),
        _c(4, "star"), _c(3, "rose"), _c(2, "feather"),
    ]
    st = TableState(my_score=0, target_score=2000, plays_left=2, discards_left=2)
    rec = recommend_action(hand, DeckTracker(), st)
    assert rec.action == "play"
    assert rec.hand_type == "full_house"
    assert len(rec.indices) == 5

    # 3) 两对（双发）面对高分缺口且有弃牌时，优先弃掉无用杂牌冲三二互补（葫芦）
    two_pair_hand = [
        _c(13, "star"), _c(13, "moon"), _c(9, "feather"), _c(9, "rose"),
        _c(5, "star"), _c(4, "moon"), _c(3, "feather"), _c(2, "rose"),
    ]
    rec_tp = recommend_action(two_pair_hand, DeckTracker(), TableState(my_score=0, target_score=900, plays_left=3, discards_left=2))
    assert rec_tp.action == "discard"
    assert "三二互补" in rec_tp.hand_name

    # 4) 商店饮品升级解析（含官方牌型别称「连环」「三二互补」「同族」「双发」）
    assert parse_drink_upgrade("五月拉格", "提升连环等级，+30传闻+3可信度") == ("straight", 30, 3.0)
    assert parse_drink_upgrade("红藤特调", "提升三二互补等级，+25传闻+2可信度") == ("full_house", 25, 2.0)
    assert parse_drink_upgrade("双子气泡", "提升双发等级，+20传闻+1可信度") == ("two_pair", 20, 1.0)

    # 5) 孤立 '1' 不得再误映射成 A(14)，防止把 J/10 误识拆散三二互补
    assert parse_rank("1") is None


def test_verify_selection_single_extra_cancels_one_card_without_hitting_reset():
    suits = ["star", "moon", "feather", "rose", "star", "moon", "feather", "rose"]
    c_none = _synth_hand_canvas(suits, selected_indices=set())
    # 目标选 {0,1,2,3,4}，但假定核验帧多弹起了 1 张槽位 5
    c_one_extra = _synth_hand_canvas(suits, selected_indices={0, 1, 2, 3, 4, 5})
    c_fixed = _synth_hand_canvas(suits, selected_indices={0, 1, 2, 3, 4})

    seq = iter([11, 11, 11, 7, 7, 5, 4, 2])
    hc_list = detect_hand_cards(c_none, rank_matcher=lambda _p: (next(seq), 0.99))
    reset_btn = _ocr_box("重置", 353, 810)
    from svhp.vision import MatchResult
    buttons = {"reset": MatchResult("重置", 0.99, reset_btn.center, (328, 795, 378, 826), "ocr")}

    backend = DryRunInput()
    ctx = BotContext(
        _SeqSource([c_none, c_one_extra, c_fixed]),
        ocr=_FakeOcr(),
        input_backend=backend,
        dry_run=False,
        **_fast_time_kwargs(),
    )
    f0 = ctx.grab()
    ok = _select_and_verify_cards(ctx, f0, hc_list, (0, 1, 2, 3, 4), buttons, hand_roi=REDVINE_ROIS["hand_area"])
    assert ok is True
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 绝不能点击「重置」(353, 810) 把 5 张牌全放下，只能单点取消多余的槽位 5
    assert (353, 810) not in click_pts
    assert abs(click_pts[-1][0] - hc_list[5].center[0]) <= 3


def test_bright_play_button_above_hand_does_not_pollute_selection():
    """回归实机 Bug：选中牌后上方「出牌」按钮亮米白延伸至 y≈739，绝不得把下方未选中槽位 5/6 误判为弹起。"""
    suits = ["rose", "star", "feather", "star", "moon", "moon", "rose", "feather"]
    canvas = _synth_hand_canvas(suits, selected_indices={0, 1, 2, 3, 4})
    # 在槽位 5、6 正上方 hand_area 顶缘绘制亮米白按钮残边（y=732..740）
    cv2.rectangle(canvas, (1060, 728), (1380, 742), (240, 236, 224), thickness=-1)

    slots = detect_card_slots(canvas, expected_count=8)
    assert len(slots) == 8
    selected = {i for i, s in enumerate(slots) if s[3]}
    assert selected == {0, 1, 2, 3, 4}
    # 槽位 5、6 顶边仍应紧贴真实未选中牌顶（y≈804），绝不能被按钮拉到 732
    assert slots[5][0][1] >= 795
    assert slots[6][0][1] >= 795


def test_seven_visible_cards_not_forced_into_eight_misaligned_slices():
    """回归实机 Bug：边缘 1 张牌缺席导致仅 7 张白牌连通（777px）时，绝不得被 expected_count=8 硬切成 8 份 97px 切偏点数。"""
    suits = ["rose", "star", "moon", "feather", "rose", "star", "moon"]
    suit_bgr = {
        "star": (205, 95, 25),
        "moon": (42, 195, 232),
        "feather": (150, 190, 45),
        "rose": (55, 48, 200),
    }
    canvas = np.full((1080, 1920, 3), (38, 28, 24), dtype=np.uint8)
    card_w, card_h = 111, 174
    start_x = 637
    base_y = 804
    for i, suit in enumerate(suits):
        x0 = start_x + i * card_w
        cv2.rectangle(canvas, (x0, base_y), (x0 + card_w, base_y + card_h), (248, 248, 246), -1)
        cv2.circle(canvas, (x0 + card_w // 2, base_y + int(card_h * 0.56)), 26, suit_bgr[suit], -1)

    slots = detect_card_slots(canvas, expected_count=8)
    assert len(slots) == 7
    assert [s[1] for s in slots] == suits


def test_verify_selection_reset_refreshes_card_coordinates_before_reselect():
    """回归实机 Bug：多选 >=2 张触发「重置」后，必须重新抓帧使用牌落回后的新 y 坐标补选，绝不复用重置前弹起 y。"""
    suits = ["star", "moon", "feather", "rose", "star", "moon", "feather", "rose"]
    c_none = _synth_hand_canvas(suits, selected_indices=set())
    # 模拟多弹起了 3 张非目标牌（目标为 {0, 7}，实际弹起 {0, 2, 5, 6, 7}）
    c_wrong = _synth_hand_canvas(suits, selected_indices={0, 2, 5, 6, 7})
    c_after_reset = _synth_hand_canvas(suits, selected_indices=set())
    c_fixed = _synth_hand_canvas(suits, selected_indices={0, 7})

    seq = iter([14, 10, 9, 8, 7, 6, 5, 14])
    hc_list = detect_hand_cards(c_none, rank_matcher=lambda _p: (next(seq), 0.99))
    from svhp.vision import MatchResult
    reset_btn = _ocr_box("重置", 354, 811)
    buttons = {"reset": MatchResult("重置", 0.99, reset_btn.center, (328, 795, 380, 826), "ocr")}

    backend = DryRunInput()
    ctx = BotContext(
        _SeqSource([c_none, c_wrong, c_after_reset, c_fixed]),
        ocr=_FakeOcr(),
        input_backend=backend,
        dry_run=False,
        **_fast_time_kwargs(),
    )
    f0 = ctx.grab()
    ok = _select_and_verify_cards(ctx, f0, hc_list, (0, 7), buttons, hand_roi=REDVINE_ROIS["hand_area"])
    assert ok is True
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    # 点击序列：初选(0, 7) -> 重置(354, 811) -> 补选(0, 7)，且补选 y 必须是落回桌面后的中心 y≈891（非弹起态 y≈847）
    assert (354, 811) in click_pts
    reselect_pts = click_pts[click_pts.index((354, 811)) + 1 :]
    assert len(reselect_pts) == 2
    assert all(abs(pt[1] - hc_list[0].center[1]) <= 4 for pt in reselect_pts)


def test_real_log_hands_prefer_straight_and_flush_over_upgraded_one_pair():
    """回归实机日志两手牌：即使成对升级过 1 次，手里有顺子/5张同花也必须打出大牌型而非成对。"""
    st = TableState(my_score=0, target_score=1100, plays_left=2, discards_left=0)
    st.apply_drink_upgrade("one_pair", add_rumor=15, add_cred=1.0)

    # 日志 12:53:38：[✿A, ❦10, ☾9, ☾8, ❦7, ✿6, ✦6] -> 必打 10-9-8-7-6 顺子
    hand1 = [
        _c(14, "rose"), _c(10, "feather"), _c(9, "moon"), _c(8, "moon"),
        _c(7, "feather"), _c(6, "rose"), _c(6, "star"),
    ]
    rec1 = recommend_action(hand1, DeckTracker(), st)
    assert rec1.action == "play"
    assert rec1.hand_type == "straight"

    # 日志 12:53:47：[✿A, ✦A, ✿J, ✿10, ❦10, ✿9, ✿4] -> 必打 5 张玫瑰同花
    hand2 = [
        _c(14, "rose"), _c(14, "star"), _c(11, "rose"), _c(10, "rose"),
        _c(10, "feather"), _c(9, "rose"), _c(4, "rose"),
    ]
    rec2 = recommend_action(hand2, DeckTracker(), st)
    assert rec2.action == "play"
    assert rec2.hand_type == "flush"
    assert len(rec2.indices) == 5


def _synth_shingled_hand(suits: list[str], *, total_w: int = 900, card_w: int = 111) -> np.ndarray:
    """合成 N>=9 张叠瓦式手牌（前 N-1 张等距露出 pitch，最后 1 张露出完整牌宽，且每张左上角画黑字块）。"""
    canvas = np.full((1080, 1920, 3), (38, 28, 24), dtype=np.uint8)
    suit_bgr = {
        "star": (205, 95, 25),
        "moon": (42, 195, 232),
        "feather": (150, 190, 45),
        "rose": (55, 48, 200),
    }
    n = len(suits)
    pitch = (total_w - card_w) / float(max(1, n - 1))
    start_x = (1920 - total_w) // 2
    base_y, card_h = 804, 174
    for i, suit in enumerate(suits):
        x0 = start_x + int(round(i * pitch))
        x1 = x0 + card_w
        cv2.rectangle(canvas, (x0, base_y), (x1, base_y + card_h), (248, 248, 246), -1)
        cv2.rectangle(canvas, (x0, base_y), (x1, base_y + card_h), (175, 175, 175), 1)
        # 左上角深黑模拟点数墨迹块（供纯视觉锚点检测与角标裁剪）
        cv2.rectangle(canvas, (x0 + 8, base_y + 8), (x0 + 28, base_y + 32), (22, 22, 22), -1)
        # 左中花色圆块（确保叠瓦窄条下仍可见）
        cx = x0 + min(card_w // 2, max(24, int(pitch * 0.55)))
        cv2.circle(canvas, (cx, base_y + int(card_h * 0.56)), 18, suit_bgr[suit], -1)
    return canvas


def test_generic_shingled_hand_supports_9_12_and_15_cards():
    """验证通用叠瓦式手牌识别模块可稳定处理 9/12/15 张手牌（含已知 N/M 与无 N/M 视觉锚点兜底）。"""
    base = ["moon", "star", "feather", "rose"]
    for n in (9, 12, 15):
        suits = [base[i % 4] for i in range(n)]
        canvas = _synth_shingled_hand(suits)
        # 1) 传入底部 N/N
        slots = detect_card_slots(canvas, expected_count=n)
        assert len(slots) == n
        assert [s[1] for s in slots] == suits
        # 2) 不传 expected_count，依赖纯视觉顶部点数锚点自动发现叠瓦张数
        slots_auto = detect_card_slots(canvas, expected_count=None)
        assert len(slots_auto) == n
        assert [s[1] for s in slots_auto] == suits


def test_advisor_overlay_dpi_geometry_inside_game_window_and_display_modes(tmp_path: Path):
    """验证高 DPI 下浮窗始终落在游戏窗口内部、支持拖动相对坐标与 4 种推荐显示风格。"""
    # 模拟 150% DPI 缩放：游戏窗口物理矩形 origin=(300, 120), size=(1920, 1080) -> 逻辑 (200, 80, 1280, 720)
    gx, gy, gw, gh = compute_advisor_geometry(
        (300, 120),
        (1920, 1080),
        overlay_size=(392, 244),
        dpr=1.5,
        rel_pos=None,
        screen_rect=(0, 0, 1706, 960),
    )
    lx, ly, lw, lh = 200, 80, 1280, 720
    assert lx <= gx and gx + gw <= lx + lw
    assert ly <= gy and gy + gh <= ly + lh

    # 拖动到左上角 (0.0, 0.0) 与右下角 (1.0, 1.0) 也严格贴合在游戏客户区内部
    tl = compute_advisor_geometry((300, 120), (1920, 1080), dpr=1.5, rel_pos=(0.0, 0.0))
    br = compute_advisor_geometry((300, 120), (1920, 1080), dpr=1.5, rel_pos=(1.0, 1.0))
    assert tl[0] == lx + 6 and tl[1] == ly + 6
    assert br[0] + br[2] <= lx + lw and br[1] + br[3] <= ly + lh

    # 验证 4 种推荐显示格式（含牌名 Q A J）
    hand = [_c(12, "star"), _c(14, "rose"), _c(11, "moon"), _c(12, "moon"), _c(14, "star")]
    rec = recommend_action(hand, DeckTracker(), TableState(my_score=0, target_score=200, plays_left=3, discards_left=0))
    assert rec.action == "play"
    txt_both = rec.format_targets("both")
    txt_card = rec.format_targets("card")
    txt_rank = rec.format_targets("rank")
    txt_slot = rec.format_targets("slot")
    assert "[" in txt_both and "Q" in txt_both and "A" in txt_both
    assert "[" not in txt_card and "Q" in txt_card and "A" in txt_card
    assert txt_rank.split() == ["Q", "A", "Q", "A"]
    assert txt_slot.startswith("[") and "Q" not in txt_slot

    # 配置持久化往返
    cfg_path = tmp_path / "redvine.json"
    cfg = RedvineConfig(advisor_display="rank", advisor_rel_pos=(0.25, 0.5))
    save_redvine_config(cfg_path, cfg)
    loaded = load_redvine_config(cfg_path)
    assert loaded.advisor_display == "rank"
    assert loaded.advisor_rel_pos == (0.25, 0.5)


def test_zero_discards_protects_straight_skeleton_and_retry_on_fail_option():
    """验证弃牌用光后绝不乱拆顺子骨架凑左右 4 张，且自动闯关失败重试选项按前提联动。"""
    # 1) 弃牌=0，手里有一对 A(左2张) + 10-9-8-7 四张顺子听牌，绝不把 8/7 当废牌垫出去拆毁顺子
    hand = [
        _c(14, "star"), _c(14, "rose"),
        _c(10, "moon"), _c(9, "feather"), _c(8, "star"), _c(7, "moon"),
    ]
    st = TableState(my_score=0, target_score=1200, plays_left=3, discards_left=0)
    rec = recommend_action(hand, DeckTracker(), st)
    assert rec.action == "play"
    assert rec.indices == (0, 1)  # 仅打出 A 对，完整保留 10-9-8-7 顺子听牌骨架

    # 2) 未开启自动闯关时 retry_on_fail 强制失效
    assert RedvineConfig(auto_advance=False, retry_on_fail=True).normalized().retry_on_fail is False

    # 3) 开启自动闯关 + 失败重试：结算失败时直接点击「重新挑战」继续当前关卡，不退出停止
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr_fail = _FakeOcr({
        _roi_key("result_tickets"): [_ocr_box("200/300+", 1800, 60)],
        _roi_key("result_center"): [_ocr_box("竞秘失败", 960, 200)],
        _roi_key("result_footer"): [
            _ocr_box("消耗：5", 1310, 935),
            _ocr_box("退出", 625, 985),
            _ocr_box("重新挑战", 975, 985),
            _ocr_box("领取奖励", 1310, 985),
        ],
    })
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=ocr_fail, input_backend=backend, dry_run=True)
    msg = run_redvine(ctx, RedvineConfig(auto_advance=True, retry_on_fail=True, difficulty=4))
    assert "继续挑战难度 IV" in msg
    click_pts = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (975, 985) in click_pts  # 点击「重新挑战」
    assert (625, 985) not in click_pts  # 不点「退出」停止


def test_stone_marble_card_scoring_and_wax_timing_protection():
    """验证银灰无面混沌牌随牌型必计分 +50 传闻、绝不被弃，且火漆按效果择机使用、强化牌受保护不被弃。"""
    stone = Card(rank=2, suit="star", enhancement="stone", bonus_chips=50)
    assert stone.is_stone is True
    assert stone.label == "❖混沌"

    # 1) 4 张两对 + 1 张混沌牌 = 5 张：仍判两对，且混沌牌计分 +50 传闻（显著高于仅打 4 张两对）
    hand = [
        _c(14, "rose"), _c(14, "feather"), stone,
        _c(11, "rose"), _c(10, "feather"), _c(8, "moon"),
        _c(2, "star"), _c(2, "feather"),
    ]
    st = TableState(my_score=1160, target_score=3500, plays_left=3, discards_left=0)
    rec = recommend_action(hand, DeckTracker(), st)
    assert rec.action == "play"
    assert rec.hand_type == "two_pair"
    assert 2 in rec.indices  # 自动带上槽位 3 的混沌牌凑 5 张吃满 +50 传闻
    assert len(rec.indices) == 5

    # 2) 火漆强化后的牌进入 protected_discard_keys 后，弃牌绝不能把它弃掉
    disc_hand = [
        _c(14, "rose"), _c(5, "star"), _c(7, "star"), _c(9, "star"),
        _c(11, "star"), _c(3, "moon"), _c(4, "feather"),
    ]
    rec_disc = recommend_action(
        disc_hand,
        DeckTracker(),
        TableState(my_score=0, target_score=1200, plays_left=3, discards_left=2),
        protected_discard_keys={_c(14, "rose").key},
    )
    assert rec_disc.action == "discard"
    assert 0 not in rec_disc.indices  # 刚强化的 ✿A 受保护，绝不被弃掉

    # 3) 火漆择机规则：准备弃牌时不乱用打出强化；永久染色有非目标牌即放行改造牌库；线索加倍存够 >=15 再用
    from svhp.activities.redvine.rules import HandCard
    hc_list = [HandCard(card=c, slot_index=i, rect=(0, 0, 10, 10), center=(5, 5)) for i, c in enumerate(disc_hand)]
    inst_play = parse_wax_instruction("愉悦", "为1张选定传闻添加愉悦效果，打出计分时+4可信度")
    assert _should_use_wax_now(inst_play, hc_list, rec_disc) is False
    inst_suit_snow = parse_wax_instruction("结晶", "将最多3张选定传闻转换为雪花花色")
    assert inst_suit_snow.target_suit == "star"
    assert _should_use_wax_now(inst_suit_snow, hc_list, rec_disc) is True
    inst_suit_rose = parse_wax_instruction("生息", "将最多3张选定传闻转换为蔷薇花色")
    assert inst_suit_rose.target_suit == "rose"
    assert _should_use_wax_now(inst_suit_rose, hc_list, rec_disc) is True  # 永久改牌库并腾出火漆槽
    inst_double = parse_wax_instruction("溢流", "秘密线索数量加倍")
    assert inst_double.effect_kind == "clue_double"
    assert _should_use_wax_now(inst_double, hc_list, rec_disc, clues=4, round_index=3, total_rounds=14) is False
    assert _should_use_wax_now(inst_double, hc_list, rec_disc, clues=18, round_index=3, total_rounds=14) is True
    inst_hold_clue = parse_wax_instruction("枷锁", "为1张选定传闻添加挟持印记（回合结束时留在手牌之中获得3则秘密线索）")
    assert inst_hold_clue.effect_kind == "hold_buff"
    assert inst_hold_clue.target_mode == "hold_keep"


def test_late_game_shop_prioritizes_xmult_saves_slots_and_rerolls():
    """验证中后期构筑策略：3/5 时拒买低效普通卡留槽、见到 ×Mult 乘算必抢、饮品聚焦协同、余钱充裕触发刷新。"""
    weak_common = ShopOffer(0, "路人甲", "打出时+15传闻", price=5, kind="informant")
    xmult_god = ShopOffer(1, "红藤影后", "打出同花时×2.5可信度", price=10, kind="informant")
    high_card_drink = ShopOffer(2, "淡茶", "提升散证等级+1", price=4, kind="drink")
    flush_drink = ShopOffer(3, "玫瑰特调", "提升同花等级+1", price=4, kind="drink")

    # 1) 已有 3/5 知情者，面对垃圾普通卡与单牌饮品，绝不堵槽也不乱花钱，且余钱充裕(24线索)时建议刷新找乘算
    st_mid = TableState(round_index=6, clues=24, informants_used=3, informants_cap=5)
    srec_wait = recommend_shop([weak_common, high_card_drink], 24, st_mid, keep_interest=False)
    assert len(srec_wait.buy_order) == 0
    assert srec_wait.should_reroll is True

    # 2) 一旦刷出 ×2.5 乘算知情者与同花饮品，乘算卡排绝对第一优先购入，低效普通卡仍被拒买
    srec_buy = recommend_shop([weak_common, xmult_god, high_card_drink, flush_drink], 20, st_mid, keep_interest=False)
    bought_names = [o.name for o in srec_buy.buy_order]
    assert bought_names[0] == "红藤影后"
    assert "玫瑰特调" in bought_names
    assert "路人甲" not in bought_names
    assert "淡茶" not in bought_names

    # 3) T0 规则破壁（4张成同族/双花色合并）与重触发知情者在 3/5 槽位时也必须抢购，不被当作普通卡拒买
    rule_breaker = ShopOffer(0, "规则破壁", "同族与连环可由4张传闻组成", price=8, kind="informant")
    retrigger = ShopOffer(1, "重触发", "人物传闻计分时额外触发1次", price=8, kind="informant")
    srec_t0 = recommend_shop([weak_common, rule_breaker, retrigger], 20, st_mid, keep_interest=False)
    t0_names = {o.name for o in srec_t0.buy_order}
    assert "规则破壁" in t0_names
    assert "重触发" in t0_names
    assert "路人甲" not in t0_names

    # 4) 官方稀有度「至高」与成长乘算词条受到高分保护，绝不在满槽时误卖
    supreme_eff = parse_informant_effect("成长乘算", "每摧毁1张人物传闻，获得x0.3可信度")
    assert score_owned_informant(supreme_eff, rarity_text="至高") >= 30.0


def test_shop_strict_priority_informant_then_other_items_then_wax():
    """验证商店严格购买顺位：优先知情者（符合购买权重） -> 其他道具（饮品） -> 最后才买火漆印章。"""
    # 故意把火漆设为高评分低价格（单位线索性价比远高于知情者与饮品），验证依然严格先买知情者、再买饮品、最后买火漆
    wax_cheap = ShopOffer(0, "献身火漆", "为1张选定传闻添加献身印记，x2可信度", price=3, kind="wax")
    drink_mid = ShopOffer(1, "玫瑰特调", "提升同花等级+1", price=4, kind="drink")
    inf_good = ShopOffer(2, "红藤影后", "打出同花时×2.5可信度", price=8, kind="informant")

    st = TableState(round_index=4, clues=20, informants_used=1, informants_cap=5, wax_used=0, wax_cap=2)
    srec_all = recommend_shop([wax_cheap, drink_mid, inf_good], 20, st, keep_interest=False)
    assert [o.kind for o in srec_all.buy_order] == ["informant", "drink", "wax"]

    # 预算恰好 12 线索（够买知情者 8 + 饮品 4，不够再买火漆 3）：必须保住知情者与饮品，绝不能先花 3 块买火漆挤掉饮品或知情者
    srec_tight = recommend_shop([wax_cheap, drink_mid, inf_good], 12, st, keep_interest=False)
    assert [o.kind for o in srec_tight.buy_order] == ["informant", "drink"]

    # 当知情者不符合购买权重（3/5 槽位遇到低效普通知情者）时跳过知情者，按顺位先买饮品、最后买火漆
    weak_inf = ShopOffer(3, "路人甲", "打出时+15传闻", price=4, kind="informant")
    st_mid = TableState(round_index=6, clues=12, informants_used=3, informants_cap=5, wax_used=0, wax_cap=2)
    srec_skip_weak = recommend_shop([wax_cheap, drink_mid, weak_inf], 12, st_mid, keep_interest=False)
    assert [o.kind for o in srec_skip_weak.buy_order] == ["drink", "wax"]


def test_uncertain_informant_effects_do_not_inflate_kill_score():
    """验证概率型/未叠层成长型/苛刻条件型知情者绝不在算牌时虚高误判一击斩杀，但仍支持解析「当前」真实叠加值。"""
    eff_prob = parse_informant_effect("赌徒", "有1/4概率×3可信度")
    eff_unscaled = parse_informant_effect("成长者", "每打出一次成对，这名知情者获得+10可信度")
    eff_cond = parse_informant_effect("背水", "剩余弃牌次数为0时，×3可信度")
    eff_current = parse_informant_effect("已叠层", "每次打出获得+2可信度（当前+6可信度）")

    assert eff_prob.conditional_uncertain is True
    assert eff_unscaled.conditional_uncertain is True
    assert eff_cond.conditional_uncertain is True
    assert eff_current.conditional_uncertain is False
    assert eff_current.add_cred == pytest.approx(6.0)

    two_pair = [_c(10, "moon"), _c(10, "feather"), _c(4, "moon"), _c(4, "star")]
    base_score = score_hand(two_pair, TableState()).total_score
    # 挂上 3 个未验证条件/概率/未叠层知情者，保底得分必须与纯基础分完全一致，绝不虚高到几千分误判斩杀
    safe_score = score_hand(two_pair, TableState(), informants=[eff_prob, eff_unscaled, eff_cond]).total_score
    assert safe_score == base_score

    # 而显式写出「当前+6可信度」的知情者正常计入精确得分
    cur_score = score_hand(two_pair, TableState(), informants=[eff_current]).total_score
    assert cur_score > base_score


def test_retry_on_fail_resets_owned_informants_preventing_ghost_score_inflation():
    """回归实机 Bug（R6/14 两对误算 3276 分）：失败点击「重新挑战」后必须彻底清空上一局知情者，新局 R1 不得携带幽灵倍率。"""
    img = _synth_hand_canvas(["rose", "star", "moon", "feather", "rose", "star", "moon", "feather"])
    ranks = [14, 13, 13, 10, 7, 5, 5, 2]

    # 第 1 帧：R5 商店买下 ×3 乘算知情者 -> 第 2 帧：挑战失败点重新挑战 -> 第 3 帧：新局 R1/14 牌桌(0/5 知情者)
    shop_ocr = _FakeOcr({
        _roi_key("shop_title"): [_ocr_box("桌边服务", 510, 250)],
        _roi_key("shop_footer"): [_ocr_box("更换", 748, 968), _ocr_box("下一回合", 1205, 967)],
        _roi_key("shop_clues"): [_ocr_box("20", 360, 80)],
        _roi_key("shop_informants"): [_ocr_box("0/5", 280, 220)],
        _roi_key("shop_wax"): [_ocr_box("0/2", 1620, 410)],
        tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[0]): [
            _ocr_box("幽灵影后", 480, 420),
            _ocr_box("打出两对时×3可信度", 480, 500),
            _ocr_box("购买 8", 480, 620),
        ],
    })
    fail_ocr = _FakeOcr({
        _roi_key("result_tickets"): [_ocr_box("200/300+", 1800, 60)],
        _roi_key("result_center"): [_ocr_box("竞秘失败", 960, 200)],
        _roi_key("result_footer"): [
            _ocr_box("退出", 625, 985),
            _ocr_box("重新挑战", 975, 985),
        ],
    })
    r1_table_ocr = _FakeOcr({
        _roi_key("hud_actions"): [_ocr_box("出牌(4)", 1226, 692), _ocr_box("弃牌(3)", 691, 692)],
        _roi_key("hud_top_right"): [
            _ocr_box("回合 1/14", 1620, 80),
            _ocr_box("我方 0", 1620, 120),
            _ocr_box("对方 150", 1620, 160),
        ],
        _roi_key("hud_informants"): [_ocr_box("0/5", 290, 145)],
        _roi_key("hud_wax"): [_ocr_box("0/2", 1620, 350)],
        _roi_key("hud_hand_count"): [_ocr_box("8/8", 960, 1020)],
    })

    class _MultiStageOcr:
        def __init__(self) -> None:
            self.stage = 0
            self.ocrs = [shop_ocr, fail_ocr, r1_table_ocr]

        def read(self, image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
            return self.ocrs[min(self.stage, len(self.ocrs) - 1)].read(image, roi=roi, use_cache=use_cache)

    multi_ocr = _MultiStageOcr()

    class _AdvancingSource:
        def __init__(self) -> None:
            self.grabs = 0

        def grab(self) -> CapturedFrame:
            # 0: 商店, 1: 失败结算, 2+: R1 牌桌
            multi_ocr.stage = min(self.grabs, 2)
            self.grabs += 1
            return CapturedFrame(
                image=img,
                client_image=img,
                transform=CanvasTransform.identity(1920, 1080),
                source="test",
            )

        def close(self) -> None:
            pass

    captured_calls: list[tuple[str, int, bool, object]] = []
    orig_recommend = recommend_action

    def _spy_recommend(*args, **kwargs):
        rec = orig_recommend(*args, **kwargs)
        captured_calls.append((rec.action, rec.estimated_score, rec.win_now, kwargs.get("informants")))
        return rec

    import svhp.activities.redvine.runner as rv_runner

    old_rec = rv_runner.recommend_action
    rv_runner.recommend_action = _spy_recommend
    try:
        idx_iter = iter(ranks * 4)
        backend = DryRunInput()
        ctx = BotContext(
            _AdvancingSource(),
            ocr=multi_ocr,
            input_backend=backend,
            dry_run=False,
            **_fast_time_kwargs(),
        )
        with pytest.raises(StopRequested):
            run_redvine(
                ctx,
                RedvineConfig(auto_advance=True, retry_on_fail=True, difficulty=7, auto_speed_up=False),
                rank_matcher=lambda _p: (next(idx_iter), 0.99),
                max_steps=3,
                single_step=False,
            )
    finally:
        rv_runner.recommend_action = old_rec

    assert captured_calls, "R1 牌桌必须执行过一次算牌推荐"
    action, _est_score, win_now, passed_infs = captured_calls[0]
    # 失败重试后上一局的 ×3 幽灵知情者必须被彻底清空：1 级两对 (K,K,5,5) 仅 140 < 150，绝不得虚高成 420 误判一击斩杀！
    assert not passed_infs
    assert win_now is False
    assert action == "discard"


def test_face_card_gray_silhouette_crack_in_shingled_hand_does_not_split_card_or_loop():
    """回归实机 Bug（R9/14 9/9 狂点最左 K 且漏识 5 张羽毛同族）：
    最左人头牌 K 因浅灰人物剪影在白底内部产生 4px~16px 暗纹断层时，必须自动弥合整排手牌，
    绝不能把单张 K 劈成两半导致 9 张叠瓦切偏漏牌、花色错认成 ✦K 或选牌核验反复误判 [0,1] 弹起死循环。
    """
    suits = ["feather", "star", "feather", "feather", "star", "feather", "moon", "feather", "moon"]
    canvas = _synth_shingled_hand(suits, total_w=899, card_w=111)
    # 在第 0 张牌内部纵贯绘制 12px 宽的浅灰人物剪影带（V≈175, S≈18，低于白牌阈值 200 但远亮于暗桌面）
    start_x = (1920 - 899) // 2
    cv2.rectangle(canvas, (start_x + 42, 804), (start_x + 54, 978), (174, 178, 176), -1)

    slots = detect_card_slots(canvas, expected_count=9)
    assert len(slots) == 9
    assert [s[1] for s in slots] == suits
    # 第 0 张牌宽度必须贴近 9 张叠瓦 pitch≈99px，绝不能被劈成 44px 半张卡
    w0 = slots[0][0][2] - slots[0][0][0]
    assert 88 <= w0 <= 108

    # 进一步验证：12 张叠瓦手牌中第 0 张牌弹起 65px（其右侧完整牌宽伸入第 1 张牌左侧顶部），
    # 第 1 张未选中牌绝不得被误判为弹起！
    suits12 = (["feather", "star", "moon", "rose"] * 3)[:12]
    c12 = _synth_shingled_hand(suits12, total_w=900, card_w=111)
    s12_x0 = (1920 - 900) // 2
    # 模拟第 0 张完整牌（宽 111px）向上弹出 65px，顶边覆盖第 1 张槽位左侧顶部，底部露出自身 pitch 宽度暗桌面
    pitch12 = int(round((900 - 111) / 11))
    cv2.rectangle(c12, (s12_x0, 739), (s12_x0 + 111, 804), (248, 248, 246), -1)
    cv2.rectangle(c12, (s12_x0, 913), (s12_x0 + pitch12, 979), (38, 28, 24), -1)
    slots12 = detect_card_slots(c12, expected_count=12)
    assert len(slots12) == 12
    selected12 = {i for i, s in enumerate(slots12) if s[3]}
    assert selected12 == {0}


def test_score_calibrator_and_permanent_deck_tracker_updates():
    """验证实机得分闭环自校准（纠正 1625->236 虚高、凸显主攻高分牌型）与火漆永久改牌库记牌器。"""
    from svhp.activities.redvine.rules import ScoreCalibrator

    cal = ScoreCalibrator()
    # 模拟实机 R10 场景：成对理论 1625 实际只涨 236；同花理论 500 实际涨 2800
    s_pair = cal.record("one_pair", 1625, 236)
    s_flush = cal.record("flush", 500, 2800)
    assert s_pair is not None and s_pair < 0.20
    assert s_flush is not None and s_flush > 4.0

    st = TableState(my_score=3362, target_score=8000, plays_left=2, discards_left=1)
    cal.apply_to_state(st)
    pair_bd = score_hand([_c(7, "rose"), _c(7, "star")], st)
    flush_bd = score_hand([_c(14, "feather"), _c(10, "feather"), _c(8, "feather"), _c(4, "feather"), _c(2, "feather")], st)
    # 校准后：成对不再虚高、同花成为绝对核弹 -> 4 张羽毛 + 1 对 7 时坚决弃牌冲同花而非打成对
    assert flush_bd.total_score > pair_bd.total_score * 10
    hand = [
        _c(14, "feather"), _c(8, "feather"), _c(4, "feather"), _c(2, "feather"),
        _c(7, "rose"), _c(7, "star"), _c(12, "moon"), _c(3, "star"),
    ]
    rec = recommend_action(hand, DeckTracker(), st)
    assert rec.action == "discard"
    assert "同花" in rec.hand_name

    # 验证记牌器永久改牌库（染色 + 摧毁 + 混沌转化）跨回合保留、开新局重置
    tr = DeckTracker()
    assert tr.total_deck_size == 52
    assert tr.apply_suit_convert([_c(2, "star"), _c(3, "moon")], "feather") == 2
    assert tr.apply_destroy([_c(4, "rose")]) == 1
    assert tr.apply_stone_transform([_c(5, "star")]) == 1
    assert tr.total_deck_size == 51
    tr.reset_round()
    sc = tr.suit_counts()
    assert sc["feather"] == 15  # 原 13 + 2 张永久染色
    assert sc["star"] == 11     # 原 13 - 1 染色 - 1 混沌
    assert sc["moon"] == 12     # 原 13 - 1 染色
    assert sc["rose"] == 12     # 原 13 - 1 摧毁
    assert "库51/51" in tr.format_suit_summary()
    tr.reset_run()
    assert tr.total_deck_size == 52
    assert tr.suit_counts()["feather"] == 13


def test_multicharacter_dynamic_difficulty_config_panel_and_runner(tmp_path: Path):
    """验证 01 号 8 关、02~06 号 3 关的多角色配置归一化、面板联动下拉与角色页自动按 E 切换。"""
    # 1) 配置归一化：选 02 号角色时难度自动夹紧至 1..3
    cfg2 = RedvineConfig(character_index=2, difficulty=7).normalized()
    assert cfg2.character_index == 2
    assert cfg2.difficulty == 3
    cfg_path = tmp_path / "rv_char.json"
    save_redvine_config(cfg_path, cfg2)
    assert load_redvine_config(cfg_path).character_index == 2
    assert load_redvine_config(cfg_path).difficulty == 3

    # 2) 角色选择页：当前在 01 号角色，配置指定角色 02（无论是否勾选「自动闯关」）-> 必须先按 E 切换至角色 02，绝不直接点 01 挑战
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr_char01 = _FakeOcr({
        _roi_key("char_select_left"): [_ocr_box("红藤漫游", 160, 840)],
        _roi_key("char_select_footer"): [_ocr_box("挑战", 1650, 880), _ocr_box("已通关 6/8", 1650, 920)],
        _roi_key("char_select_num"): [_ocr_box("01", 200, 355)],
    })
    for adv_flag in (False, True):
        backend = DryRunInput()
        ctx = BotContext(_StaticSource(img), ocr=ocr_char01, input_backend=backend, dry_run=True)
        msg = run_redvine(ctx, RedvineConfig(character_index=2, difficulty=1, auto_advance=adv_flag))
        assert "切换至角色 02" in msg
        assert any(a["kind"] == "press" and str(a["key"]).lower() == "e" for a in backend.actions)
        assert not any(a["kind"] == "click" for a in backend.actions)

    # 3) 面板联动：切换目标角色为 02（3 关）时，目标难度下拉列表自动收缩为 3 项 (I~III)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.activities.redvine.panel import RedvinePanel

    app = QApplication.instance() or QApplication([])
    host = ActivityHost(data_dir=tmp_path)
    panel = RedvinePanel(host)
    try:
        idx02 = panel.cmb_char.findData(2)
        panel.cmb_char.setCurrentIndex(idx02)
        assert panel.cmb_diff.count() == 3
        idx01 = panel.cmb_char.findData(1)
        panel.cmb_char.setCurrentIndex(idx01)
        assert panel.cmb_diff.count() == 8
    finally:
        panel.shutdown()
        panel.close()
        app.processEvents()


def test_self_review_main_build_discard_stone_sim_and_locked_char_stop():
    """验证自查加固项：
    1) 主攻高分同花流时绝不被 1 级低分顺子截胡，果断弃杂牌冲 4500 分同花；
    2) 弃牌模拟含银灰混沌牌时不误当 ✦2 假凑同花；
    3) 02 阿芙 6 知情者上限时动态在 4/6 才留活槽；
    4) 指定未解锁角色（无挑战按钮）在非自动闯关实机下 3 帧内安全停止不死等。
    """
    from svhp.activities.redvine.solver import _quick_eval_score

    # 1) 同花已连升 8 级 + 同花 ×3 乘算知情者，目标差额 12000，当前 4 张羽毛 + 凑巧连出 1 级低分顺子 9-8-7-6-5
    st = TableState(my_score=0, target_score=12000, plays_left=3, discards_left=2)
    st.apply_drink_upgrade("flush", levels=8)
    flush_god = parse_informant_effect("羽之主", "打出同花时×3可信度")
    hand = [
        _c(14, "feather"), _c(13, "feather"), _c(9, "feather"), _c(4, "feather"),
        _c(8, "star"), _c(7, "moon"), _c(6, "rose"), _c(5, "star"),
    ]
    rec = recommend_action(hand, DeckTracker(), st, informants=[flush_god])
    assert rec.action == "discard"
    assert "同花" in rec.hand_name
    # 4 张羽毛（下标 0..3）必须全部保留，绝不打出低分顺子拆掉 ❦9
    assert all(i >= 4 for i in rec.indices)

    # 2) 4 张 star + 1 张混沌牌：_quick_eval_score 不得误凑出 5 张 star 同花
    stone = Card(rank=2, suit="star", enhancement="stone", bonus_chips=50)
    four_star_plus_stone = [_c(14, "star"), _c(12, "star"), _c(9, "star"), _c(6, "star"), stone]
    sim_sc = _quick_eval_score(four_star_plus_stone, TableState(), None)
    real_sc = score_hand([_c(14, "star"), stone], TableState()).total_score
    assert sim_sc == real_sc

    # 3) 02 阿芙 6 槽上限：满息盈余预算下，3/6 仍允许买入中等泛用知情者，4/6 时才拒买低效普通卡留最后 2 个活槽
    mid_inf = ShopOffer(0, "线人", "打出时+6可信度", price=5, kind="informant")
    st_3of6 = TableState(round_index=4, clues=30, informants_used=3, informants_cap=6)
    st_4of6 = TableState(round_index=5, clues=30, informants_used=4, informants_cap=6)
    assert len(recommend_shop([mid_inf], 30, st_3of6, keep_interest=False).buy_order) == 1
    weak_inf = ShopOffer(0, "路人", "打出时+15传闻", price=5, kind="informant")
    assert len(recommend_shop([weak_inf], 30, st_4of6, keep_interest=False).buy_order) == 0

    # 4) 角色选择页停在未解锁角色 06（无挑战按钮），非自动闯关实机模式下 3 帧内安全退出不卡死
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr_locked06 = _FakeOcr({
        _roi_key("char_select_left"): [_ocr_box("红藤漫游", 160, 840)],
        _roi_key("char_select_num"): [_ocr_box("06", 200, 355)],
    })
    ctx_lock = BotContext(
        _StaticSource(img),
        ocr=ocr_locked06,
        input_backend=DryRunInput(),
        dry_run=False,
        **_fast_time_kwargs(),
    )
    res_msg = run_redvine(ctx_lock, RedvineConfig(character_index=6, auto_advance=False), max_steps=10, single_step=False)
    assert "尚未解锁" in res_msg


def test_score_calibrator_prevents_single_hand_boost_inverting_two_pair_and_one_pair():
    """回归实机 R5/14 日志（12:12:08）：顺子触发专属 2.18x 倍率后，绝不能拉高 global_scale
    让未实测过的 1 级成对 (100*1.48=148) 倒挂超过已实测过的 1 级两对 (132*1.0=132)！
    """
    from svhp.activities.redvine.rules import ScoreCalibrator

    cal = ScoreCalibrator()
    cal.record("two_pair", 132, 132)     # 两对实测 1.0x
    cal.record("straight", 356, 776)     # 单一牌型顺子实测 2.18x
    # 单一牌型高出理论不得拉高 global_scale 污染未测牌型
    assert cal.global_scale <= 1.0

    st = TableState(my_score=776, target_score=1650, plays_left=2, discards_left=0)
    cal.apply_to_state(st)
    # 还原 12:12:08 实机 8 张手牌：[❦J, ☾10, ✦10, ☾5, ✿4, ☾3, ✦3, ✦2]
    hand = [
        _c(11, "feather"), _c(10, "moon"), _c(10, "star"), _c(5, "moon"),
        _c(4, "rose"), _c(3, "moon"), _c(3, "star"), _c(2, "star"),
    ]
    rec = recommend_action(hand, DeckTracker(), st)
    assert rec.action == "play"
    assert rec.hand_type == "two_pair"  # 必出两对，绝不倒挂打成对！


def test_shop_economy_discipline_skips_hard_hands_fated_junk_and_saves_interest():
    """验证红藤大局经济纪律：
    1) 拒买四家族/同花顺等极难抽牌型的拉格汽水；
    2) 拒买前期 6 块高价普通火漆与宿命弱卡，守住 5 倍数利息阶梯攒上 25 满息；
    3) 遇到 T0 成长乘算（如全成就者）或廉价常用三二互证拉格汽水精准出手。
    """
    hard_drink = ShopOffer(0, "四家族拉格", "提升四家族等级，+40传闻+4可信度", price=3, kind="drink")
    sf_drink = ShopOffer(1, "秘闻特调", "提升族中秘闻等级，+40传闻+5可信度", price=3, kind="drink")
    fated_weak = ShopOffer(2, "宿命路人", "打出时+20传闻，宿命：无法卖出或摧毁", price=6, kind="informant")
    pricey_wax = ShopOffer(3, "矫饰", "为1张选定传闻添加狡猾效果（+10可信度）", price=6, kind="wax")

    # 前期 R3、手头 15 线索、1/6 知情者：面对冷门困难牌型汽水 + 宿命弱卡 + 6 块普通火漆，一分钱都不乱花，稳吃 15 利息！
    st_early = TableState(round_index=3, clues=15, informants_used=1, informants_cap=6, wax_used=0, wax_cap=2)
    srec_save = recommend_shop([hard_drink, sf_drink, fated_weak, pricey_wax], 15, st_early, keep_interest=False)
    assert srec_save.buy_order == ()
    assert srec_save.keep_reserve == 15

    # 同样是 R3、15 线索：刷出 T0 稀有成长乘算「全成就者」(8 块) + 常用「烟熏拉格三二互证」(3 块) -> 精准买下核心知情者与常用汽水，跳过 6 块火漆！
    god_inf = ShopOffer(0, "全成就者", "初始完整牌组中每有一种不同的印记传闻类型，这名知情者获得x0.3可信度，当前可信度x1", price=8, kind="informant")
    fh_drink = ShopOffer(1, "烟熏拉格", "提升三二互证等级，+25传闻+3可信度", price=3, kind="drink")
    srec_core = recommend_shop([god_inf, fh_drink, pricey_wax], 15, st_early, keep_interest=False)
    bought = [o.name for o in srec_core.buy_order]
    assert bought == ["全成就者", "烟熏拉格"]
    assert "矫饰" not in bought


def test_shop_low_clues_never_buys_wax_and_builds_two_starter_informants():
    """回归 02 阿芙低收入经济痛点（实机只打到 R6 且一直买火漆）：
    1) 存款 < 15 且知情者未满槽时，绝不购买消耗型火漆（献身/染色等），留钱吃 5/10 线索利息；
    2) 前 2 张常驻起步知情者允许买入立起战力，保证撑过 R1~R6；
    3) 破例买完 T0 知情者后余额跌破 15 时，绝不再顺手买火漆跌破实时利息线；
    4) 攒上 25 满息后，允许用 25 以上盈余零钱买入 T1 火漆，仍守住 25 满息。
    """
    wax_mult = ShopOffer(0, "献身", "使手牌中1张牌基础倍率翻倍，x2可信度", price=3, kind="wax")
    wax_dye = ShopOffer(1, "染色", "将选中的3张牌转换为雪花花色", price=4, kind="wax")
    starter_inf = ShopOffer(2, "酒馆线人", "出牌时传闻+35", price=5, kind="informant")
    t0_inf = ShopOffer(3, "红藤影后", "打出同花时×2.5可信度", price=8, kind="informant")

    # 1) 7 线索 / 12 线索纯火漆 -> 0 购买，守住利息
    st7 = TableState(round_index=3, clues=7, informants_used=1, informants_cap=6, wax_used=0, wax_cap=2)
    r7 = recommend_shop([wax_mult, wax_dye], 7, st7, keep_interest=True)
    assert r7.buy_order == ()
    assert r7.expected_interest == 1

    st12 = TableState(round_index=5, clues=12, informants_used=1, informants_cap=6, wax_used=0, wax_cap=2)
    r12 = recommend_shop([wax_mult, wax_dye], 12, st12, keep_interest=True)
    assert r12.buy_order == ()
    assert r12.expected_interest == 2

    # 2) 7 线索含起步常驻知情者 + 献身火漆 -> 只买起步知情者，绝不碰火漆
    r_starter = recommend_shop([starter_inf, wax_mult], 7, st7, keep_interest=True)
    assert [o.name for o in r_starter.buy_order] == ["酒馆线人"]

    # 3) 20 线索破例买下 8 块 T0 知情者剩 12 线索后，绝不再顺手买 3 块火漆跌破 10 线索利息线
    st20 = TableState(round_index=5, clues=20, informants_used=1, informants_cap=5, wax_used=0, wax_cap=2)
    r20 = recommend_shop([t0_inf, wax_mult], 20, st20, keep_interest=True)
    assert [o.name for o in r20.buy_order] == ["红藤影后"]
    assert r20.expected_interest == 2

    # 4) 28 线索满息盈余 -> 可用 25 以上的 3 块盈余买下 3 块献身火漆，仍保住 25 满息 (+5)
    st28 = TableState(round_index=8, clues=28, informants_used=2, informants_cap=5, wax_used=0, wax_cap=2)
    r28 = recommend_shop([wax_mult], 28, st28, keep_interest=True)
    assert [o.name for o in r28.buy_order] == ["献身"]
    assert r28.expected_interest == 5


def test_informant_auto_reorder_and_urgent_shop_reroll():
    """验证实机新特性：
    1) 带「宿命」的至高乘算卡（如「加冕：计分时，K与Q x2可信度 恐惧：传闻+50 宿命：无法卖出或摧毁」）
       能正确解析 K/Q 逐张计分 x2 可信度，不再因「宿命」被误判为不确定条件；
    2) plan_informant_reorder_moves 与 _reorder_informants_by_priority 能用最少鼠标拖动
       把左侧知情者排成「纯传闻(0) -> +可信度加算(1) -> 复合/独立乘算(2/3)」；
    3) 中后期战力告急 (urgent_power_gap=True) 时主动打破 25 满息并触发商店刷新寻找救命乘算卡。
    """
    from svhp.activities.redvine.rules import informant_order_priority, plan_informant_reorder_moves
    from svhp.activities.redvine.runner import _reorder_informants_by_priority

    e_crown = parse_informant_effect("加冕", "计分时，K与Q x2可信度 恐惧：传闻+50 宿命：无法卖出或摧毁")
    e_even = parse_informant_effect("偶合之冠", "偶数传闻（10、8、6、4、2）计分时 +4可信度")
    e_twin = parse_informant_effect("孪生之冠", "打出的传闻包含成对类型 +50传闻")
    e_combo = parse_informant_effect("流滴之冠", "打出的传闻包含连环类型 +12可信度 愉悦：可信度x1.5")

    assert e_crown.conditional_uncertain is False
    assert e_crown.required_ranks == (12, 13)
    assert e_crown.trigger_scope == "per_card"
    assert e_crown.mult_cred == pytest.approx(2.0)
    assert e_even.trigger_scope == "per_card"
    assert e_even.parity == "even"

    # 校验层级顺序：纯传闻(0) < 纯加算可信度(1) < 复合(2) < 纯独立乘算(3)
    assert informant_order_priority(e_twin)[0] == 0
    assert informant_order_priority(e_even)[0] == 1
    assert informant_order_priority(e_combo)[0] == 2
    assert informant_order_priority(e_crown)[0] == 3

    # 模拟实机乱序：[加冕(3), 偶合之冠(1), 孪生之冠(0)] -> 最多 2 次拖动即可排成 [孪生(0), 偶合(1), 加冕(3)]
    disordered = [e_crown, e_even, e_twin]
    moves = plan_informant_reorder_moves(disordered)
    assert 1 <= len(moves) <= 2

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=_FakeOcr({}), input_backend=backend, dry_run=True, **_fast_time_kwargs())
    frame = ctx.grab()
    reordered, drag_cnt = _reorder_informants_by_priority(ctx, frame, disordered)
    assert drag_cnt == len(moves)
    assert [e.name for e in reordered] == ["孪生之冠", "偶合之冠", "加冕"]
    drags = [a for a in backend.actions if a["kind"] == "drag"]
    assert len(drags) == drag_cnt
    # 验证拖拽自带方向过冲（防 UE5 力度不够弹回）：上拖终点应高于目标槽位中心，下拖终点应低于目标槽位中心
    from svhp.activities.redvine.runner import _compute_informant_drag_target
    from svhp.activities.redvine.vision import INFORMANT_SLOT_POINTS

    up_pt = _compute_informant_drag_target(INFORMANT_SLOT_POINTS[2], INFORMANT_SLOT_POINTS[0])
    assert up_pt[1] < INFORMANT_SLOT_POINTS[0][1] - 0.020
    assert up_pt[1] >= 0.138
    dn_pt = _compute_informant_drag_target(INFORMANT_SLOT_POINTS[0], INFORMANT_SLOT_POINTS[2])
    assert dn_pt[1] > INFORMANT_SLOT_POINTS[2][1] + 0.020
    assert dn_pt[1] <= 0.585
    # 排好序后再次调用必须 0 次拖动（幂等不来回瞎拖）
    assert plan_informant_reorder_moves(reordered) == []

    # 战力告急模式：手里 20 线索且当前商品无乘算知情者 -> 常规保息不刷新，危急求生模式主动破息触发刷新！
    weak_offers = [
        ShopOffer(0, "路人甲", "打出时+15传闻", price=4, kind="informant"),
        ShopOffer(1, "矫饰", "为1张选定传闻添加狡猾效果（+10可信度）", price=5, kind="wax"),
    ]
    st_late = TableState(round_index=10, total_rounds=16, clues=20, informants_used=3, informants_cap=6, wax_used=0, wax_cap=2)
    normal_rec = recommend_shop(weak_offers, 20, st_late, keep_interest=True, urgent_power_gap=False)
    urgent_rec = recommend_shop(weak_offers, 20, st_late, keep_interest=True, urgent_power_gap=True)
    assert normal_rec.should_reroll is False
    assert urgent_rec.should_reroll is True


def test_table_hud_disables_cache_for_small_digit_counters():
    """回归实机 Bug（知情者 2/6 -> 3/6 仅 1 个数字变化 <0.7% 像素导致命中旧缓存，永远只扫前 2 位）：
    验证 parse_table_hud 对 hud_informants / hud_wax / hud_clues / hud_deck_count 强制传入 use_cache=False。
    """
    seen_calls: list[tuple[tuple[float, ...], bool | None]] = []

    class _CacheAuditOcr:
        def read(self, image, *, roi=None, use_cache=None):
            if roi is not None:
                seen_calls.append((tuple(round(x, 4) for x in roi), use_cache))
            if roi == REDVINE_ROIS["hud_informants"]:
                return [_ocr_box("知情者4/6", 300, 140)]
            if roi == REDVINE_ROIS["hud_wax"]:
                return [_ocr_box("火漆印章1/2", 1600, 350)]
            if roi == REDVINE_ROIS["hud_clues"]:
                return [_ocr_box("18", 380, 55)]
            return []

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    st = parse_table_hud(img, _CacheAuditOcr(), read_speed=False)
    assert st.informants_used == 4
    assert st.informants_cap == 6
    assert st.wax_used == 1
    assert st.clues == 18

    by_roi = {r: flag for r, flag in seen_calls}
    for key in ("hud_informants", "hud_wax", "hud_clues", "hud_deck_count", "hud_top_right"):
        norm_roi = tuple(round(x, 4) for x in REDVINE_ROIS[key])
        assert by_roi.get(norm_roi) is False, f"{key} 必须禁用帧差缓存 use_cache=False"


def test_compute_informant_slot_points_for_5_6_8_slots():
    """回归实机 Bug（6/6 满槽压缩叠瓦导致最后一位点到下方空气）：
    验证 compute_informant_slot_points 对 5 槽、6 槽、8 槽均精准落在固定容器内且 6/6 最后一张贴合实测 457px (0.4231)。
    """
    from svhp.activities.redvine.vision import compute_informant_slot_points

    pts5 = compute_informant_slot_points(5, in_shop=False)
    assert len(pts5) == 5
    assert pts5[0][1] == pytest.approx(188.0 / 1080.0, abs=0.003)
    assert pts5[4][1] == pytest.approx(442.0 / 1080.0, abs=0.003)

    # 6/6 实机压缩在 y=[159, 486]，第 6 张中心精确位于 457px (0.4231)，绝不跑出容器落到 505px (0.4680)
    pts6 = compute_informant_slot_points(6, in_shop=False)
    assert len(pts6) == 6
    assert all(pts6[i][1] < pts6[i + 1][1] for i in range(5))
    assert pts6[5][1] == pytest.approx(457.0 / 1080.0, abs=0.004)
    assert pts6[5][1] < 0.440

    # 8 槽扩容同样压缩在同一固定容器内，单调递增且全部安全落在 [0.15, 0.45]
    pts8 = compute_informant_slot_points(8, in_shop=False)
    assert len(pts8) == 8
    assert all(pts8[i][1] < pts8[i + 1][1] for i in range(7))
    assert 0.15 <= pts8[0][1] < pts8[-1][1] <= 0.45


def test_all_character_mechanics_03_to_06_decks_and_shop_strategies():
    """验证 03~06 号角色全部专属机制：
    - 03 劳伦：开局无人物牌（40 张底牌库），商店自动避坑 K/Q/人物传闻专属知情者；
    - 04 边沁：无存款利息（keep_reserve=0、expected_interest=0），商店积极消费不死攒 25 块，牌桌达均需分优先出牌省弃牌；
    - 05 尔阁：4 槽上限满 2 张即拒绝普通低效卡死留最后 2 个活槽；
    - 06 库拉蒂：26 月亮 + 26 羽毛双花色底牌库，商店同花/月羽加权、雪花/蔷薇专属知情者避坑。
    """
    from svhp.activities.redvine.rules import deck_for_character

    # 1) 03 劳伦：40 张牌库无 J/Q/K，商店拒买「加冕（K与Q x2可信度）」
    deck03 = deck_for_character(3)
    assert len(deck03) == 40
    assert all(c.rank not in (11, 12, 13) for c in deck03)
    crown_offer = ShopOffer(0, "加冕", "计分时，K与Q x2可信度", price=8, kind="informant")
    st03 = TableState(round_index=4, clues=20, informants_used=1, informants_cap=5, character_index=3)
    assert recommend_shop([crown_offer], 20, st03, keep_interest=True).buy_order == ()

    # 2) 04 边沁：无利息，手头 14 线索不攒 10/15 利息线，直接买下普通实用常驻知情者与常用饮品
    mid_inf = ShopOffer(0, "常驻线人", "打出时+6可信度", price=6, kind="informant")
    drink_flush = ShopOffer(1, "玫瑰特调", "提升同花等级+1", price=4, kind="drink")
    st04 = TableState(round_index=4, clues=14, informants_used=2, informants_cap=5, character_index=4)
    rec04 = recommend_shop([mid_inf, drink_flush], 14, st04, keep_interest=True)
    assert rec04.keep_reserve == 0
    assert rec04.expected_interest == 0
    assert [o.name for o in rec04.buy_order] == ["常驻线人", "玫瑰特调"]

    # 3) 05 尔阁：4 槽满 2 张即拒买普通低效卡留最后 2 活槽
    weak_inf = ShopOffer(0, "路人甲", "打出时+20传闻", price=4, kind="informant")
    st05 = TableState(round_index=5, clues=30, informants_used=2, informants_cap=4, character_index=5)
    assert recommend_shop([weak_inf], 30, st05, keep_interest=False).buy_order == ()

    # 4) 06 库拉蒂：26 月亮 + 26 羽毛，商店避坑雪花/蔷薇专属卡、抢购月亮/同花核心
    deck06 = deck_for_character(6)
    assert len(deck06) == 52
    tracker06 = DeckTracker(character_index=6)
    sc06 = tracker06.suit_counts()
    assert sc06 == {"star": 0, "moon": 26, "feather": 26, "rose": 0}
    star_inf = ShopOffer(0, "雪花之冠", "每张雪花牌计分时+4可信度", price=5, kind="informant")
    moon_inf = ShopOffer(1, "金月之冠", "每张月亮牌计分时+4可信度", price=5, kind="informant")
    st06 = TableState(round_index=3, clues=18, informants_used=1, informants_cap=5, character_index=6)
    rec06 = recommend_shop([star_inf, moon_inf], 18, st06, keep_interest=False)
    assert [o.name for o in rec06.buy_order] == ["金月之冠"]

    # 5) 回归 R5/14 0/6 空城计暴毙：0 张知情者时即使高难房间刷出带「宿命」的实用起步卡（成对+50传闻），也必须买下保命！
    fated_starter = ShopOffer(0, "孪生之冠", "打出的传闻包含成对类型 +50传闻 宿命：无法卖出或摧毁", price=4, kind="informant")
    st_empty = TableState(round_index=3, clues=6, informants_used=0, informants_cap=6, character_index=2)
    rec_empty = recommend_shop([fated_starter], 6, st_empty, keep_interest=True)
    assert [o.name for o in rec_empty.buy_order] == ["孪生之冠"]


def test_three_phase_economy_and_in_shop_swap_upgrade():
    """验证三段式构筑节奏（前期存钱 -> 中期买可卖过渡卡 -> 商店发现更高权重卡时现卖现买）：
    1) 前期 R1~R2 低存款 (7 线索) 遇到普通非神卡过渡知情者 -> 存钱吃利息不乱买；
    2) 中期 R4 遇到实用可卖过渡知情者 -> 稳步买入防 R5 暴毙；
    3) 中后期满槽 (6/6) 在商店刷出 T0 乘算神卡时：find_shop_swap_upgrade 精准命中该神卡，
       should_sell_for_shop_upgrade 允许卖掉中期买的普通过渡卡换代，但绝不卖「宿命」卡或已有同等 T0 神卡！
    """
    from svhp.activities.redvine.solver import find_shop_swap_upgrade, should_sell_for_shop_upgrade

    mid_transition = ShopOffer(0, "普通线人", "打出时+4可信度", price=5, kind="informant")
    # 1) R1 7 线索 0 槽：存钱不乱买平庸过渡卡
    st_r1 = TableState(round_index=1, clues=7, informants_used=0, informants_cap=6, character_index=2)
    assert recommend_shop([mid_transition], 7, st_r1, keep_interest=True).buy_order == ()

    # 2) R4 7 线索 0 槽：中期果断买入可卖过渡卡稳盘
    st_r4 = TableState(round_index=4, clues=7, informants_used=0, informants_cap=6, character_index=2)
    assert [o.name for o in recommend_shop([mid_transition], 7, st_r4, keep_interest=True).buy_order] == ["普通线人"]

    # 3) 中后期 6/6 满槽在商店刷出 T0 独立乘算神卡（x3可信度，8块），当前手头 7 线索（卖 1 张旧卡回血 >=2 刚好够买！）
    god_offer = ShopOffer(0, "红藤影后", "打出同花时×3可信度", price=8, kind="informant")
    weak_offer = ShopOffer(1, "路人乙", "打出时+30传闻", price=4, kind="informant")
    st_full = TableState(round_index=9, clues=7, informants_used=6, informants_cap=6, character_index=2)
    hit = find_shop_swap_upgrade([weak_offer, god_offer], 7, st_full)
    assert hit is not None
    assert hit[0].name == "红藤影后"
    assert hit[1] >= 30.0

    # 检验卖旧换新判定：中期普通过渡卡可卖；宿命卡不可卖；已有同等 T0 至高乘算神卡绝不卖！
    owned_weak = parse_informant_effect("普通线人", "打出时+4可信度")
    owned_fated = parse_informant_effect("宿命过渡", "打出时+4可信度 宿命：无法卖出或摧毁")
    owned_god = parse_informant_effect("至高乘算", "打出时×3.5可信度")
    can_sell_w, _ = should_sell_for_shop_upgrade(owned_weak, "普通", hit[1])
    can_sell_f, _ = should_sell_for_shop_upgrade(owned_fated, "普通", hit[1])
    can_sell_g, _ = should_sell_for_shop_upgrade(owned_god, "至高", hit[1])
    assert can_sell_w is True
    assert can_sell_f is False
    assert can_sell_g is False


def test_compute_wax_slot_points_1_2_3_slots():
    """回归实机 Bug（只有 1 张火漆时居中显示，点 2 张左槽位置会点偏）：
    验证 compute_wax_slot_points 对 1 张居中 (0.8383, 0.2625)、2 张左右对称、3 张等距分布均精准定位。
    """
    from svhp.activities.redvine.vision import compute_wax_slot_points

    p1 = compute_wax_slot_points(1)
    assert len(p1) == 1
    assert p1[0][0] == pytest.approx(0.8383, abs=0.002)
    assert p1[0][1] == pytest.approx(0.2625, abs=0.002)

    p2 = compute_wax_slot_points(2)
    assert len(p2) == 2
    assert p2[0][0] < p1[0][0] < p2[1][0]
    assert (p2[0][0] + p2[1][0]) / 2.0 == pytest.approx(p1[0][0], abs=0.002)

    p3 = compute_wax_slot_points(3)
    assert len(p3) == 3
    assert p3[0][0] < p3[1][0] < p3[2][0]


def test_redvine_default_world_and_table_mode_menu_guard():
    """新装默认 entry_mode 为 world；显式选 table 却停在 Esc 菜单时第 1 帧立即提示退出，绝不静默死循环。"""
    from svhp.tasks.nav import ROI_MENU_REP, ROI_MENU_UNSTUCK

    assert RedvineConfig().entry_mode == "world"

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr_menu = _FakeOcr({
        ROI_MENU_REP: [_ocr_box("声望", 960, 275)],
        ROI_MENU_UNSTUCK: [_ocr_box("脱离卡死", 1560, 670)],
    })
    ctx = BotContext(
        _StaticSource(img),
        ocr=ocr_menu,
        input_backend=DryRunInput(),
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
    )
    msg = run_redvine(ctx, RedvineConfig(entry_mode="table"), max_steps=100, single_step=False)
    assert "大世界/Esc菜单界面" in msg


# ---------- 9. AI 战略大脑、战局记忆、词条编译缓存与策略注入 ----------

def _mock_chat_transport(reply_obj: dict, *, fail_json_mode: bool = False):
    """构造完全离线的 OpenAI Chat Completions 假传输层。"""
    import json as _json

    calls: list[dict] = []

    def _transport(url: str, headers: dict[str, str], payload: dict, timeout_s: float):
        calls.append({"url": url, "headers": dict(headers), "payload": dict(payload), "timeout_s": timeout_s})
        if fail_json_mode and "response_format" in payload:
            return 400, '{"error":"response_format not supported"}'
        body = {
            "choices": [
                {"message": {"content": _json.dumps(reply_obj, ensure_ascii=False)}}
            ]
        }
        return 200, _json.dumps(body, ensure_ascii=False)

    return _transport, calls


def test_run_memory_store_fifo_and_top3_balanced_retrieval(tmp_path):
    """战局记忆：超过 100 局自动滚动淘汰最早记录；Top-3 检索兼顾相似胜利经验与失败教训。"""
    from svhp.activities.redvine.memory import RunMemoryStore, build_run_memory_record

    store = RunMemoryStore(tmp_path / "mem.json", max_records=100)
    for i in range(105):
        rec = build_run_memory_record(
            character_index=1,
            difficulty=1,
            victory=(i % 2 == 0),
            reached_round=8 if i % 2 == 0 else 5,
            total_rounds=8,
            max_single_hand=1200 + i,
            final_clues=10,
            informant_names=["路人卡"],
            upgraded_hands={"one_pair": 1},
            ts=f"2026-12-29 10:{i:03d}",
        )
        store.append(rec)

    loaded = store.load_records()
    assert len(loaded) == 100
    assert loaded[0].ts == "2026-12-29 10:005"

    # 插入 2 条角色 6 同花通关 + 1 条角色 6 同花失败教训，验证 Top-3 正反样本平衡召回
    store.append(
        build_run_memory_record(
            character_index=6,
            difficulty=3,
            victory=True,
            reached_round=8,
            total_rounds=8,
            max_single_hand=9800,
            final_clues=25,
            informant_names=["弯月密探", "星月裁决者"],
            upgraded_hands={"flush": 5},
            archetype="月羽同花乘算流",
        )
    )
    store.append(
        build_run_memory_record(
            character_index=6,
            difficulty=3,
            victory=True,
            reached_round=8,
            total_rounds=8,
            max_single_hand=8200,
            final_clues=20,
            informant_names=["弯月密探", "羽翼乐师"],
            upgraded_hands={"flush": 4},
            archetype="双花色同花流",
        )
    )
    store.append(
        build_run_memory_record(
            character_index=6,
            difficulty=3,
            victory=False,
            reached_round=6,
            total_rounds=8,
            max_single_hand=1400,
            final_clues=28,
            informant_names=["弯月密探"],
            upgraded_hands={"flush": 2},
            archetype="月羽同花流",
            takeaway="R6缺乘算且揣着28线索未刷新导致翻车",
        )
    )

    top3 = store.retrieve_similar(
        character_index=6,
        difficulty=3,
        current_informants=["弯月密探"],
        upgraded_hands=["flush"],
        limit=3,
    )
    assert len(top3) == 3
    assert all(r.character_index == 6 for r in top3)
    assert sum(1 for r in top3 if r.victory) == 2
    assert sum(1 for r in top3 if not r.victory) == 1

    st = store.stats()
    assert st.total == 100
    store.clear()
    assert store.stats().total == 0


def test_openai_client_json_fallback_and_key_redaction():
    """直连标准请求一步直达（不发易冲突 response_format）、纯域名自动补 /v1，且异常严禁泄露 API Key。"""
    from svhp.activities.redvine.ai_advisor import (
        AIClientError,
        AISettings,
        OpenAICompatClient,
        extract_json_object,
    )

    assert extract_json_object("分析如下：\n```json\n{\"ok\": 1}\n```\n结束") == {"ok": 1}

    transport, calls = _mock_chat_transport({"buy_slots": [0]})
    cfg = AISettings(enabled=True, base_url="https://api.example.com", api_key="sk-secret-99999", model="m1")
    cli = OpenAICompatClient(cfg, transport=transport)
    data, _ms = cli.chat_json(system_prompt="sys", user_payload={"a": 1})
    assert data == {"buy_slots": [0]}
    assert len(calls) == 1
    assert calls[0]["url"] == "https://api.example.com/v1/chat/completions"
    assert "response_format" not in calls[0]["payload"]

    # 错误路径不泄露 API Key
    def _err_transport(_u, _h, _p, _t):
        return 500, "internal server error"

    err_cli = OpenAICompatClient(cfg, transport=_err_transport)
    with pytest.raises(AIClientError) as exc_info:
        err_cli.chat_json(system_prompt="sys", user_payload={"a": 1})
    assert "sk-secret-99999" not in str(exc_info.value)


def test_plan_shop_with_ai_validation_fated_guard_and_self_test(tmp_path):
    """商店 AI 决策严格校验预算/槽位/宿命防误卖；并验证内置「测试商店」闭环。"""
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        OpenAICompatClient,
        plan_shop_with_ai,
        run_shop_self_test,
    )
    from svhp.activities.redvine.memory import RunMemoryStore

    owned = [
        parse_informant_effect("宿命过渡", "打出时+4可信度 宿命：无法卖出"),
        parse_informant_effect("普通路人", "打出成对+20传闻"),
    ]
    offers = [
        ShopOffer(0, "星月裁决者", "打出同花时×2.5可信度", price=8, kind="informant"),
        ShopOffer(1, "月光汽水", "提升同花等级", price=4, kind="drink"),
        ShopOffer(2, "已售罄卡", "打出时+10可信度", price=3, kind="informant", sold_out=True),
        ShopOffer(3, "天价卡", "打出时×5可信度", price=99, kind="informant"),
    ]
    st = TableState(round_index=5, total_rounds=8, clues=12, informants_used=2, informants_cap=5, character_index=6)

    # AI 返回包含宿命槽位 0、普通槽位 1、已售罄 2、超预算 3 —— 校验器必须过滤掉所有非法项！
    reply = {
        "sell_owned_slots": [0, 1],
        "buy_slots": [0, 2, 3, 1],
        "should_reroll": True,
        "strategy": {
            "archetype": "月羽同花乘算流",
            "target_hands": ["flush", "invalid_hand"],
            "target_suit": "moon",
            "prefer_ranks": [14, 13, 99],
            "hold_ranks": [12],
            "prefer_zero_discard": False,
            "wax_priority": "suit_convert",
        },
        "reason": "优先拿同花乘算与同花汽水",
    }
    transport, _calls = _mock_chat_transport(reply)

    # 1) allow_auto_sell=False：严禁出售任何在场知情者；预算 12 刚好买 0(8)+1(4)=12，余额 0 不允许刷新
    cfg_no_sell = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="qwen2.5", allow_auto_sell=False)
    plan1 = plan_shop_with_ai(
        cfg_no_sell,
        offers=offers,
        clues=12,
        state=st,
        owned_informants=owned,
        memory_store=RunMemoryStore(tmp_path / "m.json"),
        client=OpenAICompatClient(cfg_no_sell, transport=transport),
    )
    assert plan1 is not None
    assert plan1.sell_owned_slots == ()
    assert plan1.buy_slots == (0, 1)
    assert plan1.should_reroll is False
    assert plan1.directive.target_hands == ("flush",)
    assert plan1.directive.target_suit == "moon"
    assert plan1.directive.prefer_ranks == (14, 13)

    # 2) allow_auto_sell=True 且满槽腾位：仅允许出售普通卡槽位 1，宿命卡槽位 0 仍被硬拦截！
    st_full = TableState(round_index=5, total_rounds=8, clues=12, informants_used=5, informants_cap=5, character_index=6)
    cfg_sell = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="qwen2.5", allow_auto_sell=True)
    plan2 = plan_shop_with_ai(
        cfg_sell,
        offers=offers,
        clues=12,
        state=st_full,
        owned_informants=owned,
        client=OpenAICompatClient(cfg_sell, transport=transport),
    )
    assert plan2 is not None
    assert plan2.sell_owned_slots == (1,)

    # 3) 测试商店一键自检
    ok, msg = run_shop_self_test(cfg_no_sell, client=OpenAICompatClient(cfg_no_sell, transport=transport))
    assert ok is True
    assert "测试商店通过" in msg


def test_ai_effect_compiler_cache_and_zero_discard_held_rank_scoring(tmp_path):
    """未知知情者词条首次编译后持久化缓存（二次 0 调用），并解锁零弃牌/留手 K 算牌能力。"""
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        InformantEffectCache,
        OpenAICompatClient,
        enhance_informant_effect_with_ai,
    )

    cache = InformantEffectCache(tmp_path / "eff_cache.json")
    cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="qwen2.5", parse_effects=True)

    # 1) 零弃牌触发 ×3 可信度
    raw_zero = parse_informant_effect("绝境孤注", "当剩余弃牌次数为0时，×3可信度")
    assert raw_zero.conditional_uncertain is True

    t_zero, calls_zero = _mock_chat_transport({
        "condition_tag": "zero_discards",
        "add_rumor": 0,
        "add_cred": 0,
        "mult_cred": 3.0,
        "trigger_scope": "hand",
        "required_hand": None,
        "required_suit": None,
        "required_ranks": [],
        "face_only": False,
        "hold_trigger_ranks": [],
        "hold_trigger_mult": 1.0,
    })
    cli_zero = OpenAICompatClient(cfg, transport=t_zero)
    eff1 = enhance_informant_effect_with_ai(raw_zero, cfg, cache=cache, client=cli_zero)
    assert eff1.conditional_uncertain is False
    assert eff1.condition_tag == "zero_discards"
    assert eff1.mult_cred == pytest.approx(3.0)
    assert len(calls_zero) == 1

    # 二次调用命中本地缓存，0 次网络请求
    eff2 = enhance_informant_effect_with_ai(raw_zero, cfg, cache=cache, client=cli_zero)
    assert eff2.condition_tag == "zero_discards"
    assert len(calls_zero) == 1

    # 校验算分：有弃牌时不触发，弃牌归 0 时准确触发 ×3！
    pair = [_c(10, "star"), _c(10, "moon")]
    sc_with_disc = score_hand(pair, TableState(discards_left=2, informants=[eff1])).total_score
    sc_zero_disc = score_hand(pair, TableState(discards_left=0, informants=[eff1])).total_score
    assert sc_zero_disc == sc_with_disc * 3

    # 2) 留手 K 触发 ×1.5 可信度：算牌器自动优先把 K 留在手牌中不打出
    raw_hold = parse_informant_effect("幕后君主", "留在手牌中的每张K提供×1.5可信度")
    assert raw_hold.conditional_uncertain is True
    t_hold, _ = _mock_chat_transport({
        "condition_tag": "held_rank",
        "add_rumor": 0,
        "add_cred": 0,
        "mult_cred": 1.0,
        "trigger_scope": "hand",
        "required_hand": None,
        "required_suit": None,
        "required_ranks": [],
        "face_only": False,
        "hold_trigger_ranks": [13],
        "hold_trigger_mult": 1.5,
    })
    eff_hold = enhance_informant_effect_with_ai(raw_hold, cfg, cache=cache, client=OpenAICompatClient(cfg, transport=t_hold))
    assert eff_hold.condition_tag == "held_rank"
    assert eff_hold.hold_trigger_ranks == (13,)

    # 手牌有一对 Q、一对 K、两张散牌，且无弃牌：保留两张 K 在手给对子 Q 叠 ×2.25 远高于打出对子 K！
    hand = [_c(12, "star"), _c(12, "moon"), _c(13, "feather"), _c(13, "rose"), _c(4, "star")]
    rec = recommend_action(hand, DeckTracker(), TableState(discards_left=0, plays_left=1, target_score=9999, informants=[eff_hold]))
    assert rec.action == "play"
    assert all(c.rank != 13 for c in rec.cards)


def test_strategy_directive_guides_solver_and_wax_without_breaking_kill():
    """AI 战略指令引导火漆与算牌倾向，但绝不破坏一击斩杀优先铁律。"""
    from svhp.activities.redvine.rules import HandCard, StrategyDirective
    from svhp.activities.redvine.runner import _pick_wax_target_indices

    directive = StrategyDirective(
        archetype="月牙同花流",
        target_hands=("flush",),
        target_suit="moon",
        prefer_ranks=(14, 13),
    )
    # 1) 即使战略主攻月牙同花，当前已有三条能一击斩杀时仍必须立刻斩杀
    hand = [_c(14, "star"), _c(14, "moon"), _c(14, "feather"), _c(9, "moon"), _c(5, "moon"), _c(2, "rose")]
    st_kill = TableState(my_score=200, target_score=320, plays_left=3, discards_left=2)
    rec = recommend_action(hand, DeckTracker(), st_kill, directive=directive)
    assert rec.action == "play"
    assert rec.win_now is True

    # 2) 摧毁火漆应避开主攻花色 moon 与核心点数 A/K，专挑非主攻低牌 rose 2
    hcards = [
        HandCard(card=_c(2, "moon"), slot_index=0, rect=(0, 0, 10, 10), center=(5, 5)),
        HandCard(card=_c(3, "rose"), slot_index=1, rect=(10, 0, 20, 10), center=(15, 5)),
        HandCard(card=_c(14, "star"), slot_index=2, rect=(20, 0, 30, 10), center=(25, 5)),
    ]
    picked = _pick_wax_target_indices(hcards, 1, "lowest", None, directive=directive)
    assert picked == (1,)


def test_run_redvine_ai_shop_fallback_and_memory_persistence(tmp_path):
    """全自动商店接入 AI：成功时按 AI 顺序购入并兼容配置持久化；超时失败自动降级本地规则；结算自动写入战局记忆。"""
    from svhp.activities.redvine.ai_advisor import OpenAICompatClient
    from svhp.activities.redvine.memory import RunMemoryStore

    # 1) 新旧配置向后兼容读写
    cfg_path = tmp_path / "redvine.json"
    cfg_in = RedvineConfig(
        ai_enabled=True,
        ai_base_url="http://127.0.0.1:11434/v1",
        ai_model="qwen2.5",
        ai_allow_auto_sell=True,
        ai_memory_enabled=True,
        ai_table_rescue=True,
    )
    save_redvine_config(cfg_path, cfg_in)
    cfg_out = load_redvine_config(cfg_path)
    assert cfg_out.ai_enabled is True
    assert cfg_out.ai_model == "qwen2.5"
    assert cfg_out.ai_allow_auto_sell is True
    assert cfg_out.ai_table_rescue is True

    # 2) 商店页单步演练：注入 Mock AI 指定买 1 号槽汽水
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    card0 = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[0])
    card1 = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[1])
    ocr_shop = _FakeOcr({
        _roi_key("shop_title"): [_ocr_box("桌边服务", 480, 220)],
        _roi_key("shop_footer"): [
            _ocr_box("更换", 650, 960),
            _ocr_box("下一回合", 1220, 960),
        ],
        _roi_key("shop_clues"): [_ocr_box("20", 260, 80)],
        _roi_key("shop_informants"): [_ocr_box("知情者 1/5", 290, 230)],
        _roi_key("shop_wax"): [_ocr_box("火漆印章 0/2", 1600, 420)],
        card0: [_ocr_box("路人知情者", 650, 310), _ocr_box("打出单牌+10传闻", 650, 370), _ocr_box("购买 6", 650, 450)],
        card1: [_ocr_box("月光汽水", 1180, 310), _ocr_box("提升同花等级+1", 1180, 370), _ocr_box("购买 4", 1180, 450)],
    })
    transport, _ = _mock_chat_transport({
        "sell_owned_slots": [],
        "buy_slots": [1],
        "should_reroll": False,
        "strategy": {"archetype": "同花流", "target_hands": ["flush"], "target_suit": "moon"},
        "reason": "优先升级主攻同花汽水",
    })
    ai_cli = OpenAICompatClient(cfg_in.ai_settings(), transport=transport)
    mem_store = RunMemoryStore(tmp_path / "run_mem.json")
    ctx_shop = BotContext(_StaticSource(img), ocr=ocr_shop, input_backend=DryRunInput(), dry_run=True)
    msg_ai = run_redvine(ctx_shop, cfg_in, memory_store=mem_store, ai_client=ai_cli)
    assert "[AI]" in msg_ai
    assert "同花汽水" in msg_ai

    # 3) AI 超时报错时静默降级回本地 recommend_shop，不抛异常
    def _timeout_transport(_u, _h, _p, _t):
        raise TimeoutError("mock timeout")

    bad_cli = OpenAICompatClient(cfg_in.ai_settings(), transport=_timeout_transport)
    msg_fb = run_redvine(ctx_shop, cfg_in, memory_store=mem_store, ai_client=bad_cli)
    assert "[演练] 商店：" in msg_fb
    assert "[AI]" not in msg_fb

    # 4) 结算页自动落盘战局记忆
    ocr_res = _FakeOcr({
        _roi_key("result_footer"): [
            _ocr_box("跳过", 820, 900),
            _ocr_box("重新挑战", 1120, 900),
            _ocr_box("退出", 520, 900),
        ],
        _roi_key("result_center"): [_ocr_box("竞秘成功", 960, 420)],
    })
    ctx_res = BotContext(_StaticSource(img), ocr=ocr_res, input_backend=DryRunInput(), dry_run=True)
    run_redvine(ctx_res, RedvineConfig(claim_rewards=False, ai_memory_enabled=True), memory_store=mem_store)
    assert mem_store.stats().total == 1
    assert mem_store.stats().wins == 1


def test_redvine_panel_ai_controls_smoke(tmp_path):
    """离屏验证 RedvinePanel 新增 AI 战略大脑卡片、预设切换与持久化无报错。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    PySide6 = pytest.importorskip("PySide6.QtWidgets")
    app = PySide6.QApplication.instance() or PySide6.QApplication([])

    from svhp.activities.redvine.panel import RedvinePanel

    class _FakeHost:
        def is_busy(self) -> bool:
            return False

        def prefs_path(self, activity_id: str) -> Path:
            return tmp_path / f"{activity_id}.json"

        def run_auto_activity(self, *_a, **_kw) -> bool:
            return False

        def request_stop(self) -> None:
            pass

    panel = RedvinePanel(_FakeHost())  # type: ignore[arg-type]
    try:
        panel.chk_ai_enabled.setChecked(True)
        # 切换至「本地 Ollama」预设并勾选满槽换购
        panel.cmb_ai_preset.setCurrentIndex(4)
        panel.chk_ai_auto_sell.setChecked(True)
        cfg = panel.current_config()
        assert cfg.ai_enabled is True
        assert "11434" in cfg.ai_base_url
        assert cfg.ai_allow_auto_sell is True
        assert "已就绪" in panel.lbl_ai_status.text()
        reloaded = load_redvine_config(tmp_path / "redvine.json")
        assert reloaded.ai_enabled is True
        assert reloaded.ai_allow_auto_sell is True
        # 验证获取模型回调自动填充下拉框并持久化选中首项
        panel._on_ai_models_fetched(True, ["deepseek-chat", "deepseek-reasoner"], "API Key 验证通过")
        assert panel.cmb_ai_model.count() == 2
        assert panel.cmb_ai_model.currentText() == "deepseek-chat"
        assert load_redvine_config(tmp_path / "redvine.json").ai_model == "deepseek-chat"
    finally:
        panel.shutdown()
        panel.deleteLater()
        app.processEvents()


def test_fetch_available_models_filtering_sorting_auth_and_ollama_fallback():
    """验证检测 API Key 拉取可用模型：过滤非对话模型、置顶快模型、401 报错清晰且 Ollama 回退 /api/tags。"""
    import json as _json
    from svhp.activities.redvine.ai_advisor import AISettings, fetch_available_models

    # 1) 标准 OpenAI /models 过滤 embedding/whisper/tts，并将 deepseek-chat 排在 reasoner 之前
    def _mock_get_ok(url: str, headers: dict[str, str], _timeout: float):
        assert url == "https://api.example.com/v1/models"
        assert headers.get("Authorization") == "Bearer sk-test-key"
        return 200, _json.dumps({
            "data": [
                {"id": "text-embedding-3-large"},
                {"id": "whisper-1"},
                {"id": "deepseek-reasoner"},
                {"id": "deepseek-chat"},
                {"id": "gpt-4o-mini"},
            ]
        })

    cfg = AISettings(enabled=True, base_url="https://api.example.com/v1", api_key="sk-test-key", model="")
    ok, models, msg = fetch_available_models(cfg, get_transport=_mock_get_ok)
    assert ok is True
    assert "text-embedding-3-large" not in models
    assert "whisper-1" not in models
    assert models[0] == "deepseek-chat"
    assert models[-1] == "deepseek-reasoner"
    assert "验证通过" in msg

    # 2) 401 无效 Key 给出明确提示且不泄露 Key
    def _mock_get_401(_url, _headers, _timeout):
        return 401, '{"error":"invalid api key"}'

    ok401, models401, msg401 = fetch_available_models(cfg, get_transport=_mock_get_401)
    assert ok401 is False
    assert models401 == []
    assert "401" in msg401
    assert "sk-test-key" not in msg401

    # 3) 本地 Ollama /v1/models 404 时自动回退 /api/tags
    seen_urls: list[str] = []

    def _mock_ollama(url: str, _headers, _timeout):
        seen_urls.append(url)
        if url.endswith("/v1/models"):
            return 404, "not found"
        return 200, _json.dumps({"models": [{"name": "qwen2.5:14b"}, {"name": "bge-m3"}]})

    cfg_local = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", api_key="", model="")
    ok_o, models_o, _ = fetch_available_models(cfg_local, get_transport=_mock_ollama)
    assert ok_o is True
    assert models_o == ["qwen2.5:14b"]
    assert any(u.endswith("/api/tags") for u in seen_urls)


def test_positional_informant_ai_preferred_order_and_pre_sort_enhance():
    """验证位置联动知情者启用 AI preferred_order，普通卡安全回退本地铁律，且扫描排序前先应用 AI 词条编译。"""
    from svhp.activities.redvine.rules import (
        InformantEffect,
        plan_informant_reorder_moves,
    )

    e_add = parse_informant_effect("街头小贩", "打出时+6可信度")
    e_copy = parse_informant_effect("镜像模仿者", "复制下方相邻知情者的能力")
    e_xmult = parse_informant_effect("星月裁决者", "打出同花时×3可信度")

    # 1) 存在位置联动卡「镜像模仿者」：初始顺序 [星月裁决者, 街头小贩, 镜像模仿者]，
    #    AI 指定 [街头小贩, 镜像模仿者, 星月裁决者]（让模仿者紧贴在乘算卡上方复制 ×3！）
    cur = [e_xmult, e_add, e_copy]
    moves = plan_informant_reorder_moves(
        cur,
        preferred_order=["街头小贩", "镜像模仿者", "星月裁决者"],
    )
    assert len(moves) == 1  # LIS 最少 1 步把星月裁决者拖到最后即可！
    sim = list(cur)
    for f, t in moves:
        sim.insert(t, sim.pop(f))
    assert [e.name for e in sim] == ["街头小贩", "镜像模仿者", "星月裁决者"]

    # 2) 不存在任何位置联动卡时，即便传入倒序 preferred_order 也被安全拦截，强制守住「加算在前、乘算在后」铁律
    cur_plain = [e_xmult, e_add]
    moves_plain = plan_informant_reorder_moves(cur_plain, preferred_order=["星月裁决者", "街头小贩"])
    assert len(moves_plain) == 1
    sim_p = list(cur_plain)
    for f, t in moves_plain:
        sim_p.insert(t, sim_p.pop(f))
    assert [e.name for e in sim_p] == ["街头小贩", "星月裁决者"]

    # 3) _scan_and_prune_informants 排序前先走 enhance_fn：隐晦词条被编译为乘算后，当场被拖到最下方
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    pop_roi = _roi_key("informant_popup")
    pop_seq = [
        [_ocr_box("隐晦核弹", 500, 260), _ocr_box("罕见", 500, 310), _ocr_box("神秘仪式在最后触发", 500, 370)],
        [_ocr_box("街头小贩", 500, 260), _ocr_box("普通", 500, 310), _ocr_box("打出时+6可信度", 500, 370)],
    ]
    call_idx = [0]

    class _SeqPopupOcr:
        def read(self, image, *, roi=None, use_cache=None):
            if roi is not None and tuple(round(float(v), 4) for v in roi) == pop_roi:
                i = min(call_idx[0], len(pop_seq) - 1)
                call_idx[0] += 1
                return pop_seq[i]
            return []

    def _fake_enhance(eff: InformantEffect) -> InformantEffect:
        if eff.name == "隐晦核弹":
            return InformantEffect(
                name=eff.name,
                raw_text=eff.raw_text,
                mult_cred=3.0,
                conditional_uncertain=False,
                condition_tag="last_play",
            )
        return eff

    backend = DryRunInput()
    ctx = BotContext(
        _StaticSource(img),
        ocr=_SeqPopupOcr(),
        input_backend=backend,
        dry_run=True,
        **_fast_time_kwargs(),
    )
    st = TableState(informants_used=2, informants_cap=5)
    res_infs, _ = _scan_and_prune_informants(
        ctx,
        st,
        allow_sell=False,
        reorder=True,
        in_shop=False,
        enhance_fn=_fake_enhance,
    )
    assert [e.name for e in res_infs] == ["街头小贩", "隐晦核弹"]
    assert any(a.get("kind") == "drag" for a in backend.actions)


def test_reasoning_model_empty_content_retry_and_think_strip():
    """验证思考模型首轮 finish_reason=length 返回空 content 时自动扩容 max_tokens=4096 重试，且正确剥离 <think> 与统计 usage。"""
    import json as _json
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        OpenAICompatClient,
        extract_json_object,
    )

    # 1) 剥离 <think> 思考块（即使思考块里举例了假 JSON，也只取正文里的正式 JSON）
    raw_think = '<think>假设返回 {"buy_slots": [3]} 看看</think>\n```json\n{"buy_slots": [0, 1]}\n```'
    assert extract_json_object(raw_think) == {"buy_slots": [0, 1]}

    # 2) 首轮 max_tokens=2048 被思考耗尽 (finish_reason=length) -> 自动扩容至 4096 重试成功并记录 usage
    seen_payloads: list[dict] = []

    def _mock_reasoning(url: str, _headers, payload: dict, _timeout):
        seen_payloads.append(dict(payload))
        if payload["max_tokens"] < 4096:
            return 200, _json.dumps({
                "choices": [{
                    "finish_reason": "length",
                    "message": {"content": "", "reasoning_content": "先分析一下当前回合和线索..."},
                }]
            })
        return 200, _json.dumps({
            "usage": {
                "prompt_tokens": 420,
                "completion_tokens": 180,
                "completion_tokens_details": {"reasoning_tokens": 110},
            },
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": '{"buy_slots": [0], "should_reroll": false, "reason": "ok"}'},
            }],
        })

    cfg = AISettings(enabled=True, base_url="https://api.example.com/v1", api_key="sk-x", model="deepseek-v4-pro")
    cli = OpenAICompatClient(cfg, transport=_mock_reasoning)
    data, _ = cli.chat_json(system_prompt="sys", user_payload={"k": 1}, max_tokens=2048)
    assert data["buy_slots"] == [0]
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["max_tokens"] == 2048
    assert seen_payloads[1]["max_tokens"] == 4096
    assert cli.last_usage.get("reasoning_tokens") == 110


def test_table_ai_always_mode_passes_full_deck_tracker_and_skips_on_kill(tmp_path):
    """验证牌桌全程 AI 模式：常规非斩杀手牌自动调用 AI 并透传完整记牌器(总余量+花色+点数)+Top-3算分；一击斩杀直接秒出不浪费调用。"""
    import json as _json
    from svhp.activities.redvine.ai_advisor import OpenAICompatClient

    # 1) 旧配置仅含 ai_table_rescue=True 时无缝迁移为 ai_table_mode="rescue"
    old_cfg_path = tmp_path / "old_rv.json"
    old_cfg_path.write_text(_json.dumps({"ai_enabled": True, "ai_table_rescue": True}), encoding="utf-8")
    loaded_old = load_redvine_config(old_cfg_path)
    assert loaded_old.ai_table_mode == "rescue"

    # 2) 合成一手 6 张牌的常规局（plays_left=3, discards_left=2, 距离目标分差 2000，尚未斩杀）
    suits = ["star", "moon", "feather", "rose", "star", "moon"]
    ranks = [14, 14, 10, 8, 5, 2]
    canvas = _synth_hand_canvas(suits)

    def _make_table_ocr(target_score: int) -> _FakeOcr:
        return _FakeOcr({
            _roi_key("hud_actions"): [
                _ocr_box("弃牌(2)", 690, 690),
                _ocr_box("出牌(3)", 1220, 690),
            ],
            _roi_key("hud_top_right"): [_ocr_box(f"回合 3/8 我方 0 对方 {target_score}", 1680, 120)],
            _roi_key("hud_clues"): [_ocr_box("15", 380, 60)],
            _roi_key("hud_deck_count"): [_ocr_box("46/52", 1600, 1015)],
            _roi_key("hud_hand_count"): [_ocr_box("6/8", 960, 1010)],
            _roi_key("hud_informants"): [_ocr_box("知情者 0/5", 290, 145)],
            _roi_key("hud_wax"): [_ocr_box("火漆印章 0/2", 1600, 355)],
        })

    transport, calls = _mock_chat_transport({
        "action": "discard",
        "indices": [2, 3, 4, 5],
        "reason": "保留对子A，结合记牌器剩余牌库换四张牌冲葫芦",
    })
    cfg_always = RedvineConfig(
        ai_enabled=True,
        ai_base_url="http://127.0.0.1:11434/v1",
        ai_model="qwen2.5",
        ai_table_mode="always",
        auto_speed_up=False,
    )
    cli = OpenAICompatClient(cfg_always.ai_settings(), transport=transport)

    seq1 = iter(ranks)
    ctx_mid = BotContext(_StaticSource(canvas), ocr=_make_table_ocr(2000), input_backend=DryRunInput(), dry_run=True)
    msg_mid = run_redvine(
        ctx_mid,
        cfg_always,
        rank_matcher=lambda _p: (next(seq1), 0.99),
        ai_client=cli,
    )
    assert "AI牌桌决策" in msg_mid
    assert len(calls) == 1
    sent_user = _json.loads(calls[0]["payload"]["messages"][1]["content"])
    # 验证完整记牌器（总余量 + 四花色 + 各点数）以及本地 Top-3 出牌选项均已喂给 AI
    dt = sent_user["deck_tracker"]
    assert dt["remaining_total"] == 46
    assert set(dt["suits_remaining"].keys()) == {"星", "月", "羽", "玫"}
    assert dt["ranks_remaining"]["A"] == 2  # 手牌已有 2 张 A，牌库精准剩余 2 张 A！
    assert len(sent_user["top_play_options"]) >= 1
    assert "character" in sent_user

    # 3) 当目标分仅 80（对子 A 已能一击斩杀）时，直接本地秒出，0 次 AI 调用！
    calls.clear()
    seq2 = iter(ranks)
    ctx_kill = BotContext(_StaticSource(canvas), ocr=_make_table_ocr(80), input_backend=DryRunInput(), dry_run=True)
    msg_kill = run_redvine(
        ctx_kill,
        cfg_always,
        rank_matcher=lambda _p: (next(seq2), 0.99),
        ai_client=cli,
    )
    assert "一击斩杀" in msg_kill
    assert len(calls) == 0

    # 4) F8 急停穿透保护：若在 AI 思考期间用户按下 F8，AI 返回后立即中止且绝不发送键鼠点击
    stopped = [False]

    def _stop_mid_ai(url, headers, payload, timeout_s):
        stopped[0] = True
        return transport(url, headers, payload, timeout_s)

    cli_stop = OpenAICompatClient(cfg_always.ai_settings(), transport=_stop_mid_ai)
    backend_stop = DryRunInput()
    seq3 = iter(ranks)
    ctx_stop = BotContext(
        _StaticSource(canvas),
        ocr=_make_table_ocr(2000),
        input_backend=backend_stop,
        dry_run=True,
        stop_check=lambda: stopped[0],
    )
    with pytest.raises(StopRequested):
        run_redvine(
            ctx_stop,
            cfg_always,
            rank_matcher=lambda _p: (next(seq3), 0.99),
            ai_client=cli_stop,
        )
    assert len(backend_stop.actions) == 0


def test_shingled_10_cards_with_thin_dark_crack_and_verify_count_guard():
    """回归实机 Bug（10张叠瓦牌因暗纹裂出 1~3px 细缝被劈成 9 份导致 4/10 漏识、选牌核验错位拆毁同花）：
    验证 10 张叠瓦手牌出现 2px 垂直暗缝时仍稳定切出 10 张且弹起槽位 0 偏移；
    核验帧切分张数 != expected_count 时严禁拿错位槽位反选纠偏。
    """
    canvas = np.full((1080, 1920, 3), (38, 28, 24), dtype=np.uint8)
    suits = ["rose", "rose", "feather", "moon", "star", "feather", "moon", "feather", "star", "rose"]
    suit_bgr = {
        "star": (205, 95, 25),
        "moon": (42, 195, 232),
        "feather": (150, 190, 45),
        "rose": (55, 48, 200),
    }
    selected = {0, 1, 3, 4, 5}
    start_x = 507
    pitch = 90
    card_w, card_h = 111, 174
    base_y = 804
    for i, s in enumerate(suits):
        x0 = start_x + i * pitch
        y0 = base_y - (66 if i in selected else 0)
        x1, y1 = x0 + card_w, y0 + card_h
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (248, 248, 246), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (185, 185, 185), 1)
        cv2.circle(canvas, (x0 + 45, y0 + 100), 22, suit_bgr[s], -1)

    # 在第 10 张牌面中部人为制造 2px 垂直暗纹裂口（模拟人鱼剪影特效把白底掩码劈成两段）
    crack_x = start_x + 9 * pitch + 42
    cv2.rectangle(canvas, (crack_x, base_y), (crack_x + 2, base_y + card_h), (65, 55, 70), -1)

    slots = detect_card_slots(canvas, expected_count=10)
    assert len(slots) == 10
    assert {i for i, s in enumerate(slots) if s[3]} == selected






def test_hold_multiplier_counts_toward_one_hit_kill_and_table_rescue_guard():
    """回归：留手倍率有效分必须计入一击斩杀判断；生死局复核必须硬拦截越界下标与 0 弃牌幻觉。"""
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        OpenAICompatClient,
        review_critical_hand_with_ai,
    )
    from svhp.activities.redvine.rules import InformantEffect

    eff_hold = InformantEffect(
        name="幕后君主",
        raw_text="留在手牌中的每张K提供×1.5可信度",
        conditional_uncertain=False,
        condition_tag="held_rank",
        hold_trigger_ranks=(13,),
        hold_trigger_mult=1.5,
    )
    # 对子 Q 基础 (30+10+10)*2 = 100 分；留两张 K 在手 ×2.25 = 225 分，刚好 >= 目标差额 210，必须直接一击斩杀！
    hand = [_c(12, "star"), _c(12, "moon"), _c(13, "feather"), _c(13, "rose"), _c(4, "star")]
    st = TableState(my_score=0, target_score=210, plays_left=3, discards_left=2, informants=[eff_hold])
    rec = recommend_action(hand, DeckTracker(), st)
    assert rec.action == "play"
    assert rec.win_now is True
    assert rec.estimated_score >= 210
    assert all(c.rank != 13 for c in rec.cards)

    # 生死局复核硬校验：discards_left=0 时 AI 若幻觉返回 discard 必须拒绝；合法 play 正常通过
    ai_cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="qwen2.5", table_rescue=True)
    t_bad, _ = _mock_chat_transport({"action": "discard", "indices": [0, 1], "reason": "幻觉弃牌"})
    ov_bad = review_critical_hand_with_ai(
        ai_cfg,
        hand=hand,
        state=TableState(my_score=0, target_score=999, plays_left=1, discards_left=0),
        owned_informants=[],
        deck_suit_counts={"star": 10, "moon": 10, "feather": 10, "rose": 10},
        local_action="play",
        local_indices=[0, 1],
        local_est_score=100,
        local_reason="test",
        client=OpenAICompatClient(ai_cfg, transport=t_bad),
    )
    assert ov_bad is None

    t_ok, _ = _mock_chat_transport({"action": "play", "indices": [2, 3], "reason": "改打对子K"})
    ov_ok = review_critical_hand_with_ai(
        ai_cfg,
        hand=hand,
        state=TableState(my_score=0, target_score=999, plays_left=1, discards_left=0),
        owned_informants=[],
        deck_suit_counts={"star": 10, "moon": 10, "feather": 10, "rose": 10},
        local_action="play",
        local_indices=[0, 1],
        local_est_score=100,
        local_reason="test",
        client=OpenAICompatClient(ai_cfg, transport=t_ok),
    )
    assert ov_ok is not None
    assert ov_ok.action == "play"
    assert ov_ok.indices == (2, 3)


def test_free_shop_offers_and_speed_token_clue_filter(tmp_path):
    """回归实机 Bug：免费商品(price=0)严禁被静默拦截；商店左上角 2.0x 倍速按钮绝不误读成 2 线索。"""
    from svhp.activities.redvine.ai_advisor import AISettings, OpenAICompatClient, plan_shop_with_ai
    from svhp.activities.redvine.memory import RunMemoryStore
    from svhp.activities.redvine.solver import find_shop_swap_upgrade

    # 1) parse_shop_offers 必须过滤 2.0x 倍速字样读取真实线索 35，并正确解析「免费」商品为 price=0
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    card0_roi = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[0])
    ocr = _FakeOcr({
        _roi_key("shop_clues"): [
            _ocr_box("2.0x", 210, 58),
            _ocr_box("35", 365, 58),
        ],
        card0_roi: [
            _ocr_box("最后一战", 520, 310),
            _ocr_box("最后一次出牌×3可信度", 520, 380),
            _ocr_box("免费", 520, 465),
        ],
    })
    offers, clues = parse_shop_offers(img, ocr)
    assert clues == 35
    assert len(offers) == 1
    assert offers[0].name == "最后一战"
    assert offers[0].price == 0

    # 2) AI 商店硬校验与本地推荐/以旧换新均必须允许购入 price=0 的免费神卡
    st = TableState(round_index=13, total_rounds=14, clues=8, informants_used=4, informants_cap=5)
    ai_cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="qwen2.5")
    t_free, _ = _mock_chat_transport({
        "sell_owned_slots": [],
        "buy_slots": [0],
        "should_reroll": False,
        "strategy": {"archetype": "乘算冲刺", "target_hands": ["full_house"]},
        "reason": "免费拿下×3乘算神卡最后一战",
    })
    plan = plan_shop_with_ai(
        ai_cfg,
        offers=offers,
        clues=8,
        state=st,
        owned_informants=[],
        memory_store=RunMemoryStore(tmp_path / "m.json"),
        client=OpenAICompatClient(ai_cfg, transport=t_free),
    )
    assert plan is not None
    assert plan.buy_slots == (0,)

    local_rec = recommend_shop(offers, 8, st, keep_interest=True, urgent_power_gap=True)
    assert [o.slot_index for o in local_rec.buy_order] == [0]

    full_st = TableState(round_index=13, total_rounds=14, clues=2, informants_used=5, informants_cap=5)
    swap = find_shop_swap_upgrade(offers, 2, full_st)
    assert swap is not None and swap[0].name == "最后一战"


def test_ai_client_retry_respects_timeout_budget(monkeypatch):
    """回归实机超时翻倍 Bug：思考耗尽 length 重试必须受剩余 timeout_s 总预算约束，余量不足绝不再发第 2 次拖到 30s+。"""
    import json

    import svhp.activities.redvine.ai_advisor as adv
    from svhp.activities.redvine.ai_advisor import AIClientError, AISettings, OpenAICompatClient

    fake_clock = [100.0]
    monkeypatch.setattr(adv.time, "perf_counter", lambda: fake_clock[0])

    # 场景 A：首包已耗时 17.5s（timeout_s=20.0，剩余仅 2.5s < 4.0s），绝不能再发第 2 次请求
    calls_a: list[tuple[int, float]] = []

    def _slow_length_transport(_url, _headers, payload, timeout_s):
        calls_a.append((int(payload["max_tokens"]), float(timeout_s)))
        fake_clock[0] += 17.5
        body = json.dumps({
            "choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "思考中..."}}],
            "usage": {"completion_tokens": 2048, "reasoning_tokens": 2048},
        })
        return 200, body

    cli_a = OpenAICompatClient(
        AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="deepseek-v4-1-flash", timeout_s=20.0),
        transport=_slow_length_transport,
    )
    with pytest.raises(AIClientError):
        cli_a.chat_json(system_prompt="sys", user_payload={"k": 1}, max_tokens=2048)
    assert len(calls_a) == 1

    # 场景 B：首包仅耗时 5.0s（剩余 15.0s >= 4.0s），允许用剩余预算扩容至 4096 重试 1 次成功返回
    calls_b: list[tuple[int, float]] = []

    def _fast_then_ok_transport(_url, _headers, payload, timeout_s):
        calls_b.append((int(payload["max_tokens"]), float(timeout_s)))
        fake_clock[0] += 5.0
        if len(calls_b) == 1:
            body = json.dumps({
                "choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "思考中..."}}]
            })
            return 200, body
        body = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"ok": True})}}],
            "usage": {"completion_tokens": 900, "reasoning_tokens": 750},
        })
        return 200, body

    cli_b = OpenAICompatClient(
        AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="deepseek-v4-1-flash", timeout_s=20.0),
        transport=_fast_then_ok_transport,
    )
    parsed, _ = cli_b.chat_json(system_prompt="sys", user_payload={"k": 1}, max_tokens=2048)
    assert parsed == {"ok": True}
    assert len(calls_b) == 2
    assert calls_b[1][0] == 4096
    assert 14.0 <= calls_b[1][1] <= 15.5
    assert "思考750tok" in cli_b.format_usage_diag()


def test_shop_ai_sell_then_buy_immediately_and_exit_debounce(tmp_path):
    """回归实机 Bug：商店 AI 卖旧换新后应同轮直接连买（免二次调 AI 误读线索）；点下一回合后退店过渡帧严禁重复调用商店 AI。"""
    import json

    from svhp.activities.redvine.ai_advisor import OpenAICompatClient
    from svhp.activities.redvine.memory import RunMemoryStore

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    card0_roi = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[0])
    card1_roi = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[1])

    shop_ocr = _FakeOcr({
        _roi_key("shop_title"): [_ocr_box("桌边服务", 510, 250)],
        _roi_key("shop_footer"): [_ocr_box("更换 5", 748, 968), _ocr_box("下一回合", 1205, 967)],
        _roi_key("shop_clues"): [_ocr_box("2.0x", 210, 58), _ocr_box("24", 365, 58)],
        _roi_key("shop_informants"): [_ocr_box("知情者 1/1", 280, 220)],
        _roi_key("shop_wax"): [_ocr_box("火漆印章 0/2", 1620, 410)],
        _roi_key("shop_informant_popup"): [
            _ocr_box("衔尾之冠", 520, 300),
            _ocr_box("普通", 520, 340),
            _ocr_box("弃牌获得传闻", 520, 390),
            _ocr_box("出售 2", 520, 440),
        ],
        card0_roi: [
            _ocr_box("杂货商", 520, 310),
            _ocr_box("散证+10传闻", 520, 380),
            _ocr_box("购买 6", 520, 465),
        ],
        card1_roi: [
            _ocr_box("加冕", 1120, 310),
            _ocr_box("打出KQ时×2可信度", 1120, 380),
            _ocr_box("购买 10", 1120, 465),
        ],
    })

    ai_calls = 0

    def _shop_transport(_url, _headers, _payload, _timeout_s):
        nonlocal ai_calls
        ai_calls += 1
        body = json.dumps({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({
                        "sell_owned_slots": [0],
                        "buy_slots": [1],
                        "should_reroll": False,
                        "strategy": {"archetype": "加冕乘算", "target_hands": ["flush"]},
                        "reason": "卖衔尾之冠直接换买加冕",
                    }, ensure_ascii=False)
                },
            }]
        })
        return 200, body

    cfg = RedvineConfig(
        ai_enabled=True,
        ai_base_url="http://127.0.0.1:11434/v1",
        ai_model="qwen2.5",
        ai_allow_auto_sell=True,
        ai_memory_enabled=True,
    )
    cli = OpenAICompatClient(cfg.ai_settings(), transport=_shop_transport)
    backend = DryRunInput()
    ctx = BotContext(
        _StaticSource(img),
        ocr=shop_ocr,
        input_backend=backend,
        dry_run=False,
        **_fast_time_kwargs(),
    )
    # 跑 2 步：第 1 步卖槽位 1 + 直接顺延买槽位 2「加冕」+ 点「下一回合」；第 2 步模拟仍停在退店过渡帧，必须跳过 AI 直接补点「下一回合」
    with pytest.raises(StopRequested):
        run_redvine(
            ctx,
            cfg,
            max_steps=2,
            single_step=False,
            memory_store=RunMemoryStore(tmp_path / "m.json"),
            ai_client=cli,
        )
    assert ai_calls == 1
    # 必须点击过「出售」(520, 440) 与「购买 10」(1120, 465) 以及「下一回合」(1205, 967)
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (520, 440) in clicks
    assert (1120, 465) in clicks
    assert clicks.count((1205, 967)) >= 2


def test_odd_parity_duplicate_deck_tracker_trailing_comma_and_failed_sell_guard(tmp_path):
    """回归审查发现的 4 项隐蔽缺陷：奇数排除J/K含A、双份牌库幂等记牌、JSON尾逗号容错、卖卡被宿命拦截时满槽不盲买。"""
    import json

    from svhp.activities.redvine.ai_advisor import OpenAICompatClient, extract_json_object
    from svhp.activities.redvine.memory import RunMemoryStore

    # 1) 奇数至上：A/9/7/5/3 触发，J(11)/Q(12)/K(13) 及偶数绝不触发
    eff_odd = parse_informant_effect("奇数至上", "奇数传闻计分时 +30传闻 +4可信度")
    assert eff_odd.parity == "odd"
    for r in (3, 5, 7, 9, 14):
        assert eff_odd.matches_card(_c(r, "rose")) is True
    for r in (2, 4, 6, 8, 10, 11, 12, 13):
        assert eff_odd.matches_card(_c(r, "rose")) is False

    # 2) DeckTracker：06 库拉蒂双套月亮/羽毛牌库，同帧摸到两张 ☾A 立即扣 2 张且重复观测幂等；出掉 1 张后仍精准追踪
    tk = DeckTracker(character_index=6)
    assert tk.suit_counts()["moon"] == 26
    tk.observe_hand([_c(14, "moon"), _c(14, "moon")])
    tk.observe_hand([_c(14, "moon"), _c(14, "moon")])
    assert tk.suit_counts()["moon"] == 24
    tk.mark_consumed([_c(14, "moon")])
    tk.observe_hand([_c(14, "moon")])
    assert tk.suit_counts()["moon"] == 24

    # 3) JSON 尾逗号容错
    parsed = extract_json_object('{"action": "play", "indices": [0, 1,], "reason": "ok",}')
    assert parsed["action"] == "play" and parsed["indices"] == [0, 1]

    # 4) 商店 AI 计划卖宿命槽位 1 后买槽位 2 知情者；现场发现宿命跳过出售(sold_cnt=0)时，满槽严禁继续点购买槽位 2 知情者！
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    card1_roi = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[1])
    shop_ocr = _FakeOcr({
        _roi_key("shop_title"): [_ocr_box("桌边服务", 510, 250)],
        _roi_key("shop_footer"): [_ocr_box("更换 5", 748, 968), _ocr_box("下一回合", 1205, 967)],
        _roi_key("shop_clues"): [_ocr_box("20", 365, 58)],
        _roi_key("shop_informants"): [_ocr_box("知情者 1/1", 280, 220)],
        _roi_key("shop_wax"): [_ocr_box("火漆印章 0/2", 1620, 410)],
        _roi_key("shop_informant_popup"): [
            _ocr_box("加冕", 520, 300),
            _ocr_box("稀有", 520, 340),
            _ocr_box("宿命：无法卖出或摧毁", 520, 390),
        ],
        card1_roi: [
            _ocr_box("星月裁决者", 1120, 310),
            _ocr_box("打出同花时×2.5可信度", 1120, 380),
            _ocr_box("购买 8", 1120, 465),
        ],
    })
    cfg = RedvineConfig(
        ai_enabled=True,
        ai_base_url="http://127.0.0.1:11434/v1",
        ai_model="qwen2.5",
        ai_allow_auto_sell=True,
        ai_memory_enabled=True,
    )
    t_sell_fail, _ = _mock_chat_transport({
        "sell_owned_slots": [0],
        "buy_slots": [1],
        "should_reroll": False,
        "strategy": {"archetype": "同花"},
        "reason": "尝试卖槽1换槽2",
    })
    cli = OpenAICompatClient(cfg.ai_settings(), transport=t_sell_fail)
    backend = DryRunInput()
    ctx = BotContext(
        _StaticSource(img),
        ocr=shop_ocr,
        input_backend=backend,
        dry_run=False,
        **_fast_time_kwargs(),
    )
    with pytest.raises(StopRequested):
        run_redvine(
            ctx,
            cfg,
            max_steps=1,
            single_step=False,
            memory_store=RunMemoryStore(tmp_path / "m.json"),
            ai_client=cli,
        )
    clicks = [(a["x"], a["y"]) for a in backend.actions if a["kind"] == "click"]
    assert (1120, 465) not in clicks  # 卖卡被宿命跳过后，满槽绝不盲点购买知情者
    assert (1205, 967) in clicks      # 正常点「下一回合」离开


def test_enchanted_informants_not_misclassified_as_wax_when_full_slots(tmp_path):
    """回归实机 Bug（R8/R9/R13 满槽 5/5 仍盲买互斥集/镜中之冠/刺客）：
    带「恐惧/愉悦/狡猾/宿命/摧毁」词条的知情者绝不能误判成火漆(wax)绕过满槽校验！
    """
    from svhp.activities.redvine.ai_advisor import AISettings, OpenAICompatClient, plan_shop_with_ai
    from svhp.activities.redvine.memory import RunMemoryStore
    from svhp.activities.redvine.rules import classify_shop_offer_kind

    # 1) 带附魔/摧毁效果的高阶知情者 -> 一律判为 informant
    assert classify_shop_offer_kind("互斥集", "打出不含对子时+12可信度 恐惧：传闻+60") == "informant"
    assert classify_shop_offer_kind("刺客", "回合开始时摧毁右侧知情者并永久获得其倍率 愉悦：×1.5可信度") == "informant"
    assert classify_shop_offer_kind("刺客", "摧毁相邻卡并获得可信度 恐惧：+60传闻") == "informant"
    assert classify_shop_offer_kind("镜中之冠", "双发可信度+8 狡猾：+10可信度") == "informant"
    assert classify_shop_offer_kind("流滴之冠", "打出的传闻包含连环类型 +12可信度 愉悦：可信度x1.5") == "informant"
    assert classify_shop_offer_kind("加冕", "计分时，K与Q x2可信度 恐惧：传闻+50 宿命：无法卖出或摧毁") == "informant"

    # 2) 真正的火漆印章 -> 仍准确判为 wax
    assert classify_shop_offer_kind("取悦", "为1张选定传闻赋予愉悦效果，打出计分时×1.5可信度") == "wax"
    assert classify_shop_offer_kind("生息", "将最多3张选定牌转换为玫瑰花色") == "wax"
    assert classify_shop_offer_kind("神秘火漆", "取悦：赋予×1.5可信度") == "wax"
    assert classify_shop_offer_kind("溢流", "秘密线索数量加倍") == "wax"
    assert classify_shop_offer_kind("熄迹", "为1张选定牌添加蛰伏效果") == "wax"

    # 3) 5/5 满槽且火漆 0/2 空槽时：未先卖卡绝不能买「互斥集」「刺客」；先卖 1 张非宿命旧卡后可买 1 张
    offers = [
        ShopOffer(0, "互斥集", "恐惧：+60传闻", price=6, kind=classify_shop_offer_kind("互斥集", "恐惧：+60传闻")),
        ShopOffer(1, "刺客", "摧毁相邻知情者，愉悦：×1.5可信度", price=0, kind=classify_shop_offer_kind("刺客", "摧毁相邻知情者，愉悦：×1.5可信度")),
    ]
    assert offers[0].kind == "informant" and offers[1].kind == "informant"
    st_full = TableState(round_index=13, total_rounds=14, clues=50, informants_used=5, informants_cap=5, wax_used=0, wax_cap=2)
    owned = [parse_informant_effect(f"旧卡{i}", "+4可信度") for i in range(5)]
    ai_cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="qwen2.5", allow_auto_sell=True)

    # AI 未先卖卡就试图买 [1, 0] -> 必须被满槽硬校验全部拦截
    t_no_sell, _ = _mock_chat_transport({
        "sell_owned_slots": [],
        "buy_slots": [1, 0],
        "should_reroll": False,
        "strategy": {"archetype": "成对"},
        "reason": "误以为能买",
    })
    p_blocked = plan_shop_with_ai(
        ai_cfg,
        offers=offers,
        clues=50,
        state=st_full,
        owned_informants=owned,
        memory_store=RunMemoryStore(tmp_path / "m1.json"),
        client=OpenAICompatClient(ai_cfg, transport=t_no_sell),
    )
    assert p_blocked is not None
    assert p_blocked.buy_slots == ()

    # AI 先卖 1 张旧卡再买 [1, 0] -> 仅放行第 1 张（腾出 1 槽）
    t_sell_one, _ = _mock_chat_transport({
        "sell_owned_slots": [0],
        "buy_slots": [1, 0],
        "should_reroll": False,
        "strategy": {"archetype": "成对"},
        "reason": "卖旧换刺客",
    })
    p_ok = plan_shop_with_ai(
        ai_cfg,
        offers=offers,
        clues=50,
        state=st_full,
        owned_informants=owned,
        memory_store=RunMemoryStore(tmp_path / "m2.json"),
        client=OpenAICompatClient(ai_cfg, transport=t_sell_one),
    )
    assert p_ok is not None
    assert p_ok.sell_owned_slots == (0,)
    assert p_ok.buy_slots == (1,)


def test_cost_and_speed_plan_a_effort_fallback_scaling_cache_and_compact_payload(tmp_path):
    """验证方案 A 全部 4 项省钱+提速优化：
    1) reasoning_effort 正常透传（low/minimal/none）与 default 不传；不支持的端点 400 自动降级并会话缓存；
    2) 成长卡词条模板缓存归一化：当前倍率从 ×1.15 涨到 ×1.45 时 0 次重复调 AI 且实时更新倍率；
    3) 牌桌/商店/记忆 Payload 显著紧凑化且不丢关键信息；
    4) RedvineConfig 持久化 ai_reasoning_effort 并兼容旧配置文件。
    """
    import json

    import svhp.activities.redvine.ai_advisor as adv
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        InformantEffectCache,
        OpenAICompatClient,
        enhance_informant_effect_with_ai,
    )
    from svhp.activities.redvine.memory import build_run_memory_record, format_memories_for_prompt
    from svhp.activities.redvine.rules import InformantEffect

    # 1) reasoning_effort 透传与 400 自动降级 + 缓存记忆
    adv._REASONING_UNSUPPORTED.clear()
    sent_payloads: list[dict] = []

    def _reject_effort_once(_url, _headers, payload, _timeout_s):
        sent_payloads.append(dict(payload))
        if "reasoning_effort" in payload:
            return 400, '{"error":"Unknown parameter: reasoning_effort"}'
        return 200, json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}]})

    cli_fb = OpenAICompatClient(
        AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="legacy-model", reasoning_effort="low"),
        transport=_reject_effort_once,
    )
    res1, _ = cli_fb.chat_json(system_prompt="sys", user_payload={"x": 1})
    assert res1 == {"ok": True}
    assert len(sent_payloads) == 2
    assert sent_payloads[0].get("reasoning_effort") == "low"
    assert "reasoning_effort" not in sent_payloads[1]
    # 第二次同端点同模型调用必须直接记住不支持，零试错 1 次直达
    res2, _ = cli_fb.chat_json(system_prompt="sys", user_payload={"x": 2})
    assert res2 == {"ok": True}
    assert len(sent_payloads) == 3
    assert "reasoning_effort" not in sent_payloads[2]

    # default 档位不发送 reasoning_effort
    sent_default: list[dict] = []

    def _cap_default(_url, _headers, payload, _timeout_s):
        sent_default.append(dict(payload))
        return 200, json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}]})

    cli_def = OpenAICompatClient(
        AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="new-model", reasoning_effort="default"),
        transport=_cap_default,
    )
    cli_def.chat_json(system_prompt="sys", user_payload={"x": 1})
    assert "reasoning_effort" not in sent_default[0]

    # 2) 成长卡词条模板缓存归一化：蛰伏者从 ×1.15 涨到 ×1.45 仅调 1 次 AI 且倍率实时更新
    compile_calls = 0

    def _compile_transport(_url, _headers, _payload, _timeout_s):
        nonlocal compile_calls
        compile_calls += 1
        return 200, json.dumps({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({
                        "condition_tag": "scaling",
                        "add_rumor": 0,
                        "add_cred": 0.0,
                        "mult_cred": 1.15,
                        "trigger_scope": "hand",
                        "required_hand": None,
                        "required_suit": None,
                        "required_ranks": [],
                        "face_only": False,
                        "hold_trigger_ranks": [],
                        "hold_trigger_mult": 1.0,
                    })
                },
            }]
        })

    cache = InformantEffectCache(tmp_path / "eff_cache.json")
    cfg_eff = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="m1", parse_effects=True)
    cli_eff = OpenAICompatClient(cfg_eff, transport=_compile_transport)

    e1 = InformantEffect(
        name="蛰伏者",
        raw_text="每使用1张火漆，这名知情者获得×0.15可信度（当前可信度×1.15）",
        conditional_uncertain=True,
    )
    e2 = InformantEffect(
        name="蛰伏者",
        raw_text="每使用1张火漆，这名知情者获得×0.15可信度（当前可信度×1.45）",
        conditional_uncertain=True,
    )
    out1 = enhance_informant_effect_with_ai(e1, cfg_eff, cache=cache, client=cli_eff)
    out2 = enhance_informant_effect_with_ai(e2, cfg_eff, cache=cache, client=cli_eff)
    # 新局刚买初始 ×1.00 蛰伏者命中模板缓存时，必须实时回落至 1.0，绝不把上一局 ×1.45 带进新局！
    e_reset = InformantEffect(
        name="蛰伏者",
        raw_text="每使用1张火漆，这名知情者获得×0.15可信度（当前可信度×1.00）",
        conditional_uncertain=True,
    )
    out_reset = enhance_informant_effect_with_ai(e_reset, cfg_eff, cache=cache, client=cli_eff)
    assert compile_calls == 1
    assert out1.mult_cred == pytest.approx(1.15)
    assert out2.mult_cred == pytest.approx(1.45)
    assert out_reset.mult_cred == pytest.approx(1.0)

    # 3) 记忆单行紧凑格式 + RedvineConfig 持久化 ai_reasoning_effort
    rec_m = build_run_memory_record(
        character_index=1,
        difficulty=8,
        victory=True,
        reached_round=14,
        total_rounds=14,
        max_single_hand=12912,
        final_clues=57,
        informant_names=["双射之冠", "蛰伏者"],
        upgraded_hands={"one_pair": 2},
        archetype="成对/两对",
    )
    compact_m = format_memories_for_prompt([rec_m])
    assert len(compact_m) == 1 and isinstance(compact_m[0], str)
    assert "01难8" in compact_m[0] and "双射之冠" in compact_m[0]

    cfg_path = tmp_path / "rv.json"
    save_redvine_config(cfg_path, RedvineConfig(ai_enabled=True, ai_reasoning_effort="minimal"))
    loaded = load_redvine_config(cfg_path)
    assert loaded.ai_reasoning_effort == "minimal"
    assert loaded.ai_settings().reasoning_effort == "minimal"

    # 4) Keep-Alive 连接池：验证复用同一连接、Gzip 解压及旧连接断开自动重连（零真网络）
    import gzip as _gzip
    import http.client as _hc

    created_conns: list[object] = []

    class _FakeResp:
        def __init__(self, data: bytes, *, gzipped: bool = False) -> None:
            self.status = 200
            self.will_close = False
            self._data = data
            self._gzipped = gzipped

        def read(self) -> bytes:
            return self._data

        def getheader(self, name: str) -> str:
            low = name.lower()
            if low == "content-encoding" and self._gzipped:
                return "gzip"
            if low == "connection":
                return "keep-alive"
            return ""

    class _FakeConn:
        def __init__(self, host, port, timeout=10.0) -> None:
            self.host, self.port, self.timeout = host, port, timeout
            self.sock = object()
            self.reqs = 0
            self.closed = False
            created_conns.append(self)

        def request(self, method, path, body=None, headers=None) -> None:
            self.reqs += 1
            # 模拟第 2 次在复用旧连接上发送时服务端主动断开，触发无感重连
            if len(created_conns) == 1 and self.reqs == 2:
                raise _hc.RemoteDisconnected("closed")

        def getresponse(self):
            payload = _gzip.compress(b'{"ok":true}')
            return _FakeResp(payload, gzipped=True)

        def close(self) -> None:
            self.closed = True
            self.sock = None

    pool = adv._KeepAliveHttpPool()
    old_http_conn = adv.http.client.HTTPConnection
    adv.http.client.HTTPConnection = _FakeConn  # type: ignore[assignment]
    try:
        st1, txt1 = pool.request("POST", "http://127.0.0.1:11434/v1/chat/completions", {"Content-Type": "application/json"}, b"{}", 5.0)
        assert st1 == 200 and txt1 == '{"ok":true}'
        assert len(created_conns) == 1
        # 第 2 次复用触发 RemoteDisconnected 后应自动新建连接成功返回
        st2, txt2 = pool.request("POST", "http://127.0.0.1:11434/v1/chat/completions", {"Content-Type": "application/json"}, b"{}", 5.0)
        assert st2 == 200 and txt2 == '{"ok":true}'
        assert len(created_conns) == 2
        # 第 3 次复用新建的健康连接，不再建第 3 条连接
        st3, txt3 = pool.request("POST", "http://127.0.0.1:11434/v1/chat/completions", {"Content-Type": "application/json"}, b"{}", 5.0)
        assert st3 == 200 and txt3 == '{"ok":true}'
        assert len(created_conns) == 2
    finally:
        adv.http.client.HTTPConnection = old_http_conn  # type: ignore[assignment]





def test_advisor_panel_never_calls_winid_from_background_thread(tmp_path: Path, monkeypatch):
    """回归：开启只读算牌浮窗且游戏不在前台时，绝不在后台线程调用 QWidget.winId() 引发 Qt 死锁未响应。"""
    import threading

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    PySide6 = pytest.importorskip("PySide6.QtWidgets")
    app = PySide6.QApplication.instance() or PySide6.QApplication([])

    import svhp.activities.redvine.panel as panel_mod
    import svhp.activities.redvine.runner as runner_mod
    import svhp.window as win_mod
    from svhp.activities.redvine.panel import RedvinePanel
    from svhp.window import WindowInfo

    main_tid = threading.get_ident()
    winid_call_tids: list[int] = []
    fg_checked = threading.Event()

    orig_create_overlay = panel_mod._create_overlay_widget

    def _wrapped_create_overlay(**kwargs):
        ov = orig_create_overlay(**kwargs)
        orig_win_id = ov.winId

        def _tracked_win_id():
            winid_call_tids.append(threading.get_ident())
            return orig_win_id()

        ov.winId = _tracked_win_id  # type: ignore[method-assign]
        return ov

    fake_win = WindowInfo(
        hwnd=987654,
        title="白银之城",
        class_name="UnrealWindow",
        pid=1234,
        exe_path="SilverPalace.exe",
        rect=(0, 0, 1920, 1080),
        ext_bounds=(0, 0, 1920, 1080),
        client_origin=(0, 0),
        client_size=(1920, 1080),
        is_visible=True,
        is_minimized=False,
        is_foreground=False,
    )

    monkeypatch.setattr(panel_mod, "_create_overlay_widget", _wrapped_create_overlay)
    monkeypatch.setattr(runner_mod, "find_game_windows", lambda include_minimized=False: [fake_win])
    monkeypatch.setattr(runner_mod, "fast_window_state", lambda _hwnd: (False, (0, 0), (1920, 1080)))

    def _fake_get_fg() -> int:
        fg_checked.set()
        return 111111

    monkeypatch.setattr(win_mod, "get_foreground_window", _fake_get_fg)
    monkeypatch.setattr(runner_mod, "get_foreground_window", _fake_get_fg)

    host = ActivityHost(data_dir=tmp_path)
    panel = RedvinePanel(host)
    try:
        panel._toggle_advisor()
        assert panel._advisor is not None
        assert panel._overlay_hwnd != 0
        # 等待后台线程实际走到 _is_game_or_overlay_foreground() 并查询 overlay_hwnd_getter
        assert fg_checked.wait(timeout=2.0), "后台算牌线程未在预期时间内完成前台窗口检测"
        app.processEvents()

        # 确认后台线程读取到的仍是主线程预缓存的纯整数句柄，且 winId() 从未在非主线程被调用
        assert panel._advisor._overlay_hwnd_getter is not None
        assert panel._advisor._overlay_hwnd_getter() == panel._overlay_hwnd
        assert winid_call_tids, "主线程应已预先缓存浮窗句柄"
        assert all(tid == main_tid for tid in winid_call_tids), (
            f"检测到后台线程跨线程调用 winId(): {winid_call_tids} (主线程={main_tid})"
        )

        # 关闭浮窗与销毁面板均应安全无异常
        panel._stop_advisor()
        assert panel._advisor is None
    finally:
        panel.shutdown()
        assert panel._overlay_hwnd == 0
        # 关闭后后台遗留回调安全忽略
        panel._emit_status_safe("late-status")
        panel._emit_snapshot_safe(runner_mod.AdvisorSnapshot(visible=False), None)
        panel.deleteLater()
        app.processEvents()


def test_deepseek_disable_thinking_protocol_and_name_effect_cache(tmp_path):
    """验证 DeepSeek/Qwen 关思考协议字段精准降级、非成长卡同名防重编缓存、牌桌 4096 预算与自检实诚警告。"""
    import json as _json
    import svhp.activities.redvine.ai_advisor as adv
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        InformantEffectCache,
        OpenAICompatClient,
        decide_table_action_with_ai,
        enhance_informant_effect_with_ai,
        run_shop_self_test,
    )
    from svhp.activities.redvine.rules import Card, TableState, parse_informant_effect

    adv._REASONING_UNSUPPORTED.clear()

    # 1) DeepSeek 模型在 none 档位同时发送 thinking={"type":"disabled"} 与 reasoning_effort="none"；
    #    若网关拒绝 reasoning_effort，应精准剥离它并保留 thinking={"type":"disabled"} 成功返回
    seen_ds: list[dict] = []

    def _ds_transport(_url, _headers, payload, _timeout_s):
        seen_ds.append(dict(payload))
        if "reasoning_effort" in payload:
            return 400, '{"error":"Unsupported parameter: reasoning_effort"}'
        return 200, _json.dumps(
            {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"action":"play","indices":[0,1],"reason":"测试"}'}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 45},
            }
        )

    ds_cfg = AISettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="deepseek-v4-1-flash",
        table_mode="always",
        reasoning_effort="none",
    )
    ds_cli = OpenAICompatClient(ds_cfg, transport=_ds_transport)
    hand = [Card(14, "star"), Card(14, "moon"), Card(7, "rose"), Card(3, "feather"), Card(2, "star")]
    dec = decide_table_action_with_ai(
        ds_cfg,
        hand=hand,
        state=TableState(round_index=10, total_rounds=14, plays_left=3, discards_left=2),
        owned_informants=[],
        deck_suit_counts={"star": 10, "moon": 10, "feather": 10, "rose": 10},
        local_action="play",
        local_indices=[0, 1],
        local_est_score=500,
        local_reason="测试",
        client=ds_cli,
    )
    assert dec is not None and dec.action == "play"
    assert seen_ds[0].get("thinking") == {"type": "disabled"}
    assert seen_ds[0].get("reasoning_effort") == "none"
    assert seen_ds[0].get("max_tokens") == 4096
    # 降级重试后：仅剥离 reasoning_effort，保留 thinking={"type":"disabled"}
    assert "reasoning_effort" not in seen_ds[1]
    assert seen_ds[1].get("thinking") == {"type": "disabled"}
    # 同会话再次调用：零试错直发仅带 thinking={"type":"disabled"}
    ds_cli.chat_json(system_prompt="s", user_payload={"x": 1})
    assert len(seen_ds) == 3
    assert "reasoning_effort" not in seen_ds[2]
    assert seen_ds[2].get("thinking") == {"type": "disabled"}

    # 2) Qwen 模型在 none 档位发送 enable_thinking=False
    seen_qw: list[dict] = []

    def _qw_transport(_url, _headers, payload, _timeout_s):
        seen_qw.append(dict(payload))
        return 200, '{"choices":[{"finish_reason":"stop","message":{"content":"{\\"ok\\":1}"}}]}'

    qw_cli = OpenAICompatClient(
        AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="qwen3-plus", reasoning_effort="none"),
        transport=_qw_transport,
    )
    qw_cli.chat_json(system_prompt="s", user_payload={"k": 1})
    assert seen_qw[0].get("enable_thinking") is False
    assert seen_qw[0].get("reasoning_effort") == "none"

    # 3) 非成长固定词条（如「平民史观」）：商店与牌桌 OCR 标点/前缀有差异时命中同名二级缓存，只编译 1 次
    cache = InformantEffectCache(tmp_path / "name_cache.json")
    compile_calls = 0

    def _compile_once(_url, _headers, _payload, _timeout_s):
        nonlocal compile_calls
        compile_calls += 1
        return 200, _json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"condition_tag":"unmodeled","add_rumor":50,"add_cred":0,"mult_cred":1.0}'
                        },
                    }
                ]
            }
        )

    eff_cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="deepseek-chat", reasoning_effort="none")
    eff_cli = OpenAICompatClient(eff_cfg, transport=_compile_once)
    shop_eff = parse_informant_effect("平民史观", "如果打出的牌均非人头牌且没有弃牌，额外+50传闻")
    table_eff = parse_informant_effect("平民史观", "普通·如果打出的牌均非人头牌且没有弃牌,额外+50传闻。")
    assert shop_eff.conditional_uncertain and table_eff.conditional_uncertain
    enhance_informant_effect_with_ai(shop_eff, eff_cfg, cache=cache, client=eff_cli)
    enhance_informant_effect_with_ai(table_eff, eff_cfg, cache=cache, client=eff_cli)
    assert compile_calls == 1, "商店与牌桌同一非成长知情者不应重复触发 AI 编译"

    # 4) 测试商店自检：若设定 none 却仍返回大量思考 token，输出明确警告提示
    def _still_thinking_transport(_url, _headers, _payload, _timeout_s):
        return 200, _json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"sell_owned_slots":[],"buy_slots":[0],"should_reroll":false,"strategy":{"archetype":"同花"},"reason":"买核心"}'
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 900,
                    "completion_tokens": 1800,
                    "completion_tokens_details": {"reasoning_tokens": 1650},
                },
            }
        )

    warn_cli = OpenAICompatClient(ds_cfg, transport=_still_thinking_transport)
    ok, msg = run_shop_self_test(ds_cfg, client=warn_cli)
    assert ok is True
    assert "忽略关思考参数" in msg and "1650" in msg


def test_shop_popup_bg_guard_steady_power_economy_hint_and_table_need_per_play():
    """验证商店背景串扰拦截、稳态单手战力校准、商店超额线索/乘算提示与牌桌均需/手达标线。"""
    import json as _json
    import numpy as np
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        OpenAICompatClient,
        decide_table_action_with_ai,
        plan_shop_with_ai,
    )
    from svhp.activities.redvine.rules import (
        Card,
        ScoreCalibrator,
        ShopOffer,
        TableState,
        parse_informant_effect,
    )
    from svhp.activities.redvine.vision import parse_informant_popup
    from svhp.vision import OcrBox

    # 1) 商店弹窗背景防串扰：未弹开误读「桌边服务」「四彩拉格」「(愉悦：x1.5可」一律过滤
    class _FakeOcr:
        def __init__(self, texts):
            self._texts = texts

        def read(self, _img, roi=None, use_cache=False):
            return [OcrBox(t, 0.99, ((0, 0), (50, 0), (50, 20), (0, 20))) for t in self._texts]

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for bad_texts in (
        ["桌边服务", "普通"],
        ["四彩拉格", "罕见"],
        ["(愉悦：x1.5可", "普通"],
        ["取悦", "普通"],
    ):
        nm, rar, desc, btn = parse_informant_popup(img, _FakeOcr(bad_texts), in_shop=True, slot_y=0.35)
        assert nm == "" and desc == "" and btn is None

    # 合法知情者（有出售按钮或宿命词条）正常放行
    nm_ok, rar_ok, desc_ok, btn_ok = parse_informant_popup(
        img,
        _FakeOcr(["蛰伏者", "罕见", "每手最后留手x1.5可信度", "出售"]),
        in_shop=True,
        slot_y=0.35,
    )
    assert nm_ok == "蛰伏者" and rar_ok == "罕见" and btn_ok is not None

    # 2) ScoreCalibrator 稳态单手均分：单手天胡爆发 5600 不应把稳态均分虚抬成 5600
    cal = ScoreCalibrator()
    cal.record("full_house", 3750, 5600)
    cal.record("two_pair", 2000, 2200)
    cal.record("two_pair", 2000, 2400)
    cal.record("two_pair", 2000, 2200)
    assert cal.max_observed_play_score() == 5600
    assert cal.typical_observed_play_score() == 3100

    # 3) 商店 AI payload 携带 xmult_count 与超额线索 economy_hint；牌桌 payload 携带「均需/手」
    seen_shop: list[dict] = []

    def _shop_t(_url, _headers, payload, _timeout_s):
        seen_shop.append(_json.loads(payload["messages"][1]["content"]))
        return 200, _json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"sell_owned_slots":[],"buy_slots":[],"should_reroll":true,"strategy":{"archetype":"两对"},"reason":"超额线索刷新找乘算"}'
                        },
                    }
                ]
            }
        )

    cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="deepseek-v4-1-flash", table_mode="always", reasoning_effort="none")
    owned = [
        parse_informant_effect("双子之冠", "打出成对时+15传闻"),
        parse_informant_effect("蛰伏者", "触发x1.5可信度"),
    ]
    st = TableState(round_index=9, total_rounds=14, clues=45, informants_used=5, informants_cap=5)
    plan = plan_shop_with_ai(
        cfg,
        offers=[ShopOffer(0, "杂货商", "散证+10传闻", price=4, kind="informant")],
        clues=45,
        state=st,
        owned_informants=owned,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        client=OpenAICompatClient(cfg, transport=_shop_t),
    )
    assert plan is not None and plan.should_reroll is True
    assert seen_shop[0]["xmult_count"] == 1
    assert "超额20线索" in seen_shop[0]["economy_hint"]

    seen_table: list[dict] = []

    def _table_t(_url, _headers, payload, _timeout_s):
        seen_table.append(_json.loads(payload["messages"][1]["content"]))
        return 200, _json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"action":"discard","indices":[0,3,4],"reason":"远低于均需，弃杂牌冲两对"}'},
                    }
                ]
            }
        )

    hand = [Card(14, "rose"), Card(10, "moon"), Card(10, "feather"), Card(8, "star"), Card(6, "moon")]
    dec = decide_table_action_with_ai(
        cfg,
        hand=hand,
        state=TableState(round_index=10, total_rounds=14, my_score=2808, target_score=10000, plays_left=3, discards_left=3),
        owned_informants=owned,
        deck_suit_counts={"star": 10, "moon": 10, "feather": 10, "rose": 10},
        local_action="play",
        local_indices=[1, 2],
        local_est_score=500,
        local_reason="成对",
        client=OpenAICompatClient(cfg, transport=_table_t),
    )
    assert dec is not None and dec.action == "discard"
    assert "均需2398/手" in seen_table[0]["score"]


def test_calibrator_anti_inversion_shop_empty_slot_and_observed_scores():
    """验证校准器上限4x防倒挂、商店空槽「暂无道具」拦截、牌桌透传实测均分与成长模板去噪。"""
    import json as _json
    import numpy as np
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        OpenAICompatClient,
        _effect_template_cache_key,
        decide_table_action_with_ai,
        plan_shop_with_ai,
    )
    from svhp.activities.redvine.rules import (
        Card,
        ScoreCalibrator,
        ShopOffer,
        TableState,
        parse_informant_effect,
    )
    from svhp.activities.redvine.vision import parse_shop_offers
    from svhp.vision import OcrBox

    # 1) ScoreCalibrator：单手 10x+ 极端波动夹紧 <=6.0，且向 two_pair/full_house 传导保底防成对倒挂压死两对
    cal = ScoreCalibrator()
    cal.record("one_pair", 400, 4800)  # 12x -> 夹紧 6.0
    cal.record("one_pair", 400, 4600)
    st = TableState(round_index=13, total_rounds=14)
    cal.apply_to_state(st)
    assert st.score_scale_by_hand["one_pair"] <= 6.0
    assert st.score_scale_by_hand["two_pair"] >= st.score_scale_by_hand["one_pair"] * 0.89
    assert st.score_scale_by_hand["full_house"] >= st.score_scale_by_hand["one_pair"] * 0.89

    # 2) parse_shop_offers：空槽「暂无道具」必须标为 sold_out=True
    class _ShopOcr:
        def read(self, _img, roi=None, use_cache=False):
            if roi is not None and roi[1] < 0.20:
                return [OcrBox("线索 15", 0.99, ((0, 0), (50, 0), (50, 20), (0, 20)))]
            return [OcrBox("暂无道具", 0.99, ((0, 0), (80, 0), (80, 20), (0, 20)))]

    offers, _ = parse_shop_offers(np.zeros((1080, 1920, 3), dtype=np.uint8), _ShopOcr())
    assert offers and all(o.sold_out for o in offers)

    # 3) 牌桌透传 observed_scores；后期仅 1 张乘算的商店 economy_hint 提醒找第 2 张乘算核
    seen_tbl: list[dict] = []

    def _tbl_t(_u, _h, payload, _t):
        seen_tbl.append(_json.loads(payload["messages"][1]["content"]))
        return 200, '{"choices":[{"finish_reason":"stop","message":{"content":"{\\"action\\":\\"play\\",\\"indices\\":[0,1,2,3,4],\\"reason\\":\\"同花实测9495直接打\\"}"}}]}'

    cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="deepseek-v4-1-flash", table_mode="always", reasoning_effort="none")
    hand = [Card(10, "moon"), Card(9, "moon"), Card(8, "moon"), Card(6, "moon"), Card(5, "moon")]
    dec = decide_table_action_with_ai(
        cfg,
        hand=hand,
        state=TableState(round_index=13, total_rounds=14, my_score=0, target_score=25000, plays_left=4, discards_left=3),
        owned_informants=[],
        deck_suit_counts={"star": 10, "moon": 8, "feather": 10, "rose": 10},
        local_action="play",
        local_indices=[0, 1, 2, 3, 4],
        local_est_score=3182,
        local_reason="同花",
        observed_hand_scores="实测均分:同花≈9495/三二互补≈9138",
        client=OpenAICompatClient(cfg, transport=_tbl_t),
    )
    assert dec is not None and "同花≈9495" in seen_tbl[0].get("observed_scores", "")

    seen_sh: list[dict] = []

    def _sh_t(_u, _h, payload, _t):
        seen_sh.append(_json.loads(payload["messages"][1]["content"]))
        return 200, '{"choices":[{"finish_reason":"stop","message":{"content":"{\\"sell_owned_slots\\":[],\\"buy_slots\\":[],\\"should_reroll\\":true,\\"strategy\\":{\\"archetype\\":\\"同花\\"},\\"reason\\":\\"找第2张乘算\\"}"}}]}'

    cfg_shop_sell = AISettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="deepseek-v4-1-flash",
        allow_auto_sell=True,
        table_mode="always",
        reasoning_effort="none",
    )
    plan_shop_with_ai(
        cfg_shop_sell,
        offers=[ShopOffer(0, "杂货商", "散证+10传闻", price=4, kind="informant")],
        clues=15,
        state=TableState(round_index=10, total_rounds=14, clues=15, informants_used=5, informants_cap=5),
        owned_informants=[parse_informant_effect("加冕", "触发x2.5可信度")],
        reroll_cost=5,
        client=OpenAICompatClient(cfg_shop_sell, transport=_sh_t),
    )
    assert "第2张" in seen_sh[0].get("economy_hint", "")

    # 4) 成长模板 key 去噪：商店与牌桌带品质/标点差异命中同一个模板 key
    k1 = _effect_template_cache_key("饱和集", "每次出牌+1可信度，当前+4可信度。")
    k2 = _effect_template_cache_key("饱和集", "普通·每次出牌+1可信度,当前+8可信度")
    assert k1 is not None and k1 == k2


def test_two_stage_scoring_diverse_play_options_and_no_sell_informant_for_wax():
    """验证两阶段计分顺序还原实机 3800、手牌候选按牌型去重、禁卖知情者买火漆与危急刷新放宽。"""
    import json as _json
    from svhp.activities.redvine.ai_advisor import AISettings, OpenAICompatClient, plan_shop_with_ai
    from svhp.activities.redvine.rules import (
        Card,
        DeckTracker,
        InformantEffect,
        ShopOffer,
        TableState,
        parse_informant_effect,
        score_hand,
    )
    from svhp.activities.redvine.solver import recommend_action

    # 1) 两阶段结算：模拟 R11 实机 QQ 成对（base 75传闻/8可信 + QQ20传闻 = 95传闻；
    #    计分牌阶段「加冕」每张Q×2 -> 8*2*2=32；知情者阶段「双子之冠」+8 -> 40；最终 95*40=3800 而非虚高 6080）
    st = TableState(hand_levels={"one_pair": 4})  # 30+45=75传闻, 2+6=8可信度
    crown = InformantEffect(
        name="加冕", raw_text="每张计分K或Q×2可信度", mult_cred=2.0, required_ranks=(12, 13), trigger_scope="per_card"
    )
    twins = InformantEffect(
        name="双子之冠", raw_text="打出包含成对时+8可信度", add_cred=8.0, required_hand="one_pair", trigger_scope="hand"
    )
    bd = score_hand([Card(12, "star"), Card(12, "rose")], st, informants=[twins, crown])
    assert bd.total_score == 3800

    # 2) 多样化候选：手牌含 AA88 + 杂牌，即使成对升到 Lv5，alternatives 也必须包含「两对」而非全是不同垫牌的成对
    st_lv5 = TableState(round_index=11, total_rounds=14, my_score=0, target_score=15000, plays_left=4, discards_left=0)
    st_lv5.hand_levels["one_pair"] = 5
    hand = [
        Card(14, "moon"), Card(14, "rose"), Card(13, "moon"), Card(12, "moon"),
        Card(11, "star"), Card(8, "moon"), Card(8, "feather"), Card(6, "star"),
    ]
    rec = recommend_action(hand, DeckTracker(), st_lv5, informants=[twins, crown])
    alt_types = [c.breakdown.hand_type for c in rec.alternatives]
    assert "two_pair" in alt_types[:3] and "one_pair" in alt_types[:3]
    assert len(set(alt_types[:3])) == 3, f"前3种可用牌型应去重展示不同牌型: {alt_types}"

    # 3) 商店硬拦截“卖知情者买火漆” + 危急/缺乘算时 7 线索(刷新5+余2)允许刷新
    def _mock_sell_for_wax(_u, _h, _p, _t):
        return 200, _json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"sell_owned_slots":[0],"buy_slots":[0],"should_reroll":true,"strategy":{"archetype":"两对"},"reason":"卖白板换献礼并刷新"}'
                        },
                    }
                ]
            }
        )

    cfg = AISettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="deepseek-v4-1-flash",
        allow_auto_sell=True,
        reasoning_effort="none",
    )
    owned = [parse_informant_effect("偶合之冠", "偶数牌+4可信度"), crown]
    shop_st = TableState(round_index=10, total_rounds=14, clues=12, informants_used=5, informants_cap=5, wax_used=0, wax_cap=2)
    plan = plan_shop_with_ai(
        cfg,
        offers=[ShopOffer(0, "献礼", "火漆：赋予选定1张牌×2可信度", price=5, kind="wax")],
        clues=12,
        state=shop_st,
        owned_informants=owned,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=3,
        client=OpenAICompatClient(cfg, transport=_mock_sell_for_wax),
    )
    assert plan is not None
    assert plan.sell_owned_slots == (), "买火漆绝不允许出售在场知情者！"
    assert plan.buy_slots == (0,)
    assert plan.should_reroll is True, "买完火漆余7线索(>=5+2)在后期缺乘算时应允许刷新"


def test_shop_slot1_popup_with_background_title_keeps_sell_button():
    """还原 19:35 场槽位 1 卖不掉 Bug：商店弹窗顶行混入背景「桌边服务」时绝不丢弃真实卡名与出售按钮。"""
    from svhp.activities.redvine.vision import compute_informant_slot_points, parse_informant_popup

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    slot1_y = compute_informant_slot_points(5, in_shop=True)[0][1]
    dyn_roi = (
        0.212,
        round(max(0.236, float(slot1_y) - 0.025), 4),
        0.376,
        round(min(0.760, float(slot1_y) + 0.225), 4),
    )
    ocr = _FakeOcr({
        dyn_roi: [
            _ocr_box("桌边服务", 470, 240),
            _ocr_box("守财奴", 470, 275),
            _ocr_box("出售", 514, 277),
            _ocr_box("罕见", 470, 305),
            _ocr_box("每回合结束额外获得4线索", 510, 345),
        ]
    })
    name, rarity, desc, sell_btn = parse_informant_popup(img, ocr, in_shop=True, slot_y=slot1_y)
    assert sell_btn is not None, "绝不能因混入「桌边服务」背景标题就丢弃真实「出售」按钮！"
    assert name == "守财奴"
    assert rarity == "罕见"
    assert "4线索" in desc


def test_calibrator_superset_floor_never_overwrites_observed_full_house():
    """还原 19:35 场 13634 分假斩杀 Bug：三条 4.33x 绝不能覆盖已经实测稳定在 1.16x 的三二互补！"""
    from svhp.activities.redvine.rules import ScoreCalibrator

    cal = ScoreCalibrator()
    # 三二互补实测稳定 1.16x
    cal.record("full_house", 3000, 3480)
    cal.record("full_house", 3000, 3480)
    # 三条偶发 4.33x
    cal.record("three_of_a_kind", 444, 1924)

    st = TableState()
    cal.apply_to_state(st)
    assert st.score_scale_by_hand["full_house"] == pytest.approx(1.16, abs=0.02)
    assert cal.max_real_sample("full_house") == 3480

    # 未实测过的四条仍可从 one_pair 高倍率获得保底传导防倒挂
    cal2 = ScoreCalibrator()
    cal2.record("one_pair", 200, 800)  # 4.0x
    st2 = TableState()
    cal2.apply_to_state(st2)
    assert st2.score_scale_by_hand["two_pair"] == pytest.approx(3.6, abs=0.02)


def test_parse_last_play_and_effective_xmult_score():
    """还原「最后一战」条件标记与有效乘算误判：纯本地保守不虚高，编译解锁后仅 plays_left==1 生效 ×3，有效乘算折算 0.5 张。"""
    from dataclasses import replace

    from svhp.activities.redvine.rules import effective_xmult_score, parse_informant_effect

    last_stand = parse_informant_effect("最后一战", "本回合最后一次出牌时，可信度×3")
    assert last_stand.condition_tag == "last_play"
    assert last_stand.conditional_uncertain is True
    assert last_stand.mult_cred == pytest.approx(3.0)

    # AI 编译解锁后：前 3 手不生效，仅最后 1 手触发 ×3
    compiled_last = replace(last_stand, conditional_uncertain=False)
    cards = [Card(12, "star"), Card(12, "moon")]
    bd_mid = score_hand(cards, TableState(plays_left=3), informants=[compiled_last])
    bd_end = score_hand(cards, TableState(plays_left=1), informants=[compiled_last])
    assert bd_end.total_score == bd_mid.total_score * 3

    boai = parse_informant_effect("博爱", "打出包含两对或三二互补时，×2可信度")
    assert effective_xmult_score([boai, compiled_last]) == pytest.approx(1.5)


def test_validate_shop_plan_blocks_selling_xmult_for_plain_card_and_forces_urgent_reroll():
    """还原 20:03 场 R7 卖火漆收藏家换霜雪之冠的自杀决策，以及 R10 揣 41 线索不刷新的问题。"""
    import json

    from svhp.activities.redvine.ai_advisor import AISettings, OpenAICompatClient, plan_shop_with_ai

    def _mock_suicide_swap(_url, _headers, payload, _timeout):
        # 确认 Prompt 中已显式给火漆收藏家标上成长乘算、霜雪之冠标上白板
        user_msg = payload["messages"][1]["content"]
        assert "成长乘算" in user_msg
        assert "白板" in user_msg
        return 200, json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"sell_owned_slots":[0],"buy_slots":[0],"should_reroll":false,'
                                '"strategy":{"archetype":"两对"},"reason":"免费霜雪之冠换掉火漆收藏家"}'
                            )
                        }
                    }
                ]
            }
        )

    cfg = AISettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="deepseek-v4-1-flash",
        allow_auto_sell=True,
        reasoning_effort="none",
    )
    wax_collector = parse_informant_effect("火漆收藏家", "每使用一张火漆印章，获得×0.15可信度，当前×1.45可信度")
    snow_offer = ShopOffer(0, "霜雪之冠", "星辰牌计分时+30传闻", price=0, kind="informant")
    shop_st = TableState(round_index=10, total_rounds=14, clues=41, informants_used=5, informants_cap=5, wax_used=0, wax_cap=2)
    plan = plan_shop_with_ai(
        cfg,
        offers=[snow_offer],
        clues=41,
        state=shop_st,
        owned_informants=[wax_collector],
        urgent_power_gap=True,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=3,
        client=OpenAICompatClient(cfg, transport=_mock_suicide_swap, sleep_fn=lambda _s: None),
    )
    assert plan is not None
    assert plan.sell_owned_slots == (), "绝不能允许卖掉成长乘算核「火漆收藏家」去换普通白板「霜雪之冠」！"
    assert plan.buy_slots == ()
    assert plan.should_reroll is True, "战力危急且手握 41 线索未买到乘算核时必须强制刷新！"


def test_openai_client_retries_transient_503_within_budget():
    """还原 20:03 场 R10 商店连续 503 billing_service_error：瞬态 503 短退避重试后自动恢复成功。"""
    import json

    from svhp.activities.redvine.ai_advisor import AISettings, OpenAICompatClient

    calls = {"n": 0}
    sleeps: list[float] = []

    def _flaky_transport(_url, _headers, _payload, _timeout):
        calls["n"] += 1
        if calls["n"] <= 2:
            return 503, '{"error":{"message":"Billing service temporarily unavailable","type":"billing_service_error"}}'
        return 200, json.dumps({"choices": [{"message": {"content": '{"action":"play","indices":[0,1]}'}}]})

    cfg = AISettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="deepseek-v4-1-flash",
        timeout_s=10.0,
        reasoning_effort="none",
    )
    cli = OpenAICompatClient(cfg, transport=_flaky_transport, sleep_fn=sleeps.append)
    data, _ms = cli.chat_json(system_prompt="test", user_payload={"k": 1})
    assert data["action"] == "play"
    assert calls["n"] == 3
    assert sleeps == [0.6, 1.2]


def test_shingled_10cards_selection_verify_ignores_right_neighbor_bleed(monkeypatch):
    """还原 19:35 场 10 张叠瓦选 [0,1,2,3] 误检槽位 4 弹起：绝不再反手点击取消槽位 5 把它点弹起。"""
    from svhp.activities.redvine import runner as rv_runner
    from svhp.activities.redvine.rules import HandCard

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    cards = [
        HandCard(
            card=Card(14 - (i % 10), "star"),
            slot_index=i,
            rect=(520 + i * 88, 820, 608 + i * 88, 960),
            center=(564 + i * 88, 890),
            selected=False,
        )
        for i in range(10)
    ]

    # 模拟点完 0,1,2,3 后，核验帧因左牌光晕把紧邻的槽位 4 也误检为 selected=True
    fake_slots = [
        ((520 + i * 88, 760 if i <= 4 else 820, 608 + i * 88, 900 if i <= 4 else 960), "star", 0.9, i <= 4)
        for i in range(10)
    ]
    monkeypatch.setattr(rv_runner, "detect_card_slots", lambda *_a, **_kw: fake_slots)

    inp = DryRunInput()
    ctx = BotContext(
        _StaticSource(img),
        ocr=_FakeOcr({}),
        input_backend=inp,
        dry_run=False,
        stop_check=lambda: False,
        sleep_fn=lambda _dt: None,
    )
    frame = ctx.grab()
    ok = rv_runner._select_and_verify_cards(
        ctx,
        frame,
        cards,
        (0, 1, 2, 3),
        {},
        hand_roi=REDVINE_ROIS["hand_area"],
        expected_count=10,
    )
    assert ok is True
    # 仅应点击目标 4 张牌，绝不应出现第 5 次点击去误触槽位 5！
    click_events = [a for a in inp.actions if a["kind"] == "click"]
    assert len(click_events) == 4


def test_raised_enlarged_card_disables_occluded_br_and_tightens_top_edge(monkeypatch):
    """还原弹起放大牌 ✿10 误识为 ✿Q：选中放大至 111x199 时禁用被右牌遮挡的右下角 br 校验，且收紧顶边剥离闭运算黑条。"""
    from svhp.activities.redvine import vision as rv_vis

    # 1) 构造 111x199 弹起放大卡片：左上角识别为 10(0.72)，若误走右下角会返回被遮挡残缺的 Q(0.99)
    enlarged_card = np.full((199, 111, 3), 245, dtype=np.uint8)
    calls: list[tuple[int, int]] = []

    def _fake_rec(_ocr, patch):
        calls.append(patch.shape[:2])
        if len(calls) == 1:
            return 10, 0.72
        return 12, 0.99  # 如果错误触发了右下角校验就会把 10 篡改成 Q

    monkeypatch.setattr(rv_vis, "_recognize_rank_rec_only", _fake_rec)
    rk, conf = rv_vis.recognize_rank(enlarged_card, ocr=object())
    assert rk == 10 and conf == pytest.approx(0.72)
    assert len(calls) == 1, "弹起放大且槽宽不足完整高宽比时绝不能走右下角交叉校验！"

    # 2) 验证 _segment_white_cards 收紧顶边：当弹起牌紧贴 hand_area 顶缘 y=5 时，不被 MORPH_CLOSE 膨胀成 y=0
    canvas = np.zeros((262, 1076, 3), dtype=np.uint8)
    for i in range(8):
        x0 = 104 + i * 111
        y0 = 5 if 1 <= i <= 5 else 72
        y1 = 204 if 1 <= i <= 5 else 245
        canvas[y0:y1, x0 : x0 + 110] = 248
    rects = rv_vis._segment_white_cards(canvas, expected_count=8)
    assert len(rects) == 8
    for i in range(1, 6):
        assert rects[i][1] >= 4, f"弹起牌 slot {i+1} 顶边不应被闭运算拉回 y=0 混入上方黑边，实际 ly0={rects[i][1]}"


def test_shop_missing_price_no_fake_free_and_free_text_in_desc_guard():
    """回归角色 02 商店漏识价格 Bug：无价格且非「免费」按钮绝不兜底成 0；正文含「免费刷新」不误判免费；真免费仍为 0。"""
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    r0 = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[0])
    r1 = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[1])
    r2 = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[2])
    r3 = tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[3])
    # 卡片 0/1/2/3 的 Y 范围（1080p）：顶部卡约 y=254~535，底部卡约 y=580~860
    ocr = _FakeOcr({
        _roi_key("shop_clues"): [_ocr_box("4", 365, 58)],
        # 槽 0：知情者 OCR 漏掉价格数字，只有「购买」按钮 -> 保守估价 6（严禁 0）
        r0: [
            _ocr_box("背叛者", 520, 300),
            _ocr_box("同花时可信度翻倍", 520, 370),
            _ocr_box("购买", 520, 470),
        ],
        # 槽 1：正文包含「每回合免费刷新1次」，底部是无数字「购买」 -> 严禁把正文「免费」当免费商品
        r1: [
            _ocr_box("特权", 980, 300),
            _ocr_box("每回合可免费刷新商店1次", 980, 370),
            _ocr_box("购买", 980, 470),
        ],
        # 槽 2：饮品漏识价格 -> 保守估价 4
        r2: [
            _ocr_box("四彩拉格", 520, 620),
            _ocr_box("提升同花等级", 520, 700),
            _ocr_box("购买", 520, 810),
        ],
        # 槽 3：底部按钮真正显示「免费」 -> 正常识别 price=0
        r3: [
            _ocr_box("赠礼火漆", 980, 620),
            _ocr_box("火漆印章：转化花色", 980, 700),
            _ocr_box("免费", 980, 810),
        ],
    })
    offers, clues = parse_shop_offers(img, ocr)
    assert clues == 4
    by_slot = {o.slot_index: o for o in offers}
    assert by_slot[0].price == 6
    assert by_slot[1].price == 6
    assert by_slot[2].price == 4
    assert by_slot[3].price == 0


def test_role02_weak_low_pair_discards_and_locked_full_slots_no_forced_reroll():
    """回归角色 02：仅 3 出牌低分弱成对不白交出牌；关闭自动卖卡且 6/6 满槽时禁止强刷知情者。"""
    import json as _json
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        CHARACTER_TRAITS_ZH,
        OpenAICompatClient,
        plan_shop_with_ai,
    )

    # 1) 复现角色 02 R6（出2 弃3、差额 2320、均需 1160/手、手牌仅弱成对 ~236 分）：应弃牌追大牌而非交成对
    hand = [
        Card(13, "star"),
        Card(11, "moon"),
        Card(9, "moon"),
        Card(7, "feather"),
        Card(6, "moon"),
        Card(5, "rose"),
        Card(4, "star"),
        Card(4, "rose"),
    ]
    st = TableState(
        character_index=2,
        round_index=6,
        total_rounds=14,
        my_score=0,
        target_score=2320,
        plays_left=2,
        discards_left=3,
        informants_cap=6,
    )
    rec = recommend_action(hand, DeckTracker(), st)
    assert rec.action == "discard", f"弱成对远低于均需且弃牌充裕应弃牌追大牌，实际：{rec}"

    # 2) 角色 02 特性描述应包含 3 出牌与 6 知情者槽提示
    assert "3出牌" in CHARACTER_TRAITS_ZH[2] and "6知情者槽" in CHARACTER_TRAITS_ZH[2]

    # 3) allow_auto_sell=False 且 6/6 满槽、战力危急且有 40 线索：
    #    economy_hint 提醒不要空刷知情者，且即使 AI 返回 should_reroll=False 也不得强制改成 True！
    seen_payloads: list[dict] = []

    def _shop_t(_u, _h, payload, _t):
        seen_payloads.append(_json.loads(payload["messages"][1]["content"]))
        return 200, _json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"sell_owned_slots":[],"buy_slots":[],"should_reroll":false,"strategy":{"archetype":"同花"},"reason":"满槽禁卖，不空刷知情者"}'
                        },
                    }
                ]
            }
        )

    cfg = AISettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="deepseek-v4-1-flash",
        allow_auto_sell=False,
        reasoning_effort="none",
    )
    st_shop = TableState(
        character_index=2,
        round_index=12,
        total_rounds=14,
        clues=40,
        informants_used=6,
        informants_cap=6,
    )
    owned = [
        parse_informant_effect("霜雪之冠", "打出成对时+15传闻"),
        parse_informant_effect("博爱", "触发x2.0可信度"),
    ]
    plan = plan_shop_with_ai(
        cfg,
        offers=[ShopOffer(0, "蛰伏者", "留手触发x2可信度", price=6, kind="informant")],
        clues=40,
        state=st_shop,
        owned_informants=owned,
        urgent_power_gap=True,
        reroll_cost=5,
        client=OpenAICompatClient(cfg, transport=_shop_t),
    )
    assert plan is not None
    assert plan.should_reroll is False, "关闭自动卖卡且满槽时严禁强行触发空刷找知情者！"
    hint = seen_payloads[0].get("economy_hint", "")
    assert "allow_auto_sell=false" in hint and "饮品" in hint


def test_all_four_suits_parsing_scoring_cards_and_cache_guard():
    """问题 1 回归：本地精准识别四花色条件、按实际计分牌校验防止垫牌骗触发，且旧缓存不得覆盖结构化条件为 always。"""
    from svhp.activities.redvine.ai_advisor import _apply_compiled_effect

    boai = parse_informant_effect("博爱", "若打出的牌包含四种不同花色，×3可信度")
    assert boai.condition_tag == "all_four_suits"
    assert boai.conditional_uncertain is False
    assert boai.mult_cred == pytest.approx(3.0)
    assert boai.required_suit is None

    boai_listed = parse_informant_effect("博爱", "包含八芒星、弯月、羽毛、蔷薇时×3可信度")
    assert boai_listed.condition_tag == "all_four_suits"
    assert boai_listed.required_suit is None

    # 1) R9 实机复现：3 花色三二互补（缺弯月）不触发 ×3，4 花色三二互补精准触发 ×3
    fh_3suits = [_c(6, "rose"), _c(6, "star"), _c(6, "feather"), _c(2, "rose"), _c(2, "star")]
    fh_4suits = [_c(6, "rose"), _c(6, "star"), _c(6, "feather"), _c(2, "moon"), _c(2, "star")]
    bd_3 = score_hand(fh_3suits, TableState(informants=[boai]))
    bd_4 = score_hand(fh_4suits, TableState(informants=[boai]))
    assert bd_3.mult_factor == pytest.approx(1.0)
    assert bd_4.mult_factor == pytest.approx(3.0)
    assert bd_4.total_score == bd_3.total_score * 3

    # 2) 单花色同花绝不触发博爱
    flush_1suit = [_c(13, "feather"), _c(11, "feather"), _c(10, "feather"), _c(8, "feather"), _c(2, "feather")]
    assert score_hand(flush_1suit, TableState(informants=[boai])).mult_factor == pytest.approx(1.0)

    # 3) 垫牌防骗触发：成对仅 2 张计分牌，即使顺手垫出另 2 种花色也不得触发四花色 ×3
    padded_pair = [_c(14, "rose"), _c(14, "feather"), _c(5, "moon"), _c(4, "star")]
    bd_pad = score_hand(padded_pair, TableState(informants=[boai]))
    assert bd_pad.hand_type == "one_pair"
    assert bd_pad.mult_factor == pytest.approx(1.0)

    # 4) 缓存字段纠偏：若旧缓存误标为 always，绝不覆盖本地明确识别的 all_four_suits / last_play
    corrupted = {"condition_tag": "always", "add_rumor": 0, "add_cred": 0.0, "mult_cred": 3.0, "trigger_scope": "hand"}
    guarded_boai = _apply_compiled_effect(boai, corrupted)
    assert guarded_boai.condition_tag == "all_four_suits"
    last_stand = parse_informant_effect("最后一战", "本回合最后一次出牌时，×3可信度")
    guarded_last = _apply_compiled_effect(last_stand, corrupted)
    assert guarded_last.condition_tag == "last_play"


def test_wax_seal_jiashuo_and_known_waxes_not_misclassified_as_informant():
    """问题 2 回归：火漆印章「枷锁/升格/炼金/献礼」稳定归类为 wax，且不误伤留手/附魔知情者。"""
    from svhp.activities.redvine.rules import classify_shop_offer_kind

    assert classify_shop_offer_kind("枷锁", "为1张选定传闻添加挟持印记（回合结束时留在手牌之中获得3线索）") == "wax"
    assert classify_shop_offer_kind("枷锁", "回合结束时留在手牌中获得3线索") == "wax"
    assert classify_shop_offer_kind("升格", "选择一张牌永久+30传闻") == "wax"
    assert classify_shop_offer_kind("炼金", "选择1张传闻，转化花色为任意花色") == "wax"
    assert classify_shop_offer_kind("献礼", "选择2张牌复制1张并摧毁另一张") == "wax"
    # 留手触发知情者与回合触发知情者仍必须归类为 informant
    assert classify_shop_offer_kind("幕后君主", "留在手牌中的每张K提供×1.5可信度") == "informant"
    assert classify_shop_offer_kind("白银生长", "每回合结束获得4线索") == "informant"
    assert classify_shop_offer_kind("刺客", "回合开始时摧毁右侧知情者并永久获得其倍率") == "informant"


def test_effect_cache_prevents_same_card_unmodeled_degradation(tmp_path):
    """问题 3 回归：商店已编译出有效数值的知情者，牌桌弹窗 OCR 截断/混入品质词时命中保护缓存，绝不退化为 unmodeled +0。"""
    import json as _json
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        InformantEffectCache,
        OpenAICompatClient,
        enhance_informant_effect_with_ai,
    )

    cache = InformantEffectCache(tmp_path / "stable_cache.json")
    cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="deepseek-chat", parse_effects=True)

    calls = {"n": 0}

    def _shop_then_degraded(_u, _h, _p, _t):
        calls["n"] += 1
        if calls["n"] == 1:
            return 200, _json.dumps(
                {"choices": [{"finish_reason": "stop", "message": {"content": '{"condition_tag":"always","add_rumor":0,"add_cred":10.0,"mult_cred":1.0}'}}]}
            )
        return 200, _json.dumps(
            {"choices": [{"finish_reason": "stop", "message": {"content": '{"condition_tag":"unmodeled","add_rumor":0,"add_cred":0.0,"mult_cred":1.0}'}}]}
        )

    cli = OpenAICompatClient(cfg, transport=_shop_then_degraded)
    shop_eff = parse_informant_effect("稳定结构", "若连续打出相同牌型则重置，当前+10可信度")
    res_shop = enhance_informant_effect_with_ai(shop_eff, cfg, cache=cache, client=cli)
    assert res_shop.condition_tag == "always"
    assert res_shop.add_cred == pytest.approx(10.0)
    assert calls["n"] == 1

    # 牌桌弹窗 OCR 截断且混入品质词前缀 -> 0 次新请求直接复用有效缓存，绝不退化为 unmodeled +0
    table_eff = parse_informant_effect("稳定结构", "罕见·若连续打出相同牌型")
    res_table = enhance_informant_effect_with_ai(table_eff, cfg, cache=cache, client=cli)
    assert calls["n"] == 1
    assert res_table.condition_tag == "always"
    assert res_table.add_cred == pytest.approx(10.0)

    # 即使强行 put 一条 unmodeled 退化记录，也不得覆盖已有的有效缓存
    cache.put("稳定结构", "罕见 截断文本", {"condition_tag": "unmodeled", "add_rumor": 0, "add_cred": 0.0, "mult_cred": 1.0})
    hit_after = cache.get("稳定结构", "罕见 截断文本")
    assert hit_after is not None and hit_after["add_cred"] == pytest.approx(10.0)

    # 弹窗解析同样剥离粘在描述行首的品质词前缀
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _FakeOcr({
        _roi_key("informant_popup"): [
            _ocr_box("稳定结构", 500, 220),
            _ocr_box("罕见 若连续打出相同牌型", 500, 280),
        ]
    })
    nm, rar, desc, _btn = parse_informant_popup(img, ocr, in_shop=False)
    assert nm == "稳定结构" and rar == "罕见" and desc == "若连续打出相同牌型"


def test_shop_ai_synergy_conflict_guard_and_no_sell_last_slots_protection():
    """问题 4 回归：持有四花色核纠偏互斥同花指令；禁卖模式最后 2 槽且缺乘算时提醒并拦截纯经济/白板占死槽位。"""
    import json as _json
    from svhp.activities.redvine.ai_advisor import AISettings, OpenAICompatClient, plan_shop_with_ai

    seen_payloads: list[dict] = []

    def _mock_shop_ai(_u, _h, payload, _t):
        seen_payloads.append(_json.loads(payload["messages"][1]["content"]))
        return 200, _json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": _json.dumps(
                                {
                                    "sell_owned_slots": [],
                                    "buy_slots": [0, 1],
                                    "should_reroll": False,
                                    "strategy": {
                                        "archetype": "同花/两对乘算核",
                                        "target_hands": ["flush", "two_pair"],
                                        "target_suit": "moon",
                                        "wax_priority": "suit_convert",
                                    },
                                    "reason": "买白银生长与博爱",
                                },
                                ensure_ascii=False,
                            )
                        },
                    }
                ]
            }
        )

    cfg = AISettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="deepseek-v4-1-flash",
        allow_auto_sell=False,
        reasoning_effort="none",
    )
    owned = [
        parse_informant_effect("三位之冠", "打出包含三条时，+50传闻"),
        parse_informant_effect("辐射", "打出包含两对时，+30传闻"),
        parse_informant_effect("偶数至上", "偶数牌计分时+4可信度"),
        parse_informant_effect("稳定结构", "当前+10可信度"),
    ]
    offers = [
        ShopOffer(0, "白银生长", "每回合结束获得4线索", price=4, kind="informant"),
        ShopOffer(1, "博爱", "若打出的牌包含四种不同花色，×3可信度", price=7, kind="informant"),
    ]
    st_shop = TableState(
        character_index=2,
        round_index=5,
        total_rounds=14,
        clues=15,
        informants_used=4,
        informants_cap=6,
    )
    plan = plan_shop_with_ai(
        cfg,
        offers=offers,
        clues=15,
        state=st_shop,
        owned_informants=owned,
        reroll_cost=5,
        client=OpenAICompatClient(cfg, transport=_mock_shop_ai),
    )
    assert plan is not None
    # 槽 0 纯经济「白银生长」被禁卖最后 2 槽保护拦截，槽 1 独立乘算核「博爱」正常放行！
    assert plan.buy_slots == (1,)
    # 买入四花色核「博爱」后，互斥的 flush / moon / suit_convert 被自动纠偏剔除
    assert "flush" not in plan.directive.target_hands
    assert "two_pair" in plan.directive.target_hands
    assert plan.directive.target_suit is None
    assert plan.directive.wax_priority != "suit_convert"
    # economy_hint 明确强提醒留槽给独立乘算核
    hint = seen_payloads[0].get("economy_hint", "")
    assert "禁卖模式仅剩最后2个珍贵空槽" in hint and "乘算核" in hint


def test_solver_breaks_formed_flush_when_missing_four_suit_xmult_and_synergy_guides_discard():
    """问题 5 回归：R10 生死局未触发博爱四花色的低分同花绝不短路送死；持有博爱时弃牌不再盲目冲同花。"""
    from svhp.activities.redvine.rules import StrategyDirective

    boai = parse_informant_effect("博爱", "若打出的牌包含四种不同花色，×3可信度")
    even_sup = parse_informant_effect("偶数至上", "偶数牌计分时+4可信度")
    three_crown = parse_informant_effect("三位之冠", "打出包含三条时，+50传闻")
    infs = [three_crown, even_sup, boai]

    # 1) 复现 R10 生死局：分 5695/10000（差额 4305），出 1 弃 2，手牌成单花色弯月同花但未触发博爱 ×3
    hand_r10 = [
        _c(14, "moon"),
        _c(13, "rose"),
        _c(12, "moon"),
        _c(11, "moon"),
        _c(6, "moon"),
        _c(6, "rose"),
        _c(3, "moon"),
        _c(2, "rose"),
    ]
    st_r10 = TableState(
        character_index=2,
        round_index=10,
        total_rounds=14,
        my_score=5695,
        target_score=10000,
        plays_left=1,
        discards_left=2,
        informants=infs,
    )
    st_r10.hand_levels["full_house"] = 4
    st_r10.hand_levels["straight"] = 4
    st_r10.hand_levels["flush"] = 2
    rec_r10 = recommend_action(hand_r10, DeckTracker(), st_r10)
    assert rec_r10.action == "discard", f"R10 生死局未触发博爱的必死同花应弃牌拼翻盘，实际：{rec_r10}"
    assert "同花" not in rec_r10.hand_name, f"持有博爱四花色核时不应再去冲单花色同花：{rec_r10}"

    # 2) 复现 R9 起手：手牌 4 张羽毛 + 1 对 K，即便传入错误同花指令，在场博爱也应压制冲同花转向四花色/三二互补
    hand_r9 = [
        _c(14, "moon"),
        _c(13, "rose"),
        _c(13, "feather"),
        _c(12, "moon"),
        _c(10, "feather"),
        _c(8, "rose"),
        _c(5, "feather"),
        _c(2, "feather"),
    ]
    st_r9 = TableState(
        character_index=2,
        round_index=9,
        total_rounds=14,
        my_score=0,
        target_score=8000,
        plays_left=3,
        discards_left=3,
        informants=infs,
    )
    st_r9.hand_levels["full_house"] = 3
    st_r9.hand_levels["straight"] = 3
    rec_r9 = recommend_action(
        hand_r9,
        DeckTracker(),
        st_r9,
        directive=StrategyDirective(archetype="误标同花", target_hands=("flush",)),
    )
    assert rec_r9.action == "discard"
    assert "同花" not in rec_r9.hand_name, f"持有博爱四花色核时不应弃高牌/偶数去冲单花色同花：{rec_r9}"


def test_shop_ai_blocks_unreliable_hard_hand_drinks_and_tags_them():
    """回归角色01/02共同痛点：商店AI显式标注四家族/族中秘闻等极难凑饮品，并硬拦截花钱盲买（免费白拿仍放行）。"""
    import json as _json
    from svhp.activities.redvine.ai_advisor import AISettings, OpenAICompatClient, plan_shop_with_ai

    seen_payloads: list[dict] = []

    def _buy_all_drinks(_u, _h, payload, _t):
        seen_payloads.append(_json.loads(payload["messages"][1]["content"]))
        return 200, _json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"sell_owned_slots":[],"buy_slots":[0,1,2,3],"should_reroll":false,"strategy":{"archetype":"三二互补"},"reason":"全买拉格"}'
                        },
                    }
                ]
            }
        )

    cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="deepseek-v4-1-flash", reasoning_effort="none")
    offers = [
        ShopOffer(0, "四彩拉格", "提升四家族等级，+40传闻+4可信度", price=4, kind="drink"),
        ShopOffer(1, "完美拉格", "提升族中秘闻等级，+40传闻+5可信度", price=4, kind="drink"),
        ShopOffer(2, "烟熏拉格", "提升三二互补等级，+25传闻+3可信度", price=4, kind="drink"),
        ShopOffer(3, "孤独拉格", "提升散证等级，+10传闻+2可信度", price=0, kind="drink"),
    ]
    st_mid = TableState(character_index=2, round_index=5, total_rounds=14, clues=20, informants_used=3, informants_cap=6)
    plan = plan_shop_with_ai(
        cfg,
        offers=offers,
        clues=20,
        state=st_mid,
        owned_informants=[],
        client=OpenAICompatClient(cfg, transport=_buy_all_drinks),
    )
    assert plan is not None
    # 槽 0(四条付费) 与 槽 1(同花顺付费) 必须被硬拦截；槽 2(三二互补常用) 与 槽 3(免费白拿) 正常放行
    assert plan.buy_slots == (2, 3)
    offer_tags = " ".join(seen_payloads[0]["shop_offers"])
    assert "升四条·极难凑禁买" in offer_tags
    assert "升同花顺·极难凑禁买" in offer_tags
    assert "升三二互补" in offer_tags

    # R1 前期未满槽、线索 8（跌破 5 线索利息线）且无顺子核心时，阻止花钱买非匹配饮品烧利息
    early_offer = [ShopOffer(0, "五月拉格", "提升连环等级，+30传闻+3可信度", price=4, kind="drink")]
    st_r1 = TableState(character_index=2, round_index=2, total_rounds=14, clues=8, informants_used=1, informants_cap=6)
    plan_early = plan_shop_with_ai(
        cfg,
        offers=early_offer,
        clues=8,
        state=st_r1,
        owned_informants=[],
        client=OpenAICompatClient(cfg, transport=_buy_all_drinks),
    )
    assert plan_early is not None
    assert plan_early.buy_slots == ()


def test_shop_ai_trims_excess_sells_and_clears_hallucinated_hold_ranks():
    """回归角色01 R7 买1卖2导致5/5变4/5空槽，以及无留手卡时清理AI幻觉填写的 hold_ranks。"""
    import json as _json
    from svhp.activities.redvine.ai_advisor import AISettings, OpenAICompatClient, plan_shop_with_ai

    def _sell_two_for_one(_u, _h, _p, _t):
        return 200, _json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": (
                                '{"sell_owned_slots":[0,1],"buy_slots":[0],"should_reroll":false,'
                                '"strategy":{"archetype":"三二互补","target_hands":["full_house"],"hold_ranks":[2,4,6]},'
                                '"reason":"卖两张买投机者"}'
                            )
                        },
                    }
                ]
            }
        )

    cfg = AISettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="deepseek-v4-1-flash",
        allow_auto_sell=True,
        reasoning_effort="none",
    )
    owned = [
        parse_informant_effect("长风之冠", "打出顺子时+4可信度"),   # 较弱
        parse_informant_effect("三位之冠", "打出包含三条时+50传闻"),  # 稍强
        parse_informant_effect("互斥集", "打出不含对子时+60传闻"),
        parse_informant_effect("苦修", "当前×1.3可信度"),
        parse_informant_effect("辐射", "打出包含两对时+40传闻"),
    ]
    offers = [ShopOffer(0, "投机者", "触发×2可信度", price=7, kind="informant")]
    st = TableState(character_index=1, round_index=7, total_rounds=14, clues=12, informants_used=5, informants_cap=5)
    plan = plan_shop_with_ai(
        cfg,
        offers=offers,
        clues=12,
        state=st,
        owned_informants=owned,
        client=OpenAICompatClient(cfg, transport=_sell_two_for_one),
    )
    assert plan is not None
    assert plan.buy_slots == (0,)
    assert len(plan.sell_owned_slots) == 1, "满槽只买 1 张新知情者且线索够用时，绝不能卖掉 2 张导致空槽！"
    assert plan.directive.hold_ranks == (), "在场无留手触发知情者时，应清理 AI 幻觉填写的 hold_ranks！"


def test_excluded_hand_negation_parsing_prevents_huchiji_pair_inversion():
    """回归角色01 R9 互斥集反向解析 Bug：打出不含对子时成对/两对均不触发，绝不再拆两对去打单对。"""
    huchiji = parse_informant_effect("互斥集", "打出不含对子时，+12可信度")
    assert huchiji.excluded_hand == "one_pair"
    assert huchiji.required_hand is None

    # 1) 单牌/顺子不含对子 -> 精准触发 +12 可信度；成对/两对含对子 -> 不触发
    bd_high = score_hand([_c(14, "star")], TableState(informants=[huchiji]))
    bd_pair = score_hand([_c(11, "rose"), _c(11, "star")], TableState(informants=[huchiji]))
    bd_two = score_hand([_c(11, "rose"), _c(11, "star"), _c(10, "moon"), _c(10, "feather")], TableState(informants=[huchiji]))
    assert bd_high.informant_cred == pytest.approx(12.0)
    assert bd_pair.informant_cred == pytest.approx(0.0)
    assert bd_two.informant_cred == pytest.approx(0.0)
    assert bd_two.total_score > bd_pair.total_score

    # 2) 还原 R9 第 3 手 [✦A ✿J ✿J ☾10 ❦10 ✿9 ✦5 ☾3]（实机互斥集为 +80传闻 档位），出2 弃0：
    #    绝不再反向误把「不含对子」算到成对上而拆两对打成对，正确打出两对！
    huchiji_rumor = parse_informant_effect("互斥集", "打出不含对子时，+80传闻")
    hand = [_c(14, "star"), _c(11, "rose"), _c(11, "star"), _c(10, "moon"), _c(10, "feather"), _c(9, "rose"), _c(5, "star"), _c(3, "moon")]
    st = TableState(round_index=9, total_rounds=14, my_score=3551, target_score=8000, plays_left=2, discards_left=0, informants=[huchiji_rumor])
    rec = recommend_action(hand, DeckTracker(), st)
    assert rec.action == "play"
    assert rec.hand_type == "two_pair"


def test_solver_prefer_ranks_never_blocks_4card_flush_full_discard():
    """回归角色02 R9 第 2 手 4 张同花只弃 1 张 Bug：prefer_ranks/无依据 hold_ranks 绝不锁死非同花杂牌。"""
    from svhp.activities.redvine.rules import StrategyDirective

    # 手牌：4 张星辰 (✦A ✦Q ✦10 ✦2) + 4 张杂牌 (✿7 ☾6 ❦4 ❦2)
    hand = [
        _c(14, "star"),
        _c(12, "star"),
        _c(10, "star"),
        _c(7, "rose"),
        _c(6, "moon"),
        _c(4, "feather"),
        _c(2, "star"),
        _c(2, "feather"),
    ]
    st = TableState(
        character_index=2,
        round_index=9,
        total_rounds=14,
        my_score=1500,
        target_score=8000,
        plays_left=2,
        discards_left=3,
    )
    st.hand_levels["flush"] = 4
    # 即便 AI 随手填了 prefer_ranks=(6,4,2) 和无依据的 hold_ranks=(6,4,2)，在场无留手卡时也必须把 4 张杂牌全弃掉冲同花！
    rec = recommend_action(
        hand,
        DeckTracker(),
        st,
        directive=StrategyDirective(
            archetype="同花",
            target_hands=("flush",),
            prefer_ranks=(6, 4, 2),
            hold_ranks=(6, 4, 2),
        ),
    )
    assert rec.action == "discard"
    assert "同花" in rec.hand_name
    assert rec.indices == (3, 4, 5, 7), f"4 张同花听牌应一次性弃掉全部 4 张非星辰杂牌，实际仅弃了 {rec.indices}"


def test_tongxin_lager_fallback_is_flush_and_scaling_initial_one_activates_cleanly():
    """回归 1.0.32 发布前审查：同心拉格兜底为同花(flush)；初始 ×1.00 成长卡干净激活为 scaling 而非回退 unmodeled。"""
    from svhp.activities.redvine.ai_advisor import _apply_compiled_effect

    assert parse_drink_upgrade("同心拉格", "")[0] == "flush"
    assert parse_drink_upgrade("烟熏拉格", "")[0] == "full_house"

    base_zhefu = parse_informant_effect("蛰伏者", "每使用1张火漆获得×1.51可信度，若本回合未使用则重置")
    compiled_init = {"condition_tag": "scaling", "add_rumor": 0, "add_cred": 0.0, "mult_cred": 1.0, "trigger_scope": "hand"}
    out = _apply_compiled_effect(base_zhefu, compiled_init)
    assert out.condition_tag == "scaling"
    assert out.conditional_uncertain is False
    assert out.mult_cred == pytest.approx(1.0)


def test_scan_informants_retries_duplicate_popup_from_swallowed_click():
    """回归进桌动画吞点击读串 Bug：槽位 2 初次读到与槽位 1 相同的旧浮层时，自动补点一次并读出真实知情者。"""
    from svhp.activities.redvine.runner import _scan_and_prune_informants

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    popup_roi = _roi_key("informant_popup")

    class _SeqPopupOcr:
        def __init__(self) -> None:
            self.calls = 0

        def read(self, _img, *, roi=None, use_cache=None):
            if roi is None:
                return []
            key = tuple(round(float(v), 4) for v in roi)
            if key != popup_roi:
                return []
            self.calls += 1
            if self.calls in (1, 2):
                # 第 1 次是槽位 1，第 2 次模拟吞点击仍停留在槽位 1 的「特权」浮层
                return [_ocr_box("特权", 500, 220), _ocr_box("普通", 500, 260), _ocr_box("每回合可免费刷新商店1次", 500, 310)]
            # 第 3 次为补点重抓，正确切换至槽位 2 的「火漆收藏家」
            return [_ocr_box("火漆收藏家", 500, 220), _ocr_box("罕见", 500, 260), _ocr_box("当前可信度×1.45", 500, 310)]

    ocr = _SeqPopupOcr()
    ctx = BotContext(
        _StaticSource(img),
        ocr=ocr,
        input_backend=DryRunInput(),
        dry_run=False,
        **_fast_time_kwargs(),
    )
    st = TableState(informants_used=2, informants_cap=5)
    effects, _sold = _scan_and_prune_informants(ctx, st, allow_sell=False, reorder=False)
    assert [e.name for e in effects] == ["特权", "火漆收藏家"]
    assert ocr.calls == 3


def test_result_skip_and_exit_same_button_clicked_once_and_hold_keep_avoids_play_cards():
    """回归结算页「跳过并退出」重复点击两次，以及留手火漆「熄迹」严禁贴在即将打出的对子核心牌上。"""
    from svhp.activities.redvine.rules import HandCard
    from svhp.activities.redvine.runner import _pick_wax_target_indices

    # 1) 留手火漆 hold_keep 传入即将打出的对子 10 下标 (2, 3) 时，绝不选中 ☾10 / ✦10
    raw_cards = [
        _c(14, "moon"), _c(12, "rose"), _c(10, "moon"), _c(10, "star"),
        _c(5, "star"), _c(4, "star"), _c(3, "rose"), _c(2, "moon"),
    ]
    hcards = [HandCard(card=c, slot_index=i, rect=(0, 0, 10, 10), center=(5, 5)) for i, c in enumerate(raw_cards)]
    picked = _pick_wax_target_indices(hcards, 1, "hold_keep", None, preferred_indices=(2, 3))
    assert picked == (7,), f"留手火漆应贴在非出牌低牌 ☾2(槽7)，绝不能贴到即将打出的 ☾10/✦10：{picked}"

    # 2) 结算页只有单个「跳过并退出」按钮（同时命中 skip 与 exit）：整个结算只点击 1 次该按钮！
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _FakeOcr({
        _roi_key("result_footer"): [
            _ocr_box("跳过并退出", 620, 990),
            _ocr_box("领取奖励", 1120, 990),
        ],
        _roi_key("result_center"): [_ocr_box("本次结算完成", 960, 520)],
    })
    backend = DryRunInput()
    ctx = BotContext(
        _StaticSource(img),
        ocr=ocr,
        input_backend=backend,
        dry_run=False,
        **_fast_time_kwargs(),
    )
    msg = run_redvine(
        ctx,
        RedvineConfig(entry_mode="table", loops=1, claim_rewards=False, ai_memory_enabled=False),
        max_steps=5,
    )
    assert "已完成 1/1 局" in msg
    skip_exit_clicks = [a for a in backend.actions if a["kind"] == "click" and a["x"] == 620 and a["y"] == 990]
    assert len(skip_exit_clicks) == 1, f"「跳过并退出」同一按钮只应点击 1 次，实际点击了：{skip_exit_clicks}"


def test_redvine_world_nav_flips_menu_page1_and_prefers_left_activity_list():
    """回归：红藤大世界导航遇到 Esc 菜单第 2 页时先翻回第 1 页，并在活动目录优先点左侧栏「红藤秘弈」而非右侧详情文案。"""
    from svhp.activities.redvine.runner import _RV_ACTIVITY_LEFT
    from svhp.tasks import nav as nav_mod

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    state = {"phase": "menu_p2"}
    left_roi = tuple(round(float(v), 4) for v in _RV_ACTIVITY_LEFT)
    menu_rep_roi = tuple(round(float(v), 4) for v in nav_mod.ROI_MENU_REP)
    menu_unstuck_roi = tuple(round(float(v), 4) for v in nav_mod.ROI_MENU_UNSTUCK)
    menu_left_roi = tuple(round(float(v), 4) for v in nav_mod.ROI_MENU_LEFT)

    class _MenuNavOcr:
        def read(self, _image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
            if roi is None:
                return []
            key = tuple(round(float(v), 4) for v in roi)
            p = state["phase"]
            if p in ("menu_p2", "menu_p1"):
                if key == menu_rep_roi:
                    return [_ocr_box("声望", 960, 275)]
                if key == menu_unstuck_roi:
                    return [_ocr_box("脱离卡死", 1560, 670)]
                if key == menu_left_roi and p == "menu_p1":
                    return [_ocr_box("城中大事", 350, 480), _ocr_box("城中动向", 350, 560)]
                return []
            if p == "city_trends":
                if key == left_roi:
                    return [_ocr_box("万能事务", 240, 420)]
                return []
            if p == "affairs":
                if key == left_roi:
                    return [_ocr_box("红藤秘弈", 240, 520)]
                if key == _roi_key("activity_list"):
                    # 右侧详情区故意放一个同名标题干扰项，验证优先命中左侧目录 (240, 520)
                    return [_ocr_box("红藤秘弈", 1180, 320)]
                return []
            if p == "map":
                if key == _roi_key("map_teleport"):
                    return [_ocr_box("快速移动", 1620, 985)]
                return []
            if p == "arrived":
                if key == _roi_key("banner_center"):
                    return [_ocr_box("回合开始", 440, 520)]
            return []

    class _NavInput(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            p = state["phase"]
            if p == "menu_p2" and x <= 280:
                state["phase"] = "menu_p1"
            elif p == "menu_p1" and 300 <= x <= 420 and 520 <= y <= 600:
                state["phase"] = "city_trends"
            elif p == "city_trends" and 180 <= x <= 320 and 380 <= y <= 460:
                state["phase"] = "affairs"
            elif p == "affairs" and 180 <= x <= 320 and 480 <= y <= 560:
                state["phase"] = "map"
            elif p == "map" and x >= 1500:
                state["phase"] = "arrived"

    inp = _NavInput()
    ctx = BotContext(
        _StaticSource(img),
        ocr=_MenuNavOcr(),
        input_backend=inp,
        dry_run=False,
        **_fast_time_kwargs(),
    )
    assert _navigate_from_world(ctx, RedvineConfig(entry_mode="world"), teleport_timeout_s=5.0) is True
    assert state["phase"] == "arrived"
    clicks = [(a["x"], a["y"]) for a in inp.actions if a["kind"] == "click"]
    assert (240, 520) in clicks
    assert (1180, 320) not in clicks


























def test_normalize_card_rect_distinguishes_fake_tall_stretch_from_real_lift():
    from svhp.activities.redvine.vision import (
        _normalize_card_rect_and_selection,
        _unselected_baseline_bottom,
        _unselected_baseline_top,
    )

    # 模拟 8 张手牌：slot 1 顶边被上方亮边拉高 72px、底边未动（假弹起），slot 4 顶底同步上移 65px（真弹起）
    rects = [
        (0, 100, 100, 300),
        (110, 28, 210, 300),   # 假弹起：h=272, bot=300
        (220, 100, 320, 300),
        (330, 100, 430, 300),
        (440, 35, 540, 235),   # 真弹起：h=200, bot=235
        (550, 100, 650, 300),
        (660, 100, 760, 300),
        (770, 100, 870, 300),
    ]
    b_top = _unselected_baseline_top(rects)
    b_bot = _unselected_baseline_bottom(rects)
    med_h = float(sorted(r[3] - r[1] for r in rects)[len(rects) // 2])
    thresh = max(26.0, med_h * 0.16)

    adj1, sel1 = _normalize_card_rect_and_selection(rects[1], b_top, b_bot, med_h, thresh)
    assert sel1 is False
    assert adj1[1] == 100 and adj1[3] == 300

    adj4, sel4 = _normalize_card_rect_and_selection(rects[4], b_top, b_bot, med_h, thresh)
    assert sel4 is True
    assert adj4 == rects[4]


def test_parse_char_index_tolerates_ocr_zero_confusion():
    import numpy as np
    from svhp.activities.redvine.vision import parse_char_index
    from svhp.vision import OcrBox

    class _FakeOcr:
        def __init__(self, txt: str) -> None:
            self._txt = txt

        def read(self, image, *, roi=None, use_cache=None):
            return [OcrBox(text=self._txt, confidence=0.9, box=((0, 0), (20, 0), (20, 20), (0, 20)))]

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert parse_char_index(img, _FakeOcr("O2")) == 2
    assert parse_char_index(img, _FakeOcr("Q3")) == 3


def test_sanitize_informant_names_removes_ocr_description_noise():
    from svhp.activities.redvine.memory import build_run_memory_record, sanitize_informant_names

    raw = ["镜中之冠", "初始完整牌组中", "当前可信度 x1", "店5", "镜中之冠", "白银生长", "123"]
    assert sanitize_informant_names(raw) == ("镜中之冠", "白银生长")

    rec = build_run_memory_record(
        character_index=2,
        difficulty=3,
        victory=True,
        reached_round=14,
        total_rounds=14,
        max_single_hand=17714,
        final_clues=26,
        informant_names=raw,
        upgraded_hands={"two_pair": 1},
    )
    assert rec.informants == ("镜中之冠", "白银生长")


def test_validate_shop_plan_records_reroll_block_and_reason_mismatch():
    from svhp.activities.redvine.ai_advisor import _validate_shop_plan
    from svhp.activities.redvine.rules import ShopOffer, TableState

    st = TableState(round_index=5, total_rounds=14, clues=9, informants_used=2, informants_cap=5)
    offers = [ShopOffer(slot_index=0, name="单牌饮品", text="提升单牌", price=4, kind="drink")]

    plan_blk = _validate_shop_plan(
        {"sell_owned_slots": [], "buy_slots": [], "should_reroll": True, "reason": "刷店找核"},
        offers=offers,
        clues=9,
        state=st,
        owned_informants=(),
        allow_auto_sell=False,
        reroll_cost=6,
        rerolls_used=0,
        max_rerolls=2,
        elapsed_ms=100.0,
        used_memories=0,
    )
    assert plan_blk is not None
    assert plan_blk.should_reroll is False
    assert "刷被拦:" in plan_blk.diag

    plan_mismatch = _validate_shop_plan(
        {"sell_owned_slots": [], "buy_slots": [], "should_reroll": False, "reason": "无强核，留线索刷店找乘算核"},
        offers=offers,
        clues=15,
        state=st,
        owned_informants=(),
        allow_auto_sell=False,
        reroll_cost=6,
        rerolls_used=0,
        max_rerolls=2,
        elapsed_ms=100.0,
        used_memories=0,
    )
    assert plan_mismatch is not None
    assert plan_mismatch.should_reroll is False
    assert "理由提刷新但JSON=false" in plan_mismatch.diag


def test_character_select_does_not_ping_pong_when_char_index_unreadable(monkeypatch):
    import numpy as np
    from svhp.activities.redvine import runner as rv_runner
    from svhp.activities.redvine.runner import RedvineConfig, run_redvine
    from svhp.activities.redvine.vision import RedvinePageResult
    from svhp.capture import CapturedFrame
    from svhp.coords import CanvasTransform
    from svhp.engine import BotContext, DryRunInput
    from svhp.vision import MatchResult

    pages = [
        RedvinePageResult("stage_select", "选关", {"back": MatchResult("返回", 1.0, (100, 100), (80, 80, 120, 120), source="dry")}),
        RedvinePageResult(
            "character_select",
            "角色",
            {"challenge": MatchResult("挑战", 1.0, (1680, 960), (1600, 920, 1760, 1000), source="dry")},
        ),
        RedvinePageResult(
            "character_select",
            "角色",
            {"challenge": MatchResult("挑战", 1.0, (1680, 960), (1600, 920, 1760, 1000), source="dry")},
        ),
    ]
    stage_ids = [3]
    char_ids = [None, 2]
    backend = DryRunInput()
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tf = CanvasTransform(client_origin=(0, 0), client_size=(1920, 1080))

    class _Src:
        def grab(self):
            return CapturedFrame(image=blank, client_image=blank, transform=tf, source="dry")

    monkeypatch.setattr(rv_runner, "detect_redvine_page", lambda *a, **kw: pages.pop(0) if pages else RedvinePageResult("unknown", "end", {}))
    monkeypatch.setattr(rv_runner, "parse_stage_char_index", lambda *a, **kw: stage_ids.pop(0) if stage_ids else None)
    monkeypatch.setattr(rv_runner, "parse_char_index", lambda *a, **kw: char_ids.pop(0) if char_ids else None)
    monkeypatch.setattr(rv_runner, "parse_char_progress", lambda *a, **kw: (2, 3))

    import pytest
    from svhp.engine import StopRequested

    ctx = BotContext(_Src(), ocr=object(), input_backend=backend, dry_run=False)
    cfg = RedvineConfig(entry_mode="table", character_index=2, difficulty=3, auto_advance=True, ai_enabled=False)
    # 退回后遇到 char_id=None 时应发出 press('e')，绝不直接点击「挑战」回到 03
    with pytest.raises(StopRequested):
        run_redvine(ctx, cfg, max_steps=3)
    press_keys = [str(a.get("key") or "").lower() for a in backend.actions if a.get("kind") == "press"]
    assert "e" in press_keys


def test_wax_hand_area_bottom_clipped_real_lift_is_not_treated_as_fake():
    from svhp.activities.redvine.vision import (
        _normalize_card_rect_and_selection,
        _unselected_baseline_bottom,
        _unselected_baseline_top,
    )

    # 模拟 wax_hand_area (crop_h=291)：未选中牌底部顶到下缘 291 被截断（高 157px）；
    # 槽位 2 真实弹起 45px 后底边仍在 273（bot_up=18px）且高度露出完整牌体变长至 184px
    crop_h = 291
    rects = [
        (0, 134, 100, 291),
        (110, 134, 210, 291),
        (220, 89, 320, 273),   # 真实弹起，因未选中牌被 ROI 下缘截断，h_extra=+27 且 bot_up 偏小
        (330, 134, 430, 291),
        (440, 134, 540, 291),
        (550, 134, 650, 291),
        (660, 134, 760, 291),
        (770, 134, 870, 291),
    ]
    b_top = _unselected_baseline_top(rects)
    b_bot = _unselected_baseline_bottom(rects)
    med_h = float(sorted(r[3] - r[1] for r in rects)[len(rects) // 2])
    thresh = max(26.0, med_h * 0.16)

    adj2, sel2 = _normalize_card_rect_and_selection(
        rects[2], b_top, b_bot, med_h, thresh, crop_h=crop_h
    )
    assert sel2 is True
    assert adj2 == rects[2]


def test_ai_table_action_upgrades_same_ranks_to_four_suits_for_boai():
    import json
    from svhp.activities.redvine.ai_advisor import (
        AISettings,
        OpenAICompatClient,
        decide_table_action_with_ai,
    )
    from svhp.activities.redvine.rules import Card, TableState, parse_informant_effect, score_hand

    # 复现 R14/14 实机失败局手牌：[✦8 ☾6 ✿6 ✦6 ✦5 ☾4 ✿4 ❦4] + 博爱（四花色可信度 x3）
    hand = [
        Card(8, "star"),
        Card(6, "moon"),
        Card(6, "rose"),
        Card(6, "star"),
        Card(5, "star"),
        Card(4, "moon"),
        Card(4, "rose"),
        Card(4, "feather"),
    ]
    boai = parse_informant_effect("博爱", "若打出的牌包含全部4种不同花色，可信度x3")
    st = TableState(round_index=14, total_rounds=14, my_score=14545, target_score=37500, plays_left=2, discards_left=0)

    def _mock_transport(url, headers, payload, timeout_s):
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"action": "play", "indices": [1, 2, 3, 5, 6], "reason": "打66644三二互补"}
                            )
                        }
                    }
                ]
            }
        )
        return 200, body

    cfg = AISettings(enabled=True, base_url="http://127.0.0.1:11434/v1", model="mock", table_mode="always")
    cli = OpenAICompatClient(cfg, transport=_mock_transport)
    ov = decide_table_action_with_ai(
        cfg,
        hand=hand,
        state=st,
        owned_informants=[boai],
        deck_suit_counts={"star": 5, "moon": 5, "feather": 5, "rose": 5},
        local_action="play",
        local_indices=(1, 2, 3, 5, 7),
        local_est_score=1548,
        local_reason="本地四花色三二互补",
        client=cli,
    )
    assert ov is not None
    assert ov.action == "play"
    # 必须自动把 3 花色 [1,2,3,5,6] 升级为包含 ❦4（索引 7）的 4 花色三二互补
    assert 7 in ov.indices
    picked_suits = {hand[i].suit for i in ov.indices}
    assert len(picked_suits) == 4
    sc_orig = score_hand([hand[i] for i in (1, 2, 3, 5, 6)], st, informants=[boai]).total_score
    sc_upgraded = score_hand([hand[i] for i in ov.indices], st, informants=[boai]).total_score
    assert sc_upgraded == sc_orig * 3


def test_early_power_safe_blocks_interest_breaking_reroll_until_25_plus():
    from svhp.activities.redvine.ai_advisor import _validate_shop_plan
    from svhp.activities.redvine.rules import ShopOffer, TableState

    offers = [ShopOffer(slot_index=0, name="单牌饮品", text="提升单牌", price=4, kind="drink")]
    # R4 战力 6044 远超下关 2175，手头 15 线索未达 25 满息：严禁空刷把利息砸穿
    st_r4 = TableState(round_index=4, total_rounds=14, clues=15, informants_used=3, informants_cap=5, character_index=3)
    plan_save = _validate_shop_plan(
        {"sell_owned_slots": [], "buy_slots": [], "should_reroll": True, "reason": "找乘算核"},
        offers=offers,
        clues=15,
        state=st_r4,
        owned_informants=(),
        allow_auto_sell=True,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        elapsed_ms=50.0,
        used_memories=0,
        est_round_power=6044,
        next_est_target=2175,
    )
    assert plan_save is not None
    assert plan_save.should_reroll is False
    assert "优先攒满息" in plan_save.diag

    # 一旦攒满 25+5=30 线索（超额不损满息），立刻允许刷新
    plan_rich = _validate_shop_plan(
        {"sell_owned_slots": [], "buy_slots": [], "should_reroll": True, "reason": "超额线索找乘算核"},
        offers=offers,
        clues=30,
        state=TableState(round_index=4, total_rounds=14, clues=30, informants_used=3, informants_cap=5, character_index=3),
        owned_informants=(),
        allow_auto_sell=True,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        elapsed_ms=50.0,
        used_memories=0,
        est_round_power=6044,
        next_est_target=2175,
    )
    assert plan_rich is not None
    assert plan_rich.should_reroll is True

    # 04 边沁无利息角色不受 25 满息拦截，手头 15 线索 (>=5+6) 直接允许刷新
    plan_bentham = _validate_shop_plan(
        {"sell_owned_slots": [], "buy_slots": [], "should_reroll": True, "reason": "边沁无息直接刷新"},
        offers=offers,
        clues=15,
        state=TableState(round_index=4, total_rounds=14, clues=15, informants_used=3, informants_cap=5, character_index=4),
        owned_informants=(),
        allow_auto_sell=True,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        elapsed_ms=50.0,
        used_memories=0,
        est_round_power=6044,
        next_est_target=2175,
    )
    assert plan_bentham is not None
    assert plan_bentham.should_reroll is True

    # 否定词「线索不足刷新」不得误报「理由提刷新但JSON=false」
    plan_neg = _validate_shop_plan(
        {"sell_owned_slots": [], "buy_slots": [], "should_reroll": False, "reason": "线索不足刷新，攒钱等乘算核"},
        offers=offers,
        clues=4,
        state=st_r4,
        owned_informants=(),
        allow_auto_sell=True,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        elapsed_ms=50.0,
        used_memories=0,
    )
    assert plan_neg is not None
    assert "理由提刷新但JSON=false" not in plan_neg.diag


def test_parse_shop_offers_upscale_fallback_reads_single_digit_clues():
    import numpy as np
    from svhp.activities.redvine.vision import parse_shop_offers
    from svhp.vision import OcrBox

    calls = {"n": 0}

    class _FakeOcr:
        def read(self, image, *, roi=None, use_cache=None):
            calls["n"] += 1
            # 第一次常规 shop_clues 漏检个位数；第二次 2x 放大（无 roi）成功读出 "5"
            if roi is None and calls["n"] == 2:
                return [OcrBox(text="5", confidence=0.95, box=((10, 10), (30, 10), (30, 40), (10, 40)))]
            return []

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _, clues = parse_shop_offers(img, _FakeOcr())
    assert clues == 5


def test_normalize_card_rect_clips_subthreshold_top_contamination():
    """亚阈值顶部亮边拉长（如 top_up=20, bot_up=0, h_extra=20）截回基线，真弹起与底边截断不受影响。"""
    from svhp.activities.redvine.vision import _normalize_card_rect_and_selection

    # 未选中基线 top=70, bottom=243, median_h=173, shift_thresh=28
    adj, sel = _normalize_card_rect_and_selection((100, 50, 211, 243), 70.0, 243.0, 173.0, 28.0, crop_h=260)
    assert sel is False
    assert adj == (100, 70, 211, 243)

    # 真实弹起（顶边与底边同步上移 65px、牌高不变）仍判为 True 且不截断
    adj_lift, sel_lift = _normalize_card_rect_and_selection((100, 5, 211, 178), 70.0, 243.0, 173.0, 28.0, crop_h=260)
    assert sel_lift is True
    assert adj_lift == (100, 5, 211, 178)

    # 底边被 ROI 截断时禁止触发亚阈值顶边截回
    adj_clip, sel_clip = _normalize_card_rect_and_selection((100, 50, 211, 243), 70.0, 243.0, 173.0, 28.0, crop_h=245)
    assert sel_clip is False
    assert adj_clip == (100, 50, 211, 243)


def test_repair_out_of_order_ranks_fixes_outliers_and_preserves_suit_sort(monkeypatch):
    """降序手牌中 1~2 张误识为 Q 时触发多视角复核/夹逼修正；3+ 乱序（如按花色排序）绝不误改。"""
    import numpy as np
    from svhp.activities.redvine import vision as rv_vision
    from svhp.activities.redvine.rules import Card, HandCard
    from svhp.vision import OcrBox

    def _mk_cards(ranks_suits: list[tuple[int, str]]) -> list[HandCard]:
        return [
            HandCard(
                card=Card(rank=r, suit=s),
                slot_index=i,
                rect=(i * 111, 70, (i + 1) * 111, 243),
                center=(i * 111 + 55, 156),
                selected=False,
                confidence=0.90,
            )
            for i, (r, s) in enumerate(ranks_suits)
        ]

    # 1) 复现 R5 致命手牌：[Q, 10, 10, Q, Q, 7, 3, 2]，经复核修正为 9, 8
    cards_r5 = _mk_cards([
        (12, "rose"), (10, "moon"), (10, "feather"),
        (12, "moon"), (12, "star"), (7, "star"), (3, "feather"), (2, "rose"),
    ])
    imgs_r5 = [np.full((173, 111, 3), 240, dtype=np.uint8) for _ in cards_r5]
    # 给槽位 4、5 打唯一亮度标记供假 rec 识别
    imgs_r5[3] = np.full((173, 111, 3), 9, dtype=np.uint8)
    imgs_r5[4] = np.full((173, 111, 3), 8, dtype=np.uint8)

    def _fake_rec(_ocr, corner):
        tag = int(corner[0, 0, 0]) if corner.size > 0 else 0
        if tag == 9:
            return 9, 0.88
        if tag == 8:
            return 8, 0.84
        return None, 0.0

    class _NoopOcr:
        def read(self, image, *, roi=None, use_cache=None):
            return []

    monkeypatch.setattr(rv_vision, "_recognize_rank_rec_only", _fake_rec)
    repaired_r5 = rv_vision._repair_out_of_order_ranks(cards_r5, imgs_r5, _NoopOcr())
    assert [c.card.rank for c in repaired_r5] == [12, 10, 10, 9, 8, 7, 3, 2]

    # 2) 精确夹逼：[Q, 10, Q, 10, 7] 无复核命中时自动锁定区间 [10, 10] -> 10
    cards_squeeze = _mk_cards([
        (12, "rose"), (10, "moon"), (12, "star"), (10, "feather"), (7, "star"),
    ])
    imgs_squeeze = [np.full((173, 111, 3), 240, dtype=np.uint8) for _ in cards_squeeze]
    repaired_squeeze = rv_vision._repair_out_of_order_ranks(cards_squeeze, imgs_squeeze, _NoopOcr())
    assert [c.card.rank for c in repaired_squeeze] == [12, 10, 10, 10, 7]

    # 3) 3+ 张乱序（模拟玩家切到按花色排序）不触发任何修改
    cards_suit_sort = _mk_cards([
        (13, "star"), (5, "star"), (12, "moon"), (3, "moon"), (14, "feather"), (4, "feather"), (11, "rose"), (2, "rose"),
    ])
    imgs_suit_sort = [np.full((173, 111, 3), 240, dtype=np.uint8) for _ in cards_suit_sort]
    repaired_suit = rv_vision._repair_out_of_order_ranks(cards_suit_sort, imgs_suit_sort, _NoopOcr())
    assert [c.card.rank for c in repaired_suit] == [c.card.rank for c in cards_suit_sort]


def test_score_calibrator_prevents_stale_superset_inversion():
    """one_pair 升至 4.85x 后，旧样本 >=1.0 的 two_pair(2.87x) 托底至 >=3.88x，但虚高下修(<1.0)的牌型不被拉高。"""
    from svhp.activities.redvine.rules import ScoreCalibrator, TableState

    cal = ScoreCalibrator()
    cal.hand_scales["one_pair"] = 4.85
    cal.hand_real_samples["one_pair"] = [450]
    cal.hand_scales["two_pair"] = 2.87
    cal.hand_real_samples["two_pair"] = [594]
    # three_of_a_kind 被实测虚高下修至 0.45x (<1.0)，不得被托底拉高
    cal.hand_scales["three_of_a_kind"] = 0.45
    cal.hand_real_samples["three_of_a_kind"] = [120]

    st = TableState(round_index=7, total_rounds=14)
    cal.apply_to_state(st)
    assert st.score_scale_by_hand["two_pair"] >= 3.88
    assert st.score_scale_by_hand["three_of_a_kind"] == pytest.approx(0.45)
    # 无实测样本的 full_house 仍维持 0.90x 保底传导
    assert st.score_scale_by_hand["full_house"] == pytest.approx(round(4.85 * 0.90, 4))


def test_validate_shop_plan_blocks_unnecessary_sell_when_slots_and_clues_suffice():
    """未满槽且线索充足时禁止白卖知情者；缺钱或满槽时仍允许按需卖 1 张。"""
    from svhp.activities.redvine.ai_advisor import _validate_shop_plan
    from svhp.activities.redvine.rules import InformantEffect, ShopOffer, TableState

    owned = (
        InformantEffect(name="路人甲", raw_text="+10传闻", add_rumor=10),
        InformantEffect(name="路人乙", raw_text="+10传闻", add_rumor=10),
    )
    cheap_xmult = [ShopOffer(slot_index=0, name="火漆收藏家", text="每使用火漆×1.5可信度", price=6, kind="informant")]
    expensive_xmult = [ShopOffer(slot_index=0, name="博爱", text="四花色×3可信度", price=17, kind="informant")]

    # 1) 4/6 未满槽 + 19 线索买 6 线索卡：拦截多余卖卡
    plan_no_sell = _validate_shop_plan(
        {"sell_owned_slots": [0], "buy_slots": [0], "should_reroll": False, "reason": "误卖"},
        offers=cheap_xmult,
        clues=19,
        state=TableState(round_index=10, total_rounds=14, clues=19, informants_used=4, informants_cap=6, character_index=4),
        owned_informants=owned,
        allow_auto_sell=True,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        elapsed_ms=20.0,
        used_memories=0,
    )
    assert plan_no_sell is not None
    assert plan_no_sell.sell_owned_slots == ()
    assert plan_no_sell.buy_slots == (0,)

    # 2) 4/6 未满槽 + 15 线索买 17 线索卡：允许卖 1 张凑钱
    plan_for_cash = _validate_shop_plan(
        {"sell_owned_slots": [0], "buy_slots": [0], "should_reroll": False, "reason": "凑钱买博爱"},
        offers=expensive_xmult,
        clues=15,
        state=TableState(round_index=10, total_rounds=14, clues=15, informants_used=4, informants_cap=6, character_index=4),
        owned_informants=owned,
        allow_auto_sell=True,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        elapsed_ms=20.0,
        used_memories=0,
    )
    assert plan_for_cash is not None
    assert plan_for_cash.sell_owned_slots == (0,)
    assert plan_for_cash.buy_slots == (0,)

    # 3) 5/5 满槽 + 19 线索买 6 线索卡：允许卖 1 张腾槽
    plan_for_slot = _validate_shop_plan(
        {"sell_owned_slots": [0], "buy_slots": [0], "should_reroll": False, "reason": "满槽腾位"},
        offers=cheap_xmult,
        clues=19,
        state=TableState(round_index=10, total_rounds=14, clues=19, informants_used=5, informants_cap=5, character_index=4),
        owned_informants=owned,
        allow_auto_sell=True,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        elapsed_ms=20.0,
        used_memories=0,
    )
    assert plan_for_slot is not None
    assert plan_for_slot.sell_owned_slots == (0,)
    assert plan_for_slot.buy_slots == (0,)


def test_compile_informant_effect_local_unlocks_structured_conditions_without_llm():
    """纯本地词条编译无需 LLM：解锁零弃牌、末手、留手触发与成长卡当前值，概率卡仍保持保守。"""
    from svhp.activities.redvine.rules import compile_informant_effect_local, parse_informant_effect

    raw_zero = parse_informant_effect("绝境孤注", "当剩余弃牌次数为0时，×3可信度")
    assert raw_zero.conditional_uncertain is True
    comp_zero = compile_informant_effect_local(raw_zero)
    assert comp_zero.conditional_uncertain is False
    assert comp_zero.condition_tag == "zero_discards"
    assert comp_zero.mult_cred == pytest.approx(3.0)

    raw_last = parse_informant_effect("最后一战", "最后一次出牌时×3可信度")
    comp_last = compile_informant_effect_local(raw_last)
    assert comp_last.conditional_uncertain is False
    assert comp_last.condition_tag == "last_play"
    assert comp_last.mult_cred == pytest.approx(3.0)

    raw_hold = parse_informant_effect("静默君王", "留在手牌中的每张K触发×1.5可信度")
    comp_hold = compile_informant_effect_local(raw_hold)
    assert comp_hold.conditional_uncertain is False
    assert comp_hold.condition_tag == "held_rank"
    assert comp_hold.hold_trigger_ranks == (13,)
    assert comp_hold.hold_trigger_mult == pytest.approx(1.5)

    raw_scale = parse_informant_effect("火漆收藏家", "每使用一次火漆获得×0.1可信度（当前×1.8可信度）")
    comp_scale = compile_informant_effect_local(raw_scale)
    assert comp_scale.conditional_uncertain is False
    assert comp_scale.condition_tag == "scaling"
    assert comp_scale.mult_cred == pytest.approx(1.8)

    raw_rng = parse_informant_effect("赌徒", "1/4概率触发×4可信度")
    comp_rng = compile_informant_effect_local(raw_rng)
    assert comp_rng.conditional_uncertain is True


def test_deterministic_directive_and_table_pace_vs_off_archetype_discard():
    """固定算法流派推演与牌桌决策：达标两对直接出牌省弃牌，偏离主攻的弱顺子主动弃牌冲两对。"""
    from svhp.activities.redvine.rules import Card, DeckTracker, InformantEffect, TableState
    from svhp.activities.redvine.solver import recommend_action, synthesize_strategy_directive

    # 1) 博爱四花色核心 -> 自动禁同花并主攻顺子/三二互补/两对
    boai = InformantEffect(name="博爱", raw_text="计分牌含四花色×3可信度", mult_cred=3.0, condition_tag="all_four_suits")
    dir_boai = synthesize_strategy_directive(TableState(round_index=6, total_rounds=14), [boai])
    assert "flush" not in dir_boai.target_hands
    assert "straight" in dir_boai.target_hands

    # 2) 两对主攻流（实测两对≈3900，均需 1500）：手牌有两对时，非 04 角色也能稳健直出省弃牌
    st_tp = TableState(
        round_index=8,
        total_rounds=14,
        my_score=0,
        target_score=6000,
        plays_left=4,
        discards_left=3,
        character_index=1,
        hand_levels={"two_pair": 6},
        score_scale_by_hand={"two_pair": 10.0, "straight": 1.0},
    )
    obs = {"two_pair": 3900, "straight": 260}
    dir_tp = synthesize_strategy_directive(st_tp, [], observed_hand_avgs=obs)
    assert "two_pair" in dir_tp.target_hands

    hand_tp = [
        Card(14, "rose"), Card(14, "star"), Card(9, "rose"), Card(9, "feather"),
        Card(8, "moon"), Card(7, "star"), Card(4, "moon"), Card(3, "moon"),
    ]
    rec_tp = recommend_action(hand_tp, DeckTracker(), st_tp, directive=dir_tp, observed_hand_avgs=obs)
    assert rec_tp.action == "play"
    assert rec_tp.hand_type == "two_pair"

    # 3) 同配置下摸到仅 260 分的小顺子（远低于均需 1500 且手里有 AA 对子）：绝不盲打弱顺子，改弃杂牌冲两对！
    hand_weak_str = [
        Card(14, "rose"), Card(14, "star"), Card(8, "moon"), Card(7, "rose"),
        Card(5, "star"), Card(4, "rose"), Card(3, "star"), Card(2, "moon"),
    ]
    rec_disc = recommend_action(hand_weak_str, DeckTracker(), st_tp, directive=dir_tp, observed_hand_avgs=obs)
    assert rec_disc.action == "discard"


def test_plan_shop_deterministic_rules_swap_interest_and_empirical_filters():
    """一体化固定商店算法：硬禁冷门饮品、过滤低效火漆、守 25 息与超额/满槽刷新、安全换购与未满槽防误卖。"""
    from svhp.activities.redvine.rules import InformantEffect, ShopOffer, TableState
    from svhp.activities.redvine.solver import plan_shop_deterministic

    # 1) 硬禁孤独/四彩/完美拉格 & 跳过衰变火漆；满槽时卖低分非宿命强加算换乘算核
    owned_full = [
        InformantEffect(name="宿命核", raw_text="宿命：无法卖出 +6可信度", add_cred=6.0),
        InformantEffect(name="同乐之冠", raw_text="+4可信度", add_cred=4.0),
        InformantEffect(name="顺与从", raw_text="顺子×2.5可信度", mult_cred=2.5, required_hand="straight"),
        InformantEffect(name="白银生长", raw_text="+20传闻", add_rumor=20),
        InformantEffect(name="众者之冠", raw_text="+4可信度", add_cred=4.0),
    ]
    offers_swap = [
        ShopOffer(0, "亲与爱", "打出时×2.5可信度", price=6, kind="informant"),
        ShopOffer(1, "孤独拉格", "提升单牌等级", price=3, kind="drink"),
        ShopOffer(2, "四彩拉格", "提升四条等级", price=3, kind="drink"),
        ShopOffer(3, "衰变", "摧毁 2 张手牌", price=3, kind="wax"),
    ]
    st_full = TableState(round_index=8, total_rounds=14, clues=15, informants_used=5, informants_cap=5, character_index=4)
    plan_swap = plan_shop_deterministic(
        offers_swap,
        15,
        st_full,
        owned_informants=owned_full,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        allow_auto_sell=True,
    )
    # 必须卖 1 张非宿命弱卡（槽位 3 白银生长，绝不卖槽位 0 宿命或槽位 2 乘算）换购槽位 0 亲与爱，且跳过孤独/四彩/衰变
    assert len(plan_swap.sell_owned_slots) == 1
    assert plan_swap.sell_owned_slots[0] not in (0, 2)
    assert plan_swap.buy_slots == (0,)

    # 2) 未满槽且线索充足时绝不卖卡
    st_open = TableState(round_index=8, total_rounds=14, clues=19, informants_used=4, informants_cap=6, character_index=4)
    plan_open = plan_shop_deterministic(
        [ShopOffer(0, "火漆收藏家", "每使用火漆×1.5可信度", price=6, kind="informant")],
        19,
        st_open,
        owned_informants=owned_full[:4],
        allow_auto_sell=True,
    )
    assert plan_open.sell_owned_slots == ()
    assert plan_open.buy_slots == (0,)

    # 3) 早中期战力稳过下关且未满 25 息（非 04 边沁）严禁空刷；满 25+刷费后即使满槽也可刷找乘算核
    offers_blank = [
        ShopOffer(0, "孤独拉格", "提升单牌等级", price=3, kind="drink"),
        ShopOffer(1, "机遇", "+4可信度", price=3, kind="wax"),
    ]
    st_early = TableState(round_index=4, total_rounds=14, clues=18, informants_used=3, informants_cap=5, character_index=1)
    plan_save = plan_shop_deterministic(
        offers_blank,
        18,
        st_early,
        owned_informants=owned_full[:3],
        est_round_power=4000,
        next_est_target=1500,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        keep_interest=True,
    )
    assert plan_save.buy_slots == ()
    assert plan_save.should_reroll is False

    st_rich_full = TableState(round_index=8, total_rounds=14, clues=32, informants_used=5, informants_cap=5, character_index=1)
    plan_rich_rr = plan_shop_deterministic(
        offers_blank,
        32,
        st_rich_full,
        owned_informants=owned_full,
        est_round_power=4000,
        next_est_target=4000,
        reroll_cost=5,
        rerolls_used=0,
        max_rerolls=2,
        keep_interest=True,
        allow_auto_sell=True,
    )
    assert plan_rich_rr.should_reroll is True

    # 4) 持有火漆收藏家时，低价(<=3)消耗火漆主动购入喂成长乘算
    owned_wax_col = [InformantEffect(name="火漆收藏家", raw_text="每使用火漆获得×0.1可信度", mult_cred=1.5)]
    st_wc = TableState(round_index=8, total_rounds=14, clues=12, informants_used=4, informants_cap=5, wax_used=0, wax_cap=2, character_index=4)
    plan_wc = plan_shop_deterministic(
        [ShopOffer(0, "衰变", "摧毁 2 张手牌", price=3, kind="wax")],
        12,
        st_wc,
        owned_informants=owned_wax_col,
    )
    assert plan_wc.buy_slots == (0,)


def test_run_redvine_pure_deterministic_mode_zero_llm_calls(monkeypatch):
    """ai_enabled=False 时端到端跑完商店决策：完全走本地固定算法，零 LLM 网络调用且自动跳过冷门饮品/低效火漆。"""
    import svhp.activities.redvine.runner as rv_runner

    def _forbid_llm(*_args, **_kwargs):
        raise AssertionError("本地固定算法模式严禁调用 LLM 接口！")

    monkeypatch.setattr(rv_runner, "plan_shop_with_ai", _forbid_llm)
    monkeypatch.setattr(rv_runner, "decide_table_action_with_ai", _forbid_llm)
    monkeypatch.setattr(rv_runner, "enhance_informant_effect_with_ai", _forbid_llm)

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    shop_ocr = _FakeOcr({
        _roi_key("shop_title"): [_ocr_box("桌边服务", 510, 250)],
        _roi_key("shop_footer"): [_ocr_box("更换 5", 748, 968), _ocr_box("下一回合", 1205, 967)],
        _roi_key("shop_clues"): [_ocr_box("15", 360, 80)],
        _roi_key("shop_informants"): [_ocr_box("1/5", 280, 220)],
        _roi_key("shop_wax"): [_ocr_box("0/2", 1620, 410)],
        tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[0]): [
            _ocr_box("孤独拉格", 480, 420),
            _ocr_box("提升单牌等级", 480, 500),
            _ocr_box("购买 3", 480, 620),
        ],
        tuple(round(float(v), 4) for v in SHOP_CARD_ROIS[1]): [
            _ocr_box("顺与从", 1020, 420),
            _ocr_box("打出顺子时×3可信度", 1020, 500),
            _ocr_box("购买 8", 1020, 620),
        ],
    })
    backend = DryRunInput()
    ctx = BotContext(
        _StaticSource(img),
        ocr=shop_ocr,
        input_backend=backend,
        dry_run=False,
        **_fast_time_kwargs(),
    )
    msg = run_redvine(
        ctx,
        RedvineConfig(entry_mode="table", ai_enabled=False, auto_speed_up=False),
        max_steps=1,
        single_step=True,
    )
    assert "[算法]" in msg
    assert "顺与从" in msg
    assert "孤独拉格" not in msg


def test_1080p_slot5_partial_glow_and_full_height_bottom_edge_not_false_selected():
    """回归 16:9 多分辨率（1080p / 2K / 4K）槽位 5 假弹起与底边贴缘完整牌高判别，验证比例无关性。"""
    from svhp.activities.redvine.vision import (
        _normalize_card_rect_and_selection,
        _suppress_partial_glow_selections,
        _unselected_baseline_bottom,
        _unselected_baseline_top,
    )

    # 1) 分别按 1.0x (1080p)、1.33x (2K)、2.0x (4K) 等比缩放验证：完整牌高底边贴缘 + 顶边亮边拉高仍判假弹起
    for scale in (1.0, 4.0 / 3.0, 2.0):
        s = lambda v: int(round(v * scale))
        b_top_v = float(s(74))
        b_bot_v = float(s(248))
        med_h_v = b_bot_v - b_top_v
        thresh_v = max(26.0, med_h_v * 0.16)
        adj, sel = _normalize_card_rect_and_selection(
            (s(500), s(30), s(611), s(248)), b_top_v, b_bot_v, med_h_v, thresh_v, crop_h=s(250)
        )
        assert sel is False, f"scale={scale} failed"
        assert adj == (s(500), s(74), s(611), s(248))

        # 2) 同帧相对高度抑制在 1080p / 2K / 4K 下同样精准抑制半截亮边槽位 5
        rects = [
            (s(0), s(74), s(111), s(248)),
            (s(111), s(12), s(222), s(186)),    # 真弹起
            (s(222), s(12), s(333), s(186)),    # 真弹起
            (s(333), s(74), s(444), s(248)),
            (s(444), s(38), s(555), s(240)),    # 槽位 5 浅上移
            (s(555), s(74), s(666), s(248)),
            (s(666), s(74), s(777), s(248)),
            (s(777), s(74), s(888), s(248)),
        ]
        b_top = _unselected_baseline_top(rects)
        b_bot = _unselected_baseline_bottom(rects)
        norm_rects = list(rects)
        flags = [False, True, True, False, True, False, False, False]
        _suppress_partial_glow_selections(norm_rects, flags, b_top, b_bot, b_bot - b_top)
        assert flags == [False, True, True, False, False, False, False, False], f"scale={scale} failed"
        assert norm_rects[4][1] >= s(66)


def test_select_and_verify_cards_ignores_low_glow_extra_and_undoes_accidental_lift(monkeypatch):
    """核验器防反选守卫：目标牌均已弹起时忽略明显偏低的槽位 5 亮边误检，绝不点击「纠偏取消」反手误选。"""
    import svhp.activities.redvine.runner as rv_runner
    from svhp.activities.redvine.rules import Card, HandCard

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame = CapturedFrame(image=img, client_image=img, transform=CanvasTransform.identity(1920, 1080), source="test")
    hand_cards = [
        HandCard(card=Card(14 - i, "star"), slot_index=i, rect=(526 + i * 111, 804, 637 + i * 111, 976), center=(581 + i * 111, 890))
        for i in range(8)
    ]
    # 模拟点击槽位 1、2 后：槽位 1、2 真实弹起在 y=738..912 (cy=825)，槽位 5 被亮边误检为选中但 cy=868 (比目标低 43px!)
    fake_slots = [
        ((526, 804, 637, 976), "star", 0.9, False),
        ((637, 738, 748, 912), "star", 0.9, True),
        ((748, 738, 859, 912), "star", 0.9, True),
        ((859, 804, 970, 976), "star", 0.9, False),
        ((970, 760, 1081, 976), "star", 0.9, True),   # 槽位 5 cy=868 >= 825+20
        ((1081, 804, 1192, 976), "star", 0.9, False),
        ((1192, 804, 1303, 976), "star", 0.9, False),
        ((1303, 804, 1414, 976), "star", 0.9, False),
    ]
    monkeypatch.setattr(rv_runner, "detect_card_slots", lambda *_a, **_kw: fake_slots)

    backend = DryRunInput()
    ctx = BotContext(_StaticSource(img), ocr=_FakeOcr({}), input_backend=backend, dry_run=False, **_fast_time_kwargs())
    ok = rv_runner._select_and_verify_cards(
        ctx,
        frame,
        hand_cards,
        (1, 2),
        {},
        hand_roi=REDVINE_ROIS["hand_area"],
        expected_count=8,
    )
    assert ok is True
    # 仅应点击选中槽位 2、3 共 2 次，绝不得触发第 3 次点击（纠偏取消槽位 5）！
    assert len(backend.actions) == 2
