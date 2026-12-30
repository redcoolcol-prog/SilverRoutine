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
    # 模拟第 0 张完整牌（宽 111px）向上弹出 65px，覆盖到第 1 张槽位左侧顶部区域
    cv2.rectangle(c12, (s12_x0, 739), (s12_x0 + 111, 804), (248, 248, 246), -1)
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


def test_score_hand_two_stage_settlement_no_per_card_inflation():
    """两阶段结算：per_card 乘算（如加冕 K/Q ×2）先在计分牌阶段生效，绝不提前放大后续 hand 级 +可信度。"""
    from svhp.activities.redvine.rules import InformantEffect

    cards = [Card(12, "star"), Card(12, "moon")]  # QQ 成对：基础 10 传闻 × 2 可信度 + 20 牌传闻 = 30 传闻
    coronation = InformantEffect(
        name="加冕",
        raw_text="每张计分K或Q可信度×2",
        mult_cred=2.0,
        required_ranks=(12, 13),
        trigger_scope="per_card",
    )
    flat_plus = InformantEffect(
        name="旁证",
        raw_text="可信度+12",
        add_cred=12.0,
        trigger_scope="hand",
    )
    bd = score_hand(cards, TableState(), informants=[coronation, flat_plus])
    # 正确两阶段：基础 30 + 牌面 20 = 50 传闻，可信度 (2 * 2 * 2) + 12 = 20 -> 50 * 20 = 1000；
    # 错误旧公式会算成 (2 + 12) * 4 = 56 -> 2800
    assert bd.total_rumor == 50
    assert bd.total_cred == pytest.approx(20.0)
    assert bd.total_score == 1000


def test_score_calibrator_clamp_superset_floor_and_typical():
    """ScoreCalibrator 夹紧 6.0x、向超集牌型保底传导 0.90x 防成对倒挂两对，且 typical_observed_play_score 抗单次爆发。"""
    from svhp.activities.redvine.rules import ScoreCalibrator

    cal = ScoreCalibrator()
    assert cal.record("one_pair", 100, 1500) == pytest.approx(6.0)
    st = TableState()
    cal.apply_to_state(st)
    assert st.score_scale_by_hand["one_pair"] == pytest.approx(6.0)
    assert st.score_scale_by_hand["two_pair"] == pytest.approx(5.4)
    assert st.score_scale_by_hand["full_house"] == pytest.approx(5.4)

    cal.record("two_pair", 500, 800)
    cal.record("two_pair", 500, 900)
    # 近期真实得分 [1500, 800, 900] -> 中位数 900，而非最高 1500
    assert cal.typical_observed_play_score() == 900


def test_shop_kind_free_offer_sold_out_and_clue_speed_filter():
    """带附魔高阶知情者不误判火漆；商店空槽「暂无道具」标售罄、免费商品 price=0、2.0x 倍速不误读为线索。"""
    from svhp.activities.redvine.rules import classify_shop_offer_kind
    from svhp.activities.redvine.vision import SHOP_CARD_ROIS, parse_informant_popup, parse_shop_offers

    assert classify_shop_offer_kind("镜中之冠", "愉悦：×1.5可信度，打出的传闻均触发") == "informant"
    assert classify_shop_offer_kind("献礼", "为2张选定牌赋予强化") == "wax"

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _FakeOcr({
        REDVINE_ROIS["shop_clues"]: [
            _ocr_box("2.0x", 160, 80),
            _ocr_box("18", 350, 80),
        ],
        SHOP_CARD_ROIS[0]: [_ocr_box("暂无道具", 520, 500)],
        SHOP_CARD_ROIS[1]: [
            _ocr_box("旁证", 760, 420),
            _ocr_box("可信度+15", 760, 520),
            _ocr_box("免费", 760, 740),
        ],
    })
    offers, clues = parse_shop_offers(img, ocr)
    assert clues == 18
    assert offers[0].sold_out is True
    assert offers[1].price == 0
    srec = recommend_shop(offers, 0, TableState(clues=0))
    assert any(o.name == "旁证" for o in srec.buy_order)

    # 商店背景防串扰：弹窗未弹开时「桌边服务」绝不被误存为知情者
    ocr_bg = _FakeOcr({
        REDVINE_ROIS["shop_informant_popup"]: [_ocr_box("桌边服务", 520, 300)],
    })
    nm, rar, desc, btn = parse_informant_popup(img, ocr_bg, in_shop=True)
    assert nm == "" and desc == "" and btn is None









