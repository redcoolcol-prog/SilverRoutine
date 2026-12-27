"""红藤六牌组专属参数、同名副本与规则类知情者的离线回归。"""
from dataclasses import replace
import itertools
import random

import numpy as np
import pytest

from svhp.activities.redvine import forecast, runner, solver
from svhp.activities.redvine.rules import (
    SUITS, Card, DeckTracker, ShopOffer, TableState, classify_shop_offer_kind,
    deck_for_character, next_round_target, parse_informant_effect, round_profile, score_hand,
)
from svhp.activities.redvine.vision import REDVINE_ROIS, RedvinePageResult, read_result_outcome
from svhp.vision import OcrBox


def effect(text, name="测试"):
    return parse_informant_effect(name, text)


def test_role_fallback_and_zero_actions():
    class Reader:
        def read(self, image, *, roi, **kw):
            if roi == REDVINE_ROIS["hud_top_right"]:
                return [OcrBox("回合 5/14", 1.0, ((0, 0),) * 4)]
            return []

    for cid, plays, slots, n in ((1, 4, 5, 8), (2, 3, 6, 8), (3, 4, 5, 8),
                                (4, 4, 5, 8), (5, 4, 4, 10), (6, 4, 5, 8)):
        limit = 7 if cid == 1 else 2
        for level in range(1, limit + 2):
            profile = round_profile(cid, level)
            assert (profile.hand_size, profile.plays, profile.informants_cap) == (n, plays, slots)
            assert profile.discards == (3 if level >= limit else 4)
            data = dict(last_round=4, last_total_rounds=14, last_target_score=1200, last_slots=None,
                        read_speed=False, character_index=cid, difficulty=level, last_actions=(1, 0))
            page = RedvinePageResult("table", "离线")
            st = runner._read_round_hud(None, Reader(), page, **data)
            assert (st.plays_left, st.discards_left, st.informants_cap) == (plays, profile.discards, slots)
            assert st.target_score == 0
            data["last_round"] = 5
            st = runner._read_round_hud(None, Reader(), page, **data)
            assert (st.plays_left, st.discards_left) == (1, 0)
            page = replace(page, action_lines=[OcrBox("出牌(0) 弃牌(2)", 1.0, ((0, 0),) * 4)])
            st = runner._read_round_hud(None, Reader(), page, **data)
            assert (st.plays_left, st.discards_left) == (0, 2)


def test_double_deck_replacement_and_screen_repeats():
    d = DeckTracker(character_index=6)
    h = [Card(14, "moon"), Card(2, "feather")]
    d.observe_hand(h)
    d.observe_hand(h)
    assert d.remaining_count == 50
    d.commit_move(h, (0,))
    d.observe_hand(h)
    assert d.remaining_count == 49 and h[0] not in d.remaining_cards()
    d.observe_hand(h)
    assert d.remaining_count == 49
    d.reset_round()
    d.observe_hand(h)
    assert d.remaining_count == 50
    d.reset_run(character_index=3)
    assert d.remaining_count == 40 and not any(c.is_face for c in d.remaining_cards())


@pytest.mark.parametrize("cid", range(1, 7))
def test_fast_forecast_equals_scorer_for_all_decks(cid):
    rng = random.Random(5300 + cid)
    deck = deck_for_character(cid)
    n = 10 if cid == 5 else 8
    hands = [rng.sample(deck, n) for _ in range(32)]
    if cid == 5:
        hands.append([Card(i, s) for s in SUITS[:2] for i in (2, 4, 6, 8, 12)])
        hands.append([Card(i + j, s) for j, s in enumerate(SUITS[:2]) for i in range(3, 8)])
    if cid == 6:
        hands.append([Card(i, "moon") for i in (4, 4, 7, 7, 14, 14, 8, 9)])
        hands.append([Card(i, "feather") for i in (8, 8, 9, 10, 11, 12, 12, 14)])
    masks = [forecast._deal_bits(h, (), cid == 6)[0] for h in hands]
    st = TableState(character_index=cid)
    table = forecast.scoring_table(st, [])
    scores, pick, *_ = forecast._best(np.array(list(map(sum, masks))), table, cid == 6)
    for hand, bits, score, chosen in zip(hands, masks, scores, forecast._normalize_pick(pick), strict=True):
        cards = [c for c, bit in zip(hand, bits) if bit & chosen]
        assert 1 <= len(cards) <= 5
        assert score_hand(cards).total_score == score == solver._quick_eval_score(hand, st, None)


def test_four_merge_skip_wild_and_kickers():
    four = effect("同族类型和连环类型可以由4张传闻组成")
    merge = effect("月牙和蔷薇视为同一花色，雪花和羽毛视为同一花色。")
    skip = effect("连环类型可以相隔一个点数组成")
    h = [Card(i, "moon") for i in (2, 5, 8, 13)] + [Card(14, "rose")]
    bd = score_hand(h, informants=[four])
    assert (bd.hand_type, bd.total_score) == ("flush", (50 + 2 + 5 + 8 + 10) * 6)
    assert score_hand(h, informants=[merge]).total_score == bd.total_score + 66
    assert score_hand(h[:4] + [replace(h[-1], enhancement="wild")]).total_score == bd.total_score + 66
    assert score_hand(h).hand_type == "high_card"
    r = [Card(i, SUITS[j % 4]) for j, i in enumerate((4, 5, 7, 8, 9))]
    assert score_hand(r, informants=[skip]).hand_type == "straight"
    assert score_hand(r[1:], informants=[four, skip]).hand_type == "straight"
    assert score_hand(r[:4], informants=[four]).hand_type == "high_card"


def test_card_bonuses_in_order_with_variants_and_repetition():
    qk = [Card(12, "star"), Card(12, "feather")]
    crown = effect("计分时，K与Q x2可信度 恐惧：传闻+50")
    plus = effect("打出时+4可信度")
    mult = effect("打出时×2可信度")
    assert score_hand(qk, informants=[crown, plus]).total_score == 100 * (2 * 4 + 4)
    assert score_hand(qk, informants=[mult, plus]).total_score == 50 * 8
    assert score_hand(qk, informants=[plus, mult]).total_score == 50 * 12
    odd = effect("奇数传闻（A、9、7、5、3）计分时 +4可信度")
    assert [n for n in range(2, 15) if odd.matches_card(Card(n, "moon"))] == [3, 5, 7, 9, 14]
    ace = [Card(14, "moon")]
    again = effect("计分时，打出的奇数传闻将额外触发1次")
    assert score_hand(ace, informants=[odd, again]).total_score == (10 + 22) * (1 + 8)
    assert classify_shop_offer_kind("成对加成", "包含成对+4可信度 愉悦：可信度×1.5") == "informant"


def test_conditional_scores_and_discard_consumption():
    pair = [Card(14, "star"), Card(14, "moon")]
    last = effect("每回合的最后一次出牌×3可信度")
    spare = effect("剩余弃牌次数≥2时 +15可信度")
    boost = effect("若打出的传闻包含成对类型，则这名知情者获得+8可信度")
    st = TableState(plays_left=2, discards_left=2, informants=[boost, spare, last])
    assert score_hand(pair, st).total_score == 52 * 25
    assert score_hand(pair, replace(st, plays_left=1, discards_left=1)).total_score == 52 * 10 * 3
    result = solver._evaluate_discard_options(pair + [Card(2, "moon")], [Card(9, "rose")],
                                             st, None, current_score=52 * 25, protected_indices={0, 1})
    assert result is not None and result[0] == (2,) and result[-1] == 52 * 10
    unknown = effect("若有1/4概率在最后一次出牌×3可信度")
    assert score_hand(pair, TableState(plays_left=1), informants=[unknown]).total_score == 104


def test_no_unhelpful_merge_or_face_offer_for_special_decks():
    merge = ShopOffer(0, "同盟", "月牙和蔷薇视为同一花色，雪花和羽毛视为同一花色。", 7)
    encore = ShopOffer(1, "安可", "计分时，打出的人物传闻将额外触发1次", 7)
    for cid, item in ((6, merge), (3, encore)):
        a = TableState(character_index=cid, clues=25)
        assert solver._score_single_offer(item, a)[0] <= 2
        assert solver._score_single_offer(item, replace(a, character_index=1))[0] > 20


def test_flexible_solver_matches_all_subsets():
    rng = random.Random(4427)
    for cid in range(1, 7):
        h = rng.sample(deck_for_character(cid), 10 if cid == 5 else 8)
        for name in ("辐射", "同盟", "宽容", "跳跃", "计分时每有1张不计分的传闻+20传闻"):
            e = effect(name, name)
            st = TableState(character_index=cid, target_score=10000, plays_left=1, discards_left=0, informants=[e])
            expected = max(score_hand(g, st).total_score for n in range(1, 6) for g in itertools.combinations(h, n))
            rec = solver.recommend_action(h, state=st)
            assert rec.estimated_score == expected


def test_keep_known_full_house_for_last_play():
    h = [Card(11, s) for s in SUITS[:3]] + [Card(7, s) for s in SUITS[:2]]
    h += [Card(4, "feather"), Card(5, "moon"), Card(13, "rose")]
    last = effect("每回合的最后一次出牌×3可信度")
    st = TableState(plays_left=2, discards_left=0, target_score=1700, informants=[last])
    first = solver.recommend_action(h, state=st)
    assert first.action == "play" and set(first.indices).isdisjoint(range(5))
    second = solver.recommend_action(h[:5], state=replace(st, plays_left=1, my_score=first.estimated_score))
    assert second.win_now and second.estimated_score == 624 * 3


def test_forecast_updates_tables_as_resources_are_consumed():
    effects = [effect("每回合的最后一次出牌×3可信度"), effect("剩余弃牌次数≥2时 +15可信度")]
    st = TableState(plays_left=3, discards_left=3, target_score=8000, informants=effects)
    tables = forecast.turn_tables(st, effects)
    assert tables is not None
    for p, d in itertools.product(range(1, 4), range(4)):
        for i in range(9):
            cards = forecast._scoring_cards(i)
            expected = score_hand(cards, replace(st, plays_left=p, discards_left=d)).total_score
            assert expected == tables[p, d, i, sum(c.chip_value for c in cards)]


@pytest.mark.parametrize("cid", (1, 3, 5, 6))
def test_padded_preview_consistent_with_exhaustive_scoring(cid):
    rng = random.Random(3453)
    pool = deck_for_character(cid)
    ids = [rng.sample(range(len(pool)), 10 if cid == 5 else 8) for _ in range(4)]
    for text in ("辐射", "计分时每有1张不计分的传闻+20传闻", "若仅有2张传闻不参与计分+10可信度"):
        st = TableState(character_index=cid, informants=[effect(text, text)])
        st.apply_drink_upgrade("one_pair", levels=2)
        batch = forecast.padded_scores(pool, st, st.informants, solver._flags(st, None))
        for group, score in zip(ids, batch(ids), strict=True):
            expected = solver._quick_eval_score([pool[i] for i in group], st, None)
            assert score == expected


def test_paired_flush_requires_card_specific_scoring():
    h = [Card(i, "moon") for i in (9, 9, 13, 12, 10)]
    effects = [effect("若打出的传闻包含成对类型，则这名知情者获得+8可信度")]
    st = TableState(character_index=6, informants=effects)
    assert forecast.scoring_table(st, effects) is None
    assert score_hand(h, st).total_score == 98 * 14


def test_confirmed_insignia_and_ambiguous_copies():
    ace = Card(14, "moon")
    d = DeckTracker(character_index=1)
    d.observe_hand([ace])
    assert d.apply_insignia([ace], "给予劫夺印记") == 1
    assert score_hand(d.known_cards([ace])).total_score == 51
    assert d.apply_insignia([ace], "重啸印记") == 1
    assert score_hand(d.known_cards([ace])).total_score == 105
    assert d.apply_insignia([ace], "献身印记") == 1
    assert score_hand(d.known_cards([ace])).total_score == 42
    assert d.apply_insignia([ace], "蛰伏印记") == 1
    d.reset_round()
    assert d.known_cards([ace])[0].hold_mult == 1.5
    assert d.apply_insignia([ace], "契机印记") == 1
    assert score_hand(d.known_cards([ace])).total_score == 21
    assert not d.apply_insignia([ace], "随机附加重啸或劫夺印记")
    assert d.apply_insignia([ace], "形变印记") == 1
    assert score_hand(d.known_cards([ace]) + [Card(r, "rose") for r in (2, 5, 7, 9)]).hand_type == "flush"
    d.reset_run(character_index=6)
    assert d.apply_insignia([ace], "蛰伏印记") == 0
    assert d.known_cards([ace, ace]) == [ace, ace]


def test_new_rule_changes_drink_preference():
    leap = ShopOffer(0, "跳跃", "连环类型可以相隔一个点数组成", 7)
    flush = ShopOffer(1, "汽水", "提升同族等级", 3)
    run = ShopOffer(2, "汽水", "提升连环等级", 3)
    st = TableState(round_index=7, clues=10)
    rec = solver.recommend_shop([flush, leap, run], 10, st, keep_interest=False)
    assert rec.buy_order == (leap, run)
    assert not st.informants


def test_result_stats_require_positive_evidence():
    class Reader:
        def read(self, image, *, roi, use_cache):
            assert not use_cache and roi == REDVINE_ROIS["result_center"]
            return [OcrBox(image, 1.0, ((0, 0),) * 4)]

    values = [read_result_outcome(text, Reader()) for text in
              ("竞秘成功", "挑战失败", "回合成功", "本次结算完成", "竞秘胜利")]
    assert values == [True, False, None, None, True]
    assert "66.7%" in runner._result_stats_text(values)
    assert "未识别 2 局" in runner._result_stats_text(values)
    assert "暂无" in runner._result_stats_text([None])


def test_short_deck_can_reach_last_partial_refill():
    # 40 张牌去掉开局 8 张只剩 32 张，小于 7 批 5 张，但仍可完整推演。
    h = [Card(r, s) for r, s in (
        (2, "moon"), (7, "moon"), (9, "moon"), (10, "moon"),
        (8, "rose"), (6, "star"), (14, "feather"), (4, "rose"),
    )]
    st = TableState(character_index=3, target_score=1600, plays_left=4, discards_left=4, deck_remaining=32)
    rec = solver.recommend_action(h, state=st)
    assert "推演" in rec.reason and 1 <= len(rec.indices) <= 5
    one, two = forecast._probability_tables()
    assert one[2, 1, 5] == 1 and two[2, 1, 5] == 0 and two[2, 2, 5] == 1


def test_extended_hands_and_combined_rules():
    rng = random.Random(135733)
    effects = [effect("", "跳跃"), effect("", "同盟")]
    for n in (7, 8, 9, 10, 11, 12):
        st = TableState(informants=effects)
        table = forecast.scoring_table(st, effects)
        hands = [rng.sample(deck_for_character(1), n) for _ in range(10)]
        bits = [forecast._deal_bits(hand, [], True, True)[0] for hand in hands]
        raw = np.asarray(list(map(sum, bits)))
        scores, picks, *_ = forecast._best(raw, table, True, skip=True)
        for h, score, mask, keys in zip(hands, scores, forecast._normalize_pick(picks), bits, strict=True):
            picked = [c for key, c in zip(keys, h, strict=True) if key & mask]
            assert 1 <= len(picked) <= 5
            assert score == score_hand(picked, st).total_score == solver._quick_eval_score(h, st, None)
        assert all(int(x).bit_count() == 5 for x in forecast._trim(raw, 5))


def test_value_only_looks_at_unordered_plain_cards(monkeypatch):
    from svhp.activities.redvine import value

    hand = [Card(r, "star") for r in (2, 5, 9, 10)]
    hand += [Card(r, s) for r, s in ((3, "moon"), (7, "feather"), (8, "rose"), (4, "moon"))]
    state = TableState(plays_left=3, discards_left=2, target_score=1250)
    observed = []
    original = value.estimate

    def check(h, deck, p, d, gap, table):
        assert not np.any(h & deck)
        assert (np.bitwise_count(h) == 8).all()
        wins, diff, best = original(h, deck, p, d, gap, table)
        assert np.isfinite(wins).all() and ((wins >= 0) & (wins <= 1)).all()
        assert np.all(wins[best >= gap] == 1) and np.all(diff[best >= gap] == 0)
        observed.append(len(h))
        return wins, diff, best

    monkeypatch.setattr(value, "estimate", check)
    a = solver.recommend_action(hand, state=state)
    assert observed and a == solver.recommend_action(hand, DeckTracker(reversed(deck_for_character(1))), state)
    observed.clear()
    state.apply_drink_upgrade("flush")
    solver.recommend_action(hand, state=state)
    assert not observed


def test_shop_keeps_controllable_last_hand_multiplier():
    last = ShopOffer(0, "末手", "每回合的最后一次出牌×3可信度", 5, "informant")
    four = ShopOffer(1, "宽容", "同族类型和连环类型可以由4张传闻组成", 5, "informant")
    st = TableState(character_index=2, round_index=6, plays_left=3, discards_left=3, clues=8)
    st.apply_drink_upgrade("straight")
    for offers in ((last, four), (four, last)):
        rec = solver.recommend_shop(offers, 8, st, keep_interest=False)
        assert rec.buy_order == (last,)
        assert not st.informants and st.clues == 8


@pytest.mark.parametrize("cid", range(1, 7))
def test_all_scored_draws_use_highest_legal_kickers(cid):
    rng = random.Random(89315 + cid)
    pool = deck_for_character(cid)
    st = TableState(character_index=cid, informants=[effect("每张打出的传闻都会被计分")])
    st.apply_drink_upgrade("two_pair")
    table = forecast.scoring_table(st, st.informants)
    assert table is not None
    hands = [rng.sample(pool, 10 if cid == 5 else 8) for _ in range(6)]
    hands += [rng.sample(pool, n) for n in (1, 2, 3, 4)]
    if cid == 6:
        hands.append([Card(n, "moon") for n in (2, 2, 7, 7, 10, 11, 13, 14)])
    masks = [forecast._deal_bits(h, (), cid == 6)[0] for h in hands]
    scores, pick, *_ = forecast._best(np.array(list(map(sum, masks))), table, cid == 6, padded=True)
    for hand, bits, score, chosen in zip(hands, masks, scores, forecast._normalize_pick(pick), strict=True):
        cards = [c for c, bit in zip(hand, bits) if bit & chosen]
        assert len(cards) == min(len(hand), 5)
        assert score_hand(cards, st).total_score == score == solver._quick_eval_score(hand, st, None)
    assert forecast.scoring_table(st, [*st.informants, effect("每张传闻计分时+3可信度")]) is None


def test_known_regular_targets_require_matching_round_and_difficulty():
    for cid in range(1, 7):
        for level in range(1, 9 if cid == 1 else 4):
            index = level if cid == 1 else level + 5
            fourth = 1000 if index <= 4 else 1100 if index <= 7 else 1500
            assert next_round_target(cid, level, 3, 300) == fourth
            assert next_round_target(cid, level, 3, 301) is None
            assert next_round_target(cid, level, 14, 37500) is None
    assert next_round_target(4, 2, 13, 20000) == 30000
    assert next_round_target(1, 8, 13, 25000) == 37500
    assert next_round_target(2, 4, 3, 300) is None
    assert next_round_target(0, 0, 3, 300) is None


def test_resources_and_level_bonuses_follow_ocr():
    effects = [effect("手牌上限＋2、每回合出牌次数−1"), effect("弃牌次数+1")]
    assert all(e.is_recognized for e in effects)
    p = round_profile(2, 2, effects)
    assert (p.hand_size, p.plays, p.discards) == (10, 2, 4)
    assert round_profile(5, 1, effects).hand_size == 12
    assert not effect("50%概率弃牌次数+1").extra_discards
    assert not effect("每有1次剩余弃牌次数，这名知情者便获得+25传闻").extra_discards
    st = TableState(informants=[effect("将目前传闻类型等级总和×2增加至可信度"),
                                effect("打出的传闻类型每有1级，这名知情者便获得+15传闻")])
    assert st.informants[0].mult_cred == 1.0
    st.apply_drink_upgrade("one_pair", add_rumor=15, add_cred=2)
    st.apply_drink_upgrade("straight", levels=2)
    assert st.hand_levels["one_pair"] == 2
    cards = [Card(8, "moon"), Card(8, "rose")]
    result = score_hand(cards, st)
    assert result.total_rumor == 45 + 16 + 30
    assert result.total_cred == 4 + (9 + 1 + 2) * 2


def test_stacked_descriptions_only_match_whole_conditions():
    combo = effect("若打出的传闻包含连环类型且有3张相同族色的传闻，则这名知情者获得+50传闻")
    straight = [Card(i, "moon" if i <= 4 else "feather") for i in range(2, 7)]
    flush = [Card(i, "moon") for i in (2, 3, 5, 7, 9)]
    assert combo.required_hand == "straight"
    assert score_hand(straight, informants=[combo]).informant_rumor == 50
    assert score_hand(flush, informants=[combo]).informant_rumor == 0
    assert score_hand([*straight[:2], Card(4, "star"), *straight[3:]], informants=[combo]).informant_rumor == 0
    suited = effect("若打出的传闻包含同族类型，则给予×2可信度")
    assert score_hand(flush, informants=[suited]).mult_factor == 2
    assert score_hand(straight, informants=[suited]).mult_factor == 1
    noisy = effect("稀有 若打出的传闻包含同族类型， 则给予 ×2 可信度 8")
    assert score_hand(flush, informants=[noisy]).mult_factor == 2
    assert score_hand(straight, informants=[noisy]).mult_factor == 1
    fated = "稀有 若打出的传闻包含同族类型，则给予×2可信度，宿命：无法卖出或摧毁 8"
    assert classify_shop_offer_kind("亲与爱", fated) == "informant"
    assert score_hand(flush, informants=[effect(fated)]).mult_factor == 2
    assert "宿命" in effect(fated).raw_text
    assert effect("罕见 可信度 + 10").add_cred == 10
    limited = effect("稀有 若打出的传闻包含同族类型且剩余线索大于30，则×2可信度 8")
    assert score_hand(flush, informants=[limited]).mult_factor == 1
    unique = effect("若打出的可计分传闻不少于2张且点数各不相同则+60传闻")
    assert score_hand(straight, informants=[unique]).informant_rumor == 60
    assert not score_hand([Card(7, s) for s in SUITS[:2]], informants=[unique]).informant_rumor
    trade = effect("手牌上限-1、弃牌次数+3")
    assert (trade.extra_hand, trade.extra_discards) == (-1, 3)
    growth = effect("每打出1张未被计分的传闻，这名知情者便获得+4可信度")
    assert score_hand(flush, informants=[growth]).informant_cred == 0
    unmarked = effect("计分时，每有1张未强化的传闻+3传闻+2可信度")
    check = score_hand([Card(7, "moon"), Card(7, "star", bonus_chips=30)], informants=[unmarked])
    assert (check.informant_rumor, check.informant_cred) == (3, 2)


@pytest.mark.parametrize("cid", [1, 3, 5, 6])
def test_additive_suit_and_rank_rules_in_padded_hands(cid):
    pool = deck_for_character(cid)
    groups = [random.Random(884 + k).sample(range(len(pool)), 10 if cid == 5 else 8) for k in range(3)]
    for first in ("每张打出的传闻都会被计分", "计分时每有1张不计分的传闻+20传闻"):
        effects = [effect(first), effect("月牙花色传闻计分时+3可信度，愉悦：可信度×1.5"),
                   effect("奇数传闻计分时+31传闻"), effect("若打出的5张传闻均参与计分，则获得+4可信度")]
        state = TableState(character_index=cid, informants=effects)
        batch = forecast.padded_scores(pool, state, effects, solver._flags(state, None))
        assert batch is not None
        for ids, score in zip(groups, batch(groups), strict=True):
            hand = [pool[i] for i in ids]
            assert solver._quick_eval_score(hand, state, None) == score
        mult = effect("计分时，K与Q×2可信度")
        assert forecast.padded_scores(pool, state, effects + [mult], solver._flags(state, None)) is None


def test_informant_scans_preserve_slots_only_with_matching_names():
    first = effect("可信度+8", "甲")
    other = effect("可信度×2", "乙")
    fresh = effect("可信度+10", "甲")
    known = [first, other]
    assert runner._merge_informant_scan(known, {0: fresh}, 2) == [fresh, other]
    assert runner._merge_informant_scan(known, {1: effect("", "乙")}, 2) == known
    assert runner._merge_informant_scan(known, {1: first}, 2) == [first]
    assert runner._merge_informant_scan(known, {0: fresh}, 1) == [fresh]
    assert runner._merge_informant_scan(known, {0: other, 1: first}, 2) == [other, first]
    assert known == [first, other]


def test_effect_units_and_purchases_that_enable_each_other():
    face = ShopOffer(0, "人物", "计分时，人物传闻+6可信度", 5, "informant")
    group = ShopOffer(1, "群像", "所有传闻均视为人物传闻", 5, "informant")
    named = ShopOffer(2, "指定人物", "计分时，K与Q×2可信度", 5, "informant")
    assert effect(face.text).add_rumor == 0
    assert effect("每张人物传闻+12.5可信度").add_rumor == 0
    assert effect("传闻+12").add_rumor == 12
    assert effect("可信度+12").add_cred == 12
    st = TableState(character_index=3, round_index=5, clues=10)
    for offers in ((face, group), (group, face)):
        rec = solver.recommend_shop(offers, 10, st, keep_interest=False)
        assert rec.buy_order == (group, face)
        assert not st.informants and st.clues == 10
    assert solver.recommend_shop([group, named], 10, st, keep_interest=False).buy_order == (group,)
    assert solver.recommend_shop([group, face], 5, st, keep_interest=False).buy_order == (group,)
    assert not solver.recommend_shop([replace(group, sold_out=True), face], 10, st, keep_interest=False).buy_order
    star = ShopOffer(0, "雪花", "雪花花色传闻计分时+3可信度", 5, "informant")
    merge = ShopOffer(1, "同盟", "月牙和蔷薇视为同一花色，雪花和羽毛视为同一花色", 5, "informant")
    st = replace(st, character_index=6)
    assert solver.recommend_shop([star, merge], 10, st, keep_interest=False).buy_order == (merge, star)
    assert not solver.recommend_shop([star, merge], 5, st, keep_interest=False).buy_order
    first = ShopOffer(0, "弃子", "计分时每有1张不计分的传闻+20传闻", 4, "informant")
    second = ShopOffer(1, "辐射", "每张打出的传闻都会被计分", 4, "informant")
    assert len(solver.recommend_shop([first, second], 10, st, keep_interest=False).buy_order) == 1
