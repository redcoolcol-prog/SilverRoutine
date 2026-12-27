"""红藤多步推演的离线回归。"""

import math
import random
from dataclasses import replace

import numpy as np
import pytest

from svhp.activities.redvine import forecast
from svhp.activities.redvine.rules import (
    SUITS, Card, DeckTracker, InformantEffect, ScoreCalibrator, TableState, score_hand, standard_deck,
)
from svhp.activities.redvine.solver import _quick_eval_score, recommend_action


HAND = [Card(n, "star") for n in (2, 5, 9, 12)] + [
    Card(3, "moon"), Card(7, "feather"), Card(10, "rose"), Card(4, "moon"),
]


def test_score_and_selected_cards_match_rules():
    rng = random.Random(7949)
    cards = standard_deck()
    hands = [rng.sample(cards, 8) for _ in range(128)]
    hands.extend([
        [Card(i, "star") for i in (14, 2, 3, 4, 5, 6, 9, 13)],
        [Card(i, s) for i in (7, 8) for s in SUITS[:3]] + [Card(3, "rose"), Card(10, "moon")],
        [Card(i, s) for i in (2, 3, 4, 5) for s in SUITS[:2]][:6] + [Card(5, "rose"), Card(14, "moon")],
    ])
    bits = np.array([sum(forecast._bit(c) for c in hand) for hand in hands])
    st = TableState(informants=[InformantEffect("固定加成", "", add_rumor=10, mult_cred=1.5)])
    table = forecast.scoring_table(st, st.informants)
    score, pick, *_ = forecast._best(bits, table)
    for hand, expected, chosen in zip(hands, score, forecast._normalize_pick(pick), strict=True):
        played = [c for c in hand if forecast._bit(c) & chosen]
        assert 1 <= len(played) <= 5
        assert score_hand(played, st).total_score == expected == _quick_eval_score(hand, st, None)


def test_draw_probability_matches_combinations():
    one, two = forecast._probability_tables()
    for n, left, k in ((44, 10, 5), (19, 4, 4), (7, 6, 5), (10, 0, 4)):
        miss = math.comb(n - left, k) / math.comb(n, k)
        hit_once = left * math.comb(n - left, k - 1) / math.comb(n, k)
        assert one[n, left, k] == pytest.approx(1 - miss)
        assert two[n, left, k] == pytest.approx(1 - miss - hit_once)


def test_uniform_calibration_still_uses_forecast_without_reading_deck_order():
    st = TableState(target_score=600, plays_left=3, discards_left=2)
    calibration = ScoreCalibrator()
    calibration.record("one_pair", 98, 98)
    calibration.apply_to_state(st)
    original = HAND.copy()
    rec = recommend_action(HAND, DeckTracker(), st)
    assert rec.action == "discard" and rec.probability_label == "整轮达标率"
    assert 0 < rec.discard_draw_prob <= 1
    assert set(rec.indices) == {4, 5, 6, 7}
    assert rec == recommend_action(HAND, DeckTracker(reversed(standard_deck())), st)
    assert HAND == original


def test_special_cards_and_effects_keep_general_solver(monkeypatch):
    def fail(*args):
        pytest.fail("特殊局面不应使用标准牌的多步推演")

    monkeypatch.setattr(forecast, "forecast", fail)
    st = TableState(target_score=900, plays_left=2, discards_left=1)
    recommend_action(HAND, state=replace(st, character_index=4))
    recommend_action(HAND, state=st, hold_keys={HAND[-1].key})
    recommend_action([replace(HAND[0], bonus_mult=2), *HAND[1:]], state=st)
    recommend_action(HAND, DeckTracker(standard_deck() + [Card(14, "moon")]), st)
    recommend_action(HAND, state=st, informants=[InformantEffect("条件", "", required_suit="star")])
    recommend_action(HAND, state=replace(st, score_scale_by_hand={"one_pair": 10.0}))


def test_only_last_play_cannot_be_spent_before_a_draw():
    st = TableState(target_score=1100, plays_left=1, discards_left=2)
    rec = recommend_action(HAND, state=st)
    assert rec.action == "discard" and 1 <= len(rec.indices) <= 5
    assert 0 <= rec.discard_draw_prob <= 1
    assert recommend_action(HAND, state=replace(st, discards_left=0)).action == "play"


def test_upgraded_full_house_can_use_three_of_four_copies():
    st = TableState(plays_left=2, discards_left=1, target_score=1400)
    st.apply_drink_upgrade("full_house")
    table = forecast.scoring_table(st, [])
    assert table is not None
    hand = [Card(i, s) for i in (13, 14) for s in SUITS]
    bits = np.array([sum(forecast._bit(c) for c in hand)])
    scores, picks, *_ = forecast._best(bits, table)
    mask = forecast._normalize_pick(picks)[0]
    played = [c for c in hand if mask & forecast._bit(c)]
    assert len(played) == 5
    assert score_hand(played, st).hand_type == "full_house"
    assert score_hand(played, st).total_score == scores[0] == _quick_eval_score(hand, st, None)
    assert "推演" in recommend_action(HAND, state=st).reason
    st.apply_drink_upgrade("one_pair", levels=3)
    assert forecast.scoring_table(st, []) is None


def test_keep_three_for_only_reachable_straight_flush():
    hand = [Card(r, "star") for r in (2, 4, 6, 8, 10)] + [
        Card(8, "rose"), Card(2, "moon"), Card(9, "feather"),
    ]
    unseen = [Card(3, "star"), Card(5, "star")] + [Card(r, "moon") for r in (3, 5, 7, 9, 11, 12, 14)]
    st = TableState(target_score=1100, plays_left=1, discards_left=1, deck_remaining=len(unseen))
    rec = recommend_action(hand, DeckTracker(hand + unseen), st)
    assert rec.action == "discard" and rec.hand_name == "冲同花顺"
    assert rec.indices == (3, 4, 5, 6, 7)
    # 只剩 2 到 6 同花顺能达标，从 9 张里抽 5 张，必须同时补到星 3、星 5。
    assert rec.discard_draw_prob == pytest.approx(math.comb(7, 3) / math.comb(9, 5))
    first = recommend_action(hand, DeckTracker(hand + unseen), replace(st, plays_left=2, discards_left=0, target_score=1250))
    assert first.action == "play" and first.indices == (3, 4, 5, 6, 7)
    assert first.estimated_score == score_hand(first.cards, st).total_score


def test_hand_bonuses_and_counted_scoring_cards_match_rule_engine():
    effects = [
        InformantEffect("成对", "", required_hand="one_pair", add_cred=1),
        InformantEffect("顺子", "", required_hand="straight", mult_cred=1.5),
        InformantEffect("计分", "", trigger_scope="per_card", add_rumor=3),
        InformantEffect("概率", "", mult_cred=10, conditional_uncertain=True),
    ]
    st = TableState(target_score=1100, plays_left=2, discards_left=1,
                    informants=effects, score_scale_by_hand={"flush": 1.08})
    table = forecast.scoring_table(st, effects)
    assert table is not None
    for i, kind in enumerate(forecast._HANDS):
        cards = forecast._scoring_cards(i)
        result = score_hand(cards, st)
        assert result.hand_type == kind
        assert result.total_score == table[i, sum(card.chip_value for card in cards)]
    assert "推演" in recommend_action(HAND, state=st).reason
