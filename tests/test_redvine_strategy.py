"""只在离线牌桌上验证红藤秘弈决策。"""

import itertools
import random
from dataclasses import replace

import pytest

from svhp.activities.redvine.rules import (
    SUITS, Card, DeckTracker, InformantEffect, TableState, parse_informant_effect, score_hand, standard_deck,
)
from svhp.activities.redvine.runner import RedvineAdvisorSession
from svhp.activities.redvine.solver import _quick_eval_score, recommend_action


def test_last_play_tries_straight_flush_instead_of_losing_with_straight():
    hand = [Card(i, "star") for i in range(5, 9)] + [
        Card(9, "moon"), Card(13, "feather"), Card(2, "rose"), Card(12, "moon"),
    ]
    tracker = DeckTracker(hand + [Card(9, "star")])
    st = TableState(character_index=2, target_score=350, plays_left=1, discards_left=1)
    rec = recommend_action(hand, tracker, st)
    assert rec.action == "discard" and len(rec.indices) == 1 and rec.indices[0] >= 4
    assert rec.discard_draw_prob == 1 and rec.expected_after_discard == 1350
    assert "达标率 100%" in rec.summary_text()
    assert recommend_action(hand, tracker, replace(st, target_score=300)).win_now
    assert recommend_action(hand, tracker, replace(st, plays_left=2)).action == "play"


def test_four_of_a_kind_is_not_automatically_enough_for_last_play():
    hand = [Card(7, suit) for suit in SUITS] + [Card(10, "moon")]
    tracker = DeckTracker(hand + [Card(7, "star")])
    rec = recommend_action(hand, tracker, TableState(plays_left=1, target_score=950))
    assert rec.action == "discard" and rec.indices == (4,)
    assert rec.discard_draw_prob == 1 and rec.expected_after_discard == 1860


def test_both_ends_of_straight_and_limited_draws():
    hand = [Card(6, "star"), Card(7, "moon"), Card(8, "feather"), Card(9, "rose"), Card(12, "star")]
    unseen = [Card(5, "moon"), Card(10, "star"), Card(14, "rose"), Card(13, "feather")]
    st = TableState(target_score=300, plays_left=1, discards_left=1, deck_remaining=1)
    tracker = DeckTracker(hand + unseen)
    rec = recommend_action(hand, tracker, st)
    assert rec.action == "discard" and rec.indices == (4,)
    assert rec.discard_draw_prob == 0.5  # 补 5 或 10 都够分
    assert recommend_action(hand, tracker, replace(st, deck_remaining=0)).action == "play"
    assert recommend_action(hand, tracker, st, protected_discard_keys={c.key for c in hand}).action == "play"


def test_last_play_prioritizes_probability_over_large_outliers():
    hand = [Card(11, "star"), Card(13, "rose"), Card(5, "star"), Card(7, "rose"),
            Card(13, "star"), Card(14, "moon"), Card(12, "rose"), Card(5, "moon")]
    deck = [Card(6, "moon"), Card(4, "star"), Card(12, "moon"), Card(10, "star"),
            Card(10, "feather"), Card(3, "feather"), Card(9, "star")]
    st = TableState(plays_left=1, discards_left=1, target_score=150)
    rec = recommend_action(hand, DeckTracker(hand + deck), st)
    # 追同花均分约 494，但达标率只有 19/21。保留双 K 和 J、Q 有 32/35。
    assert rec.action == "discard" and rec.indices == (2, 3, 5, 7)
    assert rec.discard_draw_prob == pytest.approx(32 / 35)
    assert rec.expected_after_discard == pytest.approx(267.54285714)


def test_hold_score_and_protection_are_distinct():
    hand = [Card(14, "star"), Card(14, "moon"), Card(2, "feather", hold_mult=1.5)]
    st = TableState(plays_left=1, discards_left=0, target_score=155)
    rec = recommend_action(hand, state=st)
    assert rec.win_now and rec.estimated_score == rec.alternatives[0].breakdown.total_score == 156
    assert _quick_eval_score(hand, st, None) == 156
    hand[2] = replace(hand[2], hold_mult=1.0)
    rec = recommend_action(hand, state=st, hold_keys={hand[2].key})
    assert not rec.win_now and rec.estimated_score == 104


def test_stone_cannot_supply_rank_suit_parity_or_straight():
    stone = Card(2, "star", enhancement="stone")
    for cond in (dict(required_suit="star"), dict(required_ranks=(2,)), dict(parity="even")):
        assert not InformantEffect("测试", "", **cond).matches_card(stone)
    for hand, required in [
        ([stone, Card(2, "moon")], "one_pair"),
        ([stone] + [Card(i, "star") for i in range(3, 7)], "straight"),
        ([stone] + [Card(i, "star") for i in range(3, 7)], "flush"),
    ]:
        eff = InformantEffect("测试", "", required_hand=required, add_cred=4)
        assert score_hand(hand, informants=[eff]).informant_cred == 0


def test_scoring_groups_match_brute_force_with_bonuses_and_duplicates():
    rng = random.Random(6382)
    st = TableState(plays_left=1, discards_left=0)
    st.apply_drink_upgrade("one_pair", levels=4)
    st.informants = [InformantEffect("测试", "", add_cred=8, max_cards=3, required_suit="moon")]
    for _ in range(16):
        hand = rng.choices(standard_deck(), k=7) + [Card(2, "star", enhancement="stone")]
        hand[1] = replace(hand[1], bonus_chips=35, mult_factor=1.5)
        hand[3] = replace(hand[3], hold_mult=1.5)
        exact = max(
            score_hand([hand[i] for i in ids], st, held_multiplier=1.0 if 3 in ids else 1.5).total_score
            for n in range(1, 6) for ids in itertools.combinations(range(8), n)
        )
        assert _quick_eval_score(hand, st, None) == exact
        assert recommend_action(hand, state=st).estimated_score == exact


def test_advisor_and_solver_respect_character_deck():
    assert RedvineAdvisorSession(character_index=3)._tracker.remaining_count == 40
    assert RedvineAdvisorSession(character_index=6)._tracker.suit_counts()["star"] == 0
    hand = [Card(i, "moon") for i in (3, 5, 8, 11)] + [Card(i, "feather") for i in (4, 7, 9, 13)]
    st = TableState(plays_left=1, character_index=6, target_score=580)
    rec = recommend_action(hand, state=st)
    assert rec == recommend_action(hand, DeckTracker(character_index=6), st)
    assert rec.action == "discard" and 0 <= rec.discard_draw_prob <= 1


def test_two_plays_can_finish_without_a_draw_or_discard():
    hand = [Card(14, "star"), Card(14, "rose"), Card(12, "star"), Card(12, "moon"), Card(5, "rose")]
    st = TableState(plays_left=2, discards_left=2, target_score=200)
    first = recommend_action(hand, state=st)
    assert first.action == "play" and first.hand_type == "one_pair"
    rest = [c for i, c in enumerate(hand) if i not in first.indices]
    second = recommend_action(rest, state=replace(st, plays_left=1, my_score=first.estimated_score))
    assert second.win_now and second.estimated_score + first.estimated_score == 204


@pytest.mark.parametrize("goal", [300, 500])
def test_three_plays_keep_two_upgraded_pairs_instead_of_drawing_a_flush(goal):
    hand = [Card(14, "star"), Card(14, "moon"), Card(13, "star"), Card(13, "feather"),
            Card(9, "star"), Card(8, "star"), Card(7, "rose"), Card(6, "moon")]
    st = TableState(character_index=2, plays_left=3, discards_left=3, target_score=goal)
    st.apply_drink_upgrade("one_pair")
    first = recommend_action(hand, state=st)
    assert first.action == "play" and first.indices == (0, 1)
    assert first.estimated_score == 268
    second = recommend_action(hand[2:], state=replace(st, plays_left=2, my_score=268))
    assert second.win_now and second.estimated_score == 260


def test_three_separate_pairs_are_enough_for_afu_without_refill():
    hand = [Card(14, "star"), Card(14, "feather"), Card(13, "star"), Card(13, "moon"),
            Card(12, "star"), Card(12, "rose"), Card(8, "star"), Card(3, "feather")]
    st = TableState(character_index=2, plays_left=3, discards_left=3, target_score=300)
    # 打两对只有 164 分，拆成三次成对则有 104 + 100 + 100 分。
    for score in (104, 100, 100):
        rec = recommend_action(hand, state=st)
        assert rec.action == "play" and rec.hand_type == "one_pair" and rec.estimated_score == score
        hand = [c for i, c in enumerate(hand) if i not in rec.indices]
        st = replace(st, plays_left=st.plays_left - 1, my_score=st.my_score + score)
    assert st.my_score == 304


def test_known_finish_counts_held_bonus_only_while_card_is_kept():
    hand = [Card(14, "star", hold_mult=2), Card(14, "rose"), Card(13, "moon")]
    st = TableState(character_index=2, plays_left=3, discards_left=2, target_score=140)
    # K 先拿 40 再打 AA 共 144；如果 AA 先出，K 就只有 20 分。
    first = recommend_action(hand, state=st)
    assert first.action == "play" and first.indices == (2,) and first.estimated_score == 40


def test_known_finish_delays_last_play_bonus_until_third_action():
    hand = [Card(14, "star"), Card(14, "moon"), Card(13, "rose"), Card(12, "feather")]
    last = InformantEffect("末手", "", mult_cred=3, condition="last_play")
    st = TableState(character_index=2, plays_left=3, discards_left=3, target_score=350, informants=[last])
    for score in (20, 20, 312):
        rec = recommend_action(hand, state=st)
        assert rec.action == "play" and rec.estimated_score == score
        hand = [c for i, c in enumerate(hand) if i not in rec.indices]
        st = replace(st, plays_left=st.plays_left - 1, my_score=st.my_score + score)


@pytest.mark.parametrize("cid", [1, 3, 4, 5, 6])
def test_four_pairs_reach_300_without_chasing_a_flush(cid):
    hand = [Card(n, suit) for n in (6, 4, 3, 2) for suit in ("moon", "feather")]
    if cid == 5:
        hand += [Card(10, "star"), Card(13, "rose")]
    if cid == 6:
        # 两张同名牌占两个槽位，每个槽位只能算一次。
        hand = [Card(n, "moon" if n > 3 else "feather") for n in (6, 4, 3, 2) for _ in range(2)]
    st = TableState(character_index=cid, plays_left=4, discards_left=3, target_score=300)
    for expected in (84, 76, 72, 68):
        rec = recommend_action(hand, state=st)
        assert rec.action == "play" and rec.hand_type == "one_pair" and rec.estimated_score == expected
        hand = [c for i, c in enumerate(hand) if i not in rec.indices]
        st = replace(st, plays_left=st.plays_left - 1, my_score=st.my_score + expected)
    assert st.my_score == 300


@pytest.mark.parametrize("cid,plays", [(1, 4), (2, 4), (4, 4), (6, 4), (5, 5)])
def test_keep_straight_for_actual_last_play(cid, plays):
    hand = [Card(n, suit) for n, suit in zip(
        (14, 13, 12, 11, 10, 4, 3, 2),
        ("moon", "feather", "moon", "feather", "moon", "feather", "feather", "moon"),
    )]
    if cid == 5:
        hand += [Card(7, "star"), Card(5, "rose")]
    # 末手单独打顺子只有 1092。保留到最后，加上之前的单牌才够 1100。
    st = TableState(character_index=cid, plays_left=plays, target_score=1100, informants=[
        InformantEffect("末手", "", mult_cred=3, condition="last_play"),
    ])
    for _ in range(plays - 1):
        rec = recommend_action(hand, state=st)
        assert rec.action == "play" and all(i >= 5 for i in rec.indices)
        hand = [c for i, c in enumerate(hand) if i not in rec.indices]
        st = replace(st, plays_left=st.plays_left - 1, my_score=st.my_score + rec.estimated_score)
    final = recommend_action(hand, state=st)
    assert final.win_now and final.hand_type == "straight" and final.estimated_score == 1092


@pytest.mark.parametrize("cid", range(1, 7))
def test_trigger_zero_discard_bonus_without_breaking_made_flush(cid):
    hand = [Card(n, "moon") for n in (14, 10, 8, 6, 2)] + [Card(n, "feather") for n in (8, 4, 3)]
    if cid == 5:
        hand.extend([Card(7, "rose"), Card(5, "feather")])
    bonus = parse_informant_effect("背水", "剩余弃牌次数为0时，×3可信度")
    st = TableState(character_index=cid, plays_left=3 if cid == 2 else 4, discards_left=1,
                    target_score=1100, informants=[bonus])
    # 保住 522 分的同花，只弃一张杂牌，既不用猜补牌也不浪费出牌次数。
    rec = recommend_action(hand, state=st)
    assert rec.action == "discard" and rec.indices == (7,) and not rec.win_now
    assert rec.estimated_score == 1566
    following = recommend_action(hand[:7] + hand[8:], state=replace(st, discards_left=0))
    assert following.win_now and following.estimated_score == 1566
    assert recommend_action(hand, state=replace(st, target_score=510)).win_now
    keep = {c.key for c in hand[5:]}
    assert recommend_action(hand, state=st, protected_discard_keys=keep).action == "play"


def test_display_upgraded_straight_when_flush_score_is_too_low():
    hand = [Card(n, "moon") for n in (6, 7, 8, 9)] + [Card(n, "feather") for n in (2, 3, 4, 14)]
    st = TableState(character_index=1, plays_left=1, discards_left=1, target_score=700)
    st.apply_drink_upgrade("straight")
    rec = recommend_action(hand, state=st)
    assert rec.action == "discard" and rec.indices == (4, 5, 6, 7)
    assert "顺子" in rec.hand_name and rec.hand_name != "冲同花"


def test_save_two_pair_for_known_full_house_when_out_of_discards():
    hand = [Card(13, "rose"), Card(12, "feather"), Card(10, "rose"), Card(10, "moon"),
            Card(9, "rose"), Card(9, "moon"), Card(5, "moon"), Card(3, "feather")]
    draw = Card(10, "star")
    tracker = DeckTracker(hand + [draw])
    st = TableState(my_score=570, target_score=900, plays_left=2, discards_left=0, deck_remaining=1)
    first = recommend_action(hand, tracker, st)
    assert first.action == "play" and set(first.indices).isdisjoint({2, 3, 4, 5})
    rest = [c for i, c in enumerate(hand) if i not in first.indices] + [draw]
    second = recommend_action(rest, tracker, replace(st, plays_left=1, my_score=570 + first.estimated_score))
    assert second.win_now and second.hand_type == "full_house"
    # 最后一手不能牺牲眼前得分去换牌。
    last = recommend_action(hand, state=replace(st, plays_left=1))
    assert last.hand_type == "two_pair" and last.estimated_score == 156


def test_extra_cards_do_not_break_count_limited_bonus():
    hand = [Card(14, "star"), Card(14, "rose"), Card(9, "moon"), Card(4, "feather"), Card(2, "rose")]
    st = TableState(plays_left=2, discards_left=0, target_score=5000)
    st.informants = [InformantEffect("测试", "", add_cred=30, max_cards=2)]
    rec = recommend_action(hand, state=st)
    assert rec.action == "play" and rec.indices == (0, 1)
    assert rec.estimated_score == score_hand(hand[:2], st).total_score
