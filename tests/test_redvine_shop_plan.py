"""只在离线牌桌上比较同预算的商店购买方案。"""

from copy import deepcopy
from itertools import permutations

from svhp.activities.redvine.rules import (
    SUITS, Card, ShopOffer, TableState, parse_drink_upgrade, parse_informant_effect, score_hand,
)
from svhp.activities.redvine.solver import recommend_shop


def _after_buy(order):
    state = TableState()
    for offer in order:
        if offer.kind == "informant":
            state.informants.append(parse_informant_effect(offer.name, offer.text))
        elif offer.kind == "drink":
            kind, rumor, cred = parse_drink_upgrade(offer.name, offer.text)
            state.apply_drink_upgrade(kind, add_rumor=rumor, add_cred=cred)
    return state


def test_drink_bundle_beats_single_upgrade_at_same_cost():
    flush = ShopOffer(0, "甲", "提升同族等级", 6, "drink")
    run = ShopOffer(1, "乙", "提升连环等级", 3, "drink")
    house = ShopOffer(2, "丙", "提升三二互证等级", 3, "drink")
    state = TableState(round_index=6, character_index=2, clues=6)
    before = deepcopy(state)
    for page in permutations([flush, run, house]):
        rec = recommend_shop(page, state.clues, state)
        assert rec.buy_order == (house, run)
        assert sum(o.price for o in rec.buy_order) == flush.price
        assert [s.offer for s in rec.scored_offers] == list(page)
    assert state == before
    # 比较各打一次同花、顺子、葫芦时的实际总分。
    hands = [
        [Card(r, "star") for r in (3, 5, 7, 9, 11)],
        [Card(5 + i, SUITS[i % 4]) for i in range(5)],
        [Card(7, s) for s in SUITS[:3]] + [Card(8, s) for s in SUITS[:2]],
    ]
    old = _after_buy([flush])
    new = _after_buy([house, run])
    assert sum(score_hand(h, old).total_score for h in hands) == 1773
    assert sum(score_hand(h, new).total_score for h in hands) == 2337


def test_new_multiplier_changes_matching_drink_on_same_page():
    multiplier = ShopOffer(0, "甲", "打出连环时×3可信度", 6, "informant")
    flush = ShopOffer(1, "乙", "提升同花等级", 4, "drink")
    run = ShopOffer(2, "丙", "提升连环等级", 4, "drink")
    state = TableState(round_index=6, character_index=2, clues=10)
    rec = recommend_shop([flush, multiplier, run], state.clues, state)
    assert rec.buy_order == (multiplier, run)
    assert not state.informants and state.informants_used == 0
    assert "契合知情者" in rec.scored_offers[2].reason
    hand = [Card(5 + i, SUITS[i % 4]) for i in range(5)]
    assert score_hand(hand, _after_buy([multiplier, flush])).total_score == 900
    assert score_hand(hand, _after_buy(rec.buy_order)).total_score == 2205


def test_compare_explicit_upgrades_and_skip_unavailable_items():
    weak = ShopOffer(0, "甲", "提升同花等级，+5传闻+1可信度", 4, "drink")
    strong = ShopOffer(1, "乙", "提升同花等级，+15传闻+3可信度", 4, "drink")
    sold = ShopOffer(2, "丙", "提升同花等级，+30传闻+6可信度", 2, "drink", sold_out=True)
    unknown_price = ShopOffer(3, "丁", "提升同花等级，+30传闻+6可信度", 0, "drink")
    rec = recommend_shop([weak, strong, sold, unknown_price], 4)
    assert rec.buy_order == (strong,)
    assert [s.recommended for s in rec.scored_offers] == [False, True, False, False]


def test_each_purchase_rechecks_interest_slots_and_remaining_clues():
    state = TableState(round_index=6, clues=29, informants_used=4, informants_cap=5)
    run = ShopOffer(0, "甲", "提升连环等级", 3, "drink")
    pair = ShopOffer(1, "乙", "提升成对等级", 2, "drink")
    rec = recommend_shop([run, pair], state.clues, state, keep_interest=True)
    assert rec.buy_order == (run,) and rec.expected_interest == 5
    core = ShopOffer(2, "丙", "打出同花时×3可信度", 8, "informant")
    other = ShopOffer(3, "丁", "打出同花时×2可信度", 5, "informant")
    rec = recommend_shop([core, other], state.clues, state)
    assert rec.buy_order == (core,)
    assert rec.expected_interest == 4
