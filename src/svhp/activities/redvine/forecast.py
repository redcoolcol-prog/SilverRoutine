"""红藤多步抽样。每个候选使用相同的随机牌序，后续策略只能访问已经发到手里的牌与余库集合。"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import replace
from functools import cache, lru_cache

import numpy as np

from svhp.activities.redvine.rules import (
    SUITS, Card, InformantEffect, TableState, rank_chips, score_hand, straight_windows, suit_group,
)

# 4 组 13 位。普通牌组每组对应一种花色，双花色牌组每两组对应同一花色的两个实体副本。
_MASK = (1 << 13) - 1
_ALL = sum(1 << i for i in range(0, 52, 13))
_HANDS = ("high_card", "one_pair", "two_pair", "three_of_a_kind", "straight",
          "flush", "full_house", "four_of_a_kind", "straight_flush")
# 每类使用一组标准计分牌，由规则模块判断「包含」条件。这里不允许单牌点数或花色限制。
_EXAMPLES = (
    (2,), (2, 2), (2, 2, 3, 3), (2, 2, 2), (2, 3, 4, 5, 6),
    (2, 3, 4, 5, 8), (2, 2, 2, 3, 3), (2, 2, 2, 2), (2, 3, 4, 5, 6),
)


@cache
def _scoring_cards(i: int) -> tuple[Card, ...]:
    suited = _HANDS[i] in ("flush", "straight_flush")
    return tuple(Card(rank, SUITS[0 if suited else j % 4]) for j, rank in enumerate(_EXAMPLES[i]))


def _bit(c: Card) -> int:
    return 1 << (13 * SUITS.index(c.suit) + c.rank - 2)


def _deal_bits(cards: Sequence[Card], remaining: Sequence[Card], double: bool, merge: bool = False):
    """重复牌按实际在手机会独立编码，不访问未发牌的先后次序。"""
    if not double:
        return [_bit(c) for c in cards], np.array(sorted(_bit(c) for c in remaining), dtype=np.int64)
    used = set()
    bits = []
    for c in (*cards, *remaining):
        suit = suit_group(c.suit, merge)
        offset = 0 if suit == "moon" else 26
        bit = 1 << (offset + c.rank - 2)
        if bit in used:
            bit <<= 13
        if bit in used or suit not in ("moon", "feather"):
            raise ValueError("双花色牌库的副本数或花色不符合规则")
        used.add(bit)
        bits.append(bit)
    return bits[:len(cards)], np.array(sorted(bits[len(cards):]), dtype=np.int64)


@cache
def _run_masks(skip: bool):
    return [sum(1 << (r - 2) for r in ranks) for ranks in straight_windows(5, skip)]


@cache
def _tables(skip: bool = False):
    """单花色查表，保留点数最高的五张，同时单独寻找同花顺。"""
    ranks = np.arange(8192, dtype=np.int64)
    high = np.zeros_like(ranks)
    top5 = np.zeros_like(ranks)
    chips = np.zeros_like(ranks)
    straight = np.zeros_like(ranks)
    for i in range(13):
        high[ranks >= 1 << i] = 1 << i
        if i <= 8:
            run = 31 << i
            straight[(ranks & run) == run] = run
    wheel = 4096 + 15
    rest = ranks
    values = np.zeros_like(ranks)
    for i in range(13):
        values[1 << i] = rank_chips(i + 2)
    for _ in range(5):
        pick = high[rest]
        top5 |= pick
        chips += values[pick]
        rest = rest ^ pick
    # A2345 的点数和为 25，超过 23456 的 20，不能只按最大连续点数选顺子。
    straight[(chips[straight] < chips[wheel]) & ((ranks & wheel) == wheel)] = wheel
    if skip:
        for run in sorted(_run_masks(True), key=lambda mask: chips[mask]):
            straight[(ranks & run) == run] = run
    return high, chips, top5, straight


def _split(hand):
    a = hand & _MASK
    b = (hand >> 13) & _MASK
    c = (hand >> 26) & _MASK
    d = hand >> 39
    ab, cd = a & b, c & d
    left, right = a | b, c | d
    return (a, b, c, d), left | right, ab | cd | (left & right), (ab & right) | (cd & left), ab & cd


def scoring_table(state: TableState, effects: Sequence[InformantEffect]) -> np.ndarray | None:
    """按牌型、计分张数和点数之和预先算分。依赖具体单牌或出牌张数时回退。"""
    # 双花色底牌的一手同花也可能包含对子，同花的牌型和点数和不足以唯一确定此加成。
    double = state.character_index == 6 or any(e.hand_rule == "merge_suits" for e in effects)
    if double and any(e.required_hand in ("one_pair", "two_pair") for e in effects):
        return None
    padded = any(e.hand_rule == "all_scored" for e in effects)
    if padded and any(e.trigger_scope != "hand" or e.condition in ("two_scoring", "five_scoring") for e in effects):
        return None
    if any(e.required_suit or e.required_ranks or e.face_only or e.parity or e.max_cards is not None
           or e.trigger_scope not in ("hand", "per_card") or e.hand_rule not in ("", "merge_suits", "skip_rank", "all_scored")
           or e.condition in ("per_unused", "two_unused", "different_ranks", "straight_suit") for e in effects):
        return None
    table = np.zeros((len(_HANDS), 56), dtype=np.int64)
    for i, kind in enumerate(_HANDS):
        if effects:
            result = score_hand(_scoring_cards(i), state, informants=effects)
            rumor = result.total_rumor - result.card_rumor
            cred = result.total_cred
        else:
            rumor, cred = state.hand_base(kind)
        scale = state.score_scale_by_hand.get(kind, state.global_score_scale)
        if not 0.05 <= scale <= 25:
            scale = 1.0
        raw = np.maximum(0, rumor + np.arange(1, 56)) * max(1.0, cred) * scale
        table[i, 1:] = np.where(raw > 0, np.maximum(1, np.rint(raw)), 0)
    # 推演可把杂牌与计分牌一起出。若升级后少出几张反而可能得分更高，交回通用求解器。
    if not (
        table[0, 11] < min(table[1, 4], table[4, 20], table[5, 20])
        and all(table[1, i] < table[2, i + 4] for i in range(4, 23, 2))
        and all(table[1, 2 * i] < table[3, 3 * i] for i in range(2, 12))
        and max(table[2, 42], table[3, 33]) < table[6, 12]
        and table[3, 33] < table[7, 8]
        and max(table[4, 51], table[5, 51]) < table[8, 20]
    ):
        return None
    if padded:
        # 辐射下加一张牌可能改变牌型。只有同点数和时新牌型也不吃亏，才可向高点垫牌剪枝。
        upgrades = [(0, 1), (0, 4), (0, 5), (1, 2), (1, 3), (2, 6), (3, 6), (3, 7), (4, 8), (5, 8)]
        if double:
            upgrades.extend(((1, 5), (2, 5)))
        if any(np.any(table[low, 1:] >= table[high, 1:]) for low, high in upgrades):
            return None
    return table


def turn_tables(state, effects):
    """行动阈值会改变手牌得分，事先为每个可能的剩余出弃次数建立对应表。"""
    if not any(e.condition in ("last_play", "two_discards", "no_discards", "per_discard") for e in effects):
        return ()
    tables = np.zeros((state.plays_left + 1, state.discards_left + 1, len(_HANDS), 56), dtype=np.int64)
    for p in range(1, state.plays_left + 1):
        for d in range(state.discards_left + 1):
            table = scoring_table(replace(state, plays_left=p, discards_left=d), effects)
            if table is None:
                return None
            tables[p, d] = table
    return tables


def padded_scores(pool, state, effects, flags):
    """垫牌有收益时，按实际张数和牌型制表，另计花色、点数和人物的逐张固定加成。"""
    if not flags.intersection(("all_scored", "two_unused", "per_unused")):
        return None
    if any(e.hand_rule not in ("", "all_scored", "merge_suits", "skip_rank", "all_faces")
           or e.condition in ("different_ranks", "straight_suit") for e in effects):
        return None
    if any(c.enhancement or c.bonus_chips or c.bonus_mult or c.hold_mult != 1 or c.mult_factor != 1 for c in pool):
        return None
    merge = "merge_suits" in flags
    double = state.character_index == 6 or merge
    if double and any(e.required_hand in ("one_pair", "two_pair") for e in effects):
        return None
    if not double and len({c.key for c in pool}) != len(pool):
        return None
    try:
        encoded = np.asarray(_deal_bits(pool, (), double, merge)[0], dtype=np.int64)
    except ValueError:
        return None
    # 每张牌的固定加成可以按实体槽位求和。有交错乘法时必须保留结算顺序，交回逐张计算。
    specific = []
    fixed = []
    for e in effects:
        if e.required_suit or e.required_ranks or e.parity or e.face_only:
            if (e.trigger_scope != "per_card" or e.conditional_uncertain or e.required_hand
                    or e.max_cards or e.condition or e.mult_cred != 1):
                return None
            mask = sum(int(bit) for c, bit in zip(pool, encoded)
                       if e.matches_card(c, merge_suits=merge, all_faces="all_faces" in flags))
            specific.append((mask, e.add_rumor, e.add_cred))
            e = replace(e, add_rumor=0, add_cred=0.0)
        fixed.append(e)
    if specific and any(e.trigger_scope == "per_card" and e.mult_cred != 1 for e in effects):
        return None
    table = np.zeros((6, 9, 56), dtype=np.int64)
    parts = np.zeros((6, 4, 9))
    high, chips, _, straight = _tables("skip_rank" in flags)
    for i, kind in enumerate(_HANDS):
        cards = _scoring_cards(i)
        for n in range(len(cards), 6):
            # 不同点数和花色的垫牌，确保只改变打出张数和参与张数。
            bd = score_hand(cards, state, informants=fixed)
            if bd.hand_type != kind:
                return None
            scale = state.score_scale_by_hand.get(kind, state.global_score_scale)
            if not 0.05 <= scale <= 25:
                scale = 1.0
            parts[n, :, i] = (bd.total_rumor - bd.card_rumor, bd.total_cred, bd.mult_factor, scale)
            raw = (bd.total_rumor - bd.card_rumor + np.arange(56)) * bd.total_cred * scale
            table[n, i] = np.where(raw > 0, np.maximum(1, np.rint(raw)), 0)
            cards += (Card((6, 8, 10, 12, 14)[n - 1], SUITS[n % 4]),)

    def best_after(indices):
        cards = encoded[np.asarray(indices)]
        best = np.zeros(len(cards), dtype=np.int64)
        for n in range(1, min(cards.shape[1], 5) + 1):
            groups = np.bitwise_or.reduce(cards[:, _draw_indices(cards.shape[1], n)], axis=-1)
            suits, ranks, pairs, trips, quads = _split(groups)
            points = chips[ranks] + chips[pairs] + chips[trips] + chips[quads]
            kind = np.where(pairs != 0, 1, 0)
            two = np.bitwise_count(pairs) == 2
            kind = np.where(two, 2, kind)
            kind = np.where(trips != 0, 3, kind)
            if n == 5:
                run = straight[ranks] != 0
                if double:
                    flush = ((groups >> 26) == 0) | ((groups & ((1 << 26) - 1)) == 0)
                else:
                    flush = np.logical_or.reduce([np.bitwise_count(suit) == 5 for suit in suits])
                kind = np.where(run, 4, kind)
                kind = np.where(flush, 5, kind)
                kind = np.where(run & flush, 8, kind)
                kind = np.where(two & (trips != 0), 6, kind)
            kind = np.where(quads != 0, 7, kind)
            if "all_scored" not in flags:
                points = np.where(kind == 0, chips[high[ranks]], points)
                points = np.where((kind == 1) | (kind == 2), chips[pairs] * 2, points)
                points = np.where(kind == 3, chips[trips] * 3, points)
                points = np.where(kind == 7, chips[quads] * 4, points)
            if specific:
                selected = groups
                if "all_scored" not in flags:
                    used = np.where(kind == 0, high[ranks], ranks)
                    used = np.where((kind == 1) | (kind == 2), pairs, used)
                    used = np.where(kind == 3, trips, used)
                    used = np.where(kind == 7, quads, used)
                    selected = groups & (used * _ALL)
                rumor, cred, mult, scale = parts[n, 0:4][:, kind]
                rumor += points
                for mask, plus, add in specific:
                    count = np.bitwise_count(selected & mask).astype(np.int64)
                    rumor += count * plus
                    cred += count * add * mult
                raw = rumor * cred * scale
                scores = np.where(raw > 0, np.maximum(1, np.rint(raw)), 0).astype(np.int64)
            else:
                scores = table[n, kind, points]
            best = np.maximum(best, scores.max(axis=1))
        return best.tolist()

    return best_after


def _flush_groups(hand, suits, double: bool, large: bool, skip: bool = False):
    """同一手可能有两种五张同花，分别比较，不能把两组牌相加。"""
    high, chips, top5, straight = _tables(skip)
    flush = sf = np.zeros_like(hand)
    if not double and not large:
        for shift, group in zip((0, 13, 26, 39), suits):
            flush = flush | (np.where(np.bitwise_count(group) >= 5, top5[group], 0) << shift)
            sf = sf | (straight[group] << shift)

        def points(mask):
            return chips[(mask | (mask >> 13) | (mask >> 26) | (mask >> 39)) & _MASK]

        return points(flush), flush, points(sf), sf

    value = sf_value = np.zeros_like(hand)
    for i in ((0, 2) if double else (0, 1, 2, 3)):
        a = suits[i]
        if double:
            b = suits[i + 1]
            run = straight[a | b]
            suited_run = (run & a) | ((run & ~a) << 13)
            # 两个同点副本对同花都计分，对同花顺只选其一。
            total = np.zeros_like(hand)
            full = np.bitwise_count(a) + np.bitwise_count(b) >= 5
            for _ in range(5):
                top = high[a | b]
                total += chips[top]
                b = b ^ (top & ~a)
                a = a & ~top
            chosen = (suits[i] ^ a) | ((suits[i + 1] ^ b) << 13)
            total = np.where(full, total, 0)
        else:
            run = suited_run = straight[a]
            chosen = top5[a]
            total = np.where(np.bitwise_count(a) >= 5, chips[chosen], 0)
        flush = np.where(total > value, chosen << (13 * i), flush)
        sf = np.where(chips[run] > sf_value, suited_run << (13 * i), sf)
        value, sf_value = np.maximum(value, total), np.maximum(sf_value, chips[run])
    return value, flush, sf_value, sf


def _with_kickers(hand, core, count, base):
    """逐个取最高点的其余实体牌，不能把同点副本压成一张，也不能超出五张。"""
    high, chips, _, _ = _tables()
    present = (np.bitwise_count(core) == count) & (base > 0)
    take = core
    for _ in range(5 - count):
        rest = hand ^ take
        rank = high[(rest | (rest >> 13) | (rest >> 26) | (rest >> 39)) & _MASK]
        copies = (rank * _ALL) & rest
        take = take | (copies & -copies)
        base = base + chips[rank]
    return np.where(present, base, 0), take


def _best(hand, table, double=False, large=None, timing=None, skip=False, padded=False):
    """并行计算各手牌的最佳得分和计分牌集合。"""
    high, chips, _, straight = _tables(skip)
    suits, ranks, pairs, trips, quads = _split(hand)
    t = high[trips]
    p = high[pairs]
    two = p | high[pairs ^ p]
    house = high[pairs ^ t]
    run = straight[ranks]
    if large is None:
        large = bool((np.bitwise_count(hand) >= 10).any())
    flush_chips, flush, sf_chips, sf = _flush_groups(hand, suits, double, large, skip)

    def scores(i, base):
        if timing is None:
            return table[i, base]
        tables, plays, discards = timing
        return tables[plays, discards, i, base]

    chosen = high[ranks] * _ALL & hand
    first = chips[high[ranks]]
    if padded:
        first, chosen = _with_kickers(hand, chosen, 1, first)
    best = scores(0, first)
    for i, base, pick in (
        (1, 2 * chips[p], p * _ALL & hand),
        (2, np.where(two != p, 2 * chips[two], 0), two * _ALL & hand),
        (3, 3 * chips[t], t * _ALL & hand),
        (4, chips[run], run * _ALL & hand),
        (5, flush_chips, flush),
        (6, np.where((t != 0) & (house != 0), 3 * chips[t] + 2 * chips[house], 0), (t | house) * _ALL & hand),
        (7, 4 * chips[high[quads]], high[quads] * _ALL & hand),
        (8, sf_chips, sf),
    ):
        if padded and i in (1, 2, 3, 7):
            base, pick = _with_kickers(hand, pick, {1: 2, 2: 4, 3: 3, 7: 4}[i], base)
        score = scores(i, base)
        chosen = np.where(score > best, pick, chosen)
        best = np.maximum(best, score)
    return best, chosen, suits, pairs, trips


def _take(hand, wanted):
    """从 wanted 所列的每个点数中各取一张。"""
    out = np.zeros_like(hand)
    for shift in (0, 13, 26, 39):
        part = (hand >> shift) & wanted
        out |= part << shift
        wanted = wanted ^ part
    return out


@cache
def _probability_tables():
    """三同花补两张、四同花补一张、同点成牌的无放回概率。"""
    one = np.zeros((53, 27, 6))
    two = np.zeros_like(one)
    for n in range(1, 53):
        for count in range(1, min(26, n) + 1):
            p0, p1 = 1.0, 0.0
            for draw in range(5):
                if draw >= n:
                    one[n, count, draw + 1] = 1.0
                    two[n, count, draw + 1] = float(count >= 2)
                    continue
                p1 = (p1 * (n - count + 1 - draw) + p0 * count) / (n - draw)
                p0 *= (n - count - draw) / (n - draw)
                one[n, count, draw + 1] = 1.0 - p0
                two[n, count, draw + 1] = 1.0 - p0 - p1
    return one, two


@cache
def _straight_draws(skip: bool = False):
    """每个四张顺子骨架的所有补点，以及不同点数组合中最有价值的骨架。"""
    ranks = np.arange(8192, dtype=np.int64)
    outs = np.zeros_like(ranks)
    draws = np.zeros_like(ranks)
    priority = np.zeros_like(ranks)
    runs = _run_masks(True) if skip else [31 << i for i in range(9)] + [4096 + 15]
    for run in runs:
        core = ranks & run
        valid = (core == ranks) & (np.bitwise_count(core) == 4)
        outs[valid] |= run ^ ranks[valid]
    for run in runs:
        core = ranks & run
        value = np.bitwise_count(outs[core]).astype(int) * (30 + _tables()[1][core])
        draws = np.where(value > priority, core, draws)
        priority = np.maximum(priority, value)
    return outs, draws


def _draw_core(hand, deck, suits, pairs, trips, table, double=False, hand_size=8, skip=False):
    """比较保留同花、三条和两对的收益。只统计尚未出现的牌。"""
    high, chips, _, _ = _tables()
    one, two = _probability_tables()
    outs, draws = _straight_draws(skip)
    n = np.bitwise_count(deck)
    priority = np.zeros(len(hand))
    keep = np.zeros_like(hand)
    width = 26 if double else 13
    k3 = min(5, hand_size - 3)
    k4 = min(5, hand_size - 4)
    for shift in range(0, 52, width):
        unseen = (deck >> shift) & ((1 << width) - 1)
        suit = (hand >> shift) & ((1 << width) - 1) if double else suits[shift // 13]
        if double:
            low, upper = suit & _MASK, suit >> 13
            usable = np.where(low & upper, 0, low | upper)
            sf_outs = outs[usable] * (1 + (1 << 13))
            points = chips[low] + chips[upper]
        else:
            sf_outs = outs[suit]
            points = chips[suit]
        left = np.bitwise_count(unseen)
        held = np.bitwise_count(suit).astype(np.int64)
        chance = np.where(held == 3, two[n, left, k3], one[n, left, k4])
        # 同花、葫芦、顺子的收益基于基础牌组的典型分数，随升级后的计分表缩放。
        value = chance * (np.where(held == 3, 305, 380) + 6 * (points - 7 * held))
        value *= table[5, 35] / 510
        sf_chance = one[n, np.bitwise_count(sf_outs & unseen), k4]
        value += sf_chance * max(0, table[8, 35] - table[5, 35] - 80)
        take = (held >= 3) & (held <= 4) & (value > priority)
        keep = np.where(take, suit << shift, keep)
        priority = np.where(take, value, priority)
    main = high[pairs]
    pair_ranks = main | high[pairs ^ main]
    group = hand & (pair_ranks * _ALL)
    left = np.bitwise_count(deck & (pair_ranks * _ALL))
    value = (18 + 410 * one[n, left, k4] + (chips[pair_ranks] - 14) * 6) * (table[6, 35] / 570)
    take = (np.bitwise_count(group) == 4) & (value > priority)
    keep = np.where(take, group, keep)
    priority = np.where(take, value, priority)
    core = draws[suits[0] | suits[1] | suits[2] | suits[3]]
    left = np.bitwise_count(deck & (outs[core] * _ALL))
    value = one[n, left, k4] * (150 + 4 * (chips[core] - 27)) * (table[4, 35] / 300)
    keep = np.where(value > priority, _take(hand, core), keep)
    priority = np.maximum(priority, value)
    triple = high[trips]
    left = np.bitwise_count(deck & (triple * _ALL))
    value = (175 + (chips[triple] - 7) * 10) * (table[6, 35] / 570) + 370 * one[n, left, k3] * (table[7, 28] / 864)
    take = (triple != 0) & (value > priority)
    return np.where(take, (triple * _ALL) & hand, keep), np.where(take, value, priority)


def _trim(mask, n):
    """从掩码中取至多 n 张，优先移走低点牌。"""
    high = _tables()[0]
    rank = (mask | (mask >> 13) | (mask >> 26) | (mask >> 39)) & _MASK
    for _ in range(12):
        extra = np.bitwise_count(mask) > n
        if not extra.any():
            break
        top = (high[rank] * _ALL) & mask
        mask = mask ^ np.where(extra, top & -top, 0)
        rank = (mask | (mask >> 13) | (mask >> 26) | (mask >> 39)) & _MASK
    return mask


def _normalize_pick(pick):
    """多张同点可用时，把顺子、葫芦或两对中的多余副本留在手里。"""
    bad = np.bitwise_count(pick) > 5
    if not bad.any():
        return pick
    h = pick[bad]
    _, ranks, _, trips, _ = _split(h)
    a = _tables()[0][trips]
    triple = h & (a * _ALL)
    rest = h ^ triple
    # 葫芦升级后有可能超过四条，必须严格取三张和两张。
    triple ^= np.where(np.bitwise_count(triple) > 3, triple & -triple, 0)
    for _ in range(2):
        rest ^= np.where(np.bitwise_count(rest) > 2, rest & -rest, 0)
    group = triple | rest
    pick[bad] = np.where(np.bitwise_count(ranks) == 2, group, _take(h, ranks))
    return pick


def _simulate(hand, deck, draws, rows, position, plays, discards, gap, table,
              double=False, hand_size=8, dynamic=(), skip=False, padded=False):
    """发牌位置和剩余次数按样本单独更新。"""
    turns = int((plays + discards).max())
    results = np.zeros(len(hand), dtype=float)
    for step in range(turns):
        active = (plays > 0) & (gap > 0)
        if not active.any():
            break
        timing = (dynamic, plays, discards) if len(dynamic) else None
        best, pick, suits, pairs, trips = _best(hand, table, double, hand_size >= 10, timing, skip, padded)
        if step == 0:
            immediate = best.copy()
        if step == turns - 1:
            gap = np.where(active, gap - best, gap)
            break
        win = active & (best >= gap)
        gap = np.where(win, gap - best, gap)
        results += win * (turns - step - 1)
        active &= ~win
        if not active.any():
            break
        pick = _normalize_pick(pick)
        core, value = _draw_core(hand, deck, suits, pairs, trips, table, double, hand_size, skip)
        pad = _trim(hand ^ pick, 5 - np.bitwise_count(pick).astype(np.int64))
        swap = np.where(core != 0, hand ^ core, pick | pad)
        if hand_size > 8:
            swap = _trim(swap, 5)
        # 出牌越少，保留一次出牌的价值越高。高分成牌与斩杀例外。
        price = table[2, 34] + 40 * (discards - plays + 1)
        if len(dynamic):
            now = dynamic[plays, discards, 2, 34]
            after = dynamic[plays, np.maximum(0, discards - 1), 2, 34]
            price = now + 40 * (discards - plays + 1) - np.maximum(0, now - after) * plays
        price = np.where(discards > 0, price, 0)
        junk = _best(swap, table, double, False, timing, skip, padded)[0]
        strong = (best >= 1.6 * table[2, 35]) & (plays > 1)
        chase = ~strong & (np.maximum(junk, price) + value >= best)
        discard = (discards > 0) & ((plays == 1) | (chase & (junk < price)))
        removed = np.where(discard | chase, swap, pick | pad)
        # 劳伦的 40 张短牌库可能只够在最后一次补牌时再抽 1～4 张。
        if step == turns - 2 and draws.shape[1] - 1 < 5 * turns:
            count = draws.shape[1] - 1 - position
            removed = np.where(discard, _trim(removed, count), removed)
        played = active & ~discard
        gap = np.where(played, gap - np.where(chase, junk, best), gap)
        plays = plays - played
        discards = discards - (active & discard)
        removed = np.where(active & (plays > 0), removed, 0)
        end = np.minimum(draws.shape[1] - 1, position + np.bitwise_count(removed))
        added = draws[rows, end] ^ draws[rows, position]
        hand = hand ^ removed ^ added
        deck = deck ^ added
        position = end
    return gap, results, immediate


@lru_cache(maxsize=24)
def _draw_indices(n: int, k: int) -> np.ndarray:
    """只缓存余牌位置的组合，换局后不复用具体牌面。"""
    return np.asarray(list(itertools.combinations(range(n), k)), dtype=np.uint8)


def _last_draw(kept, deck, gap, table, rng, double=False, hand_size=8, skip=False, padded=False):
    """仅余一次补牌时，按达标概率筛选。能穷举的候选直接精算并保留结果。"""
    n = len(deck)
    size = hand_size - np.bitwise_count(kept)
    live = np.arange(len(kept))
    exact = np.zeros(len(kept), dtype=bool)
    rates = np.zeros(len(kept))
    means = np.zeros(len(kept))
    shortfall = np.zeros(len(kept))
    # 先筛掉明显不合适的选法。小牌库中后两轮通常能穷举入围候选的全部补牌。
    for budget, survivors in ((384, 20), (2048, 4), (24576, 1)):
        order = None
        for k in range(1, 6):
            choices = live[(size[live] == k) & ~exact[live]]
            if not len(choices):
                continue
            if math.comb(n, k) <= budget:
                drawn = np.bitwise_or.reduce(deck[_draw_indices(n, k)], axis=1)
                exact[choices] = True
            else:
                if order is None:
                    order = rng.random((budget, n)).argsort(axis=1)
                drawn = np.bitwise_or.reduce(deck[order[:, :k]], axis=1)
            hands = kept[choices, None] | drawn
            points = _best(hands.ravel(), table, double, hand_size >= 10, skip=skip, padded=padded)[0].reshape(hands.shape)
            diff = gap[choices, None] - points
            rates[choices] = (diff <= 0).mean(axis=1)
            means[choices] = points.mean(axis=1)
            shortfall[choices] = np.maximum(0, diff).mean(axis=1)
        # 达标率相等时看平均缺口、当前得分和消耗张数。
        rank = np.lexsort((size[live], gap[live], shortfall[live], -rates[live]))
        live = live[rank[:survivors]]
        if exact[live].all():
            break
    i = int(live[0])
    return i, float(rates[i]), float(means[i])


def forecast(
    cards: Sequence[Card], remaining: Sequence[Card], state: TableState, table: np.ndarray,
    actions: Sequence[tuple[tuple[int, ...], bool, int]],
    dynamic=(),
) -> tuple[int, float, float]:
    return _rollout(cards, remaining, state, table, actions, dynamic, spare_weight=0.01)


def forecast_economy(
    cards: Sequence[Card], remaining: Sequence[Card], state: TableState, table: np.ndarray,
    actions: Sequence[tuple[tuple[int, ...], bool, int]],
    dynamic=(),
) -> tuple[int, float, float]:
    """边沁的剩余出牌和弃牌都能兑现，胜率接近时选能更早收尾的路线。"""
    return _rollout(cards, remaining, state, table, actions, dynamic, spare_weight=0.08)


def _rollout(cards, remaining, state, table, actions, dynamic, *, spare_weight):
    """分阶段模拟，行动之间共用未见牌的随机排列，只对得分接近的候选追加样本。"""
    merge = any(e.hand_rule == "merge_suits" for e in state.informants)
    skip = any(e.hand_rule == "skip_rank" for e in state.informants)
    padded = any(e.hand_rule == "all_scored" for e in state.informants)
    double = state.character_index == 6 or merge
    hand_bits, rem_bits = _deal_bits(cards, remaining, double, merge)
    rng = np.random.default_rng(203161 + sum(hand_bits) + int(rem_bits.sum()) * 5)
    removed = np.array([sum(hand_bits[i] for i in g) for g, _, _ in actions])
    plays = np.array([state.plays_left - int(play) for _, play, _ in actions])
    discards = np.array([state.discards_left - int(not play) for _, play, _ in actions])
    gap = np.array([state.score_gap - score for _, _, score in actions])
    if state.plays_left + state.discards_left == 2:
        last = dynamic[1, 0] if len(dynamic) else table
        return _last_draw(sum(hand_bits) ^ removed, rem_bits, gap, last, rng, double, len(cards), skip, padded)
    # 估值器仅覆盖无增益、普通或去人物的八张牌局面。特殊牌、升级和变更次数时沿用逐手推演。
    use_value = (
        len(cards) == 8 and not double and not state.informants and not len(dynamic)
        and state.plays_left <= 4 and state.discards_left <= 4
        and len(remaining) >= 5 * (state.plays_left + state.discards_left - 1)
        and not state.hand_bonus_rumor and not state.hand_bonus_cred
        and all(scale == 1.0 for scale in state.score_scale_by_hand.values()) and state.global_score_scale == 1.0
        and all(level == 1 for level in state.hand_levels.values())
    )
    if use_value:
        from svhp.activities.redvine.value import estimate

    live = np.arange(len(actions))
    utility = np.zeros(len(actions))
    wins = np.zeros(len(actions))
    scores = np.zeros(len(actions))
    count = 0
    for samples in (256, 512, 1024):
        orders = rng.random((samples, len(remaining))).argsort(axis=1)
        deck = np.zeros((samples, len(remaining) + 1), dtype=np.int64)
        np.bitwise_or.accumulate(rem_bits[orders], axis=1, out=deck[:, 1:])
        # 同一条排列只生成一次。按各候选抽牌张数取对应前缀，后续每手只看已发的前缀。
        rows = np.tile(np.arange(samples), len(live))
        idx = np.repeat(live, samples)
        position = np.bitwise_count(removed[idx]).astype(np.int64)
        dealt = deck[rows, position]
        hand = sum(hand_bits) ^ removed[idx] ^ dealt
        left = int(rem_bits.sum()) ^ dealt
        count += samples
        if use_value:
            won, loss, first = estimate(hand, left, plays[idx], discards[idx], gap[idx], table)
            reward = won - 0.14 * loss / state.score_gap
            reward += (first >= gap[idx]) * spare_weight / 2
        if not use_value or count >= 768:
            # 入围动作同时参考完整推演，减少单靠拟合值选错留牌的情况。
            end, spare, played = _simulate(
                hand, left, deck, rows, position, plays[idx], discards[idx], gap[idx],
                table, double, len(cards), dynamic, skip, padded,
            )
            wins_sample = end <= 0
            simulated = wins_sample - 0.14 * np.maximum(end, 0) / state.score_gap
            simulated += spare_weight * spare / (state.plays_left + state.discards_left)
            if use_value:
                reward = 0.58 * reward + 0.42 * simulated
                won = 0.58 * won + 0.42 * wins_sample
            else:
                reward, won, first = simulated, wins_sample, played
        utility[live] += reward.reshape(len(live), samples).sum(axis=1)
        wins[live] += won.reshape(len(live), samples).sum(axis=1)
        scores[live] += first.reshape(len(live), samples).sum(axis=1)
        live = live[np.argsort(-utility[live], kind="stable")]
        winner = int(live[0])
        if wins[winner] == count or utility[winner] - utility[live[1]] > 1.5 * count**0.5:
            break
        live = live[:max(3, (len(live) + 3) // 4)]
    return winner, float(wins[winner] / count), float(scores[winner] / count)
