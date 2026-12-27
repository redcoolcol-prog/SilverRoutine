"""八张基础手牌补牌后的局面估值。仅输入手牌、无序余牌集合、剩余次数和分差。"""
from functools import cache

import numpy as np

from svhp.activities.redvine.forecast import (
    _ALL, _MASK, _best, _normalize_pick, _probability_tables, _split, _straight_draws, _tables,
)
from svhp.activities.redvine.value_params import PARAMETERS


@cache
def _helpers():
    by_rank = np.arange(8192, dtype=np.int64)
    _, chips, _, _ = _tables()
    total = np.zeros_like(by_rank)
    holes = np.zeros((3, 8192), dtype=np.int64)
    for i in range(13):
        total += (by_rank >> i & 1) * chips[1 << i]
    for mask in range(8192):
        if mask.bit_count() == 3:
            choices = [run ^ mask for run in (*[31 << i for i in range(9)], 4111) if run & mask == mask]
            holes[:len(choices), mask] = choices
    return total, holes


def features(hand, deck, plays, discards, gap, table):
    """将一批候选补牌结果转为固定顺序的 47 项局面特征，返回本手确定的最高分。"""
    high, chips, _, _ = _tables()
    total, holes = _helpers()
    outs, draws = _straight_draws()
    one, two = _probability_tables()
    best, pick, suits, pairs, trips = _best(hand, table, False, False)
    rest = hand ^ _normalize_pick(pick)
    _, after, afterpairs, atrip, _ = _split(rest)
    n = np.bitwise_count(deck).astype(np.int64)
    ds, rs, dp, dt, dq = _split(deck)
    r = suits[0] | suits[1] | suits[2] | suits[3]
    economy = total[rs] + total[dp] + total[dt] + total[dq]
    p = plays.astype(np.int64)
    d = discards.astype(np.int64)
    g = gap.astype(np.int64)
    left = g - best

    def count(bits):
        return np.bitwise_count(bits).astype(np.int64)

    # 表示剩余分差和打出本手后需要的平均分。
    data = [
        p, d, n, g, left, best, g / p, left / np.maximum(1, p - 1),
        (g - p * 280 - d * 180) / np.sqrt(p + d), (left - (p - 1) * 280 - d * 180) / np.sqrt(p + d),
        g < 330, g < 510, g < 590, g < 650, g < 960,
        left < 175, left < 320, left < 530, left < 632,
        count(pairs), count(trips), count(afterpairs), count(atrip), chips[after],
        economy / n, (count(dp) + 2 * count(dt) + 3 * count(dq)) / n,
        count(dp), count(dt), count(dq), count(deck & (_ALL * r)), total[r],
    ]
    # 各花色的留牌出路、补一张/补两张的概率和打出当前最强牌后的骨架。
    prob = np.zeros_like(g, dtype=float)
    value = prob.copy()
    second = prob.copy()
    sf = prob.copy()
    available = prob.copy()
    post = prob.copy()
    combo = prob.copy()
    for k, s in enumerate(suits):
        rem = ds[k]
        num = count(rem)
        nh = count(s)
        chance = np.select([nh >= 5, nh == 4, nh == 3], [1., one[n, num, 4], two[n, num, 5]])
        v = chance * (50 + chips[s] + np.maximum(5 - nh, 0) * total[rem] / np.maximum(num, 1))
        second = np.maximum(second, np.minimum(value, v))
        value = np.maximum(value, v)
        prob = np.maximum(prob, chance)
        available = np.maximum(available, num / n)
        straights = one[n, count(outs[s] & rem), 4]
        # 三张同花到同花顺还缺的两张是否齐全。
        for hole in holes:
            need = hole[s]
            straights += two[n, 2, 5] * ((need != 0) & (need & rem == need))
        sf = np.maximum(sf, straights)
        post = np.maximum(post, count((rest >> (13 * k)) & _MASK) * num / n)
        combo = np.maximum(combo, v * count(pairs & ~s))
    data.extend((prob, value, second, sf, post, combo, available))
    pair = high[pairs]
    two_pair = pair | high[pairs ^ pair]
    t = high[trips]
    run = draws[r]
    outs_s = count((outs[run] * _ALL) & deck)
    outs_p = count((pair * _ALL) & deck)
    outs_2p = count((two_pair * _ALL) & deck)
    outs_t = count((t * _ALL) & deck)
    data.extend((one[n, outs_s, 4], chips[run], one[n, outs_p, 5], one[n, outs_2p, 4],
                 one[n, outs_t, 5], chips[pair], chips[two_pair], chips[t], count(pairs & dp)))
    return np.column_stack(data).astype(np.float32), best


@cache
def _weights():
    dims = (47, 48, 32, 16, 2)
    mean, std, *raw = (np.asarray(v, dtype=np.float32) for v in PARAMETERS)
    layers = tuple(
        (raw[2 * i].reshape(before, after), raw[2 * i + 1])
        for i, (before, after) in enumerate(zip(dims, dims[1:]))
    )
    return mean, std, layers


def estimate(hand, deck, plays, discards, gap, table):
    """用离线拟合的胜率与分数缺口初筛。已经能赢的牌面以规则引擎的得分为准。"""
    x, best = features(hand, deck, plays, discards, gap, table)
    mean, std, layers = _weights()
    x = (x - mean) / std
    for i, (weight, bias) in enumerate(layers):
        x = x @ weight + bias
        if i + 1 < len(layers):
            x = np.maximum(x, 0)
    x = 1 / (1 + np.exp((-x).clip(-40, 40)))
    return np.where(best >= gap, 1, x[:, 0]), np.where(best >= gap, 0, x[:, 1] * gap), best
