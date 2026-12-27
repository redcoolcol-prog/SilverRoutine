"""「红藤秘弈」毫秒级算牌、弃牌期望决策与商店购买参谋。"""

from __future__ import annotations

import itertools
import math
import random
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache, lru_cache

from svhp.activities.redvine.rules import (
    HAND_FREQUENCY_WEIGHT,
    HAND_TYPE_NAMES_ZH,
    Card,
    DeckTracker,
    InformantEffect,
    ScoreBreakdown,
    ShopOffer,
    TableState,
    _HAND_KEYWORDS,
    classify_shop_offer_kind,
    deck_for_character,
    informant_order_priority,
    parse_informant_effect,
    rank_chips,
    rank_label,
    round_profile,
    score_hand,
    score_owned_informant,
    straight_windows,
    suit_group,
)

# 浮窗与状态栏推荐牌显示风格：牌序+花色点数 / 仅花色点数 / 仅简洁点数(Q A J) / 仅槽位牌序
ADVISOR_DISPLAY_MODES: tuple[str, ...] = ("both", "card", "rank", "slot")


@dataclass(frozen=True)
class PlayCandidate:
    """一组可打出的手牌候选及其得分估算。"""

    indices: tuple[int, ...]
    cards: tuple[Card, ...]
    breakdown: ScoreBreakdown

    @property
    def slots_1based(self) -> tuple[int, ...]:
        return tuple(i + 1 for i in self.indices)


@dataclass(frozen=True)
class ActionRecommendation:
    """单次手牌决策推荐输出。"""

    action: str  # "play" | "discard" | "wait"
    indices: tuple[int, ...]  # 0-indexed 待选牌槽位
    cards: tuple[Card, ...]
    hand_type: str
    hand_name: str
    estimated_score: int
    reason: str
    win_now: bool = False
    discard_draw_prob: float = 0.0
    expected_after_discard: float = 0.0
    alternatives: tuple[PlayCandidate, ...] = ()
    probability_label: str = "提升率"

    @property
    def discard_summary(self) -> str:
        return f"{self.hand_name} ({self.probability_label} {self.discard_draw_prob:.0%})"

    @property
    def slots(self) -> tuple[int, ...]:
        """1-indexed 槽位序号（自左向右），便于浮窗阅读。"""
        return tuple(i + 1 for i in self.indices)

    def format_targets(self, display_mode: str = "both") -> str:
        """按用户偏好格式化推荐出牌/弃牌目标（支持牌序、花色点数、简洁点数 Q A J 或组合）。"""
        slots_str = f"[{','.join(str(s) for s in self.slots)}]" if self.slots else ""
        cards_str = " ".join(c.label for c in self.cards)
        ranks_str = " ".join("混沌" if c.is_stone else rank_label(c.rank) for c in self.cards)
        mode = display_mode if display_mode in ADVISOR_DISPLAY_MODES else "both"
        if mode == "slot":
            return slots_str or cards_str
        if mode == "card":
            return cards_str or slots_str
        if mode == "rank":
            return ranks_str or slots_str
        # "both": 牌序 + 具体花色点数
        if slots_str and cards_str:
            return f"{slots_str} {cards_str}"
        return slots_str or cards_str

    def summary_text(self, display_mode: str = "both") -> str:
        target = self.format_targets(display_mode)
        if self.action == "play":
            tag = "斩杀出牌" if self.win_now else "推荐出牌"
            return f"{tag} {target} · {self.hand_name} 预计 {self.estimated_score} 分"
        if self.action == "discard":
            return f"推荐弃牌 {target} · {self.discard_summary}"
        return self.reason


@dataclass(frozen=True)
class ScoredOffer:
    """单个商店商品的性价比评估结果。"""

    offer: ShopOffer
    score: float
    value_per_clue: float
    reason: str
    recommended: bool


@dataclass(frozen=True)
class ShopRecommendation:
    """商店购买策略输出。"""

    buy_order: tuple[ShopOffer, ...]
    scored_offers: tuple[ScoredOffer, ...]
    keep_reserve: int
    expected_interest: int
    should_reroll: bool
    reason: str


def held_multiplier(hand: Sequence[Card], played: Sequence[int]) -> float:
    """只有明示倍率的留手牌参与计分，单纯保护的火漆也可能只奖励线索。"""
    return math.prod(c.hold_mult for i, c in enumerate(hand) if c.hold_mult > 1 and i not in played)


def _best_play_from_hand(
    hand: Sequence[Card],
    state: TableState,
    informants: Sequence[InformantEffect] | None = None,
    *,
    top_k: int = 3,
    hold_indices: set[int] | None = None,
    prefer_play_indices: set[int] | None = None,
) -> tuple[PlayCandidate | None, list[PlayCandidate]]:
    """比较手牌中所有可计分组合，结合留手倍率与火漆强化优先级返回前 K 名。"""
    n = len(hand)
    if n == 0:
        return None, []
    hold_set = hold_indices or set()
    pref_set = prefer_play_indices or set()
    top: list[tuple[tuple[int, int, int, int], PlayCandidate]] = []
    # 同花顺等会通过不同路径枚举到，去重后按槽位排序，确保同分时推荐稳定。
    flags = _flags(state, informants)
    groups = {tuple(sorted(g)) for g in _scoring_indices(hand, flags)}
    for idxs in sorted(groups):
        cards = tuple(hand[i] for i in idxs)
        bd = score_hand(cards, state, informants=informants, held_multiplier=held_multiplier(hand, idxs))
        pref_hit = sum(i in pref_set and hand[i] in bd.scoring_cards for i in idxs)
        key = (bd.total_score, pref_hit - len(hold_set.intersection(idxs)), -len(cards), sum(c.chip_value for c in cards))
        top.append((key, PlayCandidate(indices=idxs, cards=cards, breakdown=bd)))
    top.sort(key=lambda item: item[0], reverse=True)
    return top[0][1], [c for _, c in top[: max(1, int(top_k))]]


_STRAIGHTS = [tuple(range(i, i + 5)) for i in range(2, 11)] + [(14, 2, 3, 4, 5)]


def _flags(state: TableState, informants: Sequence[InformantEffect] | None) -> frozenset[str]:
    effects = state.informants if informants is None else informants
    return frozenset(x for e in effects for x in (e.hand_rule, e.condition) if x)


def _scoring_indices(cards: Sequence[Card], flags: frozenset[str] = frozenset()) -> Iterator[tuple[int, ...]]:
    """枚举能参与计分的牌组，跳过不加分的垫牌。下标区分同点同花的不同副本。"""
    if flags.intersection(("all_scored", "two_unused", "per_unused")):
        for n in range(1, min(5, len(cards)) + 1):
            yield from itertools.combinations(range(len(cards)), n)
        return
    minimum = 4 if "four_cards" in flags else 5
    ranks: dict[int, list[int]] = {}
    suits: dict[str, list[int]] = {}
    stones = []
    wild = []
    for i, c in enumerate(cards):
        if c.is_stone:
            stones.append(i)
        else:
            ranks.setdefault(c.rank, []).append(i)
            if c.enhancement == "wild":
                wild.append(i)
            else:
                suits.setdefault(suit_group(c.suit, "merge_suits" in flags), []).append(i)

    def regular_groups() -> Iterator[tuple[int, ...]]:
        pairs = []
        triples = []
        for group in ranks.values():
            for size in range(1, min(5, len(group)) + 1):
                for combo in itertools.combinations(group, size):
                    yield combo
                    if size == 2:
                        pairs.append(combo)
                    elif size == 3:
                        triples.append(combo)
        for a, b in itertools.chain(itertools.combinations(pairs, 2), itertools.product(triples, pairs)):
            if cards[a[0]].rank != cards[b[0]].rank:
                yield a + b
        for size in range(minimum, 6):
            for suited in suits.values() or ([],):
                yield from itertools.combinations(suited + wild, size)
            if len(ranks) >= size:
                for window in straight_windows(size, "skip_rank" in flags):
                    if all(rank in ranks for rank in window):
                        yield from itertools.product(*(ranks[rank] for rank in window))

    for group in regular_groups():
        group = tuple(sorted(group))
        yield group
        # 混沌可附加，但也可能导致超过知情者的张数上限。
        if stones:
            for size in range(1, min(5 - len(group), len(stones)) + 1):
                for extra in itertools.combinations(stones, size):
                    yield tuple(sorted(group + extra))
    for size in range(1, min(5, len(stones)) + 1):
        yield from itertools.combinations(stones, size)


def _quick_eval_score(
    cards: Sequence[Card], state: TableState, informants: Sequence[InformantEffect] | None,
) -> int:
    """用与出牌相同的规则比较各计分组合，包括非最高点的强化牌。"""
    return max((
        score_hand(tuple(cards[i] for i in group), state, informants=informants,
                   held_multiplier=held_multiplier(cards, group)).total_score
        for group in _scoring_indices(cards, _flags(state, informants))
    ), default=0)


def _discard_plans(
    hand: Sequence[Card], protected: set[int], limit: int, *, exhaustive: bool,
    flags: frozenset[str] = frozenset(),
) -> dict[tuple[int, ...], str]:
    """保留各花色、所有顺子窗口和同点组合。小型残局额外检查每一种合法弃法。"""
    available = sorted(
        (i for i in range(len(hand)) if i not in protected),
        key=lambda i: (hand[i].chip_value, hand[i].rank),
    )
    plans: dict[tuple[int, ...], str] = {}

    def keep(indices: Sequence[int], label: str) -> None:
        disc = tuple(sorted([i for i in available if i not in indices][:limit]))
        if disc:
            previous = plans.setdefault(disc, label)
            if previous == "冲同花" and label == "冲顺子":
                plans[disc] = "兼顾顺子与同花"

    by_rank: dict[int, list[int]] = {}
    by_suit: dict[str, list[int]] = {}
    wild = []
    minimum = 4 if "four_cards" in flags else 5
    windows = straight_windows(5, "skip_rank" in flags) if flags else _STRAIGHTS
    for i, c in enumerate(hand):
        if not c.is_stone:
            by_rank.setdefault(c.rank, []).append(i)
            if c.enhancement == "wild":
                wild.append(i)
            else:
                by_suit.setdefault(suit_group(c.suit, "merge_suits" in flags), []).append(i)
    for suited in by_suit.values():
        suited = suited + wild
        if len(suited) >= minimum - 2:
            keep(suited, "冲同花" if len(suited) < minimum else "保留同花")
            if len(suited) >= 5:
                for window in windows:
                    core = [i for i in suited if hand[i].rank in window]
                    if len({hand[i].rank for i in core}) == 4:
                        keep(core, "冲同花顺")
    pairs = [g for g in by_rank.values() if len(g) >= 2]
    for a, b in itertools.combinations(pairs, 2):
        keep(a + b, "冲三二互补")
    for group in pairs:
        keep(group, "冲四条/三二互补" if len(group) >= 3 else "冲三条/三二互补")
    # 同一骨架的两端补牌在实际发牌模拟中自然合并，每次抽牌只计一次。
    best_by_rank = {
        r: max(group, key=lambda i: (i in protected, hand[i].chip_value))
        for r, group in by_rank.items()
    }
    for window in windows:
        core = [best_by_rank[r] for r in window if r in best_by_rank]
        if len(core) >= 3:
            keep(core, "冲顺子" if len(core) < 5 else "保留顺子")
    keep(available[-2:], "换低牌")
    keep([], "换牌凑大牌")
    if exhaustive:
        for size in range(1, limit + 1):
            for disc in itertools.combinations(sorted(available), size):
                plans.setdefault(disc, "换牌追分")
    return plans


def _draw_outcomes(
    hand: Sequence[Card],
    remaining_deck: Sequence[Card],
    state: TableState,
    informants: Sequence[InformantEffect] | None,
    plans: Sequence[tuple[int, ...]],
    *,
    samples: int,
) -> Iterator[tuple[tuple[int, ...], list[int]]]:
    """计算每种出牌或弃牌方案在补牌后可打出的最高分，候选之间共用抽样与计分缓存。"""
    n, pop = len(hand), len(remaining_deck)
    limit = min(5, pop, state.deck_remaining, n)
    small = n + pop <= 16 and pop <= 8
    pool = (*hand, *remaining_deck)
    flags = _flags(state, informants)
    batch = None
    if not small and flags.intersection(("all_scored", "two_unused", "per_unused")) and n <= 10:
        from svhp.activities.redvine.forecast import padded_scores

        effects = state.informants if informants is None else informants
        batch = padded_scores(pool, state, effects, flags)
    # 小牌库一次算完所有计分组合。位掩码判断该组牌在换牌后是否仍然可用。
    def mask(indices: Sequence[int]) -> int:
        return sum(1 << i for i in indices)

    ranked = []
    if small and not any(c.hold_mult > 1 for c in pool):
        for group in _scoring_indices(pool, flags):
            bd = score_hand(tuple(pool[i] for i in group), state, informants=informants,
                            held_multiplier=held_multiplier(hand, group))
            ranked.append((bd.total_score, mask(group)))
        ranked.sort(reverse=True)

    @cache
    def score(group: tuple[int, ...], mult: float) -> int:
        return score_hand(tuple(pool[i] for i in group), state, informants=informants, held_multiplier=mult).total_score

    def after_draw(kept: tuple[int, ...], drawn: tuple[int, ...]) -> int:
        indices = kept + drawn
        if ranked:
            present = mask(indices)
            return next((s for s, need in ranked if present & need == need), 0)
        cards = tuple(pool[i] for i in indices)
        held = any(c.hold_mult > 1 for c in cards)
        return max((
            score(tuple(indices[i] for i in group), held_multiplier(cards, group) if held else 1.0)
            for group in _scoring_indices(cards, flags)
        ), default=0)

    # 同一局面固定样本。末手多采样，整批轮转让每张余牌在每个补牌位置出现相同次数。
    rng = random.Random(20261224 + pop * 17 + sum(c.rank for c in hand))
    deck = range(n, n + pop)
    sample_count = max(12, int(samples))
    draws: dict[int, list[tuple[int, ...]]] = {}
    permutations: list[tuple[int, ...]] = []
    for k in {min(len(group), limit) for group in plans}:
        if small or math.comb(pop, k) <= sample_count:
            draws[k] = list(itertools.combinations(deck, k))
            continue
        if not permutations:
            for _ in range(math.ceil(sample_count / pop)):
                shuffled = rng.sample(deck, pop)
                offsets = rng.sample(range(pop), limit)
                for start in range(pop):
                    permutations.append(tuple(shuffled[(start + j) % pop] for j in offsets))
        draws[k] = [tuple(sorted(order[:k])) for order in permutations]

    for group in plans:
        kept = tuple(i for i in range(n) if i not in group)
        fresh = draws[min(len(group), limit)]
        if batch is not None:
            yield group, batch([kept + draw for draw in fresh])
        else:
            yield group, [after_draw(kept, draw) for draw in fresh]


def _evaluate_discard_options(
    hand: Sequence[Card],
    remaining_deck: Sequence[Card],
    state: TableState,
    informants: Sequence[InformantEffect] | None,
    *,
    current_score: int,
    samples: int = 64,
    protected_indices: set[int] | None = None,
) -> tuple[tuple[int, ...], str, float, float] | None:
    """末手优先比较达标概率，其余回合比较期望分。概率和期望来自同一批无放回补牌。"""
    n, pop = len(hand), len(remaining_deck)
    limit = min(5, pop, state.deck_remaining, n)
    if not n or limit <= 0:
        return None
    last = state.plays_left == 1 and state.score_gap > current_score
    protected = set(protected_indices or ())
    protected.update(i for i, c in enumerate(hand) if c.is_stone or c.hold_mult > 1)
    small = n + pop <= 16 and pop <= 8
    plans = _discard_plans(hand, protected, limit, exhaustive=last and small, flags=_flags(state, informants))
    if not plans:
        return None

    threshold = state.score_gap if last else current_score + 1
    best_key = None
    best = None
    for disc, scores in _draw_outcomes(
        hand, remaining_deck, replace(state, discards_left=max(0, state.discards_left - 1)),
        informants, list(plans), samples=samples * (2 if last else 1),
    ):
        prob = sum(s >= threshold for s in scores) / len(scores)
        mean = sum(scores) / len(scores)
        key = (prob, mean, -len(disc)) if last else (mean, prob, -len(disc))
        if best_key is None or key > best_key:
            best_key = key
            best = disc, plans[disc], prob, mean
    return best


def _plan_next_play(
    hand: Sequence[Card],
    base: PlayCandidate,
    remaining_deck: Sequence[Card],
    state: TableState,
    informants: Sequence[InformantEffect] | None,
    protected: set[int],
) -> PlayCandidate:
    """比较不同出法在本手与补牌后的合计分。只剩两手时优先选择能过关的路线。"""
    if state.plays_left < 2 or not remaining_deck or state.deck_remaining <= 0:
        return base
    if state.score_gap <= 0 or base.breakdown.hand_type not in ("high_card", "one_pair", "two_pair", "three_of_a_kind"):
        return base
    if state.plays_left > 2 and base.breakdown.total_score * state.plays_left >= state.score_gap * 1.15:
        return base
    flags = _flags(state, informants)
    full = len(base.indices) >= 5
    if full:
        if (protected or len(hand) > 10 or not flags.intersection(("all_scored", "per_unused", "two_unused"))):
            return base
        from svhp.activities.redvine.forecast import padded_scores

        effects = state.informants if informants is None else informants
        if padded_scores((*hand, *remaining_deck), state, effects, flags) is None:
            return base
    # 把单牌、对子、两对或三条与各种垫牌方式一起比较，保留本手和下手都能利用的组合。
    excluded = protected | {i for i, c in enumerate(hand) if c.is_stone}
    candidates = {base.indices: base}
    groups = (list(itertools.combinations(range(len(hand)), 5)) if full else
              list(_discard_plans(hand, excluded, 5, exhaustive=False, flags=flags)))
    extras = [i for i in range(len(hand)) if i not in excluded and i not in base.indices]
    extras.sort(key=lambda i: hand[i].chip_value)
    room = min(5 - len(base.indices), len(extras))
    if room:
        # 手牌扩容时限制额外候选数量，避免在长手牌上阻塞参谋刷新。
        for extra in itertools.islice(itertools.combinations(extras, room), 24):
            groups.append(tuple(sorted((*base.indices, *extra))))
    for group in groups:
        if group in candidates:
            continue
        cards = tuple(hand[i] for i in group)
        bd = score_hand(cards, state, informants=informants, held_multiplier=held_multiplier(hand, group))
        if full and bd.total_score < 0.72 * base.breakdown.total_score:
            continue
        # 保护火漆和限张增益。已有实测分数的牌型也不为未校准的弱牌冒险拆开。
        calibrated = state.score_scale_by_hand
        if bd.total_score < base.breakdown.total_score and (
            excluded.intersection(base.indices) or set(base.indices).issubset(group)
            or (base.breakdown.hand_type in calibrated and bd.hand_type not in calibrated)
        ):
            continue
        candidates[group] = PlayCandidate(group, cards, bd)

    if len(candidates) == 1:
        return base
    if full and len(candidates) > 12:
        # 同一对牌的垫牌有许多选法。优先检验保住三张同花或一对的方案，限制扩容手牌耗时。
        def priority(group):
            keep = [c for i, c in enumerate(hand) if i not in group]
            suited = max(Counter(suit_group(c.suit, "merge_suits" in flags) for c in keep).values(), default=0)
            paired = len(keep) - len({c.rank for c in keep})
            return candidates[group].breakdown.total_score * (1 + 0.10 * max(0, suited - 2) + 0.05 * paired)

        shortlist = sorted(candidates, key=priority, reverse=True)[:11]
        candidates = {base.indices: base} | {g: candidates[g] for g in shortlist}
    best, best_key = base, None
    gap = state.score_gap
    next_state = replace(state, plays_left=state.plays_left - 1)
    for group, scores in _draw_outcomes(hand, remaining_deck, next_state, informants, list(candidates), samples=len(remaining_deck)):
        play = candidates[group]
        now = play.breakdown.total_score
        success = sum(now + s >= gap for s in scores) / len(scores) if state.plays_left == 2 and not state.discards_left else 0.0
        # 超过目标的分数没有额外收益。平局优先先拿分、少消耗牌。
        value = sum(min(now + s, gap) for s in scores) / len(scores)
        key = (success, value, now, -len(group))
        if best_key is None or key > best_key:
            best, best_key = play, key
    return best


def _forecast_action(
    hand: Sequence[Card], remaining: Sequence[Card], st: TableState,
    informants: Sequence[InformantEffect] | None, best: PlayCandidate, alts: tuple[PlayCandidate, ...],
    protected: set[int],
) -> ActionRecommendation | None:
    """对能按牌型及点数精确计分的牌组推演，其他局面交回通用求解器。"""
    turns = st.plays_left + st.discards_left
    bd = best.breakdown
    if not (
        7 <= len(hand) <= 12 and len(remaining) > 8 and 2 <= turns <= 10 and st.score_gap > 0
        and st.discards_left >= 0 and min(st.deck_remaining, len(remaining)) > 5 * (turns - 2)
        and (st.deck_remaining >= len(remaining) or st.deck_remaining >= 5 * (turns - 1))
    ):
        return None
    if protected:
        return None
    # 没有弃牌时，已有实测分数的成牌沿用通用求解器对未校准弱牌的保护。
    if not st.discards_left and bd.hand_type in st.score_scale_by_hand and any(
        scale != st.global_score_scale for scale in st.score_scale_by_hand.values()
    ):
        return None
    # 倒数两手若拿完大牌仍需再凑一手高分，比较保留同花顺、四条等出路。
    made = bd.hand_type in ("full_house", "flush", "four_of_a_kind", "straight_flush") and st.plays_left > 1
    if made and (st.plays_left > 2 or st.discards_left > 1) and (
        bd.hand_type != "flush" or st.score_gap <= bd.total_score * st.plays_left
    ):
        return None
    flags = _flags(st, informants)
    if flags - {"last_play", "two_discards", "no_discards", "per_discard", "per_informant",
                "two_scoring", "five_scoring", "merge_suits", "skip_rank", "all_scored", "per_level", "level_sum"}:
        return None
    effects = st.informants if informants is None else informants
    pool = (*hand, *remaining)
    if any(c.enhancement or c.bonus_mult or c.bonus_chips or c.mult_factor != 1 or c.hold_mult != 1 for c in pool):
        return None
    merge = "merge_suits" in flags
    if st.character_index == 6 or merge:
        keys = Counter((c.rank, suit_group(c.suit, merge)) for c in pool)
        if any(s not in ("moon", "feather") for _, s in keys) or max(keys.values()) > 2:
            return None
    elif len({c.key for c in pool}) != len(pool):
        return None

    from svhp.activities.redvine.forecast import forecast, forecast_economy, scoring_table, turn_tables

    table = scoring_table(st, effects)
    if table is None or (made and st.score_gap <= bd.total_score + table[2, 40]):
        return None
    dynamic = turn_tables(st, effects)
    if dynamic is None:
        return None

    # 最后一次补牌比较所有 1 到 5 张的合法选法，无须用牌型筛掉看似无用的散牌。
    plans = _discard_plans(hand, set(), 5, exhaustive=turns == 2 and len(hand) <= 10, flags=flags)
    if (not flags and bd.hand_type == "two_pair" and st.discards_left >= 2 and st.plays_left > 1
            and st.score_gap <= 320 * st.plays_left):
        # 没有同花骨架且两对都未断张时，沿用先弃杂牌冲葫芦的策略。
        ranks = {card.rank for card in best.cards}
        if sum(c.rank in ranks for c in remaining) == 4 and max(
            sum(c.suit == s for c in hand) for s in {c.suit for c in hand}
        ) < 3:
            return None
    # 对子可带不同单牌等葫芦，三同花可兼顾顺子或保留另一张高牌。
    n = len(hand)
    keep_sizes = () if turns == 2 or n > 10 else (max(n - 5, 3), max(n - 4, 4))
    windows = straight_windows(5, True) if "skip_rank" in flags else _STRAIGHTS
    for size in keep_sizes:
        for keep in itertools.combinations(range(n), size):
            ranks = {hand[i].rank for i in keep}
            suits = [suit_group(hand[i].suit, merge) for i in keep]
            if len(ranks) <= max(2, size - 2):
                label = "保留同点牌"
            elif any(suits.count(suit) >= (3 if n <= 8 and st.character_index != 6 and not merge else 4) for suit in suits):
                label = "冲同花"
            elif len(ranks) == 4 and any(ranks.issubset(run) for run in windows):
                label = "冲顺子"
            elif size == 3 and len(set(suits)) == 2 and max(ranks) - min(ranks) <= 3:
                label = "兼顾顺子与同花"
            else:
                continue
            plans.setdefault(tuple(i for i in range(n) if i not in keep), label)
    options: list[tuple[tuple[int, ...], bool, int]] = []
    if st.plays_left > 1:
        # 换牌也可以通过出牌实现。按同一组牌分别估算两种行动。
        groups = dict.fromkeys(plans)
        groups[best.indices] = None
        extras = [i for i in range(len(hand)) if i not in best.indices]
        for filler in itertools.islice(itertools.combinations(extras, 5 - len(best.indices)), 128):
            groups[tuple(sorted(best.indices + filler))] = None
        for group in groups:
            score = score_hand(tuple(hand[i] for i in group), st, informants=effects).total_score
            if not st.discards_left or score >= table[1, 4]:
                options.append((group, True, score))
    if st.discards_left:
        options.extend((group, False, 0) for group in plans)
    if len(options) < 2:
        return None

    project = forecast_economy if st.character_index == 4 else forecast
    simulation = st if informants is None else replace(st, informants=list(effects))
    idx, rate, mean = project(hand, remaining, simulation, table, options, dynamic)
    indices, is_play, now = options[idx]
    cards = tuple(hand[i] for i in indices)
    reason = f"按剩余出牌和弃牌次数推演，预计本轮达标率 {rate:.0%}"
    if is_play:
        chosen = score_hand(cards, st, informants=effects)
        return ActionRecommendation(
            action="play", indices=indices, cards=cards, hand_type=chosen.hand_type,
            hand_name=chosen.hand_name, estimated_score=now, reason=reason, alternatives=alts,
        )
    label = plans[indices]
    # 最后一次补牌要用弃牌后的倍率。保留同花色连张也可能是为了升级过的顺子。
    if turns == 2 and rate > 0:
        last = dynamic[1, 0] if len(dynamic) else table
        if st.score_gap > last[:8].max():
            label = "冲同花顺"
        elif label in ("冲同花", "兼顾顺子与同花") and st.score_gap > last[5].max():
            kept = {c.rank for i, c in enumerate(hand) if i not in indices}
            unseen = {c.rank for c in remaining}
            runs = (set(run) for run in windows)
            can_run = any(
                len(run - kept) <= len(indices) and run - kept <= unseen
                and last[4, sum(rank_chips(r) for r in run)] >= st.score_gap for run in runs
            )
            label = "冲顺子" if can_run else "换牌追分"
    return ActionRecommendation(
        action="discard", indices=indices, cards=cards, hand_type=bd.hand_type,
        hand_name=label, estimated_score=round(mean), reason=reason, alternatives=alts,
        discard_draw_prob=rate, probability_label="整轮达标率", expected_after_discard=mean,
    )


def _known_finish(
    hand: Sequence[Card], st: TableState, informants: Sequence[InformantEffect] | None,
    ranked: Sequence[PlayCandidate], last_play: bool,
) -> tuple[PlayCandidate, int] | None:
    """按实际出牌次数寻找最短达标路线。只用当前手牌，每个槽位至多用一次。"""
    n = len(hand)
    limit = min(st.plays_left, n)
    boosted = last_play and limit == st.plays_left
    if limit < 2 or (not boosted and ranked[0].breakdown.total_score * limit < st.score_gap):
        return None

    def options(plays):
        return [(sum(1 << i for i in p.indices), p.breakdown.total_score, p) for p in plays]

    normal = options(ranked)
    final = normal
    last_state = replace(st, plays_left=1)
    if boosted:
        _, last = _best_play_from_hand(hand, last_state, informants, top_k=1 << n)
        final = options(last)
    held = sum(1 << i for i, c in enumerate(hand) if c.hold_mult > 1)

    # 先按可用张数算宽松上限。比如手里 8 张牌，不能连打两手各需 5 张的同花。
    def by_size(plays):
        high = [0] * 6
        for mask, score, _ in plays:
            size = mask.bit_count()
            high[size] = max(high[size], score)
        return high

    typical = by_size(normal)
    ending = by_size(final) if boosted else typical

    @cache
    def ceiling(cards, count, use_last):
        if not count:
            return 0
        high = ending if use_last and count == 1 else typical
        return max(high[k] + ceiling(cards - k, count - 1, use_last)
                   for k in range(1, min(5, cards - count + 1) + 1))

    @cache
    def tail_score(used, count, use_last):
        if not count:
            return 0
        cards = n - used.bit_count()
        terminal = use_last and count == 1
        high = 0
        future = ceiling(cards - 1, count - 1, use_last)
        for mask, score, play in (final if terminal else normal):
            if score + future <= high:
                break
            left = cards - mask.bit_count()
            if used & mask or left < count - 1 or score + ceiling(left, count - 1, use_last) <= high:
                continue
            if used & held:
                # 打掉的留手牌不能再给后续牌提供倍率。
                mult = math.prod(c.hold_mult for i, c in enumerate(hand)
                                 if held & (1 << i) and not (used | mask) & (1 << i))
                score = score_hand(play.cards, last_state if terminal else st, informants=informants,
                                   held_multiplier=mult).total_score
            high = max(high, score + tail_score(used | mask, count - 1, use_last))
        return high

    for count in range(2, limit + 1):
        # 剩余四次时，三手收尾不能提前享受第四手的加成。
        use_last = boosted and count == st.plays_left
        if ceiling(n, count, use_last) < st.score_gap:
            continue
        for mask, points, first in normal:
            left = n - mask.bit_count()
            need = st.score_gap - points
            if left < count - 1 or ceiling(left, count - 1, use_last) < need:
                continue
            if tail_score(mask, count - 1, use_last) >= need:
                return first, count
    return None


def recommend_action(
    hand: Sequence[Card],
    deck_tracker: DeckTracker | None = None,
    state: TableState | None = None,
    *,
    informants: Sequence[InformantEffect] | None = None,
    discard_gain_ratio: float = 1.25,
    protected_discard_keys: set[tuple[int, str]] | None = None,
    hold_keys: set[tuple[int, str]] | None = None,
) -> ActionRecommendation:
    """结合精算得分、火漆强化/留手保护与 52 张记牌器剩余牌库分布，给出最优出牌或弃牌建议。"""
    st = state or TableState()
    if not hand:
        return ActionRecommendation(
            action="wait",
            indices=(),
            cards=(),
            hand_type="high_card",
            hand_name="无手牌",
            estimated_score=0,
            reason="当前未识别到手牌，等待发牌或校准区域",
        )

    hold_key_set = set(hold_keys or ())
    prot_key_set = set(protected_discard_keys or ())
    hold_idxs = {i for i, c in enumerate(hand) if c.key in hold_key_set or c.hold_mult > 1.0}
    pref_play_idxs = {i for i, c in enumerate(hand) if c.key in prot_key_set and i not in hold_idxs}
    no_discard_idxs = hold_idxs | pref_play_idxs

    # 任何角色都可能靠手里的多组牌达标，尤其是阿芙开局仅有的三次出牌。
    flags = _flags(st, informants)
    check_split = st.plays_left >= 2 and st.score_gap > 0
    best_play, top_plays = _best_play_from_hand(
        hand,
        st,
        informants,
        top_k=1 << len(hand) if check_split else 3,
        hold_indices=hold_idxs,
        prefer_play_indices=pref_play_idxs,
    )
    assert best_play is not None
    bd = best_play.breakdown
    gap = st.score_gap
    alts = tuple(top_plays[:3])

    if st.plays_left <= 0:
        return ActionRecommendation(
            action="wait",
            indices=(),
            cards=(),
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=bd.total_score,
            reason="当前剩余出牌次数为 0，等待回合结算",
            alternatives=alts,
        )

    # 一击斩杀：直接推荐最优出牌，绝不浪费弃牌
    if gap > 0 and bd.total_score >= gap:
        return ActionRecommendation(
            action="play",
            indices=best_play.indices,
            cards=best_play.cards,
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=bd.total_score,
            reason=f"一击斩杀！预计 {bd.total_score} ≥ 差额 {gap}",
            win_now=True,
            alternatives=alts,
        )

    tracker = deck_tracker or DeckTracker(character_index=st.character_index)
    tracker.observe_hand(hand)
    rem_deck = tracker.remaining_cards()

    def play(cand: PlayCandidate, why: str) -> ActionRecommendation:
        result = cand.breakdown
        return ActionRecommendation(
            action="play", indices=cand.indices, cards=cand.cards,
            hand_type=result.hand_type, hand_name=result.hand_name, estimated_score=result.total_score,
            reason=why, alternatives=alts,
        )

    if check_split:
        finish = _known_finish(hand, st, informants, top_plays, "last_play" in flags)
        if finish:
            first, count = finish
            steps = {2: "两", 3: "三", 4: "四", 5: "五", 6: "六"}.get(count, str(count))
            return play(first, f"现有手牌分{steps}手即可达标，无需弃牌")

    if st.deck_remaining <= 0 or not rem_deck:
        return play(best_play, "牌库已空，直接打出最高分")
    # 「背水」等效果在弃牌耗尽时触发。只用确定可弃的杂牌，不能拆掉成牌或预支补牌。
    if "no_discards" in flags and gap > 0 and 0 < st.discards_left <= min(st.deck_remaining, len(rem_deck)):
        ready, _ = _best_play_from_hand(hand, replace(st, discards_left=0), informants)
        if ready and ready.breakdown.total_score >= gap:
            safe = [i for i, c in enumerate(hand) if i not in ready.indices and i not in no_discard_idxs
                    and not (c.enhancement or c.seal or c.bonus_chips or c.bonus_mult or c.mult_factor != 1)]
            if len(safe) >= st.discards_left:
                i = min(safe, key=lambda j: (hand[j].chip_value, j))
                score = ready.breakdown.total_score
                return ActionRecommendation(
                    action="discard", indices=(i,), cards=(hand[i],), hand_type=ready.breakdown.hand_type,
                    hand_name=f"保留{ready.breakdown.hand_name}，触发零弃牌加成", estimated_score=score,
                    reason=f"还可弃牌 {st.discards_left} 次，每次只弃一张杂牌，弃完后原牌可得 {score} 分",
                    alternatives=alts, discard_draw_prob=1.0, probability_label="整轮达标率",
                    expected_after_discard=score if st.discards_left == 1 else bd.total_score,
                )
    projected = _forecast_action(hand, rem_deck, st, informants, best_play, alts, no_discard_idxs)
    if projected is not None:
        return projected
    if st.discards_left <= 0:
        cand = _plan_next_play(hand, best_play, rem_deck, st, informants, no_discard_idxs)
        why = "无剩余弃牌次数，综合本手得分和补牌后的得分" if cand != best_play else "无剩余弃牌次数，打出最高分"
        return play(cand, why)

    # 多手时可保留大牌省弃牌。末手分数不足时，无论牌型多强都要先寻找翻盘机会。
    needed_per_play = gap / st.plays_left
    last_chance_draw = st.plays_left == 1 and gap > bd.total_score
    premium = bd.hand_type in ("flush_five", "flush_house", "five_of_a_kind", "straight_flush", "four_of_a_kind")
    made_hand = bd.hand_type in ("full_house", "flush", "straight")
    if not last_chance_draw and (premium or (made_hand and bd.total_score >= needed_per_play * 0.75)):
        return ActionRecommendation(
            action="play",
            indices=best_play.indices,
            cards=best_play.cards,
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=bd.total_score,
            reason=f"已成{bd.hand_name}（预计 {bd.total_score} 分），直接出牌拿高分并省弃牌",
            alternatives=alts,
        )

    # 04 边沁专属机制：回合结束剩余出牌/弃牌直接换秘密线索且无利息；
    # 若当前任意牌型已足额达到本关均需分（>= 1.05×均需）且至少还能稳出 2 手，优先直接出牌省弃牌赚线索！
    if st.character_index == 4 and gap > 0 and bd.total_score >= needed_per_play * 1.05:
        return ActionRecommendation(
            action="play",
            indices=best_play.indices,
            cards=best_play.cards,
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=bd.total_score,
            reason=f"边沁机制省弃牌赚线索：当前{bd.hand_name}预计 {bd.total_score} 分 ≥ 均需 {int(needed_per_play)}，直接出牌",
            alternatives=alts,
        )

    disc_eval = _evaluate_discard_options(
        hand, rem_deck, st, informants, current_score=bd.total_score, protected_indices=no_discard_idxs,
    )
    if disc_eval is not None:
        disc_idxs, disc_label, prob, exp_after = disc_eval
        # 多手时保留成牌，除非换牌后期望显著更高且至少有三成机会提升。
        if not last_chance_draw and made_hand and not (exp_after >= bd.total_score * 1.45 and prob >= 0.30):
            return ActionRecommendation(
                action="play",
                indices=best_play.indices,
                cards=best_play.cards,
                hand_type=bd.hand_type,
                hand_name=bd.hand_name,
                estimated_score=bd.total_score,
                reason=f"已成{bd.hand_name}（预计 {bd.total_score} 分），直接出牌拿高分并省弃牌",
                alternatives=alts,
            )
        # 单牌低于均需分时优先换牌。
        weak_high_card = bd.hand_type == "high_card" and gap > 0 and bd.total_score < needed_per_play
        # 常规期望显著提升或追分压力大。
        strong_ev = exp_after >= bd.total_score * discard_gain_ratio and prob >= 0.25
        urgent_draw = bd.total_score < needed_per_play * 0.85 and exp_after > bd.total_score * 1.08 and prob >= 0.22
        if last_chance_draw or weak_high_card or strong_ev or urgent_draw:
            disc_cards = tuple(hand[i] for i in disc_idxs)
            if last_chance_draw:
                reason = f"只剩一次出牌，当前 {bd.total_score} 分不足 {gap} 分，换牌后预计达标率 {prob:.0%}"
            elif weak_high_card:
                reason = f"当前仅单牌 {bd.total_score} 分（均需 {int(needed_per_play)}），优先弃牌{disc_label}"
            else:
                reason = f"{disc_label}后得分提升概率 {prob:.0%}，预期 {exp_after:.0f} 分 > 当前 {bd.total_score} 分"
            return ActionRecommendation(
                action="discard",
                indices=disc_idxs,
                cards=disc_cards,
                hand_type=bd.hand_type,
                hand_name=disc_label,
                estimated_score=int(round(exp_after)),
                reason=reason,
                discard_draw_prob=prob,
                probability_label="达标率" if last_chance_draw else "提升率",
                expected_after_discard=exp_after,
                alternatives=alts,
            )

    cand = _plan_next_play(hand, best_play, rem_deck, st, informants, no_discard_idxs)
    return play(cand, f"兼顾下手，打出{cand.breakdown.hand_name}预计 {cand.breakdown.total_score} 分")


def _interest_for_clues(clues: int) -> int:
    """计算当前线索可获得的额外利息（每 5 线索 +1，25 吃满 5 利息）。"""
    return min(5, max(0, int(clues)) // 5)


def _score_single_offer(
    offer: ShopOffer,
    state: TableState,
    *,
    keep_interest: bool = True,
    budget: int | None = None,
) -> tuple[float, str]:
    """按 T0→T4 通用词条语义体系评估商店单张商品卡价值（零第三方名称库依赖，全面覆盖乘算/规则破壁/成长/汽水/火漆）。"""
    if offer.sold_out:
        return 0.0, "已售罄"
    effective_clues = state.clues if budget is None else max(0, int(budget))
    kind = offer.kind if offer.kind != "unknown" else classify_shop_offer_kind(offer.name, offer.text)
    combo = f"{offer.name} {offer.text}"
    norm = combo.replace("×", "x").replace("✕", "x").replace("X", "x").replace("*", "x").replace(" ", "")
    score = 0.0
    reasons: list[str] = []

    if kind == "informant":
        eff = parse_informant_effect(offer.name, offer.text)
        if state.informants_used >= state.informants_cap:
            return 1.5, f"知情者槽位已满({state.informants_used}/{state.informants_cap})"

        # T0 核心特征：独立乘算 / 成长叠加乘算 / 重触发 / 规则破壁
        is_xmult_scaling = bool(re.search(r"获得x\d|x0\.\d|xk可信度|每[^\s]{1,12}x\d", norm))
        is_retrigger = any(kw in norm for kw in ("额外触发", "再次触发", "重新触发", "复制"))
        is_rule_breaker = bool(eff.hand_rule and not is_retrigger) or any(
            kw in norm
            for kw in ("4张传闻组成", "视作同花色", "相隔一个点数", "都会被计分", "视为人物")
        )
        # T1 核心特征：永久成长加算 / 自动升牌型 / 前中期经济与扩容
        is_scaling = any(
            kw in norm
            for kw in ("这名知情者获得", "等级总和", "比完整牌组少", "每回合", "每次打出", "每弃", "每摧毁", "每删除", "每饮用", "永久", "叠加", "成长", "提升打出的", "随机印记")
        )
        is_econ = any(kw in norm for kw in ("线索", "出牌次数", "弃牌次数", "手牌上限"))

        if eff.mult_cred > 1.0:
            # 独立乘算（如 ×3 / ×7 / ×8）：T0 绝对最高优先
            bonus = min(55.0, 26.0 + (eff.mult_cred - 1.0) * 14.0)
            score += bonus
            reasons.append(f"T0乘算x{eff.mult_cred:g}")
        elif is_xmult_scaling:
            score += 30.0
            reasons.append("T0成长乘算")
        if is_retrigger:
            score += 26.0
            reasons.append("T0重触发")
        if is_rule_breaker:
            score += 26.0
            reasons.append("T0规则破壁")
        if eff.variant_cred or eff.variant_rumor or eff.variant_multiplier > 1:
            score += eff.variant_cred + eff.variant_rumor * 0.14 + (eff.variant_multiplier - 1) * 28
            reasons.append("附加版本加成")
        if eff.hand_rule in ("four_cards", "merge_suits"):
            score += 8 + min(12, 4 * (state.hand_levels.get("flush", 1) - 1))
            reasons.append("降低同花成型难度")
        known = {e.hand_rule for e in state.informants if e.hand_rule}
        if eff.required_hand == "flush" and known & {"merge_suits", "four_cards"}:
            score += 10
            reasons.append("可借已持有的规则更容易组成同花")
        if eff.required_hand == "straight" and known & {"skip_rank", "four_cards"}:
            score += 10
            reasons.append("可借已持有的规则更容易组成顺子")
        if (eff.hand_rule == "all_faces" and any(e.face_only or e.hand_rule == "repeat_face" for e in state.informants)
                or "all_faces" in known and (eff.face_only or eff.hand_rule == "repeat_face")):
            score += 14
            reasons.append("全牌视作人物后可逐张触发")

        if eff.add_cred > 0:
            bonus = eff.add_cred * (1.3 if eff.trigger_scope == "per_card" else 0.9)
            score += min(15.0, bonus)
            reasons.append(f"+{eff.add_cred:g}可信度")
        if eff.add_rumor > 0:
            bonus = eff.add_rumor * (0.20 if eff.trigger_scope == "per_card" else 0.14)
            score += min(10.0, bonus)
            reasons.append(f"+{eff.add_rumor}传闻")
        if is_scaling and not is_xmult_scaling:
            score += 14.0 if state.round_index <= 10 else 9.0
            reasons.append("T1成长/引擎")
        if is_econ:
            if state.round_index <= 8:
                score += 13.0
                reasons.append("T1前期经济/扩容")
            else:
                score += 4.0
                reasons.append("后期经济降权")
        if eff.required_hand is None and eff.required_suit is None and score > 0:
            score += 2.5
            reasons.append("泛用")
        if score <= 0:
            score = 5.0
            reasons.append("知情者被动")

        # 角色专属机制精准避坑与天选加权（03 劳伦无人物牌 / 06 库拉蒂仅月羽双花色）：
        if eff.hand_rule in ("merge_suits", "four_cards", "skip_rank", "all_faces", "all_scored") and eff.hand_rule in known:
            return 2.0, "同类规则已经生效"
        if eff.condition in ("per_unused", "two_unused") and "all_scored" in known:
            return 2.0, "全计分后没有不参与计分的牌"
        if eff.hand_rule == "all_scored" and any(e.condition in ("per_unused", "two_unused") for e in state.informants):
            return 2.0, "全计分会使已持有的垫牌加成失效"
        if state.character_index == 3 and (
            ((eff.face_only or eff.hand_rule == "repeat_face") and "all_faces" not in known)
            or (eff.required_ranks and all(r in (11, 12, 13) for r in eff.required_ranks))
        ):
            return 2.0, "03劳伦牌库无人物牌(J/Q/K)，此知情者失效避坑"
        if state.character_index == 6:
            if eff.hand_rule == "merge_suits" and not any(e.required_suit in ("star", "rose") for e in state.informants):
                return 2.0, "库拉蒂的月牙与羽毛属于不同组，同盟不提高初始牌组同花率"
            if eff.required_suit in ("star", "rose") and "merge_suits" not in known:
                return 2.0, "06库拉蒂牌库仅有月亮与羽毛，雪花/蔷薇专属知情者避坑"
            if eff.required_hand == "flush" or eff.required_suit in ("moon", "feather"):
                score += 6.0
                reasons.append("06库拉蒂双花色天选同花核心")

        is_tier0_or_1 = eff.mult_cred > 1.0 or is_xmult_scaling or is_retrigger or is_rule_breaker or is_scaling or (is_econ and state.round_index <= 8)
        is_fated = "宿命" in norm or "无法卖出" in norm
        is_useful_starter = is_tier0_or_1 or eff.add_cred >= 4.0 or eff.add_rumor >= 40
        # 宿命词条精细分级避坑：
        # - 高难房间（02~06）商店自带大量「宿命」知情者，绝不能在 0 知情者空城计时一刀切全拒买导致 R5 空手暴毙！
        # - 0 张知情者且为实用加分卡（+4可信度/+40传闻以上）或 1 张知情者遇到高实值过渡卡（+6可信度/+50传闻且>=5槽）：仅轻扣；
        # - 其余弱宿命卡或已有 >=2 张战力后遇到的普通宿命卡：严厉扣 6 分，绝不锁死中后期槽位！
        if is_fated and not is_tier0_or_1:
            if state.informants_used == 0 and is_useful_starter:
                score = max(1.0, score - 1.5)
                reasons.append("0槽空城容忍实用宿命起步")
            elif state.informants_used == 1 and state.informants_cap >= 5 and (eff.add_cred >= 6.0 or eff.add_rumor >= 50):
                score = max(1.0, score - 2.0)
                reasons.append("前期大槽容忍高实值宿命过渡")
            else:
                score = max(1.0, score - 6.0)
                reasons.append("宿命弱卡避坑")

        # 三段式经济与留槽大局观：
        # 1) 前期存钱期 (R1~R2，有存款利息)：优先攒钱滚 5/10/15/20/25 利息；
        #    仅在遇到 T0/T1 神卡，或手头宽裕 (>=12 线索如 01 红蔷薇开局) 且 0 槽时买 1 张实用起步卡；
        #    手头紧 (<12 线索) 或已有 >=1 张知情者时，R1~R2 坚决不买平庸过渡卡！
        # 2) 中期过渡期 (R3~R8)：适当买入可卖出的实用过渡知情者（优先非宿命，方便后期卖弱换强）稳住 R4~R8 战力；
        #    若仍为 0 张知情者空城计，优先买下第 1 张保命（哪怕带宿命），绝不空手死在 R5！
        # 3) 中后期换代期：剩 <=2 个活槽时拒买低效普通卡；若满槽在商店遇到更高权重神卡，则走「现卖现买」以旧换新！
        save_slot_threshold = max(2, int(state.informants_cap) - 2)
        in_early_save = state.round_index <= 2 and state.character_index != 4 and keep_interest
        if state.informants_used >= save_slot_threshold and not is_tier0_or_1 and eff.add_cred < 8.0:
            score = min(score, 4.0)
            reasons.append("留槽等T0乘算")
        elif in_early_save and not is_tier0_or_1 and (state.informants_used >= 1 or effective_clues < 12):
            score = min(score, 4.0)
            reasons.append("前期R1-R2存钱滚利息")
        elif state.round_index <= 4 and state.informants_used >= 2 and not is_tier0_or_1 and eff.add_cred < 6.0 and eff.add_rumor < 50:
            score = min(score, 4.2)
            reasons.append("已有起步战力，前期省钱冲满息")
        elif state.informants_used == 0 and (is_tier0_or_1 or eff.add_cred >= 3.0 or eff.add_rumor >= 25):
            score += 3.5
            reasons.append("0槽保命起步常驻战力")
        elif state.informants_used == 1 and not is_fated and (is_tier0_or_1 or eff.add_cred >= 3.0 or eff.add_rumor >= 30):
            score += 3.0
            reasons.append("中期可卖过渡常驻战力")

    elif kind == "drink":
        score = 7.5
        matched_htype: str | None = None
        for kw, htype in _HAND_KEYWORDS:
            if kw in combo:
                matched_htype = htype
                break
        if matched_htype is not None:
            w = HAND_FREQUENCY_WEIGHT.get(matched_htype, 1.0)
            score *= w
            inf_hands = {e.required_hand for e in state.informants if e.required_hand}
            known = {e.hand_rule for e in state.informants if e.hand_rule}
            if known & {"four_cards", "merge_suits"}:
                inf_hands.add("flush")
            if known & {"four_cards", "skip_rank"}:
                inf_hands.add("straight")
            upgraded_hands = {
                ht
                for ht, lvl in state.hand_levels.items()
                if lvl > 1 or state.hand_bonus_rumor.get(ht, 0) > 0 or state.hand_bonus_cred.get(ht, 0.0) > 0
            }
            # 困难/难抽牌型（四家族/四条、同花顺、五条、同花葫芦、同花五条、散证）：无对应知情者支撑时坚决拒买省钱！
            hard_hands = {"four_of_a_kind", "straight_flush", "five_of_a_kind", "flush_house", "flush_five", "high_card"}
            if matched_htype in hard_hands and matched_htype not in inf_hands:
                score = min(score, 3.0)
                reasons.append(f"冷门难抽牌型({HAND_TYPE_NAMES_ZH[matched_htype]})跳过省钱")
            elif matched_htype in inf_hands:
                score *= 1.65
                reasons.append(f"契合知情者强化{HAND_TYPE_NAMES_ZH[matched_htype]}")
            elif matched_htype in upgraded_hands:
                score *= 1.35
                reasons.append(f"主攻连升{HAND_TYPE_NAMES_ZH[matched_htype]}")
            else:
                reasons.append(f"强化常用{HAND_TYPE_NAMES_ZH[matched_htype]}")
            if state.character_index == 6 and matched_htype == "flush":
                score *= 1.45
                reasons.append("06库拉蒂双花色优先升级同花")
        else:
            reasons.append("拉格汽水升级")

    elif kind == "wax":
        if state.wax_used >= state.wax_cap:
            return 1.0, f"火漆槽位已满({state.wax_used}/{state.wax_cap})"
        is_clue_double = any(kw in norm for kw in ("线索数量加倍", "线索加倍", "线索翻倍", "溢流"))
        # T1 必买火漆（12.5~15.0）：倍率强化 / 线索加倍 / 3 张永久染色
        if any(kw in norm for kw in ("献身", "x2可信度", "愉悦", "取悦", "x1.5可信度", "蛰伏", "熄迹")):
            score = 14.5
            reasons.append("T1倍率强化火漆")
        elif is_clue_double:
            score = 14.0
            reasons.append("T1线索翻倍火漆")
        elif any(kw in norm for kw in ("转换为", "变为", "转化")) and any(kw in norm for kw in ("雪花", "羽毛", "蔷薇", "月牙", "花色", "玫瑰")):
            score = 13.0
            reasons.append("T1永久染色改牌库")
        # T2 强力牌库/留手火漆（10.0~12.0）：删牌 / 复制 / 万能花色 / 留手加线索
        elif any(kw in norm for kw in ("衰变", "摧毁", "销毁")):
            score = 11.5
            reasons.append("T2删牌精简牌库")
        elif any(kw in norm for kw in ("复制", "裂变")):
            score = 11.0
            reasons.append("T2复制核心牌")
        elif any(kw in norm for kw in ("形变", "炼金", "任意花色")):
            score = 10.5
            reasons.append("T2万能花色印记")
        elif any(kw in norm for kw in ("挟持", "枷锁", "手牌之中获得")):
            score = 10.0
            reasons.append("T2留手产线索")
        # T3 功能补强火漆（7.0~9.5）：重啸 / 狡猾 / 契机 / 升格 / 恐惧 / 混沌
        elif any(kw in norm for kw in ("重啸", "狡猾", "契机", "机遇", "+10可信度", "+4可信度")):
            score = 9.0
            reasons.append("T3加可信度/契机火漆")
        elif any(kw in norm for kw in ("劫夺", "升格", "恐惧", "威慑", "混沌", "嬗变", "+30传闻", "+50传闻")):
            score = 7.5
            reasons.append("T3加传闻/混沌火漆")
        else:
            score = 6.5
            reasons.append("消耗型火漆")

        # 彻底杜绝前期/低存款时反复买火漆把本金花光：
        # 1) 保息模式下存款 < 15（非保息极低存款 < 10）且知情者未满槽、非「线索翻倍」理财火漆 -> 坚决不买消耗品火漆，
        #    把微薄本金留给常驻知情者与攒 5/10/15/20/25 利息！
        # 2) 存款 < 20 或 R1~R5 时，跳过价格 >= 5 的非 T1 普通火漆。
        low_clue_wax_floor = 15 if keep_interest else 10
        if not is_clue_double and effective_clues < low_clue_wax_floor and state.informants_used < state.informants_cap:
            score = min(score, 3.8)
            reasons.append("低存款省钱不买火漆")
        elif not is_clue_double and score < 13.5 and (state.round_index <= 5 or effective_clues < 20) and offer.price >= 5:
            score = min(score, 4.0)
            reasons.append("前期/低存款省钱跳过高价火漆")
    else:
        score = 2.0
        reasons.append("未识别品类，谨慎购买")

    return score, " / ".join(reasons)


def _shop_kind(offer: ShopOffer) -> str:
    return offer.kind if offer.kind != "unknown" else classify_shop_offer_kind(offer.name, offer.text)


def _drink_value(offer: ShopOffer, score: float, probe: TableState) -> float:
    """在购物方案副本上累加饮品，以同牌型正常升一级的基础分增量为单位比较收益。"""
    from svhp.activities.redvine.rules import DEFAULT_HAND_BASE_SCORES, parse_drink_upgrade

    kind, add_rumor, add_cred = parse_drink_upgrade(offer.name, offer.text)
    if kind is None:
        return score
    spec = DEFAULT_HAND_BASE_SCORES[kind]
    # 只比较确定的牌型底分，未来手牌的点数未知。默认升级沿用原有牌型频率权重。
    before = math.prod(probe.hand_base(kind))
    probe.apply_drink_upgrade(kind, add_rumor=add_rumor, add_cred=add_cred)
    gain = math.prod(probe.hand_base(kind)) - before
    normal = math.prod(spec.at_level(2)) - math.prod(spec.at_level(1))
    return score * gain / normal


@lru_cache(maxsize=32)
def _shop_hands(cid: int, size: int) -> tuple[tuple[Card, ...], ...]:
    """用同一批角色牌组比较商品，既看开局手牌也看保留主花色补牌后的牌面。"""
    rng = random.Random(736021)
    deck = deck_for_character(cid)
    hands = []
    for i in range(16):
        cards = rng.sample(deck, size + 5)
        hand = cards[:size]
        if i % 2:
            main = Counter(c.suit for c in hand).most_common(1)[0][0]
            keep = sorted(hand, key=lambda c: (c.suit == main, c.chip_value), reverse=True)
            n = max(size - 5, sum(c.suit == main for c in keep))
            hand = keep[:n] + cards[size:size + size - n]
        hands.append(tuple(sorted(hand, key=lambda c: c.rank, reverse=True)))
    return tuple(hands)


@lru_cache(maxsize=256)
def _shop_power(cid, levels, rumor, cred, owned, count, discards):
    """固定角色、升级和知情者的边际估分。仅用于同页竞争方案，不把模拟结果当作实机胜率。"""
    profile = round_profile(cid, 0, owned)
    probe = TableState(character_index=cid, informants=list(owned), informants_used=count,
                       hand_levels=dict(levels), hand_bonus_rumor=dict(rumor), hand_bonus_cred=dict(cred))
    scores = []
    for i, hand in enumerate(_shop_hands(cid, profile.hand_size)):
        probe.plays_left = 1 + (i // 2) % profile.plays
        probe.discards_left = max(0, discards - i % 4)
        scores.append(max(1, _quick_eval_score(hand, probe, None)))
    # 同时看均分和弱牌表现，避免把低分散牌翻倍的收益看得比大牌翻倍更重。
    return (0.7 * math.log2(sum(scores) / len(scores)) + 0.3 * sum(map(math.log2, scores)) / len(scores)
            + math.log2(profile.plays))


def _shop_strength(state, additions):
    effects = tuple(sorted((*state.informants, *additions), key=lambda e: informant_order_priority(e)[0]))
    return _shop_power(
        state.character_index, tuple(sorted(state.hand_levels.items())), tuple(sorted(state.hand_bonus_rumor.items())),
        tuple(sorted(state.hand_bonus_cred.items())), effects, state.informants_used + len(additions),
        max(0, state.discards_left + sum(e.extra_discards for e in additions)),
    )


def recommend_shop(
    offers: Sequence[ShopOffer],
    clues: int,
    state: TableState | None = None,
    *,
    keep_interest: bool = True,
    reroll_cost: int = 5,
    urgent_power_gap: bool = False,
) -> ShopRecommendation:
    """按「知情者优先 → 其他道具（饮品等）→ 火漆印章」严格顺位评估商店购买与刷新决策。

    当 ``urgent_power_gap=True``（中后期预测下回合战力不足、面临生死局）时，主动打破 25 满息死守策略，
    允许放宽利息线购入核心战力并在刷空核心卡时触发连续刷新寻找乘算知情者，绝不揣着满额线索倒在半路。
    """
    st = state or TableState(clues=clues)
    budget = max(0, int(clues))

    # 经济大局滚雪球策略（全面覆盖 5~25 全区间利息阶梯，同时完整适配 04 边沁无利息机制）：
    # - 04 边沁（no_interest=True）：机制不产存款利息，严禁白白死攒 25 块，有钱积极转战力（keep_reserve=0）；
    # - 危急求生期 (urgent_power_gap=True)：降档至最多保 10 线索（<=12 直接 0），优先把钱转化为即时乘算/倍率战力；
    # - 常规期：25 以上死守 25 满息线；5~24 守住当前 5 倍数阶梯。
    no_interest = st.character_index == 4
    effective_keep_interest = bool(keep_interest) and not no_interest
    if no_interest:
        keep_reserve = 0
    elif urgent_power_gap:
        keep_reserve = 10 if budget >= 15 else 0
    elif budget >= 25:
        keep_reserve = 25
    elif budget >= 10 or (budget >= 5 and st.informants_used >= 1):
        keep_reserve = (budget // 5) * 5
    else:
        keep_reserve = 0

    def rate(offer: ShopOffer, current: TableState) -> ScoredOffer:
        score, reason = _score_single_offer(
            offer, current, keep_interest=effective_keep_interest and not urgent_power_gap, budget=budget,
        )
        return ScoredOffer(offer, score, score / max(1, int(offer.price)), reason, False)

    def can_buy(item: ScoredOffer, kind: str, rem_clues: int, inf_used: int, wax_used: int) -> bool:
        off = item.offer
        if off.sold_out or off.price <= 0 or off.price > rem_clues:
            return False
        # 危急求生期 (urgent_power_gap)：宁缺毋滥！绝不把救命线索浪费在低效白板或普通消耗品上，
        # 只买真正能扭转战局的高分核心知情者/强力主攻饮品/T1倍率火漆，其余留钱直接刷新找乘算神卡！
        min_buy_score = 10.0 if urgent_power_gap else 4.5
        if item.score < min_buy_score:
            return False
        if kind == "informant" and inf_used >= st.informants_cap:
            return False
        if kind == "wax" and wax_used >= st.wax_cap:
            return False
        if urgent_power_gap and kind == "wax" and item.score < 13.5:
            return False

        after_clues = rem_clues - off.price
        is_wax_clue_double = kind == "wax" and any(kw in off.text for kw in ("线索数量加倍", "线索加倍", "线索翻倍"))

        # 保息模式下，即使前面破例买了核心知情者，后续剩余资金也必须动态守住当前 5 倍数利息线，
        # 且当余额已跌破 15 线索（知情者未满槽）时绝不再顺手买消耗型火漆把余额花干！
        if effective_keep_interest and not urgent_power_gap:
            if kind == "wax" and not is_wax_clue_double and rem_clues < 15 and inf_used < st.informants_cap:
                return False
            if rem_clues >= 25:
                step_reserve = 25
            elif rem_clues >= 10 or (rem_clues >= 5 and inf_used >= 1):
                step_reserve = (rem_clues // 5) * 5
            else:
                step_reserve = 0
        else:
            step_reserve = keep_reserve

        # 跌破经济利息底线时，严格把关：
        # - 火漆印章（wax）严禁花破利息线（仅允许用 25 满息或当前档位以上的盈余零钱买，或线索翻倍神漆）；
        # - 知情者：T0/T1 核心卡（score >= 13.5，危急期放宽至 >= 10.0）或前 2 张起步常驻战力允许破例立战力；
        # - 常用饮品：仅廉价顶级常用主攻汽水（同花/三二互证且 <=4 线索，危急期放宽至 score >= 9.0）允许破例。
        if step_reserve > 0 and rem_clues >= step_reserve and after_clues < step_reserve:
            inf_thresh = 10.0 if urgent_power_gap else (13.5 if keep_interest else 11.5)
            drink_thresh = 9.0 if urgent_power_gap else 11.5
            return (
                (kind == "informant" and item.score >= inf_thresh)
                or (kind == "informant" and inf_used == 0 and item.score >= 5.5)
                or (kind == "informant" and inf_used < 2 and item.score >= 7.0)
                or (kind == "drink" and item.score >= drink_thresh and off.price <= 4)
                or (is_wax_clue_double and rem_clues >= 12)
            )
        return True

    def together(plan: tuple[ScoredOffer, ...]) -> tuple[ScoredOffer, ...]:
        """比较同页联动。只有整组实际买得起才会提交，不挪用下一页的槽位或余额。"""
        if len(plan) < 2 or len(plan) + st.informants_used > st.informants_cap:
            return plan
        if sum(item.offer.price for item in plan) > budget:
            return plan
        additions = [parse_informant_effect(item.offer.name, item.offer.text) for item in plan]
        if not any(e.hand_rule for e in additions):
            return plan
        combined = []
        for i, item in enumerate(plan):
            probe = replace(st, informants=[*st.informants, *additions[:i], *additions[i+1:]])
            combined.append(rate(item.offer, probe))
        # 先拿改变判型的卡，避免其余商品在单独看时不生效。
        return tuple(item for _, item in sorted(zip(additions, combined), key=lambda pair: not pair[0].hand_rule))

    # 一页最多四张卡，每个品类至多比较 16 个子集。每次购买前都重算余额、利息阶梯与槽位。
    def plan_key(plan: tuple[ScoredOffer, ...], kind: str, current: TableState) -> tuple[float, float, int]:
        probe = replace(
            current, hand_levels=current.hand_levels.copy(), hand_bonus_rumor=current.hand_bonus_rumor.copy(),
            hand_bonus_cred=current.hand_bonus_cred.copy(),
        )
        core = value = 0.0
        slots = set()
        chosen_effects = []
        for item in plan:
            off = item.offer
            if off.slot_index in slots or not can_buy(item, kind, probe.clues, probe.informants_used, probe.wax_used):
                return -1.0, 0.0, 0
            slots.add(off.slot_index)
            probe.clues -= off.price
            value += _drink_value(off, item.score, probe) if kind == "drink" else item.score
            if kind == "informant":
                probe.informants_used += 1
                priority = item.score
                if compare_power:
                    eff = parse_informant_effect(off.name, off.text)
                    if eff.is_recognized and (not eff.conditional_uncertain or eff.condition):
                        gain = _shop_strength(current, (*chosen_effects, eff)) - _shop_strength(current, chosen_effects)
                        chosen_effects.append(eff)
                        # 末手可预留最强组合，按随机手牌轮流触发会低估这个可控的倍率。
                        floor = 1.0 if eff.condition == "last_play" else 0.60
                        priority = max(floor * item.score, 0.55 * item.score + 19.0 * gain)
                        value += priority - item.score
                if priority >= 20:
                    core += priority
            elif kind == "wax":
                probe.wax_used += 1
        # 先保住核心知情者，其次比较同类组合总收益，收益相同优先省钱。
        return core, value, probe.clues

    buy_order: list[ShopOffer] = []
    current = replace(st, clues=budget, informants=list(st.informants))
    scored = [rate(offer, current) for offer in offers]
    for kind in ("informant", "drink", "wax"):
        options = []
        for i, item in enumerate(scored):
            if _shop_kind(item.offer) != kind or any(item.offer.slot_index == o.slot_index for o in buy_order):
                continue
            if kind == "drink" and current.informants_used > st.informants_used:
                # 本页刚买的知情者也会影响配套饮品，推演期间不改写真实牌桌。
                item = scored[i] = rate(item.offer, current)
            options.append(item)
        if not options:
            continue
        eligible = [i for i in options if can_buy(i, kind, current.clues, current.informants_used, current.wax_used)]
        compare_power = kind == "informant" and len(eligible) > 1 and (
            current.informants_cap - current.informants_used < len(eligible)
            or sum(i.offer.price for i in eligible) > current.clues
        )
        options.sort(key=lambda item: (item.score, item.value_per_clue), reverse=True)
        plans = (plan for size in range(min(4, len(options)) + 1) for plan in itertools.combinations(options, size))
        if kind == "informant":
            plans = (together(plan) for plan in plans)
        best = max(plans, key=lambda plan: plan_key(plan, kind, current))
        for item in best:
            off = item.offer
            buy_order.append(off)
            current.clues -= off.price
            if kind == "informant":
                current.informants_used += 1
                current.informants.append(parse_informant_effect(off.name, off.text))
                if len(best) >= 2:
                    scored[next(i for i, s in enumerate(scored) if s.offer is off)] = item
            elif kind == "wax":
                current.wax_used += 1

    final_scored = tuple(replace(s, recommended=s.offer in buy_order) for s in scored)
    rem_clues = current.clues
    inf_used = current.informants_used
    expected_interest = 0 if no_interest else _interest_for_clues(rem_clues)
    owned_xmult_cnt = sum(1 for e in st.informants if e.mult_cred > 1.0)
    bought_core_inf = inf_used > st.informants_used
    # 智能刷新找核心知情者：
    # - 危急求生期 (urgent_power_gap=True)：只要本页没买到核心知情者、还有空槽或乘算不足 2 张、且余钱够刷新+买卡，立刻刷新！
    # - 04 边沁无利息期 (no_interest=True)：无利息可吃，余额够刷新+买卡 (>= reroll_cost + 8) 且未买到知情者时直接刷新找核心卡！
    # - 常规保息期：绝不在低存款时乱刷新把钱刷干；仅当 >=25 满息 + 刷新费 + 买卡余钱且有空槽时才刷新。
    if urgent_power_gap:
        should_reroll = (
            not bought_core_inf
            and rem_clues >= reroll_cost + 6
            and (inf_used < st.informants_cap or owned_xmult_cnt < 2)
        )
    elif no_interest:
        should_reroll = (
            not bought_core_inf
            and rem_clues >= reroll_cost + 8
            and (inf_used < st.informants_cap or owned_xmult_cnt < 2)
        )
    elif effective_keep_interest:
        should_reroll = (
            not buy_order
            and rem_clues >= 25 + reroll_cost + 8
            and inf_used < st.informants_cap
        )
    else:
        should_reroll = (
            not buy_order
            and rem_clues >= 18 + reroll_cost
            and (inf_used < st.informants_cap or owned_xmult_cnt < 2)
        )

    if buy_order:
        names = " → ".join(o.name for o in buy_order)
        tag = "[危急破息] " if urgent_power_gap else ""
        summary = f"{tag}建议购入：{names}（预计剩余 {rem_clues} 线索，利息 +{expected_interest}）"
    elif urgent_power_gap and should_reroll:
        summary = f"[危急求生] 战力告急且缺乘算卡，建议刷新寻找核心知情者（当前 {rem_clues} 线索）"
    elif keep_reserve > 0 and budget >= 5:
        summary = f"暂不购买，保留 {budget} 线索吃利息 +{expected_interest}"
    else:
        summary = "当前商品性价比偏低，建议直接下一回合"

    return ShopRecommendation(
        buy_order=tuple(buy_order),
        scored_offers=final_scored,
        keep_reserve=keep_reserve,
        expected_interest=expected_interest,
        should_reroll=should_reroll,
        reason=summary,
    )


def find_shop_swap_upgrade(
    offers: Sequence[ShopOffer],
    clues: int,
    state: TableState,
    *,
    min_offer_score: float = 13.5,
) -> tuple[ShopOffer, float] | None:
    """检查商店是否存在值得「卖旧换新（卖低权重过渡卡 -> 买高权重核心卡）」的知情者候选。

    触发条件：
    1. 商店里存在未售罄的知情者，且假定空出 1 个槽位时其评分 ``>= min_offer_score``（T0/T1 高权重卡）；
    2. 当前知情者已满槽（``informants_used >= informants_cap``）且 ``clues + 2 >= price``（卖旧卡回血后够买），
       或槽位未满但面对 T0 神卡（``score >= 22.0``）仅差 1~3 线索买不起（卖 1 张过渡卡回血即可拿下）。
    返回权重最高的 ``(ShopOffer, score)``，无合适上位替代则返回 ``None``。
    """
    if state.informants_used <= 0 or state.informants_cap <= 0:
        return None
    is_full = state.informants_used >= state.informants_cap
    # 构造“假设卖掉 1 张旧卡腾出 1 槽”的临时状态，用同一套权重标准给新卡打真实分
    probe_state = TableState(
        my_score=state.my_score,
        target_score=state.target_score,
        round_index=state.round_index,
        total_rounds=state.total_rounds,
        clues=max(int(clues), int(clues) + 3),
        informants_used=max(0, state.informants_used - 1),
        informants_cap=state.informants_cap,
        wax_used=state.wax_used,
        wax_cap=state.wax_cap,
        character_index=state.character_index,
        hand_levels=dict(state.hand_levels),
        hand_bonus_rumor=dict(state.hand_bonus_rumor),
        hand_bonus_cred=dict(state.hand_bonus_cred),
        informants=list(state.informants),
    )

    best: tuple[ShopOffer, float] | None = None
    for off in offers:
        if off.sold_out or off.price <= 0:
            continue
        kind = off.kind if off.kind != "unknown" else classify_shop_offer_kind(off.name, off.text)
        if kind != "informant":
            continue
        sc, _ = _score_single_offer(off, probe_state, keep_interest=False, budget=max(0, int(clues)) + 3)
        if sc < min_offer_score:
            continue
        can_afford_with_sell = (int(clues) + 2) >= off.price
        need_sell_for_slot = is_full and can_afford_with_sell
        need_sell_for_cash = (
            not is_full
            and sc >= 22.0
            and state.informants_used >= 2
            and int(clues) < off.price <= int(clues) + 3
        )
        if not (need_sell_for_slot or need_sell_for_cash):
            continue
        if best is None or sc > best[1]:
            best = (off, sc)
    return best


def should_sell_for_shop_upgrade(
    owned_effect: InformantEffect,
    owned_rarity: str,
    new_offer_score: float,
    *,
    min_gain: float = 6.0,
) -> tuple[bool, float]:
    """判定某张在场旧知情者是否可为了商店里的更高权重知情者而出售换代，返回 ``(可卖, 旧卡保留分)``。"""
    if "宿命" in owned_effect.raw_text or "无法卖出" in owned_effect.raw_text:
        return False, 999.0
    owned_val = score_owned_informant(owned_effect, rarity_text=owned_rarity)
    # 明确上位替代（新卡权重至少高出旧卡 min_gain 分），即可果断卖弱换强！
    return (float(new_offer_score) >= owned_val + float(min_gain)), owned_val
