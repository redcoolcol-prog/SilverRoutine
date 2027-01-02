"""「红藤秘弈」毫秒级算牌、弃牌期望决策与商店购买参谋。"""

from __future__ import annotations

import itertools
import math
import random
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from svhp.activities.redvine.rules import (
    HAND_FREQUENCY_WEIGHT,
    HAND_TYPE_NAMES_ZH,
    HARD_UNRELIABLE_HANDS,
    Card,
    DeckTracker,
    InformantEffect,
    ScoreBreakdown,
    ShopOffer,
    StrategyDirective,
    TableState,
    _match_hand_keyword,
    classify_shop_offer_kind,
    effective_xmult_score,
    informant_order_priority,
    informant_role_tag,
    parse_drink_upgrade,
    parse_informant_effect,
    rank_label,
    score_hand,
    score_owned_informant,
)

# 浮窗与状态栏推荐牌显示风格：牌序+花色点数 / 仅花色点数 / 仅简洁点数(Q A J) / 仅槽位牌序
ADVISOR_DISPLAY_MODES: tuple[str, ...] = ("both", "card", "rank", "slot")


@dataclass(frozen=True)
class PlayCandidate:
    """一组可打出的手牌候选及其得分估算（含留手触发倍率有效分）。"""

    indices: tuple[int, ...]
    cards: tuple[Card, ...]
    breakdown: ScoreBreakdown
    effective_score: int = 0
    hold_mult: float = 1.0

    def __post_init__(self) -> None:
        if self.effective_score <= 0:
            object.__setattr__(self, "effective_score", int(self.breakdown.total_score))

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
            prob_pct = int(round(self.discard_draw_prob * 100))
            return f"推荐弃牌 {target} · {self.hand_name} (成牌率 {prob_pct}%)"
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


@dataclass(frozen=True)
class DeterministicShopPlan:
    """一体化本地确定性商店决策结果（零 LLM 依赖，直接覆盖卖卡腾位/凑钱、买卡、刷新与流派指令）。"""

    sell_owned_slots: tuple[int, ...] = ()  # 0-based 在场知情者槽位
    buy_slots: tuple[int, ...] = ()  # 0-based 商店槽位，按推荐购买顺位
    should_reroll: bool = False
    directive: StrategyDirective = field(default_factory=StrategyDirective)
    reason: str = ""
    diag: str = ""
    elapsed_ms: float = 0.0


def synthesize_strategy_directive(
    state: TableState,
    owned_informants: Sequence[InformantEffect] = (),
    *,
    observed_hand_avgs: Mapping[str, int] | None = None,
    deck_suit_counts: Mapping[str, int] | None = None,
) -> StrategyDirective:
    """基于在场知情者、饮品升级、实测牌型均分与角色机制，确定性推导本局流派指令（零 LLM 依赖）。"""
    infs = list(owned_informants) if owned_informants else list(state.informants)
    active = [e for e in infs if not e.conditional_uncertain]

    has_four_suits = any(
        e.condition_tag == "all_four_suits" and (e.mult_cred > 1.0 or e.add_cred > 0.0 or e.add_rumor > 0)
        for e in active
    )
    has_flush_core = any(e.required_hand == "flush" and e.mult_cred > 1.0 for e in active)
    has_suit_merge = any("视作同花色" in e.raw_text or "同盟" in e.name for e in infs)
    has_wax_collector = any("火漆收藏家" in e.name or ("每使用" in e.raw_text and "火漆" in e.raw_text) for e in infs)
    forbid_flush = has_four_suits and not has_flush_core

    hand_weights: dict[str, float] = {}

    def _add_hw(ht: str, w: float) -> None:
        if ht in HARD_UNRELIABLE_HANDS and not any(e.required_hand == ht for e in active):
            return
        if forbid_flush and ht in ("flush", "straight_flush", "flush_house", "flush_five"):
            return
        hand_weights[ht] = hand_weights.get(ht, 0.0) + w

    # 1) 在场知情者显式牌型要求权重最高
    for e in active:
        if e.required_hand:
            tier_w = 5.0 if e.mult_cred > 1.0 else (2.5 if e.add_cred > 0 or e.add_rumor > 0 else 1.0)
            _add_hw(e.required_hand, tier_w)
            if e.required_hand == "three_of_a_kind":
                _add_hw("full_house", tier_w * 0.65)
            elif e.required_hand == "two_pair":
                _add_hw("full_house", tier_w * 0.55)
    if forbid_flush:
        _add_hw("straight", 3.2)
        _add_hw("full_house", 3.0)
        _add_hw("two_pair", 2.4)

    # 2) 饮品已升等级强化方向
    for ht, lvl in state.hand_levels.items():
        if lvl > 1:
            _add_hw(ht, 1.4 * float(lvl - 1))
    for ht, br in state.hand_bonus_rumor.items():
        if br > 0:
            _add_hw(ht, 1.2)
    for ht, bc in state.hand_bonus_cred.items():
        if bc > 0:
            _add_hw(ht, 1.2)

    # 3) 实机已实测高分牌型（自动锁定实测核弹牌型，例如两对≈3900）
    if observed_hand_avgs:
        ranked_obs = sorted(
            ((ht, int(v)) for ht, v in observed_hand_avgs.items() if int(v) > 0),
            key=lambda x: x[1],
            reverse=True,
        )
        if ranked_obs:
            top_ht, top_val = ranked_obs[0]
            _add_hw(top_ht, 3.8)
            for ht, val in ranked_obs[1:3]:
                if val >= top_val * 0.55:
                    _add_hw(ht, 2.0)

    # 4) 角色与规则破壁特性（06 库拉蒂月羽双花色 / 同盟合并花色）
    if (state.character_index == 6 or has_suit_merge) and not forbid_flush:
        _add_hw("flush", 3.8)
        _add_hw("full_house", 2.2)

    # 兜底常用高上限牌型
    if not hand_weights:
        if state.character_index == 6:
            hand_weights = {"flush": 3.0, "full_house": 2.0}
        else:
            hand_weights = {"full_house": 2.5, "straight": 2.2, "flush": 2.0, "two_pair": 1.6}

    target_hands = tuple(
        ht for ht, _ in sorted(hand_weights.items(), key=lambda x: x[1], reverse=True)[:3]
    )

    # 目标花色
    target_suit: str | None = None
    if not forbid_flush:
        suit_votes = [
            e.required_suit
            for e in active
            if e.required_suit and (e.mult_cred > 1.0 or e.add_cred > 0.0 or e.add_rumor > 0)
        ]
        if len(set(suit_votes)) == 1:
            target_suit = suit_votes[0]
        elif deck_suit_counts and "flush" in target_hands and state.character_index != 6:
            ranked_s = sorted(deck_suit_counts.items(), key=lambda x: x[1], reverse=True)
            if len(ranked_s) >= 2 and ranked_s[0][1] >= ranked_s[1][1] + 4:
                target_suit = ranked_s[0][0]

    # 仅由真实知情者驱动 prefer_ranks / hold_ranks（绝不凭空乱填干扰弃牌）
    pref_ranks: set[int] = set()
    hold_ranks: set[int] = set()
    for e in active:
        if e.required_ranks:
            pref_ranks.update(e.required_ranks)
        if e.face_only:
            pref_ranks.update((11, 12, 13))
        if e.condition_tag == "held_rank" and e.hold_trigger_ranks:
            hold_ranks.update(e.hold_trigger_ranks)
        elif e.condition_tag == "held_face":
            hold_ranks.update((11, 12, 13))
    if state.character_index == 3:
        pref_ranks.difference_update({11, 12, 13})
        hold_ranks.difference_update({11, 12, 13})

    prefer_zero_discard = any(
        e.condition_tag == "zero_discards" and (e.mult_cred > 1.0 or e.add_cred > 0.0)
        for e in active
    )

    if has_wax_collector:
        wax_priority = "wax_collector"
    elif "flush" in target_hands and not forbid_flush:
        wax_priority = "suit_convert"
    else:
        wax_priority = "play_buff"

    # 生成简洁可读流派名
    xmult_eff = effective_xmult_score(infs)
    tag_suffix = "乘算" if xmult_eff >= 1.0 else "加算"
    if forbid_flush:
        archetype = f"四花色{HAND_TYPE_NAMES_ZH.get(target_hands[0], '顺子')}{tag_suffix}"
    elif state.character_index == 6 and "flush" in target_hands:
        archetype = f"月羽同花{tag_suffix}"
    elif target_hands:
        head_zh = "/".join(HAND_TYPE_NAMES_ZH.get(h, h) for h in target_hands[:2])
        archetype = f"{head_zh}{tag_suffix}"
    else:
        archetype = f"均衡{tag_suffix}"

    return StrategyDirective(
        archetype=archetype,
        target_hands=target_hands,
        target_suit=target_suit,
        prefer_ranks=tuple(sorted(pref_ranks)),
        hold_ranks=tuple(sorted(hold_ranks)),
        prefer_zero_discard=prefer_zero_discard,
        wax_priority=wax_priority,
    )


_EVEN_RANKS: frozenset[int] = frozenset({2, 4, 6, 8, 10})
_ODD_RANKS: frozenset[int] = frozenset({3, 5, 7, 9, 14})


@dataclass(frozen=True)
class _SynergyProfile:
    """融合在场已知情者显式条件与 AI StrategyDirective 后的牌桌协同画像。"""

    forbid_flush: bool = False
    target_hands: frozenset[str] = frozenset()
    target_suit: str | None = None
    prefer_ranks: frozenset[int] = frozenset()
    hold_ranks: frozenset[int] = frozenset()
    prefer_parity: str | None = None  # "even" | "odd" | None


def _build_synergy_profile(
    informants: Sequence[InformantEffect],
    directive: StrategyDirective | None,
) -> _SynergyProfile:
    """把在场已知情者的显式触发要求（四花色/奇偶/人头/指定牌型）自然融入算牌与弃牌保留权重。"""
    active = [e for e in informants if not e.conditional_uncertain]
    has_four_suits = any(
        e.condition_tag == "all_four_suits" and (e.mult_cred > 1.0 or e.add_cred > 0.0 or e.add_rumor > 0)
        for e in active
    )
    has_flush_core = any(e.required_hand == "flush" and e.mult_cred > 1.0 for e in active)
    forbid_flush = has_four_suits and not has_flush_core

    hands: set[str] = set(directive.target_hands) if directive is not None else set()
    for e in active:
        if e.required_hand and (e.mult_cred > 1.0 or e.add_cred > 0.0 or e.add_rumor > 0):
            hands.add(e.required_hand)
    if forbid_flush:
        hands.difference_update({"flush", "straight_flush", "flush_house", "flush_five"})
        if not hands:
            hands.update({"straight", "full_house", "two_pair"})

    target_suit: str | None = None if forbid_flush else (directive.target_suit if directive is not None else None)
    if target_suit is None and not forbid_flush:
        suit_votes = [
            e.required_suit
            for e in active
            if e.required_suit and (e.mult_cred > 1.0 or e.add_cred > 0.0 or e.add_rumor > 0)
        ]
        if len(set(suit_votes)) == 1:
            target_suit = suit_votes[0]

    pref_ranks: set[int] = set(directive.prefer_ranks) if directive is not None else set()
    hold_ranks: set[int] = set(directive.hold_ranks) if directive is not None else set()
    parities: set[str] = set()
    for e in active:
        if e.required_ranks:
            pref_ranks.update(e.required_ranks)
        if e.face_only:
            pref_ranks.update((11, 12, 13))
        if e.condition_tag == "held_rank" and e.hold_trigger_ranks:
            hold_ranks.update(e.hold_trigger_ranks)
        elif e.condition_tag == "held_face":
            hold_ranks.update((11, 12, 13))
        if e.parity in ("even", "odd") and (e.mult_cred > 1.0 or e.add_cred > 0.0 or e.add_rumor > 0):
            parities.add(e.parity)

    prefer_parity = next(iter(parities)) if len(parities) == 1 else None
    return _SynergyProfile(
        forbid_flush=forbid_flush,
        target_hands=frozenset(hands),
        target_suit=target_suit,
        prefer_ranks=frozenset(pref_ranks),
        hold_ranks=frozenset(hold_ranks),
        prefer_parity=prefer_parity,
    )


def _card_matches_parity(card: Card, parity: str | None) -> bool:
    if card.is_stone or parity not in ("even", "odd"):
        return False
    return card.rank in (_EVEN_RANKS if parity == "even" else _ODD_RANKS)


def _missed_core_xmult(
    play_cards: Sequence[Card],
    breakdown: ScoreBreakdown,
    state: TableState,
    informants: Sequence[InformantEffect],
) -> bool:
    """判断本手出牌是否未触发在场某张带明确条件的独立乘算核心（如四花色「博爱」、特定牌型/花色/点数乘算核）。"""
    for eff in informants:
        if eff.conditional_uncertain or eff.mult_cred <= 1.0:
            continue
        has_play_condition = (
            eff.condition_tag == "all_four_suits"
            or eff.required_hand is not None
            or eff.required_suit is not None
            or bool(eff.required_ranks)
            or eff.face_only
            or eff.parity is not None
        )
        if not has_play_condition:
            continue
        state_ok = eff.matches_state(state, breakdown.scoring_cards)
        hand_ok = eff.matches_hand(breakdown.hand_type, play_cards)
        card_cond = bool(eff.required_suit or eff.required_ranks or eff.face_only or eff.parity)
        card_ok = (not card_cond) or any(eff.matches_card(c) for c in breakdown.scoring_cards)
        if not (state_ok and hand_ok and card_ok):
            return True
    return False


def _best_play_from_hand(
    hand: Sequence[Card],
    state: TableState,
    informants: Sequence[InformantEffect] | None = None,
    *,
    top_k: int = 3,
    hold_indices: set[int] | None = None,
    prefer_play_indices: set[int] | None = None,
    directive: StrategyDirective | None = None,
) -> tuple[PlayCandidate | None, list[PlayCandidate]]:
    """枚举手牌 1~5 张全部组合，结合留手触发倍率（蛰伏 ×1.5 与 AI 编译留手知情者）与战略偏好返回最优与前 K 名候选。"""
    n = len(hand)
    if n == 0:
        return None, []
    max_k = min(5, n)
    hold_set = hold_indices or set()
    pref_set = prefer_play_indices or set()
    inf_list = informants if informants is not None else state.informants
    hold_effects = [
        eff
        for eff in inf_list
        if not eff.conditional_uncertain
        and eff.hold_trigger_mult > 1.0
        and eff.condition_tag in ("held_rank", "held_face")
    ]
    synergy = _build_synergy_profile(inf_list, directive)
    dir_hands = synergy.target_hands
    dir_suit = synergy.target_suit
    dir_hold_ranks = synergy.hold_ranks
    dir_pref_ranks = synergy.prefer_ranks

    best: PlayCandidate | None = None
    best_key: tuple[int, int, int, int, int] | None = None
    top: list[tuple[tuple[int, int, int, int, int], PlayCandidate]] = []
    for k in range(1, max_k + 1):
        for idxs in itertools.combinations(range(n), k):
            cards = tuple(hand[i] for i in idxs)
            bd = score_hand(cards, state, informants=informants)
            idx_set = set(idxs)
            # 留在手牌中未打出的蛰伏/留手倍率牌 + AI 编译的留手触发知情者（如留手 K ×1.5）
            kept_mult = 1.0
            kept_dir_hold = 0
            for j in range(n):
                if j in idx_set:
                    continue
                cj = hand[j]
                hm = cj.hold_mult if cj.hold_mult > 1.0 else (1.5 if j in hold_set else 1.0)
                kept_mult *= hm
                if not cj.is_stone:
                    for heff in hold_effects:
                        if heff.condition_tag == "held_face" and cj.is_face:
                            kept_mult *= heff.hold_trigger_mult
                        elif heff.condition_tag == "held_rank" and cj.rank in heff.hold_trigger_ranks:
                            kept_mult *= heff.hold_trigger_mult
                    if cj.rank in dir_hold_ranks:
                        kept_dir_hold += 1

            eff_score = int(round(bd.total_score * kept_mult))
            pref_hit = sum(1 for i in idxs if i in pref_set)
            # 战略与知情者协同契合度：相近分数时向在场核心条件倾斜，绝不颠覆明显更高分或斩杀牌
            strat_bias = 0
            if bd.hand_type in dir_hands:
                strat_bias += 2
            if dir_suit and all((not c.is_stone and c.suit == dir_suit) for c in bd.scoring_cards):
                strat_bias += 1
            if dir_pref_ranks:
                strat_bias += sum(1 for c in bd.scoring_cards if not c.is_stone and c.rank in dir_pref_ranks)
            if synergy.prefer_parity:
                strat_bias += sum(1 for c in bd.scoring_cards if _card_matches_parity(c, synergy.prefer_parity))
            if synergy.forbid_flush and len({c.suit for c in bd.scoring_cards if not c.is_stone}) >= 4:
                strat_bias += 2
            strat_bias += kept_dir_hold

            key = (eff_score, pref_hit, strat_bias, -len(cards), sum(c.chip_value for c in cards))
            cand = PlayCandidate(
                indices=idxs,
                cards=cards,
                breakdown=bd,
                effective_score=eff_score,
                hold_mult=round(kept_mult, 4),
            )
            if best_key is None or key > best_key:
                best_key = key
                best = cand
            top.append((key, cand))
    top.sort(key=lambda item: item[0], reverse=True)
    # 按牌型去重取多样化候选（避免同一对子不同垫牌霸占前 3 席，让 AI 清楚看到两对/葫芦/同花/顺子等不同牌型的真实算分）
    limit = max(1, int(top_k))
    diverse: list[PlayCandidate] = []
    seen_types: set[str] = set()
    for _, cand in top:
        ht = cand.breakdown.hand_type
        if ht not in seen_types:
            seen_types.add(ht)
            diverse.append(cand)
            if len(diverse) >= limit:
                break
    if len(diverse) < limit:
        picked_idxs = {c.indices for c in diverse}
        for _, cand in top:
            if cand.indices not in picked_idxs:
                picked_idxs.add(cand.indices)
                diverse.append(cand)
                if len(diverse) >= limit:
                    break
    return best, diverse


def _cand_sort_key(cand: PlayCandidate) -> tuple[int, int, int]:
    """同分优先选择牌数更少（省好牌）或核心牌更大的出法。"""
    return (
        int(cand.breakdown.total_score),
        -len(cand.cards),
        sum(c.rank for c in cand.cards),
    )


def _hypergeom_at_least(pop: int, successes: int, draws: int, need: int) -> float:
    """计算超几何分布 P(X >= need)，用于冲同花/四条/葫芦精准成牌概率。"""
    if need <= 0:
        return 1.0
    if draws < need or successes < need or pop < draws:
        return 0.0
    total = math.comb(pop, draws)
    if total <= 0:
        return 0.0
    prob = 0.0
    max_x = min(draws, successes)
    for x in range(need, max_x + 1):
        if pop - successes >= draws - x:
            prob += math.comb(successes, x) * math.comb(pop - successes, draws - x)
    return prob / total


def _quick_eval_score(cards: Sequence[Card], state: TableState, informants: Sequence[InformantEffect] | None) -> int:
    """在弃牌模拟时快速评估一组手牌的最高成牌得分（正确剥离并附带无面混沌牌 +50 传闻，绝不把混沌牌错当常规牌凑同花）。"""
    if not cards:
        return 0
    regular = [c for c in cards if not c.is_stone]
    stones = tuple(c for c in cards if c.is_stone)
    if not regular:
        return score_hand(stones[:5], state, informants=informants).total_score

    # 加速策略：先检查同花、顺子、葫芦/四条/三条/两对/成对的代表性常规子集
    candidates: list[tuple[Card, ...]] = []
    # 同花/同花顺/同花葫芦/同花五条候选
    by_suit: dict[str, list[Card]] = {}
    for c in regular:
        by_suit.setdefault(c.suit, []).append(c)
    for grp in by_suit.values():
        if len(grp) >= 5:
            candidates.append(tuple(sorted(grp, key=lambda x: x.rank, reverse=True)[:5]))
            # 同花组内检查同花五条 / 同花葫芦 / 同花顺
            g_by_rank: dict[int, list[Card]] = {}
            for c in grp:
                g_by_rank.setdefault(c.rank, []).append(c)
            g_groups = sorted(g_by_rank.values(), key=lambda g: (len(g), g[0].rank), reverse=True)
            if len(g_groups[0]) >= 5:
                candidates.append(tuple(g_groups[0][:5]))
            if len(g_groups) >= 2 and len(g_groups[0]) >= 3 and len(g_groups[1]) >= 2:
                candidates.append(tuple(g_groups[0][:3] + g_groups[1][:2]))
            g_uniq = {c.rank: c for c in grp}
            g_ranks = sorted(g_uniq)
            if len(g_ranks) >= 5:
                for i in range(len(g_ranks) - 4):
                    w5 = g_ranks[i : i + 5]
                    if w5[-1] - w5[0] == 4:
                        candidates.append(tuple(g_uniq[r] for r in w5))
                if {14, 2, 3, 4, 5}.issubset(g_uniq):
                    candidates.append(tuple(g_uniq[r] for r in (2, 3, 4, 5, 14)))
    # 同点组合（五条/四条/三二互补/三条/两对/成对/单牌）
    inf_list = informants if informants is not None else state.informants
    want_four_suits = any(not e.conditional_uncertain and e.condition_tag == "all_four_suits" for e in inf_list)

    by_rank: dict[int, list[Card]] = {}
    for c in regular:
        by_rank.setdefault(c.rank, []).append(c)
    rank_groups = sorted(by_rank.values(), key=lambda g: (len(g), g[0].rank), reverse=True)
    if rank_groups:
        top1 = rank_groups[0]
        if len(top1) >= 5:
            candidates.append(tuple(top1[:5]))
        if len(top1) >= 4:
            candidates.append(tuple(top1[:4]))
        if len(rank_groups) >= 2 and len(top1) >= 3 and len(rank_groups[1]) >= 2:
            if want_four_suits and (len(top1) > 3 or len(rank_groups[1]) > 2):
                best_fh = max(
                    (
                        tuple(g1) + tuple(g2)
                        for g1 in itertools.combinations(top1, 3)
                        for g2 in itertools.combinations(rank_groups[1], 2)
                    ),
                    key=lambda combo: len({c.suit for c in combo}),
                )
                candidates.append(best_fh)
            else:
                candidates.append(tuple(top1[:3] + rank_groups[1][:2]))
        if len(top1) >= 3:
            candidates.append(tuple(top1[:3]))
        if len(rank_groups) >= 2 and len(top1) >= 2 and len(rank_groups[1]) >= 2:
            if want_four_suits and (len(top1) > 2 or len(rank_groups[1]) > 2):
                best_tp = max(
                    (
                        tuple(g1) + tuple(g2)
                        for g1 in itertools.combinations(top1, 2)
                        for g2 in itertools.combinations(rank_groups[1], 2)
                    ),
                    key=lambda combo: len({c.suit for c in combo}),
                )
                candidates.append(best_tp)
            else:
                candidates.append(tuple(top1[:2] + rank_groups[1][:2]))
        if len(top1) >= 2:
            candidates.append(tuple(top1[:2]))
        candidates.append((max(regular, key=lambda x: x.rank),))
    # 顺子候选（持有四花色核心时，同点数多花色贪心选满 4 花色，避免低估弃牌冲四花色顺子的爆发期望）
    uniq_ranks = sorted(by_rank)
    if len(uniq_ranks) >= 5:
        def _pick_straight_combo(win_ranks: Sequence[int]) -> tuple[Card, ...]:
            if not want_four_suits:
                return tuple(by_rank[r][0] for r in win_ranks)
            # 先按可选张数从少到多贪心覆盖缺失花色，尽可能凑齐 4 花色
            ordered_r = sorted(win_ranks, key=lambda r: len(by_rank[r]))
            chosen: dict[int, Card] = {}
            seen_suits: set[str] = set()
            for r in ordered_r:
                opts = by_rank[r]
                pick = next((c for c in opts if c.suit not in seen_suits), opts[0])
                chosen[r] = pick
                seen_suits.add(pick.suit)
            return tuple(chosen[r] for r in win_ranks)

        for i in range(len(uniq_ranks) - 4):
            window = uniq_ranks[i : i + 5]
            if window[-1] - window[0] == 4:
                candidates.append(_pick_straight_combo(window))
        if {14, 2, 3, 4, 5}.issubset(by_rank):
            candidates.append(_pick_straight_combo((2, 3, 4, 5, 14)))

    best_score = 0
    for combo in candidates:
        full_combo = combo + stones[: 5 - len(combo)] if (stones and len(combo) < 5) else combo
        sc = score_hand(full_combo, state, informants=informants).total_score
        if sc > best_score:
            best_score = sc
    return best_score


def _evaluate_discard_options(
    hand: Sequence[Card],
    remaining_deck: Sequence[Card],
    state: TableState,
    informants: Sequence[InformantEffect] | None,
    *,
    samples: int = 36,
    protected_indices: set[int] | None = None,
    directive: StrategyDirective | None = None,
) -> tuple[tuple[int, ...], str, float, float] | None:
    """生成高价值弃牌骨架并结合剩余牌库计算期望得分与成牌率（自动避开刚贴过火漆强化、混沌增强牌与 AI 流派核心）。

    返回 (弃牌下标, 目标方向中文名, 成牌率, 预期弃牌后得分)。
    """
    n = len(hand)
    if n < 2 or not remaining_deck:
        return None

    protected = set(protected_indices or ())
    inf_list = informants if informants is not None else state.informants
    synergy = _build_synergy_profile(inf_list, directive)
    dir_suit = synergy.target_suit
    dir_hands = synergy.target_hands
    # 仅真实硬资产（火漆保护、混沌增强、留手倍率牌、在场确实存在留手触发知情者的留手点数）才锁进硬 protected；
    # AI 的 prefer_ranks / 无依据 hold_ranks 仅作为软排序偏好，绝不锁死杂牌导致 4 张同花只弃 1 张！
    real_hold_ranks: set[int] = set()
    for e in inf_list:
        if not e.conditional_uncertain and e.condition_tag == "held_rank" and e.hold_trigger_ranks:
            real_hold_ranks.update(e.hold_trigger_ranks)
        elif not e.conditional_uncertain and e.condition_tag == "held_face":
            real_hold_ranks.update((11, 12, 13))
    for i, c in enumerate(hand):
        if c.is_stone or c.hold_mult > 1.0:
            protected.add(i)
        elif real_hold_ranks and c.rank in real_hold_ranks:
            protected.add(i)

    def _discard_priority_key(idx: int) -> tuple[int, int, int]:
        """待弃散牌优先级（值越小越优先被弃）：非目标奇偶/非偏好点数优先丢，高点协同牌优先留。"""
        c = hand[idx]
        parity_keep = 1 if _card_matches_parity(c, synergy.prefer_parity) else 0
        rank_keep = 1 if c.rank in synergy.prefer_ranks else 0
        return (parity_keep, rank_keep, c.rank)

    def _filter_disc(raw_idxs: Sequence[int]) -> tuple[int, ...]:
        filtered = [i for i in raw_idxs if i not in protected]
        if not filtered and real_hold_ranks:
            # 若留手点数过多导致无牌可弃，仅保留硬保护牌（火漆/混沌/留手倍率），允许弃掉多余杂牌
            hard_prot = set(protected_indices or ()) | {
                i for i, c in enumerate(hand) if c.is_stone or c.hold_mult > 1.0
            }
            filtered = [i for i in raw_idxs if i not in hard_prot]
        return tuple(sorted(filtered[:5]))

    plans: list[tuple[tuple[int, ...], str, float]] = []
    pop = len(remaining_deck)
    suit_rem = Counter(c.suit for c in remaining_deck)
    rank_rem = Counter(c.rank for c in remaining_deck)

    # 1) 冲同花：仅在 3~4 张常规同花尚未成型（need > 0）时弃杂牌冲 5 张同花
    suit_idxs: dict[str, list[int]] = {}
    for i, c in enumerate(hand):
        if c.is_stone:
            continue
        suit_idxs.setdefault(c.suit, []).append(i)
    for suit, keep in suit_idxs.items():
        if 3 <= len(keep) <= 4 and len(keep) < n:
            need = 5 - len(keep)
            disc = _filter_disc([i for i in range(n) if i not in keep])
            if disc:
                prob = _hypergeom_at_least(pop, suit_rem.get(suit, 0), len(disc), need)
                plans.append((disc, "冲同花", prob))

    # 2) 冲顺子：找出窗口 [start, start+4] 内命中 >= 3 个不同点数的骨架
    #    持有四花色核时，同一窗口内按覆盖最多不同花色挑选骨架，避免保留重复花色卡
    best_straight_keep: tuple[list[int], int, set[int], int] | None = None
    windows = [set(range(start, start + 5)) for start in range(2, 11)] + [{14, 2, 3, 4, 5}]
    for win in windows:
        win_by_rank: dict[int, list[int]] = {}
        for i, c in enumerate(hand):
            if not c.is_stone and c.rank in win:
                win_by_rank.setdefault(c.rank, []).append(i)
        if len(win_by_rank) >= 3:
            keep: list[int] = []
            used_suits: set[str] = set()
            for r in sorted(win_by_rank, key=lambda rk: len(win_by_rank[rk])):
                opts = win_by_rank[r]
                if synergy.forbid_flush:
                    pick = next((ix for ix in opts if hand[ix].suit not in used_suits), opts[0])
                else:
                    pick = opts[0]
                keep.append(pick)
                used_suits.add(hand[pick].suit)
            missing = win - set(win_by_rank)
            suit_cov = len(used_suits)
            if best_straight_keep is None or (len(keep), suit_cov) > (len(best_straight_keep[0]), best_straight_keep[3]):
                best_straight_keep = (keep, len(missing), missing, suit_cov)
    if best_straight_keep is not None:
        keep, need, missing, _suit_cov = best_straight_keep
        disc = _filter_disc(sorted((i for i in range(n) if i not in keep), key=_discard_priority_key))
        if disc and need > 0:
            outs = sum(rank_rem.get(r, 0) for r in missing)
            prob = _hypergeom_at_least(pop, outs, len(disc), need)
            if need >= 2:
                prob *= 0.45
            plans.append((disc, "冲顺子", prob))

    # 3) 冲三二互补（葫芦）/四条/三条：精确区分「两对冲葫芦」「三条冲葫芦/四条」「一对冲三条/两对」
    rank_idxs: dict[int, list[int]] = {}
    for i, c in enumerate(hand):
        if c.is_stone:
            continue
        rank_idxs.setdefault(c.rank, []).append(i)
    pair_groups = sorted(
        (idxs for idxs in rank_idxs.values() if len(idxs) >= 2),
        key=lambda g: (
            len(g),
            1 if _card_matches_parity(hand[g[0]], synergy.prefer_parity) else 0,
            hand[g[0]].rank,
        ),
        reverse=True,
    )
    if pair_groups:
        top_two = pair_groups[:2]
        keep_set: set[int] = set()
        for grp in top_two:
            keep_set.update(grp)
        disc_candidates = _filter_disc(
            sorted((i for i in range(n) if i not in keep_set), key=_discard_priority_key)
        )
        if disc_candidates:
            if len(top_two) >= 2 and len(top_two[0]) == 2 and len(top_two[1]) == 2:
                outs = rank_rem.get(hand[top_two[0][0]].rank, 0) + rank_rem.get(hand[top_two[1][0]].rank, 0)
                prob = _hypergeom_at_least(pop, outs, len(disc_candidates), 1)
                plans.append((disc_candidates, "冲三二互补", prob))
            else:
                max_len = len(top_two[0])
                main_rank = hand[top_two[0][0]].rank
                outs = rank_rem.get(main_rank, 0)
                prob = _hypergeom_at_least(pop, outs, len(disc_candidates), 1)
                label = "冲四条/三二互补" if max_len >= 3 else "冲三二互补/三条"
                plans.append((disc_candidates, label, prob))
                # 两对/三条主攻流派且手里仅 1 对时：额外评估「保对子 + 最高散牌（或仅保对子），弃最多 5 张杂牌」冲两对/三条
                if (
                    max_len == 2
                    and len(top_two) == 1
                    and ({"two_pair", "three_of_a_kind"} & dir_hands or state.hand_levels.get("two_pair", 1) >= 2)
                ):
                    unpaired = sorted(
                        (i for i in range(n) if i not in keep_set and not hand[i].is_stone),
                        key=_discard_priority_key,
                        reverse=True,
                    )
                    if len(unpaired) >= 2:
                        keep_pair_plus_hi = set(keep_set) | {unpaired[0]}
                        disc_tp = _filter_disc(
                            sorted((i for i in range(n) if i not in keep_pair_plus_hi), key=_discard_priority_key)
                        )
                        if disc_tp:
                            outs_tp = rank_rem.get(main_rank, 0) + rank_rem.get(hand[unpaired[0]].rank, 0)
                            prob_tp = _hypergeom_at_least(pop, outs_tp, len(disc_tp), 1)
                            plans.append((disc_tp, "冲两对/三条", prob_tp))

    # 3.5) 四花色核心专属候选：保留覆盖不同花色的核心高牌/对子，弃掉重复花色的低散牌去追四花色三二互补/顺子
    if synergy.forbid_flush:
        keep_div: list[int] = []
        seen_div_suits: set[str] = set()
        for ix in sorted((i for i in range(n) if not hand[i].is_stone), key=_discard_priority_key, reverse=True):
            s = hand[ix].suit
            if s not in seen_div_suits:
                seen_div_suits.add(s)
                keep_div.append(ix)
        if 3 <= len(keep_div) < n:
            disc_div = _filter_disc(sorted((i for i in range(n) if i not in keep_div), key=_discard_priority_key))
            if disc_div:
                miss_suits = [s for s in ("star", "moon", "feather", "rose") if s not in seen_div_suits]
                if miss_suits:
                    miss_outs = sum(suit_rem.get(s, 0) for s in miss_suits)
                    prob_div = _hypergeom_at_least(pop, miss_outs, len(disc_div), len(miss_suits))
                else:
                    prob_div = 0.42
                plans.append((disc_div, "冲四花色大牌", prob_div))

    # 4) 兜底：保留最高的 1~2 张常规牌（优先保留目标奇偶与偏好点数，避开强化保护牌），尽量多换低牌凑大牌
    sorted_by_keep = sorted((i for i in range(n) if not hand[i].is_stone), key=_discard_priority_key, reverse=True)
    keep_n = max(1, min(2 if n >= 6 else 3, max(1, len(sorted_by_keep) - 1)))
    keep_top = set(sorted_by_keep[:keep_n])
    disc_low = _filter_disc(sorted((i for i in range(n) if i not in keep_top), key=_discard_priority_key))
    if disc_low:
        plans.append((disc_low, "换牌凑大牌", 0.38))

    if not plans:
        return None

    # 去重弃牌集合（保留成牌率最高的描述）
    dedup: dict[tuple[int, ...], tuple[str, float]] = {}
    for disc, label, prob in plans:
        prev = dedup.get(disc)
        if prev is None or prob > prev[1]:
            dedup[disc] = (label, prob)

    rng = random.Random(20261224 + len(remaining_deck) * 17 + sum(c.rank for c in hand))
    best_plan: tuple[tuple[int, ...], str, float, float] | None = None
    sample_n = max(12, int(samples))

    for disc, (label, prob) in dedup.items():
        kept = [hand[i] for i in range(n) if i not in disc]
        draw_k = min(len(disc), pop)
        total_score = 0.0
        for _ in range(sample_n):
            drawn = rng.sample(list(remaining_deck), draw_k)
            sim_hand = kept + drawn
            total_score += _quick_eval_score(sim_hand, state, informants)
        exp_score = total_score / sample_n
        # AI 战略指令与在场知情者协同加权：向主攻牌型/奇偶/四花色倾斜，严禁持有四花色核时盲目冲单花色同花
        strat_mult = 1.0
        if "同花" in label:
            if synergy.forbid_flush:
                strat_mult *= 0.45
            else:
                if "flush" in dir_hands or "straight_flush" in dir_hands:
                    strat_mult *= 1.15
                if dir_suit and any((not c.is_stone and c.suit == dir_suit) for c in kept):
                    strat_mult *= 1.12
        elif "顺子" in label and ("straight" in dir_hands or "straight_flush" in dir_hands):
            strat_mult *= 1.15
        elif "三二互补" in label and ({"full_house", "four_of_a_kind", "three_of_a_kind"} & dir_hands):
            strat_mult *= 1.15
        elif "两对" in label and ({"two_pair", "three_of_a_kind", "full_house"} & dir_hands):
            strat_mult *= 1.15
        elif "四花色" in label and synergy.forbid_flush:
            strat_mult *= 1.12
        if synergy.prefer_parity:
            kept_parity_hits = sum(1 for c in kept if _card_matches_parity(c, synergy.prefer_parity))
            strat_mult *= 1.0 + min(0.12, 0.03 * kept_parity_hits)
        weighted_exp = exp_score * strat_mult
        if best_plan is None or weighted_exp > best_plan[3]:
            best_plan = (disc, label, prob, weighted_exp)

    return best_plan


def _straight_skeleton_indices(hand: Sequence[Card], allowed_idxs: Sequence[int]) -> set[int]:
    """找出候选下标中构成 4 连两头顺（如 10-9-8-7，两头 8 张 outs）的强顺子听牌骨架，垫牌时严禁拆毁。"""
    if len(allowed_idxs) < 4:
        return set()
    by_rank: dict[int, int] = {}
    for i in allowed_idxs:
        r = hand[i].rank
        if r not in by_rank:
            by_rank[r] = i
    # 仅保护严格连续的 4 张高价值两头顺（如 3-4-5-6 .. J-Q-K-A），卡张低散牌不死保
    best: set[int] = set()
    for start in range(2, 12):
        seq = (start, start + 1, start + 2, start + 3)
        if all(r in by_rank for r in seq):
            best = {by_rank[r] for r in seq}
    return best


def _pad_weak_play_with_junk(
    hand: Sequence[Card],
    base_play: PlayCandidate,
    state: TableState,
    informants: Sequence[InformantEffect] | None = None,
    *,
    protected_indices: set[int] | None = None,
) -> PlayCandidate:
    """被迫打单牌/一对且还剩 >=2 次出牌、且当前分明显不足以过关时，附带垫出无用低牌换牌。

    严格约束：
    - 绝不降低本手得分；
    - 绝不拆掉手里已有 >=3 张同花骨架、4 连两头顺骨架、对子/三条，以及火漆强化/留手牌；
    - 若剩余出牌靠正常高牌即可打够目标分，不画蛇添足乱垫牌；
    - 仅垫出绝对无用的低点废牌。
    """
    if len(base_play.indices) >= 5 or base_play.breakdown.hand_type not in ("high_card", "one_pair"):
        return base_play
    # 若当前目标缺口不大（连打当前牌型即可轻松过关），无需冒险垫牌
    if state.score_gap > 0 and base_play.breakdown.total_score * max(1, state.plays_left) >= state.score_gap * 1.15:
        return base_play

    base_set = set(base_play.indices)
    prot_set = set(protected_indices or ())
    # 保护剩余手牌中的全部潜在成牌骨架（>=3 张同花、>=2 张对子/三条、4 连两头顺听牌、留手/强化牌）
    rem_idxs = [i for i in range(len(hand)) if i not in base_set]
    suit_cnt = Counter(hand[i].suit for i in rem_idxs if not hand[i].is_stone)
    rank_cnt = Counter(hand[i].rank for i in rem_idxs if not hand[i].is_stone)
    protected_suits = {s for s, cnt in suit_cnt.items() if cnt >= 3}
    protected_ranks = {r for r, cnt in rank_cnt.items() if cnt >= 2}
    protected_straight = _straight_skeleton_indices(hand, [i for i in rem_idxs if not hand[i].is_stone])

    junk = [
        i
        for i in rem_idxs
        if i not in prot_set
        and not hand[i].is_stone
        and hand[i].hold_mult <= 1.0
        and hand[i].suit not in protected_suits
        and hand[i].rank not in protected_ranks
        and i not in protected_straight
    ]
    junk.sort(key=lambda i: hand[i].rank)

    need = min(5 - len(base_play.indices), len(junk))
    if need <= 0:
        return base_play

    picked = list(base_play.indices)
    base_score = base_play.breakdown.total_score
    for idx in junk[:need]:
        trial_idxs = tuple(sorted(picked + [idx]))
        trial_cards = tuple(hand[i] for i in trial_idxs)
        trial_bd = score_hand(trial_cards, state, informants=informants)
        if trial_bd.total_score >= base_score:
            picked = list(trial_idxs)
            base_score = trial_bd.total_score

    final_idxs = tuple(sorted(picked))
    if final_idxs == base_play.indices:
        return base_play
    final_cards = tuple(hand[i] for i in final_idxs)
    final_bd = score_hand(final_cards, state, informants=informants)
    final_eff = int(round(final_bd.total_score * base_play.hold_mult))
    return PlayCandidate(
        indices=final_idxs,
        cards=final_cards,
        breakdown=final_bd,
        effective_score=final_eff,
        hold_mult=base_play.hold_mult,
    )


def recommend_action(
    hand: Sequence[Card],
    deck_tracker: DeckTracker | None = None,
    state: TableState | None = None,
    *,
    informants: Sequence[InformantEffect] | None = None,
    discard_gain_ratio: float = 1.25,
    protected_discard_keys: set[tuple[int, str]] | None = None,
    hold_keys: set[tuple[int, str]] | None = None,
    directive: StrategyDirective | None = None,
    observed_hand_avgs: Mapping[str, int] | None = None,
) -> ActionRecommendation:
    """结合精算得分、火漆强化/留手保护、AI 战略指令与 52 张记牌器剩余牌库分布，给出最优出牌或弃牌建议。"""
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

    inf_list = informants if informants is not None else st.informants
    # 仅在确实存在留手触发知情者时，才把 directive.hold_ranks 纳入不弃牌硬保护
    has_real_hold_inf = any(
        (not e.conditional_uncertain and e.condition_tag in ("held_rank", "held_face"))
        or e.hold_trigger_mult > 1.0
        for e in inf_list
    )
    if has_real_hold_inf and directive is not None and directive.hold_ranks:
        no_discard_idxs |= {i for i, c in enumerate(hand) if not c.is_stone and c.rank in directive.hold_ranks}
    want_zero_discard = bool(directive is not None and directive.prefer_zero_discard) or any(
        (not e.conditional_uncertain and e.condition_tag == "zero_discards") for e in inf_list
    )

    best_play, top_plays = _best_play_from_hand(
        hand,
        st,
        informants,
        top_k=4,
        hold_indices=hold_idxs,
        prefer_play_indices=pref_play_idxs,
        directive=directive,
    )
    assert best_play is not None
    bd = best_play.breakdown
    eff_best_score = int(best_play.effective_score)
    gap = st.score_gap
    alts = tuple(top_plays)

    if st.plays_left <= 0:
        return ActionRecommendation(
            action="wait",
            indices=(),
            cards=(),
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=eff_best_score,
            reason="当前剩余出牌次数为 0，等待回合结算",
            alternatives=alts,
        )

    # 一击斩杀：直接推荐最优出牌，绝不浪费弃牌（计入留手倍率有效分）
    if gap > 0 and eff_best_score >= gap:
        return ActionRecommendation(
            action="play",
            indices=best_play.indices,
            cards=best_play.cards,
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=eff_best_score,
            reason=f"一击斩杀！预计 {eff_best_score} ≥ 差额 {gap}",
            win_now=True,
            alternatives=alts,
        )

    # 无剩余弃牌次数时：直接打出最高分（若还剩多次出牌且仅单牌/一对，顺带垫出无用低牌换牌）
    if st.discards_left <= 0:
        play_cand = (
            _pad_weak_play_with_junk(hand, best_play, st, informants, protected_indices=no_discard_idxs)
            if st.plays_left >= 2
            else best_play
        )
        extra = len(play_cand.indices) - len(best_play.indices)
        why = (
            f"无剩余弃牌次数，打出{play_cand.breakdown.hand_name}并顺带垫掉 {extra} 张低牌换牌"
            if extra > 0
            else "无剩余弃牌次数，打出最高分"
        )
        return ActionRecommendation(
            action="play",
            indices=play_cand.indices,
            cards=play_cand.cards,
            hand_type=play_cand.breakdown.hand_type,
            hand_name=play_cand.breakdown.hand_name,
            estimated_score=play_cand.effective_score,
            reason=why,
            alternatives=alts,
        )

    # 构建记牌器剩余牌库视图
    tracker = deck_tracker or DeckTracker()
    tracker.observe_hand(hand)
    rem_deck = tracker.remaining_cards()

    # 若当前手牌已成型顶级大牌型：
    # - 四条/同花顺及以上直接出牌；
    # - 三二互补/同花/顺子：
    #   * 若已触发在场核心条件乘算核（或无条件乘算核），得分达到 0.75×均需即稳健直出省弃牌；
    #   * 若未触发在场核心条件乘算核（例如持有四花色「博爱」却仅摸到单花色同花），且得分低于本关均需分（< needed_per_play），
    #     禁止短路直出，继续评估弃牌去追能触发乘算核的牌型！
    needed_per_play = gap / max(1, st.plays_left) if gap > 0 else 0.0
    missed_xmult = _missed_core_xmult(best_play.cards, bd, st, inf_list)
    top_obs_avg = max((int(v) for v in (observed_hand_avgs or {}).values()), default=0)
    cur_ht_obs = int((observed_hand_avgs or {}).get(bd.hand_type, 0))
    if bd.hand_type in ("flush_five", "flush_house", "five_of_a_kind", "straight_flush", "four_of_a_kind"):
        return ActionRecommendation(
            action="play",
            indices=best_play.indices,
            cards=best_play.cards,
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=eff_best_score,
            reason=f"已成{bd.hand_name}（预计 {eff_best_score} 分），直接出牌拿高分并省弃牌",
            alternatives=alts,
        )
    # 若该成型顺子/同花明显弱于实测主攻核弹牌型且低于均需，不盲目短路直出，交由弃牌期望评估冲主攻牌型
    off_archetype_weak_formed = (
        gap > 0
        and top_obs_avg > 0
        and eff_best_score < needed_per_play
        and eff_best_score < int(round(top_obs_avg * 0.45))
    )
    can_fast_play_formed = (
        gap <= 0
        or (
            not off_archetype_weak_formed
            and (eff_best_score >= needed_per_play if missed_xmult else eff_best_score >= needed_per_play * 0.75)
        )
    )
    if bd.hand_type in ("full_house", "flush", "straight") and can_fast_play_formed:
        return ActionRecommendation(
            action="play",
            indices=best_play.indices,
            cards=best_play.cards,
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=eff_best_score,
            reason=f"已成{bd.hand_name}（预计 {eff_best_score} 分），直接出牌拿高分并省弃牌",
            alternatives=alts,
        )

    # 通用达标直出（从 599 次历史 DeepSeek 胜局牌桌决策提炼）：
    # 1) 04 边沁：剩余出牌/弃牌直接换线索，任意牌型 >= 1.05×均需 立刻直出省弃牌；
    # 2) 其他角色：在无零弃牌强制要求且未漏触发条件乘算核时，若当前牌型（如两对/三条/高分成对）
    #    本身已 >= 1.05×均需（或两对/三条 >= 0.92×均需且接近本局最高实测主攻牌型），稳健直出省弃牌！
    if st.character_index == 4 and gap > 0 and not want_zero_discard and eff_best_score >= needed_per_play * 1.05:
        return ActionRecommendation(
            action="play",
            indices=best_play.indices,
            cards=best_play.cards,
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=eff_best_score,
            reason=f"边沁机制省弃牌赚线索：当前{bd.hand_name}预计 {eff_best_score} 分 ≥ 均需 {int(needed_per_play)}，直接出牌",
            alternatives=alts,
        )
    pace_met_direct = (
        gap > 0
        and not want_zero_discard
        and not missed_xmult
        and (
            int(st.round_index) >= 3
            or top_obs_avg > 0
            or int(st.hand_levels.get(bd.hand_type, 1)) >= 2
            or int(st.discards_left) <= 1
        )
        and (
            (
                bd.hand_type in ("two_pair", "three_of_a_kind")
                and (
                    eff_best_score >= needed_per_play * 1.05
                    or (
                        top_obs_avg > 0
                        and cur_ht_obs >= int(round(top_obs_avg * 0.80))
                        and eff_best_score >= needed_per_play * 0.92
                    )
                )
            )
            or (
                bd.hand_type == "one_pair"
                and eff_best_score >= needed_per_play * 1.15
                and (top_obs_avg <= 0 or eff_best_score >= int(round(top_obs_avg * 0.55)))
            )
        )
    )
    if pace_met_direct:
        return ActionRecommendation(
            action="play",
            indices=best_play.indices,
            cards=best_play.cards,
            hand_type=bd.hand_type,
            hand_name=bd.hand_name,
            estimated_score=eff_best_score,
            reason=f"当前{bd.hand_name}预计 {eff_best_score} 分已达本关均需 {int(needed_per_play)}，直接出牌省弃牌",
            alternatives=alts,
        )

    disc_eval = _evaluate_discard_options(
        hand,
        rem_deck,
        st,
        informants,
        protected_indices=no_discard_idxs,
        directive=directive,
    )
    if disc_eval is not None:
        disc_idxs, disc_label, prob, exp_after = disc_eval
        # 若当前已成三二互补/同花/顺子但得分偏低：
        # - 生死局（最后 1 手且当前打不穿目标分）：绝不满足于必死的无乘算同花直接送死，只要有希望就弃牌拼翻盘！
        # - 未触发在场核心乘算核且低于均需分：放宽至期望 >=1.15x 且成牌率 >=20% 即可弃牌追核心牌型；
        # - 常规局仍需期望 >=1.45x 且成牌率 >=30% 才拆改成型大牌。
        is_last_play_lethal_miss = st.plays_left == 1 and gap > 0 and eff_best_score < gap
        if bd.hand_type in ("full_house", "flush", "straight"):
            if is_last_play_lethal_miss:
                allow_break_formed = exp_after > eff_best_score or (missed_xmult and prob >= 0.12)
            elif (missed_xmult or off_archetype_weak_formed) and gap > 0 and eff_best_score < needed_per_play:
                allow_break_formed = exp_after >= eff_best_score * 1.15 and prob >= 0.18
            else:
                allow_break_formed = exp_after >= eff_best_score * 1.45 and prob >= 0.30
            if not allow_break_formed:
                return ActionRecommendation(
                    action="play",
                    indices=best_play.indices,
                    cards=best_play.cards,
                    hand_type=bd.hand_type,
                    hand_name=bd.hand_name,
                    estimated_score=eff_best_score,
                    reason=f"已成{bd.hand_name}（预计 {eff_best_score} 分），直接出牌拿高分并省弃牌",
                    alternatives=alts,
                )
        # 1) 最后 1 次出牌且当前手牌打不穿目标分：只要还有免费弃牌，拼大牌翻盘（绝不打烂牌自杀）
        last_chance_draw = (
            st.plays_left == 1
            and gap > 0
            and eff_best_score < gap
            and (exp_after > eff_best_score or bd.hand_type in ("high_card", "one_pair") or (missed_xmult and prob >= 0.12))
        )
        # 2) 仅剩垃圾单牌或明显低于均需(<62%)的弱成对且有充裕弃牌：坚决弃杂牌换大牌，绝不白白浪费仅 3 次的珍贵出牌！
        weak_high_card = bd.hand_type == "high_card" and gap > 0 and eff_best_score < needed_per_play
        weak_low_pair = (
            bd.hand_type == "one_pair"
            and gap > 0
            and st.discards_left >= 2
            and eff_best_score < needed_per_play * 0.62
            and exp_after > eff_best_score * 1.12
        )
        # 3) 常规期望显著提升或追分压力大（若持有剩余弃牌为0触发类知情者，积极清空弃牌触发乘算）
        eff_ratio = 1.02 if want_zero_discard else discard_gain_ratio
        strong_ev = exp_after >= eff_best_score * eff_ratio and prob >= (0.18 if want_zero_discard else 0.25)
        urgent_draw = eff_best_score < needed_per_play * 0.85 and exp_after > eff_best_score * 1.08 and prob >= 0.22
        zero_disc_push = want_zero_discard and gap > 0 and eff_best_score < gap and exp_after >= eff_best_score * 0.92
        if last_chance_draw or weak_high_card or weak_low_pair or strong_ev or urgent_draw or zero_disc_push:
            disc_cards = tuple(hand[i] for i in disc_idxs)
            if last_chance_draw:
                reason = f"仅剩 1 次出牌且当前 {eff_best_score} < 差额 {gap}，利用免费弃牌{disc_label}拼翻盘"
            elif zero_disc_push and not (weak_high_card or weak_low_pair or strong_ev or urgent_draw):
                reason = f"消耗剩余弃牌触发零弃牌知情者，同时{disc_label}（预期 {int(round(exp_after))} 分）"
            elif weak_high_card:
                reason = f"当前仅单牌 {eff_best_score} 分（均需 {int(needed_per_play)}），优先弃牌{disc_label}"
            elif weak_low_pair and not (strong_ev or urgent_draw):
                reason = f"当前弱成对仅 {eff_best_score} 分（远低于均需 {int(needed_per_play)}），趁弃牌充裕先{disc_label}"
            else:
                reason = f"{disc_label}成牌率 {int(round(prob * 100))}%，预期 {int(round(exp_after))} 分 > 当前 {eff_best_score} 分"
            return ActionRecommendation(
                action="discard",
                indices=disc_idxs,
                cards=disc_cards,
                hand_type=bd.hand_type,
                hand_name=disc_label,
                estimated_score=int(round(exp_after)),
                reason=reason,
                discard_draw_prob=prob,
                expected_after_discard=exp_after,
                alternatives=alts,
            )

    play_cand = (
        _pad_weak_play_with_junk(hand, best_play, st, informants, protected_indices=no_discard_idxs)
        if st.plays_left >= 2
        else best_play
    )
    return ActionRecommendation(
        action="play",
        indices=play_cand.indices,
        cards=play_cand.cards,
        hand_type=play_cand.breakdown.hand_type,
        hand_name=play_cand.breakdown.hand_name,
        estimated_score=play_cand.effective_score,
        reason=f"综合收益最优，打出{play_cand.breakdown.hand_name}预计 {play_cand.effective_score} 分",
        alternatives=alts,
    )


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
        is_rule_breaker = any(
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
        if state.character_index == 3 and (
            eff.face_only or (eff.required_ranks and all(r in (11, 12, 13) for r in eff.required_ranks))
        ):
            return 2.0, "03劳伦牌库无人物牌(J/Q/K)，此知情者失效避坑"
        if state.character_index == 6:
            if eff.required_suit in ("star", "rose"):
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
        elif offer.price > 0 and in_early_save and not is_tier0_or_1 and (state.informants_used >= 1 or effective_clues < 12):
            score = min(score, 4.0)
            reasons.append("前期R1-R2存钱滚利息")
        elif offer.price > 0 and state.round_index <= 4 and state.informants_used >= 2 and not is_tier0_or_1 and eff.add_cred < 6.0 and eff.add_rumor < 50:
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
        matched_htype = parse_drink_upgrade(offer.name, offer.text)[0] or _match_hand_keyword(combo)
        if matched_htype is not None:
            w = HAND_FREQUENCY_WEIGHT.get(matched_htype, 1.0)
            score *= w
            inf_hands = {e.required_hand for e in state.informants if e.required_hand}
            upgraded_hands = {
                ht
                for ht, lvl in state.hand_levels.items()
                if lvl > 1 or state.hand_bonus_rumor.get(ht, 0) > 0 or state.hand_bonus_cred.get(ht, 0.0) > 0
            }
            # 困难/难抽牌型（四家族/四条、同花顺、五条、同花葫芦、同花五条、散证）：无对应知情者支撑时坚决拒买省钱！
            if matched_htype in HARD_UNRELIABLE_HANDS and matched_htype not in inf_hands:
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
                reasons.append("06库拉蒂必出同花优先升级")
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
        if offer.price > 0 and not is_clue_double and effective_clues < low_clue_wax_floor and state.informants_used < state.informants_cap:
            score = min(score, 3.8)
            reasons.append("低存款省钱不买火漆")
        elif offer.price > 0 and not is_clue_double and score < 13.5 and (state.round_index <= 5 or effective_clues < 20) and offer.price >= 5:
            score = min(score, 4.0)
            reasons.append("前期/低存款省钱跳过高价火漆")
    else:
        score = 2.0
        reasons.append("未识别品类，谨慎购买")

    return score, " / ".join(reasons)


def _shop_kind_priority(kind: str) -> int:
    """商店品类购买顺位：1) 知情者优先 -> 2) 其他道具（拉格汽水/饮品）-> 3) 火漆印章。"""
    if kind == "informant":
        return 3
    if kind == "drink":
        return 2
    if kind == "wax":
        return 1
    return 0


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

    scored: list[ScoredOffer] = []
    for offer in offers:
        raw_score, reason = _score_single_offer(
            offer,
            st,
            keep_interest=effective_keep_interest and not urgent_power_gap,
            budget=budget,
        )
        price = max(1, int(offer.price))
        vpc = raw_score / price
        scored.append(ScoredOffer(offer=offer, score=raw_score, value_per_clue=vpc, reason=reason, recommended=False))

    # 严格按「知情者 -> 其他道具（饮品） -> 火漆印章」分梯队评估，同品类内按效果权重与性价比降序
    ranked = sorted(
        scored,
        key=lambda s: (
            _shop_kind_priority(
                s.offer.kind if s.offer.kind != "unknown" else classify_shop_offer_kind(s.offer.name, s.offer.text)
            ),
            s.score >= 20.0,
            s.score,
            s.value_per_clue,
        ),
        reverse=True,
    )

    buy_order: list[ShopOffer] = []
    bought_ids: set[int] = set()
    rem_clues = budget
    inf_used = st.informants_used
    wax_used = st.wax_used

    for item in ranked:
        off = item.offer
        if off.sold_out or off.price < 0 or off.price > rem_clues:
            continue
        # 危急求生期 (urgent_power_gap)：宁缺毋滥！绝不把救命线索浪费在低效白板或普通消耗品上，
        # 只买真正能扭转战局的高分核心知情者/强力主攻饮品/T1倍率火漆（免费 0 线索商品放宽，白拿不亏本）！
        min_buy_score = 4.5 if off.price == 0 else (10.0 if urgent_power_gap else 4.5)
        if item.score < min_buy_score:
            continue
        kind = off.kind if off.kind != "unknown" else classify_shop_offer_kind(off.name, off.text)
        if kind == "informant" and inf_used >= st.informants_cap:
            continue
        if kind == "wax" and wax_used >= st.wax_cap:
            continue
        if urgent_power_gap and off.price > 0 and kind == "wax" and item.score < 13.5:
            continue

        after_clues = rem_clues - off.price
        is_wax_clue_double = kind == "wax" and any(kw in off.text for kw in ("线索数量加倍", "线索加倍", "线索翻倍"))

        # 保息模式下，即使前面破例买了核心知情者，后续剩余资金也必须动态守住当前 5 倍数利息线，
        # 且当余额已跌破 15 线索（知情者未满槽）时绝不再顺手买消耗型火漆把余额花干！
        if effective_keep_interest and not urgent_power_gap:
            if kind == "wax" and not is_wax_clue_double and rem_clues < 15 and inf_used < st.informants_cap:
                continue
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
            is_exceptional = (
                (kind == "informant" and item.score >= inf_thresh)
                or (kind == "informant" and inf_used == 0 and item.score >= 5.5)
                or (kind == "informant" and inf_used < 2 and item.score >= 7.0)
                or (kind == "drink" and item.score >= drink_thresh and off.price <= 4)
                or (is_wax_clue_double and rem_clues >= 12)
            )
            if not is_exceptional:
                continue

        buy_order.append(off)
        bought_ids.add(off.slot_index)
        rem_clues = after_clues
        if kind == "informant":
            inf_used += 1
        elif kind == "wax":
            wax_used += 1

    final_scored = tuple(
        ScoredOffer(
            offer=s.offer,
            score=s.score,
            value_per_clue=s.value_per_clue,
            reason=s.reason,
            recommended=s.offer.slot_index in bought_ids,
        )
        for s in scored
    )

    expected_interest = 0 if no_interest else _interest_for_clues(rem_clues)
    owned_xmult_eff = effective_xmult_score(st.informants)
    bought_core_inf = any(
        (o.kind if o.kind != "unknown" else classify_shop_offer_kind(o.name, o.text)) == "informant"
        and informant_order_priority(parse_informant_effect(o.name, o.text))[0] >= 2
        for o in buy_order
    )
    bought_any_inf = any(
        (o.kind if o.kind != "unknown" else classify_shop_offer_kind(o.name, o.text)) == "informant"
        for o in buy_order
    )
    # 智能刷新找核心知情者：
    # - 危急求生期 (urgent_power_gap=True)：只要本页没买到独立乘算核，且余钱够刷新+买卡，
    #   只要还有空槽、有效乘算<2.0、或余钱充裕(>=25+刷新费)，一律刷新找救命乘算/主攻饮品，绝不揣着 41 线索进生死关！
    # - 04 边沁无利息期 (no_interest=True)：无利息可吃，余额够刷新+买卡 (>= reroll_cost + 8) 且未买到知情者时直接刷新找核心卡！
    # - 常规保息期：绝不在低存款时乱刷新把钱刷干；仅当 >=25 满息 + 刷新费 + 买卡余钱且有空槽时才刷新。
    if urgent_power_gap:
        should_reroll = (
            not bought_core_inf
            and rem_clues >= reroll_cost + 6
            and (inf_used < st.informants_cap or owned_xmult_eff < 2.0 or rem_clues >= 25 + reroll_cost)
        )
    elif no_interest:
        should_reroll = (
            not bought_any_inf
            and rem_clues >= reroll_cost + 8
            and (inf_used < st.informants_cap or owned_xmult_eff < 2.0)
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
            and (inf_used < st.informants_cap or owned_xmult_eff < 2.0)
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
        if off.sold_out or off.price < 0:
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


def _is_fated_informant(eff: InformantEffect) -> bool:
    return "宿命" in eff.raw_text or "无法卖出" in eff.raw_text


def _score_offer_for_deterministic_plan(
    offer: ShopOffer,
    state: TableState,
    owned_informants: Sequence[InformantEffect],
    synergy: _SynergyProfile,
    directive: StrategyDirective,
    *,
    keep_interest: bool,
    budget: int,
    urgent_power_gap: bool,
    allow_auto_sell: bool,
    observed_hand_avgs: Mapping[str, int] | None = None,
    ignore_full_slot: bool = False,
) -> tuple[float, str, int]:
    """按 311 次历史胜局商店数据精炼的确定性商品打分器，返回 ``(分值, 理由, 知情者层级 0..3/-1)``。"""
    if offer.sold_out or offer.price < 0:
        return 0.0, "已售罄", -1
    kind = offer.kind if offer.kind != "unknown" else classify_shop_offer_kind(offer.name, offer.text)
    combo = f"{offer.name} {offer.text}"
    norm = combo.replace("×", "x").replace("✕", "x").replace("X", "x").replace("*", "x").replace(" ", "")
    has_wax_collector = any(
        "火漆收藏家" in e.name or ("每使用" in e.raw_text and "火漆" in e.raw_text)
        for e in owned_informants
    )
    xmult_eff = effective_xmult_score(owned_informants)
    target_xmult = 2.5 if (int(state.character_index) == 2 and int(state.informants_cap) >= 6) else 2.0

    if kind == "informant":
        eff = parse_informant_effect(offer.name, offer.text)
        tier = informant_order_priority(eff)[0]
        role = informant_role_tag(eff)
        # 角色与流派硬互斥过滤
        if state.character_index == 3 and (
            eff.face_only or (eff.required_ranks and all(r in (11, 12, 13) for r in eff.required_ranks))
        ):
            return 1.5, "03劳伦无人物牌避坑", tier
        if state.character_index == 6 and eff.required_suit in ("star", "rose"):
            return 1.5, "06库拉蒂禁星/玫卡避坑", tier
        if synergy.forbid_flush and eff.required_hand == "flush" and tier < 2:
            return 2.0, "与四花色核互斥", tier

        probe_st = state
        if ignore_full_slot and state.informants_used >= state.informants_cap:
            probe_st = TableState(
                my_score=state.my_score,
                target_score=state.target_score,
                round_index=state.round_index,
                total_rounds=state.total_rounds,
                clues=budget,
                informants_used=max(0, state.informants_cap - 1),
                informants_cap=state.informants_cap,
                wax_used=state.wax_used,
                wax_cap=state.wax_cap,
                character_index=state.character_index,
                hand_levels=dict(state.hand_levels),
                hand_bonus_rumor=dict(state.hand_bonus_rumor),
                hand_bonus_cred=dict(state.hand_bonus_cred),
                informants=list(owned_informants),
            )
        base_sc, base_reason = _score_single_offer(
            offer,
            probe_st,
            keep_interest=keep_interest and not urgent_power_gap,
            budget=budget,
        )
        # 结合实机高胜率核心与流派协同做精调
        if tier >= 2:
            base_sc = max(base_sc, 28.0 if tier >= 3 else 22.0)
        if eff.required_hand and eff.required_hand in directive.target_hands:
            base_sc += 4.5
        if eff.required_suit and directive.target_suit and eff.required_suit == directive.target_suit:
            base_sc += 3.5
        if state.character_index == 6 and ("同盟" in offer.name or "视作同花色" in norm):
            base_sc = max(base_sc, 32.0)
        if state.character_index == 5 and state.informants_cap <= 4 and tier < 2 and state.informants_used >= 2:
            # 05 尔阁仅 4 槽，已有 2 张起步卡后严格留槽给乘算核
            base_sc = min(base_sc, 4.2)

        # 禁卖模式（allow_auto_sell=False）中后期最后 1~2 空槽严禁普通白板/经济占死
        rem_slots = max(0, int(state.informants_cap) - int(state.informants_used))
        if (
            not allow_auto_sell
            and int(state.round_index) >= 4
            and rem_slots <= 2
            and xmult_eff < target_xmult
            and tier < 2
            and role in ("白板", "经济")
        ):
            return 2.5, "禁卖留最后空槽给乘算核", tier
        return base_sc, base_reason, tier

    if kind == "drink":
        matched_ht = parse_drink_upgrade(offer.name, offer.text)[0] or _match_hand_keyword(combo)
        inf_hands = {e.required_hand for e in owned_informants if e.required_hand}
        # 硬规则：冷门难抽牌型（单牌/四条/同花顺等，历史 0/128 买入）无专属知情者时坚决拒买
        if matched_ht in HARD_UNRELIABLE_HANDS and matched_ht not in inf_hands:
            return 1.5, f"冷门难抽饮品({HAND_TYPE_NAMES_ZH.get(matched_ht, matched_ht)})跳过", -1
        # 与四花色核互斥时禁买同花饮品
        if matched_ht == "flush" and synergy.forbid_flush:
            return 1.5, "与四花色核互斥跳过同花饮品", -1

        top_obs = sorted(
            ((ht, int(v)) for ht, v in (observed_hand_avgs or {}).items() if int(v) > 0),
            key=lambda x: x[1],
            reverse=True,
        )
        top_obs_hands = {ht for ht, _ in top_obs[:2]}
        upgraded_hands = {
            ht
            for ht, lvl in state.hand_levels.items()
            if lvl > 1 or state.hand_bonus_rumor.get(ht, 0) > 0 or state.hand_bonus_cred.get(ht, 0.0) > 0
        }

        if matched_ht == "one_pair":
            # 历史买入率仅 15%：仅当成对为主攻牌型/已升级/顶流实测时买入
            if matched_ht in directive.target_hands or matched_ht in inf_hands or matched_ht in upgraded_hands:
                sc = 11.0
                reason = "强化主攻成对饮品"
            else:
                sc = 3.8
                reason = "非主攻成对饮品跳过"
        elif matched_ht in ("full_house", "flush", "straight", "two_pair", "three_of_a_kind"):
            sc = 8.5 * HAND_FREQUENCY_WEIGHT.get(matched_ht, 1.0)
            if matched_ht in inf_hands:
                sc += 6.5
                reason = f"契合知情者强化{HAND_TYPE_NAMES_ZH[matched_ht]}"
            elif matched_ht in directive.target_hands or matched_ht in top_obs_hands:
                sc += 5.0
                reason = f"强化主攻{HAND_TYPE_NAMES_ZH[matched_ht]}"
            elif matched_ht in upgraded_hands:
                sc += 3.5
                reason = f"连升{HAND_TYPE_NAMES_ZH[matched_ht]}"
            else:
                reason = f"常用高上限{HAND_TYPE_NAMES_ZH[matched_ht]}饮品"
            if state.character_index == 6 and matched_ht == "flush":
                sc += 5.5
        else:
            sc = 6.0
            reason = "常规拉格饮品"

        # R1~R3 非 04 边沁资金紧张且知情者未满槽：非直接匹配知情者的付费饮品不破 5 线索利息线
        if (
            int(state.round_index) <= 3
            and state.character_index != 4
            and keep_interest
            and not urgent_power_gap
            and offer.price > 0
            and state.informants_used < state.informants_cap
            and matched_ht not in inf_hands
            and budget < 15
            and (budget - offer.price) < (budget // 5) * 5
        ):
            sc = min(sc, 3.8)
            reason = "R1-R3保息跳过非核心饮品"
        return sc, reason, -1

    if kind == "wax":
        if state.wax_used >= state.wax_cap:
            return 1.0, f"火漆槽位已满({state.wax_used}/{state.wax_cap})", -1
        # 角色/流派互斥花色染色避坑
        is_star_or_rose_dye = any(kw in norm for kw in ("雪花", "星辰", "八芒星", "蔷薇", "玫瑰", "红藤")) and any(
            kw in norm for kw in ("转换为", "变为", "转化", "结晶", "生息")
        )
        is_any_dye = any(kw in norm for kw in ("转换为", "变为", "转化")) and any(
            kw in norm for kw in ("雪花", "羽毛", "蔷薇", "月牙", "花色", "玫瑰")
        )
        if state.character_index == 6 and (is_star_or_rose_dye or "结晶" in offer.name or "生息" in offer.name):
            return 1.5, "06库拉蒂禁买星/玫染色火漆", -1
        if synergy.forbid_flush and (is_any_dye or "振翅" in offer.name or "结晶" in offer.name or "生息" in offer.name):
            return 1.5, "与四花色核互斥跳过单色染色火漆", -1

        is_clue_double = any(kw in norm for kw in ("线索数量加倍", "线索加倍", "线索翻倍", "溢流"))
        # 按 311 次历史商店实测买入率分层：
        # Tier S（50% 买入）：献礼(×2) / 取悦(×1.5)
        if any(kw in norm for kw in ("献礼", "献身", "x2可信度", "取悦", "愉悦", "x1.5可信度")):
            sc = 14.8
            reason = "Tier-S倍率强化火漆"
        elif is_clue_double:
            sc = 14.2 if budget >= 12 else 4.2
            reason = "Tier-A线索翻倍火漆" if budget >= 12 else "存款过低暂不买翻倍火漆"
        elif any(kw in norm for kw in ("熄迹", "蛰伏")):
            sc = 11.8
            reason = "Tier-A留手倍率火漆"
        elif any(kw in norm for kw in ("炼金", "形变", "任意花色")):
            sc = 10.8 if (synergy.forbid_flush or "flush" in directive.target_hands) else 8.0
            reason = "Tier-A万能花色火漆"
        elif is_any_dye or "振翅" in offer.name:
            sc = 12.2 if ("flush" in directive.target_hands or state.character_index == 6) else 4.5
            reason = "Tier-A同花染色火漆" if sc >= 10.0 else "非同花流跳过染色火漆"
        elif has_wax_collector and offer.price <= 3:
            sc = 11.5
            reason = "低价火漆喂火漆收藏家成长乘算"
        elif offer.price == 0:
            sc = 8.0
            reason = "免费火漆白拿"
        else:
            # 历史 0~4% 买入率的低效消耗火漆（衰变/生息/机遇/枷锁/威慑/升格/嬗变）默认跳过省钱
            sc = 3.6
            reason = "低效消耗火漆跳过省钱"

        low_clue_wax_floor = 15 if (keep_interest and state.character_index != 4) else 8
        if (
            offer.price > 0
            and not is_clue_double
            and not has_wax_collector
            and budget < low_clue_wax_floor
            and state.informants_used < state.informants_cap
        ):
            sc = min(sc, 3.8)
            reason = "低存款省钱留给知情者"
        return sc, reason, -1

    return 2.0, "未识别品类谨慎跳过", -1


def plan_shop_deterministic(
    offers: Sequence[ShopOffer],
    clues: int,
    state: TableState,
    *,
    owned_informants: Sequence[InformantEffect] = (),
    deck_suit_counts: Mapping[str, int] | None = None,
    est_round_power: int = 0,
    next_est_target: int = 0,
    urgent_power_gap: bool = False,
    observed_hand_avgs: Mapping[str, int] | None = None,
    reroll_cost: int = 5,
    rerolls_used: int = 0,
    max_rerolls: int = 2,
    keep_interest: bool = True,
    allow_auto_sell: bool = True,
) -> DeterministicShopPlan:
    """一体化本地确定性商店战略大脑（零 LLM 依赖，<2ms）。

    严格融合 311 次历史胜局商店规律与实机护栏：
    - 统一产出卖卡腾位/凑钱 + 购卡顺位 + 刷新决策 + 流派指令；
    - 严禁未满槽且预算充足时白卖知情者；严禁卖宿命或卖乘算核换普通卡；
    - 早中期战力稳过下关且未满 25 息前严禁空刷；超额(>25)/04 无息/后期缺乘算/危急期积极刷新（含满槽换代刷新）。
    """
    t0 = time.perf_counter()
    budget = max(0, int(clues))
    infs = list(owned_informants) if owned_informants else list(state.informants)
    directive = synthesize_strategy_directive(
        state,
        infs,
        observed_hand_avgs=observed_hand_avgs,
        deck_suit_counts=deck_suit_counts,
    )
    synergy = _build_synergy_profile(infs, directive)

    no_interest = int(state.character_index) == 4
    effective_keep_interest = bool(keep_interest) and not no_interest
    target_xmult = 2.5 if (int(state.character_index) == 2 and int(state.informants_cap) >= 6) else 2.0
    owned_xmult_eff = effective_xmult_score(infs)
    late_lack_xmult = int(state.round_index) >= 7 and owned_xmult_eff < target_xmult
    early_power_safe = (
        not no_interest
        and effective_keep_interest
        and not urgent_power_gap
        and int(state.round_index) <= 6
        and int(next_est_target) > 0
        and int(est_round_power) >= int(round(next_est_target * 1.25))
    )

    # 1) 评估全部商品（允许探测满槽换购时的知情者真实权重）
    evaluated: list[tuple[ShopOffer, str, float, str, int]] = []
    for off in offers:
        if off.sold_out or off.price < 0:
            continue
        kind = off.kind if off.kind != "unknown" else classify_shop_offer_kind(off.name, off.text)
        sc, reason, tier = _score_offer_for_deterministic_plan(
            off,
            state,
            infs,
            synergy,
            directive,
            keep_interest=effective_keep_interest,
            budget=budget,
            urgent_power_gap=urgent_power_gap,
            allow_auto_sell=allow_auto_sell,
            observed_hand_avgs=observed_hand_avgs,
            ignore_full_slot=allow_auto_sell,
        )
        evaluated.append((off, kind, sc, reason, tier))

    # 按品类顺位（知情者优先 -> 饮品 -> 火漆）+ 核心层级 + 得分 + 性价比降序
    evaluated.sort(
        key=lambda x: (
            _shop_kind_priority(x[1]),
            x[4] >= 2,
            x[2],
            x[2] / max(1, int(x[0].price)),
        ),
        reverse=True,
    )

    # 预先列出所有可出售的非宿命旧卡（按保留价值从低到高排序）
    sellable_owned: list[tuple[int, InformantEffect, int, float, str]] = []
    if allow_auto_sell and infs:
        for idx, eff in enumerate(infs):
            if _is_fated_informant(eff):
                continue
            otier = informant_order_priority(eff)[0]
            oval = score_owned_informant(eff)
            orole = informant_role_tag(eff)
            sellable_owned.append((idx, eff, otier, oval, orole))
        sellable_owned.sort(key=lambda x: (x[2], x[3]))

    def _pick_sell_candidate(
        new_tier: int,
        new_score: float,
        used_sell_idxs: set[int],
        *,
        for_cash_only: bool = False,
    ) -> int | None:
        """挑选一张最弱且符合安全红线的可售旧卡。"""
        for idx, _eff, otier, oval, orole in sellable_owned:
            if idx in used_sell_idxs:
                continue
            # 严禁卖乘算核去换非乘算卡
            if otier >= 2 and new_tier < 2:
                continue
            if new_tier >= 2:
                # 买乘算核/规则破壁：允许卖非宿命白板/经济/低分强加算(Tier<2)，或极高收益替换同级弱卡
                if otier < 2:
                    if not for_cash_only or oval < 25.0 or new_score >= oval + 8.0:
                        return idx
                elif otier == 2 and new_tier >= 3 and new_score >= oval + 14.0:
                    return idx
            else:
                # 买非乘算卡：仅满槽换代时允许卖明显更弱的白板或后期经济卡
                if for_cash_only:
                    continue
                if otier < 2 and (orole == "经济" and int(state.round_index) >= 8 or new_score >= oval + 8.0):
                    return idx
        return None

    rem_clues = budget
    inf_used = max(0, int(state.informants_used))
    inf_cap = max(1, int(state.informants_cap))
    wax_used = max(0, int(state.wax_used))
    wax_cap = max(0, int(state.wax_cap))

    sell_slots: list[int] = []
    sell_set: set[int] = set()
    buy_slots: list[int] = []
    buy_reasons: list[str] = []
    bought_xmult = False
    bought_inf_cnt = 0
    sim_owned: list[InformantEffect] = list(infs)

    for off, kind, sc, reason, tier in evaluated:
        min_buy_score = 4.5 if off.price == 0 else (10.0 if urgent_power_gap else 5.0)
        if sc < min_buy_score:
            continue
        if kind == "wax" and wax_used >= wax_cap:
            continue
        if urgent_power_gap and off.price > 0 and kind == "wax" and sc < 13.5:
            continue

        # 计算当前动态利息守线
        if effective_keep_interest and not urgent_power_gap:
            if rem_clues >= 25:
                step_reserve = 25
            elif rem_clues >= 10 or (rem_clues >= 5 and inf_used >= 1):
                step_reserve = (rem_clues // 5) * 5
            else:
                step_reserve = 0
        elif urgent_power_gap and not no_interest:
            step_reserve = 10 if rem_clues >= 15 else 0
        else:
            step_reserve = 0

        if kind == "informant":
            need_slot = inf_used >= inf_cap
            need_cash = off.price > rem_clues
            planned_sells: list[int] = []

            if need_slot or need_cash:
                if not allow_auto_sell:
                    continue
                # 严禁为普通低分卡卖卡腾位
                if need_slot and tier < 2 and sc < 13.5:
                    continue
                if need_cash and not need_slot and (tier < 2 or off.price > rem_clues + 4):
                    continue
                # 先腾 1 槽（若满槽），再按需补足 1~2 线索差额（绝不多卖）
                trial_used = set(sell_set)
                trial_clues = rem_clues
                if need_slot:
                    cand_s = _pick_sell_candidate(tier, sc, trial_used, for_cash_only=False)
                    if cand_s is None:
                        continue
                    planned_sells.append(cand_s)
                    trial_used.add(cand_s)
                    trial_clues += 2
                while trial_clues < off.price and len(planned_sells) < 2 and tier >= 2:
                    cand_s = _pick_sell_candidate(tier, sc, trial_used, for_cash_only=True)
                    if cand_s is None:
                        break
                    planned_sells.append(cand_s)
                    trial_used.add(cand_s)
                    trial_clues += 2
                if trial_clues < off.price:
                    continue
                # 再次核验：非必要不卖卡（买 1 卖多仅允许为了凑钱买乘算核）
                after_clues = trial_clues - off.price
            else:
                after_clues = rem_clues - off.price

            # 保息检查（破息仅允许 T0/T1 核心、前 2 张起步卡或免费卡）
            if (
                off.price > 0
                and step_reserve > 0
                and rem_clues >= step_reserve
                and after_clues < step_reserve
            ):
                inf_thresh = 10.0 if urgent_power_gap else 13.5
                is_exceptional = (
                    tier >= 2
                    or sc >= inf_thresh
                    or (inf_used == 0 and sc >= 5.5)
                    or (inf_used < 2 and sc >= 7.0)
                )
                if not is_exceptional:
                    continue

            # 确认执行卖卡与购入
            for s_idx in planned_sells:
                sell_slots.append(s_idx)
                sell_set.add(s_idx)
                rem_clues += 2
                inf_used = max(0, inf_used - 1)
            rem_clues -= off.price
            inf_used = min(inf_cap, inf_used + 1)
            buy_slots.append(int(off.slot_index))
            buy_reasons.append(f"买{off.name}({reason})")
            bought_inf_cnt += 1
            if tier >= 2:
                bought_xmult = True
            sim_owned = [eff for ix, eff in enumerate(infs) if ix not in sell_set]
            sim_owned.append(parse_informant_effect(off.name, off.text))
            continue

        # 饮品 / 火漆：绝不卖知情者去买
        if off.price > rem_clues:
            continue
        after_clues = rem_clues - off.price
        is_wax_clue_double = kind == "wax" and any(kw in off.text for kw in ("线索数量加倍", "线索加倍", "线索翻倍", "溢流"))
        if (
            off.price > 0
            and step_reserve > 0
            and rem_clues >= step_reserve
            and after_clues < step_reserve
        ):
            drink_thresh = 9.0 if urgent_power_gap else 11.5
            is_exceptional = (
                (kind == "drink" and sc >= drink_thresh and off.price <= 4)
                or (is_wax_clue_double and rem_clues >= 12)
                or (kind == "wax" and sc >= 14.5 and rem_clues >= 18)
            )
            if not is_exceptional:
                continue

        rem_clues = after_clues
        if kind == "wax":
            wax_used += 1
        buy_slots.append(int(off.slot_index))
        buy_reasons.append(f"买{off.name}({reason})")

    # 2) 硬护栏复核：若空槽和预算均已足够（理论上上面已保证，此处兜底绝不出现未满槽白卖）
    if sell_slots:
        free_init = max(0, inf_cap - max(0, int(state.informants_used)))
        total_buy_cost = sum(
            max(0, int(o.price)) for o in offers if int(o.slot_index) in buy_slots
        )
        cash_short = max(0, total_buy_cost - budget)
        need_cash_cnt = (cash_short + 1) // 2 if cash_short > 0 else 0
        need_slot_cnt = max(0, bought_inf_cnt - free_init)
        max_sells = max(need_slot_cnt, need_cash_cnt) if bought_inf_cnt > 0 else 0
        if len(sell_slots) > max_sells:
            sell_slots = sell_slots[:max_sells]
            sell_set = set(sell_slots)
            rem_clues = budget + len(sell_slots) * 2 - total_buy_cost
            inf_used = max(0, int(state.informants_used) - len(sell_slots)) + bought_inf_cnt

    # 3) 刷新决策（对齐实机 146/311 高胜率刷新规律：支持买饮品后再刷与满槽换代刷新）
    sim_xmult_eff = effective_xmult_score(sim_owned)
    has_sellable_weak_for_xmult = bool(
        allow_auto_sell
        and any(idx not in sell_set and otier < 2 for idx, _e, otier, _ov, _or in sellable_owned)
    )
    can_gain_xmult = (inf_used < inf_cap) or has_sellable_weak_for_xmult
    min_after_reroll = 2 if (urgent_power_gap or late_lack_xmult) else 6
    can_afford_reroll = (
        int(rerolls_used) < int(max_rerolls)
        and rem_clues >= int(reroll_cost) + min_after_reroll
    )

    should_reroll = False
    diag_parts: list[str] = []
    if can_afford_reroll and not bought_xmult:
        if early_power_safe and (rem_clues - int(reroll_cost)) < 25:
            should_reroll = False
            diag_parts.append(f"优先攒满息({rem_clues}<25+{reroll_cost})")
        elif urgent_power_gap:
            should_reroll = True
        elif late_lack_xmult and can_gain_xmult:
            should_reroll = True
        elif no_interest and (can_gain_xmult or sim_xmult_eff < target_xmult):
            should_reroll = True
        elif rem_clues >= 25 + int(reroll_cost) and (can_gain_xmult or sim_xmult_eff < target_xmult):
            should_reroll = True

    # 若买了卡后更新一次流派指令（反映刚入手的新核心）
    if bought_inf_cnt > 0:
        directive = synthesize_strategy_directive(
            state,
            sim_owned,
            observed_hand_avgs=observed_hand_avgs,
            deck_suit_counts=deck_suit_counts,
        )

    summary_bits: list[str] = []
    if sell_slots:
        sold_names = "/".join(infs[i].name for i in sell_slots if i < len(infs))
        summary_bits.append(f"卖{sold_names}腾位")
    if buy_reasons:
        summary_bits.append("，".join(buy_reasons))
    if should_reroll:
        tag = "危急破息刷新" if urgent_power_gap else ("缺乘算刷新" if late_lack_xmult else "超额线索刷新")
        summary_bits.append(f"{tag}找乘算核(余{rem_clues})")
    elif not summary_bits:
        if effective_keep_interest and rem_clues >= 5:
            summary_bits.append(f"留{rem_clues}线索吃利息+{_interest_for_clues(rem_clues)}")
        else:
            summary_bits.append(f"本页无高性价比目标(余{rem_clues}线索)")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return DeterministicShopPlan(
        sell_owned_slots=tuple(sell_slots),
        buy_slots=tuple(buy_slots),
        should_reroll=should_reroll,
        directive=directive,
        reason="；".join(summary_bits),
        diag="; ".join(diag_parts),
        elapsed_ms=elapsed_ms,
    )
