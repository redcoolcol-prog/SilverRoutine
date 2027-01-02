"""「红藤秘弈」纯规则引擎：52 张标准牌、9 大牌型判定、知情者词条解析与计分公式。

完全基于干净室扑克规则与实时 OCR 文本解析，不爬取也不内置任何第三方 Wiki 图鉴数据。
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

# 四种 HSV 色相正交花色
SUITS: tuple[str, ...] = ("star", "moon", "feather", "rose")
SUIT_NAMES_ZH: dict[str, str] = {
    "star": "星",
    "moon": "月",
    "feather": "羽",
    "rose": "玫",
}
SUIT_FULL_NAMES_ZH: dict[str, str] = {
    "star": "八芒星",
    "moon": "弯月",
    "feather": "孔雀羽",
    "rose": "玫瑰",
}
SUIT_GLYPHS: dict[str, str] = {
    "star": "✦",
    "moon": "☾",
    "feather": "❦",
    "rose": "✿",
}
SUIT_COLORS_HEX: dict[str, str] = {
    "star": "#4E82E8",
    "moon": "#E2B857",
    "feather": "#43C2A3",
    "rose": "#D95757",
}

# 标准点数：2..10, 11=J, 12=Q, 13=K, 14=A
RANKS: tuple[int, ...] = tuple(range(2, 15))
RANK_LABELS: dict[int, str] = {
    2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10",
    11: "J", 12: "Q", 13: "K", 14: "A",
}
_LABEL_TO_RANK: dict[str, int] = {v: k for k, v in RANK_LABELS.items()}
_LABEL_TO_RANK.update({"ACE": 14, "KING": 13, "QUEEN": 12, "JACK": 11})

# 12 大扑克牌型（含高阶隐藏牌型：同花五条/同花葫芦/五条 + 经典 9 大牌型，按强弱顺序）
HAND_TYPES_ORDER: tuple[str, ...] = (
    "flush_five",
    "flush_house",
    "five_of_a_kind",
    "straight_flush",
    "four_of_a_kind",
    "full_house",
    "flush",
    "straight",
    "three_of_a_kind",
    "two_pair",
    "one_pair",
    "high_card",
)
HAND_TYPE_NAMES_ZH: dict[str, str] = {
    "flush_five": "同花五条",
    "flush_house": "同花葫芦",
    "five_of_a_kind": "五条",
    "straight_flush": "同花顺",
    "four_of_a_kind": "四条",
    "full_house": "三二互补",
    "flush": "同花",
    "straight": "顺子",
    "three_of_a_kind": "三条",
    "two_pair": "两对",
    "one_pair": "成对",
    "high_card": "单牌",
}
HAND_TYPE_RANK: dict[str, int] = {name: len(HAND_TYPES_ORDER) - i for i, name in enumerate(HAND_TYPES_ORDER)}


@dataclass(frozen=True)
class HandBaseScore:
    """某牌型的基础分与每级成长值（传闻 × 可信度）。"""

    rumor: int
    cred: float
    step_rumor: int
    step_cred: float

    def at_level(self, level: int) -> tuple[int, float]:
        lvl = max(1, int(level))
        return self.rumor + self.step_rumor * (lvl - 1), self.cred + self.step_cred * (lvl - 1)


# 9 大常规牌型真实 1 级底分与每级成长率（+ 3 种高阶隐藏牌型）
DEFAULT_HAND_BASE_SCORES: dict[str, HandBaseScore] = {
    "flush_five": HandBaseScore(160, 16.0, 50, 5.0),
    "flush_house": HandBaseScore(140, 14.0, 40, 5.0),
    "five_of_a_kind": HandBaseScore(120, 12.0, 35, 4.0),
    "straight_flush": HandBaseScore(100, 10.0, 40, 5.0),
    "four_of_a_kind": HandBaseScore(80, 8.0, 40, 4.0),
    "full_house": HandBaseScore(60, 6.0, 25, 3.0),
    "flush": HandBaseScore(50, 6.0, 15, 3.0),
    "straight": HandBaseScore(40, 4.0, 30, 3.0),
    "three_of_a_kind": HandBaseScore(40, 3.0, 20, 2.0),
    "two_pair": HandBaseScore(40, 2.0, 20, 2.0),
    "one_pair": HandBaseScore(30, 2.0, 15, 2.0),
    "high_card": HandBaseScore(10, 1.0, 10, 2.0),
}

# 实战极难凑出或低上限冷门牌型（无对应专属知情者支撑时，商店绝不花钱买其升级饮品）
HARD_UNRELIABLE_HANDS: frozenset[str] = frozenset(
    {"four_of_a_kind", "straight_flush", "five_of_a_kind", "flush_house", "flush_five", "high_card"}
)

# 商店饮品/拉格汽水牌型优先级权重（聚焦常用易成牌型；四家族/同花顺/五条等极难抽牌型大幅降权）
HAND_FREQUENCY_WEIGHT: dict[str, float] = {
    "flush": 1.65,
    "full_house": 1.55,
    "straight": 1.40,
    "two_pair": 1.25,
    "one_pair": 1.15,
    "three_of_a_kind": 1.10,
    "four_of_a_kind": 0.45,
    "straight_flush": 0.35,
    "five_of_a_kind": 0.35,
    "flush_house": 0.35,
    "flush_five": 0.30,
    "high_card": 0.35,
}

# 牌型关键词匹配表（长词优先，避免「同花顺」误命中「同花」或「顺子」；兼容游戏内全部牌型别称）
_HAND_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("同花五条", "flush_five"),
    ("同花葫芦", "flush_house"),
    ("五条", "five_of_a_kind"),
    ("同花顺", "straight_flush"),
    ("族中秘闻", "straight_flush"),
    ("四条", "four_of_a_kind"),
    ("铁支", "four_of_a_kind"),
    ("四家族", "four_of_a_kind"),
    ("三二互补", "full_house"),
    ("三二互证", "full_house"),
    ("三二互證", "full_house"),
    ("葫芦", "full_house"),
    ("满堂红", "full_house"),
    ("同花", "flush"),
    ("同族", "flush"),
    ("顺子", "straight"),
    ("连环", "straight"),
    ("三条", "three_of_a_kind"),
    ("三方", "three_of_a_kind"),
    ("两对", "two_pair"),
    ("双发", "two_pair"),
    ("成对", "one_pair"),
    ("一对", "one_pair"),
    ("对子", "one_pair"),
    ("散证", "high_card"),
    ("散證", "high_card"),
    ("高牌", "high_card"),
    ("单牌", "high_card"),
)

_SUIT_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("八芒星", "star"),
    ("雪花", "star"),
    ("霜雪", "star"),
    ("深蓝", "star"),
    ("星辰", "star"),
    ("星", "star"),
    ("月牙", "moon"),
    ("弯月", "moon"),
    ("双环", "moon"),
    ("金月", "moon"),
    ("月", "moon"),
    ("孔雀羽", "feather"),
    ("羽毛", "feather"),
    ("长风", "feather"),
    ("青绿", "feather"),
    ("羽", "feather"),
    ("蔷薇", "rose"),
    ("血蔷", "rose"),
    ("玫瑰", "rose"),
    ("暗红", "rose"),
    ("红藤", "rose"),
    ("玫", "rose"),
)

# OCR 常见误识修正（用于左上角点数精裁识别）
_OCR_RANK_ALIAS: dict[str, str] = {
    "I0": "10",
    "L0": "10",
    "l0": "10",
    "1O": "10",
    "1o": "10",
    "IO": "10",
    "O": "Q",
    "0": "Q",
    "l": "J",
}


def rank_label(rank: int) -> str:
    """将内部点数 (2..14) 转为显示字符 ('2'..'10','J','Q','K','A')。"""
    return RANK_LABELS[int(rank)]


def parse_rank(raw: str) -> int | None:
    """把 OCR 或用户输入文本规范化为点数 (2..14)。"""
    if raw is None:
        return None
    s = str(raw).strip().replace(" ", "")
    if not s:
        return None
    if s in _OCR_RANK_ALIAS:
        s = _OCR_RANK_ALIAS[s]
    s_up = s.upper()
    if s_up in _LABEL_TO_RANK:
        return _LABEL_TO_RANK[s_up]
    # 处理 "A." / "[K]" / "10星" 等带杂字符情况
    m = re.search(r"(10|[2-9]|A|K|Q|J)", s_up)
    if m:
        return _LABEL_TO_RANK.get(m.group(1))
    return None


def rank_chips(rank: int) -> int:
    """单张扑克牌基础传闻点数（A=11, K/Q/J/10=10, 2..9=面值）。"""
    r = int(rank)
    if r == 14:
        return 11
    if r >= 10:
        return 10
    return max(2, r)


@dataclass(frozen=True)
class Card:
    """标准单张扑克牌模型（支持无点数花色的混沌/石刻增强牌与留手触发倍率）。"""

    rank: int
    suit: str
    enhancement: str = ""  # "" | "stone"（无点数花色高传闻附带牌，如混沌印记）
    seal: str = ""
    bonus_chips: int = 0
    bonus_mult: float = 0.0
    mult_factor: float = 1.0
    hold_mult: float = 1.0  # 留在手牌中时触发的可信度倍率（如蛰伏印记 ×1.5）

    def __post_init__(self) -> None:
        if self.rank not in RANK_LABELS:
            raise ValueError(f"无效点数: {self.rank!r}（应为 2..14）")
        if self.suit not in SUITS:
            raise ValueError(f"无效花色: {self.suit!r}（应为 {SUITS}）")

    @property
    def is_stone(self) -> bool:
        return self.enhancement == "stone"

    @property
    def chip_value(self) -> int:
        if self.is_stone:
            return int(self.bonus_chips) if self.bonus_chips > 0 else 50
        return rank_chips(self.rank) + int(self.bonus_chips)

    @property
    def label(self) -> str:
        if self.is_stone:
            return "❖混沌"
        return f"{SUIT_GLYPHS[self.suit]}{rank_label(self.rank)}"

    @property
    def code(self) -> str:
        if self.is_stone:
            return f"stone:{self.chip_value}"
        return f"{self.suit}:{rank_label(self.rank)}"

    @property
    def key(self) -> tuple[int, str]:
        if self.is_stone:
            return (0, "stone")
        return (self.rank, self.suit)

    @property
    def is_face(self) -> bool:
        return (not self.is_stone) and self.rank in (11, 12, 13)


@dataclass(frozen=True)
class HandCard:
    """手牌区识别到的实体卡片（含画面位置与选中态）。"""

    card: Card
    slot_index: int  # 0-indexed，自左向右
    rect: tuple[int, int, int, int]
    center: tuple[int, int]
    selected: bool = False
    confidence: float = 1.0


@dataclass(frozen=True)
class HandEvaluation:
    """一次牌型判定的完整结果。"""

    hand_type: str
    hand_name: str
    scoring_cards: tuple[Card, ...]
    rank_strength: int


@dataclass(frozen=True)
class StrategyDirective:
    """AI 战略大脑产出的本局宏观指令（注入本地精算器、火漆策略与位置联动排位，毫秒级生效）。"""

    archetype: str = ""
    target_hands: tuple[str, ...] = ()
    target_suit: str | None = None
    prefer_ranks: tuple[int, ...] = ()
    hold_ranks: tuple[int, ...] = ()
    prefer_zero_discard: bool = False
    wax_priority: str = ""
    preferred_order: tuple[str, ...] = ()  # 仅在存在「复制相邻/上方/下方」等位置联动卡时，按名称自上而下排位
    notes: str = ""

    @property
    def is_active(self) -> bool:
        return bool(
            self.archetype
            or self.target_hands
            or self.target_suit
            or self.prefer_ranks
            or self.hold_ranks
            or self.prefer_zero_discard
            or self.preferred_order
        )


@dataclass(frozen=True)
class InformantEffect:
    """通用知情者被动效果结构（由正则或 AI 词条编译器解析得出）。"""

    name: str
    raw_text: str
    add_rumor: int = 0
    add_cred: float = 0.0
    mult_cred: float = 1.0
    required_hand: str | None = None
    excluded_hand: str | None = None  # 否定牌型条件（如「互斥集：打出不含对子时」），包含该牌型时不触发
    required_suit: str | None = None
    required_ranks: tuple[int, ...] = ()
    parity: str | None = None  # "odd" | "even" | None
    face_only: bool = False
    trigger_scope: str = "hand"  # "hand" | "per_card"
    max_cards: int | None = None
    conditional_uncertain: bool = False  # 含概率/未建模苛刻条件/尚未叠层的成长描述，牌桌保底算分时不虚高计入
    # AI 词条编译增强字段（默认空/1.0，完全向后兼容纯正则解析）
    condition_tag: str = ""  # "" | "always" | "zero_discards" | "last_play" | "all_four_suits" | "held_rank" | "held_face" | "scaling"
    hold_trigger_ranks: tuple[int, ...] = ()
    hold_trigger_mult: float = 1.0

    @property
    def is_recognized(self) -> bool:
        return self.add_rumor != 0 or self.add_cred != 0.0 or self.mult_cred != 1.0 or self.hold_trigger_mult > 1.0

    def matches_hand(self, hand_type: str, cards: Sequence[Card]) -> bool:
        if self.max_cards is not None and len(cards) > self.max_cards:
            return False
        if self.required_hand is not None and not _hand_contains(hand_type, self.required_hand, cards):
            return False
        if self.excluded_hand is not None and _hand_contains(hand_type, self.excluded_hand, cards):
            return False
        return True

    def matches_state(self, state: TableState, cards: Sequence[Card]) -> bool:
        """校验对局状态与计分牌前置条件（如剩余弃牌为0、最后1手、计分牌包含全部四花色）。"""
        tag = self.condition_tag
        if not tag or tag in ("always", "scaling"):
            return True
        if tag == "zero_discards":
            return int(state.discards_left) == 0
        if tag == "last_play":
            return int(state.plays_left) == 1
        if tag == "all_four_suits":
            regular_suits = {c.suit for c in cards if not c.is_stone}
            return len(regular_suits) >= 4
        if tag in ("held_rank", "held_face"):
            # 留手触发型由手牌组合评估器按未打出的手牌动态乘算，不在出牌计分循环里直接加
            return False
        return False

    def matches_card(self, card: Card) -> bool:
        if self.required_suit is not None and card.suit != self.required_suit:
            return False
        if self.required_ranks and card.rank not in self.required_ranks:
            return False
        if self.face_only and not card.is_face:
            return False
        if self.parity == "odd" and card.rank not in (3, 5, 7, 9, 14):
            return False
        if self.parity == "even" and card.rank not in (2, 4, 6, 8, 10):
            return False
        return True


def _hand_contains(actual_type: str, required_type: str, cards: Sequence[Card]) -> bool:
    """判断打出的牌是否「包含」某牌型（如葫芦包含三条和成对，同花顺包含同花和顺子）。"""
    if actual_type == required_type:
        return True
    counts = Counter(c.rank for c in cards)
    freq_values = sorted(counts.values(), reverse=True)
    if required_type == "one_pair":
        return bool(freq_values and freq_values[0] >= 2)
    if required_type == "two_pair":
        return len([v for v in freq_values if v >= 2]) >= 2
    if required_type == "three_of_a_kind":
        return bool(freq_values and freq_values[0] >= 3)
    if required_type == "four_of_a_kind":
        return bool(freq_values and freq_values[0] >= 4)
    if required_type == "flush":
        return actual_type in ("straight_flush", "flush_house", "flush_five") or (len(cards) == 5 and len({c.suit for c in cards}) == 1)
    if required_type == "straight":
        return actual_type == "straight_flush" or _is_straight(cards)
    if required_type == "full_house":
        return actual_type in ("full_house", "flush_house")
    if required_type == "five_of_a_kind":
        return bool(freq_values and freq_values[0] >= 5)
    if required_type == "high_card":
        return len(cards) >= 1
    return False


def _normalize_effect_text(text: str) -> str:
    s = str(text or "")
    s = s.replace("＋", "+").replace("×", "x").replace("✕", "x").replace("X", "x").replace("*", "x")
    s = s.replace(" ", "").replace("\n", "")
    return s


def _match_hand_keyword(text: str) -> str | None:
    """从文本中匹配扑克牌型关键词，防止「不同花色 / 相同花色 / 同花色」误命中牌型「同花」(flush)。"""
    for kw, htype in _HAND_KEYWORDS:
        if kw == "同花":
            if re.search(r"(?<![不相])同花(?!色)", text):
                return htype
            continue
        if kw in text:
            return htype
    return None


def _match_excluded_hand_keyword(text: str) -> str | None:
    """识别否定牌型表述（如「不含对子」「不包含两对」「未包含三二互补」），防止反向误判成 required_hand。"""
    for m in re.finditer(r"(?:不含|不包含|未包含|没有|不为|非)([^，,。；;\n+x]{1,8})", text):
        ht = _match_hand_keyword(m.group(1))
        if ht is not None:
            return ht
    return None


def parse_informant_effect(name: str, text: str) -> InformantEffect:
    """用通用正则从 OCR 效果描述中提取条件与数值加成。"""
    norm = _normalize_effect_text(text)

    excluded_hand: str | None = _match_excluded_hand_keyword(norm)
    required_hand: str | None = _match_hand_keyword(norm)
    if excluded_hand is not None and required_hand == excluded_hand:
        required_hand = None

    matched_suits = {suit for kw, suit in _SUIT_KEYWORDS if kw in norm}
    is_all_four_suits_cond = (
        len(matched_suits) >= 4
        or any(
            kw in norm
            for kw in (
                "全部花色",
                "四种花色",
                "4种花色",
                "所有花色",
                "四种不同花色",
                "4种不同花色",
                "全部四种",
                "全部4种",
                "所有四种",
                "所有4种",
                "四花色",
                "4花色",
            )
        )
    )

    required_suit: str | None = None
    if is_all_four_suits_cond and required_hand == "flush":
        required_hand = None
    if not is_all_four_suits_cond:
        for kw, suit in _SUIT_KEYWORDS:
            if kw in norm:
                required_suit = suit
                break

    # 判断触发粒度：每张符合条件的计分牌 vs 整手牌
    per_card = any(tok in norm for tok in ("每张", "打出的每", "计分的每", "逐张"))
    if required_suit and any(tok in norm for tok in ("花色牌", "牌时", "触发", "计分时")):
        per_card = True

    face_only = any(tok in norm for tok in ("人头牌", "花牌", "宫廷牌", "人物传闻"))
    parity: str | None = None
    if "奇数" in norm or "单数" in norm:
        parity = "odd"
    elif "偶数" in norm or "双数" in norm:
        parity = "even"

    required_ranks: tuple[int, ...] = ()
    if re.search(r"包含[AKQJ]|每张[AKQJ]|[AKQJ]牌|计分时[，,]?[AKQJ]|[AKQJ][与和、/][AKQJ]", norm):
        ranks_found: list[int] = []
        for ch, val in (("A", 14), ("K", 13), ("Q", 12), ("J", 11)):
            if re.search(rf"(?:每张|包含|打出|计分时?[，,]?|[AKQJ][与和、/])[^+x]{{0,4}}{ch}", norm) or re.search(
                rf"{ch}(?:[与和、/][AKQJ]|牌)", norm
            ):
                ranks_found.append(val)
        required_ranks = tuple(sorted(set(ranks_found)))

    # 如「计分时，K与Q x2可信度」「偶数传闻（10、8、6、4、2）计分时 +4可信度」「人物传闻计分时」均为逐张计分触发
    if "计分时" in norm and (required_ranks or parity or face_only or required_suit):
        per_card = True

    max_cards: int | None = None
    m_max = re.search(r"(?:不超过|少于或等于|<=|至多)(\d)张", norm)
    if m_max:
        max_cards = int(m_max.group(1))

    # 解析 +N 传闻 / +N 可信度 / xN 倍率：
    # 若文本显式写出「当前+N / 当前xM」实际叠加值，优先只从当前段提取生效数值，避免把成长增量错当成基础值叠加。
    cur_match = re.search(r"(?:当前|目前|已有|已累计)[^。；\n]{0,24}", norm)
    val_scope = cur_match.group(0) if cur_match is not None else norm

    # 识别成长叠层型（未提供「当前」实际值时初始为 0/x1）与概率/未建模苛刻前置条件，避免算牌器虚高误判一击斩杀
    is_scaling_rule = any(
        kw in norm
        for kw in (
            "这名知情者获得",
            "每回合获得",
            "每次打出",
            "每弃",
            "每摧毁",
            "每删除",
            "每饮用",
            "每跳过",
            "每使用",
            "每增加",
            "每张被摧毁",
            "等级总和",
            "比完整牌组少",
        )
    )
    # 标注已识别的状态前置条件标签（供有效乘算统计、算牌器协同与角色标签精准区分）：
    # - last_play / zero_discards 保留 conditional_uncertain=True（未启用 AI 词条编译时保守不虚高，启用 AI 编译解锁）；
    # - all_four_suits（如「博爱」）已在本地 score_hand 按计分牌精确校验四花色，若无其他未建模条件则直接生效。
    is_last_play_cond = any(kw in norm for kw in ("最后一次出牌", "最后1次出牌", "最后一次", "最后1次", "剩余出牌为1", "仅剩1次出牌"))
    is_zero_disc_cond = any(
        kw in norm
        for kw in ("剩余弃牌为0", "剩余弃牌次数为0", "弃牌次数为0", "没有弃牌", "无剩余弃牌", "没有剩余弃牌")
    )
    condition_tag = ""
    if is_last_play_cond:
        condition_tag = "last_play"
    elif is_zero_disc_cond:
        condition_tag = "zero_discards"
    elif is_all_four_suits_cond:
        condition_tag = "all_four_suits"

    extra_uncertain_kws = (
        "概率",
        "几率",
        "随机",
        "首次打出",
        "第一次打出",
        "未弃牌",
        "每有一个空",
        "每个空",
        "空知情者",
        "空槽",
        "牌组中每",
        "连续",
        "不重复",
        "不同牌型",
        "相同牌型",
        "恰好",
        "正好",
        "留在手牌",
        "手牌中",
        "未使用",
        "最左侧",
        "最右侧",
        "第一张",
        "最后一张",
        "出售",
        "购买",
        "商店",
        "跳过",
        "自毁",
    )
    generic_if_kws = ("若", "如果", "仅当", "只有")
    has_uncertain_cond = (
        is_last_play_cond
        or is_zero_disc_cond
        or any(kw in norm for kw in extra_uncertain_kws)
        or (not is_all_four_suits_cond and any(kw in norm for kw in generic_if_kws))
        or bool(re.search(r"\d+/\d+概率|\d+/\d+几率", norm))
    )
    conditional_uncertain = has_uncertain_cond or (is_scaling_rule and cur_match is None)

    add_rumor = 0
    add_cred = 0.0
    mult_cred = 1.0

    for m in re.finditer(r"\+(\d+(?:\.\d+)?)\s*(传闻|筹码|点数)", val_scope):
        add_rumor += int(round(float(m.group(1))))
    if add_rumor == 0:
        for m in re.finditer(r"(传闻|筹码)\+(\d+(?:\.\d+)?)", val_scope):
            add_rumor += int(round(float(m.group(2))))

    for m in re.finditer(r"\+(\d+(?:\.\d+)?)\s*(可信度|可信|倍率)", val_scope):
        add_cred += float(m.group(1))
    if add_cred == 0.0:
        for m in re.finditer(r"(可信度|可信|倍率)\+(\d+(?:\.\d+)?)", val_scope):
            add_cred += float(m.group(2))

    for m in re.finditer(r"x(\d+(?:\.\d+)?)\s*(?:可信度|可信|倍率)?", val_scope):
        val = float(m.group(1))
        if 1.0 < val <= 15.0:
            mult_cred *= val
    if mult_cred == 1.0:
        for m in re.finditer(r"(?:可信度|可信|倍率)x(\d+(?:\.\d+)?)", val_scope):
            val = float(m.group(1))
            if 1.0 < val <= 15.0:
                mult_cred *= val

    return InformantEffect(
        name=str(name or "").strip(),
        raw_text=str(text or "").strip(),
        add_rumor=add_rumor,
        add_cred=add_cred,
        mult_cred=mult_cred,
        required_hand=required_hand,
        excluded_hand=excluded_hand,
        required_suit=required_suit,
        required_ranks=required_ranks,
        parity=parity,
        face_only=face_only,
        trigger_scope="per_card" if per_card else "hand",
        max_cards=max_cards,
        conditional_uncertain=conditional_uncertain,
        condition_tag=condition_tag,
    )


def compile_informant_effect_local(eff: InformantEffect) -> InformantEffect:
    """纯本地确定性词条编译（零 LLM 依赖）：解锁零弃牌、末手、留手触发与成长卡「当前」实时数值。

    保持与 ``parse_informant_effect`` 解耦：原始解析器仍保守标 ``conditional_uncertain=True``，
    调用本函数后在本地算牌器中安全激活可精确校验的状态/留手/当前成长增益。
    """
    if not eff.conditional_uncertain and eff.condition_tag not in ("", "scaling"):
        return eff
    norm = _normalize_effect_text(f"{eff.name} {eff.raw_text}")
    if not norm:
        return eff

    # 随机/概率/自毁类仍保持保守不虚高
    if any(kw in norm for kw in ("概率", "几率", "随机", "自毁")) or re.search(r"\d+/\d+概率|\d+/\d+几率", norm):
        return eff

    # 1) 留手触发倍率（如「留在手牌中的每张 K 触发 ×1.5 可信度」或「手牌中人物牌 ×1.5」）
    if any(kw in norm for kw in ("留在手牌", "手牌中的", "手牌中每张", "手牌中若有")):
        m_hm = re.search(r"x(\d+(?:\.\d+)?)\s*(?:可信度|可信|倍率)?", norm)
        if m_hm is None:
            m_hm = re.search(r"(?:可信度|可信|倍率)x(\d+(?:\.\d+)?)", norm)
        hold_mult = float(m_hm.group(1)) if m_hm is not None else 1.0
        if 1.0 < hold_mult <= 4.0:
            is_hold_face = any(kw in norm for kw in ("人物", "人头"))
            hold_ranks: list[int] = []
            if is_hold_face:
                hold_ranks = [11, 12, 13]
            else:
                for ch, val in (("A", 14), ("K", 13), ("Q", 12), ("J", 11)):
                    if re.search(rf"(?:每张|手牌中[的每]?|留在手牌中?[的每]?|[AKQJ][与和、/])[^+x]{{0,6}}{ch}", norm):
                        hold_ranks.append(val)
                for m_num in re.finditer(r"(?:每张|手牌中[的每]?|留在手牌中?[的每]?)[^\d]{0,4}(10|[2-9])", norm):
                    hold_ranks.append(int(m_num.group(1)))
            if is_hold_face or hold_ranks:
                return InformantEffect(
                    name=eff.name,
                    raw_text=eff.raw_text,
                    add_rumor=0,
                    add_cred=0.0,
                    mult_cred=1.0,
                    required_hand=eff.required_hand,
                    excluded_hand=eff.excluded_hand,
                    required_suit=eff.required_suit,
                    required_ranks=eff.required_ranks,
                    parity=eff.parity,
                    face_only=eff.face_only,
                    trigger_scope="hand",
                    max_cards=eff.max_cards,
                    conditional_uncertain=False,
                    condition_tag="held_face" if is_hold_face else "held_rank",
                    hold_trigger_ranks=tuple(sorted(set(hold_ranks))),
                    hold_trigger_mult=round(hold_mult, 4),
                )

    # 2) 本地 score_hand 已精确校验的状态前置条件：zero_discards / last_play / all_four_suits
    if eff.condition_tag in ("zero_discards", "last_play", "all_four_suits"):
        has_gain = eff.add_rumor > 0 or eff.add_cred > 0.0 or eff.mult_cred > 1.0
        # 仅在没有其余不可建模限制词（如“首次打出/连续/不重复”）时解锁
        hard_unknown = any(
            kw in norm
            for kw in ("首次打出", "第一次打出", "连续", "不重复", "不同牌型", "相同牌型", "最左侧", "最右侧")
        )
        if has_gain and not hard_unknown:
            return InformantEffect(
                name=eff.name,
                raw_text=eff.raw_text,
                add_rumor=eff.add_rumor,
                add_cred=eff.add_cred,
                mult_cred=eff.mult_cred,
                required_hand=eff.required_hand,
                excluded_hand=eff.excluded_hand,
                required_suit=eff.required_suit,
                required_ranks=eff.required_ranks,
                parity=eff.parity,
                face_only=eff.face_only,
                trigger_scope=eff.trigger_scope,
                max_cards=eff.max_cards,
                conditional_uncertain=False,
                condition_tag=eff.condition_tag,
                hold_trigger_ranks=eff.hold_trigger_ranks,
                hold_trigger_mult=eff.hold_trigger_mult,
            )

    # 3) 成长叠层卡：文本明确给出「当前/目前/已有/已累计」实时叠加值时直接本地解锁
    cur_match = re.search(r"(?:当前|目前|已有|已累计)[^。；\n]{0,28}", norm)
    if cur_match is not None:
        seg = cur_match.group(0)
        add_r = 0
        for m in re.finditer(r"\+(\d+(?:\.\d+)?)\s*(?:传闻|筹码|点数)", seg):
            add_r += int(round(float(m.group(1))))
        if add_r == 0:
            for m in re.finditer(r"(?:传闻|筹码)\+(\d+(?:\.\d+)?)", seg):
                add_r += int(round(float(m.group(1))))
        add_c = 0.0
        for m in re.finditer(r"\+(\d+(?:\.\d+)?)\s*(?:可信度|可信|倍率)", seg):
            add_c += float(m.group(1))
        if add_c == 0.0:
            for m in re.finditer(r"(?:可信度|可信|倍率)\+(\d+(?:\.\d+)?)", seg):
                add_c += float(m.group(1))
        mult_c = 1.0
        for m in re.finditer(r"x(\d+(?:\.\d+)?)\s*(?:可信度|可信|倍率)?", seg):
            v = float(m.group(1))
            if 1.0 < v <= 15.0:
                mult_c *= v
        if mult_c == 1.0:
            for m in re.finditer(r"(?:可信度|可信|倍率)x(\d+(?:\.\d+)?)", seg):
                v = float(m.group(1))
                if 1.0 < v <= 15.0:
                    mult_c *= v
        if add_r > 0 or add_c > 0.0 or mult_c > 1.0:
            return InformantEffect(
                name=eff.name,
                raw_text=eff.raw_text,
                add_rumor=add_r,
                add_cred=add_c,
                mult_cred=mult_c,
                required_hand=eff.required_hand,
                excluded_hand=eff.excluded_hand,
                required_suit=eff.required_suit,
                required_ranks=eff.required_ranks,
                parity=eff.parity,
                face_only=eff.face_only,
                trigger_scope=eff.trigger_scope,
                max_cards=eff.max_cards,
                conditional_uncertain=False,
                condition_tag="scaling",
                hold_trigger_ranks=eff.hold_trigger_ranks,
                hold_trigger_mult=eff.hold_trigger_mult,
            )
    return eff


def _is_straight(cards: Sequence[Card]) -> bool:
    """判断 5 张牌是否构成顺子（含 A-2-3-4-5 最小顺子）。"""
    if len(cards) != 5:
        return False
    ranks = sorted({c.rank for c in cards})
    if len(ranks) != 5:
        return False
    if ranks[-1] - ranks[0] == 4:
        return True
    return ranks == [2, 3, 4, 5, 14]


def classify_hand(cards: Sequence[Card]) -> HandEvaluation:
    """判定 1~5 张牌的最强扑克牌型（含高阶隐藏牌型、经典 9 大牌型，以及无点数花色的混沌/石刻附带计分牌）。"""
    if not cards:
        raise ValueError("至少需要 1 张牌才能判定牌型")
    if len(cards) > 5:
        raise ValueError(f"单次最多打出 5 张牌，当前传入 {len(cards)} 张")

    regular = [c for c in cards if not c.is_stone]
    stones = tuple(c for c in cards if c.is_stone)
    if not regular:
        return HandEvaluation("high_card", HAND_TYPE_NAMES_ZH["high_card"], stones, HAND_TYPE_RANK["high_card"])

    is_flush = len(regular) == 5 and len({c.suit for c in regular}) == 1
    is_straight = _is_straight(regular)

    by_rank: dict[int, list[Card]] = {}
    for c in regular:
        by_rank.setdefault(c.rank, []).append(c)
    groups = sorted(by_rank.values(), key=lambda g: (len(g), g[0].rank), reverse=True)
    sizes = [len(g) for g in groups]

    # 高阶隐藏牌型（通过火漆复制/改造牌组产生）
    if sizes[0] >= 5:
        htype = "flush_five" if is_flush else "five_of_a_kind"
        return HandEvaluation(htype, HAND_TYPE_NAMES_ZH[htype], tuple(groups[0][:5]) + stones, HAND_TYPE_RANK[htype])
    if is_flush and sizes == [3, 2]:
        return HandEvaluation("flush_house", HAND_TYPE_NAMES_ZH["flush_house"], tuple(groups[0] + groups[1]) + stones, HAND_TYPE_RANK["flush_house"])
    if is_flush and is_straight:
        return HandEvaluation("straight_flush", HAND_TYPE_NAMES_ZH["straight_flush"], tuple(regular) + stones, HAND_TYPE_RANK["straight_flush"])

    if sizes[0] >= 4:
        return HandEvaluation("four_of_a_kind", HAND_TYPE_NAMES_ZH["four_of_a_kind"], tuple(groups[0][:4]) + stones, HAND_TYPE_RANK["four_of_a_kind"])
    if sizes == [3, 2]:
        return HandEvaluation("full_house", HAND_TYPE_NAMES_ZH["full_house"], tuple(groups[0] + groups[1]) + stones, HAND_TYPE_RANK["full_house"])
    if is_flush:
        return HandEvaluation("flush", HAND_TYPE_NAMES_ZH["flush"], tuple(regular) + stones, HAND_TYPE_RANK["flush"])
    if is_straight:
        return HandEvaluation("straight", HAND_TYPE_NAMES_ZH["straight"], tuple(regular) + stones, HAND_TYPE_RANK["straight"])
    if sizes[0] == 3:
        return HandEvaluation("three_of_a_kind", HAND_TYPE_NAMES_ZH["three_of_a_kind"], tuple(groups[0]) + stones, HAND_TYPE_RANK["three_of_a_kind"])
    if len(sizes) >= 2 and sizes[0] == 2 and sizes[1] == 2:
        scoring = tuple(groups[0] + groups[1]) + stones
        return HandEvaluation("two_pair", HAND_TYPE_NAMES_ZH["two_pair"], scoring, HAND_TYPE_RANK["two_pair"])
    if sizes[0] == 2:
        return HandEvaluation("one_pair", HAND_TYPE_NAMES_ZH["one_pair"], tuple(groups[0]) + stones, HAND_TYPE_RANK["one_pair"])

    highest = max(regular, key=lambda c: c.rank)
    return HandEvaluation("high_card", HAND_TYPE_NAMES_ZH["high_card"], (highest,) + stones, HAND_TYPE_RANK["high_card"])


@dataclass
class TableState:
    """单局牌桌与商店共享状态快照。"""

    my_score: int = 0
    target_score: int = 300
    round_index: int = 1
    total_rounds: int = 8
    plays_left: int = 4
    discards_left: int = 3
    clues: int = 0
    deck_remaining: int = 52
    informants_used: int = 0
    informants_cap: int = 5
    wax_used: int = 0
    wax_cap: int = 2
    speed: float = 1.0
    character_index: int = 0  # 0=未知/通用, 1=红蔷薇, 2=阿芙, 3=劳伦(无人物牌), 4=边沁(无利息/省出弃换线索), 5=尔阁(+2手牌/-1槽), 6=库拉蒂(26月+26羽)
    hand_levels: dict[str, int] = field(default_factory=lambda: {h: 1 for h in HAND_TYPES_ORDER})
    hand_bonus_rumor: dict[str, int] = field(default_factory=dict)
    hand_bonus_cred: dict[str, float] = field(default_factory=dict)
    informants: list[InformantEffect] = field(default_factory=list)
    # 实机得分闭环自校准（按牌型实测/理论比值与全局系数修正预计分，防止未知条件知情者虚高或漏估）
    score_scale_by_hand: dict[str, float] = field(default_factory=dict)
    global_score_scale: float = 1.0

    @property
    def score_gap(self) -> int:
        return max(0, int(self.target_score) - int(self.my_score))

    def hand_base(self, hand_type: str) -> tuple[int, float]:
        spec = DEFAULT_HAND_BASE_SCORES[hand_type]
        lvl = int(self.hand_levels.get(hand_type, 1))
        rumor, cred = spec.at_level(lvl)
        rumor += int(self.hand_bonus_rumor.get(hand_type, 0))
        cred += float(self.hand_bonus_cred.get(hand_type, 0.0))
        return rumor, cred

    def apply_drink_upgrade(self, hand_type: str, *, levels: int = 1, add_rumor: int = 0, add_cred: float = 0.0) -> None:
        if hand_type not in DEFAULT_HAND_BASE_SCORES:
            return
        if add_rumor or add_cred:
            self.hand_bonus_rumor[hand_type] = self.hand_bonus_rumor.get(hand_type, 0) + int(add_rumor)
            self.hand_bonus_cred[hand_type] = self.hand_bonus_cred.get(hand_type, 0.0) + float(add_cred)
        else:
            self.hand_levels[hand_type] = max(1, int(self.hand_levels.get(hand_type, 1)) + int(levels))


@dataclass(frozen=True)
class ScoreBreakdown:
    """一次出牌的精算得分拆解。"""

    hand_type: str
    hand_name: str
    scoring_cards: tuple[Card, ...]
    base_rumor: int
    base_cred: float
    card_rumor: int
    informant_rumor: int
    informant_cred: float
    mult_factor: float
    total_rumor: int
    total_cred: float
    total_score: int


def score_hand(
    cards: Sequence[Card],
    state: TableState | None = None,
    *,
    informants: Sequence[InformantEffect] | None = None,
) -> ScoreBreakdown:
    """按「传闻 × 可信度」计算精确保底得分。

    严格还原游戏结算顺序（类 Balatro 两阶段结算）：
    1. **计分牌阶段**：按基础可信度依次结算每张计分牌的传闻、单牌加成/乘算与 ``per_card`` 知情者
       （例如「加冕」每张计分 K/Q ×2 可信度是在此阶段乘算，绝不把后续知情者阶段的 +可信度提前乘进去）；
    2. **知情者整手阶段**：依次结算 ``hand`` 级知情者的传闻/可信度加算，最后乘以 ``hand`` 级独立乘算。
    """
    ev = classify_hand(cards)
    st = state or TableState()
    base_rumor, base_cred = st.hand_base(ev.hand_type)

    inf_list = informants if informants is not None else st.informants
    active_infs = [
        eff
        for eff in inf_list
        if not eff.conditional_uncertain
        and eff.matches_state(st, ev.scoring_cards)
        and eff.matches_hand(ev.hand_type, cards)
    ]
    per_card_infs = [e for e in active_infs if e.trigger_scope == "per_card"]
    hand_infs = [e for e in active_infs if e.trigger_scope != "per_card"]

    card_rumor = 0
    card_cred = 0.0
    inf_rumor = 0
    inf_cred = 0.0
    running_cred = float(base_cred)
    mult_factor = 1.0

    # 阶段 1：逐张计分牌结算（单牌强化 + per_card 知情者）
    for c in ev.scoring_cards:
        card_rumor += c.chip_value
        if c.bonus_mult:
            card_cred += float(c.bonus_mult)
            running_cred += float(c.bonus_mult)
        if c.mult_factor > 0 and c.mult_factor != 1.0:
            running_cred *= float(c.mult_factor)
            mult_factor *= float(c.mult_factor)
        for eff in per_card_infs:
            if eff.matches_card(c):
                inf_rumor += eff.add_rumor
                if eff.add_cred:
                    inf_cred += eff.add_cred
                    running_cred += eff.add_cred
                if eff.mult_cred > 0 and eff.mult_cred != 1.0:
                    running_cred *= eff.mult_cred
                    mult_factor *= eff.mult_cred

    # 阶段 2：知情者整手结算（先加算后独立乘算）
    hand_mult = 1.0
    for eff in hand_infs:
        if eff.required_suit or eff.required_ranks or eff.face_only or eff.parity:
            if not any(eff.matches_card(c) for c in ev.scoring_cards):
                continue
        inf_rumor += eff.add_rumor
        if eff.add_cred:
            inf_cred += eff.add_cred
            running_cred += eff.add_cred
        if eff.mult_cred > 0 and eff.mult_cred != 1.0:
            hand_mult *= eff.mult_cred
            mult_factor *= eff.mult_cred

    total_rumor = max(0, int(base_rumor) + int(card_rumor) + int(inf_rumor))
    total_cred = max(1.0, running_cred) * float(hand_mult)
    raw_score = float(total_rumor) * float(total_cred)
    # 若存在实机出牌得分自校准系数（优先按该牌型实测校准，其次全局校准），应用校准以贴合真实对局输出
    cal_scale = float(st.score_scale_by_hand.get(ev.hand_type, st.global_score_scale))
    if not (0.05 <= cal_scale <= 25.0):
        cal_scale = 1.0
    total_score = max(1, int(round(raw_score * cal_scale))) if raw_score > 0 else 0

    return ScoreBreakdown(
        hand_type=ev.hand_type,
        hand_name=ev.hand_name,
        scoring_cards=ev.scoring_cards,
        base_rumor=base_rumor,
        base_cred=base_cred,
        card_rumor=card_rumor,
        informant_rumor=inf_rumor,
        informant_cred=inf_cred,
        mult_factor=mult_factor,
        total_rumor=total_rumor,
        total_cred=total_cred,
        total_score=total_score,
    )


def standard_deck() -> list[Card]:
    """生成标准 52 张牌组（4 花色 × 13 点数）。"""
    return [Card(rank=r, suit=s) for s in SUITS for r in RANKS]


class ScoreCalibrator:
    """实机出牌得分闭环自校准器：用每次真实得分增量修正理论公式偏差，自动发现主攻核弹牌型并杜绝虚高误判斩杀。

    防倒挂原则：
    - 单一牌型触发专属知情者高倍率（如顺子实测 2.18x）时，仅上修该牌型自身系数，绝不把专属倍率外溢到
      global_scale 让未实测过的弱牌型（如成对）倒挂超过已实测过的强牌型（如两对）；
    - 仅当至少 2 种不同牌型均实测高于理论（说明存在全局通用乘算）时，才温和上修 global_scale；
    - 实测明显低于理论（虚高）时立即同步下修，第一时间拦住误判一击斩杀。
    """

    def __init__(self) -> None:
        self.hand_scales: dict[str, float] = {}
        self.hand_real_samples: dict[str, list[int]] = {}
        self.recent_real_scores: list[int] = []
        self.global_scale: float = 1.0
        self._sample_count: int = 0

    def reset(self) -> None:
        self.hand_scales.clear()
        self.hand_real_samples.clear()
        self.recent_real_scores.clear()
        self.global_scale = 1.0
        self._sample_count = 0

    def decay_after_shop(self) -> None:
        """离开商店购入新知情者/饮品后，温和回拉历史校准系数，避免新回合死守旧战力估算。"""
        for ht in list(self.hand_scales):
            self.hand_scales[ht] = round(self.hand_scales[ht] * 0.65 + 1.0 * 0.35, 4)
        self.global_scale = round(self.global_scale * 0.65 + 1.0 * 0.35, 4)

    def record(self, hand_type: str, predicted_raw: int, actual_delta: int) -> float | None:
        """记录一次实机出牌的理论原分与真实增量，返回该牌型最新校准系数。"""
        if predicted_raw <= 0 or actual_delta <= 0:
            return None
        # 单牌型校准比值夹紧至 [0.08, 6.0]，避免单张强化牌/局部爆发（如 Q 触发加冕）把弱牌型吹到 10x+ 引发倒挂与假斩杀
        ratio = max(0.08, min(6.0, float(actual_delta) / float(predicted_raw)))
        prev = self.hand_scales.get(hand_type)
        # 指数滑动更新：对骤降（如虚高 7 倍）或骤升（如刚买了 ×3 乘算卡）快速收敛
        updated = ratio if prev is None else (prev * 0.35 + ratio * 0.65)
        self.hand_scales[hand_type] = round(updated, 4)
        samples = self.hand_real_samples.setdefault(hand_type, [])
        samples.append(int(actual_delta))
        if len(samples) > 8:
            del samples[:-8]
        self.recent_real_scores.append(int(actual_delta))
        if len(self.recent_real_scores) > 8:
            del self.recent_real_scores[:-8]
        self._sample_count += 1

        # 全局系数防单牌型外溢：
        # - 若实测虚高 (ratio < 1.0)，立即同步下修 global_scale 防误判斩杀；
        # - 若实测高于理论 (ratio > 1.0)，仅当 >=2 种不同牌型均高于 1.15x 时才按二者中的较小值温和上修，
        #   彻底避免「顺子触发专属 2.18x -> 拉高 global_scale -> 没打过的成对倒挂压过两对」！
        if ratio < 1.0:
            g_blend = 0.45 if self._sample_count == 1 else 0.30
            self.global_scale = round(max(0.12, min(1.0, self.global_scale * (1.0 - g_blend) + ratio * g_blend)), 4)
        else:
            boosted = sorted(sc for sc in self.hand_scales.values() if sc > 1.15)
            if len(boosted) >= 2:
                conservative_up = min(boosted[0], 6.0)
                self.global_scale = round(max(0.12, min(6.0, self.global_scale * 0.60 + conservative_up * 0.40)), 4)
        return self.hand_scales[hand_type]

    def apply_to_state(self, state: TableState) -> None:
        scales = dict(self.hand_scales)
        # 防低阶牌型倒挂高阶超集牌型：
        # - 对「尚未有实测样本」的超集牌型保底传导 0.90x；
        # - 对已有旧样本且当前系数 >= 1.0 的超集牌型（排除实测虚高下修 < 1.0 的牌型），补充 0.80x 保守防倒挂下限，
        #   防止后期乘算成长后 one_pair(4.85x) 倒挂旧样本 two_pair(2.87x) 导致误打弱牌型。
        pair_sc = float(scales.get("one_pair", 0.0) or 0.0)
        if pair_sc > 1.25:
            floor_sc = round(min(6.0, pair_sc * 0.90), 4)
            stale_floor = round(min(6.0, pair_sc * 0.80), 4)
            for sup in ("two_pair", "three_of_a_kind", "full_house", "four_of_a_kind", "five_of_a_kind"):
                cur_sc = float(scales.get(sup, 0.0) or 0.0)
                if not self.hand_real_samples.get(sup):
                    if cur_sc < floor_sc:
                        scales[sup] = floor_sc
                elif cur_sc >= 1.0 and cur_sc < stale_floor:
                    scales[sup] = stale_floor
        for sub in ("two_pair", "three_of_a_kind"):
            sub_sc = float(scales.get(sub, 0.0) or 0.0)
            if sub_sc > 1.25:
                fh_floor = round(min(6.0, sub_sc * 0.90), 4)
                if not self.hand_real_samples.get("full_house") and float(scales.get("full_house", 0.0) or 0.0) < fh_floor:
                    scales["full_house"] = fh_floor
        state.score_scale_by_hand = scales
        state.global_score_scale = float(self.global_scale)

    def max_real_sample(self, hand_type: str) -> int:
        """返回指定牌型历史最高单手实测得分（无样本时返回 0）。"""
        vals = self.hand_real_samples.get(hand_type)
        return int(max(vals)) if vals else 0

    def observed_hand_averages(self) -> dict[str, int]:
        """返回各已实测牌型的平均得分映射（供本地确定性牌桌与商店算法直接参考，无需文本解析）。"""
        return {
            ht: int(round(sum(vals) / len(vals)))
            for ht, vals in self.hand_real_samples.items()
            if vals
        }

    def summary_text(self) -> str:
        if not self.hand_real_samples:
            return ""
        items: list[tuple[int, str]] = []
        for ht, vals in self.hand_real_samples.items():
            avg_v = int(round(sum(vals) / len(vals)))
            items.append((avg_v, f"{HAND_TYPE_NAMES_ZH.get(ht, ht)}≈{avg_v}"))
        items.sort(key=lambda x: x[0], reverse=True)
        return "实测均分:" + "/".join(t for _, t in items[:3])

    def max_observed_play_score(self) -> int:
        """返回本局实测过的最高常用牌型平均得分（供商店预测下一回合战力缺口）。"""
        if not self.hand_real_samples:
            return 0
        return max(int(round(sum(vals) / len(vals))) for vals in self.hand_real_samples.values() if vals)

    def typical_observed_play_score(self) -> int:
        """返回最近若干手真实出牌的综合稳态均分，避免单手天胡爆发虚高单回合预期战力。"""
        if self.recent_real_scores:
            return int(round(sum(self.recent_real_scores) / len(self.recent_real_scores)))
        return self.max_observed_play_score()


def deck_for_character(character_index: int = 0) -> list[Card]:
    """按红藤角色专属机制生成初始底牌库（03 劳伦无人物牌 40 张；06 库拉蒂 26 月 + 26 羽；其余标准 52 张）。"""
    cid = int(character_index)
    if cid == 3:
        # 03 劳伦：开局时牌组中没有人物传闻（剔除 J/Q/K，共 40 张）
        return [Card(rank=r, suit=s) for s in SUITS for r in RANKS if r not in (11, 12, 13)]
    if cid == 6:
        # 06 库拉蒂：开局时牌组中有 26 张月亮牌和 26 张羽毛牌（各 2 套 2..A）
        return [Card(rank=r, suit=s) for _ in range(2) for s in ("moon", "feather") for r in RANKS]
    return standard_deck()


class DeckTracker:
    """纯内存动态记牌器：追踪本回合已见/已耗牌 + 本局火漆永久改牌库（染色/摧毁/混沌/复制），给出精准剩余花色与点数分布。"""

    def __init__(self, initial_cards: Iterable[Card] | None = None, *, character_index: int = 0) -> None:
        self._full: list[Card] = list(initial_cards) if initial_cards is not None else deck_for_character(character_index)
        self._seen_counts: Counter[tuple[int, str]] = Counter()
        self._consumed_counts: Counter[tuple[int, str]] = Counter()
        self._round_seen: set[tuple[int, str]] = set()

    def reset_run(self, initial_cards: Iterable[Card] | None = None, *, character_index: int = 0) -> None:
        """新开一局时按当前角色专属规则恢复底牌库并清空已见记录。"""
        self._full = list(initial_cards) if initial_cards is not None else deck_for_character(character_index)
        self._seen_counts.clear()
        self._consumed_counts.clear()
        self._round_seen.clear()

    def reset_round(self) -> None:
        """新回合洗牌重置本回合已见记录（保留本局火漆对底牌库的永久改造）。"""
        self._seen_counts.clear()
        self._consumed_counts.clear()
        self._round_seen.clear()

    def _replace_one_in_deck(self, old_card: Card, new_card: Card | None) -> bool:
        for i, c in enumerate(self._full):
            if c.key == old_card.key:
                if new_card is None:
                    self._full.pop(i)
                else:
                    self._full[i] = new_card
                return True
        return False

    def apply_suit_convert(self, cards: Iterable[Card], target_suit: str) -> int:
        """永久染色火漆生效后更新底牌库花色分布，提高后续冲同花概率估算精度。"""
        if target_suit not in SUITS:
            return 0
        changed = 0
        for c in cards:
            if c.is_stone or c.suit == target_suit:
                continue
            new_c = Card(
                rank=c.rank,
                suit=target_suit,
                enhancement=c.enhancement,
                seal=c.seal,
                bonus_chips=c.bonus_chips,
                bonus_mult=c.bonus_mult,
                mult_factor=c.mult_factor,
                hold_mult=c.hold_mult,
            )
            if self._replace_one_in_deck(c, new_c):
                changed += 1
        return changed

    def apply_destroy(self, cards: Iterable[Card]) -> int:
        """摧毁/删牌火漆生效后从底牌库永久移除对应牌。"""
        removed = 0
        for c in cards:
            if self._replace_one_in_deck(c, None):
                removed += 1
        return removed

    def apply_stone_transform(self, cards: Iterable[Card]) -> int:
        """混沌转化火漆生效后将对应常规牌永久替换为无面混沌牌。"""
        changed = 0
        for c in cards:
            if c.is_stone:
                continue
            stone = Card(rank=2, suit="star", enhancement="stone", bonus_chips=50)
            if self._replace_one_in_deck(c, stone):
                changed += 1
        return changed

    def mark_seen(self, cards: Iterable[Card]) -> None:
        """标记已经出现在牌桌（已出/已弃/当前手牌）的牌：幂等支持复制牌与 06 库拉蒂双份同花色牌库。"""
        batch = Counter(c.key for c in cards)
        for key, cnt in batch.items():
            self._round_seen.add(key)
            needed = self._consumed_counts[key] + cnt
            if needed > self._seen_counts[key]:
                self._seen_counts[key] = needed

    def mark_consumed(self, cards: Iterable[Card]) -> None:
        """显式登记本回合已打出或已弃掉离开手牌的牌，精准支持复制牌与双份牌库跨手计数。"""
        for c in cards:
            key = c.key
            self._round_seen.add(key)
            self._consumed_counts[key] += 1
            if self._consumed_counts[key] > self._seen_counts[key]:
                self._seen_counts[key] = self._consumed_counts[key]

    def observe_hand(self, hand: Iterable[Card]) -> None:
        """观测当前手牌，自动将其纳入本回合已见集合（同帧多张同名牌同步计入，重复调用幂等）。"""
        self.mark_seen(hand)

    def remaining_cards(self) -> list[Card]:
        """返回牌库中尚未出现的剩余牌列表。"""
        used = Counter(self._seen_counts)
        rem: list[Card] = []
        for c in self._full:
            if used[c.key] > 0:
                used[c.key] -= 1
            else:
                rem.append(c)
        return rem

    @property
    def total_deck_size(self) -> int:
        return len(self._full)

    @property
    def remaining_count(self) -> int:
        return len(self.remaining_cards())

    def suit_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in SUITS}
        for c in self.remaining_cards():
            if not c.is_stone:
                counts[c.suit] += 1
        return counts

    def rank_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for c in self.remaining_cards():
            if not c.is_stone:
                counts[c.rank] = counts.get(c.rank, 0) + 1
        return counts

    def format_suit_summary(self) -> str:
        """输出紧凑的牌库四花色余量摘要（供行动卷宗与参谋日志直观展示）。"""
        sc = self.suit_counts()
        parts = " ".join(f"{SUIT_GLYPHS[s]}{sc[s]}" for s in SUITS)
        return f"库{self.remaining_count}/{self.total_deck_size}[{parts}]"


@dataclass(frozen=True)
class ShopOffer:
    """商店（桌边服务）单个商品卡识别结果。"""

    slot_index: int  # 0..3（左上/右上/左下/右下）
    name: str
    text: str
    price: int
    kind: str = "unknown"  # "informant" | "drink" | "wax" | "unknown"
    buy_center: tuple[int, int] | None = None
    card_rect: tuple[int, int, int, int] | None = None
    sold_out: bool = False


@dataclass(frozen=True)
class WaxInstruction:
    """火漆印章弹窗实时 OCR 解析结果（纯通用中文语义规则，不依赖第三方图鉴）。"""

    name: str
    raw_text: str
    need_cards: int = 0  # 需要选中的手牌张数（0 表示无需选牌直接点使用）
    target_mode: str = "highest"  # "highest"(强化出牌核心) | "hold_keep"(留手触发强化) | "lowest"(摧毁/混沌转化低牌) | "non_suit"(改花色)
    effect_kind: str = "play_buff"  # "play_buff" | "hold_buff" | "stone_transform" | "suit_convert" | "destroy" | "clue_double" | "generic"
    target_suit: str | None = None
    usable: bool = True


def parse_wax_instruction(name: str, text: str) -> WaxInstruction:
    """根据火漆印章弹窗中文说明解析效果类别、需选牌张数与选牌偏好（兼容阿拉伯与中文数字）。"""
    norm = _normalize_effect_text(f"{name} {text}")
    if not norm:
        return WaxInstruction(name=str(name or "").strip(), raw_text="", usable=False)

    cn_num = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5}
    need_cards = 0
    m_cnt = re.search(r"(?:为|选择|选定|将|把|对|使|摧毁|复制|转换|最多|至多)[^\d一二两三四五]{0,4}([1-5一二两三四五])张", norm)
    if m_cnt:
        tok = m_cnt.group(1)
        need_cards = int(tok) if tok.isdigit() else cn_num.get(tok, 1)
    elif any(kw in norm for kw in ("选定传闻", "选定牌", "选中的牌", "一张牌")):
        need_cards = 1

    target_suit: str | None = None
    for kw, suit in _SUIT_KEYWORDS:
        if kw in norm:
            target_suit = suit
            break

    if any(kw in norm for kw in ("线索数量加倍", "线索加倍", "线索翻倍", "秘密线索加倍")):
        # 线索加倍型火漆（0 张选牌）：需等待手头线索较充裕时再一键翻倍
        effect_kind = "clue_double"
        target_mode = "highest"
        need_cards = 0
    elif any(kw in norm for kw in ("摧毁", "销毁", "移除", "删除", "衰变")) and "移除点数" not in norm and "被摧毁" not in norm:
        effect_kind = "destroy"
        target_mode = "lowest"
    elif any(kw in norm for kw in ("混沌", "无面", "石刻", "石头", "无点数", "移除点数")):
        # 无点数无花色高传闻牌转化：绝不毁掉高牌或成牌核心，只把最低废牌变废为宝
        effect_kind = "stone_transform"
        target_mode = "lowest"
    elif target_suit is not None and any(kw in norm for kw in ("变为", "转化", "转换", "改为", "变成")):
        effect_kind = "suit_convert"
        target_mode = "non_suit"
    elif any(kw in norm for kw in ("蛰伏", "挟持", "留在手牌", "手牌之中", "手牌中时", "持有时", "熄迹")):
        # 留手触发型强化（如蛰伏留手 ×1.5 可信度、挟持留手回合结束 +3 线索），绝不贴在要打出的牌上
        effect_kind = "hold_buff"
        target_mode = "hold_keep"
    elif any(kw in norm for kw in ("愉悦", "取悦", "献身", "重啸", "劫夺", "恐惧", "狡猾", "契机", "形变", "可信度", "传闻", "倍率", "点数", "复制", "印记", "强化", "添加", "赋予")):
        effect_kind = "play_buff"
        target_mode = "highest"
    else:
        effect_kind = "generic"
        target_mode = "highest"

    return WaxInstruction(
        name=str(name or "").strip(),
        raw_text=str(text or "").strip(),
        need_cards=need_cards,
        target_mode=target_mode,
        effect_kind=effect_kind,
        target_suit=target_suit,
        usable=True,
    )


def informant_order_priority(effect: InformantEffect) -> tuple[int, float, float]:
    """计算知情者在左侧槽位中的理想结算顺序权重（值越小越靠上/越先结算，越大越靠下/越晚结算）。

    结算顺序优化铁律（从上到下依次触发）：
    - 0 层（最上方）：纯 +传闻 / 经济 / 规则破壁 / 辅助卡（不影响倍率乘数）；
    - 1 层（中上方）：纯 +可信度 加算卡（如 +4/+12 可信度），确保先把基础倍率加满；
    - 2 层（中下方）：同时含 +可信度 与 ×可信度 的复合卡（如带「愉悦：可信度x1.5」的加算卡）；
    - 3 层（最下方）：纯独立 ×可信度 / 成长乘算卡（如 K与Q ×2、同花 ×2.5、成长 ×0.3），放最后吃满全部加算。
    """
    norm = _normalize_effect_text(f"{effect.name} {effect.raw_text}")
    is_growth_xmult = bool(re.search(r"获得x\d|x0\.\d|xk可信度|每[^\s]{1,12}x\d|可信度x\d", norm))
    has_xmult = effect.mult_cred > 1.0 or is_growth_xmult
    has_add_cred = effect.add_cred > 0.0
    if has_xmult and not has_add_cred:
        bucket = 3
    elif has_xmult and has_add_cred:
        bucket = 2
    elif has_add_cred:
        bucket = 1
    else:
        bucket = 0
    return (bucket, round(float(effect.mult_cred), 3), round(float(effect.add_cred), 3))


_POSITIONAL_INFORMANT_KEYWORDS: tuple[str, ...] = (
    "复制",
    "相邻",
    "上方",
    "下方",
    "上一张",
    "下一张",
    "前一张",
    "后一张",
    "最上",
    "最下",
    "最左",
    "最右",
    "左侧",
    "右侧",
    "首位",
    "末位",
)


def has_positional_informant(effects: Sequence[InformantEffect]) -> bool:
    """判断当前已持有知情者中是否存在「复制相邻/上方/下方/首位/末位」等位置联动型卡片。"""
    for eff in effects:
        norm = _normalize_effect_text(f"{eff.name} {eff.raw_text}")
        if any(kw in norm for kw in _POSITIONAL_INFORMANT_KEYWORDS):
            return True
    return False


def _plan_lis_moves(cur: list[Any], target: list[Any]) -> list[tuple[int, int]]:
    """基于最长递增子序列（LIS）计算把 cur 重排为 target 所需的最少拖动序列 ``[(from_idx, to_idx), ...]``。"""
    n = len(cur)
    if n < 2 or cur == target:
        return []
    rank_in_target = {item: idx for idx, item in enumerate(target)}
    seq = [rank_in_target[item] for item in cur]
    dp = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if seq[j] < seq[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
                prev[i] = j
    end = max(range(n), key=lambda i: dp[i])
    fixed_items: set[Any] = set()
    while end != -1:
        fixed_items.add(cur[end])
        end = prev[end]

    moves: list[tuple[int, int]] = []
    work = list(cur)
    to_move = [item for item in target if item not in fixed_items]
    for item in to_move:
        f_idx = work.index(item)
        item_tr = rank_in_target[item]
        t_idx = 0
        for idx, other in enumerate(work):
            if idx == f_idx:
                continue
            if other in fixed_items and rank_in_target[other] < item_tr:
                t_idx += 1
        if f_idx != t_idx:
            moved = work.pop(f_idx)
            work.insert(t_idx, moved)
            moves.append((f_idx, t_idx))
        fixed_items.add(item)
    return moves


def effective_xmult_score(informants: Sequence[InformantEffect]) -> float:
    """计算在场知情者的「有效独立乘算数」：常驻/成长乘算记 1.0，苛刻条件限定乘算（如仅末手/零弃牌触发）记 0.5。

    避免「博爱 + 最后一战（前 3 手不生效）」被误算成 2 张满额常驻乘算而过早关闭危急破息刷新。
    """
    total = 0.0
    for eff in informants:
        if informant_order_priority(eff)[0] < 2:
            continue
        norm = _normalize_effect_text(f"{eff.name} {eff.raw_text}")
        is_conditional_only = eff.condition_tag in ("last_play", "zero_discards") or any(
            kw in norm for kw in ("最后一次", "最后1次", "剩余弃牌为0", "弃牌次数为0", "无剩余弃牌")
        )
        total += 0.5 if is_conditional_only else 1.0
    return round(total, 2)


def informant_role_tag(eff: InformantEffect) -> str:
    """返回面向大模型商店参谋的极简角色标签，杜绝关思考模式下把普通白板幻觉成乘算核或误卖成长乘算核。"""
    tier = informant_order_priority(eff)[0]
    norm = _normalize_effect_text(f"{eff.name} {eff.raw_text}")
    if tier >= 2:
        if eff.condition_tag == "last_play" or any(kw in norm for kw in ("最后一次", "最后1次")):
            return "末手乘算"
        if eff.condition_tag == "zero_discards" or any(kw in norm for kw in ("剩余弃牌为0", "弃牌次数为0")):
            return "零弃乘算"
        if any(kw in norm for kw in ("每使用", "每回合", "每次打出", "每弃", "每摧毁", "每饮用", "每跳过", "永久", "成长")):
            return "成长乘算"
        return "乘算核"
    if any(kw in norm for kw in ("每回合结束", "获得线索", "产线索", "利息", "免费")):
        return "经济"
    if eff.add_cred >= 8.0 or eff.add_rumor >= 60:
        return "强加算"
    return "白板"


def plan_informant_reorder_moves(
    effects: Sequence[InformantEffect],
    *,
    preferred_order: Sequence[str] = (),
) -> list[tuple[int, int]]:
    """计算左侧知情者重排所需的最精简鼠标拖动序列 ``[(from_idx, to_idx), ...]``。

    - 若提供了 AI 指定的 ``preferred_order``（按名称自上而下）且在场确实存在位置联动型知情者
      （如复制上方/下方/相邻/首位/末位），且至少命中 2 张在场卡片，则优先按 AI 排位规划最少步数拖动；
    - 否则严格沿用本地数学铁律「纯传闻/辅助 -> +可信度加算 -> 复合乘算 -> 纯独立/成长乘算」，绝不被误排。
    """
    n = len(effects)
    if n < 2:
        return []

    if preferred_order and has_positional_informant(effects):
        norm_pref = [re.sub(r"\s+", "", str(name or "")) for name in preferred_order if str(name or "").strip()]
        if len(norm_pref) >= 2:
            pref_rank_map: dict[str, int] = {}
            for idx, nm in enumerate(norm_pref):
                pref_rank_map.setdefault(nm, idx)

            matched_count = 0
            keys: list[tuple[int, int, int, int]] = []
            for i, eff in enumerate(effects):
                nm = re.sub(r"\s+", "", str(eff.name or ""))
                pr = pref_rank_map.get(nm)
                if pr is None and nm:
                    # 容错 OCR 末尾多 1~2 杂字符的模糊包含匹配
                    for p_nm, p_idx in pref_rank_map.items():
                        if len(p_nm) >= 2 and (p_nm in nm or nm in p_nm):
                            pr = p_idx
                            break
                if pr is not None:
                    matched_count += 1
                    keys.append((0, pr, informant_order_priority(eff)[0], i))
                else:
                    # 未在 AI 列表中的新卡/其余卡按本地结算层级顺延排位
                    keys.append((1, informant_order_priority(eff)[0], 0, i))

            if matched_count >= 2:
                cur_ids = list(range(n))
                target_ids = sorted(cur_ids, key=lambda i: keys[i])
                if cur_ids != target_ids:
                    return _plan_lis_moves(cur_ids, target_ids)
                return []

    buckets = [informant_order_priority(e)[0] for e in effects]
    # 已经非严格递增（无任何高 bucket 排在低 bucket 之前）则完全无需拖动
    if all(buckets[i] <= buckets[i + 1] for i in range(n - 1)):
        return []

    cur = [(buckets[i], i) for i in range(n)]
    target = sorted(cur, key=lambda x: (x[0], x[1]))
    return _plan_lis_moves(cur, target)


def score_owned_informant(effect: InformantEffect, *, rarity_text: str = "") -> float:
    """评估已持有知情者的保留价值（分越低越适合在满槽 5/5 时出售腾位；保护至高/稀有/乘算/成长/重触发/规则破壁）。"""
    norm = _normalize_effect_text(f"{effect.name} {effect.raw_text}")
    score = 0.0
    if effect.mult_cred > 1.0:
        score += 22.0 + (effect.mult_cred - 1.0) * 18.0
    if re.search(r"获得x\d|x0\.\d|xk可信度|可信度x", norm):
        score += 24.0
    if any(kw in norm for kw in ("额外触发", "再次触发", "重新触发", "复制")):
        score += 22.0
    if any(kw in norm for kw in ("4张传闻组成", "视作同花色", "相隔一个点数", "都会被计分", "视为人物", "等级总和", "少1张")):
        score += 20.0
    if effect.add_cred > 0:
        score += effect.add_cred * (1.2 if effect.trigger_scope == "per_card" else 0.8)
    if effect.add_rumor > 0:
        score += effect.add_rumor * (0.18 if effect.trigger_scope == "per_card" else 0.10)
    # 稀有度保底分：兼容官方「至高 / 稀有 / 罕见 / 普通」与历史「传说 / 史诗」
    if any(tok in rarity_text for tok in ("至高", "传说")):
        score += 14.0
    elif any(tok in rarity_text for tok in ("稀有", "史诗")):
        score += 8.0
    elif "罕见" in rarity_text:
        score += 3.0
    if any(kw in norm for kw in ("线索", "出牌次数", "弃牌次数", "手牌上限", "提升", "成长", "永久", "叠加")):
        score += 6.0
    if effect.required_hand is None and effect.required_suit is None and score > 0:
        score += 2.0
    return round(score, 2)


_DRINK_NAME_HAND_FALLBACK: dict[str, str] = {
    "完美拉格": "straight_flush",
    "四彩拉格": "four_of_a_kind",
    "孤独拉格": "high_card",
    "烟熏拉格": "full_house",
    "同心拉格": "flush",
    "五月拉格": "straight",
    "双料拉格": "two_pair",
    "三花拉格": "three_of_a_kind",
    "琥珀拉格": "one_pair",
}


def parse_drink_upgrade(name: str, text: str) -> tuple[str | None, int, float]:
    """解析商店饮品升级的目标牌型与具体增量（优先按描述正文精准匹配，OCR 漏描述时回退饮品名兜底）。"""
    norm_text = _normalize_effect_text(text)
    norm_name = _normalize_effect_text(name)
    htype = _match_hand_keyword(norm_text) or _match_hand_keyword(norm_name)
    if htype is None:
        for dname, dht in _DRINK_NAME_HAND_FALLBACK.items():
            if dname in norm_name:
                htype = dht
                break
    if htype is None:
        return None, 0, 0.0
    eff = parse_informant_effect(name, text)
    return htype, eff.add_rumor, eff.add_cred


_WAX_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "枷锁", "熄迹", "赋权", "献礼", "取悦", "升格", "威慑", "生息", "趋光",
        "振翅", "炼金", "衰变", "嬗变", "机遇", "溢流", "矫饰", "裂变",
    }
)


def classify_shop_offer_kind(name: str, text: str) -> str:
    """根据商品名称与描述文字精准区分品类：知情者 / 饮品(拉格汽水) / 火漆印章。

    关键防误判原则：
    - 高阶知情者（如「刺客」「互斥集」「镜中之冠」「加冕」）常附带「恐惧/愉悦/狡猾/宿命/摧毁相邻知情者」词条，
      绝不能误判为火漆印章（wax）导致满槽盲买；
    - 火漆印章（如「枷锁」含“回合结束时留在手牌之中获得3线索”）常包含“回合结束/留在手牌”等效果说明，
      绝不能因“回合结束”压过明确火漆名称与选牌施法表述而被误判成知情者。
    """
    clean_name = str(name or "").strip()
    clean_text = str(text or "").strip()
    combo = f"{clean_name} {clean_text}"

    # 1) 饮品（拉格汽水/特调升级牌型）
    if any(kw in combo for kw in ("拉格", "汽水", "饮品", "鸡尾酒", "咖啡", "红茶", "特调")):
        if _match_hand_keyword(combo) is not None or any(tok in combo for tok in ("等级", "提升", "升级", "传闻")):
            return "drink"
    if any(kw in combo for kw in ("等级", "提升", "升级")) and _match_hand_keyword(combo) is not None:
        if not any(tok in combo for tok in ("概率", "每打出", "这名知情者", "等级总和", "宿命")):
            return "drink"

    # 2) 知情者独占主体信号（绝不会出现在任何火漆说明中，防止带附魔/摧毁/留手触发词条的知情者被错判成火漆）
    has_exclusive_informant_cue = (
        clean_name.endswith("之冠")
        or any(
            tok in combo
            for tok in (
                "这名知情者", "知情者", "宿命", "无法卖出",
                "牌组中", "打出的传闻", "打出包含",
                "剩余出牌", "剩余弃牌", "每次打出", "每回合", "每张",
                "每使用", "每摧毁", "每打出", "每弃", "每成功", "每向",
                "当前可信度", "当前传闻", "相邻", "左侧", "右侧",
            )
        )
    )

    # 3) 火漆印章（一次性消耗品：已知火漆名或明确选牌施法/印记/改花色/线索翻倍表述）
    if not has_exclusive_informant_cue:
        has_wax_action = any(
            kw in combo
            for kw in (
                "火漆", "印章", "挟持印记", "蛰伏印记", "印记",
                "选定传闻", "选定牌", "选中的牌",
                "选择一张", "选择1张", "选择2张", "选择3张",
                "转换为", "转化花色", "线索数量加倍", "线索加倍", "线索翻倍",
                "赋予", "添加", "将最多", "选择最多", "摧毁最多",
                "复制1张", "复制一张", "为1张", "为2张", "为3张",
            )
        )
        if has_wax_action or clean_name in _WAX_EXACT_NAMES:
            return "wax"

    # 4) 知情者（含常规增益、回合触发、附魔、成长、规则破壁与摧毁/复制类知情者）
    if has_exclusive_informant_cue or any(
        kw in combo
        for kw in (
            "回合开始", "回合结束", "知情者", "传闻", "可信度", "倍率",
            "×", "x", "触发", "回合", "出牌", "弃牌", "线索", "花色", "牌组", "+", "摧毁", "复制",
        )
    ):
        return "informant"
    return "unknown"
