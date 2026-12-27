"""「红藤秘弈」纯规则引擎：52 张标准牌、9 大牌型判定、知情者词条解析与计分公式。

完全基于干净室扑克规则与实时 OCR 文本解析，不爬取也不内置任何第三方 Wiki 图鉴数据。
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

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
    enhancement: str = ""  # 印记类型。混沌无点数和花色，形变可替代任意花色。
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
class InformantEffect:
    """通用知情者被动效果结构（由正则从 OCR 文本解析得出）。"""

    name: str
    raw_text: str
    add_rumor: int = 0
    add_cred: float = 0.0
    mult_cred: float = 1.0
    required_hand: str | None = None
    required_suit: str | None = None
    required_ranks: tuple[int, ...] = ()
    parity: str | None = None  # "odd" | "even" | None
    face_only: bool = False
    trigger_scope: str = "hand"  # "hand" | "per_card"
    max_cards: int | None = None
    conditional_uncertain: bool = False  # 含概率/未建模苛刻条件/尚未叠层的成长描述，牌桌保底算分时不虚高计入
    hand_rule: str = ""  # 改变可组成的牌型、计分范围或重触发方式
    condition: str = ""  # 可以从本手与剩余行动精确判定的条件
    variant_rumor: int = 0
    variant_cred: float = 0.0
    variant_multiplier: float = 1.0
    extra_hand: int = 0
    extra_plays: int = 0
    extra_discards: int = 0
    unmarked_only: bool = False

    @property
    def is_recognized(self) -> bool:
        return bool(self.hand_rule or self.add_rumor or self.add_cred or self.mult_cred != 1.0
                    or self.variant_rumor or self.variant_cred or self.variant_multiplier != 1.0
                    or self.extra_hand or self.extra_plays or self.extra_discards)

    def matches_hand(self, hand_type: str, cards: Sequence[Card]) -> bool:
        if self.max_cards is not None and len(cards) > self.max_cards:
            return False
        if self.required_hand is not None and not _hand_contains(hand_type, self.required_hand, cards):
            return False
        return True

    def matches_card(self, card: Card, *, merge_suits: bool = False, all_faces: bool = False) -> bool:
        if self.unmarked_only and (card.enhancement or card.bonus_chips or card.bonus_mult
                                   or card.mult_factor != 1 or card.hold_mult != 1):
            return False
        if card.is_stone and (self.required_suit or self.required_ranks or self.face_only or self.parity):
            return False
        if self.required_suit is not None and card.enhancement != "wild" and (
            suit_group(card.suit, merge_suits) != suit_group(self.required_suit, merge_suits)
        ):
            return False
        if self.required_ranks and card.rank not in self.required_ranks:
            return False
        if self.face_only and not (card.is_face or all_faces):
            return False
        if self.parity == "odd" and card.rank not in (3, 5, 7, 9, 14):
            return False
        if self.parity == "even" and (card.rank % 2 != 0 or card.rank >= 11):
            return False
        return True


def _hand_contains(actual_type: str, required_type: str, cards: Sequence[Card]) -> bool:
    """判断打出的牌是否「包含」某牌型（如葫芦包含三条和成对，同花顺包含同花和顺子）。"""
    if actual_type == required_type:
        return True
    if actual_type == "straight_flush" and required_type in ("straight", "flush"):
        return True
    if required_type == "flush" and actual_type in ("flush_house", "flush_five"):
        return True
    regular = [c for c in cards if not c.is_stone]
    counts = Counter(c.rank for c in regular)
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
        return len(regular) == 5 and len({c.suit for c in regular}) == 1
    if required_type == "straight":
        return _is_straight(regular)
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
    s = s.replace("−", "-").replace("－", "-").replace("–", "-")
    return re.sub(r"[\s\u200b\u2066-\u2069]+", "", s)


def suit_group(suit: str, merge: bool) -> str:
    """同盟只合并指定的两组花色，实体牌和记牌器保留原花色。"""
    if not merge:
        return suit
    return "moon" if suit in ("moon", "rose") else "feather"


def _hand_rule(name: str, text: str) -> str:
    """优先按明确的效果描述识别，缺字时只接受完整的短名称。"""
    if any(word in text for word in ("概率", "随机", "几率", "有机会")):
        return ""
    if name == "宽容" or (
        any(w in text for w in ("同族", "同花")) and any(w in text for w in ("连环", "顺子"))
        and re.search(r"(?:由|需|用|以)[4四]张", text)
    ):
        return "four_cards"
    if name == "同盟" or ("月牙" in text and "蔷薇" in text and ("同一花色" in text or "同花色" in text)):
        return "merge_suits"
    if name == "跳跃" or (("连环" in text or "顺子" in text) and re.search(r"(?:相隔|跳过)[一1]个点数", text)):
        return "skip_rank"
    if name == "辐射" or "都会被计分" in text or "打出的传闻全部计分" in text:
        return "all_scored"
    if ("视为人物" in text or "视作人物" in text) and any(w in text for w in ("全部", "所有", "每张")):
        return "all_faces"
    if any(w in text for w in ("额外触发1次", "额外触发一次", "再次触发1次")):
        for word, rule in (("人物", "repeat_face"), ("奇数", "repeat_odd"), ("偶数", "repeat_even")):
            if word in text and not any(w in text for w in ("首次", "第一", "最后", "若", "如果")):
                return rule
    return ""


def parse_informant_effect(name: str, text: str) -> InformantEffect:
    """用通用正则从 OCR 效果描述中提取条件与数值加成。"""
    # 商店和弹窗会把独立一行的稀有度、价格并到说明中。仅去掉明确分隔的界面文字，
    # 保留原文判断宿命、出售限制等，同时不能删掉「可信度 + 10」末尾的真实加成。
    body = re.sub(r"^\s*(?:普通|罕见|稀有|至高|史诗|传说)\s+", "", str(text or ""))
    body = re.sub(r"(?<=[闻度毁命。])\s+\d{1,2}\s*$", "", body)
    norm = _normalize_effect_text(body)
    norm = re.sub(r"[，,；;。]?宿命[：:]?无法卖出或摧毁[。.]?", "", norm)
    norm = re.sub(r"^【?宿命】?", "", norm)
    rule = _hand_rule(str(name or "").strip(), norm)
    # 附加版本只结算一次，不随同一张知情者的逐张效果重复计算。
    variants = {}
    for tag, pattern in (("rumor", r"恐惧[：:]?传闻\+(\d+)"),
                         ("cred", r"狡猾[：:]?可信度\+(\d+(?:\.\d+)?)"),
                         ("multiplier", r"愉悦[：:]?可信度x(\d+(?:\.\d+)?)")):
        match = re.search(pattern, norm)
        if match:
            variants[tag] = float(match[1])
            norm = norm[:match.start()] + norm[match.end():]

    required_hand: str | None = None
    for kw, htype in _HAND_KEYWORDS:
        if kw in norm:
            required_hand = htype
            break

    required_suit: str | None = None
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
    cur_match = re.search(r"(?:当前|目前|已有|已累计)(?=[：:，,（(]?(?:[+x]|传闻[+x]|可信度[+x]))[^。；\n]{0,24}", norm)
    val_scope = cur_match.group(0) if cur_match is not None else norm

    # 识别成长叠层型（未提供「当前」实际值时初始为 0/x1）与概率/未建模苛刻前置条件，避免算牌器虚高误判一击斩杀
    is_scaling_rule = any(
        kw in norm
        for kw in (
            "这名知情者获得",
            "这名知情者便获得",
            "每打出",
            "每在桌边服务",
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
    has_uncertain_cond = any(
        kw in norm
        for kw in (
            "概率",
            "几率",
            "随机",
            "最后一次",
            "最后1次",
            "首次打出",
            "第一次打出",
            "剩余弃牌为0",
            "剩余弃牌次数为0",
            "弃牌次数为0",
            "没有弃牌",
            "无剩余弃牌",
            "未弃牌",
            "全部花色",
            "四种花色",
            "4种花色",
            "所有花色",
            "每有一个空",
            "每个空",
            "空知情者",
            "空槽",
            "牌组中每",
            "若",
            "如果",
            "仅当",
            "只有",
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
    ) or bool(re.search(r"\d+/\d+概率|\d+/\d+几率", norm))
    conditional_uncertain = has_uncertain_cond or (is_scaling_rule and cur_match is None)

    add_rumor = 0
    add_cred = 0.0
    mult_cred = 1.0

    for m in re.finditer(r"\+(\d+(?:\.\d+)?)\s*(传闻|筹码|点数)", val_scope):
        add_rumor += int(round(float(m.group(1))))
    if add_rumor == 0:
        # 「人物传闻+6可信度」中的传闻是触发对象，后缀单位优先，不能再多加 6 传闻。
        for m in re.finditer(r"(传闻|筹码)\+(\d+(?:\.\d+)?)(?!\d|\.\d|可信|倍率)", val_scope):
            add_rumor += int(round(float(m.group(2))))

    for m in re.finditer(r"\+(\d+(?:\.\d+)?)\s*(可信度|可信|倍率)", val_scope):
        add_cred += float(m.group(1))
    if add_cred == 0.0:
        for m in re.finditer(r"(可信度|可信|倍率)\+(\d+(?:\.\d+)?)(?!\d|\.\d|传闻|筹码|点数)", val_scope):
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

    # 条件成立才计分。成长、概率、带有额外限制的文本不能因部分匹配而变成无条件加成。
    condition = ""
    if not any(w in norm for w in ("概率", "随机", "几率", "累计", "每次打出", "每打出", "永久", "提升等级")):
        if re.search(r"(?:每回合的)?最后(?:一|1)次出牌[，,时：:]*(?:x|\+)", norm):
            condition = "last_play"
        elif re.search(r"剩余弃牌次数(?:≥|>=|大于等于|不少于)2时", norm):
            condition = "two_discards"
        elif re.search(r"剩余弃牌次数(?:为|等于|=)0时", norm):
            condition = "no_discards"
        elif "只有2张参与计分" in norm or "仅有2张参与计分" in norm:
            condition = "two_scoring"
        elif "5张传闻均参与计分" in norm or "5张传闻全部参与计分" in norm:
            condition = "five_scoring"
        elif "仅有2张传闻不参与计分" in norm:
            condition = "two_unused"
        elif "每有1张不计分" in norm:
            condition = "per_unused"
        elif "每有1次剩余弃牌次数" in norm:
            condition = "per_discard"
        elif "每有1名知情者" in norm:
            condition = "per_informant"
        elif "可计分传闻不少于2张且点数各不相同" in norm:
            condition = "different_ranks"
        elif "包含连环类型且有3张相同族色" in norm:
            # 「相同族色」含有「同族」字样，实际主条件仍然是连环。
            required_hand = "straight"
            condition = "straight_suit"
        elif required_hand and re.fullmatch(
            r"(?:若|如果)?打出的?传闻包含.{1,5}类型[时，,]*(?:则)?(?:这名知情者)?(?:获得|给予)?"
            r"(?:\+|x)\d+(?:\.\d+)?(?:传闻|可信度)[。.]?(?:宿命(?:[：:]?无法卖出或摧毁)?)?", norm
        ):
            conditional_uncertain = False
    # 牌型等级总和增加的是固定可信度，不能把文字中的 ×2 当成本手总倍率。
    if not any(w in norm for w in ("概率", "随机", "几率", "永久", "若", "如果", "首次", "仅当")):
        level_sum = re.search(r"传闻类型等级总和x([1-9])增加至可信度", norm)
        if level_sum:
            condition = "level_sum"
            add_cred, mult_cred = float(level_sum[1]), 1.0
        elif "打出的传闻类型每有1级" in norm and add_rumor:
            condition = "per_level"
    resources = {}
    # 只接受固定的资源变化。不要把「剩余弃牌次数，每次 +25 传闻」解释成多给弃牌。
    if not conditional_uncertain and not is_scaling_rule:
        for label, attr in (("手牌上限", "extra_hand"), ("出牌次数", "extra_plays"), ("弃牌次数", "extra_discards")):
            delta = re.search(rf"{label}([+-][123])(?![\d.传可])", norm)
            if delta:
                resources[attr] = int(delta[1])
    if rule:
        required_hand = required_suit = parity = None
        required_ranks = ()
        per_card = face_only = False
    if condition:
        conditional_uncertain = True
    unmarked_only = "每有1张未强化的传闻" in norm
    return InformantEffect(
        name=str(name or "").strip(),
        raw_text=str(text or "").strip(),
        add_rumor=add_rumor,
        add_cred=add_cred,
        mult_cred=mult_cred,
        required_hand=required_hand,
        required_suit=required_suit,
        required_ranks=required_ranks,
        parity=parity,
        face_only=face_only,
        trigger_scope="per_card" if per_card or unmarked_only else "hand",
        unmarked_only=unmarked_only,
        max_cards=max_cards,
        conditional_uncertain=conditional_uncertain,
        hand_rule=rule,
        condition=condition,
        variant_rumor=int(variants.get("rumor", 0)),
        variant_cred=variants.get("cred", 0.0),
        variant_multiplier=variants.get("multiplier", 1.0),
        **resources,
    )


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


@lru_cache(maxsize=4)
def straight_windows(size: int, skip_rank: bool = False) -> tuple[tuple[int, ...], ...]:
    """A 只能位于一端。「跳跃」保守地至多允许一次中间缺点。"""
    windows = []
    for length in range(size, size + 1 + int(skip_rank)):
        for start in range(1, 16 - length):
            ranks = tuple(14 if r == 1 else r for r in range(start, start + length))
            if length == size:
                windows.append(ranks)
            else:
                for i in range(1, size):
                    windows.append(ranks[:i] + ranks[i + 1:])
    return tuple(windows)


@lru_cache(maxsize=4)
def _straight_sets(size: int, skip_rank: bool) -> frozenset[frozenset[int]]:
    return frozenset(map(frozenset, straight_windows(size, skip_rank)))


def _flexible_groups(
    cards: list[Card], rules: frozenset[str],
) -> tuple[tuple[Card, ...], tuple[Card, ...]]:
    """分别选择同族和连环的参与牌，未成型的第五张不能白算传闻。"""
    merge = "merge_suits" in rules
    skip = "skip_rank" in rules
    minimum = 4 if "four_cards" in rules else 5
    flush = run = ()
    for n in range(len(cards), minimum - 1, -1):
        for group in itertools.combinations(cards, n):
            if len({suit_group(c.suit, merge) for c in group if c.enhancement != "wild"}) <= 1:
                if not flush or (len(flush) == n and sum(c.chip_value for c in group) > sum(c.chip_value for c in flush)):
                    flush = group
            if frozenset(c.rank for c in group) in _straight_sets(n, skip):
                if not run or (len(run) == n and sum(c.chip_value for c in group) > sum(c.chip_value for c in run)):
                    run = group
    return flush, run


def classify_hand(cards: Sequence[Card], *, hand_rules: frozenset[str] = frozenset()) -> HandEvaluation:
    """判定 1~5 张牌的最强扑克牌型（含高阶隐藏牌型、经典 9 大牌型，以及无点数花色的混沌/石刻附带计分牌）。"""
    if not cards:
        raise ValueError("至少需要 1 张牌才能判定牌型")
    if len(cards) > 5:
        raise ValueError(f"单次最多打出 5 张牌，当前传入 {len(cards)} 张")

    regular = [c for c in cards if not c.is_stone]
    stones = tuple(c for c in cards if c.is_stone)
    if not regular:
        return HandEvaluation("high_card", HAND_TYPE_NAMES_ZH["high_card"], stones, HAND_TYPE_RANK["high_card"])

    if len(regular) >= 4 and (hand_rules or any(c.enhancement == "wild" for c in regular)):
        flush, run = _flexible_groups(regular, hand_rules)
    else:
        flush = tuple(regular) if len(regular) == 5 and len({c.suit for c in regular}) == 1 else ()
        run = tuple(regular) if _is_straight(regular) else ()
    # 仅确认四张可成同族/连环，不能直接外推到族中秘闻或隐藏牌型。
    is_flush = len(flush) == 5
    is_straight = len(run) == 5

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
    if flush:
        return HandEvaluation("flush", HAND_TYPE_NAMES_ZH["flush"], flush + stones, HAND_TYPE_RANK["flush"])
    if run:
        return HandEvaluation("straight", HAND_TYPE_NAMES_ZH["straight"], run + stones, HAND_TYPE_RANK["straight"])
    if sizes[0] == 3:
        return HandEvaluation("three_of_a_kind", HAND_TYPE_NAMES_ZH["three_of_a_kind"], tuple(groups[0]) + stones, HAND_TYPE_RANK["three_of_a_kind"])
    if len(sizes) >= 2 and sizes[0] == 2 and sizes[1] == 2:
        scoring = tuple(groups[0] + groups[1]) + stones
        return HandEvaluation("two_pair", HAND_TYPE_NAMES_ZH["two_pair"], scoring, HAND_TYPE_RANK["two_pair"])
    if sizes[0] == 2:
        return HandEvaluation("one_pair", HAND_TYPE_NAMES_ZH["one_pair"], tuple(groups[0]) + stones, HAND_TYPE_RANK["one_pair"])

    highest = max(regular, key=lambda c: c.rank)
    return HandEvaluation("high_card", HAND_TYPE_NAMES_ZH["high_card"], (highest,) + stones, HAND_TYPE_RANK["high_card"])


@dataclass(frozen=True)
class RoundProfile:
    hand_size: int
    plays: int
    discards: int
    informants_cap: int


def round_profile(
    character_index: int, difficulty: int, informants: Sequence[InformantEffect] = (),
) -> RoundProfile:
    """仅为未识别的初值提供回退，实测行动次数和槽位优先。"""
    cid = int(character_index)
    reduce_discard = int(difficulty) >= (7 if cid == 1 else 2)
    size, plays = (10 if cid == 5 else 8), (3 if cid == 2 else 4)
    discards = 3 if reduce_discard or not 1 <= cid <= 6 or not difficulty else 4
    for effect in informants:
        size += effect.extra_hand
        plays += effect.extra_plays
        discards += effect.extra_discards
    return RoundProfile(max(1, size), max(1, plays), max(0, discards),
                        6 if cid == 2 else 4 if cid == 5 else 5)


# 常规回合的参考分数。只给商店评估下一关，不回填牌桌，更不拿它判断斩杀。
# 资料对照 https://silverpalace.life/zh-hans/database/scarlet-gambit/
_NORMAL_TARGETS = (
    (120, 225, 300, 1000, 1500, 2000),
    (150, 225, 300, 1000, 1500, 2000, 3000, 4500),
    (150, 225, 300, 1000, 1500, 2000, 3000, 4500, 6000, 7000),
    (150, 225, 300, 1000, 1500, 2000, 3000, 4500, 6000, 7000, 10500, 14000),
    (150, 225, 300, 1100, 1650, 2200, 3500, 5250, 7000, 8000, 12000, 16000),
    (150, 225, 300, 1100, 1650, 2200, 3500, 5250, 7000, 8000, 12000, 16000),
    (150, 225, 300, 1100, 1650, 2200, 3500, 5250, 7000, 8000, 12000, 16000, 20000, 30000),
    (150, 225, 300, 1500, 2250, 3000, 4000, 6000, 8000, 10000, 15000, 20000, 25000, 37500),
)


def next_round_target(character_index: int, difficulty: int, index: int, current: int) -> int | None:
    """角色关卡、轮次和已读目标都吻合才查表。红藤尽头、版本变化和识别冲突沿用估计。"""
    if not (1 <= character_index <= 6 and 1 <= difficulty <= (8 if character_index == 1 else 3)):
        return None
    targets = _NORMAL_TARGETS[difficulty - 1 if character_index == 1 else difficulty + 4]
    if 1 <= index < len(targets) and targets[index - 1] == current:
        return targets[index]
    return None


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
        # 同一款饮品可能只识别出升级，也可能读到完整的升级数值。两项都精确匹配才折算等级。
        spec = DEFAULT_HAND_BASE_SCORES[hand_type]
        steps, remainder = divmod(add_rumor, spec.step_rumor)
        if steps > 0 and not remainder and add_cred == steps * spec.step_cred:
            levels, add_rumor, add_cred = steps, 0, 0.0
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


def _effect_count(e: InformantEffect, st: TableState, used: int, played: int, owned: int, hand_type: str) -> int:
    """可以通过画面和本手确定的触发次数，未解析的条件一律不预支。"""
    match e.condition:
        case "last_play":
            return int(st.plays_left == 1)
        case "two_discards":
            return int(st.discards_left >= 2)
        case "no_discards":
            return int(st.discards_left == 0)
        case "two_scoring":
            return int(used == 2)
        case "five_scoring":
            return int(used == 5)
        case "two_unused":
            return int(played - used == 2)
        case "per_unused":
            return max(0, played - used)
        case "per_discard":
            return max(0, st.discards_left)
        case "per_informant":
            return max(owned, st.informants_used)
        case "per_level":
            return st.hand_levels.get(hand_type, 1)
        case "level_sum":
            # 只统计常规九类公开牌型。上游另外预留的三种牌型不默认贡献等级。
            return sum(st.hand_levels.get(kind, 1) for kind in HAND_TYPES_ORDER[-9:])
        case _:
            return int(not e.conditional_uncertain)


def score_hand(
    cards: Sequence[Card],
    state: TableState | None = None,
    *,
    informants: Sequence[InformantEffect] | None = None,
    held_multiplier: float = 1.0,
) -> ScoreBreakdown:
    """依次结算参与牌、留手效果和实际槽位顺序的知情者。"""
    st = state or TableState()
    effects = informants if informants is not None else st.informants
    flags = frozenset(e.hand_rule for e in effects if e.hand_rule)
    ev = classify_hand(cards, hand_rules=flags)
    base_rumor, base_cred = st.hand_base(ev.hand_type)
    # 判型器按组和点数返回，逐张结算要恢复出牌顺序。身份区分同点同色的副本。
    if "all_scored" in flags or len(ev.scoring_cards) == len(cards):
        scoring = tuple(cards)
    else:
        included = {id(c) for c in ev.scoring_cards}
        scoring = tuple(c for c in cards if id(c) in included)

    card_rumor = inf_rumor = 0
    inf_cred = 0.0
    total_cred = float(base_cred)
    mult_factor = 1.0
    merge, faces = "merge_suits" in flags, "all_faces" in flags
    per_card, per_hand = [], []
    for e in effects:
        if e.condition == "different_ranks":
            count = int(len(scoring) >= 2 and len({c.rank for c in scoring if not c.is_stone}) == len(scoring))
        elif e.condition == "straight_suit":
            suits = Counter(suit_group(c.suit, merge) for c in cards if not c.is_stone and c.enhancement != "wild")
            count = int(max(suits.values(), default=0) + sum(c.enhancement == "wild" for c in cards) >= 3)
        else:
            count = _effect_count(e, st, len(scoring), len(cards), len(effects), ev.hand_type)
        if count and not e.matches_hand(ev.hand_type, cards):
            count = 0
        if e.trigger_scope == "per_card" and count:
            per_card.append((e, count))
            count = 0
        per_hand.append((e, count))

    for c in scoring:
        repeat = 1
        if flags and not c.is_stone:
            for e in effects:
                if (e.hand_rule == "repeat_face" and (faces or c.is_face)
                        or e.hand_rule == "repeat_odd" and c.rank in (3, 5, 7, 9, 14)
                        or e.hand_rule == "repeat_even" and c.rank in (2, 4, 6, 8, 10)):
                    repeat += 1
        for _ in range(repeat):
            card_rumor += c.chip_value
            total_cred += c.bonus_mult
            if c.mult_factor > 0:
                mult_factor *= c.mult_factor
                total_cred *= c.mult_factor
            for e, count in per_card:
                if not e.matches_card(c, merge_suits=merge, all_faces=faces):
                    continue
                inf_rumor += e.add_rumor * count
                inf_cred += e.add_cred * count
                factor = e.mult_cred ** count if e.mult_cred > 0 else 1.0
                total_cred = (total_cred + e.add_cred * count) * factor
                mult_factor *= factor

    total_cred *= held_multiplier
    mult_factor *= held_multiplier
    for e, count in per_hand:
        if count and (e.required_suit or e.required_ranks or e.face_only or e.parity):
            if not any(e.matches_card(c, merge_suits=merge, all_faces=faces) for c in scoring):
                count = 0
        # 恐惧、狡猾、愉悦是知情者自身的版本加成，每次出牌只结算一次。
        inf_rumor += e.variant_rumor + e.add_rumor * count
        additive = e.variant_cred + e.add_cred * count
        inf_cred += additive
        factor = e.variant_multiplier * (e.mult_cred ** count if e.mult_cred > 0 else 1.0)
        total_cred = (total_cred + additive) * factor
        mult_factor *= factor

    total_rumor = max(0, int(base_rumor) + int(card_rumor) + int(inf_rumor))
    total_cred = max(1.0, total_cred)
    raw_score = float(total_rumor) * float(total_cred)
    # 若存在实机出牌得分自校准系数（优先按该牌型实测校准，其次全局校准），应用校准以贴合真实对局输出
    cal_scale = float(st.score_scale_by_hand.get(ev.hand_type, st.global_score_scale))
    if not (0.05 <= cal_scale <= 25.0):
        cal_scale = 1.0
    total_score = max(1, int(round(raw_score * cal_scale))) if raw_score > 0 else 0

    return ScoreBreakdown(
        hand_type=ev.hand_type,
        hand_name=ev.hand_name,
        scoring_cards=scoring,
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
        self.global_scale: float = 1.0
        self._sample_count: int = 0

    def reset(self) -> None:
        self.hand_scales.clear()
        self.hand_real_samples.clear()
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
        ratio = max(0.08, min(20.0, float(actual_delta) / float(predicted_raw)))
        prev = self.hand_scales.get(hand_type)
        # 指数滑动更新：对骤降（如虚高 7 倍）或骤升（如刚买了 ×3 乘算卡）快速收敛
        updated = ratio if prev is None else (prev * 0.35 + ratio * 0.65)
        self.hand_scales[hand_type] = round(updated, 4)
        samples = self.hand_real_samples.setdefault(hand_type, [])
        samples.append(int(actual_delta))
        if len(samples) > 8:
            del samples[:-8]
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
        state.score_scale_by_hand = dict(self.hand_scales)
        state.global_score_scale = float(self.global_scale)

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
    """按每张实体牌追踪本回合是否已见，跨回合保留火漆对底牌库的永久改造。"""

    def __init__(self, initial_cards: Iterable[Card] | None = None, *, character_index: int = 0) -> None:
        self._full: list[tuple[Card, bool]]
        self.reset_run(initial_cards, character_index=character_index)

    def reset_run(self, initial_cards: Iterable[Card] | None = None, *, character_index: int = 0) -> None:
        """新开一局时按当前角色专属规则恢复底牌库并清空已见记录。"""
        cards = initial_cards if initial_cards is not None else deck_for_character(character_index)
        self._full = [(c, False) for c in cards]
        self._removed: Counter[tuple[int, str]] = Counter()

    def reset_round(self) -> None:
        """新回合洗牌重置本回合已见记录（保留本局火漆对底牌库的永久改造）。"""
        self._full = [(c, False) for c, _ in self._full]
        self._removed.clear()

    def _replace_one_in_deck(self, old_card: Card, new_card: Card | None) -> bool:
        # 火漆优先改造已见的手牌副本，染色或转为混沌后仍不能从牌库抽到它。
        matches = (i for i, (c, _) in enumerate(self._full) if c.key == old_card.key)
        i = max(matches, key=lambda idx: self._full[idx][1], default=None)
        if i is None:
            return False
        if new_card is None:
            self._full.pop(i)
        else:
            self._full[i] = (new_card, self._full[i][1])
        return True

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

    def apply_insignia(self, cards: Iterable[Card], description: str) -> int:
        """仅落库单一、确定的印记。无法区分同点同色的副本时不能把效果赋给所有副本。"""
        effects = {
            "劫夺": dict(enhancement="chips", bonus_chips=30),
            "重啸": dict(enhancement="cred", bonus_mult=4.0),
            "形变": dict(enhancement="wild"),
            "献身": dict(enhancement="sacrifice", mult_factor=2.0),
            "蛰伏": dict(enhancement="dormant", hold_mult=1.5),
            "挟持": dict(enhancement="hostage"),
            "契机": dict(enhancement="chance"),
        }
        marks = [value for key, value in effects.items() if key in description]
        if len(marks) != 1 or "随机" in description:
            return 0
        changed = 0
        for card in cards:
            if card.is_stone or sum(c.key == card.key for c, _ in self._full) != 1:
                continue
            # 印记互斥。概率触发的传闻和线索不计入保底分。
            updated = Card(card.rank, card.suit, seal=card.seal, **marks[0])
            changed += int(self._replace_one_in_deck(card, updated))
        return changed

    def known_cards(self, cards: Sequence[Card]) -> list[Card]:
        """把本局已确认的印记还原到画面中的牌，重复牌或缺失牌面保持原样。"""
        copies = Counter(c.key for c, _ in self._full)
        seen = Counter(c.key for c in cards)
        known = {c.key: c for c, _ in self._full if c.enhancement and copies[c.key] == seen[c.key] == 1}
        return [known.get(c.key, c) if not c.enhancement else c for c in cards]

    def commit_move(self, hand: Sequence[Card], indices: Sequence[int]) -> None:
        """每次确认行动完成后调用一次。刚弃掉的同点同色牌与新补的副本分开计。"""
        self.mark_seen(hand)
        self._removed.update(hand[i].key for i in set(indices))

    def mark_seen(self, cards: Iterable[Card]) -> None:
        """按同屏张数补记已见副本，重复读帧或短暂漏识时不重复扣牌。"""
        needed = Counter(c.key for c in cards)
        needed.update(self._removed)
        needed.subtract(c.key for c, seen in self._full if seen)
        for i, (c, seen) in enumerate(self._full):
            if not seen and needed[c.key] > 0:
                self._full[i] = (c, True)
                needed[c.key] -= 1

    def observe_hand(self, hand: Iterable[Card]) -> None:
        """观测当前手牌，更新本回合已见的各牌张数。"""
        self.mark_seen(hand)

    def remaining_cards(self) -> list[Card]:
        """返回牌库中尚未出现的剩余牌列表。"""
        return [c for c, seen in self._full if not seen]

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
    has_xmult = effect.mult_cred > 1.0 or effect.variant_multiplier > 1.0 or is_growth_xmult
    has_add_cred = effect.add_cred > 0.0 or effect.variant_cred > 0.0
    if has_xmult and not has_add_cred:
        bucket = 3
    elif has_xmult and has_add_cred:
        bucket = 2
    elif has_add_cred:
        bucket = 1
    else:
        bucket = 0
    return (bucket, round(float(effect.mult_cred), 3), round(float(effect.add_cred), 3))


def plan_informant_reorder_moves(effects: Sequence[InformantEffect]) -> list[tuple[int, int]]:
    """计算将当前左侧知情者排成「加算在前、乘算在后」所需的最精简鼠标拖动序列 ``[(from_idx, to_idx), ...]``。

    每一步 ``(f, t)`` 表示将当前位置 ``f`` 的卡片拖动至槽位 ``t``（等价于列表 ``item = cur.pop(f); cur.insert(t, item)``）。
    仅当「结算层级 bucket」确实存在逆序（例如乘算排在加算前面）时才生成拖动，避免同层级卡片无谓来回拖动。
    """
    n = len(effects)
    if n < 2:
        return []
    buckets = [informant_order_priority(e)[0] for e in effects]
    # 已经非严格递增（无任何高 bucket 排在低 bucket 之前）则完全无需拖动
    if all(buckets[i] <= buckets[i + 1] for i in range(n - 1)):
        return []

    # 跟踪 (bucket, orig_idx) 保证稳定排序（同 bucket 保持原相对顺序，最少拖动步数）
    cur = [(buckets[i], i) for i in range(n)]
    target = sorted(cur, key=lambda x: (x[0], x[1]))

    # 求 cur 相对于 target 顺序的最长公共递增子序列（LIS），不动 LIS 元素，只拖动其余元素到精确插槽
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
    fixed_items: set[tuple[int, int]] = set()
    while end != -1:
        fixed_items.add(cur[end])
        end = prev[end]

    moves: list[tuple[int, int]] = []
    to_move = [item for item in target if item not in fixed_items]
    for item in to_move:
        f_idx = cur.index(item)
        # 找到 item 在当前已排好的相对序列中应插入的精确下标（插在所有 target 序更小的 fixed/已归位元素之后）
        item_tr = rank_in_target[item]
        t_idx = 0
        for idx, other in enumerate(cur):
            if idx == f_idx:
                continue
            if other in fixed_items and rank_in_target[other] < item_tr:
                t_idx += 1
        if f_idx != t_idx:
            moved = cur.pop(f_idx)
            cur.insert(t_idx, moved)
            moves.append((f_idx, t_idx))
        fixed_items.add(item)
    return moves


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
    if effect.hand_rule or any(kw in norm for kw in ("4张传闻组成", "视作同花色", "相隔一个点数", "都会被计分", "视为人物", "等级总和", "少1张")):
        score += 20.0
    score += effect.variant_cred * 0.8 + effect.variant_rumor * 0.1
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


def parse_drink_upgrade(name: str, text: str) -> tuple[str | None, int, float]:
    """解析商店饮品升级的目标牌型与具体增量（例如 '提升连环等级，+30传闻+3可信度' -> ('straight', 30, 3.0)）。"""
    norm = _normalize_effect_text(f"{name} {text}")
    htype: str | None = None
    for kw, ht in _HAND_KEYWORDS:
        if kw in norm:
            htype = ht
            break
    if htype is None:
        return None, 0, 0.0
    eff = parse_informant_effect(name, text)
    return htype, eff.add_rumor, eff.add_cred


def classify_shop_offer_kind(name: str, text: str) -> str:
    """根据商品名称与描述文字粗分品类：知情者 / 饮品(拉格汽水) / 火漆印章。"""
    combo = f"{name} {text}"
    if not any(w in combo for w in ("选定", "火漆", "印章")) and (
        "宿命" in combo or "无法卖出或摧毁" in combo
        or _hand_rule(str(name).strip(), _normalize_effect_text(text))
        or re.search(r"(?:狡猾|恐惧|愉悦)[：:]\s*(?:可信度|传闻)", combo)
    ):
        return "informant"
    if any(kw in combo for kw in ("拉格", "汽水", "饮品", "鸡尾酒", "咖啡", "红茶", "特调")):
        if any(kw in combo for kw, _ in _HAND_KEYWORDS) or any(tok in combo for tok in ("等级", "提升", "升级", "传闻")):
            return "drink"
    if any(
        kw in combo
        for kw in (
            "火漆", "印章", "选定传闻", "选定牌", "转换为", "线索数量加倍", "线索加倍",
            "重啸", "劫夺", "形变", "献身", "蛰伏", "挟持", "契机", "恐惧", "狡猾", "愉悦", "取悦",
            "炼金", "衰变", "摧毁", "复制1张", "复制一张",
        )
    ):
        if not any(tok in combo for tok in ("回合开始", "牌组中", "这名知情者", "每使用", "每摧毁", "每打出", "每成功", "每向", "计分时")):
            return "wax"
    if any(kw in combo for kw in ("等级", "提升", "升级")) and any(kw in combo for kw, _ in _HAND_KEYWORDS):
        if not any(tok in combo for tok in ("概率", "每打出", "这名知情者", "等级总和")):
            return "drink"
    if any(kw in combo for kw in ("知情者", "传闻", "可信度", "倍率", "×", "触发", "回合", "出牌", "弃牌", "线索", "花色", "牌组", "+")):
        return "informant"
    return "unknown"
