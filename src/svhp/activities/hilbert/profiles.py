"""希尔伯特旅馆可扩展角色构筑与智能购物策略系统。

设计目标：
1. 统一驱动「补给商店智能选购」与「三选一选卡」，避免无脑乱买或误踩负收益陷阱；
2. 内置主流角色/流派构筑模板（灰姑娘、侦探、重击蓄力、高频奇袭/千金、持续异常/流血、通用均衡）；
3. 支持零代码外部 JSON 热扩展，后续版本新增角色/催化剂/礼宾卡/纪念品无需改源码：
   - 单文件覆盖/新增：``data/activities/hilbert_profiles.json``
   - 分文件目录扩展：``data/activities/hilbert_profiles.d/*.json``（按文件名升序加载）

外部 JSON 示例（支持 ``"extends"`` 继承内置模板做增量覆盖）：
```json
{
  "profiles": [
    {
      "id": "crimson_rose",
      "display_name": "红蔷薇 · 燃烧辅助直伤",
      "extends": "cinderella",
      "combat_preset": "cinderella",
      "min_buy_score": 3.6,
      "preferred_keywords": [["燃烧", 5.0], ["奇袭技", 4.0]],
      "favorite_items": [["某新催化剂", 5.5]],
      "avoid_items": [["某陷阱纪念品", -8.0]]
    }
  ]
}
```
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from svhp.config import DATA_DIR

log = logging.getLogger("svhp")

# 通用负收益陷阱词条（源自希尔伯特旅馆实机与攻略避坑规则）
COMMON_TRAP_KEYWORDS: tuple[tuple[str, float], ...] = (
    ("招待券收益降低", -12.0),
    ("降低招待券", -12.0),
    ("商品价格提高", -10.0),
    ("价格提高", -8.0),
    ("无法获得治疗", -10.0),
    ("无法治疗", -10.0),
    ("受到的伤害提高", -7.0),
    ("受到伤害增加", -7.0),
    ("生命上限降低", -6.5),
    ("攻击力降低", -8.0),
    ("伤害降低", -8.0),
    ("每秒损失", -5.0),
    ("扣除生命", -5.5),
)

# 硬否决陷阱词条：命中且净词条分为负时强制不买
HARD_TRAP_KEYWORDS: tuple[str, ...] = (
    "降低招待券",
    "招待券收益降低",
    "无法获得治疗",
    "无法治疗",
    "商品价格提高",
    "攻击力降低",
    "伤害降低",
)

# 经济/招待券类词条与道具名（前中期加分，后期 10/12+ 减分防浪费券）
ECONOMY_KEYWORDS: tuple[str, ...] = (
    "启动资金",
    "招待券",
    "打折",
    "折扣",
    "价格降低",
    "货币",
)

_SURVIVAL_POSITIVE_KEYWORDS: tuple[str, ...] = (
    "治疗量",
    "恢复生命",
    "回复",
    "生命上限",
    "护盾",
    "减伤",
    "化解",
    "复活",
)

_RARITY_SHOP_BONUS: dict[int, float] = {
    3: 10.0,  # 金色
    2: 5.5,   # 紫色
    1: 1.5,   # 蓝色
    0: 0.0,   # 未知
}


@dataclass
class DamageFormulaState:
    """《白银之城》独立乘区伤害公式状态机（用于精准计算边际 DPS 收益与词条稀释）。

    公式：
    ``DPS = (1 + atk_pct) * (1 + mult_pct) * (1 + dmg_pct)
            * (1 + min(1.0, crit_rate) * crit_dmg)
            * (1 + vuln_pct) * (1 + final_dmg_pct) * (1 + speed_pct)``
    """

    atk_pct: float = 0.50
    mult_pct: float = 0.0
    dmg_pct: float = 0.25
    crit_rate: float = 0.50
    crit_dmg: float = 0.80
    vuln_pct: float = 0.0
    final_dmg_pct: float = 0.0
    speed_pct: float = 0.0

    @classmethod
    def from_profile(cls, profile: CharacterBuildProfile) -> DamageFormulaState:
        data = dict(profile.baseline_stats) if profile.baseline_stats else {}
        return cls(
            atk_pct=float(data.get("atk_pct", 0.50)),
            mult_pct=float(data.get("mult_pct", 0.0)),
            dmg_pct=float(data.get("dmg_pct", 0.25)),
            crit_rate=float(data.get("crit_rate", 0.50)),
            crit_dmg=float(data.get("crit_dmg", 0.80)),
            vuln_pct=float(data.get("vuln_pct", 0.0)),
            final_dmg_pct=float(data.get("final_dmg_pct", 0.0)),
            speed_pct=float(data.get("speed_pct", 0.0)),
        )

    def copy(self) -> DamageFormulaState:
        return DamageFormulaState(
            atk_pct=self.atk_pct,
            mult_pct=self.mult_pct,
            dmg_pct=self.dmg_pct,
            crit_rate=self.crit_rate,
            crit_dmg=self.crit_dmg,
            vuln_pct=self.vuln_pct,
            final_dmg_pct=self.final_dmg_pct,
            speed_pct=self.speed_pct,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "atk_pct": round(self.atk_pct, 4),
            "mult_pct": round(self.mult_pct, 4),
            "dmg_pct": round(self.dmg_pct, 4),
            "crit_rate": round(self.crit_rate, 4),
            "crit_dmg": round(self.crit_dmg, 4),
            "vuln_pct": round(self.vuln_pct, 4),
            "final_dmg_pct": round(self.final_dmg_pct, 4),
            "speed_pct": round(self.speed_pct, 4),
            "dps_mult": round(self.dps_multiplier(), 4),
        }

    def dps_multiplier(self) -> float:
        cr = min(1.0, max(0.0, self.crit_rate))
        cd = max(0.0, self.crit_dmg)
        return (
            max(0.1, 1.0 + self.atk_pct)
            * max(0.1, 1.0 + self.mult_pct)
            * max(0.1, 1.0 + self.dmg_pct)
            * max(0.1, 1.0 + cr * cd)
            * max(0.1, 1.0 + self.vuln_pct)
            * max(0.1, 1.0 + self.final_dmg_pct)
            * max(0.1, 1.0 + self.speed_pct)
        )

    def apply_deltas(self, deltas: dict[str, float]) -> None:
        self.atk_pct += float(deltas.get("atk_pct", 0.0))
        self.mult_pct += float(deltas.get("mult_pct", 0.0))
        self.dmg_pct += float(deltas.get("dmg_pct", 0.0))
        self.crit_rate += float(deltas.get("crit_rate", 0.0))
        self.crit_dmg += float(deltas.get("crit_dmg", 0.0))
        self.vuln_pct += float(deltas.get("vuln_pct", 0.0))
        self.final_dmg_pct += float(deltas.get("final_dmg_pct", 0.0))
        self.speed_pct += float(deltas.get("speed_pct", 0.0))

    def apply_text(self, text: str) -> dict[str, float]:
        deltas = parse_stat_deltas_from_text(text)
        self.apply_deltas(deltas)
        return deltas


_PCT_PATTERN = re.compile(
    r"(最终伤害|总伤害|暴击伤害|暴伤|谐振暴击倍率|暴击倍率|暴击率|谐振暴击|"
    r"全队攻击力|基础攻击力|攻击力|无视防御|防御损耗|穿透|易伤|"
    r"攻击速度|攻速|普攻伤害|普通攻击伤害|重击伤害|技能伤害|燃烧伤害|火伤|造成伤害|伤害提高|伤害提升|伤害加成)"
    r"[^0-9%+\-]{0,8}(\d{1,3}(?:\.\d+)?)\s*%"
)
_STACK_PATTERN = re.compile(r"最多[^\d]{0,4}(\d{1,2})\s*层")
_LV_PATTERN = re.compile(r"(?:角色等级|普攻等级|技能等级|绝技等级)[^0-9*]{0,6}(?:提升|提高|增加|\+)\s*(\d{1,2})")
_CRIT_BOTH_PATTERN = re.compile(r"暴击率[和与及]暴击伤害[^0-9%]{0,6}(\d{1,3}(?:\.\d+)?)\s*%")


def parse_stat_deltas_from_text(text: str) -> dict[str, float]:
    """从中文卡片/商店描述中保守提取各伤害乘区的数值增量（含机制型神卡等效权重）。"""
    blob = str(text or "").replace(" ", "").strip()
    if not blob:
        return {}
    deltas: dict[str, float] = {}
    is_stack = ("每层" in blob or "叠加" in blob or "每次" in blob)
    stack_mult = 1.0
    if is_stack:
        sm = _STACK_PATTERN.search(blob)
        stack_mult = float(min(5, int(sm.group(1)))) if sm else 3.0

    for m in _PCT_PATTERN.finditer(blob):
        key, raw_val = m.group(1), float(m.group(2)) / 100.0
        # 若为「永久提升 0.625」等小数值或每层增益，保守按有效层数折算
        val = min(0.80, raw_val * (stack_mult if ("每" in blob and raw_val <= 0.15) else 1.0))
        if key in ("最终伤害", "总伤害"):
            deltas["final_dmg_pct"] = deltas.get("final_dmg_pct", 0.0) + val
        elif key in ("暴击伤害", "暴伤", "谐振暴击倍率", "暴击倍率"):
            deltas["crit_dmg"] = deltas.get("crit_dmg", 0.0) + val
        elif key in ("暴击率", "谐振暴击"):
            deltas["crit_rate"] = deltas.get("crit_rate", 0.0) + val
        elif key in ("全队攻击力", "基础攻击力", "攻击力"):
            deltas["atk_pct"] = deltas.get("atk_pct", 0.0) + val
        elif key in ("无视防御", "防御损耗", "穿透", "易伤"):
            deltas["vuln_pct"] = deltas.get("vuln_pct", 0.0) + val
        elif key in ("攻击速度", "攻速"):
            deltas["speed_pct"] = deltas.get("speed_pct", 0.0) + val
        else:
            deltas["dmg_pct"] = deltas.get("dmg_pct", 0.0) + val

    # 双词条「暴击率和暴击伤害提升 X%」（如「狩猎的骑士」）：避免遗漏暴击率且不重复叠加暴伤
    if "crit_rate" not in deltas:
        cm = _CRIT_BOTH_PATTERN.search(blob)
        if cm:
            raw_c = float(cm.group(1)) / 100.0
            c_val = min(0.80, raw_c * (stack_mult if ("每" in blob and raw_c <= 0.15) else 1.0))
            deltas["crit_rate"] = deltas.get("crit_rate", 0.0) + c_val

    for lm in _LV_PATTERN.finditer(blob):
        lvs = min(5, int(lm.group(1)))
        deltas["mult_pct"] = deltas.get("mult_pct", 0.0) + lvs * 0.12

    # 高频增势 & 无显式百分比的机制型神卡等效独立乘区折算
    if "高频增势" in blob and "speed_pct" not in deltas and "dmg_pct" not in deltas:
        deltas["dmg_pct"] = deltas.get("dmg_pct", 0.0) + 0.08
    if "所有伤害均被视为暴击" in blob or "冰镇潘趣" in blob:
        deltas["crit_rate"] = deltas.get("crit_rate", 0.0) + 1.0
    if "均被视为释放2次" in blob or "双重奇袭" in blob:
        deltas["final_dmg_pct"] = deltas.get("final_dmg_pct", 0.0) + 0.14
    if "火中锻剑" in blob or ("临时淬火状态" in blob and "真实伤害" in blob):
        deltas["final_dmg_pct"] = deltas.get("final_dmg_pct", 0.0) + 0.28
    if "火海流淌" in blob or ("灰姑娘" in blob and "充能射击" in blob):
        deltas["mult_pct"] = deltas.get("mult_pct", 0.0) + 0.25
    if "猫眼晶" in blob or ("普攻有概率触发" in blob and "真实" in blob):
        deltas["final_dmg_pct"] = deltas.get("final_dmg_pct", 0.0) + 0.12
    if (
        "恢复30点绝技准备进度" in blob
        or "开始与终结" in blob
        or "绝技冷却时间降低" in blob
        or "短暂的终结" in blob
    ):
        deltas["speed_pct"] = deltas.get("speed_pct", 0.0) + 0.10
    if "攻击力降低" in blob:
        deltas["atk_pct"] = deltas.get("atk_pct", 0.0) - 0.15
    if "伤害降低" in blob:
        deltas["dmg_pct"] = deltas.get("dmg_pct", 0.0) - 0.15
    return deltas


def marginal_dps_gain(state: DamageFormulaState | None, text: str) -> float:
    """计算某张卡片/商品相对于当前乘区面板的边际 DPS 相对增益（如 +0.12 表示 +12%）。"""
    if state is None:
        return 0.0
    deltas = parse_stat_deltas_from_text(text)
    if not deltas:
        return 0.0
    base_dps = state.dps_multiplier()
    nxt = state.copy()
    nxt.apply_deltas(deltas)
    return (nxt.dps_multiplier() / max(0.01, base_dps)) - 1.0


@dataclass(frozen=True)
class CharacterBuildProfile:
    """单个主控角色/流派的构筑偏好与智能购物权重表。"""

    id: str
    display_name: str
    combat_preset: str = "general"
    description: str = ""
    preferred_keywords: tuple[tuple[str, float], ...] = ()
    avoid_keywords: tuple[tuple[str, float], ...] = ()
    favorite_items: tuple[tuple[str, float], ...] = ()
    avoid_items: tuple[tuple[str, float], ...] = ()
    category_weights: tuple[tuple[str, float], ...] = (
        ("礼宾卡", 2.4),
        ("催化剂", 1.8),
        ("纪念品", 1.6),
    )
    baseline_stats: tuple[tuple[str, float], ...] = (
        ("atk_pct", 0.50),
        ("mult_pct", 0.0),
        ("dmg_pct", 0.25),
        ("crit_rate", 0.50),
        ("crit_dmg", 0.80),
        ("vuln_pct", 0.0),
        ("final_dmg_pct", 0.0),
        ("speed_pct", 0.0),
    )
    min_buy_score: float = 3.5
    early_economy_bonus: float = 3.2
    save_for_gold_penalty: float = 2.0
    extends: str | None = None

    def category_weight(self, category: str) -> float:
        for cat, weight in self.category_weights:
            if cat == category:
                return float(weight)
        return 1.5


@dataclass(frozen=True)
class ShopItemEvaluation:
    """商店单格商品的智能评估结果。"""

    slot: tuple[int, int]
    name: str
    category: str
    rarity: str
    price: int
    score: float
    buy: bool
    reason: str
    detail_text: str = ""
    level: int | None = None


BUILTIN_BUILD_PROFILES: dict[str, CharacterBuildProfile] = {
    "cinderella": CharacterBuildProfile(
        id="cinderella",
        display_name="灰姑娘 · 普攻与重击",
        combat_preset="cinderella",
        description="围绕普攻/重击、淬火爆发、燃烧/暴击/最终伤害/攻速构筑；跳过纯治疗低收益催化剂与负收益陷阱。",
        preferred_keywords=(
            ("淬火", 4.8),
            ("灰姑娘", 5.0),
            ("最终伤害", 4.6),
            ("普攻", 4.5),
            ("普通攻击", 4.5),
            ("暴击伤害", 4.4),
            ("暴伤", 4.4),
            ("暴击率", 4.2),
            ("暴击", 4.2),
            ("燃烧", 4.2),
            ("灼烧", 4.2),
            ("重击", 4.0),
            ("无视防御", 4.0),
            ("伤害提高", 3.8),
            ("伤害提升", 3.8),
            ("绝技", 3.8),
            ("易伤", 3.8),
            ("造成伤害", 3.6),
            ("攻击力", 3.6),
            ("基础攻击", 3.6),
            ("攻击速度", 3.6),
            ("攻速", 3.6),
            ("全队攻击", 3.5),
            ("蓄力", 3.5),
            ("大招", 3.5),
            ("高频", 3.5),
            ("穿透", 3.5),
            ("角色等级", 3.2),
            ("失衡", 2.8),
            ("破盾", 2.6),
            ("破韧", 2.6),
            ("复活", 2.6),
            ("火", 2.0),
            ("霸体", 1.8),
            ("奇袭技", 1.8),
            ("护盾", 1.2),
        ),
        avoid_keywords=(
            ("低频", -3.2),
            ("治疗量", -2.4),
            ("受击", -1.6),
            *COMMON_TRAP_KEYWORDS,
        ),
        favorite_items=(
            ("烈焰盐", 5.5),
            ("火海流淌", 5.5),
            ("狩猎的骑士", 4.8),
            ("启动资金", 3.8),
            ("精炼碧玺", 3.2),
            ("金砂", 3.0),
            ("碧玺", 2.8),
        ),
        avoid_items=(
            ("日出红", -2.2),
        ),
        category_weights=(("礼宾卡", 2.4), ("催化剂", 1.8), ("纪念品", 1.6)),
        baseline_stats=(
            ("atk_pct", 0.80),
            ("mult_pct", 0.0),
            ("dmg_pct", 0.40),
            ("crit_rate", 0.75),
            ("crit_dmg", 1.20),
            ("vuln_pct", 0.0),
            ("final_dmg_pct", 0.0),
            ("speed_pct", 0.0),
        ),
        min_buy_score=3.8,
        early_economy_bonus=3.2,
        save_for_gold_penalty=2.0,
    ),
    "general": CharacterBuildProfile(
        id="general",
        display_name="通用均衡主控 · 输出/奇袭/生存",
        combat_preset="general",
        description="兼顾通用输出、暴击、奇袭技、护盾与生存容错，自动规避经济/治疗/承伤类陷阱。",
        preferred_keywords=(
            ("最终伤害", 4.2),
            ("伤害提高", 3.8),
            ("伤害提升", 3.8),
            ("造成伤害", 3.5),
            ("暴击伤害", 3.8),
            ("暴伤", 3.8),
            ("暴击率", 3.6),
            ("暴击", 3.6),
            ("攻击力", 3.6),
            ("全队攻击", 3.6),
            ("易伤", 3.5),
            ("破盾", 2.8),
            ("破韧", 2.8),
            ("绝技", 3.2),
            ("奇袭技", 3.0),
            ("护盾", 2.4),
            ("回复", 2.0),
            ("复活", 3.0),
            ("减伤", 2.2),
        ),
        avoid_keywords=COMMON_TRAP_KEYWORDS,
        favorite_items=(
            ("启动资金", 3.5),
            ("狩猎的骑士", 4.2),
        ),
        avoid_items=(),
        category_weights=(("礼宾卡", 2.4), ("催化剂", 1.8), ("纪念品", 1.6)),
        min_buy_score=3.0,
        early_economy_bonus=3.0,
        save_for_gold_penalty=1.8,
    ),
    "detective": CharacterBuildProfile(
        id="detective",
        display_name="侦探 · 重力技能与贯穿射击",
        combat_preset="detective",
        description="优先强化重力属性、技能伤害、暴击和贯穿射击。",
        favorite_items=(("猎狼时节", 6.0), ("猎鹿时节", 6.0)),
        preferred_keywords=(
            ("重力", 4.8), ("技能伤害", 4.6), ("蓄力射击", 4.6),
            ("最终伤害", 4.5), ("暴击伤害", 4.2), ("暴击率", 4.0),
            ("无视防御", 3.8), ("攻击力", 3.6), ("易伤", 3.6),
            ("伤害提高", 3.5), ("伤害提升", 3.5), ("绝技", 3.0),
        ),
        avoid_keywords=COMMON_TRAP_KEYWORDS,
    ),
    "heavy_loop": CharacterBuildProfile(
        id="heavy_loop",
        display_name="重击蓄力爆发 · 重击与低频伤害",
        combat_preset="heavy_loop",
        description="偏向重击/蓄力/低频增势、重力势能、失衡破韧与暴伤核爆。",
        preferred_keywords=(
            ("重击", 4.8),
            ("蓄力", 4.6),
            ("低频", 4.2),
            ("重力", 4.6),
            ("星尘", 4.4),
            ("彗星", 4.5),
            ("最终伤害", 4.5),
            ("暴击伤害", 4.4),
            ("暴伤", 4.4),
            ("暴击率", 4.0),
            ("暴击", 4.0),
            ("失衡", 3.8),
            ("破韧", 3.8),
            ("破盾", 3.5),
            ("攻击力", 3.6),
            ("绝技", 3.5),
            ("大招", 3.4),
            ("伤害提高", 3.6),
            ("伤害提升", 3.6),
            ("易伤", 3.6),
            ("护盾", 1.4),
        ),
        avoid_keywords=(
            ("高频", -1.5),
            *COMMON_TRAP_KEYWORDS,
        ),
        favorite_items=(
            ("金色黄玉", 5.5),
            ("钛铁矿", 5.0),
            ("星辉", 5.0),
            ("狩猎的骑士", 4.5),
            ("启动资金", 3.5),
        ),
        avoid_items=(),
        category_weights=(("礼宾卡", 2.4), ("催化剂", 1.9), ("纪念品", 1.6)),
        min_buy_score=3.6,
        early_economy_bonus=3.2,
        save_for_gold_penalty=2.0,
    ),
    "heiress_skill": CharacterBuildProfile(
        id="heiress_skill",
        display_name="高频奇袭技能 · 如千金/雷鸣充能流",
        combat_preset="general",
        description="偏向高频技能/奇袭技、冷却缩减、充能/反应能量与雷鸣导电连锁。",
        preferred_keywords=(
            ("奇袭技", 4.8),
            ("战技", 4.4),
            ("冷却", 4.6),
            ("充能", 4.4),
            ("反应能量", 4.5),
            ("高频", 4.4),
            ("绝技", 4.0),
            ("大招", 4.0),
            ("雷鸣", 4.4),
            ("导电", 4.4),
            ("闪电", 4.0),
            ("无敌", 3.2),
            ("闪避", 2.8),
            ("暴击", 3.8),
            ("最终伤害", 4.2),
            ("伤害提高", 3.8),
            ("伤害提升", 3.8),
            ("攻击力", 3.2),
        ),
        avoid_keywords=(
            ("低频", -3.0),
            *COMMON_TRAP_KEYWORDS,
        ),
        favorite_items=(
            ("精炼碧玺", 5.5),
            ("碧玺", 5.0),
            ("金砂", 4.8),
            ("启动资金", 3.6),
        ),
        avoid_items=(),
        category_weights=(("礼宾卡", 2.3), ("催化剂", 2.1), ("纪念品", 1.6)),
        min_buy_score=3.5,
        early_economy_bonus=3.2,
        save_for_gold_penalty=2.0,
    ),
    "dot_bleed": CharacterBuildProfile(
        id="dot_bleed",
        display_name="持续异常流 · 燃烧/流血/血祭转回复",
        combat_preset="general",
        description="偏向燃烧/流血/创伤/持续伤害与洗礼转回复，不惩罚流血体系自带的每秒扣血词条。",
        preferred_keywords=(
            ("持续伤害", 4.8),
            ("流血", 4.8),
            ("创伤", 4.5),
            ("血祭", 4.6),
            ("洗礼", 4.8),
            ("奉献", 4.5),
            ("燃烧", 4.4),
            ("灼烧", 4.4),
            ("异常", 4.2),
            ("攻击力", 3.6),
            ("伤害提高", 3.6),
            ("伤害提升", 3.6),
            ("最终伤害", 4.0),
            ("易伤", 3.6),
            ("恢复", 2.2),
            ("治疗量", 2.0),
        ),
        avoid_keywords=tuple(kw for kw in COMMON_TRAP_KEYWORDS if kw[0] != "每秒损失"),
        favorite_items=(
            ("沥青晶", 5.5),
            ("绿矾", 5.2),
            ("莲花玛瑙", 5.6),
            ("红莲玉", 5.6),
            ("荧光铀", 4.8),
            ("烈焰盐", 4.8),
            ("启动资金", 3.5),
        ),
        avoid_items=(),
        category_weights=(("催化剂", 2.3), ("礼宾卡", 2.1), ("纪念品", 1.7)),
        min_buy_score=3.5,
        early_economy_bonus=3.2,
        save_for_gold_penalty=2.0,
    ),
}


def _parse_pairs(raw: Any) -> tuple[tuple[str, float], ...]:
    if isinstance(raw, dict):
        out: list[tuple[str, float]] = []
        for k, v in raw.items():
            key = str(k).strip()
            if not key:
                continue
            try:
                out.append((key, float(v)))
            except (TypeError, ValueError):
                continue
        return tuple(out)
    if isinstance(raw, (list, tuple)):
        out = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                key = str(item[0]).strip()
                if not key:
                    continue
                try:
                    out.append((key, float(item[1])))
                except (TypeError, ValueError):
                    continue
        return tuple(out)
    return ()


def _merge_pairs(
    base: tuple[tuple[str, float], ...],
    override: tuple[tuple[str, float], ...],
) -> tuple[tuple[str, float], ...]:
    merged: dict[str, float] = dict(base)
    for k, v in override:
        merged[k] = float(v)
    return tuple(merged.items())


def _parse_profile_entry(
    profile_id: str,
    raw: dict[str, Any],
    existing: dict[str, CharacterBuildProfile],
) -> CharacterBuildProfile | None:
    if not isinstance(raw, dict):
        return None
    pid = str(raw.get("id") or profile_id).strip()
    if not pid:
        return None
    extends_raw = raw.get("extends")
    extends_id = str(extends_raw).strip() if extends_raw else None
    base = existing.get(extends_id) if extends_id else None

    if base is not None:
        pref = _merge_pairs(base.preferred_keywords, _parse_pairs(raw.get("preferred_keywords")))
        avoid = _merge_pairs(base.avoid_keywords, _parse_pairs(raw.get("avoid_keywords")))
        fav = _merge_pairs(base.favorite_items, _parse_pairs(raw.get("favorite_items")))
        avoid_it = _merge_pairs(base.avoid_items, _parse_pairs(raw.get("avoid_items")))
        cat_w = _merge_pairs(base.category_weights, _parse_pairs(raw.get("category_weights")))
        base_stats = _merge_pairs(base.baseline_stats, _parse_pairs(raw.get("baseline_stats")))
        combat_preset = str(raw.get("combat_preset") or base.combat_preset).strip() or "general"
        display_name = str(raw.get("display_name") or pid).strip()
        desc = str(raw.get("description") if "description" in raw else base.description).strip()
        min_buy = float(raw.get("min_buy_score", base.min_buy_score))
        early_econ = float(raw.get("early_economy_bonus", base.early_economy_bonus))
        save_gold = float(raw.get("save_for_gold_penalty", base.save_for_gold_penalty))
    else:
        pref = _parse_pairs(raw.get("preferred_keywords"))
        avoid = _merge_pairs(COMMON_TRAP_KEYWORDS, _parse_pairs(raw.get("avoid_keywords")))
        fav = _parse_pairs(raw.get("favorite_items"))
        avoid_it = _parse_pairs(raw.get("avoid_items"))
        parsed_cat = _parse_pairs(raw.get("category_weights"))
        cat_w = parsed_cat if parsed_cat else (("礼宾卡", 2.4), ("催化剂", 1.8), ("纪念品", 1.6))
        parsed_stats = _parse_pairs(raw.get("baseline_stats"))
        base_stats = parsed_stats if parsed_stats else (
            ("atk_pct", 0.50),
            ("mult_pct", 0.0),
            ("dmg_pct", 0.25),
            ("crit_rate", 0.50),
            ("crit_dmg", 0.80),
            ("vuln_pct", 0.0),
            ("final_dmg_pct", 0.0),
            ("speed_pct", 0.0),
        )
        combat_preset = str(raw.get("combat_preset") or "general").strip() or "general"
        display_name = str(raw.get("display_name") or pid).strip()
        desc = str(raw.get("description") or "").strip()
        min_buy = float(raw.get("min_buy_score", 3.5))
        early_econ = float(raw.get("early_economy_bonus", 3.2))
        save_gold = float(raw.get("save_for_gold_penalty", 2.0))

    return CharacterBuildProfile(
        id=pid,
        display_name=display_name,
        combat_preset=combat_preset,
        description=desc,
        preferred_keywords=pref,
        avoid_keywords=avoid,
        favorite_items=fav,
        avoid_items=avoid_it,
        category_weights=cat_w,
        baseline_stats=base_stats,
        min_buy_score=min_buy,
        early_economy_bonus=early_econ,
        save_for_gold_penalty=save_gold,
        extends=extends_id,
    )


def _iter_profile_files(extra_paths: Sequence[Path] | None = None) -> list[Path]:
    paths: list[Path] = []
    default_single = DATA_DIR / "activities" / "hilbert_profiles.json"
    default_dir = DATA_DIR / "activities" / "hilbert_profiles.d"
    if default_single.is_file():
        paths.append(default_single)
    if default_dir.is_dir():
        paths.extend(sorted(p for p in default_dir.glob("*.json") if p.is_file()))
    if extra_paths:
        for p in extra_paths:
            pp = Path(p)
            if pp.is_file():
                paths.append(pp)
            elif pp.is_dir():
                paths.extend(sorted(c for c in pp.glob("*.json") if c.is_file()))
    return paths


def load_build_profiles(extra_paths: Sequence[Path] | None = None) -> dict[str, CharacterBuildProfile]:
    """加载内置构筑模板并叠加外部 JSON 扩展（坏文件仅告警绝不崩溃）。"""
    profiles: dict[str, CharacterBuildProfile] = dict(BUILTIN_BUILD_PROFILES)
    for fp in _iter_profile_files(extra_paths):
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("希尔伯特旅馆：加载外部构筑配置 %s 失败（已忽略）：%s", fp, exc)
            continue
        if not isinstance(payload, dict):
            log.warning("希尔伯特旅馆：外部构筑配置 %s 根节点须为 JSON 对象（已忽略）", fp)
            continue
        if isinstance(payload.get("profiles"), list):
            for entry in payload["profiles"]:
                if isinstance(entry, dict):
                    try:
                        parsed = _parse_profile_entry(str(entry.get("id") or ""), entry, profiles)
                    except (TypeError, ValueError) as exc:
                        log.warning("希尔伯特旅馆：构筑条目解析失败（%s）：%s", fp, exc)
                        parsed = None
                    if parsed is not None:
                        profiles[parsed.id] = parsed
        else:
            for pid, entry in payload.items():
                if pid.startswith("_") or not isinstance(entry, dict):
                    continue
                try:
                    parsed = _parse_profile_entry(pid, entry, profiles)
                except (TypeError, ValueError) as exc:
                    log.warning("希尔伯特旅馆：构筑条目 %s 解析失败（%s）：%s", pid, fp, exc)
                    parsed = None
                if parsed is not None:
                    profiles[parsed.id] = parsed
    return profiles


def resolve_build_profile(
    build_profile: str | CharacterBuildProfile | None,
    *,
    combat_preset: str = "general",
    profiles: dict[str, CharacterBuildProfile] | None = None,
) -> CharacterBuildProfile:
    """将配置项解析为具体构筑模板；``"auto"`` 自动跟随 ``combat_preset``。"""
    if isinstance(build_profile, CharacterBuildProfile):
        return build_profile
    table = profiles if profiles is not None else load_build_profiles()
    key = str(build_profile or "auto").strip()
    if not key or key == "auto":
        if combat_preset in table:
            return table[combat_preset]
        return table.get("general", BUILTIN_BUILD_PROFILES["general"])
    if key in table:
        return table[key]
    if combat_preset in table:
        return table[combat_preset]
    return table.get("general", BUILTIN_BUILD_PROFILES["general"])


def list_build_profile_options(
    profiles: dict[str, CharacterBuildProfile] | None = None,
) -> tuple[tuple[str, str], ...]:
    """生成 GUI 下拉选项：``auto`` + 全部内置与外部扩展构筑模板。"""
    table = profiles if profiles is not None else load_build_profiles()
    opts: list[tuple[str, str]] = [("auto", "自动跟随主控预设（推荐）")]
    for pid, prof in table.items():
        tag = f"扩展 · {prof.display_name}" if pid not in BUILTIN_BUILD_PROFILES else prof.display_name
        opts.append((pid, tag))
    return tuple(opts)


def score_text_for_profile(
    text: str,
    profile: CharacterBuildProfile,
    *,
    card_strategy: str = "smart",
    room_progress: tuple[int, int] | None = None,
    stat_state: DamageFormulaState | None = None,
) -> tuple[float, list[str]]:
    """根据角色构筑模板对名称+效果描述文本打分，并返回简短命中原因列表。"""
    blob = str(text or "").strip()
    if not blob:
        return 0.0, []

    score = 0.0
    reasons: list[str] = []
    dmg_mult = 1.25 if card_strategy == "smart_damage" else 1.0
    surv_mode = card_strategy == "smart_survival"

    for name, w in profile.favorite_items:
        if name and name in blob:
            score += float(w)
            reasons.append(f"核心:{name}({w:+.1f})")
    for name, w in profile.avoid_items:
        if name and name in blob:
            if surv_mode and w < 0 and any(k in blob for k in _SURVIVAL_POSITIVE_KEYWORDS):
                continue
            score += float(w)
            reasons.append(f"避开:{name}({w:+.1f})")

    for kw, w in profile.preferred_keywords:
        if not kw or kw not in blob:
            continue
        delta = float(w)
        if surv_mode and kw in _SURVIVAL_POSITIVE_KEYWORDS:
            delta *= 1.5
        elif not surv_mode and kw not in _SURVIVAL_POSITIVE_KEYWORDS and delta > 0:
            delta *= dmg_mult
        score += delta
        reasons.append(f"{kw}({delta:+.1f})")

    if surv_mode:
        for kw in _SURVIVAL_POSITIVE_KEYWORDS:
            if kw in blob and not any(pk == kw for pk, _ in profile.preferred_keywords):
                score += 2.2
                reasons.append(f"生存:{kw}(+2.2)")

    for kw, w in profile.avoid_keywords:
        if not kw or kw not in blob:
            continue
        if surv_mode and kw in _SURVIVAL_POSITIVE_KEYWORDS:
            continue
        score += float(w)
        reasons.append(f"负:{kw}({w:+.1f})")

    # 前中期经济收益加分，后期 10/12+ 避免继续投资纯经济道具
    is_econ = any(ek in blob for ek in ECONOMY_KEYWORDS)
    if is_econ and room_progress is not None:
        cur_room = int(room_progress[0])
        if 0 < cur_room <= 6:
            score += profile.early_economy_bonus
            reasons.append(f"前期经济({profile.early_economy_bonus:+.1f})")
        elif cur_room >= 10 and score < 5.0:
            score -= 2.0
            reasons.append("后期经济(-2.0)")

    # 独立乘区边际 DPS 收益（自动反映稀释与暴击率溢出）
    if stat_state is not None and not surv_mode:
        dps_gain = marginal_dps_gain(stat_state, blob)
        if dps_gain > 0.0:
            bonus = min(6.0, dps_gain * 28.0)
            score += bonus
            reasons.append(f"公式+{dps_gain * 100.0:.1f}%")
        elif dps_gain < 0.0:
            pen = max(-6.0, dps_gain * 28.0)
            score += pen
            reasons.append(f"公式{dps_gain * 100.0:.1f}%")
        # 对直伤主控（灰姑娘）略降纯击破增势/破势伤害权重
        if profile.id == "cinderella" and ("击破增势" in blob or "破势伤害" in blob):
            if "最终伤害" not in blob and "暴击" not in blob:
                score -= 1.8
                reasons.append("非直伤增势(-1.8)")

    return score, reasons


def evaluate_shop_item(
    profile: CharacterBuildProfile,
    item: Any,
    *,
    detail_title: str = "",
    detail_desc: str = "",
    card_strategy: str = "smart",
    room_progress: tuple[int, int] | None = None,
    currency: int = 0,
    all_items: Sequence[Any] = (),
    stat_state: DamageFormulaState | None = None,
) -> ShopItemEvaluation:
    """综合评估补给商店单格商品是否值得购买（杜绝无脑乱买与误踩陷阱）。"""
    slot = (int(item.row), int(item.col))
    item_name = str(getattr(item, "name", "") or "").strip()
    display_name = str(detail_title or item_name or item.category).strip()
    rarity_tier = int(getattr(item, "rarity_tier", 0) or 0)
    rarity_label = str(getattr(item, "rarity", "未知") or "未知")
    full_text = " ".join(part for part in (item_name, detail_title.strip(), detail_desc.strip()) if part)

    # 兼容无文本的离线合成单测夹具：保持旧行为默认可购
    if not full_text:
        base_score = profile.category_weight(item.category) + _RARITY_SHOP_BONUS.get(rarity_tier, 0.0)
        return ShopItemEvaluation(
            slot=slot,
            name=item.category,
            category=item.category,
            rarity=rarity_label,
            price=int(item.price),
            score=base_score,
            buy=True,
            reason="无文本兜底可购",
            detail_text="",
            level=getattr(item, "level", None),
        )

    cat_w = profile.category_weight(item.category)
    rarity_bonus = _RARITY_SHOP_BONUS.get(rarity_tier, 0.0)
    text_score, reasons = score_text_for_profile(
        full_text,
        profile,
        card_strategy=card_strategy,
        room_progress=room_progress,
        stat_state=stat_state,
    )
    total = round(cat_w + rarity_bonus + text_score, 2)

    # 硬否决负收益陷阱
    hit_hard_trap = next((tk for tk in HARD_TRAP_KEYWORDS if tk in full_text), None)
    if hit_hard_trap is not None and text_score < -3.0:
        return ShopItemEvaluation(
            slot=slot,
            name=display_name,
            category=item.category,
            rarity=rarity_label,
            price=int(item.price),
            score=total,
            buy=False,
            reason=f"避坑负收益({hit_hard_trap})",
            detail_text=detail_desc.strip(),
            level=getattr(item, "level", None),
        )

    # 攒券守卫：若店内有当前买不起的金色商品，对低契合非金商品抬高门槛
    threshold = float(profile.min_buy_score)
    has_unaffordable_gold = any(
        not getattr(other, "sold_out", False)
        and int(getattr(other, "rarity_tier", 0) or 0) >= 3
        and int(getattr(other, "price", 0)) > int(currency)
        for other in all_items
    )
    is_early_econ = (
        room_progress is not None
        and 0 < int(room_progress[0]) <= 6
        and any(ek in full_text for ek in ECONOMY_KEYWORDS)
    )
    saved_note = ""
    if has_unaffordable_gold and rarity_tier < 3 and not is_early_econ and text_score < 6.0:
        threshold += float(profile.save_for_gold_penalty)
        saved_note = f"+攒金券门槛({profile.save_for_gold_penalty:.1f})"

    buy = total >= threshold
    reason_core = ", ".join(reasons[:3]) if reasons else f"类别({cat_w:.1f})+品质({rarity_bonus:.1f})"
    if buy:
        reason = f"推荐购买: {reason_core}"
    else:
        reason = f"得分 {total:.1f} < {threshold:.1f}{saved_note} ({reason_core})"
    return ShopItemEvaluation(
        slot=slot,
        name=display_name,
        category=item.category,
        rarity=rarity_label,
        price=int(item.price),
        score=total,
        buy=buy,
        reason=reason,
        detail_text=detail_desc.strip(),
        level=getattr(item, "level", None),
    )
