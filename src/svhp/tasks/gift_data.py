"""自动送礼纯数据配置、角色名规范化与件数规划逻辑（无视觉/输入依赖）。"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

DAILY_PERSON_LIMIT = 3
DAILY_TOTAL_LIMIT = 12
MAX_GIFT_PEOPLE = 4
MAX_COIN_VALUE = 99_999_999
BUY_PRIORITIES: tuple[tuple[str, str], ...] = (
    ("best", "优先高好感（金礼优先，预算不足自动混搭紫礼）"),
    ("cheap", "优先省古董币（紫礼优先）"),
)
_VALID_BUY_PRIORITIES = {k for k, _ in BUY_PRIORITIES}

# 常见同谋角色名单（用于 OCR 轻度纠偏；未列出的新角色同样可直接按原文识别）
KNOWN_COMPANIONS: tuple[str, ...] = (
    "阿芙",
    "考狄莱",
    "馨西亚二世",
    "厄什栗",
    "汀思黎",
    "库拉蒂",
    "梭闪",
    "古科",
    "边沁",
    "劳伦",
    "摩戈",
    "法索",
    "尔阁",
    "咯噔队长",
    "蓝舌",
    "格林",
    "雷可司",
    "菲斯",
    "红蔷薇",
)

_CLEAN_NAME_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")
_SPLIT_LIST_RE = re.compile(r"[\s,，、;；\r\n]+")


def clean_name(text: str) -> str:
    """去除空白与标点，仅保留中文、字母与数字。"""
    norm = unicodedata.normalize("NFKC", str(text or ""))
    return _CLEAN_NAME_RE.sub("", norm)


def names_match(a: str, b: str) -> bool:
    """判断两段角色名是否指向同一人（长名字允许偶发单字 OCR 抖动）。"""
    ca = clean_name(a)
    cb = clean_name(b)
    if not ca or not cb:
        return False
    if ca == cb:
        return True
    longer = max(len(ca), len(cb))
    if longer <= 2:
        return False
    overlap = sum((Counter(ca) & Counter(cb)).values())
    return overlap >= 0.72 * longer


def canonical_companion_name(raw: str) -> str:
    """将 OCR 读到的同谋名字规范化；优先匹配已知角色名单，未知新角色返回清洗后原文。"""
    cleaned = clean_name(raw)
    if not cleaned:
        return ""
    exact = [n for n in KNOWN_COMPANIONS if n == cleaned]
    if exact:
        return exact[0]
    contained = [n for n in KNOWN_COMPANIONS if n in cleaned]
    if len(contained) == 1:
        return contained[0]
    fuzzy = [n for n in KNOWN_COMPANIONS if names_match(n, cleaned)]
    if len(fuzzy) == 1:
        return fuzzy[0]
    return cleaned


def parse_name_list(raw: object) -> tuple[str, ...]:
    """解析角色名单（支持字符串分隔或列表/元组，去重并保持先后顺序）。"""
    items: list[str] = []
    if isinstance(raw, str):
        tokens: Iterable[object] = _SPLIT_LIST_RE.split(raw.strip())
    elif isinstance(raw, (list, tuple, set)):
        tokens = raw
    else:
        return ()

    seen: set[str] = set()
    for tok in tokens:
        name = canonical_companion_name(str(tok or ""))
        if name and name not in seen:
            seen.add(name)
            items.append(name)
    return tuple(items)


@dataclass(frozen=True)
class ShopGiftItem:
    """内幕交换「礼物」页中的单件可购商品。"""

    name: str
    price: int


@dataclass(frozen=True)
class GiftConfig:
    """自动送礼配置（支持纯背包送礼或开启古董币自动补货）。"""

    max_people: int = MAX_GIFT_PEOPLE
    each_count: int = DAILY_PERSON_LIMIT
    allow_normal_gift: bool = True
    target_names: tuple[str, ...] = ()
    skip_names: tuple[str, ...] = ()
    skip_max_level: bool = True
    wait_settlement: bool = True
    auto_buy: bool = False
    buy_priority: str = "best"       # "best" | "cheap"
    coin_reserve: int = 100_000      # 买完至少保留多少古董币（0 表示不留）
    coin_limit: int = 30_000         # 单次运行最多花多少古董币（0 表示不限）

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_people": int(self.max_people),
            "each_count": int(self.each_count),
            "allow_normal_gift": bool(self.allow_normal_gift),
            "target_names": list(self.target_names),
            "skip_names": list(self.skip_names),
            "skip_max_level": bool(self.skip_max_level),
            "wait_settlement": bool(self.wait_settlement),
            "auto_buy": bool(self.auto_buy),
            "buy_priority": str(self.buy_priority),
            "coin_reserve": int(self.coin_reserve),
            "coin_limit": int(self.coin_limit),
        }


def normalize_gift_config(raw: object) -> GiftConfig:
    """将外部 JSON/字典/配置对象规范化为合法的 GiftConfig。"""
    if isinstance(raw, GiftConfig):
        data: dict[str, Any] = raw.to_dict()
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        return GiftConfig()

    def _clamp_int(key: str, default: int, low: int, high: int) -> int:
        try:
            val = int(data.get(key, default))
        except (TypeError, ValueError):
            val = default
        return max(low, min(high, val))

    prio_raw = str(data.get("buy_priority", "best") or "best").strip().lower()
    buy_priority = prio_raw if prio_raw in _VALID_BUY_PRIORITIES else "best"

    return GiftConfig(
        max_people=_clamp_int("max_people", MAX_GIFT_PEOPLE, 1, MAX_GIFT_PEOPLE),
        each_count=_clamp_int("each_count", DAILY_PERSON_LIMIT, 1, DAILY_PERSON_LIMIT),
        allow_normal_gift=bool(data.get("allow_normal_gift", True)),
        target_names=parse_name_list(data.get("target_names")),
        skip_names=parse_name_list(data.get("skip_names")),
        skip_max_level=bool(data.get("skip_max_level", True)),
        wait_settlement=bool(data.get("wait_settlement", True)),
        auto_buy=bool(data.get("auto_buy", False)),
        buy_priority=buy_priority,
        coin_reserve=_clamp_int("coin_reserve", 100_000, 0, MAX_COIN_VALUE),
        coin_limit=_clamp_int("coin_limit", 30_000, 0, MAX_COIN_VALUE),
    )


def compute_coin_budget(coins: int, reserve: int, limit: int, spent: int = 0) -> int:
    """计算当前允许花费的古董币预算（同时受保底留存与单次上限约束）。"""
    available = max(0, int(coins) - max(0, int(reserve)))
    cap = max(0, int(limit))
    if cap == 0:
        return available
    remain_limit = max(0, cap - max(0, int(spent)))
    return min(available, remain_limit)


def plan_gift_purchases(
    liked_names: list[str] | tuple[str, ...],
    shop_items: list[ShopGiftItem] | tuple[ShopGiftItem, ...],
    need: int,
    budget: int,
    priority: str = "best",
) -> list[tuple[ShopGiftItem, int]]:
    """根据角色喜欢的礼物列表与预算，规划最优购买清单 [(商品, 件数)]。

    规则：
    1. 只购买角色「送礼指南」中明确喜欢的礼物；
    2. 优先凑足尽量多的件数（钱不够全买金礼时自动混搭紫礼凑满件数，总好感更高）；
    3. 同等件数下，``best`` 优先总价最高（金礼好感更高），``cheap`` 优先总价最低（省古董币）。
    """
    want = max(0, int(need))
    money = max(0, int(budget))
    if want <= 0 or money <= 0:
        return []

    candidates = [
        item
        for item in shop_items
        if item.price > 0 and any(names_match(item.name, lk) for lk in liked_names)
    ]
    if not candidates:
        return []

    prefer_best = str(priority or "best").strip().lower() != "cheap"
    # 按单价排序，便于剪枝并保持同等价格下顺序稳定
    ordered = sorted(candidates, key=lambda x: (-x.price if prefer_best else x.price, x.name))

    for target_qty in range(want, 0, -1):
        best_choice: tuple[int, tuple[int, ...]] | None = None

        def _dfs(start_idx: int, picked: list[int], cur_cost: int) -> None:
            nonlocal best_choice
            if len(picked) == target_qty:
                score = cur_cost if prefer_best else -cur_cost
                if best_choice is None or score > best_choice[0]:
                    best_choice = (score, tuple(picked))
                return
            for i in range(start_idx, len(ordered)):
                nxt_cost = cur_cost + ordered[i].price
                if nxt_cost > money:
                    continue
                picked.append(i)
                _dfs(i, picked, nxt_cost)
                picked.pop()

        _dfs(0, [], 0)
        if best_choice is not None:
            counts = Counter(best_choice[1])
            return [(ordered[i], counts[i]) for i in sorted(counts)]
    return []


def compute_person_need(
    each_count: int,
    person_left: int,
    bonus_left: int,
    total_left: int,
) -> int:
    """计算当前角色本轮还需赠送的件数。

    规则说明：
    - 每人基础上限 3 件，界面显示「person_left/3 (+bonus_left)」；
    - 偶发触发「今日兴致很高」时 bonus_left > 0，会提供额外高倍次数；
    - 今日手动送过的次数会计入已送件数，避免重复超送；最终受 total_left 与 person_left 约束。
    """
    if total_left <= 0 or person_left <= 0:
        return 0
    cap_each = max(1, min(DAILY_PERSON_LIMIT, int(each_count)))
    bonus = max(0, int(bonus_left))
    # 基础额度中尚未用掉的次数（扣除额外赠送部分）
    base_left = max(0, int(person_left) - bonus)
    already_given = max(0, DAILY_PERSON_LIMIT - base_left)
    base_need = max(0, cap_each - already_given)
    # 若触发额外高倍次数且目标每人件数未完成（或设定为满额），顺带用掉额外次数
    want = base_need + bonus if (base_need > 0 or cap_each >= DAILY_PERSON_LIMIT) else 0
    return max(0, min(int(person_left), int(total_left), want))


def format_gift_config_summary(cfg: GiftConfig) -> str:
    """生成用于 GUI/日志展示的紧凑配置摘要。"""
    c = normalize_gift_config(cfg)
    mode = "喜欢/专属优先+普通补齐" if c.allow_normal_gift else "仅送喜欢/专属"
    if c.target_names:
        who = "指定：" + "、".join(c.target_names[:3]) + ("…" if len(c.target_names) > 3 else "")
    else:
        who = f"顺次 {c.max_people} 人"
    if c.auto_buy:
        prio = "金礼优先" if c.buy_priority == "best" else "省币优先"
        lim = f"上限{c.coin_limit}" if c.coin_limit > 0 else "不限额"
        buy_txt = f" · 缺礼自动买({prio}/{lim})"
    else:
        buy_txt = " · 仅背包"
    return f"{who} · 每人 {c.each_count} 件 · {mode}{buy_txt}"
