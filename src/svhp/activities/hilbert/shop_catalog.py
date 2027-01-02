"""希尔伯特旅馆商店的离线效果表。运行时只读本地数据，价格取本次商品列表。

礼宾卡与纪念品按白银之城 Wiki 的商店分类和实测名称整理，同编号异名合并。
效果为评分用摘要，图鉴中的基础券价不参与决策。催化剂按画面等级分别查表。
https://sp.csxylic.com/hotel/blessings/
https://sp.csxylic.com/hotel/relics/
https://silverpalace.life/zh-hans/database/privilege-cards/
https://silverpalace.life/zh-hans/database/mementos/
https://silverpalace.life/zh-hans/database/hotel-catalysts/
"""

from __future__ import annotations

import csv
import logging
from functools import cache
from pathlib import Path

from svhp.vision import normalize_text

from .vision import ShopSlotItem

log = logging.getLogger("svhp")


@cache
def _effects() -> dict[tuple[str, str, int | None], tuple[str, str]]:
    result = {}
    try:
        with Path(__file__).with_name("shop_catalog.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["来源"] != "商店":
                    continue
                for name in (row["名称"], row["别名"]):
                    if name:
                        result[row["类别"], normalize_text(name), None] = row["品质"], row["效果摘要"]
        with Path(__file__).with_name("shop_catalysts.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                for level in (1, 2, 3):
                    result["催化剂", normalize_text(row["名称"]), level] = "未知", row[f"Lv{level}"]
    except (OSError, UnicodeError, csv.Error, KeyError) as exc:
        log.warning("希尔伯特旅馆：商品图鉴读取异常，未收录商品将查看详情（%s）", exc)
    return result


def shop_effect(item: ShopSlotItem) -> str | None:
    """精确匹配类别和名称，缺少等级或已知品质冲突时留给详情识别。"""
    entry = _effects().get((item.category, normalize_text(item.name), item.level))
    if not entry:
        return None
    rarity, effect = entry
    if rarity != "未知" and item.rarity not in ("未知", rarity):
        return None
    return effect or None
