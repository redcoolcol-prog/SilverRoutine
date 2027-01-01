"""同谋「送礼指南」读取与「内幕交换」安全购买礼物模块（1920×1080 客户区画布原生实现）。

安全底线：
- 仅在用户显式开启 ``auto_buy=True`` 且确认当前角色今日仍可接收礼物时触发；
- 严格遵守古董币保底留存（``coin_reserve``）与单次运行消费上限（``coin_limit``）；
- 每次点击「确认」兑换前，双帧核验：商品名、兑换数量、总价（单价×件数）与当前余额；
- 点击「确认」后，核验「已获得」弹窗并验证古董币余额精确扣减，异常即中止绝不重复点击。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from svhp.coords import NormBox
from svhp.engine import BotContext, TaskTimeoutError
from svhp.tasks.gift_data import (
    GiftConfig,
    ShopGiftItem,
    clean_name,
    compute_coin_budget,
    names_match,
    plan_gift_purchases,
)
from svhp.vision import MatchResult, OcrEngine, find_text

log = logging.getLogger("svhp")

# ---------- 同谋左侧标签与「送礼指南」ROI / 坐标 ----------
TAB_PROFILE_NORM: tuple[float, float] = (0.058, 0.210)  # 左侧「侧写」圆形图标
TAB_RECORD_NORM: tuple[float, float] = (0.058, 0.440)   # 左侧「记录」圆形图标
ROI_RECORD_GUIDE: NormBox = (0.10, 0.23, 0.24, 0.32)    # 「送礼指南」标题

# ---------- 道具详情（送礼指南点开）ROI / 坐标 ----------
ROI_DETAIL_TITLE: NormBox = (0.24, 0.19, 0.34, 0.27)
ROI_DETAIL_NAME: NormBox = (0.42, 0.25, 0.69, 0.33)
ROI_DETAIL_OWNED: NormBox = (0.29, 0.51, 0.39, 0.63)
ROI_DETAIL_TRADE: NormBox = (0.42, 0.44, 0.62, 0.68)
DETAIL_NEXT_NORM: tuple[float, float] = (0.956, 0.845)  # 底部右侧下一件箭头
DETAIL_CLOSE_NORM: tuple[float, float] = (0.754, 0.228) # 右上角关闭按钮

# ---------- 内幕交换商城 ROI / 网格 ----------
ROI_SHOP_TITLE: NormBox = (0.04, 0.03, 0.16, 0.11)      # 「银河商港 / 内幕交换」
ROI_SHOP_TABS: NormBox = (0.04, 0.11, 0.52, 0.17)       # 「素材 / 礼物 / 红藤秘弈 / 互动家具」
ROI_SHOP_COINS: NormBox = (0.78, 0.02, 0.91, 0.09)      # 右上角古董币余额
ROI_SHOP_GRID: NormBox = (0.02, 0.33, 0.98, 0.77)       # 2 行 × 9 列礼物网格全区

_SHOP_COL_X0 = 148.0
_SHOP_COL_STEP = 199.4
_SHOP_COLS = 9
_SHOP_ROWS: tuple[tuple[int, int], ...] = (
    (394, 465),  # 第 1 行（金色 10000 币礼物）：价格 y≈394，名称 y≈465
    (699, 768),  # 第 2 行（紫色 2000 币礼物）：价格 y≈699，名称 y≈760..771
)

# ---------- 内幕交换兑换确认弹窗 ROI / 坐标 ----------
ROI_ORDER_TITLE: NormBox = (0.24, 0.23, 0.34, 0.31)
ROI_ORDER_NAME: NormBox = (0.42, 0.29, 0.69, 0.37)
ROI_ORDER_COUNT: NormBox = (0.42, 0.51, 0.56, 0.59)
ROI_ORDER_TOTAL: NormBox = (0.64, 0.51, 0.77, 0.59)
ROI_ORDER_CONFIRM: NormBox = (0.53, 0.67, 0.66, 0.75)
ORDER_PLUS_NORM: tuple[float, float] = (0.672, 0.594)   # 「+」加号中心（距右侧「^」最大键 83px，绝不误触）

# ---------- 购买后「已获得」弹窗 ROI ----------
ROI_GOT_TITLE: NormBox = (0.40, 0.16, 0.60, 0.28)
ROI_GOT_HINT: NormBox = (0.36, 0.86, 0.64, 0.97)
SAFE_BLANK_NORM: tuple[float, float] = (0.50, 0.92)

_INT_TAIL_RE = re.compile(r"(\d+)$")
_ORDER_COUNT_RE = re.compile(r"兑换数量[：:]?\s*(\d+)")


@dataclass(frozen=True)
class ItemDetailState:
    name: str
    owned: int | None
    trade_hit: MatchResult | None


@dataclass(frozen=True)
class ShopCard:
    item: ShopGiftItem
    click_center: tuple[int, int]  # 1920×1080 参考画布商品卡片点击中心


@dataclass(frozen=True)
class ExchangeOrderState:
    name: str
    count: int
    total: int
    confirm_hit: MatchResult


@dataclass(frozen=True)
class RestockResult:
    bought_counts: dict[str, int]
    spent_coins: int
    total_bought: int
    note: str = ""


# ======================================================================
# 一、只读视觉识别层（全离线可测）
# ======================================================================

def inspect_record_guide(image: np.ndarray, ocr: OcrEngine) -> MatchResult | None:
    """识别同谋「记录」页的「送礼指南」标题。"""
    return find_text(ocr.read(image, roi=ROI_RECORD_GUIDE), ["送礼指南"], min_confidence=0.75)


def inspect_item_detail(image: np.ndarray, ocr: OcrEngine) -> ItemDetailState | None:
    """解析从「送礼指南」点开的「道具详情」弹窗。"""
    if find_text(ocr.read(image, roi=ROI_DETAIL_TITLE), ["道具详情"], min_confidence=0.75) is None:
        return None
    name_lines = ocr.read(image, roi=ROI_DETAIL_NAME)
    name = ""
    for line in name_lines:
        cand = clean_name(line.text)
        if cand and cand != "礼物":
            name = cand
            break
    if not name:
        return None

    owned_lines = ocr.read(image, roi=ROI_DETAIL_OWNED)
    owned: int | None = None
    has_label = any("拥有数量" in line.text for line in owned_lines)
    if has_label:
        nums = [int(m.group(1)) for line in owned_lines if (m := re.fullmatch(r"\s*(\d+)\s*", line.text))]
        if len(nums) == 1:
            owned = nums[0]

    trade_hit = find_text(ocr.read(image, roi=ROI_DETAIL_TRADE), ["内幕交换"], min_confidence=0.75)
    return ItemDetailState(name=name, owned=owned, trade_hit=trade_hit)


def inspect_shop_coins(image: np.ndarray, ocr: OcrEngine) -> int | None:
    """识别「内幕交换」页面右上角的古董币余额（确认页面标题为内幕交换后才返回数值）。"""
    if find_text(ocr.read(image, roi=ROI_SHOP_TITLE), ["内幕交换"], min_confidence=0.75) is None:
        return None
    lines = ocr.read(image, roi=ROI_SHOP_COINS, use_cache=False)
    nums: list[int] = []
    for line in lines:
        cleaned = re.sub(r"[,\s]", "", line.text)
        m = _INT_TAIL_RE.search(cleaned)
        if m:
            nums.append(int(m.group(1)))
    return nums[0] if len(nums) == 1 else None


def inspect_shop_gifts(image: np.ndarray, ocr: OcrEngine) -> tuple[ShopCard, ...]:
    """一屏扫描「内幕交换 → 礼物」页签下的全部礼物卡片（2 行 × 9 列）。"""
    if find_text(ocr.read(image, roi=ROI_SHOP_TITLE), ["内幕交换"], min_confidence=0.75) is None:
        return ()
    lines = ocr.read(image, roi=ROI_SHOP_GRID, use_cache=False)
    if not lines:
        return ()

    cards: list[ShopCard] = []
    for price_y, name_y in _SHOP_ROWS:
        for col in range(_SHOP_COLS):
            col_x = _SHOP_COL_X0 + col * _SHOP_COL_STEP
            prices: list[int] = []
            name_parts: list[tuple[int, int, str]] = []
            for box in lines:
                cx, cy = box.center
                if abs(cx - col_x) > 88:
                    continue
                if abs(cy - price_y) <= 22:
                    m = _INT_TAIL_RE.search(re.sub(r"[,\s]", "", box.text))
                    if m:
                        prices.append(int(m.group(1)))
                elif abs(cy - name_y) <= 28:
                    name_parts.append((cy, cx, box.text))
            if len(prices) != 1 or not name_parts:
                continue
            name_parts.sort(key=lambda t: (t[0] // 14, t[1]))
            name = clean_name("".join(p[2] for p in name_parts))
            if not name:
                continue
            cards.append(
                ShopCard(
                    item=ShopGiftItem(name=name, price=prices[0]),
                    click_center=(int(round(col_x)), max(180, price_y - 105)),
                )
            )
    return tuple(cards)


def inspect_exchange_order(image: np.ndarray, ocr: OcrEngine) -> ExchangeOrderState | None:
    """解析内幕交换的礼物兑换确认窗口。"""
    if find_text(ocr.read(image, roi=ROI_ORDER_TITLE), ["道具详情"], min_confidence=0.75) is None:
        return None
    name_lines = ocr.read(image, roi=ROI_ORDER_NAME)
    name = ""
    for line in name_lines:
        cand = clean_name(line.text)
        if cand and cand != "礼物":
            name = cand
            break
    if not name:
        return None

    count_text = "".join(line.text for line in ocr.read(image, roi=ROI_ORDER_COUNT, use_cache=False))
    m_cnt = _ORDER_COUNT_RE.search(count_text)
    if m_cnt is None:
        return None
    count = int(m_cnt.group(1))

    total_lines = ocr.read(image, roi=ROI_ORDER_TOTAL, use_cache=False)
    totals = [
        int(m.group(1))
        for line in total_lines
        if (m := _INT_TAIL_RE.search(re.sub(r"[,\s]", "", line.text)))
    ]
    if len(totals) != 1:
        return None
    total = totals[0]

    confirm_hit = find_text(ocr.read(image, roi=ROI_ORDER_CONFIRM), ["确认"], min_confidence=0.75, exact=True)
    if confirm_hit is None:
        return None
    return ExchangeOrderState(name=name, count=count, total=total, confirm_hit=confirm_hit)


def inspect_shop_received_popup(image: np.ndarray, ocr: OcrEngine) -> bool:
    """识别购买成功后弹出的「已获得」界面。"""
    if find_text(ocr.read(image, roi=ROI_GOT_TITLE), ["已获得"], min_confidence=0.75) is None:
        return False
    hint = find_text(
        ocr.read(image, roi=ROI_GOT_HINT),
        ["点击空白区域关闭", "点击空白处关闭", "点击空白处继续", "点击任意位置继续"],
        min_confidence=0.68,
    )
    return hint is not None


# ======================================================================
# 二、实机读取偏好与安全购买执行层
# ======================================================================

def read_liked_gifts_from_record(ctx: BotContext, companion_name: str) -> tuple[list[ItemDetailState], MatchResult | None]:
    """在同谋页切至「记录 → 送礼指南」，逐件翻阅该角色喜欢的全部礼物。

    结束后画面停留在最后一件礼物的「道具详情」弹窗上，便于直接点击「内幕交换」或关闭返回。
    """
    # 1. 点击左侧「记录」页签直至看到「送礼指南」
    guide_hit: MatchResult | None = None
    for _ in range(3):
        guide_hit = inspect_record_guide(ctx.grab().image, ctx.ocr)
        if guide_hit is not None:
            break
        ctx.click_norm(*TAB_RECORD_NORM, cooldown_s=0.5)
        try:
            _, guide_hit = ctx.wait_for(
                lambda f: inspect_record_guide(f.image, ctx.ocr),
                timeout_s=3.5,
                poll_s=0.3,
                desc=f"{companion_name}送礼指南",
            )
            break
        except TaskTimeoutError:
            continue
    if guide_hit is None:
        raise RuntimeError(f"未能打开「{companion_name}」的记录页送礼指南")

    # 2. 点击「送礼指南」标题正下方第 1 件礼物图标打开道具详情
    gx, gy = guide_hit.center
    first_icon_nx = min(0.95, (gx + 14) / 1920.0)
    first_icon_ny = min(0.95, (gy + 74) / 1080.0)
    first_detail: ItemDetailState | None = None
    for _ in range(3):
        ctx.click_norm(first_icon_nx, first_icon_ny, cooldown_s=0.5)
        try:
            _, first_detail = ctx.wait_for(
                lambda f: inspect_item_detail(f.image, ctx.ocr),
                timeout_s=3.5,
                poll_s=0.25,
                desc="喜欢礼物道具详情",
            )
            break
        except TaskTimeoutError:
            continue
    if first_detail is None:
        raise RuntimeError(f"未能打开「{companion_name}」送礼指南中的礼物详情")

    found: list[ItemDetailState] = [first_detail]
    seen_names: set[str] = {first_detail.name}
    last_trade_hit = first_detail.trade_hit

    # 3. 顺次点击右侧下一件箭头收集全部喜欢礼物（最多 6 件防死循环，翻回已见项即停）
    for _ in range(6):
        prev_name = found[-1].name
        nxt_detail: ItemDetailState | None = None
        for _ in range(2):
            ctx.click_norm(*DETAIL_NEXT_NORM, cooldown_s=0.4)
            try:
                _, cand = ctx.wait_for(
                    lambda f: d if (d := inspect_item_detail(f.image, ctx.ocr)) and not names_match(d.name, prev_name) else None,
                    timeout_s=1.8,
                    poll_s=0.2,
                    desc="下一件喜欢礼物",
                )
                nxt_detail = cand
                break
            except TaskTimeoutError:
                continue
        if nxt_detail is None or any(names_match(nxt_detail.name, sn) for sn in seen_names):
            break
        found.append(nxt_detail)
        seen_names.add(nxt_detail.name)
        if nxt_detail.trade_hit is not None:
            last_trade_hit = nxt_detail.trade_hit

    return found, last_trade_hit


def close_detail_back_to_profile(ctx: BotContext) -> None:
    """从道具详情弹窗退回同谋「侧写」页。"""
    if inspect_item_detail(ctx.grab().image, ctx.ocr) is not None:
        ctx.click_norm(*DETAIL_CLOSE_NORM, cooldown_s=0.45)
    ctx.click_norm(*TAB_PROFILE_NORM, cooldown_s=0.45)


def _buy_single_gift_order(
    ctx: BotContext,
    card: ShopCard,
    qty: int,
    coins_before: int,
) -> int:
    """在内幕交换「礼物」页安全购买单种礼物 qty 件，返回核验后的新古董币余额。"""
    unit_price = card.item.price
    expected_total = unit_price * qty
    if coins_before < expected_total:
        raise RuntimeError(f"古董币不足：购买 {card.item.name}×{qty} 需 {expected_total}，当前仅 {coins_before}")

    # 1. 点击商品卡片打开兑换窗口并核对数量为 1、名称与单价一致
    order: ExchangeOrderState | None = None
    for _ in range(3):
        ctx.click_norm(card.click_center[0] / 1920.0, card.click_center[1] / 1080.0, cooldown_s=0.5)
        try:
            _, cand = ctx.wait_for(
                lambda f: (
                    o
                    if (o := inspect_exchange_order(f.image, ctx.ocr)) is not None
                    and names_match(o.name, card.item.name)
                    and o.count == 1
                    and o.total == unit_price
                    else None
                ),
                timeout_s=3.5,
                poll_s=0.25,
                desc=f"{card.item.name} 兑换窗口",
            )
            order = cand
            break
        except TaskTimeoutError:
            continue
    if order is None:
        raise RuntimeError(f"未能打开并核对「{card.item.name}」兑换窗口，已取消购买")

    # 2. 逐次点击「+」调至目标件数 qty（每步必须核对 count 与 total 严格一致，绝不乱点）
    for target_cnt in range(2, qty + 1):
        adjusted = False
        for attempt in range(3):
            ctx.click_norm(*ORDER_PLUS_NORM, cooldown_s=0.35)
            try:
                _, cur = ctx.wait_for(
                    lambda f: (
                        o
                        if (o := inspect_exchange_order(f.image, ctx.ocr)) is not None
                        and names_match(o.name, card.item.name)
                        and o.count == target_cnt
                        and o.total == unit_price * target_cnt
                        else None
                    ),
                    timeout_s=2.0,
                    poll_s=0.2,
                    desc=f"调至 {target_cnt} 件",
                )
                order = cur
                adjusted = True
                break
            except TaskTimeoutError:
                cur_chk = inspect_exchange_order(ctx.grab().image, ctx.ocr)
                if cur_chk is None or not names_match(cur_chk.name, card.item.name):
                    raise RuntimeError(f"调整「{card.item.name}」数量时画面异常，已中止购买")
                if cur_chk.count == target_cnt and cur_chk.total == unit_price * target_cnt:
                    order = cur_chk
                    adjusted = True
                    break
                if cur_chk.count != target_cnt - 1 or attempt == 2:
                    raise RuntimeError(
                        f"期望将「{card.item.name}」调至 {target_cnt} 件，实际读到 {cur_chk.count} 件（总价 {cur_chk.total}），已中止购买"
                    )
        if not adjusted:
            raise RuntimeError(f"未能将「{card.item.name}」调至 {target_cnt} 件，已中止购买")

    # 3. 双帧最终核验（防止点击「+」延迟生效导致数量跳变）
    def _verify_final_order() -> tuple[object, ExchangeOrderState]:
        frame = ctx.grab()
        cur = inspect_exchange_order(frame.image, ctx.ocr)
        if cur is None:
            raise RuntimeError(f"购买「{card.item.name}」前未读清兑换窗口，已中止购买")
        if not names_match(cur.name, card.item.name) or cur.count != qty or cur.total != expected_total:
            raise RuntimeError(
                f"购买前核验不符：期望 {card.item.name}×{qty}({expected_total})，"
                f"实际 {cur.name}×{cur.count}({cur.total})，已中止购买"
            )
        return frame, cur

    _verify_final_order()
    ctx.sleep(0.18)
    confirm_frame, final_order = _verify_final_order()

    # 4. 点击「确认」兑换 → 等待「已获得」→ 关闭弹窗 → 核验古董币余额精确减少
    ctx.click_match(final_order.confirm_hit, confirm_frame, cooldown_s=0.6)
    ctx.wait_for(
        lambda f: True if inspect_shop_received_popup(f.image, ctx.ocr) else None,
        timeout_s=10.0,
        poll_s=0.35,
        desc="购买成功「已获得」弹窗",
    )

    expected_after = coins_before - expected_total
    for _ in range(3):
        ctx.click_norm(*SAFE_BLANK_NORM, cooldown_s=0.55)
        try:
            _, new_coins = ctx.wait_for(
                lambda f: c if (c := inspect_shop_coins(f.image, ctx.ocr)) is not None else None,
                timeout_s=4.0,
                poll_s=0.3,
                desc="返回内幕交换核验余额",
            )
            if new_coins != expected_after:
                raise RuntimeError(
                    f"购买「{card.item.name}×{qty}」后古董币余额不符：期望 {expected_after}，实际 {new_coins}"
                )
            log.info("已购买「%s」×%d（消耗 %d 古董币，余额 %d）", card.item.name, qty, expected_total, new_coins)
            return new_coins
        except TaskTimeoutError:
            if not inspect_shop_received_popup(ctx.grab().image, ctx.ocr):
                break
    raise RuntimeError(f"购买「{card.item.name}×{qty}」后未能核验古董币余额变化")


def restock_liked_gifts_from_companion(
    ctx: BotContext,
    companion_name: str,
    need: int,
    cfg: GiftConfig,
    *,
    already_spent: int = 0,
    is_companion_ready=None,
) -> RestockResult:
    """从同谋页出发：查「记录 → 送礼指南」→ 跳「内幕交换 → 礼物」按预算购买 need 件 → 返回同谋页。"""
    if need <= 0:
        return RestockResult({}, 0, 0)

    liked_details, trade_hit = read_liked_gifts_from_record(ctx, companion_name)
    liked_names = [d.name for d in liked_details]
    log.info("读取「%s」喜欢的礼物：%s", companion_name, "、".join(liked_names))

    # 确保当前停在确实显示「内幕交换」按钮的道具详情页（若末件无入口则翻页寻回有入口的喜欢礼）
    cur_detail = inspect_item_detail(ctx.grab().image, ctx.ocr)
    active_trade_hit = cur_detail.trade_hit if cur_detail is not None else None
    if active_trade_hit is None and trade_hit is not None:
        for _ in range(max(1, len(liked_details))):
            ctx.click_norm(*DETAIL_NEXT_NORM, cooldown_s=0.45)
            cur_detail = inspect_item_detail(ctx.grab().image, ctx.ocr)
            if cur_detail is not None and cur_detail.trade_hit is not None:
                active_trade_hit = cur_detail.trade_hit
                break
    if active_trade_hit is None:
        close_detail_back_to_profile(ctx)
        return RestockResult({}, 0, 0, f"{companion_name}喜欢的礼物未提供「内幕交换」购买入口")

    # 1. 点击「内幕交换」并等待商城加载出古董币余额
    coins: int | None = None
    for _ in range(2):
        ctx.click_match(active_trade_hit, ctx.last_frame, cooldown_s=0.6)
        try:
            _, coins = ctx.wait_for(
                lambda f: c if (c := inspect_shop_coins(f.image, ctx.ocr)) is not None else None,
                timeout_s=10.0,
                poll_s=0.4,
                desc="内幕交换页面",
            )
            break
        except TaskTimeoutError:
            cur_d = inspect_item_detail(ctx.grab().image, ctx.ocr)
            if cur_d is not None and cur_d.trade_hit is not None:
                active_trade_hit = cur_d.trade_hit
            else:
                break
    if coins is None:
        raise RuntimeError("点击「内幕交换」后未能打开商城或读取古董币余额")

    # 2. 切换到「礼物」页签并等待一屏礼物加载完毕（包含角色喜欢的任意一件即确认切页完成）
    shop_cards: tuple[ShopCard, ...] = ()
    for _ in range(3):
        frame = ctx.grab()
        tab_hit = find_text(ctx.ocr.read(frame.image, roi=ROI_SHOP_TABS), ["礼物"], min_confidence=0.75, exact=True)
        if tab_hit is None:
            raise RuntimeError("内幕交换顶部未找到「礼物」页签")
        ctx.click_match(tab_hit, frame, cooldown_s=0.55)
        try:
            _, loaded = ctx.wait_for(
                lambda f: (
                    cs
                    if (cs := inspect_shop_gifts(f.image, ctx.ocr))
                    and any(names_match(c.item.name, lk) for c in cs for lk in liked_names)
                    else None
                ),
                timeout_s=5.0,
                poll_s=0.35,
                desc="内幕交换礼物列表",
            )
            shop_cards = loaded
            break
        except TaskTimeoutError:
            continue
    if not shop_cards:
        for _ in range(3):
            ctx.press("esc", cooldown_s=0.6)
            if inspect_shop_coins(ctx.grab().image, ctx.ocr) is None:
                break
        return RestockResult({}, 0, 0, f"内幕交换「礼物」页未找到{companion_name}喜欢的礼物")

    # 3. 按保底留存与单次上限计算可用预算并规划购买清单
    fresh_coins = inspect_shop_coins(ctx.grab().image, ctx.ocr)
    if fresh_coins is not None:
        coins = fresh_coins
    budget = compute_coin_budget(coins, cfg.coin_reserve, cfg.coin_limit, spent=already_spent)
    plan = plan_gift_purchases(
        liked_names,
        [c.item for c in shop_cards],
        need,
        budget,
        priority=cfg.buy_priority,
    )

    card_by_name = {c.item.name: c for c in shop_cards}
    bought_counts: dict[str, int] = {}
    spent_here = 0
    for item, qty in plan:
        card = card_by_name[item.name]
        coins = _buy_single_gift_order(ctx, card, qty, coins)
        bought_counts[item.name] = bought_counts.get(item.name, 0) + qty
        spent_here += item.price * qty

    # 4. 按 Esc 从内幕交换返回同谋页
    for _ in range(3):
        ctx.press("esc", cooldown_s=0.6)
        if is_companion_ready is None:
            if inspect_shop_coins(ctx.grab().image, ctx.ocr) is None:
                break
        else:
            try:
                ctx.wait_for(
                    lambda f: True if is_companion_ready(f.image, ctx.ocr) else None,
                    timeout_s=5.0,
                    poll_s=0.35,
                    desc="从内幕交换返回同谋页",
                )
                break
            except TaskTimeoutError:
                continue

    total_bought = sum(bought_counts.values())
    note = ""
    if total_bought < need:
        note = f"古董币可用预算 {budget}（保留≥{cfg.coin_reserve}），少买 {need - total_bought} 件"
    return RestockResult(
        bought_counts=bought_counts,
        spent_coins=spent_here,
        total_bought=total_bought,
        note=note,
    )
