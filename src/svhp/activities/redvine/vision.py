"""「红藤秘弈」纯视觉识别层（严格基于 1920×1080 纯客户区参考画布）。

包含：
- 集中式 ROI 坐标表（方便实机校准微调）；
- 页面状态识别（table / shop / round_banner / stage_select / character_select / result_claim / unknown）；
- 底部 1~8 张纯白底手牌自动分割、HSV 四花色正交分类、左上角点数识别、选中上移态检测；
- 牌桌固定 HUD、商店 2×2 商品卡、选关票券余量 OCR 解析。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

from svhp.activities.redvine.rules import (
    SUITS,
    Card,
    HandCard,
    ShopOffer,
    TableState,
    classify_shop_offer_kind,
    parse_rank,
    rank_label,
)
from svhp.coords import NormBox, crop_roi
from svhp.vision import MatchResult, OcrBox, OcrEngine, find_text

logger = logging.getLogger("svhp.redvine.vision")

# ---------- 1920×1080 归一化 ROI 集中配置表（已按实机 1920×1080 客户区截图校准） ----------
REDVINE_ROIS: dict[str, NormBox] = {
    # 手牌区（实机底部 8 张紧挨白底竖牌未选中 y≈0.744~0.905，选中上移 ~67px 到 y≈0.682；避开上方亮起后延至 y=0.684 的「出牌」按钮）
    "hand_area": (0.22, 0.678, 0.78, 0.92),
    # 手牌下方正中张数提示（如 8/8）
    "hud_hand_count": (0.45, 0.905, 0.55, 0.965),
    # 牌桌左上角：退出、牌型表、倍速 1.0x、当前秘密线索余额
    "hud_top_left": (0.01, 0.01, 0.25, 0.10),
    "hud_clues": (0.16, 0.02, 0.25, 0.09),
    "hud_speed": (0.085, 0.025, 0.135, 0.085),
    # 左侧知情者槽位标题条（实机「知情者0/5」位于 x≈0.143~0.196, y≈0.116~0.147；裁掉下方无字插画提速 8 倍）
    "hud_informants": (0.11, 0.105, 0.22, 0.175),
    # 顶部中央：传闻 × 可信度
    "hud_top_center": (0.37, 0.08, 0.63, 0.17),
    # 顶部右侧：回合 X/8 / 我方 N / 对方 M（裁掉顶部多余留白）
    "hud_top_right": (0.77, 0.055, 0.985, 0.185),
    # 右侧火漆印章槽位标题条（实机「火漆印章0/2」位于 x≈0.806~0.871, y≈0.305~0.337；裁掉无字区域提速 8 倍）
    "hud_wax": (0.79, 0.295, 0.91, 0.365),
    # 中下操作区：弃牌(n) / 出牌(n)（实机位于 y≈0.622~0.660）
    "hud_actions": (0.29, 0.60, 0.71, 0.68),
    # 左下角：重置 / 点数排序切换（实机位于 x≈0.171, y≈0.735~0.846）
    "hud_hand_tools": (0.12, 0.70, 0.24, 0.88),
    # 右下角：剩余牌库 x/52（实机位于 x≈0.816~0.849, y≈0.930~0.957）
    "hud_deck_count": (0.78, 0.90, 0.92, 0.99),
    # 回合横幅（左侧「回合开始」约 x=0.19~0.28，右侧得分约 x=0.64~0.86）
    "banner_center": (0.08, 0.28, 0.92, 0.72),
    # 通关横幅底部双按钮（「结算」/「红藤尽头」）
    "banner_footer": (0.12, 0.78, 0.88, 0.96),
    # 底部「点击空白处继续」提示区（需局部裁剪以保证 OCR 高置信度）
    "blank_continue": (0.35, 0.84, 0.65, 0.98),
    # 牌桌点击火漆印章后弹出的说明与「使用 / 出售」区域
    "wax_popup": (0.62, 0.28, 0.90, 0.56),
    # 点击火漆「使用」后进入的专属选牌确认页（中央提示、抬高的手牌区、底部取消/确认）
    "wax_select_prompt": (0.28, 0.52, 0.72, 0.64),
    "wax_hand_area": (0.22, 0.62, 0.78, 0.89),
    "wax_select_footer": (0.26, 0.87, 0.74, 0.96),
    # 牌桌点击左侧知情者后弹出的说明与「出售」区域（下界 0.70 完整覆盖 02 阿芙第 6 槽弹窗）
    "informant_popup": (0.20, 0.14, 0.42, 0.70),
    # 商店内点击左侧知情者弹出的浮层（上界 0.236 避开「桌边服务」标题、右界 0.376 完整保留卡名与「出售」按钮）
    "shop_informant_popup": (0.212, 0.236, 0.376, 0.750),
    # 商店「桌边服务」标题、底部按钮、线索余额与左右槽位（已按实机商店截图精确校准）
    "shop_title": (0.20, 0.18, 0.36, 0.265),
    "shop_footer": (0.24, 0.85, 0.76, 0.95),
    "shop_clues": (0.02, 0.02, 0.28, 0.14),
    "shop_informants": (0.10, 0.18, 0.22, 0.26),
    "shop_wax": (0.78, 0.36, 0.92, 0.44),
    # 选关页（左侧难度 I~VIII、右上票券 292/300、右侧 5/次 与 开始竞秘；严禁点击右上角 '+' 号）
    "stage_header": (0.18, 0.03, 0.82, 0.18),
    "stage_difficulties": (0.02, 0.12, 0.16, 0.96),
    "stage_selected_diff": (0.74, 0.11, 0.86, 0.17),
    "stage_tickets": (0.62, 0.02, 0.98, 0.12),
    "stage_footer": (0.72, 0.68, 0.99, 0.97),
    # 角色选择页（右下「挑战 / 已通关 X/8」、左下「红藤漫游 / 秘密交易」、左上角当前编号 01~06 及右侧首张预告卡编号）
    "char_select_footer": (0.72, 0.68, 0.99, 0.97),
    "char_select_left": (0.03, 0.74, 0.18, 0.94),
    "char_select_num": (0.05, 0.25, 0.22, 0.40),
    "char_select_next_num": (0.58, 0.11, 0.66, 0.21),
    # 选关页左下角当前角色编号（如「01」「02」）
    "stage_char_num": (0.16, 0.68, 0.36, 0.84),
    # 整局结算页（右上角只读票券 296/300、底部消耗:5 / 退出 / 重新挑战 / 领取奖励；严禁点击 '+' 号）
    "result_tickets": (0.82, 0.02, 0.98, 0.12),
    "result_center": (0.22, 0.14, 0.78, 0.84),
    "result_footer": (0.18, 0.80, 0.88, 0.98),
    # 大世界入口导航常用文字区
    "activity_list": (0.10, 0.15, 0.90, 0.88),
    # 大地图右侧详情栏底端「快速移动」按钮专属区域
    "map_teleport": (0.68, 0.84, 0.99, 0.98),
    # 大世界传送落地后前方悬浮「红藤秘弈」路标检测区
    "world_beacon": (0.25, 0.14, 0.75, 0.56),
}

# 商店 2×2 四张商品卡 ROI（左上 / 右上 / 左下 / 右下，已按实机截图精准避开上方「桌边服务」标题）
SHOP_CARD_ROIS: tuple[NormBox, ...] = (
    (0.22, 0.255, 0.495, 0.465),
    (0.505, 0.255, 0.785, 0.465),
    (0.22, 0.465, 0.495, 0.675),
    (0.505, 0.465, 0.785, 0.675),
)

# 常用安全点击位置（归一化坐标）
SAFE_BLANK_BANNER_POINT: tuple[float, float] = (0.50, 0.80)
# 选关页右上角返回角色选择页箭头（远离右上角票券 '+' 号）
STAGE_BACK_POINT: tuple[float, float] = (0.964, 0.058)
# 牌桌右侧火漆印章常规 2 槽基准中心（1 张居中、2 张左右对称，请优先使用 compute_wax_slot_points()）
WAX_SLOT_POINTS: tuple[tuple[float, float], ...] = (
    (0.8085, 0.2625),
    (0.8680, 0.2625),
)


def compute_wax_slot_points(count: int) -> list[tuple[float, float]]:
    """按当前在场火漆印章数量 ``count`` 动态计算精确归一化点击中心（支持 1 张居中 / 2 张并排 / 3+ 张扩容）。

    实机 1920×1080 像素测量结论：
    - 1 张火漆（1/2）居中显示于 x=[1556, 1663], y=[212, 355]，正中心 (1609.5, 283.5) -> norm=(0.8383, 0.2625)；
    - 2 张火漆（2/2）以 0.8383 为中轴左右对称排布 -> (0.8085, 0.2625) 与 (0.8680, 0.2625)；
    - >=3 张火漆在右侧栏 [0.782, 0.895] 内等距居中分布。
    """
    n = max(0, int(count))
    if n == 0:
        return []
    cy = 283.5 / 1080.0
    cx = 1609.5 / 1920.0
    if n == 1:
        return [(round(cx, 4), round(cy, 4))]
    if n == 2:
        half_gap = 57.0 / 1920.0
        return [
            (round(cx - half_gap, 4), round(cy, 4)),
            (round(cx + half_gap, 4), round(cy, 4)),
        ]
    x_left, x_right = 0.782, 0.895
    step = (x_right - x_left) / float(n - 1)
    return [(round(x_left + i * step, 4), round(cy, 4)) for i in range(n)]
# 牌桌左侧知情者槽位常规 5 槽基准中心（自上而下）；>=6 槽时会压缩在固定容器内，请使用 compute_informant_slot_points()
INFORMANT_SLOT_POINTS: tuple[tuple[float, float], ...] = (
    (0.170, 0.1745),
    (0.170, 0.2324),
    (0.170, 0.2912),
    (0.170, 0.3500),
    (0.170, 0.4093),
)
# 商店左侧知情者槽位常规 5 槽基准中心（比牌桌整体下移 0.082）
SHOP_INFORMANT_SLOT_POINTS: tuple[tuple[float, float], ...] = (
    (0.170, 0.2565),
    (0.170, 0.3157),
    (0.170, 0.3745),
    (0.170, 0.4333),
    (0.170, 0.4921),
)


def compute_informant_slot_points(
    count: int,
    *,
    in_shop: bool = False,
) -> list[tuple[float, float]]:
    """按实际在场知情者数量 ``count`` 动态计算每张卡片的精确归一化点击/拖拽中心（支持 1..12 槽）。

    实机 1920×1080 像素测量结论：
    - 单张知情者邮票卡片恒定高 58px (0.0537)，水平中心 x = 0.170；
    - 牌桌容器总高度固定在 y ∈ [159, 486] (norm [0.1472, 0.4500])；商店容器整体下移 89px 至 [0.2296, 0.5324]；
    - 当 count <= 5 时按常规步长 63.5px (0.0588) 自上而下排布，不重叠；
    - 当 count >= 6（如 02 阿芙 6/6 或后续 7/8/10 槽扩容）时，游戏在固定容器内均匀叠瓦压缩，
      前 count-1 张取可见区垂直正中避免误点到下一张卡，最后一张取完整卡面正中。
    """
    n = max(0, int(count))
    if n == 0:
        return []
    cx = 0.170
    card_h = 58.0 / 1080.0
    step_normal = 63.5 / 1080.0
    y_top = (248.0 if in_shop else 159.0) / 1080.0
    y_bot = (575.0 if in_shop else 486.0) / 1080.0

    if n == 1:
        return [(cx, round(y_top + card_h * 0.5, 4))]

    if n <= 5:
        return [(cx, round(y_top + card_h * 0.5 + i * step_normal, 4)) for i in range(n)]

    # >=6 张：固定容器 [y_top, y_bot] 内均匀叠瓦压缩
    step = max(0.015, (y_bot - y_top - card_h) / float(n - 1))
    vis_h = min(card_h, step)
    pts: list[tuple[float, float]] = []
    for i in range(n):
        top_i = y_top + i * step
        cy = top_i + (card_h * 0.5 if i == n - 1 else vis_h * 0.5)
        pts.append((cx, round(cy, 4)))
    return pts
DIFFICULTY_ROMAN: tuple[str, ...] = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")

# 红藤秘弈各编号角色对应的关卡总数（01 号 8 关 I~VIII；02~06 号各 3 关 I~III）
CHARACTER_COUNT: int = 6
CHARACTER_MAX_DIFFICULTY: dict[int, int] = {
    1: 8,
    2: 3,
    3: 3,
    4: 3,
    5: 3,
    6: 3,
}


def max_difficulty_for_character(char_index: int) -> int:
    """返回指定角色编号的最大难度数（0=当前角色默认允许 1..8，1->8，2..6->3）。"""
    return CHARACTER_MAX_DIFFICULTY.get(int(char_index), 8)
# 选关页左侧 I~VIII 难度按钮实测归一化中心坐标（等间距竖排，规避 OCR 误识罗马数字 II/III/V/VIII）
STAGE_DIFFICULTY_POINTS: tuple[tuple[float, float], ...] = (
    (0.086, 0.166),  # I
    (0.086, 0.268),  # II
    (0.086, 0.370),  # III
    (0.086, 0.473),  # IV
    (0.086, 0.575),  # V
    (0.086, 0.677),  # VI
    (0.086, 0.780),  # VII
    (0.086, 0.882),  # VIII
)

# 四花色 HSV 色相范围（OpenCV H: 0..179, S: 0..255, V: 0..255）
SuitRange = tuple[int, int, int, int]  # (h_min, h_max, s_min, v_min)
SUIT_HSV_RANGES: dict[str, tuple[SuitRange, ...]] = {
    "star": ((95, 132, 60, 40),),                      # 深蓝八芒星
    "moon": ((16, 38, 60, 70),),                       # 金色双环弯月
    "feather": ((48, 94, 50, 45),),                    # 青绿孔雀羽
    "rose": ((0, 15, 60, 40), (160, 179, 60, 40)),     # 暗红玫瑰（色相跨越 0/180 边界）
}

RankMatcherFn = Callable[[np.ndarray], tuple[int | None, float]]


@dataclass(frozen=True)
class RedvinePageResult:
    """红藤秘弈页面识别结果。"""

    page: str  # table | shop | wax_select | round_banner | stage_select | character_select | result_claim | unknown
    reason: str
    buttons: dict[str, MatchResult] = field(default_factory=dict)
    action_lines: tuple[OcrBox, ...] = ()


def parse_first_int(text: str) -> int | None:
    """提取文本中第一个非负整数（兼容千分位逗号）。"""
    m = re.search(r"(\d[\d,]*)", str(text or ""))
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def parse_int_pair(text: str) -> tuple[int, int] | None:
    """提取文本中的 x/y 分数对（例如 '300/300'、'42/52'、'回合 3/8'）。"""
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(text or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def is_stone_marble_card(card_bgr: np.ndarray) -> bool:
    """判断单张卡片区域是否为无点数无花色的银灰大理石流纹增强牌（混沌印记/石刻牌）。

    实机实测特征与暗绿/暗褐高饱和牌桌背景（S_med≈193）和纯白常规牌（V>=210 占比高）完全正交：
    - 极低饱和度灰阶流纹（S 中位数 < 22，S < 35 像素占比 >= 85%）；
    - 中等亮度（V 均值 ∈ [60, 195]）且具有明显大理石纹理对比度（gray_std >= 14）；
    - 非纯白底常规牌（V >= 210 像素占比 < 35%）。
    """
    if card_bgr is None or card_bgr.size == 0:
        return False
    h, w = card_bgr.shape[:2]
    if h < 40 or w < 24:
        return False
    # 采样卡片内部主体区域，避开左右边缘与邻牌交界
    y0, y1 = int(round(h * 0.12)), int(round(h * 0.88))
    x0, x1 = int(round(w * 0.12)), int(round(w * 0.88))
    sub = card_bgr[max(0, y0) : max(y0 + 1, y1), max(0, x0) : max(x0 + 1, x1)]
    if sub.size == 0:
        return False
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    if float(np.median(sat)) >= 22.0:
        return False
    if float(np.mean(sat < 35)) < 0.85:
        return False
    mean_v = float(np.mean(val))
    if not (60.0 <= mean_v <= 195.0):
        return False
    if float(np.mean(val >= 210)) >= 0.35:
        return False
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray)) >= 14.0


def classify_suit_hsv(card_bgr: np.ndarray) -> tuple[str, float]:
    """在单张手牌中部图标区基于正交 HSV 色相判定四花色之一。

    返回 (suit, confidence)。若色彩像素过少，返回 ("star", 0.0) 作为占位并置低置信度。
    """
    if card_bgr is None or card_bgr.size == 0:
        return "star", 0.0
    h, w = card_bgr.shape[:2]
    # 聚焦中部花色徽记区域，避开左上角黑字点数与卡片白边（横向适当放宽以兼容 >=9 张叠瓦窄条）
    y0, y1 = int(round(h * 0.26)), int(round(h * 0.86))
    x0, x1 = int(round(w * 0.08)), int(round(w * 0.92))
    center = card_bgr[max(0, y0) : max(y0 + 1, y1), max(0, x0) : max(x0 + 1, x1)]
    if center.size == 0:
        return "star", 0.0

    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    counts: dict[str, int] = {}
    for suit in SUITS:
        mask = np.zeros(hue.shape, dtype=bool)
        for h_lo, h_hi, s_lo, v_lo in SUIT_HSV_RANGES[suit]:
            mask |= (hue >= h_lo) & (hue <= h_hi) & (sat >= s_lo) & (val >= v_lo)
        counts[suit] = int(np.count_nonzero(mask))

    total = sum(counts.values())
    if total < 12:
        return "star", 0.0
    best_suit = max(SUITS, key=lambda s: counts[s])
    conf = counts[best_suit] / float(total)
    return best_suit, round(float(conf), 3)


def crop_rank_patch(card_bgr: np.ndarray) -> np.ndarray:
    """精裁单张白底手牌左上角黑字点数区域并加白边留白。"""
    h, w = card_bgr.shape[:2]
    x0, x1 = max(0, int(round(w * 0.02))), max(2, int(round(w * 0.36)))
    y0, y1 = max(0, int(round(h * 0.02))), max(2, int(round(h * 0.25)))
    patch = np.ascontiguousarray(card_bgr[y0:y1, x0:x1])
    if patch.shape[0] < 48 or patch.shape[1] < 48:
        scale = max(2.0, 64.0 / max(1, min(patch.shape[0], patch.shape[1])))
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return patch


def _recognize_rank_rec_only(ocr: OcrEngine, corner_bgr: np.ndarray) -> tuple[int | None, float]:
    """对已裁好的单张牌角部黑字区域紧裁并跳过检测模型直接单字符识别（解决细竖钩 'J' 漏检且更快）。"""
    loader = getattr(ocr, "_load", None)
    if not callable(loader):
        return None, 0.0
    try:
        engine = loader()
    except Exception:
        return None, 0.0

    if corner_bgr is None or corner_bgr.size == 0:
        return None, 0.0

    # 仅保留左上/右下角中性黑字点数：将紧邻数字下方的彩色花色小图标（深蓝星/暗红玫瑰/青绿羽等）涂白，
    # 防止其与 Q/K/J 粘连导致单字符识别置信度暴跌或漏识；
    # 对开启了护眼暖屏/低亮度的画面使用相对牌底亮度的自适应墨迹阈值，避免暗白底被误判为整片黑墨。
    hsv = cv2.cvtColor(corner_bgr, cv2.COLOR_BGR2HSV)
    clean = corner_bgr.copy()
    bg_s_med = float(np.median(hsv[:, :, 1]))
    color_s_thresh = max(65, int(round(bg_s_med + 42)))
    color_icon = (hsv[:, :, 1] >= color_s_thresh) & (hsv[:, :, 2] < 220)
    clean[color_icon] = (248, 248, 248)

    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    bg_p85 = float(np.percentile(gray, 85))
    ink_thresh = 155 if bg_p85 >= 210.0 else max(95, min(155, int(round(bg_p85 * 0.75))))
    ink = gray < ink_thresh
    if not np.any(ink):
        return None, 0.0

    # 若数字正下方仍残留低饱和度深色小图标（距主字符有 >=2px 空白行），只保留最上方的主字符行
    row_has = np.any(ink, axis=1)
    first_y = int(np.argmax(row_has))
    end_y = first_y
    gap = 0
    for y in range(first_y, len(row_has)):
        if row_has[y]:
            end_y = y
            gap = 0
        else:
            gap += 1
            if gap >= 2 and (end_y - first_y) >= 10:
                break
    ys_top, xs_top = np.where(ink[first_y : end_y + 1, :])
    if xs_top.size > 0:
        tx0, tx1 = max(0, int(xs_top.min()) - 2), min(clean.shape[1], int(xs_top.max()) + 3)
        ty0, ty1 = max(0, first_y - 2), min(clean.shape[0], end_y + 3)
        tight = clean[ty0:ty1, tx0:tx1]
    else:
        return None, 0.0

    padded = cv2.copyMakeBorder(tight, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=(248, 248, 248))
    lock = getattr(ocr, "_lock", None)

    def _run_rec() -> Any:
        # RapidOCR.__call__ 会把传入的 use_det/use_cls/use_rec 写入实例属性，必须严格保存并在 finally 中恢复，
        # 否则同一 OcrEngine 后续所有常规 ocr.read() 都会跳过文字检测而“失明”！
        prev_det = getattr(engine, "use_det", True)
        prev_cls = getattr(engine, "use_cls", False)
        prev_rec = getattr(engine, "use_rec", True)
        try:
            return engine(padded, use_det=False, use_cls=False, use_rec=True)
        finally:
            updater = getattr(engine, "update_params", None)
            if callable(updater):
                try:
                    updater(use_det=prev_det, use_cls=prev_cls, use_rec=prev_rec)
                except Exception:
                    setattr(engine, "use_det", prev_det)
                    setattr(engine, "use_cls", prev_cls)
                    setattr(engine, "use_rec", prev_rec)
            else:
                setattr(engine, "use_det", prev_det)
                setattr(engine, "use_cls", prev_cls)
                setattr(engine, "use_rec", prev_rec)

    try:
        if lock is not None:
            with lock:
                raw = _run_rec()
        else:
            raw = _run_rec()
    except Exception:
        return None, 0.0

    out = raw[0] if isinstance(raw, tuple) else raw
    txts = getattr(out, "txts", None)
    scores = getattr(out, "scores", None)
    if not txts:
        return None, 0.0
    best_rank: int | None = None
    best_conf = 0.0
    for idx, txt in enumerate(txts):
        r = parse_rank(str(txt))
        sc = float(scores[idx]) if scores is not None and idx < len(scores) else 0.0
        if r is not None and sc >= best_conf:
            best_rank = r
            best_conf = sc
    return best_rank, best_conf


def _crop_top_left_corner(card_bgr: np.ndarray) -> np.ndarray:
    h, w = card_bgr.shape[:2]
    # 牌面未选中高 ~173px，选中弹起时会等比放大至 ~199px（高宽比 ~1.56）；
    # 必须按真实牌高 eff_h（最大 230px）推算放大后的完整宽与角标区，避免截断放大弹起牌的「10/J/8」角标！
    eff_h = min(h, 230)
    full_w = max(w, int(round(eff_h * 0.64)))
    x0 = max(0, int(round(w * 0.01)))
    x1 = min(w, max(2, int(round(full_w * 0.38))))
    y0 = max(0, int(round(eff_h * 0.01)))
    y1 = min(h, max(2, int(round(eff_h * 0.24))))
    return card_bgr[y0:y1, x0:x1]


def _crop_bottom_right_corner_upright(card_bgr: np.ndarray) -> np.ndarray:
    """裁剪单张牌右下角倒置点数并旋转 180° 扶正，作为左上角漏识时的兜底。"""
    h, w = card_bgr.shape[:2]
    eff_h = min(h, int(round(w * 1.62)))
    x0, x1 = max(0, int(round(w * 0.64))), max(2, int(round(w * 0.99)))
    y0, y1 = max(0, h - int(round(eff_h * 0.22))), h
    corner = card_bgr[y0:y1, x0:x1]
    if corner.size == 0:
        return corner
    return cv2.rotate(corner, cv2.ROTATE_180)


def recognize_rank(
    card_bgr: np.ndarray,
    *,
    ocr: OcrEngine | None = None,
    rank_matcher: RankMatcherFn | None = None,
) -> tuple[int | None, float]:
    """识别单张牌点数（优先 rank_matcher，其次左上角免检测精识；非叠瓦遮挡牌低置信时用右下角倒置角标交叉校验）。"""
    patch = crop_rank_patch(card_bgr)
    if rank_matcher is not None:
        return rank_matcher(patch)
    if ocr is None:
        return None, 0.0
    tl_rank, tl_conf = _recognize_rank_rec_only(ocr, _crop_top_left_corner(card_bgr))
    if tl_rank is not None and tl_conf >= 0.80:
        return tl_rank, tl_conf
    # 多牌叠瓦（>=9 张）或选中弹起放大（高 ~199px 而槽宽 111px）时，前 N-1 张右下角会被右侧相邻牌遮挡半边
    # （例如「10」的 1 被挡只剩 0 极易被右下角 OCR 错认成 Q！），仅对高宽比完整露出的牌启用右下角 180° 交叉校验
    ch, cw = card_bgr.shape[:2]
    eff_h = min(ch, 230)
    right_edge_exposed = cw >= int(round(eff_h * 0.60))
    br_rank: int | None = None
    br_conf = 0.0
    if right_edge_exposed:
        br_rank, br_conf = _recognize_rank_rec_only(ocr, _crop_bottom_right_corner_upright(card_bgr))
        if br_rank is not None and br_conf > tl_conf and br_conf >= 0.50:
            return br_rank, br_conf
    if tl_rank is not None and tl_conf >= 0.50:
        return tl_rank, tl_conf
    if tl_rank is not None and tl_conf >= br_conf and tl_conf >= 0.35:
        return tl_rank, tl_conf
    if br_rank is not None and br_conf >= 0.35:
        return br_rank, br_conf
    boxes = ocr.read(patch, use_cache=False)
    if not boxes:
        # 暗屏/低对比兜底：灰度对比度自适应拉伸 + 放大后重识一次，降低单张漏识率
        try:
            g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
            enh = cv2.cvtColor(clahe.apply(g), cv2.COLOR_GRAY2BGR)
            enh_big = cv2.resize(enh, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
            boxes = ocr.read(enh_big, use_cache=False)
        except Exception:
            boxes = []
    if not boxes:
        return None, 0.0
    best_rank: int | None = None
    best_conf = 0.0
    for box in boxes:
        r = parse_rank(box.text)
        if r is not None and box.confidence >= best_conf:
            best_rank = r
            best_conf = float(box.confidence)
    return best_rank, best_conf


def _estimate_shingled_count_from_ranks(
    hand_bgr: np.ndarray,
    closed: np.ndarray,
    sx0: int,
    sx1: int,
    nominal_w: float,
) -> int | None:
    """在手牌进入满宽叠瓦区但底部 N/M 漏识时，沿手牌顶缘黑字角标列投影估计真实张数（仅在等距规律显著时返回）。"""
    seg_w = sx1 - sx0
    if seg_w < nominal_w * 7.2:
        return None
    # 找到未选中牌的典型顶边（取该区间白牌顶部中位靠下位置，排除顶部薄噪点）
    sub_col = closed[:, sx0:sx1]
    row_ratio = np.mean(sub_col > 0, axis=1)
    ys = np.where(row_ratio >= 0.35)[0]
    if ys.size < 60:
        return None
    # 剥离顶部孤立薄条（如按钮残边）
    top_y = int(ys[0])
    for i in range(1, len(ys)):
        if int(ys[i]) - int(ys[i - 1]) >= 15 and (int(ys[i - 1]) - top_y) <= 26:
            top_y = int(ys[i])
            break
    y0 = max(0, top_y + 3)
    y1 = min(hand_bgr.shape[0], top_y + 36)
    if y1 - y0 < 16:
        return None
    strip = hand_bgr[y0:y1, sx0:sx1]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    ink = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] < 155)
    cols = np.where(np.any(ink, axis=0))[0]
    if cols.size < 20:
        return None

    # 将相邻黑字列聚为独立点数块（'10' 两字符间隔 <=5px，不同牌之间间距 >=26px）
    runs: list[tuple[int, int]] = []
    s = p = int(cols[0])
    for c in cols[1:]:
        ci = int(c)
        if ci - p > 7:
            if p - s >= 3:
                runs.append((s, p))
            s = ci
        p = ci
    if p - s >= 3:
        runs.append((s, p))

    n = len(runs)
    if n < 9 or n > 24:
        return None
    pitches = [runs[i + 1][0] - runs[i][0] for i in range(n - 1)]
    expected_pitch = (seg_w - nominal_w) / float(n - 1)
    if not (30.0 <= expected_pitch <= nominal_w * 1.05):
        return None
    median_p = float(sorted(pitches)[len(pitches) // 2])
    # 要求实测点数间距与叠瓦理论步长高度一致，防止特效/阴影伪造虚假锚点
    if abs(median_p - expected_pitch) > max(12.0, expected_pitch * 0.22):
        return None
    return n


def _split_shingled_span(sx0: int, sx1: int, count: int, nominal_w: float, min_slice_w: int) -> list[tuple[int, int]]:
    """按固定托盘叠瓦几何切分 N 张手牌：前 N-1 张等距露出 pitch，最后 1 张露出完整牌宽 nominal_w。"""
    seg_w = sx1 - sx0
    if count <= 1:
        return [(sx0, sx1)]
    pitch = (seg_w - nominal_w) / float(count - 1)
    if pitch >= nominal_w * 0.96:
        # 尚未明显重叠，直接均匀等分
        out: list[tuple[int, int]] = []
        for k in range(count):
            a = sx0 + int(round(seg_w * k / count))
            b = sx0 + int(round(seg_w * (k + 1) / count))
            if b - a >= min_slice_w:
                out.append((a, b))
        return out
    out = []
    for k in range(count - 1):
        a = sx0 + int(round(k * pitch))
        b = sx0 + int(round((k + 1) * pitch))
        if b - a >= min_slice_w:
            out.append((a, b))
    last_a = sx0 + int(round((count - 1) * pitch))
    if sx1 - last_a >= min_slice_w:
        out.append((last_a, sx1))
    return out


def _segment_white_cards_pass(
    hand_bgr: np.ndarray,
    hsv: np.ndarray,
    *,
    expected_count: int | None = None,
    s_max: int = 58,
    v_min: int = 200,
) -> list[tuple[int, int, int, int]]:
    """按指定白底饱和度/亮度阈值执行单轮手牌分割。"""
    rh, rw = hand_bgr.shape[:2]
    white_mask = ((hsv[:, :, 1] < s_max) & (hsv[:, :, 2] >= v_min)).astype(np.uint8) * 255

    # 闭运算填平牌面内部花色与黑字空洞
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 17))
    closed = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, k_close)

    # 水平投影检测卡片列区间
    col_ratio = np.mean(closed > 0, axis=0)
    active = col_ratio >= 0.30

    raw_spans: list[tuple[int, int]] = []
    start: int | None = None
    for x, flag in enumerate(active):
        if flag and start is None:
            start = x
        elif not flag and start is not None:
            if x - start >= max(36, int(rw * 0.032)):
                raw_spans.append((start, x))
            start = None
    if start is not None and len(active) - start >= max(36, int(rw * 0.032)):
        raw_spans.append((start, len(active)))

    # 实机 1920×1080 客户区单张白底手牌宽精确为 ~111px（在 hand_area 宽约 1075px 中占 ~0.103）
    nominal_w = max(85.0, rw * 0.103)

    # 牌面内部断层弥合 + 银灰大理石混沌牌桥接：
    # 1) 人头牌(K/Q/J)灰银人物剪影或印记底纹局部亮度略低于 V=200（约 150~198）时，会在单张牌内部撕出数像素至数十像素的细缝，
    #    导致整排手牌被劈成两段（绕过叠瓦切分并把左半张 K 切偏认错花色、触发狂点最左牌死循环）。
    #    这类牌面断层具备「高亮低饱和（mean_v>=110, mean_s<=75）」，与真实深暗/高饱和桌面间隙完全正交，可直接弥合；
    # 2) 若相邻两段白牌间空出 1~2 张牌宽且命中银灰大理石流纹无面牌（混沌印记），同样桥接为完整连续手牌区。
    stone_mask = ((hsv[:, :, 1] < 32) & (hsv[:, :, 2] >= 58) & (hsv[:, :, 2] <= 205)).astype(np.uint8) * 255
    stone_closed = cv2.morphologyEx(stone_mask, cv2.MORPH_CLOSE, k_close)
    if len(raw_spans) >= 2:
        merged_spans: list[tuple[int, int]] = [raw_spans[0]]
        for nxt_s, nxt_e in raw_spans[1:]:
            prev_s, prev_e = merged_spans[-1]
            gap_w = nxt_s - prev_e
            # 1~6px 的超细断层绝不可能是两张独立散牌的桌面间隙，100% 是牌面彩色图标/剪影暗纹切出的伪缝，直接弥合
            if 1 <= gap_w <= 6:
                merged_spans[-1] = (prev_s, nxt_e)
                continue
            if 7 <= gap_w <= int(nominal_w * 2.40):
                # 用相邻白牌纵轴范围采样缝隙（取左右两段各自垂直范围交/并，避开上方暗背景）
                ref_ys = np.where(np.mean(closed[:, prev_s:prev_e] > 0, axis=1) >= 0.30)[0]
                if ref_ys.size < 50:
                    ref_ys = np.where(np.mean(closed[:, nxt_s:nxt_e] > 0, axis=1) >= 0.30)[0]
                if ref_ys.size >= 50:
                    gy0, gy1 = int(ref_ys[0]), int(ref_ys[-1]) + 1
                    gap_patch = hand_bgr[gy0:gy1, prev_e:nxt_s]
                    if gap_patch.size > 0:
                        if gap_w <= int(nominal_w * 0.48):
                            gap_hsv = hsv[gy0:gy1, prev_e:nxt_s]
                            g_mean_v = float(np.mean(gap_hsv[:, :, 2]))
                            g_mean_s = float(np.mean(gap_hsv[:, :, 1]))
                            g_bright = float(np.mean(gap_hsv[:, :, 2] >= 110))
                            # <=14px 牌内细缝兼容暗红玫瑰/深蓝花瓣等高饱和图案竖条；较宽缝仍要求高亮低饱和
                            if (gap_w <= 14 and g_mean_v >= 75.0) or (
                                g_mean_v >= 110.0 and g_mean_s <= 75.0 and g_bright >= 0.55
                            ):
                                merged_spans[-1] = (prev_s, nxt_e)
                                continue
                        if int(nominal_w * 0.35) <= gap_w <= int(nominal_w * 2.40):
                            if is_stone_marble_card(gap_patch):
                                merged_spans[-1] = (prev_s, nxt_e)
                                continue
            merged_spans.append((nxt_s, nxt_e))
        raw_spans = merged_spans

    # 叠瓦总跨度兜底：若 expected_count >= 9 且整排手牌已铺满托盘（>=7.2 卡宽）、内部空白总宽很小（<0.45 卡宽），
    # 说明整排必为连续叠瓦手牌只是被特殊牌面暗纹撕成多段，强制合并为单段走精准叠瓦切分，杜绝下标错位！
    if len(raw_spans) >= 2 and expected_count is not None and 9 <= expected_count <= 24:
        total_span_w = raw_spans[-1][1] - raw_spans[0][0]
        sum_gap_w = sum(raw_spans[i + 1][0] - raw_spans[i][1] for i in range(len(raw_spans) - 1))
        if total_span_w >= nominal_w * 7.2 and sum_gap_w <= nominal_w * 0.45:
            raw_spans = [(raw_spans[0][0], raw_spans[-1][1])]

    # 若已知 expected_count 且银灰混沌牌位于最左或最右端，导致总宽少 1 张，向左右外沿各探查 1 卡宽补全
    if len(raw_spans) == 1 and expected_count is not None and 2 <= expected_count <= 24:
        sx0, sx1 = raw_spans[0]
        ref_ys = np.where(np.mean(closed[:, sx0:sx1] > 0, axis=1) >= 0.30)[0]
        if ref_ys.size >= 50:
            gy0, gy1 = int(ref_ys[0]), int(ref_ys[-1]) + 1
            est_cur = int(round((sx1 - sx0) / nominal_w))
            if est_cur < expected_count:
                probe_w = int(round(nominal_w))
                # 向左探查 1 张
                lx0 = max(0, sx0 - probe_w)
                if sx0 - lx0 >= int(nominal_w * 0.72) and is_stone_marble_card(hand_bgr[gy0:gy1, lx0:sx0]):
                    sx0 = lx0
                # 向右探查 1 张
                rx1 = min(rw, sx1 + probe_w)
                if rx1 - sx1 >= int(nominal_w * 0.72) and is_stone_marble_card(hand_bgr[gy0:gy1, sx1:rx1]):
                    sx1 = rx1
                raw_spans[0] = (sx0, sx1)

    max_single_w = nominal_w * 1.48
    min_slice_w = max(26, int(rw * 0.024))
    # 严格物理单卡宽校验 [0.89, 1.13]（约 99~125px）：防 3/8 误读与 7 张宽硬切 8 份
    min_card_w = nominal_w * 0.89
    max_card_w = nominal_w * 1.13
    spans: list[tuple[int, int]] = []

    if len(raw_spans) == 1 and expected_count is not None and 2 <= expected_count <= 24:
        sx0, sx1 = raw_spans[0]
        seg_w = sx1 - sx0
        if expected_count <= 8:
            per_card_w = seg_w / float(expected_count)
            if seg_w > max_single_w and min_card_w <= per_card_w <= max_card_w:
                for k in range(expected_count):
                    a = sx0 + int(round(seg_w * k / expected_count))
                    b = sx0 + int(round(seg_w * (k + 1) / expected_count))
                    if b - a >= min_slice_w:
                        spans.append((a, b))
        else:
            # 9~24 张叠瓦压缩模式：手牌需铺满托盘宽度（>=7.2 张牌宽）且叠瓦步长落在 [30px, 1.15*nominal_w]
            pitch = (seg_w - nominal_w) / float(expected_count - 1)
            if seg_w >= nominal_w * 7.2 and 30.0 <= pitch <= nominal_w * 1.15:
                spans.extend(_split_shingled_span(sx0, sx1, expected_count, nominal_w, min_slice_w))

    if not spans:
        for sx0, sx1 in raw_spans:
            seg_w = sx1 - sx0
            if seg_w <= max_single_w:
                spans.append((sx0, sx1))
                continue
            # 无可靠 expected_count 时：若铺满托盘，先尝试纯视觉点数锚点检测是否处于 >=9 张叠瓦
            vis_n = _estimate_shingled_count_from_ranks(hand_bgr, closed, sx0, sx1, nominal_w)
            if vis_n is not None:
                spans.extend(_split_shingled_span(sx0, sx1, vis_n, nominal_w, min_slice_w))
                continue
            est_n = max(2, min(24, int(round(seg_w / nominal_w))))
            for k in range(est_n):
                a = sx0 + int(round(seg_w * k / est_n))
                b = sx0 + int(round(seg_w * (k + 1) / est_n))
                if b - a >= min_slice_w:
                    spans.append((a, b))

    def _card_vertical_span(row_flags: np.ndarray) -> tuple[int, int] | None:
        """提取单张牌的完整纵轴区间，剔除顶部「出牌」按钮亮边产生的孤立薄白条（<=26px 且下方有 >=15px 暗背景断层），
        同时完整合并牌面中央大花色图标两侧的上下白底，绝不把牌体腰斩。
        """
        ys = np.where(row_flags)[0]
        if ys.size == 0:
            return None
        # 将连续像素行聚成段（容许 <=3px 噪点缝）
        runs: list[tuple[int, int]] = []
        cur_s = int(ys[0])
        prev = int(ys[0])
        for y in ys[1:]:
            yi = int(y)
            if yi - prev > 3:
                runs.append((cur_s, prev + 1))
                cur_s = yi
            prev = yi
        runs.append((cur_s, prev + 1))

        # 剥离顶部紧贴 ROI 上缘的孤立薄亮条（如上方亮起「出牌」按钮底部白边）
        while len(runs) >= 2:
            r0_s, r0_e = runs[0]
            r1_s, _ = runs[1]
            if (r0_e - r0_s) <= 26 and (r1_s - r0_e) >= 15:
                runs.pop(0)
            else:
                break
        return runs[0][0], runs[-1][1]

    # 在每个列区间内收紧上下边界：仅采样卡片中央区域并剔除顶部按钮残边，
    # 彻底隔绝紧邻弹出牌的左右白边沾染以及上方「出牌」按钮亮起后的底部白边污染；
    # 在 >=9 张叠瓦模式下（非首张），进一步避开左侧弹出牌向右伸入的重叠带，杜绝左牌弹起串扰右牌误判弹起。
    min_h = max(60, int(rh * 0.28))
    rects: list[tuple[int, int, int, int]] = []
    shingled_mode = len(spans) >= 9
    for idx, (sx0, sx1) in enumerate(spans[:24]):
        seg_w = sx1 - sx0
        pad = min(int(round(seg_w * 0.22)), 20)
        left_pad = pad
        right_pad = pad
        if shingled_mode and idx > 0 and seg_w < nominal_w * 0.94:
            overlap = max(0, int(round(nominal_w - seg_w)))
            # 10 张叠瓦时左侧弹出牌右缘+投影可伸入右侧槽位 overlap+12px，仅采样右半纯净区彻底杜绝传染误判
            left_pad = max(pad, min(int(round(seg_w * 0.56)), overlap + 12))
            right_pad = min(pad, max(4, int(round(seg_w * 0.10))))
        ix0 = sx0 + left_pad if (sx1 - right_pad) - (sx0 + left_pad) >= 12 else sx0
        ix1 = sx1 - right_pad if (sx1 - right_pad) - (sx0 + left_pad) >= 12 else sx1
        sub = closed[:, ix0:ix1]
        run = _card_vertical_span(np.mean(sub > 0, axis=1) >= 0.35)
        if run is None or (run[1] - run[0]) < min_h:
            # 叠瓦模式下回退依然严禁包含左侧重叠带 sx0:ix0，避免左牌弹起白边把右牌顶边拉高造成假弹起
            fb_x0 = ix0 if (shingled_mode and idx > 0 and seg_w < nominal_w * 0.94) else sx0
            run = _card_vertical_span(np.mean(closed[:, fb_x0:sx1] > 0, axis=1) >= 0.22)
            if run is None or (run[1] - run[0]) < min_h:
                # 回退到银灰大理石流纹牌掩码（精准定位混沌牌上下边与选中弹起态）
                s_run = _card_vertical_span(np.mean(stone_closed[:, ix0:ix1] > 0, axis=1) >= 0.45)
                if s_run is None or (s_run[1] - s_run[0]) < min_h:
                    continue
                if not is_stone_marble_card(hand_bgr[s_run[0] : s_run[1], sx0:sx1]):
                    continue
                run = s_run
        sy0, sy1 = run
        # 用未经 MORPH_CLOSE 竖向闭运算膨胀的原始 white_mask 收紧顶边与底边，
        # 彻底剥离弹起牌紧贴 hand_area 上缘时闭运算混入的 ~5px 暗背景黑条（防左上角点数漏识）
        raw_sub = white_mask[sy0:sy1, ix0:ix1]
        if raw_sub.size > 0:
            raw_ys = np.where(np.mean(raw_sub > 0, axis=1) >= 0.35)[0]
            if raw_ys.size >= min_h:
                t_sy0 = sy0 + int(raw_ys[0])
                t_sy1 = sy0 + int(raw_ys[-1]) + 1
                if t_sy1 - t_sy0 >= min_h:
                    sy0, sy1 = t_sy0, t_sy1
        rects.append((sx0, sy0, sx1, sy1))
    rects.sort(key=lambda r: r[0])
    return rects


def _segment_white_cards(
    hand_bgr: np.ndarray,
    *,
    expected_count: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """在手牌区 ROI 中基于白底低饱和度特征分割出任意张数（1~24 张）竖牌的局部矩形。

    支持两段式自适应亮度/色温兜底：
    - 第 1 档使用高精度默认阈值（S<58, V>=200），对标准画面零退化；
    - 若因低亮度、HDR、夜间护眼暖屏或强化牌导致识别张数不足，自动依据画面亮部高分位下调 V 阈值、
      放宽 S 阈值重试，彻底解决普通玩家环境下“一直显示手牌不完整”的问题。
    """
    if hand_bgr is None or hand_bgr.size == 0:
        return []
    hsv = cv2.cvtColor(hand_bgr, cv2.COLOR_BGR2HSV)
    primary = _segment_white_cards_pass(hand_bgr, hsv, expected_count=expected_count, s_max=58, v_min=200)

    # 判断第 1 档是否已经完整覆盖预期手牌数
    need_fallback = (
        (expected_count is not None and expected_count >= 1 and len(primary) < expected_count)
        or (expected_count is None and len(primary) < 5)
    )
    if not need_fallback:
        return primary

    p92_v = float(np.percentile(hsv[:, :, 2], 92))
    # 画面整体很暗（例如过场黑屏）时不强行放大噪声
    if p92_v < 115.0:
        return primary

    candidates: list[list[tuple[int, int, int, int]]] = [primary]
    for s_lim, v_lim in (
        (88, max(145, min(192, int(round(p92_v - 34))))),
        (115, max(122, min(176, int(round(p92_v - 50))))),
    ):
        alt = _segment_white_cards_pass(hand_bgr, hsv, expected_count=expected_count, s_max=s_lim, v_min=v_lim)
        if alt:
            candidates.append(alt)
            if expected_count is not None and len(alt) == expected_count:
                return alt

    def _score(rects: list[tuple[int, int, int, int]]) -> tuple[int, int]:
        n = len(rects)
        if expected_count is not None and expected_count > 0:
            # 精确命中 expected_count 最高分；其次接近且不超切，再次看张数
            exact = 1 if n == expected_count else 0
            dist = -abs(n - expected_count)
            return (exact, dist)
        return (0, n)

    return max(candidates, key=_score)


def parse_hand_count(image: np.ndarray, ocr: OcrEngine | None) -> int | None:
    """读取手牌下方正中的当前手牌数（例如 '8/8' -> 8、'9/9' -> 9，通用兼容 1~24 张上限）。"""
    if ocr is None:
        return None
    try:
        boxes = ocr.read(image, roi=REDVINE_ROIS["hud_hand_count"], use_cache=False)
    except Exception:
        return None
    pair = parse_int_pair(_join_ocr(boxes))
    if pair is not None and 1 <= pair[0] <= 24 and pair[1] >= pair[0]:
        return pair[0]
    return None


def _unselected_baseline_top(rects: Sequence[tuple[int, int, int, int]]) -> float:
    """估算未选中牌的顶边基线 y0。

    单次最多同时选中 5 张牌（8 张牌时中位数会落进选中牌高度导致全部误判为未选中），
    因此使用靠下的高分位（>=7 张时取倒数第 2 大抗单噪点，否则取最大 y0）作为未选中基线。
    """
    top_ys = sorted(r[1] for r in rects)
    if len(top_ys) >= 7:
        return float(top_ys[-2])
    return float(top_ys[-1])


def _unselected_baseline_bottom(rects: Sequence[tuple[int, int, int, int]]) -> float:
    """估算未选中牌的底边基线 y1（与顶边基线对称，用于识别顶边被高亮污染拉长的假弹起）。"""
    bot_ys = sorted(r[3] for r in rects)
    if len(bot_ys) >= 7:
        return float(bot_ys[-2])
    return float(bot_ys[-1])


def _normalize_card_rect_and_selection(
    rect: tuple[int, int, int, int],
    baseline_top: float,
    baseline_bottom: float,
    median_h: float,
    shift_thresh: float,
    *,
    crop_h: int | None = None,
) -> tuple[tuple[int, int, int, int], bool]:
    """区分真实弹起（顶边与底边同步上移、牌高稳定）与上方亮边污染导致的假弹起（顶边拉高、底边不动、牌高异常拉长）。

    注意：当未选中基线底边已紧贴 ROI 下缘（如火漆选牌区 `wax_hand_area` 下缘截断了未选中牌底部）时，
    真实弹起的牌因完整露出底部会显得比被截断的未选中牌更高，此时禁止触发假弹起过滤，避免误杀真选中的牌。
    """
    lx0, ly0, lx1, ly1 = rect
    top_up = baseline_top - float(ly0)
    bot_up = baseline_bottom - float(ly1)
    h_extra = float(ly1 - ly0) - median_h
    card_w = max(1.0, float(lx1 - lx0))
    clip_margin = max(6.0, median_h * 0.035)
    bottom_clipped = crop_h is not None and baseline_bottom >= float(crop_h - clip_margin)
    # 任意 16:9 分辨率（720p/1080p/2K/4K）下，只要未选中牌保持完整牌高比例（非火漆区被截断的矮牌），
    # 即使底边紧贴 hand_area 下缘，只要底边几乎未动 (bot_up <= 2.5% 牌高) 且顶边被亮边拉高，仍判为假弹起
    is_full_height_card = (
        crop_h is None
        or median_h >= float(crop_h) * 0.62
        or (median_h / card_w) >= 1.48
    )
    strict_full_height_fake = (
        bottom_clipped
        and is_full_height_card
        and top_up >= shift_thresh
        and bot_up <= max(4.0, median_h * 0.025)
        and h_extra >= shift_thresh * 0.65
    )
    if (
        (not bottom_clipped or strict_full_height_fake)
        and top_up >= shift_thresh
        and bot_up < shift_thresh * 0.45
        and h_extra >= shift_thresh * 0.65
    ):
        adj_ly0 = max(ly0, min(int(round(baseline_top)), int(round(ly1 - median_h))))
        if ly1 - adj_ly0 >= int(round(median_h * 0.72)):
            return (lx0, adj_ly0, lx1, ly1), False
    # 亚阈值顶边污染（如槽位 4/5 上方亮边将顶边拉高 6~27px 但底边不动）：
    # 若不截回未选中基线，左上角点数裁片会下移不足而拦腰切掉 9/8 下半截，极易被误识为 0/O->Q
    if (
        not bottom_clipped
        and 6.0 <= top_up < shift_thresh
        and bot_up < max(6.0, top_up * 0.45)
        and h_extra >= max(6.0, top_up * 0.65)
    ):
        adj_ly0 = max(ly0, min(int(round(baseline_top)), int(round(ly1 - median_h))))
        if ly1 - adj_ly0 >= int(round(median_h * 0.72)):
            return (lx0, adj_ly0, lx1, ly1), False
    return rect, top_up >= shift_thresh


def _suppress_partial_glow_selections(
    norm_rects: list[tuple[int, int, int, int]],
    selected_flags: list[bool],
    baseline_top: float,
    baseline_bottom: float,
    unselected_h: float,
) -> None:
    """同帧相对弹起高度校验：存在真实高弹起牌（中心上移 >=40px）时，抑制半截亮边/悬停导致的浅上移误检。"""
    base_cy = (baseline_top + baseline_bottom) * 0.5
    sel_cy_ups = [
        base_cy - (r[1] + r[3]) * 0.5
        for r, sel in zip(norm_rects, selected_flags)
        if sel
    ]
    if not sel_cy_ups:
        return
    max_cy_up = max(sel_cy_ups)
    if max_cy_up < max(24.0, unselected_h * 0.23):
        return
    max_fake_bot_up = max(10.0, unselected_h * 0.095)
    for i, (r, sel) in enumerate(zip(norm_rects, selected_flags)):
        if not sel:
            continue
        lx0, ly0, lx1, ly1 = r
        cy_up = base_cy - (ly0 + ly1) * 0.5
        bot_up = baseline_bottom - float(ly1)
        if cy_up <= max_cy_up * 0.58 and bot_up < max_fake_bot_up:
            adj_ly0 = max(ly0, min(int(round(baseline_top)), int(round(ly1 - unselected_h))))
            if ly1 - adj_ly0 >= int(round(unselected_h * 0.72)):
                norm_rects[i] = (lx0, adj_ly0, lx1, ly1)
            selected_flags[i] = False


def _longest_non_increasing_indices(ranks: Sequence[int]) -> set[int]:
    """返回序列的最长非递增子序列（LNIS）下标集合，用于定位降序手牌中的少量 OCR 离群点。"""
    n = len(ranks)
    if n == 0:
        return set()
    dp = [1] * n
    prev = [-1] * n
    best_i = 0
    for i in range(n):
        for j in range(i):
            if ranks[j] >= ranks[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
                prev[i] = j
        if dp[i] > dp[best_i]:
            best_i = i
    keep: set[int] = set()
    cur = best_i
    while cur != -1:
        keep.add(cur)
        cur = prev[cur]
    return keep


def _crop_top_left_corner_shifted(card_bgr: np.ndarray) -> np.ndarray:
    """下移补偿的左上角点数裁片，防止顶边残留亮边导致 9/8/10 下半截被截断。"""
    h, w = card_bgr.shape[:2]
    eff_h = min(h, 230)
    full_w = max(w, int(round(eff_h * 0.64)))
    x0 = max(0, int(round(w * 0.01)))
    x1 = min(w, max(2, int(round(full_w * 0.40))))
    y0 = max(0, int(round(eff_h * 0.04)))
    y1 = min(h, max(2, int(round(eff_h * 0.28))))
    return card_bgr[y0:y1, x0:x1]


def _repair_out_of_order_ranks(
    cards: list[HandCard],
    card_imgs: Sequence[np.ndarray],
    ocr: OcrEngine,
) -> list[HandCard]:
    """对默认降序排列手牌中极少数（1~2 张）异常乱序点数执行多视角复核与合法区间修正。"""
    if len(cards) < 4 or len(card_imgs) != len(cards):
        return cards
    non_stone = [i for i, c in enumerate(cards) if c.card.enhancement != "stone"]
    if len(non_stone) < 4:
        return cards
    ranks = [int(cards[i].card.rank) for i in non_stone]
    keep_pos = _longest_non_increasing_indices(ranks)
    outliers_pos = [p for p in range(len(non_stone)) if p not in keep_pos]
    # 仅在 1~2 张离群时触发，避免误伤玩家手动按花色排序的手牌
    if not (1 <= len(outliers_pos) <= 2):
        return cards

    keep_sorted = sorted(keep_pos)
    out = list(cards)
    for pos in outliers_pos:
        card_idx = non_stone[pos]
        hc = out[card_idx]
        card_img = card_imgs[card_idx]
        left_anchors = [p for p in keep_sorted if p < pos]
        right_anchors = [p for p in keep_sorted if p > pos]
        high_bound = ranks[left_anchors[-1]] if left_anchors else 14
        low_bound = ranks[right_anchors[0]] if right_anchors else 2
        if low_bound > high_bound:
            continue

        candidates: list[tuple[int, float]] = []
        if card_img is not None and card_img.size > 0:
            ch, cw = card_img.shape[:2]
            eff_h = min(ch, 230)
            if cw >= int(round(eff_h * 0.60)):
                br_rank, br_conf = _recognize_rank_rec_only(ocr, _crop_bottom_right_corner_upright(card_img))
                if br_rank is not None and low_bound <= br_rank <= high_bound:
                    candidates.append((br_rank, br_conf))
            sh_rank, sh_conf = _recognize_rank_rec_only(ocr, _crop_top_left_corner_shifted(card_img))
            if sh_rank is not None and low_bound <= sh_rank <= high_bound:
                candidates.append((sh_rank, sh_conf))
            patch = crop_rank_patch(card_img)
            boxes = ocr.read(patch, use_cache=False) or []
            for box in boxes:
                pr = parse_rank(box.text)
                if pr is not None and low_bound <= pr <= high_bound:
                    candidates.append((pr, float(box.confidence)))

        new_rank: int | None = None
        new_conf: float = hc.confidence
        best_cands = [c for c in candidates if c[1] >= 0.35]
        if best_cands:
            best_rank, best_conf = max(best_cands, key=lambda x: x[1])
            new_rank = best_rank
            new_conf = round(float(min(max(best_conf, 0.35), 1.0)), 3)
        elif low_bound == high_bound:
            new_rank = low_bound

        if new_rank is not None and new_rank != hc.card.rank:
            logger.info(
                "[红藤] 手牌点数顺序校验修正槽位%d：%s -> %s（区间[%s,%s]）",
                hc.slot_index + 1,
                rank_label(hc.card.rank),
                rank_label(new_rank),
                rank_label(low_bound),
                rank_label(high_bound),
            )
            out[card_idx] = replace(
                hc,
                card=replace(hc.card, rank=new_rank),
                confidence=new_conf,
            )
    return out


def detect_hand_cards(
    image: np.ndarray,
    *,
    ocr: OcrEngine | None = None,
    rank_matcher: RankMatcherFn | None = None,
    roi: NormBox | None = None,
    fallback_rank: int | None = None,
    expected_count: int | None = None,
) -> list[HandCard]:
    """分割并识别底部手牌区 1~8 张牌的花色、点数与选中上移态。"""
    area = roi or REDVINE_ROIS["hand_area"]
    crop, (ox, oy) = crop_roi(image, area)
    cnt = expected_count if expected_count is not None else (parse_hand_count(image, ocr) if ocr is not None else None)
    rects = _segment_white_cards(crop, expected_count=cnt)
    if not rects:
        return []

    # 选中态检测：对比全体卡片顶边 y0 与未选中基线（实机弹出上移约 65px，阈值 ~28px 抗边缘噪声且防误重置）
    heights = sorted(r[3] - r[1] for r in rects)
    baseline_top = _unselected_baseline_top(rects)
    baseline_bottom = _unselected_baseline_bottom(rects)
    median_h = float(heights[len(heights) // 2])
    unselected_h = max(60.0, min(median_h, baseline_bottom - baseline_top))
    shift_thresh = max(26.0, unselected_h * 0.16)

    crop_h = int(crop.shape[0])
    norm_rects: list[tuple[int, int, int, int]] = []
    selected_flags: list[bool] = []
    for rect in rects:
        adj_rect, selected = _normalize_card_rect_and_selection(
            rect, baseline_top, baseline_bottom, unselected_h, shift_thresh, crop_h=crop_h
        )
        norm_rects.append(adj_rect)
        selected_flags.append(selected)
    _suppress_partial_glow_selections(norm_rects, selected_flags, baseline_top, baseline_bottom, unselected_h)

    cards: list[HandCard] = []
    card_imgs: list[np.ndarray] = []
    for idx, ((lx0, ly0, lx1, ly1), selected) in enumerate(zip(norm_rects, selected_flags)):
        card_img = crop[ly0:ly1, lx0:lx1]
        gx0, gy0, gx1, gy1 = ox + lx0, oy + ly0, ox + lx1, oy + ly1
        center = ((gx0 + gx1) // 2, (gy0 + gy1) // 2)
        # 银灰大理石流纹无面牌（混沌印记/石刻牌）：无点数花色但随任意牌型打出必计分 +50 传闻
        if is_stone_marble_card(card_img):
            cards.append(
                HandCard(
                    card=Card(rank=2, suit="star", enhancement="stone", bonus_chips=50),
                    slot_index=idx,
                    rect=(gx0, gy0, gx1, gy1),
                    center=center,
                    selected=selected,
                    confidence=0.95,
                )
            )
            card_imgs.append(card_img)
            continue
        suit, suit_conf = classify_suit_hsv(card_img)
        rank, rank_conf = recognize_rank(card_img, ocr=ocr, rank_matcher=rank_matcher)
        if rank is None:
            if fallback_rank is None:
                # 无法确认点数时不强行伪造假牌，避免误出牌
                continue
            rank = fallback_rank
            rank_conf = 0.0
        conf = round(float(min(suit_conf, rank_conf if rank_conf > 0 else suit_conf)), 3)
        cards.append(
            HandCard(
                card=Card(rank=rank, suit=suit),
                slot_index=idx,
                rect=(gx0, gy0, gx1, gy1),
                center=center,
                selected=selected,
                confidence=conf,
            )
        )
        card_imgs.append(card_img)
    if ocr is not None and rank_matcher is None and len(cards) >= 4:
        cards = _repair_out_of_order_ranks(cards, card_imgs, ocr)
    return cards


def detect_card_slots(
    image: np.ndarray,
    *,
    roi: NormBox | None = None,
    expected_count: int | None = None,
) -> list[tuple[tuple[int, int, int, int], str, float, bool]]:
    """轻量纯像素扫描（零 OCR）：返回 [(全局矩形, 花色, 置信度, 是否选中), ...]。

    适合快速单元测试与花色/选中态实时预检。
    """
    area = roi or REDVINE_ROIS["hand_area"]
    crop, (ox, oy) = crop_roi(image, area)
    rects = _segment_white_cards(crop, expected_count=expected_count)
    if not rects:
        return []
    heights = sorted(r[3] - r[1] for r in rects)
    baseline_top = _unselected_baseline_top(rects)
    baseline_bottom = _unselected_baseline_bottom(rects)
    median_h = float(heights[len(heights) // 2])
    unselected_h = max(60.0, min(median_h, baseline_bottom - baseline_top))
    shift_thresh = max(26.0, unselected_h * 0.16)

    crop_h = int(crop.shape[0])
    norm_rects: list[tuple[int, int, int, int]] = []
    selected_flags: list[bool] = []
    for rect in rects:
        adj_rect, selected = _normalize_card_rect_and_selection(
            rect, baseline_top, baseline_bottom, unselected_h, shift_thresh, crop_h=crop_h
        )
        norm_rects.append(adj_rect)
        selected_flags.append(selected)
    _suppress_partial_glow_selections(norm_rects, selected_flags, baseline_top, baseline_bottom, unselected_h)

    out: list[tuple[tuple[int, int, int, int], str, float, bool]] = []
    for (lx0, ly0, lx1, ly1), selected in zip(norm_rects, selected_flags):
        card_img = crop[ly0:ly1, lx0:lx1]
        if is_stone_marble_card(card_img):
            suit, conf = "stone", 0.95
        else:
            suit, conf = classify_suit_hsv(card_img)
        out.append(((ox + lx0, oy + ly0, ox + lx1, oy + ly1), suit, conf, selected))
    return out


def _join_ocr(lines: Sequence[OcrBox]) -> str:
    return " ".join(b.text.strip() for b in lines if b.text and b.text.strip())


def _is_short_action_button(hit: MatchResult | None) -> bool:
    """校验命中的「出牌/弃牌」为牌桌短按钮文本（如 '出牌(3)' / '弃牌(2)'），排除商店长句描述误触发。"""
    if hit is None:
        return False
    norm = re.sub(r"[\s()（）\[\]【】]+", "", str(hit.label or ""))
    return bool(re.fullmatch(r"(?:出牌|弃牌)\d{0,2}", norm))


def detect_redvine_page(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    include_tools: bool = True,
    include_speed: bool = True,
    fresh_actions: bool = False,
) -> RedvinePageResult:
    """识别当前画面所属「红藤秘弈」页面阶段及关键按钮位置（热路径优先牌桌，避免每帧白扫底部大区域）。"""
    buttons: dict[str, MatchResult] = {}

    # 1) 商店「桌边服务」标题（小 ROI ~60ms，优先于牌桌与横幅，防商品描述含「出牌/弃牌/回合开始时…」误触发）
    shop_title = ocr.read(image, roi=REDVINE_ROIS["shop_title"])
    hit_shop = find_text(shop_title, ["桌边服务", "商店"], min_confidence=0.65)
    if hit_shop is not None:
        shop_footer = ocr.read(image, roi=REDVINE_ROIS["shop_footer"])
        hit_next = find_text(shop_footer, ["下一回合", "继续"], min_confidence=0.65)
        hit_reroll = find_text(shop_footer, ["更换", "刷新"], min_confidence=0.65)
        if hit_next is not None:
            buttons["next_round"] = hit_next
        if hit_reroll is not None:
            buttons["reroll"] = hit_reroll
        return RedvinePageResult("shop", "已识别回合间商店（桌边服务）", buttons)

    # 2) 牌桌桌面（高频热路径：优先检测并跳过超宽的 result_footer / shop_footer，单帧立省 >1.3s）
    act_lines = ocr.read(
        image,
        roi=REDVINE_ROIS["hud_actions"],
        use_cache=False if fresh_actions else None,
    )
    hit_play = find_text(act_lines, ["出牌"], min_confidence=0.60)
    hit_discard = find_text(act_lines, ["弃牌"], min_confidence=0.60)
    if _is_short_action_button(hit_play) or _is_short_action_button(hit_discard):
        if _is_short_action_button(hit_play) and hit_play is not None:
            buttons["play"] = hit_play
        if _is_short_action_button(hit_discard) and hit_discard is not None:
            buttons["discard"] = hit_discard
        if include_tools:
            tool_lines = ocr.read(image, roi=REDVINE_ROIS["hud_hand_tools"])
            hit_reset = find_text(tool_lines, ["重置"], min_confidence=0.60)
            hit_sort = find_text(tool_lines, ["点数", "花色"], min_confidence=0.60)
            if hit_reset is not None:
                buttons["reset"] = hit_reset
            if hit_sort is not None:
                buttons["sort"] = hit_sort
        if include_speed:
            tl_lines = ocr.read(image, roi=REDVINE_ROIS["hud_speed"])
            speed_targets = [
                b.text.strip()
                for b in tl_lines
                if b.text and re.search(r"\d+(?:\.\d+)?\s*[xX×]", b.text)
            ]
            hit_speed = find_text(tl_lines, speed_targets, min_confidence=0.55) if speed_targets else None
            if hit_speed is not None:
                buttons["speed"] = hit_speed
        return RedvinePageResult("table", "已识别红藤秘弈牌桌", buttons, action_lines=tuple(act_lines))

    # 3) 整局结算页（领取奖励 / 跳过 / 重新挑战 / 退出）
    res_lines = ocr.read(image, roi=REDVINE_ROIS["result_footer"])
    hit_claim = find_text(res_lines, ["领取奖励", "领取"], min_confidence=0.65)
    hit_skip = find_text(res_lines, ["跳过"], min_confidence=0.65)
    hit_retry = find_text(res_lines, ["重新挑战", "再次挑战", "再来一局"], min_confidence=0.65)
    hit_exit = find_text(res_lines, ["退出", "返回"], min_confidence=0.65)
    if (
        hit_claim is not None
        or (hit_skip is not None and hit_retry is not None)
        or (hit_retry is not None and hit_exit is not None)
    ):
        if hit_claim is not None:
            buttons["claim"] = hit_claim
        if hit_skip is not None:
            buttons["skip"] = hit_skip
        if hit_retry is not None:
            buttons["retry"] = hit_retry
        if hit_exit is not None:
            buttons["exit"] = hit_exit
        return RedvinePageResult("result_claim", "已识别整局结算页", buttons)

    # 4) 商店底部兜底（防止偶发漏识标题「桌边服务」时仍能按「下一回合 + 更换」识别）
    shop_footer = ocr.read(image, roi=REDVINE_ROIS["shop_footer"])
    hit_next = find_text(shop_footer, ["下一回合", "继续"], min_confidence=0.65)
    hit_reroll = find_text(shop_footer, ["更换", "刷新"], min_confidence=0.65)
    if hit_next is not None and hit_reroll is not None:
        buttons["next_round"] = hit_next
        buttons["reroll"] = hit_reroll
        return RedvinePageResult("shop", "已识别回合间商店（桌边服务）", buttons)

    # 5) 火漆印章专属选牌确认页（手牌下方同时出现「取消」与「确认」）
    wax_footer = ocr.read(image, roi=REDVINE_ROIS["wax_select_footer"])
    hit_wax_cancel = find_text(wax_footer, ["取消"], min_confidence=0.65, exact=True)
    hit_wax_confirm = find_text(wax_footer, ["确认"], min_confidence=0.65, exact=True)
    if hit_wax_cancel is not None and hit_wax_confirm is not None:
        buttons["cancel"] = hit_wax_cancel
        buttons["confirm"] = hit_wax_confirm
        # 火漆选牌页左侧「重置」位置比普通牌桌略高（y≈0.69），放宽检测区避免漏识
        wax_tools = ocr.read(image, roi=(0.12, 0.65, 0.24, 0.84))
        hit_reset = find_text(wax_tools, ["重置"], min_confidence=0.60)
        if hit_reset is not None:
            buttons["reset"] = hit_reset
        return RedvinePageResult("wax_select", "已识别火漆印章选牌确认页", buttons)

    # 6) 回合结算/开始横幅或「点击空白处继续」过场遮罩（精确匹配「回合开始」，避免长句词条误触发）
    banner_lines = ocr.read(image, roi=REDVINE_ROIS["banner_center"])
    hit_win = find_text(banner_lines, ["竞秘成功", "回合成功", "挑战成功"], min_confidence=0.65)
    hit_start_b = find_text(banner_lines, ["回合开始"], min_confidence=0.65, exact=True)
    if hit_win is not None or hit_start_b is not None:
        if hit_win is not None:
            # 常规最后一回合通关后底部会出现「结算」与「红藤尽头」（无尽模式）双按钮
            bf_lines = ocr.read(image, roi=REDVINE_ROIS["banner_footer"])
            hit_settle = find_text(bf_lines, ["结算"], min_confidence=0.70, exact=True)
            hit_endless = find_text(bf_lines, ["红藤尽头"], min_confidence=0.70)
            if hit_settle is not None:
                buttons["settle"] = hit_settle
            if hit_endless is not None:
                buttons["endless"] = hit_endless
            if hit_settle is not None:
                return RedvinePageResult("round_banner", "检测到通关结算选择（跳过红藤尽头）", buttons)
        label = hit_win.label if hit_win is not None else hit_start_b.label  # type: ignore[union-attr]
        return RedvinePageResult("round_banner", f"检测到横幅「{label}」", buttons)

    blank_lines = ocr.read(image, roi=REDVINE_ROIS["blank_continue"])
    hit_continue = find_text(
        blank_lines,
        ["点击空白处继续", "点击空白继续", "点击任意处继续", "点击空白处"],
        min_confidence=0.70,
    )
    if hit_continue is not None:
        buttons["continue"] = hit_continue
        return RedvinePageResult("round_banner", f"检测到「{hit_continue.label}」", buttons)

    # 7) 关卡选择页（开新局「开始竞秘」或中途重连续局「继续游戏 / 结算」）
    stage_footer = ocr.read(image, roi=REDVINE_ROIS["stage_footer"])
    hit_resume = find_text(stage_footer, ["继续游戏"], min_confidence=0.65)
    if hit_resume is not None:
        buttons["resume"] = hit_resume
        hit_stage_settle = find_text(stage_footer, ["结算"], min_confidence=0.65, exact=True)
        if hit_stage_settle is not None:
            buttons["settle"] = hit_stage_settle
        return RedvinePageResult("stage_select", "已识别关卡选择页（存在中途进度，可继续游戏）", buttons)

    hit_start = find_text(stage_footer, ["开始竞秘", "开始挑战", "开始"], min_confidence=0.65)
    if hit_start is not None:
        buttons["start"] = hit_start
        return RedvinePageResult("stage_select", "已识别关卡难度选择页", buttons)

    # 8) 角色选择页（已解锁：右下精确匹配「挑战」；未解锁：左下命中「红藤漫游」或「秘密交易」）
    hit_challenge = find_text(stage_footer, ["挑战"], min_confidence=0.65, exact=True)
    if hit_challenge is not None:
        buttons["challenge"] = hit_challenge
        return RedvinePageResult("character_select", "已识别角色选择页", buttons)

    char_left = ocr.read(image, roi=REDVINE_ROIS["char_select_left"])
    if find_text(char_left, ["秘密交易", "红藤漫游"], min_confidence=0.70) is not None:
        return RedvinePageResult("character_select", "已识别角色选择页（当前角色未解锁）", buttons)

    return RedvinePageResult("unknown", "未识别到红藤秘弈相关界面", buttons)


def parse_table_hud(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    base_state: TableState | None = None,
    action_lines: Sequence[OcrBox] | None = None,
    read_speed: bool = True,
) -> TableState:
    """从牌桌固定 HUD ROI 解析我方分、对方目标分、回合、出牌/弃牌、线索、牌库与槽位数（支持复用已读按钮行零重复 OCR）。"""
    st = base_state if base_state is not None else TableState()

    # 右上：我方 N / 回合 X/8 / 对方 M（关闭缓存，避免大 ROI 中分数小字变动 <1.5% 命中旧帧缓存）
    tr_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["hud_top_right"], use_cache=False))
    m_me = re.search(r"(?:我方|当前)[:：\s]*(\d[\d,]*)", tr_text)
    if m_me:
        st.my_score = int(m_me.group(1).replace(",", ""))
    m_op = re.search(r"(?:对方|目标|对手)[:：\s]*(\d[\d,]*)", tr_text)
    if m_op:
        st.target_score = int(m_op.group(1).replace(",", ""))
    m_rd = re.search(r"回合[:：\s]*(\d+)\s*/\s*(\d+)", tr_text)
    if m_rd:
        st.round_index = int(m_rd.group(1))
        st.total_rounds = int(m_rd.group(2))

    # 中下：弃牌(n) / 出牌(n)（优先直接复用 detect_redvine_page 已读结果，省掉整次 300ms+ OCR）
    act_boxes = action_lines if action_lines is not None else ocr.read(image, roi=REDVINE_ROIS["hud_actions"], use_cache=False)
    act_text = _join_ocr(act_boxes)
    m_play = re.search(r"出牌\s*[（(]?\s*(\d+)\s*[）)]?", act_text)
    if m_play:
        st.plays_left = int(m_play.group(1))
    m_disc = re.search(r"弃牌\s*[（(]?\s*(\d+)\s*[）)]?", act_text)
    if m_disc:
        st.discards_left = int(m_disc.group(1))

    # 左上：秘密线索余额（关闭缓存：单数字变化占比 <1% 极易误命中旧帧缓存）
    clue_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["hud_clues"], use_cache=False))
    m_clue = re.search(r"(?:秘密线索|线索)?[:：\s]*(\d+)", clue_text)
    if m_clue:
        st.clues = int(m_clue.group(1))

    if read_speed:
        speed_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["hud_speed"]))
        m_spd = re.search(r"(\d+(?:\.\d+)?)\s*[xX×]", speed_text)
        if m_spd:
            st.speed = float(m_spd.group(1))

    # 右下：剩余牌库 x/52（关闭缓存防单数字变化命中旧帧）
    deck_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["hud_deck_count"], use_cache=False))
    pair = parse_int_pair(deck_text)
    if pair is not None:
        st.deck_remaining = pair[0]

    # 左侧：知情者 x/5 或 x/6（必须关闭缓存！2/6 -> 3/6 仅改变 1 个数字 <0.7% 像素，开缓存会永远锁死在旧数字！）
    inf_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["hud_informants"], use_cache=False))
    m_inf = re.search(r"知情者[^\d]{0,4}(\d+)\s*/\s*(\d+)", inf_text)
    if m_inf:
        st.informants_used = int(m_inf.group(1))
        st.informants_cap = int(m_inf.group(2))

    # 右侧：火漆印章 x/2（必须关闭缓存，防止 0/2 -> 1/2 命中旧帧导致不点新火漆）
    wax_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["hud_wax"], use_cache=False))
    m_wax = re.search(r"(?:火漆|印章)[^\d]{0,4}(\d+)\s*/\s*(\d+)", wax_text)
    if m_wax:
        st.wax_used = int(m_wax.group(1))
        st.wax_cap = int(m_wax.group(2))

    return st


def _parse_shop_clues_from_boxes(boxes: Sequence[OcrBox], img_w: int) -> int | None:
    """从商店左上角 ROI 精准解析秘密线索余额，剔除倍速按钮（如 '2.0x' / '1.0×'）防止把 2.0x 误读为 2 线索。"""
    if not boxes:
        return None
    speed_re = re.compile(r"\d+(?:\.\d+)?\s*[xX×]")
    explicit_candidates: list[int] = []
    right_candidates: list[int] = []
    fallback_candidates: list[int] = []
    x_thresh = img_w * 0.145
    for b in boxes:
        raw = str(b.text or "").strip()
        if not raw:
            continue
        cleaned = speed_re.sub(" ", raw).strip()
        if not cleaned:
            continue
        m_exp = re.search(r"(?:秘密线索|线索)[:：\s]*(\d+)", cleaned)
        if m_exp:
            explicit_candidates.append(int(m_exp.group(1)))
            continue
        val = parse_first_int(cleaned)
        if val is None:
            continue
        if b.center[0] >= x_thresh:
            right_candidates.append(val)
        else:
            fallback_candidates.append(val)
    if explicit_candidates:
        return explicit_candidates[0]
    if right_candidates:
        return right_candidates[0]
    if fallback_candidates:
        return fallback_candidates[0]
    return None


def parse_shop_offers(image: np.ndarray, ocr: OcrEngine) -> tuple[list[ShopOffer], int | None]:
    """解析商店「桌边服务」2×2 四张商品卡名称、完整描述、价格与当前线索余额。"""
    h, w = image.shape[:2]
    # 商店内刷新/买卡后余额与卡面即时变化，一律关闭帧差缓存防止读到旧价格/旧余额；同时过滤左上角 '2.0x' 倍速误读
    clue_boxes = ocr.read(image, roi=REDVINE_ROIS["shop_clues"], use_cache=False)
    clues = _parse_shop_clues_from_boxes(clue_boxes, w)
    # 兜底：余额跌入个位数（如 4/5/6）时 RapidOCR 偶发漏检单数字，放大右半段线索区 2x 补读一次
    if clues is None:
        rx0, ry0, rx1, ry1 = REDVINE_ROIS["shop_clues"]
        sub_roi = (rx0 + (rx1 - rx0) * 0.42, ry0, rx1, ry1)
        sub_crop, _ = crop_roi(image, sub_roi)
        if sub_crop.size > 0:
            up = cv2.resize(sub_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            try:
                up_boxes = ocr.read(up, use_cache=False)
                clues = _parse_shop_clues_from_boxes(up_boxes, 0)
            except Exception:
                clues = None

    offers: list[ShopOffer] = []
    for idx, roi in enumerate(SHOP_CARD_ROIS):
        lines = ocr.read(image, roi=roi, use_cache=False)
        if not lines:
            continue
        card_rect = (
            int(round(roi[0] * w)),
            int(round(roi[1] * h)),
            int(round(roi[2] * w)),
            int(round(roi[3] * h)),
        )
        texts = [
            b.text.strip()
            for b in lines
            if b.text and b.text.strip() and b.text.strip() not in ("桌边服务", "商店", "更换", "刷新", "下一回合")
        ]
        if not texts:
            continue

        joined = " ".join(texts)
        sold_out = any(tok in joined for tok in ("已售罄", "已购买", "售罄", "暂无道具", "暂无商品", "暂无"))

        card_h = max(1, card_rect[3] - card_rect[1])
        bottom_band_y = card_rect[3] - card_h * 0.36
        bottom_lines = [b for b in lines if b.center[1] >= bottom_band_y]

        # 优先在卡片底部按钮区匹配「购买」；绝不把上方效果正文里的「免费刷新」误当成底部购买按钮！
        buy_hit = find_text(bottom_lines, ["购买"], min_confidence=0.55) or find_text(lines, ["购买"], min_confidence=0.55)
        free_candidates = [
            b
            for b in bottom_lines
            if "免费" in str(b.text or "")
            and not any(bad in str(b.text or "") for bad in ("刷新", "更换", "次数", "商店", "每回合", "获得"))
        ]
        free_btn_hit = find_text(free_candidates, ["免费"], min_confidence=0.55) if free_candidates else None
        if buy_hit is None and free_btn_hit is not None:
            buy_hit = free_btn_hit
        buy_center = (
            buy_hit.center
            if buy_hit is not None
            else ((card_rect[0] + card_rect[2]) // 2, int(round(card_rect[3] - card_h * 0.14)))
        )

        # 提取价格（严格限定在「购买」按钮同行或卡片最底 36% 价格条带，绝不从上方描述正文错抓，也绝不把漏识价格误标为 0/免费！）
        price: int | None = None
        if buy_hit is not None:
            p_hit = parse_first_int(buy_hit.label)
            if p_hit is not None and 1 <= p_hit <= 99:
                price = p_hit
        if price is None:
            bottom_floor_y = card_rect[3] - card_h * 0.34
            for b in reversed(lines):
                by = b.center[1]
                near_buy_row = (buy_hit is not None and abs(by - buy_hit.center[1]) <= 32) or (by >= bottom_floor_y)
                if not near_buy_row:
                    continue
                txt_b = str(b.text or "").strip()
                # 排除含「可信度 / 传闻 / 倍率 / x / ×」的说明行
                if any(tok in txt_b for tok in ("可信", "传闻", "倍率", "×", "x", "X", "+")):
                    continue
                p = parse_first_int(txt_b)
                if p is not None and 1 <= p <= 99:
                    price = p
                    break
        if price is None and free_btn_hit is not None:
            price = 0

        name = texts[0]
        desc_parts = [t for t in texts[1:] if "购买" not in t and "售罄" not in t]
        desc = " ".join(desc_parts)
        kind = classify_shop_offer_kind(name, desc)
        # 仅当底部按钮确实识别为「免费」时才允许 price==0；OCR 漏识价格数字时按品类赋予保守估价，
        # 彻底根治角色 02 低线索下把买不起的商品误标成「免费白拿」导致狂点购买却入不了槽的 Bug！
        if price is None:
            price = {"informant": 6, "drink": 4, "wax": 3}.get(kind, 5)
        offers.append(
            ShopOffer(
                slot_index=idx,
                name=name,
                text=desc,
                price=int(price),
                kind=kind,
                buy_center=buy_center,
                card_rect=card_rect,
                sold_out=sold_out,
            )
        )
    return offers, clues


def parse_shop_slots(image: np.ndarray, ocr: OcrEngine) -> tuple[int, int, int, int] | None:
    """读取商店页左右两侧实时显示的知情者与火漆印章槽位占用 (inf_used, inf_cap, wax_used, wax_cap)。"""
    inf_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["shop_informants"], use_cache=False))
    wax_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["shop_wax"], use_cache=False))
    m_inf = re.search(r"知情者[^\d]{0,4}(\d+)\s*/\s*(\d+)", inf_text)
    m_wax = re.search(r"(?:火漆|印章)[^\d]{0,4}(\d+)\s*/\s*(\d+)", wax_text)
    if not m_inf and not m_wax:
        return None
    inf_u = int(m_inf.group(1)) if m_inf else 0
    inf_c = int(m_inf.group(2)) if m_inf else 5
    wax_u = int(m_wax.group(1)) if m_wax else 0
    wax_c = int(m_wax.group(2)) if m_wax else 2
    return inf_u, inf_c, wax_u, wax_c


def parse_stage_tickets(image: np.ndarray, ocr: OcrEngine) -> tuple[int | None, int | None, int | None]:
    """解析选关页票券余额 (当前, 上限, 单次消耗)，严格只读且避开右上角 '+' 号。"""
    ticket_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["stage_tickets"]))
    footer_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["stage_footer"]))
    pair = parse_int_pair(ticket_text)
    cur = pair[0] if pair is not None else None
    cap = pair[1] if pair is not None else None
    m_cost = re.search(r"(\d+)\s*/\s*次", footer_text + " " + ticket_text)
    cost = int(m_cost.group(1)) if m_cost else None
    return cur, cap, cost


def parse_stage_selected_difficulty(image: np.ndarray, ocr: OcrEngine) -> int | None:
    """解析选关页右侧详情栏当前选中的难度等级（例如 '难度V' / '难度Ⅳ' -> 5 / 4）。"""
    text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["stage_selected_diff"]))
    if not text:
        return None
    # 兼容 Unicode 罗马数字与 ASCII 罗马数字（长词优先，避免 VIII 被 I/V 提前截断）
    unicode_map = {
        "Ⅷ": "VIII", "Ⅶ": "VII", "Ⅵ": "VI", "Ⅴ": "V",
        "Ⅳ": "IV", "Ⅲ": "III", "Ⅱ": "II", "Ⅰ": "I",
    }
    norm = text.upper()
    for uni, asc in unicode_map.items():
        norm = norm.replace(uni, asc)
    m = re.search(r"难度\s*(VIII|VII|VI|IV|V|III|II|I|[1-8])", norm)
    if not m:
        return None
    tok = m.group(1)
    if tok.isdigit():
        return int(tok)
    if tok in DIFFICULTY_ROMAN:
        return DIFFICULTY_ROMAN.index(tok) + 1
    return None


def parse_result_tickets(image: np.ndarray, ocr: OcrEngine) -> tuple[int | None, int | None]:
    """解析整局结算页中的剩余票券/空闲行程与单次消耗（严禁把中间宝箱进度 1/1 误当票券）。"""
    # 1) 优先从右上角只读票券栏读取（实机如 '296/300'，绝不点击旁边的 '+' 号）
    top_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["result_tickets"]))
    top_pair = parse_int_pair(top_text)
    cur: int | None = top_pair[0] if (top_pair is not None and top_pair[1] >= 10) else None

    # 2) 兼容回退：仅当中心文本含明确票券余量分母（如 2/300，分母>=10）时采用，避免把宝箱 '1/1' 误认成票券
    center_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["result_center"]))
    if cur is None:
        for m in re.finditer(r"(\d+)\s*/\s*(\d+)", center_text):
            num, den = int(m.group(1)), int(m.group(2))
            if den >= 10:
                cur = num
                break

    # 3) 单次消耗：实机位于「领取奖励」上方（result_footer 中的 '消耗：5'），也兼容中心文案
    footer_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["result_footer"]))
    m_cost = re.search(r"(\d+)\s*/\s*次|消耗[^\d]{0,4}(\d+)", footer_text + " " + center_text)
    cost: int | None = None
    if m_cost:
        cost = int(m_cost.group(1) or m_cost.group(2))
    return cur, cost


def parse_char_progress(image: np.ndarray, ocr: OcrEngine) -> tuple[int, int] | None:
    """解析角色选择页右下角通关进度（例如 '已通关6/8' -> (6, 8)、'已通关0/3' -> (0, 3)）。"""
    text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["char_select_footer"]))
    m = re.search(r"已通关\s*(\d+)\s*/\s*(\d+)", text)
    if m:
        return int(m.group(1)), int(m.group(2))
    pair = parse_int_pair(text)
    if pair is not None and 0 <= pair[0] <= pair[1] <= 12 and pair[1] >= 3:
        return pair
    return None


def parse_char_index(image: np.ndarray, ocr: OcrEngine) -> int | None:
    """解析角色选择页当前选中的角色编号 (1..6)：
    优先读左侧大号编号 (01~06)；若被立绘亮色背景遮挡，回退读右侧首张预告卡编号减 1（循环 1..6）。
    """
    def _extract(text: str) -> int | None:
        norm = re.sub(r"[OQoD](?=[1-6]\b)", "0", str(text or ""))
        m = re.search(r"0([1-6])", norm)
        return int(m.group(1)) if m else None

    left_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["char_select_num"], use_cache=False))
    left_id = _extract(left_text)
    if left_id is not None:
        return left_id
    nxt_text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["char_select_next_num"], use_cache=False))
    nxt_id = _extract(nxt_text)
    if nxt_id is not None:
        return CHARACTER_COUNT if nxt_id == 1 else nxt_id - 1
    return None


def parse_stage_char_index(image: np.ndarray, ocr: OcrEngine) -> int | None:
    """解析选关页左下角当前角色编号 (1..6)，用于动态决定该角色总关数（01=8 关，02~06=3 关）。"""
    text = _join_ocr(ocr.read(image, roi=REDVINE_ROIS["stage_char_num"]))
    m = re.search(r"0([1-6])", text)
    if m:
        return int(m.group(1))
    return None


def is_result_victory(image: np.ndarray, ocr: OcrEngine) -> bool:
    """判定整局结算页是通关胜利还是失败（默认未检出失败字样即视为通关）。"""
    center_lines = ocr.read(image, roi=REDVINE_ROIS["result_center"])
    if find_text(center_lines, ["竞秘失败", "挑战失败", "失败"], min_confidence=0.60) is not None:
        return False
    return True


def parse_wax_popup(image: np.ndarray, ocr: OcrEngine) -> tuple[str, str, MatchResult | None, MatchResult | None]:
    """解析牌桌点击火漆印章后弹出的浮层：(名称, 说明全文, 使用按钮, 出售按钮)。"""
    lines = ocr.read(image, roi=REDVINE_ROIS["wax_popup"], use_cache=False)
    if not lines:
        return "", "", None, None
    use_btn = find_text(lines, ["使用"], min_confidence=0.65, exact=True)
    sell_btn = find_text(lines, ["出售"], min_confidence=0.65)
    desc_texts = [
        b.text.strip()
        for b in lines
        if b.text
        and b.text.strip()
        and b.text.strip() not in ("使用", "出售")
        and "出售" not in b.text
        and not re.fullmatch(r"\d+", b.text.strip())
    ]
    if not desc_texts:
        return "", "", use_btn, sell_btn
    name = desc_texts[0]
    desc = " ".join(desc_texts[1:]) if len(desc_texts) > 1 else name
    return name, desc, use_btn, sell_btn


def parse_informant_popup(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    in_shop: bool = False,
    slot_y: float | None = None,
) -> tuple[str, str, str, MatchResult | None]:
    """解析点击左侧知情者后弹出的浮层：(名称, 稀有度, 说明全文, 出售按钮)。"""
    lines: list[OcrBox] = []
    if in_shop and slot_y is not None:
        # 精确贴合当前槽位高度（实测「出售」中心 y == slot_y）：上界收紧至 slot_y-0.025 且 >=0.236，
        # 彻底避开上方「桌边服务」标题与上一行商品卡文字；右界 0.376 完整保留 4 字卡名与「出售」按钮
        dyn_roi: NormBox = (
            0.212,
            round(max(0.236, float(slot_y) - 0.025), 4),
            0.376,
            round(min(0.760, float(slot_y) + 0.225), 4),
        )
        lines = ocr.read(image, roi=dyn_roi, use_cache=False)
    if not lines:
        roi_key = "shop_informant_popup" if in_shop else "informant_popup"
        lines = ocr.read(image, roi=REDVINE_ROIS[roi_key], use_cache=False)
    if not lines:
        return "", "", "", None

    sell_btn = find_text(lines, ["出售"], min_confidence=0.65)
    _shop_bg_exact = frozenset({"桌边服务", "卓边服务", "商店", "下一回合", "更换", "刷新", "购买", "免费", "已售罄", "暂无道具", "暂无商品"})

    body: list[str] = []
    for b in lines:
        txt = str(b.text or "").strip()
        if not txt or "出售" in txt:
            continue
        if re.fullmatch(r"\d+", txt) or re.fullmatch(r"[A-Za-z0-9\s]{4,}", txt):
            continue
        if in_shop:
            compact = re.sub(r"\s+", "", txt)
            if compact in _shop_bg_exact:
                continue
        body.append(txt)

    if not body:
        # 若商店内确实识别到了「出售」按钮，绝不因背景词过滤而把真实出售按钮丢弃
        return "", "", "", sell_btn

    name = body[0]
    rarity = ""
    desc_parts: list[str] = []
    for t in body[1:]:
        if t in ("普通", "罕见", "稀有", "至高", "史诗", "传说"):
            rarity = t
        else:
            m_rar = re.match(r"^(普通|罕见|稀有|至高|史诗|传说)[·•\s:：]+(.+)$", t)
            if m_rar:
                if not rarity:
                    rarity = m_rar.group(1)
                desc_parts.append(m_rar.group(2).strip())
            else:
                desc_parts.append(t)
    desc = " ".join(desc_parts)

    if in_shop:
        clean_nm = re.sub(r"\s+", "", name)
        full_txt = f"{clean_nm}{desc}"
        bg_noise = (
            clean_nm in _shop_bg_exact
            or clean_nm.startswith(("(", "（", "[", "【"))
            or any(clean_nm.endswith(sfx) for sfx in ("拉格", "汽水", "啤酒", "鸡尾酒", "红酒"))
        )
        if bg_noise:
            # 若存在「出售」按钮，仍保留按钮但清空污染名称，绝不误判为无出售按钮导致槽位永远卖不掉
            return ("", "", desc, sell_btn) if sell_btn is not None else ("", "", "", None)
        has_fate = ("宿命" in full_txt) or ("无法卖出" in full_txt)
        has_effect_kw = any(
            kw in full_txt
            for kw in ("+", "＋", "×", "x", "X", "传闻", "可信", "倍率", "触发", "计分", "回合", "出牌", "弃牌", "线索", "点数", "花色")
        )
        if sell_btn is None and not has_fate and not has_effect_kw:
            return "", "", "", None
    return name, rarity, desc, sell_btn
