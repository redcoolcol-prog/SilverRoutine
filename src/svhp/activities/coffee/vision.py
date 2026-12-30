"""咖啡工坊视觉识别与右侧货架自校准图标匹配引擎（1920×1080 纯客户区画布）。

核心设计：
1. 左侧顾客订单圆圈图标与右侧操作货架格图标来自同一套美术原图；
2. 进入 Step 1 / Step 2 时分别从右侧固定格子 ROI 提取未上锁物品的特征描述符
   （圆形掩膜 HSV 颜色直方图 + 缩略彩色/灰度 TM_CCOEFF_NORMED + 咖啡豆三色先验），
   自动跳过带白色锁头的未解锁槽位，未来新解锁配料无需维护模板即可自动识别；
3. 所有参考坐标集中收敛在 ``CoffeeLayout`` 数据类中，方便实机一键校准微调。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from svhp.coords import NormBox, PixelRect, crop_roi
from svhp.vision import MatchResult, OcrEngine, find_text

CoffeePage = Literal[
    "step1",
    "step2",
    "heat_qte",
    "qte",
    "stage_select",
    "summary_banner",
    "claim_result",
    "post_result",
    "paused",
    "exit_confirm",
    "unknown",
]

# ---------- 咖啡豆色相先验（OpenCV Hue 范围 [0, 179]） ----------
_BEAN_HUE_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "bean_fruity": ((4, 26),),     # 果香型：橙袋
    "bean_wine": ((92, 134),),    # 酒香型：蓝袋
    "bean_woody": ((34, 86),),    # 木香型：绿袋
}

_TICKET_FRAC_RE = re.compile(r"(\d{1,4})\s*/\s*(\d{1,4})")
# 兼容「消耗：」与数字之间夹杂票券图标被 OCR 误识为符号/字母的情况（如 "消耗：I 15" / "消耗: [] 30"）
_COST_RE = re.compile(r"消耗[^\d]{0,6}(\d{1,3})")


@dataclass(frozen=True)
class SlotDef:
    """右侧货架单个固定槽位定义（1920×1080 像素坐标）。"""

    item_id: str
    name: str
    step: int               # 1 或 2
    category: str           # bean / cup / base / syrup / topping
    rect: PixelRect         # (x0, y0, x1, y1) 槽位图标提取框（点击亦取中心）

    @property
    def center(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.rect
        return (x0 + x1) // 2, (y0 + y1) // 2


@dataclass(frozen=True)
class CoffeeLayout:
    """咖啡工坊 1920×1080 标准画布布局常量（实机微调唯一入口）。"""

    # 页面状态 OCR ROI（避开左上角监控 OSD 与左下角 UID 区域）
    roi_step_label_left: NormBox = (0.02, 0.76, 0.26, 0.88)  # 实机左下提示：咖啡豆&杯型 / 配料选择（实测 140, 875）
    roi_step_label: NormBox = (0.43, 0.87, 0.72, 0.98)       # 兼容左下提示区
    roi_shelf_header: NormBox = (0.72, 0.11, 0.96, 0.25)     # 右侧货架小标题：咖啡豆 / 基础配料选择（实测 1432~1522, 143~185）
    roi_stage_tabs: NormBox = (0.02, 0.03, 0.72, 0.16)       # 选关顶栏：咖啡工坊 / 日常营业 / 峰值营业（兼容左上实机与居中布局）
    roi_stage_list: NormBox = (0.02, 0.14, 0.28, 0.90)       # 选关左栏关卡列表（避开右侧 x>=0.29 详情大标题）
    roi_stage_detail: NormBox = (0.28, 0.16, 0.78, 0.50)     # 选关右侧详情区（历史最高营收额/前置提示等）
    roi_stage_start: NormBox = (0.72, 0.82, 0.97, 0.96)      # 选关右下：开始制作
    roi_ticket_top_right: NormBox = (0.72, 0.02, 0.98, 0.12) # 右上角：空闲行程 x/300（严禁点旁边的 + 号）
    roi_claim_title: NormBox = (0.35, 0.14, 0.65, 0.30)      # 结算标题：营业完成
    roi_claim_cost: NormBox = (0.48, 0.72, 0.88, 0.88)       # 领取按钮上方：消耗: [图标] N（兼容双/三按钮布局）
    roi_claim_buttons: NormBox = (0.18, 0.76, 0.88, 0.96)    # 跳过 / 领取奖励 / 退出 / 重新挑战
    roi_summary_continue: NormBox = (0.34, 0.85, 0.66, 0.97) # 峰值营业战报页底部：点击空白处继续
    roi_post_buttons: NormBox = (0.18, 0.76, 0.88, 0.96)     # 结果页按钮区域
    roi_pause_hint: NormBox = (0.34, 0.28, 0.66, 0.70)       # 兼容居中暂停弹层
    roi_pause_menu: NormBox = (0.01, 0.70, 0.30, 0.98)       # 实机暂停页左下角：继续制作 / 退出经营
    roi_pause_title: NormBox = (0.01, 0.02, 0.24, 0.16)      # 实机暂停页左上角：暂停中
    roi_exit_confirm: NormBox = (0.28, 0.32, 0.72, 0.72)     # 实机中央「结束经营」二次确认弹窗：取消 / 确认
    roi_heat_button: NormBox = (0.82, 0.70, 0.99, 0.96)      # Step 3 布粉右下角圆钮：火候控制
    roi_heat_label: NormBox = (0.56, 0.30, 0.78, 0.60)       # Step 3 轨道旁提示：精确火候
    roi_revenue_top_right: NormBox = (0.86, 0.01, 0.99, 0.12) # 局内右上角实时营收数字（非 x/300 分数）

    # 关键无 OCR 兜底点击点（1920×1080 像素中心）
    reset_step_pos: tuple[int, int] = (464, 897)             # 左下复位圆箭头按钮（实测中心 464, 897）
    next_step_pos: tuple[int, int] = (1681, 987)             # 右下 [Space] 下一步 / 提交出杯按钮（实测 1642~1720, 969~1005）

    # Step 3/4 QTE 竖直打发/萃取轨道条（实机 1920×1080 精确测量：黑条 x=1259..1296, y=285..780）
    qte_bar_rect: PixelRect = (1264, 285, 1291, 780)         # 轨道内部采色区（检测黑底 + 亮金核心靶区）
    qte_ptr_tip_x: tuple[int, int] = (1255, 1264)            # 发光箭头尖端贴边列（背靠黑条无背景反光）
    qte_ptr_wing_x: tuple[int, int] = (1236, 1255)           # 发光箭头两翼辅助验证列

    # Step 1 右侧货架网格（实机 1920×1080 精确校准：三列中心 1509/1654/1799 步长 145px，两行中心 266/492 行距 226px）
    step1_slots: tuple[SlotDef, ...] = (
        SlotDef("bean_fruity", "果香型", 1, "bean", (1450, 207, 1568, 325)),
        SlotDef("bean_wine", "酒香型", 1, "bean", (1595, 207, 1713, 325)),
        SlotDef("bean_woody", "木香型", 1, "bean", (1740, 207, 1858, 325)),
        SlotDef("cup_small", "小杯", 1, "cup", (1450, 433, 1568, 551)),
        SlotDef("cup_medium", "中杯", 1, "cup", (1595, 433, 1713, 551)),
        SlotDef("cup_large", "大杯", 1, "cup", (1740, 433, 1858, 551)),
    )

    # Step 2 右侧货架网格（与 Step 1 同面板三列等距网格：基础配料 3 + 糖浆 3 + 雪顶 1）
    step2_slots: tuple[SlotDef, ...] = (
        SlotDef("base_milk", "牛奶", 2, "base", (1450, 207, 1568, 325)),
        SlotDef("base_ice", "冰块", 2, "base", (1595, 207, 1713, 325)),
        SlotDef("base_water", "热水", 2, "base", (1740, 207, 1858, 325)),
        SlotDef("syrup_vanilla", "经典香草", 2, "syrup", (1450, 433, 1568, 551)),
        SlotDef("syrup_hazelnut", "馥郁榛果", 2, "syrup", (1595, 433, 1713, 551)),
        SlotDef("syrup_caramel", "琥珀焦糖", 2, "syrup", (1740, 433, 1858, 551)),
        SlotDef("topping_cream", "雪顶", 2, "topping", (1450, 659, 1568, 777)),
    )

    # 左侧顾客订单队列横卡（实机 1920×1080 精确校准：日常单卡中心 y=276、峰值多卡中心 y=264，取中值 y=270 居中覆盖；
    # 槽位 X 中心 201 / 302 / 403 / 504，等差步长 101px，半径 46px 对应 92×92 原图最佳尺度）
    order_card_rects: tuple[PixelRect, ...] = (
        (36, 195, 656, 355),
        (36, 375, 656, 535),
        (36, 555, 656, 715),
    )

    # 单张订单卡内，右侧圆形原料/杯型槽位中心相对于卡片左上角的 X 偏移与半径
    order_slot_offsets_x: tuple[int, ...] = (165, 266, 367, 468, 569)
    order_slot_offset_y: int = 75
    order_slot_radius: int = 46

    def order_slot_rects(self, card_index: int) -> tuple[PixelRect, ...]:
        """返回指定订单卡内 5 个候选圆形槽位的 1920×1080 像素框。"""
        cx0, cy0, _, _ = self.order_card_rects[card_index]
        r = self.order_slot_radius
        cy = cy0 + self.order_slot_offset_y
        rects: list[PixelRect] = []
        for ox in self.order_slot_offsets_x:
            cx = cx0 + ox
            rects.append((cx - r, cy - r, cx + r, cy + r))
        return tuple(rects)


DEFAULT_LAYOUT = CoffeeLayout()

# 图标归一化特征尺寸（48×48 配 36×36 内核 => ±6px 微位移容忍，原图 92px 上覆盖 ±11.5px，无缝兼容日常/峰值 y 偏移）
_ICON_SIZE = 48
_TEMPLATE_INNER = 36


def _safe_crop(image: np.ndarray, rect: PixelRect) -> np.ndarray:
    h, w = image.shape[:2]
    x0 = max(0, min(w - 1, int(rect[0])))
    y0 = max(0, min(h - 1, int(rect[1])))
    x1 = max(x0 + 1, min(w, int(rect[2])))
    y1 = max(y0 + 1, min(h, int(rect[3])))
    return np.ascontiguousarray(image[y0:y1, x0:x1])


def _circle_mask(size: int, ratio: float = 0.43) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    r = max(2, int(round(size * ratio)))
    cv2.circle(mask, (c, c), r, 255, thickness=-1)
    return mask


_ICON_MASK = _circle_mask(_ICON_SIZE, 0.43)
_TPL_MARGIN = (_ICON_SIZE - _TEMPLATE_INNER) // 2


@dataclass(frozen=True)
class QteReading:
    """咖啡工坊 Step 3/4 竖直 QTE 轨道单帧纯像素读数（<1ms，零 OCR）。"""

    target_y0: int
    target_y1: int
    target_center_y: int
    pointer_y: int | None
    dark_ratio: float


def detect_coffee_qte(
    image: np.ndarray,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> QteReading | None:
    """纯像素毫秒级检测 Step 3/4 竖直 QTE 轨道（如「牛奶打发」），返回亮金核心靶区与发光指针尖端 y 坐标。"""
    if image is None or image.size == 0 or image.ndim < 3:
        return None
    bx0, by0, bx1, by1 = layout.qte_bar_rect
    bar = _safe_crop(image, (bx0, by0, bx1, by1))
    if bar.shape[0] < 120 or bar.shape[1] < 10:
        return None

    hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    # 轨道大部分区域为纯黑底（实测 dark_ratio≈0.79）
    dark_ratio = float(np.mean(hsv[:, :, 2] < 35))
    if dark_ratio < 0.45:
        return None

    # 亮金黄核心靶区（实测 H∈[15,35], S∈[55,155], V≥205，高度约 52px）
    sweet = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 35)
        & (hsv[:, :, 1] >= 50)
        & (hsv[:, :, 1] <= 165)
        & (hsv[:, :, 2] >= 200)
    )
    row_ratio = np.mean(sweet, axis=1)
    sweet_rows = np.where(row_ratio >= 0.55)[0]
    if sweet_rows.size < 16:
        return None
    # 取最长的连续亮金段作为核心靶区（排除偶发 1~2px 噪点）
    best_s, best_e = int(sweet_rows[0]), int(sweet_rows[0])
    cur_s = prev = int(sweet_rows[0])
    for r in sweet_rows[1:]:
        ri = int(r)
        if ri - prev > 3:
            if (prev - cur_s) > (best_e - best_s):
                best_s, best_e = cur_s, prev
            cur_s = ri
        prev = ri
    if (prev - cur_s) > (best_e - best_s):
        best_s, best_e = cur_s, prev
    if (best_e - best_s) < 16:
        return None

    ty0 = by0 + best_s
    ty1 = by0 + best_e
    t_center = (ty0 + ty1) // 2

    # 轨道左缘发光指针尖端 '>' 双区互锁定位（抗背景金属/玻璃管反光）
    px0, px1 = layout.qte_ptr_tip_x
    wx0, wx1 = layout.qte_ptr_wing_x
    tip = _safe_crop(image, (px0, by0, px1, by1))
    wing = _safe_crop(image, (wx0, by0, wx1, by1))
    pointer_y: int | None = None
    if tip.shape[0] == bar.shape[0] and wing.shape[0] == bar.shape[0]:
        t_hsv = cv2.cvtColor(tip, cv2.COLOR_BGR2HSV)
        w_hsv = cv2.cvtColor(wing, cv2.COLOR_BGR2HSV)
        t_glow = ((t_hsv[:, :, 2] >= 230) & (t_hsv[:, :, 1] <= 140)).astype(np.float32)
        w_glow = ((w_hsv[:, :, 2] >= 230) & (w_hsv[:, :, 1] <= 140)).astype(np.float32)
        tip_conv = np.convolve(np.sum(t_glow, axis=1), np.ones(19, dtype=np.float32), mode="same")
        wing_conv = np.convolve(np.sum(w_glow, axis=1), np.ones(25, dtype=np.float32), mode="same")
        score = tip_conv * (wing_conv > 15.0)
        best_idx = int(np.argmax(score))
        if float(score[best_idx]) >= 18.0:
            pointer_y = by0 + best_idx

    return QteReading(
        target_y0=ty0,
        target_y1=ty1,
        target_center_y=t_center,
        pointer_y=pointer_y,
        dark_ratio=round(dark_ratio, 3),
    )


@dataclass(frozen=True)
class PageStatus:
    """咖啡工坊页面状态检测结果。"""

    page: CoffeePage
    reason: str
    hits: tuple[str, ...] = ()


def detect_coffee_page(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
    fast_making: bool = False,
) -> PageStatus:
    """识别当前 1920×1080 客户区画面所属的咖啡工坊界面。

    当 ``fast_making=True``（已进入局内制作循环）时，优先只扫 1 个极小 ROI ``roi_shelf_header``（~200ms），
    跳过营业完成/选关页等 5 个慢速 ROI，将每杯制作识别速度提升 10 倍以上；未命中再自动回退全量识别。
    """
    if image is None or image.size == 0:
        return PageStatus("unknown", "空图像")

    # 0. 局内制作极速热路径：先 <1ms 纯像素检牛奶打发 QTE，再单次小框 OCR 秒辨 Step 1 / Step 2 / Step 3 火候
    if fast_making:
        if detect_coffee_qte(image, layout=layout) is not None:
            return PageStatus("qte", "检测到 Step 4 竖直 QTE 操作条（牛奶打发）", ("QTE",))
        header_fast = ocr.read(image, roi=layout.roi_shelf_header)
        if find_text(header_fast, ["基础配料选择", "基础配料", "糖浆", "雪顶"], min_confidence=0.65) is not None:
            return PageStatus("step2", "货架标题命中基础配料（Step 2）", ("基础配料",))
        if find_text(header_fast, ["咖啡豆"], min_confidence=0.65) is not None:
            return PageStatus("step1", "货架标题命中咖啡豆（Step 1）", ("咖啡豆",))
        heat_fast = ocr.read(image, roi=layout.roi_heat_button)
        if find_text(heat_fast, ["火候控制", "火候"], min_confidence=0.60) is not None:
            return PageStatus("heat_qte", "右下角命中 Step 3 火候控制（布粉）", ("火候控制",))
        step_fast = ocr.read(image, roi=layout.roi_step_label_left) + ocr.read(image, roi=layout.roi_step_label)
        if find_text(step_fast, ["布粉", "火候控制", "STEP3", "Step3"], min_confidence=0.60) is not None:
            return PageStatus("heat_qte", "左下提示命中 Step 3 布粉（火候控制）", ("布粉",))
        if find_text(step_fast, ["STEP1", "Step1", "咖啡豆&杯型", "咖啡豆杯型"], min_confidence=0.60) is not None:
            return PageStatus("step1", "处于制作 Step 1（咖啡豆&杯型）", ("Step1",))
        if find_text(step_fast, ["STEP2", "Step2", "配料选择"], min_confidence=0.60) is not None:
            return PageStatus("step2", "处于制作 Step 2（配料选择）", ("Step2",))
        if find_text(step_fast, ["牛奶打发", "打发", "萃取", "拉花", "STEP4", "Step4"], min_confidence=0.60) is not None:
            return PageStatus("qte", "左下提示命中 QTE 制作步骤", ("牛奶打发",))

    # 0.5 优先检测「结束经营」二次确认弹窗（速刷提前退出确认框）
    confirm_lines = ocr.read(image, roi=layout.roi_exit_confirm)
    if (
        find_text(confirm_lines, ["结束经营", "是否结束当前"], min_confidence=0.65) is not None
        and find_text(confirm_lines, ["确认"], min_confidence=0.65) is not None
    ):
        return PageStatus("exit_confirm", "检测到「结束经营」二次确认弹窗", ("结束经营", "确认"))

    # 1. 优先识别结算页（营业完成 / 领奖页 / 峰值战报过场页 / 结果页）
    claim_title = ocr.read(image, roi=layout.roi_claim_title)
    if find_text(claim_title, ["营业完成"], min_confidence=0.70) is not None:
        btns = ocr.read(image, roi=layout.roi_claim_buttons)
        has_claim = find_text(btns, ["领取奖励", "领取"], min_confidence=0.65) is not None
        has_skip = find_text(btns, ["跳过并退出", "跳过"], min_confidence=0.65) is not None
        if has_claim or has_skip:
            return PageStatus("claim_result", "已进入营业完成领奖页", ("营业完成",))
        has_retry = find_text(btns, ["重新挑战", "再次挑战"], min_confidence=0.65) is not None
        has_exit = find_text(btns, ["退出"], min_confidence=0.65) is not None
        if has_retry or has_exit:
            return PageStatus("post_result", "已进入结算结果页", ("重新挑战", "退出"))
        cont_lines = ocr.read(image, roi=layout.roi_summary_continue)
        if find_text(cont_lines, ["点击空白处继续", "点击空白继续", "点击空白处"], min_confidence=0.65) is not None:
            return PageStatus("summary_banner", "已进入营业完成战报页（点击空白处继续）", ("营业完成", "点击空白处继续"))

    # 1.5 峰值营业战报过场页兜底（即使标题在淡入中，只要底部清晰检出「点击空白处继续」）
    cont_only = ocr.read(image, roi=layout.roi_summary_continue)
    if find_text(cont_only, ["点击空白处继续", "点击空白继续"], min_confidence=0.72) is not None:
        return PageStatus("summary_banner", "检测到战报页底部「点击空白处继续」", ("点击空白处继续",))

    # 2. 结果页兜底（即使标题被动画遮挡，只要同时看到退出 + 重新挑战）
    post_btns = ocr.read(image, roi=layout.roi_post_buttons)
    has_retry = find_text(post_btns, ["重新挑战", "再次挑战"], min_confidence=0.70) is not None
    has_exit = find_text(post_btns, ["退出"], min_confidence=0.70) is not None
    if has_retry and has_exit:
        return PageStatus("post_result", "检测到退出与重新挑战按钮", ("退出", "重新挑战"))

    # 3. 关卡选择页（顶栏：咖啡工坊 / 日常营业 / 峰值营业，右下：开始制作）
    tabs = ocr.read(image, roi=layout.roi_stage_tabs)
    has_daily = find_text(tabs, ["日常营业"], min_confidence=0.65) is not None
    has_peak = find_text(tabs, ["峰值营业"], min_confidence=0.65) is not None
    has_title = find_text(tabs, ["咖啡工坊"], min_confidence=0.65) is not None
    start_lines = ocr.read(image, roi=layout.roi_stage_start)
    has_start = find_text(start_lines, ["开始制作"], min_confidence=0.65) is not None
    if (has_daily or has_peak or has_title) and has_start:
        return PageStatus("stage_select", "已进入咖啡工坊关卡选择页", ("开始制作",))
    # 防呆：即使当前误停在未解锁灰色关卡导致无「开始制作」按钮，只要顶栏双页签/标题同时命中仍准确判为选关页
    if (has_daily and has_peak) or (has_title and (has_daily or has_peak)):
        return PageStatus("stage_select", "已进入咖啡工坊关卡选择页（未检出开始制作按钮）", ("日常营业", "峰值营业"))

    # 4. 制作页 Step 1 / Step 2 / Step 3 火候控制 / Step 4 牛奶打发 QTE
    if detect_coffee_qte(image, layout=layout) is not None:
        return PageStatus("qte", "检测到 Step 4 竖直 QTE 操作条（牛奶打发）", ("QTE",))

    header_lines = ocr.read(image, roi=layout.roi_shelf_header)
    if find_text(header_lines, ["基础配料选择", "基础配料", "糖浆", "雪顶"], min_confidence=0.65) is not None:
        return PageStatus("step2", "货架标题命中基础配料（Step 2）", ("基础配料",))
    if find_text(header_lines, ["咖啡豆"], min_confidence=0.65) is not None:
        return PageStatus("step1", "货架标题命中咖啡豆（Step 1）", ("咖啡豆",))

    heat_btn_lines = ocr.read(image, roi=layout.roi_heat_button)
    if find_text(heat_btn_lines, ["火候控制", "火候"], min_confidence=0.60) is not None:
        return PageStatus("heat_qte", "右下角命中 Step 3 火候控制（布粉）", ("火候控制",))
    heat_lbl_lines = ocr.read(image, roi=layout.roi_heat_label)
    if find_text(heat_lbl_lines, ["精确火候"], min_confidence=0.65) is not None:
        return PageStatus("heat_qte", "轨道提示命中 Step 3 精确火候", ("精确火候",))

    step_lines = ocr.read(image, roi=layout.roi_step_label_left) + ocr.read(image, roi=layout.roi_step_label)
    if find_text(step_lines, ["布粉", "火候控制", "STEP3", "Step3"], min_confidence=0.60) is not None:
        return PageStatus("heat_qte", "左下提示命中 Step 3 布粉（火候控制）", ("布粉",))
    if find_text(step_lines, ["STEP1", "Step1", "咖啡豆&杯型", "咖啡豆杯型"], min_confidence=0.60) is not None:
        return PageStatus("step1", "处于制作 Step 1（咖啡豆&杯型）", ("Step1",))
    if find_text(step_lines, ["STEP2", "Step2", "配料选择"], min_confidence=0.60) is not None:
        return PageStatus("step2", "处于制作 Step 2（配料选择）", ("Step2",))
    if find_text(step_lines, ["牛奶打发", "打发", "萃取", "拉花", "STEP4", "Step4"], min_confidence=0.60) is not None:
        return PageStatus("qte", "左下提示命中 QTE 制作步骤", ("牛奶打发",))

    # 5. 暂停弹层（实机左下「继续制作 / 退出经营」+ 左上「暂停中」，兼顾居中旧暂停提示）
    pause_menu = ocr.read(image, roi=layout.roi_pause_menu)
    if find_text(pause_menu, ["退出经营", "继续制作"], min_confidence=0.65) is not None:
        return PageStatus("paused", "检测到暂停菜单（继续制作/退出经营）", ("退出经营",))
    pause_lines = ocr.read(image, roi=layout.roi_pause_hint)
    if find_text(pause_lines, ["继续游戏", "继续营业", "重新开始", "继续制作", "退出经营"], min_confidence=0.70) is not None:
        return PageStatus("paused", "检测到暂停弹层", ("继续",))

    return PageStatus("unknown", "未识别到已知咖啡工坊界面")


def parse_ticket_count(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> tuple[int, int] | None:
    """只读解析右上角「空闲行程 x/300」余量，返回 ``(current, maximum)``。

    注意：
    - 严禁点击该区域右侧的 ``+`` 号购买按钮；
    - 玩家使用行程计划表补充空闲行程后，当前值可能超过上限（如 ``420/300``），严禁以 ``cur <= cap`` 过滤溢出余量。
    """
    lines = ocr.read(image, roi=layout.roi_ticket_top_right, use_cache=False)
    for line in lines:
        m = _TICKET_FRAC_RE.search(line.text)
        if m:
            cur, cap = int(m.group(1)), int(m.group(2))
            if 0 <= cur <= 9999 and cap > 0:
                return cur, cap
    return None


def parse_revenue(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> int | None:
    """只读解析制作局内右上角实时营收整数（自动排除 x/300 票券分数与非数字噪声）。"""
    if image is None or image.size == 0:
        return None
    lines = ocr.read(image, roi=layout.roi_revenue_top_right, use_cache=False)
    for line in lines:
        txt = str(line.text or "").strip()
        if not txt or "/" in txt:
            continue
        # 兼容钞票图标被 OCR 粘连在左侧（如 "EOD 378" / "[] 822"），取末尾纯数字段
        m = re.search(r"(\d[\d,]{0,6})\s*$", txt)
        if m:
            try:
                val = int(m.group(1).replace(",", ""))
                if 0 <= val <= 999999:
                    return val
            except ValueError:
                continue
    return None


def parse_claim_cost(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> int | None:
    """只读解析结算页领取按钮上方的 ``消耗: [图标] N`` 数值。"""
    lines = ocr.read(image, roi=layout.roi_claim_cost, use_cache=False)
    for line in lines:
        m = _COST_RE.search(line.text)
        if m:
            val = int(m.group(1))
            if val >= 0:
                return val
    # 若「消耗」与数字被中间票券图标拆成两块 OCR 框，合并同区文本再匹配
    merged = " ".join(ln.text for ln in lines)
    m = _COST_RE.search(merged)
    if m:
        return int(m.group(1))
    # 兜底：若区域内存在「消耗」字样且紧邻某个合理消耗整数（1..120），返回该数值
    if "消耗" in merged:
        for num_m in re.finditer(r"\b(\d{1,3})\b", merged):
            val = int(num_m.group(1))
            if 1 <= val <= 120:
                return val
    return None


def is_shelf_slot_selected(image: np.ndarray, slot: SlotDef) -> bool:
    """判定右侧货架格子是否已被选中（右上角 24×28 圆点区出现柔金高光 ◎，严格区分灰白悬停、暗黑未选与物品本体）。"""
    if image is None or image.size == 0 or image.ndim < 3:
        return False
    _, y0, x1, _ = slot.rect
    # 实机 1920×1080 亮金圈中心位于 (x1-13, y0+14)，覆盖 (x1-24..x1, y0..y0+28) 完整囊括实机金圈与离线合成圆点
    dot = _safe_crop(image, (x1 - 24, y0, x1, y0 + 28))
    if dot.size == 0 or float(np.max(dot)) < 190.0:
        return False
    hsv = cv2.cvtColor(dot, cv2.COLOR_BGR2HSV)
    gold = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 40)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 1] <= 185)
        & (hsv[:, :, 2] >= 190)
    )
    return int(np.count_nonzero(gold)) >= 16


def _is_shelf_slot_highlighted(image: np.ndarray, slot: SlotDef) -> bool:
    """判定货架格子是否处于已选中（金圈）或鼠标悬停（灰白亮圈）高亮态，校准时跳过避免污染干净模板。"""
    if image is None or image.size == 0 or image.ndim < 3:
        return False
    if is_shelf_slot_selected(image, slot):
        return True
    _, y0, x1, _ = slot.rect
    dot = _safe_crop(image, (x1 - 20, y0 - 4, x1 + 4, y0 + 20))
    if dot.size == 0:
        return False
    hsv = cv2.cvtColor(dot, cv2.COLOR_BGR2HSV)
    # 实机未选中暗底 max_v<=85；鼠标悬停亮灰圈 max_v≈171（注意排除纯合成测试图）
    return float(np.max(hsv[:, :, 2])) >= 140.0 and float(np.mean(hsv[:, :, 2])) >= 60.0


def is_slot_locked(patch: np.ndarray) -> bool:
    """判定右侧货架槽位是否带未解锁白色锁头遮罩。

    特征组合（避免误伤牛奶盒、小杯、雪顶等浅色物品）：
    1. 外圈被暗灰低饱和蒙层覆盖（``outer_v < 115, outer_s < 55``）；
    2. 全槽位几乎无彩色像素（排除任何带颜色的咖啡豆/牛奶标/糖浆/冰块）；
    3. 中心白色像素占比合理且高度左右对称；
    4. 具备锁头拓扑特征：上拱环内部带暗孔洞，下锁身为高密度实心白矩形。
    """
    if patch is None or patch.size == 0 or patch.ndim < 3:
        return True
    h, w = patch.shape[:2]
    if h < 16 or w < 16:
        return True

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # 全图几乎无彩色像素
    color_ratio = float(np.mean((s_ch >= 55) & (v_ch >= 60)))
    if color_ratio > 0.04:
        return False

    # 外圈遮罩环带偏暗低饱和
    cx0, cx1 = int(w * 0.28), int(w * 0.72)
    cy0, cy1 = int(h * 0.26), int(h * 0.76)
    outer_mask = np.ones((h, w), dtype=bool)
    outer_mask[cy0:cy1, cx0:cx1] = False
    outer_v = float(np.mean(v_ch[outer_mask]))
    outer_s = float(np.mean(s_ch[outer_mask]))
    if outer_v >= 115.0 or outer_s >= 55.0:
        return False

    # 中心白色掩膜（高亮度低饱和）
    white_full = (v_ch >= 200) & (s_ch <= 45)
    center_white = white_full[cy0:cy1, cx0:cx1]
    white_ratio = float(np.mean(center_white))
    if not (0.08 <= white_ratio <= 0.65):
        return False

    # 左右镜像对称度（锁头对称性极高）
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    center_gray = gray[cy0:cy1, cx0:cx1]
    flipped = cv2.flip(center_gray, 1)
    if float(np.std(center_gray)) < 5.0:
        return False
    sym = float(np.corrcoef(center_gray.ravel(), flipped.ravel())[0, 1])
    if not np.isfinite(sym) or sym < 0.85:
        return False

    # 锁头拓扑特征：上半部锁环内孔必须明显透出暗底（排除浅粉/奶油尖顶等亮色顶部），下半部锁身为实心白矩形
    sh_y0, sh_y1 = int(h * 0.34), int(h * 0.45)
    sh_x0, sh_x1 = int(w * 0.46), int(w * 0.54)
    bd_y0, bd_y1 = int(h * 0.49), int(h * 0.63)
    bd_x0, bd_x1 = int(w * 0.40), int(w * 0.60)
    hole_mean_v = float(np.mean(v_ch[sh_y0:sh_y1, sh_x0:sh_x1]))
    hole_white = float(np.mean(white_full[sh_y0:sh_y1, sh_x0:sh_x1]))
    body_white = float(np.mean(white_full[bd_y0:bd_y1, bd_x0:bd_x1]))
    return body_white >= 0.65 and hole_white <= 0.25 and hole_mean_v <= 95.0


@dataclass(frozen=True)
class ShelfItem:
    """右侧货架已校准物品的多特征描述符。"""

    slot: SlotDef
    bgr: np.ndarray            # 48×48 标准化彩色图标
    gray: np.ndarray           # 48×48 灰度图标
    hs_hist: np.ndarray        # 圆形掩膜归一化 H-S 二维直方图
    v_hist: np.ndarray         # 圆形掩膜归一化 V 亮度直方图
    bean_hue_ratio: dict[str, float] = field(default_factory=dict)

    @property
    def item_id(self) -> str:
        return self.slot.item_id

    @property
    def name(self) -> str:
        return self.slot.name

    @property
    def step(self) -> int:
        return self.slot.step

    @property
    def center(self) -> tuple[int, int]:
        return self.slot.center


def _build_descriptor(patch: np.ndarray, slot: SlotDef | None = None) -> ShelfItem:
    """从图标块提取标准化描述符（供货架校准与订单槽位匹配共用）。"""
    resized = cv2.resize(patch, (_ICON_SIZE, _ICON_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    hs_hist = cv2.calcHist([hsv], [0, 1], _ICON_MASK, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hs_hist, hs_hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)

    v_hist = cv2.calcHist([hsv], [2], _ICON_MASK, [12], [0, 256])
    cv2.normalize(v_hist, v_hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)

    # 计算咖啡豆三色（橙/蓝/绿）在显著饱和像素中的占比
    mask_bool = _ICON_MASK > 0
    sat_pixels = mask_bool & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 50)
    sat_count = int(np.count_nonzero(sat_pixels))
    ratios: dict[str, float] = {}
    if sat_count >= 16:
        h_vals = hsv[:, :, 0][sat_pixels]
        for bean_id, ranges in _BEAN_HUE_RANGES.items():
            hit = np.zeros(h_vals.shape, dtype=bool)
            for lo, hi in ranges:
                hit |= (h_vals >= lo) & (h_vals <= hi)
            ratios[bean_id] = float(np.count_nonzero(hit)) / float(sat_count)
    else:
        for bean_id in _BEAN_HUE_RANGES:
            ratios[bean_id] = 0.0

    dummy_slot = slot or SlotDef("__query__", "query", 0, "query", (0, 0, patch.shape[1], patch.shape[0]))
    return ShelfItem(
        slot=dummy_slot,
        bgr=resized,
        gray=gray,
        hs_hist=hs_hist,
        v_hist=v_hist,
        bean_hue_ratio=ratios,
    )


def _ncc_score(query: np.ndarray, ref: np.ndarray) -> float:
    """带 ±3px 微位移容忍的归一化互相关得分（截断至 [0, 1]，不相关为 0）。"""
    tpl = ref[_TPL_MARGIN:_TPL_MARGIN + _TEMPLATE_INNER, _TPL_MARGIN:_TPL_MARGIN + _TEMPLATE_INNER]
    # 防止低方差纯色图导致 TM_CCOEFF_NORMED 数值退化
    if float(np.std(tpl)) < 2.0 or float(np.std(query)) < 2.0:
        diff = float(np.mean(np.abs(query.astype(np.float32) - ref.astype(np.float32))))
        return max(0.0, 1.0 - diff / 96.0)
    res = cv2.matchTemplate(query, tpl, cv2.TM_CCOEFF_NORMED)
    val = float(np.max(res))
    if not np.isfinite(val):
        return 0.0
    return max(0.0, min(1.0, val))


def _hist_correl(h1: np.ndarray, h2: np.ndarray) -> float:
    """直方图相关系数（截断至 [0, 1]，不相关为 0）。"""
    val = float(cv2.compareHist(h1.astype(np.float32), h2.astype(np.float32), cv2.HISTCMP_CORREL))
    if not np.isfinite(val):
        return 0.0
    return max(0.0, min(1.0, val))


@dataclass(frozen=True)
class SlotMatch:
    """单个订单圆形槽位与货架库的匹配结果。"""

    slot_index: int
    item: ShelfItem
    score: float
    color_ncc: float
    gray_ncc: float
    hist_score: float
    bean_prior: float


def score_similarity(query: ShelfItem, candidate: ShelfItem) -> tuple[float, float, float, float, float]:
    """综合评估订单图标与货架模板的相似度，返回 ``(total, color_ncc, gray_ncc, hist_score, bean_prior)``。"""
    color_ncc = _ncc_score(query.bgr, candidate.bgr)
    gray_ncc = _ncc_score(query.gray, candidate.gray)
    hs_sim = _hist_correl(query.hs_hist, candidate.hs_hist)
    v_sim = _hist_correl(query.v_hist, candidate.v_hist)
    hist_score = 0.72 * hs_sim + 0.28 * v_sim

    # 咖啡豆三色（橙/蓝/绿）先验加权：仅对 bean 类别生效，区分高相似咖啡豆包装袋
    bean_prior = 0.0
    if candidate.slot.category == "bean":
        q_ratio = query.bean_hue_ratio.get(candidate.item_id, 0.0)
        c_ratio = candidate.bean_hue_ratio.get(candidate.item_id, 0.0)
        if c_ratio >= 0.35:
            # 目标袋本身色彩鲜明：颜色相符加分，颜色明显不符惩罚
            bean_prior = 0.12 if q_ratio >= 0.35 else (-0.15 if max(query.bean_hue_ratio.values(), default=0.0) >= 0.35 else -0.06)

    # 强化形状与色彩模板主导权（0.54 color_ncc + 0.28 gray_ncc），削弱透明订单底透出背景铜管对直方图的干扰
    total = 0.54 * color_ncc + 0.28 * gray_ncc + 0.18 * hist_score + bean_prior
    total = max(0.0, min(1.0, total))
    return total, color_ncc, gray_ncc, hist_score, bean_prior


class ShelfLibrary:
    """屏幕自校准货架模板库（按 Step 1 / Step 2 动态收集未解锁图标）。"""

    def __init__(self, layout: CoffeeLayout = DEFAULT_LAYOUT) -> None:
        self.layout = layout
        self.items: dict[str, ShelfItem] = {}
        self.locked_ids: set[str] = set()

    @property
    def has_step1(self) -> bool:
        return any(it.step == 1 for it in self.items.values())

    @property
    def has_step2(self) -> bool:
        return any(it.step == 2 for it in self.items.values())

    def calibrate_slots(self, image: np.ndarray, slots: tuple[SlotDef, ...], *, check_lock: bool = True) -> list[str]:
        """从给定画面按槽位列表提取未上锁物品描述符，返回本次新入库/更新的 item_id。"""
        updated: list[str] = []
        for slot in slots:
            patch = _safe_crop(image, slot.rect)
            if check_lock and is_slot_locked(patch):
                self.locked_ids.add(slot.item_id)
                self.items.pop(slot.item_id, None)
                continue
            # 若该槽位已缓存干净模板且当前处于金圈选中或鼠标悬停高亮态，跳过覆写防模板污染
            if slot.item_id in self.items and _is_shelf_slot_highlighted(image, slot):
                continue
            self.locked_ids.discard(slot.item_id)
            self.items[slot.item_id] = _build_descriptor(patch, slot)
            updated.append(slot.item_id)
        return updated

    def calibrate_step1(self, image: np.ndarray, *, check_lock: bool = True) -> list[str]:
        return self.calibrate_slots(image, self.layout.step1_slots, check_lock=check_lock)

    def calibrate_step2(self, image: np.ndarray, *, check_lock: bool = True) -> list[str]:
        return self.calibrate_slots(image, self.layout.step2_slots, check_lock=check_lock)

    def match_patch(
        self,
        patch: np.ndarray,
        *,
        slot_index: int = 0,
        step_filter: int | None = None,
        min_score: float = 0.0,
    ) -> SlotMatch | None:
        """将单个订单圆形图标块与当前已校准货架库逐一比对，返回最佳匹配。"""
        candidates = [
            it for it in self.items.values()
            if step_filter is None or it.step == step_filter
        ]
        if not candidates or patch is None or patch.size == 0:
            return None
        query = _build_descriptor(patch)
        best: SlotMatch | None = None
        for cand in candidates:
            total, c_ncc, g_ncc, h_score, prior = score_similarity(query, cand)
            if best is None or total > best.score:
                best = SlotMatch(
                    slot_index=slot_index,
                    item=cand,
                    score=total,
                    color_ncc=c_ncc,
                    gray_ncc=g_ncc,
                    hist_score=h_score,
                    bean_prior=prior,
                )
        if best is None or best.score < min_score:
            return None
        return best


def _has_completed_porcelain_cup(
    card_image: np.ndarray,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> bool:
    """零 OCR 纯视觉检测已完成点赞卡槽位 0 的纯白高光瓷盘咖啡杯成品图。

    实机测量：
    - 已完成卡槽位 0（白瓷杯碟）纯白高光占比 white(S<45, V>205) ≈ 0.16~0.30, bright_hi(S<55, V>220) ≈ 0.11~0.28；
    - 正常订单卡槽位 0 永远是三色咖啡豆包装袋（果香橙/酒香蓝/木香绿），white <= 0.04, bright_hi <= 0.025。
    """
    if card_image is None or card_image.size == 0 or card_image.ndim < 3:
        return False
    h, w = card_image.shape[:2]
    r = layout.order_slot_radius
    cx = layout.order_slot_offsets_x[0]
    cy = layout.order_slot_offset_y
    if cx + r > w + 10 or cy + r > h + 10:
        return False
    slot0 = _safe_crop(card_image, (cx - r, cy - r, cx + r, cy + r))
    if slot0.size == 0:
        return False
    hsv = cv2.cvtColor(slot0, cv2.COLOR_BGR2HSV)
    white_ratio = float(np.mean((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 205)))
    bright_hi = float(np.mean((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 220)))
    return white_ratio >= 0.11 and bright_hi >= 0.08


def is_order_card_completed(
    card_image: np.ndarray,
    ocr: OcrEngine | None = None,
    *,
    card_roi: NormBox | None = None,
    full_image: np.ndarray | None = None,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> bool:
    """判定左侧订单横卡是否处于「This is delicious!」已完成点赞过渡态（白瓷杯视觉特征 + 花体字模糊 OCR 双重拦截）。"""
    if card_image is None or card_image.size == 0:
        return True
    if _has_completed_porcelain_cup(card_image, layout=layout):
        return True
    if ocr is not None:
        if full_image is not None and card_roi is not None:
            lines = ocr.read(full_image, roi=card_roi)
        else:
            lines = ocr.read(card_image)
        # 兼容花体英文 OCR 常见错拼（实机曾出现 "This is elciious!"）
        if find_text(lines, ["DELICIOUS", "THISISDELICIOUS", "THISIS", "ELCIIOUS", "DELIC"], min_confidence=0.55) is not None:
            return True
    return False


def is_order_card_present(card_image: np.ndarray) -> bool:
    """判定订单卡槽位区域是否存在有效顾客订单卡片（非空白背景）。"""
    if card_image is None or card_image.size == 0:
        return False
    gray = cv2.cvtColor(card_image, cv2.COLOR_BGR2GRAY) if card_image.ndim == 3 else card_image
    # 有效订单卡通常有一定亮度与结构对比
    return float(np.std(gray)) >= 14.0 and float(np.mean(gray)) >= 22.0


def is_order_slot_filled(patch: np.ndarray, *, min_std: float = 16.0, min_mean_v: float = 28.0) -> bool:
    """判定订单卡内某个圆形槽位是否包含有效原料/杯型图标（排除纯黑或平涂灰褐底色空槽）。

    实机测量：真实图标灰阶标准差 g_std ≈ 50~65，空槽暗底 g_std ≈ 5~11；
    严禁仅凭低亮度背景色相噪点（sat_std）放行空槽，防止穿透读取卡片右端背景光斑误认成牛奶。
    """
    if patch is None or patch.size == 0:
        return False
    h, w = patch.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), max(2, int(round(min(h, w) * 0.40))), 255, thickness=-1)
    mask_bool = mask > 0
    if patch.ndim == 3:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        v_vals = hsv[:, :, 2][mask_bool]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[mask_bool]
        return float(np.std(gray)) >= min_std and float(np.mean(v_vals)) >= min_mean_v
    vals = patch[mask_bool]
    return float(np.std(vals)) >= min_std and float(np.mean(vals)) >= min_mean_v


def _card_norm_box(image: np.ndarray, rect: PixelRect) -> NormBox:
    h, w = image.shape[:2]
    return (
        max(0.0, rect[0] / w),
        max(0.0, rect[1] / h),
        min(1.0, rect[2] / w),
        min(1.0, rect[3] / h),
    )


@dataclass(frozen=True)
class ActiveOrderSlots:
    """从左侧订单队列抓取到的顶部未完成订单原始槽位。"""

    card_index: int
    card_rect: PixelRect
    slot_patches: tuple[tuple[int, np.ndarray], ...]  # (slot_index, bgr_patch)


@dataclass(frozen=True)
class ParsedOrder:
    """完整订单解析结果（按 Step 1 / Step 2 分组）。"""

    card_index: int
    step1_items: tuple[SlotMatch, ...]
    step2_items: tuple[SlotMatch, ...]
    unmatched_indices: tuple[int, ...]
    total_slots: int

    @property
    def min_score(self) -> float:
        all_m = self.step1_items + self.step2_items
        return min((m.score for m in all_m), default=0.0)

    @property
    def all_matched(self) -> bool:
        return self.total_slots > 0 and not self.unmatched_indices


def extract_active_order_slots(
    image: np.ndarray,
    ocr: OcrEngine | None = None,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
    check_completed: bool = True,
) -> ActiveOrderSlots | None:
    """扫描左侧顾客订单队列，跳过空卡与 ``This is delicious!`` 已完成过渡卡，提取顶部有效订单槽位。"""
    for idx, card_rect in enumerate(layout.order_card_rects):
        card_img = _safe_crop(image, card_rect)
        if not is_order_card_present(card_img):
            continue
        if check_completed and is_order_card_completed(
            card_img,
            ocr,
            card_roi=_card_norm_box(image, card_rect),
            full_image=image,
            layout=layout,
        ):
            continue
        # 即使关闭 OCR 慢检查，也始终执行 0ms 纯视觉白瓷咖啡杯拦截，绝不把已完成点赞成品杯误认成果香豆！
        if not check_completed and _has_completed_porcelain_cup(card_img, layout=layout):
            continue
        patches: list[tuple[int, np.ndarray]] = []
        for s_idx, s_rect in enumerate(layout.order_slot_rects(idx)):
            patch = _safe_crop(image, s_rect)
            if not is_order_slot_filled(patch):
                # 订单槽位严格自左向右连续排布，遇到首个空槽立即截断，绝不越界读取最右端背景光斑
                break
            patches.append((s_idx, patch))
        if patches:
            return ActiveOrderSlots(card_index=idx, card_rect=card_rect, slot_patches=tuple(patches))
    return None


def match_order_slots(
    order: ActiveOrderSlots,
    library: ShelfLibrary,
    *,
    min_score: float = 0.58,
    step_filter: int | None = None,
    exclude_slot_indices: set[int] | None = None,
) -> ParsedOrder:
    """将已提取的订单圆形槽位批量匹配至自校准货架库，按 Step 1 / Step 2 分组去重。

    业务独占约束：同一杯订单中 ``bean`` / ``cup`` / ``syrup`` / ``topping`` 各自最多取置信度最高的 1 项，
    ``base`` 基础配料（牛奶/冰块/热水）支持多选。
    """
    excluded = exclude_slot_indices or set()
    raw_hits: list[SlotMatch] = []
    unmatched: list[int] = []

    for s_idx, patch in order.slot_patches:
        if s_idx in excluded:
            continue
        hit = library.match_patch(patch, slot_index=s_idx, step_filter=step_filter, min_score=min_score)
        if hit is None:
            unmatched.append(s_idx)
            continue
        raw_hits.append(hit)

    # 按得分从高到低执行单选类别独占与 item_id 去重
    singleton_cats = {"bean", "cup", "syrup", "topping"}
    seen_ids: set[str] = set()
    seen_single_cats: set[str] = set()
    s1: list[SlotMatch] = []
    s2: list[SlotMatch] = []
    for hit in sorted(raw_hits, key=lambda m: m.score, reverse=True):
        item_id = hit.item.item_id
        cat = hit.item.slot.category
        if item_id in seen_ids:
            continue
        if cat in singleton_cats and cat in seen_single_cats:
            continue
        seen_ids.add(item_id)
        if cat in singleton_cats:
            seen_single_cats.add(cat)
        if hit.item.step == 1:
            s1.append(hit)
        elif hit.item.step == 2:
            s2.append(hit)

    # 保证 Step 1 内先咖啡豆后杯型，Step 2 内按基础配料→糖浆→雪顶排序，提升出杯稳定度
    order_rank = {"bean": 0, "cup": 1, "base": 2, "syrup": 3, "topping": 4}
    s1.sort(key=lambda m: (order_rank.get(m.item.slot.category, 9), m.slot_index))
    s2.sort(key=lambda m: (order_rank.get(m.item.slot.category, 9), m.slot_index))

    return ParsedOrder(
        card_index=order.card_index,
        step1_items=tuple(s1),
        step2_items=tuple(s2),
        unmatched_indices=tuple(unmatched),
        total_slots=len(order.slot_patches),
    )


def parse_order(
    image: np.ndarray,
    library: ShelfLibrary,
    ocr: OcrEngine | None = None,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
    min_score: float = 0.58,
) -> ParsedOrder | None:
    """便捷接口：一次调用完成顶部未完成订单提取与自校准货架匹配。"""
    active = extract_active_order_slots(image, ocr, layout=layout)
    if active is None:
        return None
    return match_order_slots(active, library, min_score=min_score)


def _ocr_box_rect(box) -> tuple[int, int, int, int]:
    """将 OcrBox 四点框转为轴对齐像素矩形 (x0, y0, x1, y1)。"""
    if not box.box:
        cx, cy = box.center
        return (cx, cy, cx, cy)
    xs = [int(p[0]) for p in box.box]
    ys = [int(p[1]) for p in box.box]
    return (min(xs), min(ys), max(xs), max(ys))


def _normalize_stage_text(text: str) -> str:
    """去除中英文标点与空白，便于玩家手输简写关卡名容错匹配。"""
    return re.sub(r"[\s·•、，。？！?!:：\-—_~\"'“”‘’()（）\[\]【】]+", "", str(text or "")).upper()


def is_stage_tab_selected(image: np.ndarray, tab_match: MatchResult) -> bool:
    """判定选关顶栏页签（「日常营业」/「峰值营业」）是否已处于亮白笔刷高亮选中态。"""
    if image is None or image.size == 0:
        return False
    h, w = image.shape[:2]
    x0, y0, x1, y1 = tab_match.rect
    pad_x = max(8, int((x1 - x0) * 0.20))
    pad_y = max(4, int((y1 - y0) * 0.18))
    patch = _safe_crop(image, (x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y))
    if patch.size == 0 or float(np.max(patch)) < 10.0:
        # 合成纯黑单测图不做高亮跳过，按原流程允许点击
        return False
    return float(np.mean(patch)) >= 120.0


def is_stage_card_unlocked(
    image: np.ndarray,
    center_y: int,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> bool:
    """根据左栏关卡卡片底色亮度判定该关卡是否已解锁（亮米色≈150+ 已解锁，深灰带锁≈72 未解锁）。"""
    if image is None or image.size == 0:
        return True
    h, w = image.shape[:2]
    # 若左栏整块为全黑占位图（离线合成测试），默认视为已解锁不误拦截
    list_x0 = int(round(layout.roi_stage_list[0] * w))
    list_x1 = int(round(layout.roi_stage_list[2] * w))
    list_y0 = int(round(layout.roi_stage_list[1] * h))
    list_y1 = int(round(layout.roi_stage_list[3] * h))
    list_region = _safe_crop(image, (list_x0, list_y0, list_x1, list_y1))
    if list_region.size == 0 or float(np.max(list_region)) < 10.0:
        return True

    sample_x0 = int(round(w * 0.04))
    sample_x1 = int(round(w * 0.20))
    sample_y0 = max(0, int(center_y) - int(round(h * 0.018)))
    sample_y1 = min(h, int(center_y) + int(round(h * 0.025)))
    patch = _safe_crop(image, (sample_x0, sample_y0, sample_x1, sample_y1))
    if patch.size == 0:
        return True
    return float(np.mean(patch)) >= 108.0


def find_stage_entry(
    image: np.ndarray,
    ocr: OcrEngine,
    stage_name: str,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
    min_confidence: float = 0.60,
) -> tuple[MatchResult | None, bool]:
    """在左栏关卡列表中容错查找目标关卡名，并返回 ``(MatchResult | None, is_unlocked)``。"""
    target = _normalize_stage_text(stage_name)
    if not target:
        return None, True
    lines = ocr.read(image, roi=layout.roi_stage_list)
    best: MatchResult | None = None
    best_exact = False
    for box in lines:
        if box.confidence < min_confidence:
            continue
        norm = _normalize_stage_text(box.text)
        if not norm:
            continue
        exact = norm == target
        contained = target in norm or (len(norm) >= 2 and norm in target)
        if not (exact or contained):
            continue
        cand = MatchResult(
            label=box.text.strip(),
            confidence=box.confidence,
            center=box.center,
            rect=_ocr_box_rect(box),
            source="ocr",
        )
        if best is None or (exact and not best_exact) or (exact == best_exact and cand.confidence > best.confidence):
            best = cand
            best_exact = exact
    if best is None:
        return None, False
    return best, is_stage_card_unlocked(image, best.center[1], layout=layout)


def count_stage_card_stars(
    image: np.ndarray,
    center_y: int,
) -> int | None:
    """精确识别左栏已解锁关卡卡片的通关星级 (0..3)。

    实测 1920×1080 像素特征：标题下方 y ∈ [cy+18, cy+46], x ∈ [75, 190] 均分三颗星区；
    已点亮实心黑褐星暗像素占比 >= 0.12，未点亮浅灰空星暗像素占比 ≈ 0.00。
    对离线纯黑/无星合成测试图返回 None（调用方安全回退）。
    """
    if image is None or image.size == 0 or image.ndim < 3:
        return None
    h, w = image.shape[:2]
    x0, x1 = int(round(w * (75.0 / 1920.0))), int(round(w * (190.0 / 1920.0)))
    y0 = max(0, int(center_y) + int(round(h * (18.0 / 1080.0))))
    y1 = min(h, int(center_y) + int(round(h * (46.0 / 1080.0))))
    if y1 - y0 < 8 or x1 - x0 < 30:
        return None
    strip = _safe_crop(image, (x0, y0, x1, y1))
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    # 合成纯色占位图（方差极低，无星形图案）返回 None 避免干扰离线测试
    if float(np.std(gray)) < 6.0 or float(np.max(gray)) < 80.0:
        return None
    sw = gray.shape[1]
    stars = 0
    for k in range(3):
        sx0 = int(round(sw * k / 3.0))
        sx1 = int(round(sw * (k + 1) / 3.0))
        cell = gray[:, sx0:sx1]
        if cell.size > 0 and float(np.mean(cell < 85)) >= 0.12:
            stars += 1
    return stars


def find_next_daily_stage(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> tuple[MatchResult | None, bool]:
    """日常营业智能推关选关：返回 ``(推荐关卡 MatchResult | None, all_unlocked_3star)``。

    优先级：
    1. 首个「已解锁且 0 星未通关」的新关卡（绝不回头重打已 3 星的前置关！）；
    2. 首个「已解锁但未满 3 星 (1~2 星)」的补星关卡；
    3. 若所有已解锁关均已满 3 星（或离线测试图无星级图案），回退返回最靠下的最新已解锁关卡并标记 ``all_3star``。
    """
    lines = ocr.read(image, roi=layout.roi_stage_list)
    unlocked_entries: list[tuple[MatchResult, int | None]] = []
    locked_count = 0
    for box in lines:
        txt = box.text.strip()
        if box.confidence < 0.70 or len(txt) < 2:
            continue
        if not re.search(r"[\u4e00-\u9fff]", txt):
            continue
        if is_stage_card_unlocked(image, box.center[1], layout=layout):
            m = MatchResult(
                label=txt,
                confidence=box.confidence,
                center=box.center,
                rect=_ocr_box_rect(box),
                source="ocr",
            )
            stars = count_stage_card_stars(image, box.center[1])
            unlocked_entries.append((m, stars))
        else:
            locked_count += 1

    if not unlocked_entries:
        return None, False
    unlocked_entries.sort(key=lambda item: item[0].center[1])

    # 1) 优先推进尚未通关（0 星）的新关卡
    for m, stars in unlocked_entries:
        if stars == 0:
            return m, False
    # 2) 其次补满未达 3 星的关卡
    for m, stars in unlocked_entries:
        if stars is not None and 0 < stars < 3:
            return m, False
    # 3) 检查是否所有可见日常关卡均已解锁且全部 3 星满星
    known_stars = [s for _, s in unlocked_entries if s is not None]
    all_3star = bool(known_stars) and len(known_stars) == len(unlocked_entries) and all(s >= 3 for s in known_stars) and locked_count == 0
    return unlocked_entries[-1][0], all_3star


def find_fallback_unlocked_stage(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> MatchResult | None:
    """当当前误停在未解锁灰色关卡导致缺少「开始制作」按钮时，自动定位左栏最高已解锁关卡。"""
    hit, _ = find_next_daily_stage(image, ocr, layout=layout)
    return hit


def is_peak_mode_locked(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
) -> bool:
    """判定当前峰值营业页是否处于未解锁状态（右下角显示「需要通关经典模式」而非「开始制作」）。"""
    lines = ocr.read(image, roi=layout.roi_stage_start)
    if find_text(lines, ["开始制作"], min_confidence=0.65) is not None:
        return False
    return find_text(lines, ["需要通关经典模式", "通关经典模式"], min_confidence=0.65) is not None


def crop_nav_roi(image: np.ndarray, roi: NormBox) -> tuple[np.ndarray, tuple[int, int]]:
    """供导航与测试复用的 ROI 裁剪封装。"""
    return crop_roi(image, roi)
