"""希尔伯特旅馆纯视觉识别引擎（基于 1920×1080 纯客户区实拍精确校准）。

设计要点：
- 所有 ROI 与像素框集中收敛于 ``HilbertLayout``，均已扣除 Windows 标题栏按纯客户区 1920×1080 标定；
- 严格物理隔离右上角精力 ``+`` 号，并内置买精力/消费风险弹窗硬拦截；
- 覆盖完整闭环：待办入口、门口交互、大厅与红点领奖（每周报酬/积分兑换）、层级选难度、
  推荐搭档编队、四类战斗（普通/精英/无尽/首领）、三选一与催化剂重塑、随机事件、补给商店、
  近距 OCR 选门 + 远距双信标（住宿激励/金光门洞）、通用新手教程弹窗、暂停退出与结算连刷。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from svhp.config import is_high_performance_mode
from svhp.coords import NormBox, PixelRect
from svhp.tasks.stamina import find_defend_prompt, parse_stamina
from svhp.vision import MatchResult, OcrBox, OcrEngine, find_text

HilbertPage = Literal[
    "refill_blocked",
    "tutorial",
    "obtained",
    "item_detail",
    "incentive_popup",
    "settle_confirm",
    "result_summary",
    "combat_failed",
    "pause_menu",
    "recommend_popup",
    "weekly_rewards",
    "points_exchange",
    "team_select",
    "shop",
    "card_select",
    "catalyst_recast",
    "event_dialog",
    "combat",
    "room_pre_interact",
    "room_door_select",
    "room_checkout",
    "tier_select",
    "lobby",
    "todo_hilbert",
    "world_door",
    "unknown",
]

_PROGRESS_RE = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})")
_INT_RE = re.compile(r"\b(\d{1,5})\b")

# 全局防消费/买精力硬拦截词表
_REFILL_BLOCK_WORDS: tuple[str, ...] = (
    "补充精力",
    "精力不足",
    "购买精力",
    "使用晶体",
    "消耗晶体",
    "稳定剂",
    "充值",
)

# 已知门牌标准名称映射（按长词优先匹配）
_DOOR_LABEL_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("首领战斗", ("首领战斗", "首领")),
    ("精英战斗", ("精英战斗", "精英")),
    ("战斗·无尽", ("战斗·无尽", "战斗-无尽", "战斗无尽", "无尽")),
    ("战斗·困难", ("战斗·困难", "战斗-困难", "战斗困难", "斗·困难", "困难")),
    ("补给商店", ("补给商店", "补给", "商店")),
    ("随机事件", ("随机事件", "事件")),
    ("战斗", ("战斗",)),
)

# 三选一卡片文本流派关键词表（用于 smart_damage / smart / smart_survival 融合加权）
_CARD_DAMAGE_KEYWORDS: tuple[str, ...] = (
    "伤害",
    "暴击",
    "爆伤",
    "暴伤",
    "攻击",
    "易伤",
    "破盾",
    "破防",
    "增伤",
    "穿透",
    "终结",
    "处决",
    "连击",
    "倍率",
    "输出",
    "大招",
)
_CARD_SURVIVAL_KEYWORDS: tuple[str, ...] = (
    "护盾",
    "生命",
    "回复",
    "治疗",
    "减伤",
    "化解",
    "闪避",
    "防御",
    "抗性",
    "格挡",
    "免伤",
    "吸血",
    "护甲",
    "韧性",
    "保命",
)
_CARD_CORE_KEYWORDS: tuple[str, ...] = (
    "主控",
    "适配",
    "核心",
    "共鸣",
    "灰姑娘",
    "最终伤害",
    "角色等级",
)


@dataclass(frozen=True)
class HilbertLayout:
    """希尔伯特旅馆 1920×1080 纯客户区布局常量（实拍校准唯一入口）。"""

    # ---------- 顶部与全局通用 ROI ----------
    roi_top_left_title: NormBox = (0.02, 0.02, 0.24, 0.12)       # 左上主标题：希尔伯特旅馆 / 催化剂选择 / 礼宾卡选择 / 纪念品选择 / 商店 / 积分兑换 / 暂停中
    roi_top_center: NormBox = (0.36, 0.02, 0.64, 0.14)           # 顶部居中：退房离店 / 住宿中止 / 获得纪念品 / 请选择1个催化剂进行重塑 / 累计击败
    roi_top_right_stamina: NormBox = (0.85, 0.02, 0.96, 0.09)    # 住宿激励页右上精力（物理隔离 x>0.96 的 + 号）
    roi_top_right_currency: NormBox = (0.84, 0.02, 0.94, 0.09)   # 商店 / 选卡页右上局内货币（入住招待券）
    roi_center_popup: NormBox = (0.28, 0.20, 0.72, 0.68)         # 居中通用弹窗正文区（风险拦截 / 住宿激励 / 推荐搭档 / 战斗失败）
    roi_points_hero: NormBox = (0.07, 0.21, 0.30, 0.62)          # 积分兑换页左侧超大主标题与「积分等级」锚点（免受左上 OSD 干扰）

    # ---------- 通用教程弹窗与通用「已获得 / 获得xxx」弹窗 ----------
    roi_tutorial_title: NormBox = (0.24, 0.11, 0.65, 0.21)       # 希尔伯特旅馆-住宿激励 / 希尔伯特旅馆-会员特权
    roi_tutorial_confirm: NormBox = (0.40, 0.88, 0.60, 0.98)     # 底部居中「确定」按钮（实测 961, 1010）
    tutorial_next_page_pos: tuple[int, int] = (1526, 460)        # 多页教程右侧翻页箭头 `>`
    roi_obtained_title: NormBox = (0.40, 0.02, 0.60, 0.26)       # 「已获得」或「获得纪念品 / 获得礼宾卡 / 获得催化剂」
    roi_obtained_close: NormBox = (0.38, 0.78, 0.62, 0.96)       # 「点击空白处关闭」/「点击空白区域关闭」
    safe_blank_click_pos: tuple[int, int] = (960, 940)           # 安全空白处点击坐标

    # ---------- 待办事项 & 门口大世界 ----------
    roi_todo_tabs: NormBox = (0.14, 0.17, 0.86, 0.27)            # 城中漫游 / 历练 / 希尔伯特旅馆 / 假想实验 / 作战范式
    roi_todo_card: NormBox = (0.14, 0.26, 0.45, 0.78)            # 左侧「希尔伯特旅馆」整张大卡片区域
    roi_todo_card_title: NormBox = (0.16, 0.56, 0.44, 0.68)      # 卡片中下部「希尔伯特旅馆」主标题行（物理隔离左上每周积分 y=356 与左下积分兑换 y=766）
    todo_card_enter_pos: tuple[int, int] = (574, 560)            # 左侧大卡片正中大门传送安全点击点
    roi_interact_prompt: NormBox = (0.46, 0.45, 0.68, 0.65)      # 中央 [F] 交互提示（兼容双行/多行滚轮列表）：希尔伯特旅馆 / 开启战斗 / 开启事件 / 恢复生命值 / 购买 / 退房离店
    roi_quick_interact: NormBox = (0.54, 0.46, 0.62, 0.59)        # 移动中一至两行交互文字，避开浮标、图标和商店页右下角的购买按钮

    # ---------- 旅馆主大厅与红点奖励 ----------
    roi_lobby_left: NormBox = (0.01, 0.14, 0.16, 0.48)           # 左侧：会员特权 / 每周报酬 / Lv.x
    roi_lobby_tiers: NormBox = (0.55, 0.68, 0.98, 0.96)          # 右下三层级钥匙牌：摩登时代 / 窃语与秘辛 / 辉煌岁月
    lobby_weekly_reddot_rect: PixelRect = (135, 260, 230, 325)   # 每周报酬红点区域（实测中心 180,291；严格避开上方会员特权与下方积分兑换）
    lobby_points_reddot_rect: PixelRect = (110, 372, 175, 420)   # 积分兑换红点区域（实测中心 136,395）
    lobby_weekly_click_pos: tuple[int, int] = (128, 314)         # 大厅「每周报酬」入口点击中心
    lobby_points_click_pos: tuple[int, int] = (114, 418)         # 大厅「Lv.x 积分兑换」入口点击中心
    lobby_tier_fallback_pos: tuple[tuple[str, tuple[int, int]], ...] = (
        ("辉煌岁月层级", (1235, 984)),
        ("窃语与秘辛层级", (1520, 910)),
        ("摩登时代层级", (1760, 845)),
    )

    # ---------- 每周报酬 & 积分兑换页 ----------
    roi_weekly_title: NormBox = (0.26, 0.27, 0.46, 0.37)         # 每周报酬标题（实测 676, 346）
    roi_weekly_headers: NormBox = (0.25, 0.34, 0.76, 0.41)       # 6 档顶部门槛数字行（500 / 1000 / 1500 / 2000 / 2500 / 3000）
    roi_weekly_progress: NormBox = (0.78, 0.66, 0.96, 0.80)      # 右下功绩进度 x / 3000
    roi_item_detail_title: NormBox = (0.20, 0.20, 0.42, 0.30)    # 道具详情弹窗标题（误点未解锁奖励格时的安全退出锚点）
    weekly_default_thresholds: tuple[int, ...] = (500, 1000, 1500, 2000, 2500, 3000)
    weekly_col_x0: int = 520                                     # 6 档列起始 x（实测 520..1390，步长 147）
    weekly_col_step: int = 147
    weekly_col_width: int = 135
    weekly_header_y: tuple[int, int] = (380, 408)                # 顶部金色达成标题条
    weekly_body_y: tuple[int, int] = (420, 520)                  # 物品区（已领有绿色对勾）
    weekly_click_y: int = 495                                    # 单档点击领取 y
    weekly_close_pos: tuple[int, int] = (960, 180)               # 每周报酬浮层安全空白处关闭

    points_slot_x0: int = 131                                    # 积分兑换底部 11 格横条首格 x0（实测 131..280，步长 144）
    points_slot_step: int = 144
    points_slot_width: int = 149
    points_body_y: tuple[int, int] = (758, 909)                  # 卡片主体（已领带绿色对勾）
    points_bar_y: tuple[int, int] = (913, 941)                   # 底部等级金条（达成亮金）
    points_click_y: int = 833                                    # 卡片点击中心 y
    points_slot_count: int = 11

    # ---------- 层级难度页 & 编队页 & 推荐搭档 ----------
    top_right_back_pos: tuple[int, int] = (1851, 62)             # 右上角返回箭头（层级页/积分兑换页 Esc 无效，必须点此返回！）
    roi_tier_right_info: NormBox = (0.72, 0.08, 0.98, 0.36)      # 右侧难度详情（辉煌岁月层级 / 难度 II / 推荐队伍等级）
    roi_tier_bottom_action: NormBox = (0.75, 0.87, 0.96, 0.96)   # 右下大按钮：配置阵容 / 登记入住（实测 1638, 988）
    tier_diff_centers: tuple[tuple[int, int], ...] = (           # 底部难度 I ~ V 卡片中心（实测步长 290px）
        (160, 980),
        (450, 980),
        (740, 980),
        (1030, 980),
        (1320, 980),
    )
    roi_team_tabs: NormBox = (0.04, 0.02, 0.30, 0.10)            # 编队页顶部：选择角色 / 搭档预览
    roi_team_recommend_btn: NormBox = (0.82, 0.71, 0.96, 0.78)   # 编队页「推荐搭档」按钮（实测 1701, 808）
    roi_team_checkin_btn: NormBox = (0.82, 0.87, 0.98, 0.96)     # 编队页右下「登记入住」（实测 1712, 989）
    roi_rec_popup_title: NormBox = (0.20, 0.18, 0.36, 0.28)      # 推荐搭档弹窗标题（实测 518, 254）
    rec_row_ys: tuple[int, int, int] = (395, 547, 699)           # 推荐搭档 3 行中心 y
    rec_helper_xs: tuple[int, int, int] = (822, 922, 1018)       # 每行 3 个协战头像中心 x（彩色=已拥有，灰白=未拥有）
    rec_apply_x: int = 1205                                      # 每行右侧「应用」按钮中心 x

    # ---------- 局内左侧 HUD 与战斗判定 ----------
    roi_run_hud: NormBox = (0.01, 0.06, 0.20, 0.35)              # 局内左上：Esc / 进度 x/12 / 货币 / 层级 / 当前任务目标
    roi_door_task: NormBox = (0.028, 0.259, 0.178, 0.303)         # 选门任务单行，避开上方层级与下方可选奖励
    roi_combat_obj: NormBox = (0.01, 0.21, 0.20, 0.31)           # 战斗左侧目标：击败所有敌人: x/y / 限时击败更多的敌人 / 击败xxx
    roi_combat_hints: NormBox = (0.89, 0.43, 1.00, 0.63)         # 战斗右侧：简化模式 / 锁定 / 化解 / 闪避 Shift
    roi_combat_top: NormBox = (0.40, 0.01, 0.60, 0.19)           # 战斗顶部：倒计时 / 累计击败 / Boss 名称
    roi_combat_start: NormBox = (0.32, 0.19, 0.68, 0.43)         # 自动开战时中央短暂显示「战斗开始」
    roi_explore_br: NormBox = (0.89, 0.84, 0.99, 0.99)           # 脱战探索右下键位：跳跃 / 冲刺 / 缓行

    # ---------- 选卡三选一 & 催化剂重塑 ----------
    card_centers_x: tuple[int, int, int] = (505, 960, 1418)      # 三选一卡片中心 x
    # 避开中下部文案区的蓝色 [持续]/[燃烧] 等词条超链接（y≈470~680），统一点击卡片上方徽章图标安全区
    card_click_y: int = 330                                      # 三选一卡片安全点击 y（顶部图标区）
    roi_card_texts: NormBox = (0.14, 0.24, 0.86, 0.74)           # 三选一卡片名称与描述文本扫描区
    roi_card_confirm: NormBox = (0.80, 0.87, 0.98, 0.96)         # 右下「确认」/「[F] 确认」按钮（实测 1717, 988）
    recast_card_pos: tuple[int, int] = (752, 340)                # 催化剂重塑左侧卡片顶部安全点击兜底

    # ---------- 随机事件 ----------
    roi_event_dialog: NormBox = (0.28, 0.75, 0.74, 0.96)         # 底部对话栏（说话人 + 台词）
    roi_event_choices: NormBox = (0.64, 0.40, 0.86, 0.68)        # 右侧对话选项框（如 躲在窗帘后 / 钻进床底）
    event_advance_pos: tuple[int, int] = (960, 860)              # 推进对话安全点击点

    # ---------- 补给商店 ----------
    roi_shop_list: NormBox = (0.01, 0.10, 0.67, 0.93)            # 左侧商品列表，覆盖全部七列，避开右侧详情
    roi_shop_detail: NormBox = (0.71, 0.11, 0.98, 0.72)          # 右侧详情标题与效果说明区
    roi_shop_title_item: NormBox = (0.72, 0.126, 0.905, 0.198)  # 只复核选中商品名，跳过长说明
    roi_shop_detail_price: NormBox = (0.78, 0.81, 0.92, 0.87)    # 右侧详情下方价格或「已售罄」
    roi_shop_buy_btn: NormBox = (0.76, 0.88, 0.96, 0.96)         # 右下「购买」按钮（实测 1663, 988）
    # 首屏可见的完整商品格。礼宾卡多于七张时会占用第三行。
    shop_row_ys: tuple[int, int, int] = (270, 540, 815)
    shop_col_xs: tuple[int, ...] = (122, 296, 470, 644, 818, 992, 1166)

    # ---------- 寻门、房间信标与住宿激励 ----------
    # 上沿扩至 y=0.02 以覆盖贴门卡边时门牌升至极顶部（实测 y≈0.037..0.079），左右避开左上 HUD 与右上 [B]
    roi_world_markers: NormBox = (0.18, 0.02, 0.88, 0.58)        # 视野中景与近距门牌/沙漏/事件/住宿激励/退房离店浮标区
    roi_shop_beacon: NormBox = (0.00, 0.01, 0.97, 0.56)         # 进补给房时商人可能与左上角的楼层、任务文字重叠
    roi_shop_title: NormBox = (0.02, 0.015, 0.135, 0.08)        # 开店动画左上角「商店」，出现即停止连按
    roi_gold_door_scan: NormBox = (0.12, 0.22, 0.88, 0.66)       # 远距纯视觉金光门洞检测区
    roi_incentive_buttons: NormBox = (0.22, 0.64, 0.78, 0.76)    # 住宿激励底部：放弃 / 单倍领取 / 双倍领取

    # ---------- 暂停菜单 & 结算确认弹窗 & 总战报结算页 ----------
    roi_pause_buttons: NormBox = (0.02, 0.70, 0.22, 0.96)        # 暂停左下：继续 / 保留进度 / 退出战斗
    roi_pause_unstuck: NormBox = (0.86, 0.87, 0.98, 0.96)        # 暂停右下：脱离卡死
    roi_settle_buttons: NormBox = (0.20, 0.62, 0.80, 0.92)       # 客房寻珍「是否结算?」底部：取消 / 确认
    roi_result_buttons: NormBox = (0.30, 0.87, 0.70, 0.96)       # 退房离店 / 住宿中止底部：退出 / 重新挑战


DEFAULT_LAYOUT = HilbertLayout()


@dataclass(frozen=True)
class PageStatus:
    """希尔伯特旅馆页面状态识别结果。"""

    page: HilbertPage
    reason: str
    hits: tuple[str, ...] = ()


@dataclass(frozen=True)
class DoorMarker:
    """视野内检测到的门牌或房间目标浮标。"""

    kind: str
    raw_text: str
    center: tuple[int, int]
    confidence: float


@dataclass(frozen=True)
class NearPortal:
    """临门近距金光门洞检测结果（用于一门之隔、边缘半入镜金门或门牌飞出屏幕顶时的纯视觉伺服穿门）。"""

    x0_norm: float
    x1_norm: float
    cx_norm: float
    bottom_y_norm: float
    area: int
    is_close_giant: bool    # True=贴脸巨型金门/边缘半入镜金门，False=正前方中近门洞
    edge_side: str = ""     # "" | "left"（左边缘半入镜需左转）| "right"（右边缘半入镜需右转）


@dataclass(frozen=True)
class ShopSlotItem:
    """商店左侧网格中的单个商品。"""

    category: str           # "催化剂" | "礼宾卡" | "纪念品"
    row: int
    col: int
    center: tuple[int, int]
    price: int
    sold_out: bool
    name: str = ""
    rarity: str = "未知"    # "金" | "紫" | "蓝" | "未知"
    rarity_tier: int = 0    # 3=金, 2=紫, 1=蓝, 0=未知
    level: int | None = None  # 催化剂的独立等级，不能用售价推算


def _safe_crop(image: np.ndarray, rect: PixelRect) -> np.ndarray:
    h, w = image.shape[:2]
    x0 = max(0, min(w - 1, int(rect[0])))
    y0 = max(0, min(h - 1, int(rect[1])))
    x1 = max(x0 + 1, min(w, int(rect[2])))
    y1 = max(y0 + 1, min(h, int(rect[3])))
    return np.ascontiguousarray(image[y0:y1, x0:x1])


def _normalize_door_kind(text: str) -> str | None:
    """将 OCR 门牌文本归一化为标准房型名称，过滤掉「钩索」等干扰词。"""
    clean = str(text or "").strip().replace(" ", "")
    if not clean or any(word in clean for word in ("钩索", "交互", "房间", "开启")):
        return None
    for std_name, aliases in _DOOR_LABEL_ALIASES:
        for alias in aliases:
            if alias in clean:
                return std_name
    return None


def has_refill_risk(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> bool:
    """全局防消费硬拦截：检测弹窗正文是否出现补充精力/购买精力/晶体/充值提示。"""
    lines = ocr.read(image, roi=layout.roi_center_popup)
    return find_text(lines, _REFILL_BLOCK_WORDS, min_confidence=0.70) is not None


def parse_room_progress(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> tuple[int, int] | None:
    """解析局内左上角 `进度 x/12`，返回 `(current, total)`。"""
    return _parse_room_progress_from_lines(ocr.read(image, roi=layout.roi_run_hud))


def parse_run_currency(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    roi: NormBox | None = None,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> int | None:
    """解析局内货币（入住招待券）余额。"""
    lines = ocr.read(image, roi=roi or layout.roi_top_right_currency)
    for ln in lines:
        if ln.confidence < 0.65 or "/" in ln.text:
            continue
        m = _INT_RE.search(ln.text.replace(",", "").strip())
        if m:
            return int(m.group(1))
    return None


def parse_incentive_stamina(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> tuple[int, int] | None:
    """只读解析住宿激励弹窗右上角精力余量（严格物理避开最右侧 + 号）。"""
    return parse_stamina(ocr.read(image, roi=layout.roi_top_right_stamina))


def is_hilbert_combat(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> bool:
    """判断是否处于希尔伯特旅馆战斗中（兼容普通/精英/无尽/首领四种战斗 HUD）。"""
    # 若右下角出现探索键位（跳跃/冲刺/缓行）说明处于脱战探索态，直接排除
    br_lines = ocr.read(image, roi=layout.roi_explore_br)
    if find_text(br_lines, ["跳跃", "缓行"], min_confidence=0.70) is not None:
        return False

    obj_lines = ocr.read(image, roi=layout.roi_combat_obj)
    for ln in obj_lines:
        if ln.confidence < 0.65:
            continue
        txt = ln.text.strip()
        if "限时击败" in txt or "击败所有敌人" in txt or txt.startswith("击败"):
            return True

    hints = ocr.read(image, roi=layout.roi_combat_hints)
    has_simple = find_text(hints, ["简化模式"], min_confidence=0.65) is not None
    has_lock = find_text(hints, ["锁定"], min_confidence=0.65) is not None
    has_dodge = find_text(hints, ["闪避", "化解"], min_confidence=0.65) is not None
    return (has_simple and (has_lock or has_dodge)) or (has_lock and has_dodge)


def is_hilbert_simplified(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> bool:
    """判断旅馆战斗右侧提示栏是否开启了官方「简化模式」。"""
    hints = ocr.read(image, roi=layout.roi_combat_hints)
    return find_text(hints, ["简化模式", "简化"], min_confidence=0.65) is not None


def detect_hilbert_defend_prompt(image: np.ndarray, ocr: OcrEngine) -> str | None:
    """复用历练的子弹时间应对检测（红光闪避 / 黄光化解）。"""
    return find_defend_prompt(image, ocr)


_INTERACT_PROMPT_TARGETS: tuple[str, ...] = (
    "退房离店",
    "开启战斗",
    "开启事件",
    "恢复生命值",
    "购买",
    "希尔伯特旅馆",
    "住宿激励",
    "领取奖励",
    "开启宝箱",
    "领取",
)


@dataclass(frozen=True)
class InteractPromptOption:
    """中央 `[F]` 交互提示单行选项（支持多行滚轮列表与当前选中态判定）。"""

    label: str
    selected: bool
    score: float
    center: tuple[int, int]


def _score_interact_row(image: np.ndarray, box) -> float:
    """按 1080p 等比例缩放评估单行 `[F]` 交互项的金框高亮与左侧 `[F]` 白标强度。"""
    if image is None or image.size == 0 or not box:
        return 0.0
    h, w = image.shape[:2]
    scale = max(0.25, h / 1080.0)
    xs = [float(p[0]) for p in box]
    ys = [float(p[1]) for p in box]
    rx0, ry0, rx1, ry1 = int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))

    x0 = max(0, int(round(rx0 - 80.0 * scale)))
    x1 = min(w, int(round(rx1 + 120.0 * scale)))
    y0 = max(0, int(round(ry0 - 20.0 * scale)))
    y1 = min(h, int(round(ry1 + 20.0 * scale)))
    if x1 <= x0 or y1 <= y0:
        return 0.0

    crop = image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gold = (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 110)
    gold_ratio = float(np.mean(gold))

    strip_h = max(1, min(hsv.shape[0] // 2, int(round(8.0 * scale))))
    top_strip = hsv[:strip_h, :, :]
    bot_strip = hsv[-strip_h:, :, :]
    border_mask = np.concatenate(
        [
            (top_strip[:, :, 0] >= 14) & (top_strip[:, :, 0] <= 34) & (top_strip[:, :, 1] >= 40) & (top_strip[:, :, 2] >= 100),
            (bot_strip[:, :, 0] >= 14) & (bot_strip[:, :, 0] <= 34) & (bot_strip[:, :, 1] >= 40) & (bot_strip[:, :, 2] >= 100),
        ],
        axis=0,
    )
    border_gold = float(np.mean(border_mask))

    lx0 = max(0, int(round(rx0 - 175.0 * scale)))
    lx1 = min(w, int(round(rx0 - 85.0 * scale)))
    f_white = 0.0
    if lx1 > lx0:
        lcrop = image[y0:y1, lx0:lx1]
        lhsv = cv2.cvtColor(lcrop, cv2.COLOR_BGR2HSV)
        f_white = float(np.mean((lhsv[:, :, 2] >= 160) & (lhsv[:, :, 1] <= 45)))

    return border_gold * 3.0 + gold_ratio * 2.0 + f_white * 20.0


def parse_interact_prompt_options(
    lines,
    image: np.ndarray | None = None,
) -> list[InteractPromptOption]:
    """解析 `[F]` 交互列表中的所有有效项，并在多行时通过金框/白标信号标记选中项。"""
    matched: list[tuple[str, float, tuple[int, int], object]] = []
    seen: set[str] = set()
    for ln in lines or ():
        if getattr(ln, "confidence", 0.0) < 0.68:
            continue
        text = str(getattr(ln, "text", "") or "").strip()
        if not text:
            continue
        label = next((t for t in _INTERACT_PROMPT_TARGETS if t in text), None)
        if label is None or label in seen:
            continue
        seen.add(label)
        box = getattr(ln, "box", None)
        score = _score_interact_row(image, box) if (image is not None and box is not None) else 0.0
        matched.append((label, score, ln.center, box))

    # 按垂直位置（自上而下）排列
    matched.sort(key=lambda item: item[2][1])
    if not matched:
        return []
    if len(matched) == 1:
        lbl, sc, ctr, _ = matched[0]
        return [InteractPromptOption(label=lbl, selected=True, score=sc, center=ctr)]

    scores = sorted((item[1] for item in matched), reverse=True)
    best_score, runner_up = scores[0], scores[1]
    clear_winner = image is not None and best_score >= 0.15 and best_score > runner_up + 0.05
    best_idx = max(range(len(matched)), key=lambda i: matched[i][1]) if clear_winner else -1
    return [
        InteractPromptOption(label=lbl, selected=(i == best_idx), score=sc, center=ctr)
        for i, (lbl, sc, ctr, _) in enumerate(matched)
    ]


def find_interact_prompt_options(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> list[InteractPromptOption]:
    """扫描中央 `[F]` 交互列表并返回所有选项及其选中状态（兼容单行与滚轮多行列表）。"""
    lines = ocr.read(image, roi=layout.roi_interact_prompt)
    return parse_interact_prompt_options(lines, image)


def find_quick_interact_options(
    image: np.ndarray, ocr: OcrEngine, *, layout: HilbertLayout = DEFAULT_LAYOUT,
) -> list[InteractPromptOption]:
    """移动中只认交互栏的文字，每帧重读，使用原画面判断哪一行高亮。"""
    lines = ocr.read(image, roi=layout.roi_quick_interact, use_cache=False)
    return parse_interact_prompt_options(lines, image)


def find_interact_prompt(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> str | None:
    """检测画面中央 `[F]` 交互栏当前选中项文案；多行时优先返回高亮选中项，严格忽略「钩索」。"""
    options = find_interact_prompt_options(image, ocr, layout=layout)
    if not options:
        return None
    selected = next((o for o in options if o.selected), None)
    if selected is not None:
        return selected.label
    labels = {o.label for o in options}
    for target in _INTERACT_PROMPT_TARGETS:
        if target in labels:
            return target
    return None


def has_door_task(lines, *, min_confidence: float = 0.65) -> bool:
    """仅匹配左上任务文字。缩放后「一」常被识别为间隔号，或把整句拆成两行。"""
    return find_text(lines, ("选择一扇门", "扇门进入下"), min_confidence=min_confidence) is not None


def is_still_door_select(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> bool:
    """先读选门任务单行，文字偏移或被遮挡时再复核完整任务栏。"""
    if image is None or image.size == 0:
        return False
    if isinstance(ocr, OcrEngine):
        if has_door_task(ocr.read(image, roi=layout.roi_door_task, use_cache=False)):
            return True
        hud = ocr.read(image, roi=layout.roi_run_hud, use_cache=False, scale=0.75)
    else:
        hud = ocr.read(image, roi=layout.roi_run_hud)
    return has_door_task(hud)


def is_still_pre_interact(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> bool:
    """交互前热路径轻量保活检查：仅扫描左上小 ROI 判断是否仍处于「与目标交互后...」。"""
    if image is None or image.size == 0:
        return False
    if isinstance(ocr, OcrEngine):
        hud = ocr.read(image, roi=layout.roi_run_hud, use_cache=False, scale=0.75)
    else:
        hud = ocr.read(image, roi=layout.roi_run_hud)
    return find_text(hud, ["与目标交互后开启战斗", "与目标交互后进行随机事件", "与目标交互"], min_confidence=0.65) is not None


def find_door_labels(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> list[DoorMarker]:
    """在视野中景全分辨率识别所有开着的门牌文字标签，自动过滤「钩索」等干扰（严禁降采样漏读远处小字门牌）。"""
    if isinstance(ocr, OcrEngine):
        lines = ocr.read(image, roi=layout.roi_world_markers, use_cache=False)
    else:
        lines = ocr.read(image, roi=layout.roi_world_markers)
    markers: list[DoorMarker] = []
    for ln in lines:
        if ln.confidence < 0.65:
            continue
        kind = _normalize_door_kind(ln.text)
        if kind is None:
            continue
        markers.append(
            DoorMarker(
                kind=kind,
                raw_text=ln.text.strip(),
                center=ln.center,
                confidence=ln.confidence,
            )
        )
    return markers


def find_world_beacon(
    image: np.ndarray,
    ocr: OcrEngine,
    targets: tuple[str, ...] | list[str],
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
    min_confidence: float = 0.65,
) -> MatchResult | None:
    """在视野中景全分辨率定位指定 3D 文字浮标（如「退房离店」「住宿激励」「补给商店」「随机事件」「战斗」）。"""
    if isinstance(ocr, OcrEngine):
        lines = ocr.read(image, roi=layout.roi_world_markers, use_cache=False)
    else:
        lines = ocr.read(image, roi=layout.roi_world_markers)
    return find_text(lines, list(targets), min_confidence=min_confidence)


def find_supply_merchant(
    image: np.ndarray, ocr: OcrEngine, *, layout: HilbertLayout = DEFAULT_LAYOUT,
    heal_fallback: bool = False,
) -> MatchResult | None:
    """优先定位商人，可复用同一次识别寻找蛋糕桌。边缘残字只用于转向。"""
    lines = ocr.read(image, roi=layout.roi_shop_beacon, use_cache=False)
    merchant = find_text(lines, "补给商店", min_confidence=0.65)
    if merchant is not None:
        return merchant
    width = image.shape[1]
    edge = [ln for ln in lines if ln.center[0] < width * 0.20 or ln.center[0] > width * 0.88]
    partial = find_text(edge, "商店", min_confidence=0.78)
    if partial is not None or not heal_fallback:
        return partial
    return find_text(lines, "恢复生命值", min_confidence=0.68)


def _adaptive_gold_thresholds(hsv: np.ndarray) -> dict[str, int]:
    """根据帧内亮度分位数做受控限幅自适应微调，兼顾 Win11 Auto-HDR 抬黑洗白与偏暗画质。"""
    v_ch = hsv[:, :, 2]
    v_sample = v_ch[::4, ::4] if (v_ch.shape[0] >= 32 and v_ch.shape[1] >= 32) else v_ch
    v_p15 = float(np.percentile(v_sample, 15))
    v_p50 = float(np.percentile(v_sample, 50))
    v_p90 = float(np.percentile(v_sample, 90))

    # HDR 抬黑/洗白补偿（仅在暗部基线明显高于 32 时启用，严格限幅防止放宽过度）
    hdr_lift = max(0.0, min(50.0, v_p15 - 32.0))
    s_drop = int(round(min(22.0, hdr_lift * 0.44)))

    dark_v_max = int(round(85.0 + hdr_lift * 0.92))
    dark_soft_v_max = int(round(95.0 + hdr_lift * 0.92))
    if v_p50 > 85.0:
        dark_v_max = min(dark_v_max, int(round(v_p50 + 25.0)))
        dark_soft_v_max = min(dark_soft_v_max, int(round(v_p50 + 35.0)))
    dark_v_max = max(85, min(132, dark_v_max))
    dark_soft_v_max = max(95, min(142, dark_soft_v_max))

    # 低亮度画质补偿（排除大面积纯暗合成基准图 v_p90 < 60）
    dim_drop = 0
    if v_p15 < 35.0 and 60.0 <= v_p90 < 155.0:
        dim_drop = max(0, min(32, int(round((155.0 - v_p90) * 0.85))))

    return {
        "blob_s_min": max(34, 55 - s_drop),
        "blob_v_min": max(142, 175 - dim_drop),
        "mist_s_min": max(30, 48 - s_drop),
        "mist_v_min": max(118, 145 - int(round(dim_drop * 0.8))),
        "rich_s_min": max(58, 85 - s_drop),
        "rich_v_min": max(128, 155 - int(round(dim_drop * 0.8))),
        "edge_s_min": max(26, 42 - s_drop),
        "edge_v_min": max(72, 85 - int(round(dim_drop * 0.4))),
        "bright_s_min": max(26, 40 - s_drop),
        "bright_v_min": max(175, 205 - dim_drop),
        "dark_v_max": dark_v_max,
        "dark_soft_v_max": dark_soft_v_max,
    }


def find_golden_door_blobs(
    image: np.ndarray,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> list[tuple[int, int, int]]:
    """纯像素远距信标：检测视野中亮金色光幕门洞（零 OCR 开销），按面积降序返回 `[(area, cx, cy), ...]`。"""
    if image is None or image.size == 0 or image.ndim < 3:
        return []
    h, w = image.shape[:2]
    x0 = max(0, int(round(layout.roi_gold_door_scan[0] * w)))
    y0 = max(0, int(round(layout.roi_gold_door_scan[1] * h)))
    x1 = min(w, int(round(layout.roi_gold_door_scan[2] * w)))
    y1 = min(h, int(round(layout.roi_gold_door_scan[3] * h)))
    if x1 <= x0 or y1 <= y0:
        return []

    sub = image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    thr = _adaptive_gold_thresholds(hsv)
    # 暖金高亮流体门幕特征（严格保持 H>=16 隔绝淡黄棋盘地砖与角色火焰橙红长发 H<14）
    mask = (
        (hsv[:, :, 0] >= 16)
        & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] >= thr["blob_s_min"])
        & (hsv[:, :, 1] <= 215)
        & (hsv[:, :, 2] >= thr["blob_v_min"])
    ).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    num, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs: list[tuple[int, int, int]] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 240 or area > 45000 or bh < 24:
            continue
        aspect = bw / max(1, bh)
        if not (0.18 <= aspect <= 1.35):
            continue
        cx = x0 + int(round(float(centroids[i][0])))
        cy = y0 + int(round(float(centroids[i][1])))
        # 过滤画面中下偏左的角色主控火焰发丝区（越肩视角角色位于 x≈0.20..0.46, y>0.46）
        if 0.18 * w <= cx <= 0.46 * w and cy >= 0.48 * h:
            continue
        blobs.append((area, cx, cy))
    blobs.sort(key=lambda item: item[0], reverse=True)
    return blobs


def find_blue_checkout_portal(
    image: np.ndarray,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> tuple[int, int] | None:
    """纯像素检测 12/12 终局大厅中远距的淡蓝/蓝紫色「退房离店」传送门矩形。

    当首领战在大型圆厅边缘结束时，3D 浮标文字「退房离店」「住宿激励」往往因距离过远而暂未渲染；
    该检测器直接定位淡蓝发光门洞中心 ``(cx, cy)``，按分辨率 ``h/1080`` 自适应缩放（兼容 1080p/2K/4K）。
    """
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    if h < 120 or w < 160:
        return None
    s = h / 1080.0
    x0, y0, x1, y1 = int(w * 0.025), int(h * 0.24), int(w * 0.975), int(h * 0.64)
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 大厅边缘实测远门的饱和度、亮度中位数约 66、149。保留低亮蓝紫色，
    # 再用连通区域的覆盖率排除角色发丝、零散反光及横向的激励宝箱。
    mask = cv2.inRange(hsv, (100, 38, 128), (140, 255, 255))
    k = max(3, int(round(7 * s)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    min_area = max(80, int(round(250 * s * s)))
    best: tuple[int, int, int] | None = None
    for i in range(1, num):
        bx, by, bw, bh, area = stats[i]
        if area < min_area or bw <= 0:
            continue
        if not (1.15 * bw <= bh <= 4.5 * bw) or area < 0.45 * bw * bh:
            continue
        if x0 + bx + bw // 2 < 0.20 * w and y0 + by + bh // 2 < 0.35 * h:
            continue
        # 蓝发也会形成纵向色块，门内应有一部分亮纹，不能只靠闭运算拼出的轮廓。
        patch = hsv[by:by + bh, bx:bx + bw]
        if cv2.countNonZero(cv2.inRange(patch, (100, 25, 160), (140, 255, 255))) < 0.08 * bw * bh:
            continue
        if best is None or area > best[0]:
            best = (int(area), int(x0 + bx + bw // 2), int(y0 + by + bh // 2))
    return (best[1], best[2]) if best is not None else None


_PORTAL_CLOSE_FULL = np.ones((15, 25), np.uint8)
_PORTAL_CLOSE_HALF = np.ones((7, 13), np.uint8)


def detect_near_golden_portal(
    image: np.ndarray,
    *,
    allow_mid_front: bool = False,
) -> NearPortal | None:
    """纯像素检测眼前近距金光门洞（底部金雾门槛 + 上腔深暗门内腔 + 门框/顶弧金光校验）。

    - 默认模式（``allow_mid_front=False``）：仅检出「贴脸巨型门洞」（底部金雾门槛下沉至 y>=0.78、
      面积大、门洞上腔深暗且具备门框/顶弧金光特征，兼容透过半透明金门看到下个房间地板及单侧
      外开门扇遮挡一侧门框的实机画面），用于一门之隔救援；
    - ``allow_mid_front=True``（刚走近目标门且门牌飞出屏幕顶时启用）：额外匹配正前方中近门洞
      （门槛位于屏幕中下 x∈[0.24..0.62], y∈[0.45..0.72] 且正上方暗门内腔 dark>=0.88），防止掉头追远门。
    """
    if image is None or image.size == 0 or image.ndim < 3:
        return None
    # 1080p+ 画面按 2× 步长零拷贝下采样至 ~960×540（所有面积与边界按比例自动折算回 1920×1080，提速 4~5 倍且精度等价）
    if image.shape[0] >= 720 and image.shape[1] >= 1280:
        work = image[::2, ::2]
        close_kernel = _PORTAL_CLOSE_HALF
        rim_min = 12
        rim_pad = 7
    else:
        work = image
        close_kernel = _PORTAL_CLOSE_FULL
        rim_min = 24
        rim_pad = 14
    h, w = work.shape[:2]
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    thr = _adaptive_gold_thresholds(hsv)
    # 实机底部金雾 H≈16..34、高饱和 S≈120..155；淡黄棋盘地砖仅 H≈13..14、S≈66..70，保持 H>=15 彻底隔绝地砖
    mist = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 35)
        & (hsv[:, :, 1] >= thr["mist_s_min"])
        & (hsv[:, :, 1] <= 210)
        & (hsv[:, :, 2] >= thr["mist_v_min"])
    ).astype(np.uint8)
    rich_gold_mist = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 35)
        & (hsv[:, :, 1] >= thr["rich_s_min"])
        & (hsv[:, :, 1] <= 215)
        & (hsv[:, :, 2] >= thr["rich_v_min"])
    )
    edge_gold = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 36)
        & (hsv[:, :, 1] >= thr["edge_s_min"])
        & (hsv[:, :, 1] <= 220)
        & (hsv[:, :, 2] >= thr["edge_v_min"])
    ).astype(np.uint8)
    dark = (hsv[:, :, 2] <= thr["dark_v_max"]).astype(np.uint8)
    dark_soft = (hsv[:, :, 2] <= thr["dark_soft_v_max"]).astype(np.uint8)

    y_start = int(round(0.42 * h))
    y_end = int(round(0.98 * h))
    x_start = int(round(0.14 * w))
    x_end = int(round(0.92 * w))
    sub = cv2.morphologyEx(mist[y_start:y_end, x_start:x_end], cv2.MORPH_CLOSE, close_kernel)
    num, _, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)

    scale = (1920.0 * 1080.0) / max(1.0, float(w * h))
    best_giant: NearPortal | None = None
    best_mid: NearPortal | None = None

    for i in range(1, num):
        area_px = int(stats[i, cv2.CC_STAT_AREA])
        ref_area = int(round(area_px * scale))
        bx = x_start + int(stats[i, cv2.CC_STAT_LEFT])
        by = y_start + int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if ref_area < 4000 or bw < int(0.06 * w):
            continue

        # 若连通域本身是高大 U/L 形连体金门（左右金边与底部门槛连成一体），且顶到裁剪上沿 y_start，
        # 暗内腔上沿需向上回溯至 0.12*h 以覆盖真正门洞上腔；否则位于连体框中上部
        if bh >= int(0.32 * h):
            iy0 = max(int(0.10 * h), by - int(0.24 * h)) if by <= int(0.46 * h) else (by + int(bh * 0.12))
            iy1 = min(by + int(bh * 0.62), int(0.78 * h))
        else:
            cav_h = max(int(0.18 * h), min(int(0.56 * h), int(bw * 1.55)))
            iy1 = max(int(0.08 * h), by - int(0.015 * h))
            iy0 = max(int(0.04 * h), iy1 - cav_h)
        ix0 = bx + int(bw * 0.14)
        ix1 = bx + int(bw * 0.86)
        if iy1 - iy0 < int(0.07 * h) or ix1 - ix0 < int(0.03 * w):
            continue

        dark_r = float(dark[iy0:iy1, ix0:ix1].mean())
        # 半透明贴脸金门下半部可能透出下一房间的棕色木地板，额外计算门洞上腔（上方 48%）的深暗度
        upper_iy1 = iy0 + max(int(0.06 * h), int((iy1 - iy0) * 0.48))
        upper_dark_r = float(dark_soft[iy0:upper_iy1, ix0:ix1].mean())
        if dark_r < 0.50 and upper_dark_r < 0.78:
            continue

        rim_w = max(rim_min, int(bw * 0.22))
        lr = float(edge_gold[iy0:iy1, max(0, bx - rim_pad):min(w, bx + rim_w)].mean())
        rr = float(edge_gold[iy0:iy1, max(0, bx + bw - rim_w):min(w, bx + bw + rim_pad)].mean())
        # 底部金雾向门外流淌会宽于门框，因此额外检查门洞宽域内的垂直金光门框柱（单列竖向贯通占比）
        jamb_y0 = max(int(0.08 * h), iy0 - int(0.14 * h))
        jamb_strip = edge_gold[jamb_y0:iy1, bx:min(w, bx + bw)]
        max_jamb_col = float(jamb_strip.mean(axis=0).max()) if jamb_strip.size > 0 else 0.0
        rich_gold_px = int(round(int(np.count_nonzero(rich_gold_mist[by:by + bh, bx:bx + bw])) * scale))

        x0_n = bx / float(w)
        x1_n = (bx + bw) / float(w)
        cx_n = (x0_n + x1_n) * 0.5
        by_n = by / float(h)
        bot_y_n = (by + bh) / float(h)

        # 1) 贴脸巨型门洞：门槛下沿落至屏幕底部 y>=0.78；
        #    双侧金边俱全（全开正面）或高饱和金雾(S>=85) + 上腔深暗 + 垂直金光门框柱（兼容透视下房地板与门扇半遮挡）
        has_dual_rim = dark_r >= 0.78 and min(lr, rr) >= 0.10
        has_semi_open_rim = upper_dark_r >= 0.80 and rich_gold_px >= 12000 and max_jamb_col >= 0.35
        if ref_area >= 18000 and bw >= int(0.14 * w) and bot_y_n >= 0.78 and (has_dual_rim or has_semi_open_rim):
            cand = NearPortal(
                x0_norm=x0_n,
                x1_norm=x1_n,
                cx_norm=cx_n,
                bottom_y_norm=bot_y_n,
                area=ref_area,
                is_close_giant=True,
            )
            if best_giant is None or cand.area > best_giant.area:
                best_giant = cand
            continue

        # 2) 正前方中近门洞（仅在刚走近目标门且门牌刚飞出顶时允许接管）
        if (
            allow_mid_front
            and dark_r >= 0.88
            and ref_area >= 4500
            and 0.24 <= cx_n <= 0.62
            and 0.45 <= by_n <= 0.72
            and (x1_n - x0_n) <= 0.22
        ):
            cand = NearPortal(
                x0_norm=x0_n,
                x1_norm=x1_n,
                cx_norm=cx_n,
                bottom_y_norm=(by + bh) / float(h),
                area=ref_area,
                is_close_giant=False,
            )
            if best_mid is None or cand.area > best_mid.area:
                best_mid = cand

    if best_giant is not None:
        return best_giant

    # 1.5) 左右屏幕边缘半入镜贴脸金门检测（专治图 2 / 图 5：整扇门在人物左手或右手边缘，向左/右转即可直接进门！）
    # 严格保持 H>=15 过滤淡黄棋盘地砖反光，同时用底部门槛高饱和金雾 + 上方暗门腔 + 上缘金弧三锁校验
    mist_edge = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] >= thr["mist_s_min"])
        & (hsv[:, :, 1] <= 210)
        & (hsv[:, :, 2] >= max(122, thr["mist_v_min"] + 5))
    ).astype(np.uint8)
    dark_edge = (hsv[:, :, 2] <= thr["dark_soft_v_max"]).astype(np.uint8)
    ey0, ey1 = int(round(0.52 * h)), int(round(0.91 * h))

    # 检查左边缘半入镜金门（x=1%..29%）
    bright_gold = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] >= thr["bright_s_min"])
        & (hsv[:, :, 2] >= thr["bright_v_min"])
    )
    lx0, lx1 = int(round(0.01 * w)), int(round(0.29 * w))
    sub_l = cv2.morphologyEx(mist_edge[ey0:ey1, lx0:lx1], cv2.MORPH_CLOSE, close_kernel)
    nl, _, stl, _ = cv2.connectedComponentsWithStats(sub_l, connectivity=8)
    for i in range(1, nl):
        ref_a = int(round(int(stl[i, cv2.CC_STAT_AREA]) * scale))
        bx = lx0 + int(stl[i, cv2.CC_STAT_LEFT])
        by = ey0 + int(stl[i, cv2.CC_STAT_TOP])
        bw = int(stl[i, cv2.CC_STAT_WIDTH])
        bh = int(stl[i, cv2.CC_STAT_HEIGHT])
        if ref_a < 18000 or bw < int(0.11 * w):
            continue
        core_px = int(round(int(np.count_nonzero(bright_gold[by:by + bh, bx:bx + bw])) * scale))
        if core_px < 2500:
            continue
        iy0, iy1 = max(int(0.06 * h), by - int(0.38 * h)), max(int(0.15 * h), by - int(0.02 * h))
        dr = float(dark_edge[iy0:iy1, lx0:min(int(0.22 * w), bx + bw)].mean())
        top_g = float(edge_gold[int(0.05 * h):int(0.30 * h), lx0:int(0.20 * w)].mean())
        if dr >= 0.80 and top_g >= 0.06:
            return NearPortal(
                x0_norm=bx / float(w),
                x1_norm=(bx + bw) / float(w),
                cx_norm=(bx + bw * 0.5) / float(w),
                bottom_y_norm=(by + bh) / float(h),
                area=ref_a,
                is_close_giant=True,
                edge_side="left",
            )

    # 检查右边缘半入镜金门（x=71%..99%）
    rx0, rx1 = int(round(0.71 * w)), int(round(0.99 * w))
    sub_r = cv2.morphologyEx(mist_edge[ey0:ey1, rx0:rx1], cv2.MORPH_CLOSE, close_kernel)
    nr, _, str_, _ = cv2.connectedComponentsWithStats(sub_r, connectivity=8)
    for i in range(1, nr):
        ref_a = int(round(int(str_[i, cv2.CC_STAT_AREA]) * scale))
        bx = rx0 + int(str_[i, cv2.CC_STAT_LEFT])
        by = ey0 + int(str_[i, cv2.CC_STAT_TOP])
        bw = int(str_[i, cv2.CC_STAT_WIDTH])
        bh = int(str_[i, cv2.CC_STAT_HEIGHT])
        if ref_a < 18000 or bw < int(0.11 * w):
            continue
        core_px = int(round(int(np.count_nonzero(bright_gold[by:by + bh, bx:bx + bw])) * scale))
        if core_px < 2500:
            continue
        iy0, iy1 = max(int(0.06 * h), by - int(0.38 * h)), max(int(0.15 * h), by - int(0.02 * h))
        dr = float(dark_edge[iy0:iy1, max(int(0.78 * w), bx):rx1].mean())
        top_g = float(edge_gold[int(0.05 * h):int(0.30 * h), int(0.80 * w):rx1].mean())
        if dr >= 0.80 and top_g >= 0.06:
            return NearPortal(
                x0_norm=bx / float(w),
                x1_norm=(bx + bw) / float(w),
                cx_norm=(bx + bw * 0.5) / float(w),
                bottom_y_norm=(by + bh) / float(h),
                area=ref_a,
                is_close_giant=True,
                edge_side="right",
            )

    return best_mid


def _score_card_ocr_keywords(texts: list[str], *, strategy: str) -> list[float]:
    """复用当前帧每张卡的文字，按流派策略计算关键词分。"""
    scores = [0.0] * len(texts)
    if strategy == "smart_damage":
        w_dmg, w_surv, w_core, cap = 0.85, 0.10, 0.45, 3.6
    elif strategy == "smart_survival":
        w_dmg, w_surv, w_core, cap = 0.10, 0.85, 0.45, 3.6
    else:
        # "smart" 均衡智能：兼顾输出与生存综合权重
        w_dmg, w_surv, w_core, cap = 0.42, 0.38, 0.40, 2.6

    for idx, blob in enumerate(texts):
        if not blob:
            continue
        dmg_hits = sum(1 for kw in _CARD_DAMAGE_KEYWORDS if kw in blob)
        surv_hits = sum(1 for kw in _CARD_SURVIVAL_KEYWORDS if kw in blob)
        core_hits = sum(1 for kw in _CARD_CORE_KEYWORDS if kw in blob)
        raw = dmg_hits * w_dmg + surv_hits * w_surv + core_hits * w_core
        scores[idx] = min(cap, raw)
    return scores


def _detect_card_rarity_tier(image: np.ndarray, cx: int) -> tuple[int, str, float]:
    """检测三选一卡片品质等级：金色 (3) > 紫色 (2) > 蓝色 (1) > 未知 (0)。

    同时采样卡片顶部横条/边框与徽章底色区，兼容 SDR 高饱和与 HDR 降饱和相对色差，
    适用于催化剂、礼宾卡、纪念品全部三类选卡界面。
    """
    if image is None or image.size == 0 or image.ndim < 3:
        return 0, "未知", 0.0

    # 仅采样卡片外框顶部横条、图标左右两侧空白背景翼（避开中央圆形技能图标干扰）与标题后渐变带
    # 按 1920×1080 基准等比例缩放，确保 1080p / 2K / 4K 任意 16:9 原始帧均对齐
    ih, iw = image.shape[:2]
    sx, sy = iw / 1920.0, ih / 1080.0
    scx = cx * sx
    left_wing = _safe_crop(image, (int(round(scx - 140 * sx)), int(round(270 * sy)), int(round(scx - 78 * sx)), int(round(410 * sy))))
    right_wing = _safe_crop(image, (int(round(scx + 78 * sx)), int(round(270 * sy)), int(round(scx + 140 * sx)), int(round(410 * sy))))
    wings = (
        np.concatenate([left_wing, right_wing], axis=1)
        if (left_wing.size > 0 and right_wing.size > 0 and left_wing.shape[0] == right_wing.shape[0])
        else left_wing
    )
    zones = (
        _safe_crop(image, (int(round(scx - 140 * sx)), int(round(210 * sy)), int(round(scx + 140 * sx)), int(round(265 * sy)))),
        wings,
        _safe_crop(image, (int(round(scx - 135 * sx)), int(round(395 * sy)), int(round(scx + 135 * sx)), int(round(455 * sy)))),
    )
    gold_best = 0.0
    purple_best = 0.0
    blue_best = 0.0

    for patch in zones:
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        b = patch[:, :, 0].astype(np.float32)
        g = patch[:, :, 1].astype(np.float32)
        r = patch[:, :, 2].astype(np.float32)

        gold_hsv = float(np.mean((h >= 14) & (h <= 38) & (s >= 65) & (v >= 120)))
        gold_rel = float(
            np.mean(
                (h >= 14)
                & (h <= 38)
                & (s >= 36)
                & ((r - b) >= 30.0)
                & ((g - b) >= 16.0)
                & (r >= g * 0.92)
                & (r <= g * 1.48)
                & (r >= 130.0)
            )
        )
        purple_hsv = float(np.mean((h >= 118) & (h <= 168) & (s >= 40) & (v >= 60)))
        purple_rel = float(
            np.mean(
                (h >= 118)
                & (h <= 168)
                & (s >= 24)
                & ((b - g) >= 18.0)
                & ((r - g) >= 14.0)
                & (np.maximum(r, b) >= 100.0)
            )
        )
        blue_hsv = float(np.mean((h >= 90) & (h <= 122) & (s >= 45) & (v >= 95)))
        blue_rel = float(
            np.mean(
                (h >= 88)
                & (h <= 124)
                & (s >= 26)
                & ((b - r) >= 22.0)
                & (b >= 110.0)
            )
        )

        gold_best = max(gold_best, gold_hsv, gold_rel * 0.90)
        purple_best = max(purple_best, purple_hsv, purple_rel * 0.90)
        blue_best = max(blue_best, blue_hsv, blue_rel * 0.90)

    if gold_best >= 0.12:
        return 3, "金", min(1.0, gold_best)
    if purple_best >= 0.14:
        return 2, "紫", min(1.0, purple_best)
    if blue_best >= 0.14:
        return 1, "蓝", min(1.0, blue_best)
    return 0, "未知", 0.0


def detect_card_rarities(
    image: np.ndarray,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> tuple[str, ...]:
    """返回三张选卡各自检测到的品质标签（``"金"`` / ``"紫"`` / ``"蓝"`` / ``"未知"``），供日志与测试使用。"""
    return tuple(_detect_card_rarity_tier(image, cx)[1] for cx in layout.card_centers_x)


def read_card_offer_texts(
    image: np.ndarray,
    ocr: OcrEngine | None,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> list[str]:
    """提取三选一界面每张卡片的完整 OCR 文本（按左/中/右顺序返回 3 项）。"""
    n_cards = len(layout.card_centers_x)
    if ocr is None or image is None or image.size == 0:
        return [""] * n_cards
    lines = ocr.read(image, roi=layout.roi_card_texts)
    texts: list[list[str]] = [[] for _ in range(n_cards)]
    for ln in lines or ():
        if ln.confidence < 0.60:
            continue
        txt = ln.text.strip()
        if not txt:
            continue
        best_i = min(range(n_cards), key=lambda i: abs(layout.card_centers_x[i] - ln.center[0]))
        if abs(layout.card_centers_x[best_i] - ln.center[0]) <= 220:
            texts[best_i].append(txt)
    return [" ".join(chunks) for chunks in texts]


def choose_best_card_index(
    image: np.ndarray,
    card_kind: str,
    *,
    strategy: str = "smart",
    ocr: OcrEngine | None = None,
    offer_texts: list[str] | None = None,
    layout: HilbertLayout = DEFAULT_LAYOUT,
    build_profile: object | None = None,
    room_progress: tuple[int, int] | None = None,
    stat_state: object | None = None,
) -> int:
    """三选一智能选卡（返回 0/1/2）：
    - ``strategy == "first"`` 时固定选第 1 张（0）；
    - 催化剂、礼宾卡、纪念品先按 金 > 紫 > 蓝 > 未知 筛选最高品质；
    - 同品质内再按「催化剂主控适配图标栏」与角色构筑模板/流派关键词分（输出优先/均衡/稳健生存）择优。
    """
    if strategy == "first" or image is None or image.size == 0 or image.ndim < 3:
        return 0

    n_cards = len(layout.card_centers_x)
    tiers = [_detect_card_rarity_tier(image, cx)[0] for cx in layout.card_centers_x]
    highest = max(tiers)
    candidates = [i for i, tier in enumerate(tiers) if tier == highest]
    if len(candidates) == 1:
        return candidates[0]
    fit_scores = [0.0] * n_cards

    if "催化剂" in card_kind:
        sx, sy = image.shape[1] / 1920, image.shape[0] / 1080
        for idx in candidates:
            cx = layout.card_centers_x[idx]
            bar = _safe_crop(image, (round((cx - 130) * sx), round(690 * sy), round((cx + 130) * sx), round(760 * sy)))
            if bar.size == 0:
                continue
            hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
            v = hsv[:, :, 2].astype(np.float32)
            dark = float(np.mean(v < 60.0))
            bright = float(np.mean(v > 200.0))
            abs_score = dark + bright
            v_range = float(np.percentile(v, 95) - np.percentile(v, 5))
            v_std = float(v.std())
            rel_score = 0.0
            if v_range >= 55.0 and v_std >= 18.0:
                med = float(np.median(v))
                rel_score = float(np.mean(np.abs(v - med) >= 35.0)) * 0.85
            raw_bar = max(abs_score, rel_score)
            if raw_bar >= 0.18:
                fit_scores[idx] = 2.2 + raw_bar

    if offer_texts is None:
        offer_texts = read_card_offer_texts(image, ocr, layout=layout)
    ocr_scores = _score_card_ocr_keywords(offer_texts, strategy=strategy)
    if build_profile is not None:
        from .profiles import resolve_build_profile, score_text_for_profile

        prof = resolve_build_profile(build_profile)
        for idx in candidates:
            blob = offer_texts[idx]
            if not blob:
                continue
            p_score, _ = score_text_for_profile(
                blob,
                prof,
                card_strategy=strategy,
                room_progress=room_progress,
                stat_state=stat_state,  # type: ignore[arg-type]
            )
            # 构筑偏好和主控适配只用于同品质比较。
            ocr_scores[idx] = max(-4.0, min(4.5, ocr_scores[idx] * 0.35 + p_score * 0.45))

    return max(candidates, key=lambda i: fit_scores[i] + ocr_scores[i])


def choose_best_recommend_row(
    image: np.ndarray,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> int:
    """在「推荐搭档」弹窗的 3 行方案中，按已拥有彩色协战头像数量选出最佳行（0/1/2）。"""
    if image is None or image.size == 0 or image.ndim < 3:
        return 0
    best_row = 0
    best_score = -1.0
    for r_idx, ry in enumerate(layout.rec_row_ys):
        owned = 0
        sat_sum = 0.0
        for px in layout.rec_helper_xs:
            patch = _safe_crop(image, (px - 32, ry - 32, px + 32, ry + 32))
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            ratio = float(np.mean(hsv[:, :, 1] >= 45))
            sat_sum += ratio
            if ratio >= 0.25:
                owned += 1
        score = owned * 10.0 + sat_sum
        if score > best_score:
            best_score = score
            best_row = r_idx
    return best_row


def is_difficulty_locked(
    image: np.ndarray,
    difficulty: int,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> bool:
    """判断底部指定难度槽位（1..5）是否尚未解锁（亮度高亮 + 局部对比度/动态范围联合判锁）。"""
    idx = int(difficulty) - 1
    if image is None or image.size == 0 or not (0 <= idx < len(layout.tier_diff_centers)):
        return True
    cx, cy = layout.tier_diff_centers[idx]
    patch = _safe_crop(image, (cx - 95, cy - 35, cx + 95, cy + 35))
    if patch.size == 0:
        return True
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)

    p10 = float(np.percentile(v, 10))
    bg_v = float(np.percentile(v, 25))
    p99 = float(np.percentile(v, 99))
    dyn = p99 - p10
    std_v = float(v.std())

    # 1) 防止 HDR 整体抬亮把平坦未解锁灰卡误判为已解锁：无足够亮度动态范围与对比度必为锁定
    if dyn < 45.0 or std_v < 14.0:
        return True

    # 2) 联合相对高亮与绝对高亮：兼容 HDR 洗白抬亮（bg_v 高）与偏暗滤镜画面（bg_v 低）
    hi_thr = max(115.0, min(225.0, bg_v + 55.0))
    rel_bright = float(np.mean(v >= hi_thr))
    abs_bright = float(np.mean(v >= 165.0))
    if rel_bright >= 0.03 and (p99 - bg_v) >= 45.0:
        return False
    if abs_bright >= 0.03 and rel_bright >= 0.025 and dyn >= 50.0:
        return False
    return True


def choose_best_unlocked_difficulty(
    image: np.ndarray,
    target_difficulty: int,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> int | None:
    """根据当前难度页画面选择最高可用难度（返回 1..5，全不可判返回 None）。

    - ``target_difficulty == 0``：从难度 5 向下扫描至 1，返回最高已解锁难度；
    - ``1 <= target_difficulty <= 5``：目标已解锁返回自身，未解锁则自动向下寻找最高已解锁难度。
    """
    if image is None or image.size == 0 or image.ndim < 3:
        return None
    max_diff = len(layout.tier_diff_centers)
    target = int(target_difficulty)
    start = max_diff if target <= 0 else max(1, min(max_diff, target))
    for diff in range(start, 0, -1):
        if not is_difficulty_locked(image, diff, layout=layout):
            return diff
    return None


def _has_red_dot(image: np.ndarray, rect: PixelRect) -> bool:
    """检测指定像素框内是否存在亮红色提示圆点（兼容 SDR 高饱和红点与 HDR 降饱和相对红度兜底）。"""
    if image is None or image.size == 0 or image.ndim < 3:
        return False
    patch = _safe_crop(image, rect)
    if patch.size == 0:
        return False
    # 红木柜边和文字阴影也含有不少暖色像素。只接受紧凑的红色连通域，
    # 不累计散点。降饱和画面用红通道与另两通道的差值保留真实红点。
    hue, _, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    blue, green, red = cv2.split(patch[:, :, :3].astype(np.int16))
    mask = ((hue <= 9) | (hue >= 171)) & (value >= 135) & (red - np.maximum(blue, green) >= 42)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for _, _, width, height, area in stats[1:]:
        if not (7 <= width <= 26 and 7 <= height <= 26):
            continue
        if 0.65 <= width / height <= 1.55 and area >= max(40, 0.48 * width * height):
            return True
    return False


def _has_green_checkmark(body: np.ndarray) -> bool:
    """判断奖励格主体区域是否出现绿色已领对勾（含 HDR 低饱和相对绿通道显著度兜底）。"""
    if body is None or body.size == 0 or body.ndim < 3:
        return False
    b_hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    green_hsv = float(
        np.mean(
            (b_hsv[:, :, 0] >= 32)
            & (b_hsv[:, :, 0] <= 65)
            & (b_hsv[:, :, 1] >= 80)
            & (b_hsv[:, :, 2] >= 120)
        )
    )
    if green_hsv >= 0.02:
        return True
    b = body[:, :, 0].astype(np.float32)
    g = body[:, :, 1].astype(np.float32)
    r = body[:, :, 2].astype(np.float32)
    max_rb = np.maximum(r, b)
    green_rel = float(
        np.mean(
            ((g - max_rb) >= 26.0)
            & (g >= 110.0)
            & (g > max_rb * 1.16)
        )
    )
    return green_rel >= 0.02


def detect_lobby_reward_red_dots(
    image: np.ndarray,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> tuple[bool, bool]:
    """检测旅馆主大厅左侧的奖励红点，返回 ``(has_weekly_red_dot, has_points_red_dot)``。

    严格忽略最上方的「会员特权」红点，交由玩家自行选择天赋树节点。
    """
    return (
        _has_red_dot(image, layout.lobby_weekly_reddot_rect),
        _has_red_dot(image, layout.lobby_points_reddot_rect),
    )


def parse_weekly_merit_progress(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> tuple[int, int] | None:
    """解析每周报酬右下角功绩进度（如 `1460` 与 `/3000`），返回 ``(current, total)``。"""
    lines = ocr.read(image, roi=layout.roi_weekly_progress)
    joined = "".join(ln.text.replace(",", "").replace(" ", "") for ln in lines if ln.confidence >= 0.65)
    m = re.search(r"(\d{1,5})\s*/\s*(\d{2,5})", joined)
    if m:
        cur, tot = int(m.group(1)), int(m.group(2))
        if 0 <= cur <= tot * 2 and tot >= 100:
            return cur, tot
    # 兜底：部分帧中 `1460` 与 `/3000` 拆成独立框，按数值范围分别提取
    cur_val: int | None = None
    tot_val: int | None = None
    for ln in lines:
        if ln.confidence < 0.65:
            continue
        txt = ln.text.replace(",", "").replace(" ", "")
        if txt.startswith("/"):
            dm = re.search(r"(\d{2,5})", txt)
            if dm:
                tot_val = int(dm.group(1))
        elif txt.isdigit():
            cur_val = int(txt)
    if cur_val is not None:
        return cur_val, (tot_val or 3000)
    return None


def parse_weekly_tier_thresholds(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> tuple[int, ...]:
    """解析每周报酬 6 档顶部的数字门槛（缺失列自动回退至 500..3000 标准门槛）。"""
    lines = ocr.read(image, roi=layout.roi_weekly_headers)
    out = list(layout.weekly_default_thresholds)
    for idx in range(len(out)):
        x0 = layout.weekly_col_x0 + idx * layout.weekly_col_step
        cx_col = x0 + layout.weekly_col_width // 2
        best_val: int | None = None
        best_dist = 9999
        for ln in lines:
            if ln.confidence < 0.65:
                continue
            txt = ln.text.replace(",", "").strip()
            if not txt.isdigit():
                continue
            val = int(txt)
            if val < 100 or val > 10000:
                continue
            dist = abs(ln.center[0] - cx_col)
            if dist <= 65 and dist < best_dist:
                best_dist = dist
                best_val = val
        if best_val is not None:
            out[idx] = best_val
    return tuple(out)


def parse_points_level(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> int | None:
    """解析积分兑换页左侧「积分等级」上方的当前积分等级数字（如 `3`）。"""
    lines = ocr.read(image, roi=layout.roi_points_hero)
    label_y: int | None = None
    for ln in lines:
        if ln.confidence >= 0.65 and "积分等级" in ln.text:
            label_y = ln.center[1]
            break
    best_lvl: int | None = None
    best_dy = 9999
    for ln in lines:
        if ln.confidence < 0.65:
            continue
        txt = ln.text.strip()
        if not txt.isdigit():
            continue
        val = int(txt)
        if not (0 <= val <= 99):
            continue
        if label_y is not None:
            # 等级大数字位于「积分等级」正上方（实测 y≈526 vs 606）
            dy = label_y - ln.center[1]
            if 20 <= dy <= 160 and dy < best_dy:
                best_dy = dy
                best_lvl = val
        elif 440 <= ln.center[1] <= 580:
            best_lvl = val
    return best_lvl


def find_claimable_weekly_slots(
    image: np.ndarray,
    ocr: OcrEngine | None = None,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> list[tuple[int, int]]:
    """在「每周报酬」浮层 6 个档位中找出真正可领的档位坐标列表。

    核心规则：
    - 传入 ``ocr`` 且成功解析右下角功绩进度（如 `1460/3000`）时，**强制对比功绩数字 >= 该档门槛数字**
      （如 `1460 < 1500` 绝不领取），彻底根治 `1460/1500` 近满金条误点弹出「道具详情」的问题；
    - 同时校验该列未出现绿色已领对勾（且在未读出功绩数字时，由满格金条+右尾端亮金兜底）。
    """
    if image is None or image.size == 0 or image.ndim < 3:
        return []
    merit = parse_weekly_merit_progress(image, ocr, layout=layout) if ocr is not None else None
    thresholds = parse_weekly_tier_thresholds(image, ocr, layout=layout) if (ocr is not None and merit is not None) else layout.weekly_default_thresholds

    out: list[tuple[int, int]] = []
    hy0, hy1 = layout.weekly_header_y
    by0, by1 = layout.weekly_body_y
    for idx in range(6):
        x0 = layout.weekly_col_x0 + idx * layout.weekly_col_step
        x1 = x0 + layout.weekly_col_width
        hdr = _safe_crop(image, (x0, hy0, x1, hy1))
        body = _safe_crop(image, (x0, by0, x1, by1))
        if hdr.size == 0 or body.size == 0:
            continue
        if _has_green_checkmark(body):
            continue

        if merit is not None:
            # 数字硬比对：功绩必须 >= 本档门槛数字才允许领取！
            if merit[0] < thresholds[idx]:
                continue
            out.append(((x0 + x1) // 2, layout.weekly_click_y))
            continue

        # 离线无 OCR 兜底：整条亮金 + 右尾端亮金校验
        h_hsv = cv2.cvtColor(hdr, cv2.COLOR_BGR2HSV)
        g_mask = (h_hsv[:, :, 0] >= 14) & (h_hsv[:, :, 0] <= 35) & (h_hsv[:, :, 1] >= 60) & (h_hsv[:, :, 2] >= 150)
        gold = float(np.mean(g_mask))
        tail_gold = float(np.mean(g_mask[:, -min(24, g_mask.shape[1]):]))
        if gold >= 0.26 and tail_gold >= 0.18:
            out.append(((x0 + x1) // 2, layout.weekly_click_y))
    return out


def parse_points_slot_levels(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> tuple[int, ...]:
    """解析积分兑换底部 11 格的连续等级数字（支持 >11 级向右滚动后的档位）。

    底部 11 格等级严格按公差 1 连续递增：分段 2x 放大 OCR 读取清晰可见的格号，
    对 `val - idx` 多数投票反推首格等级 `start`，进而还原全部 11 格的精确等级数字。
    """
    h, w = image.shape[:2]
    y0 = max(0, layout.points_bar_y[0] - 11)
    y1 = min(h, layout.points_bar_y[1] + 7)
    # 拆成 3 段小宽条并 2x 放大，避免 1600×36 极细长条被 RapidOCR 缩放压缩丢小字
    segs = ((130, 715), (705, 1290), (1280, min(w, 1730)))
    votes: dict[int, int] = {}
    for sx0, sx1 in segs:
        if sx1 <= sx0 or y1 <= y0:
            continue
        crop = image[y0:y1, sx0:sx1]
        if crop.size == 0:
            continue
        up = cv2.resize(crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        for ln in ocr.read(up, use_cache=False):
            if ln.confidence < 0.70:
                continue
            txt = ln.text.strip()
            if not txt.isdigit():
                continue
            val = int(txt)
            if not (1 <= val <= 99):
                continue
            cx = sx0 + (ln.center[0] // 2)
            # 映射到最近的格子索引 0..count-1
            best_idx = min(
                range(layout.points_slot_count),
                key=lambda i: abs((layout.points_slot_x0 + i * layout.points_slot_step + layout.points_slot_width // 2) - cx),
            )
            slot_cx = layout.points_slot_x0 + best_idx * layout.points_slot_step + layout.points_slot_width // 2
            if abs(slot_cx - cx) <= 68:
                start = val - best_idx
                if 1 <= start <= 90:
                    votes[start] = votes.get(start, 0) + 1
    start_lv = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0] if votes else 1
    return tuple(start_lv + i for i in range(layout.points_slot_count))


def find_claimable_points_slots(
    image: np.ndarray,
    ocr: OcrEngine | None = None,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> list[tuple[int, int]]:
    """在「积分兑换」页底部 11 个档位中找出真正可领的坐标列表。

    核心规则（与每周报酬一致，杜绝仅靠颜色误判）：
    - 传入 ``ocr`` 且读出左侧大数字当前积分等级（如 `3`）时，解析底部各格等级数字（如 `1..11` 或滚屏 `12..22`），
      **严格按 `当前等级 >= 格子等级` 且该格无绿色已领勾判定**，彻底根治 `50/100`、`95/100` 等未满级金条误点弹出道具详情；
    - 离线无 OCR 时回退为底条整体亮金 + 右尾端亮金 + 无绿勾校验。
    """
    if image is None or image.size == 0 or image.ndim < 3:
        return []
    cur_level = parse_points_level(image, ocr, layout=layout) if ocr is not None else None
    slot_levels = parse_points_slot_levels(image, ocr, layout=layout) if (ocr is not None and cur_level is not None) else None

    out: list[tuple[int, int]] = []
    by0, by1 = layout.points_body_y
    gy0, gy1 = layout.points_bar_y
    for idx in range(layout.points_slot_count):
        x0 = layout.points_slot_x0 + idx * layout.points_slot_step
        x1 = x0 + layout.points_slot_width
        if x1 > image.shape[1]:
            break
        bar = _safe_crop(image, (x0, gy0, x1, gy1))
        body = _safe_crop(image, (x0, by0, x1, by1))
        if bar.size == 0 or body.size == 0:
            continue
        if _has_green_checkmark(body):
            continue

        if cur_level is not None and slot_levels is not None:
            if cur_level >= slot_levels[idx]:
                out.append(((x0 + x1) // 2, layout.points_click_y))
            continue

        # 离线无 OCR 兜底：底条亮金 + 右尾端亮金校验
        g_hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        g_mask = (g_hsv[:, :, 0] >= 14) & (g_hsv[:, :, 0] <= 38) & (g_hsv[:, :, 1] >= 45) & (g_hsv[:, :, 2] >= 140)
        gold = float(np.mean(g_mask))
        tw = g_mask.shape[1]
        tail_slice = g_mask[:, max(0, tw - 34):max(1, tw - 12)] if tw > 34 else g_mask
        tail_gold = float(np.mean(tail_slice))
        if gold >= 0.24 and tail_gold >= 0.18:
            out.append(((x0 + x1) // 2, layout.points_click_y))
    return out


def _detect_shop_tile_rarity(image: np.ndarray, cx: int, cy: int) -> tuple[int, str]:
    """根据商店左侧商品格底部色光区识别品质等级（金 3 / 紫 2 / 蓝 1 / 未知 0）。"""
    if image is None or image.size == 0 or image.ndim < 3:
        return 0, "未知"
    ih, iw = image.shape[:2]
    sx, sy = iw / 1920.0, ih / 1080.0
    scx, scy = cx * sx, cy * sy
    patch = _safe_crop(
        image,
        (
            int(round(scx - 72 * sx)),
            int(round(scy + 35 * sy)),
            int(round(scx + 72 * sx)),
            int(round(scy + 88 * sy)),
        ),
    )
    if patch.size == 0:
        return 0, "未知"
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gold = float(np.mean((h >= 14) & (h <= 38) & (s >= 60) & (v >= 100)))
    purple = float(np.mean((h >= 118) & (h <= 168) & (s >= 35) & (v >= 60)))
    blue = float(np.mean((h >= 90) & (h <= 122) & (s >= 40) & (v >= 80)))
    if gold >= 0.14:
        return 3, "金"
    if purple >= 0.14:
        return 2, "紫"
    if blue >= 0.10:
        return 1, "蓝"
    return 0, "未知"


def parse_shop_item_detail(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> tuple[str, str]:
    """读取商店右侧详情面板的 ``(标题, 效果描述)``（自上而下拼接）。"""
    if image is None or image.size == 0:
        return "", ""
    lines = ocr.read(image, roi=layout.roi_shop_detail)
    valid = [ln for ln in (lines or ()) if ln.confidence >= 0.65 and ln.text.strip()]
    if not valid:
        return "", ""
    valid.sort(key=lambda ln: (ln.center[1], ln.center[0]))
    title = valid[0].text.strip()
    desc_parts = [
        ln.text.strip()
        for ln in valid[1:]
        if ln.text.strip() not in ("全部路径", "重塑")
    ]
    return title, " ".join(desc_parts)


def parse_shop_items(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> list[ShopSlotItem]:
    """解析局内补给商店左侧的商品列表（含名称、价格、已售罄状态与品质色光）。"""
    lines = ocr.read(image, roi=layout.roi_shop_list)
    categories = ("催化剂", "礼宾卡", "纪念品")
    # 实测 3 行价格 y 约在 384 / 664 / 943，名称在 344 / 622 / 896，已售罄文案在 271 / 551 / 831
    price_y_bands = ((350, 415), (630, 695), (895, 975))
    name_y_bands = ((315, 358), (595, 642), (850, 918))
    sold_y_bands = ((200, 345), (480, 625), (760, 905))
    # 续行不再显示分类标题。此时「纪念品」标题位于第三行商品下方，价格比常规行高约 34 像素。
    if any(ln.text.strip() == "纪念品" and ln.center[0] < 180 and ln.center[1] > 900 for ln in lines):
        categories = ("催化剂", "礼宾卡", "礼宾卡")

    items: list[ShopSlotItem] = []
    for row_idx, (cat, py_band, ny_band, sy_band) in enumerate(zip(categories, price_y_bands, name_y_bands, sold_y_bands)):
        row_cy = layout.shop_row_ys[row_idx]
        for col_idx, col_x in enumerate(layout.shop_col_xs):
            price: int | None = None
            name = ""
            sold_out = False
            level = None
            for ln in lines:
                cx, cy = ln.center
                if abs(cx - col_x) > 82:
                    continue
                txt = ln.text.strip()
                if row_idx == 0 and 160 <= cy <= 220 and ln.confidence >= 0.75:
                    match = re.fullmatch(r"Lv[.．·]?([1-3])", "".join(txt.split()), flags=re.IGNORECASE)
                    if match:
                        level = int(match[1])
                if sy_band[0] <= cy <= sy_band[1] and "已售罄" in txt:
                    sold_out = True
                if ny_band[0] <= cy <= ny_band[1] and ln.confidence >= 0.65:
                    if txt and "已售罄" not in txt and txt not in categories and not txt.replace(",", "").isdigit():
                        name = txt
                if py_band[0] <= cy <= py_band[1]:
                    m = _INT_RE.search(txt.replace(",", ""))
                    if m:
                        price = int(m.group(1))
            if price is not None:
                rarity_tier, rarity_label = _detect_shop_tile_rarity(image, col_x, row_cy)
                items.append(
                    ShopSlotItem(
                        category=cat,
                        row=row_idx,
                        col=col_idx,
                        center=(col_x, row_cy),
                        price=price,
                        sold_out=sold_out,
                        name=name,
                        rarity=rarity_label,
                        rarity_tier=rarity_tier,
                        level=level,
                    )
                )
    return items


def find_event_choices(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> list[MatchResult]:
    """检测随机事件右侧的可选分支按钮列表。"""
    lines = ocr.read(image, roi=layout.roi_event_choices)
    out: list[MatchResult] = []
    for ln in lines:
        txt = ln.text.strip()
        if ln.confidence < 0.70 or len(txt) < 2:
            continue
        if any(skip in txt for skip in ("随机事件", "钩索", "跳跃", "冲刺")):
            continue
        xs = [p[0] for p in ln.box] if ln.box else [ln.center[0]]
        ys = [p[1] for p in ln.box] if ln.box else [ln.center[1]]
        rect = (min(xs), min(ys), max(xs), max(ys))
        out.append(MatchResult(label=txt, confidence=ln.confidence, center=ln.center, rect=rect, source="ocr"))
    out.sort(key=lambda m: m.center[1])
    return out


def is_event_dialog_visible(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
) -> bool:
    """判定随机事件底部对话框是否正在显示（有对话文本且非探索键位态）。"""
    br = ocr.read(image, roi=layout.roi_explore_br)
    if find_text(br, ["跳跃", "冲刺", "缓行"], min_confidence=0.70) is not None:
        return False
    lines = ocr.read(image, roi=layout.roi_event_dialog)
    # 对话栏通常包含说话人名 + 至少一行较长中文对白
    valid = [ln for ln in lines if ln.confidence >= 0.72 and len(ln.text.strip()) >= 2 and "/" not in ln.text]
    return len(valid) >= 2


def _parse_room_progress_from_lines(lines: list[OcrBox]) -> tuple[int, int] | None:
    """从已读取的左上 HUD OCR 行直接解析 `进度 x/12`，避免重复调用 OCR。"""
    # 战斗目标也会显示 0/12、10/12 等计数，且「击败所有敌人」和数字可能分行。
    if any("击败" in ln.text for ln in lines) and not any("进度" in ln.text for ln in lines):
        return None
    for ln in lines:
        if ln.confidence < 0.65 or "击败" in ln.text:
            continue
        m = _PROGRESS_RE.search(ln.text.replace(" ", ""))
        if not m:
            continue
        cur, tot = int(m.group(1)), int(m.group(2))
        if 0 <= cur <= tot and 1 <= tot <= 30:
            return cur, tot
    return None


def _detect_hilbert_page_parallel(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
    fast_in_run: bool = False,
) -> PageStatus:
    """高性能并行两段式页面识别（严格保持与顺序版完全一致的判定优先级与安全拦截）。"""
    # Stage 1：并发识别最高优先级弹窗 + 左上标题 + 左上 HUD + 战斗/探索辅助 ROI（零串行回退）
    s1 = ocr.read_many(
        image,
        [
            ("center_popup", layout.roi_center_popup, 0.55),
            ("tut_confirm", layout.roi_tutorial_confirm, 1.0),
            ("obt_close", layout.roi_obtained_close, 1.0),
            ("inc_btns", layout.roi_incentive_buttons, 0.75),
            ("top_center", layout.roi_top_center, 0.85),
            ("tl", layout.roi_top_left_title, 1.0),
            ("run_hud", layout.roi_run_hud, 0.75),
            ("explore_br", layout.roi_explore_br, 0.80),
            ("combat_hints", layout.roi_combat_hints, 0.80),
        ],
    )

    # 0. 最高优先级硬红线：补充精力/充值/消费风险弹窗立刻拦截
    if find_text(s1.get("center_popup", []), _REFILL_BLOCK_WORDS, min_confidence=0.70) is not None:
        return PageStatus("refill_blocked", "检测到补充精力/购买风险弹窗，已触发硬拦截", ("refill_blocked",))

    # 1. 通用教程/引导弹窗
    if find_text(s1.get("tut_confirm", []), ["确定"], min_confidence=0.75) is not None:
        tut_title = ocr.read(image, roi=layout.roi_tutorial_title)
        if find_text(tut_title, ["希尔伯特旅馆", "住宿激励", "会员特权", "说明"], min_confidence=0.65) is not None:
            return PageStatus("tutorial", "检测到希尔伯特旅馆首次机制教程弹窗", ("确定",))

    # 2. 通用奖励获得页
    if find_text(s1.get("obt_close", []), ["点击空白处关闭", "点击空白区域关闭", "点击空白"], min_confidence=0.68) is not None:
        return PageStatus("obtained", "检测到奖励获得弹窗（点击空白处关闭）", ("点击空白",))

    # 3. 住宿激励消耗精力弹窗
    if find_text(s1.get("inc_btns", []), ["单倍领取", "双倍领取"], min_confidence=0.70) is not None:
        return PageStatus("incentive_popup", "检测到住宿激励消耗精力弹窗", ("住宿激励",))

    # 4. 顶部居中强特征页（退房离店 / 住宿中止总战报）与战斗失败页
    if find_text(s1.get("top_center", []), ["退房离店", "住宿中止"], min_confidence=0.72) is not None:
        res_btns = ocr.read(image, roi=layout.roi_result_buttons)
        if find_text(res_btns, ["重新挑战", "退出"], min_confidence=0.70) is not None:
            return PageStatus("result_summary", "检测到旅馆结算总战报页", ("退出", "重新挑战"))
    if find_text(s1.get("center_popup", []), ["战斗失败"], min_confidence=0.72) is not None:
        res_btns = ocr.read(image, roi=layout.roi_result_buttons)
        if find_text(res_btns, ["终止并结算", "重新挑战"], min_confidence=0.70) is not None:
            return PageStatus("combat_failed", "检测到局内战斗失败页", ("战斗失败",))
    if find_text(s1.get("center_popup", []), ["是否结算"], min_confidence=0.72) is not None:
        return PageStatus("settle_confirm", "检测到终止并结算二次确认弹窗", ("是否结算",))

    # 5. 左上主标题页快判
    tl_lines = s1.get("tl", [])
    if find_text(tl_lines, ["暂停中"], min_confidence=0.72) is not None:
        return PageStatus("pause_menu", "检测到局内 Esc 暂停菜单", ("暂停中",))
    if find_text(tl_lines, ["催化剂重塑"], min_confidence=0.70) is not None:
        return PageStatus("catalyst_recast", "检测到催化剂重塑页面", ("催化剂重塑",))
    for card_kw in ("催化剂选择", "礼宾卡选择", "纪念品选择"):
        if find_text(tl_lines, [card_kw], min_confidence=0.70) is not None:
            return PageStatus("card_select", f"检测到三选一页面（{card_kw}）", (card_kw,))
    if find_text(tl_lines, ["商店"], min_confidence=0.75) is not None:
        if find_text(ocr.read(image, roi=layout.roi_shop_buy_btn), ["购买"], min_confidence=0.65) is not None:
            return PageStatus("shop", "检测到局内补给商店页面", ("商店", "购买"))
    if find_text(tl_lines, ["积分兑换"], min_confidence=0.68) is not None:
        return PageStatus("points_exchange", "检测到积分兑换领奖页", ("积分兑换",))

    # 6. 局内热路径（全部复用 Stage 1 并发结果，彻底消除串行回退 OCR）
    run_hud = s1.get("run_hud", [])
    br_lines = s1.get("explore_br", [])
    hints = s1.get("combat_hints", [])
    in_explore_br = find_text(br_lines, ["跳跃", "缓行"], min_confidence=0.70) is not None
    hud_has_combat_obj = any(
        ln.confidence >= 0.65
        and ("限时击败" in ln.text.strip() or "击败所有敌人" in ln.text.strip() or ln.text.strip().startswith("击败"))
        for ln in run_hud
    )
    has_simple = find_text(hints, ["简化模式"], min_confidence=0.65) is not None
    has_lock = find_text(hints, ["锁定"], min_confidence=0.65) is not None
    has_dodge = find_text(hints, ["闪避", "化解"], min_confidence=0.65) is not None
    hints_combat = (has_simple and (has_lock or has_dodge)) or (has_lock and has_dodge)
    if not in_explore_br and (hud_has_combat_obj or hints_combat):
        return PageStatus("combat", "检测到希尔伯特旅馆战斗中", ("combat",))

    has_progress = find_text(run_hud, ["进度"], min_confidence=0.68) is not None

    if has_progress:
        prog_hud = _parse_room_progress_from_lines(run_hud)
        if has_door_task(run_hud, min_confidence=0.68):
            return PageStatus("room_door_select", "局内脱战：等待选择下一扇门", ("选择一扇门",))
        if find_text(run_hud, ["与目标交互后开启战斗", "与目标交互后进行随机事件", "与目标交互"], min_confidence=0.65) is not None:
            return PageStatus("room_pre_interact", "局内等待与目标交互开启战斗或事件", ("与目标交互",))
        if find_text(run_hud, ["交互后结算本局", "结算本局", "退房离店"], min_confidence=0.65) is not None:
            return PageStatus("room_checkout", "局内终局房间：等待交互「退房离店」结算", ("交互后结算本局",))
        if (
            (prog_hud is None or prog_hud[0] >= prog_hud[1])
            and find_text(run_hud, ["消耗精力换取奖励", "换取奖励"], min_confidence=0.65) is not None
        ):
            return PageStatus("room_checkout", "局内终局房间：等待交互「退房离店」结算", ("交互后结算本局",))
        if prog_hud is not None and prog_hud[1] >= 4 and prog_hud[0] >= prog_hud[1]:
            return PageStatus("room_checkout", f"局内终局房间（进度 {prog_hud[0]}/{prog_hud[1]}）：等待交互「退房离店」结算", ("room_checkout",))
        if find_event_choices(image, ocr, layout=layout) or is_event_dialog_visible(image, ocr, layout=layout):
            return PageStatus("event_dialog", "检测到随机事件对话或选项", ("event_dialog",))
        return PageStatus("unknown", "局内房间过渡帧（跳过外层页面扫描）")

    if fast_in_run:
        return PageStatus("unknown", "局内过场/加载等待（快速剪枝）")

    # Stage 2：并发识别全部外层大厅/编队/领奖/待办/门口 ROI
    s2 = ocr.read_many(
        image,
        [
            ("rec_title", layout.roi_rec_popup_title, 1.0),
            ("team_tabs", layout.roi_team_tabs, 1.0),
            ("weekly_title", layout.roi_weekly_title, 1.0),
            ("points_hero", layout.roi_points_hero, 1.0),
            ("item_detail", layout.roi_item_detail_title, 1.0),
            ("tier_action", layout.roi_tier_bottom_action, 1.0),
            ("lobby_tiers", layout.roi_lobby_tiers, 1.0),
            ("todo_tabs", layout.roi_todo_tabs, 1.0),
            ("interact", layout.roi_interact_prompt, 1.0),
        ],
    )

    if find_text(s2.get("rec_title", []), ["推荐搭档"], min_confidence=0.72) is not None:
        return PageStatus("recommend_popup", "检测到推荐搭档弹窗", ("推荐搭档",))
    if find_text(s2.get("team_tabs", []), ["选择角色", "搭档预览"], min_confidence=0.72) is not None:
        return PageStatus("team_select", "检测到旅馆配置阵容页面", ("选择角色",))
    if find_text(s2.get("weekly_title", []), ["每周报酬"], min_confidence=0.72) is not None:
        if find_text(ocr.read(image, roi=layout.roi_weekly_progress), ["功绩进度", "/3000"], min_confidence=0.65) is not None:
            return PageStatus("weekly_rewards", "检测到每周报酬浮层", ("每周报酬",))
    if find_text(s2.get("points_hero", []), ["积分等级"], min_confidence=0.72) is not None:
        return PageStatus("points_exchange", "检测到积分兑换领奖页（左侧主标题锚点）", ("积分等级",))
    if find_text(s2.get("item_detail", []), ["道具详情"], min_confidence=0.75) is not None:
        return PageStatus("item_detail", "检测到道具详情弹窗（按 Esc 安全关闭）", ("道具详情",))
    if find_text(s2.get("tier_action", []), ["配置阵容", "登记入住", "续订客房", "终止并结算", "自选奖励"], min_confidence=0.72) is not None:
        if find_text(ocr.read(image, roi=layout.roi_tier_right_info), ["通关消费积分", "推荐队伍等级", "辉煌岁月", "窃语与秘辛", "摩登时代"], min_confidence=0.65) is not None:
            return PageStatus("tier_select", "检测到旅馆层级难度与阵容预览页", ("tier_select",))
    if find_text(s2.get("lobby_tiers", []), ["辉煌岁月层级", "窃语与秘辛层级", "摩登时代层级"], min_confidence=0.70) is not None:
        return PageStatus("lobby", "检测到希尔伯特旅馆主大厅", ("lobby",))
    todo_tabs = s2.get("todo_tabs", [])
    if find_text(todo_tabs, ["希尔伯特旅馆"], min_confidence=0.70) is not None and find_text(todo_tabs, ["历练", "城中漫游"], min_confidence=0.68) is not None:
        return PageStatus("todo_hilbert", "检测到待办事项·希尔伯特旅馆入口页", ("待办事项", "希尔伯特旅馆"))
    if find_text(s2.get("interact", []), ["希尔伯特旅馆"], min_confidence=0.68) is not None:
        return PageStatus("world_door", "检测到旅馆马车门口 [F] 希尔伯特旅馆交互提示", ("希尔伯特旅馆",))

    return PageStatus("unknown", "未识别到已知希尔伯特旅馆界面")


def detect_hilbert_page(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
    fast_in_run: bool = False,
) -> PageStatus:
    """识别当前 1920×1080 客户区画面所属的希尔伯特旅馆界面。"""
    if image is None or image.size == 0:
        return PageStatus("unknown", "空图像")

    if isinstance(ocr, OcrEngine) and is_high_performance_mode():
        return _detect_hilbert_page_parallel(image, ocr, layout=layout, fast_in_run=fast_in_run)

    # 0. 最高优先级硬红线：补充精力/充值/消费风险弹窗立刻拦截（同时复用 center_popup 给结算确认与战斗失败判定，零额外开销）
    center_popup = ocr.read(image, roi=layout.roi_center_popup)
    if find_text(center_popup, _REFILL_BLOCK_WORDS, min_confidence=0.70) is not None:
        return PageStatus("refill_blocked", "检测到补充精力/购买风险弹窗，已触发硬拦截", ("refill_blocked",))

    # 1. 通用教程/引导弹窗（希尔伯特旅馆-xxx + 底部居中「确定」）
    tut_confirm = find_text(ocr.read(image, roi=layout.roi_tutorial_confirm), ["确定"], min_confidence=0.75)
    if tut_confirm is not None:
        tut_title = ocr.read(image, roi=layout.roi_tutorial_title)
        if find_text(tut_title, ["希尔伯特旅馆", "住宿激励", "会员特权", "说明"], min_confidence=0.65) is not None:
            return PageStatus("tutorial", "检测到希尔伯特旅馆首次机制教程弹窗", ("确定",))

    # 2. 通用奖励获得页（已获得 / 获得纪念品 / 获得礼宾卡 / 获得催化剂 + 点击空白关闭）
    close_lines = ocr.read(image, roi=layout.roi_obtained_close)
    if find_text(close_lines, ["点击空白处关闭", "点击空白区域关闭", "点击空白"], min_confidence=0.68) is not None:
        return PageStatus("obtained", "检测到奖励获得弹窗（点击空白处关闭）", ("点击空白",))

    # 3. 住宿激励消耗精力弹窗（标题「住宿激励」+ 底部「放弃/单倍领取/双倍领取」）
    inc_btns = ocr.read(image, roi=layout.roi_incentive_buttons)
    if find_text(inc_btns, ["单倍领取", "双倍领取"], min_confidence=0.70) is not None:
        return PageStatus("incentive_popup", "检测到住宿激励消耗精力弹窗", ("住宿激励",))

    # 3.5 中途退出战斗后的「客房寻珍 · 当前进度可获得以上奖励，是否结算?」确认弹窗
    if find_text(center_popup, ["是否结算", "当前进度可获得以上奖励", "当前进度可获得"], min_confidence=0.65) is not None:
        settle_btns = ocr.read(image, roi=layout.roi_settle_buttons)
        if find_text(settle_btns, ["确认"], min_confidence=0.68) is not None:
            return PageStatus("settle_confirm", "检测到退本结算确认弹窗（是否结算）", ("是否结算", "确认"))

    # 4. 顶部居中强特征页（退房离店 / 住宿中止总战报）与战斗失败页
    top_center = ocr.read(image, roi=layout.roi_top_center)
    if find_text(top_center, ["退房离店", "住宿中止"], min_confidence=0.72) is not None:
        res_btns = ocr.read(image, roi=layout.roi_result_buttons)
        if find_text(res_btns, ["重新挑战", "退出"], min_confidence=0.70) is not None:
            return PageStatus("result_summary", "检测到旅馆结算总战报页", ("退出", "重新挑战"))
    if find_text(center_popup, ["战斗失败"], min_confidence=0.72) is not None:
        res_btns = ocr.read(image, roi=layout.roi_result_buttons)
        if find_text(res_btns, ["终止并结算", "重新挑战"], min_confidence=0.70) is not None:
            return PageStatus("combat_failed", "检测到局内战斗失败页", ("战斗失败",))
    if find_text(center_popup, ["是否结算"], min_confidence=0.72) is not None:
        return PageStatus("settle_confirm", "检测到终止并结算二次确认弹窗", ("是否结算",))

    # 5. 左上主标题页快判（催化剂选择 / 礼宾卡选择 / 纪念品选择 / 催化剂重塑 / 商店 / 暂停中 / 积分兑换）
    tl_lines = ocr.read(image, roi=layout.roi_top_left_title)
    if find_text(tl_lines, ["暂停中"], min_confidence=0.72) is not None:
        return PageStatus("pause_menu", "检测到局内 Esc 暂停菜单", ("暂停中",))
    if find_text(tl_lines, ["催化剂重塑"], min_confidence=0.70) is not None:
        return PageStatus("catalyst_recast", "检测到催化剂重塑页面", ("催化剂重塑",))
    for card_kw in ("催化剂选择", "礼宾卡选择", "纪念品选择"):
        if find_text(tl_lines, [card_kw], min_confidence=0.70) is not None:
            return PageStatus("card_select", f"检测到三选一页面（{card_kw}）", (card_kw,))
    if find_text(tl_lines, ["商店"], min_confidence=0.75) is not None:
        if find_text(ocr.read(image, roi=layout.roi_shop_buy_btn), ["购买"], min_confidence=0.65) is not None:
            return PageStatus("shop", "检测到局内补给商店页面", ("商店", "购买"))
    if find_text(tl_lines, ["积分兑换"], min_confidence=0.68) is not None:
        return PageStatus("points_exchange", "检测到积分兑换领奖页", ("积分兑换",))

    # 6. 局内热路径（战斗中 / 局内探索房间 / 随机事件对话）
    if is_hilbert_combat(image, ocr, layout=layout):
        return PageStatus("combat", "检测到希尔伯特旅馆战斗中", ("combat",))

    run_hud = ocr.read(image, roi=layout.roi_run_hud)
    has_progress = find_text(run_hud, ["进度"], min_confidence=0.68) is not None
    if has_progress:
        prog_hud = _parse_room_progress_from_lines(run_hud)
        if has_door_task(run_hud, min_confidence=0.68):
            return PageStatus("room_door_select", "局内脱战：等待选择下一扇门", ("选择一扇门",))
        if find_text(run_hud, ["与目标交互后开启战斗", "与目标交互后进行随机事件", "与目标交互"], min_confidence=0.65) is not None:
            return PageStatus("room_pre_interact", "局内等待与目标交互开启战斗或事件", ("与目标交互",))
        if find_text(run_hud, ["交互后结算本局", "结算本局", "退房离店"], min_confidence=0.65) is not None:
            return PageStatus("room_checkout", "局内终局房间：等待交互「退房离店」结算", ("交互后结算本局",))
        if (
            (prog_hud is None or prog_hud[0] >= prog_hud[1])
            and find_text(run_hud, ["消耗精力换取奖励", "换取奖励"], min_confidence=0.65) is not None
        ):
            return PageStatus("room_checkout", "局内终局房间：等待交互「退房离店」结算", ("交互后结算本局",))
        # 终局 12/12（或 8/8）时若 3D 浮标「退房离店」恰好重叠在左上「交互后结算本局」文字上导致错字，按满进度兜底识别为终局退房
        if prog_hud is not None and prog_hud[1] >= 4 and prog_hud[0] >= prog_hud[1]:
            return PageStatus("room_checkout", f"局内终局房间（进度 {prog_hud[0]}/{prog_hud[1]}）：等待交互「退房离店」结算", ("room_checkout",))
        if find_event_choices(image, ocr, layout=layout) or is_event_dialog_visible(image, ocr, layout=layout):
            return PageStatus("event_dialog", "检测到随机事件对话或选项", ("event_dialog",))
        # 左上明确处于局内房间（含「进度」）但目标文案暂未刷出时，跳过大厅/编队/待办等全部外层 ROI 扫描
        return PageStatus("unknown", "局内房间过渡帧（跳过外层页面扫描）")

    if fast_in_run:
        # 局内快速剪枝：已覆盖所有局内页面、弹窗、结算与防消费红线，跳过 9 个外层大厅/编队/待办 ROI 大幅降 CPU
        return PageStatus("unknown", "局内过场/加载等待（快速剪枝）")

    # 7. 推荐搭档弹窗 & 编队页
    rec_title = ocr.read(image, roi=layout.roi_rec_popup_title)
    if find_text(rec_title, ["推荐搭档"], min_confidence=0.72) is not None:
        return PageStatus("recommend_popup", "检测到推荐搭档弹窗", ("推荐搭档",))

    team_tabs = ocr.read(image, roi=layout.roi_team_tabs)
    if find_text(team_tabs, ["选择角色", "搭档预览"], min_confidence=0.72) is not None:
        return PageStatus("team_select", "检测到旅馆配置阵容页面", ("选择角色",))

    # 8. 每周报酬浮层（标题「每周报酬」+ 右下「功绩进度」）& 积分兑换左侧超大主标题兜底（防左上 OSD 干扰）
    weekly_title = ocr.read(image, roi=layout.roi_weekly_title)
    if find_text(weekly_title, ["每周报酬"], min_confidence=0.72) is not None:
        if find_text(ocr.read(image, roi=layout.roi_weekly_progress), ["功绩进度", "/3000"], min_confidence=0.65) is not None:
            return PageStatus("weekly_rewards", "检测到每周报酬浮层", ("每周报酬",))

    points_hero = ocr.read(image, roi=layout.roi_points_hero)
    if find_text(points_hero, ["积分等级"], min_confidence=0.72) is not None:
        return PageStatus("points_exchange", "检测到积分兑换领奖页（左侧主标题锚点）", ("积分等级",))

    if find_text(ocr.read(image, roi=layout.roi_item_detail_title), ["道具详情"], min_confidence=0.75) is not None:
        return PageStatus("item_detail", "检测到道具详情弹窗（按 Esc 安全关闭）", ("道具详情",))

    # 9. 层级难度页 vs 旅馆主大厅
    tier_action = ocr.read(image, roi=layout.roi_tier_bottom_action)
    if find_text(tier_action, ["配置阵容", "登记入住", "续订客房", "终止并结算", "自选奖励"], min_confidence=0.72) is not None:
        if find_text(ocr.read(image, roi=layout.roi_tier_right_info), ["通关消费积分", "推荐队伍等级", "辉煌岁月", "窃语与秘辛", "摩登时代"], min_confidence=0.65) is not None:
            return PageStatus("tier_select", "检测到旅馆层级难度与阵容预览页", ("tier_select",))

    lobby_tiers = ocr.read(image, roi=layout.roi_lobby_tiers)
    if find_text(lobby_tiers, ["辉煌岁月层级", "窃语与秘辛层级", "摩登时代层级"], min_confidence=0.70) is not None:
        return PageStatus("lobby", "检测到希尔伯特旅馆主大厅", ("lobby",))

    # 10. 待办事项「希尔伯特旅馆」页 & 大世界旅馆马车门口
    todo_tabs = ocr.read(image, roi=layout.roi_todo_tabs)
    if find_text(todo_tabs, ["希尔伯特旅馆"], min_confidence=0.70) is not None and find_text(todo_tabs, ["历练", "城中漫游"], min_confidence=0.68) is not None:
        return PageStatus("todo_hilbert", "检测到待办事项·希尔伯特旅馆入口页", ("待办事项", "希尔伯特旅馆"))

    if find_interact_prompt(image, ocr, layout=layout) == "希尔伯特旅馆":
        return PageStatus("world_door", "检测到旅馆马车门口 [F] 希尔伯特旅馆交互提示", ("希尔伯特旅馆",))

    return PageStatus("unknown", "未识别到已知希尔伯特旅馆界面")
