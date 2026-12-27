"""历练清体力任务：支持 5 大分类（日常筹备 / 行装整顿 / 手法积累 / 潜质探索 / 重案回顾）自动进本、选阶、战斗、寻光团领奖与原地连刷。

安全硬边界（基于 1920×1080 纯客户区实拍校准）：
- 绝不点击右上角 `+` 买体力，硬拦截任何「补充精力 / 精力不足 / 购买 / 晶体 / 稳定剂 / 充值」弹窗；
- 领奖确认区物理隔离在右侧 x>=0.50，硬禁误点左侧「放弃奖励」；
- 仅消耗自然精力：30 精力副本支持 x2（耗60）或 x1（耗30），重案回顾单次耗 60 且遵守本周奖励次数限制；全程支持 F8 秒停且必释放按键。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import cv2
import numpy as np

from svhp.capture import BlackFrameError
from svhp.coords import NormBox
from svhp.engine import BotContext, TaskTimeoutError, register_task
from svhp.tasks.nav import ROI_HUD_KEYS, detect_page
from svhp.tasks.todo import ROI_TABS as ROI_TODO_TABS
from svhp.vision import MatchResult, OcrBox, OcrEngine, find_text

log = logging.getLogger("svhp")

# ---------- 1920×1080 实拍校准 ROI ----------
ROI_HUB_STAMINA: NormBox = (0.78, 0.02, 0.90, 0.10)      # 历练页右上精力（避开 x>0.89 的 + 号）
ROI_LEFT_CATS: NormBox = (0.12, 0.25, 0.28, 0.86)        # 历练左侧分类栏（含 6 项完整分类）
ROI_PREP_CARDS: NormBox = (0.28, 0.26, 0.90, 0.52)       # 日常筹备三张副本卡片区（兼容保留）
ROI_CARDS_AREA: NormBox = (0.27, 0.25, 0.90, 0.85)       # 历练右侧通用卡片区（兼容竖卡与 2×3/3×3 网格卡）
ROI_MAP_TP: NormBox = (0.72, 0.84, 0.96, 0.96)           # 地图页右下「快速移动」
ROI_INTERACT: NormBox = (0.45, 0.48, 0.68, 0.56)         # 大世界中央交互提示「F 开启历练 / 领取奖励」
ROI_HOURGLASS_BANNER: NormBox = (0.22, 0.04, 0.80, 0.55) # 传送落地后沙漏/钟楼/表盘上方悬浮标识（上扩至 0.04 覆盖行装整顿）
ROI_STAGE_STAMINA: NormBox = (0.81, 0.02, 0.93, 0.10)    # 选阶页右上精力
ROI_STAGE_WEEKLY: NormBox = (0.01, 0.08, 0.26, 0.14)     # 重案回顾选阶页左上「本周可收取奖励次数：x/3」
ROI_STAGE_LIST: NormBox = (0.01, 0.09, 0.22, 0.62)       # 选阶页左侧阶级列表（一阶~六阶）
ROI_STAGE_DETAIL: NormBox = (0.73, 0.08, 0.98, 0.18)     # 选阶页右上当前已选阶级详情标题
ROI_STAGE_ENTER: NormBox = (0.74, 0.84, 0.98, 0.96)      # 选阶页右下「进入历练」
ROI_TEAM_START: NormBox = (0.78, 0.84, 0.99, 0.97)       # 搭档编队确认页右下「开始战斗」（重案回顾等）
ROI_COMBAT_OBJ: NormBox = (0.01, 0.21, 0.24, 0.31)       # 战斗左侧「击败所有敌人：x/y / 击败“xxx” / 历练完成」
ROI_COMBAT_HINTS: NormBox = (0.90, 0.45, 0.99, 0.66)     # 战斗右侧「简化模式 / 锁定 / 化解 / 闪避」
ROI_DEFEND_PROMPT: NormBox = (0.38, 0.44, 0.62, 0.76)    # 简化模式子弹时间中央「化解 / 闪避」提示
ROI_REWARD_MARKER: NormBox = (0.16, 0.14, 0.84, 0.72)    # 战后视野中景短距离光团标记（避开左侧主线距离）
ROI_REWARD_GLOW: NormBox = (0.10, 0.18, 0.90, 0.66)      # 战后蓝紫白发光奖励无限环视觉检测区（避开四周HUD与底部地砖反光）
ROI_POPUP_STAMINA: NormBox = (0.86, 0.02, 0.99, 0.09)    # 领奖倍率弹窗右上精力
ROI_POPUP_BODY: NormBox = (0.24, 0.24, 0.76, 0.78)       # 弹窗正文（含风险买体力拦截与 x1/x2 选项）
ROI_POPUP_CONFIRM: NormBox = (0.50, 0.65, 0.72, 0.77)    # 仅右侧「领取奖励」，物理隔离左侧「放弃奖励」
ROI_RESULT_TITLE: NormBox = (0.40, 0.18, 0.60, 0.28)     # 结算页顶部「历练成功」
ROI_RESULT_BTNS: NormBox = (0.25, 0.85, 0.75, 0.96)      # 结算页底部「退出历练 / 再来一次」

SINGLE_COST = 30
DOUBLE_COST = 60
WEEKLY_BOSS_COST = 60
MAX_ROUNDS_SAFE = 10
POST_COMBAT_SETTLE_S = 2.5  # 战斗结束后静候光团与距离浮标生成稳定的时长（秒）

_STAMINA_RE = re.compile(r"(\d{1,3})\s*/\s*(\d{2,3})")
_WEEKLY_RE = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})")
_OBJ_PROGRESS_RE = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})")
_SHORT_DIST_RE = re.compile(r"^(\d{1,2})\s*M$", re.IGNORECASE)
_REFILL_BLOCK_WORDS = ("补充精力", "精力不足", "购买精力", "使用晶体", "消耗晶体", "稳定剂", "充值", "购买")

STAMINA_CATEGORIES: tuple[str, ...] = (
    "日常筹备",
    "行装整顿",
    "手法积累",
    "潜质探索",
    "重案回顾",
)

STAGE_TIERS: tuple[tuple[int, str], ...] = (
    (0, "自动最高阶（推荐）"),
    (1, "一阶"),
    (2, "二阶"),
    (3, "三阶"),
    (4, "四阶"),
    (5, "五阶"),
    (6, "六阶"),
)
_STAGE_TIER_NAMES: dict[int, str] = {
    1: "一阶",
    2: "二阶",
    3: "三阶",
    4: "四阶",
    5: "五阶",
    6: "六阶",
}


@dataclass(frozen=True)
class StaminaTargetSpec:
    name: str
    desc: str
    card_roi: NormBox
    go_norm: tuple[float, float]
    category: str = "日常筹备"
    layout: str = "grid"              # "grid"（横版多列卡）| "tall"（竖版长卡）
    scroll_axis: str = "none"         # "none" | "horizontal" | "vertical"
    single_cost: int = SINGLE_COST    # 单次消耗精力（30 或 60）
    allow_double: bool = True         # 是否支持双倍领取（重案回顾为 False）
    direct_stage_page: bool = False   # 点击「前往」是否直达选阶页（重案回顾为 True）
    has_weekly_limit: bool = False    # 选阶页是否含「本周可收取奖励次数」（重案回顾为 True）
    has_team_confirm: bool = False    # 点「进入历练」后是否经过搭档「开始战斗」确认页
    has_intro_cg: bool = False        # 进本后是否有约 10s 不可操作开场 CG


# 5 大分类、25 个副本（前 3 项保持原有日常筹备顺序以严格向后兼容）
STAMINA_TARGETS: tuple[StaminaTargetSpec, ...] = (
    # --- 日常筹备（1×3 横卡，30 精力，支持双倍） ---
    StaminaTargetSpec("实战锻炼", "阅历提升材料（经验书）", (0.28, 0.27, 0.50, 0.50), (0.453, 0.426), category="日常筹备"),
    StaminaTargetSpec("动机分析", "动机加深材料", (0.48, 0.27, 0.70, 0.50), (0.651, 0.426), category="日常筹备"),
    StaminaTargetSpec("资金筹集", "盎司（基础货币）", (0.68, 0.27, 0.90, 0.50), (0.849, 0.426), category="日常筹备"),
    # --- 行装整顿（4 列竖卡横向拖拽翻页，30 精力，支持双倍） ---
    StaminaTargetSpec("狼王的狩猎", "火与烬 / 城市的螺丝", (0.28, 0.27, 0.43, 0.82), (0.351, 0.775), category="行装整顿", layout="tall", scroll_axis="horizontal"),
    StaminaTargetSpec("督察的管制", "嗨，方块杰克 / 狩猎与被猎", (0.43, 0.27, 0.58, 0.82), (0.498, 0.774), category="行装整顿", layout="tall", scroll_axis="horizontal"),
    StaminaTargetSpec("乱党的骚动", "服务与保护 / 精英主义", (0.57, 0.27, 0.73, 0.82), (0.645, 0.774), category="行装整顿", layout="tall", scroll_axis="horizontal"),
    StaminaTargetSpec("滚石的炮火", "天授君权 / 生命伪像", (0.72, 0.27, 0.88, 0.82), (0.793, 0.774), category="行装整顿", layout="tall", scroll_axis="horizontal"),
    StaminaTargetSpec("异国的挑战", "街头泥土联盟 / 侍从的准则", (0.28, 0.27, 0.88, 0.82), (0.501, 0.774), category="行装整顿", layout="tall", scroll_axis="horizontal"),
    StaminaTargetSpec("骑士的决斗", "比银河更早的光 / 医者的宣誓", (0.28, 0.27, 0.88, 0.82), (0.648, 0.774), category="行装整顿", layout="tall", scroll_axis="horizontal"),
    StaminaTargetSpec("飞驰的灯影", "百年学术积累 / 降灵的私语", (0.28, 0.27, 0.88, 0.82), (0.796, 0.774), category="行装整顿", layout="tall", scroll_axis="horizontal"),
    StaminaTargetSpec("逃犯的计谋", "群花与命运 / 天生银汤匙", (0.28, 0.27, 0.88, 0.82), (0.794, 0.775), category="行装整顿", layout="tall", scroll_axis="horizontal"),
    # --- 手法积累（2×3 横卡，30 精力，支持双倍） ---
    StaminaTargetSpec("英雄的道路", "手法钻研材料-英雄", (0.28, 0.27, 0.50, 0.47), (0.454, 0.425), category="手法积累"),
    StaminaTargetSpec("护卫的刚韧", "手法钻研材料-护卫", (0.48, 0.27, 0.70, 0.47), (0.651, 0.425), category="手法积累"),
    StaminaTargetSpec("凶手的执意", "手法钻研材料-凶手", (0.68, 0.27, 0.90, 0.47), (0.849, 0.425), category="手法积累"),
    StaminaTargetSpec("亡者的谕示", "手法钻研材料-亡者", (0.28, 0.46, 0.50, 0.67), (0.453, 0.617), category="手法积累"),
    StaminaTargetSpec("救星的援手", "手法钻研材料-救星", (0.48, 0.46, 0.70, 0.67), (0.651, 0.617), category="手法积累"),
    StaminaTargetSpec("证人的裁决", "手法钻研材料-证人", (0.68, 0.46, 0.90, 0.67), (0.849, 0.617), category="手法积累"),
    # --- 潜质探索（3 列多行横卡，第 3 行需下滚，30 精力，支持双倍） ---
    StaminaTargetSpec("燃烧实验", "潜质突破材料-燃烧", (0.28, 0.27, 0.50, 0.47), (0.454, 0.425), category="潜质探索", scroll_axis="vertical"),
    StaminaTargetSpec("凝结实验", "潜质突破材料-凝结", (0.48, 0.27, 0.70, 0.47), (0.651, 0.425), category="潜质探索", scroll_axis="vertical"),
    StaminaTargetSpec("电激实验", "潜质突破材料-电激", (0.68, 0.27, 0.90, 0.47), (0.849, 0.425), category="潜质探索", scroll_axis="vertical"),
    StaminaTargetSpec("重力实验", "潜质突破材料-重力", (0.28, 0.46, 0.50, 0.67), (0.453, 0.617), category="潜质探索", scroll_axis="vertical"),
    StaminaTargetSpec("辐射实验", "潜质突破材料-辐射", (0.48, 0.46, 0.70, 0.67), (0.651, 0.617), category="潜质探索", scroll_axis="vertical"),
    StaminaTargetSpec("纯化实验", "潜质突破材料-纯化", (0.68, 0.46, 0.90, 0.67), (0.849, 0.617), category="潜质探索", scroll_axis="vertical"),
    StaminaTargetSpec("腐化实验", "潜质突破材料-腐化", (0.28, 0.54, 0.50, 0.78), (0.453, 0.713), category="潜质探索", scroll_axis="vertical"),
    # --- 重案回顾（竖卡，60 精力单倍，点前往直达选阶页，含周次数限制 + 搭档编队页 + 10s 开场 CG） ---
    StaminaTargetSpec(
        "永恒与瞬息",
        "瓶中小人胚胎（60精力/周限3次）",
        (0.28, 0.27, 0.43, 0.82),
        (0.350, 0.775),
        category="重案回顾",
        layout="tall",
        scroll_axis="none",
        single_cost=WEEKLY_BOSS_COST,
        allow_double=False,
        direct_stage_page=True,
        has_weekly_limit=True,
        has_team_confirm=True,
        has_intro_cg=True,
    ),
)
DEFAULT_STAMINA_TARGET = STAMINA_TARGETS[0].name
_TARGET_MAP: dict[str, StaminaTargetSpec] = {t.name: t for t in STAMINA_TARGETS}


def list_stamina_categories() -> tuple[str, ...]:
    """返回全部支持的历练分类（保持展示顺序）。"""
    return STAMINA_CATEGORIES


def stamina_targets_by_category(category: str) -> tuple[StaminaTargetSpec, ...]:
    """返回指定历练分类下的全部副本配置。"""
    cat = str(category or "").strip()
    return tuple(t for t in STAMINA_TARGETS if t.category == cat)


def stage_tier_label(tier: int) -> str:
    """将选阶数值转为中文标签（0 -> '自动最高阶'，1..6 -> '一阶'..'六阶'）。"""
    return _STAGE_TIER_NAMES.get(int(tier), "自动最高阶")


@dataclass(frozen=True)
class StaminaPlanItem:
    """体力排班单项：目标副本名称与计划轮数（1..MAX_ROUNDS_SAFE）。"""

    target: str
    rounds: int = 1

    def to_dict(self) -> dict:
        return {"target": self.target, "rounds": int(self.rounds)}


DEFAULT_STAMINA_QUEUE: tuple[StaminaPlanItem, ...] = (
    StaminaPlanItem("实战锻炼", 1),
    StaminaPlanItem("动机分析", 2),
    StaminaPlanItem("资金筹集", 1),
)


def normalize_stamina_queue(raw) -> tuple[StaminaPlanItem, ...]:
    """规范化排班队列：仅保留有效日常筹备目标，轮数夹紧在 1..MAX_ROUNDS_SAFE。"""
    if not isinstance(raw, (list, tuple)):
        return ()
    items: list[StaminaPlanItem] = []
    for elem in raw:
        if isinstance(elem, StaminaPlanItem):
            tname, rraw = elem.target, elem.rounds
        elif isinstance(elem, dict):
            tname, rraw = elem.get("target"), elem.get("rounds", 1)
        else:
            continue
        key = str(tname or "").strip()
        if key not in _TARGET_MAP:
            continue
        try:
            rounds = int(rraw)
        except (TypeError, ValueError):
            continue
        if rounds <= 0:
            continue
        rounds = min(MAX_ROUNDS_SAFE, rounds)
        items.append(StaminaPlanItem(key, rounds))
    return tuple(items)


def format_stamina_queue(queue: list[StaminaPlanItem] | tuple[StaminaPlanItem, ...]) -> str:
    """生成紧凑排班文案（如「实战锻炼×1 → 动机分析×2 → 资金筹集×1」）。"""
    if not queue:
        return "未配置"
    return " → ".join(f"{item.target}×{item.rounds}" for item in queue)

COMBAT_MODES: tuple[tuple[str, str], ...] = (
    ("auto", "自动识别（推荐：简化优先，否则主C）"),
    ("simplified", "官方简化模式（左键连击 + 子弹时间应对）"),
    ("main_carry", "主C站场 + 队友放Q（以主C位为主）"),
    ("rotation", "4人平均轮切（1→2→3→4 依次输出）"),
)
_VALID_COMBAT_MODES = {m[0] for m in COMBAT_MODES}

CLAIM_MODES: tuple[tuple[str, str], ...] = (
    ("double", "优先双倍 · 满60耗60"),
    ("single", "单倍领取 · 每轮耗30"),
)
_VALID_CLAIM_MODES = {m[0] for m in CLAIM_MODES}


@dataclass(frozen=True)
class CombatConfig:
    """战斗、选阶、领奖倍率与战后寻光团策略配置（供 GUI「设置」页与脚本复用）。"""

    mode: str = "auto"
    main_slot: int = 1
    sub_q_slots: tuple[int, ...] = (2, 3, 4)
    sub_q_interval_s: float = 16.0
    auto_defend: bool = True
    reward_timeout_s: float = 65.0
    claim_mode: str = "double"
    stage_tier: int = 0  # 0=自动最高阶，1..6=一阶..六阶
    auto_night_time: bool = True  # 清体力前自动将白天/黄昏调至深夜 0:00（提升室外光团识别率）

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "main_slot": int(self.main_slot),
            "sub_q_slots": list(self.sub_q_slots),
            "sub_q_interval_s": float(self.sub_q_interval_s),
            "auto_defend": bool(self.auto_defend),
            "reward_timeout_s": float(self.reward_timeout_s),
            "claim_mode": self.claim_mode,
            "stage_tier": int(self.stage_tier),
            "auto_night_time": bool(self.auto_night_time),
        }


def normalize_combat_config(raw: CombatConfig | dict | None = None) -> CombatConfig:
    """校验并规范化战斗策略配置，确保越界或旧配置安全回退。"""
    if isinstance(raw, CombatConfig):
        data = raw.to_dict()
    elif isinstance(raw, dict):
        data = raw
    else:
        return CombatConfig()

    mode = str(data.get("mode") or "auto").strip()
    if mode not in _VALID_COMBAT_MODES:
        mode = "auto"

    try:
        main_slot = int(data.get("main_slot", 1))
    except (TypeError, ValueError):
        main_slot = 1
    main_slot = max(1, min(4, main_slot))

    raw_subs = data.get("sub_q_slots", (2, 3, 4))
    subs: list[int] = []
    if isinstance(raw_subs, (list, tuple, set)):
        for item in raw_subs:
            try:
                slot = int(item)
            except (TypeError, ValueError):
                continue
            if 1 <= slot <= 4 and slot != main_slot and slot not in subs:
                subs.append(slot)
    subs.sort()

    try:
        sub_interval = float(data.get("sub_q_interval_s", 16.0))
    except (TypeError, ValueError):
        sub_interval = 16.0
    sub_interval = max(0.0, min(120.0, sub_interval))

    auto_defend = bool(data.get("auto_defend", True))

    try:
        reward_timeout_s = float(data.get("reward_timeout_s", 65.0))
    except (TypeError, ValueError):
        reward_timeout_s = 65.0
    reward_timeout_s = max(20.0, min(180.0, reward_timeout_s))

    claim_mode = str(data.get("claim_mode") or "double").strip()
    if claim_mode not in _VALID_CLAIM_MODES:
        claim_mode = "double"

    try:
        stage_tier = int(data.get("stage_tier", 0))
    except (TypeError, ValueError):
        stage_tier = 0
    stage_tier = max(0, min(6, stage_tier))

    auto_night_time = bool(data.get("auto_night_time", True))

    return CombatConfig(
        mode=mode,
        main_slot=main_slot,
        sub_q_slots=tuple(subs),
        sub_q_interval_s=sub_interval,
        auto_defend=auto_defend,
        reward_timeout_s=reward_timeout_s,
        claim_mode=claim_mode,
        stage_tier=stage_tier,
        auto_night_time=auto_night_time,
    )


def combat_mode_label(mode: str) -> str:
    for key, label in COMBAT_MODES:
        if key == mode:
            return label.split("（")[0]
    return "自动识别"


def resolve_stamina_target(name: str | None) -> StaminaTargetSpec:
    key = str(name or "").strip()
    return _TARGET_MAP.get(key, STAMINA_TARGETS[0])


def parse_stamina(lines: list[OcrBox]) -> tuple[int, int] | None:
    """从 OCR 文本行中解析 `当前精力/上限`（如 240/240）。"""
    for line in lines:
        if line.confidence < 0.65:
            continue
        m = _STAMINA_RE.search(line.text.replace(" ", ""))
        if not m:
            continue
        cur, cap = int(m.group(1)), int(m.group(2))
        if 0 <= cur <= 999 and 60 <= cap <= 500:
            return cur, cap
    return None


def parse_weekly_remaining(lines: list[OcrBox]) -> tuple[int, int] | None:
    """从重案回顾选阶页左上解析 `本周可收取奖励次数：x/3`，返回 (剩余次数, 上限)。"""
    for line in lines:
        if line.confidence < 0.65:
            continue
        compact = line.text.replace(" ", "")
        if "次数" not in compact and "本周" not in compact and "奖励" not in compact:
            continue
        m = _WEEKLY_RE.search(compact)
        if not m:
            continue
        rem, cap = int(m.group(1)), int(m.group(2))
        if 0 <= rem <= cap and 1 <= cap <= 20:
            return rem, cap
    return None


def is_lilian_page(image: np.ndarray, ocr: OcrEngine) -> bool:
    """判断当前是否处于「待办事项 -> 历练」页面。"""
    if parse_stamina(ocr.read(image, roi=ROI_HUB_STAMINA)) is None:
        return False
    cats = ocr.read(image, roi=ROI_LEFT_CATS)
    return find_text(cats, ["日常筹备", "潜质探索", "行装整顿", "手法积累", "重案回顾"], min_confidence=0.70) is not None


def parse_combat_progress(lines: list[OcrBox]) -> tuple[int, int] | None:
    """从左侧战斗目标栏解析 `已击败/总数`（如 `击败所有敌人：3/10`）。"""
    for line in lines:
        if line.confidence < 0.65:
            continue
        m = _OBJ_PROGRESS_RE.search(line.text.replace(" ", ""))
        if not m:
            continue
        done, total = int(m.group(1)), int(m.group(2))
        if 0 <= done <= total and 1 <= total <= 99:
            return done, total
    return None


def _has_overworld_hud(image: np.ndarray, ocr: OcrEngine) -> bool:
    """判断右下角是否显示大世界非战斗探索键位（功能轮盘 / 召唤马匹 / 跳跃），与历练战斗技能栏物理互斥。"""
    hud_lines = ocr.read(image, roi=ROI_HUD_KEYS)
    return find_text(hud_lines, ["功能轮盘", "召唤马匹", "跳跃"], min_confidence=0.70) is not None


def _has_defeat_objective(obj_lines: list[OcrBox]) -> bool:
    """判断左侧目标栏是否出现独立战斗目标（以「击败」开头，防大世界支线任务文案中间夹杂「击败」误触）。"""
    for line in obj_lines:
        if line.confidence < 0.65:
            continue
        txt = line.text.strip().lstrip("·•-— ")
        if txt.startswith("击败"):
            return True
    return False


def is_in_combat(image: np.ndarray, ocr: OcrEngine) -> bool:
    """判断是否处于历练战斗中（兼容小怪计数「击败所有敌人：x/y」、Boss 目标「击败“xxx”」与右侧操作提示，严格排除大世界追踪任务）。"""
    obj_lines = ocr.read(image, roi=ROI_COMBAT_OBJ)
    if find_text(obj_lines, ["历练完成"], min_confidence=0.70) is not None:
        return False
    prog = parse_combat_progress(obj_lines)
    if prog is not None:
        return prog[0] < prog[1]
    if _has_defeat_objective(obj_lines):
        if _has_overworld_hud(image, ocr):
            return False
        return True
    hints = ocr.read(image, roi=ROI_COMBAT_HINTS)
    has_lock = find_text(hints, ["锁定"], min_confidence=0.70) is not None
    has_dodge = find_text(hints, ["闪避", "化解"], min_confidence=0.70) is not None
    return has_lock and has_dodge


def is_simplified_combat(image: np.ndarray, ocr: OcrEngine) -> bool:
    """判断右侧操作提示栏是否显示「简化模式」。"""
    hints = ocr.read(image, roi=ROI_COMBAT_HINTS)
    return find_text(hints, ["简化模式", "简化"], min_confidence=0.65) is not None


def find_defend_prompt(image: np.ndarray, ocr: OcrEngine) -> str | None:
    """检测简化模式子弹时间中央应对提示：返回 'dodge'（红光闪避）/ 'parry'（黄光化解）或 None。"""
    lines = ocr.read(image, roi=ROI_DEFEND_PROMPT)
    # 红光攻击无法化解只能闪避，优先级更高
    if find_text(lines, ["闪避"], min_confidence=0.65) is not None:
        return "dodge"
    if find_text(lines, ["化解"], min_confidence=0.65) is not None:
        return "parry"
    return None


def _inspect_combat_frame(image: np.ndarray, ocr: OcrEngine) -> tuple[bool, str | None]:
    """单帧轻量判定战斗状态（避免在明确战斗中重复跑弹窗/结算/光团 OCR）。

    返回 (in_combat, end_reason)。
    """
    obj_lines = ocr.read(image, roi=ROI_COMBAT_OBJ)
    if find_text(obj_lines, ["历练完成"], min_confidence=0.70) is not None:
        return False, "检测到左侧「历练完成」"
    prog = parse_combat_progress(obj_lines)
    if prog is not None:
        if prog[0] >= prog[1]:
            return False, f"战斗目标已完成（{prog[0]}/{prog[1]}）"
        # 左侧明确还有未击败敌人：直接判定仍在战斗中，省掉其余战后 OCR
        return True, None

    if _has_defeat_objective(obj_lines) and not _has_overworld_hud(image, ocr):
        return True, None

    # 未见到左侧战斗目标时，先查战后强正证据
    if find_text(ocr.read(image, roi=ROI_INTERACT), ["领取奖励"], min_confidence=0.70) is not None:
        return False, "检测到「领取奖励」提示"
    if find_reward_marker(image, ocr) is not None:
        return False, "检测到战后奖励光团标记"
    popup_status, _, _ = inspect_multiplier_popup(image, ocr)
    if popup_status in ("ready", "refill_blocked"):
        return False, "已打开领奖倍率弹窗"
    if inspect_result_page(image, ocr)[0]:
        return False, "已进入历练结算页"

    # 再兜底检查右侧战斗操作提示
    hints = ocr.read(image, roi=ROI_COMBAT_HINTS)
    has_lock = find_text(hints, ["锁定"], min_confidence=0.70) is not None
    has_dodge = find_text(hints, ["闪避", "化解"], min_confidence=0.70) is not None
    return (has_lock and has_dodge), None


def find_reward_marker(image: np.ndarray, ocr: OcrEngine) -> tuple[int, int, int] | None:
    """在视野中景寻找战后奖励光团的短距标记（返回 (dist_m, cx, cy)，自动过滤 >59m 的远处主线）。"""
    lines = ocr.read(image, roi=ROI_REWARD_MARKER)
    best: tuple[int, int, int] | None = None
    for line in lines:
        if line.confidence < 0.70:
            continue
        m = _SHORT_DIST_RE.match(line.norm_text)
        if not m:
            continue
        dist = int(m.group(1))
        if 1 <= dist <= 59:
            cx, cy = line.center
            if best is None or dist < best[0]:
                best = (dist, cx, cy)
    return best


def find_reward_glow(image: np.ndarray) -> tuple[int, int, int, int] | None:
    """纯视觉检测战后蓝紫白发光奖励无限环（仅在离战寻光团阶段使用，零 OCR 开销）。

    特征：极亮近白核心（V>=238, S<=75）被显著蓝紫/靛紫柔光晕（H in [116,155]）包裹，
    轮廓呈横向椭圆/无限环（0.8 <= bw/bh <= 5.0），且外围大框非大片高亮天空（防蓝天白云误检）。
    返回 (est_dist_m, cx, cy, area) 或 None。
    """
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    x0 = max(0, int(round(ROI_REWARD_GLOW[0] * w)))
    y0 = max(0, int(round(ROI_REWARD_GLOW[1] * h)))
    x1 = min(w, int(round(ROI_REWARD_GLOW[2] * w)))
    y1 = min(h, int(round(ROI_REWARD_GLOW[3] * h)))
    if x1 <= x0 or y1 <= y0:
        return None

    roi = image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    core = ((val >= 238) & (sat <= 75)).astype(np.uint8)
    halo = ((hue >= 100) & (hue <= 155) & (sat >= 22) & (val >= 115)).astype(np.uint8)
    # 奖励光团实测带显著蓝紫/靛紫辉光（H in [116,155]），而晴朗蓝天白云为纯青蓝（H≈100~105）
    purple_halo = ((hue >= 116) & (hue <= 155) & (sat >= 22) & (val >= 115)).astype(np.uint8)

    num, _, stats, centroids = cv2.connectedComponentsWithStats(core, connectivity=8)
    best: tuple[float, int, int, int, int] | None = None
    rh, rw = roi.shape[:2]
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 120 or area > 45000:
            continue
        bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        ratio = bw / max(1, bh)
        if not (0.8 <= ratio <= 5.0):
            continue
        ya, yb = max(0, by - 20), min(rh, by + bh + 20)
        xa, xb = max(0, bx - 25), min(rw, bx + bw + 25)
        halo_score = float(halo[ya:yb, xa:xb].mean())
        purple_score = float(purple_halo[ya:yb, xa:xb].mean())
        if halo_score < 0.22 or purple_score < 0.22:
            continue
        # 拒绝明亮天空大背景中的白云（真光团是局部发光体，外围大框不会整片高亮）
        ya2, yb2 = max(0, by - 60), min(rh, by + bh + 60)
        xa2, xb2 = max(0, bx - 70), min(rw, bx + bw + 70)
        outer_bright = float((val[ya2:yb2, xa2:xb2] >= 180).mean())
        if outer_bright >= 0.72:
            continue
        cx = x0 + int(round(float(centroids[i][0])))
        cy = y0 + int(round(float(centroids[i][1])))
        # 映射回 1920×1080 参考坐标口径的面积
        scale = (1920.0 * 1080.0) / max(1.0, float(w * h))
        ref_area = int(round(area * scale))
        est_dist = 4 if ref_area >= 12000 else (9 if ref_area >= 3000 else 16)
        score = purple_score * 80.0 + halo_score * 30.0 + min(ref_area, 8000) / 40.0
        if best is None or score > best[0]:
            best = (score, est_dist, cx, cy, ref_area)

    if best is None:
        return None
    _, est_dist, cx, cy, ref_area = best
    return est_dist, cx, cy, ref_area


def inspect_multiplier_popup(image: np.ndarray, ocr: OcrEngine) -> tuple[str, int | None, MatchResult | None]:
    """检查领奖倍率弹窗；返回 (status, current_stamina, confirm_btn)。

    status: 'ready' | 'refill_blocked' | 'unknown'
    """
    body = ocr.read(image, roi=ROI_POPUP_BODY)
    if find_text(body, _REFILL_BLOCK_WORDS, min_confidence=0.70) is not None:
        return "refill_blocked", None, None
    if find_text(body, ["消耗精力", "获取奖励", "获取2倍奖励"], min_confidence=0.65) is None:
        return "unknown", None, None
    confirm = find_text(ocr.read(image, roi=ROI_POPUP_CONFIRM), ["领取奖励"], min_confidence=0.75)
    if confirm is None:
        return "unknown", None, None
    st = parse_stamina(ocr.read(image, roi=ROI_POPUP_STAMINA))
    return "ready", (st[0] if st is not None else None), confirm


def inspect_result_page(image: np.ndarray, ocr: OcrEngine) -> tuple[bool, MatchResult | None, MatchResult | None]:
    """检查历练结算页；返回 (is_result, again_btn, exit_btn)。

    常规副本底部为「退出历练 / 再来一次」；重案回顾底部为居中单个「确认」（点击即退出返回大世界）。
    """
    if find_text(ocr.read(image, roi=ROI_RESULT_TITLE), ["历练成功", "历练完成"], min_confidence=0.70) is None:
        return False, None, None
    btns = ocr.read(image, roi=ROI_RESULT_BTNS)
    again = find_text(btns, ["再来一次"], min_confidence=0.75)
    exit_btn = find_text(btns, ["退出历练"], min_confidence=0.75)
    if exit_btn is None:
        exit_btn = find_text(btns, ["确认"], min_confidence=0.75)
    return True, again, exit_btn


def _walk_to_hourglass_and_open(
    ctx: BotContext,
    spec: StaminaTargetSpec,
    *,
    land_timeout_s: float = 20.0,
    approach_timeout_s: float = 25.0,
    max_scan_turns: int = 6,
) -> None:
    """传送落地后接近沙漏并按 F 打开选阶页（含越肩视角偏左保护与 F 补按）。"""
    # 第一段：等待传送落地（出现「开启历练」或恢复到 hud，自动容忍黑屏过场）
    _, landed = ctx.wait_for(
        lambda f: (
            "interact"
            if find_text(ctx.read_ocr(f, roi=ROI_INTERACT), ["开启历练"], min_confidence=0.70) is not None
            else ("hud" if detect_page(f.image, ctx.ocr).page == "hud" else None)
        ),
        timeout_s=land_timeout_s,
        poll_s=0.5,
        desc="传送落地或「开启历练」提示",
    )

    # 第二段：尚未出现「开启历练」时，依据沙漏悬浮标识短步接近
    if landed != "interact":
        deadline = ctx._clock() + max(2.0, float(approach_timeout_s))
        scan_turns = 0
        found_interact = False
        while ctx._clock() < deadline:
            ctx.check_stop()
            try:
                frame = ctx.grab()
            except BlackFrameError:
                ctx.sleep(0.5)
                continue

            if find_text(ctx.read_ocr(frame, roi=ROI_INTERACT), ["开启历练"], min_confidence=0.70) is not None:
                found_interact = True
                break

            banner = find_text(
                ctx.read_ocr(frame, roi=ROI_HOURGLASS_BANNER),
                [spec.name, spec.category],
                min_confidence=0.70,
            )
            if banner is not None:
                scan_turns = 0
                cx_norm = banner.center[0] / 1920.0
                if 0.24 <= cx_norm <= 0.76:
                    # 越肩视角下正对沙漏时标识自然偏左（x≈0.35~0.39），宽带内不转镜头直接大步前进
                    log.info("沙漏标识位于前方宽带内（x=%.3f），大步前进接近...", cx_norm)
                    ctx.hold_key("W", 0.65, cooldown_s=0.20)
                else:
                    dx_norm = cx_norm - 0.50
                    turn_px = max(-320, min(320, int(round(dx_norm * 560))))
                    log.info("沙漏标识偏离前方宽带（x=%.3f），微调镜头 %dpx 后大步接近...", cx_norm, turn_px)
                    ctx.move_rel(turn_px, 0, cooldown_s=0.12)
                    ctx.hold_key("W", 0.55, cooldown_s=0.20)
                continue

            if scan_turns >= max_scan_turns:
                raise TaskTimeoutError(f"未在视野中找到「{spec.name}」沙漏标识（已水平扫描 {max_scan_turns} 次）")
            scan_turns += 1
            log.info("暂未发现「%s」沙漏标识，水平扫描 (%d/%d)...", spec.name, scan_turns, max_scan_turns)
            ctx.move_rel(320, 0, cooldown_s=0.25)

        if not found_interact:
            raise TaskTimeoutError(f"接近沙漏并等待「开启历练」超时（{approach_timeout_s:.0f}s）")

    ctx.press("F", cooldown_s=0.8)


def _wait_stage_enter_with_retry(
    ctx: BotContext,
    *,
    timeout_s: float = 10.0,
    retry_after_s: float = 2.0,
    allow_f_retry: bool = True,
):
    """等待选阶页「进入历练」按钮；若按 F 后仍停留在 hud 且可见「开启历练」，允许补按一次 F。"""
    start = ctx._clock()
    deadline = start + max(1.0, float(timeout_s))
    retry_at = start + max(0.5, float(retry_after_s))
    retried_f = False
    black_logged = False
    while True:
        try:
            frame = ctx.grab()
        except BlackFrameError:
            if not black_logged:
                log.info("检测到全黑过场帧，等待「进入历练」按钮加载完成...")
                black_logged = True
            if ctx._clock() >= deadline:
                raise TaskTimeoutError(f"等待「进入历练」按钮超时（持续黑屏 {timeout_s:.1f}s）")
            ctx.sleep(0.4)
            continue
        black_logged = False

        hit = find_text(ctx.read_ocr(frame, roi=ROI_STAGE_ENTER), ["进入历练"], min_confidence=0.75)
        if hit is not None:
            return frame, hit

        if (
            allow_f_retry
            and not retried_f
            and ctx._clock() >= retry_at
            and find_text(ctx.read_ocr(frame, roi=ROI_INTERACT), ["开启历练"], min_confidence=0.70) is not None
            and detect_page(frame.image, ctx.ocr).page == "hud"
        ):
            log.info("按 F 后仍停留在「开启历练」界面，补按一次 F...")
            retried_f = True
            ctx.press("F", cooldown_s=0.8)
            continue

        if ctx._clock() >= deadline:
            raise TaskTimeoutError(f"等待「进入历练」按钮超时（{timeout_s:.1f}s）")
        ctx.sleep(0.4)


def _match_go_for_title(
    cards_lines: list[OcrBox],
    title_hit: MatchResult,
    spec: StaminaTargetSpec,
    *,
    frame_w: float = 1920.0,
    frame_h: float = 1080.0,
) -> MatchResult | None:
    """根据目标卡片标题坐标，从同一批卡片 OCR 结果中匹配归属该卡片的「前往」按钮。"""
    tx = title_hit.center[0] / max(1.0, frame_w)
    ty = title_hit.center[1] / max(1.0, frame_h)
    best: tuple[float, OcrBox] | None = None
    for line in cards_lines:
        if line.confidence < 0.70 or "前往" not in line.text:
            continue
        gx = line.center[0] / max(1.0, frame_w)
        gy = line.center[1] / max(1.0, frame_h)
        if spec.layout == "tall":
            # 竖版长卡：标题在左上 (y≈0.296)，「前往」在同卡底部中央 (y≈0.774, gx ≈ tx + 0.031)
            if not (tx - 0.05 <= gx <= tx + 0.10 and 0.70 <= gy <= 0.85):
                continue
            dist = abs(gx - (tx + 0.031))
        else:
            # 横版网格卡：标题在右上，「前往」在其正下方偏右 (gx ≈ tx + 0.014, gy ≈ ty + 0.124)
            if not (tx - 0.06 <= gx <= tx + 0.08 and ty + 0.07 <= gy <= ty + 0.18):
                continue
            dist = abs(gx - (tx + 0.014)) + abs(gy - (ty + 0.124))
        if best is None or dist < best[0]:
            best = (dist, line)
    if best is None:
        return None
    return find_text([best[1]], ["前往"], min_confidence=0.70)


def _locate_card_and_go(
    ctx: BotContext,
    frame,
    spec: StaminaTargetSpec,
) -> tuple[MatchResult | None, MatchResult | None]:
    """在当前帧查找目标卡片标题与其「前往」按钮；返回 (title_hit, go_hit)。"""
    img = frame.image
    fw = float(img.shape[1]) if img is not None and img.size else 1920.0
    fh = float(img.shape[0]) if img is not None and img.size else 1080.0

    # 日常筹备优先兼容历史 ROI_PREP_CARDS + spec.card_roi 路径
    if spec.category == "日常筹备":
        prep_lines = ctx.read_ocr(frame, roi=ROI_PREP_CARDS)
        title_hit = find_text(prep_lines, [spec.name], min_confidence=0.70)
        if title_hit is not None:
            go_hit = _match_go_for_title(prep_lines, title_hit, spec, frame_w=fw, frame_h=fh)
            if go_hit is None:
                go_hit = find_text(ctx.read_ocr(frame, roi=spec.card_roi), ["前往"], min_confidence=0.70)
            return title_hit, go_hit

    cards_lines = ctx.read_ocr(frame, roi=ROI_CARDS_AREA)
    title_hit = find_text(cards_lines, [spec.name], min_confidence=0.70)
    if title_hit is None:
        return None, None
    go_hit = _match_go_for_title(cards_lines, title_hit, spec, frame_w=fw, frame_h=fh)
    if go_hit is None and spec.scroll_axis == "none":
        go_hit = find_text(ctx.read_ocr(frame, roi=spec.card_roi), ["前往"], min_confidence=0.70)
    return title_hit, go_hit


def _find_left_category(ctx: BotContext, frame, category: str):
    """在历练左侧分类栏定位指定分类；若未立即可见则轻滚左栏后重试。"""
    cat_hit = find_text(ctx.read_ocr(frame, roi=ROI_LEFT_CATS), [category], min_confidence=0.70)
    if cat_hit is not None:
        return frame, cat_hit
    for clicks in (-4, 4):
        ctx.scroll_norm(0.19, 0.54, clicks, cooldown_s=0.4)
        frame = ctx.grab()
        cat_hit = find_text(ctx.read_ocr(frame, roi=ROI_LEFT_CATS), [category], min_confidence=0.70)
        if cat_hit is not None:
            return frame, cat_hit
    return ctx.wait_for(
        lambda f: find_text(ctx.read_ocr(f, roi=ROI_LEFT_CATS), [category], min_confidence=0.70),
        timeout_s=4.0,
        poll_s=0.35,
        desc=f"历练左栏「{category}」",
    )


def _ensure_category_and_find_go(
    ctx: BotContext,
    frame,
    spec: StaminaTargetSpec,
) -> tuple[object, MatchResult | None]:
    """切换到目标所属左侧分类，并在必要时平滑横拖/下滚找到目标卡片及其「前往」按钮。"""
    title_hit, go_hit = _locate_card_and_go(ctx, frame, spec)
    if title_hit is not None and (go_hit is not None or spec.scroll_axis == "none"):
        return frame, go_hit

    # 切到对应左侧分类（最多尝试 2 次，防首击被吞）
    for attempt in range(2):
        frame, cat_hit = _find_left_category(ctx, frame, spec.category)
        log.info("切换到历练左栏「%s」寻找副本「%s」(%d/2)...", spec.category, spec.name, attempt + 1)
        ctx.click_match(cat_hit, frame, cooldown_s=0.6)
        frame = ctx.grab()
        title_hit, go_hit = _locate_card_and_go(ctx, frame, spec)
        if title_hit is not None and (go_hit is not None or spec.scroll_axis == "none"):
            return frame, go_hit

        # 需翻页的分类：行装整顿横向左拖，潜质探索垂直下滚
        if spec.scroll_axis == "horizontal":
            for swipe in range(4):
                log.info("「%s」未在当前页找到「%s」，向左拖拽翻页 (%d/4)...", spec.category, spec.name, swipe + 1)
                ctx.drag_norm(0.80, 0.54, 0.34, 0.54, duration_s=0.45, steps=14, cooldown_s=0.45)
                frame = ctx.grab()
                title_hit, go_hit = _locate_card_and_go(ctx, frame, spec)
                if title_hit is not None and go_hit is not None:
                    return frame, go_hit
        elif spec.scroll_axis == "vertical":
            for scroll_try in range(4):
                log.info("「%s」未露出「%s」的「前往」按钮，向下滚动翻页 (%d/4)...", spec.category, spec.name, scroll_try + 1)
                ctx.scroll_norm(0.58, 0.52, -5, cooldown_s=0.45)
                frame = ctx.grab()
                title_hit, go_hit = _locate_card_and_go(ctx, frame, spec)
                if title_hit is not None and go_hit is not None:
                    return frame, go_hit
        else:
            # 无需翻页的分类等待卡片加载完成
            try:
                frame, found = ctx.wait_for(
                    lambda f: (
                        res
                        if (res := _locate_card_and_go(ctx, f, spec))[0] is not None
                        else None
                    ),
                    timeout_s=4.0,
                    poll_s=0.35,
                    desc=f"{spec.category}卡片「{spec.name}」",
                )
                return frame, found[1]
            except TaskTimeoutError:
                frame = ctx.grab()

    raise RuntimeError(f"切换左栏「{spec.category}」后仍未找到目标副本卡片「{spec.name}」")


def _ensure_daily_prep_cards(ctx: BotContext, frame, spec: StaminaTargetSpec):
    """兼容旧入口：切换到目标所属分类并返回可见目标卡片的帧。"""
    frame, _ = _ensure_category_and_find_go(ctx, frame, spec)
    return frame


def _select_stage_tier(ctx: BotContext, stage_frame, stage_tier: int):
    """在通用选阶页按阶级（一阶~六阶）选关；stage_tier==0 时沿用游戏默认最高已解锁阶。"""
    tier = max(0, min(6, int(stage_tier)))
    if tier == 0:
        return stage_frame
    tier_name = _STAGE_TIER_NAMES[tier]
    detail_lines = ctx.read_ocr(stage_frame, roi=ROI_STAGE_DETAIL)
    if find_text(detail_lines, [tier_name], min_confidence=0.70) is not None:
        log.info("选阶页当前已处于目标阶级「%s」", tier_name)
        return stage_frame

    list_lines = ctx.read_ocr(stage_frame, roi=ROI_STAGE_LIST)
    tier_hit = find_text(list_lines, [tier_name], min_confidence=0.65)
    if tier_hit is None:
        log.warning("选阶页左侧未定位到「%s」，将沿用默认已选阶级", tier_name)
        return stage_frame

    log.info("选阶页按阶级选择「%s」...", tier_name)
    ctx.click_match(tier_hit, stage_frame, cooldown_s=0.45)
    try:
        new_frame = ctx.grab()
    except BlackFrameError:
        return stage_frame
    if find_text(ctx.read_ocr(new_frame, roi=ROI_STAGE_DETAIL), [tier_name], min_confidence=0.70) is None:
        log.warning("点击「%s」后右侧标题未切换（可能尚未解锁该阶级），将沿用当前已解锁阶级", tier_name)
    return new_frame


def _confirm_team_start_if_needed(ctx: BotContext, *, timeout_s: float = 8.0) -> bool:
    """在重案回顾等需要搭档确认的副本中点击右下「开始战斗」；若已直接进战斗则跳过。"""
    try:
        frame, hit = ctx.wait_for(
            lambda f: (
                ("btn", b)
                if (b := find_text(ctx.read_ocr(f, roi=ROI_TEAM_START), ["开始战斗"], min_confidence=0.75)) is not None
                else (("combat", None) if is_in_combat(f.image, ctx.ocr) else None)
            ),
            timeout_s=timeout_s,
            poll_s=0.4,
            desc="搭档编队页「开始战斗」",
        )
    except TaskTimeoutError:
        return False
    kind, btn = hit
    if kind == "btn" and btn is not None:
        log.info("检测到搭档编队页，点击「开始战斗」...")
        ctx.click_match(btn, frame, cooldown_s=1.0)
        return True
    return False


def _enter_lilian_session(
    ctx: BotContext,
    spec: StaminaTargetSpec,
    *,
    stage_tier: int = 0,
) -> tuple[int, int | None]:
    """从待办事项切到历练 -> 读取精力 -> 切分类找卡进本 -> 选阶与周次数校验；返回 (当前精力, 剩余周次数或None)。"""
    frame = ctx.grab()
    if not is_lilian_page(frame.image, ctx.ocr):
        tabs = ctx.read_ocr(frame, roi=ROI_TODO_TABS)
        tab_lilian = find_text(tabs, ["历练"], min_confidence=0.65)
        if tab_lilian is None:
            raise RuntimeError("未在待办事项页找到「历练」页签")
        ctx.click_match(tab_lilian, frame, cooldown_s=0.6)
        frame, _ = ctx.wait_for(
            lambda f: True if is_lilian_page(f.image, ctx.ocr) else None,
            timeout_s=8.0,
            poll_s=0.4,
            desc="历练页面",
        )

    st = parse_stamina(ctx.read_ocr(frame, roi=ROI_HUB_STAMINA))
    if st is None:
        raise RuntimeError("未能读取历练页当前精力数值")
    cur_stamina, cap = st
    log.info(
        "历练页读取精力：%d/%d，目标副本：%s（%s，单次消耗 %d）",
        cur_stamina, cap, spec.name, spec.category, spec.single_cost,
    )
    if cur_stamina < spec.single_cost:
        return cur_stamina, None

    # 切到目标所属左栏分类并动态定位该卡片的「前往」按钮（支持横拖与下滚）
    frame, go_hit = _ensure_category_and_find_go(ctx, frame, spec)
    if go_hit is not None:
        ctx.click_match(go_hit, frame, cooldown_s=0.8)
    else:
        ctx.click_norm(*spec.go_norm, cooldown_s=0.8)

    if not spec.direct_stage_page:
        # 常规副本：地图定位页点击「快速移动」-> 落地接近沙漏/钟楼/表盘 -> 按 F
        tp_frame, tp_btn = ctx.wait_for(
            lambda f: find_text(ctx.read_ocr(f, roi=ROI_MAP_TP), ["快速移动"], min_confidence=0.75),
            timeout_s=10.0,
            poll_s=0.4,
            desc="地图快速移动按钮",
        )
        ctx.click_match(tp_btn, tp_frame, cooldown_s=0.8)
        _walk_to_hourglass_and_open(ctx, spec)
    else:
        log.info("「%s」点击前往直达选阶页，跳过地图传送与沙漏交互", spec.name)

    # 通用选阶页：校验精力、周次数限制与按阶级选关
    stage_frame, enter_btn = _wait_stage_enter_with_retry(
        ctx,
        timeout_s=10.0,
        allow_f_retry=not spec.direct_stage_page,
    )
    stage_st = parse_stamina(ctx.read_ocr(stage_frame, roi=ROI_STAGE_STAMINA))
    if stage_st is not None:
        cur_stamina = stage_st[0]
        if cur_stamina < spec.single_cost:
            log.info("选阶页当前精力 %d 不足 %d，关闭选阶页安全退出", cur_stamina, spec.single_cost)
            ctx.press("ESC", cooldown_s=0.5)
            return cur_stamina, None

    weekly_rem: int | None = None
    if spec.has_weekly_limit:
        wk = parse_weekly_remaining(ctx.read_ocr(stage_frame, roi=ROI_STAGE_WEEKLY))
        if wk is not None:
            weekly_rem = wk[0]
            log.info("「%s」本周可收取奖励次数：%d/%d", spec.name, wk[0], wk[1])
            if wk[0] <= 0:
                log.info("「%s」本周可收取奖励次数已耗尽（0/%d），关闭选阶页安全跳过", spec.name, wk[1])
                ctx.press("ESC", cooldown_s=0.6)
                return cur_stamina, 0

    if stage_tier:
        stage_frame = _select_stage_tier(ctx, stage_frame, stage_tier)
        refreshed_btn = find_text(ctx.read_ocr(stage_frame, roi=ROI_STAGE_ENTER), ["进入历练"], min_confidence=0.75)
        if refreshed_btn is not None:
            enter_btn = refreshed_btn

    ctx.click_match(enter_btn, stage_frame, cooldown_s=1.0)
    if spec.has_team_confirm:
        _confirm_team_start_if_needed(ctx, timeout_s=8.0)
    return cur_stamina, weekly_rem


def _enter_lilian_and_teleport(ctx: BotContext, spec: StaminaTargetSpec, *, stage_tier: int = 0) -> int:
    """兼容旧入口：进入目标副本并返回当前精力。"""
    stamina, _ = _enter_lilian_session(ctx, spec, stage_tier=stage_tier)
    return stamina


def _try_defend_bullet_time(ctx: BotContext, frame, cfg: CombatConfig) -> bool:
    """检查中央子弹时间应对提示（黄光化解/红光闪避）；命中并响应则返回 True。"""
    if not cfg.auto_defend:
        return False
    defend = find_defend_prompt(frame.image, ctx.ocr)
    if defend == "dodge":
        log.info("检测到红光子弹时间「闪避」提示 -> Shift 闪避")
        ctx.press("SHIFT", hold_s=0.05, cooldown_s=0.14)
        ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.14)
        return True
    if defend == "parry":
        log.info("检测到黄光子弹时间「化解」提示 -> 右键化解")
        ctx.click_norm(0.50, 0.50, button="right", cooldown_s=0.14)
        ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.14)
        return True
    return False


def _run_combat_loop(
    ctx: BotContext,
    *,
    max_combat_s: float = 180.0,
    q_grace_s: float = 6.0,
    min_non_combat_s: float = 10.0,
    min_non_combat_streak: int = 4,
    wait_entry: bool = True,
    entry_timeout_s: float = 15.0,
    handle_team_confirm: bool = False,
    combat_config: CombatConfig | None = None,
) -> None:
    """自动战斗循环：支持自动识别/官方简化/主C站场+队友放Q/4人平均轮切（兼容 Boss 战与开场 CG）。"""
    cfg = normalize_combat_config(combat_config)
    entry_frame = None
    if wait_entry:
        # 等待战斗界面出现（重案回顾支持约 10s 开场 CG 宽容超时，并自动响应可能再次出现的搭档「开始战斗」页）
        team_clicked = False

        def _entry_probe(f):
            nonlocal team_clicked
            if is_in_combat(f.image, ctx.ocr):
                return True
            if handle_team_confirm and not team_clicked:
                btn = find_text(ctx.read_ocr(f, roi=ROI_TEAM_START), ["开始战斗"], min_confidence=0.75)
                if btn is not None:
                    log.info("等待战斗期间检测到搭档编队页「开始战斗」，自动点击...")
                    team_clicked = True
                    ctx.click_match(btn, f, cooldown_s=0.8)
            return None

        try:
            entry_frame, _ = ctx.wait_for(
                _entry_probe,
                timeout_s=max(5.0, float(entry_timeout_s)),
                poll_s=0.5,
                desc="进入历练战斗（含开场过场/CG）",
            )
        except TaskTimeoutError:
            # 可能已极快结束或直接到了领奖阶段
            return

    def _resolve_active_mode(frame) -> str:
        if cfg.mode != "auto":
            return cfg.mode
        return "simplified" if is_simplified_combat(frame.image, ctx.ocr) else "main_carry"

    active_mode: str | None = None
    if entry_frame is not None:
        active_mode = _resolve_active_mode(entry_frame)
        log.info(
            "已进入战斗（策略：%s，主C：%d号位，队友Q：%s，全程可按 F8 急停）...",
            combat_mode_label(active_mode),
            cfg.main_slot,
            ",".join(str(s) for s in cfg.sub_q_slots) if (cfg.sub_q_slots and cfg.sub_q_interval_s > 0) else "关",
        )
    else:
        log.info("已进入战斗，启动自动战斗循环（全程可按 F8 急停）...")

    deadline = ctx._clock() + max(15.0, float(max_combat_s))
    slot_idx = 0
    sub_idx = 0
    combo_rounds = 0
    main_entered = False
    non_combat_streak = 0
    non_combat_since: float | None = None
    last_q_at: float | None = None
    last_sub_q_at: float = ctx._clock()
    q_grace_logged = False

    def _fire_sub_q_and_return_main() -> None:
        nonlocal sub_idx, last_sub_q_at, last_q_at, q_grace_logged
        sub_slot = cfg.sub_q_slots[sub_idx % len(cfg.sub_q_slots)]
        sub_idx += 1
        log.info("切出队友 %d 号位释放 E/Q 后切回主C %d 号位...", sub_slot, cfg.main_slot)
        ctx.press(str(sub_slot), hold_s=0.04, cooldown_s=0.20)
        ctx.click_norm(0.50, 0.50, button="middle", cooldown_s=0.08)
        ctx.press("E", hold_s=0.05, cooldown_s=0.22)
        ctx.press("Q", hold_s=0.05, cooldown_s=0.80)
        last_q_at = ctx._clock()
        last_sub_q_at = last_q_at
        q_grace_logged = False
        # 切回用户指定主C位继续主输出
        ctx.press(str(cfg.main_slot), hold_s=0.04, cooldown_s=0.18)

    while ctx._clock() < deadline:
        ctx.check_stop()
        try:
            frame = ctx.grab()
        except BlackFrameError:
            ctx.sleep(0.5)
            continue

        in_combat, end_reason = _inspect_combat_frame(frame.image, ctx.ocr)
        if end_reason is not None:
            log.info("%s，结束战斗循环", end_reason)
            return

        now = ctx._clock()
        if not in_combat:
            # Q 终结技/处决特写演出期间 HUD 会暂时隐藏，保护期内严禁累计离战次数
            if last_q_at is not None and (now - last_q_at) < q_grace_s:
                non_combat_streak = 0
                non_combat_since = None
                if not q_grace_logged:
                    log.info("终结技（Q）演出保护期内暂未检测到战斗 HUD，等待演出结束...")
                    q_grace_logged = True
                ctx.sleep(0.5)
                continue

            if non_combat_since is None:
                non_combat_since = now
            non_combat_streak += 1
            elapsed = now - non_combat_since
            # 兜底退出：无强正证据时，须持续离战足够时长且连续多帧未见战斗 HUD 才退出
            if non_combat_streak >= min_non_combat_streak and elapsed >= min_non_combat_s:
                log.info(
                    "连续 %d 次（%.1fs）未检测到战斗 HUD，判定战斗已结束",
                    non_combat_streak,
                    elapsed,
                )
                return
            ctx.sleep(0.6)
            continue

        non_combat_streak = 0
        non_combat_since = None
        q_grace_logged = False

        if active_mode is None:
            active_mode = _resolve_active_mode(frame)
            log.info("确认战斗策略：%s（主C：%d号位）", combat_mode_label(active_mode), cfg.main_slot)

        if active_mode == "simplified":
            if _try_defend_bullet_time(ctx, frame, cfg):
                continue
            if not main_entered:
                ctx.press(str(cfg.main_slot), hold_s=0.04, cooldown_s=0.16)
                ctx.click_norm(0.50, 0.50, button="middle", cooldown_s=0.08)
                main_entered = True
            if cfg.sub_q_slots and cfg.sub_q_interval_s > 0 and (now - last_sub_q_at) >= cfg.sub_q_interval_s:
                _fire_sub_q_and_return_main()
                continue
            if combo_rounds > 0 and combo_rounds % 4 == 0:
                ctx.click_norm(0.50, 0.50, button="middle", cooldown_s=0.08)
            combo_rounds += 1
            for _ in range(3):
                ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.14)
            continue

        if active_mode == "main_carry":
            if _try_defend_bullet_time(ctx, frame, cfg):
                continue
            if not main_entered:
                ctx.press(str(cfg.main_slot), hold_s=0.04, cooldown_s=0.18)
                ctx.click_norm(0.50, 0.50, button="middle", cooldown_s=0.08)
                main_entered = True
            if cfg.sub_q_slots and cfg.sub_q_interval_s > 0 and (now - last_sub_q_at) >= cfg.sub_q_interval_s:
                _fire_sub_q_and_return_main()
                continue
            # 主C驻场输出：E -> 普攻5 -> 闪避/化解 -> 普攻3 -> 每 3 轮主C尝试放一次 Q
            combo_rounds += 1
            ctx.press("E", hold_s=0.05, cooldown_s=0.20)
            for _ in range(5):
                ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.14)
            if combo_rounds % 2 == 0:
                ctx.press("SHIFT", hold_s=0.05, cooldown_s=0.14)
            else:
                ctx.click_norm(0.50, 0.50, button="right", cooldown_s=0.14)
            for _ in range(3):
                ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.14)
            if combo_rounds % 3 == 0:
                ctx.press("Q", hold_s=0.05, cooldown_s=0.80)
                last_q_at = ctx._clock()
                q_grace_logged = False
            continue

        # 经典4人平均轮切：1→2→3→4 依次输出
        if _try_defend_bullet_time(ctx, frame, cfg):
            continue
        slot_key = str((slot_idx % 4) + 1)
        slot_idx += 1
        ctx.press(slot_key, hold_s=0.04, cooldown_s=0.18)
        ctx.click_norm(0.50, 0.50, button="middle", cooldown_s=0.10)
        ctx.press("E", hold_s=0.05, cooldown_s=0.22)
        for _ in range(5):
            ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.15)
        if slot_idx % 2 == 0:
            ctx.press("SHIFT", hold_s=0.05, cooldown_s=0.15)
        else:
            ctx.click_norm(0.50, 0.50, button="right", cooldown_s=0.15)
        for _ in range(2):
            ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.15)
        ctx.press("Q", hold_s=0.05, cooldown_s=0.80)
        last_q_at = ctx._clock()
        q_grace_logged = False

    raise TaskTimeoutError(f"单轮历练战斗超时（{max_combat_s:.0f}s）")


def _frame_thumb(image: np.ndarray) -> np.ndarray | None:
    """生成用于移动卡住检测的轻量灰度缩略图（仅取中部场景，避免 UI 噪声）。"""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    crop = image[int(h * 0.22):int(h * 0.85), int(w * 0.18):int(w * 0.82)]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)


def _is_frame_stuck(prev_thumb: np.ndarray | None, cur_thumb: np.ndarray | None, threshold: float = 3.5) -> bool:
    """判断前进后画面是否几乎未变化（被花坛/台阶/栏杆卡住）；跳过纯色合成测试帧。"""
    if prev_thumb is None or cur_thumb is None or prev_thumb.shape != cur_thumb.shape:
        return False
    if float(prev_thumb.std()) <= 2.0:
        return False
    diff = float(np.mean(np.abs(cur_thumb.astype(np.float32) - prev_thumb.astype(np.float32))))
    return diff < threshold


def _turn_camera_px(ctx: BotContext, total_px: int, *, chunk_max: int = 560, cooldown_s: float = 0.10) -> None:
    """将较大视角水平位移拆成多段连续 move_rel 发送，避免被游戏单帧鼠标限速吞掉。"""
    rem = int(total_px)
    if rem == 0:
        return
    step_limit = max(120, abs(int(chunk_max)))
    sign = 1 if rem > 0 else -1
    left = abs(rem)
    while left > 0:
        chunk = min(step_limit, left)
        left -= chunk
        ctx.move_rel(sign * chunk, 0, cooldown_s=(cooldown_s if left == 0 else 0.03))


def _walk_forward_watching_interact(
    ctx: BotContext,
    duration_s: float,
    *,
    poll_s: float = 0.12,
    strafe_key: str | None = None,
) -> bool:
    """按住 W 前进期间高频监测「领取奖励」提示，一旦出现立刻松开 W 急刹车，根治冲过头。"""
    if ctx.dry_run:
        ctx.hold_key("W", duration_s, cooldown_s=0.14)
        return False

    ctx.check_stop()
    end = ctx._clock() + max(0.08, float(duration_s))
    strafe_end = ctx._clock() + min(0.22, float(duration_s) * 0.6) if strafe_key else -1.0
    strafe_down = False
    ctx.input.key_down("W")
    if strafe_key:
        ctx.input.key_down(strafe_key)
        strafe_down = True
    try:
        while ctx._clock() < end:
            ctx.check_stop()
            if strafe_down and ctx._clock() >= strafe_end:
                ctx.input.key_up(strafe_key)
                strafe_down = False
            step = min(poll_s, max(0.02, end - ctx._clock()))
            ctx.sleep(step)
            try:
                f = ctx.grab()
            except BlackFrameError:
                continue
            if find_text(ctx.read_ocr(f, roi=ROI_INTERACT), ["领取奖励"], min_confidence=0.70) is not None:
                return True
        return False
    finally:
        if strafe_down and strafe_key:
            ctx.input.key_up(strafe_key)
        ctx.input.key_up("W")
        ctx.sleep(0.08)


def _walk_to_reward_and_open(ctx: BotContext, *, timeout_s: float = 65.0) -> str:
    """闭环寻光团状态机：自适应灵敏度转向居中 + 边走边看急刹车防过头 + 卡住脱困。

    返回 'opened'（已抵达/已打开领奖弹窗）或 'combat'（途中重新检测到仍在战斗，需续战）。
    """
    deadline = ctx._clock() + max(8.0, float(timeout_s))
    scan_turns = 0
    tick = 0
    center_tries = 0
    center_needs_ocr = False
    stuck_count = 0
    last_dist_m: int | None = None
    blind_pushes = 0
    # 自适应转向增益（每 1.0 屏宽偏移所需鼠标水平位移 px），实测后动态校准
    px_per_norm = 2400.0
    prev_center_dx: float | None = None
    prev_turn_px: int = 0
    # 远景伪目标熔断：纯视觉前进多次但光团面积几乎不放大时，放弃当前方向转头重扫
    glow_stagnant_streak = 0
    glow_base_area = 0

    def _try_unstuck() -> None:
        nonlocal stuck_count
        stuck_count += 1
        if stuck_count == 1:
            log.info("检测到前进疑似被地形卡住（第 1 次），尝试跳跃越障...")
            ctx.input.key_down("W")
            try:
                ctx.press("SPACE", hold_s=0.06, cooldown_s=0.12)
                if not ctx.dry_run:
                    ctx.sleep(0.35)
            finally:
                ctx.input.key_up("W")
        elif stuck_count == 2:
            log.info("检测到前进仍被卡住（第 2 次），向左绕行脱困...")
            ctx.hold_key("A", 0.60, cooldown_s=0.10)
            ctx.hold_key("W", 0.50, cooldown_s=0.14)
        else:
            log.info("检测到前进仍被卡住（第 3 次），向右绕行脱困并重置计数...")
            ctx.hold_key("D", 0.80, cooldown_s=0.10)
            ctx.hold_key("W", 0.50, cooldown_s=0.14)
            stuck_count = 0

    def _try_open_reward_popup() -> bool:
        """按 F 打开领取弹窗；若按 F 前后因移动惯性走过头导致交互提示消失且未弹窗，自动按 S 后退半步重试。"""
        log.info("已抵达奖励光团旁，按 F 打开领取界面...")
        ctx.press("F", cooldown_s=0.5)
        try:
            chk = ctx.grab()
        except BlackFrameError:
            return True
        st, _, _ = inspect_multiplier_popup(chk.image, ctx.ocr)
        if st in ("ready", "refill_blocked"):
            return True
        # 仍停留在交互范围内（或弹窗过渡中）：直接交由下游倍率弹窗等待确认
        if find_text(ctx.read_ocr(chk, roi=ROI_INTERACT), ["领取奖励"], min_confidence=0.70) is not None:
            return True

        # 未弹窗且交互提示已消失 -> 极可能走过头超出交互范围，按 S 后退微调找回交互圈
        for back_try in range(2):
            log.info("按 F 后交互提示消失且未弹出领奖界面（疑似走过头），按 S 后退微调 (%d/2)...", back_try + 1)
            ctx.hold_key("S", 0.30, cooldown_s=0.18)
            try:
                back_f = ctx.grab()
            except BlackFrameError:
                return True
            st2, _, _ = inspect_multiplier_popup(back_f.image, ctx.ocr)
            if st2 in ("ready", "refill_blocked"):
                return True
            if find_text(ctx.read_ocr(back_f, roi=ROI_INTERACT), ["领取奖励"], min_confidence=0.70) is not None:
                log.info("后退微调后重新检测到「领取奖励」，补按 F 打开界面...")
                ctx.press("F", cooldown_s=0.6)
                return True
        log.info("后退微调后仍未回到交互范围，继续在场内重新靠近奖励光团...")
        return False

    while ctx._clock() < deadline:
        ctx.check_stop()
        try:
            frame = ctx.grab()
        except BlackFrameError:
            ctx.sleep(0.5)
            continue

        # 弹窗已经打开了 / 重新进入战斗：首拍与每 3 拍检查一次，平时把算力留给高速寻光团
        if tick % 3 == 0:
            status, _, _ = inspect_multiplier_popup(frame.image, ctx.ocr)
            if status in ("ready", "refill_blocked"):
                return "opened"
            if is_in_combat(frame.image, ctx.ocr):
                log.info("寻光团阶段重新检测到战斗 HUD，返回战斗循环继续清理敌人...")
                return "combat"

        # 已出现「F 领取奖励」交互栏 -> 按 F 并确认弹窗弹出（走过头自动回退重试）
        if find_text(ctx.read_ocr(frame, roi=ROI_INTERACT), ["领取奖励"], min_confidence=0.70) is not None:
            if _try_open_reward_popup():
                return "opened"
            continue

        # 优先每拍检 OCR 短距距离标记（100% 精准防蓝天/亮背景误判，且绝不跳帧漏看面前光团）；未命中再走纯视觉发光环兜底
        marker = None
        target_source = "ocr"
        glow_area = 0
        ocr_marker = find_reward_marker(frame.image, ctx.ocr)
        if ocr_marker is not None:
            marker = ocr_marker
        else:
            glow = find_reward_glow(frame.image)
            if glow is not None:
                est_dist, gcx, gcy, glow_area = glow
                marker = (est_dist, gcx, gcy)
                target_source = "glow"
        tick += 1

        if marker is not None:
            scan_turns = 0
            blind_pushes = 0
            dist_m, cx, _cy = marker
            last_dist_m = dist_m
            dx_norm = (cx / max(1.0, float(frame.image.shape[1]))) - 0.50

            # 闭环自校准灵敏度：若上一拍执行了居中转向且方向正确、位移有效，实时反算 px_per_norm
            if prev_center_dx is not None and prev_turn_px != 0:
                delta_dx = prev_center_dx - dx_norm
                if delta_dx * prev_turn_px > 0 and abs(delta_dx) >= 0.02:
                    observed = abs(prev_turn_px / delta_dx)
                    observed = max(1000.0, min(9000.0, observed))
                    px_per_norm = px_per_norm * 0.35 + observed * 0.65

            # 近距适当放宽死区至 0.18，避免贴脸原地反复微转
            center_deadzone = 0.18 if dist_m <= 8 else 0.14

            # 第一阶段：自适应闭环居中（最多 5 步，支持分段大位移 1~2 步到位）
            if abs(dx_norm) > center_deadzone and center_tries < 5:
                center_tries += 1
                center_needs_ocr = target_source == "ocr"
                raw_turn = int(round(dx_norm * px_per_norm))
                turn_px = max(-2600, min(2600, raw_turn))
                prev_center_dx = dx_norm
                prev_turn_px = turn_px
                log.info(
                    "奖励光团偏移 %.2f（%s，估算 %dm，增益 %.0f），自适应转视角居中 (%d/5) -> %dpx...",
                    dx_norm,
                    target_source,
                    dist_m,
                    px_per_norm,
                    center_tries,
                    turn_px,
                )
                _turn_camera_px(ctx, turn_px, cooldown_s=0.10)
                continue

            # 第二阶段：已居中（或已达近距可斜切范围），边走边监测 F 交互提示并瞬间急刹车
            center_tries = 0
            center_needs_ocr = False
            prev_center_dx = None
            prev_turn_px = 0
            if dist_m >= 18:
                walk_s = 1.40
            elif dist_m >= 10:
                walk_s = 0.90
            elif dist_m >= 5:
                walk_s = 0.55
            else:
                walk_s = 0.32
            strafe_key = ("D" if dx_norm > 0.14 else ("A" if dx_norm < -0.14 else None)) if dist_m <= 8 else None

            prev_thumb = _frame_thumb(frame.image)
            if target_source == "glow":
                log.info("光团已对准（面积 %d，估算 %dm，偏移 %.2f），边走边看前进 %.2fs...", glow_area, dist_m, dx_norm, walk_s)
            else:
                log.info("光团已对准（约 %dm，偏移 %.2f），边走边看前进 %.2fs...", dist_m, dx_norm, walk_s)
            hit_interact = _walk_forward_watching_interact(ctx, walk_s, strafe_key=strafe_key)
            if hit_interact:
                if _try_open_reward_popup():
                    return "opened"
                continue

            try:
                after_frame = ctx.grab()
            except BlackFrameError:
                stuck_count = 0
                continue
            if find_text(ctx.read_ocr(after_frame, roi=ROI_INTERACT), ["领取奖励"], min_confidence=0.70) is not None:
                if _try_open_reward_popup():
                    return "opened"
                continue
            stuck_now = _is_frame_stuck(prev_thumb, _frame_thumb(after_frame.image))
            if target_source == "glow":
                after_glow = find_reward_glow(after_frame.image)
                after_ocr = find_reward_marker(after_frame.image, ctx.ocr)
                if after_ocr is not None or after_glow is None:
                    glow_stagnant_streak = 0
                    glow_base_area = 0
                else:
                    new_area = after_glow[3]
                    if glow_base_area <= 0 or new_area >= int(glow_base_area * 1.25):
                        glow_base_area = max(glow_area, new_area)
                        glow_stagnant_streak = 0
                    else:
                        glow_stagnant_streak += 1
                        if glow_stagnant_streak >= 3:
                            scan_step_px = max(1400, min(3200, int(round(px_per_norm * 0.70))))
                            log.info(
                                "连续前进 3 次但视觉光团面积停滞（%d -> %d，疑似远景天空/装饰伪目标），放弃该方向右转 %dpx 重扫...",
                                glow_base_area,
                                new_area,
                                scan_step_px,
                            )
                            glow_stagnant_streak = 0
                            glow_base_area = 0
                            stuck_count = 0
                            last_dist_m = None
                            _turn_camera_px(ctx, scan_step_px, cooldown_s=0.18)
                            continue
            else:
                glow_stagnant_streak = 0
                glow_base_area = 0

            if stuck_now:
                _try_unstuck()
            else:
                stuck_count = 0
            continue

        center_tries = 0
        center_needs_ocr = False
        prev_center_dx = None
        prev_turn_px = 0
        glow_stagnant_streak = 0
        glow_base_area = 0
        # 近距光团数字/光效偶发遮挡（如 <=10m），边走边看短步接近避免冲过头
        if last_dist_m is not None and last_dist_m <= 10 and blind_pushes < 3:
            blind_pushes += 1
            prev_thumb = _frame_thumb(frame.image)
            log.info("近距（上次约 %dm）暂未读到光团特征，边走边看直行接近 (%d/3)...", last_dist_m, blind_pushes)
            if _walk_forward_watching_interact(ctx, 0.45):
                if _try_open_reward_popup():
                    return "opened"
                continue
            try:
                after_frame = ctx.grab()
            except BlackFrameError:
                continue
            if _is_frame_stuck(prev_thumb, _frame_thumb(after_frame.image)):
                _try_unstuck()
            else:
                stuck_count = 0
            continue

        # 视野中未发现光团 -> 适中步长 360° 扫描（每步 1000~2000px，8 步稳稳覆盖整圈且不跳过视野内光团）
        if scan_turns < 8:
            scan_turns += 1
            scan_step_px = max(1000, min(2000, int(round(px_per_norm * 0.45))))
            log.info("暂未发现奖励光团，右转扫描 (%d/8, %dpx)...", scan_turns, scan_step_px)
            _turn_camera_px(ctx, scan_step_px, cooldown_s=0.22)
        else:
            scan_turns = 0
            last_dist_m = None
            blind_pushes = 0
            log.info("扫满一圈仍未发现光团，尝试右移并向前脱困后重扫...")
            ctx.hold_key("D", 0.55, cooldown_s=0.12)
            _walk_forward_watching_interact(ctx, 0.65)

    raise TaskTimeoutError(f"寻找并靠近历练奖励光团超时（{timeout_s:.0f}s）")


def _claim_and_step_next(
    ctx: BotContext,
    fallback_stamina: int,
    rounds_done: int,
    *,
    force_exit: bool = False,
    prefer_double: bool = True,
    single_cost: int = SINGLE_COST,
    allow_double: bool = True,
    weekly_remaining: int | None = None,
) -> tuple[bool, int, int]:
    """在倍率弹窗按副本消耗与设置选 x2/x1 领奖，并在结算页决定「再来一次」或「退出历练」。

    返回 (continue_next_round, spent_this_round, estimated_remaining_stamina)。
    """
    cost_single = max(1, int(single_cost))
    cost_double = cost_single * 2
    frame, popup = ctx.wait_for(
        lambda f: p if (p := inspect_multiplier_popup(f.image, ctx.ocr))[0] != "unknown" else None,
        timeout_s=10.0,
        poll_s=0.4,
        desc="领取奖励倍率弹窗",
    )
    status, cur_st, confirm_btn = popup
    if status == "refill_blocked":
        log.warning("检测到补充/购买精力提示，已安全关闭并结束清体力")
        ctx.press("ESC", cooldown_s=0.6)
        return False, 0, 0

    stamina = cur_st if cur_st is not None else fallback_stamina
    if stamina < cost_single:
        log.info("当前精力 %d 不足 %d，关闭弹窗并结束清体力", stamina, cost_single)
        ctx.press("ESC", cooldown_s=0.6)
        return False, 0, stamina

    body = ctx.read_ocr(frame, roi=ROI_POPUP_BODY)
    if allow_double and prefer_double and stamina >= cost_double:
        opt = find_text(body, ["获取2倍奖励", f"消耗x{cost_double}", "X2"], min_confidence=0.70)
        if opt is not None:
            ctx.click_match(opt, frame, cooldown_s=0.3)
        else:
            ctx.click_norm(0.428, 0.569, cooldown_s=0.3)
        spent = cost_double
    elif allow_double:
        opt = find_text(body, [f"消耗x{cost_single}", "获取奖励", "X1"], min_confidence=0.70)
        if opt is not None:
            ctx.click_match(opt, frame, cooldown_s=0.3)
        else:
            ctx.click_norm(0.419, 0.444, cooldown_s=0.3)
        spent = cost_single
    else:
        # 重案回顾单选项弹窗（x1 消耗x60获取奖励，默认已选中），直接确认右侧「领取奖励」
        spent = cost_single

    assert confirm_btn is not None
    log.info("当前精力 %d，选择消耗 %d 领取奖励...", stamina, spent)
    ctx.click_match(confirm_btn, frame, cooldown_s=0.8)

    # 预先判断本轮领奖后是退出还是再来一次，并等待对应按钮连续 2 帧落稳（防滑入动画半路点偏）
    remain = max(0, stamina - spent)
    next_weekly = (max(0, weekly_remaining - 1) if weekly_remaining is not None else None)
    weekly_done = next_weekly is not None and next_weekly <= 0
    want_exit = force_exit or (remain < cost_single) or (rounds_done >= MAX_ROUNDS_SAFE) or weekly_done

    def _result_ready(f):
        r = inspect_result_page(f.image, ctx.ocr)
        if not r[0]:
            return None
        if want_exit:
            return r if r[2] is not None else None
        return r if (r[1] is not None or r[2] is not None) else None

    try:
        res_frame, res_info = ctx.wait_for(
            _result_ready,
            timeout_s=10.0,
            poll_s=0.35,
            confirm=2,
            desc="历练成功结算页及操作按钮落稳",
        )
    except TaskTimeoutError:
        res_frame, res_info = ctx.wait_for(
            lambda f: r if ((r := inspect_result_page(f.image, ctx.ocr))[0] and (r[1] is not None or r[2] is not None)) else None,
            timeout_s=5.0,
            poll_s=0.35,
            desc="历练成功结算页及操作按钮",
        )

    # 按钮滑入动画落稳后再停顿并重抓一帧获取最终精确中心，避免点在按钮下方
    ctx.sleep(0.30)
    try:
        settled = ctx.grab()
        settled_info = inspect_result_page(settled.image, ctx.ocr)
        if settled_info[0] and (settled_info[1] is not None or settled_info[2] is not None):
            res_frame, res_info = settled, settled_info
    except BlackFrameError:
        pass
    _, again_btn, exit_btn = res_info

    if not want_exit and again_btn is not None:
        log.info("预计剩余精力 %d（>=%d），点击「再来一次」原地开启下一轮...", remain, cost_single)
        ctx.click_match(again_btn, res_frame, cooldown_s=1.0)
        return True, spent, remain

    if force_exit:
        stop_reason = f"已完成本项排班配额（{rounds_done} 轮），准备切换下一目标"
    elif weekly_done:
        stop_reason = "本周可收取奖励次数已用完（0）"
    elif remain < cost_single:
        stop_reason = f"预计剩余精力 {remain}（<{cost_single}）"
    elif rounds_done >= MAX_ROUNDS_SAFE:
        stop_reason = f"已达安全轮次上限（{MAX_ROUNDS_SAFE}）"
    elif not allow_double:
        stop_reason = "本轮结算完成（单按钮确认退出）"
    else:
        stop_reason = "未识别到「再来一次」按钮"
    btn_name = exit_btn.label if exit_btn is not None else ("确认" if not allow_double else "退出历练")
    fallback_exit_norm = (0.502, 0.915) if not allow_double else (0.368, 0.915)
    log.info("%s，点击「%s」...", stop_reason, btn_name)

    # 防偏/防吞击闭环：点击后若仍停留在结算页，重新定位退出/确认按钮中心自动补点（最多 3 次）
    cur_frame, cur_exit = res_frame, exit_btn
    for exit_try in range(3):
        if exit_try > 0:
            log.info("点击「%s」后仍停在结算页，重新定位按钮中心补点 (%d/3)...", btn_name, exit_try + 1)
        if cur_exit is not None:
            ctx.click_match(cur_exit, cur_frame, cooldown_s=0.9)
        else:
            ctx.click_norm(*fallback_exit_norm, cooldown_s=0.9)
        try:
            ctx.wait_for(
                lambda f: True if not inspect_result_page(f.image, ctx.ocr)[0] else None,
                timeout_s=4.5,
                poll_s=0.4,
                desc="离开历练结算页",
            )
            break
        except TaskTimeoutError:
            try:
                cur_frame = ctx.grab()
                is_res, _, cur_exit = inspect_result_page(cur_frame.image, ctx.ocr)
                if not is_res:
                    break
            except BlackFrameError:
                break

    try:
        ctx.wait_for(
            lambda f: True if detect_page(f.image, ctx.ocr).page in ("hud", "menu") else None,
            timeout_s=15.0,
            poll_s=0.5,
            desc="退出历练返回大世界",
        )
    except TaskTimeoutError:
        pass
    return False, spent, remain


def _run_stamina_target_core(
    ctx: BotContext,
    spec: StaminaTargetSpec,
    cfg: CombatConfig,
    *,
    max_rounds: int = MAX_ROUNDS_SAFE,
    force_exit_on_cap: bool = False,
) -> tuple[int, int, int, bool]:
    """执行单个历练副本闭环，返回 (rounds, total_spent, remain_stamina, blocked_refill)。"""
    stamina, weekly_rem = _enter_lilian_session(ctx, spec, stage_tier=cfg.stage_tier)
    if stamina < spec.single_cost:
        return 0, 0, stamina, False
    if weekly_rem is not None and weekly_rem <= 0:
        return 0, 0, stamina, False

    cap = max(1, min(MAX_ROUNDS_SAFE, int(max_rounds)))
    if weekly_rem is not None:
        cap = min(cap, weekly_rem)
    entry_timeout_s = 40.0 if spec.has_intro_cg else 15.0
    max_combat_s = 260.0 if spec.has_intro_cg else 180.0
    rounds = 0
    total_spent = 0
    blocked_refill = False
    while rounds < cap:
        rounds += 1
        log.info("--- 历练「%s」第 %d/%d 轮开始（预计精力 %d）---", spec.name, rounds, cap, stamina)
        _run_combat_loop(
            ctx,
            max_combat_s=max_combat_s,
            entry_timeout_s=entry_timeout_s,
            handle_team_confirm=spec.has_team_confirm,
            combat_config=cfg,
        )
        if POST_COMBAT_SETTLE_S > 0:
            log.info("战斗已结束，停顿 %.1fs 待奖励光团与距离标记生成稳定后再开始寻找...", POST_COMBAT_SETTLE_S)
            ctx.sleep(POST_COMBAT_SETTLE_S)
        for resume_try in range(4):
            outcome = _walk_to_reward_and_open(ctx, timeout_s=cfg.reward_timeout_s)
            if outcome != "combat":
                break
            if resume_try >= 3:
                raise TaskTimeoutError("多次从寻光团阶段重新检测到战斗状态，已安全中止")
            _run_combat_loop(ctx, wait_entry=False, max_combat_s=max_combat_s, combat_config=cfg)
        is_cap = rounds >= cap
        for claim_try in range(3):
            try:
                cont, spent, remain = _claim_and_step_next(
                    ctx,
                    stamina,
                    rounds,
                    force_exit=(is_cap and (force_exit_on_cap or cap < MAX_ROUNDS_SAFE)),
                    prefer_double=(cfg.claim_mode != "single"),
                    single_cost=spec.single_cost,
                    allow_double=spec.allow_double,
                    weekly_remaining=weekly_rem,
                )
                break
            except TaskTimeoutError as exc:
                if "领取奖励倍率弹窗" not in str(exc) or claim_try >= 2:
                    raise
                log.info("未弹出领取奖励倍率弹窗（可能已走过交互区），按 S 后退并重新靠近光团重试 (%d/2)...", claim_try + 1)
                ctx.hold_key("S", 0.35, cooldown_s=0.2)
                outcome = _walk_to_reward_and_open(ctx, timeout_s=cfg.reward_timeout_s)
                if outcome == "combat":
                    _run_combat_loop(ctx, wait_entry=False, max_combat_s=max_combat_s, combat_config=cfg)
                    _walk_to_reward_and_open(ctx, timeout_s=cfg.reward_timeout_s)
        total_spent += spent
        stamina = remain
        if weekly_rem is not None and spent > 0:
            weekly_rem = max(0, weekly_rem - 1)
        if spent == 0 and remain == 0:
            blocked_refill = True
            break
        if not cont:
            # 重案回顾结算页仅有单个「确认」（点完返回大世界），若仍有配额、精力与周次数则自动重进下一轮
            can_reenter = (
                spec.direct_stage_page
                and rounds < cap
                and stamina >= spec.single_cost
                and (weekly_rem is None or weekly_rem > 0)
            )
            if not can_reenter:
                break
            log.info(
                "「%s」本轮已确认退出，剩余精力约 %d、剩余配额 %d 轮，重新进入下一轮...",
                spec.name, stamina, cap - rounds,
            )
            _reopen_todo_or_lilian(ctx)
            stamina, next_weekly = _enter_lilian_session(ctx, spec, stage_tier=cfg.stage_tier)
            if next_weekly is not None:
                weekly_rem = next_weekly
            if stamina < spec.single_cost or (weekly_rem is not None and weekly_rem <= 0):
                break
    return rounds, total_spent, stamina, blocked_refill


def _reopen_todo_or_lilian(ctx: BotContext) -> None:
    """从大世界/菜单重新进入「待办事项」或「历练」页，供排班跨副本切换复用。"""
    from svhp.tasks.nav import click_menu_entry, ensure_menu_page1, open_menu
    from svhp.tasks.todo import inspect_todo_page

    frame = ctx.grab()
    if is_lilian_page(frame.image, ctx.ocr) or inspect_todo_page(frame.image, ctx.ocr).status != "unknown":
        return
    open_menu(ctx)
    ensure_menu_page1(ctx)
    click_menu_entry(ctx, "待办事项")
    try:
        ctx.wait_for(
            lambda f: True if (is_lilian_page(f.image, ctx.ocr) or inspect_todo_page(f.image, ctx.ocr).status != "unknown") else None,
            timeout_s=5.0,
            poll_s=0.4,
            max_poll_s=1.0,
            desc="待办事项 / 历练页面",
        )
    except TaskTimeoutError:
        try:
            still_menu = detect_page(ctx.grab().image, ctx.ocr).page == "menu"
        except BlackFrameError:
            still_menu = False
        if still_menu:
            log.info("排班切本点击「待办事项」后仍停在菜单页，正在补点一次...")
            ensure_menu_page1(ctx)
            click_menu_entry(ctx, "待办事项")
        ctx.wait_for(
            lambda f: True if (is_lilian_page(f.image, ctx.ocr) or inspect_todo_page(f.image, ctx.ocr).status != "unknown") else None,
            timeout_s=8.0,
            poll_s=0.4,
            max_poll_s=1.0,
            desc="待办事项 / 历练页面",
        )


def run_stamina_target(
    ctx: BotContext,
    target_name: str = DEFAULT_STAMINA_TARGET,
    combat_config: CombatConfig | None = None,
) -> str:
    """执行指定历练副本的清体力闭环。"""
    spec = resolve_stamina_target(target_name)
    cfg = normalize_combat_config(combat_config)
    if ctx.dry_run:
        frame = ctx.grab()
        st = parse_stamina(ctx.read_ocr(frame, roi=ROI_HUB_STAMINA))
        st_txt = f"{st[0]}/{st[1]}" if st else "未知"
        tier_txt = f"，选阶={stage_tier_label(cfg.stage_tier)}" if cfg.stage_tier else ""
        return (
            f"[演练] 历练清体力目标「{spec.category} · {spec.name}」"
            f"（精力={st_txt}，单次消耗={spec.single_cost}，战斗={combat_mode_label(cfg.mode)}/主C{cfg.main_slot}{tier_txt}）"
        )

    rounds, total_spent, stamina, _ = _run_stamina_target_core(ctx, spec, cfg)
    if rounds == 0 and stamina < spec.single_cost:
        return f"当前精力 {stamina} 不足 {spec.single_cost}，无需刷取「{spec.name}」"
    if rounds == 0 and spec.has_weekly_limit:
        return f"「{spec.name}」本周可收取奖励次数已耗尽，已安全跳过（当前精力 {stamina}）"
    return f"「{spec.name}」清体力完成：共 {rounds} 轮，消耗精力约 {total_spent}，剩余约 {stamina}"


def run_stamina_queue(
    ctx: BotContext,
    queue: list[StaminaPlanItem] | tuple[StaminaPlanItem, ...],
    combat_config: CombatConfig | None = None,
    *,
    default_target: str = DEFAULT_STAMINA_TARGET,
) -> str:
    """按排班队列轮换刷取历练副本；队列为空时退回单目标连刷逻辑。"""
    plan = normalize_stamina_queue(queue)
    if not plan:
        return run_stamina_target(ctx, default_target, combat_config=combat_config)

    cfg = normalize_combat_config(combat_config)
    if ctx.dry_run:
        frame = ctx.grab()
        st = parse_stamina(ctx.read_ocr(frame, roi=ROI_HUB_STAMINA))
        st_txt = f"{st[0]}/{st[1]}" if st else "未知"
        return (
            f"[演练] 历练排班队列：{format_stamina_queue(plan)}"
            f"（精力={st_txt}，战斗={combat_mode_label(cfg.mode)}/主C{cfg.main_slot}）"
        )

    total_rounds = 0
    total_spent = 0
    last_stamina: int | None = None
    parts: list[str] = []
    need_reopen = False
    for idx, item in enumerate(plan):
        ctx.check_stop()
        spec = resolve_stamina_target(item.target)
        # 若已知剩余精力低于本项单次消耗（例如剩 50 不够刷 60 精力重案回顾），跳过本项继续后续低消耗副本
        if last_stamina is not None and last_stamina < spec.single_cost:
            log.info(
                "当前预计精力 %d 不足「%s」单次消耗 %d，跳过该排班项",
                last_stamina, spec.name, spec.single_cost,
            )
            continue
        if need_reopen:
            log.info("排班切换下一目标：「%s」（配额 %d 轮，预计剩余精力 %s）", spec.name, item.rounds, last_stamina)
            _reopen_todo_or_lilian(ctx)
        has_next = idx < len(plan) - 1
        rounds, spent, remain, blocked = _run_stamina_target_core(
            ctx,
            spec,
            cfg,
            max_rounds=item.rounds,
            force_exit_on_cap=has_next,
        )
        total_rounds += rounds
        total_spent += spent
        last_stamina = remain
        if rounds > 0:
            parts.append(f"{spec.name}{rounds}轮")
            need_reopen = True
        if blocked:
            log.warning("排班期间触发补充精力拦截，安全结束整个队列")
            break
        remaining_min_cost = min(
            (resolve_stamina_target(p.target).single_cost for p in plan[idx + 1:]),
            default=SINGLE_COST,
        )
        if remain < min(SINGLE_COST, remaining_min_cost):
            log.info("当前预计精力 %d（<%d），排班队列提前结束", remain, SINGLE_COST)
            break

    detail = " / ".join(parts) if parts else "无执行轮次"
    final_st = 0 if last_stamina is None else last_stamina
    return f"历练排班完成（{detail}）：共 {total_rounds} 轮，消耗精力约 {total_spent}，剩余约 {final_st}"


@register_task("stamina", "历练清体力", "自动前往 5 大分类历练副本、选阶战斗并领奖连刷至精力耗尽")
def run_stamina(ctx: BotContext) -> str:
    return run_stamina_target(ctx, DEFAULT_STAMINA_TARGET)
