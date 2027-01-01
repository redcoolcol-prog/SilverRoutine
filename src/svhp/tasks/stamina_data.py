"""历练清体力元数据与策略配置模型（5 大分类 26 副本、多本排班队列、战斗与选阶配置）。

将静态数据与纯校验模型独立存放，便于游戏后续版本新增副本或调整布局时集中维护，
同时由 ``svhp.tasks.stamina`` 原样 re-export，保证所有历史导入路径 100% 兼容。
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from svhp.config import STAMINA_TARGETS_OVERRIDE_PATH
from svhp.coords import NormBox

log = logging.getLogger("svhp")

SINGLE_COST = 30
DOUBLE_COST = 60
WEEKLY_BOSS_COST = 60
MAX_ROUNDS_SAFE = 10
MAX_STAMINA_PRESETS = 20
_VALID_LAYOUTS = {"grid", "tall"}
_VALID_SCROLL_AXES = {"none", "horizontal", "vertical"}

WEEKDAY_CODES: tuple[str, ...] = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
WEEKDAY_LABELS_ZH: dict[str, str] = {
    "MON": "周一",
    "TUE": "周二",
    "WED": "周三",
    "THU": "周四",
    "FRI": "周五",
    "SAT": "周六",
    "SUN": "周日",
}
DAILY_RESET_HOUR_OPTIONS: tuple[int, ...] = (0, 4, 5)
DEFAULT_DAILY_RESET_HOUR: int = 4

BUILTIN_STAMINA_CATEGORIES: tuple[str, ...] = (
    "日常筹备",
    "行装整顿",
    "手法积累",
    "潜质探索",
    "重案回顾",
)
STAMINA_CATEGORIES: tuple[str, ...] = BUILTIN_STAMINA_CATEGORIES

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


# 5 大分类、26 个副本（前 3 项保持原有日常筹备顺序以严格向后兼容）
BUILTIN_STAMINA_TARGETS: tuple[StaminaTargetSpec, ...] = (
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
    # --- 重案回顾（竖卡，60 精力单倍，点前往直达选阶页，含周次数限制 + 搭档编队页 + 开场 CG） ---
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
    StaminaTargetSpec(
        "告别与焚毁",
        "不灭的淬火链剑（60精力/周限3次）",
        (0.43, 0.27, 0.58, 0.82),
        (0.498, 0.776),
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
STAMINA_TARGETS: tuple[StaminaTargetSpec, ...] = BUILTIN_STAMINA_TARGETS
DEFAULT_STAMINA_TARGET = BUILTIN_STAMINA_TARGETS[0].name
_TARGET_MAP: dict[str, StaminaTargetSpec] = {t.name: t for t in STAMINA_TARGETS}
_ACTIVE_OVERRIDE_COUNTS: tuple[int, int] = (0, 0)


def _parse_norm_box(raw) -> NormBox | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in raw)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        return None
    return (x0, y0, x1, y1)


def _parse_norm_point(raw) -> tuple[float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        x, y = float(raw[0]), float(raw[1])
    except (TypeError, ValueError):
        return None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None
    return (x, y)


def parse_stamina_target_dict(raw: object) -> StaminaTargetSpec | None:
    """将单条 JSON 对象解析并严格校验为 StaminaTargetSpec；非法条目返回 None。"""
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    if not name or len(name) > 40:
        return None
    card_roi = _parse_norm_box(raw.get("card_roi"))
    go_norm = _parse_norm_point(raw.get("go_norm"))
    if card_roi is None or go_norm is None:
        return None
    category = str(raw.get("category") or "日常筹备").strip() or "日常筹备"
    desc = str(raw.get("desc") or f"{category}副本").strip()
    layout = str(raw.get("layout") or ("tall" if category in ("行装整顿", "重案回顾") else "grid")).strip()
    if layout not in _VALID_LAYOUTS:
        layout = "grid"
    scroll_axis = str(raw.get("scroll_axis") or "none").strip()
    if scroll_axis not in _VALID_SCROLL_AXES:
        scroll_axis = "none"
    is_weekly = category == "重案回顾"
    try:
        single_cost = int(raw.get("single_cost", WEEKLY_BOSS_COST if is_weekly else SINGLE_COST))
    except (TypeError, ValueError):
        single_cost = WEEKLY_BOSS_COST if is_weekly else SINGLE_COST
    single_cost = max(10, min(240, single_cost))
    allow_double = bool(raw.get("allow_double", not is_weekly))
    direct_stage_page = bool(raw.get("direct_stage_page", is_weekly))
    has_weekly_limit = bool(raw.get("has_weekly_limit", is_weekly))
    has_team_confirm = bool(raw.get("has_team_confirm", is_weekly))
    has_intro_cg = bool(raw.get("has_intro_cg", is_weekly))
    return StaminaTargetSpec(
        name=name,
        desc=desc,
        card_roi=card_roi,
        go_norm=go_norm,
        category=category,
        layout=layout,
        scroll_axis=scroll_axis,
        single_cost=single_cost,
        allow_double=allow_double,
        direct_stage_page=direct_stage_page,
        has_weekly_limit=has_weekly_limit,
        has_team_confirm=has_team_confirm,
        has_intro_cg=has_intro_cg,
    )


def load_stamina_target_overrides(path: Path = STAMINA_TARGETS_OVERRIDE_PATH) -> tuple[StaminaTargetSpec, ...]:
    """读取外部 data/stamina_targets.json 副本清单（支持数组或 {"targets": [...]}）；缺失或损坏安全返回空元组。"""
    p = Path(path)
    if not p.is_file():
        return ()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("读取外部历练副本清单 %s 失败（已忽略）：%s", p, exc)
        return ()
    items = raw.get("targets") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        log.warning("外部历练副本清单 %s 格式无效（需为 JSON 数组或含 targets 数组的对象），已忽略。", p)
        return ()
    parsed: list[StaminaTargetSpec] = []
    for idx, item in enumerate(items):
        spec = parse_stamina_target_dict(item)
        if spec is None:
            log.warning("外部历练副本清单第 %d 条无效，已跳过。", idx + 1)
            continue
        parsed.append(spec)
    return tuple(parsed)


def _sync_active_targets(targets: tuple[StaminaTargetSpec, ...], override_counts: tuple[int, int] = (0, 0)) -> None:
    global STAMINA_TARGETS, STAMINA_CATEGORIES, _ACTIVE_OVERRIDE_COUNTS
    STAMINA_TARGETS = targets
    _TARGET_MAP.clear()
    for t in targets:
        _TARGET_MAP[t.name] = t
    cats = list(BUILTIN_STAMINA_CATEGORIES)
    for t in targets:
        if t.category and t.category not in cats:
            cats.append(t.category)
    STAMINA_CATEGORIES = tuple(cats)
    _ACTIVE_OVERRIDE_COUNTS = override_counts


def reset_stamina_targets_to_builtin() -> None:
    """将当前内存中的历练副本清单恢复为内置默认列表。"""
    _sync_active_targets(BUILTIN_STAMINA_TARGETS, (0, 0))


def apply_stamina_target_overrides(path: Path = STAMINA_TARGETS_OVERRIDE_PATH) -> tuple[int, int]:
    """加载外部 data/stamina_targets.json 并热合并到内存清单；返回 (覆盖内置数, 新增副本数)。"""
    overrides = load_stamina_target_overrides(path)
    if not overrides:
        reset_stamina_targets_to_builtin()
        return (0, 0)
    merged: list[StaminaTargetSpec] = list(BUILTIN_STAMINA_TARGETS)
    index_by_name: dict[str, int] = {t.name: i for i, t in enumerate(merged)}
    replaced = 0
    added = 0
    for spec in overrides:
        if spec.name in index_by_name:
            merged[index_by_name[spec.name]] = spec
            replaced += 1
        else:
            index_by_name[spec.name] = len(merged)
            merged.append(spec)
            added += 1
    _sync_active_targets(tuple(merged), (replaced, added))
    log.info("已热加载外部历练副本清单 %s：覆盖 %d 项，新增 %d 项（当前共 %d 项）。", path.name, replaced, added, len(merged))
    return (replaced, added)


def get_stamina_targets() -> tuple[StaminaTargetSpec, ...]:
    """返回当前生效的全部历练副本清单（含外部热覆盖项）。"""
    return STAMINA_TARGETS


def active_stamina_override_counts() -> tuple[int, int]:
    """返回最近一次热覆盖生效的 (覆盖内置数, 新增副本数)。"""
    return _ACTIVE_OVERRIDE_COUNTS


def list_stamina_categories() -> tuple[str, ...]:
    """返回全部支持的历练分类（保持展示顺序，含外部新增分类）。"""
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
    """规范化排班队列：仅保留有效历练目标，轮数夹紧在 1..MAX_ROUNDS_SAFE。"""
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


@dataclass(frozen=True)
class StaminaPreset:
    """用户命名的多副本排班预设（可保存多套，一键切换）。"""

    name: str
    queue: tuple[StaminaPlanItem, ...]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "queue": [item.to_dict() for item in self.queue],
        }


def normalize_stamina_presets(raw) -> tuple[StaminaPreset, ...]:
    """规范化命名排班预设列表：去重同名、裁切名称长度、过滤空队列、限制总数上限。"""
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[StaminaPreset] = []
    seen: set[str] = set()
    for elem in raw:
        if isinstance(elem, StaminaPreset):
            name_raw, q_raw = elem.name, elem.queue
        elif isinstance(elem, dict):
            name_raw, q_raw = elem.get("name"), elem.get("queue")
        else:
            continue
        name = " ".join(str(name_raw or "").split())[:24].strip()
        if not name or name in seen:
            continue
        queue = normalize_stamina_queue(q_raw)
        if not queue:
            continue
        seen.add(name)
        out.append(StaminaPreset(name=name, queue=queue))
        if len(out) >= MAX_STAMINA_PRESETS:
            break
    return tuple(out)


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


def normalize_daily_reset_hour(raw: object) -> int:
    """规范化跨日刷新时刻（允许 0 / 4 / 5，默认 4 点）。"""
    try:
        val = int(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_DAILY_RESET_HOUR
    return val if val in DAILY_RESET_HOUR_OPTIONS else DEFAULT_DAILY_RESET_HOUR


def default_weekly_preset_map() -> dict[str, str]:
    """返回周一~周日的默认空映射字典。"""
    return {code: "" for code in WEEKDAY_CODES}


def normalize_weekly_preset_map(
    raw: object,
    *,
    valid_preset_names: Sequence[str] | None = None,
) -> dict[str, str]:
    """规范化周历排班映射：固定包含 MON..SUN 七键，空串表示沿用手动排班。"""
    valid_set = {str(n).strip() for n in valid_preset_names if str(n).strip()} if valid_preset_names is not None else None
    out = default_weekly_preset_map()
    if not isinstance(raw, Mapping):
        return out
    for code in WEEKDAY_CODES:
        val = " ".join(str(raw.get(code) or "").split())[:24].strip()
        if valid_set is not None and val and val not in valid_set:
            val = ""
        out[code] = val
    return out


def cleanup_weekly_preset_map_on_delete(
    weekly_map: Mapping[str, str],
    deleted_name: str,
) -> dict[str, str]:
    """删除排班预设时，自动清理周历映射中指向该预设的星期条目。"""
    target = str(deleted_name or "").strip()
    norm = normalize_weekly_preset_map(weekly_map)
    if not target:
        return norm
    for code in WEEKDAY_CODES:
        if norm[code] == target:
            norm[code] = ""
    return norm


def rename_weekly_preset_map_entry(
    weekly_map: Mapping[str, str],
    old_name: str,
    new_name: str,
) -> dict[str, str]:
    """排班预设改名时同步更新周历映射，保持引用不失效。"""
    old_clean = str(old_name or "").strip()
    new_clean = " ".join(str(new_name or "").split())[:24].strip()
    norm = normalize_weekly_preset_map(weekly_map)
    if not old_clean or not new_clean or old_clean == new_clean:
        return norm
    for code in WEEKDAY_CODES:
        if norm[code] == old_clean:
            norm[code] = new_clean
    return norm


def resolve_logical_weekday(
    now: datetime | None = None,
    *,
    reset_hour: int = DEFAULT_DAILY_RESET_HOUR,
) -> str:
    """按跨日刷新时刻计算当前所属逻辑星期代码（MON..SUN）。

    例如 reset_hour=4 时，周二凌晨 03:59 仍归属周一（MON），04:00 起切为周二（TUE）。
    """
    dt = now if now is not None else datetime.now()
    rh = normalize_daily_reset_hour(reset_hour)
    logical_dt = dt - timedelta(days=1) if (rh > 0 and dt.hour < rh) else dt
    return WEEKDAY_CODES[logical_dt.weekday()]


def resolve_weekly_stamina_queue(
    prefs_or_map: object,
    presets: Sequence[StaminaPreset],
    fallback_queue: Sequence[StaminaPlanItem],
    *,
    enabled: bool | None = None,
    now: datetime | None = None,
    reset_hour: int | None = None,
    manual_override: bool = False,
) -> tuple[tuple[StaminaPlanItem, ...], str, str, str]:
    """根据周历配置解析当日生效排班队列。

    返回 ``(effective_queue, applied_preset_name, weekday_code, source_tag)``：
    - ``source_tag`` 取值：``"manual_override"`` | ``"disabled"`` | ``"weekly_preset"``
      | ``"fallback_unmapped"`` | ``"fallback_missing"``；
    - 映射缺失或对应预设已被删时平滑回退 ``fallback_queue``，绝不抛异常。
    """
    if isinstance(prefs_or_map, Mapping):
        raw_map: object = prefs_or_map
        is_enabled = True if enabled is None else bool(enabled)
        eff_reset_hour = normalize_daily_reset_hour(DEFAULT_DAILY_RESET_HOUR if reset_hour is None else reset_hour)
    else:
        raw_map = getattr(prefs_or_map, "weekly_preset_map", None)
        is_enabled = (
            bool(getattr(prefs_or_map, "weekly_schedule_enabled", False))
            if enabled is None
            else bool(enabled)
        )
        raw_rh = getattr(prefs_or_map, "daily_reset_hour", DEFAULT_DAILY_RESET_HOUR)
        eff_reset_hour = normalize_daily_reset_hour(raw_rh if reset_hour is None else reset_hour)

    weekday = resolve_logical_weekday(now=now, reset_hour=eff_reset_hour)
    if not is_enabled:
        return normalize_stamina_queue(list(fallback_queue)), "", weekday, "disabled"
    if manual_override:
        return normalize_stamina_queue(list(fallback_queue)), "", weekday, "manual_override"

    mapped_name = ""
    if isinstance(raw_map, Mapping):
        mapped_name = " ".join(str(raw_map.get(weekday) or "").split())[:24].strip()
    if not mapped_name:
        return normalize_stamina_queue(list(fallback_queue)), "", weekday, "fallback_unmapped"

    # 按名称直接定位目标预设，仅归一化命中的单条队列（避免对全部预设逐一重建）
    for raw_preset in presets:
        if isinstance(raw_preset, StaminaPreset):
            pname = " ".join(str(raw_preset.name or "").split())[:24].strip()
            if pname == mapped_name:
                q = normalize_stamina_queue(list(raw_preset.queue))
                if q:
                    return q, pname, weekday, "weekly_preset"
                break
        elif isinstance(raw_preset, Mapping):
            pname = " ".join(str(raw_preset.get("name") or "").split())[:24].strip()
            if pname == mapped_name:
                q = normalize_stamina_queue(raw_preset.get("queue"))
                if q:
                    return q, pname, weekday, "weekly_preset"
                break

    return normalize_stamina_queue(list(fallback_queue)), "", weekday, "fallback_missing"
