"""自由组合任务方案（Pipeline）模型、本地持久化与统一编排执行引擎。

设计原则：
- 像一条龙工作流一样，允许玩家按方案自由增删、拖拽排序、勾选启停与重复添加小任务；
- 支持串联「日常事务（历练清体力 / 城市地产 / 侦探行令 / 待办事项）」、
  「城中玩法（咖啡工坊 / 希尔伯特旅馆 / 红藤秘弈）」与「辅助准备（调至深夜 0:00）」；
- 每条任务可继承全局/玩法页默认配置，也可独立覆盖关键参数（副本、轮数、难度等）；
- 跨任务节点统一执行安全回大世界复位（back_to_hud），全程支持 F8 急停与安全红线硬拦截，
  离线回放与单元测试严禁发送真实键鼠输入（DryRunInput）。
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

from svhp.capture import BlackFrameError
from svhp.config import DATA_DIR, PIPELINES_PATH, WEEKLY_PROGRESS_PATH
from svhp.diagnostics import sanitize_json_data, sanitize_text, save_failure_snapshot
from svhp.engine import BotContext, StopRequested, TaskTimeoutError
from svhp.ledger import record_ledger_entry
from svhp.progress import (
    WEEKLY_TASK_LABELS,
    WEEKLY_TASK_SPECS,
    WeeklyProgress,
    filter_remaining_steps,
    load_daily_progress,
    load_weekly_progress,
    logical_date_str,
    mark_weekly_task_done,
    record_step_progress,
)
from svhp.tasks.daily import DAILY_STEPS, is_retryable_step_error
from svhp.tasks.gift import run_gift
from svhp.tasks.gift_data import (
    GiftConfig,
    format_gift_config_summary,
    normalize_gift_config,
)
from svhp.tasks.nav import (
    back_to_hud,
    click_menu_entry,
    click_menu_shortcut,
    detect_page,
    dismiss_benign_popup,
    ensure_menu_page1,
    find_menu_entry,
    open_menu,
)
from svhp.tasks.stamina_data import (
    DEFAULT_STAMINA_TARGET,
    MAX_ROUNDS_SAFE,
    CombatConfig,
    StaminaPlanItem,
    format_stamina_queue,
    normalize_combat_config,
    normalize_stamina_queue,
    resolve_stamina_target,
    stage_tier_label,
)

log = logging.getLogger("svhp")

PIPELINE_SCHEMA_VERSION = 1
PIPELINE_SHARE_FORMAT = "SilverRoutine.PipelineShare"
MAX_PROFILES = 24
MAX_ITEMS_PER_PROFILE = 40

RUN_CONDITION_WEEKDAYS: tuple[tuple[str, str], ...] = (
    ("MON", "周一"),
    ("TUE", "周二"),
    ("WED", "周三"),
    ("THU", "周四"),
    ("FRI", "周五"),
    ("SAT", "周六"),
    ("SUN", "周日"),
)
_WEEKDAY_CODE_SET = {c for c, _ in RUN_CONDITION_WEEKDAYS}
_WEEKDAY_CN_MAP = dict(RUN_CONDITION_WEEKDAYS)
_WEEKDAY_INDEX_TO_CODE = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
_DEFAULT_WEEKLY_KEY_BY_TASK: dict[str, str] = {
    "hilbert": "hilbert_weekly",
    "battle_pass": "battle_pass_weekly",
    "coffee": "coffee_weekly",
}


def normalize_run_condition(raw: object, *, task_id: str = "") -> dict[str, Any]:
    """规范化节点条件执行配置；缺省或非法一律安全回退 ``{"mode": "always"}``。"""
    if not isinstance(raw, dict) or not raw:
        return {"mode": "always"}
    mode = str(raw.get("mode") or "always").strip().lower()
    if mode == "weekdays":
        days_raw = raw.get("weekdays")
        days: list[str] = []
        if isinstance(days_raw, (list, tuple)):
            for d in days_raw:
                code = str(d or "").strip().upper()
                if code in _WEEKDAY_CODE_SET and code not in days:
                    days.append(code)
        if not days:
            return {"mode": "always"}
        # 按周一到周日规范排序
        order = {c: i for i, (c, _) in enumerate(RUN_CONDITION_WEEKDAYS)}
        days.sort(key=lambda c: order[c])
        return {"mode": "weekdays", "weekdays": days}
    if mode == "until_weekly_done":
        default_wk = _DEFAULT_WEEKLY_KEY_BY_TASK.get(str(task_id or "").strip(), WEEKLY_TASK_SPECS[0][0])
        wk = str(raw.get("weekly_key") or default_wk).strip()
        if wk not in WEEKLY_TASK_LABELS:
            wk = default_wk
        return {"mode": "until_weekly_done", "weekly_key": wk}
    return {"mode": "always"}


def format_run_condition_badge(run_condition: object, *, task_id: str = "") -> str:
    """生成任务卡片上的紧凑条件徽章文案（always 返回空字符串）。"""
    cond = normalize_run_condition(run_condition, task_id=task_id)
    mode = cond["mode"]
    if mode == "weekdays":
        days = cond.get("weekdays") or []
        if len(days) == 7:
            return ""
        return "仅" + "/".join(_WEEKDAY_CN_MAP[d] for d in days if d in _WEEKDAY_CN_MAP)
    if mode == "until_weekly_done":
        wk = str(cond.get("weekly_key") or "")
        lbl = WEEKLY_TASK_LABELS.get(wk, "周常")
        return f"本周未满执行·{lbl}" if wk and wk != _DEFAULT_WEEKLY_KEY_BY_TASK.get(task_id, "") else "本周未满执行"
    return ""


def should_run_item(
    item: PipelineItem,
    *,
    now: datetime | None = None,
    reset_hour: int = 4,
    weekly_progress: WeeklyProgress | None = None,
) -> tuple[bool, str]:
    """判定单条编排节点在当前逻辑日期/本周进度下是否应当执行，返回 ``(是否执行, 跳过原因)``。"""
    cond = normalize_run_condition(item.run_condition, task_id=item.task_id)
    mode = cond["mode"]
    if mode == "always":
        return True, ""
    if mode == "weekdays":
        days = set(cond.get("weekdays") or ())
        day_iso = logical_date_str(now, reset_hour=reset_hour)
        widx = date.fromisoformat(day_iso).weekday()
        today_code = _WEEKDAY_INDEX_TO_CODE[widx]
        if today_code in days:
            return True, ""
        want_txt = "/".join(_WEEKDAY_CN_MAP[d] for d in (cond.get("weekdays") or ()) if d in _WEEKDAY_CN_MAP)
        return False, f"条件跳过：仅{want_txt}执行（今日{_WEEKDAY_CN_MAP[today_code]}）"
    if mode == "until_weekly_done":
        wk = str(cond.get("weekly_key") or "")
        if weekly_progress is not None and weekly_progress.is_done(wk):
            wname = WEEKLY_TASK_LABELS.get(wk, wk)
            return False, f"条件跳过：本周「{wname}」已标记完成"
        return True, ""
    return True, ""

PIPELINE_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("daily", "日常事务"),
    ("activity", "城中玩法"),
)

_DAILY_STEP_MAP = {s.id: s for s in DAILY_STEPS}


@dataclass(frozen=True)
class PipelineTaskSpec:
    """可自由组合的小任务元信息。"""

    id: str
    name: str
    category: str          # "daily" | "activity" | "utility"
    description: str
    icon_id: str
    configurable: bool = False


PIPELINE_CATALOG: tuple[PipelineTaskSpec, ...] = (
    # --- 日常事务 ---
    PipelineTaskSpec(
        id="stamina",
        name="历练清体力",
        category="daily",
        description="自动调至深夜 0:00 后前往历练副本、选阶战斗并领奖，支持独立指定副本/轮数或跟随全局排班",
        icon_id="stamina",
        configurable=True,
    ),
    PipelineTaskSpec(
        id="estate",
        name="城市地产收益",
        category="daily",
        description="收取城市地产累计收益、一键续派与流动沙龙巡检",
        icon_id="estate",
        configurable=False,
    ),
    PipelineTaskSpec(
        id="battle_pass",
        name="侦探行令检查",
        category="daily",
        description="领取纪事周经验与行录免费升级奖励（严禁点击付费升级）",
        icon_id="battle_pass",
        configurable=False,
    ),
    PipelineTaskSpec(
        id="gift",
        name="每日送礼",
        category="daily",
        description="前往同谋页为角色赠送背包礼物（优先偏好与专属，不消耗古董币）",
        icon_id="gift",
        configurable=True,
    ),
    PipelineTaskSpec(
        id="todo",
        name="待办事项",
        category="daily",
        description="领取城中漫游活跃度任务与阶段礼盒",
        icon_id="todo",
        configurable=False,
    ),
    # --- 城中玩法（均支持从大世界自动寻路进入） ---
    PipelineTaskSpec(
        id="coffee",
        name="咖啡工坊",
        category="activity",
        description="从大世界自动进入咖啡工坊执行货架识别与冲星连刷",
        icon_id="coffee",
        configurable=True,
    ),
    PipelineTaskSpec(
        id="hilbert",
        name="希尔伯特旅馆",
        category="activity",
        description="从大世界自动进入希尔伯特旅馆爬塔通关或第 1 关速刷",
        icon_id="hilbert",
        configurable=True,
    ),
    PipelineTaskSpec(
        id="redvine",
        name="红藤秘弈",
        category="activity",
        description="从大世界自动进入红藤秘弈全自动竞秘连刷",
        icon_id="redvine",
        configurable=True,
    ),
)

_CATALOG_MAP: dict[str, PipelineTaskSpec] = {spec.id: spec for spec in PIPELINE_CATALOG}


def list_pipeline_tasks(category: str | None = None) -> list[PipelineTaskSpec]:
    """返回任务库全部小任务（可按分类过滤）。"""
    if not category:
        return list(PIPELINE_CATALOG)
    return [spec for spec in PIPELINE_CATALOG if spec.category == category]


def get_pipeline_task(task_id: str) -> PipelineTaskSpec:
    """按任务 ID 查找小任务元信息。"""
    key = str(task_id or "").strip()
    if key not in _CATALOG_MAP:
        raise KeyError(f"未知任务类型: {task_id!r}（可选: {', '.join(_CATALOG_MAP)}）")
    return _CATALOG_MAP[key]


def new_item_uid() -> str:
    """生成短随机条目唯一 ID。"""
    return f"it_{uuid.uuid4().hex[:8]}"


def new_profile_id() -> str:
    """生成短随机方案唯一 ID。"""
    return f"pf_{uuid.uuid4().hex[:8]}"


def normalize_item_params(task_id: str, raw: object) -> dict[str, Any]:
    """按任务类型规范化单条任务的独立参数覆盖（空字典表示跟随全局/玩法页配置）。"""
    if not isinstance(raw, dict) or not raw:
        return {}
    tid = str(task_id or "").strip()

    if tid == "stamina":
        mode = str(raw.get("mode") or "global").strip()
        if mode != "custom":
            return {}
        target = resolve_stamina_target(raw.get("target")).name
        try:
            rounds = max(0, min(MAX_ROUNDS_SAFE, int(raw.get("rounds", 0))))
        except (TypeError, ValueError):
            rounds = 0
        try:
            stage_tier = int(raw.get("stage_tier", -1))
        except (TypeError, ValueError):
            stage_tier = -1
        if stage_tier not in (-1, 0, 1, 2, 3, 4, 5, 6):
            stage_tier = -1
        return {
            "mode": "custom",
            "target": target,
            "rounds": rounds,
            "stage_tier": stage_tier,
        }

    if tid == "gift":
        if str(raw.get("mode") or "global").strip() != "custom":
            return {}
        gcfg = normalize_gift_config(raw)
        return {
            "mode": "custom",
            **gcfg.to_dict(),
        }

    if tid == "coffee":
        if str(raw.get("mode") or "saved").strip() != "custom":
            return {}
        tab = str(raw.get("tab") or "日常营业").strip()
        if tab not in ("日常营业", "峰值营业"):
            tab = "日常营业"
        try:
            max_rounds = max(1, min(30, int(raw.get("max_rounds", 1))))
        except (TypeError, ValueError):
            max_rounds = 1
        return {
            "mode": "custom",
            "tab": tab,
            "max_rounds": max_rounds,
            "auto_advance_stage": bool(raw.get("auto_advance_stage", True)),
            "claim_reward": bool(raw.get("claim_reward", True)),
        }

    if tid == "hilbert":
        if str(raw.get("mode") or "saved").strip() != "custom":
            return {}
        play_mode = str(raw.get("play_mode") or "full_run").strip()
        if play_mode not in ("full_run", "floor1_farm"):
            play_mode = "full_run"
        tier_name = str(raw.get("tier_name") or "辉煌岁月层级").strip()
        if tier_name not in ("辉煌岁月层级", "窃语与秘辛层级", "摩登时代层级"):
            tier_name = "辉煌岁月层级"
        try:
            difficulty = max(0, min(5, int(raw.get("difficulty", 0))))
        except (TypeError, ValueError):
            difficulty = 0
        try:
            max_rounds = max(1, min(30, int(raw.get("max_rounds", 1))))
        except (TypeError, ValueError):
            max_rounds = 1
        door_preset = str(raw.get("door_preset") or "combat_steady").strip()
        if door_preset not in ("combat_steady", "combat_high", "supply_fast"):
            door_preset = "combat_steady"
        out_h: dict[str, Any] = {
            "mode": "custom",
            "play_mode": play_mode,
            "tier_name": tier_name,
            "difficulty": difficulty,
            "max_rounds": max_rounds,
            "door_preset": door_preset,
        }
        if "card_strategy" in raw and raw.get("card_strategy") is not None:
            cs = str(raw.get("card_strategy") or "").strip()
            if cs in ("smart_damage", "smart", "smart_survival", "first"):
                out_h["card_strategy"] = cs
        if "ensure_simplified_combat" in raw and raw.get("ensure_simplified_combat") is not None:
            out_h["ensure_simplified_combat"] = bool(raw.get("ensure_simplified_combat"))
        return out_h

    if tid == "redvine":
        if str(raw.get("mode") or "saved").strip() != "custom":
            return {}
        try:
            character_index = max(0, min(6, int(raw.get("character_index", 0))))
        except (TypeError, ValueError):
            character_index = 0
        max_diff = 8 if character_index in (0, 1) else 3
        try:
            difficulty = max(1, min(max_diff, int(raw.get("difficulty", 1))))
        except (TypeError, ValueError):
            difficulty = 1
        try:
            loops = max(1, min(50, int(raw.get("loops", 1))))
        except (TypeError, ValueError):
            loops = 1
        return {
            "mode": "custom",
            "character_index": character_index,
            "difficulty": difficulty,
            "loops": loops,
            "auto_advance": bool(raw.get("auto_advance", False)),
            "claim_rewards": bool(raw.get("claim_rewards", True)),
        }

    return {}


@dataclass(frozen=True)
class PipelineItem:
    """方案队列中的单条小任务实例（同一任务类型可多次出现，以 uid 区分）。"""

    uid: str
    task_id: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    run_condition: dict[str, Any] = field(default_factory=lambda: {"mode": "always"})

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "uid": self.uid,
            "task_id": self.task_id,
            "enabled": bool(self.enabled),
        }
        norm_p = normalize_item_params(self.task_id, self.params)
        if norm_p:
            payload["params"] = norm_p
        norm_c = normalize_run_condition(self.run_condition, task_id=self.task_id)
        if norm_c.get("mode") != "always":
            payload["run_condition"] = norm_c
        return payload

    @classmethod
    def from_dict(cls, raw: object, *, used_uids: set[str] | None = None) -> PipelineItem | None:
        if not isinstance(raw, dict):
            return None
        tid = str(raw.get("task_id") or "").strip()
        if tid not in _CATALOG_MAP:
            return None
        uid = str(raw.get("uid") or "").strip()
        if not uid or (used_uids is not None and uid in used_uids):
            uid = new_item_uid()
        if used_uids is not None:
            used_uids.add(uid)
        enabled = bool(raw.get("enabled", True))
        params = normalize_item_params(tid, raw.get("params"))
        run_condition = normalize_run_condition(raw.get("run_condition"), task_id=tid)
        return cls(uid=uid, task_id=tid, enabled=enabled, params=params, run_condition=run_condition)


@dataclass(frozen=True)
class PipelineProfile:
    """一套命名的自由组合任务方案。"""

    id: str
    name: str
    items: tuple[PipelineItem, ...] = ()

    def enabled_items(self) -> list[PipelineItem]:
        return [it for it in self.items if it.enabled]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "items": [it.to_dict() for it in self.items[:MAX_ITEMS_PER_PROFILE]],
        }

    @classmethod
    def from_dict(cls, raw: object, *, used_ids: set[str] | None = None) -> PipelineProfile | None:
        if not isinstance(raw, dict):
            return None
        name = str(raw.get("name") or "").strip()[:28]
        if not name:
            return None
        pid = str(raw.get("id") or "").strip()
        if not pid or (used_ids is not None and pid in used_ids):
            pid = new_profile_id()
        if used_ids is not None:
            used_ids.add(pid)
        raw_items = raw.get("items")
        items: list[PipelineItem] = []
        used_uids: set[str] = set()
        if isinstance(raw_items, list):
            for entry in raw_items[:MAX_ITEMS_PER_PROFILE]:
                parsed = PipelineItem.from_dict(entry, used_uids=used_uids)
                if parsed is not None:
                    items.append(parsed)
        return cls(id=pid, name=name, items=tuple(items))


@dataclass(frozen=True)
class PipelineStore:
    """全部方案的集合及当前激活方案 ID。"""

    active_profile_id: str
    profiles: tuple[PipelineProfile, ...]

    def active_profile(self) -> PipelineProfile:
        for p in self.profiles:
            if p.id == self.active_profile_id:
                return p
        return self.profiles[0]

    def get_profile(self, profile_id: str) -> PipelineProfile | None:
        for p in self.profiles:
            if p.id == profile_id:
                return p
        return None

    def find_profile(self, query: str) -> PipelineProfile | None:
        """按方案 ID 或方案名称（优先精确，次选忽略大小写）查找方案。"""
        q = str(query or "").strip()
        if not q:
            return None
        for p in self.profiles:
            if p.id == q:
                return p
        for p in self.profiles:
            if p.name == q:
                return p
        ql = q.lower()
        for p in self.profiles:
            if p.id.lower() == ql or p.name.lower() == ql:
                return p
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PIPELINE_SCHEMA_VERSION,
            "active_profile_id": self.active_profile().id,
            "profiles": [p.to_dict() for p in self.profiles[:MAX_PROFILES]],
        }


def build_default_profiles(selected_daily_steps: Sequence[str] | None = None) -> tuple[PipelineProfile, ...]:
    """构造内置默认方案集（兼容旧版 selected_steps 勾选状态）。"""
    if selected_daily_steps is None:
        enabled_set = {s.id for s in DAILY_STEPS}
    else:
        enabled_set = {str(x) for x in selected_daily_steps}

    std_items = tuple(
        PipelineItem(uid=f"std_{s.id}", task_id=s.id, enabled=(s.id in enabled_set))
        for s in DAILY_STEPS
    )
    fast_items = (
        PipelineItem(uid="fast_stamina", task_id="stamina", enabled=True),
        PipelineItem(uid="fast_todo", task_id="todo", enabled=True),
    )
    combo_items = (
        PipelineItem(uid="combo_stamina", task_id="stamina", enabled=True),
        PipelineItem(uid="combo_estate", task_id="estate", enabled=True),
        PipelineItem(uid="combo_bp", task_id="battle_pass", enabled=True),
        PipelineItem(uid="combo_gift", task_id="gift", enabled=True),
        PipelineItem(uid="combo_todo", task_id="todo", enabled=True),
        PipelineItem(uid="combo_coffee", task_id="coffee", enabled=True),
        PipelineItem(uid="combo_hilbert", task_id="hilbert", enabled=False),
        PipelineItem(uid="combo_redvine", task_id="redvine", enabled=False),
    )
    return (
        PipelineProfile(id="default_daily", name="标准日常", items=std_items),
        PipelineProfile(id="fast_stamina", name="极速清体力", items=fast_items),
        PipelineProfile(id="daily_activities", name="日常 + 城中玩法", items=combo_items),
    )


def load_pipeline_store(
    path: Path = PIPELINES_PATH,
    *,
    legacy_selected_steps: Sequence[str] | None = None,
) -> PipelineStore:
    """读取本地自由组合方案配置；首次启动或损坏时自动从默认模板平滑初始化。"""
    p = Path(path)
    default_profiles = build_default_profiles(legacy_selected_steps)
    default_store = PipelineStore(active_profile_id=default_profiles[0].id, profiles=default_profiles)
    if not p.is_file():
        return default_store
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return default_store
        raw_profiles = raw.get("profiles")
        if not isinstance(raw_profiles, list) or not raw_profiles:
            return default_store
        used_ids: set[str] = set()
        profiles: list[PipelineProfile] = []
        for entry in raw_profiles[:MAX_PROFILES]:
            parsed = PipelineProfile.from_dict(entry, used_ids=used_ids)
            if parsed is not None:
                profiles.append(parsed)
        if not profiles:
            return default_store
        active_id = str(raw.get("active_profile_id") or "").strip()
        if not any(prof.id == active_id for prof in profiles):
            active_id = profiles[0].id
        return PipelineStore(active_profile_id=active_id, profiles=tuple(profiles))
    except Exception:
        return default_store


def save_pipeline_store(store: PipelineStore, path: Path = PIPELINES_PATH) -> None:
    """原子持久化方案集至 data/pipelines.json。"""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(store.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)
    except Exception as exc:
        log.warning("保存自由任务方案失败（已忽略）：%s", exc)


def format_item_summary(
    item: PipelineItem,
    *,
    global_stamina_target: str = DEFAULT_STAMINA_TARGET,
    global_stamina_queue: Sequence[StaminaPlanItem] = (),
    global_schedule_enabled: bool = False,
) -> str:
    """生成任务卡片行内紧凑中文摘要（类似 MaaEnd 行内参数提示）。"""
    tid = item.task_id
    params = normalize_item_params(tid, item.params)

    if tid == "stamina":
        if params.get("mode") == "custom":
            spec = resolve_stamina_target(params.get("target"))
            rounds = int(params.get("rounds", 0))
            rounds_txt = f"{rounds} 轮" if rounds > 0 else "刷空精力"
            tier = int(params.get("stage_tier", -1))
            tier_txt = f" · {stage_tier_label(tier)}" if tier >= 0 else ""
            return f"独立指定：{spec.name} · {rounds_txt}{tier_txt}"
        if global_schedule_enabled and global_stamina_queue:
            return f"多本排班 · {format_stamina_queue(global_stamina_queue)}"
        spec = resolve_stamina_target(global_stamina_target)
        return f"{spec.category} · {spec.name}"

    if tid == "coffee":
        if params.get("mode") == "custom":
            tab = str(params.get("tab", "日常营业"))
            rounds = int(params.get("max_rounds", 1))
            adv = "自动冲星" if params.get("auto_advance_stage", True) else "固定关卡"
            return f"独立指定：{tab} · {rounds} 轮 · {adv}"
        return "跟随「城中玩法 → 咖啡工坊」配置 · 大世界自动寻路"

    if tid == "hilbert":
        if params.get("mode") == "custom":
            pm = "第1关速刷" if params.get("play_mode") == "floor1_farm" else "完整爬塔"
            diff = int(params.get("difficulty", 0))
            diff_txt = f"难度 {diff}" if diff > 0 else "自动最高难度"
            rounds = int(params.get("max_rounds", 1))
            cs_map = {
                "smart_damage": "输出选卡",
                "smart": "均衡选卡",
                "smart_survival": "生存选卡",
                "first": "极速首卡",
            }
            cs_key = str(params.get("card_strategy") or "")
            cs_txt = f" · {cs_map[cs_key]}" if cs_key in cs_map else ""
            return f"独立指定：{pm} · {diff_txt} · {rounds} 轮{cs_txt}"
        return "跟随「城中玩法 → 希尔伯特旅馆」配置 · 大世界自动寻路"

    if tid == "redvine":
        if params.get("mode") == "custom":
            ch = int(params.get("character_index", 0))
            ch_txt = f"角色 {ch:02d}" if ch > 0 else "当前角色"
            diff = int(params.get("difficulty", 1))
            loops = int(params.get("loops", 1))
            adv = " · 自动闯关" if params.get("auto_advance", False) else ""
            return f"独立指定：{ch_txt} · 难度 {diff} · {loops} 轮{adv}"
        return "跟随「城中玩法 → 红藤秘弈」配置 · 大世界自动寻路"

    if tid == "estate":
        return "收取地产收益 · 自动续派 · 流动沙龙巡检"
    if tid == "battle_pass":
        return "纪事收周经验 · 行录领免费奖励"
    if tid == "gift":
        if params.get("mode") == "custom":
            return "独立指定：" + format_gift_config_summary(normalize_gift_config(params))
        return "跟随「今日行程」送礼偏好 · 仅用背包礼物"
    if tid == "todo":
        return "领取活跃度任务与阶段礼盒"
    spec = _CATALOG_MAP.get(tid)
    return spec.description if spec else tid


def is_standard_daily_sequence(items: Sequence[PipelineItem]) -> bool:
    """判断启用条目是否为纯标准日常任务且无重复（可与今日断点进度完美联动）。"""
    enabled = [it for it in items if it.enabled]
    if not enabled:
        return False
    seen: set[str] = set()
    for it in enabled:
        if it.task_id not in _DAILY_STEP_MAP:
            return False
        if it.task_id in seen:
            return False
        seen.add(it.task_id)
    return True


ItemCallback = Callable[[str, str, str, str], None]  # (uid, task_id, status, message)


_SAFE_EXIT_PROMPT_WORDS = (
    "是否退出咖啡工坊",
    "退出咖啡工坊",
    "离开咖啡工坊",
    "退出当前玩法",
    "当前进度可获得以上奖励",
    "是否结算",
)
_EXIT_RISK_WORDS = ("购买", "充值", "解锁", "晶体", "稳定剂", "补充精力", "退出游戏", "放弃奖励")
_ROI_EXIT_DIALOG = (0.25, 0.25, 0.75, 0.78)


def _confirm_safe_activity_exit(ctx: BotContext, frame=None) -> bool:
    """在退出玩法大厅（如咖啡工坊）出现无风险退出确认框时自动点击「确认」。"""
    from svhp.vision import find_text

    f = frame or ctx.grab()
    lines = ctx.read_ocr(f, roi=_ROI_EXIT_DIALOG)
    if not lines:
        return False
    if find_text(lines, _EXIT_RISK_WORDS, min_confidence=0.65) is not None:
        return False
    if find_text(lines, _SAFE_EXIT_PROMPT_WORDS, min_confidence=0.70) is None:
        return False
    confirm_hit = find_text(lines, ["确认"], min_confidence=0.75, exact=True)
    if confirm_hit is None:
        return False
    log.info("检测到安全退出玩法确认弹窗，点击「确认」返回大世界...")
    ctx.click_match(confirm_hit, f, cooldown_s=0.8)
    return True


def _safe_return_to_hud(ctx: BotContext, *, max_esc: int = 8) -> None:
    """在串联不同任务/玩法之间，稳健退回大世界主界面或 Esc 菜单。"""
    if ctx.dry_run:
        return
    try:
        if _confirm_safe_activity_exit(ctx):
            ctx.sleep(0.6)
    except StopRequested:
        raise
    except Exception:
        pass
    try:
        st = back_to_hud(ctx, max_esc=max_esc)
        if st.page in ("hud", "menu"):
            return
    except StopRequested:
        raise
    except Exception as exc:
        log.debug("节点间首次返回主界面未直接命中（%s），尝试关闭良性弹窗后再复位", exc)

    # 二次兜底：尝试确认安全退出玩法/关闭良性弹窗再按 ESC 退回
    for _ in range(4):
        ctx.check_stop()
        try:
            frame = ctx.grab()
            if detect_page(frame.image, ctx.ocr).page in ("hud", "menu"):
                return
            if _confirm_safe_activity_exit(ctx, frame=frame):
                ctx.sleep(0.6)
                continue
            if dismiss_benign_popup(ctx, frame=frame):
                ctx.sleep(0.5)
                continue
        except BlackFrameError:
            ctx.sleep(0.5)
            continue
        ctx.press("esc", cooldown_s=0.6)
    back_to_hud(ctx, max_esc=4)


def _run_coffee_node(ctx: BotContext, params: dict[str, Any], *, data_dir: Path) -> str:
    from svhp.activities.coffee import CoffeeConfig, load_coffee_config, run_coffee

    base_cfg = load_coffee_config(data_dir / "activities" / "coffee.json")
    if params.get("mode") == "custom":
        cfg = replace(
            base_cfg,
            start_mode="navigate",
            tab=str(params.get("tab", base_cfg.tab)),
            max_rounds=int(params.get("max_rounds", base_cfg.max_rounds)),
            auto_advance_stage=bool(params.get("auto_advance_stage", base_cfg.auto_advance_stage)),
            claim_reward=bool(params.get("claim_reward", base_cfg.claim_reward)),
        )
    else:
        cfg = replace(base_cfg, start_mode="navigate")
    if not isinstance(cfg, CoffeeConfig):
        cfg = CoffeeConfig(start_mode="navigate")
    return run_coffee(ctx, cfg)


def _run_hilbert_node(ctx: BotContext, params: dict[str, Any], *, data_dir: Path) -> str:
    from svhp.activities.hilbert import HilbertConfig, load_hilbert_config, run_hilbert

    base_cfg = load_hilbert_config(data_dir / "activities" / "hilbert.json")
    if params.get("mode") == "custom":
        cfg = replace(
            base_cfg,
            start_mode="navigate",
            play_mode=str(params.get("play_mode", base_cfg.play_mode)),
            tier_name=str(params.get("tier_name", base_cfg.tier_name)),
            difficulty=int(params.get("difficulty", base_cfg.difficulty)),
            max_rounds=int(params.get("max_rounds", base_cfg.max_rounds)),
            door_preset=str(params.get("door_preset", base_cfg.door_preset)),
            card_strategy=str(params.get("card_strategy", base_cfg.card_strategy)),
            ensure_simplified_combat=bool(params.get("ensure_simplified_combat", base_cfg.ensure_simplified_combat)),
        )
    else:
        cfg = replace(base_cfg, start_mode="navigate")
    if not isinstance(cfg, HilbertConfig):
        cfg = HilbertConfig(start_mode="navigate")
    return run_hilbert(ctx, cfg)


def _run_redvine_node(ctx: BotContext, params: dict[str, Any], *, data_dir: Path) -> str:
    from svhp.activities.redvine.runner import load_redvine_config, run_redvine

    base_cfg = load_redvine_config(data_dir / "activities" / "redvine.json")
    if params.get("mode") == "custom":
        cfg = replace(
            base_cfg,
            entry_mode="world",
            character_index=int(params.get("character_index", base_cfg.character_index)),
            difficulty=int(params.get("difficulty", base_cfg.difficulty)),
            loops=int(params.get("loops", base_cfg.loops)),
            auto_advance=bool(params.get("auto_advance", base_cfg.auto_advance)),
            claim_rewards=bool(params.get("claim_rewards", base_cfg.claim_rewards)),
        ).normalized()
    else:
        cfg = replace(base_cfg, entry_mode="world").normalized()
    return run_redvine(ctx, cfg)


def export_pipeline_profile_share(profile: PipelineProfile) -> str:
    """将单套 Pipeline 方案脱敏导出为带版本头的紧凑分享 JSON（剔除本机 UID 与敏感路径）。"""
    clean_items: list[dict[str, Any]] = []
    for it in profile.items[:MAX_ITEMS_PER_PROFILE]:
        entry: dict[str, Any] = {
            "task_id": it.task_id,
            "enabled": bool(it.enabled),
        }
        norm_p = normalize_item_params(it.task_id, it.params)
        if norm_p:
            entry["params"] = sanitize_json_data(norm_p)
        norm_c = normalize_run_condition(it.run_condition, task_id=it.task_id)
        if norm_c.get("mode") != "always":
            entry["run_condition"] = norm_c
        clean_items.append(entry)

    payload = {
        "format": PIPELINE_SHARE_FORMAT,
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "profile": {
            "name": sanitize_text(str(profile.name or "导入方案").strip())[:28] or "导入方案",
            "items": clean_items,
        },
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _dedupe_profile_name(base_name: str, existing_names: Sequence[str]) -> str:
    existing = {str(n or "").strip() for n in existing_names if str(n or "").strip()}
    clean = str(base_name or "导入方案").strip()[:28] or "导入方案"
    if clean not in existing:
        return clean
    cand = f"{clean[:22]} (导入)"
    if cand not in existing:
        return cand
    for idx in range(2, 100):
        c2 = f"{clean[:19]} (导入{idx})"
        if c2 not in existing:
            return c2
    return f"{clean[:18]}_{uuid.uuid4().hex[:4]}"


def import_pipeline_profile_share(
    raw_text: str,
    *,
    existing_names: Sequence[str] = (),
) -> PipelineProfile:
    """严格校验并解析分享文本/JSON，返回全新的 PipelineProfile（不覆写同名已有方案）。"""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("导入内容为空，请粘贴完整的方案分享 JSON。")
    # 兼容直接粘贴 Markdown 代码块或带前后提示文案的文本
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    elif not text.startswith("{"):
        lpos, rpos = text.find("{"), text.rfind("}")
        if lpos >= 0 and rpos > lpos:
            text = text[lpos : rpos + 1]

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"方案 JSON 格式无效：{exc.msg}") from None

    if not isinstance(data, dict):
        raise ValueError("方案数据顶层必须为 JSON 对象。")

    fmt = data.get("format")
    if fmt is not None and str(fmt) != PIPELINE_SHARE_FORMAT:
        raise ValueError(f"不支持的分享格式标记：{fmt}")
    sv = data.get("schema_version")
    if sv is not None:
        try:
            if int(sv) > PIPELINE_SCHEMA_VERSION:
                raise ValueError(f"分享方案版本过新（v{sv}），请先升级 SilverRoutine 后再导入。")
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and "过新" in str(exc):
                raise
            raise ValueError("方案 schema_version 字段非法。") from None

    prof_raw = data.get("profile") if isinstance(data.get("profile"), dict) else data
    if not isinstance(prof_raw, dict):
        raise ValueError("缺少 profile 方案结构。")
    raw_items = prof_raw.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("方案内缺少有效任务列表（items 不能为空）。")
    if len(raw_items) > MAX_ITEMS_PER_PROFILE:
        raise ValueError(f"方案任务数超出上限（最多 {MAX_ITEMS_PER_PROFILE} 项）。")

    items: list[PipelineItem] = []
    used_uids: set[str] = set()
    invalid_tasks: list[str] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            raise ValueError("方案任务条目格式非法（必须为对象）。")
        tid = str(entry.get("task_id") or "").strip()
        if tid not in _CATALOG_MAP:
            invalid_tasks.append(tid or "<空>")
            continue
        parsed = PipelineItem.from_dict(
            {
                "uid": new_item_uid(),
                "task_id": tid,
                "enabled": bool(entry.get("enabled", True)),
                "params": entry.get("params"),
                "run_condition": entry.get("run_condition"),
            },
            used_uids=used_uids,
        )
        if parsed is not None:
            items.append(parsed)

    if invalid_tasks:
        raise ValueError(f"包含无法识别的任务类型：{', '.join(invalid_tasks[:4])}")
    if not items:
        raise ValueError("未解析到任何有效任务条目。")

    raw_name = sanitize_text(str(prof_raw.get("name") or "导入方案").strip())
    final_name = _dedupe_profile_name(raw_name, existing_names)
    return PipelineProfile(id=new_profile_id(), name=final_name, items=tuple(items))


def _maybe_mark_weekly_done_after_node(
    item: PipelineItem,
    result_msg: str,
    *,
    weekly_progress_path: Path | None,
    now: datetime | None,
    reset_hour: int,
) -> None:
    """节点执行完成后自动根据条件或结果文本标记本周周常进度。"""
    if weekly_progress_path is None:
        return
    cond = normalize_run_condition(item.run_condition, task_id=item.task_id)
    if cond.get("mode") == "until_weekly_done" and cond.get("weekly_key"):
        mark_weekly_task_done(
            str(cond["weekly_key"]),
            done=True,
            path=weekly_progress_path,
            now=now,
            reset_hour=reset_hour,
        )
        return
    msg = str(result_msg or "")
    if item.task_id == "hilbert" and any(k in msg for k in ("每周报酬", "周报酬", "领满", "已达上限")):
        mark_weekly_task_done("hilbert_weekly", done=True, path=weekly_progress_path, now=now, reset_hour=reset_hour)
    elif item.task_id == "battle_pass" and any(k in msg for k in ("周经验已满", "本周经验已达上限", "已满")):
        mark_weekly_task_done("battle_pass_weekly", done=True, path=weekly_progress_path, now=now, reset_hour=reset_hour)
    elif item.task_id == "coffee" and any(k in msg for k in ("清空", "余下空闲行程已清", "无剩余票")):
        mark_weekly_task_done("coffee_weekly", done=True, path=weekly_progress_path, now=now, reset_hour=reset_hour)


def run_pipeline(
    ctx: BotContext,
    items: Sequence[PipelineItem],
    *,
    profile_name: str = "自定义方案",
    on_item: ItemCallback | None = None,
    on_world_ready: Callable[[str], None] | None = None,
    auto_enter_world: bool = False,
    stamina_target: str = DEFAULT_STAMINA_TARGET,
    stamina_queue: Sequence[StaminaPlanItem] | None = None,
    combat_config: CombatConfig | None = None,
    gift_config: GiftConfig | None = None,
    progress_path: Path | None = None,
    weekly_progress_path: Path | None = None,
    ledger_path: Path | None = None,
    data_dir: Path = DATA_DIR,
    resume: bool = False,
    ensure_simplified_setup: bool = False,
    on_simplified_checked: Callable[[], None] | None = None,
    retry_failed_step: bool = False,
    daily_reset_hour: int = 0,
    now: datetime | None = None,
) -> str:
    """按顺序执行自由组合任务队列（支持日常、三大城中玩法与节点条件执行）。"""
    active_items = [it for it in items if it.enabled]
    if not active_items:
        raise ValueError("当前方案未勾选任何小任务，请至少勾选 1 项后再出发。")

    notify: ItemCallback = on_item or (lambda *_: None)
    use_daily_progress = is_standard_daily_sequence(active_items)

    # 先按条件过滤（weekdays / until_weekly_done），不满足的节点优雅跳过并记日志
    eff_weekly_path = weekly_progress_path if weekly_progress_path is not None else (Path(data_dir) / "weekly_progress.json")
    wk_reset_hour = daily_reset_hour if int(daily_reset_hour or 0) > 0 else 4
    weekly_prog = load_weekly_progress(eff_weekly_path, now=now, reset_hour=wk_reset_hour)
    filtered_items: list[PipelineItem] = []
    skipped_notes: list[str] = []
    for it in active_items:
        ok_cond, skip_reason = should_run_item(
            it,
            now=now,
            reset_hour=wk_reset_hour,
            weekly_progress=weekly_prog,
        )
        if not ok_cond:
            spec = get_pipeline_task(it.task_id)
            log.info("跳过方案节点「%s」：%s", spec.name, skip_reason)
            notify(it.uid, it.task_id, "done", skip_reason)
            skipped_notes.append(f"{spec.name}({skip_reason})")
            continue
        filtered_items.append(it)
    active_items = filtered_items
    if not active_items:
        return f"方案「{profile_name}」所有节点均按条件跳过：{' | '.join(skipped_notes)}"

    if resume and use_daily_progress and progress_path is not None:
        prog = load_daily_progress(progress_path, reset_hour=daily_reset_hour)
        for it in active_items:
            if prog.steps.get(it.task_id) == "done":
                notify(it.uid, it.task_id, "done", "今日已完成（断点跳过）")
        remain_ids = set(filter_remaining_steps([it.task_id for it in active_items], prog))
        if not remain_ids:
            return "[断点续跑] 所选方案今日已全部完成，无需重复执行"
        active_items = [it for it in active_items if it.task_id in remain_ids]

    if auto_enter_world and not ctx.dry_run:
        from svhp.launcher import enter_game_world

        enter_game_world(ctx, timeout_s=120.0)
        ctx.sleep(1.2)

    frame = ctx.grab()
    start = detect_page(frame.image, ctx.ocr)
    if start.page not in ("hud", "menu") and not ctx.dry_run:
        if dismiss_benign_popup(ctx, frame=frame):
            ctx.sleep(0.5)
            frame = ctx.grab()
            start = detect_page(frame.image, ctx.ocr)
    if start.page not in ("hud", "menu"):
        raise RuntimeError(f"请先停在大世界主界面或 Esc 菜单页再启动方案（当前：{start.reason}）")
    if not ctx.dry_run and callable(on_world_ready):
        try:
            on_world_ready(start.reason)
        except Exception:  # noqa: BLE001
            pass

    # 离线演练模式：严禁发真输入，仅输出完整计划串联与菜单入口校验
    if ctx.dry_run:
        labels: list[str] = []
        for it in active_items:
            spec = get_pipeline_task(it.task_id)
            summary = format_item_summary(
                it,
                global_stamina_target=stamina_target,
                global_stamina_queue=stamina_queue or (),
                global_schedule_enabled=bool(stamina_queue),
            )
            labels.append(f"{spec.name}({summary})")
            notify(it.uid, it.task_id, "planned", summary)
        if start.page == "hud":
            open_menu(ctx)
        elif start.page == "menu" and ensure_menu_page1(ctx):
            for it in active_items:
                dstep = _DAILY_STEP_MAP.get(it.task_id)
                if dstep is not None and dstep.menu_entry:
                    hit = find_menu_entry(frame.image, ctx.ocr, dstep.menu_entry)
                    if hit is None:
                        notify(it.uid, it.task_id, "failed", f"未定位入口「{dstep.menu_entry}」")
                        raise RuntimeError(f"Esc 菜单页未定位到入口「{dstep.menu_entry}」")
        return f"[演练] 方案「{profile_name}」计划依次执行 {len(active_items)} 项：{' -> '.join(labels)}"

    # 实机执行：逐条串联并保证节点间回到大世界主界面
    from svhp.tasks.game_time import ensure_night_time_for_stamina
    from svhp.tasks.stamina import run_stamina_queue, run_stamina_target

    base_combat = normalize_combat_config(combat_config)
    global_queue = normalize_stamina_queue(stamina_queue) if stamina_queue else ()
    simplified_done = not ensure_simplified_setup
    results: list[str] = []
    t0_all = ctx._clock()

    for idx, it in enumerate(active_items, 1):
        ctx.check_stop()
        spec = get_pipeline_task(it.task_id)
        params = normalize_item_params(it.task_id, it.params)
        step_t0 = ctx._clock()
        log.info("=== [%d/%d] 开始执行：%s (%s) ===", idx, len(active_items), spec.name, it.task_id)
        notify(it.uid, it.task_id, "running", "进行中")

        def _execute_node_once() -> str:
            nonlocal simplified_done
            tid = it.task_id

            if tid in _DAILY_STEP_MAP:
                dstep = _DAILY_STEP_MAP[tid]
                if tid == "stamina" and base_combat.auto_night_time:
                    try:
                        ensure_night_time_for_stamina(ctx)
                    except StopRequested:
                        raise
                    except Exception as exc:
                        log.warning("自动调深夜 0:00 跳过（%s），继续清体力", exc)
                if tid == "stamina" and not simplified_done and base_combat.mode in ("auto", "simplified"):
                    from svhp.tasks.combat_setup import ensure_simplified_combat_mode

                    try:
                        ensure_simplified_combat_mode(ctx)
                        simplified_done = True
                        if on_simplified_checked is not None:
                            on_simplified_checked()
                    except StopRequested:
                        raise
                    except Exception as exc:
                        log.warning("首次检查简化战斗模式跳过（%s），继续清体力", exc)

                cur_f = ctx.grab()
                if not dstep.ready_check(cur_f.image, ctx.ocr):
                    open_menu(ctx)
                    ensure_menu_page1(ctx)
                    if dstep.menu_shortcut:
                        click_menu_shortcut(ctx, dstep.menu_shortcut)
                    elif dstep.menu_entry:
                        click_menu_entry(ctx, dstep.menu_entry)
                    ctx.wait_for(
                        lambda f: True if dstep.ready_check(f.image, ctx.ocr) else None,
                        timeout_s=10.0,
                        poll_s=0.4,
                        desc=f"{dstep.name} 页面",
                    )

                if tid == "stamina":
                    if params.get("mode") == "custom":
                        node_target = resolve_stamina_target(params.get("target")).name
                        node_rounds = int(params.get("rounds", 0))
                        node_tier = int(params.get("stage_tier", -1))
                        eff_combat = (
                            replace(base_combat, stage_tier=node_tier)
                            if node_tier >= 0
                            else base_combat
                        )
                        if node_rounds > 0:
                            step_msg = run_stamina_queue(
                                ctx,
                                (StaminaPlanItem(node_target, node_rounds),),
                                combat_config=eff_combat,
                                default_target=node_target,
                            )
                        else:
                            step_msg = run_stamina_target(ctx, node_target, combat_config=eff_combat)
                    else:
                        step_msg = (
                            run_stamina_queue(ctx, global_queue, combat_config=base_combat, default_target=stamina_target)
                            if global_queue
                            else run_stamina_target(ctx, stamina_target, combat_config=base_combat)
                        )
                elif tid == "gift":
                    eff_gift = (
                        normalize_gift_config(params)
                        if params.get("mode") == "custom"
                        else normalize_gift_config(gift_config)
                    )
                    step_msg = run_gift(ctx, gift_config=eff_gift)
                else:
                    step_msg = dstep.runner(ctx)
                _safe_return_to_hud(ctx, max_esc=5)
                return step_msg

            if tid == "coffee":
                msg_c = _run_coffee_node(ctx, params, data_dir=data_dir)
                _safe_return_to_hud(ctx, max_esc=8)
                return msg_c

            if tid == "hilbert":
                msg_h = _run_hilbert_node(ctx, params, data_dir=data_dir)
                _safe_return_to_hud(ctx, max_esc=8)
                return msg_h

            if tid == "redvine":
                msg_r = _run_redvine_node(ctx, params, data_dir=data_dir)
                _safe_return_to_hud(ctx, max_esc=8)
                return msg_r

            raise RuntimeError(f"暂不支持编排执行任务类型：{tid}")

        try:
            try:
                msg = _execute_node_once()
            except BaseException as first_exc:
                if not (retry_failed_step and is_retryable_step_error(first_exc)):
                    raise
                log.warning(
                    "方案任务「%s」首次执行异常（%s），正在安全复位至主界面并自动重试 1 次...",
                    spec.name,
                    first_exc,
                )
                notify(it.uid, it.task_id, "running", "偶发异常，正在安全复位重试...")
                try:
                    _safe_return_to_hud(ctx, max_esc=6)
                    reset_state = detect_page(ctx.grab().image, ctx.ocr)
                except StopRequested:
                    raise
                except Exception as reset_exc:
                    log.warning("任务「%s」复位失败（%s），放弃自动重试", spec.name, reset_exc)
                    raise first_exc from None
                if reset_state.page not in ("hud", "menu"):
                    log.warning("任务「%s」复位后未回到主界面（%s），放弃自动重试", spec.name, reset_state.reason)
                    raise first_exc from None
                ctx.sleep(0.8)
                msg = _execute_node_once()
                log.info("方案任务「%s」自动复位重试成功！", spec.name)

            log.info("=== [%d/%d] 完成 %s：%s ===", idx, len(active_items), spec.name, msg)
            results.append(f"{it.task_id}: {msg}")
        except BaseException as exc:
            notify(it.uid, it.task_id, "failed", str(exc))
            if use_daily_progress and progress_path is not None:
                record_step_progress(it.task_id, "failed", progress_path, reset_hour=daily_reset_hour)
            if isinstance(exc, (TaskTimeoutError, RuntimeError)) and not isinstance(exc, StopRequested):
                stats = ctx.ocr.cache_stats() if hasattr(ctx.ocr, "cache_stats") else None
                snap = save_failure_snapshot(f"pipeline_{it.task_id}", exc, ctx.last_frame, ocr_stats=stats)
                if snap is not None:
                    log.warning("已保存脱敏诊断快照：%s", snap)
            raise

        notify(it.uid, it.task_id, "done", msg)
        _maybe_mark_weekly_done_after_node(
            it,
            msg,
            weekly_progress_path=eff_weekly_path,
            now=now,
            reset_hour=wk_reset_hour,
        )
        if use_daily_progress and progress_path is not None:
            record_step_progress(it.task_id, "done", progress_path, reset_hour=daily_reset_hour)
        if ledger_path is not None:
            record_ledger_entry(
                it.task_id,
                duration_s=ctx._clock() - step_t0,
                summary=msg,
                path=ledger_path,
            )

    summary_all = f"方案「{profile_name}」完成（共 {len(results)} 项）：" + " | ".join(results)
    if ledger_path is not None:
        record_ledger_entry(
            "daily" if use_daily_progress else "pipeline",
            duration_s=ctx._clock() - t0_all,
            summary=summary_all,
            path=ledger_path,
        )
    return summary_all


__all__ = [
    "ItemCallback",
    "MAX_ITEMS_PER_PROFILE",
    "MAX_PROFILES",
    "PIPELINE_CATALOG",
    "PIPELINE_CATEGORIES",
    "PIPELINE_SCHEMA_VERSION",
    "PIPELINE_SHARE_FORMAT",
    "PipelineItem",
    "PipelineProfile",
    "PipelineStore",
    "PipelineTaskSpec",
    "RUN_CONDITION_WEEKDAYS",
    "build_default_profiles",
    "export_pipeline_profile_share",
    "format_item_summary",
    "format_run_condition_badge",
    "get_pipeline_task",
    "import_pipeline_profile_share",
    "is_standard_daily_sequence",
    "list_pipeline_tasks",
    "load_pipeline_store",
    "new_item_uid",
    "new_profile_id",
    "normalize_item_params",
    "normalize_run_condition",
    "run_pipeline",
    "save_pipeline_store",
    "should_run_item",
]
