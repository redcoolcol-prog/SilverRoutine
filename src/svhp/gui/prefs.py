"""图形启动器持久化配置、应用图标加载与日志/时长格式化辅助。"""

from __future__ import annotations

import ctypes
import html
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from PySide6.QtGui import QIcon

from svhp.config import LAUNCHER_PREFS_PATH, REPO_ROOT
from svhp.gui import theme as T
from svhp.tasks.gift_data import GiftConfig, normalize_gift_config
from svhp.tasks.stamina_data import (
    DEFAULT_DAILY_RESET_HOUR,
    DEFAULT_STAMINA_TARGET,
    CombatConfig,
    StaminaPlanItem,
    StaminaPreset,
    default_weekly_preset_map,
    normalize_combat_config,
    normalize_daily_reset_hour,
    normalize_stamina_presets,
    normalize_stamina_queue,
    normalize_weekly_preset_map,
    resolve_stamina_target,
)
from svhp.updater import normalize_mirror_template, normalize_version_tag

APP_USER_MODEL_ID = "SilverRoutine.App.1"
_APP_ICON_REL = Path("assets") / "icon" / "silver_routine.ico"

POST_RUN_ACTIONS: tuple[tuple[str, str], ...] = (
    ("none", "完成后保持运行"),
    ("close_game", "关闭游戏"),
    ("close_game_and_app", "关闭游戏并退出软件"),
    ("turn_off_display", "关闭游戏并熄屏"),
    ("sleep_pc", "关闭游戏并休眠电脑"),
)
_VALID_POST_RUN_ACTIONS = {k for k, _ in POST_RUN_ACTIONS}
DEFAULT_STAMINA_WARN_THRESHOLD = 210

LOG_OVERLAY_MODES: tuple[tuple[str, str], ...] = (
    ("inside", "方案一：游戏内透明悬浮窗（推荐 · 防截屏不挡识图）"),
    ("outside", "方案二：窗口外沿贴边迷你条（零覆盖 · 全屏自动切入内角）"),
    ("off", "关闭悬浮日志"),
)
_VALID_LOG_OVERLAY_MODES = {k for k, _ in LOG_OVERLAY_MODES}
DEFAULT_LOG_OVERLAY_MODE = "inside"

CAPTURE_MODES: tuple[tuple[str, str], ...] = (
    ("auto", "自动（WGC 后台优先，闪退自动降级 mss）"),
    ("mss", "兼容模式（mss 前台捕获 · 防闪退）"),
)
_VALID_CAPTURE_MODES = {k for k, _ in CAPTURE_MODES}
DEFAULT_CAPTURE_MODE = "auto"


def normalize_capture_mode(raw: object) -> str:
    """规范化画面捕获模式：auto / mss。"""
    key = str(raw or "").strip().lower()
    return key if key in _VALID_CAPTURE_MODES else DEFAULT_CAPTURE_MODE


def normalize_log_overlay_mode(raw: object) -> str:
    """规范化运行期悬浮日志显示模式：inside / outside / off。"""
    key = str(raw or "").strip().lower()
    return key if key in _VALID_LOG_OVERLAY_MODES else DEFAULT_LOG_OVERLAY_MODE


def normalize_post_run_action(raw: object, *, legacy_close_game: bool = False) -> str:
    """规范化收尾动作编码；旧版配置无该字段时按 close_game_after 自动迁移。"""
    key = str(raw or "").strip()
    if key in _VALID_POST_RUN_ACTIONS:
        return key
    return "close_game" if legacy_close_game else "none"


def post_run_action_label(action: str) -> str:
    for key, label in POST_RUN_ACTIONS:
        if key == action:
            return label
    return "完成后保持运行"


def normalize_stamina_warn_threshold(raw: object) -> int:
    """规范化精力溢出提醒阈值：0 表示关闭，否则夹紧在 120..240。"""
    if raw is None:
        return DEFAULT_STAMINA_WARN_THRESHOLD
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_STAMINA_WARN_THRESHOLD
    if val <= 0:
        return 0
    return max(120, min(240, val))


def resolve_app_icon_path() -> Path | None:
    """定位应用图标 .ico：兼容 PyInstaller 冻结目录（sys._MEIPASS）与源码仓库根目录。"""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / _APP_ICON_REL)
    candidates.append(REPO_ROOT / _APP_ICON_REL)
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def load_app_icon(path: Path | None = None) -> QIcon:
    """加载应用图标；缺失或读取异常时静默回退空 QIcon，绝不崩溃。"""
    icon_path = path if path is not None else resolve_app_icon_path()
    if icon_path is None:
        return QIcon()
    try:
        if not icon_path.is_file():
            return QIcon()
        return QIcon(str(icon_path))
    except Exception:
        return QIcon()


def set_windows_app_user_model_id(app_id: str = APP_USER_MODEL_ID) -> bool:
    """在 Windows 下声明进程 AppUserModelID，确保任务栏显示原创罗盘图标。"""
    if sys.platform != "win32":
        return False
    try:
        shell32 = getattr(ctypes, "windll", None)
        if shell32 is None:
            return False
        return int(shell32.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)) == 0
    except Exception:
        return False


@dataclass(frozen=True)
class LauncherPrefs:
    selected_steps: list[str]
    launcher_path: str = ""
    close_game_after: bool = False
    stamina_target: str = DEFAULT_STAMINA_TARGET
    combat: CombatConfig = field(default_factory=CombatConfig)
    gift: GiftConfig = field(default_factory=GiftConfig)
    stamina_schedule_enabled: bool = False
    stamina_queue: tuple[StaminaPlanItem, ...] = ()
    stamina_presets: tuple[StaminaPreset, ...] = ()
    active_stamina_preset: str = ""
    weekly_schedule_enabled: bool = False
    weekly_preset_map: dict[str, str] = field(default_factory=default_weekly_preset_map)
    daily_reset_hour: int = DEFAULT_DAILY_RESET_HOUR
    liquid_glass: bool = False
    skip_disclaimer: bool = False
    simplified_combat_checked: bool = False
    ignored_update_version: str = ""
    update_mirror_url: str = ""
    notify_on_finish: bool = True
    retry_failed_step: bool = True
    post_run_action: str = "none"
    minimize_to_tray: bool = False
    stamina_warn_threshold: int = DEFAULT_STAMINA_WARN_THRESHOLD
    log_overlay_mode: str = DEFAULT_LOG_OVERLAY_MODE
    capture_mode: str = DEFAULT_CAPTURE_MODE
    high_performance_mode: bool = False


def load_launcher_prefs(valid_ids: Sequence[str], path: Path = LAUNCHER_PREFS_PATH) -> LauncherPrefs:
    """读取上次保存的启动器偏好（宽容忽略旧 JSON 中已迁移的雷达字段）。"""
    valid = list(valid_ids)
    default = LauncherPrefs(selected_steps=valid)
    try:
        if not path.exists():
            return default
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return default
        saved = raw.get("selected_steps")
        if isinstance(saved, list):
            saved_set = {str(x) for x in saved}
            restored = [sid for sid in valid if sid in saved_set]
            steps = restored if restored else valid
        else:
            steps = valid
        launcher_path = str(raw.get("launcher_path") or "").strip()
        close_after_raw = bool(raw.get("close_game_after", False))
        post_run_action = normalize_post_run_action(raw.get("post_run_action"), legacy_close_game=close_after_raw)
        close_after = post_run_action != "none"
        stamina_target = resolve_stamina_target(raw.get("stamina_target")).name
        combat = normalize_combat_config(raw.get("combat"))
        gift = normalize_gift_config(raw.get("gift"))
        schedule_enabled = bool(raw.get("stamina_schedule_enabled", False))
        stamina_queue = normalize_stamina_queue(raw.get("stamina_queue"))
        stamina_presets = normalize_stamina_presets(raw.get("stamina_presets"))
        preset_names = {p.name for p in stamina_presets}
        active_raw = str(raw.get("active_stamina_preset") or "").strip()
        active_stamina_preset = active_raw if active_raw in preset_names else ""
        weekly_schedule_enabled = bool(raw.get("weekly_schedule_enabled", False))
        weekly_preset_map = normalize_weekly_preset_map(raw.get("weekly_preset_map"))
        daily_reset_hour = normalize_daily_reset_hour(raw.get("daily_reset_hour", DEFAULT_DAILY_RESET_HOUR))
        liquid_glass = bool(raw.get("liquid_glass", False))
        skip_disclaimer = bool(raw.get("skip_disclaimer", False))
        simplified_combat_checked = bool(raw.get("simplified_combat_checked", False))
        ignored_update_version = normalize_version_tag(str(raw.get("ignored_update_version") or ""))
        update_mirror_url = normalize_mirror_template(str(raw.get("update_mirror_url") or ""))
        notify_on_finish = bool(raw.get("notify_on_finish", True))
        retry_failed_step = bool(raw.get("retry_failed_step", True))
        minimize_to_tray = bool(raw.get("minimize_to_tray", False))
        stamina_warn_threshold = normalize_stamina_warn_threshold(raw.get("stamina_warn_threshold"))
        log_overlay_mode = normalize_log_overlay_mode(raw.get("log_overlay_mode"))
        capture_mode = normalize_capture_mode(raw.get("capture_mode"))
        high_performance_mode = bool(raw.get("high_performance_mode", False))
        return LauncherPrefs(
            selected_steps=steps,
            launcher_path=launcher_path,
            close_game_after=close_after,
            stamina_target=stamina_target,
            combat=combat,
            gift=gift,
            stamina_schedule_enabled=schedule_enabled,
            stamina_queue=stamina_queue,
            stamina_presets=stamina_presets,
            active_stamina_preset=active_stamina_preset,
            weekly_schedule_enabled=weekly_schedule_enabled,
            weekly_preset_map=weekly_preset_map,
            daily_reset_hour=daily_reset_hour,
            liquid_glass=liquid_glass,
            skip_disclaimer=skip_disclaimer,
            simplified_combat_checked=simplified_combat_checked,
            ignored_update_version=ignored_update_version,
            update_mirror_url=update_mirror_url,
            notify_on_finish=notify_on_finish,
            retry_failed_step=retry_failed_step,
            post_run_action=post_run_action,
            minimize_to_tray=minimize_to_tray,
            stamina_warn_threshold=stamina_warn_threshold,
            log_overlay_mode=log_overlay_mode,
            capture_mode=capture_mode,
            high_performance_mode=high_performance_mode,
        )
    except Exception:
        return default


def save_launcher_prefs(prefs: LauncherPrefs, path: Path = LAUNCHER_PREFS_PATH) -> None:
    """持久化启动器偏好设置至 data/launcher_prefs.json。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        action = normalize_post_run_action(
            prefs.post_run_action if prefs.post_run_action != "none" else ("close_game" if prefs.close_game_after else "none"),
            legacy_close_game=bool(prefs.close_game_after),
        )
        norm_presets = normalize_stamina_presets(prefs.stamina_presets)
        preset_names = {p.name for p in norm_presets}
        active_preset = str(prefs.active_stamina_preset or "").strip()
        if active_preset not in preset_names:
            active_preset = ""
        payload = {
            "selected_steps": list(prefs.selected_steps),
            "launcher_path": str(prefs.launcher_path or "").strip(),
            "close_game_after": action != "none",
            "post_run_action": action,
            "stamina_target": resolve_stamina_target(prefs.stamina_target).name,
            "combat": normalize_combat_config(prefs.combat).to_dict(),
            "gift": normalize_gift_config(prefs.gift).to_dict(),
            "stamina_schedule_enabled": bool(prefs.stamina_schedule_enabled),
            "stamina_queue": [item.to_dict() for item in normalize_stamina_queue(prefs.stamina_queue)],
            "stamina_presets": [p.to_dict() for p in norm_presets],
            "active_stamina_preset": active_preset,
            "weekly_schedule_enabled": bool(prefs.weekly_schedule_enabled),
            "weekly_preset_map": normalize_weekly_preset_map(prefs.weekly_preset_map),
            "daily_reset_hour": normalize_daily_reset_hour(prefs.daily_reset_hour),
            "liquid_glass": bool(prefs.liquid_glass),
            "skip_disclaimer": bool(prefs.skip_disclaimer),
            "simplified_combat_checked": bool(prefs.simplified_combat_checked),
            "ignored_update_version": normalize_version_tag(prefs.ignored_update_version),
            "update_mirror_url": normalize_mirror_template(prefs.update_mirror_url),
            "notify_on_finish": bool(prefs.notify_on_finish),
            "retry_failed_step": bool(prefs.retry_failed_step),
            "minimize_to_tray": bool(prefs.minimize_to_tray),
            "stamina_warn_threshold": normalize_stamina_warn_threshold(prefs.stamina_warn_threshold),
            "log_overlay_mode": normalize_log_overlay_mode(prefs.log_overlay_mode),
            "capture_mode": normalize_capture_mode(prefs.capture_mode),
            "high_performance_mode": bool(prefs.high_performance_mode),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        logging.getLogger("svhp").warning("保存启动器配置失败（已忽略）：%s", exc)


def load_selected_steps(valid_ids: Sequence[str], path: Path = LAUNCHER_PREFS_PATH) -> list[str]:
    return load_launcher_prefs(valid_ids, path).selected_steps


def save_selected_steps(step_ids: Sequence[str], path: Path = LAUNCHER_PREFS_PATH) -> None:
    cur = load_launcher_prefs(step_ids, path)
    save_launcher_prefs(replace(cur, selected_steps=list(step_ids)), path)


def format_elapsed_duration(seconds: float) -> str:
    """将耗时秒数格式化为紧凑中文文案（如「42 秒」「3 分 12 秒」）。"""
    sec = max(0, int(round(float(seconds))))
    mins, rem = divmod(sec, 60)
    if mins <= 0:
        return f"{rem} 秒"
    if rem == 0:
        return f"{mins} 分钟"
    return f"{mins} 分 {rem} 秒"


def validate_launch_options(selected_steps: Sequence[str]) -> str | None:
    """校验启动参数；返回错误提示文案，合法则返回 None。"""
    if not selected_steps:
        return "请至少勾选 1 项日常行程。"
    return None


def log_to_html(line: str, level: int = logging.INFO) -> str:
    """按语义为日志着色：急停/失败绯红、警告琥珀、分节鎏金加粗、点击动作暖橙。"""
    color = T.IVORY
    bold = False
    if level >= logging.ERROR or any(k in line for k in ("失败", "已停止", "受阻", "超时")):
        color = "#F06A5A"
        bold = True
    elif level >= logging.WARNING or "警告" in line:
        color = "#F0B35A"
    elif "===" in line or "---" in line:
        color = "#F4D47A"
        bold = True
    elif "[实机]" in line:
        color = "#F09B86"
    elif "[演练]" in line:
        color = "#8AB4FF"
    esc = html.escape(line)
    has_ts = len(esc) > 9 and esc[2] == ":" and esc[5] == ":"
    text = esc[9:] if has_ts else esc
    style = f"color:{color};font-weight:bold" if bold else f"color:{color}"
    body = f'<span style="{style}">{text}</span>'
    if has_ts:
        return f'<span style="color:{T.MIST}">{esc[:8]}</span>&nbsp;&nbsp;{body}'
    return body
