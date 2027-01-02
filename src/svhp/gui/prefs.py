"""图形启动器持久化配置、应用图标加载与日志/时长格式化辅助。"""

from __future__ import annotations

import ctypes
import html
import json
import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from PySide6.QtGui import QIcon

from svhp.config import DEFAULT_RADAR_FPS_TIER, LAUNCHER_PREFS_PATH, RADAR_FPS_TIERS, REPO_ROOT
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

TRANSITION_STYLES: tuple[tuple[str, str], ...] = (
    ("parallax", "视差景深滑移（推荐 · 320ms）"),
    ("sweep", "流光幕布切页（机能高光 · 340ms）"),
    ("none", "零动效瞬切（极速省资源）"),
)
_VALID_TRANSITION_STYLES = {k for k, _ in TRANSITION_STYLES}
DEFAULT_TRANSITION_STYLE = "parallax"

PERF_PROFILE_LABELS: tuple[tuple[str, str], ...] = (
    ("quality", "高质流畅"),
    ("balanced", "均衡默认"),
    ("low_spec", "低配极速"),
)
_VALID_PERF_PROFILES = {k for k, _ in PERF_PROFILE_LABELS} | {"custom"}


@dataclass(frozen=True)
class PerfConfig:
    """低配电脑无损性能优化配置（铁律：零功能删减，仅做渲染/线程/优先级/空闲回收优化）。"""

    profile: str = "balanced"  # "quality" | "balanced" | "low_spec" | "custom"
    disable_animations: bool = False
    disable_glass: bool = False
    pause_ui_repaint_while_running: bool = False
    overlay_throttle_ms: int = 120
    below_normal_priority: bool = False
    ocr_threads: int = 2
    poll_interval_scale: float = 1.0
    idle_unload_ocr_min: int = 0
    radar_fps_tier: str = DEFAULT_RADAR_FPS_TIER
    remote_view_low_bandwidth: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "disable_animations": bool(self.disable_animations),
            "disable_glass": bool(self.disable_glass),
            "pause_ui_repaint_while_running": bool(self.pause_ui_repaint_while_running),
            "overlay_throttle_ms": int(self.overlay_throttle_ms),
            "below_normal_priority": bool(self.below_normal_priority),
            "ocr_threads": int(self.ocr_threads),
            "poll_interval_scale": round(float(self.poll_interval_scale), 2),
            "idle_unload_ocr_min": int(self.idle_unload_ocr_min),
            "radar_fps_tier": str(self.radar_fps_tier),
            "remote_view_low_bandwidth": bool(self.remote_view_low_bandwidth),
        }


PERF_PRESETS: dict[str, PerfConfig] = {
    "quality": PerfConfig(
        profile="quality",
        disable_animations=False,
        disable_glass=False,
        pause_ui_repaint_while_running=False,
        overlay_throttle_ms=0,
        below_normal_priority=False,
        ocr_threads=2,
        poll_interval_scale=1.0,
        idle_unload_ocr_min=0,
        radar_fps_tier="smooth",
        remote_view_low_bandwidth=False,
    ),
    "balanced": PerfConfig(
        profile="balanced",
        disable_animations=False,
        disable_glass=False,
        pause_ui_repaint_while_running=False,
        overlay_throttle_ms=120,
        below_normal_priority=False,
        ocr_threads=2,
        poll_interval_scale=1.0,
        idle_unload_ocr_min=0,
        radar_fps_tier="balanced",
        remote_view_low_bandwidth=False,
    ),
    "low_spec": PerfConfig(
        profile="low_spec",
        disable_animations=True,
        disable_glass=True,
        pause_ui_repaint_while_running=True,
        overlay_throttle_ms=400,
        below_normal_priority=True,
        ocr_threads=1,
        poll_interval_scale=1.7,
        idle_unload_ocr_min=5,
        radar_fps_tier="ultra_power",
        remote_view_low_bandwidth=True,
    ),
}


def perf_preset(profile: str) -> PerfConfig:
    """返回指定预设档位的不可变 PerfConfig（未知名称回退 balanced）。"""
    key = str(profile or "").strip().lower()
    return PERF_PRESETS.get(key, PERF_PRESETS["balanced"])


def _perf_core_tuple(cfg: PerfConfig) -> tuple[object, ...]:
    return (
        cfg.disable_animations,
        cfg.disable_glass,
        cfg.pause_ui_repaint_while_running,
        cfg.overlay_throttle_ms,
        cfg.below_normal_priority,
        cfg.ocr_threads,
        round(cfg.poll_interval_scale, 2),
        cfg.idle_unload_ocr_min,
        cfg.radar_fps_tier,
        cfg.remote_view_low_bandwidth,
    )


def infer_perf_profile(cfg: PerfConfig) -> str:
    """若全部参数与某一内置档位一致则返回对应档位名，否则返回 custom。"""
    cur = _perf_core_tuple(cfg)
    for name, preset in PERF_PRESETS.items():
        if cur == _perf_core_tuple(preset):
            return name
    return "custom"


def normalize_perf_config(raw: object) -> PerfConfig:
    """规范化性能配置对象或 JSON 字典，100% 向下兼容旧版配置文件。"""
    if isinstance(raw, PerfConfig):
        data = raw.to_dict()
    elif isinstance(raw, dict):
        data = raw
    else:
        return PERF_PRESETS["balanced"]

    prof_raw = str(data.get("profile") or "balanced").strip().lower()
    base = PERF_PRESETS.get(prof_raw, PERF_PRESETS["balanced"])
    try:
        overlay_ms = max(0, min(1000, int(data.get("overlay_throttle_ms", base.overlay_throttle_ms))))
    except (TypeError, ValueError):
        overlay_ms = base.overlay_throttle_ms
    try:
        ocr_th = max(1, min(4, int(data.get("ocr_threads", base.ocr_threads))))
    except (TypeError, ValueError):
        ocr_th = base.ocr_threads
    try:
        poll_scale = round(max(1.0, min(2.5, float(data.get("poll_interval_scale", base.poll_interval_scale)))), 2)
    except (TypeError, ValueError):
        poll_scale = base.poll_interval_scale
    try:
        idle_min = max(0, min(60, int(data.get("idle_unload_ocr_min", base.idle_unload_ocr_min))))
    except (TypeError, ValueError):
        idle_min = base.idle_unload_ocr_min
    tier = str(data.get("radar_fps_tier") or base.radar_fps_tier).strip().lower()
    if tier not in RADAR_FPS_TIERS:
        tier = base.radar_fps_tier

    cfg = PerfConfig(
        profile=prof_raw if prof_raw in _VALID_PERF_PROFILES else "balanced",
        disable_animations=bool(data.get("disable_animations", base.disable_animations)),
        disable_glass=bool(data.get("disable_glass", base.disable_glass)),
        pause_ui_repaint_while_running=bool(
            data.get("pause_ui_repaint_while_running", base.pause_ui_repaint_while_running)
        ),
        overlay_throttle_ms=overlay_ms,
        below_normal_priority=bool(data.get("below_normal_priority", base.below_normal_priority)),
        ocr_threads=ocr_th,
        poll_interval_scale=poll_scale,
        idle_unload_ocr_min=idle_min,
        radar_fps_tier=tier,
        remote_view_low_bandwidth=bool(data.get("remote_view_low_bandwidth", base.remote_view_low_bandwidth)),
    )
    return replace(cfg, profile=infer_perf_profile(cfg))


def _query_total_ram_gb() -> float | None:
    """只读读取本机物理内存总容量（GB），失败或非 Windows 返回 None。"""
    if os.name != "nt":
        return None
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return round(float(st.ullTotalPhys) / (1024.0 ** 3), 1)
    except Exception:
        return None
    return None


def detect_low_spec_hardware(
    *,
    cpu_count: int | None = None,
    total_ram_gb: float | None = -1.0,
) -> tuple[bool, str]:
    """纯只读检测是否属于轻薄/老旧低配设备（逻辑核心 ≤ 4 或内存 ≤ 8 GB），仅作温和建议，绝不强改用户配置。"""
    cores = os.cpu_count() if cpu_count is None else int(cpu_count)
    ram = _query_total_ram_gb() if total_ram_gb == -1.0 else total_ram_gb
    reasons: list[str] = []
    if cores is not None and cores <= 4:
        reasons.append(f"{cores} 线程处理器")
    if ram is not None and ram <= 8.5:
        reasons.append(f"{ram:.0f} GB 物理内存")
    if not reasons:
        return False, ""
    return True, f"检测到当前设备为 {' / '.join(reasons)}，建议一键切换为「低配极速」档以降低与游戏争抢资源（零功能删减）。"


def normalize_transition_style(raw: object) -> str:
    """规范化页面切换动效风格：parallax / sweep / none。"""
    key = str(raw or "").strip().lower()
    return key if key in _VALID_TRANSITION_STYLES else DEFAULT_TRANSITION_STYLE


def normalize_window_dim(raw: object, *, min_val: int = 600, max_val: int = 7680) -> int:
    """规范化记忆窗口宽高：0 表示按屏幕自适应，否则夹紧在合理范围。"""
    try:
        val = int(raw or 0)
    except (TypeError, ValueError):
        return 0
    if val <= 0:
        return 0
    return max(min_val, min(max_val, val))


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
    theme_id: str = T.DEFAULT_THEME_ID
    transition_style: str = DEFAULT_TRANSITION_STYLE
    window_width: int = 0
    window_height: int = 0
    sidebar_collapsed: bool = False
    perf: PerfConfig = field(default_factory=PerfConfig)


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
        theme_id = T.normalize_theme_id(raw.get("theme_id"))
        transition_style = normalize_transition_style(raw.get("transition_style"))
        window_width = normalize_window_dim(raw.get("window_width"), min_val=800)
        window_height = normalize_window_dim(raw.get("window_height"), min_val=600)
        sidebar_collapsed = bool(raw.get("sidebar_collapsed", False))
        perf = normalize_perf_config(raw.get("perf"))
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
            theme_id=theme_id,
            transition_style=transition_style,
            window_width=window_width,
            window_height=window_height,
            sidebar_collapsed=sidebar_collapsed,
            perf=perf,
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
            "theme_id": T.normalize_theme_id(prefs.theme_id),
            "transition_style": normalize_transition_style(prefs.transition_style),
            "window_width": normalize_window_dim(prefs.window_width, min_val=800),
            "window_height": normalize_window_dim(prefs.window_height, min_val=600),
            "sidebar_collapsed": bool(prefs.sidebar_collapsed),
            "perf": normalize_perf_config(prefs.perf).to_dict(),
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
    """按语义为日志着色（跟随当前主题语义色板，保证深/浅主题均高对比清晰可读）。"""
    color = T.IVORY
    bold = False
    if level >= logging.ERROR or any(k in line for k in ("失败", "已停止", "受阻", "超时")):
        color = T.LOG_ERROR
        bold = True
    elif level >= logging.WARNING or "警告" in line:
        color = T.LOG_WARN
    elif "===" in line or "---" in line:
        color = T.LOG_SECTION
        bold = True
    elif "[实机]" in line:
        color = T.LOG_LIVE
    elif "[演练]" in line:
        color = T.LOG_DRY
    esc = html.escape(line)
    has_ts = len(esc) > 9 and esc[2] == ":" and esc[5] == ":"
    text = esc[9:] if has_ts else esc
    style = f"color:{color};font-weight:bold" if bold else f"color:{color}"
    body = f'<span style="{style}">{text}</span>'
    if has_ts:
        return f'<span style="color:{T.MIST}">{esc[:8]}</span>&nbsp;&nbsp;{body}'
    return body
