"""SVHP 主窗口：侧栏导航（今日行程 / 任务编排 / 城中玩法 / 行动卷宗 / 设置 / 侦探守则）+ 一键自动启游清日常 + 自由任务编排。"""

from __future__ import annotations

import html
import logging
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEasingCurve, QEvent, QObject, Qt, QTimer, QUrl, QVariantAnimation, Signal
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QScrollArea,
    QSizeGrip,
    QSpinBox,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from svhp import __version__
from svhp.activities.base import ActivityHost
from svhp.backup import export_data_backup, inspect_data_backup, restore_data_backup
from svhp.capture import (
    CaptureError,
    consume_wgc_crash_sentinel,
    is_wgc_auto_disabled,
    open_window_source,
    reset_wgc_crash_guard,
)
from svhp.config import (
    APP_ROOT,
    DAILY_LEDGER_PATH,
    DAILY_PROGRESS_PATH,
    DATA_DIR,
    DIAGNOSTICS_DIR,
    ERROR_CODES_DOC_URL,
    GITHUB_RELEASES_URL,
    GITHUB_REPO_URL,
    LAUNCHER_PREFS_PATH,
    NOTIFIER_CONFIG_PATH,
    OFFLINE_MAP_GITHUB_URL,
    PIPELINES_PATH,
    RADAR_FPS_TIERS,
    REPO_ROOT,
    SCHEDULES_PATH,
    WEEKLY_PROGRESS_PATH,
    is_high_performance_mode,
    set_performance_mode,
)
from svhp.updater import (
    UpdateCheckResult,
    check_for_updates,
    cleanup_old_update_artifacts,
    consume_last_update_error,
    detect_install_mode,
    format_version_tag,
    is_strongly_recommended_update,
    normalize_mirror_template,
    normalize_version_tag,
)
from svhp.diagnostics import (
    EnvCheckItem,
    SessionLogWriter,
    build_issue_diagnostic_summary,
    export_diagnostic_bundle,
    run_environment_check,
    save_failure_snapshot,
)
from svhp.engine import BotContext, StopRequested, TaskTimeoutError, process_priority_guard
from svhp.vision import apply_perf_to_ocr, release_default_ocr_pool, unload_default_ocr
from svhp.errors import extract_error_code, format_error_message
from svhp.gui import theme as T
from svhp.gui.activities_page import ActivitiesPage
from svhp.gui.dialogs import (
    _DISCLAIMER_ITEMS,
    DisclaimerDialog,
    PromptTextDialog,
    StyledMessageDialog,
    UpdateDownloadDialog,
    WeeklyScheduleDialog,
    build_environment_check_dialog,
    show_choice,
    show_confirm,
    show_info,
    show_warning,
)
from svhp.gui.log_overlay import FloatingLogOverlay
from svhp.gui.notifier_dialog import NotifierConfigDialog, trigger_quick_test_push
from svhp.gui.pipeline_widget import PipelinePanel
from svhp.gui.power import PostActionCountdownDialog, suspend_computer, turn_off_display
from svhp.gui.remote_view_dialog import RemoteViewDialog
from svhp.gui.schedule_dialog import ScheduleTaskDialog
from svhp.gui.prefs import (
    APP_USER_MODEL_ID,
    CAPTURE_MODES,
    DEFAULT_CAPTURE_MODE,
    DEFAULT_STAMINA_WARN_THRESHOLD,
    DEFAULT_TRANSITION_STYLE,
    LOG_OVERLAY_MODES,
    PERF_PRESETS,
    PERF_PROFILE_LABELS,
    POST_RUN_ACTIONS,
    TRANSITION_STYLES,
    LauncherPrefs,
    PerfConfig,
    detect_low_spec_hardware,
    format_elapsed_duration,
    infer_perf_profile,
    load_app_icon,
    load_launcher_prefs,
    load_selected_steps,
    log_to_html,
    normalize_capture_mode,
    normalize_log_overlay_mode,
    normalize_perf_config,
    normalize_post_run_action,
    normalize_stamina_warn_threshold,
    normalize_transition_style,
    normalize_window_dim,
    perf_preset,
    post_run_action_label,
    resolve_app_icon_path,
    save_launcher_prefs,
    save_selected_steps,
    set_windows_app_user_model_id,
    validate_launch_options,
)
from svhp.gui.theme import font
from svhp.gui.widgets import (
    AnimatedStackedWidget,
    Backdrop,
    DiamondCheck,
    Emblem,
    GoldButton,
    NavButton,
    OrnateCard,
    SectionHeader,
    SegmentedTabBar,
    Sidebar,
    SlideOverDrawer,
    StatusTile,
    StepCard,
    ThemePreviewCard,
    TitleBar,
    WeeklyBarChart,
    global_transition_style,
    install_no_wheel_guard,
    set_global_transition_style,
)
from svhp.input import Win32Input, is_stop_hotkey_pressed
from svhp.launcher import detect_launcher_path, ensure_game_running, launcher_from_exe_path, resolve_launcher_path
from svhp.pipeline import (
    PipelineItem,
    get_pipeline_task,
    is_standard_daily_sequence,
    run_pipeline,
)
from svhp.ledger import (
    build_7day_series,
    estimate_stamina_recovery,
    format_countdown_hm,
    format_full_clock,
    load_ledger_entries,
    summarize_ledger,
)
from svhp.notifier import (
    NotifierConfig,
    OrderedNotifyDispatcher,
    StaminaNotifyDeduper,
    build_run_report_message,
    build_run_started_message,
    build_stamina_warn_message,
    build_step_done_message,
    build_world_ready_message,
    load_notifier_config,
    send_notification,
    send_notification_async,
    should_dispatch,
)
from svhp.progress import (
    WEEKLY_TASK_SPECS,
    last_interrupted_step,
    load_daily_progress,
    load_weekly_progress,
    logical_date_str,
    mark_weekly_task_done,
    reset_daily_progress,
    reset_weekly_progress,
)
from svhp.remote_view import RemoteViewServer, RemoteViewSnapshot
from svhp.scheduler import (
    CLI_HELP_SUMMARY,
    EXIT_ALREADY_RUNNING,
    EXIT_BAD_ARGS,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USER_STOP,
    LaunchOptions,
    SingleInstanceGuard,
    load_schedule_store,
    parse_gui_launch_args,
)
from svhp.tasks.daily import DAILY_STEPS, run_daily_steps
from svhp.tasks.gift_data import (
    BUY_PRIORITIES,
    DAILY_PERSON_LIMIT,
    MAX_COIN_VALUE,
    MAX_GIFT_PEOPLE,
    GiftConfig,
    format_gift_config_summary,
    normalize_gift_config,
    parse_name_list,
)
from svhp.tasks.stamina import (
    CLAIM_MODES,
    COMBAT_MODES,
    DAILY_RESET_HOUR_OPTIONS,
    DEFAULT_DAILY_RESET_HOUR,
    DEFAULT_STAMINA_QUEUE,
    DEFAULT_STAMINA_TARGET,
    MAX_ROUNDS_SAFE,
    STAGE_TIERS,
    STAMINA_CATEGORIES,
    STAMINA_TARGETS,
    WEEKDAY_LABELS_ZH,
    CombatConfig,
    StaminaPlanItem,
    StaminaPreset,
    active_stamina_override_counts,
    apply_stamina_target_overrides,
    cleanup_weekly_preset_map_on_delete,
    combat_mode_label,
    format_stamina_queue,
    list_stamina_categories,
    normalize_combat_config,
    normalize_daily_reset_hour,
    normalize_stamina_presets,
    normalize_stamina_queue,
    normalize_weekly_preset_map,
    resolve_stamina_target,
    resolve_weekly_stamina_queue,
    stage_tier_label,
    stamina_targets_by_category,
)
from svhp.window import (
    bring_to_foreground,
    close_window_gracefully,
    diagnose_window_geometry,
    enable_dpi_awareness,
    fast_window_geometry,
    find_game_windows,
    get_foreground_window,
    is_admin,
    resize_window_to_16_9,
)

STEP_COPY: dict[str, str] = {
    "stamina": "历练清体力 · 5大分类副本自动战斗与领奖",
    "todo": "城中漫游 · 任务奖励与活跃度礼盒",
    "estate": "城市地产 · 收益领取、协助一键续派与沙龙巡检",
    "battle_pass": "侦探行令 · 纪事领经验与升级补领",
    "gift": "每日送礼 · 同谋赠礼（优先喜欢与专属，仅用背包礼物）",
}
_WEEKDAYS = "一二三四五六日"
_RULES = (
    ("快速上手 · 出发前检查", (
        "由于游戏启动器与客户端均需管理员权限运行，本程序已开启自动提权；首次运行未签名的开源版 EXE 若弹出 Windows SmartScreen 提示，点击「更多信息 → 仍要运行」即可放行。",
        "游戏客户端建议保持 16:9 分辨率（推荐 1920×1080 窗口化或无边框），自动运行期间请勿手动最小化窗口。",
        "软件会自动探测《白银之城》官方启动器；若未自动识别，请前往左侧「设置」页点击「自动探查」或「手动选择」。",
        "在「今日行程」勾选想执行的项目（可自定义历练目标或排班配额），点击「开始日常」即可出发；任意时刻按 F8 秒停。",
        "如需使用「城中玩法 → 地图雷达探索」，请自行准备本地离线地图目录并在雷达面板绑定（第三方社区地图项目与本软件无任何合作、隶属或授权关系，本软件不内置或分发任何地图素材）。",
    )),
    ("安全红线 · 开源免责声明", (
        "开源免费、严禁倒卖：本软件为免费开源学习项目，从未授权任何收费售卖或有偿代挂；若你付费购得请立即维权退款。",
        "纯视觉模拟原则：仅读取屏幕画面并执行类人标准键鼠操作，不读写内存、不注入进程、不修改封包、不绕过反作弊。",
        "资金与账号保护：遇账号登录或验证码界面自动停下绝不代填；硬拦截「购买 / 充值 / 解锁 / 晶体 / 稳定剂」及买票 + 号。",
        "风险自担与隐私：官方公平运营协议禁止第三方自动化，使用本软件产生的账号风险需自行承担；异常诊断快照已默认自动遮挡左下角 UID，分享前仍建议复核隐私。",
    )),
)

_PAGE_ITINERARY = 0
_PAGE_PIPELINE = 1
_PAGE_ACTIVITIES = 2
_PAGE_DOSSIER = 3
_PAGE_SETTINGS = 4
_PAGE_CODEX = 5


class _Bridge(QObject):
    log_line = Signal(str, int)
    step_state = Signal(str, str, str)
    pipeline_item_state = Signal(str, str, str, str)  # (uid, task_id, state, detail)
    world_ready = Signal(str)
    finished = Signal(bool, str)
    auto_activity_done = Signal(bool, str, object)  # (ok, msg, on_done_callback)
    simplified_checked = Signal()
    update_checked = Signal(object, bool)  # (UpdateCheckResult, manual)


class _QtLogHandler(logging.Handler):
    def __init__(self, bridge: _Bridge) -> None:
        super().__init__()
        self._bridge = bridge
        self.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._bridge.log_line.emit(self.format(record), record.levelno)
        except Exception:
            pass


MIN_WINDOW_WIDTH = 1060
MIN_WINDOW_HEIGHT = 720
SIDEBAR_EXPANDED_W = 212
SIDEBAR_COLLAPSED_W = 68

_THEME_TOKEN_NAMES: tuple[str, ...] = (
    "GOLD_HI",
    "GOLD",
    "GOLD_LO",
    "IVORY",
    "MIST",
    "SILVER",
    "SILVER_LO",
    "JADE",
    "AMBER",
    "CRIMSON",
    "AZURE",
    "ROYAL",
    "NAVY",
    "NIGHT",
    "INK",
)


def compute_initial_window_size(
    avail_w: int,
    avail_h: int,
    *,
    saved_w: int = 0,
    saved_h: int = 0,
) -> tuple[int, int]:
    """按屏幕可用工作区自适应计算初始窗口尺寸，或对已记忆尺寸做防越界夹紧。"""
    aw = max(640, int(avail_w or 1920))
    ah = max(480, int(avail_h or 1040))
    min_w = min(MIN_WINDOW_WIDTH, aw)
    min_h = min(MIN_WINDOW_HEIGHT, ah)
    max_w = max(min_w, int(round(aw * 0.96)))
    max_h = max(min_h, int(round(ah * 0.96)))

    if int(saved_w or 0) > 0 and int(saved_h or 0) > 0:
        w = max(min_w, min(max_w, int(saved_w)))
        h = max(min_h, min(max_h, int(saved_h)))
        return w, h

    # 首次启动无已保存尺寸：2K/4K 宽屏 1360×900，常规 1080p 1260×840，小屏夹紧在 92% 内
    target_w, target_h = (1360, 900) if aw >= 1600 else (1260, 840)
    cap_w = max(min_w, int(round(aw * 0.92)))
    cap_h = max(min_h, int(round(ah * 0.92)))
    return max(min_w, min(cap_w, target_w)), max(min_h, min(cap_h, target_h))


def _match_theme_token(color: str) -> str:
    low = str(color or "").strip().lower()
    for name in _THEME_TOKEN_NAMES:
        if str(getattr(T, name, "")).lower() == low:
            return name
    return ""


def _label(text: str, kind: str, size: float, color: str, *, bold: bool = False, align=Qt.AlignmentFlag.AlignLeft) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color:{color}; background: transparent;")
    lbl.setAlignment(align)
    tok = _match_theme_token(color)
    if tok:
        lbl.setProperty("_svhp_color_token", tok)
    return lbl


class LauncherWindow(QMainWindow):
    def __init__(
        self,
        *,
        prefs_path: Path | None = None,
        progress_path: Path | None = None,
        ledger_path: Path | None = None,
        logs_dir: Path | None = None,
        pipelines_path: Path | None = None,
        instance_guard: SingleInstanceGuard | None = None,
        suppress_startup_stamina_notify: bool = False,
    ) -> None:
        super().__init__()
        enable_dpi_awareness()
        self._instance_guard = instance_guard
        self._suppress_startup_stamina_notify = bool(suppress_startup_stamina_notify)
        install_no_wheel_guard()
        self._prefs_path = Path(prefs_path) if prefs_path is not None else LAUNCHER_PREFS_PATH
        self._progress_path = Path(progress_path) if progress_path is not None else DAILY_PROGRESS_PATH
        self._weekly_progress_path = (
            WEEKLY_PROGRESS_PATH if prefs_path is None else (self._prefs_path.parent / "weekly_progress.json")
        )
        self._ledger_path = Path(ledger_path) if ledger_path is not None else DAILY_LEDGER_PATH
        self._logs_dir = Path(logs_dir) if logs_dir is not None else (self._prefs_path.parent / "logs")
        self._pipelines_path = (
            Path(pipelines_path)
            if pipelines_path is not None
            else (PIPELINES_PATH if prefs_path is None else (self._prefs_path.parent / "pipelines.json"))
        )
        self._notifier_path = (
            NOTIFIER_CONFIG_PATH if prefs_path is None else (self._prefs_path.parent / "notifier.json")
        )
        self._schedules_path = (
            SCHEDULES_PATH if prefs_path is None else (self._prefs_path.parent / "schedules.json")
        )
        self._notifier_config: NotifierConfig = load_notifier_config(self._notifier_path)
        self._notifier_transport = None
        self._progress_notifier = OrderedNotifyDispatcher()
        self._stamina_notify_deduper = StaminaNotifyDeduper()
        self._active_run_label: str = "日常"
        self._active_run_is_trial: bool = False
        self._active_run_skip_notify: bool = False
        self._active_bot_ctx: BotContext | None = None
        self._rv_lock = threading.Lock()
        self._rv_state: dict[str, object] = {
            "running": False,
            "status_text": "就绪",
            "task_label": "今日行程",
            "started_at": None,
            "steps": [],
            "stamina_now": "待记录",
            "stamina_full": "尚无记录",
            "last_result": "",
            "last_error_code": "",
            "logs": deque(maxlen=30),
        }
        self._remote_view_server = RemoteViewServer(
            snapshot_provider=self._build_remote_view_snapshot,
            frame_provider=self._grab_remote_view_frame,
        )
        self._stamina_override_path = self._prefs_path.parent / "stamina_targets.json"
        apply_stamina_target_overrides(self._stamina_override_path)
        self._session_log = SessionLogWriter(self._logs_dir, mirror_latest=True)
        self._env_check_dlg: QDialog | None = None
        self._current_step_id: str = ""
        self._loading_prefs = True
        prefs = load_launcher_prefs([s.id for s in DAILY_STEPS], self._prefs_path)
        self._launcher_path: str = prefs.launcher_path
        self._initial_selected = set(prefs.selected_steps)
        self._initial_post_action = normalize_post_run_action(
            prefs.post_run_action,
            legacy_close_game=prefs.close_game_after,
        )
        self._initial_close_after = self._initial_post_action != "none"
        self._initial_stamina_target = prefs.stamina_target
        self._initial_combat = prefs.combat
        self._initial_gift = normalize_gift_config(prefs.gift)
        self._initial_schedule_enabled = prefs.stamina_schedule_enabled
        self._initial_stamina_queue = prefs.stamina_queue or DEFAULT_STAMINA_QUEUE
        self._manual_stamina_queue: tuple[StaminaPlanItem, ...] = self._initial_stamina_queue
        self._stamina_presets: list[StaminaPreset] = list(prefs.stamina_presets)
        self._active_stamina_preset: str = prefs.active_stamina_preset
        self._initial_weekly_enabled: bool = bool(prefs.weekly_schedule_enabled)
        self._weekly_preset_map: dict[str, str] = normalize_weekly_preset_map(prefs.weekly_preset_map)
        self._initial_daily_reset_hour: int = normalize_daily_reset_hour(prefs.daily_reset_hour)
        self._weekly_manual_override: bool = False
        self._last_logical_day: str = logical_date_str(reset_hour=self._initial_daily_reset_hour)
        self._quick_notify_testing: bool = False
        self._initial_liquid_glass = bool(prefs.liquid_glass)
        self._skip_disclaimer = bool(prefs.skip_disclaimer)
        self._simplified_combat_checked = bool(prefs.simplified_combat_checked)
        self._ignored_update_version = normalize_version_tag(prefs.ignored_update_version)
        self._initial_notify_on_finish = bool(prefs.notify_on_finish)
        self._initial_retry_failed_step = bool(prefs.retry_failed_step)
        self._initial_minimize_to_tray = bool(prefs.minimize_to_tray)
        self._initial_stamina_warn_threshold = normalize_stamina_warn_threshold(prefs.stamina_warn_threshold)
        self._initial_log_overlay_mode = normalize_log_overlay_mode(prefs.log_overlay_mode)
        self._initial_capture_mode = normalize_capture_mode(prefs.capture_mode)
        self._theme_id = T.normalize_theme_id(prefs.theme_id)
        self._transition_style = normalize_transition_style(prefs.transition_style)
        self._saved_window_w = normalize_window_dim(prefs.window_width, min_val=800)
        self._saved_window_h = normalize_window_dim(prefs.window_height, min_val=600)
        self._sidebar_collapsed = bool(prefs.sidebar_collapsed)
        self._perf_config: PerfConfig = normalize_perf_config(prefs.perf)
        if self._perf_config.disable_glass:
            self._initial_liquid_glass = False
        if self._perf_config.disable_animations:
            self._transition_style = "none"
        self._wgc_crash_recovered = consume_wgc_crash_sentinel(self._prefs_path.parent)
        self._initial_high_performance_mode = (
            bool(prefs.high_performance_mode) and self._perf_config.profile != "low_spec"
        )
        if not is_high_performance_mode() or self._initial_high_performance_mode:
            set_performance_mode(self._initial_high_performance_mode)
        self._initial_update_mirror_url = normalize_mirror_template(prefs.update_mirror_url)
        T.set_theme(self._theme_id)
        T.set_liquid_glass(self._initial_liquid_glass)
        set_global_transition_style(self._transition_style)
        apply_perf_to_ocr(self._perf_config.ocr_threads)
        self._remote_view_server.set_low_bandwidth(self._perf_config.remote_view_low_bandwidth)
        self._log_overlay = FloatingLogOverlay(
            mode=self._initial_log_overlay_mode,
            throttle_ms=self._perf_config.overlay_throttle_ms,
        )
        self._deferred_log_html: list[str] = []
        self._idle_ocr_timer = QTimer(self)
        self._idle_ocr_timer.setSingleShot(True)
        self._idle_ocr_timer.timeout.connect(self._on_idle_unload_ocr)
        self._pending_update: UpdateCheckResult | None = None
        self._update_check_scheduled = False
        self._update_checking = False
        self._run_started_at: float | None = None
        self._active_post_action: str = "none"
        self._last_stamina_warn_key: tuple[str, int] | None = None
        self._cached_game_hwnd: int = 0
        self._cached_auto_launcher: Path | None = None
        self._auto_launcher_probe_ts: float = 0.0
        self._force_quit = False
        self._tray_hint_shown = False
        self._tray: QSystemTrayIcon | None = None
        self._tray_menu: QMenu | None = None
        self._tray_act_start: QAction | None = None
        self._tray_act_stop: QAction | None = None
        self._launch_options: LaunchOptions = LaunchOptions()
        self._cli_run_active: bool = False
        self._cli_exit_after: bool = False
        self._cli_no_countdown: bool = False
        self._cli_close_game_on_error: bool = False
        self._exit_code: int = EXIT_OK
        self._auto_start_timer: QTimer | None = None

        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle(f"SilverRoutine · 白银之城日常行令 v{__version__}")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setStyleSheet(T.stylesheet(liquid_glass=self._initial_liquid_glass, theme_id=self._theme_id))
        T.apply_app_theme(QApplication.instance(), theme_id=self._theme_id, liquid_glass=self._initial_liquid_glass)
        self.setWindowOpacity(0.96 if self._initial_liquid_glass else 1.0)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            ag = screen.availableGeometry()
            init_w, init_h = compute_initial_window_size(
                ag.width(), ag.height(), saved_w=self._saved_window_w, saved_h=self._saved_window_h
            )
        else:
            init_w, init_h = compute_initial_window_size(
                1920, 1040, saved_w=self._saved_window_w, saved_h=self._saved_window_h
            )
        self.setMinimumSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        self.resize(init_w, init_h)
        self._resize_save_timer = QTimer(self)
        self._resize_save_timer.setSingleShot(True)
        self._resize_save_timer.setInterval(500)
        self._resize_save_timer.timeout.connect(self._persist_window_geometry)

        self._bridge = _Bridge()
        self._bridge.log_line.connect(self._append_log)
        self._bridge.step_state.connect(self._on_step_state)
        self._bridge.pipeline_item_state.connect(self._on_pipeline_item_state)
        self._bridge.world_ready.connect(self._on_world_ready)
        self._bridge.finished.connect(self._on_finished)
        self._bridge.auto_activity_done.connect(self._on_auto_activity_done)
        self._bridge.simplified_checked.connect(self._on_simplified_combat_checked)
        self._bridge.update_checked.connect(self._on_update_checked)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._active_auto_task: str | None = None
        self._log_handler = _QtLogHandler(self._bridge)
        logger = logging.getLogger("svhp")
        logger.setLevel(logging.INFO)
        logger.addHandler(self._log_handler)

        self._build_ui()
        self._init_tray()
        self.refresh_status()
        self._timer = QTimer(self)
        self._timer.setInterval(2500)
        self._timer.timeout.connect(self.refresh_status)
        self._timer.start()
        self._update_timer = QTimer(self)
        self._update_timer.setSingleShot(True)
        self._update_timer.setInterval(1500)
        self._update_timer.timeout.connect(self._start_silent_update_check)
        if getattr(sys, "frozen", False):
            cleaned = cleanup_old_update_artifacts(APP_ROOT)
            if cleaned:
                self._append_log(f"已自动清理上次更新残留文件：{', '.join(cleaned)}")
            last_upd_err = consume_last_update_error(APP_ROOT)
            if last_upd_err:
                self._append_log(f"上次自动更新未生效并已自动回滚：{last_upd_err}", logging.WARNING)
                QTimer.singleShot(
                    700,
                    lambda msg=last_upd_err: show_warning(
                        self,
                        "上次自动更新未生效（已自动回滚）",
                        f"上次覆盖更新未能替换程序文件，软件已自动回滚并保留当前版本 v{__version__}：\n\n"
                        f"{msg}\n\n"
                        "建议：请关闭可能占用程序目录的杀毒软件/资源管理器窗口后重试更新，"
                        "或前往 GitHub 发布页下载安装包/便携包手动覆盖。",
                    ),
                )

    # ---------- 界面搭建 ----------
    def _build_ui(self) -> None:
        root = Backdrop()
        self._root_backdrop = root
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)
        self._title_bar = TitleBar("SILVER ROUTINE  ·  DAILY  DOSSIER")
        self._title_bar.btn_min.clicked.connect(self.showMinimized)
        self._title_bar.btn_close.clicked.connect(self.close)
        outer.addWidget(self._title_bar)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.pages = AnimatedStackedWidget(orientation="vertical")
        body.addWidget(self._build_sidebar())

        content_col = QVBoxLayout()
        content_col.setContentsMargins(0, 0, 0, 0)
        content_col.setSpacing(0)
        content_col.addWidget(self._build_update_banner())
        content_col.addWidget(self.pages, 1)
        body.addLayout(content_col, 1)
        outer.addLayout(body, 1)

        # 右侧滑出配置抽屉（挂在主窗口中心画布上，覆盖所有内容，点空白或 Esc 收起）
        self.config_drawer = SlideOverDrawer(root, panel_width=468)

        self._activity_host = ActivityHost(
            log=self._append_log,
            get_launcher_path=lambda: self._launcher_path,
            is_busy=self._is_running,
            run_auto_activity=self.run_auto_activity,
            request_stop=self.request_stop,
            data_dir=self._prefs_path.parent,
        )
        # 顺序构造：确保 _append_log 所需的 log_brief/log_full 在 eager_init 玩法预热前已创建
        itinerary_page = self._build_itinerary()
        pipeline_page = self._build_pipeline_page()
        dossier_page = self._build_dossier()
        settings_page = self._build_settings_center()
        codex_page = self._build_codex()
        self._activities_page = ActivitiesPage(self._activity_host)

        self.pages.addWidget(itinerary_page)
        self.pages.addWidget(pipeline_page)
        self.pages.addWidget(self._activities_page)
        self.pages.addWidget(dossier_page)
        self.pages.addWidget(settings_page)
        self.pages.addWidget(codex_page)
        # 全部页面与抽屉内 QComboBox 构造完成后再同步一次应用级 Palette 与弹出层样式（覆盖冷启动即浅色主题）
        T.apply_app_theme(QApplication.instance(), theme_id=self._theme_id, liquid_glass=self._initial_liquid_glass)
        self._grip = QSizeGrip(root)
        self._grip.setFixedSize(14, 14)

        # 快捷键 Ctrl+B 切换侧边栏折叠状态
        self._shortcut_sidebar = QShortcut(QKeySequence("Ctrl+B"), self)
        self._shortcut_sidebar.activated.connect(self.toggle_sidebar)

        # 初始定位侧边栏弹性指示条与折叠态
        if self._sidebar_collapsed:
            self.set_sidebar_collapsed(True, animate=False, save=False)
        QTimer.singleShot(0, self, self._sync_sidebar_indicator_instant)
        if self._wgc_crash_recovered:
            self._append_log(
                "检测到上次启动任务时 WGC 原生画面捕获异常退出，已自动切换为「兼容模式（mss 前台抓图）」防闪退；"
                "如需重新尝试 WGC 可前往「设置 → 画面捕获模式」切换。",
                logging.WARNING,
            )

    def _build_update_banner(self) -> QWidget:
        """主界面顶部温和的液银鎏金更新提示条（默认隐藏，绝不弹窗、绝不自动下载）。"""
        self._update_banner_host = QWidget()
        self._update_banner_host.setStyleSheet("background: transparent;")
        hl = QVBoxLayout(self._update_banner_host)
        hl.setContentsMargins(28, 10, 28, 0)
        hl.setSpacing(0)

        self.update_banner = OrnateCard(notch=False, alpha=185, variant="gold")
        bl = QHBoxLayout(self.update_banner)
        bl.setContentsMargins(16, 8, 16, 8)
        bl.setSpacing(10)

        self.lbl_update_banner = _label("", "sans", 9.1, T.IVORY)
        self.lbl_update_banner.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_update_banner.setWordWrap(True)
        bl.addWidget(self.lbl_update_banner, 1)

        self.btn_update_install = GoldButton("立即更新", primary=True, compact=True)
        self.btn_update_install.setMinimumWidth(96)
        self.btn_update_install.clicked.connect(self.open_update_dialog)
        self.btn_update_download = GoldButton("Release 页", compact=True)
        self.btn_update_download.setMinimumWidth(92)
        self.btn_update_download.clicked.connect(self.open_update_release_page)
        self.btn_update_ignore = GoldButton("忽略此版", compact=True)
        self.btn_update_ignore.setMinimumWidth(88)
        self.btn_update_ignore.clicked.connect(self.ignore_pending_update)
        bl.addWidget(self.btn_update_install)
        bl.addWidget(self.btn_update_download)
        bl.addWidget(self.btn_update_ignore)

        hl.addWidget(self.update_banner)
        self._set_update_banner_visible(False)
        return self._update_banner_host

    def _set_update_banner_visible(self, visible: bool) -> None:
        if hasattr(self, "_update_banner_host"):
            self._update_banner_host.setVisible(visible)
        if hasattr(self, "update_banner"):
            self.update_banner.setVisible(visible)

    def _build_sidebar(self) -> QWidget:
        side = Sidebar()
        self._sidebar = side
        side.setFixedWidth(SIDEBAR_COLLAPSED_W if self._sidebar_collapsed else SIDEBAR_EXPANDED_W)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 14, 0, 16)
        lay.setSpacing(2)

        # 顶栏折叠开关（支持 Ctrl+B 一键切换 212px <-> 68px 窄轨）
        top_ctrl = QHBoxLayout()
        top_ctrl.setContentsMargins(10, 0, 10, 6)
        top_ctrl.addStretch(1)
        self.btn_toggle_sidebar = GoldButton("«", compact=True)
        self.btn_toggle_sidebar.setFixedSize(32, 26)
        self.btn_toggle_sidebar.setMinimumWidth(32)
        self.btn_toggle_sidebar.setToolTip("折叠 / 展开侧边栏（Ctrl+B）")
        self.btn_toggle_sidebar.clicked.connect(self.toggle_sidebar)
        top_ctrl.addWidget(self.btn_toggle_sidebar)
        lay.addLayout(top_ctrl)

        self._side_emblem = Emblem(68)
        lay.addWidget(self._side_emblem, 0, Qt.AlignmentFlag.AlignHCenter)
        lay.addSpacing(8)
        center = Qt.AlignmentFlag.AlignHCenter
        self._side_brand_box = QWidget()
        self._side_brand_box.setStyleSheet("background: transparent;")
        bl = QVBoxLayout(self._side_brand_box)
        bl.setContentsMargins(4, 0, 4, 0)
        bl.setSpacing(2)
        bl.addWidget(_label("白银之城", "serif", 16.5, T.GOLD_HI, bold=True, align=center))
        bl.addWidget(_label("SilverRoutine", "script", 20, T.GOLD, align=center))
        bl.addWidget(_label("日常行令 · 纯视觉助手", "sans", 8.5, T.MIST, align=center))
        lay.addWidget(self._side_brand_box)
        lay.addSpacing(14)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self._nav_buttons: list[NavButton] = []
        for i, (icon_id, cn, en) in enumerate((
            ("itinerary", "今日行程", "ITINERARY"),
            ("pipeline", "任务编排", "PIPELINE"),
            ("activities", "城中玩法", "ACTIVITIES"),
            ("dossier", "行动卷宗", "DOSSIER"),
            ("settings", "设 置", "SETTINGS"),
            ("codex", "侦探守则", "CODEX"),
        )):
            btn = NavButton(icon_id, cn, en)
            self.nav_group.addButton(btn, i)
            self._nav_buttons.append(btn)
            lay.addWidget(btn)
            if i == 0:
                btn.setChecked(True)
        self.nav_group.idClicked.connect(self._on_nav_clicked)
        lay.addStretch(1)

        self._side_foot_box = QWidget()
        self._side_foot_box.setStyleSheet("background: transparent;")
        foot = QVBoxLayout(self._side_foot_box)
        foot.setContentsMargins(20, 0, 14, 0)
        foot.setSpacing(5)
        self.lbl_side_admin = _label("", "sans", 8.6, T.MIST)
        foot.addWidget(self.lbl_side_admin)
        f8 = _label(f'<span style="color:{T.CRIMSON}">◆</span>&nbsp; F8 · 全局急停', "sans", 8.6, T.IVORY)
        f8.setTextFormat(Qt.TextFormat.RichText)
        foot.addWidget(f8)
        foot.addWidget(_label(f"v{__version__} · MIT · 纯视觉", "mono", 7.8, T.SILVER_LO))
        lay.addWidget(self._side_foot_box)

        self._sidebar_anim = QVariantAnimation(self)
        self._sidebar_anim.setDuration(220)
        self._sidebar_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._sidebar_anim.valueChanged.connect(lambda v: self._sidebar.setFixedWidth(int(round(float(v)))))
        return side

    def _sync_sidebar_indicator_instant(self) -> None:
        if hasattr(self, "_sidebar") and hasattr(self, "nav_group"):
            btn = self.nav_group.checkedButton()
            self._sidebar.animate_indicator_to(btn, animate=False)

    def _on_nav_clicked(self, index: int) -> None:
        if hasattr(self, "config_drawer") and self.config_drawer.isVisible():
            self.config_drawer.close_drawer()
        self.pages.setCurrentIndex(index)
        btn = self.nav_group.button(index)
        if btn is not None and hasattr(self, "_sidebar"):
            self._sidebar.animate_indicator_to(btn, animate=True)

    def toggle_sidebar(self) -> None:
        self.set_sidebar_collapsed(not self._sidebar_collapsed, animate=True, save=True)

    def set_sidebar_collapsed(self, collapsed: bool, *, animate: bool = True, save: bool = True) -> None:
        val = bool(collapsed)
        self._sidebar_collapsed = val
        target_w = SIDEBAR_COLLAPSED_W if val else SIDEBAR_EXPANDED_W
        if hasattr(self, "btn_toggle_sidebar"):
            self.btn_toggle_sidebar.setText("»" if val else "«")
        if hasattr(self, "_side_brand_box"):
            self._side_brand_box.setVisible(not val)
        if hasattr(self, "_side_foot_box"):
            self._side_foot_box.setVisible(not val)
        if hasattr(self, "_side_emblem"):
            self._side_emblem.setFixedSize(36 if val else 68, 36 if val else 68)
        for btn in getattr(self, "_nav_buttons", ()):
            btn.set_collapsed(val)

        if hasattr(self, "_sidebar"):
            if not animate or global_transition_style() == "none" or not self.isVisible():
                if hasattr(self, "_sidebar_anim"):
                    self._sidebar_anim.stop()
                self._sidebar.setFixedWidth(target_w)
            else:
                self._sidebar_anim.stop()
                self._sidebar_anim.setStartValue(float(self._sidebar.width()))
                self._sidebar_anim.setEndValue(float(target_w))
                self._sidebar_anim.start()
            QTimer.singleShot(0, self, self._sync_sidebar_indicator_instant)
        if save and not self._loading_prefs:
            self._on_prefs_changed()

    def _switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        btn = self.nav_group.button(index)
        if btn is not None:
            btn.setChecked(True)
            if hasattr(self, "_sidebar"):
                self._sidebar.animate_indicator_to(btn, animate=True)

    def _page(self) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 14, 28, 18)
        lay.setSpacing(12)
        return page, lay

    def open_stamina_drawer(self) -> None:
        """从右侧滑出「历练目标与多本排班」配置抽屉。"""
        if hasattr(self, "config_drawer"):
            self.config_drawer.open_content(
                "stamina",
                title="历练目标与排班配置",
                subtitle="支持单目标连刷、5 大分类多本配额队列、命名预设与按星期自动切换",
            )

    def open_gift_drawer(self) -> None:
        """从右侧滑出「每日送礼偏好与补货」配置抽屉。"""
        if hasattr(self, "config_drawer"):
            self.config_drawer.open_content(
                "gift",
                title="每日送礼与补货偏好",
                subtitle="指定/跳过同谋角色，以及可选的「内幕交换」古董币保底补货策略",
            )

    def _build_itinerary(self) -> QWidget:
        page, outer_lay = self._page()
        now = datetime.now()
        outer_lay.addWidget(SectionHeader(
            "今日行程", "Itinerary",
            f"{now.month} 月 {now.day} 日 · 周{_WEEKDAYS[now.weekday()]}　｜　未开游戏自动拉起启动器，结束后自动切回原窗口，全程 F8 急停",
        ))

        # 顶栏精简状态铭牌（3 格）
        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.tile_window = StatusTile("WINDOW", "游戏窗口")
        self.tile_admin = StatusTile("PRIVILEGE", "运行权限")
        self.tile_launcher = StatusTile("LAUNCHER", "启动器 · 点此修改", clickable=True)
        self.tile_launcher.clicked.connect(lambda: self._switch_page(_PAGE_SETTINGS))
        for t in (self.tile_window, self.tile_admin, self.tile_launcher):
            tiles.addWidget(t, 1)
        outer_lay.addLayout(tiles)

        # 主体：左右双栏工作台（左栏任务清单 ~62%，右栏固定行动控台 ~38%）
        columns = QHBoxLayout()
        columns.setContentsMargins(0, 2, 0, 0)
        columns.setSpacing(14)

        # ==================== 左栏：任务清单区 ====================
        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(10)

        # 左栏顶部：紧凑本周周常完成状态条（支持手动勾选/重置，周一刷新时刻自动跨周归零）
        self.weekly_progress_bar = OrnateCard(notch=False, alpha=158, variant="silver")
        wbl = QHBoxLayout(self.weekly_progress_bar)
        wbl.setContentsMargins(14, 6, 14, 6)
        wbl.setSpacing(10)
        self.lbl_weekly_prog_title = _label("本周周常", "sans", 8.6, T.GOLD_HI, bold=True)
        wbl.addWidget(self.lbl_weekly_prog_title)
        self.weekly_task_checks: dict[str, DiamondCheck] = {}
        for wk_key, wk_lbl in WEEKLY_TASK_SPECS:
            cb = DiamondCheck(wk_lbl)
            cb.setMinimumHeight(26)
            cb.setToolTip(f"勾选或取消「{wk_lbl}」本周完成标记（用于任务编排「本周未满执行」条件跳过）")
            cb.toggled.connect(lambda checked, k=wk_key: self._on_weekly_task_toggled(k, checked))
            self.weekly_task_checks[wk_key] = cb
            wbl.addWidget(cb)
        wbl.addStretch(1)
        self.btn_reset_weekly = GoldButton("重置本周", compact=True)
        self.btn_reset_weekly.setFixedHeight(26)
        self.btn_reset_weekly.setMinimumWidth(76)
        self.btn_reset_weekly.setToolTip("手动清空本周全部周常完成标记")
        self.btn_reset_weekly.clicked.connect(self.reset_weekly_progress_ui)
        wbl.addWidget(self.btn_reset_weekly)
        left_col.addWidget(self.weekly_progress_bar)

        # 顶部紧凑行程概览与快捷工具行（预留周常进度展示区）
        head_bar = OrnateCard(notch=False, alpha=160, variant="silver")
        head = QHBoxLayout(head_bar)
        head.setContentsMargins(14, 7, 14, 7)
        head.setSpacing(8)
        head.addWidget(_label("行程清单", "serif", 11.5, T.GOLD_HI, bold=True))
        self.lbl_count = _label("", "sans", 8.6, T.MIST)
        head.addWidget(self.lbl_count)
        head.addStretch(1)
        self.btn_open_stamina_drawer = GoldButton("历练排班 ⚙", compact=True)
        self.btn_open_stamina_drawer.setFixedHeight(28)
        self.btn_open_stamina_drawer.setMinimumWidth(94)
        self.btn_open_stamina_drawer.setToolTip("打开右侧抽屉配置历练目标、多本排班、预设与周历自动切换")
        self.btn_open_stamina_drawer.clicked.connect(self.open_stamina_drawer)
        head.addWidget(self.btn_open_stamina_drawer)
        self.btn_open_gift_drawer = GoldButton("送礼偏好 ⚙", compact=True)
        self.btn_open_gift_drawer.setFixedHeight(28)
        self.btn_open_gift_drawer.setMinimumWidth(94)
        self.btn_open_gift_drawer.setToolTip("打开右侧抽屉配置每日送礼角色名单与古董币补货策略")
        self.btn_open_gift_drawer.clicked.connect(self.open_gift_drawer)
        head.addWidget(self.btn_open_gift_drawer)
        links = QLabel(
            f'<a href="all" style="color:{T.GOLD};text-decoration:none">◆ 全选</a>&nbsp;&nbsp;'
            f'<a href="none" style="color:{T.SILVER};text-decoration:none">◇ 清空</a>'
        )
        links.setFont(font("sans", 8.6))
        links.linkActivated.connect(lambda key: self._select_all(key == "all"))
        self._links = links
        head.addWidget(links)
        left_col.addWidget(head_bar)

        # 左栏中部：5 张精炼行程卡（无框滚动防极端小屏裁切）
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        left_scroll.viewport().setStyleSheet("background: transparent;")
        cards_wrap = QWidget()
        cards_wrap.setStyleSheet("background: transparent;")
        cards_lay = QVBoxLayout(cards_wrap)
        cards_lay.setContentsMargins(0, 0, 4, 2)
        cards_lay.setSpacing(9)

        self.step_cards: dict[str, StepCard] = {}
        for i, step in enumerate(DAILY_STEPS):
            card = StepCard(i + 1, step.name, STEP_COPY.get(step.id, step.id))
            card.setChecked(step.id in self._initial_selected)
            card.toggled.connect(self._on_prefs_changed)
            if step.id == "stamina":
                card.set_has_config(True, label="配置", tooltip="打开历练目标、多本排班与周历预设抽屉")
                card.config_clicked.connect(self.open_stamina_drawer)
            elif step.id == "gift":
                card.set_has_config(True, label="配置", tooltip="打开每日送礼名单与内幕交换补货抽屉")
                card.config_clicked.connect(self.open_gift_drawer)
            self.step_cards[step.id] = card
            cards_lay.addWidget(card)
        cards_lay.addStretch(1)
        left_scroll.setWidget(cards_wrap)
        left_col.addWidget(left_scroll, 1)

        # 断点续跑与导出诊断包条（仅当天有中断失败或部分完成记录时显示）
        self.resume_bar = OrnateCard(notch=False, alpha=175, variant="silver")
        rl = QHBoxLayout(self.resume_bar)
        rl.setContentsMargins(14, 8, 14, 8)
        rl.setSpacing(8)
        self.lbl_resume = _label("", "sans", 8.8, T.GOLD_HI)
        self.lbl_resume.setWordWrap(True)
        rl.addWidget(self.lbl_resume, 1)
        self.btn_resume_export_diag = GoldButton("导出诊断包", compact=True)
        self.btn_resume_export_diag.setMinimumWidth(92)
        self.btn_resume_export_diag.setToolTip("一键打包脱敏体检报告、最新日志与失败快照（.zip），自动剔除推送密钥与个人路径")
        self.btn_resume_export_diag.clicked.connect(lambda: self.export_diagnostic_bundle_ui())
        self.btn_resume_reset = GoldButton("重置进度", compact=True)
        self.btn_resume_reset.setMinimumWidth(84)
        self.btn_resume_reset.clicked.connect(self.reset_today_progress)
        self.btn_resume = GoldButton("从断点继续", primary=True, compact=True)
        self.btn_resume.setMinimumWidth(116)
        self.btn_resume.clicked.connect(lambda: self.start_run(resume=True))
        rl.addWidget(self.btn_resume_export_diag)
        rl.addWidget(self.btn_resume_reset)
        rl.addWidget(self.btn_resume)
        self.resume_bar.setVisible(False)
        left_col.addWidget(self.resume_bar)

        # ==================== 右栏：固定行动控台 ====================
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(10)

        # 1) 行动出发与收尾控台卡
        action_card = OrnateCard(notch=True, alpha=180, variant="gold")
        al = QVBoxLayout(action_card)
        al.setContentsMargins(16, 14, 16, 14)
        al.setSpacing(10)
        al.addWidget(_label("行动控台 · COMMAND", "sans", 9.0, T.GOLD_HI, bold=True))

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_start = GoldButton("开始日常", primary=True)
        self.btn_start.setMinimumWidth(138)
        self.btn_start.clicked.connect(self.start_run)
        self.btn_stop = GoldButton("停 止")
        self.btn_stop.setMinimumWidth(88)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.request_stop)
        btn_row.addWidget(self.btn_start, 3)
        btn_row.addWidget(self.btn_stop, 2)
        al.addLayout(btn_row)

        self.cb_close_after = DiamondCheck("完成后自动关闭游戏")
        self.cb_close_after.setToolTip("勾选后日常完成将自动关闭游戏；可在下方下拉选择熄屏、休眠或退出软件等省心收尾动作")
        self.cb_close_after.setChecked(self._initial_close_after)
        self.cb_close_after.toggled.connect(self._on_close_after_toggled)
        al.addWidget(self.cb_close_after)

        post_row = QHBoxLayout()
        post_row.setSpacing(8)
        post_row.addWidget(_label("收尾动作", "sans", 8.6, T.MIST))
        self.combo_post_action = QComboBox()
        self.combo_post_action.setToolTip("日常全部完成后执行的省心收尾动作（退出/熄屏/休眠均带可取消倒计时防误触，异常或 F8 急停绝不触发）")
        for act_key, act_label in POST_RUN_ACTIONS:
            self.combo_post_action.addItem(act_label, act_key)
        pidx = self.combo_post_action.findData(self._initial_post_action)
        if pidx >= 0:
            self.combo_post_action.setCurrentIndex(pidx)
        self.combo_post_action.currentIndexChanged.connect(self._on_post_action_changed)
        post_row.addWidget(self.combo_post_action, 1)
        al.addLayout(post_row)
        right_col.addWidget(action_card)

        # 2) 精力估算与回满倒计时速览卡
        stamina_card = OrnateCard(notch=False, alpha=165, variant="silver")
        stl = QVBoxLayout(stamina_card)
        stl.setContentsMargins(16, 11, 16, 11)
        stl.setSpacing(4)
        st_hdr = QHBoxLayout()
        st_hdr.addWidget(_label("精力预估 · RECOVERY", "sans", 8.6, T.SILVER, bold=True))
        st_hdr.addStretch(1)
        st_link = QLabel(f'<a href="dossier" style="color:{T.GOLD};text-decoration:none">卷宗详情 ›</a>')
        st_link.setFont(font("sans", 8.3))
        st_link.linkActivated.connect(lambda _k: self._switch_page(_PAGE_DOSSIER))
        st_hdr.addWidget(st_link)
        stl.addLayout(st_hdr)
        self.lbl_side_stamina_now = _label("待记录 · 清体力后推算", "sans", 10.2, T.IVORY, bold=True)
        self.lbl_side_stamina_full = _label("完成一次清体力后自动推算回满时刻", "sans", 8.4, T.MIST)
        self.lbl_side_stamina_full.setWordWrap(True)
        stl.addWidget(self.lbl_side_stamina_now)
        stl.addWidget(self.lbl_side_stamina_full)
        right_col.addWidget(stamina_card)

        # 3) 简洁版实时动态日志卡
        brief = OrnateCard(notch=False, alpha=155, variant="silver")
        brief.setMinimumHeight(180)
        vl = QVBoxLayout(brief)
        vl.setContentsMargins(14, 10, 14, 10)
        vl.setSpacing(6)
        log_hdr = QHBoxLayout()
        log_hdr.setSpacing(8)
        log_hdr.addWidget(_label("最新动态 · LATEST", "sans", 8.8, T.SILVER, bold=True))
        log_hdr.addStretch(1)
        log_links = QLabel(
            f'<a href="clear" style="color:{T.MIST};text-decoration:none">清空</a>&nbsp;&nbsp;&nbsp;'
            f'<a href="dossier" style="color:{T.GOLD};text-decoration:none">展开全量日志 ›</a>'
        )
        log_links.setFont(font("sans", 8.4))
        log_links.linkActivated.connect(
            lambda key: (self.log_brief.clear() if key == "clear" else self._switch_page(_PAGE_DOSSIER))
        )
        log_hdr.addWidget(log_links)
        vl.addLayout(log_hdr)
        self.log_brief = QPlainTextEdit()
        self.log_brief.setReadOnly(True)
        self.log_brief.setMaximumBlockCount(300)
        self.log_brief.setPlaceholderText("点击「开始日常」后将自动启动游戏并清理所选行程，此处实时滚动日志……")
        vl.addWidget(self.log_brief, 1)
        right_col.addWidget(brief, 1)

        columns.addLayout(left_col, 62)
        columns.addLayout(right_col, 38)
        outer_lay.addLayout(columns, 1)

        # ==================== 注册右侧滑出配置抽屉内容页 ====================
        # 抽屉页 1：历练目标、多本排班、命名预设与周历自动切换
        stamina_drawer_page = QWidget()
        stamina_drawer_page.setStyleSheet("background: transparent;")
        sd_lay = QVBoxLayout(stamina_drawer_page)
        sd_lay.setContentsMargins(0, 0, 0, 0)
        sd_lay.setSpacing(10)

        target_card = OrnateCard(notch=False, alpha=165, variant="silver")
        tc_lay = QVBoxLayout(target_card)
        tc_lay.setContentsMargins(14, 12, 14, 12)
        tc_lay.setSpacing(8)
        tc_lay.addWidget(_label("单目标连刷设置", "serif", 10.8, T.GOLD_HI, bold=True))

        init_spec = resolve_stamina_target(self._initial_stamina_target)
        row_cat = QHBoxLayout()
        row_cat.setSpacing(8)
        row_cat.addWidget(_label("副本分类", "sans", 8.8, T.MIST))
        self.combo_stamina_cat = QComboBox()
        self.combo_stamina_cat.setMinimumWidth(110)
        self.combo_stamina_cat.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_stamina_cat.setMinimumContentsLength(4)
        for cat in list_stamina_categories():
            self.combo_stamina_cat.addItem(cat, cat)
        cat_idx = self.combo_stamina_cat.findData(init_spec.category)
        if cat_idx >= 0:
            self.combo_stamina_cat.setCurrentIndex(cat_idx)
        self.combo_stamina_cat.currentIndexChanged.connect(self._on_stamina_category_changed)
        row_cat.addWidget(self.combo_stamina_cat, 1)
        tc_lay.addLayout(row_cat)

        row_tgt = QHBoxLayout()
        row_tgt.setSpacing(8)
        row_tgt.addWidget(_label("目标副本", "sans", 8.8, T.MIST))
        self.combo_stamina = QComboBox()
        self.combo_stamina.setMinimumWidth(168)
        self.combo_stamina.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_stamina.setMinimumContentsLength(10)
        self._populate_stamina_combo(self.combo_stamina, init_spec.category, selected=init_spec.name)
        self.combo_stamina.currentIndexChanged.connect(self._on_stamina_target_changed)
        row_tgt.addWidget(self.combo_stamina, 1)
        tc_lay.addLayout(row_tgt)

        self.cb_stamina_schedule = DiamondCheck("启用多副本配额排班（关闭时沿用上方单目标连刷）")
        self.cb_stamina_schedule.setToolTip("启用后按多副本配额轮换刷取；关闭时沿用单一目标连刷")
        self.cb_stamina_schedule.setChecked(self._initial_schedule_enabled)
        self.cb_stamina_schedule.toggled.connect(self._on_stamina_schedule_toggled)
        tc_lay.addWidget(self.cb_stamina_schedule)
        sd_lay.addWidget(target_card)

        # 多副本自由排班面板（属性名与所有子控件 100% 保持原样兼容）
        self.stamina_queue_bar = OrnateCard(notch=False, alpha=165, variant="silver")
        q_outer = QVBoxLayout(self.stamina_queue_bar)
        q_outer.setContentsMargins(14, 12, 14, 12)
        q_outer.setSpacing(8)
        q_outer.addWidget(_label("多本排班配额与命名预设", "serif", 10.8, T.GOLD_HI, bold=True))

        ql_top1 = QHBoxLayout()
        ql_top1.setSpacing(6)
        self.combo_queue_cat = QComboBox()
        self.combo_queue_cat.setMinimumWidth(92)
        for cat in list_stamina_categories():
            self.combo_queue_cat.addItem(cat, cat)
        qcat_idx = self.combo_queue_cat.findData("行装整顿")
        if qcat_idx >= 0:
            self.combo_queue_cat.setCurrentIndex(qcat_idx)
        self.combo_queue_cat.currentIndexChanged.connect(self._on_queue_category_changed)
        ql_top1.addWidget(self.combo_queue_cat)

        self.combo_queue_target = QComboBox()
        self.combo_queue_target.setMinimumWidth(148)
        self._populate_stamina_combo(
            self.combo_queue_target,
            str(self.combo_queue_cat.currentData() or list_stamina_categories()[0]),
        )
        ql_top1.addWidget(self.combo_queue_target, 1)
        q_outer.addLayout(ql_top1)

        ql_top2 = QHBoxLayout()
        ql_top2.setSpacing(6)
        self.spin_queue_rounds = QSpinBox()
        self.spin_queue_rounds.setFixedWidth(80)
        self.spin_queue_rounds.setRange(1, MAX_ROUNDS_SAFE)
        self.spin_queue_rounds.setSuffix(" 轮")
        self.spin_queue_rounds.setValue(1)
        ql_top2.addWidget(self.spin_queue_rounds)

        self.btn_queue_add = GoldButton("+ 加入", compact=True)
        self.btn_queue_add.setMinimumWidth(72)
        self.btn_queue_add.clicked.connect(self._on_queue_add_clicked)
        ql_top2.addWidget(self.btn_queue_add)
        ql_top2.addStretch(1)

        self.btn_queue_clear = GoldButton("清空", compact=True)
        self.btn_queue_clear.setMinimumWidth(62)
        self.btn_queue_clear.clicked.connect(self.clear_stamina_queue)
        ql_top2.addWidget(self.btn_queue_clear)

        self.btn_queue_preset = GoldButton("默认 1-2-1", compact=True)
        self.btn_queue_preset.setMinimumWidth(92)
        self.btn_queue_preset.clicked.connect(self._apply_default_queue)
        ql_top2.addWidget(self.btn_queue_preset)
        q_outer.addLayout(ql_top2)

        ql_preset = QHBoxLayout()
        ql_preset.setSpacing(6)
        ql_preset.addWidget(_label("预设", "sans", 8.6, T.MIST))
        self.combo_queue_preset = QComboBox()
        self.combo_queue_preset.setMinimumWidth(140)
        self.combo_queue_preset.setToolTip("选择已保存的命名排班方案立即套用；可存多套如「周一清周本」「平日刷圣遗物」")
        self.combo_queue_preset.activated.connect(self._on_preset_combo_activated)
        ql_preset.addWidget(self.combo_queue_preset, 1)
        self.btn_queue_save_preset = GoldButton("存为预设", compact=True)
        self.btn_queue_save_preset.setMinimumWidth(78)
        self.btn_queue_save_preset.setToolTip("将当前排班队列保存为命名预设（同名将更新）")
        self.btn_queue_save_preset.clicked.connect(self._prompt_save_stamina_preset)
        ql_preset.addWidget(self.btn_queue_save_preset)
        self.btn_queue_del_preset = GoldButton("删除", compact=True)
        self.btn_queue_del_preset.setMinimumWidth(58)
        self.btn_queue_del_preset.clicked.connect(self._delete_selected_stamina_preset)
        ql_preset.addWidget(self.btn_queue_del_preset)
        q_outer.addLayout(ql_preset)
        self._refresh_stamina_preset_combo()

        # 周历自动排班工具栏
        self.cb_weekly_schedule = DiamondCheck("按星期自动切换预设（周一～周日）")
        self.cb_weekly_schedule.setToolTip(
            "开启后按周一～周日自动匹配对应的排班预设；当前会话若手动修改排班将视为临时覆盖，不被强行刷回"
        )
        self.cb_weekly_schedule.setChecked(self._initial_weekly_enabled)
        self.cb_weekly_schedule.toggled.connect(self._on_weekly_schedule_toggled)
        q_outer.addWidget(self.cb_weekly_schedule)

        ql_weekly = QHBoxLayout()
        ql_weekly.setSpacing(6)
        ql_weekly.addWidget(_label("每日刷新", "sans", 8.5, T.MIST))
        self.combo_daily_reset_hour = QComboBox()
        self.combo_daily_reset_hour.setMinimumWidth(104)
        self.combo_daily_reset_hour.setToolTip("决定凌晨几点算作新的一天（同时用于按星期切预设和今日断点续跑），游戏一般为 04:00")
        for rh in DAILY_RESET_HOUR_OPTIONS:
            lbl_rh = f"{rh:02d}:00（推荐）" if rh == DEFAULT_DAILY_RESET_HOUR else f"{rh:02d}:00"
            self.combo_daily_reset_hour.addItem(lbl_rh, rh)
        rh_idx = self.combo_daily_reset_hour.findData(self._initial_daily_reset_hour)
        if rh_idx >= 0:
            self.combo_daily_reset_hour.setCurrentIndex(rh_idx)
        self.combo_daily_reset_hour.currentIndexChanged.connect(self._on_daily_reset_hour_changed)
        ql_weekly.addWidget(self.combo_daily_reset_hour)

        self.btn_weekly_map_cfg = GoldButton("周历映射", compact=True)
        self.btn_weekly_map_cfg.setMinimumWidth(84)
        self.btn_weekly_map_cfg.setToolTip("为周一到周日分别指定默认套用的排班预设")
        self.btn_weekly_map_cfg.clicked.connect(self.open_weekly_schedule_dialog)
        ql_weekly.addWidget(self.btn_weekly_map_cfg)
        self.btn_reload_targets = GoldButton("重载副本表", compact=True)
        self.btn_reload_targets.setMinimumWidth(88)
        self.btn_reload_targets.setToolTip("热加载 data/stamina_targets.json 外部副本覆盖表，无需重启软件")
        self.btn_reload_targets.clicked.connect(self.reload_stamina_targets)
        ql_weekly.addWidget(self.btn_reload_targets)
        q_outer.addLayout(ql_weekly)

        self.lbl_weekly_status = _label("", "sans", 8.5, T.GOLD_HI)
        self.lbl_weekly_status.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_weekly_status.setWordWrap(True)
        self.lbl_weekly_status.linkActivated.connect(self._on_weekly_status_link)
        self.lbl_weekly_status.setVisible(self._initial_weekly_enabled)
        q_outer.addWidget(self.lbl_weekly_status)

        self._queue_items_host = QWidget()
        self._queue_items_host.setStyleSheet("background: transparent;")
        self._queue_items_grid = QGridLayout(self._queue_items_host)
        self._queue_items_grid.setContentsMargins(0, 0, 0, 0)
        self._queue_items_grid.setHorizontalSpacing(10)
        self._queue_items_grid.setVerticalSpacing(6)
        self._queue_items_scroll = QScrollArea()
        self._queue_items_scroll.setWidgetResizable(True)
        self._queue_items_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._queue_items_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._queue_items_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._queue_items_scroll.viewport().setStyleSheet("background: transparent;")
        self._queue_items_scroll.setWidget(self._queue_items_host)
        self._queue_items_scroll.setMinimumHeight(90)
        self._queue_items_scroll.setMaximumHeight(220)
        q_outer.addWidget(self._queue_items_scroll)

        self.queue_spins: dict[str, QSpinBox] = {}
        self._queue_remove_btns: list[GoldButton] = []
        self._queue_order: list[str] = []
        self._rebuild_queue_items(list(self._initial_stamina_queue))

        self.lbl_queue_preview = _label("", "mono", 8.6, T.SILVER)
        self.lbl_queue_preview.setWordWrap(True)
        q_outer.addWidget(self.lbl_queue_preview)

        self.stamina_queue_bar.setVisible(self._initial_schedule_enabled)
        self.combo_stamina_cat.setEnabled(not self._initial_schedule_enabled)
        self.combo_stamina.setEnabled(not self._initial_schedule_enabled)
        sd_lay.addWidget(self.stamina_queue_bar)
        self.config_drawer.register_content("stamina", stamina_drawer_page)

        # 抽屉页 2：每日送礼偏好与内幕交换自动补货
        gift_drawer_page = QWidget()
        gift_drawer_page.setStyleSheet("background: transparent;")
        gd_lay = QVBoxLayout(gift_drawer_page)
        gd_lay.setContentsMargins(0, 0, 0, 0)
        gd_lay.setSpacing(10)

        self.gift_bar = OrnateCard(notch=False, alpha=165, variant="silver")
        gl_outer = QVBoxLayout(self.gift_bar)
        gl_outer.setContentsMargins(14, 12, 14, 12)
        gl_outer.setSpacing(8)
        gl_outer.addWidget(_label("每日送礼偏好", "serif", 10.8, T.GOLD_HI, bold=True))

        gl_top = QHBoxLayout()
        gl_top.setSpacing(8)
        gl_top.addWidget(_label("人数", "sans", 8.6, T.SILVER))
        self.spin_gift_people = QSpinBox()
        self.spin_gift_people.setRange(1, MAX_GIFT_PEOPLE)
        self.spin_gift_people.setSuffix(" 人")
        self.spin_gift_people.setValue(self._initial_gift.max_people)
        self.spin_gift_people.setFixedWidth(78)
        self.spin_gift_people.valueChanged.connect(self._on_prefs_changed)
        gl_top.addWidget(self.spin_gift_people)
        gl_top.addWidget(_label("每人", "sans", 8.6, T.SILVER))
        self.spin_gift_each = QSpinBox()
        self.spin_gift_each.setRange(1, DAILY_PERSON_LIMIT)
        self.spin_gift_each.setSuffix(" 件")
        self.spin_gift_each.setValue(self._initial_gift.each_count)
        self.spin_gift_each.setFixedWidth(78)
        self.spin_gift_each.valueChanged.connect(self._on_prefs_changed)
        gl_top.addWidget(self.spin_gift_each)
        gl_top.addStretch(1)
        gl_outer.addLayout(gl_top)

        self.cb_gift_allow_normal = DiamondCheck("喜欢/专属不足时用普通礼物凑满")
        self.cb_gift_allow_normal.setChecked(self._initial_gift.allow_normal_gift)
        self.cb_gift_allow_normal.toggled.connect(self._on_prefs_changed)
        gl_outer.addWidget(self.cb_gift_allow_normal)

        gl_outer.addWidget(_label("指定角色（留空按同谋顺序）", "sans", 8.5, T.MIST))
        self.edit_gift_targets = QLineEdit("、".join(self._initial_gift.target_names))
        self.edit_gift_targets.setPlaceholderText("例如：阿芙、厄什栗")
        self.edit_gift_targets.editingFinished.connect(self._on_prefs_changed)
        gl_outer.addWidget(self.edit_gift_targets)

        gl_outer.addWidget(_label("跳过角色（可选：永不送礼对象）", "sans", 8.5, T.MIST))
        self.edit_gift_skips = QLineEdit("、".join(self._initial_gift.skip_names))
        self.edit_gift_skips.setPlaceholderText("留空不跳过任何角色")
        self.edit_gift_skips.editingFinished.connect(self._on_prefs_changed)
        gl_outer.addWidget(self.edit_gift_skips)

        # 古董币自动购买补货（默认关闭，保护古董币余额）
        self.cb_gift_auto_buy = DiamondCheck("缺喜欢礼物时去「内幕交换」自动买")
        self.cb_gift_auto_buy.setChecked(self._initial_gift.auto_buy)
        self.cb_gift_auto_buy.toggled.connect(self._on_gift_buy_toggled)
        gl_outer.addWidget(self.cb_gift_auto_buy)

        self.combo_gift_buy_prio = QComboBox()
        for pkey, plbl in BUY_PRIORITIES:
            self.combo_gift_buy_prio.addItem(plbl, pkey)
        pidx = self.combo_gift_buy_prio.findData(self._initial_gift.buy_priority)
        if pidx >= 0:
            self.combo_gift_buy_prio.setCurrentIndex(pidx)
        self.combo_gift_buy_prio.currentIndexChanged.connect(self._on_prefs_changed)
        gl_outer.addWidget(self.combo_gift_buy_prio)

        gl_buy_nums = QHBoxLayout()
        gl_buy_nums.setSpacing(8)
        gl_buy_nums.addWidget(_label("保底留", "sans", 8.4, T.MIST))
        self.spin_gift_reserve = QSpinBox()
        self.spin_gift_reserve.setRange(0, MAX_COIN_VALUE)
        self.spin_gift_reserve.setSingleStep(10000)
        self.spin_gift_reserve.setSpecialValueText("不留")
        self.spin_gift_reserve.setValue(self._initial_gift.coin_reserve)
        self.spin_gift_reserve.setFixedWidth(104)
        self.spin_gift_reserve.valueChanged.connect(self._on_prefs_changed)
        gl_buy_nums.addWidget(self.spin_gift_reserve)
        gl_buy_nums.addWidget(_label("单次限额", "sans", 8.4, T.MIST))
        self.spin_gift_limit = QSpinBox()
        self.spin_gift_limit.setRange(0, MAX_COIN_VALUE)
        self.spin_gift_limit.setSingleStep(10000)
        self.spin_gift_limit.setSpecialValueText("不限")
        self.spin_gift_limit.setValue(self._initial_gift.coin_limit)
        self.spin_gift_limit.setFixedWidth(104)
        self.spin_gift_limit.valueChanged.connect(self._on_prefs_changed)
        gl_buy_nums.addWidget(self.spin_gift_limit)
        gl_buy_nums.addStretch(1)
        gl_outer.addLayout(gl_buy_nums)
        self._sync_gift_buy_widgets()
        self.gift_bar.setVisible("gift" in self._initial_selected)
        gd_lay.addWidget(self.gift_bar)
        self.config_drawer.register_content("gift", gift_drawer_page)

        self._loading_prefs = False
        if self._initial_schedule_enabled and self._initial_weekly_enabled:
            self._apply_weekly_preset_to_ui(save=False)
        self._refresh_weekly_status_banner()
        self._sync_stamina_card_copy()
        self._update_count()
        self.refresh_resume_banner()
        self.refresh_weekly_progress_bar()
        return page

    def _build_pipeline_page(self) -> QWidget:
        """独立「任务编排」页：多方案管理 + 自由组合拖拽队列 + 独立参数覆盖 + 分类任务库 + 专属执行底栏。"""
        page, outer_lay = self._page()
        outer_lay.addWidget(SectionHeader(
            "任务编排", "Pipeline",
            "自由组合日常事务与城中玩法 · 多方案一键切换 · 拖拽排序与单条独立设参 · 全程 F8 急停",
        ))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.viewport().setStyleSheet("background: transparent;")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 2, 6, 6)
        lay.setSpacing(12)

        self.pipeline_panel = PipelinePanel(
            pipelines_path=self._pipelines_path,
            legacy_selected_steps=list(self._initial_selected),
            summary_context_provider=lambda: (
                self.selected_stamina_target(),
                self.effective_stamina_queue(),
                self.cb_stamina_schedule.isChecked(),
            ),
        )
        self.pipeline_panel.pipeline_changed.connect(self._on_pipeline_changed)
        lay.addWidget(self.pipeline_panel)
        lay.addStretch(1)

        scroll.setWidget(inner)
        outer_lay.addWidget(scroll, 1)

        # 独立页底部常驻方案行动栏
        bar = OrnateCard(notch=False, alpha=175, variant="silver")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(18, 11, 18, 11)
        bl.setSpacing(10)
        self.lbl_pipeline_run_hint = _label("", "sans", 9.0, T.SILVER)
        bl.addWidget(self.lbl_pipeline_run_hint, 1)
        self.btn_pipeline_stop = GoldButton("停 止")
        self.btn_pipeline_stop.setMinimumWidth(104)
        self.btn_pipeline_stop.setEnabled(False)
        self.btn_pipeline_start = GoldButton("开始方案", primary=True)
        self.btn_pipeline_start.setMinimumWidth(156)
        self.btn_pipeline_start.clicked.connect(self.start_pipeline_run)
        self.btn_pipeline_stop.clicked.connect(self.request_stop)
        bl.addWidget(self.btn_pipeline_stop)
        bl.addWidget(self.btn_pipeline_start)
        outer_lay.addWidget(bar)

        self._update_pipeline_footer()
        return page

    def _make_settings_tab_scroll(self) -> tuple[QScrollArea, QVBoxLayout]:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.viewport().setStyleSheet("background: transparent;")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 6, 6, 8)
        lay.setSpacing(12)
        scroll.setWidget(inner)
        return scroll, lay

    def _build_combat(self) -> QWidget:
        """构建设置中心 5 分组顶部分栏标签内容（基础与窗口 / 外观与动效 / 性能与低配 / 定时与联动 / 更新与诊断）。"""
        outer = QWidget()
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(10)

        self.settings_tab_bar = SegmentedTabBar(
            ("基础与窗口", "外观与动效", "性能与低配", "定时与联动", "更新与诊断")
        )
        outer_lay.addWidget(self.settings_tab_bar)

        # 横向视差/流光切页栈（注意：不命名为 settings_stack 以保持与历史测试兼容）
        self.settings_tabs_stack = AnimatedStackedWidget(orientation="horizontal")
        self.settings_tab_bar.currentChanged.connect(self.settings_tabs_stack.setCurrentIndex)
        outer_lay.addWidget(self.settings_tabs_stack, 1)

        cfg = normalize_combat_config(self._initial_combat)
        self._loading_prefs = True

        # ==================== Tab 0：基础与窗口 ====================
        tab_basic, lay_basic = self._make_settings_tab_scroll()

        launch_card = OrnateCard(notch=False, alpha=170, variant="silver")
        ll = QVBoxLayout(launch_card)
        ll.setContentsMargins(20, 14, 20, 14)
        ll.setSpacing(9)
        ll.addWidget(_label("官方启动器与游戏窗口", "serif", 11.2, T.GOLD_HI, bold=True))
        row_l = QHBoxLayout()
        row_l.setSpacing(8)
        self.lbl_launcher_path = _label("当前路径：自动探测中…", "mono", 8.6, T.SILVER)
        self.lbl_launcher_path.setWordWrap(True)
        self.btn_auto_launcher = GoldButton("自动探查", compact=True)
        self.btn_auto_launcher.setMinimumWidth(94)
        self.btn_auto_launcher.setToolTip("自动扫描注册表/运行进程/常见目录并绑定官方启动器")
        self.btn_auto_launcher.clicked.connect(self.auto_detect_launcher)
        self.btn_manual_launcher = GoldButton("手动选择", compact=True)
        self.btn_manual_launcher.setMinimumWidth(94)
        self.btn_manual_launcher.setToolTip("手动指定官方启动器 Launcher.exe 路径")
        self.btn_manual_launcher.clicked.connect(self.pick_launcher_path)
        self.btn_settings_fix_16_9 = GoldButton("规范 16:9 窗口", compact=True)
        self.btn_settings_fix_16_9.setMinimumWidth(116)
        self.btn_settings_fix_16_9.setToolTip("将窗口化《白银之城》客户区一键调整为适配当前显示器的标准 16:9 比例并居中")
        self.btn_settings_fix_16_9.clicked.connect(self.resize_game_window_to_16_9)
        row_l.addWidget(self.lbl_launcher_path, 1)
        row_l.addWidget(self.btn_auto_launcher)
        row_l.addWidget(self.btn_manual_launcher)
        row_l.addWidget(self.btn_settings_fix_16_9)
        ll.addLayout(row_l)

        row_cap = QHBoxLayout()
        row_cap.setSpacing(10)
        row_cap.addWidget(_label("画面捕获模式", "sans", 9.2, T.IVORY))
        self.combo_capture_mode = QComboBox()
        self.combo_capture_mode.setMinimumWidth(310)
        self.combo_capture_mode.setToolTip(
            "默认「自动」优先使用 WGC 后台捕获，若本机显卡/系统不兼容导致启动闪退会自动降级为 mss；\n"
            "若仍遇点开始任务闪退，请直接切为「兼容模式（mss 前台捕获）」即可稳定运行。"
        )
        for cap_key, cap_lbl in CAPTURE_MODES:
            self.combo_capture_mode.addItem(cap_lbl, cap_key)
        cidx_cap = self.combo_capture_mode.findData(self._initial_capture_mode)
        if cidx_cap >= 0:
            self.combo_capture_mode.setCurrentIndex(cidx_cap)
        self.combo_capture_mode.currentIndexChanged.connect(self._on_capture_mode_changed)
        row_cap.addWidget(self.combo_capture_mode)
        row_cap.addStretch(1)
        ll.addLayout(row_cap)

        self.cb_retry_failed_step = DiamondCheck("单步偶发超时或异常时，自动安全回到大世界并重试 1 次（推荐）")
        self.cb_retry_failed_step.setToolTip("仅对偶发超时/吞点击等可恢复异常生效；遇到 F8 急停、登录/验证码或付费拦截绝不重试")
        self.cb_retry_failed_step.setChecked(self._initial_retry_failed_step)
        self.cb_retry_failed_step.toggled.connect(self._on_prefs_changed)
        ll.addWidget(self.cb_retry_failed_step)
        lay_basic.addWidget(launch_card)

        mode_card = OrnateCard(notch=False, alpha=170, variant="silver")
        ml = QVBoxLayout(mode_card)
        ml.setContentsMargins(20, 14, 20, 14)
        ml.setSpacing(10)
        ml.addWidget(_label("日常战斗策略与简化战斗防呆", "serif", 11.2, T.GOLD_HI, bold=True))

        row_mode = QHBoxLayout()
        row_mode.setSpacing(12)
        row_mode.addWidget(_label("战斗逻辑模式", "sans", 9.3, T.IVORY))
        self.combo_combat_mode = QComboBox()
        self.combo_combat_mode.setMinimumWidth(320)
        for key, text in COMBAT_MODES:
            self.combo_combat_mode.addItem(text, key)
        idx = self.combo_combat_mode.findData(cfg.mode)
        if idx >= 0:
            self.combo_combat_mode.setCurrentIndex(idx)
        self.combo_combat_mode.currentIndexChanged.connect(self._on_prefs_changed)
        row_mode.addWidget(self.combo_combat_mode, 1)
        ml.addLayout(row_mode)

        row_main = QHBoxLayout()
        row_main.setSpacing(10)
        row_main.addWidget(_label("主C输出位", "sans", 9.3, T.IVORY))
        self.combo_main_slot = QComboBox()
        self.combo_main_slot.setMinimumWidth(188)
        for slot in (1, 2, 3, 4):
            self.combo_main_slot.addItem(f"{slot} 号位（最终站场主输出）", slot)
        midx = self.combo_main_slot.findData(cfg.main_slot)
        if midx >= 0:
            self.combo_main_slot.setCurrentIndex(midx)
        self.combo_main_slot.currentIndexChanged.connect(self._on_main_slot_changed)
        row_main.addWidget(self.combo_main_slot)
        row_main.addSpacing(10)
        row_main.addWidget(_label("领奖消耗倍率", "sans", 9.3, T.IVORY))
        self.combo_claim_mode = QComboBox()
        self.combo_claim_mode.setMinimumWidth(186)
        for key, text in CLAIM_MODES:
            self.combo_claim_mode.addItem(text, key)
        cidx = self.combo_claim_mode.findData(cfg.claim_mode)
        if cidx >= 0:
            self.combo_claim_mode.setCurrentIndex(cidx)
        self.combo_claim_mode.currentIndexChanged.connect(self._on_prefs_changed)
        row_main.addWidget(self.combo_claim_mode)
        row_main.addStretch(1)
        ml.addLayout(row_main)

        row_stage = QHBoxLayout()
        row_stage.setSpacing(10)
        row_stage.addWidget(_label("历练难度阶级", "sans", 9.3, T.IVORY))
        self.combo_stage_tier = QComboBox()
        self.combo_stage_tier.setMinimumWidth(188)
        for tier_val, tier_text in STAGE_TIERS:
            self.combo_stage_tier.addItem(tier_text, tier_val)
        tidx = self.combo_stage_tier.findData(cfg.stage_tier)
        if tidx >= 0:
            self.combo_stage_tier.setCurrentIndex(tidx)
        self.combo_stage_tier.currentIndexChanged.connect(self._on_prefs_changed)
        row_stage.addWidget(self.combo_stage_tier)
        row_stage.addWidget(
            _label("按「一阶~六阶」匹配，未解锁目标阶时自动回退至最高已解锁阶", "sans", 8.5, T.MIST),
            1,
        )
        ml.addLayout(row_stage)

        row_guard = QHBoxLayout()
        row_guard.setSpacing(10)
        self.lbl_simplified_guard = _label("", "sans", 8.6, T.JADE)
        self.lbl_simplified_guard.setWordWrap(True)
        self.btn_recheck_simplified = GoldButton("下次重检简化设置", compact=True)
        self.btn_recheck_simplified.setMinimumWidth(142)
        self.btn_recheck_simplified.setToolTip("重置首次防呆标记，下次运行日常时重新核验并开启游戏内「简化模式」与 5 项战斗辅助")
        self.btn_recheck_simplified.clicked.connect(self._reset_simplified_combat_check)
        row_guard.addWidget(self.lbl_simplified_guard, 1)
        row_guard.addWidget(self.btn_recheck_simplified)
        ml.addLayout(row_guard)
        self._sync_simplified_guard_label()
        lay_basic.addWidget(mode_card)

        sub_card = OrnateCard(notch=False, alpha=170, variant="silver")
        sl = QVBoxLayout(sub_card)
        sl.setContentsMargins(20, 14, 20, 14)
        sl.setSpacing(9)
        sl.addWidget(_label("队友轮转放Q、子弹时间与深夜调时", "serif", 11.2, T.GOLD_HI, bold=True))

        row_subs = QHBoxLayout()
        row_subs.setSpacing(14)
        row_subs.addWidget(_label("参与放Q的队友位：", "sans", 9.2, T.IVORY))
        self.sub_q_checks: dict[int, DiamondCheck] = {}
        for slot in (1, 2, 3, 4):
            cb = DiamondCheck(f"{slot} 号位")
            cb.setChecked(slot in cfg.sub_q_slots)
            cb.toggled.connect(self._on_prefs_changed)
            self.sub_q_checks[slot] = cb
            row_subs.addWidget(cb)
        row_subs.addStretch(1)
        sl.addLayout(row_subs)

        row_nums = QHBoxLayout()
        row_nums.setSpacing(12)
        row_nums.addWidget(_label("队友切出巡检间隔", "sans", 9.0, T.IVORY))
        self.spin_sub_q_interval = QSpinBox()
        self.spin_sub_q_interval.setRange(0, 120)
        self.spin_sub_q_interval.setSuffix(" 秒")
        self.spin_sub_q_interval.setValue(int(round(cfg.sub_q_interval_s)))
        self.spin_sub_q_interval.valueChanged.connect(self._on_prefs_changed)
        row_nums.addWidget(self.spin_sub_q_interval)
        row_nums.addSpacing(12)
        row_nums.addWidget(_label("战后寻光团超时上限", "sans", 9.0, T.IVORY))
        self.spin_reward_timeout = QSpinBox()
        self.spin_reward_timeout.setRange(20, 180)
        self.spin_reward_timeout.setSuffix(" 秒")
        self.spin_reward_timeout.setValue(int(round(cfg.reward_timeout_s)))
        self.spin_reward_timeout.valueChanged.connect(self._on_prefs_changed)
        row_nums.addWidget(self.spin_reward_timeout)
        row_nums.addStretch(1)
        sl.addLayout(row_nums)

        self.cb_auto_defend = DiamondCheck("自动应对子弹时间提示（黄光「化解」右键 / 红光「闪避」Shift）")
        self.cb_auto_defend.setChecked(cfg.auto_defend)
        self.cb_auto_defend.toggled.connect(self._on_prefs_changed)
        sl.addWidget(self.cb_auto_defend)

        self.cb_auto_night_time = DiamondCheck("清体力前自动将游戏时间调至深夜 0:00（已在深夜自动跳过，避免晴天干扰光团识别）")
        self.cb_auto_night_time.setChecked(cfg.auto_night_time)
        self.cb_auto_night_time.toggled.connect(self._on_prefs_changed)
        sl.addWidget(self.cb_auto_night_time)
        lay_basic.addWidget(sub_card)
        lay_basic.addStretch(1)
        self.settings_tabs_stack.addWidget(tab_basic)

        # ==================== Tab 1：外观与动效 ====================
        tab_visual, lay_visual = self._make_settings_tab_scroll()

        theme_card = OrnateCard(notch=False, alpha=170, variant="gold")
        thl = QVBoxLayout(theme_card)
        thl.setContentsMargins(20, 14, 20, 14)
        thl.setSpacing(10)
        thl.addWidget(_label("多主题皮肤（零重启即时切换）", "serif", 11.2, T.GOLD_HI, bold=True))
        thl.addWidget(
            _label(
                "点击下方任意皮肤卡片即刻全界面热切换：经典「雾都鎏金」、前卫东方机能「天青曜墨」与日间浅色「月白素笺」。",
                "sans",
                8.6,
                T.MIST,
            )
        )
        theme_row = QHBoxLayout()
        theme_row.setSpacing(12)
        self.theme_card_group = QButtonGroup(self)
        self.theme_card_group.setExclusive(True)
        self.theme_cards: dict[str, ThemePreviewCard] = {}
        for tid in T.THEME_ORDER:
            spec = T.THEMES[tid]
            card = ThemePreviewCard(spec)
            card.setChecked(tid == self._theme_id)
            card.clicked.connect(lambda _checked=False, k=tid: self.apply_theme(k))
            self.theme_card_group.addButton(card)
            self.theme_cards[tid] = card
            theme_row.addWidget(card, 1)
        thl.addLayout(theme_row)

        self.cb_liquid_glass = DiamondCheck("启用液态玻璃视觉效果")
        self.cb_liquid_glass.setToolTip("默认关闭；开启后将切换为半透明折射玻璃卡片与棱镜高光边界，三套主题均实时生效")
        self.cb_liquid_glass.setChecked(self._initial_liquid_glass)
        self.cb_liquid_glass.toggled.connect(self._on_liquid_glass_toggled)
        thl.addWidget(self.cb_liquid_glass)
        lay_visual.addWidget(theme_card)

        motion_card = OrnateCard(notch=False, alpha=170, variant="silver")
        mvl = QVBoxLayout(motion_card)
        mvl.setContentsMargins(20, 14, 20, 14)
        mvl.setSpacing(10)
        mvl.addWidget(_label("动效风格、悬浮日志与系统托盘", "serif", 11.2, T.GOLD_HI, bold=True))

        row_tr = QHBoxLayout()
        row_tr.setSpacing(12)
        row_tr.addWidget(_label("页面切换动效风格", "sans", 9.2, T.IVORY))
        self.combo_transition_style = QComboBox()
        self.combo_transition_style.setMinimumWidth(290)
        self.combo_transition_style.setToolTip("控制主导航纵向切页、设置/玩法横向切页、侧边栏指示条与抽屉的过渡风格")
        for tr_key, tr_lbl in TRANSITION_STYLES:
            self.combo_transition_style.addItem(tr_lbl, tr_key)
        tr_idx = self.combo_transition_style.findData(self._transition_style)
        if tr_idx >= 0:
            self.combo_transition_style.setCurrentIndex(tr_idx)
        self.combo_transition_style.currentIndexChanged.connect(self._on_transition_style_changed)
        row_tr.addWidget(self.combo_transition_style)
        row_tr.addStretch(1)
        mvl.addLayout(row_tr)

        row_log_ov = QHBoxLayout()
        row_log_ov.setSpacing(12)
        row_log_ov.addWidget(_label("运行期悬浮状态日志", "sans", 9.2, T.IVORY))
        self.combo_log_overlay = QComboBox()
        self.combo_log_overlay.setMinimumWidth(330)
        self.combo_log_overlay.setToolTip(
            "自动运行时在游戏画面内或窗口外沿展示精简高层进度（屏蔽鼠标坐标与底层按键）；\n"
            "内置 Win32 防截屏隐身 + 鼠标穿透，绝不遮挡 OCR 识图或抢占点击。"
        )
        for mode_key, mode_lbl in LOG_OVERLAY_MODES:
            self.combo_log_overlay.addItem(mode_lbl, mode_key)
        oidx = self.combo_log_overlay.findData(self._initial_log_overlay_mode)
        if oidx >= 0:
            self.combo_log_overlay.setCurrentIndex(oidx)
        self.combo_log_overlay.currentIndexChanged.connect(self._on_log_overlay_mode_changed)
        row_log_ov.addWidget(self.combo_log_overlay)
        row_log_ov.addStretch(1)
        mvl.addLayout(row_log_ov)

        self.cb_minimize_to_tray = DiamondCheck("点击窗口关闭按钮时最小化到系统托盘常驻（右键托盘图标可快速出发或退出）")
        self.cb_minimize_to_tray.setToolTip("开启后点右上角 × 会缩进系统托盘持续推算精力回满倒计时；如需彻底关闭请右键托盘图标选择「彻底退出」")
        self.cb_minimize_to_tray.setChecked(self._initial_minimize_to_tray)
        self.cb_minimize_to_tray.toggled.connect(self._on_prefs_changed)
        mvl.addWidget(self.cb_minimize_to_tray)

        self.cb_notify_on_finish = DiamondCheck("任务完成、异常停止或精力临满时，发送桌面通知并温和闪烁任务栏")
        self.cb_notify_on_finish.setToolTip("仅在软件不在前台或常驻托盘时发送系统气泡通知与任务栏闪烁，绝不强抢焦点")
        self.cb_notify_on_finish.setChecked(self._initial_notify_on_finish)
        self.cb_notify_on_finish.toggled.connect(self._on_prefs_changed)
        mvl.addWidget(self.cb_notify_on_finish)

        row_st_warn = QHBoxLayout()
        row_st_warn.setSpacing(12)
        row_st_warn.addWidget(_label("精力溢出前桌面提醒阈值", "sans", 9.2, T.IVORY))
        self.combo_stamina_warn = QComboBox()
        self.combo_stamina_warn.setMinimumWidth(230)
        self.combo_stamina_warn.setToolTip("基于最近一次清体力记录按每 6 分钟 +1 推算；达到阈值时在桌面气泡提醒一次避免精力溢出")
        warn_options = (
            (0, "关闭溢出提醒"),
            (180, "180 / 240（满前约 6 小时）"),
            (200, "200 / 240（满前约 4 小时）"),
            (210, "210 / 240（满前约 3 小时 · 推荐）"),
            (220, "220 / 240（满前约 2 小时）"),
            (230, "230 / 240（满前约 1 小时）"),
            (240, "240 / 240（已回满时提醒）"),
        )
        for val, lbl_txt in warn_options:
            self.combo_stamina_warn.addItem(lbl_txt, val)
        if self.combo_stamina_warn.findData(self._initial_stamina_warn_threshold) < 0:
            self.combo_stamina_warn.addItem(
                f"{self._initial_stamina_warn_threshold} / 240（自定义）",
                self._initial_stamina_warn_threshold,
            )
        widx = self.combo_stamina_warn.findData(self._initial_stamina_warn_threshold)
        if widx >= 0:
            self.combo_stamina_warn.setCurrentIndex(widx)
        self.combo_stamina_warn.currentIndexChanged.connect(self._on_prefs_changed)
        row_st_warn.addWidget(self.combo_stamina_warn)
        row_st_warn.addStretch(1)
        mvl.addLayout(row_st_warn)
        lay_visual.addWidget(motion_card)
        lay_visual.addStretch(1)
        self.settings_tabs_stack.addWidget(tab_visual)

        # ==================== Tab 2：性能与低配 ====================
        tab_perf, lay_perf = self._make_settings_tab_scroll()

        # 轻量只读硬件感知建议条（仅在低配硬件且当前非 low_spec 档时显示，绝不强改用户配置）
        is_low_hw, hw_hint = detect_low_spec_hardware()
        self.low_spec_hint_bar = OrnateCard(notch=False, alpha=175, variant="gold")
        hwl = QHBoxLayout(self.low_spec_hint_bar)
        hwl.setContentsMargins(16, 10, 16, 10)
        hwl.setSpacing(10)
        self.lbl_low_spec_hint = _label(hw_hint or "已启用硬件感知提示", "sans", 8.8, T.GOLD_HI)
        self.lbl_low_spec_hint.setWordWrap(True)
        self.btn_apply_low_spec_hint = GoldButton("一键启用低配极速", primary=True, compact=True)
        self.btn_apply_low_spec_hint.setMinimumWidth(142)
        self.btn_apply_low_spec_hint.clicked.connect(lambda: self.apply_perf_profile("low_spec"))
        hwl.addWidget(self.lbl_low_spec_hint, 1)
        hwl.addWidget(self.btn_apply_low_spec_hint)
        self._hw_is_low_spec = is_low_hw
        self.low_spec_hint_bar.setVisible(is_low_hw and self._perf_config.profile != "low_spec")
        lay_perf.addWidget(self.low_spec_hint_bar)

        perf_card = OrnateCard(notch=False, alpha=170, variant="silver")
        pfl = QVBoxLayout(perf_card)
        pfl.setContentsMargins(20, 15, 20, 15)
        pfl.setSpacing(10)

        p_hdr = QHBoxLayout()
        p_hdr.addWidget(_label("低配电脑无损性能优化（零功能删减铁律）", "serif", 11.2, T.GOLD_HI, bold=True))
        p_hdr.addStretch(1)
        self.lbl_perf_profile_badge = _label("", "mono", 8.6, T.JADE, bold=True)
        p_hdr.addWidget(self.lbl_perf_profile_badge)
        pfl.addLayout(p_hdr)

        perf_desc = _label(
            "所有档位保留 100% 全部日常、城中玩法、防呆与识图功能；战斗 QTE / 希尔伯特子弹时间 / 红藤实时读牌显式豁免降速。\n"
            "仅通过渲染降耗、进程优先级让核、OCR 线程限流、非实时轮询放宽及空闲回收 OCR 内存保护核显与老旧设备流畅运行。",
            "sans",
            8.7,
            T.MIST,
        )
        perf_desc.setWordWrap(True)
        pfl.addWidget(perf_desc)

        # 三档一键预设按钮行
        preset_row = QHBoxLayout()
        preset_row.setSpacing(10)
        self.perf_profile_btns: dict[str, GoldButton] = {}
        preset_tips = {
            "quality": "全动效 + 液态玻璃可用 + 悬浮窗实时刷新 + 雷达 20 FPS",
            "balanced": "推荐默认：平滑动效 + OCR 2 线程 + 悬浮窗 120ms 节流 + 雷达 16 FPS",
            "low_spec": "核显/老机推荐：瞬切零动效 + 关玻璃 + BELOW_NORMAL 优先级 + OCR 1 线程 + 空闲 5 分钟回收 OCR + 雷达 8 FPS + 远程省流",
        }
        for pkey, plbl in PERF_PROFILE_LABELS:
            btn = GoldButton(plbl, primary=(self._perf_config.profile == pkey), compact=True)
            btn.setMinimumWidth(118)
            btn.setToolTip(preset_tips[pkey])
            btn.clicked.connect(lambda _c=False, k=pkey: self.apply_perf_profile(k))
            self.perf_profile_btns[pkey] = btn
            preset_row.addWidget(btn)
        preset_row.addStretch(1)
        self.btn_toggle_perf_adv = GoldButton("高级性能微调 ▾", compact=True)
        self.btn_toggle_perf_adv.setMinimumWidth(124)
        self.btn_toggle_perf_adv.clicked.connect(self._toggle_perf_adv)
        preset_row.addWidget(self.btn_toggle_perf_adv)
        pfl.addLayout(preset_row)

        self.cb_high_performance = DiamondCheck(
            "高配加速：高性能识别模式（4 路并行 OCR / 60fps 捕获 / 极速操作，低配档位会自动关闭）"
        )
        self.cb_high_performance.setToolTip(
            "启用后开启多线程并行 RapidOCR 推理池、60fps WGC 捕获与极速点击/转向节奏，可显著缩短希尔伯特与全局识别延迟；\n"
            "关闭或切换至「低配极速」时将立即释放并行 OCR 线程池以回收内存。"
        )
        self.cb_high_performance.setChecked(self._initial_high_performance_mode)
        self.cb_high_performance.toggled.connect(self._on_high_performance_toggled)
        pfl.addWidget(self.cb_high_performance)
        lay_perf.addWidget(perf_card)

        # 折叠式高级算力/渲染节流细项卡片（微调任意一项自动标记为 custom）
        self.perf_adv_panel = OrnateCard(notch=False, alpha=165, variant="silver")
        adv_l = QVBoxLayout(self.perf_adv_panel)
        adv_l.setContentsMargins(20, 14, 20, 14)
        adv_l.setSpacing(9)
        adv_l.addWidget(_label("高级算力与渲染微调（自定义后档位自动切为 custom）", "serif", 10.6, T.GOLD_HI, bold=True))

        self.cb_perf_disable_anim = DiamondCheck("强制关闭切页 / 侧边栏 / 抽屉动效（瞬切零开销）")
        self.cb_perf_disable_glass = DiamondCheck("关闭液态玻璃与窗口微透明（保持 WindowOpacity=1.0）")
        self.cb_perf_pause_repaint = DiamondCheck("实机运行期间暂停主窗口高频日志富文本重绘（日志照常完整写盘，结束后立现）")
        self.cb_perf_below_normal = DiamondCheck("实机运行期间将本进程调至 BELOW_NORMAL 优先级，CPU 优先让给 UE5 游戏防掉帧")
        self.cb_perf_remote_low_bw = DiamondCheck("手机远程看板开启省流压缩档（5 秒刷新 + 640px 紧凑 JPEG，降低老 CPU 编码开销）")
        for cb in (
            self.cb_perf_disable_anim,
            self.cb_perf_disable_glass,
            self.cb_perf_pause_repaint,
            self.cb_perf_below_normal,
            self.cb_perf_remote_low_bw,
        ):
            cb.toggled.connect(self._on_perf_adv_changed)
            adv_l.addWidget(cb)

        grid_adv = QGridLayout()
        grid_adv.setHorizontalSpacing(14)
        grid_adv.setVerticalSpacing(8)

        grid_adv.addWidget(_label("OCR / OpenCV 线程上限", "sans", 8.9, T.IVORY), 0, 0)
        self.combo_perf_ocr_threads = QComboBox()
        for t_cnt, t_lbl in ((1, "1 线程（低配最省核）"), (2, "2 线程（均衡推荐）"), (3, "3 线程"), (4, "4 线程")):
            self.combo_perf_ocr_threads.addItem(t_lbl, t_cnt)
        self.combo_perf_ocr_threads.currentIndexChanged.connect(self._on_perf_adv_changed)
        grid_adv.addWidget(self.combo_perf_ocr_threads, 0, 1)

        grid_adv.addWidget(_label("非实时轮询倍率（QTE豁免）", "sans", 8.9, T.IVORY), 0, 2)
        self.combo_perf_poll_scale = QComboBox()
        for sc_val, sc_lbl in ((1.0, "1.0x（0.25s 原速）"), (1.3, "1.3x（~0.33s 轻省）"), (1.7, "1.7x（~0.42s 低配推荐）"), (2.0, "2.0x（0.50s 极省）")):
            self.combo_perf_poll_scale.addItem(sc_lbl, sc_val)
        self.combo_perf_poll_scale.currentIndexChanged.connect(self._on_perf_adv_changed)
        grid_adv.addWidget(self.combo_perf_poll_scale, 0, 3)

        grid_adv.addWidget(_label("悬浮日志合帧节流", "sans", 8.9, T.IVORY), 1, 0)
        self.spin_perf_overlay_throttle = QSpinBox()
        self.spin_perf_overlay_throttle.setRange(0, 1000)
        self.spin_perf_overlay_throttle.setSingleStep(40)
        self.spin_perf_overlay_throttle.setSuffix(" ms")
        self.spin_perf_overlay_throttle.setSpecialValueText("0 ms（即时）")
        self.spin_perf_overlay_throttle.valueChanged.connect(self._on_perf_adv_changed)
        grid_adv.addWidget(self.spin_perf_overlay_throttle, 1, 1)

        grid_adv.addWidget(_label("空闲卸载 OCR 释放内存", "sans", 8.9, T.IVORY), 1, 2)
        self.spin_perf_idle_unload = QSpinBox()
        self.spin_perf_idle_unload.setRange(0, 60)
        self.spin_perf_idle_unload.setSuffix(" 分钟")
        self.spin_perf_idle_unload.setSpecialValueText("不卸载")
        self.spin_perf_idle_unload.valueChanged.connect(self._on_perf_adv_changed)
        grid_adv.addWidget(self.spin_perf_idle_unload, 1, 3)

        grid_adv.addWidget(_label("地图雷达推荐帧率档", "sans", 8.9, T.IVORY), 2, 0)
        self.combo_perf_radar_fps = QComboBox()
        for tier_key, (tier_lbl, _iv) in RADAR_FPS_TIERS.items():
            self.combo_perf_radar_fps.addItem(tier_lbl, tier_key)
        self.combo_perf_radar_fps.currentIndexChanged.connect(self._on_perf_adv_changed)
        grid_adv.addWidget(self.combo_perf_radar_fps, 2, 1)

        adv_l.addLayout(grid_adv)
        self.perf_adv_panel.setVisible(False)
        lay_perf.addWidget(self.perf_adv_panel)
        self._sync_perf_widgets_from_config(self._perf_config)
        lay_perf.addStretch(1)
        self.settings_tabs_stack.addWidget(tab_perf)

        # ==================== Tab 3：定时与联动 ====================
        tab_link, lay_link = self._make_settings_tab_scroll()

        sched_card = OrnateCard(notch=False, alpha=170, variant="silver")
        schl = QVBoxLayout(sched_card)
        schl.setContentsMargins(20, 14, 20, 14)
        schl.setSpacing(8)
        schl.addWidget(_label("定时自动运行 & AUTO-MAS 聚合调度", "serif", 11.2, T.GOLD_HI, bold=True))
        row_sch = QHBoxLayout()
        row_sch.setSpacing(10)
        self.lbl_schedule_hint = _label("", "sans", 8.8, T.SILVER)
        self.lbl_schedule_hint.setWordWrap(True)
        self.btn_schedule_task = GoldButton("管理定时计划 / AUTO-MAS", compact=True)
        self.btn_schedule_task.setMinimumWidth(168)
        self.btn_schedule_task.setToolTip("管理每天或每周的自动运行时间、试跑验证，以及一键复制 AUTO-MAS 接入参数")
        self.btn_schedule_task.clicked.connect(self.open_schedule_task_dialog)
        row_sch.addWidget(self.lbl_schedule_hint, 1)
        row_sch.addWidget(self.btn_schedule_task)
        schl.addLayout(row_sch)
        self._refresh_schedule_summary()
        lay_link.addWidget(sched_card)

        notify_card = OrnateCard(notch=False, alpha=170, variant="silver")
        nl = QVBoxLayout(notify_card)
        nl.setContentsMargins(20, 14, 20, 14)
        nl.setSpacing(8)
        nl.addWidget(_label("手机通知提醒（远程战报推送）", "serif", 11.2, T.GOLD_HI, bold=True))
        row_ntf = QHBoxLayout()
        row_ntf.setSpacing(10)
        self.lbl_notifier_summary = _label(self._notifier_config.summary_text(), "sans", 8.8, T.SILVER)
        self.lbl_notifier_summary.setWordWrap(True)
        self.btn_notifier_config = GoldButton("设置手机通知", compact=True)
        self.btn_notifier_config.setMinimumWidth(118)
        self.btn_notifier_config.setToolTip("绑定微信、iPhone Bark、飞书、钉钉或企业微信，在手机接收运行结果")
        self.btn_notifier_config.clicked.connect(self.open_notifier_dialog)
        self.btn_notifier_test = GoldButton("发送测试消息", compact=True)
        self.btn_notifier_test.setMinimumWidth(114)
        self.btn_notifier_test.setToolTip("立即给已启用的接收方式发一条测试通知，确认手机可以收到")
        self.btn_notifier_test.clicked.connect(self.test_remote_notify)
        row_ntf.addWidget(self.lbl_notifier_summary, 1)
        row_ntf.addWidget(self.btn_notifier_config)
        row_ntf.addWidget(self.btn_notifier_test)
        nl.addLayout(row_ntf)
        lay_link.addWidget(notify_card)

        rv_card = OrnateCard(notch=False, alpha=170, variant="silver")
        rvl = QVBoxLayout(rv_card)
        rvl.setContentsMargins(20, 14, 20, 14)
        rvl.setSpacing(8)
        rvl.addWidget(_label("手机远程查看（只读网页看板）", "serif", 11.2, T.GOLD_HI, bold=True))
        row_rv = QHBoxLayout()
        row_rv.setSpacing(10)
        self.lbl_remote_view_summary = _label(
            "未开启 · 开启后可用手机浏览器随时查看实时进度与游戏画面（只读不可操控，左下角 UID 自动遮挡）",
            "sans",
            8.8,
            T.SILVER,
        )
        self.lbl_remote_view_summary.setWordWrap(True)
        self.btn_remote_view = GoldButton("手机远程查看", compact=True)
        self.btn_remote_view.setMinimumWidth(132)
        self.btn_remote_view.setToolTip("开启或管理本地只读手机查看网页与 6 位配对码")
        self.btn_remote_view.clicked.connect(self.open_remote_view_dialog)
        row_rv.addWidget(self.lbl_remote_view_summary, 1)
        row_rv.addWidget(self.btn_remote_view)
        rvl.addLayout(row_rv)
        lay_link.addWidget(rv_card)
        lay_link.addStretch(1)
        self.settings_tabs_stack.addWidget(tab_link)

        # ==================== Tab 4：更新与诊断 ====================
        tab_diag, lay_diag = self._make_settings_tab_scroll()

        update_card = OrnateCard(notch=False, alpha=170, variant="silver")
        ul = QVBoxLayout(update_card)
        ul.setContentsMargins(20, 14, 20, 14)
        ul.setSpacing(9)
        ul.addWidget(_label("版本更新与镜像加速", "serif", 11.2, T.GOLD_HI, bold=True))
        update_row = QHBoxLayout()
        update_row.setSpacing(10)
        self.btn_check_update = GoldButton("检查更新", compact=True)
        self.btn_check_update.setMinimumWidth(104)
        self.btn_check_update.setToolTip("只读查询 GitHub 最新 Release（不上传任何设备或用户信息）")
        self.btn_check_update.clicked.connect(lambda: self.start_update_check(manual=True))
        self.lbl_update_status = _label(f"当前版本 v{__version__}", "sans", 9.0, T.SILVER)
        self.lbl_update_status.setWordWrap(True)
        self.btn_error_codes = GoldButton("错误码速查", compact=True)
        self.btn_error_codes.setMinimumWidth(108)
        self.btn_error_codes.setToolTip(f"对照 SR-xxxx 错误码查询原因与自救步骤：{ERROR_CODES_DOC_URL}")
        self.btn_error_codes.clicked.connect(self.open_error_codes_doc)
        self.btn_open_github = GoldButton("项目主页 (GitHub)", compact=True)
        self.btn_open_github.setMinimumWidth(154)
        self.btn_open_github.setToolTip(f"在默认浏览器打开官方开源仓库：{GITHUB_REPO_URL}")
        self.btn_open_github.clicked.connect(self.open_github_repo_page)
        update_row.addWidget(self.btn_check_update)
        update_row.addWidget(self.lbl_update_status, 1)
        update_row.addWidget(self.btn_error_codes)
        update_row.addWidget(self.btn_open_github)
        ul.addLayout(update_row)

        mirror_row = QHBoxLayout()
        mirror_row.setSpacing(10)
        mirror_row.addWidget(_label("下载加速镜像（选填）", "sans", 8.8, T.MIST))
        self.edit_update_mirror = QLineEdit()
        self.edit_update_mirror.setPlaceholderText(
            "可选 HTTPS 加速前缀或模板，例如 https://your-mirror.example.com/（留空自动多源回退，强制校验 SHA-256）"
        )
        self.edit_update_mirror.setText(self._initial_update_mirror_url)
        self.edit_update_mirror.setClearButtonEnabled(True)
        self.edit_update_mirror.editingFinished.connect(self._on_update_mirror_edited)
        mirror_row.addWidget(self.edit_update_mirror, 1)
        ul.addLayout(mirror_row)
        lay_diag.addWidget(update_card)

        diag_card = OrnateCard(notch=False, alpha=170, variant="silver")
        dl = QVBoxLayout(diag_card)
        dl.setContentsMargins(20, 14, 20, 14)
        dl.setSpacing(10)
        dl.addWidget(_label("数据备份与傻瓜式排障诊断", "serif", 11.2, T.GOLD_HI, bold=True))
        dl.addWidget(
            _label(
                "导出脱敏诊断包会自动剔除 notifier.json、AI API Key、UID 与 Windows 用户名路径，仅保留体检报告、脱敏日志与已遮挡 UID 的最近快照。",
                "sans",
                8.6,
                T.MIST,
            )
        )
        diag_row = QHBoxLayout()
        diag_row.setSpacing(8)
        btn_s_env = GoldButton("一键环境体检", compact=True)
        btn_s_env.clicked.connect(self.open_environment_check_dialog)
        btn_s_bundle = GoldButton("一键导出诊断包", primary=True, compact=True)
        btn_s_bundle.clicked.connect(lambda: self.export_diagnostic_bundle_ui())
        btn_s_backup = GoldButton("一键备份 data/", compact=True)
        btn_s_backup.clicked.connect(self.prompt_backup_data)
        btn_s_restore = GoldButton("还原备份", compact=True)
        btn_s_restore.clicked.connect(self.prompt_restore_data)
        btn_s_disc = GoldButton("查看免责声明", compact=True)
        btn_s_disc.clicked.connect(lambda: self.show_disclaimer_dialog(startup=False))
        for b in (btn_s_env, btn_s_bundle, btn_s_backup, btn_s_restore, btn_s_disc):
            diag_row.addWidget(b)
        diag_row.addStretch(1)
        dl.addLayout(diag_row)
        lay_diag.addWidget(diag_card)
        lay_diag.addStretch(1)
        self.settings_tabs_stack.addWidget(tab_diag)

        self._sync_sub_q_checks()
        self._loading_prefs = False
        self._sync_stamina_card_copy()
        return outer

    def _build_dossier(self) -> QWidget:
        page, lay = self._page()
        lay.addWidget(SectionHeader("行动卷宗", "Dossier", "完整识别与动作记录；按每 6 分钟恢复 1 点实时推算精力回满时刻"))
        stats_row = QHBoxLayout()
        stats_row.setSpacing(12)
        self.tile_stamina_now = StatusTile("STAMINA", "预估当前精力")
        self.tile_stamina_full = StatusTile("RECOVERY", "体力回满倒计时")
        self.tile_ledger_streak = StatusTile("STREAK", "连续完成天数")
        for t in (self.tile_stamina_now, self.tile_stamina_full, self.tile_ledger_streak):
            stats_row.addWidget(t, 1)
        lay.addLayout(stats_row)
        self.weekly_chart = WeeklyBarChart()
        lay.addWidget(self.weekly_chart)
        self._ledger_entries = []
        card = OrnateCard(notch=False, alpha=155, variant="silver")
        vl = QVBoxLayout(card)
        vl.setContentsMargins(14, 14, 14, 14)
        self.log_full = QPlainTextEdit()
        self.log_full.setReadOnly(True)
        self.log_full.setMaximumBlockCount(5000)
        vl.addWidget(self.log_full)
        lay.addWidget(card, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_env_check = GoldButton("一键环境体检", compact=True)
        self.btn_env_check.setMinimumWidth(104)
        self.btn_env_check.setToolTip("只读检测管理员权限、系统缩放、启动器路径、游戏窗口 16:9 比例、抓帧与 OCR 引擎")
        self.btn_env_check.clicked.connect(self.open_environment_check_dialog)
        self.btn_copy_diag = GoldButton("复制诊断信息", compact=True)
        self.btn_copy_diag.setMinimumWidth(104)
        self.btn_copy_diag.setToolTip("汇总已脱敏的版本、错误码、分辨率体检、最近失败快照与日志尾部到剪贴板，便于提交 GitHub Issue")
        self.btn_copy_diag.clicked.connect(self.copy_diagnostic_summary)
        self.btn_export_diag_bundle = GoldButton("一键导出诊断包", compact=True)
        self.btn_export_diag_bundle.setMinimumWidth(116)
        self.btn_export_diag_bundle.setToolTip("一键导出脱敏诊断包（.zip），包含环境体检、脱敏日志、最近失败快照与脱敏配置，绝不含推送密钥与 API Key")
        self.btn_export_diag_bundle.clicked.connect(lambda: self.export_diagnostic_bundle_ui())
        self.btn_backup_data = GoldButton("一键备份", compact=True)
        self.btn_backup_data.setMinimumWidth(82)
        self.btn_backup_data.setToolTip("将 data/ 下的排班、预设、雷达进度与账本打包导出为 .zip 备份")
        self.btn_backup_data.clicked.connect(self.prompt_backup_data)
        self.btn_restore_data = GoldButton("还原备份", compact=True)
        self.btn_restore_data.setMinimumWidth(82)
        self.btn_restore_data.setToolTip("从 .zip 备份安全还原 data/（覆盖前自动保留本地自救快照）")
        self.btn_restore_data.clicked.connect(self.prompt_restore_data)
        self.btn_open_diag = GoldButton("打开诊断目录", compact=True)
        self.btn_open_diag.setMinimumWidth(102)
        self.btn_open_diag.clicked.connect(self.open_diagnostics_dir)
        self.btn_open_data = GoldButton("打开数据目录", compact=True)
        self.btn_open_data.setMinimumWidth(102)
        self.btn_open_data.setToolTip("打开 data/ 配置、进度与脱敏运行日志目录（便携版升级时请保留此目录）")
        self.btn_open_data.clicked.connect(self.open_data_dir)
        row.addWidget(self.btn_env_check)
        row.addWidget(self.btn_backup_data)
        row.addWidget(self.btn_restore_data)
        row.addStretch(1)
        row.addWidget(self.btn_copy_diag)
        row.addWidget(self.btn_export_diag_bundle)
        row.addWidget(self.btn_open_diag)
        row.addWidget(self.btn_open_data)
        btn = GoldButton("清空卷宗", compact=True)
        btn.setMinimumWidth(80)
        btn.clicked.connect(lambda: (self.log_full.clear(), self.log_brief.clear()))
        row.addWidget(btn)
        lay.addLayout(row)
        self.refresh_ledger_stats()
        return page

    def _build_settings_center(self) -> QWidget:
        """设置中心：启动器绑定与日常战斗策略（地图雷达设置已收口至「城中玩法 → 地图雷达探索」）。"""
        page, lay = self._page()
        lay.addWidget(SectionHeader(
            "设 置", "Settings",
            "启动器路径与日常战斗策略 · 地图雷达与热键设置请前往「城中玩法 → 地图雷达探索」",
        ))
        self._combat_page = self._build_combat()
        lay.addWidget(self._combat_page, 1)
        return page

    def _build_codex(self) -> QWidget:
        page, lay = self._page()
        lay.addWidget(SectionHeader("侦探守则", "Codex", "新手快速上手指引、安全边界与开源免责声明"))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        il = QVBoxLayout(inner)
        il.setContentsMargins(0, 2, 6, 4)
        il.setSpacing(12)

        for idx, (title, items) in enumerate(_RULES):
            card = OrnateCard(variant="gold" if idx == 0 else "silver", notch=(idx == 0))
            vl = QVBoxLayout(card)
            vl.setContentsMargins(24, 16, 24, 16)
            vl.setSpacing(8)
            vl.addWidget(_label(title, "serif", 12, T.GOLD_HI, bold=True))
            for item in items:
                row = _label(f'<span style="color:{T.GOLD}">◆</span>&nbsp;&nbsp;{html.escape(item)}', "sans", 9.3, T.IVORY)
                row.setTextFormat(Qt.TextFormat.RichText)
                row.setWordWrap(True)
                vl.addWidget(row)
            il.addWidget(card)

        update_card = OrnateCard(notch=False, alpha=165, variant="silver")
        ul = QVBoxLayout(update_card)
        ul.setContentsMargins(24, 14, 24, 14)
        ul.setSpacing(8)
        ul.addWidget(_label("社区资源与版本管理", "serif", 11.5, T.GOLD_HI, bold=True))
        ul.addWidget(
            _label(
                "版本更新检查、加速镜像与一键脱敏诊断包已收纳至「设置 → 更新与诊断」，点击下方按钮可快速前往。",
                "sans",
                8.8,
                T.MIST,
            )
        )
        codex_row = QHBoxLayout()
        codex_row.setSpacing(10)
        btn_go_update = GoldButton("前往更新与诊断 ›", compact=True)
        btn_go_update.setMinimumWidth(148)
        btn_go_update.clicked.connect(lambda: (self._switch_page(_PAGE_SETTINGS), self.settings_tab_bar.setCurrentIndex(4)))
        codex_row.addWidget(btn_go_update)
        codex_row.addStretch(1)
        ul.addLayout(codex_row)
        il.addWidget(update_card)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.btn_download_offline_map = GoldButton("社区地图项目 (第三方)", compact=True)
        self.btn_download_offline_map.setMinimumWidth(182)
        self.btn_download_offline_map.setToolTip(
            f"打开第三方独立开源地图项目页（与本软件无任何合作或授权关系，请遵循原项目数据许可自行准备本地目录）：{OFFLINE_MAP_GITHUB_URL}"
        )
        self.btn_download_offline_map.clicked.connect(self.open_offline_map_download_page)
        self.btn_show_disclaimer = GoldButton("查看免责声明弹窗", compact=True)
        self.btn_show_disclaimer.setMinimumWidth(154)
        self.btn_show_disclaimer.setToolTip("随时重温免责声明，或修改「下次启动不再弹出」选项")
        self.btn_show_disclaimer.clicked.connect(lambda: self.show_disclaimer_dialog(startup=False))
        action_row.addStretch(1)
        action_row.addWidget(self.btn_download_offline_map)
        action_row.addWidget(self.btn_show_disclaimer)
        il.addLayout(action_row)
        il.addStretch(1)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)
        return page

    def open_offline_map_download_page(self) -> bool:
        """在系统默认浏览器中打开第三方独立开源地图项目页（无合作/授权关系）。"""
        opened = bool(QDesktopServices.openUrl(QUrl(OFFLINE_MAP_GITHUB_URL)))
        self._append_log(f"已在默认浏览器打开第三方独立社区地图项目页：{OFFLINE_MAP_GITHUB_URL}")
        return opened

    def open_github_repo_page(self) -> bool:
        """在系统默认浏览器中打开官方 GitHub 项目主页。"""
        opened = bool(QDesktopServices.openUrl(QUrl(GITHUB_REPO_URL)))
        self._append_log(f"已在默认浏览器打开项目主页：{GITHUB_REPO_URL}")
        return opened

    def open_error_codes_doc(self) -> bool:
        """在系统默认浏览器中打开 SR-xxxx 错误代码对照速查手册。"""
        opened = bool(QDesktopServices.openUrl(QUrl(ERROR_CODES_DOC_URL)))
        self._append_log(f"已在默认浏览器打开错误代码速查手册：{ERROR_CODES_DOC_URL}")
        return opened

    def open_update_release_page(self) -> bool:
        """在系统默认浏览器中打开最新版 GitHub Release 下载页。"""
        url = (
            self._pending_update.release_url
            if self._pending_update is not None and self._pending_update.release_url
            else GITHUB_RELEASES_URL
        )
        opened = bool(QDesktopServices.openUrl(QUrl(url)))
        self._append_log(f"已在默认浏览器打开发行下载页：{url}")
        return opened

    def _open_local_folder(self, folder: Path) -> bool:
        target = Path(folder)
        target.mkdir(parents=True, exist_ok=True)
        return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve()))))

    def open_update_dialog(self) -> bool:
        """打开软件内校验下载与覆盖安装弹窗（仅由用户主动点击触发）。"""
        if self._pending_update is None or not self._pending_update.has_update:
            return self.open_update_release_page()
        if self._is_running():
            show_info(
                self,
                "任务运行中",
                "当前正在执行自动化任务，请先按 F8 或点击「停止」后再执行更新。",
            )
            return False
        mode = detect_install_mode(APP_ROOT)
        custom_mirror = (
            normalize_mirror_template(self.edit_update_mirror.text())
            if hasattr(self, "edit_update_mirror")
            else self._initial_update_mirror_url
        )
        dlg = UpdateDownloadDialog(
            self._pending_update,
            install_mode=mode,
            app_root=APP_ROOT,
            data_dir=self._prefs_path.parent if hasattr(self, "_prefs_path") else DATA_DIR,
            custom_mirror=custom_mirror,
            on_open_release=self.open_update_release_page,
            on_open_folder=self._open_local_folder,
            on_log=self._append_log,
            on_ready_to_quit=self.quit_application,
            parent=self,
        )
        return dlg.exec() == int(QDialog.DialogCode.Accepted)

    def _on_update_mirror_edited(self) -> None:
        if not hasattr(self, "edit_update_mirror"):
            return
        raw = self.edit_update_mirror.text().strip()
        norm = normalize_mirror_template(raw)
        if raw and not norm:
            self.lbl_update_status.setText("加速镜像需以 https:// 开头且不含空格（已忽略无效输入）")
            self.lbl_update_status.setStyleSheet(f"color:{T.AMBER}; background: transparent;")
        self.edit_update_mirror.blockSignals(True)
        self.edit_update_mirror.setText(norm)
        self.edit_update_mirror.blockSignals(False)
        self._on_prefs_changed()

    def ignore_pending_update(self) -> None:
        """忽略当前提示的新版本并持久化至 launcher_prefs.json。"""
        if self._pending_update is not None and self._pending_update.latest_version:
            self._ignored_update_version = normalize_version_tag(self._pending_update.latest_version)
            self._on_prefs_changed()
        self._set_update_banner_visible(False)

    def _start_silent_update_check(self) -> None:
        self.start_update_check(manual=False)

    def start_update_check(self, *, manual: bool = False) -> bool:
        """在后台守护线程只读检查 GitHub 最新版本，绝不阻塞主界面。"""
        if self._update_checking:
            return False
        self._update_checking = True
        if manual and hasattr(self, "btn_check_update"):
            self.btn_check_update.setEnabled(False)
            self.lbl_update_status.setText("正在检查更新…")
            self.lbl_update_status.setStyleSheet(f"color:{T.SILVER}; background: transparent;")

        def _worker() -> None:
            res = check_for_updates(__version__)
            try:
                self._bridge.update_checked.emit(res, manual)
            except RuntimeError:
                pass

        threading.Thread(target=_worker, name="svhp-update-check", daemon=True).start()
        return True

    def _on_update_checked(self, result: UpdateCheckResult, manual: bool) -> None:
        self._update_checking = False
        if hasattr(self, "btn_check_update"):
            self.btn_check_update.setEnabled(True)

        if not result.ok:
            if manual and hasattr(self, "lbl_update_status"):
                self.lbl_update_status.setText("当前无法连接 GitHub，请稍后重试")
                self.lbl_update_status.setStyleSheet(f"color:{T.AMBER}; background: transparent;")
            return

        if result.has_update and result.latest_version:
            tag_disp = format_version_tag(result.latest_version) or result.latest_version
            norm_latest = normalize_version_tag(result.latest_version)
            strong = is_strongly_recommended_update(result)
            self._pending_update = result
            if manual and hasattr(self, "lbl_update_status"):
                self.lbl_update_status.setText(
                    f"发现重要更新 {tag_disp}（建议升级）" if strong else f"发现新版本 {tag_disp}"
                )
                self.lbl_update_status.setStyleSheet(
                    f"color:{T.AMBER if strong else T.GOLD_HI}; background: transparent;"
                )
            if hasattr(self, "btn_update_ignore"):
                self.btn_update_ignore.setVisible(not strong)
            if strong or manual or norm_latest != normalize_version_tag(self._ignored_update_version):
                mode = detect_install_mode(APP_ROOT)
                tip = (
                    "支持软件内校验下载并覆盖更新"
                    if mode in ("installer", "portable")
                    else "可查看更新日志或前往 GitHub Release 下载"
                )
                if strong:
                    min_disp = format_version_tag(result.min_recommended_version) or tag_disp
                    self.lbl_update_banner.setText(
                        f'<span style="color:{T.AMBER};font-weight:bold">⚠ 重要更新推荐 {html.escape(tag_disp)}</span>'
                        f'&nbsp;&nbsp;<span style="color:{T.IVORY}">当前 v{html.escape(__version__)} 低于建议最低版本 {html.escape(min_disp)} · {tip}</span>'
                    )
                else:
                    self.lbl_update_banner.setText(
                        f'<span style="color:{T.GOLD_HI};font-weight:bold">◆ 发现新版本 {html.escape(tag_disp)}</span>'
                        f'&nbsp;&nbsp;<span style="color:{T.SILVER}">当前 v{html.escape(__version__)} · {tip}</span>'
                    )
                self.update_banner.setToolTip(result.summary or f"前往 {result.release_url or GITHUB_RELEASES_URL}")
                self._set_update_banner_visible(True)
                # 重要更新在交互式桌面启动时主动弹出更新窗提醒（无人值守自动运行/离线测试绝不阻塞）
                if (
                    strong
                    and not manual
                    and not self._cli_run_active
                    and not getattr(self._launch_options, "is_auto_run", False)
                    and self.isVisible()
                    and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
                    and not getattr(self, "_strong_update_prompted", False)
                ):
                    self._strong_update_prompted = True
                    QTimer.singleShot(250, self, self.open_update_dialog)
            return

        if manual and hasattr(self, "lbl_update_status"):
            self.lbl_update_status.setText(f"已是最新版本 v{__version__}")
            self.lbl_update_status.setStyleSheet(f"color:{T.JADE}; background: transparent;")

    def show_disclaimer_dialog(self, *, startup: bool = False) -> bool:
        """弹出免责声明窗口；返回 True 表示用户同意进入/继续，False 表示拒绝退出。"""
        dlg = DisclaimerDialog(skip_checked=self._skip_disclaimer, parent=self)
        if not startup:
            dlg.btn_exit.setText("关 闭")
            dlg.btn_accept.setText("保 存 确 认")
        accepted = dlg.exec() == int(QDialog.DialogCode.Accepted)
        if accepted:
            self._skip_disclaimer = dlg.dont_show_again
            self._on_prefs_changed()
            return True
        return False

    # ---------- 状态与交互 ----------
    def _sync_idle_power_mode(self) -> None:
        """窗口隐藏/最小化或低配运行减绘期间降低后台轮询频率并暂停装饰呼吸灯，切回前台立刻恢复。"""
        active_ui = self.isVisible() and not self.isMinimized()
        pause_anim = (not active_ui) or (
            self._is_running() and self._perf_config.pause_ui_repaint_while_running
        )
        if hasattr(self, "_timer"):
            target_ms = 2500 if active_ui else 15000
            if self._timer.interval() != target_ms:
                self._timer.setInterval(target_ms)
        if hasattr(self, "step_cards"):
            for card in self.step_cards.values():
                if hasattr(card, "set_animation_paused"):
                    card.set_animation_paused(pause_anim)
        if active_ui and not self._is_running():
            self._flush_deferred_logs()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_idle_power_mode()
        if not self._update_check_scheduled:
            self._update_check_scheduled = True
            self._update_timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._sync_idle_power_mode()

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self._sync_idle_power_mode()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "config_drawer"):
            self.config_drawer.sync_to_parent()
        if hasattr(self, "_grip"):
            root = self.centralWidget()
            self._grip.move(root.width() - self._grip.width() - 2, root.height() - self._grip.height() - 2)
        if (
            not self._loading_prefs
            and self.isVisible()
            and not self.isMaximized()
            and not self.isMinimized()
            and hasattr(self, "_resize_save_timer")
        ):
            self._saved_window_w = self.width()
            self._saved_window_h = self.height()
            self._resize_save_timer.start()

    def _persist_window_geometry(self) -> None:
        if self.isMaximized() or self.isMinimized():
            return
        self._saved_window_w = self.width()
        self._saved_window_h = self.height()
        self._on_prefs_changed()

    def selected_step_ids(self) -> list[str]:
        return [s.id for s in DAILY_STEPS if self.step_cards[s.id].isChecked()]

    def selected_pipeline_items(self) -> list[PipelineItem]:
        if hasattr(self, "pipeline_panel"):
            return self.pipeline_panel.enabled_items()
        return []

    def _update_pipeline_footer(self) -> None:
        if not hasattr(self, "lbl_pipeline_run_hint") or not hasattr(self, "pipeline_panel"):
            return
        prof = self.pipeline_panel.active_profile()
        enabled_n = len(prof.enabled_items())
        total_n = len(prof.items)
        post_lbl = post_run_action_label(self.selected_post_run_action())
        self.lbl_pipeline_run_hint.setText(
            f"当前方案：{prof.name}（已选 {enabled_n} / {total_n} 项 · 完成后按今日行程收尾：{post_lbl}）"
        )

    def _on_pipeline_changed(self) -> None:
        self._update_pipeline_footer()

    def selected_stamina_target(self) -> str:
        return str(self.combo_stamina.currentData() or DEFAULT_STAMINA_TARGET)

    def selected_combat_config(self) -> CombatConfig:
        main_slot = int(self.combo_main_slot.currentData() or 1)
        sub_slots = tuple(
            slot for slot in (1, 2, 3, 4)
            if slot != main_slot and self.sub_q_checks[slot].isChecked()
        )
        return normalize_combat_config(CombatConfig(
            mode=str(self.combo_combat_mode.currentData() or "auto"),
            main_slot=main_slot,
            sub_q_slots=sub_slots,
            sub_q_interval_s=float(self.spin_sub_q_interval.value()),
            auto_defend=self.cb_auto_defend.isChecked(),
            reward_timeout_s=float(self.spin_reward_timeout.value()),
            claim_mode=str(self.combo_claim_mode.currentData() or "double"),
            stage_tier=int(self.combo_stage_tier.currentData() or 0) if hasattr(self, "combo_stage_tier") else 0,
            auto_night_time=self.cb_auto_night_time.isChecked() if hasattr(self, "cb_auto_night_time") else True,
        ))

    def _sync_gift_buy_widgets(self) -> None:
        if not hasattr(self, "cb_gift_auto_buy"):
            return
        on = bool(self.cb_gift_auto_buy.isChecked())
        self.combo_gift_buy_prio.setEnabled(on)
        self.spin_gift_reserve.setEnabled(on)
        self.spin_gift_limit.setEnabled(on)

    def _on_gift_buy_toggled(self) -> None:
        self._sync_gift_buy_widgets()
        self._on_prefs_changed()

    def selected_gift_config(self) -> GiftConfig:
        if not hasattr(self, "spin_gift_people"):
            return self._initial_gift
        return normalize_gift_config(
            GiftConfig(
                max_people=int(self.spin_gift_people.value()),
                each_count=int(self.spin_gift_each.value()),
                allow_normal_gift=bool(self.cb_gift_allow_normal.isChecked()),
                target_names=parse_name_list(self.edit_gift_targets.text()),
                skip_names=parse_name_list(self.edit_gift_skips.text()),
                skip_max_level=self._initial_gift.skip_max_level,
                wait_settlement=self._initial_gift.wait_settlement,
                auto_buy=bool(self.cb_gift_auto_buy.isChecked()) if hasattr(self, "cb_gift_auto_buy") else self._initial_gift.auto_buy,
                buy_priority=str(self.combo_gift_buy_prio.currentData() or "best") if hasattr(self, "combo_gift_buy_prio") else self._initial_gift.buy_priority,
                coin_reserve=int(self.spin_gift_reserve.value()) if hasattr(self, "spin_gift_reserve") else self._initial_gift.coin_reserve,
                coin_limit=int(self.spin_gift_limit.value()) if hasattr(self, "spin_gift_limit") else self._initial_gift.coin_limit,
            )
        )

    def selected_stamina_queue(self) -> tuple[StaminaPlanItem, ...]:
        if not hasattr(self, "queue_spins"):
            return ()
        items = [
            StaminaPlanItem(name, int(self.queue_spins[name].value()))
            for name in self._queue_order
            if name in self.queue_spins and int(self.queue_spins[name].value()) > 0
        ]
        return normalize_stamina_queue(items)

    def selected_daily_reset_hour(self) -> int:
        if hasattr(self, "combo_daily_reset_hour"):
            return normalize_daily_reset_hour(self.combo_daily_reset_hour.currentData())
        return normalize_daily_reset_hour(self._initial_daily_reset_hour)

    def is_weekly_schedule_enabled(self) -> bool:
        if hasattr(self, "cb_weekly_schedule"):
            return self.cb_weekly_schedule.isChecked()
        return bool(self._initial_weekly_enabled)

    def resolve_weekly_status(
        self,
        *,
        now: datetime | None = None,
    ) -> tuple[tuple[StaminaPlanItem, ...], str, str, str]:
        """解析当前周历排班状态（不修改界面状态，供运行时与 UI 状态条共用）。"""
        fallback = self.selected_stamina_queue() if self._weekly_manual_override else (
            self._manual_stamina_queue or self.selected_stamina_queue()
        )
        return resolve_weekly_stamina_queue(
            self._weekly_preset_map,
            self._stamina_presets,
            fallback,
            enabled=self.is_weekly_schedule_enabled(),
            now=now,
            reset_hour=self.selected_daily_reset_hour(),
            manual_override=self._weekly_manual_override,
        )

    def effective_stamina_queue(self, *, now: datetime | None = None) -> tuple[StaminaPlanItem, ...]:
        """返回当前实际用于执行与 Pipeline 跟随的历练排班队列。"""
        if not hasattr(self, "cb_stamina_schedule") or not self.cb_stamina_schedule.isChecked():
            return ()
        if not self.is_weekly_schedule_enabled() or self._weekly_manual_override:
            return self.selected_stamina_queue()
        queue, _pname, _wday, _src = self.resolve_weekly_status(now=now)
        return queue or self.selected_stamina_queue()

    def _on_high_performance_toggled(self, enabled: bool) -> None:
        high = bool(enabled)
        set_performance_mode(high)
        if not high:
            release_default_ocr_pool()
            apply_perf_to_ocr(self._perf_config.ocr_threads)
        self._on_prefs_changed()
        self._append_log(
            "已切换为「高性能识别模式」（多线程并行 OCR / 60fps 捕获 / 极速界面判定与操作）。"
            if high
            else "已关闭「高性能识别模式」并释放并行 OCR 池，恢复当前性能档位线程上限。"
        )

    def _on_liquid_glass_toggled(self, enabled: bool) -> None:
        glass = bool(enabled)
        T.set_liquid_glass(glass)
        self.setStyleSheet(T.stylesheet(liquid_glass=glass, theme_id=self._theme_id))
        self.setWindowOpacity(0.96 if glass else 1.0)
        if hasattr(self, "_root_backdrop"):
            self._root_backdrop.invalidate_cache()
        if hasattr(self, "_log_overlay") and self._log_overlay is not None:
            self._log_overlay.update()
        # 触发窗口与全部子控件即时重绘，零重启无缝切换材质
        self.update()
        for child in self.findChildren(QWidget):
            refresh_fn = getattr(child, "refresh_theme", None)
            if callable(refresh_fn):
                try:
                    refresh_fn()
                except Exception:
                    pass
            child.update()
        self._on_prefs_changed()

    def selected_theme_id(self) -> str:
        return T.normalize_theme_id(getattr(self, "_theme_id", T.DEFAULT_THEME_ID))

    def apply_theme(self, theme_id: str, *, save: bool = True) -> None:
        """运行期零重启热切换主题：同步色板 Token、QSS、全树标签/富文本、抽屉、悬浮窗与已开子弹窗。"""
        old_spec = T.current_theme()
        new_id = T.normalize_theme_id(theme_id)
        new_spec = T.set_theme(new_id)
        self._theme_id = new_id

        # 构造旧主题 -> 新主题十六进制色值替换表（用于无损刷新全树 inline style 与富文本）
        token_fields = (
            "gold_hi", "gold", "gold_lo", "ivory", "mist", "silver", "silver_lo",
            "jade", "amber", "crimson", "azure", "royal", "navy", "night", "ink",
            "log_error", "log_warn", "log_section", "log_live", "log_dry",
        )
        hex_map: dict[str, str] = {}
        for fld in token_fields:
            old_v = str(getattr(old_spec, fld)).lower()
            new_v = str(getattr(new_spec, fld))
            if old_v and old_v not in hex_map:
                hex_map[old_v] = new_v

        def _remap_hex_colors(text: str) -> str:
            if not text or "#" not in text or not hex_map:
                return text
            import re

            return re.sub(
                r"#[0-9a-fA-F]{6}",
                lambda m: hex_map.get(m.group(0).lower(), m.group(0)),
                text,
            )

        qss = T.stylesheet(liquid_glass=T.is_liquid_glass(), theme_id=new_id)
        self.setStyleSheet(qss)
        T.apply_app_theme(QApplication.instance(), theme_id=new_id, liquid_glass=T.is_liquid_glass())
        if hasattr(self, "_tray_menu") and self._tray_menu is not None:
            self._apply_tray_menu_style(self._tray_menu)
        if hasattr(self, "_root_backdrop"):
            self._root_backdrop.invalidate_cache()
        if hasattr(self, "_title_bar"):
            self._title_bar.refresh_theme()
        if hasattr(self, "config_drawer"):
            self.config_drawer.refresh_theme()

        # 刷新全部主题预览卡片勾选态
        for tid, card in getattr(self, "theme_cards", {}).items():
            card.blockSignals(True)
            card.setChecked(tid == new_id)
            card.blockSignals(False)
            card.update()

        # 遍历全窗口树刷新带语义 token 或旧十六进制色值的 QLabel（防止浅色主题残留浅底白字）
        for lbl in self.findChildren(QLabel):
            tok = lbl.property("_svhp_color_token")
            if isinstance(tok, str) and tok:
                new_col = getattr(T, tok, "")
                if new_col:
                    lbl.setStyleSheet(f"color:{new_col}; background: transparent;")
            else:
                ss = lbl.styleSheet()
                if ss and "#" in ss:
                    new_ss = _remap_hex_colors(ss)
                    if new_ss != ss:
                        lbl.setStyleSheet(new_ss)
            txt = lbl.text()
            if txt and "color:" in txt and "#" in txt:
                new_txt = _remap_hex_colors(txt)
                if new_txt != txt:
                    lbl.setText(new_txt)

        # 刷新动态状态文字与已打开的悬浮窗 / 子弹窗
        self._sync_simplified_guard_label()
        if hasattr(self, "_log_overlay") and self._log_overlay is not None:
            self._log_overlay.update()
        if self._env_check_dlg is not None and self._env_check_dlg.isVisible():
            self._env_check_dlg.setStyleSheet(qss)
            self._env_check_dlg.update()

        self.update()
        for child in self.findChildren(QWidget):
            refresh_fn = getattr(child, "refresh_theme", None)
            if callable(refresh_fn):
                try:
                    refresh_fn()
                except Exception:
                    pass
            child.update()
        if save and not self._loading_prefs:
            self._on_prefs_changed()

    def selected_transition_style(self) -> str:
        if hasattr(self, "combo_transition_style"):
            return normalize_transition_style(self.combo_transition_style.currentData())
        return normalize_transition_style(getattr(self, "_transition_style", DEFAULT_TRANSITION_STYLE))

    def _on_transition_style_changed(self) -> None:
        style = self.selected_transition_style()
        self._transition_style = style
        set_global_transition_style(style)
        if not self._loading_prefs:
            self._on_prefs_changed()

    def selected_perf_config(self) -> PerfConfig:
        return normalize_perf_config(getattr(self, "_perf_config", PERF_PRESETS["balanced"]))

    def _toggle_perf_adv(self) -> None:
        if not hasattr(self, "perf_adv_panel"):
            return
        vis = not self.perf_adv_panel.isVisible()
        self.perf_adv_panel.setVisible(vis)
        self.btn_toggle_perf_adv.setText("收起高级微调 ▴" if vis else "高级性能微调 ▾")

    def _sync_perf_widgets_from_config(self, cfg: PerfConfig) -> None:
        if not hasattr(self, "cb_perf_disable_anim"):
            return
        prev_loading = self._loading_prefs
        self._loading_prefs = True
        try:
            self.cb_perf_disable_anim.setChecked(cfg.disable_animations)
            self.cb_perf_disable_glass.setChecked(cfg.disable_glass)
            self.cb_perf_pause_repaint.setChecked(cfg.pause_ui_repaint_while_running)
            self.cb_perf_below_normal.setChecked(cfg.below_normal_priority)
            self.cb_perf_remote_low_bw.setChecked(cfg.remote_view_low_bandwidth)
            self.spin_perf_overlay_throttle.setValue(cfg.overlay_throttle_ms)
            self.spin_perf_idle_unload.setValue(cfg.idle_unload_ocr_min)

            ti = self.combo_perf_ocr_threads.findData(cfg.ocr_threads)
            if ti >= 0:
                self.combo_perf_ocr_threads.setCurrentIndex(ti)
            pi = min(
                range(self.combo_perf_poll_scale.count()),
                key=lambda i: abs(float(self.combo_perf_poll_scale.itemData(i)) - cfg.poll_interval_scale),
            )
            self.combo_perf_poll_scale.setCurrentIndex(pi)
            ri = self.combo_perf_radar_fps.findData(cfg.radar_fps_tier)
            if ri >= 0:
                self.combo_perf_radar_fps.setCurrentIndex(ri)

            name_map = dict(PERF_PROFILE_LABELS)
            name_map["custom"] = "自定义微调"
            self.lbl_perf_profile_badge.setText(f"当前档位：{name_map.get(cfg.profile, cfg.profile)} ({cfg.profile})")
            for pkey, btn in getattr(self, "perf_profile_btns", {}).items():
                btn.primary = pkey == cfg.profile
                btn.update()
            if hasattr(self, "low_spec_hint_bar"):
                self.low_spec_hint_bar.setVisible(bool(getattr(self, "_hw_is_low_spec", False)) and cfg.profile != "low_spec")
        finally:
            self._loading_prefs = prev_loading

    def apply_perf_profile(self, profile: str, *, save: bool = True) -> PerfConfig:
        """一键套用三档性能预设（quality / balanced / low_spec）并即时下发生效。"""
        cfg = perf_preset(profile)
        return self.apply_perf_config(cfg, save=save)

    def apply_perf_config(self, cfg: PerfConfig, *, save: bool = True) -> PerfConfig:
        """即时应用性能配置（零功能删减：同步渲染、动效、悬浮窗节流、OCR 线程、空闲回收、远程省流与雷达帧率）。"""
        norm = normalize_perf_config(cfg)
        self._perf_config = norm
        self._sync_perf_widgets_from_config(norm)

        # 1) 动效与液态玻璃联动
        if norm.disable_animations:
            self._transition_style = "none"
            set_global_transition_style("none")
            if hasattr(self, "combo_transition_style"):
                idx = self.combo_transition_style.findData("none")
                if idx >= 0:
                    self.combo_transition_style.blockSignals(True)
                    self.combo_transition_style.setCurrentIndex(idx)
                    self.combo_transition_style.blockSignals(False)
        elif self._transition_style == "none" and norm.profile in ("quality", "balanced"):
            self._transition_style = DEFAULT_TRANSITION_STYLE
            set_global_transition_style(DEFAULT_TRANSITION_STYLE)
            if hasattr(self, "combo_transition_style"):
                idx = self.combo_transition_style.findData(DEFAULT_TRANSITION_STYLE)
                if idx >= 0:
                    self.combo_transition_style.blockSignals(True)
                    self.combo_transition_style.setCurrentIndex(idx)
                    self.combo_transition_style.blockSignals(False)

        if norm.disable_glass and T.is_liquid_glass():
            T.set_liquid_glass(False)
            self.setWindowOpacity(1.0)
            self.setStyleSheet(T.stylesheet(liquid_glass=False, theme_id=self._theme_id))
            if hasattr(self, "cb_liquid_glass"):
                self.cb_liquid_glass.blockSignals(True)
                self.cb_liquid_glass.setChecked(False)
                self.cb_liquid_glass.blockSignals(False)
            if hasattr(self, "_root_backdrop"):
                self._root_backdrop.invalidate_cache()

        # 2) 低配极速自动关闭高配并行 OCR 池，避免抢占核心与常驻内存
        if norm.profile == "low_spec":
            if is_high_performance_mode():
                set_performance_mode(False)
                release_default_ocr_pool()
            if hasattr(self, "cb_high_performance") and self.cb_high_performance.isChecked():
                self.cb_high_performance.blockSignals(True)
                self.cb_high_performance.setChecked(False)
                self.cb_high_performance.blockSignals(False)

        # 3) OCR/OpenCV 线程限流、悬浮窗节流、远程看板省流、雷达推荐帧率
        apply_perf_to_ocr(norm.ocr_threads)
        if hasattr(self, "_log_overlay") and self._log_overlay is not None:
            self._log_overlay.set_throttle_ms(norm.overlay_throttle_ms)
        if hasattr(self, "_remote_view_server") and self._remote_view_server is not None:
            self._remote_view_server.set_low_bandwidth(norm.remote_view_low_bandwidth)
        if hasattr(self, "_activities_page"):
            radar_panel = self._activities_page.get_panel("map_radar")
            if radar_panel is not None and hasattr(radar_panel, "controller"):
                try:
                    radar_panel.controller.radar_fps_tier = norm.radar_fps_tier
                    if hasattr(radar_panel, "combo_radar_fps"):
                        fi = radar_panel.combo_radar_fps.findData(norm.radar_fps_tier)
                        if fi >= 0:
                            radar_panel.combo_radar_fps.blockSignals(True)
                            radar_panel.combo_radar_fps.setCurrentIndex(fi)
                            radar_panel.combo_radar_fps.blockSignals(False)
                except Exception:
                    pass

        self._reschedule_idle_ocr_timer()
        self._sync_idle_power_mode()
        if save and not self._loading_prefs:
            self._on_prefs_changed()
        return norm

    def _on_perf_adv_changed(self) -> None:
        if self._loading_prefs or not hasattr(self, "cb_perf_disable_anim"):
            return
        raw = PerfConfig(
            profile="custom",
            disable_animations=self.cb_perf_disable_anim.isChecked(),
            disable_glass=self.cb_perf_disable_glass.isChecked(),
            pause_ui_repaint_while_running=self.cb_perf_pause_repaint.isChecked(),
            overlay_throttle_ms=int(self.spin_perf_overlay_throttle.value()),
            below_normal_priority=self.cb_perf_below_normal.isChecked(),
            ocr_threads=int(self.combo_perf_ocr_threads.currentData() or 2),
            poll_interval_scale=float(self.combo_perf_poll_scale.currentData() or 1.0),
            idle_unload_ocr_min=int(self.spin_perf_idle_unload.value()),
            radar_fps_tier=str(self.combo_perf_radar_fps.currentData() or "balanced"),
            remote_view_low_bandwidth=self.cb_perf_remote_low_bw.isChecked(),
        )
        self.apply_perf_config(raw, save=True)

    def _reschedule_idle_ocr_timer(self) -> None:
        if not hasattr(self, "_idle_ocr_timer"):
            return
        mins = int(self._perf_config.idle_unload_ocr_min)
        if mins > 0 and not self._is_running():
            self._idle_ocr_timer.start(mins * 60 * 1000)
        else:
            self._idle_ocr_timer.stop()

    def _on_idle_unload_ocr(self) -> None:
        if self._is_running() or int(self._perf_config.idle_unload_ocr_min) <= 0:
            return
        if unload_default_ocr():
            self._append_log("空闲超时已自动卸载 OCR 实例回收内存（下次执行任务将自动秒级重载）。")

    def _flush_deferred_logs(self) -> None:
        if not getattr(self, "_deferred_log_html", None):
            return
        batch = list(self._deferred_log_html)
        self._deferred_log_html.clear()
        for view in (self.log_brief, self.log_full):
            for html_line in batch:
                view.appendHtml(html_line)
            sb = view.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _sync_simplified_guard_label(self) -> None:
        if not hasattr(self, "lbl_simplified_guard"):
            return
        if self._simplified_combat_checked:
            self.lbl_simplified_guard.setText("简化战斗防呆：已核验游戏内简化模式及 5 项辅助开关（后续启动自动跳过）")
            self.lbl_simplified_guard.setStyleSheet(f"color:{T.JADE}; background: transparent;")
            self.btn_recheck_simplified.setEnabled(not self._is_running())
        else:
            self.lbl_simplified_guard.setText("简化战斗防呆：首次运行清体力前将自动进入「设置 → 战斗」核验并开启简化模式与 5 项辅助")
            self.lbl_simplified_guard.setStyleSheet(f"color:{T.GOLD_HI}; background: transparent;")
            self.btn_recheck_simplified.setEnabled(False)

    def _on_simplified_combat_checked(self) -> None:
        self._simplified_combat_checked = True
        self._sync_simplified_guard_label()
        self._on_prefs_changed()

    def _reset_simplified_combat_check(self) -> None:
        if self._is_running():
            return
        self._simplified_combat_checked = False
        self._sync_simplified_guard_label()
        self._on_prefs_changed()
        self._append_log("已重置首次简化战斗防呆标记，下次运行日常时将重新核验游戏内战斗设置。")

    def selected_post_run_action(self) -> str:
        if hasattr(self, "combo_post_action"):
            return normalize_post_run_action(
                self.combo_post_action.currentData(),
                legacy_close_game=self.cb_close_after.isChecked(),
            )
        return "close_game" if self.cb_close_after.isChecked() else "none"

    def selected_stamina_warn_threshold(self) -> int:
        if hasattr(self, "combo_stamina_warn"):
            return normalize_stamina_warn_threshold(self.combo_stamina_warn.currentData())
        return self._initial_stamina_warn_threshold

    def _on_close_after_toggled(self, checked: bool) -> None:
        if hasattr(self, "combo_post_action"):
            cur = str(self.combo_post_action.currentData() or "none")
            target = cur if (checked and cur != "none") else ("close_game" if checked else "none")
            idx = self.combo_post_action.findData(target)
            if idx >= 0 and idx != self.combo_post_action.currentIndex():
                self.combo_post_action.blockSignals(True)
                self.combo_post_action.setCurrentIndex(idx)
                self.combo_post_action.blockSignals(False)
        self._on_prefs_changed()

    def _on_post_action_changed(self) -> None:
        action = self.selected_post_run_action()
        want_close = action != "none"
        if self.cb_close_after.isChecked() != want_close:
            self.cb_close_after.blockSignals(True)
            self.cb_close_after.setChecked(want_close)
            self.cb_close_after.blockSignals(False)
        self._on_prefs_changed()

    def current_prefs(self) -> LauncherPrefs:
        post_action = self.selected_post_run_action()
        weekly_on = self.is_weekly_schedule_enabled()
        # 未手动覆盖且周历命中预设时，持久化保留用户的手动回退排班，不被周历预览覆盖
        if weekly_on and not self._weekly_manual_override:
            _q, _pname, _wday, src = self.resolve_weekly_status()
            saved_queue = self._manual_stamina_queue if src == "weekly_preset" else self.selected_stamina_queue()
        else:
            saved_queue = self.selected_stamina_queue()
        return LauncherPrefs(
            selected_steps=self.selected_step_ids(),
            launcher_path=self._launcher_path,
            close_game_after=post_action != "none",
            stamina_target=self.selected_stamina_target(),
            combat=self.selected_combat_config(),
            gift=self.selected_gift_config(),
            stamina_schedule_enabled=self.cb_stamina_schedule.isChecked() if hasattr(self, "cb_stamina_schedule") else False,
            stamina_queue=saved_queue,
            stamina_presets=normalize_stamina_presets(getattr(self, "_stamina_presets", ())),
            active_stamina_preset=str(getattr(self, "_active_stamina_preset", "") or ""),
            weekly_schedule_enabled=weekly_on,
            weekly_preset_map=normalize_weekly_preset_map(self._weekly_preset_map),
            daily_reset_hour=self.selected_daily_reset_hour(),
            liquid_glass=self.cb_liquid_glass.isChecked() if hasattr(self, "cb_liquid_glass") else self._initial_liquid_glass,
            skip_disclaimer=bool(getattr(self, "_skip_disclaimer", False)),
            simplified_combat_checked=bool(getattr(self, "_simplified_combat_checked", False)),
            ignored_update_version=normalize_version_tag(getattr(self, "_ignored_update_version", "")),
            update_mirror_url=(
                normalize_mirror_template(self.edit_update_mirror.text())
                if hasattr(self, "edit_update_mirror")
                else self._initial_update_mirror_url
            ),
            notify_on_finish=self.cb_notify_on_finish.isChecked() if hasattr(self, "cb_notify_on_finish") else self._initial_notify_on_finish,
            retry_failed_step=self.cb_retry_failed_step.isChecked() if hasattr(self, "cb_retry_failed_step") else self._initial_retry_failed_step,
            post_run_action=post_action,
            minimize_to_tray=self.cb_minimize_to_tray.isChecked() if hasattr(self, "cb_minimize_to_tray") else self._initial_minimize_to_tray,
            stamina_warn_threshold=self.selected_stamina_warn_threshold(),
            log_overlay_mode=self.selected_log_overlay_mode(),
            capture_mode=self.selected_capture_mode(),
            high_performance_mode=(
                self.cb_high_performance.isChecked()
                if hasattr(self, "cb_high_performance")
                else self._initial_high_performance_mode
            ),
            theme_id=self.selected_theme_id(),
            transition_style=self.selected_transition_style(),
            window_width=self._saved_window_w,
            window_height=self._saved_window_h,
            sidebar_collapsed=bool(self._sidebar_collapsed),
            perf=self.selected_perf_config(),
        )

    def selected_capture_mode(self) -> str:
        if hasattr(self, "combo_capture_mode"):
            return normalize_capture_mode(self.combo_capture_mode.currentData())
        return getattr(self, "_initial_capture_mode", DEFAULT_CAPTURE_MODE)

    def _on_capture_mode_changed(self) -> None:
        if not self._loading_prefs and self.selected_capture_mode() == "auto":
            reset_wgc_crash_guard(self._prefs_path.parent)
        self._on_prefs_changed()

    def _preferred_capture_backend(self) -> str:
        return "mss" if self.selected_capture_mode() == "mss" else "wgc"

    def selected_log_overlay_mode(self) -> str:
        if hasattr(self, "combo_log_overlay"):
            return normalize_log_overlay_mode(self.combo_log_overlay.currentData())
        return self._initial_log_overlay_mode

    def _on_log_overlay_mode_changed(self) -> None:
        mode = self.selected_log_overlay_mode()
        if hasattr(self, "_log_overlay") and self._log_overlay is not None:
            self._log_overlay.set_mode(mode)
        self._on_prefs_changed()

    def refresh_ledger_stats(self, *, reload: bool = True) -> None:
        if not hasattr(self, "tile_stamina_full"):
            return
        if reload or not hasattr(self, "_ledger_entries"):
            self._ledger_entries = load_ledger_entries(self._ledger_path, days=30)
        entries = self._ledger_entries
        now = datetime.now()
        rec = estimate_stamina_recovery(entries, now=now)
        if not rec.has_record:
            self.tile_stamina_now.set_value("待记录 · 清体力后推算", T.MIST)
            self.tile_stamina_now.setToolTip("完成一次「历练清体力」后，将按每 6 分钟 +1 自动推算当前精力")
            self.tile_stamina_full.set_value("尚无清体力记录", T.MIST)
            self.tile_stamina_full.setToolTip("完成一次「历练清体力」后显示距离回满 240 精力的剩余时间")
        elif rec.is_full:
            self.tile_stamina_now.set_value(f"{rec.cap} / {rec.cap} · 已回满", T.AMBER)
            self.tile_stamina_full.set_value("已回满 · 建议及时清理", T.AMBER)
            full_tip = (
                f"上次清体力：{rec.recorded_at:%m-%d %H:%M}（剩余约 {rec.recorded_remaining}）\n"
                f"预计已于 {format_full_clock(rec.full_at, now=now)} 回满 {rec.cap}，请及时清理避免溢出"
                if rec.recorded_at and rec.full_at
                else f"精力预计已回满 {rec.cap}，建议及时清理"
            )
            self.tile_stamina_now.setToolTip(full_tip)
            self.tile_stamina_full.setToolTip(full_tip)
        else:
            near_full = rec.estimated_now >= rec.cap - 30
            tone_now = T.AMBER if near_full else T.JADE
            tone_full = T.AMBER if near_full else T.GOLD_HI
            clock_txt = format_full_clock(rec.full_at, now=now) if rec.full_at else ""
            cd_txt = format_countdown_hm(rec.seconds_to_full)
            self.tile_stamina_now.set_value(f"约 {rec.estimated_now} / {rec.cap}", tone_now)
            self.tile_stamina_full.set_value(f"{cd_txt} · {clock_txt}", tone_full)
            tip = (
                f"上次清体力：{rec.recorded_at:%m-%d %H:%M}（剩余约 {rec.recorded_remaining}）\n"
                f"按每 6 分钟恢复 1 点实时推算，预计 {clock_txt} 回满 {rec.cap}"
                if rec.recorded_at
                else f"预计 {clock_txt} 回满 {rec.cap}"
            )
            self.tile_stamina_now.setToolTip(tip)
            self.tile_stamina_full.setToolTip(tip)

        self._check_stamina_overflow_warning(rec, now=now)
        self._update_tray_tooltip(rec)
        if hasattr(self, "lbl_side_stamina_now") and hasattr(self, "lbl_side_stamina_full"):
            self.lbl_side_stamina_now.setText(self.tile_stamina_now.value)
            self.lbl_side_stamina_full.setText(self.tile_stamina_full.value)
        with self._rv_lock:
            self._rv_state["stamina_now"] = self.tile_stamina_now.lbl_val.text() if hasattr(self.tile_stamina_now, "lbl_val") else (
                f"约 {rec.estimated_now} / {rec.cap}" if rec.has_record else "待记录"
            )
            self._rv_state["stamina_full"] = (
                "已回满" if (rec.has_record and rec.is_full)
                else (f"{format_countdown_hm(rec.seconds_to_full)}" if rec.has_record else "尚无记录")
            )

        if reload:
            s = summarize_ledger(entries)
            self.tile_ledger_streak.set_value(
                f"{s.streak_days} 天（近7天活跃 {s.week_days_active} 天）",
                T.JADE if s.streak_days > 0 else T.MIST,
            )
            if hasattr(self, "weekly_chart"):
                self.weekly_chart.set_series(build_7day_series(entries, today=s.today_date))

    def refresh_resume_banner(self) -> None:
        if not hasattr(self, "resume_bar"):
            return
        prog = load_daily_progress(self._progress_path, reset_hour=self.selected_daily_reset_hour())
        done_count = sum(1 for v in prog.steps.values() if v == "done")
        failed_id = last_interrupted_step(prog)
        if not failed_id and done_count == 0:
            self.resume_bar.setVisible(False)
            return
        step_names = {s.id: s.name for s in DAILY_STEPS}
        if failed_id:
            label = step_names.get(failed_id, failed_id)
            self.lbl_resume.setText(f"上次停在「{label}」（今日已完成 {done_count} 项）")
        else:
            self.lbl_resume.setText(f"今日已完成 {done_count} 项日常，可跳过已完成项继续")
        self.resume_bar.setVisible(True)

    def refresh_weekly_progress_bar(self) -> None:
        if not hasattr(self, "weekly_task_checks"):
            return
        rh = self.selected_daily_reset_hour() if hasattr(self, "combo_daily_reset_hour") else DEFAULT_DAILY_RESET_HOUR
        prog = load_weekly_progress(self._weekly_progress_path, reset_hour=rh)
        if hasattr(self, "lbl_weekly_prog_title"):
            done_n = sum(1 for k, _ in WEEKLY_TASK_SPECS if prog.is_done(k))
            self.lbl_weekly_prog_title.setText(f"本周周常 {prog.week_key}（{done_n}/{len(WEEKLY_TASK_SPECS)}）")
        for wk_key, cb in self.weekly_task_checks.items():
            cb.blockSignals(True)
            cb.setChecked(prog.is_done(wk_key))
            cb.blockSignals(False)

    def _on_weekly_task_toggled(self, weekly_key: str, checked: bool) -> None:
        rh = self.selected_daily_reset_hour() if hasattr(self, "combo_daily_reset_hour") else DEFAULT_DAILY_RESET_HOUR
        mark_weekly_task_done(weekly_key, done=bool(checked), path=self._weekly_progress_path, reset_hour=rh)
        self.refresh_weekly_progress_bar()

    def reset_weekly_progress_ui(self) -> None:
        rh = self.selected_daily_reset_hour() if hasattr(self, "combo_daily_reset_hour") else DEFAULT_DAILY_RESET_HOUR
        reset_weekly_progress(self._weekly_progress_path, reset_hour=rh)
        self.refresh_weekly_progress_bar()
        self._append_log("已重置本周周常完成进度。")

    def reset_today_progress(self) -> None:
        if self._is_running():
            return
        reset_daily_progress(self._progress_path, reset_hour=self.selected_daily_reset_hour())
        self.refresh_resume_banner()
        self._append_log("已重置今日断点进度。")

    def open_diagnostics_dir(self) -> None:
        DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(str(DIAGNOSTICS_DIR))  # type: ignore[attr-defined]
        except Exception as exc:
            self._append_log(f"无法打开诊断目录：{exc}", logging.WARNING)

    def open_data_dir(self) -> None:
        """打开本地 data/ 目录（含配置文件、收集进度与 data/logs/ 脱敏日志）。"""
        target = self._prefs_path.parent
        target.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(str(target))  # type: ignore[attr-defined]
        except Exception as exc:
            self._append_log(f"无法打开数据目录：{exc}", logging.WARNING)

    def backup_data_to_zip(self, zip_path: Path) -> tuple[bool, str]:
        """将当前 data/ 配置与进度打包导出为 ZIP 文件，返回 (成功与否, 结果说明)。"""
        try:
            res = export_data_backup(self._prefs_path.parent, Path(zip_path), app_version=__version__)
            msg = f"已导出数据备份至 {res.zip_path.name}（共 {len(res.files)} 个配置文件）。"
            self._append_log(msg)
            return True, msg
        except Exception as exc:  # noqa: BLE001
            msg = f"导出数据备份失败：{exc}"
            self._append_log(msg, logging.ERROR)
            return False, msg

    def prompt_backup_data(self) -> None:
        if self._is_running():
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = str(self._prefs_path.parent / f"SilverRoutine_backup_{stamp}.zip")
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "导出 SilverRoutine 数据备份 (.zip)",
            default_name,
            "ZIP 备份文件 (*.zip)",
        )
        if not chosen:
            return
        ok, msg = self.backup_data_to_zip(Path(chosen))
        if ok:
            show_info(
                self,
                "备份完成",
                f"{msg}\n\n提示：为保护隐私，备份默认不包含远程推送密钥（notifier.json）。",
            )
        else:
            show_warning(self, "备份失败", msg)

    def _reload_after_restore(self) -> None:
        """还原备份后热重载外部副本表、偏好设置、排班预设、Webhook、卷宗统计与断点条。"""
        apply_stamina_target_overrides(self._stamina_override_path)
        prefs = load_launcher_prefs([s.id for s in DAILY_STEPS], self._prefs_path)
        self._loading_prefs = True
        try:
            self._launcher_path = prefs.launcher_path
            self._stamina_presets = list(prefs.stamina_presets)
            self._active_stamina_preset = prefs.active_stamina_preset
            self._manual_stamina_queue = prefs.stamina_queue or DEFAULT_STAMINA_QUEUE
            self._weekly_preset_map = normalize_weekly_preset_map(prefs.weekly_preset_map)
            self._weekly_manual_override = False
            self._skip_disclaimer = bool(prefs.skip_disclaimer)
            self._simplified_combat_checked = bool(prefs.simplified_combat_checked)
            self._ignored_update_version = normalize_version_tag(prefs.ignored_update_version)
            if hasattr(self, "edit_update_mirror"):
                self.edit_update_mirror.setText(normalize_mirror_template(prefs.update_mirror_url))
            for sid, card in self.step_cards.items():
                card.setChecked(sid in prefs.selected_steps)
            gcfg = normalize_gift_config(prefs.gift)
            self._initial_gift = gcfg
            if hasattr(self, "spin_gift_people"):
                self.spin_gift_people.setValue(gcfg.max_people)
                self.spin_gift_each.setValue(gcfg.each_count)
                self.cb_gift_allow_normal.setChecked(gcfg.allow_normal_gift)
                self.edit_gift_targets.setText("、".join(gcfg.target_names))
                self.edit_gift_skips.setText("、".join(gcfg.skip_names))
                self.cb_gift_auto_buy.setChecked(gcfg.auto_buy)
                gp_i = self.combo_gift_buy_prio.findData(gcfg.buy_priority)
                if gp_i >= 0:
                    self.combo_gift_buy_prio.setCurrentIndex(gp_i)
                self.spin_gift_reserve.setValue(gcfg.coin_reserve)
                self.spin_gift_limit.setValue(gcfg.coin_limit)
                self._sync_gift_buy_widgets()
            if hasattr(self, "gift_bar"):
                self.gift_bar.setVisible("gift" in prefs.selected_steps)
            if hasattr(self, "pipeline_panel"):
                self.pipeline_panel.reload_from_disk(legacy_selected_steps=prefs.selected_steps)
            self._refresh_stamina_category_combos(selected_target=prefs.stamina_target)
            self.cb_stamina_schedule.setChecked(bool(prefs.stamina_schedule_enabled))
            self.stamina_queue_bar.setVisible(bool(prefs.stamina_schedule_enabled))
            self._rebuild_queue_items(list(prefs.stamina_queue or DEFAULT_STAMINA_QUEUE))
            self._refresh_stamina_preset_combo()
            if hasattr(self, "cb_weekly_schedule"):
                self.cb_weekly_schedule.setChecked(bool(prefs.weekly_schedule_enabled))
            if hasattr(self, "combo_daily_reset_hour"):
                rh_i = self.combo_daily_reset_hour.findData(normalize_daily_reset_hour(prefs.daily_reset_hour))
                if rh_i >= 0:
                    self.combo_daily_reset_hour.setCurrentIndex(rh_i)
            post_act = normalize_post_run_action(prefs.post_run_action, legacy_close_game=prefs.close_game_after)
            self.cb_close_after.setChecked(post_act != "none")
            pidx = self.combo_post_action.findData(post_act)
            if pidx >= 0:
                self.combo_post_action.setCurrentIndex(pidx)
            if hasattr(self, "cb_retry_failed_step"):
                self.cb_retry_failed_step.setChecked(bool(prefs.retry_failed_step))
            if hasattr(self, "cb_minimize_to_tray"):
                self.cb_minimize_to_tray.setChecked(bool(prefs.minimize_to_tray))
            if hasattr(self, "cb_notify_on_finish"):
                self.cb_notify_on_finish.setChecked(bool(prefs.notify_on_finish))
            if hasattr(self, "combo_stamina_warn"):
                widx = self.combo_stamina_warn.findData(normalize_stamina_warn_threshold(prefs.stamina_warn_threshold))
                if widx >= 0:
                    self.combo_stamina_warn.setCurrentIndex(widx)
            if hasattr(self, "combo_log_overlay"):
                oidx = self.combo_log_overlay.findData(normalize_log_overlay_mode(prefs.log_overlay_mode))
                if oidx >= 0:
                    self.combo_log_overlay.setCurrentIndex(oidx)
                self._log_overlay.set_mode(normalize_log_overlay_mode(prefs.log_overlay_mode))
            if hasattr(self, "combo_capture_mode"):
                cap_mode = normalize_capture_mode(prefs.capture_mode)
                self._initial_capture_mode = cap_mode
                cap_i = self.combo_capture_mode.findData(cap_mode)
                if cap_i >= 0:
                    self.combo_capture_mode.setCurrentIndex(cap_i)
        finally:
            self._loading_prefs = False
        self._update_count()
        if self.cb_stamina_schedule.isChecked() and self.is_weekly_schedule_enabled():
            self._apply_weekly_preset_to_ui(save=False)
        self._refresh_weekly_status_banner()
        self._sync_stamina_card_copy()
        self._notifier_config = load_notifier_config(self._notifier_path)
        self._refresh_notifier_summary()
        self._refresh_schedule_summary()
        self.refresh_resume_banner()
        self.refresh_ledger_stats(reload=True)
        self.refresh_status()

    def restore_data_from_zip(self, zip_path: Path) -> tuple[bool, str]:
        """从指定 ZIP 安全还原 data/ 并热重载界面状态，返回 (成功与否, 结果说明)。"""
        if self._is_running():
            return False, "任务运行期间不可还原数据备份，请先停止当前任务。"
        try:
            res = restore_data_backup(Path(zip_path), self._prefs_path.parent, create_safety_snapshot=True)
            self._reload_after_restore()
            snap_hint = f"（已自动保留还原前快照 {res.snapshot_dir.name}）" if res.snapshot_dir else ""
            msg = f"已安全还原 {len(res.restored_files)} 个配置文件并热重载生效{snap_hint}。"
            self._append_log(msg)
            return True, msg
        except Exception as exc:  # noqa: BLE001
            msg = f"还原数据备份失败：{exc}"
            self._append_log(msg, logging.ERROR)
            return False, msg

    def prompt_restore_data(self) -> None:
        if self._is_running():
            return
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择 SilverRoutine 数据备份文件 (.zip)",
            str(self._prefs_path.parent),
            "ZIP 备份文件 (*.zip)",
        )
        if not chosen:
            return
        inspected = inspect_data_backup(Path(chosen))
        if not inspected.valid:
            show_warning(self, "备份包校验未通过", inspected.error or "无法识别的备份文件。")
            return
        meta_line = ""
        if inspected.app_version or inspected.created_at:
            meta_line = f"备份来源：v{inspected.app_version or '?'} · {inspected.created_at or '未知时间'}\n"
        preview = "\n".join(f"  · {f}" for f in inspected.files[:10])
        if len(inspected.files) > 10:
            preview += f"\n  … 共 {len(inspected.files)} 个文件"
        if not show_confirm(
            self,
            "确认还原数据备份",
            f"{meta_line}即将还原以下配置与进度文件：\n{preview}\n\n"
            "覆盖前系统会自动把当前 data/ 保存为本地快照。是否继续还原？",
            ok_text="确认还原",
            cancel_text="取 消",
            tone="question",
            default_cancel=True,
        ):
            return
        ok, msg = self.restore_data_from_zip(Path(chosen))
        if ok:
            show_info(self, "还原完成", msg)
        else:
            show_warning(self, "还原失败", msg)

    def open_environment_check_dialog(self, *, items: list[EnvCheckItem] | None = None) -> QDialog:
        """执行纯只读一键环境体检并展示结果弹窗（带 SR-xxxx 错误码与修复建议）。"""
        checked = (
            list(items)
            if items is not None
            else run_environment_check(
                launcher_path=self._launcher_path or None,
                capture_mode=self.selected_capture_mode() if hasattr(self, "selected_capture_mode") else "auto",
                perf_profile=self.selected_perf_config().profile,
                theme_id=getattr(self, "_theme_id", "victorian_gold"),
            )
        )
        if self._env_check_dlg is not None:
            try:
                self._env_check_dlg.close()
            except Exception:
                pass
            self._env_check_dlg = None

        dlg, hdr_txt = build_environment_check_dialog(
            self,
            checked,
            on_open_error_codes=self.open_error_codes_doc,
            on_log=self._append_log,
            on_fix_16_9=self.resize_game_window_to_16_9,
            on_recheck=self.open_environment_check_dialog,
        )
        self._env_check_dlg = dlg
        dlg.show()
        self._append_log(f"已完成一键环境体检：{hdr_txt}")
        return dlg

    def copy_diagnostic_summary(self) -> str:
        """生成已脱敏诊断摘要并复制到剪贴板，便于玩家提交 GitHub Issue 反馈。"""
        log_text = self.log_full.toPlainText() if hasattr(self, "log_full") else ""
        summary = build_issue_diagnostic_summary(
            app_version=__version__,
            is_admin_flag=is_admin(),
            windows=find_game_windows(include_minimized=True),
            diagnostics_dir=DIAGNOSTICS_DIR,
            log_tail=log_text,
        )
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(summary)
        self._append_log("已复制脱敏诊断摘要到剪贴板（不含 UID 与用户名路径），可直接粘贴至 GitHub Issue。")
        return summary

    def export_diagnostic_bundle_ui(
        self,
        *,
        output_path: Path | None = None,
        prompt_open: bool = True,
    ) -> Path | None:
        """一键导出脱敏诊断包（.zip），完成后可选在资源管理器中定位该文件。"""
        capture_mode = self.selected_capture_mode() if hasattr(self, "selected_capture_mode") else "auto"
        theme_id = getattr(self, "_theme_id", "victorian_gold")
        logs_dir = getattr(self._session_log, "_dir", None)
        try:
            env_items = run_environment_check(
                launcher_path=self._launcher_path or None,
                capture_mode=capture_mode,
                perf_profile=self.selected_perf_config().profile,
                theme_id=theme_id,
            )
            bundle_path = export_diagnostic_bundle(
                output_path=output_path,
                data_dir=self._prefs_path.parent,
                logs_dir=logs_dir,
                diagnostics_dir=DIAGNOSTICS_DIR,
                env_items=env_items,
                extra_summary={
                    "捕获模式": capture_mode,
                    "性能档位": self.selected_perf_config().profile,
                    "当前主题": theme_id,
                    "液态玻璃": "开启" if T.is_liquid_glass() else "关闭",
                },
            )
        except Exception as exc:  # noqa: BLE001
            self._append_log(f"导出脱敏诊断包失败：{exc}", logging.ERROR)
            if prompt_open and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                show_warning(self, "导出诊断包失败", f"未能生成脱敏诊断包：{exc}")
            return None

        self._append_log(f"已导出脱敏诊断包（不含推送密钥与 API Key）：{bundle_path}")
        if prompt_open and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            if show_confirm(
                self,
                "脱敏诊断包已导出",
                f"已生成脱敏诊断包：\n{bundle_path}\n\n"
                "包内仅含环境体检、脱敏日志、已遮挡 UID 的最近快照及脱敏配置摘要（不含推送密钥与 API Key）。\n"
                "是否在资源管理器中打开并定位该文件？",
                ok_text="打开所在位置",
                cancel_text="稍后再看",
                tone="info",
            ):
                if sys.platform == "win32":
                    import subprocess

                    try:
                        subprocess.Popen(["explorer", f"/select,{bundle_path}"])
                    except OSError:
                        QDesktopServices.openUrl(QUrl.fromLocalFile(str(bundle_path.parent)))
                else:
                    QDesktopServices.openUrl(QUrl.fromLocalFile(str(bundle_path.parent)))
        return bundle_path

    def _sync_sub_q_checks(self) -> None:
        main_slot = int(self.combo_main_slot.currentData() or 1)
        for slot, cb in self.sub_q_checks.items():
            is_main = slot == main_slot
            cb.setEnabled(not is_main and not self._is_running())
            if is_main and cb.isChecked():
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(False)

    def _on_main_slot_changed(self) -> None:
        self._sync_sub_q_checks()
        self._on_prefs_changed()

    def _populate_stamina_combo(self, combo: QComboBox, category: str, *, selected: str | None = None) -> None:
        combo.blockSignals(True)
        combo.clear()
        cats = list_stamina_categories()
        specs = stamina_targets_by_category(category) or stamina_targets_by_category(cats[0])
        for spec in specs:
            short_desc = spec.desc.split("（")[0]
            if spec.single_cost != 30:
                label = f"{spec.name} · {spec.single_cost}精力"
            else:
                label = f"{spec.name} · {short_desc}"
            combo.addItem(label, spec.name)
        if selected is not None:
            idx = combo.findData(selected)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _refresh_stamina_category_combos(self, *, selected_target: str | None = None) -> None:
        """根据当前动态分类表重建主目标与排班选择器的两级下拉框（支持外部热覆盖新增分类）。"""
        cats = list_stamina_categories()
        cur_target = selected_target or self.selected_stamina_target()
        spec = resolve_stamina_target(cur_target)

        self.combo_stamina_cat.blockSignals(True)
        self.combo_stamina_cat.clear()
        for cat in cats:
            self.combo_stamina_cat.addItem(cat, cat)
        cidx = self.combo_stamina_cat.findData(spec.category)
        self.combo_stamina_cat.setCurrentIndex(cidx if cidx >= 0 else 0)
        self.combo_stamina_cat.blockSignals(False)
        self._populate_stamina_combo(self.combo_stamina, spec.category, selected=spec.name)

        prev_qcat = str(self.combo_queue_cat.currentData() or "行装整顿")
        prev_qtarget = str(self.combo_queue_target.currentData() or "")
        self.combo_queue_cat.blockSignals(True)
        self.combo_queue_cat.clear()
        for cat in cats:
            self.combo_queue_cat.addItem(cat, cat)
        qidx = self.combo_queue_cat.findData(prev_qcat)
        self.combo_queue_cat.setCurrentIndex(qidx if qidx >= 0 else 0)
        self.combo_queue_cat.blockSignals(False)
        self._populate_stamina_combo(
            self.combo_queue_target,
            str(self.combo_queue_cat.currentData() or cats[0]),
            selected=prev_qtarget or None,
        )

    def reload_stamina_targets(self) -> tuple[int, int]:
        """热重载外部 data/stamina_targets.json 副本表并刷新下拉框。"""
        replaced, added = apply_stamina_target_overrides(self._stamina_override_path)
        self._refresh_stamina_category_combos()
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.refresh_stamina_targets()
        self._sync_stamina_card_copy()
        if replaced or added:
            self._append_log(f"已热加载外部副本表 stamina_targets.json：覆盖 {replaced} 项，新增 {added} 项。")
        else:
            self._append_log("未检测到外部 data/stamina_targets.json 或无新增条目，当前使用内置 26 副本清单。")
        return (replaced, added)

    def _on_stamina_category_changed(self) -> None:
        cat = str(self.combo_stamina_cat.currentData() or list_stamina_categories()[0])
        self._populate_stamina_combo(self.combo_stamina, cat)
        self._on_stamina_target_changed()

    def set_stamina_target(self, target_name: str) -> None:
        """按副本名称同步切换「历练分类 + 目标副本」两级下拉框。"""
        spec = resolve_stamina_target(target_name)
        self.combo_stamina_cat.blockSignals(True)
        cidx = self.combo_stamina_cat.findData(spec.category)
        if cidx >= 0:
            self.combo_stamina_cat.setCurrentIndex(cidx)
        self.combo_stamina_cat.blockSignals(False)
        self._populate_stamina_combo(self.combo_stamina, spec.category, selected=spec.name)
        self._on_stamina_target_changed()

    def _on_queue_category_changed(self) -> None:
        cat = str(self.combo_queue_cat.currentData() or list_stamina_categories()[0])
        self._populate_stamina_combo(self.combo_queue_target, cat)

    def _refresh_stamina_preset_combo(self) -> None:
        if not hasattr(self, "combo_queue_preset"):
            return
        self.combo_queue_preset.blockSignals(True)
        self.combo_queue_preset.clear()
        self.combo_queue_preset.addItem("选择排班预设…", "")
        for p in self._stamina_presets:
            total_r = sum(it.rounds for it in p.queue)
            self.combo_queue_preset.addItem(f"{p.name}（{len(p.queue)}本/{total_r}轮）", p.name)
        if self._active_stamina_preset:
            idx = self.combo_queue_preset.findData(self._active_stamina_preset)
            if idx >= 0:
                self.combo_queue_preset.setCurrentIndex(idx)
        self.combo_queue_preset.blockSignals(False)
        has_active = bool(self._active_stamina_preset and any(p.name == self._active_stamina_preset for p in self._stamina_presets))
        if hasattr(self, "btn_queue_del_preset"):
            self.btn_queue_del_preset.setEnabled(has_active and not self._is_running())

    def save_stamina_preset(self, name: str) -> bool:
        """将当前排班队列保存为命名预设（同名原地覆盖），并持久化。"""
        clean_name = " ".join(str(name or "").split())[:24].strip()
        queue = self.selected_stamina_queue()
        if not clean_name or not queue:
            return False
        updated = [p for p in self._stamina_presets if p.name != clean_name]
        updated.append(StaminaPreset(name=clean_name, queue=queue))
        self._stamina_presets = list(normalize_stamina_presets(updated))
        self._active_stamina_preset = clean_name
        self._refresh_stamina_preset_combo()
        self._refresh_weekly_status_banner()
        self._on_prefs_changed()
        self._append_log(f"已保存排班预设「{clean_name}」：{format_stamina_queue(queue)}")
        return True

    def apply_stamina_preset(self, name: str, *, mark_manual_override: bool = True) -> bool:
        """按名称套用已保存的排班预设。"""
        if self._is_running():
            return False
        preset = next((p for p in self._stamina_presets if p.name == name), None)
        if preset is None:
            return False
        self._active_stamina_preset = preset.name
        if mark_manual_override and self.is_weekly_schedule_enabled():
            self._weekly_manual_override = True
        self._loading_prefs = True
        self._rebuild_queue_items(list(preset.queue))
        self._refresh_stamina_preset_combo()
        self._loading_prefs = False
        self._manual_stamina_queue = preset.queue
        self._refresh_weekly_status_banner()
        self._on_stamina_target_changed(from_manual_queue=False)
        self._append_log(f"已切换排班预设「{preset.name}」：{format_stamina_queue(preset.queue)}")
        return True

    def delete_stamina_preset(self, name: str) -> bool:
        """删除指定名称的排班预设，自动清理周历映射并持久化。"""
        if self._is_running():
            return False
        before = len(self._stamina_presets)
        self._stamina_presets = [p for p in self._stamina_presets if p.name != name]
        if len(self._stamina_presets) == before:
            return False
        if self._active_stamina_preset == name:
            self._active_stamina_preset = ""
        cleaned_map = cleanup_weekly_preset_map_on_delete(self._weekly_preset_map, name)
        map_changed = cleaned_map != self._weekly_preset_map
        self._weekly_preset_map = cleaned_map
        if map_changed and self.is_weekly_schedule_enabled() and not self._weekly_manual_override:
            self._apply_weekly_preset_to_ui(save=False)
        self._refresh_stamina_preset_combo()
        self._refresh_weekly_status_banner()
        self._on_prefs_changed()
        extra = "（已同步清理周历映射）" if map_changed else ""
        self._append_log(f"已删除排班预设「{name}」{extra}。")
        return True

    def _apply_weekly_preset_to_ui(self, *, save: bool = False, now: datetime | None = None) -> None:
        """按当前周历设置将当日预设同步到队列界面（不标记为临时手动覆盖）。"""
        queue, preset_name, _wday, src = self.resolve_weekly_status(now=now)
        self._loading_prefs = True
        try:
            if src == "weekly_preset" and queue:
                self._active_stamina_preset = preset_name
                self._rebuild_queue_items(list(queue))
            else:
                self._rebuild_queue_items(list(self._manual_stamina_queue or DEFAULT_STAMINA_QUEUE))
            self._refresh_stamina_preset_combo()
        finally:
            self._loading_prefs = False
        self._refresh_weekly_status_banner(now=now)
        self._sync_stamina_card_copy()
        if save:
            save_launcher_prefs(self.current_prefs(), self._prefs_path)

    def _refresh_weekly_status_banner(self, *, now: datetime | None = None) -> None:
        if not hasattr(self, "lbl_weekly_status"):
            return
        weekly_on = self.is_weekly_schedule_enabled()
        self.lbl_weekly_status.setVisible(weekly_on)
        if not weekly_on:
            return
        _q, preset_name, wday, src = self.resolve_weekly_status(now=now)
        zh = WEEKDAY_LABELS_ZH.get(wday, wday)
        rh = self.selected_daily_reset_hour()
        mapped_raw = self._weekly_preset_map.get(wday, "")
        if src == "manual_override":
            base = f"原定「{html.escape(mapped_raw)}」" if mapped_raw else "手动排班"
            self.lbl_weekly_status.setText(
                f"今日按{zh}自动排班（{rh:02d}:00 刷新）：{base} · "
                f'<span style="color:{T.AMBER}">当前为你手动调整的临时排班</span> '
                f'<a href="restore_weekly" style="color:{T.GOLD_HI};text-decoration:underline">（恢复自动排班）</a>'
            )
        elif src == "weekly_preset":
            self.lbl_weekly_status.setText(
                f'<span style="color:{T.JADE}">●</span> 今日按{zh}自动排班（{rh:02d}:00 刷新）：'
                f'已自动选用「<b>{html.escape(preset_name)}</b>」'
            )
        elif src == "fallback_missing":
            self.lbl_weekly_status.setText(
                f'<span style="color:{T.AMBER}">▲</span> 今日按{zh}自动排班（{rh:02d}:00 刷新）：'
                f'原定预设「{html.escape(mapped_raw)}」已被删除，已改用当前手动排班'
            )
        else:
            self.lbl_weekly_status.setText(
                f"今日按{zh}自动排班（{rh:02d}:00 刷新）：未指定预设，沿用当前手动排班"
            )

    def _on_weekly_status_link(self, href: str) -> None:
        if href == "restore_weekly":
            self.restore_weekly_schedule()

    def restore_weekly_schedule(self, *, now: datetime | None = None) -> None:
        """清除当前会话的临时手动覆盖并立即恢复周历排班。"""
        if self._is_running():
            return
        self._weekly_manual_override = False
        self._apply_weekly_preset_to_ui(save=True, now=now)
        self._append_log("已恢复按星期自动切换排班预设。")

    def _on_weekly_schedule_toggled(self, on: bool) -> None:
        self._weekly_manual_override = False
        if on:
            self._apply_weekly_preset_to_ui(save=False)
        else:
            self._loading_prefs = True
            self._rebuild_queue_items(list(self._manual_stamina_queue or DEFAULT_STAMINA_QUEUE))
            self._loading_prefs = False
            self._refresh_weekly_status_banner()
        self._sync_stamina_card_copy()
        self._on_prefs_changed()

    def _on_daily_reset_hour_changed(self) -> None:
        if self.is_weekly_schedule_enabled() and not self._weekly_manual_override:
            self._apply_weekly_preset_to_ui(save=False)
        else:
            self._refresh_weekly_status_banner()
        self.refresh_resume_banner()
        self._on_prefs_changed()

    def open_weekly_schedule_dialog(self) -> bool:
        """打开周一~周日排班预设映射配置弹窗。"""
        if self._is_running():
            return False
        dlg = WeeklyScheduleDialog(
            preset_names=[p.name for p in self._stamina_presets],
            weekly_map=self._weekly_preset_map,
            reset_hour=self.selected_daily_reset_hour(),
            parent=self,
        )
        if dlg.exec() != int(QDialog.DialogCode.Accepted):
            return False
        self._weekly_preset_map = normalize_weekly_preset_map(dlg.result_map())
        self._weekly_manual_override = False
        if self.is_weekly_schedule_enabled():
            self._apply_weekly_preset_to_ui(save=True)
        else:
            self._refresh_weekly_status_banner()
            self._on_prefs_changed()
        self._append_log("已保存周一～周日周历排班映射。")
        return True

    def _on_preset_combo_activated(self, idx: int) -> None:
        name = str(self.combo_queue_preset.itemData(idx) or "")
        if not name:
            self._active_stamina_preset = ""
            self._refresh_stamina_preset_combo()
            self._on_prefs_changed()
            return
        self.apply_stamina_preset(name)

    def _prompt_save_stamina_preset(self) -> None:
        if self._is_running():
            return
        queue = self.selected_stamina_queue()
        if not queue:
            show_info(self, "排班为空", "请先向排班中加入至少 1 个历练副本，再存为预设。")
            return
        default_name = self._active_stamina_preset or f"方案{len(self._stamina_presets) + 1}"
        dlg = PromptTextDialog(
            "保存排班预设",
            "为当前排班命名（如「周一清周本」「日常刷经验」，同名将自动更新）：",
            default_text=default_name,
            placeholder="请输入预设名称（最多 24 字）",
            ok_text="保存预设",
            cancel_text="取 消",
            max_length=24,
            parent=self,
        )
        if dlg.exec() != int(QDialog.DialogCode.Accepted):
            return
        if not self.save_stamina_preset(dlg.value):
            show_warning(self, "保存失败", "预设名称不能为空。")

    def _delete_selected_stamina_preset(self) -> None:
        name = str(self.combo_queue_preset.currentData() or self._active_stamina_preset or "")
        if not name:
            return
        self.delete_stamina_preset(name)

    def _rebuild_queue_items(self, items: Sequence[StaminaPlanItem]) -> None:
        """重建当前排班队列的可编辑条目区（每行 3 项，支持任意 25 个副本自由增删）。"""
        while self._queue_items_grid.count():
            child = self._queue_items_grid.takeAt(0)
            w = child.widget()
            if w is not None:
                w.deleteLater()
        self.queue_spins = {}
        self._queue_remove_btns = []
        self._queue_order = []

        dedup: list[StaminaPlanItem] = []
        seen: set[str] = set()
        for item in normalize_stamina_queue(list(items)):
            if item.target in seen:
                continue
            seen.add(item.target)
            dedup.append(item)

        if not dedup:
            empty_lbl = _label("当前排班为空：请从上方选择分类与副本并点击「+ 加入」，或点击「默认 1-2-1」", "sans", 8.6, T.MIST)
            self._queue_items_grid.addWidget(empty_lbl, 0, 0, 1, 3)
            if hasattr(self, "_queue_items_scroll"):
                self._queue_items_scroll.setFixedHeight(28)
            return

        running = self._is_running()
        for idx, item in enumerate(dedup):
            spec = resolve_stamina_target(item.target)
            cell = QWidget()
            cell.setStyleSheet("background: transparent;")
            cl = QHBoxLayout(cell)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(6)
            name_lbl = _label(spec.name, "sans", 9.0, T.IVORY)
            name_lbl.setToolTip(f"{spec.category} · 单次消耗 {spec.single_cost} 精力")
            cl.addWidget(name_lbl)
            sp = QSpinBox()
            sp.setFixedWidth(84)
            sp.setRange(0, MAX_ROUNDS_SAFE)
            sp.setSuffix(" 轮")
            sp.setValue(int(item.rounds))
            sp.setEnabled(not running)
            sp.valueChanged.connect(lambda _v=0: self._on_stamina_target_changed(from_manual_queue=True))
            self.queue_spins[spec.name] = sp
            self._queue_order.append(spec.name)
            cl.addWidget(sp)
            btn_rm = GoldButton("×", compact=True)
            btn_rm.setFixedWidth(28)
            btn_rm.setToolTip(f"从排班中移除「{spec.name}」")
            btn_rm.setEnabled(not running)
            btn_rm.clicked.connect(lambda _checked=False, tname=spec.name: self.remove_stamina_queue_item(tname))
            self._queue_remove_btns.append(btn_rm)
            cl.addWidget(btn_rm)
            cl.addStretch(1)
            self._queue_items_grid.addWidget(cell, idx // 3, idx % 3)

        if hasattr(self, "_queue_items_scroll"):
            rows = (len(dedup) + 2) // 3
            # 1~2 行自然展示无滚动条；超过 2 行时限高 108px 内部滚动，避免挤占步骤卡空间
            target_h = min(108, rows * 38 + 4)
            self._queue_items_scroll.setFixedHeight(target_h)

    def _on_queue_add_clicked(self) -> None:
        target = str(self.combo_queue_target.currentData() or "")
        rounds = int(self.spin_queue_rounds.value())
        if target:
            self.add_stamina_queue_item(target, rounds)

    def add_stamina_queue_item(self, target_name: str, rounds: int = 1) -> None:
        """向排班队列添加副本（若已存在则累加轮数，上限 MAX_ROUNDS_SAFE）。"""
        if self._is_running():
            return
        spec = resolve_stamina_target(target_name)
        add_r = max(1, min(MAX_ROUNDS_SAFE, int(rounds)))
        if spec.name in self.queue_spins:
            cur_val = int(self.queue_spins[spec.name].value())
            self.queue_spins[spec.name].setValue(min(MAX_ROUNDS_SAFE, cur_val + add_r))
            return
        existing = [
            StaminaPlanItem(name, int(self.queue_spins[name].value()))
            for name in self._queue_order
            if name in self.queue_spins and int(self.queue_spins[name].value()) > 0
        ]
        existing.append(StaminaPlanItem(spec.name, add_r))
        self._loading_prefs = True
        self._rebuild_queue_items(existing)
        self._loading_prefs = False
        self._on_stamina_target_changed(from_manual_queue=True)

    def remove_stamina_queue_item(self, target_name: str) -> None:
        if self._is_running():
            return
        remaining = [
            StaminaPlanItem(name, int(self.queue_spins[name].value()))
            for name in self._queue_order
            if name != target_name and name in self.queue_spins and int(self.queue_spins[name].value()) > 0
        ]
        self._loading_prefs = True
        self._rebuild_queue_items(remaining)
        self._loading_prefs = False
        self._on_stamina_target_changed(from_manual_queue=True)

    def clear_stamina_queue(self) -> None:
        if self._is_running():
            return
        self._loading_prefs = True
        self._rebuild_queue_items(())
        self._loading_prefs = False
        self._on_stamina_target_changed(from_manual_queue=True)

    def _apply_default_queue(self) -> None:
        if self._is_running():
            return
        self._loading_prefs = True
        self._rebuild_queue_items(DEFAULT_STAMINA_QUEUE)
        self._loading_prefs = False
        self._on_stamina_target_changed(from_manual_queue=True)

    def _on_stamina_schedule_toggled(self, on: bool) -> None:
        if hasattr(self, "stamina_queue_bar"):
            self.stamina_queue_bar.setVisible(bool(on))
        if hasattr(self, "combo_stamina_cat"):
            self.combo_stamina_cat.setEnabled(not on and not self._is_running())
        if hasattr(self, "combo_stamina"):
            self.combo_stamina.setEnabled(not on and not self._is_running())
        if on and self.is_weekly_schedule_enabled() and not self._weekly_manual_override:
            self._apply_weekly_preset_to_ui(save=False)
        self._on_stamina_target_changed(from_manual_queue=False)

    def _sync_stamina_card_copy(self) -> None:
        if hasattr(self, "lbl_queue_preview"):
            q_all = self.effective_stamina_queue() if (hasattr(self, "cb_stamina_schedule") and self.cb_stamina_schedule.isChecked()) else self.selected_stamina_queue()
            self.lbl_queue_preview.setText(f"顺序：{format_stamina_queue(q_all)}")
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.refresh_summaries()
        gift_card = self.step_cards.get("gift")
        if gift_card is not None:
            gift_summary = format_gift_config_summary(self.selected_gift_config())
            gift_card.desc = f"同谋赠礼 · {gift_summary}"
            gift_card.setToolTip(f"每日送礼（纯背包，不花古董币）：{gift_summary}")
            gift_card.update()
        card = self.step_cards.get("stamina")
        if card is None:
            return
        sched_on = hasattr(self, "cb_stamina_schedule") and self.cb_stamina_schedule.isChecked()
        queue = self.effective_stamina_queue() if sched_on else ()
        spec = resolve_stamina_target(self.selected_stamina_target())
        if sched_on and queue:
            prefix = "多本排班"
            full_queue_txt = format_stamina_queue(queue)
            if len(queue) <= 2:
                target_txt = full_queue_txt
            else:
                total_rounds = sum(item.rounds for item in queue)
                head_txt = format_stamina_queue(queue[:2])
                target_txt = f"{len(queue)}项共{total_rounds}轮 · {head_txt} 等"
        else:
            prefix = spec.category
            target_txt = spec.name
            full_queue_txt = spec.name
        if hasattr(self, "combo_main_slot"):
            cfg = self.selected_combat_config()
            if not (sched_on and queue) and not spec.allow_double:
                mult_txt = f"单次{spec.single_cost}"
            else:
                mult_txt = "单倍30" if cfg.claim_mode == "single" else "双倍优先"
            tier_seg = f" · {stage_tier_label(cfg.stage_tier)}" if cfg.stage_tier else ""
            card.desc = f"{prefix} · {target_txt} · {combat_mode_label(cfg.mode)} · {mult_txt}{tier_seg}"
            card.setToolTip(
                f"{prefix}：{full_queue_txt} · 领奖：{mult_txt} · 阶级：{stage_tier_label(cfg.stage_tier)} · "
                f"战斗：{combat_mode_label(cfg.mode)} / 主C {cfg.main_slot} 号位"
            )
        else:
            card.desc = f"{prefix} · {target_txt}"
            card.setToolTip(f"{prefix}：{full_queue_txt}")
        card.update()

    def _on_stamina_target_changed(self, *, from_manual_queue: bool = False) -> None:
        if from_manual_queue and not self._loading_prefs:
            self._manual_stamina_queue = self.selected_stamina_queue()
            if self.is_weekly_schedule_enabled():
                self._weekly_manual_override = True
                self._refresh_weekly_status_banner()
        self._sync_stamina_card_copy()
        self._on_prefs_changed()

    def _select_all(self, on: bool) -> None:
        if self._is_running():
            return
        self._loading_prefs = True
        for card in self.step_cards.values():
            card.setChecked(on)
        self._loading_prefs = False
        self._on_prefs_changed()

    def _on_prefs_changed(self) -> None:
        self._update_count()
        self._update_pipeline_footer()
        if hasattr(self, "gift_bar") and "gift" in self.step_cards:
            self.gift_bar.setVisible(self.step_cards["gift"].isChecked())
        if not self._loading_prefs:
            self._sync_stamina_card_copy()
            save_launcher_prefs(self.current_prefs(), self._prefs_path)

    def _update_count(self) -> None:
        self.lbl_count.setText(f"　已选 {len(self.selected_step_ids())} / {len(DAILY_STEPS)} 项")

    def auto_detect_launcher(self) -> None:
        """一键自动探查官方启动器并绑定保存。"""
        if self._is_running():
            return
        found = detect_launcher_path()
        if found is None:
            self._append_log("自动探查未找到官方启动器，请点击「手动选择」指定 Launcher.exe。", logging.WARNING)
            show_info(
                self,
                "未自动探查到启动器",
                "未在注册表、运行中进程或常见目录找到《白银之城》官方启动器。\n"
                "请点击旁边的「手动选择」直接选中 Launcher.exe。",
            )
            return
        self._launcher_path = str(found)
        self._cached_auto_launcher = found
        self._auto_launcher_probe_ts = time.monotonic()
        self._on_prefs_changed()
        self.refresh_status(force_probe=True)
        self._append_log(f"已自动探查并绑定启动器：{found}")

    def pick_launcher_path(self) -> None:
        """手动选择官方启动器（支持选 Launcher.exe 或客户端目录内任意 exe 自动溯源）。"""
        if self._is_running():
            return
        existing = resolve_launcher_path(self._launcher_path or None)
        start_dir = str(existing.parent) if existing is not None else ""
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "手动选择《白银之城》官方启动器（Launcher.exe）",
            start_dir,
            "可执行文件 (*.exe);;所有文件 (*.*)",
        )
        if not chosen:
            return
        normalized = launcher_from_exe_path(chosen) or Path(chosen)
        self._launcher_path = str(normalized)
        self._cached_auto_launcher = normalized
        self._auto_launcher_probe_ts = time.monotonic()
        self._on_prefs_changed()
        self.refresh_status(force_probe=True)
        self._append_log(f"已手动绑定启动器：{normalized}")

    def _resolve_launcher_cached(self, *, force: bool = False) -> Path | None:
        """带缓存的启动器路径解析：避免未手动绑定时每 2 秒扫描全系统进程、注册表与磁盘。"""
        if self._launcher_path:
            # 仅做极轻量文件存在检查；配置失效时才回退节流探测
            direct = launcher_from_exe_path(self._launcher_path)
            if direct is not None and direct.is_file():
                return direct
        now = time.monotonic()
        cached = self._cached_auto_launcher
        if not force and cached is not None and cached.is_file():
            return cached
        if not force and self._auto_launcher_probe_ts > 0.0 and (now - self._auto_launcher_probe_ts) < 60.0:
            return cached if (cached is not None and cached.is_file()) else None
        self._auto_launcher_probe_ts = now
        self._cached_auto_launcher = resolve_launcher_path(self._launcher_path or None)
        return self._cached_auto_launcher

    def _check_logical_day_rollover(self, *, now: datetime | None = None) -> bool:
        """检测常驻期间是否跨过用户设定的逻辑日刷新时刻，跨日时自动翻转周历与断点条。"""
        if self._is_running():
            return False
        cur_day = logical_date_str(now=now, reset_hour=self.selected_daily_reset_hour())
        if cur_day == self._last_logical_day:
            return False
        self._last_logical_day = cur_day
        self._weekly_manual_override = False
        if self.cb_stamina_schedule.isChecked() and self.is_weekly_schedule_enabled():
            self._apply_weekly_preset_to_ui(save=False, now=now)
        else:
            self._refresh_weekly_status_banner(now=now)
        self.refresh_resume_banner()
        self._append_log(f"已跨入新逻辑日（{cur_day}），自动刷新周历排班与今日断点状态。")
        return True

    def refresh_status(self, *, force_probe: bool = False) -> None:
        self._check_logical_day_rollover()
        # 最小化或隐藏至托盘时仅更新精力推算与托盘提示，跳过所有不可见窗口枚举与 UI 刷新
        if not force_probe and (self.isMinimized() or (not self.isVisible() and self._auto_launcher_probe_ts > 0.0)):
            self.refresh_ledger_stats(reload=False)
            return

        admin = is_admin()
        self.tile_admin.set_value("管理员 · 就绪" if admin else "普通用户 · 请提权", T.JADE if admin else T.AMBER)
        self.lbl_side_admin.setText("◇ 管理员权限" if admin else "◇ 普通权限")

        resolved = self._resolve_launcher_cached(force=force_probe)
        if resolved is not None:
            tag = "已绑定" if self._launcher_path else "自动就绪"
            self.tile_launcher.set_value(f"{tag} · {resolved.name}", T.JADE)
            self.tile_launcher.setToolTip(f"当前启动器：{resolved}\n（点击可前往设置页重新绑定）")
            if hasattr(self, "lbl_launcher_path"):
                self.lbl_launcher_path.setText(f"{tag}：{resolved}")
                self.lbl_launcher_path.setStyleSheet(f"color:{T.JADE}; background: transparent;")
        else:
            self.tile_launcher.set_value("未定位 · 点此绑定", T.CRIMSON)
            self.tile_launcher.setToolTip("未探测到启动器，点击前往设置页「自动探查」或「手动选择」")
            if hasattr(self, "lbl_launcher_path"):
                self.lbl_launcher_path.setText("未定位：请点击右侧「自动探查」或「手动选择」绑定 Launcher.exe")
                self.lbl_launcher_path.setStyleSheet(f"color:{T.CRIMSON}; background: transparent;")

        self.refresh_ledger_stats(reload=False)

        # 优先复用已缓存游戏句柄做极轻量查询（~0.03ms），失效时才全系统枚举窗口
        fast_geom = (
            fast_window_geometry(self._cached_game_hwnd)
            if (not force_probe and self._cached_game_hwnd)
            else None
        )
        if fast_geom is not None:
            is_min, is_fg, _rect, _origin, (cw, ch) = fast_geom
        else:
            wins = find_game_windows(include_minimized=True)
            if not wins:
                self._cached_game_hwnd = 0
                self.tile_window.set_value("未启动 · 开始时自动拉起", "#E0A458")
                self.tile_window.setToolTip("未检测到运行中的《白银之城》窗口，点击开始日常时将自动拉起官方启动器。")
                return
            w = wins[0]
            self._cached_game_hwnd = w.hwnd
            is_min, is_fg, cw, ch = w.is_minimized, w.is_foreground, w.client_width, w.client_height

        if is_min:
            self.tile_window.set_value("已最小化 · 开始时自动恢复", "#E0A458")
            self.tile_window.setToolTip("游戏窗口已最小化，开始执行时会自动恢复至前台。")
            return
        geom = diagnose_window_geometry(cw, ch)
        if geom.ok:
            self.tile_window.set_value(
                f"{cw}×{ch} · {'前台' if is_fg else '后台'}",
                T.JADE,
            )
        else:
            self.tile_window.set_value(f"{cw}×{ch} · {geom.summary}", "#E0A458")
        self.tile_window.setToolTip(geom.advice)

    def resize_game_window_to_16_9(self) -> tuple[bool, str]:
        """一键将当前检测到的《白银之城》窗口调整为标准 16:9 窗口化，并刷新状态栏。"""
        wins = find_game_windows(include_minimized=True)
        if not wins:
            msg = "未检测到运行中的《白银之城》窗口。"
            self._append_log(msg, logging.WARNING)
            return False, msg
        ok, msg = resize_window_to_16_9(wins[0].hwnd)
        self._append_log(msg, logging.INFO if ok else logging.WARNING)
        self.refresh_status()
        return ok, msg

    def _prompt_window_geometry_choice(self, w, geom) -> str:
        """向用户展示非 16:9 / 分辨率偏小提示，返回 'resize' | 'continue' | 'cancel'。"""
        chosen = show_choice(
            self,
            "建议调整游戏窗口分辨率 [SR-1003]",
            f"[SR-1003] 检测到当前游戏客户区为 {w.client_width}×{w.client_height}（{geom.summary}）。\n\n"
            f"{geom.advice}\n\n"
            "可点击「一键调整为 16:9 窗口」自动调整（仅窗口化模式生效），或选择仍以当前窗口继续尝试。",
            choices=(
                ("cancel", "取 消", False),
                ("continue", "仍以当前窗口继续", False),
                ("resize", "一键调整为 16:9 窗口", True),
            ),
            tone="warning",
            default_key="resize",
            cancel_key="cancel",
        )
        return chosen if chosen in ("resize", "continue", "cancel") else "cancel"

    def _confirm_window_geometry_before_run(self) -> bool:
        """若已检测到非最小化的游戏窗口且比例/分辨率异常，启动前提供一键 16:9 调整或继续选项。"""
        wins = find_game_windows(include_minimized=False)
        if not wins:
            return True
        w = wins[0]
        geom = diagnose_window_geometry(w.client_width, w.client_height)
        if geom.ok:
            return True
        choice = self._prompt_window_geometry_choice(w, geom)
        if choice == "continue":
            return True
        if choice == "resize":
            ok, msg = self.resize_game_window_to_16_9()
            if ok:
                return True
            show_warning(self, "未能自动调整为 16:9 [SR-1003]", msg)
            return False
        return False

    # ---------- 系统托盘、桌面通知、精力预警与省心收尾 ----------
    def _apply_tray_menu_style(self, menu: QMenu) -> None:
        sep = "rgba(37, 91, 99, 55)" if T.is_light_theme() else "rgba(201, 169, 97, 85)"
        sel_fg = T.IVORY if T.is_light_theme() else T.GOLD_HI
        menu.setStyleSheet(
            f"QMenu {{ background-color: {T.NAVY}; color: {T.IVORY}; border: 1px solid {T.GOLD}; "
            f"border-radius: 6px; padding: 6px 4px; }}"
            f"QMenu::item {{ background-color: transparent; color: {T.IVORY}; padding: 7px 22px 7px 14px; "
            f"margin: 1px 4px; border-radius: 4px; }}"
            f"QMenu::item:selected {{ background-color: {T.ROYAL}; color: {sel_fg}; }}"
            f"QMenu::item:disabled {{ color: {T.MIST}; }}"
            f"QMenu::separator {{ height: 1px; background: {sep}; margin: 5px 10px; }}"
        )

    def _init_tray(self) -> None:
        """初始化系统托盘图标与右键菜单（无托盘环境自动静默降级）。"""
        try:
            if not QSystemTrayIcon.isSystemTrayAvailable():
                return
            icon = load_app_icon()
            if icon.isNull():
                icon = self.windowIcon()
            tray = QSystemTrayIcon(icon, self)
            tray.setToolTip(f"SilverRoutine v{__version__}")

            menu = QMenu(self)
            self._apply_tray_menu_style(menu)
            act_show = QAction("显示主窗口", self)
            act_show.triggered.connect(self.show_from_tray)
            act_start = QAction("开始日常", self)
            act_start.triggered.connect(lambda: self.start_run(resume=False))
            act_stop = QAction("停止当前任务", self)
            act_stop.setEnabled(False)
            act_stop.triggered.connect(self.request_stop)
            act_bigmap = QAction("打开全城大地图 (F9)", self)
            act_bigmap.triggered.connect(self._open_bigmap_from_tray)
            act_quit = QAction("彻底退出 SilverRoutine", self)
            act_quit.triggered.connect(self.quit_application)

            menu.addAction(act_show)
            menu.addSeparator()
            menu.addAction(act_start)
            menu.addAction(act_stop)
            menu.addAction(act_bigmap)
            menu.addSeparator()
            menu.addAction(act_quit)

            tray.setContextMenu(menu)
            tray.activated.connect(self._on_tray_activated)
            tray.show()

            self._tray = tray
            self._tray_menu = menu
            self._tray_act_start = act_start
            self._tray_act_stop = act_stop
        except Exception as exc:  # noqa: BLE001
            logging.getLogger("svhp").debug("初始化系统托盘失败（已降级忽略）：%s", exc)
            self._tray = None

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.show_from_tray()

    def show_from_tray(self) -> None:
        """从系统托盘或最小化状态恢复并激活主窗口。"""
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()
        self.activateWindow()

    def _open_bigmap_from_tray(self) -> None:
        """托盘快捷打开全城大地图；若地图雷达尚未就绪则唤醒主窗口并切到城中玩法页。"""
        page = getattr(self, "_activities_page", None)
        ctrl = None
        if page is not None and hasattr(page, "_panels"):
            panel = page._panels.get("map_radar")
            ctrl = getattr(panel, "_ctrl", None) or getattr(panel, "controller", None)
        if ctrl is not None and hasattr(ctrl, "open_big_map"):
            ctrl.open_big_map()
            return
        self.show_from_tray()
        self._switch_page(_PAGE_ACTIVITIES)

    def quit_application(self) -> None:
        """彻底关闭并退出程序（绕过「关闭时最小化到托盘」拦截，确保隐藏/托盘态也能退出事件循环）。"""
        self._force_quit = True
        self.close()
        self._session_log.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def _update_tray_tooltip(self, rec=None) -> None:
        if self._tray is None:
            return
        if self._is_running():
            owner = self._active_auto_task or "日常行程"
            self._tray.setToolTip(f"SilverRoutine v{__version__} · 运行中：{owner}（按 F8 秒停）")
            return
        if rec is not None and getattr(rec, "has_record", False):
            if rec.is_full:
                self._tray.setToolTip(f"SilverRoutine v{__version__} · 预估精力已回满 {rec.cap}/{rec.cap}")
            else:
                self._tray.setToolTip(
                    f"SilverRoutine v{__version__} · 预估精力约 {rec.estimated_now}/{rec.cap}"
                    f"（{format_countdown_hm(rec.seconds_to_full)}后回满）"
                )
            return
        self._tray.setToolTip(f"SilverRoutine v{__version__} · 就绪")

    def notify_desktop(
        self,
        title: str,
        message: str,
        *,
        critical: bool = False,
        force: bool = False,
    ) -> bool:
        """向桌面发送温和提醒（任务栏闪烁 + 系统托盘气泡，绝不抢前台焦点）。"""
        if not force and (not hasattr(self, "cb_notify_on_finish") or not self.cb_notify_on_finish.isChecked()):
            return False
        sent = False
        if not self.isActiveWindow() or not self.isVisible():
            QApplication.alert(self, 0)
            sent = True
        if self._tray is not None and self._tray.isVisible():
            try:
                icon = (
                    QSystemTrayIcon.MessageIcon.Warning
                    if critical
                    else QSystemTrayIcon.MessageIcon.Information
                )
                self._tray.showMessage(str(title), str(message), icon, 5000)
                sent = True
            except Exception:
                pass
        return sent

    def _notify_run_finished(
        self,
        ok: bool = True,
        msg: str = "",
        *,
        task_label: str = "日常行程",
        elapsed_suffix: str = "",
    ) -> None:
        """任务完成或异常停止时触发温和桌面提醒（F8 主动急停不弹窗打扰）。"""
        is_user_stop = (not ok) and (extract_error_code(msg) == "SR-9001")
        if is_user_stop:
            return
        if ok:
            title = f"{task_label}已完成"
            body = f"{task_label}已顺利结束{elapsed_suffix}。"
            self.notify_desktop(title, body, critical=False)
        else:
            code = extract_error_code(msg)
            title = f"{task_label}已停止" + (f" [{code}]" if code else "")
            body = (msg[:110] + "…") if len(msg) > 110 else (msg or "请打开软件查看行动卷宗日志。")
            self.notify_desktop(title, body, critical=True)

    def _check_stamina_overflow_warning(self, rec, *, now: datetime | None = None) -> bool:
        """根据推算精力与设定阈值做一次性溢出前桌面提醒（同条清体力记录绝不重复骚扰）。"""
        threshold = self.selected_stamina_warn_threshold()
        if threshold <= 0 or rec is None or not rec.has_record or self._is_running():
            return False
        if rec.estimated_now < threshold:
            return False
        rec_stamp = rec.recorded_at.isoformat(timespec="seconds") if rec.recorded_at is not None else "unknown"
        warn_key = (rec_stamp, threshold)
        if self._last_stamina_warn_key == warn_key:
            return False
        self._last_stamina_warn_key = warn_key
        if rec.is_full:
            body = f"精力预计已回满 {rec.cap}/{rec.cap}，建议尽快清理避免溢出。"
        else:
            cd_txt = format_countdown_hm(rec.seconds_to_full)
            clock_txt = format_full_clock(rec.full_at, now=now) if rec.full_at else ""
            body = f"当前预估精力约 {rec.estimated_now}/{rec.cap}（距回满约 {cd_txt}{f'，{clock_txt}' if clock_txt else ''}），建议安排清理。"
        self._append_log(f"精力提醒：{body}", logging.WARNING)
        self.notify_desktop("SilverRoutine · 精力溢出前提醒", body, critical=False)
        if self._suppress_startup_stamina_notify or self._cli_run_active:
            # 定时自动启动即将清体力，开机阶段跳过多余的「精力满」手机提醒并标记去重
            self._stamina_notify_deduper.mark_sent(rec_stamp, threshold)
            self._suppress_startup_stamina_notify = False
            return True
        if self._stamina_notify_deduper.should_send(rec_stamp, threshold):
            cd_txt = "" if rec.is_full else format_countdown_hm(rec.seconds_to_full)
            clock_txt = format_full_clock(rec.full_at, now=now) if rec.full_at else ""
            nmsg = build_stamina_warn_message(
                estimated_now=rec.estimated_now,
                cap=rec.cap,
                countdown_text=cd_txt,
                full_clock_text=clock_txt,
                is_full=rec.is_full,
            )
            cfg = self._notifier_config
            ok_disp, _reason = should_dispatch(cfg, nmsg, now=now)
            if ok_disp:
                self._stamina_notify_deduper.mark_sent(rec_stamp, threshold)
                send_notification_async(cfg, nmsg, transport=self._notifier_transport, now=now)
        return True

    def _refresh_notifier_summary(self) -> None:
        if hasattr(self, "lbl_notifier_summary"):
            self.lbl_notifier_summary.setText(self._notifier_config.summary_text())

    def open_notifier_dialog(self) -> bool:
        """打开远程战报推送配置弹窗。"""
        dlg = NotifierConfigDialog(
            config_path=self._notifier_path,
            transport=self._notifier_transport,
            on_saved=self._on_notifier_config_saved,
            on_log=self._append_log,
            parent=self,
        )
        return dlg.exec() == int(QDialog.DialogCode.Accepted)

    def _on_notifier_config_saved(self, cfg: NotifierConfig) -> None:
        self._notifier_config = cfg.normalized()
        self._refresh_notifier_summary()

    def _refresh_remote_view_summary(self) -> None:
        if not hasattr(self, "lbl_remote_view_summary"):
            return
        if not self._remote_view_server.is_running:
            self.lbl_remote_view_summary.setText(
                "未开启 · 开启后可用手机浏览器随时查看实时进度与游戏画面（只读不可操控，左下角 UID 自动遮挡）"
            )
            return
        eps = self._remote_view_server.access_endpoints()
        primary_url = eps[0].url if eps else f"http://127.0.0.1:{self._remote_view_server.port}"
        self.lbl_remote_view_summary.setText(
            f"已开启 · 访问地址 {primary_url} · 配对码 {self._remote_view_server.pair_code}（只读）"
        )

    def open_remote_view_dialog(self) -> bool:
        """打开手机远程查看控制弹窗。"""
        dlg = RemoteViewDialog(
            self._remote_view_server,
            on_log=self._append_log,
            on_status_changed=self._refresh_remote_view_summary,
            parent=self,
        )
        res = dlg.exec() == int(QDialog.DialogCode.Accepted)
        self._refresh_remote_view_summary()
        return res

    def _build_remote_view_snapshot(self) -> RemoteViewSnapshot:
        """线程安全地向手机远程看板返回当前纯 Python 状态快照（不触碰任何 Qt 控件）。"""
        with self._rv_lock:
            running = bool(self._rv_state.get("running", False))
            started = self._rv_state.get("started_at")
            elapsed = max(0.0, time.monotonic() - float(started)) if (running and isinstance(started, (int, float))) else 0.0
            steps_raw = self._rv_state.get("steps") or []
            logs_raw = self._rv_state.get("logs") or []
            return RemoteViewSnapshot(
                running=running,
                status_text=str(self._rv_state.get("status_text") or ("运行中" if running else "就绪")),
                task_label=str(self._rv_state.get("task_label") or "今日行程"),
                elapsed_s=elapsed,
                steps=tuple(dict(s) for s in steps_raw if isinstance(s, dict)),
                stamina_now=str(self._rv_state.get("stamina_now") or "待记录"),
                stamina_full=str(self._rv_state.get("stamina_full") or "尚无记录"),
                last_result=str(self._rv_state.get("last_result") or ""),
                last_error_code=str(self._rv_state.get("last_error_code") or ""),
                logs=tuple(str(x) for x in logs_raw),
            )

    def _grab_remote_view_frame(self):
        """按需获取一帧游戏画面（运行中优先复用当前帧零干扰，空闲时轻量截一帧即关，不抢焦点）。"""
        ctx = self._active_bot_ctx
        if ctx is not None:
            lf = getattr(ctx, "last_frame", None)
            if lf is not None and getattr(lf, "image", None) is not None:
                return lf.image, ""
        wins = find_game_windows(include_minimized=True)
        if not wins:
            return None, "游戏尚未启动"
        w = wins[0]
        if w.is_minimized:
            return None, "游戏窗口当前已最小化，恢复窗口后可查看画面"
        try:
            src = open_window_source(w.hwnd, prefer="mss")
            try:
                frame = src.grab()
                return frame.image, ""
            finally:
                src.close()
        except Exception:  # noqa: BLE001
            return None, "当前画面过渡中，稍后自动刷新"

    def test_remote_notify(self):
        if self._quick_notify_testing:
            return None
        if self._notifier_transport is None:
            self._quick_notify_testing = True
            if hasattr(self, "btn_notifier_test"):
                self.btn_notifier_test.setEnabled(False)
                self.btn_notifier_test.setText("测试中…")

        def _done(_rep) -> None:
            self._quick_notify_testing = False
            if hasattr(self, "btn_notifier_test"):
                self.btn_notifier_test.setEnabled(not self._is_running())
                self.btn_notifier_test.setText("发送测试消息")

        rep = trigger_quick_test_push(
            self,
            config=self._notifier_config,
            config_path=self._notifier_path,
            transport=self._notifier_transport,
            on_log=self._append_log,
            on_done=_done,
        )
        return rep

    def _current_stamina_hint_text(self) -> str:
        entries = getattr(self, "_ledger_entries", None)
        if not entries:
            return ""
        rec = estimate_stamina_recovery(entries)
        if not rec.has_record:
            return ""
        if rec.is_full:
            return f"约 {rec.cap}/{rec.cap}（已回满）"
        return f"约 {rec.estimated_now}/{rec.cap}（距回满约 {format_countdown_hm(rec.seconds_to_full)}）"

    def _dispatch_remote_run_report(
        self,
        *,
        ok: bool,
        msg: str,
        task_label: str,
        elapsed_s: float,
        is_trial: bool = False,
        skip_notify: bool = False,
        sync_wait: bool = False,
        sync_deadline_s: float = 8.0,
    ) -> None:
        if skip_notify:
            self._append_log("已按试跑设置跳过远程战报推送。")
            return
        cfg = self._notifier_config
        code = extract_error_code(msg) if not ok else ""
        nmsg = build_run_report_message(
            ok=ok,
            task_label=task_label,
            summary=msg,
            elapsed_s=elapsed_s,
            error_code=code,
            stamina_hint=self._current_stamina_hint_text(),
            is_trial=is_trial,
        )
        ok_disp, _reason = should_dispatch(cfg, nmsg)
        if not ok_disp:
            return
        if sync_wait:
            budget = max(1.5, min(8.0, float(sync_deadline_s)))
            self._append_log("收尾/退出前正在发送远程战报（上限 8 秒，失败不阻塞收尾）…")
            rep = send_notification(
                cfg,
                nmsg,
                transport=self._notifier_transport,
                total_deadline_s=budget,
            )
            if rep.sent_count > 0:
                self._append_log(
                    f"远程战报推送结束：成功 {rep.ok_count}/{rep.sent_count} 渠道。",
                    logging.INFO if rep.failed_count == 0 else logging.WARNING,
                )
        else:
            send_notification_async(cfg, nmsg, transport=self._notifier_transport)

    def _dispatch_remote_progress(self, nmsg) -> bool:
        """按严格先后顺序在后台异步发送过程播报（启动 / 进主界面 / 每步完成），零阻塞主流程。"""
        if self._active_run_skip_notify:
            return False
        return self._progress_notifier.enqueue(
            self._notifier_config,
            nmsg,
            transport=self._notifier_transport,
        )

    def _on_world_ready(self, detail: str) -> None:
        self._dispatch_remote_progress(
            build_world_ready_message(
                task_label=self._active_run_label or "日常",
                detail=detail,
                is_trial=self._active_run_is_trial,
            )
        )

    def _confirm_post_run_action(self, action: str, countdown_s: int) -> bool:
        """展示防误触倒计时弹窗，返回 True 表示确认执行该收尾动作。"""
        dlg = PostActionCountdownDialog(action, countdown_s=countdown_s, parent=self)
        return dlg.exec() == int(QDialog.DialogCode.Accepted)

    def _execute_post_run_action(self, action: str, *, no_countdown: bool = False) -> bool:
        """在日常全部成功后执行可选扩展收尾动作（退出软件 / 熄屏 / 休眠电脑）。"""
        act = normalize_post_run_action(action)
        if act in ("none", "close_game"):
            return False
        if no_countdown:
            self._append_log(f"日常已完成，按无倒计时模式立即执行省心收尾：{post_run_action_label(act)}")
        else:
            countdown_map = {
                "close_game_and_app": 10,
                "turn_off_display": 10,
                "sleep_pc": 30,
            }
            countdown_s = countdown_map.get(act, 15)
            self._append_log(f"日常已完成，进入省心收尾倒计时（{countdown_s} 秒）：{post_run_action_label(act)}")
            if not self._confirm_post_run_action(act, countdown_s):
                self._append_log(f"已取消省心收尾动作：{post_run_action_label(act)}", logging.WARNING)
                return False

        if act == "close_game_and_app":
            self._append_log("正在按省心收尾设置自动退出 SilverRoutine……")
            self.quit_application()
            return True
        if act == "turn_off_display":
            ok = turn_off_display()
            self._append_log("已执行省心收尾：熄灭显示器。" if ok else "熄灭显示器失败（已忽略）。", logging.INFO if ok else logging.WARNING)
            return ok
        if act == "sleep_pc":
            self._append_log("正在执行省心收尾：令电脑进入睡眠……")
            ok = suspend_computer()
            if not ok:
                self._append_log("进入系统睡眠失败（可能被系统电源策略拦截）。", logging.WARNING)
            return ok
        return False

    @property
    def exit_code(self) -> int:
        return self._exit_code

    def _refresh_schedule_summary(self) -> None:
        if not hasattr(self, "lbl_schedule_hint"):
            return
        store = load_schedule_store(self._schedules_path)
        total = len(store.plans)
        enabled = store.enabled_count()
        self.lbl_schedule_hint.setText(
            f"已启用 {enabled} / {total} 条定时计划 · 支持按每天或指定星期自动清日常，时间重叠时自动避让不重复启动。"
        )

    def open_schedule_task_dialog(self) -> bool:
        """打开「多定时计划与一键试跑助手」弹窗。"""
        names = self.pipeline_panel.profile_names() if hasattr(self, "pipeline_panel") else []
        active_name = self.pipeline_panel.active_profile().name if hasattr(self, "pipeline_panel") else ""
        default_after = self.selected_post_run_action()
        if default_after == "none":
            default_after = "close_game_and_app"
        dlg = ScheduleTaskDialog(
            pipeline_names=names,
            default_pipeline=active_name,
            default_after=default_after,
            schedules_path=self._schedules_path,
            on_log=self._append_log,
            on_status_changed=self._refresh_schedule_summary,
            on_trial_run=self._start_trial_run_from_dialog,
            parent=self,
        )
        res = dlg.exec() == int(QDialog.DialogCode.Accepted)
        self._refresh_schedule_summary()
        return res

    def _start_trial_run_from_dialog(self, opts: LaunchOptions) -> None:
        if self._is_running():
            show_warning(self, "任务运行中", "当前已有任务正在运行，请先停止后再试跑定时计划。")
            return
        self.schedule_cli_auto_run(opts)

    def _finish_cli_preflight_error(self, message: str, *, code: int = EXIT_ERROR) -> None:
        """命令行自动启动在预检阶段失败时的统一收尾：绝不卡阻塞弹窗，同步推送异常战报并按需退出。"""
        self._exit_code = int(code)
        self._cli_run_active = False
        exit_after = self._cli_exit_after
        self._cli_exit_after = False
        self._cli_no_countdown = False
        self._cli_close_game_on_error = False
        run_label = self._active_run_label or "日常"
        is_trial = self._active_run_is_trial
        skip_notify = self._active_run_skip_notify
        self._active_run_label = "日常"
        self._active_run_is_trial = False
        self._active_run_skip_notify = False
        self._dispatch_remote_run_report(
            ok=False,
            msg=message,
            task_label=run_label,
            elapsed_s=0.0,
            is_trial=is_trial,
            skip_notify=skip_notify,
            sync_wait=bool(exit_after),
        )
        # 在远程战报推送完毕后再写入 [SVHP:ERROR] 终结哨兵，避免 AUTO-MAS 提前强杀中断推送
        self._append_log(f"=== [SVHP:ERROR] 命令行自动启动中止：{message} ===", logging.ERROR)
        if exit_after:
            QTimer.singleShot(300, self.quit_application)

    def _acquire_game_window(self, launcher_path: str | None, *, no_launch: bool, stop_check):
        if no_launch:
            wins = find_game_windows(include_minimized=True)
            if not wins:
                raise CaptureError("已指定 --no-launch，但未检测到运行中的《白银之城》窗口，请先手动打开游戏。")
            return wins[0]
        return ensure_game_running(launcher_path, stop_check=stop_check)

    def schedule_cli_auto_run(self, opts: LaunchOptions) -> None:
        """根据命令行参数安排自动启动（支持 --delay 缓冲与点击停止取消）。"""
        self._launch_options = opts
        if not opts.is_auto_run:
            return
        self._cli_run_active = True
        self._cli_exit_after = bool(opts.exit_after)
        self._cli_no_countdown = bool(opts.no_countdown)
        self._cli_close_game_on_error = bool(opts.close_game_on_error)
        self._active_run_is_trial = bool(opts.is_trial)
        self._active_run_skip_notify = bool(opts.skip_notify)
        self._active_run_label = (
            f"方案「{opts.pipeline}」" if opts.run_mode == "pipeline" and opts.pipeline else ("任务编排" if opts.run_mode == "pipeline" else "日常")
        )
        self._exit_code = EXIT_OK

        if self._auto_start_timer is not None:
            self._auto_start_timer.stop()
            self._auto_start_timer.deleteLater()
            self._auto_start_timer = None

        target_desc = (
            f"任务编排「{opts.pipeline}」"
            if opts.run_mode == "pipeline" and opts.pipeline
            else ("任务编排（当前激活方案）" if opts.run_mode == "pipeline" else "今日行程（日常一条龙）")
        )
        delay_s = max(0, int(opts.delay_s))
        if delay_s > 0:
            self._append_log(
                f"检测到命令行自动启动参数：将在 {delay_s} 秒后自动执行 {target_desc}（点击「停止」可取消）…"
            )
            self.btn_stop.setEnabled(True)
            if hasattr(self, "btn_pipeline_stop"):
                self.btn_pipeline_stop.setEnabled(True)
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(delay_s * 1000)
            timer.timeout.connect(lambda o=opts: self.start_cli_auto_run(o))
            self._auto_start_timer = timer
            timer.start()
        else:
            self._append_log(f"检测到命令行自动启动参数：立即执行 {target_desc}…")
            QTimer.singleShot(0, lambda o=opts: self.start_cli_auto_run(o))

    def start_cli_auto_run(self, opts: LaunchOptions) -> bool:
        """立即执行命令行指定的自动任务（无人值守模式，不弹阻塞确认框）。"""
        if self._auto_start_timer is not None:
            self._auto_start_timer.stop()
            self._auto_start_timer.deleteLater()
            self._auto_start_timer = None
        if not opts.is_auto_run:
            return False
        self._cli_run_active = True
        self._cli_exit_after = bool(opts.exit_after)
        self._cli_no_countdown = bool(opts.no_countdown)
        self._cli_close_game_on_error = bool(opts.close_game_on_error)
        self._active_run_is_trial = bool(opts.is_trial)
        self._active_run_skip_notify = bool(opts.skip_notify)
        self._active_run_label = (
            f"方案「{opts.pipeline}」" if opts.run_mode == "pipeline" and opts.pipeline else ("任务编排" if opts.run_mode == "pipeline" else "日常")
        )

        try:
            if opts.run_mode == "pipeline":
                self._switch_page(_PAGE_PIPELINE)
                if opts.pipeline:
                    matched = self.pipeline_panel.select_profile_by_query(opts.pipeline)
                    if matched is None:
                        avail = "、".join(self.pipeline_panel.profile_names())
                        self._finish_cli_preflight_error(
                            f"未找到名为「{opts.pipeline}」的任务编排方案（当前可用：{avail}）",
                            code=EXIT_BAD_ARGS,
                        )
                        return False
                return self.start_pipeline_run(
                    unattended=True,
                    no_launch=opts.no_launch,
                    post_action_override=opts.after,
                    no_countdown=opts.no_countdown,
                    exit_after=opts.exit_after,
                    close_game_on_error=opts.close_game_on_error,
                    is_trial=opts.is_trial,
                    skip_notify=opts.skip_notify,
                )

            self._switch_page(_PAGE_ITINERARY)
            return self.start_run(
                resume=opts.resume,
                unattended=True,
                no_launch=opts.no_launch,
                post_action_override=opts.after,
                no_countdown=opts.no_countdown,
                exit_after=opts.exit_after,
                close_game_on_error=opts.close_game_on_error,
                is_trial=opts.is_trial,
                skip_notify=opts.skip_notify,
            )
        except Exception as exc:  # noqa: BLE001
            self._finish_cli_preflight_error(f"自动启动预检异常：{exc}", code=EXIT_ERROR)
            return False

    def _is_running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _set_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        if hasattr(self, "btn_pipeline_start"):
            self.btn_pipeline_start.setEnabled(not running)
        if hasattr(self, "btn_pipeline_stop"):
            self.btn_pipeline_stop.setEnabled(running)
        self.btn_auto_launcher.setEnabled(not running)
        self.btn_manual_launcher.setEnabled(not running)
        if hasattr(self, "btn_schedule_task"):
            self.btn_schedule_task.setEnabled(not running)
        if hasattr(self, "btn_notifier_config"):
            self.btn_notifier_config.setEnabled(not running)
        if hasattr(self, "btn_notifier_test"):
            self.btn_notifier_test.setEnabled(not running)
        self.cb_close_after.setEnabled(not running)
        if hasattr(self, "combo_post_action"):
            self.combo_post_action.setEnabled(not running)
        if self._tray_act_start is not None:
            self._tray_act_start.setEnabled(not running)
        if self._tray_act_stop is not None:
            self._tray_act_stop.setEnabled(running)
        self._update_tray_tooltip()
        self.cb_stamina_schedule.setEnabled(not running)
        self.combo_stamina_cat.setEnabled(not running and not self.cb_stamina_schedule.isChecked())
        self.combo_stamina.setEnabled(not running and not self.cb_stamina_schedule.isChecked())
        self.combo_queue_cat.setEnabled(not running)
        self.combo_queue_target.setEnabled(not running)
        self.spin_queue_rounds.setEnabled(not running)
        self.btn_queue_add.setEnabled(not running)
        self.btn_queue_clear.setEnabled(not running)
        self.btn_queue_preset.setEnabled(not running)
        if hasattr(self, "combo_queue_preset"):
            self.combo_queue_preset.setEnabled(not running)
        if hasattr(self, "btn_queue_save_preset"):
            self.btn_queue_save_preset.setEnabled(not running)
        if hasattr(self, "combo_capture_mode"):
            self.combo_capture_mode.setEnabled(not running)
        if hasattr(self, "spin_gift_people"):
            self.spin_gift_people.setEnabled(not running)
            self.spin_gift_each.setEnabled(not running)
            self.cb_gift_allow_normal.setEnabled(not running)
            self.edit_gift_targets.setEnabled(not running)
            self.edit_gift_skips.setEnabled(not running)
            self.cb_gift_auto_buy.setEnabled(not running)
            buy_on = (not running) and self.cb_gift_auto_buy.isChecked()
            self.combo_gift_buy_prio.setEnabled(buy_on)
            self.spin_gift_reserve.setEnabled(buy_on)
            self.spin_gift_limit.setEnabled(buy_on)
        if hasattr(self, "btn_queue_del_preset"):
            has_active = bool(self._active_stamina_preset and any(p.name == self._active_stamina_preset for p in self._stamina_presets))
            self.btn_queue_del_preset.setEnabled(not running and has_active)
        if hasattr(self, "btn_reload_targets"):
            self.btn_reload_targets.setEnabled(not running)
        if hasattr(self, "cb_weekly_schedule"):
            self.cb_weekly_schedule.setEnabled(not running)
        if hasattr(self, "combo_daily_reset_hour"):
            self.combo_daily_reset_hour.setEnabled(not running)
        if hasattr(self, "btn_weekly_map_cfg"):
            self.btn_weekly_map_cfg.setEnabled(not running)
        if hasattr(self, "btn_backup_data"):
            self.btn_backup_data.setEnabled(not running)
        if hasattr(self, "btn_restore_data"):
            self.btn_restore_data.setEnabled(not running)
        for sp in self.queue_spins.values():
            sp.setEnabled(not running)
        for btn_rm in self._queue_remove_btns:
            btn_rm.setEnabled(not running)
        self.btn_resume.setEnabled(not running)
        self.btn_resume_reset.setEnabled(not running)
        self.combo_combat_mode.setEnabled(not running)
        self.combo_main_slot.setEnabled(not running)
        self.combo_claim_mode.setEnabled(not running)
        if hasattr(self, "combo_stage_tier"):
            self.combo_stage_tier.setEnabled(not running)
        self.spin_sub_q_interval.setEnabled(not running)
        self.cb_auto_defend.setEnabled(not running)
        self.spin_reward_timeout.setEnabled(not running)
        if hasattr(self, "cb_auto_night_time"):
            self.cb_auto_night_time.setEnabled(not running)
        if hasattr(self, "cb_retry_failed_step"):
            self.cb_retry_failed_step.setEnabled(not running)
        if hasattr(self, "btn_recheck_simplified"):
            self.btn_recheck_simplified.setEnabled(not running and self._simplified_combat_checked)
        self._sync_sub_q_checks()
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.set_running(running)
        for card in self.step_cards.values():
            card.setEnabled(not running)
        if hasattr(self, "_activities_page"):
            self._activities_page.set_auto_busy(running)
        if not running:
            self._flush_deferred_logs()
        self._reschedule_idle_ocr_timer()
        self._sync_idle_power_mode()

    def start_run(
        self,
        *,
        resume: bool = False,
        unattended: bool = False,
        no_launch: bool = False,
        post_action_override: str | None = None,
        no_countdown: bool = False,
        exit_after: bool = False,
        close_game_on_error: bool = False,
        is_trial: bool = False,
        skip_notify: bool = False,
    ) -> bool:
        if self._is_running():
            if self._active_auto_task:
                self._append_log(f"当前正在执行「{self._active_auto_task}」，请先停止后再启动日常行程。", logging.WARNING)
                if not unattended:
                    show_info(self, "实机操控占用中", f"当前正在执行独立玩法「{self._active_auto_task}」，请先停止后再开始日常。")
            return False
        step_ids = self.selected_step_ids()
        err = validate_launch_options(step_ids)
        if err:
            if unattended:
                self._finish_cli_preflight_error(err, code=EXIT_BAD_ARGS)
            else:
                show_warning(self, "无法出发", err)
            return False

        if not is_admin():
            if unattended:
                self._append_log(
                    "[SR-1001] 当前未以管理员权限运行，模拟点击可能被系统拦截（定时任务请确保已启用「使用最高权限运行」）。",
                    logging.WARNING,
                )
            elif not show_confirm(
                self,
                "建议以管理员权限运行 [SR-1001]",
                "[SR-1001] 《白银之城》官方启动器与游戏本体以管理员权限运行。\n"
                "当前为普通权限，模拟点击大概率会被 Windows 拦截。\n\n"
                "请关闭后右键主程序选择「以管理员身份运行」重新打开。\n"
                "是否仍要继续尝试？",
                ok_text="仍要继续",
                cancel_text="取 消",
                tone="warning",
                default_cancel=True,
            ):
                return False

        if no_launch:
            if not find_game_windows(include_minimized=True):
                msg = "已指定 --no-launch，但未检测到运行中的《白银之城》窗口。"
                if unattended:
                    self._finish_cli_preflight_error(msg, code=EXIT_ERROR)
                else:
                    show_warning(self, "未检测到游戏窗口", msg)
                return False
        elif not find_game_windows(include_minimized=True) and resolve_launcher_path(self._launcher_path or None) is None:
            msg = (
                "[SR-2001] 未检测到运行中的游戏，也未探测到 Launcher.exe。"
                "请先在「设置」页绑定官方启动器。"
            )
            if unattended:
                self._finish_cli_preflight_error(msg, code=EXIT_ERROR)
            else:
                show_warning(
                    self,
                    "未找到官方启动器 [SR-2001]",
                    "[SR-2001] 未检测到运行中的游戏，也未探测到 Launcher.exe。\n"
                    "请先前往左侧「设置」页点击「自动探查」或「手动选择」绑定官方启动器。",
                )
            return False

        if unattended:
            wins = find_game_windows(include_minimized=False)
            if wins:
                geom = diagnose_window_geometry(wins[0].client_width, wins[0].client_height)
                if not geom.ok:
                    self._append_log(f"检测到非标准窗口 {wins[0].client_width}×{wins[0].client_height}，尝试自动调整为 16:9…", logging.WARNING)
                    self.resize_game_window_to_16_9()
        elif not self._confirm_window_geometry_before_run():
            return False

        for card in self.step_cards.values():
            card.set_state("idle")
        self._stop_event.clear()
        self._current_step_id = ""
        self._run_started_at = time.monotonic()
        self._cli_run_active = bool(unattended)
        self._cli_exit_after = bool(exit_after)
        self._cli_no_countdown = bool(no_countdown)
        self._cli_close_game_on_error = bool(unattended and close_game_on_error)
        orig_fg = get_foreground_window()
        launcher_path = self._launcher_path or None
        post_action = (
            normalize_post_run_action(post_action_override)
            if post_action_override is not None
            else self.selected_post_run_action()
        )
        self._active_post_action = post_action
        close_after = post_action != "none"
        stamina_target = self.selected_stamina_target()
        stamina_queue = self.effective_stamina_queue()
        daily_reset_hour = self.selected_daily_reset_hour()
        combat_cfg = self.selected_combat_config()
        gift_cfg = self.selected_gift_config()
        need_simplified_check = (
            not self._simplified_combat_checked
            and "stamina" in step_ids
            and combat_cfg.mode in ("auto", "simplified")
        )
        retry_failed_step = (
            self.cb_retry_failed_step.isChecked()
            if hasattr(self, "cb_retry_failed_step")
            else self._initial_retry_failed_step
        )
        self._active_run_label = "日常"
        self._active_run_is_trial = bool(is_trial)
        self._active_run_skip_notify = bool(skip_notify)
        self._worker = threading.Thread(
            target=self._run_worker,
            args=(step_ids, launcher_path, close_after, orig_fg, stamina_target, combat_cfg, resume, stamina_queue, need_simplified_check, retry_failed_step, no_launch, daily_reset_hour, gift_cfg),
            daemon=True,
        )
        self._set_running(True)
        self._log_overlay.set_mode(self.selected_log_overlay_mode())
        self._log_overlay.start_session("日常行程")
        tag = "断点续跑" if resume else ("定时出发" if unattended else "出发")
        target_label = f"排班 {format_stamina_queue(stamina_queue)}" if stamina_queue else stamina_target
        self._append_log(
            f"--- {tag}：日常行程 {' → '.join(step_ids)}"
            f"（历练：{target_label}，战斗：{combat_mode_label(combat_cfg.mode)} / 主C{combat_cfg.main_slot}号位）---"
        )
        step_name_map = {s.id: s.name for s in DAILY_STEPS}
        step_names_txt = " → ".join(step_name_map.get(sid, sid) for sid in step_ids)
        with self._rv_lock:
            self._rv_state["running"] = True
            self._rv_state["status_text"] = "运行中"
            self._rv_state["task_label"] = "今日行程"
            self._rv_state["started_at"] = self._run_started_at
            self._rv_state["last_error_code"] = ""
            self._rv_state["steps"] = [
                {"id": sid, "name": step_name_map.get(sid, sid), "state": "idle", "detail": ""}
                for sid in step_ids
            ]
        self._worker.start()
        trigger_lbl = "试跑启动" if is_trial else ("定时自动启动" if unattended else "手动启动")
        self._dispatch_remote_progress(
            build_run_started_message(
                task_label="日常",
                trigger_label=trigger_lbl,
                plan_summary=f"{step_names_txt}（历练：{target_label}）",
                is_trial=bool(is_trial),
            )
        )
        return True

    def _run_worker(
        self,
        step_ids: list[str],
        launcher_path: str | None,
        close_after: bool,
        orig_fg: int,
        stamina_target: str,
        combat_cfg: CombatConfig,
        resume: bool = False,
        stamina_queue: tuple[StaminaPlanItem, ...] = (),
        need_simplified_check: bool = False,
        retry_failed_step: bool = True,
        no_launch: bool = False,
        daily_reset_hour: int = DEFAULT_DAILY_RESET_HOUR,
        gift_cfg: GiftConfig | None = None,
    ) -> None:
        source = None
        gw = None
        succeeded = False
        perf = self.selected_perf_config()
        try:
            with process_priority_guard(below_normal=perf.below_normal_priority):
                stop_check = lambda: self._stop_event.is_set() or is_stop_hotkey_pressed()
                gw = self._acquire_game_window(launcher_path, no_launch=no_launch, stop_check=stop_check)
                source = open_window_source(gw.hwnd, prefer=self._preferred_capture_backend(), guard_dir=self._prefs_path.parent)
                backend = Win32Input(hwnd=gw.hwnd, auto_foreground=True, background_keys=True)
                ctx = BotContext(
                    source,
                    input_backend=backend,
                    dry_run=False,
                    stop_check=stop_check,
                    ensure_foreground=lambda: bring_to_foreground(gw.hwnd),
                    poll_interval_scale=perf.poll_interval_scale,
                )
                self._active_bot_ctx = ctx
                summary = run_daily_steps(
                    ctx,
                    step_ids=step_ids,
                    on_step=self._bridge.step_state.emit,
                    on_world_ready=self._bridge.world_ready.emit,
                    auto_enter_world=True,
                    stamina_target=stamina_target,
                    stamina_queue=stamina_queue or None,
                    combat_config=combat_cfg,
                    gift_config=gift_cfg,
                    progress_path=self._progress_path,
                    weekly_progress_path=self._weekly_progress_path,
                    ledger_path=self._ledger_path,
                    resume=resume,
                    ensure_simplified_setup=need_simplified_check,
                    on_simplified_checked=self._bridge.simplified_checked.emit,
                    retry_failed_step=retry_failed_step,
                    daily_reset_hour=daily_reset_hour,
                )
                succeeded = True
                if close_after:
                    self._bridge.log_line.emit("日常已完成，正在按设置关闭《白银之城》游戏窗口……", logging.INFO)
                    close_window_gracefully(gw.hwnd, pid=gw.pid)
                self._bridge.finished.emit(True, summary)
        except (StopRequested, TaskTimeoutError, CaptureError, RuntimeError) as exc:
            self._bridge.finished.emit(
                False,
                format_error_message(exc, task_id="daily", step_id=self._current_step_id),
            )
        except Exception as exc:  # noqa: BLE001
            self._bridge.finished.emit(
                False,
                format_error_message(f"未预期异常：{exc}", task_id="daily", step_id=self._current_step_id),
            )
        finally:
            self._active_bot_ctx = None
            if source is not None:
                try:
                    source.close()
                except Exception:
                    pass
            if orig_fg and (gw is None or orig_fg != gw.hwnd) and not (succeeded and close_after):
                try:
                    bring_to_foreground(orig_fg, wait_s=0.6)
                except Exception:
                    pass

    def start_pipeline_run(
        self,
        *,
        unattended: bool = False,
        no_launch: bool = False,
        post_action_override: str | None = None,
        no_countdown: bool = False,
        exit_after: bool = False,
        close_game_on_error: bool = False,
        is_trial: bool = False,
        skip_notify: bool = False,
    ) -> bool:
        """执行独立「任务编排」页当前激活的自由组合方案。"""
        if self._is_running():
            owner = self._active_auto_task or "日常行程"
            self._append_log(f"当前正在执行「{owner}」，请先停止后再启动任务方案。", logging.WARNING)
            if not unattended:
                show_info(self, "实机操控占用中", f"当前正在执行「{owner}」，请先停止后再启动方案。")
            return False
        items = self.selected_pipeline_items()
        if not items:
            msg = "当前方案未勾选任何小任务，请至少勾选 1 项后再出发。"
            if unattended:
                self._finish_cli_preflight_error(msg, code=EXIT_BAD_ARGS)
            else:
                show_warning(self, "无法出发", msg)
            return False

        if not is_admin():
            if unattended:
                self._append_log(
                    "[SR-1001] 当前未以管理员权限运行，模拟点击可能被系统拦截（定时任务请确保已启用「使用最高权限运行」）。",
                    logging.WARNING,
                )
            elif not show_confirm(
                self,
                "建议以管理员权限运行 [SR-1001]",
                "[SR-1001] 《白银之城》官方启动器与游戏本体以管理员权限运行。\n"
                "当前为普通权限，模拟点击大概率会被 Windows 拦截。\n\n"
                "请关闭后右键主程序选择「以管理员身份运行」重新打开。\n"
                "是否仍要继续尝试？",
                ok_text="仍要继续",
                cancel_text="取 消",
                tone="warning",
                default_cancel=True,
            ):
                return False

        if no_launch:
            if not find_game_windows(include_minimized=True):
                msg = "已指定 --no-launch，但未检测到运行中的《白银之城》窗口。"
                if unattended:
                    self._finish_cli_preflight_error(msg, code=EXIT_ERROR)
                else:
                    show_warning(self, "未检测到游戏窗口", msg)
                return False
        elif not find_game_windows(include_minimized=True) and resolve_launcher_path(self._launcher_path or None) is None:
            msg = (
                "[SR-2001] 未检测到运行中的游戏，也未探测到 Launcher.exe。"
                "请先在「设置」页绑定官方启动器。"
            )
            if unattended:
                self._finish_cli_preflight_error(msg, code=EXIT_ERROR)
            else:
                show_warning(
                    self,
                    "未找到官方启动器 [SR-2001]",
                    "[SR-2001] 未检测到运行中的游戏，也未探测到 Launcher.exe。\n"
                    "请先前往左侧「设置」页点击「自动探查」或「手动选择」绑定官方启动器。",
                )
            return False

        if unattended:
            wins = find_game_windows(include_minimized=False)
            if wins:
                geom = diagnose_window_geometry(wins[0].client_width, wins[0].client_height)
                if not geom.ok:
                    self._append_log(f"检测到非标准窗口 {wins[0].client_width}×{wins[0].client_height}，尝试自动调整为 16:9…", logging.WARNING)
                    self.resize_game_window_to_16_9()
        elif not self._confirm_window_geometry_before_run():
            return False

        self.pipeline_panel.reset_all_states()
        self._stop_event.clear()
        self._current_step_id = ""
        self._run_started_at = time.monotonic()
        self._cli_run_active = bool(unattended)
        self._cli_exit_after = bool(exit_after)
        self._cli_no_countdown = bool(no_countdown)
        self._cli_close_game_on_error = bool(unattended and close_game_on_error)
        orig_fg = get_foreground_window()
        launcher_path = self._launcher_path or None
        post_action = (
            normalize_post_run_action(post_action_override)
            if post_action_override is not None
            else self.selected_post_run_action()
        )
        self._active_post_action = post_action
        close_after = post_action != "none"
        stamina_target = self.selected_stamina_target()
        stamina_queue = self.effective_stamina_queue()
        daily_reset_hour = self.selected_daily_reset_hour()
        combat_cfg = self.selected_combat_config()
        gift_cfg = self.selected_gift_config()
        need_simplified_check = (
            not self._simplified_combat_checked
            and any(it.task_id == "stamina" for it in items)
            and combat_cfg.mode in ("auto", "simplified")
        )
        retry_failed_step = (
            self.cb_retry_failed_step.isChecked()
            if hasattr(self, "cb_retry_failed_step")
            else self._initial_retry_failed_step
        )
        profile_name = self.pipeline_panel.active_profile().name
        self._active_run_label = f"方案「{profile_name}」"
        self._active_run_is_trial = bool(is_trial)
        self._active_run_skip_notify = bool(skip_notify)
        self._worker = threading.Thread(
            target=self._run_pipeline_worker,
            args=(
                items,
                profile_name,
                launcher_path,
                close_after,
                orig_fg,
                stamina_target,
                combat_cfg,
                stamina_queue,
                need_simplified_check,
                retry_failed_step,
                no_launch,
                daily_reset_hour,
                gift_cfg,
            ),
            daemon=True,
        )
        self._set_running(True)
        self._log_overlay.set_mode(self.selected_log_overlay_mode())
        self._log_overlay.start_session(f"方案 · {profile_name}")
        names_chain = " → ".join(get_pipeline_task(it.task_id).name for it in items)
        tag = "定时出发" if unattended else "出发"
        self._append_log(f"--- {tag}：自由方案「{profile_name}」{names_chain} ---")
        with self._rv_lock:
            self._rv_state["running"] = True
            self._rv_state["status_text"] = "运行中"
            self._rv_state["task_label"] = f"方案「{profile_name}」"
            self._rv_state["started_at"] = self._run_started_at
            self._rv_state["last_error_code"] = ""
            self._rv_state["steps"] = [
                {"id": it.uid, "name": get_pipeline_task(it.task_id).name, "state": "idle", "detail": ""}
                for it in items
            ]
        self._worker.start()
        trigger_lbl = "试跑启动" if is_trial else ("定时自动启动" if unattended else "手动启动")
        self._dispatch_remote_progress(
            build_run_started_message(
                task_label=f"方案「{profile_name}」",
                trigger_label=trigger_lbl,
                plan_summary=names_chain,
                is_trial=bool(is_trial),
            )
        )
        return True

    def _run_pipeline_worker(
        self,
        items: list[PipelineItem],
        profile_name: str,
        launcher_path: str | None,
        close_after: bool,
        orig_fg: int,
        stamina_target: str,
        combat_cfg: CombatConfig,
        stamina_queue: tuple[StaminaPlanItem, ...] = (),
        need_simplified_check: bool = False,
        retry_failed_step: bool = True,
        no_launch: bool = False,
        daily_reset_hour: int = DEFAULT_DAILY_RESET_HOUR,
        gift_cfg: GiftConfig | None = None,
    ) -> None:
        source = None
        gw = None
        succeeded = False
        perf = self.selected_perf_config()
        try:
            with process_priority_guard(below_normal=perf.below_normal_priority):
                stop_check = lambda: self._stop_event.is_set() or is_stop_hotkey_pressed()
                gw = self._acquire_game_window(launcher_path, no_launch=no_launch, stop_check=stop_check)
                source = open_window_source(gw.hwnd, prefer=self._preferred_capture_backend(), guard_dir=self._prefs_path.parent)
                backend = Win32Input(hwnd=gw.hwnd, auto_foreground=True, background_keys=True)
                ctx = BotContext(
                    source,
                    input_backend=backend,
                    dry_run=False,
                    stop_check=stop_check,
                    ensure_foreground=lambda: bring_to_foreground(gw.hwnd),
                    poll_interval_scale=perf.poll_interval_scale,
                )
                self._active_bot_ctx = ctx
                summary = run_pipeline(
                    ctx,
                    items,
                    profile_name=profile_name,
                    on_item=self._bridge.pipeline_item_state.emit,
                    on_world_ready=self._bridge.world_ready.emit,
                    auto_enter_world=True,
                    stamina_target=stamina_target,
                    stamina_queue=stamina_queue or None,
                    combat_config=combat_cfg,
                    gift_config=gift_cfg,
                    progress_path=self._progress_path,
                    weekly_progress_path=self._weekly_progress_path,
                    ledger_path=self._ledger_path,
                    data_dir=self._prefs_path.parent,
                    resume=False,
                    ensure_simplified_setup=need_simplified_check,
                    on_simplified_checked=self._bridge.simplified_checked.emit,
                    retry_failed_step=retry_failed_step,
                    daily_reset_hour=daily_reset_hour,
                )
                succeeded = True
                if close_after:
                    self._bridge.log_line.emit("自由方案已完成，正在按设置关闭《白银之城》游戏窗口……", logging.INFO)
                    close_window_gracefully(gw.hwnd, pid=gw.pid)
                self._bridge.finished.emit(True, summary)
        except (StopRequested, TaskTimeoutError, CaptureError, RuntimeError) as exc:
            self._bridge.finished.emit(
                False,
                format_error_message(exc, task_id="daily", step_id=self._current_step_id),
            )
        except Exception as exc:  # noqa: BLE001
            self._bridge.finished.emit(
                False,
                format_error_message(f"未预期异常：{exc}", task_id="daily", step_id=self._current_step_id),
            )
        finally:
            self._active_bot_ctx = None
            if source is not None:
                try:
                    source.close()
                except Exception:
                    pass
            if orig_fg and (gw is None or orig_fg != gw.hwnd) and not (succeeded and close_after):
                try:
                    bring_to_foreground(orig_fg, wait_s=0.6)
                except Exception:
                    pass

    def run_auto_activity(self, activity_id: str, name: str, fn, *, on_done=None) -> bool:
        """统一调度独立自动玩法，与日常一条龙互斥并复用唤醒/WGC/F8/诊断快照。"""
        if self._is_running():
            owner = self._active_auto_task or "日常行程"
            self._append_log(f"无法启动「{name}」：当前正在执行「{owner}」，请先停止。", logging.WARNING)
            show_info(self, "实机操控占用中", f"当前正在执行「{owner}」，请先停止后再启动「{name}」。")
            return False

        if not is_admin():
            if not show_confirm(
                self,
                "建议以管理员权限运行 [SR-1001]",
                "[SR-1001] 《白银之城》官方启动器与游戏本体以管理员权限运行。\n"
                "当前为普通权限，模拟点击大概率会被 Windows 拦截。\n\n"
                "请关闭后右键主程序选择「以管理员身份运行」重新打开。\n"
                "是否仍要继续尝试？",
                ok_text="仍要继续",
                cancel_text="取 消",
                tone="warning",
                default_cancel=True,
            ):
                return False

        if not find_game_windows(include_minimized=True) and resolve_launcher_path(self._launcher_path or None) is None:
            show_warning(
                self,
                "未找到官方启动器 [SR-2001]",
                "[SR-2001] 未检测到运行中的游戏，也未探测到 Launcher.exe。\n"
                "请先前往左侧「设置」页点击「自动探查」或「手动选择」绑定官方启动器。",
            )
            return False
        if not self._confirm_window_geometry_before_run():
            return False

        self._stop_event.clear()
        self._current_step_id = ""
        self._run_started_at = time.monotonic()
        self._active_auto_task = name
        orig_fg = get_foreground_window()
        launcher_path = self._launcher_path or None
        self._worker = threading.Thread(
            target=self._run_auto_worker,
            args=(activity_id, name, fn, launcher_path, orig_fg, on_done),
            daemon=True,
        )
        self._set_running(True)
        self._log_overlay.set_mode(self.selected_log_overlay_mode())
        self._log_overlay.start_session(name)
        self._append_log(f"--- 出发：独立玩法「{name}」（{activity_id}）---")
        self._worker.start()
        return True

    def _run_auto_worker(self, activity_id: str, name: str, fn, launcher_path: str | None, orig_fg: int, on_done) -> None:
        source = None
        gw = None
        ctx = None
        perf = self.selected_perf_config()
        try:
            with process_priority_guard(below_normal=perf.below_normal_priority):
                stop_check = lambda: self._stop_event.is_set() or is_stop_hotkey_pressed()
                gw = ensure_game_running(launcher_path, stop_check=stop_check)
                source = open_window_source(gw.hwnd, prefer=self._preferred_capture_backend(), guard_dir=self._prefs_path.parent)
                backend = Win32Input(hwnd=gw.hwnd, auto_foreground=True, background_keys=True)
                ctx = BotContext(
                    source,
                    input_backend=backend,
                    dry_run=False,
                    stop_check=stop_check,
                    ensure_foreground=lambda: bring_to_foreground(gw.hwnd),
                    poll_interval_scale=perf.poll_interval_scale,
                )
                self._active_bot_ctx = ctx
                with self._rv_lock:
                    self._rv_state["running"] = True
                    self._rv_state["status_text"] = "运行中"
                    self._rv_state["task_label"] = name
                    self._rv_state["started_at"] = self._run_started_at
                    self._rv_state["last_error_code"] = ""
                    self._rv_state["steps"] = [{"id": activity_id, "name": name, "state": "running", "detail": ""}]
                summary = fn(ctx)
                self._bridge.auto_activity_done.emit(True, str(summary or "已完成"), on_done)
        except (StopRequested, TaskTimeoutError, CaptureError, RuntimeError) as exc:
            if ctx is not None and isinstance(exc, (TaskTimeoutError, RuntimeError)) and not isinstance(exc, StopRequested):
                stats = ctx.ocr.cache_stats() if hasattr(ctx.ocr, "cache_stats") else None
                snap = save_failure_snapshot(activity_id, exc, ctx.last_frame, ocr_stats=stats)
                if snap is not None:
                    self._bridge.log_line.emit(f"已保存脱敏诊断快照：{snap}", logging.WARNING)
            self._bridge.auto_activity_done.emit(
                False,
                format_error_message(exc, task_id=activity_id),
                on_done,
            )
        except Exception as exc:  # noqa: BLE001
            if ctx is not None:
                stats = ctx.ocr.cache_stats() if hasattr(ctx.ocr, "cache_stats") else None
                snap = save_failure_snapshot(activity_id, exc, ctx.last_frame, ocr_stats=stats)
                if snap is not None:
                    self._bridge.log_line.emit(f"已保存脱敏诊断快照：{snap}", logging.WARNING)
            self._bridge.auto_activity_done.emit(
                False,
                format_error_message(f"未预期异常：{exc}", task_id=activity_id),
                on_done,
            )
        finally:
            self._active_bot_ctx = None
            if source is not None:
                try:
                    source.close()
                except Exception:
                    pass
            if orig_fg and (gw is None or orig_fg != gw.hwnd):
                try:
                    bring_to_foreground(orig_fg, wait_s=0.6)
                except Exception:
                    pass

    def _on_auto_activity_done(self, ok: bool, msg: str, on_done) -> None:
        task_name = self._active_auto_task or "独立玩法"
        elapsed_s = 0.0
        elapsed_suffix = ""
        if self._run_started_at is not None:
            elapsed_s = max(0.0, time.monotonic() - self._run_started_at)
            elapsed_suffix = f"（用时 {format_elapsed_duration(elapsed_s)}）"
            self._run_started_at = None
        self._active_auto_task = None
        self._worker = None
        is_user_stop = (not ok) and (extract_error_code(msg) == "SR-9001")
        with self._rv_lock:
            self._rv_state["running"] = False
            self._rv_state["status_text"] = "已完成" if ok else ("已手动停止" if is_user_stop else "异常中断")
            self._rv_state["last_result"] = str(msg or "")
            self._rv_state["last_error_code"] = "" if ok else extract_error_code(msg)
            for item in self._rv_state.get("steps") or []:
                if isinstance(item, dict) and item.get("state") == "running":
                    item["state"] = "done" if ok else "failed"
        self._set_running(False)
        lvl = logging.INFO if ok else (logging.WARNING if is_user_stop else logging.ERROR)
        self._append_log(
            f"=== {task_name} {'完成' if ok else '已停止'}{elapsed_suffix}：{msg} ===",
            lvl,
        )
        self._log_overlay.end_session(ok, f"{task_name} {'完成' if ok else '已停止'}{elapsed_suffix}：{msg}")
        self._notify_run_finished(ok, msg, task_label=task_name, elapsed_suffix=elapsed_suffix)
        self._dispatch_remote_run_report(
            ok=ok,
            msg=msg,
            task_label=task_name,
            elapsed_s=elapsed_s,
            sync_wait=False,
        )
        if callable(on_done):
            try:
                on_done(ok, msg)
            except Exception as exc:  # noqa: BLE001
                self._append_log(f"独立玩法结束回调异常（已忽略）：{exc}", logging.WARNING)
        self.refresh_status()

    def request_stop(self) -> None:
        if self._auto_start_timer is not None and self._auto_start_timer.isActive():
            self._auto_start_timer.stop()
            self._auto_start_timer.deleteLater()
            self._auto_start_timer = None
            self._cli_run_active = False
            self._cli_exit_after = False
            self._cli_no_countdown = False
            self._cli_close_game_on_error = False
            self._active_run_is_trial = False
            self._active_run_skip_notify = False
            self._exit_code = EXIT_USER_STOP
            self.btn_stop.setEnabled(False)
            if hasattr(self, "btn_pipeline_stop"):
                self.btn_pipeline_stop.setEnabled(False)
            self._append_log("=== [SVHP:STOPPED] 已取消定时自动出发等待。 ===", logging.WARNING)
            return
        self._stop_event.set()
        self._append_log("已请求停止，等待当前步骤安全退出……", logging.WARNING)

    def _on_step_state(self, step_id: str, state: str, detail: str) -> None:
        if state == "running":
            self._current_step_id = step_id
        card = self.step_cards.get(step_id)
        if card is not None:
            card.set_state(state, detail)
        with self._rv_lock:
            for item in self._rv_state.get("steps") or []:
                if isinstance(item, dict) and item.get("id") == step_id:
                    item["state"] = state
                    item["detail"] = str(detail or "")
                    break
        if state == "done" and "断点跳过" not in str(detail or ""):
            step_name = next((s.name for s in DAILY_STEPS if s.id == step_id), step_id)
            self._dispatch_remote_progress(
                build_step_done_message(
                    step_name=step_name,
                    summary=detail,
                    task_label=self._active_run_label or "日常",
                    is_trial=self._active_run_is_trial,
                )
            )

    def _on_pipeline_item_state(self, uid: str, task_id: str, state: str, detail: str) -> None:
        if state == "running":
            self._current_step_id = task_id
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.set_item_state(uid, state, detail)
        with self._rv_lock:
            for item in self._rv_state.get("steps") or []:
                if isinstance(item, dict) and item.get("id") == uid:
                    item["state"] = state
                    item["detail"] = str(detail or "")
                    break
        if state == "done" and "断点跳过" not in str(detail or ""):
            try:
                task_name = get_pipeline_task(task_id).name
            except Exception:
                task_name = task_id
            self._dispatch_remote_progress(
                build_step_done_message(
                    step_name=task_name,
                    summary=detail,
                    task_label=self._active_run_label or "任务编排",
                    is_trial=self._active_run_is_trial,
                )
            )

    def _close_game_windows_on_error(self) -> int:
        """按 --close-game-on-error 安全关闭当前检测到的《白银之城》游戏窗口（绝不触发休眠/熄屏）。"""
        wins = list(find_game_windows(include_minimized=True) or [])
        closed = 0
        for gw in wins:
            try:
                close_window_gracefully(gw.hwnd, pid=gw.pid)
                closed += 1
            except Exception as exc:  # noqa: BLE001
                self._append_log(f"关闭游戏窗口失败（已忽略）：{exc}", logging.WARNING)
        return closed

    def _on_finished(self, ok: bool, msg: str) -> None:
        elapsed_s = 0.0
        elapsed_suffix = ""
        if self._run_started_at is not None:
            elapsed_s = max(0.0, time.monotonic() - self._run_started_at)
            elapsed_suffix = f"（用时 {format_elapsed_duration(elapsed_s)}）"
            self._run_started_at = None
        is_user_stop = (not ok) and (extract_error_code(msg) == "SR-9001")
        lvl = logging.INFO if ok else (logging.WARNING if is_user_stop else logging.ERROR)
        sentinel = "[SVHP:SUCCESS]" if ok else ("[SVHP:STOPPED]" if is_user_stop else "[SVHP:ERROR]")
        self._log_overlay.end_session(ok, f"{'行程完成' if ok else '已停止'}{elapsed_suffix}：{msg}")
        for card in self.step_cards.values():
            if card.state == "running":
                card.set_state("failed", msg)
        if hasattr(self, "pipeline_panel"):
            for row in self.pipeline_panel._rows:
                if row.state == "running":
                    row.set_state("failed", msg)
        self._current_step_id = ""
        self._worker = None
        post_action = self._active_post_action
        self._active_post_action = "none"
        run_label = self._active_run_label or "日常"
        run_is_trial = self._active_run_is_trial
        run_skip_notify = self._active_run_skip_notify
        self._active_run_label = "日常"
        self._active_run_is_trial = False
        self._active_run_skip_notify = False
        cli_active = self._cli_run_active
        cli_exit_after = self._cli_exit_after
        cli_no_countdown = self._cli_no_countdown
        cli_close_game_on_error = self._cli_close_game_on_error
        self._cli_run_active = False
        self._cli_exit_after = False
        self._cli_no_countdown = False
        self._cli_close_game_on_error = False
        self._exit_code = EXIT_OK if ok else (EXIT_USER_STOP if is_user_stop else EXIT_ERROR)
        with self._rv_lock:
            self._rv_state["running"] = False
            self._rv_state["status_text"] = "已完成" if ok else ("已手动停止" if is_user_stop else "异常中断")
            self._rv_state["last_result"] = str(msg or "")
            self._rv_state["last_error_code"] = "" if ok else extract_error_code(msg)
        self._set_running(False)
        self._notify_run_finished(ok, msg, task_label=run_label, elapsed_suffix=elapsed_suffix)
        self.refresh_resume_banner()
        self.refresh_weekly_progress_bar()
        self.refresh_ledger_stats()
        self.refresh_status()
        # 若即将执行退出/熄屏/休眠或 --exit-after，在写入终结哨兵与收尾之前同步等待远程推送完成（上限 <= 8s）
        need_sync_notify = bool(
            (ok and post_action in ("close_game_and_app", "turn_off_display", "sleep_pc"))
            or (cli_active and cli_exit_after)
        )
        waited_progress = 0.0
        if self._notifier_config.on_progress and not run_skip_notify:
            # 短暂等待最后一条过程播报发出，并将耗时计入总 8 秒上限内
            waited_progress = self._progress_notifier.wait_idle(timeout_s=1.5)
        self._dispatch_remote_run_report(
            ok=ok,
            msg=msg,
            task_label=run_label,
            elapsed_s=elapsed_s,
            is_trial=run_is_trial,
            skip_notify=run_skip_notify,
            sync_wait=need_sync_notify,
            sync_deadline_s=max(2.0, 8.0 - waited_progress),
        )
        if (not ok) and (not is_user_stop) and cli_active and cli_close_game_on_error:
            closed_cnt = self._close_game_windows_on_error()
            if closed_cnt > 0:
                self._append_log(
                    f"已按 --close-game-on-error 关闭游戏窗口以释放前台（共处理 {closed_cnt} 个窗口）。",
                    logging.WARNING,
                )
            else:
                self._append_log(
                    "已按 --close-game-on-error 检查游戏窗口，当前未发现残留窗口。",
                    logging.INFO,
                )
        # 在远程战报推送与异常关游戏全部完成后再输出终结哨兵，杜绝 AUTO-MAS 读到哨兵后抢跑或强杀导致清理中断
        self._append_log(
            f"=== {sentinel} {'行程完成' if ok else '已停止'}{elapsed_suffix}：{msg} ===",
            lvl,
        )
        triggered_quit = False
        if ok and post_action not in ("none", "close_game"):
            executed = self._execute_post_run_action(post_action, no_countdown=cli_no_countdown)
            triggered_quit = bool(executed and post_action == "close_game_and_app")
        if cli_active and cli_exit_after and not triggered_quit:
            self._append_log(f"命令行任务已结束（退出码={self._exit_code}），即将自动退出程序……")
            QTimer.singleShot(600, self.quit_application)

    def _append_log(self, text: str, level: int = logging.INFO) -> None:
        if not (len(text) > 8 and text[2] == ":" and text[5] == ":"):
            text = f"{datetime.now():%H:%M:%S} {text}"
        self._session_log.write(text)
        if "[实机]" not in text:
            with self._rv_lock:
                logs_buf = self._rv_state.get("logs")
                if isinstance(logs_buf, deque):
                    logs_buf.append(text)
        line = log_to_html(text, level)
        if self._is_running() and self._perf_config.pause_ui_repaint_while_running:
            self._deferred_log_html.append(line)
            if len(self._deferred_log_html) > 1000:
                self._deferred_log_html = self._deferred_log_html[-1000:]
        else:
            if self._deferred_log_html:
                self._flush_deferred_logs()
            for view in (self.log_brief, self.log_full):
                view.appendHtml(line)
                sb = view.verticalScrollBar()
                sb.setValue(sb.maximum())
        if hasattr(self, "_log_overlay") and self._log_overlay is not None:
            self._log_overlay.push_log(text, level)

    def closeEvent(self, event) -> None:  # noqa: N802
        if (
            not self._force_quit
            and hasattr(self, "cb_minimize_to_tray")
            and self.cb_minimize_to_tray.isChecked()
            and self._tray is not None
            and self._tray.isVisible()
        ):
            event.ignore()
            self.hide()
            if not self._tray_hint_shown:
                self._tray_hint_shown = True
                self.notify_desktop(
                    "SilverRoutine 已最小化至托盘",
                    "软件仍在后台推算精力回满倒计时；双击托盘图标可恢复界面，右键可快速开始日常或彻底退出。",
                    force=True,
                )
            return

        self._stop_event.set()
        if self._auto_start_timer is not None:
            self._auto_start_timer.stop()
            self._auto_start_timer.deleteLater()
            self._auto_start_timer = None
        self._timer.stop()
        if hasattr(self, "_idle_ocr_timer"):
            self._idle_ocr_timer.stop()
        if hasattr(self, "_resize_save_timer"):
            self._resize_save_timer.stop()
        if hasattr(self, "_update_timer"):
            self._update_timer.stop()
        if self._env_check_dlg is not None:
            try:
                self._env_check_dlg.close()
            except Exception:
                pass
            self._env_check_dlg = None
        if self._tray is not None:
            try:
                self._tray.hide()
            except Exception:
                pass
            self._tray = None
        if hasattr(self, "_log_overlay") and self._log_overlay is not None:
            self._log_overlay.shutdown()
        if hasattr(self, "_activities_page"):
            self._activities_page.shutdown()
        self._session_log.close()
        self._progress_notifier.shutdown()
        self._remote_view_server.stop()
        logging.getLogger("svhp").removeHandler(self._log_handler)
        if self._instance_guard is not None:
            self._instance_guard.release()
            self._instance_guard = None
        super().closeEvent(event)


def launch_gui(
    argv: Sequence[str] | None = None,
    *,
    launch_options: LaunchOptions | None = None,
    instance_guard: SingleInstanceGuard | None = None,
    logs_dir: Path | None = None,
) -> int:
    """启动 SVHP 「白银之城」风格启动器（支持 EXE 命令行自动触发、单实例互斥与标准退出码）。"""
    opts = launch_options if launch_options is not None else parse_gui_launch_args(argv)
    if opts.show_help:
        if sys.stdout is not None and hasattr(sys.stdout, "write"):
            try:
                print(CLI_HELP_SUMMARY)
                return EXIT_OK
            except Exception:
                pass
        set_windows_app_user_model_id()
        app = QApplication.instance() or QApplication(sys.argv[:1])
        show_info(None, "SilverRoutine 命令行参数说明", CLI_HELP_SUMMARY)
        return EXIT_OK
    if opts.parse_error:
        if sys.stderr is not None and hasattr(sys.stderr, "write"):
            try:
                print(opts.parse_error, file=sys.stderr)
                return EXIT_BAD_ARGS
            except Exception:
                pass
        set_windows_app_user_model_id()
        app = QApplication.instance() or QApplication(sys.argv[:1])
        show_warning(None, "命令行启动参数错误", f"{opts.parse_error}\n\n{CLI_HELP_SUMMARY}")
        return EXIT_BAD_ARGS

    if opts.hilbert_replay:
        os.environ["SVHP_HILBERT_REPLAY"] = "1"

    guard: SingleInstanceGuard | None = None
    if opts.is_auto_run:
        guard = instance_guard if instance_guard is not None else SingleInstanceGuard()
        if not guard.acquire():
            target_logs = Path(logs_dir) if logs_dir is not None else (LAUNCHER_PREFS_PATH.parent / "logs")
            msg = (
                f"检测到已有 SilverRoutine 定时任务正在运行（互斥锁：{guard.mutex_name}），"
                f"本次命令行触发已优雅跳过以避免多计划重叠打架（退出码={EXIT_ALREADY_RUNNING}）。"
            )
            logging.getLogger("svhp").warning(msg)
            try:
                writer = SessionLogWriter(target_logs, mirror_latest=False)
                writer.write(f"{datetime.now():%H:%M:%S} {msg}")
                writer.close()
            except Exception:
                pass
            return EXIT_ALREADY_RUNNING

    crash_fh = None
    try:
        import faulthandler

        crash_log_dir = Path(logs_dir) if logs_dir is not None else (LAUNCHER_PREFS_PATH.parent / "logs")
        crash_log_dir.mkdir(parents=True, exist_ok=True)
        crash_fh = open(crash_log_dir / "crash_native.log", "a", encoding="utf-8")
        faulthandler.enable(file=crash_fh, all_threads=True)
    except Exception:
        crash_fh = None

    try:
        set_windows_app_user_model_id()
        if QApplication.instance() is None:
            QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        app = QApplication.instance() or QApplication(sys.argv[:1])
        T.apply_app_theme(app)
        install_no_wheel_guard(app)
        app_icon = load_app_icon()
        if not app_icon.isNull():
            app.setWindowIcon(app_icon)
        win = LauncherWindow(
            logs_dir=logs_dir,
            instance_guard=guard,
            suppress_startup_stamina_notify=bool(opts.is_auto_run),
        )

        if opts.is_auto_run and opts.minimized:
            if win.cb_minimize_to_tray.isChecked() and win._tray is not None and win._tray.isVisible():
                win.hide()
            else:
                win.showMinimized()
        else:
            win.show()

        if not win._skip_disclaimer and not opts.skip_disclaimer:
            if not win.show_disclaimer_dialog(startup=True):
                win.quit_application()
                return EXIT_OK

        if opts.is_auto_run:
            win.schedule_cli_auto_run(opts)

        rc = int(app.exec())
        return win.exit_code if opts.is_auto_run else rc
    finally:
        if guard is not None:
            guard.release()
        if crash_fh is not None:
            try:
                import faulthandler

                faulthandler.disable()
            except Exception:
                pass
            try:
                crash_fh.close()
            except Exception:
                pass
