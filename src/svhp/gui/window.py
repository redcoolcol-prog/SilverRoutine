"""SVHP 主窗口：侧栏导航（今日行程 / 任务编排 / 城中玩法 / 行动卷宗 / 设置 / 侦探守则）+ 一键自动启游清日常 + 自由任务编排。"""

from __future__ import annotations

import html
import logging
import os
import sys
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication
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
from svhp.capture import CaptureError, open_window_source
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
    OFFLINE_MAP_GITHUB_URL,
    PIPELINES_PATH,
    REPO_ROOT,
)
from svhp.updater import (
    UpdateCheckResult,
    check_for_updates,
    cleanup_old_update_artifacts,
    detect_install_mode,
    format_version_tag,
    normalize_mirror_template,
    normalize_version_tag,
)
from svhp.diagnostics import (
    EnvCheckItem,
    SessionLogWriter,
    build_issue_diagnostic_summary,
    run_environment_check,
    save_failure_snapshot,
)
from svhp.engine import BotContext, StopRequested, TaskTimeoutError
from svhp.errors import extract_error_code, format_error_message
from svhp.gui import theme as T
from svhp.gui.activities_page import ActivitiesPage
from svhp.gui.dialogs import (
    _DISCLAIMER_ITEMS,
    DisclaimerDialog,
    PromptTextDialog,
    StyledMessageDialog,
    UpdateDownloadDialog,
    build_environment_check_dialog,
    show_choice,
    show_confirm,
    show_info,
    show_warning,
)
from svhp.gui.log_overlay import FloatingLogOverlay
from svhp.gui.pipeline_widget import PipelinePanel
from svhp.gui.power import PostActionCountdownDialog, suspend_computer, turn_off_display
from svhp.gui.prefs import (
    APP_USER_MODEL_ID,
    DEFAULT_STAMINA_WARN_THRESHOLD,
    LOG_OVERLAY_MODES,
    POST_RUN_ACTIONS,
    LauncherPrefs,
    format_elapsed_duration,
    load_app_icon,
    load_launcher_prefs,
    load_selected_steps,
    log_to_html,
    normalize_log_overlay_mode,
    normalize_post_run_action,
    normalize_stamina_warn_threshold,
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
    Sidebar,
    StatusTile,
    StepCard,
    TitleBar,
    WeeklyBarChart,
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
from svhp.progress import (
    last_interrupted_step,
    load_daily_progress,
    reset_daily_progress,
)
from svhp.tasks.daily import DAILY_STEPS, run_daily_steps
from svhp.tasks.stamina import (
    CLAIM_MODES,
    COMBAT_MODES,
    DEFAULT_STAMINA_QUEUE,
    DEFAULT_STAMINA_TARGET,
    MAX_ROUNDS_SAFE,
    STAGE_TIERS,
    STAMINA_CATEGORIES,
    STAMINA_TARGETS,
    CombatConfig,
    StaminaPlanItem,
    StaminaPreset,
    active_stamina_override_counts,
    apply_stamina_target_overrides,
    combat_mode_label,
    format_stamina_queue,
    list_stamina_categories,
    normalize_combat_config,
    normalize_stamina_presets,
    normalize_stamina_queue,
    resolve_stamina_target,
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


def _label(text: str, kind: str, size: float, color: str, *, bold: bool = False, align=Qt.AlignmentFlag.AlignLeft) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color:{color}; background: transparent;")
    lbl.setAlignment(align)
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
    ) -> None:
        super().__init__()
        enable_dpi_awareness()
        self._prefs_path = Path(prefs_path) if prefs_path is not None else LAUNCHER_PREFS_PATH
        self._progress_path = Path(progress_path) if progress_path is not None else DAILY_PROGRESS_PATH
        self._ledger_path = Path(ledger_path) if ledger_path is not None else DAILY_LEDGER_PATH
        self._logs_dir = Path(logs_dir) if logs_dir is not None else (self._prefs_path.parent / "logs")
        self._pipelines_path = (
            Path(pipelines_path)
            if pipelines_path is not None
            else (PIPELINES_PATH if prefs_path is None else (self._prefs_path.parent / "pipelines.json"))
        )
        self._stamina_override_path = self._prefs_path.parent / "stamina_targets.json"
        apply_stamina_target_overrides(self._stamina_override_path)
        self._session_log = SessionLogWriter(self._logs_dir)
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
        self._initial_schedule_enabled = prefs.stamina_schedule_enabled
        self._initial_stamina_queue = prefs.stamina_queue or DEFAULT_STAMINA_QUEUE
        self._stamina_presets: list[StaminaPreset] = list(prefs.stamina_presets)
        self._active_stamina_preset: str = prefs.active_stamina_preset
        self._initial_liquid_glass = bool(prefs.liquid_glass)
        self._skip_disclaimer = bool(prefs.skip_disclaimer)
        self._simplified_combat_checked = bool(prefs.simplified_combat_checked)
        self._ignored_update_version = normalize_version_tag(prefs.ignored_update_version)
        self._initial_notify_on_finish = bool(prefs.notify_on_finish)
        self._initial_retry_failed_step = bool(prefs.retry_failed_step)
        self._initial_minimize_to_tray = bool(prefs.minimize_to_tray)
        self._initial_stamina_warn_threshold = normalize_stamina_warn_threshold(prefs.stamina_warn_threshold)
        self._initial_log_overlay_mode = normalize_log_overlay_mode(prefs.log_overlay_mode)
        self._initial_update_mirror_url = normalize_mirror_template(prefs.update_mirror_url)
        self._log_overlay = FloatingLogOverlay(mode=self._initial_log_overlay_mode)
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
        T.set_liquid_glass(self._initial_liquid_glass)

        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle(f"SilverRoutine · 白银之城日常行令 v{__version__}")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setStyleSheet(T.stylesheet(liquid_glass=self._initial_liquid_glass))
        self.setWindowOpacity(0.96 if self._initial_liquid_glass else 1.0)
        self.resize(1140, 820)
        self.setMinimumSize(1040, 740)

        self._bridge = _Bridge()
        self._bridge.log_line.connect(self._append_log)
        self._bridge.step_state.connect(self._on_step_state)
        self._bridge.pipeline_item_state.connect(self._on_pipeline_item_state)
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

    # ---------- 界面搭建 ----------
    def _build_ui(self) -> None:
        root = Backdrop()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)
        title = TitleBar("SILVER ROUTINE  ·  DAILY  DOSSIER")
        title.btn_min.clicked.connect(self.showMinimized)
        title.btn_close.clicked.connect(self.close)
        outer.addWidget(title)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.pages = AnimatedStackedWidget(orientation="vertical", duration_ms=220, slide_px=22)
        body.addWidget(self._build_sidebar())

        content_col = QVBoxLayout()
        content_col.setContentsMargins(0, 0, 0, 0)
        content_col.setSpacing(0)
        content_col.addWidget(self._build_update_banner())
        content_col.addWidget(self.pages, 1)
        body.addLayout(content_col, 1)
        outer.addLayout(body, 1)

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
        self._grip = QSizeGrip(root)
        self._grip.setFixedSize(14, 14)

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
        side.setFixedWidth(212)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 26, 0, 18)
        lay.setSpacing(2)
        lay.addWidget(Emblem(76), 0, Qt.AlignmentFlag.AlignHCenter)
        lay.addSpacing(10)
        center = Qt.AlignmentFlag.AlignHCenter
        lay.addWidget(_label("白银之城", "serif", 17, T.GOLD_HI, bold=True, align=center))
        lay.addWidget(_label("SilverRoutine", "script", 21, T.GOLD, align=center))
        lay.addWidget(_label("日常行令 · 纯视觉助手", "sans", 8.6, T.MIST, align=center))
        lay.addSpacing(20)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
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
            lay.addWidget(btn)
            if i == 0:
                btn.setChecked(True)
        self.nav_group.idClicked.connect(self.pages.setCurrentIndex)
        lay.addStretch(1)

        foot = QVBoxLayout()
        foot.setContentsMargins(24, 0, 16, 0)
        foot.setSpacing(5)
        self.lbl_side_admin = _label("", "sans", 8.8, T.MIST)
        foot.addWidget(self.lbl_side_admin)
        f8 = _label(f'<span style="color:{T.CRIMSON}">◆</span>&nbsp; F8 · 全局急停', "sans", 8.8, T.IVORY)
        f8.setTextFormat(Qt.TextFormat.RichText)
        foot.addWidget(f8)
        foot.addWidget(_label(f"v{__version__} · MIT · 纯视觉", "mono", 8, T.SILVER_LO))
        lay.addLayout(foot)
        return side

    def _switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        btn = self.nav_group.button(index)
        if btn is not None:
            btn.setChecked(True)

    def _page(self) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 14, 28, 18)
        lay.setSpacing(12)
        return page, lay

    def _build_itinerary(self) -> QWidget:
        page, outer_lay = self._page()
        now = datetime.now()
        outer_lay.addWidget(SectionHeader(
            "今日行程", "Itinerary",
            f"{now.month} 月 {now.day} 日 · 周{_WEEKDAYS[now.weekday()]}　｜　未开游戏自动拉起启动器，结束后自动切回原窗口，全程 F8 急停",
        ))

        # 中部自适应滚动区：展开大量多本排班或后续新增功能卡片时永不挤压步骤卡与日志框
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.viewport().setStyleSheet("background: transparent;")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 2, 6, 4)
        lay.setSpacing(12)

        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        self.tile_window = StatusTile("WINDOW", "游戏窗口")
        self.tile_admin = StatusTile("PRIVILEGE", "运行权限")
        self.tile_launcher = StatusTile("LAUNCHER", "启动器 · 点此修改", clickable=True)
        self.tile_launcher.clicked.connect(lambda: self._switch_page(_PAGE_SETTINGS))
        for t in (self.tile_window, self.tile_admin, self.tile_launcher):
            tiles.addWidget(t, 1)
        lay.addLayout(tiles)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(_label("行程清单", "serif", 12, T.GOLD_HI, bold=True))
        self.lbl_count = _label("", "sans", 8.8, T.MIST)
        head.addWidget(self.lbl_count)
        head.addStretch(1)
        head.addWidget(_label("历练目标", "sans", 8.8, T.MIST))
        init_spec = resolve_stamina_target(self._initial_stamina_target)
        self.combo_stamina_cat = QComboBox()
        self.combo_stamina_cat.setMinimumWidth(96)
        self.combo_stamina_cat.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_stamina_cat.setMinimumContentsLength(4)
        for cat in list_stamina_categories():
            self.combo_stamina_cat.addItem(cat, cat)
        cat_idx = self.combo_stamina_cat.findData(init_spec.category)
        if cat_idx >= 0:
            self.combo_stamina_cat.setCurrentIndex(cat_idx)
        self.combo_stamina_cat.currentIndexChanged.connect(self._on_stamina_category_changed)
        head.addWidget(self.combo_stamina_cat)

        self.combo_stamina = QComboBox()
        self.combo_stamina.setMinimumWidth(168)
        self.combo_stamina.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_stamina.setMinimumContentsLength(10)
        self._populate_stamina_combo(self.combo_stamina, init_spec.category, selected=init_spec.name)
        self.combo_stamina.currentIndexChanged.connect(self._on_stamina_target_changed)
        head.addWidget(self.combo_stamina)
        self.cb_stamina_schedule = DiamondCheck("排班")
        self.cb_stamina_schedule.setToolTip("启用后按多副本配额轮换刷取；关闭时沿用单一目标连刷")
        self.cb_stamina_schedule.setChecked(self._initial_schedule_enabled)
        self.cb_stamina_schedule.toggled.connect(self._on_stamina_schedule_toggled)
        head.addWidget(self.cb_stamina_schedule)
        head.addSpacing(4)
        links = QLabel(
            f'<a href="all" style="color:{T.GOLD};text-decoration:none">◆ 全选</a>&nbsp;&nbsp;&nbsp;'
            f'<a href="none" style="color:{T.SILVER};text-decoration:none">◇ 清空</a>'
        )
        links.setFont(font("sans", 8.8))
        links.linkActivated.connect(lambda key: self._select_all(key == "all"))
        self._links = links
        head.addWidget(links)
        lay.addLayout(head)

        # 可选多副本自由排班面板（支持全 5 大分类 25 个副本自由组合与轮数微调）
        self.stamina_queue_bar = OrnateCard(notch=False, alpha=165, variant="silver")
        q_outer = QVBoxLayout(self.stamina_queue_bar)
        q_outer.setContentsMargins(16, 10, 16, 10)
        q_outer.setSpacing(8)

        ql_top = QHBoxLayout()
        ql_top.setSpacing(8)
        ql_top.addWidget(_label("排班配额", "sans", 9.2, T.GOLD_HI, bold=True))
        self.combo_queue_cat = QComboBox()
        self.combo_queue_cat.setMinimumWidth(96)
        for cat in list_stamina_categories():
            self.combo_queue_cat.addItem(cat, cat)
        # 排班添加器默认定位到高优先级「行装整顿」，方便玩家一键加入新副本
        qcat_idx = self.combo_queue_cat.findData("行装整顿")
        if qcat_idx >= 0:
            self.combo_queue_cat.setCurrentIndex(qcat_idx)
        self.combo_queue_cat.currentIndexChanged.connect(self._on_queue_category_changed)
        ql_top.addWidget(self.combo_queue_cat)

        self.combo_queue_target = QComboBox()
        self.combo_queue_target.setMinimumWidth(180)
        self._populate_stamina_combo(
            self.combo_queue_target,
            str(self.combo_queue_cat.currentData() or list_stamina_categories()[0]),
        )
        ql_top.addWidget(self.combo_queue_target)

        self.spin_queue_rounds = QSpinBox()
        self.spin_queue_rounds.setFixedWidth(82)
        self.spin_queue_rounds.setRange(1, MAX_ROUNDS_SAFE)
        self.spin_queue_rounds.setSuffix(" 轮")
        self.spin_queue_rounds.setValue(1)
        ql_top.addWidget(self.spin_queue_rounds)

        self.btn_queue_add = GoldButton("+ 加入", compact=True)
        self.btn_queue_add.setMinimumWidth(78)
        self.btn_queue_add.clicked.connect(self._on_queue_add_clicked)
        ql_top.addWidget(self.btn_queue_add)
        ql_top.addStretch(1)

        self.btn_queue_clear = GoldButton("清空", compact=True)
        self.btn_queue_clear.setMinimumWidth(68)
        self.btn_queue_clear.clicked.connect(self.clear_stamina_queue)
        ql_top.addWidget(self.btn_queue_clear)

        self.btn_queue_preset = GoldButton("默认 1-2-1", compact=True)
        self.btn_queue_preset.setMinimumWidth(98)
        self.btn_queue_preset.clicked.connect(self._apply_default_queue)
        ql_top.addWidget(self.btn_queue_preset)
        q_outer.addLayout(ql_top)

        # 多套命名排班预设工具栏（一键切换 / 存为新预设 / 删除预设）
        ql_preset = QHBoxLayout()
        ql_preset.setSpacing(8)
        ql_preset.addWidget(_label("排班预设", "sans", 8.8, T.MIST))
        self.combo_queue_preset = QComboBox()
        self.combo_queue_preset.setMinimumWidth(180)
        self.combo_queue_preset.setToolTip("选择已保存的命名排班方案立即套用；可存多套如「周一清周本」「平日刷圣遗物」")
        self.combo_queue_preset.activated.connect(self._on_preset_combo_activated)
        ql_preset.addWidget(self.combo_queue_preset)
        self.btn_queue_save_preset = GoldButton("存为预设", compact=True)
        self.btn_queue_save_preset.setMinimumWidth(84)
        self.btn_queue_save_preset.setToolTip("将当前排班队列保存为命名预设（同名将更新）")
        self.btn_queue_save_preset.clicked.connect(self._prompt_save_stamina_preset)
        ql_preset.addWidget(self.btn_queue_save_preset)
        self.btn_queue_del_preset = GoldButton("删除预设", compact=True)
        self.btn_queue_del_preset.setMinimumWidth(84)
        self.btn_queue_del_preset.clicked.connect(self._delete_selected_stamina_preset)
        ql_preset.addWidget(self.btn_queue_del_preset)
        ql_preset.addStretch(1)
        self.btn_reload_targets = GoldButton("重载外部副本表", compact=True)
        self.btn_reload_targets.setMinimumWidth(120)
        self.btn_reload_targets.setToolTip("热加载 data/stamina_targets.json 外部副本覆盖表，无需重启软件")
        self.btn_reload_targets.clicked.connect(self.reload_stamina_targets)
        ql_preset.addWidget(self.btn_reload_targets)
        q_outer.addLayout(ql_preset)
        self._refresh_stamina_preset_combo()

        self._queue_items_host = QWidget()
        self._queue_items_host.setStyleSheet("background: transparent;")
        self._queue_items_grid = QGridLayout(self._queue_items_host)
        self._queue_items_grid.setContentsMargins(0, 0, 0, 0)
        self._queue_items_grid.setHorizontalSpacing(14)
        self._queue_items_grid.setVerticalSpacing(6)
        self._queue_items_scroll = QScrollArea()
        self._queue_items_scroll.setWidgetResizable(True)
        self._queue_items_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._queue_items_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._queue_items_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._queue_items_scroll.viewport().setStyleSheet("background: transparent;")
        self._queue_items_scroll.setWidget(self._queue_items_host)
        self._queue_items_scroll.setMaximumHeight(112)
        q_outer.addWidget(self._queue_items_scroll)

        self.queue_spins: dict[str, QSpinBox] = {}
        self._queue_remove_btns: list[GoldButton] = []
        self._queue_order: list[str] = []
        self._rebuild_queue_items(list(self._initial_stamina_queue))

        self.lbl_queue_preview = _label("", "mono", 8.8, T.SILVER)
        self.lbl_queue_preview.setWordWrap(True)
        q_outer.addWidget(self.lbl_queue_preview)

        self.stamina_queue_bar.setVisible(self._initial_schedule_enabled)
        self.combo_stamina_cat.setEnabled(not self._initial_schedule_enabled)
        self.combo_stamina.setEnabled(not self._initial_schedule_enabled)
        lay.addWidget(self.stamina_queue_bar)

        grid = QGridLayout()
        grid.setSpacing(11)
        self.step_cards: dict[str, StepCard] = {}
        total = len(DAILY_STEPS)
        for i, step in enumerate(DAILY_STEPS):
            card = StepCard(i + 1, step.name, STEP_COPY.get(step.id, step.id))
            card.setChecked(step.id in self._initial_selected)
            card.toggled.connect(self._on_prefs_changed)
            self.step_cards[step.id] = card
            span = 2 if (total % 2 == 1 and i == total - 1) else 1
            grid.addWidget(card, i // 2, i % 2, 1, span)
        lay.addLayout(grid)

        # 断点续跑提示条（仅当天有中断失败或部分完成记录时显示）
        self.resume_bar = OrnateCard(notch=False, alpha=175, variant="silver")
        rl = QHBoxLayout(self.resume_bar)
        rl.setContentsMargins(16, 8, 16, 8)
        rl.setSpacing(10)
        self.lbl_resume = _label("", "sans", 9.2, T.GOLD_HI)
        rl.addWidget(self.lbl_resume, 1)
        self.btn_resume_reset = GoldButton("重置进度", compact=True)
        self.btn_resume_reset.setMinimumWidth(92)
        self.btn_resume_reset.clicked.connect(self.reset_today_progress)
        self.btn_resume = GoldButton("从断点继续", primary=True, compact=True)
        self.btn_resume.setMinimumWidth(124)
        self.btn_resume.clicked.connect(lambda: self.start_run(resume=True))
        rl.addWidget(self.btn_resume_reset)
        rl.addWidget(self.btn_resume)
        self.resume_bar.setVisible(False)
        lay.addWidget(self.resume_bar)

        brief = OrnateCard(notch=False, alpha=155, variant="silver")
        brief.setMinimumHeight(138)
        vl = QVBoxLayout(brief)
        vl.setContentsMargins(16, 10, 16, 10)
        vl.setSpacing(6)
        log_hdr = QHBoxLayout()
        log_hdr.setSpacing(10)
        log_hdr.addWidget(_label("最新动态 · LATEST", "sans", 9.0, T.SILVER, bold=True))
        log_hdr.addStretch(1)
        log_links = QLabel(
            f'<a href="clear" style="color:{T.MIST};text-decoration:none">清空</a>&nbsp;&nbsp;&nbsp;'
            f'<a href="dossier" style="color:{T.GOLD};text-decoration:none">完整卷宗 ›</a>'
        )
        log_links.setFont(font("sans", 8.5))
        log_links.linkActivated.connect(
            lambda key: (self.log_brief.clear() if key == "clear" else self._switch_page(_PAGE_DOSSIER))
        )
        log_hdr.addWidget(log_links)
        vl.addLayout(log_hdr)
        self.log_brief = QPlainTextEdit()
        self.log_brief.setReadOnly(True)
        self.log_brief.setMinimumHeight(92)
        self.log_brief.setMaximumBlockCount(300)
        self.log_brief.setPlaceholderText("点击「开始日常」后将自动启动游戏并清理所选行程，此处实时滚动日志……")
        vl.addWidget(self.log_brief)
        lay.addWidget(brief, 1)

        scroll.setWidget(inner)
        outer_lay.addWidget(scroll, 1)

        # 底部常驻主行动栏（固定在滚动区外，无论排班多长「开始日常 / 停止」永远触手可及）
        bar = OrnateCard(notch=False, alpha=175, variant="silver")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(18, 11, 18, 11)
        bl.setSpacing(10)
        self.cb_close_after = DiamondCheck("完成后自动关闭游戏")
        self.cb_close_after.setToolTip("勾选后日常完成将自动关闭游戏；可在右侧下拉选择熄屏、休眠或退出软件等省心收尾动作")
        self.cb_close_after.setChecked(self._initial_close_after)
        self.cb_close_after.toggled.connect(self._on_close_after_toggled)
        self.combo_post_action = QComboBox()
        self.combo_post_action.setMinimumWidth(164)
        self.combo_post_action.setToolTip("日常全部完成后执行的省心收尾动作（退出/熄屏/休眠均带可取消倒计时防误触，异常或 F8 急停绝不触发）")
        for act_key, act_label in POST_RUN_ACTIONS:
            self.combo_post_action.addItem(act_label, act_key)
        pidx = self.combo_post_action.findData(self._initial_post_action)
        if pidx >= 0:
            self.combo_post_action.setCurrentIndex(pidx)
        self.combo_post_action.currentIndexChanged.connect(self._on_post_action_changed)
        self.btn_stop = GoldButton("停 止")
        self.btn_stop.setMinimumWidth(104)
        self.btn_stop.setEnabled(False)
        self.btn_start = GoldButton("开始日常", primary=True)
        self.btn_start.setMinimumWidth(156)
        self.btn_start.clicked.connect(self.start_run)
        self.btn_stop.clicked.connect(self.request_stop)
        bl.addWidget(self.cb_close_after)
        bl.addWidget(self.combo_post_action)
        bl.addStretch(1)
        bl.addWidget(self.btn_stop)
        bl.addWidget(self.btn_start)
        outer_lay.addWidget(bar)

        self._loading_prefs = False
        self._sync_stamina_card_copy()
        self._update_count()
        self.refresh_resume_banner()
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
                self.selected_stamina_queue() if self.cb_stamina_schedule.isChecked() else (),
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

    def _build_combat(self) -> QWidget:
        outer = QWidget()
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        page = QWidget()
        page.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 6, 6)
        lay.setSpacing(12)
        cfg = normalize_combat_config(self._initial_combat)
        self._loading_prefs = True

        # 卡片零：官方启动器绑定（由首页收口至设置页，保留一键探查与手动选择）
        launch_card = OrnateCard(notch=False, alpha=170, variant="silver")
        ll = QVBoxLayout(launch_card)
        ll.setContentsMargins(22, 16, 22, 16)
        ll.setSpacing(10)
        ll.addWidget(_label("官方启动器绑定", "serif", 11.5, T.GOLD_HI, bold=True))
        row_l = QHBoxLayout()
        row_l.setSpacing(10)
        self.lbl_launcher_path = _label("当前路径：自动探测中…", "mono", 8.8, T.SILVER)
        self.lbl_launcher_path.setWordWrap(True)
        self.btn_auto_launcher = GoldButton("自动探查", compact=True)
        self.btn_auto_launcher.setMinimumWidth(102)
        self.btn_auto_launcher.setToolTip("自动扫描注册表/运行进程/常见目录并绑定官方启动器")
        self.btn_auto_launcher.clicked.connect(self.auto_detect_launcher)
        self.btn_manual_launcher = GoldButton("手动选择", compact=True)
        self.btn_manual_launcher.setMinimumWidth(102)
        self.btn_manual_launcher.setToolTip("手动指定官方启动器 Launcher.exe 路径")
        self.btn_manual_launcher.clicked.connect(self.pick_launcher_path)
        row_l.addWidget(self.lbl_launcher_path, 1)
        row_l.addWidget(self.btn_auto_launcher)
        row_l.addWidget(self.btn_manual_launcher)
        ll.addLayout(row_l)
        lay.addWidget(launch_card)

        mode_card = OrnateCard(notch=False, alpha=170, variant="silver")
        ml = QVBoxLayout(mode_card)
        ml.setContentsMargins(22, 16, 22, 16)
        ml.setSpacing(11)
        ml.addWidget(_label("切人与输出逻辑", "serif", 11.5, T.GOLD_HI, bold=True))

        row_mode = QHBoxLayout()
        row_mode.setSpacing(12)
        row_mode.addWidget(_label("战斗逻辑模式", "sans", 9.5, T.IVORY))
        self.combo_combat_mode = QComboBox()
        self.combo_combat_mode.setMinimumWidth(340)
        for key, text in COMBAT_MODES:
            self.combo_combat_mode.addItem(text, key)
        idx = self.combo_combat_mode.findData(cfg.mode)
        if idx >= 0:
            self.combo_combat_mode.setCurrentIndex(idx)
        self.combo_combat_mode.currentIndexChanged.connect(self._on_prefs_changed)
        row_mode.addWidget(self.combo_combat_mode, 1)
        ml.addLayout(row_mode)

        row_main = QHBoxLayout()
        row_main.setSpacing(12)
        row_main.addWidget(_label("主C输出位　", "sans", 9.5, T.IVORY))
        self.combo_main_slot = QComboBox()
        self.combo_main_slot.setMinimumWidth(200)
        for slot in (1, 2, 3, 4):
            self.combo_main_slot.addItem(f"{slot} 号位（最终站场主输出）", slot)
        midx = self.combo_main_slot.findData(cfg.main_slot)
        if midx >= 0:
            self.combo_main_slot.setCurrentIndex(midx)
        self.combo_main_slot.currentIndexChanged.connect(self._on_main_slot_changed)
        row_main.addWidget(self.combo_main_slot)
        row_main.addSpacing(12)
        row_main.addWidget(_label("领奖消耗倍率", "sans", 9.5, T.IVORY))
        self.combo_claim_mode = QComboBox()
        self.combo_claim_mode.setMinimumWidth(196)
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
        row_stage.setSpacing(12)
        row_stage.addWidget(_label("历练难度阶级", "sans", 9.5, T.IVORY))
        self.combo_stage_tier = QComboBox()
        self.combo_stage_tier.setMinimumWidth(200)
        for tier_val, tier_text in STAGE_TIERS:
            self.combo_stage_tier.addItem(tier_text, tier_val)
        tidx = self.combo_stage_tier.findData(cfg.stage_tier)
        if tidx >= 0:
            self.combo_stage_tier.setCurrentIndex(tidx)
        self.combo_stage_tier.currentIndexChanged.connect(self._on_prefs_changed)
        row_stage.addWidget(self.combo_stage_tier)
        row_stage.addWidget(
            _label("通用按「一阶~六阶」匹配，未解锁目标阶时自动回退至最高已解锁阶", "sans", 8.6, T.MIST),
            1,
        )
        ml.addLayout(row_stage)

        tip = _label(
            "说明：「主C站场 + 队友放Q」会以所选主C位为主输出，按设定间隔轮流切出勾选的队友放 E/Q 后立刻切回主C；"
            "「官方简化模式」下也会按需切队友放Q并回到主C（留空或间隔设为 0 则全程驻场不切人）。",
            "sans", 8.8, T.MIST,
        )
        tip.setWordWrap(True)
        ml.addWidget(tip)

        row_guard = QHBoxLayout()
        row_guard.setSpacing(10)
        self.lbl_simplified_guard = _label("", "sans", 8.8, T.JADE)
        self.lbl_simplified_guard.setWordWrap(True)
        self.btn_recheck_simplified = GoldButton("下次重检简化设置", compact=True)
        self.btn_recheck_simplified.setMinimumWidth(148)
        self.btn_recheck_simplified.setToolTip("重置首次防呆标记，下次运行日常时重新核验并开启游戏内「简化模式」与 5 项战斗辅助")
        self.btn_recheck_simplified.clicked.connect(self._reset_simplified_combat_check)
        row_guard.addWidget(self.lbl_simplified_guard, 1)
        row_guard.addWidget(self.btn_recheck_simplified)
        ml.addLayout(row_guard)
        self._sync_simplified_guard_label()
        lay.addWidget(mode_card)

        sub_card = OrnateCard(notch=False, alpha=170, variant="silver")
        sl = QVBoxLayout(sub_card)
        sl.setContentsMargins(22, 16, 22, 16)
        sl.setSpacing(11)
        sl.addWidget(_label("队友轮转放Q与应对设置", "serif", 11.5, T.GOLD_HI, bold=True))

        row_subs = QHBoxLayout()
        row_subs.setSpacing(16)
        row_subs.addWidget(_label("参与放Q的队友位：", "sans", 9.5, T.IVORY))
        self.sub_q_checks: dict[int, DiamondCheck] = {}
        for slot in (1, 2, 3, 4):
            cb = DiamondCheck(f"{slot} 号位")
            cb.setChecked(slot in cfg.sub_q_slots)
            cb.toggled.connect(self._on_prefs_changed)
            self.sub_q_checks[slot] = cb
            row_subs.addWidget(cb)
        row_subs.addStretch(1)
        sl.addLayout(row_subs)

        row_interval = QHBoxLayout()
        row_interval.setSpacing(12)
        row_interval.addWidget(_label("队友切出巡检间隔（放E试Q，0=不切）", "sans", 9.5, T.IVORY))
        self.spin_sub_q_interval = QSpinBox()
        self.spin_sub_q_interval.setRange(0, 120)
        self.spin_sub_q_interval.setSuffix(" 秒")
        self.spin_sub_q_interval.setValue(int(round(cfg.sub_q_interval_s)))
        self.spin_sub_q_interval.valueChanged.connect(self._on_prefs_changed)
        row_interval.addWidget(self.spin_sub_q_interval)
        row_interval.addStretch(1)
        sl.addLayout(row_interval)

        self.cb_auto_defend = DiamondCheck("自动应对子弹时间提示\n黄光弹出「化解」自动按右键，红光弹出「闪避」自动按 Shift")
        self.cb_auto_defend.setChecked(cfg.auto_defend)
        self.cb_auto_defend.toggled.connect(self._on_prefs_changed)
        sl.addWidget(self.cb_auto_defend)

        row_timeout = QHBoxLayout()
        row_timeout.setSpacing(12)
        row_timeout.addWidget(_label("战后寻光团超时上限（防远距超时）", "sans", 9.5, T.IVORY))
        self.spin_reward_timeout = QSpinBox()
        self.spin_reward_timeout.setRange(20, 180)
        self.spin_reward_timeout.setSuffix(" 秒")
        self.spin_reward_timeout.setValue(int(round(cfg.reward_timeout_s)))
        self.spin_reward_timeout.valueChanged.connect(self._on_prefs_changed)
        row_timeout.addWidget(self.spin_reward_timeout)
        row_timeout.addStretch(1)
        sl.addLayout(row_timeout)

        self.cb_auto_night_time = DiamondCheck(
            "清体力前自动将游戏时间调至深夜 0:00（推荐）\n"
            "仅在白天/黄昏（04:00~21:59）自动调整，已在深夜（22:00~03:59）自动跳过，避免室外晴天干扰光团识别"
        )
        self.cb_auto_night_time.setChecked(cfg.auto_night_time)
        self.cb_auto_night_time.toggled.connect(self._on_prefs_changed)
        sl.addWidget(self.cb_auto_night_time)
        lay.addWidget(sub_card)

        # 卡片三：容错自愈、系统托盘提醒与界面风格
        visual_card = OrnateCard(notch=False, alpha=170, variant="silver")
        vl_vis = QVBoxLayout(visual_card)
        vl_vis.setContentsMargins(22, 16, 22, 16)
        vl_vis.setSpacing(8)
        vl_vis.addWidget(_label("容错自愈、系统托盘提醒与界面风格", "serif", 11.5, T.GOLD_HI, bold=True))
        self.cb_retry_failed_step = DiamondCheck("单步偶发超时或异常时，自动安全回到大世界并重试 1 次（推荐）")
        self.cb_retry_failed_step.setToolTip("仅对偶发超时/吞点击等可恢复异常生效；遇到 F8 急停、登录/验证码或付费拦截绝不重试")
        self.cb_retry_failed_step.setChecked(self._initial_retry_failed_step)
        self.cb_retry_failed_step.toggled.connect(self._on_prefs_changed)
        vl_vis.addWidget(self.cb_retry_failed_step)
        self.cb_minimize_to_tray = DiamondCheck("点击窗口关闭按钮时最小化到系统托盘常驻（右键托盘图标可快速出发或退出）")
        self.cb_minimize_to_tray.setToolTip("开启后点右上角 × 会缩进系统托盘持续推算精力回满倒计时；如需彻底关闭请右键托盘图标选择「彻底退出」")
        self.cb_minimize_to_tray.setChecked(self._initial_minimize_to_tray)
        self.cb_minimize_to_tray.toggled.connect(self._on_prefs_changed)
        vl_vis.addWidget(self.cb_minimize_to_tray)
        self.cb_notify_on_finish = DiamondCheck("任务完成、异常停止或精力临满时，发送桌面通知并温和闪烁任务栏")
        self.cb_notify_on_finish.setToolTip("仅在软件不在前台或常驻托盘时发送系统气泡通知与任务栏闪烁，绝不强抢焦点")
        self.cb_notify_on_finish.setChecked(self._initial_notify_on_finish)
        self.cb_notify_on_finish.toggled.connect(self._on_prefs_changed)
        vl_vis.addWidget(self.cb_notify_on_finish)

        row_st_warn = QHBoxLayout()
        row_st_warn.setSpacing(12)
        row_st_warn.addWidget(_label("精力溢出前桌面提醒阈值", "sans", 9.5, T.IVORY))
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
        vl_vis.addLayout(row_st_warn)

        row_log_ov = QHBoxLayout()
        row_log_ov.setSpacing(12)
        row_log_ov.addWidget(_label("运行期悬浮状态日志", "sans", 9.5, T.IVORY))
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
        vl_vis.addLayout(row_log_ov)

        self.cb_liquid_glass = DiamondCheck("启用液态玻璃视觉效果")
        self.cb_liquid_glass.setToolTip("默认关闭；开启后将切换为半透明液银玻璃卡片、镜面折射高光与棱镜亮边，实时生效")
        self.cb_liquid_glass.setChecked(self._initial_liquid_glass)
        self.cb_liquid_glass.toggled.connect(self._on_liquid_glass_toggled)
        vl_vis.addWidget(self.cb_liquid_glass)
        vis_tip = _label(
            "说明：默认采用经典午夜蓝 × 液银古铜卷宗风格；开启液态玻璃后将切换为通透弧面水晶材质与液银折射光影，随时可一键切换。",
            "sans", 8.8, T.MIST,
        )
        vis_tip.setWordWrap(True)
        vl_vis.addWidget(vis_tip)
        lay.addWidget(visual_card)

        lay.addStretch(1)
        scroll.setWidget(page)
        outer_lay.addWidget(scroll)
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
        ul.addWidget(_label("版本更新与开源仓库", "serif", 11.5, T.GOLD_HI, bold=True))
        update_row = QHBoxLayout()
        update_row.setSpacing(10)
        self.btn_check_update = GoldButton("检查更新", compact=True)
        self.btn_check_update.setMinimumWidth(112)
        self.btn_check_update.setToolTip("只读查询 GitHub 最新 Release（不上传任何设备或用户信息）")
        self.btn_check_update.clicked.connect(lambda: self.start_update_check(manual=True))
        self.lbl_update_status = _label(f"当前版本 v{__version__}", "sans", 9.0, T.SILVER)
        self.lbl_update_status.setWordWrap(True)
        self.btn_error_codes = GoldButton("错误码速查", compact=True)
        self.btn_error_codes.setMinimumWidth(116)
        self.btn_error_codes.setToolTip(f"对照 SR-xxxx 错误码查询原因与自救步骤：{ERROR_CODES_DOC_URL}")
        self.btn_error_codes.clicked.connect(self.open_error_codes_doc)
        self.btn_open_github = GoldButton("项目主页 (GitHub)", compact=True)
        self.btn_open_github.setMinimumWidth(164)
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
            self._pending_update = result
            if manual and hasattr(self, "lbl_update_status"):
                self.lbl_update_status.setText(f"发现新版本 {tag_disp}")
                self.lbl_update_status.setStyleSheet(f"color:{T.GOLD_HI}; background: transparent;")
            if manual or norm_latest != normalize_version_tag(self._ignored_update_version):
                mode = detect_install_mode(APP_ROOT)
                tip = (
                    "支持软件内校验下载并覆盖更新"
                    if mode in ("installer", "portable")
                    else "可查看更新日志或前往 GitHub Release 下载"
                )
                self.lbl_update_banner.setText(
                    f'<span style="color:{T.GOLD_HI};font-weight:bold">◆ 发现新版本 {html.escape(tag_disp)}</span>'
                    f'&nbsp;&nbsp;<span style="color:{T.SILVER}">当前 v{html.escape(__version__)} · {tip}</span>'
                )
                self.update_banner.setToolTip(result.summary or f"前往 {result.release_url or GITHUB_RELEASES_URL}")
                self._set_update_banner_visible(True)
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
        """窗口隐藏/最小化时降低后台轮询频率并暂停装饰呼吸灯，切回前台立刻恢复。"""
        active_ui = self.isVisible() and not self.isMinimized()
        if hasattr(self, "_timer"):
            target_ms = 2500 if active_ui else 15000
            if self._timer.interval() != target_ms:
                self._timer.setInterval(target_ms)
        if hasattr(self, "step_cards"):
            for card in self.step_cards.values():
                if hasattr(card, "set_animation_paused"):
                    card.set_animation_paused(not active_ui)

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
        if hasattr(self, "_grip"):
            root = self.centralWidget()
            self._grip.move(root.width() - self._grip.width() - 2, root.height() - self._grip.height() - 2)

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

    def selected_stamina_queue(self) -> tuple[StaminaPlanItem, ...]:
        if not hasattr(self, "queue_spins"):
            return ()
        items = [
            StaminaPlanItem(name, int(self.queue_spins[name].value()))
            for name in self._queue_order
            if name in self.queue_spins and int(self.queue_spins[name].value()) > 0
        ]
        return normalize_stamina_queue(items)

    def _on_liquid_glass_toggled(self, enabled: bool) -> None:
        glass = bool(enabled)
        T.set_liquid_glass(glass)
        self.setStyleSheet(T.stylesheet(liquid_glass=glass))
        self.setWindowOpacity(0.96 if glass else 1.0)
        # 触发窗口与全部子控件即时重绘，零重启无缝切换材质
        self.update()
        for child in self.findChildren(QWidget):
            child.update()
        self._on_prefs_changed()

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
        return LauncherPrefs(
            selected_steps=self.selected_step_ids(),
            launcher_path=self._launcher_path,
            close_game_after=post_action != "none",
            stamina_target=self.selected_stamina_target(),
            combat=self.selected_combat_config(),
            stamina_schedule_enabled=self.cb_stamina_schedule.isChecked() if hasattr(self, "cb_stamina_schedule") else False,
            stamina_queue=self.selected_stamina_queue(),
            stamina_presets=normalize_stamina_presets(getattr(self, "_stamina_presets", ())),
            active_stamina_preset=str(getattr(self, "_active_stamina_preset", "") or ""),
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
        )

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
        prog = load_daily_progress(self._progress_path)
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

    def reset_today_progress(self) -> None:
        if self._is_running():
            return
        reset_daily_progress(self._progress_path)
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
            show_info(self, "备份完成", msg)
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
            self._skip_disclaimer = bool(prefs.skip_disclaimer)
            self._simplified_combat_checked = bool(prefs.simplified_combat_checked)
            self._ignored_update_version = normalize_version_tag(prefs.ignored_update_version)
            if hasattr(self, "edit_update_mirror"):
                self.edit_update_mirror.setText(normalize_mirror_template(prefs.update_mirror_url))
            for sid, card in self.step_cards.items():
                card.setChecked(sid in prefs.selected_steps)
            if hasattr(self, "pipeline_panel"):
                self.pipeline_panel.reload_from_disk(legacy_selected_steps=prefs.selected_steps)
            self._refresh_stamina_category_combos(selected_target=prefs.stamina_target)
            self.cb_stamina_schedule.setChecked(bool(prefs.stamina_schedule_enabled))
            self.stamina_queue_bar.setVisible(bool(prefs.stamina_schedule_enabled))
            self._rebuild_queue_items(list(prefs.stamina_queue or DEFAULT_STAMINA_QUEUE))
            self._refresh_stamina_preset_combo()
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
        finally:
            self._loading_prefs = False
        self._update_count()
        self._sync_stamina_card_copy()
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
            else run_environment_check(launcher_path=self._launcher_path or None)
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
        self._on_prefs_changed()
        self._append_log(f"已保存排班预设「{clean_name}」：{format_stamina_queue(queue)}")
        return True

    def apply_stamina_preset(self, name: str) -> bool:
        """按名称套用已保存的排班预设。"""
        if self._is_running():
            return False
        preset = next((p for p in self._stamina_presets if p.name == name), None)
        if preset is None:
            return False
        self._active_stamina_preset = preset.name
        self._loading_prefs = True
        self._rebuild_queue_items(list(preset.queue))
        self._refresh_stamina_preset_combo()
        self._loading_prefs = False
        self._on_stamina_target_changed()
        self._append_log(f"已切换排班预设「{preset.name}」：{format_stamina_queue(preset.queue)}")
        return True

    def delete_stamina_preset(self, name: str) -> bool:
        """删除指定名称的排班预设并持久化。"""
        if self._is_running():
            return False
        before = len(self._stamina_presets)
        self._stamina_presets = [p for p in self._stamina_presets if p.name != name]
        if len(self._stamina_presets) == before:
            return False
        if self._active_stamina_preset == name:
            self._active_stamina_preset = ""
        self._refresh_stamina_preset_combo()
        self._on_prefs_changed()
        self._append_log(f"已删除排班预设「{name}」。")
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
            sp.valueChanged.connect(self._on_stamina_target_changed)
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
        self._on_stamina_target_changed()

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
        self._on_stamina_target_changed()

    def clear_stamina_queue(self) -> None:
        if self._is_running():
            return
        self._loading_prefs = True
        self._rebuild_queue_items(())
        self._loading_prefs = False
        self._on_stamina_target_changed()

    def _apply_default_queue(self) -> None:
        if self._is_running():
            return
        self._loading_prefs = True
        self._rebuild_queue_items(DEFAULT_STAMINA_QUEUE)
        self._loading_prefs = False
        self._on_stamina_target_changed()

    def _on_stamina_schedule_toggled(self, on: bool) -> None:
        if hasattr(self, "stamina_queue_bar"):
            self.stamina_queue_bar.setVisible(bool(on))
        if hasattr(self, "combo_stamina_cat"):
            self.combo_stamina_cat.setEnabled(not on and not self._is_running())
        if hasattr(self, "combo_stamina"):
            self.combo_stamina.setEnabled(not on and not self._is_running())
        self._on_stamina_target_changed()

    def _sync_stamina_card_copy(self) -> None:
        if hasattr(self, "lbl_queue_preview"):
            q_all = self.selected_stamina_queue()
            self.lbl_queue_preview.setText(f"顺序：{format_stamina_queue(q_all)}")
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.refresh_summaries()
        card = self.step_cards.get("stamina")
        if card is None:
            return
        sched_on = hasattr(self, "cb_stamina_schedule") and self.cb_stamina_schedule.isChecked()
        queue = self.selected_stamina_queue() if sched_on else ()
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

    def _on_stamina_target_changed(self) -> None:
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

    def refresh_status(self, *, force_probe: bool = False) -> None:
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
            menu.setStyleSheet(
                f"QMenu {{ background-color: {T.NAVY}; color: {T.IVORY}; border: 1px solid {T.GOLD}; "
                f"border-radius: 6px; padding: 6px 4px; }}"
                f"QMenu::item {{ background-color: transparent; color: {T.IVORY}; padding: 7px 22px 7px 14px; "
                f"margin: 1px 4px; border-radius: 4px; }}"
                f"QMenu::item:selected {{ background-color: {T.ROYAL}; color: {T.GOLD_HI}; }}"
                f"QMenu::item:disabled {{ color: {T.MIST}; }}"
                f"QMenu::separator {{ height: 1px; background: rgba(201, 169, 97, 85); margin: 5px 10px; }}"
            )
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
        """彻底关闭并退出程序（绕过「关闭时最小化到托盘」拦截）。"""
        self._force_quit = True
        self.close()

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
        return True

    def _confirm_post_run_action(self, action: str, countdown_s: int) -> bool:
        """展示防误触倒计时弹窗，返回 True 表示确认执行该收尾动作。"""
        dlg = PostActionCountdownDialog(action, countdown_s=countdown_s, parent=self)
        return dlg.exec() == int(QDialog.DialogCode.Accepted)

    def _execute_post_run_action(self, action: str) -> bool:
        """在日常全部成功后执行可选扩展收尾动作（退出软件 / 熄屏 / 休眠电脑）。"""
        act = normalize_post_run_action(action)
        if act in ("none", "close_game"):
            return False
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
        if hasattr(self, "btn_queue_del_preset"):
            has_active = bool(self._active_stamina_preset and any(p.name == self._active_stamina_preset for p in self._stamina_presets))
            self.btn_queue_del_preset.setEnabled(not running and has_active)
        if hasattr(self, "btn_reload_targets"):
            self.btn_reload_targets.setEnabled(not running)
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

    def start_run(self, *, resume: bool = False) -> None:
        if self._is_running():
            if self._active_auto_task:
                self._append_log(f"当前正在执行「{self._active_auto_task}」，请先停止后再启动日常行程。", logging.WARNING)
                show_info(self, "实机操控占用中", f"当前正在执行独立玩法「{self._active_auto_task}」，请先停止后再开始日常。")
            return
        step_ids = self.selected_step_ids()
        err = validate_launch_options(step_ids)
        if err:
            show_warning(self, "无法出发", err)
            return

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
                return

        if not find_game_windows(include_minimized=True) and resolve_launcher_path(self._launcher_path or None) is None:
            show_warning(
                self,
                "未找到官方启动器 [SR-2001]",
                "[SR-2001] 未检测到运行中的游戏，也未探测到 Launcher.exe。\n"
                "请先前往左侧「设置」页点击「自动探查」或「手动选择」绑定官方启动器。",
            )
            return
        if not self._confirm_window_geometry_before_run():
            return

        for card in self.step_cards.values():
            card.set_state("idle")
        self._stop_event.clear()
        self._current_step_id = ""
        self._run_started_at = time.monotonic()
        orig_fg = get_foreground_window()
        launcher_path = self._launcher_path or None
        post_action = self.selected_post_run_action()
        self._active_post_action = post_action
        close_after = post_action != "none"
        stamina_target = self.selected_stamina_target()
        stamina_queue = self.selected_stamina_queue() if self.cb_stamina_schedule.isChecked() else ()
        combat_cfg = self.selected_combat_config()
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
        self._worker = threading.Thread(
            target=self._run_worker,
            args=(step_ids, launcher_path, close_after, orig_fg, stamina_target, combat_cfg, resume, stamina_queue, need_simplified_check, retry_failed_step),
            daemon=True,
        )
        self._worker.start()
        self._set_running(True)
        self._log_overlay.set_mode(self.selected_log_overlay_mode())
        self._log_overlay.start_session("日常行程")
        tag = "断点续跑" if resume else "出发"
        target_label = f"排班 {format_stamina_queue(stamina_queue)}" if stamina_queue else stamina_target
        self._append_log(
            f"--- {tag}：日常行程 {' → '.join(step_ids)}"
            f"（历练：{target_label}，战斗：{combat_mode_label(combat_cfg.mode)} / 主C{combat_cfg.main_slot}号位）---"
        )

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
    ) -> None:
        source = None
        gw = None
        succeeded = False
        try:
            stop_check = lambda: self._stop_event.is_set() or is_stop_hotkey_pressed()
            gw = ensure_game_running(launcher_path, stop_check=stop_check)
            source = open_window_source(gw.hwnd, prefer="wgc")
            backend = Win32Input(hwnd=gw.hwnd, auto_foreground=True, background_keys=True)
            ctx = BotContext(
                source,
                input_backend=backend,
                dry_run=False,
                stop_check=stop_check,
                ensure_foreground=lambda: bring_to_foreground(gw.hwnd),
            )
            summary = run_daily_steps(
                ctx,
                step_ids=step_ids,
                on_step=self._bridge.step_state.emit,
                auto_enter_world=True,
                stamina_target=stamina_target,
                stamina_queue=stamina_queue or None,
                combat_config=combat_cfg,
                progress_path=self._progress_path,
                ledger_path=self._ledger_path,
                resume=resume,
                ensure_simplified_setup=need_simplified_check,
                on_simplified_checked=self._bridge.simplified_checked.emit,
                retry_failed_step=retry_failed_step,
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

    def start_pipeline_run(self) -> None:
        """执行独立「任务编排」页当前激活的自由组合方案。"""
        if self._is_running():
            owner = self._active_auto_task or "日常行程"
            self._append_log(f"当前正在执行「{owner}」，请先停止后再启动任务方案。", logging.WARNING)
            show_info(self, "实机操控占用中", f"当前正在执行「{owner}」，请先停止后再启动方案。")
            return
        items = self.selected_pipeline_items()
        if not items:
            show_warning(self, "无法出发", "当前方案未勾选任何小任务，请至少勾选 1 项后再出发。")
            return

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
                return

        if not find_game_windows(include_minimized=True) and resolve_launcher_path(self._launcher_path or None) is None:
            show_warning(
                self,
                "未找到官方启动器 [SR-2001]",
                "[SR-2001] 未检测到运行中的游戏，也未探测到 Launcher.exe。\n"
                "请先前往左侧「设置」页点击「自动探查」或「手动选择」绑定官方启动器。",
            )
            return
        if not self._confirm_window_geometry_before_run():
            return

        self.pipeline_panel.reset_all_states()
        self._stop_event.clear()
        self._current_step_id = ""
        self._run_started_at = time.monotonic()
        orig_fg = get_foreground_window()
        launcher_path = self._launcher_path or None
        post_action = self.selected_post_run_action()
        self._active_post_action = post_action
        close_after = post_action != "none"
        stamina_target = self.selected_stamina_target()
        stamina_queue = self.selected_stamina_queue() if self.cb_stamina_schedule.isChecked() else ()
        combat_cfg = self.selected_combat_config()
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
            ),
            daemon=True,
        )
        self._worker.start()
        self._set_running(True)
        self._log_overlay.set_mode(self.selected_log_overlay_mode())
        self._log_overlay.start_session(f"方案 · {profile_name}")
        names_chain = " → ".join(get_pipeline_task(it.task_id).name for it in items)
        self._append_log(f"--- 出发：自由方案「{profile_name}」{names_chain} ---")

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
    ) -> None:
        source = None
        gw = None
        succeeded = False
        try:
            stop_check = lambda: self._stop_event.is_set() or is_stop_hotkey_pressed()
            gw = ensure_game_running(launcher_path, stop_check=stop_check)
            source = open_window_source(gw.hwnd, prefer="wgc")
            backend = Win32Input(hwnd=gw.hwnd, auto_foreground=True, background_keys=True)
            ctx = BotContext(
                source,
                input_backend=backend,
                dry_run=False,
                stop_check=stop_check,
                ensure_foreground=lambda: bring_to_foreground(gw.hwnd),
            )
            summary = run_pipeline(
                ctx,
                items,
                profile_name=profile_name,
                on_item=self._bridge.pipeline_item_state.emit,
                auto_enter_world=True,
                stamina_target=stamina_target,
                stamina_queue=stamina_queue or None,
                combat_config=combat_cfg,
                progress_path=self._progress_path,
                ledger_path=self._ledger_path,
                data_dir=self._prefs_path.parent,
                resume=False,
                ensure_simplified_setup=need_simplified_check,
                on_simplified_checked=self._bridge.simplified_checked.emit,
                retry_failed_step=retry_failed_step,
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
        self._worker.start()
        self._set_running(True)
        self._log_overlay.set_mode(self.selected_log_overlay_mode())
        self._log_overlay.start_session(name)
        self._append_log(f"--- 出发：独立玩法「{name}」（{activity_id}）---")
        return True

    def _run_auto_worker(self, activity_id: str, name: str, fn, launcher_path: str | None, orig_fg: int, on_done) -> None:
        source = None
        gw = None
        ctx = None
        try:
            stop_check = lambda: self._stop_event.is_set() or is_stop_hotkey_pressed()
            gw = ensure_game_running(launcher_path, stop_check=stop_check)
            source = open_window_source(gw.hwnd, prefer="wgc")
            backend = Win32Input(hwnd=gw.hwnd, auto_foreground=True, background_keys=True)
            ctx = BotContext(
                source,
                input_backend=backend,
                dry_run=False,
                stop_check=stop_check,
                ensure_foreground=lambda: bring_to_foreground(gw.hwnd),
            )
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
        elapsed_suffix = ""
        if self._run_started_at is not None:
            elapsed_suffix = f"（用时 {format_elapsed_duration(time.monotonic() - self._run_started_at)}）"
            self._run_started_at = None
        self._active_auto_task = None
        self._worker = None
        self._set_running(False)
        is_user_stop = (not ok) and (extract_error_code(msg) == "SR-9001")
        lvl = logging.INFO if ok else (logging.WARNING if is_user_stop else logging.ERROR)
        self._append_log(
            f"=== {task_name} {'完成' if ok else '已停止'}{elapsed_suffix}：{msg} ===",
            lvl,
        )
        self._log_overlay.end_session(ok, f"{task_name} {'完成' if ok else '已停止'}{elapsed_suffix}：{msg}")
        self._notify_run_finished(ok, msg, task_label=task_name, elapsed_suffix=elapsed_suffix)
        if callable(on_done):
            try:
                on_done(ok, msg)
            except Exception as exc:  # noqa: BLE001
                self._append_log(f"独立玩法结束回调异常（已忽略）：{exc}", logging.WARNING)
        self.refresh_status()

    def request_stop(self) -> None:
        self._stop_event.set()
        self._append_log("已请求停止，等待当前步骤安全退出……", logging.WARNING)

    def _on_step_state(self, step_id: str, state: str, detail: str) -> None:
        if state == "running":
            self._current_step_id = step_id
        card = self.step_cards.get(step_id)
        if card is not None:
            card.set_state(state, detail)

    def _on_pipeline_item_state(self, uid: str, task_id: str, state: str, detail: str) -> None:
        if state == "running":
            self._current_step_id = task_id
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.set_item_state(uid, state, detail)

    def _on_finished(self, ok: bool, msg: str) -> None:
        elapsed_suffix = ""
        if self._run_started_at is not None:
            elapsed_suffix = f"（用时 {format_elapsed_duration(time.monotonic() - self._run_started_at)}）"
            self._run_started_at = None
        is_user_stop = (not ok) and (extract_error_code(msg) == "SR-9001")
        lvl = logging.INFO if ok else (logging.WARNING if is_user_stop else logging.ERROR)
        self._append_log(
            f"=== {'行程完成' if ok else '已停止'}{elapsed_suffix}：{msg} ===",
            lvl,
        )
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
        self._set_running(False)
        self._notify_run_finished(ok, msg, task_label="日常行程", elapsed_suffix=elapsed_suffix)
        self.refresh_resume_banner()
        self.refresh_ledger_stats()
        self.refresh_status()
        if ok and post_action not in ("none", "close_game"):
            self._execute_post_run_action(post_action)

    def _append_log(self, text: str, level: int = logging.INFO) -> None:
        if not (len(text) > 8 and text[2] == ":" and text[5] == ":"):
            text = f"{datetime.now():%H:%M:%S} {text}"
        self._session_log.write(text)
        line = log_to_html(text, level)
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
        self._timer.stop()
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
        logging.getLogger("svhp").removeHandler(self._log_handler)
        super().closeEvent(event)


def launch_gui() -> int:
    """启动 SVHP 「白银之城」风格启动器（未勾选不再弹出时展示启动免责声明）。"""
    set_windows_app_user_model_id()
    if QApplication.instance() is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv)
    app_icon = load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)
    win = LauncherWindow()
    win.show()
    if not win._skip_disclaimer:
        if not win.show_disclaimer_dialog(startup=True):
            win.quit_application()
            return 0
    return int(app.exec())
