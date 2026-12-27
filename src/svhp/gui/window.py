"""SVHP 主窗口：侧栏导航（今日行程 / 城中玩法 / 行动卷宗 / 设置 / 侦探守则）+ 一键自动启游清日常 + 实时卷宗日志。"""

from __future__ import annotations

import ctypes
import html
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QSizeGrip,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from svhp import __version__
from svhp.activities.base import ActivityHost
from svhp.capture import CaptureError, open_window_source
from svhp.config import (
    DAILY_LEDGER_PATH,
    DAILY_PROGRESS_PATH,
    DIAGNOSTICS_DIR,
    ERROR_CODES_DOC_URL,
    GITHUB_RELEASES_URL,
    GITHUB_REPO_URL,
    LAUNCHER_PREFS_PATH,
    OFFLINE_MAP_GITHUB_URL,
    REPO_ROOT,
)
from svhp.updater import (
    UpdateCheckResult,
    check_for_updates,
    format_version_tag,
    normalize_version_tag,
)
from svhp.diagnostics import (
    EnvCheckItem,
    SessionLogWriter,
    build_issue_diagnostic_summary,
    format_environment_check_report,
    run_environment_check,
    save_failure_snapshot,
)
from svhp.engine import BotContext, StopRequested, TaskTimeoutError
from svhp.errors import extract_error_code, format_error_message
from svhp.gui import theme as T
from svhp.gui.activities_page import ActivitiesPage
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
)
from svhp.input import Win32Input, is_stop_hotkey_pressed
from svhp.launcher import detect_launcher_path, ensure_game_running, launcher_from_exe_path, resolve_launcher_path
from svhp.ledger import (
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
    combat_mode_label,
    format_stamina_queue,
    normalize_combat_config,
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
    find_game_windows,
    get_foreground_window,
    is_admin,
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

_DISCLAIMER_ITEMS: tuple[tuple[str, str], ...] = (
    (
        "开源免费 · 谨防受骗",
        "本软件（SilverRoutine）为开源免费项目，仅供技术学习与个人体验交流，严禁任何形式的倒卖、付费打包或有偿代挂。若你通过付费渠道购得本软件，请立即申请退款维权。",
    ),
    (
        "第三方工具 · 与官方无关",
        "本软件由开源社区独立开发，与《白银之城》游戏官方及开发商无任何隶属、合作或授权关系，亦不内置任何受版权保护的游戏原画或素材。",
    ),
    (
        "纯视觉模拟 · 坚守安全底线",
        "本软件仅读取屏幕图像并模拟正常人手键鼠操作，不读写内存、不注入进程、不修改网络封包、不绕过反作弊机制；严禁并硬拦截登录代填、验证码处理及一切充值/购买/消费行为。",
    ),
    (
        "账号风险 · 使用者自行承担",
        "游戏官方《用户协议》与公平运营声明通常禁止使用第三方自动化工具。本软件无法承诺 100% 账号安全，因使用本软件可能造成的警告、限制、封禁或其他损失，均由使用者自行承担，开发者不承担任何法律或连带责任。",
    ),
    (
        "按现状提供 · 随时 F8 急停",
        "本软件按「现状（AS-IS）」提供，不保证适配全部系统环境或游戏版本更新；运行期间随时可按 F8 或点击「停止」立即中止操作。",
    ),
)


APP_USER_MODEL_ID = "SilverRoutine.App.1"
_APP_ICON_REL = Path("assets") / "icon" / "silver_routine.ico"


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


class DisclaimerDialog(QDialog):
    """启动免责声明弹窗：与 SVHP 液银古铜 / 液态玻璃主题统一，支持勾选「我已知晓，不再弹出」。"""

    def __init__(self, *, skip_checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle("SilverRoutine · 使用前免责声明")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setFixedSize(650, 540)
        self.setStyleSheet(T.stylesheet())

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)

        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("SILVER ROUTINE  ·  DISCLAIMER")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.reject)
        outer.addWidget(title_bar)

        body = QVBoxLayout()
        body.setContentsMargins(24, 16, 24, 20)
        body.setSpacing(12)

        hdr = QHBoxLayout()
        hdr.setSpacing(10)
        hdr.addWidget(_label("使用前必读 · 免责声明", "serif", 15.5, T.GOLD_HI, bold=True))
        hdr.addStretch(1)
        hdr.addWidget(_label("开源免费 · 风险自担", "sans", 8.8, T.AMBER, bold=True))
        body.addLayout(hdr)

        sub = _label(
            "欢迎使用《白银之城》纯视觉辅助软件 SilverRoutine。在继续使用前，请仔细阅读并确认以下条款：",
            "sans", 9.0, T.MIST,
        )
        sub.setWordWrap(True)
        body.addWidget(sub)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.viewport().setStyleSheet("background: transparent;")
        wrap = QWidget()
        wrap.setStyleSheet("background: transparent;")
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(0, 0, 2, 0)
        card = OrnateCard(notch=False, alpha=170, variant="silver")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(10)
        for idx, (head_txt, detail_txt) in enumerate(_DISCLAIMER_ITEMS, 1):
            item_lbl = _label(
                f'<span style="color:{T.GOLD_HI};font-weight:bold">{idx}. {html.escape(head_txt)}：</span>'
                f'<span style="color:{T.IVORY}">{html.escape(detail_txt)}</span>',
                "sans", 9.0, T.IVORY,
            )
            item_lbl.setTextFormat(Qt.TextFormat.RichText)
            item_lbl.setWordWrap(True)
            cl.addWidget(item_lbl)
        cl.addStretch(1)
        wl.addWidget(card)
        scroll.setWidget(wrap)
        body.addWidget(scroll, 1)

        self.chk_dont_show = QCheckBox("我已知晓上述免责声明并自愿承担风险，下次启动不再弹出")
        self.chk_dont_show.setChecked(bool(skip_checked))
        body.addWidget(self.chk_dont_show)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        self.btn_exit = GoldButton("退出程序", compact=False)
        self.btn_exit.setMinimumWidth(118)
        self.btn_exit.clicked.connect(self.reject)
        self.btn_accept = GoldButton("我已知晓，进入程序", primary=True)
        self.btn_accept.setMinimumWidth(188)
        self.btn_accept.clicked.connect(self.accept)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_exit)
        btn_row.addWidget(self.btn_accept)
        body.addLayout(btn_row)

        outer.addLayout(body, 1)

    @property
    def dont_show_again(self) -> bool:
        return bool(self.chk_dont_show.isChecked())


@dataclass(frozen=True)
class LauncherPrefs:
    selected_steps: list[str]
    launcher_path: str = ""
    close_game_after: bool = False
    stamina_target: str = DEFAULT_STAMINA_TARGET
    combat: CombatConfig = field(default_factory=CombatConfig)
    stamina_schedule_enabled: bool = False
    stamina_queue: tuple[StaminaPlanItem, ...] = ()
    liquid_glass: bool = False
    skip_disclaimer: bool = False
    simplified_combat_checked: bool = False
    ignored_update_version: str = ""
    notify_on_finish: bool = True


class _Bridge(QObject):
    log_line = Signal(str, int)
    step_state = Signal(str, str, str)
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
        close_after = bool(raw.get("close_game_after", False))
        stamina_target = resolve_stamina_target(raw.get("stamina_target")).name
        combat = normalize_combat_config(raw.get("combat"))
        schedule_enabled = bool(raw.get("stamina_schedule_enabled", False))
        stamina_queue = normalize_stamina_queue(raw.get("stamina_queue"))
        liquid_glass = bool(raw.get("liquid_glass", False))
        skip_disclaimer = bool(raw.get("skip_disclaimer", False))
        simplified_combat_checked = bool(raw.get("simplified_combat_checked", False))
        ignored_update_version = normalize_version_tag(str(raw.get("ignored_update_version") or ""))
        notify_on_finish = bool(raw.get("notify_on_finish", True))
        return LauncherPrefs(
            selected_steps=steps,
            launcher_path=launcher_path,
            close_game_after=close_after,
            stamina_target=stamina_target,
            combat=combat,
            stamina_schedule_enabled=schedule_enabled,
            stamina_queue=stamina_queue,
            liquid_glass=liquid_glass,
            skip_disclaimer=skip_disclaimer,
            simplified_combat_checked=simplified_combat_checked,
            ignored_update_version=ignored_update_version,
            notify_on_finish=notify_on_finish,
        )
    except Exception:
        return default


def save_launcher_prefs(prefs: LauncherPrefs, path: Path = LAUNCHER_PREFS_PATH) -> None:
    """持久化启动器偏好设置至 data/launcher_prefs.json。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "selected_steps": list(prefs.selected_steps),
            "launcher_path": str(prefs.launcher_path or "").strip(),
            "close_game_after": bool(prefs.close_game_after),
            "stamina_target": resolve_stamina_target(prefs.stamina_target).name,
            "combat": normalize_combat_config(prefs.combat).to_dict(),
            "stamina_schedule_enabled": bool(prefs.stamina_schedule_enabled),
            "stamina_queue": [item.to_dict() for item in normalize_stamina_queue(prefs.stamina_queue)],
            "liquid_glass": bool(prefs.liquid_glass),
            "skip_disclaimer": bool(prefs.skip_disclaimer),
            "simplified_combat_checked": bool(prefs.simplified_combat_checked),
            "ignored_update_version": normalize_version_tag(prefs.ignored_update_version),
            "notify_on_finish": bool(prefs.notify_on_finish),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        logging.getLogger("svhp").warning("保存启动器配置失败（已忽略）：%s", exc)


def load_selected_steps(valid_ids: Sequence[str], path: Path = LAUNCHER_PREFS_PATH) -> list[str]:
    return load_launcher_prefs(valid_ids, path).selected_steps


def save_selected_steps(step_ids: Sequence[str], path: Path = LAUNCHER_PREFS_PATH) -> None:
    cur = load_launcher_prefs(step_ids, path)
    save_launcher_prefs(
        LauncherPrefs(
            selected_steps=list(step_ids),
            launcher_path=cur.launcher_path,
            close_game_after=cur.close_game_after,
            stamina_target=cur.stamina_target,
            combat=cur.combat,
            stamina_schedule_enabled=cur.stamina_schedule_enabled,
            stamina_queue=cur.stamina_queue,
            liquid_glass=cur.liquid_glass,
            skip_disclaimer=cur.skip_disclaimer,
            simplified_combat_checked=cur.simplified_combat_checked,
            ignored_update_version=cur.ignored_update_version,
            notify_on_finish=cur.notify_on_finish,
        ),
        path,
    )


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
    ) -> None:
        super().__init__()
        enable_dpi_awareness()
        self._prefs_path = Path(prefs_path) if prefs_path is not None else LAUNCHER_PREFS_PATH
        self._progress_path = Path(progress_path) if progress_path is not None else DAILY_PROGRESS_PATH
        self._ledger_path = Path(ledger_path) if ledger_path is not None else DAILY_LEDGER_PATH
        self._logs_dir = Path(logs_dir) if logs_dir is not None else (self._prefs_path.parent / "logs")
        self._session_log = SessionLogWriter(self._logs_dir)
        self._env_check_dlg: QDialog | None = None
        self._current_step_id: str = ""
        self._loading_prefs = True
        prefs = load_launcher_prefs([s.id for s in DAILY_STEPS], self._prefs_path)
        self._launcher_path: str = prefs.launcher_path
        self._initial_selected = set(prefs.selected_steps)
        self._initial_close_after = prefs.close_game_after
        self._initial_stamina_target = prefs.stamina_target
        self._initial_combat = prefs.combat
        self._initial_schedule_enabled = prefs.stamina_schedule_enabled
        self._initial_stamina_queue = prefs.stamina_queue or DEFAULT_STAMINA_QUEUE
        self._initial_liquid_glass = bool(prefs.liquid_glass)
        self._skip_disclaimer = bool(prefs.skip_disclaimer)
        self._simplified_combat_checked = bool(prefs.simplified_combat_checked)
        self._ignored_update_version = normalize_version_tag(prefs.ignored_update_version)
        self._initial_notify_on_finish = bool(prefs.notify_on_finish)
        self._pending_update: UpdateCheckResult | None = None
        self._update_check_scheduled = False
        self._update_checking = False
        self._run_started_at: float | None = None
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
        self.refresh_status()
        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self.refresh_status)
        self._timer.start()
        self._update_timer = QTimer(self)
        self._update_timer.setSingleShot(True)
        self._update_timer.setInterval(1500)
        self._update_timer.timeout.connect(self._start_silent_update_check)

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
        dossier_page = self._build_dossier()
        settings_page = self._build_settings_center()
        codex_page = self._build_codex()
        self._activities_page = ActivitiesPage(self._activity_host)

        self.pages.addWidget(itinerary_page)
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

        self.btn_update_download = GoldButton("前往下载", primary=True, compact=True)
        self.btn_update_download.setMinimumWidth(96)
        self.btn_update_download.clicked.connect(self.open_update_release_page)
        self.btn_update_ignore = GoldButton("忽略此版", compact=True)
        self.btn_update_ignore.setMinimumWidth(88)
        self.btn_update_ignore.clicked.connect(self.ignore_pending_update)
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
        page, lay = self._page()
        now = datetime.now()
        lay.addWidget(SectionHeader(
            "今日行程", "Itinerary",
            f"{now.month} 月 {now.day} 日 · 周{_WEEKDAYS[now.weekday()]}　｜　未开游戏自动拉起启动器，结束后自动切回原窗口，全程 F8 急停",
        ))

        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        self.tile_window = StatusTile("WINDOW", "游戏窗口")
        self.tile_admin = StatusTile("PRIVILEGE", "运行权限")
        self.tile_launcher = StatusTile("LAUNCHER", "启动器 · 点此修改", clickable=True)
        self.tile_launcher.clicked.connect(lambda: self._switch_page(3))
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
        self.combo_stamina_cat.setMinimumWidth(98)
        for cat in STAMINA_CATEGORIES:
            self.combo_stamina_cat.addItem(cat, cat)
        cat_idx = self.combo_stamina_cat.findData(init_spec.category)
        if cat_idx >= 0:
            self.combo_stamina_cat.setCurrentIndex(cat_idx)
        self.combo_stamina_cat.currentIndexChanged.connect(self._on_stamina_category_changed)
        head.addWidget(self.combo_stamina_cat)

        self.combo_stamina = QComboBox()
        self.combo_stamina.setMinimumWidth(196)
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
        for cat in STAMINA_CATEGORIES:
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
            str(self.combo_queue_cat.currentData() or STAMINA_CATEGORIES[0]),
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

        self._queue_items_host = QWidget()
        self._queue_items_host.setStyleSheet("background: transparent;")
        self._queue_items_grid = QGridLayout(self._queue_items_host)
        self._queue_items_grid.setContentsMargins(0, 0, 0, 0)
        self._queue_items_grid.setHorizontalSpacing(14)
        self._queue_items_grid.setVerticalSpacing(6)
        q_outer.addWidget(self._queue_items_host)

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

        # 主行动栏（极致纯粹：自动关游戏开关 + 停止 + 唯一鎏金主按钮；低频启动器配置归位设置页）
        bar = OrnateCard(notch=False, alpha=175, variant="silver")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(18, 11, 18, 11)
        bl.setSpacing(12)
        self.cb_close_after = DiamondCheck("完成后自动关闭游戏")
        self.cb_close_after.setToolTip("默认保持开启，日常结束后自动切回你原本使用的窗口")
        self.cb_close_after.setChecked(self._initial_close_after)
        self.cb_close_after.toggled.connect(self._on_prefs_changed)
        self.btn_stop = GoldButton("停 止")
        self.btn_stop.setMinimumWidth(104)
        self.btn_stop.setEnabled(False)
        self.btn_start = GoldButton("开始日常", primary=True)
        self.btn_start.setMinimumWidth(156)
        self.btn_start.clicked.connect(self.start_run)
        self.btn_stop.clicked.connect(self.request_stop)
        bl.addWidget(self.cb_close_after, 1)
        bl.addWidget(self.btn_stop)
        bl.addWidget(self.btn_start)
        lay.addWidget(bar)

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
            lambda key: (self.log_brief.clear() if key == "clear" else self._switch_page(2))
        )
        log_hdr.addWidget(log_links)
        vl.addLayout(log_hdr)
        self.log_brief = QPlainTextEdit()
        self.log_brief.setReadOnly(True)
        self.log_brief.setMaximumBlockCount(300)
        self.log_brief.setPlaceholderText("点击「开始日常」后将自动启动游戏并清理所选行程，此处实时滚动日志……")
        vl.addWidget(self.log_brief)
        lay.addWidget(brief, 1)

        self._loading_prefs = False
        self._sync_stamina_card_copy()
        self._update_count()
        self.refresh_resume_banner()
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

        # 卡片三：界面风格与收尾提醒
        visual_card = OrnateCard(notch=False, alpha=170, variant="silver")
        vl_vis = QVBoxLayout(visual_card)
        vl_vis.setContentsMargins(22, 16, 22, 16)
        vl_vis.setSpacing(8)
        vl_vis.addWidget(_label("界面视觉风格与收尾提醒", "serif", 11.5, T.GOLD_HI, bold=True))
        self.cb_liquid_glass = DiamondCheck("启用液态玻璃视觉效果")
        self.cb_liquid_glass.setToolTip("默认关闭；开启后将切换为半透明液银玻璃卡片、镜面折射高光与棱镜亮边，实时生效")
        self.cb_liquid_glass.setChecked(self._initial_liquid_glass)
        self.cb_liquid_glass.toggled.connect(self._on_liquid_glass_toggled)
        vl_vis.addWidget(self.cb_liquid_glass)
        self.cb_notify_on_finish = DiamondCheck("任务完成或异常停止时，在后台温和闪烁任务栏提醒")
        self.cb_notify_on_finish.setToolTip("仅在软件窗口不在前台时调用系统任务栏温和闪烁提醒，绝不强抢焦点或弹窗打断")
        self.cb_notify_on_finish.setChecked(self._initial_notify_on_finish)
        self.cb_notify_on_finish.toggled.connect(self._on_prefs_changed)
        vl_vis.addWidget(self.cb_notify_on_finish)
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
        self.btn_env_check.setMinimumWidth(124)
        self.btn_env_check.setToolTip("只读检测管理员权限、系统缩放、启动器路径、游戏窗口 16:9 比例、抓帧与 OCR 引擎")
        self.btn_env_check.clicked.connect(self.open_environment_check_dialog)
        self.btn_copy_diag = GoldButton("复制诊断信息", compact=True)
        self.btn_copy_diag.setMinimumWidth(124)
        self.btn_copy_diag.setToolTip("汇总已脱敏的版本、错误码、分辨率体检、最近失败快照与日志尾部到剪贴板，便于提交 GitHub Issue")
        self.btn_copy_diag.clicked.connect(self.copy_diagnostic_summary)
        self.btn_open_diag = GoldButton("打开诊断目录", compact=True)
        self.btn_open_diag.setMinimumWidth(124)
        self.btn_open_diag.clicked.connect(self.open_diagnostics_dir)
        self.btn_open_data = GoldButton("打开数据目录", compact=True)
        self.btn_open_data.setMinimumWidth(124)
        self.btn_open_data.setToolTip("打开 data/ 配置、进度与脱敏运行日志目录（便携版升级时请保留此目录）")
        self.btn_open_data.clicked.connect(self.open_data_dir)
        row.addWidget(self.btn_env_check)
        row.addStretch(1)
        row.addWidget(self.btn_copy_diag)
        row.addWidget(self.btn_open_diag)
        row.addWidget(self.btn_open_data)
        btn = GoldButton("清空卷宗", compact=True)
        btn.setMinimumWidth(96)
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
                self.lbl_update_banner.setText(
                    f'<span style="color:{T.GOLD_HI};font-weight:bold">◆ 发现新版本 {html.escape(tag_disp)}</span>'
                    f'&nbsp;&nbsp;<span style="color:{T.SILVER}">当前 v{html.escape(__version__)} · 可前往 GitHub Release 下载更新</span>'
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
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._update_check_scheduled:
            self._update_check_scheduled = True
            self._update_timer.start()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "_grip"):
            root = self.centralWidget()
            self._grip.move(root.width() - self._grip.width() - 2, root.height() - self._grip.height() - 2)

    def selected_step_ids(self) -> list[str]:
        return [s.id for s in DAILY_STEPS if self.step_cards[s.id].isChecked()]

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

    def current_prefs(self) -> LauncherPrefs:
        return LauncherPrefs(
            selected_steps=self.selected_step_ids(),
            launcher_path=self._launcher_path,
            close_game_after=self.cb_close_after.isChecked(),
            stamina_target=self.selected_stamina_target(),
            combat=self.selected_combat_config(),
            stamina_schedule_enabled=self.cb_stamina_schedule.isChecked() if hasattr(self, "cb_stamina_schedule") else False,
            stamina_queue=self.selected_stamina_queue(),
            liquid_glass=self.cb_liquid_glass.isChecked() if hasattr(self, "cb_liquid_glass") else self._initial_liquid_glass,
            skip_disclaimer=bool(getattr(self, "_skip_disclaimer", False)),
            simplified_combat_checked=bool(getattr(self, "_simplified_combat_checked", False)),
            ignored_update_version=normalize_version_tag(getattr(self, "_ignored_update_version", "")),
            notify_on_finish=self.cb_notify_on_finish.isChecked() if hasattr(self, "cb_notify_on_finish") else self._initial_notify_on_finish,
        )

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

        if reload:
            s = summarize_ledger(entries)
            self.tile_ledger_streak.set_value(
                f"{s.streak_days} 天（近7天活跃 {s.week_days_active} 天）",
                T.JADE if s.streak_days > 0 else T.MIST,
            )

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

    def open_environment_check_dialog(self, *, items: list[EnvCheckItem] | None = None) -> QDialog:
        """执行纯只读一键环境体检并展示结果弹窗（带 SR-xxxx 错误码与修复建议）。"""
        checked = (
            list(items)
            if items is not None
            else run_environment_check(launcher_path=self._launcher_path or None)
        )
        report_text = format_environment_check_report(checked, app_version=__version__)

        if self._env_check_dlg is not None:
            try:
                self._env_check_dlg.close()
            except Exception:
                pass
            self._env_check_dlg = None

        dlg = QDialog(self)
        dlg.setWindowTitle(f"SilverRoutine · 一键环境体检 v{__version__}")
        dlg.setStyleSheet(
            "QDialog { background: #10162B; color: #EFE7D4; font-size: 12px; }"
            "QScrollArea { border: none; background: transparent; }"
        )
        vl = QVBoxLayout(dlg)
        vl.setContentsMargins(16, 14, 16, 14)
        vl.setSpacing(10)

        err_cnt = sum(1 for it in checked if it.status == "error")
        warn_cnt = sum(1 for it in checked if it.status == "warn")
        if err_cnt == 0 and warn_cnt == 0:
            hdr_txt, hdr_col = "✓ 全部体检项均通过，当前环境可直接运行。", T.JADE
        elif err_cnt == 0:
            hdr_txt, hdr_col = f"⚠ 检测到 {warn_cnt} 项提醒，建议按下方指引检查（仍可尝试运行）。", "#E8B058"
        else:
            hdr_txt, hdr_col = f"✕ 检测到 {err_cnt} 项异常、{warn_cnt} 项提醒，请先按错误码指引处理。", "#F06A5A"
        hdr = _label(hdr_txt, "serif", 11.2, hdr_col, bold=True)
        hdr.setWordWrap(True)
        vl.addWidget(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 4, 0)
        bl.setSpacing(8)

        badge_map = {
            "ok": ("✓ 通过", T.JADE),
            "warn": ("⚠ 提醒", "#E8B058"),
            "error": ("✕ 异常", "#F06A5A"),
        }
        for it in checked:
            card = OrnateCard(notch=False, alpha=170, variant="silver")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 10, 14, 10)
            cl.setSpacing(4)
            top = QHBoxLayout()
            top.addWidget(_label(it.name, "sans", 9.6, T.GOLD_HI, bold=True))
            if it.error_code:
                top.addWidget(_label(f"[{it.error_code}]", "mono", 9.0, "#F0B35A", bold=True))
            top.addStretch(1)
            b_txt, b_col = badge_map.get(it.status, (it.status, T.MIST))
            top.addWidget(_label(b_txt, "sans", 9.2, b_col, bold=True))
            cl.addLayout(top)
            lbl_sum = _label(it.summary, "sans", 9.0, T.IVORY)
            lbl_sum.setWordWrap(True)
            cl.addWidget(lbl_sum)
            if it.advice:
                lbl_adv = _label(f"建议：{it.advice}", "sans", 8.6, T.MIST)
                lbl_adv.setWordWrap(True)
                cl.addWidget(lbl_adv)
            bl.addWidget(card)
        bl.addStretch(1)
        scroll.setWidget(body)
        vl.addWidget(scroll, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_copy = GoldButton("复制体检报告", compact=True)

        def _copy_report() -> None:
            cb = QGuiApplication.clipboard()
            if cb is not None:
                cb.setText(report_text)
            self._append_log("已复制脱敏环境体检报告到剪贴板。")

        btn_copy.clicked.connect(_copy_report)
        btn_doc = GoldButton("错误码速查", compact=True)
        btn_doc.clicked.connect(self.open_error_codes_doc)
        btn_close = GoldButton("关闭", compact=True)
        btn_close.clicked.connect(dlg.close)
        btn_row.addWidget(btn_copy)
        btn_row.addWidget(btn_doc)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        vl.addLayout(btn_row)

        dlg.resize(560, 480)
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
        specs = stamina_targets_by_category(category) or stamina_targets_by_category(STAMINA_CATEGORIES[0])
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

    def _on_stamina_category_changed(self) -> None:
        cat = str(self.combo_stamina_cat.currentData() or STAMINA_CATEGORIES[0])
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
        cat = str(self.combo_queue_cat.currentData() or STAMINA_CATEGORIES[0])
        self._populate_stamina_combo(self.combo_queue_target, cat)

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
        card = self.step_cards.get("stamina")
        if card is None:
            return
        sched_on = hasattr(self, "cb_stamina_schedule") and self.cb_stamina_schedule.isChecked()
        queue = self.selected_stamina_queue() if sched_on else ()
        if hasattr(self, "lbl_queue_preview"):
            q_all = self.selected_stamina_queue()
            self.lbl_queue_preview.setText(f"顺序：{format_stamina_queue(q_all)}")
        spec = resolve_stamina_target(self.selected_stamina_target())
        if sched_on and queue:
            prefix = "多本排班"
            target_txt = format_stamina_queue(queue)
        else:
            prefix = spec.category
            target_txt = spec.name
        if hasattr(self, "combo_main_slot"):
            cfg = self.selected_combat_config()
            if not (sched_on and queue) and not spec.allow_double:
                mult_txt = f"单次{spec.single_cost}"
            else:
                mult_txt = "单倍30" if cfg.claim_mode == "single" else "双倍优先"
            tier_seg = f" · {stage_tier_label(cfg.stage_tier)}" if cfg.stage_tier else ""
            card.desc = f"{prefix} · {target_txt} · {combat_mode_label(cfg.mode)} · {mult_txt}{tier_seg}"
            card.setToolTip(
                f"{prefix}：{target_txt} · 领奖：{mult_txt} · 阶级：{stage_tier_label(cfg.stage_tier)} · "
                f"战斗：{combat_mode_label(cfg.mode)} / 主C {cfg.main_slot} 号位"
            )
        else:
            card.desc = f"{prefix} · {target_txt}"
            card.setToolTip(card.desc)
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
            QMessageBox.information(
                self,
                "未自动探查到启动器",
                "未在注册表、运行中进程或常见目录找到《白银之城》官方启动器。\n"
                "请点击旁边的「手动选择」直接选中 Launcher.exe。",
            )
            return
        self._launcher_path = str(found)
        self._on_prefs_changed()
        self.refresh_status()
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
        self._on_prefs_changed()
        self.refresh_status()
        self._append_log(f"已手动绑定启动器：{normalized}")

    def refresh_status(self) -> None:
        admin = is_admin()
        self.tile_admin.set_value("管理员 · 就绪" if admin else "普通用户 · 请提权", T.JADE if admin else T.AMBER)
        self.lbl_side_admin.setText("◇ 管理员权限" if admin else "◇ 普通权限")

        resolved = resolve_launcher_path(self._launcher_path or None)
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
        wins = find_game_windows(include_minimized=True)
        if not wins:
            self.tile_window.set_value("未启动 · 开始时自动拉起", "#E0A458")
            self.tile_window.setToolTip("未检测到运行中的《白银之城》窗口，点击开始日常时将自动拉起官方启动器。")
            return
        w = wins[0]
        if w.is_minimized:
            self.tile_window.set_value("已最小化 · 开始时自动恢复", "#E0A458")
            self.tile_window.setToolTip("游戏窗口已最小化，开始执行时会自动恢复至前台。")
            return
        geom = diagnose_window_geometry(w.client_width, w.client_height)
        if geom.ok:
            self.tile_window.set_value(
                f"{w.client_width}×{w.client_height} · {'前台' if w.is_foreground else '后台'}",
                T.JADE,
            )
        else:
            self.tile_window.set_value(f"{w.client_width}×{w.client_height} · {geom.summary}", "#E0A458")
        self.tile_window.setToolTip(geom.advice)

    def _confirm_window_geometry_before_run(self) -> bool:
        """若已检测到非最小化的游戏窗口且比例/分辨率异常，启动前给出温和防呆提示。"""
        wins = find_game_windows(include_minimized=False)
        if not wins:
            return True
        w = wins[0]
        geom = diagnose_window_geometry(w.client_width, w.client_height)
        if geom.ok:
            return True
        reply = QMessageBox.warning(
            self,
            "建议调整游戏窗口分辨率 [SR-1003]",
            f"[SR-1003] 检测到当前游戏客户区为 {w.client_width}×{w.client_height}（{geom.summary}）。\n\n"
            f"{geom.advice}\n\n"
            "是否仍要以当前窗口继续尝试？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _notify_run_finished(self) -> None:
        """任务完成或停止时，若开启提醒且窗口不在前台，温和闪烁任务栏而不抢焦点。"""
        if not hasattr(self, "cb_notify_on_finish") or not self.cb_notify_on_finish.isChecked():
            return
        if not self.isActiveWindow():
            QApplication.alert(self, 0)

    def _is_running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _set_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_auto_launcher.setEnabled(not running)
        self.btn_manual_launcher.setEnabled(not running)
        self.cb_close_after.setEnabled(not running)
        self.cb_stamina_schedule.setEnabled(not running)
        self.combo_stamina_cat.setEnabled(not running and not self.cb_stamina_schedule.isChecked())
        self.combo_stamina.setEnabled(not running and not self.cb_stamina_schedule.isChecked())
        self.combo_queue_cat.setEnabled(not running)
        self.combo_queue_target.setEnabled(not running)
        self.spin_queue_rounds.setEnabled(not running)
        self.btn_queue_add.setEnabled(not running)
        self.btn_queue_clear.setEnabled(not running)
        self.btn_queue_preset.setEnabled(not running)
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
        if hasattr(self, "btn_recheck_simplified"):
            self.btn_recheck_simplified.setEnabled(not running and self._simplified_combat_checked)
        self._sync_sub_q_checks()
        for card in self.step_cards.values():
            card.setEnabled(not running)
        if hasattr(self, "_activities_page"):
            self._activities_page.set_auto_busy(running)

    def start_run(self, *, resume: bool = False) -> None:
        if self._is_running():
            if self._active_auto_task:
                self._append_log(f"当前正在执行「{self._active_auto_task}」，请先停止后再启动日常行程。", logging.WARNING)
                QMessageBox.information(self, "实机操控占用中", f"当前正在执行独立玩法「{self._active_auto_task}」，请先停止后再开始日常。")
            return
        step_ids = self.selected_step_ids()
        err = validate_launch_options(step_ids)
        if err:
            QMessageBox.warning(self, "无法出发", err)
            return

        if not is_admin():
            reply = QMessageBox.warning(
                self,
                "建议以管理员权限运行 [SR-1001]",
                "[SR-1001] 《白银之城》官方启动器与游戏本体以管理员权限运行。\n"
                "当前为普通权限，模拟点击大概率会被 Windows 拦截。\n\n"
                "请关闭后右键主程序选择「以管理员身份运行」重新打开。\n"
                "是否仍要继续尝试？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        if not find_game_windows(include_minimized=True) and resolve_launcher_path(self._launcher_path or None) is None:
            QMessageBox.warning(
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
        close_after = self.cb_close_after.isChecked()
        stamina_target = self.selected_stamina_target()
        stamina_queue = self.selected_stamina_queue() if self.cb_stamina_schedule.isChecked() else ()
        combat_cfg = self.selected_combat_config()
        need_simplified_check = (
            not self._simplified_combat_checked
            and "stamina" in step_ids
            and combat_cfg.mode in ("auto", "simplified")
        )
        self._worker = threading.Thread(
            target=self._run_worker,
            args=(step_ids, launcher_path, close_after, orig_fg, stamina_target, combat_cfg, resume, stamina_queue, need_simplified_check),
            daemon=True,
        )
        self._worker.start()
        self._set_running(True)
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

    def run_auto_activity(self, activity_id: str, name: str, fn, *, on_done=None) -> bool:
        """统一调度独立自动玩法，与日常一条龙互斥并复用唤醒/WGC/F8/诊断快照。"""
        if self._is_running():
            owner = self._active_auto_task or "日常行程"
            self._append_log(f"无法启动「{name}」：当前正在执行「{owner}」，请先停止。", logging.WARNING)
            QMessageBox.information(self, "实机操控占用中", f"当前正在执行「{owner}」，请先停止后再启动「{name}」。")
            return False

        if not is_admin():
            reply = QMessageBox.warning(
                self,
                "建议以管理员权限运行 [SR-1001]",
                "[SR-1001] 《白银之城》官方启动器与游戏本体以管理员权限运行。\n"
                "当前为普通权限，模拟点击大概率会被 Windows 拦截。\n\n"
                "请关闭后右键主程序选择「以管理员身份运行」重新打开。\n"
                "是否仍要继续尝试？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return False

        if not find_game_windows(include_minimized=True) and resolve_launcher_path(self._launcher_path or None) is None:
            QMessageBox.warning(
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
        self._notify_run_finished()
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
        for card in self.step_cards.values():
            if card.state == "running":
                card.set_state("failed", msg)
        self._current_step_id = ""
        self._worker = None
        self._set_running(False)
        self._notify_run_finished()
        self.refresh_resume_banner()
        self.refresh_ledger_stats()
        self.refresh_status()

    def _append_log(self, text: str, level: int = logging.INFO) -> None:
        if not (len(text) > 8 and text[2] == ":" and text[5] == ":"):
            text = f"{datetime.now():%H:%M:%S} {text}"
        self._session_log.write(text)
        line = log_to_html(text, level)
        for view in (self.log_brief, self.log_full):
            view.appendHtml(line)
            sb = view.verticalScrollBar()
            sb.setValue(sb.maximum())

    def closeEvent(self, event) -> None:  # noqa: N802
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
            win.close()
            return 0
    return int(app.exec())
