"""多定时计划管理、命令行参数预览与一键试跑助手弹窗（液银古铜 / 液态玻璃风格）。

职责：
- 在 data/schedules.json 持久化管理多条定时计划（首次自动平滑接管 SilverRoutine_Daily）；
- 支持新建 / 复制 / 删除计划、单条写入或一键全部同步至 Windows 任务计划程序；
- 实时生成 SilverRoutine.exe（或源码模式）命令行与分段路径/参数一键复制；
- 提供双模式「一键试跑」：
  1. 立即试跑（当前窗口）：默认防误退出/熄屏/休眠，通知自动带 [试跑] 标记（或可勾选跳过推送）；
  2. 触发系统计划任务（schtasks /Run）：用于最终端到端验收系统计划任务触发链路。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
import subprocess

from PySide6.QtCore import Qt, QTime
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSpinBox,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from svhp.config import APP_ROOT, LATEST_LOG_PATH, SCHEDULES_PATH
from svhp.gui import theme as T
from svhp.gui.dialogs import show_confirm, show_info, show_warning
from svhp.gui.prefs import POST_RUN_ACTIONS, load_app_icon
from svhp.gui.theme import font
from svhp.gui.widgets import Backdrop, DiamondCheck, GoldButton, OrnateCard, TitleBar
from svhp.scheduler import (
    DEFAULT_AUTO_DELAY_S,
    DEFAULT_SCHEDULE_TASK_NAME,
    MAX_AUTO_DELAY_S,
    MAX_SCHEDULE_PLANS,
    WEEKDAY_OPTIONS,
    LaunchOptions,
    RunnerFn,
    ScheduleConfig,
    ScheduledPlan,
    ScheduleStore,
    WindowsTaskStatus,
    build_launch_args,
    create_windows_task,
    delete_windows_task,
    load_schedule_store,
    make_unique_task_name,
    new_plan_id,
    normalize_task_name,
    open_task_scheduler_gui,
    query_windows_task,
    query_windows_tasks_batch,
    resolve_launch_executable,
    run_windows_task_now,
    save_schedule_store,
    sync_all_plans_to_windows,
)


def _lbl(
    text: str,
    kind: str = "sans",
    size: float = 9.2,
    color: str | None = None,
    *,
    bold: bool = False,
) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color:{color or T.IVORY}; background: transparent;")
    return lbl


def _parse_qtime(hm: str) -> QTime:
    parts = str(hm or "").split(":")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        hh, mm = int(parts[0]), int(parts[1])
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return QTime(hh, mm)
    return QTime(8, 0)


def check_automas_app_root_path(app_root: Path | str) -> tuple[bool, str]:
    """轻量自检程序目录路径是否含非 ASCII（如中文）或空格，返回 ``(是否理想, 温和提示)``。"""
    resolved = str(Path(app_root).resolve())
    has_non_ascii = any(ord(ch) > 127 for ch in resolved)
    has_space = " " in resolved
    if has_non_ascii or has_space:
        issues = []
        if has_non_ascii:
            issues.append("中文/非 ASCII 字符")
        if has_space:
            issues.append("空格")
        return (
            False,
            f"路径自检提醒：当前目录含{'与'.join(issues)}（{resolved}），"
            "接入 AUTO-MAS 时建议迁移至纯英文无空格路径（如 D:\\SilverRoutine）以减少调度器转义异常。",
        )
    return True, ""


class ScheduleTaskDialog(QDialog):
    """Windows 多定时计划管理、命令行生成器与一键试跑弹窗。"""

    def __init__(
        self,
        *,
        pipeline_names: Sequence[str] = (),
        default_pipeline: str = "",
        default_after: str = "close_game_and_app",
        schedules_path: Path = SCHEDULES_PATH,
        frozen: bool | None = None,
        executable: str | Path | None = None,
        app_root: Path | None = None,
        schtasks_runner: RunnerFn | None = None,
        on_log: Callable[[str], None] | None = None,
        on_status_changed: Callable[[], None] | None = None,
        on_trial_run: Callable[[LaunchOptions], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._pipeline_names = [str(n).strip() for n in pipeline_names if str(n).strip()]
        self._default_pipeline = str(default_pipeline or "").strip()
        self._default_after = str(default_after or "close_game_and_app")
        self._schedules_path = Path(schedules_path)
        self._app_root = Path(app_root) if app_root is not None else APP_ROOT
        self._frozen = frozen
        self._executable = executable
        self._launch_exec_parts = resolve_launch_executable(frozen=self._frozen, executable=self._executable)
        self._runner = schtasks_runner
        self._on_log = on_log
        self._on_status_changed = on_status_changed
        self._on_trial_run = on_trial_run
        self._last_status: WindowsTaskStatus | None = None
        self._win_status_cache: dict[str, WindowsTaskStatus] = {}
        self._loading_plan = False

        self._store: ScheduleStore = load_schedule_store(self._schedules_path)
        self._current_plan_id: str = self._store.active_plan_id

        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle("SilverRoutine · 定时自动运行管理")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setMinimumSize(780, 580)
        self.resize(840, 650)
        self.setStyleSheet(T.stylesheet())
        self.setWindowOpacity(0.96 if T.is_liquid_glass() else 1.0)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("SILVER ROUTINE  ·  SCHEDULED  PLANS  &  TRIAL")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.reject)
        outer.addWidget(title_bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(20, 14, 20, 14)
        bl.setSpacing(12)

        # 卡片一：多定时计划列表与批量同步
        list_card = OrnateCard(notch=False, alpha=175, variant="gold")
        ll = QVBoxLayout(list_card)
        ll.setContentsMargins(18, 12, 18, 12)
        ll.setSpacing(8)
        list_head = QHBoxLayout()
        list_head.setSpacing(8)
        list_head.addWidget(_lbl("定时计划列表", "serif", 11.0, T.GOLD_HI, bold=True))
        list_head.addStretch(1)
        self.btn_new_plan = GoldButton("+ 新建", compact=True)
        self.btn_new_plan.setMinimumWidth(72)
        self.btn_new_plan.clicked.connect(self.add_new_plan)
        self.btn_dup_plan = GoldButton("复制", compact=True)
        self.btn_dup_plan.setMinimumWidth(64)
        self.btn_dup_plan.clicked.connect(self.duplicate_current_plan)
        self.btn_del_plan = GoldButton("删除计划", compact=True)
        self.btn_del_plan.setMinimumWidth(84)
        self.btn_del_plan.clicked.connect(self.remove_current_plan)
        self.btn_sync_all = GoldButton("全部生效到系统", primary=True, compact=True)
        self.btn_sync_all.setMinimumWidth(134)
        self.btn_sync_all.clicked.connect(self.sync_all_plans)
        self.btn_refresh_task = GoldButton("刷新状态", compact=True)
        self.btn_refresh_task.setMinimumWidth(80)
        self.btn_refresh_task.clicked.connect(self.refresh_all_statuses)
        for btn in (self.btn_new_plan, self.btn_dup_plan, self.btn_del_plan, self.btn_sync_all, self.btn_refresh_task):
            list_head.addWidget(btn)
        ll.addLayout(list_head)

        self.plan_list = QListWidget()
        self.plan_list.setMinimumHeight(110)
        self.plan_list.setMaximumHeight(148)
        list_bg = T.NAVY if T.is_light_theme() else "rgba(16, 22, 34, 175)"
        sel_bg = T.ROYAL if T.is_light_theme() else "rgba(196, 155, 86, 68)"
        self.plan_list.setStyleSheet(
            f"QListWidget {{ background: {list_bg}; border: 1px solid {T.SILVER_LO}; border-radius: 6px; padding: 4px; color: {T.IVORY}; }}"
            f"QListWidget::item {{ padding: 6px 8px; border-radius: 4px; }}"
            f"QListWidget::item:selected {{ background: {sel_bg}; color: {T.GOLD_HI}; }}"
        )
        self.plan_list.currentRowChanged.connect(self._on_plan_row_changed)
        ll.addWidget(self.plan_list)

        self.lbl_task_status = _lbl("正在查询定时任务状态…", "sans", 8.9, T.SILVER)
        self.lbl_task_status.setWordWrap(True)
        ll.addWidget(self.lbl_task_status)

        tip_env = _lbl(
            "使用前提：到点运行时电脑需已开机并停留在桌面（锁屏或睡眠状态下无法识别游戏画面）。"
            "写入系统时会自动配置管理员权限；多条计划若时间重叠会自动避让，不会重复启动。",
            "sans",
            8.3,
            T.MIST,
        )
        tip_env.setWordWrap(True)
        ll.addWidget(tip_env)
        bl.addWidget(list_card)

        # 卡片二：当前选中计划编辑区
        cfg_card = OrnateCard(notch=False, alpha=170, variant="silver")
        cl = QVBoxLayout(cfg_card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(10)

        cfg_head = QHBoxLayout()
        cfg_head.addWidget(_lbl("当前计划设置", "serif", 10.8, T.GOLD_HI, bold=True))
        cfg_head.addStretch(1)
        self.cb_plan_enabled = DiamondCheck("启用此计划（点击「全部生效到系统」时同步启用）")
        self.cb_plan_enabled.setChecked(True)
        self.cb_plan_enabled.toggled.connect(self._on_config_changed)
        cfg_head.addWidget(self.cb_plan_enabled)
        cl.addLayout(cfg_head)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(9)

        grid.addWidget(_lbl("计划显示名", "sans", 9.0, T.IVORY), 0, 0)
        self.edit_plan_label = QLineEdit("每日自动日常")
        self.edit_plan_label.setMaxLength(32)
        self.edit_plan_label.setPlaceholderText("例如：工作日极速清体力、周末日常+城中玩法")
        self.edit_plan_label.textEdited.connect(self._on_config_changed)
        grid.addWidget(self.edit_plan_label, 0, 1)

        grid.addWidget(_lbl("Windows 任务名", "sans", 9.0, T.IVORY), 0, 2)
        self.edit_task_name = QLineEdit(DEFAULT_SCHEDULE_TASK_NAME)
        self.edit_task_name.setMaxLength(64)
        self.edit_task_name.setPlaceholderText("默认 SilverRoutine_Daily（中英文/数字/_/-）")
        self.edit_task_name.editingFinished.connect(self._on_task_name_changed)
        grid.addWidget(self.edit_task_name, 0, 3)

        grid.addWidget(_lbl("自动执行目标", "sans", 9.0, T.IVORY), 1, 0)
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("今日行程（按已勾选日常步骤）", "daily")
        self.combo_mode.addItem("任务编排（运行指定自由方案）", "pipeline")
        self.combo_mode.currentIndexChanged.connect(self._on_config_changed)
        grid.addWidget(self.combo_mode, 1, 1)

        self.lbl_pipeline_pick = _lbl("选择编排方案", "sans", 9.0, T.IVORY)
        grid.addWidget(self.lbl_pipeline_pick, 1, 2)
        self.combo_pipeline = QComboBox()
        self.combo_pipeline.addItem("当前激活方案（默认）", "")
        for pname in self._pipeline_names:
            self.combo_pipeline.addItem(pname, pname)
        self.combo_pipeline.currentIndexChanged.connect(self._on_config_changed)
        grid.addWidget(self.combo_pipeline, 1, 3)

        grid.addWidget(_lbl("触发频率", "sans", 9.0, T.IVORY), 2, 0)
        self.combo_freq = QComboBox()
        self.combo_freq.addItem("每天定时执行", "daily")
        self.combo_freq.addItem("按每周指定星期执行", "weekly")
        self.combo_freq.currentIndexChanged.connect(self._on_config_changed)
        grid.addWidget(self.combo_freq, 2, 1)

        grid.addWidget(_lbl("触发时刻", "sans", 9.0, T.IVORY), 2, 2)
        self.time_edit = QTimeEdit(QTime(8, 0))
        self.time_edit.setDisplayFormat("HH:mm")
        self.time_edit.timeChanged.connect(self._on_config_changed)
        grid.addWidget(self.time_edit, 2, 3)

        grid.addWidget(_lbl("完成后收尾", "sans", 9.0, T.IVORY), 3, 0)
        self.combo_after = QComboBox()
        for key, text in POST_RUN_ACTIONS:
            self.combo_after.addItem(text, key)
        self.combo_after.currentIndexChanged.connect(self._on_config_changed)
        grid.addWidget(self.combo_after, 3, 1)

        grid.addWidget(_lbl("启动缓冲延迟", "sans", 9.0, T.IVORY), 3, 2)
        self.spin_delay = QSpinBox()
        self.spin_delay.setRange(0, MAX_AUTO_DELAY_S)
        self.spin_delay.setSuffix(" 秒")
        self.spin_delay.setValue(DEFAULT_AUTO_DELAY_S)
        self.spin_delay.setToolTip("软件打开后等待若干秒再自动出发，方便人在电脑前随时取消")
        self.spin_delay.valueChanged.connect(self._on_config_changed)
        grid.addWidget(self.spin_delay, 3, 3)

        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        cl.addLayout(grid)

        # 按周星期勾选行
        self.weekday_bar = QWidget()
        self.weekday_bar.setStyleSheet("background: transparent;")
        wl = QHBoxLayout(self.weekday_bar)
        wl.setContentsMargins(0, 2, 0, 2)
        wl.setSpacing(10)
        wl.addWidget(_lbl("执行星期：", "sans", 8.9, T.SILVER))
        self.weekday_checks: dict[str, DiamondCheck] = {}
        for code, cn_name, _xml in WEEKDAY_OPTIONS:
            cb = DiamondCheck(cn_name)
            cb.setChecked(True)
            cb.toggled.connect(self._on_config_changed)
            self.weekday_checks[code] = cb
            wl.addWidget(cb)
        wl.addStretch(1)
        cl.addWidget(self.weekday_bar)

        # 附加开关
        opt_grid = QGridLayout()
        opt_grid.setHorizontalSpacing(14)
        opt_grid.setVerticalSpacing(6)
        self.cb_no_countdown = DiamondCheck("完成后直接收尾，不弹倒计时确认框（适合无人看管）")
        self.cb_no_countdown.setChecked(True)
        self.cb_no_countdown.toggled.connect(self._on_config_changed)
        self.cb_exit_after = DiamondCheck("任务结束后自动关闭本软件（推荐）")
        self.cb_exit_after.setChecked(True)
        self.cb_exit_after.toggled.connect(self._on_config_changed)
        self.cb_minimized = DiamondCheck("定时启动时最小化主窗口（不遮挡桌面）")
        self.cb_minimized.setChecked(False)
        self.cb_minimized.toggled.connect(self._on_config_changed)
        self.cb_resume = DiamondCheck("跳过今天已完成的步骤（断点续跑）")
        self.cb_resume.setChecked(False)
        self.cb_resume.toggled.connect(self._on_config_changed)
        self.cb_no_launch = DiamondCheck("仅操作已打开的游戏（不自动启动游戏客户端）")
        self.cb_no_launch.setChecked(False)
        self.cb_no_launch.toggled.connect(self._on_config_changed)
        opt_grid.addWidget(self.cb_no_countdown, 0, 0)
        opt_grid.addWidget(self.cb_exit_after, 0, 1)
        opt_grid.addWidget(self.cb_minimized, 1, 0)
        opt_grid.addWidget(self.cb_resume, 1, 1)
        opt_grid.addWidget(self.cb_no_launch, 2, 0, 1, 2)
        cl.addLayout(opt_grid)
        bl.addWidget(cfg_card)

        # 卡片三：测试运行区（双模式试跑）
        trial_card = OrnateCard(notch=False, alpha=168, variant="gold")
        trl = QVBoxLayout(trial_card)
        trl.setContentsMargins(18, 12, 18, 12)
        trl.setSpacing(8)
        trl.addWidget(_lbl("测试运行（提前确认定时设置是否正常）", "serif", 10.6, T.GOLD_HI, bold=True))

        trial_opts_row = QHBoxLayout()
        trial_opts_row.setSpacing(14)
        self.cb_trial_safe_after = DiamondCheck("测试时暂不执行退出、熄屏或休眠（防止误关电脑）")
        self.cb_trial_safe_after.setChecked(True)
        self.cb_trial_skip_notify = DiamondCheck("测试时不发手机通知（取消勾选会发送带 [试跑] 标记的提醒）")
        self.cb_trial_skip_notify.setChecked(False)
        trial_opts_row.addWidget(self.cb_trial_safe_after)
        trial_opts_row.addWidget(self.cb_trial_skip_notify)
        trial_opts_row.addStretch(1)
        trl.addLayout(trial_opts_row)

        trial_btn_row = QHBoxLayout()
        trial_btn_row.setSpacing(10)
        self.btn_trial_run = GoldButton("立即在当前窗口试跑", primary=True, compact=True)
        self.btn_trial_run.setMinimumWidth(168)
        self.btn_trial_run.setToolTip("保存计划并立即在当前窗口试跑一遍，方便当场查看运行和通知效果")
        self.btn_trial_run.clicked.connect(self.trigger_current_window_trial)
        self.btn_run_system_task = GoldButton("按系统定时任务立即触发", compact=True)
        self.btn_run_system_task.setMinimumWidth(190)
        self.btn_run_system_task.setToolTip("直接让 Windows 定时任务独立启动一次（需先将当前计划写入系统）")
        self.btn_run_system_task.clicked.connect(self.trigger_windows_task_now)
        trial_btn_row.addWidget(self.btn_trial_run)
        trial_btn_row.addWidget(self.btn_run_system_task)
        trial_btn_row.addStretch(1)
        trl.addLayout(trial_btn_row)
        bl.addWidget(trial_card)

        # 卡片四：高级启动命令预览
        cmd_card = OrnateCard(notch=False, alpha=165, variant="silver")
        kml = QVBoxLayout(cmd_card)
        kml.setContentsMargins(18, 12, 18, 14)
        kml.setSpacing(8)
        cmd_head = QHBoxLayout()
        cmd_head.addWidget(_lbl("高级：启动命令预览（供批处理或手动配置定时任务使用）", "serif", 10.4, T.GOLD_HI, bold=True))
        cmd_head.addStretch(1)
        self.btn_copy_automas = GoldButton("复制 AUTO-MAS 参数", compact=True)
        self.btn_copy_automas.setMinimumWidth(148)
        self.btn_copy_automas.setToolTip(
            "按当前目标生成 AUTO-MAS 通用脚本推荐参数（自动附加 --after quit --no-countdown --exit-after --close-game-on-error --delay 0）"
        )
        self.btn_copy_automas.clicked.connect(self._copy_automas_args)
        cmd_head.addWidget(self.btn_copy_automas)
        self.btn_copy_latest_log = GoldButton("复制 latest.log 路径", compact=True)
        self.btn_copy_latest_log.setMinimumWidth(144)
        self.btn_copy_latest_log.setToolTip("复制 data/logs/latest.log 的绝对路径，供 AUTO-MAS 日志监控管线填写")
        self.btn_copy_latest_log.clicked.connect(self._copy_latest_log_path)
        cmd_head.addWidget(self.btn_copy_latest_log)
        self.btn_copy_full = GoldButton("复制完整命令", compact=True)
        self.btn_copy_full.setMinimumWidth(112)
        self.btn_copy_full.clicked.connect(lambda: self._copy_text(self.edit_full_cmd.text(), "完整命令行"))
        cmd_head.addWidget(self.btn_copy_full)
        kml.addLayout(cmd_head)

        path_ok, path_warn = check_automas_app_root_path(self._app_root)
        self.lbl_automas_path_warn = _lbl(path_warn, "sans", 8.3, T.AMBER)
        self.lbl_automas_path_warn.setWordWrap(True)
        self.lbl_automas_path_warn.setVisible(not path_ok)
        kml.addWidget(self.lbl_automas_path_warn)

        self.edit_full_cmd = QLineEdit()
        self.edit_full_cmd.setReadOnly(True)
        self.edit_full_cmd.setFont(font("mono", 8.5))
        kml.addWidget(self.edit_full_cmd)

        parts_grid = QGridLayout()
        parts_grid.setHorizontalSpacing(8)
        parts_grid.setVerticalSpacing(6)
        parts_grid.addWidget(_lbl("程序/脚本", "sans", 8.5, T.MIST), 0, 0)
        self.edit_program = QLineEdit()
        self.edit_program.setReadOnly(True)
        self.edit_program.setFont(font("mono", 8.3))
        self.btn_copy_prog = GoldButton("复制", compact=True)
        self.btn_copy_prog.setFixedWidth(56)
        self.btn_copy_prog.clicked.connect(lambda: self._copy_text(self.edit_program.text(), "程序路径"))
        parts_grid.addWidget(self.edit_program, 0, 1)
        parts_grid.addWidget(self.btn_copy_prog, 0, 2)

        parts_grid.addWidget(_lbl("添加参数", "sans", 8.5, T.MIST), 1, 0)
        self.edit_args = QLineEdit()
        self.edit_args.setReadOnly(True)
        self.edit_args.setFont(font("mono", 8.3))
        self.btn_copy_args = GoldButton("复制", compact=True)
        self.btn_copy_args.setFixedWidth(56)
        self.btn_copy_args.clicked.connect(lambda: self._copy_text(self.edit_args.text(), "启动参数"))
        parts_grid.addWidget(self.edit_args, 1, 1)
        parts_grid.addWidget(self.btn_copy_args, 1, 2)
        parts_grid.setColumnStretch(1, 1)
        kml.addLayout(parts_grid)

        self.lbl_copy_feedback = _lbl(
            "退出码约定：0=成功 · 1=运行异常 · 2=F8 手动急停 · 3=参数错误 · 4=已有定时任务运行中",
            "sans",
            8.3,
            T.MIST,
        )
        self.lbl_copy_feedback.setWordWrap(True)
        kml.addWidget(self.lbl_copy_feedback)
        bl.addWidget(cmd_card)

        bl.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        # 底部操作栏
        footer = QWidget()
        footer.setStyleSheet("background: transparent;")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(20, 8, 20, 16)
        fl.setSpacing(10)
        self.btn_open_taskschd = GoldButton("打开任务计划程序", compact=True)
        self.btn_open_taskschd.setMinimumWidth(134)
        self.btn_open_taskschd.clicked.connect(self._on_open_taskschd)
        self.btn_delete_task = GoldButton("从系统移除", compact=True)
        self.btn_delete_task.setMinimumWidth(110)
        self.btn_delete_task.clicked.connect(self.delete_current_task)
        self.btn_write_task = GoldButton("保存并写入系统", primary=True, compact=True)
        self.btn_write_task.setMinimumWidth(142)
        self.btn_write_task.clicked.connect(self.write_current_task)
        self.btn_close = GoldButton("保存并关闭", compact=True)
        self.btn_close.setMinimumWidth(96)
        self.btn_close.clicked.connect(self._save_and_close)
        fl.addWidget(self.btn_open_taskschd)
        fl.addWidget(self.btn_delete_task)
        fl.addStretch(1)
        fl.addWidget(self.btn_write_task)
        fl.addWidget(self.btn_close)
        outer.addWidget(footer)

        self._rebuild_plan_list()
        self._load_plan_into_form(self._current_plan())
        self.refresh_all_statuses()

    # ---------- 计划列表与表单同步 ----------
    def _current_plan(self) -> ScheduledPlan:
        found = self._store.find_by_id(self._current_plan_id)
        if found is not None:
            return found
        self._current_plan_id = self._store.plans[0].id
        return self._store.plans[0]

    def _format_plan_list_item(self, plan: ScheduledPlan) -> str:
        st = self._win_status_cache.get(plan.task_name)
        en_mark = "●" if plan.enabled else "○"
        if st is not None and st.exists:
            win_tag = f"已注册({st.next_run})" if st.next_run else "已注册"
        else:
            win_tag = "未写入Windows"
        return f"{en_mark} {plan.label}  ｜  {plan.timing_summary()}  ｜  {plan.target_summary()}  ｜  [{win_tag}]"

    def _rebuild_plan_list(self) -> None:
        self.plan_list.blockSignals(True)
        self.plan_list.clear()
        sel_row = 0
        for idx, plan in enumerate(self._store.plans):
            item = QListWidgetItem(self._format_plan_list_item(plan))
            item.setData(Qt.ItemDataRole.UserRole, plan.id)
            self.plan_list.addItem(item)
            if plan.id == self._current_plan_id:
                sel_row = idx
        self.plan_list.setCurrentRow(sel_row)
        self.plan_list.blockSignals(False)
        self.btn_del_plan.setEnabled(len(self._store.plans) > 1)
        self.btn_new_plan.setEnabled(len(self._store.plans) < MAX_SCHEDULE_PLANS)
        self.btn_dup_plan.setEnabled(len(self._store.plans) < MAX_SCHEDULE_PLANS)

    def _update_current_plan_from_form(self) -> ScheduledPlan:
        cur = self._current_plan()
        cfg = self.build_config()
        updated = ScheduledPlan(
            id=cur.id,
            label=self.edit_plan_label.text().strip() or cur.label or "每日自动日常",
            task_name=cfg.task_name,
            enabled=self.cb_plan_enabled.isChecked(),
            mode=cfg.mode,
            pipeline_name=cfg.pipeline_name,
            time_hm=cfg.time_hm,
            frequency=cfg.frequency,
            weekdays=cfg.weekdays or ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"),
            after=cfg.after,
            resume=cfg.resume,
            no_launch=cfg.no_launch,
            exit_after=cfg.exit_after,
            no_countdown=cfg.no_countdown,
            minimized=cfg.minimized,
            delay_s=cfg.delay_s,
        ).normalized()
        self._store.plans = [updated if p.id == cur.id else p for p in self._store.plans]
        self._store.active_plan_id = updated.id
        return updated

    def _load_plan_into_form(self, plan: ScheduledPlan) -> None:
        self._loading_plan = True
        try:
            self.cb_plan_enabled.setChecked(bool(plan.enabled))
            self.edit_plan_label.setText(plan.label)
            self.edit_task_name.setText(plan.task_name)

            midx = self.combo_mode.findData(plan.mode)
            self.combo_mode.setCurrentIndex(midx if midx >= 0 else 0)

            pidx = self.combo_pipeline.findData(plan.pipeline_name)
            if pidx < 0 and plan.pipeline_name:
                self.combo_pipeline.addItem(plan.pipeline_name, plan.pipeline_name)
                pidx = self.combo_pipeline.findData(plan.pipeline_name)
            self.combo_pipeline.setCurrentIndex(pidx if pidx >= 0 else 0)

            fidx = self.combo_freq.findData(plan.frequency)
            self.combo_freq.setCurrentIndex(fidx if fidx >= 0 else 0)
            self.time_edit.setTime(_parse_qtime(plan.time_hm))

            aidx = self.combo_after.findData(plan.after)
            self.combo_after.setCurrentIndex(aidx if aidx >= 0 else 0)
            self.spin_delay.setValue(int(plan.delay_s))

            day_set = set(plan.weekdays)
            for code, cb in self.weekday_checks.items():
                cb.setChecked(code in day_set)

            self.cb_no_countdown.setChecked(bool(plan.no_countdown))
            self.cb_exit_after.setChecked(bool(plan.exit_after))
            self.cb_minimized.setChecked(bool(plan.minimized))
            self.cb_resume.setChecked(bool(plan.resume))
            self.cb_no_launch.setChecked(bool(plan.no_launch))
        finally:
            self._loading_plan = False
        self._sync_visibility_and_preview()

    def _on_plan_row_changed(self, row: int) -> None:
        if row < 0 or row >= self.plan_list.count():
            return
        if not self._loading_plan:
            prev = self._current_plan()
            updated = self._update_current_plan_from_form()
            if updated != prev:
                save_schedule_store(self._store, self._schedules_path)
        item = self.plan_list.item(row)
        if item is None:
            return
        pid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not pid or pid == self._current_plan_id:
            return
        self._current_plan_id = pid
        self._store.active_plan_id = pid
        self._load_plan_into_form(self._current_plan())
        self.refresh_task_status(use_cache=True)

    def build_config(self) -> ScheduleConfig:
        mode = str(self.combo_mode.currentData() or "daily")
        freq = str(self.combo_freq.currentData() or "daily")
        days = tuple(code for code, cb in self.weekday_checks.items() if cb.isChecked())
        t = self.time_edit.time()
        return ScheduleConfig(
            task_name=self.edit_task_name.text().strip() or DEFAULT_SCHEDULE_TASK_NAME,
            mode=mode,
            pipeline_name=str(self.combo_pipeline.currentData() or ""),
            time_hm=f"{t.hour():02d}:{t.minute():02d}",
            frequency=freq,
            weekdays=days,
            after=str(self.combo_after.currentData() or self._default_after),
            resume=self.cb_resume.isChecked() and mode == "daily",
            no_launch=self.cb_no_launch.isChecked(),
            exit_after=self.cb_exit_after.isChecked(),
            no_countdown=self.cb_no_countdown.isChecked(),
            minimized=self.cb_minimized.isChecked(),
            delay_s=int(self.spin_delay.value()),
        )

    def _sync_visibility_and_preview(self) -> None:
        mode = str(self.combo_mode.currentData() or "daily")
        is_pipe = mode == "pipeline"
        self.lbl_pipeline_pick.setVisible(is_pipe)
        self.combo_pipeline.setVisible(is_pipe)
        self.cb_resume.setEnabled(not is_pipe)
        is_weekly = str(self.combo_freq.currentData() or "daily") == "weekly"
        self.weekday_bar.setVisible(is_weekly)

        cfg = self.build_config()
        prog, base_args, _wd = self._launch_exec_parts
        all_args = [*base_args, *build_launch_args(cfg)]
        args_str = subprocess.list2cmdline(all_args)
        full_cmd = subprocess.list2cmdline([prog, *all_args])
        self.edit_program.setText(prog)
        self.edit_args.setText(args_str)
        self.edit_full_cmd.setText(full_cmd)

    def _on_task_name_changed(self) -> None:
        self._on_config_changed()
        self.refresh_task_status()

    def _on_config_changed(self) -> None:
        if self._loading_plan:
            return
        self._sync_visibility_and_preview()
        updated = self._update_current_plan_from_form()
        row = self.plan_list.currentRow()
        if 0 <= row < self.plan_list.count():
            it = self.plan_list.item(row)
            if it is not None:
                it.setText(self._format_plan_list_item(updated))

    def _find_duplicate_task_name_plan(self, task_name: str, *, exclude_id: str) -> ScheduledPlan | None:
        key = str(task_name or "").strip().lower()
        if not key:
            return None
        for p in self._store.plans:
            if p.id != exclude_id and p.task_name.strip().lower() == key:
                return p
        return None

    def _persist_store(self) -> ScheduledPlan:
        cur = self._update_current_plan_from_form()
        self._store = self._store.normalized()
        save_schedule_store(self._store, self._schedules_path)
        if self._on_status_changed is not None:
            self._on_status_changed()
        return self._current_plan()

    # ---------- 多计划 CRUD 与同步 ----------
    def add_new_plan(self) -> ScheduledPlan | None:
        if len(self._store.plans) >= MAX_SCHEDULE_PLANS:
            show_warning(self, "已达数量上限", f"最多支持保存 {MAX_SCHEDULE_PLANS} 条定时计划。")
            return None
        self._update_current_plan_from_form()
        existing_tasks = [p.task_name for p in self._store.plans]
        pid = new_plan_id()
        plan = ScheduledPlan(
            id=pid,
            label=f"定时计划 {len(self._store.plans) + 1}",
            task_name=make_unique_task_name(existing_tasks),
            mode="pipeline" if self._default_pipeline else "daily",
            pipeline_name=self._default_pipeline,
            after=self._default_after,
        ).normalized()
        self._store.plans.append(plan)
        self._current_plan_id = plan.id
        self._store.active_plan_id = plan.id
        save_schedule_store(self._store, self._schedules_path)
        self._rebuild_plan_list()
        self._load_plan_into_form(plan)
        self.refresh_task_status()
        if self._on_status_changed is not None:
            self._on_status_changed()
        return plan

    def duplicate_current_plan(self) -> ScheduledPlan | None:
        if len(self._store.plans) >= MAX_SCHEDULE_PLANS:
            show_warning(self, "已达数量上限", f"最多支持保存 {MAX_SCHEDULE_PLANS} 条定时计划。")
            return None
        cur = self._update_current_plan_from_form()
        existing_tasks = [p.task_name for p in self._store.plans]
        dup = replace(
            cur,
            id=new_plan_id(),
            label=f"{cur.label} 副本"[:32],
            task_name=make_unique_task_name(existing_tasks),
        ).normalized()
        self._store.plans.append(dup)
        self._current_plan_id = dup.id
        self._store.active_plan_id = dup.id
        save_schedule_store(self._store, self._schedules_path)
        self._rebuild_plan_list()
        self._load_plan_into_form(dup)
        self.refresh_task_status()
        if self._on_status_changed is not None:
            self._on_status_changed()
        return dup

    def remove_current_plan(self) -> bool:
        if len(self._store.plans) <= 1:
            show_warning(self, "无法删除", "至少保留 1 条本地定时计划。")
            return False
        cur = self._current_plan()
        if not show_confirm(
            self,
            "删除定时计划",
            f"确定要删除本地定时计划「{cur.label}」（Windows 任务名：{cur.task_name}）吗？\n"
            "若该任务已注册到 Windows 任务计划程序，将同步将其从系统移除。",
            ok_text="确认删除",
            cancel_text="取 消",
            tone="warning",
        ):
            return False
        st = self._win_status_cache.get(cur.task_name)
        if st is not None and st.exists:
            ok_del, msg_del = delete_windows_task(cur.task_name, runner=self._runner)
            if self._on_log is not None:
                self._on_log(msg_del)
            if not ok_del:
                show_warning(self, "移除系统任务失败", msg_del)
        self._store.plans = [p for p in self._store.plans if p.id != cur.id]
        self._current_plan_id = self._store.plans[0].id
        self._store.active_plan_id = self._current_plan_id
        save_schedule_store(self._store, self._schedules_path)
        self._rebuild_plan_list()
        self._load_plan_into_form(self._current_plan())
        self.refresh_all_statuses()
        if self._on_status_changed is not None:
            self._on_status_changed()
        return True

    def sync_all_plans(self) -> list[tuple[ScheduledPlan, bool, str]]:
        self._persist_store()
        results = sync_all_plans_to_windows(
            self._store,
            frozen=self._frozen,
            executable=self._executable,
            runner=self._runner,
        )
        ok_n = sum(1 for _p, ok, _m in results if ok)
        lines = [f"{'✅' if ok else '❌'} {p.label}（{p.task_name}）：{msg}" for p, ok, msg in results]
        summary = f"已完成同步：{ok_n}/{len(results)} 条成功。\n\n" + "\n".join(lines)
        if self._on_log is not None:
            self._on_log(f"已批量同步定时计划至 Windows（成功 {ok_n}/{len(results)} 条）。")
        self.refresh_all_statuses()
        if self._on_status_changed is not None:
            self._on_status_changed()
        if ok_n == len(results):
            show_info(self, "全部定时计划已同步", summary)
        else:
            show_warning(self, "部分计划同步失败", summary)
        return results

    def refresh_all_statuses(self) -> None:
        self._win_status_cache = query_windows_tasks_batch(
            [plan.task_name for plan in self._store.plans],
            runner=self._runner,
        )
        self._rebuild_plan_list()
        self.refresh_task_status(use_cache=True)

    def build_automas_args_text(self) -> str:
        """按当前所选目标生成 AUTO-MAS 通用脚本推荐启动参数字符串。"""
        cur = self.build_config()
        automas_cfg = ScheduleConfig(
            task_name=cur.task_name,
            mode=cur.mode,
            pipeline_name=cur.pipeline_name,
            after="close_game_and_app",
            resume=cur.resume and cur.mode == "daily",
            no_launch=cur.no_launch,
            exit_after=True,
            close_game_on_error=True,
            no_countdown=True,
            minimized=cur.minimized,
            delay_s=0,
        )
        _prog, base_args, _wd = self._launch_exec_parts
        return subprocess.list2cmdline([*base_args, *build_launch_args(automas_cfg)])

    def latest_log_abs_path(self) -> str:
        """返回 data/logs/latest.log 的绝对路径文本（供 AUTO-MAS 日志监控使用）。"""
        if self._app_root != APP_ROOT:
            return str((self._app_root / "data" / "logs" / "latest.log").resolve())
        return str(LATEST_LOG_PATH.resolve())

    def _copy_latest_log_path(self) -> str:
        log_path = self.latest_log_abs_path()
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(log_path)
        self.lbl_copy_feedback.setText(f"已复制 latest.log 绝对路径到剪贴板：{log_path}")
        self.lbl_copy_feedback.setStyleSheet(f"color:{T.JADE}; background: transparent;")
        return log_path

    def _copy_automas_args(self) -> None:
        args_text = self.build_automas_args_text()
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(args_text)
        self.lbl_copy_feedback.setText(
            r"已复制 AUTO-MAS 推荐参数到剪贴板（日志路径填 data\logs\latest.log，完成关键字 [SVHP:SUCCESS]）。"
        )
        self.lbl_copy_feedback.setStyleSheet(f"color:{T.JADE}; background: transparent;")

    def _copy_text(self, text: str, label: str) -> None:
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        self.lbl_copy_feedback.setText(f"已复制{label}到剪贴板。")
        self.lbl_copy_feedback.setStyleSheet(f"color:{T.JADE}; background: transparent;")

    def refresh_task_status(self, *, use_cache: bool = False) -> WindowsTaskStatus:
        raw_name = self.edit_task_name.text().strip() or DEFAULT_SCHEDULE_TASK_NAME
        try:
            clean_name = normalize_task_name(raw_name)
        except ValueError as exc:
            st = WindowsTaskStatus(exists=False, task_name=raw_name, error=str(exc))
            self._last_status = st
            self.lbl_task_status.setText(str(exc))
            self.lbl_task_status.setStyleSheet(f"color:{T.AMBER}; background: transparent;")
            self.btn_delete_task.setEnabled(False)
            self.btn_run_system_task.setEnabled(False)
            return st

        cached = self._win_status_cache.get(clean_name) if use_cache else None
        st = cached if cached is not None else query_windows_task(clean_name, runner=self._runner)
        self._last_status = st
        self._win_status_cache[clean_name] = st
        row = self.plan_list.currentRow()
        if 0 <= row < self.plan_list.count():
            it = self.plan_list.item(row)
            if it is not None:
                it.setText(self._format_plan_list_item(self._current_plan()))

        if st.error:
            self.lbl_task_status.setText(f"任务「{clean_name}」：{st.error}")
            self.lbl_task_status.setStyleSheet(f"color:{T.AMBER}; background: transparent;")
            self.btn_delete_task.setEnabled(False)
            self.btn_run_system_task.setEnabled(False)
        elif st.exists:
            next_seg = f" · 下次运行：{st.next_run}" if st.next_run else ""
            stat_seg = f" · 状态：{st.status_text}" if st.status_text else ""
            self.lbl_task_status.setText(f"已注册 Windows 定时任务「{clean_name}」{next_seg}{stat_seg}")
            self.lbl_task_status.setStyleSheet(f"color:{T.JADE}; background: transparent;")
            self.btn_delete_task.setEnabled(True)
            self.btn_run_system_task.setEnabled(True)
        else:
            self.lbl_task_status.setText(f"尚未在 Windows 任务计划程序中注册「{clean_name}」——可点击「保存并写入 Windows」。")
            self.lbl_task_status.setStyleSheet(f"color:{T.SILVER}; background: transparent;")
            self.btn_delete_task.setEnabled(False)
            self.btn_run_system_task.setEnabled(False)
        return st

    def write_current_task(self) -> bool:
        cfg = self.build_config()
        try:
            clean_name = normalize_task_name(cfg.task_name)
        except ValueError as exc:
            show_warning(self, "任务名称无效", str(exc))
            return False
        dup = self._find_duplicate_task_name_plan(clean_name, exclude_id=self._current_plan_id)
        if dup is not None:
            show_warning(
                self,
                "Windows 任务名冲突",
                f"当前任务名「{clean_name}」已被计划「{dup.label}」占用。\n请修改为不重复的任务名后再写入。",
            )
            return False
        if cfg.frequency == "weekly" and not cfg.weekdays:
            show_warning(self, "未选择星期", "按周定时执行至少需要勾选 1 个星期。")
            return False
        self._persist_store()
        ok, msg = create_windows_task(
            cfg,
            frozen=self._frozen,
            executable=self._executable,
            runner=self._runner,
        )
        if self._on_log is not None:
            self._on_log(msg)
        self.refresh_task_status()
        if self._on_status_changed is not None:
            self._on_status_changed()
        if ok:
            show_info(self, "定时任务已写入", f"{msg}\n\n提醒：请确保触发时刻电脑处于已登录且未锁屏状态。")
        else:
            show_warning(self, "写入定时任务失败", msg)
        return ok

    def delete_current_task(self) -> bool:
        raw_name = self.edit_task_name.text().strip() or DEFAULT_SCHEDULE_TASK_NAME
        if not show_confirm(
            self,
            "删除 Windows 定时任务",
            f"确定要从 Windows 任务计划程序中删除定时任务「{raw_name}」吗？\n删除后将不再按计划自动启动 SilverRoutine（本地计划条目仍保留）。",
            ok_text="确认删除",
            cancel_text="取 消",
            tone="warning",
        ):
            return False
        ok, msg = delete_windows_task(raw_name, runner=self._runner)
        if self._on_log is not None:
            self._on_log(msg)
        self.refresh_task_status()
        if self._on_status_changed is not None:
            self._on_status_changed()
        if ok:
            show_info(self, "定时任务已删除", msg)
        else:
            show_warning(self, "删除定时任务失败", msg)
        return ok

    # ---------- 双模式一键试跑 ----------
    def build_trial_launch_options(self) -> LaunchOptions:
        """基于当前编辑的计划与试跑选项生成 LaunchOptions。"""
        plan = self._persist_store()
        return plan.to_launch_options(
            safe_trial=self.cb_trial_safe_after.isChecked(),
            is_trial=True,
            skip_notify=self.cb_trial_skip_notify.isChecked(),
        )

    def trigger_current_window_trial(self) -> LaunchOptions | None:
        """主按钮「立即试跑（当前窗口）」：保存计划、关闭弹窗并在当前主窗口执行完整链路。"""
        opts = self.build_trial_launch_options()
        if self._on_log is not None:
            safe_txt = "防误休眠/退出已开启" if self.cb_trial_safe_after.isChecked() else "沿用原收尾动作"
            ntf_txt = "跳过远程推送" if opts.skip_notify else "战报带 [试跑] 标记"
            self._on_log(f"发起定时计划当前窗口一键试跑（{safe_txt}，{ntf_txt}）…")
        self.accept()
        if self._on_trial_run is not None:
            self._on_trial_run(opts)
        return opts

    def trigger_windows_task_now(self) -> bool:
        """辅助按钮「触发系统计划任务（schtasks /Run）」：验收真实 Windows 计划任务触发。"""
        raw_name = self.edit_task_name.text().strip() or DEFAULT_SCHEDULE_TASK_NAME
        if not show_confirm(
            self,
            "触发 Windows 系统计划任务",
            f"即将通过 schtasks /Run 触发系统计划任务「{raw_name}」。\n\n"
            "提醒：\n"
            "• 将按上次写入 Windows 的配置独立拉起新进程（若刚修改过参数，请先点「保存并写入 Windows」）；\n"
            "• 若当前已有定时任务正在运行，新进程会被单实例互斥锁优雅拦截（退出码 4）。\n"
            "确定立即触发吗？",
            ok_text="立即触发",
            cancel_text="取 消",
            tone="question",
        ):
            return False
        ok, msg = run_windows_task_now(raw_name, runner=self._runner)
        if self._on_log is not None:
            self._on_log(msg)
        if ok:
            show_info(self, "已触发系统任务", msg)
        else:
            show_warning(self, "触发系统任务失败", msg)
        return ok

    def _save_and_close(self) -> None:
        self._persist_store()
        self.accept()

    def _on_open_taskschd(self) -> None:
        if not open_task_scheduler_gui():
            show_warning(self, "无法打开任务计划程序", "未能启动 taskschd.msc，可按 Win+R 输入 taskschd.msc 手动打开。")
