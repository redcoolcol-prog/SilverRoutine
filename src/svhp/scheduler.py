"""命令行启动参数解析与 Windows 任务计划程序集成（标准 schtasks + XML）。

设计原则：
- 仅使用 Python 标准库与 Windows 内置 ``schtasks.exe``，零第三方依赖；
- 统一服务于打包版 ``SilverRoutine.exe`` 与源码版 ``svhp gui``；
- Windows 定时任务通过标准 Task Scheduler XML 写入：强制使用
  ``InteractiveToken``（交互式桌面，防止误入 Session 0 导致截屏全黑）与
  ``HighestAvailable``（最高权限，防止游戏 UAC 拦截键鼠）；
- 所有外部命令执行均支持注入 runner，确保单元测试不触碰真实系统计划任务。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from svhp.config import APP_ROOT, SCHEDULES_PATH

log = logging.getLogger("svhp")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USER_STOP = 2
EXIT_BAD_ARGS = 3
EXIT_ALREADY_RUNNING = 4

DEFAULT_SCHEDULE_TASK_NAME = "SilverRoutine_Daily"
DEFAULT_SCHEDULE_TIME = "08:00"
DEFAULT_AUTO_DELAY_S = 3
MAX_AUTO_DELAY_S = 300
MAX_SCHEDULE_PLANS = 20
AUTO_RUN_MUTEX_NAME = r"Local\SilverRoutine_AutoRun_Mutex"
_ERROR_ALREADY_EXISTS = 183

_TASK_NAME_RE = re.compile(r"^[A-Za-z0-9_\-\u4e00-\u9fff]{1,64}$")
_TIME_HM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")

WEEKDAY_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("MON", "周一", "Monday"),
    ("TUE", "周二", "Tuesday"),
    ("WED", "周三", "Wednesday"),
    ("THU", "周四", "Thursday"),
    ("FRI", "周五", "Friday"),
    ("SAT", "周六", "Saturday"),
    ("SUN", "周日", "Sunday"),
)
_WEEKDAY_CODE_TO_XML = {code: xml_tag for code, _cn, xml_tag in WEEKDAY_OPTIONS}
_VALID_WEEKDAY_CODES = tuple(code for code, _cn, _xml in WEEKDAY_OPTIONS)

# CLI 简写别名 -> 内部 post_run_action 规范值
CLI_AFTER_ALIASES: dict[str, str] = {
    "none": "none",
    "keep": "none",
    "close": "close_game",
    "close_game": "close_game",
    "quit": "close_game_and_app",
    "exit": "close_game_and_app",
    "close_game_and_app": "close_game_and_app",
    "display_off": "turn_off_display",
    "screen_off": "turn_off_display",
    "turn_off_display": "turn_off_display",
    "sleep": "sleep_pc",
    "sleep_pc": "sleep_pc",
}

_AFTER_TO_CLI_SHORT: dict[str, str] = {
    "none": "none",
    "close_game": "close_game",
    "close_game_and_app": "quit",
    "turn_off_display": "display_off",
    "sleep_pc": "sleep",
}

CLI_HELP_SUMMARY = (
    "SilverRoutine 命令行启动参数：\n"
    "  --run daily|pipeline       启动后自动执行「今日行程」或「任务编排」方案\n"
    "  --pipeline <方案名或ID>     启动后自动执行指定的任务编排方案（自动启用 pipeline 模式）\n"
    "  --resume                   仅针对 daily：从今日断点继续跳过已完成步骤\n"
    "  --no-launch                不自动拉起官方启动器，仅接管已打开的游戏窗口\n"
    "  --after <动作>             覆盖收尾动作：none / close_game / quit / display_off / sleep\n"
    "  --exit-after               任务结束（无论成功或失败）并完成收尾后自动退出程序并返回退出码\n"
    "  --close-game-on-error      仅命令行自动运行：异常失败（非 F8 急停）时自动关闭游戏窗口释放前台\n"
    "  --no-countdown             跳过收尾前的防误触倒计时弹窗（适合定时无人值守）\n"
    "  --minimized                启动时最小化窗口（若开启最小化到托盘则缩进托盘）\n"
    "  --delay <秒数>             自动出发前缓冲延迟（默认 3 秒，范围 0~300）\n"
    "\n"
    "退出码：0=成功  1=运行异常  2=F8手动急停  3=参数错误  4=已有定时任务运行中\n"
    "示例：\n"
    '  SilverRoutine.exe --run daily --after quit --no-countdown --exit-after\n'
    '  SilverRoutine.exe --pipeline "日常一条龙" --after sleep --no-countdown --exit-after'
)


def normalize_cli_after(raw: str | None) -> str | None:
    """将命令行 --after 参数归一化为内部 post_run_action 值；未提供返回 None，无效抛 ValueError。"""
    if raw is None:
        return None
    key = str(raw).strip().lower().replace("-", "_")
    if not key:
        return None
    mapped = CLI_AFTER_ALIASES.get(key)
    if mapped is None:
        valid_keys = ", ".join(("none", "close_game", "quit", "display_off", "sleep"))
        raise ValueError(f"不支持的 --after 参数值：{raw!r}（可选：{valid_keys}）")
    return mapped


def normalize_time_hm(raw: str | None, *, default: str = DEFAULT_SCHEDULE_TIME) -> str:
    """规范化 24 小时制 HH:MM 时间字符串。"""
    txt = str(raw or "").strip()
    if not txt:
        return default
    parts = txt.split(":")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        hh, mm = int(parts[0]), int(parts[1])
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return f"{hh:02d}:{mm:02d}"
    m = _TIME_HM_RE.match(txt)
    if m:
        return f"{m.group(1)}:{m.group(2)}"
    raise ValueError(f"时间格式无效：{raw!r}（需为 24 小时制 HH:MM，例如 08:00）")


def normalize_task_name(raw: str | None) -> str:
    """校验 Windows 计划任务名称，禁止路径遍历或非法字符。"""
    name = str(raw or "").strip() or DEFAULT_SCHEDULE_TASK_NAME
    if not _TASK_NAME_RE.match(name):
        raise ValueError("任务名称仅支持 1~64 位中英文、数字、下划线或短横线")
    return name


def normalize_weekdays(days: Sequence[str] | None) -> tuple[str, ...]:
    """规范化周几代码列表，按周一到周日去重排序。"""
    if not days:
        return ()
    wanted = {str(d or "").strip().upper() for d in days}
    return tuple(code for code in _VALID_WEEKDAY_CODES if code in wanted)


@dataclass(frozen=True)
class LaunchOptions:
    """图形启动器命令行启动选项。"""

    run_mode: str = ""  # ""（正常打开界面）| "daily" | "pipeline"
    pipeline: str = ""  # 指定编排方案名或 ID
    resume: bool = False
    no_launch: bool = False
    after: str | None = None  # None=沿用设置；否则为 post_run_action 规范值
    exit_after: bool = False
    close_game_on_error: bool = False
    no_countdown: bool = False
    minimized: bool = False
    delay_s: int = DEFAULT_AUTO_DELAY_S
    skip_disclaimer: bool = False
    is_trial: bool = False
    skip_notify: bool = False
    hilbert_replay: bool = False
    show_help: bool = False
    parse_error: str = ""

    @property
    def is_auto_run(self) -> bool:
        return self.run_mode in ("daily", "pipeline")


def add_gui_launch_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """向 ArgumentParser 注册图形启动器命令行参数（供 gui_entry 与 svhp gui 共享）。"""
    parser.add_argument(
        "--run",
        dest="run_mode",
        default="",
        help="启动后自动执行的模式：daily（今日行程）或 pipeline（任务编排）",
    )
    parser.add_argument(
        "--pipeline",
        dest="pipeline",
        default="",
        help="启动后自动执行的任务编排方案名称或 ID（设置后自动启用 pipeline 模式）",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="仅针对 daily：从今日断点继续跳过已完成步骤",
    )
    parser.add_argument(
        "--no-launch",
        dest="no_launch",
        action="store_true",
        help="不自动拉起官方启动器，仅接管已打开的游戏窗口",
    )
    parser.add_argument(
        "--after",
        dest="after",
        default=None,
        help="覆盖完成后收尾动作：none / close_game / quit / display_off / sleep",
    )
    parser.add_argument(
        "--exit-after",
        "--auto-exit",
        dest="exit_after",
        action="store_true",
        help="自动任务结束并完成收尾后退出程序（适合 Windows 任务计划程序）",
    )
    parser.add_argument(
        "--close-game-on-error",
        dest="close_game_on_error",
        action="store_true",
        help="仅命令行自动运行生效：若任务异常失败（非 F8 手动急停），自动关闭《白银之城》游戏窗口以交还桌面，适合 AUTO-MAS 等多游戏队列调度",
    )
    parser.add_argument(
        "--no-countdown",
        dest="no_countdown",
        action="store_true",
        help="跳过省心收尾前的倒计时确认弹窗，直接执行收尾动作",
    )
    parser.add_argument(
        "--minimized",
        action="store_true",
        help="启动时最小化窗口（若开启最小化到托盘则缩进托盘）",
    )
    parser.add_argument(
        "--delay",
        dest="delay_s",
        type=int,
        default=DEFAULT_AUTO_DELAY_S,
        help=f"自动出发前的缓冲等待秒数（0~{MAX_AUTO_DELAY_S}，默认 {DEFAULT_AUTO_DELAY_S}）",
    )
    parser.add_argument(
        "--accept-disclaimer",
        "--no-disclaimer",
        dest="skip_disclaimer",
        action="store_true",
        help="跳过启动免责声明弹窗（使用 --run/--pipeline 时默认开启）",
    )
    # 隐藏开发者/协作者离线复盘采集开关：不暴露在 --help 与 Release GUI 中
    parser.add_argument(
        "--hilbert-replay",
        dest="hilbert_replay",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser


def parse_gui_launch_args(argv: Sequence[str] | None = None) -> LaunchOptions:
    """宽容解析 GUI/EXE 命令行参数；不直接调用 sys.exit，便于无控制台 EXE 与单测处理。"""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if any(tok in ("-h", "--help", "/?", "--help-cli") for tok in raw_argv):
        return LaunchOptions(show_help=True)

    parser = argparse.ArgumentParser(prog="SilverRoutine", add_help=False, exit_on_error=False)
    add_gui_launch_arguments(parser)
    try:
        ns, _unknown = parser.parse_known_args(raw_argv)
    except (argparse.ArgumentError, SystemExit, ValueError) as exc:
        return LaunchOptions(parse_error=f"启动参数解析失败：{exc}")

    return launch_options_from_namespace(ns)


def launch_options_from_namespace(ns: argparse.Namespace) -> LaunchOptions:
    """将 argparse.Namespace 规整为 LaunchOptions（校验枚举与范围）。"""
    pipeline = str(getattr(ns, "pipeline", "") or "").strip()
    raw_mode = str(getattr(ns, "run_mode", "") or "").strip().lower()
    if pipeline and not raw_mode:
        raw_mode = "pipeline"
    if raw_mode and raw_mode not in ("daily", "pipeline"):
        return LaunchOptions(
            parse_error=f"不支持的 --run 模式：{raw_mode!r}（仅支持 daily 或 pipeline）",
        )
    try:
        after = normalize_cli_after(getattr(ns, "after", None))
    except ValueError as exc:
        return LaunchOptions(parse_error=str(exc))

    raw_delay = getattr(ns, "delay_s", DEFAULT_AUTO_DELAY_S)
    try:
        delay_s = max(0, min(MAX_AUTO_DELAY_S, int(raw_delay)))
    except (TypeError, ValueError):
        delay_s = DEFAULT_AUTO_DELAY_S

    is_auto = raw_mode in ("daily", "pipeline")
    skip_disclaimer = bool(getattr(ns, "skip_disclaimer", False)) or is_auto
    return LaunchOptions(
        run_mode=raw_mode,
        pipeline=pipeline,
        resume=bool(getattr(ns, "resume", False)),
        no_launch=bool(getattr(ns, "no_launch", False)),
        after=after,
        exit_after=bool(getattr(ns, "exit_after", False)),
        close_game_on_error=bool(getattr(ns, "close_game_on_error", False)),
        no_countdown=bool(getattr(ns, "no_countdown", False)),
        minimized=bool(getattr(ns, "minimized", False)),
        delay_s=delay_s,
        skip_disclaimer=skip_disclaimer,
        hilbert_replay=bool(getattr(ns, "hilbert_replay", False)),
    )


@dataclass(frozen=True)
class ScheduleConfig:
    """Windows 任务计划程序定时启动配置。"""

    task_name: str = DEFAULT_SCHEDULE_TASK_NAME
    mode: str = "daily"  # "daily" | "pipeline"
    pipeline_name: str = ""
    time_hm: str = DEFAULT_SCHEDULE_TIME
    frequency: str = "daily"  # "daily" | "weekly"
    weekdays: tuple[str, ...] = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
    after: str = "close_game_and_app"
    resume: bool = False
    no_launch: bool = False
    exit_after: bool = True
    close_game_on_error: bool = False
    no_countdown: bool = True
    minimized: bool = False
    delay_s: int = DEFAULT_AUTO_DELAY_S


def resolve_launch_executable(
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
) -> tuple[str, list[str], str]:
    """返回 (可执行程序路径, 基础前置参数, 工作目录)，自动区分打包 EXE 与源码模式。"""
    is_frozen = getattr(sys, "frozen", False) if frozen is None else bool(frozen)
    exe_path = str(Path(executable or sys.executable).resolve())
    if is_frozen:
        work_dir = str(Path(exe_path).parent)
        return exe_path, [], work_dir
    return exe_path, ["-X", "utf8", "-m", "svhp", "gui"], str(APP_ROOT.resolve())


def build_launch_args(cfg: ScheduleConfig) -> list[str]:
    """按定时配置构造命令行参数列表。"""
    mode = "pipeline" if cfg.mode == "pipeline" else "daily"
    args: list[str] = []
    if mode == "pipeline":
        if cfg.pipeline_name.strip():
            args.extend(["--pipeline", cfg.pipeline_name.strip()])
        else:
            args.extend(["--run", "pipeline"])
    else:
        args.extend(["--run", "daily"])
        if cfg.resume:
            args.append("--resume")

    if cfg.no_launch:
        args.append("--no-launch")

    if cfg.after:
        norm_after = normalize_cli_after(cfg.after) or "none"
        short_after = _AFTER_TO_CLI_SHORT.get(norm_after, norm_after)
        args.extend(["--after", short_after])

    if cfg.no_countdown:
        args.append("--no-countdown")
    if cfg.exit_after:
        args.append("--exit-after")
    if cfg.close_game_on_error:
        args.append("--close-game-on-error")
    if cfg.minimized:
        args.append("--minimized")
    delay = max(0, min(MAX_AUTO_DELAY_S, int(cfg.delay_s)))
    if delay != DEFAULT_AUTO_DELAY_S:
        args.extend(["--delay", str(delay)])
    return args


def build_schedule_command_parts(
    cfg: ScheduleConfig,
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
) -> tuple[str, str, str, str]:
    """返回 (program, arguments, working_dir, full_command_line)。"""
    program, base_args, work_dir = resolve_launch_executable(frozen=frozen, executable=executable)
    all_args = [*base_args, *build_launch_args(cfg)]
    args_str = subprocess.list2cmdline(all_args)
    full_cmd = subprocess.list2cmdline([program, *all_args])
    return program, args_str, work_dir, full_cmd


def build_task_scheduler_xml(
    cfg: ScheduleConfig,
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
    start_date: str | None = None,
) -> str:
    """生成标准 Windows Task Scheduler 1.2 XML（UTF-16 兼容，强制交互会话 + 最高权限）。"""
    normalize_task_name(cfg.task_name)
    time_hm = normalize_time_hm(cfg.time_hm)
    date_part = start_date or datetime.now().strftime("%Y-%m-%d")
    start_boundary = f"{date_part}T{time_hm}:00"
    program, arguments, work_dir, _full = build_schedule_command_parts(
        cfg,
        frozen=frozen,
        executable=executable,
    )

    if cfg.frequency == "weekly":
        days = normalize_weekdays(cfg.weekdays)
        if not days:
            raise ValueError("按周定时必须至少勾选 1 个星期")
        day_tags = "".join(f"<{_WEEKDAY_CODE_TO_XML[d]} />" for d in days)
        schedule_block = (
            "      <ScheduleByWeek>\n"
            f"        <DaysOfWeek>{day_tags}</DaysOfWeek>\n"
            "        <WeeksInterval>1</WeeksInterval>\n"
            "      </ScheduleByWeek>\n"
        )
    else:
        schedule_block = (
            "      <ScheduleByDay>\n"
            "        <DaysInterval>1</DaysInterval>\n"
            "      </ScheduleByDay>\n"
        )

    desc = (
        f"SilverRoutine 定时自动化任务（{('方案：' + cfg.pipeline_name) if cfg.mode == 'pipeline' and cfg.pipeline_name else ('任务编排' if cfg.mode == 'pipeline' else '今日行程日常')}）。"
        "需要桌面已登录且未锁屏。"
    )
    return (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">\n'
        "  <RegistrationInfo>\n"
        f"    <Description>{xml_escape(desc)}</Description>\n"
        "  </RegistrationInfo>\n"
        "  <Triggers>\n"
        "    <CalendarTrigger>\n"
        f"      <StartBoundary>{xml_escape(start_boundary)}</StartBoundary>\n"
        "      <Enabled>true</Enabled>\n"
        f"{schedule_block}"
        "    </CalendarTrigger>\n"
        "  </Triggers>\n"
        "  <Principals>\n"
        '    <Principal id="Author">\n'
        "      <LogonType>InteractiveToken</LogonType>\n"
        "      <RunLevel>HighestAvailable</RunLevel>\n"
        "    </Principal>\n"
        "  </Principals>\n"
        "  <Settings>\n"
        "    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n"
        "    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n"
        "    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n"
        "    <AllowHardTerminate>true</AllowHardTerminate>\n"
        "    <StartWhenAvailable>false</StartWhenAvailable>\n"
        "    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\n"
        "    <IdleSettings>\n"
        "      <StopOnIdleEnd>false</StopOnIdleEnd>\n"
        "      <RestartOnIdle>false</RestartOnIdle>\n"
        "    </IdleSettings>\n"
        "    <AllowStartOnDemand>true</AllowStartOnDemand>\n"
        "    <Enabled>true</Enabled>\n"
        "    <Hidden>false</Hidden>\n"
        "    <RunOnlyIfIdle>false</RunOnlyIfIdle>\n"
        "    <WakeToRun>false</WakeToRun>\n"
        "    <ExecutionTimeLimit>PT2H</ExecutionTimeLimit>\n"
        "    <Priority>7</Priority>\n"
        "  </Settings>\n"
        '  <Actions Context="Author">\n'
        "    <Exec>\n"
        f"      <Command>{xml_escape(program)}</Command>\n"
        f"      <Arguments>{xml_escape(arguments)}</Arguments>\n"
        f"      <WorkingDirectory>{xml_escape(work_dir)}</WorkingDirectory>\n"
        "    </Exec>\n"
        "  </Actions>\n"
        "</Task>\n"
    )


@dataclass(frozen=True)
class WindowsTaskStatus:
    """Windows 任务计划程序中已注册任务的状态摘要。"""

    exists: bool
    task_name: str
    next_run: str = ""
    status_text: str = ""
    command_line: str = ""
    error: str = ""


RunnerFn = Callable[[list[str]], tuple[int, str, str]]


def _default_schtasks_runner(cmd: list[str]) -> tuple[int, str, str]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="gbk",
        errors="replace",
        timeout=15,
        creationflags=creationflags,
    )
    return int(proc.returncode), str(proc.stdout or ""), str(proc.stderr or "")


def _parse_schtasks_query_output(output: str) -> tuple[str, str, str]:
    """从 `schtasks /Query /FO LIST /V` 输出中提取下次运行时间、状态与命令行（兼容中英文 Windows）。"""
    next_run = ""
    status_text = ""
    command_line = ""
    for raw_line in output.splitlines():
        if ":" not in raw_line and "：" not in raw_line:
            continue
        sep = ":" if ":" in raw_line else "："
        key, val = raw_line.split(sep, 1)
        k = key.strip().lower()
        v = val.strip()
        if not v:
            continue
        if not next_run and (k in ("next run time", "下次运行时间")):
            next_run = v
        elif not status_text and (k in ("status", "状态")):
            status_text = v
        elif not command_line and (k in ("task to run", "要运行的任务")):
            command_line = v
    return next_run, status_text, command_line


def query_windows_task(
    task_name: str = DEFAULT_SCHEDULE_TASK_NAME,
    *,
    runner: RunnerFn | None = None,
) -> WindowsTaskStatus:
    """查询指定名称的 Windows 定时任务是否存在及其下次运行时间。"""
    clean_name = normalize_task_name(task_name)
    if runner is None and os.name != "nt":
        return WindowsTaskStatus(exists=False, task_name=clean_name, error="仅支持 Windows 系统")
    exec_fn = runner or _default_schtasks_runner
    try:
        rc, out, err = exec_fn(["schtasks", "/Query", "/TN", clean_name, "/FO", "LIST", "/V"])
    except Exception as exc:  # noqa: BLE001
        return WindowsTaskStatus(exists=False, task_name=clean_name, error=f"查询失败：{exc}")
    if rc != 0:
        return WindowsTaskStatus(exists=False, task_name=clean_name)
    next_run, status_text, command_line = _parse_schtasks_query_output(out)
    return WindowsTaskStatus(
        exists=True,
        task_name=clean_name,
        next_run=next_run,
        status_text=status_text,
        command_line=command_line,
    )


def query_windows_tasks_batch(
    task_names: Sequence[str],
    *,
    runner: RunnerFn | None = None,
) -> dict[str, WindowsTaskStatus]:
    """批量查询多个 Windows 定时任务状态；真实系统下并发执行以缩短多计划弹窗等待时间。"""
    unique_names: list[str] = []
    seen: set[str] = set()
    for raw in task_names:
        name = str(raw or "").strip()
        if name and name not in seen:
            seen.add(name)
            unique_names.append(name)
    if not unique_names:
        return {}

    # 仅 1 项、非 Windows 或注入测试 runner 时保持顺序执行，确保单测 mock 确定性
    if len(unique_names) == 1 or runner is not None or os.name != "nt":
        return {name: query_windows_task(name, runner=runner) for name in unique_names}

    results: dict[str, WindowsTaskStatus] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(4, len(unique_names)),
        thread_name_prefix="svhp_schtasks",
    ) as pool:
        fut_map = {pool.submit(query_windows_task, name, runner=None): name for name in unique_names}
        for fut, name in fut_map.items():
            try:
                results[name] = fut.result()
            except Exception as exc:  # noqa: BLE001
                results[name] = WindowsTaskStatus(exists=False, task_name=name, error=f"查询失败：{exc}")
    return results


def create_windows_task(
    cfg: ScheduleConfig,
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
    runner: RunnerFn | None = None,
) -> tuple[bool, str]:
    """创建或更新 Windows 任务计划程序定时任务（标准 schtasks /Create /XML /F）。"""
    if runner is None and os.name != "nt":
        return False, "当前操作系统不是 Windows，无法写入 Windows 任务计划程序。"
    try:
        clean_name = normalize_task_name(cfg.task_name)
        xml_content = build_task_scheduler_xml(cfg, frozen=frozen, executable=executable)
    except ValueError as exc:
        return False, str(exc)

    exec_fn = runner or _default_schtasks_runner
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="svhp_task_",
            suffix=".xml",
            delete=False,
        ) as fp:
            # Windows schtasks /XML 要求 UTF-16LE（带 BOM）与 XML 头部声明一致
            fp.write(xml_content.encode("utf-16"))
            tmp_path = Path(fp.name)
        rc, out, err = exec_fn(["schtasks", "/Create", "/TN", clean_name, "/XML", str(tmp_path), "/F"])
        if rc == 0:
            return True, f"已写入 Windows 定时任务「{clean_name}」（每日/每周 {normalize_time_hm(cfg.time_hm)} 自动触发）。"
        detail = (err or out or f"返回码 {rc}").strip()
        if "拒绝访问" in detail or "access is denied" in detail.lower():
            return False, "写入定时任务被系统拒绝：请以管理员身份运行 SilverRoutine 后重试。"
        return False, f"写入定时任务失败：{detail}"
    except Exception as exc:  # noqa: BLE001
        return False, f"写入定时任务异常：{exc}"
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def delete_windows_task(
    task_name: str = DEFAULT_SCHEDULE_TASK_NAME,
    *,
    runner: RunnerFn | None = None,
) -> tuple[bool, str]:
    """删除指定名称的 Windows 定时任务。"""
    if runner is None and os.name != "nt":
        return False, "当前操作系统不是 Windows。"
    try:
        clean_name = normalize_task_name(task_name)
    except ValueError as exc:
        return False, str(exc)
    exec_fn = runner or _default_schtasks_runner
    try:
        rc, out, err = exec_fn(["schtasks", "/Delete", "/TN", clean_name, "/F"])
    except Exception as exc:  # noqa: BLE001
        return False, f"删除定时任务异常：{exc}"
    if rc == 0:
        return True, f"已删除 Windows 定时任务「{clean_name}」。"
    detail = (err or out or f"返回码 {rc}").strip()
    if "找不到" in detail or "cannot find" in detail.lower():
        return True, f"定时任务「{clean_name}」不存在（无需删除）。"
    return False, f"删除定时任务失败：{detail}"


def open_task_scheduler_gui() -> bool:
    """打开系统自带的 Windows 任务计划程序管理控制台（taskschd.msc）。"""
    if os.name != "nt":
        return False
    try:
        os.startfile("taskschd.msc")  # type: ignore[attr-defined]
        return True
    except Exception:  # noqa: BLE001
        return False


def run_windows_task_now(
    task_name: str = DEFAULT_SCHEDULE_TASK_NAME,
    *,
    runner: RunnerFn | None = None,
) -> tuple[bool, str]:
    """通过标准 schtasks /Run 立即触发已注册的 Windows 计划任务。"""
    if runner is None and os.name != "nt":
        return False, "当前操作系统不是 Windows，无法触发系统计划任务。"
    try:
        clean_name = normalize_task_name(task_name)
    except ValueError as exc:
        return False, str(exc)
    exec_fn = runner or _default_schtasks_runner
    try:
        rc, out, err = exec_fn(["schtasks", "/Run", "/TN", clean_name])
    except Exception as exc:  # noqa: BLE001
        return False, f"触发系统计划任务异常：{exc}"
    if rc == 0:
        return True, f"已向 Windows 任务计划程序发送运行请求：「{clean_name}」。"
    detail = (err or out or f"返回码 {rc}").strip()
    if "找不到" in detail or "cannot find" in detail.lower():
        return False, f"系统计划任务「{clean_name}」尚未注册，请先写入 Windows 定时任务。"
    if "拒绝访问" in detail or "access is denied" in detail.lower():
        return False, "触发系统计划任务被拒绝：请以管理员身份运行 SilverRoutine 后重试。"
    return False, f"触发系统计划任务失败：{detail}"


# ---------- 多定时计划持久化（data/schedules.json） ----------
def new_plan_id() -> str:
    """生成短随机定时计划 ID（如 plan_a1b2c3）。"""
    return f"plan_{uuid.uuid4().hex[:6]}"


def make_unique_task_name(
    existing_names: Sequence[str],
    *,
    preferred: str = "",
) -> str:
    """为新增定时计划生成唯一合法的 Windows 计划任务名。"""
    used = {str(n or "").strip().lower() for n in existing_names if str(n or "").strip()}
    if preferred:
        try:
            clean = normalize_task_name(preferred)
            if clean.lower() not in used:
                return clean
        except ValueError:
            pass
    if DEFAULT_SCHEDULE_TASK_NAME.lower() not in used:
        return DEFAULT_SCHEDULE_TASK_NAME
    for _ in range(32):
        cand = f"SilverRoutine_{uuid.uuid4().hex[:6]}"
        if cand.lower() not in used:
            return cand
    return f"SilverRoutine_{int(datetime.now().timestamp())}"


@dataclass(frozen=True)
class ScheduledPlan:
    """本地持久化的单条定时计划（兼容旧单任务 ScheduleConfig）。"""

    id: str = "plan_default"
    label: str = "每日自动日常"
    task_name: str = DEFAULT_SCHEDULE_TASK_NAME
    enabled: bool = True
    mode: str = "daily"  # "daily" | "pipeline"
    pipeline_name: str = ""
    time_hm: str = DEFAULT_SCHEDULE_TIME
    frequency: str = "daily"  # "daily" | "weekly"
    weekdays: tuple[str, ...] = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
    after: str = "close_game_and_app"
    resume: bool = False
    no_launch: bool = False
    exit_after: bool = True
    close_game_on_error: bool = False
    no_countdown: bool = True
    minimized: bool = False
    delay_s: int = DEFAULT_AUTO_DELAY_S

    def normalized(self) -> ScheduledPlan:
        pid = " ".join(str(self.id or "").split())[:32].strip() or new_plan_id()
        label = " ".join(str(self.label or "").split())[:32].strip() or "未命名定时计划"
        try:
            task_name = normalize_task_name(self.task_name)
        except ValueError:
            task_name = DEFAULT_SCHEDULE_TASK_NAME
        mode = "pipeline" if str(self.mode or "").strip() == "pipeline" else "daily"
        pipeline_name = str(self.pipeline_name or "").strip()
        try:
            time_hm = normalize_time_hm(self.time_hm)
        except ValueError:
            time_hm = DEFAULT_SCHEDULE_TIME
        freq = "weekly" if str(self.frequency or "").strip() == "weekly" else "daily"
        days = normalize_weekdays(self.weekdays) or ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
        try:
            after = normalize_cli_after(self.after) or "none"
        except ValueError:
            after = "close_game_and_app"
        try:
            delay_s = max(0, min(MAX_AUTO_DELAY_S, int(self.delay_s)))
        except (TypeError, ValueError):
            delay_s = DEFAULT_AUTO_DELAY_S
        return ScheduledPlan(
            id=pid,
            label=label,
            task_name=task_name,
            enabled=bool(self.enabled),
            mode=mode,
            pipeline_name=pipeline_name,
            time_hm=time_hm,
            frequency=freq,
            weekdays=days,
            after=after,
            resume=bool(self.resume) and mode == "daily",
            no_launch=bool(self.no_launch),
            exit_after=bool(self.exit_after),
            close_game_on_error=bool(self.close_game_on_error),
            no_countdown=bool(self.no_countdown),
            minimized=bool(self.minimized),
            delay_s=delay_s,
        )

    def to_schedule_config(self) -> ScheduleConfig:
        p = self.normalized()
        return ScheduleConfig(
            task_name=p.task_name,
            mode=p.mode,
            pipeline_name=p.pipeline_name,
            time_hm=p.time_hm,
            frequency=p.frequency,
            weekdays=p.weekdays,
            after=p.after,
            resume=p.resume,
            no_launch=p.no_launch,
            exit_after=p.exit_after,
            close_game_on_error=p.close_game_on_error,
            no_countdown=p.no_countdown,
            minimized=p.minimized,
            delay_s=p.delay_s,
        )

    def to_launch_options(
        self,
        *,
        safe_trial: bool = False,
        is_trial: bool = False,
        skip_notify: bool = False,
    ) -> LaunchOptions:
        """转换为图形主窗口可执行的 LaunchOptions；safe_trial=True 时防误退出/熄屏/休眠。"""
        p = self.normalized()
        after = p.after
        exit_after = p.exit_after
        close_game_on_error = p.close_game_on_error
        minimized = p.minimized
        delay_s = p.delay_s
        if safe_trial:
            if after in ("close_game_and_app", "turn_off_display", "sleep_pc"):
                after = "none"
            exit_after = False
            close_game_on_error = False
            minimized = False
            delay_s = 0
        return LaunchOptions(
            run_mode=p.mode,
            pipeline=p.pipeline_name if p.mode == "pipeline" else "",
            resume=p.resume if p.mode == "daily" else False,
            no_launch=p.no_launch,
            after=after,
            exit_after=exit_after,
            close_game_on_error=close_game_on_error,
            no_countdown=p.no_countdown,
            minimized=minimized,
            delay_s=delay_s,
            skip_disclaimer=True,
            is_trial=bool(is_trial),
            skip_notify=bool(skip_notify),
        )

    def target_summary(self) -> str:
        if self.mode == "pipeline":
            return f"方案「{self.pipeline_name}」" if self.pipeline_name else "任务编排(当前)"
        return "今日行程" + ("(续跑)" if self.resume else "")

    def timing_summary(self) -> str:
        if self.frequency == "weekly":
            day_cn = {code: cn for code, cn, _xml in WEEKDAY_OPTIONS}
            days = normalize_weekdays(self.weekdays)
            if len(days) == 7:
                return f"每天 {self.time_hm}"
            return f"{'/'.join(day_cn.get(d, d) for d in days)} {self.time_hm}"
        return f"每天 {self.time_hm}"

    def to_dict(self) -> dict[str, Any]:
        p = self.normalized()
        return {
            "id": p.id,
            "label": p.label,
            "task_name": p.task_name,
            "enabled": p.enabled,
            "mode": p.mode,
            "pipeline_name": p.pipeline_name,
            "time_hm": p.time_hm,
            "frequency": p.frequency,
            "weekdays": list(p.weekdays),
            "after": p.after,
            "resume": p.resume,
            "no_launch": p.no_launch,
            "exit_after": p.exit_after,
            "close_game_on_error": p.close_game_on_error,
            "no_countdown": p.no_countdown,
            "minimized": p.minimized,
            "delay_s": p.delay_s,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ScheduledPlan:
        return cls(
            id=str(raw.get("id") or new_plan_id()),
            label=str(raw.get("label") or "每日自动日常"),
            task_name=str(raw.get("task_name") or DEFAULT_SCHEDULE_TASK_NAME),
            enabled=bool(raw.get("enabled", True)),
            mode=str(raw.get("mode") or "daily"),
            pipeline_name=str(raw.get("pipeline_name") or ""),
            time_hm=str(raw.get("time_hm") or DEFAULT_SCHEDULE_TIME),
            frequency=str(raw.get("frequency") or "daily"),
            weekdays=tuple(raw.get("weekdays") or ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")),
            after=str(raw.get("after") or "close_game_and_app"),
            resume=bool(raw.get("resume", False)),
            no_launch=bool(raw.get("no_launch", False)),
            exit_after=bool(raw.get("exit_after", True)),
            close_game_on_error=bool(raw.get("close_game_on_error", False)),
            no_countdown=bool(raw.get("no_countdown", True)),
            minimized=bool(raw.get("minimized", False)),
            delay_s=int(raw.get("delay_s", DEFAULT_AUTO_DELAY_S)),
        ).normalized()


@dataclass
class ScheduleStore:
    """多条定时计划集合。"""

    plans: list[ScheduledPlan] = field(default_factory=list)
    active_plan_id: str = ""

    def normalized(self) -> ScheduleStore:
        out: list[ScheduledPlan] = []
        seen_ids: set[str] = set()
        seen_tasks: set[str] = set()
        for raw_plan in self.plans:
            p = raw_plan.normalized()
            pid = p.id
            if pid in seen_ids:
                pid = new_plan_id()
            tname = p.task_name
            if tname.lower() in seen_tasks:
                tname = make_unique_task_name(list(seen_tasks))
            p = replace(p, id=pid, task_name=tname)
            seen_ids.add(p.id)
            seen_tasks.add(p.task_name.lower())
            out.append(p)
            if len(out) >= MAX_SCHEDULE_PLANS:
                break
        if not out:
            out = [ScheduledPlan()]
        active = self.active_plan_id if any(p.id == self.active_plan_id for p in out) else out[0].id
        return ScheduleStore(plans=out, active_plan_id=active)

    def find_by_id(self, plan_id: str) -> ScheduledPlan | None:
        return next((p for p in self.plans if p.id == plan_id), None)

    def enabled_count(self) -> int:
        return sum(1 for p in self.plans if p.enabled)

    def to_dict(self) -> dict[str, Any]:
        norm = self.normalized()
        return {
            "schema_version": 1,
            "active_plan_id": norm.active_plan_id,
            "plans": [p.to_dict() for p in norm.plans],
        }


def default_schedule_store() -> ScheduleStore:
    """首次迁移或无文件时生成默认单计划，平滑接管旧版 SilverRoutine_Daily。"""
    return ScheduleStore(
        plans=[ScheduledPlan(id="plan_default", label="每日自动日常", task_name=DEFAULT_SCHEDULE_TASK_NAME)],
        active_plan_id="plan_default",
    )


def load_schedule_store(path: Path = SCHEDULES_PATH) -> ScheduleStore:
    """读取 data/schedules.json；首次不存在时自动平滑接管 SilverRoutine_Daily。"""
    p = Path(path)
    if not p.is_file():
        return default_schedule_store()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return default_schedule_store()
        plans_raw = raw.get("plans")
        if not isinstance(plans_raw, list) or not plans_raw:
            return default_schedule_store()
        plans = [ScheduledPlan.from_dict(item) for item in plans_raw if isinstance(item, Mapping)]
        if not plans:
            return default_schedule_store()
        return ScheduleStore(
            plans=plans,
            active_plan_id=str(raw.get("active_plan_id") or plans[0].id),
        ).normalized()
    except Exception as exc:  # noqa: BLE001
        log.warning("读取定时计划存储失败（已回退默认计划）：%s", exc)
        return default_schedule_store()


def save_schedule_store(store: ScheduleStore, path: Path = SCHEDULES_PATH) -> None:
    """持久化多条定时计划至 data/schedules.json。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(store.normalized().to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def sync_all_plans_to_windows(
    store: ScheduleStore,
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
    runner: RunnerFn | None = None,
) -> list[tuple[ScheduledPlan, bool, str]]:
    """将本地全部定时计划一键同步到 Windows 任务计划程序（启用项写入/更新，禁用项移除）。"""
    results: list[tuple[ScheduledPlan, bool, str]] = []
    for plan in store.normalized().plans:
        if plan.enabled:
            ok, msg = create_windows_task(
                plan.to_schedule_config(),
                frozen=frozen,
                executable=executable,
                runner=runner,
            )
        else:
            ok, msg = delete_windows_task(plan.task_name, runner=runner)
        results.append((plan, ok, msg))
    return results


# ---------- 轻量 Windows 命名互斥锁（防止多计划重叠双开打架） ----------
class SingleInstanceGuard:
    """轻量 Windows 命名互斥锁（标准 ctypes CreateMutexW，非 Windows 自动降级 no-op）。"""

    def __init__(
        self,
        mutex_name: str = AUTO_RUN_MUTEX_NAME,
        *,
        kernel32: Any | None = None,
    ) -> None:
        self.mutex_name = str(mutex_name or AUTO_RUN_MUTEX_NAME)
        self._kernel32 = kernel32
        self._handle: int | None = None
        self._acquired: bool = False

    @property
    def acquired(self) -> bool:
        return self._acquired

    def acquire(self) -> bool:
        """尝试获取互斥锁；若已有其他定时任务实例在运行则返回 False（不阻塞）。"""
        if self._acquired:
            return True
        k32 = self._kernel32
        using_native = False
        if k32 is None:
            if os.name != "nt":
                self._acquired = True
                return True
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                # 64 位 Windows 必须声明 HANDLE 为 c_void_p，避免默认 32 位 c_int 截断句柄
                k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
                k32.CreateMutexW.restype = ctypes.c_void_p
                k32.CloseHandle.argtypes = [ctypes.c_void_p]
                k32.CloseHandle.restype = ctypes.c_bool
                using_native = True
            except Exception:  # noqa: BLE001
                self._acquired = True
                return True

        try:
            raw_handle = k32.CreateMutexW(None, False, self.mutex_name)
            handle = int(raw_handle or 0)
            if not using_native and hasattr(k32, "GetLastError"):
                last_err = int(k32.GetLastError())
            else:
                last_err = int(ctypes.get_last_error())
        except Exception as exc:  # noqa: BLE001
            log.warning("创建单实例互斥锁异常（已放行）：%s", exc)
            self._acquired = True
            return True

        if not handle:
            log.warning("CreateMutexW 返回空句柄（err=%s），跳过互斥锁拦截。", last_err)
            self._acquired = True
            return True

        if last_err == _ERROR_ALREADY_EXISTS:
            try:
                k32.CloseHandle(handle)
            except Exception:  # noqa: BLE001
                pass
            self._handle = None
            self._acquired = False
            return False

        self._handle = handle
        self._kernel32 = k32
        self._acquired = True
        return True

    def release(self) -> None:
        """释放持有的互斥锁句柄。"""
        handle = self._handle
        k32 = self._kernel32
        self._handle = None
        self._acquired = False
        if handle and k32 is not None:
            try:
                k32.CloseHandle(handle)
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self) -> SingleInstanceGuard:
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()
