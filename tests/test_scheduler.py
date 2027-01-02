from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from svhp.cli import build_parser
from svhp.pipeline import PipelineStore, build_default_profiles
from svhp.scheduler import (
    DEFAULT_SCHEDULE_TASK_NAME,
    EXIT_ALREADY_RUNNING,
    EXIT_BAD_ARGS,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USER_STOP,
    LaunchOptions,
    ScheduleConfig,
    ScheduledPlan,
    ScheduleStore,
    SingleInstanceGuard,
    build_launch_args,
    build_schedule_command_parts,
    build_task_scheduler_xml,
    create_windows_task,
    delete_windows_task,
    load_schedule_store,
    normalize_cli_after,
    normalize_task_name,
    normalize_time_hm,
    normalize_weekdays,
    parse_gui_launch_args,
    query_windows_task,
    query_windows_tasks_batch,
    run_windows_task_now,
    save_schedule_store,
    sync_all_plans_to_windows,
)


def test_parse_gui_launch_args_defaults_and_auto_modes():
    empty = parse_gui_launch_args([])
    assert not empty.is_auto_run
    assert not empty.show_help
    assert empty.parse_error == ""
    assert not empty.skip_disclaimer
    assert empty.close_game_on_error is False

    daily = parse_gui_launch_args(
        [
            "--run",
            "daily",
            "--resume",
            "--after",
            "quit",
            "--no-countdown",
            "--exit-after",
            "--close-game-on-error",
            "--minimized",
            "--delay",
            "5",
        ]
    )
    assert daily.is_auto_run
    assert daily.run_mode == "daily"
    assert daily.resume is True
    assert daily.after == "close_game_and_app"
    assert daily.no_countdown is True
    assert daily.exit_after is True
    assert daily.close_game_on_error is True
    assert daily.minimized is True
    assert daily.delay_s == 5
    assert daily.skip_disclaimer is True

    # 仅传 --pipeline 自动切换到 pipeline 模式
    pipe = parse_gui_launch_args(["--pipeline", "日常 + 城中玩法", "--after", "sleep", "--no-launch", "--close-game-on-error"])
    assert pipe.is_auto_run
    assert pipe.run_mode == "pipeline"
    assert pipe.pipeline == "日常 + 城中玩法"
    assert pipe.after == "sleep_pc"
    assert pipe.no_launch is True
    assert pipe.close_game_on_error is True

    # 未知 Qt 参数宽容忽略
    qt_mixed = parse_gui_launch_args(["--platform", "offscreen", "--run", "daily"])
    assert qt_mixed.is_auto_run and qt_mixed.parse_error == ""

    # 帮助与错误参数
    assert parse_gui_launch_args(["--help"]).show_help is True
    assert parse_gui_launch_args(["--run", "invalid"]).parse_error != ""
    assert parse_gui_launch_args(["--after", "reboot"]).parse_error != ""


def test_cli_subcommands_accept_launch_and_pipeline_args():
    from svhp.scheduler import launch_options_from_namespace

    parser = build_parser()
    gui_args = parser.parse_args(
        [
            "gui",
            "--pipeline",
            "标准日常",
            "--after",
            "display_off",
            "--no-countdown",
            "--exit-after",
            "--close-game-on-error",
            "--delay",
            "0",
        ]
    )
    assert gui_args.cmd == "gui"
    assert gui_args.pipeline == "标准日常"
    assert gui_args.after == "display_off"
    assert gui_args.no_countdown is True
    assert gui_args.exit_after is True
    assert gui_args.close_game_on_error is True
    assert gui_args.delay_s == 0
    opts = launch_options_from_namespace(gui_args)
    assert opts.close_game_on_error is True

    gui_default = parser.parse_args(["gui", "--run", "daily"])
    assert gui_default.close_game_on_error is False
    assert launch_options_from_namespace(gui_default).close_game_on_error is False

    run_pipe = parser.parse_args(["run", "pipeline", "--pipeline", "极速清体力", "--no-launch"])
    assert run_pipe.cmd == "run"
    assert run_pipe.task == "pipeline"
    assert run_pipe.pipeline == "极速清体力"
    assert run_pipe.no_launch is True


def test_normalizers_and_command_builder():
    assert normalize_cli_after("quit") == "close_game_and_app"
    assert normalize_cli_after("screen-off") == "turn_off_display"
    assert normalize_cli_after("sleep") == "sleep_pc"
    assert normalize_cli_after("close") == "close_game"
    assert normalize_cli_after("keep") == "none"
    with pytest.raises(ValueError):
        normalize_cli_after("shutdown_now")

    assert normalize_time_hm("8:5") == "08:05"
    assert normalize_time_hm("23:59") == "23:59"
    with pytest.raises(ValueError):
        normalize_time_hm("25:00")

    assert normalize_task_name("SilverRoutine_Daily") == "SilverRoutine_Daily"
    with pytest.raises(ValueError):
        normalize_task_name("../bad\\name")

    assert normalize_weekdays(["fri", "MON", "fri"]) == ("MON", "FRI")

    cfg = ScheduleConfig(
        mode="pipeline",
        pipeline_name="日常 + 城中玩法",
        after="sleep_pc",
        no_countdown=True,
        exit_after=True,
        minimized=True,
        delay_s=0,
    )
    args = build_launch_args(cfg)
    assert args == [
        "--pipeline",
        "日常 + 城中玩法",
        "--after",
        "sleep",
        "--no-countdown",
        "--exit-after",
        "--minimized",
        "--delay",
        "0",
    ]
    prog, args_str, wd, full = build_schedule_command_parts(
        cfg,
        frozen=True,
        executable=r"D:\Silver Routine\SilverRoutine.exe",
    )
    assert prog.endswith("SilverRoutine.exe")
    assert "--pipeline" in args_str and "--exit-after" in args_str
    assert "--close-game-on-error" not in args_str
    assert wd.endswith("Silver Routine")
    assert '"D:\\Silver Routine\\SilverRoutine.exe"' in full or "SilverRoutine.exe" in full

    cfg_automas = ScheduleConfig(
        mode="daily",
        after="close_game_and_app",
        no_countdown=True,
        exit_after=True,
        close_game_on_error=True,
        delay_s=0,
    )
    assert build_launch_args(cfg_automas) == [
        "--run",
        "daily",
        "--after",
        "quit",
        "--no-countdown",
        "--exit-after",
        "--close-game-on-error",
        "--delay",
        "0",
    ]


def test_task_scheduler_xml_enforces_interactive_highest_and_weekly_days():
    cfg_daily = ScheduleConfig(
        task_name="SilverRoutine_Test",
        mode="daily",
        time_hm="07:30",
        frequency="daily",
        after="close_game_and_app",
    )
    xml_daily = build_task_scheduler_xml(
        cfg_daily,
        frozen=True,
        executable=r"D:\SilverRoutine\SilverRoutine.exe",
        start_date="2026-12-31",
    )
    root = ET.fromstring(xml_daily)
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    assert root.findtext(".//t:LogonType", namespaces=ns) == "InteractiveToken"
    assert root.findtext(".//t:RunLevel", namespaces=ns) == "HighestAvailable"
    assert root.findtext(".//t:StartBoundary", namespaces=ns) == "2026-12-31T07:30:00"
    assert root.findtext(".//t:Command", namespaces=ns).endswith("SilverRoutine.exe")
    assert "--run daily" in root.findtext(".//t:Arguments", namespaces=ns)
    assert root.find(".//t:ScheduleByDay", namespaces=ns) is not None

    cfg_weekly = ScheduleConfig(
        task_name="SilverRoutine_Weekly",
        mode="pipeline",
        pipeline_name="极速清体力",
        time_hm="21:15",
        frequency="weekly",
        weekdays=("MON", "WED", "FRI"),
    )
    xml_weekly = build_task_scheduler_xml(
        cfg_weekly,
        frozen=False,
        executable=r"C:\Python312\python.exe",
        start_date="2026-12-31",
    )
    root_w = ET.fromstring(xml_weekly)
    assert root_w.find(".//t:ScheduleByWeek/t:DaysOfWeek/t:Monday", namespaces=ns) is not None
    assert root_w.find(".//t:ScheduleByWeek/t:DaysOfWeek/t:Wednesday", namespaces=ns) is not None
    assert root_w.find(".//t:ScheduleByWeek/t:DaysOfWeek/t:Friday", namespaces=ns) is not None
    assert root_w.find(".//t:ScheduleByWeek/t:DaysOfWeek/t:Sunday", namespaces=ns) is None
    assert "-m svhp gui" in root_w.findtext(".//t:Arguments", namespaces=ns)


def test_windows_schtasks_wrappers_with_mock_runner():
    captured_cmds: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
        captured_cmds.append(list(cmd))
        if "/Query" in cmd:
            return (
                0,
                "主机名:        PC\n任务名:        \\SilverRoutine_Daily\n下次运行时间:  2027/01/01 08:00:00\n状态:          就绪\n要运行的任务:  D:\\SilverRoutine\\SilverRoutine.exe --run daily\n",
                "",
            )
        if "/Create" in cmd:
            xml_idx = cmd.index("/XML") + 1
            xml_path = Path(cmd[xml_idx])
            assert xml_path.is_file()
            content = xml_path.read_bytes().decode("utf-16")
            assert "InteractiveToken" in content
            return 0, "成功: 已成功创建计划任务", ""
        if "/Delete" in cmd:
            return 0, "成功: 计划任务已成功删除", ""
        return 1, "", "unknown"

    st = query_windows_task(DEFAULT_SCHEDULE_TASK_NAME, runner=fake_runner)
    assert st.exists is True
    assert st.next_run == "2027/01/01 08:00:00"
    assert st.status_text == "就绪"
    assert "SilverRoutine.exe" in st.command_line

    ok_c, msg_c = create_windows_task(ScheduleConfig(), frozen=True, executable=r"D:\SR\SilverRoutine.exe", runner=fake_runner)
    assert ok_c is True and "SilverRoutine_Daily" in msg_c

    ok_d, msg_d = delete_windows_task(DEFAULT_SCHEDULE_TASK_NAME, runner=fake_runner)
    assert ok_d is True and "已删除" in msg_d
    assert len(captured_cmds) == 3

    # 批量查询自动去重且仅对唯一任务名各查询一次
    captured_cmds.clear()
    batch = query_windows_tasks_batch(
        [DEFAULT_SCHEDULE_TASK_NAME, DEFAULT_SCHEDULE_TASK_NAME, "SilverRoutine_Extra"],
        runner=fake_runner,
    )
    assert set(batch.keys()) == {DEFAULT_SCHEDULE_TASK_NAME, "SilverRoutine_Extra"}
    assert len(captured_cmds) == 2


def test_pipeline_store_find_profile_by_id_or_name():
    store = PipelineStore(active_profile_id="default_daily", profiles=build_default_profiles())
    assert store.find_profile("default_daily").name == "标准日常"
    assert store.find_profile("极速清体力").id == "fast_stamina"
    assert store.find_profile("FAST_STAMINA").id == "fast_stamina"
    assert store.find_profile("不存在的方案") is None


def test_gui_schedule_dialog_and_cli_auto_run_offscreen(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.gui import LauncherWindow
    from svhp.gui.schedule_dialog import ScheduleTaskDialog

    app = QApplication.instance() or QApplication([])

    # 1. 验证定时任务助手弹窗（注入 mock runner，绝不修改真实系统计划任务）
    def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
        if "/Query" in cmd:
            return 1, "", "错误: 系统找不到指定的文件。"
        return 0, "ok", ""

    with tempfile.TemporaryDirectory() as td_dlg:
        dlg = ScheduleTaskDialog(
            pipeline_names=["标准日常", "极速清体力"],
            default_pipeline="标准日常",
            schedules_path=Path(td_dlg) / "schedules.json",
            frozen=True,
            executable=r"D:\SilverRoutine\SilverRoutine.exe",
            schtasks_runner=fake_runner,
        )
        try:
            assert "--run daily" in dlg.edit_args.text()
            assert dlg.btn_delete_task.isEnabled() is False
            assert dlg.btn_run_system_task.isEnabled() is False
            assert (
                dlg.build_automas_args_text()
                == "--run daily --after quit --no-countdown --exit-after --close-game-on-error --delay 0"
            )
            # 切换为 pipeline 模式并选择「极速清体力」
            dlg.combo_mode.setCurrentIndex(1)
            idx = dlg.combo_pipeline.findData("极速清体力")
            dlg.combo_pipeline.setCurrentIndex(idx)
            assert "--pipeline 极速清体力" in dlg.edit_args.text()
            assert "SilverRoutine.exe" in dlg.edit_full_cmd.text()
            assert (
                dlg.build_automas_args_text()
                == "--pipeline 极速清体力 --after quit --no-countdown --exit-after --close-game-on-error --delay 0"
            )
        finally:
            dlg.close()

    # 2. 验证 LauncherWindow CLI 自动启动预检与退出码（离线不拉起游戏）
    with tempfile.TemporaryDirectory() as td:
        prefs = Path(td) / "prefs.json"
        progress = Path(td) / "progress.json"
        ledger = Path(td) / "ledger.jsonl"
        pipelines = Path(td) / "pipelines.json"
        win = LauncherWindow(
            prefs_path=prefs,
            progress_path=progress,
            ledger_path=ledger,
            pipelines_path=pipelines,
        )
        try:
            assert hasattr(win, "btn_schedule_task")
            # 定时倒计时可被 request_stop 取消并标记 EXIT_USER_STOP
            win.schedule_cli_auto_run(LaunchOptions(run_mode="daily", delay_s=30, exit_after=True))
            assert win._auto_start_timer is not None and win._auto_start_timer.isActive()
            win.request_stop()
            assert win._auto_start_timer is None
            assert win.exit_code == EXIT_USER_STOP

            # 找不到指定方案时，不弹阻塞框且返回 EXIT_BAD_ARGS
            ok_miss = win.start_cli_auto_run(
                LaunchOptions(run_mode="pipeline", pipeline="不存在的方案", delay_s=0, exit_after=False)
            )
            assert ok_miss is False
            assert win.exit_code == EXIT_BAD_ARGS

            # 指定 --no-launch 且当前无游戏窗口时，不弹阻塞框且返回 EXIT_ERROR
            monkeypatch.setattr("svhp.gui.window.find_game_windows", lambda include_minimized=True: [])
            ok_nol = win.start_cli_auto_run(
                LaunchOptions(run_mode="daily", no_launch=True, delay_s=0, exit_after=False)
            )
            assert ok_nol is False
            assert win.exit_code == EXIT_ERROR

            # _on_finished 正确设置退出码并在 no_countdown 模式下跳过弹窗
            quit_called = []
            monkeypatch.setattr(win, "quit_application", lambda: quit_called.append(True))
            win._cli_run_active = True
            win._cli_exit_after = True
            win._cli_no_countdown = True
            win._active_post_action = "close_game_and_app"
            win._on_finished(True, "日常已完成")
            assert win.exit_code == EXIT_OK
            assert quit_called == [True]
        finally:
            win._force_quit = True
            win.close()
            app.processEvents()


def test_multi_schedule_store_migration_sync_and_run_now(tmp_path: Path):
    store_path = tmp_path / "schedules.json"

    # 1. 首次不存在时自动平滑接管 SilverRoutine_Daily
    initial = load_schedule_store(store_path)
    assert len(initial.plans) == 1
    assert initial.plans[0].task_name == DEFAULT_SCHEDULE_TASK_NAME
    assert initial.plans[0].enabled is True

    # 2. 多计划保存、读取与批量同步（启用写 Create，禁用写 Delete）
    plan_workday = ScheduledPlan(
        id="plan_wd",
        label="工作日极速清体力",
        task_name="SilverRoutine_Daily",
        enabled=True,
        mode="pipeline",
        pipeline_name="极速清体力",
        time_hm="07:30",
        frequency="weekly",
        weekdays=("MON", "TUE", "WED", "THU", "FRI"),
        after="sleep_pc",
    )
    plan_disabled = ScheduledPlan(
        id="plan_wk",
        label="周末全套",
        task_name="SilverRoutine_Weekend",
        enabled=False,
        mode="daily",
        time_hm="10:00",
    )
    save_schedule_store(ScheduleStore(plans=[plan_workday, plan_disabled], active_plan_id="plan_wd"), store_path)
    reloaded = load_schedule_store(store_path)
    assert len(reloaded.plans) == 2
    assert reloaded.enabled_count() == 1
    assert reloaded.find_by_id("plan_wd").pipeline_name == "极速清体力"

    cmds: list[list[str]] = []

    def mock_runner(cmd: list[str]) -> tuple[int, str, str]:
        cmds.append(list(cmd))
        return 0, "ok", ""

    sync_res = sync_all_plans_to_windows(
        reloaded,
        frozen=True,
        executable=r"D:\SR\SilverRoutine.exe",
        runner=mock_runner,
    )
    assert len(sync_res) == 2 and all(ok for _p, ok, _m in sync_res)
    assert any("/Create" in c and "SilverRoutine_Daily" in c for c in cmds)
    assert any("/Delete" in c and "SilverRoutine_Weekend" in c for c in cmds)

    # 3. 触发系统计划任务 schtasks /Run
    ok_run, msg_run = run_windows_task_now("SilverRoutine_Daily", runner=mock_runner)
    assert ok_run is True and "SilverRoutine_Daily" in msg_run
    assert any("/Run" in c and "/TN" in c for c in cmds)

    # 4. 一键试跑安全选项：默认屏蔽自动退出/休眠/异常关游戏，保留 [试跑] 标记，支持跳过推送
    plan_with_err_close = ScheduledPlan.from_dict(
        {**plan_workday.to_dict(), "close_game_on_error": True}
    )
    assert plan_with_err_close.close_game_on_error is True
    assert plan_with_err_close.to_schedule_config().close_game_on_error is True
    assert plan_with_err_close.to_dict()["close_game_on_error"] is True

    safe_opts = plan_with_err_close.to_launch_options(safe_trial=True, is_trial=True, skip_notify=False)
    assert safe_opts.after == "none"
    assert safe_opts.exit_after is False
    assert safe_opts.close_game_on_error is False
    assert safe_opts.delay_s == 0
    assert safe_opts.is_trial is True
    assert safe_opts.skip_notify is False

    skip_opts = plan_with_err_close.to_launch_options(safe_trial=False, is_trial=True, skip_notify=True)
    assert skip_opts.after == "sleep_pc"
    assert skip_opts.exit_after is True
    assert skip_opts.close_game_on_error is True
    assert skip_opts.skip_notify is True


def test_single_instance_guard_and_launch_gui_exit_code_4(tmp_path: Path):
    class _FakeKernel32:
        def __init__(self, already_exists: bool) -> None:
            self.already_exists = already_exists
            self.closed: list[int] = []
            self.created: list[str] = []

        def CreateMutexW(self, _attr, _own, name):  # noqa: N802
            self.created.append(name)
            return 1001

        def GetLastError(self):  # noqa: N802
            return 183 if self.already_exists else 0

        def CloseHandle(self, h):  # noqa: N802
            self.closed.append(h)
            return 1

    # 成功获取并释放
    k_ok = _FakeKernel32(already_exists=False)
    guard_ok = SingleInstanceGuard(kernel32=k_ok)
    assert guard_ok.acquire() is True
    assert guard_ok.acquired is True
    guard_ok.release()
    assert k_ok.closed == [1001]

    # 冲突时返回 False 且立即关闭重复句柄
    k_dup = _FakeKernel32(already_exists=True)
    guard_dup = SingleInstanceGuard(kernel32=k_dup)
    assert guard_dup.acquire() is False
    assert guard_dup.acquired is False
    assert k_dup.closed == [1001]

    # launch_gui 在定时任务自动运行且互斥冲突时优雅退出返回 EXIT_ALREADY_RUNNING (4)
    # 且绝不覆盖或清空正在运行的正式实例的 latest.log
    from svhp.gui.window import launch_gui

    k_conflict = _FakeKernel32(already_exists=True)
    guard_conflict = SingleInstanceGuard(kernel32=k_conflict)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    existing_latest = logs_dir / "latest.log"
    existing_latest.write_text("2027-01-01 08:00:00 正式实例运行中\n", encoding="utf-8")
    rc = launch_gui(
        ["--run", "daily", "--exit-after"],
        instance_guard=guard_conflict,
        logs_dir=logs_dir,
    )
    assert rc == EXIT_ALREADY_RUNNING
    assert any(logs_dir.glob("session_*.log"))
    assert existing_latest.read_text(encoding="utf-8") == "2027-01-01 08:00:00 正式实例运行中\n"


def test_schedule_dialog_multi_plans_and_trial_callback(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.gui.schedule_dialog import ScheduleTaskDialog

    _app = QApplication.instance() or QApplication([])
    store_path = tmp_path / "schedules.json"
    trial_received: list[LaunchOptions] = []

    query_calls: list[str] = []

    def mock_runner(cmd: list[str]) -> tuple[int, str, str]:
        if "/Query" in cmd:
            tn = cmd[cmd.index("/TN") + 1]
            query_calls.append(tn)
            if tn == "SilverRoutine_Daily":
                return 0, "下次运行时间: 2027/01/02 08:00:00\n状态: 就绪\n", ""
        return 1, "", "找不到"

    dlg = ScheduleTaskDialog(
        pipeline_names=["标准日常", "极速清体力"],
        default_pipeline="极速清体力",
        schedules_path=store_path,
        frozen=True,
        executable=r"D:\SR\SilverRoutine.exe",
        schtasks_runner=mock_runner,
        on_trial_run=lambda opts: trial_received.append(opts),
    )
    try:
        # 初始已平滑接管默认计划且检测到 Windows 已注册 -> 系统试跑按钮可用（且仅查询 1 次无重复）
        assert dlg.plan_list.count() == 1
        assert dlg.btn_run_system_task.isEnabled() is True
        assert len(query_calls) == 1

        # 新建第二条计划并验证重名 Windows 任务名拦截
        p2 = dlg.add_new_plan()
        assert p2 is not None and dlg.plan_list.count() == 2
        assert dlg._find_duplicate_task_name_plan("SilverRoutine_Daily", exclude_id=p2.id) is not None
        p3 = dlg.duplicate_current_plan()
        assert p3 is not None and dlg.plan_list.count() == 3

        # 切换回已缓存的计划行不再触发额外 schtasks /Query
        calls_before_switch = len(query_calls)
        dlg.plan_list.setCurrentRow(0)
        assert len(query_calls) == calls_before_switch

        # 触发当前窗口一键试跑：默认开启防误休眠 + 不跳过通知（带 [试跑] 标记）
        dlg.cb_trial_safe_after.setChecked(True)
        dlg.cb_trial_skip_notify.setChecked(False)
        opts = dlg.trigger_current_window_trial()
        assert opts is not None
        assert len(trial_received) == 1
        assert trial_received[0].is_trial is True
        assert trial_received[0].skip_notify is False
        assert trial_received[0].after == "none"
        assert trial_received[0].exit_after is False
    finally:
        dlg.close()
