from __future__ import annotations

import os
import tempfile
from pathlib import Path

from svhp.cli import build_parser
from svhp.gui import (
    load_launcher_prefs,
    load_selected_steps,
    log_to_html,
    save_selected_steps,
    validate_launch_options,
)
from svhp.tasks.daily import DAILY_STEPS


def test_gui_and_run_cli_subcommands():
    parser = build_parser()
    assert parser.parse_args(["gui"]).cmd == "gui"
    run_args = parser.parse_args(["run", "daily"])
    assert run_args.cmd == "run" and run_args.task == "daily" and not run_args.no_launch


def test_gui_validate_launch_options():
    assert validate_launch_options([]) is not None
    assert validate_launch_options(["stamina"]) is None


def test_gui_log_to_html_colors():
    assert "#F4D47A" in log_to_html("13:44:04 === 完成 邮件领取 ===")
    assert "#F09B86" in log_to_html("13:44:05 [实机] 点击 领取")
    assert "#F06A5A" in log_to_html("13:44:06 已停止: 触发急停")


def test_gui_prefs_persistence_and_fallback():
    with tempfile.TemporaryDirectory() as td:
        prefs = Path(td) / "launcher_prefs.json"
        valid = [s.id for s in DAILY_STEPS]
        assert valid == ["stamina", "estate", "battle_pass", "gift", "todo"]
        # 缺失文件回退全选、不自动关游戏
        loaded0 = load_launcher_prefs(valid, prefs)
        assert loaded0.selected_steps == valid
        assert loaded0.close_game_after is False
        assert loaded0.launcher_path == ""
        # 保存并精准恢复，自动过滤未知旧 ID
        save_selected_steps(["todo", "battle_pass", "obsolete_step"], prefs)
        assert load_selected_steps(valid, prefs) == ["battle_pass", "todo"]
        # 损坏 JSON 安全回退全选
        prefs.write_text("{broken", encoding="utf-8")
        assert load_selected_steps(valid, prefs) == valid

        # 旧版 launcher_prefs.json（含已移除的 mail/activity 与已迁移雷达字段）宽容忽略且向后兼容
        prefs.write_text(
            '{"selected_steps":["mail","stamina","activity"],"stamina_target":"动机分析","external_map_dir":"E:/maps","radar_hotkeys":{"bigmap":"Alt+M"}}',
            encoding="utf-8",
        )
        legacy = load_launcher_prefs(valid, prefs)
        assert legacy.selected_steps == ["stamina"]
        assert legacy.stamina_target == "动机分析"
        assert legacy.stamina_schedule_enabled is False
        assert legacy.stamina_queue == ()
        assert not hasattr(legacy, "external_map_dir")
        assert not hasattr(legacy, "radar_hotkeys")
        assert legacy.high_performance_mode is False

        # 高性能识别模式持久化往返
        from dataclasses import replace
        from svhp.gui.prefs import save_launcher_prefs

        save_launcher_prefs(replace(legacy, high_performance_mode=True), prefs)
        reloaded = load_launcher_prefs(valid, prefs)
        assert reloaded.high_performance_mode is True


def test_gui_window_constructs_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.gui import LauncherWindow

    with tempfile.TemporaryDirectory() as td:
        prefs = Path(td) / "prefs.json"
        progress = Path(td) / "daily_progress.json"
        app = QApplication.instance() or QApplication([])
        win = LauncherWindow(prefs_path=prefs, progress_path=progress, ledger_path=Path(td) / "ledger.jsonl")
        try:
            assert not hasattr(win, "mode_switch")
            assert not hasattr(win, "cb_risk")
            assert win.btn_auto_launcher.text() == "自动探查"
            assert win.btn_manual_launcher.text() == "手动选择"
            assert win.btn_start.text() == "开始日常"
            assert win.btn_open_diag.text() == "打开诊断目录"
            assert not win.cb_close_after.isChecked()
            assert not win.cb_liquid_glass.isChecked()
            assert win._skip_disclaimer is False
            assert win._simplified_combat_checked is False
            assert win.selected_stamina_target() == "实战锻炼"
            assert not win.resume_bar.isVisible()
            assert len(win.step_cards) == 5
            # 待办事项已排在最后 05 号位，确保清体力、领地产与送礼后再统一收满活跃度
            assert win.step_cards["todo"].index == 5
            assert win.selected_step_ids()[-1] == "todo"

            # 模拟当天中断失败 -> 显示断点续跑提示条（对齐窗口当前 daily_reset_hour，避免 UTC 00:00~03:59 跨日差异）
            from svhp.progress import record_step_progress

            rh = win.selected_daily_reset_hour()
            record_step_progress("stamina", "done", progress, reset_hour=rh)
            record_step_progress("estate", "failed", progress, reset_hour=rh)
            win.refresh_resume_banner()
            assert not win.resume_bar.isHidden()
            assert "城市地产收益" in win.lbl_resume.text()
            win.reset_today_progress()
            assert win.resume_bar.isHidden()

            # 取消勾选行程 & 勾选完成后关闭游戏 & 切换历练副本，持久化到 prefs_path
            win.step_cards["stamina"].setChecked(False)
            win.step_cards["battle_pass"].setChecked(False)
            win.cb_close_after.setChecked(True)
            win.combo_stamina.setCurrentIndex(2)
            assert win.selected_stamina_target() == "资金筹集"
            expected = win.selected_step_ids()
            assert "stamina" not in expected and "battle_pass" not in expected

            # 行程卡状态切换联动
            win._on_step_state("estate", "done", "ok")
            assert win.step_cards["estate"].state == "done"
            win._on_step_state("todo", "failed", "err")
            assert win.step_cards["todo"].state == "failed"

            assert win.pages.count() == 6
            # 本体不再持有雷达旧内部属性或设置中心雷达分类
            assert not hasattr(win, "settings_stack")
            assert not hasattr(win, "_radar_thread")
            assert not hasattr(win, "_radar_hk_timer")
            assert not hasattr(win, "btn_open_bigmap")
            assert not hasattr(win, "card_entry_radar_keys")
            # 城中玩法已预热挂载 map_radar；未配置外部地图目录时热键定时器按需休眠，避免待机空转唤醒 CPU
            assert "map_radar" in win._activities_page.activity_ids
            radar_panel = win._activities_page.get_panel("map_radar")
            assert radar_panel is not None
            assert not radar_panel.controller.is_hotkey_timer_active
            # 设置页直接展示战斗策略配置切换与持久化
            win.pages.setCurrentIndex(4)
            idx_main_carry = win.combo_combat_mode.findData("main_carry")
            win.combo_combat_mode.setCurrentIndex(idx_main_carry)
            win.combo_main_slot.setCurrentIndex(win.combo_main_slot.findData(3))
            win.combo_claim_mode.setCurrentIndex(win.combo_claim_mode.findData("single"))
            win.sub_q_checks[1].setChecked(True)
            win.sub_q_checks[2].setChecked(False)
            win.spin_sub_q_interval.setValue(20)
            win.cb_auto_defend.setChecked(False)
            win.spin_reward_timeout.setValue(80)
            win.cb_liquid_glass.setChecked(True)
            win._on_simplified_combat_checked()
            assert win._simplified_combat_checked is True
            cc = win.selected_combat_config()
            assert cc.mode == "main_carry" and cc.main_slot == 3 and cc.claim_mode == "single"
            assert cc.sub_q_slots == (1, 4) and cc.sub_q_interval_s == 20.0
            assert cc.auto_defend is False and cc.reward_timeout_s == 80.0
            # 雷达热键与面板交互联动（在独立玩法面板内）
            from svhp.copilot.hotkeys import HotkeyBinding

            radar_panel._on_hotkey_captured("bigmap", HotkeyBinding.from_str("Alt+M"))
            assert radar_panel.btn_open_bigmap.text() == "全城地图 (Alt+M)"
            assert radar_panel.controller.radar_hotkeys.bigmap.display_text() == "Alt+M"
            # P2-1 排班模式展开、配置与持久化
            assert win.stamina_queue_bar.isHidden()
            win.cb_stamina_schedule.setChecked(True)
            assert not win.stamina_queue_bar.isHidden()
            win.queue_spins["实战锻炼"].setValue(1)
            win.queue_spins["动机分析"].setValue(2)
            win.queue_spins["资金筹集"].setValue(1)
            assert len(win.selected_stamina_queue()) == 3
            assert "排班" in win.step_cards["stamina"].desc
        finally:
            win.close()
            app.processEvents()

        # 第二次启动：精准恢复勾选行程、完成后关闭游戏、历练副本目标、战斗策略与排班
        win2 = LauncherWindow(prefs_path=prefs, progress_path=progress, ledger_path=Path(td) / "ledger.jsonl")
        try:
            assert win2.selected_step_ids() == expected
            assert win2.cb_close_after.isChecked()
            assert win2.selected_stamina_target() == "资金筹集"
            assert win2.cb_stamina_schedule.isChecked()
            assert [(x.target, x.rounds) for x in win2.selected_stamina_queue()] == [
                ("实战锻炼", 1),
                ("动机分析", 2),
                ("资金筹集", 1),
            ]
            cc2 = win2.selected_combat_config()
            assert cc2.mode == "main_carry" and cc2.main_slot == 3 and cc2.claim_mode == "single"
            assert cc2.sub_q_slots == (1, 4) and cc2.sub_q_interval_s == 20.0
            assert cc2.auto_defend is False and cc2.reward_timeout_s == 80.0
            assert win2.cb_liquid_glass.isChecked() is True
            assert win2._simplified_combat_checked is True
            win2._reset_simplified_combat_check()
            assert win2._simplified_combat_checked is False
            radar_panel2 = win2._activities_page.get_panel("map_radar")
            assert radar_panel2 is not None
            assert radar_panel2.controller.radar_hotkeys.bigmap.display_text() == "Alt+M"
            assert radar_panel2.btn_open_bigmap.text() == "全城地图 (Alt+M)"
        finally:
            win2.close()
            app.processEvents()


def test_dark_gold_theme_and_activity_panels_scroll_wrapped():
    """验证全局暗金 QSS 覆盖复选框/输入框/下拉/微调箭头，且三个玩法面板均具备无框 QScrollArea 防裁切。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QScrollArea

    from svhp.gui import LauncherWindow, theme as T

    app = QApplication.instance() or QApplication([])
    qss = T.stylesheet()
    for selector in (
        "QCheckBox::indicator:checked",
        "QLineEdit:focus",
        "QComboBox::down-arrow",
        "QSpinBox::up-button",
        "QSpinBox::down-button",
        "QSpinBox::up-arrow",
        "QSpinBox::down-arrow",
    ):
        assert selector in qss, f"全局暗金 QSS 缺少 {selector}"

    with tempfile.TemporaryDirectory() as td:
        win = LauncherWindow(
            prefs_path=Path(td) / "prefs.json",
            progress_path=Path(td) / "progress.json",
            ledger_path=Path(td) / "ledger.jsonl",
        )
        try:
            for aid in ("redvine", "coffee", "map_radar"):
                panel = win._activities_page.open_activity(aid)
                scrolls = panel.findChildren(QScrollArea)
                assert scrolls, f"玩法面板 {aid} 缺少防裁切 QScrollArea"
                assert scrolls[0].widgetResizable() is True
                assert scrolls[0].frameShape() == QScrollArea.Shape.NoFrame

            # 行动卷宗已移除旧今日/7天精力汇总，替换为实时精力与回满倒计时
            assert not hasattr(win, "tile_ledger_today")
            assert not hasattr(win, "tile_ledger_week")
            assert "尚无清体力记录" in win.tile_stamina_full.value

            # 今日行程卡片与底部开关无多余全角括号说明
            assert "（" not in win.step_cards["stamina"].desc
            assert "（" not in win.step_cards["todo"].title
            assert "（" not in win.cb_close_after.text()

            # 主页面栈与城中玩法页栈均使用 AnimatedStackedWidget，且原创矢量图标绘制全覆盖无异常
            from PySide6.QtCore import QRectF
            from PySide6.QtGui import QImage, QPainter
            from svhp.gui.widgets import AnimatedStackedWidget, paint_feature_icon

            assert isinstance(win.pages, AnimatedStackedWidget)
            assert isinstance(win._activities_page.stack, AnimatedStackedWidget)
            assert T.is_liquid_glass() is False

            # 启动免责声明弹窗：默认未勾选「不再弹出」，勾选后可持久化
            from svhp.gui.window import DisclaimerDialog

            dlg = DisclaimerDialog(skip_checked=False, parent=win)
            try:
                assert dlg.dont_show_again is False
                dlg.chk_dont_show.setChecked(True)
                assert dlg.dont_show_again is True
            finally:
                dlg.close()

            img = QImage(32, 32, QImage.Format.Format_ARGB32)
            painter = QPainter(img)
            try:
                for icon_id in ("itinerary", "activities", "dossier", "settings", "codex", "map_radar", "redvine", "coffee", "hybrid"):
                    paint_feature_icon(painter, QRectF(4, 4, 24, 24), icon_id, T.qc(T.GOLD_HI), active=True)
            finally:
                painter.end()
        finally:
            win.close()
            app.processEvents()


def test_app_version_icon_and_meipass_resolution(monkeypatch):
    """验证 SemVer 版本号、多尺寸原创罗盘图标加载、_MEIPASS 优先解析与缺失静默回退。"""
    import re
    import sys

    from PIL import Image
    from PySide6.QtWidgets import QApplication

    import svhp
    from svhp.gui.window import (
        DisclaimerDialog,
        LauncherWindow,
        load_app_icon,
        resolve_app_icon_path,
        set_windows_app_user_model_id,
    )

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    assert re.fullmatch(r"\d+\.\d+\.\d+", svhp.__version__)

    # 1) 原创 .ico 文件存在且含完整多尺寸
    icon_path = resolve_app_icon_path()
    assert icon_path is not None and icon_path.name == "silver_routine.ico"
    with Image.open(icon_path) as ico:
        sizes = sorted(ico.info.get("sizes", set()))
    for expected_sz in (16, 24, 32, 48, 64, 128, 256):
        assert (expected_sz, expected_sz) in sizes

    # 2) 模拟 PyInstaller 冻结目录 _MEIPASS 优先解析
    with tempfile.TemporaryDirectory() as td:
        fake_ico = Path(td) / "assets" / "icon" / "silver_routine.ico"
        fake_ico.parent.mkdir(parents=True, exist_ok=True)
        fake_ico.write_bytes(icon_path.read_bytes())
        monkeypatch.setattr(sys, "_MEIPASS", td, raising=False)
        assert resolve_app_icon_path() == fake_ico

    # 3) 图标缺失时静默回退空 QIcon，不抛异常
    missing_icon = load_app_icon(Path("nonexistent_dir/missing_silver_routine.ico"))
    assert missing_icon.isNull()

    # 4) Windows AppUserModelID 设置调用安全不崩溃
    assert isinstance(set_windows_app_user_model_id(), bool)

    # 5) 主窗口与免责声明弹窗均已挂载原创罗盘图标且标题含 v1.0.0
    app = QApplication.instance() or QApplication([])
    assert not load_app_icon().isNull()
    with tempfile.TemporaryDirectory() as td:
        win = LauncherWindow(
            prefs_path=Path(td) / "prefs.json",
            progress_path=Path(td) / "progress.json",
            ledger_path=Path(td) / "ledger.jsonl",
        )
        dlg = DisclaimerDialog(skip_checked=False, parent=win)
        try:
            assert f"v{svhp.__version__}" in win.windowTitle()
            assert not win.windowIcon().isNull()
            assert not dlg.windowIcon().isNull()
            # 雷达面板与侦探守则双入口离线地图 GitHub 按钮均就绪
            from PySide6.QtGui import QDesktopServices
            from svhp.config import OFFLINE_MAP_GITHUB_URL

            opened_urls: list[str] = []
            monkeypatch.setattr(QDesktopServices, "openUrl", lambda u: (opened_urls.append(u.toString()), True)[1])
            radar_panel = win._activities_page.get_panel("map_radar")
            assert radar_panel is not None
            assert radar_panel.btn_download_map.text() == "社区地图项目 (第三方)"
            assert win.btn_download_offline_map.text() == "社区地图项目 (第三方)"
            assert win.btn_check_update.text() == "检查更新"
            assert win.btn_open_github.text() == "项目主页 (GitHub)"
            radar_panel.open_offline_map_download_page()
            win.open_offline_map_download_page()
            win.open_github_repo_page()
            from svhp.config import GITHUB_REPO_URL

            assert opened_urls == [OFFLINE_MAP_GITHUB_URL, OFFLINE_MAP_GITHUB_URL, GITHUB_REPO_URL]
        finally:
            dlg.close()
            win.close()
            app.processEvents()


def test_gui_update_banner_ignore_and_manual_check_offline(monkeypatch):
    """验证顶部更新提示条、忽略此版持久化、手动检查三态反馈与断网静默（全程离线 mock）。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QApplication

    import svhp
    import svhp.gui.window as win_mod
    from svhp.config import GITHUB_RELEASES_URL
    from svhp.gui.window import LauncherWindow
    from svhp.updater import UpdateCheckResult

    cur_ver = svhp.__version__
    next_ver = "9.9.9"
    app = QApplication.instance() or QApplication([])
    opened_urls: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda u: (opened_urls.append(u.toString()), True)[1])

    with tempfile.TemporaryDirectory() as td:
        prefs = Path(td) / "prefs.json"
        win = LauncherWindow(
            prefs_path=prefs,
            progress_path=Path(td) / "progress.json",
            ledger_path=Path(td) / "ledger.jsonl",
        )
        try:
            assert win.update_banner.isHidden()
            assert win._update_timer.interval() == 1500

            # 1) 后台静默检查失败：完全静默，不展示提示条也不改状态文本
            win._on_update_checked(
                UpdateCheckResult(ok=False, current_version=cur_ver, error="offline"),
                manual=False,
            )
            assert win.update_banner.isHidden()
            assert f"当前版本 v{cur_ver}" in win.lbl_update_status.text()

            # 2) 后台静默检查发现新版本：展示温和提示条，点击前往下载打开 Release URL
            new_res = UpdateCheckResult(
                ok=True,
                current_version=cur_ver,
                latest_version=f"v{next_ver}",
                has_update=True,
                release_url=f"{GITHUB_RELEASES_URL}/tag/v{next_ver}",
                summary="修复若干识别问题",
                source="api",
            )
            win._on_update_checked(new_res, manual=False)
            assert not win.update_banner.isHidden()
            assert f"v{next_ver}" in win.lbl_update_banner.text()
            win.open_update_release_page()
            assert opened_urls == [f"{GITHUB_RELEASES_URL}/tag/v{next_ver}"]

            # 3) 点击「忽略此版」：隐藏并持久化，后续同版本静默检查不再打扰
            win.ignore_pending_update()
            assert win.update_banner.isHidden()
            assert load_launcher_prefs([s.id for s in DAILY_STEPS], prefs).ignored_update_version == next_ver
            win._on_update_checked(new_res, manual=False)
            assert win.update_banner.isHidden()

            # 4) 手动检查三种反馈态：已是最新 / 发现新版本 / 无法连接
            win._on_update_checked(
                UpdateCheckResult(ok=True, current_version=cur_ver, latest_version=f"v{cur_ver}", has_update=False, source="api"),
                manual=True,
            )
            assert win.lbl_update_status.text() == f"已是最新版本 v{cur_ver}"

            win._on_update_checked(new_res, manual=True)
            assert win.lbl_update_status.text() == f"发现新版本 v{next_ver}"
            assert not win.update_banner.isHidden()

            win._on_update_checked(
                UpdateCheckResult(ok=False, current_version=cur_ver, error="timeout"),
                manual=True,
            )
            assert win.lbl_update_status.text() == "当前无法连接 GitHub，请稍后重试"

            # 5) 验证手动触发后台线程走 mock check_for_updates，绝不触发真实网络
            called = []
            monkeypatch.setattr(
                win_mod,
                "check_for_updates",
                lambda cur: (
                    called.append(cur),
                    UpdateCheckResult(ok=True, current_version=cur, latest_version=f"v{cur}", has_update=False, source="api"),
                )[1],
            )
            assert win.start_update_check(manual=True) is True
            # 等待极短后台 mock 线程回调信号并处理事件
            import time

            for _ in range(40):
                app.processEvents()
                if not win._update_checking:
                    break
                time.sleep(0.01)
            assert called == [cur_ver]
            assert win.lbl_update_status.text() == f"已是最新版本 v{cur_ver}"
        finally:
            win.close()
            app.processEvents()


def test_gui_in_app_update_dialog_offline(tmp_path):
    """离线验证软件内更新弹窗：源码模式提示、安装版校验下载交付与失败重试兜底。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    import svhp
    from svhp.gui.dialogs import UpdateDownloadDialog
    from svhp.updater import (
        DownloadedUpdate,
        ReleaseAsset,
        UpdateCheckResult,
        UpdateError,
        UpdateLaunchResult,
    )

    app = QApplication.instance() or QApplication([])
    cur_ver = svhp.__version__
    setup_url = "https://github.com/redcoolcol-prog/SilverRoutine/releases/download/v9.9.9/SilverRoutine-Setup-9.9.9.exe"
    res = UpdateCheckResult(
        ok=True,
        current_version=cur_ver,
        latest_version="v9.9.9",
        has_update=True,
        summary="新增软件内一键更新",
        body="## 更新内容\n- 支持软件内校验下载并覆盖安装",
        assets=(ReleaseAsset("SilverRoutine-Setup-9.9.9.exe", setup_url, "setup", size=1024),),
    )

    # 1) 源码模式：隐藏一键更新按钮并提示 git pull / Release
    dlg_src = UpdateDownloadDialog(res, install_mode="source", app_root=tmp_path)
    try:
        assert dlg_src.btn_action.isHidden()
        assert "源码运行模式" in dlg_src.lbl_status.text()
    finally:
        dlg_src.close()
        app.processEvents()

    # 2) 安装版成功链路（全 mock，零网络零子进程）
    quit_called: list[bool] = []
    fake_exe = tmp_path / "SilverRoutine-Setup-9.9.9.exe"
    fake_exe.write_bytes(b"ok")

    def fake_download(asset, dest_dir, *, expected_sha256, on_progress=None, **kw):
        if on_progress:
            on_progress(512, 1024, 1024.0)
            on_progress(1024, 1024, 1024.0)
        return DownloadedUpdate(asset=asset, file_path=fake_exe, sha256=expected_sha256, total_bytes=1024)

    def fake_launch(downloaded, *, mode, **kw):
        return UpdateLaunchResult(mode=mode, command=(str(downloaded.file_path), "/SILENT"))

    dlg_ok = UpdateDownloadDialog(
        res,
        install_mode="installer",
        app_root=tmp_path,
        data_dir=tmp_path / "data",
        on_ready_to_quit=lambda: quit_called.append(True),
        fetch_manifest_fn=lambda *_a, **_k: None,
        fetch_mirrors_fn=lambda *_a, **_k: (),
        fetch_sha256_fn=lambda _r, _a, **_k: "a" * 64,
        download_fn=fake_download,
        launch_fn=fake_launch,
    )
    try:
        assert not dlg_ok.btn_action.isHidden()
        assert dlg_ok.start_update() is True
        import time

        for _ in range(80):
            app.processEvents()
            if quit_called:
                break
            time.sleep(0.015)
        assert dlg_ok._handover_done is True
        assert dlg_ok.progress_bar.value() == 100
        assert quit_called == [True]
    finally:
        dlg_ok.close()
        app.processEvents()

    # 3) 校验失败时展示明确中文报错并切换为「重试更新」
    dlg_err = UpdateDownloadDialog(
        res,
        install_mode="installer",
        app_root=tmp_path,
        fetch_manifest_fn=lambda *_a, **_k: None,
        fetch_mirrors_fn=lambda *_a, **_k: (),
        fetch_sha256_fn=lambda _r, _a, **_k: (_ for _ in ()).throw(UpdateError("官方校验值获取失败")),
    )
    try:
        assert dlg_err.start_update() is True
        import time

        for _ in range(60):
            app.processEvents()
            if not dlg_err._running:
                break
            time.sleep(0.01)
        assert "官方校验值获取失败" in dlg_err.lbl_status.text()
        assert dlg_err.btn_action.text() == "重试更新"
        assert dlg_err.btn_action.isEnabled()
    finally:
        dlg_err.close()
        app.processEvents()

    # 4) 验证自定义加速镜像偏好持久化与 HTTPS 白名单过滤
    from svhp.gui.prefs import LauncherPrefs, load_launcher_prefs, save_launcher_prefs

    prefs_file = tmp_path / "mirror_prefs.json"
    save_launcher_prefs(
        LauncherPrefs(selected_steps=["stamina"], update_mirror_url="https://my-mirror.example.com/"),
        prefs_file,
    )
    assert load_launcher_prefs(["stamina"], prefs_file).update_mirror_url == "https://my-mirror.example.com/"
    save_launcher_prefs(
        LauncherPrefs(selected_steps=["stamina"], update_mirror_url="http://insecure.example.com/"),
        prefs_file,
    )
    assert load_launcher_prefs(["stamina"], prefs_file).update_mirror_url == ""


def test_format_elapsed_duration_and_notify_pref_roundtrip(tmp_path):
    from svhp.gui.window import LauncherPrefs, format_elapsed_duration, load_launcher_prefs, save_launcher_prefs

    assert format_elapsed_duration(0) == "0 秒"
    assert format_elapsed_duration(42.4) == "42 秒"
    assert format_elapsed_duration(120) == "2 分钟"
    assert format_elapsed_duration(192) == "3 分 12 秒"

    prefs_path = tmp_path / "prefs.json"
    # 旧配置不含 notify_on_finish 字段时，默认开启温和提醒
    prefs_path.write_text('{"selected_steps": ["stamina"]}', encoding="utf-8")
    loaded_legacy = load_launcher_prefs(["stamina", "estate"], prefs_path)
    assert loaded_legacy.notify_on_finish is True

    save_launcher_prefs(LauncherPrefs(selected_steps=["stamina"], notify_on_finish=False), prefs_path)
    loaded = load_launcher_prefs(["stamina", "estate"], prefs_path)
    assert loaded.notify_on_finish is False


def test_gui_copy_diagnostics_and_geometry_warning_offline(monkeypatch):
    """验证一键复制脱敏诊断摘要与非 16:9 窗口体检提示（纯离线 mock）。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication, QMessageBox

    import svhp.gui.window as win_mod
    from svhp.gui.window import LauncherWindow
    from svhp.window import WindowInfo

    app = QApplication.instance() or QApplication([])
    fake_ultrawide = WindowInfo(
        hwnd=2026,
        title="SilverPalace",
        class_name="UnrealWindow",
        pid=1234,
        exe_path=r"D:\SilverPalace\SilverPalaceClient.exe",
        rect=(0, 0, 2560, 1080),
        ext_bounds=None,
        client_origin=(0, 0),
        client_size=(2560, 1080),
        is_visible=True,
        is_minimized=False,
        is_foreground=True,
    )
    monkeypatch.setattr(win_mod, "find_game_windows", lambda include_minimized=True: [fake_ultrawide])
    monkeypatch.setattr(win_mod, "is_admin", lambda: True)

    with tempfile.TemporaryDirectory() as td:
        win = LauncherWindow(
            prefs_path=Path(td) / "prefs.json",
            progress_path=Path(td) / "progress.json",
            ledger_path=Path(td) / "ledger.jsonl",
        )
        try:
            assert "非 16:9" in win.tile_window.value
            assert "超宽屏" in win.tile_window.toolTip()

            # 启动前几何体检：用户取消 -> 阻断；一键调整成功 -> 放行；一键调整失败 -> 告警阻断
            prompt_calls: list[str] = []
            monkeypatch.setattr(
                win,
                "_prompt_window_geometry_choice",
                lambda _w, g: (prompt_calls.append(g.summary), "cancel")[1],
            )
            assert win._confirm_window_geometry_before_run() is False
            assert len(prompt_calls) == 1 and "21:9" in prompt_calls[0]

            monkeypatch.setattr(win, "_prompt_window_geometry_choice", lambda _w, _g: "resize")
            monkeypatch.setattr(win_mod, "resize_window_to_16_9", lambda hwnd: (True, f"已调整 hwnd={hwnd} 为 1920×1080"))
            assert win._confirm_window_geometry_before_run() is True

            warn_msgs: list[str] = []
            monkeypatch.setattr(win_mod, "resize_window_to_16_9", lambda _hwnd: (False, "无边框锁定模式"))
            monkeypatch.setattr(
                win_mod,
                "show_warning",
                lambda _p, title, text, *_a, **_kw: warn_msgs.append(f"{title}:{text}"),
            )
            assert win._confirm_window_geometry_before_run() is False
            assert len(warn_msgs) == 1 and "无边框锁定" in warn_msgs[0]

            # 一键复制脱敏诊断摘要（自动剔除 UID 与用户名路径）
            win._append_log(r"测试异常 UID:12345678 路径 C:\Users\Tester\secret.txt")
            summary = win.copy_diagnostic_summary()
            assert "SilverRoutine 脱敏诊断摘要" in summary
            assert "2560×1080" in summary
            assert "12345678" not in summary
            assert "Tester" not in summary
            cb = QGuiApplication.clipboard()
            if cb is not None:
                assert cb.text() == summary
        finally:
            win.close()
            app.processEvents()


def test_gui_new_categories_free_queue_stage_tier_and_legacy_prefs_compat(tmp_path):
    """验证 5 大分类联动选择、跨分类自由排班增删、选阶配置持久化，以及老版 launcher_prefs.json 无损兼容。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.gui import LauncherWindow

    app = QApplication.instance() or QApplication([])
    prefs_path = tmp_path / "launcher_prefs.json"

    # 1) 老用户旧配置（无 stage_tier、仅含旧日常筹备目标与队列）必须无损加载
    prefs_path.write_text(
        '{"selected_steps":["stamina","todo"],"stamina_target":"动机分析",'
        '"stamina_schedule_enabled":true,'
        '"stamina_queue":[{"target":"实战锻炼","rounds":1},{"target":"资金筹集","rounds":2}],'
        '"combat":{"mode":"simplified","main_slot":2}}',
        encoding="utf-8",
    )
    win = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        assert win.combo_stamina_cat.currentData() == "日常筹备"
        assert win.selected_stamina_target() == "动机分析"
        assert win.selected_combat_config().stage_tier == 0
        assert win.selected_combat_config().auto_night_time is True
        assert [(x.target, x.rounds) for x in win.selected_stamina_queue()] == [
            ("实战锻炼", 1),
            ("资金筹集", 2),
        ]

        # 2) 切换新分类单目标（行装整顿 -> 狼王的狩猎）、难度阶级（三阶）与自动调深夜开关
        win.set_stamina_target("狼王的狩猎")
        assert win.combo_stamina_cat.currentData() == "行装整顿"
        assert win.selected_stamina_target() == "狼王的狩猎"
        win.combo_stage_tier.setCurrentIndex(win.combo_stage_tier.findData(3))
        win.cb_auto_night_time.setChecked(False)
        assert win.selected_combat_config().stage_tier == 3
        assert win.selected_combat_config().auto_night_time is False

        # 3) 清空并自由编排跨分类多副本队列（行装整顿 + 重案回顾 + 潜质探索）
        win.clear_stamina_queue()
        assert win.selected_stamina_queue() == ()
        win.add_stamina_queue_item("狼王的狩猎", 2)
        win.add_stamina_queue_item("永恒与瞬息", 1)
        win.add_stamina_queue_item("腐化实验", 1)
        win.add_stamina_queue_item("狼王的狩猎", 1)  # 重复添加累加轮数 -> 3 轮
        assert [(x.target, x.rounds) for x in win.selected_stamina_queue()] == [
            ("狼王的狩猎", 3),
            ("永恒与瞬息", 1),
            ("腐化实验", 1),
        ]
        win.remove_stamina_queue_item("腐化实验")
        assert [(x.target, x.rounds) for x in win.selected_stamina_queue()] == [
            ("狼王的狩猎", 3),
            ("永恒与瞬息", 1),
        ]
        assert "（" not in win.step_cards["stamina"].desc
        assert "多本排班" in win.step_cards["stamina"].desc
    finally:
        win.close()
        app.processEvents()

    # 4) 重新启动窗口，验证跨分类单目标、跨分类队列与难度阶级全部持久化恢复
    win2 = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        assert win2.combo_stamina_cat.currentData() == "行装整顿"
        assert win2.selected_stamina_target() == "狼王的狩猎"
        assert win2.selected_combat_config().stage_tier == 3
        assert win2.selected_combat_config().auto_night_time is False
        assert [(x.target, x.rounds) for x in win2.selected_stamina_queue()] == [
            ("狼王的狩猎", 3),
            ("永恒与瞬息", 1),
        ]
    finally:
        win2.close()
        app.processEvents()


def test_gui_session_log_env_check_dialog_and_error_codes_offscreen(tmp_path):
    """离屏验证会话日志脱敏落盘、一键环境体检弹窗与错误码速查入口。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.diagnostics import EnvCheckItem
    from svhp.gui import LauncherWindow

    app = QApplication.instance() or QApplication([])
    logs_dir = tmp_path / "logs"
    win = LauncherWindow(
        prefs_path=tmp_path / "launcher_prefs.json",
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
        logs_dir=logs_dir,
    )
    try:
        assert hasattr(win, "btn_env_check")
        assert hasattr(win, "btn_open_data")
        assert hasattr(win, "btn_error_codes")

        # 写入含敏感信息的日志并验证脱敏落盘
        win._append_log(r"自检测试 UID:55667788 路径 C:\Users\SecretBob\file.txt")
        log_files = list(logs_dir.glob("session_*.log"))
        assert len(log_files) == 1
        logged = log_files[0].read_text(encoding="utf-8")
        assert "55667788" not in logged
        assert "SecretBob" not in logged

        # 打开一键环境体检弹窗（传入含 SR-1003 的合成体检项，验证提供「一键调整为 16:9」按钮）
        dlg = win.open_environment_check_dialog(
            items=[
                EnvCheckItem("运行权限", "ok", "已以管理员身份运行"),
                EnvCheckItem("游戏窗口", "warn", "1920×1200 · 非 16:9（16:10）", error_code="SR-1003", advice="请切回 16:9"),
            ]
        )
        assert dlg is not None and dlg.isVisible()
        from svhp.gui.widgets import GoldButton

        btn_texts = [b.text() for b in dlg.findChildren(GoldButton)]
        assert "一键调整为 16:9" in btn_texts
        dlg.close()

        # 验证单步自动重试开关默认开启且可关闭持久化
        assert win.cb_retry_failed_step.isChecked() is True
        win.cb_retry_failed_step.setChecked(False)
        reloaded = load_launcher_prefs([s.id for s in DAILY_STEPS], tmp_path / "launcher_prefs.json")
        assert reloaded.retry_failed_step is False
    finally:
        win.close()
        app.processEvents()


def test_pick_best_16_9_client_size_across_monitors():
    """验证 16:10 笔记本、21:9 带鱼屏、常见 1080p 与极小屏下的标准 16:9 客户区选档。"""
    from svhp.window import pick_best_16_9_client_size

    assert pick_best_16_9_client_size(2560, 1552) == (1920, 1080)  # 2560×1600 16:10 扣任务栏
    assert pick_best_16_9_client_size(3440, 1392) == (1920, 1080)  # 3440×1440 21:9 扣任务栏
    assert pick_best_16_9_client_size(1920, 1152) == (1600, 900)   # 1920×1200 16:10 扣任务栏和边框后选 1600×900
    assert pick_best_16_9_client_size(1920, 1032) == (1600, 900)   # 1080p 屏幕窗口化选 1600×900 防裁底
    assert pick_best_16_9_client_size(1366, 728) == (1280, 720) or pick_best_16_9_client_size(1366, 728)[0] <= 1350
    w, h = pick_best_16_9_client_size(1024, 600)
    assert abs((w / h) - (16 / 9)) <= 0.03 and w % 2 == 0 and h % 2 == 0


def test_post_run_action_tray_and_stamina_warn_prefs_and_flow(tmp_path, monkeypatch):
    """离屏验证省心收尾配置兼容、双向联动、倒计时弹窗防误触、精力溢出一次性预警与托盘常驻退出。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from datetime import datetime, timedelta

    from PySide6.QtWidgets import QApplication

    import svhp.gui.window as win_mod
    from svhp.gui.power import PostActionCountdownDialog
    from svhp.gui.prefs import (
        LauncherPrefs,
        load_launcher_prefs,
        normalize_stamina_warn_threshold,
        save_launcher_prefs,
    )
    from svhp.gui.window import LauncherWindow
    from svhp.ledger import StaminaRecoveryStatus

    assert normalize_stamina_warn_threshold(0) == 0
    assert normalize_stamina_warn_threshold(-10) == 0
    assert normalize_stamina_warn_threshold(50) == 120
    assert normalize_stamina_warn_threshold(300) == 240
    assert normalize_stamina_warn_threshold(210) == 210

    # 1) 旧版配置无损迁移：仅 close_game_after=True -> 自动识别为 post_run_action='close_game'
    prefs_path = tmp_path / "launcher_prefs.json"
    prefs_path.write_text('{"selected_steps":["stamina"],"close_game_after":true}', encoding="utf-8")
    valid = [s.id for s in DAILY_STEPS]
    migrated = load_launcher_prefs(valid, prefs_path)
    assert migrated.post_run_action == "close_game"
    assert migrated.close_game_after is True
    assert migrated.minimize_to_tray is False
    assert migrated.stamina_warn_threshold == 210

    # 保存新字段并完整还原
    save_launcher_prefs(
        LauncherPrefs(
            selected_steps=valid,
            post_run_action="sleep_pc",
            minimize_to_tray=True,
            stamina_warn_threshold=220,
        ),
        prefs_path,
    )
    loaded = load_launcher_prefs(valid, prefs_path)
    assert loaded.post_run_action == "sleep_pc"
    assert loaded.close_game_after is True
    assert loaded.minimize_to_tray is True
    assert loaded.stamina_warn_threshold == 220

    app = QApplication.instance() or QApplication([])

    # 2) 防误触倒计时弹窗：默认突出取消按钮，倒计时归零自动 Accepted
    cd_dlg = PostActionCountdownDialog("sleep_pc", countdown_s=2)
    try:
        assert "2 秒" in cd_dlg.lbl_countdown.text()
        assert "休眠电脑" in cd_dlg.lbl_countdown.text()
        assert cd_dlg.btn_cancel.primary is True
        cd_dlg._on_tick()
        assert cd_dlg.remaining_seconds == 1
        cd_dlg._on_tick()
        assert cd_dlg.result() == cd_dlg.DialogCode.Accepted
    finally:
        cd_dlg.close()

    # 3) 主窗口联动、精力溢出一次性提醒、省心收尾防误触与托盘最小化/彻底退出
    win = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        assert win.selected_post_run_action() == "sleep_pc"
        assert win.cb_close_after.isChecked() is True
        assert win.cb_minimize_to_tray.isChecked() is True
        assert win.selected_stamina_warn_threshold() == 220

        # 双向联动：取消 cb_close_after -> 下拉归 none；下拉选熄屏 -> cb_close_after 自动勾选
        win.cb_close_after.setChecked(False)
        assert win.selected_post_run_action() == "none"
        win.combo_post_action.setCurrentIndex(win.combo_post_action.findData("turn_off_display"))
        assert win.cb_close_after.isChecked() is True
        assert win.selected_post_run_action() == "turn_off_display"

        # 精力溢出前提醒：首次达阈值提醒一次，重复调用同条记录自动去重不骚扰
        notified: list[tuple[str, str]] = []
        monkeypatch.setattr(
            win,
            "notify_desktop",
            lambda title, body, **_kw: (notified.append((title, body)), True)[1],
        )
        now = datetime(2026, 12, 27, 20, 0, 0)
        rec_near = StaminaRecoveryStatus(
            has_record=True,
            recorded_at=now - timedelta(hours=22),
            recorded_remaining=5,
            cap=240,
            estimated_now=225,
            seconds_to_full=5400,
            full_at=now + timedelta(seconds=5400),
            is_full=False,
        )
        assert win._check_stamina_overflow_warning(rec_near, now=now) is True
        assert win._check_stamina_overflow_warning(rec_near, now=now) is False
        assert len(notified) == 1 and "225/240" in notified[0][1]

        # 省心收尾：任务失败绝不触发；用户取消倒计时绝不执行；确认后仅调对应电源钩子
        power_calls: list[str] = []
        monkeypatch.setattr(win_mod, "turn_off_display", lambda: (power_calls.append("display"), True)[1])
        monkeypatch.setattr(win_mod, "suspend_computer", lambda: (power_calls.append("sleep"), True)[1])

        win._active_post_action = "turn_off_display"
        win._on_finished(False, "[SR-4002] 测试失败")
        assert power_calls == []

        monkeypatch.setattr(win, "_confirm_post_run_action", lambda _act, _sec: False)
        assert win._execute_post_run_action("turn_off_display") is False
        assert power_calls == []

        monkeypatch.setattr(win, "_confirm_post_run_action", lambda _act, _sec: True)
        assert win._execute_post_run_action("turn_off_display") is True
        assert win._execute_post_run_action("sleep_pc") is True
        assert power_calls == ["display", "sleep"]

        # 托盘最小化拦截与彻底退出
        class _FakeTray:
            def __init__(self) -> None:
                self.visible = True
                self.messages: list[tuple[str, str]] = []

            def isVisible(self) -> bool:
                return self.visible

            def showMessage(self, title: str, msg: str, *_a) -> None:
                self.messages.append((title, msg))

            def hide(self) -> None:
                self.visible = False

            def setToolTip(self, _txt: str) -> None:
                pass

        fake_tray = _FakeTray()
        win._tray = fake_tray  # type: ignore[assignment]
        win.show()
        win.close()  # 开启 minimize_to_tray 时仅隐藏到托盘，不销毁
        assert not win.isVisible()
        assert fake_tray.visible is True
        win.quit_application()  # 彻底退出必须放行并隐藏托盘
        assert fake_tray.visible is False
    finally:
        win.quit_application()
        app.processEvents()


def test_gui_perf_caches_backdrop_stepcard_and_launcher_probe(tmp_path, monkeypatch):
    """验证性能关键点：Backdrop 离屏缓存命中、StepCard 动画暂停、refresh_status 启动器探测节流。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication

    import svhp.gui.theme as T
    import svhp.gui.window as win_mod
    from svhp.gui.widgets import Backdrop, StepCard
    from svhp.gui.window import LauncherWindow

    app = QApplication.instance() or QApplication([])

    # 1) Backdrop 按 (尺寸, dpr, liquid_glass) 命中离屏缓存，仅首帧和模式切换时执行矢量重绘
    bd = Backdrop()
    bd.resize(400, 300)
    direct_draws = 0
    orig_direct = bd._render_scene_direct

    def counting_direct(p, rect):
        nonlocal direct_draws
        direct_draws += 1
        orig_direct(p, rect)

    monkeypatch.setattr(bd, "_render_scene_direct", counting_direct)
    canvas = QImage(400, 300, QImage.Format.Format_ARGB32)
    old_glass = T.is_liquid_glass()
    try:
        T.set_liquid_glass(False)
        for _ in range(3):
            p = QPainter(canvas)
            bd.paint_scene(p, bd.rect())
            p.end()
        assert direct_draws == 1

        T.set_liquid_glass(True)
        p = QPainter(canvas)
        bd.paint_scene(p, bd.rect())
        p.end()
        assert direct_draws == 2
    finally:
        T.set_liquid_glass(old_glass)
        bd.close()

    # 2) StepCard 动画可随窗口隐藏暂停、恢复可见续播
    card = StepCard(1, "清体力", "测试")
    try:
        card.set_state("running")
        assert card._timer.isActive()
        card.set_animation_paused(True)
        assert not card._timer.isActive()
        card.set_animation_paused(False)
        assert card._timer.isActive()
    finally:
        card.set_state("idle")
        card.close()

    # 3) LauncherWindow.refresh_status 未配置启动器路径时 60 秒内复用探测结果，绝不每 2 秒重扫注册表
    probe_calls = 0

    def counting_resolve(configured=None):
        nonlocal probe_calls
        probe_calls += 1
        return None

    monkeypatch.setattr(win_mod, "resolve_launcher_path", counting_resolve)
    monkeypatch.setattr(win_mod, "find_game_windows", lambda include_minimized=True: [])
    win = LauncherWindow(
        prefs_path=tmp_path / "prefs.json",
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        win.show()
        assert probe_calls == 1
        win.refresh_status()
        win.refresh_status()
        assert probe_calls == 1
        win.refresh_status(force_probe=True)
        assert probe_calls == 2
    finally:
        win.close()
        app.processEvents()


def test_no_wheel_guard_prevents_accidental_combo_and_spin_changes():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication, QComboBox, QScrollArea, QSpinBox, QVBoxLayout, QWidget
    from svhp.gui.widgets import install_no_wheel_guard

    app = QApplication.instance() or QApplication([])
    filt = install_no_wheel_guard(app)
    assert filt is not None
    assert install_no_wheel_guard(app) is filt

    scroll = QScrollArea()
    scroll.resize(300, 120)
    content = QWidget()
    lay = QVBoxLayout(content)
    cmb = QComboBox()
    cmb.addItems(["a", "b", "c"])
    cmb.setCurrentIndex(1)
    cmb_edit = QComboBox()
    cmb_edit.setEditable(True)
    cmb_edit.addItems(["m1", "m2", "m3"])
    cmb_edit.setCurrentIndex(1)
    spn = QSpinBox()
    spn.setRange(1, 100)
    spn.setValue(10)
    lay.addWidget(cmb)
    lay.addWidget(cmb_edit)
    lay.addWidget(spn)
    spacer = QWidget()
    spacer.setMinimumHeight(600)
    lay.addWidget(spacer)
    scroll.setWidget(content)
    scroll.setWidgetResizable(True)
    scroll.show()
    app.processEvents()

    def _wheel(target: QWidget) -> None:
        gpos = QPointF(target.mapToGlobal(QPoint(5, 5)))
        ev = QWheelEvent(
            QPointF(5, 5),
            gpos,
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
            Qt.MouseEventSource.MouseEventNotSynthesized,
        )
        QApplication.sendEvent(target, ev)
        app.processEvents()

    try:
        sb = scroll.verticalScrollBar()
        sb.setValue(0)
        _wheel(cmb)
        assert cmb.currentIndex() == 1
        assert sb.value() > 0

        sb.setValue(0)
        _wheel(cmb_edit.lineEdit())
        assert cmb_edit.currentIndex() == 1
        assert sb.value() > 0

        sb.setValue(0)
        _wheel(spn)
        assert spn.value() == 10
        assert sb.value() > 0

        sb.setValue(0)
        _wheel(spn.lineEdit())
        assert spn.value() == 10
        assert sb.value() > 0
    finally:
        scroll.close()


def test_gui_automas_sentinels_latest_log_and_close_game_on_error(tmp_path, monkeypatch):
    """验证 AUTO-MAS 适配：latest.log 镜像、哨兵关键字、异常关游戏（不波及 F8 急停与电源动作）及退出安全落盘。"""
    import re

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    import svhp.gui.window as win_mod
    from svhp.gui.window import LauncherWindow
    from svhp.scheduler import EXIT_BAD_ARGS, EXIT_ERROR, EXIT_OK, EXIT_USER_STOP, LaunchOptions
    from svhp.window import WindowInfo

    app = QApplication.instance() or QApplication([])
    logs_dir = tmp_path / "logs"
    fake_win = WindowInfo(
        hwnd=2048,
        title="SilverPalace",
        class_name="UnrealWindow",
        pid=9527,
        exe_path=r"D:\Game\SilverPalaceClient-Win64-Shipping.exe",
        rect=(0, 0, 1920, 1080),
        ext_bounds=None,
        client_origin=(0, 0),
        client_size=(1920, 1080),
        is_visible=True,
        is_minimized=False,
        is_foreground=True,
    )
    closed_windows: list[tuple[int, int]] = []
    power_calls: list[str] = []
    monkeypatch.setattr(win_mod, "find_game_windows", lambda include_minimized=True: [fake_win])
    monkeypatch.setattr(
        win_mod,
        "close_window_gracefully",
        lambda hwnd, pid=None: (closed_windows.append((int(hwnd), int(pid or 0))), True)[1],
    )
    monkeypatch.setattr(win_mod, "turn_off_display", lambda: (power_calls.append("display"), True)[1])
    monkeypatch.setattr(win_mod, "suspend_computer", lambda: (power_calls.append("sleep"), True)[1])

    win = LauncherWindow(
        prefs_path=tmp_path / "prefs.json",
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
        logs_dir=logs_dir,
    )
    try:
        latest_log = logs_dir / "latest.log"
        assert latest_log.is_file()

        # 1. 正常完成：写入 [SVHP:SUCCESS]
        win._cli_run_active = True
        win._cli_exit_after = False
        win._cli_close_game_on_error = True
        win._on_finished(True, "全部完成")
        assert win.exit_code == EXIT_OK
        assert closed_windows == []
        txt_ok = latest_log.read_text(encoding="utf-8")
        assert "[SVHP:SUCCESS]" in txt_ok and "行程完成" in txt_ok

        # 2. 普通运行异常 + --close-game-on-error：
        #    严格顺序：先完成异常战报推送 -> 再关闭游戏窗口 -> 最后写入 [SVHP:ERROR] 终结哨兵（杜绝 AUTO-MAS 提前抢跑）
        sentinel_seen_during_close: list[bool] = []
        orig_close_fn = win_mod.close_window_gracefully

        def _order_check_close(hwnd, pid=None):
            # 在关游戏执行瞬间，本次异常的 [SVHP:ERROR] 哨兵尚未写入 latest.log
            sentinel_seen_during_close.append("[SVHP:ERROR]" in latest_log.read_text(encoding="utf-8"))
            return orig_close_fn(hwnd, pid=pid)

        monkeypatch.setattr(win_mod, "close_window_gracefully", _order_check_close)
        win._active_post_action = "sleep_pc"
        win._cli_run_active = True
        win._cli_exit_after = False
        win._cli_close_game_on_error = True
        win._on_finished(False, "[SR-4002] 历练等待超时")
        assert win.exit_code == EXIT_ERROR
        assert closed_windows == [(2048, 9527)]
        assert sentinel_seen_during_close == [False]
        assert power_calls == []
        txt_err = latest_log.read_text(encoding="utf-8")
        assert "[SVHP:ERROR]" in txt_err and "已停止" in txt_err
        assert "--close-game-on-error" in txt_err
        assert txt_err.index("--close-game-on-error") < txt_err.index("[SVHP:ERROR]")

        # 3. F8 手动急停（SR-9001）：写入 [SVHP:STOPPED] 且绝不关闭游戏窗口
        closed_windows.clear()
        win._cli_run_active = True
        win._cli_exit_after = False
        win._cli_close_game_on_error = True
        win._on_finished(False, "[SR-9001] 检测到急停热键（F8）")
        assert win.exit_code == EXIT_USER_STOP
        assert closed_windows == []
        txt_stop = latest_log.read_text(encoding="utf-8")
        assert "[SVHP:STOPPED]" in txt_stop

        # 4. 预检失败与 start_cli_auto_run 未预期异常兜底：写入 [SVHP:ERROR] 并设置对应退出码
        win._cli_run_active = True
        win._cli_exit_after = False
        win._finish_cli_preflight_error("找不到方案", code=EXIT_BAD_ARGS)
        assert win.exit_code == EXIT_BAD_ARGS
        txt_pre = latest_log.read_text(encoding="utf-8")
        assert "[SVHP:ERROR] 命令行自动启动中止：找不到方案" in txt_pre

        monkeypatch.setattr(win, "start_run", lambda **_kw: (_ for _ in ()).throw(RuntimeError("模拟预检崩坏")))
        assert win.start_cli_auto_run(LaunchOptions(run_mode="daily", delay_s=0, exit_after=False)) is False
        assert win.exit_code == EXIT_ERROR
        assert "模拟预检崩坏" in latest_log.read_text(encoding="utf-8")

        # 5. schedule_cli_auto_run 正确记录 close_game_on_error，并在 delay_s=0 时立即落盘首行启动日志
        win.schedule_cli_auto_run(LaunchOptions(run_mode="daily", delay_s=30, close_game_on_error=True))
        assert win._cli_close_game_on_error is True
        win.request_stop()
        assert win._cli_close_game_on_error is False
        assert win.exit_code == EXIT_USER_STOP

        # 6. latest.log 每一非空行都严格符合 YYYY-MM-DD HH:MM:SS 规范
        all_lines = [ln for ln in latest_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert all_lines
        assert all(re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ", ln) for ln in all_lines)
    finally:
        win.quit_application()
        assert win._session_log._fh is None
        assert win._session_log._latest_fh is None
        app.processEvents()


def test_v1034_themes_hot_switch_and_light_theme_contrast(tmp_path):
    """验证 v1.0.34 三套主题（雾都鎏金/天青曜墨/月白素笺）Token 化、图标隔离、零重启热切换与持久化。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication

    from svhp.gui import LauncherWindow, theme as T
    from svhp.gui.prefs import log_to_html
    from svhp.gui.widgets import Backdrop, paint_liquid_glass, paint_ornate_frame, paint_silver_frame

    app = QApplication.instance() or QApplication([])
    prefs_path = tmp_path / "prefs.json"

    # 1) 图标缓存按 theme_id 隔离，三套主题目录独立且文件存在
    icon_dirs = set()
    for tid in T.THEME_ORDER:
        urls = T._theme_icon_urls(tid)
        assert urls["check"] and Path(urls["check"]).is_file()
        assert tid in urls["check"]
        icon_dirs.add(Path(urls["check"]).parent)
    assert len(icon_dirs) == 3

    # 2) 三套主题 QPainter 几何分流绘制（ornate / chamfer / minimal + 液态玻璃 + Backdrop 缓存）均无异常
    bd = Backdrop()
    bd.resize(360, 240)
    canvas = QImage(360, 240, QImage.Format.Format_ARGB32)
    old_tid = T.current_theme_id()
    old_glass = T.is_liquid_glass()
    try:
        for tid in T.THEME_ORDER:
            spec = T.set_theme(tid)
            assert T.IVORY == spec.ivory and T.GOLD == spec.gold
            assert spec.log_section in log_to_html("12:00:00 === 分节标题 ===")
            for glass in (False, True):
                T.set_liquid_glass(glass)
                qss = T.stylesheet(liquid_glass=glass, theme_id=tid)
                assert spec.ivory in qss
                p = QPainter(canvas)
                bd.paint_scene(p, bd.rect())
                paint_ornate_frame(p, QRectF(8, 8, 120, 80), T.qc(T.GOLD), notch=True)
                paint_silver_frame(p, QRectF(140, 8, 120, 80), highlight=True)
                paint_liquid_glass(p, QRectF(8, 100, 180, 90), highlight=True)
                p.end()
    finally:
        T.set_theme(old_tid)
        T.set_liquid_glass(old_glass)
        bd.close()

    # 3) 主窗口零重启热切换主题并持久化恢复
    win = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        assert win.selected_theme_id() == "victorian_gold"
        assert set(win.theme_cards.keys()) == {"victorian_gold", "celadon_ink", "moonlight_porcelain"}

        win.apply_theme("celadon_ink")
        assert win.selected_theme_id() == "celadon_ink"
        assert T.current_theme().frame_style == "chamfer"
        assert win.theme_cards["celadon_ink"].isChecked() is True
        assert T.THEMES["celadon_ink"].gold in win.styleSheet()

        win.apply_theme("moonlight_porcelain")
        assert win.selected_theme_id() == "moonlight_porcelain"
        assert T.is_light_theme() is True
        assert T.current_theme().frame_style == "minimal"
        assert win.theme_cards["moonlight_porcelain"].isChecked() is True
        assert T.THEMES["moonlight_porcelain"].ivory in win.styleSheet()
    finally:
        win.close()
        app.processEvents()

    # 重启恢复上次所选主题
    win2 = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        assert win2.selected_theme_id() == "moonlight_porcelain"
        assert T.current_theme_id() == "moonlight_porcelain"
    finally:
        win2.apply_theme("victorian_gold", save=False)
        win2.close()
        app.processEvents()


def test_v1034_window_sizing_sidebar_drawer_settings_tabs_and_diag_bundle(tmp_path):
    """验证屏幕自适应尺寸记忆、侧边栏折叠、抽屉滑出、设置 5 分组标签、动效风格与 GUI 诊断包导出。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import zipfile

    from PySide6.QtWidgets import QApplication

    from svhp.gui.window import (
        SIDEBAR_COLLAPSED_W,
        SIDEBAR_EXPANDED_W,
        LauncherWindow,
        compute_initial_window_size,
    )
    from svhp.gui.widgets import AnimatedStackedWidget, global_transition_style

    # 1) 自适应窗口初始尺寸与防越界夹紧
    assert compute_initial_window_size(1920, 1040) == (1360, 900)  # 宽屏 (>=1600) 默认 1360×900
    assert compute_initial_window_size(1440, 900) == (1260, 828)   # 常规屏 1260×840 按 92% 夹紧高度
    assert compute_initial_window_size(1280, 760) == (1178, 720)   # 小屏夹紧在 92% 且保底 720
    assert compute_initial_window_size(1366, 768, saved_w=2400, saved_h=1400) == (1311, 737)  # 换小屏自动防越界

    app = QApplication.instance() or QApplication([])
    prefs_path = tmp_path / "prefs.json"
    win = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
        logs_dir=tmp_path / "logs",
    )
    try:
        # 2) 设置 5 分组顶部分栏标签（且不引入 settings_stack 保持兼容）
        assert not hasattr(win, "settings_stack")
        assert win.settings_tab_bar.count() == 5
        assert isinstance(win.settings_tabs_stack, AnimatedStackedWidget)
        assert win.settings_tabs_stack.count() == 5
        win.settings_tab_bar.setCurrentIndex(1)
        assert win.settings_tabs_stack.currentIndex() == 1
        win.settings_tab_bar.setCurrentIndex(4)
        assert win.settings_tabs_stack.currentIndex() == 4

        # 3) 切页动效风格切换与持久化
        assert win.selected_transition_style() == "parallax"
        win.combo_transition_style.setCurrentIndex(win.combo_transition_style.findData("sweep"))
        assert win.selected_transition_style() == "sweep"
        assert global_transition_style() == "sweep"
        win.combo_transition_style.setCurrentIndex(win.combo_transition_style.findData("none"))
        assert global_transition_style() == "none"

        # 4) 侧边栏折叠 212px <-> 68px 并记忆
        assert win._sidebar.width() == SIDEBAR_EXPANDED_W
        win.toggle_sidebar()
        assert win._sidebar_collapsed is True
        assert win._sidebar.width() == SIDEBAR_COLLAPSED_W
        assert all(btn.is_collapsed for btn in win._nav_buttons)

        # 5) 右侧配置抽屉（历练排班 & 每日送礼）
        assert not win.config_drawer.is_open
        win.open_stamina_drawer()
        assert win.config_drawer.active_key == "stamina"
        assert win.config_drawer.is_open
        assert not win.config_drawer.isHidden()
        win.open_gift_drawer()
        assert win.config_drawer.active_key == "gift"
        assert win.config_drawer.is_open
        win.config_drawer.close_drawer()
        assert not win.config_drawer.is_open
        assert win.config_drawer.isHidden()

        # 6) GUI 一键导出脱敏诊断包入口
        assert hasattr(win, "btn_export_diag_bundle")
        assert hasattr(win, "btn_resume_export_diag")
        out_zip = tmp_path / "diag_out.zip"
        exported = win.export_diagnostic_bundle_ui(output_path=out_zip, prompt_open=False)
        assert exported == out_zip and out_zip.is_file()
        with zipfile.ZipFile(out_zip, "r") as zf:
            assert "env_check.txt" in zf.namelist()
    finally:
        win.close()
        app.processEvents()

    # 重启验证侧边栏折叠状态与动效风格均持久化恢复
    win2 = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        assert win2._sidebar_collapsed is True
        assert win2._sidebar.width() == SIDEBAR_COLLAPSED_W
        assert win2.selected_transition_style() == "none"
    finally:
        # 还原默认全局状态避免污染后续用例
        win2.combo_transition_style.setCurrentIndex(win2.combo_transition_style.findData("parallax"))
        win2.close()
        app.processEvents()


def test_v1034_stage3_perf_presets_custom_override_and_hardware_hint(tmp_path):
    """验证 Stage 3 三档性能预设、高级微调切 custom、旧配置兼容、雷达 ultra_power 档与硬件感知建议。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.config import RADAR_FPS_TIERS
    from svhp.gui.prefs import (
        PERF_PRESETS,
        detect_low_spec_hardware,
        load_launcher_prefs,
        normalize_perf_config,
    )
    from svhp.gui.widgets import global_transition_style
    from svhp.gui.window import LauncherWindow
    from svhp.tasks.daily import DAILY_STEPS

    assert "ultra_power" in RADAR_FPS_TIERS
    assert RADAR_FPS_TIERS["ultra_power"][1] == 0.125

    # 硬件感知只读判断（≤4 核或 ≤8GB 内存给出温和提示，高配不提示）
    low1, msg1 = detect_low_spec_hardware(cpu_count=4, total_ram_gb=16.0)
    assert low1 is True and "4 线程" in msg1
    low2, msg2 = detect_low_spec_hardware(cpu_count=12, total_ram_gb=8.0)
    assert low2 is True and "8 GB" in msg2
    low3, msg3 = detect_low_spec_hardware(cpu_count=16, total_ram_gb=32.0)
    assert low3 is False and msg3 == ""

    # 旧版 launcher_prefs.json 无 perf 字段时默认 balanced，100% 向下兼容
    prefs_path = tmp_path / "prefs.json"
    prefs_path.write_text('{"selected_steps":["stamina"]}', encoding="utf-8")
    legacy = load_launcher_prefs([s.id for s in DAILY_STEPS], prefs_path)
    assert legacy.perf == PERF_PRESETS["balanced"]
    assert normalize_perf_config(None).profile == "balanced"

    app = QApplication.instance() or QApplication([])
    win = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        # 切换至低配极速档：动效瞬切、关闭液态玻璃、悬浮窗 400ms 节流、远程看板省流、OCR 空闲卸载 5 分钟
        cfg_low = win.apply_perf_profile("low_spec")
        assert cfg_low.profile == "low_spec"
        assert global_transition_style() == "none"
        assert win._log_overlay.throttle_ms == 400
        assert win._remote_view_server.low_bandwidth is True
        assert cfg_low.below_normal_priority is True
        assert cfg_low.ocr_threads == 1
        assert cfg_low.poll_interval_scale == 1.7
        assert cfg_low.idle_unload_ocr_min == 5
        assert cfg_low.radar_fps_tier == "ultra_power"

        # 展开高级微调并改一项 -> 自动切为 custom 并持久化
        assert win.perf_adv_panel.isHidden()
        win._toggle_perf_adv()
        assert not win.perf_adv_panel.isHidden()
        win.spin_perf_idle_unload.setValue(10)
        assert win.selected_perf_config().profile == "custom"
        assert win.selected_perf_config().idle_unload_ocr_min == 10
    finally:
        win.close()
        app.processEvents()

    # 重启恢复自定义性能配置
    win2 = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        assert win2.selected_perf_config().profile == "custom"
        assert win2.selected_perf_config().idle_unload_ocr_min == 10
        assert win2._remote_view_server.low_bandwidth is True
        assert win2._log_overlay.throttle_ms == 400
    finally:
        win2.apply_perf_profile("balanced", save=False)
        win2.close()
        app.processEvents()


def test_v1034_stage4_weekly_bar_automas_path_check_and_panel_theme_polish(tmp_path):
    """验证 Stage 4 今日行程周常状态条、AUTO-MAS 路径自检与 latest.log 复制，以及雷达面板热切收边。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from svhp.gui.schedule_dialog import ScheduleTaskDialog, check_automas_app_root_path
    from svhp.gui.window import LauncherWindow
    from svhp.progress import load_weekly_progress

    # 1) AUTO-MAS 路径轻量自检
    ok_clean, msg_clean = check_automas_app_root_path(Path("D:/SilverRoutine"))
    assert ok_clean is True and msg_clean == ""
    ok_cn, msg_cn = check_automas_app_root_path(tmp_path / "中文目录" / "Silver Routine")
    assert ok_cn is False and "中文" in msg_cn and "空格" in msg_cn

    app = QApplication.instance() or QApplication([])

    # 2) ScheduleTaskDialog 展示路径自检告警并提供 latest.log 绝对路径一键复制
    bad_root = tmp_path / "中文 路径"
    bad_root.mkdir()
    dlg = ScheduleTaskDialog(
        schedules_path=tmp_path / "schedules.json",
        app_root=bad_root,
        schtasks_runner=lambda _cmd: (0, "", ""),
    )
    try:
        assert not dlg.lbl_automas_path_warn.isHidden()
        assert hasattr(dlg, "btn_copy_latest_log")
        copied_log = dlg._copy_latest_log_path()
        assert copied_log.endswith("latest.log")
        cb = QGuiApplication.clipboard()
        if cb is not None:
            assert cb.text() == copied_log
    finally:
        dlg.close()
        app.processEvents()

    # 3) 今日行程本周周常状态条勾选/持久化/重置 + 编排面板导入导出 + 雷达面板主题热切收边
    prefs_path = tmp_path / "prefs.json"
    win = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        assert hasattr(win, "weekly_progress_bar")
        assert set(win.weekly_task_checks.keys()) == {"hilbert_weekly", "battle_pass_weekly", "coffee_weekly"}
        win.weekly_task_checks["hilbert_weekly"].setChecked(True)
        wk_prog = load_weekly_progress(win._weekly_progress_path, reset_hour=win.selected_daily_reset_hour())
        assert wk_prog.is_done("hilbert_weekly") is True
        win.reset_weekly_progress_ui()
        assert win.weekly_task_checks["hilbert_weekly"].isChecked() is False

        # Pipeline 面板抄作业导出与导入（同名自动加后缀，不覆写原方案）
        before_cnt = len(win.pipeline_panel.store.profiles)
        exported = win.pipeline_panel.export_active_profile_to_clipboard(show_dialog=False)
        imported_prof = win.pipeline_panel.import_profile_from_text(exported)
        assert len(win.pipeline_panel.store.profiles) == before_cnt + 1
        assert "(导入)" in imported_prof.name

        # 主题热切至月白素笺，校验雷达热键按钮已无硬编码深色 rgba(16, 22, 43, 225)
        win.apply_theme("moonlight_porcelain")
        from PySide6.QtGui import QPalette

        # 校验 Fusion 风格与 QApplication / QComboBox 弹出层调色板已切换为浅底深字，防止 Win11 暗黑黑底黑字
        assert app.style().objectName().lower() == "fusion"
        pal_light = app.palette()
        assert pal_light.color(QPalette.ColorRole.Base).lightness() > 200
        assert pal_light.color(QPalette.ColorRole.Window).lightness() > 200
        assert pal_light.color(QPalette.ColorRole.Text).lightness() < 80
        qss_light = win.styleSheet()
        assert "QComboBoxPrivateContainer" in qss_light
        assert "QComboBox QAbstractItemView::item" in qss_light
        combo_view = win.combo_queue_cat.view()
        assert combo_view is not None
        assert combo_view.palette().color(QPalette.ColorRole.Base).lightness() > 200
        assert "#FFFFFF" in combo_view.styleSheet()

        # 校验任务编排面板热切浅色后不再残留硬编码深蓝黑背景
        for pbtn in win.pipeline_panel._profile_btns.values():
            assert "rgba(14, 21, 42" not in pbtn.styleSheet()
        assert win.pipeline_panel._catalog_btns
        for lbtn in win.pipeline_panel._catalog_btns.values():
            assert "rgba(14, 21, 42" not in lbtn.styleSheet()

        # 校验重要更新推荐（min_recommended_version > 当前版）：无视 ignored_update_version 且隐藏「忽略此版」按钮
        from svhp.updater import UpdateCheckResult

        win._ignored_update_version = "9.9.9"
        win._on_update_checked(
            UpdateCheckResult(
                ok=True,
                current_version="1.0.34",
                latest_version="v9.9.9",
                has_update=True,
                min_recommended_version="2.0.0",
            ),
            manual=False,
        )
        assert not win.update_banner.isHidden()
        assert win.btn_update_ignore.isHidden()
        assert "重要更新推荐" in win.lbl_update_banner.text()

        radar_panel = win._activities_page.get_panel("map_radar")
        assert radar_panel is not None
        assert radar_panel.hotkey_buttons
        for btn in radar_panel.hotkey_buttons.values():
            assert "rgba(16, 22, 43" not in btn.styleSheet()
    finally:
        win.apply_theme("victorian_gold", save=False)
        pal_dark = app.palette()
        assert pal_dark.color(QPalette.ColorRole.Base).lightness() < 60
        win.close()
        app.processEvents()


def test_low_spec_profile_auto_disables_high_performance_mode(tmp_path):
    """验证性能中心联动：切换至低配极速档位时自动关闭高性能并行 OCR 模式并释放并行池。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.config import is_high_performance_mode, set_performance_mode
    from svhp.gui.window import LauncherWindow

    app = QApplication.instance() or QApplication([])
    prev = is_high_performance_mode()
    win = LauncherWindow(
        prefs_path=tmp_path / "prefs.json",
        progress_path=tmp_path / "progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
        logs_dir=tmp_path / "logs",
    )
    try:
        win.cb_high_performance.setChecked(True)
        assert is_high_performance_mode() is True
        win.apply_perf_profile("low_spec")
        assert win.cb_high_performance.isChecked() is False
        assert is_high_performance_mode() is False
    finally:
        set_performance_mode(prev)
        win.close()
        app.processEvents()
