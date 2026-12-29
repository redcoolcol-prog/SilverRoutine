"""v1.0.3 候选新功能全量离线单元测试（纯离线，严禁真实键鼠与真实外网请求）。"""

from __future__ import annotations

import json
import os
import zipfile
from datetime import datetime
from pathlib import Path

from svhp.activities import ActivityHost
from svhp.activities.map_radar import (
    MapRadarPanel,
    MapRadarPrefs,
    load_map_radar_prefs,
    save_map_radar_prefs,
)
from svhp.backup import (
    BACKUP_META_NAME,
    export_data_backup,
    inspect_data_backup,
    restore_data_backup,
)
from svhp.copilot.hotkeys import HOTKEY_DEFAULTS, HotkeyBinding, HotkeyMap
from svhp.copilot.map_radar import (
    ExternalMapMeta,
    IndoorEntry,
    IndoorFloor,
    IndoorScene,
    MapMarker,
    RadarPose,
)
from svhp.copilot.radar_overlay import compute_dock_geometry
from svhp.gui.prefs import LauncherPrefs, load_launcher_prefs, save_launcher_prefs
from svhp.ledger import (
    LedgerEntry,
    append_ledger_entry,
    build_7day_series,
)
from svhp.tasks.stamina_data import (
    BUILTIN_STAMINA_TARGETS,
    StaminaPlanItem,
    StaminaPreset,
    apply_stamina_target_overrides,
    get_stamina_targets,
    list_stamina_categories,
    normalize_stamina_presets,
    reset_stamina_targets_to_builtin,
    resolve_stamina_target,
)


# ---------- 1. 外部副本表热覆盖 + 多套命名排班预设 ----------
def test_stamina_targets_external_hot_override_and_reset(tmp_path: Path):
    override_file = tmp_path / "stamina_targets.json"
    override_file.write_text(
        json.dumps(
            {
                "targets": [
                    {
                        "name": "实战锻炼",
                        "desc": "自定义覆盖经验本",
                        "card_roi": [0.28, 0.27, 0.50, 0.50],
                        "go_norm": [0.45, 0.43],
                        "category": "日常筹备",
                    },
                    {
                        "name": "测试新周本",
                        "desc": "测试外部热补周本（60精力/周限3次）",
                        "card_roi": [0.58, 0.27, 0.73, 0.82],
                        "go_norm": [0.648, 0.775],
                        "category": "重案回顾",
                    },
                    {
                        "name": "限时活动本",
                        "desc": "活动新分类",
                        "card_roi": [0.28, 0.27, 0.50, 0.50],
                        "go_norm": [0.45, 0.43],
                        "category": "限时特训",
                    },
                    # 非法条目（坐标越界）应被安全跳过
                    {
                        "name": "坏条目",
                        "card_roi": [0.9, 0.9, 0.2, 0.2],
                        "go_norm": [1.5, 0.5],
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    try:
        replaced, added = apply_stamina_target_overrides(override_file)
        assert (replaced, added) == (1, 2)
        assert len(get_stamina_targets()) == len(BUILTIN_STAMINA_TARGETS) + 2
        assert resolve_stamina_target("实战锻炼").desc == "自定义覆盖经验本"
        boss2 = resolve_stamina_target("测试新周本")
        assert boss2.category == "重案回顾"
        assert boss2.single_cost == 60
        assert boss2.allow_double is False
        assert boss2.has_weekly_limit is True
        assert "限时特训" in list_stamina_categories()
        assert resolve_stamina_target("坏条目").name == BUILTIN_STAMINA_TARGETS[0].name
    finally:
        reset_stamina_targets_to_builtin()

    assert len(get_stamina_targets()) == len(BUILTIN_STAMINA_TARGETS)
    assert "限时特训" not in list_stamina_categories()


def test_stamina_presets_normalize_and_launcher_roundtrip(tmp_path: Path):
    presets = normalize_stamina_presets(
        [
            {"name": "周一清周本", "queue": [{"target": "永恒与瞬息", "rounds": 3}, {"target": "实战锻炼", "rounds": 1}]},
            {"name": "周一清周本", "queue": [{"target": "资金筹集", "rounds": 2}]},  # 同名去重
            {"name": "空方案", "queue": []},  # 空队列过滤
            {"name": "日常刷钱", "queue": [{"target": "资金筹集", "rounds": 4}]},
        ]
    )
    assert [p.name for p in presets] == ["周一清周本", "日常刷钱"]

    prefs_file = tmp_path / "launcher_prefs.json"
    save_launcher_prefs(
        LauncherPrefs(
            selected_steps=["stamina", "todo"],
            stamina_schedule_enabled=True,
            stamina_queue=(StaminaPlanItem("资金筹集", 4),),
            stamina_presets=presets,
            active_stamina_preset="日常刷钱",
        ),
        prefs_file,
    )
    loaded = load_launcher_prefs(["stamina", "todo", "estate", "battle_pass"], prefs_file)
    assert [p.name for p in loaded.stamina_presets] == ["周一清周本", "日常刷钱"]
    assert loaded.active_stamina_preset == "日常刷钱"


# ---------- 2. 地图雷达连贯清图 + 窗口吸附跟随 + 室内快捷键切层 ----------
def test_radar_dock_follow_game_window_geometry():
    # 默认吸附右侧黄金区：游戏窗口向右移动 300px 时，浮窗同步右移 300px
    g1 = compute_dock_geometry((100, 50), (1280, 720), follow_game_window=True, screen_rect=(0, 0, 2560, 1440))
    g2 = compute_dock_geometry((400, 150), (1280, 720), follow_game_window=True, screen_rect=(0, 0, 2560, 1440))
    assert g2[0] - g1[0] == 300
    assert g2[1] - g1[1] == 100

    # 自定义相对偏移拖动微调后，依旧跟随游戏窗口移动
    g3 = compute_dock_geometry(
        (200, 100),
        (1280, 720),
        follow_game_window=True,
        relative_offset_xy=(50, 80),
        screen_rect=(0, 0, 2560, 1440),
    )
    assert (g3[0], g3[1]) == (250, 180)
    g4 = compute_dock_geometry(
        (500, 220),
        (1280, 720),
        follow_game_window=True,
        relative_offset_xy=(50, 80),
        screen_rect=(0, 0, 2560, 1440),
    )
    assert (g4[0], g4[1]) == (550, 300)


def test_radar_prefs_and_hotkeys_include_floor_switch(tmp_path: Path):
    assert "floor_up" in HOTKEY_DEFAULTS and "floor_down" in HOTKEY_DEFAULTS
    hmap = HotkeyMap.from_dict({"bigmap": "F9"})
    assert hmap.floor_up.display_text() == "Alt+PgUp"
    assert hmap.floor_down.display_text() == "Alt+PgDn"

    p = tmp_path / "activities" / "map_radar.json"
    save_map_radar_prefs(
        MapRadarPrefs(
            continuous_clear=False,
            follow_game_window=True,
            radar_dock_offset_xy=(120, 90),
        ),
        p,
    )
    loaded = load_map_radar_prefs(p)
    assert loaded.continuous_clear is False
    assert loaded.follow_game_window is True
    assert loaded.radar_dock_offset_xy == (120, 90)


def test_radar_continuous_clear_and_indoor_floor_hotkeys(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    logs: list[str] = []
    host = ActivityHost(log=lambda text, _lvl=20: logs.append(text), data_dir=tmp_path)
    panel = MapRadarPanel(host, progress_path=tmp_path / "radar_progress.json")
    try:
        ctrl = panel.controller
        assert ctrl.continuous_clear is True
        assert ctrl.follow_game_window is True

        fl1 = IndoorFloor(id="b1", label="B1层", img_rel="", w=1000, h=1000, box=(0, 0, 1000, 1000))
        fl2 = IndoorFloor(id="b2", label="B2层", img_rel="", w=1000, h=1000, box=(0, 0, 1000, 1000))
        sc = IndoorScene(
            id="sewer",
            name="银城下水道",
            floors=(fl1, fl2),
            entries=(IndoorEntry(id="e1", x=200.0, y=200.0),),
        )
        ctrl._radar_meta = ExternalMapMeta(indoor_scenes=(sc,))
        ctrl._radar_last_pose = RadarPose(210.0, 210.0, 0.0, 0.9, "track")
        ctrl._radar_markers = [
            MapMarker(id="m_b1_1", name="B1宝箱1", x=200.0, y=200.0, category="chest", indoor=True, indoor_scene_id="sewer", indoor_floor_id="b1", indoor_xy=(100.0, 100.0)),
            MapMarker(id="m_b1_2", name="B1宝箱2", x=200.0, y=200.0, category="chest", indoor=True, indoor_scene_id="sewer", indoor_floor_id="b1", indoor_xy=(140.0, 100.0)),
            MapMarker(id="m_b2_1", name="B2宝箱1", x=200.0, y=200.0, category="chest", indoor=True, indoor_scene_id="sewer", indoor_floor_id="b2", indoor_xy=(300.0, 300.0)),
        ]

        # 1) 地表靠近入口按「下一层」键 -> 自动切入首层 B1
        ok, msg = ctrl.step_indoor_floor(+1)
        assert ok and ctrl.indoor_view == (sc, fl1)
        assert "B1层" in msg

        # 2) 室内连贯清图：勾销 B1-1 -> 自动追踪同层 B1-2；勾销 B1-2 -> 本层清完自动跳 B2 并锁 B2-1
        ctrl._radar_progress.mark_collected("m_b1_1")
        ctrl._advance_target_after_collect("m_b1_1", force_advance=False, action_label="已勾选")
        assert ctrl._radar_target_id == "m_b1_2"
        assert ctrl.indoor_view == (sc, fl1)

        ctrl._radar_progress.mark_collected("m_b1_2")
        ctrl._advance_target_after_collect("m_b1_2", force_advance=False, action_label="已勾选")
        assert ctrl._radar_target_id == "m_b2_1"
        assert ctrl.indoor_view == (sc, fl2)

        # 3) 快捷键切层：B2 按下一层越界 -> 平滑返回地表
        ok_out, msg_out = ctrl.step_indoor_floor(+1)
        assert ok_out and ctrl.indoor_view == (None, None)
        assert "地表" in msg_out

        # 4) 关闭连贯清图模式后，勾销不再自动锁定下一个点位
        ctrl.update_display_settings(continuous_clear=False)
        ctrl._radar_target_id = "m_b2_1"
        ctrl._radar_progress.mark_collected("m_b2_1")
        ctrl._advance_target_after_collect("m_b2_1", force_advance=False, action_label="已勾选")
        assert ctrl._radar_target_id is None
    finally:
        panel.shutdown()
        panel.close()
        app.processEvents()


# ---------- 3. 一键备份/还原 data/ (.zip) + 7 天柱状图 ----------
def test_backup_export_inspect_restore_and_zip_slip_guard(tmp_path: Path):
    data_dir = tmp_path / "data"
    (data_dir / "activities").mkdir(parents=True)
    (data_dir / "logs").mkdir(parents=True)
    (data_dir / "launcher_prefs.json").write_text('{"stamina_target":"实战锻炼"}', encoding="utf-8")
    (data_dir / "daily_ledger.jsonl").write_text('{"date":"2026-12-28","task_id":"stamina","stamina_spent":180}\n', encoding="utf-8")
    (data_dir / "activities" / "map_radar.json").write_text('{"continuous_clear":true}', encoding="utf-8")
    (data_dir / "logs" / "session.log").write_text("should be skipped", encoding="utf-8")

    zip_path = tmp_path / "backup.zip"
    exp = export_data_backup(data_dir, zip_path, app_version="1.0.3")
    assert set(exp.files) == {"activities/map_radar.json", "daily_ledger.jsonl", "launcher_prefs.json"}

    inspected = inspect_data_backup(zip_path)
    assert inspected.valid is True
    assert inspected.app_version == "1.0.3"
    assert "launcher_prefs.json" in inspected.files

    # 修改原文件后执行还原：确认内容恢复且自动留下还原前快照
    (data_dir / "launcher_prefs.json").write_text('{"stamina_target":"资金筹集"}', encoding="utf-8")
    restored = restore_data_backup(zip_path, data_dir, create_safety_snapshot=True)
    assert "launcher_prefs.json" in restored.restored_files
    assert restored.snapshot_dir is not None and restored.snapshot_dir.is_dir()
    assert json.loads((data_dir / "launcher_prefs.json").read_text(encoding="utf-8"))["stamina_target"] == "实战锻炼"
    assert json.loads((restored.snapshot_dir / "launcher_prefs.json").read_text(encoding="utf-8"))["stamina_target"] == "资金筹集"

    # 恶意路径穿越 ZIP 必须被拒绝
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.json", "{}")
        zf.writestr(BACKUP_META_NAME, "{}")
    bad = inspect_data_backup(evil_zip)
    assert bad.valid is False
    assert "不安全路径" in bad.error


def test_ledger_7day_series_and_weekly_chart_widget():
    entries = [
        LedgerEntry("2026-12-22", "2026-12-22T09:00:00", "stamina", duration_s=90.0, stamina_spent=120),
        LedgerEntry("2026-12-26", "2026-12-26T09:00:00", "daily", duration_s=150.0, stamina_spent=180),
        LedgerEntry("2026-12-28", "2026-12-28T08:00:00", "stamina", duration_s=110.0, stamina_spent=240),
        LedgerEntry("2026-12-28", "2026-12-28T08:02:00", "daily", duration_s=115.0, stamina_spent=240),
    ]
    series = build_7day_series(entries, today="2026-12-28")
    assert len(series) == 7
    assert [p.date for p in series] == [
        "2026-12-22",
        "2026-12-23",
        "2026-12-24",
        "2026-12-25",
        "2026-12-26",
        "2026-12-27",
        "2026-12-28",
    ]
    assert [p.stamina for p in series] == [120, 0, 0, 0, 180, 0, 240]
    assert series[-1].is_today is True
    assert series[0].is_today is False

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.gui.widgets import WeeklyBarChart

    app = QApplication.instance() or QApplication([])
    chart = WeeklyBarChart()
    chart.resize(640, 140)
    chart.set_series(series)
    pix = chart.grab()
    assert pix.width() > 0 and pix.height() > 0
    assert "240" in chart._format_point_tip(series[-1])
    chart.close()
    app.processEvents()


# ---------- 4. 浅色 Win11 弹窗深色兜底样式 & 液银鎏金输入弹窗 ----------
def test_prompt_text_dialog_and_dark_dialog_qss():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.gui import theme as T
    from svhp.gui.dialogs import PromptTextDialog

    qss = T.stylesheet()
    assert "QDialog, QInputDialog, QMessageBox" in qss
    assert "QDialogButtonBox QPushButton" in qss

    app = QApplication.instance() or QApplication([])
    dlg = PromptTextDialog(
        "保存排班预设",
        "为当前排班命名",
        default_text="方案1",
        ok_text="保存预设",
        cancel_text="取 消",
    )
    try:
        assert dlg.btn_ok.text() == "保存预设"
        assert dlg.btn_cancel.text() == "取 消"
        assert dlg.value == "方案1"
        dlg.edit.setText("  周一清周本  ")
        assert dlg.value == "周一清周本"
    finally:
        dlg.close()
        app.processEvents()


# ---------- 5. 主窗口端到端集成（排班预设 / 备份还原 / 柱状图） ----------
def test_launcher_window_v103_features_integration(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.gui import LauncherWindow

    app = QApplication.instance() or QApplication([])
    prefs_p = tmp_path / "launcher_prefs.json"
    prog_p = tmp_path / "daily_progress.json"
    ledger_p = tmp_path / "daily_ledger.jsonl"
    append_ledger_entry(
        LedgerEntry(
            datetime.now().date().isoformat(),
            datetime.now().isoformat(timespec="seconds"),
            "stamina",
            duration_s=85.0,
            stamina_spent=180,
            summary="「实战锻炼」清体力完成：共 3 轮，消耗精力约 180，剩余约 20",
        ),
        ledger_p,
    )

    win = LauncherWindow(prefs_path=prefs_p, progress_path=prog_p, ledger_path=ledger_p)
    try:
        # 1) 7 天柱状图已随卷宗加载
        assert len(win.weekly_chart.points) == 7
        assert win.weekly_chart.points[-1].stamina == 180

        # 2) 多套命名排班预设保存、套用、删除
        win.cb_stamina_schedule.setChecked(True)
        win.clear_stamina_queue()
        win.add_stamina_queue_item("资金筹集", 3)
        assert win.save_stamina_preset("冲刺金币") is True
        win.clear_stamina_queue()
        win.add_stamina_queue_item("实战锻炼", 2)
        assert win.save_stamina_preset("刷经验书") is True

        assert win.apply_stamina_preset("冲刺金币") is True
        assert [(it.target, it.rounds) for it in win.selected_stamina_queue()] == [("资金筹集", 3)]
        assert win.delete_stamina_preset("刷经验书") is True

        # 3) 一键备份并修改状态后再还原，验证热重载恢复
        bak_zip = tmp_path / "out_backup.zip"
        ok_bak, _ = win.backup_data_to_zip(bak_zip)
        assert ok_bak and bak_zip.is_file()

        win.delete_stamina_preset("冲刺金币")
        assert not any(p.name == "冲刺金币" for p in win._stamina_presets)

        ok_res, _ = win.restore_data_from_zip(bak_zip)
        assert ok_res
        assert any(p.name == "冲刺金币" for p in win._stamina_presets)
    finally:
        reset_stamina_targets_to_builtin()
        win.close()
        app.processEvents()
