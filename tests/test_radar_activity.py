from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from svhp.activities import ActivityHost, discover_activities, get_activity
from svhp.activities.map_radar import (
    MapRadarPanel,
    MapRadarPrefs,
    load_map_radar_prefs,
    save_map_radar_prefs,
)
from svhp.copilot.hotkeys import HotkeyBinding
from svhp.copilot.map_radar import MapMarker, RadarPose


def test_map_radar_auto_discovered():
    specs = discover_activities()
    ids = [s.id for s in specs]
    assert "map_radar" in ids
    spec = get_activity("map_radar")
    assert spec.name == "地图雷达探索"
    assert spec.subtitle == "纯视觉实时定位浮窗、F9 全城交互地图与自动勾销"
    assert spec.mode == "copilot"
    assert spec.order == 10
    assert spec.eager_init is True
    assert spec.create_panel is not None


def test_map_radar_legacy_prefs_auto_migration():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        legacy_file = root / "launcher_prefs.json"
        radar_file = root / "activities" / "map_radar.json"
        legacy_file.write_text(
            json.dumps(
                {
                    "selected_steps": ["stamina"],
                    "external_map_dir": "E:/my_map_pack",
                    "radar_dock_xy": [240, 120],
                    "radar_opacity": 0.76,
                    "radar_view_radius_px": 220.0,
                    "radar_fps_tier": "power",
                    "radar_hotkeys": {"bigmap": "Alt+M", "mark": "Mouse4"},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        assert not radar_file.exists()

        migrated = load_map_radar_prefs(radar_file)
        assert radar_file.exists()
        assert migrated.external_map_dir == "E:/my_map_pack"
        assert migrated.radar_dock_xy == (240, 120)
        assert migrated.radar_opacity == 0.76
        assert migrated.radar_view_radius_px == 220.0
        assert migrated.radar_fps_tier == "power"
        assert migrated.radar_hotkeys["bigmap"] == "Alt+M"
        assert migrated.radar_hotkeys["mark"] == "Mouse4"

        # 专属文件已存在时，优先读取专属文件，不再被旧文件覆盖
        save_map_radar_prefs(
            MapRadarPrefs(
                external_map_dir="E:/new_map_pack",
                radar_opacity=0.92,
                radar_fps_tier="balanced",
            ),
            radar_file,
        )
        reloaded = load_map_radar_prefs(radar_file)
        assert reloaded.external_map_dir == "E:/new_map_pack"
        assert reloaded.radar_opacity == 0.92
        assert reloaded.radar_fps_tier == "balanced"


def test_map_radar_panel_controls_conflicts_and_shutdown(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    logs: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_pack = root / "pack"
        (fake_pack / "assets").mkdir(parents=True)
        (fake_pack / "assets" / "map.webp").write_bytes(b"fake")

        host = ActivityHost(log=lambda text, _lvl=20: logs.append(text), data_dir=root)
        panel = MapRadarPanel(host, progress_path=root / "radar_progress.json")
        try:
            ctrl = panel.controller
            # 未绑定地图目录且雷达未运行时，热键定时器保持休眠（0 唤醒）
            assert not ctrl.is_hotkey_timer_active

            # 绑定外部地图目录并持久化：热键定时器立即激活（低频待机 80ms）
            ok, msg = ctrl.set_external_map_dir(str(fake_pack))
            assert ok and Path(msg) == fake_pack
            assert ctrl.is_hotkey_timer_active
            assert ctrl._radar_hk_timer.interval() == 80
            assert "已就绪" in panel.lbl_external_map.text()
            assert (root / "activities" / "map_radar.json").exists()

            # 调整浮窗显示设置并同步持久化
            panel.sl_radar_opacity.setValue(70)
            assert ctrl.radar_opacity == 0.70
            assert panel.lbl_radar_opacity.text() == "70%"
            panel.combo_radar_radius.setCurrentIndex(2)
            assert ctrl.radar_view_radius_px == 520.0

            # 自定义热键、拦截 F8、检测冲突、恢复默认
            panel._on_hotkey_captured("bigmap", HotkeyBinding.from_str("Alt+M"))
            assert panel.btn_open_bigmap.text() == "全城地图 (Alt+M)"
            assert ctrl.radar_hotkeys.bigmap.display_text() == "Alt+M"

            panel._on_hotkey_captured("mark", HotkeyBinding.from_str("F8"))
            assert ctrl.radar_hotkeys.mark.display_text() == "F10"
            assert "F8" in panel.lbl_hotkey_status.text()

            panel._on_hotkey_captured("mark", HotkeyBinding.from_str("Alt+M"))
            assert "冲突" in panel.lbl_hotkey_status.text()

            panel._on_hotkey_captured("mark", HotkeyBinding.from_str("Mouse4"))
            assert "无冲突" in panel.lbl_hotkey_status.text()

            panel._on_hotkey_captured("skip", HotkeyBinding.from_str("Alt+S"))
            assert ctrl.radar_hotkeys.skip.display_text() == "Alt+S"

            # 穿透态快捷键选点：脚边解谜点优先于远处宝箱
            ctrl._radar_last_pose = RadarPose(100.0, 100.0, 0.0, 0.9, "track")
            ctrl._radar_markers = [
                MapMarker(id="far_chest", name="远处宝箱", x=400.0, y=100.0, category="chest"),
                MapMarker(id="near_puzzle", name="脚边电网", x=112.0, y=100.0, category="explore", item_id="explore_grid"),
            ]
            hit_q = ctrl._pick_quick_hotkey_target()
            assert hit_q is not None and hit_q[0].id == "near_puzzle"

            # 手动领取后自动追踪下一站
            ctrl._radar_target_id = None
            ctrl._radar_progress.mark_collected("near_puzzle")
            ctrl._advance_target_after_collect("near_puzzle", force_advance=False, action_label="已勾选")
            assert ctrl._radar_target_id == "far_chest"

            # 模拟热键按下（当前 bigmap 为 Alt+M）：未打开「城中玩法」页时依然可触发大地图开关
            bigmap_calls: list[str] = []
            monkeypatch.setattr(ctrl, "toggle_big_map", lambda: bigmap_calls.append("toggled"))
            ctrl._radar_hk_prev.clear()
            pressed = {ctrl.radar_hotkeys.bigmap.vk, 0x12}  # VK_MENU (Alt)
            monkeypatch.setattr(
                "svhp.activities.map_radar.controller.is_vk_pressed",
                lambda vk: vk in pressed,
            )
            ctrl._poll_radar_hotkeys()
            assert bigmap_calls == ["toggled"]

            # 一键恢复默认热键
            ctrl.reset_all_hotkeys()
            assert ctrl.radar_hotkeys.bigmap.display_text() == "F9"
            assert ctrl.radar_hotkeys.mark.display_text() == "F10"
        finally:
            panel.shutdown()
            panel.close()
            app.processEvents()

        assert not ctrl.is_hotkey_timer_active
        assert ctrl._radar_stop.is_set()
        assert ctrl._radar_overlay is None
        assert ctrl._radar_bigmap is None


def test_eager_init_hotkey_ready_from_itinerary_page(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.gui import LauncherWindow

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_pack = root / "pack"
        (fake_pack / "assets").mkdir(parents=True)
        (fake_pack / "assets" / "map.webp").write_bytes(b"fake")
        # 仅写入旧版 launcher_prefs.json，验证启动即自动迁移并启用热键
        (root / "launcher_prefs.json").write_text(
            json.dumps({"selected_steps": ["stamina"], "external_map_dir": str(fake_pack)}, ensure_ascii=False),
            encoding="utf-8",
        )
        app = QApplication.instance() or QApplication([])
        win = LauncherWindow(
            prefs_path=root / "launcher_prefs.json",
            progress_path=root / "daily_progress.json",
            ledger_path=root / "ledger.jsonl",
        )
        try:
            # 默认停留在「今日行程」(index=0)
            assert win.pages.currentIndex() == 0
            radar_panel = win._activities_page.get_panel("map_radar")
            assert isinstance(radar_panel, MapRadarPanel)
            ctrl = radar_panel.controller
            assert ctrl.is_hotkey_timer_active
            assert ctrl.external_map_dir == str(fake_pack)
            assert (root / "activities" / "map_radar.json").exists()

            # 直接在「今日行程」模拟触发大地图热键
            calls: list[str] = []
            monkeypatch.setattr(ctrl, "toggle_big_map", lambda: calls.append("bigmap"))
            monkeypatch.setattr(
                "svhp.activities.map_radar.controller.is_vk_pressed",
                lambda vk: vk == ctrl.radar_hotkeys.bigmap.vk,
            )
            ctrl._radar_hk_prev.clear()
            ctrl._poll_radar_hotkeys()
            assert calls == ["bigmap"]
        finally:
            win.close()
            app.processEvents()

        assert not ctrl.is_hotkey_timer_active
        assert ctrl._radar_stop.is_set()


def test_bigmap_toggle_frontmost_and_loading_placeholder(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    logs: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_pack = root / "pack"
        (fake_pack / "assets").mkdir(parents=True)
        (fake_pack / "assets" / "map.webp").write_bytes(b"fake")

        host = ActivityHost(log=lambda text, _lvl=20: logs.append(text), data_dir=root)
        panel = MapRadarPanel(host, progress_path=root / "radar_progress.json")
        try:
            ctrl = panel.controller
            assert not ctrl.is_hotkey_timer_active
            ok, _ = ctrl.set_external_map_dir(str(fake_pack))
            assert ok
            assert ctrl.is_hotkey_timer_active
            assert ctrl._radar_hk_timer.interval() == 80

            class _FakeBigMap:
                def __init__(self) -> None:
                    self.visible = False
                    self.frontmost = False
                    self.loading = False
                    self.present_calls = 0
                    self.hide_calls = 0
                    self.data_calls = 0

                def isVisible(self) -> bool:
                    return self.visible

                def is_frontmost(self) -> bool:
                    return self.visible and self.frontmost

                def set_hotkey_hint(self, _k: str) -> None:
                    pass

                def set_loading(self, loading: bool, _msg: str = "") -> None:
                    self.loading = loading

                def present_to_front(self) -> None:
                    self.visible = True
                    self.frontmost = True
                    self.present_calls += 1

                def hide(self) -> None:
                    self.visible = False
                    self.frontmost = False
                    self.hide_calls += 1

                def set_data(self, *_args) -> None:
                    self.data_calls += 1
                    self.loading = False

                def update_state(self, *_args, **_kwargs) -> None:
                    pass

                def check_pack_updated(self) -> bool:
                    return False

                def close(self) -> None:
                    self.visible = False

            fake_bm = _FakeBigMap()
            ctrl._radar_bigmap = fake_bm

            # 首次未加载底图时按 F9：立即展示加载态并置前（不阻塞也不启动真实线程）
            started_threads: list[object] = []

            class _NoopThread:
                def __init__(self, target=None, daemon=None):
                    self.target = target

                def start(self):
                    started_threads.append(self)

            monkeypatch.setattr("svhp.activities.map_radar.controller.threading.Thread", _NoopThread)
            ctrl.toggle_big_map()
            assert fake_bm.visible and fake_bm.loading and fake_bm.present_calls == 1
            assert len(started_threads) == 1

            # 模拟大地图被游戏窗口遮挡（visible=True 但 frontmost=False）：按 F9 应拉回前台而非误隐藏
            fake_bm.frontmost = False
            ctrl.toggle_big_map()
            assert fake_bm.visible and fake_bm.frontmost
            assert fake_bm.present_calls == 2 and fake_bm.hide_calls == 0

            # 处于前台时再按 F9：应立即隐藏并取消加载完成后自动重弹
            ctrl.toggle_big_map()
            assert not fake_bm.visible and fake_bm.hide_calls == 1
            assert not ctrl._bigmap_open_after_load
        finally:
            panel.shutdown()
            panel.close()
            app.processEvents()
