"""雷达性能优化与新功能纯合成单测（100% 离屏/零外部依赖/零键鼠输入）。"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from svhp.copilot.map_radar import (
    CategoryMeta,
    CollectionProgress,
    ExternalMapMeta,
    MapMarker,
    MinimapConfig,
    RadarLocalizer,
    RadarPose,
    RegionPolygon,
    apply_coord_overrides,
    compute_collection_stats,
    compute_route_distance_px,
    plan_optimal_route,
)
from svhp.copilot.radar_overlay import compute_dock_geometry, create_radar_overlay
from svhp.activities.map_radar.prefs import (
    MapRadarPrefs,
    load_map_radar_prefs,
    save_map_radar_prefs,
)
from svhp.copilot.big_map import create_big_map_window


def _make_textured_world(w: int = 800, h: int = 600) -> np.ndarray:
    rng = np.random.default_rng(42)
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    for _ in range(180):
        x0, y0 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        x1, y1 = x0 + int(rng.integers(12, 60)), y0 + int(rng.integers(12, 60))
        col = tuple(int(c) for c in rng.integers(60, 240, size=3))
        cv2.rectangle(img, (x0, y0), (x1, y1), col, thickness=int(rng.integers(1, 3)))
    return img


def test_orb_feature_cache_hit_invalidation_and_corrupt_recovery(tmp_path: Path):
    world = _make_textured_world()
    cache_path = tmp_path / "orb_cache.npz"
    sig_v1 = (("data.js", 100, 1000), ("assets/map.webp", 200, 2000))
    sig_v2 = (("data.js", 101, 1001), ("assets/map.webp", 200, 2000))

    # 1. 冷启动构建缓存
    loc1 = RadarLocalizer(
        world,
        MinimapConfig(scale_ratio=1.0),
        max_features=800,
        cache_path=cache_path,
        pack_signature=sig_v1,
    )
    assert loc1.orb_cache_hit is False
    assert cache_path.is_file()
    assert len(loc1._map_kp) > 0

    # 2. 同指纹热加载命中缓存，关键点与描述子完全一致
    loc2 = RadarLocalizer(
        world,
        MinimapConfig(scale_ratio=1.0),
        max_features=800,
        cache_path=cache_path,
        pack_signature=sig_v1,
    )
    assert loc2.orb_cache_hit is True
    assert len(loc2._map_kp) == len(loc1._map_kp)
    assert np.array_equal(loc2._map_des, loc1._map_des)

    # 3. 地图包指纹变化自动失效并重建
    loc3 = RadarLocalizer(
        world,
        MinimapConfig(scale_ratio=1.0),
        max_features=800,
        cache_path=cache_path,
        pack_signature=sig_v2,
    )
    assert loc3.orb_cache_hit is False
    assert len(loc3._map_kp) == len(loc1._map_kp)

    # 4. 缓存文件损坏时优雅回退重建不崩溃
    cache_path.write_bytes(b"corrupted-not-npz")
    loc4 = RadarLocalizer(
        world,
        MinimapConfig(scale_ratio=1.0),
        max_features=800,
        cache_path=cache_path,
        pack_signature=sig_v2,
    )
    assert loc4.orb_cache_hit is False
    assert len(loc4._map_kp) > 0


def test_plan_optimal_route_nearest_neighbor_and_2opt():
    # 故意打乱的蛇形点位，验证 2-opt 规划后总长度严格小于原始乱序长度
    pts = [
        MapMarker(id="m1", name="P1", x=0, y=0, category="chest"),
        MapMarker(id="m2", name="P2", x=300, y=0, category="chest"),
        MapMarker(id="m3", name="P3", x=100, y=10, category="chest"),
        MapMarker(id="m4", name="P4", x=200, y=0, category="chest"),
        MapMarker(id="m5", name="P5", x=310, y=120, category="chest"),
        MapMarker(id="m6", name="P6", x=50, y=110, category="chest"),
    ]
    naive_len = sum(math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y) for i in range(1, len(pts)))
    route, total_px = plan_optimal_route((0.0, 0.0), pts, region_name="测试区")
    assert route is not None
    assert len(route.stop_ids) == len(pts)
    assert set(route.stop_ids) == {m.id for m in pts}
    assert total_px < naive_len

    mmap = {m.id: m for m in pts}
    rem_dist = compute_route_distance_px(route, mmap, start_xy=(0.0, 0.0), collected_ids={"m1", "m3"})
    assert rem_dist >= 0.0 and rem_dist < total_px

    empty_r, empty_d = plan_optimal_route((0.0, 0.0), [])
    assert empty_r is None and empty_d == 0.0


def test_overlay_custom_dock_settings_toast_and_prefs_compat():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    _ = app

    # 自定义停靠位置与越界钳制
    gx, gy, gw, gh = compute_dock_geometry(
        (0, 0), (1920, 1080), custom_origin_xy=(400, 220), screen_rect=(0, 0, 1920, 1080)
    )
    assert (gx, gy) == (400, 220)
    gx_clamp, gy_clamp, _, _ = compute_dock_geometry(
        (0, 0), (1920, 1080), custom_origin_xy=(9999, -500), screen_rect=(0, 0, 1920, 1080)
    )
    assert gx_clamp == 1920 - gw - 4
    assert gy_clamp == 4

    # 浮窗透明度、视野半径、3 秒勾销提示条
    ov = create_radar_overlay()
    ov.set_overlay_opacity(0.65)
    assert abs(ov.overlay_opacity - 0.65) < 1e-3
    ov.set_overlay_opacity(0.10)  # 钳制下限
    assert ov.overlay_opacity >= 0.45
    ov.set_view_radius_px(520.0)
    assert ov.view_radius_px == 520.0
    ov.show_collect_toast("教堂屋顶珍藏宝箱", duration_s=3.0)
    assert "教堂屋顶珍藏宝箱" in ov.active_toast_text()
    assert "Ctrl+F10" in ov.active_toast_text()
    ov._clear_toast()
    assert ov.active_toast_text() == ""
    ov.close()

    # MapRadarPrefs 持久化与旧版 launcher_prefs.json 无损兼容
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "activities" / "map_radar.json"
        empty_defaults = load_map_radar_prefs(p)
        assert empty_defaults.radar_dock_xy is None
        assert empty_defaults.radar_opacity == 0.88
        assert empty_defaults.radar_view_radius_px == 340.0
        assert empty_defaults.radar_fps_tier == "balanced"

        saved = MapRadarPrefs(
            radar_dock_xy=(320, 180),
            radar_opacity=0.72,
            radar_view_radius_px=220.0,
            radar_fps_tier="power",
        )
        save_map_radar_prefs(saved, p)
        reloaded = load_map_radar_prefs(p)
        assert reloaded.radar_dock_xy == (320, 180)
        assert reloaded.radar_opacity == 0.72
        assert reloaded.radar_view_radius_px == 220.0
        assert reloaded.radar_fps_tier == "power"


def test_coord_overrides_stats_and_bigmap_dialogs_offscreen(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    _ = app

    # 1. 本地坐标微调持久化 & 兼容旧 JSON（绝不修改外部源）
    prog = CollectionProgress()
    prog.mark_collected("c1")
    prog.set_coord_override("c2", 123.45, 678.90)
    jpath = tmp_path / "radar_progress.json"
    prog.save_json(jpath)
    raw = json.loads(jpath.read_text(encoding="utf-8"))
    assert raw["coord_overrides"] == {"c2": [123.45, 678.9]}

    loaded = CollectionProgress.load_json(jpath)
    assert loaded.coord_overrides == {"c2": (123.45, 678.9)}
    assert loaded.clear_coord_override("c2") is True
    assert loaded.clear_coord_override("c2") is False

    # 合并导入不丢弃 coord_overrides
    jpath2 = tmp_path / "import.json"
    jpath2.write_text(json.dumps({"collected": ["c3"], "coord_overrides": {"c3": [10, 20]}}), encoding="utf-8")
    loaded.import_progress_json(jpath2, mode="merge")
    assert loaded.coord_overrides["c3"] == (10.0, 20.0)

    # 2. apply_coord_overrides 不修改原对象
    orig = [
        MapMarker(id="c1", name="箱1", x=100, y=100, category="chest", region="甲区"),
        MapMarker(id="c2", name="箱2", x=200, y=200, category="chest", region="甲区"),
        MapMarker(id="e1", name="谜1", x=500, y=500, category="explore", region="乙区"),
        MapMarker(id="x1", name="新类1", x=520, y=520, category="mystery", region="乙区"),
    ]
    patched = apply_coord_overrides(orig, {"c2": (215.0, 198.0)})
    assert orig[1].x == 200 and patched[1].x == 215.0 and patched[1].y == 198.0

    # 3. 统计矩阵自动纳入未知新分类与未分区
    meta = ExternalMapMeta(
        categories=(CategoryMeta(id="chest", name="宝箱"), CategoryMeta(id="explore", name="探索")),
        regions=(
            RegionPolygon(id="r1", name="甲区", points=((0, 0), (300, 0), (300, 300), (0, 300))),
            RegionPolygon(id="r2", name="乙区", points=((400, 400), (700, 400), (700, 700), (400, 700))),
        ),
    )
    stats = compute_collection_stats(patched, {"c1", "x1"}, categories=meta.categories, regions=meta.regions)
    assert stats.total_collected == 2 and stats.total_count == 4
    cat_ids = [cid for cid, _ in stats.categories]
    assert "mystery" in cat_ids
    row_a = next(r for r in stats.rows if r.region == "甲区")
    assert row_a.collected == 1 and row_a.total == 2 and row_a.by_category["chest"] == (1, 2)

    # 4. 大地图离屏联动验证（规划路线、挪坐标、还原坐标、统计弹窗与城区跳转、雷达设置弹窗）
    ov_calls: list[tuple[str, tuple[float, float] | None]] = []
    cfg_calls: list[dict] = []
    bm = create_big_map_window(
        on_coord_override=lambda mid, xy: ov_calls.append((mid, xy)),
        get_overlay_settings=lambda: {"opacity": 0.85, "view_radius_px": 340.0, "fps_tier": "balanced"},
        on_overlay_settings_changed=lambda d: cfg_calls.append(d),
    )
    bm.set_data(None, np.zeros((800, 800, 3), dtype=np.uint8), patched, meta)
    bm.update_state(RadarPose(240.0, 250.0, 0.0, 0.9, "track"), {"c1"}, None, coord_overrides={"c2": (215.0, 198.0)})

    # 一键规划当前筛选路线
    rt, dist = bm.plan_filtered_route()
    assert rt is not None and len(rt.stop_ids) >= 2 and dist > 0
    assert "已规划路线" in bm.lbl_status.text()

    # 微调与还原
    bm.focus_marker(patched[1])
    assert "[已微调]" in bm.lbl_badges.text()
    assert bm.btn_nudge_here.isEnabled() and bm.btn_restore_coord.isEnabled()
    bm._nudge_selected_to_pose()
    assert ov_calls[-1] == ("c2", (240.0, 250.0))
    bm._restore_selected_coord()
    assert ov_calls[-1] == ("c2", None)

    # 统计弹窗与城区筛选居中跳转
    bm.open_stats_dialog()
    assert bm._stats_dlg is not None and bm._stats_dlg.isVisible()
    bm.focus_region("乙区")
    assert bm.combo_region.currentData() == "乙区"
    bm._stats_dlg.close()

    # 设置弹窗
    bm.open_overlay_settings_dialog()
    assert bm._settings_dlg is not None and bm._settings_dlg.isVisible()
    bm._settings_dlg.close()
    bm.close()


def test_hotkeys_parsing_exact_modifier_match_and_conflicts():
    from svhp.copilot.hotkeys import (
        VK_CONTROL,
        VK_F8,
        HotkeyBinding,
        HotkeyMap,
        detect_hotkey_conflicts,
    )

    b_plain = HotkeyBinding.from_str("F10")
    b_ctrl = HotkeyBinding.from_str("Ctrl+F10")
    b_m4 = HotkeyBinding.from_str("Mouse4")
    assert b_plain is not None and b_ctrl is not None and b_m4 is not None
    assert b_plain.display_text() == "F10"
    assert b_ctrl.display_text() == "Ctrl+F10"
    assert b_m4.display_text() == "Mouse4"

    # 精确修饰键匹配：同时按下 Ctrl+F10 时仅触发 b_ctrl，不会误触 b_plain
    down_ctrl_f10 = {VK_CONTROL, b_plain.vk}
    checker = lambda vk: vk in down_ctrl_f10
    assert b_ctrl.is_pressed(checker) is True
    assert b_plain.is_pressed(checker) is False

    # F8 为急停保留键，from_dict 自动拒绝并回退默认
    hm_bad = HotkeyMap.from_dict({"bigmap": "F8", "mark": "Alt+G"})
    assert hm_bad.bigmap.display_text() == "F9"
    assert hm_bad.mark.display_text() == "Alt+G"
    assert HotkeyBinding(vk=VK_F8).is_reserved_stop_key() is True

    # 冲突检测
    hm_dup = HotkeyMap.from_dict({"bigmap": "M", "mark": "M"})
    conflicts = detect_hotkey_conflicts(hm_dup)
    assert len(conflicts) == 1 and "M" in conflicts[0]

    # PySide6 枚举直传不报 TypeError，且中文输入法下 native_vk 兜底可用
    from PySide6.QtCore import Qt
    from svhp.copilot.hotkeys import qt_key_to_binding

    assert qt_key_to_binding(Qt.Key.Key_F9, Qt.KeyboardModifier.NoModifier).display_text() == "F9"
    assert qt_key_to_binding(Qt.Key.Key_M, Qt.KeyboardModifier.AltModifier).display_text() == "Alt+M"
    assert qt_key_to_binding(Qt.Key.Key_F10, Qt.KeyboardModifier.ControlModifier).display_text() == "Ctrl+F10"
    assert qt_key_to_binding(Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier).display_text() == "Tab"
    assert qt_key_to_binding(Qt.Key.Key_unknown, Qt.KeyboardModifier.NoModifier, native_vk=ord("G")).display_text() == "G"


def test_interactive_overlay_hotzones_and_dynamic_hotkey_toast():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    _ = app

    actions: list[tuple[str, str | None]] = []
    ov = create_radar_overlay(on_action=lambda a, m: actions.append((a, m)))
    ov.set_hotkey_labels({"bigmap": "M", "mark": "Mouse4", "undo": "Ctrl+Z", "clickthrough": "`"})
    ov.show_collect_toast("测试宝箱")
    assert "Ctrl+Z" in ov.active_toast_text()
    ov.show_collect_toast("高处电网", prefix="⏸ 已跳过")
    assert "⏸ 已跳过 · 高处电网" in ov.active_toast_text()
    ov._clear_toast()

    markers = [
        MapMarker(id="c1", name="金箱子", x=1060, y=1000, category="chest"),
        MapMarker(id="c2", name="远箱子", x=1140, y=1000, category="chest"),
    ]
    ov.set_markers(markers)
    ov.update_state(RadarPose(1000.0, 1000.0, 0.0, 0.9, "track"), None, set(), tracking_ok=True)
    ov.set_clickthrough(False)
    ov.resize(272, 378)

    # 离屏触发 paintEvent 构建热区表
    buf = QImage(272, 378, QImage.Format.Format_ARGB32)
    ov.render(buf)
    act_names = [a for a, _ in ov._action_rects]
    assert {"lock", "collect", "undo", "skip", "next", "bigmap"}.issubset(set(act_names))
    assert len(ov._marker_hits) == 2

    # 命中顶部「锁定」按钮与圆盘点位 c1
    lock_rect = next(r for a, r in ov._action_rects if a == "lock")
    hit_act, _ = ov._hit_interactive_target(lock_rect.center())
    assert hit_act == "lock"
    ov._emit_action(hit_act)
    assert actions[-1][0] == "lock"

    m_hit = next((m, mx, my) for m, mx, my, _ in ov._marker_hits if m.id == "c1")
    hit_act2, hit_mid2 = ov._hit_interactive_target(QPointF(m_hit[1], m_hit[2]))
    assert hit_act2 == "select_target" and hit_mid2 == "c1"
    ov._emit_action(hit_act2, hit_mid2)
    assert actions[-1] == ("select_target", "c1")

    # 再点一次取消锁定
    ov._emit_action("select_target", "c1")
    assert actions[-1] == ("select_target", None)
    ov.close()


def test_open_external_html_map_security_and_focus_target(tmp_path: Path, monkeypatch):
    from svhp.copilot.map_radar import ExternalMapPack, build_external_html_map_url, open_external_html_map

    opened: list[str] = []
    import subprocess
    import webbrowser

    monkeypatch.setattr(webbrowser, "open", lambda url: (opened.append(url), True)[1])
    monkeypatch.setattr(subprocess, "Popen", lambda args, **_kw: opened.append(args[1]))

    root = tmp_path / "pack"
    root.mkdir()
    ok_html = root / "index.html"
    ok_html.write_text("<html></html>", encoding="utf-8")
    outside = tmp_path / "outside.html"
    outside.write_text("<html></html>", encoding="utf-8")

    # 越界路径必须拦截
    bad_pack = ExternalMapPack(root_dir=root, main_map_path=None, floors_dir=None, html_entry=outside)
    assert open_external_html_map(bad_pack) is False
    assert build_external_html_map_url(bad_pack) is None
    assert opened == []

    # 合法本机文件通过 file:// URI 打开，并携带 show/open/ll/z 原生自动定位参数
    good_pack = ExternalMapPack(root_dir=root, main_map_path=None, floors_dir=None, html_entry=ok_html)
    m_tgt = MapMarker(id="CH123", name="精工宝箱-临河区", x=3772.0, y=529.0, category="chest", item_id="Chest_Medium")
    uri = build_external_html_map_url(good_pack, marker=m_tgt, map_height=4096.0)
    assert uri is not None and uri.startswith("file://")
    assert "open=CH123" in uri and "show=Chest_Medium" in uri and "ll=3567.0%2C3772.0" in uri and "z=1" in uri
    assert open_external_html_map(good_pack, marker=m_tgt, map_height=4096.0) is True
    assert len(opened) == 1 and "open=CH123" in opened[0]

    # F9 大地图 focus_current_target 直达当前追踪目标
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    _ = app
    bm = create_big_map_window()
    m1 = MapMarker(id="t1", name="远方宝箱", x=500.0, y=400.0, category="chest")
    bm.set_data(good_pack, np.zeros((600, 600, 3), dtype=np.uint8), [m1])
    bm.update_state(RadarPose(100.0, 100.0, 0.0, 0.9, "track"), set(), "t1")
    assert bm.focus_current_target() is True
    assert bm._selected is not None and bm._selected.id == "t1"
    bm.close()


def test_crop_minimap_circle_high_res_scales_to_standard_patch_size():
    """验证 4K 原生帧裁切小地图后自动缩放到标准 2*radius_px 尺寸，与 1080p 像素语义完全等价。"""
    from svhp.copilot.map_radar import crop_minimap_circle

    cfg = MinimapConfig()
    img_1080 = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    cx = int(round(1920 * cfg.center_xy[0]))
    cy = int(round(1080 * cfg.center_xy[1]))
    # 在 1080p 小地图中心画一块高对比十字靶标
    cv2.circle(img_1080, (cx, cy), 40, (220, 180, 90), thickness=-1)
    cv2.line(img_1080, (cx - 30, cy), (cx + 30, cy), (40, 240, 240), 4)

    img_4k = cv2.resize(img_1080, (3840, 2160), interpolation=cv2.INTER_LINEAR)

    patch_1080, _ = crop_minimap_circle(img_1080, cfg)
    patch_4k, _ = crop_minimap_circle(img_4k, cfg)
    expected_side = cfg.radius_px * 2
    assert patch_1080.shape == (expected_side, expected_side, 3)
    assert patch_4k.shape == (expected_side, expected_side, 3)
    # 中心亮色靶标在两幅图里的平均色差极小
    mean_diff = float(np.mean(np.abs(patch_1080.astype(np.float32) - patch_4k.astype(np.float32))))
    assert mean_diff < 5.0


def test_radar_overlay_spatial_grid_and_filter_cache_invalidation():
    """验证悬浮窗 2D 网格空间索引无漏点，且筛选/收集/点位变更能立即刷新缓存。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    _ = app

    ov = create_radar_overlay()
    markers = [
        MapMarker(id="near_a", name="近箱A", x=1000.0, y=1000.0, category="chest", item_id="item_a", indoor_scene_id="sc1"),
        MapMarker(id="near_b", name="跨桶近箱B", x=1260.0, y=1020.0, category="chest", item_id="item_b", indoor_scene_id="sc2"),
        MapMarker(id="edge_c", name="边界探索C", x=1330.0, y=1000.0, category="explore", item_id="item_c"),
        MapMarker(id="far_d", name="远箱D", x=2500.0, y=2500.0, category="chest", item_id="item_d"),
    ]
    ov.set_markers(markers)
    # 验证网格查询与全量暴力筛选在半径 350 内结果 100% 等价
    px, py, radius = 1010.0, 1005.0, 350.0
    grid_ids = {m.id for m in ov._iter_markers_in_radius(px, py, radius) if math.hypot(m.x - px, m.y - py) <= radius}
    brute_ids = {m.id for m in markers if math.hypot(m.x - px, m.y - py) <= radius}
    assert grid_ids == brute_ids == {"near_a", "near_b", "edge_c"}

    # 触发渲染并核对缓存随状态变更立即失效
    ov.update_state(RadarPose(px, py, 0.0, 0.9, "track"), None, set(), tracking_ok=True)
    ov.resize(272, 378)
    buf = QImage(272, 378, QImage.Format.Format_ARGB32)
    ov.render(buf)
    assert ov._paint_preview_cache is not None
    assert ov._paint_near_cache is not None
    assert ov._get_remaining_indoor_scenes() == {"sc1", "sc2"}
    assert ov._rem_sc_cache is not None and ov._rem_sc_cache[1] == {"sc1", "sc2"}

    # 标记 near_a 已收集 -> 版本递增且所有缓存即时清空、重算结果准确
    v0 = ov._filter_ver
    ov.set_collected_ids({"near_a"})
    assert ov._filter_ver > v0
    assert ov._rem_sc_cache is None and ov._paint_preview_cache is None and ov._paint_near_cache is None
    assert ov._get_remaining_indoor_scenes() == {"sc2"}

    # 修改同步筛选项 -> 版本递增且预览/近期列表缓存即时失效
    v1 = ov._filter_ver
    ov.set_filter_sync({"explore"}, None)
    assert ov._filter_ver > v1
    assert ov._paint_preview_cache is None and ov._paint_near_cache is None
    ov.render(buf)
    assert ov._paint_near_cache is not None
    ov.close()
