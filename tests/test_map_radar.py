from __future__ import annotations

import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

from svhp.copilot.map_radar import (
    CollectionProgress,
    MapMarker,
    MinimapConfig,
    RadarLocalizer,
    RadarPose,
    angle_diff_deg,
    build_circular_mask,
    crop_minimap_circle,
    find_nearest_uncollected,
    inspect_external_map_pack,
)
from svhp.copilot.radar_overlay import (
    OVERLAY_DOCK_RECT,
    compute_dock_geometry,
    create_radar_overlay,
    cycle_overlay_mode,
    decide_overlay_state,
)


def _make_synthetic_world(size: int = 1200) -> np.ndarray:
    """纯内存生成高纹理合成测试地图（不含任何第三方素材）。"""
    rng = np.random.default_rng(42)
    img = np.full((size, size, 3), (42, 48, 56), dtype=np.uint8)
    # 道路网格与街区矩形
    for step in range(80, size, 120):
        cv2.line(img, (0, step), (size, step), (150, 145, 130), 6)
        cv2.line(img, (step, 0), (step, size), (140, 138, 126), 5)
    for _ in range(180):
        x = int(rng.integers(20, size - 90))
        y = int(rng.integers(20, size - 90))
        w = int(rng.integers(24, 72))
        h = int(rng.integers(20, 68))
        color = tuple(int(c) for c in rng.integers(75, 220, size=3))
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness=-1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (235, 235, 235), thickness=2)
    # 添加随机圆点/三角特征避免重复对称纹理
    for _ in range(140):
        cx = int(rng.integers(40, size - 40))
        cy = int(rng.integers(40, size - 40))
        r = int(rng.integers(6, 22))
        color = tuple(int(c) for c in rng.integers(100, 250, size=3))
        cv2.circle(img, (cx, cy), r, color, thickness=-1)
    return img


def _render_synthetic_minimap(
    world: np.ndarray,
    x: float,
    y: float,
    theta_deg: float,
    *,
    patch_size: int = 200,
    scale_ratio: float = 1.25,
) -> np.ndarray:
    """模拟游戏圆形小地图：地图随镜头旋转、中心箭头始终朝上、缩放倍率固定 S=scale_ratio。

    已知：世界坐标到小地图像素缩放 = 1 / scale_ratio；
    玩家面向顺时针 theta_deg 时，地图相对正北逆时针旋转 theta_deg（getRotationMatrix2D 正角）。
    """
    cx, cy = patch_size * 0.5, patch_size * 0.5
    inv_s = 1.0 / scale_ratio
    rad = math.radians(theta_deg)
    c, s = math.cos(rad) * inv_s, math.sin(rad) * inv_s
    # 世界 -> 小地图：先平移 (-x, -y)，再旋转 +theta_deg 并缩放 inv_s，最后平移 (+cx, +cy)
    m = np.array([
        [c, s, cx - c * x - s * y],
        [-s, c, cy + s * x - c * y],
    ], dtype=np.float32)
    patch = cv2.warpAffine(world, m, (patch_size, patch_size), flags=cv2.INTER_LINEAR, borderValue=(20, 20, 20))
    # 叠加模拟干扰：中心朝上箭头 + 白色外边框
    cv2.circle(patch, (patch_size // 2, patch_size // 2), patch_size // 2 - 4, (240, 240, 240), thickness=6)
    arrow = np.array([
        [patch_size // 2, patch_size // 2 - 14],
        [patch_size // 2 - 10, patch_size // 2 + 12],
        [patch_size // 2 + 10, patch_size // 2 + 12],
    ], dtype=np.int32)
    cv2.fillPoly(patch, [arrow], (255, 220, 80))
    return patch


def test_localizer_reloc_and_track_with_rotation_and_scale():
    world = _make_synthetic_world(1200)
    scale_s = 1.25
    cfg = MinimapConfig(
        scale_ratio=scale_s,
        scale_tolerance=0.20,
        inner_mask_ratio=0.20,
        outer_mask_ratio=0.86,
        use_nswe_compass=False,
    )
    loc = RadarLocalizer(world, cfg, feature_type="orb", max_features=5000, smooth_alpha=0.85, min_reloc_inliers=8)

    # 1. 重定位态测试：任意位置与旋转角
    gt_x, gt_y, gt_theta = 610.0, 540.0, 35.0
    patch = _render_synthetic_minimap(world, gt_x, gt_y, gt_theta, patch_size=200, scale_ratio=scale_s)
    mask = build_circular_mask(200, inner_ratio=cfg.inner_mask_ratio, outer_ratio=cfg.outer_mask_ratio)
    pose = loc.localize(patch, mask)
    assert pose is not None
    assert pose.mode == "reloc"
    assert math.hypot(pose.x - gt_x, pose.y - gt_y) < 12.0
    assert abs(angle_diff_deg(pose.theta_deg, gt_theta)) < 8.0

    # 2. 追踪态测试：轻微平移 + 小角度旋转，低 CPU 局部搜索
    gt2_x, gt2_y, gt2_theta = 628.0, 552.0, 38.0
    patch2 = _render_synthetic_minimap(world, gt2_x, gt2_y, gt2_theta, patch_size=200, scale_ratio=scale_s)
    t0 = time.perf_counter()
    pose2 = loc.localize(patch2, mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert pose2 is not None
    assert pose2.mode == "track"
    assert math.hypot(pose2.x - gt2_x, pose2.y - gt2_y) < 15.0
    assert elapsed_ms < 250.0

    # 3. 带 N 指北针快路径接口验证
    loc_n = RadarLocalizer(
        world,
        cfg,
        feature_type="orb",
        max_features=5000,
        north_detector=lambda _p: gt_theta,
    )
    pose_n = loc_n.localize(patch, mask)
    assert pose_n is not None
    assert math.hypot(pose_n.x - gt_x, pose_n.y - gt_y) < 12.0


def test_localizer_returns_none_on_black_or_blank_frame():
    world = _make_synthetic_world(800)
    loc = RadarLocalizer(world, MinimapConfig(scale_ratio=1.0))
    black = np.zeros((180, 180, 3), dtype=np.uint8)
    assert loc.localize(black) is None

    # 从完整 1920x1080 黑帧裁剪也不抛异常
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    patch, mask = crop_minimap_circle(frame)
    assert patch.shape[0] == patch.shape[1] and mask.shape[:2] == patch.shape[:2]
    assert loc.localize_frame(frame) is None


def test_external_map_pack_and_progress_undo(tmp_path: Path):
    # 缺失目录判定无效
    assert not inspect_external_map_pack(tmp_path / "missing").is_valid
    # 用户外部目录含 assets/map.webp 判定有效
    pack_dir = tmp_path / "user_map"
    (pack_dir / "assets" / "floors").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    (pack_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    pack = inspect_external_map_pack(pack_dir)
    assert pack.is_valid and pack.floors_dir is not None and pack.html_entry is not None

    # 最近点位与 F10/Ctrl+F10 进度撤销
    pose = RadarPose(100.0, 100.0, 0.0, 0.9, "track")
    markers = [
        MapMarker("m1", "北门宝箱", 100.0, 50.0),   # 正北 0°, 距离 50
        MapMarker("m2", "东巷笔记", 180.0, 100.0),  # 正东 90°, 距离 80
        MapMarker("m3", "南广场", 100.0, 220.0),    # 正南 180°, 距离 120
    ]
    prog_path = tmp_path / "progress.json"
    prog = CollectionProgress()
    assert prog.mark_collected("m1") is True
    prog.save_json(prog_path)

    loaded = CollectionProgress.load_json(prog_path)
    nearest = find_nearest_uncollected(pose, markers, loaded.collected)
    assert nearest[0][0].id == "m2"
    assert abs(nearest[0][1] - 80.0) < 1e-3
    assert abs(nearest[0][2] - 90.0) < 1e-3

    # 撤销恢复 m1
    assert loaded.undo_last() == "m1"
    assert "m1" not in loaded.collected
    assert find_nearest_uncollected(pose, markers, loaded.collected)[0][0].id == "m1"


def test_overlay_policy_dock_and_offscreen_widget():
    # 停靠黄金低遮挡区核对（含高 DPI 换算与屏幕钳制）
    assert 0.75 <= OVERLAY_DOCK_RECT[0] < OVERLAY_DOCK_RECT[2] <= 0.99
    assert 0.17 <= OVERLAY_DOCK_RECT[1] < OVERLAY_DOCK_RECT[3] <= 0.62
    x, y, w, h = compute_dock_geometry((0, 0), (1920, 1080), compact=False, dpr=1.0, screen_rect=(0, 0, 1920, 1080))
    assert x + w <= 1920 and y >= 150 and w >= 240 and h >= 300
    x2, y2, w2, h2 = compute_dock_geometry((0, 0), (1920, 1080), compact=False, dpr=1.25, screen_rect=(0, 0, 1536, 864))
    assert x2 + w2 <= 1536 and y2 + h2 <= 864

    # 三态避让
    d_hud = decide_overlay_state("expanded", page="hud", game_foreground=True)
    assert d_hud.visible and not d_hud.compact and d_hud.topmost
    d_menu = decide_overlay_state("expanded", page="menu", game_foreground=True)
    assert d_menu.visible and d_menu.compact and d_menu.topmost
    d_bg = decide_overlay_state("expanded", page="hud", game_foreground=False)
    assert not d_bg.visible and not d_bg.topmost
    d_hide = decide_overlay_state("hidden", page="hud", game_foreground=True)
    assert not d_hide.visible and not d_hide.topmost

    assert cycle_overlay_mode("expanded") == "capsule"
    assert cycle_overlay_mode("capsule") == "hidden"
    assert cycle_overlay_mode("hidden") == "expanded"

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    ov = create_radar_overlay()
    try:
        ov.update_state(RadarPose(100, 100, 45, 0.9), [MapMarker("m1", "测试点", 160, 120)])
        assert ov.clickthrough is True
        assert ov.cycle_mode() == "capsule"
    finally:
        ov.close()
        app.processEvents()


def _render_synthetic_nswe_ring(north_angle_cw_deg: float, *, size: int = 200, ring_r: int = 78) -> np.ndarray:
    """纯内存绘制带旋转 N/E/S/W 暗底金边圆徽章的测试小地图（比例贴近实机 1080p）。"""
    img = np.full((size, size, 3), (95, 110, 130), dtype=np.uint8)
    cx, cy = size * 0.5, size * 0.5
    cv2.circle(img, (int(cx), int(cy)), ring_r, (120, 175, 200), thickness=2)
    for idx, ch in enumerate(("N", "E", "S", "W")):
        ang = (north_angle_cw_deg + idx * 90.0) % 360.0
        rad = math.radians(ang)
        bx = int(round(cx + math.sin(rad) * ring_r))
        by = int(round(cy - math.cos(rad) * ring_r))
        badge = np.zeros((32, 32, 3), dtype=np.uint8)
        cv2.circle(badge, (16, 16), 12, (28, 30, 34), thickness=-1)
        cv2.circle(badge, (16, 16), 12, (110, 185, 215), thickness=2)
        (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(
            badge,
            ch,
            (16 - tw // 2, 16 + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (150, 215, 240),
            1,
            cv2.LINE_AA,
        )
        # 按徽章方位角顺时针旋转，模拟字母朝外随圆环同步旋转
        rot_b = cv2.warpAffine(badge, cv2.getRotationMatrix2D((16, 16), -ang, 1.0), (32, 32), borderValue=(0, 0, 0))
        mask = np.zeros((32, 32), dtype=np.uint8)
        cv2.circle(mask, (16, 16), 13, 255, -1)
        x0, y0 = bx - 16, by - 16
        roi = img[y0 : y0 + 32, x0 : x0 + 32]
        roi[mask > 0] = rot_b[mask > 0]
    return img


def test_nswe_compass_detector_tracks_arbitrary_rotations():
    from svhp.copilot.map_radar import detect_nswe_north_angle

    for target_deg in (0.0, 18.0, 93.0, 147.0, 225.0, 308.0):
        patch = _render_synthetic_nswe_ring(target_deg)
        est = detect_nswe_north_angle(patch)
        assert est is not None, f"未能检测到 {target_deg}° 的 N/E/S/W 旋转指北针"
        assert abs(angle_diff_deg(est, target_deg)) <= 5.0, f"期望 {target_deg}°, 实测 {est}°"

    # 纯黑无徽章图像返回 None
    assert detect_nswe_north_angle(np.zeros((200, 200, 3), dtype=np.uint8)) is None


def test_load_external_markers_converts_crs_simple_y_axis(tmp_path: Path):
    from svhp.copilot.map_radar import load_external_markers

    pack_dir = tmp_path / "ext"
    (pack_dir / "assets").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    # 仅使用虚构测试点位验证 [lat, lng] -> (x=lng, y=map_height-lat)
    (pack_dir / "data.js").write_text(
        'const markersData = [{"id":"t1","title":"测试点A","categoryId":"c1","pos":[1000.0, 2500.0]}];',
        encoding="utf-8",
    )
    pack = inspect_external_map_pack(pack_dir)
    markers = load_external_markers(pack, map_height=4096)
    assert len(markers) == 1
    assert markers[0].id == "t1"
    assert markers[0].name == "测试点A"
    assert abs(markers[0].x - 2500.0) < 1e-6
    assert abs(markers[0].y - 3096.0) < 1e-6

    # 误选 assets 子目录时也必须自动溯源父目录读取 data.js
    pack_assets = inspect_external_map_pack(pack_dir / "assets")
    assert pack_assets.root_dir == pack_dir
    assert len(load_external_markers(pack_assets, map_height=4096)) == 1


def test_radar_overlay_renders_world_map_crop_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    ov = create_radar_overlay()
    try:
        world = _make_synthetic_world(600)
        ov.set_world_map(world)
        ov.update_state(RadarPose(300.0, 300.0, 35.0, 0.9, "track"), [MapMarker("m1", "北点", 300.0, 220.0)])
        ov.repaint()
        app.processEvents()
        assert ov.clickthrough is True

        # 朝向一致性核对：当 theta=+90°（面朝东），正东方向的底图像素必须旋转到雷达正上方
        asym = np.zeros((400, 400, 3), dtype=np.uint8)
        asym[180:220, 260:340] = (0, 255, 0)  # 正东(+x)区域涂纯绿
        ov.set_world_map(asym)
        qi = ov._render_map_crop(RadarPose(200.0, 200.0, 90.0, 1.0, "track"), 160, 200.0)
        assert qi is not None
        # 正上方中点 (80, 40) 应为绿色，正下方 (80, 120) 应为黑底
        top_px = qi.pixelColor(80, 40)
        bot_px = qi.pixelColor(80, 120)
        assert top_px.green() > 200 and bot_px.green() < 30
    finally:
        ov.close()
        app.processEvents()


def test_is_minimap_visible_filters_menu_and_accepts_hud():
    from svhp.copilot.map_radar import is_minimap_visible

    # 全黑/纯色菜单背景必须判 False
    assert is_minimap_visible(np.zeros((1080, 1920, 3), dtype=np.uint8)) is False
    smooth_menu = np.full((1080, 1920, 3), (45, 32, 24), dtype=np.uint8)
    assert is_minimap_visible(smooth_menu) is False

    # 合成带金环 + 高纹理内圆的 1080p 帧必须判 True
    cfg = MinimapConfig()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    cx = int(round(cfg.center_xy[0] * 1920))
    cy = int(round(cfg.center_xy[1] * 1080))
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 255, size=(160, 160, 3), dtype=np.uint8)
    frame[cy - 80 : cy + 80, cx - 80 : cx + 80] = noise
    cv2.circle(frame, (cx, cy), 92, (95, 180, 220), thickness=2)
    assert is_minimap_visible(frame, cfg) is True


def test_marker_image_path_security_and_70px_preview_picker(tmp_path: Path):
    from svhp.copilot.map_radar import pick_preview_marker, resolve_marker_image_path

    pack_dir = tmp_path / "ext"
    img_dir = pack_dir / "assets" / "screenshots"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "c1.png"
    img_file.write_bytes(b"png")
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    pack = inspect_external_map_pack(pack_dir)

    m_ok = MapMarker("c1", "宝箱1", 150.0, 100.0, category="chest", image_rel="./assets/screenshots/c1.png", note="二楼窗台")
    m_far = MapMarker("c2", "远宝箱", 190.0, 100.0, category="chest", image_rel="./assets/screenshots/c1.png")
    m_evil = MapMarker("c3", "越界", 110.0, 100.0, category="chest", image_rel="../../secret.png")

    assert resolve_marker_image_path(pack, m_ok) == img_file.resolve()
    # 严禁路径穿越读取外部包目录之外的文件
    assert resolve_marker_image_path(pack, m_evil) is None

    # 距 c1 = 50px (<=70px) -> 触发预览；距 c2 = 90px (>70px) -> 不触发
    pose = RadarPose(100.0, 100.0, 0.0, 0.9, "track")
    hit = pick_preview_marker(pose, [m_ok, m_far], set(), threshold_px=70.0)
    assert hit is not None and hit[0].id == "c1" and abs(hit[1] - 50.0) < 1e-3

    # 已收集 c1 后，只剩 90px 外的 c2 -> 不触发
    assert pick_preview_marker(pose, [m_ok, m_far], {"c1"}, threshold_px=70.0) is None

    # 追踪非宝箱点位且距离 <= 70px 时优先预览追踪目标
    m_tgt = MapMarker("e1", "线索点", 160.0, 100.0, category="explore", image_rel="./assets/screenshots/c1.png")
    hit_tgt = pick_preview_marker(pose, [m_ok, m_tgt], set(), target_id="e1", threshold_px=70.0)
    assert hit_tgt is not None and hit_tgt[0].id == "e1"


def test_big_map_and_overlay_target_preview_offscreen(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.copilot.big_map import create_big_map_window

    pack_dir = tmp_path / "ext"
    (pack_dir / "assets" / "screenshots").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    shot_path = pack_dir / "assets" / "screenshots" / "t1.png"
    cv2.imwrite(str(shot_path), np.full((60, 80, 3), (40, 180, 220), dtype=np.uint8))
    pack = inspect_external_map_pack(pack_dir)

    world = _make_synthetic_world(500)
    markers = [
        MapMarker("m1", "钟楼宝箱", 260.0, 240.0, category="chest", image_rel="./assets/screenshots/t1.png", note="爬梯子"),
        MapMarker("m2", "远端探索", 450.0, 420.0, category="explore"),
    ]
    picked_targets: list[str | None] = []
    toggled: list[str] = []

    app = QApplication.instance() or QApplication([])
    bm = create_big_map_window(on_set_target=picked_targets.append, on_toggle_collected=toggled.append)
    ov = create_radar_overlay()
    try:
        bm.set_data(pack, world, markers)
        bm.update_state(RadarPose(220.0, 240.0, 0.0, 0.9, "track"), set(), "m1")
        bm._on_marker_picked(markers[0])
        bm._set_selected_as_target()
        bm._toggle_selected_collected()
        assert picked_targets == ["m1"]
        assert toggled == ["m1"]
        assert "爬梯子" in bm.lbl_note.text()
        assert bm.btn_zoom_img.isEnabled() is True
        bm.open_full_image_viewer()
        assert bm._lightbox is not None
        bm._lightbox.close()

        ov.set_world_map(world)
        ov.set_markers(markers)
        ov.set_external_pack(pack)
        ov.set_target_marker("m1")
        ov.set_preview_threshold(70.0)
        ov.resize(272, 520)
        ov.update_state(RadarPose(220.0, 240.0, 90.0, 0.9, "track"), None, set(), tracking_ok=True)
        assert ov.has_active_preview() is True
        ov.repaint()
        app.processEvents()
    finally:
        bm.close()
        ov.close()
        app.processEvents()


def test_auto_collect_chest_prompt_and_candidate_picker():
    from svhp.copilot.map_radar import (
        ROI_CHEST_INTERACT,
        detect_chest_interact_prompt,
        pick_auto_collect_candidate,
    )
    from svhp.vision import OcrBox

    class _ChestOcr:
        def __init__(self, text: str) -> None:
            self.text = text

        def read(self, _img, *, roi=None):
            assert roi == ROI_CHEST_INTERACT
            return [OcrBox(self.text, 0.98, ((1000, 550), (1120, 550), (1120, 575), (1000, 575)))]

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert detect_chest_interact_prompt(blank, _ChestOcr("开启宝箱")) is True
    assert detect_chest_interact_prompt(blank, _ChestOcr("与路人交谈")) is False

    pose = RadarPose(100.0, 100.0, 0.0, 0.9, "track")
    c_near = MapMarker("c1", "精工宝箱", 104.0, 100.0, category="chest")
    c_tgt = MapMarker("c2", "目标宝箱", 130.0, 100.0, category="chest")
    e_near = MapMarker("e1", "探索点", 101.0, 100.0, category="explore")
    c_far = MapMarker("c3", "远宝箱", 200.0, 100.0, category="chest")

    # 优先当前追踪的宝箱（<=55px），跳过非宝箱点位
    hit1 = pick_auto_collect_candidate(pose, [c_near, c_tgt, e_near, c_far], set(), target_id="c2")
    assert hit1 is not None and hit1[0].id == "c2"
    # 未指定追踪目标时，选最近未收集宝箱（忽略更近的探索点 e1）
    hit2 = pick_auto_collect_candidate(pose, [c_near, c_tgt, e_near, c_far], set())
    assert hit2 is not None and hit2[0].id == "c1"
    # 全部近距宝箱都已收集时返回 None
    assert pick_auto_collect_candidate(pose, [c_near, c_tgt, e_near, c_far], {"c1", "c2"}) is None


def test_elevation_tags_from_surface_routes_and_hide_indoor(tmp_path: Path):
    from svhp.copilot.map_radar import load_external_markers, pick_preview_marker

    pack_dir = tmp_path / "ext"
    (pack_dir / "assets").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    # 5 个地面点 z=30000，1 个高空屋顶宝箱 z=32500，1 个低处宝箱 z=28800，1 个室内宝箱
    markers_js = (
        'const markersData = ['
        '{"id":"g1","title":"地1","categoryId":"chest","pos":[1000,1000]},'
        '{"id":"g2","title":"地2","categoryId":"chest","pos":[1020,1020]},'
        '{"id":"g3","title":"地3","categoryId":"chest","pos":[1040,1040]},'
        '{"id":"g4","title":"地4","categoryId":"chest","pos":[1060,1060]},'
        '{"id":"g5","title":"地5","categoryId":"chest","pos":[1080,1080]},'
        '{"id":"hi","title":"屋顶箱","categoryId":"chest","pos":[1030,1030],"image":"./a.png"},'
        '{"id":"lo","title":"桥底箱","categoryId":"chest","pos":[1035,1035],"image":"./a.png"},'
        '{"id":"in1","title":"下水道箱","categoryId":"chest","pos":[1010,1010],"indoor":true,"image":"./a.png"}'
        '];'
    )
    routes_js = (
        'const SURFACE_ROUTES = {"区": [{"pin":"g1","z":30000,"stops":'
        '[["g2",30000],["g3",30000],["g4",30000],["g5",30000],["hi",32500],["lo",28800]]}]};'
    )
    (pack_dir / "data.js").write_text(markers_js, encoding="utf-8")
    (pack_dir / "surface-routes.js").write_text(routes_js, encoding="utf-8")

    pack = inspect_external_map_pack(pack_dir)
    loaded = {m.id: m for m in load_external_markers(pack, map_height=4096)}
    assert loaded["hi"].elevation_tag == "高处/屋顶 ↑"
    assert loaded["lo"].elevation_tag == "低处/下方 ↓"
    assert loaded["in1"].indoor is True and loaded["in1"].elevation_tag == "室内/地下"
    assert loaded["g1"].elevation_tag == ""

    # hide_indoor=True 时必须跳过 in1，优先命中地表 hi
    pose = RadarPose(1012.0, 4096.0 - 1012.0, 0.0, 0.9, "track")
    hit_all = pick_preview_marker(pose, list(loaded.values()), set(), threshold_px=70.0, hide_indoor=False)
    hit_surface = pick_preview_marker(pose, list(loaded.values()), set(), threshold_px=70.0, hide_indoor=True)
    assert hit_all is not None and hit_all[0].id == "in1"
    assert hit_surface is not None and hit_surface[0].id == "hi"


def test_elevation_slope_removal_avoids_false_low_on_balcony(tmp_path: Path):
    from svhp.copilot.map_radar import load_external_markers

    pack_dir = tmp_path / "ext_slope"
    (pack_dir / "assets").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    # 模拟南北大坡度街区：北边路面 z=32000，南边高坡路面 z=36000；
    # 北边有一对上下叠层点位：f1(一楼 z=32100) 与 f2(二楼阳台 z=32700，距 f1 仅 30px)
    items = []
    stops = []
    idx = 0
    for row, lat in enumerate((900, 1000, 1100, 1200, 1300)):
        base_z = 32000 + row * 1000
        for col, lng in enumerate((900, 1050, 1200)):
            mid = f"p{idx}"
            idx += 1
            items.append(f'{{"id":"{mid}","title":"平地{mid}","categoryId":"chest","pos":[{lat},{lng}]}}')
            stops.append(f'["{mid}",{base_z}]')
    items.append('{"id":"f1","title":"一楼箱","categoryId":"chest","pos":[920,1020]}')
    stops.append('["f1",32100]')
    items.append('{"id":"f2","title":"二楼阳台箱","categoryId":"chest","pos":[920,1050]}')
    stops.append('["f2",32700]')

    (pack_dir / "data.js").write_text(f'const markersData = [{",".join(items)}];', encoding="utf-8")
    (pack_dir / "surface-routes.js").write_text(
        f'const SURFACE_ROUTES = {{"坡地": [{{"pin":"p0","z":32000,"stops":[{",".join(stops)}]}}]}};',
        encoding="utf-8",
    )
    loaded = {m.id: m for m in load_external_markers(inspect_external_map_pack(pack_dir), map_height=4096)}
    # 二楼阳台 f2 绝不能被坡度误标成「低处/下方 ↓」，反而应识别出比近旁 f1 高出一层楼
    assert loaded["f2"].elevation_tag == "高处/楼上 ↑"
    assert loaded["f1"].elevation_tag == ""


def test_full_metadata_routes_indoor_and_security(tmp_path: Path):
    from svhp.copilot.map_radar import (
        get_marker_guide_hint,
        get_marker_short_badge,
        load_external_map_bundle,
        resolve_pack_asset_path,
    )

    pack_dir = tmp_path / "ext_full"
    (pack_dir / "assets" / "icons").mkdir(parents=True)
    (pack_dir / "assets" / "floors").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    icon_file = pack_dir / "assets" / "icons" / "chest_safe.svg"
    icon_file.write_text("<svg></svg>", encoding="utf-8")
    floor_file = pack_dir / "assets" / "floors" / "f1.webp"
    floor_file.write_bytes(b"RIFF")

    data_js = """
const REWARD_TEMPLATES = {
  "chest_sky": [{"name": "测试代币", "count": 50}]
};
const categories = [
  {"id": "chest", "name": "宝箱", "icon": "./assets/icons/chest.svg", "items": [
    {"id": "chest_safe", "name": "保险箱", "icon": "./assets/icons/chest_safe.svg", "color": "#FFC107", "markerSize": 45, "visible": true},
    {"id": "chest_sky", "name": "高空箱", "icon": "./assets/icons/chest_sky.svg", "color": "#FFD54F", "markerSize": 45, "visible": true}
  ]},
  {"id": "explore", "name": "探索", "icon": "./assets/icons/explore.svg", "items": [
    {"id": "explore_grid", "name": "电路机关", "icon": "./assets/icons/grid.svg", "visible": true},
    {"id": "explore_boss", "name": "强敌挑战", "icon": "./assets/icons/boss.svg", "visible": true}
  ]}
];
const markersData = [
  {
    "id": "M1",
    "title": "加密保险箱",
    "categoryId": "chest",
    "itemId": "chest_safe",
    "region": "测试街区",
    "objective": "找出三位密码",
    "rewardNote": "附赠线索",
    "rewards": [{"name": "测试晶体", "count": 10}],
    "pos": [1000.0, 2000.0],
    "range": [[980.0, 1980.0], [1020.0, 2040.0]]
  },
  {
    "id": "M2",
    "title": "屋顶气球箱",
    "categoryId": "chest",
    "itemId": "chest_sky",
    "pos": [1100.0, 2100.0]
  },
  {
    "id": "M3",
    "title": "地下机关",
    "categoryId": "explore",
    "itemId": "explore_grid",
    "pos": [1200.0, 2200.0],
    "indoor": {"s": "sc_1", "f": "f1", "x": 320.5, "y": 480.25}
  },
  {
    "id": "M4",
    "title": "街头强敌",
    "categoryId": "explore",
    "itemId": "explore_boss",
    "pos": [1300.0, 2300.0]
  }
];
"""
    routes_js = """
const SURFACE_ROUTES = {
  "测试街区": [
    {"pin": "TP01", "z": 30000, "stops": [["M1", 30010], ["INVALID_ID", 30020], ["M2", 30030]]}
  ]
};
"""
    indoor_js = """
window.INDOOR = {
  "scenes": [
    {
      "id": "sc_1",
      "name": "测试下水道",
      "floors": [
        {"id": "f1", "label": "地下一层", "img": "./assets/floors/f1.webp", "w": 1024, "h": 1024, "box": [10, 20, 900, 800]},
        {"id": "f_evil", "label": "越界层", "img": "../../evil.webp", "w": 512, "h": 512, "box": [0, 0, 512, 512]}
      ],
      "entries": [
        {"id": "E1", "pos": [1200.0, 2200.0], "img": "../../evil.webp"}
      ]
    }
  ]
};
"""
    (pack_dir / "data.js").write_text(data_js, encoding="utf-8")
    (pack_dir / "surface-routes.js").write_text(routes_js, encoding="utf-8")
    (pack_dir / "indoor-data.js").write_text(indoor_js, encoding="utf-8")

    pack = inspect_external_map_pack(pack_dir)
    markers, meta = load_external_map_bundle(pack, map_height=4096)
    by_id = {m.id: m for m in markers}

    assert len(meta.categories) == 2
    assert len(meta.subcat_map) == 4
    assert by_id["M1"].item_name == "保险箱"
    assert by_id["M1"].icon_rel == "./assets/icons/chest_safe.svg"
    assert by_id["M1"].region == "测试街区"
    assert by_id["M1"].objective == "找出三位密码"
    assert by_id["M1"].reward_note == "附赠线索"
    assert by_id["M1"].rewards == (("测试晶体", 10),)
    assert by_id["M1"].range_box == ((1980.0, 4096.0 - 1020.0), (2040.0, 4096.0 - 980.0))

    # M2 缺失 rewards 时自动回退到 REWARD_TEMPLATES[item_id]
    assert by_id["M2"].rewards == (("测试代币", 50),)

    # M3 室内字典解析
    assert by_id["M3"].indoor is True
    assert by_id["M3"].indoor_scene_id == "sc_1"
    assert by_id["M3"].indoor_floor_id == "f1"
    assert by_id["M3"].indoor_xy == (320.5, 480.25)

    # 机制徽章与寻宝提示
    assert get_marker_guide_hint(by_id["M1"])[0] == "锁箱/密码"
    assert get_marker_guide_hint(by_id["M2"])[0] == "高空/节庆"
    assert get_marker_guide_hint(by_id["M3"])[0] == "机关解谜"
    assert get_marker_guide_hint(by_id["M4"])[0] == "战斗解锁"
    assert get_marker_short_badge(by_id["M3"]) == "电网"
    assert get_marker_short_badge(by_id["M4"]) == "强敌"

    # 路线过滤无效点位 ID
    assert len(meta.routes) == 1
    assert meta.routes[0].route_id == "测试街区#1"
    assert meta.routes[0].pin_id == "TP01"
    assert meta.routes[0].stop_ids == ("M1", "M2")

    # 室内场景与越界路径拦截
    assert len(meta.indoor_scenes) == 1
    floors = {f.id: f for f in meta.indoor_scenes[0].floors}
    assert floors["f1"].img_rel == "./assets/floors/f1.webp"
    assert floors["f_evil"].img_rel == ""
    assert meta.indoor_scenes[0].entries[0].image_rel == ""
    assert resolve_pack_asset_path(pack, "./assets/icons/chest_safe.svg") == icon_file.resolve()
    assert resolve_pack_asset_path(pack, "./assets/floors/f1.webp") == floor_file.resolve()
    assert resolve_pack_asset_path(pack, "../../secret.webp") is None


def test_collection_progress_skip_notes_and_compat_import_export(tmp_path: Path):
    import json

    # 1. 向后兼容旧版 JSON（无 skipped / notes 字段）
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text('{"collected": ["a", "b"], "history": ["a", "b"]}', encoding="utf-8")
    p = CollectionProgress.load_json(legacy_path)
    assert p.collected == {"a", "b"}
    assert p.skipped == set()
    assert p.notes == {}

    # 2. 暂跳过与个人备注
    assert p.toggle_skip("c") is True
    assert "c" in p.skipped
    p.set_note("c", "缺前置钥匙")
    assert p.notes["c"] == "缺前置钥匙"
    p.set_note("c", "   ")
    assert "c" not in p.notes
    p.set_note("d", "二楼窗台")
    # 标记 c 为已收集时自动移出 skipped
    assert p.mark_collected("c") is True
    assert "c" not in p.skipped

    # 3. 两种导出格式
    svhp_exp = p.export_compat_dict(fmt="svhp")
    assert set(svhp_exp["collected"]) == {"a", "b", "c"}
    assert svhp_exp["notes"] == {"d": "二楼窗台"}
    flat_exp = p.export_compat_dict(["a", "b", "c", "e"], fmt="flat")
    assert flat_exp == {"a": True, "b": True, "c": True, "e": False}

    # 4. 导入外部网页扁平字典（含 UTF-8 BOM），合并模式
    flat_file = tmp_path / "flat_bom.json"
    flat_file.write_text(json.dumps({"b": True, "x": True, "y": False}), encoding="utf-8-sig")
    added, total = p.import_progress_json(flat_file, mode="merge")
    assert added == 1 and total == 4
    assert p.collected == {"a", "b", "c", "x"}

    # 5. 导入外层包裹 {progress, notes}，覆盖模式
    wrap_file = tmp_path / "wrap.json"
    wrap_file.write_text(
        json.dumps({"progress": {"m1": True, "m2": False}, "notes": {"m1": "从桥底进"}}),
        encoding="utf-8-sig",
    )
    added2, total2 = p.import_progress_json(wrap_file, mode="replace")
    assert added2 == 1 and total2 == 1
    assert p.collected == {"m1"}
    assert p.notes == {"m1": "从桥底进"}

    # 6. 导入纯 ID 数组
    arr_file = tmp_path / "arr.json"
    arr_file.write_text('["z1", "z2"]', encoding="utf-8-sig")
    added3, total3 = p.import_progress_json(arr_file, mode="merge")
    assert added3 == 2 and total3 == 3
    assert {"m1", "z1", "z2"} == p.collected


def test_tiered_auto_collect_skip_protection_and_route_advance():
    from svhp.copilot.map_radar import (
        SurfaceRoute,
        detect_interact_prompt,
        get_auto_collect_tier,
        get_interact_words_for_tier,
        next_route_stop,
        pick_auto_collect_candidate,
        pick_next_target_after_collect,
    )
    from svhp.vision import OcrBox

    class _MockOcr:
        def __init__(self, text: str) -> None:
            self.text = text

        def read(self, _img, *, roi=None):
            return [OcrBox(self.text, 0.99, ((1000, 550), (1120, 550), (1120, 575), (1000, 575)))]

    pose = RadarPose(100.0, 100.0, 0.0, 0.95, "track")
    chest = MapMarker("ch1", "宝箱", 150.0, 100.0, category="chest", item_id="chest_white")          # dist=50 (Tier 1 <=55)
    collect = MapMarker("co1", "纸页", 138.0, 100.0, category="collect", item_id="gather_paper")     # dist=38 (Tier 2 <=40)
    collect_far = MapMarker("co2", "远纸页", 145.0, 100.0, category="collect", item_id="gather_paper")  # dist=45 (Tier 2 >40!)
    pkg = MapMarker("pk1", "遗失包裹", 130.0, 100.0, category="explore", item_id="explore_LostPackage")  # dist=30 (Tier 2 <=40)
    puzzle = MapMarker("pz1", "电路机关", 102.0, 100.0, category="explore", item_id="explore_grid")  # dist=2 (Tier 3 永不自动!)
    boss = MapMarker("bs1", "强敌挑战", 101.0, 100.0, category="explore", item_id="explore_boss")    # dist=1 (Tier 3 永不自动!)

    assert get_auto_collect_tier(chest) == 1
    assert get_auto_collect_tier(collect) == 2
    assert get_auto_collect_tier(pkg) == 2
    assert get_auto_collect_tier(puzzle) == 3
    assert get_auto_collect_tier(boss) == 3
    assert get_interact_words_for_tier(3) == ()

    # 解谜/战斗类即便距离极近（1~2px）也绝不命中自动勾销，即使被设为 target_id 也不命中
    assert pick_auto_collect_candidate(pose, [puzzle, boss], set(), target_id="pz1") is None
    # Tier 2 超过 40px 绝不命中
    assert pick_auto_collect_candidate(pose, [collect_far, puzzle, boss], set()) is None
    # Tier 2 <= 40px 正常命中（优先于更近的 Tier 3）
    hit_t2 = pick_auto_collect_candidate(pose, [puzzle, boss, pkg, collect], set())
    assert hit_t2 is not None and hit_t2[0].id == "pk1"
    # 交互词分流验证
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert detect_interact_prompt(blank, _MockOcr("拾取"), get_interact_words_for_tier(2)) is True
    assert detect_interact_prompt(blank, _MockOcr("拾取"), get_interact_words_for_tier(1)) is False
    # 暂跳过点位保护：跳过 pk1 与 ch1 后选 co1；当 ch1（50px）与 co1（38px）同时在场时宝箱加权优先
    hit_skip_chest = pick_auto_collect_candidate(pose, [pkg, collect, chest], set(), skipped_ids={"pk1", "ch1"})
    assert hit_skip_chest is not None and hit_skip_chest[0].id == "co1"
    hit_prefer_chest = pick_auto_collect_candidate(pose, [pkg, collect, chest], set(), skipped_ids={"pk1"})
    assert hit_prefer_chest is not None and hit_prefer_chest[0].id == "ch1"
    assert pick_auto_collect_candidate(pose, [pkg, collect], set(), skipped_ids={"pk1", "co1"}) is None
    # 即使 target_id 是已跳过点位也不会被自动勾销
    assert pick_auto_collect_candidate(pose, [chest], set(), target_id="ch1", skipped_ids={"ch1"}) is None

    # 路线自动推进与回绕（忽略已收集与已跳过）
    route = SurfaceRoute("测试区#1", "测试区", 1, "TP1", ("pk1", "co1", "ch1", "co2"))
    assert next_route_stop(route, {"co1"}, skipped_ids={"ch1"}, after_id="co1") == "co2"
    assert next_route_stop(route, {"co1", "co2"}, skipped_ids={"ch1"}, after_id="co2") == "pk1"
    assert next_route_stop(route, {"pk1", "co1", "co2"}, skipped_ids={"ch1"}) is None

    nxt = pick_next_target_after_collect(
        "co1",
        [pkg, collect, chest, collect_far],
        {"co1"},
        skipped_ids={"ch1"},
        route=route,
        pose=pose,
    )
    assert nxt is not None and nxt.id == "co2"

    # 无路线时按最近距离推荐未收集未跳过点位
    nxt_near = pick_next_target_after_collect(
        "pk1",
        [pkg, collect, chest, collect_far],
        {"pk1"},
        skipped_ids={"co1"},
        route=None,
        pose=pose,
    )
    assert nxt_near is not None and nxt_near.id == "co2"


def test_upgraded_bigmap_and_overlay_sync_offscreen(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.copilot.big_map import create_big_map_window
    from svhp.copilot.map_radar import (
        CategoryMeta,
        ExternalMapMeta,
        IndoorFloor,
        IndoorScene,
        SubCategoryMeta,
        SurfaceRoute,
    )

    pack_dir = tmp_path / "ext_ui"
    (pack_dir / "assets" / "icons").mkdir(parents=True)
    (pack_dir / "assets" / "floors").mkdir(parents=True)
    (pack_dir / "assets" / "screenshots").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    (pack_dir / "assets" / "icons" / "safe.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><circle cx="12" cy="12" r="10" fill="#ffaa00"/></svg>',
        encoding="utf-8",
    )
    cv2.imwrite(str(pack_dir / "assets" / "floors" / "f1.png"), np.full((256, 256, 3), (30, 40, 60), dtype=np.uint8))
    cv2.imwrite(str(pack_dir / "assets" / "screenshots" / "s1.png"), np.full((60, 80, 3), (60, 140, 200), dtype=np.uint8))
    pack = inspect_external_map_pack(pack_dir)

    world = _make_synthetic_world(500)
    markers = [
        MapMarker(
            "m1",
            "加密保险箱",
            220.0,
            220.0,
            category="chest",
            item_id="chest_safe",
            item_name="保险箱",
            icon_rel="./assets/icons/safe.svg",
            region="测试区",
            image_rel="./assets/screenshots/s1.png",
            objective="解开转盘",
            rewards=(("测试晶体", 10),),
            range_box=((200.0, 200.0), (240.0, 240.0)),
            note="原生备注",
        ),
        MapMarker(
            "m2",
            "街角宝箱",
            290.0,
            240.0,
            category="chest",
            item_id="chest_white",
            item_name="基础宝箱",
            region="测试区",
        ),
        MapMarker(
            "m3",
            "地下机关",
            100.0,
            100.0,
            category="explore",
            item_id="explore_grid",
            item_name="电路机关",
            indoor=True,
            indoor_scene_id="sc_1",
            indoor_floor_id="f1",
            indoor_xy=(120.0, 130.0),
            elevation_tag="室内/地下",
        ),
    ]
    meta = ExternalMapMeta(
        categories=(
            CategoryMeta("chest", "宝箱", items=(
                SubCategoryMeta("chest_safe", "保险箱", "./assets/icons/safe.svg"),
                SubCategoryMeta("chest_white", "基础宝箱"),
            )),
            CategoryMeta("explore", "探索", items=(
                SubCategoryMeta("explore_grid", "电路机关"),
            )),
        ),
        subcat_map={
            "chest_safe": SubCategoryMeta("chest_safe", "保险箱", "./assets/icons/safe.svg"),
            "chest_white": SubCategoryMeta("chest_white", "基础宝箱"),
            "explore_grid": SubCategoryMeta("explore_grid", "电路机关"),
        },
        routes=(SurfaceRoute("测试区#1", "测试区", 1, "TP1", ("m1", "m2")),),
        indoor_scenes=(
            IndoorScene("sc_1", "测试下水道", (IndoorFloor("f1", "地下一层", "./assets/floors/f1.png", 256, 256, (0, 0, 256, 256)),)),
        ),
    )

    saved_notes: list[tuple[str, str]] = []
    skipped_log: list[str] = []
    collected_next_log: list[str] = []
    routes_log: list[SurfaceRoute | None] = []
    filter_log: list[tuple[set[str], set[str] | None, bool, bool]] = []

    app = QApplication.instance() or QApplication([])
    bm = create_big_map_window(
        on_toggle_skip=skipped_log.append,
        on_save_note=lambda mid, txt: saved_notes.append((mid, txt)),
        on_route_changed=routes_log.append,
        on_collect_and_next=collected_next_log.append,
        on_filter_changed=lambda c, s, hs, sy: filter_log.append((c, s, hs, sy)),
    )
    ov = create_radar_overlay()
    try:
        bm.set_data(pack, world, markers, meta)
        bm.update_state(RadarPose(210.0, 220.0, 0.0, 0.9, "track"), set(), "m1", skipped=set(), notes={})
        # 验证树进度文案与搜索过滤
        bm.edit_search.setText("保险箱")
        assert bm.list_search.count() == 1
        bm._pick_first_search_result()
        assert bm._selected is not None and bm._selected.id == "m1"
        assert "锁箱/密码" in bm.lbl_badges.text()
        assert "解开转盘" in bm.lbl_objective.text()
        assert "测试晶体" in bm.lbl_rewards.text()

        # 验证个人备注保存 & 暂跳过 & 收藏并跳下一站
        bm.edit_user_note.setPlainText("密码347")
        bm._commit_user_note()
        assert saved_notes == [("m1", "密码347")]
        bm._toggle_selected_skip()
        assert skipped_log == ["m1"]
        bm._collect_selected_and_next()
        assert collected_next_log == ["m1"]

        # 验证推荐路线启用与左侧折叠
        bm.combo_route.setCurrentIndex(1)
        assert routes_log and routes_log[-1] is not None and routes_log[-1].route_id == "测试区#1"
        bm.btn_toggle_left.setChecked(True)
        assert bm.left_panel.isHidden() is True
        bm.btn_toggle_left.setChecked(False)
        assert bm.left_panel.isHidden() is False

        # 验证室内楼层切换懒加载与返回地表
        bm.combo_scene.setCurrentIndex(1)
        assert bm.canvas.is_indoor_mode is True
        assert bm.floor_bar.isHidden() is False
        bm.canvas.repaint()
        bm.combo_scene.setCurrentIndex(0)
        assert bm.canvas.is_indoor_mode is False
        bm.canvas.repaint()

        # 验证小雷达同步筛选与个人备注优先绘制
        ov.set_world_map(world)
        ov.set_markers(markers)
        ov.set_external_pack(pack)
        ov.set_filter_sync({"chest"}, {"chest_safe"}, hide_skipped=True)
        ov.resize(272, 520)
        ov.update_state(
            RadarPose(210.0, 220.0, 0.0, 0.9, "track"),
            None,
            set(),
            tracking_ok=True,
            skipped_ids=set(),
            user_notes={"m1": "密码347"},
        )
        assert ov.has_active_preview() is True
        ov.repaint()
        # 若 m1 被暂跳过且 hide_skipped=True 且非 target_id，则不再出现在默认预览中
        ov.set_target_marker(None)
        ov.set_skipped_ids({"m1"})
        assert ov.has_active_preview() is False
        app.processEvents()
    finally:
        bm.close()
        ov.close()
        app.processEvents()


def test_puzzle_guides_explore_preview_and_guide_dialog(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.copilot.big_map import create_big_map_window
    from svhp.copilot.map_radar import pick_preview_marker
    from svhp.copilot.puzzle_guides import (
        create_guide_dialog,
        get_marker_radar_kind,
        get_puzzle_guide,
        list_all_guides,
    )

    all_guides = list_all_guides()
    all_ids = {g.item_id for g in all_guides}
    for required_id in (
        "chest_white", "Chest_Medium", "chest_gold", "chest_safe", "MailBox", "chest_sky",
        "explore_boss", "explore_pin", "explore_danger", "explore_suspect", "explore_rescue",
        "explore_nightmare", "explore_crisis", "explore_erosion", "explore_grid", "explore_scene",
        "explore_repair", "explore_wallgame", "explore_restart", "explore_calibrate",
        "explore_cat", "explore_cell", "explore_LostPackage", "explore_rumor", "explore_doorlock",
    ):
        assert required_id in all_ids

    door = MapMarker(
        "d1", "误锁电门-测试", 122.0, 100.0,
        category="explore", item_id="explore_doorlock", image_rel="./assets/screenshots/d1.png",
    )
    boss = MapMarker(
        "b1", "强敌-测试", 140.0, 100.0,
        category="explore", item_id="explore_boss", image_rel="./assets/screenshots/d1.png",
    )
    chest = MapMarker(
        "c1", "宝箱-测试", 128.0, 100.0,
        category="chest", item_id="chest_white", image_rel="./assets/screenshots/d1.png",
    )
    assert get_marker_radar_kind(door) == "puzzle"
    assert get_marker_radar_kind(boss) == "combat"
    assert get_marker_radar_kind(chest) == "chest"
    g_door = get_puzzle_guide(door)
    assert g_door is not None and g_door.short_badge == "电门" and len(g_door.steps) >= 2

    # 默认 include_explore=False 不自动预览探索点；开启后 <=70px 自动预览电门
    pose = RadarPose(100.0, 100.0, 0.0, 0.9, "track")
    assert pick_preview_marker(pose, [door, boss], set(), threshold_px=70.0, include_explore=False) is None
    hit_door = pick_preview_marker(pose, [door, boss], set(), threshold_px=70.0, include_explore=True)
    assert hit_door is not None and hit_door[0].id == "d1"
    # 同距附近宝箱略优先（door=22px, chest=28px -> chest score=18 < 22）
    hit_chest = pick_preview_marker(pose, [door, chest], set(), threshold_px=70.0, include_explore=True)
    assert hit_chest is not None and hit_chest[0].id == "c1"
    # 平层优先：头顶屋顶 4px 的包裹（score=36）不应盖过眼前平层 25.6px 的墙壁游戏（score=25.6）
    roof_pkg = MapMarker(
        "lp", "高处包裹", 104.0, 100.0,
        category="explore", item_id="explore_LostPackage", elevation_tag="高处/屋顶 ↑", image_rel="./assets/screenshots/d1.png",
    )
    wall_game = MapMarker(
        "wg", "墙壁游戏", 125.6, 100.0,
        category="explore", item_id="explore_wallgame", elevation_tag="", image_rel="./assets/screenshots/d1.png",
    )
    hit_flat = pick_preview_marker(pose, [roof_pkg, wall_game], set(), threshold_px=70.0, include_explore=True)
    assert hit_flat is not None and hit_flat[0].id == "wg"

    pack_dir = tmp_path / "ext_guide"
    (pack_dir / "assets" / "screenshots").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    cv2.imwrite(str(pack_dir / "assets" / "screenshots" / "d1.png"), np.full((60, 80, 3), (40, 80, 120), dtype=np.uint8))
    pack = inspect_external_map_pack(pack_dir)
    world = _make_synthetic_world(400)

    app = QApplication.instance() or QApplication([])
    bm = create_big_map_window()
    ov = create_radar_overlay()
    dlg = create_guide_dialog(bm, initial_item_id="explore_doorlock")
    try:
        bm.set_data(pack, world, [door, boss, chest])
        bm._on_marker_picked(door)
        assert "解法速查" in bm.lbl_hint.text()
        assert "1." in bm.lbl_hint.text()
        bm.open_guide_dialog()
        assert bm._guide_dlg is not None
        bm._guide_dlg.close()

        ov.set_world_map(world)
        ov.set_markers([door, boss, chest])
        ov.set_external_pack(pack)
        ov.resize(272, 540)
        ov.update_state(pose, None, set(), tracking_ok=True)
        assert ov.has_active_preview() is True
        ov.repaint()
        app.processEvents()
    finally:
        dlg.close()
        bm.close()
        ov.close()
        app.processEvents()


def test_i18n_regions_quest_future_category_and_pack_signature(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.copilot.big_map import create_big_map_window
    from svhp.copilot.map_radar import compute_pack_signature, load_external_map_bundle
    from svhp.copilot.puzzle_guides import get_marker_radar_kind, get_puzzle_guide

    pack_dir = tmp_path / "ext_vnext"
    (pack_dir / "assets").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")

    data_js = """
const categories = [
  {"id": "anecdote", "name": "轶闻任务", "items": [
    {"id": "anecdote_talk", "name": "人物对话", "color": "#d9b77e", "visible": false}
  ]},
  {"id": "v2_trial", "name": "新版试炼", "items": [
    {"id": "trial_puzzle_orb", "name": "光球机关", "color": "#44ddff", "visible": true}
  ]}
];
const DEFAULT_REGIONS = [
  {"id": "r1", "name": "合成新城", "points": [[1000, 1000], [1000, 1500], [1500, 1500], [1500, 1000]], "visible": true}
];
const markersData = [
  {
    "id": "AT01",
    "categoryId": "anecdote",
    "itemId": "anecdote_talk",
    "title": "夜半钟声",
    "name": "轶闻·夜半钟声",
    "pos": [1200, 1200],
    "objective": "challenge.bell",
    "provisional": true,
    "photoSoon": true,
    "note": "凌晨出现",
    "noteFace": "^_^",
    "anecdote": {
      "role": "quest.role.AT01",
      "entry": "quest.entry.AT01",
      "gate": "quest.gate.AT01",
      "hint": "quest.hint.AT01",
      "steps": ["quest.step.AT01.1"]
    }
  },
  {
    "id": "V2_1",
    "categoryId": "v2_trial",
    "itemId": "trial_puzzle_orb",
    "name": "新版试炼点",
    "pos": [1250, 1250]
  }
];
"""
    i18n_js = """
window.I18N = {
  "zh": {
    "challenge.bell": "敲响三处古钟解除封印。",
    "quest.role.AT01": "守钟人",
    "quest.entry.AT01": "钟楼广场",
    "quest.gate.AT01": "完成第一章",
    "quest.hint.AT01": "先与守钟人对话。",
    "quest.step.AT01.1": "收集三块铜片"
  }
};
"""
    indoor_js = """
window.INDOOR = {
  "scenes": [
    {
      "id": "sc_v2",
      "name": "合成密道",
      "floors": [{"id": "fl1", "label": "一层", "img": "", "w": 512, "h": 512, "box": [0, 0, 512, 512]}],
      "entries": [{"id": "EN1", "pos": [1300, 1300], "img": ""}]
    }
  ]
};
"""
    (pack_dir / "data.js").write_text(data_js, encoding="utf-8")
    (pack_dir / "i18n-data.js").write_text(i18n_js, encoding="utf-8")
    (pack_dir / "indoor-data.js").write_text(indoor_js, encoding="utf-8")

    pack = inspect_external_map_pack(pack_dir)
    markers, meta = load_external_map_bundle(pack, map_height=4096)
    by_id = {m.id: m for m in markers}

    # 1. DEFAULT_REGIONS 自动补全空 region
    assert len(meta.regions) == 1
    assert by_id["AT01"].region == "合成新城"
    assert by_id["V2_1"].region == "合成新城"

    # 2. i18n 自动翻译 objective 与 anecdote 结构化任务信息
    assert by_id["AT01"].objective == "敲响三处古钟解除封印。"
    assert by_id["AT01"].full_name == "轶闻·夜半钟声"
    assert by_id["AT01"].provisional is True and by_id["AT01"].photo_soon is True
    assert by_id["AT01"].note_face == "^_^"
    assert by_id["AT01"].quest_info is not None
    assert by_id["AT01"].quest_info.role == "守钟人"
    assert by_id["AT01"].quest_info.gate == "完成第一章"
    assert by_id["AT01"].quest_info.steps == ("收集三块铜片",)

    # 3. 未来新版本未知大类/子类自动归类、上色并生成兜底指引
    assert by_id["V2_1"].sub_color == "#44ddff"
    assert get_marker_radar_kind(by_id["V2_1"]) == "puzzle"
    g_v2 = get_puzzle_guide(by_id["V2_1"])
    assert g_v2 is not None and "光球机关" in g_v2.one_liner

    # 4. 文件变更指纹检测热重载
    sig0 = compute_pack_signature(pack)
    assert sig0 == meta.pack_signature
    (pack_dir / "data.js").write_text(data_js + "\n// updated", encoding="utf-8")
    assert compute_pack_signature(pack) != sig0

    # 5. 大地图动态显示第 7 大类、任务情报、待补截图提示、入口点击直达
    app = QApplication.instance() or QApplication([])
    bm = create_big_map_window()
    try:
        bm.set_data(pack, _make_synthetic_world(400), markers, meta)
        assert "v2_trial" in bm._cat_tree_items
        bm._on_marker_picked(by_id["AT01"])
        assert "坐标待复核" in bm.lbl_badges.text()
        assert "敲响三处古钟" in bm.lbl_objective.text()
        assert "守钟人" in bm.lbl_quest.text()
        assert "收集三块铜片" in bm.lbl_quest.text()
        assert "截图待补充" in bm.lbl_img.text()
        assert "^_^" in bm.lbl_note.text()
        assert bm.check_pack_updated() is True

        # 点击下水道/密道入口并一键切入
        bm._on_entry_picked(meta.indoor_scenes[0], meta.indoor_scenes[0].entries[0])
        assert bm.btn_enter_indoor.isHidden() is False
        bm._enter_selected_indoor_scene()
        assert bm.canvas.is_indoor_mode is True
    finally:
        bm.close()
        app.processEvents()


def test_format_distance_meters():
    from svhp.copilot.map_radar import format_distance_m

    assert format_distance_m(0.0) == "0.0m"
    assert format_distance_m(2.0) == "0.7m"
    assert format_distance_m(27.0) == "9.2m"
    assert format_distance_m(100.0) == "34m"


def test_indoor_transform_entry_preview_and_cross_floor_sync(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.copilot.big_map import create_big_map_window
    from svhp.copilot.map_radar import load_external_map_bundle, pick_nearby_indoor_entry

    pack_dir = tmp_path / "ext_indoor"
    (pack_dir / "assets" / "floors").mkdir(parents=True)
    (pack_dir / "assets" / "screenshots").mkdir(parents=True)
    (pack_dir / "assets" / "map.webp").write_bytes(b"RIFF")
    cv2.imwrite(str(pack_dir / "assets" / "floors" / "f1.png"), np.full((512, 512, 3), (30, 45, 65), dtype=np.uint8))
    cv2.imwrite(str(pack_dir / "assets" / "floors" / "f2.png"), np.full((512, 512, 3), (45, 35, 65), dtype=np.uint8))
    cv2.imwrite(str(pack_dir / "assets" / "screenshots" / "en1.png"), np.full((60, 80, 3), (40, 120, 180), dtype=np.uint8))

    # 精确线性映射：ix = 2*wx - 1800, iy = 2*(4096 - lat) - 1800
    data_js = """
const categories = [
  {"id": "chest", "name": "宝箱", "items": [{"id": "chest_white", "name": "基础宝箱"}]}
];
const markersData = [
  {"id": "I1", "categoryId": "chest", "itemId": "chest_white", "name": "一层箱1", "pos": [3096, 1000], "indoor": {"s": "sc1", "f": "f1", "x": 200, "y": 200}},
  {"id": "I2", "categoryId": "chest", "itemId": "chest_white", "name": "二层箱2", "pos": [2996, 1120], "indoor": {"s": "sc1", "f": "f2", "x": 440, "y": 400}}
];
"""
    indoor_js = """
window.INDOOR = {
  "scenes": [
    {
      "id": "sc1",
      "name": "合成下水道",
      "floors": [
        {"id": "f1", "label": "地下一层", "img": "./assets/floors/f1.png", "w": 512, "h": 512, "box": [0, 0, 512, 512]},
        {"id": "f2", "label": "地下二层", "img": "./assets/floors/f2.png", "w": 512, "h": 512, "box": [0, 0, 512, 512]}
      ],
      "entries": [
        {"id": "EN1", "pos": [3096, 980], "img": "./assets/screenshots/en1.png"}
      ]
    }
  ]
};
"""
    (pack_dir / "data.js").write_text(data_js, encoding="utf-8")
    (pack_dir / "indoor-data.js").write_text(indoor_js, encoding="utf-8")

    pack = inspect_external_map_pack(pack_dir)
    markers, meta = load_external_map_bundle(pack, map_height=4096)
    sc = meta.indoor_scenes[0]
    assert sc.transform is not None
    px, py = sc.transform.world_to_indoor(1000.0, 1000.0)
    assert abs(px - 200.0) < 0.01 and abs(py - 200.0) < 0.01

    # 靠近地表入口 20px 时返回剩余 2 点；全部收集完后返回 None
    pose_near = RadarPose(1000.0, 1000.0, 0.0, 0.9, "track")
    hit_en = pick_nearby_indoor_entry(pose_near, meta.indoor_scenes, markers, set(), threshold_px=75.0)
    assert hit_en is not None and hit_en[0].id == "sc1" and hit_en[3] == 2
    assert pick_nearby_indoor_entry(pose_near, meta.indoor_scenes, markers, {"I1", "I2"}, threshold_px=75.0) is None

    sync_calls: list[tuple[str | None, str | None]] = []
    collected: set[str] = set()
    app = QApplication.instance() or QApplication([])
    bm = create_big_map_window(
        on_toggle_collected=lambda mid: collected.add(mid),
        on_indoor_view_changed=lambda s, f: sync_calls.append((s.id if s else None, f.id if f else None)),
    )
    ov = create_radar_overlay()
    try:
        bm.set_data(pack, _make_synthetic_world(500), markers, meta)
        bm.update_state(pose_near, set(), None)
        bm.resize(1280, 760)
        bm.show()

        # 切入地下一层：按钮显示 (1) 并同步触发小雷达室内视图
        bm.combo_scene.setCurrentIndex(1)
        assert bm._floor_buttons[0].text() == "地下一层 (1)"
        assert bm._floor_buttons[1].text() == "地下二层 (1)"
        assert sync_calls[-1] == ("sc1", "f1")

        # 选中一层箱 I1 并「收集并跳下一站」：自动跨层切到地下二层 I2
        bm.focus_marker(markers[0])
        bm._collect_selected_and_next()
        assert "I1" in collected
        assert bm._selected is not None and bm._selected.id == "I2"
        assert sync_calls[-1] == ("sc1", "f2")

        # 室内点击出口卡片 -> 回到地表并居中到入口坐标
        bm._on_entry_picked(sc, sc.entries[0])
        assert "回到地表入口位置" in bm.btn_enter_indoor.text()
        bm._enter_selected_indoor_scene()
        assert bm.canvas.is_indoor_mode is False
        assert sync_calls[-1] == (None, None)

        # 小雷达地表靠近入口自动触发预览；切到室内楼层后正常绘制
        ov.set_world_map(_make_synthetic_world(500))
        ov.set_markers(markers)
        ov.set_external_pack(pack)
        ov.set_indoor_scenes(meta.indoor_scenes)
        ov.resize(272, 540)
        ov.update_state(pose_near, None, set(), tracking_ok=True)
        assert ov.has_active_preview() is True
        ov.grab()
        ov.set_indoor_view(sc, sc.floors[0])
        assert ov.is_indoor_view is True
        ov.grab()
    finally:
        bm.close()
        ov.close()
        app.processEvents()


def test_default_enabled_filters_respect_pack_visibility():
    from svhp.copilot.map_radar import CategoryMeta, ExternalMapMeta, SubCategoryMeta, default_enabled_filters

    meta = ExternalMapMeta(
        categories=(
            CategoryMeta("chest", "宝箱", items=(SubCategoryMeta("chest_white", "基础宝箱", visible=True),)),
            CategoryMeta("explore", "探索", items=(
                SubCategoryMeta("explore_grid", "故障电网", visible=True),
                SubCategoryMeta("explore_rumor", "坊间流言", visible=False),
            )),
            CategoryMeta("errand", "市民差事", items=(SubCategoryMeta("errand_talk", "人物对话", visible=False),)),
            CategoryMeta("anecdote", "轶闻任务", items=(SubCategoryMeta("anecdote_talk", "人物对话", visible=False),)),
            CategoryMeta("gather", "采集物", items=(SubCategoryMeta("gather_snail", "小罐螺", visible=True),)),
            CategoryMeta("collect", "收藏品", items=(SubCategoryMeta("gather_paper", "纸页", visible=True),)),
        )
    )
    cats, items = default_enabled_filters(meta)
    assert cats == {"chest", "explore", "collect"}
    assert items == {"chest_white", "explore_grid", "gather_paper"}
    assert "explore_rumor" not in items
    assert "errand_talk" not in items
    assert "anecdote_talk" not in items
    assert "gather_snail" not in items


def test_obtained_banner_auto_collects_tier3_puzzle_only():
    from svhp.copilot.map_radar import (
        ROI_OBTAINED_BANNER,
        detect_obtained_banner,
        pick_obtained_reward_candidate,
    )
    from svhp.vision import OcrBox

    class _MockObtainedOcr:
        def __init__(self, text: str) -> None:
            self.text = text

        def read(self, _img, *, roi=None):
            assert roi == ROI_OBTAINED_BANNER
            return [OcrBox(self.text, 0.986, ((920, 588), (1000, 588), (1000, 618), (920, 618)))]

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert detect_obtained_banner(blank, _MockObtainedOcr("已获得")) is True
    assert detect_obtained_banner(blank, _MockObtainedOcr("已获取")) is True
    assert detect_obtained_banner(blank, _MockObtainedOcr("开启宝箱")) is False

    pose = RadarPose(4497.0, 1271.0, -114.0, 0.95, "track")
    wg = MapMarker("wg1", "墙壁上的游戏-福荣区", 4506.0, 1271.0, category="explore", item_id="explore_wallgame")  # 9px 平层
    roof_wg = MapMarker("wg_r", "屋顶电网", 4499.0, 1271.0, category="explore", item_id="explore_grid", elevation_tag="高处/屋顶 ↑")
    chest = MapMarker("ch1", "宝箱", 4498.0, 1271.0, category="chest", item_id="chest_white")
    pkg = MapMarker("pk1", "包裹", 4498.0, 1271.0, category="explore", item_id="explore_LostPackage")

    # 仅匹配 Tier 3 explore（跳过宝箱与 Tier 2 包裹），且平层优先于头顶屋顶电网
    hit = pick_obtained_reward_candidate(pose, [chest, pkg, roof_wg, wg], set())
    assert hit is not None and hit[0].id == "wg1"
    # 暂跳过或已收集后不再命中
    assert pick_obtained_reward_candidate(pose, [wg], {"wg1"}) is None
    assert pick_obtained_reward_candidate(pose, [wg], set(), skipped_ids={"wg1"}) is None


def test_lost_package_pickup_toast_auto_collect():
    from svhp.copilot.map_radar import (
        ROI_PICKUP_TOAST,
        detect_lost_package_toast,
        pick_lost_package_candidate,
    )
    from svhp.vision import OcrBox

    class _MockToastOcr:
        def __init__(self, text: str, conf: float = 1.0):
            self.text = text
            self.conf = conf

        def read(self, _img, *, roi=None):
            assert roi == ROI_PICKUP_TOAST
            return [OcrBox(self.text, self.conf, ((1680, 398), (1750, 398), (1750, 418), (1680, 418)))]

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert detect_lost_package_toast(blank, _MockToastOcr("迷失包裹", 1.0)) is True
    assert detect_lost_package_toast(blank, _MockToastOcr("迷失包裹", 0.55)) is False
    assert detect_lost_package_toast(blank, _MockToastOcr("普通材料", 0.99)) is False

    markers = [
        MapMarker(id="lp_high", name="迷失包裹-屋顶", x=105, y=100, category="explore", item_id="explore_LostPackage", elevation_tag="高处/屋顶 ↑"),
        MapMarker(id="lp_flat", name="迷失包裹-临河区", x=120, y=100, category="explore", item_id="explore_LostPackage"),
        MapMarker(id="c1", name="普通宝箱", x=102, y=100, category="chest", item_id="chest_white"),
    ]
    # 平层优先，不会误选头顶屋顶的包裹或旁边的宝箱
    hit = pick_lost_package_candidate(RadarPose(100.0, 100.0, 0.0, 0.9, "track"), markers, set())
    assert hit is not None and hit[0].id == "lp_flat"
    # 超出 55px 不触发
    assert pick_lost_package_candidate(RadarPose(200.0, 100.0, 0.0, 0.9, "track"), markers, set()) is None
    # 暂跳过保护
    hit2 = pick_lost_package_candidate(RadarPose(100.0, 100.0, 0.0, 0.9, "track"), markers, set(), skipped_ids={"lp_flat"})
    assert hit2 is not None and hit2[0].id == "lp_high"


def test_load_external_map_bundle_supports_v103_table_compressed_markers(tmp_path):
    """兼容 Gucia-Library v1.0.3+ 列式表压缩 IIFE 格式的 markersData。"""
    from svhp.copilot.map_radar import ExternalMapPack, load_external_map_bundle

    assets = tmp_path / "assets"
    assets.mkdir(parents=True)
    map_file = assets / "map.webp"
    cv2.imwrite(str(map_file), np.zeros((100, 100, 3), dtype=np.uint8))

    data_js = (
        'const REWARD_TEMPLATES = {"chest_white":[{"name":"盎司","count":1000}]};\n'
        'const categories = [{"id":"chest","name":"宝箱","icon":"./assets/icons/char_chest.png","items":['
        '{"id":"chest_white","name":"基础宝箱","icon":"./assets/icons/chest_basic.svg","color":"#FFC107","markerSize":45,"visible":true}'
        ']},{"id":"collect","name":"收藏品","icon":"./assets/icons/char_collect.png","items":['
        '{"id":"collect_special","name":"特殊收藏品","icon":"./assets/icons/collect_special.svg","color":"#4CAF50","markerSize":45,"visible":true}'
        ']}];\n'
        'const markersData = ((tables) => {\n'
        '  const points = [];\n'
        '  for (const [fields, columns, records] of tables) {\n'
        '    for (const row of records) {\n'
        '      const point = {};\n'
        '      for (let i = 0; i < fields.length; i++) point[fields[i]] = row[columns[i]];\n'
        '      points[row[0]] = point;\n'
        '    }\n'
        '  }\n'
        '  return points;\n'
        '})([\n'
        '  [["id","categoryId","itemId","name","pos","collected","image"],[4,6,3,1,2,5,7],[\n'
        '    [1,"特殊收藏品-首冠区",[1500,2000],"collect_special","SP0901",false,"collect","./assets/screenshots/SP0901.webp"],\n'
        '    [0,"基础宝箱-临河区",[1000,3000],"chest_white","BC0401",false,"chest","./assets/screenshots/BC0401.webp"]\n'
        '  ]]\n'
        ']);\n'
        'const DEFAULT_REGIONS = [];\n'
    )
    (tmp_path / "data.js").write_text(data_js, encoding="utf-8")

    pack = ExternalMapPack(tmp_path, map_file, None, None)
    markers, meta = load_external_map_bundle(pack, map_height=4096)
    assert [m.id for m in markers] == ["BC0401", "SP0901"]
    assert markers[0].category == "chest" and markers[0].item_id == "chest_white"
    assert markers[0].x == 3000.0 and markers[0].y == 3096.0
    assert markers[0].rewards == (("盎司", 1000),)
    assert markers[1].category == "collect" and markers[1].item_id == "collect_special"
    assert len(meta.categories) == 2


def test_import_gucia_web_progress_with_dunder_notes_and_metadata(tmp_path: Path):
    """兼容 Gucia 离线网页导出的 __idScheme + {id: bool} + __notes 扁平 JSON（merge & replace）。"""
    import json

    from svhp.copilot.big_map import _format_import_result_message

    # 先模拟本地已有部分进度与备注
    p = CollectionProgress(
        collected={"BC0401"},
        notes={"BC0401": "本地旧备注", "LOCAL01": "保留的本地备注"},
    )
    gucia_payload = {
        "__idScheme": "gucia-v2",
        "__metaFlag": True,
        "__version": 1,
        "BC0401": True,
        "BC0402": True,
        "BC0403": False,
        "SP0901": True,
        "__notes": {
            "BC0402": "二楼窗台爬梯",
            "SP0901": "需先完成支线",
            "EMPTY01": "   ",
        },
        "notes": {
            "EX01": "兼容旧 notes 字段",
        },
    }
    gucia_file = tmp_path / "silver_palace_progress_2026.json"
    gucia_file.write_text(json.dumps(gucia_payload, ensure_ascii=False), encoding="utf-8-sig")

    # 1. merge 模式：保留原有收集和备注，跳过 __ 元数据键，合并 __notes 与 notes
    added, total = p.import_progress_json(gucia_file, mode="merge")
    assert added == 2 and total == 3
    assert p.collected == {"BC0401", "BC0402", "SP0901"}
    assert "__idScheme" not in p.collected
    assert "__metaFlag" not in p.collected
    assert "__version" not in p.collected
    assert p.notes == {
        "BC0401": "本地旧备注",
        "LOCAL01": "保留的本地备注",
        "BC0402": "二楼窗台爬梯",
        "SP0901": "需先完成支线",
        "EX01": "兼容旧 notes 字段",
    }
    assert p.last_import_notes_count == 3

    # 重复合并同一文件：新增与合并备注均为 0，提示文案不啰嗦
    added_dup, total_dup = p.import_progress_json(gucia_file, mode="merge")
    assert added_dup == 0 and total_dup == 3
    assert p.last_import_notes_count == 0
    msg_no_note = _format_import_result_message("merge", added_dup, total_dup, p.last_import_notes_count)
    assert "备注" not in msg_no_note
    msg_with_note = _format_import_result_message("merge", 2, 3, 3)
    assert "新增已收集 2 项" in msg_with_note and "合并备注 3 条" in msg_with_note

    # 2. replace 模式：完全以导入文件为准（清除 LOCAL01 旧备注，不误收 __ 元数据）
    p.mark_collected("LOCAL99")
    added_rep, total_rep = p.import_progress_json(gucia_file, mode="replace")
    assert added_rep == 0 and total_rep == 3
    assert p.collected == {"BC0401", "BC0402", "SP0901"}
    assert p.notes == {
        "BC0402": "二楼窗台爬梯",
        "SP0901": "需先完成支线",
        "EX01": "兼容旧 notes 字段",
    }
    assert p.last_import_notes_count == 3
    msg_rep = _format_import_result_message("replace", 0, 3, 3)
    assert "导入备注 3 条" in msg_rep


def test_batch_collect_and_undo_preserves_existing_and_persists(tmp_path: Path):
    """批量标已收集不覆盖已有收集状态，整批撤销仅还原本次实际新增的点位，并正确持久化。"""
    prog_path = tmp_path / "radar_progress.json"
    p = CollectionProgress()
    p.mark_collected("pre1")
    p.toggle_skip("new2")

    # 批量传入包含 pre1（已收集）、new1、new2（暂跳过）、重复 new1
    added = p.mark_collected_batch(["pre1", "new1", "new2", "new1"])
    assert added == ["new1", "new2"]
    assert p.collected == {"pre1", "new1", "new2"}
    assert "new2" not in p.skipped
    assert p.undoable_batch_count == 2

    # 持久化与重载后依然可整批撤销
    p.save_json(prog_path)
    reloaded = CollectionProgress.load_json(prog_path)
    assert reloaded.collected == {"pre1", "new1", "new2"}
    assert reloaded.undoable_batch_count == 2

    # 若中间手工取消了 new1，整批撤销只还原仍在 collected 的 new2，且绝不误删 pre1
    reloaded.unmark_collected("new1")
    assert reloaded.undoable_batch_count == 1
    reverted = reloaded.undo_last_batch()
    assert reverted == ["new2"]
    assert reloaded.collected == {"pre1"}
    assert reloaded.undoable_batch_count == 0
    # 再次撤销返回空
    assert reloaded.undo_last_batch() == []
    assert reloaded.collected == {"pre1"}


def test_bigmap_batch_collect_filtered_and_undo_end_to_end_offscreen(tmp_path: Path):
    """离屏端到端验证大地图筛选范围批量标已收集、整批撤销、持久化、树计数、路线与小雷达同步。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.activities.base import ActivityHost
    from svhp.activities.map_radar.controller import MapRadarController
    from svhp.copilot.map_radar import (
        CategoryMeta,
        ExternalMapMeta,
        SubCategoryMeta,
        SurfaceRoute,
    )

    app = QApplication.instance() or QApplication([])
    logs: list[str] = []
    progress_path = tmp_path / "radar_progress.json"
    host = ActivityHost(log=lambda text, _lvl=20: logs.append(text), data_dir=tmp_path)
    ctrl = MapRadarController(host, progress_path=progress_path)

    markers = [
        MapMarker("a1", "甲区旧箱", 100.0, 100.0, category="chest", item_id="chest_white", region="甲区"),
        MapMarker("a2", "甲区新箱1", 120.0, 100.0, category="chest", item_id="chest_white", region="甲区"),
        MapMarker("a3", "甲区新箱2", 140.0, 100.0, category="chest", item_id="chest_white", region="甲区"),
        MapMarker("a_in", "甲区地下箱", 150.0, 100.0, category="chest", item_id="chest_white", region="甲区", indoor=True),
        MapMarker("a_exp", "甲区电网", 160.0, 100.0, category="explore", item_id="explore_grid", region="甲区"),
        MapMarker("b1", "乙区宝箱", 300.0, 300.0, category="chest", item_id="chest_white", region="乙区"),
    ]
    meta = ExternalMapMeta(
        categories=(
            CategoryMeta("chest", "宝箱", items=(SubCategoryMeta("chest_white", "基础宝箱", visible=True),)),
            CategoryMeta("explore", "探索", items=(SubCategoryMeta("explore_grid", "故障电网", visible=True),)),
        ),
        subcat_map={
            "chest_white": SubCategoryMeta("chest_white", "基础宝箱", visible=True),
            "explore_grid": SubCategoryMeta("explore_grid", "故障电网", visible=True),
        },
        routes=(SurfaceRoute("甲区#1", "甲区", 1, "TP1", ("a1", "a2", "a3")),),
    )

    try:
        # 预设 a1 本来就已收集
        ctrl._radar_progress.mark_collected("a1")
        ctrl._radar_progress.save_json(progress_path)

        ov = create_radar_overlay()
        ctrl._radar_overlay = ov
        ctrl._apply_loaded_map_data(None, _make_synthetic_world(400), markers, meta)
        bm = ctrl._ensure_big_map()
        bm.set_data(None, _make_synthetic_world(400), markers, meta)
        ctrl._radar_target_id = "a2"
        ctrl._sync_radar_views()

        # 筛选：甲区 + 仅宝箱 + 隐藏室内（应精准命中未收集的 a2, a3，共 2 个）
        idx_a = bm.combo_region.findData("甲区")
        assert idx_a >= 0
        bm.combo_region.setCurrentIndex(idx_a)
        bm._select_chest_only()
        bm.cb_hide_indoor.setChecked(True)
        bm.combo_route.setCurrentIndex(1)

        targets = bm.get_filtered_uncollected_markers()
        assert [m.id for m in targets] == ["a2", "a3"]
        scope = bm.describe_current_filter_scope()
        assert "甲区" in scope and "宝箱" in scope

        # 执行批量标已收集（跳过模态框直接走主链路）
        added = bm.batch_collect_filtered(confirm=False)
        assert added == 2
        assert ctrl._radar_progress.collected == {"a1", "a2", "a3"}
        assert ov._collected == {"a1", "a2", "a3"}
        assert bm.btn_undo_batch.isEnabled() is True
        assert "(2)" in bm.btn_undo_batch.text()
        assert "3/5" in bm._cat_tree_items["chest"].text(0)
        assert "余0/3" in bm.combo_route.itemText(1)
        # 已持久化到 radar_progress.json
        disk_after_batch = CollectionProgress.load_json(progress_path)
        assert disk_after_batch.collected == {"a1", "a2", "a3"}
        assert disk_after_batch.undoable_batch_count == 2

        # 再点一次批量标记：当前筛选无未收集点位，温和返回 0
        assert bm.batch_collect_filtered(confirm=False) == 0
        assert "没有未收集点位" in bm.lbl_status.text()

        # 整批撤销：仅还原 a2, a3，保留原有 a1，并同步刷新大地图、路线、小雷达与磁盘
        reverted = bm.undo_last_batch_collect()
        assert reverted == 2
        assert ctrl._radar_progress.collected == {"a1"}
        assert ov._collected == {"a1"}
        assert bm.btn_undo_batch.isEnabled() is False
        assert "1/5" in bm._cat_tree_items["chest"].text(0)
        assert "余2/3" in bm.combo_route.itemText(1)
        disk_after_undo = CollectionProgress.load_json(progress_path)
        assert disk_after_undo.collected == {"a1"}
        assert disk_after_undo.undoable_batch_count == 0
    finally:
        ctrl.shutdown()
        app.processEvents()
