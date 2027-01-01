"""针对 3 项真实用户反馈的专项回归单元测试（红藤手牌自适应分割 / WGC 防闪退自愈 / F9 大地图图标优化）。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from svhp.activities.redvine.vision import _segment_white_cards
from svhp.capture import (
    MssClientSource,
    consume_wgc_crash_sentinel,
    is_wgc_auto_disabled,
    open_window_source,
    reset_wgc_crash_guard,
)
from svhp.copilot.big_map import compute_marker_badge_metrics, create_big_map_window
from svhp.copilot.map_radar import MapMarker
from svhp.gui.prefs import LauncherPrefs, load_launcher_prefs, normalize_capture_mode, save_launcher_prefs


def _build_hand_strip(bgr_color: tuple[int, int, int], count: int = 8) -> np.ndarray:
    """在标准 hand_area (261×1075) 内绘制 count 张连续竖牌，模拟不同亮度与护眼暖色温画面。"""
    img = np.full((261, 1075, 3), (24, 34, 28), dtype=np.uint8)
    card_w = 110
    start_x = 95
    for i in range(count):
        x0 = start_x + i * (card_w + 2)
        x1 = x0 + card_w
        img[65:238, x0:x1] = bgr_color
        # 中央深蓝花色小块
        img[130:178, x0 + 34:x0 + 76] = (170, 80, 40)
    return img


def test_redvine_hand_segmentation_handles_dim_and_warm_eye_care_screen():
    # 1) 偏暗画面（V≈168，旧阈值 V>=200 会识别为 0 张）
    dim_hand = _build_hand_strip((166, 168, 170), count=8)
    rects_dim = _segment_white_cards(dim_hand, expected_count=8)
    assert len(rects_dim) == 8

    # 2) Windows 夜间模式 / 护眼暖黄滤镜（偏黄 S≈78, V≈195，旧阈值 S<58 & V>=200 会全漏）
    warm_hand = _build_hand_strip((136, 174, 196), count=8)
    rects_warm = _segment_white_cards(warm_hand, expected_count=8)
    assert len(rects_warm) == 8

    # 3) 标准纯白牌保持精准
    std_hand = _build_hand_strip((242, 244, 246), count=8)
    rects_std = _segment_white_cards(std_hand, expected_count=8)
    assert len(rects_std) == 8


def test_wgc_crash_sentinel_auto_fallbacks_to_mss_and_persists_capture_mode(tmp_path: Path, monkeypatch):
    # 模拟上次 WGC 初始化/首帧原生闪退后遗留 inflight 哨兵
    inflight = tmp_path / ".wgc_probe_inflight"
    inflight.write_text("inflight", encoding="utf-8")

    assert consume_wgc_crash_sentinel(tmp_path) is True
    assert not inflight.exists()
    assert is_wgc_auto_disabled(tmp_path) is True

    # 再次打开捕获源时应直接降级为 MssClientSource，绝不再次调用高危 WgcWindowSource
    import svhp.capture as cap_mod

    monkeypatch.setattr(
        cap_mod,
        "WgcWindowSource",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("不应在已自动禁用时再次启动 WGC")),
    )
    src = open_window_source(12345, prefer="wgc", fallback_mss=True, guard_dir=tmp_path)
    assert isinstance(src, MssClientSource)

    reset_wgc_crash_guard(tmp_path)
    assert is_wgc_auto_disabled(tmp_path) is False

    # 验证 capture_mode 偏好持久化与非法值安全回退
    prefs_path = tmp_path / "launcher_prefs.json"
    save_launcher_prefs(LauncherPrefs(selected_steps=["stamina"], capture_mode="mss"), prefs_path)
    loaded = load_launcher_prefs(["stamina"], prefs_path)
    assert loaded.capture_mode == "mss"
    assert normalize_capture_mode("unknown") == "auto"


def test_big_map_icon_badge_metrics_and_offscreen_scale_control():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    # 尺寸显著放大且随倍率/缩放单调递增
    b_gather, i_gather = compute_marker_badge_metrics("gather", icon_scale=1.0, map_scale=0.55)
    b_chest, i_chest = compute_marker_badge_metrics("chest", icon_scale=1.0, map_scale=0.55)
    b_focus, _ = compute_marker_badge_metrics("chest", is_focus=True, icon_scale=1.0, map_scale=0.55)
    b_large, _ = compute_marker_badge_metrics("chest", icon_scale=1.5, map_scale=0.55)
    assert b_gather >= 24 and i_gather >= 15
    assert b_chest >= 30 and i_chest >= 19
    assert b_focus > b_chest
    assert b_large > b_chest

    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = create_big_map_window()
    try:
        assert hasattr(win, "combo_icon_scale")
        assert win.combo_icon_scale.count() == 4
        win.combo_icon_scale.setCurrentIndex(3)  # 超大
        assert win.canvas._icon_scale >= 1.45
        # 挂载测试点位并离屏渲染确认零异常
        win.canvas._markers = [
            MapMarker(id="m1", name="金宝箱", category="chest", x=1000.0, y=1000.0, item_id="chest_gold"),
            MapMarker(id="m2", name="采集点", category="gather", x=1100.0, y=1050.0, item_id="gather_1"),
        ]
        win.canvas.grab()
    finally:
        win.close()
