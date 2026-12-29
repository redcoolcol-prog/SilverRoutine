from __future__ import annotations

import logging
import os
from pathlib import Path

from svhp.gui.log_overlay import (
    FloatingLogOverlay,
    compute_log_overlay_geometry,
    filter_overlay_log,
)
from svhp.gui.prefs import (
    DEFAULT_LOG_OVERLAY_MODE,
    LOG_OVERLAY_MODES,
    LauncherPrefs,
    load_launcher_prefs,
    normalize_log_overlay_mode,
    save_launcher_prefs,
)


def test_filter_overlay_log_drops_low_level_input_noise_and_keeps_high_level_steps():
    # 底层键鼠坐标与视角位移必须彻底屏蔽
    assert filter_overlay_log("08:28:37 [实机] 视角移动 rel=(420, 0)") is None
    assert filter_overlay_log("08:28:53 [实机] 点击 退出 (conf=1.000) ref=(793, 1020) -> screen=(1113, 1250)") is None
    assert filter_overlay_log("08:28:51 [实机] 按键 F (hold=0.05s)") is None
    assert filter_overlay_log("08:29:15 [实机] 旅馆点击 ref=(114, 418) -> screen=(434, 648)") is None
    assert filter_overlay_log("08:29:15 [演练] 点击 确认 ref=(960, 540)") is None

    # 高层可读进度应保留并自动剥离冗长技术括号与分隔符
    e1 = filter_overlay_log("08:25:10 希尔伯特旅馆：门牌「战斗」已对准人物中轴（dx=0.021, target=0.46, y=0.22），直行 0.85s（第 2 步）")
    assert e1 is not None
    assert e1.timestamp == "08:25:10"
    assert "门牌「战斗」" in e1.message
    assert "dx=" not in e1.message and "target=" not in e1.message

    e2 = filter_overlay_log("08:28:55 === 希尔伯特旅馆 完成（用时 12 分 56 秒）：1 轮 ===", logging.INFO)
    assert e2 is not None and e2.tone == "accent" and "===" not in e2.message

    e3 = filter_overlay_log("08:29:25 检测到急停热键（F8），已中止任务", logging.WARNING)
    assert e3 is not None and e3.tone == "warn"


def test_compute_log_overlay_geometry_inside_and_outside_modes():
    # 1) 方案一（inside）：停靠游戏客户区右上中段低遮挡区（y >= 108 避开右上精力/按钮）
    x1, y1, w1, h1 = compute_log_overlay_geometry(
        (320, 230),
        (1920, 1080),
        mode="inside",
        window_rect=(320, 191, 2240, 1310),
        dpr=1.0,
        screen_rect=(0, 0, 2560, 1440),
    )
    assert 320 <= x1 and x1 + w1 <= 2240
    assert y1 >= 230 + 108

    # 2) 方案二（outside）：2K 屏居中开 1080p 窗口，上方有 191px 空白 -> 优先贴靠游戏窗口正上方外沿（零覆盖游戏像素！）
    x2, y2, w2, h2 = compute_log_overlay_geometry(
        (320, 230),
        (1920, 1080),
        mode="outside",
        window_rect=(320, 191, 2240, 1310),
        dpr=1.0,
        screen_rect=(0, 0, 2560, 1440),
    )
    assert y2 + h2 <= 191  # 物理完全在游戏窗口上方之外

    # 3) 方案二（outside）：上方贴顶无空间，但右侧有足够空白 -> 贴靠游戏窗口右侧外沿
    x3, y3, w3, h3 = compute_log_overlay_geometry(
        (0, 40),
        (1920, 1080),
        mode="outside",
        window_rect=(0, 1, 1920, 1120),
        dpr=1.0,
        screen_rect=(0, 0, 2560, 1440),
    )
    assert x3 >= 1920  # 物理完全在游戏窗口右侧之外

    # 4) 方案二（outside）：全屏无外沿空间 -> 自动平滑回落到方案一内角，绝不越界
    x4, y4, w4, h4 = compute_log_overlay_geometry(
        (0, 0),
        (1920, 1080),
        mode="outside",
        window_rect=(0, 0, 1920, 1080),
        dpr=1.0,
        screen_rect=(0, 0, 1920, 1080),
    )
    assert 0 <= x4 and x4 + w4 <= 1920 and y4 >= 108


def test_log_overlay_prefs_roundtrip_and_widget_render(tmp_path: Path):
    assert normalize_log_overlay_mode("outside") == "outside"
    assert normalize_log_overlay_mode("off") == "off"
    assert normalize_log_overlay_mode("bad_value") == DEFAULT_LOG_OVERLAY_MODE
    assert len(LOG_OVERLAY_MODES) == 3

    p = tmp_path / "launcher_prefs.json"
    prefs = LauncherPrefs(selected_steps=["mail"], log_overlay_mode="outside")
    save_launcher_prefs(prefs, p)
    loaded = load_launcher_prefs(["mail"], p)
    assert loaded.log_overlay_mode == "outside"

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    ov = FloatingLogOverlay(mode="inside")
    try:
        ov.start_session("希尔伯特旅馆")
        assert ov.push_log("08:25:01 [实机] 视角移动 rel=(240, 0)") is False
        assert ov.push_log("08:25:02 希尔伯特旅馆：进入自动战斗（1主控 + 协战大招）") is True
        assert ov.push_log("08:25:12 希尔伯特旅馆：礼宾卡选择 选中第 2 张卡") is True
        assert len(ov.entries) == 3

        canvas = QImage(ov.size(), QImage.Format.Format_ARGB32)
        canvas.fill(QColor(0, 0, 0, 0))
        ov.render(canvas)
        assert any(b != 0 for b in bytes(canvas.constBits()))

        ov.end_session(True, "希尔伯特旅馆完成：1 轮")
        ov.shutdown()
    finally:
        app.processEvents()


def test_launcher_window_log_overlay_combo_persists(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from svhp.gui import LauncherWindow

    prefs_path = tmp_path / "prefs.json"
    app = QApplication.instance() or QApplication([])
    win = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "daily_progress.json",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    try:
        assert win.combo_log_overlay.currentData() == "inside"
        assert win._log_overlay.mode == "inside"

        # 切换到方案二（outside）并确认实时生效且落盘
        idx_out = win.combo_log_overlay.findData("outside")
        assert idx_out >= 0
        win.combo_log_overlay.setCurrentIndex(idx_out)
        assert win._log_overlay.mode == "outside"

        reloaded = load_launcher_prefs(["stamina", "estate", "battle_pass", "todo"], prefs_path)
        assert reloaded.log_overlay_mode == "outside"

        # 推送噪音与高层日志验证联动过滤
        win._log_overlay.start_session("希尔伯特旅馆")
        win._append_log("08:30:01 [实机] 点击 登记入住 ref=(1600, 960) -> screen=(1920, 1190)")
        win._append_log("08:30:02 希尔伯特旅馆：正在挑选礼宾卡")
        assert any("挑选礼宾卡" in e.message for e in win._log_overlay.entries)
        assert not any("[实机]" in e.message for e in win._log_overlay.entries)
    finally:
        win.close()
        app.processEvents()
