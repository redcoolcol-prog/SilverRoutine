"""地图雷达穿透置顶小浮窗（PySide6-Essentials 原生绘制，绝不引入 WebEngine）。

特点：
- 默认停靠实拍黄金低遮挡区：右侧中段 x≈0.76~0.98, y≈0.18~0.60；
- 三态避让：仅大世界 hud 前台置顶展开；菜单/战斗/黑屏缩为极小胶囊或隐藏；切出游戏取消置顶；
- Win32 原生 WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOPMOST 实现真鼠标穿透；
- 预留热键：F10 勾选最近点位 / Ctrl+F10 撤销 / F11 切换穿透↔可交互 / F12 三态循环。
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from svhp.copilot.map_radar import (
    ExternalMapPack,
    IndoorEntry,
    IndoorFloor,
    IndoorScene,
    MapMarker,
    RadarPose,
    find_nearest_uncollected,
    format_distance_m,
    get_marker_short_badge,
    load_indoor_floor_rgb,
    pick_nearby_indoor_entry,
    pick_preview_marker,
    resolve_marker_image_path,
    resolve_pack_asset_path,
)
from svhp.copilot.puzzle_guides import get_marker_radar_kind, get_puzzle_guide

# 实拍黄金低遮挡区（1920×1080 归一化矩形）
OVERLAY_DOCK_RECT: tuple[float, float, float, float] = (0.76, 0.18, 0.98, 0.60)
OVERLAY_STATES: tuple[str, ...] = ("expanded", "capsule", "hidden")

# Win32 扩展窗口样式与 Z-Order 常量
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020


@dataclass(frozen=True)
class OverlayPolicyDecision:
    """三态避让策略输出。"""

    visible: bool
    compact: bool
    topmost: bool


def decide_overlay_state(
    user_mode: str,
    *,
    page: str,
    game_foreground: bool,
) -> OverlayPolicyDecision:
    """根据用户三态（F12）、当前游戏页面与窗口前台状态决定浮窗显隐/缩放/置顶。"""
    if user_mode == "hidden":
        return OverlayPolicyDecision(visible=False, compact=False, topmost=False)
    if not game_foreground:
        # 切出游戏自动取消置顶并淡出，避免遮挡桌面/浏览器
        return OverlayPolicyDecision(visible=False, compact=True, topmost=False)
    if user_mode == "capsule":
        return OverlayPolicyDecision(visible=True, compact=True, topmost=True)
    # expanded：仅大世界 hud 展开，菜单/战斗/黑屏自动缩为极小胶囊
    is_hud = page == "hud"
    return OverlayPolicyDecision(visible=True, compact=not is_hud, topmost=True)


def cycle_overlay_mode(current: str) -> str:
    """F12 三态循环：expanded -> capsule -> hidden -> expanded。"""
    try:
        idx = OVERLAY_STATES.index(current)
    except ValueError:
        return "expanded"
    return OVERLAY_STATES[(idx + 1) % len(OVERLAY_STATES)]


def ensure_win32_topmost(hwnd: int, *, frame_changed: bool = False) -> bool:
    """用 SetWindowPos(HWND_TOPMOST) 真正抬升并保活浮窗 Z 序（绝不抢焦点，防无边框游戏压盖）。"""
    if os.name != "nt" or not hwnd:
        return False
    import ctypes
    from ctypes import wintypes

    try:
        user32 = ctypes.windll.user32
        set_pos = user32.SetWindowPos
        set_pos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        set_pos.restype = wintypes.BOOL
        flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE
        if frame_changed:
            flags |= SWP_FRAMECHANGED
        return bool(set_pos(wintypes.HWND(int(hwnd)), wintypes.HWND(HWND_TOPMOST), 0, 0, 0, 0, flags))
    except Exception:
        return False


def apply_win32_clickthrough(hwnd: int, *, enabled: bool) -> bool:
    """为浮窗切换 Win32 鼠标穿透 + 不抢焦点 + 置顶扩展样式（64 位安全 ctypes 声明，并调用 SetWindowPos 生效）。"""
    if os.name != "nt" or not hwnd:
        return False
    import ctypes
    from ctypes import wintypes

    try:
        user32 = ctypes.windll.user32
        get_long = user32.GetWindowLongW
        get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        get_long.restype = ctypes.c_long
        set_long = user32.SetWindowLongW
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        set_long.restype = ctypes.c_long
        h = wintypes.HWND(int(hwnd))
        style = int(get_long(h, GWL_EXSTYLE))
        base = style | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOPMOST
        if enabled:
            new_style = base | WS_EX_TRANSPARENT
        else:
            new_style = base & ~WS_EX_TRANSPARENT
        set_long(h, GWL_EXSTYLE, ctypes.c_long(new_style))
        ensure_win32_topmost(int(hwnd), frame_changed=True)
        return True
    except Exception:
        return False


def compute_dock_geometry(
    client_origin: tuple[int, int],
    client_size: tuple[int, int],
    *,
    compact: bool = False,
    dpr: float = 1.0,
    screen_rect: tuple[int, int, int, int] | None = None,
    custom_origin_xy: tuple[int, int] | None = None,
    follow_game_window: bool = False,
    relative_offset_xy: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """根据游戏客户区物理坐标计算浮窗 Qt 逻辑屏幕矩形 (x, y, w, h)，自动适配 DPI、吸附跟随游戏窗口并防止越界裁切。"""
    scale = max(0.5, float(dpr))
    ox, oy = client_origin[0] / scale, client_origin[1] / scale
    cw, ch = client_size[0] / scale, client_size[1] / scale
    margin = 14.0

    # 紧凑比例停靠游戏客户区右侧黄金低遮挡区（避开右上图标栏与右下键位）
    full_w = int(round(max(240.0, min(300.0, cw * 0.205))))
    full_h = int(round(max(300.0, min(372.0, ch * 0.42))))
    use_default_dock = False
    if follow_game_window:
        if relative_offset_xy is not None:
            x0 = int(round(ox + float(relative_offset_xy[0])))
            y0 = int(round(oy + float(relative_offset_xy[1])))
        else:
            x0 = int(round(ox + cw - full_w - margin))
            y0 = int(round(oy + max(ch * 0.17, 110.0)))
            use_default_dock = True
    elif custom_origin_xy is not None:
        x0, y0 = int(custom_origin_xy[0]), int(custom_origin_xy[1])
    else:
        x0 = int(round(ox + cw - full_w - margin))
        y0 = int(round(oy + max(ch * 0.17, 110.0)))
        use_default_dock = True

    if compact:
        cap_w = min(190, full_w)
        cap_h = 36
        if use_default_dock:
            x0 = int(round(ox + cw - cap_w - margin))
        w, h = cap_w, cap_h
    else:
        w, h = full_w, full_h

    if screen_rect is not None:
        sx, sy, sw, sh = screen_rect
        x0 = max(sx + 4, min(sx + sw - w - 4, x0))
        y0 = max(sy + 4, min(sy + sh - h - 4, y0))
    return x0, y0, w, h


def is_vk_pressed(vk: int) -> bool:
    """纯只读 Win32 按键状态查询（绝不拦截或发输入给游戏）。"""
    if os.name != "nt":
        return False
    import ctypes

    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(int(vk)) & 0x8000)
    except Exception:
        return False


def create_radar_overlay(
    *,
    on_position_changed: Callable[[int, int], None] | None = None,
    on_action: Callable[[str, str | None], None] | None = None,
    on_view_radius_changed: Callable[[float], None] | None = None,
    on_opacity_changed: Callable[[float], None] | None = None,
):
    """懒加载创建原生 PySide6-Essentials 雷达小浮窗（无 WebEngine、不打开网页）。

    on_action(action, marker_id) 支持交互态快捷操作：
    - "lock": 切回鼠标穿透并锁定停靠
    - "select_target": 锁定/取消追踪点位（marker_id）
    - "collect": 立即勾销当前追踪/预览/最近点位（marker_id）
    - "undo": 撤销上一条勾选
    - "skip": 暂跳过当前点位（marker_id）
    - "next": 跳到路线或最近下一站
    - "bigmap": 打开/收起全城大地图
    - "toggle_indoor": 切换隐藏室内/地下
    - "reset_dock": 重置浮窗停靠位置
    """
    import cv2
    import numpy as np
    from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
    from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF
    from PySide6.QtWidgets import QMenu, QWidget

    _KIND_STYLES = {
        "chest": (QColor(255, 208, 72), QColor(60, 32, 0), 5.6),       # 宝箱：亮金菱形
        "puzzle": (QColor(92, 225, 255), QColor(12, 34, 46), 4.2),     # 机关解谜：电青方块
        "combat": (QColor(255, 118, 118), QColor(48, 12, 12), 4.6),    # 战斗解锁：绯红三角
        "search": (QColor(110, 232, 178), QColor(14, 34, 28), 3.5),    # 线索/搜寻/收藏：薄荷圆点
        "gather": (QColor(186, 196, 214), QColor(22, 26, 36), 2.2),    # 采集：浅灰微点
        "other": (QColor(168, 196, 240), QColor(20, 28, 40), 3.0),     # 其他：淡蓝圆点
    }

    class RadarOverlayWindow(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self._pose: RadarPose | None = None
            self._tracking_ok = False
            self._markers: list[MapMarker] = []
            self._marker_map: dict[str, MapMarker] = {}
            self._grid_cell: float = 256.0
            self._marker_grid: dict[tuple[int, int], list[MapMarker]] = {}
            self._filter_ver: int = 0
            self._rem_sc_cache: tuple[int, set[str]] | None = None
            self._paint_preview_cache: tuple[tuple, tuple[MapMarker, float] | None, tuple[IndoorScene, IndoorEntry, float, int] | None] | None = None
            self._paint_near_cache: tuple[tuple, list[tuple[MapMarker, float, float]]] | None = None
            self._indoor_scenes: tuple[IndoorScene, ...] = ()
            self._indoor_scene: IndoorScene | None = None
            self._indoor_floor: IndoorFloor | None = None
            self._indoor_unmapped: bool = False
            self._floor_rgb_cache: dict[str, np.ndarray | None] = {}
            self._collected: set[str] = set()
            self._skipped: set[str] = set()
            self._user_notes: dict[str, str] = {}
            self._sync_enabled_cats: set[str] | None = None
            self._sync_enabled_item_ids: set[str] | None = None
            self._hide_skipped: bool = False
            self._target_id: str | None = None
            self._pack: ExternalMapPack | None = None
            self._hide_indoor: bool = True
            self._preview_threshold_px: float = 70.0
            self._preview_marker_id: str | None = None
            self._preview_qimg: QImage | None = None
            self._world_rgb: np.ndarray | None = None
            self._cache_key: tuple[int, int, int, int, int] | None = None
            self._cache_img: QImage | None = None
            self._clickthrough = True
            self._compact = False
            self._mode = "expanded"
            self._base_height = 346
            self._opacity: float = 0.88
            self._view_radius_px: float = 340.0
            self._toast_name: str = ""
            self._toast_until_m: float = 0.0
            self._toast_timer = QTimer(self)
            self._toast_timer.setSingleShot(True)
            self._toast_timer.timeout.connect(self._clear_toast)
            self._dragging = False
            self._drag_moved = False
            self._drag_start_global = None
            self._drag_start_pos = None
            self._hotkey_labels: dict[str, str] = {
                "bigmap": "F9",
                "mark": "F10",
                "skip": "Shift+F10",
                "undo": "Ctrl+F10",
                "clickthrough": "F11",
                "overlay_mode": "F12",
                "floor_up": "Alt+PgUp",
                "floor_down": "Alt+PgDn",
            }
            self._continuous_clear: bool = True
            self._follow_game_window: bool = True
            self._action_rects: list[tuple[str, QRectF]] = []
            self._marker_hits: list[tuple[MapMarker, float, float, float]] = []
            self._row_hits: list[tuple[MapMarker, QRectF]] = []
            self._hover_action: str = ""
            self._hover_marker_id: str = ""
            self._radar_center_r: tuple[float, float, float] = (136.0, 132.0, 98.0)
            self._primary_action_marker_id: str | None = None
            self.setMouseTracking(True)
            self.setWindowFlags(
                Qt.WindowType.Tool
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            self.resize(272, 346)

        @property
        def clickthrough(self) -> bool:
            return self._clickthrough

        @property
        def mode(self) -> str:
            return self._mode

        @property
        def is_dragging(self) -> bool:
            return self._dragging

        @property
        def view_radius_px(self) -> float:
            return self._view_radius_px

        @property
        def overlay_opacity(self) -> float:
            return self._opacity

        def set_overlay_opacity(self, opacity: float) -> None:
            self._opacity = max(0.45, min(1.0, float(opacity)))
            self.update()

        def set_view_radius_px(self, radius_px: float) -> None:
            val = max(180.0, min(640.0, float(radius_px)))
            if abs(val - self._view_radius_px) > 1e-3:
                self._view_radius_px = val
                self._cache_key = None
                self._cache_img = None
                self.update()

        def show_collect_toast(self, marker_name: str, duration_s: float = 3.0, *, prefix: str = "✓ 已勾销") -> None:
            """在顶部短暂显示 3 秒「已勾销 / 已跳过」反馈条（平时零开销，单次定时器自动恢复）。"""
            name = str(marker_name or "").strip()
            if not name:
                return
            self._toast_name = name
            self._toast_prefix = str(prefix or "✓ 已勾销")
            dur = max(0.5, float(duration_s))
            self._toast_until_m = time.monotonic() + dur
            self._toast_timer.start(int(round(dur * 1000.0)))
            self.update()

        def _clear_toast(self) -> None:
            self._toast_name = ""
            self._toast_until_m = 0.0
            self.update()

        def set_hotkey_labels(self, labels: dict[str, str]) -> None:
            for k in ("bigmap", "mark", "skip", "undo", "clickthrough", "overlay_mode", "floor_up", "floor_down"):
                if k in labels and str(labels[k]).strip():
                    self._hotkey_labels[k] = str(labels[k]).strip()
            self.update()

        def set_continuous_clear(self, enabled: bool) -> None:
            self._continuous_clear = bool(enabled)
            self.update()

        def set_follow_game_window(self, enabled: bool) -> None:
            self._follow_game_window = bool(enabled)
            self.update()

        def active_toast_text(self) -> str:
            if not self._toast_name or time.monotonic() >= self._toast_until_m:
                return ""
            short = self._toast_name if len(self._toast_name) <= 10 else self._toast_name[:9] + "…"
            pfx = getattr(self, "_toast_prefix", "✓ 已勾销")
            if "跳过" in pfx:
                return f"{pfx} · {short}"
            undo_key = self._hotkey_labels.get("undo", "Ctrl+F10")
            return f"{pfx} · {short}（{undo_key} 撤销）"

        def _hit_interactive_target(self, pos: QPointF) -> tuple[str, str | None]:
            for act, rect in self._action_rects:
                if rect.contains(pos):
                    return act, self._primary_action_marker_id
            for m, mx, my, mr in reversed(self._marker_hits):
                if math.hypot(pos.x() - mx, pos.y() - my) <= max(9.0, mr + 4.0):
                    return "select_target", m.id
            for m, rect in self._row_hits:
                if rect.contains(pos):
                    return "select_target", m.id
            return "", None

        def _emit_action(self, action: str, marker_id: str | None = None) -> None:
            if action == "select_target" and marker_id:
                new_t = None if marker_id == self._target_id else marker_id
                self._target_id = new_t
                if on_action is not None:
                    on_action("select_target", new_t)
                self.update()
                return
            if on_action is not None:
                on_action(action, marker_id)

        def wheelEvent(self, event) -> None:  # noqa: N802
            if not self._clickthrough:
                cx, cy, rad = self._radar_center_r
                pos = event.position()
                if math.hypot(pos.x() - cx, pos.y() - cy) <= rad + 12.0:
                    delta = event.angleDelta().y()
                    step = -40.0 if delta > 0 else 40.0
                    new_r = max(180.0, min(640.0, self._view_radius_px + step))
                    if abs(new_r - self._view_radius_px) > 1e-3:
                        self.set_view_radius_px(new_r)
                        if on_view_radius_changed is not None:
                            on_view_radius_changed(new_r)
                    event.accept()
                    return
            super().wheelEvent(event)

        def contextMenuEvent(self, event) -> None:  # noqa: N802
            if self._clickthrough:
                return
            menu = QMenu(self)
            menu.setStyleSheet(
                "QMenu { background: #141822; color: #EFE7D4; border: 1px solid #C8A45B; padding: 4px; }"
                "QMenu::item { padding: 5px 14px; }"
                "QMenu::item:selected { background: #2D3B5E; color: #F4D47A; }"
            )
            a_bigmap = menu.addAction(f"打开全城大地图 / 定位目标（{self._hotkey_labels.get('bigmap', 'F9')}）")
            a_offline_web = menu.addAction("↗ 用浏览器打开本地离线地图")
            a_indoor = menu.addAction("切换：隐藏室内/地下" if not self._hide_indoor else "切换：显示室内/地下")
            a_cont = menu.addAction(f"{'✓ ' if self._continuous_clear else ''}连贯清图模式（勾销自动锁下一站）")
            a_follow = menu.addAction(f"{'✓ ' if self._follow_game_window else ''}吸附跟随游戏窗口")
            a_fl_up = menu.addAction(f"↑ 室内上一层 / 返回地表（{self._hotkey_labels.get('floor_up', 'Alt+PgUp')}）")
            a_fl_dn = menu.addAction(f"↓ 室内下一层 / 进入附近室内（{self._hotkey_labels.get('floor_down', 'Alt+PgDn')}）")
            m_rad = menu.addMenu("视野半径")
            r_acts = {
                m_rad.addAction("近距 75m (220px)"): 220.0,
                m_rad.addAction("标准 115m (340px)"): 340.0,
                m_rad.addAction("远距 175m (520px)"): 520.0,
            }
            m_op = menu.addMenu("浮窗透明度")
            o_acts = {
                m_op.addAction("60%"): 0.60,
                m_op.addAction("75%"): 0.75,
                m_op.addAction("90%"): 0.90,
                m_op.addAction("100%"): 1.00,
            }
            menu.addSeparator()
            a_reset = menu.addAction("↺ 重置默认停靠位置")
            a_lock = menu.addAction(f"🔒 锁定并恢复穿透（{self._hotkey_labels.get('clickthrough', 'F11')}）")
            chosen = menu.exec(event.globalPos())
            if chosen is None:
                return
            if chosen == a_bigmap:
                self._emit_action("bigmap")
            elif chosen == a_offline_web:
                self._emit_action("open_offline_web")
            elif chosen == a_indoor:
                self._emit_action("toggle_indoor")
            elif chosen == a_cont:
                self._emit_action("toggle_continuous")
            elif chosen == a_follow:
                self._emit_action("toggle_follow")
            elif chosen == a_fl_up:
                self._emit_action("floor_up")
            elif chosen == a_fl_dn:
                self._emit_action("floor_down")
            elif chosen == a_reset:
                self._emit_action("reset_dock")
            elif chosen == a_lock:
                self._emit_action("lock")
            elif chosen in r_acts:
                nv = r_acts[chosen]
                self.set_view_radius_px(nv)
                if on_view_radius_changed is not None:
                    on_view_radius_changed(nv)
            elif chosen in o_acts:
                ov = o_acts[chosen]
                self.set_overlay_opacity(ov)
                if on_opacity_changed is not None:
                    on_opacity_changed(ov)

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if not self._clickthrough and event.button() == Qt.MouseButton.LeftButton:
                act, mid = self._hit_interactive_target(event.position())
                if act:
                    self._emit_action(act, mid)
                    event.accept()
                    return
                self._dragging = True
                self._drag_moved = False
                self._drag_start_global = event.globalPosition().toPoint()
                self._drag_start_pos = self.pos()
                event.accept()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event) -> None:  # noqa: N802
            if self._dragging and not self._clickthrough and self._drag_start_global is not None and self._drag_start_pos is not None:
                delta = event.globalPosition().toPoint() - self._drag_start_global
                if not self._drag_moved and (abs(delta.x()) + abs(delta.y()) < 4):
                    event.accept()
                    return
                self._drag_moved = True
                target = self._drag_start_pos + delta
                self.move(target)
                event.accept()
                return
            if not self._clickthrough:
                act, mid = self._hit_interactive_target(event.position())
                new_h_act = act if act != "select_target" else ""
                new_h_mid = (mid or "") if act == "select_target" else ""
                if new_h_act != self._hover_action or new_h_mid != self._hover_marker_id:
                    self._hover_action = new_h_act
                    self._hover_marker_id = new_h_mid
                    self.setCursor(
                        Qt.CursorShape.PointingHandCursor
                        if (new_h_act or new_h_mid)
                        else Qt.CursorShape.OpenHandCursor
                    )
                    self.update()
            super().mouseMoveEvent(event)

        def leaveEvent(self, event) -> None:  # noqa: N802
            if self._hover_action or self._hover_marker_id:
                self._hover_action = ""
                self._hover_marker_id = ""
                self.update()
            super().leaveEvent(event)

        def mouseReleaseEvent(self, event) -> None:  # noqa: N802
            if self._dragging and event.button() == Qt.MouseButton.LeftButton:
                moved = self._drag_moved
                self._dragging = False
                self._drag_moved = False
                self._drag_start_global = None
                self._drag_start_pos = None
                if moved and on_position_changed is not None:
                    on_position_changed(int(self.x()), int(self.y()))
                event.accept()
                return
            super().mouseReleaseEvent(event)

        def set_world_map(self, world_bgr: np.ndarray | None) -> None:
            """设置用户本机外部底图 BGR 数组，用于在原生雷达圆盘中绘制实时周围地图。"""
            if world_bgr is None:
                self._world_rgb = None
            else:
                self._world_rgb = cv2.cvtColor(world_bgr, cv2.COLOR_BGR2RGB)
            self._cache_key = None
            self._cache_img = None
            self.update()

        def set_clickthrough(self, enabled: bool) -> None:
            self._clickthrough = bool(enabled)
            apply_win32_clickthrough(int(self.winId()), enabled=self._clickthrough)
            self.update()

        def ensure_topmost(self) -> None:
            """轻量刷新 Win32 HWND_TOPMOST Z 序，防止无边框游戏切场景压盖浮窗。"""
            ensure_win32_topmost(int(self.winId()), frame_changed=False)

        def set_mode(self, mode: str) -> None:
            self._mode = mode if mode in OVERLAY_STATES else "expanded"
            self.update()

        def cycle_mode(self) -> str:
            self._mode = cycle_overlay_mode(self._mode)
            self.update()
            return self._mode

        def set_compact(self, compact: bool) -> None:
            self._compact = bool(compact)
            self.update()

        def set_external_pack(self, pack: ExternalMapPack | None) -> None:
            self._pack = pack
            self._preview_marker_id = None
            self._preview_qimg = None
            self._floor_rgb_cache.clear()

        def _bump_filter_ver(self) -> None:
            self._filter_ver += 1
            self._rem_sc_cache = None
            self._paint_preview_cache = None
            self._paint_near_cache = None

        def _rebuild_marker_index(self) -> None:
            grid: dict[tuple[int, int], list[MapMarker]] = {}
            cell = self._grid_cell
            for m in self._markers:
                key = (int(math.floor(m.x / cell)), int(math.floor(m.y / cell)))
                bucket = grid.get(key)
                if bucket is None:
                    grid[key] = [m]
                else:
                    bucket.append(m)
            self._marker_grid = grid
            self._bump_filter_ver()

        def _iter_markers_in_radius(self, cx_w: float, cy_w: float, radius: float):
            if not self._marker_grid:
                return
            cell = self._grid_cell
            gx0 = int(math.floor((cx_w - radius) / cell))
            gx1 = int(math.floor((cx_w + radius) / cell))
            gy0 = int(math.floor((cy_w - radius) / cell))
            gy1 = int(math.floor((cy_w + radius) / cell))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    bucket = self._marker_grid.get((gx, gy))
                    if bucket:
                        yield from bucket

        def _get_remaining_indoor_scenes(self) -> set[str]:
            if self._rem_sc_cache is not None and self._rem_sc_cache[0] == self._filter_ver:
                return self._rem_sc_cache[1]
            rem = {
                m.indoor_scene_id
                for m in self._markers
                if m.indoor_scene_id and m.id not in self._collected and m.id not in self._skipped
            }
            self._rem_sc_cache = (self._filter_ver, rem)
            return rem

        def set_indoor_scenes(self, scenes: Sequence[IndoorScene]) -> None:
            self._indoor_scenes = tuple(scenes)
            self._bump_filter_ver()
            self.update()

        def set_indoor_view(self, scene: IndoorScene | None, floor: IndoorFloor | None) -> None:
            """切换小雷达室内/下水道楼层模式（底图按需懒加载并合成深色背景，传 None 恢复地表）。"""
            self._indoor_scene = scene
            self._indoor_floor = floor
            if scene is not None and floor is not None:
                self._indoor_unmapped = False
            self._cache_key = None
            self._cache_img = None
            self._bump_filter_ver()
            if scene is not None and floor is not None and floor.id not in self._floor_rgb_cache:
                rgb_arr: np.ndarray | None = None
                if floor.img_rel and self._pack is not None:
                    fpath = resolve_pack_asset_path(self._pack, floor.img_rel)
                    if fpath is not None:
                        rgb_arr = load_indoor_floor_rgb(fpath, bg_rgb=(14, 17, 26))
                self._floor_rgb_cache[floor.id] = rgb_arr
            self.update()

        def set_indoor_unmapped(self, unmapped: bool) -> None:
            """标记当前处于无楼层底图的大型建筑室内（如环河警局），用于显示锚定入口状态提示。"""
            val = bool(unmapped)
            if val != self._indoor_unmapped:
                self._indoor_unmapped = val
                self.update()

        @property
        def is_indoor_unmapped(self) -> bool:
            return self._indoor_unmapped

        @property
        def is_indoor_view(self) -> bool:
            return self._indoor_scene is not None and self._indoor_floor is not None

        def set_target_marker(self, marker_id: str | None) -> None:
            self._target_id = marker_id or None
            self._bump_filter_ver()
            self.update()

        @property
        def target_marker_id(self) -> str | None:
            return self._target_id

        @property
        def preview_threshold_px(self) -> float:
            return self._preview_threshold_px

        def set_preview_threshold(self, threshold_px: float) -> None:
            self._preview_threshold_px = max(0.0, float(threshold_px))
            self._bump_filter_ver()
            self.update()

        def set_hide_indoor(self, hide: bool) -> None:
            self._hide_indoor = bool(hide)
            self._bump_filter_ver()
            self.update()

        def set_filter_sync(
            self,
            enabled_cats: set[str] | None,
            enabled_item_ids: set[str] | None,
            *,
            hide_skipped: bool = False,
        ) -> None:
            """同步大地图的分类/子类筛选与暂跳过过滤（传 None 表示不过滤）。"""
            self._sync_enabled_cats = set(enabled_cats) if enabled_cats is not None else None
            self._sync_enabled_item_ids = set(enabled_item_ids) if enabled_item_ids is not None else None
            self._hide_skipped = bool(hide_skipped)
            self._bump_filter_ver()
            self.update()

        def set_collected_ids(self, collected_ids: set[str]) -> None:
            self._collected = set(collected_ids)
            self._bump_filter_ver()
            self.update()

        def set_skipped_ids(self, skipped_ids: set[str]) -> None:
            self._skipped = set(skipped_ids)
            self._bump_filter_ver()
            self.update()

        def set_user_notes(self, notes: dict[str, str]) -> None:
            self._user_notes = dict(notes)
            self.update()

        @property
        def hide_indoor(self) -> bool:
            return self._hide_indoor

        def _is_marker_allowed(self, m: MapMarker) -> bool:
            if m.id == self._target_id:
                return True
            if self._hide_indoor and m.indoor:
                return False
            if self._hide_skipped and m.id in self._skipped:
                return False
            if self._sync_enabled_cats is not None and m.category not in self._sync_enabled_cats:
                return False
            if self._sync_enabled_item_ids is not None and m.item_id and m.item_id not in self._sync_enabled_item_ids:
                return False
            return True

        def set_markers(self, markers: Sequence[MapMarker]) -> None:
            """一次性设置外部点位列表并建立 2D 网格索引，避免高频刷新时全量遍历数千点位。"""
            self._markers = list(markers)
            self._marker_map = {m.id: m for m in self._markers}
            self._rebuild_marker_index()
            self.update()

        def _ensure_preview_image_by_key(self, key_id: str, rel_path: str) -> QImage | None:
            if not key_id or not rel_path:
                return None
            if self._preview_marker_id == key_id:
                return self._preview_qimg
            self._preview_marker_id = key_id
            self._preview_qimg = None
            img_path = resolve_pack_asset_path(self._pack, rel_path)
            if img_path is None:
                return None
            try:
                from PIL import Image

                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    # 保留高分屏清晰度（720×405），绘制时再按 SmoothTransformation 缩放
                    rgb.thumbnail((720, 405))
                    arr = np.ascontiguousarray(np.array(rgb))
                hh, ww = arr.shape[:2]
                self._preview_qimg = QImage(arr.data, ww, hh, ww * 3, QImage.Format.Format_RGB888).copy()
            except Exception:
                self._preview_qimg = None
            return self._preview_qimg

        def _ensure_preview_image(self, marker: MapMarker | None) -> QImage | None:
            if marker is None:
                self._preview_marker_id = None
                self._preview_qimg = None
                return None
            img_path = resolve_marker_image_path(self._pack, marker)
            if img_path is None:
                self._preview_marker_id = marker.id
                self._preview_qimg = None
                return None
            return self._ensure_preview_image_by_key(marker.id, marker.image_rel)

        def has_active_preview(self) -> bool:
            if self._compact or self._pose is None:
                return False
            hit = pick_preview_marker(
                self._pose,
                self._markers,
                self._collected,
                target_id=self._target_id,
                threshold_px=self._preview_threshold_px,
                hide_indoor=self._hide_indoor,
                skipped_ids=self._skipped,
                enabled_cats=self._sync_enabled_cats,
                enabled_item_ids=self._sync_enabled_item_ids,
                include_explore=True,
            )
            if hit is not None and self._ensure_preview_image(hit[0]) is not None:
                return True
            if not self.is_indoor_view and self._indoor_scenes:
                en_hit = pick_nearby_indoor_entry(
                    self._pose,
                    self._indoor_scenes,
                    self._markers,
                    self._collected,
                    skipped_ids=self._skipped,
                    threshold_px=max(75.0, self._preview_threshold_px),
                )
                if en_hit is not None and en_hit[1].image_rel:
                    return self._ensure_preview_image_by_key(f"entry:{en_hit[1].id}", en_hit[1].image_rel) is not None
            return False

        def update_state(
            self,
            pose: RadarPose | None,
            markers: Sequence[MapMarker] | None = None,
            collected_ids: set[str] | None = None,
            *,
            tracking_ok: bool = True,
            skipped_ids: set[str] | None = None,
            user_notes: dict[str, str] | None = None,
        ) -> None:
            self._pose = pose
            self._tracking_ok = bool(tracking_ok)
            if markers is not None:
                self._markers = list(markers)
                self._marker_map = {m.id: m for m in self._markers}
                self._rebuild_marker_index()
            new_col = set(collected_ids) if collected_ids is not None else set()
            if new_col != self._collected:
                self._collected = new_col
                self._bump_filter_ver()
            if skipped_ids is not None:
                new_sk = set(skipped_ids)
                if new_sk != self._skipped:
                    self._skipped = new_sk
                    self._bump_filter_ver()
            if user_notes is not None:
                self._user_notes = dict(user_notes)
            self.update()

        def _render_map_crop(self, pose: RadarPose, out_size: int, world_half_span: float = 360.0) -> QImage | None:
            # 室内联动模式下优先绘制对应楼层底图（经自动拟合 transform 投影玩家位置）
            src_rgb = self._world_rgb
            px_c, py_c = pose.x, pose.y
            span = world_half_span
            if self._indoor_scene is not None and self._indoor_floor is not None:
                fl_rgb = self._floor_rgb_cache.get(self._indoor_floor.id)
                if fl_rgb is None:
                    return None
                src_rgb = fl_rgb
                if self._indoor_scene.transform is not None:
                    px_c, py_c = self._indoor_scene.transform.world_to_indoor(pose.x, pose.y)
                    span = world_half_span * abs(self._indoor_scene.transform.ax)
                else:
                    bx, by, bw, bh = self._indoor_floor.box
                    px_c, py_c = bx + bw * 0.5, by + bh * 0.5
                    span = max(200.0, max(bw, bh) * 0.5)
            if src_rgb is None:
                return None
            # 轻量化缓存：位移 <1px、旋转 <0.5° 且视野半径未变时直接复用上一帧 QImage，消除无效 warpAffine
            key = (int(round(px_c)), int(round(py_c)), int(round(pose.theta_deg * 2.0)), out_size, int(round(span)))
            if self._cache_key == key and self._cache_img is not None:
                return self._cache_img
            wh, ww = src_rgb.shape[:2]
            scale = (out_size * 0.5) / max(1.0, span)
            rad = math.radians(pose.theta_deg)
            c, s = math.cos(rad) * scale, math.sin(rad) * scale
            half = out_size * 0.5
            if px_c < -span or py_c < -span or px_c > ww + span or py_c > wh + span:
                return None
            # 先按旋转包围盒零拷贝切出局部小块（避免在 6144×4096 / 3072×3072 整图上跨页采样）
            roi_r = int(math.ceil(span * 1.45)) + 4
            x0 = max(0, int(math.floor(px_c - roi_r)))
            y0 = max(0, int(math.floor(py_c - roi_r)))
            x1 = min(ww, int(math.ceil(px_c + roi_r)))
            y1 = min(wh, int(math.ceil(py_c + roi_r)))
            if x1 <= x0 or y1 <= y0:
                return None
            sub_rgb = src_rgb[y0:y1, x0:x1]
            lpx, lpy = px_c - x0, py_c - y0
            m = np.array(
                [
                    [c, s, half - c * lpx - s * lpy],
                    [-s, c, half + s * lpx - c * lpy],
                ],
                dtype=np.float32,
            )
            crop = cv2.warpAffine(
                sub_rgb,
                m,
                (out_size, out_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(14, 17, 26),
            )
            crop = np.ascontiguousarray(crop)
            qi = QImage(crop.data, out_size, out_size, out_size * 3, QImage.Format.Format_RGB888).copy()
            self._cache_key = key
            self._cache_img = qi
            return qi

        def paintEvent(self, _event) -> None:  # noqa: N802
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setOpacity(self._opacity)
            w, h = self.width(), self.height()
            self._action_rects = []
            self._marker_hits = []
            self._row_hits = []

            # 半透明底框（交互态高亮青金边框并显示可操作工具条）
            p.setBrush(QColor(16, 19, 28, 212 if not self._clickthrough else 202))
            border_col = QColor(200, 164, 91, 215) if self._clickthrough else QColor(96, 228, 255, 240)
            p.setPen(QPen(border_col, 1.2 if self._clickthrough else 1.8))
            p.drawRoundedRect(1, 1, w - 2, h - 2, 10, 10)

            toast_txt = self.active_toast_text()
            if self._compact:
                if toast_txt:
                    p.setPen(QColor(110, 240, 178))
                    undo_k = self._hotkey_labels.get("undo", "Ctrl+F10")
                    short_t = toast_txt.replace(f"（{undo_k} 撤销）", "")
                    p.drawText(10, 0, w - 20, h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, short_t)
                else:
                    p.setPen(QColor(244, 212, 122))
                    txt = "雷达 · 待机" if self._pose is None else f"雷达 ({int(self._pose.x)}, {int(self._pose.y)})"
                    p.drawText(10, 0, w - 20, h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, txt)
                return

            hk_big = self._hotkey_labels.get("bigmap", "F9")
            hk_mark = self._hotkey_labels.get("mark", "F10")
            hk_ct = self._hotkey_labels.get("clickthrough", "F11")

            # 顶部标题与状态（自动勾销后 3 秒内显示醒目反馈条）
            if toast_txt:
                p.setBrush(QColor(18, 66, 46, 235))
                p.setPen(QPen(QColor(98, 232, 170, 230), 1.0))
                p.drawRoundedRect(6, 4, w - 12, 21, 5, 5)
                p.setPen(QColor(196, 255, 224))
                p.drawText(11, 5, w - 22, 19, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, toast_txt)
            elif not self._clickthrough:
                p.setPen(QColor(116, 232, 255))
                p.drawText(10, 6, w - 82, 20, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "⇄ 交互·拖此移动")
                lock_rect = QRectF(w - 68.0, 5.0, 60.0, 20.0)
                self._action_rects.append(("lock", lock_rect))
                hov_lock = self._hover_action == "lock"
                p.setBrush(QColor(46, 98, 122, 240) if hov_lock else QColor(24, 56, 74, 220))
                p.setPen(QPen(QColor(126, 236, 255), 1.1))
                p.drawRoundedRect(lock_rect, 5.0, 5.0)
                p.setPen(QColor(232, 252, 255))
                p.drawText(lock_rect, Qt.AlignmentFlag.AlignCenter, "🔒 锁定")
            else:
                if self._indoor_scene is not None and self._indoor_floor is not None:
                    fl_tag = f"{self._indoor_floor.label}"
                    st_in = "实时" if self._tracking_ok else "定位中"
                    p.setPen(QColor(110, 232, 255) if self._tracking_ok else QColor(240, 188, 102))
                    p.drawText(10, 7, w - 20, 18, Qt.AlignmentFlag.AlignLeft, f"◈ 室内·{fl_tag}({st_in}) {hk_big}图 {hk_mark}标")
                elif self._indoor_unmapped:
                    p.setPen(QColor(255, 206, 118))
                    p.drawText(10, 7, w - 20, 18, Qt.AlignmentFlag.AlignLeft, f"◈ 室内·按M校准  {hk_big}图 {hk_mark}标")
                else:
                    status_tag = "实时" if (self._pose is not None and self._tracking_ok) else "定位中"
                    p.setPen(QColor(244, 212, 122) if self._tracking_ok else QColor(240, 180, 90))
                    p.drawText(10, 7, w - 20, 18, Qt.AlignmentFlag.AlignLeft, f"✦ {status_tag}·穿透  {hk_big}图 {hk_mark}标 {hk_ct}交互")

            # 判断是否有 <=70px 的靠近截图预览（按位姿分桶与状态版本缓存，避免每帧全扫数千点位）
            pose_bucket = (
                None
                if self._pose is None
                else (int(round(self._pose.x)), int(round(self._pose.y)))
            )
            pv_cache_key = (pose_bucket, self._filter_ver)
            if self._paint_preview_cache is not None and self._paint_preview_cache[0] == pv_cache_key:
                preview_hit, entry_preview = self._paint_preview_cache[1], self._paint_preview_cache[2]
            else:
                local_pv_cands = (
                    list(self._iter_markers_in_radius(self._pose.x, self._pose.y, self._preview_threshold_px))
                    if self._pose is not None
                    else []
                )
                if self.is_indoor_view:
                    local_pv_cands = [
                        m for m in local_pv_cands
                        if m.indoor_scene_id == self._indoor_scene.id
                    ]
                if self._target_id:
                    tgt_pv = self._marker_map.get(self._target_id)
                    if tgt_pv is not None and all(x.id != tgt_pv.id for x in local_pv_cands):
                        if not self.is_indoor_view or tgt_pv.indoor_scene_id == self._indoor_scene.id:
                            local_pv_cands.append(tgt_pv)
                preview_hit = pick_preview_marker(
                    self._pose,
                    local_pv_cands,
                    self._collected,
                    target_id=self._target_id,
                    threshold_px=self._preview_threshold_px,
                    hide_indoor=(False if self.is_indoor_view else self._hide_indoor),
                    skipped_ids=self._skipped,
                    enabled_cats=self._sync_enabled_cats,
                    enabled_item_ids=self._sync_enabled_item_ids,
                    include_explore=True,
                )
                # 与控制器同步的 14px 退出迟滞，避免 70px 临界徘徊时下方预览区闪黑或高度跳动
                if (
                    preview_hit is None
                    and self._pose is not None
                    and self._preview_marker_id
                    and not self._preview_marker_id.startswith("entry:")
                    and self._preview_marker_id not in self._collected
                    and self._preview_marker_id not in self._skipped
                ):
                    prev_m = self._marker_map.get(self._preview_marker_id)
                    if prev_m is not None and prev_m.image_rel:
                        if not self.is_indoor_view or prev_m.indoor_scene_id == self._indoor_scene.id:
                            d_prev = math.hypot(prev_m.x - self._pose.x, prev_m.y - self._pose.y)
                            if d_prev <= self._preview_threshold_px + 14.0:
                                preview_hit = (prev_m, d_prev)
                entry_preview = None
                if preview_hit is None and not self.is_indoor_view and self._indoor_scenes:
                    en_hit = pick_nearby_indoor_entry(
                        self._pose,
                        self._indoor_scenes,
                        self._markers,
                        self._collected,
                        skipped_ids=self._skipped,
                        threshold_px=max(75.0, self._preview_threshold_px),
                    )
                    if en_hit is not None and en_hit[1].image_rel:
                        entry_preview = en_hit
                self._paint_preview_cache = (pv_cache_key, preview_hit, entry_preview)

            preview_marker = preview_hit[0] if preview_hit is not None else None
            preview_img = self._ensure_preview_image(preview_marker)
            if preview_img is None and entry_preview is not None:
                e_img = self._ensure_preview_image_by_key(f"entry:{entry_preview[1].id}", entry_preview[1].image_rel)
                if e_img is not None:
                    preview_img = e_img
                else:
                    entry_preview = None
            elif preview_img is not None:
                entry_preview = None
            show_preview = preview_img is not None and h >= 440

            # 圆形雷达盘（保持顶部紧凑比例）
            radar_area_h = 340.0 if show_preview else float(h)
            cx, cy = w * 0.5, min(132.0, radar_area_h * 0.37)
            rad = min(98.0, w * 0.39, radar_area_h * 0.31)
            self._radar_center_r = (cx, cy, rad)
            max_disp = self._view_radius_px
            clip = QPainterPath()
            clip.addEllipse(QPointF(cx, cy), rad, rad)
            p.save()
            p.setClipPath(clip)
            p.setBrush(QColor(10, 12, 20, 220))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(cx, cy), rad, rad)
            if self._pose is not None:
                map_img = self._render_map_crop(self._pose, max(64, int(round(rad * 2))), max_disp)
                if map_img is not None:
                    p.setOpacity(0.90)
                    p.drawImage(QPointF(cx - rad, cy - rad), map_img)
                    p.setOpacity(1.0)
            p.restore()

            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(200, 164, 91, 200), 1.3))
            p.drawEllipse(QPointF(cx, cy), rad, rad)
            p.setPen(QPen(QColor(200, 164, 91, 90), 0.8))
            p.drawEllipse(QPointF(cx, cy), rad * 0.5, rad * 0.5)

            chest_in_view = 0
            if self._pose is not None:
                # 按机制分类分色分形：宝箱=亮金菱形(最上层)、解谜=电青方块、战斗=绯红三角、搜寻=薄荷圆点
                chest_points: list[tuple[MapMarker, float, float]] = []
                puzzle_points: list[tuple[MapMarker, float, float]] = []
                combat_points: list[tuple[MapMarker, float, float]] = []
                rad_limit = max_disp * 1.02
                rad_limit_sq = rad_limit * rad_limit
                max_disp_sq = max_disp * max_disp
                cos_t = math.cos(math.radians(self._pose.theta_deg))
                sin_t = math.sin(math.radians(self._pose.theta_deg))
                scale_px = rad / max_disp
                for m in self._iter_markers_in_radius(self._pose.x, self._pose.y, rad_limit):
                    if m.id in self._collected:
                        continue
                    if self.is_indoor_view:
                        # 同室内场景（如中心环塔 B1~B4 底图 99% 重叠）全楼层兜底显示，防止切层差错导致脚边宝箱隐身
                        if m.indoor_scene_id != self._indoor_scene.id:
                            continue
                        if self._hide_skipped and m.id in self._skipped and m.id != self._target_id:
                            continue
                        if self._sync_enabled_cats is not None and m.category not in self._sync_enabled_cats and m.id != self._target_id:
                            continue
                        if self._sync_enabled_item_ids is not None and m.item_id and m.item_id not in self._sync_enabled_item_ids and m.id != self._target_id:
                            continue
                    elif not self._is_marker_allowed(m):
                        continue
                    dx = m.x - self._pose.x
                    dy = m.y - self._pose.y
                    if abs(dx) > rad_limit or abs(dy) > rad_limit:
                        continue
                    d_sq = dx * dx + dy * dy
                    if d_sq > rad_limit_sq:
                        continue
                    if m.category == "chest" and d_sq <= max_disp_sq and (self.is_indoor_view or self._is_marker_allowed(m)):
                        chest_in_view += 1
                    # 与 _render_map_crop 的仿射矩阵完全一致：[[c, s], [-s, c]]
                    rx = (dx * cos_t + dy * sin_t) * scale_px
                    ry = (-dx * sin_t + dy * cos_t) * scale_px
                    px, py = cx + rx, cy + ry
                    kind = get_marker_radar_kind(m)
                    if kind == "chest":
                        chest_points.append((m, px, py))
                        continue
                    if kind == "puzzle":
                        puzzle_points.append((m, px, py))
                        continue
                    if kind == "combat":
                        combat_points.append((m, px, py))
                        continue
                    is_sk = m.id in self._skipped
                    is_other_fl = self.is_indoor_view and m.indoor_floor_id != self._indoor_floor.id
                    fill, edge, r_dot = _KIND_STYLES.get(kind, _KIND_STYLES["other"])
                    if is_sk:
                        fill = QColor(140, 148, 162, 110)
                        edge = QColor(60, 66, 78, 120)
                    elif is_other_fl:
                        fill = QColor(fill.red(), fill.green(), fill.blue(), 145)
                        edge = QColor(120, 220, 255, 165)
                    p.setBrush(fill)
                    p.setPen(QPen(edge, 0.9, Qt.PenStyle.DashLine if (is_sk or is_other_fl) else Qt.PenStyle.SolidLine))
                    p.drawEllipse(QPointF(px, py), r_dot, r_dot)
                    self._marker_hits.append((m, px, py, r_dot))

                # 战斗解锁：绯红小三角 ▲（暂跳过/异层降噪半透明）
                if combat_points:
                    cb_fill, cb_edge, cb_r = _KIND_STYLES["combat"]
                    for m_it, px, py in combat_points:
                        is_sk = m_it.id in self._skipped
                        is_other_fl = self.is_indoor_view and m_it.indoor_floor_id != self._indoor_floor.id
                        if is_sk:
                            f_col, e_col = QColor(140, 148, 162, 110), QColor(60, 66, 78, 120)
                        elif is_other_fl:
                            f_col = QColor(cb_fill.red(), cb_fill.green(), cb_fill.blue(), 150)
                            e_col = QColor(120, 220, 255, 175)
                        else:
                            f_col, e_col = cb_fill, cb_edge
                        p.setBrush(f_col)
                        p.setPen(QPen(e_col, 1.0, Qt.PenStyle.DashLine if (is_sk or is_other_fl) else Qt.PenStyle.SolidLine))
                        p.drawPolygon(QPolygonF([
                            QPointF(px, py - cb_r),
                            QPointF(px + cb_r * 0.92, py + cb_r * 0.72),
                            QPointF(px - cb_r * 0.92, py + cb_r * 0.72),
                        ]))
                        self._marker_hits.append((m_it, px, py, cb_r))

                # 机关解谜：电青小方块 ▪（暂跳过/异层降噪半透明）
                if puzzle_points:
                    pz_fill, pz_edge, pz_r = _KIND_STYLES["puzzle"]
                    for m_it, px, py in puzzle_points:
                        is_sk = m_it.id in self._skipped
                        is_other_fl = self.is_indoor_view and m_it.indoor_floor_id != self._indoor_floor.id
                        if is_sk:
                            f_col, e_col = QColor(140, 148, 162, 110), QColor(60, 66, 78, 120)
                        elif is_other_fl:
                            f_col = QColor(pz_fill.red(), pz_fill.green(), pz_fill.blue(), 150)
                            e_col = QColor(160, 232, 255, 175)
                        else:
                            f_col, e_col = pz_fill, pz_edge
                        p.setBrush(f_col)
                        p.setPen(QPen(e_col, 1.0, Qt.PenStyle.DashLine if (is_sk or is_other_fl) else Qt.PenStyle.SolidLine))
                        p.drawRect(int(round(px - pz_r)), int(round(py - pz_r)), int(round(pz_r * 2)), int(round(pz_r * 2)))
                        self._marker_hits.append((m_it, px, py, pz_r))

                # 醒目亮金色宝箱菱形 ◆（同层全亮，同场景异层半透明+青虚边绝不隐身漏检）
                c_fill, c_edge, c_r = _KIND_STYLES["chest"]
                for m_it, px, py in chest_points:
                    is_sk = m_it.id in self._skipped
                    is_other_fl = self.is_indoor_view and m_it.indoor_floor_id != self._indoor_floor.id
                    if is_sk:
                        f_col, e_col = QColor(140, 148, 162, 115), QColor(60, 66, 78, 130)
                    elif is_other_fl:
                        f_col = QColor(c_fill.red(), c_fill.green(), c_fill.blue(), 165)
                        e_col = QColor(120, 224, 255, 200)
                    else:
                        f_col, e_col = c_fill, c_edge
                    p.setBrush(f_col)
                    p.setPen(QPen(e_col, 1.3, Qt.PenStyle.DashLine if (is_sk or is_other_fl) else Qt.PenStyle.SolidLine))
                    diamond = QPolygonF([
                        QPointF(px, py - c_r),
                        QPointF(px + c_r, py),
                        QPointF(px, py + c_r),
                        QPointF(px - c_r, py),
                    ])
                    p.drawPolygon(diamond)
                    self._marker_hits.append((m_it, px, py, c_r))

                # 交互态悬停圆盘点位时画高亮圈与名称浮标
                if not self._clickthrough and self._hover_marker_id:
                    for hm, hpx, hpy, hr in self._marker_hits:
                        if hm.id == self._hover_marker_id:
                            p.setBrush(Qt.BrushStyle.NoBrush)
                            p.setPen(QPen(QColor(110, 236, 255), 1.8))
                            p.drawEllipse(QPointF(hpx, hpy), hr + 4.5, hr + 4.5)
                            hd = math.hypot(hm.x - self._pose.x, hm.y - self._pose.y)
                            hlabel = f"{hm.name[:10]} · {format_distance_m(hd)}"
                            p.setBrush(QColor(12, 18, 28, 235))
                            p.setPen(QPen(QColor(110, 236, 255, 210), 1.0))
                            box = QRectF(cx - 88.0, cy - rad + 4.0, 176.0, 18.0)
                            p.drawRoundedRect(box, 4.0, 4.0)
                            p.setPen(QColor(228, 248, 255))
                            p.drawText(box, Qt.AlignmentFlag.AlignCenter, hlabel)
                            break

                # 地表模式下在圆盘内绘制未清完的下水道入口青色小方标「入」
                if not self.is_indoor_view and self._indoor_scenes:
                    rem_sc_set = self._get_remaining_indoor_scenes()
                    p.setBrush(QColor(22, 68, 86, 230))
                    p.setPen(QPen(QColor(96, 228, 255), 1.3))
                    for sc in self._indoor_scenes:
                        if sc.id not in rem_sc_set:
                            continue
                        for en in sc.entries:
                            edx = en.x - self._pose.x
                            edy = en.y - self._pose.y
                            if abs(edx) > rad_limit or abs(edy) > rad_limit or edx * edx + edy * edy > rad_limit * rad_limit:
                                continue
                            erx = (edx * cos_t + edy * sin_t) * scale_px
                            ery = (-edx * sin_t + edy * cos_t) * scale_px
                            p.drawRoundedRect(int(round(cx + erx - 4)), int(round(cy + ery - 4)), 8, 8, 2, 2)

                # 当前追踪目标引导线（圆盘内画金色虚线+光圈，圆盘外画贴边方向箭头）
                tgt = self._marker_map.get(self._target_id) if self._target_id else None
                if tgt is not None and tgt.id not in self._collected:
                    tdx = tgt.x - self._pose.x
                    tdy = tgt.y - self._pose.y
                    trx = (tdx * cos_t + tdy * sin_t) * scale_px
                    try_ = (-tdx * sin_t + tdy * cos_t) * scale_px
                    t_r = math.hypot(trx, try_)
                    if t_r > 2.0:
                        pen_guide = QPen(QColor(255, 224, 96, 235), 2.0, Qt.PenStyle.DashLine)
                        p.setPen(pen_guide)
                        if t_r <= rad - 4.0:
                            ex, ey = cx + trx, cy + try_
                            p.drawLine(QPointF(cx, cy), QPointF(ex, ey))
                            p.setBrush(Qt.BrushStyle.NoBrush)
                            p.setPen(QPen(QColor(255, 232, 120), 2.0))
                            p.drawEllipse(QPointF(ex, ey), 9.0, 9.0)
                        else:
                            ux, uy = trx / t_r, try_ / t_r
                            ex, ey = cx + ux * (rad - 6.0), cy + uy * (rad - 6.0)
                            p.drawLine(QPointF(cx, cy), QPointF(ex, ey))
                            # 边缘三角箭头
                            tip = QPointF(cx + ux * (rad + 2.0), cy + uy * (rad + 2.0))
                            left = QPointF(ex - uy * 6.0 - ux * 5.0, ey + ux * 6.0 - uy * 5.0)
                            right = QPointF(ex + uy * 6.0 - ux * 5.0, ey - ux * 6.0 - uy * 5.0)
                            p.setBrush(QColor(255, 214, 72))
                            p.setPen(QPen(QColor(40, 24, 0), 1.0))
                            p.drawPolygon(QPolygonF([tip, left, right]))

            # 中心玩家朝上箭头（画在点位与引导线上层）
            p.setPen(QPen(QColor(255, 232, 148), 2.4))
            p.drawLine(QPointF(cx, cy - 8), QPointF(cx - 5, cy + 5))
            p.drawLine(QPointF(cx, cy - 8), QPointF(cx + 5, cy + 5))

            if self._pose is None:
                p.setPen(QColor(168, 176, 194))
                wait_msg = (
                    "按游戏 M 打开大地图即可校准"
                    if (self._indoor_unmapped or self.is_indoor_view)
                    else "等待定位…（按 M 大地图可秒校）"
                )
                p.drawText(10, int(cy + rad + 16), w - 20, 36, Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap, wait_msg)
                return

            tgt_active = self._marker_map.get(self._target_id) if self._target_id else None
            if tgt_active is not None and tgt_active.id in self._collected:
                tgt_active = None
            near_cache_key = (
                (int(round(self._pose.x / 2.0)), int(round(self._pose.y / 2.0))),
                self._filter_ver,
            )
            if self._paint_near_cache is not None and self._paint_near_cache[0] == near_cache_key:
                near_list = self._paint_near_cache[1]
            else:
                near_cats = self._sync_enabled_cats if self._sync_enabled_cats else {"chest"}
                in_view = self.is_indoor_view
                near_pool = (
                    [m for m in self._markers if m.indoor_scene_id == self._indoor_scene.id]
                    if in_view
                    else self._markers
                )
                eff_hide_in = False if in_view else self._hide_indoor
                chest_near = find_nearest_uncollected(
                    self._pose,
                    near_pool,
                    self._collected,
                    limit=5,
                    categories=({"chest"} if "chest" in near_cats else near_cats),
                    hide_indoor=eff_hide_in,
                    skipped_ids=self._skipped,
                    enabled_item_ids=self._sync_enabled_item_ids,
                )
                near_list = (
                    list(chest_near)
                    if chest_near
                    else list(find_nearest_uncollected(
                        self._pose,
                        near_pool,
                        self._collected,
                        limit=5,
                        categories=self._sync_enabled_cats,
                        hide_indoor=eff_hide_in,
                        skipped_ids=self._skipped,
                        enabled_item_ids=self._sync_enabled_item_ids,
                    ))
                )
                # 若同步筛选包含探索且脚边 <=65px 内有解谜/战斗探索点，插队提醒（最多 2 条，平层优先）
                if self._sync_enabled_cats is None or "explore" in self._sync_enabled_cats:
                    exp_cands = list(self._iter_markers_in_radius(self._pose.x, self._pose.y, 65.0))
                    if in_view:
                        exp_cands = [m for m in exp_cands if m.indoor_scene_id == self._indoor_scene.id]
                    exp_near = find_nearest_uncollected(
                        self._pose,
                        exp_cands,
                        self._collected,
                        limit=5,
                        categories={"explore"},
                        hide_indoor=eff_hide_in,
                        skipped_ids=self._skipped,
                        enabled_item_ids=self._sync_enabled_item_ids,
                    )
                    def _elev_pen(mk: MapMarker) -> float:
                        if in_view and self._indoor_floor is not None and mk.indoor_floor_id and mk.indoor_floor_id != self._indoor_floor.id:
                            return 28.0
                        if mk.elevation_tag in ("高处/屋顶 ↑", "低处/下方 ↓"):
                            return 32.0
                        if mk.elevation_tag == "高处/楼上 ↑":
                            return 16.0
                        return 0.0

                    added = 0
                    for item in sorted(
                        (x for x in exp_near if x[1] <= 65.0),
                        key=lambda x: x[1] + _elev_pen(x[0]),
                    ):
                        if all(x[0].id != item[0].id for x in near_list):
                            near_list.append(item)
                            added += 1
                            if added >= 2:
                                break
                    near_list.sort(key=lambda item: item[1] + _elev_pen(item[0]))
                elif in_view and self._indoor_floor is not None:
                    cur_fid = self._indoor_floor.id
                    near_list.sort(key=lambda item: item[1] + (28.0 if (item[0].indoor_floor_id and item[0].indoor_floor_id != cur_fid) else 0.0))
                self._paint_near_cache = (near_cache_key, near_list)

            y_txt = int(cy + rad + 10)
            p.setPen(QColor(239, 231, 212))
            p.drawText(
                10,
                y_txt,
                w - 20,
                18,
                Qt.AlignmentFlag.AlignLeft,
                f"({int(self._pose.x)}, {int(self._pose.y)}) · {int(self._pose.theta_deg)}° · 圈内宝箱 {chest_in_view}",
            )
            y_txt += 20
            if tgt_active is not None:
                self._primary_action_marker_id = tgt_active.id
            elif preview_marker is not None:
                self._primary_action_marker_id = preview_marker.id
            elif near_list:
                self._primary_action_marker_id = near_list[0][0].id
            else:
                self._primary_action_marker_id = None

            if tgt_active is not None:
                tdist = math.hypot(tgt_active.x - self._pose.x, tgt_active.y - self._pose.y)
                p.setPen(QColor(255, 232, 112))
                tag_t = f"[{tgt_active.elevation_tag}]" if tgt_active.elevation_tag else ""
                tname = tgt_active.name if len(tgt_active.name) <= 10 else tgt_active.name[:9] + "…"
                row_r = QRectF(8.0, float(y_txt), float(w - 16), 18.0)
                if not self._clickthrough and self._hover_marker_id == tgt_active.id:
                    p.fillRect(row_r, QColor(50, 72, 96, 130))
                p.drawText(10, y_txt, w - 20, 18, Qt.AlignmentFlag.AlignLeft, f"➤ {tname}{tag_t}·{format_distance_m(tdist)}")
                self._row_hits.append((tgt_active, row_r))
                y_txt += 18
                max_rows = 2
            else:
                max_rows = 3
            for m, dist, _bearing in near_list[:max_rows]:
                if y_txt + 16 > int(radar_area_h) - (30 if not self._clickthrough else 4):
                    break
                row_r = QRectF(8.0, float(y_txt), float(w - 16), 18.0)
                if not self._clickthrough and self._hover_marker_id == m.id:
                    p.fillRect(row_r, QColor(50, 72, 96, 130))
                kind = get_marker_radar_kind(m)
                if kind == "chest":
                    p.setPen(QColor(255, 214, 96))
                    prefix = "◆"
                elif kind == "puzzle":
                    p.setPen(QColor(110, 228, 255))
                    prefix = "▪"
                elif kind == "combat":
                    p.setPen(QColor(255, 134, 134))
                    prefix = "▲"
                else:
                    p.setPen(QColor(140, 232, 188))
                    prefix = "•"
                short_b = get_marker_short_badge(m)
                if self.is_indoor_view and m.indoor_floor_id and self._indoor_floor is not None and m.indoor_floor_id != self._indoor_floor.id:
                    fl_obj = next((f for f in self._indoor_scene.floors if f.id == m.indoor_floor_id), None)
                    elev = f"[{fl_obj.label}]" if fl_obj is not None else "[异层]"
                else:
                    elev = f"[{m.elevation_tag.split('/')[0]}]" if m.elevation_tag else (f"[{short_b}]" if kind in ("puzzle", "combat") and short_b else "")
                short_name = m.name if len(m.name) <= 11 else m.name[:10] + "…"
                p.drawText(10, y_txt, w - 20, 18, Qt.AlignmentFlag.AlignLeft, f"{prefix} {short_name}{elev} · {format_distance_m(dist)}")
                self._row_hits.append((m, row_r))
                y_txt += 18

            # 交互态专属紧凑快捷工具栏（零额外子控件，纯 QPainter 热区）
            if not self._clickthrough:
                bar_y = float(min(y_txt + 4, (radar_area_h - 28.0) if show_preview else (h - 32.0)))
                btns = (
                    ("collect", "✓收集"),
                    ("undo", "↷撤销"),
                    ("skip", "⏸跳过"),
                    ("next", "▸下站"),
                    ("bigmap", "大图"),
                )
                gap = 4.0
                bw = (w - 16.0 - gap * (len(btns) - 1)) / len(btns)
                for idx_b, (act_id, lbl_b) in enumerate(btns):
                    bx = 8.0 + idx_b * (bw + gap)
                    br = QRectF(bx, bar_y, bw, 22.0)
                    self._action_rects.append((act_id, br))
                    hov = self._hover_action == act_id
                    if act_id == "collect":
                        bg = QColor(28, 92, 62, 235) if hov else QColor(20, 62, 44, 215)
                        fg = QColor(186, 255, 220)
                        bd = QColor(98, 232, 170, 220)
                    else:
                        bg = QColor(48, 66, 98, 235) if hov else QColor(26, 32, 48, 220)
                        fg = QColor(244, 224, 152) if hov else QColor(226, 220, 204)
                        bd = QColor(110, 220, 255, 210) if hov else QColor(180, 148, 86, 170)
                    p.setBrush(bg)
                    p.setPen(QPen(bd, 1.0))
                    p.drawRoundedRect(br, 4.0, 4.0)
                    p.setPen(fg)
                    p.drawText(br, Qt.AlignmentFlag.AlignCenter, lbl_b)
                y_txt = int(bar_y + 24.0)

            # 靠近 <=70px 自动展开的实景截图预览区（优先点位，其次地表未清完下水道入口）
            if show_preview and entry_preview is not None and preview_img is not None:
                e_sc, _e_en, e_dist, e_rem = entry_preview
                top_y = int(y_txt + 6)
                p.setPen(QPen(QColor(96, 228, 255, 170), 1.0))
                p.drawLine(10, top_y - 3, w - 10, top_y - 3)
                p.setPen(QColor(116, 232, 255))
                hdr = f"🚪 [入口] {e_sc.name}（{format_distance_m(e_dist)}）"
                p.drawText(10, top_y, w - 20, 16, Qt.AlignmentFlag.AlignLeft, hdr[:28])
                fl_dn_key = self._hotkey_labels.get("floor_down", "Alt+PgDn")
                shown_note = f"💡 内含 {len(e_sc.floors)} 层 · 余 {e_rem} 点，进入后自动切层或按 {fl_dn_key}/{hk_big} 切换"
                note_h = 34
                img_y = top_y + 18
                avail_h = max(60, h - img_y - note_h - 6)
                avail_w = w - 20
                ratio = min(avail_w / max(1, preview_img.width()), avail_h / max(1, preview_img.height()))
                dw = preview_img.width() * ratio
                dh = preview_img.height() * ratio
                ix = 10.0 + (avail_w - dw) * 0.5
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawImage(QRectF(ix, float(img_y), dw, dh), preview_img)
                p.setPen(QColor(178, 232, 255))
                p.drawText(
                    QRectF(10.0, float(img_y + dh + 3), float(w - 20), float(note_h)),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                    shown_note,
                )
            elif show_preview and preview_marker is not None and preview_img is not None:
                top_y = int(y_txt + 6)
                p.setPen(QPen(QColor(200, 164, 91, 160), 1.0))
                p.drawLine(10, top_y - 3, w - 10, top_y - 3)
                p_kind = get_marker_radar_kind(preview_marker)
                if p_kind == "puzzle":
                    p.setPen(QColor(110, 228, 255))
                    p_sym = "▪"
                elif p_kind == "combat":
                    p.setPen(QColor(255, 136, 136))
                    p_sym = "▲"
                else:
                    p.setPen(QColor(255, 224, 120))
                    p_sym = "◆"
                dist_p = preview_hit[1] if preview_hit else 0.0
                short_badge = get_marker_short_badge(preview_marker)
                badge_hdr = f"[{short_badge}] " if short_badge else ""
                elev_hdr = f"[{preview_marker.elevation_tag.split('/')[0]}] " if (preview_marker.elevation_tag and short_badge != "地下") else ""
                hdr = f"{p_sym} {badge_hdr}{elev_hdr}{preview_marker.name}（{format_distance_m(dist_p)}）"
                p.drawText(10, top_y, w - 20, 16, Qt.AlignmentFlag.AlignLeft, hdr[:28])

                # 底部提示优先级：个人备注(✎) > 地图包原生线索/密码(🔑) > 子类一句话解法(💡)
                guide = get_puzzle_guide(preview_marker)
                if preview_marker.id in self._user_notes:
                    shown_note = f"✎ {self._user_notes[preview_marker.id]}"
                    note_col = QColor(246, 226, 168)
                elif preview_marker.note:
                    shown_note = f"🔑 {preview_marker.note}"
                    note_col = QColor(255, 214, 122)
                elif guide is not None and guide.one_liner:
                    shown_note = f"💡 {guide.one_liner}"
                    note_col = QColor(178, 224, 245)
                else:
                    shown_note = ""
                    note_col = QColor(220, 224, 232)

                note_h = 34 if shown_note else 0
                img_y = top_y + 18
                avail_h = max(60, h - img_y - (note_h + 10 if shown_note else 10))
                avail_w = w - 20
                ratio = min(avail_w / max(1, preview_img.width()), avail_h / max(1, preview_img.height()))
                dw = preview_img.width() * ratio
                dh = preview_img.height() * ratio
                ix = 10.0 + (avail_w - dw) * 0.5
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawImage(QRectF(ix, float(img_y), dw, dh), preview_img)
                if shown_note:
                    p.setPen(note_col)
                    p.drawText(
                        QRectF(10.0, float(img_y + dh + 4), float(w - 20), float(note_h)),
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                        shown_note,
                    )

    return RadarOverlayWindow()
