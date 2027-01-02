"""自动化运行期透明悬浮日志窗（防截屏隐身 + 真鼠标穿透 + 方案一内浮 / 方案二外沿贴边）。

安全与体验要点：
- Win32 原生 ``SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`` 使浮窗对 mss / 截屏 / 录屏
  完全隐身，叠加 WGC 按窗口抓取实现双重 100% 不挡识图；
- 复用 ``apply_win32_clickthrough``（WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOPMOST）
  实现真鼠标穿透与不抢焦点；
- 自动过滤所有底层键鼠坐标与按键噪音（如 ``[实机] 点击 ref=...``、``视角移动 rel=...``），
  仅展示当前任务与最近 3 条高层可读进度。
"""

from __future__ import annotations

import logging
import os
import re
from collections import deque
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from svhp.copilot.radar_overlay import apply_win32_clickthrough
from svhp.gui import theme as T
from svhp.gui.prefs import DEFAULT_LOG_OVERLAY_MODE, normalize_log_overlay_mode
from svhp.gui.theme import font, qc
from svhp.gui.widgets import A, flags, paint_liquid_glass, paint_ornate_frame, paint_silver_frame
from svhp.window import fast_window_geometry, find_game_windows

# Win32 防截屏隐身标志（Windows 10 2004+）：对人眼可见，对 BitBlt/mss/录屏完全隐身
WDA_EXCLUDEFROMCAPTURE = 0x00000011

_TS_PREFIX_RE = re.compile(r"^(\d{2}:\d{2}:\d{2})\s+(.*)$")
_DROP_SUBSTRINGS: tuple[str, ...] = (
    "[实机]",
    "[演练]",
    "ref=(",
    "screen=(",
    "rel=(",
    "hold=",
    "key_down",
    "key_up",
    "已保存脱敏诊断快照",
    "已热加载外部历练副本清单",
    "在默认浏览器打开",
)


@dataclass(frozen=True)
class OverlayLogEntry:
    """悬浮窗内展示的单条高层进度日志。"""

    timestamp: str
    message: str
    tone: str  # "info" | "accent" | "warn" | "error"


def apply_exclude_from_capture(hwnd: int) -> bool:
    """调用 Win32 SetWindowDisplayAffinity 使窗口对截屏/OCR/录屏完全隐身（人眼正常可见）。"""
    if os.name != "nt" or not hwnd:
        return False
    import ctypes
    from ctypes import wintypes

    try:
        user32 = ctypes.windll.user32
        fn = user32.SetWindowDisplayAffinity
        fn.argtypes = [wintypes.HWND, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        return bool(fn(wintypes.HWND(int(hwnd)), wintypes.DWORD(WDA_EXCLUDEFROMCAPTURE)))
    except Exception:
        return False


def filter_overlay_log(raw_text: str, level: int = logging.INFO) -> OverlayLogEntry | None:
    """过滤底层键鼠坐标噪音，仅保留适合向玩家实时展示的高层行动文案。"""
    text = str(raw_text or "").strip()
    if not text:
        return None
    ts = ""
    body = text
    m = _TS_PREFIX_RE.match(text)
    if m:
        ts, body = m.group(1), m.group(2).strip()
    if not body:
        return None

    # 严格屏蔽所有底层鼠标点击、视角相对移动、按键与坐标细节
    if any(tok in body for tok in _DROP_SUBSTRINGS):
        return None

    # 精简分节装饰符，让浮窗文案紧凑清晰
    clean = body.strip("=- ").strip()
    if not clean:
        return None
    # 去掉冗长括号内纯像素/技术调试参数（如 (dx=0.04, target=0.46...) 或 (1851, 62)）
    clean = re.sub(r"（[^）]*(?:dx=|target=|ref=|增益|px)[^）]*）", "", clean)
    clean = re.sub(r"\([^)]*(?:dx=|target=|ref=|px)[^)]*\)", "", clean)
    clean = re.sub(r"\s*->\s*-?\d+px", "", clean)
    clean = re.sub(r"\s{2,}", " ", clean).strip(" ：:")
    if not clean:
        return None

    if level >= logging.ERROR or any(k in clean for k in ("失败", "超时", "受阻", "硬拦截")):
        tone = "error"
    elif level >= logging.WARNING or any(k in clean for k in ("急停", "已停止", "警告", "跳过")):
        tone = "warn"
    elif body.startswith("===") or body.startswith("---") or "完成" in clean or "出发" in clean:
        tone = "accent"
    else:
        tone = "info"

    return OverlayLogEntry(timestamp=ts, message=clean, tone=tone)


def compute_log_overlay_geometry(
    client_origin: tuple[int, int],
    client_size: tuple[int, int],
    *,
    mode: str = DEFAULT_LOG_OVERLAY_MODE,
    window_rect: tuple[int, int, int, int] | None = None,
    dpr: float = 1.0,
    screen_rect: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """根据所选模式（inside / outside）计算悬浮日志窗 Qt 逻辑屏幕矩形 ``(x, y, w, h)``。

    - ``inside``（方案一）：停靠游戏客户区右上中段低遮挡区（y≈11%..23%，避开右上精力/按钮与右下战斗键位）；
    - ``outside``（方案二）：窗口化时优先贴靠游戏窗口正上方外沿或右侧外沿空白区（物理零覆盖游戏像素），
      若为全屏/外围无足够桌面空间则自动回落至 ``inside`` 内角。
    """
    scale = max(0.5, float(dpr))
    ox, oy = client_origin[0] / scale, client_origin[1] / scale
    cw, ch = client_size[0] / scale, client_size[1] / scale

    w_in = int(round(max(296.0, min(356.0, cw * 0.21))))
    h_in = 126

    if normalize_log_overlay_mode(mode) == "outside" and screen_rect is not None:
        sx, sy, sw, sh = screen_rect
        if window_rect is not None:
            wx0, wy0, wx1, wy1 = (v / scale for v in window_rect)
        else:
            wx0, wy0, wx1, wy1 = ox, max(sy, oy - 39.0 / scale), ox + cw, oy + ch

        gap = 8.0
        # 1) 优先贴游戏窗口正上方外沿（最适合 2K/4K 屏居中开 1080p 窗口，宽条极清爽）
        out_top_h = 108
        out_top_w = int(round(max(360.0, min(520.0, cw * 0.42))))
        if (wy0 - sy) >= (out_top_h + gap + 4):
            x0 = int(round(wx0 + (wx1 - wx0 - out_top_w) * 0.5))
            y0 = int(round(wy0 - out_top_h - gap))
            x0 = max(sx + 4, min(sx + sw - out_top_w - 4, x0))
            return x0, y0, out_top_w, out_top_h

        # 2) 其次贴游戏窗口右侧外沿空白区
        out_side_w = 308
        out_side_h = 132
        if (sx + sw - wx1) >= (out_side_w + gap + 4):
            x0 = int(round(wx1 + gap))
            y0 = int(round(max(sy + 8, oy + 12)))
            y0 = max(sy + 4, min(sy + sh - out_side_h - 4, y0))
            return x0, y0, out_side_w, out_side_h

        # 3) 再次贴游戏窗口正下方外沿
        if (sy + sh - wy1) >= (out_top_h + gap + 4):
            x0 = int(round(wx0 + (wx1 - wx0 - out_top_w) * 0.5))
            y0 = int(round(wy1 + gap))
            x0 = max(sx + 4, min(sx + sw - out_top_w - 4, x0))
            return x0, y0, out_top_w, out_top_h

    # 方案一（inside）或全屏无外沿空间时的安全回落：游戏客户区右上中段低遮挡区
    margin = 16.0
    x0 = int(round(ox + cw - w_in - margin))
    y0 = int(round(oy + max(108.0, ch * 0.115)))
    if screen_rect is not None:
        sx, sy, sw, sh = screen_rect
        x0 = max(sx + 4, min(sx + sw - w_in - 4, x0))
        y0 = max(sy + 4, min(sy + sh - h_in - 4, y0))
    return x0, y0, w_in, h_in


class FloatingLogOverlay(QWidget):
    """暗金侦探风透明悬浮日志窗（对截屏隐身 + 鼠标穿透 + 自动贴靠游戏窗口）。"""

    def __init__(
        self,
        *,
        mode: str = DEFAULT_LOG_OVERLAY_MODE,
        max_entries: int = 3,
        throttle_ms: int = 0,
    ) -> None:
        super().__init__(None)
        self._mode = normalize_log_overlay_mode(mode)
        self._max_entries = max(2, min(5, int(max_entries)))
        self._throttle_ms = max(0, min(1000, int(throttle_ms)))
        self._entries: deque[OverlayLogEntry] = deque(maxlen=self._max_entries)
        self._task_title = "自动化运行中"
        self._running = False
        self._win32_applied = False
        self._cached_game_hwnd: int = 0
        self._last_geom: tuple[int, int, int, int] | None = None
        self._is_offscreen = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.resize(336, 126)

        self._dock_timer = QTimer(self)
        self._dock_timer.setInterval(450)
        self._dock_timer.timeout.connect(self._sync_to_game_window)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._hide_after_finish)

        self._repaint_timer = QTimer(self)
        self._repaint_timer.setSingleShot(True)
        self._repaint_timer.timeout.connect(self.update)

    @property
    def throttle_ms(self) -> int:
        return self._throttle_ms

    def set_throttle_ms(self, ms: int) -> None:
        """设置悬浮窗合帧刷新节流间隔（0=即时，低配极速默认 400ms）。"""
        self._throttle_ms = max(0, min(1000, int(ms)))
        if self._throttle_ms <= 0 and self._repaint_timer.isActive():
            self._repaint_timer.stop()
            self.update()

    def _schedule_repaint(self) -> None:
        if self._throttle_ms <= 0:
            self.update()
            return
        if not self._repaint_timer.isActive():
            self._repaint_timer.start(self._throttle_ms)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def entries(self) -> list[OverlayLogEntry]:
        return list(self._entries)

    def set_mode(self, mode: str) -> None:
        self._mode = normalize_log_overlay_mode(mode)
        if self._mode == "off":
            self._dock_timer.stop()
            self._hide_timer.stop()
            self.hide()
            return
        if self._running and not self._is_offscreen:
            self._sync_to_game_window()
            if not self._dock_timer.isActive():
                self._dock_timer.start()
        self.update()

    def start_session(self, task_title: str = "自动化运行中") -> None:
        """任务启动时展示悬浮日志窗并开始自动贴靠游戏窗口。"""
        self._hide_timer.stop()
        self._running = True
        self._task_title = str(task_title or "自动化运行中").strip()
        self._entries.clear()
        self._entries.append(OverlayLogEntry("", f"已启动「{self._task_title}」，正在连接游戏画面…", "accent"))
        if self._mode == "off":
            self.hide()
            return
        if not self._is_offscreen:
            try:
                self._sync_to_game_window()
                self._dock_timer.start()
            except Exception:  # noqa: BLE001 - 悬浮窗异常绝不能拖垮主程序
                self.hide()
        self.update()

    def end_session(self, ok: bool, summary: str = "") -> None:
        """任务结束后展示最终结论，停留 3.5 秒后自动淡出隐藏。"""
        self._running = False
        if summary:
            entry = filter_overlay_log(summary, logging.INFO if ok else logging.WARNING)
            if entry is not None:
                self._entries.append(entry)
        self.update()
        if self._mode != "off" and not self._is_offscreen and self.isVisible():
            self._hide_timer.start(3500)
        else:
            self._dock_timer.stop()
            self.hide()

    def push_log(self, raw_text: str, level: int = logging.INFO) -> bool:
        """接收主程序日志并过滤底层键鼠噪音；命中高层行动文案时刷新浮窗。"""
        entry = filter_overlay_log(raw_text, level)
        if entry is None:
            return False
        # 避免完全相同的相邻文案重复刷屏
        if self._entries and self._entries[-1].message == entry.message:
            return False
        self._entries.append(entry)
        self._schedule_repaint()
        return True

    def shutdown(self) -> None:
        self._dock_timer.stop()
        self._hide_timer.stop()
        self._repaint_timer.stop()
        self._running = False
        self.hide()
        self.close()

    def _hide_after_finish(self) -> None:
        if not self._running:
            self._dock_timer.stop()
            self.hide()

    def _ensure_win32_stealth(self) -> None:
        if self._win32_applied or self._is_offscreen:
            return
        hwnd = int(self.winId())
        if hwnd:
            apply_win32_clickthrough(hwnd, enabled=True)
            apply_exclude_from_capture(hwnd)
            self._win32_applied = True

    def _sync_to_game_window(self) -> None:
        if self._mode == "off" or self._is_offscreen:
            if self.isVisible():
                self.hide()
            return
        geom = fast_window_geometry(self._cached_game_hwnd) if self._cached_game_hwnd else None
        if geom is None or geom[0]:
            wins = find_game_windows(include_minimized=False)
            if not wins:
                self._cached_game_hwnd = 0
                if self.isVisible():
                    self.hide()
                return
            w0 = wins[0]
            self._cached_game_hwnd = w0.hwnd
            is_min = w0.is_minimized
            is_fg = w0.is_foreground
            w_rect = w0.rect
            c_origin = w0.client_origin
            c_size = w0.client_size
        else:
            is_min, is_fg, w_rect, c_origin, c_size = geom

        if is_min or c_size[0] <= 0 or c_size[1] <= 0:
            if self.isVisible():
                self.hide()
            return
        # 游戏不在前台且方案一为内浮时自动隐藏，避免盖住用户正在看的其它软件
        if self._mode == "inside" and not is_fg:
            if self.isVisible():
                self.hide()
            return

        screen = QGuiApplication.primaryScreen()
        dpr = float(screen.devicePixelRatio()) if screen is not None else 1.0
        s_rect: tuple[int, int, int, int] | None = None
        if screen is not None:
            g = screen.availableGeometry()
            s_rect = (g.x(), g.y(), g.width(), g.height())
            # 多屏场景下匹配游戏窗口中心所在的屏幕
            cx_log = (c_origin[0] + c_size[0] * 0.5) / max(0.5, dpr)
            cy_log = (c_origin[1] + c_size[1] * 0.5) / max(0.5, dpr)
            for sc in QGuiApplication.screens():
                ag = sc.availableGeometry()
                if ag.contains(int(cx_log), int(cy_log)):
                    dpr = float(sc.devicePixelRatio())
                    s_rect = (ag.x(), ag.y(), ag.width(), ag.height())
                    break

        x, y, w, h = compute_log_overlay_geometry(
            c_origin,
            c_size,
            mode=self._mode,
            window_rect=w_rect,
            dpr=dpr,
            screen_rect=s_rect,
        )
        new_geom = (x, y, w, h)
        need_update = False
        if self._last_geom != new_geom:
            self._last_geom = new_geom
            self.setGeometry(x, y, w, h)
            need_update = True
        if not self.isVisible():
            self.show()
            self._ensure_win32_stealth()
            need_update = True
        if need_update:
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)

        if T.is_liquid_glass():
            paint_liquid_glass(p, r, radius=10.0, highlight=self._running, tint_alpha=215 if T.is_light_theme() else 178)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qc(T.NAVY, 240) if T.is_light_theme() else qc(T.INK, 212))
            p.drawRoundedRect(r, 8.0, 8.0)
            if self._running:
                paint_ornate_frame(p, r, qc(T.GOLD, 185), corner=8.0, notch=False)
            else:
                paint_silver_frame(p, r, radius=8.0)

        # 顶栏状态条：呼吸点 + 任务名 + F8 急停微标（避开四角暗金雕花角标）
        hdr_h = 28.0
        dot_color = qc(T.JADE if self._running else T.GOLD_HI)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(dot_color.red(), dot_color.green(), dot_color.blue(), 60))
        p.drawEllipse(QPointF(r.left() + 20, r.top() + 16), 6.2, 6.2)
        p.setBrush(dot_color)
        p.drawEllipse(QPointF(r.left() + 20, r.top() + 16), 3.2, 3.2)

        p.setFont(font("sans", 8.8, bold=True))
        p.setPen(qc(T.GOLD_HI))
        badge_w = 58.0
        title_w = max(80.0, r.width() - 48.0 - badge_w)
        state_prefix = "运行中" if self._running else "已结束"
        title_txt = p.fontMetrics().elidedText(
            f"{state_prefix} · {self._task_title}",
            Qt.TextElideMode.ElideRight,
            int(title_w),
        )
        p.drawText(QRectF(r.left() + 31, r.top() + 6, title_w, 20), flags(A.AlignLeft, A.AlignVCenter), title_txt)

        p.setFont(font("sans", 7.8))
        p.setPen(qc(T.MIST))
        p.drawText(QRectF(r.right() - badge_w - 16, r.top() + 6, badge_w, 20), flags(A.AlignRight, A.AlignVCenter), "F8 急停")

        # 细分隔线
        p.setPen(QPen(qc(T.GOLD, 70), 0.8))
        p.drawLine(QPointF(r.left() + 15, r.top() + hdr_h + 2), QPointF(r.right() - 15, r.top() + hdr_h + 2))

        # 主体：最多 3 条精简高层进度（最新一条高亮）
        items = list(self._entries)[-self._max_entries:]
        y_cursor = r.top() + hdr_h + 7.0
        row_h = max(20.0, (r.bottom() - y_cursor - 10.0) / max(1, self._max_entries))
        tone_map = {
            "info": T.IVORY,
            "accent": T.GOLD_HI,
            "warn": T.LOG_WARN,
            "error": T.LOG_ERROR,
        }
        for idx, entry in enumerate(items):
            is_latest = idx == len(items) - 1
            base_hex = tone_map.get(entry.tone, T.IVORY)
            col = qc(base_hex, 245 if is_latest else 165)
            p.setFont(font("sans", 8.6 if is_latest else 8.1, bold=is_latest))
            p.setPen(col)
            prefix = f"{entry.timestamp} " if entry.timestamp else "• "
            avail_w = max(80.0, r.width() - 32.0)
            line_txt = p.fontMetrics().elidedText(prefix + entry.message, Qt.TextElideMode.ElideRight, int(avail_w))
            p.drawText(QRectF(r.left() + 16, y_cursor, avail_w, row_h), flags(A.AlignLeft, A.AlignVCenter), line_txt)
            y_cursor += row_h
