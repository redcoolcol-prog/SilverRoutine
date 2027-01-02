"""「白银之城」风格装饰控件：鎏金描边卡片、罗盘徽记、序号行程卡、印章状态、侦探风按钮等。"""

from __future__ import annotations

import math
import random

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPoint, QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import (
    QColor,
    QKeyEvent,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QRegion,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from svhp.gui import theme as T
from svhp.gui.theme import font, qc

_AA = QPainter.RenderHint.Antialiasing
_NOPEN = Qt.PenStyle.NoPen
_NOBRUSH = Qt.BrushStyle.NoBrush
A = Qt.AlignmentFlag

# 全局页面切换动效风格（由 LauncherWindow 同步 prefs，支持 "parallax" | "sweep" | "none"）
_GLOBAL_TRANSITION_STYLE: str = "parallax"


def global_transition_style() -> str:
    return _GLOBAL_TRANSITION_STYLE


def set_global_transition_style(style: str) -> None:
    global _GLOBAL_TRANSITION_STYLE
    key = str(style or "").strip().lower()
    _GLOBAL_TRANSITION_STYLE = key if key in ("parallax", "sweep", "none") else "parallax"


def flags(*items) -> int:
    """兼容新旧 PySide6 枚举，把对齐/文本标志合并为 int。"""
    out = 0
    for f in items:
        out |= int(getattr(f, "value", f))
    return out


def diamond(cx: float, cy: float, r: float) -> QPolygonF:
    return QPolygonF([QPointF(cx, cy - r), QPointF(cx + r, cy), QPointF(cx, cy + r), QPointF(cx - r, cy)])


def star_path(cx: float, cy: float, r_out: float, r_in: float, points: int = 4, rot: float = -90.0) -> QPainterPath:
    path = QPainterPath()
    for i in range(points * 2):
        r = r_out if i % 2 == 0 else r_in
        a = math.radians(rot + i * 180.0 / points)
        pt = QPointF(cx + r * math.cos(a), cy + r * math.sin(a))
        path.moveTo(pt) if i == 0 else path.lineTo(pt)
    path.closeSubpath()
    return path


def _chamfer_path(r: QRectF, cut: float = 10.0) -> QPainterPath:
    """生成 45° 双切角（左上、右下切角）机能风外框路径。"""
    c = max(3.0, min(float(cut), r.width() * 0.18, r.height() * 0.28))
    x0, y0, x1, y1 = r.left(), r.top(), r.right(), r.bottom()
    path = QPainterPath()
    path.moveTo(x0 + c, y0)
    path.lineTo(x1, y0)
    path.lineTo(x1, y1 - c)
    path.lineTo(x1 - c, y1)
    path.lineTo(x0, y1)
    path.lineTo(x0, y0 + c)
    path.closeSubpath()
    return path


def paint_ornate_frame(p: QPainter, r: QRectF, color: QColor, *, corner: float = 12.0, notch: bool = True) -> None:
    """按当前主题 frame_style 分流绘制卡片饰框：ornate（雕花）/ chamfer（45°机能切角）/ minimal（素笺细框）。"""
    style = T.current_theme().frame_style
    p.save()
    p.setRenderHint(_AA)
    p.setBrush(_NOBRUSH)
    rr = r.adjusted(0.5, 0.5, -0.5, -0.5)

    if style == "chamfer":
        # 天青曜墨 · 东方机能：45° 精密切角外框 + 四角极细瞄准刻度 + 顶部 2px 天青流光细线 + 朱砂微印
        faint = QColor(color)
        faint.setAlpha(min(faint.alpha(), 90))
        p.setPen(QPen(faint, 1.0))
        p.drawPath(_chamfer_path(rr, cut=min(11.0, corner)))

        # 顶部 2px 能量微光条
        top_g = QLinearGradient(rr.left() + 14, rr.top(), rr.right() - 10, rr.top())
        top_g.setColorAt(0.0, QColor(color.red(), color.green(), color.blue(), 220))
        top_g.setColorAt(0.55, QColor(color.red(), color.green(), color.blue(), 110))
        top_g.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 18))
        p.setPen(QPen(top_g, 1.8))
        p.drawLine(QPointF(rr.left() + min(11.0, corner) + 2, rr.top() + 0.6), QPointF(rr.right() - 8, rr.top() + 0.6))

        # 左上 / 右下极细瞄准角标刻度
        p.setPen(QPen(color, 1.25))
        tick = min(10.0, corner * 0.85)
        p.drawLine(QPointF(rr.right() - tick, rr.top() + 3.5), QPointF(rr.right() - 3.5, rr.top() + 3.5))
        p.drawLine(QPointF(rr.right() - 3.5, rr.top() + 3.5), QPointF(rr.right() - 3.5, rr.top() + tick))
        p.drawLine(QPointF(rr.left() + 3.5, rr.bottom() - tick), QPointF(rr.left() + 3.5, rr.bottom() - 3.5))
        p.drawLine(QPointF(rr.left() + 3.5, rr.bottom() - 3.5), QPointF(rr.left() + tick, rr.bottom() - 3.5))
        if notch:
            p.setPen(_NOPEN)
            p.setBrush(qc(T.CRIMSON, 215))
            p.drawRect(QRectF(rr.right() - 16, rr.top() + 3.0, 4.0, 4.0))
        p.restore()
        return

    if style == "minimal":
        # 月白素笺 · 轻盈日间：干净细圆角青灰描边 + 顶部极淡黛青强调线 + 可选朱砂微点
        border = QColor(color)
        border.setAlpha(min(border.alpha(), 130))
        p.setPen(QPen(border, 1.0))
        p.drawRoundedRect(rr, 7.0, 7.0)
        top_g = QLinearGradient(rr.left() + 18, rr.top(), rr.right() - 18, rr.top())
        top_g.setColorAt(0.0, qc(T.GOLD, 0))
        top_g.setColorAt(0.5, qc(T.GOLD, 110))
        top_g.setColorAt(1.0, qc(T.GOLD, 0))
        p.setPen(QPen(top_g, 1.4))
        p.drawLine(QPointF(rr.left() + 14, rr.top() + 0.8), QPointF(rr.right() - 14, rr.top() + 0.8))
        if notch:
            p.setPen(_NOPEN)
            p.setBrush(qc(T.CRIMSON, 195))
            p.drawEllipse(QPointF(rr.center().x(), rr.top() + 0.8), 2.3, 2.3)
        p.restore()
        return

    # 默认 ornate：雾都鎏金经典新艺术折线与菱形微钉
    faint = QColor(color)
    faint.setAlpha(min(faint.alpha(), 68))
    p.setPen(QPen(faint, 1))
    p.drawRoundedRect(rr, 4, 4)
    p.setPen(QPen(color, 1.15))
    x0, y0, x1, y1 = r.left() + 3, r.top() + 3, r.right() - 3, r.bottom() - 3
    for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        p.drawLine(QPointF(x, y), QPointF(x + dx * corner, y))
        p.drawLine(QPointF(x, y), QPointF(x, y + dy * corner))
        p.setBrush(color)
        p.drawPolygon(diamond(x + dx * 4.2, y + dy * 4.2, 1.6))
        p.setBrush(_NOBRUSH)
    if notch:
        cx, ty = r.center().x(), r.top() + 0.5
        p.drawLine(QPointF(cx - 26, ty), QPointF(cx - 7, ty))
        p.drawLine(QPointF(cx + 7, ty), QPointF(cx + 26, ty))
        p.setBrush(color)
        p.drawPolygon(diamond(cx, ty, 3.0))
    p.restore()


def paint_silver_frame(p: QPainter, r: QRectF, *, highlight: bool = False, radius: float = 6.0) -> None:
    """次级容器细框（跟随当前主题几何风格与深浅对比）。"""
    style = T.current_theme().frame_style
    is_light = T.is_light_theme()
    p.save()
    p.setRenderHint(_AA)
    p.setBrush(_NOBRUSH)
    rr = r.adjusted(0.5, 0.5, -0.5, -0.5)
    if is_light:
        border = qc(T.GOLD if highlight else T.SILVER_LO, 195 if highlight else 210)
        p.setPen(QPen(border, 1.1 if highlight else 1.0))
        p.drawRoundedRect(rr, max(6.0, radius), max(6.0, radius))
        if highlight:
            p.setPen(QPen(qc(T.GOLD, 95), 1.0))
            p.drawLine(QPointF(rr.left() + 14, rr.top() + 1.0), QPointF(rr.right() - 14, rr.top() + 1.0))
        p.restore()
        return

    border = qc(T.GOLD if highlight else T.SILVER_LO, 185 if highlight else 105)
    p.setPen(QPen(border, 1.0))
    if style == "chamfer":
        p.drawPath(_chamfer_path(rr, cut=7.0))
    else:
        p.drawRoundedRect(rr, radius, radius)
    top_g = QLinearGradient(r.left() + 18, r.top(), r.right() - 18, r.top())
    top_g.setColorAt(0.0, qc(T.SILVER, 0))
    top_g.setColorAt(0.5, qc(T.GOLD_HI if highlight else T.SILVER, 110 if highlight else 62))
    top_g.setColorAt(1.0, qc(T.SILVER, 0))
    p.setPen(QPen(top_g, 1.0))
    p.drawLine(QPointF(r.left() + 14, r.top() + 1.0), QPointF(r.right() - 14, r.top() + 1.0))
    p.restore()


def paint_liquid_glass(
    p: QPainter,
    r: QRectF,
    *,
    radius: float = 11.0,
    highlight: bool = False,
    accent: str | None = None,
    tint_alpha: int = 128,
) -> None:
    """液态玻璃（Liquid Glass）光学材质绘制：自动适配深色通透折射与浅色磨砂瓷白玻璃。"""
    p.save()
    p.setRenderHint(_AA)
    is_light = T.is_light_theme()
    clip = QPainterPath()
    if T.current_theme().frame_style == "chamfer" and not is_light:
        clip = _chamfer_path(r, cut=min(10.0, radius))
    else:
        clip.addRoundedRect(r, radius, radius)

    if is_light:
        body = QLinearGradient(r.topLeft(), r.bottomRight())
        if accent:
            body.setColorAt(0.0, qc(accent, 115))
            body.setColorAt(0.5, QColor(255, 255, 255, min(238, tint_alpha + 88)))
            body.setColorAt(1.0, QColor(238, 245, 244, min(232, tint_alpha + 82)))
        else:
            body.setColorAt(0.0, QColor(255, 255, 255, min(238, tint_alpha + 92)))
            body.setColorAt(0.5, QColor(246, 250, 249, min(226, tint_alpha + 78)))
            body.setColorAt(1.0, QColor(234, 242, 240, min(220, tint_alpha + 72)))
        p.setPen(_NOPEN)
        p.setBrush(body)
        p.drawPath(clip)

        p.save()
        p.setClipPath(clip)
        spec_h = max(12.0, min(36.0, r.height() * 0.36))
        spec = QLinearGradient(r.left(), r.top(), r.left(), r.top() + spec_h)
        spec.setColorAt(0.0, QColor(255, 255, 255, 170))
        spec.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillRect(QRectF(r.left(), r.top(), r.width(), spec_h), spec)
        p.restore()

        p.setBrush(_NOBRUSH)
        rim = QLinearGradient(r.topLeft(), r.bottomRight())
        rim.setColorAt(0.0, qc(T.GOLD if highlight else "#FFFFFF", 220 if highlight else 235))
        rim.setColorAt(0.5, qc(T.GOLD if highlight else T.SILVER_LO, 195 if highlight else 185))
        rim.setColorAt(1.0, qc(T.GOLD_HI if highlight else T.SILVER, 165 if highlight else 120))
        p.setPen(QPen(rim, 1.2 if highlight else 1.0))
        p.drawRoundedRect(r.adjusted(0.6, 0.6, -0.6, -0.6), radius, radius)
        p.restore()
        return

    # 深色主题液态折射玻璃体
    body = QLinearGradient(r.topLeft(), r.bottomRight())
    if accent:
        body.setColorAt(0.0, qc(accent, min(96, tint_alpha // 2 + 26)))
        body.setColorAt(0.45, qc(T.NAVY, tint_alpha))
        body.setColorAt(1.0, qc(T.INK, min(188, tint_alpha + 28)))
    else:
        body.setColorAt(0.0, qc(T.SILVER, 40 if highlight else 26))
        body.setColorAt(0.38, qc(T.NAVY, tint_alpha))
        body.setColorAt(1.0, qc(T.AZURE, 28 if highlight else 16))
    p.setPen(_NOPEN)
    p.setBrush(body)
    p.drawPath(clip)

    p.save()
    p.setClipPath(clip)
    spec_h = max(14.0, min(42.0, r.height() * 0.42))
    spec = QLinearGradient(r.left(), r.top(), r.left(), r.top() + spec_h)
    spec.setColorAt(0.0, QColor(240, 248, 255, 54 if highlight else 36))
    spec.setColorAt(0.45, QColor(210, 230, 255, 16 if highlight else 10))
    spec.setColorAt(1.0, QColor(210, 230, 255, 0))
    p.fillRect(QRectF(r.left(), r.top(), r.width(), spec_h), spec)

    bot_h = max(8.0, min(18.0, r.height() * 0.18))
    bot = QLinearGradient(r.left(), r.bottom() - bot_h, r.left(), r.bottom())
    bot.setColorAt(0.0, qc(T.GOLD_HI if highlight else T.SILVER, 0))
    bot.setColorAt(1.0, qc(T.GOLD_HI if highlight else T.SILVER, 32 if highlight else 20))
    p.fillRect(QRectF(r.left(), r.bottom() - bot_h, r.width(), bot_h), bot)
    p.restore()

    p.setBrush(_NOBRUSH)
    p.setPen(QPen(QColor(5, 9, 20, 95), 1.0))
    p.drawRoundedRect(r.adjusted(1.5, 1.5, -1.5, -1.5), max(1.0, radius - 1.5), max(1.0, radius - 1.5))

    rim = QLinearGradient(r.topLeft(), r.bottomRight())
    if highlight:
        rim.setColorAt(0.0, QColor(255, 252, 240, 230))
        rim.setColorAt(0.45, qc(T.GOLD_HI, 215))
        rim.setColorAt(1.0, qc(T.SILVER, 175))
    else:
        rim.setColorAt(0.0, qc(T.SILVER, 185))
        rim.setColorAt(0.35, qc(T.SILVER_LO, 115))
        rim.setColorAt(0.75, qc(T.SILVER_LO, 82))
        rim.setColorAt(1.0, qc(T.GOLD_HI, 130))
    p.setPen(QPen(rim, 1.25 if highlight else 1.1))
    if T.current_theme().frame_style == "chamfer":
        p.drawPath(_chamfer_path(r.adjusted(0.6, 0.6, -0.6, -0.6), cut=min(10.0, radius)))
    else:
        p.drawRoundedRect(r.adjusted(0.6, 0.6, -0.6, -0.6), radius, radius)
    p.restore()


def paint_feature_icon(
    p: QPainter,
    rect: QRectF,
    icon_id: str,
    color: QColor,
    *,
    active: bool = False,
) -> None:
    """程序化绘制原创维多利亚侦探风线性矢量图标（零外部图片依赖，高 DPI 锐利）。

    支持导航图标：``itinerary`` / ``activities`` / ``dossier`` / ``settings`` / ``codex``；
    支持玩法图标：``map_radar`` / ``redvine`` / ``coffee`` / ``hilbert`` / ``copilot`` / ``auto`` / ``hybrid``。
    """
    p.save()
    p.setRenderHint(_AA)
    cx, cy = rect.center().x(), rect.center().y()
    u = min(rect.width(), rect.height()) / 24.0  # 24×24 标准网格缩放因子

    if active:
        glow = QRadialGradient(QPointF(cx, cy), 12.0 * u)
        glow.setColorAt(0.0, QColor(color.red(), color.green(), color.blue(), 60))
        glow.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 0))
        p.setPen(_NOPEN)
        p.setBrush(glow)
        p.drawEllipse(QPointF(cx, cy), 12.0 * u, 12.0 * u)

    stroke = max(1.2, 1.45 * u)
    pen = QPen(color, stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    thin = QPen(QColor(color.red(), color.green(), color.blue(), 170), max(0.9, 1.05 * u), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    fill_soft = QColor(color.red(), color.green(), color.blue(), 46 if active else 28)

    def pt(dx: float, dy: float) -> QPointF:
        return QPointF(cx + dx * u, cy + dy * u)

    key = (icon_id or "").strip().lower()
    if key == "itinerary":
        # 复古侦探怀表：表冠小环 + 精致表盘 + 指针 + 四向刻度
        p.setPen(pen)
        p.setBrush(fill_soft)
        p.drawEllipse(pt(0, 1.2), 7.6 * u, 7.6 * u)
        p.setBrush(_NOBRUSH)
        p.drawArc(QRectF(cx - 2.3 * u, cy - 10.6 * u, 4.6 * u, 4.0 * u), 0, 180 * 16)
        p.drawLine(pt(0, -6.5), pt(0, -8.4))
        p.drawLine(pt(5.8, -4.6), pt(7.0, -5.8))
        # 表针（指向 10:10 优雅夹角）
        p.drawLine(pt(0, 1.2), pt(0, -3.2))
        p.drawLine(pt(0, 1.2), pt(3.6, 2.8))
        p.setPen(thin)
        for dx, dy in ((0, -5.6), (0, 7.8), (-6.0, 1.2), (6.0, 1.2)):
            p.drawPoint(pt(dx, dy))
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawEllipse(pt(0, 1.2), 1.3 * u, 1.3 * u)

    elif key == "activities":
        # 雾都尖塔与双星：白银之城尖顶拱楼 + 夜空四芒星
        p.setPen(pen)
        p.setBrush(fill_soft)
        tower = QPolygonF([
            pt(0, -9.2), pt(2.6, -4.0), pt(2.6, 7.6), pt(-2.6, 7.6), pt(-2.6, -4.0),
        ])
        p.drawPolygon(tower)
        # 两侧低翼拱廓
        p.setBrush(_NOBRUSH)
        p.drawLine(pt(-7.8, 7.6), pt(7.8, 7.6))
        p.drawPolyline(QPolygonF([pt(-6.8, 7.6), pt(-6.8, 0.4), pt(-4.6, -1.8), pt(-2.6, 0.4)]))
        p.drawPolyline(QPolygonF([pt(2.6, 0.4), pt(4.6, -1.8), pt(6.8, 0.4), pt(6.8, 7.6)]))
        # 拱门与钟窗
        p.setPen(thin)
        p.drawEllipse(pt(0, -1.5), 1.2 * u, 1.2 * u)
        p.drawLine(pt(0, 3.0), pt(0, 7.4))
        # 右上微星
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawPath(star_path(cx + 6.4 * u, cy - 6.2 * u, 2.6 * u, 0.8 * u))

    elif key == "dossier":
        # 行动卷宗：折角公文页 + 三行记录 + 底部火漆印章
        p.setPen(pen)
        p.setBrush(fill_soft)
        doc = QPolygonF([
            pt(-6.4, -8.6), pt(2.4, -8.6), pt(6.4, -4.6), pt(6.4, 8.6), pt(-6.4, 8.6),
        ])
        p.drawPolygon(doc)
        p.setBrush(_NOBRUSH)
        p.drawPolyline(QPolygonF([pt(2.4, -8.6), pt(2.4, -4.6), pt(6.4, -4.6)]))
        p.setPen(thin)
        p.drawLine(pt(-3.6, -2.4), pt(3.2, -2.4))
        p.drawLine(pt(-3.6, 0.8), pt(3.2, 0.8))
        p.drawLine(pt(-3.6, 4.0), pt(0.4, 4.0))
        # 右下火漆封印圆点
        p.setPen(pen)
        p.setBrush(color)
        p.drawEllipse(pt(3.1, 4.8), 1.7 * u, 1.7 * u)

    elif key in ("settings", "auto"):
        # 精工怀表齿轮：8 齿匀称轮齿 + 双同心精轴
        p.setPen(pen)
        p.setBrush(fill_soft)
        r_out, r_in = 8.4 * u, 5.8 * u
        path = QPainterPath()
        teeth = 8
        for i in range(teeth):
            a0 = math.radians(i * (360.0 / teeth) - 11.0)
            a1 = math.radians(i * (360.0 / teeth) + 11.0)
            a2 = math.radians(i * (360.0 / teeth) + 19.0)
            a3 = math.radians((i + 1) * (360.0 / teeth) - 19.0)
            pts = [
                QPointF(cx + r_out * math.cos(a0), cy + r_out * math.sin(a0)),
                QPointF(cx + r_out * math.cos(a1), cy + r_out * math.sin(a1)),
                QPointF(cx + r_in * math.cos(a2), cy + r_in * math.sin(a2)),
                QPointF(cx + r_in * math.cos(a3), cy + r_in * math.sin(a3)),
            ]
            if i == 0:
                path.moveTo(pts[0])
            else:
                path.lineTo(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
        path.closeSubpath()
        p.drawPath(path)
        p.setBrush(qc(T.INK, 220))
        p.drawEllipse(pt(0, 0), 3.1 * u, 3.1 * u)
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawEllipse(pt(0, 0), 1.1 * u, 1.1 * u)

    elif key == "codex":
        # 侦探守则：烫金精装典籍 + 书脊扣线 + 封面菱钻
        p.setPen(pen)
        p.setBrush(fill_soft)
        p.drawRoundedRect(QRectF(cx - 6.6 * u, cy - 8.4 * u, 13.2 * u, 16.8 * u), 2.0 * u, 2.0 * u)
        p.setPen(thin)
        p.drawLine(pt(-3.2, -8.2), pt(-3.2, 8.2))
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawPolygon(diamond(cx + 1.6 * u, cy - 1.2 * u, 2.7 * u))
        p.setPen(thin)
        p.drawLine(pt(-0.6, 4.2), pt(3.8, 4.2))

    elif key in ("map_radar", "copilot"):
        # 地图雷达扫描盘：同心测距环 + 十字星轨 + 扫描扇形微光 + 发现目标光点
        p.setPen(_NOPEN)
        sweep = QPainterPath()
        sweep.moveTo(pt(0, 0))
        sweep.arcTo(QRectF(cx - 8.4 * u, cy - 8.4 * u, 16.8 * u, 16.8 * u), 20, 62)
        sweep.closeSubpath()
        p.setBrush(QColor(color.red(), color.green(), color.blue(), 68 if active else 48))
        p.drawPath(sweep)
        p.setPen(pen)
        p.setBrush(_NOBRUSH)
        p.drawEllipse(pt(0, 0), 8.6 * u, 8.6 * u)
        p.setPen(thin)
        p.drawEllipse(pt(0, 0), 4.6 * u, 4.6 * u)
        p.drawLine(pt(-9.2, 0), pt(-6.0, 0))
        p.drawLine(pt(6.0, 0), pt(9.2, 0))
        p.drawLine(pt(0, -9.2), pt(0, -6.0))
        p.drawLine(pt(0, 6.0), pt(0, 9.2))
        # 扫描射线与目标点
        p.setPen(pen)
        p.drawLine(pt(0, 0), pt(6.2, -5.8))
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawEllipse(pt(0, 0), 1.4 * u, 1.4 * u)
        p.drawPolygon(diamond(cx + 3.2 * u, cy - 4.8 * u, 1.9 * u))

    elif key == "redvine":
        # 红藤秘弈：双张叠放侦探扑克牌 + 牌面菱钻花色
        p.save()
        p.translate(cx - 2.6 * u, cy + 0.4 * u)
        p.rotate(-14)
        p.setPen(thin)
        p.setBrush(QColor(color.red(), color.green(), color.blue(), 22))
        p.drawRoundedRect(QRectF(-4.6 * u, -6.8 * u, 9.2 * u, 13.6 * u), 1.6 * u, 1.6 * u)
        p.restore()

        p.save()
        p.translate(cx + 2.2 * u, cy - 0.2 * u)
        p.rotate(9)
        p.setPen(pen)
        p.setBrush(qc(T.INK, 230))
        p.drawRoundedRect(QRectF(-4.8 * u, -7.2 * u, 9.6 * u, 14.4 * u), 1.7 * u, 1.7 * u)
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawPolygon(diamond(0, 0, 2.7 * u))
        p.drawEllipse(QPointF(-2.6 * u, -4.6 * u), 0.9 * u, 0.9 * u)
        p.drawEllipse(QPointF(2.6 * u, 4.6 * u), 0.9 * u, 0.9 * u)
        p.restore()

    elif key == "coffee":
        # 咖啡工坊：手冲复古瓷杯 + 杯耳 + 托盘弧线 + 两缕优雅蒸汽
        p.setPen(pen)
        p.setBrush(fill_soft)
        cup = QPainterPath()
        cup.moveTo(pt(-6.2, -1.2))
        cup.lineTo(pt(4.6, -1.2))
        cup.lineTo(pt(3.6, 5.2))
        cup.quadTo(pt(-0.8, 7.2), pt(-5.2, 5.2))
        cup.closeSubpath()
        p.drawPath(cup)
        # 杯耳与托盘
        p.setBrush(_NOBRUSH)
        p.drawArc(QRectF(cx + 2.8 * u, cy - 0.3 * u, 4.8 * u, 4.6 * u), -90 * 16, 180 * 16)
        p.drawLine(pt(-7.6, 8.2), pt(6.2, 8.2))
        # 两缕细腻热气 S 曲线
        p.setPen(thin)
        for sx in (-2.6, 1.2):
            steam = QPainterPath()
            steam.moveTo(pt(sx, -3.2))
            steam.cubicTo(pt(sx - 1.5, -5.2), pt(sx + 1.5, -6.8), pt(sx, -8.8))
            p.drawPath(steam)

    elif key == "hilbert":
        # 希尔伯特旅馆：新艺术风旅馆拱门 + 复古黄铜钥匙 + 拱顶四芒微星
        p.setPen(pen)
        p.setBrush(fill_soft)
        arch = QPainterPath()
        arch.moveTo(pt(-6.6, 8.2))
        arch.lineTo(pt(-6.6, -1.6))
        arch.arcTo(QRectF(cx - 6.6 * u, cy - 8.2 * u, 13.2 * u, 13.2 * u), 180, -180)
        arch.lineTo(pt(6.6, 8.2))
        arch.closeSubpath()
        p.drawPath(arch)
        # 底部华丽门槛横线
        p.setBrush(_NOBRUSH)
        p.drawLine(pt(-8.2, 8.2), pt(8.2, 8.2))
        # 门内居中复古旅馆钥匙（环形钥首 + 竖直钥杆 + 右侧双齿钥牙）
        p.setPen(pen)
        p.setBrush(qc(T.INK, 230))
        p.drawEllipse(pt(0, -2.4), 2.5 * u, 2.5 * u)
        p.setBrush(_NOBRUSH)
        p.drawLine(pt(0, 0.2), pt(0, 6.2))
        p.drawLine(pt(0, 3.6), pt(2.6, 3.6))
        p.drawLine(pt(0, 5.5), pt(2.0, 5.5))
        # 拱顶上方精致四芒星徽记
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawPath(star_path(cx, cy - 9.4 * u, 2.1 * u, 0.65 * u))

    elif key == "pipeline":
        # 任务编排：三个串联菱形节点 + 流畅连线（象征自由组合工作流）
        p.setPen(pen)
        p.setBrush(_NOBRUSH)
        p.drawLine(pt(-5.2, -5.2), pt(0.0, 0.0))
        p.drawLine(pt(0.0, 0.0), pt(5.2, 5.2))
        p.setPen(thin)
        p.drawLine(pt(0.0, 0.0), pt(5.6, -5.2))
        p.setPen(pen)
        p.setBrush(fill_soft)
        p.drawPolygon(diamond(cx - 5.6 * u, cy - 5.6 * u, 2.8 * u))
        p.drawPolygon(diamond(cx, cy, 3.0 * u))
        p.drawPolygon(diamond(cx + 5.6 * u, cy + 5.6 * u, 2.8 * u))
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawPolygon(diamond(cx + 5.8 * u, cy - 5.6 * u, 2.0 * u))

    elif key == "stamina":
        # 历练清体力：交叉双刃 + 中央菱形星芒
        p.setPen(pen)
        p.setBrush(_NOBRUSH)
        p.drawLine(pt(-6.6, 6.6), pt(6.6, -6.6))
        p.drawLine(pt(6.6, 6.6), pt(-6.6, -6.6))
        p.drawLine(pt(-5.6, 2.2), pt(-2.2, 5.6))
        p.drawLine(pt(5.6, 2.2), pt(2.2, 5.6))
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawPath(star_path(cx, cy, 3.0 * u, 1.0 * u))

    elif key == "estate":
        # 城市地产：维多利亚尖顶塔楼与三扇拱窗
        p.setPen(pen)
        p.setBrush(fill_soft)
        p.drawPolygon(QPolygonF([pt(-7.0, 8.0), pt(-7.0, -1.8), pt(0, -8.4), pt(7.0, -1.8), pt(7.0, 8.0)]))
        p.setBrush(_NOBRUSH)
        p.drawLine(pt(-8.4, 8.0), pt(8.4, 8.0))
        p.drawRect(QRectF(cx - 2.0 * u, cy + 1.8 * u, 4.0 * u, 6.2 * u))
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawEllipse(pt(0, -2.5), 1.4 * u, 1.4 * u)

    elif key == "battle_pass":
        # 侦探行令：盾形勋章 + 内嵌四芒星
        p.setPen(pen)
        p.setBrush(fill_soft)
        shield = QPainterPath()
        shield.moveTo(pt(0, -8.6))
        shield.lineTo(pt(7.2, -5.2))
        shield.lineTo(pt(6.2, 2.6))
        shield.quadTo(pt(3.4, 6.8), pt(0, 8.8))
        shield.quadTo(pt(-3.4, 6.8), pt(-6.2, 2.6))
        shield.lineTo(pt(-7.2, -5.2))
        shield.closeSubpath()
        p.drawPath(shield)
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawPath(star_path(cx, cy - 0.5 * u, 3.8 * u, 1.3 * u))

    elif key == "gift":
        # 每日送礼：缎带礼盒与顶部蝴蝶结
        p.setPen(pen)
        p.setBrush(fill_soft)
        p.drawRoundedRect(QRectF(cx - 7.4 * u, cy - 3.0 * u, 14.8 * u, 3.8 * u), 1.4 * u, 1.4 * u)
        p.drawRoundedRect(QRectF(cx - 6.4 * u, cy + 0.8 * u, 12.8 * u, 7.2 * u), 1.4 * u, 1.4 * u)
        p.setBrush(_NOBRUSH)
        p.drawLine(pt(0, -3.0), pt(0, 8.0))
        bow = QPainterPath()
        bow.moveTo(pt(0, -3.0))
        bow.cubicTo(pt(-4.8, -8.6), pt(-6.4, -3.6), pt(0, -3.0))
        bow.cubicTo(pt(6.4, -3.6), pt(4.8, -8.6), pt(0, -3.0))
        p.drawPath(bow)

    elif key == "todo":
        # 待办事项：卷纸清单与勾选对勾
        p.setPen(pen)
        p.setBrush(fill_soft)
        p.drawRoundedRect(QRectF(cx - 6.8 * u, cy - 8.2 * u, 13.6 * u, 16.4 * u), 2.2 * u, 2.2 * u)
        p.setBrush(_NOBRUSH)
        p.drawPolyline(QPolygonF([pt(-3.6, -1.5), pt(-1.2, 1.0), pt(3.8, -3.6)]))
        p.setPen(thin)
        p.drawLine(pt(-3.4, 4.4), pt(3.8, 4.4))

    elif key == "night_time":
        # 调至深夜：新月弯钩 + 两颗微星
        p.setPen(pen)
        p.setBrush(fill_soft)
        moon = QPainterPath()
        moon.addEllipse(QRectF(cx - 7.0 * u, cy - 7.0 * u, 14.0 * u, 14.0 * u))
        cut = QPainterPath()
        cut.addEllipse(QRectF(cx - 2.6 * u, cy - 8.2 * u, 12.2 * u, 12.2 * u))
        p.drawPath(moon.subtracted(cut))
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawPath(star_path(cx + 4.4 * u, cy - 4.2 * u, 2.6 * u, 0.85 * u))
        p.drawEllipse(pt(6.2, 1.6), 1.0 * u, 1.0 * u)

    else:
        # 通用星棱兜底（hybrid 等扩展玩法）
        p.setPen(pen)
        p.setBrush(fill_soft)
        p.drawPath(star_path(cx, cy, 8.2 * u, 2.8 * u))
        p.setPen(_NOPEN)
        p.setBrush(color)
        p.drawEllipse(pt(0, 0), 1.6 * u, 1.6 * u)

    p.restore()


def _grab_transparent(widget: QWidget, size: QSize) -> QPixmap:
    """以透明底色抓取子页面（仅渲染 DrawChildren，彻底杜绝 Qt 默认灰白底造成的切页闪白）。"""
    dpr = widget.devicePixelRatioF() or 1.0
    w_px = max(1, int(round(size.width() * dpr)))
    h_px = max(1, int(round(size.height() * dpr)))
    pix = QPixmap(w_px, h_px)
    pix.setDevicePixelRatio(dpr)
    pix.fill(Qt.GlobalColor.transparent)
    widget.render(pix, QPoint(0, 0), QRegion(), QWidget.RenderFlag.DrawChildren)
    return pix


class _PageTransitionOverlay(QWidget):
    """置顶瞬态快照叠层：实时无缝铺底窗口 Backdrop + 视差景深缩放滑移 + 可选斜向流光幕布，彻底零闪白。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._old_pix: QPixmap | None = None
        self._new_pix: QPixmap | None = None
        self._progress: float = 1.0
        self._orientation: str = "vertical"
        self._direction: float = 1.0
        self._style: str = "parallax"
        self.hide()

    def _find_backdrop(self) -> Backdrop | None:
        cur = self.parentWidget()
        while cur is not None:
            if isinstance(cur, Backdrop):
                return cur
            cur = cur.parentWidget()
        return None

    def start_frame(
        self,
        old_pix: QPixmap,
        new_pix: QPixmap,
        *,
        orientation: str,
        direction: float,
        style: str,
    ) -> None:
        self._old_pix = old_pix
        self._new_pix = new_pix
        self._orientation = orientation
        self._direction = direction
        self._style = style
        self._progress = 0.0
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        self.update()

    def set_progress(self, value: float) -> None:
        self._progress = max(0.0, min(1.0, float(value)))
        self.update()

    def finish(self) -> None:
        self.hide()
        self._old_pix = None
        self._new_pix = None

    def _draw_scaled_page(self, p: QPainter, pix: QPixmap, dx: float, dy: float, scale: float, opacity: float) -> None:
        if opacity <= 0.005:
            return
        w, h = float(self.width()), float(self.height())
        p.save()
        p.setOpacity(max(0.0, min(1.0, opacity)))
        p.translate(w * 0.5 + dx, h * 0.5 + dy)
        p.scale(scale, scale)
        p.translate(-w * 0.5, -h * 0.5)
        p.drawPixmap(QPointF(0.0, 0.0), pix)
        p.restore()

    def paintEvent(self, _event) -> None:  # noqa: N802
        if self._old_pix is None or self._new_pix is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # 1) 先像素级无缝绘制主窗口 Backdrop 底图（盖住底层新页防重影，彻底零白闪）
        backdrop = self._find_backdrop()
        if backdrop is not None:
            offset = self.mapTo(backdrop, QPoint(0, 0))
            p.save()
            p.translate(-offset.x(), -offset.y())
            backdrop.paint_scene(p, backdrop.rect())
            p.restore()
        else:
            p.fillRect(self.rect(), qc(T.NIGHT))

        t = self._progress
        d = self._direction
        horiz = self._orientation == "horizontal"

        # 2) 退场旧页：反方向滑出 48px + 景深微缩 1.00 -> 0.95 + 淡出 1.0 -> 0.0
        old_shift = -d * 48.0 * t
        old_scale = 1.0 - 0.05 * t
        old_opacity = max(0.0, 1.0 - t * 1.12)
        self._draw_scaled_page(
            p,
            self._old_pix,
            old_shift if horiz else 0.0,
            0.0 if horiz else old_shift,
            old_scale,
            old_opacity,
        )

        # 3) 进场新页：目标方向 68px 滑入 + 景深回弹 0.98 -> 1.00 + 淡入 0.0 -> 1.0
        new_shift = d * 68.0 * (1.0 - t)
        new_scale = 0.98 + 0.02 * t
        new_opacity = min(1.0, t * 1.08)
        self._draw_scaled_page(
            p,
            self._new_pix,
            new_shift if horiz else 0.0,
            0.0 if horiz else new_shift,
            new_scale,
            new_opacity,
        )

        # 4) 流光幕布切页（sweep）：沿切页方向扫掠一道 120px 斜向半透明流光带（单次渐变零 GPU 负担）
        if self._style == "sweep":
            w, h = float(self.width()), float(self.height())
            band = 120.0
            sweep_hex = T.current_theme().sweep_color
            peak_alpha = int(round(125 * math.sin(t * math.pi)))
            if peak_alpha > 4:
                p.save()
                p.setPen(_NOPEN)
                if horiz:
                    travel = w + band * 2.0
                    cx = (-band + travel * t) if d > 0 else (w + band - travel * t)
                    slant = 36.0
                    poly = QPolygonF([
                        QPointF(cx - band * 0.5 + slant, 0.0),
                        QPointF(cx + band * 0.5 + slant, 0.0),
                        QPointF(cx + band * 0.5 - slant, h),
                        QPointF(cx - band * 0.5 - slant, h),
                    ])
                    grad = QLinearGradient(cx - band * 0.5, 0.0, cx + band * 0.5, 0.0)
                else:
                    travel = h + band * 2.0
                    cy = (-band + travel * t) if d > 0 else (h + band - travel * t)
                    slant = 42.0
                    poly = QPolygonF([
                        QPointF(0.0, cy - band * 0.5 + slant),
                        QPointF(w, cy - band * 0.5 - slant),
                        QPointF(w, cy + band * 0.5 - slant),
                        QPointF(0.0, cy + band * 0.5 + slant),
                    ])
                    grad = QLinearGradient(0.0, cy - band * 0.5, 0.0, cy + band * 0.5)
                grad.setColorAt(0.0, qc(sweep_hex, 0))
                grad.setColorAt(0.5, qc(sweep_hex, peak_alpha))
                grad.setColorAt(1.0, qc(sweep_hex, 0))
                p.setBrush(grad)
                p.drawPolygon(poly)
                p.restore()


class AnimatedStackedWidget(QStackedWidget):
    """支持视差景深（parallax）/ 流光幕布（sweep）/ 瞬切（none）的页面栈（100% 兼容 QStackedWidget）。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        orientation: str = "vertical",
        duration_ms: int = 320,
        slide_px: int = 68,
        transition_style: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._orientation = orientation
        self._duration_ms = max(80, int(duration_ms))
        self._slide_px = max(0, int(slide_px))
        self._local_style: str | None = transition_style
        self._overlay = _PageTransitionOverlay(self)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(self._duration_ms)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.Type.OutQuint)
        self._anim.valueChanged.connect(self._overlay.set_progress)
        self._anim.finished.connect(self._overlay.finish)

    @property
    def transition_style(self) -> str:
        return self._local_style if self._local_style is not None else _GLOBAL_TRANSITION_STYLE

    def set_transition_style(self, style: str | None) -> None:
        if style is None:
            self._local_style = None
            return
        key = str(style or "").strip().lower()
        self._local_style = key if key in ("parallax", "sweep", "none") else "parallax"

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._overlay.isVisible():
            self._overlay.setGeometry(self.rect())

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802
        prev_idx = self.currentIndex()
        if index == prev_idx or index < 0 or index >= self.count():
            super().setCurrentIndex(index)
            return

        style = self.transition_style
        # 零动效瞬切或不可见（初始化 / offscreen 单元测试）时直接瞬切，零抓图零开销
        if style == "none" or not self.isVisible() or self.width() <= 0 or self.height() <= 0:
            self._anim.stop()
            self._overlay.finish()
            super().setCurrentIndex(index)
            return

        sz = self.size()
        if self._anim.state() == QVariantAnimation.State.Running and self._overlay.isVisible():
            self._anim.stop()
            self._overlay.hide()
        old_w = self.widget(prev_idx)
        old_pix = _grab_transparent(old_w, sz) if old_w is not None else QPixmap(sz)

        super().setCurrentIndex(index)
        new_w = self.widget(index)
        if new_w is None:
            return
        new_w.setGeometry(self.rect())
        new_pix = _grab_transparent(new_w, sz)

        direction = 1.0 if index > prev_idx else -1.0
        self._anim.setDuration(340 if style == "sweep" else 320)
        self._overlay.start_frame(
            old_pix,
            new_pix,
            orientation=self._orientation,
            direction=direction,
            style=style,
        )
        self._anim.start()

    def setCurrentWidget(self, widget: QWidget) -> None:  # noqa: N802
        idx = self.indexOf(widget)
        if idx >= 0:
            self.setCurrentIndex(idx)
        else:
            super().setCurrentWidget(widget)


class Backdrop(QWidget):
    """三套主题自适应底图（带离屏 QPixmap 缓存，按尺寸/DPR/液态玻璃/主题 ID 精准缓存）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        rng = random.Random(1897)
        self._stars = [(rng.random(), rng.random() ** 1.7, rng.uniform(0.4, 1.5), rng.randint(35, 145)) for _ in range(135)]
        self._cache_key: tuple[int, int, float, bool, str] | None = None
        self._cache_pix: QPixmap | None = None

    def invalidate_cache(self) -> None:
        self._cache_key = None
        self._cache_pix = None
        self.update()

    def _render_scene_direct(self, p: QPainter, rect) -> None:
        """实际矢量绘制完整背景（仅尺寸、液态玻璃或主题变化时调用一次）。"""
        p.save()
        p.setRenderHint(_AA)
        w, h = float(rect.width()), float(rect.height())
        glass = T.is_liquid_glass()
        theme = T.current_theme()

        if theme.id == "moonlight_porcelain":
            # 月白素笺：宣纸月白至素雾浅青渐变 + 克制远山留白弧线
            g = QLinearGradient(0, 0, w * 0.3, h)
            g.setColorAt(0.0, qc(T.INK))
            g.setColorAt(0.6, qc("#EDF2F0" if glass else "#F0F4F1"))
            g.setColorAt(1.0, qc(T.NIGHT))
            p.fillRect(rect, g)

            glow_top = QRadialGradient(QPointF(w * 0.85, h * 0.08), w * 0.48)
            glow_top.setColorAt(0.0, qc(T.ROYAL, 145 if glass else 90))
            glow_top.setColorAt(1.0, qc(T.ROYAL, 0))
            p.fillRect(rect, glow_top)

            glow_bot = QRadialGradient(QPointF(w * 0.14, h * 0.90), w * 0.40)
            glow_bot.setColorAt(0.0, qc(T.GOLD, 28 if glass else 16))
            glow_bot.setColorAt(1.0, qc(T.GOLD, 0))
            p.fillRect(rect, glow_bot)

            # 右上克制水墨同心远山弧
            cx, cy = w * 0.90, h * 0.05
            p.setBrush(_NOBRUSH)
            for i, rad in enumerate((130, 195, 270)):
                p.setPen(QPen(qc(T.GOLD, 32 - i * 7), 1.0))
                p.drawEllipse(QPointF(cx, cy), rad, rad)
            p.setPen(QPen(qc(T.SILVER_LO, 185), 1))
            p.drawRect(QRectF(0.5, 0.5, w - 1, h - 1))
            p.restore()
            return

        if theme.id == "celadon_ink":
            # 天青曜墨 · 东方机能：玄墨青黑底 + 天青径向能量晕 + 精密战术点阵 + 朱砂微晕
            g = QLinearGradient(0, 0, w * 0.28, h)
            g.setColorAt(0.0, qc("#080C0F" if glass else T.INK))
            g.setColorAt(0.55, qc("#0E171D" if glass else T.NIGHT))
            g.setColorAt(1.0, qc("#132128" if glass else "#121C22"))
            p.fillRect(rect, g)

            glow_cyan = QRadialGradient(QPointF(w * 0.84, h * 0.10), w * 0.52)
            glow_cyan.setColorAt(0.0, qc(T.GOLD, 64 if glass else 42))
            glow_cyan.setColorAt(0.5, qc(T.ROYAL, 95 if glass else 68))
            glow_cyan.setColorAt(1.0, qc(T.ROYAL, 0))
            p.fillRect(rect, glow_cyan)

            glow_vermilion = QRadialGradient(QPointF(w * 0.18, h * 0.90), w * 0.36)
            glow_vermilion.setColorAt(0.0, qc(T.CRIMSON, 32 if glass else 20))
            glow_vermilion.setColorAt(1.0, qc(T.CRIMSON, 0))
            p.fillRect(rect, glow_vermilion)

            # 轻量精密等距微点阵（东方战术终端质感）
            p.setPen(_NOPEN)
            p.setBrush(qc(T.GOLD, 28 if glass else 20))
            step = 44
            for gx in range(28, int(w), step):
                for gy in range(28, int(h), step):
                    if ((gx // step) + (gy // step)) % 2 == 0:
                        p.drawRect(QRectF(gx, gy, 1.3, 1.3))

            # 右上同心战术瞄准刻度环
            cx, cy = w * 0.88, h * 0.06
            p.setBrush(_NOBRUSH)
            for i, rad in enumerate((105, 162, 238)):
                p.setPen(QPen(qc(T.GOLD if i != 1 else T.SILVER, (42 if glass else 30) - i * 6), 1.0))
                p.drawEllipse(QPointF(cx, cy), rad, rad)
            p.setPen(QPen(qc(T.GOLD, 38), 1.0))
            for k in range(36):
                a = math.radians(k * 10)
                r1 = 162 + (12 if k % 3 == 0 else 5)
                p.drawLine(QPointF(cx + 162 * math.cos(a), cy + 162 * math.sin(a)), QPointF(cx + r1 * math.cos(a), cy + r1 * math.sin(a)))
            p.setPen(QPen(qc(T.GOLD, 90) if glass else qc(T.SILVER_LO, 130), 1))
            p.drawRect(QRectF(0.5, 0.5, w - 1, h - 1))
            p.restore()
            return

        # 默认 victorian_gold：雾都鎏金经典午夜蓝星空钟表盘
        g = QLinearGradient(0, 0, w * 0.25 if glass else 0, h)
        if glass:
            g.setColorAt(0.0, QColor("#091124"))
            g.setColorAt(0.48, QColor("#101D3D"))
            g.setColorAt(1.0, QColor("#182B54"))
        else:
            g.setColorAt(0, qc(T.INK))
            g.setColorAt(0.58, qc(T.NIGHT))
            g.setColorAt(1, qc("#162040"))
        p.fillRect(rect, g)

        glow = QRadialGradient(QPointF(w * 0.84, h * 0.08), w * 0.55)
        glow.setColorAt(0, qc(T.ROYAL, 128 if glass else 85))
        glow.setColorAt(1, qc(T.ROYAL, 0))
        p.fillRect(rect, glow)

        silver_glow = QRadialGradient(QPointF(w * 0.16, h * 0.88), w * 0.48)
        silver_glow.setColorAt(0, QColor(168, 208, 255, 62 if glass else 24))
        silver_glow.setColorAt(1, qc(T.SILVER, 0))
        p.fillRect(rect, silver_glow)

        if glass:
            orb_cyan = QRadialGradient(QPointF(w * 0.56, h * 0.34), w * 0.36)
            orb_cyan.setColorAt(0.0, QColor(110, 178, 255, 58))
            orb_cyan.setColorAt(0.55, QColor(88, 132, 232, 24))
            orb_cyan.setColorAt(1.0, QColor(88, 132, 232, 0))
            p.fillRect(rect, orb_cyan)

            orb_gold = QRadialGradient(QPointF(w * 0.82, h * 0.78), w * 0.30)
            orb_gold.setColorAt(0.0, qc(T.GOLD, 52))
            orb_gold.setColorAt(1.0, qc(T.GOLD, 0))
            p.fillRect(rect, orb_gold)

            p.setBrush(_NOBRUSH)
            wave = QPainterPath()
            wave.moveTo(w * 0.15, h * 0.62)
            wave.cubicTo(w * 0.42, h * 0.44, w * 0.68, h * 0.74, w * 1.02, h * 0.48)
            wg = QLinearGradient(w * 0.15, 0, w, 0)
            wg.setColorAt(0.0, QColor(200, 228, 255, 0))
            wg.setColorAt(0.45, QColor(215, 236, 255, 42))
            wg.setColorAt(0.75, qc(T.GOLD_HI, 38))
            wg.setColorAt(1.0, QColor(200, 228, 255, 0))
            p.setPen(QPen(wg, 2.2))
            p.drawPath(wave)

        p.setPen(_NOPEN)
        for x, y, s, a in self._stars:
            p.setBrush(qc(T.GOLD_HI if s > 1.28 else T.SILVER, a))
            p.drawEllipse(QPointF(x * w, y * h), s, s)

        cx, cy = w * 0.88, h * 0.04
        p.setBrush(_NOBRUSH)
        for i, rad in enumerate((110, 160, 230, 310)):
            p.setPen(QPen(qc(T.SILVER if i % 2 else T.GOLD, (44 if glass else 32) - i * 5), 1))
            p.drawEllipse(QPointF(cx, cy), rad, rad)
        p.setPen(QPen(qc(T.GOLD, 34 if glass else 28), 1))
        for k in range(72):
            a = math.radians(k * 5)
            r1 = 160 + (14 if k % 6 == 0 else 6)
            p.drawLine(QPointF(cx + 160 * math.cos(a), cy + 160 * math.sin(a)), QPointF(cx + r1 * math.cos(a), cy + r1 * math.sin(a)))

        fog = QLinearGradient(0, h * 0.74, 0, h)
        fog.setColorAt(0, qc(T.SILVER, 0))
        fog.setColorAt(1, qc(T.SILVER, 24 if glass else 16))
        p.fillRect(QRectF(0, h * 0.74, w, h * 0.26), fog)
        p.setPen(QPen(QColor(214, 232, 255, 130) if glass else qc(T.SILVER_LO, 130), 1))
        p.drawRect(QRectF(0.5, 0.5, w - 1, h - 1))
        p.restore()

    def _ensure_cached_pixmap(self, width: int, height: int) -> QPixmap | None:
        if width <= 0 or height <= 0:
            return None
        dpr = round(float(self.devicePixelRatioF() or 1.0), 3)
        key = (int(width), int(height), dpr, T.is_liquid_glass(), T.current_theme_id())
        if self._cache_key == key and self._cache_pix is not None and not self._cache_pix.isNull():
            return self._cache_pix
        pw = max(1, int(round(width * dpr)))
        ph = max(1, int(round(height * dpr)))
        pix = QPixmap(pw, ph)
        pix.setDevicePixelRatio(dpr)
        pix.fill(qc(T.INK))
        cp = QPainter(pix)
        try:
            self._render_scene_direct(cp, QRectF(0, 0, float(width), float(height)))
        finally:
            cp.end()
        self._cache_key = key
        self._cache_pix = pix
        return pix

    def paint_scene(self, p: QPainter, rect) -> None:
        """绘制完整窗口背景场景（优先命中离屏 QPixmap 缓存，供自身与切页过渡叠层共享）。"""
        pix = self._ensure_cached_pixmap(int(rect.width()), int(rect.height()))
        if pix is not None:
            p.drawPixmap(rect.topLeft(), pix)
        else:
            self._render_scene_direct(p, rect)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        self.paint_scene(p, self.rect())


class Sidebar(QWidget):
    """可折叠侧边栏，内置 260ms OutBack 弹性纵轴追随激活指示条。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._indicator_y: float = -1.0
        self._indicator_h: float = 40.0
        self._indicator_target: QWidget | None = None
        self._ind_anim = QVariantAnimation(self)
        self._ind_anim.setDuration(260)
        self._ind_anim.setEasingCurve(QEasingCurve.Type.OutBack)
        self._ind_anim.valueChanged.connect(self._on_ind_val)

    def _on_ind_val(self, val) -> None:
        self._indicator_y = float(val)
        self.update()

    def animate_indicator_to(self, target: QWidget | None, *, animate: bool = True) -> None:
        self._indicator_target = target
        if target is None:
            self._indicator_y = -1.0
            self.update()
            return
        pos = target.mapTo(self, QPoint(0, 0))
        dest_y = float(pos.y() + 8)
        self._indicator_h = max(24.0, float(target.height() - 16))
        if (
            not animate
            or _GLOBAL_TRANSITION_STYLE == "none"
            or not self.isVisible()
            or self._indicator_y < 0.0
        ):
            self._ind_anim.stop()
            self._indicator_y = dest_y
            self.update()
            return
        self._ind_anim.stop()
        self._ind_anim.setStartValue(self._indicator_y)
        self._ind_anim.setEndValue(dest_y)
        self._ind_anim.start()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._indicator_target is not None:
            self.animate_indicator_to(self._indicator_target, animate=False)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        is_light = T.is_light_theme()
        if is_light:
            p.fillRect(self.rect(), qc(T.NIGHT, 232 if T.is_liquid_glass() else 255))
            p.setPen(QPen(qc(T.SILVER_LO, 200), 1))
            p.drawLine(self.width() - 1, 0, self.width() - 1, self.height())
        elif T.is_liquid_glass():
            sg = QLinearGradient(0, 0, self.width(), self.height())
            sg.setColorAt(0.0, qc(T.SILVER, 24))
            sg.setColorAt(0.45, qc(T.INK, 128))
            sg.setColorAt(1.0, qc(T.AZURE, 20))
            p.fillRect(self.rect(), sg)
            g = QLinearGradient(0, 0, 0, self.height())
            g.setColorAt(0, qc(T.SILVER, 15))
            g.setColorAt(0.3, qc(T.SILVER, 110))
            g.setColorAt(0.75, qc(T.GOLD_HI, 105))
            g.setColorAt(1, qc(T.SILVER, 15))
            p.setPen(QPen(g, 1))
            p.drawLine(self.width() - 1, 0, self.width() - 1, self.height())
        else:
            p.fillRect(self.rect(), qc(T.INK, 155))
            g = QLinearGradient(0, 0, 0, self.height())
            g.setColorAt(0, qc(T.SILVER_LO, 0))
            g.setColorAt(0.3, qc(T.SILVER_LO, 110))
            g.setColorAt(0.7, qc(T.GOLD_LO, 120))
            g.setColorAt(1, qc(T.SILVER_LO, 0))
            p.setPen(QPen(g, 1))
            p.drawLine(self.width() - 1, 0, self.width() - 1, self.height())

        # 弹性纵轴追随激活指示胶囊
        if self._indicator_y >= 0.0:
            bar_x = 5.0 if self.width() <= 80 else 10.0
            bar_rect = QRectF(bar_x, self._indicator_y, 3.5, self._indicator_h)
            if not is_light:
                p.setPen(_NOPEN)
                p.setBrush(qc(T.GOLD, 55))
                p.drawRoundedRect(bar_rect.adjusted(-2.5, -2.0, 2.5, 2.0), 3.0, 3.0)
            p.setPen(_NOPEN)
            p.setBrush(qc(T.GOLD if is_light else T.GOLD_HI))
            p.drawRoundedRect(bar_rect, 1.8, 1.8)


class Emblem(QWidget):
    """程序化绘制的罗盘八芒星徽记（原创图形，非游戏素材）。"""

    def __init__(self, size: int = 64, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        s = self.width()
        c, r = s / 2, s / 2 - 1.5
        gold = QLinearGradient(0, 0, s, s)
        gold.setColorAt(0, qc(T.GOLD_HI))
        gold.setColorAt(0.5, qc(T.GOLD))
        gold.setColorAt(1, qc(T.GOLD_LO))
        p.setPen(QPen(gold, max(1.0, s / 48)))
        p.setBrush(_NOBRUSH)
        p.drawEllipse(QPointF(c, c), r, r)
        p.drawEllipse(QPointF(c, c), r * 0.78, r * 0.78)
        for k in range(24):
            a = math.radians(k * 15)
            p.drawLine(QPointF(c + r * 0.78 * math.cos(a), c + r * 0.78 * math.sin(a)), QPointF(c + r * 0.88 * math.cos(a), c + r * 0.88 * math.sin(a)))
        p.setPen(_NOPEN)
        p.setBrush(qc(T.GOLD_LO, 220))
        p.drawPath(star_path(c, c, r * 0.62, r * 0.12, rot=-45))
        p.setBrush(gold)
        p.drawPath(star_path(c, c, r * 0.95, r * 0.16))
        p.setBrush(qc(T.INK))
        p.drawEllipse(QPointF(c, c), r * 0.16, r * 0.16)
        p.setBrush(qc(T.GOLD_HI))
        p.drawEllipse(QPointF(c, c), r * 0.07, r * 0.07)


class OrnateCard(QFrame):
    """半透明午夜蓝卡片：``variant='gold'`` 鎏金主卡饰框，``variant='silver'`` 极简液银玻璃框。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        notch: bool = True,
        alpha: int = 168,
        variant: str = "gold",
    ) -> None:
        super().__init__(parent)
        self._notch = notch
        self._alpha = alpha
        self._variant = variant

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        is_light = T.is_light_theme()
        style = T.current_theme().frame_style
        if T.is_liquid_glass():
            paint_liquid_glass(
                p,
                r,
                radius=12.0 if self._variant == "silver" else 11.0,
                highlight=(self._variant == "gold"),
                tint_alpha=116 if self._variant == "silver" else 132,
            )
            return
        if is_light:
            p.setPen(_NOPEN)
            p.setBrush(qc(T.NAVY, 248 if self._variant == "gold" else 242))
            p.drawRoundedRect(r, 7, 7)
            if self._variant == "gold":
                paint_ornate_frame(p, r, qc(T.GOLD, 165), corner=10.0, notch=self._notch)
            else:
                paint_silver_frame(p, r, radius=7.0)
            return
        if self._variant == "silver":
            p.setPen(_NOPEN)
            p.setBrush(qc(T.NIGHT, self._alpha))
            if style == "chamfer":
                p.drawPath(_chamfer_path(r, cut=7.0))
            else:
                p.drawRoundedRect(r, 6, 6)
            paint_silver_frame(p, r, radius=6.0)
        else:
            p.setPen(_NOPEN)
            p.setBrush(qc(T.NAVY, self._alpha))
            if style == "chamfer":
                p.drawPath(_chamfer_path(r, cut=11.0))
            else:
                p.drawRoundedRect(r, 4, 4)
            paint_ornate_frame(p, r, qc(T.GOLD, 175), corner=11.0, notch=self._notch)


class _HoverButton(QAbstractButton):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._hover = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover = False
        self.update()
        super().leaveEvent(event)


class NavButton(_HoverButton):
    def __init__(self, glyph: str, title: str, subtitle: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.glyph, self.title, self.subtitle = glyph, title, subtitle
        self._collapsed = False
        self.setCheckable(True)
        self.setFixedHeight(54)
        self.setToolTip(f"{title} · {subtitle}")

    def set_collapsed(self, collapsed: bool) -> None:
        val = bool(collapsed)
        if val != self._collapsed:
            self._collapsed = val
            self.setFixedHeight(48 if val else 54)
            self.updateGeometry()
            self.update()

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(68 if self._collapsed else 200, 48 if self._collapsed else 54)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        is_light = T.is_light_theme()
        on = self.isChecked()
        collapsed = self._collapsed or self.width() <= 84
        r = QRectF(self.rect()).adjusted(8 if collapsed else 12, 4, -8 if collapsed else -10, -4)
        if on:
            if is_light:
                p.setPen(_NOPEN)
                p.setBrush(qc(T.ROYAL, 210))
                p.drawRoundedRect(r, 7, 7)
            else:
                g = QLinearGradient(r.topLeft(), r.topRight())
                g.setColorAt(0, qc(T.GOLD, 64))
                g.setColorAt(0.75, qc(T.GOLD, 18))
                g.setColorAt(1, qc(T.GOLD, 0))
                p.setPen(_NOPEN)
                p.setBrush(g)
                p.drawRoundedRect(r, 6, 6)
            if not collapsed:
                p.setPen(_NOPEN)
                p.setBrush(qc(T.CRIMSON if T.current_theme().frame_style == "chamfer" else (T.GOLD if is_light else T.GOLD_HI)))
                p.drawPolygon(diamond(r.right() - 10, r.center().y(), 3.0))
        elif self._hover:
            p.setPen(_NOPEN)
            p.setBrush(qc(T.GOLD if is_light else T.SILVER, 22 if is_light else 18))
            p.drawRoundedRect(r, 6, 6)

        if collapsed:
            icon_rect = QRectF(r.center().x() - 11.5, r.center().y() - 11.5, 23, 23)
            icon_col = qc(T.GOLD_HI if on else (T.GOLD if self._hover else (T.SILVER if not is_light else T.MIST)))
            if self.glyph in ("itinerary", "pipeline", "activities", "dossier", "settings", "codex"):
                paint_feature_icon(p, icon_rect, self.glyph, icon_col, active=(on or self._hover))
            else:
                p.setPen(icon_col)
                p.setFont(font("serif", 13.5))
                p.drawText(r, flags(A.AlignCenter), self.glyph)
            return

        icon_rect = QRectF(r.left() + 14, r.center().y() - 11.5, 23, 23)
        icon_col = qc(T.GOLD_HI if on else (T.GOLD if self._hover else (T.MIST if is_light else T.SILVER)))
        if self.glyph in ("itinerary", "pipeline", "activities", "dossier", "settings", "codex"):
            paint_feature_icon(p, icon_rect, self.glyph, icon_col, active=(on or self._hover))
        else:
            p.setPen(icon_col)
            p.setFont(font("serif", 13.5))
            p.drawText(QRectF(r.left() + 14, r.top(), 26, r.height()), flags(A.AlignCenter), self.glyph)
        p.setPen(qc(T.GOLD_HI if (on and is_light) else (T.IVORY if (on or self._hover) else T.MIST)))
        p.setFont(font("sans", 10.4, bold=on))
        p.drawText(QRectF(r.left() + 46, r.top() + 5, r.width() - 56, 22), flags(A.AlignLeft, A.AlignVCenter), self.title)
        sub_font = font("mono", 6.8, spacing=1.6) if T.current_theme().frame_style == "chamfer" else font("title", 7, spacing=2.0)
        p.setPen(qc(T.GOLD if on else (T.MIST if is_light else T.SILVER_LO)))
        p.setFont(sub_font)
        p.drawText(QRectF(r.left() + 46, r.top() + 26, r.width() - 56, 16), flags(A.AlignLeft, A.AlignVCenter), self.subtitle)


STATE_STYLE: dict[str, tuple[str, str]] = {
    "idle": ("待 命", T.MIST),
    "off": ("未 选", T.GOLD_LO),
    "planned": ("已核对", T.AZURE),
    "running": ("进行中", T.GOLD_HI),
    "done": ("已完成", T.JADE),
    "failed": ("受 阻", T.CRIMSON),
}


def state_style(key: str) -> tuple[str, str]:
    """实时按当前主题语义色解析行程卡印章状态。"""
    table = {
        "idle": ("待 命", T.MIST),
        "off": ("未 选", T.GOLD_LO),
        "planned": ("已核对", T.AZURE),
        "running": ("进行中", T.GOLD_HI),
        "done": ("已完成", T.JADE),
        "failed": ("受 阻", T.CRIMSON),
    }
    return table.get(key, ("待 命", T.MIST))


class StepCard(_HoverButton):
    """行程卡：序号 + 标题与摘要 + 右上勾选 + 可选「配置 ⚙」按钮 + 右下倾斜印章状态。"""

    config_clicked = Signal()

    def __init__(self, index: int, title: str, desc: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.index, self.title, self.desc = index, title, desc
        self.state, self._pulse = "idle", 0.0
        self._anim_paused = False
        self._has_config = False
        self._config_label = "配置"
        self._config_tip = ""
        self._config_hover = False
        self._config_rect = QRectF()
        self.setCheckable(True)
        self.setChecked(True)
        self.setMinimumHeight(86)
        self.setMouseTracking(True)
        self.setToolTip(desc)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)

    def set_has_config(self, enabled: bool, *, label: str = "配置", tooltip: str = "") -> None:
        self._has_config = bool(enabled)
        self._config_label = label or "配置"
        self._config_tip = tooltip or ""
        self.update()

    def _compute_config_rect(self) -> QRectF:
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        return QRectF(r.right() - 102, r.top() + 9, 64, 24)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._has_config:
            self._config_rect = self._compute_config_rect()
            hit = self._config_rect.contains(event.position())
            if hit != self._config_hover:
                self._config_hover = hit
                if hit and self._config_tip:
                    self.setToolTip(self._config_tip)
                else:
                    self.setToolTip(self.desc)
                self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._config_hover = False
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if (
            self._has_config
            and self.isEnabled()
            and event.button() == Qt.MouseButton.LeftButton
            and self._compute_config_rect().contains(event.position())
        ):
            event.accept()
            self.config_clicked.emit()
            return
        super().mousePressEvent(event)

    def set_animation_paused(self, paused: bool) -> None:
        self._anim_paused = bool(paused)
        if self._anim_paused:
            self._timer.stop()
        elif self.state == "running" and not self._timer.isActive():
            self._timer.start()

    def set_state(self, state: str, detail: str = "") -> None:
        self.state = state if state in STATE_STYLE else "idle"
        self.setToolTip(detail or self.desc)
        if self.state == "running" and not self._anim_paused:
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _tick(self) -> None:
        self._pulse = (self._pulse + 0.08) % 1.0
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        on = self.isChecked()
        is_light = T.is_light_theme()
        style = T.current_theme().frame_style

        if T.is_liquid_glass():
            paint_liquid_glass(
                p,
                r,
                radius=12.0,
                highlight=(on and self._hover and self.isEnabled()),
                accent=T.ROYAL if on else None,
                tint_alpha=132 if on else 102,
            )
            if self.state == "running":
                glow = QLinearGradient(r.topLeft(), r.bottomRight())
                a = int(32 + 48 * (0.5 + 0.5 * math.sin(self._pulse * 2 * math.pi)))
                glow.setColorAt(0, qc(T.GOLD, a))
                glow.setColorAt(0.6, qc(T.SILVER, a // 2))
                glow.setColorAt(1, qc(T.GOLD, 0))
                p.setPen(_NOPEN)
                p.setBrush(glow)
                p.drawRoundedRect(r, 12, 12)
        elif is_light:
            g = QLinearGradient(r.topLeft(), r.topRight())
            if on:
                g.setColorAt(0.0, qc(T.ROYAL, 175))
                g.setColorAt(0.45, qc(T.NAVY, 250))
                g.setColorAt(1.0, qc(T.NAVY, 255))
            else:
                g.setColorAt(0.0, qc(T.NIGHT, 215))
                g.setColorAt(1.0, qc(T.NAVY, 230))
            p.setPen(_NOPEN)
            p.setBrush(g)
            p.drawRoundedRect(r, 7, 7)
            if self.state == "running":
                a = int(26 + 38 * (0.5 + 0.5 * math.sin(self._pulse * 2 * math.pi)))
                p.setBrush(qc(T.GOLD, a))
                p.drawRoundedRect(r, 7, 7)
            if on:
                paint_ornate_frame(p, r, qc(T.GOLD_HI if self._hover else T.GOLD, 190), corner=9, notch=False)
            else:
                paint_silver_frame(p, r, highlight=(self._hover and self.isEnabled()), radius=7.0)
        else:
            g = QLinearGradient(r.topLeft(), r.topRight())
            g.setColorAt(0, qc(T.ROYAL, 155 if on else 45))
            g.setColorAt(0.55, qc(T.NAVY, 215 if on else 145))
            g.setColorAt(1, qc(T.NAVY, 235 if on else 155))
            p.setPen(_NOPEN)
            p.setBrush(g)
            if style == "chamfer":
                p.drawPath(_chamfer_path(r, cut=10.0))
            else:
                p.drawRoundedRect(r, 4, 4)
            if self.state == "running":
                glow = QLinearGradient(r.topLeft(), r.bottomRight())
                a = int(30 + 48 * (0.5 + 0.5 * math.sin(self._pulse * 2 * math.pi)))
                glow.setColorAt(0, qc(T.GOLD, a))
                glow.setColorAt(0.6, qc(T.SILVER, a // 2))
                glow.setColorAt(1, qc(T.GOLD, 0))
                p.setBrush(glow)
                p.drawRoundedRect(r, 4, 4)
            if on:
                frame = T.GOLD_HI if (self._hover and self.isEnabled()) else T.GOLD
                paint_ornate_frame(p, r, qc(frame, 210 if self._hover else 185), corner=11, notch=False)
            else:
                paint_silver_frame(p, r, highlight=(self._hover and self.isEnabled()), radius=4.0)

        num_w = 66.0
        num_font = font("mono", 22, bold=True) if style == "chamfer" else font("numeral", 25)
        p.setFont(num_font)
        p.setPen(qc(T.GOLD_HI if on else (T.MIST if is_light else T.SILVER_LO), 235 if on else 150))
        p.drawText(QRectF(r.left(), r.top(), num_w, r.height()), flags(A.AlignCenter), f"{self.index:02d}")
        x = r.left() + num_w
        p.setPen(QPen(qc(T.GOLD if on else T.SILVER_LO, 105), 1))
        p.drawLine(QPointF(x, r.top() + 14), QPointF(x, r.bottom() - 14))
        p.setPen(_NOPEN)
        p.setBrush(qc(T.GOLD if on else T.SILVER_LO, 165))
        p.drawPolygon(diamond(x, r.center().y(), 2.6))

        right_reserve = 114.0
        text_w = max(80.0, r.right() - (x + 14) - right_reserve)
        p.setPen(qc(T.IVORY if on else T.MIST))
        p.setFont(font("sans", 11.0, bold=True))
        p.drawText(QRectF(x + 14, r.top() + 10, text_w, 25), flags(A.AlignLeft, A.AlignVCenter), self.title)
        p.setPen(qc(T.MIST if on else (T.GOLD_LO if is_light else T.SILVER_LO), 240 if on else 170))
        p.setFont(font("sans", 8.6))
        p.drawText(
            QRectF(x + 14, r.top() + 38, text_w + 10, r.height() - 44),
            flags(A.AlignLeft, A.AlignTop, Qt.TextFlag.TextWordWrap),
            self.desc,
        )

        # 可选右侧精巧「⚙ 配置」胶囊热区（打开右侧抽屉，不误切换勾选）
        if self._has_config:
            self._config_rect = self._compute_config_rect()
            cr = self._config_rect
            p.setPen(QPen(qc(T.GOLD_HI if self._config_hover else T.GOLD, 215 if self._config_hover else 145), 1.0))
            p.setBrush(qc(T.GOLD, 42 if self._config_hover else 20) if not is_light else qc(T.ROYAL, 235 if self._config_hover else 155))
            p.drawRoundedRect(cr, 5, 5)
            p.setPen(qc(T.GOLD_HI if (self._config_hover or not is_light) else T.GOLD))
            p.setFont(font("sans", 8.2, bold=self._config_hover))
            p.drawText(cr, flags(A.AlignCenter), f"⚙ {self._config_label}")

        dx, dy = r.right() - 20, r.top() + 20
        p.setPen(QPen(qc(T.GOLD if on else T.SILVER_LO), 1.2))
        p.setBrush(qc(T.GOLD) if on else _NOBRUSH)
        p.drawPolygon(diamond(dx, dy, 6.2))
        if on:
            p.setPen(_NOPEN)
            p.setBrush(qc("#FFFFFF" if is_light else T.INK))
            p.drawPolygon(diamond(dx, dy, 2.3))

        key = self.state if (on or self.state != "idle") else "off"
        label, color = state_style(key)
        p.save()
        p.translate(r.right() - 56, r.bottom() - 22)
        p.rotate(-6)
        stamp = QRectF(-36, -12, 72, 24)
        p.setBrush(_NOBRUSH)
        p.setPen(QPen(qc(color, 220), 1.25))
        p.drawRoundedRect(stamp, 3, 3)
        p.setPen(QPen(qc(color, 120), 0.75))
        p.drawRoundedRect(stamp.adjusted(2.5, 2.5, -2.5, -2.5), 2, 2)
        p.setPen(qc(color))
        p.setFont(font("serif", 9.0, bold=True, spacing=1.2))
        p.drawText(stamp, flags(A.AlignCenter), label)
        p.restore()


class ModeSwitch(QWidget):
    """演练 / 实机 分段开关（实机为绯红鎏金，演练为皇家蓝）。"""

    toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._live = False
        self.setFixedSize(248, 42)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def isLive(self) -> bool:  # noqa: N802
        return self._live

    def setLive(self, live: bool) -> None:  # noqa: N802
        if bool(live) != self._live:
            self._live = bool(live)
            self.update()
            self.toggled.emit(self._live)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            self.setLive(event.position().x() > self.width() / 2)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        if not self.isEnabled():
            p.setOpacity(0.5)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        rad = r.height() / 2
        p.setPen(QPen(qc(T.GOLD_LO), 1))
        p.setBrush(qc(T.INK, 170))
        p.drawRoundedRect(r, rad, rad)
        half = r.width() / 2
        seg = QRectF(r.left() + (half if self._live else 0), r.top(), half, r.height()).adjusted(3, 3, -3, -3)
        g = QLinearGradient(seg.topLeft(), seg.bottomLeft())
        if self._live:
            g.setColorAt(0, qc(T.CRIMSON))
            g.setColorAt(1, qc("#5E1D17"))
        else:
            g.setColorAt(0, qc(T.AZURE))
            g.setColorAt(1, qc(T.ROYAL))
        p.setPen(QPen(qc(T.GOLD_HI), 1))
        p.setBrush(g)
        p.drawRoundedRect(seg, seg.height() / 2, seg.height() / 2)
        p.setFont(font("serif", 10, bold=True, spacing=1.0))
        for i, text in enumerate(("演练模式", "实机模式")):
            active = (i == 1) == self._live
            p.setPen(qc(T.IVORY if active else T.MIST))
            p.drawText(QRectF(r.left() + i * half, r.top(), half, r.height()), flags(A.AlignCenter), text)


class DiamondCheck(_HoverButton):
    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setText(text)
        self.setCheckable(True)
        self.setMinimumHeight(32)

    def sizeHint(self) -> QSize:  # noqa: N802
        from PySide6.QtGui import QFontMetrics

        fm = QFontMetrics(font("sans", 9))
        lines = self.text().splitlines() or [""]
        max_w = max(fm.horizontalAdvance(line) for line in lines)
        h = max(32, len(lines) * (fm.height() + 3) + 8)
        return QSize(max_w + 36, h)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        en = self.isEnabled()
        cy = self.height() / 2
        p.setPen(QPen(qc(T.GOLD if en else T.GOLD_LO), 1.2))
        p.setBrush(qc(T.GOLD) if self.isChecked() else _NOBRUSH)
        p.drawPolygon(diamond(12, cy, 7))
        if self.isChecked():
            p.setPen(_NOPEN)
            p.setBrush(qc("#FFFFFF" if T.is_light_theme() else T.INK))
            p.drawPolygon(diamond(12, cy, 2.6))
        p.setPen(qc(T.IVORY if en else T.MIST, 255 if en else 120))
        p.setFont(font("sans", 9))
        p.drawText(QRectF(28, 0, self.width() - 28, self.height()), flags(A.AlignLeft, A.AlignVCenter, Qt.TextFlag.TextWordWrap), self.text())


class GoldButton(_HoverButton):
    """分层胶囊按钮：primary 为鎏金实底菱钉主角，danger 为绯红实底，普通次级按钮为极简液银描边。"""

    def __init__(
        self,
        text: str,
        *,
        primary: bool = False,
        danger: bool = False,
        compact: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setText(text)
        self.primary = primary
        self.danger = danger
        self.compact = compact
        self.setFixedHeight(32 if compact else 40)
        self.setMinimumWidth(88 if compact else 112)

    def set_danger(self, danger: bool) -> None:
        if bool(danger) != self.danger:
            self.danger = bool(danger)
            self.update()

    def _text_font(self):
        if self.primary or self.danger:
            spacing = 2.4 if len(self.text().replace(" ", "")) <= 4 else 1.0
            return font("serif", 10.8 if not self.compact else 9.5, bold=True, spacing=spacing)
        return font("sans", 9.0 if self.compact else 9.5, bold=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        from PySide6.QtGui import QFontMetrics

        f = self._text_font()
        tw = QFontMetrics(f).horizontalAdvance(self.text())
        pad = 54 if (self.primary or self.danger) else (28 if self.compact else 36)
        min_w = 140 if (self.primary or self.danger) else (88 if self.compact else 108)
        return QSize(max(min_w, int(tw) + pad), 32 if self.compact else 40)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.updateGeometry()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        if not self.isEnabled():
            p.setOpacity(0.42)
        r = QRectF(self.rect()).adjusted(1.2, 1.2, -1.2, -1.2)
        rad = r.height() / 2 if (self.primary or self.danger) else 6.0
        hot = self._hover and self.isEnabled()

        if self.danger:
            g = QLinearGradient(r.topLeft(), r.bottomLeft())
            g.setColorAt(0, qc("#DC5844"))
            g.setColorAt(0.55, qc(T.CRIMSON))
            g.setColorAt(1, qc("#8F2920" if T.is_light_theme() else "#6E2018"))
            p.setBrush(g)
            p.setPen(QPen(qc("#FFFFFF" if T.is_light_theme() else (T.GOLD_HI if hot else T.GOLD)), 1.6 if hot else 1.2))
            p.drawRoundedRect(r, rad, rad)
            p.setBrush(_NOBRUSH)
            p.setPen(QPen(qc("#FFFFFF" if T.is_light_theme() else T.GOLD_HI, 130), 0.8))
            p.drawRoundedRect(r.adjusted(3.5, 3.5, -3.5, -3.5), rad - 3.5, rad - 3.5)
            p.setPen(_NOPEN)
            p.setBrush(qc("#FFFFFF" if T.is_light_theme() else T.GOLD_HI))
            for x in (r.left() + 15, r.right() - 15):
                p.drawPolygon(diamond(x, r.center().y(), 2.8))
            p.setPen(qc("#FFFFFF" if T.is_light_theme() else T.IVORY))
            p.setFont(self._text_font())
            p.drawText(r.adjusted(22, 0, -22, 0), flags(A.AlignCenter), self.text())
            return

        if self.primary:
            is_light = T.is_light_theme()
            g = QLinearGradient(r.topLeft(), r.bottomLeft())
            if is_light:
                g.setColorAt(0, qc("#2E6D76" if hot else T.GOLD))
                g.setColorAt(1, qc(T.GOLD_HI))
            else:
                g.setColorAt(0, qc(T.GOLD_HI))
                g.setColorAt(0.55, qc(T.GOLD))
                g.setColorAt(1, qc(T.GOLD_LO))
            p.setBrush(g)
            p.setPen(QPen(qc(T.GOLD_HI if is_light else (T.IVORY if hot else T.GOLD_HI)), 1.6 if hot else 1.2))
            p.drawRoundedRect(r, rad, rad)
            p.setBrush(_NOBRUSH)
            fg_col = qc("#FFFFFF") if is_light else qc(T.INK)
            p.setPen(QPen(QColor(fg_col.red(), fg_col.green(), fg_col.blue(), 125), 0.8))
            p.drawRoundedRect(r.adjusted(3.5, 3.5, -3.5, -3.5), rad - 3.5, rad - 3.5)
            p.setPen(_NOPEN)
            p.setBrush(fg_col)
            for x in (r.left() + 15, r.right() - 15):
                p.drawPolygon(diamond(x, r.center().y(), 2.8))
            p.setPen(fg_col)
            p.setFont(self._text_font())
            p.drawText(r.adjusted(22, 0, -22, 0), flags(A.AlignCenter), self.text())
            return

        # 次级按钮：液态玻璃模式下呈半透水晶胶囊，浅色模式下呈净瓷白底细描边，深色模式下呈清爽液银细框
        is_light = T.is_light_theme()
        if T.is_liquid_glass():
            paint_liquid_glass(p, r, radius=r.height() / 2, highlight=hot, tint_alpha=125 if hot else 102)
        elif is_light:
            p.setBrush(qc(T.ROYAL, 175) if hot else qc(T.NAVY, 248))
            p.setPen(QPen(qc(T.GOLD if hot else T.SILVER_LO, 220), 1.2 if hot else 1.0))
            p.drawRoundedRect(r, rad, rad)
        else:
            p.setBrush(qc(T.NAVY, 220 if hot else 175))
            p.setPen(QPen(qc(T.GOLD if hot else T.SILVER_LO, 225 if hot else 160), 1.2 if hot else 1.0))
            p.drawRoundedRect(r, rad, rad)
        p.setPen(qc(T.GOLD_HI if hot else T.IVORY))
        p.setFont(self._text_font())
        p.drawText(r.adjusted(10, 0, -10, 0), flags(A.AlignCenter), self.text())


class SettingNavItem(_HoverButton):
    """设置中心左侧二级分类项（紧凑克制，选中左侧鎏金竖条）。"""

    def __init__(self, glyph: str, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.glyph, self.title = glyph, title
        self.setCheckable(True)
        self.setFixedHeight(46)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, 46)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        r = QRectF(self.rect()).adjusted(4, 3, -4, -3)
        on = self.isChecked()
        if on:
            g = QLinearGradient(r.topLeft(), r.topRight())
            g.setColorAt(0, qc(T.GOLD, 68))
            g.setColorAt(1, qc(T.GOLD, 8))
            p.fillRect(r, g)
            p.fillRect(QRectF(r.left(), r.top() + 4, 2.5, r.height() - 8), qc(T.GOLD_HI))
        elif self._hover:
            p.fillRect(r, qc(T.IVORY, 14))
        p.setPen(qc(T.GOLD_HI if on else T.GOLD))
        p.setFont(font("serif", 12))
        p.drawText(QRectF(r.left() + 10, r.top(), 24, r.height()), flags(A.AlignCenter), self.glyph)
        p.setPen(qc(T.GOLD_HI if on else (T.IVORY if self._hover else T.MIST)))
        p.setFont(font("serif", 10.5, bold=on))
        p.drawText(QRectF(r.left() + 38, r.top(), r.width() - 44, r.height()), flags(A.AlignLeft, A.AlignVCenter), self.title)


class SettingEntryCard(_HoverButton):
    """设置目录入口卡片（标题 + 动态摘要 + 右侧箭头 ›），用于层层递进打开子页面。"""

    def __init__(self, glyph: str, title: str, summary: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.glyph, self.title, self.summary = glyph, title, summary
        self.setFixedHeight(78)

    def set_summary(self, summary: str) -> None:
        if summary != self.summary:
            self.summary = summary
            self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(480, 78)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.fillRect(r, qc(T.NAVY, 195 if self._hover else 168))
        paint_ornate_frame(p, r, qc(T.GOLD_HI if self._hover else T.GOLD, 220 if self._hover else 175), corner=10.0, notch=False)
        # 左侧徽标圆框
        cx, cy = r.left() + 36, r.center().y()
        p.setPen(QPen(qc(T.GOLD_HI if self._hover else T.GOLD, 180), 1.1))
        p.setBrush(qc(T.INK, 180))
        p.drawEllipse(QPointF(cx, cy), 17, 17)
        p.setPen(qc(T.GOLD_HI))
        p.setFont(font("serif", 12))
        p.drawText(QRectF(cx - 17, cy - 17, 34, 34), flags(A.AlignCenter), self.glyph)
        # 标题与摘要
        p.setPen(qc(T.GOLD_HI if self._hover else T.IVORY))
        p.setFont(font("serif", 11.5, bold=True))
        p.drawText(QRectF(r.left() + 68, r.top() + 14, r.width() - 120, 24), flags(A.AlignLeft, A.AlignVCenter), self.title)
        p.setPen(qc(T.MIST))
        p.setFont(font("serif", 9.0))
        p.drawText(QRectF(r.left() + 68, r.top() + 40, r.width() - 120, 22), flags(A.AlignLeft, A.AlignVCenter), self.summary)
        # 右侧递进箭头
        p.setPen(qc(T.GOLD_HI if self._hover else T.GOLD))
        p.setFont(font("serif", 18))
        p.drawText(QRectF(r.right() - 44, r.top(), 32, r.height()), flags(A.AlignCenter), "›")


class _WindowButton(_HoverButton):
    def __init__(self, kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = kind
        self.setFixedSize(40, 30)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        is_light = T.is_light_theme()
        if self._hover:
            p.fillRect(self.rect(), qc(T.CRIMSON, 220) if self.kind == "close" else qc(T.GOLD if is_light else T.IVORY, 26))
        pen_col = qc("#FFFFFF") if (self._hover and self.kind == "close") else qc(T.GOLD_HI)
        p.setPen(QPen(pen_col, 1.25))
        cx, cy = self.width() / 2, self.height() / 2
        if self.kind == "close":
            p.drawLine(QPointF(cx - 5, cy - 5), QPointF(cx + 5, cy + 5))
            p.drawLine(QPointF(cx + 5, cy - 5), QPointF(cx - 5, cy + 5))
        else:
            p.drawLine(QPointF(cx - 6, cy), QPointF(cx + 6, cy))


class TitleBar(QWidget):
    """无边框窗口的自绘标题栏（支持系统拖拽与 Aero 贴靠，支持多主题热刷新）。"""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(40)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 0, 0, 0)
        lay.setSpacing(10)
        lay.addWidget(Emblem(22))
        self._title_lbl = QLabel(title)
        self._title_lbl.setFont(font("title", 9, spacing=3.0))
        self._title_lbl.setStyleSheet(f"color:{T.GOLD}; background: transparent;")
        lay.addWidget(self._title_lbl)
        lay.addStretch(1)
        self.btn_min = _WindowButton("min")
        self.btn_close = _WindowButton("close")
        lay.addWidget(self.btn_min)
        lay.addWidget(self.btn_close)

    def refresh_theme(self) -> None:
        self._title_lbl.setStyleSheet(f"color:{T.GOLD}; background: transparent;")
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        handle = self.window().windowHandle()
        if event.button() == Qt.MouseButton.LeftButton and handle is not None:
            handle.startSystemMove()

    def mouseDoubleClickEvent(self, _event) -> None:  # noqa: N802
        win = self.window()
        win.showNormal() if win.isMaximized() else win.showMaximized()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        g = QLinearGradient(0, 0, self.width(), 0)
        g.setColorAt(0, qc(T.GOLD, 0))
        g.setColorAt(0.5, qc(T.GOLD, 150))
        g.setColorAt(1, qc(T.GOLD, 0))
        p.setPen(QPen(g, 1))
        p.drawLine(0, self.height() - 1, self.width(), self.height() - 1)


class SectionHeader(QWidget):
    """页眉：中文衬线标题 + 鎏金花体英文 + 金银渐变引线 + 清晰无衬线说明。"""

    def __init__(self, title_cn: str, script_en: str, caption: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title_cn, self.script_en, self.caption = title_cn, script_en, caption
        self.setFixedHeight(74)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        chamfer = T.current_theme().frame_style == "chamfer"
        f_cn = font("sans", 18.5, bold=True) if chamfer else font("serif", 19, bold=True)
        p.setFont(f_cn)
        p.setPen(qc(T.IVORY))
        cn_w = p.fontMetrics().horizontalAdvance(self.title_cn)
        p.drawText(QRectF(0, 4, cn_w + 4, 40), flags(A.AlignLeft, A.AlignBottom), self.title_cn)
        if chamfer:
            en_txt = f"// {self.script_en.upper()}"
            p.setFont(font("mono", 10.5, bold=True, spacing=2.0))
            p.setPen(qc(T.GOLD, 235))
            en_w = p.fontMetrics().horizontalAdvance(en_txt)
            p.drawText(QRectF(cn_w + 14, 14, en_w + 14, 28), flags(A.AlignLeft, A.AlignBottom), en_txt)
        else:
            p.setFont(font("script", 28))
            p.setPen(qc(T.GOLD, 225))
            en_w = p.fontMetrics().horizontalAdvance(self.script_en)
            p.drawText(QRectF(cn_w + 14, 0, en_w + 16, 48), flags(A.AlignLeft, A.AlignBottom), self.script_en)
        x0, y = cn_w + en_w + 38, 36
        if x0 < self.width() - 40:
            g = QLinearGradient(x0, 0, self.width(), 0)
            g.setColorAt(0, qc(T.GOLD, 185))
            g.setColorAt(0.45, qc(T.SILVER, 100))
            g.setColorAt(1, qc(T.SILVER, 0))
            p.setPen(QPen(g, 1))
            p.drawLine(QPointF(x0 + 8, y), QPointF(self.width(), y))
            p.setPen(_NOPEN)
            p.setBrush(qc(T.CRIMSON if chamfer else T.GOLD_HI))
            p.drawPolygon(diamond(x0, y, 3.6))
        if self.caption:
            p.setPen(qc(T.MIST))
            p.setFont(font("sans", 8.8))
            p.drawText(QRectF(2, 50, self.width() - 4, 22), flags(A.AlignLeft, A.AlignVCenter), self.caption)


class StatusTile(QWidget):
    """液银语义状态铭牌：左侧语义光条 + 英文小型大写标 + 清晰无衬线主值（支持可选点击跳转）。"""

    clicked = Signal()

    def __init__(self, caption_en: str, caption_cn: str, *, clickable: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.caption_en, self.caption_cn = caption_en, caption_cn
        self._clickable = clickable
        self._hover = False
        self.value, self.tone = "—", T.MIST
        self.setFixedHeight(58)
        if clickable:
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_value(self, value: str, tone: str) -> None:
        if (value, tone) != (self.value, self.tone):
            self.value, self.tone = value, tone
            self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        if self._clickable:
            self._hover = True
            self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._clickable:
            self._hover = False
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._clickable and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if T.is_liquid_glass():
            paint_liquid_glass(p, r, radius=11.0, highlight=self._hover, tint_alpha=125 if self._hover else 108)
        elif T.is_light_theme():
            p.setPen(_NOPEN)
            p.setBrush(qc(T.ROYAL, 150) if self._hover else qc(T.NAVY, 248))
            p.drawRoundedRect(r, 7, 7)
            paint_silver_frame(p, r, highlight=self._hover, radius=7.0)
        else:
            p.setPen(_NOPEN)
            p.setBrush(qc(T.NIGHT, 205 if self._hover else 170))
            p.drawRoundedRect(r, 6, 6)
            paint_silver_frame(p, r, highlight=self._hover, radius=6.0)

        # 左侧 3px 语义状态光条
        p.setPen(_NOPEN)
        p.setBrush(qc(self.tone, 230))
        p.drawRoundedRect(QRectF(r.left() + 1, r.top() + 8, 3, r.height() - 16), 1.5, 1.5)

        p.setFont(font("title", 7.2, spacing=1.8))
        p.setPen(qc(T.GOLD if self._hover else T.SILVER))
        en_w = p.fontMetrics().horizontalAdvance(self.caption_en)
        p.drawText(QRectF(16, 7, en_w + 4, 16), flags(A.AlignLeft, A.AlignVCenter), self.caption_en)
        p.setFont(font("sans", 8.2))
        p.setPen(qc(T.MIST))
        p.drawText(QRectF(23 + en_w, 7, r.width() - en_w - 50, 16), flags(A.AlignLeft, A.AlignVCenter), self.caption_cn)

        p.setFont(font("sans", 10.5, bold=True))
        p.setPen(qc(T.IVORY))
        elided = p.fontMetrics().elidedText(self.value, Qt.TextElideMode.ElideRight, int(r.width() - 52))
        p.drawText(QRectF(16, 26, r.width() - 48, 24), flags(A.AlignLeft, A.AlignVCenter), elided)

        cx, cy = r.right() - 20, r.center().y()
        p.setPen(_NOPEN)
        p.setBrush(qc(self.tone, 48))
        p.drawPolygon(diamond(cx, cy, 8.5))
        p.setBrush(qc(self.tone))
        p.drawPolygon(diamond(cx, cy, 4.2))


class WeeklyBarChart(QWidget):
    """行动卷宗近 7 天轻量纯 QPainter 柱状图（零第三方图表依赖，契合白银之城液银鎏金主题）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._points: list = []
        self._bar_rects: list[QRectF] = []
        self._hover_idx: int = -1
        self.setMinimumHeight(134)
        self.setMaximumHeight(148)
        self.setMouseTracking(True)

    def set_series(self, points) -> None:
        self._points = list(points)
        self._hover_idx = -1
        self.update()

    @property
    def points(self) -> list:
        return list(self._points)

    def _format_point_tip(self, pt) -> str:
        from svhp.ledger import format_duration_short

        dur_txt = format_duration_short(pt.duration_s) if pt.duration_s > 0 else "0秒"
        day_tag = "（今日）" if pt.is_today else ""
        return f"{pt.date}{day_tag}\n消耗精力：{pt.stamina}\n累计耗时：{dur_txt}\n运行次数：{pt.runs} 次"

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        hit = -1
        for idx, rect in enumerate(self._bar_rects):
            if rect.contains(pos):
                hit = idx
                break
        if hit != self._hover_idx:
            self._hover_idx = hit
            if 0 <= hit < len(self._points):
                self.setToolTip(self._format_point_tip(self._points[hit]))
            else:
                self.setToolTip("近 7 天每日消耗精力统计（悬停柱子查看当日耗时与运行次数）")
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if T.is_liquid_glass():
            paint_liquid_glass(p, r, radius=11.0, highlight=False, tint_alpha=114)
        elif T.is_light_theme():
            p.setPen(_NOPEN)
            p.setBrush(qc(T.NAVY, 248))
            p.drawRoundedRect(r, 7, 7)
            paint_silver_frame(p, r, radius=7.0)
        else:
            p.setPen(_NOPEN)
            p.setBrush(qc(T.NIGHT, 168))
            p.drawRoundedRect(r, 6, 6)
            paint_silver_frame(p, r, radius=6.0)

        # 顶栏标题与近 7 天总计摘要
        total_st = sum(int(getattr(pt, "stamina", 0)) for pt in self._points)
        active_days = sum(1 for pt in self._points if getattr(pt, "stamina", 0) > 0 or getattr(pt, "runs", 0) > 0)
        p.setFont(font("title", 7.4, spacing=1.8))
        p.setPen(qc(T.SILVER))
        p.drawText(QRectF(r.left() + 16, r.top() + 8, 130, 16), flags(A.AlignLeft, A.AlignVCenter), "WEEKLY STAMINA")
        p.setFont(font("sans", 8.6, bold=True))
        p.setPen(qc(T.GOLD_HI))
        p.drawText(QRectF(r.left() + 132, r.top() + 8, 120, 16), flags(A.AlignLeft, A.AlignVCenter), "近 7 天精力柱状图")
        p.setFont(font("mono", 8.4))
        p.setPen(qc(T.MIST))
        summary_txt = f"7日累计 {total_st} 精力 · 活跃 {active_days}/7 天"
        p.drawText(QRectF(r.left() + 240, r.top() + 8, r.width() - 256, 16), flags(A.AlignRight, A.AlignVCenter), summary_txt)

        plot = QRectF(r.left() + 18, r.top() + 34, r.width() - 36, r.height() - 58)
        self._bar_rects = []
        if not self._points or plot.width() <= 20 or plot.height() <= 16:
            return

        max_val = max(240, max(int(getattr(pt, "stamina", 0)) for pt in self._points))
        # 240 自然精力上限参考虚线
        ref_y = plot.bottom() - (240.0 / max_val) * (plot.height() - 12.0)
        pen_dash = QPen(qc(T.GOLD_LO, 110), 1.0, Qt.PenStyle.DashLine)
        p.setPen(pen_dash)
        p.drawLine(QPointF(plot.left(), ref_y), QPointF(plot.right(), ref_y))
        p.setFont(font("mono", 7.4))
        p.setPen(qc(T.GOLD_LO, 175))
        p.drawText(QRectF(plot.right() - 48, ref_y - 13, 48, 12), flags(A.AlignRight, A.AlignVCenter), "240上限")

        # 底部基准线
        p.setPen(QPen(qc(T.SILVER_LO, 80), 1.0))
        p.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))

        n = len(self._points)
        slot_w = plot.width() / max(1, n)
        bar_w = max(14.0, min(38.0, slot_w * 0.46))
        usable_h = max(10.0, plot.height() - 14.0)

        for idx, pt in enumerate(self._points):
            cx = plot.left() + slot_w * (idx + 0.5)
            st = max(0, int(getattr(pt, "stamina", 0)))
            hovered = idx == self._hover_idx
            hit_rect = QRectF(plot.left() + slot_w * idx, plot.top() - 4, slot_w, plot.height() + 24)
            self._bar_rects.append(hit_rect)

            if hovered:
                p.setPen(_NOPEN)
                p.setBrush(qc(T.SILVER, 18))
                p.drawRoundedRect(QRectF(cx - slot_w * 0.42, plot.top() - 2, slot_w * 0.84, plot.height() + 2), 5, 5)

            bar_h = (st / max_val) * usable_h if st > 0 else 3.0
            bar_h = max(3.0, bar_h)
            bar_rect = QRectF(cx - bar_w / 2.0, plot.bottom() - bar_h, bar_w, bar_h)

            if st > 0:
                grad = QLinearGradient(bar_rect.topLeft(), bar_rect.bottomLeft())
                if pt.is_today:
                    grad.setColorAt(0.0, qc(T.GOLD_HI, 245 if hovered else 225))
                    grad.setColorAt(1.0, qc(T.GOLD, 185 if hovered else 155))
                else:
                    grad.setColorAt(0.0, qc(T.JADE if hovered else T.AZURE, 220))
                    grad.setColorAt(1.0, qc(T.ROYAL, 175))
                p.setPen(QPen(qc(T.GOLD_HI if pt.is_today else T.SILVER, 150 if hovered else 80), 1.0))
                p.setBrush(grad)
                p.drawRoundedRect(bar_rect, 4.0, 4.0)
            else:
                p.setPen(_NOPEN)
                p.setBrush(qc(T.SILVER_LO, 80 if hovered else 48))
                p.drawRoundedRect(bar_rect, 1.5, 1.5)

            # 柱顶数值
            val_txt = str(st) if st > 0 else "·"
            p.setFont(font("mono", 8.0, bold=(pt.is_today or hovered)))
            p.setPen(qc(T.GOLD_HI if pt.is_today else (T.IVORY if st > 0 else T.MIST)))
            p.drawText(QRectF(cx - slot_w * 0.48, bar_rect.top() - 16, slot_w * 0.96, 14), flags(A.AlignCenter), val_txt)

            # 底部日期标签
            lbl = "今日" if pt.is_today else str(getattr(pt, "label", ""))
            p.setFont(font("sans", 8.1, bold=pt.is_today))
            p.setPen(qc(T.GOLD_HI if pt.is_today else (T.IVORY if hovered else T.MIST)))
            p.drawText(QRectF(cx - slot_w * 0.48, plot.bottom() + 4, slot_w * 0.96, 16), flags(A.AlignCenter), lbl)


class _NoWheelControlFilter(QObject):
    """全局拦截收起态下拉框与数字输入框的滚轮修改，并将滚轮转发给外层 QScrollArea。"""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._forwarding = False

    @staticmethod
    def _resolve_guarded_control(watched: QObject) -> QWidget | None:
        if isinstance(watched, (QComboBox, QAbstractSpinBox)):
            return watched
        parent = watched.parent()
        if isinstance(parent, (QComboBox, QAbstractSpinBox)):
            return parent
        return None

    @staticmethod
    def _find_parent_scroll_area(widget: QWidget) -> QScrollArea | None:
        cur = widget.parentWidget()
        while cur is not None:
            if isinstance(cur, QScrollArea):
                return cur
            cur = cur.parentWidget()
        return None

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if self._forwarding or event.type() != QEvent.Type.Wheel:
            return False
        target = self._resolve_guarded_control(watched)
        if target is None:
            return False
        if isinstance(target, QComboBox):
            try:
                view = target.view()
                if view is not None and view.isVisible():
                    return False
            except Exception:
                pass
        scroll_area = self._find_parent_scroll_area(target)
        event.ignore()
        if scroll_area is not None and isinstance(event, QWheelEvent):
            vp = scroll_area.viewport()
            if vp is not None:
                local_pos = QPointF(vp.mapFromGlobal(event.globalPosition().toPoint()))
                forwarded = QWheelEvent(
                    local_pos,
                    event.globalPosition(),
                    event.pixelDelta(),
                    event.angleDelta(),
                    event.buttons(),
                    event.modifiers(),
                    event.phase(),
                    event.inverted(),
                    event.source(),
                )
                self._forwarding = True
                try:
                    QApplication.sendEvent(vp, forwarded)
                finally:
                    self._forwarding = False
        return True


def install_no_wheel_guard(app: QApplication | None = None) -> QObject | None:
    """在 QApplication 上幂等安装滚轮防误改过滤器，防止滚动页面时误改下拉框/数字框。"""
    target_app = app if app is not None else QApplication.instance()
    if not isinstance(target_app, QApplication):
        return None
    existing = getattr(target_app, "_svhp_no_wheel_filter", None)
    if existing is not None:
        return existing
    filt = _NoWheelControlFilter(target_app)
    target_app.installEventFilter(filt)
    setattr(target_app, "_svhp_no_wheel_filter", filt)
    return filt


class _DrawerPanel(QFrame):
    """右侧滑出抽屉主体面板（按当前主题呈现高对比深/浅底与左侧高光边界）。"""

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        r = QRectF(self.rect())
        is_light = T.is_light_theme()
        if T.is_liquid_glass():
            paint_liquid_glass(p, r.adjusted(1, 1, -1, -1), radius=10.0, highlight=True, tint_alpha=218 if is_light else 208)
            return
        p.setPen(_NOPEN)
        p.setBrush(qc(T.NAVY if is_light else T.NIGHT, 250 if is_light else 244))
        p.drawRect(r)
        p.setPen(QPen(qc(T.GOLD, 185 if not is_light else 130), 1.4))
        p.drawLine(QPointF(r.left() + 0.7, r.top()), QPointF(r.left() + 0.7, r.bottom()))


class SlideOverDrawer(QWidget):
    """右侧滑出配置抽屉（宽 460px，微暗遮罩、点空白/Esc 收起、260ms OutCubic 丝滑过渡）。"""

    closed = Signal()

    def __init__(self, parent: QWidget, *, panel_width: int = 460) -> None:
        super().__init__(parent)
        self._panel_width = max(360, int(panel_width))
        self._progress: float = 0.0
        self._opening: bool = False
        self._active_key: str = ""
        self._content_widgets: dict[str, QWidget] = {}
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.hide()

        self._panel = _DrawerPanel(self)
        pl = QVBoxLayout(self._panel)
        pl.setContentsMargins(18, 16, 18, 16)
        pl.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        self._lbl_title = QLabel("配置")
        self._lbl_title.setFont(font("serif", 13.5, bold=True))
        self._lbl_subtitle = QLabel("")
        self._lbl_subtitle.setFont(font("sans", 8.6))
        self._lbl_subtitle.setWordWrap(True)
        title_col.addWidget(self._lbl_title)
        title_col.addWidget(self._lbl_subtitle)
        hdr.addLayout(title_col, 1)

        self.btn_close_drawer = GoldButton("收 起", compact=True)
        self.btn_close_drawer.setMinimumWidth(72)
        self.btn_close_drawer.clicked.connect(self.close_drawer)
        hdr.addWidget(self.btn_close_drawer, 0, Qt.AlignmentFlag.AlignTop)
        pl.addLayout(hdr)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._scroll.viewport().setStyleSheet("background: transparent;")
        self._body_host = QWidget()
        self._body_host.setStyleSheet("background: transparent;")
        self._body_lay = QVBoxLayout(self._body_host)
        self._body_lay.setContentsMargins(0, 2, 4, 8)
        self._body_lay.setSpacing(10)
        self._body_lay.addStretch(1)
        self._scroll.setWidget(self._body_host)
        pl.addWidget(self._scroll, 1)

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(260)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value)
        self._anim.finished.connect(self._on_anim_finished)

        self.refresh_theme()

    @property
    def is_open(self) -> bool:
        return (not self.isHidden()) and (self._opening or self._progress > 0.01)

    @property
    def active_key(self) -> str:
        return self._active_key

    def refresh_theme(self) -> None:
        self._lbl_title.setStyleSheet(f"color:{T.GOLD_HI}; background: transparent;")
        self._lbl_subtitle.setStyleSheet(f"color:{T.MIST}; background: transparent;")
        self._panel.update()
        self.update()

    def register_content(self, key: str, widget: QWidget) -> None:
        """预注册可复用抽屉内容页（始终保留在控件树中，避免父指针销毁导致属性失效）。"""
        if key in self._content_widgets:
            return
        self._content_widgets[key] = widget
        widget.setVisible(False)
        self._body_lay.insertWidget(max(0, self._body_lay.count() - 1), widget)

    def open_content(self, key: str, *, title: str, subtitle: str = "") -> None:
        if key not in self._content_widgets:
            return
        for k, w in self._content_widgets.items():
            w.setVisible(k == key)
        self._active_key = key
        self._lbl_title.setText(title)
        self._lbl_subtitle.setText(subtitle)
        self._lbl_subtitle.setVisible(bool(subtitle))
        self.refresh_theme()

        parent = self.parentWidget()
        if parent is not None:
            self.setGeometry(parent.rect())
        self._opening = True
        self.raise_()
        self.show()
        self.setFocus()

        if _GLOBAL_TRANSITION_STYLE == "none" or not self.isVisible() or self.width() <= 0:
            self._anim.stop()
            self._progress = 1.0
            self._layout_panel()
            self.update()
            return
        self._anim.stop()
        self._anim.setStartValue(self._progress)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def close_drawer(self) -> None:
        if self.isHidden():
            return
        self._opening = False
        if _GLOBAL_TRANSITION_STYLE == "none" or self.width() <= 0:
            self._anim.stop()
            self._progress = 0.0
            self.hide()
            self.closed.emit()
            return
        self._anim.stop()
        self._anim.setStartValue(self._progress)
        self._anim.setEndValue(0.0)
        self._anim.start()

    def _on_anim_value(self, val) -> None:
        self._progress = max(0.0, min(1.0, float(val)))
        self._layout_panel()
        self.update()

    def _on_anim_finished(self) -> None:
        if not self._opening and self._progress <= 0.01:
            self.hide()
            self.closed.emit()

    def _layout_panel(self) -> None:
        w = max(1, self.width())
        h = max(1, self.height())
        pw = min(self._panel_width, max(320, w - 64))
        x = int(round(w - pw * self._progress))
        self._panel.setGeometry(x, 0, pw, h)

    def sync_to_parent(self) -> None:
        parent = self.parentWidget()
        if parent is not None:
            self.setGeometry(parent.rect())
            self._layout_panel()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._layout_panel()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.close_drawer()
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if not self._panel.geometry().contains(event.position().toPoint()):
                self.close_drawer()
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        if self._progress <= 0.005:
            return
        p = QPainter(self)
        if T.is_light_theme():
            alpha = int(round(56 * self._progress))
            p.fillRect(self.rect(), QColor(30, 44, 50, alpha))
        else:
            alpha = int(round(128 * self._progress))
            p.fillRect(self.rect(), QColor(8, 12, 20, alpha))


class SegmentedTabBar(QWidget):
    """顶部分段标签栏（带 240ms OutCubic 丝滑高亮胶囊追随，适配深/浅三套主题）。"""

    currentChanged = Signal(int)

    def __init__(self, labels: list[str] | tuple[str, ...], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._labels = list(labels)
        self._current = 0
        self._hover = -1
        self._slider_x: float = 0.0
        self._slider_ready = False
        self.setFixedHeight(40)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(240)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_slide)

    def _on_slide(self, val) -> None:
        self._slider_x = float(val)
        self.update()

    def currentIndex(self) -> int:  # noqa: N802
        return self._current

    def count(self) -> int:
        return len(self._labels)

    def _tab_width(self) -> float:
        return max(1.0, (self.width() - 8.0) / max(1, len(self._labels)))

    def setCurrentIndex(self, index: int, *, emit: bool = True) -> None:  # noqa: N802
        idx = max(0, min(len(self._labels) - 1, int(index)))
        changed = idx != self._current
        self._current = idx
        dest = 4.0 + idx * self._tab_width()
        if not self._slider_ready or _GLOBAL_TRANSITION_STYLE == "none" or not self.isVisible():
            self._anim.stop()
            self._slider_x = dest
            self._slider_ready = True
            self.update()
        else:
            self._anim.stop()
            self._anim.setStartValue(self._slider_x)
            self._anim.setEndValue(dest)
            self._anim.start()
        if changed and emit:
            self.currentChanged.emit(idx)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._slider_x = 4.0 + self._current * self._tab_width()
        self._slider_ready = True

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        tw = self._tab_width()
        idx = int((event.position().x() - 4.0) // tw)
        hit = idx if 0 <= idx < len(self._labels) else -1
        if hit != self._hover:
            self._hover = hit
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover != -1:
            self._hover = -1
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            tw = self._tab_width()
            idx = int((event.position().x() - 4.0) // tw)
            if 0 <= idx < len(self._labels):
                self.setCurrentIndex(idx, emit=True)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        is_light = T.is_light_theme()
        style = T.current_theme().frame_style

        # 底槽
        p.setPen(QPen(qc(T.SILVER_LO, 180 if is_light else 115), 1.0))
        p.setBrush(qc(T.NIGHT, 225 if is_light else 190))
        p.drawRoundedRect(r, 8.0, 8.0)

        # 滑动选中胶囊
        tw = self._tab_width()
        sx = self._slider_x if self._slider_ready else (4.0 + self._current * tw)
        seg = QRectF(sx, 4.0, tw, self.height() - 8.0)
        if is_light:
            p.setPen(QPen(qc(T.GOLD, 180), 1.0))
            p.setBrush(qc(T.NAVY, 255))
            p.drawRoundedRect(seg, 6.0, 6.0)
            p.setPen(_NOPEN)
            p.setBrush(qc(T.GOLD))
            p.drawRoundedRect(QRectF(seg.left() + 14, seg.bottom() - 2.6, max(12.0, seg.width() - 28), 2.2), 1.0, 1.0)
        else:
            g = QLinearGradient(seg.topLeft(), seg.bottomLeft())
            g.setColorAt(0.0, qc(T.ROYAL, 215))
            g.setColorAt(1.0, qc(T.NAVY, 230))
            p.setPen(QPen(qc(T.GOLD, 195), 1.1))
            p.setBrush(g)
            if style == "chamfer":
                p.drawPath(_chamfer_path(seg, cut=6.0))
            else:
                p.drawRoundedRect(seg, 6.0, 6.0)

        # 标签文本
        for i, text in enumerate(self._labels):
            tr = QRectF(4.0 + i * tw, 0.0, tw, float(self.height()))
            active = i == self._current
            hovered = i == self._hover and not active
            p.setFont(font("sans", 9.2, bold=active))
            if active:
                p.setPen(qc(T.GOLD_HI))
            elif hovered:
                p.setPen(qc(T.IVORY))
            else:
                p.setPen(qc(T.MIST))
            p.drawText(tr, flags(A.AlignCenter), text)


class ThemePreviewCard(_HoverButton):
    """可视化主题预览卡片：程序化绘制迷你色块界面缩略图 + 主题中文名 + 气质说明。"""

    def __init__(self, spec: T.ThemeSpec, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.theme_id = spec.id
        self.setCheckable(True)
        self.setFixedHeight(112)
        self.setMinimumWidth(190)
        self.setToolTip(f"{spec.name} — {spec.subtitle}")

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(220, 112)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(_AA)
        r = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        on = self.isChecked()
        sp = self.spec
        is_cur_light = T.is_light_theme()

        # 卡片外框底色跟随当前界面主题
        p.setPen(QPen(qc(T.GOLD_HI if on else (T.GOLD if self._hover else T.SILVER_LO), 235 if on else 145), 1.8 if on else 1.0))
        p.setBrush(qc(T.NAVY, 245 if is_cur_light else 210))
        p.drawRoundedRect(r, 8.0, 8.0)

        # 上半部：迷你窗口缩略图预览（使用目标主题真实色板）
        pv = QRectF(r.left() + 10, r.top() + 10, r.width() - 20, 50)
        p.setPen(QPen(qc(sp.silver_lo, 175), 0.9))
        p.setBrush(qc(sp.ink))
        p.drawRoundedRect(pv, 5.0, 5.0)
        # 迷你侧栏
        p.setPen(_NOPEN)
        p.setBrush(qc(sp.night))
        p.drawRoundedRect(QRectF(pv.left() + 1, pv.top() + 1, 28, pv.height() - 2), 4.0, 4.0)
        p.setBrush(qc(sp.gold))
        p.drawRoundedRect(QRectF(pv.left() + 5, pv.top() + 10, 3, 12), 1.0, 1.0)
        p.setBrush(qc(sp.silver_lo, 140))
        p.drawRoundedRect(QRectF(pv.left() + 11, pv.top() + 12, 12, 3), 1.0, 1.0)
        p.drawRoundedRect(QRectF(pv.left() + 11, pv.top() + 20, 10, 3), 1.0, 1.0)
        # 迷你主内容双卡
        card1 = QRectF(pv.left() + 36, pv.top() + 8, (pv.width() - 50) * 0.58, 34)
        card2 = QRectF(card1.right() + 6, pv.top() + 8, pv.right() - card1.right() - 14, 34)
        p.setBrush(qc(sp.navy))
        p.setPen(QPen(qc(sp.gold, 170), 0.9))
        p.drawRoundedRect(card1, 3.0, 3.0)
        p.setPen(QPen(qc(sp.silver_lo, 150), 0.8))
        p.drawRoundedRect(card2, 3.0, 3.0)
        # 主强调条与点睛色块（朱砂/主按钮）
        p.setPen(_NOPEN)
        p.setBrush(qc(sp.gold))
        p.drawRoundedRect(QRectF(card1.left() + 6, card1.top() + 8, card1.width() * 0.55, 4), 1.5, 1.5)
        p.setBrush(qc(sp.ivory, 180))
        p.drawRoundedRect(QRectF(card1.left() + 6, card1.top() + 17, card1.width() * 0.72, 3), 1.0, 1.0)
        p.setBrush(qc(sp.crimson))
        p.drawEllipse(QPointF(card2.right() - 9, card2.top() + 10), 3.4, 3.4)
        p.setBrush(qc(sp.gold))
        p.drawRoundedRect(QRectF(card2.left() + 5, card2.bottom() - 11, max(12.0, card2.width() - 10), 6), 2.5, 2.5)

        # 下半部：主题名 + 副标题 + 选中徽章
        p.setPen(qc(T.GOLD_HI if on else T.IVORY))
        p.setFont(font("sans", 9.8, bold=True))
        p.drawText(QRectF(r.left() + 12, pv.bottom() + 6, r.width() - 56, 20), flags(A.AlignLeft, A.AlignVCenter), sp.name)

        if on:
            badge = QRectF(r.right() - 48, pv.bottom() + 7, 38, 17)
            p.setPen(_NOPEN)
            p.setBrush(qc(T.GOLD))
            p.drawRoundedRect(badge, 4.0, 4.0)
            p.setPen(qc("#FFFFFF" if is_cur_light else T.INK))
            p.setFont(font("sans", 7.6, bold=True))
            p.drawText(badge, flags(A.AlignCenter), "当前")

        p.setPen(qc(T.MIST))
        p.setFont(font("sans", 8.0))
        sub = p.fontMetrics().elidedText(sp.subtitle, Qt.TextElideMode.ElideRight, int(r.width() - 24))
        p.drawText(QRectF(r.left() + 12, pv.bottom() + 26, r.width() - 24, 18), flags(A.AlignLeft, A.AlignVCenter), sub)
