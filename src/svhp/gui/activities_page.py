"""「城中玩法」独立容器页：自动挂载已发现的玩法卡片与懒加载专属面板。"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from svhp.activities import discover_activities
from svhp.activities.base import ActivityHost, ActivitySpec
from svhp.gui import theme as T
from svhp.gui.theme import font, qc
from svhp.gui.widgets import (
    A,
    AnimatedStackedWidget,
    GoldButton,
    OrnateCard,
    SectionHeader,
    _HoverButton,
    flags,
    paint_feature_icon,
    paint_liquid_glass,
    paint_ornate_frame,
    paint_silver_frame,
)

log = logging.getLogger("svhp")

def _mode_style(mode: str) -> tuple[str, str]:
    table = {
        "copilot": ("◈", T.JADE),
        "auto": ("⚙", T.GOLD),
        "hybrid": ("❖", T.AZURE),
    }
    return table.get(mode, ("◆", T.GOLD))


def _make_label(text: str, kind: str, size: float, color: str, *, bold: bool = False) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color:{color}; background: transparent;")
    return lbl


class _ActivityCard(_HoverButton):
    """玩法总览卡片：模式徽标 + 名称 + 副标题 + 模式徽章 + 箭头。"""

    def __init__(self, spec: ActivitySpec, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.setFixedHeight(86)
        self.setToolTip(spec.subtitle)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(560, 86)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        is_light = T.is_light_theme()
        if T.is_liquid_glass():
            paint_liquid_glass(p, r, radius=12.0, highlight=self._hover, tint_alpha=136 if self._hover else 112)
        elif is_light:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qc(T.ROYAL, 150) if self._hover else qc(T.NAVY, 248))
            p.drawRoundedRect(r, 7, 7)
            if self._hover:
                paint_ornate_frame(p, r, qc(T.GOLD, 195), corner=9.0, notch=False)
            else:
                paint_silver_frame(p, r, radius=7.0)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qc(T.NAVY, 205 if self._hover else 168))
            p.drawRoundedRect(r, 6, 6)
            if self._hover:
                paint_ornate_frame(p, r, qc(T.GOLD_HI, 220), corner=10.0, notch=False)
            else:
                paint_silver_frame(p, r, radius=6.0)

        _glyph, tone = _mode_style(self.spec.mode)
        cx, cy = r.left() + 38, r.center().y()
        p.setPen(QPen(qc(tone, 220 if self._hover else 190), 1.25))
        p.setBrush(qc(T.NIGHT if is_light else T.INK, 235 if is_light else 210))
        p.drawEllipse(QPointF(cx, cy), 21, 21)
        p.setPen(QPen(qc(tone, 70), 0.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), 17.5, 17.5)
        icon_id = self.spec.id if self.spec.id in ("map_radar", "redvine", "coffee", "hilbert") else self.spec.mode
        paint_feature_icon(
            p,
            QRectF(cx - 12.5, cy - 12.5, 25.0, 25.0),
            icon_id,
            qc(T.GOLD_HI if self._hover else tone),
            active=self._hover,
        )

        # 模式徽章宽度预留
        badge_text = self.spec.display_badge
        p.setFont(font("sans", 8.5, bold=True))
        badge_w = max(76.0, p.fontMetrics().horizontalAdvance(badge_text) + 22.0)
        badge_rect = QRectF(r.right() - 48 - badge_w, cy - 12, badge_w, 24)
        p.setPen(QPen(qc(tone, 185), 1.0))
        p.setBrush(qc(tone, 34))
        p.drawRoundedRect(badge_rect, 11, 11)
        p.setPen(qc(tone))
        p.drawText(badge_rect, flags(A.AlignCenter), badge_text)

        text_w = max(120.0, badge_rect.left() - (r.left() + 86))
        p.setPen(qc(T.GOLD_HI if self._hover else T.IVORY))
        p.setFont(font("sans", 11.5, bold=True))
        title = p.fontMetrics().elidedText(self.spec.name, Qt.TextElideMode.ElideRight, int(text_w))
        p.drawText(QRectF(r.left() + 72, r.top() + 18, text_w, 24), flags(A.AlignLeft, A.AlignVCenter), title)

        p.setPen(qc(T.MIST))
        p.setFont(font("sans", 9.0))
        sub = p.fontMetrics().elidedText(self.spec.subtitle, Qt.TextElideMode.ElideRight, int(text_w))
        p.drawText(QRectF(r.left() + 72, r.top() + 45, text_w, 22), flags(A.AlignLeft, A.AlignVCenter), sub)

        p.setPen(qc(T.GOLD_HI if self._hover else T.SILVER))
        p.setFont(font("serif", 18))
        p.drawText(QRectF(r.right() - 42, r.top(), 30, r.height()), flags(A.AlignCenter), "›")


class _GenericActivityPanel(QWidget):
    """当玩法未提供 ``create_panel`` 时挂载的通用「出发执行 / 停止」面板。"""

    def __init__(self, spec: ActivitySpec, host: ActivityHost, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._host = host
        self._running_self = False
        self._busy_external = host.is_busy()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.setSpacing(12)

        card = OrnateCard()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(24, 18, 24, 18)
        cl.setSpacing(12)
        cl.addWidget(_make_label(spec.name, "serif", 13, T.GOLD_HI, bold=True))
        desc = _make_label(spec.subtitle, "serif", 10, T.IVORY)
        desc.setWordWrap(True)
        cl.addWidget(desc)

        self.lbl_status = _make_label("", "serif", 9.5, T.MIST)
        self.lbl_status.setWordWrap(True)
        cl.addWidget(self.lbl_status)

        row = QHBoxLayout()
        row.setSpacing(12)
        self.btn_stop = GoldButton("停 止")
        self.btn_stop.setMinimumWidth(110)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_start = GoldButton("出发执行", primary=True)
        self.btn_start.setMinimumWidth(136)
        self.btn_start.clicked.connect(self._on_start)
        row.addStretch(1)
        row.addWidget(self.btn_stop)
        row.addWidget(self.btn_start)
        cl.addLayout(row)

        lay.addWidget(card)
        lay.addStretch(1)
        self._sync_buttons()

    def set_busy(self, busy: bool) -> None:
        self._busy_external = bool(busy)
        if not busy:
            self._running_self = False
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        has_task = self.spec.run_task is not None
        self.btn_start.setEnabled(has_task and not self._running_self and not self._busy_external)
        self.btn_stop.setEnabled(self._running_self)
        if not has_task:
            self.lbl_status.setText("状态：当前玩法未注册自动执行任务。")
        elif self._running_self:
            self.lbl_status.setText("状态：正在执行中，可随时按 F8 或点击「停止」中止。")
        elif self._busy_external:
            self.lbl_status.setText("状态：日常或其他自动玩法正在占用实机操控，请等待结束后再出发。")
        else:
            self.lbl_status.setText("状态：就绪 · 全程支持 F8 急停与异常诊断快照。")

    def _on_start(self) -> None:
        if self.spec.run_task is None:
            return
        self._running_self = True
        self._sync_buttons()
        started = self._host.run_auto_activity(
            self.spec.id,
            self.spec.name,
            self.spec.run_task,
            on_done=self._on_done,
        )
        if not started:
            self._running_self = False
            self._sync_buttons()

    def _on_stop(self) -> None:
        self._host.request_stop()

    def _on_done(self, ok: bool, msg: str) -> None:
        self._running_self = False
        self._busy_external = False
        self._sync_buttons()
        color = T.JADE if ok else T.CRIMSON
        self.lbl_status.setStyleSheet(f"color:{color}; background: transparent;")
        self.lbl_status.setText(f"{'已完成' if ok else '已停止'}：{msg}")


class ActivitiesPage(QWidget):
    """「城中玩法」总览与详情容器页。"""

    def __init__(
        self,
        host: ActivityHost,
        *,
        activities: Sequence[ActivitySpec] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._host = host
        specs = list(discover_activities() if activities is None else activities)
        self._specs: list[ActivitySpec] = sorted(specs, key=lambda s: (s.order, s.id))
        self._spec_map: dict[str, ActivitySpec] = {s.id: s for s in self._specs}
        self._panels: dict[str, QWidget] = {}
        self._cards: dict[str, _ActivityCard] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(30, 16, 30, 22)
        lay.setSpacing(14)
        lay.addWidget(SectionHeader(
            "城中玩法", "Activities",
            "常驻独立玩法与只读副驾工具 · 与日常一条龙独立运行，互不干扰",
        ))

        self.stack = AnimatedStackedWidget(orientation="horizontal", duration_ms=220, slide_px=28)
        lay.addWidget(self.stack, 1)

        # 总览层
        self.overview_page = self._build_overview()
        self.stack.addWidget(self.overview_page)

        # 详情层（返回栏 + 懒加载玩法面板栈）
        detail_page = QWidget()
        dl = QVBoxLayout(detail_page)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(12)

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(0, 2, 0, 2)
        top_bar.setSpacing(12)
        self.btn_back = QPushButton("‹ 返回玩法总览")
        self.btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_back.setFixedHeight(30)
        self.btn_back.setStyleSheet(
            f"QPushButton {{ background: rgba(21, 30, 58, 195); color: {T.IVORY}; "
            f"border: 1px solid rgba(110, 126, 161, 160); border-radius: 5px; padding: 0 14px; font-size: 9pt; }}"
            f"QPushButton:hover {{ border-color: {T.GOLD}; color: {T.GOLD_HI}; background: rgba(34, 46, 84, 225); }}"
            f"QPushButton:pressed {{ border-color: {T.GOLD_HI}; background: rgba(201, 169, 97, 55); }}"
        )
        self.btn_back.clicked.connect(self.show_overview)
        self.lbl_detail_title = _make_label("", "serif", 11.5, T.GOLD_HI, bold=True)
        self.lbl_detail_title.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.lbl_detail_badge = _make_label("", "sans", 8.8, T.GOLD, bold=True)
        self.lbl_detail_badge.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        top_bar.addWidget(self.btn_back, 0, Qt.AlignmentFlag.AlignVCenter)
        top_bar.addWidget(self.lbl_detail_title, 0, Qt.AlignmentFlag.AlignVCenter)
        top_bar.addWidget(self.lbl_detail_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        top_bar.addStretch(1)
        dl.addLayout(top_bar)

        self.panel_stack = QStackedWidget()
        dl.addWidget(self.panel_stack, 1)
        self.stack.addWidget(detail_page)

        # 对声明 eager_init=True 的玩法在启动时预实例化（如全局热键需随主程序即时就绪）
        for spec in self._specs:
            if spec.eager_init:
                self._ensure_panel(spec.id)

    def _build_overview(self) -> QWidget:
        if not self._specs:
            empty_wrap = QWidget()
            el = QVBoxLayout(empty_wrap)
            el.setContentsMargins(0, 4, 0, 4)
            card = OrnateCard()
            cl = QVBoxLayout(card)
            cl.setContentsMargins(32, 36, 32, 36)
            cl.setSpacing(10)
            title = _make_label("暂无已挂载的城中玩法", "serif", 13.5, T.GOLD_HI, bold=True)
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hint = _make_label(
                "当前版本未加载到可用的独立玩法扩展模块，请检查程序文件是否完整。",
                "sans", 9.5, T.MIST,
            )
            hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hint.setWordWrap(True)
            cl.addWidget(title)
            cl.addWidget(hint)
            el.addWidget(card)
            el.addStretch(1)
            return empty_wrap

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        il = QVBoxLayout(inner)
        il.setContentsMargins(0, 2, 6, 2)
        il.setSpacing(12)
        for spec in self._specs:
            card = _ActivityCard(spec)
            card.clicked.connect(lambda _checked=False, aid=spec.id: self.open_activity(aid))
            self._cards[spec.id] = card
            il.addWidget(card)
        il.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    @property
    def activity_ids(self) -> list[str]:
        return [s.id for s in self._specs]

    def show_overview(self) -> None:
        self.stack.setCurrentIndex(0)

    def _ensure_panel(self, activity_id: str) -> QWidget:
        """确保指定玩法面板已实例化并加入 ``panel_stack``，不切换当前可见页面。"""
        spec = self._spec_map[activity_id]
        panel = self._panels.get(activity_id)
        if panel is None:
            if spec.create_panel is not None:
                panel = spec.create_panel(self._host)
            else:
                panel = _GenericActivityPanel(spec, self._host)
            self._panels[activity_id] = panel
            self.panel_stack.addWidget(panel)
        return panel

    def get_panel(self, activity_id: str) -> QWidget | None:
        """返回已实例化的玩法面板；尚未初始化时返回 ``None``。"""
        return self._panels.get(activity_id)

    def open_activity(self, activity_id: str) -> QWidget:
        """懒加载并切换至指定玩法的专属面板或通用运行面板。"""
        spec = self._spec_map[activity_id]
        panel = self._ensure_panel(activity_id)
        self.panel_stack.setCurrentWidget(panel)
        self.lbl_detail_title.setText(spec.name)
        _glyph, tone = _mode_style(spec.mode)
        self.lbl_detail_badge.setText(f"·  {spec.display_badge}")
        self.lbl_detail_badge.setStyleSheet(f"color:{tone}; background: transparent;")
        self.stack.setCurrentIndex(1)
        return panel

    def set_auto_busy(self, busy: bool) -> None:
        """同步实机占用状态到所有已实例化并实现 ``set_busy`` 钩子的玩法面板。"""
        for panel in self._panels.values():
            hook = getattr(panel, "set_busy", None)
            if callable(hook):
                hook(busy)

    def shutdown(self) -> None:
        """主窗口关闭时安全清理全部已实例化玩法面板（支持 shutdown / stop 钩子）。"""
        for aid, panel in list(self._panels.items()):
            hook = getattr(panel, "shutdown", None) or getattr(panel, "stop", None)
            if callable(hook):
                try:
                    hook()
                except Exception as exc:  # noqa: BLE001 - 单面板清理失败不阻断退出
                    log.warning("清理独立玩法面板 %s 失败（已忽略）：%s", aid, exc)
