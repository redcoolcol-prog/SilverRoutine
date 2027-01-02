"""自由组合任务编排器 GUI 组件（多方案切换 · 拖拽排序 · 独立参数折叠 · 分类任务库）。

遵循 SVHP 维多利亚液银古铜 / 液态玻璃美学，并与 ``svhp.pipeline`` 持久化与执行模型直连。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import QMimeData, QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QDrag, QGuiApplication, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from svhp.config import PIPELINES_PATH
from svhp.gui import theme as T
from svhp.gui.dialogs import PromptTextDialog, show_confirm, show_info, show_warning
from svhp.gui.theme import font, qc
from svhp.gui.widgets import (
    DiamondCheck,
    GoldButton,
    OrnateCard,
    paint_feature_icon,
    paint_liquid_glass,
    paint_silver_frame,
)
from svhp.pipeline import (
    MAX_ITEMS_PER_PROFILE,
    MAX_PROFILES,
    PIPELINE_CATALOG,
    PIPELINE_CATEGORIES,
    RUN_CONDITION_WEEKDAYS,
    PipelineItem,
    PipelineProfile,
    PipelineStore,
    build_default_profiles,
    export_pipeline_profile_share,
    format_item_summary,
    format_run_condition_badge,
    get_pipeline_task,
    import_pipeline_profile_share,
    list_pipeline_tasks,
    load_pipeline_store,
    new_item_uid,
    new_profile_id,
    normalize_item_params,
    normalize_run_condition,
    save_pipeline_store,
)
from svhp.progress import WEEKLY_TASK_SPECS
from svhp.tasks.gift_data import (
    BUY_PRIORITIES,
    DAILY_PERSON_LIMIT,
    MAX_COIN_VALUE,
    MAX_GIFT_PEOPLE,
    normalize_gift_config,
    parse_name_list,
)
from svhp.tasks.stamina_data import (
    DEFAULT_STAMINA_TARGET,
    MAX_ROUNDS_SAFE,
    STAGE_TIERS,
    StaminaPlanItem,
    list_stamina_categories,
    resolve_stamina_target,
    stamina_targets_by_category,
)

_MIME_ITEM_UID = "application/x-svhp-pipeline-uid"
_STATE_META: dict[str, tuple[str, str]] = {
    "idle": ("待命", T.MIST),
    "planned": ("待执行", T.SILVER),
    "running": ("执行中", T.GOLD_HI),
    "done": ("已完成", T.JADE),
    "failed": ("受阻", T.CRIMSON),
}

_HILBERT_TIERS: tuple[str, ...] = ("辉煌岁月层级", "窃语与秘辛层级", "摩登时代层级")
_HILBERT_DOOR_PRESETS: tuple[tuple[str, str], ...] = (
    ("combat_steady", "战斗优先·稳健"),
    ("combat_high", "战斗优先·高收益"),
    ("supply_fast", "补给与事件优先"),
)
_HILBERT_CARD_STRATEGIES: tuple[tuple[str, str], ...] = (
    ("", "跟随旅馆页配置"),
    ("smart_damage", "输出优先（伤害/暴击/破盾）"),
    ("smart", "均衡智能（输出/生存综合）"),
    ("smart_survival", "稳健生存（护盾/回复/减伤）"),
    ("first", "极速固定选第 1 张"),
)


def _lbl(text: str, role: str = "sans", size: float = 9.2, color: str | None = None, *, bold: bool = False) -> QLabel:
    w = QLabel(text)
    w.setFont(font(role, size, bold=bold))
    w.setStyleSheet(f"color:{color or T.IVORY}; background: transparent; border: none;")
    return w


def _fit_combo(cb: QComboBox, *, min_chars: int = 8) -> QComboBox:
    """防止长文案下拉框撑爆横向滚动区宽度。"""
    cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(min_chars)
    cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return cb


class _TaskIconBadge(QWidget):
    """小任务矢量图标徽记（20×20 高 DPI 锐利绘制）。"""

    def __init__(self, icon_id: str, color: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._icon_id = icon_id
        self._color = color or T.GOLD
        self.setFixedSize(22, 22)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_tone(self, color: str) -> None:
        self._color = color
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        paint_feature_icon(p, QRectF(1.0, 1.0, 20.0, 20.0), self._icon_id, qc(self._color))


class _DragHandle(QLabel):
    """左侧 ⋮⋮ 拖拽手柄：按住移动超过阈值时发起同列表排序拖拽。"""

    def __init__(self, uid: str, row_widget: QWidget, parent: QWidget | None = None) -> None:
        super().__init__("⋮⋮", parent)
        self._uid = uid
        self._row_widget = row_widget
        self._press_pos: QPoint | None = None
        self._drag_enabled = True
        self.setFixedWidth(18)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFont(font("mono", 10.5, bold=True))
        self.setStyleSheet(f"color:{T.MIST}; background: transparent;")
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("按住此处上下拖拽，自由调整任务执行顺序")

    def set_drag_enabled(self, enabled: bool) -> None:
        self._drag_enabled = bool(enabled)
        self.setCursor(Qt.CursorShape.OpenHandCursor if enabled else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_enabled and event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._press_pos = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self._drag_enabled else Qt.CursorShape.ArrowCursor)
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if (
            not self._drag_enabled
            or self._press_pos is None
            or not (event.buttons() & Qt.MouseButton.LeftButton)
        ):
            return super().mouseMoveEvent(event)
        dist = (event.position().toPoint() - self._press_pos).manhattanLength()
        if dist < max(6, QApplication.startDragDistance()):
            return super().mouseMoveEvent(event)
        self._press_pos = None
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(_MIME_ITEM_UID, self._uid.encode("utf-8"))
        drag.setMimeData(mime)
        pix = self._row_widget.grab()
        if not pix.isNull():
            scaled = pix.scaledToWidth(min(pix.width(), 420), Qt.TransformationMode.SmoothTransformation)
            drag.setPixmap(scaled)
            drag.setHotSpot(QPoint(20, min(18, scaled.height() // 2)))
        drag.exec(Qt.DropAction.MoveAction)
        self.setCursor(Qt.CursorShape.OpenHandCursor if self._drag_enabled else Qt.CursorShape.ArrowCursor)


class _MiniActionButton(QPushButton):
    """行内极简工具小按钮（↑ / ↓ / 展开 / 复制 / 删除）。"""

    def __init__(self, text: str, tooltip: str = "", *, danger: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._danger = bool(danger)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(tooltip)
        self.setFixedHeight(24)
        self.setMinimumWidth(26)
        self.setFont(font("sans", 8.4, bold=True))
        self.refresh_theme()

    def refresh_theme(self) -> None:
        hover_color = T.CRIMSON if self._danger else T.GOLD_HI
        hover_border = T.CRIMSON if self._danger else T.GOLD
        if T.is_light_theme():
            self.setStyleSheet(
                f"QPushButton {{ background: rgba(241, 245, 244, 220); color: {T.SILVER};"
                f" border: 1px solid {T.SILVER_LO}; border-radius: 4px; padding: 0 6px; }}"
                f"QPushButton:hover {{ background: {T.ROYAL}; color: {hover_color}; border-color: {hover_border}; }}"
                f"QPushButton:disabled {{ color: rgba(82, 100, 105, 110); border-color: rgba(180, 194, 192, 120); }}"
            )
        else:
            self.setStyleSheet(
                f"QPushButton {{ background: rgba(14, 21, 40, 150); color: {T.SILVER};"
                f" border: 1px solid rgba(154, 169, 194, 72); border-radius: 4px; padding: 0 6px; }}"
                f"QPushButton:hover {{ background: rgba(34, 52, 92, 195); color: {hover_color}; border-color: {hover_border}; }}"
                f"QPushButton:disabled {{ color: rgba(138, 148, 174, 100); border-color: rgba(138, 148, 174, 38); }}"
            )


class PipelineItemRow(QFrame):
    """自由任务队列中的单条任务卡片：支持勾选、拖拽手柄、行内摘要、状态徽标与折叠式独立参数编辑。"""

    toggled = Signal(str, bool)           # uid, enabled
    params_changed = Signal(str, dict)    # uid, normalized params
    condition_changed = Signal(str, dict)  # uid, normalized run_condition
    move_requested = Signal(str, int)     # uid, delta (-1 / +1)
    duplicate_requested = Signal(str)     # uid
    delete_requested = Signal(str)        # uid

    def __init__(
        self,
        index: int,
        item: PipelineItem,
        summary_text: str,
        *,
        expanded: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.uid = item.uid
        self.task_id = item.task_id
        self._index = index
        self._item = item
        self._state = "idle"
        self._note = ""
        self._summary_text = summary_text
        self._expanded = False
        self._syncing_form = False
        self._spec = get_pipeline_task(item.task_id)

        self.setStyleSheet("QFrame { background: transparent; border: none; }")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 7, 10, 7)
        outer.setSpacing(6)

        # ---- 顶行：手柄 + 序号 + 勾选 + 图标 + 名称 + 行内摘要 + 状态 + 操作按钮 ----
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(7)

        self.drag_handle = _DragHandle(item.uid, self)
        top.addWidget(self.drag_handle)

        self.lbl_index = _lbl(f"{index:02d}", "mono", 8.8, T.GOLD_LO, bold=True)
        self.lbl_index.setFixedWidth(22)
        top.addWidget(self.lbl_index)

        self.chk_enabled = DiamondCheck("")
        self.chk_enabled.setChecked(item.enabled)
        self.chk_enabled.setFixedWidth(22)
        self.chk_enabled.setToolTip("勾选启用此任务，取消勾选则本轮跳过")
        self.chk_enabled.toggled.connect(self._on_check_toggled)
        top.addWidget(self.chk_enabled)

        self.icon_badge = _TaskIconBadge(self._spec.icon_id, T.GOLD if item.enabled else T.MIST)
        top.addWidget(self.icon_badge)

        self.lbl_name = _lbl(self._spec.name, "serif", 10.2, T.IVORY if item.enabled else T.MIST, bold=True)
        top.addWidget(self.lbl_name)

        self.lbl_cond_badge = QLabel("")
        self.lbl_cond_badge.setFont(font("sans", 7.8, bold=True))
        self._refresh_cond_badge(item.run_condition)
        top.addWidget(self.lbl_cond_badge)

        self.lbl_summary = _lbl(summary_text, "sans", 8.5, T.SILVER if item.enabled else T.MIST)
        self.lbl_summary.setMinimumWidth(40)
        self.lbl_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.lbl_summary, 1)

        self.lbl_state = _lbl("待命", "sans", 8.2, T.MIST, bold=True)
        self.lbl_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_state.setMinimumWidth(48)
        top.addWidget(self.lbl_state)

        self.btn_up = _MiniActionButton("↑", "上移一位")
        self.btn_up.clicked.connect(lambda: self.move_requested.emit(self.uid, -1))
        self.btn_down = _MiniActionButton("↓", "下移一位")
        self.btn_down.clicked.connect(lambda: self.move_requested.emit(self.uid, +1))
        top.addWidget(self.btn_up)
        top.addWidget(self.btn_down)

        self.btn_expand: _MiniActionButton | None = _MiniActionButton(
            "配置 ›" if self._spec.configurable else "条件 ›",
            "展开或收起该条任务的执行条件与独立参数覆盖",
        )
        self.btn_expand.setMinimumWidth(56)
        self.btn_expand.clicked.connect(self.toggle_expanded)
        top.addWidget(self.btn_expand)

        self.btn_dup = _MiniActionButton("复制", "复制当前条目并插入下方（可改为不同副本或轮数）")
        self.btn_dup.setMinimumWidth(42)
        self.btn_dup.clicked.connect(lambda: self.duplicate_requested.emit(self.uid))
        self.btn_del = _MiniActionButton("×", "从当前方案移除此条目", danger=True)
        self.btn_del.clicked.connect(lambda: self.delete_requested.emit(self.uid))
        top.addWidget(self.btn_dup)
        top.addWidget(self.btn_del)
        outer.addLayout(top)

        # ---- 内联可折叠参数与条件执行面板 ----
        self.param_panel: QWidget | None = self._build_expand_panel(item.params, item.run_condition)
        self.param_panel.setVisible(False)
        outer.addWidget(self.param_panel)
        if expanded:
            self.set_expanded(True)

        self._apply_visual_tone()

    @property
    def index(self) -> int:
        return self._index

    @property
    def state(self) -> str:
        return self._state

    @property
    def desc(self) -> str:
        return self._summary_text

    def isChecked(self) -> bool:  # noqa: N802
        return self.chk_enabled.isChecked()

    def setChecked(self, checked: bool) -> None:  # noqa: N802
        self.chk_enabled.setChecked(bool(checked))

    def set_index(self, index: int, *, can_up: bool, can_down: bool) -> None:
        self._index = index
        self.lbl_index.setText(f"{index:02d}")
        self.btn_up.setEnabled(can_up and self.isEnabled())
        self.btn_down.setEnabled(can_down and self.isEnabled())

    def set_summary(self, text: str) -> None:
        self._summary_text = text
        self.lbl_summary.setText(text)
        self.lbl_summary.setToolTip(text)

    def set_state(self, state: str, note: str = "") -> None:
        self._state = state if state in _STATE_META else "idle"
        self._note = note
        label, color = _STATE_META[self._state]
        self.lbl_state.setText(label)
        self.lbl_state.setStyleSheet(f"color:{color}; background: transparent;")
        self.lbl_state.setToolTip(note or label)
        self.update()

    def set_expanded(self, expanded: bool) -> None:
        if self.param_panel is None or self.btn_expand is None:
            return
        self._expanded = bool(expanded)
        self.param_panel.setVisible(self._expanded)
        base_lbl = "配置 ›" if self._spec.configurable else "条件 ›"
        self.btn_expand.setText("收起 ∨" if self._expanded else base_lbl)

    def _refresh_cond_badge(self, raw_cond: dict[str, Any]) -> None:
        txt = format_run_condition_badge(raw_cond, task_id=self.task_id)
        if not txt:
            self.lbl_cond_badge.setText("")
            self.lbl_cond_badge.setVisible(False)
            return
        self.lbl_cond_badge.setText(txt)
        bg = T.ROYAL if T.is_light_theme() else "rgba(92, 225, 211, 30)" if T.current_theme_id() == "celadon_ink" else "rgba(201, 169, 97, 36)"
        self.lbl_cond_badge.setStyleSheet(
            f"QLabel {{ color: {T.GOLD_HI}; background: {bg}; border: 1px solid {T.GOLD}; "
            f"border-radius: 4px; padding: 1px 6px; }}"
        )
        self.lbl_cond_badge.setVisible(True)

    def _build_expand_panel(self, raw_params: dict[str, Any], raw_cond: dict[str, Any]) -> QWidget:
        """构建折叠区：包含统一的「执行条件」编辑器以及可选的任务独立参数面板。"""
        wrap = QWidget()
        wrap.setStyleSheet("background: transparent;")
        vl = QVBoxLayout(wrap)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(6)

        cond = normalize_run_condition(raw_cond, task_id=self.task_id)
        cond_box = QFrame()
        cond_box.setStyleSheet(
            f"QFrame {{ background: {'rgba(233, 238, 236, 180)' if T.is_light_theme() else 'rgba(10, 16, 30, 145)'}; "
            f"border: 1px solid {T.SILVER_LO}; border-radius: 5px; }}"
        )
        cl = QVBoxLayout(cond_box)
        cl.setContentsMargins(10, 7, 10, 7)
        cl.setSpacing(6)

        row_c = QHBoxLayout()
        row_c.setSpacing(8)
        row_c.addWidget(_lbl("执行条件", "sans", 8.6, T.GOLD_HI, bold=True))
        self.combo_cond_mode = QComboBox()
        self.combo_cond_mode.addItem("每次都执行（默认）", "always")
        self.combo_cond_mode.addItem("仅指定星期执行", "weekdays")
        self.combo_cond_mode.addItem("本周周常未完成时执行", "until_weekly_done")
        c_idx = self.combo_cond_mode.findData(cond["mode"])
        if c_idx >= 0:
            self.combo_cond_mode.setCurrentIndex(c_idx)
        self.combo_cond_mode.currentIndexChanged.connect(self._on_cond_ui_changed)
        row_c.addWidget(self.combo_cond_mode)

        self.combo_cond_weekly = QComboBox()
        for wk_key, wk_lbl in WEEKLY_TASK_SPECS:
            self.combo_cond_weekly.addItem(wk_lbl, wk_key)
        wk_init = str(cond.get("weekly_key") or WEEKLY_TASK_SPECS[0][0])
        wk_idx = self.combo_cond_weekly.findData(wk_init)
        if wk_idx >= 0:
            self.combo_cond_weekly.setCurrentIndex(wk_idx)
        self.combo_cond_weekly.currentIndexChanged.connect(self._on_cond_ui_changed)
        row_c.addWidget(self.combo_cond_weekly)
        row_c.addStretch(1)
        cl.addLayout(row_c)

        self._cond_days_host = QWidget()
        self._cond_days_host.setStyleSheet("background: transparent;")
        dl = QHBoxLayout(self._cond_days_host)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(6)
        self._cond_day_checks: dict[str, QCheckBox] = {}
        active_days = set(cond.get("weekdays") or ("MON", "SAT"))
        for code, cn in RUN_CONDITION_WEEKDAYS:
            cb = QCheckBox(cn)
            cb.setChecked(code in active_days)
            cb.toggled.connect(self._on_cond_ui_changed)
            self._cond_day_checks[code] = cb
            dl.addWidget(cb)
        dl.addStretch(1)
        cl.addWidget(self._cond_days_host)

        self._cond_days_host.setVisible(cond["mode"] == "weekdays")
        self.combo_cond_weekly.setVisible(cond["mode"] == "until_weekly_done")
        vl.addWidget(cond_box)

        if self._spec.configurable:
            vl.addWidget(self._build_param_panel(raw_params))
        return wrap

    def _on_cond_ui_changed(self) -> None:
        if self._syncing_form:
            return
        mode = str(self.combo_cond_mode.currentData() or "always")
        self._cond_days_host.setVisible(mode == "weekdays")
        self.combo_cond_weekly.setVisible(mode == "until_weekly_done")
        if mode == "weekdays":
            days = [code for code, cb in self._cond_day_checks.items() if cb.isChecked()]
            cond = normalize_run_condition({"mode": "weekdays", "weekdays": days}, task_id=self.task_id)
        elif mode == "until_weekly_done":
            wk = str(self.combo_cond_weekly.currentData() or WEEKLY_TASK_SPECS[0][0])
            cond = normalize_run_condition({"mode": "until_weekly_done", "weekly_key": wk}, task_id=self.task_id)
        else:
            cond = {"mode": "always"}
        self._item = replace(self._item, run_condition=cond)
        self._refresh_cond_badge(cond)
        self.condition_changed.emit(self.uid, cond)

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def set_interactive_enabled(self, enabled: bool) -> None:
        self.chk_enabled.setEnabled(enabled)
        self.drag_handle.set_drag_enabled(enabled)
        self.btn_up.setEnabled(enabled)
        self.btn_down.setEnabled(enabled)
        self.btn_dup.setEnabled(enabled)
        self.btn_del.setEnabled(enabled)
        if self.btn_expand is not None:
            self.btn_expand.setEnabled(enabled)
        if self.param_panel is not None:
            self.param_panel.setEnabled(enabled)

    def _on_check_toggled(self, checked: bool) -> None:
        self._item = replace(self._item, enabled=bool(checked))
        self._apply_visual_tone()
        self.toggled.emit(self.uid, bool(checked))

    def _apply_visual_tone(self) -> None:
        on = self.chk_enabled.isChecked()
        self.icon_badge.set_tone(T.GOLD if on else T.MIST)
        self.lbl_name.setStyleSheet(f"color:{T.IVORY if on else T.MIST}; background: transparent;")
        self.lbl_summary.setStyleSheet(f"color:{T.SILVER if on else T.MIST}; background: transparent;")
        self.lbl_index.setStyleSheet(f"color:{T.GOLD if on else T.MIST}; background: transparent;")
        self.update()

    def _style_param_box(self, box: QFrame) -> None:
        if T.is_light_theme():
            box.setStyleSheet(
                f"QFrame#paramBox {{ background: rgba(235, 241, 240, 210);"
                f" border: 1px solid {T.SILVER_LO}; border-radius: 6px; }}"
            )
        else:
            box.setStyleSheet(
                "QFrame#paramBox { background: rgba(8, 13, 28, 145);"
                " border: 1px solid rgba(154, 169, 194, 58); border-radius: 6px; }"
            )

    def refresh_theme(self) -> None:
        self._apply_enabled_visual()
        if hasattr(self, "_param_box") and self._param_box is not None:
            self._style_param_box(self._param_box)
        if hasattr(self, "_cond_box") and self._cond_box is not None:
            self._cond_box.setStyleSheet(
                f"QFrame {{ background: {'rgba(233, 238, 236, 190)' if T.is_light_theme() else 'rgba(10, 16, 30, 145)'}; "
                f"border: 1px solid {T.SILVER_LO}; border-radius: 6px; }}"
            )
        if hasattr(self, "_refresh_condition_badge"):
            self._refresh_condition_badge()
        self.update()

    def _build_param_panel(self, raw_params: dict[str, Any]) -> QWidget:
        box = QFrame()
        box.setObjectName("paramBox")
        self._param_box = box
        self._style_param_box(box)
        lay = QGridLayout(box)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setHorizontalSpacing(10)
        lay.setVerticalSpacing(7)
        lay.setColumnStretch(1, 1)
        lay.setColumnStretch(3, 1)

        params = normalize_item_params(self.task_id, raw_params)
        self._form_widgets: dict[str, QWidget] = {}

        if self.task_id == "stamina":
            is_custom = params.get("mode") == "custom"
            combo_mode = _fit_combo(QComboBox())
            combo_mode.addItem("跟随「今日行程」目标 / 排班配置", "global")
            combo_mode.addItem("本条独立指定副本与轮数", "custom")
            combo_mode.setCurrentIndex(1 if is_custom else 0)
            self._form_widgets["mode"] = combo_mode

            spec = resolve_stamina_target(params.get("target") or DEFAULT_STAMINA_TARGET)
            combo_cat = _fit_combo(QComboBox(), min_chars=6)
            for cat in list_stamina_categories():
                combo_cat.addItem(cat, cat)
            cidx = combo_cat.findData(spec.category)
            if cidx >= 0:
                combo_cat.setCurrentIndex(cidx)
            self._form_widgets["cat"] = combo_cat

            combo_target = _fit_combo(QComboBox(), min_chars=10)
            self._fill_stamina_targets(combo_target, spec.category, selected=spec.name)
            self._form_widgets["target"] = combo_target

            spin_rounds = QSpinBox()
            spin_rounds.setRange(0, MAX_ROUNDS_SAFE)
            spin_rounds.setSpecialValueText("刷空精力")
            spin_rounds.setSuffix(" 轮")
            spin_rounds.setValue(int(params.get("rounds", 0)) if is_custom else 0)
            self._form_widgets["rounds"] = spin_rounds

            combo_tier = _fit_combo(QComboBox(), min_chars=6)
            combo_tier.addItem("跟随全局选阶", -1)
            for t_val, t_lbl in STAGE_TIERS:
                combo_tier.addItem(t_lbl, t_val)
            tidx = combo_tier.findData(int(params.get("stage_tier", -1)) if is_custom else -1)
            if tidx >= 0:
                combo_tier.setCurrentIndex(tidx)
            self._form_widgets["stage_tier"] = combo_tier

            lay.addWidget(_lbl("执行方式", "sans", 8.6, T.MIST), 0, 0)
            lay.addWidget(combo_mode, 0, 1, 1, 3)
            lay.addWidget(_lbl("历练分类", "sans", 8.6, T.MIST), 1, 0)
            lay.addWidget(combo_cat, 1, 1)
            lay.addWidget(_lbl("目标副本", "sans", 8.6, T.MIST), 1, 2)
            lay.addWidget(combo_target, 1, 3)
            lay.addWidget(_lbl("刷取轮数", "sans", 8.6, T.MIST), 2, 0)
            lay.addWidget(spin_rounds, 2, 1)
            lay.addWidget(_lbl("选阶策略", "sans", 8.6, T.MIST), 2, 2)
            lay.addWidget(combo_tier, 2, 3)

            def _sync_cat() -> None:
                if self._syncing_form:
                    return
                cat_val = str(combo_cat.currentData() or list_stamina_categories()[0])
                self._fill_stamina_targets(combo_target, cat_val)
                self._emit_form_params()

            combo_cat.currentIndexChanged.connect(_sync_cat)
            combo_mode.currentIndexChanged.connect(self._emit_form_params)
            combo_target.currentIndexChanged.connect(self._emit_form_params)
            spin_rounds.valueChanged.connect(self._emit_form_params)
            combo_tier.currentIndexChanged.connect(self._emit_form_params)
            self._sync_custom_enable_state(is_custom)

        elif self.task_id == "gift":
            is_custom = params.get("mode") == "custom"
            gcfg = normalize_gift_config(params) if is_custom else normalize_gift_config(None)
            combo_mode = _fit_combo(QComboBox())
            combo_mode.addItem("跟随「今日行程」送礼偏好", "global")
            combo_mode.addItem("本条独立指定送礼策略", "custom")
            combo_mode.setCurrentIndex(1 if is_custom else 0)
            self._form_widgets["mode"] = combo_mode

            spin_people = QSpinBox()
            spin_people.setRange(1, MAX_GIFT_PEOPLE)
            spin_people.setSuffix(" 人")
            spin_people.setValue(gcfg.max_people)
            self._form_widgets["max_people"] = spin_people

            spin_each = QSpinBox()
            spin_each.setRange(1, DAILY_PERSON_LIMIT)
            spin_each.setSuffix(" 件")
            spin_each.setValue(gcfg.each_count)
            self._form_widgets["each_count"] = spin_each

            cb_normal = QCheckBox("喜欢/专属不足时用普通礼物补齐")
            cb_normal.setChecked(gcfg.allow_normal_gift)
            self._form_widgets["allow_normal_gift"] = cb_normal

            edit_targets = QLineEdit("、".join(gcfg.target_names))
            edit_targets.setPlaceholderText("留空按同谋顺序（逗号或顿号分隔，如：阿芙、厄什栗）")
            self._form_widgets["target_names"] = edit_targets

            edit_skips = QLineEdit("、".join(gcfg.skip_names))
            edit_skips.setPlaceholderText("可选：永不送礼的角色名")
            self._form_widgets["skip_names"] = edit_skips

            cb_auto_buy = QCheckBox("缺喜欢礼物时去内幕交换买")
            cb_auto_buy.setChecked(gcfg.auto_buy)
            self._form_widgets["auto_buy"] = cb_auto_buy

            combo_prio = _fit_combo(QComboBox(), min_chars=8)
            for pkey, plbl in BUY_PRIORITIES:
                combo_prio.addItem(plbl, pkey)
            pidx = combo_prio.findData(gcfg.buy_priority)
            if pidx >= 0:
                combo_prio.setCurrentIndex(pidx)
            self._form_widgets["buy_priority"] = combo_prio

            spin_reserve = QSpinBox()
            spin_reserve.setRange(0, MAX_COIN_VALUE)
            spin_reserve.setSingleStep(10000)
            spin_reserve.setSpecialValueText("不留")
            spin_reserve.setValue(gcfg.coin_reserve)
            self._form_widgets["coin_reserve"] = spin_reserve

            spin_limit = QSpinBox()
            spin_limit.setRange(0, MAX_COIN_VALUE)
            spin_limit.setSingleStep(10000)
            spin_limit.setSpecialValueText("不限")
            spin_limit.setValue(gcfg.coin_limit)
            self._form_widgets["coin_limit"] = spin_limit

            lay.addWidget(_lbl("执行方式", "sans", 8.6, T.MIST), 0, 0)
            lay.addWidget(combo_mode, 0, 1, 1, 3)
            lay.addWidget(_lbl("每日人数", "sans", 8.6, T.MIST), 1, 0)
            lay.addWidget(spin_people, 1, 1)
            lay.addWidget(_lbl("每人件数", "sans", 8.6, T.MIST), 1, 2)
            lay.addWidget(spin_each, 1, 3)
            lay.addWidget(cb_normal, 2, 1, 1, 3)
            lay.addWidget(_lbl("指定对象", "sans", 8.6, T.MIST), 3, 0)
            lay.addWidget(edit_targets, 3, 1, 1, 3)
            lay.addWidget(_lbl("跳过对象", "sans", 8.6, T.MIST), 4, 0)
            lay.addWidget(edit_skips, 4, 1, 1, 3)
            lay.addWidget(cb_auto_buy, 5, 0, 1, 2)
            lay.addWidget(combo_prio, 5, 2, 1, 2)
            lay.addWidget(_lbl("古董币留存", "sans", 8.6, T.MIST), 6, 0)
            lay.addWidget(spin_reserve, 6, 1)
            lay.addWidget(_lbl("单次限额", "sans", 8.6, T.MIST), 6, 2)
            lay.addWidget(spin_limit, 6, 3)

            combo_mode.currentIndexChanged.connect(self._emit_form_params)
            spin_people.valueChanged.connect(self._emit_form_params)
            spin_each.valueChanged.connect(self._emit_form_params)
            cb_normal.toggled.connect(self._emit_form_params)
            edit_targets.editingFinished.connect(self._emit_form_params)
            edit_skips.editingFinished.connect(self._emit_form_params)
            cb_auto_buy.toggled.connect(self._emit_form_params)
            combo_prio.currentIndexChanged.connect(self._emit_form_params)
            spin_reserve.valueChanged.connect(self._emit_form_params)
            spin_limit.valueChanged.connect(self._emit_form_params)
            self._sync_custom_enable_state(is_custom)

        elif self.task_id == "coffee":
            is_custom = params.get("mode") == "custom"
            combo_mode = _fit_combo(QComboBox())
            combo_mode.addItem("跟随「城中玩法 → 咖啡工坊」配置", "saved")
            combo_mode.addItem("本条独立指定参数", "custom")
            combo_mode.setCurrentIndex(1 if is_custom else 0)
            self._form_widgets["mode"] = combo_mode

            combo_tab = _fit_combo(QComboBox(), min_chars=6)
            for tab in ("日常营业", "峰值营业"):
                combo_tab.addItem(tab, tab)
            tidx = combo_tab.findData(str(params.get("tab", "日常营业")))
            if tidx >= 0:
                combo_tab.setCurrentIndex(tidx)
            self._form_widgets["tab"] = combo_tab

            spin_rounds = QSpinBox()
            spin_rounds.setRange(1, 30)
            spin_rounds.setSuffix(" 轮")
            spin_rounds.setValue(int(params.get("max_rounds", 1)))
            self._form_widgets["max_rounds"] = spin_rounds

            cb_adv = QCheckBox("通关后自动冲下一星级")
            cb_adv.setChecked(bool(params.get("auto_advance_stage", True)))
            self._form_widgets["auto_advance_stage"] = cb_adv

            lay.addWidget(_lbl("参数来源", "sans", 8.6, T.MIST), 0, 0)
            lay.addWidget(combo_mode, 0, 1, 1, 3)
            lay.addWidget(_lbl("营业模式", "sans", 8.6, T.MIST), 1, 0)
            lay.addWidget(combo_tab, 1, 1)
            lay.addWidget(_lbl("连刷轮数", "sans", 8.6, T.MIST), 1, 2)
            lay.addWidget(spin_rounds, 1, 3)
            lay.addWidget(cb_adv, 2, 1, 1, 3)

            combo_mode.currentIndexChanged.connect(self._emit_form_params)
            combo_tab.currentIndexChanged.connect(self._emit_form_params)
            spin_rounds.valueChanged.connect(self._emit_form_params)
            cb_adv.toggled.connect(self._emit_form_params)
            self._sync_custom_enable_state(is_custom)

        elif self.task_id == "hilbert":
            is_custom = params.get("mode") == "custom"
            combo_mode = _fit_combo(QComboBox())
            combo_mode.addItem("跟随「城中玩法 → 希尔伯特旅馆」配置", "saved")
            combo_mode.addItem("本条独立指定参数", "custom")
            combo_mode.setCurrentIndex(1 if is_custom else 0)
            self._form_widgets["mode"] = combo_mode

            combo_play = _fit_combo(QComboBox(), min_chars=8)
            combo_play.addItem("完整爬塔通关（1/12 → 12/12）", "full_run")
            combo_play.addItem("仅刷第 1 关速刷", "floor1_farm")
            pidx = combo_play.findData(str(params.get("play_mode", "full_run")))
            if pidx >= 0:
                combo_play.setCurrentIndex(pidx)
            self._form_widgets["play_mode"] = combo_play

            combo_tier = _fit_combo(QComboBox(), min_chars=6)
            for tier in _HILBERT_TIERS:
                combo_tier.addItem(tier, tier)
            tridx = combo_tier.findData(str(params.get("tier_name", _HILBERT_TIERS[0])))
            if tridx >= 0:
                combo_tier.setCurrentIndex(tridx)
            self._form_widgets["tier_name"] = combo_tier

            combo_diff = _fit_combo(QComboBox(), min_chars=6)
            combo_diff.addItem("自动最高已解锁", 0)
            for d in range(1, 6):
                combo_diff.addItem(f"难度 {d}", d)
            didx = combo_diff.findData(int(params.get("difficulty", 0)))
            if didx >= 0:
                combo_diff.setCurrentIndex(didx)
            self._form_widgets["difficulty"] = combo_diff

            spin_rounds = QSpinBox()
            spin_rounds.setRange(1, 30)
            spin_rounds.setSuffix(" 轮")
            spin_rounds.setValue(int(params.get("max_rounds", 1)))
            self._form_widgets["max_rounds"] = spin_rounds

            combo_door = _fit_combo(QComboBox(), min_chars=8)
            for k, lbl in _HILBERT_DOOR_PRESETS:
                combo_door.addItem(lbl, k)
            dridx = combo_door.findData(str(params.get("door_preset", "combat_steady")))
            if dridx >= 0:
                combo_door.setCurrentIndex(dridx)
            self._form_widgets["door_preset"] = combo_door

            combo_card = _fit_combo(QComboBox(), min_chars=8)
            for k, lbl in _HILBERT_CARD_STRATEGIES:
                combo_card.addItem(lbl, k)
            csidx = combo_card.findData(str(params.get("card_strategy", "")))
            if csidx >= 0:
                combo_card.setCurrentIndex(csidx)
            self._form_widgets["card_strategy"] = combo_card

            lay.addWidget(_lbl("参数来源", "sans", 8.6, T.MIST), 0, 0)
            lay.addWidget(combo_mode, 0, 1, 1, 3)
            lay.addWidget(_lbl("爬塔模式", "sans", 8.6, T.MIST), 1, 0)
            lay.addWidget(combo_play, 1, 1)
            lay.addWidget(_lbl("旅馆层级", "sans", 8.6, T.MIST), 1, 2)
            lay.addWidget(combo_tier, 1, 3)
            lay.addWidget(_lbl("挑战难度", "sans", 8.6, T.MIST), 2, 0)
            lay.addWidget(combo_diff, 2, 1)
            lay.addWidget(_lbl("连刷轮数", "sans", 8.6, T.MIST), 2, 2)
            lay.addWidget(spin_rounds, 2, 3)
            lay.addWidget(_lbl("选门策略", "sans", 8.6, T.MIST), 3, 0)
            lay.addWidget(combo_door, 3, 1)
            lay.addWidget(_lbl("选卡策略", "sans", 8.6, T.MIST), 3, 2)
            lay.addWidget(combo_card, 3, 3)

            for w in (combo_mode, combo_play, combo_tier, combo_diff, combo_door, combo_card):
                w.currentIndexChanged.connect(self._emit_form_params)
            spin_rounds.valueChanged.connect(self._emit_form_params)
            self._sync_custom_enable_state(is_custom)

        elif self.task_id == "redvine":
            is_custom = params.get("mode") == "custom"
            combo_mode = _fit_combo(QComboBox())
            combo_mode.addItem("跟随「城中玩法 → 红藤秘弈」配置", "saved")
            combo_mode.addItem("本条独立指定参数", "custom")
            combo_mode.setCurrentIndex(1 if is_custom else 0)
            self._form_widgets["mode"] = combo_mode

            combo_char = _fit_combo(QComboBox(), min_chars=6)
            combo_char.addItem("当前角色（不切换）", 0)
            for idx_c in range(1, 7):
                combo_char.addItem(f"{idx_c:02d} 号角色", idx_c)
            ch_val = int(params.get("character_index", 0))
            chidx = combo_char.findData(ch_val)
            if chidx >= 0:
                combo_char.setCurrentIndex(chidx)
            self._form_widgets["character_index"] = combo_char

            combo_diff = _fit_combo(QComboBox(), min_chars=6)
            self._form_widgets["difficulty"] = combo_diff

            def _refill_redvine_diffs(selected_diff: int | None = None) -> None:
                c_idx = int(combo_char.currentData() or 0)
                max_d = 8 if c_idx in (0, 1) else 3
                cur_d = int(selected_diff if selected_diff is not None else (combo_diff.currentData() or 1))
                cur_d = max(1, min(max_d, cur_d))
                combo_diff.blockSignals(True)
                combo_diff.clear()
                for d in range(1, max_d + 1):
                    combo_diff.addItem(f"难度 {d}", d)
                d_i = combo_diff.findData(cur_d)
                combo_diff.setCurrentIndex(d_i if d_i >= 0 else 0)
                combo_diff.blockSignals(False)

            _refill_redvine_diffs(int(params.get("difficulty", 1)))

            spin_loops = QSpinBox()
            spin_loops.setRange(1, 50)
            spin_loops.setSuffix(" 轮")
            spin_loops.setValue(int(params.get("loops", 1)))
            self._form_widgets["loops"] = spin_loops

            cb_adv = QCheckBox("通关后自动闯下一难度")
            cb_adv.setChecked(bool(params.get("auto_advance", False)))
            self._form_widgets["auto_advance"] = cb_adv

            lay.addWidget(_lbl("参数来源", "sans", 8.6, T.MIST), 0, 0)
            lay.addWidget(combo_mode, 0, 1, 1, 3)
            lay.addWidget(_lbl("对弈角色", "sans", 8.6, T.MIST), 1, 0)
            lay.addWidget(combo_char, 1, 1)
            lay.addWidget(_lbl("起始难度", "sans", 8.6, T.MIST), 1, 2)
            lay.addWidget(combo_diff, 1, 3)
            lay.addWidget(_lbl("连刷轮数", "sans", 8.6, T.MIST), 2, 0)
            lay.addWidget(spin_loops, 2, 1)
            lay.addWidget(cb_adv, 2, 2, 1, 2)

            def _on_redvine_char_changed() -> None:
                if self._syncing_form:
                    return
                _refill_redvine_diffs()
                self._emit_form_params()

            combo_char.currentIndexChanged.connect(_on_redvine_char_changed)
            combo_mode.currentIndexChanged.connect(self._emit_form_params)
            combo_diff.currentIndexChanged.connect(self._emit_form_params)
            spin_loops.valueChanged.connect(self._emit_form_params)
            cb_adv.toggled.connect(self._emit_form_params)
            self._sync_custom_enable_state(is_custom)

        return box

    def _fill_stamina_targets(self, combo: QComboBox, category: str, *, selected: str | None = None) -> None:
        combo.blockSignals(True)
        try:
            combo.clear()
            for spec in stamina_targets_by_category(category):
                combo.addItem(f"{spec.name}（{spec.desc}）", spec.name)
            if selected:
                idx = combo.findData(selected)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
        finally:
            combo.blockSignals(False)

    def refresh_stamina_choices(self) -> None:
        if self.task_id != "stamina" or not hasattr(self, "_form_widgets"):
            return
        combo_cat = self._form_widgets.get("cat")
        combo_target = self._form_widgets.get("target")
        if not isinstance(combo_cat, QComboBox) or not isinstance(combo_target, QComboBox):
            return
        cur_target = str(combo_target.currentData() or DEFAULT_STAMINA_TARGET)
        spec = resolve_stamina_target(cur_target)
        self._syncing_form = True
        try:
            combo_cat.blockSignals(True)
            combo_cat.clear()
            for cat in list_stamina_categories():
                combo_cat.addItem(cat, cat)
            cidx = combo_cat.findData(spec.category)
            if cidx >= 0:
                combo_cat.setCurrentIndex(cidx)
            combo_cat.blockSignals(False)
            self._fill_stamina_targets(combo_target, spec.category, selected=spec.name)
        finally:
            self._syncing_form = False

    def _sync_custom_enable_state(self, is_custom: bool) -> None:
        buy_cb = self._form_widgets.get("auto_buy") if self.task_id == "gift" else None
        buy_on = bool(is_custom and isinstance(buy_cb, QCheckBox) and buy_cb.isChecked())
        for key, w in self._form_widgets.items():
            if key == "mode":
                continue
            if self.task_id == "gift" and key in ("buy_priority", "coin_reserve", "coin_limit"):
                w.setEnabled(buy_on)
            else:
                w.setEnabled(is_custom)

    def _collect_form_params(self) -> dict[str, Any]:
        if not hasattr(self, "_form_widgets") or "mode" not in self._form_widgets:
            return {}
        mode_cb = self._form_widgets["mode"]
        assert isinstance(mode_cb, QComboBox)
        mode = str(mode_cb.currentData() or "")
        is_custom = mode == "custom"
        self._sync_custom_enable_state(is_custom)
        if not is_custom:
            return {}

        if self.task_id == "stamina":
            combo_target = self._form_widgets["target"]
            spin_rounds = self._form_widgets["rounds"]
            combo_tier = self._form_widgets["stage_tier"]
            assert isinstance(combo_target, QComboBox)
            assert isinstance(spin_rounds, QSpinBox)
            assert isinstance(combo_tier, QComboBox)
            return normalize_item_params(
                "stamina",
                {
                    "mode": "custom",
                    "target": str(combo_target.currentData() or DEFAULT_STAMINA_TARGET),
                    "rounds": int(spin_rounds.value()),
                    "stage_tier": int(combo_tier.currentData()),
                },
            )
        if self.task_id == "gift":
            return normalize_item_params(
                "gift",
                {
                    "mode": "custom",
                    "max_people": int(self._form_widgets["max_people"].value()),  # type: ignore[attr-defined]
                    "each_count": int(self._form_widgets["each_count"].value()),  # type: ignore[attr-defined]
                    "allow_normal_gift": bool(self._form_widgets["allow_normal_gift"].isChecked()),  # type: ignore[attr-defined]
                    "target_names": list(parse_name_list(self._form_widgets["target_names"].text())),  # type: ignore[attr-defined]
                    "skip_names": list(parse_name_list(self._form_widgets["skip_names"].text())),  # type: ignore[attr-defined]
                    "auto_buy": bool(self._form_widgets["auto_buy"].isChecked()),  # type: ignore[attr-defined]
                    "buy_priority": str(self._form_widgets["buy_priority"].currentData() or "best"),  # type: ignore[attr-defined]
                    "coin_reserve": int(self._form_widgets["coin_reserve"].value()),  # type: ignore[attr-defined]
                    "coin_limit": int(self._form_widgets["coin_limit"].value()),  # type: ignore[attr-defined]
                },
            )
        if self.task_id == "coffee":
            combo_tab = self._form_widgets["tab"]
            spin_rounds = self._form_widgets["max_rounds"]
            cb_adv = self._form_widgets["auto_advance_stage"]
            assert isinstance(combo_tab, QComboBox)
            assert isinstance(spin_rounds, QSpinBox)
            assert isinstance(cb_adv, QCheckBox)
            return normalize_item_params(
                "coffee",
                {
                    "mode": "custom",
                    "tab": str(combo_tab.currentData() or "日常营业"),
                    "max_rounds": int(spin_rounds.value()),
                    "auto_advance_stage": cb_adv.isChecked(),
                },
            )
        if self.task_id == "hilbert":
            payload_h: dict[str, Any] = {
                "mode": "custom",
                "play_mode": str(self._form_widgets["play_mode"].currentData()),  # type: ignore[attr-defined]
                "tier_name": str(self._form_widgets["tier_name"].currentData()),  # type: ignore[attr-defined]
                "difficulty": int(self._form_widgets["difficulty"].currentData()),  # type: ignore[attr-defined]
                "max_rounds": int(self._form_widgets["max_rounds"].value()),  # type: ignore[attr-defined]
                "door_preset": str(self._form_widgets["door_preset"].currentData()),  # type: ignore[attr-defined]
            }
            cs_val = str(self._form_widgets["card_strategy"].currentData() or "")  # type: ignore[attr-defined]
            if cs_val:
                payload_h["card_strategy"] = cs_val
            return normalize_item_params("hilbert", payload_h)
        if self.task_id == "redvine":
            return normalize_item_params(
                "redvine",
                {
                    "mode": "custom",
                    "character_index": int(self._form_widgets["character_index"].currentData()),  # type: ignore[attr-defined]
                    "difficulty": int(self._form_widgets["difficulty"].currentData()),  # type: ignore[attr-defined]
                    "loops": int(self._form_widgets["loops"].value()),  # type: ignore[attr-defined]
                    "auto_advance": bool(self._form_widgets["auto_advance"].isChecked()),  # type: ignore[attr-defined]
                },
            )
        return {}

    def _emit_form_params(self) -> None:
        if self._syncing_form:
            return
        params = self._collect_form_params()
        self._item = replace(self._item, params=params)
        self.params_changed.emit(self.uid, params)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        on = self.chk_enabled.isChecked()
        accent = {
            "running": T.GOLD_HI,
            "done": T.JADE,
            "failed": T.CRIMSON,
        }.get(self._state, T.GOLD if on else T.SILVER_LO)

        if T.is_liquid_glass():
            paint_liquid_glass(p, r, radius=9.0, highlight=(self._state == "running"), tint_alpha=122 if on else 84)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qc(T.NAVY if on else T.NIGHT, 195 if on else 145))
            p.drawRoundedRect(r, 6.0, 6.0)
            paint_silver_frame(p, r, highlight=(self._state == "running" or on), radius=6.0)

        # 左侧状态竖条
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qc(accent, 230 if on else 95))
        p.drawRoundedRect(QRectF(r.left() + 2.0, r.top() + 6.0, 3.0, max(12.0, r.height() - 12.0)), 1.5, 1.5)


class _DropQueueContainer(QWidget):
    """支持拖拽重排并绘制鎏金插入指示线的队列容器。"""

    item_dropped = Signal(str, int)  # uid, target_index

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._drop_indicator_y: int | None = None
        self._rows: list[PipelineItemRow] = []
        self.vbox = QVBoxLayout(self)
        self.vbox.setContentsMargins(0, 0, 0, 0)
        self.vbox.setSpacing(7)

    def set_rows_ref(self, rows: list[PipelineItemRow]) -> None:
        self._rows = rows

    def _compute_drop_index(self, pos_y: int) -> tuple[int, int]:
        if not self._rows:
            return 0, 2
        for idx, row in enumerate(self._rows):
            mid = row.y() + row.height() // 2
            if pos_y < mid:
                return idx, max(1, row.y() - 3)
        last = self._rows[-1]
        return len(self._rows), last.y() + last.height() + 2

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasFormat(_MIME_ITEM_UID):
            event.acceptProposedAction()
            _, y = self._compute_drop_index(int(event.position().y()))
            self._drop_indicator_y = y
            self.update()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasFormat(_MIME_ITEM_UID):
            event.acceptProposedAction()
            _, y = self._compute_drop_index(int(event.position().y()))
            if self._drop_indicator_y != y:
                self._drop_indicator_y = y
                self.update()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._drop_indicator_y = None
        self.update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        self._drop_indicator_y = None
        self.update()
        if not event.mimeData().hasFormat(_MIME_ITEM_UID):
            event.ignore()
            return
        uid = bytes(event.mimeData().data(_MIME_ITEM_UID)).decode("utf-8", errors="ignore").strip()
        target_idx, _ = self._compute_drop_index(int(event.position().y()))
        event.acceptProposedAction()
        if uid:
            self.item_dropped.emit(uid, target_idx)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if self._drop_indicator_y is not None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(qc(T.GOLD_HI, 235), 2.2))
            p.drawLine(6, self._drop_indicator_y, self.width() - 6, self._drop_indicator_y)


class _CatalogChipButton(QPushButton):
    """任务库快捷添加按钮：`+ 任务名  [已添加数]`。"""

    def __init__(self, task_id: str, name: str, description: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.task_id = task_id
        self._name = name
        self._count = 0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"点击添加到当前方案队列\n{description}")
        self.setFixedHeight(30)
        self.setMinimumWidth(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFont(font("sans", 8.8, bold=False))
        self.set_count(0)

    def set_count(self, count: int) -> None:
        self._count = max(0, int(count))
        badge = f"   [{self._count}]" if self._count > 0 else ""
        self.setText(f"+ {self._name}{badge}")
        self.refresh_theme()

    def refresh_theme(self) -> None:
        if T.is_light_theme():
            border = T.GOLD if self._count > 0 else T.SILVER_LO
            fg = T.GOLD_HI if self._count > 0 else T.IVORY
            bg = T.ROYAL if self._count > 0 else "#FFFFFF"
            self.setStyleSheet(
                f"QPushButton {{ background: {bg}; color: {fg};"
                f" border: 1px solid {border}; border-radius: 5px; padding: 0 11px; text-align: left; }}"
                f"QPushButton:hover {{ background: {T.ROYAL}; color: {T.GOLD_HI}; border-color: {T.GOLD}; }}"
                f"QPushButton:disabled {{ color: rgba(82, 100, 105, 110); border-color: rgba(180, 194, 192, 120); }}"
            )
        else:
            border = T.GOLD if self._count > 0 else "rgba(154, 169, 194, 82)"
            fg = T.GOLD_HI if self._count > 0 else T.IVORY
            bg = "rgba(30, 44, 78, 175)" if self._count > 0 else "rgba(14, 21, 42, 155)"
            self.setStyleSheet(
                f"QPushButton {{ background: {bg}; color: {fg};"
                f" border: 1px solid {border}; border-radius: 5px; padding: 0 11px; text-align: left; }}"
                f"QPushButton:hover {{ background: rgba(42, 62, 108, 215); color: {T.GOLD_HI}; border-color: {T.GOLD_HI}; }}"
                f"QPushButton:disabled {{ color: rgba(138, 148, 174, 110); border-color: rgba(138, 148, 174, 42); }}"
            )


class PipelinePanel(QWidget):
    """自由组合任务编排主面板：多方案标签栏 + 可拖拽任务队列 + 分类任务库。"""

    pipeline_changed = Signal()

    def __init__(
        self,
        *,
        pipelines_path: Path = PIPELINES_PATH,
        legacy_selected_steps: Sequence[str] | None = None,
        summary_context_provider: Callable[[], tuple[str, Sequence[StaminaPlanItem], bool]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._path = Path(pipelines_path)
        self._summary_provider = summary_context_provider or (lambda: (DEFAULT_STAMINA_TARGET, (), False))
        self._store: PipelineStore = load_pipeline_store(self._path, legacy_selected_steps=legacy_selected_steps)
        self._running = False
        self._expanded_uids: set[str] = set()
        self._rows: list[PipelineItemRow] = []
        self._row_by_uid: dict[str, PipelineItemRow] = {}
        self._profile_btns: dict[str, QPushButton] = {}
        self._catalog_btns: dict[str, _CatalogChipButton] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # ---- 1. 多方案切换与管理卡片（双行紧凑布局，彻底避免方案增多时横向溢出） ----
        prof_card = OrnateCard(notch=False, alpha=165, variant="silver")
        pl_v = QVBoxLayout(prof_card)
        pl_v.setContentsMargins(14, 9, 14, 9)
        pl_v.setSpacing(7)

        pl_top = QHBoxLayout()
        pl_top.setSpacing(8)
        pl_top.addWidget(_lbl("任务方案", "serif", 10.2, T.GOLD_HI, bold=True))
        pl_top.addWidget(_lbl("· 所有修改实时自动保存，支持多套方案一键切换", "sans", 8.2, T.MIST))
        pl_top.addStretch(1)

        self.btn_new_profile = GoldButton("+ 新建方案", compact=True)
        self.btn_new_profile.setMinimumWidth(84)
        self.btn_new_profile.setToolTip("新建一套空白方案，从下方任务库自由添加小任务")
        self.btn_new_profile.clicked.connect(self._prompt_new_profile)
        self.btn_dup_profile = GoldButton("另存为", compact=True)
        self.btn_dup_profile.setMinimumWidth(64)
        self.btn_dup_profile.setToolTip("将当前队列副本另存为一套新方案（当前方案改动已自动保存）")
        self.btn_dup_profile.clicked.connect(self._prompt_duplicate_profile)
        self.btn_rename_profile = GoldButton("重命名", compact=True)
        self.btn_rename_profile.setMinimumWidth(64)
        self.btn_rename_profile.setToolTip("修改当前方案的显示名称")
        self.btn_rename_profile.clicked.connect(self._prompt_rename_profile)
        self.btn_del_profile = GoldButton("删除", compact=True)
        self.btn_del_profile.setMinimumWidth(52)
        self.btn_del_profile.setToolTip("删除当前方案（至少保留 1 套方案）")
        self.btn_del_profile.clicked.connect(self._confirm_delete_profile)
        self.btn_export_profile = GoldButton("导出抄作业", compact=True)
        self.btn_export_profile.setMinimumWidth(86)
        self.btn_export_profile.setToolTip("将当前方案脱敏导出为紧凑分享 JSON 并复制到剪贴板，方便发给群友抄作业")
        self.btn_export_profile.clicked.connect(self.export_active_profile_to_clipboard)
        self.btn_import_profile = GoldButton("导入方案", compact=True)
        self.btn_import_profile.setMinimumWidth(78)
        self.btn_import_profile.setToolTip("从分享文本/JSON 严格校验并导入为新方案（绝不覆写已有同名方案）")
        self.btn_import_profile.clicked.connect(self._prompt_import_profile)
        for b in (
            self.btn_new_profile,
            self.btn_dup_profile,
            self.btn_rename_profile,
            self.btn_export_profile,
            self.btn_import_profile,
            self.btn_del_profile,
        ):
            pl_top.addWidget(b)
        pl_v.addLayout(pl_top)

        self._profile_tabs_host = QWidget()
        self._profile_tabs_host.setStyleSheet("background: transparent;")
        self._profile_tabs_lay = QGridLayout(self._profile_tabs_host)
        self._profile_tabs_lay.setContentsMargins(0, 0, 0, 0)
        self._profile_tabs_lay.setHorizontalSpacing(6)
        self._profile_tabs_lay.setVerticalSpacing(6)
        pl_v.addWidget(self._profile_tabs_host)
        root.addWidget(prof_card)

        # ---- 2. 队列工具栏 + 拖拽队列列表 ----
        q_head = QHBoxLayout()
        q_head.setSpacing(8)
        self.lbl_queue_title = _lbl("执行队列", "sans", 9.4, T.GOLD_HI, bold=True)
        self.lbl_queue_count = _lbl("", "mono", 8.6, T.MIST)
        q_head.addWidget(self.lbl_queue_title)
        q_head.addWidget(self.lbl_queue_count)
        lbl_hint = _lbl("· 拖拽 ⋮⋮ 或 ↑↓ 排序，点「配置 ›」单独设参", "sans", 8.2, T.MIST)
        lbl_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        q_head.addWidget(lbl_hint, 1)

        self.btn_select_all = _MiniActionButton("全选", "勾选当前方案全部小任务")
        self.btn_select_all.setMinimumWidth(46)
        self.btn_select_all.clicked.connect(lambda: self.select_all(True))
        self.btn_select_none = _MiniActionButton("全不选", "取消勾选当前方案全部小任务")
        self.btn_select_none.setMinimumWidth(54)
        self.btn_select_none.clicked.connect(lambda: self.select_all(False))
        self.btn_expand_all = _MiniActionButton("全部展开", "展开或收起所有可配置条目的参数面板")
        self.btn_expand_all.setMinimumWidth(68)
        self.btn_expand_all.clicked.connect(self._toggle_expand_all)
        self.btn_reset_default = _MiniActionButton("恢复默认", "将当前方案恢复为默认任务序列（会先弹窗确认）")
        self.btn_reset_default.setMinimumWidth(68)
        self.btn_reset_default.clicked.connect(self._confirm_reset_active_profile)
        q_head.addWidget(self.btn_select_all)
        q_head.addWidget(self.btn_select_none)
        q_head.addWidget(self.btn_expand_all)
        q_head.addWidget(self.btn_reset_default)
        root.addLayout(q_head)

        self.queue_container = _DropQueueContainer()
        self.queue_container.item_dropped.connect(self._on_item_dropped)
        root.addWidget(self.queue_container)

        self.lbl_empty_queue = _lbl("当前方案暂无小任务，请点击下方「任务库」中的 + 按钮自由添加……", "sans", 9.0, T.MIST)
        self.lbl_empty_queue.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_empty_queue.setContentsMargins(0, 14, 0, 14)
        self.lbl_empty_queue.setVisible(False)
        root.addWidget(self.lbl_empty_queue)

        # ---- 3. 分类任务库（支持搜索 + 点击 + 一键添加） ----
        self.catalog_card = OrnateCard(notch=False, alpha=158, variant="silver")
        cl = QVBoxLayout(self.catalog_card)
        cl.setContentsMargins(14, 10, 14, 10)
        cl.setSpacing(8)

        c_hdr = QHBoxLayout()
        c_hdr.setSpacing(8)
        c_hdr.addWidget(_lbl("任务库 · 点击自由加入队列", "serif", 10.0, T.GOLD_HI, bold=True))
        self.edit_catalog_search = QLineEdit()
        self.edit_catalog_search.setPlaceholderText("搜索小任务（体力 / 旅馆 / 咖啡 / 红藤）…")
        self.edit_catalog_search.setClearButtonEnabled(True)
        self.edit_catalog_search.setMaximumWidth(220)
        self.edit_catalog_search.setMinimumWidth(150)
        self.edit_catalog_search.textChanged.connect(self._filter_catalog)
        c_hdr.addStretch(1)
        c_hdr.addWidget(self.edit_catalog_search)
        self.btn_toggle_catalog = _MiniActionButton("收起 ∨", "折叠或展开任务库")
        self.btn_toggle_catalog.setMinimumWidth(58)
        self.btn_toggle_catalog.clicked.connect(self._toggle_catalog_body)
        c_hdr.addWidget(self.btn_toggle_catalog)
        cl.addLayout(c_hdr)

        self._catalog_body = QWidget()
        self._catalog_body.setStyleSheet("background: transparent;")
        cb_lay = QVBoxLayout(self._catalog_body)
        cb_lay.setContentsMargins(0, 2, 0, 0)
        cb_lay.setSpacing(7)

        self._cat_sections: list[tuple[QWidget, list[_CatalogChipButton]]] = []
        for cat_key, cat_title in PIPELINE_CATEGORIES:
            specs = list_pipeline_tasks(cat_key)
            if not specs:
                continue
            sec = QWidget()
            sec.setStyleSheet("background: transparent;")
            sl = QVBoxLayout(sec)
            sl.setContentsMargins(0, 0, 0, 0)
            sl.setSpacing(4)
            sl.addWidget(_lbl(f"{cat_title} ({len(specs)})", "sans", 8.4, T.MIST, bold=True))
            grid = QGridLayout()
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            chips: list[_CatalogChipButton] = []
            for idx_s, spec in enumerate(specs):
                btn = _CatalogChipButton(spec.id, spec.name, spec.description)
                btn.clicked.connect(lambda _c=False, tid=spec.id: self.add_task(tid))
                self._catalog_btns[spec.id] = btn
                chips.append(btn)
                grid.addWidget(btn, idx_s // 4, idx_s % 4)
            for col in range(4):
                grid.setColumnStretch(col, 1)
            sl.addLayout(grid)
            cb_lay.addWidget(sec)
            self._cat_sections.append((sec, chips))
        cl.addWidget(self._catalog_body)
        root.addWidget(self.catalog_card)

        self._rebuild_profile_tabs()
        self._rebuild_queue_rows()

    # ---------- 数据访问与外部 API ----------
    @property
    def store(self) -> PipelineStore:
        return self._store

    def active_profile(self) -> PipelineProfile:
        return self._store.active_profile()

    def current_items(self) -> tuple[PipelineItem, ...]:
        return self.active_profile().items

    def enabled_items(self) -> list[PipelineItem]:
        return self.active_profile().enabled_items()

    def row_for_uid(self, uid: str) -> PipelineItemRow | None:
        return self._row_by_uid.get(uid)

    def first_row_for_task(self, task_id: str) -> PipelineItemRow | None:
        for row in self._rows:
            if row.task_id == task_id:
                return row
        return None

    def _save_and_notify(self) -> None:
        save_pipeline_store(self._store, self._path)
        self._update_counts_and_catalog()
        self.pipeline_changed.emit()

    def _update_active_profile(self, new_profile: PipelineProfile) -> None:
        updated = tuple(new_profile if p.id == new_profile.id else p for p in self._store.profiles)
        self._store = PipelineStore(active_profile_id=new_profile.id, profiles=updated)

    def reload_from_disk(self, *, legacy_selected_steps: Sequence[str] | None = None) -> None:
        self._store = load_pipeline_store(self._path, legacy_selected_steps=legacy_selected_steps)
        self._expanded_uids.clear()
        self._rebuild_profile_tabs()
        self._rebuild_queue_rows()
        self.pipeline_changed.emit()

    # ---------- 方案管理 ----------
    def select_profile(self, profile_id: str) -> bool:
        if self._running or self._store.get_profile(profile_id) is None:
            return False
        if self._store.active_profile_id == profile_id:
            return True
        self._store = replace(self._store, active_profile_id=profile_id)
        self._expanded_uids.clear()
        self._rebuild_profile_tabs()
        self._rebuild_queue_rows()
        self._save_and_notify()
        return True

    def select_profile_by_query(self, query: str) -> PipelineProfile | None:
        """按方案名称或 ID 切换激活方案（供命令行 --pipeline 使用）。"""
        prof = self._store.find_profile(query)
        if prof is None:
            return None
        if not self.select_profile(prof.id):
            return None
        return prof

    def profile_names(self) -> list[str]:
        return [p.name for p in self._store.profiles]

    def create_profile(self, name: str, items: Sequence[PipelineItem] | None = None) -> PipelineProfile | None:
        clean = str(name or "").strip()[:28]
        if not clean or len(self._store.profiles) >= MAX_PROFILES:
            return None
        pid = new_profile_id()
        init_items = tuple(items) if items is not None else ()
        prof = PipelineProfile(id=pid, name=clean, items=init_items)
        self._store = PipelineStore(active_profile_id=pid, profiles=(*self._store.profiles, prof))
        self._expanded_uids.clear()
        self._rebuild_profile_tabs()
        self._rebuild_queue_rows()
        self._save_and_notify()
        return prof

    def duplicate_active_profile(self, name: str | None = None) -> PipelineProfile | None:
        cur = self.active_profile()
        new_name = str(name or f"{cur.name} 副本").strip()[:28]
        cloned_items = tuple(
            PipelineItem(
                uid=new_item_uid(),
                task_id=it.task_id,
                enabled=it.enabled,
                params=dict(it.params),
                run_condition=dict(it.run_condition),
            )
            for it in cur.items
        )
        return self.create_profile(new_name, items=cloned_items)

    def rename_active_profile(self, new_name: str) -> bool:
        clean = str(new_name or "").strip()[:28]
        if not clean:
            return False
        cur = self.active_profile()
        self._update_active_profile(replace(cur, name=clean))
        self._rebuild_profile_tabs()
        self._save_and_notify()
        return True

    def delete_active_profile(self) -> bool:
        if len(self._store.profiles) <= 1:
            return False
        cur = self.active_profile()
        rem = tuple(p for p in self._store.profiles if p.id != cur.id)
        self._store = PipelineStore(active_profile_id=rem[0].id, profiles=rem)
        self._expanded_uids.clear()
        self._rebuild_profile_tabs()
        self._rebuild_queue_rows()
        self._save_and_notify()
        return True

    def reset_active_profile_to_default(self) -> None:
        if self._running:
            return
        cur = self.active_profile()
        defaults = {p.id: p for p in build_default_profiles()}
        template = defaults.get(cur.id, defaults["default_daily"])
        self._update_active_profile(replace(cur, items=template.items))
        self._expanded_uids.clear()
        self._rebuild_queue_rows()
        self._save_and_notify()

    # ---------- 队列编辑 ----------
    def add_task(
        self,
        task_id: str,
        *,
        enabled: bool = True,
        params: dict[str, Any] | None = None,
    ) -> str | None:
        if self._running:
            return None
        get_pipeline_task(task_id)
        cur = self.active_profile()
        if len(cur.items) >= MAX_ITEMS_PER_PROFILE:
            return None
        uid = new_item_uid()
        item = PipelineItem(
            uid=uid,
            task_id=task_id,
            enabled=bool(enabled),
            params=normalize_item_params(task_id, params or {}),
        )
        self._update_active_profile(replace(cur, items=(*cur.items, item)))
        self._rebuild_queue_rows()
        self._save_and_notify()
        return uid

    def remove_item(self, uid: str) -> bool:
        if self._running:
            return False
        cur = self.active_profile()
        new_items = tuple(it for it in cur.items if it.uid != uid)
        if len(new_items) == len(cur.items):
            return False
        self._expanded_uids.discard(uid)
        self._update_active_profile(replace(cur, items=new_items))
        self._rebuild_queue_rows()
        self._save_and_notify()
        return True

    def duplicate_item(self, uid: str) -> str | None:
        if self._running:
            return None
        cur = self.active_profile()
        if len(cur.items) >= MAX_ITEMS_PER_PROFILE:
            return None
        items = list(cur.items)
        idx = next((i for i, it in enumerate(items) if it.uid == uid), -1)
        if idx < 0:
            return None
        src = items[idx]
        new_uid = new_item_uid()
        clone = PipelineItem(uid=new_uid, task_id=src.task_id, enabled=src.enabled, params=dict(src.params))
        items.insert(idx + 1, clone)
        self._update_active_profile(replace(cur, items=tuple(items)))
        self._rebuild_queue_rows()
        self._save_and_notify()
        return new_uid

    def move_item(self, from_idx: int, to_idx: int) -> bool:
        if self._running:
            return False
        cur = self.active_profile()
        items = list(cur.items)
        n = len(items)
        if not (0 <= from_idx < n):
            return False
        dest = max(0, min(n - 1, int(to_idx)))
        if dest == from_idx:
            return False
        moved = items.pop(from_idx)
        items.insert(dest, moved)
        self._update_active_profile(replace(cur, items=tuple(items)))
        self._rebuild_queue_rows()
        self._save_and_notify()
        return True

    def set_item_enabled(self, uid: str, enabled: bool) -> bool:
        cur = self.active_profile()
        changed = False
        new_items: list[PipelineItem] = []
        for it in cur.items:
            if it.uid == uid:
                if it.enabled != bool(enabled):
                    changed = True
                new_items.append(replace(it, enabled=bool(enabled)))
            else:
                new_items.append(it)
        if not changed:
            return False
        self._update_active_profile(replace(cur, items=tuple(new_items)))
        row = self._row_by_uid.get(uid)
        if row is not None and row.isChecked() != bool(enabled):
            row.chk_enabled.blockSignals(True)
            row.chk_enabled.setChecked(bool(enabled))
            row.chk_enabled.blockSignals(False)
            row._apply_visual_tone()
        self._save_and_notify()
        return True

    def set_item_params(self, uid: str, params: dict[str, Any]) -> bool:
        cur = self.active_profile()
        found = False
        new_items: list[PipelineItem] = []
        target_item: PipelineItem | None = None
        for it in cur.items:
            if it.uid == uid:
                found = True
                norm = normalize_item_params(it.task_id, params)
                target_item = replace(it, params=norm)
                new_items.append(target_item)
            else:
                new_items.append(it)
        if not found or target_item is None:
            return False
        self._update_active_profile(replace(cur, items=tuple(new_items)))
        row = self._row_by_uid.get(uid)
        if row is not None:
            row.set_summary(self._make_summary(target_item))
        self._save_and_notify()
        return True

    def set_item_condition(self, uid: str, raw_cond: dict[str, Any]) -> bool:
        if self._running:
            return False
        cur = self.active_profile()
        new_items: list[PipelineItem] = []
        changed = False
        for it in cur.items:
            if it.uid == uid:
                norm_c = normalize_run_condition(raw_cond, task_id=it.task_id)
                new_items.append(replace(it, run_condition=norm_c))
                changed = True
            else:
                new_items.append(it)
        if not changed:
            return False
        self._update_active_profile(replace(cur, items=tuple(new_items)))
        self._save_and_notify()
        return True

    def export_active_profile_to_clipboard(self, *, show_dialog: bool = True) -> str:
        """导出当前方案的脱敏分享 JSON 到剪贴板并返回分享字符串。"""
        prof = self.active_profile()
        share_text = export_pipeline_profile_share(prof)
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(share_text)
        if show_dialog:
            show_info(
                self,
                "方案已脱敏导出",
                f"方案「{prof.name}」（共 {len(prof.items)} 项任务）的脱敏分享 JSON 已复制到剪贴板。\n"
                "可直接发给其他玩家在「任务编排 → 导入方案」中一键抄作业。",
            )
        return share_text

    def import_profile_from_text(self, raw_text: str) -> PipelineProfile:
        """校验并导入分享 JSON 为新方案（同名自动加后缀，绝不覆写已有方案）。"""
        if len(self._store.profiles) >= MAX_PROFILES:
            raise ValueError(f"方案数量已达上限（最多 {MAX_PROFILES} 套），请先删除不需要的方案后再导入。")
        prof = import_pipeline_profile_share(raw_text, existing_names=self.profile_names())
        self._store = PipelineStore(active_profile_id=prof.id, profiles=(*self._store.profiles, prof))
        self._expanded_uids.clear()
        self._rebuild_profile_tabs()
        self._rebuild_queue_rows()
        self._save_and_notify()
        return prof

    def _prompt_import_profile(self) -> None:
        if self._running:
            return
        cb = QGuiApplication.clipboard()
        clip_txt = (cb.text() or "").strip() if cb is not None else ""
        default_txt = clip_txt if ("SilverRoutine.PipelineShare" in clip_txt or '"items"' in clip_txt) else ""
        raw_text, ok = PromptTextDialog.get_text(
            self,
            "导入分享方案（抄作业）",
            "粘贴好友分享的方案 JSON 文本（将执行严格 Schema 校验并先预览任务清单，绝不覆盖同名已有方案）：",
            default_text=default_txt,
            ok_text="校验并预览",
            placeholder='{"format":"SilverRoutine.PipelineShare",...}',
        )
        if not ok or not raw_text:
            return
        try:
            preview_prof = import_pipeline_profile_share(raw_text, existing_names=self.profile_names())
        except ValueError as exc:
            show_warning(self, "方案校验未通过", str(exc))
            return
        item_lines = []
        for idx, it in enumerate(preview_prof.items[:12], 1):
            sp = get_pipeline_task(it.task_id)
            badge = format_run_condition_badge(it.run_condition, task_id=it.task_id)
            badge_s = f" [{badge}]" if badge else ""
            state_s = "" if it.enabled else "（默认跳过）"
            item_lines.append(f"  {idx:02d}. {sp.name}{badge_s}{state_s}")
        if len(preview_prof.items) > 12:
            item_lines.append(f"  … 共 {len(preview_prof.items)} 项")
        if not show_confirm(
            self,
            "确认导入任务方案",
            f"即将导入方案「{preview_prof.name}」（共 {len(preview_prof.items)} 项任务）：\n"
            + "\n".join(item_lines)
            + "\n\n确认导入并切换为此方案？",
            ok_text="确认导入",
            cancel_text="取 消",
            tone="info",
        ):
            return
        try:
            imported = self.import_profile_from_text(raw_text)
        except ValueError as exc:
            show_warning(self, "导入失败", str(exc))
            return
        show_info(self, "导入成功", f"已成功导入方案「{imported.name}」（{len(imported.items)} 项任务）。")

    def select_all(self, checked: bool) -> None:
        if self._running:
            return
        cur = self.active_profile()
        new_items = tuple(replace(it, enabled=bool(checked)) for it in cur.items)
        self._update_active_profile(replace(cur, items=new_items))
        self._rebuild_queue_rows()
        self._save_and_notify()

    # ---------- 运行态与视觉刷新 ----------
    def set_running(self, running: bool) -> None:
        self._running = bool(running)
        for btn in self._profile_btns.values():
            btn.setEnabled(not running)
        for btn in (
            self.btn_new_profile,
            self.btn_dup_profile,
            self.btn_rename_profile,
            self.btn_export_profile,
            self.btn_import_profile,
            self.btn_select_all,
            self.btn_select_none,
            self.btn_reset_default,
        ):
            btn.setEnabled(not running)
        self.btn_del_profile.setEnabled(not running and len(self._store.profiles) > 1)
        for chip in self._catalog_btns.values():
            chip.setEnabled(not running)
        for row in self._rows:
            row.set_interactive_enabled(not running)

    def reset_all_states(self) -> None:
        for row in self._rows:
            row.set_state("idle")

    def set_item_state(self, uid_or_task_id: str, state: str, note: str = "") -> None:
        row = self._row_by_uid.get(uid_or_task_id)
        if row is not None:
            row.set_state(state, note)
            return
        for r in self._rows:
            if r.task_id == uid_or_task_id:
                r.set_state(state, note)

    def refresh_summaries(self) -> None:
        for it in self.current_items():
            row = self._row_by_uid.get(it.uid)
            if row is not None:
                row.set_summary(self._make_summary(it))

    def refresh_stamina_targets(self) -> None:
        for row in self._rows:
            row.refresh_stamina_choices()
        self.refresh_summaries()

    # ---------- 内部 UI 构建与事件 ----------
    def _make_summary(self, item: PipelineItem) -> str:
        target, queue, sched_on = self._summary_provider()
        return format_item_summary(
            item,
            global_stamina_target=target,
            global_stamina_queue=queue,
            global_schedule_enabled=sched_on,
        )

    def _rebuild_profile_tabs(self) -> None:
        while self._profile_tabs_lay.count():
            item = self._profile_tabs_lay.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._profile_btns.clear()
        active_id = self.active_profile().id
        cols = 5
        for idx, prof in enumerate(self._store.profiles):
            is_active = prof.id == active_id
            btn = QPushButton(prof.name)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(28)
            btn.setFont(font("sans", 8.8, bold=is_active))
            if is_active:
                active_bg = T.ROYAL if T.is_light_theme() else "rgba(201, 169, 97, 52)"
                btn.setStyleSheet(
                    f"QPushButton {{ background: {active_bg}; color: {T.GOLD_HI};"
                    f" border: 1px solid {T.GOLD}; border-radius: 5px; padding: 0 12px; }}"
                )
            elif T.is_light_theme():
                btn.setStyleSheet(
                    f"QPushButton {{ background: #FFFFFF; color: {T.SILVER};"
                    f" border: 1px solid {T.SILVER_LO}; border-radius: 5px; padding: 0 11px; }}"
                    f"QPushButton:hover {{ color: {T.IVORY}; border-color: {T.GOLD}; background: {T.ROYAL}; }}"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ background: rgba(14, 21, 42, 145); color: {T.SILVER};"
                    f" border: 1px solid rgba(154, 169, 194, 65); border-radius: 5px; padding: 0 11px; }}"
                    f"QPushButton:hover {{ color: {T.IVORY}; border-color: {T.GOLD_LO}; background: rgba(28, 42, 74, 185); }}"
                )
            btn.clicked.connect(lambda _c=False, pid=prof.id: self.select_profile(pid))
            self._profile_tabs_lay.addWidget(btn, idx // cols, idx % cols)
            self._profile_btns[prof.id] = btn
        self._profile_tabs_lay.setColumnStretch(cols, 1)
        self.btn_del_profile.setEnabled(not self._running and len(self._store.profiles) > 1)

    def _rebuild_queue_rows(self) -> None:
        while self.queue_container.vbox.count():
            item = self.queue_container.vbox.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._rows.clear()
        self._row_by_uid.clear()

        items = self.current_items()
        n = len(items)
        for idx, item in enumerate(items):
            row = PipelineItemRow(
                idx + 1,
                item,
                self._make_summary(item),
                expanded=(item.uid in self._expanded_uids),
            )
            row.set_index(idx + 1, can_up=(idx > 0), can_down=(idx < n - 1))
            row.toggled.connect(self.set_item_enabled)
            row.params_changed.connect(self.set_item_params)
            row.condition_changed.connect(self.set_item_condition)
            row.move_requested.connect(self._on_row_move_requested)
            row.duplicate_requested.connect(self.duplicate_item)
            row.delete_requested.connect(self.remove_item)
            if row.btn_expand is not None:
                row.btn_expand.clicked.connect(lambda _c=False, r=row: self._sync_expanded_uid(r))
            if self._running:
                row.set_interactive_enabled(False)
            self.queue_container.vbox.addWidget(row)
            self._rows.append(row)
            self._row_by_uid[item.uid] = row

        self.queue_container.set_rows_ref(self._rows)
        self.lbl_empty_queue.setVisible(n == 0)
        self._update_counts_and_catalog()
        self._sync_expand_all_button()

    def _sync_expanded_uid(self, row: PipelineItemRow) -> None:
        if row._expanded:
            self._expanded_uids.add(row.uid)
        else:
            self._expanded_uids.discard(row.uid)
        self._sync_expand_all_button()

    def _sync_expand_all_button(self) -> None:
        configurable = [r for r in self._rows if r.param_panel is not None]
        if not configurable:
            self.btn_expand_all.setText("全部展开")
            self.btn_expand_all.setEnabled(False)
            return
        self.btn_expand_all.setEnabled(not self._running)
        all_open = all(r._expanded for r in configurable)
        self.btn_expand_all.setText("全部收起" if all_open else "全部展开")

    def _on_row_move_requested(self, uid: str, delta: int) -> None:
        idx = next((i for i, it in enumerate(self.current_items()) if it.uid == uid), -1)
        if idx >= 0:
            self.move_item(idx, idx + delta)

    def _on_item_dropped(self, uid: str, drop_idx: int) -> None:
        items = self.current_items()
        from_idx = next((i for i, it in enumerate(items) if it.uid == uid), -1)
        if from_idx < 0:
            return
        target = drop_idx - 1 if drop_idx > from_idx else drop_idx
        self.move_item(from_idx, target)

    def _update_counts_and_catalog(self) -> None:
        items = self.current_items()
        enabled_n = sum(1 for it in items if it.enabled)
        self.lbl_queue_count.setText(f"已选 {enabled_n} / {len(items)} 项")

        counts: dict[str, int] = {}
        for it in items:
            counts[it.task_id] = counts.get(it.task_id, 0) + 1
        for tid, chip in self._catalog_btns.items():
            chip.set_count(counts.get(tid, 0))

    def _toggle_expand_all(self) -> None:
        configurable = [r for r in self._rows if r.param_panel is not None]
        if not configurable:
            return
        any_collapsed = any(not r._expanded for r in configurable)
        for r in configurable:
            r.set_expanded(any_collapsed)
            self._sync_expanded_uid(r)
        self.btn_expand_all.setText("全部收起" if any_collapsed else "全部展开")

    def _toggle_catalog_body(self) -> None:
        vis = not self._catalog_body.isVisible()
        self._catalog_body.setVisible(vis)
        self.btn_toggle_catalog.setText("收起 ∨" if vis else "展开 ›")

    def _filter_catalog(self, text: str) -> None:
        kw = str(text or "").strip().lower()
        for sec, chips in self._cat_sections:
            any_vis = False
            for chip in chips:
                spec = get_pipeline_task(chip.task_id)
                hay = f"{spec.name} {spec.description} {spec.id}".lower()
                ok = (not kw) or (kw in hay)
                chip.setVisible(ok)
                if ok:
                    any_vis = True
            sec.setVisible(any_vis)

    # ---------- 弹窗交互 ----------
    def _prompt_new_profile(self) -> None:
        if self._running:
            return
        if len(self._store.profiles) >= MAX_PROFILES:
            show_info(self, "方案数量已达上限", f"最多支持保存 {MAX_PROFILES} 套任务方案。")
            return
        default_name = f"自定义方案 {len(self._store.profiles) + 1}"
        name, ok = PromptTextDialog.get_text(
            self,
            "新建任务方案",
            "为新方案命名（创建后可自由增删、排序小任务）",
            default_text=default_name,
            ok_text="创建方案",
            placeholder="例如：周末刷旅馆+周本",
        )
        if ok and name:
            self.create_profile(name, items=())

    def _prompt_duplicate_profile(self) -> None:
        if self._running:
            return
        cur = self.active_profile()
        name, ok = PromptTextDialog.get_text(
            self,
            "另存为新方案",
            f"将「{cur.name}」的当前任务队列另存为一套新方案：",
            default_text=f"{cur.name} 副本",
            ok_text="另存为方案",
        )
        if ok and name:
            self.duplicate_active_profile(name)

    def _confirm_reset_active_profile(self) -> None:
        if self._running:
            return
        cur = self.active_profile()
        is_builtin = cur.id in {p.id for p in build_default_profiles()}
        target_desc = f"「{cur.name}」的内置默认队列" if is_builtin else "标准日常默认 4 项队列"
        if show_confirm(
            self,
            "恢复默认任务序列",
            f"确定将当前方案「{cur.name}」恢复为{target_desc}吗？\n当前对该方案的排序与单条独立参数将被重置。",
            ok_text="确认恢复",
            cancel_text="取 消",
            tone="warning",
            default_cancel=True,
        ):
            self.reset_active_profile_to_default()

    def _prompt_rename_profile(self) -> None:
        if self._running:
            return
        cur = self.active_profile()
        name, ok = PromptTextDialog.get_text(
            self,
            "重命名方案",
            "输入新的方案名称：",
            default_text=cur.name,
            ok_text="保存名称",
        )
        if ok and name:
            self.rename_active_profile(name)

    def refresh_theme(self) -> None:
        self._rebuild_profile_tabs()
        for btn in getattr(self, "_catalog_btns", {}).values():
            btn.refresh_theme()
        for row in getattr(self, "_rows", ()):
            row.refresh_theme()
        self.update()

    def _confirm_delete_profile(self) -> None:
        if self._running or len(self._store.profiles) <= 1:
            return
        cur = self.active_profile()
        if show_confirm(
            self,
            "删除任务方案",
            f"确定删除方案「{cur.name}」吗？（不会影响已保存的玩法设置与历史卷宗）",
            ok_text="确认删除",
            cancel_text="取 消",
            tone="danger",
            default_cancel=True,
        ):
            self.delete_active_profile()


__all__ = [
    "PipelineItemRow",
    "PipelinePanel",
]
