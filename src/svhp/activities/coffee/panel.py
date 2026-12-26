"""咖啡工坊专属暗金侦探风配置与执行面板。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from svhp.activities.base import ActivityHost
from svhp.gui import theme as T
from svhp.gui.theme import font
from svhp.gui.widgets import GoldButton, OrnateCard

from .config import CoffeeConfig, load_coffee_config, save_coffee_config
from .runner import run_coffee


def _make_label(text: str, size: float = 9.2, color: str = T.IVORY, *, bold: bool = False, kind: str = "sans") -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color:{color}; background: transparent;")
    return lbl


class CoffeePanel(QWidget):
    """咖啡工坊插槽面板：配置持久化至 ``host.prefs_path("coffee")``。"""

    def __init__(self, host: ActivityHost, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._host = host
        self._prefs_path = host.prefs_path("coffee")
        self._running_self = False
        self._busy_external = host.is_busy()

        cfg = load_coffee_config(self._prefs_path)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 4, 6, 6)
        lay.setSpacing(12)

        card = OrnateCard(variant="gold")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(24, 18, 24, 18)
        cl.setSpacing(14)

        title_row = QHBoxLayout()
        title_row.addWidget(_make_label("咖啡工坊 · 自动刷星与连刷", 12.0, T.GOLD_HI, bold=True, kind="serif"))
        title_row.addStretch(1)
        title_row.addWidget(_make_label("⚙ 自动营业 · 货架自校准", 8.8, T.GOLD, bold=True))
        cl.addLayout(title_row)

        desc = _make_label(
            "采用右侧货架自校准图标匹配引擎，自动过滤未解锁锁头槽位，支持新解锁配料零维护识别。"
            "安全承诺：全程支持 F8 秒停，绝不点击「空闲行程」旁 + 号买票。",
            9.0,
            T.MIST,
        )
        desc.setWordWrap(True)
        cl.addWidget(desc)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(11)

        self.cmb_start_mode = QComboBox()
        self.cmb_start_mode.setMaximumWidth(310)
        self.cmb_start_mode.addItem("仅关内 / 选关页直接接管", "in_game")
        self.cmb_start_mode.addItem("从大世界自动导航（已在关内直接接管）", "navigate")
        idx_mode = self.cmb_start_mode.findData(cfg.start_mode)
        self.cmb_start_mode.setCurrentIndex(max(0, idx_mode))
        form.addRow(_make_label("起步方式", 9.2), self.cmb_start_mode)

        self.cmb_tab = QComboBox()
        self.cmb_tab.setMaximumWidth(280)
        self.cmb_tab.addItem("日常营业", "日常营业")
        self.cmb_tab.addItem("峰值营业", "峰值营业")
        idx_tab = self.cmb_tab.findData(cfg.tab)
        self.cmb_tab.setCurrentIndex(max(0, idx_tab))
        form.addRow(_make_label("营业模式", 9.2), self.cmb_tab)

        self.chk_auto_advance = QCheckBox("日常营业打完自动推进下一新关卡（解锁全日常后可挑战峰值营业）")
        self._saved_daily_auto_advance = bool(cfg.auto_advance_stage)
        self.chk_auto_advance.setChecked(self._saved_daily_auto_advance if cfg.tab == "日常营业" else False)
        form.addRow(_make_label("推关策略", 9.2), self.chk_auto_advance)

        self.chk_claim = QCheckBox("结算时消耗「空闲行程」领取奖励（余量不足自动跳过）")
        self.chk_claim.setChecked(cfg.claim_reward)
        form.addRow(_make_label("领奖策略", 9.2), self.chk_claim)

        self.spn_rounds = QSpinBox()
        self.spn_rounds.setMaximumWidth(140)
        self.spn_rounds.setRange(1, 50)
        self.spn_rounds.setValue(cfg.max_rounds)
        self.spn_rounds.setSuffix(" 轮")
        form.addRow(_make_label("连刷轮数", 9.2), self.spn_rounds)

        cl.addLayout(form)

        self.lbl_status = _make_label("状态：就绪 · 全程支持 F8 急停与异常诊断快照。", 9.0, T.MIST)
        self.lbl_status.setWordWrap(True)
        cl.addWidget(self.lbl_status)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        self.btn_stop = GoldButton("停 止")
        self.btn_stop.setMinimumWidth(110)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_start = GoldButton("出发执行", primary=True)
        self.btn_start.setMinimumWidth(140)
        self.btn_start.clicked.connect(self._on_start)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_stop)
        btn_row.addWidget(self.btn_start)
        cl.addLayout(btn_row)

        lay.addWidget(card)
        lay.addStretch(1)

        scroll.setWidget(body)
        outer.addWidget(scroll)

        # 配置变更自动持久化
        self.cmb_start_mode.currentIndexChanged.connect(lambda _i: self.save_config())
        self.cmb_tab.currentIndexChanged.connect(self._on_tab_changed)
        self.chk_auto_advance.toggled.connect(self._on_auto_advance_toggled)
        self.chk_claim.toggled.connect(lambda _c: self.save_config())
        self.spn_rounds.valueChanged.connect(lambda _v: self.save_config())

        self._sync_tab_controls()
        self._sync_buttons()

    def _on_auto_advance_toggled(self, checked: bool) -> None:
        if str(self.cmb_tab.currentData() or "日常营业") == "日常营业":
            self._saved_daily_auto_advance = bool(checked)
        self.save_config()

    def _sync_tab_controls(self) -> None:
        is_daily = str(self.cmb_tab.currentData() or "日常营业") == "日常营业"
        self.chk_auto_advance.blockSignals(True)
        try:
            if not is_daily:
                # 切换至峰值营业时自动取消勾选并禁用，避免界面残留已勾选假象
                self.chk_auto_advance.setChecked(False)
                self.chk_auto_advance.setEnabled(False)
            else:
                self.chk_auto_advance.setEnabled(True)
                self.chk_auto_advance.setChecked(self._saved_daily_auto_advance)
        finally:
            self.chk_auto_advance.blockSignals(False)

    def _on_tab_changed(self, _index: int) -> None:
        self._sync_tab_controls()
        self.save_config()

    def current_config(self) -> CoffeeConfig:
        tab = str(self.cmb_tab.currentData() or "日常营业")
        return CoffeeConfig(
            start_mode=str(self.cmb_start_mode.currentData() or "navigate"),
            tab=tab,
            stage_name="",
            auto_advance_stage=bool(self.chk_auto_advance.isChecked()) if tab == "日常营业" else False,
            claim_reward=bool(self.chk_claim.isChecked()),
            max_rounds=int(self.spn_rounds.value()),
        )

    def save_config(self) -> CoffeeConfig:
        cfg = self.current_config()
        save_coffee_config(self._prefs_path, cfg)
        return cfg

    def set_busy(self, busy: bool) -> None:
        self._busy_external = bool(busy)
        if not busy:
            self._running_self = False
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        can_start = not self._running_self and not self._busy_external
        self.btn_start.setEnabled(can_start)
        self.btn_stop.setEnabled(self._running_self)
        if self._running_self:
            self.lbl_status.setStyleSheet(f"color:{T.GOLD_HI}; background: transparent;")
            self.lbl_status.setText("状态：正在自动营业中，可随时按 F8 或点击「停止」中止。")
        elif self._busy_external:
            self.lbl_status.setStyleSheet(f"color:{T.MIST}; background: transparent;")
            self.lbl_status.setText("状态：日常或其他自动玩法正在占用实机操控，请等待结束后再出发。")
        else:
            self.lbl_status.setStyleSheet(f"color:{T.MIST}; background: transparent;")
            self.lbl_status.setText("状态：就绪 · 全程支持 F8 急停与异常诊断快照。")

    def _on_start(self) -> None:
        cfg = self.save_config()
        self._running_self = True
        self._sync_buttons()
        started = self._host.run_auto_activity(
            "coffee",
            "咖啡工坊",
            lambda ctx: run_coffee(ctx, cfg),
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

    def shutdown(self) -> None:
        """面板销毁前自动保存配置。"""
        self.save_config()


def create_coffee_panel(host: ActivityHost) -> QWidget:
    return CoffeePanel(host)
