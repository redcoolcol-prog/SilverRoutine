"""希尔伯特旅馆专属暗金侦探风配置与执行面板。"""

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

from .config import (
    CARD_STRATEGY_OPTIONS,
    COMBAT_PRESET_OPTIONS,
    DIFFICULTY_OPTIONS,
    DOOR_PRESET_OPTIONS,
    INCENTIVE_MODE_OPTIONS,
    PLAY_MODE_OPTIONS,
    VALID_TIERS,
    HilbertConfig,
    load_hilbert_config,
    save_hilbert_config,
)
from .profiles import list_build_profile_options, load_build_profiles
from .runner import run_hilbert


def _make_label(text: str, size: float = 9.2, color: str | None = None, *, bold: bool = False, kind: str = "sans") -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color:{color or T.IVORY}; background: transparent;")
    return lbl


class HilbertPanel(QWidget):
    """希尔伯特旅馆插槽面板：配置持久化至 ``host.prefs_path("hilbert")``。"""

    def __init__(self, host: ActivityHost, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._host = host
        self._prefs_path = host.prefs_path("hilbert")
        self._running_self = False
        self._busy_external = host.is_busy()

        cfg = load_hilbert_config(self._prefs_path)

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
        title_row.addWidget(_make_label("希尔伯特旅馆 · 自动爬塔与速刷", 12.0, T.GOLD_HI, bold=True, kind="serif"))
        title_row.addStretch(1)
        title_row.addWidget(_make_label("⚙ 肉鸽爬塔 · 红点自动领奖", 8.8, T.GOLD, bold=True))
        cl.addLayout(title_row)

        desc = _make_label(
            "支持大世界待办直达传送或旅馆内直接接管，自动应对首次教程弹窗、推荐搭档配队、四类战斗、"
            "三选一/催化剂重塑、随机事件、补给回血与购物、远近距寻门及收尾红点领奖。"
            "安全承诺：全程支持 F8 秒停，硬拦截一切买精力/消费弹窗，默认不碰「会员特权」。",
            9.0,
            T.MIST,
        )
        desc.setWordWrap(True)
        cl.addWidget(desc)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)

        self.cmb_start_mode = QComboBox()
        self.cmb_start_mode.setMaximumWidth(360)
        self.cmb_start_mode.addItem("从大世界待办直达传送（已在旅馆内直接接管）", "navigate")
        self.cmb_start_mode.addItem("仅旅馆大厅 / 局内直接接管", "in_game")
        self.cmb_start_mode.setCurrentIndex(max(0, self.cmb_start_mode.findData(cfg.start_mode)))
        form.addRow(_make_label("起步方式", 9.2), self.cmb_start_mode)

        self.cmb_play_mode = QComboBox()
        self.cmb_play_mode.setMaximumWidth(380)
        for key, label in PLAY_MODE_OPTIONS:
            self.cmb_play_mode.addItem(label, key)
        self.cmb_play_mode.setCurrentIndex(max(0, self.cmb_play_mode.findData(cfg.play_mode)))
        form.addRow(_make_label("运行模式", 9.2), self.cmb_play_mode)

        self.cmb_tier = QComboBox()
        self.cmb_tier.setMaximumWidth(260)
        for tier in VALID_TIERS:
            self.cmb_tier.addItem(tier, tier)
        self.cmb_tier.setCurrentIndex(max(0, self.cmb_tier.findData(cfg.tier_name)))
        form.addRow(_make_label("目标层级", 9.2), self.cmb_tier)

        self.cmb_difficulty = QComboBox()
        self.cmb_difficulty.setMaximumWidth(320)
        for val, label in DIFFICULTY_OPTIONS:
            self.cmb_difficulty.addItem(label, val)
        self.cmb_difficulty.setCurrentIndex(max(0, self.cmb_difficulty.findData(cfg.difficulty)))
        form.addRow(_make_label("难度选择", 9.2), self.cmb_difficulty)

        self.spn_rounds = QSpinBox()
        self.spn_rounds.setMaximumWidth(140)
        self.spn_rounds.setRange(1, 50)
        self.spn_rounds.setValue(cfg.max_rounds)
        self.spn_rounds.setSuffix(" 轮")
        form.addRow(_make_label("连刷轮数", 9.2), self.spn_rounds)

        self.cmb_door_preset = QComboBox()
        self.cmb_door_preset.setMaximumWidth(460)
        for key, label in DOOR_PRESET_OPTIONS:
            self.cmb_door_preset.addItem(label, key)
        self.cmb_door_preset.setCurrentIndex(max(0, self.cmb_door_preset.findData(cfg.door_preset)))
        form.addRow(_make_label("选门优先级", 9.2), self.cmb_door_preset)

        self.cmb_card_strategy = QComboBox()
        self.cmb_card_strategy.setMaximumWidth(480)
        for key, label in CARD_STRATEGY_OPTIONS:
            self.cmb_card_strategy.addItem(label, key)
        self.cmb_card_strategy.setCurrentIndex(max(0, self.cmb_card_strategy.findData(cfg.card_strategy)))
        form.addRow(_make_label("选卡策略", 9.2), self.cmb_card_strategy)

        self.cmb_incentive = QComboBox()
        self.cmb_incentive.setMaximumWidth(420)
        for key, label in INCENTIVE_MODE_OPTIONS:
            self.cmb_incentive.addItem(label, key)
        self.cmb_incentive.setCurrentIndex(max(0, self.cmb_incentive.findData(cfg.incentive_mode)))
        form.addRow(_make_label("住宿激励", 9.2), self.cmb_incentive)

        self.chk_supply_heal = QCheckBox("补给商店默认按 F 免费恢复全队生命值")
        self.chk_supply_heal.setChecked(cfg.supply_heal)
        form.addRow(_make_label("补给回血", 9.2), self.chk_supply_heal)

        self.chk_supply_buy = QCheckBox("补给商店按角色构筑智能选购（检视效果避开陷阱与低收益，支持外部 JSON 扩展）")
        self.chk_supply_buy.setChecked(cfg.supply_buy)
        form.addRow(_make_label("补给购物", 9.2), self.chk_supply_buy)

        self.chk_auto_claim = QCheckBox("跑完自动回大厅领取「每周报酬」与「积分兑换」红点奖励（不碰会员特权）")
        self.chk_auto_claim.setChecked(cfg.auto_claim_rewards)
        form.addRow(_make_label("收尾领奖", 9.2), self.chk_auto_claim)

        self.chk_auto_defend = QCheckBox("战斗中自动响应子弹时间（红光 Shift 闪避 / 黄光右键化解）")
        self.chk_auto_defend.setChecked(cfg.auto_defend)
        form.addRow(_make_label("战斗应对", 9.2), self.chk_auto_defend)

        self.cmb_combat_preset = QComboBox()
        self.cmb_combat_preset.setMaximumWidth(500)
        for key, label in COMBAT_PRESET_OPTIONS:
            self.cmb_combat_preset.addItem(label, key)
        self.cmb_combat_preset.setCurrentIndex(max(0, self.cmb_combat_preset.findData(cfg.combat_preset)))
        form.addRow(_make_label("主控预设", 9.2), self.cmb_combat_preset)

        self.cmb_build_profile = QComboBox()
        self.cmb_build_profile.setMaximumWidth(500)
        loaded_profiles = load_build_profiles([self._prefs_path.parent / "hilbert_profiles.json", self._prefs_path.parent / "hilbert_profiles.d"])
        for key, label in list_build_profile_options(loaded_profiles):
            self.cmb_build_profile.addItem(label, key)
        bp_idx = self.cmb_build_profile.findData(cfg.build_profile)
        self.cmb_build_profile.setCurrentIndex(bp_idx if bp_idx >= 0 else 0)
        form.addRow(_make_label("构筑策略", 9.2), self.cmb_build_profile)

        self.chk_ensure_simplified = QCheckBox("大世界/菜单起步时自动核验开启游戏内「简化战斗」设置（每轮最多检一次）")
        self.chk_ensure_simplified.setChecked(cfg.ensure_simplified_combat)
        form.addRow(_make_label("简化护航", 9.2), self.chk_ensure_simplified)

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
        for combo in (
            self.cmb_start_mode,
            self.cmb_play_mode,
            self.cmb_tier,
            self.cmb_difficulty,
            self.cmb_door_preset,
            self.cmb_card_strategy,
            self.cmb_incentive,
            self.cmb_combat_preset,
            self.cmb_build_profile,
        ):
            combo.currentIndexChanged.connect(lambda _i: self.save_config())
        self.spn_rounds.valueChanged.connect(lambda _v: self.save_config())
        for chk in (
            self.chk_supply_heal,
            self.chk_supply_buy,
            self.chk_auto_claim,
            self.chk_auto_defend,
            self.chk_ensure_simplified,
        ):
            chk.toggled.connect(lambda _c: self.save_config())

        self._sync_buttons()

    def current_config(self) -> HilbertConfig:
        return HilbertConfig(
            start_mode=str(self.cmb_start_mode.currentData() or "navigate"),
            play_mode=str(self.cmb_play_mode.currentData() or "full_run"),
            tier_name=str(self.cmb_tier.currentData() or "辉煌岁月层级"),
            difficulty=int(self.cmb_difficulty.currentData() or 0),
            max_rounds=int(self.spn_rounds.value()),
            door_preset=str(self.cmb_door_preset.currentData() or "combat_steady"),
            card_strategy=str(self.cmb_card_strategy.currentData() or "smart"),
            supply_heal=bool(self.chk_supply_heal.isChecked()),
            supply_buy=bool(self.chk_supply_buy.isChecked()),
            incentive_mode=str(self.cmb_incentive.currentData() or "skip"),
            auto_claim_rewards=bool(self.chk_auto_claim.isChecked()),
            auto_defend=bool(self.chk_auto_defend.isChecked()),
            ensure_simplified_combat=bool(self.chk_ensure_simplified.isChecked()),
            combat_preset=str(self.cmb_combat_preset.currentData() or "general"),
            build_profile=str(self.cmb_build_profile.currentData() or "auto"),
        )

    def save_config(self) -> HilbertConfig:
        cfg = self.current_config()
        save_hilbert_config(self._prefs_path, cfg)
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
            self.lbl_status.setText("状态：正在希尔伯特旅馆自动运行中，可随时按 F8 或点击「停止」中止。")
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
            "hilbert",
            "希尔伯特旅馆",
            lambda ctx: run_hilbert(ctx, cfg),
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


def create_hilbert_panel(host: ActivityHost) -> QWidget:
    return HilbertPanel(host)
