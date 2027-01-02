"""「红藤秘弈」暗金侦探风插槽面板：纯只读算牌浮窗开关 + 全自动竞秘启停与配置持久化。"""

from __future__ import annotations

from dataclasses import replace
import logging
import threading

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from svhp.activities.base import ActivityHost
from svhp.activities.redvine.ai_advisor import (
    AI_PROVIDER_PRESETS,
    fetch_available_models,
    run_shop_self_test,
)
from svhp.activities.redvine.memory import MAX_MEMORY_RECORDS, RunMemoryStore
from svhp.activities.redvine.runner import (
    AdvisorSnapshot,
    RedvineAdvisorSession,
    RedvineConfig,
    _create_overlay_widget,
    load_redvine_config,
    run_redvine,
    save_redvine_config,
)
from svhp.activities.redvine.vision import (
    CHARACTER_COUNT,
    DIFFICULTY_ROMAN,
    max_difficulty_for_character,
)
from svhp.gui import theme as T
from svhp.gui.theme import font
from svhp.gui.widgets import Backdrop, GoldButton, OrnateCard, TitleBar

log = logging.getLogger("svhp")


def _label(text: str, size: float = 9.2, color: str | None = None, *, bold: bool = False, kind: str = "sans") -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color: {color or T.IVORY}; background: transparent;")
    return lbl


class _RedvineMemoryDialog(QDialog):
    """「红藤秘弈」战局记忆查看与清空弹窗（复用暗金侦探风视觉规范）。"""

    def __init__(self, store: RunMemoryStore, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._store = store
        self.cleared = False
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle("红藤秘弈 · 战局记忆")
        self.setFixedSize(680, 520)
        self.setStyleSheet(T.stylesheet())

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)

        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("REDVINE  ·  战局记忆")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.accept)
        outer.addWidget(title_bar)

        body = QVBoxLayout()
        body.setContentsMargins(20, 14, 20, 16)
        body.setSpacing(10)

        self.lbl_summary = _label("", 9.4, T.GOLD_HI, bold=True)
        self.lbl_summary.setWordWrap(True)
        body.addWidget(self.lbl_summary)

        hint = _label(
            f"自动保存最近 {MAX_MEMORY_RECORDS} 局胜负与阵容摘要；AI 每次商店规划时检索最多 3 局相似对局作为经验参考，不会训练模型本身。",
            8.6,
            T.MIST,
        )
        hint.setWordWrap(True)
        body.addWidget(hint)

        self.txt_records = QPlainTextEdit()
        self.txt_records.setReadOnly(True)
        self.txt_records.setFont(font("mono", 8.8))
        body.addWidget(self.txt_records, 1)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        self.btn_clear = GoldButton("清空全部记忆")
        self.btn_clear.clicked.connect(self._on_clear)
        self.btn_close = GoldButton("关闭", primary=True)
        self.btn_close.clicked.connect(self.accept)
        footer.addWidget(self.btn_clear)
        footer.addStretch(1)
        footer.addWidget(self.btn_close)
        body.addLayout(footer)

        outer.addLayout(body, 1)
        self._refresh()

    def _refresh(self) -> None:
        st = self._store.stats()
        records = list(reversed(self._store.load_records()))
        pct = int(round(st.win_rate * 100)) if st.total > 0 else 0
        self.lbl_summary.setText(
            f"累计记录：{st.total}/{MAX_MEMORY_RECORDS} 局  |  胜 {st.wins} / 负 {st.losses}（胜率 {pct}%）"
        )
        self.btn_clear.setEnabled(st.total > 0)
        if not records:
            self.txt_records.setPlainText("暂无战局记忆。完成红藤对局结算后将自动保存记录。")
            return
        lines: list[str] = []
        for idx, rec in enumerate(records, start=1):
            res = "【通关】" if rec.victory else f"【失败 R{rec.reached_round}/{rec.total_rounds}】"
            char_str = f"角色0{rec.character_index}" if rec.character_index > 0 else "通用角色"
            infs = "、".join(rec.informants[:5]) if rec.informants else "无"
            lines.append(
                f"{idx:>2}. [{rec.ts}] {char_str} 难度{rec.difficulty} {res} 流派:{rec.archetype or '常规'} | 单手峰值:{rec.max_single_hand}"
            )
            lines.append(f"    知情者: {infs}")
            if rec.takeaway:
                lines.append(f"    复盘: {rec.takeaway}")
        self.txt_records.setPlainText("\n".join(lines))

    def _on_clear(self) -> None:
        self._store.clear()
        self.cleared = True
        self._refresh()


class RedvinePanel(QWidget):
    """挂载在「城中玩法 -> 红藤秘弈」详情栈中的专属控制面板。"""

    _snapshot_sig = Signal(object, object)
    _status_sig = Signal(str)
    _ai_test_sig = Signal(bool, str)
    _ai_models_sig = Signal(bool, object, str)

    def __init__(self, host: ActivityHost, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._host = host
        self._prefs_path = host.prefs_path("redvine")
        self._cfg: RedvineConfig = load_redvine_config(self._prefs_path)
        self._memory_store = RunMemoryStore()
        self._advisor: RedvineAdvisorSession | None = None
        self._overlay = None
        self._overlay_hwnd: int = 0
        self._auto_running = False
        self._ai_testing = False
        self._ai_fetching_models = False
        self._closing = False
        self._busy_external = bool(host.is_busy())

        self._snapshot_sig.connect(self._apply_overlay_snapshot)
        self._status_sig.connect(self._on_advisor_status)
        self._ai_test_sig.connect(self._on_ai_test_done)
        self._ai_models_sig.connect(self._on_ai_models_fetched)

        self._build_ui()
        self._load_cfg_to_ui()
        self._sync_buttons()
        self._refresh_memory_button()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 4, 6, 6)
        root.setSpacing(12)

        # ---- 卡片一：双模式控制台 ----
        ctrl_card = OrnateCard(variant="gold")
        cl = QVBoxLayout(ctrl_card)
        cl.setContentsMargins(24, 18, 24, 18)
        cl.setSpacing(12)

        title_row = QHBoxLayout()
        title_row.addWidget(_label("红藤秘弈 · 侦探参谋台", 12.0, T.GOLD_HI, bold=True, kind="serif"))
        title_row.addStretch(1)
        badge = _label("✦ 纯只读算牌  |  全自动竞秘", 8.8, T.JADE, bold=True)
        title_row.addWidget(badge)
        cl.addLayout(title_row)

        desc = _label(
            "半自动参谋模式全程零输入、不抢焦点、支持左键自由拖动并自动贴合游戏窗口内部（切出游戏自动隐藏）；"
            "全自动模式接入统一调度与 F8 秒停，严禁点击右上角「+」号买票或充值。",
            9.0,
            T.MIST,
        )
        desc.setWordWrap(True)
        cl.addWidget(desc)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.btn_advisor = GoldButton("开启只读算牌浮窗")
        self.btn_advisor.setMinimumWidth(164)
        self.btn_advisor.clicked.connect(self._toggle_advisor)

        self.btn_reset_pos = GoldButton("重置浮窗位置")
        self.btn_reset_pos.setMinimumWidth(118)
        self.btn_reset_pos.clicked.connect(self._reset_overlay_pos)

        self.btn_auto_start = GoldButton("启动全自动竞秘", primary=True)
        self.btn_auto_start.setMinimumWidth(156)
        self.btn_auto_start.clicked.connect(self._on_start_auto)

        self.btn_auto_stop = GoldButton("停止自动")
        self.btn_auto_stop.setMinimumWidth(104)
        self.btn_auto_stop.clicked.connect(self._on_stop_auto)

        btn_row.addWidget(self.btn_advisor)
        btn_row.addWidget(self.btn_reset_pos)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_auto_stop)
        btn_row.addWidget(self.btn_auto_start)
        cl.addLayout(btn_row)

        self.lbl_advisor_status = _label("浮窗状态：未开启（点击左侧按钮随时启动）", 9.0, T.MIST)
        self.lbl_advisor_status.setWordWrap(True)
        cl.addWidget(self.lbl_advisor_status)

        self.lbl_auto_status = _label("自动状态：就绪 · 全程支持 F8 急停", 9.0, T.MIST)
        self.lbl_auto_status.setWordWrap(True)
        cl.addWidget(self.lbl_auto_status)
        root.addWidget(ctrl_card)

        # ---- 卡片二：策略与起步配置 ----
        cfg_card = OrnateCard(notch=False, alpha=170, variant="silver")
        gl = QGridLayout(cfg_card)
        gl.setContentsMargins(24, 18, 24, 18)
        gl.setHorizontalSpacing(18)
        gl.setVerticalSpacing(11)

        gl.addWidget(_label("策略与连刷设定", 11.5, T.GOLD_HI, bold=True, kind="serif"), 0, 0, 1, 4)

        gl.addWidget(_label("起步方式", 9.2, T.IVORY), 1, 0)
        self.cmb_entry = QComboBox()
        self.cmb_entry.addItem("大世界自动导航（已在局内直接接管）", "world")
        self.cmb_entry.addItem("仅牌桌 / 选关页直接接管", "table")
        self.cmb_entry.currentIndexChanged.connect(self._persist_cfg)
        gl.addWidget(self.cmb_entry, 1, 1)

        gl.addWidget(_label("目标角色", 9.2, T.IVORY), 1, 2)
        self.cmb_char = QComboBox()
        self.cmb_char.addItem("当前角色（不切换）", 0)
        for cid in range(1, CHARACTER_COUNT + 1):
            cap = max_difficulty_for_character(cid)
            self.cmb_char.addItem(f"角色 0{cid}（{cap} 关）", cid)
        self.cmb_char.currentIndexChanged.connect(self._on_character_changed)
        gl.addWidget(self.cmb_char, 1, 3)

        gl.addWidget(_label("目标难度", 9.2, T.IVORY), 2, 0)
        self.cmb_diff = QComboBox()
        self._populate_difficulty_options(max_difficulty_for_character(0), selected=1)
        self.cmb_diff.currentIndexChanged.connect(self._persist_cfg)
        gl.addWidget(self.cmb_diff, 2, 1)

        gl.addWidget(_label("循环局数", 9.2, T.IVORY), 2, 2)
        self.spn_loops = QSpinBox()
        self.spn_loops.setRange(1, 999)
        self.spn_loops.valueChanged.connect(self._persist_cfg)
        gl.addWidget(self.spn_loops, 2, 3)

        gl.addWidget(_label("推荐显示", 9.2, T.IVORY), 3, 0)
        self.cmb_advisor_display = QComboBox()
        self.cmb_advisor_display.addItem("牌序 + 花色点数（如 [1,2] ☾A ✦A）", "both")
        self.cmb_advisor_display.addItem("仅花色点数（如 ☾A ✦A ❦J）", "card")
        self.cmb_advisor_display.addItem("仅简洁点数（如 Q A J）", "rank")
        self.cmb_advisor_display.addItem("仅槽位牌序（如 [1,2,3]）", "slot")
        self.cmb_advisor_display.currentIndexChanged.connect(self._persist_cfg)
        gl.addWidget(self.cmb_advisor_display, 3, 1, 1, 3)

        self.chk_claim = QCheckBox("结算时消耗票券「领取奖励」（不足自动跳过）")
        self.chk_claim.toggled.connect(self._persist_cfg)
        gl.addWidget(self.chk_claim, 4, 0, 1, 4)

        self.chk_speed = QCheckBox("进入牌桌自动切换高倍速")
        self.chk_speed.toggled.connect(self._persist_cfg)
        gl.addWidget(self.chk_speed, 5, 0, 1, 4)

        self.chk_auto_advance = QCheckBox("自动闯关（通关后自动打下一难度 / 切换下一角色）")
        self.chk_auto_advance.toggled.connect(self._on_auto_advance_toggled)
        gl.addWidget(self.chk_auto_advance, 6, 0, 1, 4)

        self.chk_retry_on_fail = QCheckBox("闯关失败后继续重试当前关卡（需先开启自动闯关）")
        self.chk_retry_on_fail.toggled.connect(self._persist_cfg)
        gl.addWidget(self.chk_retry_on_fail, 7, 0, 1, 4)

        gl.setColumnStretch(1, 1)
        gl.setColumnStretch(3, 1)
        root.addWidget(cfg_card)

        # ---- 卡片三：AI 战略大脑与战局记忆 ----
        ai_card = OrnateCard(notch=False, alpha=170, variant="silver")
        al = QGridLayout(ai_card)
        al.setContentsMargins(24, 18, 24, 18)
        al.setHorizontalSpacing(14)
        al.setVerticalSpacing(10)

        ai_head = QHBoxLayout()
        ai_head.addWidget(_label("AI 战略大脑与战局记忆", 11.5, T.GOLD_HI, bold=True, kind="serif"))
        ai_head.addStretch(1)
        self.lbl_ai_badge = _label("本地固定算法模式", 8.6, T.MIST, bold=True)
        ai_head.addWidget(self.lbl_ai_badge)
        al.addLayout(ai_head, 0, 0, 1, 4)

        ai_desc = _label(
            "默认关闭 AI 时使用内置「本地固定算法」（零 API 费用、毫秒级响应，融合历史胜局的流派推演、利息/满槽换购、实测均分与本地词条编译）；"
            "如需外接大模型，可勾选开启 OpenAI 兼容接口，超时或异常将自动回退本地固定算法。",
            8.7,
            T.MIST,
        )
        ai_desc.setWordWrap(True)
        al.addWidget(ai_desc, 1, 0, 1, 4)

        self.chk_ai_enabled = QCheckBox("启用 AI 战略大脑（商店构筑 + 流派指令引导）")
        self.chk_ai_enabled.toggled.connect(self._on_ai_field_changed)
        al.addWidget(self.chk_ai_enabled, 2, 0, 1, 4)

        al.addWidget(_label("服务预设", 9.0, T.IVORY), 3, 0)
        self.cmb_ai_preset = QComboBox()
        for idx, (label, url, model) in enumerate(AI_PROVIDER_PRESETS):
            self.cmb_ai_preset.addItem(label, (url, model, idx))
        self.cmb_ai_preset.currentIndexChanged.connect(self._on_ai_preset_changed)
        al.addWidget(self.cmb_ai_preset, 3, 1)

        al.addWidget(_label("超时(秒)", 9.0, T.IVORY), 3, 2)
        self.spn_ai_timeout = QSpinBox()
        self.spn_ai_timeout.setRange(2, 60)
        self.spn_ai_timeout.valueChanged.connect(self._on_ai_field_changed)
        al.addWidget(self.spn_ai_timeout, 3, 3)

        al.addWidget(_label("Base URL", 9.0, T.IVORY), 4, 0)
        self.edt_ai_url = QLineEdit()
        self.edt_ai_url.setPlaceholderText("https://api.deepseek.com/v1（本地 Ollama 填 http://127.0.0.1:11434/v1）")
        self.edt_ai_url.textChanged.connect(self._on_ai_text_edited)
        self.edt_ai_url.editingFinished.connect(self._on_ai_field_changed)
        al.addWidget(self.edt_ai_url, 4, 1, 1, 3)

        al.addWidget(_label("API Key", 9.0, T.IVORY), 5, 0)
        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.setSpacing(6)
        self.edt_ai_key = QLineEdit()
        self.edt_ai_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edt_ai_key.setPlaceholderText("外部接口必填；本地 Ollama 可留空")
        self.edt_ai_key.textChanged.connect(self._on_ai_text_edited)
        self.edt_ai_key.editingFinished.connect(self._on_ai_field_changed)
        self.btn_toggle_key = GoldButton("显示")
        self.btn_toggle_key.setMinimumWidth(58)
        self.btn_toggle_key.clicked.connect(self._toggle_api_key_visible)
        self.btn_fetch_models = GoldButton("检测 Key / 获取模型", primary=True)
        self.btn_fetch_models.setMinimumWidth(148)
        self.btn_fetch_models.clicked.connect(self._on_fetch_models)
        key_row.addWidget(self.edt_ai_key, 1)
        key_row.addWidget(self.btn_toggle_key)
        key_row.addWidget(self.btn_fetch_models)
        al.addLayout(key_row, 5, 1, 1, 3)

        al.addWidget(_label("调用模型", 9.0, T.IVORY), 6, 0)
        self.cmb_ai_model = QComboBox()
        self.cmb_ai_model.setEditable(True)
        self.cmb_ai_model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        if self.cmb_ai_model.lineEdit() is not None:
            self.cmb_ai_model.lineEdit().setPlaceholderText("点击上方「检测 Key / 获取模型」自动列出可选模型，也可手动输入")
            self.cmb_ai_model.lineEdit().editingFinished.connect(self._on_ai_field_changed)
        self.cmb_ai_model.currentTextChanged.connect(self._on_ai_model_text_changed)
        self.cmb_ai_model.activated.connect(self._on_ai_field_changed)
        al.addWidget(self.cmb_ai_model, 6, 1, 1, 3)

        self.chk_ai_memory = QCheckBox("启用战局记忆（保存最近 100 局，规划时参考最多 3 局相似对局）")
        self.chk_ai_memory.toggled.connect(self._on_ai_field_changed)
        al.addWidget(self.chk_ai_memory, 7, 0, 1, 4)

        self.chk_ai_parse_effects = QCheckBox("AI 编译复杂未知知情者词条并本地永久缓存（消除算牌盲区）")
        self.chk_ai_parse_effects.toggled.connect(self._on_ai_field_changed)
        al.addWidget(self.chk_ai_parse_effects, 8, 0, 1, 4)

        self.chk_ai_auto_sell = QCheckBox("允许满槽自动卖卡换购（出售不可撤销，默认关闭，严禁出售宿命卡）")
        self.chk_ai_auto_sell.toggled.connect(self._on_ai_field_changed)
        al.addWidget(self.chk_ai_auto_sell, 9, 0, 1, 4)

        al.addWidget(_label("牌桌出牌AI", 9.0, T.IVORY), 10, 0)
        self.cmb_ai_table_mode = QComboBox()
        self.cmb_ai_table_mode.addItem("常规出牌全程 AI 决策（含完整记牌器，除一击斩杀秒出外每手调用）", "always")
        self.cmb_ai_table_mode.addItem("仅生死局 AI 复核（仅最后 1 手打不穿时介入）", "rescue")
        self.cmb_ai_table_mode.addItem("仅本地毫秒级精算（吸收商店 AI 战略指令，最快最省）", "off")
        self.cmb_ai_table_mode.currentIndexChanged.connect(self._on_ai_field_changed)
        al.addWidget(self.cmb_ai_table_mode, 10, 1, 1, 3)

        al.addWidget(_label("推理强度", 9.0, T.IVORY), 11, 0)
        self.cmb_ai_effort = QComboBox()
        self.cmb_ai_effort.addItem("关闭思考（none · 推荐，发关思考指令，极速且省 ~85% 思考费）", "none")
        self.cmb_ai_effort.addItem("低（low · 轻量思考；注：部分 DeepSeek 中转会忽略此档仍深度思考）", "low")
        self.cmb_ai_effort.addItem("极低（minimal · 仅支持 OpenAI/Gemini 等部分接口）", "minimal")
        self.cmb_ai_effort.addItem("服务端默认（default · 不传推理参数，允许深度思考）", "default")
        self.cmb_ai_effort.currentIndexChanged.connect(self._on_ai_field_changed)
        al.addWidget(self.cmb_ai_effort, 11, 1, 1, 3)

        ai_btn_row = QHBoxLayout()
        ai_btn_row.setSpacing(10)
        self.btn_test_shop = GoldButton("测试商店")
        self.btn_test_shop.setMinimumWidth(120)
        self.btn_test_shop.clicked.connect(self._on_test_shop)

        self.btn_view_memory = GoldButton("战局记忆 (0/100)")
        self.btn_view_memory.setMinimumWidth(148)
        self.btn_view_memory.clicked.connect(self._on_open_memory)

        ai_btn_row.addWidget(self.btn_test_shop)
        ai_btn_row.addWidget(self.btn_view_memory)
        ai_btn_row.addStretch(1)
        al.addLayout(ai_btn_row, 12, 0, 1, 4)

        self.lbl_ai_status = _label("AI 状态：未启用（填写接口信息后可点击「检测 Key / 获取模型」验证并选择模型）", 8.8, T.MIST)
        self.lbl_ai_status.setWordWrap(True)
        al.addWidget(self.lbl_ai_status, 13, 0, 1, 4)

        al.setColumnStretch(1, 1)
        al.setColumnStretch(3, 1)
        root.addWidget(ai_card)
        root.addStretch(1)

        scroll.setWidget(body)
        outer.addWidget(scroll)

    def _populate_difficulty_options(self, max_diff: int, *, selected: int = 1) -> None:
        cap = max(1, min(len(DIFFICULTY_ROMAN), int(max_diff)))
        self.cmb_diff.blockSignals(True)
        try:
            self.cmb_diff.clear()
            for i in range(1, cap + 1):
                roman = DIFFICULTY_ROMAN[i - 1]
                self.cmb_diff.addItem(f"难度 {roman} ({i})", i)
            clamped = max(1, min(cap, int(selected)))
            idx = self.cmb_diff.findData(clamped)
            self.cmb_diff.setCurrentIndex(max(0, idx))
        finally:
            self.cmb_diff.blockSignals(False)

    def _on_character_changed(self, _index: int) -> None:
        char_id = int(self.cmb_char.currentData() or 0)
        cur_diff = int(self.cmb_diff.currentData() or 1)
        self._populate_difficulty_options(max_difficulty_for_character(char_id), selected=cur_diff)
        self._persist_cfg()

    def _load_cfg_to_ui(self) -> None:
        self._block_cfg_signals(True)
        try:
            idx_e = self.cmb_entry.findData(self._cfg.entry_mode)
            self.cmb_entry.setCurrentIndex(max(0, idx_e))
            idx_c = self.cmb_char.findData(self._cfg.character_index)
            self.cmb_char.setCurrentIndex(max(0, idx_c))
            self._populate_difficulty_options(
                max_difficulty_for_character(self._cfg.character_index),
                selected=self._cfg.difficulty,
            )
            self.spn_loops.setValue(self._cfg.loops)
            idx_disp = self.cmb_advisor_display.findData(self._cfg.advisor_display)
            self.cmb_advisor_display.setCurrentIndex(max(0, idx_disp))
            self.chk_claim.setChecked(self._cfg.claim_rewards)
            self.chk_auto_advance.setChecked(self._cfg.auto_advance)
            self.chk_retry_on_fail.setEnabled(self._cfg.auto_advance)
            self.chk_retry_on_fail.setChecked(self._cfg.auto_advance and self._cfg.retry_on_fail)
            self.chk_speed.setChecked(self._cfg.auto_speed_up)
            self.spn_loops.setEnabled(not self._cfg.auto_advance)
            # AI 战略大脑与战局记忆字段
            self.chk_ai_enabled.setChecked(self._cfg.ai_enabled)
            self.edt_ai_url.setText(self._cfg.ai_base_url)
            self._set_model_choices([self._cfg.ai_model] if self._cfg.ai_model else [], selected=self._cfg.ai_model)
            self.edt_ai_key.setText(self._cfg.ai_api_key)
            self.spn_ai_timeout.setValue(int(round(self._cfg.ai_timeout_s)))
            self.chk_ai_memory.setChecked(self._cfg.ai_memory_enabled)
            self.chk_ai_parse_effects.setChecked(self._cfg.ai_parse_effects)
            self.chk_ai_auto_sell.setChecked(self._cfg.ai_allow_auto_sell)
            idx_tm = self.cmb_ai_table_mode.findData(self._cfg.ai_table_mode)
            self.cmb_ai_table_mode.setCurrentIndex(max(0, idx_tm))
            idx_ef = self.cmb_ai_effort.findData(self._cfg.ai_reasoning_effort)
            self.cmb_ai_effort.setCurrentIndex(max(0, idx_ef))
            norm_url = self._cfg.ai_base_url.strip().rstrip("/").lower()
            if norm_url.endswith("/chat/completions"):
                norm_url = norm_url[: -len("/chat/completions")]
            matched_preset = len(AI_PROVIDER_PRESETS) - 1
            for idx, (_lbl, purl, _pmodel) in enumerate(AI_PROVIDER_PRESETS):
                if purl and purl.rstrip("/").lower() == norm_url:
                    matched_preset = idx
                    break
            self.cmb_ai_preset.setCurrentIndex(matched_preset)
        finally:
            self._block_cfg_signals(False)
        self._refresh_ai_badge()

    def _block_cfg_signals(self, block: bool) -> None:
        for w in (
            self.cmb_entry,
            self.cmb_char,
            self.cmb_diff,
            self.spn_loops,
            self.cmb_advisor_display,
            self.chk_claim,
            self.chk_auto_advance,
            self.chk_retry_on_fail,
            self.chk_speed,
            self.chk_ai_enabled,
            self.cmb_ai_preset,
            self.spn_ai_timeout,
            self.edt_ai_url,
            self.cmb_ai_model,
            self.edt_ai_key,
            self.chk_ai_memory,
            self.chk_ai_parse_effects,
            self.chk_ai_auto_sell,
            self.cmb_ai_table_mode,
            self.cmb_ai_effort,
        ):
            w.blockSignals(block)

    def _on_auto_advance_toggled(self, checked: bool) -> None:
        adv = bool(checked)
        self.spn_loops.setEnabled(not adv)
        self.chk_retry_on_fail.setEnabled(adv)
        if not adv:
            self.chk_retry_on_fail.blockSignals(True)
            self.chk_retry_on_fail.setChecked(False)
            self.chk_retry_on_fail.blockSignals(False)
        self._persist_cfg()

    def current_config(self) -> RedvineConfig:
        adv = bool(self.chk_auto_advance.isChecked())
        return RedvineConfig(
            entry_mode=str(self.cmb_entry.currentData() or "table"),
            character_index=int(self.cmb_char.currentData() or 0),
            difficulty=int(self.cmb_diff.currentData() or 1),
            claim_rewards=bool(self.chk_claim.isChecked()),
            loops=int(self.spn_loops.value()),
            auto_advance=adv,
            retry_on_fail=bool(self.chk_retry_on_fail.isChecked()) and adv,
            keep_interest=False,
            auto_speed_up=bool(self.chk_speed.isChecked()),
            advisor_display=str(self.cmb_advisor_display.currentData() or "both"),
            advisor_rel_pos=self._cfg.advisor_rel_pos,
            ai_enabled=bool(self.chk_ai_enabled.isChecked()),
            ai_base_url=str(self.edt_ai_url.text() or "").strip(),
            ai_api_key=str(self.edt_ai_key.text() or "").strip(),
            ai_model=str(self.cmb_ai_model.currentText() or "").strip(),
            ai_timeout_s=float(self.spn_ai_timeout.value()),
            ai_allow_auto_sell=bool(self.chk_ai_auto_sell.isChecked()),
            ai_memory_enabled=bool(self.chk_ai_memory.isChecked()),
            ai_parse_effects=bool(self.chk_ai_parse_effects.isChecked()),
            ai_table_mode=str(self.cmb_ai_table_mode.currentData() or "off"),
            ai_table_rescue=(str(self.cmb_ai_table_mode.currentData() or "off") != "off"),
            ai_reasoning_effort=str(self.cmb_ai_effort.currentData() or "low"),
        ).normalized()

    def _persist_cfg(self) -> None:
        self._cfg = self.current_config()
        if self._advisor is not None:
            self._advisor.keep_interest = self._cfg.keep_interest
            self._advisor.display_mode = self._cfg.advisor_display
            self._advisor.ai_settings = self._cfg.ai_settings()
            self._advisor.set_character_index(self._cfg.character_index)
        if self._overlay is not None:
            self._overlay.set_display_mode(self._cfg.advisor_display)
        self._refresh_ai_badge()
        try:
            save_redvine_config(self._prefs_path, self._cfg)
        except Exception as exc:
            log.warning("保存红藤秘弈配置失败：%s", exc)

    def _set_model_choices(self, models: list[str], *, selected: str = "") -> None:
        """刷新模型下拉列表，尽量保留用户已选中的模型或自动选中推荐的首项。"""
        clean: list[str] = []
        seen: set[str] = set()
        for m in models:
            ms = str(m or "").strip()
            if ms and ms not in seen:
                seen.add(ms)
                clean.append(ms)
        sel = str(selected or "").strip()
        if sel and sel not in seen:
            clean.insert(0, sel)
        self.cmb_ai_model.blockSignals(True)
        try:
            self.cmb_ai_model.clear()
            for m in clean:
                self.cmb_ai_model.addItem(m)
            if sel:
                idx = self.cmb_ai_model.findText(sel)
                if idx >= 0:
                    self.cmb_ai_model.setCurrentIndex(idx)
                else:
                    self.cmb_ai_model.setCurrentText(sel)
            elif clean:
                self.cmb_ai_model.setCurrentIndex(0)
        finally:
            self.cmb_ai_model.blockSignals(False)

    def _on_ai_preset_changed(self, _index: int) -> None:
        data = self.cmb_ai_preset.currentData()
        if isinstance(data, tuple) and len(data) >= 2:
            url, model = str(data[0]), str(data[1])
            if url:
                self.edt_ai_url.blockSignals(True)
                self.edt_ai_url.setText(url)
                self.edt_ai_url.blockSignals(False)
            if model:
                self._set_model_choices([model], selected=model)
        self._on_ai_field_changed()

    def _on_ai_field_changed(self, *_args) -> None:
        self._persist_cfg()

    def _on_ai_model_text_changed(self, _text: str = "") -> None:
        self._cfg = self.current_config()
        self._refresh_ai_badge()

    def _on_ai_text_edited(self, _text: str = "") -> None:
        self._cfg = self.current_config()
        self._refresh_ai_badge()

    def _toggle_api_key_visible(self) -> None:
        hidden = self.edt_ai_key.echoMode() == QLineEdit.EchoMode.Password
        self.edt_ai_key.setEchoMode(QLineEdit.EchoMode.Normal if hidden else QLineEdit.EchoMode.Password)
        self.btn_toggle_key.setText("隐藏" if hidden else "显示")

    def _refresh_ai_badge(self) -> None:
        ai = self._cfg.ai_settings()
        cur_status = self.lbl_ai_status.text()
        is_test_result = cur_status.startswith(
            ("测试商店通过", "测试商店失败", "正在发送", "API Key 验证", "检测 API Key", "获取模型列表", "正在检测")
        )
        if not ai.enabled:
            self.lbl_ai_badge.setStyleSheet(f"color: {T.MIST}; background: transparent;")
            self.lbl_ai_badge.setText("本地固定算法模式")
            if not self._ai_testing and not self._ai_fetching_models and not is_test_result:
                self.lbl_ai_status.setStyleSheet(f"color: {T.MIST}; background: transparent;")
                self.lbl_ai_status.setText("AI 状态：未启用（填写接口与 Key 后可点「检测 Key / 获取模型」选择模型）")
        elif ai.is_ready:
            self.lbl_ai_badge.setStyleSheet(f"color: {T.JADE}; background: transparent;")
            self.lbl_ai_badge.setText(f"✦ AI 就绪 · {ai.model}")
            if not self._ai_testing and not self._ai_fetching_models and not is_test_result:
                self.lbl_ai_status.setStyleSheet(f"color: {T.JADE}; background: transparent;")
                self.lbl_ai_status.setText(f"AI 状态：已就绪（模型 {ai.model}），进入商店自动规划；可点击「测试商店」验证连通性")
        else:
            self.lbl_ai_badge.setStyleSheet(f"color: {T.GOLD_HI}; background: transparent;")
            self.lbl_ai_badge.setText("待补全接口配置")
            if not self._ai_testing and not self._ai_fetching_models and not is_test_result:
                missing = "Base URL" if not ai.base_url else ("调用模型" if not ai.model else "API Key")
                self.lbl_ai_status.setStyleSheet(f"color: {T.GOLD_HI}; background: transparent;")
                self.lbl_ai_status.setText(f"AI 状态：已开启，但缺少 {missing}（本地 Ollama 可不填 Key）；未补全前自动回退本地精算")

    def _refresh_memory_button(self) -> None:
        st = self._memory_store.stats()
        self.btn_view_memory.setText(f"战局记忆 ({st.total}/{MAX_MEMORY_RECORDS})")

    def _on_fetch_models(self) -> None:
        if self._ai_fetching_models:
            return
        self._persist_cfg()
        ai_cfg = self._cfg.ai_settings()
        self._ai_fetching_models = True
        self.btn_fetch_models.setEnabled(False)
        self.lbl_ai_status.setStyleSheet(f"color: {T.GOLD_HI}; background: transparent;")
        self.lbl_ai_status.setText("正在检测 API Key 并获取可用模型列表，请稍候...")

        def _worker() -> None:
            ok, models, msg = fetch_available_models(ai_cfg)
            if self._closing:
                return
            try:
                self._ai_models_sig.emit(ok, models, msg)
            except RuntimeError:
                pass

        threading.Thread(target=_worker, name="redvine-ai-models", daemon=True).start()

    def _on_ai_models_fetched(self, ok: bool, models_obj: object, msg: str) -> None:
        self._ai_fetching_models = False
        self.btn_fetch_models.setEnabled(True)
        models = [str(m) for m in models_obj] if isinstance(models_obj, list) else []
        if ok and models:
            cur_model = str(self.cmb_ai_model.currentText() or "").strip()
            pick = cur_model if cur_model in models else models[0]
            self._set_model_choices(models, selected=pick)
            self._persist_cfg()
        color = T.JADE if ok else T.CRIMSON
        self.lbl_ai_status.setStyleSheet(f"color: {color}; background: transparent;")
        self.lbl_ai_status.setText(msg)

    def _on_test_shop(self) -> None:
        if self._ai_testing:
            return
        self._persist_cfg()
        ai_cfg = self._cfg.ai_settings()
        self._ai_testing = True
        self.btn_test_shop.setEnabled(False)
        self.lbl_ai_status.setStyleSheet(f"color: {T.GOLD_HI}; background: transparent;")
        self.lbl_ai_status.setText("正在发送「测试商店」样例请求，请稍候...")

        def _worker() -> None:
            ok, msg = run_shop_self_test(ai_cfg, memory_store=self._memory_store)
            if self._closing:
                return
            try:
                self._ai_test_sig.emit(ok, msg)
            except RuntimeError:
                pass

        threading.Thread(target=_worker, name="redvine-ai-test", daemon=True).start()

    def _on_ai_test_done(self, ok: bool, msg: str) -> None:
        self._ai_testing = False
        self.btn_test_shop.setEnabled(True)
        color = T.JADE if ok else T.CRIMSON
        self.lbl_ai_status.setStyleSheet(f"color: {color}; background: transparent;")
        self.lbl_ai_status.setText(msg)

    def _on_open_memory(self) -> None:
        dlg = _RedvineMemoryDialog(self._memory_store, parent=self)
        dlg.exec()
        self._refresh_memory_button()

    def _on_overlay_moved(self, rel_pos: tuple[float, float]) -> None:
        self._cfg = replace(self.current_config(), advisor_rel_pos=rel_pos).normalized()
        try:
            save_redvine_config(self._prefs_path, self._cfg)
        except Exception as exc:
            log.warning("保存浮窗位置失败：%s", exc)

    def _reset_overlay_pos(self) -> None:
        self._cfg.advisor_rel_pos = None
        if self._overlay is not None:
            self._overlay.set_rel_pos(None)
        self._persist_cfg()
        self.lbl_advisor_status.setText("浮窗状态：已重置为游戏窗口内默认停靠位置")

    def set_busy(self, busy: bool) -> None:
        """同步全局实机操控占用状态（不影响纯只读算牌浮窗开关）。"""
        self._busy_external = bool(busy)
        if not busy:
            self._auto_running = False
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        advisor_on = self._advisor is not None and self._advisor.running
        self.btn_advisor.setText("关闭只读算牌浮窗" if advisor_on else "开启只读算牌浮窗")
        self.btn_auto_start.setEnabled(not self._auto_running and not self._busy_external)
        self.btn_auto_stop.setEnabled(self._auto_running)

    def _refresh_overlay_hwnd(self) -> int:
        """仅在 GUI 主线程读取并缓存浮窗原生句柄，避免后台线程跨线程调用 QWidget.winId() 导致 Qt 死锁。"""
        if self._overlay is None:
            self._overlay_hwnd = 0
            return 0
        try:
            self._overlay_hwnd = int(self._overlay.winId())
        except Exception:
            self._overlay_hwnd = 0
        return self._overlay_hwnd

    def _emit_snapshot_safe(self, snap: AdvisorSnapshot, geom: object) -> None:
        if self._closing:
            return
        try:
            self._snapshot_sig.emit(snap, geom)
        except RuntimeError:
            pass

    def _emit_status_safe(self, text: str) -> None:
        if self._closing:
            return
        try:
            self._status_sig.emit(text)
        except RuntimeError:
            pass

    def _toggle_advisor(self) -> None:
        if self._advisor is not None and self._advisor.running:
            self._stop_advisor()
            return
        if self._overlay is None:
            try:
                self._overlay = _create_overlay_widget(
                    display_mode=self._cfg.advisor_display,
                    rel_pos=self._cfg.advisor_rel_pos,
                    on_rel_pos_changed=self._on_overlay_moved,
                )
            except Exception as exc:
                self.lbl_advisor_status.setStyleSheet(f"color: {T.CRIMSON}; background: transparent;")
                self.lbl_advisor_status.setText(f"浮窗创建失败：{exc}")
                return
        else:
            self._overlay.set_display_mode(self._cfg.advisor_display)
            self._overlay.set_rel_pos(self._cfg.advisor_rel_pos)
        self._refresh_overlay_hwnd()
        self._advisor = RedvineAdvisorSession(
            on_snapshot=self._emit_snapshot_safe,
            on_status=self._emit_status_safe,
            keep_interest=self._cfg.keep_interest,
            display_mode=self._cfg.advisor_display,
            character_index=self._cfg.character_index,
            overlay_hwnd_getter=lambda: self._overlay_hwnd,
            ai_settings=self._cfg.ai_settings(),
            memory_store=self._memory_store,
        )
        self._advisor.start()
        self.lbl_advisor_status.setStyleSheet(f"color: {T.JADE}; background: transparent;")
        self.lbl_advisor_status.setText("浮窗状态：纯只读算牌已启动（可在游戏窗口内左键拖动，切出自动隐藏）")
        self._sync_buttons()

    def _stop_advisor(self) -> None:
        if self._advisor is not None:
            self._advisor.stop()
            self._advisor = None
        if self._overlay is not None:
            self._overlay.hide()
        self.lbl_advisor_status.setStyleSheet(f"color: {T.MIST}; background: transparent;")
        self.lbl_advisor_status.setText("浮窗状态：已关闭")
        self._sync_buttons()

    def _apply_overlay_snapshot(self, snap: AdvisorSnapshot, geom: object) -> None:
        if self._overlay is None:
            return
        g = geom if isinstance(geom, tuple) and len(geom) == 4 else None
        self._overlay.apply_snapshot(snap, g)
        if self._overlay.isVisible() or not self._overlay_hwnd:
            self._refresh_overlay_hwnd()

    def _on_advisor_status(self, text: str) -> None:
        self.lbl_advisor_status.setText(f"浮窗状态：{text}")

    def _on_start_auto(self) -> None:
        cfg = self.current_config()
        self._cfg = cfg
        self._persist_cfg()
        self._auto_running = True
        self._sync_buttons()
        self.lbl_auto_status.setStyleSheet(f"color: {T.GOLD_HI}; background: transparent;")
        self.lbl_auto_status.setText("自动状态：正在运行中，可随时按 F8 或点击「停止自动」中止。")
        started = self._host.run_auto_activity(
            "redvine",
            "红藤秘弈",
            lambda ctx: run_redvine(ctx, cfg),
            on_done=self._on_auto_done,
        )
        if not started:
            self._auto_running = False
            self._sync_buttons()

    def _on_stop_auto(self) -> None:
        self._host.request_stop()

    def _on_auto_done(self, ok: bool, msg: str) -> None:
        self._auto_running = False
        self._busy_external = False
        self._sync_buttons()
        self._refresh_memory_button()
        color = T.JADE if ok else T.CRIMSON
        self.lbl_auto_status.setStyleSheet(f"color: {color}; background: transparent;")
        self.lbl_auto_status.setText(f"{'已完成' if ok else '已停止'}：{msg}")

    def shutdown(self) -> None:
        """主窗口关闭时安全停止浮窗线程并释放资源。"""
        self._closing = True
        self._stop_advisor()
        if self._overlay is not None:
            try:
                self._overlay.close()
                self._overlay.deleteLater()
            except Exception:
                pass
            self._overlay = None
        self._overlay_hwnd = 0
        if self._auto_running:
            self._host.request_stop()
            self._auto_running = False


def create_redvine_panel(host: ActivityHost) -> QWidget:
    """独立玩法注册入口：创建红藤秘弈控制面板实例。"""
    return RedvinePanel(host)
