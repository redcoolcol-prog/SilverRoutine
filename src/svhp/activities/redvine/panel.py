"""「红藤秘弈」暗金侦探风插槽面板：纯只读算牌浮窗开关 + 全自动竞秘启停与配置持久化。"""

from __future__ import annotations

import logging

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from svhp.activities.base import ActivityHost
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
from svhp.gui.widgets import GoldButton, OrnateCard

log = logging.getLogger("svhp")


def _label(text: str, size: float = 9.2, color: str = T.IVORY, *, bold: bool = False, kind: str = "sans") -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color: {color}; background: transparent;")
    return lbl


class RedvinePanel(QWidget):
    """挂载在「城中玩法 -> 红藤秘弈」详情栈中的专属控制面板。"""

    _snapshot_sig = Signal(object, object)
    _status_sig = Signal(str)

    def __init__(self, host: ActivityHost, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._host = host
        self._prefs_path = host.prefs_path("redvine")
        self._cfg: RedvineConfig = load_redvine_config(self._prefs_path)
        self._advisor: RedvineAdvisorSession | None = None
        self._overlay = None
        self._overlay_hwnd: int = 0
        self._auto_running = False
        self._closing = False
        self._busy_external = bool(host.is_busy())

        self._snapshot_sig.connect(self._apply_overlay_snapshot)
        self._status_sig.connect(self._on_advisor_status)

        self._build_ui()
        self._load_cfg_to_ui()
        self._sync_buttons()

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
        finally:
            self._block_cfg_signals(False)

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
        ).normalized()

    def _persist_cfg(self) -> None:
        self._cfg = self.current_config()
        if self._advisor is not None:
            self._advisor.keep_interest = self._cfg.keep_interest
            self._advisor.display_mode = self._cfg.advisor_display
        if self._overlay is not None:
            self._overlay.set_display_mode(self._cfg.advisor_display)
        try:
            save_redvine_config(self._prefs_path, self._cfg)
        except Exception as exc:
            log.warning("保存红藤秘弈配置失败：%s", exc)

    def _on_overlay_moved(self, rel_pos: tuple[float, float]) -> None:
        self._cfg = RedvineConfig(
            entry_mode=self._cfg.entry_mode,
            character_index=self._cfg.character_index,
            difficulty=self._cfg.difficulty,
            claim_rewards=self._cfg.claim_rewards,
            loops=self._cfg.loops,
            auto_advance=self._cfg.auto_advance,
            retry_on_fail=self._cfg.retry_on_fail,
            keep_interest=self._cfg.keep_interest,
            auto_speed_up=self._cfg.auto_speed_up,
            ticket_cost_fallback=self._cfg.ticket_cost_fallback,
            advisor_display=self._cfg.advisor_display,
            advisor_rel_pos=rel_pos,
        ).normalized()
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
