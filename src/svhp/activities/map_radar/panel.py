"""地图雷达探索独立面板：快捷启停 & 外部地图目录 / 浮窗显示设置 / 快捷键录入与冲突检测。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from svhp.activities.base import ActivityHost
from svhp.activities.map_radar.controller import MapRadarController
from svhp.config import DEFAULT_RADAR_FPS_TIER, OFFLINE_MAP_GITHUB_URL, RADAR_FPS_TIERS
from svhp.copilot.hotkeys import (
    HOTKEY_SLOTS,
    HotkeyBinding,
    detect_hotkey_conflicts,
    qt_key_to_binding,
)
from svhp.copilot.map_radar import inspect_external_map_pack
from svhp.gui import theme as T
from svhp.gui.theme import font
from svhp.gui.widgets import DiamondCheck, GoldButton, OrnateCard


def _label(text: str, kind: str, size: float, color: str, *, bold: bool = False) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color:{color}; background: transparent;")
    return lbl


class _HotkeyCaptureButton(QPushButton):
    """单击录入快捷键按钮：支持单键 / Ctrl+Shift+Alt 组合键 / 鼠标侧键 / 中文输入法兜底；Esc 取消，Backspace 清除。"""

    def __init__(self, binding: HotkeyBinding, on_captured, on_state_changed=None, parent: QWidget | None = None) -> None:
        super().__init__(binding.display_text(), parent)
        self._binding = binding
        self._on_captured = on_captured
        self._on_state_changed = on_state_changed
        self._capturing = False
        self.setMinimumWidth(148)
        self.setFixedHeight(30)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setInputMethodHints(Qt.InputMethodHint.ImhLatinOnly)
        self.clicked.connect(self._start_capture)
        self._apply_style()

    def _apply_style(self) -> None:
        is_light = T.is_light_theme()
        if self._capturing:
            self.setText("请按键… (Esc取消)")
            cap_bg = T.ROYAL if is_light else T.ROYAL
            cap_fg = T.GOLD_HI if is_light else T.GOLD_HI
            self.setStyleSheet(
                f"QPushButton {{ background: {cap_bg}; color: {cap_fg}; "
                f"border: 1px solid {T.GOLD}; border-radius: 4px; font-weight: bold; font-size: 9pt; }}"
            )
        else:
            txt = self._binding.display_text()
            self.setText(txt)
            fg = T.GOLD_HI if self._binding.is_valid() else T.MIST
            bg = T.NAVY if is_light else T.NIGHT
            hover_bg = T.ROYAL if is_light else T.NAVY
            border = T.SILVER_LO if is_light else T.GOLD_LO
            self.setStyleSheet(
                f"QPushButton {{ background: {bg}; color: {fg}; "
                f"border: 1px solid {border}; border-radius: 4px; font-size: 9pt; }}"
                f"QPushButton:hover {{ border: 1px solid {T.GOLD}; background: {hover_bg}; }}"
            )

    def refresh_theme(self) -> None:
        self._apply_style()

    def _end_capture(self) -> None:
        if self._capturing:
            self._capturing = False
            try:
                self.releaseKeyboard()
            except Exception:
                pass
            if self._on_state_changed is not None:
                self._on_state_changed(False)
            self._apply_style()

    def set_binding(self, binding: HotkeyBinding) -> None:
        self._binding = binding
        self._end_capture()
        self._apply_style()

    def _start_capture(self) -> None:
        if self._capturing:
            return
        self._capturing = True
        self._apply_style()
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        try:
            self.grabKeyboard()
        except Exception:
            pass
        if self._on_state_changed is not None:
            self._on_state_changed(True)

    def event(self, e) -> bool:  # noqa: N802
        if self._capturing and e.type() == QEvent.Type.ShortcutOverride:
            e.accept()
            return True
        if self._capturing and e.type() == QEvent.Type.KeyPress:
            self.keyPressEvent(e)
            return True
        return super().event(e)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._capturing:
            btn = event.button()
            if btn == Qt.MouseButton.XButton1:
                self._binding = HotkeyBinding(vk=0x05)
                self._end_capture()
                self._on_captured(self._binding)
                event.accept()
                return
            if btn == Qt.MouseButton.XButton2:
                self._binding = HotkeyBinding(vk=0x06)
                self._end_capture()
                self._on_captured(self._binding)
                event.accept()
                return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if not self._capturing:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self._end_capture()
            event.accept()
            return
        if key == Qt.Key.Key_Backspace:
            self._binding = HotkeyBinding(vk=0)
            self._end_capture()
            self._on_captured(self._binding)
            event.accept()
            return
        mods = event.modifiers()
        native_vk = int(event.nativeVirtualKey() or 0) if hasattr(event, "nativeVirtualKey") else 0
        captured = qt_key_to_binding(key, mods, native_vk=native_vk)
        if captured is None:
            event.accept()
            return
        self._binding = captured
        self._end_capture()
        self._on_captured(captured)
        event.accept()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        if self._capturing:
            self._end_capture()
        super().focusOutEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        if self._capturing:
            self._end_capture()
        super().hideEvent(event)


class MapRadarPanel(QWidget):
    """「城中玩法 → 地图雷达探索」专属面板。"""

    def __init__(
        self,
        host: ActivityHost,
        *,
        prefs_path: Path | None = None,
        progress_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._host = host
        self._syncing_controls = True
        self.controller = MapRadarController(
            host,
            prefs_path=prefs_path,
            progress_path=progress_path,
            parent=self,
            on_state_changed=self._sync_all_views,
        )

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

        lay.addWidget(self._build_quick_card())
        lay.addWidget(self._build_display_card())
        lay.addWidget(self._build_hotkeys_card())
        lay.addStretch(1)

        scroll.setWidget(body)
        outer.addWidget(scroll)

        self._syncing_controls = False
        self._sync_all_views()

    def _build_quick_card(self) -> OrnateCard:
        card = OrnateCard(variant="gold")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(24, 18, 24, 18)
        cl.setSpacing(12)
        cl.addWidget(_label("快捷启停 & 外部地图目录", "serif", 12, T.GOLD_HI, bold=True))

        self.lbl_external_map = _label("", "sans", 9.2, T.MIST)
        self.lbl_external_map.setWordWrap(True)
        cl.addWidget(self.lbl_external_map)

        row = QHBoxLayout()
        row.setSpacing(10)
        self.btn_pick_map = GoldButton("选择地图目录")
        self.btn_pick_map.setMinimumWidth(132)
        self.btn_pick_map.setToolTip("选择你自行下载解压在项目外的外部地图包目录（需含 assets/map.webp）")
        self.btn_pick_map.clicked.connect(self.pick_external_map_dir)

        self.btn_toggle_radar = GoldButton("启动雷达", primary=True)
        self.btn_toggle_radar.setMinimumWidth(116)
        self.btn_toggle_radar.setToolTip("只读启动原生穿透小雷达浮窗（热键可在下方自定义）")
        self.btn_toggle_radar.clicked.connect(self.controller.toggle_radar)

        self.btn_open_bigmap = GoldButton(f"全城地图 ({self.controller.radar_hotkeys.bigmap.display_text()})")
        self.btn_open_bigmap.setMinimumWidth(164)
        self.btn_open_bigmap.setToolTip("打开/关闭原生交互式全城地图：查看宝箱高清实景图、选点追踪")
        self.btn_open_bigmap.clicked.connect(self.controller.toggle_big_map)

        self.btn_open_web = GoldButton("打开离线网页")
        self.btn_open_web.setMinimumWidth(120)
        self.btn_open_web.clicked.connect(self.controller.open_offline_map_in_browser)

        self.btn_download_map = GoldButton("社区地图项目 (第三方)")
        self.btn_download_map.setMinimumWidth(164)
        self.btn_download_map.setToolTip(
            f"打开第三方独立开源地图项目页（与本软件无任何合作或授权关系，请遵循原项目数据许可自行准备本地目录）：{OFFLINE_MAP_GITHUB_URL}"
        )
        self.btn_download_map.clicked.connect(self.open_offline_map_download_page)

        row.addWidget(self.btn_pick_map)
        row.addWidget(self.btn_toggle_radar)
        row.addWidget(self.btn_open_bigmap)
        row.addWidget(self.btn_open_web)
        row.addWidget(self.btn_download_map)
        row.addStretch(1)
        cl.addLayout(row)

        hint = _label(
            "纯只读副驾，与日常一条龙互不干扰；只要已配置外部地图目录，全局热键（默认 F9 开大地图）随 SilverRoutine 启动即时就绪。"
            "注：第三方社区地图项目与本软件无任何合作、隶属或授权关系，本软件不内置或分发任何地图数据与素材，请遵循原项目数据许可范围使用。",
            "sans", 8.8, T.MIST,
        )
        hint.setWordWrap(True)
        cl.addWidget(hint)
        return card

    def _build_display_card(self) -> OrnateCard:
        disp_card = OrnateCard(notch=False, alpha=170, variant="silver")
        dl = QVBoxLayout(disp_card)
        dl.setContentsMargins(24, 18, 24, 18)
        dl.setSpacing(12)

        hdr = QHBoxLayout()
        hdr.addWidget(_label("浮窗显示设置", "serif", 11.5, T.GOLD_HI, bold=True))
        hdr.addStretch(1)
        self.btn_reset_dock = GoldButton("重置停靠位置", compact=True)
        self.btn_reset_dock.clicked.connect(lambda: self.controller.update_display_settings(reset_dock=True))
        hdr.addWidget(self.btn_reset_dock)
        dl.addLayout(hdr)

        row_op = QHBoxLayout()
        row_op.setSpacing(12)
        row_op.addWidget(_label("浮窗透明度", "sans", 9.5, T.IVORY))
        self.sl_radar_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sl_radar_opacity.setRange(45, 100)
        self.sl_radar_opacity.setValue(int(round(self.controller.radar_opacity * 100)))
        self._apply_slider_style()
        self.lbl_radar_opacity = _label(f"{int(round(self.controller.radar_opacity * 100))}%", "mono", 9.5, T.GOLD_HI)
        self.lbl_radar_opacity.setFixedWidth(48)
        self.sl_radar_opacity.valueChanged.connect(self._on_display_controls_changed)
        row_op.addWidget(self.sl_radar_opacity, 1)
        row_op.addWidget(self.lbl_radar_opacity)
        dl.addLayout(row_op)

        row_perf = QHBoxLayout()
        row_perf.setSpacing(14)
        row_perf.addWidget(_label("默认视野半径", "sans", 9.5, T.IVORY))
        self.combo_radar_radius = QComboBox()
        for label, val in (
            ("近距看细节 · 75m", 220.0),
            ("标准均衡 · 115m", 340.0),
            ("远距看全区 · 175m", 520.0),
        ):
            self.combo_radar_radius.addItem(label, val)
        ri = min(
            range(self.combo_radar_radius.count()),
            key=lambda i: abs(float(self.combo_radar_radius.itemData(i)) - self.controller.radar_view_radius_px),
        )
        self.combo_radar_radius.setCurrentIndex(ri)
        self.combo_radar_radius.currentIndexChanged.connect(self._on_display_controls_changed)
        row_perf.addWidget(self.combo_radar_radius)
        row_perf.addWidget(_label("刷新率档位", "sans", 9.5, T.IVORY))
        self.combo_radar_fps = QComboBox()
        for key, (label, _dt) in RADAR_FPS_TIERS.items():
            self.combo_radar_fps.addItem(label, key)
        fi = self.combo_radar_fps.findData(self.controller.radar_fps_tier)
        if fi >= 0:
            self.combo_radar_fps.setCurrentIndex(fi)
        self.combo_radar_fps.currentIndexChanged.connect(self._on_display_controls_changed)
        row_perf.addWidget(self.combo_radar_fps)
        row_perf.addStretch(1)
        dl.addLayout(row_perf)

        self.cb_continuous_clear = DiamondCheck(
            "连贯清图模式（推荐：F10 勾销或跳过后自动锁定路线 / 最近下一站，室内本层清完自动切下一层）"
        )
        self.cb_continuous_clear.setChecked(self.controller.continuous_clear)
        self.cb_continuous_clear.toggled.connect(self._on_display_controls_changed)
        dl.addWidget(self.cb_continuous_clear)

        self.cb_follow_game_window = DiamondCheck(
            "小雷达自动吸附跟随游戏窗口（拖动或缩放游戏窗口时实时贴合，仍可 F11 微调相对停靠位置）"
        )
        self.cb_follow_game_window.setChecked(self.controller.follow_game_window)
        self.cb_follow_game_window.toggled.connect(self._on_display_controls_changed)
        dl.addWidget(self.cb_follow_game_window)

        tip_mode = _label(
            "交互态说明：切换为「交互」后，除拖动停靠外，还可直接点击雷达圆盘点位/列表行锁定目标、滚轮无级缩放视野，"
            "使用圆盘下方快捷条一键收集/撤销/跳过/下一站/开大图，或右键呼出菜单；点右上「🔒 锁定」即切回穿透。",
            "sans", 8.8, T.MIST,
        )
        tip_mode.setWordWrap(True)
        dl.addWidget(tip_mode)
        return disp_card

    def _build_hotkeys_card(self) -> OrnateCard:
        hk_card = OrnateCard(notch=False, alpha=170, variant="silver")
        hl = QVBoxLayout(hk_card)
        hl.setContentsMargins(24, 18, 24, 18)
        hl.setSpacing(12)
        hk_hdr = QHBoxLayout()
        hk_hdr.addWidget(_label("快捷键录入与冲突检测", "serif", 11.5, T.GOLD_HI, bold=True))
        hk_hdr.addStretch(1)
        self.btn_hk_reset_all = GoldButton("全部恢复默认", compact=True)
        self.btn_hk_reset_all.clicked.connect(self.controller.reset_all_hotkeys)
        hk_hdr.addWidget(self.btn_hk_reset_all)
        hl.addLayout(hk_hdr)

        self.hotkey_buttons: dict[str, _HotkeyCaptureButton] = {}
        self.hotkey_combos: dict[str, QComboBox] = {}
        short_titles = {
            "bigmap": "全城交互大地图",
            "mark": "勾选最近 / 追踪点位",
            "skip": "暂跳过眼前点位",
            "undo": "撤销上一条勾选",
            "clickthrough": "穿透 ↔ 交互模式",
            "overlay_mode": "浮窗三态切换",
            "floor_up": "室内上一层 / 返回地表",
            "floor_down": "室内下一层 / 进入附近室内",
        }
        grid_hk = QGridLayout()
        grid_hk.setHorizontalSpacing(10)
        grid_hk.setVerticalSpacing(10)
        for r_idx, (slot, title, dft_str) in enumerate(HOTKEY_SLOTS):
            grid_hk.addWidget(_label(short_titles.get(slot, title), "sans", 9.2, T.IVORY), r_idx, 0)
            cur_b = self.controller.radar_hotkeys.get(slot)
            cap = _HotkeyCaptureButton(
                cur_b,
                lambda b, s=slot: self._on_hotkey_captured(s, b),
                on_state_changed=self.controller.set_hotkey_capturing,
            )
            cap.setMinimumWidth(124)
            cap.setMaximumWidth(148)
            self.hotkey_buttons[slot] = cap
            grid_hk.addWidget(cap, r_idx, 1)

            preset = QComboBox()
            preset.setStyleSheet("QComboBox { min-width: 108px; max-width: 124px; padding: 4px 24px 4px 8px; }")
            preset.addItem("侧键预设…", "")
            preset.addItem("Mouse4 侧键", "Mouse4")
            preset.addItem("Mouse5 侧键", "Mouse5")
            preset.addItem(f"默认 ({dft_str})", dft_str)
            preset.activated.connect(lambda idx, s=slot, cb=preset: self._on_hotkey_preset_picked(s, cb, idx))
            self.hotkey_combos[slot] = preset
            grid_hk.addWidget(preset, r_idx, 2)

            hint_lbl = _label(f"默认 {dft_str}", "mono", 8.5, T.MIST)
            hint_lbl.setFixedWidth(92)
            grid_hk.addWidget(hint_lbl, r_idx, 3)
        grid_hk.setColumnStretch(0, 1)
        hl.addLayout(grid_hk)

        self.lbl_hotkey_status = _label("", "sans", 8.8, T.JADE)
        self.lbl_hotkey_status.setWordWrap(True)
        hl.addWidget(self.lbl_hotkey_status)
        return hk_card

    # ---------- 交互与同步 ----------
    def pick_external_map_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择外部地图包目录（需自行下载解压在项目外，含 assets/map.webp）",
            self.controller.external_map_dir or "",
        )
        if not chosen:
            return
        ok, msg = self.controller.set_external_map_dir(chosen)
        if not ok:
            QMessageBox.warning(self, "未找到地图底图", f"{msg}\n请确认选择的是解压后的地图包根目录。")

    def open_offline_map_download_page(self) -> bool:
        """在系统默认浏览器中打开第三方独立开源地图项目页（无合作/授权关系）。"""
        opened = bool(QDesktopServices.openUrl(QUrl(OFFLINE_MAP_GITHUB_URL)))
        self._host.log(f"已在默认浏览器打开第三方独立社区地图项目页：{OFFLINE_MAP_GITHUB_URL}")
        return opened

    def _on_display_controls_changed(self) -> None:
        if self._syncing_controls:
            return
        op = round(self.sl_radar_opacity.value() / 100.0, 2)
        rad = float(self.combo_radar_radius.currentData() or 340.0)
        fps = str(self.combo_radar_fps.currentData() or DEFAULT_RADAR_FPS_TIER)
        cont = self.cb_continuous_clear.isChecked() if hasattr(self, "cb_continuous_clear") else None
        follow = self.cb_follow_game_window.isChecked() if hasattr(self, "cb_follow_game_window") else None
        self.lbl_radar_opacity.setText(f"{self.sl_radar_opacity.value()}%")
        self.controller.update_display_settings(
            opacity=op,
            view_radius_px=rad,
            fps_tier=fps,
            continuous_clear=cont,
            follow_game_window=follow,
        )

    def _on_hotkey_preset_picked(self, slot: str, combo: QComboBox, idx: int) -> None:
        raw = str(combo.itemData(idx) or "")
        combo.setCurrentIndex(0)
        if not raw:
            return
        parsed = HotkeyBinding.from_str(raw)
        if parsed is not None:
            self._on_hotkey_captured(slot, parsed)

    def _on_hotkey_captured(self, slot: str, binding: HotkeyBinding) -> None:
        ok, msg = self.controller.set_hotkey(slot, binding)
        if not ok:
            if slot in self.hotkey_buttons:
                self.hotkey_buttons[slot].set_binding(self.controller.radar_hotkeys.get(slot))
            self.lbl_hotkey_status.setText(f"⚠ {msg}")
            self.lbl_hotkey_status.setStyleSheet(f"color:{T.CRIMSON}; background: transparent;")
            return
        self._sync_hotkey_controls()

    def _sync_hotkey_controls(self) -> None:
        hk = self.controller.radar_hotkeys
        for slot, btn in self.hotkey_buttons.items():
            btn.set_binding(hk.get(slot))
        self.btn_open_bigmap.setText(f"全城地图 ({hk.bigmap.display_text()})")
        conflicts = detect_hotkey_conflicts(hk)
        if conflicts:
            self.lbl_hotkey_status.setText("⚠ " + "；".join(conflicts))
            self.lbl_hotkey_status.setStyleSheet(f"color:{T.CRIMSON}; background: transparent;")
        else:
            self.lbl_hotkey_status.setText("✓ 当前键位无冲突 · 点击任意按键按钮录入新键位（Backspace 可清除，Esc 取消）")
            self.lbl_hotkey_status.setStyleSheet(f"color:{T.JADE}; background: transparent;")

    def _sync_all_views(self) -> None:
        self._syncing_controls = True
        try:
            # 外部地图状态
            d = self.controller.external_map_dir
            if not d:
                txt, col = "外部地图包：未配置（仅本地读取，不内置底图）", T.MIST
            else:
                pack = inspect_external_map_pack(d)
                if pack.is_valid:
                    txt, col = f"外部地图包：已就绪（{pack.root_dir.name}）", T.JADE
                else:
                    txt, col = "外部地图包：路径无效（未找到 assets/map.webp）", T.CRIMSON
            self.lbl_external_map.setText(txt)
            self.lbl_external_map.setStyleSheet(f"color:{col}; background: transparent;")
            self.btn_toggle_radar.setText("关闭雷达" if self.controller.is_radar_running() else "启动雷达")

            # 显示设置控件同步
            self.sl_radar_opacity.blockSignals(True)
            self.sl_radar_opacity.setValue(int(round(self.controller.radar_opacity * 100)))
            self.sl_radar_opacity.blockSignals(False)
            self.lbl_radar_opacity.setText(f"{int(round(self.controller.radar_opacity * 100))}%")

            self.combo_radar_radius.blockSignals(True)
            ri = min(
                range(self.combo_radar_radius.count()),
                key=lambda i: abs(float(self.combo_radar_radius.itemData(i)) - self.controller.radar_view_radius_px),
            )
            self.combo_radar_radius.setCurrentIndex(ri)
            self.combo_radar_radius.blockSignals(False)

            self.combo_radar_fps.blockSignals(True)
            fi = self.combo_radar_fps.findData(self.controller.radar_fps_tier)
            if fi >= 0:
                self.combo_radar_fps.setCurrentIndex(fi)
            self.combo_radar_fps.blockSignals(False)

            if hasattr(self, "cb_continuous_clear"):
                self.cb_continuous_clear.blockSignals(True)
                self.cb_continuous_clear.setChecked(self.controller.continuous_clear)
                self.cb_continuous_clear.blockSignals(False)
            if hasattr(self, "cb_follow_game_window"):
                self.cb_follow_game_window.blockSignals(True)
                self.cb_follow_game_window.setChecked(self.controller.follow_game_window)
                self.cb_follow_game_window.blockSignals(False)

            # 热键同步
            self._sync_hotkey_controls()
        finally:
            self._syncing_controls = False

    def _apply_slider_style(self) -> None:
        if not hasattr(self, "sl_radar_opacity"):
            return
        groove_bg = T.SILVER_LO if T.is_light_theme() else "rgba(122, 103, 64, 110)"
        self.sl_radar_opacity.setStyleSheet(
            f"QSlider::groove:horizontal {{ height: 4px; background: {groove_bg}; border-radius: 2px; }}"
            f"QSlider::sub-page:horizontal {{ background: {T.GOLD}; border-radius: 2px; }}"
            f"QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; "
            f"background: {T.GOLD_HI}; border: 1px solid {T.GOLD_LO}; }}"
        )

    def refresh_theme(self) -> None:
        """响应主窗口主题热切换：刷新热键捕获按钮与透明度滑块配色。"""
        self._apply_slider_style()
        for btn in self.hotkey_buttons.values():
            btn.refresh_theme()
        self.update()

    def shutdown(self) -> None:
        self.controller.shutdown()


def create_radar_panel(host: ActivityHost) -> MapRadarPanel:
    """工厂函数：供 ``ActivitySpec.create_panel`` 调用。"""
    return MapRadarPanel(host)
