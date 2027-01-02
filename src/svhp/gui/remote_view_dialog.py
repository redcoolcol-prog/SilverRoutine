"""手机远程查看设置弹窗（液银古铜 / 液态玻璃风格，零黑话、纯只读、强制遮挡 UID）。"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from svhp.gui import theme as T
from svhp.gui.dialogs import show_warning
from svhp.gui.prefs import load_app_icon
from svhp.gui.theme import font
from svhp.gui.widgets import Backdrop, DiamondCheck, GoldButton, OrnateCard, TitleBar
from svhp.remote_view import (
    MAX_REMOTE_VIEW_PORT,
    MIN_REMOTE_VIEW_PORT,
    RemoteViewServer,
    encode_qr_matrix,
    render_qr_image,
)


def _lbl(
    text: str,
    kind: str = "sans",
    size: float = 9.0,
    color: str | None = None,
    *,
    bold: bool = False,
) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color:{color or T.IVORY}; background: transparent;")
    return lbl


class RemoteViewDialog(QDialog):
    """手机远程查看（只读网页看板）控制弹窗。"""

    def __init__(
        self,
        server: RemoteViewServer,
        *,
        on_log: Callable[[str], None] | None = None,
        on_status_changed: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._server = server
        self._on_log = on_log
        self._on_status_changed = on_status_changed
        self._syncing = False

        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle("SilverRoutine · 手机远程查看")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setMinimumSize(700, 580)
        self.resize(760, 660)
        self.setStyleSheet(T.stylesheet())
        self.setWindowOpacity(0.96 if T.is_liquid_glass() else 1.0)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("SILVER ROUTINE  ·  REMOTE  VIEW")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.accept)
        outer.addWidget(title_bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(20, 14, 20, 14)
        bl.setSpacing(12)

        # 卡片一：开关与网络范围
        top_card = OrnateCard(notch=False, alpha=175, variant="gold")
        tl = QVBoxLayout(top_card)
        tl.setContentsMargins(18, 12, 18, 12)
        tl.setSpacing(9)
        tl.addWidget(_lbl("手机远程查看（纯只读 · 不可操控游戏）", "serif", 11.2, T.GOLD_HI, bold=True))

        self.cb_enable = DiamondCheck("开启手机远程查看（默认关闭，关闭时不占用任何网络端口）")
        self.cb_enable.setChecked(self._server.is_running)
        self.cb_enable.toggled.connect(self._on_toggle_server)
        tl.addWidget(self.cb_enable)

        opt_row = QHBoxLayout()
        opt_row.setSpacing(10)
        opt_row.addWidget(_lbl("访问范围", "sans", 9.0, T.IVORY))
        self.combo_scope = QComboBox()
        self.combo_scope.addItem("允许同 Wi-Fi 与个人组网访问（推荐）", False)
        self.combo_scope.addItem("仅本机浏览器预览", True)
        self.combo_scope.setCurrentIndex(1 if self._server.local_only else 0)
        opt_row.addWidget(self.combo_scope, 1)
        opt_row.addSpacing(8)
        opt_row.addWidget(_lbl("端口", "sans", 9.0, T.IVORY))
        self.spin_port = QSpinBox()
        self.spin_port.setRange(MIN_REMOTE_VIEW_PORT, MAX_REMOTE_VIEW_PORT)
        self.spin_port.setValue(self._server.port)
        self.spin_port.setFixedWidth(96)
        opt_row.addWidget(self.spin_port)
        tl.addLayout(opt_row)

        self.lbl_running_state = _lbl("", "sans", 8.8, T.SILVER)
        self.lbl_running_state.setWordWrap(True)
        tl.addWidget(self.lbl_running_state)
        bl.addWidget(top_card)

        # 卡片二：手机扫码直达二维码 + 6 位配对码与已连接设备
        pair_card = OrnateCard(notch=False, alpha=170, variant="silver")
        pair_split = QHBoxLayout(pair_card)
        pair_split.setContentsMargins(18, 12, 18, 12)
        pair_split.setSpacing(16)

        pl = QVBoxLayout()
        pl.setSpacing(8)
        pl.addWidget(_lbl("手机配对码与扫码连接", "serif", 10.6, T.GOLD_HI, bold=True))

        code_row = QHBoxLayout()
        code_row.setSpacing(10)
        self.lbl_pair_code = _lbl("------", "mono", 20.0, T.GOLD_HI, bold=True)
        code_row.addWidget(self.lbl_pair_code)
        code_row.addStretch(1)
        pl.addLayout(code_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_copy_code = GoldButton("复制配对码", compact=True)
        self.btn_copy_code.setMinimumWidth(94)
        self.btn_copy_code.clicked.connect(self._copy_pair_code)
        self.btn_regen_code = GoldButton("换一个配对码", compact=True)
        self.btn_regen_code.setMinimumWidth(108)
        self.btn_regen_code.clicked.connect(self._regen_pair_code)
        self.btn_revoke_all = GoldButton("断开已连接手机", compact=True)
        self.btn_revoke_all.setMinimumWidth(116)
        self.btn_revoke_all.clicked.connect(self._revoke_all)
        btn_row.addWidget(self.btn_copy_code)
        btn_row.addWidget(self.btn_regen_code)
        btn_row.addWidget(self.btn_revoke_all)
        btn_row.addStretch(1)
        pl.addLayout(btn_row)

        self.lbl_devices = _lbl("当前已连接设备：0 台", "sans", 8.6, T.MIST)
        pl.addWidget(self.lbl_devices)
        self.lbl_qr_target = _lbl("开启后可使用手机相机或微信扫右侧二维码直接打开网页。", "sans", 8.3, T.SILVER)
        self.lbl_qr_target.setWordWrap(True)
        pl.addWidget(self.lbl_qr_target)
        pl.addStretch(1)
        pair_split.addLayout(pl, 1)

        qr_col = QVBoxLayout()
        qr_col.setSpacing(4)
        qr_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_qr_image = QLabel("未开启")
        self.lbl_qr_image.setFixedSize(148, 148)
        self.lbl_qr_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qr_idle_bg = T.NIGHT if T.is_light_theme() else "rgba(10, 15, 28, 190)"
        self.lbl_qr_image.setStyleSheet(
            f"background: {qr_idle_bg}; border: 1px solid {T.SILVER_LO}; "
            f"border-radius: 8px; color: {T.MIST};"
        )
        qr_col.addWidget(self.lbl_qr_image, 0, Qt.AlignmentFlag.AlignHCenter)
        self.lbl_qr_caption = _lbl("扫码打开查看页", "sans", 8.0, T.MIST)
        self.lbl_qr_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qr_col.addWidget(self.lbl_qr_caption)
        pair_split.addLayout(qr_col)
        bl.addWidget(pair_card)

        self._active_qr_url: str = ""

        # 卡片三：手机访问地址与使用方式
        url_card = OrnateCard(notch=False, alpha=168, variant="silver")
        ul = QVBoxLayout(url_card)
        ul.setContentsMargins(18, 12, 18, 12)
        ul.setSpacing(8)
        ul.addWidget(_lbl("手机浏览器访问地址", "serif", 10.6, T.GOLD_HI, bold=True))

        self._url_host = QWidget()
        self._url_host.setStyleSheet("background: transparent;")
        self._url_layout = QVBoxLayout(self._url_host)
        self._url_layout.setContentsMargins(0, 0, 0, 0)
        self._url_layout.setSpacing(6)
        ul.addWidget(self._url_host)

        self.lbl_copy_tip = _lbl("", "sans", 8.4, T.JADE)
        ul.addWidget(self.lbl_copy_tip)

        guide = _lbl(
            "使用方式：<br>"
            "1. <b>在家同 Wi-Fi</b>：手机和电脑连同一个 Wi-Fi，扫上方二维码或用手机浏览器打开「同 Wi-Fi 局域网地址」，输入 6 位配对码即可看进度与实时画面。<br>"
            "2. <b>出门在外异地看</b>：可在电脑与手机安装同一款个人组网工具（如 "
            f'<a href="https://tailscale.com/" style="color:{T.GOLD_HI};text-decoration:underline;">Tailscale</a>'
            " 或蒲公英），点击对应地址旁的「切二维码」扫码或直接打开即可。<br>"
            "3. <b>隐私与安全</b>：拒绝公网直接访问；传出画面会自动遮挡左下角 UID；关闭本软件后网页立即停止。",
            "sans",
            8.4,
            T.MIST,
        )
        guide.setTextFormat(Qt.TextFormat.RichText)
        guide.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        guide.setOpenExternalLinks(True)
        guide.setWordWrap(True)
        ul.addWidget(guide)
        bl.addWidget(url_card)

        bl.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        footer = QWidget()
        footer.setStyleSheet("background: transparent;")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(20, 8, 20, 14)
        fl.setSpacing(10)
        self.btn_open_local = GoldButton("在电脑浏览器预览", compact=True)
        self.btn_open_local.setMinimumWidth(140)
        self.btn_open_local.clicked.connect(self._open_local_browser)
        self.btn_close = GoldButton("关 闭", primary=True, compact=True)
        self.btn_close.setMinimumWidth(92)
        self.btn_close.clicked.connect(self.accept)
        fl.addWidget(self.btn_open_local)
        fl.addStretch(1)
        fl.addWidget(self.btn_close)
        outer.addWidget(footer)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(2000)
        self._poll_timer.timeout.connect(self._refresh_device_count)
        self._poll_timer.start()

        self.refresh_ui()

    def _on_toggle_server(self, checked: bool) -> None:
        if self._syncing:
            return
        if checked:
            port = int(self.spin_port.value())
            local_only = bool(self.combo_scope.currentData())
            ok, msg = self._server.start(port=port, local_only=local_only)
            if not ok:
                self._syncing = True
                self.cb_enable.setChecked(False)
                self._syncing = False
                show_warning(self, "开启失败", msg)
            elif self._on_log is not None:
                self._on_log(msg)
        else:
            self._server.stop()
            if self._on_log is not None:
                self._on_log("已关闭手机远程查看服务。")
        self.refresh_ui()
        if self._on_status_changed is not None:
            self._on_status_changed()

    def _refresh_device_count(self) -> None:
        cnt = self._server.connected_device_count()
        self.lbl_devices.setText(f"当前已连接设备：{cnt} 台")
        self.btn_revoke_all.setEnabled(self._server.is_running and cnt > 0)

    def refresh_ui(self) -> None:
        running = self._server.is_running
        self._syncing = True
        self.cb_enable.setChecked(running)
        self._syncing = False

        self.combo_scope.setEnabled(not running)
        self.spin_port.setEnabled(not running)
        self.btn_copy_code.setEnabled(running)
        self.btn_regen_code.setEnabled(running)
        self.btn_open_local.setEnabled(running)

        if running:
            self.lbl_pair_code.setText(self._server.pair_code)
            self.lbl_running_state.setText(f"● 服务已开启（端口 {self._server.port}）· 手机打开下方地址并输入配对码即可查看。")
            self.lbl_running_state.setStyleSheet(f"color:{T.JADE}; background: transparent;")
        else:
            self.lbl_pair_code.setText("------")
            self.lbl_running_state.setText("当前未开启 · 勾选上方开关即可启用，不会修改系统或上传任何信息。")
            self.lbl_running_state.setStyleSheet(f"color:{T.SILVER}; background: transparent;")

        self._refresh_device_count()
        self._rebuild_url_rows(running)

    def _set_qr_for_url(self, url: str, label: str = "") -> None:
        clean_url = str(url or "").strip()
        self._active_qr_url = clean_url
        if not clean_url:
            self.lbl_qr_image.clear()
            self.lbl_qr_image.setText("未开启")
            qr_idle_bg = T.NIGHT if T.is_light_theme() else "rgba(10, 15, 28, 190)"
            self.lbl_qr_image.setStyleSheet(
                f"background: {qr_idle_bg}; border: 1px solid {T.SILVER_LO}; "
                f"border-radius: 8px; color: {T.MIST};"
            )
            self.lbl_qr_target.setText("开启后可使用手机相机或微信扫右侧二维码直接打开网页。")
            self.lbl_qr_caption.setText("扫码打开查看页")
            return
        try:
            # 按整像素倍率生成标准 4 模块静区二维码（encode_qr_matrix 内部已缓存，不重复编码）
            mat = encode_qr_matrix(clean_url)
            border = 4
            total_modules = len(mat) + border * 2
            module_px = max(2, 140 // total_modules)
            bgr = render_qr_image(clean_url, module_px=module_px, border=border)
            h, w, _ch = bgr.shape
            rgb = bgr[:, :, ::-1].copy()
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg)
            self.lbl_qr_image.setText("")
            self.lbl_qr_image.setPixmap(pix)
            self.lbl_qr_image.setStyleSheet(
                f"background: #FFFFFF; border: 2px solid {T.GOLD}; border-radius: 8px;"
            )
            tag_seg = f"（{label}）" if label else ""
            self.lbl_qr_target.setText(f"右侧二维码对应：{clean_url}{tag_seg}\n手机扫码打开后，输入上方 6 位配对码即可查看。")
            self.lbl_qr_caption.setText("手机扫一扫打开")
        except Exception as exc:  # noqa: BLE001
            self.lbl_qr_image.clear()
            self.lbl_qr_image.setText("二维码生成失败")
            self.lbl_qr_target.setText(f"请手动复制下方访问地址：{exc}")

    def _rebuild_url_rows(self, running: bool) -> None:
        while self._url_layout.count():
            child = self._url_layout.takeAt(0)
            w = child.widget()
            if w is not None:
                w.deleteLater()
        if not running:
            self._set_qr_for_url("")
            self._url_layout.addWidget(_lbl("开启服务后将自动显示可用的局域网访问地址。", "sans", 8.6, T.MIST))
            return
        endpoints = self._server.access_endpoints()
        # 优先选择同 Wi-Fi 局域网地址（其次异地组网地址，最后本机预览）作为默认二维码
        preferred = next((e for e in endpoints if e.kind == "lan"), None) or next(
            (e for e in endpoints if e.kind == "vpn"), None
        ) or (endpoints[0] if endpoints else None)
        if preferred is not None:
            self._set_qr_for_url(preferred.url, preferred.label)
        else:
            self._set_qr_for_url("")

        for ep in endpoints:
            row_w = QWidget()
            row_w.setStyleSheet("background: transparent;")
            rl = QHBoxLayout(row_w)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(8)
            tag = _lbl(ep.label, "sans", 8.6, T.GOLD_HI if ep.kind == "lan" else T.SILVER)
            tag.setFixedWidth(182)
            edit = QLineEdit(ep.url)
            edit.setReadOnly(True)
            edit.setFont(font("mono", 8.6))
            btn_qr = GoldButton("切二维码", compact=True)
            btn_qr.setFixedWidth(74)
            btn_qr.setToolTip("将右侧二维码切换为此地址")
            btn_qr.clicked.connect(lambda _checked=False, u=ep.url, lb=ep.label: self._set_qr_for_url(u, lb))
            btn = GoldButton("复制地址", compact=True)
            btn.setFixedWidth(78)
            btn.clicked.connect(lambda _checked=False, u=ep.url: self._copy_text(u, "访问地址"))
            rl.addWidget(tag)
            rl.addWidget(edit, 1)
            if ep.kind != "local":
                rl.addWidget(btn_qr)
            rl.addWidget(btn)
            self._url_layout.addWidget(row_w)

    def _copy_text(self, text: str, label: str) -> None:
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        self.lbl_copy_tip.setText(f"已复制{label}到剪贴板。")

    def _copy_pair_code(self) -> None:
        if self._server.is_running:
            self._copy_text(self._server.pair_code, "6 位配对码")

    def _regen_pair_code(self) -> None:
        if not self._server.is_running:
            return
        code = self._server.regenerate_pair_code()
        self.lbl_pair_code.setText(code)
        self.lbl_copy_tip.setText("已生成新的 6 位配对码。")
        if self._on_status_changed is not None:
            self._on_status_changed()

    def _revoke_all(self) -> None:
        n = self._server.revoke_all_sessions()
        self._refresh_device_count()
        self.lbl_copy_tip.setText(f"已断开 {n} 台已连接设备，需重新输入配对码才能查看。")
        if self._on_log is not None:
            self._on_log(f"手机远程查看：已断开 {n} 台已连接设备。")

    def _open_local_browser(self) -> None:
        if self._server.is_running:
            QDesktopServices.openUrl(QUrl(f"http://127.0.0.1:{self._server.port}/"))

    def done(self, result: int) -> None:
        self._poll_timer.stop()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._poll_timer.stop()
        super().closeEvent(event)
