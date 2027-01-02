"""远程战报推送配置弹窗（液银古铜 / 液态玻璃风格，零自建服务器、密钥掩码保护）。

支持 6 类国内高可用直连渠道（Server酱 Turbo/3、PushPlus、Bark、飞书、钉钉、企业微信）
+ 通用自定义 Webhook；各渠道独立保存配置，支持勾选多个渠道并发推送与一键测试。
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTime, Signal
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QScrollArea,
    QStackedWidget,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from svhp.config import NOTIFIER_CONFIG_PATH
from svhp.gui import theme as T
from svhp.gui.dialogs import show_info, show_warning
from svhp.gui.prefs import load_app_icon
from svhp.gui.theme import font
from svhp.gui.widgets import Backdrop, DiamondCheck, GoldButton, OrnateCard, TitleBar
from svhp.notifier import (
    CHANNEL_DESCS,
    CHANNEL_IDS,
    CHANNEL_NAMES,
    CHANNEL_SPECS,
    DEFAULT_BARK_SERVER_URL,
    NotifierConfig,
    NotifyReport,
    TransportFn,
    build_test_message,
    load_notifier_config,
    save_notifier_config,
    send_notification,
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


def _link_hint(html_text: str) -> QLabel:
    """支持直接点击打开外部浏览器的鎏金超链接提示文案。"""
    lbl = _lbl(html_text, "sans", 8.4, T.MIST)
    lbl.setTextFormat(Qt.TextFormat.RichText)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
    lbl.setOpenExternalLinks(True)
    lbl.setWordWrap(True)
    return lbl


def _a(url: str, text: str) -> str:
    return f'<a href="{url}" style="color:{T.GOLD_HI}; text-decoration:underline;">{text}</a>'


def _parse_qtime(hm: str, fallback: QTime) -> QTime:
    parts = str(hm or "").split(":")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        hh, mm = int(parts[0]), int(parts[1])
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return QTime(hh, mm)
    return fallback


class _TestBridge(QObject):
    test_done = Signal(object)  # NotifyReport


class _SecretField(QWidget):
    """带显示/隐藏切换的密钥输入框（默认 Password 掩码模式）。"""

    def __init__(self, initial: str = "", placeholder: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background: transparent;")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.edit = QLineEdit(initial)
        self.edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit.setPlaceholderText(placeholder)
        self.edit.setFont(font("mono", 8.6))
        self.btn_toggle = GoldButton("显示", compact=True)
        self.btn_toggle.setFixedWidth(56)
        self.btn_toggle.clicked.connect(self._toggle_visible)
        lay.addWidget(self.edit, 1)
        lay.addWidget(self.btn_toggle)

    def _toggle_visible(self) -> None:
        is_hidden = self.edit.echoMode() == QLineEdit.EchoMode.Password
        self.edit.setEchoMode(QLineEdit.EchoMode.Normal if is_hidden else QLineEdit.EchoMode.Password)
        self.btn_toggle.setText("隐藏" if is_hidden else "显示")

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, val: str) -> None:  # noqa: N802
        self.edit.setText(str(val or ""))


class NotifierConfigDialog(QDialog):
    """远程战报推送多渠道配置弹窗。"""

    def __init__(
        self,
        *,
        config_path: Path = NOTIFIER_CONFIG_PATH,
        transport: TransportFn | None = None,
        on_saved: Callable[[NotifierConfig], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config_path = Path(config_path)
        self._transport = transport
        self._on_saved = on_saved
        self._on_log = on_log
        self._testing = False
        self._closed = False
        self._bridge = _TestBridge()
        self._bridge.test_done.connect(self._on_test_finished)

        self._initial_cfg = load_notifier_config(self._config_path)

        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle("SilverRoutine · 手机通知提醒设置")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setMinimumSize(720, 560)
        self.resize(780, 620)
        self.setStyleSheet(T.stylesheet())
        self.setWindowOpacity(0.96 if T.is_liquid_glass() else 1.0)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("SILVER ROUTINE  ·  REMOTE  NOTIFIER")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.reject)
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

        # 卡片一：全局触发与免打扰设置
        top_card = OrnateCard(notch=False, alpha=175, variant="gold")
        tl = QVBoxLayout(top_card)
        tl.setContentsMargins(18, 12, 18, 12)
        tl.setSpacing(8)
        tl.addWidget(_lbl("通知提醒设置（由本机直接发送，不经过第三方中转）", "serif", 11.0, T.GOLD_HI, bold=True))

        self.cb_enabled = DiamondCheck("开启手机通知提醒（关闭时不会发送任何网络消息）")
        self.cb_enabled.setChecked(self._initial_cfg.enabled)
        tl.addWidget(self.cb_enabled)

        ev_grid = QGridLayout()
        ev_grid.setHorizontalSpacing(18)
        ev_grid.setVerticalSpacing(6)
        self.cb_on_success = DiamondCheck("任务全部完成时发送总结")
        self.cb_on_success.setChecked(self._initial_cfg.on_success)
        self.cb_on_failure = DiamondCheck("异常中断时提醒（手动按 F8 停止除外）")
        self.cb_on_failure.setChecked(self._initial_cfg.on_failure)
        self.cb_on_stamina = DiamondCheck("精力快回满时提醒")
        self.cb_on_stamina.setChecked(self._initial_cfg.on_stamina_warn)
        self.cb_on_progress = DiamondCheck("实时进度播报（启动 / 进主界面 / 每步完成逐条发消息）")
        self.cb_on_progress.setToolTip("开启后每个关键节点都会发一条消息；若使用有每日条数上限的推送服务，请留意额度")
        self.cb_on_progress.setChecked(self._initial_cfg.on_progress)
        ev_grid.addWidget(self.cb_on_success, 0, 0)
        ev_grid.addWidget(self.cb_on_failure, 0, 1)
        ev_grid.addWidget(self.cb_on_stamina, 1, 0)
        ev_grid.addWidget(self.cb_on_progress, 1, 1)
        tl.addLayout(ev_grid)

        quiet_row = QHBoxLayout()
        quiet_row.setSpacing(10)
        self.cb_quiet = DiamondCheck("夜间静音时段")
        self.cb_quiet.setChecked(self._initial_cfg.quiet_hours_enabled)
        self.time_quiet_start = QTimeEdit(_parse_qtime(self._initial_cfg.quiet_start, QTime(23, 0)))
        self.time_quiet_start.setDisplayFormat("HH:mm")
        self.time_quiet_end = QTimeEdit(_parse_qtime(self._initial_cfg.quiet_end, QTime(7, 0)))
        self.time_quiet_end.setDisplayFormat("HH:mm")
        self.cb_quiet_allow_failure = DiamondCheck("静音期间仍接收异常中断提醒")
        self.cb_quiet_allow_failure.setChecked(self._initial_cfg.quiet_allow_failure)
        quiet_row.addWidget(self.cb_quiet)
        quiet_row.addWidget(self.time_quiet_start)
        quiet_row.addWidget(_lbl("至", "sans", 9.0, T.SILVER))
        quiet_row.addWidget(self.time_quiet_end)
        quiet_row.addSpacing(8)
        quiet_row.addWidget(self.cb_quiet_allow_failure)
        quiet_row.addStretch(1)
        tl.addLayout(quiet_row)

        privacy_note = _lbl(
            "隐私说明：通知密钥仅保存在本机，导出配置备份时默认不包含密钥，运行日志也会自动隐藏敏感信息。",
            "sans",
            8.4,
            T.MIST,
        )
        privacy_note.setWordWrap(True)
        tl.addWidget(privacy_note)
        bl.addWidget(top_card)

        # 卡片二：多渠道独立配置（左侧渠道列表，右侧表单）
        ch_card = OrnateCard(notch=False, alpha=170, variant="silver")
        cl = QVBoxLayout(ch_card)
        cl.setContentsMargins(18, 12, 18, 12)
        cl.setSpacing(8)
        cl.addWidget(_lbl("接收方式（可同时勾选多个，各自配置互不影响）", "serif", 10.8, T.GOLD_HI, bold=True))

        split_row = QHBoxLayout()
        split_row.setSpacing(14)

        self.channel_list = QListWidget()
        self.channel_list.setFixedWidth(196)
        self.channel_list.setMinimumHeight(252)
        self.channel_list.setMaximumHeight(272)
        list_bg = T.NAVY if T.is_light_theme() else "rgba(16, 22, 34, 175)"
        sel_bg = T.ROYAL if T.is_light_theme() else "rgba(196, 155, 86, 65)"
        self.channel_list.setStyleSheet(
            f"QListWidget {{ background: {list_bg}; border: 1px solid {T.SILVER_LO}; border-radius: 6px; padding: 3px; color: {T.IVORY}; }}"
            f"QListWidget::item {{ padding: 4px 6px; border-radius: 4px; }}"
            f"QListWidget::item:selected {{ background: {sel_bg}; color: {T.GOLD_HI}; }}"
        )
        self.channel_stack = QStackedWidget()
        self._channel_checks: dict[str, DiamondCheck] = {}
        self._channel_fields: dict[str, dict[str, QWidget]] = {}

        for idx, (cid, cname, _desc) in enumerate(CHANNEL_SPECS):
            cdata = self._initial_cfg.channels.get(cid, {})
            item = QListWidgetItem(self._format_channel_list_label(cid, bool(cdata.get("enabled"))))
            item.setData(Qt.ItemDataRole.UserRole, cid)
            self.channel_list.addItem(item)
            page = self._build_channel_form(cid, cdata)
            self.channel_stack.addWidget(page)
            if idx == 0:
                self.channel_list.setCurrentRow(0)

        self.channel_list.currentRowChanged.connect(self.channel_stack.setCurrentIndex)
        split_row.addWidget(self.channel_list)
        split_row.addWidget(self.channel_stack, 1)
        cl.addLayout(split_row)

        self.lbl_test_result = _lbl("在左侧选一种接收方式，勾选启用并填入密钥后，点下方「发送测试消息」即可确认手机能否收到。", "sans", 8.5, T.SILVER)
        self.lbl_test_result.setWordWrap(True)
        cl.addWidget(self.lbl_test_result)
        bl.addWidget(ch_card)

        bl.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        # 底部按钮栏
        footer = QWidget()
        footer.setStyleSheet("background: transparent;")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(20, 8, 20, 14)
        fl.setSpacing(10)
        self.btn_test = GoldButton("发送测试消息", compact=True)
        self.btn_test.setMinimumWidth(124)
        self.btn_test.clicked.connect(self.run_test_push)
        self.btn_cancel = GoldButton("取 消", compact=True)
        self.btn_cancel.setMinimumWidth(84)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_save = GoldButton("保存设置", primary=True, compact=True)
        self.btn_save.setMinimumWidth(116)
        self.btn_save.clicked.connect(self.save_and_accept)
        fl.addWidget(self.btn_test)
        fl.addStretch(1)
        fl.addWidget(self.btn_cancel)
        fl.addWidget(self.btn_save)
        outer.addWidget(footer)

    def _format_channel_list_label(self, cid: str, enabled: bool) -> str:
        mark = "● " if enabled else "○ "
        return f"{mark}{CHANNEL_NAMES[cid]}"

    def _sync_channel_list_marker(self, cid: str, enabled: bool) -> None:
        for row in range(self.channel_list.count()):
            it = self.channel_list.item(row)
            if it is not None and it.data(Qt.ItemDataRole.UserRole) == cid:
                it.setText(self._format_channel_list_label(cid, enabled))
                break

    def _build_channel_form(self, cid: str, cdata: dict) -> QWidget:
        panel = QWidget()
        panel.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(9)

        lay.addWidget(_lbl(CHANNEL_NAMES[cid], "serif", 10.6, T.GOLD_HI, bold=True))
        desc_lbl = _lbl(CHANNEL_DESCS[cid], "sans", 8.6, T.MIST)
        desc_lbl.setWordWrap(True)
        lay.addWidget(desc_lbl)

        cb_en = DiamondCheck(f"使用「{CHANNEL_NAMES[cid]}」接收通知")
        cb_en.setChecked(bool(cdata.get("enabled", False)))
        cb_en.toggled.connect(lambda checked, ch=cid: self._sync_channel_list_marker(ch, checked))
        self._channel_checks[cid] = cb_en
        lay.addWidget(cb_en)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        fields: dict[str, QWidget] = {}

        if cid == "serverchan":
            grid.addWidget(_lbl("SendKey", "sans", 9.0, T.IVORY), 0, 0)
            f_key = _SecretField(str(cdata.get("sendkey") or ""), "粘贴 Server酱提供的 SendKey（SCT 或 sctp 开头）")
            fields["sendkey"] = f_key
            grid.addWidget(f_key, 0, 1)
            hint = _link_hint(
                f"获取方式：点击前往 {_a('https://sct.ftqq.com/', 'sct.ftqq.com（Turbo 版）')} "
                f"或 {_a('https://sc3.ft07.com/', 'sc3.ft07.com（Server酱³）')} 微信扫码登录，复制 SendKey 填入即可。"
            )
            grid.addWidget(hint, 1, 0, 1, 2)

        elif cid == "pushplus":
            grid.addWidget(_lbl("Token", "sans", 9.0, T.IVORY), 0, 0)
            f_tok = _SecretField(str(cdata.get("token") or ""), "粘贴 PushPlus 个人中心提供的 Token")
            fields["token"] = f_tok
            grid.addWidget(f_tok, 0, 1)
            grid.addWidget(_lbl("群组编码（可选）", "sans", 9.0, T.IVORY), 1, 0)
            f_topic = QLineEdit(str(cdata.get("topic") or ""))
            f_topic.setPlaceholderText("发给自己请留空；发到群组时填写群组编码")
            fields["topic"] = f_topic
            grid.addWidget(f_topic, 1, 1)
            hint = _link_hint(
                f"获取方式：点击前往 {_a('https://www.pushplus.plus/', 'pushplus.plus 官网')} 微信扫码登录，复制个人 Token 填入即可。"
            )
            grid.addWidget(hint, 2, 0, 1, 2)

        elif cid == "bark":
            grid.addWidget(_lbl("设备 Key", "sans", 9.0, T.IVORY), 0, 0)
            f_dk = _SecretField(str(cdata.get("device_key") or ""), "粘贴 iPhone 上 Bark App 显示的设备 Key")
            fields["device_key"] = f_dk
            grid.addWidget(f_dk, 0, 1)
            grid.addWidget(_lbl("服务地址", "sans", 9.0, T.IVORY), 1, 0)
            f_srv = QLineEdit(str(cdata.get("server_url") or DEFAULT_BARK_SERVER_URL))
            f_srv.setPlaceholderText(DEFAULT_BARK_SERVER_URL)
            fields["server_url"] = f_srv
            grid.addWidget(f_srv, 1, 1)
            hint = _link_hint(
                f"获取方式：在 App Store 安装 Bark（{_a('https://bark.day.app/', '查看官方使用说明')}），打开 App 即可复制设备 Key；未自建服务保持默认地址即可。"
            )
            grid.addWidget(hint, 2, 0, 1, 2)

        elif cid == "feishu":
            grid.addWidget(_lbl("机器人地址", "sans", 9.0, T.IVORY), 0, 0)
            f_url = _SecretField(str(cdata.get("webhook_url") or ""), "https://open.feishu.cn/open-apis/bot/v2/hook/...")
            fields["webhook_url"] = f_url
            grid.addWidget(f_url, 0, 1)
            grid.addWidget(_lbl("签名密钥（可选）", "sans", 9.0, T.IVORY), 1, 0)
            f_sec = _SecretField(str(cdata.get("secret") or ""), "若机器人开启了“签名校验”请填写，否则留空")
            fields["secret"] = f_sec
            grid.addWidget(f_sec, 1, 1)
            hint = _link_hint(
                f"获取方式：在飞书群设置中添加「自定义机器人」，复制地址填入即可（{_a('https://open.feishu.cn/document/client-docs/bot-v3/add-custom-bot', '飞书官方配置指引')}）。"
            )
            grid.addWidget(hint, 2, 0, 1, 2)

        elif cid == "dingtalk":
            grid.addWidget(_lbl("机器人地址", "sans", 9.0, T.IVORY), 0, 0)
            f_url = _SecretField(str(cdata.get("webhook_url") or ""), "https://oapi.dingtalk.com/robot/send?access_token=...")
            fields["webhook_url"] = f_url
            grid.addWidget(f_url, 0, 1)
            grid.addWidget(_lbl("加签密钥（可选）", "sans", 9.0, T.IVORY), 1, 0)
            f_sec = _SecretField(str(cdata.get("secret") or ""), "SEC...（机器人勾选“加签”安全设置时填写，否则留空）")
            fields["secret"] = f_sec
            grid.addWidget(f_sec, 1, 1)
            hint = _link_hint(
                f"获取方式：在钉钉群设置中添加「自定义机器人」，推荐勾选「加签」并填入密钥（{_a('https://open.dingtalk.com/document/robots/custom-robot-access', '钉钉官方配置指引')}）。"
            )
            grid.addWidget(hint, 2, 0, 1, 2)

        elif cid == "wecom":
            grid.addWidget(_lbl("机器人地址", "sans", 9.0, T.IVORY), 0, 0)
            f_url = _SecretField(str(cdata.get("webhook_url") or ""), "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=...")
            fields["webhook_url"] = f_url
            grid.addWidget(f_url, 0, 1)
            hint = _link_hint(
                f"获取方式：在企业微信群中添加「群机器人」，复制生成的地址填入即可（{_a('https://developer.work.weixin.qq.com/document/path/91770', '企业微信官方配置指引')}）。"
            )
            grid.addWidget(hint, 1, 0, 1, 2)

        elif cid == "webhook":
            grid.addWidget(_lbl("接收地址", "sans", 9.0, T.IVORY), 0, 0)
            f_url = _SecretField(str(cdata.get("url") or ""), "https://example.com/hook")
            fields["url"] = f_url
            grid.addWidget(f_url, 0, 1)
            grid.addWidget(_lbl("附加请求头（可选）", "sans", 9.0, T.IVORY), 1, 0)
            f_hdr = QPlainTextEdit(str(cdata.get("headers_json") or ""))
            f_hdr.setMaximumHeight(64)
            f_hdr.setFont(font("mono", 8.4))
            f_hdr.setPlaceholderText('可选 JSON 对象，例如：{"Authorization": "Bearer 你的令牌"}')
            fields["headers_json"] = f_hdr
            grid.addWidget(f_hdr, 1, 1)
            hint = _lbl(
                "进阶选项：任务结束时以 JSON 发送 event、title、body、ok、elapsed_s、error_code 等字段。",
                "sans",
                8.2,
                T.MIST,
            )
            hint.setWordWrap(True)
            grid.addWidget(hint, 2, 0, 1, 2)

        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        lay.addStretch(1)
        self._channel_fields[cid] = fields
        return panel

    def build_config(self) -> NotifierConfig:
        channels: dict[str, dict[str, object]] = {}
        for cid in CHANNEL_IDS:
            entry: dict[str, object] = {"enabled": self._channel_checks[cid].isChecked()}
            for key, widget in self._channel_fields[cid].items():
                if isinstance(widget, _SecretField):
                    entry[key] = widget.text()
                elif isinstance(widget, QLineEdit):
                    entry[key] = widget.text().strip()
                elif isinstance(widget, QPlainTextEdit):
                    entry[key] = widget.toPlainText().strip()
            channels[cid] = entry

        qs = self.time_quiet_start.time()
        qe = self.time_quiet_end.time()
        return NotifierConfig(
            enabled=self.cb_enabled.isChecked(),
            on_success=self.cb_on_success.isChecked(),
            on_failure=self.cb_on_failure.isChecked(),
            on_stamina_warn=self.cb_on_stamina.isChecked(),
            on_progress=self.cb_on_progress.isChecked(),
            ignore_user_stop=True,
            quiet_hours_enabled=self.cb_quiet.isChecked(),
            quiet_start=f"{qs.hour():02d}:{qs.minute():02d}",
            quiet_end=f"{qe.hour():02d}:{qe.minute():02d}",
            quiet_allow_failure=self.cb_quiet_allow_failure.isChecked(),
            channels=channels,
        ).normalized()

    def run_test_push(self) -> NotifyReport | None:
        if self._testing:
            return None
        cfg = self.build_config()
        if not cfg.enabled_channel_ids():
            show_warning(self, "未勾选渠道", "请先在左侧选择渠道并勾选「启用该渠道」，再点击测试推送。")
            return None
        msg = build_test_message()
        if self._transport is not None:
            # 注入测试 transport 时同步执行，便于离线单测确定性验证
            report = send_notification(cfg, msg, transport=self._transport, max_retries=0)
            self._on_test_finished(report)
            return report

        self._testing = True
        self.btn_test.setEnabled(False)
        self.btn_test.setText("推送测试中…")
        self.lbl_test_result.setText("正在向已勾选渠道并发发送测试战报，请稍候…")
        self.lbl_test_result.setStyleSheet(f"color:{T.GOLD_HI}; background: transparent;")

        def _job() -> None:
            rep = send_notification(cfg, msg, transport=None, max_retries=0, total_deadline_s=7.5)
            self._bridge.test_done.emit(rep)

        threading.Thread(target=_job, name="svhp_notify_test", daemon=True).start()
        return None

    def _on_test_finished(self, report: NotifyReport) -> None:
        self._testing = False
        if self._closed or not self.isVisible() and self._transport is None:
            return
        self.btn_test.setEnabled(True)
        self.btn_test.setText("发送测试消息")
        lines = [
            f"{'✅' if r.ok else '❌'} {r.channel_name}：{r.detail}"
            for r in report.results
        ]
        summary = " ｜ ".join(lines) if lines else "未发送任何渠道。"
        self.lbl_test_result.setText(summary)
        color = T.JADE if report.all_ok else (T.AMBER if report.ok_count > 0 else T.CRIMSON)
        self.lbl_test_result.setStyleSheet(f"color:{color}; background: transparent;")
        if self._on_log is not None:
            self._on_log(f"远程推送测试结果：{summary}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closed = True
        super().closeEvent(event)

    def reject(self) -> None:
        self._closed = True
        super().reject()

    def accept(self) -> None:
        self._closed = True
        super().accept()

    def save_and_accept(self) -> None:
        cfg = self.build_config()
        try:
            save_notifier_config(cfg, self._config_path)
        except Exception as exc:  # noqa: BLE001
            show_warning(self, "保存失败", f"写入远程推送配置失败：{exc}")
            return
        if self._on_saved is not None:
            self._on_saved(cfg)
        if self._on_log is not None:
            self._on_log(f"已保存远程战报推送配置：{cfg.summary_text()}")
        self.accept()


def trigger_quick_test_push(
    parent: QWidget,
    *,
    config: NotifierConfig | None = None,
    config_path: Path = NOTIFIER_CONFIG_PATH,
    transport: TransportFn | None = None,
    on_log: Callable[[str], None] | None = None,
    on_done: Callable[[NotifyReport | None], None] | None = None,
) -> NotifyReport | None:
    """设置页「一键测试推送」快捷入口：真实网络走后台线程防 UI 卡顿，测试注入 transport 时同步返回。"""
    cfg = config.normalized() if config is not None else load_notifier_config(config_path)
    if not cfg.enabled_channel_ids():
        show_warning(parent, "尚未配置渠道", "请先点击「配置远程推送」，勾选并填写至少 1 个推送渠道。")
        if callable(on_done):
            try:
                on_done(None)
            except Exception:  # noqa: BLE001
                pass
        return None

    def _present(report: NotifyReport) -> None:
        lines = "\n".join(f"{'✅' if r.ok else '❌'} {r.channel_name}：{r.detail}" for r in report.results)
        if on_log is not None:
            on_log("远程推送一键测试：" + "；".join(f"{r.channel_name}={'成功' if r.ok else r.detail}" for r in report.results))
        if callable(on_done):
            try:
                on_done(report)
            except Exception:  # noqa: BLE001
                pass
        if report.all_ok:
            show_info(parent, "测试推送成功", f"已成功向 {report.ok_count} 个渠道发送测试战报：\n\n{lines}")
        else:
            show_warning(parent, "测试推送存在异常", f"成功 {report.ok_count}/{report.sent_count} 个渠道：\n\n{lines}")

    if transport is not None:
        rep = send_notification(cfg, build_test_message(), transport=transport, max_retries=0, total_deadline_s=7.5)
        _present(rep)
        return rep

    bridge = _TestBridge(parent)

    def _on_ready(rep: NotifyReport) -> None:
        try:
            _present(rep)
        finally:
            bridge.deleteLater()

    bridge.test_done.connect(_on_ready)
    if on_log is not None:
        on_log("正在后台并发发送远程推送测试战报，请稍候…")

    def _worker() -> None:
        rep = send_notification(cfg, build_test_message(), transport=None, max_retries=0, total_deadline_s=7.5)
        bridge.test_done.emit(rep)

    threading.Thread(target=_worker, name="svhp_quick_notify_test", daemon=True).start()
    return None
