"""图形启动器独立弹窗组件：免责声明弹窗与一键环境体检弹窗。"""

from __future__ import annotations

import html
import os
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QEasingCurve, QEvent, QObject, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from svhp import __version__
from svhp.config import APP_ROOT, DATA_DIR
from svhp.diagnostics import EnvCheckItem, format_environment_check_report
from svhp.gui import theme as T
from svhp.gui.prefs import load_app_icon
from svhp.gui.theme import font
from svhp.gui.widgets import Backdrop, GoldButton, OrnateCard, TitleBar, global_transition_style
from svhp.updater import (
    DownloadedUpdate,
    InstallMode,
    UpdateCancelledError,
    UpdateCheckResult,
    UpdateError,
    UpdateLaunchResult,
    UpdateManifest,
    download_update_package,
    fetch_expected_sha256,
    fetch_remote_mirrors,
    fetch_update_manifest,
    format_version_tag,
    install_mode_label,
    is_strongly_recommended_update,
    launch_update_handover,
    normalize_mirror_template,
    normalize_version_tag,
    read_local_runtime_meta,
    select_update_asset,
)

_DISCLAIMER_ITEMS: tuple[tuple[str, str], ...] = (
    (
        "开源免费 · 谨防受骗",
        "本软件（SilverRoutine）为开源免费项目，仅供技术学习与个人体验交流，严禁任何形式的倒卖、付费打包或有偿代挂。若你通过付费渠道购得本软件，请立即申请退款维权。",
    ),
    (
        "第三方工具 · 与官方无关",
        "本软件由开源社区独立开发，与《白银之城》游戏官方及开发商无任何隶属、合作或授权关系，亦不内置任何受版权保护的游戏原画或素材。",
    ),
    (
        "纯视觉模拟 · 坚守安全底线",
        "本软件仅读取屏幕图像并模拟正常人手键鼠操作，不读写内存、不注入进程、不修改网络封包、不绕过反作弊机制；严禁并硬拦截登录代填、验证码处理及一切充值/购买/消费行为。",
    ),
    (
        "账号风险 · 使用者自行承担",
        "游戏官方《用户协议》与公平运营声明通常禁止使用第三方自动化工具。本软件无法承诺 100% 账号安全，因使用本软件可能造成的警告、限制、封禁或其他损失，均由使用者自行承担，开发者不承担任何法律或连带责任。",
    ),
    (
        "按现状提供 · 随时 F8 急停",
        "本软件按「现状（AS-IS）」提供，不保证适配全部系统环境或游戏版本更新；运行期间随时可按 F8 或点击「停止」立即中止操作。",
    ),
)


class _DialogFadeInFilter(QObject):
    """弹窗首次显示时的轻量淡入动效（180ms OutCubic；低配/none/offscreen 自动瞬显）。"""

    def __init__(self, dialog: QDialog, target_opacity: float) -> None:
        super().__init__(dialog)
        self._dialog = dialog
        self._target = float(target_opacity)
        self._played = False
        self._anim: QVariantAnimation | None = None

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if event.type() != QEvent.Type.Show:
            return False
        dlg = getattr(self, "_dialog", None)
        if dlg is not None and watched is dlg and not getattr(self, "_played", True):
            self._played = True
            dlg.removeEventFilter(self)
            if (
                global_transition_style() == "none"
                or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
            ):
                dlg.setWindowOpacity(self._target)
            else:
                dlg.setWindowOpacity(0.0)
                anim = QVariantAnimation(dlg)
                anim.setDuration(180)
                anim.setStartValue(0.0)
                anim.setEndValue(self._target)
                anim.setEasingCurve(QEasingCurve.Type.OutCubic)
                anim.valueChanged.connect(lambda v: dlg.setWindowOpacity(float(v)))
                anim.start()
                self._anim = anim
        return False


def attach_dialog_fade_in(dialog: QDialog, *, target_opacity: float | None = None) -> None:
    """为自定义弹窗挂载轻量淡入动效，并自动匹配液态玻璃透明度。"""
    target = (0.96 if T.is_liquid_glass() else 1.0) if target_opacity is None else float(target_opacity)
    dialog.setWindowOpacity(target)
    if (
        global_transition_style() == "none"
        or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
    ):
        return
    flt = _DialogFadeInFilter(dialog, target)
    dialog.installEventFilter(flt)
    dialog._fade_in_filter = flt  # type: ignore[attr-defined]


def _label(
    text: str,
    kind: str,
    size: float,
    color: str,
    *,
    bold: bool = False,
    align=Qt.AlignmentFlag.AlignLeft,
) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(font(kind, size, bold=bold))
    lbl.setStyleSheet(f"color:{color}; background: transparent;")
    lbl.setAlignment(align)
    return lbl


class DisclaimerDialog(QDialog):
    """启动免责声明弹窗：与 SVHP 液银古铜 / 液态玻璃主题统一，支持勾选「我已知晓，不再弹出」。"""

    def __init__(self, *, skip_checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle("SilverRoutine · 使用前免责声明")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setFixedSize(650, 540)
        self.setStyleSheet(T.stylesheet())
        attach_dialog_fade_in(self)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)

        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("SILVER ROUTINE  ·  DISCLAIMER")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.reject)
        outer.addWidget(title_bar)

        body = QVBoxLayout()
        body.setContentsMargins(24, 16, 24, 20)
        body.setSpacing(12)

        hdr = QHBoxLayout()
        hdr.setSpacing(10)
        hdr.addWidget(_label("使用前必读 · 免责声明", "serif", 15.5, T.GOLD_HI, bold=True))
        hdr.addStretch(1)
        hdr.addWidget(_label("开源免费 · 风险自担", "sans", 8.8, T.AMBER, bold=True))
        body.addLayout(hdr)

        sub = _label(
            "欢迎使用《白银之城》纯视觉辅助软件 SilverRoutine。在继续使用前，请仔细阅读并确认以下条款：",
            "sans", 9.0, T.MIST,
        )
        sub.setWordWrap(True)
        body.addWidget(sub)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.viewport().setStyleSheet("background: transparent;")
        wrap = QWidget()
        wrap.setStyleSheet("background: transparent;")
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(0, 0, 2, 0)
        card = OrnateCard(notch=False, alpha=170, variant="silver")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(10)
        for idx, (head_txt, detail_txt) in enumerate(_DISCLAIMER_ITEMS, 1):
            item_lbl = _label(
                f'<span style="color:{T.GOLD_HI};font-weight:bold">{idx}. {html.escape(head_txt)}：</span>'
                f'<span style="color:{T.IVORY}">{html.escape(detail_txt)}</span>',
                "sans", 9.0, T.IVORY,
            )
            item_lbl.setTextFormat(Qt.TextFormat.RichText)
            item_lbl.setWordWrap(True)
            cl.addWidget(item_lbl)
        cl.addStretch(1)
        wl.addWidget(card)
        scroll.setWidget(wrap)
        body.addWidget(scroll, 1)

        self.chk_dont_show = QCheckBox("我已知晓上述免责声明并自愿承担风险，下次启动不再弹出")
        self.chk_dont_show.setChecked(bool(skip_checked))
        body.addWidget(self.chk_dont_show)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        self.btn_exit = GoldButton("退出程序", compact=False)
        self.btn_exit.setMinimumWidth(118)
        self.btn_exit.clicked.connect(self.reject)
        self.btn_accept = GoldButton("我已知晓，进入程序", primary=True)
        self.btn_accept.setMinimumWidth(188)
        self.btn_accept.clicked.connect(self.accept)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_exit)
        btn_row.addWidget(self.btn_accept)
        body.addLayout(btn_row)

        outer.addLayout(body, 1)

    @property
    def dont_show_again(self) -> bool:
        return bool(self.chk_dont_show.isChecked())


def build_environment_check_dialog(
    parent: QWidget,
    checked: Sequence[EnvCheckItem],
    *,
    on_open_error_codes: Callable[[], object],
    on_log: Callable[[str], None],
    on_fix_16_9: Callable[[], tuple[bool, str]] | None = None,
    on_recheck: Callable[[], object] | None = None,
) -> tuple[QDialog, str]:
    """构造一键环境体检结果弹窗，返回 (QDialog, 顶部结论文案)。"""
    items = list(checked)
    report_text = format_environment_check_report(items, app_version=__version__)

    dlg = QDialog(parent)
    dlg.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
    dlg.setModal(True)
    dlg.setWindowTitle(f"SilverRoutine · 一键环境体检 v{__version__}")
    app_icon = load_app_icon()
    if not app_icon.isNull():
        dlg.setWindowIcon(app_icon)
    dlg.setStyleSheet(T.stylesheet())
    attach_dialog_fade_in(dlg)

    root_lay = QVBoxLayout(dlg)
    root_lay.setContentsMargins(0, 0, 0, 0)
    bg = Backdrop()
    root_lay.addWidget(bg)
    outer = QVBoxLayout(bg)
    outer.setContentsMargins(1, 1, 1, 1)
    outer.setSpacing(0)

    title_bar = TitleBar("SILVER ROUTINE  ·  ENVIRONMENT CHECK")
    title_bar.btn_min.hide()
    title_bar.btn_close.clicked.connect(dlg.close)
    outer.addWidget(title_bar)

    vl = QVBoxLayout()
    vl.setContentsMargins(22, 16, 22, 18)
    vl.setSpacing(10)
    outer.addLayout(vl, 1)

    err_cnt = sum(1 for it in items if it.status == "error")
    warn_cnt = sum(1 for it in items if it.status == "warn")
    if err_cnt == 0 and warn_cnt == 0:
        hdr_txt, hdr_col = "✓ 全部体检项均通过，当前环境可直接运行。", T.JADE
    elif err_cnt == 0:
        hdr_txt, hdr_col = f"⚠ 检测到 {warn_cnt} 项提醒，建议按下方指引检查（仍可尝试运行）。", T.LOG_WARN
    else:
        hdr_txt, hdr_col = f"✕ 检测到 {err_cnt} 项异常、{warn_cnt} 项提醒，请先按错误码指引处理。", T.LOG_ERROR
    hdr = _label(hdr_txt, "serif", 11.2, hdr_col, bold=True)
    hdr.setWordWrap(True)
    vl.addWidget(hdr)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
    scroll.viewport().setStyleSheet("background: transparent;")
    body = QWidget()
    body.setStyleSheet("background: transparent;")
    bl = QVBoxLayout(body)
    bl.setContentsMargins(0, 0, 4, 0)
    bl.setSpacing(8)

    badge_map = {
        "ok": ("✓ 通过", T.JADE),
        "warn": ("⚠ 提醒", T.LOG_WARN),
        "error": ("✕ 异常", T.LOG_ERROR),
    }
    for it in items:
        card = OrnateCard(notch=False, alpha=170, variant="silver")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 10, 14, 10)
        cl.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(_label(it.name, "sans", 9.6, T.GOLD_HI, bold=True))
        if it.error_code:
            top.addWidget(_label(f"[{it.error_code}]", "mono", 9.0, T.LOG_WARN, bold=True))
        top.addStretch(1)
        b_txt, b_col = badge_map.get(it.status, (it.status, T.MIST))
        top.addWidget(_label(b_txt, "sans", 9.2, b_col, bold=True))
        cl.addLayout(top)
        lbl_sum = _label(it.summary, "sans", 9.0, T.IVORY)
        lbl_sum.setWordWrap(True)
        cl.addWidget(lbl_sum)
        if it.advice:
            lbl_adv = _label(f"建议：{it.advice}", "sans", 8.6, T.MIST)
            lbl_adv.setWordWrap(True)
            cl.addWidget(lbl_adv)
        bl.addWidget(card)
    bl.addStretch(1)
    scroll.setWidget(body)
    vl.addWidget(scroll, 1)

    btn_row = QHBoxLayout()
    btn_row.setSpacing(8)
    btn_copy = GoldButton("复制体检报告", compact=True)

    def _copy_report() -> None:
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(report_text)
        on_log("已复制脱敏环境体检报告到剪贴板。")

    btn_copy.clicked.connect(_copy_report)
    btn_doc = GoldButton("错误码速查", compact=True)
    btn_doc.clicked.connect(on_open_error_codes)
    btn_row.addWidget(btn_copy)
    btn_row.addWidget(btn_doc)
    if on_fix_16_9 is not None and any(it.error_code == "SR-1003" for it in items):
        btn_fix_16_9 = GoldButton("一键调整为 16:9", primary=True, compact=True)
        btn_fix_16_9.setToolTip("使用标准窗口尺寸接口将游戏调整为最适配当前屏幕的 16:9 窗口并重新体检")

        def _fix_and_recheck() -> None:
            ok_fix, msg_fix = on_fix_16_9()
            if ok_fix:
                if on_recheck is not None:
                    on_recheck()
            else:
                show_info(dlg, "调整未完全生效", msg_fix)

        btn_fix_16_9.clicked.connect(_fix_and_recheck)
        btn_row.addWidget(btn_fix_16_9)
    btn_row.addStretch(1)
    btn_close = GoldButton("关 闭", compact=True)
    btn_close.setMinimumWidth(92)
    btn_close.clicked.connect(dlg.close)
    btn_row.addWidget(btn_close)
    vl.addLayout(btn_row)

    dlg.resize(590, 520)
    return dlg, hdr_txt


def _tone_style(tone: str) -> tuple[str, str, str, str]:
    styles = {
        "info": ("◆", T.GOLD_HI, "SILVER ROUTINE  ·  NOTICE", "silver"),
        "warning": ("!", T.AMBER, "SILVER ROUTINE  ·  WARNING", "gold"),
        "question": ("?", T.GOLD_HI, "SILVER ROUTINE  ·  CONFIRM", "gold"),
        "danger": ("!", T.CRIMSON, "SILVER ROUTINE  ·  CONFIRM", "gold"),
    }
    return styles.get(tone, styles["info"])


class StyledMessageDialog(QDialog):
    """与本体视觉 100% 统一的无边框液银鎏金 / 液态玻璃消息与确认弹窗（彻底替代原生 QMessageBox）。"""

    def __init__(
        self,
        title: str,
        message: str,
        *,
        tone: str = "info",
        choices: Sequence[tuple[str, str, bool]] = (("ok", "知道了", True),),
        default_key: str | None = None,
        cancel_key: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.selected_key: str | None = cancel_key
        self._cancel_key = cancel_key
        glyph, accent, bar_title, card_variant = _tone_style(tone)

        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle(f"SilverRoutine · {title}")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setStyleSheet(T.stylesheet())
        attach_dialog_fade_in(self)
        self.setMinimumWidth(440)
        self.setMaximumWidth(560)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar(bar_title)
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.reject)
        outer.addWidget(title_bar)

        body = QVBoxLayout()
        body.setContentsMargins(20, 16, 20, 18)
        body.setSpacing(14)

        card = OrnateCard(notch=False, alpha=178, variant=card_variant)
        cl = QHBoxLayout(card)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(14)

        badge = QLabel(glyph)
        badge.setFixedSize(36, 36)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFont(font("serif", 15.0, bold=True))
        badge_bg = T.NAVY if T.is_light_theme() else "rgba(14, 22, 44, 190)"
        badge.setStyleSheet(
            f"QLabel {{ color: {accent}; background: {badge_bg};"
            f" border: 1.5px solid {accent}; border-radius: 18px; }}"
        )
        cl.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)

        txt_col = QVBoxLayout()
        txt_col.setSpacing(7)
        self.lbl_title = _label(title, "serif", 12.2, T.GOLD_HI if tone != "danger" else T.LOG_ERROR, bold=True)
        self.lbl_title.setWordWrap(True)
        txt_col.addWidget(self.lbl_title)

        self.lbl_message = _label(message, "sans", 9.3, T.IVORY)
        self.lbl_message.setWordWrap(True)
        self.lbl_message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        txt_col.addWidget(self.lbl_message)
        cl.addLayout(txt_col, 1)
        body.addWidget(card)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch(1)
        self.choice_buttons: dict[str, GoldButton] = {}
        focus_btn: GoldButton | None = None
        for key, label, is_primary in choices:
            btn = GoldButton(label, primary=bool(is_primary), compact=True)
            btn.setMinimumWidth(max(88, min(196, len(label) * 14 + 34)))
            btn.clicked.connect(lambda _c=False, k=key: self._choose(k))
            btn_row.addWidget(btn)
            self.choice_buttons[key] = btn
            if default_key is not None and key == default_key:
                focus_btn = btn
            elif focus_btn is None and is_primary:
                focus_btn = btn
        if focus_btn is not None:
            focus_btn.setFocus()
        body.addLayout(btn_row)

        outer.addLayout(body)
        self.adjustSize()

    def _choose(self, key: str) -> None:
        self.selected_key = key
        if self._cancel_key is not None and key == self._cancel_key:
            self.reject()
        else:
            self.accept()

    def reject(self) -> None:
        self.selected_key = self._cancel_key
        super().reject()

    @classmethod
    def info(cls, parent: QWidget | None, title: str, message: str, *, ok_text: str = "知道了") -> None:
        dlg = cls(title, message, tone="info", choices=(("ok", ok_text, True),), default_key="ok", cancel_key="ok", parent=parent)
        dlg.exec()

    @classmethod
    def warning(cls, parent: QWidget | None, title: str, message: str, *, ok_text: str = "我知道了") -> None:
        dlg = cls(title, message, tone="warning", choices=(("ok", ok_text, True),), default_key="ok", cancel_key="ok", parent=parent)
        dlg.exec()

    @classmethod
    def confirm(
        cls,
        parent: QWidget | None,
        title: str,
        message: str,
        *,
        ok_text: str = "确 定",
        cancel_text: str = "取 消",
        tone: str = "question",
        default_cancel: bool = True,
    ) -> bool:
        dlg = cls(
            title,
            message,
            tone=tone,
            choices=(("cancel", cancel_text, False), ("ok", ok_text, True)),
            default_key="cancel" if default_cancel else "ok",
            cancel_key="cancel",
            parent=parent,
        )
        return dlg.exec() == int(QDialog.DialogCode.Accepted) and dlg.selected_key == "ok"

    @classmethod
    def choose(
        cls,
        parent: QWidget | None,
        title: str,
        message: str,
        choices: Sequence[tuple[str, str, bool]],
        *,
        tone: str = "question",
        default_key: str | None = None,
        cancel_key: str | None = "cancel",
    ) -> str | None:
        dlg = cls(
            title,
            message,
            tone=tone,
            choices=choices,
            default_key=default_key,
            cancel_key=cancel_key,
            parent=parent,
        )
        dlg.exec()
        return dlg.selected_key


def show_info(parent: QWidget | None, title: str, message: str, *, ok_text: str = "知道了") -> None:
    StyledMessageDialog.info(parent, title, message, ok_text=ok_text)


def show_warning(parent: QWidget | None, title: str, message: str, *, ok_text: str = "我知道了") -> None:
    StyledMessageDialog.warning(parent, title, message, ok_text=ok_text)


def show_confirm(
    parent: QWidget | None,
    title: str,
    message: str,
    *,
    ok_text: str = "确 定",
    cancel_text: str = "取 消",
    tone: str = "question",
    default_cancel: bool = True,
) -> bool:
    return StyledMessageDialog.confirm(
        parent,
        title,
        message,
        ok_text=ok_text,
        cancel_text=cancel_text,
        tone=tone,
        default_cancel=default_cancel,
    )


def show_choice(
    parent: QWidget | None,
    title: str,
    message: str,
    choices: Sequence[tuple[str, str, bool]],
    *,
    tone: str = "question",
    default_key: str | None = None,
    cancel_key: str | None = "cancel",
) -> str | None:
    return StyledMessageDialog.choose(
        parent,
        title,
        message,
        choices,
        tone=tone,
        default_key=default_key,
        cancel_key=cancel_key,
    )


class PromptTextDialog(QDialog):
    """无边框液银鎏金风格单行文本输入弹窗（与本体完全一致，替代原生 QInputDialog）。"""

    def __init__(
        self,
        title: str,
        prompt: str,
        *,
        default_text: str = "",
        placeholder: str = "",
        ok_text: str = "保 存",
        cancel_text: str = "取 消",
        max_length: int = 32,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle(f"SilverRoutine · {title}")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setStyleSheet(T.stylesheet())
        attach_dialog_fade_in(self)
        self.setFixedWidth(460)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("SILVER ROUTINE  ·  INPUT")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.reject)
        outer.addWidget(title_bar)

        vl = QVBoxLayout()
        vl.setContentsMargins(20, 16, 20, 18)
        vl.setSpacing(12)
        outer.addLayout(vl)

        card = OrnateCard(notch=False, alpha=185, variant="gold")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(10)

        lbl_title = _label(title, "serif", 11.8, T.GOLD_HI, bold=True)
        cl.addWidget(lbl_title)

        lbl_prompt = _label(prompt, "sans", 9.0, T.IVORY)
        lbl_prompt.setWordWrap(True)
        cl.addWidget(lbl_prompt)

        self.edit = QLineEdit()
        self.edit.setMaxLength(max(1, int(max_length)))
        self.edit.setText(str(default_text or ""))
        if placeholder:
            self.edit.setPlaceholderText(placeholder)
        self.edit.selectAll()
        self.edit.returnPressed.connect(self.accept)
        cl.addWidget(self.edit)
        vl.addWidget(card)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch(1)
        self.btn_cancel = GoldButton(cancel_text, compact=True)
        self.btn_cancel.setMinimumWidth(92)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_ok = GoldButton(ok_text, primary=True, compact=True)
        self.btn_ok.setMinimumWidth(104)
        self.btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_ok)
        vl.addLayout(btn_row)

        self.edit.setFocus()

    @property
    def value(self) -> str:
        return self.edit.text().strip()

    @classmethod
    def get_text(
        cls,
        parent: QWidget | None,
        title: str,
        prompt: str,
        *,
        default_text: str = "",
        placeholder: str = "",
        ok_text: str = "保 存",
        cancel_text: str = "取 消",
        max_length: int = 32,
    ) -> tuple[str, bool]:
        dlg = cls(
            title,
            prompt,
            default_text=default_text,
            placeholder=placeholder,
            ok_text=ok_text,
            cancel_text=cancel_text,
            max_length=max_length,
            parent=parent,
        )
        ok = dlg.exec() == int(QDialog.DialogCode.Accepted)
        return dlg.value, ok


def _format_bytes(num_bytes: int) -> str:
    val = float(max(0, int(num_bytes)))
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} GB"


class _UpdateDialogBridge(QObject):
    stage_changed = Signal(str, str)  # (text, color)
    progress_changed = Signal(int, int, float)  # (downloaded, total, speed_bps)
    succeeded = Signal(object)  # UpdateLaunchResult
    failed = Signal(str, bool)  # (message, is_cancelled)


class UpdateDownloadDialog(QDialog):
    """软件内校验下载与覆盖安装弹窗（支持轻量补丁秒更、多源断点续传、取消与手动兜底）。"""

    def __init__(
        self,
        result: UpdateCheckResult,
        *,
        install_mode: InstallMode,
        app_root: Path = APP_ROOT,
        data_dir: Path = DATA_DIR,
        custom_mirror: str = "",
        on_open_release: Callable[[], object] | None = None,
        on_open_folder: Callable[[Path], object] | None = None,
        on_log: Callable[[str], None] | None = None,
        on_ready_to_quit: Callable[[], None] | None = None,
        fetch_manifest_fn: Callable[..., UpdateManifest | None] = fetch_update_manifest,
        fetch_mirrors_fn: Callable[..., tuple[str, ...]] = fetch_remote_mirrors,
        fetch_sha256_fn: Callable[..., str] = fetch_expected_sha256,
        download_fn: Callable[..., DownloadedUpdate] = download_update_package,
        launch_fn: Callable[..., UpdateLaunchResult] = launch_update_handover,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._result = result
        self._install_mode: InstallMode = install_mode
        self._app_root = Path(app_root)
        self._data_dir = Path(data_dir)
        self._custom_mirror = normalize_mirror_template(custom_mirror)
        self._on_open_release = on_open_release
        self._on_open_folder = on_open_folder
        self._on_log = on_log
        self._on_ready_to_quit = on_ready_to_quit
        self._fetch_manifest_fn = fetch_manifest_fn
        self._fetch_mirrors_fn = fetch_mirrors_fn
        self._fetch_sha256_fn = fetch_sha256_fn
        self._download_fn = download_fn
        self._launch_fn = launch_fn

        self._local_runtime_hash = read_local_runtime_meta(self._app_root).runtime_hash
        self._asset = select_update_asset(
            result,
            install_mode,
            local_runtime_hash=self._local_runtime_hash,
        )
        ver_clean = normalize_version_tag(result.latest_version) or "latest"
        self._download_dir = self._app_root / ".tmp" / "update" / f"v{ver_clean}"
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._running = False
        self._handover_done = False
        self._active_source_label = ""

        self._bridge = _UpdateDialogBridge(self)
        self._bridge.stage_changed.connect(self._on_stage_changed)
        self._bridge.progress_changed.connect(self._on_progress_changed)
        self._bridge.succeeded.connect(self._on_update_succeeded)
        self._bridge.failed.connect(self._on_update_failed)

        tag_disp = format_version_tag(result.latest_version) or result.latest_version or "最新版"
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle(f"SilverRoutine · 软件更新 {tag_disp}")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setFixedSize(620, 490)
        self.setStyleSheet(T.stylesheet())
        attach_dialog_fade_in(self)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)

        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("SILVER ROUTINE  ·  IN-APP UPDATE")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self._on_close_clicked)
        outer.addWidget(title_bar)

        body = QVBoxLayout()
        body.setContentsMargins(24, 16, 24, 20)
        body.setSpacing(12)

        hdr = QHBoxLayout()
        hdr.setSpacing(10)
        hdr.addWidget(_label(f"发现新版本 {tag_disp}", "serif", 15.0, T.GOLD_HI, bold=True))
        hdr.addStretch(1)
        cur_disp = format_version_tag(result.current_version or __version__)
        hdr.addWidget(_label(f"{cur_disp}  →  {tag_disp}", "mono", 9.6, T.SILVER, bold=True))
        body.addLayout(hdr)

        mode_hint = install_mode_label(install_mode)
        asset_txt = f" · 目标文件：{self._asset.name}" if self._asset is not None else ""
        if self._asset is not None and self._asset.size > 0:
            asset_txt += f"（约 {_format_bytes(self._asset.size)}）"
        self.lbl_mode = _label(f"当前运行形态：{mode_hint}{asset_txt}", "sans", 8.8, T.MIST)
        self.lbl_mode.setWordWrap(True)
        body.addWidget(self.lbl_mode)

        if is_strongly_recommended_update(result):
            min_disp = format_version_tag(result.min_recommended_version) or tag_disp
            lbl_strong = _label(
                f"⚠ 重要修复提醒：此版本修复了关键问题（建议最低版本 {min_disp}），强烈建议立即更新。",
                "sans",
                8.9,
                T.AMBER,
                bold=True,
            )
            lbl_strong.setWordWrap(True)
            body.addWidget(lbl_strong)

        notes_card = OrnateCard(notch=False, alpha=170, variant="silver")
        nl = QVBoxLayout(notes_card)
        nl.setContentsMargins(16, 12, 16, 12)
        nl.setSpacing(6)
        nl.addWidget(_label("版本更新说明", "sans", 9.2, T.GOLD_HI, bold=True))
        self.txt_notes = QTextEdit()
        self.txt_notes.setReadOnly(True)
        self.txt_notes.setStyleSheet(
            f"QTextEdit {{ background: transparent; border: none; color: {T.IVORY}; font-size: 12px; }}"
        )
        notes_text = (result.body or result.summary or "").strip()
        if not notes_text:
            notes_text = "本次更新包含功能改进与稳定性优化，可点击「GitHub 发布页」查看完整说明。"
        self.txt_notes.setPlainText(notes_text)
        nl.addWidget(self.txt_notes, 1)
        body.addWidget(notes_card, 1)

        prog_card = OrnateCard(notch=False, alpha=175, variant="gold")
        pl = QVBoxLayout(prog_card)
        pl.setContentsMargins(16, 10, 16, 12)
        pl.setSpacing(6)
        if self._can_in_app_update():
            init_status = "就绪：点击「立即下载并更新」后，将自动核对官方 SHA-256 校验值并在覆盖前备份 data/ 配置。"
            init_color = T.IVORY
        else:
            init_status = "当前为源码运行模式，不执行本地文件覆盖；请使用 git pull 或前往 GitHub 发布页获取新版。"
            init_color = T.AMBER
        self.lbl_status = _label(init_status, "sans", 8.8, init_color)
        self.lbl_status.setWordWrap(True)
        pl.addWidget(self.lbl_status)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setFixedHeight(16)
        pb_bg = T.NIGHT if T.is_light_theme() else "rgba(12, 18, 34, 180)"
        pb_border = T.SILVER_LO if T.is_light_theme() else "rgba(214, 178, 106, 95)"
        self.progress_bar.setStyleSheet(
            f"QProgressBar {{ background: {pb_bg}; border: 1px solid {pb_border};"
            f" border-radius: 4px; color: {T.IVORY}; text-align: center; font-size: 10px; }}"
            f"QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0,"
            f" stop:0 {T.GOLD_LO}, stop:1 {T.GOLD}); border-radius: 3px; }}"
        )
        pl.addWidget(self.progress_bar)
        body.addWidget(prog_card)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.btn_release = GoldButton("GitHub 发布页", compact=True)
        self.btn_release.setMinimumWidth(116)
        self.btn_release.clicked.connect(self._handle_open_release)
        self.btn_open_dir = GoldButton("打开下载目录", compact=True)
        self.btn_open_dir.setMinimumWidth(108)
        self.btn_open_dir.clicked.connect(self._handle_open_folder)
        self.btn_open_dir.setVisible(False)
        btn_row.addWidget(self.btn_release)
        btn_row.addWidget(self.btn_open_dir)
        btn_row.addStretch(1)

        self.btn_close = GoldButton("稍后再说", compact=True)
        self.btn_close.setMinimumWidth(92)
        self.btn_close.clicked.connect(self._on_close_clicked)
        btn_row.addWidget(self.btn_close)

        self.btn_action = GoldButton("立即下载并更新", primary=True, compact=False)
        self.btn_action.setMinimumWidth(156)
        self.btn_action.clicked.connect(self._on_action_clicked)
        if not self._can_in_app_update():
            self.btn_action.setVisible(False)
        btn_row.addWidget(self.btn_action)
        body.addLayout(btn_row)

        outer.addLayout(body, 1)

    def _can_in_app_update(self) -> bool:
        return self._install_mode in ("installer", "portable") and self._asset is not None

    def _log(self, msg: str) -> None:
        if self._on_log is not None:
            try:
                self._on_log(msg)
            except Exception:
                pass

    def _handle_open_release(self) -> None:
        if self._on_open_release is not None:
            self._on_open_release()

    def _handle_open_folder(self) -> None:
        if self._on_open_folder is not None:
            self._on_open_folder(self._download_dir)

    def _on_action_clicked(self) -> None:
        if self._running:
            self._cancel_event.set()
            self.btn_action.setEnabled(False)
            self._set_status("正在取消下载，请稍候…", T.AMBER)
            return
        self.start_update()

    def _on_close_clicked(self) -> None:
        if self._running:
            self._cancel_event.set()
        self.reject()

    def _set_status(self, text: str, color: str) -> None:
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color:{color}; background: transparent;")

    def start_update(self) -> bool:
        """在后台守护线程执行：同步镜像/清单（含轻量补丁智能匹配与可选验签）→ 断点续传下载 → SHA-256 强校验 → 自动备份并应用。"""
        if self._running or not self._can_in_app_update() or self._asset is None:
            return False
        self._running = True
        self._cancel_event.clear()
        self._active_source_label = ""
        self.btn_action.setText("取消下载")
        self.btn_action.setEnabled(True)
        self.btn_close.setEnabled(False)
        self.btn_open_dir.setVisible(False)
        self.progress_bar.setRange(0, 0)
        self._set_status("步骤 1/3：正在获取更新清单、加速节点与官方 SHA-256 校验值…", T.SILVER)
        self._log(f"开始软件内更新至 {self._result.latest_version}（模式：{self._install_mode}）")

        initial_asset = self._asset

        def _worker() -> None:
            try:
                # 1) 汇总动态下发的镜像加速源（支持 site/version.json 随时热更节点）
                mirrors_list: list[str] = list(self._result.mirrors)
                if not mirrors_list:
                    try:
                        mirrors_list.extend(self._fetch_mirrors_fn(self._result.current_version or __version__))
                    except Exception:  # noqa: BLE001
                        pass

                # 2) 拉取官方清单（若客户端已内置公钥则强制 Ed25519 验签）
                manifest = self._fetch_manifest_fn(
                    self._result,
                    mirrors=tuple(mirrors_list),
                    custom_mirror=self._custom_mirror,
                )
                if manifest is not None:
                    for m in manifest.mirrors:
                        if m not in mirrors_list:
                            mirrors_list.append(m)

                # 3) 结合清单与本地运行时指纹，智能决定走 <1MB 轻量补丁还是完整包
                merged_result = self._result
                if manifest is not None and manifest.assets:
                    merged_result = UpdateCheckResult(
                        ok=self._result.ok,
                        current_version=self._result.current_version,
                        latest_version=self._result.latest_version,
                        has_update=self._result.has_update,
                        release_url=self._result.release_url,
                        summary=self._result.summary,
                        source=self._result.source,
                        body=self._result.body,
                        assets=manifest.assets,
                        checksums_url=self._result.checksums_url,
                        mirrors=tuple(mirrors_list),
                        runtime_hash=manifest.runtime_hash or self._result.runtime_hash,
                        manifest_url=self._result.manifest_url,
                        min_recommended_version=(
                            manifest.min_recommended_version or self._result.min_recommended_version
                        ),
                    )
                asset = (
                    select_update_asset(
                        merged_result,
                        self._install_mode,
                        local_runtime_hash=self._local_runtime_hash,
                        remote_runtime_hash=(manifest.runtime_hash if manifest is not None else merged_result.runtime_hash),
                    )
                    or initial_asset
                )
                self._asset = asset
                if self._cancel_event.is_set():
                    raise UpdateCancelledError("已取消更新下载。")

                expected_sha = self._fetch_sha256_fn(
                    merged_result,
                    asset,
                    mirrors=tuple(mirrors_list),
                    custom_mirror=self._custom_mirror,
                    manifest=manifest,
                )
                if self._cancel_event.is_set():
                    raise UpdateCancelledError("已取消更新下载。")

                patch_hint = "（命中轻量代码补丁，秒级更新）" if asset.kind == "patch" else ""
                self._bridge.stage_changed.emit(f"步骤 2/3：正在下载 {asset.name}{patch_hint}…", T.IVORY)

                def _on_source(src_label: str) -> None:
                    self._active_source_label = src_label
                    self._bridge.stage_changed.emit(
                        f"步骤 2/3：正在通过「{src_label}」下载 {asset.name}{patch_hint}…",
                        T.IVORY,
                    )

                downloaded = self._download_fn(
                    asset,
                    self._download_dir,
                    expected_sha256=expected_sha,
                    current_version=self._result.current_version or __version__,
                    tag=self._result.latest_version,
                    mirrors=tuple(mirrors_list),
                    custom_mirror=self._custom_mirror,
                    cancel_event=self._cancel_event,
                    on_progress=lambda dl, total, spd: self._bridge.progress_changed.emit(int(dl), int(total), float(spd)),
                    on_source=_on_source,
                )
                cache_note = "（已复用本地校验通过的缓存文件）" if downloaded.reused_cache else ""
                apply_note = "应用轻量代码补丁并重启" if asset.kind == "patch" else "启动覆盖安装"
                self._bridge.stage_changed.emit(
                    f"步骤 3/3：SHA-256 校验通过{cache_note}，正在备份配置并{apply_note}…",
                    T.JADE,
                )
                launch_res = self._launch_fn(
                    downloaded,
                    mode=self._install_mode,
                    app_root=self._app_root,
                    data_dir=self._data_dir,
                    current_version=self._result.current_version or __version__,
                )
                self._bridge.succeeded.emit(launch_res)
            except UpdateCancelledError as exc:
                self._bridge.failed.emit(str(exc), True)
            except UpdateError as exc:
                self._bridge.failed.emit(str(exc), False)
            except Exception as exc:  # noqa: BLE001
                self._bridge.failed.emit(f"更新过程发生未预期异常：{exc}", False)

        self._worker = threading.Thread(target=_worker, name="svhp-inapp-update", daemon=True)
        self._worker.start()
        return True

    def _on_stage_changed(self, text: str, color: str) -> None:
        self._set_status(text, color)

    def _on_progress_changed(self, downloaded: int, total: int, speed_bps: float) -> None:
        src_prefix = f"「{self._active_source_label}」" if self._active_source_label else ""
        if total > 0:
            if self.progress_bar.maximum() == 0:
                self.progress_bar.setRange(0, 100)
            pct = max(0, min(100, int(downloaded * 100 / total)))
            self.progress_bar.setValue(pct)
            spd_txt = f" · {_format_bytes(int(speed_bps))}/s" if speed_bps > 0 else ""
            self._set_status(
                f"步骤 2/3：{src_prefix}正在下载 {_format_bytes(downloaded)} / {_format_bytes(total)}（{pct}%{spd_txt}）",
                T.IVORY,
            )
        else:
            if self.progress_bar.maximum() != 0:
                self.progress_bar.setRange(0, 0)
            spd_txt = f" · {_format_bytes(int(speed_bps))}/s" if speed_bps > 0 else ""
            self._set_status(f"步骤 2/3：{src_prefix}已下载 {_format_bytes(downloaded)}{spd_txt}", T.IVORY)

    def _on_update_succeeded(self, launch_res: UpdateLaunchResult) -> None:
        self._running = False
        self._handover_done = True
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.btn_action.setEnabled(False)
        self.btn_close.setEnabled(False)
        backup_note = f"（配置已自动备份至 {launch_res.backup_path.name}）" if launch_res.backup_path else ""
        action_word = "轻量补丁已就绪" if launch_res.applied_patch else "更新程序已就绪"
        self._set_status(f"✓ {action_word}{backup_note}，软件即将关闭并自动重启…", T.JADE)
        self._log(f"{action_word}（mode={launch_res.mode}, patch={launch_res.applied_patch}）{backup_note}，主程序准备平滑退出。")

        def _finish_and_quit() -> None:
            self.accept()
            if self._on_ready_to_quit is not None:
                self._on_ready_to_quit()

        QTimer.singleShot(350, _finish_and_quit)

    def _on_update_failed(self, message: str, is_cancelled: bool) -> None:
        self._running = False
        self.progress_bar.setRange(0, 100)
        if is_cancelled:
            self.progress_bar.setValue(0)
            self._set_status(message or "已取消更新下载。", T.AMBER)
        else:
            self._set_status(f"✕ {message}（可重试或点击「GitHub 发布页」手动下载）", T.LOG_ERROR)
            self._log(f"软件内更新未完成：{message}")
        self.btn_action.setText("重试更新" if not is_cancelled else "立即下载并更新")
        self.btn_action.setEnabled(True)
        self.btn_close.setEnabled(True)
        if self._download_dir.is_dir():
            self.btn_open_dir.setVisible(True)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._running:
            self._cancel_event.set()
        super().closeEvent(event)


class WeeklyScheduleDialog(QDialog):
    """周一~周日历练排班预设映射配置弹窗（与主界面液银古铜 / 液态玻璃主题统一）。"""

    def __init__(
        self,
        *,
        preset_names: Sequence[str],
        weekly_map: dict[str, str],
        reset_hour: int = 4,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        from svhp.tasks.stamina_data import (
            WEEKDAY_CODES,
            WEEKDAY_LABELS_ZH,
            normalize_daily_reset_hour,
            normalize_weekly_preset_map,
            resolve_logical_weekday,
        )

        self._preset_names = [str(n).strip() for n in preset_names if str(n).strip()]
        self._initial_map = normalize_weekly_preset_map(weekly_map)
        self._reset_hour = normalize_daily_reset_hour(reset_hour)
        self._today_code = resolve_logical_weekday(reset_hour=self._reset_hour)

        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle("SilverRoutine · 周历自动排班映射")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setStyleSheet(T.stylesheet())
        attach_dialog_fade_in(self)
        self.setFixedWidth(520)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("SILVER ROUTINE  ·  WEEKLY  SCHEDULE")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.reject)
        outer.addWidget(title_bar)

        vl = QVBoxLayout()
        vl.setContentsMargins(20, 14, 20, 16)
        vl.setSpacing(12)
        outer.addLayout(vl)

        card = OrnateCard(notch=False, alpha=182, variant="gold")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(10)

        cl.addWidget(_label("周一～周日自动排班对应表", "serif", 11.4, T.GOLD_HI, bold=True))
        today_zh = WEEKDAY_LABELS_ZH.get(self._today_code, self._today_code)
        tip = _label(
            f"按每天 {self._reset_hour:02d}:00 刷新计算，今天归属「{today_zh}」。"
            "未指定预设的星期会沿用当前手动排班；如果对应预设之后被删除，也会自动回到手动排班。",
            "sans",
            8.6,
            T.SILVER,
        )
        tip.setWordWrap(True)
        cl.addWidget(tip)

        if not self._preset_names:
            empty_tip = _label(
                "提示：您尚未保存任何命名排班预设，可先在排班区点击「存为预设」后再来绑定周历。",
                "sans",
                8.6,
                T.AMBER,
            )
            empty_tip.setWordWrap(True)
            cl.addWidget(empty_tip)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        self.day_combos: dict[str, QComboBox] = {}
        for row_idx, code in enumerate(WEEKDAY_CODES):
            zh = WEEKDAY_LABELS_ZH[code]
            is_today = code == self._today_code
            day_lbl = _label(
                f"{zh}（今日）" if is_today else zh,
                "sans",
                9.2,
                T.GOLD_HI if is_today else T.IVORY,
                bold=is_today,
            )
            combo = QComboBox()
            combo.addItem("跟随当前手动排班（不自动切换）", "")
            for pname in self._preset_names:
                combo.addItem(pname, pname)
            saved_val = self._initial_map.get(code, "")
            if saved_val:
                idx = combo.findData(saved_val)
                if idx < 0:
                    combo.addItem(f"{saved_val}（预设已缺失）", saved_val)
                    idx = combo.count() - 1
                combo.setCurrentIndex(idx)
            self.day_combos[code] = combo
            grid.addWidget(day_lbl, row_idx, 0)
            grid.addWidget(combo, row_idx, 1)
        grid.setColumnStretch(1, 1)
        cl.addLayout(grid)
        vl.addWidget(card)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.btn_clear_all = GoldButton("全部清空", compact=True)
        self.btn_clear_all.setMinimumWidth(92)
        self.btn_clear_all.clicked.connect(self._clear_all)
        self.btn_cancel = GoldButton("取 消", compact=True)
        self.btn_cancel.setMinimumWidth(84)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_save = GoldButton("保存设置", primary=True, compact=True)
        self.btn_save.setMinimumWidth(120)
        self.btn_save.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_clear_all)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_save)
        vl.addLayout(btn_row)

    def _clear_all(self) -> None:
        for combo in self.day_combos.values():
            combo.setCurrentIndex(0)

    def result_map(self) -> dict[str, str]:
        return {code: str(combo.currentData() or "") for code, combo in self.day_combos.items()}
