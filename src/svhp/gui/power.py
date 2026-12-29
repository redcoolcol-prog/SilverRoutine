"""省心收尾电源动作（标准 Win32 熄屏/睡眠）与防误触倒计时弹窗。"""

from __future__ import annotations

import ctypes
import logging
import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from svhp.gui import theme as T
from svhp.gui.prefs import load_app_icon, post_run_action_label
from svhp.gui.theme import font
from svhp.gui.widgets import Backdrop, GoldButton, OrnateCard, TitleBar

log = logging.getLogger("svhp")

_HWND_BROADCAST = 0xFFFF
_WM_SYSCOMMAND = 0x0112
_SC_MONITORPOWER = 0xF170
_MONITOR_OFF = 2


def turn_off_display() -> bool:
    """调用标准 Win32 系统消息熄灭显示器（移动鼠标或按键即可立即点亮）。"""
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.SendMessageW(_HWND_BROADCAST, _WM_SYSCOMMAND, _SC_MONITORPOWER, _MONITOR_OFF)
        return True
    except Exception as exc:
        log.warning("熄屏调用失败：%s", exc)
        return False


def suspend_computer() -> bool:
    """调用标准 Win32 SetSuspendState 进入系统睡眠（非强制挂起，可正常唤醒）。"""
    if os.name != "nt":
        return False
    try:
        powrprof = ctypes.windll.powrprof
        return bool(powrprof.SetSuspendState(False, False, False))
    except Exception as exc:
        log.warning("进入系统休眠/睡眠失败：%s", exc)
        return False


class PostActionCountdownDialog(QDialog):
    """省心收尾防误触倒计时弹窗：默认焦点在「取消」，倒计时结束自动执行。"""

    def __init__(
        self,
        action: str,
        *,
        countdown_s: int = 30,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.action = str(action)
        self.action_label = post_run_action_label(self.action)
        self._remaining = max(1, int(countdown_s))
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setWindowTitle("SilverRoutine · 省心收尾倒计时")
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setStyleSheet(T.stylesheet())
        self.setWindowOpacity(0.96 if T.is_liquid_glass() else 1.0)
        self.setFixedWidth(460)

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        bg = Backdrop()
        root_lay.addWidget(bg)
        outer = QVBoxLayout(bg)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)

        title_bar = TitleBar("SILVER ROUTINE  ·  POST-RUN ACTION")
        title_bar.btn_min.hide()
        title_bar.btn_close.clicked.connect(self.reject)
        outer.addWidget(title_bar)

        vl = QVBoxLayout()
        vl.setContentsMargins(20, 16, 20, 18)
        vl.setSpacing(12)
        outer.addLayout(vl)

        card = OrnateCard(notch=False, alpha=175, variant="gold")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(8)

        title = QLabel("日常行程已完成 · 即将执行收尾动作")
        title.setFont(font("serif", 12.0, bold=True))
        title.setStyleSheet(f"color:{T.GOLD_HI}; background: transparent;")
        cl.addWidget(title)

        self.lbl_countdown = QLabel("")
        self.lbl_countdown.setFont(font("sans", 10.2, bold=True))
        self.lbl_countdown.setStyleSheet(f"color:{T.IVORY}; background: transparent;")
        self.lbl_countdown.setWordWrap(True)
        cl.addWidget(self.lbl_countdown)

        tip = QLabel("若你此刻仍在使用电脑，请直接点击「取消」或按 ESC 中止本次收尾动作。")
        tip.setFont(font("sans", 8.8))
        tip.setStyleSheet(f"color:{T.MIST}; background: transparent;")
        tip.setWordWrap(True)
        cl.addWidget(tip)
        vl.addWidget(card)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.btn_now = GoldButton("立即执行", compact=True)
        self.btn_now.setMinimumWidth(104)
        self.btn_now.clicked.connect(self.accept)
        self.btn_cancel = GoldButton("取消（不执行）", primary=True, compact=True)
        self.btn_cancel.setMinimumWidth(148)
        self.btn_cancel.setFocus()
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_now)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_cancel)
        vl.addLayout(btn_row)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._on_tick)
        self._refresh_text()

    @property
    def remaining_seconds(self) -> int:
        return self._remaining

    def _refresh_text(self) -> None:
        self.lbl_countdown.setText(f"将在 {self._remaining} 秒后自动执行：{self.action_label}")

    def _on_tick(self) -> None:
        self._remaining -= 1
        if self._remaining <= 0:
            self._timer.stop()
            self.accept()
            return
        self._refresh_text()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._timer.isActive():
            self._timer.start()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().closeEvent(event)

    def accept(self) -> None:
        self._timer.stop()
        super().accept()

    def reject(self) -> None:
        self._timer.stop()
        super().reject()
