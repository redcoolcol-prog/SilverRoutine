"""Win32 输入后端（SendInput 硬件扫描码 + PostMessage 后台消息 + F8 急停 + 离线测试替身）。"""

from __future__ import annotations

import ctypes
import math
import os
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Protocol

from svhp.config import STOP_HOTKEY_VK, is_high_performance_mode
from svhp.window import bring_to_foreground, get_foreground_window, window_info

_IS_WINDOWS = os.name == "nt"
if _IS_WINDOWS:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
else:
    _user32 = None

_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1

_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_MIDDLEDOWN = 0x0020
_MOUSEEVENTF_MIDDLEUP = 0x0040
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_MOUSEEVENTF_ABSOLUTE = 0x8000

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79

_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_SCANCODE = 0x0008
_MAPVK_VK_TO_VSC = 0
_WHEEL_DELTA = 120

_WM_ACTIVATE = 0x0006
_WA_ACTIVE = 1
_WM_SETFOCUS = 0x0007
_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_RBUTTONDOWN = 0x0204
_WM_RBUTTONUP = 0x0205
_WM_MBUTTONDOWN = 0x0207
_WM_MBUTTONUP = 0x0208
_WM_MOUSEWHEEL = 0x020A
_MK_LBUTTON = 0x0001
_MK_RBUTTON = 0x0002
_MK_MBUTTON = 0x0010

_VK_MAP: dict[str, int] = {
    "ENTER": 0x0D,
    "RETURN": 0x0D,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "SPACE": 0x20,
    "TAB": 0x09,
    "BACKSPACE": 0x08,
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
    "SHIFT": 0x10,
    "CTRL": 0x11,
    "ALT": 0x12,
}
for _n in range(1, 13):
    _VK_MAP[f"F{_n}"] = 0x6F + _n


def key_to_vk(key: str) -> int:
    k = str(key).strip().upper()
    if k in _VK_MAP:
        return _VK_MAP[k]
    if len(k) == 1 and (k.isalpha() or k.isdigit()):
        return ord(k)
    raise ValueError(f"不支持的按键名: {key!r}")


def vk_to_scancode(vk: int) -> int:
    if not _IS_WINDOWS:
        return 0
    return int(_user32.MapVirtualKeyW(int(vk), _MAPVK_VK_TO_VSC))


def is_stop_hotkey_pressed(vk: int = STOP_HOTKEY_VK) -> bool:
    """检查全局急停热键（默认 F8）当前是否处于按下状态。"""
    if not _IS_WINDOWS:
        return False
    return bool(_user32.GetAsyncKeyState(int(vk)) & 0x8000)


class InputBackend(Protocol):
    def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None: ...
    def mouse_down(self, *, button: str = "left") -> None: ...
    def mouse_up(self, *, button: str = "left") -> None: ...
    def drag(self, x0: int, y0: int, x1: int, y1: int, *, duration_s: float = 0.35, steps: int = 12) -> None: ...
    def scroll(self, x: int, y: int, clicks: int) -> None: ...
    def press(self, key: str, *, hold_s: float = 0.05) -> None: ...
    def move_rel(self, dx: int, dy: int) -> None: ...
    def key_down(self, key: str) -> None: ...
    def key_up(self, key: str) -> None: ...


@dataclass
class DryRunInput:
    """离线回放与单元测试替身：仅记录计划动作，绝不调用操作系统输入接口。"""

    actions: list[dict] = field(default_factory=list)

    def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
        self.actions.append({"kind": "click", "x": int(x), "y": int(y), "button": button, "hold_s": hold_s})

    def mouse_down(self, *, button: str = "left") -> None:
        self.actions.append({"kind": "mouse_down", "button": str(button).lower()})

    def mouse_up(self, *, button: str = "left") -> None:
        self.actions.append({"kind": "mouse_up", "button": str(button).lower()})

    def drag(self, x0: int, y0: int, x1: int, y1: int, *, duration_s: float = 0.35, steps: int = 12) -> None:
        self.actions.append({"kind": "drag", "from": [int(x0), int(y0)], "to": [int(x1), int(y1)]})

    def scroll(self, x: int, y: int, clicks: int) -> None:
        self.actions.append({"kind": "scroll", "x": int(x), "y": int(y), "clicks": int(clicks)})

    def scroll_wheel(self, clicks: int) -> None:
        self.actions.append({"kind": "scroll_wheel", "clicks": int(clicks)})

    def press(self, key: str, *, hold_s: float = 0.05) -> None:
        self.actions.append({"kind": "press", "key": str(key).upper(), "hold_s": hold_s})

    def move_rel(self, dx: int, dy: int) -> None:
        self.actions.append({"kind": "move_rel", "dx": int(dx), "dy": int(dy)})

    def key_down(self, key: str) -> None:
        self.actions.append({"kind": "key_down", "key": str(key).upper()})

    def key_up(self, key: str) -> None:
        self.actions.append({"kind": "key_up", "key": str(key).upper()})


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


def make_lparam(x: int, y: int) -> int:
    """将客户区 (x, y) 打包为 Win32 消息 lParam。"""
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


def make_key_lparams(scancode: int) -> tuple[int, int]:
    """构造 WM_KEYDOWN / WM_KEYUP 对应的硬件扫描码 lParam。"""
    sc = int(scancode) & 0xFF
    down = 1 | (sc << 16)
    up = down | (1 << 30) | (1 << 31)
    return down, up


def get_cursor_pos() -> tuple[int, int]:
    if not _IS_WINDOWS:
        return (0, 0)
    pt = wintypes.POINT()
    if _user32.GetCursorPos(ctypes.byref(pt)):
        return (int(pt.x), int(pt.y))
    return (0, 0)


def set_cursor_pos(x: int, y: int) -> None:
    if _IS_WINDOWS:
        _user32.SetCursorPos(int(x), int(y))


def plan_human_move_path(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    px_per_sec: float = 1900.0,
    min_duration_s: float = 0.14,
    max_duration_s: float = 0.34,
) -> tuple[list[tuple[int, int]], float]:
    """生成贴近人手自然节奏的鼠标移动轨迹与单步间隔（Smoothstep 缓动 + 微弱弧度，首尾精确落点）。

    当起点与终点距离 <= 3px（例如战斗中原地连续左键普攻）时直接零延迟到位，不拖慢战斗攻速。
    """
    dx = float(x1 - x0)
    dy = float(y1 - y0)
    dist = math.hypot(dx, dy)
    if dist <= 3.0:
        return [(int(x1), int(y1))], 0.0

    duration = max(min_duration_s, min(max_duration_s, dist / max(400.0, float(px_per_sec))))
    steps = max(10, min(26, int(round(duration / 0.012))))
    step_sleep = duration / steps

    # 极轻微的自然手腕弧度（垂直于连线方向，不超过距离 2.5% 且 <= 10px，终点归零保证绝对精准）
    nx, ny = -dy / dist, dx / dist
    arc = min(10.0, dist * 0.025)
    if (x0 + y0 + x1 + y1) % 2:
        arc = -arc

    pts: list[tuple[int, int]] = []
    for i in range(1, steps + 1):
        t = i / steps
        # Cubic smoothstep：起步轻缓 -> 中段流畅 -> 临近目标减速停稳
        ease = t * t * (3.0 - 2.0 * t)
        bend = math.sin(math.pi * t) * arc if i < steps else 0.0
        px = int(round(x0 + dx * ease + nx * bend))
        py = int(round(y0 + dy * ease + ny * bend))
        pts.append((px, py))
    pts[-1] = (int(x1), int(y1))
    return pts, step_sleep


class PostMessageInput:
    """基于 Win32 PostMessage 的后台窗口消息后端（不抢占物理键鼠）。

    经实机验证：《白银之城》UE5 窗口在后台非前台状态下可稳定响应 ESC 等键盘消息；
    鼠标点击因 UE5 Slate 前台焦点检查在部分场景可能被忽略，需与自动前台调度配合使用。
    """

    def __init__(self, hwnd: int) -> None:
        if not _IS_WINDOWS:
            raise RuntimeError("PostMessageInput 仅支持 Windows")
        self.hwnd = int(hwnd)

    def _to_client(self, sx: int, sy: int) -> tuple[int, int]:
        info = window_info(self.hwnd)
        if info is None:
            raise RuntimeError("目标窗口已关闭，无法投递后台消息")
        return int(sx) - info.client_origin[0], int(sy) - info.client_origin[1]

    def _wake(self) -> None:
        h = wintypes.HWND(self.hwnd)
        _user32.PostMessageW(h, _WM_ACTIVATE, _WA_ACTIVE, 0)
        _user32.PostMessageW(h, _WM_SETFOCUS, 0, 0)

    def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
        msgs = {
            "left": (_WM_LBUTTONDOWN, _WM_LBUTTONUP, _MK_LBUTTON),
            "right": (_WM_RBUTTONDOWN, _WM_RBUTTONUP, _MK_RBUTTON),
            "middle": (_WM_MBUTTONDOWN, _WM_MBUTTONUP, _MK_MBUTTON),
        }.get(button)
        if msgs is None:
            raise ValueError(f"不支持的鼠标按键: {button}")
        cx, cy = self._to_client(x, y)
        lp = make_lparam(cx, cy)
        h = wintypes.HWND(self.hwnd)
        self._wake()
        time.sleep(0.02)
        _user32.PostMessageW(h, _WM_MOUSEMOVE, 0, lp)
        time.sleep(0.02)
        _user32.PostMessageW(h, msgs[0], msgs[2], lp)
        time.sleep(max(0.01, hold_s))
        _user32.PostMessageW(h, msgs[1], 0, lp)

    def drag(self, x0: int, y0: int, x1: int, y1: int, *, duration_s: float = 0.35, steps: int = 12) -> None:
        n = max(2, int(steps))
        step_sleep = max(0.005, duration_s / n)
        cx0, cy0 = self._to_client(x0, y0)
        cx1, cy1 = self._to_client(x1, y1)
        h = wintypes.HWND(self.hwnd)
        self._wake()
        _user32.PostMessageW(h, _WM_MOUSEMOVE, 0, make_lparam(cx0, cy0))
        _user32.PostMessageW(h, _WM_LBUTTONDOWN, _MK_LBUTTON, make_lparam(cx0, cy0))
        try:
            for i in range(1, n + 1):
                t = i / n
                mx = int(round(cx0 + (cx1 - cx0) * t))
                my = int(round(cy0 + (cy1 - cy0) * t))
                _user32.PostMessageW(h, _WM_MOUSEMOVE, _MK_LBUTTON, make_lparam(mx, my))
                time.sleep(step_sleep)
        finally:
            _user32.PostMessageW(h, _WM_LBUTTONUP, 0, make_lparam(cx1, cy1))

    def scroll(self, x: int, y: int, clicks: int) -> None:
        h = wintypes.HWND(self.hwnd)
        self._wake()
        wparam = (int(clicks * _WHEEL_DELTA) & 0xFFFF) << 16
        _user32.PostMessageW(h, _WM_MOUSEWHEEL, wparam, make_lparam(x, y))

    def press(self, key: str, *, hold_s: float = 0.05) -> None:
        self.key_down(key)
        time.sleep(max(0.01, hold_s))
        self.key_up(key)

    def move_rel(self, dx: int, dy: int) -> None:
        # 后台消息模式不支持 3D 相对视角移动，保持空操作避免误移动物理光标
        return

    def key_down(self, key: str) -> None:
        vk = key_to_vk(key)
        down_lp, _ = make_key_lparams(vk_to_scancode(vk))
        h = wintypes.HWND(self.hwnd)
        self._wake()
        time.sleep(0.015)
        _user32.PostMessageW(h, _WM_KEYDOWN, int(vk), down_lp)

    def key_up(self, key: str) -> None:
        vk = key_to_vk(key)
        _, up_lp = make_key_lparams(vk_to_scancode(vk))
        _user32.PostMessageW(wintypes.HWND(self.hwnd), _WM_KEYUP, int(vk), up_lp)


class Win32Input:
    """标准 Win32 SendInput 后端（硬件扫描码 + 智能自动置前 + 后台按键静默支持）。

    注意：游戏以管理员身份运行时，本进程也需提权才能通过 Windows UIPI 边界。
    """

    def __init__(
        self,
        *,
        hwnd: int | None = None,
        auto_foreground: bool = True,
        background_keys: bool = True,
        human_move: bool = True,
    ) -> None:
        if not _IS_WINDOWS:
            raise RuntimeError("Win32Input 仅支持 Windows")
        self.hwnd = int(hwnd) if hwnd else None
        self.auto_foreground = bool(auto_foreground)
        self.background_keys = bool(background_keys)
        self.human_move = bool(human_move)
        self._post = PostMessageInput(self.hwnd) if self.hwnd else None

    def _ensure_front(self) -> None:
        if not self.hwnd or not self.auto_foreground:
            return
        if get_foreground_window() != self.hwnd:
            if not bring_to_foreground(self.hwnd, wait_s=1.5):
                raise RuntimeError("无法将游戏窗口切换至前台以发送鼠标点击")

    @staticmethod
    def _send(inp: _INPUT) -> None:
        if _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)) != 1:
            raise RuntimeError(f"SendInput 失败 (GetLastError={ctypes.get_last_error()})")

    @staticmethod
    def _move(x: int, y: int) -> None:
        if not _user32.SetCursorPos(int(x), int(y)):
            raise RuntimeError(f"SetCursorPos 失败 (GetLastError={ctypes.get_last_error()})")

    def _human_move(self, x: int, y: int) -> bool:
        """按类人速度平滑移动鼠标至目标位置；返回 True 表示执行了跨距移动（需要 hover 停顿）。"""
        tx, ty = int(x), int(y)
        if not self.human_move:
            self._move(tx, ty)
            return True
        sx, sy = get_cursor_pos()
        if is_high_performance_mode():
            pts, step_sleep = plan_human_move_path(
                sx, sy, tx, ty, px_per_sec=4200.0, min_duration_s=0.035, max_duration_s=0.095
            )
        else:
            pts, step_sleep = plan_human_move_path(sx, sy, tx, ty)
        if step_sleep <= 0.0:
            self._move(tx, ty)
            return False
        for px, py in pts:
            self._move(px, py)
            time.sleep(step_sleep)
        return True

    def click(
        self,
        x: int,
        y: int,
        *,
        button: str = "left",
        hold_s: float = 0.075,
        instant: bool = False,
    ) -> None:
        flags = {
            "left": (_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP),
            "right": (_MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP),
            "middle": (_MOUSEEVENTF_MIDDLEDOWN, _MOUSEEVENTF_MIDDLEUP),
        }.get(button)
        if flags is None:
            raise ValueError(f"不支持的鼠标按键: {button}")
        self._ensure_front()
        if instant:
            # 战斗即时按键模式（左键普攻/右键化解/中键锁定）：3D 锁定视角下无需曲线移鼠与 UI 悬停等待，0ms 立刻触发
            self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, flags[0], 0, 0)))
            time.sleep(max(0.025, float(hold_s)))
            self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, flags[1], 0, 0)))
            return
        moved = self._human_move(x, y)
        if is_high_performance_mode():
            # 高性能模式缩短 UI hover/hold/收尾停顿（兼顾 UE5 Slate 稳定命中）
            time.sleep(0.065 if moved else 0.025)
            self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, flags[0], 0, 0)))
            time.sleep(max(0.030, min(hold_s, 0.055)))
            self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, flags[1], 0, 0)))
            if moved:
                time.sleep(0.020)
            return
        # 跨按钮移动后留足 hover 识别时间，确保 UE5 UI 完整触发悬停与命中检测
        time.sleep(0.10 if moved else 0.03)
        self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, flags[0], 0, 0)))
        time.sleep(max(0.03, hold_s))
        self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, flags[1], 0, 0)))
        if moved:
            time.sleep(0.04)

    def mouse_down(self, *, button: str = "left") -> None:
        """按下指定鼠标按键（用于长按重击等可中断蓄力操作，须配合 mouse_up 使用）。"""
        flags = {
            "left": _MOUSEEVENTF_LEFTDOWN,
            "right": _MOUSEEVENTF_RIGHTDOWN,
            "middle": _MOUSEEVENTF_MIDDLEDOWN,
        }.get(str(button).lower())
        if flags is None:
            raise ValueError(f"不支持的鼠标按键: {button}")
        self._ensure_front()
        self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, flags, 0, 0)))

    def mouse_up(self, *, button: str = "left") -> None:
        """松开指定鼠标按键（安全释放，无需强制抢焦点）。"""
        flags = {
            "left": _MOUSEEVENTF_LEFTUP,
            "right": _MOUSEEVENTF_RIGHTUP,
            "middle": _MOUSEEVENTF_MIDDLEUP,
        }.get(str(button).lower())
        if flags is None:
            raise ValueError(f"不支持的鼠标按键: {button}")
        self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, flags, 0, 0)))

    def move_rel(self, dx: int, dy: int, *, steps: int | None = None) -> None:
        """发送相对鼠标位移（用于 3D 视角水平转动，按幅度自动拆步更平滑且不易被 UE5 限幅）。"""
        self._ensure_front()
        if steps is None:
            mag = max(abs(int(dx)), abs(int(dy)))
            n = max(4, min(16, (mag + 59) // 60)) if mag > 0 else 1
        else:
            n = max(1, int(steps))
        rem_x, rem_y = int(dx), int(dy)
        for i in range(n):
            left = n - i
            sx = int(round(rem_x / left))
            sy = int(round(rem_y / left))
            rem_x -= sx
            rem_y -= sy
            if sx != 0 or sy != 0:
                self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(sx, sy, 0, _MOUSEEVENTF_MOVE, 0, 0)))
            if n > 1:
                time.sleep(0.005 if is_high_performance_mode() else 0.010)

    def key_down(self, key: str) -> None:
        self._ensure_front()
        vk = key_to_vk(key)
        scan = vk_to_scancode(vk)
        flags = _KEYEVENTF_SCANCODE if scan else 0
        self._send(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(0 if scan else vk, scan, flags, 0, 0)))

    def key_up(self, key: str) -> None:
        vk = key_to_vk(key)
        scan = vk_to_scancode(vk)
        flags = (_KEYEVENTF_SCANCODE if scan else 0) | _KEYEVENTF_KEYUP
        self._send(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(0 if scan else vk, scan, flags, 0, 0)))

    @classmethod
    def _move_abs_hw(cls, x: int, y: int) -> None:
        """通过 SendInput 发送硬件级绝对移动事件，确保 UE5 Slate 拖动控件完整收到 OnMouseMove/OnDragDetected。"""
        if not _IS_WINDOWS:
            return
        vx = int(_user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
        vy = int(_user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
        vw = int(_user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
        vh = int(_user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
        if vw <= 1 or vh <= 1:
            cls._move(x, y)
            return
        ax = int(round((int(x) - vx) * 65535.0 / (vw - 1)))
        ay = int(round((int(y) - vy) * 65535.0 / (vh - 1)))
        flags = _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK
        cls._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(ax, ay, 0, flags, 0, 0)))

    def drag(self, x0: int, y0: int, x1: int, y1: int, *, duration_s: float = 0.42, steps: int = 18) -> None:
        n = max(6, int(steps))
        step_sleep = max(0.010, duration_s / n)
        self._ensure_front()
        self._human_move(x0, y0)
        self._move_abs_hw(x0, y0)
        time.sleep(0.08)
        self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTDOWN, 0, 0)))
        # 留足 UE5 捕获 PointerCapture 的帧时间，避免按下后 0ms 跳走导致拖动失效
        time.sleep(0.06)
        try:
            for i in range(1, n + 1):
                t = i / n
                ease = t * t * (3.0 - 2.0 * t)
                nx = int(round(x0 + (x1 - x0) * ease))
                ny = int(round(y0 + (y1 - y0) * ease))
                self._move_abs_hw(nx, ny)
                time.sleep(step_sleep)
        finally:
            time.sleep(0.06)
            self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTUP, 0, 0)))

    def scroll(self, x: int, y: int, clicks: int) -> None:
        self._ensure_front()
        self._human_move(x, y)
        time.sleep(0.05)
        delta = wintypes.DWORD(int(clicks * _WHEEL_DELTA) & 0xFFFFFFFF)
        self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, delta, _MOUSEEVENTF_WHEEL, 0, 0)))

    def scroll_wheel(self, clicks: int) -> None:
        """原地发送鼠标滚轮事件（不移动光标，适用于 3D 视角下切换多行 `[F]` 交互列表）。"""
        self._ensure_front()
        delta = wintypes.DWORD(int(clicks * _WHEEL_DELTA) & 0xFFFFFFFF)
        self._send(_INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, delta, _MOUSEEVENTF_WHEEL, 0, 0)))

    def press(self, key: str, *, hold_s: float = 0.05) -> None:
        # 若窗口当前在后台且启用了后台按键，优先使用实测可用的 PostMessage，避免无谓抢焦点
        if self._post is not None and self.background_keys and get_foreground_window() != self.hwnd:
            self._post.press(key, hold_s=hold_s)
            return
        self._ensure_front()
        vk = key_to_vk(key)
        scan = vk_to_scancode(vk)
        down_flags = _KEYEVENTF_SCANCODE if scan else 0
        up_flags = down_flags | _KEYEVENTF_KEYUP
        self._send(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(0 if scan else vk, scan, down_flags, 0, 0)))
        time.sleep(max(0.01, hold_s))
        self._send(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(0 if scan else vk, scan, up_flags, 0, 0)))
