"""Win32 窗口定位、DPI 感知与只读状态检查。"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
from collections.abc import Sequence
from ctypes import wintypes
from dataclasses import dataclass

from svhp.config import GAME_PROCESS_NAMES, GAME_TITLE_KEYWORDS
from svhp.coords import aspect_ratio_ok

_IS_WINDOWS = os.name == "nt"

if _IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
else:
    user32 = kernel32 = shell32 = dwmapi = None

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_GA_ROOT = 2
_SW_SHOW = 5
_SW_MINIMIZE = 6
_SW_RESTORE = 9
_WM_CLOSE = 0x0010
_VK_MENU = 0x12
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_MONITOR_DEFAULTTONEAREST = 2
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010

MIN_RECOMMENDED_WIDTH = 1280
MIN_RECOMMENDED_HEIGHT = 720
STANDARD_16_9_SIZES: tuple[tuple[int, int], ...] = (
    (1920, 1080),
    (1600, 900),
    (1366, 768),
    (1280, 720),
)
_KNOWN_ASPECT_RATIOS: tuple[tuple[str, float], ...] = (
    ("16:9", 16 / 9),
    ("16:10", 16 / 10),
    ("21:9", 21 / 9),
    ("32:9", 32 / 9),
    ("3:2", 3 / 2),
    ("4:3", 4 / 3),
)


@dataclass(frozen=True)
class WindowGeometryCheck:
    """游戏窗口客户区比例与清晰度体检结论（纯只读）。"""

    width: int
    height: int
    aspect_ok: bool
    resolution_ok: bool
    ratio_label: str
    level: str  # "ok" / "warn"
    summary: str
    advice: str

    @property
    def ok(self) -> bool:
        return self.level == "ok"


def describe_aspect_ratio(width: int, height: int) -> str:
    """返回人类可读的宽高比标签（如 16:9 / 16:10 / 21:9）。"""
    if width <= 0 or height <= 0:
        return "未知"
    ratio = width / height
    for label, target in _KNOWN_ASPECT_RATIOS:
        if abs(ratio - target) <= target * 0.025:
            return label
    return f"{ratio:.2f}:1"


def diagnose_window_geometry(width: int, height: int) -> WindowGeometryCheck:
    """检查游戏窗口客户区尺寸是否符合 16:9 及清晰识别下限，给出明确中文建议。"""
    w, h = int(width), int(height)
    ratio_label = describe_aspect_ratio(w, h)
    if w <= 0 or h <= 0:
        return WindowGeometryCheck(
            width=w,
            height=h,
            aspect_ok=False,
            resolution_ok=False,
            ratio_label=ratio_label,
            level="warn",
            summary="尺寸无效",
            advice="未能获取有效游戏客户区尺寸，请确认游戏窗口未最小化并重新打开画面。",
        )

    ratio_ok = aspect_ratio_ok(w, h)
    res_ok = w >= MIN_RECOMMENDED_WIDTH and h >= MIN_RECOMMENDED_HEIGHT

    if not ratio_ok:
        if ratio_label == "16:10":
            hint = "当前为 16:10 屏幕比例，请在游戏内切换为 16:9 窗口化（推荐 1920×1080 或 1600×900），否则按钮坐标可能出现纵向偏移。"
        elif ratio_label in ("21:9", "32:9"):
            hint = f"当前为 {ratio_label} 超宽屏比例，请在游戏内切换为 16:9 窗口化（推荐 1920×1080 或 2560×1440），否则界面坐标可能出现横向偏移。"
        else:
            hint = f"当前客户区比例为 {ratio_label}（非标准 16:9），请在游戏内切换为 16:9 窗口化（推荐 1920×1080 或 1600×900）以保证识别与点击准确。"
        return WindowGeometryCheck(
            width=w,
            height=h,
            aspect_ok=False,
            resolution_ok=res_ok,
            ratio_label=ratio_label,
            level="warn",
            summary=f"非 16:9（{ratio_label}）",
            advice=hint,
        )

    if not res_ok:
        return WindowGeometryCheck(
            width=w,
            height=h,
            aspect_ok=True,
            resolution_ok=False,
            ratio_label=ratio_label,
            level="warn",
            summary="分辨率偏小",
            advice=f"当前客户区 {w}×{h} 低于推荐下限 {MIN_RECOMMENDED_WIDTH}×{MIN_RECOMMENDED_HEIGHT}，小字 OCR 识别率可能下降；建议调至 1920×1080 或 1600×900。",
        )

    return WindowGeometryCheck(
        width=w,
        height=h,
        aspect_ok=True,
        resolution_ok=True,
        ratio_label=ratio_label,
        level="ok",
        summary=f"{ratio_label} · 就绪",
        advice=f"客户区 {w}×{h}（{ratio_label}），符合标准 1920×1080 画布归一化要求。",
    )


def enable_dpi_awareness() -> str:
    """启用 Per-Monitor V2 DPI 感知（应在任何窗口查询/抓图前调用）。"""
    if not _IS_WINDOWS:
        return "not-windows"
    try:
        fn = user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = wintypes.BOOL
        if fn(ctypes.c_void_p(-4)):
            return "per-monitor-v2"
    except Exception:
        pass
    try:
        shcore = ctypes.WinDLL("shcore")
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        if shcore.SetProcessDpiAwareness(2) == 0:
            return "per-monitor-v1"
    except Exception:
        pass
    try:
        if user32.SetProcessDPIAware():
            return "system-aware"
    except Exception:
        pass
    return "unchanged"


def is_admin() -> bool:
    if not _IS_WINDOWS:
        return False
    try:
        return bool(shell32.IsUserAnAdmin())
    except Exception:
        return False


def get_foreground_window() -> int:
    if not _IS_WINDOWS:
        return 0
    return int(user32.GetForegroundWindow() or 0)


def is_window(hwnd: int) -> bool:
    return bool(_IS_WINDOWS and hwnd and user32.IsWindow(wintypes.HWND(hwnd)))


def root_window_at_point(x: int, y: int) -> int:
    """查询屏幕某点最顶层窗口句柄（用于遮挡检测，不发输入）。"""
    if not _IS_WINDOWS:
        return 0
    pt = wintypes.POINT(int(x), int(y))
    hwnd = user32.WindowFromPoint(pt)
    if not hwnd:
        return 0
    return int(user32.GetAncestor(hwnd, _GA_ROOT) or hwnd)


def extended_frame_bounds(hwnd: int) -> tuple[int, int, int, int] | None:
    """获取 DWM 可见扩展边框矩形 (left, top, right, bottom)，对应 WGC 窗口项范围。"""
    if not _IS_WINDOWS or not hwnd:
        return None
    rect = wintypes.RECT()
    hr = dwmapi.DwmGetWindowAttribute(
        wintypes.HWND(hwnd),
        wintypes.DWORD(_DWMWA_EXTENDED_FRAME_BOUNDS),
        ctypes.byref(rect),
        ctypes.sizeof(rect),
    )
    if hr != 0:
        return None
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def _window_text(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(wintypes.HWND(hwnd), buf, length + 1)
    return buf.value


def _window_class(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(wintypes.HWND(hwnd), buf, 256)
    return buf.value


def _process_path(pid: int) -> str:
    if pid <= 0:
        return ""
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value
        return ""
    finally:
        kernel32.CloseHandle(handle)


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    class_name: str
    pid: int
    exe_path: str
    rect: tuple[int, int, int, int]
    ext_bounds: tuple[int, int, int, int] | None
    client_origin: tuple[int, int]
    client_size: tuple[int, int]
    is_visible: bool
    is_minimized: bool
    is_foreground: bool

    @property
    def client_width(self) -> int:
        return self.client_size[0]

    @property
    def client_height(self) -> int:
        return self.client_size[1]

    @property
    def aspect_ok(self) -> bool:
        return aspect_ratio_ok(self.client_width, self.client_height)

    @property
    def exe_name(self) -> str:
        return os.path.basename(self.exe_path).lower()


def window_info(hwnd: int) -> WindowInfo | None:
    """读取指定句柄的完整窗口与客户区几何信息。"""
    if not is_window(hwnd):
        return None
    h = wintypes.HWND(hwnd)
    rect = wintypes.RECT()
    user32.GetWindowRect(h, ctypes.byref(rect))
    crect = wintypes.RECT()
    user32.GetClientRect(h, ctypes.byref(crect))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(h, ctypes.byref(pt))
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(h, ctypes.byref(pid))

    cw = max(0, int(crect.right - crect.left))
    ch = max(0, int(crect.bottom - crect.top))
    return WindowInfo(
        hwnd=int(hwnd),
        title=_window_text(hwnd),
        class_name=_window_class(hwnd),
        pid=int(pid.value),
        exe_path=_process_path(int(pid.value)),
        rect=(int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
        ext_bounds=extended_frame_bounds(hwnd),
        client_origin=(int(pt.x), int(pt.y)),
        client_size=(cw, ch),
        is_visible=bool(user32.IsWindowVisible(h)),
        is_minimized=bool(user32.IsIconic(h)),
        is_foreground=(get_foreground_window() == int(hwnd)),
    )


def fast_window_geometry(
    hwnd: int,
) -> tuple[bool, bool, tuple[int, int, int, int], tuple[int, int], tuple[int, int]] | None:
    """极轻量查询已知窗口的 (is_minimized, is_foreground, rect, client_origin, client_size)。

    窗口无效或不可见时返回 None；不枚举系统窗口、不调用 OpenProcess / DWM（耗时 ~0.03ms）。
    """
    if not _IS_WINDOWS or not hwnd or not is_window(hwnd):
        return None
    h = wintypes.HWND(hwnd)
    if not user32.IsWindowVisible(h):
        return None
    is_min = bool(user32.IsIconic(h))
    is_fg = get_foreground_window() == int(hwnd)
    if is_min:
        return True, is_fg, (0, 0, 0, 0), (0, 0), (0, 0)
    rect = wintypes.RECT()
    user32.GetWindowRect(h, ctypes.byref(rect))
    crect = wintypes.RECT()
    if not user32.GetClientRect(h, ctypes.byref(crect)):
        return None
    pt = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(h, ctypes.byref(pt)):
        return None
    cw = max(0, int(crect.right - crect.left))
    ch = max(0, int(crect.bottom - crect.top))
    return (
        False,
        is_fg,
        (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
        (int(pt.x), int(pt.y)),
        (cw, ch),
    )


def fast_window_state(hwnd: int) -> tuple[bool, tuple[int, int], tuple[int, int]] | None:
    """极轻量查询已知窗口的 (is_foreground, client_origin, client_size)；无效/不可见/最小化返回 None。

    不枚举系统窗口、不查询进程名（耗时 ~0.02ms，供雷达高频轮询复用）。
    """
    if not _IS_WINDOWS or not hwnd or not is_window(hwnd):
        return None
    h = wintypes.HWND(hwnd)
    if not user32.IsWindowVisible(h) or user32.IsIconic(h):
        return None
    crect = wintypes.RECT()
    if not user32.GetClientRect(h, ctypes.byref(crect)):
        return None
    pt = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(h, ctypes.byref(pt)):
        return None
    cw = max(0, int(crect.right - crect.left))
    ch = max(0, int(crect.bottom - crect.top))
    if cw <= 0 or ch <= 0:
        return None
    is_fg = get_foreground_window() == int(hwnd)
    return is_fg, (int(pt.x), int(pt.y)), (cw, ch)


def matches_game_window(info: WindowInfo) -> bool:
    """判断窗口是否属于《白银之城》客户端。"""
    if info.exe_name in GAME_PROCESS_NAMES:
        return True
    title_low = (info.title or "").strip().lower()
    if title_low in GAME_TITLE_KEYWORDS or any(k in title_low for k in GAME_TITLE_KEYWORDS):
        return info.class_name == "UnrealWindow" or bool(info.exe_name)
    return False


def _cached_exe_name_for_hwnd(hwnd: int, pid_cache: dict[int, str]) -> str:
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    pid_val = int(pid.value)
    if pid_val <= 0:
        return ""
    cached = pid_cache.get(pid_val)
    if cached is None:
        cached = os.path.basename(_process_path(pid_val)).lower()
        pid_cache[pid_val] = cached
    return cached


def find_game_windows(*, include_minimized: bool = True) -> list[WindowInfo]:
    """枚举当前系统上所有匹配的游戏窗口（先预过滤不可见窗口与同进程去重，按可见/非最小化优先排序）。"""
    if not _IS_WINDOWS:
        return []
    found: list[WindowInfo] = []
    pid_exe_cache: dict[int, str] = {}
    enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @enum_proc_t
    def _callback(hwnd: int, _lparam: int) -> bool:
        h = wintypes.HWND(hwnd)
        # 优先跳过 90%+ 不可见窗口，避免无谓 OpenProcess / GetWindowTextW / DWM 跨进程调用
        if not user32.IsWindowVisible(h):
            return True
        if not include_minimized and user32.IsIconic(h):
            return True
        exe_name = _cached_exe_name_for_hwnd(int(hwnd), pid_exe_cache)
        matched = exe_name in GAME_PROCESS_NAMES
        if not matched:
            title_low = _window_text(int(hwnd)).strip().lower()
            if title_low and (title_low in GAME_TITLE_KEYWORDS or any(k in title_low for k in GAME_TITLE_KEYWORDS)):
                matched = True
        if not matched:
            return True
        info = window_info(int(hwnd))
        if info is None or not info.is_visible:
            return True
        if not include_minimized and info.is_minimized:
            return True
        if matches_game_window(info):
            found.append(info)
        return True

    user32.EnumWindows(_callback, 0)
    found.sort(key=lambda w: (w.is_minimized, not w.is_foreground, -(w.client_width * w.client_height)))
    return found


def find_windows_by_exe(
    exe_names: Sequence[str],
    *,
    min_width: int = 300,
    include_minimized: bool = True,
) -> list[WindowInfo]:
    """按进程名列表枚举可见窗口（用于定位官方启动器等辅助窗口，带可见性与 PID 去重剪枝）。"""
    if not _IS_WINDOWS:
        return []
    targets = {str(name).strip().lower() for name in exe_names if str(name).strip()}
    if not targets:
        return []
    found: list[WindowInfo] = []
    pid_exe_cache: dict[int, str] = {}
    enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @enum_proc_t
    def _callback(hwnd: int, _lparam: int) -> bool:
        h = wintypes.HWND(hwnd)
        if not user32.IsWindowVisible(h):
            return True
        if not include_minimized and user32.IsIconic(h):
            return True
        if _cached_exe_name_for_hwnd(int(hwnd), pid_exe_cache) not in targets:
            return True
        info = window_info(int(hwnd))
        if info is None or not info.is_visible:
            return True
        if not include_minimized and info.is_minimized:
            return True
        if info.exe_name in targets and (info.is_minimized or info.client_width >= min_width):
            found.append(info)
        return True

    user32.EnumWindows(_callback, 0)
    found.sort(key=lambda w: (w.is_minimized, not w.is_foreground, -(w.client_width * w.client_height)))
    return found


def restore_window(hwnd: int) -> None:
    """若目标窗口已最小化，则恢复显示。"""
    if not is_window(hwnd):
        return
    h = wintypes.HWND(hwnd)
    if user32.IsIconic(h):
        user32.ShowWindow(h, _SW_RESTORE)


def minimize_window(hwnd: int) -> None:
    """将目标窗口最小化。"""
    if not is_window(hwnd):
        return
    user32.ShowWindow(wintypes.HWND(hwnd), _SW_MINIMIZE)


def _attempt_set_foreground(hwnd: int, *, pulse_alt: bool = False) -> bool:
    """执行单次标准 Win32 置前尝试（可选轻触 Alt 释放 Windows 前台焦点锁）。"""
    h = wintypes.HWND(hwnd)
    if user32.IsIconic(h):
        user32.ShowWindow(h, _SW_RESTORE)
        time.sleep(0.10)
    else:
        user32.ShowWindow(h, _SW_SHOW)

    fg = get_foreground_window()
    cur_tid = int(kernel32.GetCurrentThreadId())
    fg_tid = int(user32.GetWindowThreadProcessId(wintypes.HWND(fg), None)) if fg else 0
    tgt_tid = int(user32.GetWindowThreadProcessId(h, None))

    attached_fg = False
    attached_tgt = False
    try:
        if pulse_alt:
            user32.keybd_event(_VK_MENU, 0, _KEYEVENTF_EXTENDEDKEY, 0)
            user32.keybd_event(_VK_MENU, 0, _KEYEVENTF_EXTENDEDKEY | _KEYEVENTF_KEYUP, 0)
        if fg_tid and fg_tid != cur_tid:
            attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        if tgt_tid and tgt_tid != cur_tid and tgt_tid != fg_tid:
            attached_tgt = bool(user32.AttachThreadInput(cur_tid, tgt_tid, True))
        user32.BringWindowToTop(h)
        user32.SetForegroundWindow(h)
    finally:
        if attached_tgt:
            user32.AttachThreadInput(cur_tid, tgt_tid, False)
        if attached_fg:
            user32.AttachThreadInput(cur_tid, fg_tid, False)
    return get_foreground_window() == int(hwnd)


def bring_to_foreground(hwnd: int, *, wait_s: float = 1.5, settle_s: float = 0.28) -> bool:
    """平稳将指定窗口恢复并切换至前台（含 Windows 前台焦点锁兜底与重试，仅切窗时留出 UE5 焦点稳定停顿）。"""
    if not is_window(hwnd):
        return False
    if get_foreground_window() == int(hwnd):
        return True

    h = wintypes.HWND(hwnd)
    if user32.IsIconic(h):
        user32.ShowWindow(h, _SW_RESTORE)
        time.sleep(0.12)

    if user32.SetForegroundWindow(h) and get_foreground_window() == int(hwnd):
        if settle_s > 0:
            time.sleep(settle_s)
        return True

    if _attempt_set_foreground(hwnd, pulse_alt=False):
        if settle_s > 0:
            time.sleep(settle_s)
        return True

    deadline = time.monotonic() + max(0.0, float(wait_s))
    retry_alt = True
    last_retry = time.monotonic()
    while time.monotonic() < deadline:
        if get_foreground_window() == int(hwnd):
            if settle_s > 0:
                time.sleep(settle_s)
            return True
        now = time.monotonic()
        if (now - last_retry) >= 0.25:
            last_retry = now
            if _attempt_set_foreground(hwnd, pulse_alt=retry_alt):
                if settle_s > 0:
                    time.sleep(settle_s)
                return True
            retry_alt = not retry_alt
        time.sleep(0.05)
    ok = get_foreground_window() == int(hwnd)
    if ok and settle_s > 0:
        time.sleep(settle_s)
    return ok


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def get_monitor_work_area(hwnd: int) -> tuple[int, int, int, int] | None:
    """获取指定窗口所在显示器的工作区矩形 (left, top, right, bottom)（自动扣除任务栏）。"""
    if not _IS_WINDOWS or not hwnd:
        return None
    try:
        hmon = user32.MonitorFromWindow(wintypes.HWND(hwnd), wintypes.DWORD(_MONITOR_DEFAULTTONEAREST))
        if not hmon:
            return None
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return None
        r = mi.rcWork
        return int(r.left), int(r.top), int(r.right), int(r.bottom)
    except Exception:
        return None


def pick_best_16_9_client_size(
    work_w: int,
    work_h: int,
    *,
    chrome_w: int = 16,
    chrome_h: int = 40,
) -> tuple[int, int]:
    """按当前显示器工作区挑选最合适的标准 16:9 客户区尺寸（优先 1920×1080，放不下自动降档）。"""
    avail_w = max(640, int(work_w) - max(0, int(chrome_w)))
    avail_h = max(360, int(work_h) - max(0, int(chrome_h)))
    for w, h in STANDARD_16_9_SIZES:
        if w <= avail_w and h <= avail_h:
            return w, h
    # 极端小屏兜底：按可用空间计算最大内接 16:9 偶数尺寸
    if avail_w / avail_h >= 16 / 9:
        h = max(360, (avail_h // 2) * 2)
        w = max(640, (int(round(h * 16 / 9)) // 2) * 2)
    else:
        w = max(640, (avail_w // 2) * 2)
        h = max(360, (int(round(w * 9 / 16)) // 2) * 2)
    return w, h


def resize_window_to_16_9(
    hwnd: int,
    *,
    target_size: tuple[int, int] | None = None,
    settle_s: float = 0.25,
) -> tuple[bool, str]:
    """使用标准 Win32 SetWindowPos 将窗口化游戏调整为标准 16:9 客户区并居中，返回 (是否生效, 中文说明)。"""
    if not _IS_WINDOWS:
        return False, "当前系统不支持 Windows 窗口调整。"
    info = window_info(hwnd)
    if info is None or not info.is_visible:
        return False, "未检测到可见的游戏窗口。"
    if info.is_minimized:
        restore_window(hwnd)
        time.sleep(0.15)
        info = window_info(hwnd)
        if info is None or info.is_minimized:
            return False, "游戏窗口处于最小化状态，未能恢复。"

    cur_win_w = max(0, info.rect[2] - info.rect[0])
    cur_win_h = max(0, info.rect[3] - info.rect[1])
    chrome_w = max(0, cur_win_w - info.client_width)
    chrome_h = max(0, cur_win_h - info.client_height)

    work = get_monitor_work_area(hwnd)
    if work is not None:
        wl, wt, wr, wb = work
        work_w = max(640, wr - wl)
        work_h = max(360, wb - wt)
    else:
        wl, wt = 0, 0
        work_w, work_h = 1920, 1080

    if target_size is not None:
        tw, th = int(target_size[0]), int(target_size[1])
    else:
        tw, th = pick_best_16_9_client_size(work_w, work_h, chrome_w=chrome_w, chrome_h=chrome_h)

    win_w = tw + chrome_w
    win_h = th + chrome_h
    x = wl + max(0, (work_w - win_w) // 2)
    y = wt + max(0, (work_h - win_h) // 2)

    ok = bool(
        user32.SetWindowPos(
            wintypes.HWND(hwnd),
            0,
            int(x),
            int(y),
            int(win_w),
            int(win_h),
            wintypes.UINT(_SWP_NOZORDER | _SWP_NOACTIVATE),
        )
    )
    if not ok:
        return False, "系统拒绝调整游戏窗口尺寸（请确认已以管理员身份运行且游戏处于窗口化模式）。"

    if settle_s > 0:
        time.sleep(float(settle_s))

    after = window_info(hwnd)
    if after is None:
        return False, "调整后未能重新读取游戏窗口信息。"
    geom = diagnose_window_geometry(after.client_width, after.client_height)
    if geom.ok:
        return True, f"已将游戏窗口客户区调整为 {after.client_width}×{after.client_height}（{geom.ratio_label}）。"
    return (
        False,
        f"窗口调整未完全生效（当前客户区仍为 {after.client_width}×{after.client_height}，{geom.summary}）。"
        "若游戏处于全屏/无边框锁定模式，请先在游戏设置中切换为「窗口化」后再试。",
    )


def close_window_gracefully(hwnd: int, *, pid: int = 0, wait_s: float = 5.0) -> bool:
    """温和关闭目标窗口（先发 WM_CLOSE，超时且提供 pid 时再结束进程树）。"""
    if not _IS_WINDOWS:
        return False
    if is_window(hwnd):
        user32.PostMessageW(wintypes.HWND(hwnd), _WM_CLOSE, 0, 0)
        deadline = time.monotonic() + max(0.0, float(wait_s))
        while time.monotonic() < deadline:
            if not is_window(hwnd):
                return True
            time.sleep(0.15)
    if pid > 0:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                capture_output=True,
                check=False,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return True
        except Exception:
            return False
    return not is_window(hwnd)
