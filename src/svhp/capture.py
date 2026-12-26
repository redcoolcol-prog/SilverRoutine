"""统一屏幕捕获层：常驻 WGC 后台会话 / mss 前台抓取 / 离线图片回放。

所有 FrameSource.grab() 均返回统一的 Frame，包含：
- image: 归一化到 1920×1080 的纯客户区 BGR 图像（供识别规则统一使用）
- client_image: 裁剪后的原始分辨率纯客户区 BGR 图像
- transform: 客户区 ↔ 参考画布 ↔ 屏幕绝对坐标 的双向映射
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from svhp.coords import CanvasTransform, crop_to_client
from svhp.window import WindowInfo, enable_dpi_awareness, window_info


class CaptureError(RuntimeError):
    """捕获失败（窗口丢失、最小化、黑帧、依赖缺失等）。"""


class BlackFrameError(CaptureError):
    """当前帧接近全黑（常见于游戏切图/过场加载动画）。"""


@dataclass(frozen=True)
class CapturedFrame:
    image: np.ndarray              # 归一化参考画布（默认 1920×1080）BGR
    client_image: np.ndarray       # 原始分辨率纯客户区 BGR
    transform: CanvasTransform
    source: str                    # wgc / mss / image
    timestamp: float = field(default_factory=time.monotonic)

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


class FrameSource(Protocol):
    kind: str

    def grab(self) -> CapturedFrame: ...
    def close(self) -> None: ...


def _is_mostly_black(image: np.ndarray, *, threshold: int = 8, ratio: float = 0.995) -> bool:
    if image.size == 0:
        return True
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(np.mean(gray <= threshold)) >= ratio


class ImageFileSource:
    """离线图片回放源（用于无游戏时的开发调试与回归）。"""

    kind = "image"

    def __init__(self, image_or_path: str | Path | np.ndarray) -> None:
        if isinstance(image_or_path, np.ndarray):
            img = image_or_path.copy()
        else:
            raw = np.fromfile(str(image_or_path), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                raise CaptureError(f"无法读取图片: {image_or_path}")
        self._client = img
        h, w = img.shape[:2]
        self._transform = CanvasTransform(client_origin=(0, 0), client_size=(w, h))
        self._ref = self._transform.normalize_image(img)

    def grab(self) -> CapturedFrame:
        return CapturedFrame(
            image=self._ref,
            client_image=self._client,
            transform=self._transform,
            source=self.kind,
        )

    def close(self) -> None:
        pass


class MssClientSource:
    """基于 mss 的前台客户区抓取源（窗口非前台时拒绝抓取，避免抓错遮挡窗口）。"""

    kind = "mss"

    def __init__(self, hwnd: int, *, require_foreground: bool = True) -> None:
        enable_dpi_awareness()
        self.hwnd = int(hwnd)
        self.require_foreground = bool(require_foreground)
        self._sct = None

    def _ensure_sct(self):
        if self._sct is None:
            import mss

            self._sct = mss.mss()
        return self._sct

    def grab(self) -> CapturedFrame:
        info = window_info(self.hwnd)
        if info is None or not info.is_visible:
            raise CaptureError("目标窗口已关闭或不可见")
        if info.is_minimized:
            raise CaptureError("目标窗口已最小化，无法使用 mss 抓取")
        if self.require_foreground and not info.is_foreground:
            raise CaptureError("目标窗口不在前台，mss 已拒绝抓取（避免截到遮挡窗口）；可改用 WGC")
        if info.client_width <= 0 or info.client_height <= 0:
            raise CaptureError("目标窗口客户区尺寸无效")

        region = {
            "left": info.client_origin[0],
            "top": info.client_origin[1],
            "width": info.client_width,
            "height": info.client_height,
        }
        raw = np.asarray(self._ensure_sct().grab(region), dtype=np.uint8)
        client_bgr = np.ascontiguousarray(raw[:, :, :3])
        if _is_mostly_black(client_bgr):
            raise BlackFrameError("捕获画面接近全黑")

        tf = CanvasTransform(client_origin=info.client_origin, client_size=info.client_size)
        return CapturedFrame(
            image=tf.normalize_image(client_bgr),
            client_image=client_bgr,
            transform=tf,
            source=self.kind,
        )

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


class WgcWindowSource:
    """基于 windows-capture 的常驻后台捕获源（支持非前台与被遮挡窗口）。

    相比旧版“每帧启动一个 Python 子进程”，常驻会话复用同一个 WGC 流，
    grab() 直接读取最新内存帧并自动裁掉标题栏/DWM 边框，延迟通常在毫秒级。
    """

    kind = "wgc"

    def __init__(self, hwnd: int, *, first_frame_timeout_s: float = 3.0) -> None:
        enable_dpi_awareness()
        self.hwnd = int(hwnd)
        self.first_frame_timeout_s = float(first_frame_timeout_s)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._latest_raw: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._closed = False
        self._control = None
        self._start()

    def _start(self) -> None:
        info = window_info(self.hwnd)
        if info is None or not info.is_visible:
            raise CaptureError("目标窗口不存在或不可见")
        if info.is_minimized:
            raise CaptureError("目标窗口已最小化，WGC 暂不支持")
        try:
            from windows_capture import WindowsCapture
        except ImportError as exc:
            raise CaptureError("未安装可选依赖 windows-capture（请安装 extra: wgc）") from exc

        capture = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            secondary_window=False,
            dirty_region=False,
            window_hwnd=self.hwnd,
        )

        @capture.event
        def on_frame_arrived(frame, _control) -> None:
            buf = frame.frame_buffer
            if buf is None or buf.size == 0:
                return
            # 回调内的 buffer 返回后会失效，必须拷贝为独立 BGR 数组
            bgr = np.ascontiguousarray(buf[:, :, :3].copy())
            with self._lock:
                self._latest_raw = bgr
                self._latest_ts = time.monotonic()
            self._event.set()

        @capture.event
        def on_closed() -> None:
            self._closed = True
            self._event.set()

        self._control = capture.start_free_threaded()

    def grab(self, *, wait_timeout_s: float | None = None) -> CapturedFrame:
        timeout = self.first_frame_timeout_s if wait_timeout_s is None else float(wait_timeout_s)
        if not self._event.wait(timeout=timeout):
            raise CaptureError("等待 WGC 首帧超时")
        if self._closed:
            raise CaptureError("WGC 捕获目标窗口已关闭")

        info = window_info(self.hwnd)
        if info is None or not info.is_visible:
            raise CaptureError("目标窗口已丢失或不可见")
        if info.is_minimized:
            raise CaptureError("目标窗口已最小化")

        with self._lock:
            raw = self._latest_raw
            ts = self._latest_ts
        if raw is None or raw.size == 0:
            raise CaptureError("WGC 尚未收到有效帧")

        client_bgr = self._extract_client(raw, info)
        if _is_mostly_black(client_bgr):
            raise BlackFrameError("捕获画面接近全黑")

        tf = CanvasTransform(client_origin=info.client_origin, client_size=info.client_size)
        return CapturedFrame(
            image=tf.normalize_image(client_bgr),
            client_image=client_bgr,
            transform=tf,
            source=self.kind,
            timestamp=ts,
        )

    @staticmethod
    def _extract_client(raw: np.ndarray, info: WindowInfo) -> np.ndarray:
        fh, fw = raw.shape[:2]
        cw, ch = info.client_size
        if (fw, fh) == (cw, ch):
            return raw
        # WGC 窗口项默认对应 DWM EXTENDED_FRAME_BOUNDS，退化时使用 GetWindowRect
        for bounds in (info.ext_bounds, info.rect):
            if bounds is None:
                continue
            bx0, by0, bx1, by1 = bounds
            if (bx1 - bx0, by1 - by0) == (fw, fh):
                return crop_to_client(raw, (bx0, by0), info.client_origin, info.client_size)
        # 兜底：若帧只包含底部客户区和顶部标题栏，无法精确对边时直接报错而不是盲猜坐标
        raise CaptureError(
            f"WGC 帧尺寸 ({fw}x{fh}) 与客户区 ({cw}x{ch})/边框 ({info.ext_bounds}) 不匹配"
        )

    def close(self) -> None:
        self._closed = True
        ctrl = self._control
        self._control = None
        if ctrl is not None:
            try:
                if not ctrl.is_finished():
                    ctrl.stop()
            except Exception:
                pass


def open_window_source(hwnd: int, *, prefer: str = "wgc") -> FrameSource:
    """按偏好打开窗口捕获源（默认优先 WGC，失败自动说明原因并允许切 mss）。"""
    if prefer == "mss":
        return MssClientSource(hwnd)
    if prefer == "wgc":
        return WgcWindowSource(hwnd)
    raise ValueError(f"未知捕获源类型: {prefer}")
