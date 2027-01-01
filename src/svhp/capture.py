"""统一屏幕捕获层：常驻 WGC 后台会话 / mss 前台抓取 / 离线图片回放。

所有 FrameSource.grab() 均返回统一的 Frame，包含：
- image: 归一化到 1920×1080 的纯客户区 BGR 图像（供识别规则统一使用）
- client_image: 裁剪后的原始分辨率纯客户区 BGR 图像
- transform: 客户区 ↔ 参考画布 ↔ 屏幕绝对坐标 的双向映射
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Protocol

import cv2
import numpy as np

from svhp.config import DATA_DIR, is_high_performance_mode
from svhp.coords import CanvasTransform, crop_to_client
from svhp.window import (
    WindowInfo,
    enable_dpi_awareness,
    extended_frame_bounds,
    fast_window_geometry,
    window_info,
)

log = logging.getLogger(__name__)

# WGC 可选属性的最低 Windows Build 门槛：
# - IsCursorCaptureEnabled: Windows 10 2004 (Build 19041)
# - IsBorderRequired:       Windows 11 / Server 2022 (Build 20348)
# 注：secondary_window / dirty_region 需 Windows 11 24H2 (Build 26100+)，
# 不传（保持 None）即可避免在 Win10 及 Win11 21H2~23H2 上报错。
_WGC_CURSOR_CAPTURE_MIN_BUILD = 19041
_WGC_DRAW_BORDER_MIN_BUILD = 20348


class CaptureError(RuntimeError):
    """捕获失败（窗口丢失、最小化、黑帧、依赖缺失等）。"""


class WgcInitError(CaptureError):
    """WGC 捕获会话初始化失败（平台不支持、依赖缺失或后端异常），可安全回退 mss。"""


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
    def set_min_copy_interval(self, interval_s: float) -> float:
        """动态调整 WGC 帧拷贝最小节流间隔并返回旧值（用于战斗高频格挡/闪避检测期临时切 60fps）。"""
        prev = self._min_copy_interval_s
        self._min_copy_interval_s = max(0.0, float(interval_s))
        return prev

    def close(self) -> None: ...


def _is_mostly_black(image: np.ndarray, *, threshold: int = 8, ratio: float = 0.995) -> bool:
    if image.size == 0:
        return True
    h, w = image.shape[:2]
    # 大图按 16px 步长稀疏抽样（1080p 仅检查 ~8k 像素，提速 >200 倍且保持等价判定）
    sample = image[::16, ::16] if (h >= 64 and w >= 64) else image
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY) if sample.ndim == 3 else sample
    return float(np.mean(gray <= threshold)) >= ratio


def _copy_wgc_frame_bgr(buf: np.ndarray) -> np.ndarray:
    """将 WGC 回调缓冲区快速拷贝为独立连续 BGR 数组（4 通道优先用 OpenCV SIMD 转换）。"""
    if buf.ndim == 3 and buf.shape[2] == 4:
        return np.ascontiguousarray(cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR))
    if buf.ndim == 3 and buf.shape[2] >= 3:
        return np.ascontiguousarray(buf[:, :, :3].copy())
    return np.ascontiguousarray(buf.copy())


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

    def set_min_copy_interval(self, interval_s: float) -> float:
        """动态调整 WGC 帧拷贝最小节流间隔并返回旧值（用于战斗高频格挡/闪避检测期临时切 60fps）。"""
        prev = self._min_copy_interval_s
        self._min_copy_interval_s = max(0.0, float(interval_s))
        return prev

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

    def set_min_copy_interval(self, interval_s: float) -> float:
        """动态调整 WGC 帧拷贝最小节流间隔并返回旧值（用于战斗高频格挡/闪避检测期临时切 60fps）。"""
        prev = self._min_copy_interval_s
        self._min_copy_interval_s = max(0.0, float(interval_s))
        return prev

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


def _current_windows_build() -> int | None:
    getver = getattr(sys, "getwindowsversion", None)
    if getver is None:
        return None
    try:
        return int(getver().build)
    except Exception:
        return None


def _wgc_option_profiles(win_build: int | None = None) -> list[dict[str, bool | None]]:
    """按 Windows 版本生成从最理想向最保守降级的 WGC 可选参数列表。"""
    build = _current_windows_build() if win_build is None else int(win_build)
    profiles: list[dict[str, bool | None]] = []
    if build is None or build >= _WGC_DRAW_BORDER_MIN_BUILD:
        profiles.append({"cursor_capture": False, "draw_border": False})
    if build is None or build >= _WGC_CURSOR_CAPTURE_MIN_BUILD:
        profiles.append({"cursor_capture": False, "draw_border": None})
    profiles.append({"cursor_capture": None, "draw_border": None})
    return profiles


def _is_wgc_option_unsupported_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "not supported",
            "capture border",
            "cursor capture",
            "draw_border",
            "cursor_capture",
        )
    )


class WgcWindowSource:
    """基于 windows-capture 的常驻后台捕获源（支持非前台与被遮挡窗口）。

    相比旧版“每帧启动一个 Python 子进程”，常驻会话复用同一个 WGC 流，
    grab() 直接读取最新内存帧并自动裁掉标题栏/DWM 边框，延迟通常在毫秒级。
    """

    kind = "wgc"

    def __init__(
        self,
        hwnd: int,
        *,
        first_frame_timeout_s: float = 3.0,
        min_copy_interval_s: float | None = None,
        idle_pause_after_s: float = 0.8,
    ) -> None:
        enable_dpi_awareness()
        self.hwnd = int(hwnd)
        self.first_frame_timeout_s = float(first_frame_timeout_s)
        default_interval = 0.016 if is_high_performance_mode() else 0.045
        self._min_copy_interval_s = max(0.0, float(default_interval if min_copy_interval_s is None else min_copy_interval_s))
        self._idle_pause_after_s = max(0.1, float(idle_pause_after_s))
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._fresh_event = threading.Event()
        self._latest_raw: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._last_grab_ts: float = time.monotonic()
        self._capture_requested: bool = False
        self._ext_bounds_cache_key: tuple[tuple[int, int, int, int], tuple[int, int], tuple[int, int]] | None = None
        self._ext_bounds_cache_val: tuple[int, int, int, int] | None = None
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
            raise WgcInitError("未安装可选依赖 windows-capture（请安装 extra: wgc）") from exc

        profiles = _wgc_option_profiles()
        last_exc: BaseException | None = None

        for idx, opts in enumerate(profiles):
            self._closed = False
            self._event.clear()
            try:
                capture = WindowsCapture(
                    cursor_capture=opts["cursor_capture"],
                    draw_border=opts["draw_border"],
                    window_hwnd=self.hwnd,
                )

                @capture.event
                def on_frame_arrived(frame, _control) -> None:
                    buf = frame.frame_buffer
                    if buf is None or buf.size == 0:
                        return
                    now = time.monotonic()
                    # 首帧必缓存以兼容完全静止窗口；之后按最小间隔与活跃窗口节流，
                    # 闲置期（如游戏切后台/任务休眠）直接 0 拷贝返回，避免 120/144fps 爆内存带宽与 CPU
                    if self._latest_raw is not None and not self._capture_requested:
                        if (now - self._last_grab_ts) > self._idle_pause_after_s:
                            return
                        if self._min_copy_interval_s > 0.0 and (now - self._latest_ts) < self._min_copy_interval_s:
                            return
                    # 回调内的 buffer 返回后会失效，必须拷贝为独立 BGR 数组
                    bgr = _copy_wgc_frame_bgr(buf)
                    with self._lock:
                        self._latest_raw = bgr
                        self._latest_ts = now
                        self._capture_requested = False
                    self._event.set()
                    self._fresh_event.set()

                @capture.event
                def on_closed() -> None:
                    self._closed = True
                    self._event.set()
                    self._fresh_event.set()

                self._control = capture.start_free_threaded()
                return
            except Exception as exc:  # noqa: BLE001 - windows_capture 原生层抛出裸 Exception
                last_exc = exc
                has_next = idx + 1 < len(profiles)
                if has_next and _is_wgc_option_unsupported_error(exc):
                    log.warning(
                        "WGC 可选特性在当前 Windows 版本不受支持（%s），自动降级参数重试：%s",
                        exc,
                        profiles[idx + 1],
                    )
                    continue
                break

        raise WgcInitError(f"WGC 捕获启动失败：{last_exc}") from last_exc

    def _cached_ext_bounds(
        self,
        rect: tuple[int, int, int, int],
        client_origin: tuple[int, int],
        client_size: tuple[int, int],
    ) -> tuple[int, int, int, int] | None:
        key = (rect, client_origin, client_size)
        if self._ext_bounds_cache_key != key:
            self._ext_bounds_cache_val = extended_frame_bounds(self.hwnd)
            self._ext_bounds_cache_key = key
        return self._ext_bounds_cache_val

    def grab(self, *, wait_timeout_s: float | None = None, normalize: bool = True) -> CapturedFrame:
        timeout = self.first_frame_timeout_s if wait_timeout_s is None else float(wait_timeout_s)
        if not self._event.wait(timeout=timeout):
            raise CaptureError("等待 WGC 首帧超时")
        if self._closed:
            raise CaptureError("WGC 捕获目标窗口已关闭")

        now = time.monotonic()
        stale_threshold = max(self._min_copy_interval_s, 0.12)
        if (now - self._latest_ts) > stale_threshold:
            # 刚从闲置/休眠醒来时按需触发一次新帧锁存（静止窗口 60ms 后自动回退缓存帧，绝不超时）
            self._fresh_event.clear()
            self._capture_requested = True
            self._last_grab_ts = now
            self._fresh_event.wait(timeout=min(0.06, max(0.01, timeout)))
            if self._closed:
                raise CaptureError("WGC 捕获目标窗口已关闭")
        self._last_grab_ts = time.monotonic()

        geom = fast_window_geometry(self.hwnd)
        if geom is None:
            info = window_info(self.hwnd)
            if info is None or not info.is_visible:
                raise CaptureError("目标窗口已丢失或不可见")
            if info.is_minimized:
                raise CaptureError("目标窗口已最小化")
            rect = info.rect
            client_origin = info.client_origin
            client_size = info.client_size
            ext_bounds = info.ext_bounds
        else:
            is_min, _is_fg, rect, client_origin, client_size = geom
            if is_min:
                raise CaptureError("目标窗口已最小化")
            ext_bounds = None

        with self._lock:
            raw = self._latest_raw
            ts = self._latest_ts
        if raw is None or raw.size == 0:
            raise CaptureError("WGC 尚未收到有效帧")

        if ext_bounds is None and (raw.shape[1], raw.shape[0]) != client_size:
            ext_bounds = self._cached_ext_bounds(rect, client_origin, client_size)

        client_bgr = self._extract_client_geom(raw, rect, ext_bounds, client_origin, client_size)
        if _is_mostly_black(client_bgr):
            raise BlackFrameError("捕获画面接近全黑")

        tf = CanvasTransform(client_origin=client_origin, client_size=client_size)
        img = tf.normalize_image(client_bgr) if normalize else client_bgr
        return CapturedFrame(
            image=img,
            client_image=client_bgr,
            transform=tf,
            source=self.kind,
            timestamp=ts,
        )

    @staticmethod
    def _extract_client_geom(
        raw: np.ndarray,
        rect: tuple[int, int, int, int],
        ext_bounds: tuple[int, int, int, int] | None,
        client_origin: tuple[int, int],
        client_size: tuple[int, int],
    ) -> np.ndarray:
        fh, fw = raw.shape[:2]
        cw, ch = client_size
        if (fw, fh) == (cw, ch):
            return raw
        # WGC 窗口项默认对应 DWM EXTENDED_FRAME_BOUNDS，退化时使用 GetWindowRect
        for bounds in (ext_bounds, rect):
            if bounds is None:
                continue
            bx0, by0, bx1, by1 = bounds
            if (bx1 - bx0, by1 - by0) == (fw, fh):
                return crop_to_client(raw, (bx0, by0), client_origin, client_size)
        # 兜底：若帧只包含底部客户区和顶部标题栏，无法精确对边时直接报错而不是盲猜坐标
        raise CaptureError(
            f"WGC 帧尺寸 ({fw}x{fh}) 与客户区 ({cw}x{ch})/边框 ({ext_bounds}) 不匹配"
        )

    @staticmethod
    def _extract_client(raw: np.ndarray, info: WindowInfo) -> np.ndarray:
        return WgcWindowSource._extract_client_geom(
            raw, info.rect, info.ext_bounds, info.client_origin, info.client_size
        )

    def set_min_copy_interval(self, interval_s: float) -> float:
        """动态调整 WGC 帧拷贝最小节流间隔并返回旧值（用于战斗高频格挡/闪避检测期临时切 60fps）。"""
        prev = self._min_copy_interval_s
        self._min_copy_interval_s = max(0.0, float(interval_s))
        return prev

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


_WGC_INFLIGHT_FILE = ".wgc_probe_inflight"
_WGC_DISABLED_FILE = ".wgc_auto_disabled"


def consume_wgc_crash_sentinel(data_dir: Path | None = None) -> bool:
    """检查并消费上次未正常完成的 WGC 启动哨兵；若命中则自动标记禁用 WGC 以防循环闪退。"""
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    inflight = root / _WGC_INFLIGHT_FILE
    disabled = root / _WGC_DISABLED_FILE
    if not inflight.exists():
        return False
    try:
        root.mkdir(parents=True, exist_ok=True)
        disabled.write_text(
            f"auto_disabled_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n",
            encoding="utf-8",
        )
    except OSError:
        pass
    try:
        inflight.unlink(missing_ok=True)
    except OSError:
        pass
    return True


def is_wgc_auto_disabled(data_dir: Path | None = None) -> bool:
    """判断本机是否因历史 WGC 原生闪退被自动切换为 mss 兼容捕获模式。"""
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    consume_wgc_crash_sentinel(root)
    return (root / _WGC_DISABLED_FILE).exists()


def reset_wgc_crash_guard(data_dir: Path | None = None) -> None:
    """清除 WGC 自动禁用标记（用户手动切回自动 WGC 模式时调用）。"""
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    for name in (_WGC_INFLIGHT_FILE, _WGC_DISABLED_FILE):
        try:
            (root / name).unlink(missing_ok=True)
        except OSError:
            pass


@contextmanager
def fast_capture_mode(source: object, interval_s: float = 0.016) -> Iterator[None]:
    """在战斗高频检测窗口内临时降低 WGC 帧节流间隔（如 45ms -> 16ms / 60fps），退出后自动恢复。"""
    setter = getattr(source, "set_min_copy_interval", None)
    if not callable(setter):
        yield
        return
    prev = setter(interval_s)
    try:
        yield
    finally:
        setter(prev)


def open_window_source(
    hwnd: int,
    *,
    prefer: str = "wgc",
    fallback_mss: bool = True,
    guard_dir: Path | None = None,
) -> FrameSource:
    """按偏好打开窗口捕获源（默认优先 WGC；若 WGC 初始化失败或曾发生原生闪退，自动回退 mss 前台捕获）。"""
    if prefer == "mss":
        return MssClientSource(hwnd)
    if prefer == "wgc":
        root = Path(guard_dir) if guard_dir is not None else DATA_DIR
        if fallback_mss and is_wgc_auto_disabled(root):
            log.warning(
                "检测到上次 WGC 原生捕获曾发生异常退出，已自动降级为兼容模式（mss 前台抓图）防闪退；"
                "可在「设置 → 画面捕获模式」中手动重新启用自动 WGC。"
            )
            return MssClientSource(hwnd)

        inflight = root / _WGC_INFLIGHT_FILE
        try:
            root.mkdir(parents=True, exist_ok=True)
            inflight.write_text(f"pid={sys.version_info[:2]} ts={time.time():.3f}\n", encoding="utf-8")
        except OSError:
            inflight = None  # type: ignore[assignment]

        try:
            src = WgcWindowSource(hwnd)
            # 确认至少能安全拿到首帧（原生 Rust 驱动崩溃常发生在首帧到达瞬间），成功后再撤除哨兵
            if not src._event.wait(timeout=min(2.5, src.first_frame_timeout_s)):
                src.close()
                raise WgcInitError("WGC 启动后等待首帧超时")
            if src._closed:
                src.close()
                raise WgcInitError("WGC 捕获会话在首帧阶段即关闭")
            return src
        except WgcInitError as exc:
            if not fallback_mss:
                raise
            log.warning("WGC 捕获不可用（%s），自动回退到 mss 前台捕获", exc)
            return MssClientSource(hwnd)
        finally:
            # 只要进程未在原生层闪退（无论成功、降级或抛出常规 CaptureError），均立即清除哨兵
            if inflight is not None:
                try:
                    inflight.unlink(missing_ok=True)
                except OSError:
                    pass
    raise ValueError(f"未知捕获源类型: {prefer}")
