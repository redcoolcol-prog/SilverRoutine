from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import svhp.capture as capture_mod
from svhp.capture import (
    CaptureError,
    CapturedFrame,
    MssClientSource,
    WgcInitError,
    WgcWindowSource,
    _wgc_option_profiles,
    open_window_source,
)
from svhp.coords import CanvasTransform
from svhp.engine import BotContext
from svhp.input import DryRunInput
from svhp.window import WindowInfo


def _fake_window_info(*, is_visible: bool = True, is_minimized: bool = False) -> WindowInfo:
    return WindowInfo(
        hwnd=12345,
        title="SilverPalace",
        class_name="UnrealWindow",
        pid=4321,
        exe_path="C:\\Game\\Game.exe",
        rect=(0, 0, 1920, 1080),
        ext_bounds=(0, 0, 1920, 1080),
        client_origin=(0, 0),
        client_size=(1920, 1080),
        is_visible=is_visible,
        is_minimized=is_minimized,
        is_foreground=True,
    )


def _install_fake_windows_capture(monkeypatch: pytest.MonkeyPatch, start_fn):
    calls: list[dict] = []

    class FakeControl:
        def __init__(self) -> None:
            self.stopped = False

        def is_finished(self) -> bool:
            return self.stopped

        def stop(self) -> None:
            self.stopped = True

    class FakeWindowsCapture:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            calls.append(kwargs)
            self._handlers: dict[str, object] = {}

        def event(self, fn):
            self._handlers[fn.__name__] = fn
            return fn

        def start_free_threaded(self):
            return start_fn(self.kwargs, FakeControl())

    fake_mod = types.SimpleNamespace(WindowsCapture=FakeWindowsCapture)
    monkeypatch.setitem(sys.modules, "windows_capture", fake_mod)
    monkeypatch.setattr(capture_mod, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(capture_mod, "window_info", lambda hwnd: _fake_window_info())
    return calls


def test_wgc_option_profiles_by_windows_build():
    # Win11 (22000 / 26100): 首选关闭鼠标与黄框，但绝不传 secondary_window / dirty_region
    p_win11 = _wgc_option_profiles(22631)
    assert p_win11 == [
        {"cursor_capture": False, "draw_border": False},
        {"cursor_capture": False, "draw_border": None},
        {"cursor_capture": None, "draw_border": None},
    ]
    assert all("secondary_window" not in p and "dirty_region" not in p for p in p_win11)

    # Win10 22H2 (19045): 跳过 draw_border=False，直接以 draw_border=None 启动
    p_win10_22h2 = _wgc_option_profiles(19045)
    assert p_win10_22h2 == [
        {"cursor_capture": False, "draw_border": None},
        {"cursor_capture": None, "draw_border": None},
    ]

    # 老版 Win10 1909 (18363): 全默认 None
    p_win10_1909 = _wgc_option_profiles(18363)
    assert p_win10_1909 == [{"cursor_capture": None, "draw_border": None}]


def test_wgc_downgrades_when_border_and_cursor_unsupported(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(capture_mod, "_current_windows_build", lambda: 22631)

    def fake_start(kwargs, ctrl):
        if kwargs.get("draw_border") is not None:
            raise Exception(
                "Capture session threw an exception: Graphics capture error: "
                "Toggling the capture border is not supported by the Graphics Capture API on this platform."
            )
        if kwargs.get("cursor_capture") is not None:
            raise Exception(
                "Capture session threw an exception: Graphics capture error: "
                "Toggling cursor capture is not supported by the Graphics Capture API on this platform."
            )
        return ctrl

    calls = _install_fake_windows_capture(monkeypatch, fake_start)
    src = WgcWindowSource(12345)
    try:
        assert len(calls) == 3
        assert calls[0] == {"cursor_capture": False, "draw_border": False, "window_hwnd": 12345}
        assert calls[1] == {"cursor_capture": False, "draw_border": None, "window_hwnd": 12345}
        assert calls[2] == {"cursor_capture": None, "draw_border": None, "window_hwnd": 12345}
    finally:
        src.close()


def test_wgc_win10_build_skips_border_toggle_on_first_try(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(capture_mod, "_current_windows_build", lambda: 19045)
    calls = _install_fake_windows_capture(monkeypatch, lambda kwargs, ctrl: ctrl)

    src = WgcWindowSource(12345)
    try:
        assert calls == [{"cursor_capture": False, "draw_border": None, "window_hwnd": 12345}]
    finally:
        src.close()


def test_open_window_source_falls_back_to_mss_on_wgc_init_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(capture_mod, "_current_windows_build", lambda: 19045)

    def always_fail(kwargs, ctrl):
        raise Exception("Capture session threw an exception: Graphics capture API unavailable")

    _install_fake_windows_capture(monkeypatch, always_fail)

    # fallback_mss=False 时包装为 WgcInitError（也是 CaptureError），不再泄露裸 Exception
    with pytest.raises(WgcInitError):
        open_window_source(12345, prefer="wgc", fallback_mss=False)

    # 默认 fallback_mss=True 时自动回退到 MssClientSource
    src = open_window_source(12345, prefer="wgc")
    assert isinstance(src, MssClientSource)
    assert src.kind == "mss"


def test_open_window_source_does_not_fallback_when_window_minimized(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(capture_mod, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(capture_mod, "window_info", lambda hwnd: _fake_window_info(is_minimized=True))

    with pytest.raises(CaptureError, match="最小化"):
        open_window_source(12345, prefer="wgc")


def test_bot_context_grab_brings_foreground_only_for_live_mss():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tf = CanvasTransform(client_origin=(0, 0), client_size=(1920, 1080))

    class StubSource:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def grab(self) -> CapturedFrame:
            return CapturedFrame(image=img, client_image=img, transform=tf, source=self.kind)

        def close(self) -> None:
            pass

    fg_calls = 0

    def ensure_fg() -> bool:
        nonlocal fg_calls
        fg_calls += 1
        return True

    # 实机 mss：抓帧前自动置前
    ctx_mss = BotContext(
        StubSource("mss"),
        input_backend=DryRunInput(),
        dry_run=False,
        ensure_foreground=ensure_fg,
    )
    ctx_mss.grab()
    assert fg_calls == 1

    # 实机 wgc：不需要为抓帧强行置前
    ctx_wgc = BotContext(
        StubSource("wgc"),
        input_backend=DryRunInput(),
        dry_run=False,
        ensure_foreground=ensure_fg,
    )
    ctx_wgc.grab()
    assert fg_calls == 1

    # 演练模式 mss：不触发实机置前
    ctx_dry = BotContext(
        StubSource("mss"),
        input_backend=DryRunInput(),
        dry_run=True,
        ensure_foreground=ensure_fg,
    )
    ctx_dry.grab()
    assert fg_calls == 1


def test_wgc_callback_throttling_idle_pause_and_on_demand_latch(monkeypatch: pytest.MonkeyPatch):
    """验证 WGC 回调高频节流、闲置期 0 拷贝，以及 grab() 唤醒后按需锁存最新帧。"""
    monkeypatch.setattr(capture_mod, "_current_windows_build", lambda: 19045)
    captured_handlers: dict[str, object] = {}

    class FakeControl:
        def is_finished(self) -> bool:
            return False

        def stop(self) -> None:
            pass

    class FakeWindowsCapture:
        def __init__(self, **_kwargs) -> None:
            pass

        def event(self, fn):
            captured_handlers[fn.__name__] = fn
            return fn

        def start_free_threaded(self):
            return FakeControl()

    copy_calls = 0
    orig_copy = capture_mod._copy_wgc_frame_bgr

    def counting_copy(buf):
        nonlocal copy_calls
        copy_calls += 1
        return orig_copy(buf)

    monkeypatch.setitem(sys.modules, "windows_capture", types.SimpleNamespace(WindowsCapture=FakeWindowsCapture))
    monkeypatch.setattr(capture_mod, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(capture_mod, "window_info", lambda hwnd: _fake_window_info())
    monkeypatch.setattr(capture_mod, "fast_window_geometry", lambda hwnd: (False, True, (0, 0, 1920, 1080), (0, 0), (1920, 1080)))
    monkeypatch.setattr(capture_mod, "_copy_wgc_frame_bgr", counting_copy)

    src = WgcWindowSource(12345, min_copy_interval_s=0.05, idle_pause_after_s=0.2)
    try:
        on_frame = captured_handlers["on_frame_arrived"]
        buf = np.full((1080, 1920, 4), 120, dtype=np.uint8)
        fake_frame = types.SimpleNamespace(frame_buffer=buf)

        # 1) 首帧必须拷贝，紧接着连续到来的高频帧应被 min_copy_interval_s 节流丢弃
        on_frame(fake_frame, None)
        on_frame(fake_frame, None)
        on_frame(fake_frame, None)
        assert copy_calls == 1

        # 2) 模拟长期未 grab（超过 idle_pause_after_s）：新帧到来必须 0 拷贝跳过
        src._last_grab_ts -= 2.0
        src._latest_ts -= 2.0
        on_frame(fake_frame, None)
        assert copy_calls == 1

        # 3) 静止窗口场景调用 grab()：即便无新帧推送也能在短等后安全回退首帧缓存，绝不超时
        got = src.grab(wait_timeout_s=0.2)
        assert got.width == 1920 and got.height == 1080
        assert copy_calls == 1

        # 4) 请求态触发后，下一帧立刻拷贝锁存
        src._capture_requested = True
        on_frame(fake_frame, None)
        assert copy_calls == 2
    finally:
        src.close()


def test_is_mostly_black_sparse_sampling():
    dark = np.zeros((1080, 1920, 3), dtype=np.uint8)
    bright = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    small_dark = np.zeros((32, 32, 3), dtype=np.uint8)
    small_bright = np.full((32, 32, 3), 80, dtype=np.uint8)
    assert capture_mod._is_mostly_black(dark) is True
    assert capture_mod._is_mostly_black(bright) is False
    assert capture_mod._is_mostly_black(small_dark) is True
    assert capture_mod._is_mostly_black(small_bright) is False


def test_wgc_grab_normalize_false_skips_full_frame_resize(monkeypatch: pytest.MonkeyPatch):
    """验证 4K/2K 客户区传 normalize=False 时跳过整帧 1080p 重采样，默认行为保持 1080p 不变。"""
    monkeypatch.setattr(capture_mod, "_current_windows_build", lambda: 19045)
    captured_handlers: dict[str, object] = {}

    class FakeControl:
        def is_finished(self) -> bool:
            return False

        def stop(self) -> None:
            pass

    class FakeWindowsCapture:
        def __init__(self, **_kwargs) -> None:
            pass

        def event(self, fn):
            captured_handlers[fn.__name__] = fn
            return fn

        def start_free_threaded(self):
            return FakeControl()

    norm_calls = 0
    orig_norm = capture_mod.CanvasTransform.normalize_image

    def counting_norm(self, img):
        nonlocal norm_calls
        norm_calls += 1
        return orig_norm(self, img)

    w4k, h4k = 3840, 2160
    info4k = WindowInfo(
        hwnd=12345,
        title="SilverPalace",
        class_name="UnrealWindow",
        pid=4321,
        exe_path="C:\\Game\\Game.exe",
        rect=(0, 0, w4k, h4k),
        ext_bounds=(0, 0, w4k, h4k),
        client_origin=(0, 0),
        client_size=(w4k, h4k),
        is_visible=True,
        is_minimized=False,
        is_foreground=True,
    )
    monkeypatch.setitem(sys.modules, "windows_capture", types.SimpleNamespace(WindowsCapture=FakeWindowsCapture))
    monkeypatch.setattr(capture_mod, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(capture_mod, "window_info", lambda hwnd: info4k)
    monkeypatch.setattr(capture_mod, "fast_window_geometry", lambda hwnd: (False, True, (0, 0, w4k, h4k), (0, 0), (w4k, h4k)))
    monkeypatch.setattr(capture_mod.CanvasTransform, "normalize_image", counting_norm)

    src = WgcWindowSource(12345)
    try:
        on_frame = captured_handlers["on_frame_arrived"]
        buf = np.full((h4k, w4k, 4), 100, dtype=np.uint8)
        on_frame(types.SimpleNamespace(frame_buffer=buf), None)

        # normalize=False：跳过整帧缩放，直接输出原始 4K 尺寸
        raw_frame = src.grab(wait_timeout_s=0.2, normalize=False)
        assert raw_frame.width == w4k and raw_frame.height == h4k
        assert raw_frame.image is raw_frame.client_image
        assert norm_calls == 0

        # 默认 normalize=True：仍缩放到标准 1920x1080
        std_frame = src.grab(wait_timeout_s=0.2)
        assert std_frame.width == 1920 and std_frame.height == 1080
        assert norm_calls == 1
    finally:
        src.close()
