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
