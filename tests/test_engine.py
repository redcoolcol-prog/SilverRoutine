from __future__ import annotations

import numpy as np
import pytest

from svhp.capture import ImageFileSource
from svhp.engine import BotContext, StopRequested, TaskTimeoutError, get_task, list_tasks
from svhp.input import DryRunInput
from svhp.vision import OcrBox
import svhp.tasks  # noqa: F401


class FakeOcr:
    def __init__(self, script: list[list[OcrBox]]) -> None:
        self._script = script
        self.calls = 0

    def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
        idx = min(self.calls, len(self._script) - 1)
        self.calls += 1
        return self._script[idx]


def test_builtin_title_screen_task_registered():
    ids = {t.id for t in list_tasks()}
    assert "title_screen" in ids
    assert get_task("title_screen").name


def test_title_screen_dry_run_maps_coordinates():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ocr = FakeOcr(
        [
            [
                OcrBox("白银之城", 0.95, ((760, 260), (1160, 260), (1160, 320), (760, 320))),
                OcrBox("CLICK TO START", 0.98, ((800, 740), (1120, 740), (1120, 780), (800, 780))),
            ]
        ]
    )
    dry = DryRunInput()
    ctx = BotContext(ImageFileSource(img), ocr=ocr, input_backend=dry, dry_run=True)
    msg = get_task("title_screen").fn(ctx)
    assert "演练" in msg
    assert len(dry.actions) == 1
    # 1920x1080 参考画布中心 (960, 760) 应精确映射到 1280x720 的 (640, 507)
    assert dry.actions[0]["x"] == 640
    assert dry.actions[0]["y"] == 507


def _fast_time_kwargs() -> dict:
    now = [0.0]
    return {
        "sleep_fn": lambda dt: now.__setitem__(0, now[0] + max(0.0, float(dt))),
        "clock_fn": lambda: now[0],
    }


def test_wait_for_requires_consecutive_confirm_frames():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ctx = BotContext(ImageFileSource(img), **_fast_time_kwargs())
    seq = iter([None, "ok", None, "ok", "ok"])
    _frame, hit = ctx.wait_for(lambda _f: next(seq), confirm=2, timeout_s=5.0, desc="稳定出现")
    assert hit == "ok"


def test_wait_for_timeout_and_stop_hotkey():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    t = [0.0]

    def clock() -> float:
        t[0] += 0.6
        return t[0]

    ctx = BotContext(ImageFileSource(img), clock_fn=clock, sleep_fn=lambda _: None)
    with pytest.raises(TaskTimeoutError):
        ctx.wait_for(lambda _f: None, timeout_s=1.0, desc="永不出现")

    stop_ctx = BotContext(ImageFileSource(img), stop_check=lambda: True)
    with pytest.raises(StopRequested):
        stop_ctx.grab()


def test_ensure_foreground_auto_activates_on_click_but_not_background_key():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class BgKeyInput(DryRunInput):
        background_keys = True

    calls: list[str] = []
    inp = BgKeyInput()
    ctx = BotContext(
        ImageFileSource(img),
        input_backend=inp,
        dry_run=False,
        ensure_foreground=lambda: (calls.append("fg") or True),
        **_fast_time_kwargs(),
    )
    ctx.press("ESC", cooldown_s=0)
    assert calls == []
    ctx.click_norm(0.5, 0.5, cooldown_s=0)
    assert calls == ["fg"]
    ctx.wait_foreground(timeout_s=1.0)
    assert calls == ["fg", "fg"]


def test_wait_for_poll_backoff_and_reset_on_candidate():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    now = [0.0]
    waits: list[float] = []

    def clock() -> float:
        return now[0]

    seq = iter([None, None, None, None, None, None, None, "hit", "hit"])
    ctx = BotContext(ImageFileSource(img), clock_fn=clock, sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt))
    orig_sleep = ctx.sleep

    def spy_sleep(seconds: float) -> None:
        waits.append(round(seconds, 3))
        orig_sleep(seconds)

    ctx.sleep = spy_sleep  # type: ignore[method-assign]
    _f, val = ctx.wait_for(
        lambda _f: next(seq),
        timeout_s=10.0,
        poll_s=0.4,
        max_poll_s=1.0,
        backoff_after_s=1.0,
        confirm=2,
        desc="测试节拍收敛",
    )
    assert val == "hit"
    # 前期保持 0.4s，超过 1.0s 后收敛放大，出现候选帧后立即回到 0.4s
    assert waits[0] == 0.4
    assert max(waits) > 0.4
    assert max(waits) <= 1.0
    assert waits[-1] == 0.4


def test_wait_foreground_and_guard_retry_transient_failure():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    attempts = [0]

    def flaky_fg() -> bool:
        attempts[0] += 1
        return attempts[0] >= 2

    ctx = BotContext(
        ImageFileSource(img),
        input_backend=DryRunInput(),
        dry_run=False,
        ensure_foreground=flaky_fg,
        **_fast_time_kwargs(),
    )
    ctx.wait_foreground(timeout_s=5.0)
    assert attempts[0] == 2

    # 持续失败时在重试 3 次后抛出 TaskTimeoutError
    always_fail = [0]
    ctx_fail = BotContext(
        ImageFileSource(img),
        input_backend=DryRunInput(),
        dry_run=False,
        ensure_foreground=lambda: (always_fail.__setitem__(0, always_fail[0] + 1) or False),
        **_fast_time_kwargs(),
    )
    with pytest.raises(TaskTimeoutError, match="自动将游戏窗口切至前台失败"):
        ctx_fail.wait_foreground(timeout_s=5.0)
    assert always_fail[0] == 3


def test_bot_context_poll_interval_scale_and_realtime_exemption():
    """验证低配 poll_interval_scale 放宽常规等待轮询，同时 realtime=True 显式豁免不降速。"""
    import numpy as np
    from svhp.capture import ImageFileSource
    from svhp.engine import BotContext, process_priority_guard

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    src = ImageFileSource(img)

    # 1) 常规非实时 wait_until：按 poll_interval_scale=2.0 放宽轮询节拍
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    ctx = BotContext(
        src,
        dry_run=True,
        stop_check=lambda: False,
        sleep_fn=fake_sleep,
        clock_fn=lambda: now[0],
        poll_interval_scale=2.0,
    )
    calls = [0]

    def _hit_on_third(_f):
        calls[0] += 1
        return "ok" if calls[0] >= 3 else None

    _, val = ctx.wait_until(_hit_on_third, timeout_s=5.0, poll_interval=0.2, realtime=False)
    assert val == "ok"
    # 2 次未命中各等待 0.2 * 2.0 = 0.4s -> 总睡眠 ~0.8s
    assert abs(sum(sleeps) - 0.8) < 1e-6

    # 2) realtime=True（战斗 QTE / 子弹时间 / 红藤读牌豁免）：保持原速 0.2s
    sleeps.clear()
    calls[0] = 0
    _, val2 = ctx.wait_until(_hit_on_third, timeout_s=5.0, poll_interval=0.2, realtime=True)
    assert val2 == "ok"
    assert abs(sum(sleeps) - 0.4) < 1e-6

    # 3) process_priority_guard：below_normal=False 安全 no-op；True 可安全进入与恢复
    with process_priority_guard(below_normal=False) as changed_no:
        assert changed_no is False
    with process_priority_guard(below_normal=True) as changed_yes:
        assert isinstance(changed_yes, bool)
