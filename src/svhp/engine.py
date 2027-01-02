"""极简一条龙任务引擎：面向日常模块的 Python 状态机上下文与注册表。"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from svhp.capture import BlackFrameError, CapturedFrame, FrameSource
from svhp.config import DEFAULT_CLICK_COOLDOWN_S, DEFAULT_POLL_INTERVAL_S, DEFAULT_WAIT_TIMEOUT_S, TEMPLATES_DIR
from svhp.coords import NormBox
from svhp.input import DryRunInput, InputBackend, Win32Input, is_stop_hotkey_pressed
from svhp.vision import MatchResult, OcrBox, OcrEngine, find_text, get_default_ocr_engine, match_template

log = logging.getLogger("svhp")
T = TypeVar("T")

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
NORMAL_PRIORITY_CLASS = 0x00000020


@contextlib.contextmanager
def process_priority_guard(below_normal: bool = True) -> Iterator[bool]:
    """实机任务期间临时将本进程优先级设为 BELOW_NORMAL，把 CPU 调度优先让给 UE5 游戏，结束后恢复原级别。

    非 Windows 或 below_normal=False 时为安全 no-op；任何 Win32 异常均静默吞掉，绝不中断业务。
    """
    if not below_normal or os.name != "nt":
        yield False
        return
    prev_cls = NORMAL_PRIORITY_CLASS
    changed = False
    handle = None
    try:
        k32 = ctypes.windll.kernel32
        handle = k32.GetCurrentProcess()
        cur = int(k32.GetPriorityClass(handle) or 0)
        if cur:
            prev_cls = cur
        if prev_cls != BELOW_NORMAL_PRIORITY_CLASS:
            changed = bool(k32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS))
    except Exception:
        changed = False
    try:
        yield changed
    finally:
        if changed and handle is not None:
            try:
                ctypes.windll.kernel32.SetPriorityClass(handle, prev_cls)
            except Exception:
                pass


class StopRequested(RuntimeError):
    """用户按下急停热键或主动取消。"""


class TaskTimeoutError(TimeoutError):
    """等待画面或状态超时。"""


@dataclass(frozen=True)
class TaskSpec:
    id: str
    name: str
    description: str
    fn: Callable[[BotContext], str]


_TASKS: dict[str, TaskSpec] = {}


def register_task(task_id: str, name: str, description: str):
    """装饰器：注册一个可由 CLI/调度器调用的一条龙任务。"""

    def _decorator(fn: Callable[[BotContext], str]) -> Callable[[BotContext], str]:
        _TASKS[task_id] = TaskSpec(id=task_id, name=name, description=description, fn=fn)
        return fn

    return _decorator


def list_tasks() -> list[TaskSpec]:
    return list(_TASKS.values())


def get_task(task_id: str) -> TaskSpec:
    if task_id not in _TASKS:
        raise KeyError(f"未知任务: {task_id}（可选: {', '.join(_TASKS)}）")
    return _TASKS[task_id]


class BotContext:
    """传递给每个日常任务的统一上下文。

    默认 dry_run=True：所有点击/按键/拖拽仅记录日志与计划动作，绝不发送真实输入。
    """

    def __init__(
        self,
        source: FrameSource,
        *,
        ocr: OcrEngine | None = None,
        input_backend: InputBackend | None = None,
        dry_run: bool = True,
        stop_check: Callable[[], bool] | None = None,
        templates_dir: Path = TEMPLATES_DIR,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        foreground_check: Callable[[], bool] | None = None,
        ensure_foreground: Callable[[], bool] | None = None,
        poll_interval_scale: float = 1.0,
    ) -> None:
        self.source = source
        self.ocr = ocr or get_default_ocr_engine()
        self.dry_run = bool(dry_run)
        self.input: InputBackend = input_backend if input_backend is not None else DryRunInput()
        self._stop_check = stop_check or is_stop_hotkey_pressed
        self.templates_dir = Path(templates_dir)
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._foreground_check = foreground_check
        self._ensure_foreground = ensure_foreground
        self.poll_interval_scale = max(0.5, min(3.0, float(poll_interval_scale or 1.0)))
        self.last_frame: CapturedFrame | None = None

    # ---------- 基础控制 ----------
    def check_stop(self) -> None:
        if self._stop_check():
            raise StopRequested("检测到急停热键（F8），已中止任务")

    def sleep(self, seconds: float) -> None:
        """可被 F8 急停即时打断的等待。"""
        deadline = self._clock() + max(0.0, float(seconds))
        while True:
            self.check_stop()
            remain = deadline - self._clock()
            if remain <= 0:
                return
            self._sleep(min(0.05, remain))

    def _guard_live_input(self, *, need_foreground: bool = True) -> None:
        self.check_stop()
        if self.dry_run:
            return
        if self._ensure_foreground is not None:
            if need_foreground and not self._ensure_foreground():
                # 偶发前台焦点锁抖动：短停顿后补试一次，期间持续响应 F8 急停
                self.sleep(0.25)
                if not self._ensure_foreground():
                    raise StopRequested("无法将游戏窗口切换至前台，已停止操作")
            return
        if self._foreground_check is not None and not self._foreground_check():
            raise StopRequested("游戏窗口不在前台，已停止发送输入")

    def wait_foreground(self, timeout_s: float = 8.0) -> None:
        """确保游戏窗口就绪（提供自动置前时在超时窗口内多次重试，避免偶发前台焦点锁直接触发 SR-1004）。"""
        if self.dry_run:
            return
        if self._ensure_foreground is not None:
            deadline = self._clock() + max(0.5, float(timeout_s))
            for attempt in range(3):
                self.check_stop()
                if self._ensure_foreground():
                    return
                if attempt >= 2 or self._clock() >= deadline:
                    break
                log.info("自动切游戏窗口至前台未立即生效，0.35s 后重试 (%d/3)...", attempt + 2)
                self.sleep(min(0.35, max(0.05, deadline - self._clock())))
            raise TaskTimeoutError("自动将游戏窗口切至前台失败")
        if self._foreground_check is None or self._foreground_check():
            return
        log.info("等待游戏窗口切到前台（请在 %.0fs 内点击游戏窗口，按 F8 急停）...", timeout_s)
        deadline = self._clock() + max(0.0, float(timeout_s))
        while not self._foreground_check():
            self.check_stop()
            if self._clock() >= deadline:
                raise TaskTimeoutError(f"等待游戏窗口切到前台超时（{timeout_s:.1f}s）")
            self.sleep(0.2)

    # ---------- 视觉观察 ----------
    def grab(self) -> CapturedFrame:
        self.check_stop()
        if (
            getattr(self.source, "kind", None) == "mss"
            and not self.dry_run
            and self._ensure_foreground is not None
        ):
            self._ensure_foreground()
        frame = self.source.grab()
        self.last_frame = frame
        return frame

    def read_ocr(
        self,
        frame: CapturedFrame | None = None,
        *,
        roi: NormBox | None = None,
        use_cache: bool | None = None,
    ) -> list[OcrBox]:
        f = frame or self.grab()
        if use_cache is None:
            return self.ocr.read(f.image, roi=roi)
        return self.ocr.read(f.image, roi=roi, use_cache=use_cache)

    def find_text(
        self,
        targets: str | list[str] | tuple[str, ...],
        *,
        frame: CapturedFrame | None = None,
        roi: NormBox | None = None,
        min_confidence: float = 0.65,
        exact: bool = False,
        use_cache: bool | None = None,
    ) -> MatchResult | None:
        f = frame or self.grab()
        lines = self.read_ocr(f, roi=roi, use_cache=use_cache)
        return find_text(lines, targets, min_confidence=min_confidence, exact=exact)

    def find_template(
        self,
        template: str | Path,
        *,
        frame: CapturedFrame | None = None,
        roi: NormBox | None = None,
        threshold: float = 0.82,
        scales: tuple[float, ...] = (1.0,),
    ) -> MatchResult | None:
        f = frame or self.grab()
        path = Path(template)
        if not path.is_absolute():
            path = self.templates_dir / path
        return match_template(f.image, path, roi=roi, threshold=threshold, scales=scales, label=path.stem)

    def wait_for(
        self,
        predicate: Callable[[CapturedFrame], T | None],
        *,
        timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
        poll_s: float = DEFAULT_POLL_INTERVAL_S,
        max_poll_s: float | None = None,
        backoff_after_s: float = 2.0,
        confirm: int = 1,
        desc: str = "目标状态",
        realtime: bool = False,
    ) -> tuple[CapturedFrame, T]:
        """轮询画面直到 predicate 连续 confirm 帧返回非空结果，否则超时。

        - ``realtime=False``（默认）：遵循 ``self.poll_interval_scale`` 放宽非实时等待轮询节拍，减轻低配 CPU 占用；
        - ``realtime=True``：显式豁免缩放（用于战斗 QTE / 希尔伯特子弹时间 / 红藤实时读牌等强实时环节）；
        - 可选传入 ``max_poll_s`` 开启静态等待期轮询节拍收敛。
        """
        start_t = self._clock()
        deadline = start_t + max(0.0, timeout_s)
        scale = 1.0 if realtime else max(0.5, min(3.0, float(self.poll_interval_scale or 1.0)))
        base_poll = max(0.01, float(poll_s) * scale)
        cur_poll = base_poll
        cap_poll = max(base_poll, float(max_poll_s) * scale) if max_poll_s is not None else base_poll
        streak = 0
        need = max(1, int(confirm))
        black_logged = False
        while True:
            try:
                frame = self.grab()
            except BlackFrameError:
                streak = 0
                if not black_logged:
                    log.info("检测到全黑过场帧，等待「%s」加载完成...", desc)
                    black_logged = True
                now = self._clock()
                if now >= deadline:
                    raise TaskTimeoutError(f"等待「{desc}」超时（持续黑屏 {timeout_s:.1f}s）")
                if cap_poll > base_poll and (now - start_t) >= backoff_after_s:
                    cur_poll = min(cap_poll, cur_poll * 1.25)
                self.sleep(cur_poll)
                continue
            black_logged = False
            result = predicate(frame)
            if result is not None:
                streak += 1
                cur_poll = base_poll
                if streak >= need:
                    return frame, result
            else:
                streak = 0
            now = self._clock()
            if now >= deadline:
                raise TaskTimeoutError(f"等待「{desc}」超时（{timeout_s:.1f}s）")
            if streak == 0 and cap_poll > base_poll and (now - start_t) >= backoff_after_s:
                cur_poll = min(cap_poll, cur_poll * 1.25)
            self.sleep(cur_poll)

    def wait_until(
        self,
        predicate: Callable[[CapturedFrame], T | None],
        *,
        timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
        poll_interval: float = DEFAULT_POLL_INTERVAL_S,
        max_poll_s: float | None = None,
        backoff_after_s: float = 2.0,
        confirm: int = 1,
        desc: str = "目标状态",
        realtime: bool = False,
    ) -> tuple[CapturedFrame, T]:
        """``wait_for`` 的语义别名，支持 ``realtime=True`` 显式豁免低配轮询放宽。"""
        return self.wait_for(
            predicate,
            timeout_s=timeout_s,
            poll_s=poll_interval,
            max_poll_s=max_poll_s,
            backoff_after_s=backoff_after_s,
            confirm=confirm,
            desc=desc,
            realtime=realtime,
        )

    # ---------- 动作执行（输入坐标统一从 1920×1080 参考画布映射回屏幕） ----------
    def click_match(
        self,
        match: MatchResult,
        frame: CapturedFrame | None = None,
        *,
        button: str = "left",
        cooldown_s: float = DEFAULT_CLICK_COOLDOWN_S,
    ) -> tuple[int, int]:
        self._guard_live_input()
        f = frame or self.last_frame
        if f is None:
            raise RuntimeError("没有可用帧，无法将识别坐标映射到屏幕")
        sx, sy = f.transform.ref_to_screen(match.center[0], match.center[1])
        mode = "演练" if self.dry_run else "实机"
        log.info("[%s] 点击 %s (conf=%.3f) ref=%s -> screen=(%d, %d)", mode, match.label, match.confidence, match.center, sx, sy)
        self.input.click(sx, sy, button=button)
        if cooldown_s > 0 and not self.dry_run:
            self.sleep(cooldown_s)
        return sx, sy

    def click_norm(
        self,
        nx: float,
        ny: float,
        *,
        button: str = "left",
        cooldown_s: float = DEFAULT_CLICK_COOLDOWN_S,
        instant: bool = False,
        hold_s: float | None = None,
    ) -> tuple[int, int]:
        self._guard_live_input()
        f = self.last_frame or self.grab()
        sx, sy = f.transform.norm_to_screen(nx, ny)
        mode = "演练" if self.dry_run else "实机"
        log.info("[%s] 点击比例坐标 (%.3f, %.3f) button=%s -> screen=(%d, %d)", mode, nx, ny, button, sx, sy)
        if isinstance(self.input, Win32Input):
            if hold_s is not None:
                self.input.click(sx, sy, button=button, hold_s=hold_s, instant=instant)
            else:
                self.input.click(sx, sy, button=button, instant=instant)
        elif hold_s is not None:
            self.input.click(sx, sy, button=button, hold_s=hold_s)
        else:
            self.input.click(sx, sy, button=button)
        if cooldown_s > 0 and not self.dry_run:
            self.sleep(cooldown_s)
        return sx, sy

    def click_text(
        self,
        targets: str | list[str] | tuple[str, ...],
        *,
        roi: NormBox | None = None,
        min_confidence: float = 0.65,
        timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
        confirm: int = 1,
    ) -> MatchResult:
        frame, hit = self.wait_for(
            lambda f: self.find_text(targets, frame=f, roi=roi, min_confidence=min_confidence),
            timeout_s=timeout_s,
            confirm=confirm,
            desc=f"文字 {targets}",
        )
        self.click_match(hit, frame)
        return hit

    def click_template(
        self,
        template: str | Path,
        *,
        roi: NormBox | None = None,
        threshold: float = 0.82,
        timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
        confirm: int = 1,
    ) -> MatchResult:
        frame, hit = self.wait_for(
            lambda f: self.find_template(template, frame=f, roi=roi, threshold=threshold),
            timeout_s=timeout_s,
            confirm=confirm,
            desc=f"模板 {template}",
        )
        self.click_match(hit, frame)
        return hit

    def press(self, key: str, *, hold_s: float = 0.05, cooldown_s: float = DEFAULT_CLICK_COOLDOWN_S) -> None:
        self._guard_live_input(need_foreground=not getattr(self.input, "background_keys", False))
        mode = "演练" if self.dry_run else "实机"
        log.info("[%s] 按键 %s (hold=%.2fs)", mode, key, hold_s)
        self.input.press(key, hold_s=hold_s)
        if cooldown_s > 0 and not self.dry_run:
            self.sleep(cooldown_s)

    def hold_key(self, key: str, duration_s: float, *, cooldown_s: float = 0.05) -> None:
        """按住指定按键一段时间（支持 F8 急停并保证异常退出必释放按键）。"""
        self._guard_live_input(need_foreground=True)
        self.input.key_down(key)
        try:
            if not self.dry_run:
                self.sleep(max(0.02, float(duration_s)))
        finally:
            self.input.key_up(key)
        if cooldown_s > 0 and not self.dry_run:
            self.sleep(cooldown_s)

    def move_rel(self, dx: int, dy: int = 0, *, cooldown_s: float = 0.12) -> None:
        """发送相对鼠标位移（用于 3D 镜头微调）。"""
        self._guard_live_input(need_foreground=True)
        mode = "演练" if self.dry_run else "实机"
        log.info("[%s] 视角移动 rel=(%d, %d)", mode, int(dx), int(dy))
        self.input.move_rel(int(dx), int(dy))
        if cooldown_s > 0 and not self.dry_run:
            self.sleep(cooldown_s)

    def drag_norm(
        self,
        nx0: float,
        ny0: float,
        nx1: float,
        ny1: float,
        *,
        duration_s: float = 0.42,
        steps: int = 14,
        cooldown_s: float = 0.35,
    ) -> None:
        """按比例坐标执行鼠标拖拽（用于横版/竖版列表平滑翻页）。"""
        self._guard_live_input(need_foreground=True)
        f = self.last_frame or self.grab()
        sx0, sy0 = f.transform.norm_to_screen(nx0, ny0)
        sx1, sy1 = f.transform.norm_to_screen(nx1, ny1)
        mode = "演练" if self.dry_run else "实机"
        log.info(
            "[%s] 拖拽比例坐标 (%.3f, %.3f) -> (%.3f, %.3f) screen=(%d, %d)->(%d, %d)",
            mode, nx0, ny0, nx1, ny1, sx0, sy0, sx1, sy1,
        )
        self.input.drag(sx0, sy0, sx1, sy1, duration_s=duration_s, steps=steps)
        if cooldown_s > 0 and not self.dry_run:
            self.sleep(cooldown_s)

    def scroll_norm(
        self,
        nx: float,
        ny: float,
        clicks: int,
        *,
        cooldown_s: float = 0.35,
    ) -> None:
        """按比例坐标执行鼠标滚轮滚动（clicks<0 向下滚，clicks>0 向上滚）。"""
        self._guard_live_input(need_foreground=True)
        f = self.last_frame or self.grab()
        sx, sy = f.transform.norm_to_screen(nx, ny)
        mode = "演练" if self.dry_run else "实机"
        log.info("[%s] 滚轮比例坐标 (%.3f, %.3f) clicks=%d -> screen=(%d, %d)", mode, nx, ny, int(clicks), sx, sy)
        self.input.scroll(sx, sy, int(clicks))
        if cooldown_s > 0 and not self.dry_run:
            self.sleep(cooldown_s)
