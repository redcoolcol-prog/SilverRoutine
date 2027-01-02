"""极简一条龙任务引擎：面向日常模块的 Python 状态机上下文与注册表。"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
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
                raise StopRequested("无法将游戏窗口切换至前台，已停止操作")
            return
        if self._foreground_check is not None and not self._foreground_check():
            raise StopRequested("游戏窗口不在前台，已停止发送输入")

    def wait_foreground(self, timeout_s: float = 8.0) -> None:
        """确保游戏窗口就绪（提供自动置前时直接唤醒，不再要求手动点击窗口）。"""
        if self.dry_run:
            return
        if self._ensure_foreground is not None:
            self.check_stop()
            if not self._ensure_foreground():
                raise TaskTimeoutError("自动将游戏窗口切至前台失败")
            return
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
    ) -> tuple[CapturedFrame, T]:
        """轮询画面直到 predicate 连续 confirm 帧返回非空结果，否则超时。

        可选传入 max_poll_s 开启静态等待期轮询节拍收敛：未命中且超过 backoff_after_s 后
        平滑放大间隔至 max_poll_s，命中候选帧立刻恢复 poll_s 快速确认；不传时保持恒定频率。
        """
        start_t = self._clock()
        deadline = start_t + max(0.0, timeout_s)
        base_poll = max(0.01, float(poll_s))
        cur_poll = base_poll
        cap_poll = max(base_poll, float(max_poll_s)) if max_poll_s is not None else base_poll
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
