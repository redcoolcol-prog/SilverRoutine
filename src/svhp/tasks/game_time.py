"""游戏内时间检测与自动调至深夜 0:00 模块（提升室外大空地奖励光团识别率）。

安全与校准原则（基于 1920×1080 纯客户区实拍）：
- Esc 菜单右上「危情等级」旁显示当前游戏时间（如 1:22 / 14:30），直接复用既有菜单无需多余跳转；
- 若当前已在深夜时段（22:00 ~ 03:59）则直接跳过，零额外耗时；
- 白天/黄昏时段（04:00 ~ 21:59）自动点击时间入口进入表盘，按右侧「目标时间」无缓存 OCR 闭环
  双向拖动至 0:00（向上拖增大时间，拖过头则向下回退），点击「确认」并等待过场动画回到大世界。
"""

from __future__ import annotations

import logging
import re

import numpy as np

from svhp.capture import BlackFrameError
from svhp.coords import NormBox
from svhp.engine import BotContext, TaskTimeoutError
from svhp.tasks.nav import detect_page, open_menu
from svhp.vision import MatchResult, OcrBox, OcrEngine, find_text

log = logging.getLogger("svhp")

# ---------- 1920×1080 实拍校准 ROI ----------
ROI_MENU_CLOCK: NormBox = (0.71, 0.14, 0.83, 0.23)        # Esc 菜单右上「危情等级」旁时间块
MENU_CLOCK_NORM: tuple[float, float] = (0.768, 0.185)     # 时间块中心兜底点击坐标
ROI_TIME_TITLE: NormBox = (0.01, 0.02, 0.16, 0.12)        # 时间页左上「时间」标题
ROI_TIME_CURRENT: NormBox = (0.75, 0.31, 0.89, 0.39)      # 时间页右侧「当前时间」数字（如 1:43）
ROI_TIME_TARGET: NormBox = (0.75, 0.54, 0.89, 0.62)       # 时间页右侧「目标时间」数字（如 2:00 / 0:00）
ROI_TIME_CONFIRM: NormBox = (0.60, 0.86, 0.84, 0.96)      # 时间页底部「确认」按钮
ROI_TIME_TRANSITION: NormBox = (0.36, 0.48, 0.64, 0.70)   # 确认后「时间流逝」过场动画区

WHEEL_DRAG_X: float = 0.365                               # 左侧数字列中心 X（可稳定上下拖动）
NIGHT_START_HOUR: int = 22                                # 深夜免调起始小时（含 22:00）
NIGHT_END_HOUR: int = 4                                   # 深夜免调结束小时（不含 04:00，即 22:00~03:59）

_CLOCK_HM_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:：.]\s*(\d{2})(?!\d)")


def _read_ocr_fresh(ctx: BotContext, frame, *, roi: NormBox) -> list[OcrBox]:
    """绕过 OCR 静态帧缓存读取时间数字（兼容单测简化 OCR 替身）。"""
    try:
        return ctx.read_ocr(frame, roi=roi, use_cache=False)
    except TypeError:
        return ctx.read_ocr(frame, roi=roi)


def parse_clock_hm(lines: list[OcrBox]) -> tuple[int, int] | None:
    """从 OCR 文本行解析 `小时:分钟`（支持 0:00 / 00:00 / 1:22 / 23:00，忽略中文前后缀）。"""
    for line in lines:
        if line.confidence < 0.60:
            continue
        m = _CLOCK_HM_RE.search(line.text.strip())
        if not m:
            continue
        hour, minute = int(m.group(1)), int(m.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return hour, minute
    return None


def find_clock_box(lines: list[OcrBox]) -> tuple[tuple[int, int], MatchResult] | None:
    """在 Esc 菜单右上时间 ROI 中同时返回解析出的 (hour, minute) 与可点击的 MatchResult。"""
    for line in lines:
        if line.confidence < 0.60:
            continue
        m = _CLOCK_HM_RE.search(line.text.strip())
        if not m:
            continue
        hour, minute = int(m.group(1)), int(m.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            hit = find_text([line], [line.text], min_confidence=0.60)
            if hit is not None:
                return (hour, minute), hit
    return None


def is_night_time(hour: int, minute: int = 0) -> bool:
    """判断是否处于深夜免调时段（22:00 ~ 03:59），此时大世界已天黑、无需再调时间。"""
    h = int(hour) % 24
    _ = minute
    return h >= NIGHT_START_HOUR or h < NIGHT_END_HOUR


def is_time_adjust_page(image: np.ndarray, ocr: OcrEngine) -> bool:
    """判断当前是否位于「时间」表盘调节页。"""
    title_hit = find_text(ocr.read(image, roi=ROI_TIME_TITLE), ["时间"], min_confidence=0.65)
    if title_hit is None:
        return False
    confirm_hit = find_text(ocr.read(image, roi=ROI_TIME_CONFIRM), ["确认"], min_confidence=0.70)
    return confirm_hit is not None


def _plan_wheel_drag(delta_hours: int, *, gain: float = 1.0) -> tuple[float, float]:
    """根据与目标 0:00 的小时差规划纵向拖动起止 Y（全程保持在左侧刻度圆弧热区 y∈[0.34, 0.68]）。"""
    mag = abs(int(delta_hours))
    if mag >= 5:
        base_dy = 0.30
    elif mag >= 3:
        base_dy = 0.22
    elif mag == 2:
        base_dy = 0.16
    else:
        base_dy = 0.11
    dy = min(0.36, max(0.09, base_dy * max(0.8, min(1.6, float(gain)))))
    center_y = 0.51
    half = dy * 0.5
    if delta_hours > 0:
        # 往未来调（增加小时）：在圆弧热区内从下往上拖（如 0.66 -> 0.36）
        return min(0.69, center_y + half), max(0.33, center_y - half)
    # 拖过头回退（减少小时）：在圆弧热区内从上往下拖（如 0.36 -> 0.66）
    return max(0.33, center_y - half), min(0.69, center_y + half)


def ensure_night_time_for_stamina(
    ctx: BotContext,
    *,
    max_drags: int = 18,
    transition_timeout_s: float = 24.0,
) -> str:
    """清体力前检测游戏时间：已在 22:00~03:59 则跳过，否则自动拖至 0:00 确认并等过场回大世界。"""
    if ctx.dry_run:
        return "[演练] 清体力前检查游戏时间，非深夜时段将自动调至 0:00"

    # 1) 打开或复用 Esc 菜单读取当前时间
    frame = ctx.grab()
    if detect_page(frame.image, ctx.ocr).page != "menu":
        open_menu(ctx)
        frame = ctx.grab()

    clock_lines = _read_ocr_fresh(ctx, frame, roi=ROI_MENU_CLOCK)
    found = find_clock_box(clock_lines)
    if found is None:
        log.warning("Esc 菜单右上未识别到当前游戏时间，跳过自动调时间直接继续清体力")
        return "未识别到游戏时间（已跳过）"

    (cur_h, cur_m), clock_hit = found
    if is_night_time(cur_h, cur_m):
        log.info("当前游戏时间 %d:%02d 已处于深夜时段（22:00~03:59），无需调整时间", cur_h, cur_m)
        return f"当前 {cur_h}:{cur_m:02d} 已是深夜（跳过调时间）"

    log.info("当前游戏时间 %d:%02d（白天/黄昏），准备进入时间页面调至深夜 0:00...", cur_h, cur_m)
    ctx.click_match(clock_hit, frame, cooldown_s=0.7)

    # 2) 等待进入时间调节页
    time_frame, _ = ctx.wait_for(
        lambda f: True if is_time_adjust_page(f.image, ctx.ocr) else None,
        timeout_s=8.0,
        poll_s=0.4,
        desc="时间调节页面",
    )

    # 3) 双向闭环拖动左侧数字列，直到右侧「目标时间」变为 0:00
    crossed_zero = False
    prev_h: int | None = None
    stagnant_count = 0
    gain = 1.0
    reached_zero = False

    for step in range(max(1, int(max_drags)) + 1):
        ctx.check_stop()
        tgt = parse_clock_hm(_read_ocr_fresh(ctx, time_frame, roi=ROI_TIME_TARGET))
        if tgt is None:
            ctx.sleep(0.3)
            time_frame = ctx.grab()
            tgt = parse_clock_hm(_read_ocr_fresh(ctx, time_frame, roi=ROI_TIME_TARGET))
        if tgt is None:
            log.warning("时间调节页未能读取右侧「目标时间」数字，取消本次调时间")
            ctx.press("ESC", cooldown_s=0.6)
            return "读取目标时间失败（已跳过）"

        tgt_h, tgt_m = tgt
        if tgt_h == 0:
            log.info("目标时间已精准对准 %d:%02d（第 %d 次调整完成）", tgt_h, tgt_m, step)
            reached_zero = True
            break
        if step >= max_drags:
            break

        if prev_h is not None:
            if prev_h >= 18 and 1 <= tgt_h <= 6:
                crossed_zero = True
            elif prev_h <= 6 and tgt_h >= 18:
                crossed_zero = False
            if tgt_h == prev_h:
                stagnant_count += 1
                gain = min(1.8, 1.0 + stagnant_count * 0.35)
            else:
                stagnant_count = 0
                gain = 1.0

        delta_h = -tgt_h if (crossed_zero and 1 <= tgt_h <= 6) else (24 - tgt_h)
        y0, y1 = _plan_wheel_drag(delta_h, gain=gain)
        direction = "向上推进" if delta_h > 0 else "向下回退"
        log.info(
            "当前目标时间 %d:%02d，距离 0:00 差 %+d 小时，%s拖动 (%.2f -> %.2f) (%d/%d)...",
            tgt_h, tgt_m, delta_h, direction, y0, y1, step + 1, max_drags,
        )
        ctx.drag_norm(WHEEL_DRAG_X, y0, WHEEL_DRAG_X, y1, duration_s=0.46, steps=20, cooldown_s=0.65)
        prev_h = tgt_h
        try:
            time_frame = ctx.grab()
        except BlackFrameError:
            ctx.sleep(0.4)
            time_frame = ctx.grab()

    if not reached_zero:
        log.warning("拖动 %d 次后仍未精准停在 0:00，按 ESC 安全退出时间页继续清体力", max_drags)
        ctx.press("ESC", cooldown_s=0.6)
        return "调时间未达 0:00（已跳过）"

    # 4) 点击底部「确认」并等待「时间流逝」过场动画回到大世界
    confirm_hit = find_text(_read_ocr_fresh(ctx, time_frame, roi=ROI_TIME_CONFIRM), ["确认"], min_confidence=0.70)
    if confirm_hit is not None:
        ctx.click_match(confirm_hit, time_frame, cooldown_s=0.8)
    else:
        ctx.click_norm(0.721, 0.915, cooldown_s=0.8)

    log.info("已点击「确认」，等待时间流逝过场动画结束并返回大世界...")
    try:
        ctx.wait_for(
            lambda f: True if detect_page(f.image, ctx.ocr).page == "hud" else None,
            timeout_s=transition_timeout_s,
            poll_s=0.5,
            desc="时间流逝过场结束并返回大世界",
        )
    except TaskTimeoutError:
        log.warning("等待时间流逝过场返回大世界超时（%.0fs），尝试继续后续流程", transition_timeout_s)
    ctx.sleep(0.6)
    return f"已将游戏时间由 {cur_h}:{cur_m:02d} 调整至 0:00"
