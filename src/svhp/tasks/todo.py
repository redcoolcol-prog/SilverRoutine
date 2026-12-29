"""待办事项（城中漫游）日常奖励检查与领取（基于 1920×1080 纯客户区画布）。

实测特征（避开左上角监控 OSD 遮挡与左下角 x<0.25, y>0.95 的 UID 区域）：
- 顶部页签栏 (0.12, 0.17, 0.88, 0.26)：含「城中漫游」「历练」「假想实验」等（conf=1.00）
- 右侧按钮列 (0.72, 0.28, 0.88, 0.83)：可领任务为「领取」（conf=1.00），未完成为「前往」
- 左侧活跃度礼盒（x≈330，档位 100/80/60/40/20）：
  可领态实测 p90>=210 且 red_px≈138~168；未达标态 p90<=82 且 red_px=0
- 左侧活跃度总分 (0.14, 0.72, 0.26, 0.88)：当前总活跃度数字（如 130，避开 y>0.95 UID 区）
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import cv2
import numpy as np

from svhp.coords import NormBox
from svhp.engine import BotContext, register_task
from svhp.tasks.nav import POPUP_TAP_CONTINUE_WORDS
from svhp.vision import MatchResult, OcrEngine, find_text

log = logging.getLogger("svhp")

ROI_TABS: NormBox = (0.12, 0.17, 0.88, 0.26)
ROI_BUTTONS: NormBox = (0.72, 0.28, 0.88, 0.83)
ROI_ACTIVE_SCORE: NormBox = (0.14, 0.72, 0.26, 0.88)
ROI_REWARD_POPUP: NormBox = (0.25, 0.18, 0.75, 0.90)

REWARD_POPUP_WORDS: tuple[str, ...] = ("获得奖励", "恭喜获得", *POPUP_TAP_CONTINUE_WORDS)
_INT_RE = re.compile(r"\b(\d{1,3})\b")

# 左侧 5 个活跃度礼盒参考中心（1920×1080 实测）
GIFT_BOXES: tuple[tuple[int, int, int], ...] = (
    (100, 330, 342),
    (80, 330, 430),
    (60, 330, 515),
    (40, 330, 602),
    (20, 330, 688),
)
# 适当放宽采样窗与红点阈值（实测可领态 red_px≈138~168, p90>=210；未达标态 red_px=0, p90<=82）
GIFT_HALF_W = 44
GIFT_HALF_H = 38
GIFT_RED_PX_MIN = 28
GIFT_P90_MIN = 160.0
# 每个档位最多连续点击次数，防止偶发红点未消时陷入死循环
_MAX_CLICKS_PER_GIFT = 3


@dataclass(frozen=True)
class TodoCheckResult:
    status: str  # "claimable" | "popup" | "none" | "unknown"
    reason: str
    claim_buttons: tuple[MatchResult, ...] = ()
    gift_boxes: tuple[tuple[int, int, int], ...] = ()  # (score, cx, cy)
    active_score: int | None = None


def _is_gift_claimable(image: np.ndarray, cx: int, cy: int) -> bool:
    h, w = image.shape[:2]
    x0, x1 = max(0, cx - GIFT_HALF_W), min(w, cx + GIFT_HALF_W)
    y0, y1 = max(0, cy - GIFT_HALF_H), min(h, cy + GIFT_HALF_H)
    if x1 <= x0 or y1 <= y0 or image.ndim < 3:
        return False
    patch = image[y0:y1, x0:x1]
    b, g, r = patch[:, :, 0].astype(np.int16), patch[:, :, 1].astype(np.int16), patch[:, :, 2].astype(np.int16)
    red_px = int(((r > 165) & (r - g > 75) & (r - b > 75)).sum())
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    p90 = float(np.percentile(gray, 90))
    return red_px >= GIFT_RED_PX_MIN and p90 >= GIFT_P90_MIN


def _read_active_score(image: np.ndarray, ocr: OcrEngine) -> int | None:
    """只读解析左侧底部当前活跃度总分（如 130）；读取不到返回 None。"""
    lines = ocr.read(image, roi=ROI_ACTIVE_SCORE)
    best: int | None = None
    for line in lines:
        if line.confidence < 0.70:
            continue
        m = _INT_RE.search(line.text.strip())
        if not m:
            continue
        val = int(m.group(1))
        if 0 <= val <= 300:
            if best is None or val > best:
                best = val
    return best


def _has_reward_popup(image: np.ndarray, ocr: OcrEngine) -> str | None:
    """检查当前是否被「获得奖励 / 点击空白区域关闭」等半透明领奖遮罩覆盖。"""
    lines = ocr.read(image, roi=ROI_REWARD_POPUP)
    hit = find_text(lines, REWARD_POPUP_WORDS, min_confidence=0.65)
    return hit.label if hit is not None else None


def inspect_todo_page(
    image: np.ndarray,
    ocr: OcrEngine,
    *,
    check_popup: bool = False,
    read_score: bool = False,
) -> TodoCheckResult:
    """只读检查 1920×1080 客户区是否为待办事项页，以及有哪些可领任务/礼盒。"""
    if check_popup:
        popup_label = _has_reward_popup(image, ocr)
        if popup_label is not None:
            return TodoCheckResult("popup", f"检测到奖励弹窗遮罩（{popup_label}）")

    tabs = ocr.read(image, roi=ROI_TABS)
    has_roam = find_text(tabs, ["城中漫游"], min_confidence=0.75) is not None
    has_other = find_text(tabs, ["历练", "假想实验", "作战范式"], min_confidence=0.75) is not None
    if not (has_roam and has_other):
        return TodoCheckResult("unknown", "未确认待办事项（城中漫游）页面")

    btn_lines = ocr.read(image, roi=ROI_BUTTONS)
    claims: list[MatchResult] = []
    for line in btn_lines:
        if line.confidence < 0.85 or line.norm_text != "领取":
            continue
        xs = [p[0] for p in line.box]
        ys = [p[1] for p in line.box]
        rect = (min(xs), min(ys), max(xs), max(ys)) if line.box else (line.center[0], line.center[1], line.center[0], line.center[1])
        claims.append(MatchResult("领取", line.confidence, line.center, rect, "ocr"))
    claims.sort(key=lambda m: m.center[1])

    ready_gifts = tuple((score, cx, cy) for score, cx, cy in GIFT_BOXES if _is_gift_claimable(image, cx, cy))
    active_score = _read_active_score(image, ocr) if read_score else None

    if not claims and not ready_gifts:
        return TodoCheckResult("none", "当前无可领待办任务或活跃度礼盒", active_score=active_score)

    parts = []
    if claims:
        parts.append(f"可领任务 {len(claims)} 项")
    if ready_gifts:
        scores = "/".join(str(g[0]) for g in ready_gifts)
        parts.append(f"可领礼盒档位 {scores}")
    return TodoCheckResult("claimable", "检测到" + "、".join(parts), tuple(claims), ready_gifts, active_score=active_score)


@register_task("todo", "待办事项（城中漫游）", "识别可领任务与活跃度礼盒并计划/执行领取（默认演练）")
def run_todo(ctx: BotContext) -> str:
    mode = "演练" if ctx.dry_run else "实机"
    frame = ctx.grab()
    res = inspect_todo_page(frame.image, ctx.ocr)
    if res.status == "unknown":
        raise RuntimeError(res.reason)
    if res.status == "none":
        return f"[{mode}] {res.reason}"

    if ctx.dry_run:
        if res.claim_buttons:
            sx, sy = ctx.click_match(res.claim_buttons[0], frame)
            return f"[{mode}] {res.reason} -> 首选点击任务「领取」({sx}, {sy})"
        score, cx, cy = res.gift_boxes[0]
        sx, sy = ctx.click_norm(cx / 1920.0, cy / 1080.0)
        return f"[{mode}] {res.reason} -> 首选点击礼盒 {score} ({sx}, {sy})"

    # 实机模式：
    # 1. 先领右侧任务「领取」，再逐个领左侧活跃度礼盒；
    # 2. 领完右侧任务或礼盒后，若短暂出现半透明「获得奖励 / 点击空白区域关闭」遮罩，点击空白区关闭（绝不误按 ESC 退页）；
    # 3. 刚点完右侧「领取」时，左侧活跃度进度条与红点亮起动效通常滞后 0.8~1.6s，
    #    因此遇到 status == "none" 后必须延迟复检 2~3 拍确认红点是否浮现，彻底避免只领右边不领左边礼盒。
    clicked_tasks = 0
    clicked_gifts: list[int] = []
    gift_attempts: dict[int, int] = {}
    unknown_streak = 0
    settle_none_checks = 0
    for _ in range(32):
        ctx.check_stop()
        frame = ctx.grab()
        has_claimed_anything = clicked_tasks > 0 or bool(clicked_gifts)
        res = inspect_todo_page(
            frame.image,
            ctx.ocr,
            check_popup=has_claimed_anything,
            read_score=(clicked_tasks > 0 and not clicked_gifts),
        )
        if res.status == "popup":
            unknown_streak = 0
            settle_none_checks = 0
            log.info("待办事项：%s，点击安全空白区关闭后继续检查活跃度礼盒...", res.reason)
            ctx.click_norm(0.50, 0.90, cooldown_s=0.55)
            continue

        if res.status == "none":
            unknown_streak = 0
            # 若刚领过右边任务或礼盒，给足左侧活跃度涨条与小红点亮起动效缓冲再复检
            if has_claimed_anything:
                needed_checks = 3 if (clicked_tasks > 0 and not clicked_gifts and (res.active_score or 0) >= 20) else 2
                if settle_none_checks < needed_checks:
                    settle_none_checks += 1
                    ctx.sleep(0.75)
                    continue
            break

        if res.status == "unknown":
            settle_none_checks = 0
            unknown_streak += 1
            if unknown_streak > 5:
                break
            if unknown_streak <= 3:
                ctx.click_norm(0.50, 0.90, cooldown_s=0.50)
            else:
                ctx.press("ESC", cooldown_s=0.50)
            continue

        unknown_streak = 0
        settle_none_checks = 0
        if res.claim_buttons:
            ctx.click_match(res.claim_buttons[0], frame, cooldown_s=0.65)
            clicked_tasks += 1
        elif res.gift_boxes:
            # 挑出尚未达到单档位尝试上限的首个可领礼盒
            chosen = None
            for g in res.gift_boxes:
                if gift_attempts.get(g[0], 0) < _MAX_CLICKS_PER_GIFT:
                    chosen = g
                    break
            if chosen is None:
                log.warning("待办活跃度礼盒连续点击后红点仍未消退，安全结束领取")
                break
            score, cx, cy = chosen
            gift_attempts[score] = gift_attempts.get(score, 0) + 1
            ctx.click_norm(cx / 1920.0, cy / 1080.0, cooldown_s=0.65)
            if score not in clicked_gifts:
                clicked_gifts.append(score)

    parts = []
    if clicked_tasks:
        parts.append(f"任务 {clicked_tasks} 项")
    if clicked_gifts:
        parts.append("活跃礼盒 " + "/".join(str(s) for s in clicked_gifts))
    if not parts:
        return f"[{mode}] 当前无可领待办任务或活跃度礼盒"
    return f"[{mode}] 已领取" + "、".join(parts)
