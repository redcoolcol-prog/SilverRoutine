"""待办事项（城中漫游）日常奖励检查与领取（基于 1920×1080 纯客户区画布）。

实测特征（避开左上角监控 OSD 遮挡与左下角 x<0.25, y>0.95 的 UID 区域）：
- 顶部页签栏 (0.12, 0.17, 0.88, 0.26)：含「城中漫游」「历练」「假想实验」等（conf=1.00）
- 右侧按钮列 (0.72, 0.28, 0.88, 0.83)：可领任务为「领取」（conf=1.00），未完成为「前往」
- 左侧活跃度礼盒（x≈330，档位 100/80/60/40/20）：
  可领态实测 p90>=233 且 red_px≈140；未达标态 p90<=82 且 red_px=0
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from svhp.coords import NormBox
from svhp.engine import BotContext, register_task
from svhp.vision import MatchResult, OcrEngine, find_text

ROI_TABS: NormBox = (0.12, 0.17, 0.88, 0.26)
ROI_BUTTONS: NormBox = (0.72, 0.28, 0.88, 0.83)

# 左侧 5 个活跃度礼盒参考中心（1920×1080 实测）
GIFT_BOXES: tuple[tuple[int, int, int], ...] = (
    (100, 330, 342),
    (80, 330, 430),
    (60, 330, 515),
    (40, 330, 602),
    (20, 330, 688),
)
GIFT_HALF_W = 35
GIFT_HALF_H = 30
GIFT_RED_PX_MIN = 40
GIFT_P90_MIN = 180.0


@dataclass(frozen=True)
class TodoCheckResult:
    status: str  # "claimable" | "none" | "unknown"
    reason: str
    claim_buttons: tuple[MatchResult, ...] = ()
    gift_boxes: tuple[tuple[int, int, int], ...] = ()  # (score, cx, cy)


def _is_gift_claimable(image: np.ndarray, cx: int, cy: int) -> bool:
    h, w = image.shape[:2]
    x0, x1 = max(0, cx - GIFT_HALF_W), min(w, cx + GIFT_HALF_W)
    y0, y1 = max(0, cy - GIFT_HALF_H), min(h, cy + GIFT_HALF_H)
    if x1 <= x0 or y1 <= y0 or image.ndim < 3:
        return False
    patch = image[y0:y1, x0:x1]
    b, g, r = patch[:, :, 0].astype(np.int16), patch[:, :, 1].astype(np.int16), patch[:, :, 2].astype(np.int16)
    red_px = int(((r > 180) & (r - g > 90) & (r - b > 90)).sum())
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    p90 = float(np.percentile(gray, 90))
    return red_px >= GIFT_RED_PX_MIN and p90 >= GIFT_P90_MIN


def inspect_todo_page(image: np.ndarray, ocr: OcrEngine) -> TodoCheckResult:
    """只读检查 1920×1080 客户区是否为待办事项页，以及有哪些可领任务/礼盒。"""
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

    if not claims and not ready_gifts:
        return TodoCheckResult("none", "当前无可领待办任务或活跃度礼盒")

    parts = []
    if claims:
        parts.append(f"可领任务 {len(claims)} 项")
    if ready_gifts:
        scores = "/".join(str(g[0]) for g in ready_gifts)
        parts.append(f"可领礼盒档位 {scores}")
    return TodoCheckResult("claimable", "检测到" + "、".join(parts), tuple(claims), ready_gifts)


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

    # 实机模式：循环领取任务与全部活跃度礼盒；遇「获得奖励」遮罩返回 unknown 时点击空白处关闭后继续
    clicked_tasks = 0
    clicked_gifts: list[int] = []
    unknown_streak = 0
    for _ in range(18):
        frame = ctx.grab()
        res = inspect_todo_page(frame.image, ctx.ocr)
        if res.status == "none":
            break
        if res.status == "unknown":
            unknown_streak += 1
            if unknown_streak > 4:
                break
            if unknown_streak <= 2:
                ctx.click_norm(0.50, 0.90, cooldown_s=0.45)
            else:
                ctx.press("ESC", cooldown_s=0.45)
            continue

        unknown_streak = 0
        if res.claim_buttons:
            ctx.click_match(res.claim_buttons[0], frame, cooldown_s=0.55)
            clicked_tasks += 1
        elif res.gift_boxes:
            score, cx, cy = res.gift_boxes[0]
            ctx.click_norm(cx / 1920.0, cy / 1080.0, cooldown_s=0.55)
            clicked_gifts.append(score)

    parts = []
    if clicked_tasks:
        parts.append(f"任务 {clicked_tasks} 项")
    if clicked_gifts:
        parts.append("活跃礼盒 " + "/".join(str(s) for s in clicked_gifts))
    if not parts:
        return f"[{mode}] 当前无可领待办任务或活跃度礼盒"
    return f"[{mode}] 已领取" + "、".join(parts)
