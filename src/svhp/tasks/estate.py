"""城市地产收益、协助总览（协助报告一键续派 / 空闲派遣）与流动沙龙巡检（基于 1920×1080 纯客户区画布）。

实测锚点（避开左上角 OSD 与左下角 x<0.25, y>0.95 的 UID 区域）：
- 地产主页：顶部「计划阶段」(0.44,0.14,0.56,0.23)、右下「购买率」(0.82,0.85,0.98,0.95)、左上「当前可领取」(0.02,0.08,0.24,0.20)
- 右上蓝圆协助入口：(0.956, 0.151)（完成态旁有「协助完成，可领取奖励」）
- 协助报告弹窗：标题「协助报告」(0.40,0.17,0.60,0.28)、底部「关闭」(0.368,0.915) /「一键协助」(0.635,0.915)
- 协助总览：标题「协助总览」(0.03,0.03,0.20,0.12)、页签「协助 / 流动沙龙」(0.02,0.11,0.30,0.18)、右上「协助上限: x/y」
- 硬边界：严格禁点任何「召回 / 撤回 / 取消 / 购买 / 解锁」按钮！
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from svhp.coords import NormBox
from svhp.engine import BotContext, TaskTimeoutError, register_task
from svhp.vision import MatchResult, OcrBox, OcrEngine, find_text

log = logging.getLogger("svhp")

# ---------- 地产主页 ----------
ROI_PHASE: NormBox = (0.42, 0.10, 0.58, 0.20)
ROI_DISTRICT: NormBox = (0.82, 0.85, 0.98, 0.95)
ROI_CLAIM_PANEL: NormBox = (0.02, 0.08, 0.24, 0.20)
ROI_ASSIST_BADGE: NormBox = (0.76, 0.10, 0.99, 0.24)
# 右上蓝圆协助入口（扣标题栏 1920×1080 纯客户区实测中心）
ASSIST_ENTRY_NORM: tuple[float, float] = (0.959, 0.153)

# ---------- 协助报告弹窗 ----------
ROI_REPORT_TITLE: NormBox = (0.40, 0.17, 0.60, 0.28)
ROI_REPORT_BTNS: NormBox = (0.25, 0.86, 0.78, 0.96)

# ---------- 协助总览 / 流动沙龙 ----------
ROI_OVERVIEW_TITLE: NormBox = (0.03, 0.03, 0.20, 0.12)
ROI_OVERVIEW_TABS: NormBox = (0.02, 0.11, 0.30, 0.18)
ROI_ASSIST_CAP: NormBox = (0.82, 0.11, 0.98, 0.18)
ROI_OVERVIEW_BTNS: NormBox = (0.76, 0.19, 0.96, 0.85)

# ---------- 角色选择页（协助 / 流动沙龙） ----------
ROI_PICK_HEADER: NormBox = (0.68, 0.10, 0.96, 0.22)
ROI_PICK_GRID: NormBox = (0.05, 0.12, 0.66, 0.88)
ROI_PICK_CONFIRM: NormBox = (0.70, 0.85, 0.96, 0.96)
ASSIST_CHAR_SLOTS: tuple[tuple[float, float], ...] = ((0.15, 0.22), (0.37, 0.22))

_PURE_INT_RE = re.compile(r"^\d{1,3}(?:,\d{3})*$|^\d+$")
_RATIO_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_FORBIDDEN_WORDS = ("召回", "撤回", "取消", "购买", "解锁")


@dataclass(frozen=True)
class EstateCheckResult:
    status: str  # "claimable" | "none" | "unknown"
    reason: str
    amounts: tuple[int, ...] = ()
    claim_match: MatchResult | None = None


def parse_ratio(lines: list[OcrBox]) -> tuple[int, int] | None:
    """从 OCR 文本行解析 `当前/上限`（如 `协助上限: 0/1` 或 `1/1`）。"""
    for line in lines:
        if line.confidence < 0.65:
            continue
        m = _RATIO_RE.search(line.text.replace(" ", ""))
        if not m:
            continue
        cur, cap = int(m.group(1)), int(m.group(2))
        if 0 <= cur <= 20 and 1 <= cap <= 20:
            return cur, cap
    return None


def inspect_estate_page(image: np.ndarray, ocr: OcrEngine) -> EstateCheckResult:
    """只读检查 1920×1080 客户区是否为城市地产页，以及是否有可领取收益。"""
    phase_hit = find_text(ocr.read(image, roi=ROI_PHASE), ["计划阶段"], min_confidence=0.70)
    dist_hit = find_text(ocr.read(image, roi=ROI_DISTRICT), ["购买率"], min_confidence=0.75)
    if not (phase_hit and dist_hit):
        missing = []
        if not phase_hit:
            missing.append("计划阶段")
        if not dist_hit:
            missing.append("购买率")
        return EstateCheckResult("unknown", f"未确认城市地产页（缺少：{', '.join(missing)}）")

    lines = ocr.read(image, roi=ROI_CLAIM_PANEL)
    label_hit = find_text(lines, ["当前可领取", "已达上限", "达到上限"], min_confidence=0.70)
    if label_hit is None:
        return EstateCheckResult("none", "当前未见「当前可领取 / 已达上限」收益提示")

    # 排除带「+」或「/分钟」的速率文字，支持千位逗号（如 47,520 / 6,164）
    amounts = tuple(
        int(line.text.strip().replace(",", ""))
        for line in lines
        if line.confidence >= 0.70 and _PURE_INT_RE.match(line.text.strip())
    )
    if not amounts or sum(amounts) <= 0:
        return EstateCheckResult("none", "当前可领取收益为 0", amounts=amounts, claim_match=label_hit)

    joined = " / ".join(str(a) for a in amounts)
    tag = "已达上限" if "上限" in label_hit.label else "可领"
    return EstateCheckResult("claimable", f"检测到{tag}地产收益（{joined}）", amounts=amounts, claim_match=label_hit)


def inspect_assist_report(image: np.ndarray, ocr: OcrEngine) -> tuple[bool, MatchResult | None, MatchResult | None]:
    """检查是否为「协助报告」弹窗；返回 (is_report, one_click_btn, close_btn)。"""
    if find_text(ocr.read(image, roi=ROI_REPORT_TITLE), ["协助报告"], min_confidence=0.75) is None:
        return False, None, None
    btns = ocr.read(image, roi=ROI_REPORT_BTNS)
    one_click = find_text(btns, ["一键协助"], min_confidence=0.75)
    close_btn = find_text(btns, ["关闭"], min_confidence=0.75)
    return True, one_click, close_btn


def inspect_assist_overview(
    image: np.ndarray,
    ocr: OcrEngine,
) -> tuple[bool, tuple[int, int] | None, MatchResult | None, MatchResult | None]:
    """检查是否为「协助总览」页；返回 (is_overview, assist_cap, idle_assist_btn, salon_tab)。

    严格排除任何含「召回 / 撤回 / 取消 / 购买 / 解锁」的按钮。
    """
    if find_text(ocr.read(image, roi=ROI_OVERVIEW_TITLE), ["协助总览"], min_confidence=0.75) is None:
        return False, None, None, None
    cap = parse_ratio(ocr.read(image, roi=ROI_ASSIST_CAP))
    tabs = ocr.read(image, roi=ROI_OVERVIEW_TABS)
    salon_tab = find_text(tabs, ["流动沙龙"], min_confidence=0.75)
    safe_btns = [
        b for b in ocr.read(image, roi=ROI_OVERVIEW_BTNS)
        if not any(w in b.text for w in _FORBIDDEN_WORDS)
    ]
    idle_btn = find_text(safe_btns, ["协助"], min_confidence=0.75, exact=True)
    return True, cap, idle_btn, salon_tab


def _find_eligible_salon_card(image: np.ndarray, ocr: OcrEngine) -> MatchResult | None:
    """在流动沙龙选人页查找可参与（「亲和交流」且非「无法参与/参与中」）的角色卡片。"""
    lines = ocr.read(image, roi=ROI_PICK_GRID)
    blocked_centers = [
        b.center for b in lines
        if any(k in b.text for k in ("无法参与", "参与中"))
    ]
    for line in lines:
        if line.confidence < 0.70 or "亲和交流" not in line.text:
            continue
        cx, cy = line.center
        # 避开同卡片内已标记「无法参与 / 参与中」的项
        if any(abs(bx - cx) < 280 and abs(by - cy) < 160 for bx, by in blocked_centers):
            continue
        return MatchResult(
            label=line.text,
            confidence=line.confidence,
            center=(cx, cy),
            rect=(cx - 40, cy - 20, cx + 40, cy + 20),
            source="ocr",
        )
    return None


def _dispatch_idle_assist(ctx: BotContext) -> str:
    """在协助总览页处理空闲协助派遣（绝不点召回）。"""
    dispatched = 0
    for _ in range(3):
        frame = ctx.grab()
        is_ov, cap, idle_btn, _ = inspect_assist_overview(frame.image, ctx.ocr)
        if not is_ov:
            break
        if cap is not None and cap[0] >= cap[1]:
            break
        if idle_btn is None:
            break
        log.info("检测到空闲协助项，进入角色选择页派遣...")
        pick_frame = None
        confirm_btn = None
        for open_try in range(2):
            if open_try > 0:
                log.info("点击「协助」后未进入选人页，补点一次...")
                frame = ctx.grab()
                _, _, retry_btn, _ = inspect_assist_overview(frame.image, ctx.ocr)
                if retry_btn is not None:
                    idle_btn = retry_btn
            ctx.click_match(idle_btn, frame, cooldown_s=0.7)
            try:
                pick_frame, confirm_btn = ctx.wait_for(
                    lambda f: (
                        find_text(ctx.read_ocr(f, roi=ROI_PICK_CONFIRM), ["开始协助"], min_confidence=0.75)
                        if find_text(ctx.read_ocr(f, roi=ROI_PICK_HEADER), ["请选择参与角色"], min_confidence=0.70) is not None
                        else None
                    ),
                    timeout_s=4.5,
                    poll_s=0.35,
                    desc="协助选人界面",
                )
                break
            except TaskTimeoutError:
                continue
        if pick_frame is None or confirm_btn is None:
            break
        # 选取前 2 个默认角色（左上两张卡，给足响应间隔）
        for nx, ny in ASSIST_CHAR_SLOTS:
            ctx.click_norm(nx, ny, cooldown_s=0.45)
        pick_frame = ctx.grab()
        confirm_btn = find_text(ctx.read_ocr(pick_frame, roi=ROI_PICK_CONFIRM), ["开始协助"], min_confidence=0.75) or confirm_btn
        ctx.click_match(confirm_btn, pick_frame, cooldown_s=0.8)
        dispatched += 1
        try:
            ctx.wait_for(
                lambda f: True if inspect_assist_overview(f.image, ctx.ocr)[0] else None,
                timeout_s=6.0,
                poll_s=0.35,
                desc="返回协助总览",
            )
        except TaskTimeoutError:
            break
    if dispatched > 0:
        return f"空闲协助已派遣 {dispatched} 项"
    return "协助无空闲项"


def _check_and_fill_salon(ctx: BotContext) -> str:
    """检查流动沙龙页签：已满员（如 1/1）直接跳过，有空位则选取「亲和交流」角色参与。"""
    frame = ctx.grab()
    is_ov, _, _, salon_tab = inspect_assist_overview(frame.image, ctx.ocr)
    if not is_ov or salon_tab is None:
        return "流动沙龙跳过（未见页签）"
    ctx.click_match(salon_tab, frame, cooldown_s=0.5)
    salon_frame = ctx.grab()
    btn_lines = ctx.read_ocr(salon_frame, roi=ROI_OVERVIEW_BTNS)
    ratio = parse_ratio(btn_lines)
    if ratio is not None and ratio[0] >= ratio[1]:
        return f"流动沙龙已满（{ratio[0]}/{ratio[1]}）"

    safe_btns = [b for b in btn_lines if not any(w in b.text for w in _FORBIDDEN_WORDS)]
    pick_btn = find_text(safe_btns, ["请选择参与人员"], min_confidence=0.75)
    if pick_btn is None:
        return "流动沙龙无空闲位"

    log.info("检测到流动沙龙有空位（%s），进入选人页...", f"{ratio[0]}/{ratio[1]}" if ratio else "空闲")
    ctx.click_match(pick_btn, salon_frame, cooldown_s=0.6)
    pick_frame, _ = ctx.wait_for(
        lambda f: True if find_text(ctx.read_ocr(f, roi=ROI_PICK_HEADER), ["请选择参与角色"], min_confidence=0.70) is not None else None,
        timeout_s=6.0,
        poll_s=0.35,
        desc="流动沙龙选人界面",
    )
    card = _find_eligible_salon_card(pick_frame.image, ctx.ocr)
    if card is None:
        ctx.press("ESC", cooldown_s=0.4)
        return "流动沙龙无可用「亲和交流」角色"
    ctx.click_match(card, pick_frame, cooldown_s=0.35)
    after = ctx.grab()
    confirm = find_text(ctx.read_ocr(after, roi=ROI_PICK_CONFIRM), ["参与"], min_confidence=0.75, exact=True)
    if confirm is None:
        ctx.press("ESC", cooldown_s=0.4)
        return "流动沙龙未定位确认「参与」按钮"
    ctx.click_match(confirm, after, cooldown_s=0.6)
    return "流动沙龙已补派 1 人"


def _ensure_back_to_estate_home(ctx: BotContext, *, max_attempts: int = 3) -> bool:
    """领奖/关闭弹窗后确认稳稳回到城市地产主页，避免动画过渡期吞点击或误漏右上角协助徽章。"""
    for attempt in range(max_attempts):
        cur = ctx.grab()
        if inspect_estate_page(cur.image, ctx.ocr).status != "unknown":
            if attempt > 0:
                ctx.sleep(0.35)
            return True
        # 若仍停在奖励遮罩或过渡动画，先短暂等待；仍未回主页再轻按一次 ESC
        if attempt == 0:
            ctx.sleep(0.55)
            cur2 = ctx.grab()
            if inspect_estate_page(cur2.image, ctx.ocr).status != "unknown":
                ctx.sleep(0.30)
                return True
        ctx.press("ESC", cooldown_s=0.65)
    return inspect_estate_page(ctx.grab().image, ctx.ocr).status != "unknown"


def _handle_assist_and_salon(ctx: BotContext) -> list[str]:
    """从地产主页进入协助流程：先领「协助报告」并一键续派，再巡检协助总览与流动沙龙。"""
    notes: list[str] = []
    # 进入前先确认地产主页已稳定显示（避免刚关完收菜弹窗时读空徽章或吞点击）
    if not _ensure_back_to_estate_home(ctx, max_attempts=3):
        notes.append("协助跳过（未能回到地产主页）")
        return notes

    frame = ctx.grab()
    badge_lines = ctx.read_ocr(frame, roi=ROI_ASSIST_BADGE)
    has_completed = find_text(badge_lines, ["协助完成", "可领取奖励"], min_confidence=0.70) is not None
    if has_completed:
        log.info("检测到「协助完成，可领取奖励」，点击右上协助入口...")
    else:
        log.info("巡检城市地产「协助总览 / 流动沙龙」...")

    ev_frame = None
    kind = None
    for try_idx in range(2):
        # 每次点击前确认仍在地产主页；若第二次重试仍发现不在主页，先尝试关遮罩
        if try_idx > 0:
            log.info("协助入口暂未弹出界面，第 %d 次重试点击右上协助入口...", try_idx + 1)
            cur_chk = ctx.grab()
            if inspect_assist_report(cur_chk.image, ctx.ocr)[0]:
                ev_frame, kind = cur_chk, "report"
                break
            if inspect_assist_overview(cur_chk.image, ctx.ocr)[0]:
                ev_frame, kind = cur_chk, "overview"
                break
            if inspect_estate_page(cur_chk.image, ctx.ocr).status == "unknown":
                _ensure_back_to_estate_home(ctx, max_attempts=2)
        ctx.click_norm(*ASSIST_ENTRY_NORM, cooldown_s=0.8)
        try:
            ev_frame, kind = ctx.wait_for(
                lambda f: (
                    "report"
                    if inspect_assist_report(f.image, ctx.ocr)[0]
                    else ("overview" if inspect_assist_overview(f.image, ctx.ocr)[0] else None)
                ),
                timeout_s=4.5,
                poll_s=0.35,
                desc="协助报告或协助总览",
            )
            break
        except TaskTimeoutError:
            continue

    if ev_frame is None or kind is None:
        notes.append("协助入口未响应")
        return notes

    if kind == "report":
        _, one_click, close_btn = inspect_assist_report(ev_frame.image, ctx.ocr)
        # 协助报告标题刚淡入时，底部「一键协助 / 关闭」按钮可能尚未渲染完成，先耐心等待按钮出现再决定
        if one_click is None and close_btn is None:
            try:
                ev_frame, rep_btns = ctx.wait_for(
                    lambda f: (
                        (r[1], r[2])
                        if (r := inspect_assist_report(f.image, ctx.ocr))[0] and (r[1] is not None or r[2] is not None)
                        else None
                    ),
                    timeout_s=3.5,
                    poll_s=0.35,
                    desc="协助报告操作按钮",
                )
                one_click, close_btn = rep_btns
            except TaskTimeoutError:
                pass
        if one_click is not None:
            ctx.sleep(0.25)
            log.info("检测到「协助报告」，点击「一键协助」领奖并自动续派...")
            ctx.click_match(one_click, ev_frame, cooldown_s=1.0)
            notes.append("协助报告一键协助")
        elif close_btn is not None:
            ctx.sleep(0.20)
            ctx.click_match(close_btn, ev_frame, cooldown_s=0.7)
            notes.append("协助报告已关闭")
        else:
            ctx.press("ESC", cooldown_s=0.6)
            notes.append("协助报告ESC关闭")

        # 点完一键协助或关闭报告后，稳健回到地产主页并重试进入「协助总览」兜底补派空闲协助与流动沙龙
        if _ensure_back_to_estate_home(ctx, max_attempts=3):
            ctx.sleep(0.45)
            for re_try in range(2):
                if re_try > 0:
                    log.info("进入「协助总览」复核空闲协助未响应，第 %d 次重试...", re_try + 1)
                ctx.click_norm(*ASSIST_ENTRY_NORM, cooldown_s=0.9)
                try:
                    ctx.wait_for(
                        lambda f: True if inspect_assist_overview(f.image, ctx.ocr)[0] else None,
                        timeout_s=4.5,
                        poll_s=0.35,
                        desc="协助总览页面",
                    )
                    kind = "overview"
                    break
                except TaskTimeoutError:
                    continue
            if kind != "overview":
                return notes

    if kind == "overview":
        notes.append(_dispatch_idle_assist(ctx))
        notes.append(_check_and_fill_salon(ctx))
        # 安全退出协助总览回到地产主页（交由 daily.back_to_hud 返回大世界）
        for _ in range(2):
            cur = ctx.grab()
            if inspect_estate_page(cur.image, ctx.ocr).status != "unknown":
                break
            ctx.press("ESC", cooldown_s=0.45)

    return notes


@register_task("estate", "城市地产收益", "收取城市地产累计收益、协助一键续派/空闲派遣与流动沙龙巡检")
def run_estate(ctx: BotContext) -> str:
    mode = "演练" if ctx.dry_run else "实机"
    frame = ctx.grab()
    res = inspect_estate_page(frame.image, ctx.ocr)
    if res.status == "unknown":
        raise RuntimeError(res.reason)

    if ctx.dry_run:
        if res.status == "none":
            return f"[{mode}] {res.reason}"
        assert res.claim_match is not None
        sx, sy = ctx.click_match(res.claim_match, frame)
        return f"[{mode}] {res.reason} -> 点击 ({sx}, {sy})"

    parts: list[str] = []
    if res.status == "claimable" and res.claim_match is not None:
        sx, sy = ctx.click_match(res.claim_match, frame, cooldown_s=0.9)
        parts.append(f"{res.reason} -> ({sx}, {sy})")
        # 收菜后稳健等待奖励遮罩关闭、彻底回到地产主页，再检测并点击右上协助入口
        _ensure_back_to_estate_home(ctx, max_attempts=3)
    else:
        parts.append(res.reason)

    parts.extend(_handle_assist_and_salon(ctx))
    return f"[{mode}] " + " | ".join(parts)
