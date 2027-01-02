"""侦探行令任务：行录页周经验核查 + 纪事页一键收取经验（基于 1920×1080 纯客户区画布）。

安全红线：
- 严禁点击右下角「解锁「真理的信标」」、顶部「等级购买」或付费行「真理的通途」奖励！
- 领取按钮 ROI 硬隔离在 x<=0.80（像素 x<1536），物理避开 x>=0.82 的付费解锁区与 y>0.95 的 UID 区。
实测特征（避开左上角 y<0.03 OSD 与左下角 y>0.95 UID 区域）：
- 顶部第 2 页签「纪事」图标中心：(0.460, 0.068)
- 行录页顶部经验条 (0.54, 0.22, 0.68, 0.28) + 左侧行标 (0.01, 0.45, 0.12, 0.76)「真相的行迹」
- 纪事页标题 (0.04, 0.03, 0.13, 0.11)「纪事」+ 左侧子页签 (0.06, 0.37, 0.15, 0.65)「当日/本周/本期纪事」
- 纪事页周经验 (0.72, 0.21, 0.88, 0.28) + 免费「一键收取」(0.65, 0.87, 0.80, 0.945)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from svhp.coords import REF_WIDTH, NormBox
from svhp.engine import BotContext, TaskTimeoutError, register_task
from svhp.vision import MatchResult, OcrBox, OcrEngine, find_text

ROI_PAGE_TITLE: NormBox = (0.04, 0.03, 0.13, 0.11)
ROI_WEEKLY_CAP: NormBox = (0.54, 0.22, 0.68, 0.28)
ROI_TRACKS: NormBox = (0.01, 0.45, 0.12, 0.76)
ROI_CHRONICLE_CAP: NormBox = (0.72, 0.21, 0.88, 0.28)
ROI_CHRONICLE_TABS: NormBox = (0.06, 0.37, 0.15, 0.65)
# 仅扫描「解锁「真理的信标」」左侧独立区域，物理隔离付费按钮与左下角 UID
ROI_FREE_CLAIM: NormBox = (0.65, 0.87, 0.80, 0.945)
ROI_CHRONICLE_CLAIM: NormBox = ROI_FREE_CLAIM

TAB_PASS_NORM: tuple[float, float] = (0.415, 0.068)
TAB_CHRONICLE_NORM: tuple[float, float] = (0.460, 0.068)

_CLAIM_KEYWORDS = ("一键收取", "一键领取", "全部领取")
_FORBIDDEN_WORDS = ("购买", "解锁", "信标", "蓝图", "充值", "支付")
_MAX_SAFE_CLAIM_X = int(0.80 * REF_WIDTH)
_CAP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


@dataclass(frozen=True)
class PassCheckResult:
    status: str  # "claimable" | "none" | "unknown"
    reason: str
    weekly_exp: str | None = None
    claim_match: MatchResult | None = None


def _parse_weekly_exp(lines: list[OcrBox]) -> str | None:
    for line in lines:
        m = _CAP_RE.search(line.text)
        if m:
            return f"{m.group(1)}/{m.group(2)}"
    return None


def _find_safe_claim(image: np.ndarray, ocr: OcrEngine, roi: NormBox) -> MatchResult | None:
    lines = ocr.read(image, roi=roi)
    hit = find_text(lines, _CLAIM_KEYWORDS, min_confidence=0.80)
    if hit is None:
        return None
    if any(w in hit.label for w in _FORBIDDEN_WORDS):
        return None
    if hit.center[0] >= _MAX_SAFE_CLAIM_X:
        return None
    return hit


def inspect_pass_page(image: np.ndarray, ocr: OcrEngine) -> PassCheckResult:
    """只读检查 1920×1080 客户区是否为侦探行令（行录）页并解析周经验上限。"""
    cap_lines = ocr.read(image, roi=ROI_WEEKLY_CAP)
    track_lines = ocr.read(image, roi=ROI_TRACKS)
    has_cap = find_text(cap_lines, ["本周经验", "上限"], min_confidence=0.75) is not None
    has_free_track = find_text(
        track_lines,
        ["真相的行迹", "莫相的行迹", "直相的行迹", "的行迹", "真理的通途", "直理的通途"],
        min_confidence=0.75,
    ) is not None
    if not (has_cap and has_free_track):
        missing = []
        if not has_cap:
            missing.append("本周经验上限")
        if not has_free_track:
            missing.append("真相的行迹")
        return PassCheckResult("unknown", f"未确认侦探行令（行录）页（缺少：{', '.join(missing)}）")

    weekly_exp = _parse_weekly_exp(cap_lines)
    suffix = f"（周经验 {weekly_exp}）" if weekly_exp else ""
    claim_hit = _find_safe_claim(image, ocr, ROI_FREE_CLAIM)
    if claim_hit is not None:
        return PassCheckResult("claimable", f"行录页检测到免费一键领取按钮{suffix}", weekly_exp=weekly_exp, claim_match=claim_hit)
    return PassCheckResult("none", f"行录页无可领奖励{suffix}（已忽略付费解锁/等级购买）", weekly_exp=weekly_exp)


def inspect_chronicle_page(image: np.ndarray, ocr: OcrEngine) -> PassCheckResult:
    """检查 1920×1080 客户区是否为侦探行令第 2 页签「纪事」及是否存在免费「一键收取」。"""
    title_lines = ocr.read(image, roi=ROI_PAGE_TITLE)
    if find_text(title_lines, ["纪事"], min_confidence=0.75) is None:
        return PassCheckResult("unknown", "未确认侦探行令（纪事）页（缺少：纪事标题）")
    tab_lines = ocr.read(image, roi=ROI_CHRONICLE_TABS)
    if find_text(tab_lines, ["当日纪事", "本周纪事", "本期纪事"], min_confidence=0.75) is None:
        return PassCheckResult("unknown", "未确认侦探行令（纪事）页（缺少：纪事页签）")

    weekly_exp = _parse_weekly_exp(ocr.read(image, roi=ROI_CHRONICLE_CAP))
    suffix = f"（周经验 {weekly_exp}）" if weekly_exp else ""
    claim_hit = _find_safe_claim(image, ocr, ROI_CHRONICLE_CLAIM)
    if claim_hit is not None:
        return PassCheckResult("claimable", f"纪事页检测到「{claim_hit.label}」{suffix}", weekly_exp=weekly_exp, claim_match=claim_hit)
    return PassCheckResult("none", f"纪事页无可领经验{suffix}（已忽略付费解锁/等级购买）", weekly_exp=weekly_exp)


def is_battle_pass_ready(image: np.ndarray, ocr: OcrEngine) -> bool:
    """判断当前是否已处于侦探行令任意支持页签（行录或纪事）。"""
    return inspect_chronicle_page(image, ocr).status != "unknown" or inspect_pass_page(image, ocr).status != "unknown"


def _switch_tab(
    ctx: BotContext,
    tab_norm: tuple[float, float],
    inspector,
    desc: str,
):
    """点击顶部页签并等待目标页就绪；若首次点击仅关闭了奖励/升级弹窗则补点一次。"""
    ctx.click_norm(*tab_norm)
    predicate = lambda f: r if (r := inspector(f.image, ctx.ocr)).status != "unknown" else None
    try:
        return ctx.wait_for(predicate, timeout_s=2.5, poll_s=0.3, desc=desc)
    except TaskTimeoutError:
        ctx.click_norm(*tab_norm)
        return ctx.wait_for(predicate, timeout_s=5.0, poll_s=0.3, desc=desc)


def _return_pass_and_claim(ctx: BotContext) -> str:
    """纪事收取经验后切回「行录」页，补领因升级新解锁的免费奖励。"""
    ctx.sleep(0.8)
    pass_frame, pass_res = _switch_tab(ctx, TAB_PASS_NORM, inspect_pass_page, "侦探行令·行录页")
    if pass_res.status == "claimable" and pass_res.claim_match is not None:
        sx, sy = ctx.click_match(pass_res.claim_match, pass_frame)
        return f"切回{pass_res.reason} -> 点击 ({sx}, {sy})"
    return "切回行录页无新增升级奖励"


@register_task("battle_pass", "侦探行令检查", "核查周经验、纪事一键收经验并回行录领升级奖励（严禁点击付费/购买）")
def run_battle_pass(ctx: BotContext) -> str:
    mode = "演练" if ctx.dry_run else "实机"
    frame = ctx.grab()

    # 若已在「纪事」页，直接处理免费一键收取；实机收取后切回行录页补领升级奖励
    chron = inspect_chronicle_page(frame.image, ctx.ocr)
    if chron.status != "unknown":
        if chron.status == "claimable" and chron.claim_match is not None:
            sx, sy = ctx.click_match(chron.claim_match, frame)
            msg = f"{chron.reason} -> 点击 ({sx}, {sy})"
            if not ctx.dry_run:
                msg += "；" + _return_pass_and_claim(ctx)
            return f"[{mode}] {msg}"
        return f"[{mode}] {chron.reason}"

    # 否则须先确认当前处于「行录」页
    pass_res = inspect_pass_page(frame.image, ctx.ocr)
    if pass_res.status == "unknown":
        raise RuntimeError(pass_res.reason)

    notes: list[str] = []
    if pass_res.status == "claimable" and pass_res.claim_match is not None:
        sx, sy = ctx.click_match(pass_res.claim_match, frame)
        notes.append(f"{pass_res.reason} -> 点击 ({sx}, {sy})")
        if not ctx.dry_run:
            ctx.sleep(0.6)
    else:
        notes.append(pass_res.reason)

    # 切至第 2 页签「纪事」检查并收取任务经验
    if ctx.dry_run:
        tx, ty = ctx.click_norm(*TAB_CHRONICLE_NORM)
        notes.append(f"计划切至纪事页 ({tx}, {ty}) 检查「一键收取」（若升级则切回行录补领）")
        return f"[{mode}] " + "；".join(notes)

    chron_frame, chron_res = _switch_tab(ctx, TAB_CHRONICLE_NORM, inspect_chronicle_page, "侦探行令·纪事页")
    if chron_res.status == "claimable" and chron_res.claim_match is not None:
        sx, sy = ctx.click_match(chron_res.claim_match, chron_frame)
        notes.append(f"{chron_res.reason} -> 点击 ({sx}, {sy})")
        notes.append(_return_pass_and_claim(ctx))
    else:
        notes.append(chron_res.reason)
    return f"[{mode}] " + "；".join(notes)
