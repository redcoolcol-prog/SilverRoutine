"""主界面（HUD）与 Esc 菜单识别及公共导航辅助（基于 1920×1080 纯客户区画布）。

实测稳定锚点（避开左上角监控 OSD 遮挡与左下角 x<0.25, y>0.95 的 UID 区域）：
- 大世界主界面（HUD）右下角按键提示 (0.88, 0.78, 0.99, 0.98)：功能轮盘 / 冲刺 / 缓行 / 跳跃（实测 conf>=0.99）
- Esc 菜单页顶部居中 (0.42, 0.14, 0.58, 0.32)：「声望」（实测 conf=1.00）
- Esc 菜单页右下按钮 (0.77, 0.58, 0.87, 0.66)：「脱离卡死」（实测 conf=1.00）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from svhp.capture import BlackFrameError
from svhp.coords import NormBox
from svhp.engine import BotContext, TaskTimeoutError, register_task
from svhp.vision import MatchResult, OcrEngine, find_text

log = logging.getLogger("svhp")

# 页面识别 ROI
ROI_HUD_KEYS: NormBox = (0.88, 0.78, 0.99, 0.98)
ROI_MENU_REP: NormBox = (0.42, 0.14, 0.58, 0.32)
ROI_MENU_UNSTUCK: NormBox = (0.77, 0.58, 0.87, 0.66)

# Esc 菜单第 1 页网格 ROI
ROI_MENU_LEFT: NormBox = (0.14, 0.35, 0.45, 0.60)
ROI_MENU_RIGHT: NormBox = (0.55, 0.35, 0.87, 0.60)

# Esc 菜单常用无文字快捷图标（实测 1920×1080 归一化中心）
MENU_SHORTCUTS: dict[str, tuple[float, float]] = {
    "mail": (0.736, 0.301),       # 右上信封（邮件）
    "settings": (0.812, 0.301),   # 右上齿轮（设置）
    "prev_page": (0.121, 0.478),  # 左侧翻页箭头（回到第 1 页）
    "next_page": (0.880, 0.480),  # 右侧翻页箭头（第 2 页）
    "close": (0.961, 0.056),      # 右上角关闭按钮
}

# 入口名称到所属网格 ROI 的映射（缩小 OCR 范围并提升速度）
_LEFT_ENTRIES = frozenset({"城中大事", "待办事项", "角色", "搭档", "城中动向", "背包", "委托", "阶段计划"})
_RIGHT_ENTRIES = frozenset({"商城", "破幕", "侦探行令", "地图", "同谋", "能力映现", "地产", "银河商港", "线索板"})

HUD_KEY_WORDS = ("功能轮盘", "冲刺", "缓行", "跳跃")
HUD_MIN_HITS = 2

# 偶发非付费弹层检测 ROI（避开左上 OSD 与左下 UID）与风险硬拦截词
ROI_POPUP_SCAN: NormBox = (0.12, 0.12, 0.88, 0.90)
POPUP_RISK_WORDS: tuple[str, ...] = (
    "购买",
    "充值",
    "商城",
    "解锁",
    "晶体",
    "稳定剂",
    "确认消费",
    "续费",
    "立即购买",
    "立即充值",
    "直充",
)
POPUP_TAP_CONTINUE_WORDS: tuple[str, ...] = (
    "点击空白处继续",
    "点击任意位置继续",
    "点击空白区域关闭",
    "点击空白处关闭",
    "点击任意区域关闭",
)
POPUP_BENIGN_WORDS: tuple[str, ...] = (*POPUP_TAP_CONTINUE_WORDS, "公告", "每日签到", "关闭")
MONTHLY_CARD_ANCHOR_WORDS: tuple[str, ...] = ("剩余天数",)
MONTHLY_CARD_CLAIM_WORDS: tuple[str, ...] = ("点击领取",)
MONTHLY_CARD_CLAIM_NORM: tuple[float, float] = (0.50, 0.786)
SAFE_POPUP_BLANK_NORM: tuple[float, float] = (0.50, 0.92)


@dataclass(frozen=True)
class PageResult:
    page: str  # "hud" | "menu" | "unknown"
    reason: str
    hits: tuple[str, ...] = ()


def detect_page(image: np.ndarray, ocr: OcrEngine) -> PageResult:
    """只读识别当前画面是否处于大世界主界面（hud）或 Esc 菜单页（menu）。"""
    # 优先判定 Esc 菜单（仅需两个小 ROI）
    rep_hit = find_text(ocr.read(image, roi=ROI_MENU_REP), ["声望"], min_confidence=0.70)
    if rep_hit is not None:
        unstuck_hit = find_text(ocr.read(image, roi=ROI_MENU_UNSTUCK), ["脱离卡死"], min_confidence=0.75)
        if unstuck_hit is not None:
            return PageResult("menu", "已确认 Esc 菜单页（声望 + 脱离卡死）", ("声望", "脱离卡死"))

    # 判定大世界主界面（右下角常驻按键提示命中 >= 2 项）
    hud_lines = ocr.read(image, roi=ROI_HUD_KEYS)
    matched = tuple(w for w in HUD_KEY_WORDS if find_text(hud_lines, [w], min_confidence=0.75) is not None)
    if len(matched) >= HUD_MIN_HITS:
        return PageResult("hud", f"已确认大世界主界面（命中：{'、'.join(matched)}）", matched)

    return PageResult("unknown", "未确认主界面或 Esc 菜单页")


def inspect_monthly_card_popup(lines) -> tuple[str, MatchResult | None]:
    """只读识别每日首次上线必领的月卡界面（复用已有 OCR 行，硬拦截所有付费/续费风险词）。

    返回 ``(stage, match)``：
    - ``("risk", hit)``：命中购买/充值/续费等风险词，严禁点击；
    - ``("claim", hit)``：同时命中「剩余天数」与「点击领取」（第 1 屏：待领取月卡）；
    - ``("close", hit)``：同时命中「剩余天数」与「点击空白区域关闭」等关闭提示（第 2 屏：已领取奖励展示）；
    - ``("none", None)``：非月卡领取界面。
    """
    risk = find_text(lines, POPUP_RISK_WORDS, min_confidence=0.65)
    if risk is not None:
        return "risk", risk
    anchor = find_text(lines, MONTHLY_CARD_ANCHOR_WORDS, min_confidence=0.65)
    if anchor is None:
        return "none", None
    claim_hit = find_text(lines, MONTHLY_CARD_CLAIM_WORDS, min_confidence=0.65)
    if claim_hit is not None:
        return "claim", claim_hit
    close_hit = find_text(lines, POPUP_TAP_CONTINUE_WORDS, min_confidence=0.65)
    if close_hit is not None:
        return "close", close_hit
    return "none", None


def detect_monthly_card_popup(image: np.ndarray, ocr: OcrEngine) -> tuple[str, MatchResult | None]:
    """基于 ROI_POPUP_SCAN 只读检测每日月卡领取/关闭弹层。"""
    lines = ocr.read(image, roi=ROI_POPUP_SCAN)
    return inspect_monthly_card_popup(lines)


def inspect_benign_popup(image: np.ndarray, ocr: OcrEngine) -> tuple[str, str | None]:
    """只读检测偶发干扰弹层：硬拦截付费风险词，识别每日月卡领取及常见非付费安全弹层。

    返回 ``(kind, matched_word)``，kind 取值：
    - ``"risk"``：命中付费风险词，严禁点击；
    - ``"monthly_claim"``：命中每日月卡待领取界面（剩余天数 + 点击领取）；
    - ``"tap_blank"``：命中「点击空白区域关闭 / 点击空白处继续 / 点击任意位置继续」安全弹层；
    - ``"esc"``：命中「公告 / 每日签到 / 关闭」等安全弹层；
    - ``"none"``：未检测到目标弹层文案。
    """
    lines = ocr.read(image, roi=ROI_POPUP_SCAN)
    risk = find_text(lines, POPUP_RISK_WORDS, min_confidence=0.65)
    if risk is not None:
        return "risk", risk.label
    monthly_stage, monthly_hit = inspect_monthly_card_popup(lines)
    if monthly_stage == "claim" and monthly_hit is not None:
        return "monthly_claim", monthly_hit.label
    tap_hit = find_text(lines, POPUP_TAP_CONTINUE_WORDS, min_confidence=0.70)
    if tap_hit is not None:
        return "tap_blank", tap_hit.label
    esc_hit = find_text(lines, POPUP_BENIGN_WORDS, min_confidence=0.70)
    if esc_hit is not None:
        return "esc", esc_hit.label
    return "none", None


def dismiss_benign_popup(ctx: BotContext, *, frame=None, max_steps: int = 3) -> bool:
    """偶发非付费弹层与每日月卡安全清障：仅当画面既非 hud 也非 menu 时检查并安全清理。

    支持两段式月卡连续清障（点击领取 -> 点击空白区域关闭）；付费风险词优先硬拦截（绝不点击并记录告警）。
    只要成功处理过至少一层安全弹层即返回 True，其余返回 False。
    """
    handled = False
    cur_frame = frame
    steps = max(1, int(max_steps))
    for step_idx in range(steps):
        if cur_frame is None:
            cur_frame = ctx.grab()
        state = detect_page(cur_frame.image, ctx.ocr)
        if state.page in ("hud", "menu"):
            return handled

        kind, matched = inspect_benign_popup(cur_frame.image, ctx.ocr)
        if kind == "risk":
            log.warning("检测到疑似付费/消费风险弹窗（命中「%s」），已硬拦截绝不点击", matched)
            return False
        if kind == "monthly_claim":
            log.info("检测到每日月卡待领取界面（命中「%s」），点击领取...", matched)
            ctx.click_norm(*MONTHLY_CARD_CLAIM_NORM, cooldown_s=0.9)
            handled = True
        elif kind == "tap_blank":
            log.info("检测到非付费提示弹层（命中「%s」），点击安全空白区清障...", matched)
            ctx.click_norm(*SAFE_POPUP_BLANK_NORM, cooldown_s=0.45)
            handled = True
        elif kind == "esc":
            log.info("检测到非付费干扰弹窗（命中「%s」），按 ESC 关闭...", matched)
            ctx.press("esc", cooldown_s=0.45)
            handled = True
        else:
            return handled

        if ctx.dry_run or step_idx + 1 >= steps:
            return handled
        # 若刚点过月卡领取或点击空白区，复检下一帧是否还有后续领奖关闭层（如月卡第 2 屏）
        cur_frame = None
        if kind == "monthly_claim":
            ctx.sleep(0.5)
    return handled


def find_menu_entry(image: np.ndarray, ocr: OcrEngine, label: str, *, roi: NormBox | None = None) -> MatchResult | None:
    """在 Esc 菜单网格内查找指定入口文字（只读）。"""
    if roi is None:
        if label in _LEFT_ENTRIES:
            roi = ROI_MENU_LEFT
        elif label in _RIGHT_ENTRIES:
            roi = ROI_MENU_RIGHT
    rois = (roi,) if roi is not None else (ROI_MENU_LEFT, ROI_MENU_RIGHT)
    for box in rois:
        hit = find_text(ocr.read(image, roi=box), [label], min_confidence=0.75)
        if hit is not None:
            return hit
    return None


def open_menu(ctx: BotContext, *, max_attempts: int = 3) -> PageResult:
    """从主界面打开 Esc 菜单（实机模式自动重试，避免刚进大世界偶发漏掉首次 ESC）。"""
    frame = ctx.grab()
    state = detect_page(frame.image, ctx.ocr)
    if state.page == "menu":
        return state
    if state.page != "hud":
        raise RuntimeError(f"当前不在主界面或菜单页，无法打开菜单：{state.reason}")
    if ctx.dry_run:
        ctx.press("esc")
        return state

    attempts = max(1, int(max_attempts))
    for i in range(attempts):
        if i > 0:
            # 首次未生效时先确保窗口切到前台，再用硬件扫描码补按一次 ESC
            ctx.wait_foreground(timeout_s=4.0)
        ctx.press("esc")
        try:
            _, res = ctx.wait_for(
                lambda f: r if (r := detect_page(f.image, ctx.ocr)).page == "menu" else None,
                timeout_s=3.5 if i < attempts - 1 else 5.0,
                poll_s=0.35,
                desc="Esc 菜单页",
            )
            return res
        except TaskTimeoutError:
            if i == attempts - 1:
                raise
    raise TaskTimeoutError("等待「Esc 菜单页」超时")


def back_to_hud(ctx: BotContext, *, max_esc: int = 3) -> PageResult:
    """返回大世界主界面；演练模式下只记录一次 ESC 计划并立刻返回。"""
    frame = ctx.grab()
    state = detect_page(frame.image, ctx.ocr)
    if state.page == "hud":
        return state
    if ctx.dry_run:
        ctx.press("esc")
        return state
    for _ in range(max(1, max_esc)):
        ctx.press("esc")
        ctx.sleep(0.5)
        try:
            frame = ctx.grab()
        except BlackFrameError:
            # 退出地产等 3D 界面时可能出现短暂黑屏过场，耐心等到画面恢复再判定
            frame, state = ctx.wait_for(
                lambda f: detect_page(f.image, ctx.ocr),
                timeout_s=10.0,
                poll_s=0.4,
                desc="过场加载结束",
            )
            if state.page == "hud":
                return state
            continue
        state = detect_page(frame.image, ctx.ocr)
        if state.page == "hud":
            return state
    # 连续按 ESC 仍未回主界面时，若画面既非 hud 也非 menu，做一次安全非付费弹层兜底清障
    if state.page == "unknown" and dismiss_benign_popup(ctx, frame=frame):
        ctx.sleep(0.5)
        try:
            frame = ctx.grab()
        except BlackFrameError:
            frame, state = ctx.wait_for(
                lambda f: detect_page(f.image, ctx.ocr),
                timeout_s=10.0,
                poll_s=0.4,
                desc="过场加载结束",
            )
        else:
            state = detect_page(frame.image, ctx.ocr)
        if state.page == "hud":
            return state
        if state.page == "menu":
            ctx.press("esc")
            ctx.sleep(0.5)
            state = detect_page(ctx.grab().image, ctx.ocr)
            if state.page == "hud":
                return state
    raise RuntimeError(f"连续按 ESC {max_esc} 次后仍未回到大世界主界面")


def click_menu_entry(ctx: BotContext, label: str, *, roi: NormBox | None = None) -> MatchResult:
    """在当前 Esc 菜单页定位并点击指定文字入口。"""
    frame = ctx.grab()
    state = detect_page(frame.image, ctx.ocr)
    if state.page != "menu":
        raise RuntimeError(f"当前不在 Esc 菜单页，无法点击入口「{label}」：{state.reason}")
    hit = find_menu_entry(frame.image, ctx.ocr, label, roi=roi)
    if hit is None:
        raise RuntimeError(f"Esc 菜单页未找到入口「{label}」")
    ctx.click_match(hit, frame)
    return hit


def click_menu_shortcut(ctx: BotContext, key: str) -> tuple[int, int]:
    """点击 Esc 菜单无文字快捷图标（如 mail / prev_page / next_page / close）。"""
    if key not in MENU_SHORTCUTS:
        raise KeyError(f"未知菜单快捷图标: {key}（可选: {', '.join(MENU_SHORTCUTS)}）")
    frame = ctx.grab()
    state = detect_page(frame.image, ctx.ocr)
    if state.page != "menu":
        raise RuntimeError(f"当前不在 Esc 菜单页，无法点击快捷图标「{key}」：{state.reason}")
    nx, ny = MENU_SHORTCUTS[key]
    return ctx.click_norm(nx, ny)


def ensure_menu_page1(ctx: BotContext) -> bool:
    """确认当前 Esc 菜单停在第 1 页；若在第 2 页则点击左箭头翻回。

    返回 True 表示当前画面已确认在第 1 页；False 表示演练模式下计划翻页。
    """
    frame = ctx.grab()
    if find_text(ctx.ocr.read(frame.image, roi=ROI_MENU_LEFT), ["城中大事", "待办事项"], min_confidence=0.75) is not None:
        return True
    click_menu_shortcut(ctx, "prev_page")
    if ctx.dry_run:
        return False
    ctx.wait_for(
        lambda f: find_text(ctx.ocr.read(f.image, roi=ROI_MENU_LEFT), ["城中大事", "待办事项"], min_confidence=0.75),
        timeout_s=4.0,
        poll_s=0.3,
        desc="Esc 菜单第 1 页",
    )
    return True


@register_task("nav", "主界面与菜单识别", "识别当前画面是主界面（HUD）还是 Esc 菜单页并给出导航演练")
def run_nav(ctx: BotContext) -> str:
    frame = ctx.grab()
    state = detect_page(frame.image, ctx.ocr)
    if state.page == "unknown":
        raise RuntimeError(state.reason)
    mode = "演练" if ctx.dry_run else "实机"
    return f"[{mode}] {state.page}: {state.reason}"


@register_task("probe_esc", "ESC 实机探针", "发送 1 次可逆 ESC 按键并验证 hud↔menu 切换（默认演练）")
def run_probe_esc(ctx: BotContext) -> str:
    ctx.wait_foreground(timeout_s=8.0)
    frame = ctx.grab()
    before = detect_page(frame.image, ctx.ocr)
    if before.page not in ("hud", "menu"):
        raise RuntimeError(f"请先停在大世界主界面或 Esc 菜单页再运行探针（当前：{before.reason}）")

    target = "menu" if before.page == "hud" else "hud"
    ctx.press("esc")
    if ctx.dry_run:
        return f"[演练] 识别到 {before.page}，计划发送 1 次 ESC 切换至 {target}"

    ctx.wait_for(
        lambda f: r if (r := detect_page(f.image, ctx.ocr)).page == target else None,
        timeout_s=4.0,
        poll_s=0.3,
        desc=f"ESC 切换至 {target}",
    )
    return f"[实机] ESC 硬件扫描码验证通过：{before.page} -> {target}"


@register_task("probe_click", "点击实机探针", "在 Esc 菜单点击右上关闭按钮并验证返回主界面（默认演练）")
def run_probe_click(ctx: BotContext) -> str:
    ctx.wait_foreground(timeout_s=8.0)
    sx, sy = click_menu_shortcut(ctx, "close")
    if ctx.dry_run:
        return f"[演练] 已确认 Esc 菜单页，计划点击右上关闭按钮 ({sx}, {sy}) 返回 hud"

    ctx.wait_for(
        lambda f: r if (r := detect_page(f.image, ctx.ocr)).page == "hud" else None,
        timeout_s=4.0,
        poll_s=0.3,
        desc="点击关闭返回主界面",
    )
    return f"[实机] 鼠标坐标映射与点击验证通过：menu -> hud ({sx}, {sy})"
