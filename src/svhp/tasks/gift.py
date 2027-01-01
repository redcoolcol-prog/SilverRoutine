"""每日自动送礼任务（1920×1080 客户区画布原生原创实现，支持纯背包送礼与可选古董币自动补货）。

核心流程：
1. 从大世界主界面 / Esc 菜单进入「同谋」侧写页；
2. 利用同谋页 `E` 键顺次切换角色并 OCR 识别名字（双帧确认过滤满级角色与跳过名单）；
3. 点击「赠礼」按钮，核对确认弹窗中的目标角色名（若顶部提示被任务占用则安全跳过）；
4. 传送落地后检测交互栏「对话」选项的金色高亮边框（滚轮切至高亮后按 `F`，误进互动页自动 `Esc` 退回）；
5. 进入对话后点击「赠送礼物」打开送礼页，读取个人剩余/额外 `(+N)` 次数与今日总剩余次数；
6. 自适应扫描左下礼物栏（底部品质亮条判可用、左上红粉爱心判偏好、详情文案判专属），
   借助右上默契预览增量 `+XXX` 逐件核验点选结果（零外部模板依赖）；
7. 开启自动补货且喜欢/专属礼物不足时，退回同谋页经「记录 → 送礼指南 → 内幕交换」按预算严苛核验买齐后再回访送完；
8. 点击「赠送」后等待动画与「已获得」回礼弹窗结算，以全局今日可赠送次数减少核验成功再退出回大世界。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import cv2
import numpy as np

from svhp.capture import BlackFrameError
from svhp.coords import NormBox, crop_roi
from svhp.engine import BotContext, TaskTimeoutError, register_task
from svhp.tasks.gift_data import (
    DAILY_PERSON_LIMIT,
    GiftConfig,
    canonical_companion_name,
    clean_name,
    compute_person_need,
    format_gift_config_summary,
    names_match,
    normalize_gift_config,
)
from svhp.tasks.gift_shop import TAB_PROFILE_NORM, restock_liked_gifts_from_companion
from svhp.tasks.nav import (
    back_to_hud,
    click_menu_entry,
    detect_page,
    dismiss_benign_popup,
    ensure_menu_page1,
    open_menu,
)
from svhp.vision import MatchResult, OcrEngine, find_text

log = logging.getLogger("svhp")

# ---------- 同谋页 ROI ----------
ROI_COMPANION_HEADER: NormBox = (0.04, 0.02, 0.195, 0.12)
ROI_COMPANION_GIFT_BTN: NormBox = (0.37, 0.18, 0.50, 0.31)
ROI_COMPANION_PROGRESS: NormBox = (0.30, 0.35, 0.43, 0.48)

# ---------- 确认弹窗与顶部提示横幅 ROI ----------
ROI_DIALOG_PROMPT: NormBox = (0.18, 0.42, 0.82, 0.58)
ROI_DIALOG_CONFIRM: NormBox = (0.50, 0.56, 0.68, 0.68)
ROI_TOP_BANNER: NormBox = (0.22, 0.10, 0.78, 0.22)

# ---------- 大世界交互栏、误入互动面板与对话选项 ROI ----------
ROI_WORLD_OPTIONS: NormBox = (0.50, 0.42, 0.68, 0.76)
ROI_INTERACT_PANEL: NormBox = (0.64, 0.18, 0.90, 0.48)
ROI_TALK_MENU: NormBox = (0.70, 0.46, 0.89, 0.78)

# ---------- 送礼主界面 ROI ----------
ROI_GIFT_TITLE: NormBox = (0.04, 0.02, 0.18, 0.10)
ROI_GIFT_TARGET_NAME: NormBox = (0.74, 0.17, 0.91, 0.27)
ROI_GIFT_PREVIEW: NormBox = (0.84, 0.22, 0.99, 0.34)
ROI_GIFT_COUNTS: NormBox = (0.85, 0.66, 0.99, 0.82)
ROI_GIFT_DETAIL: NormBox = (0.08, 0.58, 0.36, 0.76)
ROI_GIFT_ACTIONS: NormBox = (0.70, 0.87, 0.99, 0.99)

# ---------- 奖励回礼弹窗 ROI ----------
ROI_RECEIVED_TITLE: NormBox = (0.40, 0.16, 0.60, 0.28)
ROI_RECEIVED_HINT: NormBox = (0.36, 0.86, 0.64, 0.97)
SAFE_BLANK_NORM: tuple[float, float] = (0.50, 0.92)

_PROGRESS_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_PERSON_LEFT_RE = re.compile(r"(\d+)\s*/\s*(\d+)(?:\s*[(（]\s*\+\s*(\d+)\s*[)）])?")
_TODAY_LEFT_RE = re.compile(r"可赠送[：:]?\s*(\d+)")
_PREVIEW_BONUS_RE = re.compile(r"\+\s*(\d+)")

# 礼物卡片水平步长与最多扫描格数（基于 1920×1080 参考画布）
_CARD_FIRST_CX = 112
_CARD_STEP_X = 96
_CARD_HALF_W = 40
_CARD_HEIGHT = 80
_MAX_CARD_SLOTS = 12

# 专属礼物识别阈值与文案特征
_EXCLUSIVE_DESC_KEYWORDS: tuple[str, ...] = ("特别的意义", "特定角色", "专属")
_EXCLUSIVE_MIN_DELTA = 400


@dataclass(frozen=True)
class CompanionPageState:
    ready: bool
    name: str = ""
    tab: str = ""  # "侧写" | "记录" | ""
    gift_button: MatchResult | None = None
    has_progress: bool = False
    progress: tuple[int, int] | None = None


@dataclass(frozen=True)
class WorldOptionsState:
    labels: tuple[str, ...]
    dialogue_hit: MatchResult | None = None
    dialogue_selected: bool = False


@dataclass(frozen=True)
class GiftCardSlot:
    index: int
    center: tuple[int, int]       # 1920×1080 参考画布像素中心
    minus_point: tuple[int, int]  # 选中后右上角减号大致坐标
    usable: bool
    liked: bool
    selected: bool


@dataclass(frozen=True)
class GiftPageState:
    target_name: str
    person_left: int
    bonus_left: int
    total_left: int
    preview_bonus: int
    detail_text: str
    cards: tuple[GiftCardSlot, ...]
    submit_hit: MatchResult | None = None
    clear_hit: MatchResult | None = None


def _ocr_upscaled(image: np.ndarray, ocr: OcrEngine, roi: NormBox, *, scale: float = 2.0):
    """对细小或低对比数字区域做局部放大后执行 OCR（不污染默认缓存）。"""
    patch, _ = crop_roi(image, roi)
    if patch.size == 0:
        return []
    big = cv2.resize(patch, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return ocr.read(big, use_cache=False)


# ======================================================================
# 一、只读视觉识别层（全离线可测）
# ======================================================================

def inspect_companion_page(image: np.ndarray, ocr: OcrEngine) -> CompanionPageState:
    """只读识别同谋侧写页：当前角色名、赠礼按钮与默契进度。"""
    btn = find_text(ocr.read(image, roi=ROI_COMPANION_GIFT_BTN), ["赠礼"], min_confidence=0.72)
    if btn is None:
        return CompanionPageState(ready=False)

    header_lines = ocr.read(image, roi=ROI_COMPANION_HEADER)
    name = ""
    tab = ""
    for line in sorted(header_lines, key=lambda b: b.center[1]):
        cleaned = clean_name(line.text)
        if not cleaned:
            continue
        if cleaned in ("侧写", "记录"):
            tab = cleaned
            continue
        if cleaned in ("同谋", "Q", "E"):
            continue
        if not re.search(r"[\u4e00-\u9fff]", cleaned):
            continue
        cand = canonical_companion_name(line.text)
        if cand:
            name = cand
            break

    prog_lines = ocr.read(image, roi=ROI_COMPANION_PROGRESS)
    progress: tuple[int, int] | None = None
    if tab != "记录":
        for line in prog_lines:
            m = _PROGRESS_RE.search(line.text)
            if m:
                progress = (int(m.group(1)), int(m.group(2)))
                break

    return CompanionPageState(
        ready=bool(name),
        name=name,
        tab=tab,
        gift_button=btn,
        has_progress=progress is not None,
        progress=progress,
    )


def is_companion_page(image: np.ndarray, ocr: OcrEngine) -> bool:
    """判断当前是否已处于同谋侧写页（供 daily/pipeline ready_check 使用）。"""
    return inspect_companion_page(image, ocr).ready


def inspect_gift_confirm_dialog(
    image: np.ndarray,
    ocr: OcrEngine,
    target_name: str,
) -> MatchResult | None:
    """识别「是否...向某某赠送礼物?」确认弹窗并返回「确认」按钮命中框。"""
    prompt_lines = ocr.read(image, roi=ROI_DIALOG_PROMPT)
    joined = clean_name("".join(line.text for line in prompt_lines))
    if not joined or "是否" not in joined or "赠送礼物" not in joined:
        return None
    target_clean = clean_name(target_name)
    if target_clean and target_clean not in joined:
        # 容忍长名偶发单字 OCR 抖动：截取「向...赠送礼物」中间人名比对
        m = re.search(r"向(.+?)赠送礼物", joined)
        if not m or not names_match(m.group(1), target_clean):
            return None
    return find_text(ocr.read(image, roi=ROI_DIALOG_CONFIRM), ["确认"], min_confidence=0.75, exact=True)


def inspect_top_banner(image: np.ndarray, ocr: OcrEngine) -> str:
    """读取顶部系统提示横幅文本（如「已被任务占用」「今日收不下更多的礼物了」）。"""
    lines = ocr.read(image, roi=ROI_TOP_BANNER)
    text = "".join(line.text for line in lines if line.confidence >= 0.70).strip()
    return text if len(re.findall(r"[\u4e00-\u9fff]", text)) >= 4 else ""


def is_occupied_banner(banner_text: str, target_name: str) -> bool:
    """判断顶部横幅是否提示当前目标角色被任务占用。"""
    cleaned = clean_name(banner_text)
    if "任务占用" not in cleaned and "已被任务" not in cleaned:
        return False
    prefix = cleaned.split("已被任务", 1)[0].split("任务占用", 1)[0]
    if not prefix or not target_name:
        return True
    return clean_name(target_name) in prefix or names_match(prefix, target_name)


def is_option_row_highlighted(
    image: np.ndarray,
    cy: int,
    *,
    x_norm: tuple[float, float] = (0.52, 0.68),
) -> bool:
    """通过文字上下两侧金色边框密度判断交互选项行是否处于当前选中态。"""
    h, w = image.shape[:2]
    x0 = max(0, int(round(w * x_norm[0])))
    x1 = min(w, int(round(w * x_norm[1])))
    if x1 <= x0:
        return False

    def _gold_density(y0: int, y1: int) -> float:
        ry0 = max(0, y0)
        ry1 = min(h, y1)
        if ry1 <= ry0:
            return 0.0
        strip = image[ry0:ry1, x0:x1, :3].astype(np.int16)
        mask = (strip[..., 2] - strip[..., 0] > 35) & (strip[..., 2] > 145)
        return float(mask.mean(axis=1).max())

    top = _gold_density(cy - 38, cy - 18)
    bot = _gold_density(cy + 18, cy + 38)
    return min(top, bot) >= 0.50


def inspect_world_options(image: np.ndarray, ocr: OcrEngine) -> WorldOptionsState:
    """识别大世界人物身旁的交互选项列表，判断「对话」是否存在及是否被高亮选中。"""
    lines = ocr.read(image, roi=ROI_WORLD_OPTIONS)
    labels: list[str] = []
    dialogue_hit: MatchResult | None = None
    for line in lines:
        if line.confidence < 0.72:
            continue
        cleaned = clean_name(line.text)
        if not cleaned:
            continue
        labels.append(cleaned)
        if cleaned == "对话" and dialogue_hit is None:
            xs = [p[0] for p in line.box] if line.box else [line.center[0]]
            ys = [p[1] for p in line.box] if line.box else [line.center[1]]
            dialogue_hit = MatchResult(
                label=line.text,
                confidence=line.confidence,
                center=line.center,
                rect=(min(xs), min(ys), max(xs), max(ys)),
                source="ocr",
            )
    selected = bool(dialogue_hit is not None and is_option_row_highlighted(image, dialogue_hit.center[1]))
    return WorldOptionsState(labels=tuple(labels), dialogue_hit=dialogue_hit, dialogue_selected=selected)


def is_interaction_panel_open(image: np.ndarray, ocr: OcrEngine) -> bool:
    """检测是否误按 F 进入了角色「互动」白底动作面板（如同行/牵手/肩上小憩）。"""
    lines = ocr.read(image, roi=ROI_INTERACT_PANEL)
    return find_text(lines, ["同行", "牵手", "肩上小憩"], min_confidence=0.72) is not None


def inspect_talk_menu(image: np.ndarray, ocr: OcrEngine) -> MatchResult | None:
    """识别人物对话菜单中的「赠送礼物」按钮。"""
    lines = ocr.read(image, roi=ROI_TALK_MENU)
    return find_text(lines, ["赠送礼物"], min_confidence=0.75)


def _locate_card_bar_y(image: np.ndarray) -> int | None:
    """自适应扫描左下礼物栏首个槽位的底部彩色品质亮条纵坐标（兼容不同窗口比例）。"""
    h, w = image.shape[:2]
    y0 = int(round(h * 0.82))
    y1 = int(round(h * 0.96))
    x0 = int(round(w * 0.039))
    x1 = int(round(w * 0.078))
    band = image[y0:y1, x0:x1]
    if band.size == 0:
        return None
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    score = (hsv[..., 1].astype(np.float32) * hsv[..., 2].astype(np.float32)).mean(axis=1)
    peak_idx = int(np.argmax(score))
    if float(score[peak_idx]) < 4500.0:
        return None
    return y0 + peak_idx


def detect_gift_cards(image: np.ndarray) -> tuple[GiftCardSlot, ...]:
    """扫描左下礼物栏卡片槽位，识别可用亮条、偏好红心与当前选中态。"""
    h, w = image.shape[:2]
    bar_y = _locate_card_bar_y(image)
    if bar_y is None:
        return ()

    sx = w / 1920.0
    sy = h / 1080.0
    half_w = max(12, int(round(_CARD_HALF_W * sx)))
    card_h = max(24, int(round(_CARD_HEIGHT * sy)))
    y_top = max(0, bar_y - card_h)
    y_bot = min(h, bar_y + 2)

    slots: list[GiftCardSlot] = []
    for idx in range(_MAX_CARD_SLOTS):
        cx = int(round((_CARD_FIRST_CX + idx * _CARD_STEP_X) * sx))
        x0 = max(0, cx - half_w)
        x1 = min(w, cx + half_w)
        if x1 - x0 < 20:
            break

        # 1. 底部品质条：亮起且有明显色彩饱和度才表示当前角色可收
        bar = image[max(0, bar_y - 2):min(h, bar_y + 3), x0 + 8:x1 - 8, :3].astype(np.float32)
        if bar.size == 0:
            break
        bar_mean = bar.mean(axis=(0, 1))
        bar_v = float(bar_mean.max())
        bar_c = float(bar_mean.max() - bar_mean.min())
        if bar_v < 50.0 or bar_c < 16.0:
            break
        usable = bool(bar_v >= 140.0 and bar_c >= 42.0)

        # 2. 左上角红粉色爱心图标（偏好礼物）
        heart = image[y_top + 2:min(h, y_top + 28), x0 + 6:min(w, x0 + 34), :3].astype(np.int16)
        pink_ratio = (
            float(((heart[..., 2] > 215) & (heart[..., 2] - heart[..., 1] > 70) & (heart[..., 2] - heart[..., 0] > 70)).mean())
            if heart.size
            else 0.0
        )
        liked = pink_ratio >= 0.14

        # 3. 选中态判定（左侧亮白边框 + 右上角白色圆底减号）
        left_strip = image[y_top + 12:max(y_top + 13, y_bot - 12), max(0, x0 - 3):min(w, x0 + 3), :3]
        frame_ratio = float((left_strip.min(axis=2).max(axis=1) > 170).mean()) if left_strip.size else 0.0
        minus_box = image[max(0, y_top - 4):min(h, y_top + 22), max(0, x1 - 26):max(1, x1 - 2), :3]
        minus_white = (
            float(((minus_box[..., 0] > 210) & (minus_box[..., 1] > 210) & (minus_box[..., 2] > 210)).mean())
            if minus_box.size
            else 0.0
        )
        selected = frame_ratio >= 0.70 or minus_white >= 0.35

        cy = int(round((y_top + y_bot) / 2.0))
        minus_pt = (max(0, x1 - 12), max(0, y_top + 8))
        slots.append(
            GiftCardSlot(
                index=idx,
                center=(cx, cy),
                minus_point=minus_pt,
                usable=usable,
                liked=liked,
                selected=selected,
            )
        )
    return tuple(slots)


def inspect_gift_page(image: np.ndarray, ocr: OcrEngine) -> GiftPageState | None:
    """只读解析送礼主界面：标题、角色名、个人/全局剩余次数、实时预览增量、礼物详情与卡片。"""
    title_hit = find_text(ocr.read(image, roi=ROI_GIFT_TITLE), ["赠送礼物"], min_confidence=0.75)
    if title_hit is None:
        return None

    # 读取右下次数区（2x 放大，确保金色细体 3/3 (+0) 与今日可赠送稳定读出）
    count_lines = _ocr_upscaled(image, ocr, ROI_GIFT_COUNTS, scale=2.0)
    count_text = " ".join(line.text for line in count_lines)
    m_person = _PERSON_LEFT_RE.search(count_text)
    m_today = _TODAY_LEFT_RE.search(count_text)
    if m_person is None or m_today is None:
        return None
    person_left = int(m_person.group(1))
    person_cap = int(m_person.group(2))
    bonus_left = int(m_person.group(3) or 0)
    total_left = int(m_today.group(1))
    if person_cap != DAILY_PERSON_LIMIT or person_left > DAILY_PERSON_LIMIT + 3:
        return None

    # 读取当前送礼角色名
    name_lines = ocr.read(image, roi=ROI_GIFT_TARGET_NAME)
    target_name = ""
    for line in name_lines:
        if re.search(r"[\u4e00-\u9fff]", line.text):
            target_name = canonical_companion_name(line.text)
            if target_name:
                break

    # 读取右上默契度实时预览增量（如 +200 / +600 / +1000 / +1200）
    preview_lines = ocr.read(image, roi=ROI_GIFT_PREVIEW)
    preview_joined = " ".join(line.text for line in preview_lines)
    m_bonus = _PREVIEW_BONUS_RE.search(preview_joined)
    preview_bonus = int(m_bonus.group(1)) if m_bonus else 0

    # 读取左下当前高亮礼物详情（用于识别专属礼物）
    detail_lines = ocr.read(image, roi=ROI_GIFT_DETAIL)
    detail_text = "".join(line.text for line in detail_lines)

    # 读取右下按钮区（「清空选择」「赠送」）
    action_lines = ocr.read(image, roi=ROI_GIFT_ACTIONS)
    submit_hit = find_text(action_lines, ["赠送"], min_confidence=0.75, exact=True)
    clear_hit = find_text(action_lines, ["清空选择"], min_confidence=0.72)

    return GiftPageState(
        target_name=target_name,
        person_left=person_left,
        bonus_left=bonus_left,
        total_left=total_left,
        preview_bonus=preview_bonus,
        detail_text=detail_text,
        cards=detect_gift_cards(image),
        submit_hit=submit_hit,
        clear_hit=clear_hit,
    )


def inspect_received_popup(image: np.ndarray, ocr: OcrEngine) -> bool:
    """识别好感升级回礼弹出的「已获得」界面。"""
    if find_text(ocr.read(image, roi=ROI_RECEIVED_TITLE), ["已获得"], min_confidence=0.75) is None:
        return False
    hint = find_text(
        ocr.read(image, roi=ROI_RECEIVED_HINT),
        ["点击空白区域关闭", "点击空白处关闭", "点击空白处继续", "点击任意位置继续"],
        min_confidence=0.68,
    )
    return hint is not None


def _is_exclusive_detail(detail_text: str, single_delta: int) -> bool:
    """根据礼物描述关键词或单件默契增量判断是否为角色专属/高好感礼。"""
    if any(k in detail_text for k in _EXCLUSIVE_DESC_KEYWORDS):
        return True
    return single_delta >= _EXCLUSIVE_MIN_DELTA


# ======================================================================
# 二、实机执行状态机
# ======================================================================

def _ensure_profile_tab(ctx: BotContext, comp: CompanionPageState) -> CompanionPageState:
    """若当前停在同谋「记录」页签，自动切回「侧写」页签，避免因记录页无默契进度行而误判满级。"""
    if not comp.ready or comp.tab != "记录":
        return comp
    for _ in range(2):
        ctx.click_norm(*TAB_PROFILE_NORM, cooldown_s=0.45)
        try:
            _, fresh = ctx.wait_for(
                lambda f: s if (s := inspect_companion_page(f.image, ctx.ocr)).ready and s.tab != "记录" else None,
                timeout_s=3.0,
                poll_s=0.25,
                desc="同谋侧写页签",
            )
            return fresh
        except TaskTimeoutError:
            continue
    return inspect_companion_page(ctx.grab().image, ctx.ocr)


def _enter_companion_page(ctx: BotContext) -> CompanionPageState:
    """确保进入同谋侧写页（支持从大世界、Esc 菜单或已在同谋页进入）。"""
    frame = ctx.grab()
    comp = inspect_companion_page(frame.image, ctx.ocr)
    if comp.ready:
        return _ensure_profile_tab(ctx, comp)

    page = detect_page(frame.image, ctx.ocr)
    if page.page not in ("hud", "menu"):
        if dismiss_benign_popup(ctx, frame=frame):
            ctx.sleep(0.5)
            frame = ctx.grab()
            comp = inspect_companion_page(frame.image, ctx.ocr)
            if comp.ready:
                return _ensure_profile_tab(ctx, comp)
            page = detect_page(frame.image, ctx.ocr)

    if page.page == "hud":
        open_menu(ctx)
    elif page.page != "menu":
        back_to_hud(ctx, max_esc=4)
        open_menu(ctx)

    ensure_menu_page1(ctx)
    click_menu_entry(ctx, "同谋")
    try:
        _, comp = ctx.wait_for(
            lambda f: s if (s := inspect_companion_page(f.image, ctx.ocr)).ready else None,
            timeout_s=5.0,
            poll_s=0.35,
            desc="同谋侧写页",
        )
        return _ensure_profile_tab(ctx, comp)
    except TaskTimeoutError:
        try:
            still_menu = detect_page(ctx.grab().image, ctx.ocr).page == "menu"
        except BlackFrameError:
            still_menu = False
        if still_menu:
            log.info("点击「同谋」后仍停在菜单页，正在补点一次...")
            click_menu_entry(ctx, "同谋")
        _, comp = ctx.wait_for(
            lambda f: s if (s := inspect_companion_page(f.image, ctx.ocr)).ready else None,
            timeout_s=12.0,
            poll_s=0.4,
            max_poll_s=0.9,
            desc="同谋侧写页",
        )
        return _ensure_profile_tab(ctx, comp)


def _switch_next_companion(ctx: BotContext, prev_name: str) -> CompanionPageState | None:
    """在同谋侧写页按 `E` 切换到下一位角色；若未能切换则返回 None。"""
    for _ in range(2):
        ctx.press("e", cooldown_s=0.45)
        try:
            _, st = ctx.wait_for(
                lambda f: s if (s := inspect_companion_page(f.image, ctx.ocr)).ready and s.name != prev_name else None,
                timeout_s=3.5,
                poll_s=0.25,
                desc="切换下一位同谋",
            )
            return st
        except TaskTimeoutError:
            continue
    return None


def _select_companion_by_name(ctx: BotContext, current: CompanionPageState, target_name: str) -> CompanionPageState | None:
    """使用 `E` 键轮询同谋列表直至定位到指定角色（绕满一圈未找到返回 None）。"""
    if names_match(current.name, target_name):
        return current
    start_name = current.name
    seen: set[str] = {start_name}
    cur = current
    for _ in range(24):
        nxt = _switch_next_companion(ctx, cur.name)
        if nxt is None:
            return None
        cur = nxt
        if names_match(cur.name, target_name):
            return cur
        if cur.name in seen:
            return None
        seen.add(cur.name)
    return None


def _click_gift_invite_and_teleport(ctx: BotContext, comp: CompanionPageState) -> tuple[bool, str]:
    """点击同谋页「赠礼」图标并确认传送；若角色被任务占用返回 (False, 原因)。"""
    assert comp.gift_button is not None
    bx, by = comp.gift_button.center
    # 点击「赠礼」文字略下方 18px 命中礼盒图标主体，规避文字上下微浮
    click_nx = bx / 1920.0
    click_ny = min(0.95, (by + 18) / 1080.0)

    confirm_hit: MatchResult | None = None
    confirm_frame = None
    for attempt in range(3):
        ctx.click_norm(click_nx, click_ny, cooldown_s=0.5)
        deadline = ctx._clock() + 3.5
        while ctx._clock() < deadline:
            try:
                frame = ctx.grab()
            except BlackFrameError:
                ctx.sleep(0.25)
                continue
            banner = inspect_top_banner(frame.image, ctx.ocr)
            if banner and is_occupied_banner(banner, comp.name):
                return False, f"{comp.name}正被任务占用，已跳过"
            hit = inspect_gift_confirm_dialog(frame.image, ctx.ocr, comp.name)
            if hit is not None:
                confirm_hit = hit
                confirm_frame = frame
                break
            ctx.sleep(0.25)
        if confirm_hit is not None:
            break
        if attempt == 2:
            return False, f"未弹出向「{comp.name}」赠送礼物的确认窗，已跳过"

    assert confirm_hit is not None and confirm_frame is not None
    ctx.click_match(confirm_hit, confirm_frame, cooldown_s=0.6)
    return True, ""


def _approach_and_open_gift_page(ctx: BotContext, target_name: str) -> tuple[GiftPageState | None, str]:
    """等待传送落地，滚轮选中「对话」并进入「赠送礼物」页面。"""
    # 1. 等待传送加载结束并出现交互选项或大世界 HUD
    world_since: float | None = None
    deadline = ctx._clock() + 45.0
    opts: WorldOptionsState | None = None

    while ctx._clock() < deadline:
        try:
            frame = ctx.grab()
        except BlackFrameError:
            world_since = None
            ctx.sleep(0.4)
            continue

        cur_opts = inspect_world_options(frame.image, ctx.ocr)
        if cur_opts.dialogue_hit is not None:
            opts = cur_opts
            break

        if detect_page(frame.image, ctx.ocr).page == "hud":
            if world_since is None:
                world_since = ctx._clock()
            elif ctx._clock() - world_since >= 6.0:
                # 极少数点位（如沙盘对面）可能离角色略远，尝试轻步绕前一次再探测
                if not cur_opts.labels:
                    log.info("传送后暂未看到「%s」的对话选项，尝试小步靠近...", target_name)
                    ctx.hold_key("w", 0.55, cooldown_s=0.15)
                    ctx.hold_key("d", 0.45, cooldown_s=0.15)
                    ctx.hold_key("w", 0.70, cooldown_s=0.35)
                    after = inspect_world_options(ctx.grab().image, ctx.ocr)
                    if after.dialogue_hit is not None:
                        opts = after
                        break
                near = "、".join(cur_opts.labels) if cur_opts.labels else "无"
                return None, f"传送后未看到「{target_name}」的对话选项（附近：{near}）"
        else:
            world_since = None
        ctx.sleep(0.35)

    if opts is None or opts.dialogue_hit is None:
        return None, f"等待「{target_name}」传送落地与对话选项超时"

    # 2. 滚轮确保「对话」处于金色高亮选中态（避免像录屏误进「互动」面板）
    selected_ok = opts.dialogue_selected
    for _ in range(8):
        if selected_ok:
            break
        ctx.scroll_norm(0.58, 0.56, -1, cooldown_s=0.28)
        cur = inspect_world_options(ctx.grab().image, ctx.ocr)
        if cur.dialogue_hit is not None and cur.dialogue_selected:
            selected_ok = True
            break
    if not selected_ok:
        return None, f"未能将交互焦点切换至「{target_name}」的「对话」选项"

    # 3. 按 F 进入对话；若不慎误入「互动」白底面板则按 Esc 退回重选一次
    for attempt in range(2):
        ctx.press("f", cooldown_s=0.55)
        talk_deadline = ctx._clock() + 10.0
        talk_hit: MatchResult | None = None
        talk_frame = None
        entered_interact = False
        while ctx._clock() < talk_deadline:
            frame = ctx.grab()
            if is_interaction_panel_open(frame.image, ctx.ocr):
                entered_interact = True
                break
            hit = inspect_talk_menu(frame.image, ctx.ocr)
            if hit is not None:
                talk_hit = hit
                talk_frame = frame
                break
            ctx.sleep(0.3)

        if entered_interact and attempt == 0:
            log.info("检测到误入互动面板，按 Esc 退回重新切换至「对话」...")
            ctx.press("esc", cooldown_s=0.5)
            ctx.scroll_norm(0.58, 0.56, -1, cooldown_s=0.3)
            continue

        if talk_hit is None or talk_frame is None:
            return None, f"进入「{target_name}」对话后未找到「赠送礼物」选项"

        # 直接点击 OCR 定位到的「赠送礼物」按钮并等待送礼页就绪
        ctx.click_match(talk_hit, talk_frame, cooldown_s=0.55)
        try:
            _, gift_state = ctx.wait_for(
                lambda f: inspect_gift_page(f.image, ctx.ocr),
                timeout_s=7.0,
                poll_s=0.35,
                desc="赠送礼物页",
            )
            return gift_state, ""
        except TaskTimeoutError:
            ctx.press("f", cooldown_s=0.45)
            try:
                _, gift_state = ctx.wait_for(
                    lambda f: inspect_gift_page(f.image, ctx.ocr),
                    timeout_s=5.0,
                    poll_s=0.35,
                    desc="赠送礼物页",
                )
                return gift_state, ""
            except TaskTimeoutError:
                return None, f"点击「赠送礼物」后未能打开「{target_name}」的送礼界面"

    return None, f"未能进入「{target_name}」的送礼界面"


def _click_card_and_wait_delta(
    ctx: BotContext,
    card: GiftCardSlot,
    prev_bonus: int,
) -> tuple[GiftPageState | None, int, bool]:
    """点击单张礼物卡片并等待默契预览增量上升。

    返回 ``(latest_page, delta, cap_reached)``：
    - ``delta > 0``：本次点击成功多选了 1 件礼物；
    - ``cap_reached=True``：顶部出现「收不下更多」上限提示；
    - ``delta == 0`` 且 ``not cap_reached``：该卡片库存已选完或点击未生效。
    """
    for _ in range(2):
        ctx.click_norm(card.center[0] / 1920.0, card.center[1] / 1080.0, cooldown_s=0.35)
        deadline = ctx._clock() + 1.4
        latest: GiftPageState | None = None
        while ctx._clock() < deadline:
            frame = ctx.grab()
            banner = inspect_top_banner(frame.image, ctx.ocr)
            if banner and ("收不下" in banner or "上限" in banner):
                return inspect_gift_page(frame.image, ctx.ocr), 0, True
            page = inspect_gift_page(frame.image, ctx.ocr)
            if page is not None:
                latest = page
                if page.preview_bonus > prev_bonus:
                    return page, page.preview_bonus - prev_bonus, False
            ctx.sleep(0.18)
        if latest is not None and latest.preview_bonus > prev_bonus:
            return latest, latest.preview_bonus - prev_bonus, False
    return inspect_gift_page(ctx.grab().image, ctx.ocr), 0, False


def _undo_card_selection(ctx: BotContext, card: GiftCardSlot, expected_bonus: int) -> GiftPageState | None:
    """撤回刚刚试探点选的 1 件普通礼物（优先点卡片右上减号，失败回退点清空选择）。"""
    ctx.click_norm(card.minus_point[0] / 1920.0, card.minus_point[1] / 1080.0, cooldown_s=0.35)
    page = inspect_gift_page(ctx.grab().image, ctx.ocr)
    if page is not None and page.preview_bonus <= expected_bonus:
        return page
    if page is not None and page.clear_hit is not None:
        ctx.click_match(page.clear_hit, ctx.last_frame, cooldown_s=0.35)
        return inspect_gift_page(ctx.grab().image, ctx.ocr)
    return page


def _select_and_submit_gifts(
    ctx: BotContext,
    page: GiftPageState,
    want: int,
    cfg: GiftConfig,
    *,
    allow_normal_override: bool | None = None,
) -> tuple[int, int, str]:
    """按策略点选最多 want 件礼物并送出。返回 ``(实际送出件数, 最新今日剩余, 说明)``。"""
    allow_normal = cfg.allow_normal_gift if allow_normal_override is None else bool(allow_normal_override)
    usable_cards = [c for c in page.cards if c.usable]
    if not usable_cards:
        return 0, page.total_left, "背包中无当前角色可接收的礼物"

    # 排序：带粉红爱心的偏好礼物优先，其次其余亮起可用卡片（含角色专属礼与普通礼）
    ordered_cards = [c for c in usable_cards if c.liked] + [c for c in usable_cards if not c.liked]

    cur_page = page
    selected_total = 0
    probed_normal = False
    reached_cap = False

    for card in ordered_cards:
        if selected_total >= want or reached_cap:
            break
        if not card.liked and not allow_normal and probed_normal:
            # 仅送喜欢/专属模式下，一旦在首个无爱心槽位确认已进入普通礼物区即停止探测
            break

        while selected_total < want:
            prev_bonus = cur_page.preview_bonus
            nxt_page, delta, cap_reached = _click_card_and_wait_delta(ctx, card, prev_bonus)
            if cap_reached:
                reached_cap = True
                break
            if nxt_page is None or delta <= 0:
                # 当前卡片库存已选完，换下一张可用卡片
                break

            # 仅送喜欢/专属模式：对无爱心卡片首次试探核验是否专属礼
            if not card.liked and not allow_normal:
                if not _is_exclusive_detail(nxt_page.detail_text, delta):
                    log.info(
                        "卡片槽位 %d 为普通礼物（+%d），当前阶段仅送喜欢/专属，自动撤回并跳过",
                        card.index,
                        delta,
                    )
                    reverted = _undo_card_selection(ctx, card, prev_bonus)
                    if reverted is not None:
                        cur_page = reverted
                    probed_normal = True
                    break

            cur_page = nxt_page
            selected_total += 1
        if selected_total >= want or reached_cap:
            break

    if selected_total <= 0:
        return 0, cur_page.total_left, "无符合偏好策略的可送礼物"

    # 点击「赠送」前再次核对按钮就绪
    frame = ctx.grab()
    ready_page = inspect_gift_page(frame.image, ctx.ocr)
    if ready_page is None or ready_page.submit_hit is None:
        raise RuntimeError("选好礼物后未识别到「赠送」按钮，已中止送礼")

    before_total = ready_page.total_left
    ctx.click_match(ready_page.submit_hit, frame, cooldown_s=0.6)

    if not cfg.wait_settlement:
        ctx.sleep(1.8)
        return selected_total, max(0, before_total - selected_total), ""

    # 稳妥结算模式：等待赠礼演出与好感升级「已获得」弹窗完成；
    # 核验以全局「今日可赠送」严格减少为准（兼容送礼途中新触发「今日兴致很高 (+1)」导致个人分子未减的情况）
    settled_page: GiftPageState | None = None
    popups_dismissed = 0
    for _ in range(6):
        segment_deadline = ctx._clock() + 32.0
        saw_popup = False
        while ctx._clock() < segment_deadline:
            try:
                f = ctx.grab()
            except BlackFrameError:
                ctx.sleep(0.4)
                continue
            if inspect_received_popup(f.image, ctx.ocr):
                log.info("检测到好感升级回礼「已获得」弹窗，点击安全空白区关闭...")
                ctx.click_norm(*SAFE_BLANK_NORM, cooldown_s=0.7)
                popups_dismissed += 1
                saw_popup = True
                break
            after = inspect_gift_page(f.image, ctx.ocr)
            if after is not None and after.total_left < before_total:
                settled_page = after
                break
            ctx.sleep(0.4)
        if settled_page is not None:
            break
        if not saw_popup:
            break

    if settled_page is None:
        raise RuntimeError(f"点击「赠送」后未核验到今日可赠送次数减少（原今日剩余 {before_total}）")

    actual_sent = max(1, before_total - settled_page.total_left)
    extra = f"（已清理 {popups_dismissed} 次回礼弹窗）" if popups_dismissed else ""
    return actual_sent, settled_page.total_left, extra


def _exit_gift_page_to_hud(ctx: BotContext) -> None:
    """安全退出送礼页回到大世界 HUD。"""
    for _ in range(4):
        try:
            frame = ctx.grab()
        except BlackFrameError:
            ctx.sleep(0.4)
            continue
        if detect_page(frame.image, ctx.ocr).page == "hud":
            return
        if inspect_received_popup(frame.image, ctx.ocr):
            ctx.click_norm(*SAFE_BLANK_NORM, cooldown_s=0.6)
            continue
        ctx.press("esc", cooldown_s=0.55)
    back_to_hud(ctx, max_esc=3)


def _confirm_max_level_without_progress(ctx: BotContext, comp: CompanionPageState) -> bool:
    """满级通用解双帧确认：等待 0.6s 复核，避免刚切换角色时进度条尚未渲染导致误判满级。"""
    if comp.has_progress or comp.tab == "记录":
        return False
    ctx.sleep(0.6)
    recheck = inspect_companion_page(ctx.grab().image, ctx.ocr)
    return (
        recheck.ready
        and recheck.tab != "记录"
        and names_match(recheck.name, comp.name)
        and not recheck.has_progress
    )


@register_task("gift", "每日送礼", "自动前往同谋页为角色赠送礼物（优先偏好/专属，可选古董币自动补货）")
def run_gift(ctx: BotContext, *, gift_config: GiftConfig | None = None) -> str:
    """执行自动送礼任务（支持离线 dry_run 演练与实机完整状态机）。"""
    cfg = normalize_gift_config(gift_config)

    # ---------- 演练模式（严禁发真输入） ----------
    if ctx.dry_run:
        frame = ctx.grab()
        gift_state = inspect_gift_page(frame.image, ctx.ocr)
        if gift_state is not None:
            usable = [c for c in gift_state.cards if c.usable]
            liked = [c for c in usable if c.liked]
            want = compute_person_need(cfg.each_count, gift_state.person_left, gift_state.bonus_left, gift_state.total_left)
            return (
                f"[演练] 已识别送礼页（对象：{gift_state.target_name or '未知'}，"
                f"个人可收 {gift_state.person_left}/{DAILY_PERSON_LIMIT} (+{gift_state.bonus_left})，"
                f"今日可赠 {gift_state.total_left}，可用礼物 {len(usable)} 种/带爱心 {len(liked)} 种，"
                f"计划赠送 {want} 件；策略：{format_gift_config_summary(cfg)}）"
            )
        comp = inspect_companion_page(frame.image, ctx.ocr)
        if comp.ready:
            return (
                f"[演练] 已识别同谋侧写页（当前角色：{comp.name}，"
                f"默契进度：{comp.progress if comp.has_progress else '满级/无'}），"
                f"计划按策略「{format_gift_config_summary(cfg)}」执行自动送礼"
            )
        page = detect_page(frame.image, ctx.ocr)
        if page.page in ("hud", "menu"):
            return f"[演练] 已确认 {page.page}，计划进入「同谋」按策略「{format_gift_config_summary(cfg)}」执行自动送礼"
        raise RuntimeError(f"当前不在大世界、Esc 菜单、同谋页或送礼页，无法演练送礼（{page.reason}）")

    # ---------- 实机模式 ----------
    ctx.wait_foreground(timeout_s=8.0)
    given: dict[str, int] = {}
    bought_all: dict[str, int] = {}
    total_spent_coins = 0
    budget_exhausted = False
    notes: list[str] = []
    visited_names: set[str] = set()
    served_people = 0
    consecutive_talk_failures = 0
    latest_total_left: int | None = None

    # 规划要遍历的槽位列表：指定目标模式 vs 顺次模式
    target_queue: list[str | None] = list(cfg.target_names) if cfg.target_names else [None] * 24

    for desired in target_queue:
        ctx.check_stop()
        if latest_total_left is not None and latest_total_left <= 0:
            break
        if not cfg.target_names and served_people >= cfg.max_people:
            break
        if desired and any(names_match(desired, sk) for sk in cfg.skip_names):
            notes.append(f"已跳过名单中的「{desired}」")
            continue

        comp = _enter_companion_page(ctx)
        if desired:
            matched = _select_companion_by_name(ctx, comp, desired)
            if matched is None:
                notes.append(f"同谋列表中未找到「{desired}」")
                continue
            comp = matched
        else:
            # 顺次模式：找到第一位尚未处理且不在跳过名单、未满级的同谋
            start_name = comp.name
            picked: CompanionPageState | None = None
            checked_here: set[str] = set()
            for _ in range(24):
                cur_name = comp.name
                skip_it = (
                    cur_name in visited_names
                    or any(names_match(cur_name, sk) for sk in cfg.skip_names)
                )
                if not skip_it and cfg.skip_max_level and _confirm_max_level_without_progress(ctx, comp):
                    visited_names.add(cur_name)
                    notes.append(f"{cur_name}默契已满级跳过")
                    skip_it = True
                if not skip_it:
                    picked = comp
                    break
                checked_here.add(cur_name)
                nxt = _switch_next_companion(ctx, cur_name)
                if nxt is None or nxt.name == start_name or nxt.name in checked_here:
                    break
                comp = nxt
            if picked is None:
                notes.append("同谋列表中已无更多可送礼角色")
                break
            comp = picked

        visited_names.add(comp.name)
        if desired and cfg.skip_max_level and _confirm_max_level_without_progress(ctx, comp):
            notes.append(f"{comp.name}默契已满级跳过")
            continue

        log.info("--- 自动送礼目标：%s ---", comp.name)
        ok_invite, invite_reason = _click_gift_invite_and_teleport(ctx, comp)
        if not ok_invite:
            log.warning("%s", invite_reason)
            notes.append(invite_reason)
            continue

        gift_page, visit_reason = _approach_and_open_gift_page(ctx, comp.name)
        if gift_page is None:
            log.warning("%s", visit_reason)
            notes.append(visit_reason)
            consecutive_talk_failures += 1
            if consecutive_talk_failures >= 2:
                back_to_hud(ctx, max_esc=4)
                raise RuntimeError(f"连续 2 位角色未能进入送礼对话（最近：{visit_reason}），已安全中止")
            continue

        consecutive_talk_failures = 0
        latest_total_left = gift_page.total_left
        if gift_page.total_left <= 0:
            log.info("检测到账号今日全局可赠送次数已用完（0/12），提前结束，无需继续切换其余角色")
            notes.append("账号今日 12 次总送礼额度已用完（提前结束）")
            _exit_gift_page_to_hud(ctx)
            break

        want = compute_person_need(cfg.each_count, gift_page.person_left, gift_page.bonus_left, gift_page.total_left)
        if want <= 0:
            served_people += 1
            notes.append(f"{comp.name}今日已送够")
            _exit_gift_page_to_hud(ctx)
            continue

        will_try_buy = bool(cfg.auto_buy and not budget_exhausted)
        has_normal_fallback = any(c.usable and not c.liked for c in gift_page.cards)
        # 若开启自动补货：第 1 轮先只送背包里已有的喜欢/专属礼物，避免普通礼物占满额度
        sent_first, after_total, detail_note = _select_and_submit_gifts(
            ctx,
            gift_page,
            want,
            cfg,
            allow_normal_override=(False if will_try_buy else cfg.allow_normal_gift),
        )
        latest_total_left = after_total
        person_sent_total = sent_first
        if sent_first > 0:
            given[comp.name] = given.get(comp.name, 0) + sent_first
            log.info("已向「%s」赠送背包礼物 %d 件，今日剩余 %d 次%s", comp.name, sent_first, after_total, detail_note)

        # 若仍差件数且允许去「内幕交换」补货：退回同谋页 → 买喜欢礼 → 回来送完
        remain_want = max(0, min(want - sent_first, latest_total_left))
        if will_try_buy and remain_want > 0:
            log.info("「%s」背包喜欢/专属礼物还差 %d 件，前往内幕交换补货...", comp.name, remain_want)
            _exit_gift_page_to_hud(ctx)
            comp_again = _enter_companion_page(ctx)
            comp_found = _select_companion_by_name(ctx, comp_again, comp.name)
            if comp_found is None:
                raise RuntimeError(f"补货前在同谋列表中未能再次找到「{comp.name}」")
            restock = restock_liked_gifts_from_companion(
                ctx,
                comp.name,
                remain_want,
                cfg,
                already_spent=total_spent_coins,
                is_companion_ready=is_companion_page,
            )
            total_spent_coins += restock.spent_coins
            for gname, gcnt in restock.bought_counts.items():
                bought_all[gname] = bought_all.get(gname, 0) + gcnt
            if restock.note:
                budget_exhausted = True
                notes.append(restock.note)

            # 仅当确实买到了礼物，或背包里原本就有普通可用礼物可凑数时，才回访角色
            if restock.total_bought > 0 or (cfg.allow_normal_gift and has_normal_fallback):
                comp_send = _select_companion_by_name(ctx, _enter_companion_page(ctx), comp.name)
                if comp_send is not None:
                    ok2, reason2 = _click_gift_invite_and_teleport(ctx, comp_send)
                    if ok2:
                        gp2, vreason2 = _approach_and_open_gift_page(ctx, comp.name)
                        if gp2 is not None and gp2.total_left > 0:
                            want2 = min(
                                remain_want,
                                compute_person_need(cfg.each_count, gp2.person_left, gp2.bonus_left, gp2.total_left),
                            )
                            if want2 > 0:
                                sent2, after_total2, detail2 = _select_and_submit_gifts(
                                    ctx,
                                    gp2,
                                    want2,
                                    cfg,
                                    allow_normal_override=cfg.allow_normal_gift,
                                )
                                latest_total_left = after_total2
                                if sent2 > 0:
                                    person_sent_total += sent2
                                    given[comp.name] = given.get(comp.name, 0) + sent2
                                    log.info("补货后已向「%s」赠送 %d 件，今日剩余 %d 次%s", comp.name, sent2, after_total2, detail2)
                            _exit_gift_page_to_hud(ctx)
                        else:
                            budget_exhausted = True  # 买完没能送出去，后面不再花钱买
                            if vreason2:
                                notes.append(f"补货后回访{vreason2}")
                    else:
                        budget_exhausted = True
                        if reason2:
                            notes.append(reason2)
        else:
            _exit_gift_page_to_hud(ctx)

        if person_sent_total > 0:
            served_people += 1
        elif detail_note and not will_try_buy:
            notes.append(f"{comp.name}：{detail_note}")

        if latest_total_left <= 0:
            break

    # 收尾确保回到大世界主界面
    try:
        back_to_hud(ctx, max_esc=4)
    except Exception:  # noqa: BLE001
        pass

    total_sent = sum(given.values())
    parts: list[str] = []
    if given:
        detail = "、".join(f"{name} {cnt} 件" for name, cnt in given.items())
        parts.append(f"已赠送 {detail}（共 {total_sent} 件）")
    else:
        parts.append("本轮未送出礼物")
    if bought_all:
        bought_txt = "、".join(f"{name}×{cnt}" for name, cnt in bought_all.items())
        parts.append(f"已购 {bought_txt}（花 {total_spent_coins} 古董币）")
    if latest_total_left is not None:
        parts.append(f"今日剩余 {latest_total_left} 次")
    if notes:
        parts.append("；".join(notes))
    return "[实机] 自动送礼完成：" + " | ".join(parts)
