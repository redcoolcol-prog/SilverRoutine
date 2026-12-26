"""首次运行防呆检查：进入游戏「设置 → 战斗」，自动检测并开启简化战斗相关 6 项辅助开关。

1920×1080 纯客户区实拍锚点：
- Esc 菜单右上齿轮（设置）：(0.812, 0.301)
- 设置页左上标题 ROI：(0.02, 0.02, 0.16, 0.12) -> 「设置」+「图像 / 战斗」
- 顶部最右侧「战斗」双剑页签中心：(0.637, 0.058)（1920×1080 客户区实拍 (1223, 63)）
- 战斗设置左侧项名 ROI：(0.02, 0.10, 0.34, 0.96)，右侧下拉值 ROI：(0.74, 0.10, 0.97, 0.96)
"""

from __future__ import annotations

import logging

import numpy as np

from svhp.coords import NormBox
from svhp.engine import BotContext, TaskTimeoutError
from svhp.tasks.nav import back_to_hud, click_menu_shortcut, open_menu
from svhp.vision import MatchResult, OcrBox, OcrEngine, find_text

log = logging.getLogger("svhp")

ROI_SETTINGS_TITLE: NormBox = (0.02, 0.02, 0.16, 0.12)
ROI_SETTINGS_LABELS: NormBox = (0.02, 0.10, 0.34, 0.96)
ROI_SETTINGS_VALUES: NormBox = (0.74, 0.10, 0.97, 0.96)

COMBAT_TAB_NORM: tuple[float, float] = (0.637, 0.058)
VALUE_COL_NORM_X: float = 0.849
LIST_SCROLL_NORM: tuple[float, float] = (0.50, 0.55)

# 简化战斗防呆必须确认开启的 6 项（前 5 项在首屏，第 6 项「自动释放切人」滚屏后可见）
SIMPLIFIED_COMBAT_ITEMS: tuple[tuple[str, str], ...] = (
    ("操作模式", "简化模式"),
    ("辅助化解", "开"),
    ("进攻辅助", "开"),
    ("自动释放处决", "开"),
    ("自动释放大招", "开"),
    ("自动释放切人", "开"),
)


def detect_settings_tab(image: np.ndarray, ocr: OcrEngine) -> str | None:
    """只读检测当前是否处于游戏「设置」页，返回当前二级页签名（如 '图像' / '战斗'），非设置页返回 None。"""
    lines = ocr.read(image, roi=ROI_SETTINGS_TITLE)
    if find_text(lines, ["设置"], min_confidence=0.70) is None:
        return None
    for line in lines:
        txt = line.text.strip()
        if line.confidence >= 0.70 and txt and txt != "设置":
            return txt
    return "未知"


def read_visible_setting_rows(image: np.ndarray, ocr: OcrEngine) -> dict[str, tuple[str, tuple[int, int]]]:
    """读取当前可见设置列表行，返回 ``{项名: (当前值文本, 右侧下拉框中心 (x, y))}``。"""
    labels = ocr.read(image, roi=ROI_SETTINGS_LABELS)
    values = [
        v for v in ocr.read(image, roi=ROI_SETTINGS_VALUES)
        if v.confidence >= 0.65 and v.text.strip().upper() not in ("V", "^", "∨", "∧")
    ]
    rows: dict[str, tuple[str, tuple[int, int]]] = {}
    default_rx = int(round(VALUE_COL_NORM_X * 1920))
    for lbl in labels:
        if lbl.confidence < 0.70:
            continue
        name = lbl.text.strip()
        if not name:
            continue
        ly = lbl.center[1]
        best_val: OcrBox | None = None
        best_dy = 42
        for val in values:
            dy = abs(val.center[1] - ly)
            if dy < best_dy:
                best_dy = dy
                best_val = val
        if best_val is not None:
            rows[name] = (best_val.text.strip(), (default_rx, ly))
        else:
            rows[name] = ("", (default_rx, ly))
    return rows


def _find_dropdown_option(
    image: np.ndarray,
    ocr: OcrEngine,
    desired: str,
    anchor_y: int,
) -> MatchResult | None:
    """在展开的下拉菜单区域查找目标选项（自动排除原下拉框自身的标题文本）。"""
    y0 = max(0.08, (anchor_y - 260) / 1080.0)
    y1 = min(0.98, (anchor_y + 280) / 1080.0)
    boxes = ocr.read(image, roi=(0.72, y0, 0.97, y1))
    candidates: list[OcrBox] = []
    for b in boxes:
        if b.confidence < 0.65:
            continue
        txt = b.text.strip()
        if txt == desired or (len(desired) >= 2 and desired in txt):
            # 排除仍停留在原下拉框行内的标题（偏移 >= 26px 视为下拉弹出的真正选项）
            if abs(b.center[1] - anchor_y) >= 26:
                candidates.append(b)
    if not candidates:
        return None
    # 优先选离下拉框最近的下方选项
    candidates.sort(key=lambda b: (0 if b.center[1] > anchor_y else 1, abs(b.center[1] - anchor_y)))
    hit = candidates[0]
    cx, cy = hit.center
    return MatchResult(
        label=desired,
        confidence=hit.confidence,
        center=(cx, cy),
        rect=(cx - 60, cy - 18, cx + 60, cy + 18),
        source="ocr",
    )


def _set_row_value(ctx: BotContext, item_name: str, desired: str, center_xy: tuple[int, int]) -> bool:
    """点击指定设置行右侧下拉框并选择目标值；若成功修改返回 True。"""
    rx, ry = center_xy
    ctx.click_norm(rx / 1920.0, ry / 1080.0, cooldown_s=0.45)
    after = ctx.grab()
    opt = _find_dropdown_option(after.image, ctx.ocr, desired, ry)
    if opt is not None:
        log.info("[简化战斗防呆] 将「%s」设为「%s」...", item_name, desired)
        ctx.click_match(opt, after, cooldown_s=0.45)
        return True

    # 兜底：若下拉框刚展开动画略慢，稍等后再读一次
    ctx.sleep(0.35)
    after2 = ctx.grab()
    opt2 = _find_dropdown_option(after2.image, ctx.ocr, desired, ry)
    if opt2 is not None:
        log.info("[简化战斗防呆] 将「%s」设为「%s」...", item_name, desired)
        ctx.click_match(opt2, after2, cooldown_s=0.45)
        return True

    # 未找到展开选项时点击左侧空白处收起下拉框，避免误影响后续行
    ctx.click_norm(0.35, ry / 1080.0, cooldown_s=0.25)
    log.warning("[简化战斗防呆] 展开「%s」下拉框后未识别到「%s」，已跳过", item_name, desired)
    return False


def _enter_combat_settings(ctx: BotContext) -> None:
    """从大世界或 Esc 菜单进入「设置 → 战斗」页签。"""
    frame = ctx.grab()
    tab = detect_settings_tab(frame.image, ctx.ocr)
    if tab is None:
        open_menu(ctx)
        for attempt in range(2):
            if attempt > 0:
                log.info("[简化战斗防呆] 点击设置齿轮未响应，补点一次...")
            click_menu_shortcut(ctx, "settings")
            try:
                frame, tab = ctx.wait_for(
                    lambda f: detect_settings_tab(f.image, ctx.ocr),
                    timeout_s=4.5,
                    poll_s=0.35,
                    desc="游戏设置页面",
                )
                break
            except TaskTimeoutError:
                if attempt == 1:
                    raise

    if tab == "战斗":
        return

    # 优先直接点击顶栏最右侧「战斗」双剑图标一步到位
    ctx.click_norm(*COMBAT_TAB_NORM, cooldown_s=0.5)
    try:
        _, tab = ctx.wait_for(
            lambda f: t if (t := detect_settings_tab(f.image, ctx.ocr)) == "战斗" else None,
            timeout_s=3.0,
            poll_s=0.35,
            desc="设置 → 战斗页签",
        )
        return
    except TaskTimeoutError:
        log.info("[简化战斗防呆] 直接点击「战斗」图标未切换，改用 Q/E 快捷翻页定位...")

    # 兜底一：尝试按 Q 左翻（若游戏支持循环可一步到位）
    ctx.press("Q", cooldown_s=0.4)
    if detect_settings_tab(ctx.grab().image, ctx.ocr) == "战斗":
        return

    # 兜底二：按 E 逐页向右翻至最右侧「战斗」页签（最多 8 步，兼容页签间距或数量微调）
    for _ in range(8):
        ctx.press("E", cooldown_s=0.35)
        if detect_settings_tab(ctx.grab().image, ctx.ocr) == "战斗":
            return

    raise TaskTimeoutError("等待「设置 → 战斗页签」超时：未能切换到战斗设置页")


def ensure_simplified_combat_settings(ctx: BotContext) -> str:
    """首次运行防呆检查：核验并自动开启游戏内「简化模式」与全部 5 项战斗辅助开关。"""
    if ctx.dry_run:
        return "[演练] 计划进入「设置 → 战斗」核验简化模式及 5 项自动战斗辅助开关"

    log.info("=== 首次运行防呆：正在检查游戏内「简化战斗」设置 ===")
    changed: list[str] = []
    already_ok: list[str] = []
    pending = list(SIMPLIFIED_COMBAT_ITEMS)

    try:
        _enter_combat_settings(ctx)

        for scroll_step in range(3):
            if not pending:
                break
            frame = ctx.grab()
            rows = read_visible_setting_rows(frame.image, ctx.ocr)
            remaining: list[tuple[str, str]] = []
            mode_switched = False

            for item_name, desired in pending:
                if item_name not in rows:
                    remaining.append((item_name, desired))
                    continue
                cur_val, center_xy = rows[item_name]
                if cur_val == desired or (len(desired) >= 2 and desired in cur_val):
                    already_ok.append(item_name)
                    continue
                if _set_row_value(ctx, item_name, desired, center_xy):
                    changed.append(f"{item_name}={desired}")
                    if item_name == "操作模式":
                        # 刚从「经典模式」切到「简化模式」后，下方 5 项辅助开关才展开/激活，立即重读画面
                        mode_switched = True
                        ctx.sleep(0.50)
                        frame = ctx.grab()
                        rows = read_visible_setting_rows(frame.image, ctx.ocr)
                else:
                    remaining.append((item_name, desired))

            pending = remaining
            if not pending or scroll_step >= 2:
                break
            if not mode_switched:
                # 向下滚动以露出「自动释放切人」等下半页开关
                sx, sy = ctx.last_frame.transform.norm_to_screen(*LIST_SCROLL_NORM) if ctx.last_frame else (960, 594)
                ctx.input.scroll(sx, sy, -5)
                ctx.sleep(0.55)
    finally:
        try:
            back_to_hud(ctx, max_esc=4)
        except Exception as exc:  # noqa: BLE001 - 确保异常不遗留设置页
            log.warning("[简化战斗防呆] 返回大世界时出现异常：%s", exc)

    if changed:
        summary = f"已自动开启简化战斗设置（{', '.join(changed)}）；其余 {len(already_ok)} 项已就绪"
    else:
        summary = f"游戏内简化战斗设置已全部就绪（{len(already_ok)}/{len(SIMPLIFIED_COMBAT_ITEMS)} 项）"
    log.info("=== 首次运行防呆完成：%s ===", summary)
    return summary
