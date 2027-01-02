"""希尔伯特旅馆自动化主状态机（支持完整爬塔 1/12→12/12 与第 1 关退本速刷）。

安全红线：
- 全程支持 F8 全局急停，异常退出必释放所有按住的键盘按键；
- 离线回放与单元测试严禁发送真实键鼠输入（统一 DryRunInput）；
- 硬拦截任何补充精力/购买精力/晶体/充值风险弹窗，物理隔离右上角 + 号；
- 「住宿激励」消耗精力宝箱默认跳过不领，仅在用户主动启用且自然精力充足时才领取；
- 大厅红点领奖仅处理「每周报酬」与「积分兑换」，绝不替玩家点击「会员特权」。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from svhp.capture import BlackFrameError, CaptureError, CapturedFrame, fast_capture_mode
from svhp.config import DATA_DIR, is_high_performance_mode
from svhp.engine import BotContext, StopRequested, TaskTimeoutError
from svhp.tasks.combat_setup import ensure_simplified_combat_settings
from svhp.tasks.nav import (
    back_to_hud,
    click_menu_entry,
    detect_page,
    ensure_menu_page1,
    inspect_benign_popup,
    open_menu,
)
from svhp.vision import find_text, normalize_text

from .combat import CombatActions, create_rotation
from .config import HilbertConfig, load_hilbert_config
from .door_nav import (
    DoorNavigator,
    PreInteractNavigator,
    frame_scene_thumb,
    move_watching_interact,
    scene_motion_diff,
    select_and_press_interact,
    supply_target,
    turn_camera_px,
)
from .door_tracking import LabelLock
from .profiles import (
    CharacterBuildProfile,
    DamageFormulaState,
    ShopItemEvaluation,
    evaluate_shop_item,
    marginal_dps_gain,
    resolve_build_profile,
    score_text_for_profile,
)
from .replay import HilbertReplayRecorder
from .shop_catalog import shop_effect
from .vision import (
    DEFAULT_LAYOUT,
    DoorMarker,
    HilbertLayout,
    ShopSlotItem,
    choose_best_card_index,
    choose_best_recommend_row,
    choose_best_unlocked_difficulty,
    detect_card_rarities,
    detect_hilbert_page,
    detect_lobby_reward_red_dots,
    find_blue_checkout_portal,
    find_claimable_points_slots,
    find_claimable_weekly_slots,
    find_event_choices,
    find_interact_prompt,
    find_interact_prompt_options,
    find_supply_merchant,
    find_quick_interact_options,
    find_world_beacon,
    has_refill_risk,
    is_hilbert_combat,
    is_hilbert_simplified,
    is_still_door_select,
    is_still_pre_interact,
    parse_incentive_stamina,
    parse_points_level,
    parse_room_progress,
    parse_run_currency,
    parse_shop_item_detail,
    parse_shop_items,
    read_card_offer_texts,
)

log = logging.getLogger("svhp")

# 旅馆内奖励领取（三选一选卡 / 催化剂重塑 / 奖励获得弹窗 / 住宿激励领取）后静候 1.5s 待动画与门牌就绪
_POST_REWARD_WAIT_S = 1.5
# 静默等待加载/过场心跳日志最小间隔（秒），避免长时间无日志让人误以为卡死，同时绝不刷屏
_HEARTBEAT_INTERVAL_S = 4.0
# 瞬时抓帧抖动（非黑屏 CaptureError）允许连续复检上限与间隔
_CAPTURE_RETRY_MAX = 3
_CAPTURE_RETRY_SLEEP_S = 0.5
# 选卡确认按钮被动画吞击时的最大补点次数
_CARD_CONFIRM_RETRY_MAX = 2
# 12/12 终局退房门背面卡住防护：蓝门盲吸连顶上限、分级绕门轮次、终局兜底脱离卡死超时与次数上限
_CHECKOUT_BLUE_STALL_LIMIT = 3
_CHECKOUT_MAX_BYPASS_ROUNDS = 3
_CHECKOUT_UNSTUCK_TIMEOUT_S = 45.0
_CHECKOUT_MAX_UNSTUCK = 2
# 补给商店单格商品最多尝试购买次数
_SHOP_SLOT_MAX_ATTEMPTS = 2
# 补给房需要留出环视、分段接近柜台和回退复核的机会。
_SHOP_NPC_MAX_ATTEMPTS = 12
# 随机事件同一选项连续无进展切换门槛与单次事件最大推进步数
_EVENT_SAME_CHOICE_MAX = 3
_EVENT_MAX_STEPS = 18
# navigate 模式从任意非旅馆子页面退回大世界的最大安全 ESC 次数
_SUBPAGE_ESCAPE_MAX = 4


def _stage_with_room(action: str, room_key: tuple[int, int] | None) -> str:
    """将当前操作标签与房间进度拼装为清晰阶段描述。"""
    if room_key is not None:
        return f"房间 {room_key[0]}/{room_key[1]} {action}"
    return action


def _format_failure_attribution(
    reason: str,
    stage: str,
    room_key: tuple[int, int] | None,
) -> str:
    """生成带具体卡住阶段、房间进度与简明排查提示的精准失败归因文案。"""
    room_txt = f"{room_key[0]}/{room_key[1]}" if room_key is not None else "未进入局内"
    if "战斗" in stage:
        tip = "请确认游戏内已开启简化战斗模式，且未出现网络断连或窗口遮挡"
    elif any(k in stage for k in ("选门", "沙漏", "事件")):
        tip = "请检查画面比例是否为 16:9，且房间交互目标/门牌未被遮挡"
    elif "商店" in stage:
        tip = "请核对补给商店界面识别与局内货币余额，必要时查看脱敏快照"
    elif any(k in stage for k in ("大厅", "层级", "导航", "红点", "阵容")):
        tip = "请确认窗口无风险弹窗遮挡，且处于大世界主界面或希尔伯特旅馆界面"
    else:
        tip = "请确认游戏为 16:9 简体中文无遮挡，并查看最近脱敏快照排查"
    return f"{reason}（卡住阶段：{stage}，房间进度：{room_txt}；排查提示：{tip}）"


def _ensure_simplified_combat_once(ctx: BotContext, cfg: HilbertConfig) -> None:
    """大世界/菜单冷启动前做一次简化战斗防呆核验（异常仅记录告警并安全回 HUD，绝不阻塞进本）。"""
    if not cfg.ensure_simplified_combat or ctx.dry_run:
        return
    try:
        ensure_simplified_combat_settings(ctx)
    except StopRequested:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("希尔伯特旅馆：冷启动核验简化战斗设置未完成（%s），安全回主界面后继续进本", exc)
        try:
            back_to_hud(ctx, max_esc=4)
        except StopRequested:
            raise
        except Exception as back_exc:  # noqa: BLE001
            log.debug("希尔伯特旅馆：核验简化战斗后回主界面兜底异常（已忽略）：%s", back_exc)


@dataclass
class HilbertStats:
    """希尔伯特旅馆单次运行战报统计。"""

    rounds_done: int = 0
    rooms_cleared: int = 0
    cards_picked: int = 0
    catalysts_recast: int = 0
    events_done: int = 0
    shop_buys: int = 0
    incentives_claimed: int = 0
    rewards_claimed: int = 0
    stop_reason: str = ""


def _click_ref(
    ctx: BotContext,
    x: int,
    y: int,
    *,
    cooldown_s: float = 0.35,
    hold_s: float = 0.06,
) -> tuple[int, int]:
    """按 1920×1080 纯客户区像素坐标点击并映射回真实屏幕。"""
    frame = ctx.last_frame or ctx.grab()
    sx, sy = frame.transform.ref_to_screen(int(x), int(y))
    ctx._guard_live_input()
    mode = "演练" if ctx.dry_run else "实机"
    log.info("[%s] 旅馆点击 ref=(%d, %d) -> screen=(%d, %d)", mode, x, y, sx, sy)
    ctx.input.click(sx, sy, button="left", hold_s=hold_s)
    if cooldown_s > 0 and not ctx.dry_run:
        ctx.sleep(cooldown_s)
    return sx, sy


_INCENTIVE_PROMPTS: tuple[str, ...] = ("住宿激励", "领取奖励", "开启宝箱", "领取")


def _approach_incentive_chest(
    ctx: BotContext, frame, nav: DoorNavigator, center: tuple[int, int], layout: HilbertLayout,
    *, prepress: bool = True,
) -> bool:
    """宝箱与退房门同时可见时，先确认奖励提示，避免误退房。"""
    hit = nav.approach_interaction(
        ctx, frame, center, _INCENTIVE_PROMPTS, layout, press_on_hit=True, prepress=prepress,
    )
    return hit in _INCENTIVE_PROMPTS


def _after_shop_approach(
    ctx: BotContext, layout: HilbertLayout, target: str = "购买",
) -> CapturedFrame | None:
    """购买与回血都先按后查。新画面仍在选门且同一项仍高亮时，快速补按一次。"""
    if ctx.dry_run:
        return None
    try:
        prev = ctx.last_frame
        # 等按键反馈时方向键已在接近动作的 finally 中释放。
        ctx.sleep(0.055)
        frame = ctx.grab()
        if prev is not None and frame.source == "wgc" and frame.timestamp == prev.timestamp:
            # 抓到按键前的旧帧时先短等一帧，减少回到整页识别的次数。
            ctx.sleep(0.035)
            frame = ctx.grab()
            if frame.timestamp == prev.timestamp:
                return None
        opts = find_quick_interact_options(frame.image, ctx.ocr, layout=layout)
        if not opts and target == "购买":
            # 开店动画先隐藏交互栏，选门任务还会残留几帧。此时不要后退或重按。
            ctx.sleep(0.15)
            return ctx.grab()
        if not any(o.label == target and o.selected for o in opts):
            return frame
        if not is_still_door_select(frame.image, ctx.ocr, layout=layout):
            return frame
        log.info("希尔伯特旅馆：「%s」提示仍在，补按一次 F", target)
        ctx.press("F", hold_s=0.05, cooldown_s=0.15)
        return ctx.grab()
    except (BlackFrameError, CaptureError):
        return None


def _approach_merchant(
    ctx: BotContext, nav: DoorNavigator, frame: CapturedFrame, layout: HilbertLayout, *,
    attempt: int, heal: bool, prepress: bool,
) -> str | None:
    """房内有商人浮标才边走边连按。搜索和盲退时只响应实际出现的交互项。"""
    targets = ("购买", "恢复生命值") if heal else ("购买",)
    tracked = nav.merchant_lock.locate(frame.image) if nav.merchant_lock is not None else None
    if tracked is not None:
        center = tracked.center
    else:
        nav.merchant_lock = None
        merchant = find_supply_merchant(frame.image, ctx.ocr, layout=layout, heal_fallback=heal)
        center = merchant.center if merchant else None
        if merchant is not None and "补给商店" in merchant.label:
            marker = DoorMarker("补给商店", merchant.label, merchant.center, merchant.confidence)
            nav.merchant_lock = LabelLock.acquire(frame.image, marker)
        elif merchant is not None and "恢复生命值" not in merchant.label:
            prepress = False
    if center is not None:
        return nav.approach_interaction(
            ctx, frame, center, targets, layout, press_on_hit=True, prepress=prepress,
        )
    if attempt in (4, 8):
        return move_watching_interact(
            ctx, ("S",), 0.38, targets, layout, poll_s=0.025, press_on_hit=True,
        )
    log.info("希尔伯特旅馆：搜寻「购买」（%d/%d）", attempt, _SHOP_NPC_MAX_ATTEMPTS)
    turn_camera_px(ctx, -1600 if attempt <= 2 else 2050, cooldown_s=0.06 if not ctx.dry_run else 0.0)
    return None


def _sidestep_around_obstacle(ctx: BotContext, direction: str = "A") -> None:
    """遇到 NPC 或家具挡路时侧移绕行（始终保证异常释放按键）。"""
    key = "A" if direction.upper() == "A" else "D"
    log.info("希尔伯特旅馆：执行向 %s 侧移绕障...", key)
    ctx.hold_key(key, 0.55, cooldown_s=0.08 if not ctx.dry_run else 0.0)
    ctx.hold_key("W", 0.45, cooldown_s=0.08 if not ctx.dry_run else 0.0)


def _click_hilbert_todo_card(ctx: BotContext, frame, layout: HilbertLayout) -> None:
    """点击待办事项左侧「希尔伯特旅馆」卡片本体触发传送（严防误点左上每周积分或左下积分兑换）。"""
    title_hit = find_text(ctx.read_ocr(frame, roi=layout.roi_todo_card_title), ["希尔伯特旅馆"], min_confidence=0.68)
    if title_hit is not None:
        log.info("希尔伯特旅馆：点击大卡片「%s」本体传送至旅馆门口", title_hit.label)
        ctx.click_match(title_hit, frame, cooldown_s=0.8 if not ctx.dry_run else 0.0)
        return
    # 兜底点击大卡片正中大门区域，避开左上「每周积分」与左下「积分兑换」子入口
    log.info("希尔伯特旅馆：点击大卡片正中大门区域 ref=%s 传送至旅馆门口", layout.todo_card_enter_pos)
    _click_ref(ctx, layout.todo_card_enter_pos[0], layout.todo_card_enter_pos[1], cooldown_s=0.8)


def _navigate_from_world(
    ctx: BotContext,
    layout: HilbertLayout,
    timeout_s: float,
    *,
    skip_initial_check: bool = False,
) -> None:
    """从大世界经 Esc → 待办事项 → 希尔伯特旅馆大卡本体直达传送至门口并按 F 进大厅。"""
    log.info("希尔伯特旅馆：开始大世界自动导航进本")
    if not skip_initial_check:
        frame = ctx.grab()
        st = detect_hilbert_page(frame.image, ctx.ocr, layout=layout)
        if st.page == "world_door":
            ctx.press("F", cooldown_s=0.8 if not ctx.dry_run else 0.0)
            return
        if st.page != "unknown":
            return

    open_menu(ctx)
    if ctx.dry_run:
        ctx.press("F", cooldown_s=0.0)
        return

    ensure_menu_page1(ctx)
    click_menu_entry(ctx, "待办事项")

    # 等待待办事项顶栏出现「希尔伯特旅馆」页签并点击
    tab_frame, tab_hit = ctx.wait_for(
        lambda f: find_text(ctx.read_ocr(f, roi=layout.roi_todo_tabs), ["希尔伯特旅馆"], min_confidence=0.68),
        timeout_s=timeout_s,
        poll_s=0.35,
        max_poll_s=0.7,
        desc="待办事项「希尔伯特旅馆」页签",
    )
    ctx.click_match(tab_hit, tab_frame, cooldown_s=0.55)

    # 等待左侧「希尔伯特旅馆」卡片加载完成，仅点击卡片主标题/大门本体（绝不点击左上「每周积分」或左下「积分兑换」！）
    card_frame, _ = ctx.wait_for(
        lambda f: (
            find_text(ctx.read_ocr(f, roi=layout.roi_todo_card_title), ["希尔伯特旅馆"], min_confidence=0.68)
            or find_text(ctx.read_ocr(f, roi=layout.roi_todo_card), ["希尔伯特旅馆", "每周积分", "积分兑换"], min_confidence=0.68)
        ),
        timeout_s=timeout_s,
        poll_s=0.35,
        desc="待办事项「希尔伯特旅馆」入口大卡片",
    )
    _click_hilbert_todo_card(ctx, card_frame, layout)

    # 等待传送落地出现 [F] 希尔伯特旅馆（或直接切入大厅/每周报酬/教程/层级页），使用轻量 5-ROI 剪枝检测提速
    def _probe_world_landing(f) -> str | None:
        if find_interact_prompt(f.image, ctx.ocr, layout=layout) == "希尔伯特旅馆":
            return "world_door"
        if find_text(ctx.read_ocr(f, roi=layout.roi_lobby_tiers), ["辉煌岁月层级", "窃语与秘辛层级", "摩登时代层级"], min_confidence=0.70) is not None:
            return "lobby"
        if find_text(ctx.read_ocr(f, roi=layout.roi_weekly_title), ["每周报酬"], min_confidence=0.72) is not None:
            return "weekly_rewards"
        if find_text(ctx.read_ocr(f, roi=layout.roi_tutorial_confirm), ["确定"], min_confidence=0.75) is not None:
            if find_text(ctx.read_ocr(f, roi=layout.roi_tutorial_title), ["希尔伯特旅馆", "住宿激励", "会员特权", "说明"], min_confidence=0.65) is not None:
                return "tutorial"
        if find_text(ctx.read_ocr(f, roi=layout.roi_tier_bottom_action), ["配置阵容", "登记入住"], min_confidence=0.72) is not None:
            return "tier_select"
        return None

    _, landed = ctx.wait_for(
        _probe_world_landing,
        timeout_s=max(30.0, float(timeout_s)),
        poll_s=0.45,
        max_poll_s=0.9,
        desc="传送落地至希尔伯特旅馆门口",
    )
    if landed == "world_door":
        log.info("希尔伯特旅馆：已直达门口，按 F 进入旅馆")
        ctx.press("F", cooldown_s=0.8)


def _handle_tutorial(ctx: BotContext, frame, layout: HilbertLayout) -> None:
    """通用教程弹窗关闭：优先点底部居中「确定」，未出现时尝试翻页后再确认。"""
    btn = find_text(ctx.read_ocr(frame, roi=layout.roi_tutorial_confirm), ["确定"], min_confidence=0.72)
    if btn is not None:
        log.info("希尔伯特旅馆：检测到通用教程/引导弹窗，点击「确定」关闭")
        ctx.click_match(btn, frame, cooldown_s=0.55 if not ctx.dry_run else 0.0)
        return
    # 兜底：多页教程未翻到尾页时点击右侧翻页箭头
    log.info("希尔伯特旅馆：教程弹窗尚未显示「确定」，点击右侧翻页箭头")
    _click_ref(ctx, layout.tutorial_next_page_pos[0], layout.tutorial_next_page_pos[1], cooldown_s=0.45)


def _handle_tier_select(
    ctx: BotContext,
    frame,
    cfg: HilbertConfig,
    layout: HilbertLayout,
    *,
    exiting_to_lobby: bool,
) -> str:
    """处理层级难度页：支持返回大厅领奖、固定/自动难度选择，以及登记入住/配置阵容分流。"""
    if exiting_to_lobby:
        # 实机验证：层级页按 Esc 无反应，必须点击右上角返回箭头回大厅！
        log.info("希尔伯特旅馆：点击右上角返回箭头返回主大厅检查奖励红点")
        _click_ref(ctx, layout.top_right_back_pos[0], layout.top_right_back_pos[1], cooldown_s=0.65)
        return "back_to_lobby"

    resume_lines = ctx.read_ocr(frame, roi=layout.roi_tier_bottom_action)
    resume_btn = find_text(resume_lines, ["续订客房"], min_confidence=0.72)
    if resume_btn is not None:
        log.info("希尔伯特旅馆：检测到未结算进度，点击「续订客房」恢复局内")
        ctx.click_match(resume_btn, frame, cooldown_s=0.8 if not ctx.dry_run else 0.0)
        return "checkin"

    # 根据目标难度自动选最高已解锁（difficulty==0）或自动向下降级至最高已解锁难度
    target_diff = int(cfg.difficulty)
    chosen_diff = choose_best_unlocked_difficulty(frame.image, target_diff, layout=layout)
    if target_diff == 0:
        if chosen_diff is not None:
            dx, dy = layout.tier_diff_centers[chosen_diff - 1]
            log.info("希尔伯特旅馆：自动选择最高已解锁难度 %d（ref=(%d, %d)）", chosen_diff, dx, dy)
            _click_ref(ctx, dx, dy, cooldown_s=0.45)
            if not ctx.dry_run:
                frame = ctx.grab()
        else:
            log.info("希尔伯特旅馆：未能识别已解锁难度槽位，保持当前难度继续")
    elif 1 <= target_diff <= 5:
        if chosen_diff is None:
            log.warning("希尔伯特旅馆：目标难度 %d 未解锁且未检出其他已解锁难度，沿用当前难度", target_diff)
        else:
            dx, dy = layout.tier_diff_centers[chosen_diff - 1]
            if chosen_diff < target_diff:
                log.warning(
                    "希尔伯特旅馆：目标难度 %d 未解锁，已自动降级为难度 %d（ref=(%d, %d)）",
                    target_diff,
                    chosen_diff,
                    dx,
                    dy,
                )
            else:
                log.info("希尔伯特旅馆：选择难度 %d（ref=(%d, %d)）", chosen_diff, dx, dy)
            _click_ref(ctx, dx, dy, cooldown_s=0.45)
            if not ctx.dry_run:
                frame = ctx.grab()

    action_lines = ctx.read_ocr(frame, roi=layout.roi_tier_bottom_action)
    checkin = find_text(action_lines, ["登记入住"], min_confidence=0.72)
    if checkin is not None:
        log.info("希尔伯特旅馆：该难度已有记住阵容，点击「登记入住」进入局内")
        ctx.click_match(checkin, frame, cooldown_s=0.8 if not ctx.dry_run else 0.0)
        return "checkin"

    setup_btn = find_text(action_lines, ["配置阵容"], min_confidence=0.72)
    if setup_btn is not None:
        log.info("希尔伯特旅馆：当前难度尚未配置阵容，点击「配置阵容」")
        ctx.click_match(setup_btn, frame, cooldown_s=0.6 if not ctx.dry_run else 0.0)
        return "setup_team"
    return "wait"


def _handle_team_select(
    ctx: BotContext,
    frame,
    layout: HilbertLayout,
    *,
    applied_recommend: bool,
) -> str:
    """处理配置阵容页：未应用推荐搭档时先点「推荐搭档」，应用后点「登记入住」。"""
    if applied_recommend:
        checkin = find_text(ctx.read_ocr(frame, roi=layout.roi_team_checkin_btn), ["登记入住"], min_confidence=0.70)
        if checkin is not None:
            log.info("希尔伯特旅馆：推荐搭档已应用，点击「登记入住」进入局内")
            ctx.click_match(checkin, frame, cooldown_s=0.8 if not ctx.dry_run else 0.0)
            return "checkin"

    rec_btn = find_text(ctx.read_ocr(frame, roi=layout.roi_team_recommend_btn), ["推荐搭档"], min_confidence=0.70)
    if rec_btn is not None:
        log.info("希尔伯特旅馆：点击「推荐搭档」自动配队")
        ctx.click_match(rec_btn, frame, cooldown_s=0.55 if not ctx.dry_run else 0.0)
        return "open_recommend"

    checkin = find_text(ctx.read_ocr(frame, roi=layout.roi_team_checkin_btn), ["登记入住"], min_confidence=0.70)
    if checkin is not None:
        ctx.click_match(checkin, frame, cooldown_s=0.8 if not ctx.dry_run else 0.0)
        return "checkin"
    return "wait"


def _handle_recommend_popup(ctx: BotContext, frame, layout: HilbertLayout) -> None:
    """在「推荐搭档」弹窗中选出已拥有协战角色最多的方案并点击「应用」。"""
    row_idx = choose_best_recommend_row(frame.image, layout=layout)
    ry = layout.rec_row_ys[row_idx]
    log.info("希尔伯特旅馆：推荐搭档选中第 %d 套方案（拥有角色最多），点击「应用」", row_idx + 1)
    _click_ref(ctx, layout.rec_apply_x, ry, cooldown_s=0.6)


def _wait_post_reward_exit(
    ctx: BotContext,
    layout: HilbertLayout,
    *,
    expected_title: str,
    max_wait_s: float = _POST_REWARD_WAIT_S,
) -> None:
    """等待当前选卡或重塑页面退出。只观察标题，补选交由主循环在核对牌面后执行。"""
    if ctx.dry_run:
        return
    if not is_high_performance_mode():
        ctx.sleep(max_wait_s)
        return
    t0 = ctx._clock()
    deadline = t0 + max(0.35, float(max_wait_s))
    ctx.sleep(0.22)
    while ctx._clock() < deadline:
        ctx.check_stop()
        try:
            f = ctx.grab()
        except (BlackFrameError, CaptureError):
            ctx.sleep(0.12)
            continue
        tl = ctx.ocr.read(f.image, roi=layout.roi_top_left_title, use_cache=False)
        if find_text(tl, expected_title, min_confidence=0.68) is None:
            ctx.sleep(0.12)
            return
        ctx.sleep(0.15)


def _wait_for_card_offer(
    ctx: BotContext, frame: CapturedFrame, layout: HilbertLayout, card_kind: str
) -> CapturedFrame | None:
    """等待翻牌完成。若动画已经切到另一轮奖励或房间，交回主循环重新识别。"""
    previous = detect_card_rarities(frame.image, layout=layout)
    for attempt, delay in enumerate((0.45, 0.20, 0.25, 0.30)):
        ctx.sleep(delay)
        try:
            frame = ctx.grab()
        except CaptureError:
            continue
        title = ctx.ocr.read(frame.image, roi=layout.roi_top_left_title, use_cache=False)
        if find_text(title, card_kind, min_confidence=0.68) is None:
            return None
        current = detect_card_rarities(frame.image, layout=layout)
        if current == previous and ("未知" not in current or attempt == 3):
            confirm = ctx.ocr.read(frame.image, roi=layout.roi_card_confirm, use_cache=False)
            if find_text(confirm, "确认", min_confidence=0.65) is not None:
                if "未知" in current and not all(read_card_offer_texts(frame.image, ctx.ocr, layout=layout)):
                    return None
                return frame
        previous = current
    return None


def _handle_card_select(
    ctx: BotContext,
    frame,
    cfg: HilbertConfig,
    layout: HilbertLayout,
    stats: HilbertStats,
    *,
    card_kind: str,
    offer_texts: list[str] | None = None,
    build_profile: CharacterBuildProfile | None = None,
    room_progress: tuple[int, int] | None = None,
    stat_state: DamageFormulaState | None = None,
    telemetry_sink: list[dict] | None = None,
) -> int:
    """处理三选一页面（催化剂 / 礼宾卡 / 纪念品）：视觉+构筑公式融合选卡并确认。"""
    high_perf = is_high_performance_mode()
    profile = build_profile or resolve_build_profile(cfg.build_profile, combat_preset=cfg.combat_preset)
    if offer_texts is None:
        offer_texts = read_card_offer_texts(frame.image, ctx.ocr, layout=layout)
    idx = choose_best_card_index(
        frame.image,
        card_kind,
        strategy=cfg.card_strategy,
        offer_texts=offer_texts,
        layout=layout,
        build_profile=profile,
        room_progress=room_progress,
        stat_state=stat_state,
    )
    rarities = detect_card_rarities(frame.image, layout=layout)
    rar_str = "/".join(rarities) if rarities else "未知"
    picked_rar = rarities[idx] if idx < len(rarities) else "未知"
    picked_text = offer_texts[idx] if idx < len(offer_texts) else ""
    if telemetry_sink is not None:
        offered = []
        for i, txt in enumerate(offer_texts):
            p_score, reasons = score_text_for_profile(
                txt,
                profile,
                card_strategy=cfg.card_strategy,
                room_progress=room_progress,
                stat_state=stat_state,
            )
            offered.append({
                "slot": i + 1,
                "rarity": rarities[i] if i < len(rarities) else "未知",
                "text": txt,
                "score": round(p_score, 2),
                "dps_gain_pct": round(marginal_dps_gain(stat_state, txt) * 100.0, 2),
                "reasons": reasons[:4],
            })
        if stat_state is not None and picked_text:
            stat_state.apply_text(picked_text)
        telemetry_sink.append({
            "kind": "card_select",
            "room": list(room_progress) if room_progress else None,
            "card_kind": card_kind,
            "profile": profile.id,
            "offered": offered,
            "chosen_slot": idx + 1,
            "chosen_rarity": picked_rar,
            "chosen_text": picked_text,
            "state_after": stat_state.to_dict() if stat_state is not None else None,
        })
    elif stat_state is not None and picked_text:
        stat_state.apply_text(picked_text)
    cx = layout.card_centers_x[idx]
    if high_perf:
        log.info(
            "希尔伯特旅馆：%s 品质=[%s] -> 选中第 %d 张（%s，策略=%s），极速确认并自适应退页",
            card_kind,
            rar_str,
            idx + 1,
            picked_rar,
            cfg.card_strategy,
        )
        _click_ref(ctx, cx, layout.card_click_y, cooldown_s=0.20)
        confirm = find_text(ctx.read_ocr(frame, roi=layout.roi_card_confirm), ["确认"], min_confidence=0.68)
        if confirm is not None:
            ctx.click_match(confirm, frame, cooldown_s=0.15 if not ctx.dry_run else 0.0)
        else:
            _click_ref(ctx, 1717, 988, cooldown_s=0.15)
        _wait_post_reward_exit(
            ctx,
            layout,
            expected_title=card_kind,
            max_wait_s=_POST_REWARD_WAIT_S,
        )
    else:
        log.info(
            "希尔伯特旅馆：%s 品质=[%s] -> 选中第 %d 张（%s，策略=%s），点击确认并等待 %.1fs",
            card_kind,
            rar_str,
            idx + 1,
            picked_rar,
            cfg.card_strategy,
            _POST_REWARD_WAIT_S,
        )
        _click_ref(ctx, cx, layout.card_click_y, cooldown_s=0.28)
        confirm = find_text(ctx.read_ocr(frame, roi=layout.roi_card_confirm), ["确认"], min_confidence=0.68)
        if confirm is not None:
            ctx.click_match(confirm, frame, cooldown_s=_POST_REWARD_WAIT_S if not ctx.dry_run else 0.0)
        else:
            _click_ref(ctx, 1717, 988, cooldown_s=_POST_REWARD_WAIT_S)
    stats.cards_picked += 1
    return idx


def _retry_card_confirm(
    ctx: BotContext,
    frame,
    layout: HilbertLayout,
    *,
    card_kind: str,
    attempt: int,
    card_idx: int = 0,
) -> None:
    """牌面未变时补选一次。一次只确认一次，防止多余的 F 落在下一组牌上。"""
    safe_idx = max(0, min(len(layout.card_centers_x) - 1, int(card_idx)))
    cx = layout.card_centers_x[safe_idx]
    high_perf = is_high_performance_mode()
    log.warning(
        "希尔伯特旅馆：%s 仍停留在选卡页，补选第 %d 张卡顶部安全区并重按确认（补试 %d/%d）",
        card_kind,
        safe_idx + 1,
        attempt,
        _CARD_CONFIRM_RETRY_MAX,
    )
    _click_ref(ctx, cx, layout.card_click_y, cooldown_s=0.14 if high_perf else 0.22)
    confirm = find_text(ctx.read_ocr(frame, roi=layout.roi_card_confirm), ["确认"], min_confidence=0.68)
    cooldown = 0.15 if high_perf else _POST_REWARD_WAIT_S
    if confirm is not None:
        ctx.click_match(confirm, frame, cooldown_s=cooldown if not ctx.dry_run else 0.0)
    else:
        _click_ref(ctx, 1717, 988, cooldown_s=cooldown)
    if high_perf:
        _wait_post_reward_exit(
            ctx,
            layout,
            expected_title=card_kind,
            max_wait_s=_POST_REWARD_WAIT_S,
        )


def _handle_catalyst_recast(
    ctx: BotContext,
    frame,
    layout: HilbertLayout,
    stats: HilbertStats,
) -> None:
    """重塑退场时标题会多留几秒。只有确认按钮仍在才接受输入、统计重塑。"""
    confirm = find_text(ctx.read_ocr(frame, roi=layout.roi_card_confirm), "确认", min_confidence=0.68)
    if confirm is None:
        if not ctx.dry_run:
            ctx.sleep(0.12)
        return
    high_perf = is_high_performance_mode()
    log.info("希尔伯特旅馆：确认催化剂重塑，等待动画完成")
    _click_ref(ctx, *layout.recast_card_pos, cooldown_s=0.12 if high_perf else 0.22)
    cooldown = 0.08 if high_perf else _POST_REWARD_WAIT_S
    ctx.click_match(confirm, frame, cooldown_s=cooldown if not ctx.dry_run else 0.0)
    stats.catalysts_recast += 1
    if high_perf:
        _wait_post_reward_exit(
            ctx,
            layout,
            expected_title="催化剂重塑",
            max_wait_s=2.8,
        )


_HILBERT_COMBAT_EXIT_PAGES = frozenset({
    "refill_blocked",
    "card_select",
    "catalyst_recast",
    "obtained",
    "tutorial",
    "room_door_select",
    "room_checkout",
    "result_summary",
    "combat_failed",
    "pause_menu",
})


def _run_hilbert_combat(
    ctx: BotContext,
    cfg: HilbertConfig,
    layout: HilbertLayout,
    *,
    max_combat_s: float = 450.0,
    q_grace_s: float = 5.0,
    selected_cards: tuple[str, ...] = (),
    room_key: tuple[int, int] | None = None,
    recorder: HilbertReplayRecorder | None = None,
) -> str:
    """旅馆专属战斗循环（1 主控站场 + 协战位仅放技能/大招，绝不切人站场）。

    低延迟优化：
    - 战斗热路径优先响应子弹时间（黄光化解 / 红光闪避），离战 HUD 复查按 0.55s 节流且仅扫极小战斗目标 ROI；
    - 仅在首次进房或战斗 HUD 消失时才调用完整 detect_hilbert_page，彻底消除每轮 6~8 个大 ROI OCR 带来的 1~2.5s 卡顿；
    - 主控连招交由 combat 包内的角色策略执行。
    """
    deadline = ctx._clock() + max(20.0, float(max_combat_s))
    last_helper_t = ctx._clock()
    helper_idx = 0
    non_combat_streak = 0
    non_combat_since: float | None = None
    capture_err_streak = 0
    locked_once = False
    confirmed_in_combat = False
    last_combat_check_t: float = -1e9
    cached_simplified: bool | None = None
    helper_keys = ("2", "3", "4")
    preset = cfg.combat_preset
    rotation = create_rotation(preset, selected_cards)
    trace = recorder.begin_combat(room_key=room_key, preset=preset, now=ctx._clock()) if recorder is not None else None
    combat = CombatActions(ctx, cfg.auto_defend, trace)
    exit_page = "timeout"
    last_img = None

    log.info("希尔伯特旅馆：进入自动战斗（1主控 + 协战大招触发，预设=%s，随时可按 F8 急停）", preset)

    try:
        with fast_capture_mode(ctx.source, 0.016):
            while ctx._clock() < deadline:
                ctx.check_stop()
                try:
                    frame = ctx.grab()
                except BlackFrameError:
                    capture_err_streak = 0
                    ctx.sleep(0.4 if not ctx.dry_run else 0.0)
                    continue
                except CaptureError as exc:
                    capture_err_streak += 1
                    if capture_err_streak > _CAPTURE_RETRY_MAX:
                        exit_page = "capture_error"
                        log.error("希尔伯特旅馆：战斗中连续 %d 次抓帧失败，中止运行：%s", capture_err_streak, exc)
                        raise
                    log.warning(
                        "希尔伯特旅馆：战斗中抓帧瞬时抖动（第 %d/%d 次）：%s，%.1fs 后重新抓帧复核",
                        capture_err_streak,
                        _CAPTURE_RETRY_MAX,
                        exc,
                        _CAPTURE_RETRY_SLEEP_S,
                    )
                    ctx.sleep(_CAPTURE_RETRY_SLEEP_S if not ctx.dry_run else 0.0)
                    continue
                capture_err_streak = 0
                last_img = frame.image

                now = ctx._clock()
                if recorder is not None and trace is not None:
                    recorder.maybe_sample_combat_frame(trace, frame.image, now)

                # 1) 已知处于战斗态时，首帧最高优先级秒检子弹时间（黄光化解 / 红光闪避）
                if confirmed_in_combat and combat.defend(frame):
                    last_combat_check_t = -1e9
                    continue

                # 2) 战斗态低开销保活（每 0.55s 仅扫极小战斗 HUD ROI）；仅在首次进房或战斗 HUD 消失时才做全页结算/弹窗扫描
                if not confirmed_in_combat or (now - last_combat_check_t) >= 0.55:
                    last_combat_check_t = now
                    if confirmed_in_combat and is_hilbert_combat(frame.image, ctx.ocr, layout=layout):
                        in_combat = True
                    else:
                        st = detect_hilbert_page(frame.image, ctx.ocr, layout=layout, fast_in_run=True)
                        if st.page in _HILBERT_COMBAT_EXIT_PAGES:
                            exit_page = st.page
                            log.info("希尔伯特旅馆：战斗结束，切入 %s", st.page)
                            return st.page
                        in_combat = st.page == "combat"

                    if not in_combat:
                        confirmed_in_combat = False
                        if combat.last_q is not None and (now - combat.last_q) < q_grace_s:
                            non_combat_streak = 0
                            non_combat_since = None
                            ctx.sleep(0.4 if not ctx.dry_run else 0.0)
                            continue
                        if non_combat_since is None:
                            non_combat_since = now
                        non_combat_streak += 1
                        if ctx.dry_run or (non_combat_streak >= 4 and (now - non_combat_since) >= 6.0):
                            exit_page = "ended"
                            log.info("希尔伯特旅馆：连续未见战斗 HUD，退出战斗循环")
                            return "ended"
                        ctx.sleep(0.45)
                        continue

                    if not confirmed_in_combat:
                        confirmed_in_combat = True
                        if combat.defend(frame):
                            continue

                non_combat_streak = 0
                non_combat_since = None

                # 3) 中键锁定：开战仅锁定一次，严禁每隔几轮再点中键把锁定开关关掉！
                if not locked_once:
                    ctx.click_norm(0.50, 0.50, button="middle", cooldown_s=0.0, instant=True, hold_s=0.035)
                    locked_once = True
                    if combat.wait_or_defend(0.08):
                        continue

                # 4) 定时触发协战大招按键（2 / 3 / 4，旅馆中协战位只放技不抢占主控站场）
                if cfg.helper_skill_interval_s > 0 and (now - last_helper_t) >= cfg.helper_skill_interval_s:
                    hkey = helper_keys[helper_idx % len(helper_keys)]
                    helper_idx += 1
                    log.info("希尔伯特旅馆：触发协战位 %s 技能/大招", hkey)
                    ctx.press(hkey, hold_s=0.04, cooldown_s=0.0)
                    if trace is not None:
                        trace.mark_helper_cast(hkey)
                    last_helper_t = ctx._clock()
                    if combat.wait_or_defend(0.16):
                        continue

                # 5) 主控输出（按角色预设执行；所有普攻/长按重击/技能微步均可被黄/红光秒断）
                if cached_simplified is None:
                    cached_simplified = is_hilbert_simplified(frame.image, ctx.ocr, layout=layout)
                    if trace is not None:
                        trace.simplified_combat = cached_simplified
                    combat.simplified = cached_simplified
                combat.run_combo(rotation)

                if ctx.dry_run:
                    exit_page = "dry_run_combat_done"
                    return "dry_run_combat_done"

        exit_page = "timeout"
        raise TaskTimeoutError(
            _format_failure_attribution(
                f"希尔伯特旅馆单房战斗超时（{max_combat_s:.0f}s）",
                _stage_with_room("战斗中", room_key),
                room_key,
            )
        )
    except StopRequested:
        exit_page = "stopped"
        raise
    finally:
        if recorder is not None and trace is not None:
            recorder.end_combat(trace, exit_page=exit_page, now=ctx._clock(), final_image=last_img)


def _shop_price_matches(ctx: BotContext, frame: CapturedFrame, layout: HilbertLayout, item: ShopSlotItem) -> bool:
    """用详情区核对库存与本次实际券价，折扣同样适用。"""
    lines = ctx.read_ocr(frame, roi=layout.roi_shop_detail_price, use_cache=False)
    if find_text(lines, ("已售罄", "招待券不足"), min_confidence=0.70):
        return False
    for line in lines:
        text = line.text.strip().replace(",", "")
        if line.confidence >= 0.75 and text.isdecimal() and int(text) != item.price:
            log.warning("希尔伯特旅馆：「%s」详情价格与列表不符，跳过该格", item.name)
            return False
    return True


def _handle_shop(
    ctx: BotContext,
    frame,
    layout: HilbertLayout,
    stats: HilbertStats,
    *,
    cfg: HilbertConfig | None = None,
    build_profile: CharacterBuildProfile | None = None,
    room_progress: tuple[int, int] | None = None,
    slot_attempts: dict[tuple[int, int], int] | None = None,
    skipped_slots: set[tuple[int, int]] | None = None,
    pending_purchase: tuple[tuple[int, int], int] | None = None,
    inspected_cache: dict[tuple[int, int], ShopItemEvaluation] | None = None,
    stat_state: DamageFormulaState | None = None,
    telemetry_sink: list[dict] | None = None,
) -> tuple[str, tuple[tuple[int, int], int] | None]:
    """一次读取列表并按当前构筑选购，未知项按需补查，每次购买后由主循环核验余额和售罄状态。"""
    attempts = slot_attempts if slot_attempts is not None else {}
    skipped = skipped_slots if skipped_slots is not None else set()
    cache = inspected_cache if inspected_cache is not None else {}
    profile = build_profile or (
        resolve_build_profile(cfg.build_profile, combat_preset=cfg.combat_preset)
        if cfg is not None
        else resolve_build_profile("general")
    )
    card_strategy = cfg.card_strategy if cfg is not None else "smart"

    currency = parse_run_currency(frame.image, ctx.ocr, layout=layout)
    items = parse_shop_items(frame.image, ctx.ocr, layout=layout)

    # 核验上一拍购买是否真正生效：若未售罄且余额未扣减，超过单格上限则标记跳过防死循环
    if pending_purchase is not None:
        prev_slot, prev_currency = pending_purchase
        prev_item = next((it for it in items if (it.row, it.col) == prev_slot), None)
        if (
            prev_item is not None
            and not prev_item.sold_out
            and currency is not None
            and currency >= prev_currency
        ):
            tried = attempts.get(prev_slot, 0)
            if tried >= _SHOP_SLOT_MAX_ATTEMPTS:
                skipped.add(prev_slot)
                log.warning(
                    "希尔伯特旅馆：商店格子 %s 连续 %d 次购买仍未售罄且余额未扣减（%d），标记跳过防死循环",
                    prev_slot,
                    tried,
                    currency,
                )

    if currency is not None:
        affordable = [
            it
            for it in items
            if not it.sold_out
            and it.price <= currency
            and (it.row, it.col) not in skipped
            and attempts.get((it.row, it.col), 0) < _SHOP_SLOT_MAX_ATTEMPTS
        ]
        # 列表可确定的商品一起打分。只复用效果文字，余额、构筑和属性在每次购买后都会变化。
        last_selected_slot: tuple[int, int] | None = None
        evals: list[tuple[ShopSlotItem, ShopItemEvaluation]] = []
        unknown: list[ShopSlotItem] = []
        best_tier = -1

        def score(item: ShopSlotItem, title: str, effect: str) -> None:
            nonlocal best_tier
            ev = evaluate_shop_item(
                profile, item, detail_title=title, detail_desc=effect, card_strategy=card_strategy,
                room_progress=room_progress, currency=currency, all_items=items, stat_state=stat_state,
            )
            cache[ev.slot] = ev
            evals.append((item, ev))
            if ev.buy:
                best_tier = max(best_tier, item.rarity_tier)

        for item in affordable:
            effect = shop_effect(item)
            saved = cache.get((item.row, item.col))
            if effect is not None:
                score(item, item.name, effect)
            elif (
                saved and item.name and normalize_text(saved.name) == normalize_text(item.name)
                and (saved.category, saved.level, saved.rarity) == (item.category, item.level, item.rarity)
            ):
                score(item, saved.name, saved.detail_text)
            elif ctx.dry_run:
                score(item, item.name, "")
            else:
                unknown.append(item)

        # 同档或更高品质的未知商品才可能改变本次选择，低档留到下次有需要再查。
        inspected = 0
        for item in sorted(unknown, key=lambda it: -it.rarity_tier):
            if item.rarity_tier < best_tier:
                break
            slot_key = (item.row, item.col)
            _click_ref(ctx, *item.center, cooldown_s=0.22)
            inspected += 1
            last_selected_slot = None
            try:
                frame = ctx.grab()
            except (BlackFrameError, CaptureError):
                continue
            if not _shop_price_matches(ctx, frame, layout, item):
                skipped.add(slot_key)
                continue
            title, desc = parse_shop_item_detail(frame.image, ctx.ocr, layout=layout)
            if not title or (item.name and normalize_text(title) != normalize_text(item.name)):
                log.warning("希尔伯特旅馆：商品 %s 与详情「%s」不符，跳过本次选择", item.name, title)
                continue
            last_selected_slot = slot_key
            score(item, title, desc)

        if affordable:
            log.info(
                "希尔伯特旅馆：可选商品 %d 件，列表直接评估 %d 件，补查详情 %d 件",
                len(affordable), len(affordable) - len(unknown), inspected,
            )

        # 保留预算、禁购词条与构筑筛选，在可买商品中按金、紫、蓝排序，同档再比评分和价格。
        evals.sort(key=lambda pair: (pair[0].rarity_tier, pair[1].score, -pair[0].price), reverse=True)
        if evals:
            summary_parts = [
                f"{ev.name}({ev.category}/{ev.rarity}/{ev.price}币)->{ev.score:.1f}{'✓' if ev.buy else '✗'}"
                for _, ev in evals
            ]
            log.info(
                "希尔伯特旅馆：商店智能评估（构筑=%s，余额=%d）：%s",
                profile.id,
                currency,
                " | ".join(summary_parts),
            )

        candidates = [(item, ev) for item, ev in evals if ev.buy]
        for item, ev in candidates:
            slot_key = (item.row, item.col)
            log.info(
                "希尔伯特旅馆：商店余额 %d，选购「%s」（%s，格 %s，价格 %d，评分 %.1f，%s，尝试 %d/%d，ref=%s）",
                currency,
                ev.name,
                item.category,
                slot_key,
                item.price,
                ev.score,
                ev.reason,
                attempts.get(slot_key, 0) + 1,
                _SHOP_SLOT_MAX_ATTEMPTS,
                item.center,
            )
            if last_selected_slot != slot_key:
                _click_ref(ctx, *item.center, cooldown_s=0.28)
                last_selected_slot = slot_key
                if not ctx.dry_run:
                    frame = ctx.grab()
                    # 只复核准备购买的这一格。右侧标题仍停留在前一件时不点击购买。
                    title_lines = ctx.read_ocr(frame, roi=layout.roi_shop_title_item, use_cache=False)
                    if not find_text(title_lines, ev.name, exact=True):
                        ctx.sleep(0.10)
                        frame = ctx.grab()
                        title_lines = ctx.read_ocr(frame, roi=layout.roi_shop_title_item, use_cache=False)
                        if not find_text(title_lines, ev.name, exact=True):
                            log.warning("希尔伯特旅馆：未确认选中「%s」，跳过该格", ev.name)
                            skipped.add(slot_key)
                            continue
                    if not _shop_price_matches(ctx, frame, layout, item):
                        skipped.add(slot_key)
                        continue
            buy_btn = find_text(ctx.read_ocr(frame, roi=layout.roi_shop_buy_btn), ["购买"], min_confidence=0.68)
            if buy_btn is not None:
                attempts[slot_key] = attempts.get(slot_key, 0) + 1
                ctx.click_match(buy_btn, frame, cooldown_s=0.55 if not ctx.dry_run else 0.0)
                stats.shop_buys += 1
                if stat_state is not None:
                    stat_state.apply_text(f"{ev.name} {ev.detail_text}")
                if telemetry_sink is not None:
                    telemetry_sink.append({
                        "kind": "shop_buy",
                        "room": list(room_progress) if room_progress else None,
                        "profile": profile.id,
                        "currency_before": currency,
                        "bought": {
                            "slot": list(slot_key),
                            "category": item.category,
                            "name": ev.name,
                            "level": item.level,
                            "rarity": ev.rarity,
                            "price": int(item.price),
                            "score": ev.score,
                            "reason": ev.reason,
                            "detail_text": ev.detail_text,
                        },
                        "offered": [
                            {
                                "slot": [it.row, it.col],
                                "category": it.category,
                                "name": ev_i.name,
                                "level": it.level,
                                "rarity": ev_i.rarity,
                                "price": int(it.price),
                                "score": ev_i.score,
                                "buy": ev_i.buy,
                                "reason": ev_i.reason,
                                "detail_text": ev_i.detail_text,
                            }
                            for it, ev_i in evals
                        ],
                        "state_after": stat_state.to_dict() if stat_state is not None else None,
                    })
                return "bought", (slot_key, currency)
            # 未找到购买按钮也记录一次尝试，避免反复点选中同一格死循环
            attempts[slot_key] = attempts.get(slot_key, 0) + 1
            if attempts[slot_key] >= _SHOP_SLOT_MAX_ATTEMPTS:
                skipped.add(slot_key)

        if evals and not candidates:
            log.info(
                "希尔伯特旅馆：商店剩余商品均不符合「%s」构筑策略（余额=%s），保留招待券按 Esc 退出商店",
                profile.id,
                currency,
            )
            if telemetry_sink is not None:
                telemetry_sink.append({
                    "kind": "shop_exit",
                    "room": list(room_progress) if room_progress else None,
                    "profile": profile.id,
                    "currency": currency,
                    "smart_skip": True,
                    "offered": [
                        {
                            "slot": [it.row, it.col],
                            "category": it.category,
                            "name": ev_i.name,
                            "level": it.level,
                            "rarity": ev_i.rarity,
                            "price": int(it.price),
                            "score": ev_i.score,
                            "buy": ev_i.buy,
                            "reason": ev_i.reason,
                            "detail_text": ev_i.detail_text,
                        }
                        for it, ev_i in evals
                    ],
                })
            ctx.press("ESC", cooldown_s=0.55 if not ctx.dry_run else 0.0)
            return "exited", None

    log.info("希尔伯特旅馆：商店无可购商品或余额不足（余额=%s），按 Esc 退出商店", currency)
    if telemetry_sink is not None:
        telemetry_sink.append({
            "kind": "shop_exit",
            "room": list(room_progress) if room_progress else None,
            "profile": profile.id,
            "currency": currency,
            "smart_skip": False,
            "offered": [
                {
                    "slot": [it.row, it.col],
                    "category": it.category,
                    "name": it.name,
                    "level": it.level,
                    "rarity": it.rarity,
                    "price": int(it.price),
                    "sold_out": it.sold_out,
                }
                for it in items
            ],
        })
    ctx.press("ESC", cooldown_s=0.55 if not ctx.dry_run else 0.0)
    return "exited", None


def _handle_incentive_popup(
    ctx: BotContext,
    frame,
    cfg: HilbertConfig,
    layout: HilbertLayout,
    stats: HilbertStats,
) -> str:
    """处理「住宿激励」消耗精力弹窗：严守买精力红线，默认放弃，仅余额充足且用户开启时领取。"""
    btns = ctx.read_ocr(frame, roi=layout.roi_incentive_buttons)
    stamina = parse_incentive_stamina(frame.image, ctx.ocr, layout=layout)
    cur_st = stamina[0] if stamina is not None else None

    want_cost = 60 if cfg.incentive_mode == "single" else (120 if cfg.incentive_mode == "double" else 0)
    want_label = "单倍领取" if cfg.incentive_mode == "single" else "双倍领取"

    if want_cost > 0 and cur_st is not None and cur_st >= want_cost:
        btn = find_text(btns, [want_label], min_confidence=0.70)
        if btn is not None:
            log.info("希尔伯特旅馆：自然精力充足（%d >= %d），点击住宿激励「%s」并等待 %.1fs", cur_st, want_cost, want_label, _POST_REWARD_WAIT_S)
            ctx.click_match(btn, frame, cooldown_s=_POST_REWARD_WAIT_S if not ctx.dry_run else 0.0)
            stats.incentives_claimed += 1
            return "claimed"

    if want_cost > 0:
        log.info("希尔伯特旅馆：精力不足或未读出（当前=%s，需=%d），强制点击「放弃」且绝不买精力", cur_st, want_cost)
    else:
        log.info("希尔伯特旅馆：已配置跳过住宿激励，点击「放弃」")
    give_up = find_text(btns, ["放弃"], min_confidence=0.70)
    if give_up is not None:
        ctx.click_match(give_up, frame, cooldown_s=0.5 if not ctx.dry_run else 0.0)
    else:
        ctx.press("ESC", cooldown_s=0.5 if not ctx.dry_run else 0.0)
    return "skipped"


def _settle_reward_page(
    ctx: BotContext, frame: CapturedFrame, page: str, layout: HilbertLayout,
) -> CapturedFrame | None:
    """大厅红点与积分格子晚于标题入场。读完后再判断是否无奖励，切页时交还主循环。"""
    for delay in (0.60, 0.30, 0.35):
        ctx.sleep(delay)
        try:
            frame = ctx.grab()
        except CaptureError:
            continue
        if page == "points_exchange":
            if parse_points_level(frame.image, ctx.ocr, layout=layout) is not None:
                return frame
        else:
            left = ctx.read_ocr(frame, roi=layout.roi_lobby_left, use_cache=False)
            if find_text(left, ["Lv.", "/100"], min_confidence=0.65) is not None:
                return frame
    # 数字识别不可靠时保留原有视觉兜底，但不得拿其他页面的画面点击。
    if detect_hilbert_page(frame.image, ctx.ocr, layout=layout).page == page:
        return frame
    return None


def _handle_result_summary(
    ctx: BotContext,
    frame,
    cfg: HilbertConfig,
    layout: HilbertLayout,
    stats: HilbertStats,
    *,
    already_counted: bool,
) -> str:
    """处理「退房离店 / 住宿中止」总战报页：未满轮数点「重新挑战」，满轮点「退出」。"""
    if not already_counted:
        stats.rounds_done += 1

    btns = ctx.read_ocr(frame, roi=layout.roi_result_buttons)
    if stats.rounds_done < cfg.max_rounds:
        retry = find_text(btns, ["重新挑战", "再次挑战"], min_confidence=0.70)
        if retry is not None:
            log.info("希尔伯特旅馆：已完成第 %d/%d 轮，点击「重新挑战」连刷下一轮", stats.rounds_done, cfg.max_rounds)
            ctx.click_match(retry, frame, cooldown_s=0.8 if not ctx.dry_run else 0.0)
            return "retry"

    exit_btn = find_text(btns, ["退出"], min_confidence=0.70)
    log.info("希尔伯特旅馆：已完成目标 %d/%d 轮，点击「退出」", stats.rounds_done, cfg.max_rounds)
    if exit_btn is not None:
        ctx.click_match(exit_btn, frame, cooldown_s=0.8 if not ctx.dry_run else 0.0)
    else:
        _click_ref(ctx, 794, 988, cooldown_s=0.8)
    return "exit"


def _format_summary(stats: HilbertStats, *, dry_run: bool) -> str:
    mode = "演练" if dry_run else "实机"
    reason = f"，{stats.stop_reason}" if stats.stop_reason else ""
    return (
        f"[{mode}] 希尔伯特旅馆完成：{stats.rounds_done} 轮 / 选卡 {stats.cards_picked} 次"
        f" / 重塑 {stats.catalysts_recast} 次"
        f" / 事件 {stats.events_done} 次 / 商店购入 {stats.shop_buys} 件"
        f" / 住宿激励 {stats.incentives_claimed} 次 / 领奖 {stats.rewards_claimed} 次{reason}"
    )


def run_hilbert(
    ctx: BotContext,
    config: HilbertConfig | None = None,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
    max_loops: int | None = None,
    telemetry_sink: list[dict] | None = None,
    replay_recorder: HilbertReplayRecorder | None = None,
) -> str:
    """执行希尔伯特旅馆自动爬塔 / 速刷主循环。"""
    cfg = config or HilbertConfig()
    stats = HilbertStats()
    active_build_profile = resolve_build_profile(cfg.build_profile, combat_preset=cfg.combat_preset)
    recorder = replay_recorder
    if recorder is None and not ctx.dry_run:
        recorder = HilbertReplayRecorder.from_env(
            cfg,
            resolved_profile_id=active_build_profile.id,
            clock=ctx._clock,
        )
    effective_sink = recorder.make_decision_sink(telemetry_sink) if recorder is not None else telemetry_sink
    summary = ""
    run_err: BaseException | None = None
    try:
        summary = _run_hilbert_impl(
            ctx,
            cfg,
            stats,
            active_build_profile=active_build_profile,
            layout=layout,
            max_loops=max_loops,
            telemetry_sink=effective_sink,
            recorder=recorder,
        )
        return summary
    except BaseException as exc:
        run_err = exc
        raise
    finally:
        if recorder is not None:
            recorder.finalize(
                stats=stats,
                summary=summary or _format_summary(stats, dry_run=ctx.dry_run),
                error=run_err,
                now=ctx._clock(),
            )


def _run_hilbert_impl(
    ctx: BotContext,
    cfg: HilbertConfig,
    stats: HilbertStats,
    *,
    active_build_profile: CharacterBuildProfile,
    layout: HilbertLayout = DEFAULT_LAYOUT,
    max_loops: int | None = None,
    telemetry_sink: list[dict] | None = None,
    recorder: HilbertReplayRecorder | None = None,
) -> str:
    """希尔伯特旅馆主状态机实现（由 ``run_hilbert`` 负责隐藏复盘生命周期包裹）。"""
    loop_budget = int(max_loops) if max_loops is not None else max(3000, int(cfg.max_rounds) * 2000)

    if not ctx.dry_run:
        log.info(
            "希尔伯特旅馆：自动化已启动（模式：%s，层级：%s，目标：%d 轮），正在识别当前界面...",
            "完整爬塔 1/12→12/12" if cfg.play_mode == "full_run" else "仅第 1 关退本速刷",
            cfg.tier_name,
            cfg.max_rounds,
        )
        ctx.wait_foreground(timeout_s=10.0)

    nav_attempted = False
    simplified_combat_checked = False
    subpage_escape_tries = 0
    applied_recommend = False
    in_run = False
    want_abort_run = False
    round_counted = False
    weekly_checked_post = False
    points_checked_post = False
    last_reward_click: tuple[str, tuple[int, int]] | None = None
    same_reward_click_tries = 0
    lobby_tier_miss_streak = 0

    # 分房间去重记忆，避免同一补给房重复进商店/重复领激励/反复点同一格商品
    last_room_key: tuple[int, int] | None = None
    last_stage: str = "初始化界面识别"
    supply_healed_rooms: set[tuple[int, int]] = set()
    supply_shopped_rooms: set[tuple[int, int]] = set()
    incentive_done_rooms: set[tuple[int, int]] = set()
    incentive_seen_rooms: set[tuple[int, int]] = set()
    shop_slot_attempts: dict[tuple[int, int], int] = {}
    shop_skipped_slots: set[tuple[int, int]] = set()
    shop_inspected_cache: dict[tuple[int, int], ShopItemEvaluation] = {}
    shop_pending_purchase: tuple[tuple[int, int], int] | None = None
    shop_npc_retries = 0
    run_stat_state = DamageFormulaState.from_profile(active_build_profile)
    selected_cards: list[str] = []
    # 选卡确认防吞击 & 随机事件防死循环状态
    card_stall_kind: str | None = None
    card_stall_rarities: tuple[str, ...] = ()
    card_stall_texts: list[str] = []
    card_stall_retries = 0
    card_stall_idx = 0
    room_fail_retries = 0
    checkout_spin_steps = 0
    checkout_entered_at: float | None = None
    checkout_blue_streak = 0
    checkout_static_streak = 0
    checkout_bypass_rounds = 0
    checkout_blue_cooldown = 0
    checkout_unstuck_used = 0
    checkout_prev_thumb = None
    inc_approached_recently = False
    inc_search_retries = 0
    inc_scan_steps = 0
    checkout_inc_retries = 0
    checkout_reward_seen = False
    event_step_count = 0
    event_last_choices_sig: tuple[str, ...] | None = None
    event_same_choice_streak = 0
    event_choice_index = 0
    event_choices_tried_cycle = 0

    need_npc_sidestep = False
    want_unstuck_escape = False
    door_nav = DoorNavigator()
    pre_nav = PreInteractNavigator()
    capture_err_streak = 0
    unknown_streak = 0
    unknown_since: float | None = None
    last_unknown_heartbeat_at: float | None = None
    black_since: float | None = None
    last_black_heartbeat_at: float | None = None

    round_deadline = ctx._clock() + max(30.0, float(cfg.round_timeout_s))

    def _reset_event_guard() -> None:
        nonlocal event_step_count, event_last_choices_sig, event_same_choice_streak
        nonlocal event_choice_index, event_choices_tried_cycle
        event_step_count = 0
        event_last_choices_sig = None
        event_same_choice_streak = 0
        event_choice_index = 0
        event_choices_tried_cycle = 0

    def _reset_shop_room_guard() -> None:
        nonlocal shop_pending_purchase, shop_npc_retries
        shop_slot_attempts.clear()
        shop_skipped_slots.clear()
        shop_inspected_cache.clear()
        shop_pending_purchase = None
        shop_npc_retries = 0

    def _reset_checkout_nav_state(*, reset_unstuck_quota: bool = False) -> None:
        nonlocal checkout_spin_steps, checkout_entered_at, checkout_blue_streak
        nonlocal checkout_static_streak, checkout_bypass_rounds, checkout_blue_cooldown
        nonlocal checkout_unstuck_used, checkout_prev_thumb
        checkout_spin_steps = 0
        checkout_entered_at = None
        checkout_blue_streak = 0
        checkout_static_streak = 0
        checkout_bypass_rounds = 0
        checkout_blue_cooldown = 0
        checkout_prev_thumb = None
        if reset_unstuck_quota:
            checkout_unstuck_used = 0

    def _perform_checkout_bypass(round_idx: int) -> None:
        """终局蓝门背面/门框卡死分级物理绕门：第 1 轮右绕、第 2 轮左绕、第 3 轮大步后退拉开视野。"""
        cd = 0.0 if ctx.dry_run else 0.06
        if round_idx == 1:
            log.info("希尔伯特旅馆：终局疑似卡在退房门背面，执行第 1 轮物理绕门（后退+右绕弧）")
            ctx.hold_key("S", 0.80, cooldown_s=cd)
            ctx.hold_key("D", 1.15, cooldown_s=cd)
            door_nav._turn(ctx, -min(2600, max(1200, int(0.32 * door_nav.px_per_norm))), cooldown_s=cd)
        elif round_idx == 2:
            log.info("希尔伯特旅馆：终局仍未见退房门正面，执行第 2 轮物理绕门（后退+左绕弧）")
            ctx.hold_key("S", 0.90, cooldown_s=cd)
            ctx.hold_key("A", 1.30, cooldown_s=cd)
            door_nav._turn(ctx, min(2600, max(1200, int(0.32 * door_nav.px_per_norm))), cooldown_s=cd)
        else:
            log.info("希尔伯特旅馆：终局执行第 %d 轮大步后退拉开视野，优先重寻「退房离店」文字浮标", round_idx)
            ctx.hold_key("S", 1.30, cooldown_s=cd)
            door_nav._turn(ctx, min(2800, max(1400, int(0.38 * door_nav.px_per_norm))), cooldown_s=cd)

    def _reset_run_state() -> None:
        nonlocal in_run, want_abort_run, round_counted, last_room_key
        nonlocal need_npc_sidestep, want_unstuck_escape, round_deadline
        nonlocal card_stall_kind, card_stall_retries, room_fail_retries
        nonlocal inc_approached_recently, inc_search_retries, inc_scan_steps, checkout_inc_retries, checkout_reward_seen
        in_run = False
        want_abort_run = False
        round_counted = False
        last_room_key = None
        supply_healed_rooms.clear()
        selected_cards.clear()
        supply_shopped_rooms.clear()
        incentive_done_rooms.clear()
        incentive_seen_rooms.clear()
        _reset_shop_room_guard()
        _reset_event_guard()
        card_stall_kind = None
        card_stall_retries = 0
        room_fail_retries = 0
        _reset_checkout_nav_state(reset_unstuck_quota=True)
        inc_approached_recently = False
        inc_search_retries = 0
        inc_scan_steps = 0
        checkout_inc_retries = 0
        checkout_reward_seen = False
        need_npc_sidestep = False
        want_unstuck_escape = False
        door_nav.reset_room()
        pre_nav.reset_room()
        run_stat_state.atk_pct = DamageFormulaState.from_profile(active_build_profile).atk_pct
        base_s = DamageFormulaState.from_profile(active_build_profile)
        run_stat_state.mult_pct = base_s.mult_pct
        run_stat_state.dmg_pct = base_s.dmg_pct
        run_stat_state.crit_rate = base_s.crit_rate
        run_stat_state.crit_dmg = base_s.crit_dmg
        run_stat_state.vuln_pct = base_s.vuln_pct
        run_stat_state.final_dmg_pct = base_s.final_dmg_pct
        run_stat_state.speed_pct = base_s.speed_pct
        round_deadline = ctx._clock() + max(30.0, float(cfg.round_timeout_s))

    pending_frame = None
    for _ in range(max(1, loop_budget)):
        ctx.check_stop()
        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
        else:
            try:
                frame = ctx.grab()
            except BlackFrameError:
                capture_err_streak = 0
                now_b = ctx._clock()
                if black_since is None:
                    black_since = now_b
                    last_black_heartbeat_at = now_b
                elif not ctx.dry_run and last_black_heartbeat_at is not None and (now_b - last_black_heartbeat_at) >= _HEARTBEAT_INTERVAL_S:
                    last_black_heartbeat_at = now_b
                    log.info("希尔伯特旅馆：正在等待黑屏过场加载完成（已等待 %.0fs，阶段：%s）...", now_b - black_since, last_stage)
                if now_b >= round_deadline:
                    raise TaskTimeoutError(
                        _format_failure_attribution("希尔伯特旅馆持续黑屏加载超时，已安全停止", last_stage, last_room_key)
                    )
                ctx.sleep(0.35 if not ctx.dry_run else 0.0)
                continue
            except CaptureError as exc:
                capture_err_streak += 1
                if capture_err_streak > _CAPTURE_RETRY_MAX:
                    log.error("希尔伯特旅馆：连续 %d 次抓帧失败（阶段：%s），中止运行：%s", capture_err_streak, last_stage, exc)
                    raise
                log.warning(
                    "希尔伯特旅馆：抓帧瞬时抖动（第 %d/%d 次，阶段：%s）：%s，%.1fs 后重新抓帧复核",
                    capture_err_streak,
                    _CAPTURE_RETRY_MAX,
                    last_stage,
                    exc,
                    _CAPTURE_RETRY_SLEEP_S,
                )
                ctx.sleep(_CAPTURE_RETRY_SLEEP_S if not ctx.dry_run else 0.0)
                continue
        capture_err_streak = 0
        black_since = None
        last_black_heartbeat_at = None

        # 启动极速通道：navigate 模式首次判定大世界 HUD/Esc 菜单时，先用 4 次轻量小 ROI 快检，
        # 避免冷启动直接串行扫描全部 16 个旅馆外层 ROI 导致起步卡顿 6~8 秒！
        if cfg.start_mode == "navigate" and not nav_attempted and not in_run:
            if has_refill_risk(frame.image, ctx.ocr, layout=layout):
                ctx.press("ESC", cooldown_s=0.4 if not ctx.dry_run else 0.0)
                stats.stop_reason = "检测到补充精力/购买风险提示，已硬拦截并安全停止"
                log.warning("希尔伯特旅馆：%s", stats.stop_reason)
                break
            if find_interact_prompt(frame.image, ctx.ocr, layout=layout) == "希尔伯特旅馆":
                nav_attempted = True
                last_stage = "大世界导航进本"
                log.info("希尔伯特旅馆：门口按 F 进入旅馆")
                ctx.press("F", cooldown_s=0.8 if not ctx.dry_run else 0.0)
                continue
            world_state = detect_page(frame.image, ctx.ocr)
            if world_state.page == "menu" or (
                world_state.page == "hud"
                and find_text(ctx.read_ocr(frame, roi=layout.roi_run_hud), ["进度"], min_confidence=0.68) is None
            ):
                last_stage = "大世界导航进本"
                if not simplified_combat_checked:
                    simplified_combat_checked = True
                    _ensure_simplified_combat_once(ctx, cfg)
                nav_attempted = True
                _navigate_from_world(ctx, layout, cfg.nav_timeout_s, skip_initial_check=True)
                if ctx.dry_run:
                    stats.stop_reason = "已规划从大世界自动导航进入希尔伯特旅馆"
                    break
                round_deadline = ctx._clock() + max(30.0, float(cfg.round_timeout_s))
                continue

        # 局内常态走 fast_in_run 剪枝跳过 9 个外层大厅/编队/待办 ROI；
        # 若连续 4 拍未识别（例如意外退回层级/大厅页），自动做 1 次全量探测无缝接管！
        use_fast_in_run = in_run and (unknown_streak == 0 or unknown_streak % 4 != 0)
        status = detect_hilbert_page(frame.image, ctx.ocr, layout=layout, fast_in_run=use_fast_in_run)
        page = status.page

        if page != "unknown":
            unknown_streak = 0
            unknown_since = None
            last_unknown_heartbeat_at = None
            # 一旦已识别到任何旅馆内/门口界面，永久关闭大世界自动导航，防止过场/开战过渡帧误开 Esc 菜单！
            nav_attempted = True
        if page != "card_select":
            card_stall_kind = None
            card_stall_retries = 0
        if page != "lobby":
            lobby_tier_miss_streak = 0
        if page not in ("event_dialog", "unknown"):
            _reset_event_guard()
        if page not in ("shop", "unknown"):
            shop_pending_purchase = None

        # 0. 硬拦截消费/买精力风险
        if page == "refill_blocked":
            ctx.press("ESC", cooldown_s=0.4 if not ctx.dry_run else 0.0)
            stats.stop_reason = "检测到补充精力/购买风险提示，已硬拦截并安全停止"
            log.warning("希尔伯特旅馆：%s", stats.stop_reason)
            break

        # 1. 全局通用教程弹窗与「已获得」弹窗
        if page == "tutorial":
            _handle_tutorial(ctx, frame, layout)
            continue

        if page == "obtained":
            log.info("希尔伯特旅馆：关闭奖励获得弹窗（点击安全空白处并等待 %.1fs）", _POST_REWARD_WAIT_S)
            _click_ref(ctx, layout.safe_blank_click_pos[0], layout.safe_blank_click_pos[1], cooldown_s=_POST_REWARD_WAIT_S)
            if in_run:
                door_nav.mark_post_reward_survey()
            continue

        if page == "item_detail":
            log.info("希尔伯特旅馆：检测到「道具详情」弹窗，按 Esc 安全关闭")
            ctx.press("ESC", cooldown_s=0.45 if not ctx.dry_run else 0.0)
            continue

        if page == "incentive_popup":
            _handle_incentive_popup(ctx, frame, cfg, layout, stats)
            if last_room_key is not None:
                incentive_done_rooms.add(last_room_key)
            continue

        # 2. 大世界自动导航与任意常见子页面泛化起步（严禁误伤旅馆内页面与风险弹窗）
        if page == "unknown" and cfg.start_mode == "navigate" and not nav_attempted and not in_run:
            popup_kind, popup_word = inspect_benign_popup(frame.image, ctx.ocr)
            if popup_kind == "risk":
                stats.stop_reason = f"检测到消费/付费风险弹窗（{popup_word}），已硬拦截并安全停止"
                log.warning("希尔伯特旅馆：%s", stats.stop_reason)
                break
            cur_world = detect_page(frame.image, ctx.ocr)
            if cur_world.page in ("hud", "menu"):
                last_stage = "大世界导航进本"
                if not simplified_combat_checked:
                    simplified_combat_checked = True
                    _ensure_simplified_combat_once(ctx, cfg)
                nav_attempted = True
                _navigate_from_world(ctx, layout, cfg.nav_timeout_s, skip_initial_check=True)
                if ctx.dry_run:
                    stats.stop_reason = "已规划从大世界自动导航进入希尔伯特旅馆"
                    break
                round_deadline = ctx._clock() + max(30.0, float(cfg.round_timeout_s))
                continue
            if subpage_escape_tries < _SUBPAGE_ESCAPE_MAX:
                subpage_escape_tries += 1
                last_stage = "大世界导航进本"
                log.info(
                    "希尔伯特旅馆：当前处于非旅馆子页面（既非旅馆内也非大世界主界面），安全按 ESC 退回主界面（%d/%d）",
                    subpage_escape_tries,
                    _SUBPAGE_ESCAPE_MAX,
                )
                ctx.press("ESC", cooldown_s=0.55 if not ctx.dry_run else 0.0)
                continue

        if page == "todo_hilbert":
            last_stage = "大世界导航进本"
            _click_hilbert_todo_card(ctx, frame, layout)
            continue

        if page == "world_door":
            last_stage = "大世界导航进本"
            log.info("希尔伯特旅馆：门口按 F 进入旅馆")
            ctx.press("F", cooldown_s=0.8 if not ctx.dry_run else 0.0)
            continue

        if (
            cfg.auto_claim_rewards and not ctx.dry_run and frame.source in ("wgc", "mss")
            and (page == "points_exchange" or (page == "lobby" and stats.rounds_done >= cfg.max_rounds))
        ):
            frame = _settle_reward_page(ctx, frame, page, layout)
            if frame is None:
                continue

        # 3. 每周报酬浮层 & 积分兑换页（功绩/等级数字对比 + 绿勾排除，内置同格防死循环保护）
        if page == "weekly_rewards":
            last_stage = "大厅红点领奖"
            claimable = find_claimable_weekly_slots(frame.image, ctx.ocr, layout=layout) if cfg.auto_claim_rewards else []
            if claimable:
                slot = claimable[0]
                key = ("weekly", slot)
                same_reward_click_tries = (same_reward_click_tries + 1) if last_reward_click == key else 1
                last_reward_click = key
                if same_reward_click_tries <= 3:
                    cx, cy = slot
                    log.info("希尔伯特旅馆：每周报酬检测到可领档位 ref=(%d, %d)，点击领取（尝试 %d/3）", cx, cy, same_reward_click_tries)
                    _click_ref(ctx, cx, cy, cooldown_s=0.85)
                    stats.rewards_claimed += 1
                    continue
                log.warning("希尔伯特旅馆：每周报酬档位 ref=%s 连续点击 3 次状态未变，安全关闭返回大厅防死循环", slot)
            log.info("希尔伯特旅馆：每周报酬无可领档位，点击空白处返回大厅")
            last_reward_click = None
            same_reward_click_tries = 0
            _click_ref(ctx, layout.weekly_close_pos[0], layout.weekly_close_pos[1], cooldown_s=0.55)
            weekly_checked_post = True
            continue

        if page == "points_exchange":
            last_stage = "大厅红点领奖"
            claimable = find_claimable_points_slots(frame.image, ctx.ocr, layout=layout) if cfg.auto_claim_rewards else []
            if claimable:
                slot = claimable[0]
                key = ("points", slot)
                same_reward_click_tries = (same_reward_click_tries + 1) if last_reward_click == key else 1
                last_reward_click = key
                if same_reward_click_tries <= 3:
                    cx, cy = slot
                    log.info("希尔伯特旅馆：积分兑换检测到可领档位 ref=(%d, %d)，点击领取（尝试 %d/3）", cx, cy, same_reward_click_tries)
                    _click_ref(ctx, cx, cy, cooldown_s=0.85)
                    stats.rewards_claimed += 1
                    continue
                log.warning("希尔伯特旅馆：积分兑换档位 ref=%s 连续点击 3 次状态未变，安全返回大厅防死循环", slot)
            log.info("希尔伯特旅馆：积分兑换无可领档位，点击右上角返回箭头回大厅")
            last_reward_click = None
            same_reward_click_tries = 0
            _click_ref(ctx, layout.top_right_back_pos[0], layout.top_right_back_pos[1], cooldown_s=0.6)
            points_checked_post = True
            continue

        # 4. 旅馆主大厅（先收尾查红点，再决定是否结束或选层级开下一轮）
        if page == "lobby":
            in_run = False
            finished_all = stats.rounds_done >= cfg.max_rounds
            if finished_all:
                last_stage = "大厅红点领奖"
                if cfg.auto_claim_rewards:
                    has_w_dot, has_p_dot = detect_lobby_reward_red_dots(frame.image, layout=layout)
                    if has_w_dot and not weekly_checked_post:
                        log.info("希尔伯特旅馆：大厅检测到「每周报酬」红点，进入领取")
                        _click_ref(ctx, layout.lobby_weekly_click_pos[0], layout.lobby_weekly_click_pos[1], cooldown_s=0.65)
                        continue
                    if has_p_dot and not points_checked_post:
                        log.info("希尔伯特旅馆：大厅检测到「积分兑换」红点，进入领取")
                        _click_ref(ctx, layout.lobby_points_click_pos[0], layout.lobby_points_click_pos[1], cooldown_s=0.65)
                        continue
                stats.stop_reason = f"已完成目标 {stats.rounds_done} 轮并检查红点奖励"
                log.info("希尔伯特旅馆：%s，安全收尾", stats.stop_reason)
                break

            last_stage = "大厅选层级"
            short_name = cfg.tier_name.removesuffix("层级")
            tier_targets = [cfg.tier_name] if short_name == cfg.tier_name else [cfg.tier_name, short_name]
            tier_hit = find_text(ctx.read_ocr(frame, roi=layout.roi_lobby_tiers), tier_targets, min_confidence=0.68)
            if tier_hit is not None:
                lobby_tier_miss_streak = 0
                log.info("希尔伯特旅馆：大厅选择层级「%s」（命中「%s」）", cfg.tier_name, tier_hit.label)
                ctx.click_match(tier_hit, frame, cooldown_s=0.7 if not ctx.dry_run else 0.0)
            else:
                lobby_tier_miss_streak += 1
                if lobby_tier_miss_streak <= 2:
                    log.warning(
                        "希尔伯特旅馆：大厅暂未识别到目标层级「%s」（第 %d/2 次重试），绝不跨层级误点，稍候重试",
                        cfg.tier_name,
                        lobby_tier_miss_streak,
                    )
                    ctx.sleep(0.45 if not ctx.dry_run else 0.0)
                else:
                    fallback_map = dict(layout.lobby_tier_fallback_pos)
                    fx, fy = fallback_map.get(cfg.tier_name, (1235, 984))
                    log.warning(
                        "希尔伯特旅馆：大厅连续未识别到目标层级「%s」，使用该层级专属兜底位置 ref=(%d, %d)",
                        cfg.tier_name,
                        fx,
                        fy,
                    )
                    lobby_tier_miss_streak = 0
                    _click_ref(ctx, fx, fy, cooldown_s=0.7)
            continue

        # 5. 层级难度页 & 编队页 & 推荐搭档弹窗
        if page == "tier_select":
            in_run = False
            finished_all = stats.rounds_done >= cfg.max_rounds
            last_stage = "大厅红点领奖" if finished_all else "层级难度选择"
            if finished_all and not cfg.auto_claim_rewards:
                stats.stop_reason = f"已完成目标 {stats.rounds_done} 轮"
                break
            act = _handle_tier_select(ctx, frame, cfg, layout, exiting_to_lobby=finished_all)
            if act == "checkin":
                _reset_run_state()
                in_run = True
                if ctx.dry_run:
                    stats.stop_reason = "已规划点击登记入住"
                    break
            elif act == "setup_team":
                applied_recommend = False
            continue

        if page == "team_select":
            last_stage = "配置阵容"
            act = _handle_team_select(ctx, frame, layout, applied_recommend=applied_recommend)
            if act == "checkin":
                _reset_run_state()
                in_run = True
                if ctx.dry_run:
                    stats.stop_reason = "已规划完成配队并登记入住"
                    break
            continue

        if page == "recommend_popup":
            last_stage = "推荐搭档配队"
            _handle_recommend_popup(ctx, frame, layout)
            applied_recommend = True
            continue

        # 6. 局内：战斗 / 选卡 / 重塑 / 事件 / 商店 / 寻门 / 终局退房
        if page == "combat":
            in_run = True
            round_counted = False
            # 直接开战后进度 HUD 会被倒计时替换，保留穿门时读到的新房号。
            progress = door_nav.room_progress
            if progress and (last_room_key is None or progress[0] > last_room_key[0]):
                last_room_key = progress
                inc_search_retries = inc_scan_steps = 0
                inc_approached_recently = False
                _reset_shop_room_guard()
            last_stage = _stage_with_room("战斗中", last_room_key)
            door_nav.reset_room()
            _run_hilbert_combat(
                ctx, cfg, layout, room_key=last_room_key, recorder=recorder, selected_cards=tuple(selected_cards),
            )
            stats.rooms_cleared += 1
            round_deadline = max(round_deadline, ctx._clock() + 300.0)
            if ctx.dry_run:
                stats.stop_reason = "演练战斗完成"
                break
            continue

        if page == "card_select":
            in_run = True
            kind = status.hits[0] if status.hits else "礼宾卡选择"
            last_stage = _stage_with_room(f"选卡({kind})", last_room_key)
            if not ctx.dry_run and frame.source in ("wgc", "mss"):
                frame = _wait_for_card_offer(ctx, frame, layout, kind)
                if frame is None:
                    continue
            # 连续两轮同类奖励也可能换牌，品质或内容有变时必须重新选。
            rarities = detect_card_rarities(frame.image, layout=layout)
            offer_texts = read_card_offer_texts(frame.image, ctx.ocr, layout=layout)
            if rarities != card_stall_rarities or offer_texts != card_stall_texts:
                card_stall_kind = None
            if card_stall_kind == kind and card_stall_retries < _CARD_CONFIRM_RETRY_MAX:
                card_stall_retries += 1
                _retry_card_confirm(
                    ctx,
                    frame,
                    layout,
                    card_kind=kind,
                    attempt=card_stall_retries,
                    card_idx=card_stall_idx,
                )
            else:
                card_stall_idx = _handle_card_select(
                    ctx,
                    frame,
                    cfg,
                    layout,
                    stats,
                    card_kind=kind,
                    offer_texts=offer_texts,
                    build_profile=active_build_profile,
                    room_progress=last_room_key,
                    stat_state=run_stat_state,
                    telemetry_sink=telemetry_sink,
                )
                if 0 <= card_stall_idx < len(offer_texts):
                    selected_cards.append(offer_texts[card_stall_idx])
                card_stall_kind = kind
                card_stall_rarities = rarities
                card_stall_texts = offer_texts
                card_stall_retries = 0
            door_nav.mark_post_reward_survey()
            continue

        if page == "catalyst_recast":
            in_run = True
            last_stage = _stage_with_room("催化剂重塑", last_room_key)
            _handle_catalyst_recast(ctx, frame, layout, stats)
            door_nav.mark_post_reward_survey()
            continue

        if page == "event_dialog":
            in_run = True
            last_stage = _stage_with_room("随机事件对话", last_room_key)
            event_step_count += 1
            if event_step_count > _EVENT_MAX_STEPS:
                log.warning("希尔伯特旅馆：随机事件推进已达上限（%d 步），尝试点击安全空白处并按 ESC 跳出防死循环", _EVENT_MAX_STEPS)
                _click_ref(ctx, layout.safe_blank_click_pos[0], layout.safe_blank_click_pos[1], cooldown_s=0.30)
                ctx.press("ESC", cooldown_s=0.45 if not ctx.dry_run else 0.0)
                _reset_event_guard()
                continue

            choices = find_event_choices(frame.image, ctx.ocr, layout=layout)
            if choices:
                sig = tuple(c.label for c in choices)
                if sig == event_last_choices_sig:
                    if event_same_choice_streak >= _EVENT_SAME_CHOICE_MAX:
                        event_choices_tried_cycle += 1
                        if event_choices_tried_cycle >= len(choices):
                            log.warning("希尔伯特旅馆：随机事件全部 %d 个选项均无进展，尝试点击空白处安全跳出", len(choices))
                            _click_ref(ctx, layout.safe_blank_click_pos[0], layout.safe_blank_click_pos[1], cooldown_s=0.35)
                            _reset_event_guard()
                            continue
                        event_choice_index = (event_choice_index + 1) % len(choices)
                        event_same_choice_streak = 0
                        log.warning(
                            "希尔伯特旅馆：随机事件选项连续点击 %d 次无进展，自动顺延尝试下一选项「%s」",
                            _EVENT_SAME_CHOICE_MAX,
                            choices[event_choice_index].label,
                        )
                else:
                    event_last_choices_sig = sig
                    event_choice_index = 0
                    event_same_choice_streak = 0
                    event_choices_tried_cycle = 0

                pick = choices[min(event_choice_index, len(choices) - 1)]
                event_same_choice_streak += 1
                log.info("希尔伯特旅馆：随机事件选择分支「%s」（选项 #%d，第 %d 次）", pick.label, event_choice_index + 1, event_same_choice_streak)
                ctx.click_match(pick, frame, cooldown_s=0.45 if not ctx.dry_run else 0.0)
                stats.events_done += 1
            else:
                event_last_choices_sig = None
                event_choice_index = 0
                event_same_choice_streak = 0
                event_choices_tried_cycle = 0
                _click_ref(ctx, layout.event_advance_pos[0], layout.event_advance_pos[1], cooldown_s=0.35)
            continue

        if page == "shop":
            in_run = True
            last_stage = _stage_with_room("补给商店", last_room_key)
            shop_act, shop_pending_purchase = _handle_shop(
                ctx,
                frame,
                layout,
                stats,
                cfg=cfg,
                build_profile=active_build_profile,
                room_progress=last_room_key,
                slot_attempts=shop_slot_attempts,
                skipped_slots=shop_skipped_slots,
                pending_purchase=shop_pending_purchase,
                inspected_cache=shop_inspected_cache,
                stat_state=run_stat_state,
                telemetry_sink=telemetry_sink,
            )
            if shop_act == "exited":
                if last_room_key is not None:
                    supply_shopped_rooms.add(last_room_key)
                need_npc_sidestep = True
            continue

        if page == "room_pre_interact":
            in_run = True
            prog = parse_room_progress(frame.image, ctx.ocr, layout=layout)
            if prog is not None and prog != last_room_key:
                last_room_key = prog
                # 随机事件没有战斗阶段，若在这里先更新房号，后续选门就不会再触发换房重置。
                door_nav.reset_room()
                pre_nav.reset_room()
                _reset_shop_room_guard()
                _reset_event_guard()
            last_stage = _stage_with_room("靠近沙漏/事件交互", last_room_key)
            if ctx.dry_run:
                pre_nav.step(ctx, frame, layout=layout, px_per_norm=door_nav.px_per_norm)
                continue
            # 实机交互热循环：连续追目标最多 8 拍，仅查极小左上 HUD 保活，避免每步重跑 680ms 全页弹窗 OCR
            cur_f = frame
            for _ in range(8):
                pre_nav.step(ctx, cur_f, layout=layout, px_per_norm=door_nav.px_per_norm)
                ctx.check_stop()
                try:
                    cur_f = ctx.grab()
                except (BlackFrameError, CaptureError):
                    break
                if not is_still_pre_interact(cur_f.image, ctx.ocr, layout=layout):
                    pending_frame = cur_f
                    break
            continue

        if page == "room_door_select":
            in_run = True
            pre_nav.reset_room()
            prog = parse_room_progress(frame.image, ctx.ocr, layout=layout)
            if prog is not None and prog != last_room_key:
                is_room_change = last_room_key is not None
                last_room_key = prog
                if is_room_change:
                    need_npc_sidestep = False
                    want_unstuck_escape = False
                    room_fail_retries = 0
                    inc_approached_recently = False
                    inc_search_retries = 0
                    inc_scan_steps = 0
                    checkout_inc_retries = 0
                    _reset_shop_room_guard()
                    _reset_event_guard()
                    door_nav.reset_room()
            last_stage = _stage_with_room("选门寻路", last_room_key)

            # 仅第 1 关速刷模式：第 1 关选完奖励进入选门态后，直接按 Esc 退本结算
            if cfg.play_mode == "floor1_farm" and prog is not None and prog[0] >= 1:
                log.info("希尔伯特旅馆：第 1 关速刷已清完 %d/%d，按 Esc 打开暂停菜单准备退本结算", prog[0], prog[1])
                want_abort_run = True
                ctx.press("ESC", cooldown_s=0.6 if not ctx.dry_run else 0.0)
                continue

            # 刚退出补给商店：先小步后退并向右绕开商店 NPC 与左侧长餐桌（避免撞左桌）
            if need_npc_sidestep:
                ctx.hold_key("S", 0.30, cooldown_s=0.06 if not ctx.dry_run else 0.0)
                _sidestep_around_obstacle(ctx, "D")
                need_npc_sidestep = False
                continue

            # 补给商店房：先读取多行 `[F]` 交互列表（兼容蛋糕桌「恢复生命值」与商店 NPC「购买」叠层）
            room_key = prog or last_room_key or (0, 12)
            read_prompt = find_quick_interact_options if room_key[0] in (4, 10) else find_interact_prompt_options
            prompt_opts = read_prompt(frame.image, ctx.ocr, layout=layout)
            opt_labels = {o.label for o in prompt_opts}
            prompt = next((o.label for o in prompt_opts if o.selected), None)

            buy = cfg.supply_buy and room_key not in supply_shopped_rooms
            heal = cfg.supply_heal and room_key not in supply_healed_rooms
            is_shop_interior = bool(
                room_key[0] in (4, 10)
                or room_key in supply_healed_rooms
                or "恢复生命值" in opt_labels
                or "购买" in opt_labels
            )
            target = supply_target(prompt_opts, buy=buy, heal=heal)
            seek_shop = buy and is_shop_interior and shop_npc_retries < _SHOP_NPC_MAX_ATTEMPTS
            if not buy and heal and is_shop_interior and not prompt_opts and shop_npc_retries < _SHOP_NPC_MAX_ATTEMPTS:
                cake = find_world_beacon(frame.image, ctx.ocr, ("恢复生命值",), layout=layout)
                if cake is not None:
                    shop_npc_retries += 1
                    hit = door_nav.approach_interaction(
                        ctx, frame, cake.center, ("恢复生命值",), layout, press_on_hit=True,
                    )
                    if hit:
                        pending_frame = _after_shop_approach(ctx, layout, hit)
                        supply_healed_rooms.add(room_key)
                    continue
            if target or seek_shop:
                # 转向、回血和接近商人之间只检查交互栏与选门任务，避免每步重新识别整页。
                cur_f = frame
                search_limit = min(shop_npc_retries + 4, _SHOP_NPC_MAX_ATTEMPTS)
                while target or (seek_shop and shop_npc_retries < search_limit):
                    if target:
                        if not select_and_press_interact(ctx, target, layout, initial_options=prompt_opts):
                            break
                    else:
                        shop_npc_retries += 1
                        target = _approach_merchant(
                            ctx, door_nav, cur_f, layout, attempt=shop_npc_retries, heal=heal,
                            prepress=not prompt_opts,
                        )
                    if target:
                        cur_f = _after_shop_approach(ctx, layout, target)
                        if target == "恢复生命值":
                            supply_healed_rooms.add(room_key)
                            heal = False
                        if target == "购买" or not seek_shop or cur_f is None:
                            pending_frame = cur_f
                            break
                    elif ctx.dry_run:
                        break
                    else:
                        try:
                            cur_f = ctx.grab()
                        except (BlackFrameError, CaptureError):
                            break
                    prompt_opts = find_quick_interact_options(cur_f.image, ctx.ocr, layout=layout)
                    target = supply_target(prompt_opts, buy=buy, heal=heal)
                    if not target and not is_still_door_select(cur_f.image, ctx.ocr, layout=layout):
                        pending_frame = cur_f
                        break
                continue

            # 可选住宿激励宝箱（仅当用户明确开启单倍/双倍时才走近按 F；全程监测 [F] 并防走过头）
            if cfg.incentive_mode != "skip" and room_key not in incentive_done_rooms:
                if prompt in _INCENTIVE_PROMPTS:
                    inc_approached_recently = False
                    inc_search_retries = 0
                    inc_scan_steps = 0
                    log.info("希尔伯特旅馆：已抵达「住宿激励」宝箱（[%s]），按 F 弹出领奖框", prompt)
                    ctx.press("F", hold_s=0.10, cooldown_s=0.85 if not ctx.dry_run else 0.0)
                    continue
                inc_beacon = find_world_beacon(frame.image, ctx.ocr, ("住宿激励", "住宿激"), layout=layout)
                if inc_beacon is not None and inc_search_retries < 16:
                    incentive_seen_rooms.add(room_key)
                    inc_search_retries += 1
                    inc_scan_steps = 0
                    log.info(
                        "希尔伯特旅馆：用户已启用住宿激励领取，走近宝箱并实时监测 [F]（尝试 %d/16）",
                        inc_search_retries,
                    )
                    opened = _approach_incentive_chest(
                        ctx, frame, door_nav, inc_beacon.center, layout, prepress=not prompt_opts,
                    )
                    inc_approached_recently = not opened
                    continue
                if inc_approached_recently and inc_search_retries < 16:
                    inc_search_retries += 1
                    inc_approached_recently = False
                    log.info("希尔伯特旅馆：「住宿激励」浮标消失疑似走过头，后退 S 0.55s 拉回视野并复核 [F]（尝试 %d/16）", inc_search_retries)
                    if move_watching_interact(ctx, ("S",), 0.55, _INCENTIVE_PROMPTS, layout, poll_s=0.04, press_on_hit=True):
                        continue
                    if not ctx.dry_run:
                        try:
                            cur_f = ctx.grab()
                        except (BlackFrameError, CaptureError):
                            cur_f = None
                        if cur_f is not None:
                            hit_inc = find_interact_prompt(cur_f.image, ctx.ocr, layout=layout)
                            if hit_inc in _INCENTIVE_PROMPTS:
                                log.info("希尔伯特旅馆：后退复核命中 [%s]，立即按 F 弹出领奖框", hit_inc)
                                ctx.press("F", cooldown_s=0.65)
                            else:
                                raw_p = [ln.text for ln in ctx.read_ocr(cur_f, roi=layout.roi_interact_prompt)]
                                log.info("希尔伯特旅馆：后退复核未命中奖励提示（当前交互区OCR=%s）", raw_p)
                    continue
                # 若左上 HUD 显示本房存在「消耗精力换取奖励」且尚未扫完一圈，优先原地环视找宝箱再去找出口门！
                if inc_scan_steps < 7 and inc_search_retries < 16:
                    hud_lines = ctx.read_ocr(frame, roi=layout.roi_run_hud)
                    has_inc_hud = find_text(hud_lines, ["消耗精力换取奖励", "消耗精力"], min_confidence=0.65) is not None
                    if has_inc_hud:
                        incentive_seen_rooms.add(room_key)
                    if room_key in incentive_seen_rooms:
                        inc_scan_steps += 1
                        if inc_scan_steps == 1:
                            turn_px = -1056
                            log.info("希尔伯特旅馆：左上提示存在可选住宿激励，优先原地环视寻找宝箱 (1/7 -> %dpx)", turn_px)
                        else:
                            turn_px = min(2800, int(round(0.55 * door_nav.px_per_norm)))
                            log.info("希尔伯特旅馆：优先原地环视寻找「住宿激励」宝箱 (%d/7 -> +%dpx)", inc_scan_steps, turn_px)
                        door_nav._turn(ctx, turn_px, cooldown_s=0.08 if not ctx.dry_run else 0.0)
                        continue
                if room_key in incentive_seen_rooms:
                    stats.stop_reason = "本房仍有住宿激励，未能确认交互位置，已停在穿门前保留奖励"
                    log.warning("希尔伯特旅馆：%s", stats.stop_reason)
                    break

            # 越肩居中寻门与闭环冲刺穿门（仅在补给房内部 4/12、10/12 或已见交互提示时启用防穿人模式；
            # 3/12、9/12 门外「补给商店」是出口门牌，必须正常直穿进房！）
            ignore_shop = room_key in supply_shopped_rooms or (is_shop_interior and not cfg.supply_buy)
            watch_shop = buy and is_shop_interior
            watch_heal = heal
            if prog is not None:
                door_nav.room_progress = prog
            if ctx.dry_run:
                nav_act = door_nav.step(
                    ctx,
                    frame,
                    door_priority=cfg.door_priority,
                    layout=layout,
                    ignore_supply_shop=ignore_shop,
                    watch_shop_interact=watch_shop,
                    watch_heal_interact=watch_heal,
                )
                if nav_act == "request_unstuck":
                    want_unstuck_escape = True
                    ctx.press("ESC", cooldown_s=0.0)
                elif nav_act == "healed":
                    supply_healed_rooms.add(room_key)
                continue

            cur_f = frame
            for _ in range(12):
                nav_act = door_nav.step(
                    ctx,
                    cur_f,
                    door_priority=cfg.door_priority,
                    layout=layout,
                    ignore_supply_shop=ignore_shop,
                    watch_shop_interact=watch_shop,
                    watch_heal_interact=watch_heal,
                )
                if nav_act == "request_unstuck":
                    want_unstuck_escape = True
                    ctx.press("ESC", cooldown_s=0.6)
                    break
                if nav_act == "healed":
                    pending_frame = _after_shop_approach(ctx, layout, "恢复生命值")
                    if pending_frame is not None:
                        real_prog = parse_room_progress(pending_frame.image, ctx.ocr, layout=layout)
                        if real_prog is not None and real_prog != last_room_key:
                            # 穿门途中直接命中蛋糕桌，下一轮已看不到房号变化，必须在这里清掉上一房的计时。
                            door_nav.reset_room()
                            _reset_shop_room_guard()
                            last_room_key = room_key = real_prog
                    supply_healed_rooms.add(room_key)
                    break
                if nav_act == "shop_opened":
                    pending_frame = _after_shop_approach(ctx, layout)
                    break
                if nav_act == "entered":
                    break
                ctx.check_stop()
                try:
                    cur_f = ctx.grab()
                except (BlackFrameError, CaptureError):
                    break
                if not is_still_door_select(cur_f.image, ctx.ocr, layout=layout):
                    pending_frame = cur_f
                    break
            continue

        if page == "room_checkout":
            in_run = True
            prog = parse_room_progress(frame.image, ctx.ocr, layout=layout) or (12, 12)
            last_room_key = prog
            last_stage = "终局退房离店"
            now_chk = ctx._clock()
            if checkout_entered_at is None:
                checkout_entered_at = now_chk
            prompt = find_interact_prompt(frame.image, ctx.ocr, layout=layout)

            # 实测门与宝箱紧邻。只要曾看见本房有奖励，不能因几次漏读就退房。
            pending_reward = cfg.incentive_mode != "skip" and prog not in incentive_done_rooms
            if not pending_reward and prompt == "退房离店":
                log.info("希尔伯特旅馆：已抵达「退房离店」，按 F 结算本局")
                _reset_checkout_nav_state(reset_unstuck_quota=False)
                ctx.press("F", cooldown_s=0.8 if not ctx.dry_run else 0.0)
                continue
            if pending_reward:
                if prompt in _INCENTIVE_PROMPTS:
                    log.info("希尔伯特旅馆：已抵达终局住宿激励，按 F 打开领奖框")
                    _reset_checkout_nav_state(reset_unstuck_quota=False)
                    ctx.press("F", cooldown_s=0.65 if not ctx.dry_run else 0.0)
                    continue
                if not checkout_reward_seen:
                    hud_lines = ctx.read_ocr(frame, roi=layout.roi_run_hud)
                    checkout_reward_seen = find_text(
                        hud_lines, ["消耗精力", "换取奖励"], min_confidence=0.65,
                    ) is not None

            # 标准化镜头后必须使用新画面。若身边有交互选项，保持当前滚轮选择。
            if not prompt:
                try:
                    frame = door_nav._prepare_camera(ctx, frame, layout)
                except BlackFrameError:
                    continue

            markers = ctx.read_ocr(frame, roi=layout.roi_world_markers)
            inc_beacon = find_text(markers, ["住宿激励", "住宿激"], min_confidence=0.65)
            exit_beacon = find_text(markers, ["退房离店", "退房"], min_confidence=0.65)
            if checkout_blue_cooldown > 0:
                blue_portal = None
                checkout_blue_cooldown -= 1
            else:
                blue_portal = None if exit_beacon or prompt else find_blue_checkout_portal(frame.image, layout=layout)
            if not prompt and door_nav._level_view(
                ctx, frame.image, has_marker=bool(inc_beacon or exit_beacon or blue_portal),
            ):
                continue
            if pending_reward and inc_beacon is not None:
                checkout_reward_seen = True
                _reset_checkout_nav_state(reset_unstuck_quota=False)
                checkout_entered_at = ctx._clock()
                _approach_incentive_chest(
                    ctx, frame, door_nav, inc_beacon.center, layout, prepress=not prompt and exit_beacon is None,
                )
                continue
            need_checkout_inc = pending_reward and (checkout_reward_seen or checkout_inc_retries < 3)

            if prompt == "退房离店":
                if need_checkout_inc:
                    if checkout_inc_retries >= 6:
                        stats.stop_reason = "仍有终局住宿激励但未找到交互点，已停在结算前保留奖励"
                        log.warning("希尔伯特旅馆：%s", stats.stop_reason)
                        break
                    checkout_inc_retries += 1
                    log.info("希尔伯特旅馆：终局住宿激励尚未处理，向右微移寻找宝箱（第 %d 次）", checkout_inc_retries)
                    if move_watching_interact(ctx, ("D",), 0.45, _INCENTIVE_PROMPTS, layout, poll_s=0.04, press_on_hit=True):
                        continue
                    turn_camera_px(ctx, 380, cooldown_s=0.08 if not ctx.dry_run else 0.0)
                    if not ctx.dry_run:
                        try:
                            cur_f = ctx.grab()
                        except (BlackFrameError, CaptureError):
                            cur_f = None
                        if cur_f is not None:
                            hit_inc = find_interact_prompt(cur_f.image, ctx.ocr, layout=layout)
                            if hit_inc in _INCENTIVE_PROMPTS:
                                log.info("希尔伯特旅馆：终局寻箱命中 [%s]，立即按 F 弹出领奖框", hit_inc)
                                ctx.press("F", cooldown_s=0.65)
                            else:
                                raw_p = [ln.text for ln in ctx.read_ocr(cur_f, roi=layout.roi_interact_prompt)]
                                log.info("希尔伯特旅馆：终局寻箱未命中奖励提示（当前交互区OCR=%s）", raw_p)
                    continue
                _reset_checkout_nav_state(reset_unstuck_quota=False)
                log.info("希尔伯特旅馆：已抵达「退房离店」，按 F 结算本局")
                ctx.press("F", cooldown_s=0.8 if not ctx.dry_run else 0.0)
                continue

            # 终局寻门卡死检测：跟踪画面静止与停留超时，防止蓝门背面盲吸无限顶墙
            cur_thumb = frame_scene_thumb(frame.image)
            chk_motion = scene_motion_diff(checkout_prev_thumb, cur_thumb)
            if chk_motion is not None and chk_motion < 2.5:
                checkout_static_streak += 1
            else:
                checkout_static_streak = 0
            checkout_prev_thumb = cur_thumb

            if (
                not need_checkout_inc
                and checkout_unstuck_used < _CHECKOUT_MAX_UNSTUCK
                and checkout_entered_at is not None
                and (now_chk - checkout_entered_at) >= _CHECKOUT_UNSTUCK_TIMEOUT_S
            ):
                checkout_unstuck_used += 1
                log.warning(
                    "希尔伯特旅馆：终局退房大厅停留已超 %.0fs 仍未交互退房，触发暂停菜单「脱离卡死」复位（第 %d/%d 次）",
                    now_chk - checkout_entered_at,
                    checkout_unstuck_used,
                    _CHECKOUT_MAX_UNSTUCK,
                )
                _reset_checkout_nav_state(reset_unstuck_quota=False)
                want_unstuck_escape = True
                ctx.press("ESC", cooldown_s=0.6 if not ctx.dry_run else 0.0)
                continue

            center = exit_beacon.center if exit_beacon else blue_portal
            if center is not None:
                checkout_spin_steps = 0
                if blue_portal is not None and exit_beacon is None:
                    checkout_blue_streak += 1
                    # 贴在门背面时门顶常出现 [F] 钩索等非退房提示，或画面已静止顶墙 -> 加速判定门背面
                    grapple_hint = find_text(markers, ["钩索"], min_confidence=0.60) is not None
                    if grapple_hint or checkout_static_streak >= 2:
                        checkout_blue_streak += 1
                else:
                    checkout_blue_streak = 0

                if checkout_blue_streak >= _CHECKOUT_BLUE_STALL_LIMIT or checkout_static_streak >= 3:
                    checkout_bypass_rounds += 1
                    checkout_blue_streak = 0
                    checkout_static_streak = 0
                    checkout_prev_thumb = None
                    if checkout_bypass_rounds > _CHECKOUT_MAX_BYPASS_ROUNDS:
                        if not need_checkout_inc and checkout_unstuck_used < _CHECKOUT_MAX_UNSTUCK:
                            checkout_unstuck_used += 1
                            log.warning(
                                "希尔伯特旅馆：终局已完成 %d 轮物理绕门仍未触发退房，启用「脱离卡死」复位（第 %d/%d 次）",
                                _CHECKOUT_MAX_BYPASS_ROUNDS,
                                checkout_unstuck_used,
                                _CHECKOUT_MAX_UNSTUCK,
                            )
                            _reset_checkout_nav_state(reset_unstuck_quota=False)
                            want_unstuck_escape = True
                            ctx.press("ESC", cooldown_s=0.6 if not ctx.dry_run else 0.0)
                            continue
                        checkout_bypass_rounds = 1
                    _perform_checkout_bypass(checkout_bypass_rounds)
                    # 绕门后 2 拍抑制纯蓝色块盲吸，强制优先扫描正面「退房离店」文字浮标
                    checkout_blue_cooldown = 2
                    continue

                if blue_portal is not None:
                    log.info("希尔伯特旅馆：远处未出退房门牌，先向蓝门靠近 %s（连试 %d/%d）", center, checkout_blue_streak, _CHECKOUT_BLUE_STALL_LIMIT)
                # 奖励未处理前即使途中先看到 [F] 退房离店，也只停步，不执行退房。
                prompts = (*_INCENTIVE_PROMPTS, "退房离店") if need_checkout_inc else ("退房离店",)
                press_exit = not need_checkout_inc and exit_beacon is not None and not prompt and inc_beacon is None
                hit = door_nav.approach_interaction(
                    ctx, frame, center, prompts, layout, portal_body=blue_portal is not None,
                    press_on_hit=press_exit,
                )
                if hit in _INCENTIVE_PROMPTS and need_checkout_inc:
                    _reset_checkout_nav_state(reset_unstuck_quota=False)
                    ctx.press("F", cooldown_s=0.65 if not ctx.dry_run else 0.0)
                elif hit == "退房离店" and not need_checkout_inc:
                    _reset_checkout_nav_state(reset_unstuck_quota=False)
                    if not press_exit:
                        ctx.press("F", cooldown_s=0.8 if not ctx.dry_run else 0.0)
            elif inc_beacon and checkout_spin_steps < 2:
                # 只见宝箱时先重新观察它左侧，避免向宝箱盲跑。
                checkout_spin_steps += 1
                dx = inc_beacon.center[0] / frame.image.shape[1] - 0.64
                door_nav._turn(ctx, door_nav._steer_px(dx if abs(dx) > 0.06 else -0.10, running=False))
            else:
                checkout_spin_steps += 1
                if checkout_spin_steps >= 9:
                    checkout_spin_steps = 0
                    ctx.hold_key("S", 0.55, cooldown_s=0.06 if not ctx.dry_run else 0.0)
                    ctx.hold_key("A", 0.85, cooldown_s=0.08 if not ctx.dry_run else 0.0)
                else:
                    door_nav._turn(ctx, min(3600, max(1500, int(0.48 * door_nav.px_per_norm))))
            continue

        # 7. 暂停菜单 & 总战报结算页
        if page == "pause_menu":
            if want_unstuck_escape:
                unstuck_btn = find_text(ctx.read_ocr(frame, roi=layout.roi_pause_unstuck), ["脱离卡死"], min_confidence=0.70)
                log.info("希尔伯特旅馆：暂停菜单点击右下角「脱离卡死」，静候 8.5s 待游戏完成读条复位（绝不按键打断）")
                if unstuck_btn is not None:
                    ctx.click_match(unstuck_btn, frame, cooldown_s=0.0)
                else:
                    _click_ref(ctx, 1786, 986, cooldown_s=0.0)
                if not ctx.dry_run:
                    ctx.sleep(8.5)
                want_unstuck_escape = False
                door_nav.reset_room(reset_unstuck_quota=False)
                _reset_checkout_nav_state(reset_unstuck_quota=False)
                continue

            btns = ctx.read_ocr(frame, roi=layout.roi_pause_buttons)
            if want_abort_run or cfg.play_mode == "floor1_farm":
                quit_btn = find_text(btns, ["退出战斗"], min_confidence=0.70)
                log.info("希尔伯特旅馆：暂停菜单点击「退出战斗」触发结算")
                if quit_btn is not None:
                    ctx.click_match(quit_btn, frame, cooldown_s=0.8 if not ctx.dry_run else 0.0)
                else:
                    _click_ref(ctx, 190, 985, cooldown_s=0.8)
                # 退本结算弹窗：「当前进度可获得以上奖励，是否结算？」→ 点击「确认」
                if not ctx.dry_run:
                    for _ in range(6):
                        ctx.sleep(0.5)
                        pf = ctx.grab()
                        plines = ctx.read_ocr(pf, roi=(0.25, 0.25, 0.75, 0.78))
                        if find_text(plines, ["是否结算", "当前进度可获得以上奖励"], min_confidence=0.70) is not None:
                            ok_btn = find_text(plines, ["确认"], min_confidence=0.75, exact=True)
                            if ok_btn is not None:
                                log.info("希尔伯特旅馆：确认结算弹窗（是否结算？）→ 点击「确认」")
                                ctx.click_match(ok_btn, pf, cooldown_s=1.0)
                                break
            else:
                cont_btn = find_text(btns, ["继续"], min_confidence=0.70)
                if cont_btn is not None:
                    ctx.click_match(cont_btn, frame, cooldown_s=0.45 if not ctx.dry_run else 0.0)
                else:
                    ctx.press("ESC", cooldown_s=0.45 if not ctx.dry_run else 0.0)
            continue

        if page == "combat_failed":
            in_run = True
            btns = ctx.read_ocr(frame, roi=layout.roi_result_buttons)
            if room_fail_retries < 1:
                room_fail_retries += 1
                log.info("希尔伯特旅馆：战斗失败，点击「重新挑战」重试本房（第 %d/1 次）", room_fail_retries)
                retry_btn = find_text(btns, ["重新挑战", "再次挑战"], min_confidence=0.70)
                if retry_btn is not None:
                    ctx.click_match(retry_btn, frame, cooldown_s=0.9 if not ctx.dry_run else 0.0)
                else:
                    _click_ref(ctx, 1214, 989, cooldown_s=0.9)
                continue
            log.info("希尔伯特旅馆：本房重试后仍失败，点击「终止并结算」进入总战报")
            want_abort_run = True
            settle_btn = find_text(btns, ["终止并结算", "结算"], min_confidence=0.70)
            if settle_btn is not None:
                ctx.click_match(settle_btn, frame, cooldown_s=0.9 if not ctx.dry_run else 0.0)
            else:
                _click_ref(ctx, 705, 988, cooldown_s=0.9)
            continue

        if page == "settle_confirm":
            settle_btns = ctx.read_ocr(frame, roi=layout.roi_settle_buttons)
            if want_abort_run or cfg.play_mode == "floor1_farm":
                confirm_btn = find_text(settle_btns, ["确认"], min_confidence=0.68)
                log.info("希尔伯特旅馆：检测到「是否结算」确认弹窗，点击「确认」完成退本结算")
                if confirm_btn is not None:
                    ctx.click_match(confirm_btn, frame, cooldown_s=0.9 if not ctx.dry_run else 0.0)
                else:
                    # 仅在右半侧确认按钮区域安全兜底，绝不误点左侧取消
                    _click_ref(ctx, 1180, 845, cooldown_s=0.9 if not ctx.dry_run else 0.0)
                if ctx.dry_run:
                    stats.stop_reason = "演练确认结算"
                    break
            else:
                cancel_btn = find_text(settle_btns, ["取消"], min_confidence=0.68)
                log.info("希尔伯特旅馆：非主动退本状态下检测到结算确认弹窗，点击「取消」返回")
                if cancel_btn is not None:
                    ctx.click_match(cancel_btn, frame, cooldown_s=0.5 if not ctx.dry_run else 0.0)
                else:
                    ctx.press("ESC", cooldown_s=0.5 if not ctx.dry_run else 0.0)
            continue

        if page == "result_summary":
            in_run = False
            act = _handle_result_summary(ctx, frame, cfg, layout, stats, already_counted=round_counted)
            round_counted = True
            if act == "retry":
                _reset_run_state()
                in_run = True
                if ctx.dry_run:
                    stats.stop_reason = "演练连刷重新挑战"
                    break
            elif ctx.dry_run:
                stats.stop_reason = "演练结算退出"
                break
            continue

        # 8. unknown 容错等待与超时保护（仅在尚未进入局内时检查大世界误启动，严禁在局内穿门过场帧误判退出）
        if cfg.start_mode == "in_game" and not in_run and stats.rounds_done == 0 and not ctx.dry_run:
            if detect_page(frame.image, ctx.ocr).page in ("hud", "menu"):
                stats.stop_reason = "当前处于大世界/Esc菜单，请切换为「从大世界自动导航」或进入希尔伯特旅馆后再启动"
                log.warning("希尔伯特旅馆：%s", stats.stop_reason)
                break

        unknown_streak += 1
        now = ctx._clock()
        if unknown_since is None:
            unknown_since = now
            last_unknown_heartbeat_at = now
        elif in_run and "随机事件" in last_stage and unknown_streak in (2, 5, 8):
            log.info("希尔伯特旅馆：随机事件疑似省略号/短台词，安全点击对话推进位置 ref=%s", layout.event_advance_pos)
            _click_ref(ctx, layout.event_advance_pos[0], layout.event_advance_pos[1], cooldown_s=0.35)
            continue
        elif not ctx.dry_run and last_unknown_heartbeat_at is not None and (now - last_unknown_heartbeat_at) >= _HEARTBEAT_INTERVAL_S:
            last_unknown_heartbeat_at = now
            stage = "局内过场" if in_run else "大厅/界面切换"
            log.info("希尔伯特旅馆：等待界面加载稳定（已等待 %.0fs，阶段：%s）...", now - unknown_since, stage)
        if now >= round_deadline:
            raise TaskTimeoutError(
                _format_failure_attribution("希尔伯特旅馆单轮运行超时，已安全停止", last_stage, last_room_key)
            )
        if ctx.dry_run:
            if unknown_streak >= 20:
                stats.stop_reason = _format_failure_attribution(
                    "连续未识别到希尔伯特旅馆界面",
                    last_stage,
                    last_room_key,
                )
                break
        elif unknown_streak >= 30 and (now - unknown_since) >= 30.0:
            stats.stop_reason = _format_failure_attribution(
                f"连续 {now - unknown_since:.0f}s 未识别到希尔伯特旅馆界面",
                last_stage,
                last_room_key,
            )
            break
        ctx.sleep(0.25 if not ctx.dry_run else 0.0)

    return _format_summary(stats, dry_run=ctx.dry_run)


def run_hilbert_task(ctx: BotContext) -> str:
    """CLI 与注册表默认入口：自动加载 data/activities/hilbert.json 配置后运行。"""
    cfg = load_hilbert_config(DATA_DIR / "activities" / "hilbert.json")
    return run_hilbert(ctx, cfg)
