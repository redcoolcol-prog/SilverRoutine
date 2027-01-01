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

from svhp.capture import BlackFrameError, CaptureError
from svhp.config import DATA_DIR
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
from svhp.vision import find_text

from .config import HilbertConfig, load_hilbert_config
from .door_nav import DoorNavigator, PreInteractNavigator, approach_target_x, turn_camera_px
from .vision import (
    DEFAULT_LAYOUT,
    HilbertLayout,
    choose_best_card_index,
    choose_best_recommend_row,
    choose_best_unlocked_difficulty,
    detect_hilbert_defend_prompt,
    detect_hilbert_page,
    detect_lobby_reward_red_dots,
    find_claimable_points_slots,
    find_claimable_weekly_slots,
    find_event_choices,
    find_interact_prompt,
    find_world_beacon,
    has_refill_risk,
    is_hilbert_combat,
    is_hilbert_simplified,
    parse_incentive_stamina,
    parse_room_progress,
    parse_run_currency,
    parse_shop_items,
)

log = logging.getLogger("svhp")

# 旅馆内奖励领取（三选一选卡 / 催化剂重塑 / 奖励获得弹窗 / 住宿激励领取）后静候 1.5s 待动画与门牌就绪
_POST_REWARD_WAIT_S = 1.5
# 静默等待加载/过场心跳日志最小间隔（秒），避免长时间无日志让人误以为卡死，同时绝不刷屏
_HEARTBEAT_INTERVAL_S = 4.0
# 瞬时抓帧抖动（非黑屏 CaptureError）允许连续复检上限与间隔
_CAPTURE_RETRY_MAX = 3
_CAPTURE_RETRY_SLEEP_S = 0.5
# 选卡确认按钮被动画吞击时的最大补点/按 F 次数
_CARD_CONFIRM_RETRY_MAX = 2
# 补给商店单格商品最多尝试购买次数
_SHOP_SLOT_MAX_ATTEMPTS = 2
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


def _walk_watching_interact(
    ctx: BotContext,
    duration_s: float,
    expected_prompts: tuple[str, ...],
    layout: HilbertLayout,
    *,
    poll_s: float = 0.14,
) -> str | None:
    """按住 W 前进期间高频监测目标 `[F]` 交互提示，一出现立刻松开 W 急停并返回命中文案。"""
    if ctx.dry_run:
        ctx.hold_key("W", duration_s, cooldown_s=0.0)
        return None
    ctx.check_stop()
    end = ctx._clock() + max(0.10, float(duration_s))
    ctx.input.key_down("W")
    try:
        while ctx._clock() < end:
            ctx.check_stop()
            step = min(poll_s, max(0.02, end - ctx._clock()))
            ctx.sleep(step)
            try:
                f = ctx.grab()
            except BlackFrameError:
                return None
            prompt = find_interact_prompt(f.image, ctx.ocr, layout=layout)
            if prompt is not None and prompt in expected_prompts:
                return prompt
        return None
    finally:
        ctx.input.key_up("W")
        ctx.sleep(0.06)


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


def _handle_card_select(
    ctx: BotContext,
    frame,
    cfg: HilbertConfig,
    layout: HilbertLayout,
    stats: HilbertStats,
    *,
    card_kind: str,
) -> None:
    """处理三选一页面（催化剂 / 礼宾卡 / 纪念品）：视觉+流派关键词融合选卡并确认，静候待动画与门牌就绪。"""
    idx = choose_best_card_index(
        frame.image,
        card_kind,
        strategy=cfg.card_strategy,
        ocr=ctx.ocr,
        layout=layout,
    )
    cx = layout.card_centers_x[idx]
    log.info("希尔伯特旅馆：%s 选中第 %d 张卡（策略=%s），点击确认并等待 %.1fs", card_kind, idx + 1, cfg.card_strategy, _POST_REWARD_WAIT_S)
    _click_ref(ctx, cx, layout.card_click_y, cooldown_s=0.28)
    confirm = find_text(ctx.read_ocr(frame, roi=layout.roi_card_confirm), ["确认"], min_confidence=0.68)
    if confirm is not None:
        ctx.click_match(confirm, frame, cooldown_s=_POST_REWARD_WAIT_S if not ctx.dry_run else 0.0)
    else:
        _click_ref(ctx, 1717, 988, cooldown_s=_POST_REWARD_WAIT_S)
    stats.cards_picked += 1


def _retry_card_confirm(
    ctx: BotContext,
    frame,
    layout: HilbertLayout,
    *,
    card_kind: str,
    attempt: int,
) -> None:
    """选卡确认按钮疑似被动画吞击未翻页时的补点重试（补点确认并按 F）。"""
    log.warning(
        "希尔伯特旅馆：%s 仍停留在选卡页，疑似确认被动画吞击（补试 %d/%d），补点确认并按 F",
        card_kind,
        attempt,
        _CARD_CONFIRM_RETRY_MAX,
    )
    confirm = find_text(ctx.read_ocr(frame, roi=layout.roi_card_confirm), ["确认"], min_confidence=0.68)
    if confirm is not None:
        ctx.click_match(confirm, frame, cooldown_s=0.25 if not ctx.dry_run else 0.0)
    else:
        _click_ref(ctx, 1717, 988, cooldown_s=0.25)
    ctx.press("F", cooldown_s=_POST_REWARD_WAIT_S if not ctx.dry_run else 0.0)


def _handle_catalyst_recast(
    ctx: BotContext,
    frame,
    layout: HilbertLayout,
    stats: HilbertStats,
) -> None:
    """处理「催化剂重塑」页面：点击确认并静候 2.5s 待重塑与开门动画完成。"""
    log.info("希尔伯特旅馆：检测到催化剂重塑，确认重塑升级并等待 %.1fs", _POST_REWARD_WAIT_S)
    _click_ref(ctx, layout.recast_card_pos[0], layout.recast_card_pos[1], cooldown_s=0.22)
    confirm = find_text(ctx.read_ocr(frame, roi=layout.roi_card_confirm), ["确认"], min_confidence=0.68)
    if confirm is not None:
        ctx.click_match(confirm, frame, cooldown_s=_POST_REWARD_WAIT_S if not ctx.dry_run else 0.0)
    else:
        ctx.press("F", cooldown_s=_POST_REWARD_WAIT_S if not ctx.dry_run else 0.0)
    stats.cards_picked += 1


def _run_hilbert_combat(
    ctx: BotContext,
    cfg: HilbertConfig,
    layout: HilbertLayout,
    *,
    max_combat_s: float = 320.0,
    q_grace_s: float = 5.0,
    room_key: tuple[int, int] | None = None,
) -> str:
    """旅馆专属战斗循环（1 主控站场 + 协战位仅放技能/大招，绝不切人站场）。"""
    deadline = ctx._clock() + max(20.0, float(max_combat_s))
    last_helper_t = ctx._clock()
    last_q_t: float | None = None
    helper_idx = 0
    combo_rounds = 0
    non_combat_streak = 0
    non_combat_since: float | None = None
    capture_err_streak = 0
    locked_once = False
    helper_keys = ("2", "3", "4")

    log.info("希尔伯特旅馆：进入自动战斗（1主控 + 协战大招触发，随时可按 F8 急停）")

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

        # 优先检测明确离战/结算/选卡强正证据，秒切下游不空等
        st = detect_hilbert_page(frame.image, ctx.ocr, layout=layout, fast_in_run=True)
        if st.page in (
            "refill_blocked",
            "card_select",
            "catalyst_recast",
            "obtained",
            "tutorial",
            "room_door_select",
            "room_checkout",
            "result_summary",
            "pause_menu",
        ):
            log.info("希尔伯特旅馆：战斗结束，切入 %s", st.page)
            return st.page

        in_combat = st.page == "combat"
        now = ctx._clock()
        if not in_combat:
            if last_q_t is not None and (now - last_q_t) < q_grace_s:
                non_combat_streak = 0
                non_combat_since = None
                ctx.sleep(0.4 if not ctx.dry_run else 0.0)
                continue
            if non_combat_since is None:
                non_combat_since = now
            non_combat_streak += 1
            if ctx.dry_run or (non_combat_streak >= 4 and (now - non_combat_since) >= 6.0):
                log.info("希尔伯特旅馆：连续未见战斗 HUD，退出战斗循环")
                return "ended"
            ctx.sleep(0.5)
            continue

        non_combat_streak = 0
        non_combat_since = None

        # 1) 子弹时间应对（红光闪避 / 黄光化解）
        if cfg.auto_defend:
            defend = detect_hilbert_defend_prompt(frame.image, ctx.ocr)
            if defend == "dodge":
                log.info("希尔伯特旅馆：子弹时间红光 -> Shift 闪避")
                ctx.press("SHIFT", hold_s=0.05, cooldown_s=0.14 if not ctx.dry_run else 0.0)
                ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.14 if not ctx.dry_run else 0.0)
                continue
            if defend == "parry":
                log.info("希尔伯特旅馆：子弹时间黄光 -> 右键化解")
                ctx.click_norm(0.50, 0.50, button="right", cooldown_s=0.14 if not ctx.dry_run else 0.0)
                ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.14 if not ctx.dry_run else 0.0)
                continue

        # 2) 中键锁定（开战首次与每 5 轮刷新一次）
        if not locked_once or (combo_rounds > 0 and combo_rounds % 5 == 0):
            ctx.click_norm(0.50, 0.50, button="middle", cooldown_s=0.08 if not ctx.dry_run else 0.0)
            locked_once = True

        # 3) 定时触发协战大招按键（2 / 3 / 4，旅馆中协战位只放技不抢占主控站场）
        if cfg.helper_skill_interval_s > 0 and (now - last_helper_t) >= cfg.helper_skill_interval_s:
            hkey = helper_keys[helper_idx % len(helper_keys)]
            helper_idx += 1
            log.info("希尔伯特旅馆：触发协战位 %s 技能/大招", hkey)
            ctx.press(hkey, hold_s=0.05, cooldown_s=0.18 if not ctx.dry_run else 0.0)
            last_helper_t = ctx._clock()

        # 4) 主控输出（简化模式左键连击 + 定时主控 E/Q；非简化模式穿插 E/左键/闪避/Q）
        simplified = is_hilbert_simplified(frame.image, ctx.ocr, layout=layout)
        combo_rounds += 1
        if simplified:
            for _ in range(3):
                ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.14 if not ctx.dry_run else 0.0)
            if combo_rounds % 4 == 0:
                ctx.press("E", hold_s=0.05, cooldown_s=0.16 if not ctx.dry_run else 0.0)
            if combo_rounds % 6 == 0:
                ctx.press("Q", hold_s=0.05, cooldown_s=0.65 if not ctx.dry_run else 0.0)
                last_q_t = ctx._clock()
        else:
            ctx.press("E", hold_s=0.05, cooldown_s=0.18 if not ctx.dry_run else 0.0)
            for _ in range(4):
                ctx.click_norm(0.50, 0.50, button="left", cooldown_s=0.14 if not ctx.dry_run else 0.0)
            if combo_rounds % 2 == 0:
                ctx.press("SHIFT", hold_s=0.05, cooldown_s=0.14 if not ctx.dry_run else 0.0)
            else:
                ctx.click_norm(0.50, 0.50, button="right", cooldown_s=0.14 if not ctx.dry_run else 0.0)
            if combo_rounds % 3 == 0:
                ctx.press("Q", hold_s=0.05, cooldown_s=0.65 if not ctx.dry_run else 0.0)
                last_q_t = ctx._clock()

        if ctx.dry_run:
            return "dry_run_combat_done"

    raise TaskTimeoutError(
        _format_failure_attribution(
            f"希尔伯特旅馆单房战斗超时（{max_combat_s:.0f}s）",
            _stage_with_room("战斗中", room_key),
            room_key,
        )
    )


def _handle_shop(
    ctx: BotContext,
    frame,
    layout: HilbertLayout,
    stats: HilbertStats,
    *,
    slot_attempts: dict[tuple[int, int], int] | None = None,
    skipped_slots: set[tuple[int, int]] | None = None,
    pending_purchase: tuple[tuple[int, int], int] | None = None,
) -> tuple[str, tuple[tuple[int, int], int] | None]:
    """在补给商店内按 催化剂 → 礼宾卡 → 纪念品 顺序购买买得起且未售罄的商品，单格最多试 2 次防死循环，买完按 Esc 退出。"""
    attempts = slot_attempts if slot_attempts is not None else {}
    skipped = skipped_slots if skipped_slots is not None else set()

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
        for item in items:
            slot_key = (item.row, item.col)
            if item.sold_out or item.price > currency or slot_key in skipped:
                continue
            if attempts.get(slot_key, 0) >= _SHOP_SLOT_MAX_ATTEMPTS:
                skipped.add(slot_key)
                continue
            log.info(
                "希尔伯特旅馆：商店余额 %d，选购「%s」（格 %s，价格 %d，尝试 %d/%d，ref=%s）",
                currency,
                item.category,
                slot_key,
                item.price,
                attempts.get(slot_key, 0) + 1,
                _SHOP_SLOT_MAX_ATTEMPTS,
                item.center,
            )
            _click_ref(ctx, item.center[0], item.center[1], cooldown_s=0.30)
            if not ctx.dry_run:
                frame = ctx.grab()
            # 确认右侧详情未显示「已售罄」再点购买
            detail_lines = ctx.read_ocr(frame, roi=layout.roi_shop_detail_price)
            if find_text(detail_lines, ["已售罄"], min_confidence=0.70) is not None:
                skipped.add(slot_key)
                continue
            buy_btn = find_text(ctx.read_ocr(frame, roi=layout.roi_shop_buy_btn), ["购买"], min_confidence=0.68)
            if buy_btn is not None:
                attempts[slot_key] = attempts.get(slot_key, 0) + 1
                ctx.click_match(buy_btn, frame, cooldown_s=0.55 if not ctx.dry_run else 0.0)
                stats.shop_buys += 1
                return "bought", (slot_key, currency)
            # 未找到购买按钮也记录一次尝试，避免反复点选中同一格死循环
            attempts[slot_key] = attempts.get(slot_key, 0) + 1
            if attempts[slot_key] >= _SHOP_SLOT_MAX_ATTEMPTS:
                skipped.add(slot_key)

    log.info("希尔伯特旅馆：商店无可购商品或余额不足（余额=%s），按 Esc 退出商店", currency)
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
        f" / 事件 {stats.events_done} 次 / 商店购入 {stats.shop_buys} 件"
        f" / 领奖 {stats.rewards_claimed} 次{reason}"
    )


def run_hilbert(
    ctx: BotContext,
    config: HilbertConfig | None = None,
    *,
    layout: HilbertLayout = DEFAULT_LAYOUT,
    max_loops: int | None = None,
) -> str:
    """执行希尔伯特旅馆自动爬塔 / 速刷主循环。"""
    cfg = config or HilbertConfig()
    stats = HilbertStats()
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
    shop_slot_attempts: dict[tuple[int, int], int] = {}
    shop_skipped_slots: set[tuple[int, int]] = set()
    shop_pending_purchase: tuple[tuple[int, int], int] | None = None
    # 选卡确认防吞击 & 随机事件防死循环状态
    card_stall_kind: str | None = None
    card_stall_retries = 0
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
        nonlocal shop_pending_purchase
        shop_slot_attempts.clear()
        shop_skipped_slots.clear()
        shop_pending_purchase = None

    def _reset_run_state() -> None:
        nonlocal in_run, want_abort_run, round_counted, last_room_key
        nonlocal need_npc_sidestep, want_unstuck_escape, round_deadline
        nonlocal card_stall_kind, card_stall_retries
        in_run = False
        want_abort_run = False
        round_counted = False
        last_room_key = None
        supply_healed_rooms.clear()
        supply_shopped_rooms.clear()
        incentive_done_rooms.clear()
        _reset_shop_room_guard()
        _reset_event_guard()
        card_stall_kind = None
        card_stall_retries = 0
        need_npc_sidestep = False
        want_unstuck_escape = False
        door_nav.reset_room()
        pre_nav.reset_room()
        round_deadline = ctx._clock() + max(30.0, float(cfg.round_timeout_s))

    for _ in range(max(1, loop_budget)):
        ctx.check_stop()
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
            last_stage = _stage_with_room("战斗中", last_room_key)
            door_nav.reset_room()
            _run_hilbert_combat(ctx, cfg, layout, room_key=last_room_key)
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
            if card_stall_kind == kind and card_stall_retries < _CARD_CONFIRM_RETRY_MAX:
                card_stall_retries += 1
                _retry_card_confirm(ctx, frame, layout, card_kind=kind, attempt=card_stall_retries)
            else:
                _handle_card_select(ctx, frame, cfg, layout, stats, card_kind=kind)
                card_stall_kind = kind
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
                slot_attempts=shop_slot_attempts,
                skipped_slots=shop_skipped_slots,
                pending_purchase=shop_pending_purchase,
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
                pre_nav.reset_room()
                _reset_shop_room_guard()
                _reset_event_guard()
            last_stage = _stage_with_room("靠近沙漏/事件交互", last_room_key)
            pre_nav.step(ctx, frame, layout=layout, px_per_norm=door_nav.px_per_norm)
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

            # 刚退出补给商店：先主动向左绕开挡在身前的商店 NPC
            if need_npc_sidestep:
                _sidestep_around_obstacle(ctx, "A")
                need_npc_sidestep = False
                continue

            # 补给商店房：1) 免费回血优先按 F
            room_key = prog or (0, 12)
            prompt = find_interact_prompt(frame.image, ctx.ocr, layout=layout)
            if cfg.supply_heal and prompt == "恢复生命值" and room_key not in supply_healed_rooms:
                log.info("希尔伯特旅馆：补给房免费恢复生命值，按 F 回血")
                ctx.press("F", cooldown_s=0.6 if not ctx.dry_run else 0.0)
                supply_healed_rooms.add(room_key)
                continue

            # 补给商店房：2) 若开启自动购物且本房尚未逛过，走近「补给商店」NPC 按 F 购买
            if cfg.supply_buy and room_key not in supply_shopped_rooms:
                if prompt == "购买":
                    log.info("希尔伯特旅馆：靠近补给商店 NPC，按 F 打开商店")
                    ctx.press("F", cooldown_s=0.65 if not ctx.dry_run else 0.0)
                    continue
                npc_beacon = find_world_beacon(frame.image, ctx.ocr, ("补给商店",), layout=layout)
                # 确认是在补给房内（有商店 NPC 头顶文字，而不是门牌上的「补给商店」：门牌会并列出现在选门大厅）
                if npc_beacon is not None and (
                    room_key in supply_healed_rooms
                    or find_world_beacon(frame.image, ctx.ocr, ("恢复生命值",), layout=layout) is not None
                ):
                    dx_norm = (npc_beacon.center[0] / max(1.0, float(frame.image.shape[1]))) - 0.50
                    if abs(dx_norm) > 0.14:
                        turn_camera_px(ctx, max(-1000, min(1000, int(round(dx_norm * 1500)))), cooldown_s=0.10 if not ctx.dry_run else 0.0)
                    hit_p = _walk_watching_interact(ctx, 0.70, ("购买", "恢复生命值"), layout)
                    if hit_p == "恢复生命值" and cfg.supply_heal:
                        ctx.press("F", cooldown_s=0.6 if not ctx.dry_run else 0.0)
                        supply_healed_rooms.add(room_key)
                    elif hit_p == "购买":
                        ctx.press("F", cooldown_s=0.65 if not ctx.dry_run else 0.0)
                    continue

            # 可选住宿激励宝箱（仅当用户明确开启单倍/双倍时才走近按 F）
            if cfg.incentive_mode != "skip" and room_key not in incentive_done_rooms:
                if prompt == "住宿激励":
                    ctx.press("F", cooldown_s=0.65 if not ctx.dry_run else 0.0)
                    continue
                inc_beacon = find_world_beacon(frame.image, ctx.ocr, ("住宿激励", "住宿激"), layout=layout)
                if inc_beacon is not None:
                    log.info("希尔伯特旅馆：用户已启用住宿激励领取，走近宝箱按 F")
                    approach_target_x(ctx, inc_beacon.center[0], frame.image.shape[1], walk_s=0.75, px_per_norm=door_nav.px_per_norm)
                    continue

            # 越肩组合键寻门与分场景物理脱困（正常进门绝不调用脱离卡死，仅极限死锁兜底才返回 request_unstuck）
            nav_act = door_nav.step(
                ctx,
                frame,
                door_priority=cfg.door_priority,
                layout=layout,
                ignore_supply_shop=(room_key in supply_shopped_rooms or room_key in supply_healed_rooms),
            )
            if nav_act == "request_unstuck":
                want_unstuck_escape = True
                ctx.press("ESC", cooldown_s=0.6 if not ctx.dry_run else 0.0)
            continue

        if page == "room_checkout":
            in_run = True
            prog = parse_room_progress(frame.image, ctx.ocr, layout=layout) or (12, 12)
            last_room_key = prog
            last_stage = "终局退房离店"
            prompt = find_interact_prompt(frame.image, ctx.ocr, layout=layout)

            # 若开启住宿激励且终局房尚未领取，先领终局住宿激励
            if cfg.incentive_mode != "skip" and prog not in incentive_done_rooms:
                if prompt == "住宿激励":
                    ctx.press("F", cooldown_s=0.65 if not ctx.dry_run else 0.0)
                    continue
                inc_beacon = find_world_beacon(frame.image, ctx.ocr, ("住宿激励", "住宿激"), layout=layout)
                if inc_beacon is not None:
                    approach_target_x(ctx, inc_beacon.center[0], frame.image.shape[1], walk_s=0.75, px_per_norm=door_nav.px_per_norm)
                    continue

            if prompt == "退房离店":
                log.info("希尔伯特旅馆：已抵达「退房离店」，按 F 结算本局")
                ctx.press("F", cooldown_s=0.8 if not ctx.dry_run else 0.0)
                continue

            exit_beacon = find_world_beacon(frame.image, ctx.ocr, ("退房离店",), layout=layout)
            if exit_beacon is not None:
                dx_norm = (exit_beacon.center[0] / max(1.0, float(frame.image.shape[1]))) - 0.50
                if abs(dx_norm) > 0.14:
                    turn_camera_px(ctx, max(-1200, min(1200, int(round(dx_norm * 1600)))), cooldown_s=0.10 if not ctx.dry_run else 0.0)
                hit_p = _walk_watching_interact(ctx, 0.80, ("退房离店",), layout)
                if hit_p == "退房离店":
                    ctx.press("F", cooldown_s=0.8 if not ctx.dry_run else 0.0)
            else:
                turn_camera_px(ctx, 900, cooldown_s=0.18 if not ctx.dry_run else 0.0)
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
                continue

            btns = ctx.read_ocr(frame, roi=layout.roi_pause_buttons)
            if want_abort_run or cfg.play_mode == "floor1_farm":
                quit_btn = find_text(btns, ["退出战斗"], min_confidence=0.70)
                log.info("希尔伯特旅馆：暂停菜单点击「退出战斗」触发结算")
                if quit_btn is not None:
                    ctx.click_match(quit_btn, frame, cooldown_s=0.8 if not ctx.dry_run else 0.0)
                else:
                    _click_ref(ctx, 190, 985, cooldown_s=0.8)
            else:
                cont_btn = find_text(btns, ["继续"], min_confidence=0.70)
                if cont_btn is not None:
                    ctx.click_match(cont_btn, frame, cooldown_s=0.45 if not ctx.dry_run else 0.0)
                else:
                    ctx.press("ESC", cooldown_s=0.45 if not ctx.dry_run else 0.0)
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

        # 8. unknown 容错等待与超时保护
        if cfg.start_mode == "in_game" and not ctx.dry_run:
            if detect_page(frame.image, ctx.ocr).page in ("hud", "menu"):
                stats.stop_reason = "当前处于大世界/Esc菜单，请切换为「从大世界自动导航」或进入希尔伯特旅馆后再启动"
                log.warning("希尔伯特旅馆：%s", stats.stop_reason)
                break

        unknown_streak += 1
        now = ctx._clock()
        if unknown_since is None:
            unknown_since = now
            last_unknown_heartbeat_at = now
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
