"""咖啡工坊极速流水线制作与自动连刷状态机。

支持两种起步模式：
- ``in_game``：关内（Step 1 / Step 2 / 选关页 / 结算页）直接接管；
- ``navigate``：从大世界走 Esc 菜单 → 城中动向 → 万能事务 → 咖啡工坊 → 快速移动 → [F]。

安全铁律：
- 全程支持 F8 急停（通过 BotContext.check_stop / grab / sleep）；
- 严禁点击右上角「空闲行程」旁的 ``+`` 号购买票券；
- 结算页若关闭领奖或余量 < 单次消耗，强制点击「跳过」并安全收尾。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from svhp.capture import BlackFrameError
from svhp.config import DATA_DIR
from svhp.engine import BotContext, TaskTimeoutError
from svhp.tasks.nav import click_menu_entry, detect_page, ensure_menu_page1, open_menu
from svhp.vision import MatchResult, find_text

from .config import MAX_CLEAR_ALL_ROUNDS, CoffeeConfig, load_coffee_config
from .vision import (
    DEFAULT_LAYOUT,
    CoffeeLayout,
    ShelfLibrary,
    detect_coffee_page,
    detect_coffee_qte,
    extract_active_order_slots,
    find_fallback_unlocked_stage,
    find_next_daily_stage,
    find_stage_entry,
    is_peak_mode_locked,
    is_shelf_slot_selected,
    is_stage_tab_selected,
    match_order_slots,
    parse_claim_cost,
    parse_revenue,
    parse_ticket_count,
)

log = logging.getLogger("svhp")


@dataclass
class CoffeeStats:
    """单次运行战报统计。"""

    cups_served: int = 0
    rounds_done: int = 0
    claims_done: int = 0
    skips_done: int = 0
    early_exits: int = 0
    step_resets: int = 0
    last_tickets: int | None = None
    last_cost: int | None = None
    stop_reason: str = ""


def _click_ref_point(
    ctx: BotContext,
    x: int,
    y: int,
    *,
    cooldown_s: float,
    hold_s: float = 0.06,
) -> tuple[int, int]:
    """按 1920×1080 参考画布像素坐标点击并映射回真实屏幕（使用稳健的按下时长防止游戏吞点击）。"""
    frame = ctx.last_frame or ctx.grab()
    sx, sy = frame.transform.ref_to_screen(x, y)
    ctx._guard_live_input()
    mode = "演练" if ctx.dry_run else "实机"
    log.info("[%s] 咖啡点击 ref=(%d, %d) -> screen=(%d, %d)", mode, x, y, sx, sy)
    ctx.input.click(sx, sy, button="left", hold_s=hold_s)
    if cooldown_s > 0 and not ctx.dry_run:
        ctx.sleep(cooldown_s)
    return sx, sy


def _find_button(
    ctx: BotContext,
    frame,
    targets: list[str],
    roi,
    *,
    min_confidence: float = 0.65,
) -> MatchResult | None:
    lines = ctx.read_ocr(frame, roi=roi)
    return find_text(lines, targets, min_confidence=min_confidence)


_ROI_MAP_TELEPORT = (0.68, 0.84, 0.99, 0.98)
_ROI_WORLD_HUD_BR = (0.86, 0.78, 0.99, 0.99)
_ROI_WORLD_BEACON = (0.28, 0.16, 0.72, 0.64)
_ROI_WORLD_INTERACT = (0.44, 0.44, 0.72, 0.62)
_ROI_ACTIVITY_LEFT = (0.02, 0.15, 0.36, 0.90)
_WORLD_HUD_WORDS = ("功能轮盘", "奔跑", "冲刺", "缓行", "跳跃", "抓取", "观察")


def _is_world_hud(ctx: BotContext, frame) -> bool:
    """兼容室外与室内（咖啡馆内为「抓取/观察/奔跑/功能轮盘」）的大世界 HUD 轻量判定。"""
    lines = ctx.read_ocr(frame, roi=_ROI_WORLD_HUD_BR)
    hits = sum(1 for w in _WORLD_HUD_WORDS if find_text(lines, [w], min_confidence=0.65) is not None)
    if hits >= 2:
        return True
    return detect_page(frame.image, ctx.ocr).page == "hud"


def _is_coffee_stage_fast(ctx: BotContext, frame, layout: CoffeeLayout) -> bool:
    """传送落地热路径快速检测是否已进入咖啡工坊选关页（仅 1 次顶栏小 ROI OCR，避免大世界每帧扫 8 个 ROI 卡顿 4 秒）。"""
    tabs = ctx.read_ocr(frame, roi=layout.roi_stage_tabs)
    if find_text(tabs, ["日常营业", "峰值营业"], min_confidence=0.65) is None:
        return False
    return detect_coffee_page(frame.image, ctx.ocr, layout=layout).page != "unknown"


def _open_menu_from_world(ctx: BotContext) -> None:
    """从室外或室内大世界 HUD 打开 Esc 菜单（室内 HUD 如咖啡馆不支持 nav.detect_page 的「冲刺/跳跃」词条，由本函数补全）。"""
    frame = ctx.grab()
    nav_state = detect_page(frame.image, ctx.ocr)
    if nav_state.page == "menu":
        return
    if nav_state.page == "hud":
        open_menu(ctx)
        return
    if _is_world_hud(ctx, frame):
        if ctx.dry_run:
            ctx.press("esc")
            return
        for i in range(3):
            if i > 0:
                ctx.wait_foreground(timeout_s=4.0)
            ctx.press("esc")
            try:
                ctx.wait_for(
                    lambda f: r if (r := detect_page(f.image, ctx.ocr)).page == "menu" else None,
                    timeout_s=5.0 if i < 2 else 8.0,
                    poll_s=0.35,
                    desc="Esc 菜单页",
                )
                return
            except TaskTimeoutError:
                if i == 2:
                    raise
        return
    open_menu(ctx)


def _wait_enter_coffee_after_teleport(
    ctx: BotContext,
    layout: CoffeeLayout,
    *,
    timeout_s: float = 40.0,
    interact_interval_s: float = 0.65,
    walk_step_s: float = 0.70,
) -> None:
    """点击「快速移动」后等待传送落地，回到大世界 HUD（兼容室内咖啡馆）后小步向前靠近柜台并按 F 进入。"""
    deadline = ctx._clock() + max(4.0, float(timeout_s))
    last_interact_t = -1e9
    saw_hud = False
    walk_steps = 0
    f_presses = 0
    while True:
        ctx.check_stop()
        try:
            frame = ctx.grab()
        except BlackFrameError:
            if ctx._clock() >= deadline:
                raise TaskTimeoutError(f"咖啡工坊快速移动传送超时（持续黑屏过场 {timeout_s:.1f}s）")
            ctx.sleep(0.35)
            continue

        if _is_coffee_stage_fast(ctx, frame, layout):
            return

        now = ctx._clock()
        if _is_world_hud(ctx, frame):
            saw_hud = True
            if now - last_interact_t >= interact_interval_s:
                # 若交互区已经弹出「[F] 咖啡工坊」，直接按 F 进本无需再走；否则先试按一次 F，之后每拍向前走一步靠近柜台再按 F
                interact_ready = (
                    ctx.find_text(["咖啡工坊"], frame=frame, roi=_ROI_WORLD_INTERACT, min_confidence=0.65) is not None
                )
                if f_presses > 0 and not interact_ready:
                    beacon = ctx.find_text(["咖啡工坊", "咖啡"], frame=frame, roi=_ROI_WORLD_BEACON, min_confidence=0.60)
                    if beacon is not None:
                        nx = beacon.center[0] / float(max(1, frame.image.shape[1]))
                        if nx < 0.40:
                            ctx.hold_key("a", 0.22, cooldown_s=0.05)
                        elif nx > 0.60:
                            ctx.hold_key("d", 0.22, cooldown_s=0.05)
                    ctx.hold_key("w", walk_step_s, cooldown_s=0.08)
                    walk_steps += 1
                ctx.press("f", cooldown_s=0.35)
                f_presses += 1
                last_interact_t = ctx._clock()

        if now >= deadline:
            reason = (
                f"已传送回大世界 HUD，前进 {walk_steps} 步、按 F {f_presses} 次后仍未进入咖啡工坊界面"
                if saw_hud
                else "未检测到传送落地（HUD）或咖啡工坊界面"
            )
            raise TaskTimeoutError(f"自动导航进入咖啡工坊超时（{timeout_s:.1f}s）：{reason}")
        ctx.sleep(0.30)


def _navigate_to_stage_select(ctx: BotContext, layout: CoffeeLayout, timeout_s: float) -> None:
    """从大世界 HUD（室外/室内咖啡馆门口）、Esc 菜单或导航中途页自动导航至咖啡工坊选关页。"""
    log.info("咖啡工坊：开始大世界自动导航进本")
    frame = ctx.grab()

    # 1) 防呆：若当前已在咖啡工坊选关页/制作局内/结算页，直接接管，不再强开菜单报错
    cur_status = detect_coffee_page(frame.image, ctx.ocr, layout=layout)
    if cur_status.page != "unknown":
        log.info("咖啡工坊：当前已处于 %s（%s），跳过大世界导航直接接管", cur_status.page, cur_status.reason)
        return

    # 2) 重试/中途场景：若画面已停在大地图侧栏带「快速移动」按钮页，直接接管传送
    tp_direct = ctx.find_text(["快速移动", "传送"], frame=frame, roi=_ROI_MAP_TELEPORT, min_confidence=0.65)
    if tp_direct is not None:
        ctx.click_match(tp_direct, frame, cooldown_s=0.6 if not ctx.dry_run else 0.0)
        if ctx.dry_run:
            ctx.press("f", cooldown_s=0.0)
            return
        _wait_enter_coffee_after_teleport(ctx, layout, timeout_s=max(40.0, float(timeout_s)))
        return

    # 3) 大世界 HUD 场景：若人已经站在咖啡工坊柜台前（画面中央可见 3D 浮标/交互提示「咖啡工坊」），
    #    直接就地向前走近按 F 进本，绝不把大世界 3D 浮标误当成活动列表按钮点击！
    in_world_hud = _is_world_hud(ctx, frame)
    if in_world_hud:
        nearby_beacon = ctx.find_text(["咖啡工坊"], frame=frame, roi=_ROI_WORLD_BEACON, min_confidence=0.65)
        if nearby_beacon is not None:
            log.info("咖啡工坊：检测到已身处咖啡馆柜台前，直接走近按 F 进本（免重新传送）")
            if ctx.dry_run:
                ctx.press("f", cooldown_s=0.0)
                return
            _wait_enter_coffee_after_teleport(ctx, layout, timeout_s=max(40.0, float(timeout_s)))
            return

    # 4) 非大世界 HUD 的中途菜单/活动列表页衔接（严格限定在左侧活动列表区查「咖啡工坊」，避免误点 3D 场景文字）
    coffee_direct = (
        None
        if in_world_hud
        else ctx.find_text(["咖啡工坊"], frame=frame, roi=_ROI_ACTIVITY_LEFT, min_confidence=0.70)
    )
    affairs_direct = None if in_world_hud else ctx.find_text(["万能事务"], frame=frame, min_confidence=0.70)
    if coffee_direct is not None and not ctx.dry_run:
        log.info("咖啡工坊：检测到已停在活动列表页，直接点击左侧「咖啡工坊」继续导航")
        ctx.click_match(coffee_direct)
    elif affairs_direct is not None and not ctx.dry_run:
        log.info("咖啡工坊：检测到已停在「城中动向」页，直接点击「万能事务」继续导航")
        ctx.click_match(affairs_direct)
        _, coffee_entry = ctx.wait_for(
            lambda f: ctx.find_text(["咖啡工坊"], frame=f, roi=_ROI_ACTIVITY_LEFT, min_confidence=0.70)
            or ctx.find_text(["咖啡工坊"], frame=f, min_confidence=0.70),
            timeout_s=timeout_s,
            poll_s=0.35,
            desc="咖啡工坊入口",
        )
        ctx.click_match(coffee_entry)
    else:
        _open_menu_from_world(ctx)
        if ctx.dry_run:
            ctx.press("f", cooldown_s=0.0)
            return

        ensure_menu_page1(ctx)
        click_menu_entry(ctx, "城中动向")

        def _find_affairs(f):
            return ctx.find_text(["万能事务"], frame=f, roi=_ROI_ACTIVITY_LEFT, min_confidence=0.70) or ctx.find_text(
                ["万能事务"], frame=f, min_confidence=0.70
            )

        try:
            _, entry = ctx.wait_for(
                _find_affairs,
                timeout_s=min(5.0, float(timeout_s)),
                poll_s=0.35,
                desc="万能事务页签",
            )
        except TaskTimeoutError:
            if detect_page(ctx.grab().image, ctx.ocr).page == "menu":
                log.info("咖啡工坊：点击「城中动向」后仍停在 Esc 菜单，补点一次「城中动向」...")
                ensure_menu_page1(ctx)
                click_menu_entry(ctx, "城中动向")
            _, entry = ctx.wait_for(
                _find_affairs,
                timeout_s=timeout_s,
                poll_s=0.35,
                desc="万能事务页签",
            )
        ctx.click_match(entry)

        _, coffee_entry = ctx.wait_for(
            lambda f: ctx.find_text(["咖啡工坊"], frame=f, roi=_ROI_ACTIVITY_LEFT, min_confidence=0.70)
            or ctx.find_text(["咖啡工坊"], frame=f, min_confidence=0.70),
            timeout_s=timeout_s,
            poll_s=0.35,
            desc="咖啡工坊入口",
        )
        ctx.click_match(coffee_entry)

    _, tp_btn = ctx.wait_for(
        lambda f: ctx.find_text(["快速移动", "传送"], frame=f, roi=_ROI_MAP_TELEPORT, min_confidence=0.65)
        or ctx.find_text(["快速移动", "传送"], frame=f, min_confidence=0.70),
        timeout_s=timeout_s,
        poll_s=0.35,
        desc="快速移动按钮",
    )
    ctx.click_match(tp_btn)
    _wait_enter_coffee_after_teleport(ctx, layout, timeout_s=max(40.0, float(timeout_s)))


def _handle_stage_select(
    ctx: BotContext,
    frame,
    cfg: CoffeeConfig,
    layout: CoffeeLayout,
    stats: CoffeeStats,
) -> str:
    """处理选关页：切换营业模式、日常自动选中最新已解锁新关（或指定关卡）、检测峰值未解锁并点击「开始制作」。

    返回值：``"started"`` | ``"locked_stop"`` | ``"wait"``。
    """
    # 实机进入选关页时稍等 0.85s，确保左栏关卡列表淡入与新关解锁动画彻底落稳后再扫描，
    # 彻底防止在淡入半成品帧里误选前两关（「小杯、中杯、大杯？」）！
    if not ctx.dry_run:
        ctx.sleep(0.85)
        frame = ctx.grab()

    ticket_info = parse_ticket_count(frame.image, ctx.ocr, layout=layout)
    if ticket_info is not None:
        stats.last_tickets = ticket_info[0]
        log.info("咖啡工坊：当前空闲行程 %d/%d", ticket_info[0], ticket_info[1])
        if cfg.clear_all_tickets and (
            ticket_info[0] <= 0
            or (stats.last_cost is not None and ticket_info[0] < stats.last_cost)
        ):
            stats.stop_reason = f"余下空闲行程已清理完毕（剩余 {ticket_info[0]}）"
            log.info("咖啡工坊：%s", stats.stop_reason)
            return "locked_stop"

    # 切换顶栏：日常营业 / 峰值营业（若目标页签已处于亮白激活态则跳过多余点击）
    tab_hit = _find_button(ctx, frame, [cfg.tab], layout.roi_stage_tabs, min_confidence=0.65)
    if tab_hit is not None and not is_stage_tab_selected(frame.image, tab_hit):
        ctx.click_match(tab_hit, frame, cooldown_s=0.65 if not ctx.dry_run else 0.0)
        if not ctx.dry_run:
            frame = ctx.grab()

    # 峰值营业未解锁防呆（右下角为红底「需要通关经典模式」）
    if cfg.tab == "峰值营业" and is_peak_mode_locked(frame.image, ctx.ocr, layout=layout):
        stats.stop_reason = "峰值营业尚未解锁（需先通关全部日常营业关卡）"
        log.warning("咖啡工坊：%s", stats.stop_reason)
        return "locked_stop"

    # 若指定了目标关卡名则在左栏容错匹配并检查是否已解锁；
    # 若为「日常营业」且开启自动推新关，则精准选择 0 星未通关新关（其次未满 3 星关），
    # 全部日常关卡已 3 星满星时直接告知可前往峰值营业，绝不再反复重刷第 2 关！
    if cfg.stage_name:
        stage_hit, unlocked = find_stage_entry(frame.image, ctx.ocr, cfg.stage_name, layout=layout)
        if stage_hit is not None and unlocked:
            log.info("咖啡工坊：选定目标关卡「%s」", stage_hit.label)
            ctx.click_match(stage_hit, frame, cooldown_s=0.35 if not ctx.dry_run else 0.0)
            if not ctx.dry_run:
                frame = ctx.grab()
        elif stage_hit is not None and not unlocked:
            log.warning("咖啡工坊：目标关卡「%s」尚未解锁（灰色带锁），保持/回退挑战已解锁关卡", stage_hit.label)
        else:
            log.warning("咖啡工坊：左栏未找到关卡「%s」，将直接挑战当前已解锁关卡", cfg.stage_name)
    elif cfg.tab == "日常营业" and cfg.auto_advance_stage:
        next_stage, all_3star = find_next_daily_stage(frame.image, ctx.ocr, layout=layout)
        if all_3star and stats.rounds_done > 0 and not cfg.fast_clear:
            stats.stop_reason = "日常营业全部关卡均已 3 星通关，峰值营业已解锁"
            log.info("咖啡工坊：%s", stats.stop_reason)
            return "locked_stop"
        if next_stage is not None:
            log.info("咖啡工坊：日常自动推关，选中目标关卡「%s」", next_stage.label)
            ctx.click_match(next_stage, frame, cooldown_s=0.45 if not ctx.dry_run else 0.0)
            if not ctx.dry_run:
                frame = ctx.grab()

    start_hit = _find_button(ctx, frame, ["开始制作"], layout.roi_stage_start, min_confidence=0.65)
    if start_hit is None:
        # 防呆：当前可能误停在未解锁灰色关卡导致右侧为「需要通关前置关卡」，自动切换至左栏最高已解锁关卡
        fallback = find_fallback_unlocked_stage(frame.image, ctx.ocr, layout=layout)
        if fallback is not None:
            log.info("咖啡工坊：当前关卡不可制作，自动切换至已解锁关卡「%s」", fallback.label)
            ctx.click_match(fallback, frame, cooldown_s=0.35 if not ctx.dry_run else 0.0)
            if not ctx.dry_run:
                frame = ctx.grab()
                start_hit = _find_button(ctx, frame, ["开始制作"], layout.roi_stage_start, min_confidence=0.65)
    if start_hit is None:
        return "wait"
    ctx.click_match(start_hit, frame, cooldown_s=0.40 if not ctx.dry_run else 0.0)
    return "started"


def _handle_claim_result(
    ctx: BotContext,
    frame,
    cfg: CoffeeConfig,
    layout: CoffeeLayout,
    stats: CoffeeStats,
) -> str:
    """处理「营业完成」领奖页，严格执行票券安全保护（严禁点 + 号购买）。"""
    ticket_info = parse_ticket_count(frame.image, ctx.ocr, layout=layout)
    cost = parse_claim_cost(frame.image, ctx.ocr, layout=layout)
    # 实机刚从战报页切入领奖页时，「消耗: N」或票券数字可能晚 0.2~1.0s 淡入，最多等待重抓 2 帧再判
    if cfg.claim_reward and not ctx.dry_run and (ticket_info is None or cost is None):
        for _ in range(2):
            ctx.sleep(0.55)
            frame = ctx.grab()
            if ticket_info is None:
                ticket_info = parse_ticket_count(frame.image, ctx.ocr, layout=layout)
            if cost is None:
                cost = parse_claim_cost(frame.image, ctx.ocr, layout=layout)
            if ticket_info is not None and cost is not None:
                break

    tickets = ticket_info[0] if ticket_info is not None else stats.last_tickets
    if ticket_info is not None:
        stats.last_tickets = ticket_info[0]
    if cost is not None:
        stats.last_cost = cost

    can_claim = (
        cfg.claim_reward
        and tickets is not None
        and cost is not None
        and tickets >= cost
    )

    if can_claim:
        claim_hit = _find_button(ctx, frame, ["领取奖励", "领取"], layout.roi_claim_buttons, min_confidence=0.65)
        if claim_hit is not None:
            log.info("咖啡工坊：空闲行程充足（%d >= %d），点击「领取奖励」", tickets, cost)
            ctx.click_match(claim_hit, frame, cooldown_s=0.65 if not ctx.dry_run else 0.0)
            stats.claims_done += 1
            stats.last_tickets = max(0, int(tickets) - int(cost))
            return "claimed"

    # 不领奖 / 余量不足 / 票券或消耗未识别出 -> 一律强制点「跳过」
    if cfg.claim_reward and not can_claim:
        log.warning(
            "咖啡工坊：安全保护触发（tickets=%s, cost=%s），强制点击「跳过」且绝不点击 + 号",
            tickets,
            cost,
        )
    skip_hit = _find_button(ctx, frame, ["跳过并退出", "跳过"], layout.roi_claim_buttons, min_confidence=0.65)
    if skip_hit is None:
        # 兼容单屏结算（无跳过按钮但有退出/重新挑战）：避免异常中止，交由上层按结果页处理
        exit_hit = _find_button(ctx, frame, ["退出"], layout.roi_claim_buttons, min_confidence=0.65)
        if exit_hit is not None:
            return "fallback_post"
        if not ctx.dry_run:
            # 实机按钮淡入稍慢时温和等待下一帧重试，避免过早抛异常中止
            log.info("咖啡工坊：营业完成页按钮尚未完全淡入，稍候重试识别")
            ctx.sleep(0.45)
            return "wait"
        raise RuntimeError("营业完成页未识别到「跳过」按钮，已安全中止（绝不盲点 + 号）")
    ctx.click_match(skip_hit, frame, cooldown_s=0.55 if not ctx.dry_run else 0.0)
    stats.skips_done += 1
    return "skipped"


def _handle_post_result(
    ctx: BotContext,
    frame,
    cfg: CoffeeConfig,
    layout: CoffeeLayout,
    stats: CoffeeStats,
    *,
    already_counted_round: bool = False,
) -> str:
    """处理结果页：根据连刷轮数与剩余票券决定「重新挑战」还是「退出」。"""
    if not already_counted_round:
        stats.rounds_done += 1

    # 读一次右上角最新票券余量（若页面仍显示）
    ticket_info = parse_ticket_count(frame.image, ctx.ocr, layout=layout)
    if ticket_info is not None:
        stats.last_tickets = ticket_info[0]

    target_rounds = MAX_CLEAR_ALL_ROUNDS if cfg.clear_all_tickets else cfg.max_rounds
    tickets_ok = (
        not cfg.claim_reward
        or stats.last_tickets is None
        or (
            stats.last_tickets > 0
            and (stats.last_cost is None or stats.last_tickets >= stats.last_cost)
        )
    )
    should_continue = stats.rounds_done < target_rounds and tickets_ok

    if should_continue:
        round_hint = (
            f"第 {stats.rounds_done} 轮（清完空闲行程模式，剩余约 {stats.last_tickets}）"
            if cfg.clear_all_tickets
            else f"第 {stats.rounds_done}/{cfg.max_rounds} 轮"
        )
        # 仅在未指定固定关卡的日常自动推新关模式下才点「退出」回选关页冲下一关；
        # 若指定了速刷关卡（如第 5 关/第 7 关）或关闭推关，直接「重新挑战」省去选关切图耗时！
        if cfg.tab == "日常营业" and cfg.auto_advance_stage and not cfg.stage_name:
            exit_hit = _find_button(ctx, frame, ["退出"], layout.roi_post_buttons, min_confidence=0.65)
            if exit_hit is not None:
                log.info("咖啡工坊：已完成%s，日常自动推关返回选关页挑战下一新关卡", round_hint)
                ctx.click_match(exit_hit, frame, cooldown_s=0.65 if not ctx.dry_run else 0.0)
                return "next_stage"
        retry_hit = _find_button(ctx, frame, ["重新挑战", "再次挑战"], layout.roi_post_buttons, min_confidence=0.65)
        if retry_hit is not None:
            log.info("咖啡工坊：已完成%s，点击「重新挑战」连刷", round_hint)
            ctx.click_match(retry_hit, frame, cooldown_s=0.65 if not ctx.dry_run else 0.0)
            return "retry"

    if not tickets_ok:
        if cfg.clear_all_tickets:
            stats.stop_reason = f"余下空闲行程已清理完毕（剩余 {stats.last_tickets} < 消耗 {stats.last_cost}）"
        else:
            stats.stop_reason = f"空闲行程不足（剩余 {stats.last_tickets} < 消耗 {stats.last_cost}）"
        log.info("咖啡工坊：%s，点击「退出」安全收尾", stats.stop_reason)
    else:
        stats.stop_reason = f"已完成目标 {stats.rounds_done} 轮"

    exit_hit = _find_button(ctx, frame, ["退出"], layout.roi_post_buttons, min_confidence=0.65)
    if exit_hit is not None:
        ctx.click_match(exit_hit, frame, cooldown_s=0.45 if not ctx.dry_run else 0.0)
    return "exit"


def _handle_qte(
    ctx: BotContext,
    initial_frame,
    layout: CoffeeLayout,
    *,
    max_duration_s: float = 20.0,
    poll_s: float = 0.04,
) -> bool:
    """处理咖啡工坊 Step 3/4 竖直 QTE 操作条（如牛奶打发）：高频纯像素追踪指针与亮金靶区，按住/松开 Space 稳控居中。

    - 屏幕 y 越小越靠上：当 pointer_y > target_center_y - 4（指针在目标下方）按住 Space 托起；
      当 pointer_y < target_center_y - 16（指针偏上）松开 Space 自然回落；
    - 全程支持 F8 急停并在 finally 中强制释放 Space 绝不卡键。
    """
    log.info("咖啡工坊：检测到 QTE 环节（牛奶打发/萃取），启动高频 Space 闭环控条")
    if ctx.dry_run:
        ctx.press("space", hold_s=0.35, cooldown_s=0.0)
        return True

    deadline = ctx._clock() + max(2.0, float(max_duration_s))
    holding = False
    missing_streak = 0
    frame = initial_frame
    try:
        while ctx._clock() < deadline:
            ctx.check_stop()
            reading = detect_coffee_qte(frame.image, layout=layout)
            if reading is None:
                missing_streak += 1
                if missing_streak >= 3:
                    log.info("咖啡工坊：QTE 轨道已结束，切回主流程")
                    return True
                if holding:
                    ctx.input.key_up("space")
                    holding = False
                ctx.sleep(poll_s)
                frame = ctx.grab()
                continue

            missing_streak = 0
            py = reading.pointer_y
            ty = reading.target_center_y
            if py is None:
                # 指针暂未检出时，温和点按防掉底
                want_hold = not holding
            elif py > ty - 4:
                # 指针在亮金核心下方（或刚进下沿）-> 按住 Space 向上推
                want_hold = True
            elif py < ty - 16:
                # 指针冲到亮金核心上方 -> 松开 Space 自然下落
                want_hold = False
            else:
                want_hold = holding

            if want_hold and not holding:
                ctx._guard_live_input()
                ctx.input.key_down("space")
                holding = True
            elif not want_hold and holding:
                ctx._guard_live_input()
                ctx.input.key_up("space")
                holding = False

            ctx.sleep(poll_s)
            frame = ctx.grab()
        return False
    finally:
        if holding:
            try:
                ctx.input.key_up("space")
            except Exception:
                pass


def _click_shelf_items(
    ctx: BotContext,
    items,
    *,
    interval_s: float,
    frame_image=None,
    step_slots=(),
) -> None:
    """按人类稳健节奏点击货架目标槽位，并结合金圈选中态跳过已选格、取消误选格，杜绝来回反选死循环。"""
    delay = 0.0 if ctx.dry_run else interval_s
    target_ids = {m.item.item_id for m in items}

    # 1) 若当前画面中存在非目标格子被误点成金圈选中态，先点一次取消它
    if frame_image is not None and step_slots:
        for slot in step_slots:
            if slot.item_id not in target_ids and is_shelf_slot_selected(frame_image, slot):
                cx, cy = slot.center
                log.info("咖啡工坊：取消误选「%s」ref=(%d,%d)", slot.name, cx, cy)
                _click_ref_point(ctx, cx, cy, cooldown_s=delay)

    # 2) 按顺序点击目标槽位；若右上角金圈已点亮则跳过，绝不重复点反选
    for m in items:
        if frame_image is not None and is_shelf_slot_selected(frame_image, m.item.slot):
            log.info("咖啡工坊：「%s」已处于金圈选中态，跳过重复点击防反选", m.item.name)
            continue
        cx, cy = m.item.center
        log.info(
            "咖啡工坊：点击「%s」(score=%.3f, ref=(%d,%d))",
            m.item.name,
            m.score,
            cx,
            cy,
        )
        _click_ref_point(ctx, cx, cy, cooldown_s=delay)


def _format_summary(stats: CoffeeStats, *, dry_run: bool) -> str:
    mode = "演练" if dry_run else "实机"
    early = f" / 早退结算 {stats.early_exits} 次" if stats.early_exits > 0 else ""
    reason = f"，{stats.stop_reason}" if stats.stop_reason else ""
    return (
        f"[{mode}] 咖啡工坊完成：{stats.rounds_done} 轮 / 出杯 {stats.cups_served} 杯"
        f" / 领奖 {stats.claims_done} 次 / 跳过 {stats.skips_done} 次{early}{reason}"
    )


def run_coffee(
    ctx: BotContext,
    config: CoffeeConfig | None = None,
    *,
    layout: CoffeeLayout = DEFAULT_LAYOUT,
    library: ShelfLibrary | None = None,
    max_loops: int | None = None,
) -> str:
    """执行咖啡工坊自动制作与连刷主循环。"""
    cfg = config or CoffeeConfig()
    if cfg.clear_all_tickets and not cfg.claim_reward:
        # 清完空闲行程模式必须开启领奖扣票，防止不消耗票券无限空刷
        from dataclasses import replace

        cfg = replace(cfg, claim_reward=True)
    own_library = library is None
    lib = library if library is not None else ShelfLibrary(layout=layout)
    stats = CoffeeStats()
    target_rounds = MAX_CLEAR_ALL_ROUNDS if cfg.clear_all_tickets else int(cfg.max_rounds)
    loop_budget = int(max_loops) if max_loops is not None else max(2400, target_rounds * 1500)

    if not ctx.dry_run:
        goal_desc = "清完余下空闲行程" if cfg.clear_all_tickets else f"{cfg.max_rounds} 轮"
        log.info(
            "咖啡工坊：自动营业已启动（起步：%s，模式：%s，目标：%s），正在识别当前游戏画面...",
            "大世界自动导航 / 关内接管" if cfg.start_mode == "navigate" else "仅关内接管",
            cfg.tab,
            goal_desc,
        )
        ctx.wait_foreground(timeout_s=10.0)

    nav_attempted = False
    use_fast_clear = cfg.tab == "日常营业" and bool(cfg.fast_clear)
    fast_clear_target_cups = max(1, int(cfg.fast_clear_cups))

    # 跨步缓存：当开局第一杯还没见过 Step 2 货架时，暂存本单槽位图与已认领的 Step 1 槽位下标
    pending_order_slots = None
    pending_step1_indices: set[int] = set()
    no_order_streak = 0
    step_retry_streak = 0
    unknown_streak = 0
    unknown_since: float | None = None
    in_making = False
    round_counted_this_run = False
    # 极速清票状态：结合右上角实时营收验真统计本轮连续成功出杯数，绝不把错单/假单计入并杜绝断连击早退失败
    consecutive_ok_cups = 0
    last_revenue: int | None = None
    cup_submitted = False
    early_exit_pending = False
    # 贴近人类手速的稳健点击节奏（至少 180ms 间隔，防止 60fps 游戏 UI 吞掉连续两次点击）
    human_click_interval = max(0.18, float(cfg.click_interval_s))
    round_deadline = ctx._clock() + max(5.0, float(cfg.round_timeout_s))
    unknown_max_wait_s = min(35.0, max(25.0, float(cfg.nav_timeout_s)))

    def _extend_round_deadline(min_remain_s: float = 90.0) -> None:
        nonlocal round_deadline
        round_deadline = max(round_deadline, ctx._clock() + max(5.0, float(min_remain_s)))

    for _ in range(max(1, loop_budget)):
        ctx.check_stop()
        try:
            frame = ctx.grab()
        except BlackFrameError:
            # 切图/开局/进结算的短暂黑屏加载动画，耐心等待恢复，绝不直接中断
            if ctx._clock() >= round_deadline:
                raise TaskTimeoutError("咖啡工坊持续黑屏加载超时，已安全停止")
            ctx.sleep(0.35 if not ctx.dry_run else 0.0)
            continue
        status = detect_coffee_page(frame.image, ctx.ocr, layout=layout, fast_making=in_making)
        page = status.page

        if page != "unknown":
            unknown_streak = 0
            unknown_since = None

        if page == "unknown" and cfg.start_mode == "navigate" and not nav_attempted:
            nav_attempted = True
            _navigate_to_stage_select(ctx, layout, cfg.nav_timeout_s)
            if ctx.dry_run:
                return "[演练] 已规划从大世界自动导航至咖啡工坊选关页"
            round_deadline = ctx._clock() + max(5.0, float(cfg.round_timeout_s))
            continue

        if page == "stage_select":
            in_making = False
            unknown_streak = 0
            pending_order_slots = None
            pending_step1_indices.clear()
            consecutive_ok_cups = 0
            last_revenue = None
            cup_submitted = False
            early_exit_pending = False
            # 硬守卫：无论结算页是否跳过 post_result 直接回到选关页，一旦已完成目标轮数立即停止，绝不无限连刷！
            if stats.rounds_done >= target_rounds:
                stats.stop_reason = f"已完成目标 {stats.rounds_done} 轮"
                log.info("咖啡工坊：%s，安全停止", stats.stop_reason)
                break
            if (
                cfg.claim_reward
                and stats.last_tickets is not None
                and (
                    stats.last_tickets <= 0
                    or (stats.last_cost is not None and stats.last_tickets < stats.last_cost)
                )
            ):
                if cfg.clear_all_tickets:
                    stats.stop_reason = f"余下空闲行程已清理完毕（剩余 {stats.last_tickets} < 消耗 {stats.last_cost}）"
                else:
                    stats.stop_reason = f"空闲行程不足（剩余 {stats.last_tickets} < 消耗 {stats.last_cost}）"
                log.info("咖啡工坊：%s，安全停止", stats.stop_reason)
                break
            round_counted_this_run = False
            if own_library:
                lib.items.clear()
                lib.locked_ids.clear()
            stage_act = _handle_stage_select(ctx, frame, cfg, layout, stats)
            if stage_act == "started":
                round_deadline = ctx._clock() + max(5.0, float(cfg.round_timeout_s))
                if ctx.dry_run:
                    stats.stop_reason = "已规划点击开始制作"
                    break
            elif stage_act == "locked_stop":
                break
            else:
                ctx.sleep(0.25)
            continue

        if page == "step1":
            round_counted_this_run = False
            unknown_streak = 0
            just_returned_from_cup = False
            settled_after_cup = False
            # 上一杯已提交并重新回到 Step 1 -> 通过右上角实时营收验真本杯是否真正做对计分（防错单断连击早退失败）
            if cup_submitted:
                cup_submitted = False
                just_returned_from_cup = True
                cur_rev = parse_revenue(frame.image, ctx.ocr, layout=layout)
                if (
                    cur_rev is not None
                    and last_revenue is not None
                    and cur_rev <= last_revenue
                    and not ctx.dry_run
                ):
                    # 刚出杯时右上角营收数字可能晚 ~0.25s 跳变，宽容等待重读 1 帧再下结论
                    ctx.sleep(0.30)
                    frame = ctx.grab()
                    settled_after_cup = True
                    cur_rev = parse_revenue(frame.image, ctx.ocr, layout=layout)
                if cur_rev is not None:
                    prev_rev = last_revenue if last_revenue is not None else 0
                    if cur_rev > prev_rev:
                        consecutive_ok_cups += 1
                        last_revenue = cur_rev
                        log.info(
                            "咖啡工坊：本轮第 %d 杯出杯成功！当前营收 %d (+%d)",
                            consecutive_ok_cups,
                            cur_rev,
                            cur_rev - prev_rev,
                        )
                    else:
                        consecutive_ok_cups = 0
                        last_revenue = cur_rev
                        if own_library:
                            # 若因开局入场淡入帧截糊货架模板导致连续错单，立即清空触发静止清晰帧自愈重校准
                            lib.items.clear()
                            lib.locked_ids.clear()
                        log.warning(
                            "咖啡工坊：出杯后营收未上涨（仍为 %d），疑似错单导致连击中断，连续成功杯数重置为 0",
                            cur_rev,
                        )
                else:
                    consecutive_ok_cups += 1
                    log.info("咖啡工坊：本轮已完整出杯 %d 杯", consecutive_ok_cups)
            elif last_revenue is None:
                init_rev = parse_revenue(frame.image, ctx.ocr, layout=layout)
                if init_rev is not None:
                    last_revenue = init_rev

            # 极速清票早退机制：日常营业连续成功完成目标杯数（默认 5 杯达成 1 星），
            # 或第 7 关「理论与实践」累计营收已达 1000（达成目标 1）时，立即按 Esc 呼出暂停菜单提前退出结算
            revenue_goal_met = (
                cfg.stage_name == "理论与实践"
                and last_revenue is not None
                and last_revenue >= 1000
            )
            if use_fast_clear and (
                early_exit_pending
                or consecutive_ok_cups >= fast_clear_target_cups
                or revenue_goal_met
            ):
                early_exit_pending = True
                in_making = False
                pending_order_slots = None
                pending_step1_indices.clear()
                reason_tag = (
                    f"营收已达 {last_revenue} ≥ 1000"
                    if revenue_goal_met and consecutive_ok_cups < fast_clear_target_cups
                    else f"已连续成功 {consecutive_ok_cups}/{fast_clear_target_cups} 杯（营收 {last_revenue if last_revenue is not None else '未知'}）"
                )
                log.info("咖啡工坊：极速清票%s，按 Esc 呼出暂停菜单提前退出结算", reason_tag)
                ctx.press("esc", cooldown_s=0.45 if not ctx.dry_run else 0.0)
                continue

            # 刚出完杯回到 Step 1 时，已完成点赞卡正在向上滑出、下一张新订单卡正在上滑归位（约 0.3s）；
            # 若此前未睡过防抖，稍等 0.35s 重抓一帧待订单卡片彻底落稳再匹配，彻底杜绝滑入半截认错咖啡豆断连击！
            if just_returned_from_cup and not settled_after_cup and not ctx.dry_run:
                ctx.sleep(0.35)
                frame = ctx.grab()

            in_making = True

            # 刚出完杯回到 Step 1 时顶部卡常在播「This is delicious!」点赞动画，启用完整过滤（白瓷杯视觉 + 模糊 OCR）；
            # 其余帧也内置 0ms 白瓷杯拦截，彻底防止把点赞成品杯误认成果香豆送错单断连击
            active = extract_active_order_slots(
                frame.image,
                ctx.ocr if just_returned_from_cup else None,
                layout=layout,
                check_completed=just_returned_from_cup,
            )
            if active is None:
                no_order_streak += 1
                if no_order_streak >= 15:
                    log.info("咖啡工坊：连续未检测到有效顾客订单，等待过渡动画结束或结算")
                    no_order_streak = 0
                ctx.sleep(0.05 if not ctx.dry_run else 0.0)
                continue
            no_order_streak = 0

            # 仅在真实顾客订单已经出现后才执行 Step 1 货架自校准，彻底杜绝开局入场淡入/滑入半成品帧把模板截糊锁死整局！
            if not lib.has_step1:
                if own_library and not ctx.dry_run:
                    ctx.sleep(0.25)
                    frame = ctx.grab()
                    refreshed = extract_active_order_slots(
                        frame.image,
                        ctx.ocr if just_returned_from_cup else None,
                        layout=layout,
                        check_completed=just_returned_from_cup,
                    )
                    if refreshed is not None:
                        active = refreshed
                calibrated = lib.calibrate_step1(frame.image)
                log.info("咖啡工坊：已完成 Step 1 货架自校准（%d 槽位）", len(calibrated))

            if lib.has_step2:
                parsed = match_order_slots(active, lib, min_score=cfg.min_match_score)
                s1_items = parsed.step1_items
            else:
                # 开局第一杯尚未见过 Step 2 货架：使用正常阈值（玻璃杯在暗底实测 ~0.64），确保豆子与杯型同步选中
                parsed_s1 = match_order_slots(active, lib, min_score=cfg.min_match_score, step_filter=1)
                s1_items = parsed_s1.step1_items

            # 若顶部卡未匹配到有效原料，或仅命中单个低置信度咖啡豆（<0.80，常见于已完成点赞卡成品咖啡杯残留），
            # 强制走 OCR 跳过已完成过渡卡并读取下一张真实订单
            has_bean = any(m.item.slot.category == "bean" for m in s1_items)
            has_cup = any(m.item.slot.category == "cup" for m in s1_items)
            suspect_completed = (
                not (has_bean or has_cup)
                or (len(s1_items) == 1 and has_bean and s1_items[0].score < 0.80)
            )
            if suspect_completed and not just_returned_from_cup:
                active_ocr = extract_active_order_slots(frame.image, ctx.ocr, layout=layout, check_completed=True)
                if active_ocr is not None and active_ocr.card_index != active.card_index:
                    active = active_ocr
                    parsed_retry = match_order_slots(
                        active,
                        lib,
                        min_score=cfg.min_match_score,
                        step_filter=None if lib.has_step2 else 1,
                    )
                    s1_items = parsed_retry.step1_items
                    has_bean = any(m.item.slot.category == "bean" for m in s1_items)
                    has_cup = any(m.item.slot.category == "cup" for m in s1_items)
                elif active_ocr is None:
                    # 顶部卡已确认为已完成点赞卡且暂无下一单滑入，等待过渡结束，绝不拿已完成卡盲点
                    s1_items = ()

            # 防呆：若当前帧仍未识别出任何 Step 1 原料（订单滑入过渡动画），等待下一帧滑稳，绝不空选盲按 Space！
            if not s1_items:
                no_order_streak += 1
                ctx.sleep((0.15 if no_order_streak >= 5 else 0.06) if not ctx.dry_run else 0.0)
                continue

            pending_order_slots = active
            pending_step1_indices = {m.slot_index for m in s1_items}

            # 严格只选订单里明确要求的原料（如峰值营业订单仅含「豆子 + 牛奶」未要求杯型时，绝不擅自多选杯型以免做错单）
            if s1_items:
                _click_shelf_items(
                    ctx,
                    s1_items,
                    interval_s=human_click_interval,
                    frame_image=frame.image,
                    step_slots=layout.step1_slots,
                )
            if not ctx.dry_run:
                ctx.sleep(0.14)
            ctx.press("space", hold_s=0.07, cooldown_s=0.0 if ctx.dry_run else 0.28)

            if not ctx.dry_run:
                # 留足翻页动画时间后极速单框确认是否顺利切至 Step 2；若仍滞留 Step 1 连续 2 次则点击左下复位圆箭头重选
                check_frame = ctx.grab()
                next_status = detect_coffee_page(check_frame.image, ctx.ocr, layout=layout, fast_making=True)
                if next_status.page == "step1":
                    step_retry_streak += 1
                    if step_retry_streak >= 2:
                        _click_ref_point(ctx, layout.reset_step_pos[0], layout.reset_step_pos[1], cooldown_s=0.22)
                        stats.step_resets += 1
                        step_retry_streak = 0
                else:
                    step_retry_streak = 0
            continue

        if page == "step2":
            in_making = True
            unknown_streak = 0
            if not lib.has_step2:
                if own_library and not ctx.dry_run:
                    # 稍等 0.22s 待 Step 2 货架彻底淡入落稳再自校准，避免半透明动画帧污染模板
                    ctx.sleep(0.22)
                    frame = ctx.grab()
                calibrated = lib.calibrate_step2(frame.image)
                log.info("咖啡工坊：已完成 Step 2 货架自校准（%d 槽位）", len(calibrated))

            # 优先使用 Step 1 暂存的订单槽位补做完整匹配；中途从 Step 2 接管时传 OCR 安全过滤已完成过渡单
            active = pending_order_slots or extract_active_order_slots(frame.image, ctx.ocr, layout=layout, check_completed=True)
            s2_items = ()
            if active is not None:
                parsed = match_order_slots(
                    active,
                    lib,
                    min_score=cfg.min_match_score,
                    step_filter=2 if pending_step1_indices else None,
                    exclude_slot_indices=pending_step1_indices or None,
                )
                s2_items = parsed.step2_items
                if parsed.unmatched_indices:
                    log.debug("咖啡工坊：存在未匹配槽位 %s", parsed.unmatched_indices)

            if s2_items:
                _click_shelf_items(
                    ctx,
                    s2_items,
                    interval_s=human_click_interval,
                    frame_image=frame.image,
                    step_slots=layout.step2_slots,
                )
            if not ctx.dry_run:
                ctx.sleep(0.14)
            ctx.press("space", hold_s=0.07, cooldown_s=0.0 if ctx.dry_run else 0.34)
            stats.cups_served += 1
            cup_submitted = True
            _extend_round_deadline(90.0)
            pending_order_slots = None
            pending_step1_indices.clear()
            continue

        if page == "heat_qte":
            in_making = True
            unknown_streak = 0
            pending_order_slots = None
            pending_step1_indices.clear()
            # 攻略实测：Step 3 布粉（火候控制）不精准也不会判定失败，速刷直接轻按 Space 瞬过，每杯省 3~5 秒
            if cfg.skip_heat_qte:
                log.info("咖啡工坊：检测到 Step 3 火候控制（布粉），速刷轻按 Space 瞬过")
                ctx.press("space", hold_s=0.12, cooldown_s=0.0 if ctx.dry_run else 0.55)
            else:
                log.info("咖啡工坊：检测到 Step 3 火候控制（布粉），常规蓄力后松开 Space")
                ctx.press("space", hold_s=0.65, cooldown_s=0.0 if ctx.dry_run else 0.55)
            cup_submitted = True
            _extend_round_deadline(90.0)
            continue

        if page == "qte":
            in_making = True
            unknown_streak = 0
            _handle_qte(ctx, frame, layout)
            cup_submitted = True
            _extend_round_deadline(90.0)
            pending_order_slots = None
            pending_step1_indices.clear()
            continue

        if page == "summary_banner":
            in_making = False
            unknown_streak = 0
            _extend_round_deadline(90.0)
            pending_order_slots = None
            pending_step1_indices.clear()
            consecutive_ok_cups = 0
            last_revenue = None
            cup_submitted = False
            early_exit_pending = False
            if not round_counted_this_run:
                stats.rounds_done += 1
                round_counted_this_run = True
            log.info(
                "咖啡工坊：检测到营业完成战报页（已完成第 %d/%d 轮），点击安全空白处继续",
                stats.rounds_done,
                cfg.max_rounds,
            )
            ctx.click_norm(0.50, 0.85, cooldown_s=0.65 if not ctx.dry_run else 0.0)
            continue

        if page == "claim_result":
            in_making = False
            unknown_streak = 0
            _extend_round_deadline(90.0)
            pending_order_slots = None
            pending_step1_indices.clear()
            consecutive_ok_cups = 0
            last_revenue = None
            cup_submitted = False
            early_exit_pending = False
            if not round_counted_this_run:
                stats.rounds_done += 1
                round_counted_this_run = True
            claim_act = _handle_claim_result(ctx, frame, cfg, layout, stats)
            if claim_act == "wait":
                continue
            if claim_act == "fallback_post":
                action = _handle_post_result(
                    ctx, frame, cfg, layout, stats, already_counted_round=True
                )
                if action in ("retry", "next_stage"):
                    round_counted_this_run = False
                    if own_library:
                        lib.items.clear()
                        lib.locked_ids.clear()
                    round_deadline = ctx._clock() + max(5.0, float(cfg.round_timeout_s))
                    continue
                break
            if ctx.dry_run:
                stats.stop_reason = "演练结算完成"
                break
            continue

        if page == "post_result":
            in_making = False
            unknown_streak = 0
            pending_order_slots = None
            pending_step1_indices.clear()
            consecutive_ok_cups = 0
            last_revenue = None
            cup_submitted = False
            early_exit_pending = False
            action = _handle_post_result(
                ctx,
                frame,
                cfg,
                layout,
                stats,
                already_counted_round=round_counted_this_run,
            )
            round_counted_this_run = False
            if action in ("retry", "next_stage"):
                if own_library:
                    lib.items.clear()
                    lib.locked_ids.clear()
                round_deadline = ctx._clock() + max(5.0, float(cfg.round_timeout_s))
                continue
            break

        if page == "paused":
            in_making = False
            unknown_streak = 0
            if early_exit_pending:
                exit_biz = _find_button(
                    ctx, frame, ["退出经营"], layout.roi_pause_menu, min_confidence=0.65
                ) or _find_button(ctx, frame, ["退出经营"], layout.roi_pause_hint, min_confidence=0.65)
                if exit_biz is not None:
                    log.info("咖啡工坊：极速清票点击暂停菜单左下「退出经营」")
                    ctx.click_match(exit_biz, frame, cooldown_s=0.45 if not ctx.dry_run else 0.0)
                else:
                    ctx.sleep(0.25 if not ctx.dry_run else 0.0)
            else:
                ctx.press("esc", cooldown_s=0.3 if not ctx.dry_run else 0.0)
            continue

        if page == "exit_confirm":
            in_making = False
            unknown_streak = 0
            if early_exit_pending:
                confirm_btn = _find_button(ctx, frame, ["确认"], layout.roi_exit_confirm, min_confidence=0.65)
                if confirm_btn is not None:
                    log.info("咖啡工坊：极速清票点击「结束经营 → 确认」，进入营业完成结算领奖")
                    ctx.click_match(confirm_btn, frame, cooldown_s=0.65 if not ctx.dry_run else 0.0)
                    stats.early_exits += 1
                    consecutive_ok_cups = 0
                    last_revenue = None
                    cup_submitted = False
                    early_exit_pending = False
                    _extend_round_deadline(90.0)
                else:
                    ctx.sleep(0.25 if not ctx.dry_run else 0.0)
            else:
                cancel_btn = _find_button(ctx, frame, ["取消"], layout.roi_exit_confirm, min_confidence=0.65)
                if cancel_btn is not None:
                    ctx.click_match(cancel_btn, frame, cooldown_s=0.3 if not ctx.dry_run else 0.0)
                else:
                    ctx.press("esc", cooldown_s=0.3 if not ctx.dry_run else 0.0)
            continue

        # unknown 状态容忍短暂动画/加载帧，超时安全退出；若设为「仅关内接管」却停在大世界/Esc菜单则立即明确提示
        in_making = False
        if cfg.start_mode == "in_game" and not ctx.dry_run:
            if detect_page(frame.image, ctx.ocr).page in ("hud", "menu") or _is_world_hud(ctx, frame):
                stats.stop_reason = "当前处于大世界/Esc菜单界面，请将起步方式切换为「从大世界自动导航进本」或进入咖啡工坊后再启动"
                log.warning("咖啡工坊：%s", stats.stop_reason)
                break
        unknown_streak += 1
        now = ctx._clock()
        if unknown_since is None:
            unknown_since = now
        if now >= round_deadline:
            raise TaskTimeoutError("咖啡工坊单轮运行超时，已安全停止")
        if ctx.dry_run:
            if unknown_streak >= 30:
                stats.stop_reason = "连续未识别到咖啡工坊界面"
                break
        elif unknown_streak >= 30 and (now - unknown_since) >= unknown_max_wait_s:
            stats.stop_reason = f"连续 {now - unknown_since:.0f}s 未识别到咖啡工坊界面"
            break
        ctx.sleep(0.25 if not ctx.dry_run else 0.0)

    return _format_summary(stats, dry_run=ctx.dry_run)


def run_coffee_task(ctx: BotContext) -> str:
    """CLI 与注册表默认入口：自动加载 data/activities/coffee.json 配置后运行。"""
    cfg = load_coffee_config(DATA_DIR / "activities" / "coffee.json")
    return run_coffee(ctx, cfg)
