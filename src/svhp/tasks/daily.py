"""日常一条龙编排任务：依次串联历练清体力、待办事项、城市地产与侦探行令。

安全原则：
- 默认 dry_run=True，不发送真实键鼠输入；
- 实机模式前等待游戏窗口切到前台，每步之间严格按 ESC 返回主界面；
- 任意步骤识别失败或触发 F8 急停均立即中止，绝不盲点。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from svhp.capture import BlackFrameError
from svhp.diagnostics import save_failure_snapshot
from svhp.engine import BotContext, StopRequested, TaskTimeoutError, register_task
from svhp.ledger import record_ledger_entry
from svhp.progress import (
    filter_remaining_steps,
    load_daily_progress,
    mark_weekly_task_done,
    record_step_progress,
)
from svhp.vision import OcrEngine
from svhp.tasks.battle_pass import is_battle_pass_ready, run_battle_pass
from svhp.tasks.estate import inspect_estate_page, run_estate
from svhp.tasks.gift import is_companion_page, run_gift
from svhp.tasks.gift_data import GiftConfig
from svhp.tasks.nav import (
    back_to_hud,
    click_menu_entry,
    click_menu_shortcut,
    detect_page,
    dismiss_benign_popup,
    ensure_menu_page1,
    find_menu_entry,
    open_menu,
)
from svhp.tasks.stamina import (
    DEFAULT_STAMINA_TARGET,
    CombatConfig,
    StaminaPlanItem,
    is_lilian_page,
    normalize_combat_config,
    normalize_stamina_queue,
    run_stamina,
    run_stamina_queue,
    run_stamina_target,
)
from svhp.tasks.todo import inspect_todo_page, run_todo

log = logging.getLogger("svhp")


@dataclass(frozen=True)
class DailyStep:
    id: str
    name: str
    menu_entry: str | None     # Esc 菜单第 1 页文字入口
    menu_shortcut: str | None  # Esc 菜单无文字快捷图标（如 mail）
    ready_check: Callable[[np.ndarray, OcrEngine], bool]
    runner: Callable[[BotContext], str]


def _is_ready(inspector) -> Callable[[np.ndarray, OcrEngine], bool]:
    return lambda image, ocr: inspector(image, ocr).status != "unknown"


def _is_todo_or_lilian(image: np.ndarray, ocr: OcrEngine) -> bool:
    return inspect_todo_page(image, ocr).status != "unknown" or is_lilian_page(image, ocr)


DAILY_STEPS: tuple[DailyStep, ...] = (
    DailyStep("stamina", "历练清体力", "待办事项", None, _is_todo_or_lilian, run_stamina),
    DailyStep("estate", "城市地产收益", "地产", None, _is_ready(inspect_estate_page), run_estate),
    DailyStep("battle_pass", "侦探行令检查", "侦探行令", None, is_battle_pass_ready, run_battle_pass),
    DailyStep("gift", "每日送礼", "同谋", None, is_companion_page, run_gift),
    DailyStep("todo", "待办事项", "待办事项", None, _is_ready(inspect_todo_page), run_todo),
)
_STEP_MAP: dict[str, DailyStep] = {s.id: s for s in DAILY_STEPS}


def _resolve_steps(step_ids: Sequence[str] | None) -> list[DailyStep]:
    if not step_ids:
        return list(DAILY_STEPS)
    selected: list[DailyStep] = []
    for sid in step_ids:
        if sid not in _STEP_MAP:
            raise KeyError(f"未知日常子步骤: {sid}（可选: {', '.join(_STEP_MAP)}）")
        selected.append(_STEP_MAP[sid])
    return selected


StepCallback = Callable[[str, str, str], None]  # (step_id, 状态 running/done/planned/failed, 说明)

_NON_RETRYABLE_KEYWORDS: tuple[str, ...] = (
    "验证码",
    "登录",
    "密码",
    "购买",
    "充值",
    "晶体",
    "稳定剂",
    "补充精力",
    "硬拦截",
    "敏感确认",
    "放弃奖励",
    "退出游戏",
    "尚未解锁直接快速移动",
)


def is_retryable_step_error(exc: BaseException) -> bool:
    """判断日常子步骤失败是否允许安全复位后自动重试一次（急停与安全红线拦截绝不重试）。"""
    if isinstance(exc, StopRequested):
        return False
    if not isinstance(exc, (TaskTimeoutError, RuntimeError)):
        return False
    text = str(exc or "")
    return not any(w in text for w in _NON_RETRYABLE_KEYWORDS)


def run_daily_steps(
    ctx: BotContext,
    step_ids: Sequence[str] | None = None,
    *,
    on_step: StepCallback | None = None,
    on_world_ready: Callable[[str], None] | None = None,
    auto_enter_world: bool = False,
    stamina_target: str = DEFAULT_STAMINA_TARGET,
    stamina_queue: Sequence[StaminaPlanItem] | None = None,
    combat_config: CombatConfig | None = None,
    gift_config: GiftConfig | None = None,
    progress_path: Path | None = None,
    weekly_progress_path: Path | None = None,
    ledger_path: Path | None = None,
    resume: bool = False,
    ensure_simplified_setup: bool = False,
    on_simplified_checked: Callable[[], None] | None = None,
    retry_failed_step: bool = False,
    daily_reset_hour: int = 0,
) -> str:
    """执行选定的日常步骤列表（同时供 CLI 与 GUI 复用；on_step 用于界面进度联动）。"""
    steps = _resolve_steps(step_ids)
    notify: StepCallback = on_step or (lambda *_: None)
    if resume and progress_path is not None:
        prog = load_daily_progress(progress_path, reset_hour=daily_reset_hour)
        for s in steps:
            if prog.steps.get(s.id) == "done":
                notify(s.id, "done", "今日已完成（断点跳过）")
        remain_ids = filter_remaining_steps([s.id for s in steps], prog)
        if not remain_ids:
            return "[断点续跑] 所选日常行程今日已全部完成，无需重复执行"
        steps = [_STEP_MAP[sid] for sid in remain_ids]

    if auto_enter_world and not ctx.dry_run:
        from svhp.launcher import enter_game_world

        enter_game_world(ctx, timeout_s=120.0)
        ctx.sleep(1.2)

    frame = ctx.grab()
    start = detect_page(frame.image, ctx.ocr)
    if start.page not in ("hud", "menu") and not ctx.dry_run:
        if dismiss_benign_popup(ctx, frame=frame):
            ctx.sleep(0.5)
            frame = ctx.grab()
            start = detect_page(frame.image, ctx.ocr)
    if start.page not in ("hud", "menu"):
        raise RuntimeError(f"请先停在大世界主界面或 Esc 菜单页再启动日常一条龙（当前：{start.reason}）")
    if not ctx.dry_run and callable(on_world_ready):
        try:
            on_world_ready(start.reason)
        except Exception:  # noqa: BLE001
            pass

    if ctx.dry_run:
        names = " -> ".join(s.name for s in steps)
        if start.page == "hud":
            open_menu(ctx)
            return f"[演练] 已确认主界面，计划按 ESC 打开菜单并依次执行：{names}"
        # 当前在 Esc 菜单页：核对第 1 页并校验各文字入口可定位
        if not ensure_menu_page1(ctx):
            return f"[演练] 检测到 Esc 菜单第 2 页，计划翻回第 1 页后依次执行：{names}"
        checked = []
        for s in steps:
            if s.menu_shortcut:
                checked.append(f"{s.name}(快捷:{s.menu_shortcut})")
                notify(s.id, "planned", f"快捷图标 {s.menu_shortcut}")
            elif s.menu_entry:
                hit = find_menu_entry(frame.image, ctx.ocr, s.menu_entry)
                if hit is None:
                    notify(s.id, "failed", f"未定位入口「{s.menu_entry}」")
                    raise RuntimeError(f"Esc 菜单页未定位到入口「{s.menu_entry}」")
                checked.append(f"{s.name}({hit.center[0]},{hit.center[1]})")
                notify(s.id, "planned", f"入口 ({hit.center[0]}, {hit.center[1]})")
        return f"[演练] 已确认 Esc 菜单页，路由核对通过：{' -> '.join(checked)}"

    # 实机模式：首次使用且包含清体力时，先核验并自动开启游戏内「简化战斗」设置（防呆）
    if ensure_simplified_setup and any(s.id == "stamina" for s in steps):
        from svhp.tasks.combat_setup import ensure_simplified_combat_settings

        try:
            ensure_simplified_combat_settings(ctx)
            if on_simplified_checked is not None:
                on_simplified_checked()
        except TaskTimeoutError as exc:
            log.warning("首次简化战斗设置防呆检测超时（已跳过，可手动在游戏设置→战斗开启）：%s", exc)
            back_to_hud(ctx, max_esc=4)

    # 实机模式：每步从菜单进入 -> 等待页面就绪 -> 执行 -> 返回主界面，异常即停
    results: list[str] = []
    daily_t0 = ctx._clock()
    daily_stamina = 0
    plan_queue = normalize_stamina_queue(list(stamina_queue)) if stamina_queue else ()
    for s in steps:
        ctx.check_stop()
        step_t0 = ctx._clock()
        log.info("=== 开始日常子任务：%s (%s) ===", s.name, s.id)
        notify(s.id, "running", "进行中")

        def _execute_step_once() -> str:
            if s.id == "stamina" and normalize_combat_config(combat_config).auto_night_time:
                from svhp.tasks.game_time import ensure_night_time_for_stamina

                try:
                    night_msg = ensure_night_time_for_stamina(ctx)
                    log.info("清体力前时间检查：%s", night_msg)
                except TaskTimeoutError as exc:
                    log.warning("清体力前自动调至深夜超时（已跳过，继续清体力）：%s", exc)
                    back_to_hud(ctx, max_esc=4)

            open_menu(ctx)

            def _enter_step_page() -> None:
                if s.menu_entry:
                    ensure_menu_page1(ctx)
                    click_menu_entry(ctx, s.menu_entry)
                elif s.menu_shortcut:
                    click_menu_shortcut(ctx, s.menu_shortcut)

            _enter_step_page()
            try:
                ctx.wait_for(
                    lambda f, step=s: True if step.ready_check(f.image, ctx.ocr) else None,
                    timeout_s=5.0,
                    poll_s=0.4,
                    max_poll_s=0.9,
                    desc=f"{s.name} 页面",
                )
            except TaskTimeoutError:
                # 区分两种情况：仍在 Esc 菜单页说明首击被吞需补点；若已切图黑屏/过渡加载中则继续耐心等待
                try:
                    cur = detect_page(ctx.grab().image, ctx.ocr)
                    still_menu = cur.page == "menu"
                except BlackFrameError:
                    still_menu = False
                if still_menu:
                    log.info("点击「%s」后仍停在菜单页，正在补点一次...", s.name)
                    _enter_step_page()
                else:
                    log.info("已离开菜单页（正在切图或加载 3D 场景），继续等待「%s」就绪...", s.name)
                ctx.wait_for(
                    lambda f, step=s: True if step.ready_check(f.image, ctx.ocr) else None,
                    timeout_s=12.0,
                    poll_s=0.4,
                    max_poll_s=1.0,
                    desc=f"{s.name} 页面",
                )
            if s.id == "stamina":
                step_msg = (
                    run_stamina_queue(ctx, plan_queue, combat_config=combat_config, default_target=stamina_target)
                    if plan_queue
                    else run_stamina_target(ctx, stamina_target, combat_config=combat_config)
                )
            elif s.id == "gift":
                step_msg = run_gift(ctx, gift_config=gift_config)
            else:
                step_msg = s.runner(ctx)
            back_to_hud(ctx, max_esc=5)
            return step_msg

        try:
            try:
                msg = _execute_step_once()
            except BaseException as first_exc:
                if not (retry_failed_step and is_retryable_step_error(first_exc)):
                    raise
                log.warning(
                    "日常子任务「%s」首次执行异常（%s），正在安全复位至主界面并自动重试 1 次...",
                    s.name,
                    first_exc,
                )
                notify(s.id, "running", "偶发异常，正在安全复位重试...")
                try:
                    reset_state = back_to_hud(ctx, max_esc=5)
                except StopRequested:
                    raise
                except Exception as reset_exc:
                    log.warning("步骤「%s」复位回主界面失败（%s），放弃自动重试", s.name, reset_exc)
                    raise first_exc from None
                if reset_state.page not in ("hud", "menu"):
                    log.warning(
                        "步骤「%s」复位后未能回到主界面（当前：%s），放弃自动重试",
                        s.name,
                        reset_state.reason,
                    )
                    raise first_exc from None
                ctx.sleep(0.8)
                msg = _execute_step_once()
                log.info("日常子任务「%s」自动复位重试成功！", s.name)

            log.info("=== 完成 %s：%s ===", s.name, msg)
            results.append(f"{s.id}: {msg}")
        except BaseException as exc:
            notify(s.id, "failed", str(exc))
            if progress_path is not None and not ctx.dry_run:
                record_step_progress(s.id, "failed", progress_path, reset_hour=daily_reset_hour)
            if not ctx.dry_run:
                stats = ctx.ocr.cache_stats() if hasattr(ctx.ocr, "cache_stats") else None
                snap = save_failure_snapshot("daily", exc, ctx.last_frame, step_id=s.id, ocr_stats=stats)
                if snap is not None:
                    log.info("已保存脱敏诊断快照：%s", snap)
            raise
        if progress_path is not None and not ctx.dry_run:
            record_step_progress(s.id, "done", progress_path, reset_hour=daily_reset_hour)
        if weekly_progress_path is not None and not ctx.dry_run:
            if s.id == "battle_pass" and any(k in str(msg or "") for k in ("周经验已满", "本周经验已达上限", "已满")):
                mark_weekly_task_done(
                    "battle_pass_weekly",
                    done=True,
                    path=weekly_progress_path,
                    reset_hour=daily_reset_hour,
                )
        if ledger_path is not None and not ctx.dry_run:
            entry = record_ledger_entry(
                s.id,
                msg,
                duration_s=max(0.0, ctx._clock() - step_t0),
                path=ledger_path,
            )
            daily_stamina += entry.stamina_spent
        notify(s.id, "done", msg)

    summary = "[实机] 日常一条龙完成 | " + " ; ".join(results)
    if ledger_path is not None and not ctx.dry_run:
        record_ledger_entry(
            "daily",
            f"完成 {len(steps)} 项日常，消耗精力约 {daily_stamina}",
            duration_s=max(0.0, ctx._clock() - daily_t0),
            stamina_spent=daily_stamina,
            metrics={"steps_done": len(steps)},
            path=ledger_path,
        )
    return summary


@register_task("daily", "日常一条龙", "自动进大世界并按序串联历练清体力、待办事项、城市地产与侦探行令")
def run_daily(ctx: BotContext) -> str:
    from svhp.config import DAILY_LEDGER_PATH, DAILY_PROGRESS_PATH, WEEKLY_PROGRESS_PATH

    return run_daily_steps(
        ctx,
        auto_enter_world=not ctx.dry_run,
        progress_path=DAILY_PROGRESS_PATH if not ctx.dry_run else None,
        weekly_progress_path=WEEKLY_PROGRESS_PATH if not ctx.dry_run else None,
        ledger_path=DAILY_LEDGER_PATH if not ctx.dry_run else None,
        retry_failed_step=not ctx.dry_run,
    )
