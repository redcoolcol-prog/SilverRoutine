"""无头模式（Headless）控制与结构化 JSON/JSONL 接口，供外部 Agent 进程调用。

设计原则：
- 零 PySide6 / GUI 依赖，可在无界面的后台或子进程中直接导入和运行；
- 支持 JSON 状态查询（`status`）、温和关闭游戏（`close-game`）与流式 JSONL 任务执行（`run`）；
- 支持 `stop_file` 与 `F8` 双重急停（离线 `--dry-run` 仅检查 `stop_file` 并强制使用 `DryRunInput`）；
- 不包含任何自动登录、验证码绕过、充值或内存读写能力。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from svhp import __version__
from svhp.activities import discover_activities
from svhp.capture import CaptureError, FrameSource, ImageFileSource, open_window_source
from svhp.config import DATA_DIR, REF_HEIGHT, REF_WIDTH, set_performance_mode
from svhp.engine import BotContext, StopRequested, TaskTimeoutError, list_tasks, process_priority_guard
from svhp.vision import apply_perf_to_ocr, release_default_ocr_pool
from svhp.errors import format_error_message
from svhp.input import DryRunInput, Win32Input, is_stop_hotkey_pressed
from svhp.ledger import (
    build_7day_series,
    estimate_stamina_recovery,
    format_countdown_hm,
    format_full_clock,
    load_ledger_entries,
    summarize_ledger,
)
from svhp.pipeline import (
    PipelineItem,
    format_item_summary,
    load_pipeline_store,
    run_pipeline,
)
from svhp.progress import load_daily_progress
from svhp.tasks.daily import DAILY_STEPS, run_daily_steps
from svhp.tasks.stamina_data import (
    DEFAULT_STAMINA_TARGET,
    STAMINA_TARGETS_OVERRIDE_PATH,
    apply_stamina_target_overrides,
    get_stamina_targets,
    normalize_combat_config,
    normalize_stamina_queue,
    resolve_stamina_target,
)
from svhp.window import (
    bring_to_foreground,
    close_window_gracefully,
    diagnose_window_geometry,
    enable_dpi_awareness,
    find_game_windows,
    get_foreground_window,
    is_admin,
)

EventSink = Callable[[dict[str, Any]], None]

HEADLESS_ALLOWED_TASKS: tuple[str, ...] = (
    "daily",
    "pipeline",
    "stamina",
    "estate",
    "battle_pass",
    "todo",
    "coffee",
    "hilbert",
    "redvine",
)


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def read_headless_prefs(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """无 Qt 依赖地读取 launcher_prefs.json。"""
    raw = _read_json_dict(Path(data_dir) / "launcher_prefs.json")
    valid_ids = [s.id for s in DAILY_STEPS]
    saved_steps = raw.get("selected_steps")
    if isinstance(saved_steps, list):
        saved_set = {str(x) for x in saved_steps}
        selected_steps = [sid for sid in valid_ids if sid in saved_set] or valid_ids
    else:
        selected_steps = valid_ids
    raw_perf = raw.get("perf")
    perf_dict = raw_perf if isinstance(raw_perf, dict) else {}
    perf_profile = str(perf_dict.get("profile") or "balanced").strip().lower()
    if perf_profile not in ("quality", "balanced", "low_spec", "custom"):
        perf_profile = "balanced"
    try:
        ocr_threads = max(1, min(4, int(perf_dict.get("ocr_threads", 1 if perf_profile == "low_spec" else 2))))
    except (TypeError, ValueError):
        ocr_threads = 1 if perf_profile == "low_spec" else 2
    try:
        poll_scale = max(0.5, min(3.0, float(perf_dict.get("poll_interval_scale", 1.7 if perf_profile == "low_spec" else 1.0))))
    except (TypeError, ValueError):
        poll_scale = 1.7 if perf_profile == "low_spec" else 1.0
    below_normal = bool(perf_dict.get("below_normal_priority", perf_profile == "low_spec"))
    high_perf = bool(raw.get("high_performance_mode", False)) and perf_profile != "low_spec"
    return {
        "selected_steps": selected_steps,
        "launcher_path": str(raw.get("launcher_path") or "").strip(),
        "close_game_after": bool(raw.get("close_game_after", False)),
        "post_run_action": str(raw.get("post_run_action") or "none").strip(),
        "stamina_target": resolve_stamina_target(raw.get("stamina_target")).name,
        "combat": normalize_combat_config(raw.get("combat")),
        "stamina_schedule_enabled": bool(raw.get("stamina_schedule_enabled", False)),
        "stamina_queue": normalize_stamina_queue(raw.get("stamina_queue")),
        "retry_failed_step": bool(raw.get("retry_failed_step", True)),
        "simplified_combat_checked": bool(raw.get("simplified_combat_checked", False)),
        "high_performance_mode": high_perf,
        "perf_profile": perf_profile,
        "ocr_threads": ocr_threads,
        "poll_interval_scale": poll_scale,
        "below_normal_priority": below_normal,
    }


def _activity_summaries(data_dir: Path) -> dict[str, dict[str, Any]]:
    from svhp.activities.coffee import load_coffee_config
    from svhp.activities.hilbert import load_hilbert_config
    from svhp.activities.redvine.runner import load_redvine_config

    act_dir = Path(data_dir) / "activities"
    coffee = load_coffee_config(act_dir / "coffee.json")
    hilbert = load_hilbert_config(act_dir / "hilbert.json")
    redvine = load_redvine_config(act_dir / "redvine.json")
    return {
        "coffee": {
            "tab": coffee.tab,
            "max_rounds": coffee.max_rounds,
            "auto_advance_stage": coffee.auto_advance_stage,
            "claim_reward": coffee.claim_reward,
        },
        "hilbert": {
            "play_mode": hilbert.play_mode,
            "tier_name": hilbert.tier_name,
            "difficulty": hilbert.difficulty,
            "max_rounds": hilbert.max_rounds,
            "door_preset": hilbert.door_preset,
        },
        "redvine": {
            "character_index": redvine.character_index,
            "difficulty": redvine.difficulty,
            "loops": redvine.loops,
            "auto_advance": redvine.auto_advance,
            "claim_rewards": redvine.claim_rewards,
        },
    }


def build_status(data_dir: Path | None = None, *, include_windows: bool = True) -> dict[str, Any]:
    """返回不含 UID/截图等隐私数据的只读运行状态快照。"""
    discover_activities()
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    override_path = base / "stamina_targets.json"
    apply_stamina_target_overrides(override_path if override_path.is_file() else STAMINA_TARGETS_OVERRIDE_PATH)

    prefs = read_headless_prefs(base)
    prog = load_daily_progress(base / "daily_progress.json")
    entries = load_ledger_entries(base / "daily_ledger.jsonl")
    summary = summarize_ledger(entries)
    series = build_7day_series(entries)
    now = datetime.now()
    recovery = estimate_stamina_recovery(entries, now=now)
    store = load_pipeline_store(base / "pipelines.json", legacy_selected_steps=prefs["selected_steps"])

    windows: list[dict[str, Any]] = []
    if include_windows:
        enable_dpi_awareness()
        for w in find_game_windows(include_minimized=True):
            geom = diagnose_window_geometry(w.client_width, w.client_height)
            windows.append(
                {
                    "client_size": f"{w.client_width}x{w.client_height}",
                    "minimized": bool(w.is_minimized),
                    "foreground": bool(w.is_foreground),
                    "geometry": "minimized" if w.is_minimized else geom.summary,
                    "ok": (not w.is_minimized) and geom.ok,
                }
            )

    recent = [
        {
            "date": e.date,
            "timestamp": e.timestamp,
            "task_id": e.task_id,
            "duration_s": e.duration_s,
            "stamina_spent": e.stamina_spent,
            "summary": e.summary,
        }
        for e in entries[-10:]
    ]

    return {
        "schema_version": 1,
        "version": __version__,
        "mode": "headless",
        "is_admin": is_admin(),
        "ref_canvas": f"{REF_WIDTH}x{REF_HEIGHT}",
        "data_dir": str(base),
        "running_windows": windows,
        "game_running": bool(windows),
        "daily_steps": [
            {"id": s.id, "name": s.name, "status": prog.steps.get(s.id, "pending")}
            for s in DAILY_STEPS
        ],
        "daily_progress": {
            "date": prog.date,
            "steps": dict(prog.steps),
            "last_failed_step": prog.last_failed_step,
            "updated_at": prog.updated_at,
        },
        "ledger_summary": {
            "today_date": summary.today_date,
            "today_duration_s": summary.today_duration_s,
            "today_stamina": summary.today_stamina,
            "today_runs": summary.today_runs,
            "today_tasks": summary.today_tasks,
            "week_duration_s": summary.week_duration_s,
            "week_stamina": summary.week_stamina,
            "week_days_active": summary.week_days_active,
            "streak_days": summary.streak_days,
        },
        "week_series": [
            {
                "date": p.date,
                "label": p.label,
                "stamina": p.stamina,
                "duration_s": p.duration_s,
                "runs": p.runs,
                "is_today": p.is_today,
            }
            for p in series
        ],
        "recent_ledger": recent,
        "stamina_recovery": {
            "has_record": recovery.has_record,
            "recorded_at": recovery.recorded_at.isoformat(timespec="seconds") if recovery.recorded_at else None,
            "recorded_remaining": recovery.recorded_remaining,
            "cap": recovery.cap,
            "estimated_now": recovery.estimated_now,
            "seconds_to_full": recovery.seconds_to_full,
            "countdown": format_countdown_hm(recovery.seconds_to_full) if recovery.has_record else "暂无记录",
            "full_at": format_full_clock(recovery.full_at, now=now) if recovery.full_at else None,
            "is_full": recovery.is_full,
        },
        "prefs": {
            "selected_steps": list(prefs["selected_steps"]),
            "stamina_target": prefs["stamina_target"],
            "stamina_schedule_enabled": prefs["stamina_schedule_enabled"],
            "close_game_after": prefs["close_game_after"],
            "launcher_configured": bool(prefs["launcher_path"]),
            "perf_profile": prefs["perf_profile"],
            "high_performance_mode": bool(prefs["high_performance_mode"]),
        },
        "pipelines": [
            {
                "id": p.id,
                "name": p.name,
                "active": p.id == store.active_profile_id,
                "item_count": len(p.items),
                "enabled_count": len(p.enabled_items()),
                "items": [
                    {
                        "uid": it.uid,
                        "task_id": it.task_id,
                        "enabled": it.enabled,
                        "summary": format_item_summary(
                            it,
                            global_stamina_target=prefs["stamina_target"],
                            global_stamina_queue=prefs["stamina_queue"],
                            global_schedule_enabled=prefs["stamina_schedule_enabled"],
                        ),
                    }
                    for it in p.items
                ],
            }
            for p in store.profiles
        ],
        "stamina_targets": [
            {"name": t.name, "category": t.category, "desc": t.desc}
            for t in get_stamina_targets()
        ],
        "activities": _activity_summaries(base),
        "tasks": [
            {"id": spec.id, "name": spec.name, "description": spec.description}
            for spec in list_tasks()
            if spec.id in HEADLESS_ALLOWED_TASKS
        ],
    }


def close_game(wait_s: float = 5.0) -> dict[str, Any]:
    """无头关闭当前检测到的《白银之城》游戏窗口（温和 WM_CLOSE，超时结束进程树）。"""
    enable_dpi_awareness()
    windows = find_game_windows(include_minimized=True)
    if not windows:
        return {"ok": True, "closed": False, "count": 0, "message": "未检测到运行中的《白银之城》窗口。"}
    closed_count = 0
    for w in windows:
        if close_window_gracefully(w.hwnd, pid=w.pid, wait_s=wait_s):
            closed_count += 1
    ok = closed_count == len(windows)
    msg = (
        f"已关闭 {closed_count}/{len(windows)} 个《白银之城》窗口。"
        if closed_count
        else "检测到游戏窗口，但未能关闭，请检查管理员权限。"
    )
    return {"ok": ok, "closed": closed_count > 0, "count": closed_count, "total": len(windows), "message": msg}


def make_stop_checker(*, stop_file: Path | None = None, check_hotkey: bool = True) -> Callable[[], bool]:
    """构造组合急停检查器（支持外部 stop_file 与物理 F8 热键）。"""
    target = Path(stop_file) if stop_file is not None else None

    def _check() -> bool:
        if target is not None and target.exists():
            return True
        if check_hotkey and is_stop_hotkey_pressed():
            return True
        return False

    return _check


def _resolve_profile(store, profile_ref: str | None):
    if not profile_ref:
        return store.active_profile()
    key = str(profile_ref).strip()
    for p in store.profiles:
        if p.id == key or p.name == key:
            return p
    raise KeyError(f"未找到编排方案：{key}")


def _emit_stdout_jsonl(event: dict[str, Any]) -> None:
    print(json.dumps(event, ensure_ascii=False), flush=True)


class _JsonlLogHandler(logging.Handler):
    def __init__(self, emit: EventSink) -> None:
        super().__init__(level=logging.INFO)
        self._emit = emit

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._emit(
                {
                    "event": "log",
                    "level": record.levelname,
                    "message": record.getMessage()[:500],
                }
            )
        except Exception:
            pass


def _execute_task_body(
    ctx: BotContext,
    task: str,
    *,
    data_dir: Path,
    prefs: dict[str, Any],
    steps: Sequence[str] | None,
    profile_ref: str | None,
    stamina_target: str | None,
    params: dict[str, Any],
    resume: bool,
    auto_night_time: bool | None,
    emit: EventSink,
) -> str:
    progress_path = None if ctx.dry_run else (data_dir / "daily_progress.json")
    ledger_path = None if ctx.dry_run else (data_dir / "daily_ledger.jsonl")
    combat = prefs["combat"]
    if auto_night_time is not None:
        combat = replace(combat, auto_night_time=bool(auto_night_time))

    eff_target = resolve_stamina_target(stamina_target or prefs["stamina_target"]).name
    eff_queue = () if stamina_target else (prefs["stamina_queue"] if prefs["stamina_schedule_enabled"] else ())

    if task == "daily":
        step_ids = list(steps) if steps else list(prefs["selected_steps"])
        return run_daily_steps(
            ctx,
            step_ids=step_ids,
            on_step=lambda sid, status, msg: emit(
                {"event": "step", "id": sid, "task_id": sid, "status": status, "message": msg}
            ),
            auto_enter_world=not ctx.dry_run,
            stamina_target=eff_target,
            stamina_queue=eff_queue or None,
            combat_config=combat,
            progress_path=progress_path,
            ledger_path=ledger_path,
            resume=resume,
            retry_failed_step=bool(prefs["retry_failed_step"]) and not ctx.dry_run,
        )

    if task == "pipeline":
        store = load_pipeline_store(data_dir / "pipelines.json", legacy_selected_steps=prefs["selected_steps"])
        prof = _resolve_profile(store, profile_ref)
        return run_pipeline(
            ctx,
            prof.items,
            profile_name=prof.name,
            on_item=lambda uid, tid, status, msg: emit(
                {"event": "step", "id": uid, "task_id": tid, "status": status, "message": msg}
            ),
            auto_enter_world=not ctx.dry_run,
            stamina_target=eff_target,
            stamina_queue=eff_queue or None,
            combat_config=combat,
            progress_path=progress_path,
            ledger_path=ledger_path,
            data_dir=data_dir,
            resume=resume,
            retry_failed_step=bool(prefs["retry_failed_step"]) and not ctx.dry_run,
        )

    if task == "stamina":
        has_custom = bool(stamina_target or params.get("rounds") or params.get("stage_tier") is not None)
        if has_custom:
            item_params: dict[str, Any] = {
                "mode": "custom",
                "target": eff_target,
                "rounds": int(params.get("rounds", 0) or 0),
                "stage_tier": int(params.get("stage_tier", -1) if params.get("stage_tier") is not None else -1),
            }
        else:
            item_params = {}
    elif task in ("coffee", "hilbert", "redvine"):
        item_params = {"mode": "custom", **params} if params else {}
    else:
        # estate / battle_pass / todo
        item_params = {}

    single_item = PipelineItem(uid=f"single_{task}", task_id=task, enabled=True, params=item_params)
    return run_pipeline(
        ctx,
        (single_item,),
        profile_name=f"单任务:{task}",
        on_item=lambda uid, tid, status, msg: emit(
            {"event": "step", "id": uid, "task_id": tid, "status": status, "message": msg}
        ),
        auto_enter_world=not ctx.dry_run,
        stamina_target=eff_target,
        stamina_queue=eff_queue or None,
        combat_config=combat,
        progress_path=progress_path,
        ledger_path=ledger_path,
        data_dir=data_dir,
        resume=False,
        retry_failed_step=bool(prefs["retry_failed_step"]) and not ctx.dry_run,
    )


def run_headless_task(
    task: str,
    *,
    dry_run: bool = False,
    image: str | Path | None = None,
    source_override: FrameSource | None = None,
    ocr_override: Any = None,
    source_kind: str = "wgc",
    hwnd: int | None = None,
    launcher: str | None = None,
    no_launch: bool = False,
    close_game_after: bool = False,
    data_dir: Path | None = None,
    steps: Sequence[str] | None = None,
    profile: str | None = None,
    stamina_target: str | None = None,
    params: dict[str, Any] | None = None,
    resume: bool = False,
    auto_night_time: bool | None = None,
    stop_file: Path | None = None,
    emit: EventSink | None = None,
) -> dict[str, Any]:
    """以无头方式执行白银之城任务并返回结构化结果字典。"""
    discover_activities()
    if task not in HEADLESS_ALLOWED_TASKS:
        raise ValueError(f"不支持的无头任务：{task}（可选：{', '.join(HEADLESS_ALLOWED_TASKS)}）")
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    override_path = base / "stamina_targets.json"
    apply_stamina_target_overrides(override_path if override_path.is_file() else STAMINA_TARGETS_OVERRIDE_PATH)
    prefs = read_headless_prefs(base)
    sink: EventSink = emit or (lambda _ev: None)
    effective_dry = bool(dry_run or image or source_override is not None)
    t0 = time.monotonic()

    sink(
        {
            "event": "ready",
            "version": __version__,
            "task": task,
            "dry_run": effective_dry,
            "is_admin": is_admin(),
            "data_dir": str(base),
        }
    )

    frame_source: FrameSource | None = None
    owns_source = False
    target_hwnd: int | None = None
    orig_fg = 0
    stop_checker = make_stop_checker(stop_file=stop_file, check_hotkey=not effective_dry)

    try:
        if source_override is not None:
            frame_source = source_override
        elif image is not None:
            frame_source = ImageFileSource(str(image))
            owns_source = True
        elif effective_dry:
            raise ValueError("离线演练模式（--dry-run）需要提供 --image 或测试帧源")
        else:
            from svhp.launcher import ensure_game_running

            orig_fg = get_foreground_window()
            if hwnd:
                target_hwnd = int(hwnd)
            elif no_launch:
                windows = [w for w in find_game_windows(include_minimized=False)]
                if not windows:
                    raise CaptureError("未找到可见且未最小化的《白银之城》窗口，请先启动游戏")
                target_hwnd = windows[0].hwnd
            else:
                win = ensure_game_running(launcher or prefs["launcher_path"] or None)
                target_hwnd = win.hwnd
            frame_source = open_window_source(target_hwnd, prefer=source_kind)
            owns_source = True

        if not effective_dry:
            high_perf = bool(prefs.get("high_performance_mode", False))
            set_performance_mode(high_perf)
            if not high_perf:
                release_default_ocr_pool()
            apply_perf_to_ocr(int(prefs.get("ocr_threads", 2)))

        backend = DryRunInput() if effective_dry else Win32Input(hwnd=target_hwnd, auto_foreground=True, background_keys=True)
        ensure_fg = (lambda: bring_to_foreground(target_hwnd)) if (target_hwnd and not effective_dry) else None
        ctx = BotContext(
            frame_source,
            ocr=ocr_override,
            input_backend=backend,
            dry_run=effective_dry,
            stop_check=stop_checker,
            ensure_foreground=ensure_fg,
            poll_interval_scale=float(prefs.get("poll_interval_scale", 1.0)),
        )

        with process_priority_guard(below_normal=bool(prefs.get("below_normal_priority", False)) and not effective_dry):
            summary = _execute_task_body(
                ctx,
                task,
                data_dir=base,
                prefs=prefs,
                steps=steps,
                profile_ref=profile,
                stamina_target=stamina_target,
                params=dict(params or {}),
                resume=resume,
                auto_night_time=auto_night_time,
                emit=sink,
            )
        closed = False
        if close_game_after and not effective_dry:
            closed = bool(close_game().get("closed"))
        result: dict[str, Any] = {
            "event": "done",
            "ok": True,
            "task": task,
            "dry_run": effective_dry,
            "summary": summary,
            "duration_s": round(time.monotonic() - t0, 2),
            "game_closed": closed,
        }
        if isinstance(backend, DryRunInput):
            result["planned_actions"] = list(backend.actions)
        sink(result)
        return result
    except StopRequested as exc:
        if close_game_after and not effective_dry:
            close_game()
        result = {
            "event": "error",
            "ok": False,
            "task": task,
            "dry_run": effective_dry,
            "stop_requested": True,
            "error_type": type(exc).__name__,
            "message": format_error_message(exc, task_id=task),
            "duration_s": round(time.monotonic() - t0, 2),
        }
        sink(result)
        return result
    except (TaskTimeoutError, CaptureError, RuntimeError, ValueError, KeyError, OSError) as exc:
        closed = False
        if close_game_after and not effective_dry:
            closed = bool(close_game().get("closed"))
        result = {
            "event": "error",
            "ok": False,
            "task": task,
            "dry_run": effective_dry,
            "stop_requested": False,
            "error_type": type(exc).__name__,
            "message": format_error_message(exc, task_id=task),
            "duration_s": round(time.monotonic() - t0, 2),
            "game_closed": closed,
        }
        sink(result)
        return result
    finally:
        if owns_source and frame_source is not None:
            frame_source.close()
        if orig_fg and target_hwnd and orig_fg != target_hwnd and not effective_dry:
            bring_to_foreground(orig_fg, wait_s=0.6)


def add_headless_parser(subparsers) -> None:
    p_headless = subparsers.add_parser("headless", help="无头模式（供外部 Agent 调用，不启动 PySide6 GUI）")
    h_sub = p_headless.add_subparsers(dest="headless_cmd", required=True)

    p_status = h_sub.add_parser("status", help="输出脱敏 JSON 运行状态、进度、精力估算与方案清单")
    p_status.add_argument("--data-dir", default=None, help="指定数据目录（默认 data/）")
    p_status.add_argument("--no-windows", action="store_true", help="跳过窗口枚举（适合纯离线检查）")

    p_close = h_sub.add_parser("close-game", help="温和关闭运行中的《白银之城》窗口并输出 JSON 结果")
    p_close.add_argument("--wait", type=float, default=5.0, help="WM_CLOSE 等待秒数")

    p_run = h_sub.add_parser("run", help="无头执行指定任务或编排方案")
    p_run.add_argument("task", choices=HEADLESS_ALLOWED_TASKS, help="任务 ID")
    p_run.add_argument("--data-dir", default=None, help="指定数据目录（默认 data/）")
    p_run.add_argument("--steps", default=None, help="仅 daily：逗号分隔步骤 ID")
    p_run.add_argument("--profile", default=None, help="仅 pipeline：方案 ID 或名称")
    p_run.add_argument("--stamina-target", default=None, help="指定清体力副本名称")
    p_run.add_argument("--params-json", default=None, help="JSON 格式任务参数覆盖")
    p_run.add_argument("--resume", action="store_true", help="从今日断点续跑")
    p_run.add_argument("--no-auto-night-time", action="store_true", help="跳过自动调深夜 0:00")
    p_run.add_argument("--dry-run", action="store_true", help="强制离线演练（DryRunInput，不发真实键鼠）")
    p_run.add_argument("--image", default=None, help="离线图片路径（配合演练）")
    p_run.add_argument("--source", choices=("wgc", "mss"), default="wgc")
    p_run.add_argument("--hwnd", type=int, default=None)
    p_run.add_argument("--launcher", default=None, help="官方启动器路径")
    p_run.add_argument("--no-launch", action="store_true", help="仅接管已打开的游戏窗口")
    p_run.add_argument("--close-game", action="store_true", help="任务结束后温和关闭游戏窗口")
    p_run.add_argument("--stop-file", default=None, help="急停信号文件路径（文件存在时安全中止）")
    p_run.add_argument("--json-events", action="store_true", help="以 JSONL 流式输出状态事件")


def handle_headless(args: argparse.Namespace) -> int:
    cmd = args.headless_cmd
    if cmd == "status":
        payload = build_status(
            Path(args.data_dir) if args.data_dir else None,
            include_windows=not bool(args.no_windows),
        )
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        return 0
    if cmd == "close-game":
        payload = close_game(wait_s=float(args.wait))
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        return 0 if payload.get("ok") else 1
    if cmd == "run":
        params: dict[str, Any] = {}
        if args.params_json:
            parsed = json.loads(args.params_json)
            if not isinstance(parsed, dict):
                raise ValueError("--params-json 必须是 JSON 对象")
            params = parsed
        steps = [s.strip() for s in args.steps.split(",") if s.strip()] if args.steps else None
        json_events = bool(args.json_events)
        handler: _JsonlLogHandler | None = None
        root_logger = logging.getLogger("svhp")
        prev_propagate = root_logger.propagate
        if json_events:
            # 防止普通文本日志污染 JSONL stdout，并确保 INFO 级日志走 JSONL 流输出
            for old in list(root_logger.handlers):
                root_logger.removeHandler(old)
            root_logger.setLevel(logging.INFO)
            root_logger.propagate = False
            handler = _JsonlLogHandler(_emit_stdout_jsonl)
            root_logger.addHandler(handler)
        emit: EventSink = _emit_stdout_jsonl if json_events else (lambda _ev: None)
        try:
            result = run_headless_task(
                args.task,
                dry_run=bool(args.dry_run),
                image=args.image,
                source_kind=args.source,
                hwnd=args.hwnd,
                launcher=args.launcher,
                no_launch=bool(args.no_launch),
                close_game_after=bool(args.close_game),
                data_dir=Path(args.data_dir) if args.data_dir else None,
                steps=steps,
                profile=args.profile,
                stamina_target=args.stamina_target,
                params=params,
                resume=bool(args.resume),
                auto_night_time=False if args.no_auto_night_time else None,
                stop_file=Path(args.stop_file) if args.stop_file else None,
                emit=emit,
            )
        finally:
            if handler is not None:
                root_logger.removeHandler(handler)
                root_logger.propagate = prev_propagate
        if not json_events:
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if result.get("ok"):
            return 0
        return 2 if result.get("stop_requested") else 1
    return 1
