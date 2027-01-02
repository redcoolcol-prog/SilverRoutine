"""SVHP 极简命令行入口：doctor / windows / shot / ocr / list / run。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path

import cv2

import svhp.tasks  # noqa: F401 - 确保内置任务完成注册
from svhp import __version__
from svhp.activities import discover_activities

discover_activities()
from svhp.capture import CaptureError, FrameSource, ImageFileSource, open_window_source
from svhp.config import (
    DAILY_LEDGER_PATH,
    DAILY_PROGRESS_PATH,
    DATA_DIR,
    LAUNCHER_PREFS_PATH,
    PIPELINES_PATH,
    REF_HEIGHT,
    REF_WIDTH,
    SAMPLES_DIR,
)
from svhp.diagnostics import detect_display_scale_percent, run_samples_check, save_failure_snapshot
from svhp.engine import BotContext, StopRequested, TaskTimeoutError, get_task, list_tasks
from svhp.errors import format_error_message
from svhp.input import DryRunInput, Win32Input
from svhp.launcher import ensure_game_running
from svhp.scheduler import (
    EXIT_BAD_ARGS,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USER_STOP,
    add_gui_launch_arguments,
    launch_options_from_namespace,
)
from svhp.vision import OcrEngine
from svhp.window import (
    bring_to_foreground,
    diagnose_window_geometry,
    enable_dpi_awareness,
    find_game_windows,
    get_foreground_window,
    is_admin,
)


def _pick_window_hwnd(explicit_hwnd: int | None) -> int:
    if explicit_hwnd:
        return int(explicit_hwnd)
    windows = [w for w in find_game_windows(include_minimized=False)]
    if not windows:
        raise CaptureError("未找到可见且未最小化的《白银之城》窗口，请先启动游戏")
    return windows[0].hwnd


def _cmd_doctor(_args: argparse.Namespace) -> int:
    deps = {}
    for pkg in ("cv2", "numpy", "mss", "PIL", "rapidocr", "onnxruntime", "windows_capture", "PySide6"):
        deps[pkg] = importlib.util.find_spec(pkg) is not None
    dpi_mode = enable_dpi_awareness()
    win_summaries = []
    for w in find_game_windows(include_minimized=True):
        geom = diagnose_window_geometry(w.client_width, w.client_height)
        win_summaries.append(
            {
                "client_size": f"{w.client_width}x{w.client_height}",
                "minimized": w.is_minimized,
                "geometry": geom.summary if not w.is_minimized else "minimized",
                "ok": (not w.is_minimized) and geom.ok,
            }
        )
    info = {
        "version": __version__,
        "python": sys.version.split()[0],
        "is_admin": is_admin(),
        "dpi_mode": dpi_mode,
        "display_scale_pct": detect_display_scale_percent(),
        "ref_canvas": f"{REF_WIDTH}x{REF_HEIGHT}",
        "dependencies": deps,
        "game_windows": win_summaries,
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_windows(_args: argparse.Namespace) -> int:
    enable_dpi_awareness()
    wins = find_game_windows()
    if not wins:
        print("未检测到《白银之城》窗口。")
        return 0
    for w in wins:
        geom = diagnose_window_geometry(w.client_width, w.client_height)
        print(
            f"HWND={w.hwnd} PID={w.pid} 标题={w.title!r} "
            f"客户区={w.client_width}x{w.client_height}@{w.client_origin} "
            f"体检={geom.summary} 前台={'是' if w.is_foreground else '否'} "
            f"最小化={'是' if w.is_minimized else '否'}"
        )
        if not w.is_minimized and not geom.ok:
            print(f"  └─ 建议：{geom.advice}")
    return 0


def _cmd_shot(args: argparse.Namespace) -> int:
    hwnd = _pick_window_hwnd(args.hwnd)
    source = open_window_source(hwnd, prefer=args.source)
    try:
        frame = source.grab()
    finally:
        source.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = frame.client_image if args.raw else frame.image
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        print("PNG 编码失败", file=sys.stderr)
        return 1
    out.write_bytes(buf.tobytes())
    print(f"已保存 {out}（来源={frame.source}, 尺寸={img.shape[1]}x{img.shape[0]}）")
    return 0


def _cmd_ocr(args: argparse.Namespace) -> int:
    src = ImageFileSource(args.image)
    frame = src.grab()
    roi = tuple(args.roi) if args.roi else None
    lines = OcrEngine().read(frame.image, roi=roi)
    if not lines:
        print("未识别到文字。")
        return 0
    for line in lines:
        print(f"[{line.confidence:.2f}] center={line.center} text={line.text}")
    return 0


def _cmd_list(_args: argparse.Namespace) -> int:
    for spec in list_tasks():
        print(f"{spec.id:16s} {spec.name} — {spec.description}")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from svhp.gui import launch_gui

    opts = launch_options_from_namespace(args)
    if opts.parse_error:
        print(opts.parse_error, file=sys.stderr)
        return EXIT_BAD_ARGS
    return launch_gui(launch_options=opts)


def _cmd_check_samples(args: argparse.Namespace) -> int:
    target_dir = Path(args.dir) if args.dir else SAMPLES_DIR
    report = run_samples_check(target_dir)
    if report["status"] == "empty":
        print(f"未找到离线样本清单（{target_dir / 'manifest.json'}），请先放入脱敏样本与 manifest.json。")
        return 0
    print(f"{'样本':28s} {'检查项':12s} {'期望':10s} {'实际':10s} {'耗时(ms)':>8s} {'结果'}")
    print("-" * 78)
    for item in report["items"]:
        flag = "PASS" if item["ok"] else "FAIL"
        print(
            f"{item['image'][:28]:28s} {item['check']:12s} {item['expect']:10s} "
            f"{item['actual']:10s} {item['elapsed_ms']:8.1f} {flag}"
        )
        if item["error"]:
            print(f"  └─ 错误: {item['error']}")
    total = report["total"]
    passed = report["passed"]
    rate = (passed / total * 100.0) if total else 0.0
    print(f"\n通过率：{passed}/{total} ({rate:.1f}%)")
    return 0 if passed == total else 1


def _cmd_run(args: argparse.Namespace) -> int:
    from svhp.tasks.stamina_data import apply_stamina_target_overrides

    apply_stamina_target_overrides()
    is_pipeline = args.task == "pipeline"
    spec = None if is_pipeline else get_task(args.task)
    dry_run = bool(args.image)
    if not dry_run and not is_admin():
        print("警告：当前未以管理员运行，《白银之城》官方启动器与游戏本体为管理员权限，模拟输入可能被系统拦截。", file=sys.stderr)

    source: FrameSource
    hwnd: int | None = None
    orig_fg = 0 if dry_run else get_foreground_window()
    if args.image:
        source = ImageFileSource(args.image)
    else:
        if args.hwnd:
            hwnd = int(args.hwnd)
        elif args.no_launch:
            hwnd = _pick_window_hwnd(None)
        else:
            win = ensure_game_running(args.launcher)
            hwnd = win.hwnd
        source = open_window_source(hwnd, prefer=args.source)

    backend = DryRunInput() if dry_run else Win32Input(hwnd=hwnd, auto_foreground=True, background_keys=True)
    ensure_fg = (lambda: bring_to_foreground(hwnd)) if (hwnd and not dry_run) else None
    ctx = BotContext(source, input_backend=backend, dry_run=dry_run, ensure_foreground=ensure_fg)

    try:
        if is_pipeline:
            from svhp.gui.prefs import load_launcher_prefs
            from svhp.pipeline import load_pipeline_store, run_pipeline
            from svhp.tasks.daily import DAILY_STEPS
            from svhp.tasks.stamina_data import resolve_weekly_stamina_queue

            prefs = load_launcher_prefs([s.id for s in DAILY_STEPS], LAUNCHER_PREFS_PATH)
            store = load_pipeline_store(PIPELINES_PATH, legacy_selected_steps=prefs.selected_steps)
            req_name = str(getattr(args, "pipeline", "") or "").strip()
            profile = store.find_profile(req_name) if req_name else store.active_profile()
            if profile is None:
                available = "、".join(p.name for p in store.profiles)
                raise RuntimeError(f"未找到名为「{req_name}」的任务编排方案（当前可用：{available}）")
            items = profile.enabled_items()
            if not items:
                raise RuntimeError(f"任务编排方案「{profile.name}」未勾选任何小任务")
            eff_queue = None
            if prefs.stamina_schedule_enabled:
                q_resolved, _pname, _wday, _src = resolve_weekly_stamina_queue(
                    prefs,
                    prefs.stamina_presets,
                    prefs.stamina_queue,
                    reset_hour=prefs.daily_reset_hour,
                )
                eff_queue = q_resolved or None
            summary = run_pipeline(
                ctx,
                items,
                profile_name=profile.name,
                auto_enter_world=not dry_run,
                stamina_target=prefs.stamina_target,
                stamina_queue=eff_queue,
                combat_config=prefs.combat,
                gift_config=prefs.gift,
                progress_path=DAILY_PROGRESS_PATH if not dry_run else None,
                ledger_path=DAILY_LEDGER_PATH if not dry_run else None,
                data_dir=DATA_DIR,
                resume=bool(getattr(args, "resume", False)),
                retry_failed_step=not dry_run,
                daily_reset_hour=prefs.daily_reset_hour,
            )
        elif args.task == "daily":
            from svhp.gui.prefs import load_launcher_prefs
            from svhp.tasks.daily import DAILY_STEPS, run_daily_steps
            from svhp.tasks.stamina_data import resolve_weekly_stamina_queue

            prefs = load_launcher_prefs([s.id for s in DAILY_STEPS], LAUNCHER_PREFS_PATH)
            eff_queue = None
            if prefs.stamina_schedule_enabled:
                q_resolved, _pname, _wday, _src = resolve_weekly_stamina_queue(
                    prefs,
                    prefs.stamina_presets,
                    prefs.stamina_queue,
                    reset_hour=prefs.daily_reset_hour,
                )
                eff_queue = q_resolved or None
            summary = run_daily_steps(
                ctx,
                auto_enter_world=not dry_run,
                stamina_target=prefs.stamina_target,
                stamina_queue=eff_queue,
                combat_config=prefs.combat,
                gift_config=prefs.gift,
                progress_path=DAILY_PROGRESS_PATH if not dry_run else None,
                ledger_path=DAILY_LEDGER_PATH if not dry_run else None,
                resume=bool(getattr(args, "resume", False)),
                retry_failed_step=not dry_run,
                daily_reset_hour=prefs.daily_reset_hour,
            )
        elif args.task == "gift":
            from svhp.gui.prefs import load_launcher_prefs
            from svhp.tasks.daily import DAILY_STEPS
            from svhp.tasks.gift import run_gift

            prefs = load_launcher_prefs([s.id for s in DAILY_STEPS], LAUNCHER_PREFS_PATH)
            summary = run_gift(ctx, gift_config=prefs.gift)
        else:
            assert spec is not None
            summary = spec.fn(ctx)
        print(summary)
        if isinstance(backend, DryRunInput) and backend.actions:
            print(f"离线回放计划动作（未发送）：{json.dumps(backend.actions, ensure_ascii=False)}")
        return EXIT_OK
    except StopRequested as exc:
        print(f"已停止: {format_error_message(exc, task_id=args.task)}", file=sys.stderr)
        return EXIT_USER_STOP
    except (TaskTimeoutError, CaptureError, RuntimeError) as exc:
        if not dry_run and isinstance(exc, (TaskTimeoutError, RuntimeError)):
            stats = ctx.ocr.cache_stats() if hasattr(ctx.ocr, "cache_stats") else None
            snap = save_failure_snapshot(args.task, exc, ctx.last_frame, ocr_stats=stats)
            if snap is not None:
                print(f"已保存脱敏诊断快照: {snap}", file=sys.stderr)
        print(f"已停止: {format_error_message(exc, task_id=args.task)}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        source.close()
        if orig_fg and hwnd and orig_fg != hwnd:
            bring_to_foreground(orig_fg, wait_s=0.6)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="svhp", description="SVHP · 《白银之城》轻量纯视觉一条龙框架")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="检查 Python 环境、权限与依赖")
    sub.add_parser("windows", help="列出当前检测到的《白银之城》窗口")
    sub.add_parser("list", help="列出已注册的自动化任务")
    p_gui = sub.add_parser("gui", help="启动极简 PySide6 单窗口日常启动器（支持命令行自动触发参数）")
    add_gui_launch_arguments(p_gui)

    p_shot = sub.add_parser("shot", help="捕获游戏客户区截图（默认归一化到 1920×1080）")
    p_shot.add_argument("--source", choices=("wgc", "mss"), default="wgc")
    p_shot.add_argument("--hwnd", type=int, default=None)
    p_shot.add_argument("--out", default=".tmp/client.png")
    p_shot.add_argument("--raw", action="store_true", help="保存原始客户区尺寸而非归一化画布")

    p_ocr = sub.add_parser("ocr", help="对本地图片执行全图或 ROI OCR 调试")
    p_ocr.add_argument("--image", required=True)
    p_ocr.add_argument("--roi", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))

    p_run = sub.add_parser("run", help="运行指定任务（daily / pipeline / 单步任务 ID；--image 仅离线调试）")
    p_run.add_argument("task", help="任务 ID（见 svhp list，或传入 pipeline 运行编排方案）")
    p_run.add_argument("--pipeline", default=None, help="仅针对 pipeline：指定要运行的编排方案名称或 ID（留空使用当前激活方案）")
    p_run.add_argument("--image", default=None, help="离线图片路径（回放调试，不发送真实键鼠）")
    p_run.add_argument("--source", choices=("wgc", "mss"), default="wgc")
    p_run.add_argument("--hwnd", type=int, default=None)
    p_run.add_argument("--launcher", default=None, help="官方启动器 Launcher.exe 路径（缺省自动探测）")
    p_run.add_argument("--no-launch", action="store_true", help="不自动启动游戏，仅接管已打开的游戏窗口")
    p_run.add_argument("--resume", action="store_true", help="仅针对 daily：从今日断点继续跳过已完成步骤")

    p_samples = sub.add_parser("check-samples", help="离线批量校验 .tmp/samples/ 中的脱敏样本清单")
    p_samples.add_argument("--dir", default=None, help="样本目录（默认 .tmp/samples）")

    from svhp.headless import add_headless_parser

    add_headless_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "headless":
        from svhp.headless import handle_headless

        return handle_headless(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    handlers = {
        "doctor": _cmd_doctor,
        "windows": _cmd_windows,
        "shot": _cmd_shot,
        "ocr": _cmd_ocr,
        "list": _cmd_list,
        "gui": _cmd_gui,
        "run": _cmd_run,
        "check-samples": _cmd_check_samples,
    }
    return handlers[args.cmd](args)
