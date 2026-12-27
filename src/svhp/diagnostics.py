"""脱敏失败诊断快照与离线样本回归自检。

隐私边界：
- 所有落盘快照先遮盖左下角 UID（x<0.25, y>0.95）与左上角 OSD（y<0.03）；
- 仅保存至已被 .gitignore 忽略的 .tmp/diagnostics/，并自动轮转保留最近 N 份；
- report.json 过滤账号/路径敏感片段，不记录 UID 或昵称。
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from svhp import __version__
from svhp.capture import CapturedFrame
from svhp.config import DIAGNOSTICS_DIR, SAMPLES_DIR
from svhp.engine import StopRequested, TaskTimeoutError
from svhp.vision import OcrEngine
from svhp.window import WindowInfo, diagnose_window_geometry

log = logging.getLogger("svhp")

DEFAULT_KEEP_LAST = 20
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_DIR_NAME_RE = re.compile(r"^\d{8}_\d{6}_\d{6}_[a-zA-Z0-9_-]+$")
_UID_TEXT_RE = re.compile(r"(UID\s*[:：]?\s*)\d{5,}", re.IGNORECASE)
_USER_PATH_RE = re.compile(r"([A-Za-z]:\\Users\\)[^\\/\s\"']+", re.IGNORECASE)


def mask_sensitive_regions(image: np.ndarray) -> np.ndarray:
    """遮盖左下角 UID（x<0.25, y>0.95）与左上角 OSD（y<0.03），返回新副本。"""
    masked = image.copy()
    if masked.size == 0 or masked.ndim < 2:
        return masked
    h, w = masked.shape[:2]
    # 左上角 OSD（y < 0.03）
    osd_y1 = max(1, int(round(h * 0.03)))
    masked[:osd_y1, :] = 0
    # 左下角 UID（x < 0.25, y > 0.95）
    uid_x1 = max(1, int(round(w * 0.25)))
    uid_y0 = min(h - 1, int(round(h * 0.95)))
    masked[uid_y0:, :uid_x1] = 0
    return masked


def sanitize_text(text: str) -> str:
    """脱敏异常文本中的潜在 UID 或用户目录名。"""
    s = str(text or "")
    s = _UID_TEXT_RE.sub(r"\1***", s)
    s = _USER_PATH_RE.sub(r"\1***", s)
    return s


def _prune_old_snapshots(root: Path, keep_last: int) -> int:
    if not root.exists():
        return 0
    keep = max(1, int(keep_last))
    dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and _DIR_NAME_RE.match(p.name)),
        key=lambda p: p.name,
    )
    removed = 0
    overflow = len(dirs) - keep
    for target in dirs[: max(0, overflow)]:
        try:
            shutil.rmtree(target)
            removed += 1
        except OSError:
            log.warning("清理旧诊断目录失败：%s", target.name)
    return removed


def _encode_png(image: np.ndarray) -> bytes | None:
    ok, buf = cv2.imencode(".png", image)
    return buf.tobytes() if ok else None


def save_failure_snapshot(
    task_id: str,
    exc: BaseException,
    frame: CapturedFrame | None,
    *,
    step_id: str = "",
    ocr_stats: dict[str, Any] | None = None,
    diagnostics_dir: Path = DIAGNOSTICS_DIR,
    keep_last: int = DEFAULT_KEEP_LAST,
) -> Path | None:
    """在超时或未预期运行时异常时落盘脱敏快照；用户急停直接跳过。"""
    if isinstance(exc, StopRequested):
        return None
    if not isinstance(exc, (TaskTimeoutError, RuntimeError)):
        return None

    try:
        safe_task = _SAFE_NAME_RE.sub("_", str(task_id or "task")).strip("_") or "task"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        snap_dir = Path(diagnostics_dir) / f"{stamp}_{safe_task}"
        snap_dir.mkdir(parents=True, exist_ok=True)

        has_frame = False
        client_size: list[int] | None = None
        frame_source = ""
        if frame is not None and getattr(frame, "image", None) is not None and frame.image.size > 0:
            masked = mask_sensitive_regions(frame.image)
            png_bytes = _encode_png(masked)
            if png_bytes is not None:
                (snap_dir / "frame.png").write_bytes(png_bytes)
                has_frame = True
            frame_source = str(getattr(frame, "source", "") or "")
            raw = getattr(frame, "client_image", None)
            if raw is not None and raw.ndim >= 2:
                client_size = [int(raw.shape[1]), int(raw.shape[0])]

        geom_ok: bool | None = None
        geom_ratio: str = ""
        if client_size is not None:
            geom = diagnose_window_geometry(client_size[0], client_size[1])
            geom_ok = geom.aspect_ok
            geom_ratio = geom.ratio_label

        report = {
            "app_version": __version__,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "task": safe_task,
            "step": str(step_id or ""),
            "error_type": type(exc).__name__,
            "reason": sanitize_text(str(exc)),
            "has_frame": has_frame,
            "frame_source": frame_source,
            "client_size": client_size,
            "aspect_ok": geom_ok,
            "aspect_ratio": geom_ratio,
            "ocr_cache": dict(ocr_stats) if ocr_stats else None,
        }
        (snap_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _prune_old_snapshots(Path(diagnostics_dir), keep_last=keep_last)
        return snap_dir
    except Exception as save_exc:
        log.warning("保存诊断快照失败（已忽略，不影响主异常）：%s", save_exc)
        return None


def _read_bgr(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取样本图片：{path.name}")
    return img


def _eval_sample(check: str, image: np.ndarray, ocr: OcrEngine) -> str:
    from svhp.tasks.battle_pass import is_battle_pass_ready
    from svhp.tasks.estate import inspect_estate_page
    from svhp.tasks.nav import detect_page
    from svhp.tasks.stamina import is_lilian_page
    from svhp.tasks.todo import inspect_todo_page

    key = str(check).strip().lower()
    if key == "detect_page":
        return detect_page(image, ocr).page
    if key == "todo":
        return inspect_todo_page(image, ocr).status
    if key == "estate":
        return inspect_estate_page(image, ocr).status
    if key == "battle_pass":
        return "ready" if is_battle_pass_ready(image, ocr) else "unknown"
    if key == "lilian":
        return "ready" if is_lilian_page(image, ocr) else "unknown"
    raise ValueError(f"不支持的样本检查类型：{check}")


def run_samples_check(
    samples_dir: Path = SAMPLES_DIR,
    *,
    ocr: OcrEngine | None = None,
) -> dict[str, Any]:
    """离线批量校验 .tmp/samples/ 下的脱敏样本清单（空目录友好返回）。"""
    root = Path(samples_dir)
    manifest_path = root / "manifest.json"
    if not root.exists() or not manifest_path.exists():
        return {"status": "empty", "dir": str(root), "total": 0, "passed": 0, "items": []}

    raw_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw_data.get("samples", []) if isinstance(raw_data, dict) else raw_data
    if not isinstance(entries, list) or not entries:
        return {"status": "empty", "dir": str(root), "total": 0, "passed": 0, "items": []}

    engine = ocr or OcrEngine()
    items: list[dict[str, Any]] = []
    passed = 0
    for entry in entries:
        img_name = str(entry.get("image", "")).strip()
        check = str(entry.get("check", "detect_page")).strip()
        expect = str(entry.get("expect", "")).strip()
        t0 = time.perf_counter()
        actual = ""
        error = ""
        ok = False
        try:
            img = _read_bgr(root / img_name)
            actual = _eval_sample(check, img, engine)
            ok = actual == expect
        except Exception as exc:
            error = sanitize_text(str(exc))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if ok:
            passed += 1
        items.append(
            {
                "image": img_name,
                "check": check,
                "expect": expect,
                "actual": actual,
                "ok": ok,
                "elapsed_ms": elapsed_ms,
                "error": error,
            }
        )

    return {
        "status": "ok" if passed == len(items) else "failed",
        "dir": str(root),
        "total": len(items),
        "passed": passed,
        "items": items,
        "ocr_cache": engine.cache_stats() if hasattr(engine, "cache_stats") else None,
    }


def load_latest_diagnostic_report(
    diagnostics_dir: Path = DIAGNOSTICS_DIR,
) -> tuple[str, dict[str, Any]] | None:
    """读取最近一份脱敏诊断快照的 (目录名, report.json 内容)；不存在时返回 None。"""
    root = Path(diagnostics_dir)
    if not root.exists():
        return None
    dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and _DIR_NAME_RE.match(p.name)),
        key=lambda p: p.name,
        reverse=True,
    )
    for d in dirs:
        rp = d / "report.json"
        if not rp.is_file():
            continue
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return d.name, data
        except Exception:
            continue
    return None


def _detect_os_info() -> str:
    """生成带 Windows Build 号的运行系统描述（区分 Win10 22H2 / Win11 23H2 / 24H2）。"""
    import platform
    import sys

    sys_name = platform.system()
    if sys_name == "Windows":
        getver = getattr(sys, "getwindowsversion", None)
        if getver is not None:
            try:
                ver = getver()
                build = int(ver.build)
                major = int(ver.major)
                if major == 10 and build >= 22000:
                    return f"Windows 11 (Build {build})"
                return f"Windows {platform.release()} (Build {build})"
            except Exception:
                pass
    return f"{sys_name} {platform.release()}".strip()


def build_issue_diagnostic_summary(
    *,
    app_version: str = __version__,
    python_version: str = "",
    os_info: str = "",
    is_admin_flag: bool | None = None,
    windows: list[WindowInfo] | None = None,
    diagnostics_dir: Path = DIAGNOSTICS_DIR,
    log_tail: str = "",
    max_log_lines: int = 20,
) -> str:
    """组装可直接粘贴到 GitHub Issue 的脱敏诊断摘要（绝不包含 UID 或用户名路径）。"""
    import sys

    py_ver = python_version or sys.version.split()[0]
    os_txt = os_info or _detect_os_info()
    lines = [
        "### SilverRoutine 脱敏诊断摘要",
        f"- 软件版本：`v{app_version}`",
        f"- 运行环境：`{os_txt}` / Python `{py_ver}`",
    ]
    if is_admin_flag is not None:
        lines.append(f"- 运行权限：`{'管理员' if is_admin_flag else '普通用户'}`")

    if windows:
        w = windows[0]
        if w.is_minimized:
            lines.append("- 游戏窗口：已检测到（当前最小化）")
        else:
            geom = diagnose_window_geometry(w.client_width, w.client_height)
            lines.append(
                f"- 游戏窗口：`{w.client_width}×{w.client_height}`（{geom.summary}，"
                f"{'前台' if w.is_foreground else '后台'}）"
            )
            if not geom.ok:
                lines.append(f"- 几何提示：{geom.advice}")
    else:
        lines.append("- 游戏窗口：当前未检测到运行中的游戏窗口")

    latest = load_latest_diagnostic_report(diagnostics_dir)
    if latest is not None:
        snap_name, report = latest
        lines.append("")
        lines.append(f"#### 最近一次脱敏失败快照（`{snap_name}`）")
        lines.append(f"- 任务 / 步骤：`{report.get('task', '')}` / `{report.get('step', '') or '-'}`")
        lines.append(f"- 错误类型：`{report.get('error_type', '')}`")
        lines.append(f"- 原因：{sanitize_text(str(report.get('reason', '')))}")
        if report.get("client_size"):
            cs = report["client_size"]
            ratio = report.get("aspect_ratio") or ""
            lines.append(f"- 快照客户区：`{cs[0]}×{cs[1]}`{f' ({ratio})' if ratio else ''}")

    tail_lines = [ln.strip() for ln in str(log_tail or "").splitlines() if ln.strip()]
    if tail_lines:
        clipped = [sanitize_text(ln) for ln in tail_lines[-max(1, int(max_log_lines)) :]]
        lines.append("")
        lines.append("#### 最近日志（已脱敏）")
        lines.append("```text")
        lines.extend(clipped)
        lines.append("```")

    return sanitize_text("\n".join(lines))
