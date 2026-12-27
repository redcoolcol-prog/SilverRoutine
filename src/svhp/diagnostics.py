"""脱敏失败诊断快照与离线样本回归自检。

隐私边界：
- 所有落盘快照先遮盖左下角 UID（x<0.25, y>0.95）与左上角 OSD（y<0.03）；
- 仅保存至已被 .gitignore 忽略的 .tmp/diagnostics/，并自动轮转保留最近 N 份；
- report.json 过滤账号/路径敏感片段，不记录 UID 或昵称。
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from svhp import __version__
from svhp.capture import CapturedFrame
from svhp.config import DIAGNOSTICS_DIR, LOGS_DIR, SAMPLES_DIR
from svhp.engine import StopRequested, TaskTimeoutError
from svhp.errors import classify_error, get_error_spec
from svhp.vision import OcrEngine
from svhp.window import WindowInfo, diagnose_window_geometry

log = logging.getLogger("svhp")

DEFAULT_KEEP_LAST = 20
DEFAULT_LOG_KEEP_LAST = 10
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_DIR_NAME_RE = re.compile(r"^\d{8}_\d{6}_\d{6}_[a-zA-Z0-9_-]+$")
_LOG_FILE_RE = re.compile(r"^session_\d{8}_\d{6}(?:_\d{6})?\.log$")
_UID_TEXT_RE = re.compile(r"(UID\s*[:：]?\s*)\d{5,}", re.IGNORECASE)
_USER_PATH_RE = re.compile(r"([A-Za-z]:\\Users\\)[^\\/\s\"']+", re.IGNORECASE)


def detect_display_scale_percent() -> int | None:
    """只读探测当前 Windows 系统显示缩放百分比（如 100 / 125 / 150），非 Windows 或失败返回 None。"""
    if os.name != "nt":
        return None
    try:
        import ctypes

        user32 = ctypes.windll.user32
        get_dpi = getattr(user32, "GetDpiForSystem", None)
        if get_dpi is not None:
            dpi = int(get_dpi())
            if 48 <= dpi <= 480:
                return int(round(dpi * 100.0 / 96.0))
        hdc = user32.GetDC(0)
        if hdc:
            try:
                dpi = int(ctypes.windll.gdi32.GetDeviceCaps(hdc, 88))  # LOGPIXELSX
                if 48 <= dpi <= 480:
                    return int(round(dpi * 100.0 / 96.0))
            finally:
                user32.ReleaseDC(0, hdc)
    except Exception:
        return None
    return None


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

        err_spec = classify_error(exc, task_id=safe_task, step_id=str(step_id or ""))
        scale_pct = detect_display_scale_percent()
        report = {
            "app_version": __version__,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "task": safe_task,
            "step": str(step_id or ""),
            "error_code": err_spec.code,
            "error_title": err_spec.title,
            "error_hint": err_spec.hint,
            "error_type": type(exc).__name__,
            "reason": sanitize_text(str(exc)),
            "has_frame": has_frame,
            "frame_source": frame_source,
            "client_size": client_size,
            "aspect_ok": geom_ok,
            "aspect_ratio": geom_ratio,
            "display_scale_pct": scale_pct,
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
    scale_pct = detect_display_scale_percent()
    scale_part = f" · 显示缩放 `{scale_pct}%`" if scale_pct is not None else ""
    lines = [
        "### SilverRoutine 脱敏诊断摘要",
        f"- 软件版本：`v{app_version}`",
        f"- 运行环境：`{os_txt}` / Python `{py_ver}`{scale_part}",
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
        err_code = str(report.get("error_code") or "").strip()
        err_title = str(report.get("error_title") or "").strip()
        if err_code:
            spec = get_error_spec(err_code)
            title_suffix = f"（{err_title}）" if err_title else ""
            lines.append(f"- 错误代码：`{err_code}`{title_suffix}")
            if spec is not None:
                lines.append(f"- 参考手册：{spec.doc_url}")
        lines.append(f"- 错误类型：`{report.get('error_type', '')}`")
        lines.append(f"- 原因：{sanitize_text(str(report.get('reason', '')))}")
        if report.get("frame_source"):
            lines.append(f"- 抓帧后端：`{report.get('frame_source')}`")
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


class SessionLogWriter:
    """按启动会话将 GUI 日志脱敏写入 data/logs/，自动滚动保留最近 N 份。"""

    def __init__(self, logs_dir: Path = LOGS_DIR, *, keep_last: int = DEFAULT_LOG_KEEP_LAST) -> None:
        self._dir = Path(logs_dir)
        self._keep_last = max(1, int(keep_last))
        self._path: Path | None = None
        self._fh = None
        self._init_file()

    @property
    def path(self) -> Path | None:
        return self._path

    def _init_file(self) -> None:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self._path = self._dir / f"session_{stamp}.log"
            self._fh = self._path.open("a", encoding="utf-8")
            self._prune()
        except OSError:
            self._fh = None
            self._path = None

    def _prune(self) -> None:
        try:
            files = sorted(
                (p for p in self._dir.iterdir() if p.is_file() and _LOG_FILE_RE.match(p.name)),
                key=lambda p: p.name,
            )
            overflow = len(files) - self._keep_last
            for old in files[: max(0, overflow)]:
                try:
                    old.unlink()
                except OSError:
                    pass
        except OSError:
            pass

    def write(self, line: str) -> None:
        if self._fh is None:
            return
        try:
            clean = sanitize_text(str(line or "").rstrip("\r\n"))
            if clean:
                self._fh.write(clean + "\n")
                self._fh.flush()
        except OSError:
            pass

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None


@dataclass(frozen=True)
class EnvCheckItem:
    """一键环境体检单项结论。"""

    name: str
    status: str  # "ok" | "warn" | "error"
    summary: str
    error_code: str = ""
    advice: str = ""


def _default_probe_capture(hwnd: int) -> tuple[bool, str, str]:
    """对可见游戏窗口做一次只读单帧探测，返回 (是否成功, 抓帧后端, 报错信息)。"""
    from svhp.capture import BlackFrameError, open_window_source

    src = None
    try:
        src = open_window_source(hwnd, prefer="wgc")
        frame = src.grab()
        return True, str(getattr(frame, "source", src.kind) or src.kind), ""
    except BlackFrameError as exc:
        return False, "black", str(exc)
    except Exception as exc:  # noqa: BLE001
        return False, "", str(exc)
    finally:
        if src is not None:
            try:
                src.close()
            except Exception:
                pass


def run_environment_check(
    *,
    launcher_path: str | Path | None = None,
    is_admin_fn: Callable[[], bool] | None = None,
    find_windows_fn: Callable[[], list[WindowInfo]] | None = None,
    resolve_launcher_fn: Callable[[str | Path | None], Path | None] | None = None,
    probe_capture_fn: Callable[[int], tuple[bool, str, str]] | None = None,
    find_spec_fn: Callable[[str], object] | None = None,
    os_info: str = "",
    display_scale_pct: int | None = -1,
) -> list[EnvCheckItem]:
    """执行轻量纯只读一键环境体检（GUI 与 CLI 共用，支持依赖注入做离线单测）。"""
    from svhp.launcher import resolve_launcher_path
    from svhp.window import find_game_windows, is_admin

    check_admin = is_admin_fn or is_admin
    check_windows = find_windows_fn or (lambda: find_game_windows(include_minimized=True))
    check_launcher = resolve_launcher_fn or resolve_launcher_path
    check_capture = probe_capture_fn or _default_probe_capture
    check_spec = find_spec_fn or importlib.util.find_spec

    items: list[EnvCheckItem] = []

    # 1. 管理员权限
    admin_ok = bool(check_admin())
    if admin_ok:
        items.append(EnvCheckItem("运行权限", "ok", "已以管理员身份运行"))
    else:
        spec = get_error_spec("SR-1001")
        items.append(
            EnvCheckItem(
                "运行权限",
                "warn",
                "当前为普通用户权限，键鼠模拟大概率被游戏拦截",
                error_code="SR-1001",
                advice=spec.hint if spec else "",
            )
        )

    # 2. 系统版本与显示缩放
    os_txt = os_info or _detect_os_info()
    scale = detect_display_scale_percent() if display_scale_pct == -1 else display_scale_pct
    if scale is None or scale == 100:
        items.append(EnvCheckItem("系统与显示缩放", "ok", f"{os_txt}" + (f" · 缩放 {scale}%" if scale else "")))
    else:
        items.append(
            EnvCheckItem(
                "系统与显示缩放",
                "ok",
                f"{os_txt} · 系统缩放 {scale}%（已启用 Per-Monitor DPI 感知）",
                advice="如遇极端高分屏点击偏移，可尝试保持游戏 16:9 窗口化或 100% 缩放对比。",
            )
        )

    # 3. 官方启动器绑定
    found_launcher = check_launcher(launcher_path)
    if found_launcher is not None:
        items.append(EnvCheckItem("官方启动器", "ok", f"已就绪（{found_launcher.name}）"))
    else:
        spec = get_error_spec("SR-2001")
        items.append(
            EnvCheckItem(
                "官方启动器",
                "warn",
                "未探测到 Launcher.exe（仅影响未开游戏时自动拉起）",
                error_code="SR-2001",
                advice=spec.hint if spec else "",
            )
        )

    # 4. 游戏窗口与 16:9 几何比例
    wins = list(check_windows() or [])
    visible_win: WindowInfo | None = None
    if not wins:
        items.append(
            EnvCheckItem(
                "游戏窗口",
                "warn",
                "当前未检测到运行中的《白银之城》窗口",
                error_code="SR-1002",
                advice="如已绑定官方启动器，点出发将自动拉起；否则请先手动启动游戏。",
            )
        )
    else:
        w = wins[0]
        if w.is_minimized:
            spec = get_error_spec("SR-1002")
            items.append(
                EnvCheckItem(
                    "游戏窗口",
                    "warn",
                    "已检测到游戏窗口，但当前处于最小化状态",
                    error_code="SR-1002",
                    advice=spec.hint if spec else "",
                )
            )
        else:
            visible_win = w
            geom = diagnose_window_geometry(w.client_width, w.client_height)
            if geom.ok:
                items.append(EnvCheckItem("游戏窗口", "ok", f"{w.client_width}×{w.client_height}（{geom.ratio_label}）"))
            else:
                items.append(
                    EnvCheckItem(
                        "游戏窗口",
                        "warn",
                        f"{w.client_width}×{w.client_height} · {geom.summary}",
                        error_code="SR-1003",
                        advice=geom.advice,
                    )
                )

    # 5. 画面抓取能力（依赖 + 若游戏可见则实测 1 帧）
    has_wgc = check_spec("windows_capture") is not None
    has_mss = check_spec("mss") is not None
    if visible_win is not None:
        ok_cap, backend, cap_err = check_capture(visible_win.hwnd)
        if ok_cap:
            items.append(EnvCheckItem("画面抓取", "ok", f"单帧实测正常（后端：{backend or 'ok'}）"))
        elif backend == "black":
            spec = get_error_spec("SR-3002")
            items.append(
                EnvCheckItem(
                    "画面抓取",
                    "error",
                    "抓到全黑画面，可能处于过场或独占全屏",
                    error_code="SR-3002",
                    advice=spec.hint if spec else "",
                )
            )
        else:
            spec = get_error_spec("SR-3001")
            items.append(
                EnvCheckItem(
                    "画面抓取",
                    "error",
                    f"单帧抓取失败：{sanitize_text(cap_err) or '未知原因'}",
                    error_code="SR-3001",
                    advice=spec.hint if spec else "",
                )
            )
    elif has_wgc or has_mss:
        backends = [name for name, ok in (("WGC", has_wgc), ("MSS", has_mss)) if ok]
        items.append(EnvCheckItem("画面抓取", "ok", f"后端就绪（{' / '.join(backends)}，待游戏开启后实测）"))
    else:
        spec = get_error_spec("SR-3001")
        items.append(
            EnvCheckItem(
                "画面抓取",
                "error",
                "未检测到可用抓帧组件（windows_capture / mss）",
                error_code="SR-3001",
                advice=spec.hint if spec else "",
            )
        )

    # 6. 视觉与 OCR 引擎
    missing_vis = [pkg for pkg in ("cv2", "rapidocr", "onnxruntime") if check_spec(pkg) is None]
    if not missing_vis:
        items.append(EnvCheckItem("视觉 OCR 引擎", "ok", "OpenCV + RapidOCR 组件完整"))
    else:
        spec = get_error_spec("SR-3003")
        items.append(
            EnvCheckItem(
                "视觉 OCR 引擎",
                "error",
                f"缺少视觉依赖：{', '.join(missing_vis)}",
                error_code="SR-3003",
                advice=spec.hint if spec else "",
            )
        )

    return items


def format_environment_check_report(items: list[EnvCheckItem], *, app_version: str = __version__) -> str:
    """将环境体检结果格式化为脱敏纯文本摘要，便于复制反馈。"""
    status_mark = {"ok": "✓ 通过", "warn": "⚠ 提醒", "error": "✕ 异常"}
    lines = [f"SilverRoutine v{app_version} 一键环境体检报告"]
    for it in items:
        code_part = f" [{it.error_code}]" if it.error_code else ""
        lines.append(f"- {it.name}：{status_mark.get(it.status, it.status)}{code_part} — {it.summary}")
        if it.advice:
            lines.append(f"  建议：{it.advice}")
    return sanitize_text("\n".join(lines))
