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
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from svhp import __version__
from svhp.capture import CapturedFrame
from svhp.config import APP_ROOT, DATA_DIR, DIAGNOSTICS_DIR, LOGS_DIR, SAMPLES_DIR, is_high_performance_mode
from svhp.engine import StopRequested, TaskTimeoutError
from svhp.errors import classify_error, get_error_spec
from svhp.vision import OcrEngine
from svhp.window import WindowInfo, describe_aspect_ratio, diagnose_window_geometry

log = logging.getLogger("svhp")

DEFAULT_KEEP_LAST = 20
DEFAULT_LOG_KEEP_LAST = 10
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_DIR_NAME_RE = re.compile(r"^\d{8}_\d{6}_\d{6}_[a-zA-Z0-9_-]+$")
_LOG_FILE_RE = re.compile(r"^session_\d{8}_\d{6}(?:_\d{6})?\.log$")
_FULL_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\s|$)")
_TIME_ONLY_TS_RE = re.compile(r"^\d{2}:\d{2}:\d{2}(?:\s|$)")
_UID_TEXT_RE = re.compile(r"(UID\s*[:：]?\s*)\d{5,}", re.IGNORECASE)
_USER_PATH_RE = re.compile(r"([A-Za-z]:\\Users\\)[^\\/\s\"']+", re.IGNORECASE)
_POSIX_USER_PATH_RE = re.compile(r"(/Users/|/home/)[^/\s\"']+")
_SECRET_KV_RE = re.compile(
    r"((?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|password|passwd|webhook(?:_url)?)\s*[:=]\s*[\"']?)([^\s\"'&,;}{]+)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")
_SENSITIVE_JSON_KEYS = (
    "api_key",
    "apikey",
    "secret",
    "token",
    "webhook",
    "password",
    "passwd",
    "authorization",
    "cookie",
    "bark_url",
    "sendkey",
)


@dataclass(frozen=True)
class MonitorDisplayInfo:
    """只读显示器几何与缩放摘要（用于多屏与超宽屏比例体检）。"""

    name: str
    width: int
    height: int
    is_primary: bool = True
    scale_pct: int | None = None
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def ratio_label(self) -> str:
        return describe_aspect_ratio(self.width, self.height)

    @property
    def aspect_ok(self) -> bool:
        from svhp.coords import aspect_ratio_ok

        return aspect_ratio_ok(self.width, self.height)


def detect_hdr_enabled() -> bool | None:
    """只读检测 Windows 是否存在开启 HDR（Advanced Color）的激活显示器；非 Windows 或异常安全返回 None。"""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class _RATIONAL(ctypes.Structure):
            _fields_ = [("Numerator", wintypes.UINT), ("Denominator", wintypes.UINT)]

        class _PATH_SOURCE_INFO(ctypes.Structure):
            _fields_ = [
                ("adapterId", _LUID),
                ("id", wintypes.UINT),
                ("modeInfoIdx", wintypes.UINT),
                ("statusFlags", wintypes.UINT),
            ]

        class _PATH_TARGET_INFO(ctypes.Structure):
            _fields_ = [
                ("adapterId", _LUID),
                ("id", wintypes.UINT),
                ("modeInfoIdx", wintypes.UINT),
                ("outputTechnology", wintypes.UINT),
                ("rotation", wintypes.UINT),
                ("scaling", wintypes.UINT),
                ("refreshRate", _RATIONAL),
                ("scanLineOrdering", wintypes.UINT),
                ("targetAvailable", wintypes.BOOL),
                ("statusFlags", wintypes.UINT),
            ]

        class _PATH_INFO(ctypes.Structure):
            _fields_ = [
                ("sourceInfo", _PATH_SOURCE_INFO),
                ("targetInfo", _PATH_TARGET_INFO),
                ("flags", wintypes.UINT),
            ]

        class _MODE_INFO(ctypes.Structure):
            _fields_ = [
                ("infoType", wintypes.UINT),
                ("id", wintypes.UINT),
                ("adapterId", _LUID),
                ("payload", ctypes.c_byte * 48),
            ]

        class _DEVICE_INFO_HEADER(ctypes.Structure):
            _fields_ = [
                ("type", wintypes.UINT),
                ("size", wintypes.UINT),
                ("adapterId", _LUID),
                ("id", wintypes.UINT),
            ]

        class _GET_ADVANCED_COLOR_INFO(ctypes.Structure):
            _fields_ = [
                ("header", _DEVICE_INFO_HEADER),
                ("value", wintypes.UINT),
                ("colorEncoding", wintypes.UINT),
                ("bitsPerColorChannel", wintypes.UINT),
            ]

        user32 = ctypes.windll.user32
        QDC_ONLY_ACTIVE_PATHS = 0x00000002
        DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO = 9

        num_paths = wintypes.UINT(0)
        num_modes = wintypes.UINT(0)
        if user32.GetDisplayConfigBufferSizes(
            QDC_ONLY_ACTIVE_PATHS, ctypes.byref(num_paths), ctypes.byref(num_modes)
        ) != 0:
            return None
        if num_paths.value <= 0:
            return None

        paths = (_PATH_INFO * num_paths.value)()
        modes = (_MODE_INFO * max(1, num_modes.value))()
        if user32.QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            ctypes.byref(num_paths),
            paths,
            ctypes.byref(num_modes),
            modes,
            None,
        ) != 0:
            return None

        queried_any = False
        for idx in range(num_paths.value):
            target = paths[idx].targetInfo
            info = _GET_ADVANCED_COLOR_INFO()
            info.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO
            info.header.size = ctypes.sizeof(_GET_ADVANCED_COLOR_INFO)
            info.header.adapterId = target.adapterId
            info.header.id = target.id
            if user32.DisplayConfigGetDeviceInfo(ctypes.byref(info.header)) == 0:
                queried_any = True
                # bit 1 (0x2) 表示 advancedColorEnabled（HDR 开启）
                if bool(info.value & 0x2):
                    return True
        return False if queried_any else None
    except Exception:
        return None


def detect_display_monitors() -> list[MonitorDisplayInfo]:
    """只读枚举当前系统显示器分辨率、主副屏与缩放比例；非 Windows 或异常安全返回空列表。"""
    if os.name != "nt":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        class _MONITORINFOEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32),
            ]

        user32 = ctypes.windll.user32
        try:
            shcore = ctypes.windll.shcore
            get_dpi_for_mon = getattr(shcore, "GetDpiForMonitor", None)
        except Exception:
            get_dpi_for_mon = None

        monitors: list[MonitorDisplayInfo] = []
        cb_type = ctypes.WINFUNCTYPE(
            wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
        )

        @cb_type
        def _enum_cb(hmon, _hdc, _lprect, _lparam) -> bool:
            mi = _MONITORINFOEXW()
            mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
            if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                return True
            r = mi.rcMonitor
            w = max(0, int(r.right - r.left))
            h = max(0, int(r.bottom - r.top))
            scale_pct: int | None = None
            if get_dpi_for_mon is not None:
                try:
                    dx = wintypes.UINT(0)
                    dy = wintypes.UINT(0)
                    if get_dpi_for_mon(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0 and 48 <= dx.value <= 480:
                        scale_pct = int(round(dx.value * 100.0 / 96.0))
                except Exception:
                    scale_pct = None
            monitors.append(
                MonitorDisplayInfo(
                    name=str(mi.szDevice or f"Display{len(monitors) + 1}"),
                    width=w,
                    height=h,
                    is_primary=bool(mi.dwFlags & 1),
                    scale_pct=scale_pct,
                    rect=(int(r.left), int(r.top), int(r.right), int(r.bottom)),
                )
            )
            return True

        user32.EnumDisplayMonitors(0, 0, _enum_cb, 0)
        return monitors
    except Exception:
        return []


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
    """脱敏异常文本中的潜在 UID、用户目录名与密钥/令牌片段。"""
    s = str(text or "")
    s = _UID_TEXT_RE.sub(r"\1***", s)
    s = _USER_PATH_RE.sub(r"\1***", s)
    s = _POSIX_USER_PATH_RE.sub(r"\1***", s)
    s = _BEARER_RE.sub(r"\1***", s)
    s = _SK_KEY_RE.sub("sk-***", s)
    s = _SECRET_KV_RE.sub(r"\1***", s)
    return s


def _is_sensitive_key(key: str) -> bool:
    low = str(key or "").strip().lower()
    return any(tok in low for tok in _SENSITIVE_JSON_KEYS)


def sanitize_json_data(obj: Any) -> Any:
    """递归脱敏 JSON 对象：抹除敏感密钥字段值并脱敏所有文本路径/UID。"""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if _is_sensitive_key(ks):
                out[ks] = "[REDACTED]" if str(v or "").strip() else ""
            else:
                out[ks] = sanitize_json_data(v)
        return out
    if isinstance(obj, list):
        return [sanitize_json_data(item) for item in obj]
    if isinstance(obj, str):
        return sanitize_text(obj)
    return obj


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


def _resolve_date_for_time_only(hms: str, current: datetime) -> str:
    """为仅含 HH:MM:SS 的日志行补全日期，自动纠正跨午夜瞬间（23:55~23:59 落到 00:00~00:05）的日期偏移。"""
    try:
        hh, mm, ss = (int(part) for part in hms.split(":"))
        line_sec = hh * 3600 + mm * 60 + ss
        now_sec = current.hour * 3600 + current.minute * 60 + current.second
        if now_sec < 300 and line_sec > 86100:
            return (current - timedelta(days=1)).strftime("%Y-%m-%d")
    except Exception:
        pass
    return current.strftime("%Y-%m-%d")


def format_session_log_line(line: str, *, now: datetime | None = None) -> str:
    """将单行日志脱敏并统一规范为以 `YYYY-MM-DD HH:MM:SS` 开头的格式。"""
    clean = sanitize_text(str(line or "").rstrip("\r\n"))
    if not clean.strip():
        return ""
    if _FULL_TS_RE.match(clean):
        return clean
    current = now or datetime.now()
    if _TIME_ONLY_TS_RE.match(clean):
        date_str = _resolve_date_for_time_only(clean[:8], current)
        return f"{date_str} {clean}"
    return f"{current.strftime('%Y-%m-%d %H:%M:%S')} {clean}"


def format_session_log_lines(text: str, *, now: datetime | None = None) -> list[str]:
    """将单行或多行日志脱敏并拆分为严格每行都以 `YYYY-MM-DD HH:MM:SS` 开头的列表。"""
    raw = str(text or "")
    if not raw.strip():
        return []
    current = now or datetime.now()
    out: list[str] = []
    inherited_ts: str | None = None
    for part in raw.splitlines():
        if not part.strip():
            continue
        formatted = format_session_log_line(part, now=current)
        if not formatted:
            continue
        if inherited_ts is None:
            inherited_ts = formatted[:19]
            out.append(formatted)
        elif _FULL_TS_RE.match(part.lstrip()) or _TIME_ONLY_TS_RE.match(part.lstrip()):
            out.append(formatted)
        else:
            out.append(f"{inherited_ts} {sanitize_text(part.rstrip())}")
    return out


class SessionLogWriter:
    """按启动会话将 GUI 日志脱敏写入 data/logs/，自动滚动保留最近 N 份。

    当 ``mirror_latest=True`` 时，同时以覆写模式（清空旧内容）维护固定路径的
    ``latest.log``，供 AUTO-MAS 等外部聚合调度器的日志监控管线稳定读取。
    """

    def __init__(
        self,
        logs_dir: Path = LOGS_DIR,
        *,
        keep_last: int = DEFAULT_LOG_KEEP_LAST,
        mirror_latest: bool = False,
        latest_path: Path | None = None,
    ) -> None:
        self._dir = Path(logs_dir)
        self._keep_last = max(1, int(keep_last))
        self._mirror_latest = bool(mirror_latest)
        self._configured_latest_path = Path(latest_path) if latest_path is not None else None
        self._path: Path | None = None
        self._latest_path: Path | None = None
        self._fh = None
        self._latest_fh = None
        self._init_file()

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def latest_path(self) -> Path | None:
        return self._latest_path

    def _init_file(self) -> None:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            now = datetime.now()
            candidate = self._dir / f"session_{now.strftime('%Y%m%d_%H%M%S_%f')}.log"
            offset = 0
            while candidate.exists() and offset < 1000:
                offset += 1
                cand_dt = now + timedelta(microseconds=offset)
                candidate = self._dir / f"session_{cand_dt.strftime('%Y%m%d_%H%M%S_%f')}.log"
            self._path = candidate
            self._fh = self._path.open("a", encoding="utf-8")
            self._prune()
        except OSError:
            self._fh = None
            self._path = None

        if self._mirror_latest:
            target = self._configured_latest_path or (self._dir / "latest.log")
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                self._latest_fh = target.open("w", encoding="utf-8")
                self._latest_fh.flush()
                self._latest_path = target
            except OSError:
                self._latest_fh = None
                self._latest_path = None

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
        if self._fh is None and self._latest_fh is None:
            return
        lines = format_session_log_lines(line)
        if not lines:
            return
        payload = "\n".join(lines) + "\n"
        if self._fh is not None:
            try:
                self._fh.write(payload)
                self._fh.flush()
            except OSError:
                pass
        if self._latest_fh is not None:
            try:
                self._latest_fh.write(payload)
                self._latest_fh.flush()
            except OSError:
                pass

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except OSError:
                pass
            self._fh = None
        if self._latest_fh is not None:
            try:
                self._latest_fh.flush()
                self._latest_fh.close()
            except OSError:
                pass
            self._latest_fh = None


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


def _monitor_containing_window(
    monitors: list[MonitorDisplayInfo],
    win: WindowInfo | None,
) -> MonitorDisplayInfo | None:
    if not monitors:
        return None
    if win is not None and not win.is_minimized and win.client_width > 0 and win.client_height > 0:
        cx = win.client_origin[0] + win.client_width // 2
        cy = win.client_origin[1] + win.client_height // 2
        for m in monitors:
            l, t, r, b = m.rect
            if l < r and t < b and l <= cx < r and t <= cy < b:
                return m
    for m in monitors:
        if m.is_primary:
            return m
    return monitors[0]


def run_environment_check(
    *,
    launcher_path: str | Path | None = None,
    is_admin_fn: Callable[[], bool] | None = None,
    find_windows_fn: Callable[[], list[WindowInfo]] | None = None,
    resolve_launcher_fn: Callable[[str | Path | None], Path | None] | None = None,
    probe_capture_fn: Callable[[int], tuple[bool, str, str]] | None = None,
    find_spec_fn: Callable[[str], object] | None = None,
    detect_hdr_fn: Callable[[], bool | None] | None = None,
    detect_monitors_fn: Callable[[], list[MonitorDisplayInfo]] | None = None,
    os_info: str = "",
    display_scale_pct: int | None = -1,
    capture_mode: str = "",
    perf_profile: str = "",
    theme_id: str = "",
) -> list[EnvCheckItem]:
    """执行轻量纯只读一键环境体检（GUI 与 CLI 共用，支持依赖注入做离线单测）。"""
    from svhp.launcher import resolve_launcher_path
    from svhp.window import find_game_windows, is_admin

    check_admin = is_admin_fn or is_admin
    check_windows = find_windows_fn or (lambda: find_game_windows(include_minimized=True))
    check_launcher = resolve_launcher_fn or resolve_launcher_path
    check_capture = probe_capture_fn or _default_probe_capture
    check_spec = find_spec_fn or importlib.util.find_spec
    check_hdr = detect_hdr_fn or detect_hdr_enabled
    check_monitors = detect_monitors_fn or detect_display_monitors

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

    # 7. HDR 显示状态（色偏与手牌识别风险提示）
    try:
        hdr_on = check_hdr()
    except Exception:
        hdr_on = None
    if hdr_on is True:
        items.append(
            EnvCheckItem(
                "HDR 显示状态",
                "warn",
                "检测到显示器已开启 Windows HDR，可能导致部分画面色偏或红藤手牌识别率下降",
                advice="建议为游戏关闭 Windows Auto HDR，或在「红藤秘弈」中开启低亮度/色温自适应。",
            )
        )
    elif hdr_on is False:
        items.append(EnvCheckItem("HDR 显示状态", "ok", "未开启 HDR（色彩标准）"))
    else:
        items.append(EnvCheckItem("HDR 显示状态", "ok", "未检测到 HDR 或系统未上报"))

    # 8. 多屏 / 带鱼屏比例提示
    try:
        monitors = list(check_monitors() or [])
    except Exception:
        monitors = []
    target_mon = _monitor_containing_window(monitors, visible_win)
    if target_mon is not None:
        non_16_9 = not target_mon.aspect_ok
        high_dpi_secondary = (
            visible_win is not None
            and len(monitors) > 1
            and (not target_mon.is_primary)
            and (target_mon.scale_pct is not None and target_mon.scale_pct > 100)
        )
        if non_16_9:
            items.append(
                EnvCheckItem(
                    "显示器比例与多屏",
                    "warn",
                    f"目标显示器为 {target_mon.width}×{target_mon.height}（{target_mon.ratio_label}，非标准 16:9）",
                    advice="若游戏全屏运行在非 16:9 显示器上，请在「设置」点击「一键规范 16:9 游戏窗口」切为标准窗口化。",
                )
            )
        elif high_dpi_secondary:
            items.append(
                EnvCheckItem(
                    "显示器比例与多屏",
                    "warn",
                    f"多屏环境（{len(monitors)} 屏）：游戏位于高缩放副屏（缩放 {target_mon.scale_pct}%）",
                    advice="跨屏混用不同 DPI 缩放偶发坐标微偏，建议移至主屏或点击「一键规范 16:9 游戏窗口」。",
                )
            )
        else:
            multi_prefix = f"{len(monitors)} 屏 · " if len(monitors) > 1 else ""
            items.append(
                EnvCheckItem(
                    "显示器比例与多屏",
                    "ok",
                    f"{multi_prefix}目标屏 {target_mon.width}×{target_mon.height}（{target_mon.ratio_label}）",
                )
            )
    else:
        items.append(EnvCheckItem("显示器比例与多屏", "ok", "常规显示环境"))

    # 9. 运行配置摘要（启动器 / 捕获模式 / 性能与主题）
    cfg_parts: list[str] = []
    if found_launcher is not None:
        cfg_parts.append(f"启动器={found_launcher.name}")
    elif launcher_path:
        cfg_parts.append(f"启动器={sanitize_text(str(launcher_path))}")
    else:
        cfg_parts.append("启动器=自动探测")
    cfg_parts.append(f"捕获模式={capture_mode or 'auto'}")
    if perf_profile:
        cfg_parts.append(f"性能档位={perf_profile}")
    if is_high_performance_mode():
        cfg_parts.append("高性能并行OCR=开")
    if theme_id:
        cfg_parts.append(f"主题={theme_id}")
    items.append(EnvCheckItem("运行配置摘要", "ok", " · ".join(cfg_parts)))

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


def _sanitize_json_file_bytes(path: Path) -> bytes | None:
    """读取 JSON 文件并返回脱敏后的 UTF-8 字节串；读取失败返回 None。"""
    if not path.is_file():
        return None
    try:
        raw_txt = path.read_text(encoding="utf-8", errors="replace")
        parsed = json.loads(raw_txt)
        clean = sanitize_json_data(parsed)
        return json.dumps(clean, ensure_ascii=False, indent=2).encode("utf-8")
    except Exception:
        try:
            return sanitize_text(path.read_text(encoding="utf-8", errors="replace")).encode("utf-8")
        except OSError:
            return None


def export_diagnostic_bundle(
    output_path: Path | None = None,
    *,
    app_root: Path | None = None,
    data_dir: Path | None = None,
    logs_dir: Path | None = None,
    diagnostics_dir: Path | None = None,
    env_items: list[EnvCheckItem] | None = None,
    extra_summary: dict[str, Any] | None = None,
    max_snapshots: int = 3,
) -> Path:
    """一键打包脱敏诊断包（.zip），严格白名单排除 notifier.json 与全部敏感密钥/UID/用户名路径。"""
    root = Path(app_root) if app_root is not None else APP_ROOT
    d_dir = Path(data_dir) if data_dir is not None else (root / "data" if app_root is not None else DATA_DIR)
    l_dir = Path(logs_dir) if logs_dir is not None else (d_dir / "logs" if app_root is not None else LOGS_DIR)
    diag_dir = (
        Path(diagnostics_dir)
        if diagnostics_dir is not None
        else (root / ".tmp" / "diagnostics" if app_root is not None else DIAGNOSTICS_DIR)
    )

    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = root / ".tmp" / f"SilverRoutine_Diag_{stamp}.zip"
    else:
        out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 环境体检报告与运行摘要
    items = list(env_items) if env_items is not None else run_environment_check()
    env_lines = [format_environment_check_report(items, app_version=__version__)]
    env_lines.append("")
    env_lines.append("### 运行环境附加信息")
    env_lines.append(f"- 导出时间：{datetime.now().isoformat(timespec='seconds')}")
    env_lines.append(f"- 操作系统：{_detect_os_info()}")
    if extra_summary:
        for k, v in extra_summary.items():
            if _is_sensitive_key(str(k)):
                continue
            env_lines.append(f"- {k}：{sanitize_text(str(v))}")
    env_txt = sanitize_text("\n".join(env_lines)) + "\n"

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("env_check.txt", env_txt.encode("utf-8"))

        # 2. 脱敏日志：latest.log + 最近 1 份 session_*.log
        if l_dir.is_dir():
            latest_log = l_dir / "latest.log"
            if latest_log.is_file():
                try:
                    raw = latest_log.read_text(encoding="utf-8", errors="replace")
                    zf.writestr("logs/latest.log", sanitize_text(raw).encode("utf-8"))
                except OSError:
                    pass
            session_files = sorted(
                (p for p in l_dir.iterdir() if p.is_file() and _LOG_FILE_RE.match(p.name)),
                key=lambda p: p.name,
                reverse=True,
            )
            if session_files:
                newest_session = session_files[0]
                try:
                    raw = newest_session.read_text(encoding="utf-8", errors="replace")
                    zf.writestr(f"logs/{newest_session.name}", sanitize_text(raw).encode("utf-8"))
                except OSError:
                    pass

        # 3. 最近最多 max_snapshots 份脱敏失败快照（图片与 report.json 均二次核验脱敏）
        limit = max(0, int(max_snapshots))
        if limit > 0 and diag_dir.is_dir():
            snap_dirs = sorted(
                (p for p in diag_dir.iterdir() if p.is_dir() and _DIR_NAME_RE.match(p.name)),
                key=lambda p: p.name,
                reverse=True,
            )[:limit]
            for sdir in snap_dirs:
                rp = sdir / "report.json"
                rp_bytes = _sanitize_json_file_bytes(rp)
                if rp_bytes is not None:
                    zf.writestr(f"snapshots/{sdir.name}/report.json", rp_bytes)
                fp = sdir / "frame.png"
                if fp.is_file():
                    try:
                        img = _read_bgr(fp)
                        remasked = mask_sensitive_regions(img)
                        png_bytes = _encode_png(remasked)
                        if png_bytes is not None:
                            zf.writestr(f"snapshots/{sdir.name}/frame.png", png_bytes)
                    except Exception:
                        pass

        # 4. 严格白名单脱敏配置（绝不打包 notifier.json 等推送密钥文件）
        config_whitelist: tuple[tuple[Path, str], ...] = (
            (d_dir / "launcher_prefs.json", "configs/launcher_prefs_sanitized.json"),
            (d_dir / "pipelines.json", "configs/pipelines_sanitized.json"),
            (d_dir / "activities" / "redvine.json", "configs/redvine_sanitized.json"),
            (d_dir / "redvine.json", "configs/redvine_sanitized.json"),
        )
        written_arcnames: set[str] = set()
        for src_cfg, arc_name in config_whitelist:
            if arc_name in written_arcnames or src_cfg.name.lower() == "notifier.json":
                continue
            cfg_bytes = _sanitize_json_file_bytes(src_cfg)
            if cfg_bytes is not None:
                zf.writestr(arc_name, cfg_bytes)
                written_arcnames.add(arc_name)

    return out_path
