from __future__ import annotations

import json

import cv2
import numpy as np

from svhp.capture import ImageFileSource
from svhp.diagnostics import (
    build_issue_diagnostic_summary,
    load_latest_diagnostic_report,
    mask_sensitive_regions,
    run_samples_check,
    sanitize_text,
    save_failure_snapshot,
)
from svhp.engine import StopRequested, TaskTimeoutError
from svhp.vision import OcrBox
from svhp.window import WindowInfo, diagnose_window_geometry


def test_mask_sensitive_regions_blocks_osd_and_uid_without_mutating_source():
    img = np.full((1080, 1920, 3), 200, dtype=np.uint8)
    masked = mask_sensitive_regions(img)

    # 原图不可被就地修改
    assert int(img[10, 10, 0]) == 200
    assert int(img[1060, 100, 0]) == 200

    # 左上角 OSD（y < 0.03）全黑
    assert int(masked[:32, :, :].max()) == 0
    # 左下角 UID（x < 0.25, y > 0.95）全黑
    assert int(masked[1030:, :480, :].max()) == 0
    # 右下角与画面中央保持原样
    assert int(masked[540, 960, 0]) == 200
    assert int(masked[1060, 1200, 0]) == 200


def test_sanitize_text_redacts_uid_and_windows_user_dir():
    raw = r"失败 UID: 123456789 路径 C:\Users\Alice\AppData\foo"
    out = sanitize_text(raw)
    assert "123456789" not in out
    assert "Alice" not in out
    assert "UID: ***" in out
    assert r"C:\Users\***" in out


def test_save_failure_snapshot_masks_image_skips_stop_and_rotates(tmp_path):
    img = np.full((1080, 1920, 3), 180, dtype=np.uint8)
    frame = ImageFileSource(img).grab()

    # 用户急停不落盘
    assert save_failure_snapshot("daily", StopRequested("F8"), frame, diagnostics_dir=tmp_path) is None
    assert list(tmp_path.iterdir()) == []

    # 连续保存 4 份，仅保留最近 2 份
    created = []
    for i in range(4):
        p = save_failure_snapshot(
            "daily",
            TaskTimeoutError(f"等待超时 #{i} UID:98765432"),
            frame,
            step_id="estate",
            ocr_stats={"hits": i, "misses": 1},
            diagnostics_dir=tmp_path,
            keep_last=2,
        )
        assert p is not None
        created.append(p)

    remaining = sorted(p.name for p in tmp_path.iterdir() if p.is_dir())
    assert len(remaining) == 2
    assert remaining == sorted([created[-2].name, created[-1].name])

    latest = tmp_path / remaining[-1]
    report = json.loads((latest / "report.json").read_text(encoding="utf-8"))
    assert report["task"] == "daily"
    assert report["step"] == "estate"
    assert report["error_type"] == "TaskTimeoutError"
    assert report["app_version"]
    assert report["aspect_ok"] is True
    assert report["aspect_ratio"] == "16:9"
    assert "98765432" not in report["reason"]
    assert report["ocr_cache"] == {"hits": 3, "misses": 1}

    saved = cv2.imdecode(np.fromfile(str(latest / "frame.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert saved is not None
    assert int(saved[10, 100, 0]) == 0
    assert int(saved[1060, 100, 0]) == 0
    assert int(saved[540, 960, 0]) == 180


class _StaticFakeOcr:
    def __init__(self, lines: list[OcrBox]) -> None:
        self._lines = lines

    def read(self, _image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
        return list(self._lines)

    def cache_stats(self) -> dict[str, int | bool]:
        return {"enabled": True, "hits": 0, "misses": 1, "size": 1, "capacity": 32}


def test_run_samples_check_empty_and_manifest(tmp_path):
    empty = run_samples_check(tmp_path / "missing")
    assert empty["status"] == "empty"
    assert empty["total"] == 0

    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    img = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    (samples_dir / "blank.png").write_bytes(buf.tobytes())
    (samples_dir / "manifest.json").write_text(
        json.dumps(
            [
                {"image": "blank.png", "check": "detect_page", "expect": "unknown"},
                {"image": "blank.png", "check": "estate", "expect": "unknown"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    report = run_samples_check(samples_dir, ocr=_StaticFakeOcr([]))
    assert report["status"] == "ok"
    assert report["total"] == 2
    assert report["passed"] == 2
    assert all(item["elapsed_ms"] >= 0 for item in report["items"])


def test_diagnose_window_geometry_cases():
    ok_fhd = diagnose_window_geometry(1920, 1080)
    assert ok_fhd.ok and ok_fhd.aspect_ok and ok_fhd.resolution_ok
    assert ok_fhd.ratio_label == "16:9"

    ok_2k = diagnose_window_geometry(2560, 1440)
    assert ok_2k.ok and ok_2k.ratio_label == "16:9"

    w_16_10 = diagnose_window_geometry(1920, 1200)
    assert not w_16_10.ok and not w_16_10.aspect_ok
    assert w_16_10.ratio_label == "16:10"
    assert "16:9" in w_16_10.advice

    w_ultrawide = diagnose_window_geometry(3440, 1440)
    assert not w_ultrawide.ok and not w_ultrawide.aspect_ok
    assert w_ultrawide.ratio_label == "21:9"
    assert "超宽屏" in w_ultrawide.advice

    w_small = diagnose_window_geometry(960, 540)
    assert not w_small.ok and w_small.aspect_ok and not w_small.resolution_ok
    assert "分辨率偏小" in w_small.summary

    w_zero = diagnose_window_geometry(0, 0)
    assert not w_zero.ok and w_zero.ratio_label == "未知"


def test_build_issue_diagnostic_summary_sanitizes_and_includes_latest(tmp_path):
    img = np.full((1200, 1920, 3), 120, dtype=np.uint8)
    frame = ImageFileSource(img).grab()
    save_failure_snapshot(
        "stamina",
        TaskTimeoutError(r"等待按钮超时 UID:55667788 C:\Users\Bob\Desktop\err.log"),
        frame,
        step_id="stamina",
        diagnostics_dir=tmp_path,
    )

    latest = load_latest_diagnostic_report(tmp_path)
    assert latest is not None
    assert latest[1]["aspect_ok"] is False
    assert latest[1]["aspect_ratio"] == "16:10"

    fake_win = WindowInfo(
        hwnd=1001,
        title="SilverPalace",
        class_name="UnrealWindow",
        pid=4321,
        exe_path=r"D:\Game\SilverPalace.exe",
        rect=(0, 0, 1920, 1200),
        ext_bounds=None,
        client_origin=(0, 0),
        client_size=(1920, 1200),
        is_visible=True,
        is_minimized=False,
        is_foreground=True,
    )
    summary = build_issue_diagnostic_summary(
        app_version="1.0.0",
        python_version="3.12.9",
        os_info="Windows 11",
        is_admin_flag=True,
        windows=[fake_win],
        diagnostics_dir=tmp_path,
        log_tail="12:00:01 启动任务\n12:00:05 失败 UID:99887766 C:\\Users\\SecretUser\\test",
    )
    assert "v1.0.0" in summary
    assert "1920×1200" in summary
    assert "16:10" in summary
    assert "stamina" in summary
    assert "55667788" not in summary
    assert "99887766" not in summary
    assert "Bob" not in summary
    assert "SecretUser" not in summary


def test_build_issue_diagnostic_summary_includes_windows_build(tmp_path):
    summary = build_issue_diagnostic_summary(
        app_version="1.0.1",
        python_version="3.12.9",
        is_admin_flag=True,
        windows=[],
        diagnostics_dir=tmp_path,
    )
    assert "v1.0.1" in summary
    assert "Build " in summary


def test_error_catalog_classification_and_docs_consistency(tmp_path):
    """验证错误码自动归类、格式化以及与 docs/ERROR_CODES.md 的双向一致性。"""
    from pathlib import Path

    from svhp.capture import BlackFrameError, CaptureError
    from svhp.errors import (
        ERROR_CATALOG,
        classify_error,
        extract_error_code,
        format_error_message,
        list_error_specs,
    )

    # 1. 文档锚点一致性：每条错误码都在 docs/ERROR_CODES.md 有对应小节
    doc_path = Path(__file__).resolve().parent.parent / "docs" / "ERROR_CODES.md"
    doc_txt = doc_path.read_text(encoding="utf-8")
    for spec in list_error_specs():
        assert f"### `{spec.code}`" in doc_txt, f"docs/ERROR_CODES.md 缺少 {spec.code}"
        assert spec.doc_url.endswith(f"#{spec.code.lower()}")

    # 2. 典型异常与关键词自动归类
    assert classify_error(StopRequested("检测到急停热键（F8）")).code == "SR-9001"
    assert classify_error(StopRequested("游戏窗口不在前台，已停止发送输入")).code == "SR-1004"
    assert classify_error(BlackFrameError("黑屏")).code == "SR-3002"
    assert classify_error(CaptureError("WGC 初始化失败")).code == "SR-3001"
    assert classify_error(CaptureError("未找到可见游戏窗口")).code == "SR-1002"
    assert classify_error(RuntimeError("未找到官方启动器 Launcher.exe")).code == "SR-2001"
    assert classify_error(RuntimeError("检测到验证码界面，已安全停止")).code == "SR-2002"
    assert classify_error(TaskTimeoutError("等待「历练页面」超时"), step_id="stamina").code == "SR-4002"
    assert classify_error(RuntimeError("调整游戏时间至 0:00 失败"), step_id="stamina").code == "SR-4003"
    assert classify_error(RuntimeError("咖啡工坊出杯超时"), task_id="coffee").code == "SR-5001"
    assert classify_error(RuntimeError("所选目录未找到 assets/map.webp"), task_id="map_radar").code == "SR-5003"
    assert classify_error(TaskTimeoutError("等待未知目标超时")).code == "SR-3004"
    assert classify_error(RuntimeError("完全未知的一条报错")).code == "SR-9999"

    # 3. 格式化输出与提取
    msg_err = format_error_message(RuntimeError("未找到官方启动器 Launcher.exe"))
    assert msg_err.startswith("[SR-2001] ") and "建议：" in msg_err
    assert extract_error_code(msg_err) == "SR-2001"
    msg_stop = format_error_message(StopRequested("检测到急停热键（F8）"))
    assert msg_stop.startswith("[SR-9001] ") and "建议：" not in msg_stop

    # 4. 失败快照与诊断摘要自动带出错误码与手册链接
    img = np.full((1080, 1920, 3), 90, dtype=np.uint8)
    frame = ImageFileSource(img).grab()
    snap = save_failure_snapshot("daily", TaskTimeoutError("等待「进入历练」超时"), frame, step_id="stamina", diagnostics_dir=tmp_path)
    assert snap is not None
    report = json.loads((snap / "report.json").read_text(encoding="utf-8"))
    assert report["error_code"] == "SR-4002"
    assert report["error_title"] == ERROR_CATALOG["SR-4002"].title
    summary = build_issue_diagnostic_summary(app_version="1.0.2", is_admin_flag=True, windows=[], diagnostics_dir=tmp_path)
    assert "SR-4002" in summary
    assert "#sr-4002" in summary


def test_session_log_writer_sanitizes_and_rotates(tmp_path):
    """验证会话日志脱敏写入与滚动清理。"""
    from svhp.diagnostics import SessionLogWriter

    created = []
    for i in range(5):
        w = SessionLogWriter(tmp_path, keep_last=3)
        w.write(rf"12:00:0{i} 启动任务 UID:99887766 C:\Users\Alice\test.log")
        assert w.path is not None
        created.append(w.path)
        w.close()

    remaining = sorted(p.name for p in tmp_path.glob("session_*.log"))
    assert len(remaining) == 3
    content = (tmp_path / remaining[-1]).read_text(encoding="utf-8")
    assert "99887766" not in content
    assert "Alice" not in content
    assert "UID:***" in content
    assert r"C:\Users\***" in content


def test_run_environment_check_all_ok_and_failure_codes(tmp_path):
    """离线验证一键环境体检（全通过场景与多项故障/错误码场景）。"""
    from pathlib import Path

    from svhp.diagnostics import format_environment_check_report, run_environment_check

    fake_launcher = tmp_path / "Launcher.exe"
    fake_launcher.write_bytes(b"mz")
    ok_win = WindowInfo(
        hwnd=100,
        title="SilverPalace",
        class_name="UnrealWindow",
        pid=1234,
        exe_path=str(fake_launcher),
        rect=(0, 0, 1920, 1080),
        ext_bounds=None,
        client_origin=(0, 0),
        client_size=(1920, 1080),
        is_visible=True,
        is_minimized=False,
        is_foreground=True,
    )
    ok_items = run_environment_check(
        launcher_path=fake_launcher,
        is_admin_fn=lambda: True,
        find_windows_fn=lambda: [ok_win],
        resolve_launcher_fn=lambda _p: Path(fake_launcher),
        probe_capture_fn=lambda _hwnd: (True, "wgc", ""),
        find_spec_fn=lambda _pkg: object(),
        os_info="Windows 11 (Build 26100)",
        display_scale_pct=100,
    )
    assert len(ok_items) == 6
    assert all(it.status == "ok" and it.error_code == "" for it in ok_items)

    bad_win = WindowInfo(
        hwnd=200,
        title="SilverPalace",
        class_name="UnrealWindow",
        pid=1234,
        exe_path="",
        rect=(0, 0, 1920, 1200),
        ext_bounds=None,
        client_origin=(0, 0),
        client_size=(1920, 1200),
        is_visible=True,
        is_minimized=False,
        is_foreground=True,
    )
    bad_items = run_environment_check(
        is_admin_fn=lambda: False,
        find_windows_fn=lambda: [bad_win],
        resolve_launcher_fn=lambda _p: None,
        probe_capture_fn=lambda _hwnd: (False, "black", "黑屏"),
        find_spec_fn=lambda pkg: None if pkg == "rapidocr" else object(),
        os_info="Windows 10 (Build 19045)",
        display_scale_pct=125,
    )
    codes = {it.error_code for it in bad_items if it.error_code}
    assert {"SR-1001", "SR-2001", "SR-1003", "SR-3002", "SR-3003"}.issubset(codes)
    report_txt = format_environment_check_report(bad_items, app_version="1.0.2")
    assert "SR-1001" in report_txt and "SR-3002" in report_txt and "v1.0.2" in report_txt
