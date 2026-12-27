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
