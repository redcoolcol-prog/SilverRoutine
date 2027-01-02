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
    import re

    from svhp.diagnostics import SessionLogWriter

    created = []
    for i in range(5):
        w = SessionLogWriter(tmp_path, keep_last=3)
        w.write(rf"12:00:0{i} 启动任务 UID:99887766 C:\Users\Alice\test.log")
        assert w.path is not None
        assert w.latest_path is None
        created.append(w.path)
        w.close()

    assert not (tmp_path / "latest.log").exists()
    remaining = sorted(p.name for p in tmp_path.glob("session_*.log"))
    assert len(remaining) == 3
    content = (tmp_path / remaining[-1]).read_text(encoding="utf-8")
    assert "99887766" not in content
    assert "Alice" not in content
    assert "UID:***" in content
    assert r"C:\Users\***" in content
    assert re.match(r"^\d{4}-\d{2}-\d{2} 12:00:04 ", content)


def test_session_log_writer_mirror_latest_timestamps_and_mutex_safety(tmp_path):
    """验证 latest.log 镜像重建、三种时间戳补全脱敏，以及 mirror_latest=False 不破坏现有 latest.log。"""
    import re

    from svhp.config import LATEST_LOG_PATH, LOGS_DIR
    from svhp.diagnostics import SessionLogWriter

    assert LATEST_LOG_PATH == LOGS_DIR / "latest.log"

    # 1. 首次开启镜像：同时生成 session_*.log 与 latest.log，验证三种时间戳与脱敏
    w1 = SessionLogWriter(tmp_path, keep_last=2, mirror_latest=True)
    assert w1.path is not None and w1.path.is_file()
    assert w1.latest_path == tmp_path / "latest.log"
    w1.write("2026-05-01 08:30:00 已有完整日期时间戳")
    w1.write(r"08:30:05 仅时分秒 UID:12345678 C:\Users\Bob\secret.txt")
    w1.write("完全无时间戳的一行日志")
    w1.write("   ")  # 空行自动忽略（仅纯空白会被保留？rstrip 后为空则忽略）
    w1.close()

    latest_file = tmp_path / "latest.log"
    lines1 = latest_file.read_text(encoding="utf-8").splitlines()
    assert len(lines1) == 3
    assert lines1[0] == "2026-05-01 08:30:00 已有完整日期时间戳"
    assert re.match(r"^\d{4}-\d{2}-\d{2} 08:30:05 仅时分秒 UID:\*\*\* C:\\Users\\\*\*\*\\secret\.txt$", lines1[1])
    assert re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} 完全无时间戳的一行日志$", lines1[2])
    assert w1.path.read_text(encoding="utf-8").splitlines() == lines1

    # 2. 模拟单实例互斥拦截（mirror_latest=False）：绝不清空或改写正在运行的 latest.log
    w_blocked = SessionLogWriter(tmp_path, keep_last=2, mirror_latest=False)
    assert w_blocked.latest_path is None
    w_blocked.write("互斥拦截：已有任务运行中")
    w_blocked.close()
    assert latest_file.read_text(encoding="utf-8").splitlines() == lines1

    # 3. 再次开启镜像：latest.log 必须清空重建（无旧日志残留），且滚动清理只删旧 session_*.log 不删 latest.log
    w2 = SessionLogWriter(tmp_path, keep_last=2, mirror_latest=True)
    assert latest_file.read_text(encoding="utf-8") == ""
    w2.write("08:31:00 多行异常第一行 UID:11223344\n第二行详情 C:\\Users\\Charlie\\a.log\n\n第三行收尾")
    w2.write("=== [SVHP:SUCCESS] 行程完成（用时 10 秒）：全部完成 ===")
    w2.close()

    lines2 = latest_file.read_text(encoding="utf-8").splitlines()
    assert len(lines2) == 4
    assert all(re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ", ln) for ln in lines2)
    assert "11223344" not in "\n".join(lines2) and "Charlie" not in "\n".join(lines2)
    assert lines2[0][:19] == lines2[1][:19] == lines2[2][:19]
    assert "[SVHP:SUCCESS]" in lines2[-1]
    assert "已有完整日期时间戳" not in "\n".join(lines2)
    assert latest_file.is_file()
    assert len(list(tmp_path.glob("session_*.log"))) == 2

    # 4. 跨午夜边界纠偏：00:00:02 收到 23:59:59 仅时分秒日志，应归属前一天日期
    from datetime import datetime
    from svhp.diagnostics import format_session_log_line

    midnight_after = datetime(2027, 1, 2, 0, 0, 2)
    assert format_session_log_line("23:59:59 跨午夜瞬间", now=midnight_after) == "2027-01-01 23:59:59 跨午夜瞬间"
    assert format_session_log_line("00:00:01 新一天首行", now=midnight_after) == "2027-01-02 00:00:01 新一天首行"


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
        detect_hdr_fn=lambda: False,
        detect_monitors_fn=lambda: [],
        os_info="Windows 11 (Build 26100)",
        display_scale_pct=100,
        capture_mode="auto",
        perf_profile="balanced",
        theme_id="victorian_gold",
    )
    assert len(ok_items) == 9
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
        detect_hdr_fn=lambda: True,
        detect_monitors_fn=lambda: [],
        os_info="Windows 10 (Build 19045)",
        display_scale_pct=125,
    )
    codes = {it.error_code for it in bad_items if it.error_code}
    assert {"SR-1001", "SR-2001", "SR-1003", "SR-3002", "SR-3003"}.issubset(codes)
    report_txt = format_environment_check_report(bad_items, app_version="1.0.2")
    assert "SR-1001" in report_txt and "SR-3002" in report_txt and "v1.0.2" in report_txt


def test_environment_check_hdr_and_ultrawide_multimonitor(tmp_path):
    """验证 HDR 检测、带鱼屏与多屏高缩放副屏预警，以及配置摘要写入体检报告。"""
    from pathlib import Path

    from svhp.diagnostics import MonitorDisplayInfo, format_environment_check_report, run_environment_check

    fake_launcher = tmp_path / "Launcher.exe"
    fake_launcher.write_bytes(b"mz")
    # 1) HDR 开启 + 21:9 带鱼屏主屏
    ultrawide_mon = MonitorDisplayInfo(
        name=r"\\.\DISPLAY1",
        width=3440,
        height=1440,
        is_primary=True,
        scale_pct=100,
        rect=(0, 0, 3440, 1440),
    )
    win_on_main = WindowInfo(
        hwnd=301,
        title="SilverPalace",
        class_name="UnrealWindow",
        pid=100,
        exe_path="",
        rect=(0, 0, 1920, 1080),
        ext_bounds=None,
        client_origin=(100, 100),
        client_size=(1920, 1080),
        is_visible=True,
        is_minimized=False,
        is_foreground=True,
    )
    items_hdr = run_environment_check(
        launcher_path=fake_launcher,
        is_admin_fn=lambda: True,
        find_windows_fn=lambda: [win_on_main],
        resolve_launcher_fn=lambda _p: Path(fake_launcher),
        probe_capture_fn=lambda _hwnd: (True, "wgc", ""),
        find_spec_fn=lambda _pkg: object(),
        detect_hdr_fn=lambda: True,
        detect_monitors_fn=lambda: [ultrawide_mon],
        os_info="Windows 11 (Build 26100)",
        display_scale_pct=100,
        capture_mode="mss",
        perf_profile="low_spec",
        theme_id="celadon_ink",
    )
    by_name = {it.name: it for it in items_hdr}
    assert by_name["HDR 显示状态"].status == "warn"
    assert "HDR" in by_name["HDR 显示状态"].summary
    assert by_name["显示器比例与多屏"].status == "warn"
    assert "21:9" in by_name["显示器比例与多屏"].summary
    assert "一键规范 16:9" in by_name["显示器比例与多屏"].advice
    assert "捕获模式=mss" in by_name["运行配置摘要"].summary
    assert "性能档位=low_spec" in by_name["运行配置摘要"].summary
    assert "主题=celadon_ink" in by_name["运行配置摘要"].summary
    txt = format_environment_check_report(items_hdr, app_version="1.0.34")
    assert "HDR" in txt and "21:9" in txt

    # 2) 多屏环境：主屏 16:9 100%，副屏 16:9 150%，游戏窗口落在高缩放副屏 -> warn
    mon_primary = MonitorDisplayInfo(r"\\.\DISPLAY1", 1920, 1080, True, 100, (0, 0, 1920, 1080))
    mon_secondary = MonitorDisplayInfo(r"\\.\DISPLAY2", 2560, 1440, False, 150, (1920, 0, 4480, 1440))
    win_on_sec = WindowInfo(
        hwnd=302,
        title="SilverPalace",
        class_name="UnrealWindow",
        pid=101,
        exe_path="",
        rect=(2000, 100, 3920, 1180),
        ext_bounds=None,
        client_origin=(2000, 100),
        client_size=(1920, 1080),
        is_visible=True,
        is_minimized=False,
        is_foreground=True,
    )
    items_sec = run_environment_check(
        launcher_path=fake_launcher,
        is_admin_fn=lambda: True,
        find_windows_fn=lambda: [win_on_sec],
        resolve_launcher_fn=lambda _p: Path(fake_launcher),
        probe_capture_fn=lambda _hwnd: (True, "wgc", ""),
        find_spec_fn=lambda _pkg: object(),
        detect_hdr_fn=lambda: False,
        detect_monitors_fn=lambda: [mon_primary, mon_secondary],
        os_info="Windows 11 (Build 26100)",
        display_scale_pct=100,
    )
    by_name2 = {it.name: it for it in items_sec}
    assert by_name2["HDR 显示状态"].status == "ok"
    assert by_name2["显示器比例与多屏"].status == "warn"
    assert "高缩放副屏" in by_name2["显示器比例与多屏"].summary


def test_export_diagnostic_bundle_strict_privacy_and_sanitization(tmp_path):
    """严格隐私断言：脱敏诊断包绝不含 notifier.json、api_key、Webhook、UID、用户名路径，且快照 UID 区域全黑。"""
    import zipfile

    from svhp.diagnostics import EnvCheckItem, export_diagnostic_bundle

    app_root = tmp_path / "app"
    data_dir = app_root / "data"
    logs_dir = data_dir / "logs"
    diag_dir = app_root / ".tmp" / "diagnostics"
    act_dir = data_dir / "activities"
    logs_dir.mkdir(parents=True)
    diag_dir.mkdir(parents=True)
    act_dir.mkdir(parents=True)

    # 1) 放入绝对禁止打包的推送密钥文件 notifier.json
    (data_dir / "notifier.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "webhook": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=SUPER_SECRET_WEBHOOK_999",
                "token": "PUSHPLUS_SECRET_TOKEN_XYZ",
            }
        ),
        encoding="utf-8",
    )

    # 2) 放入含用户名路径、API Key 的 launcher_prefs.json / pipelines.json / redvine.json
    (data_dir / "launcher_prefs.json").write_text(
        json.dumps(
            {
                "selected_steps": ["stamina"],
                "launcher_path": r"C:\Users\SecretPlayer\Games\SilverPalace\Launcher.exe",
                "capture_mode": "auto",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "pipelines.json").write_text(
        json.dumps({"active_id": "default", "pipelines": [{"id": "default", "name": "日常"}]}),
        encoding="utf-8",
    )
    (act_dir / "redvine.json").write_text(
        json.dumps(
            {
                "ai_enabled": True,
                "ai_api_key": "sk-supersecretkey1234567890abcdef",
                "ai_base_url": "https://api.example.com/v1",
            }
        ),
        encoding="utf-8",
    )

    # 3) 放入含敏感信息的日志（latest.log + 多份 session 日志，仅取最新 1 份）
    (logs_dir / "latest.log").write_text(
        "2027-01-01 08:00:00 UID: 987654321 C:\\Users\\SecretPlayer\\AppData token=MY_LIVE_TOKEN_777\n",
        encoding="utf-8",
    )
    (logs_dir / "session_20270101_070000_000001.log").write_text("older session\n", encoding="utf-8")
    (logs_dir / "session_20270101_080000_000002.log").write_text(
        "2027-01-01 08:00:01 Authorization: Bearer SUPER_BEARER_TOKEN_12345\n",
        encoding="utf-8",
    )

    # 4) 放入 5 份失败快照（其中刻意放未遮挡白图，验证打包时二次强制遮罩且仅取最近 3 份）
    for idx in range(5):
        sdir = diag_dir / f"20270101_08000{idx}_000000_stamina"
        sdir.mkdir(parents=True)
        raw_img = np.full((1080, 1920, 3), 210, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", raw_img)
        assert ok
        (sdir / "frame.png").write_bytes(buf.tobytes())
        (sdir / "report.json").write_text(
            json.dumps(
                {
                    "task": "stamina",
                    "reason": rf"失败 #{idx} UID:66778899 C:\Users\SecretPlayer\tmp api_key=sk-leakedkey1234567890",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    bundle = export_diagnostic_bundle(
        app_root=app_root,
        env_items=[EnvCheckItem("运行权限", "ok", "已以管理员身份运行")],
        extra_summary={"捕获模式": "auto", "api_key": "SHOULD_BE_SKIPPED"},
    )
    assert bundle.is_file()
    assert bundle.parent == app_root / ".tmp"
    assert bundle.name.startswith("SilverRoutine_Diag_") and bundle.suffix == ".zip"

    with zipfile.ZipFile(bundle, "r") as zf:
        names = set(zf.namelist())
        # 绝不含 notifier.json
        assert not any("notifier" in n.lower() for n in names)
        # 白名单内容完整
        assert "env_check.txt" in names
        assert "logs/latest.log" in names
        assert "logs/session_20270101_080000_000002.log" in names
        assert "logs/session_20270101_070000_000001.log" not in names
        assert "configs/launcher_prefs_sanitized.json" in names
        assert "configs/pipelines_sanitized.json" in names
        assert "configs/redvine_sanitized.json" in names

        # 快照最多保留最近 3 份
        snap_reports = sorted(n for n in names if n.startswith("snapshots/") and n.endswith("/report.json"))
        snap_frames = sorted(n for n in names if n.startswith("snapshots/") and n.endswith("/frame.png"))
        assert len(snap_reports) == 3
        assert len(snap_frames) == 3
        assert all("080000_" not in n and "080001_" not in n for n in snap_reports)

        # 全量文本文件严禁泄露任何敏感明文
        forbidden_tokens = (
            "SUPER_SECRET_WEBHOOK_999",
            "PUSHPLUS_SECRET_TOKEN_XYZ",
            "sk-supersecretkey1234567890abcdef",
            "sk-leakedkey1234567890",
            "MY_LIVE_TOKEN_777",
            "SUPER_BEARER_TOKEN_12345",
            "SHOULD_BE_SKIPPED",
            "SecretPlayer",
            "987654321",
            "66778899",
        )
        for name in names:
            if name.endswith(".png"):
                arr = cv2.imdecode(np.frombuffer(zf.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
                assert arr is not None
                # 左上角 OSD（y < 0.03）和左下角 UID（x < 0.25, y > 0.95）强制全黑
                assert int(arr[:32, :, :].max()) == 0
                assert int(arr[1030:, :480, :].max()) == 0
                assert int(arr[540, 960, 0]) == 210
            else:
                content = zf.read(name).decode("utf-8")
                for tok in forbidden_tokens:
                    assert tok not in content, f"{name} 意外泄露敏感串 {tok}"

        redvine_cfg = json.loads(zf.read("configs/redvine_sanitized.json").decode("utf-8"))
        assert redvine_cfg["ai_api_key"] == "[REDACTED]"
