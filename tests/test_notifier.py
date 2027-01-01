"""远程战报推送（notifier.py / notifier_dialog.py）与备份密钥隔离离线单元测试。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import urllib.parse
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from svhp.backup import collect_backup_files, export_data_backup
from svhp.notifier import (
    CHANNEL_IDS,
    NotifierConfig,
    NotifyMessage,
    StaminaNotifyDeduper,
    build_channel_request,
    build_run_report_message,
    build_stamina_warn_message,
    build_test_message,
    is_in_quiet_hours,
    load_notifier_config,
    mask_secret_preview,
    redact_secret,
    save_notifier_config,
    send_notification,
    should_dispatch,
)


def test_default_disabled_and_no_telegram_channel():
    assert "telegram" not in CHANNEL_IDS
    assert set(CHANNEL_IDS) == {
        "serverchan",
        "pushplus",
        "bark",
        "feishu",
        "dingtalk",
        "wecom",
        "webhook",
    }

    called = []

    def fake_transport(*args):
        called.append(args)
        return 200, "{}"

    cfg = NotifierConfig()
    cfg.channels["serverchan"]["enabled"] = True
    cfg.channels["serverchan"]["sendkey"] = "SCT1234567890"
    msg = build_run_report_message(ok=True, task_label="日常", elapsed_s=125)
    report = send_notification(cfg, msg, transport=fake_transport)
    assert report.skipped_reason == "disabled"
    assert report.sent_count == 0
    assert called == []


def test_channel_payloads_and_signatures():
    fixed_ts = 1735600000.0
    ok_msg = NotifyMessage(
        title="【SilverRoutine】✅ 日常完成（耗时 4分12秒）",
        body="执行目标：日常\n本次耗时：4分12秒",
        event="run_success",
        ok=True,
        level="info",
        elapsed_s=252.0,
        is_trial=False,
        image_path=Path("ignored_future.png"),
    )
    err_msg = NotifyMessage(
        title="[试跑] 【SilverRoutine】❌ 执行异常 [SR-3002]（耗时 1分05秒）",
        body="超时详情",
        event="run_failure",
        ok=False,
        level="error",
        error_code="SR-3002",
        elapsed_s=65.0,
        is_trial=True,
    )

    # 1. Server酱 Turbo vs Server酱 3
    u_turbo, _h, p_turbo = build_channel_request("serverchan", {"sendkey": "SCT99887766"}, ok_msg, now_ts=fixed_ts)
    assert u_turbo == "https://sctapi.ftqq.com/SCT99887766.send"
    assert "title" in p_turbo and "desp" in p_turbo

    u_sc3, _h, p_sc3 = build_channel_request("serverchan", {"sendkey": "sctp12345tAbCdEf"}, ok_msg, now_ts=fixed_ts)
    assert u_sc3 == "https://12345.push.ft07.com/send/sctp12345tAbCdEf.send"
    assert p_sc3["title"] == ok_msg.title

    # 2. PushPlus 含 topic
    u_pp, _h, p_pp = build_channel_request("pushplus", {"token": "pp_tok_123", "topic": "grp01"}, ok_msg, now_ts=fixed_ts)
    assert u_pp == "https://www.pushplus.plus/send"
    assert p_pp["token"] == "pp_tok_123"
    assert p_pp["topic"] == "grp01"
    assert p_pp["content"] == ok_msg.body

    # 3. Bark 自定义 URL 与级别区分
    u_bark_ok, _h, p_bark_ok = build_channel_request(
        "bark",
        {"device_key": "bark_key_1", "server_url": "https://bark.myhost.example/"},
        ok_msg,
        now_ts=fixed_ts,
    )
    assert u_bark_ok == "https://bark.myhost.example/push"
    assert p_bark_ok["device_key"] == "bark_key_1"
    assert p_bark_ok["level"] == "active"

    _u_bark_err, _h, p_bark_err = build_channel_request(
        "bark",
        {"device_key": "bark_key_1", "server_url": "https://api.day.app"},
        err_msg,
        now_ts=fixed_ts,
    )
    assert p_bark_err["level"] == "timeSensitive"

    # 4. 飞书自定义机器人 + HMAC-SHA256 加签
    fs_secret = "feishu_secret_xyz"
    u_fs, _h, p_fs = build_channel_request(
        "feishu",
        {"webhook_url": "https://open.feishu.cn/open-apis/bot/v2/hook/abc", "secret": fs_secret},
        ok_msg,
        now_ts=fixed_ts,
    )
    assert u_fs.endswith("/hook/abc")
    assert p_fs["timestamp"] == str(int(fixed_ts))
    expected_fs_sign = base64.b64encode(
        hmac.new(f"{int(fixed_ts)}\n{fs_secret}".encode("utf-8"), b"", digestmod=hashlib.sha256).digest()
    ).decode("utf-8")
    assert p_fs["sign"] == expected_fs_sign

    # 5. 钉钉自定义机器人 + URL 编码时间戳加签
    dt_secret = "SECdingtalk123"
    u_dt, _h, p_dt = build_channel_request(
        "dingtalk",
        {"webhook_url": "https://oapi.dingtalk.com/robot/send?access_token=abc", "secret": dt_secret},
        ok_msg,
        now_ts=fixed_ts,
    )
    dt_ts = str(int(fixed_ts * 1000))
    expected_dt_sign = urllib.parse.quote_plus(
        base64.b64encode(
            hmac.new(dt_secret.encode("utf-8"), f"{dt_ts}\n{dt_secret}".encode("utf-8"), digestmod=hashlib.sha256).digest()
        )
    )
    assert f"timestamp={dt_ts}" in u_dt
    assert f"sign={expected_dt_sign}" in u_dt
    assert p_dt["msgtype"] == "markdown"

    # 6. 企业微信群机器人
    u_wc, _h, p_wc = build_channel_request(
        "wecom",
        {"webhook_url": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=wc123"},
        ok_msg,
        now_ts=fixed_ts,
    )
    assert "qyapi.weixin.qq.com" in u_wc
    assert p_wc["msgtype"] == "markdown"
    assert ok_msg.title in p_wc["markdown"]["content"]

    # 7. 通用自定义 Webhook 标准 JSON 字段与自定义请求头
    u_wh, h_wh, p_wh = build_channel_request(
        "webhook",
        {"url": "https://hooks.example.org/sr", "headers_json": '{"X-Auth": "my-secret-hdr"}'},
        err_msg,
        now_ts=fixed_ts,
    )
    assert u_wh == "https://hooks.example.org/sr"
    assert h_wh["X-Auth"] == "my-secret-hdr"
    for field in (
        "event",
        "title",
        "body",
        "ok",
        "level",
        "is_test",
        "is_dry_run",
        "error_code",
        "elapsed_s",
        "timestamp",
        "app_version",
    ):
        assert field in p_wh
    assert p_wh["ok"] is False
    assert p_wh["is_dry_run"] is True
    assert p_wh["error_code"] == "SR-3002"


def test_templates_quiet_hours_user_stop_and_deduper():
    m_ok = build_run_report_message(ok=True, task_label="日常", elapsed_s=252, summary="4项完成", is_trial=True)
    assert m_ok.title.startswith("[试跑] 【SilverRoutine】✅ 日常完成（耗时 4分12秒）")
    assert m_ok.image_path is None

    m_err = build_run_report_message(ok=False, task_label="日常", elapsed_s=65, error_code="SR-3002", summary="超时")
    assert "❌ 执行异常 [SR-3002]（耗时 1分05秒）" in m_err.title

    m_st = build_stamina_warn_message(estimated_now=215, cap=240, countdown_text="2小时30分", full_clock_text="今天 21:30")
    assert "⚡ 精力约 215/240" in m_st.title

    cfg = NotifierConfig(
        enabled=True,
        quiet_hours_enabled=True,
        quiet_start="23:00",
        quiet_end="07:00",
        quiet_allow_failure=True,
    )
    cfg.channels["wecom"]["enabled"] = True
    cfg.channels["wecom"]["webhook_url"] = "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=k1"

    assert is_in_quiet_hours(cfg, datetime(2026, 5, 1, 23, 30)) is True
    assert is_in_quiet_hours(cfg, datetime(2026, 5, 2, 3, 15)) is True
    assert is_in_quiet_hours(cfg, datetime(2026, 5, 2, 8, 0)) is False

    # 免打扰期间常规完成和精力预警被静默，但异常报警放行
    assert should_dispatch(cfg, m_ok, now=datetime(2026, 5, 2, 2, 0)) == (False, "quiet_hours")
    assert should_dispatch(cfg, m_st, now=datetime(2026, 5, 2, 2, 0)) == (False, "quiet_hours")
    assert should_dispatch(cfg, m_err, now=datetime(2026, 5, 2, 2, 0)) == (True, "")

    # SR-9001 F8 急停默认忽略
    m_f8 = build_run_report_message(ok=False, error_code="SR-9001", summary="F8 急停")
    assert should_dispatch(cfg, m_f8, now=datetime(2026, 5, 2, 10, 0)) == (False, "user_stop_ignored")

    # 精力预警去重 + 冷却
    deduper = StaminaNotifyDeduper(cooldown_s=1800)
    assert deduper.should_send("2026-05-01T08:00:00", 210, now_ts=100.0) is True
    deduper.mark_sent("2026-05-01T08:00:00", 210, now_ts=100.0)
    assert deduper.should_send("2026-05-01T08:00:00", 210, now_ts=5000.0) is False
    assert deduper.should_send("2026-05-01T12:00:00", 210, now_ts=500.0) is False
    assert deduper.should_send("2026-05-01T12:00:00", 210, now_ts=2000.0) is True


def test_concurrent_dispatch_retry_timeout_and_redaction():
    cfg = NotifierConfig(enabled=True)
    cfg.channels["serverchan"].update({"enabled": True, "sendkey": "SCTsuperSecretKey999"})
    cfg.channels["bark"].update({"enabled": True, "device_key": "BarkSecret999", "server_url": "https://api.day.app"})
    cfg.channels["wecom"].update({"enabled": True, "webhook_url": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=WecomSecret999"})

    attempts_map = {"serverchan": 0, "bark": 0, "wecom": 0}

    def fake_transport(url, _headers, _payload, _timeout):
        if "sctapi.ftqq.com" in url:
            attempts_map["serverchan"] += 1
            if attempts_map["serverchan"] == 1:
                raise ConnectionError("临时断网 SCTsuperSecretKey999")
            return 200, json.dumps({"code": 0})
        if "api.day.app" in url:
            attempts_map["bark"] += 1
            return 200, json.dumps({"code": 200})
        if "qyapi.weixin.qq.com" in url:
            attempts_map["wecom"] += 1
            raise TimeoutError("超时 https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=WecomSecret999")
        return 200, "{}"

    report = send_notification(
        cfg,
        build_run_report_message(ok=True, task_label="日常", elapsed_s=30),
        transport=fake_transport,
        max_retries=1,
        retry_delay_s=0.02,
        total_deadline_s=5.0,
    )
    assert report.sent_count == 3
    assert report.ok_count == 2
    assert report.failed_count == 1
    assert attempts_map["serverchan"] == 2
    assert attempts_map["bark"] == 1
    assert attempts_map["wecom"] == 2

    wecom_res = next(r for r in report.results if r.channel_id == "wecom")
    assert wecom_res.ok is False
    assert "WecomSecret999" not in wecom_res.detail
    assert "***" in wecom_res.detail

    # 总阻塞硬上限截断（不等待慢线程）
    def slow_transport(*_args):
        time.sleep(2.0)
        return 200, "{}"

    t0 = time.monotonic()
    slow_rep = send_notification(
        cfg,
        build_test_message(),
        transport=slow_transport,
        per_request_timeout_s=1.0,
        max_retries=0,
        total_deadline_s=0.25,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    assert slow_rep.failed_count == 3

    # 脱敏工具单测
    assert "myTok123" not in redact_secret("fail ?access_token=myTok123&a=1")
    assert mask_secret_preview("SCT1234567890abcd") == "SCT1***abcd"


def test_notifier_persistence_and_backup_excludes_notifier_json(tmp_path: Path):
    data_dir = tmp_path / "data"
    notifier_path = data_dir / "notifier.json"
    prefs_path = data_dir / "launcher_prefs.json"
    data_dir.mkdir(parents=True)
    prefs_path.write_text('{"selected_steps": ["stamina"]}', encoding="utf-8")

    cfg = NotifierConfig(enabled=True, quiet_hours_enabled=True, quiet_start="22:30", quiet_end="06:30")
    cfg.channels["feishu"].update({"enabled": True, "webhook_url": "https://open.feishu.cn/open-apis/bot/v2/hook/secret", "secret": "s123"})
    save_notifier_config(cfg, notifier_path)

    loaded = load_notifier_config(notifier_path)
    assert loaded.enabled is True
    assert loaded.quiet_start == "22:30"
    assert loaded.channels["feishu"]["secret"] == "s123"
    assert "飞书群机器人" in loaded.summary_text()

    # 备份默认跳过 notifier.json
    collected = [arc for _p, arc in collect_backup_files(data_dir)]
    assert "launcher_prefs.json" in collected
    assert "notifier.json" not in collected

    zip_path = tmp_path / "backup.zip"
    res = export_data_backup(data_dir, zip_path)
    assert "notifier.json" not in res.files
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert "notifier.json" not in zf.namelist()
        assert "launcher_prefs.json" in zf.namelist()


def test_notifier_dialog_offline_mask_and_test_push(tmp_path: Path, monkeypatch):
    os_env = pytest.importorskip("PySide6")
    assert os_env is not None
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLineEdit

    from svhp.gui.notifier_dialog import NotifierConfigDialog

    _app = QApplication.instance() or QApplication([])
    cfg_path = tmp_path / "notifier.json"
    sent_urls: list[str] = []

    def mock_transport(url, _headers, _payload, _timeout):
        sent_urls.append(url)
        return 200, json.dumps({"code": 0})

    dlg = NotifierConfigDialog(config_path=cfg_path, transport=mock_transport)
    # 密钥输入框默认为密码掩码模式
    sc_field = dlg._channel_fields["serverchan"]["sendkey"]
    assert sc_field.edit.echoMode() == QLineEdit.EchoMode.Password

    dlg.cb_enabled.setChecked(True)
    dlg._channel_checks["serverchan"].setChecked(True)
    sc_field.setText("SCTtestDialogKey123")
    rep = dlg.run_test_push()
    assert rep is not None and rep.all_ok is True
    assert len(sent_urls) == 1

    dlg.save_and_accept()
    saved = load_notifier_config(cfg_path)
    assert saved.enabled is True
    assert saved.channels["serverchan"]["sendkey"] == "SCTtestDialogKey123"
    dlg.close()


def test_wecom_utf8_truncation_header_injection_and_preflight_error_notify(tmp_path: Path, monkeypatch):
    # 1. 企业微信超长 4 字节 emoji 严格按 UTF-8 字节截断且不破坏编码
    emoji_msg = NotifyMessage(title="测试", body="🔥" * 1500, event="run_success")
    _u, _h, p_wc = build_channel_request(
        "wecom",
        {"webhook_url": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=k1"},
        emoji_msg,
    )
    assert len(p_wc["markdown"]["content"].encode("utf-8")) <= 3900

    # 2. Server酱 Turbo 超长标题带省略号
    long_title_msg = NotifyMessage(title="【SilverRoutine】❌ 执行异常 [SR-3002]（耗时 12分34秒）", body="ok")
    _u2, _h2, p_sc = build_channel_request("serverchan", {"sendkey": "SCT123456"}, long_title_msg)
    assert len(p_sc["title"]) <= 32 and p_sc["title"].endswith("…")

    # 3. 自定义 Webhook 请求头禁止换行注入
    with pytest.raises(ValueError, match="换行"):
        build_channel_request(
            "webhook",
            {"url": "https://example.com/h", "headers_json": '{"X-Test": "ok\\r\\nEvil: 1"}'},
            emoji_msg,
        )

    # 4. 命令行自动启动预检失败也能触发远程异常报警（并正确透传试跑与跳过标记）
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.gui.window import LauncherWindow
    from svhp.scheduler import LaunchOptions

    _app = QApplication.instance() or QApplication([])
    cfg = NotifierConfig(enabled=True)
    cfg.channels["webhook"].update({"enabled": True, "url": "https://hooks.example.test/sr"})
    save_notifier_config(cfg, tmp_path / "notifier.json")

    sent_payloads: list[dict] = []

    def mock_transport(_url, _hdr, payload, _timeout):
        sent_payloads.append(payload)
        return 200, "{}"

    win = LauncherWindow(
        prefs_path=tmp_path / "launcher_prefs.json",
        progress_path=tmp_path / "daily_progress.json",
        ledger_path=tmp_path / "daily_ledger.jsonl",
        logs_dir=tmp_path / "logs",
        pipelines_path=tmp_path / "pipelines.json",
    )
    try:
        win._notifier_transport = mock_transport
        monkeypatch.setattr(win, "quit_application", lambda: None)
        win.start_cli_auto_run(
            LaunchOptions(
                run_mode="pipeline",
                pipeline="不存在方案",
                exit_after=True,
                is_trial=True,
                skip_notify=False,
            )
        )
        assert len(sent_payloads) == 1
        assert sent_payloads[0]["ok"] is False
        assert sent_payloads[0]["is_dry_run"] is True
        assert sent_payloads[0]["title"].startswith("[试跑]")

        # skip_notify=True 时不发送
        win.start_cli_auto_run(
            LaunchOptions(
                run_mode="pipeline",
                pipeline="不存在方案",
                exit_after=True,
                is_trial=True,
                skip_notify=True,
            )
        )
        assert len(sent_payloads) == 1
    finally:
        win._force_quit = True
        win.close()


def test_realtime_progress_broadcast_ordering_and_toggle(tmp_path: Path, monkeypatch):
    from svhp.notifier import (
        OrderedNotifyDispatcher,
        build_run_started_message,
        build_step_done_message,
        build_world_ready_message,
    )

    cfg_off = NotifierConfig(enabled=True, on_progress=False)
    cfg_off.channels["webhook"].update({"enabled": True, "url": "https://hooks.example.test/p"})
    m_start = build_run_started_message(task_label="日常", trigger_label="定时自动启动", plan_summary="历练清体力 → 待办事项")
    m_ready = build_world_ready_message(task_label="日常", detail="已识别大世界 HUD")
    m_step = build_step_done_message(step_name="历练清体力", summary="完成 2 轮", task_label="日常")

    # 默认 on_progress=False 时不发送过程通知
    assert should_dispatch(cfg_off, m_start) == (False, "event_disabled")
    assert should_dispatch(cfg_off, m_ready) == (False, "event_disabled")
    assert should_dispatch(cfg_off, m_step) == (False, "event_disabled")

    # 开启 on_progress=True 后，保序派发器严格按 启动 -> 进主界面 -> 完成步骤 顺序发送
    cfg_on = NotifierConfig(enabled=True, on_progress=True)
    cfg_on.channels["webhook"].update({"enabled": True, "url": "https://hooks.example.test/p"})
    received_titles: list[str] = []

    def mock_transport(_url, _hdr, payload, _timeout):
        received_titles.append(payload["title"])
        return 200, "{}"

    disp = OrderedNotifyDispatcher()
    try:
        assert disp.enqueue(cfg_on, m_start, transport=mock_transport) is True
        assert disp.enqueue(cfg_on, m_ready, transport=mock_transport) is True
        assert disp.enqueue(cfg_on, m_step, transport=mock_transport) is True
        disp.wait_idle(timeout_s=3.0)
    finally:
        disp.shutdown()

    assert len(received_titles) == 3
    assert "开始执行日常" in received_titles[0]
    assert "已进入游戏主界面" in received_titles[1]
    assert "已完成「历练清体力」" in received_titles[2]

    # GUI 侧验证：进入主界面 + 步骤完成会推送，但「断点跳过」不重复推送；弹窗正确持久化 on_progress
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.gui.notifier_dialog import NotifierConfigDialog
    from svhp.gui.window import LauncherWindow

    _app = QApplication.instance() or QApplication([])
    notifier_path = tmp_path / "notifier.json"
    save_notifier_config(cfg_on, notifier_path)

    dlg = NotifierConfigDialog(config_path=notifier_path, transport=mock_transport)
    assert dlg.cb_on_progress.isChecked() is True
    dlg.cb_on_progress.setChecked(True)
    dlg.save_and_accept()
    assert load_notifier_config(notifier_path).on_progress is True
    dlg.close()

    gui_titles: list[str] = []

    def gui_transport(_url, _hdr, payload, _timeout):
        gui_titles.append(payload["title"])
        return 200, "{}"

    win = LauncherWindow(
        prefs_path=tmp_path / "launcher_prefs.json",
        progress_path=tmp_path / "daily_progress.json",
        ledger_path=tmp_path / "daily_ledger.jsonl",
        logs_dir=tmp_path / "logs",
        pipelines_path=tmp_path / "pipelines.json",
    )
    try:
        win._notifier_transport = gui_transport
        win._active_run_label = "日常"
        win._on_world_ready("大世界主界面")
        win._on_step_state("stamina", "done", "今日已完成（断点跳过）")  # 不应重复播报
        win._on_step_state("estate", "done", "已领取全部地产收益")
        win._progress_notifier.wait_idle(timeout_s=3.0)
        assert len(gui_titles) == 2
        assert "已进入游戏主界面" in gui_titles[0]
        assert "已完成「城市地产收益」" in gui_titles[1]
    finally:
        win._force_quit = True
        win.close()


def test_report_summary_strips_coords_and_formats_chinese_items():
    raw_summary = (
        "[实机] 日常一条龙完成 | "
        "stamina: 历练排班完成（滚石的炮火1轮）：共 1 轮，消耗精力约 30，剩余约 210 ; "
        "estate: [实机] 检测到已达上限地产收益（47520 / 5206） -> (686, 344) | 协助报告一键协助 ; "
        "battle_pass: [实机] 纪事页检测到「一键收取」 -> 点击 (1726, 1219) ; "
        "todo: [实机] 已领取任务 1 项、活跃礼盒 20"
    )
    msg = build_run_report_message(ok=True, task_label="日常", summary=raw_summary, elapsed_s=408)
    assert "[实机]" not in msg.body
    assert "(686, 344)" not in msg.body
    assert "(1726, 1219)" not in msg.body
    assert "· 历练清体力：" in msg.body
    assert "· 城市地产：" in msg.body
    assert "· 侦探行令：" in msg.body
    assert "· 待办事项：已领取任务 1 项、活跃礼盒 20" in msg.body
