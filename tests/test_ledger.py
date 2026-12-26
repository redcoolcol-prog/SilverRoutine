from __future__ import annotations

import json
from pathlib import Path

from svhp.ledger import (
    LedgerEntry,
    append_ledger_entry,
    format_duration_short,
    load_ledger_entries,
    parse_summary_metrics,
    record_ledger_entry,
    summarize_ledger,
)


def test_parse_summary_metrics_extracts_safe_numbers():
    st, m = parse_summary_metrics("stamina", "历练排班完成（实战锻炼1轮 / 动机分析2轮）：共 3 轮，消耗精力约 180，剩余约 0")
    assert st == 180
    assert m["rounds"] == 3
    assert m["stamina_spent"] == 180

    st2, m2 = parse_summary_metrics("todo", "城中漫游完成，活跃度 100")
    assert st2 == 0 and m2["activity"] == 100

    st3, m3 = parse_summary_metrics("estate", "城市地产收益领取 12500")
    assert st3 == 0 and m3["estate_gain"] == 12500


def test_ledger_append_load_and_skip_corrupt_lines(tmp_path: Path):
    p = tmp_path / "daily_ledger.jsonl"
    record_ledger_entry("mail", "邮件领取完成", duration_s=12.34, path=p, today="2026-12-18")
    p.write_text(p.read_text(encoding="utf-8") + "{bad json\n\n{\"date\":\"not-a-date\"}\n", encoding="utf-8")
    record_ledger_entry("stamina", "「实战锻炼」清体力完成：共 2 轮，消耗精力约 120，剩余约 15", duration_s=95.0, path=p, today="2026-12-20")

    entries = load_ledger_entries(p)
    assert len(entries) == 2
    assert entries[0].duration_s == 12.3
    assert entries[1].stamina_spent == 120
    assert entries[1].metrics["rounds"] == 2

    recent = load_ledger_entries(p, days=2, today="2026-12-20")
    assert [e.date for e in recent] == ["2026-12-20"]


def test_ledger_summary_and_streak_without_double_counting(tmp_path: Path):
    p = tmp_path / "daily_ledger.jsonl"
    # 连续 3 天记录（含 18/19/20），外加 10 天前老记录不计入近 7 天
    for d in ("2026-12-10", "2026-12-18", "2026-12-19"):
        append_ledger_entry(LedgerEntry(d, f"{d}T10:00:00", "stamina", duration_s=60.0, stamina_spent=60), p)
    append_ledger_entry(LedgerEntry("2026-12-20", "2026-12-20T09:00:00", "mail", duration_s=10.0, stamina_spent=0), p)
    append_ledger_entry(LedgerEntry("2026-12-20", "2026-12-20T09:02:00", "stamina", duration_s=120.0, stamina_spent=180), p)
    # daily 汇总行不应与子任务重复累加
    append_ledger_entry(LedgerEntry("2026-12-20", "2026-12-20T09:02:05", "daily", duration_s=130.0, stamina_spent=180), p)

    entries = load_ledger_entries(p)
    s = summarize_ledger(entries, today="2026-12-20")
    assert s.today_stamina == 180
    assert s.today_duration_s == 130.0
    assert s.today_runs == 1
    assert s.today_tasks == 2
    assert s.week_stamina == 300
    assert s.week_duration_s == 250.0
    assert s.week_days_active == 3
    assert s.streak_days == 3

    # 原始 JSONL 不含隐私字段键
    raw = p.read_text(encoding="utf-8").splitlines()[0]
    assert set(json.loads(raw).keys()) == {"date", "timestamp", "task_id", "duration_s", "stamina_spent", "summary", "metrics"}


def test_ledger_streak_from_yesterday_and_duration_format():
    entries = [
        LedgerEntry("2026-12-18", "", "daily", duration_s=100.0, stamina_spent=120),
        LedgerEntry("2026-12-19", "", "daily", duration_s=80.0, stamina_spent=90),
    ]
    s = summarize_ledger(entries, today="2026-12-20")
    assert s.streak_days == 2
    assert s.today_stamina == 0
    assert s.week_stamina == 210

    assert format_duration_short(0) == "0秒"
    assert format_duration_short(45) == "45秒"
    assert format_duration_short(120) == "2分"
    assert format_duration_short(192) == "3分12秒"
    assert format_duration_short(3660) == "1时01分"


def test_estimate_stamina_recovery_countdown_and_full():
    from datetime import datetime

    from svhp.ledger import estimate_stamina_recovery, format_countdown_hm, format_full_clock

    # 1) 无记录
    empty = estimate_stamina_recovery([], now=datetime(2026, 12, 26, 10, 0, 0))
    assert empty.has_record is False

    # 2) 上午 08:00 剩余 20 点（需 220*6=1320 分钟 = 22 小时，预计次日 06:00 回满）；10:00 推算已涨 20 点 -> 约 40/240，剩 20 小时
    entries = [
        LedgerEntry(
            "2026-12-26",
            "2026-12-26T08:00:00",
            "stamina",
            duration_s=120.0,
            stamina_spent=180,
            summary="「实战锻炼」清体力完成：共 3 轮，消耗精力约 180，剩余约 20",
        )
    ]
    now = datetime(2026, 12, 26, 10, 0, 0)
    st = estimate_stamina_recovery(entries, now=now)
    assert st.has_record is True
    assert st.recorded_remaining == 20
    assert st.estimated_now == 40
    assert st.is_full is False
    assert st.seconds_to_full == 20 * 3600
    assert format_countdown_hm(st.seconds_to_full) == "20 小时"
    assert st.full_at is not None
    assert format_full_clock(st.full_at, now=now) == "明日 06:00"

    # 3) 超过回满时刻 -> 自动标记已回满
    later = datetime(2026, 12, 27, 7, 30, 0)
    st_full = estimate_stamina_recovery(entries, now=later)
    assert st_full.is_full is True
    assert st_full.estimated_now == 240
    assert st_full.seconds_to_full == 0
    assert format_countdown_hm(0) == "已回满"

    # 4) 不足 30 跳过时（「当前精力 18 不足 30」）同样能提取剩余精力并推算
    _, metrics = parse_summary_metrics("stamina", "当前精力 18 不足 30，无需刷取「资金筹集」")
    assert metrics["stamina_remaining"] == 18
