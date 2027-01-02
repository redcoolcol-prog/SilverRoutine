from __future__ import annotations

from svhp.progress import (
    filter_remaining_steps,
    last_interrupted_step,
    load_daily_progress,
    record_step_progress,
    reset_daily_progress,
)


def test_daily_progress_record_resume_and_day_rollover(tmp_path):
    p = tmp_path / "daily_progress.json"
    record_step_progress("mail", "done", p, today="2026-12-20")
    record_step_progress("estate", "failed", p, today="2026-12-20")

    prog = load_daily_progress(p, today="2026-12-20")
    assert last_interrupted_step(prog) == "estate"
    assert filter_remaining_steps(["mail", "estate", "activity"], prog) == ["estate", "activity"]

    # 跨日自动重置
    next_day = load_daily_progress(p, today="2026-12-21")
    assert next_day.steps == {}
    assert last_interrupted_step(next_day) is None

    # 显式重置
    reset_daily_progress(p, today="2026-12-20")
    cleared = load_daily_progress(p, today="2026-12-20")
    assert cleared.steps == {}
    assert last_interrupted_step(cleared) is None


def test_weekly_progress_logical_week_boundary_and_persistence(tmp_path):
    """验证周一 reset_hour 跨周复位边界、周常进度读写、取消勾选与手动重置。"""
    from datetime import datetime
    from svhp.config import DATA_DIR, WEEKLY_PROGRESS_PATH
    from svhp.progress import (
        load_weekly_progress,
        logical_week_key,
        mark_weekly_task_done,
        reset_weekly_progress,
    )

    assert WEEKLY_PROGRESS_PATH == DATA_DIR / "weekly_progress.json"

    # 2027-01-04 为周一：03:59 归属上一日（周日 2027-01-03 -> 2026-W53），04:00 跨入新一周（2027-W01）
    mon_before = datetime(2027, 1, 4, 3, 59, 59)
    mon_after = datetime(2027, 1, 4, 4, 0, 0)
    wk_before = logical_week_key(mon_before, reset_hour=4)
    wk_after = logical_week_key(mon_after, reset_hour=4)
    assert wk_before == "2026-W53"
    assert wk_after == "2027-W01"
    assert wk_before != wk_after

    wp = tmp_path / "weekly_progress.json"
    # 上周标记完成
    p1 = mark_weekly_task_done("hilbert_weekly", path=wp, now=mon_before, reset_hour=4)
    assert p1.week_key == "2026-W53"
    assert p1.is_done("hilbert_weekly") is True

    # 同周再次读取保留
    p1_again = load_weekly_progress(wp, now=mon_before, reset_hour=4)
    assert p1_again.is_done("hilbert_weekly") is True

    # 跨到周一 04:00 自动归零新一周
    p2 = load_weekly_progress(wp, now=mon_after, reset_hour=4)
    assert p2.week_key == "2027-W01"
    assert p2.is_done("hilbert_weekly") is False

    # 新一周标记两项并支持取消单项与重置本周
    mark_weekly_task_done("hilbert_weekly", path=wp, now=mon_after, reset_hour=4)
    mark_weekly_task_done("coffee_weekly", path=wp, now=mon_after, reset_hour=4)
    p3 = load_weekly_progress(wp, now=mon_after, reset_hour=4)
    assert p3.is_done("hilbert_weekly") and p3.is_done("coffee_weekly")

    mark_weekly_task_done("coffee_weekly", done=False, path=wp, now=mon_after, reset_hour=4)
    p4 = load_weekly_progress(wp, now=mon_after, reset_hour=4)
    assert p4.is_done("hilbert_weekly") and not p4.is_done("coffee_weekly")

    reset_weekly_progress(wp, now=mon_after, reset_hour=4)
    p5 = load_weekly_progress(wp, now=mon_after, reset_hour=4)
    assert p5.done == {}
