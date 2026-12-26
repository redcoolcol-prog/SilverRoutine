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
