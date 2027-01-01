"""周历自动排班与 progress.py 跨日刷新衔接离线单元测试。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from svhp.gui.prefs import LauncherPrefs, load_launcher_prefs, save_launcher_prefs
from svhp.progress import (
    load_daily_progress,
    logical_date_str,
    record_step_progress,
    reset_daily_progress,
)
from svhp.tasks.stamina_data import (
    StaminaPlanItem,
    StaminaPreset,
    cleanup_weekly_preset_map_on_delete,
    normalize_daily_reset_hour,
    normalize_weekly_preset_map,
    rename_weekly_preset_map_entry,
    resolve_logical_weekday,
    resolve_weekly_stamina_queue,
)


def test_resolve_logical_weekday_reset_hour_boundaries():
    # 2026-05-05 是周二（TUE）
    tue_0359 = datetime(2026, 5, 5, 3, 59, 59)
    tue_0400 = datetime(2026, 5, 5, 4, 0, 0)
    tue_0459 = datetime(2026, 5, 5, 4, 59, 0)
    tue_0500 = datetime(2026, 5, 5, 5, 0, 0)

    # 默认 04:00 跨日：周二 03:59 归属周一，04:00 切为周二
    assert resolve_logical_weekday(tue_0359, reset_hour=4) == "MON"
    assert resolve_logical_weekday(tue_0400, reset_hour=4) == "TUE"

    # 00:00 自然日跨日
    assert resolve_logical_weekday(tue_0359, reset_hour=0) == "TUE"

    # 05:00 跨日
    assert resolve_logical_weekday(tue_0459, reset_hour=5) == "MON"
    assert resolve_logical_weekday(tue_0500, reset_hour=5) == "TUE"

    # 周一凌晨 02:00 归属周日
    mon_0200 = datetime(2026, 5, 4, 2, 0, 0)
    assert resolve_logical_weekday(mon_0200, reset_hour=4) == "SUN"

    assert normalize_daily_reset_hour(4) == 4
    assert normalize_daily_reset_hour(0) == 0
    assert normalize_daily_reset_hour(5) == 5
    assert normalize_daily_reset_hour(9) == 4


def test_resolve_weekly_stamina_queue_hit_fallback_and_manual_override():
    p_mon = StaminaPreset("周一清周本", (StaminaPlanItem("永恒与瞬息", 2),))
    p_tue = StaminaPreset("周二刷资金", (StaminaPlanItem("资金筹集", 3),))
    fallback = (StaminaPlanItem("实战锻炼", 1), StaminaPlanItem("动机分析", 2))
    wmap = {"MON": "周一清周本", "TUE": "周二刷资金", "WED": "已删除预设"}

    # 周二 03:59（04:00 跨日）命中周一预设
    q1, name1, wday1, src1 = resolve_weekly_stamina_queue(
        wmap,
        [p_mon, p_tue],
        fallback,
        enabled=True,
        now=datetime(2026, 5, 5, 3, 59),
        reset_hour=4,
    )
    assert (wday1, src1, name1) == ("MON", "weekly_preset", "周一清周本")
    assert q1 == p_mon.queue

    # 周二 04:00 切到周二预设
    q2, name2, wday2, src2 = resolve_weekly_stamina_queue(
        wmap,
        [p_mon, p_tue],
        fallback,
        enabled=True,
        now=datetime(2026, 5, 5, 4, 0),
        reset_hour=4,
    )
    assert (wday2, src2, name2) == ("TUE", "weekly_preset", "周二刷资金")
    assert q2 == p_tue.queue

    # 临时手动覆盖时不被周历刷回
    q_ov, name_ov, wday_ov, src_ov = resolve_weekly_stamina_queue(
        wmap,
        [p_mon, p_tue],
        fallback,
        enabled=True,
        now=datetime(2026, 5, 5, 10, 0),
        reset_hour=4,
        manual_override=True,
    )
    assert (wday_ov, src_ov, name_ov) == ("TUE", "manual_override", "")
    assert q_ov == fallback

    # 映射预设缺失 -> 平滑回退 fallback
    q_miss, name_miss, wday_miss, src_miss = resolve_weekly_stamina_queue(
        wmap,
        [p_mon, p_tue],
        fallback,
        enabled=True,
        now=datetime(2026, 5, 6, 10, 0),
        reset_hour=4,
    )
    assert (wday_miss, src_miss, name_miss) == ("WED", "fallback_missing", "")
    assert q_miss == fallback

    # 未映射星期 -> 平滑回退 fallback
    q_unm, _nm, wday_unm, src_unm = resolve_weekly_stamina_queue(
        wmap,
        [p_mon, p_tue],
        fallback,
        enabled=True,
        now=datetime(2026, 5, 7, 10, 0),
        reset_hour=4,
    )
    assert (wday_unm, src_unm) == ("THU", "fallback_unmapped")
    assert q_unm == fallback


def test_weekly_map_cleanup_and_rename_and_prefs_compat(tmp_path: Path):
    wmap = normalize_weekly_preset_map({"MON": "周本套", "FRI": "周本套", "SUN": "经验套"})
    cleaned = cleanup_weekly_preset_map_on_delete(wmap, "周本套")
    assert cleaned["MON"] == "" and cleaned["FRI"] == "" and cleaned["SUN"] == "经验套"

    renamed = rename_weekly_preset_map_entry(wmap, "周本套", "新周本套")
    assert renamed["MON"] == "新周本套" and renamed["FRI"] == "新周本套" and renamed["SUN"] == "经验套"

    # 旧版 prefs.json 缺少周历字段时向下兼容
    prefs_path = tmp_path / "launcher_prefs.json"
    prefs_path.write_text('{"selected_steps": ["stamina", "todo"]}', encoding="utf-8")
    loaded_legacy = load_launcher_prefs(["stamina", "estate", "battle_pass", "todo"], prefs_path)
    assert loaded_legacy.weekly_schedule_enabled is False
    assert loaded_legacy.daily_reset_hour == 4
    assert loaded_legacy.weekly_preset_map["MON"] == ""

    # 保存并重新加载新字段
    new_prefs = LauncherPrefs(
        selected_steps=["stamina"],
        weekly_schedule_enabled=True,
        weekly_preset_map={"MON": "经验套"},
        daily_reset_hour=5,
    )
    save_launcher_prefs(new_prefs, prefs_path)
    reloaded = load_launcher_prefs(["stamina", "todo"], prefs_path)
    assert reloaded.weekly_schedule_enabled is True
    assert reloaded.daily_reset_hour == 5
    assert reloaded.weekly_preset_map["MON"] == "经验套"


def test_progress_logical_date_alignment_and_compat(tmp_path: Path):
    assert logical_date_str(datetime(2026, 5, 5, 3, 59), reset_hour=4) == "2026-05-04"
    assert logical_date_str(datetime(2026, 5, 5, 4, 0), reset_hour=4) == "2026-05-05"
    assert logical_date_str(datetime(2026, 5, 5, 3, 59), reset_hour=0) == "2026-05-05"

    prog_path = tmp_path / "daily_progress.json"
    day1 = logical_date_str(datetime(2026, 5, 5, 2, 0), reset_hour=4)
    day2 = logical_date_str(datetime(2026, 5, 5, 4, 5), reset_hour=4)
    assert day1 == "2026-05-04" and day2 == "2026-05-05"

    record_step_progress("stamina", "done", prog_path, today=day1)
    assert load_daily_progress(prog_path, today=day1).steps["stamina"] == "done"
    # 04:00 跨日后自动视为新一天空进度
    assert load_daily_progress(prog_path, today=day2).steps == {}
    reset_daily_progress(prog_path, today=day1)
    assert load_daily_progress(prog_path, today=day1).steps == {}


def test_gui_weekly_schedule_override_restore_and_preset_delete(tmp_path: Path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.gui.prefs import LauncherPrefs as _LauncherPrefs
    from svhp.gui.prefs import save_launcher_prefs as _save_launcher_prefs
    from svhp.gui.window import LauncherWindow
    from svhp.tasks.stamina_data import (
        WEEKDAY_CODES,
        StaminaPlanItem as _StaminaPlanItem,
        StaminaPreset as _StaminaPreset,
    )

    _app = QApplication.instance() or QApplication([])
    prefs_path = tmp_path / "launcher_prefs.json"
    preset_a = _StaminaPreset("全天资金套", (_StaminaPlanItem("资金筹集", 3),))
    preset_b = _StaminaPreset("手动经验套", (_StaminaPlanItem("实战锻炼", 2),))
    all_days_map = {code: "全天资金套" for code in WEEKDAY_CODES}
    _save_launcher_prefs(
        _LauncherPrefs(
            selected_steps=["stamina", "todo"],
            stamina_schedule_enabled=True,
            stamina_queue=(_StaminaPlanItem("动机分析", 1),),
            stamina_presets=(preset_a, preset_b),
            weekly_schedule_enabled=True,
            weekly_preset_map=all_days_map,
            daily_reset_hour=4,
        ),
        prefs_path,
    )

    win = LauncherWindow(
        prefs_path=prefs_path,
        progress_path=tmp_path / "daily_progress.json",
        ledger_path=tmp_path / "daily_ledger.jsonl",
        logs_dir=tmp_path / "logs",
        pipelines_path=tmp_path / "pipelines.json",
    )
    try:
        # 新启动默认未手动覆盖，自动生效周历预设
        assert win._weekly_manual_override is False
        assert [(it.target, it.rounds) for it in win.effective_stamina_queue()] == [("资金筹集", 3)]

        # 当前会话手动修改排班 -> 进入临时手动覆盖，不被周历强行刷回
        win.add_stamina_queue_item("实战锻炼", 1)
        assert win._weekly_manual_override is True
        assert any(it.target == "实战锻炼" for it in win.effective_stamina_queue())
        assert "临时排班" in win.lbl_weekly_status.text()

        # 点击恢复周历 -> 回到今日周历预设
        win.restore_weekly_schedule()
        assert win._weekly_manual_override is False
        assert [(it.target, it.rounds) for it in win.effective_stamina_queue()] == [("资金筹集", 3)]

        # 模拟托盘常驻跨入新逻辑日：自动清除临时手动覆盖并刷新周历
        win.add_stamina_queue_item("实战锻炼", 1)
        assert win._weekly_manual_override is True
        win._last_logical_day = "2020-01-01"
        assert win._check_logical_day_rollover() is True
        assert win._weekly_manual_override is False
        assert [(it.target, it.rounds) for it in win.effective_stamina_queue()] == [("资金筹集", 3)]

        # 删除预设 -> 自动清理周历映射并平滑回退
        assert win.delete_stamina_preset("全天资金套") is True
        assert all(v == "" for v in win._weekly_preset_map.values())
    finally:
        win._force_quit = True
        win.close()
