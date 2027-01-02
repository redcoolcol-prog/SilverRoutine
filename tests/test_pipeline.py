"""自由组合任务方案（Pipeline）模型、执行引擎与 GUI 交互全量离线测试（严禁发真输入）。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from svhp.capture import CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, StopRequested, TaskTimeoutError
from svhp.input import DryRunInput
from svhp.ledger import load_ledger_entries
from svhp.pipeline import (
    PIPELINE_CATALOG,
    PipelineItem,
    PipelineProfile,
    PipelineStore,
    build_default_profiles,
    format_item_summary,
    is_standard_daily_sequence,
    load_pipeline_store,
    normalize_item_params,
    run_pipeline,
    save_pipeline_store,
)
from svhp.progress import load_daily_progress, record_step_progress
from svhp.tasks.stamina_data import CombatConfig, StaminaPlanItem
from svhp.vision import OcrBox


def _blank_frame() -> np.ndarray:
    return np.full((1080, 1920, 3), 24, dtype=np.uint8)


class _FakeOcr:
    def __init__(self, entries: list[tuple[str, tuple[int, int, int, int], float]]) -> None:
        self.entries = entries

    def read(self, image: np.ndarray, *, roi=None, use_cache=None) -> list[OcrBox]:
        h, w = image.shape[:2]
        if roi is not None:
            x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
        else:
            x0, y0, x1, y1 = 0, 0, w, h
        out: list[OcrBox] = []
        for text, (bx0, by0, bx1, by1), conf in self.entries:
            cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                out.append(OcrBox(text=text, confidence=conf, box=((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1))))
        return out


class _StaticSource:
    def __init__(self, image: np.ndarray) -> None:
        self._img = image

    def grab(self) -> CapturedFrame:
        return CapturedFrame(
            image=self._img,
            client_image=self._img,
            transform=CanvasTransform.identity(1920, 1080),
            source="test",
        )

    def close(self) -> None:
        pass


def _make_ctx(*, dry_run: bool = True, ocr_entries=None) -> BotContext:
    # 默认给出一帧标准 1920×1080 Esc 菜单第 1 页画面（满足 detect_page -> menu 及入口定位）
    entries = ocr_entries if ocr_entries is not None else [
        ("声望", (900, 210, 990, 260), 0.99),
        ("脱离卡死", (1520, 650, 1630, 690), 0.99),
        ("待办事项", (420, 440, 560, 490), 0.98),
        ("角色", (620, 440, 720, 490), 0.98),
        ("地产", (1180, 440, 1280, 490), 0.98),
        ("侦探行令", (1380, 440, 1520, 490), 0.98),
    ]
    now = [0.0]
    return BotContext(
        _StaticSource(_blank_frame()),
        input_backend=DryRunInput(),
        ocr=_FakeOcr(entries),
        dry_run=dry_run,
        sleep_fn=lambda dt: now.__setitem__(0, now[0] + max(0.0, float(dt))),
        clock_fn=lambda: now[0],
    )


# ---------- 1. 模型、持久化与参数规范化 ----------
def test_pipeline_store_defaults_roundtrip_and_corruption_fallback(tmp_path: Path):
    path = tmp_path / "pipelines.json"
    # 首次无文件：继承旧版 selected_steps 勾选状态
    st = load_pipeline_store(path, legacy_selected_steps=["stamina", "todo"])
    assert st.active_profile().id == "default_daily"
    enabled_ids = [it.task_id for it in st.active_profile().enabled_items()]
    assert enabled_ids == ["stamina", "todo"]
    assert len(st.profiles) == 3

    # 保存自定义多方案并重新读取（旧配置中残留的 night_time 会被安全忽略）
    custom = PipelineProfile(
        id="weekend",
        name="周末全套",
        items=(
            PipelineItem("u2", "stamina", True, {"mode": "custom", "target": "告别与焚毁", "rounds": 3, "stage_tier": 0}),
            PipelineItem("u3", "coffee", True, {"mode": "custom", "tab": "峰值营业", "max_rounds": 2, "auto_advance_stage": False}),
            PipelineItem("u4", "hilbert", True, {"mode": "custom", "play_mode": "floor1_farm", "difficulty": 3, "max_rounds": 4}),
            PipelineItem("u5", "redvine", True, {"mode": "custom", "character_index": 2, "difficulty": 8, "loops": 3}),
        ),
    )
    save_pipeline_store(PipelineStore(active_profile_id="weekend", profiles=(*st.profiles, custom)), path)
    loaded = load_pipeline_store(path)
    assert loaded.active_profile().id == "weekend"
    assert len(loaded.active_profile().items) == 4
    # 角色 02 最高难度为 3，redvine 规范化应自动夹紧至 3
    assert loaded.active_profile().items[3].params["difficulty"] == 3
    assert loaded.active_profile().items[0].params["target"] == "告别与焚毁"
    # 任务库不再提供独立 night_time（由清体力默认自动触发）
    assert all(spec.id != "night_time" for spec in PIPELINE_CATALOG)

    # 损坏 JSON 自动安全回退内置默认
    path.write_text("{broken json", encoding="utf-8")
    fallback = load_pipeline_store(path)
    assert fallback.active_profile().id == "default_daily"


def test_normalize_item_params_and_summary_formatting():
    p_st = normalize_item_params("stamina", {"mode": "custom", "target": "实战锻炼", "rounds": 99, "stage_tier": 4})
    assert p_st == {"mode": "custom", "target": "实战锻炼", "rounds": 10, "stage_tier": 4}
    summary = format_item_summary(PipelineItem("a", "stamina", True, p_st))
    assert "实战锻炼" in summary and "10 轮" in summary and "四阶" in summary

    summary_global = format_item_summary(
        PipelineItem("b", "stamina", True, {}),
        global_stamina_target="动机分析",
        global_stamina_queue=(StaminaPlanItem("狼王的狩猎", 2),),
        global_schedule_enabled=True,
    )
    assert "多本排班" in summary_global and "狼王的狩猎×2" in summary_global

    assert normalize_item_params("hilbert", {"mode": "saved"}) == {}
    p_hb_legacy = normalize_item_params("hilbert", {"mode": "custom", "play_mode": "full_run", "difficulty": 2, "max_rounds": 3})
    assert p_hb_legacy["difficulty"] == 2 and "card_strategy" not in p_hb_legacy
    p_hb_new = normalize_item_params("hilbert", {"mode": "custom", "card_strategy": "smart_survival", "ensure_simplified_combat": False})
    assert p_hb_new["card_strategy"] == "smart_survival"
    assert p_hb_new["ensure_simplified_combat"] is False
    assert "生存选卡" in format_item_summary(PipelineItem("h_new", "hilbert", True, p_hb_new))
    assert normalize_item_params("estate", {"mode": "custom"}) == {}


def test_is_standard_daily_sequence():
    std = build_default_profiles()[0].items
    assert is_standard_daily_sequence(std) is True
    # 含玩法或重复日常均不再视为标准日常
    assert is_standard_daily_sequence((*std, PipelineItem("x", "coffee", True))) is False
    assert is_standard_daily_sequence((*std, PipelineItem("y", "stamina", True))) is False


# ---------- 2. 自由编排执行引擎（全离线，严禁发真输入） ----------
def test_run_pipeline_dry_run_mixed_sequence():
    ctx = _make_ctx(dry_run=True)
    items = (
        PipelineItem("s1", "stamina", True, {"mode": "custom", "target": "永恒与瞬息", "rounds": 3}),
        PipelineItem("c1", "coffee", True, {"mode": "custom", "tab": "日常营业", "max_rounds": 2}),
        PipelineItem("h1", "hilbert", False),  # 未勾选应跳过
        PipelineItem("t1", "todo", True),
    )
    events: list[tuple[str, str, str]] = []
    msg = run_pipeline(
        ctx,
        items,
        profile_name="自由测试方案",
        on_item=lambda uid, tid, st, _d: events.append((uid, tid, st)),
    )
    assert "[演练]" in msg
    assert "自由测试方案" in msg
    assert [uid for uid, _, _ in events] == ["s1", "c1", "t1"]
    assert all(st == "planned" for _, _, st in events)


def test_run_pipeline_executes_mixed_daily_and_activities_with_overrides(tmp_path: Path, monkeypatch):
    """验证混合方案按顺序串联：清体力默认自动调深夜 -> 独立指定轮数 -> 咖啡 -> 旅馆 -> 红藤 -> 全局清体力 -> 待办，且跨节点安全复位。"""
    import svhp.pipeline as pl
    import svhp.tasks.game_time as gt_mod
    import svhp.tasks.stamina as st_mod

    calls: list[tuple[str, object]] = []
    resets: list[int] = []

    monkeypatch.setattr(pl, "_safe_return_to_hud", lambda ctx, max_esc=8: resets.append(max_esc))
    monkeypatch.setattr(gt_mod, "ensure_night_time_for_stamina", lambda ctx: (calls.append(("auto_night_time", None)), "已调至 0:00")[1])
    monkeypatch.setattr(
        st_mod,
        "run_stamina_queue",
        lambda ctx, queue, combat_config=None, default_target="": (
            calls.append(("stamina_queue", ([(q.target, q.rounds) for q in queue], combat_config.stage_tier if combat_config else 0))),
            "清体力队列完成",
        )[1],
    )
    monkeypatch.setattr(
        st_mod,
        "run_stamina_target",
        lambda ctx, target, combat_config=None: (calls.append(("stamina_target", target)), f"{target}刷空")[1],
    )
    monkeypatch.setattr(
        pl,
        "_run_coffee_node",
        lambda ctx, params, data_dir: (calls.append(("coffee", dict(params))), "咖啡2轮完成")[1],
    )
    monkeypatch.setattr(
        pl,
        "_run_hilbert_node",
        lambda ctx, params, data_dir: (calls.append(("hilbert", dict(params))), "旅馆3轮完成")[1],
    )
    monkeypatch.setattr(
        pl,
        "_run_redvine_node",
        lambda ctx, params, data_dir: (calls.append(("redvine", dict(params))), "红藤2轮完成")[1],
    )
    # 替换 todo 的页面检测和 runner，避免真实等待
    orig_todo = pl._DAILY_STEP_MAP["todo"]
    orig_stamina = pl._DAILY_STEP_MAP["stamina"]
    monkeypatch.setitem(
        pl._DAILY_STEP_MAP,
        "todo",
        type(orig_todo)(
            id="todo",
            name="待办事项",
            menu_entry="待办事项",
            menu_shortcut=None,
            ready_check=lambda _img, _ocr: True,
            runner=lambda _ctx: (calls.append(("todo", None)), "待办已领")[1],
        ),
    )
    monkeypatch.setitem(
        pl._DAILY_STEP_MAP,
        "stamina",
        type(orig_stamina)(
            id="stamina",
            name="历练清体力",
            menu_entry="待办事项",
            menu_shortcut=None,
            ready_check=lambda _img, _ocr: True,
            runner=orig_stamina.runner,
        ),
    )

    ctx = _make_ctx(dry_run=False)
    items = (
        PipelineItem("u_st1", "stamina", True, {"mode": "custom", "target": "永恒与瞬息", "rounds": 2, "stage_tier": 4}),
        PipelineItem("u_coffee", "coffee", True, {"mode": "custom", "tab": "峰值营业", "max_rounds": 2}),
        PipelineItem("u_hilbert", "hilbert", True, {"mode": "custom", "play_mode": "floor1_farm", "max_rounds": 3}),
        PipelineItem("u_redvine", "redvine", True, {"mode": "custom", "character_index": 2, "difficulty": 2, "loops": 2}),
        PipelineItem("u_st2", "stamina", True, {}),
        PipelineItem("u_todo", "todo", True),
    )
    statuses: list[tuple[str, str]] = []
    ledger_p = tmp_path / "daily_ledger.jsonl"
    out = run_pipeline(
        ctx,
        items,
        profile_name="全功能连刷",
        on_item=lambda uid, _tid, st, _d: statuses.append((uid, st)),
        stamina_target="资金筹集",
        combat_config=CombatConfig(),  # 默认 auto_night_time=True，选清体力即自动调深夜
        ledger_path=ledger_p,
        data_dir=tmp_path,
    )
    assert "全功能连刷" in out and "共 6 项" in out
    assert [c[0] for c in calls] == [
        "auto_night_time",
        "stamina_queue",
        "coffee",
        "hilbert",
        "redvine",
        "auto_night_time",
        "stamina_target",
        "todo",
    ]
    assert calls[1][1] == ([("永恒与瞬息", 2)], 4)
    assert calls[6][1] == "资金筹集"
    assert len(resets) == 6  # 每个任务节点收尾都安全回大世界
    # 确认 6 项任务 + 1 条总计均写入行动卷宗
    entries = load_ledger_entries(ledger_p)
    assert len(entries) == 7
    assert entries[-1].task_id == "pipeline"
    assert ("u_st1", "done") in statuses and ("u_st2", "done") in statuses


def test_run_pipeline_retry_and_hard_stop_boundaries(tmp_path: Path, monkeypatch):
    """验证偶发超时可复位重试一次；F8 急停与买体力硬拦截绝不重试，且诊断快照隔离到 tmp_path 并正确归类 SR-5005。"""
    import json
    import svhp.diagnostics as diag_mod
    import svhp.pipeline as pl

    diag_dir = tmp_path / "diagnostics"
    orig_save_snap = diag_mod.save_failure_snapshot
    monkeypatch.setattr(
        pl,
        "save_failure_snapshot",
        lambda task_id, exc, frame, **kw: orig_save_snap(
            task_id, exc, frame, diagnostics_dir=diag_dir, **kw
        ),
    )

    attempts = {"coffee": 0, "hilbert": 0}
    monkeypatch.setattr(pl, "_safe_return_to_hud", lambda ctx, max_esc=8: None)

    def _flaky_coffee(ctx, params, data_dir):
        attempts["coffee"] += 1
        if attempts["coffee"] == 1:
            raise TaskTimeoutError("偶发界面加载超时")
        return "重试后成功"

    monkeypatch.setattr(pl, "_run_coffee_node", _flaky_coffee)
    ctx = _make_ctx(dry_run=False)
    res = run_pipeline(
        ctx,
        (PipelineItem("c1", "coffee", True),),
        retry_failed_step=True,
        data_dir=tmp_path,
    )
    assert attempts["coffee"] == 2
    assert "重试后成功" in res

    # 安全红线（补充精力硬拦截）绝不重试，且在 pipeline_hilbert 下正确归类为 SR-5005（不得误归 SR-4002）
    def _refill_hilbert(ctx, params, data_dir):
        attempts["hilbert"] += 1
        raise RuntimeError("检测到补充精力/购买提示，已硬拦截并安全停止")

    monkeypatch.setattr(pl, "_run_hilbert_node", _refill_hilbert)
    with pytest.raises(RuntimeError, match="硬拦截"):
        run_pipeline(
            ctx,
            (PipelineItem("h1", "hilbert", True),),
            retry_failed_step=True,
            data_dir=tmp_path,
        )
    assert attempts["hilbert"] == 1

    snaps = sorted(p for p in diag_dir.iterdir() if p.is_dir())
    assert len(snaps) == 1
    report = json.loads((snaps[0] / "report.json").read_text(encoding="utf-8"))
    assert report["task"] == "pipeline_hilbert"
    assert report["error_code"] == "SR-5005"

    # F8 急停绝不重试
    attempts["coffee"] = 0
    monkeypatch.setattr(pl, "_run_coffee_node", lambda *a, **kw: (_ for _ in ()).throw(StopRequested("F8")))
    with pytest.raises(StopRequested):
        run_pipeline(ctx, (PipelineItem("c2", "coffee", True),), retry_failed_step=True, data_dir=tmp_path)


def test_run_pipeline_standard_daily_resume_progress(tmp_path: Path, monkeypatch):
    """验证纯标准日常方案支持断点续跑并记录今日进度。"""
    import svhp.pipeline as pl

    monkeypatch.setattr(pl, "_safe_return_to_hud", lambda ctx, max_esc=8: None)
    ran: list[str] = []
    for sid in ("stamina", "estate", "battle_pass", "gift", "todo"):
        orig = pl._DAILY_STEP_MAP[sid]
        monkeypatch.setitem(
            pl._DAILY_STEP_MAP,
            sid,
            type(orig)(
                id=sid,
                name=orig.name,
                menu_entry=orig.menu_entry,
                menu_shortcut=None,
                ready_check=lambda _img, _ocr: True,
                runner=lambda _ctx, s=sid: (ran.append(s), f"{s}_ok")[1],
            ),
        )
    monkeypatch.setattr(pl, "run_gift", lambda _ctx, gift_config=None: (ran.append("gift"), "gift_ok")[1])
    prog_p = tmp_path / "daily_progress.json"
    record_step_progress("stamina", "done", prog_p)
    record_step_progress("estate", "done", prog_p)

    items = build_default_profiles()[0].items
    ctx = _make_ctx(dry_run=False)
    run_pipeline(
        ctx,
        items,
        progress_path=prog_p,
        resume=True,
        combat_config=CombatConfig(auto_night_time=False),
    )
    assert ran == ["battle_pass", "gift", "todo"]
    prog = load_daily_progress(prog_p)
    assert prog.steps["battle_pass"] == "done" and prog.steps["gift"] == "done" and prog.steps["todo"] == "done"


# ---------- 3. GUI 自由组合编排器与主窗口完整集成 ----------
def test_gui_pipeline_panel_and_launcher_integration(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from svhp.gui import LauncherWindow

    app = QApplication.instance() or QApplication([])
    prefs_p = tmp_path / "launcher_prefs.json"
    prog_p = tmp_path / "daily_progress.json"
    ledger_p = tmp_path / "daily_ledger.jsonl"

    win = LauncherWindow(prefs_path=prefs_p, progress_path=prog_p, ledger_path=ledger_p)
    try:
        # 独立导航页验证：第 0 页为原汁原味的今日行程，第 1 页为独立的「任务编排」页
        assert win.pages.count() == 6
        assert win.nav_group.button(1).text().strip() != "" or win.pages.widget(1) is not None
        assert win.btn_pipeline_start.text() == "开始方案"
        win._switch_page(1)
        assert win.pages.currentIndex() == 1

        panel = win.pipeline_panel
        assert panel.active_profile().id == "default_daily"
        assert [it.task_id for it in panel.current_items()] == ["stamina", "estate", "battle_pass", "gift", "todo"]

        # 1) 新建自定义方案并从任务库自由组合多个小任务（含重复同类任务与独立参数覆盖）
        prof = panel.create_profile("我的自由连刷", items=())
        assert prof is not None and panel.active_profile().name == "我的自由连刷"
        assert panel.current_items() == ()

        u_estate = panel.add_task("estate")
        u_st1 = panel.add_task("stamina", params={"mode": "custom", "target": "告别与焚毁", "rounds": 3, "stage_tier": 0})
        u_coffee = panel.add_task("coffee", params={"mode": "custom", "tab": "峰值营业", "max_rounds": 2})
        u_hilbert = panel.add_task("hilbert", params={"mode": "custom", "play_mode": "floor1_farm", "max_rounds": 5})
        u_st2 = panel.add_task("stamina")  # 第二条历练（跟随全局）
        assert all(x is not None for x in (u_estate, u_st1, u_coffee, u_hilbert, u_st2))
        assert [it.task_id for it in panel.current_items()] == ["estate", "stamina", "coffee", "hilbert", "stamina"]

        # 2) 任务库角标计数与搜索筛选
        assert "[2]" in panel._catalog_btns["stamina"].text()
        assert "[1]" in panel._catalog_btns["hilbert"].text()
        panel.edit_catalog_search.setText("旅馆")
        assert not panel._catalog_btns["hilbert"].isHidden()
        assert panel._catalog_btns["coffee"].isHidden()
        panel.edit_catalog_search.clear()

        # 3) 拖拽重排 / 上下移动 / 复制 / 取消勾选 / 独立状态刷新
        assert panel.move_item(3, 1) is True  # 把 hilbert 移到索引 1
        assert [it.task_id for it in panel.current_items()] == ["estate", "hilbert", "stamina", "coffee", "stamina"]
        panel._on_item_dropped(u_coffee, 1)   # 模拟拖拽把 coffee 放到索引 1
        assert [it.task_id for it in panel.current_items()] == ["estate", "coffee", "hilbert", "stamina", "stamina"]

        panel.set_item_enabled(u_hilbert, False)
        assert [it.task_id for it in win.selected_pipeline_items()] == ["estate", "coffee", "stamina", "stamina"]

        # 按 uid 精确刷新同类型两条 stamina 中的第一条，不影响第二条
        win._on_pipeline_item_state(u_st1, "stamina", "done", "周本完成")
        assert panel.row_for_uid(u_st1).state == "done"
        assert panel.row_for_uid(u_st2).state == "idle"

        # 4) 展开单条参数面板并修改参数，摘要实时联动
        row_c = panel.row_for_uid(u_coffee)
        assert row_c is not None and row_c.param_panel is not None
        row_c.set_expanded(True)
        assert row_c._expanded is True
        panel.set_item_params(u_coffee, {"mode": "custom", "tab": "日常营业", "max_rounds": 4, "auto_advance_stage": True})
        assert "日常营业" in row_c.desc and "4 轮" in row_c.desc

        # 5) 一键 ZIP 备份 -> 删除方案 -> 一键还原热重载验证
        bak_zip = tmp_path / "pipeline_bak.zip"
        ok_bak, _ = win.backup_data_to_zip(bak_zip)
        assert ok_bak

        assert panel.delete_active_profile() is True
        assert all(p.name != "我的自由连刷" for p in panel.store.profiles)

        ok_res, _ = win.restore_data_from_zip(bak_zip)
        assert ok_res
        assert panel.active_profile().name == "我的自由连刷"
        assert [it.task_id for it in panel.current_items()] == ["estate", "coffee", "hilbert", "stamina", "stamina"]
    finally:
        win.close()
        app.processEvents()

    # 第二次启动：确认自定义方案与独立参数完整持久恢复
    win2 = LauncherWindow(prefs_path=prefs_p, progress_path=prog_p, ledger_path=ledger_p)
    try:
        assert win2.pipeline_panel.active_profile().name == "我的自由连刷"
        items2 = win2.pipeline_panel.current_items()
        assert len(items2) == 5
        assert items2[1].params["max_rounds"] == 4
        assert items2[2].enabled is False
        assert items2[3].params["target"] == "告别与焚毁"
    finally:
        win2.close()
        app.processEvents()


def test_styled_message_dialog_frameless_and_chinese_choices():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from svhp.gui.dialogs import PromptTextDialog, StyledMessageDialog

    app = QApplication.instance() or QApplication([])
    dlg = StyledMessageDialog(
        "删除任务方案",
        "确定删除方案「标准日常」吗？",
        tone="danger",
        choices=(("cancel", "取 消", False), ("ok", "确认删除", True)),
        default_key="cancel",
        cancel_key="cancel",
    )
    try:
        assert bool(dlg.windowFlags() & Qt.WindowType.FramelessWindowHint)
        assert dlg.choice_buttons["ok"].text() == "确认删除"
        assert dlg.choice_buttons["cancel"].text() == "取 消"
        dlg.choice_buttons["ok"].click()
        assert dlg.selected_key == "ok"
    finally:
        dlg.close()
        app.processEvents()

    prompt = PromptTextDialog("新建任务方案", "为新方案命名", default_text="测试方案")
    try:
        assert bool(prompt.windowFlags() & Qt.WindowType.FramelessWindowHint)
        assert prompt.value == "测试方案"
    finally:
        prompt.close()
        app.processEvents()


def test_confirm_safe_activity_exit_and_risk_blocking() -> None:
    from svhp.pipeline import _confirm_safe_activity_exit

    # 安全退出咖啡工坊确认弹窗 -> 允许点击「确认」
    safe_ocr = _FakeOcr(
        [
            ("是否退出咖啡工坊？", (820, 480, 1100, 520), 0.99),
            ("确认", (1080, 620, 1180, 660), 0.99),
            ("取消", (740, 620, 840, 660), 0.99),
        ]
    )
    dry = DryRunInput()
    ctx = BotContext(_StaticSource(_blank_frame()), ocr=safe_ocr, input_backend=dry, dry_run=True)
    assert _confirm_safe_activity_exit(ctx) is True
    assert len(dry.actions) == 1 and "click" in str(dry.actions[0])

    # 含风险词（如放弃奖励/购买/退出游戏）-> 绝不点击
    risk_ocr = _FakeOcr(
        [
            ("是否退出咖啡工坊并放弃奖励？", (760, 480, 1160, 520), 0.99),
            ("确认", (1080, 620, 1180, 660), 0.99),
        ]
    )
    dry2 = DryRunInput()
    ctx2 = BotContext(_StaticSource(_blank_frame()), ocr=risk_ocr, input_backend=dry2, dry_run=True)
    assert _confirm_safe_activity_exit(ctx2) is False
    assert not dry2.actions


def test_pipeline_run_condition_legacy_compat_and_conditional_skip(tmp_path):
    """验证 Pipeline 节点 run_condition 向下兼容、条件徽章、星期与周常跳过逻辑（纯 DryRunInput）。"""
    from datetime import datetime
    import json
    import numpy as np
    import pytest

    from svhp.capture import ImageFileSource
    from svhp.engine import BotContext
    from svhp.input import DryRunInput
    from svhp.pipeline import (
        PipelineItem,
        PipelineProfile,
        export_pipeline_profile_share,
        format_run_condition_badge,
        import_pipeline_profile_share,
        load_pipeline_store,
        run_pipeline,
        should_run_item,
    )
    from svhp.progress import mark_weekly_task_done
    from svhp.vision import OcrBox

    # 1) 旧版 pipelines.json（不含 run_condition）100% 向下兼容，默认 always
    legacy_path = tmp_path / "pipelines.json"
    legacy_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "active_profile_id": "p1",
                "profiles": [
                    {
                        "id": "p1",
                        "name": "旧方案",
                        "items": [{"uid": "u1", "task_id": "stamina", "enabled": True}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    store = load_pipeline_store(legacy_path)
    assert store.active_profile().items[0].run_condition == {"mode": "always"}
    assert format_run_condition_badge(store.active_profile().items[0].run_condition) == ""

    # 2) 条件徽章与判定：weekdays 与 until_weekly_done
    it_day = PipelineItem(
        uid="u_day",
        task_id="hilbert",
        enabled=True,
        run_condition={"mode": "weekdays", "weekdays": ["SAT", "MON"]},
    )
    assert format_run_condition_badge(it_day.run_condition, task_id="hilbert") == "仅周一/周六"
    mon_dt = datetime(2027, 1, 4, 10, 0, 0)  # 周一
    tue_dt = datetime(2027, 1, 5, 10, 0, 0)  # 周二
    assert should_run_item(it_day, now=mon_dt, reset_hour=4)[0] is True
    ok_tue, reason_tue = should_run_item(it_day, now=tue_dt, reset_hour=4)
    assert ok_tue is False and "仅周一/周六" in reason_tue

    wk_path = tmp_path / "weekly_progress.json"
    it_wk = PipelineItem(
        uid="u_wk",
        task_id="hilbert",
        enabled=True,
        run_condition={"mode": "until_weekly_done", "weekly_key": "hilbert_weekly"},
    )
    assert format_run_condition_badge(it_wk.run_condition, task_id="hilbert") == "本周未满执行"
    wk_prog_done = mark_weekly_task_done("hilbert_weekly", path=wk_path, now=mon_dt, reset_hour=4)
    ok_wk, reason_wk = should_run_item(it_wk, now=mon_dt, reset_hour=4, weekly_progress=wk_prog_done)
    assert ok_wk is False and "希尔伯特周报酬" in reason_wk

    # 3) run_pipeline 全节点条件跳过时优雅返回清晰汇总，不发输入、不报错
    class _StubOcr:
        def read(self, _img, *, roi=None, use_cache=None):
            return [OcrBox("LV.60", 0.99, ((10, 10), (50, 10), (50, 30), (10, 30)))]

    ctx = BotContext(
        ImageFileSource(np.zeros((1080, 1920, 3), dtype=np.uint8)),
        ocr=_StubOcr(),
        input_backend=DryRunInput(),
        dry_run=True,
        stop_check=lambda: False,
    )
    events: list[tuple[str, str, str, str]] = []
    summary = run_pipeline(
        ctx,
        [it_day, it_wk],
        profile_name="周常测试",
        on_item=lambda u, t, s, m: events.append((u, t, s, m)),
        weekly_progress_path=wk_path,
        data_dir=tmp_path,
        daily_reset_hour=4,
        now=tue_dt,
    )
    assert "条件跳过" in summary
    assert len(events) == 2 and all(st == "done" and "条件跳过" in msg for _, _, st, msg in events)

    # 4) 方案脱敏抄作业导出与严格校验导入（含敏感脱敏与同名冲突防覆写）
    prof = PipelineProfile(
        id="local_secret_id",
        name=r"我的方案 C:\Users\Alice\dir",
        items=(it_day, it_wk),
    )
    share_str = export_pipeline_profile_share(prof)
    assert "SilverRoutine.PipelineShare" in share_str
    assert "Alice" not in share_str
    assert "local_secret_id" not in share_str

    imported = import_pipeline_profile_share(share_str, existing_names=[r"我的方案 C:\Users\***\dir"])
    assert imported.id != prof.id
    assert imported.name.endswith("(导入)")
    assert len(imported.items) == 2
    assert imported.items[0].run_condition == {"mode": "weekdays", "weekdays": ["MON", "SAT"]}
    assert imported.items[1].run_condition == {"mode": "until_weekly_done", "weekly_key": "hilbert_weekly"}

    # 严格 Schema 校验拒收非法 JSON / 未知任务 / 空任务
    with pytest.raises(ValueError, match="格式无效"):
        import_pipeline_profile_share("{bad json")
    with pytest.raises(ValueError, match="无法识别的任务类型"):
        import_pipeline_profile_share(json.dumps({"profile": {"name": "坏", "items": [{"task_id": "evil_task"}]}}))
    with pytest.raises(ValueError, match="不能为空"):
        import_pipeline_profile_share(json.dumps({"profile": {"name": "空", "items": []}}))
