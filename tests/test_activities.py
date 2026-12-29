from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import svhp.activities as act_mod
import svhp.engine as engine_mod
from svhp.activities import (
    ActivityHost,
    ActivitySpec,
    discover_activities,
    get_activity,
    list_activities,
    register_activity,
)
from svhp.capture import CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, get_task
from svhp.input import DryRunInput


class _DummySource:
    def grab(self) -> CapturedFrame:
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return CapturedFrame(
            image=img,
            client_image=img,
            transform=CanvasTransform(client_origin=(0, 0), client_size=(1920, 1080)),
            source="test",
        )

    def close(self) -> None:
        pass


@pytest.fixture()
def isolated_registry(monkeypatch):
    """隔离全局玩法与任务注册表，避免测试用例之间相互污染。"""
    monkeypatch.setattr(act_mod, "_ACTIVITIES", {})
    monkeypatch.setattr(act_mod, "_DISCOVERED_MODULES", set())
    monkeypatch.setattr(engine_mod, "_TASKS", dict(engine_mod._TASKS))


def test_activity_register_sort_and_bridge_dryrun(isolated_registry):
    calls: list[str] = []

    def _fake_task(ctx: BotContext) -> str:
        calls.append("ran")
        ctx.click_norm(0.5, 0.5, cooldown_s=0)
        return "假玩法完成"

    s_late = ActivitySpec(id="coffee", name="咖啡工坊", subtitle="自动化手冲", mode="auto", order=200, run_task=_fake_task)
    s_early = ActivitySpec(id="redvine", name="红藤秘弈", subtitle="只读策略提示", mode="copilot", order=50)
    s_hybrid = ActivitySpec(id="chess", name="街角棋社", subtitle="混合模式", mode="hybrid", badge="自定义徽章", order=50)

    assert s_late.display_badge == "自动脚本"
    assert s_early.display_badge == "纯只读副驾"
    assert s_hybrid.display_badge == "自定义徽章"

    with pytest.raises(ValueError):
        ActivitySpec(id="", name="空", subtitle="非法")
    with pytest.raises(ValueError):
        ActivitySpec(id="bad", name="坏", subtitle="非法", mode="invalid")

    register_activity(s_late)
    register_activity(s_early)
    register_activity(s_hybrid)

    assert [s.id for s in list_activities()] == ["chess", "redvine", "coffee"]
    assert get_activity("redvine").name == "红藤秘弈"
    with pytest.raises(KeyError):
        get_activity("missing")

    # 自动桥接到 svhp.engine.get_task，并可在 DryRunInput 下离线回放
    task_spec = get_task("coffee")
    assert task_spec.name == "咖啡工坊"
    backend = DryRunInput()
    ctx = BotContext(_DummySource(), input_backend=backend, dry_run=True)
    result = task_spec.fn(ctx)
    assert result == "假玩法完成"
    assert calls == ["ran"]
    assert len(backend.actions) == 1
    assert backend.actions[0]["kind"] == "click"


def test_discover_activities_isolation_and_idempotence(isolated_registry, monkeypatch, caplog):
    with tempfile.TemporaryDirectory() as td:
        pkg_dir = Path(td)
        # 正常子包
        good_pkg = pkg_dir / "fake_good_act"
        good_pkg.mkdir()
        (good_pkg / "__init__.py").write_text(
            "from svhp.activities import ActivitySpec, register_activity\n"
            "register_activity(ActivitySpec(id='fake_good_act', name='测试玩法', subtitle='ok', mode='copilot', order=10))\n"
            "LOAD_COUNT = globals().get('LOAD_COUNT', 0) + 1\n",
            encoding="utf-8",
        )
        # 损坏子模块：导入即抛异常
        (pkg_dir / "fake_broken_act.py").write_text(
            "raise RuntimeError('模拟子模块损坏')\n",
            encoding="utf-8",
        )
        # 下划线模块：应被跳过
        (pkg_dir / "_ignored_act.py").write_text(
            "raise RuntimeError('下划线模块不应被导入')\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(act_mod, "__path__", [str(pkg_dir)])
        try:
            with caplog.at_level(logging.WARNING, logger="svhp"):
                found1 = discover_activities()
                found2 = discover_activities()
            assert [s.id for s in found1] == ["fake_good_act"]
            assert [s.id for s in found2] == ["fake_good_act"]
            assert sys.modules["svhp.activities.fake_good_act"].LOAD_COUNT == 1
            assert any("fake_broken_act" in rec.message for rec in caplog.records)
            assert not any("_ignored_act" in rec.message for rec in caplog.records)
        finally:
            for mod_name in ("svhp.activities.fake_good_act", "svhp.activities.fake_broken_act", "svhp.activities._ignored_act"):
                sys.modules.pop(mod_name, None)


def test_discover_activities_pyinstaller_frozen_toc_fallback(isolated_registry, monkeypatch):
    """PyInstaller 冻结态下 pkgutil.iter_modules 扫不出目录时，必须通过 sys.meta_path[].toc 自动发现。"""
    import importlib
    import types

    with tempfile.TemporaryDirectory() as empty_td:
        monkeypatch.setattr(act_mod, "__path__", [empty_td])
        monkeypatch.setattr(sys, "frozen", True, raising=False)

        class _FakeFrozenImporter:
            toc = {
                "svhp.activities.fake_frozen_act",
                "svhp.activities.fake_frozen_act.panel",
                "svhp.activities.base",
                "svhp.activities._private_helper",
                "other_pkg.activities.ignored",
            }

        monkeypatch.setattr(sys, "meta_path", [_FakeFrozenImporter(), *sys.meta_path])

        imported: list[str] = []
        real_import = importlib.import_module

        def _fake_import(name: str, package: str | None = None):
            if name == "svhp.activities.fake_frozen_act":
                imported.append(name)
                mod = types.ModuleType(name)
                sys.modules[name] = mod
                register_activity(
                    ActivitySpec(
                        id="fake_frozen_act",
                        name="冻结态测试玩法",
                        subtitle="来自 PyInstaller toc",
                        mode="copilot",
                        order=15,
                    )
                )
                return mod
            return real_import(name, package)

        monkeypatch.setattr(importlib, "import_module", _fake_import)
        try:
            found1 = discover_activities()
            found2 = discover_activities()
            assert [s.id for s in found1] == ["fake_frozen_act"]
            assert [s.id for s in found2] == ["fake_frozen_act"]
            # 幂等且仅导入直接子包，不重复导入深层子模块或跳过项
            assert imported == ["svhp.activities.fake_frozen_act"]
        finally:
            sys.modules.pop("svhp.activities.fake_frozen_act", None)


def test_activity_host_prefs_path_isolation():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        host = ActivityHost(data_dir=root)
        p_red = host.prefs_path("redvine")
        p_cof = host.prefs_path("coffee")
        assert p_red == root / "activities" / "redvine.json"
        assert p_cof == root / "activities" / "coffee.json"
        assert p_red != p_cof


def test_activities_page_empty_and_custom_and_generic_panels():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLabel, QWidget

    from svhp.gui.activities_page import ActivitiesPage, _GenericActivityPanel

    app = QApplication.instance() or QApplication([])

    # 1. 空列表状态
    host_empty = ActivityHost()
    empty_page = ActivitiesPage(host_empty, activities=[])
    assert empty_page.activity_ids == []
    assert empty_page.stack.currentIndex() == 0
    empty_page.shutdown()
    empty_page.close()

    # 2. 含自定义面板（带 shutdown 钩子）和通用自动任务面板
    shutdown_called: list[str] = []
    busy_calls: list[bool] = []
    started_calls: list[str] = []
    stop_calls: list[str] = []
    panel_created: list[str] = []

    class _CustomPanel(QWidget):
        def __init__(self, host: ActivityHost) -> None:
            super().__init__()
            panel_created.append("custom")
            QLabel(f"prefs={host.prefs_path('redvine').name}", self)

        def set_busy(self, busy: bool) -> None:
            busy_calls.append(bool(busy))

        def shutdown(self) -> None:
            shutdown_called.append("custom")

    def _run_auto(_ctx: BotContext) -> str:
        return "完成"

    def _fake_run(activity_id: str, name: str, fn, *, on_done=None) -> bool:
        started_calls.append(f"{activity_id}:{name}")
        if on_done is not None:
            on_done(True, "模拟成功")
        return True

    host = ActivityHost(
        run_auto_activity=_fake_run,
        request_stop=lambda: stop_calls.append("stop"),
    )
    specs = [
        ActivitySpec(id="coffee", name="咖啡工坊", subtitle="自动手冲", mode="auto", order=20, run_task=_run_auto),
        ActivitySpec(id="redvine", name="红藤秘弈", subtitle="只读副驾", mode="copilot", order=10, create_panel=_CustomPanel),
    ]
    page = ActivitiesPage(host, activities=specs)
    try:
        assert page.activity_ids == ["redvine", "coffee"]
        # 懒加载：初始未创建任何面板
        assert panel_created == []

        # eager_init=True 的玩法在构造时立即预热，但仍停留在总览页（index=0）
        eager_created: list[str] = []

        class _EagerPanel(QWidget):
            def __init__(self, host: ActivityHost) -> None:
                super().__init__()
                eager_created.append("eager")

        eager_page = ActivitiesPage(
            host,
            activities=[
                ActivitySpec(
                    id="eager_demo",
                    name="预热玩法",
                    subtitle="启动即预热",
                    mode="copilot",
                    order=5,
                    eager_init=True,
                    create_panel=_EagerPanel,
                )
            ],
        )
        try:
            assert eager_created == ["eager"]
            assert eager_page.stack.currentIndex() == 0
            assert eager_page.get_panel("eager_demo") is not None
        finally:
            eager_page.shutdown()
            eager_page.close()

        # 打开自定义面板并验证返回总览
        p1 = page.open_activity("redvine")
        assert isinstance(p1, _CustomPanel)
        assert panel_created == ["custom"]
        assert page.stack.currentIndex() == 1
        assert "纯只读副驾" in page.lbl_detail_badge.text()

        # 再次打开同一面板应复用缓存实例
        assert page.open_activity("redvine") is p1
        assert panel_created == ["custom"]

        page.show_overview()
        assert page.stack.currentIndex() == 0

        # 打开通用任务面板并触发启动/停止/busy 状态切换
        p2 = page.open_activity("coffee")
        assert isinstance(p2, _GenericActivityPanel)
        p2.btn_start.click()
        assert started_calls == ["coffee:咖啡工坊"]
        assert "已完成：模拟成功" in p2.lbl_status.text()

        page.set_auto_busy(True)
        assert not p2.btn_start.isEnabled()
        page.set_auto_busy(False)
        assert p2.btn_start.isEnabled()
        assert busy_calls == [True, False]

        p2._on_stop()
        assert stop_calls == ["stop"]

        page.shutdown()
        assert shutdown_called == ["custom"]
    finally:
        page.close()
        app.processEvents()


def test_launcher_window_auto_activity_mutex_and_shutdown(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    import svhp.gui.window as win_mod
    from svhp.gui import LauncherWindow

    infos: list[str] = []
    monkeypatch.setattr(win_mod, "show_info", lambda _p, title, text, **_kw: infos.append(f"{title}:{text}"))

    with tempfile.TemporaryDirectory() as td:
        app = QApplication.instance() or QApplication([])
        win = LauncherWindow(
            prefs_path=Path(td) / "prefs.json",
            progress_path=Path(td) / "progress.json",
            ledger_path=Path(td) / "ledger.jsonl",
        )
        shutdown_hits: list[str] = []
        orig_shutdown = win._activities_page.shutdown

        def _spy_shutdown() -> None:
            shutdown_hits.append("called")
            orig_shutdown()

        monkeypatch.setattr(win._activities_page, "shutdown", _spy_shutdown)
        try:
            # 模拟日常行程占用实机操控 -> 禁止启动自动玩法，但纯只读 copilot 不受影响
            class _AliveWorker:
                def is_alive(self) -> bool:
                    return True

            win._worker = _AliveWorker()  # type: ignore[assignment]
            assert win._activity_host.is_busy() is True
            assert win.run_auto_activity("coffee", "咖啡工坊", lambda _ctx: "ok") is False
            assert any("实机操控占用中" in msg for msg in infos)

            # 模拟独立自动玩法占用 -> 禁止同时启动日常行程
            win._active_auto_task = "咖啡工坊"
            win.start_run()
            assert any("咖啡工坊" in msg for msg in infos)
            win._worker = None
        finally:
            win.close()
            app.processEvents()
        assert shutdown_hits == ["called"]


def test_discover_activities_does_not_import_pyside6():
    import subprocess

    script = (
        "import sys; "
        "import svhp.activities.map_radar, svhp.activities.redvine, svhp.activities.coffee; "
        "from svhp.activities import discover_activities; "
        "specs = discover_activities(); "
        "assert 'PySide6' not in sys.modules, 'CLI 发现玩法时不应拉起 PySide6'; "
        "assert {'map_radar', 'redvine', 'coffee'}.issubset({s.id for s in specs}); "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "OK" in proc.stdout

