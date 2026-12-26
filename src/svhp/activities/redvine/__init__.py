"""「红藤秘弈」独立玩法自动注册入口（零冲突挂载至城中玩法与任务引擎）。"""

from __future__ import annotations

from svhp.activities import ActivitySpec, register_activity
from svhp.activities.redvine.runner import RedvineConfig, run_redvine, run_redvine_task


def _create_panel(host):
    from svhp.activities.redvine.panel import create_redvine_panel

    return create_redvine_panel(host)


register_activity(
    ActivitySpec(
        id="redvine",
        name="红藤秘弈",
        subtitle="纯只读实时算牌记牌参谋 + 一键全自动竞秘连刷",
        mode="hybrid",
        order=20,
        run_task=run_redvine_task,
        create_panel=_create_panel,
    )
)


def __getattr__(name: str):
    if name in ("RedvinePanel", "create_redvine_panel"):
        from svhp.activities.redvine import panel as _panel

        return getattr(_panel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["RedvineConfig", "create_redvine_panel", "run_redvine", "run_redvine_task"]
