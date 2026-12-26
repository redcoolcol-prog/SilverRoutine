"""地图雷达探索独立玩法子包：自动挂载到「城中玩法」并启用热键预热。"""

from __future__ import annotations

from svhp.activities import ActivitySpec, register_activity
from svhp.activities.map_radar.prefs import (
    MapRadarPrefs,
    load_map_radar_prefs,
    save_map_radar_prefs,
)


def _create_panel(host):
    from svhp.activities.map_radar.panel import create_radar_panel

    return create_radar_panel(host)


SPEC = register_activity(
    ActivitySpec(
        id="map_radar",
        name="地图雷达探索",
        subtitle="纯视觉实时定位浮窗、F9 全城交互地图与自动勾销",
        mode="copilot",
        order=10,
        eager_init=True,
        create_panel=_create_panel,
    )
)


def __getattr__(name: str):
    if name in ("MapRadarPanel", "create_radar_panel"):
        from svhp.activities.map_radar import panel as _panel

        return getattr(_panel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "MapRadarPanel",
    "MapRadarPrefs",
    "SPEC",
    "create_radar_panel",
    "load_map_radar_prefs",
    "save_map_radar_prefs",
]
