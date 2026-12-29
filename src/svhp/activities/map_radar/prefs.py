"""地图雷达玩法专属配置：读写 data/activities/map_radar.json 与旧版无损自动迁移。"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from svhp.config import DEFAULT_RADAR_FPS_TIER, LAUNCHER_PREFS_PATH, RADAR_FPS_TIERS
from svhp.copilot.hotkeys import HOTKEY_DEFAULTS, HotkeyMap

log = logging.getLogger("svhp")

_LEGACY_RADAR_KEYS = (
    "external_map_dir",
    "radar_dock_xy",
    "radar_opacity",
    "radar_view_radius_px",
    "radar_fps_tier",
    "radar_hotkeys",
)


@dataclass(frozen=True)
class MapRadarPrefs:
    """地图雷达专属持久化配置（物理隔离存储于 data/activities/map_radar.json）。"""

    external_map_dir: str = ""
    radar_dock_xy: tuple[int, int] | None = None
    radar_dock_offset_xy: tuple[int, int] | None = None
    radar_opacity: float = 0.88
    radar_view_radius_px: float = 340.0
    radar_fps_tier: str = DEFAULT_RADAR_FPS_TIER
    radar_hotkeys: dict[str, str] = field(default_factory=lambda: dict(HOTKEY_DEFAULTS))
    continuous_clear: bool = True
    follow_game_window: bool = True


def _parse_int_pair(raw: object) -> tuple[int, int] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        try:
            return (int(raw[0]), int(raw[1]))
        except (TypeError, ValueError):
            return None
    return None


def _parse_prefs_dict(raw: dict[str, Any]) -> MapRadarPrefs:
    external_map_dir = str(raw.get("external_map_dir") or "").strip()
    radar_dock_xy = _parse_int_pair(raw.get("radar_dock_xy"))
    radar_dock_offset_xy = _parse_int_pair(raw.get("radar_dock_offset_xy"))
    try:
        radar_opacity = max(0.45, min(1.0, float(raw.get("radar_opacity", 0.88))))
    except (TypeError, ValueError):
        radar_opacity = 0.88
    try:
        radar_view_radius_px = max(180.0, min(640.0, float(raw.get("radar_view_radius_px", 340.0))))
    except (TypeError, ValueError):
        radar_view_radius_px = 340.0
    fps_raw = str(raw.get("radar_fps_tier") or DEFAULT_RADAR_FPS_TIER).strip()
    radar_fps_tier = fps_raw if fps_raw in RADAR_FPS_TIERS else DEFAULT_RADAR_FPS_TIER
    radar_hotkeys = HotkeyMap.from_dict(raw.get("radar_hotkeys")).to_dict()
    continuous_clear = bool(raw.get("continuous_clear", True))
    follow_game_window = bool(raw.get("follow_game_window", True))
    return MapRadarPrefs(
        external_map_dir=external_map_dir,
        radar_dock_xy=radar_dock_xy,
        radar_dock_offset_xy=radar_dock_offset_xy,
        radar_opacity=radar_opacity,
        radar_view_radius_px=radar_view_radius_px,
        radar_fps_tier=radar_fps_tier,
        radar_hotkeys=radar_hotkeys,
        continuous_clear=continuous_clear,
        follow_game_window=follow_game_window,
    )


def _infer_legacy_prefs_path(prefs_path: Path, legacy_prefs_path: Path | None) -> Path:
    """推断对应的旧版 launcher_prefs.json 路径（测试使用临时 data_dir 时自动同目录隔离）。"""
    if legacy_prefs_path is not None:
        return Path(legacy_prefs_path)
    # 约定结构：<data_dir>/activities/map_radar.json -> <data_dir>/launcher_prefs.json
    if prefs_path.parent.name == "activities":
        return prefs_path.parent.parent / "launcher_prefs.json"
    return LAUNCHER_PREFS_PATH


def save_map_radar_prefs(prefs: MapRadarPrefs, path: Path) -> None:
    """持久化地图雷达专属配置。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "external_map_dir": str(prefs.external_map_dir or "").strip(),
            "radar_dock_xy": (list(prefs.radar_dock_xy) if prefs.radar_dock_xy is not None else None),
            "radar_dock_offset_xy": (list(prefs.radar_dock_offset_xy) if prefs.radar_dock_offset_xy is not None else None),
            "radar_opacity": round(max(0.45, min(1.0, float(prefs.radar_opacity))), 2),
            "radar_view_radius_px": round(max(180.0, min(640.0, float(prefs.radar_view_radius_px))), 1),
            "radar_fps_tier": (prefs.radar_fps_tier if prefs.radar_fps_tier in RADAR_FPS_TIERS else DEFAULT_RADAR_FPS_TIER),
            "radar_hotkeys": HotkeyMap.from_dict(prefs.radar_hotkeys).to_dict(),
            "continuous_clear": bool(prefs.continuous_clear),
            "follow_game_window": bool(prefs.follow_game_window),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        log.warning("保存地图雷达配置失败（已忽略）：%s", exc)


def load_map_radar_prefs(
    path: Path,
    *,
    legacy_prefs_path: Path | None = None,
) -> MapRadarPrefs:
    """读取地图雷达专属配置；若专属文件尚不存在，则从旧版 launcher_prefs.json 一次性无损迁移并落盘。"""
    path = Path(path)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return _parse_prefs_dict(raw)
        except Exception as exc:  # noqa: BLE001
            log.warning("读取地图雷达配置失败，回退默认值：%s", exc)
        return MapRadarPrefs()

    legacy_path = _infer_legacy_prefs_path(path, legacy_prefs_path)
    if legacy_path.exists():
        try:
            raw_legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
            if isinstance(raw_legacy, dict) and any(k in raw_legacy for k in _LEGACY_RADAR_KEYS):
                migrated = _parse_prefs_dict(raw_legacy)
                save_map_radar_prefs(migrated, path)
                log.info("已从旧版 %s 无损迁移地图雷达配置至 %s", legacy_path.name, path)
                return migrated
        except Exception as exc:  # noqa: BLE001
            log.warning("迁移旧版地图雷达配置失败，回退默认值：%s", exc)
    return MapRadarPrefs()
