"""地图雷达独立控制器：浮窗/大地图生命周期、后台追踪线程、自动勾销与全局热键轮询。"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMessageBox, QWidget

from svhp.activities.base import ActivityHost
from svhp.activities.map_radar.prefs import (
    MapRadarPrefs,
    load_map_radar_prefs,
    save_map_radar_prefs,
)
from svhp.capture import BlackFrameError, open_window_source
from svhp.config import (
    DEFAULT_RADAR_FPS_TIER,
    RADAR_FPS_TIERS,
    RADAR_ORB_CACHE_PATH,
    RADAR_PREVIEW_DIST_PX,
    RADAR_PROGRESS_PATH,
)
from svhp.copilot.big_map import create_big_map_window
from svhp.copilot.hotkeys import (
    HOTKEY_SLOTS,
    HotkeyBinding,
    HotkeyMap,
    detect_hotkey_conflicts,
)
from svhp.copilot.map_radar import (
    AUTO_COLLECT_RADIUS_PX,
    OBTAINED_COLLECT_RADIUS_PX,
    PICKUP_TOAST_COLLECT_RADIUS_PX,
    CollectionProgress,
    ExternalMapMeta,
    IndoorFloorLocalizer,
    MinimapConfig,
    RadarLocalizer,
    RadarPose,
    SurfaceRoute,
    apply_coord_overrides,
    crop_minimap_circle,
    default_enabled_filters,
    detect_interact_prompt,
    detect_lost_package_toast,
    detect_obtained_banner,
    find_nearest_indoor_scene_by_entry,
    find_nearest_uncollected,
    format_distance_m,
    get_auto_collect_tier,
    get_interact_words_for_tier,
    inspect_external_map_pack,
    is_indoor_minimap_style,
    is_minimap_patch_visible,
    load_external_map_bundle,
    load_world_map_bgr,
    open_external_html_map,
    parse_ingame_big_map_hint,
    pick_auto_collect_candidate,
    pick_lost_package_candidate,
    pick_nearby_indoor_entry,
    pick_next_target_after_collect,
    pick_obtained_reward_candidate,
    pick_preview_marker,
)
from svhp.copilot.radar_overlay import (
    compute_dock_geometry,
    create_radar_overlay,
    decide_overlay_state,
    is_vk_pressed,
)
from svhp.window import fast_window_state, find_game_windows, get_foreground_window


class _RadarBridge(QObject):
    """后台线程 → Qt 主线程信号桥。"""

    log_line = Signal(str, int)
    radar_update = Signal(object, bool, bool, bool, tuple, tuple)
    radar_map_loaded = Signal(object, object, list, object)
    radar_ready = Signal(object, list, object, str)
    bigmap_ready = Signal(object, object, list, object, str)
    radar_auto_collect = Signal(str, str, int)
    radar_indoor_sync = Signal(object, object, bool)
    radar_toast = Signal(str, str)


class MapRadarController(QObject):
    """封装地图雷达全部运行态与持久化逻辑，与主窗口解耦。"""

    def __init__(
        self,
        host: ActivityHost,
        *,
        prefs_path: Path | None = None,
        progress_path: Path | None = None,
        parent: QWidget | None = None,
        on_state_changed: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._host = host
        self._ui_parent = parent
        self._on_state_changed = on_state_changed
        self._prefs_path = Path(prefs_path) if prefs_path is not None else host.prefs_path("map_radar")
        self._progress_path = Path(progress_path) if progress_path is not None else RADAR_PROGRESS_PATH

        prefs = load_map_radar_prefs(self._prefs_path)
        self._external_map_dir: str = prefs.external_map_dir
        self._radar_dock_xy: tuple[int, int] | None = prefs.radar_dock_xy
        self._radar_dock_offset_xy: tuple[int, int] | None = prefs.radar_dock_offset_xy
        self._radar_force_reposition: bool = True
        self._radar_opacity: float = prefs.radar_opacity
        self._radar_view_radius_px: float = prefs.radar_view_radius_px
        self._radar_fps_tier: str = prefs.radar_fps_tier
        self._radar_hotkeys: HotkeyMap = HotkeyMap.from_dict(prefs.radar_hotkeys)
        self._continuous_clear: bool = bool(prefs.continuous_clear)
        self._follow_game_window: bool = bool(prefs.follow_game_window)
        self._last_game_geom: tuple[tuple[int, int], tuple[int, int], float] | None = None
        self._hotkey_capturing: bool = False

        self._bridge = _RadarBridge(self)
        self._bridge.log_line.connect(self._log)
        self._bridge.radar_map_loaded.connect(self._on_radar_map_loaded)
        self._bridge.radar_ready.connect(self._on_radar_ready)
        self._bridge.bigmap_ready.connect(self._on_bigmap_ready)
        self._bridge.radar_update.connect(self._on_radar_update)
        self._bridge.radar_auto_collect.connect(self._on_radar_auto_collect)
        self._bridge.radar_indoor_sync.connect(self._on_radar_indoor_auto_sync)
        self._bridge.radar_toast.connect(self._on_radar_toast)

        self._radar_stop = threading.Event()
        self._radar_thread: threading.Thread | None = None
        self._radar_overlay = None
        self._radar_bigmap = None
        self._radar_pack = None
        self._radar_meta = ExternalMapMeta()
        self._radar_world_bgr = None
        self._radar_raw_markers: list = []
        self._radar_markers: list = []
        self._radar_target_id: str | None = None
        self._radar_active_route: SurfaceRoute | None = None
        self._radar_hide_indoor: bool = True
        self._radar_hide_skipped: bool = False
        self._radar_sync_filter: bool = True
        self._radar_indoor_scene = None
        self._radar_indoor_floor = None
        self._radar_indoor_unmapped: bool = False
        self._radar_manual_indoor_seq: int = 0
        self._radar_manual_indoor_until: float = 0.0
        self._radar_enabled_cats: set[str] | None = None
        self._radar_enabled_item_ids: set[str] | None = None
        self._radar_last_pose = None
        self._radar_last_render_key = None
        self._radar_overlay_hwnd: int = 0
        self._radar_last_topmost_t: float = 0.0
        self._radar_was_compact: bool = False
        self._preview_cache_key = None
        self._preview_cache_id: str | None = None
        self._bigmap_last_key = None
        self._bigmap_last_update_t = 0.0
        self._bigmap_loading = False
        self._bigmap_open_after_load = False
        self._radar_progress = CollectionProgress.load_json(self._progress_path)
        self._radar_hk_prev: dict[str, bool] = {}

        # 全局热键轮询按需启停与动态调频：
        # 未配置地图目录时彻底停止（0 唤醒）；仅待机大地图时 80ms 低频；雷达运行中 40ms 高频响应
        self._radar_hk_timer = QTimer(self)
        self._radar_hk_timer.timeout.connect(self._poll_radar_hotkeys)
        self._sync_hotkey_timer()

    def _sync_hotkey_timer(self) -> None:
        if self.is_radar_running():
            target_ms = 40
        elif self._external_map_dir or self._radar_world_bgr is not None:
            target_ms = 80
        else:
            if self._radar_hk_timer.isActive():
                self._radar_hk_timer.stop()
            self._radar_hk_prev.clear()
            return
        if self._radar_hk_timer.interval() != target_ms:
            self._radar_hk_timer.setInterval(target_ms)
        if not self._radar_hk_timer.isActive():
            self._radar_hk_timer.start()

    # ---------- 只读属性与配置读写 ----------
    @property
    def prefs_path(self) -> Path:
        return self._prefs_path

    @property
    def external_map_dir(self) -> str:
        return self._external_map_dir

    @property
    def radar_opacity(self) -> float:
        return self._radar_opacity

    @property
    def radar_view_radius_px(self) -> float:
        return self._radar_view_radius_px

    @property
    def radar_fps_tier(self) -> str:
        return self._radar_fps_tier

    @property
    def radar_hotkeys(self) -> HotkeyMap:
        return self._radar_hotkeys

    @property
    def continuous_clear(self) -> bool:
        return self._continuous_clear

    @property
    def follow_game_window(self) -> bool:
        return self._follow_game_window

    @property
    def indoor_view(self):
        return (self._radar_indoor_scene, self._radar_indoor_floor)

    @property
    def is_hotkey_timer_active(self) -> bool:
        return self._radar_hk_timer.isActive()

    def current_prefs(self) -> MapRadarPrefs:
        return MapRadarPrefs(
            external_map_dir=self._external_map_dir,
            radar_dock_xy=self._radar_dock_xy,
            radar_dock_offset_xy=self._radar_dock_offset_xy,
            radar_opacity=self._radar_opacity,
            radar_view_radius_px=self._radar_view_radius_px,
            radar_fps_tier=self._radar_fps_tier,
            radar_hotkeys=self._radar_hotkeys.to_dict(),
            continuous_clear=self._continuous_clear,
            follow_game_window=self._follow_game_window,
        )

    def _save_prefs(self) -> None:
        save_map_radar_prefs(self.current_prefs(), self._prefs_path)

    def _log(self, text: str, level: int = logging.INFO) -> None:
        self._host.log(text, level)

    def _notify_ui(self) -> None:
        if callable(self._on_state_changed):
            self._on_state_changed()

    def set_external_map_dir(self, path_str: str) -> tuple[bool, str]:
        """校验并绑定外部地图包目录；返回 (是否成功, 状态描述)。"""
        pack = inspect_external_map_pack(path_str)
        if not pack.is_valid:
            return False, "所选目录内未找到 assets/map.webp（或根目录 map.webp）。"
        self._external_map_dir = str(pack.root_dir)
        self._preview_cache_key = None
        self._sync_hotkey_timer()
        self._save_prefs()
        self._notify_ui()
        self._log(f"已绑定外部地图包目录（仅本地只读）：{pack.root_dir}")
        return True, str(pack.root_dir)

    def update_display_settings(
        self,
        *,
        opacity: float | None = None,
        view_radius_px: float | None = None,
        fps_tier: str | None = None,
        reset_dock: bool = False,
        continuous_clear: bool | None = None,
        follow_game_window: bool | None = None,
    ) -> None:
        if opacity is not None:
            self._radar_opacity = round(max(0.45, min(1.0, float(opacity))), 2)
        if view_radius_px is not None:
            self._radar_view_radius_px = max(180.0, min(640.0, float(view_radius_px)))
        if fps_tier is not None and str(fps_tier) in RADAR_FPS_TIERS:
            self._radar_fps_tier = str(fps_tier)
        if continuous_clear is not None:
            self._continuous_clear = bool(continuous_clear)
        if follow_game_window is not None:
            self._follow_game_window = bool(follow_game_window)
            self._radar_force_reposition = True
        if reset_dock:
            self._radar_dock_xy = None
            self._radar_dock_offset_xy = None
            self._radar_force_reposition = True
        if self._radar_overlay is not None:
            self._radar_overlay.set_overlay_opacity(self._radar_opacity)
            self._radar_overlay.set_view_radius_px(self._radar_view_radius_px)
            self._radar_overlay.set_continuous_clear(self._continuous_clear)
            self._radar_overlay.set_follow_game_window(self._follow_game_window)
        self._radar_last_render_key = None
        self._save_prefs()
        self._notify_ui()

    def set_hotkey_capturing(self, capturing: bool) -> None:
        self._hotkey_capturing = bool(capturing)
        if not capturing:
            self._radar_hk_prev.clear()

    def set_hotkey(self, slot: str, binding: HotkeyBinding) -> tuple[bool, str]:
        """更新指定热键槽位；拦截全局急停 F8，并检测键位冲突。"""
        if binding.is_reserved_stop_key():
            return False, "F8 为全局急停保留键，不可用于雷达快捷键。"
        self._radar_hotkeys = self._radar_hotkeys.with_slot(slot, binding)
        self._radar_hk_prev.clear()
        self._sync_hotkey_labels_everywhere()
        self._save_prefs()
        self._notify_ui()
        conflicts = detect_hotkey_conflicts(self._radar_hotkeys)
        if conflicts:
            return True, "；".join(conflicts)
        return True, ""

    def reset_all_hotkeys(self) -> None:
        self._radar_hotkeys = HotkeyMap()
        self._radar_hk_prev.clear()
        self._sync_hotkey_labels_everywhere()
        self._save_prefs()
        self._notify_ui()
        self._log("已将雷达快捷键全部恢复默认（F9 / F10 / Shift+F10 / Ctrl+F10 / F11 / F12 / Alt+PgUp / Alt+PgDn）。")

    def hotkey_display_dict(self) -> dict[str, str]:
        return {k: self._radar_hotkeys.get(k).display_text() for k, _, _ in HOTKEY_SLOTS}

    def _sync_hotkey_labels_everywhere(self) -> None:
        hk_dict = self.hotkey_display_dict()
        if self._radar_bigmap is not None:
            self._radar_bigmap.set_hotkey_hint(hk_dict["bigmap"])
        if self._radar_overlay is not None:
            self._radar_overlay.set_hotkey_labels(hk_dict)
        self._radar_last_render_key = None

    # ---------- 雷达启停与大地图 ----------
    def is_radar_running(self) -> bool:
        return self._radar_thread is not None and self._radar_thread.is_alive()

    def toggle_radar(self) -> None:
        if self.is_radar_running():
            self.stop_radar()
            return
        if not self._external_map_dir:
            QMessageBox.information(self._ui_parent, "未配置外部地图包", "请先点击「选择地图目录」选中含 assets/map.webp 的解压目录。")
            return
        pack = inspect_external_map_pack(self._external_map_dir)
        if not pack.is_valid or pack.main_map_path is None:
            QMessageBox.warning(self._ui_parent, "地图包无效", "所选目录未找到 assets/map.webp。")
            return
        self._radar_pack = pack
        self._radar_stop.clear()
        self._notify_ui()
        self._log("正在加载外部地图底图与索引（纯本地只读，零模拟输入）……")
        self._radar_thread = threading.Thread(target=self._radar_worker, args=(pack,), daemon=True)
        self._radar_thread.start()
        self._sync_hotkey_timer()
        self._notify_ui()

    def stop_radar(self) -> None:
        self._radar_stop.set()
        self._radar_thread = None
        if self._radar_overlay is not None:
            self._radar_overlay.hide()
        self._sync_hotkey_timer()
        self._notify_ui()
        self._log("已关闭原生穿透小雷达浮窗。")

    def _ensure_big_map(self):
        if self._radar_bigmap is None:
            self._radar_bigmap = create_big_map_window(
                on_set_target=self._on_radar_set_target,
                on_toggle_collected=self._on_radar_toggle_collected,
                on_hide_indoor_changed=self._on_radar_hide_indoor_changed,
                on_toggle_skip=self._on_radar_toggle_skip,
                on_save_note=self._on_radar_save_note,
                on_filter_changed=self._on_radar_filter_changed,
                on_route_changed=self._on_radar_route_changed,
                on_collect_and_next=self._on_radar_collect_and_next,
                on_batch_collect=self._on_radar_batch_collect,
                on_undo_batch_collect=self._on_radar_undo_batch_collect,
                on_import_progress=self._on_radar_import_progress,
                on_export_progress=self._on_radar_export_progress,
                on_reload_pack=self.reload_external_map_pack,
                on_indoor_view_changed=self._on_radar_indoor_view_changed,
                get_overlay_settings=self._get_radar_overlay_settings,
                on_overlay_settings_changed=self._on_radar_overlay_settings_changed,
                on_coord_override=self._on_radar_coord_override,
            )
            if self._radar_world_bgr is not None:
                self._radar_bigmap.set_data(self._radar_pack, self._radar_world_bgr, self._radar_markers, self._radar_meta)
        return self._radar_bigmap

    def _sync_radar_views(self) -> None:
        self._radar_last_render_key = None
        self._preview_cache_key = None
        self._bigmap_last_key = None
        if self._radar_overlay is not None:
            self._radar_overlay.set_target_marker(self._radar_target_id)
            self._radar_overlay.set_collected_ids(self._radar_progress.collected)
            self._radar_overlay.set_skipped_ids(self._radar_progress.skipped)
            self._radar_overlay.set_user_notes(self._radar_progress.notes)
            if self._radar_sync_filter:
                self._radar_overlay.set_filter_sync(
                    self._radar_enabled_cats,
                    self._radar_enabled_item_ids,
                    hide_skipped=self._radar_hide_skipped,
                )
            else:
                self._radar_overlay.set_filter_sync(None, None, hide_skipped=False)
        if self._radar_bigmap is not None:
            self._radar_bigmap.update_state(
                self._radar_last_pose,
                self._radar_progress.collected,
                self._radar_target_id,
                skipped=self._radar_progress.skipped,
                notes=self._radar_progress.notes,
                coord_overrides=self._radar_progress.coord_overrides,
                undo_batch_count=self._radar_progress.undoable_batch_count,
            )

    def _get_radar_overlay_settings(self) -> dict:
        return {
            "opacity": self._radar_opacity,
            "view_radius_px": self._radar_view_radius_px,
            "fps_tier": self._radar_fps_tier,
            "dock_xy": self._radar_dock_xy,
        }

    def _on_radar_overlay_settings_changed(self, cfg: dict) -> None:
        self.update_display_settings(
            opacity=cfg.get("opacity"),
            view_radius_px=cfg.get("view_radius_px"),
            fps_tier=cfg.get("fps_tier"),
            reset_dock=bool(cfg.get("reset_dock")),
        )

    def _on_radar_overlay_action(self, action: str, marker_id: str | None) -> None:
        if action == "lock" and self._radar_overlay is not None:
            self._radar_dock_xy = (int(self._radar_overlay.x()), int(self._radar_overlay.y()))
            self._radar_overlay.set_clickthrough(True)
            self._radar_last_render_key = None
            self._save_prefs()
            self._log("雷达浮窗已切换为：鼠标穿透（位置已锁定）")
        elif action == "select_target":
            self._on_radar_set_target(marker_id)
            self._sync_radar_views()
        elif action == "collect":
            target_id = marker_id
            if not target_id and self._radar_last_pose is not None:
                near = find_nearest_uncollected(
                    self._radar_last_pose,
                    self._radar_markers,
                    self._radar_progress.collected,
                    limit=1,
                    hide_indoor=self._radar_hide_indoor,
                    skipped_ids=self._radar_progress.skipped,
                )
                if near:
                    target_id = near[0][0].id
            if target_id and self._radar_progress.mark_collected(target_id):
                m = next((x for x in self._radar_markers if x.id == target_id), None)
                mname = m.name if m is not None else target_id
                self._radar_progress.save_json(self._progress_path)
                if self._radar_overlay is not None:
                    self._radar_overlay.show_collect_toast(mname)
                self._log(f"雷达快捷勾选：{mname}")
                self._advance_target_after_collect(target_id, force_advance=False, action_label="快捷勾选")
                self._sync_radar_views()
        elif action == "undo":
            undone = self._radar_progress.undo_last()
            if undone:
                self._radar_progress.save_json(self._progress_path)
                self._sync_radar_views()
                self._log(f"雷达撤销标记：{undone}")
        elif action == "skip" and marker_id:
            self._on_radar_toggle_skip(marker_id)
        elif action == "next":
            cur_id = marker_id or self._radar_target_id
            self._advance_target_after_collect(cur_id or "", force_advance=True, action_label="切换下一站")
            self._sync_radar_views()
        elif action == "bigmap":
            self.toggle_big_map()
        elif action == "open_offline_web":
            self.open_offline_map_in_browser()
        elif action == "toggle_indoor":
            self._on_radar_hide_indoor_changed(not self._radar_hide_indoor)
        elif action == "toggle_continuous":
            self.update_display_settings(continuous_clear=not self._continuous_clear)
            self._log(f"连贯清图模式已{'开启' if self._continuous_clear else '关闭'}。")
        elif action == "toggle_follow":
            self.update_display_settings(follow_game_window=not self._follow_game_window)
            self._log(f"小雷达吸附跟随游戏窗口已{'开启' if self._follow_game_window else '关闭'}。")
        elif action == "floor_up":
            self.step_indoor_floor(-1)
        elif action == "floor_down":
            self.step_indoor_floor(+1)
        elif action == "reset_dock":
            self._on_radar_overlay_settings_changed({"reset_dock": True})

    def _on_radar_view_radius_changed(self, new_r: float) -> None:
        self.update_display_settings(view_radius_px=new_r)

    def _on_radar_opacity_changed(self, new_op: float) -> None:
        self.update_display_settings(opacity=new_op)

    def _on_radar_coord_override(self, marker_id: str, xy: tuple[float, float] | None) -> None:
        if xy is None:
            self._radar_progress.clear_coord_override(marker_id)
            self._log(f"已还原点位原始坐标：{marker_id}")
        else:
            self._radar_progress.set_coord_override(marker_id, xy[0], xy[1])
            self._log(f"已微调点位本地坐标：{marker_id} -> ({int(round(xy[0]))}, {int(round(xy[1]))})")
        self._radar_progress.save_json(self._progress_path)
        self._radar_markers = apply_coord_overrides(self._radar_raw_markers, self._radar_progress.coord_overrides)
        self._radar_last_render_key = None
        self._preview_cache_key = None
        if self._radar_overlay is not None:
            self._radar_overlay.set_markers(self._radar_markers)
        if self._radar_bigmap is not None:
            self._radar_bigmap.update_state(
                self._radar_last_pose,
                self._radar_progress.collected,
                self._radar_target_id,
                skipped=self._radar_progress.skipped,
                notes=self._radar_progress.notes,
                coord_overrides=self._radar_progress.coord_overrides,
            )
            self._radar_bigmap.set_markers_only(self._radar_markers)

    def _on_radar_dock_moved(self, x: int, y: int) -> None:
        self._radar_dock_xy = (int(x), int(y))
        if self._last_game_geom is not None:
            origin, _size, dpr = self._last_game_geom
            scale = max(0.5, float(dpr))
            ox = int(round(origin[0] / scale))
            oy = int(round(origin[1] / scale))
            self._radar_dock_offset_xy = (int(x) - ox, int(y) - oy)
        self._radar_last_render_key = None
        self._save_prefs()

    def _apply_indoor_view(
        self,
        scene,
        floor,
        *,
        sync_bigmap: bool = True,
        toast: bool = False,
        manual: bool = True,
    ) -> None:
        self._radar_indoor_scene = scene
        self._radar_indoor_floor = floor
        if scene is not None and floor is not None:
            self._radar_indoor_unmapped = False
        if manual:
            self._radar_manual_indoor_seq += 1
            self._radar_manual_indoor_until = time.monotonic() + 4.0
        self._radar_last_render_key = None
        self._preview_cache_key = None
        if self._radar_overlay is not None:
            self._radar_overlay.set_indoor_view(scene, floor)
            if hasattr(self._radar_overlay, "set_indoor_unmapped"):
                self._radar_overlay.set_indoor_unmapped(self._radar_indoor_unmapped)
            if toast:
                if scene is not None and floor is not None:
                    self._radar_overlay.show_collect_toast(f"{scene.name}·{floor.label}", prefix="🏢 切层")
                else:
                    self._radar_overlay.show_collect_toast("地表大世界", prefix="🗺 返回")
        if sync_bigmap and self._radar_bigmap is not None and hasattr(self._radar_bigmap, "sync_indoor_view"):
            self._radar_bigmap.sync_indoor_view(scene, floor)

    def _on_radar_indoor_auto_sync(self, scene, floor, indoor_unmapped: bool) -> None:
        """响应后台视觉定位器自动检测到的进出下水道、自动上下切层或无底图大型室内锚定状态。"""
        prev_sid = self._radar_indoor_scene.id if self._radar_indoor_scene is not None else ""
        prev_fid = self._radar_indoor_floor.id if self._radar_indoor_floor is not None else ""
        new_sid = scene.id if scene is not None else ""
        new_fid = floor.id if floor is not None else ""
        unmapped_changed = bool(indoor_unmapped) != self._radar_indoor_unmapped
        self._radar_indoor_unmapped = bool(indoor_unmapped)

        if (prev_sid, prev_fid) != (new_sid, new_fid):
            self._apply_indoor_view(scene, floor, sync_bigmap=True, toast=True, manual=False)
            if scene is not None and floor is not None:
                self._log(f"已自动切入室内定位：{scene.name} · {floor.label}")
            else:
                self._log("已自动返回地表大世界定位。")
        elif unmapped_changed:
            self._radar_last_render_key = None
            if self._radar_overlay is not None and hasattr(self._radar_overlay, "set_indoor_unmapped"):
                self._radar_overlay.set_indoor_unmapped(self._radar_indoor_unmapped)
            if self._radar_indoor_unmapped:
                self._log("检测到大型室内平面图（当前离线地图包无该建筑楼层底图），已锚定入口位置防飞点。")

    def _on_radar_toast(self, title: str, prefix: str) -> None:
        if self._radar_overlay is not None:
            self._radar_overlay.show_collect_toast(title, duration_s=3.5, prefix=prefix)

    def _on_radar_indoor_view_changed(self, scene, floor) -> None:
        self._apply_indoor_view(scene, floor, sync_bigmap=False, toast=False, manual=True)
        if scene is not None and floor is not None:
            self._log(f"小雷达已同步室内视图：{scene.name} · {floor.label}")

    def step_indoor_floor(self, delta: int) -> tuple[bool, str]:
        """快捷键室内切层：室内模式按 delta 切层（越界返回地表），地表模式自动切入附近或目标所在室内场景。"""
        scenes = self._radar_meta.indoor_scenes
        if not scenes:
            msg = "当前地图包无室内/地下楼层数据。"
            self._log(msg)
            return False, msg

        step = -1 if int(delta) < 0 else 1
        cur_scene = self._radar_indoor_scene
        cur_floor = self._radar_indoor_floor

        if cur_scene is not None and cur_floor is not None and cur_scene.floors:
            fl_ids = [fl.id for fl in cur_scene.floors]
            cur_idx = fl_ids.index(cur_floor.id) if cur_floor.id in fl_ids else 0
            nxt_idx = cur_idx + step
            if 0 <= nxt_idx < len(cur_scene.floors):
                nxt_floor = cur_scene.floors[nxt_idx]
                self._apply_indoor_view(cur_scene, nxt_floor, sync_bigmap=True, toast=True)
                msg = f"室内切层：{cur_scene.name} · {nxt_floor.label}"
                self._log(msg)
                return True, msg
            # 切出楼层边界 -> 平滑返回地表大世界
            self._apply_indoor_view(None, None, sync_bigmap=True, toast=True)
            msg = f"已从「{cur_scene.name}」返回地表视图"
            self._log(msg)
            return True, msg

        # 当前在地表：1) 优先按玩家坐标寻找附近 220px 内有未收集点的室内入口；其次不限收集状态
        chosen_scene = None
        chosen_floor = None
        if self._radar_last_pose is not None:
            hit = pick_nearby_indoor_entry(
                self._radar_last_pose,
                scenes,
                self._radar_markers,
                self._radar_progress.collected,
                skipped_ids=self._radar_progress.skipped,
                threshold_px=220.0,
            )
            if hit is not None and hit[0].floors:
                chosen_scene = hit[0]
                chosen_floor = chosen_scene.floors[-1] if step < 0 else chosen_scene.floors[0]
            else:
                any_hit = find_nearest_indoor_scene_by_entry(self._radar_last_pose, scenes, threshold_px=220.0)
                if any_hit is not None and any_hit[0].floors:
                    chosen_scene = any_hit[0]
                    chosen_floor = chosen_scene.floors[-1] if step < 0 else chosen_scene.floors[0]

        # 2) 若附近无入口，但当前追踪目标属于某室内场景，则直达该目标所在楼层
        if chosen_scene is None and self._radar_target_id:
            tm = next((x for x in self._radar_markers if x.id == self._radar_target_id), None)
            if tm is not None and tm.indoor_scene_id:
                sc = next((s for s in scenes if s.id == tm.indoor_scene_id and s.floors), None)
                if sc is not None:
                    chosen_scene = sc
                    chosen_floor = next((f for f in sc.floors if f.id == tm.indoor_floor_id), sc.floors[0])

        if chosen_scene is None or chosen_floor is None:
            msg = "附近未检测到室内/下水道入口（靠近入口或先在 F9 锁定室内点位后按切层键即可切入）。"
            self._log(msg)
            return False, msg

        self._apply_indoor_view(chosen_scene, chosen_floor, sync_bigmap=True, toast=True)
        msg = f"已切入室内视图：{chosen_scene.name} · {chosen_floor.label}"
        self._log(msg)
        return True, msg

    def _on_radar_hide_indoor_changed(self, hide: bool) -> None:
        self._radar_hide_indoor = bool(hide)
        self._radar_last_render_key = None
        self._preview_cache_key = None
        if self._radar_overlay is not None:
            self._radar_overlay.set_hide_indoor(self._radar_hide_indoor)
        self._log(f"雷达与全城地图已切换：{'隐藏室内/地下点位' if self._radar_hide_indoor else '显示全部地表与室内点位'}")

    def _on_radar_filter_changed(
        self,
        enabled_cats: set[str],
        enabled_item_ids: set[str] | None,
        hide_skipped: bool,
        sync_to_overlay: bool,
    ) -> None:
        self._radar_enabled_cats = set(enabled_cats) if enabled_cats is not None else None
        self._radar_enabled_item_ids = set(enabled_item_ids) if enabled_item_ids is not None else None
        self._radar_hide_skipped = bool(hide_skipped)
        self._radar_sync_filter = bool(sync_to_overlay)
        self._radar_last_render_key = None
        self._preview_cache_key = None
        if self._radar_overlay is not None:
            if self._radar_sync_filter:
                self._radar_overlay.set_filter_sync(
                    self._radar_enabled_cats,
                    self._radar_enabled_item_ids,
                    hide_skipped=self._radar_hide_skipped,
                )
            else:
                self._radar_overlay.set_filter_sync(None, None, hide_skipped=False)

    def _on_radar_route_changed(self, route: SurfaceRoute | None) -> None:
        self._radar_active_route = route
        if route is not None:
            if route.route_id.startswith("auto#"):
                self._log(f"已启用自动规划路线：{route.region_name}（共 {len(route.stop_ids)} 站）")
            else:
                self._log(f"已启用推荐路线：{route.region_name} · 路线{route.index}（共 {len(route.stop_ids)} 站）")
        else:
            self._log("已关闭推荐路线引导。")

    def _on_radar_toggle_skip(self, marker_id: str) -> None:
        is_skipped = self._radar_progress.toggle_skip(marker_id)
        self._radar_progress.save_json(self._progress_path)
        if is_skipped:
            self._advance_target_after_collect(marker_id, force_advance=False, action_label="已暂跳过")
        else:
            self._log(f"雷达已恢复显示：{marker_id}")
        self._sync_radar_views()

    def _on_radar_save_note(self, marker_id: str, text: str) -> None:
        self._radar_progress.set_note(marker_id, text)
        self._radar_progress.save_json(self._progress_path)
        self._sync_radar_views()
        self._log(f"已保存本地备注：{marker_id}")

    def _on_radar_import_progress(self, path: Path, mode: str) -> tuple[int, int, int]:
        added, total = self._radar_progress.import_progress_json(path, mode=mode)
        notes_cnt = self._radar_progress.last_import_notes_count
        self._radar_progress.save_json(self._progress_path)
        self._radar_markers = apply_coord_overrides(self._radar_raw_markers, self._radar_progress.coord_overrides)
        if self._radar_overlay is not None:
            self._radar_overlay.set_markers(self._radar_markers)
        if self._radar_bigmap is not None:
            self._radar_bigmap.set_markers_only(self._radar_markers)
        self._sync_radar_views()
        note_log = f"，备注 {notes_cnt} 条" if notes_cnt > 0 else ""
        self._log(f"已导入进度（{mode}）：新增 {added} 项{note_log}，总计 {total} 项。")
        return added, total, notes_cnt

    def _on_radar_export_progress(self, path: Path, fmt: str) -> None:
        all_ids = [m.id for m in self._radar_markers]
        payload = self._radar_progress.export_compat_dict(all_ids, fmt=fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._log(f"已导出进度（{fmt}）：{path}")

    def _pick_next_indoor_target(self, marker_id: str):
        """室内连贯清图：优先同层最近未收集点，本层清完自动跳同一场景下一未收集楼层。"""
        scene = self._radar_indoor_scene
        floor = self._radar_indoor_floor
        if scene is None or floor is None:
            return None, None
        cur_m = next((m for m in self._radar_markers if m.id == marker_id), None)
        ref_xy = cur_m.indoor_xy if (cur_m is not None and cur_m.indoor_xy is not None) else (0.0, 0.0)
        same_floor = [
            m for m in self._radar_markers
            if m.indoor_scene_id == scene.id
            and m.indoor_floor_id == floor.id
            and m.id != marker_id
            and m.id not in self._radar_progress.collected
            and m.id not in self._radar_progress.skipped
        ]
        if same_floor:
            same_floor.sort(
                key=lambda m: math.hypot(
                    (m.indoor_xy[0] if m.indoor_xy else m.x) - ref_xy[0],
                    (m.indoor_xy[1] if m.indoor_xy else m.y) - ref_xy[1],
                )
            )
            return same_floor[0], floor
        for fl in scene.floors:
            if fl.id == floor.id:
                continue
            other = [
                m for m in self._radar_markers
                if m.indoor_scene_id == scene.id
                and m.indoor_floor_id == fl.id
                and m.id not in self._radar_progress.collected
                and m.id not in self._radar_progress.skipped
            ]
            if other:
                return other[0], fl
        return None, None

    def _advance_target_after_collect(
        self,
        marker_id: str,
        *,
        force_advance: bool = False,
        action_label: str = "已完成",
    ) -> None:
        if not self._continuous_clear and not force_advance:
            if marker_id and marker_id == self._radar_target_id:
                self._radar_target_id = None
            return
        in_active_route = bool(self._radar_active_route is not None and marker_id in self._radar_active_route.stop_ids)
        target_missing_or_done = (
            not self._radar_target_id
            or self._radar_target_id in self._radar_progress.collected
            or self._radar_target_id in self._radar_progress.skipped
        )
        should_advance = (
            force_advance
            or self._continuous_clear
            or (marker_id == self._radar_target_id)
            or target_missing_or_done
            or in_active_route
        )
        if not should_advance:
            return

        # 室内视图连贯清图：先扫空同层，本层清完自动切下一未收集楼层
        if self._radar_indoor_scene is not None and self._radar_indoor_floor is not None:
            nxt_in, nxt_fl = self._pick_next_indoor_target(marker_id)
            if nxt_in is not None:
                self._radar_target_id = nxt_in.id
                if nxt_fl is not None and nxt_fl.id != self._radar_indoor_floor.id:
                    self._apply_indoor_view(self._radar_indoor_scene, nxt_fl, sync_bigmap=True, toast=False)
                    self._log(f"{action_label}，本层已清空，自动切至「{nxt_fl.label}」追踪：{nxt_in.name}")
                else:
                    self._log(f"{action_label}，连贯追踪同层下一站：{nxt_in.name}")
                if self._radar_overlay is not None:
                    self._radar_overlay.show_collect_toast(f"{nxt_in.name}", prefix="➜ 下一站")
                return
            self._radar_target_id = None
            self._log(f"室内场景「{self._radar_indoor_scene.name}」当前楼层点位已全部清空！")
            return

        sync_cats = self._radar_enabled_cats if self._radar_sync_filter else None
        sync_items = self._radar_enabled_item_ids if self._radar_sync_filter else None
        nxt = pick_next_target_after_collect(
            marker_id,
            self._radar_markers,
            self._radar_progress.collected,
            skipped_ids=self._radar_progress.skipped,
            route=self._radar_active_route,
            pose=self._radar_last_pose,
            hide_indoor=self._radar_hide_indoor,
            enabled_cats=sync_cats,
            enabled_item_ids=sync_items,
        )
        if nxt is not None:
            self._radar_target_id = nxt.id
            src = "路线下一站" if self._radar_active_route is not None else "最近下一站"
            self._log(f"{action_label}，连贯追踪{src}：{nxt.name}")
            if self._radar_overlay is not None:
                self._radar_overlay.show_collect_toast(nxt.name, prefix="➜ 下一站")
        elif marker_id == self._radar_target_id:
            self._radar_target_id = None
            if self._radar_active_route is not None:
                self._log(f"推荐路线 {self._radar_active_route.region_name}·路线{self._radar_active_route.index} 已全部完成！")

    def open_offline_map_in_browser(self) -> bool:
        """找不到目标宝箱时，用系统浏览器打开本机离线地图包并自动定位当前追踪目标（零联网）。"""
        pack = self._radar_pack or (inspect_external_map_pack(self._external_map_dir) if self._external_map_dir else None)
        target_m = (
            next((m for m in self._radar_markers if m.id == self._radar_target_id), None)
            if self._radar_target_id
            else None
        )
        if target_m is None and self._radar_last_pose is not None and self._radar_markers:
            near = find_nearest_uncollected(
                self._radar_last_pose,
                self._radar_markers,
                self._radar_progress.collected,
                limit=1,
                hide_indoor=self._radar_hide_indoor,
                skipped_ids=self._radar_progress.skipped,
            )
            if near:
                target_m = near[0][0]
        wxy = (self._radar_last_pose.x, self._radar_last_pose.y) if (target_m is None and self._radar_last_pose is not None) else None
        mh = float(self._radar_world_bgr.shape[0]) if self._radar_world_bgr is not None else 4096.0
        if not open_external_html_map(pack, marker=target_m, world_xy=wxy, map_height=mh):
            QMessageBox.information(self._ui_parent, "未找到离线网页地图", "当前外部地图包目录中未找到 index.html，请先检查地图目录配置。")
            return False
        if target_m is not None:
            self._log(f"已在浏览器打开本地离线地图并定位：{target_m.name}（{target_m.id}）。")
        else:
            self._log("已在默认浏览器中打开本机离线地图包（纯本地 file://）。")
        return True

    def _open_big_map_loaded(self) -> None:
        bm = self._ensure_big_map()
        bm.update_state(
            self._radar_last_pose,
            self._radar_progress.collected,
            self._radar_target_id,
            skipped=self._radar_progress.skipped,
            notes=self._radar_progress.notes,
            coord_overrides=self._radar_progress.coord_overrides,
            undo_batch_count=self._radar_progress.undoable_batch_count,
        )
        target_marker = (
            next((m for m in self._radar_markers if m.id == self._radar_target_id and m.id not in self._radar_progress.collected), None)
            if self._radar_target_id
            else None
        )
        if target_marker is not None:
            bm.focus_marker(target_marker)
        else:
            focus_hit = pick_preview_marker(
                self._radar_last_pose,
                self._radar_markers,
                self._radar_progress.collected,
                target_id=self._radar_target_id,
                threshold_px=RADAR_PREVIEW_DIST_PX,
                hide_indoor=self._radar_hide_indoor,
                skipped_ids=self._radar_progress.skipped,
                enabled_cats=(self._radar_enabled_cats if self._radar_sync_filter else None),
                enabled_item_ids=(self._radar_enabled_item_ids if self._radar_sync_filter else None),
            )
            if focus_hit is not None:
                bm.focus_marker(focus_hit[0])
            elif self._radar_last_pose is not None:
                bm.canvas.center_on_pose()
        self._bigmap_last_key = None
        bm.set_loading(False)
        bm.set_hotkey_hint(self._radar_hotkeys.bigmap.display_text())
        bm.check_pack_updated()
        bm.present_to_front()

    def reload_external_map_pack(self) -> None:
        """热重载外部地图包（更新新版离线地图包后无需重启软件）。"""
        if self._bigmap_loading or not self._external_map_dir:
            return
        pack = inspect_external_map_pack(self._external_map_dir)
        if not pack.is_valid or pack.main_map_path is None:
            QMessageBox.warning(self._ui_parent, "地图包无效", "所选目录未找到 assets/map.webp。")
            return
        self._bigmap_loading = True
        self._bigmap_open_after_load = True
        if self._radar_bigmap is not None:
            self._radar_bigmap.set_loading(True, "正在重新加载外部地图包与点位索引…")
        self._log("正在后台热重载外部地图包与全部索引……")

        def _load() -> None:
            try:
                wb = load_world_map_bgr(pack.main_map_path)
                mk, mt = load_external_map_bundle(pack, int(wb.shape[0]))
                self._bridge.bigmap_ready.emit(pack, wb, mk, mt, "")
            except Exception as exc:  # noqa: BLE001
                self._bridge.bigmap_ready.emit(pack, None, [], ExternalMapMeta(), f"重载外部地图失败：{exc}")

        threading.Thread(target=_load, daemon=True).start()

    def _apply_loaded_map_data(self, pack, world_bgr, markers: list, meta) -> None:
        """将已解码的地图底图与点位索引同步到控制器、大地图与浮窗。"""
        self._radar_pack = pack
        self._radar_world_bgr = world_bgr
        self._radar_raw_markers = list(markers)
        self._radar_markers = apply_coord_overrides(self._radar_raw_markers, self._radar_progress.coord_overrides)
        self._radar_meta = meta if isinstance(meta, ExternalMapMeta) else ExternalMapMeta()
        self._preview_cache_key = None
        self._sync_hotkey_timer()
        if self._radar_enabled_cats is None:
            self._radar_enabled_cats, self._radar_enabled_item_ids = default_enabled_filters(self._radar_meta)
        if self._radar_bigmap is not None:
            self._radar_bigmap.set_data(pack, world_bgr, self._radar_markers, self._radar_meta)
        if self._radar_overlay is not None:
            self._radar_overlay.set_world_map(world_bgr)
            self._radar_overlay.set_markers(self._radar_markers)
            self._radar_overlay.set_external_pack(pack)
            self._radar_overlay.set_indoor_scenes(self._radar_meta.indoor_scenes)
            self._radar_overlay.set_indoor_view(self._radar_indoor_scene, self._radar_indoor_floor)
            self._radar_last_render_key = None

    def _on_radar_map_loaded(self, pack, world_bgr, markers: list, meta) -> None:
        """雷达后台刚读完底图和索引即提前共享给大地图（无需苦等 ORB 建索引）。"""
        if world_bgr is None:
            return
        self._apply_loaded_map_data(pack, world_bgr, markers, meta)
        if self._bigmap_open_after_load and self._radar_bigmap is not None and self._radar_bigmap.isVisible():
            self._bigmap_open_after_load = False
            self._open_big_map_loaded()

    def _on_bigmap_ready(self, pack, world_bgr, markers: list, meta, err: str) -> None:
        self._bigmap_loading = False
        should_open = self._bigmap_open_after_load
        self._bigmap_open_after_load = False
        if err:
            if self._radar_bigmap is not None:
                self._radar_bigmap.set_loading(False)
                self._radar_bigmap.hide()
            QMessageBox.warning(self._ui_parent, "读取失败", err)
            return
        self._apply_loaded_map_data(pack, world_bgr, markers, meta)
        if should_open:
            self._open_big_map_loaded()

    def toggle_big_map(self) -> None:
        if self._radar_bigmap is not None and self._radar_bigmap.isVisible():
            if self._radar_bigmap.is_frontmost():
                self._bigmap_open_after_load = False
                self._radar_bigmap.hide()
                return
            # 窗口虽可见但已被游戏/其他窗口遮挡或处于最小化：直接拉回最前而非误隐藏
            self._radar_bigmap.present_to_front()
            return
        if self._radar_world_bgr is None:
            if not self._external_map_dir:
                QMessageBox.information(self._ui_parent, "未配置外部地图包", "请先点击「选择地图目录」选中含 assets/map.webp 的解压目录。")
                return
            pack = inspect_external_map_pack(self._external_map_dir)
            if not pack.is_valid or pack.main_map_path is None:
                QMessageBox.warning(self._ui_parent, "地图包无效", "所选目录未找到 assets/map.webp。")
                return
            self._bigmap_open_after_load = True
            bm = self._ensure_big_map()
            bm.set_hotkey_hint(self._radar_hotkeys.bigmap.display_text())
            bm.set_loading(True, "正在加载全城地图底图与点位索引，请稍候…")
            bm.present_to_front()
            if self._bigmap_loading:
                return
            self._bigmap_loading = True
            self._log("正在后台加载全城大地图底图与索引……")

            def _load() -> None:
                try:
                    wb = load_world_map_bgr(pack.main_map_path)
                    mk, mt = load_external_map_bundle(pack, int(wb.shape[0]))
                    self._bridge.bigmap_ready.emit(pack, wb, mk, mt, "")
                except Exception as exc:  # noqa: BLE001
                    self._bridge.bigmap_ready.emit(pack, None, [], ExternalMapMeta(), f"加载外部地图失败：{exc}")

            threading.Thread(target=_load, daemon=True).start()
            return
        self._open_big_map_loaded()

    def _on_radar_set_target(self, marker_id: str | None) -> None:
        self._radar_target_id = marker_id or None
        self._radar_last_render_key = None
        if self._radar_overlay is not None:
            self._radar_overlay.set_target_marker(self._radar_target_id)
        if self._radar_target_id:
            m = next((x for x in self._radar_markers if x.id == self._radar_target_id), None)
            self._log(f"雷达已锁定追踪目标：{m.name if m else self._radar_target_id}")
        else:
            self._log("雷达已取消追踪目标。")

    def _on_radar_toggle_collected(self, marker_id: str) -> None:
        if marker_id in self._radar_progress.collected:
            self._radar_progress.unmark_collected(marker_id)
            self._log(f"雷达已取消收集标记：{marker_id}")
        else:
            self._radar_progress.mark_collected(marker_id)
            self._log(f"雷达已标记收集：{marker_id}")
            self._advance_target_after_collect(marker_id, force_advance=False, action_label="已收集")
        self._radar_progress.save_json(self._progress_path)
        self._sync_radar_views()

    def _on_radar_collect_and_next(self, marker_id: str) -> None:
        self._radar_progress.mark_collected(marker_id)
        self._log(f"雷达已标记收集并推进下一站：{marker_id}")
        self._advance_target_after_collect(marker_id, force_advance=True, action_label="已收集")
        self._radar_progress.save_json(self._progress_path)
        self._sync_radar_views()

    def _on_radar_batch_collect(self, marker_ids: Sequence[str]) -> int:
        added_ids = self._radar_progress.mark_collected_batch(marker_ids)
        if not added_ids:
            return 0
        self._radar_progress.save_json(self._progress_path)
        if self._radar_target_id and self._radar_target_id in self._radar_progress.collected:
            self._advance_target_after_collect(self._radar_target_id, force_advance=False, action_label="批量标为已收集")
        self._sync_radar_views()
        self._log(f"大地图已批量标为已收集：{len(added_ids)} 项（可整批撤销）。")
        return len(added_ids)

    def _on_radar_undo_batch_collect(self) -> int:
        reverted_ids = self._radar_progress.undo_last_batch()
        if not reverted_ids:
            return 0
        self._radar_progress.save_json(self._progress_path)
        self._sync_radar_views()
        self._log(f"已整批撤销上次批量标记：还原 {len(reverted_ids)} 项。")
        return len(reverted_ids)

    def _radar_worker(self, pack) -> None:
        source = None
        try:
            t_init0 = time.perf_counter()
            world_bgr = load_world_map_bgr(pack.main_map_path)
            wh = int(world_bgr.shape[0])
            markers, meta = load_external_map_bundle(pack, wh)
            self._bridge.radar_map_loaded.emit(pack, world_bgr, markers, meta)
            t_orb0 = time.perf_counter()
            loc = RadarLocalizer(
                world_bgr,
                MinimapConfig(scale_ratio=1.37, scale_tolerance=0.14),
                feature_type="orb",
                max_features=22000,
                min_reloc_inliers=10,
                min_track_score=0.50,
                cache_path=RADAR_ORB_CACHE_PATH,
                pack_signature=meta.pack_signature,
            )
            orb_ms = (time.perf_counter() - t_orb0) * 1000.0
            tot_ms = (time.perf_counter() - t_init0) * 1000.0
            cache_tag = "命中缓存" if loc.orb_cache_hit else "已重建缓存"
            self._bridge.log_line.emit(
                f"雷达索引就绪（ORB {cache_tag} {orb_ms:.0f}ms，总加载 {tot_ms:.0f}ms）",
                logging.INFO,
            )
            self._bridge.radar_ready.emit(world_bgr, markers, meta, "")
        except Exception as exc:  # noqa: BLE001
            self._bridge.radar_ready.emit(None, [], ExternalMapMeta(), f"加载外部地图失败：{exc}")
            return

        cur_hwnd = 0
        lazy_ocr = None
        prev_frame_img = None
        f_was_down = False
        stable_vis_streak = 0
        static_streak = 0
        fg_miss_streak = 0
        was_fg_active = False
        effective_in_hud = False
        hud_miss_streak = 0
        last_emit_sig = None
        pending_collect: tuple[str, str, int, float, tuple[str, ...]] | None = None
        last_obtained_probe_m = 0.0
        last_obtained_id = ""
        last_lp_toast_id = ""
        indoor_localizers: dict[str, IndoorFloorLocalizer] = {}
        indoor_style_streak = 0
        surface_style_streak = 0
        last_bigmap_probe_t = 0.0
        bigmap_calibrated_in_visit = False
        hud_return_streak = 0
        worker_scene = self._radar_indoor_scene
        worker_floor = self._radar_indoor_floor
        worker_unmapped = False
        seen_manual_seq = self._radar_manual_indoor_seq
        try:
            while not self._radar_stop.is_set():
                # 同步用户通过快捷键或 F9 手动切换的室内场景/楼层
                cur_manual_seq = self._radar_manual_indoor_seq
                if cur_manual_seq != seen_manual_seq:
                    seen_manual_seq = cur_manual_seq
                    worker_scene = self._radar_indoor_scene
                    worker_floor = self._radar_indoor_floor
                    worker_unmapped = False
                    if worker_scene is not None and worker_scene.id in indoor_localizers:
                        indoor_localizers[worker_scene.id].set_preferred_floor(
                            worker_floor.id if worker_floor is not None else None
                        )

                st = fast_window_state(cur_hwnd) if cur_hwnd else None
                if st is None:
                    wins = [w for w in find_game_windows(include_minimized=False)]
                    if not wins:
                        if source is not None:
                            source.close()
                            source = None
                        cur_hwnd = 0
                        prev_frame_img = None
                        pending_collect = None
                        static_streak = 0
                        sig_off = (None, False, False, False, (0, 0), (1920, 1080))
                        if last_emit_sig != sig_off:
                            last_emit_sig = sig_off
                            self._bridge.radar_update.emit(loc.last_pose, False, False, False, (0, 0), (1920, 1080))
                        time.sleep(0.45)
                        continue
                    gw = wins[0]
                    if gw.hwnd != cur_hwnd or source is None:
                        if source is not None:
                            source.close()
                        source = open_window_source(gw.hwnd, prefer="wgc")
                        cur_hwnd = gw.hwnd
                    is_fg, origin, csize = gw.is_foreground, gw.client_origin, (gw.client_width, gw.client_height)
                else:
                    is_fg, origin, csize = st

                if not is_fg:
                    # 若当前前台窗口是雷达浮窗自身（如按 F11 切交互态点击/拖动），视为仍在游戏中不隐藏
                    ov_hwnd = self._radar_overlay_hwnd
                    if ov_hwnd and get_foreground_window() == ov_hwnd:
                        is_fg = True

                if not is_fg:
                    fg_miss_streak += 1
                    # 前台状态防抖：单帧焦点瞬变（系统通知/输入法/游戏切图）绝不立刻隐藏浮窗，连续 2 帧确认才淡出
                    if was_fg_active and fg_miss_streak < 2:
                        time.sleep(0.15)
                        continue
                    was_fg_active = False
                    f_was_down = False
                    stable_vis_streak = 0
                    static_streak = 0
                    effective_in_hud = False
                    hud_miss_streak = 0
                    sig_bg = (None, False, False, False, origin, csize)
                    if last_emit_sig != sig_bg:
                        last_emit_sig = sig_bg
                        self._bridge.radar_update.emit(loc.last_pose, False, False, False, origin, csize)
                    time.sleep(0.25)
                    continue

                fg_miss_streak = 0
                was_fg_active = True

                t_start = time.perf_counter()
                now_m = time.monotonic()
                raw_in_hud = False
                pose = None
                cur_frame_img = None
                prev_pose_obj = loc.last_pose
                grab_black = False
                grab_failed = False
                bm_hit_this_frame = False
                try:
                    # 2K/4K 高分屏下跳过整帧 1080p 重采样，由 crop_minimap_circle 仅缩放左上角小地图块
                    if getattr(source, "kind", "") == "wgc":
                        frame = source.grab(normalize=False)
                    else:
                        frame = source.grab()
                    cur_frame_img = frame.image
                    patch, mask = crop_minimap_circle(cur_frame_img, loc.cfg)
                    if stable_vis_streak > 0 and (stable_vis_streak % 3) != 0:
                        raw_in_hud = True
                    else:
                        raw_in_hud = is_minimap_patch_visible(patch, relaxed=effective_in_hud)
                    if raw_in_hud:
                        hud_return_streak = min(hud_return_streak + 1, 10)
                        if hud_return_streak >= 3:
                            bigmap_calibrated_in_visit = False
                        is_indoor_patch = is_indoor_minimap_style(patch, mask)
                        if is_indoor_patch:
                            indoor_style_streak = min(indoor_style_streak + 1, 60)
                            surface_style_streak = 0
                            # 连续 2 帧为室内平面图且尚未绑定场景时：
                            # 仅在紧邻已知下水道入口（<=75px ≈ 25m）时自动切入；
                            # 严禁跨 4 个下水道做无先验盲猜（环河警局等无底图建筑直角走廊会误匹配到其他城区下水道！），
                            # 初始在室内或传送进下水道时引导玩家按一下游戏 M 大地图实现 100% 零误判精准校准。
                            if worker_scene is None and indoor_style_streak >= 2 and meta.indoor_scenes:
                                en_match = find_nearest_indoor_scene_by_entry(
                                    loc.last_pose,
                                    meta.indoor_scenes,
                                    threshold_px=75.0,
                                )
                                if en_match is not None and en_match[0].floors:
                                    worker_scene = en_match[0]
                                    worker_floor = worker_scene.floors[0]
                                    worker_unmapped = False
                                    self._bridge.radar_indoor_sync.emit(worker_scene, worker_floor, False)

                            if worker_scene is not None:
                                iloc = indoor_localizers.get(worker_scene.id)
                                if iloc is None:
                                    iloc = IndoorFloorLocalizer(pack, worker_scene, loc.cfg)
                                    indoor_localizers[worker_scene.id] = iloc
                                hint_xy = (loc.last_pose.x, loc.last_pose.y) if loc.last_pose is not None else None
                                in_res = iloc.localize(
                                    patch,
                                    mask,
                                    preferred_floor_id=(worker_floor.id if worker_floor is not None else None),
                                    hint_world_xy=hint_xy,
                                )
                                if in_res is not None:
                                    hit_fl, in_pose = in_res
                                    # 多层下水道（如中心环塔 B1~B4 底图 99% 重叠）智能楼层吸附：
                                    # 若当前命中楼层附近 140px 内无未收集点，但同场景另一楼层在 90px 内有未收集点，自动吸附至有点的楼层
                                    if (
                                        len(worker_scene.floors) > 1
                                        and now_m >= self._radar_manual_indoor_until
                                    ):
                                        cur_has_near = any(
                                            m.indoor_scene_id == worker_scene.id
                                            and m.indoor_floor_id == hit_fl.id
                                            and m.id not in self._radar_progress.collected
                                            and abs(m.x - in_pose.x) <= 140.0
                                            and abs(m.y - in_pose.y) <= 140.0
                                            and math.hypot(m.x - in_pose.x, m.y - in_pose.y) <= 140.0
                                            for m in markers
                                        )
                                        if not cur_has_near:
                                            best_alt: tuple[float, str] | None = None
                                            for m in markers:
                                                if (
                                                    m.indoor_scene_id != worker_scene.id
                                                    or not m.indoor_floor_id
                                                    or m.indoor_floor_id == hit_fl.id
                                                    or m.id in self._radar_progress.collected
                                                ):
                                                    continue
                                                dx_m, dy_m = m.x - in_pose.x, m.y - in_pose.y
                                                if abs(dx_m) > 95.0 or abs(dy_m) > 95.0:
                                                    continue
                                                dm = math.hypot(dx_m, dy_m)
                                                if dm <= 95.0 and (best_alt is None or dm < best_alt[0]):
                                                    best_alt = (dm, m.indoor_floor_id)
                                            if best_alt is not None:
                                                alt_fl = next((f for f in worker_scene.floors if f.id == best_alt[1]), None)
                                                if alt_fl is not None:
                                                    hit_fl = alt_fl
                                    pose = in_pose
                                    loc.set_external_pose(in_pose)
                                    if worker_unmapped or worker_floor is None or hit_fl.id != worker_floor.id:
                                        worker_floor = hit_fl
                                        worker_unmapped = False
                                        self._bridge.radar_indoor_sync.emit(worker_scene, worker_floor, False)
                                else:
                                    # 室内楼层暂未匹配到时仅刷新朝向，严禁回退地表盲搜飞点
                                    loc.update_heading_only(patch)
                            elif indoor_style_streak >= 2:
                                # 无楼层底图的大型建筑室内（如环河警局）：锚定入口前最后可靠坐标并仅更新朝向
                                if not worker_unmapped:
                                    worker_unmapped = True
                                    self._bridge.radar_indoor_sync.emit(None, None, True)
                                loc.update_heading_only(patch)
                            else:
                                # 室内过渡首帧仅做局部追踪，禁止金字塔盲搜防飞点
                                pose = loc.localize(patch, mask, allow_pyramid_fallback=False)
                        else:
                            indoor_style_streak = 0
                            # 当前已在室内模式时，禁止地表金字塔盲搜（防止大黄圈偶发抖动把玩家拉飞到海边暗区）
                            allow_pyr = (worker_scene is None) and (not worker_unmapped)
                            pose = loc.localize(patch, mask, allow_pyramid_fallback=allow_pyr)
                            if pose is not None:
                                surface_style_streak = min(surface_style_streak + 1, 60)
                                if worker_unmapped:
                                    worker_unmapped = False
                                    self._bridge.radar_indoor_sync.emit(None, None, False)
                                elif (
                                    worker_scene is not None
                                    and surface_style_streak >= 2
                                    and now_m >= self._radar_manual_indoor_until
                                ):
                                    if worker_scene.id in indoor_localizers:
                                        indoor_localizers[worker_scene.id].reset()
                                    worker_scene = None
                                    worker_floor = None
                                    self._bridge.radar_indoor_sync.emit(None, None, False)
                            else:
                                surface_style_streak = 0
                    else:
                        hud_return_streak = 0
                        if (
                            not bigmap_calibrated_in_visit
                            and cur_frame_img is not None
                            and (now_m - last_bigmap_probe_t) >= 0.55
                        ):
                            # 玩家在游戏内按 M 打开大地图时，静默无感校准：OCR 读城区+楼层 + ORB 秒定精确世界坐标
                            last_bigmap_probe_t = now_m
                            try:
                                if lazy_ocr is None:
                                    from svhp.vision import get_default_ocr_engine

                                    lazy_ocr = get_default_ocr_engine()
                                is_bm, bm_sc, bm_fl, bm_lbl = parse_ingame_big_map_hint(
                                    cur_frame_img,
                                    lazy_ocr,
                                    meta.indoor_scenes,
                                )
                                if is_bm:
                                    bm_hit_this_frame = True
                                    bigmap_calibrated_in_visit = True
                                    bm_xy = loc.localize_ingame_big_map(cur_frame_img)
                                    prev_th = loc.last_pose.theta_deg if loc.last_pose is not None else 0.0
                                    if bm_sc is not None and bm_fl is not None:
                                        worker_scene = bm_sc
                                        worker_floor = bm_fl
                                        worker_unmapped = False
                                        iloc = indoor_localizers.get(bm_sc.id)
                                        if iloc is None:
                                            iloc = IndoorFloorLocalizer(pack, bm_sc, loc.cfg)
                                            indoor_localizers[bm_sc.id] = iloc
                                        if bm_xy is not None:
                                            seeded = iloc.seed_world_pose(bm_fl, (bm_xy[0], bm_xy[1]), theta_deg=prev_th)
                                            if seeded is not None:
                                                loc.set_external_pose(seeded)
                                                pose = seeded
                                            self._bridge.log_line.emit(
                                                f"已通过游戏大地图校准：{bm_sc.name}·{bm_fl.label} ({int(round(bm_xy[0]))}, {int(round(bm_xy[1]))}，内点 {bm_xy[2]})",
                                                logging.INFO,
                                            )
                                            self._bridge.radar_toast.emit(f"{bm_sc.name}·{bm_fl.label}", "🎯 已校准")
                                        else:
                                            iloc.set_preferred_floor(bm_fl.id)
                                            self._bridge.log_line.emit(
                                                f"已通过游戏大地图锁定楼层：{bm_sc.name}·{bm_fl.label}",
                                                logging.INFO,
                                            )
                                            self._bridge.radar_toast.emit(f"{bm_sc.name}·{bm_fl.label}", "🎯 锁定层")
                                        self._bridge.radar_indoor_sync.emit(worker_scene, worker_floor, False)
                                    elif bm_lbl:
                                        # 环河警局等无楼层底图的大型建筑室内：彻底清空旧下水道状态并锚定真实建筑坐标
                                        if worker_scene is not None and worker_scene.id in indoor_localizers:
                                            indoor_localizers[worker_scene.id].reset()
                                        worker_scene = None
                                        worker_floor = None
                                        worker_unmapped = True
                                        if bm_xy is not None:
                                            cal_p = RadarPose(bm_xy[0], bm_xy[1], prev_th, 0.95, "bigmap_cal")
                                            loc.set_external_pose(cal_p)
                                            pose = cal_p
                                            self._bridge.log_line.emit(
                                                f"已通过游戏大地图校准室内建筑：{bm_lbl} ({int(round(bm_xy[0]))}, {int(round(bm_xy[1]))})",
                                                logging.INFO,
                                            )
                                            self._bridge.radar_toast.emit(bm_lbl, "🎯 已校准")
                                        self._bridge.radar_indoor_sync.emit(None, None, True)
                                    elif bm_xy is not None:
                                        # 地表大地图校准
                                        cal_p = RadarPose(bm_xy[0], bm_xy[1], prev_th, 0.95, "bigmap_cal")
                                        loc.set_external_pose(cal_p)
                                        pose = cal_p
                                        if worker_scene is not None or worker_unmapped:
                                            if worker_scene is not None and worker_scene.id in indoor_localizers:
                                                indoor_localizers[worker_scene.id].reset()
                                            worker_scene = None
                                            worker_floor = None
                                            worker_unmapped = False
                                            self._bridge.radar_indoor_sync.emit(None, None, False)
                                        self._bridge.log_line.emit(
                                            f"已通过游戏大地图校准地表位置：({int(round(bm_xy[0]))}, {int(round(bm_xy[1]))}，内点 {bm_xy[2]})",
                                            logging.INFO,
                                        )
                                        self._bridge.radar_toast.emit(
                                            f"({int(round(bm_xy[0]))}, {int(round(bm_xy[1]))})",
                                            "🎯 已校准",
                                        )
                            except Exception:
                                pass
                except BlackFrameError:
                    pose = None
                    grab_black = True
                except Exception:
                    pose = None
                    grab_failed = True

                # HUD 可见性迟滞去抖：
                # - 抓到黑屏切图或确认打开游戏大地图(M)时立即缩胶囊；
                # - 跑图偶发抓图异常或单帧阴影/特效遮挡金环时，需连续 4 帧未见小地图才缩胶囊，彻底消除闪烁！
                if raw_in_hud:
                    hud_miss_streak = 0
                    effective_in_hud = True
                elif grab_black or bm_hit_this_frame or bigmap_calibrated_in_visit:
                    hud_miss_streak = 4
                    effective_in_hud = False
                else:
                    hud_miss_streak += 1
                    if hud_miss_streak >= 4:
                        effective_in_hud = False

                tracking_ok = raw_in_hud and (pose is not None)
                if tracking_ok:
                    stable_vis_streak = min(stable_vis_streak + 1, 300)
                    if pose is prev_pose_obj:
                        static_streak = min(static_streak + 1, 60)
                    else:
                        static_streak = 0
                elif not grab_failed:
                    stable_vis_streak = 0
                    static_streak = 0
                shown_pose = pose if pose is not None else loc.last_pose
                in_hud = effective_in_hud

                f_down = is_vk_pressed(ord("F"))
                f_pressed = f_down and not f_was_down
                f_was_down = f_down
                now_m = time.monotonic()

                in_indoor_ctx = worker_scene is not None and worker_floor is not None
                auto_markers = (
                    [m for m in markers if m.indoor_scene_id == worker_scene.id]
                    if in_indoor_ctx
                    else markers
                )
                auto_hide_indoor = False if in_indoor_ctx else self._radar_hide_indoor

                if pending_collect is not None and now_m >= pending_collect[3] and cur_frame_img is not None:
                    mid, mname, mdist, _, words = pending_collect
                    pending_collect = None
                    try:
                        if lazy_ocr is not None and not detect_interact_prompt(cur_frame_img, lazy_ocr, words):
                            self._bridge.radar_auto_collect.emit(mid, mname, mdist)
                    except Exception:
                        pass
                elif f_pressed and in_hud and shown_pose is not None and cur_frame_img is not None:
                    cand = pick_auto_collect_candidate(
                        shown_pose,
                        auto_markers,
                        self._radar_progress.collected,
                        target_id=self._radar_target_id,
                        radius_px=AUTO_COLLECT_RADIUS_PX,
                        hide_indoor=auto_hide_indoor,
                        skipped_ids=self._radar_progress.skipped,
                        enabled_cats=(self._radar_enabled_cats if self._radar_sync_filter else None),
                        enabled_item_ids=(self._radar_enabled_item_ids if self._radar_sync_filter else None),
                    )
                    if cand is not None:
                        tier = get_auto_collect_tier(cand[0])
                        words = get_interact_words_for_tier(tier)
                        if words:
                            try:
                                if lazy_ocr is None:
                                    from svhp.vision import get_default_ocr_engine

                                    lazy_ocr = get_default_ocr_engine()
                                probe_img = prev_frame_img if prev_frame_img is not None else cur_frame_img
                                has_prompt = detect_interact_prompt(probe_img, lazy_ocr, words) or (
                                    probe_img is not cur_frame_img and detect_interact_prompt(cur_frame_img, lazy_ocr, words)
                                )
                                if has_prompt:
                                    pending_collect = (cand[0].id, cand[0].name, int(round(cand[1])), now_m + 0.75, words)
                            except Exception:
                                pass
                elif (
                    shown_pose is not None
                    and cur_frame_img is not None
                    and (now_m - last_obtained_probe_m) >= 0.55
                ):
                    sync_cats_p = self._radar_enabled_cats if self._radar_sync_filter else None
                    sync_items_p = self._radar_enabled_item_ids if self._radar_sync_filter else None
                    if in_hud:
                        lp_cand = pick_lost_package_candidate(
                            shown_pose,
                            auto_markers,
                            self._radar_progress.collected,
                            target_id=self._radar_target_id,
                            radius_px=PICKUP_TOAST_COLLECT_RADIUS_PX,
                            hide_indoor=auto_hide_indoor,
                            skipped_ids=self._radar_progress.skipped,
                            enabled_cats=sync_cats_p,
                            enabled_item_ids=sync_items_p,
                        )
                        if lp_cand is None:
                            last_lp_toast_id = ""
                        elif lp_cand[0].id != last_lp_toast_id:
                            last_obtained_probe_m = now_m
                            try:
                                if lazy_ocr is None:
                                    from svhp.vision import get_default_ocr_engine

                                    lazy_ocr = get_default_ocr_engine()
                                if detect_lost_package_toast(cur_frame_img, lazy_ocr):
                                    last_lp_toast_id = lp_cand[0].id
                                    self._bridge.radar_auto_collect.emit(
                                        lp_cand[0].id,
                                        lp_cand[0].name,
                                        int(round(lp_cand[1])),
                                    )
                                    continue
                            except Exception:
                                pass

                    # 「已获得」结算横幅：打开密码保险箱/觅闻锁箱或播开箱特写时小地图会暂时隐藏 (in_hud=False)，
                    # 因此只要不在游戏大地图界面，无论 in_hud 真假均允许检测「已获得」横幅并同时覆盖宝箱与解谜点位
                    if in_hud or not bigmap_calibrated_in_visit:
                        obt_cand = pick_obtained_reward_candidate(
                            shown_pose,
                            auto_markers,
                            self._radar_progress.collected,
                            target_id=self._radar_target_id,
                            radius_px=OBTAINED_COLLECT_RADIUS_PX,
                            hide_indoor=auto_hide_indoor,
                            skipped_ids=self._radar_progress.skipped,
                            enabled_cats=sync_cats_p,
                            enabled_item_ids=sync_items_p,
                            include_chests=True,
                        )
                        if obt_cand is None:
                            last_obtained_id = ""
                        elif obt_cand[0].id != last_obtained_id:
                            last_obtained_probe_m = now_m
                            try:
                                if lazy_ocr is None:
                                    from svhp.vision import get_default_ocr_engine

                                    lazy_ocr = get_default_ocr_engine()
                                if detect_obtained_banner(cur_frame_img, lazy_ocr):
                                    last_obtained_id = obt_cand[0].id
                                    self._bridge.radar_auto_collect.emit(
                                        obt_cand[0].id,
                                        obt_cand[0].name,
                                        int(round(obt_cand[1])),
                                    )
                            except Exception:
                                pass

                if cur_frame_img is not None:
                    prev_frame_img = cur_frame_img

                pose_sig = (
                    None
                    if shown_pose is None
                    else (int(round(shown_pose.x)), int(round(shown_pose.y)), int(round(shown_pose.theta_deg)))
                )
                cur_emit_sig = (pose_sig, tracking_ok, in_hud, True, origin, csize)
                if cur_emit_sig != last_emit_sig or static_streak <= 1:
                    last_emit_sig = cur_emit_sig
                    self._bridge.radar_update.emit(shown_pose, tracking_ok, in_hud, True, origin, csize)
                elapsed = time.perf_counter() - t_start
                track_dt = RADAR_FPS_TIERS.get(self._radar_fps_tier, ("", 0.0625))[1]
                if tracking_ok:
                    # 玩家站定不动 >8 帧时自动降频到 5 FPS，一发生移动立刻恢复设定档位
                    target_dt = max(track_dt, 0.20) if static_streak >= 8 else track_dt
                else:
                    target_dt = 0.16 if in_hud else 0.30
                wait_s = max(0.010, target_dt - elapsed)
                time.sleep(wait_s)
        finally:
            if source is not None:
                try:
                    source.close()
                except Exception:
                    pass

    def _on_radar_auto_collect(self, marker_id: str, marker_name: str, dist_px: int) -> None:
        if not self._radar_progress.mark_collected(marker_id):
            return
        self._radar_progress.save_json(self._progress_path)
        if self._radar_overlay is not None:
            self._radar_overlay.show_collect_toast(marker_name)
        self._log(f"自动标记已收集：{marker_name}（距 {format_distance_m(dist_px)}，误标可按 Ctrl+F10 撤销）")
        self._advance_target_after_collect(marker_id, force_advance=False, action_label="自动完成")
        self._sync_radar_views()

    def _on_radar_ready(self, world_bgr, markers: list, meta, err: str) -> None:
        if err:
            self._log(err, logging.ERROR)
            self.stop_radar()
            return
        self._radar_world_bgr = world_bgr
        self._radar_raw_markers = list(markers)
        self._radar_markers = apply_coord_overrides(self._radar_raw_markers, self._radar_progress.coord_overrides)
        self._radar_meta = meta if isinstance(meta, ExternalMapMeta) else ExternalMapMeta()
        if self._radar_enabled_cats is None:
            self._radar_enabled_cats, self._radar_enabled_item_ids = default_enabled_filters(self._radar_meta)
        if self._radar_overlay is None:
            self._radar_overlay = create_radar_overlay(
                on_position_changed=self._on_radar_dock_moved,
                on_action=self._on_radar_overlay_action,
                on_view_radius_changed=self._on_radar_view_radius_changed,
                on_opacity_changed=self._on_radar_opacity_changed,
            )
        self._radar_overlay.set_overlay_opacity(self._radar_opacity)
        self._radar_overlay.set_view_radius_px(self._radar_view_radius_px)
        self._radar_overlay.set_continuous_clear(self._continuous_clear)
        self._radar_overlay.set_follow_game_window(self._follow_game_window)
        self._sync_hotkey_labels_everywhere()
        self._radar_overlay.set_world_map(world_bgr)
        self._radar_overlay.set_markers(self._radar_markers)
        self._radar_overlay.set_external_pack(self._radar_pack)
        self._radar_overlay.set_indoor_scenes(self._radar_meta.indoor_scenes)
        self._radar_overlay.set_indoor_view(self._radar_indoor_scene, self._radar_indoor_floor)
        self._radar_overlay.set_preview_threshold(RADAR_PREVIEW_DIST_PX)
        self._radar_overlay.set_hide_indoor(self._radar_hide_indoor)
        self._radar_overlay.set_skipped_ids(self._radar_progress.skipped)
        self._radar_overlay.set_user_notes(self._radar_progress.notes)
        self._radar_overlay.set_target_marker(self._radar_target_id)
        if self._radar_sync_filter:
            self._radar_overlay.set_filter_sync(
                self._radar_enabled_cats,
                self._radar_enabled_item_ids,
                hide_skipped=self._radar_hide_skipped,
            )
        self._radar_overlay.set_clickthrough(True)
        try:
            self._radar_overlay_hwnd = int(self._radar_overlay.winId())
        except Exception:
            self._radar_overlay_hwnd = 0
        if self._radar_bigmap is not None:
            self._radar_bigmap.set_data(self._radar_pack, world_bgr, self._radar_markers, self._radar_meta)
        self._radar_last_render_key = None
        self._log(f"雷达浮窗已就绪（点位 {len(markers)} 条；F9大地图 / F10标 / Ctrl+F10撤 / F11穿透 / F12三态）。")

    def _on_radar_update(self, pose, tracking_ok: bool, in_hud: bool, game_fg: bool, origin: tuple, size: tuple) -> None:
        if self._radar_overlay is None or self._radar_stop.is_set():
            return
        if pose is not None:
            self._radar_last_pose = pose
        if self._radar_bigmap is not None and self._radar_bigmap.isVisible():
            lp_b = self._radar_last_pose
            bm_pose_key = None if lp_b is None else (int(round(lp_b.x / 2.0)), int(round(lp_b.y / 2.0)), int(round(lp_b.theta_deg / 3.0)))
            bm_key = (
                bm_pose_key,
                len(self._radar_progress.collected),
                len(self._radar_progress.skipped),
                len(self._radar_progress.notes),
                self._radar_target_id,
            )
            now_bm = time.monotonic()
            if bm_key != self._bigmap_last_key and (
                now_bm - self._bigmap_last_update_t >= 0.15
                or bm_key[1:] != (self._bigmap_last_key[1:] if self._bigmap_last_key else None)
            ):
                self._bigmap_last_key = bm_key
                self._bigmap_last_update_t = now_bm
                self._radar_bigmap.update_state(
                    self._radar_last_pose,
                    self._radar_progress.collected,
                    self._radar_target_id,
                    skipped=self._radar_progress.skipped,
                    notes=self._radar_progress.notes,
                    undo_batch_count=self._radar_progress.undoable_batch_count,
                )
        dec = decide_overlay_state(self._radar_overlay.mode, page=("hud" if in_hud else "other"), game_foreground=game_fg)
        if not dec.visible:
            if self._radar_overlay.isVisible():
                self._radar_overlay.hide()
            self._radar_last_render_key = ("hidden", self._radar_overlay.mode)
            return

        lp = self._radar_last_pose
        pose_key = None if lp is None else (int(round(lp.x)), int(round(lp.y)), int(round(lp.theta_deg)))
        indoor_key = self._radar_indoor_floor.id if self._radar_indoor_floor is not None else ""
        # 仅在玩家位移 >=2px 或筛选/收集状态变化时才全量扫 markers 算预览目标，避免主线程每帧空扫数千条
        pose_bucket = None if lp is None else (int(round(lp.x / 2.0)), int(round(lp.y / 2.0)))
        preview_key = (
            pose_bucket,
            dec.compact,
            len(self._radar_progress.collected),
            len(self._radar_progress.skipped),
            self._radar_target_id,
            self._radar_hide_indoor,
            self._radar_sync_filter,
            indoor_key,
            len(self._radar_markers),
        )
        if preview_key == self._preview_cache_key:
            preview_id = self._preview_cache_id
        else:
            sync_cats = self._radar_enabled_cats if self._radar_sync_filter else None
            sync_items = self._radar_enabled_item_ids if self._radar_sync_filter else None
            in_indoor_pv = self._radar_indoor_scene is not None and self._radar_indoor_floor is not None
            pv_candidates = (
                [m for m in self._radar_markers if m.indoor_scene_id == self._radar_indoor_scene.id]
                if in_indoor_pv
                else self._radar_markers
            )
            preview_hit = None if dec.compact else pick_preview_marker(
                lp,
                pv_candidates,
                self._radar_progress.collected,
                target_id=self._radar_target_id,
                threshold_px=RADAR_PREVIEW_DIST_PX,
                hide_indoor=(False if in_indoor_pv else self._radar_hide_indoor),
                skipped_ids=self._radar_progress.skipped,
                enabled_cats=sync_cats,
                enabled_item_ids=sync_items,
                include_explore=self._radar_sync_filter,
            )
            preview_id = preview_hit[0].id if preview_hit is not None else None
            # 预览展开迟滞（进 <=70px 展开，退 >84px 才收起），消除临界距离跑动时浮窗高度 346↔542 来回抽动
            if (
                preview_id is None
                and not dec.compact
                and lp is not None
                and self._preview_cache_id
                and not self._preview_cache_id.startswith("entry:")
                and self._preview_cache_id not in self._radar_progress.collected
                and self._preview_cache_id not in self._radar_progress.skipped
            ):
                prev_m = next((m for m in pv_candidates if m.id == self._preview_cache_id), None)
                if prev_m is not None and prev_m.image_rel:
                    if math.hypot(prev_m.x - lp.x, prev_m.y - lp.y) <= (RADAR_PREVIEW_DIST_PX + 14.0):
                        preview_id = prev_m.id
            if preview_id is None and not dec.compact and self._radar_indoor_floor is None and self._radar_meta.indoor_scenes:
                en_hit = pick_nearby_indoor_entry(
                    lp,
                    self._radar_meta.indoor_scenes,
                    self._radar_markers,
                    self._radar_progress.collected,
                    skipped_ids=self._radar_progress.skipped,
                    threshold_px=max(75.0, RADAR_PREVIEW_DIST_PX),
                )
                if en_hit is not None and en_hit[1].image_rel:
                    preview_id = f"entry:{en_hit[1].id}"
            self._preview_cache_key = preview_key
            self._preview_cache_id = preview_id
        rkey = (
            pose_key,
            tracking_ok,
            dec.compact,
            self._radar_overlay.mode,
            origin,
            size,
            len(self._radar_progress.collected),
            len(self._radar_progress.skipped),
            self._radar_target_id,
            preview_id,
            self._radar_hide_indoor,
            self._radar_sync_filter,
            indoor_key,
            self._radar_indoor_unmapped,
            self._radar_overlay.clickthrough,
            int(round(self._radar_view_radius_px)),
        )
        now_top = time.monotonic()
        if self._radar_last_render_key == rkey and self._radar_overlay.isVisible():
            if game_fg and (now_top - self._radar_last_topmost_t) >= 2.0:
                self._radar_last_topmost_t = now_top
                if hasattr(self._radar_overlay, "ensure_topmost"):
                    self._radar_overlay.ensure_topmost()
            return
        self._radar_last_render_key = rkey

        if not self._radar_overlay.is_dragging:
            screen = self._radar_overlay.screen() or QGuiApplication.primaryScreen()
            dpr = float(screen.devicePixelRatio()) if screen is not None else 1.0
            prev_game_geom = self._last_game_geom
            cur_game_geom = (tuple(origin), tuple(size), round(dpr, 3))
            game_window_changed = prev_game_geom != cur_game_geom
            self._last_game_geom = cur_game_geom
            srect = None
            if screen is not None:
                ag = screen.availableGeometry()
                srect = (ag.x(), ag.y(), ag.width(), ag.height())
            x, y, w, h = compute_dock_geometry(
                origin,
                size,
                compact=dec.compact,
                dpr=dpr,
                screen_rect=srect,
                custom_origin_xy=self._radar_dock_xy,
                follow_game_window=self._follow_game_window,
                relative_offset_xy=self._radar_dock_offset_xy,
            )
            if not dec.compact:
                if not self._radar_overlay.clickthrough:
                    h += 32
                if preview_id is not None:
                    h += 196
                if srect is not None:
                    max_h = srect[1] + srect[3] - 6
                    if y + h > max_h:
                        y = max(srect[1] + 4, max_h - h)
                        h = min(h, max_h - y)
            should_reposition = (
                self._radar_force_reposition
                or not self._radar_overlay.isVisible()
                or (self._follow_game_window and game_window_changed)
            )
            if should_reposition:
                self._radar_force_reposition = False
                if (self._radar_overlay.x(), self._radar_overlay.y(), self._radar_overlay.width(), self._radar_overlay.height()) != (x, y, w, h):
                    self._radar_overlay.setGeometry(x, y, w, h)
            else:
                cur_x, cur_y = int(self._radar_overlay.x()), int(self._radar_overlay.y())
                if (self._radar_overlay.width(), self._radar_overlay.height()) != (w, h):
                    self._radar_overlay.resize(w, h)
                if srect is not None:
                    max_y = srect[1] + srect[3] - h - 6
                    if cur_y > max_y:
                        self._radar_overlay.move(cur_x, max(srect[1] + 4, max_y))
        self._radar_overlay.set_compact(dec.compact)
        self._radar_overlay.update_state(
            self._radar_last_pose,
            None,
            self._radar_progress.collected,
            tracking_ok=tracking_ok,
            skipped_ids=self._radar_progress.skipped,
            user_notes=self._radar_progress.notes,
        )
        was_visible = self._radar_overlay.isVisible()
        if not was_visible:
            self._radar_overlay.show()
            self._radar_overlay.set_clickthrough(self._radar_overlay.clickthrough)
            try:
                self._radar_overlay_hwnd = int(self._radar_overlay.winId())
            except Exception:
                pass
            self._radar_last_topmost_t = now_top
        elif (self._radar_was_compact and not dec.compact) or (game_fg and (now_top - self._radar_last_topmost_t) >= 2.0):
            if hasattr(self._radar_overlay, "ensure_topmost"):
                self._radar_overlay.ensure_topmost()
            self._radar_last_topmost_t = now_top
        self._radar_was_compact = bool(dec.compact)

    def _pick_quick_hotkey_target(self):
        """穿透态 mark/skip 快捷键选点：优先 ≤90px 内追踪目标，否则在全筛选可见点位中平层优先取最近。"""
        if self._radar_last_pose is None:
            return None
        pose = self._radar_last_pose
        sync_cats = self._radar_enabled_cats if self._radar_sync_filter else None
        sync_items = self._radar_enabled_item_ids if self._radar_sync_filter else None
        in_indoor = self._radar_indoor_scene is not None and self._radar_indoor_floor is not None
        if (
            self._radar_target_id
            and self._radar_target_id not in self._radar_progress.collected
            and self._radar_target_id not in self._radar_progress.skipped
        ):
            t = next((x for x in self._radar_markers if x.id == self._radar_target_id), None)
            if t is not None and (
                not in_indoor
                or t.indoor_scene_id == self._radar_indoor_scene.id
            ):
                td = math.hypot(t.x - pose.x, t.y - pose.y)
                if td <= 90.0:
                    return (t, td)
        candidates = (
            [m for m in self._radar_markers if m.indoor_scene_id == self._radar_indoor_scene.id]
            if in_indoor
            else self._radar_markers
        )
        near = find_nearest_uncollected(
            pose,
            candidates,
            self._radar_progress.collected,
            limit=8,
            categories=sync_cats,
            hide_indoor=(False if in_indoor else self._radar_hide_indoor),
            skipped_ids=self._radar_progress.skipped,
            enabled_item_ids=sync_items,
        )
        if not near:
            return None

        def _score(item) -> float:
            m, d, _b = item
            pen = 32.0 if m.elevation_tag in ("高处/屋顶 ↑", "低处/下方 ↓") else (16.0 if m.elevation_tag == "高处/楼上 ↑" else 0.0)
            chest_bonus = -10.0 if m.category == "chest" else 0.0
            return d + pen + chest_bonus

        best_m, best_d, _ = min(near, key=_score)
        return (best_m, best_d)

    def _poll_radar_hotkeys(self) -> None:
        if self._hotkey_capturing:
            return
        hk = self._radar_hotkeys
        bm_down = hk.bigmap.is_pressed(is_vk_pressed)
        bm_was = self._radar_hk_prev.get("bigmap", False)
        self._radar_hk_prev["bigmap"] = bm_down
        if bm_down and not bm_was and (self._radar_world_bgr is not None or self._external_map_dir):
            self.toggle_big_map()

        if not self.is_radar_running() or self._radar_overlay is None:
            return
        for slot in ("undo", "skip", "mark", "clickthrough", "overlay_mode", "floor_up", "floor_down"):
            down = hk.get(slot).is_pressed(is_vk_pressed)
            was = self._radar_hk_prev.get(slot, False)
            self._radar_hk_prev[slot] = down
            if not (down and not was):
                continue
            if slot == "undo":
                undone = self._radar_progress.undo_last()
                if undone:
                    self._radar_progress.save_json(self._progress_path)
                    self._sync_radar_views()
                    self._log(f"雷达撤销标记：{undone}")
            elif slot == "skip":
                hit = self._pick_quick_hotkey_target()
                if hit is not None:
                    m, dist = hit
                    self._on_radar_toggle_skip(m.id)
                    if self._radar_overlay is not None:
                        self._radar_overlay.show_collect_toast(m.name, prefix="⏸ 已跳过")
                    self._log(f"雷达快捷键已跳过：{m.name}（距 {format_distance_m(dist)}，可在 F9 恢复）")
            elif slot == "mark":
                hit = self._pick_quick_hotkey_target()
                if hit is not None:
                    m, dist = hit
                    if self._radar_progress.mark_collected(m.id):
                        self._radar_progress.save_json(self._progress_path)
                        if self._radar_overlay is not None:
                            self._radar_overlay.show_collect_toast(m.name)
                        self._log(f"雷达已勾选：{m.name}（距 {format_distance_m(dist)}）")
                        self._advance_target_after_collect(m.id, force_advance=False, action_label="已勾选")
                        self._sync_radar_views()
            elif slot == "clickthrough":
                nxt = not self._radar_overlay.clickthrough
                if nxt:
                    self._on_radar_dock_moved(int(self._radar_overlay.x()), int(self._radar_overlay.y()))
                self._radar_overlay.set_clickthrough(nxt)
                self._radar_last_render_key = None
                self._log(f"雷达浮窗已切换为：{'鼠标穿透（位置已锁定）' if nxt else '可交互（点选/滚轮缩放/快捷条/拖动）'}")
            elif slot == "overlay_mode":
                mode = self._radar_overlay.cycle_mode()
                self._radar_last_render_key = None
                self._log(f"雷达浮窗三态：{mode}")
            elif slot == "floor_up":
                self.step_indoor_floor(-1)
            elif slot == "floor_down":
                self.step_indoor_floor(+1)

    def shutdown(self) -> None:
        """安全停止后台追踪线程、热键定时器并关闭浮窗与大地图窗口。"""
        self._radar_stop.set()
        thread = self._radar_thread
        if thread is not None:
            if thread.is_alive():
                thread.join(timeout=1.5)
            self._radar_thread = None
        self._radar_hk_timer.stop()
        if self._radar_overlay is not None:
            self._radar_overlay.close()
            self._radar_overlay = None
        if self._radar_bigmap is not None:
            self._radar_bigmap.close()
            self._radar_bigmap = None
