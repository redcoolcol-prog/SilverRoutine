"""原生交互式大地图弹窗（PySide6-Essentials 纯本地渲染，零 WebEngine / 零网页）。

功能：
- 按 F9 或点击 GUI「全城地图」按钮唤出/收起；
- 左侧可折叠筛选与导航栏：实时搜索、地表/室内楼层懒加载切换、区域与推荐路线选择、
  分类/子类进度树、最近未收集、暂跳过与小雷达筛选同步开关、进度导入导出；
- 中间地图画布：外部 icons/ 小图标缓存渲染（缺失无缝回退几何图形）、视口裁剪、
  范围框（range_box）、路线未收集站虚线与站号徽章、已收集降噪与暂跳过虚框；
- 右侧寻宝情报卡：机制徽章、高程标签、高清实景截图（无损灯箱放大）、一句话提示、
  目标与掉落奖励、个人本地备注、追踪/已收集/收集并跳下一站/暂跳过闭环操作。
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path

from svhp.copilot.map_radar import (
    ExternalMapMeta,
    ExternalMapPack,
    IndoorEntry,
    IndoorFloor,
    IndoorScene,
    MapMarker,
    RadarPose,
    RegionPolygon,
    SurfaceRoute,
    compute_collection_stats,
    compute_pack_signature,
    compute_route_distance_px,
    default_enabled_filters,
    find_nearest_uncollected,
    format_distance_m,
    get_marker_guide_hint,
    load_indoor_floor_rgb,
    open_external_html_map,
    plan_optimal_route,
    resolve_marker_image_path,
    resolve_pack_asset_path,
)
from svhp.copilot.puzzle_guides import (
    create_guide_dialog,
    get_puzzle_guide,
    get_puzzle_guide_by_item_id,
)

CATEGORY_LABELS: tuple[tuple[str, str], ...] = (
    ("chest", "宝箱"),
    ("explore", "探索"),
    ("collect", "收藏"),
    ("errand", "差事"),
    ("anecdote", "轶闻"),
    ("gather", "采集"),
)

ICON_SCALE_PRESETS: tuple[tuple[str, float], ...] = (
    ("图标：紧凑", 0.82),
    ("图标：标准", 1.0),
    ("图标：大号", 1.25),
    ("图标：超大", 1.5),
)


def compute_marker_badge_metrics(
    category: str,
    *,
    is_focus: bool = False,
    icon_scale: float = 1.0,
    map_scale: float = 0.55,
) -> tuple[int, int]:
    """计算交互大地图点位的 (徽章外径px, 内部图标px)，确保在高亮底图与高分屏上清晰醒目。"""
    base_badge = 36.0 if is_focus else (30.0 if category == "chest" else (24.0 if category == "gather" else 27.0))
    zoom_boost = 1.0 + max(0.0, min(0.18, (float(map_scale) - 0.65) * 0.16))
    scale = max(0.65, min(1.8, float(icon_scale))) * zoom_boost
    badge_px = max(18, int(round(base_badge * scale)))
    icon_px = max(12, int(round(badge_px * 0.66)))
    return badge_px, icon_px


def _format_rewards_text(marker: MapMarker) -> str:
    parts: list[str] = []
    if marker.rewards:
        parts.append(" · ".join(f"{name} ×{cnt}" for name, cnt in marker.rewards))
    if marker.reward_note:
        parts.append(marker.reward_note)
    return " / ".join(parts)


def _format_import_result_message(mode: str, added: int, total: int, notes_count: int = 0) -> str:
    mode_label = "合并" if mode == "merge" else "覆盖"
    note_part = (
        f"，{'导入' if mode == 'replace' else '合并'}备注 {notes_count} 条"
        if notes_count > 0
        else ""
    )
    return f"导入成功（{mode_label}）：新增已收集 {added} 项{note_part}，当前总计已收集 {total} 项。"


def create_big_map_window(
    *,
    on_set_target: Callable[[str | None], None] | None = None,
    on_toggle_collected: Callable[[str], None] | None = None,
    on_hide_indoor_changed: Callable[[bool], None] | None = None,
    on_toggle_skip: Callable[[str], None] | None = None,
    on_save_note: Callable[[str, str], None] | None = None,
    on_filter_changed: Callable[[set[str], set[str] | None, bool, bool], None] | None = None,
    on_route_changed: Callable[[SurfaceRoute | None], None] | None = None,
    on_collect_and_next: Callable[[str], None] | None = None,
    on_batch_collect: Callable[[Sequence[str]], int] | None = None,
    on_undo_batch_collect: Callable[[], int] | None = None,
    on_import_progress: Callable[[Path, str], tuple[int, int] | tuple[int, int, int]] | None = None,
    on_export_progress: Callable[[Path, str], None] | None = None,
    on_reload_pack: Callable[[], None] | None = None,
    on_indoor_view_changed: Callable[[IndoorScene | None, IndoorFloor | None], None] | None = None,
    get_overlay_settings: Callable[[], dict] | None = None,
    on_overlay_settings_changed: Callable[[dict], None] | None = None,
    on_coord_override: Callable[[str, tuple[float, float] | None], None] | None = None,
):
    """懒加载创建原生 PySide6-Essentials 交互式大地图窗口。"""
    import cv2
    import numpy as np
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSlider,
        QTableWidget,
        QTableWidgetItem,
        QTreeWidget,
        QTreeWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    class _ClickablePreviewLabel(QLabel):
        def __init__(self, on_click: Callable[[], None]) -> None:
            super().__init__()
            self._on_click = on_click
            self.setCursor(Qt.CursorShape.PointingHandCursor)

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                self._on_click()
            super().mousePressEvent(event)

    class _UserNoteEdit(QPlainTextEdit):
        def __init__(self, on_blur: Callable[[], None]) -> None:
            super().__init__()
            self._on_blur = on_blur

        def focusOutEvent(self, event) -> None:  # noqa: N802
            self._on_blur()
            super().focusOutEvent(event)

    _COLORS = {
        "chest": QColor(255, 208, 72),
        "collect": QColor(76, 232, 168),
        "explore": QColor(86, 194, 255),
        "errand": QColor(255, 142, 82),
        "anecdote": QColor(200, 130, 255),
        "gather": QColor(139, 232, 94),
    }
    _SUB_COLORS = {
        "chest_white": QColor(242, 232, 196),
        "Chest_Medium": QColor(90, 198, 255),
        "chest_gold": QColor(255, 208, 72),
        "chest_safe": QColor(255, 152, 64),
        "MailBox": QColor(255, 128, 172),
        "chest_sky": QColor(124, 224, 255),
    }

    def _load_image_as_qimage(path: Path, *, keep_alpha: bool = False) -> QImage | None:
        try:
            from PIL import Image

            with Image.open(path) as im:
                if keep_alpha:
                    rgba = im.convert("RGBA")
                    arr = np.ascontiguousarray(np.array(rgba))
                    hh, ww = arr.shape[:2]
                    return QImage(arr.data, ww, hh, ww * 4, QImage.Format.Format_RGBA8888).copy()
                rgb = im.convert("RGB")
                arr = np.ascontiguousarray(np.array(rgb))
            hh, ww = arr.shape[:2]
            return QImage(arr.data, ww, hh, ww * 3, QImage.Format.Format_RGB888).copy()
        except Exception:
            return None

    class _IconCache:
        """按 (icon_rel, px) 缓存小尺寸 QPixmap（SVG 优先 QtSvg，缺失时自动回退 QIcon 插件与几何图形）。"""

        def __init__(self) -> None:
            self._pack: ExternalMapPack | None = None
            self._cache: dict[tuple[str, int], QPixmap | None] = {}
            self._svg_renderer_cls = None  # None=未探测, False=不可用, class=可用

        def set_pack(self, pack: ExternalMapPack | None) -> None:
            if pack != self._pack:
                self._pack = pack
                self._cache.clear()

        def _get_svg_renderer_cls(self):
            if self._svg_renderer_cls is None:
                try:
                    from PySide6.QtSvg import QSvgRenderer

                    self._svg_renderer_cls = QSvgRenderer
                except Exception:
                    self._svg_renderer_cls = False
            return self._svg_renderer_cls if self._svg_renderer_cls is not False else None

        def get(self, icon_rel: str, size: int = 20) -> QPixmap | None:
            if self._pack is None or not icon_rel:
                return None
            key = (icon_rel, size)
            if key in self._cache:
                return self._cache[key]
            pm: QPixmap | None = None
            path = resolve_pack_asset_path(self._pack, icon_rel)
            if path is not None:
                try:
                    if path.suffix.lower() == ".svg":
                        renderer_cls = self._get_svg_renderer_cls()
                        if renderer_cls is not None:
                            renderer = renderer_cls(str(path))
                            if renderer.isValid():
                                canvas = QPixmap(size, size)
                                canvas.fill(Qt.GlobalColor.transparent)
                                painter = QPainter(canvas)
                                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                                renderer.render(painter, QRectF(0, 0, size, size))
                                painter.end()
                                pm = canvas
                        else:
                            icon_pm = QIcon(str(path)).pixmap(size, size)
                            if not icon_pm.isNull():
                                pm = icon_pm
                    else:
                        raw = QPixmap(str(path))
                        if raw.isNull():
                            qi = _load_image_as_qimage(path, keep_alpha=True)
                            if qi is not None and not qi.isNull():
                                raw = QPixmap.fromImage(qi)
                        if not raw.isNull():
                            pm = raw.scaled(
                                size,
                                size,
                                Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation,
                            )
                except Exception:
                    pm = None
            self._cache[key] = pm
            return pm

    class _MapCanvas(QWidget):
        def __init__(
            self,
            on_pick: Callable[[MapMarker], None],
            icon_cache: _IconCache,
            on_pick_entry: Callable[[IndoorScene, IndoorEntry], None] | None = None,
        ) -> None:
            super().__init__()
            self._on_pick = on_pick
            self._on_pick_entry = on_pick_entry
            self._icon_cache = icon_cache
            self._qimg: QImage | None = None
            self._world_qimg: QImage | None = None
            self._world_qimg_lo: QImage | None = None
            self._world_w = 6144.0
            self._world_h = 4096.0
            self._active_w = 6144.0
            self._active_h = 4096.0
            self._surface_view = (3072.0, 2048.0, 0.35)
            self._indoor_scene: IndoorScene | None = None
            self._indoor_floor: IndoorFloor | None = None
            self._floor_qimg_cache: dict[str, QImage | None] = {}
            self._pack: ExternalMapPack | None = None

            self._markers: list[MapMarker] = []
            self._marker_map: dict[str, MapMarker] = {}
            self._regions: tuple[RegionPolygon, ...] = ()
            self._indoor_scenes: tuple[IndoorScene, ...] = ()
            self._show_regions: bool = True
            self._show_entries: bool = True
            self._collected: set[str] = set()
            self._skipped: set[str] = set()
            self._enabled_cats: set[str] = {k for k, _ in CATEGORY_LABELS}
            self._enabled_item_ids: set[str] | None = None
            self._region_filter: str = ""
            self._only_uncollected = True
            self._hide_skipped = False
            self._hide_indoor = True
            self._active_route: SurfaceRoute | None = None
            self._pose: RadarPose | None = None
            self._target_id: str | None = None
            self._selected_id: str | None = None
            self._loading_text: str = ""

            self._cx = 3072.0
            self._cy = 2048.0
            self._scale = 0.55
            self._icon_scale = 1.0
            self._dragging = False
            self._drag_moved = False
            self._drag_start = QPointF()
            self._drag_origin = (0.0, 0.0)
            self.setMouseTracking(True)
            self.setMinimumSize(480, 420)

        def set_pack(self, pack: ExternalMapPack | None) -> None:
            if pack != self._pack:
                self._pack = pack
                self._floor_qimg_cache.clear()

        def set_loading_text(self, text: str) -> None:
            msg = str(text or "")
            if msg != self._loading_text:
                self._loading_text = msg
                self.update()

        def set_world_map(self, world_bgr: np.ndarray | None) -> None:
            if world_bgr is None:
                self._world_qimg = None
                self._world_qimg_lo = None
                if self._indoor_floor is None:
                    self._qimg = None
                self.update()
                return
            rgb = np.ascontiguousarray(cv2.cvtColor(world_bgr, cv2.COLOR_BGR2RGB))
            hh, ww = rgb.shape[:2]
            self._world_w, self._world_h = float(ww), float(hh)
            self._world_qimg = QImage(rgb.data, ww, hh, ww * 3, QImage.Format.Format_RGB888).copy()
            # 预生成 1/4 缩略底图（~4.7MB），全景低倍缩放时免去 CPU 反复采样 75MB 像素
            if max(ww, hh) >= 2048:
                lw, lh = max(256, ww // 4), max(256, hh // 4)
                rgb_lo = np.ascontiguousarray(cv2.resize(rgb, (lw, lh), interpolation=cv2.INTER_AREA))
                self._world_qimg_lo = QImage(rgb_lo.data, lw, lh, lw * 3, QImage.Format.Format_RGB888).copy()
            else:
                self._world_qimg_lo = self._world_qimg
            self._surface_view = (ww * 0.5, hh * 0.5, max(0.16, min(0.55, 640.0 / max(1.0, float(ww)))))
            if self._indoor_floor is None:
                self._qimg = self._world_qimg
                self._active_w, self._active_h = self._world_w, self._world_h
                self._cx, self._cy = ww * 0.5, hh * 0.5
            self.update()

        def set_indoor_floor(self, scene: IndoorScene | None, floor: IndoorFloor | None) -> None:
            """切换地表/室内楼层视图；室内底图按需懒加载并缓存。"""
            was_indoor = self._indoor_floor is not None
            if scene is None or floor is None:
                if was_indoor:
                    self._cx, self._cy, self._scale = self._surface_view
                self._indoor_scene = None
                self._indoor_floor = None
                self._qimg = self._world_qimg
                self._active_w, self._active_h = self._world_w, self._world_h
                self.update()
                return

            if not was_indoor:
                self._surface_view = (self._cx, self._cy, self._scale)
            self._indoor_scene = scene
            self._indoor_floor = floor
            if floor.id not in self._floor_qimg_cache:
                img: QImage | None = None
                if floor.img_rel and self._pack is not None:
                    fpath = resolve_pack_asset_path(self._pack, floor.img_rel)
                    if fpath is not None:
                        rgb_arr = load_indoor_floor_rgb(fpath, bg_rgb=(12, 15, 22))
                        if rgb_arr is not None:
                            hh, ww = rgb_arr.shape[:2]
                            img = QImage(rgb_arr.data, ww, hh, ww * 3, QImage.Format.Format_RGB888).copy()
                        else:
                            img = _load_image_as_qimage(fpath)
                self._floor_qimg_cache[floor.id] = img
            self._qimg = self._floor_qimg_cache.get(floor.id)
            if self._qimg is not None:
                self._active_w = float(floor.w or self._qimg.width())
                self._active_h = float(floor.h or self._qimg.height())
            else:
                self._active_w = float(floor.w or 1024)
                self._active_h = float(floor.h or 1024)
            bx, by, bw, bh = floor.box
            if bw <= 0 or bh <= 0:
                bx, by, bw, bh = 0.0, 0.0, self._active_w, self._active_h
            self._cx = bx + bw * 0.5
            self._cy = by + bh * 0.5
            pad = 40.0
            fit_w = max(120.0, float(self.width()) - pad * 2) / max(1.0, bw)
            fit_h = max(120.0, float(self.height()) - pad * 2) / max(1.0, bh)
            self._scale = max(0.15, min(2.4, min(fit_w, fit_h)))
            self.update()

        @property
        def is_indoor_mode(self) -> bool:
            return self._indoor_floor is not None

        def current_view_center(self) -> tuple[float, float]:
            return self._cx, self._cy

        def set_overlays(
            self,
            regions: tuple[RegionPolygon, ...],
            indoor_scenes: tuple[IndoorScene, ...],
        ) -> None:
            self._regions = tuple(regions)
            self._indoor_scenes = tuple(indoor_scenes)
            self.update()

        def set_overlay_flags(self, *, show_regions: bool, show_entries: bool) -> None:
            self._show_regions = bool(show_regions)
            self._show_entries = bool(show_entries)
            self.update()

        def set_markers(self, markers: Sequence[MapMarker]) -> None:
            self._markers = list(markers)
            self._marker_map = {m.id: m for m in self._markers}
            self.update()

        def set_state(
            self,
            pose: RadarPose | None,
            collected: set[str],
            target_id: str | None,
            skipped: set[str] | None = None,
        ) -> None:
            self._pose = pose
            self._collected = set(collected)
            self._target_id = target_id
            if skipped is not None:
                self._skipped = set(skipped)
            self.update()

        def set_filter(
            self,
            cats: set[str],
            only_uncollected: bool,
            hide_indoor: bool = False,
            *,
            enabled_item_ids: set[str] | None = None,
            hide_skipped: bool = False,
            region_filter: str = "",
            active_route: SurfaceRoute | None = None,
        ) -> None:
            self._enabled_cats = set(cats)
            self._only_uncollected = bool(only_uncollected)
            self._hide_indoor = bool(hide_indoor)
            self._enabled_item_ids = set(enabled_item_ids) if enabled_item_ids is not None else None
            self._hide_skipped = bool(hide_skipped)
            self._region_filter = str(region_filter or "").strip()
            self._active_route = active_route
            self.update()

        def _marker_coords(self, m: MapMarker) -> tuple[float, float] | None:
            if self._indoor_scene is not None and self._indoor_floor is not None:
                if m.indoor_scene_id != self._indoor_scene.id or m.indoor_floor_id != self._indoor_floor.id:
                    return None
                if m.indoor_xy is None:
                    return None
                return m.indoor_xy
            return m.x, m.y

        def _is_marker_visible(self, m: MapMarker) -> bool:
            if self._indoor_scene is not None and self._indoor_floor is not None:
                if m.indoor_scene_id != self._indoor_scene.id or m.indoor_floor_id != self._indoor_floor.id:
                    return False
                if m.indoor_xy is None:
                    return False
            else:
                if self._hide_indoor and m.indoor and m.id != self._target_id:
                    return False
            if self._region_filter and m.region != self._region_filter and m.id != self._target_id:
                return False
            if m.category not in self._enabled_cats and m.id != self._target_id:
                return False
            if self._enabled_item_ids is not None and m.item_id and m.item_id not in self._enabled_item_ids and m.id != self._target_id:
                return False
            if self._only_uncollected and m.id in self._collected:
                return False
            if self._hide_skipped and m.id in self._skipped and m.id != self._target_id:
                return False
            return True

        def center_on_pose(self) -> None:
            if self._pose is None:
                return
            if self._indoor_floor is None:
                self._cx, self._cy = self._pose.x, self._pose.y
                self._scale = max(self._scale, 0.70)
                self.update()
            elif self._indoor_scene is not None and self._indoor_scene.transform is not None:
                ix, iy = self._indoor_scene.transform.world_to_indoor(self._pose.x, self._pose.y)
                if 0.0 <= ix <= self._active_w and 0.0 <= iy <= self._active_h:
                    self._cx, self._cy = ix, iy
                    self._scale = max(self._scale, 0.75)
                    self.update()

        def center_on_world_xy(self, wx: float, wy: float, min_scale: float = 0.85) -> None:
            self._cx, self._cy = wx, wy
            self._scale = max(self._scale, min_scale)
            self.update()

        def center_on_marker(self, marker: MapMarker) -> None:
            self._selected_id = marker.id
            coords = self._marker_coords(marker)
            if coords is None:
                coords = (marker.x, marker.y)
            self._cx, self._cy = coords
            self._scale = max(self._scale, 0.85 if self._indoor_floor is None else 0.75)
            self.update()

        def _world_to_screen(self, wx: float, wy: float) -> tuple[float, float]:
            sx = self.width() * 0.5 + (wx - self._cx) * self._scale
            sy = self.height() * 0.5 + (wy - self._cy) * self._scale
            return sx, sy

        def _screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
            wx = self._cx + (sx - self.width() * 0.5) / self._scale
            wy = self._cy + (sy - self.height() * 0.5) / self._scale
            return wx, wy

        def wheelEvent(self, event) -> None:  # noqa: N802
            pos = event.position()
            wx0, wy0 = self._screen_to_world(pos.x(), pos.y())
            factor = 1.22 if event.angleDelta().y() > 0 else (1.0 / 1.22)
            self._scale = max(0.10, min(4.0, self._scale * factor))
            wx1, wy1 = self._screen_to_world(pos.x(), pos.y())
            self._cx += wx0 - wx1
            self._cy += wy0 - wy1
            self.update()

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                self._dragging = True
                self._drag_moved = False
                self._drag_start = event.position()
                self._drag_origin = (self._cx, self._cy)

        def mouseMoveEvent(self, event) -> None:  # noqa: N802
            if self._dragging:
                dp = event.position() - self._drag_start
                if abs(dp.x()) + abs(dp.y()) > 4:
                    self._drag_moved = True
                self._cx = self._drag_origin[0] - dp.x() / self._scale
                self._cy = self._drag_origin[1] - dp.y() / self._scale
                self.update()

        def mouseReleaseEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                was_click = not self._drag_moved
                self._dragging = False
                if was_click:
                    self._pick_at(event.position().x(), event.position().y())

        def set_icon_scale(self, scale: float) -> None:
            val = max(0.65, min(1.8, float(scale)))
            if abs(val - self._icon_scale) > 1e-3:
                self._icon_scale = val
                self.update()

        def _pick_at(self, sx: float, sy: float) -> None:
            best: tuple[float, MapMarker] | None = None
            hit_r = max(18.0, 19.0 * self._icon_scale)
            for m in self._markers:
                if not self._is_marker_visible(m):
                    continue
                coords = self._marker_coords(m)
                if coords is None:
                    continue
                mx, my = self._world_to_screen(coords[0], coords[1])
                d = math.hypot(mx - sx, my - sy)
                if d <= hit_r and (best is None or d < best[0]):
                    best = (d, m)
            if best is not None:
                self._selected_id = best[1].id
                self._on_pick(best[1])
                self.update()
                return
            # 支持点选下水道/室内出入口标记（地表直接选，室内通过 transform 投影后也可点选返回地表）
            if self._show_entries and self._on_pick_entry is not None:
                best_en: tuple[float, IndoorScene, IndoorEntry] | None = None
                if self._indoor_floor is None:
                    for sc in self._indoor_scenes:
                        for en in sc.entries:
                            ex, ey = self._world_to_screen(en.x, en.y)
                            d = math.hypot(ex - sx, ey - sy)
                            if d <= 16.0 and (best_en is None or d < best_en[0]):
                                best_en = (d, sc, en)
                elif self._indoor_scene is not None and self._indoor_scene.transform is not None:
                    tr = self._indoor_scene.transform
                    for en in self._indoor_scene.entries:
                        ix, iy = tr.world_to_indoor(en.x, en.y)
                        ex, ey = self._world_to_screen(ix, iy)
                        d = math.hypot(ex - sx, ey - sy)
                        if d <= 16.0 and (best_en is None or d < best_en[0]):
                            best_en = (d, self._indoor_scene, en)
                if best_en is not None:
                    self._selected_id = None
                    self._on_pick_entry(best_en[1], best_en[2])
                    self.update()

        def _marker_accent_color(self, m: MapMarker) -> QColor:
            if m.category == "chest":
                col = QColor(_SUB_COLORS.get(m.item_id, m.sub_color or _COLORS["chest"]))
                return col if col.isValid() else QColor(_COLORS["chest"])
            if m.sub_color:
                sc = QColor(m.sub_color)
                # 避免纯白/过浅灰的 sub_color 在浅色地图底图上失真隐身，自动回退到高对比大类色
                if sc.isValid() and sc.saturation() >= 45:
                    return sc
            return QColor(_COLORS.get(m.category, QColor(120, 204, 255)))

        def _draw_fallback_shape(self, p: QPainter, m: MapMarker, mx: float, my: float, is_col: bool, is_skip: bool) -> None:
            is_focus = m.id == self._selected_id or m.id == self._target_id
            accent = self._marker_accent_color(m)
            scale = self._icon_scale
            if m.category == "chest":
                base_col = QColor(accent)
                if is_col:
                    base_col.setAlpha(95)
                elif is_skip:
                    base_col = QColor(140, 148, 162, 165)
                r = (11.5 if is_focus else 9.0) * scale
                # 外层暗色投影 + 高对比深边框菱形
                p.setBrush(QColor(10, 14, 22, 180 if not is_col else 70))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawPolygon(QPolygonF([
                    QPointF(mx, my - r - 2.0),
                    QPointF(mx + r + 2.0, my),
                    QPointF(mx, my + r + 2.0),
                    QPointF(mx - r - 2.0, my),
                ]))
                p.setBrush(base_col)
                p.setPen(QPen(QColor(28, 16, 4), 1.8, Qt.PenStyle.DashLine if is_skip else Qt.PenStyle.SolidLine))
                p.drawPolygon(QPolygonF([
                    QPointF(mx, my - r),
                    QPointF(mx + r, my),
                    QPointF(mx, my + r),
                    QPointF(mx - r, my),
                ]))
                return
            col = QColor(accent)
            if is_col:
                col.setAlpha(95)
            elif is_skip:
                col = QColor(140, 148, 162, 165)
            r = (9.0 if is_focus else (6.5 if m.category == "gather" else 7.4)) * scale
            p.setBrush(QColor(10, 14, 22, 185 if not is_col else 75))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(mx, my), r + 2.0, r + 2.0)
            p.setBrush(col)
            p.setPen(QPen(QColor(16, 20, 30), 1.8, Qt.PenStyle.DashLine if is_skip else Qt.PenStyle.SolidLine))
            p.drawEllipse(QPointF(mx, my), r, r)

        def paintEvent(self, _event) -> None:  # noqa: N802
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w, h = self.width(), self.height()
            p.fillRect(0, 0, w, h, QColor(12, 15, 22))
            draw_img = self._qimg
            if self._indoor_floor is None and self._scale <= 0.48 and self._world_qimg_lo is not None:
                draw_img = self._world_qimg_lo
            if draw_img is not None:
                x0, y0 = self._world_to_screen(0.0, 0.0)
                dw, dh = self._active_w * self._scale, self._active_h * self._scale
                p.drawImage(QRectF(x0, y0, dw, dh), draw_img)
            elif self._loading_text:
                f_ld = QFont(p.font())
                f_ld.setPixelSize(15)
                f_ld.setBold(True)
                p.setFont(f_ld)
                p.setPen(QColor(244, 212, 122))
                p.drawText(0, 0, w, h, Qt.AlignmentFlag.AlignCenter, self._loading_text)
            elif self._indoor_floor is not None:
                p.setPen(QColor(170, 180, 200))
                p.drawText(0, 0, w, h, Qt.AlignmentFlag.AlignCenter, f"该楼层暂无底图：{self._indoor_floor.label}")

            # 城区多边形边界与名称标签（DEFAULT_REGIONS，仅地表模式且可开关）
            if self._indoor_floor is None and self._show_regions and self._regions:
                f_reg = QFont(p.font())
                f_reg.setPixelSize(11 if self._scale < 0.35 else 13)
                f_reg.setBold(True)
                p.setFont(f_reg)
                for reg in self._regions:
                    if not reg.points:
                        continue
                    is_sel_reg = bool(self._region_filter and reg.name == self._region_filter)
                    poly = QPolygonF([QPointF(*self._world_to_screen(rx, ry)) for rx, ry in reg.points])
                    p.setBrush(QColor(244, 212, 122, 24) if is_sel_reg else Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(QColor(244, 212, 122, 165 if is_sel_reg else 78), 1.8 if is_sel_reg else 1.0, Qt.PenStyle.DashLine))
                    p.drawPolygon(poly)
                    cx_r, cy_r = self._world_to_screen(*reg.center)
                    if -80 <= cx_r <= w + 80 and -40 <= cy_r <= h + 40:
                        p.setPen(QColor(255, 232, 168, 220 if is_sel_reg else 145))
                        p.drawText(QRectF(cx_r - 55, cy_r - 11, 110, 22), Qt.AlignmentFlag.AlignCenter, reg.name)

            # 选中点位范围框 range_box（地表模式）
            if self._indoor_floor is None and self._selected_id:
                sel = self._marker_map.get(self._selected_id)
                if sel is not None and sel.range_box is not None:
                    (rx0, ry0), (rx1, ry1) = sel.range_box
                    sx0, sy0 = self._world_to_screen(rx0, ry0)
                    sx1, sy1 = self._world_to_screen(rx1, ry1)
                    p.setBrush(QColor(255, 212, 92, 42))
                    p.setPen(QPen(QColor(255, 216, 108, 220), 1.8, Qt.PenStyle.DashLine))
                    p.drawRect(QRectF(sx0, sy0, max(4.0, sx1 - sx0), max(4.0, sy1 - sy0)))

            # 推荐路线未收集站连线与站号徽章（地表模式）
            route_pts: list[tuple[int, float, float]] = []
            if self._indoor_floor is None and self._active_route is not None:
                idx_no = 0
                for sid in self._active_route.stop_ids:
                    if sid in self._collected or (self._hide_skipped and sid in self._skipped):
                        continue
                    m = self._marker_map.get(sid)
                    if m is None:
                        continue
                    idx_no += 1
                    sx, sy = self._world_to_screen(m.x, m.y)
                    route_pts.append((idx_no, sx, sy))
                if len(route_pts) >= 2:
                    p.setPen(QPen(QColor(244, 212, 122, 165), 2.0, Qt.PenStyle.DashLine))
                    for i in range(len(route_pts) - 1):
                        _, ax, ay = route_pts[i]
                        _, bx, by = route_pts[i + 1]
                        p.drawLine(QPointF(ax, ay), QPointF(bx, by))

            # 点位绘制（视口裁剪；先普通点，再画宝箱确保上层醒目）
            normal_items: list[tuple[MapMarker, float, float]] = []
            chest_items: list[tuple[MapMarker, float, float]] = []
            for m in self._markers:
                if not self._is_marker_visible(m):
                    continue
                coords = self._marker_coords(m)
                if coords is None:
                    continue
                mx, my = self._world_to_screen(coords[0], coords[1])
                if mx < -24 or my < -24 or mx > w + 24 or my > h + 24:
                    continue
                if m.category == "chest":
                    chest_items.append((m, mx, my))
                else:
                    normal_items.append((m, mx, my))

            for group in (normal_items, chest_items):
                for m, mx, my in group:
                    is_col = m.id in self._collected
                    is_skip = (m.id in self._skipped) and (not is_col)
                    is_focus = m.id == self._selected_id or m.id == self._target_id
                    badge_sz, icon_sz = compute_marker_badge_metrics(
                        m.category,
                        is_focus=is_focus,
                        icon_scale=self._icon_scale,
                        map_scale=self._scale,
                    )
                    pm = self._icon_cache.get(m.icon_rel, icon_sz)
                    if pm is not None:
                        accent = self._marker_accent_color(m)
                        badge_r = badge_sz * 0.5
                        p.save()
                        if is_col:
                            p.setOpacity(0.42)
                        elif is_skip:
                            p.setOpacity(0.62)
                        # 深墨蓝圆底徽章 + 高对比分类彩色边框（彻底解决纯白小图标在亮底银城地图上看不清的问题）
                        p.setPen(Qt.PenStyle.NoPen)
                        p.setBrush(QColor(6, 10, 18, 175))
                        p.drawEllipse(QPointF(mx, my + 1.0), badge_r + 1.6, badge_r + 1.6)
                        fill_col = QColor(28, 22, 12, 238) if m.category == "chest" else QColor(14, 22, 36, 236)
                        if is_skip:
                            fill_col = QColor(36, 40, 50, 210)
                        border_col = QColor(170, 178, 194) if is_skip else accent
                        p.setBrush(fill_col)
                        p.setPen(
                            QPen(
                                border_col,
                                2.4 if (is_focus or m.category == "chest") else 2.0,
                                Qt.PenStyle.DashLine if is_skip else Qt.PenStyle.SolidLine,
                            )
                        )
                        p.drawEllipse(QPointF(mx, my), badge_r, badge_r)
                        p.drawPixmap(int(round(mx - pm.width() * 0.5)), int(round(my - pm.height() * 0.5)), pm)
                        p.restore()
                    else:
                        self._draw_fallback_shape(p, m, mx, my, is_col, is_skip)

                    if is_focus:
                        p.setBrush(Qt.BrushStyle.NoBrush)
                        ring_col = QColor(255, 240, 140) if m.id == self._target_id else QColor(122, 224, 255)
                        p.setPen(QPen(ring_col, 2.6))
                        r_ring = (badge_sz * 0.5 + 4.0) if pm is not None else (13.0 * self._icon_scale)
                        p.drawEllipse(QPointF(mx, my), r_ring, r_ring)

            # 路线站号徽章（画在点位上层，仅视口内绘制）
            if route_pts:
                f = QFont(p.font())
                f.setPixelSize(10)
                f.setBold(True)
                p.setFont(f)
                for no, sx, sy in route_pts:
                    if sx < -24 or sy < -24 or sx > w + 24 or sy > h + 24:
                        continue
                    bx, by = sx + 8.0, sy - 10.0
                    p.setBrush(QColor(34, 26, 12, 230))
                    p.setPen(QPen(QColor(244, 212, 122), 1.0))
                    p.drawEllipse(QPointF(bx, by), 8.0, 8.0)
                    p.setPen(QColor(255, 242, 196))
                    p.drawText(QRectF(bx - 10, by - 8, 20, 16), Qt.AlignmentFlag.AlignCenter, str(no))

            # 室内/下水道出入口标记（地表画「入」，室内通过自动拟合 transform 投影画「出」）
            if self._show_entries and self._indoor_scenes:
                f_en = QFont(p.font())
                f_en.setPixelSize(9)
                f_en.setBold(True)
                p.setFont(f_en)
                if self._indoor_floor is None:
                    for sc in self._indoor_scenes:
                        for en in sc.entries:
                            ex, ey = self._world_to_screen(en.x, en.y)
                            if ex < -24 or ey < -24 or ex > w + 24 or ey > h + 24:
                                continue
                            p.setBrush(QColor(20, 48, 62, 225))
                            p.setPen(QPen(QColor(96, 228, 255), 1.8))
                            p.drawRoundedRect(QRectF(ex - 7.5, ey - 7.5, 15.0, 15.0), 3.0, 3.0)
                            p.setPen(QColor(224, 248, 255))
                            p.drawText(QRectF(ex - 8, ey - 7, 16, 14), Qt.AlignmentFlag.AlignCenter, "入")
                elif self._indoor_scene is not None and self._indoor_scene.transform is not None:
                    tr = self._indoor_scene.transform
                    for en in self._indoor_scene.entries:
                        ix, iy = tr.world_to_indoor(en.x, en.y)
                        ex, ey = self._world_to_screen(ix, iy)
                        if ex < -24 or ey < -24 or ex > w + 24 or ey > h + 24:
                            continue
                        p.setBrush(QColor(18, 56, 48, 225))
                        p.setPen(QPen(QColor(110, 236, 196), 1.8))
                        p.drawRoundedRect(QRectF(ex - 7.5, ey - 7.5, 15.0, 15.0), 3.0, 3.0)
                        p.setPen(QColor(224, 255, 244))
                        p.drawText(QRectF(ex - 8, ey - 7, 16, 14), Qt.AlignmentFlag.AlignCenter, "出")

            # 玩家到追踪目标引导线（地表模式 + 室内模式若目标在本层）
            if self._pose is not None and self._target_id:
                tgt = self._marker_map.get(self._target_id)
                if tgt is not None and tgt.id not in self._collected:
                    if self._indoor_floor is None:
                        px, py = self._world_to_screen(self._pose.x, self._pose.y)
                        tx, ty = self._world_to_screen(tgt.x, tgt.y)
                        p.setPen(QPen(QColor(255, 224, 96, 220), 2.2, Qt.PenStyle.DashLine))
                        p.drawLine(QPointF(px, py), QPointF(tx, ty))
                    elif (
                        self._indoor_scene is not None
                        and self._indoor_scene.transform is not None
                        and tgt.indoor_floor_id == self._indoor_floor.id
                        and tgt.indoor_xy is not None
                    ):
                        pix, piy = self._indoor_scene.transform.world_to_indoor(self._pose.x, self._pose.y)
                        px, py = self._world_to_screen(pix, piy)
                        tx, ty = self._world_to_screen(tgt.indoor_xy[0], tgt.indoor_xy[1])
                        p.setPen(QPen(QColor(255, 224, 96, 220), 2.2, Qt.PenStyle.DashLine))
                        p.drawLine(QPointF(px, py), QPointF(tx, ty))

            # 玩家当前位置与朝向箭头（地表模式，及室内模式经自动拟合 transform 投影）
            pose_draw_xy: tuple[float, float] | None = None
            if self._pose is not None:
                if self._indoor_floor is None:
                    pose_draw_xy = (self._pose.x, self._pose.y)
                elif self._indoor_scene is not None and self._indoor_scene.transform is not None:
                    ix, iy = self._indoor_scene.transform.world_to_indoor(self._pose.x, self._pose.y)
                    if -200.0 <= ix <= self._active_w + 200.0 and -200.0 <= iy <= self._active_h + 200.0:
                        pose_draw_xy = (ix, iy)
            if pose_draw_xy is not None and self._pose is not None:
                px, py = self._world_to_screen(pose_draw_xy[0], pose_draw_xy[1])
                rad = math.radians(self._pose.theta_deg)
                dx, dy = math.sin(rad), -math.cos(rad)
                tip = QPointF(px + dx * 12.0, py + dy * 12.0)
                left = QPointF(px - dx * 6.0 - dy * 7.0, py - dy * 6.0 + dx * 7.0)
                right = QPointF(px - dx * 6.0 + dy * 7.0, py - dy * 6.0 - dx * 7.0)
                p.setBrush(QColor(255, 92, 92))
                p.setPen(QPen(QColor(255, 245, 210), 1.6))
                p.drawPolygon(QPolygonF([tip, left, right]))

    class BigMapWindow(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self._pack: ExternalMapPack | None = None
            self._meta: ExternalMapMeta = ExternalMapMeta()
            self._markers: list[MapMarker] = []
            self._marker_map: dict[str, MapMarker] = {}
            self._collected: set[str] = set()
            self._skipped: set[str] = set()
            self._user_notes: dict[str, str] = {}
            self._coord_overrides: dict[str, tuple[float, float]] = {}
            self._pose: RadarPose | None = None
            self._target_id: str | None = None
            self._selected: MapMarker | None = None
            self._active_route: SurfaceRoute | None = None
            self._auto_route: SurfaceRoute | None = None
            self._auto_route_dist_px: float = 0.0
            self._full_qimg: QImage | None = None
            self._lightbox: QDialog | None = None
            self._updating_tree = False
            self._icon_cache = _IconCache()
            self._cat_tree_items: dict[str, QTreeWidgetItem] = {}
            self._sub_tree_items: dict[str, QTreeWidgetItem] = {}
            self._floor_buttons: list[QPushButton] = []
            self._current_scene: IndoorScene | None = None
            self._current_floor: IndoorFloor | None = None
            self._selected_entry_scene_id: str = ""
            self._selected_entry_xy: tuple[float, float] | None = None
            self._sync_indoor_overlay: bool = True
            self._undo_batch_count: int = 0
            self._guide_dlg = None

            self.setWindowTitle("SVHP · 全城交互地图（F9 切换 · 纯本地只读）")
            self.resize(1420, 840)
            self.setStyleSheet(
                "QWidget { background: #12151E; color: #EFE7D4; font-size: 12px; }"
                "QPushButton { background: #262219; border: 1px solid #C8A45B; padding: 5px 10px; border-radius: 4px; }"
                "QPushButton:hover { background: #3A3220; }"
                "QPushButton:checked { background: #4A3D1F; border-color: #F4D47A; color: #F4D47A; }"
                "QLineEdit, QComboBox, QPlainTextEdit, QListWidget, QTreeWidget {"
                "  background: #0D1018; border: 1px solid #4A4030; border-radius: 4px; padding: 3px; color: #EFE7D4; }"
                "QTreeWidget::item { padding: 2px 0; }"
                "QCheckBox { spacing: 4px; }"
                "QScrollArea { border: none; background: transparent; }"
            )

            outer = QVBoxLayout(self)
            outer.setContentsMargins(8, 8, 8, 8)
            outer.setSpacing(6)

            # 顶部精简工具条
            top = QHBoxLayout()
            top.setSpacing(8)
            self.btn_toggle_left = QPushButton("◀ 收起筛选")
            self.btn_toggle_left.setCheckable(True)
            self.btn_toggle_left.toggled.connect(self._toggle_left_panel)
            top.addWidget(self.btn_toggle_left)
            self.lbl_status = QLabel("地表全城 · 滚动缩放 · 拖动平移 · 按 F9 关闭")
            self.lbl_status.setStyleSheet("color: #B8C0D2; font-size: 11px;")
            top.addWidget(self.lbl_status, 1)
            self.btn_floor_return = QPushButton("↩ 返回地表")
            self.btn_floor_return.setVisible(False)
            self.btn_floor_return.clicked.connect(lambda: self.combo_scene.setCurrentIndex(0))
            top.addWidget(self.btn_floor_return)
            self.btn_guide_book = QPushButton("📖 解谜图鉴")
            self.btn_guide_book.setToolTip("打开全城机关解谜与特殊宝箱玩法速查手册")
            self.btn_guide_book.clicked.connect(self.open_guide_dialog)
            top.addWidget(self.btn_guide_book)
            self.btn_stats = QPushButton("📊 统计")
            self.btn_stats.setToolTip("查看全城各城区 × 各大类收集进度汇总，点击城区可快速筛选居中")
            self.btn_stats.clicked.connect(self.open_stats_dialog)
            top.addWidget(self.btn_stats)
            self.btn_overlay_settings = QPushButton("⚙ 雷达设置")
            self.btn_overlay_settings.setToolTip("调整穿透小雷达透明度、视野半径、刷新率档位与停靠位置")
            self.btn_overlay_settings.setVisible(on_overlay_settings_changed is not None)
            self.btn_overlay_settings.clicked.connect(self.open_overlay_settings_dialog)
            top.addWidget(self.btn_overlay_settings)
            self.btn_reload_pack = QPushButton("↻ 重载地图")
            self.btn_reload_pack.setToolTip("更新新版离线地图包后一键重新读取底图与全部数据")
            self.btn_reload_pack.setVisible(on_reload_pack is not None)
            self.btn_reload_pack.clicked.connect(lambda: on_reload_pack() if on_reload_pack is not None else None)
            top.addWidget(self.btn_reload_pack)
            self.btn_open_offline_web = QPushButton("↗ 离线网页")
            self.btn_open_offline_web.setToolTip("找不到目标宝箱时，用系统浏览器打开本机离线地图包原网页对照（仅本地文件，不联网）")
            self.btn_open_offline_web.setVisible(False)
            self.btn_open_offline_web.clicked.connect(self.open_offline_html_map)
            top.addWidget(self.btn_open_offline_web)
            self.btn_focus_target = QPushButton("🎯 定位目标")
            self.btn_focus_target.setToolTip("直接居中放大到当前追踪目标并打开右侧高清实景截图")
            self.btn_focus_target.clicked.connect(self.focus_current_target)
            top.addWidget(self.btn_focus_target)
            self.combo_icon_scale = QComboBox()
            self.combo_icon_scale.setToolTip("调节大地图资源图标徽章大小，适配 1080p / 2K / 4K 不同显示器")
            for lbl_sz, sc_val in ICON_SCALE_PRESETS:
                self.combo_icon_scale.addItem(lbl_sz, sc_val)
            self.combo_icon_scale.setCurrentIndex(1)  # 默认「标准」（已显著放大并带高对比彩色徽章）
            self.combo_icon_scale.currentIndexChanged.connect(
                lambda _i=0: self.canvas.set_icon_scale(float(self.combo_icon_scale.currentData() or 1.0))
            )
            top.addWidget(self.combo_icon_scale)
            btn_me = QPushButton("定位到我")
            btn_me.clicked.connect(self.canvas_center_me)
            top.addWidget(btn_me)
            btn_clear = QPushButton("取消追踪")
            btn_clear.clicked.connect(self._clear_target)
            top.addWidget(btn_clear)
            outer.addLayout(top)

            # 室内楼层按钮条（仅切到室内场景时显示）
            self.floor_bar = QWidget()
            self.floor_bar_lay = QHBoxLayout(self.floor_bar)
            self.floor_bar_lay.setContentsMargins(4, 2, 4, 2)
            self.floor_bar_lay.setSpacing(6)
            self.floor_bar.setVisible(False)
            outer.addWidget(self.floor_bar)

            body = QHBoxLayout()
            body.setSpacing(8)

            # 左侧可折叠筛选与导航栏（~248px）
            self.left_panel = QWidget()
            self.left_panel.setFixedWidth(252)
            ll = QVBoxLayout(self.left_panel)
            ll.setContentsMargins(2, 2, 4, 2)
            ll.setSpacing(6)

            self.edit_search = QLineEdit()
            self.edit_search.setPlaceholderText("搜索名称 / 子类 / 区域 / 编号 / 备注…")
            self.edit_search.setClearButtonEnabled(True)
            self.edit_search.textChanged.connect(self._refresh_search_results)
            self.edit_search.returnPressed.connect(self._pick_first_search_result)
            ll.addWidget(self.edit_search)

            self.list_search = QListWidget()
            self.list_search.setMaximumHeight(120)
            self.list_search.setVisible(False)
            self.list_search.itemClicked.connect(self._on_search_item_clicked)
            ll.addWidget(self.list_search)

            self.combo_scene = QComboBox()
            self.combo_scene.addItem("地表全城", "")
            self.combo_scene.currentIndexChanged.connect(self._on_scene_changed)
            ll.addWidget(self.combo_scene)

            row_reg = QHBoxLayout()
            row_reg.setSpacing(4)
            self.combo_region = QComboBox()
            self.combo_region.addItem("全部区域", "")
            self.combo_region.currentIndexChanged.connect(self._on_region_changed)
            row_reg.addWidget(self.combo_region, 1)
            ll.addLayout(row_reg)

            row_rt = QHBoxLayout()
            row_rt.setSpacing(4)
            self.combo_route = QComboBox()
            self.combo_route.addItem("推荐路线：无", "")
            self.combo_route.currentIndexChanged.connect(self._on_route_selected)
            row_rt.addWidget(self.combo_route, 1)
            self.btn_route_next = QPushButton("▶下一站")
            self.btn_route_next.setFixedWidth(68)
            self.btn_route_next.clicked.connect(self.focus_next_route_stop)
            row_rt.addWidget(self.btn_route_next)
            ll.addLayout(row_rt)

            self.btn_plan_route = QPushButton("⚡ 规划当前筛选路线")
            self.btn_plan_route.setToolTip("从当前位置（无定位则视野中心）出发，自动规划覆盖当前可见未收集点的较短清图路线")
            self.btn_plan_route.clicked.connect(self.plan_filtered_route)
            ll.addWidget(self.btn_plan_route)

            self.btn_nearest = QPushButton("最近未收集 ↗")
            self.btn_nearest.clicked.connect(self.focus_nearest_uncollected)
            ll.addWidget(self.btn_nearest)

            self.cb_only_uncol = QCheckBox("仅未收集")
            self.cb_only_uncol.setChecked(True)
            self.cb_only_uncol.toggled.connect(self._apply_filter)
            self.cb_hide_skipped = QCheckBox("隐藏暂跳过")
            self.cb_hide_skipped.setChecked(False)
            self.cb_hide_skipped.toggled.connect(self._apply_filter)
            self.cb_hide_indoor = QCheckBox("隐藏室内/地下")
            self.cb_hide_indoor.setToolTip("跑地表清宝箱时隐藏下水道/室内点位（同步联动小雷达）")
            self.cb_hide_indoor.setChecked(True)
            self.cb_hide_indoor.toggled.connect(self._on_hide_indoor_toggled)
            self.cb_sync_overlay = QCheckBox("同步筛选到小雷达")
            self.cb_sync_overlay.setChecked(True)
            self.cb_sync_overlay.toggled.connect(self._apply_filter)
            self.cb_show_regions = QCheckBox("显示城区边界")
            self.cb_show_regions.setChecked(True)
            self.cb_show_regions.toggled.connect(self._apply_overlay_flags)
            self.cb_show_entries = QCheckBox("显示下水道入口")
            self.cb_show_entries.setChecked(True)
            self.cb_show_entries.toggled.connect(self._apply_overlay_flags)
            ll.addWidget(self.cb_only_uncol)
            ll.addWidget(self.cb_hide_skipped)
            ll.addWidget(self.cb_hide_indoor)
            ll.addWidget(self.cb_sync_overlay)
            ll.addWidget(self.cb_show_regions)
            ll.addWidget(self.cb_show_entries)

            row_quick = QHBoxLayout()
            row_quick.setSpacing(4)
            btn_chest_only = QPushButton("仅看宝箱")
            btn_chest_only.clicked.connect(self._select_chest_only)
            btn_reset_filter = QPushButton("重置筛选")
            btn_reset_filter.clicked.connect(self._reset_filters)
            row_quick.addWidget(btn_chest_only)
            row_quick.addWidget(btn_reset_filter)
            ll.addLayout(row_quick)

            self.tree_cats = QTreeWidget()
            self.tree_cats.setHeaderHidden(True)
            self.tree_cats.setIndentation(14)
            self.tree_cats.itemChanged.connect(self._on_tree_item_changed)
            ll.addWidget(self.tree_cats, 1)

            self.btn_batch_collect = QPushButton("✓ 当前筛选全标已收集")
            self.btn_batch_collect.setToolTip("将当前筛选条件下仍未收集的点位一次性标为已收集（操作前二次确认，支持整批撤销）")
            self.btn_batch_collect.clicked.connect(self._handle_batch_collect_filtered)
            ll.addWidget(self.btn_batch_collect)

            self.btn_undo_batch = QPushButton("↩ 撤销上次批量")
            self.btn_undo_batch.setToolTip("一次性还原最近一次批量标记实际新增的点位（不影响原有已收集点位）")
            self.btn_undo_batch.setEnabled(False)
            self.btn_undo_batch.clicked.connect(self._handle_undo_batch_collect)
            ll.addWidget(self.btn_undo_batch)

            row_io = QHBoxLayout()
            row_io.setSpacing(4)
            self.btn_import = QPushButton("导入进度")
            self.btn_import.clicked.connect(self._handle_import_progress)
            self.btn_export = QPushButton("导出进度")
            self.btn_export.clicked.connect(self._handle_export_progress)
            row_io.addWidget(self.btn_import)
            row_io.addWidget(self.btn_export)
            ll.addLayout(row_io)

            body.addWidget(self.left_panel)

            # 中间画布
            self.canvas = _MapCanvas(self._on_marker_picked, self._icon_cache, on_pick_entry=self._on_entry_picked)
            body.addWidget(self.canvas, 1)

            # 右侧寻宝情报卡（含滚动区防小屏裁切）
            side_container = QWidget()
            side_container.setFixedWidth(404)
            sc_lay = QVBoxLayout(side_container)
            sc_lay.setContentsMargins(0, 0, 0, 0)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            side = QWidget()
            sl = QVBoxLayout(side)
            sl.setContentsMargins(8, 4, 8, 8)
            sl.setSpacing(8)

            self.lbl_title = QLabel("点击地图任意点位查看寻宝情报")
            self.lbl_title.setStyleSheet("color: #F4D47A; font-weight: bold; font-size: 14px;")
            self.lbl_title.setWordWrap(True)
            sl.addWidget(self.lbl_title)

            self.lbl_badges = QLabel("")
            self.lbl_badges.setStyleSheet("color: #FFE6A0; font-size: 11px; font-weight: bold;")
            self.lbl_badges.setWordWrap(True)
            self.lbl_badges.setVisible(False)
            sl.addWidget(self.lbl_badges)

            self.lbl_meta = QLabel("左侧支持搜索、路线与室内楼层切换 · 点击截图可无损放大")
            self.lbl_meta.setStyleSheet("color: #9DA6BA; font-size: 11px;")
            self.lbl_meta.setWordWrap(True)
            sl.addWidget(self.lbl_meta)

            self.lbl_img = _ClickablePreviewLabel(self.open_full_image_viewer)
            self.lbl_img.setText("暂无截图")
            self.lbl_img.setToolTip("点击无损放大查看原始清晰截图")
            self.lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.lbl_img.setFixedSize(372, 209)
            self.lbl_img.setStyleSheet("background: #0A0C12; border: 1px solid #5A4D33;")
            sl.addWidget(self.lbl_img)

            self.lbl_note = QLabel("")
            self.lbl_note.setWordWrap(True)
            self.lbl_note.setStyleSheet(
                "background: #272013; border: 1px solid #D4AE5E; border-radius: 4px;"
                " padding: 6px 8px; color: #FFE6A2; font-size: 12px;"
            )
            self.lbl_note.setVisible(False)
            sl.addWidget(self.lbl_note)

            self.lbl_hint = QLabel("")
            self.lbl_hint.setWordWrap(True)
            self.lbl_hint.setStyleSheet(
                "background: #151D2B; border: 1px solid #355070; border-radius: 4px;"
                " padding: 6px 8px; color: #CBE6FF; font-size: 11px;"
            )
            self.lbl_hint.setVisible(False)
            sl.addWidget(self.lbl_hint)

            self.lbl_objective = QLabel("")
            self.lbl_objective.setWordWrap(True)
            self.lbl_objective.setStyleSheet("color: #F2DFB6; font-size: 11px;")
            self.lbl_objective.setVisible(False)
            sl.addWidget(self.lbl_objective)

            self.lbl_quest = QLabel("")
            self.lbl_quest.setWordWrap(True)
            self.lbl_quest.setStyleSheet(
                "background: #1A1B2A; border: 1px solid #6E5C9A; border-radius: 4px;"
                " padding: 6px 8px; color: #E2D8FF; font-size: 11px;"
            )
            self.lbl_quest.setVisible(False)
            sl.addWidget(self.lbl_quest)

            self.lbl_rewards = QLabel("")
            self.lbl_rewards.setWordWrap(True)
            self.lbl_rewards.setStyleSheet("color: #9EE8B8; font-size: 11px;")
            self.lbl_rewards.setVisible(False)
            sl.addWidget(self.lbl_rewards)

            self.btn_enter_indoor = QPushButton("🚪 进入该室内/下水道场景")
            self.btn_enter_indoor.setVisible(False)
            self.btn_enter_indoor.clicked.connect(self._enter_selected_indoor_scene)
            sl.addWidget(self.btn_enter_indoor)

            note_hdr = QHBoxLayout()
            note_hdr.addWidget(QLabel("个人备注（本地保存）"))
            note_hdr.addStretch(1)
            self.btn_save_note = QPushButton("保存备注")
            self.btn_save_note.setEnabled(False)
            self.btn_save_note.clicked.connect(self._commit_user_note)
            note_hdr.addWidget(self.btn_save_note)
            sl.addLayout(note_hdr)

            self.edit_user_note = _UserNoteEdit(self._commit_user_note)
            self.edit_user_note.setFixedHeight(64)
            self.edit_user_note.setEnabled(False)
            self.edit_user_note.setPlaceholderText("记录自己的开锁密码、入口位置或注意事项…")
            sl.addWidget(self.edit_user_note)

            self.btn_zoom_img = QPushButton("🔍 无损放大原图查看")
            self.btn_zoom_img.setEnabled(False)
            self.btn_zoom_img.clicked.connect(self.open_full_image_viewer)
            sl.addWidget(self.btn_zoom_img)

            self.btn_track = QPushButton("✦ 设为追踪目标（联动小雷达）")
            self.btn_track.setEnabled(False)
            self.btn_track.clicked.connect(self._set_selected_as_target)
            sl.addWidget(self.btn_track)

            row_act = QHBoxLayout()
            row_act.setSpacing(6)
            self.btn_collect = QPushButton("◇ 标为已收集")
            self.btn_collect.setEnabled(False)
            self.btn_collect.clicked.connect(self._toggle_selected_collected)
            row_act.addWidget(self.btn_collect, 1)
            self.btn_skip = QPushButton("⏸ 暂跳过")
            self.btn_skip.setEnabled(False)
            self.btn_skip.clicked.connect(self._toggle_selected_skip)
            row_act.addWidget(self.btn_skip, 1)
            sl.addLayout(row_act)

            self.btn_collect_next = QPushButton("✓ 已收集并跳下一站 ↗")
            self.btn_collect_next.setEnabled(False)
            self.btn_collect_next.clicked.connect(self._collect_selected_and_next)
            sl.addWidget(self.btn_collect_next)

            row_fix = QHBoxLayout()
            row_fix.setSpacing(6)
            self.btn_nudge_here = QPushButton("📍 挪到我当前位置")
            self.btn_nudge_here.setToolTip("仅保存本地偏移补丁至 data/radar_progress.json，绝不修改外部地图包原文件")
            self.btn_nudge_here.setEnabled(False)
            self.btn_nudge_here.clicked.connect(self._nudge_selected_to_pose)
            row_fix.addWidget(self.btn_nudge_here, 1)
            self.btn_restore_coord = QPushButton("↺ 还原坐标")
            self.btn_restore_coord.setEnabled(False)
            self.btn_restore_coord.clicked.connect(self._restore_selected_coord)
            row_fix.addWidget(self.btn_restore_coord)
            sl.addLayout(row_fix)

            sl.addStretch(1)
            scroll.setWidget(side)
            sc_lay.addWidget(scroll)
            body.addWidget(side_container)
            outer.addLayout(body, 1)

            self._rebuild_category_tree()
            self._apply_filter()

        def set_hotkey_hint(self, key_text: str) -> None:
            k = str(key_text or "F9").strip() or "F9"
            self.setWindowTitle(f"SVHP · 全城交互地图（{k} 切换 · 纯本地只读）")

        def set_loading(self, loading: bool, message: str = "") -> None:
            if loading:
                txt = str(message or "正在加载全城地图底图与点位索引，请稍候…")
                self.lbl_status.setText(txt)
                self.canvas.set_loading_text(txt)
            else:
                self.canvas.set_loading_text("")
                if not self.canvas.is_indoor_mode:
                    self.lbl_status.setText(self._surface_status_text())

        def is_frontmost(self) -> bool:
            """判断大地图是否当前可见、未最小化且真实位于前台（避免被游戏遮挡时按 F9 反被隐藏）。"""
            if not self.isVisible():
                return False
            if bool(self.windowState() & Qt.WindowState.WindowMinimized):
                return False
            if os.name == "nt" and QApplication.platformName() != "offscreen":
                try:
                    from svhp.window import get_foreground_window

                    fg = get_foreground_window()
                    if fg:
                        own_hwnds = {int(self.winId())}
                        for dlg in (
                            self._lightbox,
                            self._guide_dlg,
                            getattr(self, "_stats_dlg", None),
                            getattr(self, "_settings_dlg", None),
                        ):
                            if dlg is not None and dlg.isVisible():
                                own_hwnds.add(int(dlg.winId()))
                        return fg in own_hwnds
                except Exception:
                    pass
            return True

        def present_to_front(self) -> None:
            """显示并突破 Windows 后台前台锁，稳定将大地图抬升至全屏/无边框游戏窗口最前方。"""
            if bool(self.windowState() & Qt.WindowState.WindowMinimized):
                self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
            self.show()
            self.raise_()
            self.activateWindow()
            if os.name == "nt" and QApplication.platformName() != "offscreen":
                try:
                    import ctypes
                    from ctypes import wintypes

                    from svhp.window import bring_to_foreground

                    hwnd = int(self.winId())
                    if hwnd:
                        user32 = ctypes.windll.user32
                        flags = 0x0001 | 0x0002 | 0x0040  # SWP_NOSIZE | SWP_NOMOVE | SWP_SHOWWINDOW
                        user32.SetWindowPos(wintypes.HWND(hwnd), wintypes.HWND(-1), 0, 0, 0, 0, flags)
                        user32.SetWindowPos(wintypes.HWND(hwnd), wintypes.HWND(-2), 0, 0, 0, 0, flags)
                        bring_to_foreground(hwnd, wait_s=0.30, settle_s=0.0)
                except Exception:
                    pass

        def canvas_center_me(self) -> None:
            if self.canvas.is_indoor_mode:
                self.combo_scene.setCurrentIndex(0)
            self.canvas.center_on_pose()

        def focus_current_target(self) -> bool:
            """找不到当前追踪目标时，一键跳转并打开右侧高清实景截图与线索。"""
            if self._target_id and self._target_id in self._marker_map:
                self.focus_marker(self._marker_map[self._target_id])
                return True
            self.lbl_status.setText("当前未锁定追踪目标 · 可先点击地图点位或点「最近未收集 ↗」")
            return False

        def open_offline_html_map(self) -> bool:
            # 优先定位当前选中点位，其次定位当前追踪目标，最后定位玩家位置
            target_m = self._selected
            if target_m is None and self._target_id and self._target_id in self._marker_map:
                target_m = self._marker_map[self._target_id]
            wxy = (self._pose.x, self._pose.y) if (target_m is None and self._pose is not None) else None
            mh = float(self.canvas._world_h) if hasattr(self.canvas, "_world_h") else 4096.0
            ok = open_external_html_map(self._pack, marker=target_m, world_xy=wxy, map_height=mh)
            if not ok:
                self.lbl_status.setText("未找到本机离线地图包入口 index.html")
            return ok

        def _toggle_left_panel(self, collapsed: bool) -> None:
            self.left_panel.setVisible(not collapsed)
            self.btn_toggle_left.setText("▶ 展开筛选" if collapsed else "◀ 收起筛选")

        def set_data(
            self,
            pack: ExternalMapPack | None,
            world_bgr: np.ndarray | None,
            markers: Sequence[MapMarker],
            meta: ExternalMapMeta | None = None,
        ) -> None:
            self._pack = pack
            self._meta = meta if meta is not None else ExternalMapMeta()
            self.btn_open_offline_web.setVisible(bool(pack is not None and pack.html_entry is not None))
            self._markers = list(markers)
            self._marker_map = {m.id: m for m in self._markers}
            self._icon_cache.set_pack(pack)
            self.canvas.set_pack(pack)
            self.canvas.set_world_map(world_bgr)
            self.canvas.set_markers(self._markers)
            self.canvas.set_overlays(self._meta.regions, self._meta.indoor_scenes)
            self._apply_overlay_flags()

            # 填充室内场景下拉
            self.combo_scene.blockSignals(True)
            self.combo_scene.clear()
            self.combo_scene.addItem("地表全城", "")
            for sc in self._meta.indoor_scenes:
                self.combo_scene.addItem(f"室内 · {sc.name}", sc.id)
            self.combo_scene.blockSignals(False)
            self._on_scene_changed(0)

            # 填充区域下拉（覆盖补全后的全部城区 + 路线城区）
            regions = sorted(
                {m.region for m in self._markers if m.region}
                | {r.region_name for r in self._meta.routes}
                | {reg.name for reg in self._meta.regions}
            )
            self.combo_region.blockSignals(True)
            self.combo_region.clear()
            self.combo_region.addItem("全部区域", "")
            for reg in regions:
                self.combo_region.addItem(reg, reg)
            self.combo_region.blockSignals(False)

            self._rebuild_route_combo()
            self._rebuild_category_tree()
            self._apply_filter()
            self.set_loading(False)
            if pack is not None and not self._markers:
                has_data_js = (pack.root_dir / "data.js").is_file() or (pack.root_dir.parent / "data.js").is_file()
                if has_data_js:
                    self.lbl_status.setText(
                        "未能从 data.js 解析出点位（可能是离线地图包格式已更新），请检查软件更新；原有收集进度未丢失"
                    )

        def check_pack_updated(self) -> bool:
            """对比磁盘文件指纹，提示用户新版离线地图包可一键热重载。"""
            if self._pack is None or not self._meta.pack_signature:
                return False
            cur = compute_pack_signature(self._pack)
            updated = bool(cur and cur != self._meta.pack_signature)
            if updated and not self.canvas.is_indoor_mode:
                self.lbl_status.setText("发现外部地图包已更新 · 点击顶部「↻ 重载地图」即可生效")
            return updated

        def _apply_overlay_flags(self) -> None:
            self.canvas.set_overlay_flags(
                show_regions=self.cb_show_regions.isChecked(),
                show_entries=self.cb_show_entries.isChecked(),
            )

        def update_state(
            self,
            pose: RadarPose | None,
            collected: set[str],
            target_id: str | None,
            *,
            skipped: set[str] | None = None,
            notes: dict[str, str] | None = None,
            coord_overrides: dict[str, tuple[float, float]] | None = None,
            undo_batch_count: int | None = None,
        ) -> None:
            self._pose = pose
            new_col = set(collected)
            col_changed = new_col != self._collected
            self._collected = new_col
            self._target_id = target_id
            skip_changed = False
            if skipped is not None:
                new_skip = set(skipped)
                skip_changed = new_skip != self._skipped
                self._skipped = new_skip
            if notes is not None:
                self._user_notes = dict(notes)
            if coord_overrides is not None:
                self._coord_overrides = dict(coord_overrides)
            if undo_batch_count is not None:
                self._set_undo_batch_count(undo_batch_count)
            self.canvas.set_state(pose, self._collected, target_id, self._skipped)
            if col_changed:
                self._refresh_tree_counts()
                if self.edit_search.text().strip():
                    self._refresh_search_results(self.edit_search.text())
            if col_changed or skip_changed:
                self._refresh_route_labels()
                self._refresh_floor_button_labels()
            if self._selected is not None:
                self._refresh_action_buttons()

        def _set_undo_batch_count(self, count: int) -> None:
            n = max(0, int(count))
            self._undo_batch_count = n
            if n > 0:
                self.btn_undo_batch.setEnabled(True)
                self.btn_undo_batch.setText(f"↩ 撤销上次批量 ({n})")
            else:
                self.btn_undo_batch.setEnabled(False)
                self.btn_undo_batch.setText("↩ 撤销上次批量")

        def set_markers_only(self, markers: Sequence[MapMarker]) -> None:
            """仅更新点位坐标列表（用于本地微调纠偏后无闪烁即时刷新）。"""
            self._markers = list(markers)
            self._marker_map = {m.id: m for m in self._markers}
            self.canvas.set_markers(self._markers)
            if self._selected is not None and self._selected.id in self._marker_map:
                self._selected = self._marker_map[self._selected.id]
                self._on_marker_picked(self._selected)

        def _rebuild_category_tree(self) -> None:
            self._updating_tree = True
            self.tree_cats.clear()
            self._cat_tree_items.clear()
            self._sub_tree_items.clear()

            def_cats, def_items = default_enabled_filters(self._meta)
            if self._meta.categories:
                for cat in self._meta.categories:
                    c_item = QTreeWidgetItem(self.tree_cats, [cat.name])
                    c_item.setFlags(c_item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
                    c_item.setData(0, Qt.ItemDataRole.UserRole, ("cat", cat.id))
                    sub_on_cnt = 0
                    for sub in cat.items:
                        s_item = QTreeWidgetItem(c_item, [sub.name])
                        s_item.setFlags(s_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                        s_item.setData(0, Qt.ItemDataRole.UserRole, ("sub", sub.id))
                        g = get_puzzle_guide_by_item_id(sub.id)
                        if g is not None:
                            s_item.setToolTip(0, f"[{g.badge}] {g.one_liner}")
                        is_on = (sub.id in def_items) if def_items is not None else (cat.id in def_cats)
                        if is_on:
                            sub_on_cnt += 1
                        s_item.setCheckState(0, Qt.CheckState.Checked if is_on else Qt.CheckState.Unchecked)
                        self._sub_tree_items[sub.id] = s_item
                    if not cat.items:
                        c_item.setCheckState(0, Qt.CheckState.Checked if cat.id in def_cats else Qt.CheckState.Unchecked)
                    elif sub_on_cnt == len(cat.items):
                        c_item.setCheckState(0, Qt.CheckState.Checked)
                    elif sub_on_cnt == 0:
                        c_item.setCheckState(0, Qt.CheckState.Unchecked)
                    else:
                        c_item.setCheckState(0, Qt.CheckState.PartiallyChecked)
                    c_item.setExpanded(cat.id in ("chest", "explore"))
                    self._cat_tree_items[cat.id] = c_item
            else:
                for key, label in CATEGORY_LABELS:
                    c_item = QTreeWidgetItem(self.tree_cats, [label])
                    c_item.setFlags(c_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    c_item.setData(0, Qt.ItemDataRole.UserRole, ("cat", key))
                    default_on = key in def_cats
                    c_item.setCheckState(0, Qt.CheckState.Checked if default_on else Qt.CheckState.Unchecked)
                    self._cat_tree_items[key] = c_item

            self._updating_tree = False
            self._refresh_tree_counts()

        def _refresh_tree_counts(self) -> None:
            cat_tot: dict[str, int] = {}
            cat_col: dict[str, int] = {}
            sub_tot: dict[str, int] = {}
            sub_col: dict[str, int] = {}
            for m in self._markers:
                cat_tot[m.category] = cat_tot.get(m.category, 0) + 1
                if m.id in self._collected:
                    cat_col[m.category] = cat_col.get(m.category, 0) + 1
                if m.item_id:
                    sub_tot[m.item_id] = sub_tot.get(m.item_id, 0) + 1
                    if m.id in self._collected:
                        sub_col[m.item_id] = sub_col.get(m.item_id, 0) + 1

            self._updating_tree = True
            cat_label_map = {c.id: c.name for c in self._meta.categories} if self._meta.categories else dict(CATEGORY_LABELS)
            for cid, item in self._cat_tree_items.items():
                base = cat_label_map.get(cid, cid)
                item.setText(0, f"{base}  {cat_col.get(cid, 0)}/{cat_tot.get(cid, 0)}")
            for sid, item in self._sub_tree_items.items():
                sm = self._meta.subcat_map.get(sid)
                base = sm.name if sm is not None else sid
                item.setText(0, f"{base}  {sub_col.get(sid, 0)}/{sub_tot.get(sid, 0)}")
            self._updating_tree = False

        def _on_tree_item_changed(self, _item: QTreeWidgetItem, _col: int) -> None:
            if self._updating_tree:
                return
            self._apply_filter()

        def _collect_filter_sets(self) -> tuple[set[str], set[str] | None]:
            cats: set[str] = set()
            for cid, item in self._cat_tree_items.items():
                if item.checkState(0) != Qt.CheckState.Unchecked:
                    cats.add(cid)
            if not self._sub_tree_items:
                return cats, None
            subs: set[str] = {
                sid for sid, item in self._sub_tree_items.items()
                if item.checkState(0) == Qt.CheckState.Checked
            }
            return cats, subs

        def _select_chest_only(self) -> None:
            self._updating_tree = True
            for cid, item in self._cat_tree_items.items():
                st = Qt.CheckState.Checked if cid == "chest" else Qt.CheckState.Unchecked
                item.setCheckState(0, st)
                for i in range(item.childCount()):
                    item.child(i).setCheckState(0, st)
            self._updating_tree = False
            self._apply_filter()

        def _reset_filters(self) -> None:
            self.edit_search.clear()
            self.combo_region.setCurrentIndex(0)
            self.combo_route.setCurrentIndex(0)
            self.cb_only_uncol.setChecked(True)
            self.cb_hide_skipped.setChecked(False)
            def_cats, def_items = default_enabled_filters(self._meta)
            self._updating_tree = True
            for cid, item in self._cat_tree_items.items():
                if item.childCount() == 0:
                    item.setCheckState(0, Qt.CheckState.Checked if cid in def_cats else Qt.CheckState.Unchecked)
                    continue
                on_cnt = 0
                for i in range(item.childCount()):
                    ch = item.child(i)
                    data = ch.data(0, Qt.ItemDataRole.UserRole)
                    sub_id = data[1] if isinstance(data, tuple) and len(data) == 2 else ""
                    is_on = (sub_id in def_items) if def_items is not None else (cid in def_cats)
                    if is_on:
                        on_cnt += 1
                    ch.setCheckState(0, Qt.CheckState.Checked if is_on else Qt.CheckState.Unchecked)
                if on_cnt == item.childCount():
                    item.setCheckState(0, Qt.CheckState.Checked)
                elif on_cnt == 0:
                    item.setCheckState(0, Qt.CheckState.Unchecked)
                else:
                    item.setCheckState(0, Qt.CheckState.PartiallyChecked)
            self._updating_tree = False
            self._apply_filter()

        def _format_auto_route_label(self, route: SurfaceRoute) -> str:
            rem = sum(1 for sid in route.stop_ids if sid not in self._collected and sid not in self._skipped)
            dist = compute_route_distance_px(
                route,
                self._marker_map,
                collected_ids=self._collected,
                skipped_ids=self._skipped,
            )
            return f"⚡ {route.region_name}（余{rem}/{len(route.stop_ids)} · {format_distance_m(dist)}）"

        def _all_routes(self) -> list[SurfaceRoute]:
            routes = list(self._meta.routes)
            if self._auto_route is not None:
                routes.insert(0, self._auto_route)
            return routes

        def _rebuild_route_combo(self) -> None:
            reg = str(self.combo_region.currentData() or "").strip()
            self.combo_route.blockSignals(True)
            prev_id = self._active_route.route_id if self._active_route is not None else ""
            self.combo_route.clear()
            self.combo_route.addItem("推荐路线：无", "")
            restored = 0
            if self._auto_route is not None:
                self.combo_route.addItem(self._format_auto_route_label(self._auto_route), self._auto_route.route_id)
                if self._auto_route.route_id == prev_id:
                    restored = self.combo_route.count() - 1
            for r in self._meta.routes:
                if reg and r.region_name != reg:
                    continue
                rem = sum(1 for sid in r.stop_ids if sid not in self._collected and sid not in self._skipped)
                label = f"{r.region_name} · 路线{r.index}（余{rem}/{len(r.stop_ids)}）"
                self.combo_route.addItem(label, r.route_id)
                if r.route_id == prev_id:
                    restored = self.combo_route.count() - 1
            self.combo_route.setCurrentIndex(restored)
            self.combo_route.blockSignals(False)

        def _refresh_route_labels(self) -> None:
            for i in range(1, self.combo_route.count()):
                rid = str(self.combo_route.itemData(i) or "")
                if self._auto_route is not None and rid == self._auto_route.route_id:
                    self.combo_route.setItemText(i, self._format_auto_route_label(self._auto_route))
                    continue
                r = next((x for x in self._meta.routes if x.route_id == rid), None)
                if r is not None:
                    rem = sum(1 for sid in r.stop_ids if sid not in self._collected and sid not in self._skipped)
                    self.combo_route.setItemText(i, f"{r.region_name} · 路线{r.index}（余{rem}/{len(r.stop_ids)}）")

        def _on_region_changed(self, _idx: int) -> None:
            self._rebuild_route_combo()
            self._apply_filter()

        def _on_route_selected(self, _idx: int) -> None:
            rid = str(self.combo_route.currentData() or "")
            self._active_route = next((r for r in self._all_routes() if r.route_id == rid), None) if rid else None
            if on_route_changed is not None:
                on_route_changed(self._active_route)
            self._apply_filter()

        def plan_filtered_route(self) -> tuple[SurfaceRoute | None, float]:
            """按当前筛选条件从玩家位置（或视野中心）出发自动规划最近邻 + 2-opt 跑图路线。"""
            cats, sub_ids = self._collect_filter_sets()
            reg = str(self.combo_region.currentData() or "").strip()
            hide_in = self.cb_hide_indoor.isChecked()
            hide_skip = self.cb_hide_skipped.isChecked()
            candidates: list[MapMarker] = []
            for m in self._markers:
                if m.id in self._collected:
                    continue
                if hide_skip and m.id in self._skipped:
                    continue
                if self.canvas.is_indoor_mode:
                    if (
                        self._current_scene is None
                        or self._current_floor is None
                        or m.indoor_scene_id != self._current_scene.id
                        or m.indoor_floor_id != self._current_floor.id
                    ):
                        continue
                elif hide_in and m.indoor:
                    continue
                if reg and m.region != reg:
                    continue
                if cats and m.category not in cats:
                    continue
                if sub_ids is not None and m.item_id and m.item_id not in sub_ids:
                    continue
                candidates.append(m)
            if not candidates:
                self.lbl_status.setText("当前筛选下无可规划的未收集点位")
                return None, 0.0
            if self._pose is not None and not self.canvas.is_indoor_mode:
                start_xy = (self._pose.x, self._pose.y)
            else:
                start_xy = self.canvas.current_view_center()
            label_reg = reg if reg else ("当前楼层" if self.canvas.is_indoor_mode else "自动路线")
            route, total_px = plan_optimal_route(start_xy, candidates, region_name=label_reg)
            if route is None:
                return None, 0.0
            self._auto_route = route
            self._auto_route_dist_px = total_px
            self._active_route = route
            self._rebuild_route_combo()
            idx = self.combo_route.findData(route.route_id)
            if idx >= 0:
                self.combo_route.blockSignals(True)
                self.combo_route.setCurrentIndex(idx)
                self.combo_route.blockSignals(False)
            if on_route_changed is not None:
                on_route_changed(route)
            self._apply_filter()
            self.lbl_status.setText(
                f"已规划路线：{label_reg} · 共 {len(route.stop_ids)} 站 · 预计总程 {format_distance_m(total_px)}"
            )
            if route.stop_ids and route.stop_ids[0] in self._marker_map:
                self.focus_marker(self._marker_map[route.stop_ids[0]])
            return route, total_px

        def _surface_status_text(self) -> str:
            if not self._markers:
                return "地表全城 · 滚动缩放 · 拖动平移 · 按 F9 关闭"
            parts = [f"{len(self._markers)}点"]
            if self._meta.regions:
                parts.append(f"{len(self._meta.regions)}区")
            if self._meta.routes:
                parts.append(f"{len(self._meta.routes)}路线")
            if self._meta.indoor_scenes:
                parts.append(f"{len(self._meta.indoor_scenes)}室内")
            return f"地表全城（{' · '.join(parts)}） · 按 F9 关闭"

        def _floor_remaining_count(self, scene_id: str, floor_id: str) -> int:
            return sum(
                1 for m in self._markers
                if m.indoor_scene_id == scene_id
                and m.indoor_floor_id == floor_id
                and m.id not in self._collected
                and m.id not in self._skipped
            )

        def _refresh_floor_button_labels(self) -> None:
            if self._current_scene is None or not self._floor_buttons:
                return
            for btn, fl in zip(self._floor_buttons, self._current_scene.floors):
                rem = self._floor_remaining_count(self._current_scene.id, fl.id)
                btn.setText(f"{fl.label} ({rem})" if rem > 0 else f"{fl.label} ✓")

        def _on_sync_indoor_overlay_toggled(self, checked: bool) -> None:
            self._sync_indoor_overlay = bool(checked)
            if on_indoor_view_changed is not None:
                if checked and self._current_scene is not None and self._current_floor is not None:
                    on_indoor_view_changed(self._current_scene, self._current_floor)
                else:
                    on_indoor_view_changed(None, None)

        def _on_scene_changed(self, _idx: int) -> None:
            sid = str(self.combo_scene.currentData() or "")
            while self.floor_bar_lay.count():
                item = self.floor_bar_lay.takeAt(0)
                if item.widget() is not None:
                    item.widget().deleteLater()
            self._floor_buttons.clear()
            if not sid:
                self._current_scene = None
                self._current_floor = None
                self.floor_bar.setVisible(False)
                self.btn_floor_return.setVisible(False)
                self.canvas.set_indoor_floor(None, None)
                self.lbl_status.setText(self._surface_status_text())
                if on_indoor_view_changed is not None:
                    on_indoor_view_changed(None, None)
                return
            sc = next((x for x in self._meta.indoor_scenes if x.id == sid), None)
            if sc is None or not sc.floors:
                return
            self._current_scene = sc
            self.floor_bar_lay.addWidget(QLabel(f"当前场景：{sc.name}"))
            for idx, fl in enumerate(sc.floors):
                rem = self._floor_remaining_count(sc.id, fl.id)
                btn = QPushButton(f"{fl.label} ({rem})" if rem > 0 else f"{fl.label} ✓")
                btn.setCheckable(True)
                btn.setChecked(idx == 0)
                btn.clicked.connect(lambda _c=False, scene=sc, floor=fl, b_idx=idx: self._switch_floor(scene, floor, b_idx))
                self.floor_bar_lay.addWidget(btn)
                self._floor_buttons.append(btn)
            cb_sync_in = QCheckBox("小雷达同步室内")
            cb_sync_in.setChecked(self._sync_indoor_overlay)
            cb_sync_in.setToolTip("开启后，穿透小雷达圆盘将同步显示当前室内楼层底图与点位")
            cb_sync_in.toggled.connect(self._on_sync_indoor_overlay_toggled)
            self.floor_bar_lay.addStretch(1)
            self.floor_bar_lay.addWidget(cb_sync_in)
            self.floor_bar.setVisible(True)
            self.btn_floor_return.setVisible(True)
            self._switch_floor(sc, sc.floors[0], 0)

        def _switch_floor(
            self,
            scene: IndoorScene,
            floor: IndoorFloor,
            btn_idx: int,
            *,
            emit_callback: bool = True,
        ) -> None:
            self._current_scene = scene
            self._current_floor = floor
            for i, b in enumerate(self._floor_buttons):
                b.setChecked(i == btn_idx)
            self.canvas.set_indoor_floor(scene, floor)
            rem = self._floor_remaining_count(scene.id, floor.id)
            self.lbl_status.setText(f"室内 · {scene.name} · {floor.label}（余 {rem} 点 · 底图按需懒加载）")
            if emit_callback and self._sync_indoor_overlay and on_indoor_view_changed is not None:
                on_indoor_view_changed(scene, floor)

        def sync_indoor_view(self, scene: IndoorScene | None, floor: IndoorFloor | None) -> None:
            """外部单向同步室内场景/楼层（如全局热键切层或连贯清图自动切层），不反向触发回调。"""
            if scene is None or floor is None:
                self.combo_scene.blockSignals(True)
                self.combo_scene.setCurrentIndex(0)
                self.combo_scene.blockSignals(False)
                while self.floor_bar_lay.count():
                    item = self.floor_bar_lay.takeAt(0)
                    if item.widget() is not None:
                        item.widget().deleteLater()
                self._floor_buttons.clear()
                self._current_scene = None
                self._current_floor = None
                self.floor_bar.setVisible(False)
                self.btn_floor_return.setVisible(False)
                self.canvas.set_indoor_floor(None, None)
                self.lbl_status.setText(self._surface_status_text())
                return

            sc_idx = self.combo_scene.findData(scene.id)
            if sc_idx < 0:
                return
            if self._current_scene is None or self._current_scene.id != scene.id:
                self.combo_scene.blockSignals(True)
                self.combo_scene.setCurrentIndex(sc_idx)
                self.combo_scene.blockSignals(False)
                while self.floor_bar_lay.count():
                    item = self.floor_bar_lay.takeAt(0)
                    if item.widget() is not None:
                        item.widget().deleteLater()
                self._floor_buttons.clear()
                self._current_scene = scene
                self.floor_bar_lay.addWidget(QLabel(f"当前场景：{scene.name}"))
                for idx, fl in enumerate(scene.floors):
                    rem = self._floor_remaining_count(scene.id, fl.id)
                    btn = QPushButton(f"{fl.label} ({rem})" if rem > 0 else f"{fl.label} ✓")
                    btn.setCheckable(True)
                    btn.clicked.connect(lambda _c=False, sc=scene, flr=fl, b_idx=idx: self._switch_floor(sc, flr, b_idx))
                    self.floor_bar_lay.addWidget(btn)
                    self._floor_buttons.append(btn)
                cb_sync_in = QCheckBox("小雷达同步室内")
                cb_sync_in.setChecked(self._sync_indoor_overlay)
                cb_sync_in.setToolTip("开启后，穿透小雷达圆盘将同步显示当前室内楼层底图与点位")
                cb_sync_in.toggled.connect(self._on_sync_indoor_overlay_toggled)
                self.floor_bar_lay.addStretch(1)
                self.floor_bar_lay.addWidget(cb_sync_in)
                self.floor_bar.setVisible(True)
                self.btn_floor_return.setVisible(True)
            f_idx = next((i for i, fl in enumerate(scene.floors) if fl.id == floor.id), 0)
            self._switch_floor(scene, scene.floors[f_idx], f_idx, emit_callback=False)

        def _on_hide_indoor_toggled(self, checked: bool) -> None:
            self._apply_filter()
            if on_hide_indoor_changed is not None:
                on_hide_indoor_changed(bool(checked))

        def _apply_filter(self) -> None:
            cats, sub_ids = self._collect_filter_sets()
            hide_skip = self.cb_hide_skipped.isChecked()
            sync_on = self.cb_sync_overlay.isChecked()
            reg = str(self.combo_region.currentData() or "").strip()
            self.canvas.set_filter(
                cats,
                self.cb_only_uncol.isChecked(),
                self.cb_hide_indoor.isChecked(),
                enabled_item_ids=sub_ids,
                hide_skipped=hide_skip,
                region_filter=reg,
                active_route=self._active_route,
            )
            if on_filter_changed is not None:
                on_filter_changed(cats, sub_ids, hide_skip, sync_on)

        def _refresh_search_results(self, text: str) -> None:
            q = str(text or "").strip().lower()
            self.list_search.clear()
            if not q:
                self.list_search.setVisible(False)
                return
            hits: list[MapMarker] = []
            for m in self._markers:
                hay = " ".join((
                    m.id,
                    m.name,
                    m.item_name,
                    m.region,
                    m.note,
                    self._user_notes.get(m.id, ""),
                )).lower()
                if q in hay:
                    hits.append(m)
                    if len(hits) >= 80:
                        break
            for m in hits:
                prefix = "✓ " if m.id in self._collected else ("⏸ " if m.id in self._skipped else "")
                sub = f"[{m.item_name}] " if m.item_name else ""
                item = QListWidgetItem(f"{prefix}{sub}{m.name} ({m.id})")
                item.setData(Qt.ItemDataRole.UserRole, m.id)
                self.list_search.addItem(item)
            self.list_search.setVisible(bool(hits))

        def _pick_first_search_result(self) -> None:
            if self.list_search.count() > 0:
                self._on_search_item_clicked(self.list_search.item(0))

        def _on_search_item_clicked(self, item: QListWidgetItem) -> None:
            mid = str(item.data(Qt.ItemDataRole.UserRole) or "")
            m = self._marker_map.get(mid)
            if m is not None:
                self.focus_marker(m)

        def focus_marker(self, marker: MapMarker) -> None:
            """自动居中放大到指定点位并打开右侧高清详情图（若点位属于室内则自动切入对应楼层）。"""
            if marker.indoor_scene_id and marker.indoor_floor_id and marker.indoor_xy is not None:
                sc_idx = self.combo_scene.findData(marker.indoor_scene_id)
                if sc_idx >= 0 and self.combo_scene.currentIndex() != sc_idx:
                    self.combo_scene.setCurrentIndex(sc_idx)
                sc = next((x for x in self._meta.indoor_scenes if x.id == marker.indoor_scene_id), None)
                if sc is not None:
                    for i, fl in enumerate(sc.floors):
                        if fl.id == marker.indoor_floor_id:
                            self._switch_floor(sc, fl, i)
                            break
            elif self.canvas.is_indoor_mode:
                self.combo_scene.setCurrentIndex(0)
            self.canvas.center_on_marker(marker)
            self._on_marker_picked(marker)

        def focus_nearest_uncollected(self) -> None:
            cats, sub_ids = self._collect_filter_sets()
            if self._pose is not None and not self.canvas.is_indoor_mode:
                ref = self._pose
            else:
                cx, cy = self.canvas.current_view_center()
                ref = RadarPose(cx, cy, 0.0, 1.0, "track")
            near = find_nearest_uncollected(
                ref,
                self._markers,
                self._collected,
                limit=1,
                categories=cats if cats else None,
                hide_indoor=self.cb_hide_indoor.isChecked(),
                skipped_ids=self._skipped,
                enabled_item_ids=sub_ids,
            )
            if near:
                self.focus_marker(near[0][0])

        def focus_next_route_stop(self) -> None:
            from svhp.copilot.map_radar import next_route_stop

            if self._active_route is None:
                self.focus_nearest_uncollected()
                return
            after_id = self._selected.id if self._selected is not None else self._target_id
            nid = next_route_stop(self._active_route, self._collected, self._skipped, after_id=after_id)
            if nid and nid in self._marker_map:
                self.focus_marker(self._marker_map[nid])

        def _on_entry_picked(self, scene: IndoorScene, entry: IndoorEntry) -> None:
            """点击出入口标记时展示实景图，地表提供「进入室内」，室内提供「回到地表入口」。"""
            self._selected = None
            self._selected_entry_scene_id = scene.id
            self._selected_entry_xy = (entry.x, entry.y)
            in_indoor = self.canvas.is_indoor_mode
            self.lbl_title.setText(f"🚪 {'出口' if in_indoor else '入口'} · {scene.name}")
            self.lbl_badges.setText("[室内/下水道出口]" if in_indoor else "[室内/下水道入口]")
            self.lbl_badges.setVisible(True)
            dist_txt = ""
            if self._pose is not None:
                dist = math.hypot(entry.x - self._pose.x, entry.y - self._pose.y)
                dist_txt = f" · 距你 {format_distance_m(dist)}"
            self.lbl_meta.setText(f"编号：{entry.id} · 地表 ({int(entry.x)}, {int(entry.y)}){dist_txt}")
            self.lbl_note.setVisible(False)
            rem_sc = sum(
                1 for m in self._markers
                if m.indoor_scene_id == scene.id and m.id not in self._collected and m.id not in self._skipped
            )
            if in_indoor:
                self.lbl_hint.setText(f"点击下方按钮返回地表并居中到该入口位置（场景余 {rem_sc} 点）。")
                self.btn_enter_indoor.setText("↩ 回到地表入口位置")
            else:
                self.lbl_hint.setText(f"包含 {len(scene.floors)} 个楼层，场景剩余 {rem_sc} 个未收集点位。")
                self.btn_enter_indoor.setText(f"🚪 进入「{scene.name}」")
            self.lbl_hint.setVisible(True)
            self.lbl_objective.setVisible(False)
            self.lbl_quest.setVisible(False)
            self.lbl_rewards.setVisible(False)
            self.btn_enter_indoor.setVisible(True)
            self.edit_user_note.setEnabled(False)
            self.btn_save_note.setEnabled(False)
            self.btn_track.setEnabled(False)
            self.btn_collect.setEnabled(False)
            self.btn_skip.setEnabled(False)
            self.btn_collect_next.setEnabled(False)
            self.btn_nudge_here.setEnabled(False)
            self.btn_restore_coord.setEnabled(False)
            self._full_qimg = None
            self.btn_zoom_img.setEnabled(False)
            ep = resolve_pack_asset_path(self._pack, entry.image_rel) if entry.image_rel else None
            if ep is None:
                self.lbl_img.setPixmap(QPixmap())
                self.lbl_img.setText("该入口无本地截图")
                return
            qi = _load_image_as_qimage(ep)
            if qi is None:
                self.lbl_img.setPixmap(QPixmap())
                self.lbl_img.setText("截图读取失败")
                return
            self._full_qimg = qi
            self.btn_zoom_img.setEnabled(True)
            dpr = max(1.0, float(self.devicePixelRatioF()))
            pm = QPixmap.fromImage(
                qi.scaled(
                    int(round(self.lbl_img.width() * dpr)),
                    int(round(self.lbl_img.height() * dpr)),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            pm.setDevicePixelRatio(dpr)
            self.lbl_img.setPixmap(pm)

        def _enter_selected_indoor_scene(self) -> None:
            if self.canvas.is_indoor_mode:
                exy = self._selected_entry_xy
                self.combo_scene.setCurrentIndex(0)
                if exy is not None:
                    self.canvas.center_on_world_xy(exy[0], exy[1], 0.85)
                return
            if not self._selected_entry_scene_id:
                return
            sc_idx = self.combo_scene.findData(self._selected_entry_scene_id)
            if sc_idx >= 0:
                self.combo_scene.setCurrentIndex(sc_idx)

        def _on_marker_picked(self, marker: MapMarker) -> None:
            self._selected = marker
            self._selected_entry_scene_id = ""
            self.btn_enter_indoor.setVisible(False)
            cat_label_map = {c.id: c.name for c in self._meta.categories} if self._meta.categories else dict(CATEGORY_LABELS)
            cat_name = cat_label_map.get(marker.category, marker.category)
            sub_txt = f" · {marker.item_name}" if marker.item_name else ""
            elev = f" [{marker.elevation_tag}]" if marker.elevation_tag else ""
            self.lbl_title.setText(f"{'◆ ' if marker.category == 'chest' else ''}{marker.name}{elev}")

            badge, hint = get_marker_guide_hint(marker)
            guide = get_puzzle_guide(marker)
            badge_parts: list[str] = []
            if badge:
                badge_parts.append(f"[{badge}]")
            if marker.elevation_tag:
                badge_parts.append(f"[{marker.elevation_tag}]")
            if marker.provisional:
                badge_parts.append("[坐标待复核]")
            if marker.id in self._coord_overrides:
                badge_parts.append("[已微调]")
            if marker.region:
                badge_parts.append(f"区域：{marker.region}")
            self.lbl_badges.setText("  ".join(badge_parts))
            self.lbl_badges.setVisible(bool(badge_parts))

            dist_txt = ""
            if self._pose is not None:
                dist = math.hypot(marker.x - self._pose.x, marker.y - self._pose.y)
                dist_txt = f" · 距你 {format_distance_m(dist)}"
            full_txt = f"\n全称：{marker.full_name}" if marker.full_name else ""
            self.lbl_meta.setText(f"分类：{cat_name}{sub_txt} · ({int(marker.x)}, {int(marker.y)}){dist_txt}{full_txt}")

            # 地图包原生线索/密码优先高亮置顶展示（带作者颜文字时一并保留）
            if marker.note:
                face = f"  {marker.note_face}" if marker.note_face else ""
                self.lbl_note.setText(f"🔑 地图线索：{marker.note}{face}")
                self.lbl_note.setVisible(True)
            else:
                self.lbl_note.setText("")
                self.lbl_note.setVisible(False)

            # 分步玩法速查（一句话 + 步骤 + 避坑提示）
            if guide is not None:
                lines = [f"解法速查：{guide.one_liner}"]
                for idx, step in enumerate(guide.steps, start=1):
                    lines.append(f"  {idx}. {step}")
                if guide.tip:
                    lines.append(f"💡 {guide.tip}")
                self.lbl_hint.setText("\n".join(lines))
                self.lbl_hint.setVisible(True)
            elif hint:
                self.lbl_hint.setText(f"提示：{hint}")
                self.lbl_hint.setVisible(True)
            else:
                self.lbl_hint.setText("")
                self.lbl_hint.setVisible(False)

            self.lbl_objective.setText(f"目标：{marker.objective}" if marker.objective else "")
            self.lbl_objective.setVisible(bool(marker.objective))

            # 结构化任务情报（anecdote 轶闻 / errand 市民差事）
            qi = marker.quest_info
            if qi is not None and qi.has_content:
                qlines = ["📜 任务情报"]
                if qi.role:
                    qlines.append(f"  相关角色：{qi.role}")
                if qi.entry:
                    qlines.append(f"  起始地点：{qi.entry}")
                if qi.previous:
                    qlines.append(f"  前置任务：{qi.previous}")
                if qi.gate:
                    qlines.append(f"  触发条件：{qi.gate}")
                if qi.achievement:
                    qlines.append(f"  关联成就：{qi.achievement}" + (f"（需 {qi.needed} 项）" if qi.needed > 0 else ""))
                if qi.first:
                    qlines.append(f"  第一步：{qi.first}")
                if qi.hint:
                    qlines.append(f"  指引：{qi.hint}")
                for idx, st in enumerate(qi.steps, start=1):
                    qlines.append(f"  步骤{idx}：{st}")
                for nt in qi.notes:
                    qlines.append(f"  备注：{nt}")
                self.lbl_quest.setText("\n".join(qlines))
                self.lbl_quest.setVisible(True)
            else:
                self.lbl_quest.setText("")
                self.lbl_quest.setVisible(False)

            rtxt = _format_rewards_text(marker)
            if not rtxt and qi is not None and qi.reward_pending:
                rtxt = "奖励信息待地图包补充"
            self.lbl_rewards.setText(f"奖励：{rtxt}" if rtxt else "")
            self.lbl_rewards.setVisible(bool(rtxt))

            self.edit_user_note.setEnabled(True)
            self.btn_save_note.setEnabled(True)
            self.edit_user_note.blockSignals(True)
            self.edit_user_note.setPlainText(self._user_notes.get(marker.id, ""))
            self.edit_user_note.blockSignals(False)

            self.btn_track.setEnabled(True)
            self.btn_collect.setEnabled(True)
            self.btn_skip.setEnabled(True)
            self.btn_collect_next.setEnabled(True)
            self._refresh_action_buttons()

            ip = resolve_marker_image_path(self._pack, marker)
            self._full_qimg = None
            self.btn_zoom_img.setEnabled(False)
            if ip is None:
                self.lbl_img.setPixmap(QPixmap())
                self.lbl_img.setText("截图待补充（离线包暂未拍摄）" if marker.photo_soon else "该点位无本地截图")
                return
            qi = _load_image_as_qimage(ip)
            if qi is None:
                self.lbl_img.setPixmap(QPixmap())
                self.lbl_img.setText("截图读取失败")
                return
            self._full_qimg = qi
            self.btn_zoom_img.setEnabled(True)
            dpr = max(1.0, float(self.devicePixelRatioF()))
            tw = int(round(self.lbl_img.width() * dpr))
            th = int(round(self.lbl_img.height() * dpr))
            pm = QPixmap.fromImage(
                qi.scaled(tw, th, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
            pm.setDevicePixelRatio(dpr)
            self.lbl_img.setPixmap(pm)

        def open_guide_dialog(self) -> None:
            """打开轻量「解谜与宝箱速查图鉴」弹窗，并高亮当前选中点位的机制卡片。"""
            iid = self._selected.item_id if self._selected is not None else ""
            dlg = create_guide_dialog(self, initial_item_id=iid)
            dlg.show()
            self._guide_dlg = dlg

        def open_overlay_settings_dialog(self) -> None:
            """弹出轻量小雷达个性化设置面板（透明度 / 视野半径 / 刷新率 / 重置停靠）。"""
            from svhp.config import DEFAULT_RADAR_FPS_TIER, RADAR_FPS_TIERS

            cur = get_overlay_settings() if get_overlay_settings is not None else {}
            dlg = QDialog(self)
            dlg.setWindowTitle("SVHP · 小雷达浮窗设置")
            dlg.setStyleSheet(
                "QDialog { background: #141822; color: #EFE7D4; font-size: 12px; }"
                "QPushButton { background: #262219; border: 1px solid #C8A45B; padding: 5px 10px; border-radius: 4px; }"
                "QComboBox { background: #0D1018; border: 1px solid #4A4030; padding: 3px; color: #EFE7D4; }"
            )
            vl = QVBoxLayout(dlg)
            vl.setContentsMargins(14, 12, 14, 12)
            vl.setSpacing(10)

            lbl_op = QLabel(f"浮窗透明度：{int(round(float(cur.get('opacity', 0.88)) * 100))}%")
            sl_op = QSlider(Qt.Orientation.Horizontal)
            sl_op.setRange(45, 100)
            sl_op.setValue(int(round(float(cur.get("opacity", 0.88)) * 100)))
            vl.addWidget(lbl_op)
            vl.addWidget(sl_op)

            vl.addWidget(QLabel("雷达视野半径："))
            cb_rad = QComboBox()
            for label, val in (
                ("近距看细节 · 75m (220px)", 220.0),
                ("标准均衡 · 115m (340px)", 340.0),
                ("远距看全区 · 175m (520px)", 520.0),
            ):
                cb_rad.addItem(label, val)
            cur_r = float(cur.get("view_radius_px", 340.0))
            best_ri = min(range(cb_rad.count()), key=lambda i: abs(float(cb_rad.itemData(i)) - cur_r))
            cb_rad.setCurrentIndex(best_ri)
            vl.addWidget(cb_rad)

            vl.addWidget(QLabel("目标刷新率档位（高温机器建议省电/均衡）："))
            cb_fps = QComboBox()
            for key, (label, _dt) in RADAR_FPS_TIERS.items():
                cb_fps.addItem(label, key)
            fi = cb_fps.findData(str(cur.get("fps_tier") or DEFAULT_RADAR_FPS_TIER))
            if fi >= 0:
                cb_fps.setCurrentIndex(fi)
            vl.addWidget(cb_fps)

            tip = QLabel("提示：按 F11 切为「可交互」态后可直接拖动小雷达浮窗，再按 F11 即锁定停靠。")
            tip.setWordWrap(True)
            tip.setStyleSheet("color: #9DA6BA; font-size: 11px;")
            vl.addWidget(tip)

            def _emit_now(*, reset_dock: bool = False) -> None:
                lbl_op.setText(f"浮窗透明度：{sl_op.value()}%")
                if on_overlay_settings_changed is not None:
                    payload = {
                        "opacity": round(sl_op.value() / 100.0, 2),
                        "view_radius_px": float(cb_rad.currentData()),
                        "fps_tier": str(cb_fps.currentData() or DEFAULT_RADAR_FPS_TIER),
                    }
                    if reset_dock:
                        payload["reset_dock"] = True
                    on_overlay_settings_changed(payload)

            sl_op.valueChanged.connect(lambda _v: _emit_now())
            cb_rad.currentIndexChanged.connect(lambda _i: _emit_now())
            cb_fps.currentIndexChanged.connect(lambda _i: _emit_now())

            btn_row = QHBoxLayout()
            btn_reset_pos = QPushButton("↺ 重置停靠位置")
            btn_reset_pos.clicked.connect(lambda: _emit_now(reset_dock=True))
            btn_close = QPushButton("完成")
            btn_close.clicked.connect(dlg.close)
            btn_row.addWidget(btn_reset_pos)
            btn_row.addStretch(1)
            btn_row.addWidget(btn_close)
            vl.addLayout(btn_row)

            dlg.resize(330, 270)
            dlg.show()
            self._settings_dlg = dlg

        def focus_region(self, region_name: str) -> None:
            """切换筛选至指定城区并居中视野（用于统计面板点击跳转）。"""
            if self.canvas.is_indoor_mode:
                self.combo_scene.setCurrentIndex(0)
            idx = self.combo_region.findData(region_name)
            if idx >= 0:
                self.combo_region.setCurrentIndex(idx)
            reg = next((r for r in self._meta.regions if r.name == region_name), None)
            if reg is not None and reg.points:
                cx, cy = reg.center
                self.canvas.center_on_world_xy(cx, cy, 0.45)
            else:
                pts = [m for m in self._markers if m.region == region_name and not m.indoor]
                if pts:
                    self.canvas.center_on_world_xy(
                        sum(m.x for m in pts) / len(pts),
                        sum(m.y for m in pts) / len(pts),
                        0.55,
                    )

        def open_stats_dialog(self) -> None:
            """弹出全城收集统计面板（城区 × 分类完成率矩阵，点击城区可直接筛选居中）。"""
            stats = compute_collection_stats(
                self._markers,
                self._collected,
                categories=self._meta.categories,
                regions=self._meta.regions,
            )
            dlg = QDialog(self)
            dlg.setWindowTitle("SVHP · 全城收集统计面板")
            dlg.setStyleSheet(
                "QDialog { background: #141822; color: #EFE7D4; font-size: 12px; }"
                "QTableWidget { background: #0D1018; gridline-color: #2A2F3D; color: #EFE7D4; border: 1px solid #4A4030; }"
                "QHeaderView::section { background: #1E222E; color: #F4D47A; border: 1px solid #3A3220; padding: 4px; }"
                "QProgressBar { background: #1B202C; border: 1px solid #4A4030; border-radius: 3px; text-align: center; color: #EFE7D4; }"
                "QProgressBar::chunk { background: #C8A45B; }"
            )
            vl = QVBoxLayout(dlg)
            vl.setContentsMargins(12, 12, 12, 12)
            vl.setSpacing(8)

            pct_all = int(round(100.0 * stats.total_collected / max(1, stats.total_count)))
            hdr = QLabel(f"全城总进度：{stats.total_collected} / {stats.total_count}（{pct_all}%）  ·  点击任意城区行即可筛选并居中")
            hdr.setStyleSheet("color: #F4D47A; font-weight: bold;")
            vl.addWidget(hdr)

            bar_all = QProgressBar()
            bar_all.setRange(0, max(1, stats.total_count))
            bar_all.setValue(stats.total_collected)
            bar_all.setFormat(f"{stats.total_collected}/{stats.total_count} ({pct_all}%)")
            bar_all.setFixedHeight(20)
            vl.addWidget(bar_all)

            cols = ["城区", "总进度"] + [cname for _cid, cname in stats.categories]
            tbl = QTableWidget(len(stats.rows) + 1, len(cols))
            tbl.setHorizontalHeaderLabels(cols)
            tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
            tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            tbl.verticalHeader().setVisible(False)
            tbl.setColumnWidth(0, 118)
            tbl.setColumnWidth(1, 140)
            for ci in range(2, len(cols)):
                tbl.setColumnWidth(ci, 84)

            for ri, row in enumerate(stats.rows):
                item_reg = QTableWidgetItem(row.region)
                item_reg.setData(Qt.ItemDataRole.UserRole, row.region)
                if row.collected >= row.total:
                    item_reg.setForeground(QColor(110, 232, 178))
                tbl.setItem(ri, 0, item_reg)

                pb = QProgressBar()
                pb.setRange(0, max(1, row.total))
                pb.setValue(row.collected)
                rpct = int(round(100.0 * row.collected / max(1, row.total)))
                pb.setFormat(f"{row.collected}/{row.total} ({rpct}%)")
                tbl.setCellWidget(ri, 1, pb)

                for ci, (cid, _cname) in enumerate(stats.categories, start=2):
                    cc, ct = row.by_category.get(cid, (0, 0))
                    cell = QTableWidgetItem(f"{cc}/{ct}" if ct > 0 else "—")
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if ct > 0 and cc >= ct:
                        cell.setForeground(QColor(110, 232, 178))
                    elif ct > 0 and cc > 0:
                        cell.setForeground(QColor(244, 212, 122))
                    tbl.setItem(ri, ci, cell)

            # 末行汇总
            sum_row = len(stats.rows)
            item_sum = QTableWidgetItem("全城合计")
            item_sum.setForeground(QColor(244, 212, 122))
            tbl.setItem(sum_row, 0, item_sum)
            item_sum_tot = QTableWidgetItem(f"{stats.total_collected}/{stats.total_count} ({pct_all}%)")
            item_sum_tot.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            item_sum_tot.setForeground(QColor(244, 212, 122))
            tbl.setItem(sum_row, 1, item_sum_tot)
            for ci, (cid, _cname) in enumerate(stats.categories, start=2):
                cc, ct = stats.totals_by_category.get(cid, (0, 0))
                cell = QTableWidgetItem(f"{cc}/{ct}" if ct > 0 else "—")
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                cell.setForeground(QColor(244, 212, 122))
                tbl.setItem(sum_row, ci, cell)

            def _on_row_clicked(row_idx: int, _col: int) -> None:
                it = tbl.item(row_idx, 0)
                reg_name = str(it.data(Qt.ItemDataRole.UserRole) or "") if it is not None else ""
                if reg_name:
                    self.focus_region(reg_name)

            tbl.cellClicked.connect(_on_row_clicked)
            vl.addWidget(tbl, 1)

            btn_close = QPushButton("关闭")
            btn_close.clicked.connect(dlg.close)
            vl.addWidget(btn_close, 0, Qt.AlignmentFlag.AlignRight)

            dlg.resize(max(760, 290 + 88 * len(stats.categories)), 480)
            dlg.show()
            self._stats_dlg = dlg

        def open_full_image_viewer(self) -> None:
            """弹出高清原图无损查看器（点击图片任意处或按 Esc 关闭）。"""
            if self._full_qimg is None:
                return
            if self._lightbox is not None:
                self._lightbox.close()
                self._lightbox = None
            dlg = QDialog(self)
            title = self._selected.name if self._selected is not None else "点位原图"
            dlg.setWindowTitle(f"SVHP · 原图高清预览 — {title}（点击或 Esc 关闭）")
            dlg.setStyleSheet("QDialog { background: #0B0D14; } QLabel { color: #EFE7D4; }")
            vl = QVBoxLayout(dlg)
            vl.setContentsMargins(10, 10, 10, 10)
            vl.setSpacing(6)
            img_lbl = _ClickablePreviewLabel(dlg.close)
            img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            dpr = max(1.0, float(self.devicePixelRatioF()))
            max_w = min(self._full_qimg.width(), 1200)
            max_h = min(self._full_qimg.height(), 680)
            pm = QPixmap.fromImage(
                self._full_qimg.scaled(
                    int(round(max_w * dpr)),
                    int(round(max_h * dpr)),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            pm.setDevicePixelRatio(dpr)
            img_lbl.setPixmap(pm)
            vl.addWidget(img_lbl)
            if self._selected is not None and self._selected.note:
                note_lbl = QLabel(f"备注：{self._selected.note}")
                note_lbl.setWordWrap(True)
                vl.addWidget(note_lbl)
            dlg.adjustSize()
            self._lightbox = dlg
            dlg.show()

        def _refresh_action_buttons(self) -> None:
            if self._selected is None:
                return
            is_col = self._selected.id in self._collected
            is_skip = self._selected.id in self._skipped
            self.btn_collect.setText("↺ 取消已收集" if is_col else "◇ 标为已收集")
            self.btn_skip.setText("↺ 恢复显示" if is_skip else "⏸ 暂跳过")
            self.btn_nudge_here.setEnabled(self._pose is not None and not self.canvas.is_indoor_mode)
            self.btn_restore_coord.setEnabled(self._selected.id in self._coord_overrides)

        def _nudge_selected_to_pose(self) -> None:
            if self._selected is None or self._pose is None or self.canvas.is_indoor_mode:
                return
            nx, ny = round(float(self._pose.x), 2), round(float(self._pose.y), 2)
            self._coord_overrides[self._selected.id] = (nx, ny)
            if on_coord_override is not None:
                on_coord_override(self._selected.id, (nx, ny))
            self._refresh_action_buttons()

        def _restore_selected_coord(self) -> None:
            if self._selected is None or self._selected.id not in self._coord_overrides:
                return
            self._coord_overrides.pop(self._selected.id, None)
            if on_coord_override is not None:
                on_coord_override(self._selected.id, None)
            self._refresh_action_buttons()

        def _commit_user_note(self) -> None:
            if self._selected is None:
                return
            txt = self.edit_user_note.toPlainText().strip()
            if self._user_notes.get(self._selected.id, "") == txt:
                return
            if txt:
                self._user_notes[self._selected.id] = txt
            else:
                self._user_notes.pop(self._selected.id, None)
            if on_save_note is not None:
                on_save_note(self._selected.id, txt)

        def _set_selected_as_target(self) -> None:
            if self._selected is None:
                return
            self._target_id = self._selected.id
            if on_set_target is not None:
                on_set_target(self._selected.id)
            self.canvas.set_state(self._pose, self._collected, self._target_id, self._skipped)

        def _clear_target(self) -> None:
            self._target_id = None
            if on_set_target is not None:
                on_set_target(None)
            self.canvas.set_state(self._pose, self._collected, None, self._skipped)

        def _toggle_selected_collected(self) -> None:
            if self._selected is None:
                return
            if on_toggle_collected is not None:
                on_toggle_collected(self._selected.id)

        def _toggle_selected_skip(self) -> None:
            if self._selected is None:
                return
            if on_toggle_skip is not None:
                on_toggle_skip(self._selected.id)

        def _pick_next_in_indoor_scene(self, cur_id: str) -> MapMarker | None:
            """室内模式下优先推进同层未收集点，本层清完自动跳同一场景下一未收集楼层。"""
            if self._current_scene is None or self._current_floor is None:
                return None
            cur_m = self._marker_map.get(cur_id)
            ref_xy = cur_m.indoor_xy if (cur_m is not None and cur_m.indoor_xy is not None) else (0.0, 0.0)
            # 先本层
            same_floor = [
                m for m in self._markers
                if m.indoor_scene_id == self._current_scene.id
                and m.indoor_floor_id == self._current_floor.id
                and m.id != cur_id
                and m.id not in self._collected
                and m.id not in self._skipped
                and m.indoor_xy is not None
            ]
            if same_floor:
                same_floor.sort(key=lambda m: math.hypot(m.indoor_xy[0] - ref_xy[0], m.indoor_xy[1] - ref_xy[1]))
                return same_floor[0]
            # 本层清完，按楼层顺序找同一场景其他未收集楼层
            for fl in self._current_scene.floors:
                if fl.id == self._current_floor.id:
                    continue
                other_fl = [
                    m for m in self._markers
                    if m.indoor_scene_id == self._current_scene.id
                    and m.indoor_floor_id == fl.id
                    and m.id not in self._collected
                    and m.id not in self._skipped
                    and m.indoor_xy is not None
                ]
                if other_fl:
                    return other_fl[0]
            return None

        def _collect_selected_and_next(self) -> None:
            if self._selected is None:
                return
            cur_id = self._selected.id
            if self.canvas.is_indoor_mode:
                nxt_in = self._pick_next_in_indoor_scene(cur_id)
                if on_toggle_collected is not None and cur_id not in self._collected:
                    on_toggle_collected(cur_id)
                if nxt_in is not None:
                    self._target_id = nxt_in.id
                    if on_set_target is not None:
                        on_set_target(nxt_in.id)
                    self.focus_marker(nxt_in)
                return
            if on_collect_and_next is not None:
                on_collect_and_next(cur_id)
                if self._target_id and self._target_id != cur_id and self._target_id in self._marker_map:
                    self.focus_marker(self._marker_map[self._target_id])
                return
            if on_toggle_collected is not None and cur_id not in self._collected:
                on_toggle_collected(cur_id)
            self.focus_next_route_stop()

        def get_filtered_uncollected_markers(self) -> list[MapMarker]:
            """返回当前筛选条件下仍处于未收集状态的精确点位列表（与画布筛选保持一致）。"""
            cats, sub_ids = self._collect_filter_sets()
            if not cats:
                return []
            reg = str(self.combo_region.currentData() or "").strip()
            hide_in = self.cb_hide_indoor.isChecked()
            hide_skip = self.cb_hide_skipped.isChecked()
            out: list[MapMarker] = []
            for m in self._markers:
                if m.id in self._collected:
                    continue
                if hide_skip and m.id in self._skipped:
                    continue
                if self.canvas.is_indoor_mode:
                    if (
                        self._current_scene is None
                        or self._current_floor is None
                        or m.indoor_scene_id != self._current_scene.id
                        or m.indoor_floor_id != self._current_floor.id
                        or m.indoor_xy is None
                    ):
                        continue
                elif hide_in and m.indoor:
                    continue
                if reg and m.region != reg:
                    continue
                if m.category not in cats:
                    continue
                if sub_ids is not None and m.item_id and m.item_id not in sub_ids:
                    continue
                out.append(m)
            return out

        def describe_current_filter_scope(self) -> str:
            """生成人类可读的当前筛选范围摘要，用于批量标记二次确认提示。"""
            parts: list[str] = []
            if self.canvas.is_indoor_mode and self._current_scene is not None and self._current_floor is not None:
                parts.append(f"室内：{self._current_scene.name} · {self._current_floor.label}")
            else:
                reg = str(self.combo_region.currentData() or "").strip()
                scope_reg = f"城区：{reg}" if reg else "全部城区（地表）"
                scope_in = "不含室内/地下" if self.cb_hide_indoor.isChecked() else "含室内/地下"
                parts.append(f"{scope_reg}（{scope_in}）")

            cat_label_map = (
                {c.id: c.name for c in self._meta.categories}
                if self._meta.categories
                else dict(CATEGORY_LABELS)
            )
            all_checked = bool(self._cat_tree_items) and all(
                item.checkState(0) == Qt.CheckState.Checked for item in self._cat_tree_items.values()
            )
            if all_checked:
                parts.append("分类：全部已勾选分类")
            else:
                cat_desc: list[str] = []
                for cid, item in self._cat_tree_items.items():
                    st = item.checkState(0)
                    if st == Qt.CheckState.Unchecked:
                        continue
                    cname = cat_label_map.get(cid, cid)
                    if st == Qt.CheckState.Checked or item.childCount() == 0:
                        cat_desc.append(cname)
                    else:
                        sub_names: list[str] = []
                        for i in range(item.childCount()):
                            ch = item.child(i)
                            if ch.checkState(0) == Qt.CheckState.Checked:
                                data = ch.data(0, Qt.ItemDataRole.UserRole)
                                sid = data[1] if isinstance(data, tuple) and len(data) == 2 else ""
                                sm = self._meta.subcat_map.get(sid)
                                sub_names.append(sm.name if sm is not None else sid)
                        if len(sub_names) <= 3:
                            cat_desc.append(f"{cname}（{'、'.join(sub_names)}）")
                        else:
                            cat_desc.append(f"{cname}（{'、'.join(sub_names[:3])} 等 {len(sub_names)} 项）")
                parts.append("分类：" + (" / ".join(cat_desc) if cat_desc else "未勾选任何分类"))

            if self.cb_hide_skipped.isChecked():
                parts.append("不含暂跳过")
            return " · ".join(parts)

        def batch_collect_filtered(self, *, confirm: bool = True) -> int:
            """将当前筛选下未收集点位批量标为已收集；confirm=True 时弹出二次确认防呆框。"""
            from svhp.gui.dialogs import show_confirm, show_info

            targets = self.get_filtered_uncollected_markers()
            count = len(targets)
            if count == 0:
                self.lbl_status.setText("当前筛选条件下没有未收集点位，无需批量标记")
                if confirm:
                    show_info(
                        self,
                        "无需操作",
                        "当前筛选条件下没有未收集的点位，无需批量标记。",
                    )
                return 0
            scope = self.describe_current_filter_scope()
            if confirm:
                if not show_confirm(
                    self,
                    "确认批量标为已收集",
                    f"筛选范围：{scope}\n"
                    f"将被标记为已收集的未收集点位：共 {count} 个\n\n"
                    "此前已收集的点位不受影响，且支持随时点击「撤销上次批量」整批还原。\n"
                    "确定继续吗？",
                    ok_text=f"确认标记 ({count})",
                    cancel_text="取 消",
                    tone="question",
                    default_cancel=True,
                ):
                    return 0
            ids = [m.id for m in targets]
            if on_batch_collect is not None:
                added = int(on_batch_collect(ids))
            else:
                added = 0
            if added > 0:
                self.lbl_status.setText(f"已批量标为已收集：{added} 个点位（可点左侧「撤销上次批量」整批还原）")
            return added

        def undo_last_batch_collect(self) -> int:
            """整批撤销最近一次批量标记实际新增的点位。"""
            if on_undo_batch_collect is None or self._undo_batch_count <= 0:
                return 0
            reverted = int(on_undo_batch_collect())
            if reverted > 0:
                self.lbl_status.setText(f"已撤销上次批量标记：还原 {reverted} 个点位")
            return reverted

        def _handle_batch_collect_filtered(self) -> None:
            self.batch_collect_filtered(confirm=True)

        def _handle_undo_batch_collect(self) -> None:
            self.undo_last_batch_collect()

        def _handle_import_progress(self) -> None:
            if on_import_progress is None:
                return
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "选择要导入的进度 JSON 文件",
                "",
                "JSON 文件 (*.json);;所有文件 (*.*)",
            )
            if not chosen:
                return
            from svhp.gui.dialogs import show_choice, show_info, show_warning

            mode = show_choice(
                self,
                "选择导入模式",
                "请选择导入进度的方式：",
                choices=(
                    ("cancel", "取 消", False),
                    ("replace", "覆盖替换", False),
                    ("merge", "合并现有进度（推荐）", True),
                ),
                tone="question",
                default_key="merge",
                cancel_key="cancel",
            )
            if mode not in ("merge", "replace"):
                return
            try:
                res = on_import_progress(Path(chosen), mode)
                if len(res) >= 3:
                    added, total, notes_cnt = int(res[0]), int(res[1]), int(res[2])
                else:
                    added, total, notes_cnt = int(res[0]), int(res[1]), 0
                show_info(
                    self,
                    "导入完成",
                    _format_import_result_message(mode, added, total, notes_cnt),
                )
            except Exception as exc:  # noqa: BLE001
                show_warning(self, "导入失败", f"读取进度文件失败：{exc}")

        def _handle_export_progress(self) -> None:
            if on_export_progress is None:
                return
            from svhp.gui.dialogs import show_choice, show_info, show_warning

            fmt = show_choice(
                self,
                "选择导出格式",
                "请选择要导出的进度 JSON 格式：",
                choices=(
                    ("cancel", "取 消", False),
                    ("flat", "网页兼容扁平字典 {id: bool}", False),
                    ("svhp", "SVHP 完整备份（含跳过/备注）", True),
                ),
                tone="question",
                default_key="svhp",
                cancel_key="cancel",
            )
            if fmt == "svhp":
                default_name = "radar_progress_backup.json"
            elif fmt == "flat":
                default_name = "radar_progress_web_compat.json"
            else:
                return
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "导出进度 JSON",
                default_name,
                "JSON 文件 (*.json);;所有文件 (*.*)",
            )
            if not chosen:
                return
            try:
                on_export_progress(Path(chosen), fmt)
                show_info(self, "导出完成", f"已导出至：{chosen}")
            except Exception as exc:  # noqa: BLE001
                show_warning(self, "导出失败", f"导出进度失败：{exc}")

        def keyPressEvent(self, event) -> None:  # noqa: N802
            if event.key() == Qt.Key.Key_Escape:
                self.hide()
                return
            super().keyPressEvent(event)

    return BigMapWindow()
