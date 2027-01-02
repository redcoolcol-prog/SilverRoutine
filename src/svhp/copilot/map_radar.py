"""地图实时雷达定位引擎 MVP（纯 OpenCV + NumPy，外壳与数据彻底分离）。

设计假设（已实机验证）：
- 左上角圆形小地图随镜头旋转、中心箭头永远朝上、缩放倍率固定不变（3 自由度 (x, y, θ)）；
- SVHP 仓库与安装包绝不包含任何地图底图或点位数据，所有地图资源均由用户在设置中指定本机目录读取；
- 100% 纯只读，绝不发送任何键鼠模拟输入。
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

# 1920×1080 纯客户区左上角小地图默认占位 ROI（实机校准时可覆盖）
DEFAULT_MINIMAP_BOX: tuple[float, float, float, float] = (0.015, 0.035, 0.145, 0.265)
# 6144×4096 地表底图实机线性标定比例（2m→11m→14m 三点实测 2.90/2.94/3.07 px/m）
MAP_METERS_PER_PX: float = 0.34


def format_distance_m(dist_px: float, meters_per_px: float = MAP_METERS_PER_PX) -> str:
    """将底图像素距离换算为直观的游戏米数（<10m 保留 1 位小数，>=10m 取整）。"""
    meters = max(0.0, float(dist_px) * float(meters_per_px))
    if meters < 10.0:
        return f"{meters:.1f}m"
    return f"{int(round(meters))}m"
_NSWE_LABELS: tuple[str, ...] = ("N", "E", "S", "W")
_NSWE_TEMPLATES_CACHE: dict[int, dict[str, np.ndarray]] = {}
_NSWE_KERNELS_HALF: tuple[np.ndarray, np.ndarray] | None = None
_NSWE_DISK_CACHE: dict[int, np.ndarray] = {}
_NSWE_ANGLES_RAD = np.radians(np.arange(360, dtype=np.float32))
_NSWE_SIN_A = np.sin(_NSWE_ANGLES_RAD)
_NSWE_COS_A = np.cos(_NSWE_ANGLES_RAD)


@dataclass(frozen=True)
class RadarPose:
    """定位结果：底图像素坐标 (x, y)、朝向角 theta_deg（0°=正北/向上，顺时针为正）与置信度。"""

    x: float
    y: float
    theta_deg: float
    confidence: float
    mode: str = "reloc"  # "reloc" | "track"


@dataclass(frozen=True)
class MinimapConfig:
    """圆形小地图裁剪参数与固定缩放比 S（底图像素 / 小地图像素）。"""

    center_xy: tuple[float, float] = (0.0990, 0.1315) # 1920×1080 实机纯客户区校准圆心 (190, 142)
    radius_px: int = 112                              # 1920×1080 下裁剪正方形半边长（224×224）
    inner_mask_ratio: float = 0.22                    # 中心角色箭头掩膜半径比例（箭头会随角色转向）
    outer_mask_ratio: float = 0.72                    # 避开外圈 N/E/S/W 徽章（ring≈80~83px）与边框动态图标
    scale_ratio: float = 1.37                         # 实机校准常量 S（6144×4096 底图 / 1080p 小地图：1.374 / 1.365）
    scale_tolerance: float = 0.14                     # 相似变换尺度容差（±14%）
    use_nswe_compass: bool = True                     # 默认启用外环旋转 N/E/S/W 徽章快路径


@dataclass(frozen=True)
class SubCategoryMeta:
    """外部地图包子类定义（从 data.js 的 categories 动态读取）。"""

    id: str
    name: str
    icon_rel: str = ""
    color: str = ""
    marker_size: int = 0
    visible: bool = True


@dataclass(frozen=True)
class CategoryMeta:
    """外部地图包大类定义及其细分子类。"""

    id: str
    name: str
    icon_rel: str = ""
    items: tuple[SubCategoryMeta, ...] = ()


@dataclass(frozen=True)
class SurfaceRoute:
    """地表收集推荐路线（从 surface-routes.js 动态读取）。"""

    route_id: str
    region_name: str
    index: int
    pin_id: str
    stop_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class IndoorFloor:
    """室内/下水道楼层元数据（从 indoor-data.js 动态读取，底图按需懒加载）。"""

    id: str
    label: str
    img_rel: str
    w: int
    h: int
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class IndoorEntry:
    """室内/下水道入口在地表上的位置信息。"""

    id: str
    x: float
    y: float
    image_rel: str = ""


@dataclass(frozen=True)
class IndoorTransform:
    """地表世界坐标 (x, y) 与室内楼层坐标 (ix, iy) 之间的线性仿射映射。"""

    ax: float
    bx: float
    ay: float
    by: float

    def world_to_indoor(self, x: float, y: float) -> tuple[float, float]:
        return (self.ax * x + self.bx, self.ay * y + self.by)

    def indoor_to_world(self, ix: float, iy: float) -> tuple[float, float]:
        wx = (ix - self.bx) / self.ax if abs(self.ax) > 1e-6 else ix
        wy = (iy - self.by) / self.ay if abs(self.ay) > 1e-6 else iy
        return (wx, wy)


@dataclass(frozen=True)
class IndoorScene:
    """室内/下水道场景及其楼层列表。"""

    id: str
    name: str
    floors: tuple[IndoorFloor, ...] = ()
    entries: tuple[IndoorEntry, ...] = ()
    transform: IndoorTransform | None = None


@dataclass(frozen=True)
class RegionPolygon:
    """城区多边形边界（从 data.js 的 DEFAULT_REGIONS 动态读取，左上角原点世界坐标）。"""

    id: str
    name: str
    points: tuple[tuple[float, float], ...] = ()
    visible: bool = True

    @property
    def center(self) -> tuple[float, float]:
        if not self.points:
            return (0.0, 0.0)
        sx = sum(p[0] for p in self.points) / len(self.points)
        sy = sum(p[1] for p in self.points) / len(self.points)
        return (sx, sy)


@dataclass(frozen=True)
class QuestInfo:
    """轶闻/差事结构化任务信息（anecdote / errand 字段经 i18n-data.js 自动翻译）。"""

    role: str = ""
    entry: str = ""
    previous: str = ""
    gate: str = ""
    first: str = ""
    hint: str = ""
    steps: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    achievement: str = ""
    needed: int = 0
    reward_pending: bool = False

    @property
    def has_content(self) -> bool:
        return bool(
            self.role or self.entry or self.previous or self.gate or self.first
            or self.hint or self.steps or self.notes or self.achievement
        )


@dataclass(frozen=True)
class ExternalMapMeta:
    """外部地图包扩展元数据集合（全部按需解析，缺文件/缺字段时为空默认值）。"""

    categories: tuple[CategoryMeta, ...] = ()
    subcat_map: dict[str, SubCategoryMeta] = field(default_factory=dict)
    reward_templates: dict[str, tuple[tuple[str, int], ...]] = field(default_factory=dict)
    routes: tuple[SurfaceRoute, ...] = ()
    indoor_scenes: tuple[IndoorScene, ...] = ()
    regions: tuple[RegionPolygon, ...] = ()
    i18n_zh: dict[str, str] = field(default_factory=dict)
    pack_signature: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class MapMarker:
    """外部地图包或用户本地标注点位（仅内存数据结构，不含任何内置点位）。"""

    id: str
    name: str
    x: float
    y: float
    category: str = "point"
    image_rel: str = ""
    note: str = ""
    indoor: bool = False
    z: float | None = None
    elevation_tag: str = ""  # "" | "室内/地下" | "高处/屋顶 ↑" | "高处/楼上 ↑" | "低处/下方 ↓"
    item_id: str = ""
    item_name: str = ""
    icon_rel: str = ""
    region: str = ""
    objective: str = ""
    reward_note: str = ""
    rewards: tuple[tuple[str, int], ...] = ()
    range_box: tuple[tuple[float, float], tuple[float, float]] | None = None
    indoor_scene_id: str = ""
    indoor_floor_id: str = ""
    indoor_xy: tuple[float, float] | None = None
    full_name: str = ""
    sub_color: str = ""
    provisional: bool = False
    photo_soon: bool = False
    note_face: str = ""
    quest_info: QuestInfo | None = None


@dataclass(frozen=True)
class ExternalMapPack:
    """用户本机外部地图包路径校验结果（严禁内置/爬取第三方数据）。"""

    root_dir: Path
    main_map_path: Path | None
    floors_dir: Path | None
    html_entry: Path | None

    @property
    def is_valid(self) -> bool:
        return self.main_map_path is not None and self.main_map_path.exists()


def build_external_html_map_url(
    pack: ExternalMapPack | None,
    *,
    marker: MapMarker | None = None,
    world_xy: tuple[float, float] | None = None,
    map_height: float = 4096.0,
    zoom: float | None = 1.0,
) -> str | None:
    """构造本机离线地图包 file:// URI（严格校验目录越界，支持原生 show/open/ll/z 参数自动定位目标点）。"""
    if pack is None or pack.html_entry is None:
        return None
    try:
        base = pack.root_dir.resolve()
        html_path = pack.html_entry.resolve()
        if not html_path.is_relative_to(base) or not html_path.is_file():
            return None
        from urllib.parse import urlencode

        params: dict[str, str] = {}
        if marker is not None:
            if marker.item_id:
                params["show"] = marker.item_id
            if marker.id:
                params["open"] = marker.id
            lat = float(map_height) - float(marker.y)
            lng = float(marker.x)
            params["ll"] = f"{lat:.1f},{lng:.1f}"
            if zoom is not None:
                params["z"] = f"{float(zoom):g}"
        elif world_xy is not None:
            lat = float(map_height) - float(world_xy[1])
            lng = float(world_xy[0])
            params["ll"] = f"{lat:.1f},{lng:.1f}"
            if zoom is not None:
                params["z"] = f"{float(zoom):g}"
        uri = html_path.as_uri()
        if params:
            uri = f"{uri}?{urlencode(params)}"
        return uri
    except Exception:
        return None


def open_external_html_map(
    pack: ExternalMapPack | None,
    *,
    marker: MapMarker | None = None,
    world_xy: tuple[float, float] | None = None,
    map_height: float = 4096.0,
    zoom: float | None = 1.0,
) -> bool:
    """用系统浏览器安全打开用户本机离线地图包 index.html 并自动定位目标点（仅本地 file://，零外网请求）。"""
    uri = build_external_html_map_url(
        pack,
        marker=marker,
        world_xy=world_xy,
        map_height=map_height,
        zoom=zoom,
    )
    if not uri:
        return False
    try:
        import os
        import shutil
        import subprocess
        import webbrowser

        # Windows ShellExecute 对带 ?query 的 file:// URI 偶发截断参数；若存在 Edge/Chrome 则直传完整 URI
        if os.name == "nt" and "?" in uri:
            for exe in ("msedge.exe", "chrome.exe", "brave.exe"):
                found = shutil.which(exe)
                if not found:
                    for base_dir in (
                        os.environ.get("ProgramFiles(x86)", ""),
                        os.environ.get("ProgramFiles", ""),
                        os.environ.get("LOCALAPPDATA", ""),
                    ):
                        if not base_dir:
                            continue
                        sub = (
                            Path(base_dir) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
                            if exe == "msedge.exe"
                            else Path(base_dir) / "Google" / "Chrome" / "Application" / "chrome.exe"
                            if exe == "chrome.exe"
                            else Path(base_dir) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe"
                        )
                        if sub.is_file():
                            found = str(sub)
                            break
                if found:
                    subprocess.Popen([found, uri], close_fds=True)
                    return True
        return bool(webbrowser.open(uri))
    except Exception:
        return False


def inspect_external_map_pack(root_dir: str | Path) -> ExternalMapPack:
    """检查用户自行下载解压的本地地图目录（仅探测路径，不拷贝/内置任何文件）。

    若用户误选了 `assets/` 子目录且父目录包含 `assets/map.webp`，自动溯源至父目录。
    """
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return ExternalMapPack(root, None, None, None)
    if root.name.lower() == "assets" and (root / "map.webp").exists() and (root.parent / "data.js").exists():
        root = root.parent
    main_map = root / "assets" / "map.webp"
    if not main_map.exists():
        alt = root / "map.webp"
        main_map = alt if alt.exists() else None
    floors_dir = root / "assets" / "floors"
    if not floors_dir.is_dir():
        floors_dir = None
    html_entry = root / "index.html"
    if not html_entry.exists():
        html_entry = None
    return ExternalMapPack(root, main_map, floors_dir, html_entry)


def load_world_map_bgr(map_path: Path) -> np.ndarray:
    """优先使用 OpenCV 原生解码外部地图底图（更快、零多余内存拷贝），失败自动回退 Pillow。"""
    try:
        raw = np.fromfile(str(map_path), dtype=np.uint8)
        if raw.size > 0:
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                return bgr
    except Exception:
        pass
    from PIL import Image

    with Image.open(map_path) as im:
        rgb = np.array(im.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_indoor_floor_bgr(
    floor_path: Path,
    *,
    bg_bgr: tuple[int, int, int] = (20, 20, 20),
) -> np.ndarray | None:
    """安全加载室内/下水道楼层底图并正确合成 RGBA 透明背景，避免透明区脏白/浅灰底干扰渲染与匹配。"""
    arr: np.ndarray | None = None
    try:
        raw = np.fromfile(str(floor_path), dtype=np.uint8)
        if raw.size > 0:
            arr = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    except Exception:
        arr = None
    if arr is None or arr.size == 0:
        try:
            from PIL import Image

            with Image.open(floor_path) as im:
                rgba = np.array(im.convert("RGBA"))
            arr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        except Exception:
            return None

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 3:
        return np.ascontiguousarray(arr)
    if arr.shape[2] >= 4:
        # 整数 uint16 混合，避免 3072×3072×3 float32 大内存分配与耗时拷贝
        a = arr[:, :, 3:4].astype(np.uint16)
        inv_a = 255 - a
        fg = arr[:, :, :3].astype(np.uint16)
        bg = np.array(bg_bgr, dtype=np.uint16).reshape(1, 1, 3)
        comp = ((fg * a + bg * inv_a + 127) // 255).astype(np.uint8)
        return np.ascontiguousarray(comp)
    return None


def load_indoor_floor_gray(
    floor_path: Path,
    *,
    bg_val: int = 20,
) -> np.ndarray | None:
    """极速加载室内/下水道楼层单通道灰度底图（整数 Alpha 合成，供定位器建索引使用）。"""
    arr: np.ndarray | None = None
    try:
        raw = np.fromfile(str(floor_path), dtype=np.uint8)
        if raw.size > 0:
            arr = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    except Exception:
        arr = None
    if arr is None or arr.size == 0:
        bgr = load_indoor_floor_bgr(floor_path, bg_bgr=(bg_val, bg_val, bg_val))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr is not None else None
    if arr.ndim == 2:
        return np.ascontiguousarray(arr)
    if arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    a = arr[:, :, 3].astype(np.uint16)
    out = ((gray.astype(np.uint16) * a + np.uint16(bg_val) * (255 - a) + 127) // 255).astype(np.uint8)
    return np.ascontiguousarray(out)


def load_indoor_floor_rgb(
    floor_path: Path,
    *,
    bg_rgb: tuple[int, int, int] = (14, 17, 26),
) -> np.ndarray | None:
    """加载已合成深色背景的室内/下水道楼层 RGB 数组（供 Qt 渲染复用）。"""
    bgr = load_indoor_floor_bgr(floor_path, bg_bgr=(bg_rgb[2], bg_rgb[1], bg_rgb[0]))
    if bgr is None:
        return None
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _extract_balanced_json(txt: str, start: int):
    """从指定 '[' 或 '{' 起始位置按括号平衡提取并反序列化 JSON 值。"""
    if start < 0 or start >= len(txt):
        return None
    open_ch = txt[start]
    if open_ch not in ("[", "{"):
        return None
    close_ch = "]" if open_ch == "[" else "}"
    depth = 0
    in_str = False
    escape = False
    end = -1
    for i in range(start, len(txt)):
        ch = txt[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
    if end <= start:
        return None
    try:
        return json.loads(txt[start:end])
    except Exception:
        return None


def _extract_js_json_var(txt: str, var_name: str):
    """用括号平衡从本地 JS 文件中提取 const/let/var 或 window.XXX 声明的 JSON 数组或对象。"""
    if var_name.startswith("window."):
        pattern = rf"{re.escape(var_name)}\s*=\s*([\[\{{])"
    else:
        pattern = rf"(?:const|let|var)\s+{re.escape(var_name)}\s*=\s*([\[\{{])"
    m = re.search(pattern, txt)
    if not m:
        return None
    return _extract_balanced_json(txt, m.start(1))


def _extract_markers_data(txt: str) -> list[dict] | None:
    """提取 data.js 中的 markersData，同时兼容：
    1) v1.0.0~v1.0.2 直接 JSON 数组格式：`const markersData = [{...}, ...];`
    2) v1.0.3+ 列式压缩表 IIFE 格式：`const markersData = ((tables) => { ... })([[fields, columns, records], ...]);`
    """
    direct = _extract_js_json_var(txt, "markersData")
    if isinstance(direct, list):
        return direct

    m = re.search(
        r"(?:const|let|var)\s+markersData\s*=\s*\(\s*(?:\([^)]*\)\s*=>|function\s*\([^)]*\))[\s\S]*?\)\s*\(\s*(\[)",
        txt,
    )
    if not m:
        return None
    tables = _extract_balanced_json(txt, m.start(1))
    if not isinstance(tables, list):
        return None

    ordered: dict[int, dict] = {}
    fallback_items: list[dict] = []
    for table in tables:
        if not isinstance(table, list) or len(table) < 3:
            continue
        fields, columns, records = table[0], table[1], table[2]
        if not (isinstance(fields, list) and isinstance(columns, list) and isinstance(records, list)):
            continue
        if len(fields) != len(columns):
            continue
        col_indices: list[int] = []
        valid_cols = True
        for c in columns:
            if not isinstance(c, int) or c < 0:
                valid_cols = False
                break
            col_indices.append(c)
        if not valid_cols:
            continue
        for row in records:
            if not isinstance(row, list) or not row:
                continue
            point: dict = {}
            for field_name, col_idx in zip(fields, col_indices):
                if isinstance(field_name, str) and col_idx < len(row):
                    point[field_name] = row[col_idx]
            if not point:
                continue
            row_idx = row[0]
            if isinstance(row_idx, int) and row_idx >= 0:
                ordered[row_idx] = point
            else:
                fallback_items.append(point)

    if not ordered and not fallback_items:
        return None
    out = [ordered[k] for k in sorted(ordered)]
    out.extend(fallback_items)
    return out


def _parse_reward_pairs(raw_rewards) -> tuple[tuple[str, int], ...]:
    """将外部地图包 rewards 列表安全解析为 ((名称, 数量), ...) 元组。"""
    if not isinstance(raw_rewards, list):
        return ()
    out: list[tuple[str, int]] = []
    for entry in raw_rewards:
        if not isinstance(entry, dict):
            continue
        rname = str(entry.get("name") or "").strip()
        if not rname:
            continue
        try:
            rcnt = int(entry.get("count", 1))
        except (TypeError, ValueError):
            rcnt = 1
        out.append((rname, max(0, rcnt)))
    return tuple(out)


def _parse_reward_templates(txt: str) -> dict[str, tuple[tuple[str, int], ...]]:
    """从 data.js 提取 REWARD_TEMPLATES 映射，用于缺失 rewards 字段时的兜底展示。"""
    raw = _extract_js_json_var(txt, "REWARD_TEMPLATES")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, tuple[tuple[str, int], ...]] = {}
    for k, v in raw.items():
        key = str(k or "").strip()
        if not key:
            continue
        pairs = _parse_reward_pairs(v)
        if pairs:
            out[key] = pairs
    return out


def _parse_categories_meta(txt: str) -> tuple[tuple[CategoryMeta, ...], dict[str, SubCategoryMeta]]:
    """从 data.js 的 categories 变量解析大类与全部细分子类元数据。"""
    raw = _extract_js_json_var(txt, "categories")
    if not isinstance(raw, list):
        return (), {}
    cats: list[CategoryMeta] = []
    sub_map: dict[str, SubCategoryMeta] = {}
    for c in raw:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "").strip()
        if not cid:
            continue
        cname = str(c.get("name") or cid).strip()
        cicon = str(c.get("icon") or "").strip()
        items_out: list[SubCategoryMeta] = []
        raw_items = c.get("items")
        if isinstance(raw_items, list):
            for it in raw_items:
                if not isinstance(it, dict):
                    continue
                iid = str(it.get("id") or "").strip()
                if not iid:
                    continue
                try:
                    msize = int(it.get("markerSize") or 0)
                except (TypeError, ValueError):
                    msize = 0
                sm = SubCategoryMeta(
                    id=iid,
                    name=str(it.get("name") or iid).strip(),
                    icon_rel=str(it.get("icon") or "").strip(),
                    color=str(it.get("color") or "").strip(),
                    marker_size=msize,
                    visible=bool(it.get("visible", True)),
                )
                items_out.append(sm)
                sub_map[iid] = sm
        cats.append(CategoryMeta(id=cid, name=cname, icon_rel=cicon, items=tuple(items_out)))
    return tuple(cats), sub_map


def _parse_range_box(raw_range, map_height: float) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """将 Leaflet [lat, lng] 对角点列表转换为左上角原点世界坐标矩形 ((x0, y0), (x1, y1))。"""
    if not isinstance(raw_range, (list, tuple)) or len(raw_range) < 2:
        return None
    p0, p1 = raw_range[0], raw_range[1]
    if not (isinstance(p0, (list, tuple)) and len(p0) >= 2 and isinstance(p1, (list, tuple)) and len(p1) >= 2):
        return None
    try:
        lat0, lng0 = float(p0[0]), float(p0[1])
        lat1, lng1 = float(p1[0]), float(p1[1])
    except (TypeError, ValueError):
        return None
    y0, y1 = map_height - lat0, map_height - lat1
    return (min(lng0, lng1), min(y0, y1)), (max(lng0, lng1), max(y0, y1))


def _load_surface_routes_raw(root_dir: Path) -> dict | None:
    rp = root_dir / "surface-routes.js"
    if not rp.exists():
        return None
    try:
        routes = _extract_js_json_var(rp.read_text(encoding="utf-8", errors="ignore"), "SURFACE_ROUTES")
    except Exception:
        return None
    return routes if isinstance(routes, dict) else None


def _extract_surface_z_map_from_raw(routes: dict | None) -> dict[str, float]:
    if not isinstance(routes, dict):
        return {}
    z_map: dict[str, float] = {}
    for rlist in routes.values():
        if not isinstance(rlist, list):
            continue
        for r in rlist:
            if not isinstance(r, dict):
                continue
            pin = str(r.get("pin") or "").strip()
            if pin and r.get("z") is not None:
                try:
                    z_map[pin] = float(r["z"])
                except (TypeError, ValueError):
                    pass
            for stop in r.get("stops", ()):
                if isinstance(stop, (list, tuple)) and len(stop) >= 2:
                    sid = str(stop[0] or "").strip()
                    if sid:
                        try:
                            z_map[sid] = float(stop[1])
                        except (TypeError, ValueError):
                            pass
    return z_map


def _load_surface_z_map(root_dir: Path) -> dict[str, float]:
    """按需从用户本机 surface-routes.js 提取点位 3D 高度 z 映射（用于高处/低处立体提示）。"""
    return _extract_surface_z_map_from_raw(_load_surface_routes_raw(root_dir))


def _parse_surface_routes_from_raw(
    routes: dict | None,
    valid_marker_ids: set[str] | None = None,
) -> list[SurfaceRoute]:
    if not isinstance(routes, dict):
        return []
    out: list[SurfaceRoute] = []
    for region_name, rlist in routes.items():
        rname = str(region_name or "").strip()
        if not rname or not isinstance(rlist, list):
            continue
        for idx, r in enumerate(rlist, start=1):
            if not isinstance(r, dict):
                continue
            pin_id = str(r.get("pin") or "").strip()
            stops_out: list[str] = []
            seen: set[str] = set()
            for stop in r.get("stops", ()):
                sid = ""
                if isinstance(stop, (list, tuple)) and stop:
                    sid = str(stop[0] or "").strip()
                elif isinstance(stop, str):
                    sid = stop.strip()
                if not sid or sid in seen:
                    continue
                if valid_marker_ids is not None and sid not in valid_marker_ids:
                    continue
                seen.add(sid)
                stops_out.append(sid)
            if not stops_out and not pin_id:
                continue
            out.append(
                SurfaceRoute(
                    route_id=f"{rname}#{idx}",
                    region_name=rname,
                    index=idx,
                    pin_id=pin_id,
                    stop_ids=tuple(stops_out),
                )
            )
    return out


def load_external_routes(pack: ExternalMapPack, valid_marker_ids: set[str] | None = None) -> list[SurfaceRoute]:
    """从外部地图包 surface-routes.js 解析地表收集路线（按城区组织，过滤无效点位 ID）。"""
    data_dir = pack.root_dir
    if not (data_dir / "surface-routes.js").exists() and (data_dir.parent / "surface-routes.js").exists():
        data_dir = data_dir.parent
    return _parse_surface_routes_from_raw(_load_surface_routes_raw(data_dir), valid_marker_ids)


def default_enabled_filters(meta: ExternalMapMeta) -> tuple[set[str], set[str] | None]:
    """根据外部地图包 categories.items[].visible 生成默认勾选的 (大类集合, 子类集合)。

    严格遵循外部地图包默认显隐（如默认隐藏坊间流言 / 市民差事 / 轶闻任务），
    同时默认关闭采集物（gather）减少跑图噪音，玩家可随时在 F9 左侧树勾回。
    """
    if not meta.categories:
        return {"chest", "explore", "collect"}, None
    enabled_cats: set[str] = set()
    enabled_items: set[str] = set()
    has_items = False
    for cat in meta.categories:
        if cat.items:
            has_items = True
            cat_on = False
            for sub in cat.items:
                if bool(sub.visible) and cat.id != "gather":
                    enabled_items.add(sub.id)
                    cat_on = True
            if cat_on:
                enabled_cats.add(cat.id)
        elif cat.id not in ("gather", "errand", "anecdote"):
            enabled_cats.add(cat.id)
    return enabled_cats, (enabled_items if has_items else None)


def resolve_pack_asset_path(pack: ExternalMapPack | None, rel_path: str) -> Path | None:
    """安全解析外部地图包中的任意相对资源路径（严格校验不越出 pack.root_dir）。"""
    if pack is None or not rel_path:
        return None
    rel = str(rel_path).replace("\\", "/").lstrip("/")
    if rel.startswith("./"):
        rel = rel[2:]
    if not rel:
        return None
    try:
        base = pack.root_dir.resolve()
        candidate = (base / rel).resolve()
        if not candidate.is_relative_to(base):
            return None
        return candidate if candidate.is_file() else None
    except Exception:
        return None


def load_indoor_scenes(pack: ExternalMapPack, map_height: int = 4096) -> list[IndoorScene]:
    """从外部地图包 indoor-data.js 解析室内/下水道场景与楼层元数据（所有楼层路径均做越界校验）。"""
    indoor_js = pack.root_dir / "indoor-data.js"
    if not indoor_js.exists() and (pack.root_dir.parent / "indoor-data.js").exists():
        indoor_js = pack.root_dir.parent / "indoor-data.js"
    if not indoor_js.exists():
        return []
    try:
        txt = indoor_js.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    raw = _extract_js_json_var(txt, "window.INDOOR")
    if not isinstance(raw, dict):
        return []
    mh = float(map_height)
    scenes: list[IndoorScene] = []
    for sc in raw.get("scenes", ()):
        if not isinstance(sc, dict):
            continue
        sid = str(sc.get("id") or "").strip()
        if not sid:
            continue
        sname = str(sc.get("name") or sid).strip()
        floors: list[IndoorFloor] = []
        for fl in sc.get("floors", ()):
            if not isinstance(fl, dict):
                continue
            fid = str(fl.get("id") or "").strip()
            img_rel = str(fl.get("img") or "").strip()
            if not fid:
                continue
            # 若存在 img_rel 则校验其不越界；若文件缺失或越界则置空路径优雅降级
            safe_rel = img_rel if (img_rel and _is_rel_path_safe(pack.root_dir, img_rel)) else ""
            try:
                fw = int(fl.get("w") or 0)
                fh = int(fl.get("h") or 0)
            except (TypeError, ValueError):
                fw, fh = 0, 0
            raw_box = fl.get("box")
            if isinstance(raw_box, (list, tuple)) and len(raw_box) >= 4:
                try:
                    box = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
                except (TypeError, ValueError):
                    box = (0.0, 0.0, float(fw), float(fh))
            else:
                box = (0.0, 0.0, float(fw), float(fh))
            floors.append(
                IndoorFloor(
                    id=fid,
                    label=str(fl.get("label") or fid).strip(),
                    img_rel=safe_rel,
                    w=fw,
                    h=fh,
                    box=box,
                )
            )
        entries: list[IndoorEntry] = []
        for en in sc.get("entries", ()):
            if not isinstance(en, dict):
                continue
            eid = str(en.get("id") or "").strip()
            pos = en.get("pos")
            if not eid or not isinstance(pos, (list, tuple)) or len(pos) < 2:
                continue
            try:
                lat, lng = float(pos[0]), float(pos[1])
            except (TypeError, ValueError):
                continue
            e_img = str(en.get("img") or "").strip()
            safe_e_img = e_img if (e_img and _is_rel_path_safe(pack.root_dir, e_img)) else ""
            entries.append(IndoorEntry(id=eid, x=lng, y=mh - lat, image_rel=safe_e_img))
        scenes.append(IndoorScene(id=sid, name=sname, floors=tuple(floors), entries=tuple(entries)))
    return scenes


def _is_rel_path_safe(root_dir: Path, rel_path: str) -> bool:
    """仅校验相对路径规范化后不越出 root_dir（不要求目标文件必须存在，用于元数据解析阶段）。"""
    rel = str(rel_path).replace("\\", "/").lstrip("/")
    if rel.startswith("./"):
        rel = rel[2:]
    if not rel:
        return False
    try:
        base = root_dir.resolve()
        candidate = (base / rel).resolve()
        return candidate.is_relative_to(base)
    except Exception:
        return False


def _resolve_data_js(pack: ExternalMapPack) -> Path | None:
    data_js = pack.root_dir / "data.js"
    if not data_js.exists() and (pack.root_dir.parent / "data.js").exists():
        data_js = pack.root_dir.parent / "data.js"
    return data_js if data_js.exists() else None


def compute_pack_signature(pack: ExternalMapPack | None) -> tuple[tuple[str, int, int], ...]:
    """计算外部地图包关键文件的 (文件名, 大小, mtime_ns) 指纹，用于检测离线地图包更新。"""
    if pack is None:
        return ()
    sig: list[tuple[str, int, int]] = []
    for name in ("data.js", "surface-routes.js", "indoor-data.js", "i18n-data.js", "assets/map.webp"):
        p = pack.root_dir / name
        if p.is_file():
            try:
                st = p.stat()
                sig.append((name, int(st.st_size), int(st.st_mtime_ns)))
            except OSError:
                continue
    return tuple(sig)


def _load_i18n_zh(root_dir: Path) -> dict[str, str]:
    """按需从外部地图包 i18n-data.js 提取中文词典（缺失/损坏优雅降级）。"""
    ip = root_dir / "i18n-data.js"
    if not ip.exists():
        return {}
    try:
        txt = ip.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return {}
    raw = _extract_js_json_var(txt, "window.I18N")
    if not isinstance(raw, dict):
        return {}
    zh = raw.get("zh") or raw.get("zh-CN")
    if not isinstance(zh, dict):
        return {}
    return {str(k): str(v) for k, v in zh.items() if isinstance(k, str) and isinstance(v, str)}


def _tr_i18n(val: str, i18n_zh: dict[str, str]) -> str:
    """若 val 是 i18n 键则返回对应中文译文，否则原样返回（未来新版本未知键安全透传）。"""
    s = str(val or "").strip()
    if not s or not i18n_zh:
        return s
    return i18n_zh.get(s, s)


def _parse_regions(txt: str, map_height: float) -> tuple[RegionPolygon, ...]:
    """从 data.js 解析 DEFAULT_REGIONS 城区多边形边界并转为左上角原点世界坐标。"""
    raw = _extract_js_json_var(txt, "DEFAULT_REGIONS")
    if not isinstance(raw, list):
        return ()
    out: list[RegionPolygon] = []
    for r in raw:
        if not isinstance(r, dict):
            continue
        rid = str(r.get("id") or "").strip()
        rname = str(r.get("name") or rid).strip()
        raw_pts = r.get("points")
        if not rname or not isinstance(raw_pts, list) or len(raw_pts) < 3:
            continue
        pts: list[tuple[float, float]] = []
        for p in raw_pts:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    lat, lng = float(p[0]), float(p[1])
                    pts.append((lng, map_height - lat))
                except (TypeError, ValueError):
                    continue
        if len(pts) >= 3:
            out.append(RegionPolygon(id=rid or rname, name=rname, points=tuple(pts), visible=bool(r.get("visible", True))))
    return tuple(out)


def _point_in_polygon(x: float, y: float, poly: tuple[tuple[float, float], ...]) -> bool:
    """标准射线法判断点 (x, y) 是否在多边形 poly 内部。"""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _find_region_for_point(
    x: float,
    y: float,
    regions: tuple[RegionPolygon, ...],
    bboxes: list[tuple[float, float, float, float]],
) -> str:
    for reg, (x0, y0, x1, y1) in zip(regions, bboxes):
        if x0 <= x <= x1 and y0 <= y <= y1 and _point_in_polygon(x, y, reg.points):
            return reg.name
    return ""


def _parse_quest_info(item: dict, i18n_zh: dict[str, str]) -> QuestInfo | None:
    """从 anecdote 或 errand 字段解析结构化任务情报并自动经 i18n 翻译。"""
    raw = item.get("anecdote")
    if not isinstance(raw, dict):
        raw = item.get("errand")
    if not isinstance(raw, dict):
        return None
    steps_raw = raw.get("steps")
    steps = tuple(
        _tr_i18n(s, i18n_zh)
        for s in (steps_raw if isinstance(steps_raw, list) else ())
        if str(s or "").strip()
    )
    notes_raw = raw.get("notes")
    notes = tuple(
        _tr_i18n(n, i18n_zh)
        for n in (notes_raw if isinstance(notes_raw, list) else ())
        if str(n or "").strip()
    )
    try:
        needed = int(raw.get("needed") or 0)
    except (TypeError, ValueError):
        needed = 0
    qi = QuestInfo(
        role=_tr_i18n(raw.get("role", ""), i18n_zh),
        entry=_tr_i18n(raw.get("entry", ""), i18n_zh),
        previous=_tr_i18n(raw.get("previous", ""), i18n_zh),
        gate=_tr_i18n(raw.get("gate", ""), i18n_zh),
        first=_tr_i18n(raw.get("first", ""), i18n_zh),
        hint=_tr_i18n(raw.get("hint", ""), i18n_zh),
        steps=steps,
        notes=notes,
        achievement=_tr_i18n(raw.get("achievement", ""), i18n_zh),
        needed=max(0, needed),
        reward_pending=bool(raw.get("rewardPending", False)),
    )
    return qi if qi.has_content else None


def _fit_indoor_transforms(
    scenes: list[IndoorScene],
    markers: Sequence[MapMarker],
) -> tuple[IndoorScene, ...]:
    """用每个场景内已有 (world x,y) 与 indoor_xy 的点位自动拟合线性映射（零硬编码，自动适配新版场景）。"""
    out: list[IndoorScene] = []
    for sc in scenes:
        pairs = [
            (m.x, m.y, m.indoor_xy[0], m.indoor_xy[1])
            for m in markers
            if m.indoor_scene_id == sc.id and m.indoor_xy is not None
        ]
        tr: IndoorTransform | None = None
        if len(pairs) >= 2:
            wx = np.array([p[0] for p in pairs], dtype=np.float64)
            wy = np.array([p[1] for p in pairs], dtype=np.float64)
            ix = np.array([p[2] for p in pairs], dtype=np.float64)
            iy = np.array([p[3] for p in pairs], dtype=np.float64)
            if float(np.ptp(wx)) > 1.0 and float(np.ptp(wy)) > 1.0:
                ax, bx = np.polyfit(wx, ix, 1)
                ay, by = np.polyfit(wy, iy, 1)
                if 0.2 <= abs(ax) <= 10.0 and 0.2 <= abs(ay) <= 10.0:
                    tr = IndoorTransform(ax=float(ax), bx=float(bx), ay=float(ay), by=float(by))
        out.append(IndoorScene(id=sc.id, name=sc.name, floors=sc.floors, entries=sc.entries, transform=tr))
    return tuple(out)


def pick_nearby_indoor_entry(
    pose: RadarPose | None,
    scenes: Sequence[IndoorScene],
    markers: Sequence[MapMarker],
    collected_ids: set[str],
    *,
    skipped_ids: set[str] | None = None,
    threshold_px: float = 75.0,
) -> tuple[IndoorScene, IndoorEntry, float, int] | None:
    """选择玩家附近阈值内且仍有未收集点位的室内/下水道入口。

    返回 (scene, entry, dist_px, remaining_count)。
    """
    if pose is None or not scenes or threshold_px <= 0:
        return None
    skip = skipped_ids or set()
    rem_by_scene: dict[str, int] = {}
    for m in markers:
        if m.indoor_scene_id and m.id not in collected_ids and m.id not in skip:
            rem_by_scene[m.indoor_scene_id] = rem_by_scene.get(m.indoor_scene_id, 0) + 1
    best: tuple[float, IndoorScene, IndoorEntry, int] | None = None
    for sc in scenes:
        rem = rem_by_scene.get(sc.id, 0)
        if rem <= 0:
            continue
        for en in sc.entries:
            dx = en.x - pose.x
            dy = en.y - pose.y
            if abs(dx) > threshold_px or abs(dy) > threshold_px:
                continue
            d = math.hypot(dx, dy)
            if d <= threshold_px and (best is None or d < best[0]):
                best = (d, sc, en, rem)
    return (best[1], best[2], best[0], best[3]) if best is not None else None


def find_nearest_indoor_scene_by_entry(
    pose: RadarPose | None,
    scenes: Sequence[IndoorScene],
    *,
    threshold_px: float = 160.0,
) -> tuple[IndoorScene, IndoorEntry, float] | None:
    """按入口世界坐标寻找距离玩家最近的室内/下水道场景（不限是否仍有未收集点，用于自动切入室内定位）。"""
    if pose is None or not scenes or threshold_px <= 0:
        return None
    best: tuple[float, IndoorScene, IndoorEntry] | None = None
    for sc in scenes:
        if not sc.floors:
            continue
        for en in sc.entries:
            dx = en.x - pose.x
            dy = en.y - pose.y
            if abs(dx) > threshold_px or abs(dy) > threshold_px:
                continue
            d = math.hypot(dx, dy)
            if d <= threshold_px and (best is None or d < best[0]):
                best = (d, sc, en)
    return (best[1], best[2], best[0]) if best is not None else None


def load_external_map_bundle(pack: ExternalMapPack, map_height: int) -> tuple[list[MapMarker], ExternalMapMeta]:
    """一次读取外部地图包全量元数据：点位、分类/子类、奖励模板、i18n、城区多边形、路线与室内场景。"""
    data_js = _resolve_data_js(pack)
    if data_js is None:
        return [], ExternalMapMeta()
    try:
        txt = data_js.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return [], ExternalMapMeta()
    raw_list = _extract_markers_data(txt)
    if not isinstance(raw_list, list):
        return [], ExternalMapMeta()

    categories, subcat_map = _parse_categories_meta(txt)
    reward_templates = _parse_reward_templates(txt)
    regions = _parse_regions(txt, float(map_height))
    region_bboxes = [
        (min(p[0] for p in r.points), min(p[1] for p in r.points), max(p[0] for p in r.points), max(p[1] for p in r.points))
        for r in regions
    ]
    i18n_zh = _load_i18n_zh(data_js.parent)
    raw_routes = _load_surface_routes_raw(data_js.parent)
    z_map = _extract_surface_z_map_from_raw(raw_routes)
    mh = float(map_height)

    prelim: list[dict] = []
    surface_pts: list[tuple[float, float, float]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        pos = item.get("pos")
        if not mid or not isinstance(pos, (list, tuple)) or len(pos) < 2:
            continue
        try:
            lat, lng = float(pos[0]), float(pos[1])
        except (TypeError, ValueError):
            continue
        x, y = lng, mh - lat
        raw_title = _tr_i18n(str(item.get("title") or "").strip(), i18n_zh)
        full_name = _tr_i18n(str(item.get("name") or "").strip(), i18n_zh)
        name = raw_title or full_name or mid
        cat = str(item.get("categoryId") or "point").strip()
        item_id = str(item.get("itemId") or "").strip()
        sub_meta = subcat_map.get(item_id)
        item_name = sub_meta.name if sub_meta is not None else ""
        icon_rel = sub_meta.icon_rel if (sub_meta is not None and sub_meta.icon_rel) else ""
        sub_color = sub_meta.color if sub_meta is not None else ""
        img_rel = str(item.get("image") or "").strip()
        note = _tr_i18n(str(item.get("note") or "").strip(), i18n_zh)
        region = _tr_i18n(str(item.get("region") or "").strip(), i18n_zh)
        if not region and regions:
            region = _find_region_for_point(x, y, regions, region_bboxes)
        objective = _tr_i18n(str(item.get("objective") or "").strip(), i18n_zh)
        reward_note = _tr_i18n(str(item.get("rewardNote") or "").strip(), i18n_zh)
        rewards = _parse_reward_pairs(item.get("rewards"))
        if not rewards and item_id in reward_templates:
            rewards = reward_templates[item_id]
        range_box = _parse_range_box(item.get("range"), mh)
        quest_info = _parse_quest_info(item, i18n_zh)

        raw_indoor = item.get("indoor")
        indoor_scene_id = ""
        indoor_floor_id = ""
        indoor_xy: tuple[float, float] | None = None
        if isinstance(raw_indoor, dict):
            indoor = True
            indoor_scene_id = str(raw_indoor.get("s") or "").strip()
            indoor_floor_id = str(raw_indoor.get("f") or "").strip()
            try:
                if raw_indoor.get("x") is not None and raw_indoor.get("y") is not None:
                    indoor_xy = (float(raw_indoor["x"]), float(raw_indoor["y"]))
            except (TypeError, ValueError):
                indoor_xy = None
        else:
            indoor = bool(raw_indoor) or ("下水道" in name) or ("室内" in name)

        z_val = z_map.get(mid)
        prelim.append({
            "id": mid,
            "name": name,
            "full_name": full_name if (full_name and full_name != name) else "",
            "x": x,
            "y": y,
            "category": cat,
            "image_rel": img_rel,
            "note": note,
            "indoor": indoor,
            "z": z_val,
            "item_id": item_id,
            "item_name": item_name,
            "icon_rel": icon_rel,
            "sub_color": sub_color,
            "region": region,
            "objective": objective,
            "reward_note": reward_note,
            "rewards": rewards,
            "range_box": range_box,
            "indoor_scene_id": indoor_scene_id,
            "indoor_floor_id": indoor_floor_id,
            "indoor_xy": indoor_xy,
            "provisional": bool(item.get("provisional", False)),
            "photo_soon": bool(item.get("photoSoon", False)),
            "note_face": str(item.get("noteFace") or "").strip(),
            "quest_info": quest_info,
        })
        if not indoor and z_val is not None:
            surface_pts.append((x, y, z_val))

    # 仅对有 z 的地表点构造数组，用于扣除地形坡度的稳健平面拟合（避免斜坡把二楼误标为「低处」）
    z_coords = np.array([(x, y) for x, y, _ in surface_pts], dtype=np.float64) if surface_pts else None
    z_vals = np.array([z for _, _, z in surface_pts], dtype=np.float64) if surface_pts else None

    def _estimate_surface_dz(px: float, py: float, pz: float) -> float | None:
        if z_coords is None or z_vals is None or len(z_vals) < 5:
            return None
        dists = np.hypot(z_coords[:, 0] - px, z_coords[:, 1] - py)
        mask = dists <= 360.0
        cnt = int(mask.sum())
        if cnt < 5:
            return None
        zv = z_vals[mask]
        if cnt < 8:
            # 邻域点数较少时回退到中位数（保留小样本/合成测试兼容性）
            return float(pz - float(np.median(zv)))
        dx = z_coords[mask, 0] - px
        dy = z_coords[mask, 1] - py
        design = np.column_stack([dx, dy, np.ones(cnt, dtype=np.float64)])
        weights = np.ones(cnt, dtype=np.float64)
        base_z = float(np.median(zv))
        for _ in range(3):
            coef, *_ = np.linalg.lstsq(design * weights[:, None], zv * weights, rcond=None)
            res = zv - design @ coef
            mad = float(np.median(np.abs(res))) + 150.0
            weights = 1.0 / np.maximum(1.0, np.abs(res) / (1.5 * mad))
            base_z = float(coef[2])
        return float(pz - base_z)

    # 先计算每个地表点相对于扣除坡度后的局部地面高度差 dz，再做叠层判定
    dz_list: list[float | None] = []
    for d in prelim:
        if d["indoor"] or d["z"] is None:
            dz_list.append(None)
        else:
            dz_list.append(_estimate_surface_dz(d["x"], d["y"], d["z"]))

    out: list[MapMarker] = []
    valid_ids: set[str] = set()
    for i, d in enumerate(prelim):
        x, y, indoor, z_val = d["x"], d["y"], d["indoor"], d["z"]
        dz = dz_list[i]
        tag = ""
        if indoor:
            tag = "室内/地下"
        elif d["item_id"] == "chest_sky":
            tag = "高处/屋顶 ↑"
        elif z_val is not None and dz is not None:
            if dz >= 950.0:
                tag = "高处/屋顶 ↑"
            elif dz <= -1200.0:
                tag = "低处/下方 ↓"
            elif dz >= -400.0:
                # 极近距离（<=45px）上下叠层比对：排除已判为「低处/下方 ↓」的凹坑点，避免平地误报楼上
                for j, o in enumerate(prelim):
                    if i == j or o["indoor"] or o["z"] is None:
                        continue
                    odz = dz_list[j]
                    if odz is not None and odz <= -1200.0:
                        continue
                    if abs(o["x"] - x) <= 45.0 and abs(o["y"] - y) <= 45.0:
                        if math.hypot(o["x"] - x, o["y"] - y) <= 45.0 and (z_val - o["z"]) >= 450.0:
                            tag = "高处/楼上 ↑"
                            break
        valid_ids.add(d["id"])
        out.append(MapMarker(elevation_tag=tag, **d))

    routes = tuple(_parse_surface_routes_from_raw(raw_routes, valid_ids))
    indoor_scenes = _fit_indoor_transforms(load_indoor_scenes(pack, map_height), out)
    meta = ExternalMapMeta(
        categories=categories,
        subcat_map=subcat_map,
        reward_templates=reward_templates,
        routes=routes,
        indoor_scenes=indoor_scenes,
        regions=regions,
        i18n_zh=i18n_zh,
        pack_signature=compute_pack_signature(pack),
    )
    return out, meta


def load_external_markers(pack: ExternalMapPack, map_height: int) -> list[MapMarker]:
    """运行时从用户本机外部地图包动态解析点位坐标、室内标记与 3D 高度标签（仓库不内置任何第三方数据）。

    兼容 Leaflet L.CRS.Simple 的 `markersData` 声明（pos=[lat, lng]=[y_bottom_up, x]），
    转换为图像左上角原点坐标 `(x=pos[1], y=map_height-pos[0])`。
    """
    markers, _ = load_external_map_bundle(pack, map_height)
    return markers


# ---------- 机制标签与精简寻宝提示（纯本地规则表，干净室编写） ----------
_COMBAT_ITEM_IDS: frozenset[str] = frozenset({
    "explore_boss",
    "explore_danger",
    "explore_rescue",
    "explore_nightmare",
    "explore_crisis",
    "explore_erosion",
})
_PUZZLE_ITEM_IDS: frozenset[str] = frozenset({
    "explore_grid",
    "explore_scene",
    "explore_repair",
    "explore_wallgame",
    "explore_restart",
    "explore_calibrate",
    "explore_doorlock",
})
_SEARCH_ITEM_IDS: frozenset[str] = frozenset({
    "explore_cat",
    "explore_cell",
    "explore_suspect",
    "explore_rumor",
    "explore_LostPackage",
})


def get_marker_guide_hint(marker: MapMarker) -> tuple[str, str]:
    """按 item_id 返回 (机制徽章, 一句话寻宝/解法提示)，复用 puzzle_guides 单一规则源。"""
    from svhp.copilot.puzzle_guides import get_puzzle_guide

    guide = get_puzzle_guide(marker)
    if guide is not None:
        return (guide.badge, guide.one_liner)
    return ("", "")


def get_marker_short_badge(marker: MapMarker) -> str:
    """供小雷达标题行使用的极简机制徽章（<=2 字，如 电门/电网/锁箱/强敌/高空/地下）。"""
    from svhp.copilot.puzzle_guides import get_puzzle_guide

    guide = get_puzzle_guide(marker)
    if guide is not None and guide.short_badge:
        # 宝箱本身在标题已带 ◆ 符号，普通基础宝箱若在地下则突出地下徽章
        if marker.indoor and guide.item_id == "chest_white":
            return "地下"
        return guide.short_badge
    if marker.indoor:
        return "地下"
    return ""


def resolve_marker_image_path(pack: ExternalMapPack | None, marker: MapMarker | None) -> Path | None:
    """安全解析外部地图包中的点位截图路径（严格校验不越出 pack.root_dir）。"""
    if pack is None or marker is None or not marker.image_rel:
        return None
    return resolve_pack_asset_path(pack, marker.image_rel)


def pick_preview_marker(
    pose: RadarPose | None,
    markers: Sequence[MapMarker],
    collected_ids: set[str],
    *,
    target_id: str | None = None,
    threshold_px: float = 70.0,
    hide_indoor: bool = False,
    skipped_ids: set[str] | None = None,
    enabled_cats: set[str] | None = None,
    enabled_item_ids: set[str] | None = None,
    include_explore: bool = False,
) -> tuple[MapMarker, float] | None:
    """选择靠近阈值内的点位截图预览目标：
    - 优先当前追踪目标（未收集/未跳过且带截图）；
    - 默认仅预览宝箱（include_explore=False 兼容旧调用）；
    - 当 include_explore=True 且同步筛选允许探索/解谜点位时，靠近 <=70px 的探索/解谜点也会自动预览，
      宝箱在同距离 +10px 范围内略微优先。
    """
    if pose is None or threshold_px <= 0:
        return None
    skip = skipped_ids or set()
    if target_id and target_id not in collected_ids and target_id not in skip:
        for m in markers:
            if m.id == target_id:
                d = math.hypot(m.x - pose.x, m.y - pose.y)
                if d <= threshold_px and m.image_rel:
                    return m, d
                break
    best: tuple[float, float, MapMarker] | None = None  # (score, real_dist, marker)
    for m in markers:
        if m.id in collected_ids or m.id in skip or not m.image_rel:
            continue
        if hide_indoor and m.indoor:
            continue
        if enabled_cats is not None and m.category not in enabled_cats:
            continue
        if enabled_item_ids is not None and m.item_id and m.item_id not in enabled_item_ids:
            continue
        if not include_explore and enabled_cats is None and enabled_item_ids is None and m.category != "chest":
            continue
        if include_explore and m.category not in ("chest", "explore", "collect"):
            continue
        dx = m.x - pose.x
        dy = m.y - pose.y
        if abs(dx) > threshold_px or abs(dy) > threshold_px:
            continue
        d = math.hypot(dx, dy)
        if d <= threshold_px:
            elev_penalty = 0.0
            if m.elevation_tag in ("高处/屋顶 ↑", "低处/下方 ↓"):
                elev_penalty = 32.0
            elif m.elevation_tag == "高处/楼上 ↑":
                elev_penalty = 16.0
            score = d + elev_penalty - (10.0 if m.category == "chest" else 0.0)
            if best is None or score < best[0]:
                best = (score, d, m)
    return (best[2], best[1]) if best is not None else None


# 1920×1080 中央「[F] 开启宝箱 / 拾取 / 调查」交互条（实拍校准置信度 1.000）
ROI_CHEST_INTERACT: tuple[float, float, float, float] = (0.45, 0.48, 0.68, 0.56)
# 1920×1080 中央「已获得 / 已获取」结算横幅（实拍校准：conf=0.986, center=(0.500, 0.558)）
ROI_OBTAINED_BANNER: tuple[float, float, float, float] = (0.42, 0.50, 0.58, 0.62)
OBTAINED_BANNER_WORDS: tuple[str, ...] = ("已获得", "已获取", "获得奖励")
OBTAINED_COLLECT_RADIUS_PX: float = 50.0
# 1920×1080 右侧道具拾取浮条（实拍校准：「迷失包裹」conf=1.000, 纯客户区 center≈(0.893, 0.377)）
ROI_PICKUP_TOAST: tuple[float, float, float, float] = (0.80, 0.32, 0.99, 0.56)
LOST_PACKAGE_TOAST_WORDS: tuple[str, ...] = ("迷失包裹",)
PICKUP_TOAST_COLLECT_RADIUS_PX: float = 55.0
CHEST_INTERACT_WORDS: tuple[str, ...] = ("开启宝箱", "打开宝箱", "领取宝箱", "开启", "打开")
PICKUP_INTERACT_WORDS: tuple[str, ...] = ("拾取", "收集", "领取", "拿取", "调查", "阅读", "查看", "获取", "开启", "打开")
TIER1_COLLECT_RADIUS_PX: float = 55.0
TIER2_COLLECT_RADIUS_PX: float = 40.0
TIER2_ITEM_IDS: frozenset[str] = frozenset({"explore_LostPackage", "explore_pin", "explore_rumor"})
AUTO_COLLECT_RADIUS_PX: float = TIER1_COLLECT_RADIUS_PX


def detect_lost_package_toast(frame_bgr: np.ndarray, ocr) -> bool:
    """按需极小框 OCR 检测右侧是否弹出「迷失包裹 x1」拾取浮条（纯只读）。"""
    from svhp.vision import find_text

    lines = ocr.read(frame_bgr, roi=ROI_PICKUP_TOAST)
    return find_text(lines, LOST_PACKAGE_TOAST_WORDS, min_confidence=0.78) is not None


def pick_lost_package_candidate(
    pose: RadarPose | None,
    markers: Sequence[MapMarker],
    collected_ids: set[str],
    *,
    target_id: str | None = None,
    radius_px: float = PICKUP_TOAST_COLLECT_RADIUS_PX,
    hide_indoor: bool = False,
    skipped_ids: set[str] | None = None,
    enabled_cats: set[str] | None = None,
    enabled_item_ids: set[str] | None = None,
) -> tuple[MapMarker, float] | None:
    """为右侧「迷失包裹」拾取浮条选取最近的未收集包裹点位（平层优先，跳过暂搁置点位）。"""
    if pose is None or radius_px <= 0:
        return None
    skip = skipped_ids or set()
    if target_id and target_id not in collected_ids and target_id not in skip:
        for m in markers:
            if m.id == target_id and m.item_id == "explore_LostPackage":
                if not (hide_indoor and m.indoor):
                    d = math.hypot(m.x - pose.x, m.y - pose.y)
                    if d <= radius_px:
                        return m, d
                break
    best: tuple[float, float, MapMarker] | None = None
    for m in markers:
        if m.item_id != "explore_LostPackage":
            continue
        if m.id in collected_ids or m.id in skip:
            continue
        if hide_indoor and m.indoor:
            continue
        if enabled_cats is not None and m.category not in enabled_cats:
            continue
        if enabled_item_ids is not None and m.item_id not in enabled_item_ids:
            continue
        dx = m.x - pose.x
        dy = m.y - pose.y
        if abs(dx) > radius_px or abs(dy) > radius_px:
            continue
        d = math.hypot(dx, dy)
        if d <= radius_px:
            pen = 32.0 if m.elevation_tag in ("高处/屋顶 ↑", "低处/下方 ↓") else (16.0 if m.elevation_tag == "高处/楼上 ↑" else 0.0)
            score = d + pen
            if best is None or score < best[0]:
                best = (score, d, m)
    return (best[2], best[1]) if best is not None else None


def detect_obtained_banner(frame_bgr: np.ndarray, ocr) -> bool:
    """按需极小框 OCR 检测画面中央是否弹出「已获得 / 已获取」结算横幅（纯只读）。"""
    from svhp.vision import find_text

    lines = ocr.read(frame_bgr, roi=ROI_OBTAINED_BANNER)
    return find_text(lines, OBTAINED_BANNER_WORDS, min_confidence=0.72) is not None


def pick_obtained_reward_candidate(
    pose: RadarPose | None,
    markers: Sequence[MapMarker],
    collected_ids: set[str],
    *,
    target_id: str | None = None,
    radius_px: float = OBTAINED_COLLECT_RADIUS_PX,
    hide_indoor: bool = False,
    skipped_ids: set[str] | None = None,
    enabled_cats: set[str] | None = None,
    enabled_item_ids: set[str] | None = None,
    include_chests: bool = False,
) -> tuple[MapMarker, float] | None:
    """为「已获得」结算横幅选取最近的未收集点位（平层优先，跳过暂搁置点位）。

    - 默认仅匹配 Tier 3（解谜/战斗）explore 点位；
    - include_chests=True 时同时匹配宝箱大类（覆盖密码保险箱/觅闻锁箱与播开箱过场动画弹出「已获得」的场景）。
    """
    if pose is None or radius_px <= 0:
        return None
    skip = skipped_ids or set()

    def _eligible(m: MapMarker) -> bool:
        if m.category == "explore" and get_auto_collect_tier(m) == 3:
            return True
        return bool(include_chests and m.category == "chest")

    if target_id and target_id not in collected_ids and target_id not in skip:
        for m in markers:
            if m.id == target_id and _eligible(m):
                if not (hide_indoor and m.indoor):
                    d = math.hypot(m.x - pose.x, m.y - pose.y)
                    if d <= radius_px:
                        return m, d
                break
    best: tuple[float, float, MapMarker] | None = None
    for m in markers:
        if not _eligible(m):
            continue
        if m.id in collected_ids or m.id in skip:
            continue
        if hide_indoor and m.indoor:
            continue
        if enabled_cats is not None and m.category not in enabled_cats:
            continue
        if enabled_item_ids is not None and m.item_id and m.item_id not in enabled_item_ids:
            continue
        dx = m.x - pose.x
        dy = m.y - pose.y
        if abs(dx) > radius_px or abs(dy) > radius_px:
            continue
        d = math.hypot(dx, dy)
        if d <= radius_px:
            pen = 32.0 if m.elevation_tag in ("高处/屋顶 ↑", "低处/下方 ↓") else (16.0 if m.elevation_tag == "高处/楼上 ↑" else 0.0)
            score = d + pen
            if best is None or score < best[0]:
                best = (score, d, m)
    return (best[2], best[1]) if best is not None else None


def get_auto_collect_tier(marker: MapMarker) -> int:
    """分级防误伤自动勾销等级：
    - Tier 1（宝箱大类，<=55px）：按 F 开启且交互条消失后自动勾销；
    - Tier 2（单步拾取/调查类，<=40px）：collect 大类或包裹/标记/传闻类；
    - Tier 3（战斗/多步解谜类）：永不触发按 F 自动勾销，仅保留 F10 手动勾选。
    """
    if marker.category == "chest":
        return 1
    if marker.category == "collect" or marker.item_id in TIER2_ITEM_IDS:
        return 2
    return 3


def get_interact_words_for_tier(tier: int) -> tuple[str, ...]:
    if tier == 1:
        return CHEST_INTERACT_WORDS
    if tier == 2:
        return PICKUP_INTERACT_WORDS
    return ()


def detect_interact_prompt(
    frame_bgr: np.ndarray,
    ocr,
    words: Sequence[str] = CHEST_INTERACT_WORDS,
) -> bool:
    """按需极小框 OCR 检测中央是否显示指定交互提示词（纯只读）。"""
    if not words:
        return False
    from svhp.vision import find_text

    lines = ocr.read(frame_bgr, roi=ROI_CHEST_INTERACT)
    return find_text(lines, tuple(words), min_confidence=0.70) is not None


def detect_chest_interact_prompt(frame_bgr: np.ndarray, ocr) -> bool:
    """按需极小框 OCR 检测中央是否显示「开启宝箱」交互提示（纯只读）。"""
    return detect_interact_prompt(frame_bgr, ocr, CHEST_INTERACT_WORDS)


def _marker_tier_radius(marker: MapMarker, max_radius_px: float) -> float:
    tier = get_auto_collect_tier(marker)
    if tier == 1:
        return min(max_radius_px, TIER1_COLLECT_RADIUS_PX)
    if tier == 2:
        return min(max_radius_px, TIER2_COLLECT_RADIUS_PX)
    return 0.0


def pick_auto_collect_candidate(
    pose: RadarPose | None,
    markers: Sequence[MapMarker],
    collected_ids: set[str],
    *,
    target_id: str | None = None,
    radius_px: float = AUTO_COLLECT_RADIUS_PX,
    hide_indoor: bool = False,
    skipped_ids: set[str] | None = None,
    enabled_cats: set[str] | None = None,
    enabled_item_ids: set[str] | None = None,
) -> tuple[MapMarker, float] | None:
    """选择玩家按下 F 时可自动标记的最近未收集点位（严格分级防误伤：仅 Tier 1 / Tier 2，跳过暂搁置点位）。"""
    if pose is None or radius_px <= 0:
        return None
    skip = skipped_ids or set()
    if target_id and target_id not in collected_ids and target_id not in skip:
        for m in markers:
            if m.id == target_id:
                tier_r = _marker_tier_radius(m, radius_px)
                if tier_r > 0 and not (hide_indoor and m.indoor):
                    d = math.hypot(m.x - pose.x, m.y - pose.y)
                    if d <= tier_r:
                        return m, d
                break
    best: tuple[int, float, MapMarker] | None = None  # (tier, dist, marker) 优先 Tier 1 宝箱
    for m in markers:
        if m.id in collected_ids or m.id in skip:
            continue
        if hide_indoor and m.indoor:
            continue
        if enabled_cats is not None and m.category not in enabled_cats:
            continue
        if enabled_item_ids is not None and m.item_id and m.item_id not in enabled_item_ids:
            continue
        tier_r = _marker_tier_radius(m, radius_px)
        if tier_r <= 0:
            continue
        dx = m.x - pose.x
        dy = m.y - pose.y
        if abs(dx) > tier_r or abs(dy) > tier_r:
            continue
        d = math.hypot(dx, dy)
        if d <= tier_r:
            tier = get_auto_collect_tier(m)
            score = (d - (12.0 if tier == 1 else 0.0), tier, d)
            if best is None or score < (best[1] - (12.0 if best[0] == 1 else 0.0), best[0], best[1]):
                best = (tier, d, m)
    return (best[2], best[1]) if best is not None else None


def normalize_angle_deg(angle: float) -> float:
    """归一化角度到 [-180, 180)。"""
    a = (float(angle) + 180.0) % 360.0 - 180.0
    return a


def angle_diff_deg(a: float, b: float) -> float:
    """返回两个角度的最小有符号差值（a - b），范围 [-180, 180)。"""
    return normalize_angle_deg(a - b)


_MINIMAP_DILATE_KERNEL = np.ones((5, 5), np.uint8)
_MINIMAP_RING_ANGLES = np.radians(np.arange(0, 360, 3, dtype=np.float32))
_MINIMAP_RING_SIN = np.sin(_MINIMAP_RING_ANGLES)
_MINIMAP_RING_COS = np.cos(_MINIMAP_RING_ANGLES)


@lru_cache(maxsize=16)
def _minimap_inner_mask(ph: int, pw: int) -> np.ndarray:
    cx, cy = pw * 0.5, ph * 0.5
    yy, xx = np.ogrid[:ph, :pw]
    return np.hypot(xx - cx, yy - cy) <= pw * 0.29


def is_indoor_minimap_style(
    patch_bgr: np.ndarray,
    mask: np.ndarray | None = None,
) -> bool:
    """判断小地图圆环有效区是否为「室内/下水道灰白平面图」风格（<1ms，纯 OpenCV/NumPy）。

    实机与外部底图标定分离度（使用对暗部更稳健的 RGB 色差 chroma = max-min）：
    - 常规室内/下水道平面图：chroma 中位数 <= 15，低色差像素占比 >= 0.55；
    - 含大面积半透明金黄奖励圈（如觅闻锁箱范围圈占 35%~65% 面积）的室内平面图：
      排除纯金黄光圈后，剩余非黄区域几乎为纯灰阶（chroma 中位数 <= 4.0 且 chroma <= 8 占比 >= 0.76）；
    - 地表彩色地形图（含暖棕色屋顶）：非黄区域色差中位数 5~13、纯灰占比仅 0.32~0.73，严格判 False。
    """
    if patch_bgr.ndim != 3 or min(patch_bgr.shape[:2]) < 64:
        return False
    ph, pw = patch_bgr.shape[:2]
    if mask is None:
        m = build_circular_mask(min(ph, pw), inner_ratio=0.22, outer_ratio=0.72)
        if m.shape[:2] != (ph, pw):
            m = cv2.resize(m, (pw, ph), interpolation=cv2.INTER_NEAREST)
        valid = m > 0
    else:
        valid = mask > 0
    valid_cnt = int(valid.sum())
    if valid_cnt < 64:
        return False

    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    # 剔除全黑/纯色空白画面（非真实地图）
    if float(gray[valid].std()) < 6.0:
        return False

    chroma = (
        np.max(patch_bgr, axis=2).astype(np.int16)
        - np.min(patch_bgr, axis=2).astype(np.int16)
    )
    c_vals = chroma[valid]
    if float(np.median(c_vals)) <= 15.0 and float((c_vals <= 18).mean()) >= 0.55:
        return True

    # 奖励/任务大黄圈容忍支路：半透明金黄光圈叠加在灰白室内图上时，非黄区域仍保持极纯灰阶
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    yellow = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 40) & (chroma >= 18)
    y_ratio = float((valid & yellow).sum()) / float(valid_cnt)
    if y_ratio < 0.10:
        return False
    non_y = valid & (~yellow)
    non_y_cnt = int(non_y.sum())
    if non_y_cnt >= 60:
        c_ny = chroma[non_y]
        return float(np.median(c_ny)) <= 4.0 and float((c_ny <= 8).mean()) >= 0.76
    # 极端情况：几乎整圆都被纯金黄圈覆盖，要求几乎无任何其他杂色像素
    return float(((chroma <= 18) | yellow)[valid].mean()) >= 0.96


def detint_indoor_patch(
    patch_bgr: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """室内小地图预处理：消除半透明金黄奖励圈的亮度/色偏（保留圈下白墙），仅剔除非黄实心彩色图标。

    原理：金黄光圈 (R/G 高、B 低) 对蓝色通道 B 污染极小，将黄圈内外 B 通道均值与标准差对齐后，
    可完整恢复被黄圈盖住 60%+ 面积时的白色墙体与走廊结构；同时仅从掩膜抠除非黄高色度图标（蓝传送点/红点）。
    """
    if patch_bgr.ndim != 3:
        return patch_bgr, mask
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    chroma = (
        np.max(patch_bgr, axis=2).astype(np.int16)
        - np.min(patch_bgr, axis=2).astype(np.int16)
    )
    valid = mask > 0
    valid_cnt = int(valid.sum())
    if valid_cnt < 64:
        return cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY), mask

    yellow = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 42) & (chroma >= 18)
    in_y = valid & yellow
    out_y = valid & (~yellow)
    in_y_cnt = int(in_y.sum())
    out_y_cnt = int(out_y.sum())

    if in_y_cnt >= max(40, int(valid_cnt * 0.05)):
        b_ch = patch_bgr[:, :, 0].astype(np.float32)
        if out_y_cnt >= 40:
            out_med = float(np.median(b_ch[out_y]))
            out_std = float(b_ch[out_y].std()) + 1e-4
            in_med = float(np.median(b_ch[in_y]))
            in_std = float(b_ch[in_y].std()) + 1e-4
            gain = float(np.clip(out_std / in_std, 0.7, 1.8))
            out_g = b_ch.copy()
            out_g[yellow] = (b_ch[yellow] - in_med) * gain + out_med
            gray_out = np.clip(out_g, 0.0, 255.0).astype(np.uint8)
        else:
            gray_out = patch_bgr[:, :, 0].copy()
    else:
        gray_out = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)

    # 仅剔除非黄高色度实心图标（如蓝色传送门、红点敌人），保留大黄圈区域的白墙掩膜
    non_yellow_icon = (chroma > 28) & (~yellow)
    cleaned = mask.copy()
    cleaned[non_yellow_icon] = 0
    if int((cleaned > 0).sum()) < int(valid_cnt * 0.45):
        cleaned = mask
    return gray_out, cleaned


def parse_ingame_big_map_hint(
    frame_bgr: np.ndarray,
    ocr,
    indoor_scenes: Sequence[IndoorScene],
) -> tuple[bool, IndoorScene | None, IndoorFloor | None, str]:
    """轻量只读识别游戏内按 M 打开的大地图界面，提取城区名与当前室内/下水道楼层。

    返回 (is_big_map, matched_scene, matched_floor, indoor_label)：
    - 仅先极小框 OCR 读左上角「探索度」；非大地图界面 1 次 ROI 即刻返回 (False, None, None, "")；
    - 在游戏大地图中若下方出现「下水道-地下一层」或左侧出现「地下二层」等楼层标，自动匹配到精确 IndoorScene/IndoorFloor；
    - 若出现无底图室内标签（如「环河警局-一层」），返回 (True, None, None, "环河警局-一层") 供入口锚定使用。
    """
    if frame_bgr.ndim != 3 or min(frame_bgr.shape[:2]) < 360:
        return False, None, None, ""
    tl_lines = ocr.read(frame_bgr, roi=(0.04, 0.03, 0.26, 0.17))
    tl_texts = [str(b.text or "").strip() for b in tl_lines if b.confidence >= 0.60 and str(b.text or "").strip()]
    tl_joined = " ".join(tl_texts)
    if "探索度" not in tl_joined and "探索" not in tl_joined:
        return False, None, None, ""

    bm_lines = ocr.read(frame_bgr, roi=(0.30, 0.76, 0.70, 0.91))
    bl_lines = ocr.read(frame_bgr, roi=(0.04, 0.60, 0.28, 0.88))
    bm_texts = [str(b.text or "").strip() for b in bm_lines if b.confidence >= 0.62 and str(b.text or "").strip()]
    bl_texts = [str(b.text or "").strip() for b in bl_lines if b.confidence >= 0.62 and str(b.text or "").strip()]
    floor_joined = " ".join(bm_texts + bl_texts)
    all_joined = tl_joined + " " + floor_joined

    # 匹配已知室内/下水道场景（如左上角「中心环塔」+ 下方「下水道-地下一层」）
    is_sewer = "下水道" in floor_joined or any(kw in floor_joined for kw in ("地下一层", "地下二层", "地下三层", "地下四层"))
    matched_scene: IndoorScene | None = None
    matched_floor: IndoorFloor | None = None
    if is_sewer and indoor_scenes:
        for sc in indoor_scenes:
            # 场景名通常形如「中心环塔·下水道」，按前缀城区名匹配左上角或全文本
            prefix = sc.name.split("·")[0].strip()
            if prefix and (prefix in all_joined or sc.name in all_joined):
                matched_scene = sc
                break
        if matched_scene is not None and matched_scene.floors:
            for fl in matched_scene.floors:
                if fl.label and fl.label in floor_joined:
                    matched_floor = fl
                    break
            if matched_floor is None:
                matched_floor = matched_scene.floors[0]
        return True, matched_scene, matched_floor, (" ".join(bm_texts) or " ".join(bl_texts))

    # 非下水道但有建筑楼层标签（如「环河警局-一层」「一层」「二层」）
    indoor_label = ""
    for txt in bm_texts + bl_texts:
        if any(k in txt for k in ("一层", "二层", "三层", "四层", "地下", "室内", "警局")):
            indoor_label = txt
            break
    return True, None, None, indoor_label


def _sample_ring_closure(
    dilated_mask: np.ndarray,
    cx: float,
    cy: float,
    pw: int,
    ph: int,
    ratios: tuple[float, ...] = (0.370, 0.390, 0.405, 0.412, 0.425),
) -> float:
    best = 0.0
    for rr_ratio in ratios:
        rr = pw * rr_ratio
        xs = np.round(cx + _MINIMAP_RING_SIN * rr).astype(np.int32)
        ys = np.round(cy - _MINIMAP_RING_COS * rr).astype(np.int32)
        ok = (xs >= 0) & (xs < pw) & (ys >= 0) & (ys < ph)
        if float(ok.mean()) < 0.9:
            continue
        sc = float(dilated_mask[ys[ok], xs[ok]].mean())
        if sc > best:
            best = sc
    return best


def is_minimap_patch_visible(patch_bgr: np.ndarray, *, relaxed: bool = False) -> bool:
    """对已裁剪的小地图块极速判定小地图是否存在（<2ms，零 OCR、零重复裁剪）。

    实机标定区分度：
    - 地表 HUD：5×5 膨胀金圈闭合率=1.000、圆内纹理方差>1500；
    - 室内/下水道 HUD：金圈或冷光银白亮环高闭合率 + 灰白平面图风格 + 墙体清晰边缘；
    - relaxed=True（已稳定在 HUD 跑图时的维持态检查）：放宽金环局部被特效/红标遮挡与开阔低纹理地面的门槛，
      消除跑图过程中偶发单帧掉阈值引发的浮窗闪烁；进入态（relaxed=False）仍严格拦截菜单/黑屏页。
    """
    if patch_bgr.ndim != 3 or min(patch_bgr.shape[:2]) < 64:
        return False
    ph, pw = patch_bgr.shape[:2]
    cx, cy = pw * 0.5, ph * 0.5
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    # 1. 1px 细金环 5×5 膨胀容忍 JPEG 压缩、轻微偏移与暗环境下的低饱和度金环
    gold = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 40)
        & (hsv[:, :, 1] >= 24)
        & (hsv[:, :, 2] >= 65)
    ).astype(np.uint8)
    gold_d = cv2.dilate(gold, _MINIMAP_DILATE_KERNEL)
    gold_thresh = 0.66 if relaxed else 0.72
    best_ring = _sample_ring_closure(gold_d, cx, cy, pw, ph)
    best_cx, best_cy = cx, cy
    # 若因非标准比例或窗口舍入产生 ±4px 圆心微偏，补测 4 个邻近圆心（仅在主中心未达标时触发，<0.3ms）
    if best_ring < gold_thresh:
        shift = max(3.0, pw * 0.02)
        for dx, dy in ((shift, 0.0), (-shift, 0.0), (0.0, shift), (0.0, -shift)):
            sc = _sample_ring_closure(gold_d, cx + dx, cy + dy, pw, ph)
            if sc > best_ring:
                best_ring = sc
                best_cx, best_cy = cx + dx, cy + dy
                if best_ring >= gold_thresh:
                    break

    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    # 统一在 112×112 固定基准尺度上计算拉普拉斯方差，彻底消除 720p/900p 放大与 2K/4K 缩小
    # 重采样滤波导致 224×224 高频方差暴跌 70%~80%（全分辨率段 720p~4K 保持尺度不变）
    g_ref = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA) if (ph, pw) != (112, 112) else gray
    lap = cv2.Laplacian(g_ref, cv2.CV_32F)
    inner = _minimap_inner_mask(112, 112)
    lap_var = float(lap[inner].var())
    lap_thresh = 360.0 if relaxed else 700.0

    ring_ok = best_ring >= gold_thresh
    if not ring_ok and relaxed and best_ring >= 0.55:
        # 仅当细金环显著高于内侧背景（排除大片暖金色活动/UI背景如 activity.png）时才放行局部遮挡金环
        ring_in = _sample_ring_closure(gold_d, best_cx, best_cy, pw, ph, ratios=(0.32,))
        if (best_ring - ring_in) >= 0.18:
            ring_ok = True

    if ring_ok:
        if lap_var >= lap_thresh:
            return True
        # 室内/下水道极简平面图放行：金环闭合 + 灰阶平面图风格 + 墙体/走廊清晰边缘
        indoor_ring_thresh = 0.60 if relaxed else 0.78
        if best_ring >= indoor_ring_thresh and is_indoor_minimap_style(patch_bgr):
            if lap_var >= 160.0:
                return True
            edges = cv2.Canny(g_ref, 35, 110)
            return float((edges[inner] > 0).mean()) >= 0.015
        return False

    # 2. 冷光/暗环境下水道兜底：细环在灰白墙体反光下偏银白低饱和，检查亮细边圆环高闭合率 + 室内平面图风格
    if is_indoor_minimap_style(patch_bgr):
        edge_bin = (cv2.Canny(gray, 30, 95) > 0).astype(np.uint8)
        bright_ring_px = ((hsv[:, :, 2] >= 115) & (edge_bin > 0)).astype(np.uint8)
        bright_d = cv2.dilate(bright_ring_px, _MINIMAP_DILATE_KERNEL)
        bright_thresh = 0.65 if relaxed else 0.80
        best_bright = _sample_ring_closure(bright_d, cx, cy, pw, ph)
        if best_bright < bright_thresh:
            shift = max(3.0, pw * 0.02)
            for dx, dy in ((shift, 0.0), (-shift, 0.0), (0.0, shift), (0.0, -shift)):
                sc = _sample_ring_closure(bright_d, cx + dx, cy + dy, pw, ph)
                if sc > best_bright:
                    best_bright = sc
                    if best_bright >= bright_thresh:
                        break
        if best_bright >= bright_thresh:
            if lap_var >= 160.0:
                return True
            edges112 = cv2.Canny(g_ref, 35, 110)
            return float((edges112[inner] > 0).mean()) >= 0.015
    return False


def is_minimap_visible(
    frame_bgr: np.ndarray,
    cfg: MinimapConfig = MinimapConfig(),
) -> bool:
    """极速纯视觉检测左上角圆形小地图是否真实存在（<2ms，零 OCR）。"""
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 360 or frame_bgr.shape[1] < 640:
        return False
    patch, _ = crop_minimap_circle(frame_bgr, cfg)
    return is_minimap_patch_visible(patch)


@lru_cache(maxsize=32)
def _cached_circular_mask(size: int, inner_ratio_q: int, outer_ratio_q: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    c = (size // 2, size // 2)
    r_out = max(4, int(round(size * 0.5 * (outer_ratio_q / 10000.0))))
    r_in = max(0, int(round(size * 0.5 * (inner_ratio_q / 10000.0))))
    cv2.circle(mask, c, r_out, 255, thickness=-1)
    if r_in > 0:
        cv2.circle(mask, c, r_in, 0, thickness=-1)
    mask.setflags(write=False)
    return mask


def build_circular_mask(
    size: int,
    *,
    inner_ratio: float = 0.18,
    outer_ratio: float = 0.88,
) -> np.ndarray:
    """生成圆环有效掩膜（剔除中心箭头与外圈边框/动态图标区，按参数自动缓存复用）。"""
    return _cached_circular_mask(
        int(size),
        int(round(float(inner_ratio) * 10000.0)),
        int(round(float(outer_ratio) * 10000.0)),
    )


def crop_minimap_circle(
    frame_bgr: np.ndarray,
    cfg: MinimapConfig = MinimapConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """从客户区帧裁剪正方形小地图块并返回归一化至标准尺寸的 (patch_bgr, ring_mask)。

    兼容 16:9（数学恒等）及 16:10 笔记本 / 21:9 超宽屏：按 UE ShortestSide 等比缩放规则
    `ui_scale = min(w / 1920, h / 1080)` 锚定左上角小地图，避免异形屏裁切圆心与半径错位；
    高分屏（2K/4K）下仅对裁出的小地图局部块执行缩放，避免对整张 4K 画面重采样。
    """
    h, w = frame_bgr.shape[:2]
    ui_scale = min(w / 1920.0, h / 1080.0)
    cx = int(round(cfg.center_xy[0] * 1920.0 * ui_scale))
    cy = int(round(cfg.center_xy[1] * 1080.0 * ui_scale))
    r = max(16, int(round(cfg.radius_px * ui_scale)))
    size = r * 2
    patch = np.zeros((size, size, 3), dtype=np.uint8)

    sx0, sy0 = max(0, cx - r), max(0, cy - r)
    sx1, sy1 = min(w, cx + r), min(h, cy + r)
    dx0, dy0 = sx0 - (cx - r), sy0 - (cy - r)
    dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)
    if sx1 > sx0 and sy1 > sy0:
        patch[dy0:dy1, dx0:dx1] = frame_bgr[sy0:sy1, sx0:sx1]

    target_size = max(32, int(cfg.radius_px) * 2)
    if size != target_size:
        interp = cv2.INTER_AREA if size > target_size else cv2.INTER_CUBIC
        patch = cv2.resize(patch, (target_size, target_size), interpolation=interp)
        size = target_size

    mask = build_circular_mask(size, inner_ratio=cfg.inner_mask_ratio, outer_ratio=cfg.outer_mask_ratio)
    return patch, mask


# 指北针 'N' 标角度检测快路径接口（纯 OpenCV + NumPy 识别旋转 N/E/S/W 圆环徽章）
NorthAngleDetector = Callable[[np.ndarray], float | None]


def _get_nswe_half_kernels() -> tuple[np.ndarray, np.ndarray]:
    """预缓存 1/2 缩放圆环徽章检测核（9×9 替代 17×17，全图卷积提速约 10×）。"""
    global _NSWE_KERNELS_HALF
    if _NSWE_KERNELS_HALF is None:
        k_in = np.zeros((9, 9), np.float32)
        cv2.circle(k_in, (4, 4), 3, 1.0, -1)
        k_in /= float(k_in.sum())
        k_out = np.zeros((9, 9), np.float32)
        cv2.circle(k_out, (4, 4), 4, 1.0, 1)
        k_out /= float(k_out.sum())
        _NSWE_KERNELS_HALF = (k_in, k_out)
    return _NSWE_KERNELS_HALF


def _blur_norm(img: np.ndarray, sigma: float = 0.65) -> np.ndarray:
    """轻度高斯平滑并做零均值单位方差归一化（保留 N/S/E/W 关键笔画细节并抗 JPEG 抖动）。"""
    b = cv2.GaussianBlur(img, (3, 3), sigma).astype(np.float32)
    return (b - float(b.mean())) / (float(b.std()) + 1e-6)


def _get_nswe_templates(size: int = 20) -> dict[str, np.ndarray]:
    """按需动态生成 bbox 居中、轻度平滑并零均值单位方差的 N/E/S/W 字母模板（零外部图片依赖）。"""
    cached = _NSWE_TEMPLATES_CACHE.get(size)
    if cached is not None:
        return cached
    out: dict[str, np.ndarray] = {}
    for ch in _NSWE_LABELS:
        canvas = np.zeros((44, 44), dtype=np.uint8)
        cv2.putText(canvas, ch, (6, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 255, 2, cv2.LINE_AA)
        ys, xs = np.where(canvas > 80)
        sub = canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        tpl = cv2.resize(sub, (size, size), interpolation=cv2.INTER_AREA)
        out[ch] = _blur_norm(tpl, sigma=0.65)
    _NSWE_TEMPLATES_CACHE[size] = out
    return out


def _nswe_shape_bonus(glyph_bin: np.ndarray | None) -> dict[str, float]:
    """利用字母不对称几何笔画特征强化 N/S 与 E/W 区分（抑制 180° 翻转误判）。"""
    if glyph_bin is None or glyph_bin.size == 0:
        return {"N": 0.0, "E": 0.0, "S": 0.0, "W": 0.0}
    h, w = glyph_bin.shape[:2]
    g = glyph_bin.astype(np.float32)
    # 归一化区域比例（避免亮度整体高低影响）
    l_col = float(g[:, : max(1, w // 4)].mean())
    r_col = float(g[:, w - max(1, w // 4) :].mean())
    t_row = float(g[: max(1, h // 4), :].mean())
    m_row = float(g[h // 3 : h - h // 3, :].mean())
    b_row = float(g[h - max(1, h // 4) :, :].mean())
    # N 的主对角 (\) 像素显著高于副对角 (/)；S 的上/中/下横笔饱满且右上/左下中段镂空
    tr_mid = float(g[h // 5 : h // 2, w - max(2, w // 3) :].mean())
    bl_mid = float(g[h // 2 : h - h // 5, : max(2, w // 3)].mean())
    tl_mid = float(g[h // 5 : h // 2, : max(2, w // 3)].mean())
    br_mid = float(g[h // 2 : h - h // 5, w - max(2, w // 3) :].mean())
    # 主对角 band vs 副对角 band
    yy, xx = np.indices((h, w), dtype=np.float32)
    yn = yy / max(1.0, float(h - 1))
    xn = xx / max(1.0, float(w - 1))
    main_diag = float(g[np.abs(yn - xn) <= 0.16].mean())
    anti_diag = float(g[np.abs(yn + xn - 1.0) <= 0.16].mean())

    # 关键判别项：N 偏爱高左右竖柱 + 强主对角；S 偏爱高三横 + 左下/右上缺口
    n_vs_s = (l_col + r_col - t_row - b_row) * 0.45 + (main_diag - anti_diag) * 0.80 + (tl_mid + br_mid - tr_mid - bl_mid) * 0.20
    s_vs_n = (t_row + m_row + b_row - (l_col + r_col) * 1.15) * 0.35 + (anti_diag - main_diag) * 0.35 + (tl_mid + br_mid - tr_mid - bl_mid) * 0.30
    e_bias = (l_col - r_col) * 0.45 + (t_row + m_row + b_row) * 0.15
    w_bias = (r_col - m_row * 0.6) * 0.15 + (b_row - t_row) * 0.20

    # S 在左上与右下中段像素明显多于左下与右上，额外检查水平中段缺口避免误把倒置 N/S 认反
    return {
        "N": float(np.clip(n_vs_s * 0.28, -0.18, 0.18)),
        "E": float(np.clip(e_bias * 0.22, -0.14, 0.14)),
        "S": float(np.clip(s_vs_n * 0.28, -0.18, 0.18)),
        "W": float(np.clip(w_bias * 0.22, -0.14, 0.14)),
    }


def _get_nswe_disk_kernel(k_rad: int) -> np.ndarray:
    """预缓存圆形暗底徽章匹配核（用于旋正小块内精准对齐暗底圆心）。"""
    cached = _NSWE_DISK_CACHE.get(k_rad)
    if cached is not None:
        return cached
    sz = k_rad * 2 + 1
    k = np.zeros((sz, sz), np.float32)
    cv2.circle(k, (k_rad, k_rad), k_rad, 1.0, -1)
    k /= float(k.sum())
    _NSWE_DISK_CACHE[k_rad] = k
    return k


def _extract_badge_glyph(
    gray_full: np.ndarray,
    cx: float,
    cy: float,
    ring_r: float,
    angle_deg: float,
    out_size: int = 20,
) -> tuple[np.ndarray, np.ndarray] | None:
    """裁剪并旋正徽章小块 -> 在中心 ±4px 内匹配暗底圆峰位对齐圆心 -> 提取归一化字母特征与二值图。"""
    h, w = gray_full.shape[:2]
    rad = math.radians(angle_deg)
    bx = cx + math.sin(rad) * ring_r
    by = cy - math.cos(rad) * ring_r

    half = max(10, int(round(ring_r * 0.155)))
    x0, y0 = int(round(bx)) - half, int(round(by)) - half
    x1, y1 = x0 + half * 2, y0 + half * 2
    crop = np.zeros((half * 2, half * 2), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = gray_full[sy0:sy1, sx0:sx1]

    # 旋正徽章：N 位于 +angle_deg 时需逆时针旋转 +angle_deg 回到正上方
    m = cv2.getRotationMatrix2D((half, half), angle_deg, 1.0)
    upright = cv2.warpAffine(crop, m, (half * 2, half * 2), flags=cv2.INTER_LINEAR, borderValue=0)

    # 在旋正后的小块中心 ±4px 内找暗底圆峰位（彻底抗金环反光与外侧建筑黑影）
    k_rad = max(5, int(round(ring_r * 0.095)))
    k_disk = _get_nswe_disk_kernel(k_rad)
    dresp = cv2.filter2D((upright < 75).astype(np.float32), -1, k_disk)
    sr = min(4, max(1, half - 2))
    sub_r = dresp[half - sr : half + sr + 1, half - sr : half + sr + 1]
    dy_p, dx_p = np.unravel_index(int(np.argmax(sub_r)), sub_r.shape)
    cy_u, cx_u = half - sr + int(dy_p), half - sr + int(dx_p)

    # 仅保留暗底圆核心内部字母，剔除徽章外圈亮金边
    yy, xx = np.ogrid[: half * 2, : half * 2]
    inner = np.hypot(xx - cx_u, yy - cy_u) <= max(5.0, half * 0.56)
    vals = upright[inner]
    if vals.size == 0:
        return None
    bg = float(np.percentile(vals, 25))
    hi = float(np.percentile(vals, 96))
    if hi - bg < 25.0:
        return None
    thr = bg + (hi - bg) * 0.44
    glyph = ((upright >= thr) & inner).astype(np.uint8) * 255
    ys, xs = np.where(glyph > 0)
    if ys.size < 8:
        return None
    sub = glyph[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    feat_raw = cv2.resize(sub, (out_size, out_size), interpolation=cv2.INTER_AREA)
    glyph_bin = (feat_raw >= 110).astype(np.float32)
    return _blur_norm(feat_raw, sigma=0.65), glyph_bin


def _glyph_match_score(
    glyph_pack: tuple[np.ndarray, np.ndarray] | None,
    template: np.ndarray,
    bonus: dict[str, float] | None,
    label: str,
) -> float:
    """计算归一化字母特征与模板的相关系数，叠加不对称几何判别分（-1..1.2）。"""
    if glyph_pack is None:
        return 0.0
    corr = float((glyph_pack[0] * template).mean())
    if bonus is not None:
        corr += bonus.get(label, 0.0)
    return corr


def detect_nswe_north_angle(
    patch_bgr: np.ndarray,
    *,
    center_xy: tuple[float, float] | None = None,
    ring_radius_range: tuple[float, float] = (0.31, 0.43),
    min_score_margin: float = 0.08,
) -> float | None:
    """检测小地图外环旋转 N/E/S/W 四个 90° 等距徽章，返回正北 N 的顺时针方位角 [0, 360)。

    性能优化：1/2 缩放圆环徽章响应 + 预缓存卷积核/三角表 + 局部细搜 + 字母特征早停。
    稳健性优化：20×20 清晰模板叠加 N/S 与 E/W 几何不对称判别分，消除夜晚/遮挡帧 180° 认反。
    """
    if patch_bgr.ndim != 3 or min(patch_bgr.shape[:2]) < 80:
        return None
    h, w = patch_bgr.shape[:2]
    cx, cy = (w * 0.5, h * 0.5) if center_xy is None else (float(center_xy[0]), float(center_xy[1]))

    # 一次转灰度供后续 4 徽章极速裁剪；用 2×2 block 池化降采样（保留 1px 细金环不丢失，提速约 10×）
    gray_full = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    hw, hh = w // 2, h // 2
    even_w, even_h = hw * 2, hh * 2
    hsv_full = cv2.cvtColor(patch_bgr[:even_h, :even_w], cv2.COLOR_BGR2HSV)
    dark_full = hsv_full[:, :, 2] < 85
    gold_full = (
        (hsv_full[:, :, 0] >= 12)
        & (hsv_full[:, :, 0] <= 36)
        & (hsv_full[:, :, 1] >= 35)
        & (hsv_full[:, :, 2] >= 100)
    )
    # 暗底用均值池化抗噪点，细金环用 max 池化保连续（零 resize 模糊）
    dark_f = dark_full.reshape(hh, 2, hw, 2).mean(axis=(1, 3)).astype(np.float32)
    gold_f = gold_full.reshape(hh, 2, hw, 2).max(axis=(1, 3)).astype(np.float32)
    sx_f, sy_f = 0.5, 0.5
    k_in, k_out = _get_nswe_half_kernels()
    badge_map = cv2.filter2D(dark_f, -1, k_in) * 0.65 + cv2.filter2D(gold_f, -1, k_out) * 0.55

    min_side = float(min(h, w))
    r_lo = max(24, int(round(min_side * ring_radius_range[0])))
    r_hi = min(int(min_side * 0.49), int(round(min_side * ring_radius_range[1])))
    if r_hi <= r_lo:
        return None

    # 粗搜圆环半径 r（步长 2px）与相位 phi ∈ [0, 90)（严格对齐 2×2 块中心 (cx - 0.5) * 0.5）
    cx_h, cy_h = (cx - 0.5) * sx_f, (cy - 0.5) * sy_f
    sin_a, cos_a = _NSWE_SIN_A, _NSWE_COS_A
    best_ring = (-1.0, 0.0, 0.0)  # (score, ring_r, phi_deg)
    for r in range(r_lo, r_hi + 1, 2):
        rh = r * sx_f
        xs = np.round(cx_h + sin_a * rh).astype(np.int32)
        ys = np.round(cy_h - cos_a * rh).astype(np.int32)
        ok = (xs >= 0) & (xs < hw) & (ys >= 0) & (ys < hh)
        ring_vals = np.zeros(360, dtype=np.float32)
        ring_vals[ok] = badge_map[ys[ok], xs[ok]]
        folded = ring_vals[0:90] + ring_vals[90:180] + ring_vals[180:270] + ring_vals[270:360]
        phi = int(np.argmax(folded))
        sc = float(folded[phi])
        if sc > best_ring[0]:
            best_ring = (sc, float(r), float(phi))

    best_score, ring_r, phi_deg = best_ring
    if best_score < 1.25:
        return None

    # 精细 1° 相位搜索（向量化采样 1/2 缩放 badge_map，兼具暗底+金边双峰，耗时 <0.1ms）
    rh_best = ring_r * sx_f
    xs = np.round(cx_h + sin_a * rh_best).astype(np.int32)
    ys = np.round(cy_h - cos_a * rh_best).astype(np.int32)
    ok = (xs >= 0) & (xs < hw) & (ys >= 0) & (ys < hh)
    fine_vals = np.zeros(360, dtype=np.float32)
    fine_vals[ok] = badge_map[ys[ok], xs[ok]]
    folded_fine = fine_vals[0:90] + fine_vals[90:180] + fine_vals[180:270] + fine_vals[270:360]
    # 13° 循环滑动均值平滑，直接填平字母/金环造成的 ±5° 双峰谷底，稳健锁定徽章正中心
    pad = np.concatenate([folded_fine[-6:], folded_fine, folded_fine[:6]])
    smooth90 = np.convolve(pad, np.ones(13, dtype=np.float32) / 13.0, mode="valid")
    base_i = int(round(phi_deg)) % 90
    cand_idxs = (base_i + np.arange(-12, 13)) % 90
    base_phi = float(cand_idxs[int(np.argmax(smooth90[cand_idxs]))])

    # 对 4 个徽章提取 20×20 清晰特征；主相位足够稳健时直接早停，省去冗余 ±2° warpAffine
    templates = _get_nswe_templates(20)
    best_result: tuple[float, float, float] | None = None  # (top_score, margin, north_deg)
    for dphi in (0.0, -2.0, 2.0):
        cand_phi = (base_phi + dphi) % 90.0
        glyphs = [
            _extract_badge_glyph(gray_full, cx, cy, ring_r, (cand_phi + k * 90.0) % 360.0, out_size=20)
            for k in range(4)
        ]
        bonuses = [_nswe_shape_bonus(g[1]) if g is not None else None for g in glyphs]
        mat = [
            [_glyph_match_score(glyphs[i], templates[ch], bonuses[i], ch) for ch in _NSWE_LABELS]
            for i in range(4)
        ]
        hyp_scores = sorted(
            ((sum(mat[(shift + j) % 4][j] for j in range(4)), shift) for shift in range(4)),
            key=lambda kv: -kv[0],
        )
        top_score, best_shift = hyp_scores[0]
        margin = top_score - hyp_scores[1][0]
        if best_result is None or top_score > best_result[0]:
            best_result = (top_score, margin, (cand_phi + best_shift * 90.0) % 360.0)
        if dphi == 0.0 and top_score >= 0.55 and margin >= 0.16:
            break
    if best_result is None or best_result[0] < 0.30 or best_result[1] < min_score_margin:
        return None
    return best_result[2]


def default_north_detector(patch_bgr: np.ndarray) -> float | None:
    """默认指北针快路径：识别旋转 N/E/S/W 外环徽章并直出正北方位角。"""
    return detect_nswe_north_angle(patch_bgr)


def _rotate_image_keep_size(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """绕图像中心旋转（正角度表示逆时针旋转图像，用于把旋转小地图旋回正北）。"""
    h, w = img.shape[:2]
    center = (w * 0.5, h * 0.5)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _safe_ncc(img: np.ndarray, tpl: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """溢出安全的 TM_CCOEFF_NORMED：拦截底图纯色区域除零产生的 NaN / Inf / FLT_MAX。"""
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    res[res > 1.01] = -1.0
    return res


class RadarLocalizer:
    """3 自由度 (x, y, θ) 地图实时定位器：重定位态（ORB/AKAZE + RANSAC）+ 低 CPU 局部追踪态。"""

    def __init__(
        self,
        world_map_bgr: np.ndarray,
        config: MinimapConfig = MinimapConfig(),
        *,
        feature_type: str = "orb",
        max_features: int = 4000,
        smooth_alpha: float = 0.78,
        min_reloc_inliers: int = 10,
        min_track_score: float = 0.48,
        north_detector: NorthAngleDetector | None = None,
        cache_path: Path | None = None,
        pack_signature: tuple[tuple[str, int, int], ...] = (),
    ) -> None:
        if world_map_bgr.ndim == 2:
            world_gray = world_map_bgr.copy()
        else:
            world_gray = cv2.cvtColor(world_map_bgr, cv2.COLOR_BGR2GRAY)
        self.cfg = config
        self._smooth_alpha = max(0.05, min(1.0, float(smooth_alpha)))
        self._min_reloc_inliers = max(4, int(min_reloc_inliers))
        self._min_track_score = float(min_track_score)
        if north_detector is not None:
            self._north_detector = north_detector
        elif config.use_nswe_compass:
            self._north_detector = default_north_detector
        else:
            self._north_detector = lambda _p: None
        self._last_pose: RadarPose | None = None
        # 预生成 1/2 缩放灰度图用于高速局部追踪（将每帧 track 耗时压至 ~6~10ms）
        wh, ww = world_gray.shape[:2]
        self._world_size: tuple[int, int] = (int(ww), int(wh))
        self._track_scale = 0.5 if max(wh, ww) >= 1600 else 1.0
        if self._track_scale != 1.0:
            self._world_track = cv2.resize(
                world_gray,
                (int(round(ww * self._track_scale)), int(round(wh * self._track_scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            self._world_track = world_gray
        # 预生成 ~0.16 缩放粗搜底图，用于昼夜/阴影大变 ORB 失配时的全角度金字塔 NCC 兜底
        self._coarse_scale = min(1.0, 984.0 / max(1, ww))
        if self._coarse_scale < 0.8:
            self._world_coarse = cv2.resize(
                world_gray,
                (max(64, int(round(ww * self._coarse_scale))), max(64, int(round(wh * self._coarse_scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            self._world_coarse = None

        ftype = feature_type.lower()
        if ftype == "akaze":
            self._detector = cv2.AKAZE_create()
            self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            self._detector = cv2.ORB_create(nfeatures=max_features, fastThreshold=10)
            self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self._orb_cache_hit = False
        loaded = self._try_load_feature_cache(cache_path, pack_signature, ftype, max_features, ww, wh)
        if loaded is not None:
            self._map_kp, self._map_des = loaded
            self._orb_cache_hit = True
        else:
            self._map_kp, self._map_des = self._detector.detectAndCompute(world_gray, None)
            self._try_save_feature_cache(cache_path, pack_signature, ftype, max_features, ww, wh)
        # 特征提取完成后释放原尺寸灰度底图（6144×4096 约 25MB），后续仅使用 _world_track / _world_coarse
        del world_gray
        self._last_patch_fp: np.ndarray | None = None
        self._last_mask_fp: np.ndarray | None = None
        self._deadzone_px: float = 1.0
        self._deadzone_deg: float = 1.0
        self._last_pyr_fail_t: float = 0.0
        self._pyr_cooldown_s: float = 1.5

    @property
    def orb_cache_hit(self) -> bool:
        return self._orb_cache_hit

    @staticmethod
    def _try_load_feature_cache(
        cache_path: Path | None,
        pack_signature: tuple[tuple[str, int, int], ...],
        feature_type: str,
        max_features: int,
        world_w: int,
        world_h: int,
    ) -> tuple[list[cv2.KeyPoint], np.ndarray] | None:
        """校验地图包指纹与参数后极速读取本地特征点缓存（损坏/变更自动失效）。"""
        if cache_path is None or not pack_signature or not cache_path.is_file():
            return None
        expected_meta = json.dumps(
            {
                "ft": feature_type,
                "mf": int(max_features),
                "w": int(world_w),
                "h": int(world_h),
                "sig": [list(x) for x in pack_signature],
            },
            sort_keys=True,
        )
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                if str(data["meta"].item()) != expected_meta:
                    return None
                pts = data["pt"]
                sizes = data["size"]
                angles = data["angle"]
                responses = data["response"]
                octaves = data["octave"]
                class_ids = data["class_id"]
                des = data["des"]
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) != len(des):
                return None
            kps = [
                cv2.KeyPoint(
                    float(pts[i, 0]),
                    float(pts[i, 1]),
                    float(sizes[i]),
                    float(angles[i]),
                    float(responses[i]),
                    int(octaves[i]),
                    int(class_ids[i]),
                )
                for i in range(len(pts))
            ]
            return kps, np.ascontiguousarray(des)
        except Exception:
            return None

    def _try_save_feature_cache(
        self,
        cache_path: Path | None,
        pack_signature: tuple[tuple[str, int, int], ...],
        feature_type: str,
        max_features: int,
        world_w: int,
        world_h: int,
    ) -> None:
        """原子写入本地特征缓存文件（仅当指定路径且指纹非空时生效）。"""
        if cache_path is None or not pack_signature or self._map_des is None or not self._map_kp:
            return
        meta_str = json.dumps(
            {
                "ft": feature_type,
                "mf": int(max_features),
                "w": int(world_w),
                "h": int(world_h),
                "sig": [list(x) for x in pack_signature],
            },
            sort_keys=True,
        )
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            pts = np.array([kp.pt for kp in self._map_kp], dtype=np.float32)
            sizes = np.array([kp.size for kp in self._map_kp], dtype=np.float32)
            angles = np.array([kp.angle for kp in self._map_kp], dtype=np.float32)
            responses = np.array([kp.response for kp in self._map_kp], dtype=np.float32)
            octaves = np.array([kp.octave for kp in self._map_kp], dtype=np.int32)
            class_ids = np.array([kp.class_id for kp in self._map_kp], dtype=np.int32)
            tmp_path = cache_path.with_suffix(".tmp.npz")
            with tmp_path.open("wb") as fp:
                np.savez(
                    fp,
                    meta=np.array(meta_str),
                    pt=pts,
                    size=sizes,
                    angle=angles,
                    response=responses,
                    octave=octaves,
                    class_id=class_ids,
                    des=self._map_des,
                )
            tmp_path.replace(cache_path)
        except Exception:
            pass

    @property
    def last_pose(self) -> RadarPose | None:
        return self._last_pose

    @property
    def world_shape(self) -> tuple[int, int]:
        return self._world_size

    def reset(self) -> None:
        self._last_pose = None
        self._last_patch_fp = None
        self._last_mask_fp = None

    def set_external_pose(self, pose: RadarPose | None) -> None:
        """由室内楼层定位器同步回写世界坐标，离开室内回到地表时可直接从出口附近无缝续接。"""
        self._last_pose = pose
        self._last_patch_fp = None
        self._last_mask_fp = None

    def update_heading_only(self, minimap_patch_bgr: np.ndarray) -> RadarPose | None:
        """无楼层底图大型建筑室内兜底：锚定进门前最后可靠坐标，仅通过外环指北针刷新朝向角。"""
        if self._last_pose is None or minimap_patch_bgr.ndim != 3:
            return self._last_pose
        north_angle = self._north_detector(minimap_patch_bgr)
        if north_angle is None:
            return self._last_pose
        new_theta = normalize_angle_deg(-float(north_angle))
        if abs(angle_diff_deg(new_theta, self._last_pose.theta_deg)) < self._deadzone_deg:
            return self._last_pose
        dtheta = angle_diff_deg(new_theta, self._last_pose.theta_deg)
        theta = normalize_angle_deg(self._last_pose.theta_deg + dtheta * self._smooth_alpha)
        anchored = RadarPose(
            x=self._last_pose.x,
            y=self._last_pose.y,
            theta_deg=theta,
            confidence=self._last_pose.confidence,
            mode="anchor",
        )
        self._last_pose = anchored
        return anchored

    def _compute_fp(self, gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        small_g = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        small_m = cv2.resize(mask, (48, 48), interpolation=cv2.INTER_NEAREST) > 0
        return small_g, small_m

    def _is_static_frame(self, gray: np.ndarray, mask: np.ndarray, diff_thresh: float = 0.9) -> bool:
        """若圆环有效区域灰度指纹变化极小（站着不动），直接复用上一帧实现 0 抖动 0 CPU。"""
        fp, mfp = self._compute_fp(gray, mask)
        if self._last_patch_fp is None or self._last_mask_fp is None:
            return False
        if fp.shape != self._last_patch_fp.shape or mfp.shape != self._last_mask_fp.shape:
            return False
        diff = float(np.abs(fp[mfp] - self._last_patch_fp[mfp]).mean())
        return diff < diff_thresh

    def _verify_pose_score(self, patch_gray: np.ndarray, mask: np.ndarray, pose: RadarPose) -> float:
        """用预缓存底图局部模板匹配复核任意候选位姿真实得分，绝杀低质量瞎蒙跳变。"""
        down = self._track_scale
        tpl_w = max(24, int(round(min(patch_gray.shape[:2]) * self.cfg.scale_ratio * down)))
        src_scaled = cv2.resize(patch_gray, (tpl_w, tpl_w), interpolation=cv2.INTER_AREA)
        mask_scaled = cv2.resize(mask, (tpl_w, tpl_w), interpolation=cv2.INTER_NEAREST)
        th, tw = self._world_track.shape[:2]
        pad = int(math.ceil(tpl_w * 0.5 + 14))
        cx_w, cy_w = pose.x * down, pose.y * down
        x0, y0 = max(0, int(math.floor(cx_w - pad))), max(0, int(math.floor(cy_w - pad)))
        x1, y1 = min(tw, int(math.ceil(cx_w + pad))), min(th, int(math.ceil(cy_w + pad)))
        if (x1 - x0) <= tpl_w + 1 or (y1 - y0) <= tpl_w + 1:
            return 0.0
        rot_tpl = _rotate_image_keep_size(src_scaled, -pose.theta_deg)
        res = _safe_ncc(self._world_track[y0:y1, x0:x1], rot_tpl, mask_scaled)
        return float(res.max())

    def localize(
        self,
        minimap_patch_bgr: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        allow_pyramid_fallback: bool = True,
    ) -> RadarPose | None:
        """定位已裁剪的小地图块；静止帧直出、追踪态底图仲裁、重定位态经底图复核防飞点。"""
        if minimap_patch_bgr.ndim == 2:
            gray = minimap_patch_bgr
        else:
            gray = cv2.cvtColor(minimap_patch_bgr, cv2.COLOR_BGR2GRAY)
        size = min(gray.shape[0], gray.shape[1])
        if mask is None:
            mask = build_circular_mask(size, inner_ratio=self.cfg.inner_mask_ratio, outer_ratio=self.cfg.outer_mask_ratio)

        # 0. 静止帧快速通道：站着不动时直接锁死上一帧，0ms 0 抖动
        if self._last_pose is not None and self._is_static_frame(gray, mask):
            return self._last_pose

        # 1. 追踪态快路径：先零 NSWE 开销用 prev.theta_deg 窄窗匹配（~6ms）
        #    仅当得分不足（说明用户转动镜头或骑马大位移）才按需触发指北针与扩窗搜索
        north_angle: float | None = None
        if self._last_pose is not None:
            tracked = self._track_local(gray, mask, self._last_pose, hint_theta=None, fast_only=True)
            if tracked is None:
                north_angle = self._north_detector(minimap_patch_bgr) if minimap_patch_bgr.ndim == 3 else None
                tracked = self._track_local(gray, mask, self._last_pose, hint_theta=north_angle, fast_only=False)
            if tracked is not None:
                # 死区防呼吸微抖
                if (
                    math.hypot(tracked.x - self._last_pose.x, tracked.y - self._last_pose.y) < self._deadzone_px
                    and abs(angle_diff_deg(tracked.theta_deg, self._last_pose.theta_deg)) < self._deadzone_deg
                ):
                    self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
                    return self._last_pose
                smoothed = self._smooth_pose(
                    self._last_pose,
                    tracked,
                    snap_theta=(abs(angle_diff_deg(tracked.theta_deg, self._last_pose.theta_deg)) >= 5.0),
                )
                self._last_pose = smoothed
                self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
                return smoothed

        # 2. 重定位态：ORB 快速匹配 -> 底图复核；若昼夜光影/阴影导致 ORB 失配，自动启用金字塔 NCC 兜底
        if north_angle is None and minimap_patch_bgr.ndim == 3:
            north_angle = self._north_detector(minimap_patch_bgr)
        reloc = self._relocalize_features(gray, mask, hint_theta=None)
        if reloc is None and north_angle is not None:
            reloc = self._relocalize_features(gray, mask, hint_theta=north_angle)
        if reloc is not None:
            v_score = self._verify_pose_score(gray, mask, reloc)
            if v_score >= self._min_track_score:
                verified = RadarPose(
                    x=reloc.x,
                    y=reloc.y,
                    theta_deg=reloc.theta_deg,
                    confidence=round(min(1.0, v_score), 4),
                    mode="reloc",
                )
                self._last_pose = verified
                self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
                return verified

        # 3. 昼夜通用终极兜底：金字塔全角度 NCC 粗搜 + 1/2 精修（加 1.5s 冷却防满载死循环）
        #    注：室内/下水道灰白平面图严禁触发地表金字塔盲搜，防止误匹配大地图边界暗色水域导致飞点
        if allow_pyramid_fallback:
            import time as _time

            now_m = _time.monotonic()
            if (now_m - self._last_pyr_fail_t) >= self._pyr_cooldown_s:
                pyr = self._relocalize_pyramid_ncc(gray, mask)
                if pyr is not None:
                    self._last_pose = pyr
                    self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
                    return pyr
                self._last_pyr_fail_t = now_m

        # 失配或低置信度时保持静默返回 None，绝不乱飞点
        return None

    def localize_frame(self, frame_bgr: np.ndarray) -> RadarPose | None:
        """从完整客户区帧裁剪小地图并定位。"""
        patch, mask = crop_minimap_circle(frame_bgr, self.cfg)
        return self.localize(patch, mask)

    def localize_ingame_big_map(
        self,
        frame_bgr: np.ndarray,
        *,
        min_inliers: int = 24,
    ) -> tuple[float, float, int] | None:
        """从游戏内按 M 打开的大地图整帧画面中，用已有地表 ORB 索引秒定屏幕中心对应世界坐标 (~50ms)。

        适用场景：初始就在下水道、传送进下水道、大黄圈严重遮挡小地图、或环河警局等无室内底图建筑内，
        玩家只需按 M 看一眼大地图即可零误差校准当前位置（游戏大地图永远正北朝上、打开默认居中玩家）。
        """
        if self._map_des is None or len(self._map_kp) < min_inliers:
            return None
        if frame_bgr.ndim != 3 or min(frame_bgr.shape[:2]) < 360:
            return None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        fh, fw = gray.shape[:2]
        # 归一化缩放到宽度 ~960px 加速 ORB 特征提取（~50ms 内完成）
        ds = min(1.0, 960.0 / max(1, fw))
        if ds < 0.99:
            work = cv2.resize(
                gray,
                (max(160, int(round(fw * ds))), max(90, int(round(fh * ds)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work = gray
        wh_w, ww_w = work.shape[:2]
        # 避开四周大地图 UI（左上探索度、右上图标、左下楼层栏、底部文字），并屏蔽大面积纯白高亮室内叠层
        u_mask = np.zeros((wh_w, ww_w), dtype=np.uint8)
        u_mask[int(wh_w * 0.08) : int(wh_w * 0.86), int(ww_w * 0.12) : int(ww_w * 0.88)] = 255
        u_mask[work > 205] = 0

        orb_q = cv2.ORB_create(nfeatures=3500, fastThreshold=10)
        kp_q, des_q = orb_q.detectAndCompute(work, u_mask)
        if des_q is None or len(kp_q) < min_inliers:
            return None
        raw = self._matcher.knnMatch(des_q, self._map_des, k=2)
        good = []
        for pair in raw:
            if len(pair) < 2:
                continue
            m1, m2 = pair
            if m1.distance < 0.78 * m2.distance:
                good.append(m1)
        if len(good) < min_inliers:
            return None

        src_pts = np.float32([kp_q[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([self._map_kp[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
        mat, inliers = cv2.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=6.0,
            maxIters=2000,
            confidence=0.99,
        )
        if mat is None or inliers is None:
            return None
        inl_cnt = int(inliers.sum())
        if inl_cnt < min_inliers:
            return None

        a, b = float(mat[0, 0]), float(mat[1, 0])
        sc = math.hypot(a, b)
        rot_deg = abs(math.degrees(math.atan2(b, a)))
        # 游戏大地图始终正北朝上（旋转偏差 <= 4°）且处于合理缩放倍率区间
        if rot_deg > 4.0 or not (0.20 <= sc <= 4.0):
            return None

        cx, cy = ww_w * 0.5, wh_w * 0.5
        wx = float(mat[0, 0] * cx + mat[0, 1] * cy + mat[0, 2])
        wy = float(mat[1, 0] * cx + mat[1, 1] * cy + mat[1, 2])
        ww, wh = self._world_size
        if not (0.0 <= wx < ww and 0.0 <= wy < wh):
            return None
        return (wx, wy, inl_cnt)

    def _relocalize_features(
        self,
        patch_gray: np.ndarray,
        mask: np.ndarray,
        *,
        hint_theta: float | None = None,
    ) -> RadarPose | None:
        if self._map_des is None or len(self._map_kp) < self._min_reloc_inliers:
            return None

        work_gray = patch_gray
        work_mask = mask
        base_theta = 0.0
        if hint_theta is not None:
            # 已知 N 标顺时针方位角 hint_theta：把小地图旋回正北方向（OpenCV 正角=逆时针）
            # 玩家镜头/正上方相对于正北顺时针偏转 angle_from_north = -hint_theta
            work_gray = _rotate_image_keep_size(patch_gray, hint_theta)
            work_mask = _rotate_image_keep_size(mask, hint_theta)
            base_theta = normalize_angle_deg(-float(hint_theta))

        # 重定位按 cfg.scale_ratio 预缩放小地图，显著提升与底图特征尺度一致性（大幅增加 ORB 内点数）
        sc = self.cfg.scale_ratio if abs(self.cfg.scale_ratio - 1.0) > 0.05 else 1.0
        if sc != 1.0:
            sz = max(40, int(round(work_gray.shape[0] * sc)))
            interp = cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA
            work_gray = cv2.resize(work_gray, (sz, sz), interpolation=interp)
            work_mask = cv2.resize(work_mask, (sz, sz), interpolation=cv2.INTER_NEAREST)

        kp_q, des_q = self._detector.detectAndCompute(work_gray, work_mask)
        if des_q is None or len(kp_q) < 4:
            return None

        raw_matches = self._matcher.knnMatch(des_q, self._map_des, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.78 * n.distance:
                good.append(m)
        if len(good) < self._min_reloc_inliers:
            return None

        src_pts = np.float32([kp_q[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([self._map_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        mat, inliers = cv2.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=4.5,
            maxIters=2000,
            confidence=0.99,
        )
        if mat is None or inliers is None:
            return None
        inlier_count = int(inliers.sum())
        if inlier_count < self._min_reloc_inliers:
            return None

        # 强约束相似变换尺度 ≈ 固定常量 S（已按 sc 预缩放，故 mat 尺度应 ≈ 1.0）
        a, b = float(mat[0, 0]), float(mat[1, 0])
        est_scale = math.hypot(a, b) * sc
        lo = self.cfg.scale_ratio * (1.0 - self.cfg.scale_tolerance)
        hi = self.cfg.scale_ratio * (1.0 + self.cfg.scale_tolerance)
        if not (lo <= est_scale <= hi):
            return None

        # 将小地图中心映射到底图坐标
        cy, cx = work_gray.shape[0] * 0.5, work_gray.shape[1] * 0.5
        world_x = float(mat[0, 0] * cx + mat[0, 1] * cy + mat[0, 2])
        world_y = float(mat[1, 0] * cx + mat[1, 1] * cy + mat[1, 2])
        ww, wh = self._world_size
        if not (0.0 <= world_x < ww and 0.0 <= world_y < wh):
            return None

        # 小地图朝向角：若镜头顺时针转 θ，则小地图逆时针转 θ，即底图上「上方箭头」方向相对正北顺时针偏转 θ
        rot_deg = math.degrees(math.atan2(b, a))
        theta_deg = normalize_angle_deg(base_theta + rot_deg)
        inlier_ratio = inlier_count / max(1.0, float(len(good)))
        conf = min(1.0, 0.45 * min(1.0, inlier_count / 30.0) + 0.55 * inlier_ratio)
        return RadarPose(x=world_x, y=world_y, theta_deg=theta_deg, confidence=round(conf, 4), mode="reloc")

    def _relocalize_pyramid_ncc(self, patch_gray: np.ndarray, mask: np.ndarray) -> RadarPose | None:
        """昼夜/阴影不变的金字塔 NCC 重定位：~0.16 全角度粗搜 + 1/2 缩放精修。"""
        if self._world_coarse is None or float(patch_gray[mask > 0].std()) < 8.0:
            return None
        ds = self._coarse_scale
        tsz = max(24, int(round(min(patch_gray.shape[:2]) * self.cfg.scale_ratio * ds)))
        ch, cw = self._world_coarse.shape[:2]
        if tsz >= min(ch, cw) - 4:
            return None
        p_s = cv2.resize(patch_gray, (tsz, tsz), interpolation=cv2.INTER_AREA)
        m_s = cv2.resize(mask, (tsz, tsz), interpolation=cv2.INTER_NEAREST)

        best_c = (-1.0, 0.0, 0.0, 0.0)
        for deg in range(0, 360, 15):
            res = _safe_ncc(
                self._world_coarse,
                _rotate_image_keep_size(p_s, -deg),
                m_s,
            )
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv > best_c[0]:
                best_c = (float(mv), (ml[0] + tsz * 0.5) / ds, (ml[1] + tsz * 0.5) / ds, float(deg))
        if best_c[0] < 0.40:
            return None

        # 局部 1/2 缩放窗口 ±12° 步长 2° 精修
        down = self._track_scale
        tpl2 = max(24, int(round(min(patch_gray.shape[:2]) * self.cfg.scale_ratio * down)))
        p2 = cv2.resize(patch_gray, (tpl2, tpl2), interpolation=cv2.INTER_AREA)
        m2 = cv2.resize(mask, (tpl2, tpl2), interpolation=cv2.INTER_NEAREST)
        th, tw = self._world_track.shape[:2]
        pad = int(tpl2 * 0.5 + 80)
        x0, y0 = max(0, int(best_c[1] * down - pad)), max(0, int(best_c[2] * down - pad))
        x1, y1 = min(tw, int(best_c[1] * down + pad)), min(th, int(best_c[2] * down + pad))
        if (x1 - x0) <= tpl2 + 2 or (y1 - y0) <= tpl2 + 2:
            return None

        win = self._world_track[y0:y1, x0:x1]
        best_f = (-1.0, 0.0, 0.0, 0.0)
        for d in range(-12, 13, 2):
            ang = normalize_angle_deg(best_c[3] + d)
            res = _safe_ncc(
                win,
                _rotate_image_keep_size(p2, -ang),
                m2,
            )
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv > best_f[0]:
                wx = (x0 + ml[0] + tpl2 * 0.5) / down
                wy = (y0 + ml[1] + tpl2 * 0.5) / down
                best_f = (float(mv), wx, wy, ang)
        if best_f[0] < self._min_track_score:
            return None
        return RadarPose(x=best_f[1], y=best_f[2], theta_deg=best_f[3], confidence=round(min(1.0, best_f[0]), 4), mode="reloc")

    def _track_local(
        self,
        patch_gray: np.ndarray,
        mask: np.ndarray,
        prev: RadarPose,
        *,
        hint_theta: float | None = None,
        fast_only: bool = False,
    ) -> RadarPose | None:
        """在上一帧附近局部窗口内做高速带掩膜模板匹配（基于预缓存下采样底图）。

        fast_only=True 时仅用 prev.theta_deg 窄窗搜索（直线奔跑仅 ~6ms）；未命中高置信度再按需扩窗。
        """
        down = self._track_scale
        tpl_w = max(24, int(round(min(patch_gray.shape[:2]) * self.cfg.scale_ratio * down)))
        src_scaled = cv2.resize(patch_gray, (tpl_w, tpl_w), interpolation=cv2.INTER_AREA)
        mask_scaled = cv2.resize(mask, (tpl_w, tpl_w), interpolation=cv2.INTER_NEAREST)

        # 窄窗 (~26px -> 52px 世界半径) 极速匹配日常移动；常规模式扩至 0.55×tpl_w 兼容骑马/冲刺
        search_pad = 26 if fast_only else max(32, int(round(tpl_w * 0.55)))
        th, tw = self._world_track.shape[:2]
        cx_w = prev.x * down
        cy_w = prev.y * down
        half_win = tpl_w * 0.5 + search_pad

        x0 = max(0, int(math.floor(cx_w - half_win)))
        y0 = max(0, int(math.floor(cy_w - half_win)))
        x1 = min(tw, int(math.ceil(cx_w + half_win)))
        y1 = min(th, int(math.ceil(cy_w + half_win)))
        if (x1 - x0) <= tpl_w + 2 or (y1 - y0) <= tpl_w + 2:
            return None

        # 底图仲裁候选角：优先测上一帧角度 prev.theta_deg；若 NSWE 直出角差异较大则同场比拼 +180° 防 N/S 认反
        win_gray = self._world_track[y0:y1, x0:x1]
        cand_angles: list[float] = [prev.theta_deg]
        if not fast_only and hint_theta is not None:
            ht = normalize_angle_deg(-hint_theta)
            ht_flip = normalize_angle_deg(ht + 180.0)
            for cand in (ht, ht_flip):
                if abs(angle_diff_deg(cand, prev.theta_deg)) >= 4.0:
                    cand_angles.append(cand)
        best: tuple[float, float, float, float] | None = None
        for ang in cand_angles:
            rot_tpl = _rotate_image_keep_size(src_scaled, -ang)
            res = _safe_ncc(win_gray, rot_tpl, mask_scaled)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if best is None or max_val > best[0]:
                wx = (x0 + max_loc[0] + tpl_w * 0.5) / down
                wy = (y0 + max_loc[1] + tpl_w * 0.5) / down
                best = (float(max_val), wx, wy, normalize_angle_deg(ang))

        if fast_only:
            # 轻量化微角度追焦（严格控制开销，避免 CPU 满载机器反复跑 7 次 matchTemplate）：
            # 仅在旧角得分 < 0.72 时追测 ±6°（仅 2 次）；有明显涨幅才沿胜出方向再探一档 +12°
            if best is not None and best[0] < 0.72:
                base_ang = prev.theta_deg
                for ang in (base_ang - 6.0, base_ang + 6.0):
                    ang_n = normalize_angle_deg(ang)
                    rot_tpl = _rotate_image_keep_size(src_scaled, -ang_n)
                    res = _safe_ncc(win_gray, rot_tpl, mask_scaled)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val > best[0] + 0.015:
                        wx = (x0 + max_loc[0] + tpl_w * 0.5) / down
                        wy = (y0 + max_loc[1] + tpl_w * 0.5) / down
                        best = (float(max_val), wx, wy, ang_n)
                if best[3] != normalize_angle_deg(base_ang):
                    sign = 1.0 if angle_diff_deg(best[3], base_ang) > 0 else -1.0
                    ang_n = normalize_angle_deg(base_ang + sign * 12.0)
                    rot_tpl = _rotate_image_keep_size(src_scaled, -ang_n)
                    res = _safe_ncc(win_gray, rot_tpl, mask_scaled)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val > best[0] + 0.010:
                        wx = (x0 + max_loc[0] + tpl_w * 0.5) / down
                        wy = (y0 + max_loc[1] + tpl_w * 0.5) / down
                        best = (float(max_val), wx, wy, ang_n)
            # 实机夜晚/阴影/图标遮挡区最佳得分常在 0.48~0.58，避免虚高 0.60 造成反复假失配掉进 800ms 粗搜
            fast_thresh = max(0.46, self._min_track_score - 0.02)
            if best is None or best[0] < fast_thresh:
                return None
            score, wx, wy, theta = best
            return RadarPose(x=wx, y=wy, theta_deg=theta, confidence=round(min(1.0, score), 4), mode="track")

        # 若上一帧角度与指北针均得分不高，再微调 ±8° 兼容快速转镜头
        if best is None or best[0] < max(0.56, self._min_track_score + 0.06):
            for ang in (prev.theta_deg - 8.0, prev.theta_deg + 8.0):
                ang_n = normalize_angle_deg(ang)
                rot_tpl = _rotate_image_keep_size(src_scaled, -ang_n)
                res = _safe_ncc(win_gray, rot_tpl, mask_scaled)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if best is None or max_val > best[0]:
                    wx = (x0 + max_loc[0] + tpl_w * 0.5) / down
                    wy = (y0 + max_loc[1] + tpl_w * 0.5) / down
                    best = (float(max_val), wx, wy, ang_n)

        if best is None or best[0] < self._min_track_score:
            return None
        score, wx, wy, theta = best
        return RadarPose(x=wx, y=wy, theta_deg=theta, confidence=round(min(1.0, score), 4), mode="track")

    def _smooth_pose(self, prev: RadarPose, cur: RadarPose, *, snap_theta: bool = False) -> RadarPose:
        a = self._smooth_alpha
        x = prev.x + (cur.x - prev.x) * a
        y = prev.y + (cur.y - prev.y) * a
        if snap_theta:
            theta = normalize_angle_deg(cur.theta_deg)
        else:
            dtheta = angle_diff_deg(cur.theta_deg, prev.theta_deg)
            theta = normalize_angle_deg(prev.theta_deg + dtheta * a)
        return RadarPose(x=x, y=y, theta_deg=theta, confidence=cur.confidence, mode=cur.mode)


@dataclass
class _IndoorFloorIndex:
    """单个室内/下水道楼层底图的多尺度预缓存灰度索引。"""

    floor: IndoorFloor
    pad: int
    track_scale: float
    track_gray: np.ndarray
    coarse_scale: float
    coarse_gray: np.ndarray


class IndoorFloorLocalizer:
    """室内/下水道多楼层纯视觉定位器（基于楼层平面图 NCC 匹配 + 自动切层 + 世界坐标回写）。

    设计要点：
    - 仅在进入指定 IndoorScene 时懒加载该场景的 1~4 层底图（经 RGBA 合成深灰底），绝不拖慢启动；
    - 实机标定下水道小地图缩放比约 0.68（floor_px / minimap_px），首次重定位支持多尺度自适应锁尺；
    - 同层局部追踪仅 ~3~5ms；上下楼梯失配时自动扫本场景所有楼层实现无感自动切层；
    - 定位成功后通过 scene.transform.indoor_to_world 回写标准世界坐标 RadarPose。
    """

    def __init__(
        self,
        pack: ExternalMapPack,
        scene: IndoorScene,
        config: MinimapConfig = MinimapConfig(),
        *,
        default_scale: float = 0.68,
        candidate_scales: tuple[float, ...] = (0.68, 0.58, 0.85),
        smooth_alpha: float = 0.78,
        min_track_score: float = 0.50,
        min_reloc_score: float = 0.54,
        north_detector: NorthAngleDetector | None = None,
    ) -> None:
        self.pack = pack
        self.scene = scene
        self.cfg = config
        self._active_scale = max(0.35, float(default_scale))
        self._candidate_scales = tuple(
            s for s in dict.fromkeys((self._active_scale, *candidate_scales)) if 0.30 <= float(s) <= 3.2
        )
        self._scale_locked: bool = False
        self._smooth_alpha = max(0.05, min(1.0, float(smooth_alpha)))
        self._min_track_score = float(min_track_score)
        self._min_reloc_score = float(min_reloc_score)
        if north_detector is not None:
            self._north_detector = north_detector
        elif config.use_nswe_compass:
            self._north_detector = default_north_detector
        else:
            self._north_detector = lambda _p: None

        self._floor_specs: dict[str, tuple[IndoorFloor, Path]] = {}
        self._floors: dict[str, _IndoorFloorIndex] = {}
        self._floor_order: list[str] = []
        self._index_floor_specs()

        self._last_floor: IndoorFloor | None = None
        self._last_indoor_xy: tuple[float, float] | None = None
        self._last_theta: float = 0.0
        self._last_pose: RadarPose | None = None
        self._last_patch_fp: np.ndarray | None = None
        self._last_mask_fp: np.ndarray | None = None
        self._last_reloc_fail_t: float = 0.0
        self._reloc_cooldown_s: float = 1.5
        self._last_cross_floor_t: float = 0.0
        self._cross_floor_cooldown_s: float = 2.5
        self._deadzone_px: float = 1.2
        self._deadzone_deg: float = 1.0

    def _index_floor_specs(self) -> None:
        """仅校验楼层文件路径，楼层图像在真正需要定位时按需懒加载（消除进门瞬间冻结 2~3 秒）。"""
        for fl in self.scene.floors:
            if not fl.img_rel:
                continue
            fpath = resolve_pack_asset_path(self.pack, fl.img_rel)
            if fpath is None:
                continue
            self._floor_specs[fl.id] = (fl, fpath)
            self._floor_order.append(fl.id)

    def _ensure_floor_loaded(self, floor_id: str) -> _IndoorFloorIndex | None:
        cached = self._floors.get(floor_id)
        if cached is not None:
            return cached
        spec = self._floor_specs.get(floor_id)
        if spec is None:
            return None
        fl, fpath = spec
        bg_val = 20
        pad = 160
        gray = load_indoor_floor_gray(fpath, bg_val=bg_val)
        if gray is None or min(gray.shape[:2]) < 64:
            self._floor_specs.pop(floor_id, None)
            if floor_id in self._floor_order:
                self._floor_order.remove(floor_id)
            return None
        padded = cv2.copyMakeBorder(
            gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg_val
        )
        ph, pw = padded.shape[:2]
        track_scale = 0.5 if max(ph, pw) >= 1200 else 1.0
        if track_scale != 1.0:
            track_gray = cv2.resize(
                padded,
                (max(64, int(round(pw * track_scale))), max(64, int(round(ph * track_scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            track_gray = padded
        coarse_scale = min(track_scale, 640.0 / max(1, max(ph, pw)))
        if coarse_scale < track_scale * 0.85:
            coarse_gray = cv2.resize(
                padded,
                (max(64, int(round(pw * coarse_scale))), max(64, int(round(ph * coarse_scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            coarse_scale = track_scale
            coarse_gray = track_gray
        idx = _IndoorFloorIndex(
            floor=fl,
            pad=pad,
            track_scale=track_scale,
            track_gray=track_gray,
            coarse_scale=coarse_scale,
            coarse_gray=coarse_gray,
        )
        self._floors[floor_id] = idx
        return idx

    @property
    def is_ready(self) -> bool:
        return bool(self._floor_order) and self.scene.transform is not None

    @property
    def active_scale(self) -> float:
        return self._active_scale

    @property
    def last_floor(self) -> IndoorFloor | None:
        return self._last_floor

    @property
    def last_pose(self) -> RadarPose | None:
        return self._last_pose

    def reset(self) -> None:
        self._last_floor = None
        self._last_indoor_xy = None
        self._last_pose = None
        self._last_patch_fp = None
        self._last_mask_fp = None
        self._scale_locked = False

    def set_preferred_floor(self, floor_id: str | None) -> None:
        """用户手动切层时更新优先楼层（清空旧层追踪锚点以立刻在新楼层重定位）。"""
        if floor_id and floor_id in self._floor_specs:
            if self._last_floor is None or self._last_floor.id != floor_id:
                self._last_floor = self._floor_specs[floor_id][0]
                self._last_indoor_xy = None
                self._last_patch_fp = None
                self._last_mask_fp = None

    def seed_world_pose(
        self,
        floor: IndoorFloor,
        world_xy: tuple[float, float],
        *,
        theta_deg: float | None = None,
    ) -> RadarPose | None:
        """由游戏内 M 大地图校准注入精确楼层与世界坐标，关闭大地图后立刻从精确锚点高速追踪。"""
        if not self.is_ready or self.scene.transform is None:
            return None
        if floor.id not in self._floor_specs:
            return None
        ix, iy = self.scene.transform.world_to_indoor(float(world_xy[0]), float(world_xy[1]))
        th = normalize_angle_deg(theta_deg) if theta_deg is not None else self._last_theta
        self._last_floor = floor
        self._last_indoor_xy = (ix, iy)
        self._last_theta = th
        self._last_pose = RadarPose(
            x=float(world_xy[0]),
            y=float(world_xy[1]),
            theta_deg=th,
            confidence=0.95,
            mode="bigmap_cal",
        )
        self._last_patch_fp = None
        self._last_mask_fp = None
        self._last_reloc_fail_t = 0.0
        return self._last_pose

    @staticmethod
    def _compute_fp(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        small_g = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        small_m = cv2.resize(mask, (48, 48), interpolation=cv2.INTER_NEAREST) > 0
        return small_g, small_m

    def _is_static_frame(self, gray: np.ndarray, mask: np.ndarray, diff_thresh: float = 0.9) -> bool:
        fp, mfp = self._compute_fp(gray, mask)
        if self._last_patch_fp is None or self._last_mask_fp is None:
            return False
        if fp.shape != self._last_patch_fp.shape or mfp.shape != self._last_mask_fp.shape:
            return False
        return float(np.abs(fp[mfp] - self._last_patch_fp[mfp]).mean()) < diff_thresh

    def _to_world_pose(self, ix: float, iy: float, theta_deg: float, score: float, mode: str) -> RadarPose:
        tr = self.scene.transform
        wx, wy = tr.indoor_to_world(ix, iy) if tr is not None else (ix, iy)
        return RadarPose(
            x=float(wx),
            y=float(wy),
            theta_deg=normalize_angle_deg(theta_deg),
            confidence=round(min(1.0, max(0.0, float(score))), 4),
            mode=mode,
        )

    def _match_local_window(
        self,
        fidx: _IndoorFloorIndex,
        patch_gray: np.ndarray,
        mask: np.ndarray,
        center_ix: float,
        center_iy: float,
        *,
        scale: float,
        angles: Sequence[float],
        search_pad_px: int,
    ) -> tuple[float, float, float, float] | None:
        down = fidx.track_scale
        tpl_w = max(24, int(round(min(patch_gray.shape[:2]) * scale * down)))
        src_s = cv2.resize(patch_gray, (tpl_w, tpl_w), interpolation=cv2.INTER_AREA)
        msk_s = cv2.resize(mask, (tpl_w, tpl_w), interpolation=cv2.INTER_NEAREST)

        th, tw = fidx.track_gray.shape[:2]
        cx_p = (center_ix + fidx.pad) * down
        cy_p = (center_iy + fidx.pad) * down
        half_win = tpl_w * 0.5 + search_pad_px * down
        x0 = max(0, int(math.floor(cx_p - half_win)))
        y0 = max(0, int(math.floor(cy_p - half_win)))
        x1 = min(tw, int(math.ceil(cx_p + half_win)))
        y1 = min(th, int(math.ceil(cy_p + half_win)))
        if (x1 - x0) <= tpl_w + 1 or (y1 - y0) <= tpl_w + 1:
            return None

        win = fidx.track_gray[y0:y1, x0:x1]
        best: tuple[float, float, float, float] | None = None
        for ang in angles:
            ang_n = normalize_angle_deg(ang)
            res = _safe_ncc(win, _rotate_image_keep_size(src_s, -ang_n), msk_s)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if best is None or mv > best[0]:
                ix = (x0 + ml[0] + tpl_w * 0.5) / down - fidx.pad
                iy = (y0 + ml[1] + tpl_w * 0.5) / down - fidx.pad
                best = (float(mv), ix, iy, ang_n)
        return best

    def _track_current_floor(
        self,
        fidx: _IndoorFloorIndex,
        patch_gray: np.ndarray,
        mask: np.ndarray,
        *,
        hint_theta: float | None = None,
        fast_only: bool = False,
    ) -> tuple[float, float, float, float] | None:
        if self._last_indoor_xy is None:
            return None
        ix0, iy0 = self._last_indoor_xy
        pad_px = 48 if fast_only else 108
        cand_angles: list[float] = [self._last_theta]
        if not fast_only and hint_theta is not None:
            ht = normalize_angle_deg(-hint_theta)
            # 覆盖 4 个正交角，防止暗室内 N/E/S/W 字母偶尔认错 90°/180°
            for off in (0.0, 90.0, 180.0, -90.0):
                c = normalize_angle_deg(ht + off)
                if abs(angle_diff_deg(c, self._last_theta)) >= 4.0:
                    cand_angles.append(c)
        best = self._match_local_window(
            fidx,
            patch_gray,
            mask,
            ix0,
            iy0,
            scale=self._active_scale,
            angles=cand_angles,
            search_pad_px=pad_px,
        )
        if fast_only:
            if best is not None and best[0] < 0.72:
                refine = self._match_local_window(
                    fidx,
                    patch_gray,
                    mask,
                    ix0,
                    iy0,
                    scale=self._active_scale,
                    angles=(self._last_theta - 6.0, self._last_theta + 6.0),
                    search_pad_px=pad_px,
                )
                if refine is not None and refine[0] > best[0] + 0.015:
                    best = refine
                    sign = 1.0 if angle_diff_deg(best[3], self._last_theta) > 0 else -1.0
                    ext = self._match_local_window(
                        fidx,
                        patch_gray,
                        mask,
                        ix0,
                        iy0,
                        scale=self._active_scale,
                        angles=(self._last_theta + sign * 12.0,),
                        search_pad_px=pad_px,
                    )
                    if ext is not None and ext[0] > best[0] + 0.010:
                        best = ext
            thresh = max(0.48, self._min_track_score - 0.02)
            return best if (best is not None and best[0] >= thresh) else None

        if best is None or best[0] < max(0.56, self._min_track_score + 0.06):
            extra = self._match_local_window(
                fidx,
                patch_gray,
                mask,
                ix0,
                iy0,
                scale=self._active_scale,
                angles=(self._last_theta - 10.0, self._last_theta + 10.0, self._last_theta - 20.0, self._last_theta + 20.0),
                search_pad_px=pad_px,
            )
            if extra is not None and (best is None or extra[0] > best[0]):
                best = extra
        return best if (best is not None and best[0] >= self._min_track_score) else None

    @staticmethod
    def _prepare_indoor_patch(patch_bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """预处理室内小地图：去黄圈色偏（保留圈下白墙轮廓），仅掩膜剔除非黄彩色图标。"""
        return detint_indoor_patch(patch_bgr, mask)

    def _relocalize_on_floor(
        self,
        fidx: _IndoorFloorIndex,
        patch_gray: np.ndarray,
        mask: np.ndarray,
        *,
        scale: float,
        hint_theta: float | None = None,
        hint_indoor_xy: tuple[float, float] | None = None,
    ) -> tuple[float, float, float, float] | None:
        # 1. 全层金字塔极速粗搜，保留 Top-5 空间去重候选峰送 1/2 精修（彻底避免对称房间伪峰盖过真位置）
        cs = fidx.coarse_scale
        tsz = max(18, int(round(min(patch_gray.shape[:2]) * scale * cs)))
        ch, cw = fidx.coarse_gray.shape[:2]
        if tsz >= min(ch, cw) - 2:
            return None
        p_s = cv2.resize(patch_gray, (tsz, tsz), interpolation=cv2.INTER_AREA)
        m_s = cv2.resize(mask, (tsz, tsz), interpolation=cv2.INTER_NEAREST)

        def _scan_coarse_peaks(angles_seq: Sequence[float]) -> list[tuple[float, float, float, float]]:
            peaks: list[tuple[float, float, float, float]] = []
            for deg in angles_seq:
                ang_n = normalize_angle_deg(deg)
                res = _safe_ncc(fidx.coarse_gray, _rotate_image_keep_size(p_s, -ang_n), m_s)
                # 从同一角度响应图提取前 2 个空间分离峰（防止同角度另一处大厅挡住真房间）
                work = res
                for k_pk in range(2):
                    _, mv, _, ml = cv2.minMaxLoc(work)
                    if mv < 0.42:
                        break
                    ix = (ml[0] + tsz * 0.5) / cs - fidx.pad
                    iy = (ml[1] + tsz * 0.5) / cs - fidx.pad
                    peaks.append((float(mv), ix, iy, ang_n))
                    if k_pk == 0:
                        work = res.copy()
                        sup_r = max(8, tsz // 2)
                        x0_s = max(0, ml[0] - sup_r)
                        y0_s = max(0, ml[1] - sup_r)
                        x1_s = min(work.shape[1], ml[0] + sup_r + 1)
                        y1_s = min(work.shape[0], ml[1] + sup_r + 1)
                        work[y0_s:y1_s, x0_s:x1_s] = -1.0
                if hint_indoor_xy is not None:
                    rh, rw = res.shape[:2]
                    hx_c = int(round((hint_indoor_xy[0] + fidx.pad) * cs - tsz * 0.5))
                    hy_c = int(round((hint_indoor_xy[1] + fidx.pad) * cs - tsz * 0.5))
                    rad_c = max(12, int(round(320.0 * cs)))
                    rx0, rx1 = max(0, hx_c - rad_c), min(rw, hx_c + rad_c + 1)
                    ry0, ry1 = max(0, hy_c - rad_c), min(rh, hy_c + rad_c + 1)
                    if rx1 > rx0 and ry1 > ry0:
                        _, mv_h, _, ml_h = cv2.minMaxLoc(res[ry0:ry1, rx0:rx1])
                        if mv_h >= 0.42:
                            ix_h = (rx0 + ml_h[0] + tsz * 0.5) / cs - fidx.pad
                            iy_h = (ry0 + ml_h[1] + tsz * 0.5) / cs - fidx.pad
                            # 入口邻域小幅加权确保进入 Top-5 精修队列
                            peaks.append((float(mv_h) + 0.03, ix_h, iy_h, ang_n))
            return peaks

        peaks: list[tuple[float, float, float, float]] = []
        if hint_theta is not None:
            ht = normalize_angle_deg(-hint_theta)
            ortho_angles = (
                ht,
                normalize_angle_deg(ht + 90.0),
                normalize_angle_deg(ht + 180.0),
                normalize_angle_deg(ht - 90.0),
            )
            peaks.extend(_scan_coarse_peaks(ortho_angles))
        best_ortho = max((p[0] for p in peaks), default=-1.0)
        # 若无指北针或指北针受黄色任务圈遮挡偏角，补扫 15° 全角度
        if best_ortho < 0.68:
            peaks.extend(_scan_coarse_peaks(tuple(float(d) for d in range(0, 360, 15))))
        if not peaks:
            return None

        # 按粗搜分降序并做空间+角度去重，最多取前 6 个候选峰精修
        peaks.sort(key=lambda x: -x[0])
        top_cands: list[tuple[float, float, float, float]] = []
        for cand in peaks:
            if any(
                math.hypot(cand[1] - prev[1], cand[2] - prev[2]) < 75.0
                and abs(angle_diff_deg(cand[3], prev[3])) < 20.0
                for prev in top_cands
            ):
                continue
            top_cands.append(cand)
            if len(top_cands) >= 6:
                break

        # 2. 对 Top 候选逐一局部精修（每个仅 ~4ms，真位置一骑绝尘，伪峰立刻现形淘汰）
        best_fine: tuple[float, float, float, float] | None = None
        for _, c_ix, c_iy, c_ang in top_cands:
            fine_angles = [c_ang + d for d in range(-8, 9, 2)]
            fine = self._match_local_window(
                fidx,
                patch_gray,
                mask,
                c_ix,
                c_iy,
                scale=scale,
                angles=fine_angles,
                search_pad_px=56,
            )
            if fine is not None and (best_fine is None or fine[0] > best_fine[0]):
                best_fine = fine
                if best_fine[0] >= 0.78:
                    break
        if best_fine is None or best_fine[0] < self._min_reloc_score:
            return None
        return best_fine

    def probe_representative_floor(
        self,
        minimap_patch_bgr: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        min_score: float = 0.58,
    ) -> tuple[IndoorFloor, RadarPose] | None:
        """冷启动单层快速探测（仅扫描首选代表层，用于初始就在下水道或传送进下水道时自动识别所属场景）。"""
        if not self.is_ready or not self._floor_order:
            return None
        if mask is None:
            size = min(minimap_patch_bgr.shape[0], minimap_patch_bgr.shape[1])
            mask = build_circular_mask(size, inner_ratio=self.cfg.inner_mask_ratio, outer_ratio=self.cfg.outer_mask_ratio)
        gray, clean_mask = self._prepare_indoor_patch(minimap_patch_bgr, mask)
        if float(gray[clean_mask > 0].std()) < 6.0:
            return None

        fidx = self._ensure_floor_loaded(self._floor_order[0])
        if fidx is None:
            return None
        north_angle = self._north_detector(minimap_patch_bgr) if minimap_patch_bgr.ndim == 3 else None
        best: tuple[float, float, float, float, float] | None = None  # (score, ix, iy, theta, scale)
        for sc in (0.70, 0.58):
            hit = self._relocalize_on_floor(fidx, gray, clean_mask, scale=sc, hint_theta=north_angle)
            if hit is not None and (best is None or hit[0] > best[0]):
                best = (hit[0], hit[1], hit[2], hit[3], sc)
                if best[0] >= 0.72:
                    break
        if best is None or best[0] < float(min_score):
            return None
        score, ix, iy, theta, hit_scale = best
        self._active_scale = hit_scale
        self._scale_locked = True
        self._last_floor = fidx.floor
        self._last_indoor_xy = (ix, iy)
        self._last_theta = theta
        self._last_pose = self._to_world_pose(ix, iy, theta, score, "indoor_reloc")
        self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
        return (fidx.floor, self._last_pose)

    def localize(
        self,
        minimap_patch_bgr: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        preferred_floor_id: str | None = None,
        hint_world_xy: tuple[float, float] | None = None,
    ) -> tuple[IndoorFloor, RadarPose] | None:
        """在当前室内/下水道场景的全部楼层中追踪或重定位，返回 (命中楼层, 标准世界坐标位姿)。"""
        if not self.is_ready:
            return None
        size = min(minimap_patch_bgr.shape[0], minimap_patch_bgr.shape[1])
        if mask is None:
            mask = build_circular_mask(size, inner_ratio=self.cfg.inner_mask_ratio, outer_ratio=self.cfg.outer_mask_ratio)
        gray, clean_mask = self._prepare_indoor_patch(minimap_patch_bgr, mask)
        if float(gray[clean_mask > 0].std()) < 6.0:
            return None

        # 0. 静止帧快速通道
        if self._last_floor is not None and self._last_pose is not None and self._is_static_frame(gray, mask):
            return (self._last_floor, self._last_pose)

        import time as _time

        now_m = _time.monotonic()

        # 1. 同层局部追踪态
        north_angle: float | None = None
        tr_fallback: tuple[float, float, float, float] | None = None
        if self._last_floor is not None and self._last_indoor_xy is not None:
            fidx = self._ensure_floor_loaded(self._last_floor.id)
            if fidx is not None:
                # 刚由游戏 M 大地图校准坐标后，朝向角可能尚未对齐：在锚点周边 72px 小窗极速全角度锁角（仅 ~12ms）
                if self._last_pose is not None and self._last_pose.mode == "bigmap_cal":
                    ix0, iy0 = self._last_indoor_xy
                    seed_hit = self._match_local_window(
                        fidx,
                        gray,
                        clean_mask,
                        ix0,
                        iy0,
                        scale=self._active_scale,
                        angles=tuple(float(d) for d in range(0, 360, 15)),
                        search_pad_px=72,
                    )
                    if seed_hit is not None and seed_hit[0] >= max(0.46, self._min_track_score - 0.04):
                        fine_seed = self._match_local_window(
                            fidx,
                            gray,
                            clean_mask,
                            seed_hit[1],
                            seed_hit[2],
                            scale=self._active_scale,
                            angles=tuple(seed_hit[3] + d for d in range(-8, 9, 2)),
                            search_pad_px=36,
                        )
                        if fine_seed is not None:
                            seed_hit = fine_seed
                        s_sc, s_ix, s_iy, s_th = seed_hit
                        self._last_indoor_xy = (s_ix, s_iy)
                        self._last_theta = s_th
                        self._last_pose = self._to_world_pose(s_ix, s_iy, s_th, s_sc, "indoor_track")
                        self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
                        return (self._last_floor, self._last_pose)
                tr_hit = self._track_current_floor(fidx, gray, clean_mask, hint_theta=None, fast_only=True)
                if tr_hit is None:
                    north_angle = self._north_detector(minimap_patch_bgr) if minimap_patch_bgr.ndim == 3 else None
                    tr_hit = self._track_current_floor(fidx, gray, clean_mask, hint_theta=north_angle, fast_only=False)
                if tr_hit is not None:
                    score, ix, iy, theta = tr_hit
                    prev_conf = self._last_pose.confidence if self._last_pose is not None else 0.0
                    # 多层场景仅在「显著骤降」或「低置信度」且距上次跨层复核 >= 2.5s 时才复核其他楼层，
                    # 彻底避免中心环塔 B1~B4 99% 相似区域每帧重复扫 4 张 3072 大图导致卡顿
                    need_cross_floor_check = (
                        len(self._floor_order) > 1
                        and (now_m - self._last_cross_floor_t) >= self._cross_floor_cooldown_s
                        and (
                            score < 0.56
                            or (prev_conf >= 0.78 and score < prev_conf - 0.18 and score < 0.74)
                        )
                    )
                    if need_cross_floor_check:
                        tr_fallback = tr_hit
                        self._last_cross_floor_t = now_m
                    else:
                        prev_ix, prev_iy = self._last_indoor_xy
                        if (
                            math.hypot(ix - prev_ix, iy - prev_iy) < self._deadzone_px
                            and abs(angle_diff_deg(theta, self._last_theta)) < self._deadzone_deg
                            and self._last_pose is not None
                        ):
                            self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
                            return (self._last_floor, self._last_pose)
                        a = self._smooth_alpha
                        sm_ix = prev_ix + (ix - prev_ix) * a
                        sm_iy = prev_iy + (iy - prev_iy) * a
                        if abs(angle_diff_deg(theta, self._last_theta)) >= 5.0:
                            sm_th = normalize_angle_deg(theta)
                        else:
                            sm_th = normalize_angle_deg(self._last_theta + angle_diff_deg(theta, self._last_theta) * a)
                        self._last_indoor_xy = (sm_ix, sm_iy)
                        self._last_theta = sm_th
                        self._last_pose = self._to_world_pose(sm_ix, sm_iy, sm_th, score, "indoor_track")
                        self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
                        return (self._last_floor, self._last_pose)

        # 2. 跨层重定位（带 1.5s 冷却，防无底图或瞬时遮挡帧满载空转）
        if tr_fallback is None and (now_m - self._last_reloc_fail_t) < self._reloc_cooldown_s:
            return None

        if north_angle is None and minimap_patch_bgr.ndim == 3:
            north_angle = self._north_detector(minimap_patch_bgr)

        hint_ixy: tuple[float, float] | None = None
        if hint_world_xy is not None and self.scene.transform is not None:
            hx, hy = self.scene.transform.world_to_indoor(hint_world_xy[0], hint_world_xy[1])
            hint_ixy = (hx, hy)

        # 楼层搜索顺序：跨层复核只扫其他楼层；常规重定位优先当前/指定楼层，若未跨层则优先仅加载命中层
        order: list[str] = []
        if tr_fallback is not None and self._last_floor is not None:
            for fid in self._floor_order:
                if fid != self._last_floor.id:
                    order.append(fid)
        else:
            for pref in (preferred_floor_id, self._last_floor.id if self._last_floor else None):
                if pref and pref in self._floor_specs and pref not in order:
                    order.append(pref)
            for fid in self._floor_order:
                if fid not in order:
                    order.append(fid)

        # 尺度搜索顺序：一旦锁定尺度（或处于跨层复核）只扫单一尺度；未锁定时按优先顺序搜索并在命中后早停
        scales = (
            (self._active_scale,)
            if (tr_fallback is not None or self._scale_locked)
            else (self._active_scale,) + tuple(s for s in self._candidate_scales if abs(s - self._active_scale) > 1e-3)
        )
        best_all: tuple[float, IndoorFloor, float, float, float, float] | None = None  # (score, floor, ix, iy, theta, scale)
        for sc in scales:
            for fid in order:
                fidx = self._ensure_floor_loaded(fid)
                if fidx is None:
                    continue
                hit = self._relocalize_on_floor(
                    fidx,
                    gray,
                    clean_mask,
                    scale=sc,
                    hint_theta=north_angle,
                    hint_indoor_xy=hint_ixy,
                )
                if hit is not None:
                    score, ix, iy, theta = hit
                    if best_all is None or score > best_all[0]:
                        best_all = (score, fidx.floor, ix, iy, theta, sc)
                    # 首选楼层高分命中即早停，避免为 99% 相同的其余 3 层浪费解码和匹配时间
                    if best_all[0] >= 0.78 and sc == self._active_scale:
                        break
            if best_all is not None and best_all[0] >= 0.62:
                break

        if tr_fallback is not None and self._last_floor is not None:
            # 其他楼层需显著领先当前层追踪分数（>= +0.08）才执行自动切层，避免边界抖动
            if best_all is None or best_all[0] < tr_fallback[0] + 0.08:
                score, ix, iy, theta = tr_fallback
                self._last_indoor_xy = (ix, iy)
                self._last_theta = theta
                self._last_pose = self._to_world_pose(ix, iy, theta, score, "indoor_track")
                self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
                return (self._last_floor, self._last_pose)

        if best_all is None:
            self._last_reloc_fail_t = now_m
            return None

        score, hit_floor, ix, iy, theta, hit_scale = best_all
        self._active_scale = hit_scale
        self._scale_locked = True
        self._last_floor = hit_floor
        self._last_indoor_xy = (ix, iy)
        self._last_theta = theta
        self._last_pose = self._to_world_pose(ix, iy, theta, score, "indoor_reloc")
        self._last_patch_fp, self._last_mask_fp = self._compute_fp(gray, mask)
        return (hit_floor, self._last_pose)


# ---------- 最近点位查询与本地收集进度（含 F10 勾选 / Ctrl+F10 撤销） ----------
def find_nearest_uncollected(
    pose: RadarPose,
    markers: Sequence[MapMarker],
    collected_ids: set[str],
    *,
    limit: int = 5,
    categories: set[str] | None = None,
    hide_indoor: bool = False,
    skipped_ids: set[str] | None = None,
    enabled_item_ids: set[str] | None = None,
) -> list[tuple[MapMarker, float, float]]:
    """返回距离当前坐标最近的未收集且未跳过点位列表：[(marker, distance_px, bearing_deg_from_north)]。"""
    skip = skipped_ids or set()
    results: list[tuple[MapMarker, float, float]] = []
    for m in markers:
        if m.id in collected_ids or m.id in skip:
            continue
        if hide_indoor and m.indoor:
            continue
        if categories is not None and m.category not in categories:
            continue
        if enabled_item_ids is not None and m.item_id and m.item_id not in enabled_item_ids:
            continue
        dx = m.x - pose.x
        dy = m.y - pose.y
        dist = math.hypot(dx, dy)
        # 图像坐标 y 向下，正北为 (0, -1)，顺时针为正
        bearing = normalize_angle_deg(math.degrees(math.atan2(dx, -dy)))
        results.append((m, dist, bearing))
    results.sort(key=lambda item: item[1])
    return results[: max(1, int(limit))]


def compute_route_distance_px(
    route: SurfaceRoute | None,
    marker_map: dict[str, MapMarker],
    *,
    start_xy: tuple[float, float] | None = None,
    collected_ids: set[str] | None = None,
    skipped_ids: set[str] | None = None,
) -> float:
    """计算路线剩余未收集站点的折线总像素距离（可选包含从 start_xy 到首站的距离）。"""
    if route is None or not route.stop_ids:
        return 0.0
    col = collected_ids or set()
    skip = skipped_ids or set()
    total = 0.0
    prev = start_xy
    for sid in route.stop_ids:
        if sid in col or sid in skip:
            continue
        m = marker_map.get(sid)
        if m is None:
            continue
        if prev is not None:
            total += math.hypot(m.x - prev[0], m.y - prev[1])
        prev = (m.x, m.y)
    return total


def plan_optimal_route(
    start_xy: tuple[float, float],
    markers: Sequence[MapMarker],
    *,
    region_name: str = "当前筛选",
    route_id: str = "auto#custom",
    max_stops: int = 0,
    max_2opt_passes: int = 16,
) -> tuple[SurfaceRoute | None, float]:
    """从起点出发用「最近邻 + 轻量开放路径 2-opt」规划较短跑图路线。

    返回 (SurfaceRoute, total_dist_px)；若无可用点位则返回 (None, 0.0)。
    """
    pts = list(markers)
    if not pts:
        return None, 0.0

    # 1. 最近邻构建初始访问顺序
    n = len(pts)
    coords = np.array([(m.x, m.y) for m in pts], dtype=np.float64)
    used = np.zeros(n, dtype=bool)
    order: list[int] = []
    cx, cy = float(start_xy[0]), float(start_xy[1])
    for _ in range(n):
        dx = coords[:, 0] - cx
        dy = coords[:, 1] - cy
        d2 = dx * dx + dy * dy
        d2[used] = np.inf
        nxt = int(np.argmin(d2))
        if not np.isfinite(d2[nxt]):
            break
        used[nxt] = True
        order.append(nxt)
        cx, cy = float(coords[nxt, 0]), float(coords[nxt, 1])

    if max_stops > 0 and len(order) > max_stops:
        order = order[:max_stops]

    m_cnt = len(order)
    # 2. 轻量开放路径 2-opt 局部优化（起点固定，不回环）
    if m_cnt >= 3 and max_2opt_passes > 0:
        sx, sy = float(start_xy[0]), float(start_xy[1])
        win_cap = m_cnt if m_cnt <= 260 else 40
        passes = max_2opt_passes if m_cnt <= 260 else min(8, max_2opt_passes)
        # 缓存顺序数组便于快速算距离
        ox = coords[order, 0].copy()
        oy = coords[order, 1].copy()
        for _ in range(passes):
            improved = False
            for i in range(m_cnt - 1):
                px = sx if i == 0 else float(ox[i - 1])
                py = sy if i == 0 else float(oy[i - 1])
                ax, ay = float(ox[i]), float(oy[i])
                d_prev_i = math.hypot(ax - px, ay - py)
                j_end = min(m_cnt - 1, i + win_cap)
                for j in range(i + 1, j_end + 1):
                    bx, by = float(ox[j]), float(oy[j])
                    if j + 1 < m_cnt:
                        nx, ny = float(ox[j + 1]), float(oy[j + 1])
                        old_d = d_prev_i + math.hypot(nx - bx, ny - by)
                        new_d = math.hypot(bx - px, by - py) + math.hypot(nx - ax, ny - ay)
                    else:
                        old_d = d_prev_i
                        new_d = math.hypot(bx - px, by - py)
                    if new_d + 1e-6 < old_d:
                        order[i : j + 1] = order[i : j + 1][::-1]
                        ox[i : j + 1] = ox[i : j + 1][::-1]
                        oy[i : j + 1] = oy[i : j + 1][::-1]
                        ax, ay = float(ox[i]), float(oy[i])
                        d_prev_i = math.hypot(ax - px, ay - py)
                        improved = True
            if not improved:
                break

    stop_ids = tuple(pts[i].id for i in order)
    total = 0.0
    px, py = float(start_xy[0]), float(start_xy[1])
    for i in order:
        tx, ty = float(coords[i, 0]), float(coords[i, 1])
        total += math.hypot(tx - px, ty - py)
        px, py = tx, ty

    route = SurfaceRoute(
        route_id=route_id,
        region_name=region_name,
        index=1,
        pin_id="",
        stop_ids=stop_ids,
    )
    return route, total


def next_route_stop(
    route: SurfaceRoute | None,
    collected_ids: set[str],
    skipped_ids: set[str] | None = None,
    *,
    after_id: str | None = None,
) -> str | None:
    """在推荐路线中寻找下一未收集且未跳过的站 ID（若 after_id 在路线中则优先向后推进再回绕）。"""
    if route is None or not route.stop_ids:
        return None
    skip = skipped_ids or set()
    stops = route.stop_ids
    start_idx = 0
    if after_id and after_id in stops:
        start_idx = (stops.index(after_id) + 1) % len(stops)
    n = len(stops)
    for offset in range(n):
        sid = stops[(start_idx + offset) % n]
        if sid not in collected_ids and sid not in skip:
            return sid
    return None


def pick_next_target_after_collect(
    current_id: str | None,
    markers: Sequence[MapMarker],
    collected_ids: set[str],
    *,
    skipped_ids: set[str] | None = None,
    route: SurfaceRoute | None = None,
    pose: RadarPose | None = None,
    hide_indoor: bool = False,
    enabled_cats: set[str] | None = None,
    enabled_item_ids: set[str] | None = None,
) -> MapMarker | None:
    """勾选当前点位后选择下一个追踪目标：优先沿当前激活路线推进，否则按最近距离推荐。"""
    marker_map = {m.id: m for m in markers}
    skip = skipped_ids or set()
    if route is not None:
        nxt_id = next_route_stop(route, collected_ids, skip, after_id=current_id)
        if nxt_id is not None and nxt_id in marker_map:
            return marker_map[nxt_id]
    # 无激活路线或路线已完成时，按最近距离推荐
    ref_pose = pose
    if ref_pose is None and current_id and current_id in marker_map:
        cur = marker_map[current_id]
        ref_pose = RadarPose(cur.x, cur.y, 0.0, 1.0, "track")
    if ref_pose is None:
        return None
    near = find_nearest_uncollected(
        ref_pose,
        markers,
        collected_ids,
        limit=1,
        categories=enabled_cats,
        hide_indoor=hide_indoor,
        skipped_ids=skip,
        enabled_item_ids=enabled_item_ids,
    )
    return near[0][0] if near else None


@dataclass(frozen=True)
class CollectionStatsRow:
    """单个城区的分类收集统计行。"""

    region: str
    collected: int
    total: int
    by_category: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class CollectionStats:
    """全城收集统计矩阵（支持动态新增分类与城区点击跳转）。"""

    categories: tuple[tuple[str, str], ...] = ()  # ((cat_id, label), ...)
    rows: tuple[CollectionStatsRow, ...] = ()
    totals_by_category: dict[str, tuple[int, int]] = field(default_factory=dict)
    total_collected: int = 0
    total_count: int = 0


def apply_coord_overrides(
    markers: Sequence[MapMarker],
    overrides: dict[str, tuple[float, float]],
) -> list[MapMarker]:
    """将用户本地坐标微调补丁应用到内存点位列表（绝不修改外部地图包原文件）。"""
    if not overrides:
        return list(markers)
    out: list[MapMarker] = []
    for m in markers:
        ov = overrides.get(m.id)
        if ov is not None:
            out.append(replace(m, x=float(ov[0]), y=float(ov[1])))
        else:
            out.append(m)
    return out


def compute_collection_stats(
    markers: Sequence[MapMarker],
    collected_ids: set[str],
    *,
    categories: Sequence[CategoryMeta] = (),
    regions: Sequence[RegionPolygon] = (),
) -> CollectionStats:
    """按城区 × 分类（包含动态新增未知分类）计算收集统计与完成率矩阵。"""
    cat_order: list[tuple[str, str]] = []
    seen_cats: set[str] = set()
    for c in categories:
        if c.id and c.id not in seen_cats:
            cat_order.append((c.id, c.name or c.id))
            seen_cats.add(c.id)
    if not cat_order:
        for cid, cname in (
            ("chest", "宝箱"),
            ("explore", "探索"),
            ("collect", "收藏"),
            ("errand", "差事"),
            ("anecdote", "轶闻"),
            ("gather", "采集"),
        ):
            cat_order.append((cid, cname))
            seen_cats.add(cid)
    for m in markers:
        if m.category and m.category not in seen_cats:
            cat_order.append((m.category, m.category))
            seen_cats.add(m.category)

    reg_names: list[str] = []
    seen_regs: set[str] = set()
    for r in regions:
        if r.name and r.name not in seen_regs:
            reg_names.append(r.name)
            seen_regs.add(r.name)
    for m in markers:
        rn = m.region or "未分区"
        if rn not in seen_regs:
            reg_names.append(rn)
            seen_regs.add(rn)

    cell_tot: dict[tuple[str, str], int] = {}
    cell_col: dict[tuple[str, str], int] = {}
    reg_tot: dict[str, int] = {}
    reg_col: dict[str, int] = {}
    cat_tot: dict[str, int] = {}
    cat_col: dict[str, int] = {}
    total_count = 0
    total_col = 0

    for m in markers:
        rn = m.region or "未分区"
        cid = m.category
        is_c = m.id in collected_ids
        total_count += 1
        reg_tot[rn] = reg_tot.get(rn, 0) + 1
        cat_tot[cid] = cat_tot.get(cid, 0) + 1
        cell_tot[(rn, cid)] = cell_tot.get((rn, cid), 0) + 1
        if is_c:
            total_col += 1
            reg_col[rn] = reg_col.get(rn, 0) + 1
            cat_col[cid] = cat_col.get(cid, 0) + 1
            cell_col[(rn, cid)] = cell_col.get((rn, cid), 0) + 1

    rows: list[CollectionStatsRow] = []
    for rn in reg_names:
        rt = reg_tot.get(rn, 0)
        if rt == 0:
            continue
        by_cat = {
            cid: (cell_col.get((rn, cid), 0), cell_tot.get((rn, cid), 0))
            for cid, _ in cat_order
        }
        rows.append(CollectionStatsRow(region=rn, collected=reg_col.get(rn, 0), total=rt, by_category=by_cat))

    totals_by_cat = {cid: (cat_col.get(cid, 0), cat_tot.get(cid, 0)) for cid, _ in cat_order}
    return CollectionStats(
        categories=tuple(cat_order),
        rows=tuple(rows),
        totals_by_category=totals_by_cat,
        total_collected=total_col,
        total_count=total_count,
    )


@dataclass
class CollectionProgress:
    """用户本地收集进度（兼容 JSON 导入导出、暂跳过、个人备注、本地坐标微调、批量标记与撤销）。"""

    collected: set[str] = field(default_factory=set)
    history: list[str] = field(default_factory=list)
    skipped: set[str] = field(default_factory=set)
    notes: dict[str, str] = field(default_factory=dict)
    coord_overrides: dict[str, tuple[float, float]] = field(default_factory=dict)
    last_batch: list[str] = field(default_factory=list)
    last_import_notes_count: int = field(default=0, init=False, repr=False, compare=False)

    def mark_collected(self, marker_id: str) -> bool:
        mid = str(marker_id or "").strip()
        if not mid or mid in self.collected:
            return False
        self.collected.add(mid)
        self.skipped.discard(mid)
        self.history.append(mid)
        return True

    def mark_collected_batch(self, marker_ids: Sequence[str]) -> list[str]:
        """批量标记未收集点位为已收集，仅记录本次实际新增的 ID 供整批撤销（不覆盖原有已收集状态）。"""
        added: list[str] = []
        seen: set[str] = set()
        for raw_id in marker_ids:
            mid = str(raw_id or "").strip()
            if not mid or mid in seen or mid in self.collected:
                continue
            seen.add(mid)
            self.collected.add(mid)
            self.skipped.discard(mid)
            added.append(mid)
        if added:
            self.last_batch = list(added)
        return added

    @property
    def undoable_batch_count(self) -> int:
        """最近一次批量标记中目前仍处于已收集状态、可被整批撤销的点位数量。"""
        return sum(1 for mid in self.last_batch if mid in self.collected)

    def undo_last_batch(self) -> list[str]:
        """一次性还原最近一次批量标记实际新增的点位（绝不误删批标前本已收集的点位）。"""
        if not self.last_batch:
            return []
        batch = list(self.last_batch)
        self.last_batch.clear()
        reverted: list[str] = []
        for mid in batch:
            if mid in self.collected:
                self.collected.discard(mid)
                reverted.append(mid)
        if reverted and self.history:
            rev_set = set(reverted)
            self.history = [x for x in self.history if x not in rev_set]
        return reverted

    def unmark_collected(self, marker_id: str) -> bool:
        mid = str(marker_id or "").strip()
        if not mid or mid not in self.collected:
            return False
        self.collected.discard(mid)
        if mid in self.history:
            self.history = [x for x in self.history if x != mid]
        return True

    def toggle_skip(self, marker_id: str) -> bool:
        """切换点位暂跳过状态；返回切换后是否处于暂跳过中。"""
        mid = str(marker_id or "").strip()
        if not mid:
            return False
        if mid in self.skipped:
            self.skipped.discard(mid)
            return False
        self.skipped.add(mid)
        return True

    def set_note(self, marker_id: str, text: str) -> None:
        """设置玩家对任意点位的自定义本地备注（空文本自动清除键）。"""
        mid = str(marker_id or "").strip()
        if not mid:
            return
        cleaned = str(text or "").strip()
        if cleaned:
            self.notes[mid] = cleaned
        else:
            self.notes.pop(mid, None)

    def set_coord_override(self, marker_id: str, x: float, y: float) -> None:
        """保存点位本地微调坐标补丁（绝不改动外部地图包原文件）。"""
        mid = str(marker_id or "").strip()
        if not mid:
            return
        self.coord_overrides[mid] = (round(float(x), 2), round(float(y), 2))

    def clear_coord_override(self, marker_id: str) -> bool:
        """移除点位本地微调坐标补丁，还原地图包原始位置。"""
        mid = str(marker_id or "").strip()
        return self.coord_overrides.pop(mid, None) is not None

    def undo_last(self) -> str | None:
        while self.history:
            mid = self.history.pop()
            if mid in self.collected:
                self.collected.remove(mid)
                return mid
        return None

    def export_compat_dict(self, all_marker_ids: Sequence[str] = (), *, fmt: str = "svhp") -> dict:
        """导出进度字典：
        - fmt == 'svhp'：SVHP 完整备份 JSON（含 collected / history / skipped / notes）；
        - fmt == 'flat'：外部地图包网页版兼容的 {marker_id: true/false} 扁平字典。
        """
        if fmt == "flat":
            ids = sorted(set(str(x).strip() for x in all_marker_ids if str(x).strip()) | self.collected)
            return {mid: (mid in self.collected) for mid in ids}
        out = {
            "collected": sorted(self.collected),
            "history": list(self.history[-200:]),
            "skipped": sorted(self.skipped),
            "notes": {k: v for k, v in sorted(self.notes.items()) if v},
        }
        if self.coord_overrides:
            out["coord_overrides"] = {
                k: [round(float(xy[0]), 2), round(float(xy[1]), 2)]
                for k, xy in sorted(self.coord_overrides.items())
            }
        active_batch = [mid for mid in self.last_batch if mid in self.collected]
        if active_batch:
            out["last_batch"] = active_batch
        return out

    @staticmethod
    def _parse_coord_overrides(raw) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        if not isinstance(raw, dict):
            return out
        raw_ov = raw.get("coord_overrides")
        if not isinstance(raw_ov, dict):
            return out
        for k, v in raw_ov.items():
            ks = str(k or "").strip()
            if ks and isinstance(v, (list, tuple)) and len(v) >= 2:
                try:
                    out[ks] = (round(float(v[0]), 2), round(float(v[1]), 2))
                except (TypeError, ValueError):
                    continue
        return out

    @staticmethod
    def _parse_last_batch(raw, valid_collected: set[str]) -> list[str]:
        if not isinstance(raw, dict) or not isinstance(raw.get("last_batch"), list):
            return []
        out: list[str] = []
        seen: set[str] = set()
        for x in raw["last_batch"]:
            ks = str(x or "").strip()
            if ks and ks in valid_collected and ks not in seen:
                seen.add(ks)
                out.append(ks)
        return out

    @staticmethod
    def _merge_notes_dict(target: dict[str, str], raw_notes) -> None:
        if not isinstance(raw_notes, dict):
            return
        for k, v in raw_notes.items():
            ks = str(k or "").strip()
            vs = str(v or "").strip()
            if ks and vs:
                target[ks] = vs

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.export_compat_dict(fmt="svhp")
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _parse_compat_payload(raw) -> tuple[set[str], list[str], set[str], dict[str, str]]:
        """自适应解析 SVHP 原生 JSON、外部网页 {id: bool, __notes}、外层 {progress, notes} 或纯 ID 数组。"""
        col: set[str] = set()
        hist: list[str] = []
        skipped: set[str] = set()
        notes: dict[str, str] = {}

        if isinstance(raw, list):
            for x in raw:
                if isinstance(x, str) and x.strip():
                    col.add(x.strip())
            return col, hist, skipped, notes

        if not isinstance(raw, dict):
            return col, hist, skipped, notes

        # 情况 1：SVHP 原生格式（含 "collected" 列表）
        if "collected" in raw and isinstance(raw.get("collected"), list):
            col = {str(x).strip() for x in raw.get("collected", []) if str(x).strip()}
            hist = [str(x).strip() for x in raw.get("history", []) if str(x).strip() in col]
            if isinstance(raw.get("skipped"), list):
                skipped = {str(x).strip() for x in raw.get("skipped", []) if str(x).strip() and str(x).strip() not in col}
            CollectionProgress._merge_notes_dict(notes, raw.get("notes"))
            CollectionProgress._merge_notes_dict(notes, raw.get("__notes"))
            return col, hist, skipped, notes

        # 情况 2：外部地图包外层包裹 {"progress": {...}, "notes": {...}}
        if "progress" in raw and isinstance(raw.get("progress"), (dict, list)):
            p_raw = raw["progress"]
            if isinstance(p_raw, list):
                col = {str(x).strip() for x in p_raw if isinstance(x, str) and x.strip()}
            else:
                for k, v in p_raw.items():
                    ks = str(k).strip()
                    if ks and not ks.startswith("__") and bool(v):
                        col.add(ks)
            CollectionProgress._merge_notes_dict(notes, raw.get("notes"))
            CollectionProgress._merge_notes_dict(notes, raw.get("__notes"))
            return col, hist, skipped, notes

        # 情况 3：外部地图包扁平字典 {marker_id: true/false}（完整兼容 Gucia 离线网页版 __idScheme / __notes）
        CollectionProgress._merge_notes_dict(notes, raw.get("notes"))
        CollectionProgress._merge_notes_dict(notes, raw.get("__notes"))
        for k, v in raw.items():
            ks = str(k).strip()
            if not ks or ks.startswith("__") or ks == "notes":
                continue
            if isinstance(v, bool):
                if v:
                    col.add(ks)
            elif isinstance(v, (int, float)) and v in (0, 1):
                if int(v) == 1:
                    col.add(ks)
        return col, hist, skipped, notes

    def import_progress_json(self, path: Path, *, mode: str = "merge") -> tuple[int, int]:
        """从本地 JSON 导入进度，支持 merge（合并）或 replace（覆盖替换）。

        返回 (新增已收集数量, 当前总已收集数量)；本次导入/合并的备注条数记录于 last_import_notes_count。
        """
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        in_col, in_hist, in_skip, in_notes = self._parse_compat_payload(raw)
        in_ov = self._parse_coord_overrides(raw)
        if mode == "replace":
            prev_col = set(self.collected)
            self.collected = set(in_col)
            self.history = list(in_hist)
            self.skipped = set(in_skip) - self.collected
            self.notes = dict(in_notes)
            self.coord_overrides = dict(in_ov)
            self.last_batch = []
            self.last_import_notes_count = len(self.notes)
            added = len(self.collected - prev_col)
            return added, len(self.collected)
        # merge 模式
        added = 0
        for mid in sorted(in_col):
            if mid not in self.collected:
                self.collected.add(mid)
                self.skipped.discard(mid)
                added += 1
        for mid in in_skip:
            if mid not in self.collected:
                self.skipped.add(mid)
        notes_merged = sum(1 for k, v in in_notes.items() if self.notes.get(k) != v)
        for k, v in in_notes.items():
            self.notes[k] = v
        self.last_import_notes_count = notes_merged
        for k, v in in_ov.items():
            self.coord_overrides[k] = v
        return added, len(self.collected)

    @classmethod
    def load_json(cls, path: Path) -> CollectionProgress:
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            col, hist, skipped, notes = cls._parse_compat_payload(raw)
            ov = cls._parse_coord_overrides(raw)
            last_batch = cls._parse_last_batch(raw, col)
            return cls(
                collected=col,
                history=hist,
                skipped=skipped,
                notes=notes,
                coord_overrides=ov,
                last_batch=last_batch,
            )
        except Exception:
            return cls()
