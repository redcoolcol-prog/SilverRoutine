"""统一视觉识别层：文本归一化、ROI 局部 OCR（懒加载）、OpenCV 模板匹配。"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from svhp.coords import NormBox, crop_roi

# 限制 OpenCV 内部线程池规模，避免与 UE5 游戏争抢全部 CPU 核心导致风扇满转
try:
    if cv2.getNumThreads() > 2:
        cv2.setNumThreads(2)
except Exception:
    pass

_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """全半角统一、去空白与标点并大写，用于稳定比对 OCR 文本。"""
    s = unicodedata.normalize("NFKC", str(text or ""))
    return _STRIP_RE.sub("", s).upper()


@dataclass(frozen=True)
class OcrBox:
    text: str
    confidence: float
    # 四点框（位于输入图像坐标系下）
    box: tuple[tuple[int, int], ...]

    @property
    def center(self) -> tuple[int, int]:
        if not self.box:
            return (0, 0)
        xs = [p[0] for p in self.box]
        ys = [p[1] for p in self.box]
        return int(round(sum(xs) / len(xs))), int(round(sum(ys) / len(ys)))

    @property
    def norm_text(self) -> str:
        return normalize_text(self.text)


@dataclass(frozen=True)
class MatchResult:
    label: str
    confidence: float
    center: tuple[int, int]             # 参考画布像素坐标
    rect: tuple[int, int, int, int]     # (x0, y0, x1, y1)
    source: str                         # ocr / template


def find_text(
    lines: list[OcrBox],
    targets: str | list[str] | tuple[str, ...],
    *,
    min_confidence: float = 0.65,
    exact: bool = False,
) -> MatchResult | None:
    """在 OCR 结果中查找置信度最高的匹配文本。"""
    cand = [targets] if isinstance(targets, str) else list(targets)
    norm_targets = [normalize_text(t) for t in cand if normalize_text(t)]
    if not norm_targets:
        return None

    best: OcrBox | None = None
    for line in lines:
        if line.confidence < min_confidence:
            continue
        nt = line.norm_text
        if not nt:
            continue
        hit = any((nt == t) if exact else (t in nt) for t in norm_targets)
        if hit and (best is None or line.confidence > best.confidence):
            best = line

    if best is None:
        return None
    if best.box:
        xs = [p[0] for p in best.box]
        ys = [p[1] for p in best.box]
        rect = (min(xs), min(ys), max(xs), max(ys))
    else:
        cx, cy = best.center
        rect = (cx, cy, cx, cy)
    return MatchResult(label=best.text, confidence=best.confidence, center=best.center, rect=rect, source="ocr")


@dataclass(frozen=True)
class _OcrCacheEntry:
    thumb: np.ndarray
    thumb_bytes: bytes
    result: tuple[OcrBox, ...]


def _roi_thumb(bgr: np.ndarray) -> np.ndarray:
    """将 ROI 降采样为极小灰度指纹（宽图 64×16，其余 32×32）。"""
    h, w = bgr.shape[:2]
    size = (64, 16) if w >= h * 2 else (32, 32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


class OcrEngine:
    """懒加载本地 RapidOCR 单例封装（支持 ROI 局部识别与轻量帧差指纹缓存）。"""

    def __init__(
        self,
        *,
        cache_enabled: bool = True,
        cache_size: int = 32,
        cache_mae_threshold: float = 1.5,
        cache_changed_ratio: float = 0.015,
    ) -> None:
        self._engine: Any | None = None
        self._lock = threading.Lock()
        self.cache_enabled = bool(cache_enabled)
        self.cache_size = max(1, int(cache_size))
        self.cache_mae_threshold = max(0.0, float(cache_mae_threshold))
        self.cache_changed_ratio = max(0.0, float(cache_changed_ratio))
        self._cache: OrderedDict[tuple[Any, ...], _OcrCacheEntry] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    def cache_stats(self) -> dict[str, int | bool]:
        """返回当前 ROI OCR 指纹缓存统计（供诊断报告使用）。"""
        with self._lock:
            return {
                "enabled": self.cache_enabled,
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "size": len(self._cache),
                "capacity": self.cache_size,
            }

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def _is_similar_thumb(self, thumb: np.ndarray, thumb_bytes: bytes, entry: _OcrCacheEntry) -> bool:
        if thumb_bytes == entry.thumb_bytes:
            return True
        if self.cache_mae_threshold <= 0.0 or thumb.shape != entry.thumb.shape:
            return False
        diff = np.abs(thumb.astype(np.int16) - entry.thumb.astype(np.int16))
        if float(np.mean(diff)) > self.cache_mae_threshold:
            return False
        # 防止大 ROI 里局部出现小按钮/数字变化却被整体均值稀释
        changed = float(np.count_nonzero(diff > 12)) / float(diff.size)
        return changed <= self.cache_changed_ratio

    def _load(self) -> Any:
        if self._engine is None:
            from rapidocr import RapidOCR

            # 关键性能优化：默认 limit_type='min'+736 会把小 ROI 暴放大到 3000+px，导致单次 OCR 耗时 5s。
            # 改为 limit_type='max'+960 并关闭用不到的方向分类器，小 ROI 热调用可从 5.0s 降至 ~0.11s（提速 >40 倍）。
            # 同时将 intra_op 线程收敛至 2，减轻与 UE5 游戏争核及 ONNX Runtime 线程自旋带来的发热与风扇噪音。
            fast_params = {
                "Global.use_cls": False,
                "Global.log_level": "warning",
                "Det.limit_type": "max",
                "Det.limit_side_len": 960,
                "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
            try:
                self._engine = RapidOCR(params=fast_params)
            except TypeError:
                self._engine = RapidOCR()
        return self._engine

    def _infer_target(self, target: np.ndarray, offset_x: int, offset_y: int) -> list[OcrBox]:
        rgb = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
        engine = self._load()
        result = engine(rgb)

        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)
        boxes = getattr(result, "boxes", None)
        if not txts:
            return []

        items: list[OcrBox] = []
        for i, text in enumerate(txts):
            s = str(text).strip()
            if not s:
                continue
            try:
                conf = float(scores[i])
            except Exception:
                conf = 0.0
            pts: tuple[tuple[int, int], ...] = ()
            try:
                arr = np.asarray(boxes[i], dtype=float).reshape(-1, 2)
                pts = tuple(
                    (int(round(float(x))) + offset_x, int(round(float(y))) + offset_y)
                    for x, y in arr
                )
            except Exception:
                pts = ()
            items.append(OcrBox(text=s, confidence=conf, box=pts))

        items.sort(key=lambda b: (b.box[0][1] if b.box else 10**9, b.center[0]))
        return items

    def read(
        self,
        image: np.ndarray,
        *,
        roi: NormBox | None = None,
        use_cache: bool | None = None,
    ) -> list[OcrBox]:
        if image is None or image.size == 0:
            return []
        offset_x, offset_y = 0, 0
        target = image
        if roi is not None:
            target, (offset_x, offset_y) = crop_roi(image, roi)

        allow_cache = self.cache_enabled if use_cache is None else bool(use_cache)
        roi_key = tuple(round(float(v), 4) for v in roi) if roi is not None else None
        cache_key = (roi_key, int(offset_x), int(offset_y), int(target.shape[0]), int(target.shape[1]))
        thumb = _roi_thumb(target) if (allow_cache or self.cache_enabled) else None
        thumb_bytes = thumb.tobytes() if thumb is not None else b""

        with self._lock:
            if allow_cache and thumb is not None:
                entry = self._cache.get(cache_key)
                if entry is not None and self._is_similar_thumb(thumb, thumb_bytes, entry):
                    self._cache.move_to_end(cache_key)
                    self._cache_hits += 1
                    return list(entry.result)
            self._cache_misses += 1
            items = self._infer_target(target, offset_x, offset_y)
            if self.cache_enabled and thumb is not None:
                self._cache[cache_key] = _OcrCacheEntry(
                    thumb=thumb.copy(),
                    thumb_bytes=thumb_bytes,
                    result=tuple(items),
                )
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            return items


_DEFAULT_OCR_LOCK = threading.Lock()
_DEFAULT_OCR_ENGINE: OcrEngine | None = None


def get_default_ocr_engine() -> OcrEngine:
    """获取进程级共享默认 OcrEngine 单例（懒加载模型、内部带锁线程安全，避免多处重复建线程池与重复加载）。"""
    global _DEFAULT_OCR_ENGINE
    if _DEFAULT_OCR_ENGINE is None:
        with _DEFAULT_OCR_LOCK:
            if _DEFAULT_OCR_ENGINE is None:
                _DEFAULT_OCR_ENGINE = OcrEngine()
    return _DEFAULT_OCR_ENGINE


def load_template(path: str | Path) -> np.ndarray:
    """读取模板 PNG（支持中文路径）。"""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取模板图片: {path}")
    return img


def match_template(
    image: np.ndarray,
    template: np.ndarray | str | Path,
    *,
    roi: NormBox | None = None,
    threshold: float = 0.82,
    scales: tuple[float, ...] = (1.0,),
    label: str = "template",
) -> MatchResult | None:
    """OpenCV 归一化互相关模板匹配（支持 ROI 与可选多尺度）。"""
    tpl = load_template(template) if isinstance(template, (str, Path)) else template
    if image is None or tpl is None or image.size == 0 or tpl.size == 0:
        return None

    offset_x, offset_y = 0, 0
    haystack = image
    if roi is not None:
        haystack, (offset_x, offset_y) = crop_roi(image, roi)

    hh, hw = haystack.shape[:2]
    best_score = -1.0
    best_rect: tuple[int, int, int, int] | None = None

    for scale in scales:
        tw = max(1, int(round(tpl.shape[1] * scale)))
        th = max(1, int(round(tpl.shape[0] * scale)))
        if tw > hw or th > hh:
            continue
        cur = tpl if scale == 1.0 else cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        res = cv2.matchTemplate(haystack, cur, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) > best_score:
            best_score = float(max_val)
            x0 = offset_x + int(max_loc[0])
            y0 = offset_y + int(max_loc[1])
            best_rect = (x0, y0, x0 + tw, y0 + th)

    if best_rect is None or best_score < threshold:
        return None
    cx = (best_rect[0] + best_rect[2]) // 2
    cy = (best_rect[1] + best_rect[3]) // 2
    return MatchResult(label=label, confidence=best_score, center=(cx, cy), rect=best_rect, source="template")
