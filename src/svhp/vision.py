"""统一视觉识别层：文本归一化、ROI 局部 OCR（懒加载）、OpenCV 模板匹配。"""

from __future__ import annotations

import gc
import logging
import os
import queue
import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from svhp.config import is_high_performance_mode
from svhp.coords import NormBox, crop_roi

log = logging.getLogger(__name__)

# 限制 OpenCV 内部线程池规模，避免与 UE5 游戏争抢全部 CPU 核心导致风扇满转
try:
    if is_high_performance_mode():
        _init_cores = os.cpu_count() or 8
        cv2.setNumThreads(min(8, max(4, _init_cores // 4)))
    elif cv2.getNumThreads() > 2:
        cv2.setNumThreads(2)
except Exception:
    pass


def _default_cpu_threads() -> int:
    """在避免与 UE5 争抢全部核心的前提下，为 OCR 分配合适线程数（高性能模式提升至 4~8）。"""
    cores = os.cpu_count() or 4
    if is_high_performance_mode():
        return min(8, max(4, cores // 4))
    return max(2, min(4, cores // 2))


def detect_ort_gpu_provider(device: str = "auto") -> tuple[str, dict[str, Any]]:
    """探测可用的 ONNX Runtime 执行后端（支持 DirectML / CUDA 自动启用，无 GPU 包时无缝回退 CPU）。

    Args:
        device: 'auto'（优先 DirectML -> CUDA -> CPU）| 'dml' | 'cuda' | 'cpu'
    """
    pref = str(device or "auto").strip().lower()
    if pref == "cpu":
        return "CPUExecutionProvider", {}

    try:
        import onnxruntime as ort

        avail = list(ort.get_available_providers())
    except Exception:
        avail = []

    if pref in ("auto", "dml") and "DmlExecutionProvider" in avail:
        return "DmlExecutionProvider", {"EngineConfig.onnxruntime.use_dml": True}
    if pref in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
        return "CUDAExecutionProvider", {"EngineConfig.onnxruntime.use_cuda": True}
    return "CPUExecutionProvider", {}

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
        device: str | None = None,
        ocr_threads: int = 2,
    ) -> None:
        self._engine: Any | None = None
        self._engine_threads: int = 0
        self._lock = threading.Lock()
        self._pool_executor: ThreadPoolExecutor | None = None
        self._pool_engines: queue.Queue[Any] | None = None
        self._pool_workers: int = 0
        self._ocr_threads = max(1, min(4, int(ocr_threads)))
        self._loaded_threads = 0
        self._pending_reload = False
        self.cache_enabled = bool(cache_enabled)
        self.cache_size = max(1, int(cache_size))
        self.cache_mae_threshold = max(0.0, float(cache_mae_threshold))
        self.cache_changed_ratio = max(0.0, float(cache_changed_ratio))
        self.device = str(device if device is not None else os.environ.get("SVHP_OCR_DEVICE", "auto")).strip().lower()
        self._active_provider: str = "CPUExecutionProvider"
        self._cache: OrderedDict[tuple[Any, ...], _OcrCacheEntry] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    @property
    def active_provider(self) -> str:
        """返回当前 OCR 引擎实际启用的 ONNX Runtime 执行后端名称。"""
        return self._active_provider

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None or self._pool_executor is not None

    @property
    def thread_limit(self) -> int:
        return self._ocr_threads

    def set_thread_limit(self, threads: int) -> int:
        """限制 OpenCV 与 RapidOCR ONNX Runtime 线程上限；若模型已加载且线程变更则标记下次重载生效。"""
        limit = max(1, min(4, int(threads)))
        if not is_high_performance_mode():
            try:
                cv2.setNumThreads(limit)
            except Exception:
                pass
        with self._lock:
            changed = limit != self._ocr_threads
            self._ocr_threads = limit
            if changed and self._engine is not None and self._loaded_threads != limit:
                self._pending_reload = True
        return limit

    def _release_pool_locked(self) -> bool:
        """在持有 self._lock 时关闭并清空高性能并行 OCR 工作池。"""
        had_pool = self._pool_executor is not None or self._pool_engines is not None
        executor = self._pool_executor
        engines = self._pool_engines
        self._pool_executor = None
        self._pool_engines = None
        self._pool_workers = 0
        if executor is not None:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                executor.shutdown(wait=False)
            except Exception:
                pass
        if engines is not None:
            while True:
                try:
                    engines.get_nowait()
                except queue.Empty:
                    break
                except Exception:
                    break
        return had_pool

    def release_pool(self) -> bool:
        """安全关闭并释放高性能并行 OCR 线程池与多实例模型，回收常驻内存。"""
        with self._lock:
            released = self._release_pool_locked()
        if released:
            gc.collect()
        return released

    def unload(self) -> bool:
        """空闲期加锁释放已加载的 RapidOCR 实例及并行工作池并回收 RAM；下次 read() 自动透明懒重载。"""
        with self._lock:
            was_loaded = self._engine is not None
            self._engine = None
            self._engine_threads = 0
            self._loaded_threads = 0
            self._pending_reload = False
            pool_released = self._release_pool_locked()
            self._cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0
        if was_loaded or pool_released:
            gc.collect()
        return was_loaded or pool_released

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

    def _build_rapidocr_instance(self, *, threads: int, limit_side_len: int) -> tuple[Any, str]:
        """构建一个 RapidOCR 实例（支持自动探测 DirectML/CUDA 并在异常时回退 CPU）。"""
        from rapidocr import RapidOCR

        # 关键性能优化：默认 limit_type='min'+736 会把小 ROI 暴放大到 3000+px，导致单次 OCR 耗时 5s。
        # 改为 limit_type='max' 并关闭用不到的方向分类器，小 ROI 热调用可降至几十毫秒。
        base_params: dict[str, Any] = {
            "Global.use_cls": False,
            "Global.log_level": "error",
            "Det.limit_type": "max",
            "Det.limit_side_len": int(limit_side_len),
            "EngineConfig.onnxruntime.intra_op_num_threads": max(1, int(threads)),
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
        provider_name, gpu_params = detect_ort_gpu_provider(self.device)
        fast_params = {**base_params, **gpu_params}
        try:
            engine = RapidOCR(params=fast_params)
            if gpu_params:
                log.info("OCR 已启用 GPU 加速后端：%s", provider_name)
            return engine, provider_name
        except Exception as exc:
            if gpu_params:
                log.warning("OCR 启用 GPU 后端 %s 失败（%s），自动回退 CPU 推理", provider_name, exc)
                try:
                    return RapidOCR(params=base_params), "CPUExecutionProvider"
                except TypeError:
                    return RapidOCR(), "CPUExecutionProvider"
            if isinstance(exc, TypeError):
                return RapidOCR(), "CPUExecutionProvider"
            raise

    def _load(self) -> Any:
        if self._pending_reload and self._engine is not None:
            self._engine = None
            self._pending_reload = False
            gc.collect()
        if self._engine is None:
            want_threads = (
                max(self._ocr_threads, _default_cpu_threads())
                if is_high_performance_mode()
                else max(1, min(4, int(self._ocr_threads)))
            )
            self._engine, self._active_provider = self._build_rapidocr_instance(
                threads=want_threads,
                limit_side_len=960,
            )
            self._engine_threads = want_threads
            self._loaded_threads = want_threads
            self._pending_reload = False
        return self._engine

    def _ensure_pool(self) -> tuple[ThreadPoolExecutor, queue.Queue[Any]]:
        """懒加载高性能并行 OCR 工作池（须在持有 self._lock 时调用）。"""
        if self._pool_executor is not None and self._pool_engines is not None:
            return self._pool_executor, self._pool_engines
        cores = os.cpu_count() or 4
        n_workers = min(4, max(2, cores // 4))
        engines: queue.Queue[Any] = queue.Queue()
        for _ in range(n_workers):
            eng, provider = self._build_rapidocr_instance(threads=2, limit_side_len=640)
            self._active_provider = provider
            engines.put(eng)
        self._pool_engines = engines
        self._pool_workers = n_workers
        self._pool_executor = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="svhp-ocr")
        log.info("高性能 OCR 并行池已就绪：%d 个并发 worker（每 worker 2 线程，Det.limit_side_len=640）", n_workers)
        return self._pool_executor, self._pool_engines

    def _infer_with_engine(
        self,
        engine: Any,
        target: np.ndarray,
        offset_x: int,
        offset_y: int,
        *,
        scale: float = 1.0,
    ) -> list[OcrBox]:
        work = target
        sx = 1.0
        sy = 1.0
        if 0.2 <= float(scale) < 0.999:
            th, tw = target.shape[:2]
            nw = max(16, int(round(tw * float(scale))))
            nh = max(16, int(round(th * float(scale))))
            if nw < tw or nh < th:
                work = cv2.resize(target, (nw, nh), interpolation=cv2.INTER_AREA)
                sx = float(nw) / float(tw)
                sy = float(nh) / float(th)
        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        result = engine(rgb)

        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)
        boxes = getattr(result, "boxes", None)
        if not txts:
            return []

        items: list[OcrBox] = []
        inv_sx = 1.0 / sx
        inv_sy = 1.0 / sy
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
                    (int(round(float(x) * inv_sx)) + offset_x, int(round(float(y) * inv_sy)) + offset_y)
                    for x, y in arr
                )
            except Exception:
                pts = ()
            items.append(OcrBox(text=s, confidence=conf, box=pts))

        items.sort(key=lambda b: (b.box[0][1] if b.box else 10**9, b.center[0]))
        return items

    def _infer_target(
        self,
        target: np.ndarray,
        offset_x: int,
        offset_y: int,
        *,
        scale: float = 1.0,
    ) -> list[OcrBox]:
        return self._infer_with_engine(self._load(), target, offset_x, offset_y, scale=scale)

    def read(
        self,
        image: np.ndarray,
        *,
        roi: NormBox | None = None,
        use_cache: bool | None = None,
        scale: float = 1.0,
    ) -> list[OcrBox]:
        if image is None or image.size == 0:
            return []
        offset_x, offset_y = 0, 0
        target = image
        if roi is not None:
            target, (offset_x, offset_y) = crop_roi(image, roi)

        allow_cache = self.cache_enabled if use_cache is None else bool(use_cache)
        scale_key = round(float(scale), 3)
        roi_key = tuple(round(float(v), 4) for v in roi) if roi is not None else None
        cache_key = (roi_key, int(offset_x), int(offset_y), int(target.shape[0]), int(target.shape[1]), scale_key)
        thumb = _roi_thumb(target) if allow_cache else None
        thumb_bytes = thumb.tobytes() if thumb is not None else b""

        with self._lock:
            if allow_cache and thumb is not None:
                entry = self._cache.get(cache_key)
                if entry is not None and self._is_similar_thumb(thumb, thumb_bytes, entry):
                    self._cache.move_to_end(cache_key)
                    self._cache_hits += 1
                    return list(entry.result)
            self._cache_misses += 1
            if 0.2 <= float(scale) < 0.999:
                items = self._infer_target(target, offset_x, offset_y, scale=scale)
            else:
                items = self._infer_target(target, offset_x, offset_y)
            if allow_cache and thumb is not None:
                self._cache[cache_key] = _OcrCacheEntry(
                    thumb=thumb.copy(),
                    thumb_bytes=thumb_bytes,
                    result=tuple(items),
                )
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            return items

    def read_many(
        self,
        image: np.ndarray,
        requests: Sequence[tuple[str, NormBox | None, float]],
        *,
        use_cache: bool | None = None,
    ) -> dict[str, list[OcrBox]]:
        """批量识别同一帧下的多个 ROI。

        高性能模式下自动启用 4-worker RapidOCR 并行池并发推理；
        非高性能模式、单请求或单测 monkeypatch 了 ``_infer_target`` 时无缝回退顺序 ``read``。
        """
        if not requests:
            return {}
        if image is None or image.size == 0:
            return {key: [] for key, _, _ in requests}

        infer_patched = (
            type(self)._infer_target is not OcrEngine._infer_target
            or "_infer_target" in self.__dict__
        )
        if not is_high_performance_mode() or len(requests) <= 1 or infer_patched:
            return {
                key: self.read(image, roi=roi, use_cache=use_cache, scale=scale)
                for key, roi, scale in requests
            }

        allow_cache = self.cache_enabled if use_cache is None else bool(use_cache)
        out: dict[str, list[OcrBox]] = {}
        pending: list[tuple[str, np.ndarray, int, int, float, tuple[Any, ...], np.ndarray | None, bytes]] = []

        # 1. 先裁剪并检查缓存（命中直接返回，避免占用并行池）
        prepared = []
        for key, roi, scale in requests:
            if roi is not None:
                target, (ox, oy) = crop_roi(image, roi)
            else:
                target, ox, oy = image, 0, 0
            scale_key = round(float(scale), 3)
            roi_key = tuple(round(float(v), 4) for v in roi) if roi is not None else None
            cache_key = (roi_key, int(ox), int(oy), int(target.shape[0]), int(target.shape[1]), scale_key)
            thumb = _roi_thumb(target) if allow_cache else None
            thumb_bytes = thumb.tobytes() if thumb is not None else b""
            prepared.append((key, target, ox, oy, float(scale), cache_key, thumb, thumb_bytes))

        with self._lock:
            for item in prepared:
                key, target, ox, oy, scale, cache_key, thumb, thumb_bytes = item
                if allow_cache and thumb is not None:
                    entry = self._cache.get(cache_key)
                    if entry is not None and self._is_similar_thumb(thumb, thumb_bytes, entry):
                        self._cache.move_to_end(cache_key)
                        self._cache_hits += 1
                        out[key] = list(entry.result)
                        continue
                self._cache_misses += 1
                pending.append(item)
            if not pending:
                return out
            executor, engines = self._ensure_pool()

        def _run_one(req: tuple[str, np.ndarray, int, int, float, tuple[Any, ...], np.ndarray | None, bytes]):
            key, target, ox, oy, scale, cache_key, thumb, thumb_bytes = req
            eng = engines.get()
            try:
                res = self._infer_with_engine(eng, target, ox, oy, scale=scale)
            finally:
                engines.put(eng)
            return key, res, cache_key, thumb, thumb_bytes

        futures = [executor.submit(_run_one, req) for req in pending]
        results = [fut.result() for fut in futures]

        with self._lock:
            for key, res, cache_key, thumb, thumb_bytes in results:
                out[key] = res
                if allow_cache and thumb is not None:
                    self._cache[cache_key] = _OcrCacheEntry(
                        thumb=thumb.copy(),
                        thumb_bytes=thumb_bytes,
                        result=tuple(res),
                    )
                    self._cache.move_to_end(cache_key)
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
        return out


_DEFAULT_OCR_LOCK = threading.Lock()
_DEFAULT_OCR_ENGINE: OcrEngine | None = None
_DEFAULT_OCR_THREADS: int = 2


def get_default_ocr_engine() -> OcrEngine:
    """获取进程级共享默认 OcrEngine 单例（懒加载模型、内部带锁线程安全，避免多处重复建线程池与重复加载）。"""
    global _DEFAULT_OCR_ENGINE
    if _DEFAULT_OCR_ENGINE is None:
        with _DEFAULT_OCR_LOCK:
            if _DEFAULT_OCR_ENGINE is None:
                _DEFAULT_OCR_ENGINE = OcrEngine(ocr_threads=_DEFAULT_OCR_THREADS)
    return _DEFAULT_OCR_ENGINE


def apply_perf_to_ocr(ocr_threads: int) -> int:
    """将低配线程上限同步至 OpenCV 与默认 OcrEngine（不触发未初始化引擎的懒加载）。"""
    global _DEFAULT_OCR_THREADS
    limit = max(1, min(4, int(ocr_threads)))
    _DEFAULT_OCR_THREADS = limit
    try:
        cv2.setNumThreads(limit)
    except Exception:
        pass
    with _DEFAULT_OCR_LOCK:
        eng = _DEFAULT_OCR_ENGINE
    if eng is not None:
        return eng.set_thread_limit(limit)
    return limit


def unload_default_ocr() -> bool:
    """空闲时安全卸载默认 OcrEngine 实例及并行池回收内存（未初始化时为安全 no-op）。"""
    with _DEFAULT_OCR_LOCK:
        eng = _DEFAULT_OCR_ENGINE
    if eng is None:
        return False
    return eng.unload()


def release_default_ocr_pool() -> bool:
    """关闭高性能识别模式时安全释放默认 OcrEngine 的并行 OCR 工作池内存。"""
    with _DEFAULT_OCR_LOCK:
        eng = _DEFAULT_OCR_ENGINE
    if eng is None:
        return False
    return eng.release_pool()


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
