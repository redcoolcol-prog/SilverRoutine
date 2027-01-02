from __future__ import annotations

import numpy as np

from svhp.vision import OcrBox, OcrEngine, find_text, match_template, normalize_text


def test_normalize_text_handles_fullwidth_spaces_and_punctuation():
    assert normalize_text("ＣＬＩＣＫ　ＴＯ　ＳＴＡＲＴ！") == "CLICKTOSTART"
    assert normalize_text("  白银之城 · 1.0  ") == "白银之城10"


def test_find_text_respects_confidence_and_exact():
    lines = [
        OcrBox("CLICK TO START", 0.92, ((800, 700), (1120, 700), (1120, 740), (800, 740))),
        OcrBox("低置信开始", 0.40, ((0, 0), (10, 0), (10, 10), (0, 10))),
    ]
    hit = find_text(lines, ["CLICKTOSTART"], min_confidence=0.7)
    assert hit is not None
    assert hit.center == (960, 720)
    assert find_text(lines, ["低置信开始"], min_confidence=0.7) is None
    assert find_text(lines, ["CLICK"], exact=True) is None
    assert find_text(lines, ["CLICK"], exact=False) is not None


def test_match_template_finds_synthesized_button_with_roi():
    canvas = np.full((300, 400, 3), 30, dtype=np.uint8)
    tpl = np.zeros((40, 80, 3), dtype=np.uint8)
    tpl[:, :] = (60, 180, 240)
    tpl[10:30, 20:60] = (255, 255, 255)
    canvas[120:160, 200:280] = tpl

    hit = match_template(canvas, tpl, roi=(0.4, 0.3, 0.8, 0.7), threshold=0.9, label="btn")
    assert hit is not None
    assert hit.center == (240, 140)
    assert hit.confidence > 0.99

    blank = np.full((300, 400, 3), 30, dtype=np.uint8)
    assert match_template(blank, tpl, threshold=0.8) is None


def test_ocr_engine_cache_hit_miss_and_force_bypass():
    calls = [0]

    def fake_infer(_target, ox, oy):
        calls[0] += 1
        return [OcrBox(f"call-{calls[0]}", 0.95, ((ox + 10, oy + 10), (ox + 50, oy + 10)))]

    ocr = OcrEngine(cache_enabled=True, cache_size=4, cache_mae_threshold=1.5, cache_changed_ratio=0.015)
    ocr._infer_target = fake_infer  # type: ignore[method-assign]

    img = np.full((180, 320, 3), 40, dtype=np.uint8)
    roi = (0.1, 0.1, 0.9, 0.5)

    r1 = ocr.read(img, roi=roi)
    r2 = ocr.read(img, roi=roi)
    assert r1[0].text == "call-1"
    assert r2[0].text == "call-1"
    assert calls[0] == 1

    # 极轻微全图流光/压缩偏移（灰度 +1）应仍命中缓存
    slight = np.clip(img.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    r3 = ocr.read(slight, roi=roi)
    assert r3[0].text == "call-1"
    assert calls[0] == 1

    # 局部出现明显变化（模拟小弹窗/数字变化）必须立即失效重算
    changed = img.copy()
    changed[30:55, 80:140] = 240
    r4 = ocr.read(changed, roi=roi)
    assert r4[0].text == "call-2"
    assert calls[0] == 2

    # use_cache=False 强制绕过缓存重读
    r5 = ocr.read(changed, roi=roi, use_cache=False)
    assert r5[0].text == "call-3"
    assert calls[0] == 3

    stats = ocr.cache_stats()
    assert stats["enabled"] is True
    assert stats["hits"] == 2
    assert stats["misses"] == 3
    assert stats["size"] == 1


def test_ocr_engine_cache_lru_capacity_and_offset_preserved():
    calls = [0]

    def fake_infer(_target, ox, oy):
        calls[0] += 1
        return [OcrBox(f"hit-{calls[0]}", 0.9, ((ox, oy), (ox + 10, oy + 10)))]

    ocr = OcrEngine(cache_enabled=True, cache_size=2)
    ocr._infer_target = fake_infer  # type: ignore[method-assign]

    img = np.full((200, 200, 3), 20, dtype=np.uint8)
    ocr.read(img, roi=(0.0, 0.0, 0.5, 0.5))
    ocr.read(img, roi=(0.5, 0.0, 1.0, 0.5))
    # 再次访问第 1 个 ROI，使其变为最近使用，淘汰第 2 个
    res = ocr.read(img, roi=(0.0, 0.0, 0.5, 0.5))
    assert res[0].text == "hit-1"
    ocr.read(img, roi=(0.0, 0.5, 0.5, 1.0))

    stats = ocr.cache_stats()
    assert stats["size"] == 2
    assert stats["capacity"] == 2
    assert stats["hits"] == 1
    assert calls[0] == 3

    # 第 2 个已被 LRU 淘汰，重新读必须 miss
    ocr.read(img, roi=(0.5, 0.0, 1.0, 0.5))
    assert calls[0] == 4


def test_default_ocr_engine_is_shared_singleton():
    from svhp.vision import OcrEngine as CurrentOcrEngine, get_default_ocr_engine

    e1 = get_default_ocr_engine()
    e2 = get_default_ocr_engine()
    assert e1 is e2
    assert isinstance(e1, CurrentOcrEngine)


def test_detect_ort_gpu_provider_auto_dml_cuda_and_cpu(monkeypatch):
    import sys
    import types
    from svhp.vision import detect_ort_gpu_provider

    fake_ort = types.SimpleNamespace(get_available_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    p, cfg = detect_ort_gpu_provider("auto")
    assert p == "DmlExecutionProvider"
    assert cfg == {"EngineConfig.onnxruntime.use_dml": True}

    p_cpu, cfg_cpu = detect_ort_gpu_provider("cpu")
    assert p_cpu == "CPUExecutionProvider"
    assert cfg_cpu == {}

    fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    p_cuda, cfg_cuda = detect_ort_gpu_provider("auto")
    assert p_cuda == "CUDAExecutionProvider"
    assert cfg_cuda == {"EngineConfig.onnxruntime.use_cuda": True}

    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    p_fb, cfg_fb = detect_ort_gpu_provider("dml")
    assert p_fb == "CPUExecutionProvider"
    assert cfg_fb == {}


def test_ocr_engine_scale_down_rescales_boxes_and_skips_cache_when_disabled():
    from types import SimpleNamespace
    from svhp.vision import OcrEngine

    ocr = OcrEngine(cache_enabled=True, cache_size=4)
    seen_shapes: list[tuple[int, int]] = []

    def _fake_engine(rgb):
        seen_shapes.append((rgb.shape[0], rgb.shape[1]))
        return SimpleNamespace(
            txts=["化解"],
            scores=[0.98],
            boxes=[[[60.0, 45.0], [120.0, 45.0], [120.0, 75.0], [60.0, 75.0]]],
        )

    ocr._engine = _fake_engine
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    # ROI (0.2, 0.3, 0.6, 0.7) -> 400x400, offset=(200, 300), scale=0.5 -> 200x200
    boxes = ocr.read(img, roi=(0.2, 0.3, 0.6, 0.7), use_cache=False, scale=0.5)
    assert seen_shapes == [(200, 200)]
    assert len(boxes) == 1
    assert boxes[0].text == "化解"
    # (60..120)*2 + 200 = 320..440 -> center x=380; (45..75)*2 + 300 = 390..450 -> center y=420
    assert boxes[0].center == (380, 420)
    assert ocr.cache_stats()["size"] == 0


def test_performance_mode_toggle_and_ocr_read_many():
    import queue
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from svhp.config import is_high_performance_mode, set_performance_mode
    from svhp.vision import OcrEngine

    prev = is_high_performance_mode()
    try:
        # 关闭高性能模式：顺序回退
        assert set_performance_mode(False) is False
        assert is_high_performance_mode() is False
        ocr_seq = OcrEngine(cache_enabled=False)
        ocr_seq._engine = lambda rgb: SimpleNamespace(
            txts=[f"{rgb.shape[1]}x{rgb.shape[0]}"],
            scores=[0.99],
            boxes=[[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]],
        )
        img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        r_seq = ocr_seq.read_many(
            img,
            [("a", (0.0, 0.0, 0.5, 0.5), 1.0), ("b", (0.5, 0.5, 1.0, 1.0), 0.5)],
        )
        assert r_seq["a"][0].text == "500x500"
        assert r_seq["b"][0].text == "250x250"

        # 开启高性能模式：并行池执行 + 缓存复用
        assert set_performance_mode(True) is True
        assert is_high_performance_mode() is True
        ocr_par = OcrEngine(cache_enabled=True, cache_size=8)
        q: queue.Queue = queue.Queue()
        calls = [0]

        def _make_fake():
            def _fn(rgb):
                calls[0] += 1
                return SimpleNamespace(
                    txts=[f"ok-{rgb.shape[1]}"],
                    scores=[0.95],
                    boxes=[[[2.0, 2.0], [12.0, 2.0], [12.0, 12.0], [2.0, 12.0]]],
                )
            return _fn

        q.put(_make_fake())
        q.put(_make_fake())
        ocr_par._pool_engines = q
        ocr_par._pool_executor = ThreadPoolExecutor(max_workers=2)
        try:
            r1 = ocr_par.read_many(
                img,
                [("k1", (0.0, 0.0, 0.4, 0.4), 1.0), ("k2", (0.4, 0.4, 0.9, 0.9), 1.0)],
            )
            assert r1["k1"][0].text == "ok-400"
            assert r1["k2"][0].text == "ok-500"
            assert calls[0] == 2
            # 同一图像再次调用应直接命中缓存，不增加推理次数
            r2 = ocr_par.read_many(
                img,
                [("k1", (0.0, 0.0, 0.4, 0.4), 1.0), ("k2", (0.4, 0.4, 0.9, 0.9), 1.0)],
            )
            assert r2["k1"][0].text == "ok-400"
            assert calls[0] == 2
        finally:
            ocr_par._pool_executor.shutdown(wait=True)
    finally:
        set_performance_mode(prev)


def test_ocr_engine_thread_limit_unload_and_lazy_reload(monkeypatch):
    """验证 OcrEngine 线程限流、加锁安全卸载释放内存与下次 read() 透明懒重载（纯离线 mock）。"""
    import numpy as np
    from svhp.vision import OcrEngine, apply_perf_to_ocr

    load_calls: list[int] = []

    class _FakeInner:
        def __call__(self, _rgb):
            class _R:
                txts = ["测试文本"]
                scores = [0.99]
                boxes = [[[0, 0], [40, 0], [40, 20], [0, 20]]]

            return _R()

    eng = OcrEngine(ocr_threads=2)

    def _fake_load():
        if eng._pending_reload and eng._engine is not None:
            eng._engine = None
            eng._pending_reload = False
        if eng._engine is None:
            load_calls.append(eng.thread_limit)
            eng._engine = _FakeInner()
            eng._loaded_threads = eng.thread_limit
        return eng._engine

    monkeypatch.setattr(eng, "_load", _fake_load)
    img = np.zeros((100, 200, 3), dtype=np.uint8)

    # 未加载时 unload 安全返回 False
    assert eng.is_loaded is False
    assert eng.unload() is False

    # 首次 read 懒加载
    res1 = eng.read(img, use_cache=False)
    assert res1 and res1[0].text == "测试文本"
    assert eng.is_loaded is True
    assert load_calls == [2]

    # 降为 1 线程后标记待重载，再次 read 自动按新线程数重载
    assert eng.set_thread_limit(1) == 1
    assert eng.thread_limit == 1
    res2 = eng.read(img, use_cache=False)
    assert res2 and load_calls == [2, 1]

    # 空闲卸载释放引用并清空缓存，下次 read 自动透明重载
    assert eng.unload() is True
    assert eng.is_loaded is False
    assert eng.cache_stats()["size"] == 0
    res3 = eng.read(img, use_cache=False)
    assert res3 and eng.is_loaded is True
    assert load_calls == [2, 1, 1]

    # 进程级助手夹紧边界且不报错
    assert apply_perf_to_ocr(1) == 1
    assert apply_perf_to_ocr(99) == 4
    assert apply_perf_to_ocr(2) == 2


def test_ocr_engine_release_pool_and_fast_capture_mode_compat():
    """验证并行 OCR 池释放（release_pool / unload）及 fast_capture_mode 兼容 MSS/离线图源。"""
    import queue
    from concurrent.futures import ThreadPoolExecutor
    from svhp.capture import ImageFileSource, MssClientSource, fast_capture_mode
    from svhp.vision import OcrEngine

    eng = OcrEngine(cache_enabled=False)
    q: queue.Queue = queue.Queue()
    q.put(object())
    eng._pool_engines = q
    eng._pool_executor = ThreadPoolExecutor(max_workers=1)
    eng._pool_workers = 1
    assert eng.is_loaded is True
    assert eng.release_pool() is True
    assert eng.is_loaded is False
    assert eng.release_pool() is False

    # unload() 也必须同步释放并行池
    q2: queue.Queue = queue.Queue()
    q2.put(object())
    eng._pool_engines = q2
    eng._pool_executor = ThreadPoolExecutor(max_workers=1)
    eng._pool_workers = 1
    assert eng.unload() is True
    assert eng.is_loaded is False

    # fast_capture_mode 对 ImageFileSource 与 MssClientSource 安全无异常
    img_src = ImageFileSource(np.zeros((1080, 1920, 3), dtype=np.uint8))
    mss_src = MssClientSource(12345)
    with fast_capture_mode(img_src, 0.016):
        pass
    with fast_capture_mode(mss_src, 0.016):
        pass
