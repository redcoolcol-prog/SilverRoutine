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
