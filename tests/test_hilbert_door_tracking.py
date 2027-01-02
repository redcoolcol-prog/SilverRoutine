"""纯合成画面验证寻门测量，不加载游戏素材、OCR 模型或实机输入。"""

import math

import cv2
import numpy as np
import pytest

from svhp.activities.hilbert.door_nav import DoorNavigator, select_best_door
from svhp.activities.hilbert.door_tracking import LabelLock, estimate_pitch, read_nav_labels
from svhp.activities.hilbert.vision import (
    DEFAULT_LAYOUT,
    DoorMarker,
    _parse_room_progress_from_lines,
    find_blue_checkout_portal,
    is_still_door_select,
)
from svhp.vision import OcrBox, OcrEngine


def _canvas():
    return np.full((1080, 1920, 3), 35, np.uint8)


def _text(image, pos, scale, text="AB"):
    cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), 2, cv2.LINE_AA)


def _box(text, x, y):
    return OcrBox(text, 0.99, ((x - 10, y - 5), (x + 10, y - 5), (x + 10, y + 5), (x - 10, y + 5)))


@pytest.mark.parametrize("pitch", [-24, -10, 0, 7, 18, 34])
def test_pitch_and_parallax_invariant_at_same_depth(pitch):
    image = _canvas()
    slope = math.tan(math.radians(pitch))
    for x in (140, 300, 440, 1180, 1380, 1580, 1780):
        points = [(round(x - (x - 960) * (y - 540) * slope / 1075), y) for y in (250, 780)]
        cv2.line(image, *points, (220, 220, 220), 4)
    measured = estimate_pitch(image)
    assert measured == pytest.approx(pitch, abs=0.6)
    nav = DoorNavigator(camera_wide=True, pitch_deg=measured)
    # 固定深度时，俯仰只改变门牌在地平线上的投影，角色行进轴不应左右漂移。
    y = round(1080 * (0.5 - 0.80 * slope - 0.18))
    assert nav.aim_at((891, y), image) == pytest.approx((0.26, 0.0), abs=0.01)


def test_single_line_or_blank_has_no_pitch():
    image = _canvas()
    assert estimate_pitch(image) is None
    cv2.line(image, (1400, 100), (1440, 850), (230, 230, 230), 3)
    assert estimate_pitch(image) is None


def test_current_label_tracks_zoom_and_ignores_actor_height_and_other_glyphs():
    image = _canvas()
    _text(image, (904, 420), 0.77)
    marker = DoorMarker("战斗", "战斗", (919, 412), 0.99)
    lock = LabelLock.acquire(image, marker)
    assert lock is not None
    for baseline, scale, actor_top in [(388, 0.91, 490), (331, 1.1, 180), (232, 1.25, 310)]:
        new = _canvas()
        cv2.rectangle(new, (560, actor_top), (780, 1079), (100, 20, 95), -1)
        _text(new, (884, baseline), 1.0, "XY")
        assert lock.locate(new) is None
        _text(new, (956, baseline), scale)
        found = lock.locate(new)
        assert found is not None and found.kind == "战斗"
        assert 960 < found.center[0] < 990
        assert 6 < baseline - found.center[1] < 20


def test_packed_ocr_maps_rows_to_screen_and_only_selects_labels(monkeypatch):
    image = _canvas()
    _text(image, (600, 355), 0.91)
    _text(image, (1400, 490), 0.91)
    _text(image, (142, 190), 0.91)  # 左上任务栏
    ocr = OcrEngine()
    calls = []

    def read(strip, **kwargs):
        calls.append(strip.shape)
        return [_box("补给商店", 136, 32), _box("战斗", 136, 96), _box("钩索", 136, 100)]

    monkeypatch.setattr(ocr, "read", read)
    doors = read_nav_labels(image, ocr, DEFAULT_LAYOUT)
    assert calls == [(128, 272, 3)]
    assert sorted(d.center for d in doors) == [(618, 345), (1418, 480)]
    assert select_best_door(doors, ("战斗", "补给商店")).kind == "战斗"


@pytest.mark.parametrize("task_visible", [True, False])
def test_door_task_reads_single_line_first_then_rechecks_hud(monkeypatch, task_visible):
    ocr = OcrEngine()
    calls = []

    def read(image, *, roi, use_cache, **kwargs):
        assert not use_cache
        calls.append(roi)
        if task_visible or roi == DEFAULT_LAYOUT.roi_run_hud:
            return [_box("选择一扇门", 120, 305)]
        return []

    monkeypatch.setattr(ocr, "read", read)
    assert is_still_door_select(_canvas(), ocr)
    expected = [DEFAULT_LAYOUT.roi_door_task]
    if not task_visible:
        expected.append(DEFAULT_LAYOUT.roi_run_hud)
    assert calls == expected


def test_fast_scan_skips_hud_but_keeps_door_in_middle(monkeypatch):
    image = _canvas()
    for pos in ((100, 890), (1720, 420), (890, 355)):
        _text(image, pos, 0.91)
    ocr = OcrEngine()

    def read(strip, **kwargs):
        assert strip.shape == (64, 272, 3)
        return [_box("战斗", 136, 32)]

    monkeypatch.setattr(ocr, "read", read)
    doors = read_nav_labels(image, ocr, DEFAULT_LAYOUT, full_fallback=False)
    assert len(doors) == 1 and 890 < doors[0].center[0] < 940


def test_unusual_label_color_falls_back_to_world_ocr(monkeypatch):
    image = _canvas()
    ocr = OcrEngine()

    def read(img, *, roi, **kwargs):
        assert img is image and roi == DEFAULT_LAYOUT.roi_world_markers
        return [_box("首领战斗", 884, 381), _box("钩索", 902, 153)]

    monkeypatch.setattr(ocr, "read", read)
    assert read_nav_labels(image, ocr, DEFAULT_LAYOUT, full_fallback=False) == []
    assert read_nav_labels(image, ocr, DEFAULT_LAYOUT)[0].kind == "首领战斗"


def test_ocr_rechecks_missing_priority_even_when_neighbor_is_readable(monkeypatch):
    image = _canvas()
    _text(image, (1300, 378), 0.91)
    ocr = OcrEngine()
    calls = []

    def read(img, **kwargs):
        calls.append(img.shape)
        if img is image:
            return [_box("战斗", 936, 390), _box("随机事件", 1318, 368)]
        return [_box("随机事件", 136, 32)]

    monkeypatch.setattr(ocr, "read", read)
    doors = read_nav_labels(image, ocr, DEFAULT_LAYOUT, expected_kind="战斗")
    assert [d.kind for d in doors] == ["随机事件", "战斗"]
    assert select_best_door(doors, ("战斗", "随机事件")).center == (936, 390)
    assert len(calls) == 2
    calls.clear()
    doors = read_nav_labels(image, ocr, DEFAULT_LAYOUT, expected_kind="随机事件")
    assert [d.kind for d in doors] == ["随机事件"]
    assert len(calls) == 1


def test_enemy_counter_cannot_advance_room():
    assert _parse_room_progress_from_lines([_box("击败所有敌人 10/12", 100, 175)]) is None
    assert _parse_room_progress_from_lines([_box("击败所有敌人", 100, 175), _box("0/12", 160, 175)]) is None
    assert _parse_room_progress_from_lines([_box("进度", 100, 100), _box("10/12", 100, 175)]) == (10, 12)


def test_faint_checkout_portal_not_hair_or_chest():
    image = _canvas()
    image[400:475, 605:648] = (132, 102, 98)
    image[545:560, 1450:1510] = (205, 160, 158)
    assert find_blue_checkout_portal(image) is None
    # 大厅远端退房门在强光下只有少量高亮纹路，门体亮度约 149。
    image[502:570, 1335:1371] = (149, 110, 111)
    image[502:570:5, 1335:1371] = (181, 143, 142)
    assert find_blue_checkout_portal(image) == (1353, 536)
