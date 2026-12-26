from __future__ import annotations

import numpy as np
import pytest

from svhp.coords import CanvasTransform, aspect_ratio_ok, crop_roi, crop_to_client, norm_to_pixel_rect


def test_aspect_ratio():
    assert aspect_ratio_ok(1920, 1080)
    assert aspect_ratio_ok(1280, 720)
    assert aspect_ratio_ok(2048, 1152)
    assert not aspect_ratio_ok(1024, 768)
    assert not aspect_ratio_ok(0, 720)


def test_crop_to_client_removes_title_bar_and_border():
    # 模拟 WGC 帧：1282×759，左/右各 1px 边框，顶部 38px 标题栏
    frame = np.zeros((759, 1282, 3), dtype=np.uint8)
    frame[38:758, 1:1281] = (10, 20, 30)
    client = crop_to_client(frame, frame_origin=(100, 50), client_origin=(101, 88), client_size=(1280, 720))
    assert client.shape == (720, 1280, 3)
    assert tuple(client[0, 0]) == (10, 20, 30)


def test_crop_to_client_rejects_out_of_bounds():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        crop_to_client(frame, (0, 0), (10, 10), (120, 80))


def test_canvas_transform_roundtrip_and_clamp():
    tf = CanvasTransform(client_origin=(100, 200), client_size=(1280, 720))
    assert tf.ref_to_client(1920 / 2, 1080 / 2) == (640, 360)
    assert tf.ref_to_screen(960, 540) == (740, 560)
    rx, ry = tf.client_to_ref(640, 360)
    assert abs(rx - 960) < 0.01 and abs(ry - 540) < 0.01
    # 越界坐标应被安全钳制到客户区内
    assert tf.ref_to_client(9999, -50) == (1279, 0)
    assert tf.norm_to_screen(0.5, 0.5) == (740, 560)


def test_crop_roi_and_validation():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img[540:810, 480:960] = 255
    patch, (ox, oy) = crop_roi(img, (0.25, 0.5, 0.5, 0.75))
    assert (ox, oy) == (480, 540)
    assert patch.shape == (270, 480, 3)
    assert int(patch.mean()) == 255
    with pytest.raises(ValueError):
        norm_to_pixel_rect((0.8, 0.1, 0.2, 0.9), 1920, 1080)
