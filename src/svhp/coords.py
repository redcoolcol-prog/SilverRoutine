"""坐标与画布归一化工具。

核心原则：
所有识别规则（ROI、模板匹配、OCR 位置）统一在 1920×1080 纯客户区参考画布上进行；
实际点击时再精确映射回游戏窗口的真实客户区像素或屏幕绝对坐标。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from svhp.config import ASPECT_TOLERANCE_REL, REF_HEIGHT, REF_WIDTH

# 归一化矩形：(x0, y0, x1, y1)，取值范围 [0, 1]
NormBox = tuple[float, float, float, float]
# 像素矩形：(x0, y0, x1, y1)
PixelRect = tuple[int, int, int, int]


def aspect_ratio_ok(width: int, height: int, *, target: float = 16 / 9, tol: float = ASPECT_TOLERANCE_REL) -> bool:
    """检查尺寸是否接近目标宽高比（默认 16:9，允许 ±2% 误差）。"""
    if width <= 0 or height <= 0:
        return False
    return abs((width / height) - target) <= target * tol


def crop_to_client(
    frame: np.ndarray,
    frame_origin: tuple[int, int],
    client_origin: tuple[int, int],
    client_size: tuple[int, int],
) -> np.ndarray:
    """从整窗帧（如含标题栏/边框的 WGC 帧）中精确裁出纯客户区画面。"""
    if frame is None or frame.size == 0:
        raise ValueError("输入图像为空，无法裁剪客户区")

    fh, fw = frame.shape[:2]
    cw, ch = int(client_size[0]), int(client_size[1])
    x0 = int(client_origin[0]) - int(frame_origin[0])
    y0 = int(client_origin[1]) - int(frame_origin[1])
    x1 = x0 + cw
    y1 = y0 + ch

    if cw <= 0 or ch <= 0:
        raise ValueError(f"无效客户区尺寸: {client_size}")
    if x0 < 0 or y0 < 0 or x1 > fw or y1 > fh:
        raise ValueError(
            f"客户区超出捕获帧边界: frame=({fw}x{fh}), crop=({x0},{y0})-({x1},{y1})"
        )
    return np.ascontiguousarray(frame[y0:y1, x0:x1])


@dataclass(frozen=True)
class CanvasTransform:
    """客户区真实像素与 1920×1080 参考画布之间的双向坐标映射。"""

    client_origin: tuple[int, int]
    client_size: tuple[int, int]
    ref_width: int = REF_WIDTH
    ref_height: int = REF_HEIGHT

    @property
    def scale_x(self) -> float:
        return self.client_size[0] / self.ref_width

    @property
    def scale_y(self) -> float:
        return self.client_size[1] / self.ref_height

    def normalize_image(self, client_image: np.ndarray) -> np.ndarray:
        """将任意尺寸的客户区图像缩放到标准参考画布。"""
        h, w = client_image.shape[:2]
        if w == self.ref_width and h == self.ref_height:
            return client_image
        interp = cv2.INTER_AREA if (w > self.ref_width or h > self.ref_height) else cv2.INTER_CUBIC
        return cv2.resize(client_image, (self.ref_width, self.ref_height), interpolation=interp)

    def ref_to_client(self, x: float, y: float) -> tuple[int, int]:
        """参考画布坐标 -> 游戏客户区像素坐标（含边界钳制）。"""
        cx = int(round(x * self.scale_x))
        cy = int(round(y * self.scale_y))
        cx = max(0, min(self.client_size[0] - 1, cx))
        cy = max(0, min(self.client_size[1] - 1, cy))
        return cx, cy

    def ref_to_screen(self, x: float, y: float) -> tuple[int, int]:
        """参考画布坐标 -> Windows 屏幕绝对像素坐标。"""
        cx, cy = self.ref_to_client(x, y)
        return self.client_origin[0] + cx, self.client_origin[1] + cy

    def client_to_ref(self, cx: float, cy: float) -> tuple[float, float]:
        """客户区像素坐标 -> 参考画布坐标。"""
        return cx / self.scale_x, cy / self.scale_y

    def norm_to_screen(self, nx: float, ny: float) -> tuple[int, int]:
        """归一化 [0, 1] 比例坐标 -> 屏幕绝对像素坐标。"""
        return self.ref_to_screen(nx * self.ref_width, ny * self.ref_height)

    @classmethod
    def identity(cls, width: int = REF_WIDTH, height: int = REF_HEIGHT) -> CanvasTransform:
        """无偏移恒等映射（适合离线图片回放与单元测试）。"""
        return cls(client_origin=(0, 0), client_size=(width, height), ref_width=width, ref_height=height)


def norm_to_pixel_rect(roi: NormBox, width: int, height: int) -> PixelRect:
    """将归一化 ROI [0, 1] 转为指定图像尺寸下的合法像素矩形。"""
    x0, y0, x1, y1 = roi
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"无效 ROI 范围: {roi}")
    px0 = max(0, min(width - 1, int(round(x0 * width))))
    py0 = max(0, min(height - 1, int(round(y0 * height))))
    px1 = max(px0 + 1, min(width, int(round(x1 * width))))
    py1 = max(py0 + 1, min(height, int(round(y1 * height))))
    return px0, py0, px1, py1


def crop_roi(image: np.ndarray, roi: NormBox) -> tuple[np.ndarray, tuple[int, int]]:
    """按归一化 ROI 裁剪图像，返回 (子图, 左上角像素偏移 (x0, y0))。"""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = norm_to_pixel_rect(roi, w, h)
    return np.ascontiguousarray(image[y0:y1, x0:x1]), (x0, y0)
