"""寻门时的画面测量。只跟踪本房 OCR 读到的浮标，不预存门或角色的图样。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from svhp.vision import OcrEngine

from .vision import DoorMarker, HilbertLayout, _normalize_door_kind, find_door_labels


def estimate_pitch(image: np.ndarray) -> float | None:
    """从场景竖线的共同消失点估算俯角（度）。地砖、人物或单根斜线不足以确定俯仰。"""
    if image.ndim != 3 or not image.size:
        return None
    small = cv2.resize(image, (768, 432), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(gray)[0]
    if lines is None:
        return None
    x0, y0, x1, y1 = lines.reshape(-1, 4).T
    x, y = (x1 + x0) / 2 - 384, (y1 + y0) / 2 - 216
    dx, dy = x1 - x0, y1 - y0
    # 排除左上任务栏、人物、底栏及接近画面中心的病态直线。
    keep = (
        (np.abs(dy) > 25) & (np.abs(dx) < np.abs(dy) * 0.65)
        & (np.abs(x) > 65) & ((x < -193) | (x > 0) | (y < -70))
        & ((x > -230) | (y > -80)) & (y < 130)
    )
    if np.count_nonzero(keep) < 4:
        return None
    slope = dx[keep] / dy[keep]
    # 竖直消失点的纵坐标为 y - x / slope。按线长加权，让不同位置的竖线互相校验。
    with np.errstate(divide="ignore", invalid="ignore"):
        angles = np.degrees(np.arctan(-430 * slope / (x[keep] - y[keep] * slope)))
    weights = np.minimum(np.abs(dy[keep]), 120)
    groups = np.abs(angles[:, None] - angles) < 3.3
    votes = groups @ weights
    best = int(np.argmax(votes))
    if votes[best] < max(170, weights.sum() * 0.53):
        return None
    group = groups[best]
    if np.ptp(x[keep][group]) < 60:
        return None
    return float(np.average(angles[group], weights=weights[group]))


@dataclass
class _Label:
    x: int
    y: int
    width: int
    height: int
    pixels: np.ndarray

    def signature(self) -> np.ndarray:
        # 字号随距离变化，缩放到统一大小后只比较笔画。轻度平滑减少抗锯齿造成的抖动。
        return cv2.GaussianBlur(cv2.resize(self.pixels, (60, 28)), (5, 5), 1.2)


def _labels(image: np.ndarray, center: tuple[int, int] | None = None) -> list[_Label]:
    """在标准画布上找候选文字行。这里只提出候选，不能凭颜色或形状认定是门。"""
    if image.ndim != 3 or not image.size:
        return []
    h, w = image.shape[:2]
    if center is None:
        left, top, right, bottom = 0, 0, w, int(h * 0.83)
    else:
        cx, cy = center
        left, top = max(0, cx - 330), max(0, cy - 175)
        right, bottom = min(w, cx + 330), min(h, cy + 145)
    roi = image[top:bottom, left:right]
    if not roi.size:
        return []
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (0, 0, 162), (179, 80, 255))
    joined = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 5)))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        x, y, bw, bh = x + 5, y + 2, bw - 10, bh - 4
        if not (11 <= bh <= 45 and 23 <= bw <= 220 and 1.45 <= bw / bh <= 6.8):
            continue
        px, py = x + bw // 2 + left, y + bh // 2 + top
        if center is None and (
            not 0.045 * w < px < 0.955 * w or (px < 0.18 * w and py < 0.35 * h)
            or (px > 0.86 * w and py < 0.09 * h)
        ):
            continue
        patch = mask[y:y + bh, x:x + bw]
        if 0.15 < cv2.countNonZero(patch) / (bw * bh) < 0.54:
            result.append(_Label(px, py, bw, bh, patch))
    return result


def read_nav_labels(
    image: np.ndarray, ocr: OcrEngine, layout: HilbertLayout, *, full_fallback: bool = True,
    expected_kind: str | None = None,
) -> list[DoorMarker]:
    """把分散的门牌候选原尺寸拼成一张小图做 OCR，低对比度或复杂背景回退完整识别。"""
    if not isinstance(ocr, OcrEngine):
        return find_door_labels(image, ocr, layout=layout)
    labels = _labels(image)
    if len(labels) > 10:
        return find_door_labels(image, ocr, layout=layout)
    # 只在拼图时跳过右侧奖励提示与左下角的固定字样，保留复杂场景回退和边缘跟踪。
    if labels:
        h, w = image.shape[:2]
        labels = [
            label for label in labels
            if not (label.x > 0.89 * w and 0.35 * h < label.y < 0.45 * h)
            and not (label.x < 0.09 * w and label.y > 0.76 * h)
        ]
    if labels:
        row_h, col_w = 64, 272
        strip = np.zeros((len(labels) * row_h, col_w, 3), dtype=np.uint8)
        for i, label in enumerate(labels):
            cx, cy = label.x, label.y
            pad = label.width // 2 + 20
            # 远处两字门牌常与上下方的奖励文字紧邻，按实际字高裁切，避免 OCR 串行。
            half_h = min(26, label.height // 2 + 8)
            left, top = max(0, cx - pad), max(0, cy - half_h)
            chip = image[top:cy + half_h, left:cx + pad]
            ox, oy = col_w // 2 + left - cx, i * row_h + row_h // 2 + top - cy
            strip[oy:oy + chip.shape[0], ox:ox + chip.shape[1]] = chip
        markers = []
        for line in ocr.read(strip, use_cache=False):
            idx, row_y = divmod(line.center[1], row_h)
            if not 0 <= idx < len(labels) or abs(row_y - row_h // 2) > 10 or line.confidence < 0.65:
                continue
            kind = _normalize_door_kind(line.text)
            if kind is not None:
                label = labels[idx]
                markers.append(DoorMarker(kind, line.text.strip(), (label.x, label.y), line.confidence))
        if markers:
            # 远处两字门牌会小到无法成行，旁边的四字门牌却仍能被读到。
            # 只在缺少优先目标时复核原图，保留小图里已识别的其它候选。
            if expected_kind and all(d.kind != expected_kind for d in markers):
                full = find_door_labels(image, ocr, layout=layout)
                markers.extend(d for d in full if d.kind == expected_kind)
            return markers
    if full_fallback:
        return find_door_labels(image, ocr, layout=layout)
    return []


@dataclass
class LabelLock:
    """只保留本次锁定的文字轮廓。临时漏检时不更新模板，防止跟到邻门或钩索上。"""

    marker: DoorMarker
    signature: np.ndarray
    aspect: float
    height: int

    @classmethod
    def acquire(cls, image: np.ndarray, marker: DoorMarker) -> LabelLock | None:
        x, y = marker.center
        labels = _labels(image, marker.center)
        if not labels:
            return None
        label = min(labels, key=lambda a: abs(a.x - x) + abs(a.y - y))
        if abs(label.x - x) > 12 or abs(label.y - y) > 8:
            return None
        return cls(marker, label.signature(), label.width / label.height, label.height)

    def locate(self, image: np.ndarray) -> DoorMarker | None:
        x, y = self.marker.center
        best, score = None, 0.52
        for label in _labels(image, self.marker.center):
            if abs(label.x - x) > 230 or abs(label.y - y) > 145:
                continue
            if not 0.73 < label.width / label.height / self.aspect < 1.34:
                continue
            if not 0.68 < label.height / self.height < 1.58:
                continue
            match = cv2.matchTemplate(label.signature(), self.signature, cv2.TM_CCOEFF_NORMED)
            quality = float(match[0, 0]) - 0.001 * (abs(label.x - x) + abs(label.y - y))
            if quality > score:
                best, score = label, quality
        if best is None:
            return None
        self.height = best.height
        self.marker = DoorMarker(self.marker.kind, self.marker.raw_text, (best.x, best.y), self.marker.confidence)
        return self.marker
