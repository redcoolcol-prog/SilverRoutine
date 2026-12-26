"""程序化生成 SilverRoutine 原创多尺寸罗盘八芒星图标（assets/icon/silver_routine.ico）。

全部图形由 PySide6 QPainter 纯矢量抗锯齿绘制，复用项目午夜蓝 / 液银 / 鎏金配色，
不引用任何第三方图片或游戏素材，输出含 16/24/32/48/64/128/256 全尺寸的 Windows .ico。
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)

# 项目核心配色（与 svhp.gui.theme 同源）
BG_DEEP = "#090D19"      # 午夜深蓝底
BG_MID = "#182142"       # 皇家深蓝中调
BG_GLOW = "#273C75"      # 中心冷蓝微辉
GOLD = "#C9A961"         # 古铜鎏金
GOLD_HI = "#F0DCA2"      # 鎏金高光
GOLD_LO = "#7A6234"      # 沉稳暗金
SILVER_HI = "#EEF4FF"    # 液银极高光
SILVER = "#C8D4E8"       # 液银主色
SILVER_LO = "#7E90B2"    # 液银暗边

ICO_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)
MASTER_SIZE = 512

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "assets" / "icon" / "silver_routine.ico"
DEFAULT_WIZARD_BMP = REPO_ROOT / "assets" / "icon" / "installer_wizard.bmp"
DEFAULT_SMALL_BMP = REPO_ROOT / "assets" / "icon" / "installer_small.bmp"


def _qc(hex_color: str, alpha: int = 255) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


def _star_polygon(
    cx: float,
    cy: float,
    r_out: float,
    r_in: float,
    *,
    points: int = 4,
    rot_deg: float = -90.0,
) -> QPolygonF:
    pts: list[QPointF] = []
    for i in range(points * 2):
        r = r_out if i % 2 == 0 else r_in
        a = math.radians(rot_deg + i * 180.0 / points)
        pts.append(QPointF(cx + r * math.cos(a), cy + r * math.sin(a)))
    return QPolygonF(pts)


def _draw_faceted_star(
    p: QPainter,
    cx: float,
    cy: float,
    r_out: float,
    r_in: float,
    *,
    rot_deg: float,
    light_color: QColor,
    dark_color: QColor,
) -> None:
    """绘制带明暗双棱面的立体四角罗盘星芒，增强金属折光层次。"""
    center = QPointF(cx, cy)
    for k in range(4):
        a_tip = math.radians(rot_deg + k * 90.0)
        a_prev = math.radians(rot_deg + k * 90.0 - 45.0)
        a_next = math.radians(rot_deg + k * 90.0 + 45.0)
        tip = QPointF(cx + r_out * math.cos(a_tip), cy + r_out * math.sin(a_tip))
        left_in = QPointF(cx + r_in * math.cos(a_prev), cy + r_in * math.sin(a_prev))
        right_in = QPointF(cx + r_in * math.cos(a_next), cy + r_in * math.sin(a_next))

        # 左侧受光棱面
        p.setBrush(light_color)
        p.drawPolygon(QPolygonF([center, left_in, tip]))
        # 右侧背光棱面
        p.setBrush(dark_color)
        p.drawPolygon(QPolygonF([center, tip, right_in]))


def render_compass_qimage(size: int, *, simplified: bool = False) -> QImage:
    """在指定尺寸透明画布上抗锯齿渲染原创「白银罗盘八芒星徽章」。"""
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    s = float(size)
    c = s / 2.0
    # 留出极小边缘防抗锯齿裁切
    pad = max(1.0, s * 0.035)
    r_badge = c - pad

    # 1) 透明底上的深邃午夜蓝圆形徽章主体（径向渐变：中心冷蓝微辉 -> 外缘午夜深蓝）
    bg_grad = QRadialGradient(QPointF(c - r_badge * 0.16, c - r_badge * 0.20), r_badge * 1.12)
    bg_grad.setColorAt(0.0, _qc(BG_GLOW))
    bg_grad.setColorAt(0.52, _qc(BG_MID))
    bg_grad.setColorAt(1.0, _qc(BG_DEEP))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(bg_grad)
    p.drawEllipse(QPointF(c, c), r_badge, r_badge)

    # 2) 顶部柔和液银弧面高光（赋予水晶/釉面质感，小尺寸弱化避免冲淡星芒）
    if not simplified:
        clip = QPainterPath()
        clip.addEllipse(QPointF(c, c), r_badge * 0.96, r_badge * 0.96)
        p.save()
        p.setClipPath(clip)
        spec = QRadialGradient(QPointF(c, c - r_badge * 0.85), r_badge * 1.05)
        spec.setColorAt(0.0, _qc(SILVER_HI, 72))
        spec.setColorAt(0.45, _qc(SILVER, 24))
        spec.setColorAt(1.0, _qc(SILVER, 0))
        p.setBrush(spec)
        p.drawEllipse(QPointF(c, c - r_badge * 0.55), r_badge * 0.98, r_badge * 0.68)
        p.restore()

    # 3) 外圈液银微光环 + 主鎏金圆环（保证深浅背景均有锐利边界）
    gold_grad = QLinearGradient(c - r_badge, c - r_badge, c + r_badge, c + r_badge)
    gold_grad.setColorAt(0.0, _qc(GOLD_HI))
    gold_grad.setColorAt(0.48, _qc(GOLD))
    gold_grad.setColorAt(1.0, _qc(GOLD_LO))

    outer_w = max(1.6, s * (0.055 if simplified else 0.038))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(gold_grad, outer_w))
    p.drawEllipse(QPointF(c, c), r_badge - outer_w * 0.45, r_badge - outer_w * 0.45)

    # 内侧液银细环与罗盘刻度（大中尺寸绘制 24 刻度；小尺寸精简为单内环保锐利）
    r_inner_ring = r_badge * (0.76 if simplified else 0.77)
    if not simplified:
        silver_grad = QLinearGradient(c - r_badge, c - r_badge, c + r_badge, c + r_badge)
        silver_grad.setColorAt(0.0, _qc(SILVER_HI, 220))
        silver_grad.setColorAt(0.5, _qc(SILVER, 165))
        silver_grad.setColorAt(1.0, _qc(SILVER_LO, 190))
        p.setPen(QPen(silver_grad, max(1.0, s * 0.012)))
        p.drawEllipse(QPointF(c, c), r_inner_ring, r_inner_ring)

        # 24 刻度：每 90° 加粗略长，其余纤细匀称
        for k in range(24):
            a = math.radians(k * 15.0)
            is_major = (k % 6 == 0)
            is_mid = (k % 3 == 0) and not is_major
            tick_w = max(1.0, s * (0.014 if is_major else (0.010 if is_mid else 0.006)))
            tick_col = _qc(GOLD_HI, 235) if is_major else (_qc(SILVER, 190) if is_mid else _qc(GOLD, 145))
            r0 = r_inner_ring * (0.94 if is_major else 0.99)
            r1 = r_badge * (0.89 if is_major else (0.87 if is_mid else 0.85))
            p.setPen(QPen(tick_col, tick_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(
                QPointF(c + r0 * math.cos(a), c + r0 * math.sin(a)),
                QPointF(c + r1 * math.cos(a), c + r1 * math.sin(a)),
            )
    else:
        p.setPen(QPen(_qc(SILVER, 145), max(1.0, s * 0.028)))
        p.drawEllipse(QPointF(c, c), r_inner_ring, r_inner_ring)

    # 4) 次级 45° 四芒星（液银冷光立体双棱面）
    p.setPen(Qt.PenStyle.NoPen)
    r_sub_out = r_badge * (0.58 if simplified else 0.61)
    r_sub_in = r_badge * (0.16 if simplified else 0.13)
    _draw_faceted_star(
        p,
        c,
        c,
        r_sub_out,
        r_sub_in,
        rot_deg=-45.0,
        light_color=_qc(SILVER_HI, 240),
        dark_color=_qc(SILVER_LO, 235),
    )

    # 5) 主 0°/90° 四芒星（鎏金高光 + 暗金立体双棱面，锐利突出）
    r_main_out = r_badge * (0.88 if simplified else 0.89)
    r_main_in = r_badge * (0.21 if simplified else 0.175)
    _draw_faceted_star(
        p,
        c,
        c,
        r_main_out,
        r_main_in,
        rot_deg=-90.0,
        light_color=_qc(GOLD_HI, 255),
        dark_color=_qc(GOLD, 255),
    )

    # 主星细金边收口，避免边缘融化
    if not simplified:
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_qc(GOLD_LO, 185), max(1.0, s * 0.006), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.MiterJoin))
        p.drawPolygon(_star_polygon(c, c, r_main_out, r_main_in, points=4, rot_deg=-90.0))

    # 6) 中心徽章核：深午夜蓝底环 + 液银金芯
    p.setPen(QPen(_qc(GOLD_HI, 235), max(1.0, s * (0.032 if simplified else 0.018))))
    p.setBrush(_qc(BG_DEEP, 255))
    r_core = r_badge * (0.19 if simplified else 0.155)
    p.drawEllipse(QPointF(c, c), r_core, r_core)

    core_grad = QRadialGradient(QPointF(c - r_core * 0.2, c - r_core * 0.2), r_core * 0.85)
    core_grad.setColorAt(0.0, _qc(SILVER_HI))
    core_grad.setColorAt(0.55, _qc(GOLD_HI))
    core_grad.setColorAt(1.0, _qc(GOLD))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(core_grad)
    p.drawEllipse(QPointF(c, c), r_core * 0.56, r_core * 0.56)

    p.end()
    return img


def _qimage_to_pil_rgba(qimg: QImage) -> Image.Image:
    rgba = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = rgba.constBits()
    raw = bytes(ptr[: rgba.sizeInBytes()])
    return Image.frombytes("RGBA", (rgba.width(), rgba.height()), raw, "raw", "RGBA", rgba.bytesPerLine(), 1)


def generate_icon(out_path: Path = DEFAULT_OUT) -> Path:
    """生成多尺寸原创罗盘图标 .ico 并返回输出路径。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 主图 512×512 抗锯齿渲染，中大尺寸（48~256）由 512 高质量 Lanczos 下采样保证平滑抗锯齿；
    # 小尺寸（16/24/32）使用 4× 超采样精简版下采样，避免细刻度糊团，确保任务栏/托盘轮廓锐利。
    master_full = _qimage_to_pil_rgba(render_compass_qimage(MASTER_SIZE, simplified=False))
    master_small = _qimage_to_pil_rgba(render_compass_qimage(256, simplified=True))

    frames: list[Image.Image] = []
    for sz in sorted(ICO_SIZES, reverse=True):
        src = master_small if sz <= 32 else master_full
        frames.append(src.resize((sz, sz), Image.Resampling.LANCZOS))

    # Pillow ICO 插件通过 append_images 显式写入每一帧定制图像（不覆盖为单一缩略）
    frames[0].save(
        out_path,
        format="ICO",
        append_images=frames[1:],
    )
    return out_path


def _diamond(cx: float, cy: float, r: float) -> QPolygonF:
    return QPolygonF([QPointF(cx, cy - r), QPointF(cx + r, cy), QPointF(cx, cy + r), QPointF(cx - r, cy)])


def _load_pil_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """从 Windows 系统字体目录加载 TrueType/TTC 字体（离屏无头环境 100% 稳定无豆腐块）。"""
    font_dir = Path("C:/Windows/Fonts")
    for name in candidates:
        p = font_dir / name
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_centered_tracked(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y: float,
    text: str,
    font_obj: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: str,
    *,
    tracking: float = 0.0,
) -> None:
    """支持字距（tracking）的水平居中抗锯齿文字绘制。"""
    if tracking <= 0.0:
        draw.text((cx, y), text, font=font_obj, fill=fill, anchor="mt")
        return
    widths = [draw.textlength(ch, font=font_obj) for ch in text]
    total_w = sum(widths) + tracking * max(0, len(text) - 1)
    x = cx - total_w / 2.0
    for ch, cw in zip(text, widths):
        draw.text((x, y), ch, font=font_obj, fill=fill, anchor="lt")
        x += cw + tracking


def render_installer_wizard_pil(width: int = 328, height: int = 628) -> Image.Image:
    """程序化绘制 Inno Setup 左侧竖幅封面（午夜蓝 × 液银星轨 × 鎏金新艺术框 × 白银罗盘）。"""
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(_qc(BG_DEEP))

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    w, h = float(width), float(height)
    cx = w / 2.0

    # 1) 深邃午夜雾蓝背景渐变 + 顶部冷银柔光 + 底部暗夜沉底
    bg = QLinearGradient(0, 0, w * 0.4, h)
    bg.setColorAt(0.0, _qc("#0C1329"))
    bg.setColorAt(0.45, _qc(BG_MID))
    bg.setColorAt(1.0, _qc(BG_DEEP))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(bg)
    p.drawRect(QRectF(0, 0, w, h))

    halo = QRadialGradient(QPointF(cx, h * 0.36), w * 0.78)
    halo.setColorAt(0.0, _qc("#3555A8", 110))
    halo.setColorAt(0.5, _qc(BG_GLOW, 46))
    halo.setColorAt(1.0, _qc(BG_DEEP, 0))
    p.setBrush(halo)
    p.drawRect(QRectF(0, 0, w, h))

    # 2) 背景星轨同心弧线与纤细十字标线（克制不抢主视觉）
    emblem_cy = h * 0.355
    p.setBrush(Qt.BrushStyle.NoBrush)
    for mult, alpha in ((0.44, 48), (0.64, 30), (0.88, 22)):
        p.setPen(QPen(_qc(SILVER, alpha), 1.0))
        p.drawEllipse(QPointF(cx, emblem_cy), w * mult, w * mult)
    p.setPen(QPen(_qc(GOLD, 34), 1.0))
    p.drawLine(QPointF(cx, 26), QPointF(cx, h - 26))
    p.drawLine(QPointF(24, emblem_cy), QPointF(w - 24, emblem_cy))

    # 3) 新艺术风鎏金外框与四角折线菱钉
    frame = QRectF(14, 14, w - 28, h - 28)
    p.setPen(QPen(_qc(GOLD, 85), 1.2))
    p.drawRoundedRect(frame, 6, 6)
    p.setPen(QPen(_qc(SILVER, 45), 1.0))
    p.drawRoundedRect(frame.adjusted(5, 5, -5, -5), 4, 4)

    corner = 22.0
    p.setPen(QPen(_qc(GOLD_HI, 215), 1.8))
    x0, y0, x1, y1 = frame.left() + 4, frame.top() + 4, frame.right() - 4, frame.bottom() - 4
    for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        p.drawLine(QPointF(x, y), QPointF(x + dx * corner, y))
        p.drawLine(QPointF(x, y), QPointF(x, y + dy * corner))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_qc(GOLD_HI, 220))
        p.drawPolygon(_diamond(x + dx * 8.0, y + dy * 8.0, 2.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_qc(GOLD_HI, 215), 1.8))

    # 4) 居中大号原创「白银罗盘八芒星徽章」
    emblem_sz = int(round(w * 0.62))
    compass = render_compass_qimage(emblem_sz * 2, simplified=False)
    target_rect = QRectF(cx - emblem_sz / 2.0, emblem_cy - emblem_sz / 2.0, emblem_sz, emblem_sz)
    p.drawImage(target_rect, compass)

    # 5) 鎏金分隔菱线
    div_y = h * 0.645
    div_grad = QLinearGradient(36, div_y, w - 36, div_y)
    div_grad.setColorAt(0.0, _qc(GOLD, 0))
    div_grad.setColorAt(0.5, _qc(GOLD_HI, 220))
    div_grad.setColorAt(1.0, _qc(GOLD, 0))
    p.setPen(QPen(div_grad, 1.4))
    p.drawLine(QPointF(36, div_y), QPointF(w - 36, div_y))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_qc(GOLD_HI))
    p.drawPolygon(_diamond(cx, div_y, 4.5))
    p.end()

    # 6) 使用 Pillow + Windows 系统 TrueType 字体高精度绘制底部中文/英文品牌排版
    pil_img = _qimage_to_pil_rgba(img)
    draw = ImageDraw.Draw(pil_img)
    f_cn = _load_pil_font(("STZHONGS.TTF", "msyhbd.ttc", "simhei.ttf", "msyh.ttc"), int(round(w * 0.098)))
    f_en = _load_pil_font(("georgiab.ttf", "timesbd.ttf", "segoeuib.ttf"), int(round(w * 0.064)))
    f_sub = _load_pil_font(("msyh.ttc", "simsun.ttc"), int(round(w * 0.044)))
    f_ver = _load_pil_font(("consola.ttf", "segoeui.ttf"), int(round(w * 0.040)))

    _draw_centered_tracked(draw, cx, div_y + 22, "白银之城", f_cn, GOLD_HI, tracking=4.5)
    _draw_centered_tracked(draw, cx, div_y + 72, "SILVER ROUTINE", f_en, SILVER_HI, tracking=2.0)
    _draw_centered_tracked(draw, cx, div_y + 112, "轻量纯视觉日常与玩法副驾", f_sub, "#A4B0CB", tracking=1.0)
    draw.text((cx, h - 54), "v1.0.0  ·  OPEN SOURCE", font=f_ver, fill=GOLD, anchor="mt")
    return pil_img.convert("RGB")


def render_installer_small_qimage(width: int = 110, height: int = 116) -> QImage:
    """程序化绘制 Inno Setup 顶栏右上角小徽章（深蓝底 + 鎏金细框 + 原创罗盘）。"""
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(_qc(BG_DEEP))

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    w, h = float(width), float(height)
    bg = QRadialGradient(QPointF(w / 2.0, h / 2.0), max(w, h) * 0.72)
    bg.setColorAt(0.0, _qc(BG_MID))
    bg.setColorAt(1.0, _qc(BG_DEEP))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(bg)
    p.drawRect(QRectF(0, 0, w, h))

    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(_qc(GOLD, 120), 1.4))
    p.drawRoundedRect(QRectF(4, 4, w - 8, h - 8), 6, 6)

    emblem_sz = min(w, h) * 0.80
    compass = render_compass_qimage(256, simplified=False)
    p.drawImage(QRectF((w - emblem_sz) / 2.0, (h - emblem_sz) / 2.0, emblem_sz, emblem_sz), compass)
    p.end()
    return img


def generate_installer_bitmaps(
    wizard_path: Path = DEFAULT_WIZARD_BMP,
    small_path: Path = DEFAULT_SMALL_BMP,
) -> tuple[Path, Path]:
    """导出 Inno Setup 24 位 RGB BMP 封面图与小徽章图。"""
    wp, sp = Path(wizard_path), Path(small_path)
    wp.parent.mkdir(parents=True, exist_ok=True)
    sp.parent.mkdir(parents=True, exist_ok=True)
    render_installer_wizard_pil().save(wp, format="BMP")
    _qimage_to_pil_rgba(render_installer_small_qimage()).convert("RGB").save(sp, format="BMP")
    return wp, sp


def main() -> int:
    out = generate_icon(DEFAULT_OUT)
    with Image.open(out) as ico:
        sizes = sorted(ico.info.get("sizes", set()))
    print(f"[make_icon] 已生成原创罗盘图标：{out}（{out.stat().st_size} 字节，尺寸：{sizes}）")
    wiz, sml = generate_installer_bitmaps()
    print(f"[make_icon] 已生成安装向导封面：{wiz}（{wiz.stat().st_size} 字节）与徽章：{sml}（{sml.stat().st_size} 字节）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
