"""「白银之城」风格主题：午夜蓝 × 鎏金 × 象牙白，新艺术装饰线 + 维多利亚侦探卷宗气质。

全部视觉元素均由 QPainter 程序化绘制，不引用任何游戏素材或第三方 GPL 组件。
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPainterPath, QPen, QPolygonF

# ---------- 调色板（午夜雾蓝 × 液银冷光 × 克制古铜鎏金） ----------
INK = "#080C18"        # 雾都夜幕底色
NIGHT = "#0E1528"      # 次级底色
NAVY = "#151E3A"       # 卡片底色
ROYAL = "#223D86"      # 皇家蓝（已选行程卡底辉）
AZURE = "#4F7BE0"      # 演练/混合强调色
SILVER = "#C8D4E8"     # 液银主色（结构线 / 冷冽微光）
SILVER_LO = "#6E7EA1"  # 暗银细线（次级容器边框）
GOLD = "#C9A961"       # 古铜鎏金（核心焦点）
GOLD_HI = "#F2DFA8"    # 高光鎏金
GOLD_LO = "#7A6740"    # 沉稳暗金
IVORY = "#F2EDE0"      # 高对比象牙白正文
MIST = "#A4B0CB"       # 提亮雾灰次要文字
AMBER = "#E4A84E"      # 琥珀告警（权限/未启动）
CRIMSON = "#D04B38"    # 绯红（急停 / 危险 / 受阻）
JADE = "#5EC29A"       # 翡翠（就绪 / 已完成）

# 全局视觉模式开关（默认关闭液态玻璃，由用户在「设置」页按需开启）
_LIQUID_GLASS: bool = False


def is_liquid_glass() -> bool:
    """返回当前是否启用了「液态玻璃」视觉效果。"""
    return _LIQUID_GLASS


def set_liquid_glass(enabled: bool) -> None:
    """切换「液态玻璃」视觉效果状态。"""
    global _LIQUID_GLASS
    _LIQUID_GLASS = bool(enabled)


def qc(hex_color: str, alpha: int = 255) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


# ---------- 三层字体分工（大标题衬线 / 正文控件无衬线 / 日志数字等宽） ----------
_FAMILIES: dict[str, tuple[str, ...]] = {
    "sans": ("Microsoft YaHei UI", "HarmonyOS Sans SC", "PingFang SC", "Noto Sans SC", "Segoe UI"),
    "serif": ("Noto Serif SC", "Source Han Serif SC", "STZhongsong", "SimSun"),
    "script": ("Edwardian Script ITC", "Palace Script MT", "Monotype Corsiva", "Georgia"),
    "title": ("Perpetua Titling MT", "Castellar", "Book Antiqua", "Georgia"),
    "numeral": ("Bodoni MT", "Didot", "Georgia", "Times New Roman"),
    "mono": ("Cascadia Mono", "Consolas", "Courier New"),
}


@lru_cache(maxsize=None)
def family(kind: str) -> str:
    available = set(QFontDatabase.families())
    for name in _FAMILIES[kind]:
        if name in available:
            return name
    return _FAMILIES[kind][-1]


def font(kind: str, size: float, *, bold: bool = False, italic: bool = False, spacing: float = 0.0) -> QFont:
    f = QFont(family(kind))
    f.setPointSizeF(size)
    f.setBold(bold)
    f.setItalic(italic)
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


def _write_icon_png(path: Path, draw_fn) -> str:
    """用 QPainter 生成 24×24 抗锯齿透明图标 PNG（零外部资源依赖，兼容 PyInstaller 冻结态）。"""
    img = QImage(24, 24, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    draw_fn(p)
    p.end()
    img.save(str(path), "PNG")
    return path.as_posix()


@lru_cache(maxsize=1)
def _theme_icon_urls() -> dict[str, str]:
    """懒生成并缓存暗金主题所需的箭头与勾选图标路径（写入系统临时目录，不污染工作区）。"""
    icon_dir = Path(tempfile.gettempdir()) / "svhp_theme_icons_v1"
    icon_dir.mkdir(parents=True, exist_ok=True)

    def _draw_chevron(color: QColor, *, up: bool):
        def _fn(p: QPainter) -> None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            if up:
                poly = QPolygonF([QPointF(12.0, 6.5), QPointF(19.0, 16.5), QPointF(5.0, 16.5)])
            else:
                poly = QPolygonF([QPointF(5.0, 7.5), QPointF(19.0, 7.5), QPointF(12.0, 17.5)])
            p.drawPolygon(poly)

        return _fn

    def _draw_check(color: QColor):
        def _fn(p: QPainter) -> None:
            pen = QPen(color, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            path.moveTo(5.0, 12.5)
            path.lineTo(10.0, 17.5)
            path.lineTo(19.0, 6.5)
            p.drawPath(path)

        return _fn

    gold_hi = qc(GOLD_HI)
    ivory = qc(IVORY)
    disabled = qc(MIST, 120)
    dark_ink = qc(INK)

    return {
        "up": _write_icon_png(icon_dir / "arrow_up.png", _draw_chevron(gold_hi, up=True)),
        "up_hover": _write_icon_png(icon_dir / "arrow_up_hover.png", _draw_chevron(ivory, up=True)),
        "up_disabled": _write_icon_png(icon_dir / "arrow_up_disabled.png", _draw_chevron(disabled, up=True)),
        "down": _write_icon_png(icon_dir / "arrow_down.png", _draw_chevron(gold_hi, up=False)),
        "down_hover": _write_icon_png(icon_dir / "arrow_down_hover.png", _draw_chevron(ivory, up=False)),
        "down_disabled": _write_icon_png(icon_dir / "arrow_down_disabled.png", _draw_chevron(disabled, up=False)),
        "check": _write_icon_png(icon_dir / "check_gold.png", _draw_check(dark_ink)),
        "check_disabled": _write_icon_png(icon_dir / "check_disabled.png", _draw_check(qc(NIGHT, 190))),
    }


def stylesheet(*, liquid_glass: bool | None = None) -> str:
    """全局 QSS：统一「液银 × 古铜金」原生控件样式，支持按需切换液态玻璃通透质感。"""
    icons = _theme_icon_urls()
    glass = _LIQUID_GLASS if liquid_glass is None else bool(liquid_glass)
    ctrl_bg = "rgba(18, 28, 56, 132)" if glass else "rgba(14, 21, 40, 230)"
    ctrl_hover_bg = "rgba(32, 48, 88, 168)" if glass else "rgba(21, 30, 58, 240)"
    ctrl_border = "rgba(214, 230, 255, 130)" if glass else "rgba(110, 126, 161, 165)"
    ctrl_sep = "rgba(214, 230, 255, 90)" if glass else "rgba(110, 126, 161, 120)"
    ctrl_btn_bg = "rgba(210, 228, 255, 32)" if glass else "rgba(21, 30, 58, 200)"
    log_bg = "rgba(10, 18, 38, 108)" if glass else "rgba(8, 12, 24, 175)"
    radius = "7px" if glass else "4px"
    return f"""
    QWidget {{ color: {IVORY}; font-family: "{family('sans')}"; font-size: 9.5pt; }}
    QToolTip {{ background: {NIGHT}; color: {GOLD_HI}; border: 1px solid {ctrl_border}; padding: 5px 9px; font-size: 9pt; }}
    QMenu {{
        background-color: {NAVY};
        color: {IVORY};
        border: 1px solid {GOLD};
        border-radius: 6px;
        padding: 6px 4px;
        font-family: "{family('sans')}";
        font-size: 9.5pt;
    }}
    QMenu::item {{
        background-color: transparent;
        color: {IVORY};
        padding: 7px 24px 7px 14px;
        margin: 1px 4px;
        border-radius: 4px;
    }}
    QMenu::item:selected {{
        background-color: {ROYAL};
        color: {GOLD_HI};
    }}
    QMenu::item:disabled {{
        color: {MIST};
    }}
    QMenu::separator {{
        height: 1px;
        background: rgba(201, 169, 97, 85);
        margin: 5px 10px;
    }}
    QPlainTextEdit {{
        background: {log_bg}; border: none; color: {IVORY};
        font-family: "{family('mono')}"; font-size: 9pt; selection-background-color: {ROYAL};
        padding: 6px 8px; border-radius: {radius};
    }}
    QScrollBar:vertical {{ background: transparent; width: 7px; margin: 4px 0; }}
    QScrollBar::handle:vertical {{ background: rgba(180, 202, 236, 140); border-radius: 3px; min-height: 28px; }}
    QScrollBar::handle:vertical:hover {{ background: {GOLD}; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ height: 0; background: none; }}
    QLabel#caption {{ color: {MIST}; font-size: 9pt; }}
    QLabel#link {{ color: {GOLD}; font-size: 9pt; }}
    QLabel#link:hover {{ color: {GOLD_HI}; }}
    QDialog, QInputDialog, QMessageBox {{ background: {NIGHT}; color: {IVORY}; }}
    QDialog QLabel, QInputDialog QLabel, QMessageBox QLabel {{ color: {IVORY}; background: transparent; }}
    QDialogButtonBox QPushButton, QMessageBox QPushButton, QInputDialog QPushButton {{
        background: {NAVY}; color: {GOLD_HI}; border: 1px solid {GOLD}; border-radius: 4px;
        padding: 5px 18px; min-width: 72px;
    }}
    QDialogButtonBox QPushButton:hover, QMessageBox QPushButton:hover, QInputDialog QPushButton:hover {{
        background: {ROYAL}; color: {IVORY}; border-color: {GOLD_HI};
    }}
    QDialogButtonBox QPushButton:pressed, QMessageBox QPushButton:pressed, QInputDialog QPushButton:pressed {{
        background: {GOLD_LO}; color: {IVORY};
    }}
    QCheckBox {{
        color: {IVORY}; spacing: 8px; background: transparent; font-size: 9.2pt;
    }}
    QCheckBox:hover {{ color: {GOLD_HI}; }}
    QCheckBox:disabled {{ color: rgba(164, 176, 203, 125); }}
    QCheckBox::indicator {{
        width: 15px; height: 15px;
        border: 1px solid {ctrl_border}; border-radius: 4px;
        background: {ctrl_bg};
    }}
    QCheckBox::indicator:hover {{
        border-color: {GOLD}; background: {ctrl_hover_bg};
    }}
    QCheckBox::indicator:checked {{
        border: 1px solid {GOLD_HI};
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {GOLD_HI}, stop:1 {GOLD});
        image: url("{icons['check']}");
    }}
    QCheckBox::indicator:checked:hover {{ border-color: {IVORY}; }}
    QCheckBox::indicator:disabled {{
        border-color: rgba(110, 126, 161, 80); background: rgba(14, 21, 40, 110);
    }}
    QCheckBox::indicator:checked:disabled {{
        border-color: rgba(122, 103, 64, 130);
        background: rgba(122, 103, 64, 150);
        image: url("{icons['check_disabled']}");
    }}
    QLineEdit {{
        background: {ctrl_bg}; color: {IVORY};
        border: 1px solid {ctrl_border}; border-radius: {radius};
        padding: 4px 10px; font-size: 9.2pt;
        selection-background-color: {ROYAL}; selection-color: {GOLD_HI};
    }}
    QLineEdit:hover {{ border: 1px solid {GOLD}; }}
    QLineEdit:focus {{ border: 1px solid {GOLD_HI}; background: {ctrl_hover_bg}; }}
    QLineEdit:disabled {{
        color: rgba(164, 176, 203, 125);
        background: rgba(14, 21, 40, 110);
        border-color: rgba(110, 126, 161, 75);
    }}
    QComboBox {{
        background: {ctrl_bg}; color: {IVORY};
        border: 1px solid {ctrl_border}; border-radius: {radius};
        padding: 4px 26px 4px 10px; font-size: 9pt; min-width: 146px;
    }}
    QComboBox:hover, QComboBox:on {{ border: 1px solid {GOLD}; color: {GOLD_HI}; background: {ctrl_hover_bg}; }}
    QComboBox:disabled {{
        color: rgba(164, 176, 203, 125);
        background: rgba(14, 21, 40, 110);
        border-color: rgba(110, 126, 161, 75);
    }}
    QComboBox::drop-down {{
        subcontrol-origin: border; subcontrol-position: top right;
        width: 22px; margin: 1px 1px 1px 0;
        border: none; border-left: 1px solid {ctrl_sep};
        border-top-right-radius: {radius}; border-bottom-right-radius: {radius};
        background: {ctrl_btn_bg};
    }}
    QComboBox::drop-down:hover {{ background: rgba(201, 169, 97, 55); }}
    QComboBox::drop-down:disabled {{
        background: rgba(14, 21, 40, 95);
        border-left-color: rgba(110, 126, 161, 65);
    }}
    QComboBox::down-arrow {{
        width: 10px; height: 10px;
        image: url("{icons['down']}");
    }}
    QComboBox::down-arrow:hover, QComboBox::down-arrow:on {{ image: url("{icons['down_hover']}"); }}
    QComboBox::down-arrow:disabled {{ image: url("{icons['down_disabled']}"); }}
    QComboBox QAbstractItemView {{
        background: {NIGHT}; color: {IVORY}; border: 1px solid {GOLD};
        selection-background-color: {ROYAL}; selection-color: {GOLD_HI};
        outline: none; padding: 3px;
    }}
    QSpinBox {{
        background: {ctrl_bg}; color: {GOLD_HI};
        border: 1px solid {ctrl_border}; border-radius: {radius};
        padding: 3px 26px 3px 8px; font-family: "{family('mono')}"; font-size: 9.2pt; min-width: 82px;
        selection-background-color: {ROYAL}; selection-color: {GOLD_HI};
    }}
    QSpinBox:hover {{ border: 1px solid {GOLD}; }}
    QSpinBox:focus {{ border: 1px solid {GOLD_HI}; background: {ctrl_hover_bg}; }}
    QSpinBox:disabled {{
        color: rgba(164, 176, 203, 125);
        background: rgba(14, 21, 40, 110);
        border-color: rgba(110, 126, 161, 75);
    }}
    QSpinBox::up-button {{
        subcontrol-origin: border; subcontrol-position: top right;
        width: 22px; margin: 1px 1px 0 0;
        border: none; border-left: 1px solid {ctrl_sep};
        border-bottom: 1px solid {ctrl_sep};
        border-top-right-radius: {radius};
        background: {ctrl_btn_bg};
    }}
    QSpinBox::up-button:hover {{ background: rgba(201, 169, 97, 65); border-left-color: {GOLD}; }}
    QSpinBox::up-button:pressed {{ background: rgba(201, 169, 97, 115); }}
    QSpinBox::up-button:disabled {{
        background: rgba(14, 21, 40, 95);
        border-left-color: rgba(110, 126, 161, 65);
        border-bottom-color: rgba(110, 126, 161, 60);
    }}
    QSpinBox::down-button {{
        subcontrol-origin: border; subcontrol-position: bottom right;
        width: 22px; margin: 0 1px 1px 0;
        border: none; border-left: 1px solid {ctrl_sep};
        border-bottom-right-radius: {radius};
        background: {ctrl_btn_bg};
    }}
    QSpinBox::down-button:hover {{ background: rgba(201, 169, 97, 65); border-left-color: {GOLD}; }}
    QSpinBox::down-button:pressed {{ background: rgba(201, 169, 97, 115); }}
    QSpinBox::down-button:disabled {{
        background: rgba(14, 21, 40, 95);
        border-left-color: rgba(110, 126, 161, 65);
    }}
    QSpinBox::up-arrow {{
        width: 9px; height: 9px;
        image: url("{icons['up']}");
    }}
    QSpinBox::up-arrow:hover {{ image: url("{icons['up_hover']}"); }}
    QSpinBox::up-arrow:disabled, QSpinBox::up-arrow:off {{ image: url("{icons['up_disabled']}"); }}
    QSpinBox::down-arrow {{
        width: 9px; height: 9px;
        image: url("{icons['down']}");
    }}
    QSpinBox::down-arrow:hover {{ image: url("{icons['down_hover']}"); }}
    QSpinBox::down-arrow:disabled, QSpinBox::down-arrow:off {{ image: url("{icons['down_disabled']}"); }}
    """
