"""SilverRoutine 多主题 Token 引擎：支持「雾都鎏金 / 天青曜墨 / 月白素笺」零重启热切换。

全部视觉元素均由 QPainter 程序化绘制，不引用任何游戏素材或第三方 GPL 组件。
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPainterPath, QPalette, QPen, QPolygonF


@dataclass(frozen=True)
class ThemeSpec:
    """不可变主题视觉规范（完整语义色板 + 几何与动效元属性）。"""

    id: str
    name: str
    subtitle: str
    is_light: bool
    frame_style: str  # "ornate" 复古雕花 | "chamfer" 45° 机能切角 | "minimal" 素笺细框
    sweep_color: str  # 切页流光主色
    supports_liquid_glass: bool
    ink: str
    night: str
    navy: str
    royal: str
    azure: str
    silver: str
    silver_lo: str
    gold: str
    gold_hi: str
    gold_lo: str
    ivory: str
    mist: str
    amber: str
    crimson: str
    jade: str
    log_error: str
    log_warn: str
    log_section: str
    log_live: str
    log_dry: str


THEMES: dict[str, ThemeSpec] = {
    "victorian_gold": ThemeSpec(
        id="victorian_gold",
        name="雾都鎏金",
        subtitle="经典维多利亚 · 午夜蓝与古铜金",
        is_light=False,
        frame_style="ornate",
        sweep_color="#F2DFA8",
        supports_liquid_glass=True,
        ink="#080C18",
        night="#0E1528",
        navy="#151E3A",
        royal="#223D86",
        azure="#4F7BE0",
        silver="#C8D4E8",
        silver_lo="#6E7EA1",
        gold="#C9A961",
        gold_hi="#F2DFA8",
        gold_lo="#7A6740",
        ivory="#F2EDE0",
        mist="#A4B0CB",
        amber="#E4A84E",
        crimson="#D04B38",
        jade="#5EC29A",
        log_error="#F06A5A",
        log_warn="#F0B35A",
        log_section="#F4D47A",
        log_live="#F09B86",
        log_dry="#8AB4FF",
    ),
    "celadon_ink": ThemeSpec(
        id="celadon_ink",
        name="天青曜墨",
        subtitle="东方机能 · 墨底天青骨与朱砂印",
        is_light=False,
        frame_style="chamfer",
        sweep_color="#5CE1D3",
        supports_liquid_glass=True,
        ink="#0A0E11",
        night="#10171C",
        navy="#162026",
        royal="#1B3C42",
        azure="#3CC6BA",
        silver="#BCD5D3",
        silver_lo="#536E73",
        gold="#5CE1D3",
        gold_hi="#9AF6EC",
        gold_lo="#296D68",
        ivory="#ECF4F2",
        mist="#93ADA9",
        amber="#EFA94A",
        crimson="#E24E42",
        jade="#56D49C",
        log_error="#FF7369",
        log_warn="#F2B85C",
        log_section="#5CE1D3",
        log_live="#FF9585",
        log_dry="#7CC8F8",
    ),
    "moonlight_porcelain": ThemeSpec(
        id="moonlight_porcelain",
        name="月白素笺",
        subtitle="日间浅色 · 宣纸月白与远山黛青",
        is_light=True,
        frame_style="minimal",
        sweep_color="#255B63",
        supports_liquid_glass=True,
        ink="#F3F5F2",
        night="#E9EEEC",
        navy="#FFFFFF",
        royal="#D6E6E8",
        azure="#25677B",
        silver="#596D72",
        silver_lo="#CBD5D3",
        gold="#255B63",
        gold_hi="#19444B",
        gold_lo="#7C969A",
        ivory="#1A2428",
        mist="#526469",
        amber="#A86200",
        crimson="#C8463B",
        jade="#1E7958",
        log_error="#B92B22",
        log_warn="#A35D00",
        log_section="#1B4D54",
        log_live="#B8422C",
        log_dry="#1E5C8A",
    ),
}

THEME_ORDER: tuple[str, ...] = ("victorian_gold", "celadon_ink", "moonlight_porcelain")
DEFAULT_THEME_ID = "victorian_gold"

# ---------- 模块级语义色常量（与 set_theme 同步刷新，100% 向下兼容既有 T.XXX 引用） ----------
INK = THEMES[DEFAULT_THEME_ID].ink
NIGHT = THEMES[DEFAULT_THEME_ID].night
NAVY = THEMES[DEFAULT_THEME_ID].navy
ROYAL = THEMES[DEFAULT_THEME_ID].royal
AZURE = THEMES[DEFAULT_THEME_ID].azure
SILVER = THEMES[DEFAULT_THEME_ID].silver
SILVER_LO = THEMES[DEFAULT_THEME_ID].silver_lo
GOLD = THEMES[DEFAULT_THEME_ID].gold
GOLD_HI = THEMES[DEFAULT_THEME_ID].gold_hi
GOLD_LO = THEMES[DEFAULT_THEME_ID].gold_lo
IVORY = THEMES[DEFAULT_THEME_ID].ivory
MIST = THEMES[DEFAULT_THEME_ID].mist
AMBER = THEMES[DEFAULT_THEME_ID].amber
CRIMSON = THEMES[DEFAULT_THEME_ID].crimson
JADE = THEMES[DEFAULT_THEME_ID].jade
LOG_ERROR = THEMES[DEFAULT_THEME_ID].log_error
LOG_WARN = THEMES[DEFAULT_THEME_ID].log_warn
LOG_SECTION = THEMES[DEFAULT_THEME_ID].log_section
LOG_LIVE = THEMES[DEFAULT_THEME_ID].log_live
LOG_DRY = THEMES[DEFAULT_THEME_ID].log_dry

_CURRENT_THEME_ID: str = DEFAULT_THEME_ID
_LIQUID_GLASS: bool = False


def normalize_theme_id(raw: object) -> str:
    """规范化主题 ID，未知或空值安全回退默认主题。"""
    key = str(raw or "").strip().lower()
    return key if key in THEMES else DEFAULT_THEME_ID


def current_theme_id() -> str:
    """返回当前生效的主题 ID。"""
    return _CURRENT_THEME_ID


def current_theme() -> ThemeSpec:
    """返回当前生效的 ThemeSpec 不可变对象。"""
    return THEMES[_CURRENT_THEME_ID]


def is_light_theme() -> bool:
    """返回当前主题是否为浅色日间主题。"""
    return THEMES[_CURRENT_THEME_ID].is_light


def set_theme(theme_id: str) -> ThemeSpec:
    """切换全局主题并同步更新模块级语义颜色属性（支持运行期零重启热切换）。"""
    global _CURRENT_THEME_ID
    global INK, NIGHT, NAVY, ROYAL, AZURE, SILVER, SILVER_LO
    global GOLD, GOLD_HI, GOLD_LO, IVORY, MIST, AMBER, CRIMSON, JADE
    global LOG_ERROR, LOG_WARN, LOG_SECTION, LOG_LIVE, LOG_DRY

    norm = normalize_theme_id(theme_id)
    spec = THEMES[norm]
    _CURRENT_THEME_ID = norm
    INK = spec.ink
    NIGHT = spec.night
    NAVY = spec.navy
    ROYAL = spec.royal
    AZURE = spec.azure
    SILVER = spec.silver
    SILVER_LO = spec.silver_lo
    GOLD = spec.gold
    GOLD_HI = spec.gold_hi
    GOLD_LO = spec.gold_lo
    IVORY = spec.ivory
    MIST = spec.mist
    AMBER = spec.amber
    CRIMSON = spec.crimson
    JADE = spec.jade
    LOG_ERROR = spec.log_error
    LOG_WARN = spec.log_warn
    LOG_SECTION = spec.log_section
    LOG_LIVE = spec.log_live
    LOG_DRY = spec.log_dry
    return spec


def is_liquid_glass() -> bool:
    """返回当前是否启用了「液态玻璃」视觉效果。"""
    return _LIQUID_GLASS


def set_liquid_glass(enabled: bool) -> None:
    """切换「液态玻璃」视觉效果状态。"""
    global _LIQUID_GLASS
    _LIQUID_GLASS = bool(enabled)


def build_palette(theme_id: str | None = None) -> QPalette:
    """根据当前主题构建完整 QPalette，避免 Windows 11 系统深色模式劫持弹出列表/菜单底色。"""
    tid = normalize_theme_id(theme_id or _CURRENT_THEME_ID)
    spec = THEMES[tid]
    pal = QPalette()

    win_bg = qc(spec.night)
    base_bg = qc(spec.navy if spec.is_light else spec.night)
    alt_bg = qc(spec.ink if spec.is_light else spec.navy)
    btn_bg = qc(spec.navy)
    text_fg = qc(spec.ivory)
    muted_fg = qc(spec.mist)
    hi_bg = qc(spec.royal)
    hi_fg = qc(spec.ivory if spec.is_light else spec.gold_hi)
    tip_bg = qc(spec.navy if spec.is_light else spec.night)
    tip_fg = qc(spec.gold_hi)
    link_fg = qc(spec.gold)

    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        pal.setColor(group, QPalette.ColorRole.Window, win_bg)
        pal.setColor(group, QPalette.ColorRole.WindowText, text_fg)
        pal.setColor(group, QPalette.ColorRole.Base, base_bg)
        pal.setColor(group, QPalette.ColorRole.AlternateBase, alt_bg)
        pal.setColor(group, QPalette.ColorRole.ToolTipBase, tip_bg)
        pal.setColor(group, QPalette.ColorRole.ToolTipText, tip_fg)
        pal.setColor(group, QPalette.ColorRole.Text, text_fg)
        pal.setColor(group, QPalette.ColorRole.Button, btn_bg)
        pal.setColor(group, QPalette.ColorRole.ButtonText, text_fg)
        pal.setColor(group, QPalette.ColorRole.BrightText, qc(spec.gold_hi))
        pal.setColor(group, QPalette.ColorRole.Highlight, hi_bg)
        pal.setColor(group, QPalette.ColorRole.HighlightedText, hi_fg)
        pal.setColor(group, QPalette.ColorRole.Link, link_fg)
        pal.setColor(group, QPalette.ColorRole.PlaceholderText, muted_fg)

    dis_bg = qc("#EEF2F1" if spec.is_light else spec.night)
    dis_fg = qc(spec.mist, 145)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Window, win_bg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, dis_fg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, dis_bg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.AlternateBase, dis_bg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, dis_fg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, dis_bg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, dis_fg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, qc(spec.silver_lo, 90))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, dis_fg)
    return pal


def apply_app_theme(
    app=None,
    *,
    theme_id: str | None = None,
    liquid_glass: bool | None = None,
) -> QPalette:
    """将 Fusion 风格与当前主题 QPalette 同步到 QApplication，彻底杜绝 Windows 深色弹出层色差。"""
    from PySide6.QtWidgets import QApplication, QComboBox

    tid = normalize_theme_id(theme_id or _CURRENT_THEME_ID)
    pal = build_palette(tid)
    target_app = app if app is not None else QApplication.instance()
    if isinstance(target_app, QApplication):
        try:
            cur_style = target_app.style()
            if cur_style is None or cur_style.objectName().lower() != "fusion":
                target_app.setStyle("Fusion")
        except Exception:
            pass
        try:
            target_app.setPalette(pal)
        except Exception:
            pass
        # 同步刷新所有已存在 QComboBox 的弹出列表及弹出容器窗口调色板，避免残留旧主题底色
        try:
            popup_qss = _combo_popup_stylesheet(tid)
            for top in target_app.topLevelWidgets():
                for cb in top.findChildren(QComboBox):
                    view = cb.view()
                    if view is not None:
                        view.setPalette(pal)
                        view.setStyleSheet(popup_qss)
                        vp = view.viewport()
                        if vp is not None:
                            vp.setPalette(pal)
                            vp.update()
                        popup_win = view.window()
                        if popup_win is not None and popup_win is not top:
                            popup_win.setPalette(pal)
                            popup_win.update()
        except Exception:
            pass
    return pal


def _combo_popup_stylesheet(theme_id: str | None = None) -> str:
    """生成 QComboBox 弹出列表专用样式（兼顾浅色与深色主题的清晰对比度）。"""
    tid = normalize_theme_id(theme_id or _CURRENT_THEME_ID)
    spec = THEMES[tid]
    popup_bg = spec.navy if spec.is_light else spec.night
    hover_bg = "#EAF2F2" if spec.is_light else spec.navy
    sel_text = spec.ivory if spec.is_light else spec.gold_hi
    return (
        f"QAbstractItemView, QListView {{"
        f" background-color: {popup_bg}; color: {spec.ivory};"
        f" border: 1px solid {spec.gold};"
        f" selection-background-color: {spec.royal}; selection-color: {sel_text};"
        f" outline: none; padding: 3px; }}"
        f"QAbstractItemView::item, QListView::item {{"
        f" background-color: {popup_bg}; color: {spec.ivory};"
        f" min-height: 24px; padding: 4px 10px; border-radius: 4px; }}"
        f"QAbstractItemView::item:hover, QListView::item:hover {{"
        f" background-color: {hover_bg}; color: {spec.gold_hi}; }}"
        f"QAbstractItemView::item:selected, QListView::item:selected {{"
        f" background-color: {spec.royal}; color: {sel_text}; }}"
    )


def qc(hex_color: str, alpha: int = 255) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


def _rgba(hex_color: str, alpha: int) -> str:
    c = QColor(hex_color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {alpha})"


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


@lru_cache(maxsize=8)
def _theme_icon_urls(theme_id: str | None = None) -> dict[str, str]:
    """按 theme_id 隔离缓存箭头与勾选图标路径（防止切换主题后复用旧色图标）。"""
    tid = normalize_theme_id(theme_id or _CURRENT_THEME_ID)
    spec = THEMES[tid]
    icon_dir = Path(tempfile.gettempdir()) / "svhp_theme_icons_v2" / tid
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

    arrow_normal = qc(spec.gold if spec.is_light else spec.gold_hi)
    arrow_hover = qc(spec.gold_hi if spec.is_light else spec.ivory)
    arrow_disabled = qc(spec.mist, 120)
    check_fg = qc("#FFFFFF") if spec.is_light else qc(spec.ink)
    check_dis_fg = qc("#FFFFFF", 200) if spec.is_light else qc(spec.night, 190)

    return {
        "up": _write_icon_png(icon_dir / "arrow_up.png", _draw_chevron(arrow_normal, up=True)),
        "up_hover": _write_icon_png(icon_dir / "arrow_up_hover.png", _draw_chevron(arrow_hover, up=True)),
        "up_disabled": _write_icon_png(icon_dir / "arrow_up_disabled.png", _draw_chevron(arrow_disabled, up=True)),
        "down": _write_icon_png(icon_dir / "arrow_down.png", _draw_chevron(arrow_normal, up=False)),
        "down_hover": _write_icon_png(icon_dir / "arrow_down_hover.png", _draw_chevron(arrow_hover, up=False)),
        "down_disabled": _write_icon_png(icon_dir / "arrow_down_disabled.png", _draw_chevron(arrow_disabled, up=False)),
        "check": _write_icon_png(icon_dir / "check.png", _draw_check(check_fg)),
        "check_disabled": _write_icon_png(icon_dir / "check_disabled.png", _draw_check(check_dis_fg)),
    }


def stylesheet(*, liquid_glass: bool | None = None, theme_id: str | None = None) -> str:
    """全局 QSS：根据当前主题 Token 与液态玻璃状态动态生成高对比原生控件样式。"""
    tid = normalize_theme_id(theme_id or _CURRENT_THEME_ID)
    spec = THEMES[tid]
    icons = _theme_icon_urls(tid)
    glass = _LIQUID_GLASS if liquid_glass is None else bool(liquid_glass)

    if spec.is_light:
        ctrl_bg = "rgba(255, 255, 255, 210)" if glass else "#FFFFFF"
        ctrl_hover_bg = "rgba(244, 249, 249, 238)" if glass else "#F4F8F7"
        ctrl_border = "rgba(154, 178, 178, 185)" if glass else spec.silver_lo
        ctrl_sep = "rgba(166, 186, 186, 130)" if glass else "#D5DFDD"
        ctrl_btn_bg = "rgba(37, 91, 99, 14)" if glass else "#F1F5F4"
        ctrl_btn_hover = "rgba(37, 91, 99, 36)"
        ctrl_btn_press = "rgba(37, 91, 99, 64)"
        log_bg = "rgba(255, 255, 255, 196)" if glass else "#FAFCFB"
        disabled_bg = "#EEF2F1"
        disabled_fg = "rgba(82, 100, 105, 135)"
        disabled_border = "rgba(180, 194, 192, 130)"
        scroll_handle = "rgba(89, 109, 114, 115)"
        check_bg = f"qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {spec.gold}, stop:1 {spec.gold_hi})"
        sel_text = spec.ivory
        btn_hover_text = spec.ivory
        menu_bg = spec.navy
        menu_sep = _rgba(spec.gold, 55)
        popup_bg = spec.navy
        popup_hover_bg = "#EAF2F2"
        spin_fg = spec.gold_hi
        radius = "7px" if glass else "5px"
    else:
        ctrl_bg = _rgba(spec.navy, 138) if glass else _rgba(spec.night, 232)
        ctrl_hover_bg = _rgba(spec.royal, 152) if glass else _rgba(spec.navy, 244)
        ctrl_border = _rgba(spec.silver, 132) if glass else _rgba(spec.silver_lo, 170)
        ctrl_sep = _rgba(spec.silver, 92) if glass else _rgba(spec.silver_lo, 125)
        ctrl_btn_bg = _rgba(spec.silver, 30) if glass else _rgba(spec.navy, 205)
        ctrl_btn_hover = _rgba(spec.gold, 65)
        ctrl_btn_press = _rgba(spec.gold, 115)
        log_bg = _rgba(spec.ink, 118) if glass else _rgba(spec.ink, 185)
        disabled_bg = _rgba(spec.night, 112)
        disabled_fg = _rgba(spec.mist, 125)
        disabled_border = _rgba(spec.silver_lo, 78)
        scroll_handle = _rgba(spec.silver, 135)
        check_bg = f"qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {spec.gold_hi}, stop:1 {spec.gold})"
        sel_text = spec.gold_hi
        btn_hover_text = spec.ivory
        menu_bg = spec.navy
        menu_sep = _rgba(spec.gold, 85)
        popup_bg = spec.night
        popup_hover_bg = spec.navy
        spin_fg = spec.gold_hi
        radius = "7px" if glass else ("3px" if spec.frame_style == "chamfer" else "4px")

    return f"""
    QWidget {{ color: {spec.ivory}; font-family: "{family('sans')}"; font-size: 9.5pt; }}
    QToolTip {{ background: {spec.navy if spec.is_light else spec.night}; color: {spec.gold_hi}; border: 1px solid {ctrl_border}; padding: 5px 9px; font-size: 9pt; }}
    QMenu {{
        background-color: {menu_bg};
        color: {spec.ivory};
        border: 1px solid {spec.gold};
        border-radius: 6px;
        padding: 6px 4px;
        font-family: "{family('sans')}";
        font-size: 9.5pt;
    }}
    QMenu::item {{
        background-color: transparent;
        color: {spec.ivory};
        padding: 7px 24px 7px 14px;
        margin: 1px 4px;
        border-radius: 4px;
    }}
    QMenu::item:selected {{
        background-color: {spec.royal};
        color: {sel_text};
    }}
    QMenu::item:disabled {{
        color: {spec.mist};
    }}
    QMenu::separator {{
        height: 1px;
        background: {menu_sep};
        margin: 5px 10px;
    }}
    QPlainTextEdit {{
        background: {log_bg}; border: {"1px solid " + ctrl_border if spec.is_light else "none"}; color: {spec.ivory};
        font-family: "{family('mono')}"; font-size: 9pt; selection-background-color: {spec.royal};
        padding: 6px 8px; border-radius: {radius};
    }}
    QScrollBar:vertical {{ background: transparent; width: 7px; margin: 4px 0; }}
    QScrollBar::handle:vertical {{ background: {scroll_handle}; border-radius: 3px; min-height: 28px; }}
    QScrollBar::handle:vertical:hover {{ background: {spec.gold}; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ height: 0; background: none; }}
    QLabel#caption {{ color: {spec.mist}; font-size: 9pt; }}
    QLabel#link {{ color: {spec.gold}; font-size: 9pt; }}
    QLabel#link:hover {{ color: {spec.gold_hi}; }}
    QDialog, QInputDialog, QMessageBox {{ background: {spec.night}; color: {spec.ivory}; }}
    QDialog QLabel, QInputDialog QLabel, QMessageBox QLabel {{ color: {spec.ivory}; background: transparent; }}
    QDialogButtonBox QPushButton, QMessageBox QPushButton, QInputDialog QPushButton {{
        background: {spec.navy}; color: {spec.gold_hi}; border: 1px solid {spec.gold}; border-radius: 4px;
        padding: 5px 18px; min-width: 72px;
    }}
    QDialogButtonBox QPushButton:hover, QMessageBox QPushButton:hover, QInputDialog QPushButton:hover {{
        background: {spec.royal}; color: {btn_hover_text}; border-color: {spec.gold_hi};
    }}
    QDialogButtonBox QPushButton:pressed, QMessageBox QPushButton:pressed, QInputDialog QPushButton:pressed {{
        background: {spec.gold_lo}; color: {"#FFFFFF" if spec.is_light else spec.ivory};
    }}
    QCheckBox {{
        color: {spec.ivory}; spacing: 8px; background: transparent; font-size: 9.2pt;
    }}
    QCheckBox:hover {{ color: {spec.gold_hi}; }}
    QCheckBox:disabled {{ color: {disabled_fg}; }}
    QCheckBox::indicator {{
        width: 15px; height: 15px;
        border: 1px solid {ctrl_border}; border-radius: 4px;
        background: {ctrl_bg};
    }}
    QCheckBox::indicator:hover {{
        border-color: {spec.gold}; background: {ctrl_hover_bg};
    }}
    QCheckBox::indicator:checked {{
        border: 1px solid {spec.gold_hi};
        background: {check_bg};
        image: url("{icons['check']}");
    }}
    QCheckBox::indicator:checked:hover {{ border-color: {spec.ivory}; }}
    QCheckBox::indicator:disabled {{
        border-color: {disabled_border}; background: {disabled_bg};
    }}
    QCheckBox::indicator:checked:disabled {{
        border-color: {_rgba(spec.gold_lo, 140)};
        background: {_rgba(spec.gold_lo, 155)};
        image: url("{icons['check_disabled']}");
    }}
    QLineEdit {{
        background: {ctrl_bg}; color: {spec.ivory};
        border: 1px solid {ctrl_border}; border-radius: {radius};
        padding: 4px 10px; font-size: 9.2pt;
        selection-background-color: {spec.royal}; selection-color: {sel_text};
    }}
    QLineEdit:hover {{ border: 1px solid {spec.gold}; }}
    QLineEdit:focus {{ border: 1px solid {spec.gold_hi}; background: {ctrl_hover_bg}; }}
    QLineEdit:disabled {{
        color: {disabled_fg};
        background: {disabled_bg};
        border-color: {disabled_border};
    }}
    QComboBox {{
        background: {ctrl_bg}; color: {spec.ivory};
        border: 1px solid {ctrl_border}; border-radius: {radius};
        padding: 4px 26px 4px 10px; font-size: 9pt; min-width: 146px;
    }}
    QComboBox:hover, QComboBox:on {{ border: 1px solid {spec.gold}; color: {spec.gold_hi}; background: {ctrl_hover_bg}; }}
    QComboBox:disabled {{
        color: {disabled_fg};
        background: {disabled_bg};
        border-color: {disabled_border};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: border; subcontrol-position: top right;
        width: 22px; margin: 1px 1px 1px 0;
        border: none; border-left: 1px solid {ctrl_sep};
        border-top-right-radius: {radius}; border-bottom-right-radius: {radius};
        background: {ctrl_btn_bg};
    }}
    QComboBox::drop-down:hover {{ background: {ctrl_btn_hover}; }}
    QComboBox::drop-down:disabled {{
        background: {disabled_bg};
        border-left-color: {disabled_border};
    }}
    QComboBox::down-arrow {{
        width: 10px; height: 10px;
        image: url("{icons['down']}");
    }}
    QComboBox::down-arrow:hover, QComboBox::down-arrow:on {{ image: url("{icons['down_hover']}"); }}
    QComboBox::down-arrow:disabled {{ image: url("{icons['down_disabled']}"); }}
    QComboBoxPrivateContainer {{
        background-color: {popup_bg};
        border: 1px solid {spec.gold};
        border-radius: 6px;
        padding: 2px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {popup_bg};
        color: {spec.ivory};
        border: 1px solid {spec.gold};
        selection-background-color: {spec.royal};
        selection-color: {sel_text};
        outline: none;
        padding: 3px;
    }}
    QComboBox QAbstractItemView::item {{
        background-color: {popup_bg};
        color: {spec.ivory};
        min-height: 24px;
        padding: 4px 10px;
        border-radius: 4px;
    }}
    QComboBox QAbstractItemView::item:hover {{
        background-color: {popup_hover_bg};
        color: {spec.gold_hi};
    }}
    QComboBox QAbstractItemView::item:selected {{
        background-color: {spec.royal};
        color: {sel_text};
    }}
    QListWidget, QListView {{
        background-color: {popup_bg};
        color: {spec.ivory};
        border: 1px solid {ctrl_border};
        border-radius: {radius};
        outline: none;
    }}
    QListWidget::item:hover, QListView::item:hover {{
        background-color: {popup_hover_bg};
        color: {spec.gold_hi};
    }}
    QListWidget::item:selected, QListView::item:selected {{
        background-color: {spec.royal};
        color: {sel_text};
    }}
    QSpinBox {{
        background: {ctrl_bg}; color: {spin_fg};
        border: 1px solid {ctrl_border}; border-radius: {radius};
        padding: 3px 26px 3px 8px; font-family: "{family('mono')}"; font-size: 9.2pt; min-width: 82px;
        selection-background-color: {spec.royal}; selection-color: {sel_text};
    }}
    QSpinBox:hover {{ border: 1px solid {spec.gold}; }}
    QSpinBox:focus {{ border: 1px solid {spec.gold_hi}; background: {ctrl_hover_bg}; }}
    QSpinBox:disabled {{
        color: {disabled_fg};
        background: {disabled_bg};
        border-color: {disabled_border};
    }}
    QSpinBox::up-button {{
        subcontrol-origin: border; subcontrol-position: top right;
        width: 22px; margin: 1px 1px 0 0;
        border: none; border-left: 1px solid {ctrl_sep};
        border-bottom: 1px solid {ctrl_sep};
        border-top-right-radius: {radius};
        background: {ctrl_btn_bg};
    }}
    QSpinBox::up-button:hover {{ background: {ctrl_btn_hover}; border-left-color: {spec.gold}; }}
    QSpinBox::up-button:pressed {{ background: {ctrl_btn_press}; }}
    QSpinBox::up-button:disabled {{
        background: {disabled_bg};
        border-left-color: {disabled_border};
        border-bottom-color: {disabled_border};
    }}
    QSpinBox::down-button {{
        subcontrol-origin: border; subcontrol-position: bottom right;
        width: 22px; margin: 0 1px 1px 0;
        border: none; border-left: 1px solid {ctrl_sep};
        border-bottom-right-radius: {radius};
        background: {ctrl_btn_bg};
    }}
    QSpinBox::down-button:hover {{ background: {ctrl_btn_hover}; border-left-color: {spec.gold}; }}
    QSpinBox::down-button:pressed {{ background: {ctrl_btn_press}; }}
    QSpinBox::down-button:disabled {{
        background: {disabled_bg};
        border-left-color: {disabled_border};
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
