"""雷达自定义快捷键模型与解析工具（纯标准库，支持单键 / Ctrl+Shift+Alt 组合键 / 鼠标侧键）。

硬边界：
- 仅做纯只读 GetAsyncKeyState 按键状态查询与绑定配置解析，绝不拦截或向游戏发送任何输入；
- F8 为全局急停系统保留键，严禁被雷达热键占用。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

# 常用虚拟键码（Win32 VK_*，纯数字常量以便跨平台单测）
VK_BACK = 0x08
VK_TAB = 0x09
VK_RETURN = 0x0D
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_SPACE = 0x20
VK_PRIOR = 0x21  # PageUp
VK_NEXT = 0x22   # PageDown
VK_END = 0x23
VK_HOME = 0x24
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28
VK_INSERT = 0x2D
VK_DELETE = 0x2E
VK_XBUTTON1 = 0x05  # 鼠标后退侧键
VK_XBUTTON2 = 0x06  # 鼠标前进侧键
VK_F8 = 0x77        # 全局急停（永久保留）

_NAME_TO_VK: dict[str, int] = {
    "MOUSE4": VK_XBUTTON1,
    "XBUTTON1": VK_XBUTTON1,
    "MOUSE5": VK_XBUTTON2,
    "XBUTTON2": VK_XBUTTON2,
    "TAB": VK_TAB,
    "SPACE": VK_SPACE,
    "ENTER": VK_RETURN,
    "RETURN": VK_RETURN,
    "INSERT": VK_INSERT,
    "INS": VK_INSERT,
    "DELETE": VK_DELETE,
    "DEL": VK_DELETE,
    "HOME": VK_HOME,
    "END": VK_END,
    "PGUP": VK_PRIOR,
    "PAGEUP": VK_PRIOR,
    "PGDN": VK_NEXT,
    "PAGEDOWN": VK_NEXT,
    "UP": VK_UP,
    "DOWN": VK_DOWN,
    "LEFT": VK_LEFT,
    "RIGHT": VK_RIGHT,
    "`": 0xC0,
    "~": 0xC0,
    "-": 0xBD,
    "=": 0xBB,
    "[": 0xDB,
    "]": 0xDD,
    "\\": 0xDC,
    ";": 0xBA,
    "'": 0xDE,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
}
for _i in range(1, 13):
    _NAME_TO_VK[f"F{_i}"] = 0x6F + _i
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    _NAME_TO_VK[_c] = ord(_c)
for _d in "0123456789":
    _NAME_TO_VK[_d] = ord(_d)

_VK_TO_NAME: dict[int, str] = {
    VK_XBUTTON1: "Mouse4",
    VK_XBUTTON2: "Mouse5",
    VK_TAB: "Tab",
    VK_SPACE: "Space",
    VK_RETURN: "Enter",
    VK_INSERT: "Insert",
    VK_DELETE: "Delete",
    VK_HOME: "Home",
    VK_END: "End",
    VK_PRIOR: "PgUp",
    VK_NEXT: "PgDn",
    VK_UP: "Up",
    VK_DOWN: "Down",
    VK_LEFT: "Left",
    VK_RIGHT: "Right",
    0xC0: "`",
    0xBD: "-",
    0xBB: "=",
    0xDB: "[",
    0xDD: "]",
    0xDC: "\\",
    0xBA: ";",
    0xDE: "'",
    0xBC: ",",
    0xBE: ".",
    0xBF: "/",
}
for _i in range(1, 13):
    _VK_TO_NAME[0x6F + _i] = f"F{_i}"
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    _VK_TO_NAME[ord(_c)] = _c
for _d in "0123456789":
    _VK_TO_NAME[ord(_d)] = _d

# 系统支持的快捷键槽位定义（顺序即 UI 展示顺序）
HOTKEY_SLOTS: tuple[tuple[str, str, str], ...] = (
    ("bigmap", "全城交互大地图", "F9"),
    ("mark", "勾选最近 / 追踪点位", "F10"),
    ("skip", "暂跳过眼前点位", "Shift+F10"),
    ("undo", "撤销上一条勾选", "Ctrl+F10"),
    ("clickthrough", "穿透 ↔ 交互模式", "F11"),
    ("overlay_mode", "浮窗三态（展开/胶囊/隐藏）", "F12"),
    ("floor_up", "室内上一层 / 返回地表", "Alt+PgUp"),
    ("floor_down", "室内下一层 / 进入附近室内", "Alt+PgDn"),
)
HOTKEY_LABELS: dict[str, str] = {k: lbl for k, lbl, _ in HOTKEY_SLOTS}
HOTKEY_DEFAULTS: dict[str, str] = {k: dft for k, _, dft in HOTKEY_SLOTS}


@dataclass(frozen=True)
class HotkeyBinding:
    """单个热键绑定（虚拟键码 + 精确修饰键组合）。"""

    vk: int
    ctrl: bool = False
    shift: bool = False
    alt: bool = False

    def is_valid(self) -> bool:
        return self.vk > 0 and self.vk not in (VK_SHIFT, VK_CONTROL, VK_MENU)

    def is_reserved_stop_key(self) -> bool:
        return self.vk == VK_F8 and not self.ctrl and not self.shift and not self.alt

    def key_tuple(self) -> tuple[int, bool, bool, bool]:
        return (int(self.vk), bool(self.ctrl), bool(self.shift), bool(self.alt))

    def display_text(self) -> str:
        if not self.is_valid():
            return "未绑定"
        parts: list[str] = []
        if self.ctrl:
            parts.append("Ctrl")
        if self.alt:
            parts.append("Alt")
        if self.shift:
            parts.append("Shift")
        parts.append(_VK_TO_NAME.get(self.vk, f"VK_{self.vk:02X}"))
        return "+".join(parts)

    def short_text(self) -> str:
        """用于小雷达顶部紧凑展示的简短键名（如 ^F10 / !M / F9 / M4）。"""
        if not self.is_valid():
            return "无"
        prefix = ("^" if self.ctrl else "") + ("!" if self.alt else "") + ("+" if self.shift else "")
        base = _VK_TO_NAME.get(self.vk, f"{self.vk:02X}")
        if base == "Mouse4":
            base = "M4"
        elif base == "Mouse5":
            base = "M5"
        return f"{prefix}{base}"

    def to_str(self) -> str:
        return "" if not self.is_valid() else self.display_text()

    @classmethod
    def from_str(cls, raw: str | None) -> HotkeyBinding | None:
        s = str(raw or "").strip()
        if not s or s == "未绑定":
            return None
        ctrl = False
        shift = False
        alt = False
        main_vk = 0
        for tok in s.replace(" ", "").split("+"):
            up = tok.upper()
            if not up:
                continue
            if up in ("CTRL", "CONTROL"):
                ctrl = True
            elif up == "SHIFT":
                shift = True
            elif up in ("ALT", "MENU"):
                alt = True
            elif up in _NAME_TO_VK:
                main_vk = _NAME_TO_VK[up]
            elif up.startswith("VK_") and len(up) > 3:
                try:
                    main_vk = int(up[3:], 16)
                except ValueError:
                    return None
            else:
                return None
        if main_vk <= 0 or main_vk in (VK_SHIFT, VK_CONTROL, VK_MENU):
            return None
        return cls(vk=main_vk, ctrl=ctrl, shift=shift, alt=alt)

    def is_pressed(self, vk_checker: Callable[[int], bool]) -> bool:
        """精确判断热键是否按下（要求修饰键状态完全一致，防 E 与 Ctrl+E 互相误触）。"""
        if not self.is_valid():
            return False
        if not vk_checker(self.vk):
            return False
        if bool(vk_checker(VK_CONTROL)) != self.ctrl:
            return False
        if bool(vk_checker(VK_SHIFT)) != self.shift:
            return False
        if bool(vk_checker(VK_MENU)) != self.alt:
            return False
        return True


def _default_binding(slot: str) -> HotkeyBinding:
    b = HotkeyBinding.from_str(HOTKEY_DEFAULTS[slot])
    assert b is not None
    return b


@dataclass(frozen=True)
class HotkeyMap:
    """雷达快捷键完整映射（未配置/损坏字段自动回退默认值）。"""

    bigmap: HotkeyBinding = field(default_factory=lambda: _default_binding("bigmap"))
    mark: HotkeyBinding = field(default_factory=lambda: _default_binding("mark"))
    skip: HotkeyBinding = field(default_factory=lambda: _default_binding("skip"))
    undo: HotkeyBinding = field(default_factory=lambda: _default_binding("undo"))
    clickthrough: HotkeyBinding = field(default_factory=lambda: _default_binding("clickthrough"))
    overlay_mode: HotkeyBinding = field(default_factory=lambda: _default_binding("overlay_mode"))
    floor_up: HotkeyBinding = field(default_factory=lambda: _default_binding("floor_up"))
    floor_down: HotkeyBinding = field(default_factory=lambda: _default_binding("floor_down"))

    def get(self, slot: str) -> HotkeyBinding:
        return getattr(self, slot)

    def with_slot(self, slot: str, binding: HotkeyBinding) -> HotkeyMap:
        if slot not in HOTKEY_DEFAULTS:
            return self
        kwargs = {k: getattr(self, k) for k, _, _ in HOTKEY_SLOTS}
        kwargs[slot] = binding
        return HotkeyMap(**kwargs)

    def to_dict(self) -> dict[str, str]:
        return {k: getattr(self, k).to_str() for k, _, _ in HOTKEY_SLOTS}

    @classmethod
    def from_dict(cls, raw) -> HotkeyMap:
        if not isinstance(raw, dict):
            return cls()
        kwargs: dict[str, HotkeyBinding] = {}
        for slot, _, default_str in HOTKEY_SLOTS:
            parsed = HotkeyBinding.from_str(raw.get(slot)) if slot in raw else None
            if parsed is None or parsed.is_reserved_stop_key():
                # 兼容显式传空字符串表示禁用（仅当键存在且值为 "" 时允许留空）
                if slot in raw and str(raw.get(slot) or "").strip() == "":
                    parsed = HotkeyBinding(vk=0)
                else:
                    parsed = HotkeyBinding.from_str(default_str)
            assert parsed is not None
            kwargs[slot] = parsed
        return cls(**kwargs)


def detect_hotkey_conflicts(hmap: HotkeyMap) -> list[str]:
    """检测重复绑定或占用了 F8 全局急停的冲突提示文案列表（空列表=无冲突）。"""
    warnings: list[str] = []
    seen: dict[tuple[int, bool, bool, bool], list[str]] = {}
    for slot, label, _ in HOTKEY_SLOTS:
        b = hmap.get(slot)
        if not b.is_valid():
            continue
        if b.is_reserved_stop_key():
            warnings.append(f"「{label}」不可占用全局急停键 F8")
            continue
        seen.setdefault(b.key_tuple(), []).append(label)
    for key_t, labels in seen.items():
        if len(labels) >= 2:
            disp = HotkeyBinding(*key_t).display_text()
            warnings.append(f"键位 {disp} 冲突：{' / '.join(labels)}")
    return warnings


def _to_int(val) -> int:
    """兼容 PySide6 枚举（IntFlag/Enum 需取 .value）与普通整数。"""
    return int(getattr(val, "value", val))


def qt_key_to_binding(qt_key, qt_mods, native_vk: int = 0) -> HotkeyBinding | None:
    """将 Qt KeyPressEvent 的 (key, modifiers, nativeVirtualKey) 转为 HotkeyBinding（供 UI 单击录入使用）。

    支持中文输入法开启时通过 native_vk 兜底读取真实物理键码。
    """
    from PySide6.QtCore import Qt

    key = _to_int(qt_key)
    mods = _to_int(qt_mods)
    # 忽略单独按下的修饰键
    if key in (
        _to_int(Qt.Key.Key_Control),
        _to_int(Qt.Key.Key_Shift),
        _to_int(Qt.Key.Key_Alt),
        _to_int(Qt.Key.Key_Meta),
        _to_int(Qt.Key.Key_unknown),
    ):
        # 中文输入法吞键时 key 可能是 Key_unknown，但 native_vk 仍有效
        if key != _to_int(Qt.Key.Key_unknown) or not native_vk:
            return None
    ctrl = bool(mods & _to_int(Qt.KeyboardModifier.ControlModifier))
    shift = bool(mods & _to_int(Qt.KeyboardModifier.ShiftModifier))
    alt = bool(mods & _to_int(Qt.KeyboardModifier.AltModifier))

    vk = 0
    if _to_int(Qt.Key.Key_F1) <= key <= _to_int(Qt.Key.Key_F12):
        vk = 0x70 + (key - _to_int(Qt.Key.Key_F1))
    elif _to_int(Qt.Key.Key_A) <= key <= _to_int(Qt.Key.Key_Z):
        vk = ord("A") + (key - _to_int(Qt.Key.Key_A))
    elif _to_int(Qt.Key.Key_0) <= key <= _to_int(Qt.Key.Key_9):
        vk = ord("0") + (key - _to_int(Qt.Key.Key_0))
    else:
        special_map = {
            _to_int(Qt.Key.Key_Tab): VK_TAB,
            _to_int(Qt.Key.Key_Space): VK_SPACE,
            _to_int(Qt.Key.Key_Return): VK_RETURN,
            _to_int(Qt.Key.Key_Enter): VK_RETURN,
            _to_int(Qt.Key.Key_Insert): VK_INSERT,
            _to_int(Qt.Key.Key_Delete): VK_DELETE,
            _to_int(Qt.Key.Key_Home): VK_HOME,
            _to_int(Qt.Key.Key_End): VK_END,
            _to_int(Qt.Key.Key_PageUp): VK_PRIOR,
            _to_int(Qt.Key.Key_PageDown): VK_NEXT,
            _to_int(Qt.Key.Key_Up): VK_UP,
            _to_int(Qt.Key.Key_Down): VK_DOWN,
            _to_int(Qt.Key.Key_Left): VK_LEFT,
            _to_int(Qt.Key.Key_Right): VK_RIGHT,
            _to_int(Qt.Key.Key_QuoteLeft): 0xC0,
            _to_int(Qt.Key.Key_AsciiTilde): 0xC0,
            _to_int(Qt.Key.Key_Minus): 0xBD,
            _to_int(Qt.Key.Key_Equal): 0xBB,
            _to_int(Qt.Key.Key_BracketLeft): 0xDB,
            _to_int(Qt.Key.Key_BracketRight): 0xDD,
            _to_int(Qt.Key.Key_Backslash): 0xDC,
            _to_int(Qt.Key.Key_Semicolon): 0xBA,
            _to_int(Qt.Key.Key_Apostrophe): 0xDE,
            _to_int(Qt.Key.Key_Comma): 0xBC,
            _to_int(Qt.Key.Key_Period): 0xBE,
            _to_int(Qt.Key.Key_Slash): 0xBF,
        }
        vk = special_map.get(key, 0)
    # 兜底：中文输入法 / 特殊键位直接读 Windows 物理虚拟键码
    if vk <= 0 and native_vk in _VK_TO_NAME:
        vk = int(native_vk)
    if vk <= 0:
        return None
    return HotkeyBinding(vk=vk, ctrl=ctrl, shift=shift, alt=alt)
