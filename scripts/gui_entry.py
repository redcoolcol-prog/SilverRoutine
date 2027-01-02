"""PyInstaller GUI 打包入口（无控制台窗口直开 SVHP 启动器，支持 <1MB 轻量补丁挂载与故障回滚）。"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import re
import sys
from pathlib import Path

# 确保冻结环境下标准库与日志默认使用 UTF-8
os.environ.setdefault("PYTHONUTF8", "1")

_VER_RE = re.compile(
    r"^\s*[vV]?(?P<core>\d+(?:\.\d+)*)"
    r"(?:[-._]?(?P<pre>[A-Za-z][0-9A-Za-z.-]*))?"
    r"(?:\+[0-9A-Za-z.-]+)?\s*$"
)
_PRE_TOKEN_RE = re.compile(r"\d+|[A-Za-z]+")
_PRE_STAGE_ORDER: dict[str, int] = {
    "dev": 0,
    "a": 1,
    "alpha": 1,
    "b": 2,
    "beta": 2,
    "rc": 3,
}


def _parse_simple_ver(ver: str) -> tuple[tuple[int, ...], int, tuple[tuple[int, int | str], ...]] | None:
    """与 svhp.updater.parse_version() 同口径的版本解析（确保 1.0.34-beta.1 < 1.0.34）。"""
    m = _VER_RE.match(str(ver or ""))
    if not m:
        return None
    parts = [int(x) for x in m.group("core").split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    pre_raw = m.group("pre")
    if not pre_raw:
        return (tuple(parts), 1, ())
    tokens: list[tuple[int, int | str]] = []
    for tok in _PRE_TOKEN_RE.findall(pre_raw):
        if tok.isdigit():
            tokens.append((1, int(tok)))
        else:
            low = tok.lower()
            if low in _PRE_STAGE_ORDER:
                tokens.append((0, _PRE_STAGE_ORDER[low]))
            else:
                tokens.append((2, low))
    return (tuple(parts), 0, tuple(tokens))


class _PatchFinder(importlib.abc.MetaPathFinder):
    """仅拦截 svhp 命名空间的目录查找器（插在 PyiFrozenImporter 之前，零影响第三方重依赖）。"""

    def __init__(self, patch_root: Path) -> None:
        self.patch_root = Path(patch_root).resolve()

    def find_spec(self, fullname: str, path=None, target=None):  # noqa: ANN001, ANN201
        if fullname != "svhp" and not fullname.startswith("svhp."):
            return None
        search_paths = [str(self.patch_root)] if path is None else [str(p) for p in path]
        return importlib.machinery.PathFinder.find_spec(fullname, search_paths, target)


def activate_patch_overlay(app_root: Path) -> _PatchFinder | None:
    """校验并挂载 `patches/current` 轻量纯代码补丁；不匹配或版本不高于内置版时静默跳过。"""
    root = Path(app_root)
    patch_dir = root / "patches" / "current"
    patch_meta_path = patch_dir / "patch_meta.json"
    runtime_meta_path = root / "_internal" / "runtime_meta.json"
    if not patch_meta_path.is_file() or not (patch_dir / "svhp" / "__init__.py").is_file():
        return None
    try:
        pmeta = json.loads(patch_meta_path.read_text(encoding="utf-8"))
        if not isinstance(pmeta, dict):
            return None
        p_rh = str(pmeta.get("runtime_hash") or "").strip().lower()
        p_ver = _parse_simple_ver(str(pmeta.get("version") or ""))
        if runtime_meta_path.is_file():
            rmeta = json.loads(runtime_meta_path.read_text(encoding="utf-8"))
            if isinstance(rmeta, dict):
                r_rh = str(rmeta.get("runtime_hash") or "").strip().lower()
                r_ver = _parse_simple_ver(str(rmeta.get("base_version") or ""))
                if r_rh and p_rh and r_rh != p_rh:
                    return None
                if r_ver is not None and p_ver is not None and p_ver <= r_ver:
                    return None
    except Exception:  # noqa: BLE001
        return None

    finder = _PatchFinder(patch_dir)
    sys.meta_path.insert(0, finder)
    return finder


def deactivate_patch_overlay(finder: _PatchFinder | None) -> None:
    """卸载补丁查找器并清理已部分导入的 svhp 模块，安全回退到内置原始代码。"""
    if finder is not None:
        while finder in sys.meta_path:
            sys.meta_path.remove(finder)
    for mod_name in [k for k in list(sys.modules) if k == "svhp" or k.startswith("svhp.")]:
        sys.modules.pop(mod_name, None)


def _load_launch_gui():
    active_finder: _PatchFinder | None = None
    if getattr(sys, "frozen", False):
        app_root = Path(sys.executable).resolve().parent
        active_finder = activate_patch_overlay(app_root)
    try:
        from svhp.gui import launch_gui

        return launch_gui
    except Exception:
        if active_finder is not None:
            deactivate_patch_overlay(active_finder)
            from svhp.gui import launch_gui

            return launch_gui
        raise


if __name__ == "__main__":
    raise SystemExit(_load_launch_gui()(sys.argv[1:]))
