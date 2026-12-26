"""独立玩法自动发现注册表。

扫描 ``svhp.activities`` 下的直接子模块或子包（跳过 ``base`` 与下划线开头模块），
幂等导入并收集所有通过 ``register_activity`` 注册的玩法。单个模块异常仅记录告警，
不会拖垮主程序或阻断其余玩法加载。
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
import sys

from svhp.activities.base import ActivityHost, ActivitySpec
from svhp.engine import register_task

log = logging.getLogger("svhp")

_ACTIVITIES: dict[str, ActivitySpec] = {}
_DISCOVERED_MODULES: set[str] = set()


def register_activity(spec: ActivitySpec) -> ActivitySpec:
    """注册一个独立玩法；若提供 ``run_task`` 则同步桥接至任务引擎。"""
    _ACTIVITIES[spec.id] = spec
    if spec.run_task is not None:
        register_task(spec.id, spec.name, spec.subtitle)(spec.run_task)
    return spec


def list_activities() -> list[ActivitySpec]:
    """按 ``(order, id)`` 排序返回全部已注册玩法。"""
    return sorted(_ACTIVITIES.values(), key=lambda s: (s.order, s.id))


def get_activity(activity_id: str) -> ActivitySpec:
    """按 ID 获取已注册玩法，不存在时抛出 ``KeyError``。"""
    if activity_id not in _ACTIVITIES:
        raise KeyError(f"未知玩法: {activity_id}（可选: {', '.join(_ACTIVITIES)}）")
    return _ACTIVITIES[activity_id]


def _iter_activity_module_names() -> list[str]:
    """收集 ``svhp.activities`` 下的直接子模块名（源码目录 + PyInstaller 冻结 toc 双保险）。"""
    names: list[str] = []
    seen: set[str] = set()

    def _add(mod_name: str) -> None:
        if not mod_name or mod_name == "base" or mod_name.startswith("_") or mod_name in seen:
            return
        seen.add(mod_name)
        names.append(mod_name)

    # 1) 常规源码 / wheel 目录扫描
    try:
        for info in pkgutil.iter_modules(__path__):
            _add(info.name)
    except Exception as exc:  # noqa: BLE001 - 极端冻结态下 __path__ 不可遍历时交由 toc 兜底
        log.debug("pkgutil.iter_modules(%s) 遍历跳过：%s", __name__, exc)

    # 2) PyInstaller 冻结态兜底：扫描 sys.meta_path 中带 toc 的冻结导入器
    prefix = f"{__name__}."
    frozen_names: set[str] = set()
    is_frozen = bool(getattr(sys, "frozen", False))
    for finder in sys.meta_path:
        toc = getattr(finder, "toc", None)
        if toc is None:
            continue
        try:
            entries = list(toc)
        except TypeError:
            continue
        for entry in entries:
            if not isinstance(entry, str) or not entry.startswith(prefix):
                continue
            rest = entry[len(prefix):]
            sub = rest.split(".", 1)[0]
            if sub and sub != "base" and not sub.startswith("_"):
                frozen_names.add(sub)
    if frozen_names:
        for sub in sorted(frozen_names):
            _add(sub)
    elif is_frozen and not names:
        log.warning("检测到冻结运行环境，但未能从 sys.meta_path.toc 发现任何 %s 子模块", __name__)

    return names


def discover_activities() -> list[ActivitySpec]:
    """自动扫描并幂等导入 ``svhp.activities`` 下的所有直接子模块与子包。"""
    for name in _iter_activity_module_names():
        fullname = f"{__name__}.{name}"
        if fullname in _DISCOVERED_MODULES and fullname in sys.modules:
            continue
        try:
            importlib.import_module(fullname)
            _DISCOVERED_MODULES.add(fullname)
        except Exception as exc:  # noqa: BLE001 - 单模块故障隔离
            log.warning("加载独立玩法模块 %s 失败（已跳过）：%s", fullname, exc)
    return list_activities()


__all__ = [
    "ActivityHost",
    "ActivitySpec",
    "discover_activities",
    "get_activity",
    "list_activities",
    "register_activity",
]
