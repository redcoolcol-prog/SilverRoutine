"""PyInstaller GUI 打包入口（无控制台窗口直开 SVHP 启动器）。"""

from __future__ import annotations

import os
import sys

# 确保冻结环境下标准库与日志默认使用 UTF-8
os.environ.setdefault("PYTHONUTF8", "1")

from svhp.gui import launch_gui  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(launch_gui())
