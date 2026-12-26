"""独立玩法协议与宿主接口定义。

每个独立玩法只需在 ``src/svhp/activities/<玩法名>/`` 子包内调用
``register_activity(ActivitySpec(...))``，即可自动挂载到 GUI 与 CLI，
无需修改主窗口、命令行入口或全局配置文件。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from svhp.config import DATA_DIR

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

    from svhp.engine import BotContext

ActivityMode = Literal["copilot", "auto", "hybrid"]

MODE_BADGES: dict[str, str] = {
    "copilot": "纯只读副驾",
    "auto": "自动脚本",
    "hybrid": "副驾 / 自动",
}


@dataclass(frozen=True)
class ActivitySpec:
    """单个独立玩法的声明式元数据与入口。"""

    id: str
    name: str
    subtitle: str
    mode: str = "auto"
    badge: str = ""
    order: int = 100
    eager_init: bool = False
    run_task: Callable[[BotContext], str] | None = None
    create_panel: Callable[[ActivityHost], QWidget] | None = None

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("玩法 id 不能为空")
        if self.mode not in MODE_BADGES:
            raise ValueError(f"不支持的玩法模式 {self.mode!r}（可选: {', '.join(MODE_BADGES)}）")

    @property
    def display_badge(self) -> str:
        """返回用于界面展示的徽章文案；未显式指定时按模式自动生成。"""
        return self.badge or MODE_BADGES.get(self.mode, "独立玩法")


class ActivityHost:
    """传递给各玩法面板的轻量宿主接口，隔离 ``LauncherWindow`` 内部细节。"""

    def __init__(
        self,
        *,
        log: Callable[[str, int], None] | None = None,
        get_launcher_path: Callable[[], str] | None = None,
        is_busy: Callable[[], bool] | None = None,
        run_auto_activity: Callable[..., bool] | None = None,
        request_stop: Callable[[], None] | None = None,
        data_dir: Path = DATA_DIR,
    ) -> None:
        self._log = log or (lambda text, level=logging.INFO: logging.getLogger("svhp").log(level, "%s", text))
        self._get_launcher_path = get_launcher_path or (lambda: "")
        self._is_busy = is_busy or (lambda: False)
        self._run_auto_activity = run_auto_activity
        self._request_stop = request_stop or (lambda: None)
        self._data_dir = Path(data_dir)

    def log(self, text: str, level: int = logging.INFO) -> None:
        """写入主窗口统一行动卷宗日志。"""
        self._log(text, level)

    def get_launcher_path(self) -> str:
        """获取用户已绑定的官方启动器路径。"""
        return str(self._get_launcher_path() or "")

    def is_busy(self) -> bool:
        """检查日常或其他自动玩法是否正在占用游戏实机操控。"""
        return bool(self._is_busy())

    def run_auto_activity(
        self,
        activity_id: str,
        name: str,
        fn: Callable[[BotContext], str],
        *,
        on_done: Callable[[bool, str], None] | None = None,
    ) -> bool:
        """复用主窗口实机调度器（提权检查、唤醒、WGC、F8 急停、异常快照）。"""
        if self._run_auto_activity is None:
            self.log(f"当前宿主不支持自动执行玩法：{name}", logging.WARNING)
            return False
        return bool(self._run_auto_activity(activity_id, name, fn, on_done=on_done))

    def request_stop(self) -> None:
        """请求停止当前正在运行的实机任务。"""
        self._request_stop()

    def prefs_path(self, activity_id: str) -> Path:
        """返回指定玩法专属配置文件路径，实现物理隔离。"""
        return self._data_dir / "activities" / f"{activity_id}.json"
