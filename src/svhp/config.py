"""全局配置常量。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 统一识别参考画布（纯客户区，16:9）
REF_WIDTH = 1920
REF_HEIGHT = 1080
ASPECT_TOLERANCE_REL = 0.02

# 游戏窗口识别特征（避免误命中包含中文“白银之城”的编辑器或浏览器）
GAME_TITLE_KEYWORDS = ("silverpalace", "silver palace")
GAME_PROCESS_NAMES = (
    "silverpalaceclient-win64-shipping.exe",
    "silverpalaceclient.exe",
)

# 官方启动器识别特征（《白银之城》客户端需经官方启动器拉起）
LAUNCHER_PROCESS_NAMES = ("silverpalacelaunchercn.exe", "launcher.exe")
LAUNCHER_EXE_CANDIDATES = ("Launcher.exe", "SilverPalaceLauncherCN.exe")
LAUNCHER_DISPLAY_KEYWORDS = ("白银之城", "silver palace", "silverpalace")

# 常用按键与默认节拍
STOP_HOTKEY_VK = 0x77  # VK_F8（全局急停，永久保留）
BIGMAP_HOTKEY_VK = 0x78  # VK_F9（交互式原生大地图弹窗，纯只读）
RADAR_MARK_HOTKEY_VK = 0x79  # VK_F10（雷达勾选最近点位 / Ctrl+F10 撤销）
RADAR_CLICKTHROUGH_HOTKEY_VK = 0x7A  # VK_F11（雷达穿透 ↔ 可交互）
RADAR_STATE_HOTKEY_VK = 0x7B  # VK_F12（雷达三态循环）
RADAR_PREVIEW_DIST_PX = 70.0  # 靠近宝箱/追踪目标 <= 70px 自动弹出点位截图预览
RADAR_FPS_TIERS: dict[str, tuple[str, float]] = {
    "ultra_power": ("超省电 (8 FPS)", 0.125),
    "power": ("省电 (10 FPS)", 0.10),
    "balanced": ("均衡 (16 FPS)", 0.0625),
    "smooth": ("流畅 (20 FPS)", 0.05),
}
DEFAULT_RADAR_FPS_TIER = "balanced"
DEFAULT_POLL_INTERVAL_S = 0.25
DEFAULT_WAIT_TIMEOUT_S = 10.0
DEFAULT_CLICK_COOLDOWN_S = 0.4

# 高性能识别模式（默认关闭，可通过 GUI 设置或环境变量 SVHP_PERF_MODE=high 启用）
_HIGH_PERF_MODE: bool = os.environ.get("SVHP_PERF_MODE", "").strip().lower() in (
    "1",
    "true",
    "high",
    "on",
    "yes",
)


def is_high_performance_mode() -> bool:
    """返回当前是否启用高性能识别模式（多线程并行 OCR / 60fps 捕获 / 极速界面操作）。"""
    return bool(_HIGH_PERF_MODE)


def set_performance_mode(high: bool) -> bool:
    """动态切换高性能识别模式，并同步调整 OpenCV 内部线程池规模。"""
    global _HIGH_PERF_MODE
    _HIGH_PERF_MODE = bool(high)
    try:
        import cv2

        if _HIGH_PERF_MODE:
            cores = os.cpu_count() or 8
            cv2.setNumThreads(min(8, max(4, cores // 4)))
        else:
            cv2.setNumThreads(2)
    except Exception:
        pass
    return _HIGH_PERF_MODE


def _resolve_app_root() -> Path:
    """返回应用运行根目录（源码运行取仓库根，PyInstaller 打包后取 exe 所在目录）。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


# 官方开源仓库与发行页（仅用于只读检查更新与用户主动跳转）
GITHUB_REPO = "redcoolcol-prog/SilverRoutine"
GITHUB_REPO_URL = f"https://github.com/{GITHUB_REPO}"
GITHUB_RELEASES_URL = f"{GITHUB_REPO_URL}/releases"
ERROR_CODES_DOC_URL = f"{GITHUB_REPO_URL}/blob/main/docs/ERROR_CODES.md"
# 国内直连 GitHub 失败时的 0 元只读静态清单兜底源（仅包含版本号、官方 Release 链接与可选镜像模板，不上传任何隐私）
UPDATE_CHANNEL_BRANCH = "release-channel"
UPDATE_CHANNEL_CDN_TEMPLATE = f"https://cdn.jsdelivr.net/gh/{GITHUB_REPO}@{UPDATE_CHANNEL_BRANCH}/{{filename}}"
UPDATE_MIRROR_VERSION_URLS: tuple[str, ...] = (
    f"https://cdn.jsdelivr.net/gh/{GITHUB_REPO}@{UPDATE_CHANNEL_BRANCH}/version.json",
    f"https://cdn.jsdelivr.net/gh/{GITHUB_REPO}@main/site/version.json",
)
# 更新清单 Ed25519 离线验签公钥（64 位十六进制；对应私钥已安全托管在 GitHub Actions Secrets: SVHP_UPDATE_SIGNING_KEY）。
# 客户端会强制校验 update-manifest.json.sig，确保任何第三方镜像或 CDN 节点都无法篡改更新包。
UPDATE_MANIFEST_PUBLIC_KEY_HEX: str = "610f7061ba7d07e4b65c204da1744b5c1b42c495a8404b5d70cf9382c22e2f86"

# 外部离线地图包开源仓库（仅引导用户自行下载，项目本身不内置第三方地图资源）
OFFLINE_MAP_GITHUB_URL = "https://github.com/Mercynuonuo/gucia-library-map"

# 运行目录、用户数据、诊断快照与模板目录（仓库不提交 data/、.tmp/ 与游戏原始截图）
APP_ROOT = _resolve_app_root()
REPO_ROOT = APP_ROOT
DATA_DIR = APP_ROOT / "data"
LOGS_DIR = DATA_DIR / "logs"
LATEST_LOG_PATH = LOGS_DIR / "latest.log"
LAUNCHER_PREFS_PATH = DATA_DIR / "launcher_prefs.json"
PIPELINES_PATH = DATA_DIR / "pipelines.json"
NOTIFIER_CONFIG_PATH = DATA_DIR / "notifier.json"
SCHEDULES_PATH = DATA_DIR / "schedules.json"
DAILY_PROGRESS_PATH = DATA_DIR / "daily_progress.json"
WEEKLY_PROGRESS_PATH = DATA_DIR / "weekly_progress.json"
DAILY_LEDGER_PATH = DATA_DIR / "daily_ledger.jsonl"
RADAR_PROGRESS_PATH = DATA_DIR / "radar_progress.json"
STAMINA_TARGETS_OVERRIDE_PATH = DATA_DIR / "stamina_targets.json"
RADAR_ORB_CACHE_PATH = APP_ROOT / ".tmp" / "radar_orb_cache.npz"
DIAGNOSTICS_DIR = APP_ROOT / ".tmp" / "diagnostics"
SAMPLES_DIR = APP_ROOT / ".tmp" / "samples"
TEMPLATES_DIR = APP_ROOT / "assets" / "templates"
