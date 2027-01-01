"""《白银之城》官方启动器自动探测、游戏拉起与进大世界闭环。

安全边界：
- 仅通过 Windows 注册表/文件存在性定位启动器并启动标准进程；
- 仅识别「开始游戏」与标题页进入提示；若遇到账号登录/密码/扫码/验证码界面立即停下，绝不代填或绕过。
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from svhp.capture import BlackFrameError, CaptureError, open_window_source
from svhp.config import LAUNCHER_DISPLAY_KEYWORDS, LAUNCHER_EXE_CANDIDATES, LAUNCHER_PROCESS_NAMES
from svhp.engine import BotContext, StopRequested, TaskTimeoutError
from svhp.input import Win32Input, get_cursor_pos, is_stop_hotkey_pressed, set_cursor_pos
from svhp.tasks.nav import (
    POPUP_RISK_WORDS,
    POPUP_TAP_CONTINUE_WORDS,
    SAFE_POPUP_BLANK_NORM,
    detect_page,
    inspect_monthly_card_popup,
)
from svhp.vision import OcrEngine, find_text, get_default_ocr_engine
from svhp.window import (
    WindowInfo,
    bring_to_foreground,
    enable_dpi_awareness,
    find_game_windows,
    find_windows_by_exe,
    restore_window,
    window_info,
)

log = logging.getLogger("svhp")

# 识别关键词（避开左下角 UID 与左上角 OSD）
ROI_LAUNCHER_START = (0.65, 0.65, 0.99, 0.98)
ROI_TITLE_BOTTOM = (0.15, 0.50, 0.85, 0.95)
ROI_SAFE_CENTER = (0.08, 0.08, 0.92, 0.90)
ROI_SUBPAGE_TITLE = (0.02, 0.03, 0.35, 0.14)  # 子界面左上角页头（避开 OSD 与 UID）

LAUNCHER_START_WORDS = ("开始游戏", "进入游戏", "启动游戏")
LAUNCHER_WAIT_WORDS = ("更新中", "下载中", "校验中", "解压中", "安装中", "正在更新", "正在下载")
TITLE_ENTER_WORDS = (
    "点击进入",
    "点击开始",
    "进入游戏",
    "开始游戏",
    "CLICK TO START",
    "CLICKTOSTART",
    "CLICKTO",
    "TOSTART",
    "CLICKSTART",
    "TAPTOSTART",
    "点击任意",
    "点击屏幕",
    "点击继续",
)
TITLE_BRAND_WORDS = ("白银之城", "SILVERPALACE", "SILVER PALACE")
TITLE_START_FALLBACK_NORM = (0.500, 0.706)  # 实测 CLICK TO START 中心 (960, 762)
LOGIN_BLOCK_WORDS = ("验证码", "请输入密码", "输入密码", "手机号登录", "扫码登录", "登录账号", "人机验证")
# 防呆回退：用户启动脚本时若已停在游戏内子界面，安全按 ESC 返回大世界/菜单页
SUBPAGE_BACK_WORDS = (
    "城市地产",
    "计划阶段",
    "当前可领取",
    "协助总览",
    "协助报告",
    "流动沙龙",
    "待办事项",
    "城中漫游",
    "日常筹备",
    "希尔伯特旅馆",
    "假想实验",
    "作战范式",
    "侦探行令",
    "城中大事",
    "商城",
    "当期特选",
    "启幕珍赏",
    "礼包中心",
    "思绪兑换",
    "哲石炼取",
    "银河商港",
    "破幕",
    "同谋",
    "能力映现",
    "线索板",
    "邮件",
    "背包",
    "角色列表",
    "角色",
    "搭档",
    "委托",
    "地图",
    "快速移动",
    "设置",
    "公告",
)
DANGEROUS_PROMPT_WORDS = ("退出游戏", "是否退出", "确认退出", "放弃奖励", "确认购买", "是否购买", "立即充值")
LOADING_WAIT_WORDS = (
    "加载中",
    "正在加载",
    "更新中",
    "下载中",
    "校验中",
    "解压中",
    "LOADING",
    "检查资源",
    "资源完整性",
    "正在检查",
    "正在初始化",
    "初始化",
    "编译着色器",
    "着色器",
    "连接服务器",
    "正在进入",
    "健康游戏忠告",
    "抵制不良游戏",
    "适度游戏益脑",
)
_LOADING_PERCENT_RE = re.compile(r"\d{1,3}(?:\.\d{1,2})?\s*%")
_UPDATE_SPEED_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:KB|MB|GB)/s", re.IGNORECASE)
_POST_CLICK_LOADING_GRACE_S = 35.0
IN_GAME_UPDATE_WORDS = (
    "资源下载",
    "下载并解压",
    "检查资源",
    "资源完整性",
    "解压中",
    "下载中",
    "更新中",
    "校验中",
    "正在更新",
    "正在下载",
    "正在校验",
    "正在解压",
    "资源更新",
    "下载资源",
    "编译着色器",
    "着色器",
)


def _is_loading_screen(lines) -> bool:
    """判断当前是否处于资源校验 / 进度条百分比 / 健康忠告 / 加载过场页。"""
    if find_text(lines, LOADING_WAIT_WORDS, min_confidence=0.55) is not None:
        return True
    for box in lines:
        if box.confidence >= 0.55 and _LOADING_PERCENT_RE.search(box.text):
            return True
    return False


def _is_in_game_update_screen(lines) -> bool:
    """判断当前是否处于游戏内大体积资源校验 / 下载 / 解压更新画面（用于自动延长进游等待上限）。"""
    if find_text(lines, IN_GAME_UPDATE_WORDS, min_confidence=0.50) is not None:
        return True
    has_pct = False
    has_speed = False
    for box in lines:
        if box.confidence < 0.50:
            continue
        txt = box.text
        if not has_pct and _LOADING_PERCENT_RE.search(txt):
            has_pct = True
        if not has_speed and _UPDATE_SPEED_RE.search(txt):
            has_speed = True
        if has_pct and has_speed:
            return True
    return False


def _check_exe_in_dir(directory: Path) -> Path | None:
    if not directory.is_dir():
        return None
    for name in LAUNCHER_EXE_CANDIDATES:
        cand = directory / name
        if cand.is_file():
            return cand
    return None


def launcher_from_exe_path(exe_path: str | Path) -> Path | None:
    """给定启动器或游戏客户端任意 exe/目录，向上追溯定位官方 Launcher.exe。"""
    raw = str(exe_path or "").strip().strip('"')
    if not raw:
        return None
    p = Path(raw)
    if p.is_file() and p.name.lower() in {n.lower() for n in LAUNCHER_EXE_CANDIDATES}:
        return p
    cur = p if p.is_dir() else p.parent
    for _ in range(6):
        found = _check_exe_in_dir(cur)
        if found is not None:
            return found
        if cur.parent == cur:
            break
        cur = cur.parent
    return p if p.is_file() else None


def _clean_registry_path(raw: str) -> Path | None:
    text = str(raw or "").strip().strip('"')
    if not text:
        return None
    # DisplayIcon 常带 ",0" 后缀
    if "," in text and not Path(text).exists():
        text = text.split(",", 1)[0].strip().strip('"')
    p = Path(text)
    if p.is_file():
        return launcher_from_exe_path(p) or p
    if p.is_dir():
        return _check_exe_in_dir(p)
    return None


def _detect_from_running_windows() -> Path | None:
    """若官方启动器或游戏本体正在运行，直接从进程路径反推 Launcher.exe。"""
    for info in (*find_windows_by_exe(LAUNCHER_PROCESS_NAMES, min_width=200), *find_game_windows(include_minimized=True)):
        if not info.exe_path:
            continue
        found = launcher_from_exe_path(info.exe_path)
        if found is not None and found.name.lower() in {n.lower() for n in LAUNCHER_EXE_CANDIDATES}:
            return found
    return None


def detect_launcher_path() -> Path | None:
    """自动探查官方启动器 Launcher.exe（运行中进程 -> Windows 注册表 -> 常见磁盘目录）。"""
    running = _detect_from_running_windows()
    if running is not None:
        return running

    if os.name == "nt":
        try:
            import winreg

            roots = (
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            )
            for root, subkey in roots:
                try:
                    with winreg.OpenKey(root, subkey) as key:
                        count = winreg.QueryInfoKey(key)[0]
                        for i in range(count):
                            try:
                                name = winreg.EnumKey(key, i)
                                with winreg.OpenKey(key, name) as item:
                                    disp = ""
                                    loc = ""
                                    icon = ""
                                    for field in ("DisplayName", "InstallLocation", "DisplayIcon"):
                                        try:
                                            val = str(winreg.QueryValueEx(item, field)[0])
                                        except OSError:
                                            val = ""
                                        if field == "DisplayName":
                                            disp = val
                                        elif field == "InstallLocation":
                                            loc = val
                                        else:
                                            icon = val
                                    probe = f"{disp} {loc}".lower()
                                    if not any(k in probe for k in LAUNCHER_DISPLAY_KEYWORDS):
                                        continue
                                    for raw in (loc, icon):
                                        found = _clean_registry_path(raw)
                                        if found is not None:
                                            return found
                            except OSError:
                                continue
                except OSError:
                    continue
        except Exception:
            pass

        for drive in ("C", "D", "E", "F", "G", "H"):
            for folder in (
                "SilverPalaceLauncherCN",
                "SilverPalaceLauncher",
                "Games\\SilverPalaceLauncherCN",
                "Program Files\\SilverPalaceLauncherCN",
                "Program Files (x86)\\SilverPalaceLauncherCN",
            ):
                found = _check_exe_in_dir(Path(f"{drive}:\\{folder}"))
                if found is not None:
                    return found
    return None


def resolve_launcher_path(configured: str | Path | None = None) -> Path | None:
    """优先使用用户配置的启动器路径，未配置或失效时回退自动探测。"""
    if configured:
        found = launcher_from_exe_path(configured)
        if found is not None and found.is_file():
            return found
    return detect_launcher_path()


def find_launcher_window() -> WindowInfo | None:
    wins = find_windows_by_exe(LAUNCHER_PROCESS_NAMES, min_width=400, include_minimized=True)
    return wins[0] if wins else None


def _sleep_cancelable(seconds: float, stop_check: Callable[[], bool]) -> None:
    deadline = time.monotonic() + max(0.0, float(seconds))
    while True:
        if stop_check():
            raise StopRequested("检测到停止请求，已中止启动流程")
        remain = deadline - time.monotonic()
        if remain <= 0:
            return
        time.sleep(min(0.1, remain))


def ensure_game_running(
    launcher_path: str | Path | None = None,
    *,
    ocr: OcrEngine | None = None,
    stop_check: Callable[[], bool] | None = None,
    launch_timeout_s: float = 90.0,
) -> WindowInfo:
    """确保《白银之城》窗口已启动并可见；未启动时自动通过官方启动器拉起游戏。"""
    enable_dpi_awareness()
    stopped = stop_check or is_stop_hotkey_pressed

    # 1) 游戏已在运行：若最小化则自动恢复
    existing = find_game_windows(include_minimized=True)
    if existing:
        w = existing[0]
        if w.is_minimized:
            log.info("检测到游戏窗口已最小化，正在自动恢复...")
            restore_window(w.hwnd)
            _sleep_cancelable(0.5, stopped)
            w = window_info(w.hwnd) or w
        return w

    # 2) 游戏未运行：检查或拉起官方启动器
    lw = find_launcher_window()
    if lw is None:
        exe = resolve_launcher_path(launcher_path)
        if exe is None:
            raise RuntimeError("未自动探测到《白银之城》启动器，请在界面手动选择 Launcher.exe 路径")
        log.info("未检测到运行中的游戏，正在启动官方启动器：%s", exe)
        subprocess.Popen([str(exe)], cwd=str(exe.parent))
        wait_deadline = time.monotonic() + 30.0
        while time.monotonic() < wait_deadline:
            _sleep_cancelable(0.8, stopped)
            lw = find_launcher_window()
            if lw is not None:
                break
        if lw is None:
            raise TaskTimeoutError("等待官方启动器窗口出现超时（30s）")
        # 等待启动器初始化与可能的首屏窗口句柄切换稳定
        _sleep_cancelable(2.8, stopped)
        lw = find_launcher_window() or lw

    if lw.is_minimized:
        restore_window(lw.hwnd)
        _sleep_cancelable(0.4, stopped)
        lw = window_info(lw.hwnd) or lw

    # 3) 识别并点击启动器「开始游戏」（若正在更新则等待）
    engine = ocr or get_default_ocr_engine()
    click_deadline = time.monotonic() + max(30.0, float(launch_timeout_s))
    clicked_start = False
    while time.monotonic() < click_deadline:
        if stopped():
            raise StopRequested("检测到停止请求，已中止启动流程")
        # 也许用户或启动器已经拉起游戏
        wins = find_game_windows(include_minimized=False)
        if wins:
            _sleep_cancelable(3.0, stopped)
            stable = find_game_windows(include_minimized=False)
            if stable:
                log.info("已检测到《白银之城》游戏窗口 (%dx%d)", stable[0].client_width, stable[0].client_height)
                return stable[0]

        lw_now = find_launcher_window()
        if lw_now is None:
            if clicked_start:
                _sleep_cancelable(1.0, stopped)
                continue
            raise RuntimeError("官方启动器窗口已关闭，未能拉起游戏")

        if not clicked_start:
            try:
                src = open_window_source(lw_now.hwnd, prefer="wgc")
                try:
                    if src.kind == "mss":
                        bring_to_foreground(lw_now.hwnd, wait_s=1.0)
                    frame = src.grab()
                finally:
                    src.close()
            except CaptureError:
                _sleep_cancelable(1.0, stopped)
                continue

            btn_lines = engine.read(frame.image, roi=ROI_LAUNCHER_START)
            hit_start = find_text(btn_lines, LAUNCHER_START_WORDS, min_confidence=0.70)
            if hit_start is not None:
                sx, sy = frame.transform.ref_to_screen(hit_start.center[0], hit_start.center[1])
                old_pos = get_cursor_pos()
                log.info("启动器已就绪，点击「%s」启动游戏...", hit_start.label)
                if not bring_to_foreground(lw_now.hwnd, wait_s=1.5):
                    raise RuntimeError("无法切至启动器窗口点击「开始游戏」（请确认已以管理员权限运行 SVHP）")
                Win32Input(hwnd=lw_now.hwnd, auto_foreground=True).click(sx, sy)
                set_cursor_pos(*old_pos)
                clicked_start = True
                _sleep_cancelable(2.0, stopped)
                continue

            hit_wait = find_text(btn_lines, LAUNCHER_WAIT_WORDS, min_confidence=0.65)
            if hit_wait is not None:
                log.info("启动器显示「%s」，等待更新完成后自动启动...", hit_wait.label)
                _sleep_cancelable(3.0, stopped)
                continue

            center_lines = engine.read(frame.image, roi=ROI_SAFE_CENTER)
            hit_login = find_text(center_lines, LOGIN_BLOCK_WORDS, min_confidence=0.70)
            if hit_login is not None:
                raise RuntimeError(f"启动器需要手动登录或验证（命中：{hit_login.label}），已安全停止")

        _sleep_cancelable(1.2, stopped)

    raise TaskTimeoutError(f"等待《白银之城》游戏窗口启动超时（{launch_timeout_s:.0f}s）")


def enter_game_world(
    ctx: BotContext,
    *,
    timeout_s: float = 120.0,
    max_update_wait_s: float = 1800.0,
    max_esc_attempts: int = 5,
    max_unknown_esc: int = 2,
) -> str:
    """从冷启动/标题页自动进入大世界主界面；若遇游戏内资源校验/下载更新会自动延长等待上限（默认最长 30 分钟）。"""
    base_timeout = max(5.0, float(timeout_s))
    start_ts = ctx._clock()
    deadline = start_ts + base_timeout
    hard_deadline = start_ts + max(base_timeout, float(max_update_wait_s))
    last_click_at = -1e9
    last_diag_at = -1e9
    last_esc_at = -1e9
    last_popup_click_at = -1e9
    esc_attempts = 0
    monthly_claim_attempts = 0
    popup_close_attempts = 0
    unknown_streak = 0
    unknown_esc_attempts = 0
    black_logged = False
    update_extended_logged = False

    while True:
        ctx.check_stop()
        if ctx._clock() >= deadline:
            waited = int(round(ctx._clock() - start_ts))
            raise TaskTimeoutError(f"等待进入大世界主界面超时（已等待 {waited}s）")

        try:
            frame = ctx.grab()
        except BlackFrameError:
            unknown_streak = 0
            if not black_logged:
                log.info("游戏加载过场黑屏中，等待画面出现...")
                black_logged = True
            ctx.sleep(1.5)
            continue
        black_logged = False

        pg = detect_page(frame.image, ctx.ocr)
        if pg.page in ("hud", "menu"):
            log.info("已进入游戏可操作界面（%s）", pg.reason)
            return pg.page

        # 先检查下部标题进入提示（放宽至 0.50 以兼容呼吸发光特效）
        bottom_lines = ctx.read_ocr(frame, roi=ROI_TITLE_BOTTOM)
        hit_enter = find_text(bottom_lines, TITLE_ENTER_WORDS, min_confidence=0.50)

        # 同时在安全中屏检查是否弹出账号密码/扫码/验证码界面（严禁代填）
        center_lines = ctx.read_ocr(frame, roi=ROI_SAFE_CENTER)
        hit_login = find_text(center_lines, LOGIN_BLOCK_WORDS, min_confidence=0.70)
        if hit_login is not None:
            raise RuntimeError(f"检测到登录或验证码界面（{hit_login.label}），请先手动登录后再启动日常")

        if hit_enter is None:
            hit_enter = find_text(center_lines, TITLE_ENTER_WORDS, min_confidence=0.55)

        now = ctx._clock()
        if hit_enter is not None and (now - last_click_at) >= 4.0:
            unknown_streak = 0
            log.info("识别到标题页「%s」，点击进入大世界...", hit_enter.label)
            ctx.click_match(hit_enter, frame, cooldown_s=0.5)
            last_click_at = ctx._clock()
            ctx.sleep(2.0)
            continue

        # 兜底：若已识别到《白银之城》标题品牌字但底部特效字闪烁未抓全，点击实测 CLICK TO START 位置
        hit_brand = find_text(center_lines, TITLE_BRAND_WORDS, min_confidence=0.60)
        if hit_brand is not None and (now - last_click_at) >= 5.0:
            unknown_streak = 0
            log.info("识别到标题页「%s」，点击进入游戏区域...", hit_brand.label)
            ctx.click_norm(*TITLE_START_FALLBACK_NORM, cooldown_s=0.5)
            last_click_at = ctx._clock()
            ctx.sleep(2.0)
            continue

        # 防呆回退：检测到确认退出/放弃奖励/付费等敏感提示时绝不盲按 ESC
        hit_danger = find_text(center_lines, DANGEROUS_PROMPT_WORDS, min_confidence=0.75)
        if hit_danger is not None:
            raise RuntimeError(f"检测到敏感确认弹窗（{hit_danger.label}），已安全停下，请手动处理后再启动")

        # 每日首次上线必经月卡领取流程（第 1 屏「剩余天数 + 点击领取」-> 第 2 屏「点击空白区域关闭」-> 大世界）
        all_center_lines = (*bottom_lines, *center_lines)
        monthly_stage, monthly_hit = inspect_monthly_card_popup(all_center_lines)
        if monthly_stage == "claim" and monthly_hit is not None and (now - last_popup_click_at) >= 1.2:
            if monthly_claim_attempts < 4:
                unknown_streak = 0
                monthly_claim_attempts += 1
                log.info(
                    "识别到每日月卡待领取界面（命中「%s」），自动点击领取 (%d/4)...",
                    monthly_hit.label,
                    monthly_claim_attempts,
                )
                ctx.click_match(monthly_hit, frame, cooldown_s=0.6)
                last_popup_click_at = ctx._clock()
                ctx.sleep(0.8)
                continue
        elif monthly_stage == "close" and monthly_hit is not None and (now - last_popup_click_at) >= 1.0:
            if popup_close_attempts < 4:
                unknown_streak = 0
                popup_close_attempts += 1
                log.info(
                    "识别到每日月卡奖励展示界面（命中「%s」），点击安全空白区关闭 (%d/4)...",
                    monthly_hit.label,
                    popup_close_attempts,
                )
                ctx.click_norm(*SAFE_POPUP_BLANK_NORM, cooldown_s=0.5)
                last_popup_click_at = ctx._clock()
                ctx.sleep(0.8)
                continue
        elif monthly_stage == "none":
            # 兜底处理非付费「点击空白区域关闭 / 点击空白处继续」安全过场弹层（严禁命中付费风险词）
            has_risk = find_text(all_center_lines, POPUP_RISK_WORDS, min_confidence=0.65) is not None
            tap_close = None if has_risk else find_text(all_center_lines, POPUP_TAP_CONTINUE_WORDS, min_confidence=0.70)
            if tap_close is not None and (now - last_popup_click_at) >= 1.2 and popup_close_attempts < 4:
                unknown_streak = 0
                popup_close_attempts += 1
                log.info(
                    "识别到非付费关闭提示（命中「%s」），点击安全空白区继续 (%d/4)...",
                    tap_close.label,
                    popup_close_attempts,
                )
                ctx.click_norm(*SAFE_POPUP_BLANK_NORM, cooldown_s=0.5)
                last_popup_click_at = ctx._clock()
                ctx.sleep(0.8)
                continue

        # 防呆回退：用户启动脚本时已处于游戏内某子界面（读取左上页头 + 安全中屏），自动按 ESC 返回主界面
        title_lines = ctx.read_ocr(frame, roi=ROI_SUBPAGE_TITLE)
        hit_subpage = find_text((*title_lines, *center_lines), SUBPAGE_BACK_WORDS, min_confidence=0.70)
        if hit_subpage is None and title_lines:
            # 未知新活动/子页兜底：若左上角存在清晰短中文标题（非纯数字/英文），同样安全 ESC 返回
            for box in title_lines:
                txt = box.text.strip()
                if box.confidence >= 0.85 and 2 <= len(txt) <= 8 and any("\u4e00" <= ch <= "\u9fff" for ch in txt):
                    if (
                        not any(w in txt for w in LOGIN_BLOCK_WORDS)
                        and not any(w in txt for w in TITLE_BRAND_WORDS)
                        and not any(w in txt for w in ("加载", "更新", "下载", "校验", "登录", "验证", "点击"))
                    ):
                        hit_subpage = find_text([box], [txt], min_confidence=0.85)
                        break

        if hit_subpage is not None and (now - last_esc_at) >= 1.5:
            unknown_streak = 0
            if esc_attempts >= max_esc_attempts:
                raise RuntimeError(
                    f"检测到当前仍停留在子界面（{hit_subpage.label}），连续按 ESC {max_esc_attempts} 次未回到主界面，请手动返回后重试"
                )
            esc_attempts += 1
            log.info(
                "检测到当前已在游戏子界面（%s），自动按 ESC 返回主界面 (%d/%d)...",
                hit_subpage.label,
                esc_attempts,
                max_esc_attempts,
            )
            ctx.press("ESC", cooldown_s=0.6)
            last_esc_at = ctx._clock()
            ctx.sleep(0.8)
            continue

        # 第 3 层温和兜底：无页头且非黑屏/标题/登录/加载/敏感弹窗的陌生画面，连续 3 轮后温和试按 ESC（不盲点坐标）
        if hit_enter is None and hit_brand is None and hit_subpage is None:
            all_lines = (*bottom_lines, *center_lines)
            in_post_click_grace = (now - last_click_at) < _POST_CLICK_LOADING_GRACE_S
            is_updating = _is_in_game_update_screen(all_lines)
            if is_updating:
                new_deadline = min(hard_deadline, max(deadline, now + base_timeout))
                if new_deadline > deadline:
                    deadline = new_deadline
                if not update_extended_logged:
                    max_mins = max(1, int(round((hard_deadline - start_ts) / 60.0)))
                    log.info(
                        "检测到游戏内正在校验或下载更新资源，已自动延长等待上限（最长 %d 分钟），更新完成后将继续进入游戏...",
                        max_mins,
                    )
                    update_extended_logged = True
            is_loading = is_updating or _is_loading_screen(all_lines) or in_post_click_grace
            if is_loading:
                unknown_streak = 0
                unknown_esc_attempts = 0
            else:
                unknown_streak += 1
                if unknown_streak >= 3 and (now - last_esc_at) >= 1.5:
                    if unknown_esc_attempts >= max_unknown_esc:
                        raise RuntimeError(
                            f"当前停留在无法识别的界面，已温和尝试按 ESC {max_unknown_esc} 次仍未回到主界面，请手动返回大世界后重试"
                        )
                    unknown_esc_attempts += 1
                    unknown_streak = 0
                    log.info(
                        "未识别当前画面且非标题/加载页，温和尝试按 ESC 退出 (%d/%d)...",
                        unknown_esc_attempts,
                        max_unknown_esc,
                    )
                    ctx.press("ESC", cooldown_s=0.6)
                    last_esc_at = ctx._clock()
                    ctx.sleep(0.8)
                    continue

        if (now - last_diag_at) >= 10.0:
            sample = [b.text for b in (*bottom_lines, *center_lines) if b.confidence >= 0.45][:8]
            log.info("等待标题页/大世界加载中（当前画面文字：%s）...", " / ".join(sample) if sample else "无文字")
            last_diag_at = now

        ctx.sleep(1.5)
