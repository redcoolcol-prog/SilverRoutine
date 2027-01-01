from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from svhp.capture import BlackFrameError, CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext
from svhp.input import DryRunInput
from svhp.launcher import ROI_SAFE_CENTER, ROI_TITLE_BOTTOM, enter_game_world, launcher_from_exe_path, resolve_launcher_path
from svhp.tasks.nav import ROI_HUD_KEYS
from svhp.vision import OcrBox


class _FakeSource:
    def __init__(self, black_frames: int = 0) -> None:
        self._img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.black_frames = black_frames

    def grab(self) -> CapturedFrame:
        if self.black_frames > 0:
            self.black_frames -= 1
            raise BlackFrameError("过场黑屏")
        return CapturedFrame(
            image=self._img,
            client_image=self._img,
            transform=CanvasTransform((0, 0), (1920, 1080)),
            source="fake",
        )


class _TitleToHudOcr:
    def __init__(self, initial: str = "title") -> None:
        self.state = initial

    def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
        if self.state == "hud" and roi == ROI_HUD_KEYS:
            return [
                OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
            ]
        if self.state == "title" and roi == ROI_TITLE_BOTTOM:
            return [OcrBox("点击进入", 0.96, ((860, 800), (1060, 800), (1060, 840), (860, 840)))]
        if self.state == "login" and roi == ROI_SAFE_CENTER:
            return [OcrBox("扫码登录", 0.98, ((840, 500), (1080, 500), (1080, 550), (840, 550)))]
        return []


def _fast_clock():
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))

    return _sleep, (lambda: now[0])


def test_resolve_launcher_path_from_dir_and_file(tmp_path: Path):
    exe = tmp_path / "Launcher.exe"
    exe.write_bytes(b"")
    client = tmp_path / "Silver Palace" / "SilverPalaceClient.exe"
    client.parent.mkdir(parents=True)
    client.write_bytes(b"")
    assert resolve_launcher_path(tmp_path) == exe
    assert resolve_launcher_path(exe) == exe
    assert launcher_from_exe_path(client) == exe


def test_enter_game_world_handles_black_frames_and_title_click():
    ocr = _TitleToHudOcr("title")

    class _ClickToHud(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            ocr.state = "hud"

    inp = _ClickToHud()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_FakeSource(black_frames=2), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert enter_game_world(ctx, timeout_s=30.0) == "hud"
    assert len(inp.actions) == 1
    assert (inp.actions[0]["x"], inp.actions[0]["y"]) == (960, 820)


def test_enter_game_world_blocks_on_login_screen_without_clicking():
    ocr = _TitleToHudOcr("login")
    inp = DryRunInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_FakeSource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    with pytest.raises(RuntimeError, match="登录或验证码"):
        enter_game_world(ctx, timeout_s=20.0)
    assert inp.actions == []


def test_enter_game_world_brand_fallback_when_start_text_flickers():
    class _BrandOnlyOcr:
        def __init__(self) -> None:
            self.state = "brand"

        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if self.state == "hud" and roi == ROI_HUD_KEYS:
                return [
                    OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                    OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
                ]
            if self.state == "brand" and roi == ROI_SAFE_CENTER:
                return [OcrBox("白银之城", 0.92, ((760, 260), (1160, 260), (1160, 320), (760, 320)))]
            return []

    ocr = _BrandOnlyOcr()

    class _ClickToHud(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            ocr.state = "hud"

    inp = _ClickToHud()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_FakeSource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert enter_game_world(ctx, timeout_s=30.0) == "hud"
    assert len(inp.actions) == 1
    assert (inp.actions[0]["x"], inp.actions[0]["y"]) == (960, 762)


def test_enter_game_world_backs_out_from_subpage_via_esc():
    """启动时若已停在游戏内子界面（如城市地产），应自动按 ESC 退回主界面而非傻等标题页。"""

    class _EstateOcr:
        def __init__(self) -> None:
            self.state = "estate"

        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if self.state == "hud" and roi == ROI_HUD_KEYS:
                return [
                    OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                    OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
                ]
            if self.state == "estate" and roi == ROI_SAFE_CENTER:
                return [OcrBox("计划阶段", 0.99, ((920, 140), (1000, 140), (1000, 168), (920, 168)))]
            return []

    ocr = _EstateOcr()

    class _EscToHud(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "ESC":
                ocr.state = "hud"

    inp = _EscToHud()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_FakeSource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert enter_game_world(ctx, timeout_s=20.0) == "hud"
    assert [a for a in inp.actions] == [{"kind": "press", "key": "ESC", "hold_s": 0.05}]


def test_enter_game_world_stops_on_sensitive_prompt_without_esc():
    """检测到放弃奖励/退出游戏/付费等敏感确认弹窗时绝不盲按 ESC。"""

    class _DangerOcr:
        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if roi == ROI_SAFE_CENTER:
                return [OcrBox("放弃奖励", 0.98, ((860, 500), (1060, 500), (1060, 550), (860, 550)))]
            return []

    inp = DryRunInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_FakeSource(), ocr=_DangerOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    with pytest.raises(RuntimeError, match="敏感确认弹窗"):
        enter_game_world(ctx, timeout_s=20.0)
    assert inp.actions == []


def test_enter_game_world_backs_out_from_shop_via_top_left_title():
    """停在商城等子界面（页头位于 y<0.08）时，应通过左上页头识别并自动按 ESC 退出。"""
    from svhp.launcher import ROI_SUBPAGE_TITLE

    class _ShopOcr:
        def __init__(self) -> None:
            self.state = "shop"

        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if self.state == "hud" and roi == ROI_HUD_KEYS:
                return [
                    OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                    OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
                ]
            if self.state == "shop" and roi == ROI_SUBPAGE_TITLE:
                return [OcrBox("商城", 1.0, ((100, 35), (160, 35), (160, 62), (100, 62)))]
            return []

    ocr = _ShopOcr()

    class _EscToHud(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "ESC":
                ocr.state = "hud"

    inp = _EscToHud()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_FakeSource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert enter_game_world(ctx, timeout_s=20.0) == "hud"
    assert [a for a in inp.actions] == [{"kind": "press", "key": "ESC", "hold_s": 0.05}]


def test_enter_game_world_unknown_page_gentle_esc_fallback():
    """无页头的陌生画面连续 3 轮后应温和试按 ESC 退回主界面；加载页则绝不误按 ESC。"""

    class _UnknownOcr:
        def __init__(self) -> None:
            self.state = "poster"

        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if self.state == "hud" and roi == ROI_HUD_KEYS:
                return [
                    OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                    OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
                ]
            if self.state == "loading" and roi == ROI_SAFE_CENTER:
                return [OcrBox("正在加载中...", 0.95, ((860, 500), (1060, 500), (1060, 540), (860, 540)))]
            return []

    ocr = _UnknownOcr()

    class _EscToHud(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "ESC":
                ocr.state = "hud"

    inp = _EscToHud()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_FakeSource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert enter_game_world(ctx, timeout_s=20.0) == "hud"
    assert [a for a in inp.actions] == [{"kind": "press", "key": "ESC", "hold_s": 0.05}]

    # 持续处于加载页时，超时也不会误按 ESC
    ocr_load = _UnknownOcr()
    ocr_load.state = "loading"
    inp_load = DryRunInput()
    s_fn2, c_fn2 = _fast_clock()
    ctx_load = BotContext(_FakeSource(), ocr=ocr_load, input_backend=inp_load, dry_run=False, sleep_fn=s_fn2, clock_fn=c_fn2)
    with pytest.raises(TimeoutError):
        enter_game_world(ctx_load, timeout_s=10.0)
    assert inp_load.actions == []


def test_enter_game_world_waits_through_integrity_check_and_tip_loading():
    """实机回归：资源完整性检查(百分比)与点完 CLICKTOSTART 后的城市风物贴士加载页不得误按 ESC 停止。"""

    class _StartupOcr:
        def __init__(self) -> None:
            self.ticks = 0
            self.clicked = False

        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if roi == ROI_HUD_KEYS:
                if self.clicked and self.ticks >= 12:
                    return [
                        OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                        OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
                    ]
                return []
            if not self.clicked:
                if roi == ROI_TITLE_BOTTOM:
                    self.ticks += 1
                    if self.ticks < 6:
                        return [
                            OcrBox("正在检查资源完整性", 0.96, ((760, 880), (1020, 880), (1020, 910), (760, 910))),
                            OcrBox("53.82%", 0.98, ((1040, 880), (1120, 880), (1120, 910), (1040, 910))),
                        ]
                    return [OcrBox("CLICKTOSTART", 1.0, ((860, 740), (1060, 740), (1060, 780), (860, 780)))]
                return []
            # 点击进入后：持续显示城市风物小贴士（无“加载中”字样）
            if roi == ROI_TITLE_BOTTOM:
                self.ticks += 1
                return [OcrBox("宴，福荣区汇聚了各类美食。为生活提供便利。", 0.95, ((400, 860), (1500, 860), (1500, 890), (400, 890)))]
            return []

    ocr = _StartupOcr()

    class _ClickOnly(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            ocr.clicked = True

    inp = _ClickOnly()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_FakeSource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert enter_game_world(ctx, timeout_s=60.0) == "hud"
    # 整个资源校验 + 点击 + 风物贴士加载过程，只点击了 1 次进入，绝不能误按任何 ESC
    assert len(inp.actions) == 1 and inp.actions[0]["kind"] == "click"


def test_enter_game_world_claims_daily_monthly_card_two_step():
    """实机回归：每日首次上线必经月卡界面（点击领取 -> 点击空白区域关闭）必须两步自动通过进入大世界。"""

    class _MonthlyCardOcr:
        def __init__(self) -> None:
            self.stage = "title"

        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if self.stage == "hud" and roi == ROI_HUD_KEYS:
                return [
                    OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                    OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
                ]
            if self.stage == "title" and roi == ROI_TITLE_BOTTOM:
                return [OcrBox("CLICKTOSTART", 1.0, ((860, 740), (1060, 740), (1060, 780), (860, 780)))]
            if self.stage == "monthly_claim" and roi == ROI_SAFE_CENTER:
                return [
                    OcrBox("剩余天数:134", 0.999, ((900, 290), (1070, 290), (1070, 322), (900, 322))),
                    OcrBox("点击领取", 1.0, ((910, 834), (1010, 834), (1010, 864), (910, 864))),
                ]
            if self.stage == "monthly_close" and roi == ROI_SAFE_CENTER:
                return [
                    OcrBox("剩余天数:134", 0.998, ((900, 290), (1070, 290), (1070, 322), (900, 322))),
                    OcrBox("90", 1.0, ((945, 570), (980, 570), (980, 600), (945, 600))),
                    OcrBox("点击空白区域关闭", 0.999, ((860, 834), (1060, 834), (1060, 864), (860, 864))),
                ]
            return []

    ocr = _MonthlyCardOcr()

    class _MonthlyInput(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if ocr.stage == "title":
                ocr.stage = "monthly_claim"
            elif ocr.stage == "monthly_claim":
                ocr.stage = "monthly_close"
            elif ocr.stage == "monthly_close":
                ocr.stage = "hud"

    inp = _MonthlyInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_FakeSource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert enter_game_world(ctx, timeout_s=40.0) == "hud"
    # 依次点击：标题进入 -> 月卡点击领取 -> 点击空白区域关闭，全程零 ESC
    assert [a["kind"] for a in inp.actions] == ["click", "click", "click"]
    assert (inp.actions[1]["x"], inp.actions[1]["y"]) == (960, 849)


def test_enter_game_world_never_clicks_monthly_card_with_payment_risk():
    """含续费/购买风险词的月卡页面绝不得触发点击领取。"""
    from svhp.tasks.nav import inspect_monthly_card_popup

    risk_lines = [
        OcrBox("剩余天数:3", 0.99, ((900, 290), (1070, 290), (1070, 322), (900, 322))),
        OcrBox("点击领取", 0.99, ((910, 834), (1010, 834), (1010, 864), (910, 864))),
        OcrBox("立即续费", 0.98, ((1200, 834), (1320, 834), (1320, 864), (1200, 864))),
    ]
    stage, hit = inspect_monthly_card_popup(risk_lines)
    assert stage == "risk" and hit is not None


def test_enter_game_world_extends_timeout_during_in_game_update():
    """游戏内资源校验/下载解压更新超过基础 120s 时应自动延长等待，更新完成后正常进入大世界。"""
    s_fn, c_fn = _fast_clock()

    class _UpdatingOcr:
        def read(self, image, *, roi=None):
            now = c_fn()
            # 前 130 秒模拟「资源下载并解压中」，130~250 秒模拟「正在编译着色器」
            if now < 130.0:
                if roi == ROI_TITLE_BOTTOM:
                    return [
                        OcrBox("资源下载并解压中...", 0.99, ((860, 880), (1060, 880), (1060, 910), (860, 910))),
                        OcrBox("24.16%", 0.99, ((920, 915), (1000, 915), (1000, 940), (920, 940))),
                    ]
                return []
            if now < 250.0:
                if roi == ROI_TITLE_BOTTOM:
                    return [
                        OcrBox("正在编译着色器,请耐心等待", 0.99, ((820, 880), (1100, 880), (1100, 910), (820, 910))),
                        OcrBox("49.92%", 0.99, ((920, 915), (1000, 915), (1000, 940), (920, 940))),
                    ]
                return []
            # 250 秒后进入大世界 HUD
            if roi == ROI_HUD_KEYS:
                return [
                    OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                    OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
                ]
            return []

    inp = DryRunInput()
    ctx = BotContext(_FakeSource(), ocr=_UpdatingOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    # 若没有更新自动延时，60s 就会抛出 TaskTimeoutError；有延时后可平稳等到 250s 进入大世界
    assert enter_game_world(ctx, timeout_s=60.0, max_update_wait_s=600.0) == "hud"
    assert c_fn() >= 250.0
    assert inp.actions == []


def test_enter_game_world_respects_max_update_wait_hard_cap():
    """即使一直停在更新页，超过 max_update_wait_s 硬上限也必须超时退出，绝不死循环。"""
    from svhp.engine import TaskTimeoutError

    s_fn, c_fn = _fast_clock()

    class _ForeverUpdatingOcr:
        def read(self, image, *, roi=None):
            if roi == ROI_TITLE_BOTTOM:
                return [OcrBox("正在检查资源完整性 32.11%", 0.99, ((860, 880), (1060, 880), (1060, 910), (860, 910)))]
            return []

    ctx = BotContext(_FakeSource(), ocr=_ForeverUpdatingOcr(), input_backend=DryRunInput(), dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    with pytest.raises(TaskTimeoutError):
        enter_game_world(ctx, timeout_s=20.0, max_update_wait_s=90.0)
    assert c_fn() >= 90.0
