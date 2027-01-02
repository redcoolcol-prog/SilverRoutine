from __future__ import annotations

import numpy as np
import pytest

from svhp.capture import BlackFrameError, CapturedFrame, ImageFileSource
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, StopRequested, TaskTimeoutError, get_task, list_tasks
from svhp.input import DryRunInput
from svhp.tasks.battle_pass import (
    ROI_CHRONICLE_CAP,
    ROI_CHRONICLE_CLAIM,
    ROI_CHRONICLE_TABS,
    ROI_PAGE_TITLE,
    ROI_TRACKS,
    ROI_WEEKLY_CAP,
)
from svhp.tasks.daily import run_daily_steps
from svhp.tasks.estate import ROI_CLAIM_PANEL, ROI_DISTRICT, ROI_PHASE
from svhp.tasks.nav import ROI_HUD_KEYS, ROI_MENU_LEFT, ROI_MENU_REP, ROI_MENU_RIGHT, ROI_MENU_UNSTUCK
from svhp.vision import OcrBox


class FakeDailyOcr:
    """根据当前模拟页面返回对应 ROI 的 OCR 文本。"""

    def __init__(self, page: str) -> None:
        self.page = page

    def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
        if self.page == "hud":
            if roi == ROI_HUD_KEYS:
                return [
                    OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                    OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
                ]
        elif self.page in ("menu", "menu_p2"):
            if roi == ROI_MENU_REP:
                return [OcrBox("声望", 1.0, ((940, 265), (980, 265), (980, 290), (940, 290)))]
            if roi == ROI_MENU_UNSTUCK:
                return [OcrBox("脱离卡死", 1.0, ((1520, 658), (1610, 658), (1610, 686), (1520, 686)))]
            if self.page == "menu" and roi == ROI_MENU_LEFT:
                return [
                    OcrBox("城中大事", 1.0, ((400, 470), (476, 470), (476, 492), (400, 492))),
                    OcrBox("待办事项", 1.0, ((520, 470), (596, 470), (596, 492), (520, 492))),
                ]
            if self.page == "menu" and roi == ROI_MENU_RIGHT:
                return [
                    OcrBox("同谋", 1.0, ((1110, 588), (1162, 588), (1162, 612), (1110, 612))),
                    OcrBox("地产", 1.0, ((1330, 588), (1382, 588), (1382, 612), (1330, 612))),
                    OcrBox("侦探行令", 1.0, ((1420, 470), (1512, 470), (1512, 492), (1420, 492))),
                ]
        elif self.page == "estate":
            if roi == ROI_PHASE:
                return [OcrBox("计划阶段", 0.9, ((920, 144), (1000, 144), (1000, 172), (920, 172)))]
            if roi == ROI_DISTRICT:
                return [OcrBox("购买率：100%", 1.0, ((1610, 980), (1726, 980), (1726, 1008), (1610, 1008)))]
            if roi == ROI_CLAIM_PANEL:
                return [
                    OcrBox("当前可领取", 1.0, ((310, 100), (426, 100), (426, 128), (310, 128))),
                    OcrBox("231", 1.0, ((180, 142), (220, 142), (220, 170), (180, 170))),
                ]
        elif self.page == "battle_pass":
            if roi == ROI_WEEKLY_CAP:
                return [OcrBox("本周经验上限:9200/12000", 0.99, ((1050, 250), (1260, 250), (1260, 280), (1050, 280)))]
            if roi == ROI_TRACKS:
                return [OcrBox("真相的行迹", 1.0, ((64, 510), (180, 510), (180, 538), (64, 538)))]
        elif self.page == "chronicle":
            if roi == ROI_PAGE_TITLE:
                return [OcrBox("纪事", 1.0, ((106, 61), (163, 61), (163, 97), (106, 97)))]
            if roi == ROI_CHRONICLE_TABS:
                return [OcrBox("当日纪事", 1.0, ((143, 435), (249, 435), (249, 468), (143, 468)))]
            if roi == ROI_CHRONICLE_CAP:
                return [OcrBox("本周经验上限:9200/12000", 0.99, ((1427, 252), (1652, 252), (1652, 278), (1427, 278)))]
            if roi == ROI_CHRONICLE_CLAIM:
                return [OcrBox("一键收取", 1.0, ((1361, 976), (1455, 976), (1455, 1008), (1361, 1008)))]
        return []


class ReactiveInput(DryRunInput):
    """根据点击/按键驱动模拟页面切换，用于端到端串联单测。"""

    def __init__(self, ocr: FakeDailyOcr) -> None:
        super().__init__()
        self.ocr = ocr

    def press(self, key: str, *, hold_s: float = 0.05) -> None:
        super().press(key, hold_s=hold_s)
        if key.upper() == "ESC":
            self.ocr.page = "menu" if self.ocr.page == "hud" else "hud"

    def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
        super().click(x, y, button=button, hold_s=hold_s)
        if self.ocr.page == "menu_p2" and x < 300:
            self.ocr.page = "menu"
        elif self.ocr.page == "menu" and 1300 <= x <= 1400:
            self.ocr.page = "estate"
        elif self.ocr.page == "menu" and 1400 < x <= 1520:
            self.ocr.page = "battle_pass"
        elif self.ocr.page == "battle_pass" and 840 <= x <= 930 and y <= 110:
            self.ocr.page = "chronicle"
        elif self.ocr.page == "chronicle" and 760 <= x <= 840 and y <= 110:
            self.ocr.page = "battle_pass"


class LiveDummySource:
    def __init__(self) -> None:
        self._img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def grab(self) -> CapturedFrame:
        return CapturedFrame(image=self._img, client_image=self._img, transform=CanvasTransform((0, 0), (1920, 1080)), source="fake")


def _blank() -> np.ndarray:
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def test_daily_registered():
    assert "daily" in {t.id for t in list_tasks()}


def test_daily_dry_run_hud_menu_p2_and_unknown():
    img = _blank()
    dry1 = DryRunInput()
    msg1 = get_task("daily").fn(BotContext(ImageFileSource(img), ocr=FakeDailyOcr("hud"), input_backend=dry1))
    assert "[演练]" in msg1 and "历练清体力" in msg1
    assert [a["key"] for a in dry1.actions] == ["ESC"]

    msg2 = get_task("daily").fn(BotContext(ImageFileSource(img), ocr=FakeDailyOcr("menu"), input_backend=DryRunInput()))
    assert "路由核对通过" in msg2 and "城市地产收益(1356,600)" in msg2

    dry3 = DryRunInput()
    msg3 = get_task("daily").fn(BotContext(ImageFileSource(img), ocr=FakeDailyOcr("menu_p2"), input_backend=dry3))
    assert "第 2 页" in msg3 and len(dry3.actions) == 1

    with pytest.raises(RuntimeError):
        get_task("daily").fn(BotContext(ImageFileSource(img), ocr=FakeDailyOcr("unknown"), input_backend=DryRunInput()))


def _make_fast_time():
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))

    return _sleep, (lambda: now[0])


def test_daily_live_flow_and_stop_hotkey():
    ocr = FakeDailyOcr("hud")
    backend = ReactiveInput(ocr)
    s_fn, c_fn = _make_fast_time()
    ctx = BotContext(LiveDummySource(), ocr=ocr, input_backend=backend, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    summary = run_daily_steps(ctx, step_ids=("estate", "battle_pass"))
    assert "[实机] 日常一条龙完成" in summary
    assert "estate:" in summary and "battle_pass:" in summary
    assert ocr.page == "hud"

    # F8 急停必须立即中止
    ctx_stop = BotContext(
        LiveDummySource(),
        ocr=FakeDailyOcr("hud"),
        input_backend=DryRunInput(),
        dry_run=False,
        stop_check=lambda: True,
    )
    with pytest.raises(StopRequested):
        run_daily_steps(ctx_stop)


def test_black_frame_loading_tolerated_and_times_out_safely():
    class LoadingSource(LiveDummySource):
        def __init__(self, black_before_page: int) -> None:
            super().__init__()
            self.remaining_black = black_before_page

        def grab(self) -> CapturedFrame:
            if self.remaining_black > 0:
                self.remaining_black -= 1
                raise BlackFrameError("捕获画面接近全黑")
            return super().grab()

    ocr = FakeDailyOcr("estate")
    src = LoadingSource(black_before_page=3)
    s_fn, c_fn = _make_fast_time()
    ctx = BotContext(src, ocr=ocr, input_backend=DryRunInput(), dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    _, ok = ctx.wait_for(lambda f: True if ocr.page == "estate" else None, timeout_s=5.0, poll_s=0.1, desc="地产")
    assert ok is True
    assert src.remaining_black == 0

    # 持续全黑超过 timeout_s 必须抛 TaskTimeoutError
    ticks = iter([0.0, 0.5, 1.5, 3.0])
    ctx_timeout = BotContext(
        LoadingSource(black_before_page=99),
        ocr=ocr,
        input_backend=DryRunInput(),
        dry_run=False,
        sleep_fn=lambda _: None,
        clock_fn=lambda: next(ticks, 10.0),
    )
    with pytest.raises(TaskTimeoutError, match="持续黑屏"):
        ctx_timeout.wait_for(lambda f: True, timeout_s=1.0, poll_s=0.1, desc="地产")


def test_open_menu_and_step_entry_retry_when_first_input_swallowed():
    ocr = FakeDailyOcr("hud")

    class FlakyFirstInput(ReactiveInput):
        def __init__(self, target_ocr: FakeDailyOcr) -> None:
            super().__init__(target_ocr)
            self.swallowed_esc = False
            self.swallowed_click = False

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            if key.upper() == "ESC" and not self.swallowed_esc:
                self.swallowed_esc = True
                DryRunInput.press(self, key, hold_s=hold_s)
                return
            super().press(key, hold_s=hold_s)

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            if self.ocr.page == "menu" and not self.swallowed_click:
                self.swallowed_click = True
                DryRunInput.click(self, x, y, button=button, hold_s=hold_s)
                return
            super().click(x, y, button=button, hold_s=hold_s)

    backend = FlakyFirstInput(ocr)
    s_fn, c_fn = _make_fast_time()
    ctx = BotContext(LiveDummySource(), ocr=ocr, input_backend=backend, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    summary = run_daily_steps(ctx, step_ids=("estate",))
    assert "[实机] 日常一条龙完成" in summary
    assert backend.swallowed_esc and backend.swallowed_click
    assert ocr.page == "hud"


def test_estate_long_black_loading_over_5s_continues_waiting():
    ocr = FakeDailyOcr("menu")

    class SlowLoadSource(LiveDummySource):
        def __init__(self) -> None:
            super().__init__()
            self.black_left = 0

        def grab(self) -> CapturedFrame:
            if self.black_left > 0:
                self.black_left -= 1
                raise BlackFrameError("3D 场景加载黑屏")
            return super().grab()

    src = SlowLoadSource()

    class EstateSlowInput(ReactiveInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            was_menu = self.ocr.page == "menu"
            super().click(x, y, button=button, hold_s=hold_s)
            if was_menu and self.ocr.page == "estate":
                # 模拟 16 帧（约 6.4s > 5.0s）持续黑屏过场
                src.black_left = 16

    backend = EstateSlowInput(ocr)
    s_fn, c_fn = _make_fast_time()
    ctx = BotContext(src, ocr=ocr, input_backend=backend, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    summary = run_daily_steps(ctx, step_ids=("estate",))
    assert "[实机] 日常一条龙完成" in summary
    assert "estate:" in summary
    assert src.black_left == 0


def test_daily_records_ledger_entries(tmp_path):
    from svhp.ledger import load_ledger_entries

    ledger_path = tmp_path / "daily_ledger.jsonl"
    ocr = FakeDailyOcr("hud")
    backend = ReactiveInput(ocr)
    s_fn, c_fn = _make_fast_time()
    ctx = BotContext(LiveDummySource(), ocr=ocr, input_backend=backend, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    summary = run_daily_steps(ctx, step_ids=("estate", "battle_pass"), ledger_path=ledger_path)
    assert "[实机] 日常一条龙完成" in summary
    entries = load_ledger_entries(ledger_path)
    assert [e.task_id for e in entries] == ["estate", "battle_pass", "daily"]


def test_dismiss_benign_popup_clears_safe_and_blocks_payment_risk(caplog):
    import logging

    from svhp.tasks.nav import ROI_POPUP_SCAN, back_to_hud, dismiss_benign_popup

    # 1) 进入日常前偶发「点击空白处继续」安全弹层 -> 自动点击空白区清障并跑通日常
    ocr = FakeDailyOcr("popup_tap")

    class _PopupOcr(FakeDailyOcr):
        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if self.page == "popup_tap" and roi == ROI_POPUP_SCAN:
                return [OcrBox("点击空白处继续", 0.98, ((800, 920), (1120, 920), (1120, 960), (800, 960)))]
            if self.page == "popup_risk" and roi == ROI_POPUP_SCAN:
                return [
                    OcrBox("公告", 0.99, ((880, 220), (1040, 220), (1040, 260), (880, 260))),
                    OcrBox("立即充值购买晶体", 0.99, ((820, 560), (1120, 560), (1120, 600), (820, 600))),
                ]
            return super().read(image, roi=roi)

    p_ocr = _PopupOcr("popup_tap")

    class _PopupInput(ReactiveInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if self.ocr.page == "popup_tap":
                self.ocr.page = "hud"

    inp = _PopupInput(p_ocr)
    s_fn, c_fn = _make_fast_time()
    ctx = BotContext(LiveDummySource(), ocr=p_ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    summary = run_daily_steps(ctx, step_ids=("estate",))
    assert "[实机] 日常一条龙完成" in summary
    assert inp.actions[0]["kind"] == "click"

    # 2) back_to_hud() 遇到 ESC 关不掉的「点击空白处继续」弹层 -> 兜底点空白区回到 hud
    p_ocr.page = "popup_tap"

    class _EscIgnoredInput(_PopupInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            DryRunInput.press(self, key, hold_s=hold_s)  # 模拟 ESC 对点击继续弹层无效

    inp2 = _EscIgnoredInput(p_ocr)
    s_fn2, c_fn2 = _make_fast_time()
    ctx2 = BotContext(LiveDummySource(), ocr=p_ocr, input_backend=inp2, dry_run=False, sleep_fn=s_fn2, clock_fn=c_fn2)
    res = back_to_hud(ctx2, max_esc=2)
    assert res.page == "hud"
    assert any(a["kind"] == "click" for a in inp2.actions)

    # 3) 命中付费风险词（即使同时含「公告」字样）-> 硬拦截绝不点击、记录告警并中止
    p_ocr.page = "popup_risk"
    inp3 = DryRunInput()
    s_fn3, c_fn3 = _make_fast_time()
    ctx3 = BotContext(LiveDummySource(), ocr=p_ocr, input_backend=inp3, dry_run=False, sleep_fn=s_fn3, clock_fn=c_fn3)
    with caplog.at_level(logging.WARNING, logger="svhp"):
        assert dismiss_benign_popup(ctx3) is False
    assert inp3.actions == []
    assert any("硬拦截" in rec.message for rec in caplog.records)
    with pytest.raises(RuntimeError):
        run_daily_steps(ctx3, step_ids=("estate",))


def test_daily_retry_failed_step_recovers_transient_error_and_respects_safety_guards():
    from svhp.tasks.daily import is_retryable_step_error

    # 急停与安全红线拦截绝不重试
    assert is_retryable_step_error(StopRequested("F8")) is False
    assert is_retryable_step_error(RuntimeError("检测到登录或验证码界面")) is False
    assert is_retryable_step_error(RuntimeError("检测到补充精力/购买提示，已硬拦截")) is False
    assert is_retryable_step_error(TaskTimeoutError("等待「地图快速移动按钮」超时")) is True

    # 模拟第 1 次进地产页时卡在未知界面触发超时，开启 retry_failed_step=True 后自动 ESC 复位并重试成功
    ocr = FakeDailyOcr("hud")

    class _FlakyOnceInput(ReactiveInput):
        def __init__(self, target_ocr: FakeDailyOcr) -> None:
            super().__init__(target_ocr)
            self.estate_attempts = 0

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            if self.ocr.page == "menu" and 1300 <= x <= 1400:
                self.estate_attempts += 1
                DryRunInput.click(self, x, y, button=button, hold_s=hold_s)
                if self.estate_attempts == 1:
                    self.ocr.page = "stuck_unknown"
                else:
                    self.ocr.page = "estate"
                return
            super().click(x, y, button=button, hold_s=hold_s)

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            DryRunInput.press(self, key, hold_s=hold_s)
            if key.upper() == "ESC":
                self.ocr.page = "menu" if self.ocr.page == "hud" else "hud"

    backend = _FlakyOnceInput(ocr)
    s_fn, c_fn = _make_fast_time()
    ctx = BotContext(LiveDummySource(), ocr=ocr, input_backend=backend, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    summary = run_daily_steps(ctx, step_ids=("estate",), retry_failed_step=True)
    assert "[实机] 日常一条龙完成" in summary
    assert backend.estate_attempts == 2
    assert ocr.page == "hud"


def test_dismiss_benign_popup_claims_monthly_card_two_step_before_daily():
    """日常启动前若画面停在每日月卡界面，dismiss_benign_popup 应两步自动领完并继续执行日常。"""
    from svhp.tasks.nav import ROI_POPUP_SCAN

    class _MonthlyDailyOcr(FakeDailyOcr):
        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if self.page == "monthly_claim" and roi == ROI_POPUP_SCAN:
                return [
                    OcrBox("剩余天数:134", 0.99, ((900, 290), (1070, 290), (1070, 322), (900, 322))),
                    OcrBox("点击领取", 1.0, ((910, 834), (1010, 834), (1010, 864), (910, 864))),
                ]
            if self.page == "monthly_close" and roi == ROI_POPUP_SCAN:
                return [
                    OcrBox("剩余天数:134", 0.99, ((900, 290), (1070, 290), (1070, 322), (900, 322))),
                    OcrBox("点击空白区域关闭", 0.99, ((860, 834), (1060, 834), (1060, 864), (860, 864))),
                ]
            return super().read(image, roi=roi)

    ocr = _MonthlyDailyOcr("monthly_claim")

    class _MonthlyDailyInput(ReactiveInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            if self.ocr.page == "monthly_claim":
                DryRunInput.click(self, x, y, button=button, hold_s=hold_s)
                self.ocr.page = "monthly_close"
                return
            if self.ocr.page == "monthly_close":
                DryRunInput.click(self, x, y, button=button, hold_s=hold_s)
                self.ocr.page = "hud"
                return
            super().click(x, y, button=button, hold_s=hold_s)

    inp = _MonthlyDailyInput(ocr)
    s_fn, c_fn = _make_fast_time()
    ctx = BotContext(LiveDummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    summary = run_daily_steps(ctx, step_ids=("estate",))
    assert "[实机] 日常一条龙完成" in summary
    assert inp.actions[0]["kind"] == "click" and inp.actions[1]["kind"] == "click"
    assert ocr.page == "hud"


def test_run_daily_steps_accepts_weekly_progress_path_and_matches_gui_callers(tmp_path):
    """回归（v1.0.34-beta.2 实机崩溃）：确认 run_daily_steps 接受 weekly_progress_path，
    且 GUI window.py 中所有对 run_daily_steps / run_pipeline 的关键字传参均与目标函数签名一致。"""
    import ast
    import inspect
    from pathlib import Path
    from svhp.pipeline import run_pipeline

    # 1) 静态 AST 核对：window.py / cli.py / headless.py 调用 run_daily_steps / run_pipeline 的全部 kwarg 必须存在
    sig_map = {
        "run_daily_steps": set(inspect.signature(run_daily_steps).parameters.keys()),
        "run_pipeline": set(inspect.signature(run_pipeline).parameters.keys()),
    }
    checked_calls = 0
    for rel_src in ("src/svhp/gui/window.py", "src/svhp/cli.py", "src/svhp/headless.py"):
        tree = ast.parse(Path(rel_src).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in sig_map:
                checked_calls += 1
                for kw in node.keywords:
                    if kw.arg is not None:
                        assert kw.arg in sig_map[node.func.id], (
                            f"{rel_src} 调用 {node.func.id}() 传入了未定义关键字参数 {kw.arg!r}"
                        )
    assert checked_calls >= 5

    # 2) 运行时验证：传入 weekly_progress_path 正常执行不报错
    ocr = FakeDailyOcr("hud")
    inp = ReactiveInput(ocr)
    s_fn, c_fn = _make_fast_time()
    ctx = BotContext(LiveDummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    wk_path = tmp_path / "weekly_progress.json"
    summary = run_daily_steps(
        ctx,
        step_ids=("estate", "battle_pass"),
        progress_path=tmp_path / "daily_progress.json",
        weekly_progress_path=wk_path,
        ledger_path=tmp_path / "ledger.jsonl",
        daily_reset_hour=4,
    )
    assert "[实机] 日常一条龙完成" in summary
