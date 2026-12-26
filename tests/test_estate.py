from __future__ import annotations

import numpy as np
import pytest

from svhp.capture import CapturedFrame, ImageFileSource
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, get_task, list_tasks
from svhp.input import DryRunInput
from svhp.tasks.estate import (
    ROI_ASSIST_CAP,
    ROI_CLAIM_PANEL,
    ROI_DISTRICT,
    ROI_OVERVIEW_BTNS,
    ROI_OVERVIEW_TABS,
    ROI_OVERVIEW_TITLE,
    ROI_PHASE,
    ROI_PICK_CONFIRM,
    ROI_PICK_GRID,
    ROI_PICK_HEADER,
    ROI_REPORT_BTNS,
    ROI_REPORT_TITLE,
    _check_and_fill_salon,
    _dispatch_idle_assist,
    inspect_assist_overview,
    inspect_assist_report,
    inspect_estate_page,
)
from svhp.vision import OcrBox


class FakeEstateOcr:
    def __init__(self, *, has_phase: bool = True, has_dist: bool = True, label: bool = True, amounts: tuple[str, ...] = ("231", "20")) -> None:
        self.has_phase = has_phase
        self.has_dist = has_dist
        self.label = label
        self.amounts = amounts
        self.seen_rois: list[tuple[float, float, float, float] | None] = []

    def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
        self.seen_rois.append(roi)
        if roi == ROI_PHASE and self.has_phase:
            return [OcrBox("计划阶段", 0.89, ((920, 144), (1000, 144), (1000, 172), (920, 172)))]
        if roi == ROI_DISTRICT and self.has_dist:
            return [OcrBox("购买率：100%", 1.0, ((1610, 980), (1726, 980), (1726, 1008), (1610, 1008)))]
        if roi == ROI_CLAIM_PANEL:
            out: list[OcrBox] = []
            if self.label:
                out.append(OcrBox("当前可领取", 1.0, ((310, 100), (426, 100), (426, 128), (310, 128))))
            for i, val in enumerate(self.amounts):
                out.append(OcrBox(val, 1.0, ((180 + i * 200, 142), (220 + i * 200, 142), (220 + i * 200, 170), (180 + i * 200, 170))))
            out.append(OcrBox("+22/分钟", 1.0, ((80, 188), (152, 188), (152, 214), (80, 214))))
            return out
        return []


def _blank() -> np.ndarray:
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def test_estate_task_registered():
    assert "estate" in {t.id for t in list_tasks()}


def test_estate_claimable_plans_click_and_avoids_uid():
    ocr = FakeEstateOcr()
    dry = DryRunInput()
    ctx = BotContext(ImageFileSource(_blank()), ocr=ocr, input_backend=dry, dry_run=True)
    msg = get_task("estate").fn(ctx)
    assert "231 / 20" in msg
    assert len(dry.actions) == 1
    assert dry.actions[0]["x"] == 368
    assert dry.actions[0]["y"] == 114
    assert all(r is not None and r[3] <= 0.95 for r in ocr.seen_rois)


def test_estate_none_and_unknown():
    dry = DryRunInput()
    msg_zero = get_task("estate").fn(BotContext(ImageFileSource(_blank()), ocr=FakeEstateOcr(amounts=("0", "0")), input_backend=dry))
    assert "收益为 0" in msg_zero
    assert dry.actions == []

    msg_nolabel = get_task("estate").fn(BotContext(ImageFileSource(_blank()), ocr=FakeEstateOcr(label=False), input_backend=dry))
    assert "未见" in msg_nolabel
    assert dry.actions == []

    assert inspect_estate_page(_blank(), FakeEstateOcr(has_phase=False)).status == "unknown"
    with pytest.raises(RuntimeError):
        get_task("estate").fn(BotContext(ImageFileSource(_blank()), ocr=FakeEstateOcr(has_dist=False)))


def test_estate_parses_comma_separated_amounts():
    res = inspect_estate_page(_blank(), FakeEstateOcr(amounts=("24,488", "2,226")))
    assert res.status == "claimable"
    assert res.amounts == (24488, 2226)
    assert "24488 / 2226" in res.reason


def test_estate_claims_when_capped_banner_shown():
    """实机回归：左上角收益满溢显示「已达上限」（47,520 / 6,164）时必须同样触发收菜点击。"""

    class _CappedOcr(FakeEstateOcr):
        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if roi == ROI_CLAIM_PANEL:
                return [
                    OcrBox("已达上限", 1.0, ((316, 98), (404, 98), (404, 126), (316, 126))),
                    OcrBox("47,520", 1.0, ((130, 140), (226, 140), (226, 168), (130, 168))),
                    OcrBox("6,164", 1.0, ((346, 142), (430, 142), (430, 170), (346, 170))),
                    OcrBox("+22/分钟", 1.0, ((80, 188), (156, 188), (156, 212), (80, 212))),
                ]
            return super().read(image, roi=roi)

    dry = DryRunInput()
    ctx = BotContext(ImageFileSource(_blank()), ocr=_CappedOcr(), input_backend=dry, dry_run=True)
    msg = get_task("estate").fn(ctx)
    assert "已达上限" in msg and "47520 / 6164" in msg
    assert len(dry.actions) == 1
    assert (dry.actions[0]["x"], dry.actions[0]["y"]) == (360, 112)


def _box(text: str, cx: int, cy: int, conf: float = 0.99) -> OcrBox:
    return OcrBox(text, conf, ((cx - 30, cy - 12), (cx + 30, cy - 12), (cx + 30, cy + 12), (cx - 30, cy + 12)))


class _DummySource:
    def grab(self) -> CapturedFrame:
        img = _blank()
        return CapturedFrame(img, img, CanvasTransform((0, 0), (1920, 1080)), "fake")


def _fast_clock():
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))

    return _sleep, (lambda: now[0])


def test_assist_report_prefers_one_click_assist():
    class _ReportOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_REPORT_TITLE:
                return [_box("协助报告", 956, 240)]
            if roi == ROI_REPORT_BTNS:
                return [_box("关闭", 707, 988), _box("一键协助", 1220, 988)]
            return []

    is_rep, one_click, close_btn = inspect_assist_report(_blank(), _ReportOcr())
    assert is_rep is True
    assert one_click is not None and one_click.label == "一键协助"
    assert close_btn is not None and close_btn.label == "关闭"


def test_assist_overview_ignores_recall_and_dispatches_idle():
    """硬边界：绝不点击「召回」，仅点击空闲「协助」并选 2 人点「开始协助」。"""

    class _OvOcr:
        def __init__(self) -> None:
            self.state = "overview"
            self.used = 0

        def read(self, _img, *, roi=None):
            if self.state == "overview":
                if roi == ROI_OVERVIEW_TITLE:
                    return [_box("协助总览", 159, 76)]
                if roi == ROI_ASSIST_CAP:
                    return [_box(f"协助上限: {self.used}/1", 1769, 149)]
                if roi == ROI_OVERVIEW_TABS:
                    return [_box("协助", 165, 150), _box("流动沙龙", 405, 151)]
                if roi == ROI_OVERVIEW_BTNS:
                    return [_box("召回", 1697, 260), _box("协助", 1697, 319)]
            elif self.state == "pick":
                if roi == ROI_PICK_HEADER:
                    return [_box("请选择参与角色", 1475, 170)]
                if roi == ROI_PICK_CONFIRM:
                    return [_box("开始协助", 1624, 989)]
            return []

    ocr = _OvOcr()
    # 先单独校验 inspect_assist_overview 硬排除「召回」
    is_ov, cap, idle_btn, salon_tab = inspect_assist_overview(_blank(), ocr)
    assert is_ov and cap == (0, 1)
    assert idle_btn is not None and idle_btn.label == "协助" and idle_btn.center[1] == 319
    assert salon_tab is not None

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if ocr.state == "overview" and 1650 <= x <= 1750:
                assert y >= 300, "严禁误点上方「召回」按钮"
                ocr.state = "pick"
            elif ocr.state == "pick" and y >= 940:
                ocr.used = 1
                ocr.state = "overview"

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = _dispatch_idle_assist(ctx)
    assert "1 项" in msg
    assert ocr.used == 1


def test_salon_skips_when_full_and_dispatches_when_idle():
    class _SalonFullOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_OVERVIEW_TITLE:
                return [_box("协助总览", 159, 76)]
            if roi == ROI_OVERVIEW_TABS:
                return [_box("协助", 165, 150), _box("流动沙龙", 405, 151)]
            if roi == ROI_OVERVIEW_BTNS:
                return [_box("1/1", 1695, 270), _box("请选择参与人员", 1695, 319)]
            return []

    inp_full = DryRunInput()
    s_fn, c_fn = _fast_clock()
    ctx_full = BotContext(_DummySource(), ocr=_SalonFullOcr(), input_backend=inp_full, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert "已满（1/1）" in _check_and_fill_salon(ctx_full)
    # 仅点了「流动沙龙」页签，未误点「请选择参与人员」
    assert len(inp_full.actions) == 1

    class _SalonIdleOcr:
        def __init__(self) -> None:
            self.state = "list"

        def read(self, _img, *, roi=None):
            if self.state == "list":
                if roi == ROI_OVERVIEW_TITLE:
                    return [_box("协助总览", 159, 76)]
                if roi == ROI_OVERVIEW_TABS:
                    return [_box("协助", 165, 150), _box("流动沙龙", 405, 151)]
                if roi == ROI_OVERVIEW_BTNS:
                    return [_box("0/1", 1695, 270), _box("请选择参与人员", 1695, 319)]
            elif self.state == "pick":
                if roi == ROI_PICK_HEADER:
                    return [_box("请选择参与角色", 1474, 143)]
                if roi == ROI_PICK_GRID:
                    return [
                        _box("亲和交流", 424, 190),
                        _box("参与中", 540, 175),       # 第 1 张已参与中，须跳过
                        _box("亲和交流", 892, 190),      # 第 2 张可派
                        _box("该角色无法参与此流动沙龙", 962, 431),
                    ]
                if roi == ROI_PICK_CONFIRM:
                    return [_box("参与", 1631, 970)]
            return []

    ocr_idle = _SalonIdleOcr()

    class _InpIdle(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if ocr_idle.state == "list" and x >= 1500:
                ocr_idle.state = "pick"
            elif ocr_idle.state == "pick" and y < 500:
                assert x >= 800, "应跳过标记为「参与中」的第 1 张卡片"

    inp_idle = _InpIdle()
    s_fn2, c_fn2 = _fast_clock()
    ctx_idle = BotContext(_DummySource(), ocr=ocr_idle, input_backend=inp_idle, dry_run=False, sleep_fn=s_fn2, clock_fn=c_fn2)
    assert "补派 1 人" in _check_and_fill_salon(ctx_idle)
    assert any(a["kind"] == "click" and a["x"] >= 1550 and a["y"] >= 940 for a in inp_idle.actions)


def test_estate_waits_home_after_claim_and_retries_assist_entry():
    """实机回归：收菜弹窗关闭动画期 + 首次点右上协助入口被吞时，必须等待回主页并自动重试。"""

    from svhp.tasks.estate import ASSIST_ENTRY_NORM, ROI_ASSIST_BADGE, run_estate

    class _FlakyEstateOcr:
        def __init__(self) -> None:
            self.state = "home_claimable"
            self.entry_clicks = 0
            self.esc_count = 0

        def read(self, _img, *, roi=None):
            if self.state in ("home_claimable", "home_after_claim", "home_done"):
                if roi == ROI_PHASE:
                    return [_box("计划阶段", 960, 150)]
                if roi == ROI_DISTRICT:
                    return [_box("购买率：100%", 1680, 980)]
                if roi == ROI_CLAIM_PANEL and self.state == "home_claimable":
                    return [_box("当前可领取", 360, 115), _box("16986", 200, 155)]
                if roi == ROI_ASSIST_BADGE and self.state == "home_after_claim":
                    return [_box("协助完成，可领取奖励", 1675, 160)]
            if self.state == "report":
                if roi == ROI_REPORT_TITLE:
                    return [_box("协助报告", 956, 240)]
                if roi == ROI_REPORT_BTNS:
                    return [_box("一键协助", 1220, 988)]
            return []

    ocr = _FlakyEstateOcr()

    class _FlakyInp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if ocr.state == "home_claimable" and y < 200 and x < 500:
                ocr.state = "reward_mask"
            elif ocr.state == "home_after_claim" and x >= int(ASSIST_ENTRY_NORM[0] * 1920) - 20:
                ocr.entry_clicks += 1
                # 模拟第 1 次点击被动画吞掉，第 2 次才弹出「协助报告」
                if ocr.entry_clicks >= 2:
                    ocr.state = "report"
            elif ocr.state == "report" and y >= 940:
                ocr.state = "home_done"

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "ESC" and ocr.state == "reward_mask":
                ocr.esc_count += 1
                ocr.state = "home_after_claim"

    inp = _FlakyInp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = run_estate(ctx)
    assert ocr.esc_count == 1
    assert ocr.entry_clicks >= 2
    assert "协助报告一键协助" in msg
    assert "协助入口未响应" not in msg


def test_estate_report_waits_for_one_click_button_and_dispatches_idle_after():
    """实机回归：协助报告标题刚淡入、底部「一键协助」按钮延迟出现时须等待而非直接 ESC 关闭，
    且回主页后若「协助总览」仍有 0/1 空闲项须重试进入并完成重新派遣。
    """
    from svhp.tasks.estate import ASSIST_ENTRY_NORM, run_estate

    state = {"phase": "home", "report_reads": 0, "reopen_clicks": 0, "dispatched": False}

    class _FadeReportOcr:
        def read(self, _img, *, roi=None):
            if state["phase"] in ("home", "home_after_report"):
                if roi == ROI_PHASE:
                    return [_box("计划阶段", 960, 150)]
                if roi == ROI_DISTRICT:
                    return [_box("购买率：100%", 1680, 980)]
            elif state["phase"] == "report":
                if roi == ROI_REPORT_TITLE:
                    return [_box("协助报告", 956, 240)]
                if roi == ROI_REPORT_BTNS:
                    state["report_reads"] += 1
                    # 前 2 次读取按钮尚未淡入，第 3 次才出现「一键协助」
                    if state["report_reads"] >= 3:
                        return [_box("关闭", 707, 988), _box("一键协助", 1220, 988)]
            elif state["phase"] == "overview":
                if roi == ROI_OVERVIEW_TITLE:
                    return [_box("协助总览", 159, 76)]
                if roi == ROI_ASSIST_CAP:
                    cap_txt = "协助上限: 1/1" if state["dispatched"] else "协助上限: 0/1"
                    return [_box(cap_txt, 1768, 148)]
                if roi == ROI_OVERVIEW_TABS:
                    return [_box("协助", 164, 150), _box("流动沙龙", 404, 150)]
                if roi == ROI_OVERVIEW_BTNS and not state["dispatched"]:
                    return [_box("协助", 1698, 318)]
            elif state["phase"] == "pick":
                if roi == ROI_PICK_HEADER:
                    return [_box("请选择参与角色", 1475, 170)]
                if roi == ROI_PICK_CONFIRM:
                    return [_box("开始协助", 1624, 989)]
            return []

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["phase"] == "home" and x >= int(ASSIST_ENTRY_NORM[0] * 1920) - 25:
                state["phase"] = "report"
            elif state["phase"] == "report" and x >= 1100 and y >= 940:
                state["phase"] = "home_after_report"
            elif state["phase"] == "home_after_report" and x >= int(ASSIST_ENTRY_NORM[0] * 1920) - 25:
                state["reopen_clicks"] += 1
                # 第 1 次点击协助总览被吞，第 2 次成功进入协助总览
                if state["reopen_clicks"] >= 2:
                    state["phase"] = "overview"
            elif state["phase"] == "overview" and 1640 <= x <= 1760 and 280 <= y <= 360:
                state["phase"] = "pick"
            elif state["phase"] == "pick" and y >= 940:
                state["dispatched"] = True
                state["phase"] = "overview"

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_FadeReportOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = run_estate(ctx)
    assert "协助报告一键协助" in msg
    assert "协助报告ESC关闭" not in msg
    assert "空闲协助已派遣 1 项" in msg
    assert state["dispatched"] is True
