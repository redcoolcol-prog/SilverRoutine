from __future__ import annotations

import numpy as np
import pytest

from svhp.capture import CapturedFrame, ImageFileSource
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, get_task, list_tasks
from svhp.input import DryRunInput
from svhp.tasks.battle_pass import (
    ROI_CHRONICLE_CAP,
    ROI_CHRONICLE_CLAIM,
    ROI_CHRONICLE_TABS,
    ROI_FREE_CLAIM,
    ROI_PAGE_TITLE,
    ROI_TRACKS,
    ROI_WEEKLY_CAP,
    inspect_chronicle_page,
    inspect_pass_page,
)
from svhp.vision import OcrBox


class FakePassOcr:
    def __init__(
        self,
        *,
        page: str = "pass",
        has_cap: bool = True,
        has_track: bool = True,
        claim_text: str | None = None,
        claim_x: int = 1412,
    ) -> None:
        self.page = page
        self.has_cap = has_cap
        self.has_track = has_track
        self.claim_text = claim_text
        self.claim_x = claim_x
        self.seen_rois: list[tuple[float, float, float, float] | None] = []

    def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
        self.seen_rois.append(roi)
        if self.page == "pass":
            if roi == ROI_WEEKLY_CAP and self.has_cap:
                return [
                    OcrBox("本周经验", 1.0, ((1050, 250), (1130, 250), (1130, 280), (1050, 280))),
                    OcrBox("上限:9200/12000", 0.99, ((1136, 250), (1260, 250), (1260, 280), (1136, 280))),
                ]
            if roi == ROI_TRACKS and self.has_track:
                return [
                    OcrBox("真相的行迹", 1.0, ((64, 510), (180, 510), (180, 538), (64, 538))),
                    OcrBox("真理的通途", 1.0, ((64, 768), (180, 768), (180, 794), (64, 794))),
                ]
            if roi == ROI_FREE_CLAIM and self.claim_text:
                x = self.claim_x
                return [OcrBox(self.claim_text, 0.98, ((x - 45, 972), (x + 45, 972), (x + 45, 1004), (x - 45, 1004)))]
        elif self.page == "chronicle":
            if roi == ROI_PAGE_TITLE:
                return [
                    OcrBox("侦探行令", 1.0, ((107, 43), (185, 43), (185, 66), (107, 66))),
                    OcrBox("纪事", 1.0, ((106, 61), (163, 61), (163, 97), (106, 97))),
                ]
            if roi == ROI_CHRONICLE_TABS:
                return [
                    OcrBox("当日纪事", 1.0, ((143, 435), (249, 435), (249, 468), (143, 468))),
                    OcrBox("本周纪事", 1.0, ((145, 532), (249, 532), (249, 565), (145, 565))),
                ]
            if roi == ROI_CHRONICLE_CAP and self.has_cap:
                return [OcrBox("本周经验上限:9200/12000", 0.99, ((1427, 252), (1652, 252), (1652, 278), (1427, 278)))]
            if roi == ROI_CHRONICLE_CLAIM and self.claim_text:
                x = self.claim_x
                return [OcrBox(self.claim_text, 1.0, ((x - 45, 972), (x + 45, 972), (x + 45, 1004), (x - 45, 1004)))]
        return []


def _blank() -> np.ndarray:
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def test_battle_pass_registered():
    assert "battle_pass" in {t.id for t in list_tasks()}


def test_battle_pass_dry_run_and_avoids_uid_and_osd():
    ocr = FakePassOcr(page="pass")
    dry = DryRunInput()
    msg = get_task("battle_pass").fn(BotContext(ImageFileSource(_blank()), ocr=ocr, input_backend=dry))
    assert "9200/12000" in msg
    assert "计划切至纪事页" in msg
    # 演练仅模拟点击顶部第 2 页签「纪事」，绝不触碰右侧付费区
    assert len(dry.actions) == 1
    assert 850 <= dry.actions[0]["x"] <= 920 and 50 <= dry.actions[0]["y"] <= 100
    assert all(r is not None and r[1] >= 0.03 and r[3] <= 0.95 for r in ocr.seen_rois)


def test_chronicle_page_none_and_claimable():
    # 纪事页无可领：零点击
    dry_none = DryRunInput()
    ocr_none = FakePassOcr(page="chronicle", claim_text=None)
    msg_none = get_task("battle_pass").fn(BotContext(ImageFileSource(_blank()), ocr=ocr_none, input_backend=dry_none))
    assert "纪事页无可领经验" in msg_none and "9200/12000" in msg_none
    assert dry_none.actions == []
    assert all(r is not None and r[1] >= 0.03 and r[3] <= 0.95 for r in ocr_none.seen_rois)

    # 纪事页有「一键收取」：安全点击左侧按钮
    dry_claim = DryRunInput()
    ocr_claim = FakePassOcr(page="chronicle", claim_text="一键收取", claim_x=1412)
    msg_claim = get_task("battle_pass").fn(BotContext(ImageFileSource(_blank()), ocr=ocr_claim, input_backend=dry_claim))
    assert "一键收取" in msg_claim
    assert len(dry_claim.actions) == 1
    assert dry_claim.actions[0]["x"] == 1412


def test_battle_pass_never_clicks_paid_unlock_or_out_of_bounds():
    for forbidden in ("解锁「真理的信标」", "等级购买", "一键购买", "购买一键收取"):
        assert inspect_pass_page(_blank(), FakePassOcr(page="pass", claim_text=forbidden)).status == "none"
        assert inspect_chronicle_page(_blank(), FakePassOcr(page="chronicle", claim_text=forbidden)).status == "none"

    # 即使文本匹配「一键收取」，若坐标落入右侧付费区（x>=1536）也必须硬拒绝
    res_oob = inspect_chronicle_page(_blank(), FakePassOcr(page="chronicle", claim_text="一键收取", claim_x=1650))
    assert res_oob.status == "none"


def test_battle_pass_live_switches_to_chronicle_and_returns_to_claim_levelup():
    state = {"leveled_up": False, "popup_open": False}

    class LivePassOcr(FakePassOcr):
        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if state["popup_open"]:
                return []
            if self.page == "chronicle" and roi == ROI_CHRONICLE_CLAIM and not state["leveled_up"]:
                return [OcrBox("一键收取", 1.0, ((1361, 976), (1455, 976), (1455, 1008), (1361, 1008)))]
            if self.page == "pass" and roi == ROI_FREE_CLAIM and state["leveled_up"]:
                return [OcrBox("一键收取", 0.99, ((1374, 969), (1457, 969), (1457, 1009), (1374, 1009)))]
            return super().read(image, roi=roi)

    ocr = LivePassOcr(page="pass", claim_text=None)

    class TabSwitchInput(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["popup_open"]:
                state["popup_open"] = False
                return
            if ocr.page == "pass" and 840 <= x <= 930 and y <= 110:
                ocr.page = "chronicle"
            elif ocr.page == "chronicle" and 1300 <= x <= 1500 and y >= 940:
                # 模拟领完经验升级并弹出一次结算遮罩
                state["leveled_up"] = True
                state["popup_open"] = True
            elif ocr.page == "chronicle" and 760 <= x <= 840 and y <= 110:
                ocr.page = "pass"

    class StaticLiveSource:
        def grab(self) -> CapturedFrame:
            img = _blank()
            return CapturedFrame(image=img, client_image=img, transform=CanvasTransform((0, 0), (1920, 1080)), source="fake")

    now = [0.0]

    def fast_sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))

    inp = TabSwitchInput()
    ctx = BotContext(StaticLiveSource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=fast_sleep, clock_fn=lambda: now[0])
    msg = get_task("battle_pass").fn(ctx)
    assert "[实机]" in msg
    assert "纪事页检测到「一键收取」" in msg
    assert "切回行录页检测到免费一键领取按钮" in msg
    # 动作序列：1 切纪事 -> 2 纪事一键收取 -> 3 关弹窗 -> 4 补点切回行录 -> 5 行录一键收取
    assert len(inp.actions) == 5
    assert 840 <= inp.actions[0]["x"] <= 930
    assert inp.actions[1]["x"] < 1536
    assert 760 <= inp.actions[2]["x"] <= 840
    assert 760 <= inp.actions[3]["x"] <= 840
    assert inp.actions[4]["x"] < 1536

    # 未知页面必须抛 RuntimeError
    with pytest.raises(RuntimeError):
        get_task("battle_pass").fn(BotContext(ImageFileSource(_blank()), ocr=FakePassOcr(has_track=False)))


def test_pass_page_accepts_ocr_variant_track_names():
    class VariantPassOcr:
        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if roi == ROI_WEEKLY_CAP:
                return [OcrBox("本周经验上限:10400/12000", 0.99, ((1050, 250), (1260, 250), (1260, 280), (1050, 280)))]
            if roi == ROI_TRACKS:
                return [
                    OcrBox("莫相的行迹", 0.95, ((64, 510), (180, 510), (180, 538), (64, 538))),
                    OcrBox("真理的通途", 0.98, ((64, 768), (180, 768), (180, 794), (64, 794))),
                ]
            return []

    res = inspect_pass_page(_blank(), VariantPassOcr())
    assert res.status == "none"
    assert res.weekly_exp == "10400/12000"
