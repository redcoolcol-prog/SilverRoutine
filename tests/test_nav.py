from __future__ import annotations

import numpy as np
import pytest

from svhp.capture import CapturedFrame, ImageFileSource
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, get_task, list_tasks
from svhp.input import DryRunInput
from svhp.tasks.nav import (
    ROI_HUD_KEYS,
    ROI_MENU_LEFT,
    ROI_MENU_REP,
    ROI_MENU_RIGHT,
    ROI_MENU_UNSTUCK,
    back_to_hud,
    click_menu_entry,
    click_menu_shortcut,
    detect_page,
    open_menu,
)
from svhp.vision import OcrBox


class FakeNavOcr:
    """按 ROI 返回固定 OCR 文本的轻量替身。"""

    def __init__(self, page: str) -> None:
        self.page = page
        self.seen_rois: list[tuple[float, float, float, float] | None] = []

    def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
        self.seen_rois.append(roi)
        if self.page == "menu":
            if roi == ROI_MENU_REP:
                return [OcrBox("声望", 1.0, ((940, 265), (980, 265), (980, 290), (940, 290)))]
            if roi == ROI_MENU_UNSTUCK:
                return [OcrBox("脱离卡死", 1.0, ((1520, 658), (1610, 658), (1610, 686), (1520, 686)))]
            if roi == ROI_MENU_LEFT:
                return [OcrBox("待办事项", 1.0, ((520, 470), (596, 470), (596, 492), (520, 492)))]
            if roi == ROI_MENU_RIGHT:
                return [OcrBox("地产", 1.0, ((1330, 588), (1382, 588), (1382, 612), (1330, 612)))]
        elif self.page == "hud":
            if roi == ROI_HUD_KEYS:
                return [
                    OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922))),
                    OcrBox("冲刺", 1.0, ((1764, 940), (1816, 940), (1816, 964), (1764, 964))),
                    OcrBox("功能轮盘", 1.0, ((1740, 1024), (1816, 1024), (1816, 1048), (1740, 1048))),
                ]
        elif self.page == "hud_partial":
            if roi == ROI_HUD_KEYS:
                return [OcrBox("跳跃", 1.0, ((1770, 898), (1822, 898), (1822, 922), (1770, 922)))]
        return []


class SequenceSource:
    """按顺序切换页面帧，用于验证状态切换循环。"""

    def __init__(self, img: np.ndarray, ocr: FakeNavOcr, pages: list[str]) -> None:
        self._img = img
        self._ocr = ocr
        self._pages = list(pages)
        self._idx = 0

    def grab(self) -> CapturedFrame:
        self._ocr.page = self._pages[min(self._idx, len(self._pages) - 1)]
        self._idx += 1
        return CapturedFrame(image=self._img, client_image=self._img, transform=CanvasTransform((0, 0), (1920, 1080)), source="fake")


def _blank() -> np.ndarray:
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def test_nav_task_registered():
    assert "nav" in {t.id for t in list_tasks()}


def test_detect_page_hud_menu_unknown_and_avoids_uid():
    img = _blank()
    ocr_hud = FakeNavOcr("hud")
    assert detect_page(img, ocr_hud).page == "hud"
    # 所有 ROI 均避开左下角 UID 区域 (x < 0.25, y > 0.95)
    assert all(not (r is not None and r[0] < 0.25 and r[3] > 0.95) for r in ocr_hud.seen_rois)

    assert detect_page(img, FakeNavOcr("menu")).page == "menu"
    assert detect_page(img, FakeNavOcr("hud_partial")).page == "unknown"
    assert detect_page(img, FakeNavOcr("other")).page == "unknown"


def test_nav_task_and_entries_dry_run():
    img = _blank()
    dry = DryRunInput()
    ctx_menu = BotContext(ImageFileSource(img), ocr=FakeNavOcr("menu"), input_backend=dry, dry_run=True)
    assert "menu:" in get_task("nav").fn(ctx_menu)

    hit_left = click_menu_entry(ctx_menu, "待办事项")
    assert hit_left.center == (558, 481)
    hit_right = click_menu_entry(ctx_menu, "地产")
    assert hit_right.center == (1356, 600)
    sx, sy = click_menu_shortcut(ctx_menu, "mail")
    assert (sx, sy) == (round(0.736 * 1920), round(0.301 * 1080))
    assert len(dry.actions) == 3

    with pytest.raises(RuntimeError):
        click_menu_entry(ctx_menu, "不存在的入口")


def _make_fast_time():
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))

    return _sleep, (lambda: now[0])


def test_open_menu_and_back_to_hud():
    img = _blank()
    dry = DryRunInput()
    # 演练模式：从 hud 打开菜单仅记录 esc
    ctx_hud = BotContext(ImageFileSource(img), ocr=FakeNavOcr("hud"), input_backend=dry, dry_run=True)
    assert open_menu(ctx_hud).page == "hud"
    assert [a["key"] for a in dry.actions] == ["ESC"]

    # 演练模式：从 menu 返回 hud 仅记录 esc
    dry2 = DryRunInput()
    ctx_menu = BotContext(ImageFileSource(img), ocr=FakeNavOcr("menu"), input_backend=dry2, dry_run=True)
    assert back_to_hud(ctx_menu).page == "menu"
    assert [a["key"] for a in dry2.actions] == ["ESC"]

    # 模拟状态机实机返回：menu -> hud
    ocr_seq = FakeNavOcr("menu")
    dry3 = DryRunInput()
    src = SequenceSource(img, ocr_seq, ["menu", "hud"])
    s_fn, c_fn = _make_fast_time()
    ctx_live = BotContext(src, ocr=ocr_seq, input_backend=dry3, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert back_to_hud(ctx_live).page == "hud"
    assert [a["key"] for a in dry3.actions] == ["ESC"]


def test_probe_esc_dry_and_live_with_foreground_wait():
    img = _blank()
    dry = DryRunInput()
    msg_dry = get_task("probe_esc").fn(BotContext(ImageFileSource(img), ocr=FakeNavOcr("hud"), input_backend=dry, dry_run=True))
    assert "[演练]" in msg_dry and "hud" in msg_dry and "menu" in msg_dry
    assert [a["key"] for a in dry.actions] == ["ESC"]

    # 模拟先切前台再按 ESC 发生 hud -> menu 切换
    fg_states = iter([False, False, True, True, True])
    ocr_seq = FakeNavOcr("hud")
    dry_live = DryRunInput()
    src = SequenceSource(img, ocr_seq, ["hud", "menu"])
    s_fn, c_fn = _make_fast_time()
    ctx_live = BotContext(
        src,
        ocr=ocr_seq,
        input_backend=dry_live,
        dry_run=False,
        sleep_fn=s_fn,
        clock_fn=c_fn,
        foreground_check=lambda: next(fg_states, True),
    )
    msg_live = get_task("probe_esc").fn(ctx_live)
    assert "验证通过：hud -> menu" in msg_live
    assert [a["key"] for a in dry_live.actions] == ["ESC"]

    # 点击探针：演练 + 模拟实机 menu -> hud
    dry_click = DryRunInput()
    msg_cdry = get_task("probe_click").fn(BotContext(ImageFileSource(img), ocr=FakeNavOcr("menu"), input_backend=dry_click))
    assert "[演练]" in msg_cdry and len(dry_click.actions) == 1

    ocr_cseq = FakeNavOcr("menu")
    dry_clive = DryRunInput()
    s2, c2 = _make_fast_time()
    ctx_clive = BotContext(SequenceSource(img, ocr_cseq, ["menu", "hud"]), ocr=ocr_cseq, input_backend=dry_clive, dry_run=False, sleep_fn=s2, clock_fn=c2)
    assert "验证通过：menu -> hud" in get_task("probe_click").fn(ctx_clive)
    assert len(dry_clive.actions) == 1
