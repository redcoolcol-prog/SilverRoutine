from __future__ import annotations

import numpy as np
import pytest

from svhp.capture import ImageFileSource
from svhp.engine import BotContext, get_task, list_tasks
from svhp.input import DryRunInput
from svhp.tasks.todo import GIFT_BOXES, ROI_BUTTONS, ROI_TABS, inspect_todo_page
from svhp.vision import OcrBox


class FakeTodoOcr:
    def __init__(self, *, valid_page: bool = True, claim_count: int = 2) -> None:
        self.valid_page = valid_page
        self.claim_count = claim_count
        self.seen_rois: list[tuple[float, float, float, float] | None] = []

    def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
        self.seen_rois.append(roi)
        if roi == ROI_TABS and self.valid_page:
            return [
                OcrBox("城中漫游", 1.0, ((350, 224), (446, 224), (446, 252), (350, 252))),
                OcrBox("历练", 1.0, ((650, 224), (708, 224), (708, 252), (650, 252))),
            ]
        if roi == ROI_BUTTONS:
            boxes = []
            for i in range(self.claim_count):
                y = 366 + i * 168
                boxes.append(OcrBox("领取", 1.0, ((1510, y - 14), (1576, y - 14), (1576, y + 14), (1510, y + 14))))
            boxes.append(OcrBox("前往", 1.0, ((1510, 688), (1576, 688), (1576, 716), (1510, 716))))
            return boxes
        return []


def _make_todo_canvas(*, ready_scores: tuple[int, ...] = ()) -> np.ndarray:
    img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    for score, cx, cy in GIFT_BOXES:
        if score in ready_scores:
            # 模拟高亮礼盒 + 右上红点（BGR 顺序）
            img[cy - 20 : cy + 20, cx - 20 : cx + 20] = (230, 230, 240)
            img[cy - 28 : cy - 12, cx + 10 : cx + 26] = (40, 40, 235)
    return img


def test_todo_task_registered():
    assert "todo" in {t.id for t in list_tasks()}


def test_todo_claimable_tasks_and_gifts():
    img = _make_todo_canvas(ready_scores=(40, 20))
    ocr = FakeTodoOcr(claim_count=2)
    dry = DryRunInput()
    ctx = BotContext(ImageFileSource(img), ocr=ocr, input_backend=dry, dry_run=True)
    msg = get_task("todo").fn(ctx)
    assert "可领任务 2 项" in msg
    assert "40/20" in msg
    assert len(dry.actions) == 1
    assert dry.actions[0]["x"] == 1543
    assert dry.actions[0]["y"] == 366
    # 所有 ROI 均未触及左下角 UID 区域
    assert all(r is not None and r[3] <= 0.95 for r in ocr.seen_rois)


def test_todo_none_and_gift_only():
    img_empty = _make_todo_canvas()
    dry = DryRunInput()
    msg = get_task("todo").fn(BotContext(ImageFileSource(img_empty), ocr=FakeTodoOcr(claim_count=0), input_backend=dry))
    assert "无可领" in msg
    assert dry.actions == []

    img_gift = _make_todo_canvas(ready_scores=(20,))
    dry2 = DryRunInput()
    msg2 = get_task("todo").fn(BotContext(ImageFileSource(img_gift), ocr=FakeTodoOcr(claim_count=0), input_backend=dry2))
    assert "可领礼盒档位 20" in msg2
    assert len(dry2.actions) == 1


def test_todo_unknown_page_fails_closed():
    img = _make_todo_canvas()
    assert inspect_todo_page(img, FakeTodoOcr(valid_page=False)).status == "unknown"
    with pytest.raises(RuntimeError):
        get_task("todo").fn(BotContext(ImageFileSource(img), ocr=FakeTodoOcr(valid_page=False)))


def test_todo_live_dismisses_reward_popup_and_claims_all_gifts():
    """实机领完任务弹出获得奖励遮罩（unknown）后，应点击空白处关闭并继续领完全部活跃度礼盒。"""
    from svhp.capture import CapturedFrame
    from svhp.coords import CanvasTransform

    state = {"tasks": 1, "gifts": {100, 80}, "popup": False}

    class _Src:
        def grab(self) -> CapturedFrame:
            img = _make_todo_canvas(ready_scores=tuple(sorted(state["gifts"], reverse=True)))
            return CapturedFrame(img, img, CanvasTransform((0, 0), (1920, 1080)), "fake")

    class _Ocr:
        def read(self, image: np.ndarray, *, roi=None) -> list[OcrBox]:
            if state["popup"]:
                return []
            if roi == ROI_TABS:
                return [
                    OcrBox("城中漫游", 1.0, ((350, 224), (446, 224), (446, 252), (350, 252))),
                    OcrBox("历练", 1.0, ((650, 224), (708, 224), (708, 252), (650, 252))),
                ]
            if roi == ROI_BUTTONS and state["tasks"] > 0:
                return [OcrBox("领取", 1.0, ((1510, 352), (1576, 352), (1576, 380), (1510, 380)))]
            return []

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["popup"]:
                if y >= 900:
                    state["popup"] = False
                return
            if x >= 1400 and state["tasks"] > 0:
                state["tasks"] -= 1
                state["popup"] = True
            elif x <= 400 and state["gifts"]:
                top = max(state["gifts"])
                state["gifts"].remove(top)
                state["popup"] = True

    inp = _Inp()
    now = [0.0]
    ctx = BotContext(
        _Src(),
        ocr=_Ocr(),
        input_backend=inp,
        dry_run=False,
        sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
        clock_fn=lambda: now[0],
    )
    msg = get_task("todo").fn(ctx)
    assert state["tasks"] == 0 and state["gifts"] == set()
    assert "任务 1 项" in msg and "100/80" in msg
