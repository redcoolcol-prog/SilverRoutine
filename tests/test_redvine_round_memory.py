"""用离线牌桌验证回合号和目标分漏读时的状态传递。"""

import numpy as np
import pytest

from svhp.activities.redvine import runner
from svhp.activities.redvine.rules import Card, HandCard, TableState
from svhp.activities.redvine.vision import REDVINE_ROIS, RedvinePageResult
from svhp.capture import CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, StopRequested
from svhp.input import DryRunInput
from svhp.vision import OcrBox


def test_mixed_drink_upgrades_survive_round_change():
    state = TableState()
    runner._restore_drinks(state, {"straight": (12, 2.0, 1), "flush": (0, 0.0, 1)})
    assert state.hand_base("straight") == (82, 9.0)
    assert state.hand_base("flush") == (65, 9.0)


class _TableFrames:
    def __init__(self, *lines):
        self.lines = iter(lines)

    def grab(self):
        self.text, self.value = next(self.lines)
        image = np.full((90, 160, 3), self.value, dtype=np.uint8)
        return CapturedFrame(image, image, CanvasTransform.identity(160, 90), source="test")

    def read(self, image, *, roi=None, use_cache=None):
        if roi == REDVINE_ROIS["hud_top_right"]:
            return [OcrBox(text=self.text, confidence=1.0, box=((0, 0), (1, 0), (1, 1), (0, 1)))]
        return []


@pytest.fixture
def table(monkeypatch):
    cards = [Card(r, s) for r, s in [
        (13, "star"), (13, "moon"), (9, "feather"), (9, "rose"),
        (5, "star"), (4, "moon"), (3, "feather"), (2, "rose"),
    ]]
    hand = [HandCard(c, i, (0, 0, 1, 1), (0, 0)) for i, c in enumerate(cards)]
    monkeypatch.setattr(runner, "detect_redvine_page", lambda *a, **kw: RedvinePageResult("table", "离线测试"))
    monkeypatch.setattr(runner, "detect_hand_cards", lambda *a, **kw: hand)
    return _TableFrames(
        ("回合 7/14 我方 0 对方 1800", 10),
        ("我方 150", 20),
        ("回合 7/14 我方 150", 30),
        ("回合 8/14 我方 0", 40),
        ("我方 0", 50),
        ("回合 1/14 我方 0 对方 150", 60),
    )


def test_auto_keeps_run_until_confirmed_restart(table, monkeypatch):
    records = []
    recommend = runner.recommend_action

    def inspect(cards, tracker, state, **kwargs):
        if not records:
            tracker.apply_destroy([Card(14, "star")])
            tracker.mark_seen([Card(14, "moon")])
        records.append((state.round_index, state.total_rounds, state.target_score,
                        tracker.total_deck_size, tracker.remaining_count))
        return recommend([])  # 等待下一帧，不进行任何选牌和输入

    monkeypatch.setattr(runner, "recommend_action", inspect)
    backend = DryRunInput()
    ctx = BotContext(table, ocr=table, input_backend=backend, dry_run=True)
    monkeypatch.setattr(ctx, "sleep", lambda _: None)
    with pytest.raises(StopRequested, match="最大步数"):
        runner.run_redvine(ctx, runner.RedvineConfig(character_index=2), max_steps=6, single_step=False)
    assert not backend.actions
    assert records == [
        (7, 14, 1800, 51, 42),
        (7, 14, 1800, 51, 42),
        (7, 14, 1800, 51, 42),
        (8, 14, 0, 51, 43),  # 换轮清空已见牌，保留本局永久改牌
        (8, 14, 0, 51, 43),
        (1, 14, 150, 52, 44),  # 明确重开后恢复标准牌库
    ]


def test_advisor_missing_target_does_not_claim_early_win(table):
    session = runner.RedvineAdvisorSession(character_index=2)
    session._ocr = table
    frames = [session.analyze_frame(table.grab().image) for _ in range(6)]
    for snap in frames[1:3]:
        assert (snap.round_text, snap.score_text) == ("R7/14", "150/1800")
        assert not snap.action_rec.win_now
    for snap in frames[3:5]:
        assert (snap.round_text, snap.score_text) == ("R8/14", "0/?")
        assert not snap.action_rec.win_now
    assert frames[-1].action_rec.win_now
