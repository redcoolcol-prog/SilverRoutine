"""用离线牌桌验证回合号和目标分漏读时的状态传递。"""

import numpy as np
import pytest

from svhp.activities.redvine import runner
from svhp.activities.redvine.rules import Card, HandCard, TableState
from svhp.activities.redvine.vision import REDVINE_ROIS, RedvinePageResult, parse_shop_slots, parse_table_hud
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


def test_advisor_missing_score_keeps_closeout_only_in_same_round(table):
    session = runner.RedvineAdvisorSession(character_index=1)
    session._ocr = frames = _TableFrames(
        ("回合 4/14 我方 990 对方 1100", 10),
        ("回合 4/14 对方 1100", 20),
        ("回合 4/14 我方 0 对方 1100", 20),  # 漏读后静帧也要重扫
        ("回合 4/14 我方 990 对方 1100", 30),
        ("回合 5/14 对方 1650", 40),
    )
    snaps = [session.analyze_frame(frames.grab().image) for _ in range(5)]
    assert [s.score_text for s in snaps] == ["990/1100", "990/1100", "0/1100", "990/1100", "0/1650"]
    assert [s.action_rec.win_now for s in snaps] == [True, True, False, True, False]


@pytest.mark.parametrize("missing", [1, 3])
def test_auto_after_play_retries_score_and_never_calibrates_a_fallback(table, monkeypatch, missing):
    frames = _TableFrames(
        ("回合 4/14 我方 990 对方 1100", 10),
        *(("回合 4/14 对方 1100", 20) for _ in range(missing)),
        ("回合 4/14 我方 1040 对方 1100", 30),
    )
    records, calibrated = [], []
    original = runner.recommend_action

    def inspect(cards, tracker, state, **kw):
        records.append((state.my_score, state.score_read))
        return original(cards, tracker, state, **kw) if len(records) <= 2 else original([])

    monkeypatch.setattr(runner, "recommend_action", inspect)
    monkeypatch.setattr(runner, "_select_and_verify_cards", lambda *a, **kw: True)
    monkeypatch.setattr(runner.ScoreCalibrator, "record", lambda _, kind, raw, delta: calibrated.append(delta))
    ctx = BotContext(frames, ocr=frames, input_backend=DryRunInput(), dry_run=True)
    monkeypatch.setattr(ctx, "sleep", lambda _: None)
    monkeypatch.setattr(ctx, "click_norm", lambda *a, **kw: None)
    with pytest.raises(StopRequested, match="最大步数"):
        runner.run_redvine(ctx, runner.RedvineConfig(character_index=1), max_steps=missing + 2, single_step=False)
    assert records == [(990, True)] + ([(990, False)] if missing == 3 else []) + [(1040, True)]
    assert calibrated == ([] if missing == 3 else [50])


@pytest.mark.parametrize("boundary", ["stage_select", "result_claim", "character_select", "shop", "difficulty"])
def test_advisor_never_carries_points_over_a_run_boundary(table, monkeypatch, boundary):
    session = runner.RedvineAdvisorSession(character_index=1, difficulty=1)
    session._ocr = frames = _TableFrames(("回合 1/14 我方 990 对方 1100", 10), ("回合 1/14 对方 1100", 20))
    assert session.analyze_frame(frames.grab().image).score_text == "990/1100"
    if boundary == "difficulty":
        session.difficulty = 2
    else:
        with monkeypatch.context() as patch:
            patch.setattr(runner, "detect_redvine_page", lambda *a, **kw: RedvinePageResult(boundary, "离线测试"))
            session.analyze_frame(np.full((90, 160, 3), 15, dtype=np.uint8))
    assert session.analyze_frame(frames.grab().image).score_text == "0/1100"


@pytest.mark.parametrize("inf,wax,expected", [
    ("1 / 4", "0／2", (1, 4, 0, 2)),
    ("知情者 0/6", "印章 2/2", (0, 6, 2, 2)),
    ("", "0/2", (2, 4, 0, 2)),
    ("1/4", "", (1, 4, 1, 2)),
    ("回合 1/8", "4/2", None),
])
def test_table_and_shop_slot_fractions_preserve_partial_reads(inf, wax, expected):
    class Reader:
        def read(self, image, *, roi, **kw):
            if roi in (REDVINE_ROIS["shop_informants"], REDVINE_ROIS["hud_informants"]):
                text = inf
            elif roi in (REDVINE_ROIS["shop_wax"], REDVINE_ROIS["hud_wax"]):
                text = wax
            else:
                return []
            return [OcrBox(text, 1.0, ((0, 0),) * 4)]

    fallback = (2, 4, 1, 2)
    assert parse_shop_slots(None, Reader(), fallback=fallback) == expected
    state = TableState(character_index=5, informants_used=2, informants_cap=4, wax_used=1)
    parse_table_hud(None, Reader(), base_state=state, read_speed=False)
    assert (state.informants_used, state.informants_cap, state.wax_used, state.wax_cap) == (expected or fallback)
