"""侦探主控的合成 HUD、连招与急停回归。"""

from types import SimpleNamespace

import numpy as np
import pytest

from svhp.activities.hilbert import runner
from svhp.activities.hilbert.config import COMBAT_PRESET_OPTIONS, HilbertConfig
from svhp.activities.hilbert.combat import CombatActions
from svhp.activities.hilbert.combat.detective import (
    DetectiveHud,
    DetectiveRotation,
    detective_card_from_text,
    read_detective_hud,
)
from svhp.activities.hilbert.profiles import resolve_build_profile
from svhp.activities.hilbert.vision import DEFAULT_LAYOUT, PageStatus, choose_best_card_index
from svhp.capture import CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, StopRequested
from svhp.input import DryRunInput


def _hud(ammo=3, *, full=False):
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for i in range(6):
        x = 811 + 18 * i
        image[963:970, x - 3:x + 4] = (245, 243, 235) if i < ammo else (46, 23, 26)
    image[981:988, 800:1124] = (25, 16, 18)
    image[981:988, 800:1124 if full else 1096] = (247, 225, 230)
    return image


@pytest.mark.parametrize("ammo", range(7))
def test_detective_hud(ammo):
    frame = _hud(ammo)
    assert read_detective_hud(frame) == DetectiveHud(ammo, False)
    # 右侧光斑亮起但中间有缺口，势能仍未满。
    frame[981:988, 1110:1120] = (255, 231, 240)
    assert read_detective_hud(frame) == DetectiveHud(ammo, False)
    assert read_detective_hud(_hud(ammo, full=True)) == DetectiveHud(ammo, True)


def test_ignore_cooldown_text_and_transition():
    frame = _hud()
    frame[970:980, 1731:1769] = 255
    assert not read_detective_hud(frame).q_ready
    frame[956:995, 1740:1750] = 255
    assert read_detective_hud(frame).q_ready
    frame[963:970, 826:833] = (46, 23, 26)
    assert read_detective_hud(frame) is None
    assert read_detective_hud(np.full_like(frame, 255)) is None
    assert read_detective_hud(frame[:540]) is None


def test_ammo_and_charge_gate_each_input():
    cycle = DetectiveRotation()
    assert [cycle.choose(DetectiveHud(n, False), i, None) for i, n in enumerate((3, 2, 1, 1))] == [
        "E", "E", "A", "E",
    ]
    assert cycle.choose(DetectiveHud(0, False), 4, None) == "advance"
    assert cycle.choose(DetectiveHud(2, False), 4.5, None) == "A"
    assert cycle.choose(DetectiveHud(3, False), 5, None) == "E"
    assert cycle.choose(DetectiveHud(0, True), 6, None) == "hold"
    assert cycle.choose(DetectiveHud(0, True), 7, None) != "hold"
    assert cycle.choose(None, 8, None) == "A"
    assert cycle.choose(DetectiveHud(1, False, True), 9, None) == "Q"
    assert cycle.choose(DetectiveHud(1, False, True), 10, 9) != "Q"


def test_detective_card_rotations():
    wolf = detective_card_from_text("侦探在10秒 内未释放蓄力射击时")
    deer = detective_card_from_text("猎 鹿 时节")
    assert wolf == "猎狼时节" and deer == "猎鹿时节"
    assert detective_card_from_text("蓄力射击") is None
    assert DetectiveRotation(wolf).choose(DetectiveHud(5, True), 0, None) == "E"
    assert DetectiveRotation(deer).choose(DetectiveHud(1, True), 0, None) == "E"
    assert DetectiveRotation().choose(DetectiveHud(5, True), 0, None) == "hold"


def test_detective_preset_profile_and_rarity():
    cfg = HilbertConfig.from_dict(HilbertConfig(combat_preset="detective").to_dict())
    assert cfg.combat_preset in dict(COMBAT_PRESET_OPTIONS)
    profile = resolve_build_profile(cfg.build_profile, combat_preset=cfg.combat_preset)
    assert profile.id == "detective"
    frame = _hud()
    for x in DEFAULT_LAYOUT.card_centers_x:
        frame[220:440, x - 120:x + 120] = (200, 120, 60)
    texts = ["普通攻击", "猎狼时节 侦探绝技伤害降低50%，技能伤害提升400%", "治疗量"]
    assert choose_best_card_index(frame, "礼宾卡选择", offer_texts=texts, build_profile=profile) == 1
    x = DEFAULT_LAYOUT.card_centers_x[0]
    frame[220:440, x - 120:x + 120] = (60, 200, 240)
    assert choose_best_card_index(frame, "礼宾卡选择", offer_texts=texts, build_profile=profile) == 0


def test_stop_releases_detective_charge():
    backend = DryRunInput()
    ctx = BotContext(
        object(), ocr=object(), input_backend=backend, dry_run=False,
        stop_check=lambda: bool(backend.actions),
    )
    with pytest.raises(StopRequested):
        CombatActions(ctx, auto_defend=True).skill(hold=0.42)
    assert backend.actions == [{"kind": "key_down", "key": "E"}, {"kind": "key_up", "key": "E"}]


@pytest.mark.parametrize(("picked", "expected"), [("猎狼时节", "press"), ("普通礼宾卡", "key_down")])
def test_only_selected_card_controls_next_combat(monkeypatch, picked, expected):
    """相同的满势能画面，选到猎狼才禁用蓄力。另一槽的猎鹿不应生效。"""
    image = _hud(5, full=True)
    frame = CapturedFrame(
        image=image, client_image=image, transform=CanvasTransform.identity(1920, 1080), source="test",
    )
    pages = iter([
        PageStatus("card_select", "", ("礼宾卡选择",)),
        PageStatus("combat", ""),
        PageStatus("combat", ""),
    ])
    monkeypatch.setattr(runner, "detect_hilbert_page", lambda *a, **kw: next(pages))
    monkeypatch.setattr(runner, "read_card_offer_texts", lambda *a, **kw: [picked, "猎鹿时节", ""])
    backend = DryRunInput()
    ctx = BotContext(
        SimpleNamespace(grab=lambda: frame), ocr=SimpleNamespace(read=lambda *a, **kw: []),
        input_backend=backend, dry_run=True, stop_check=lambda: False,
    )
    cfg = HilbertConfig(start_mode="in_game", combat_preset="detective", card_strategy="first")
    runner.run_hilbert(ctx, cfg, max_loops=2)
    keys = [a["kind"] for a in backend.actions if a.get("key") == "E"]
    assert keys == (["press"] if expected == "press" else ["key_down", "key_up"])
