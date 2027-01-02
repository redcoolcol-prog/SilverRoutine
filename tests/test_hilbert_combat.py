"""旅馆角色扩展接口回归。所有按键均由 DryRunInput 收集。"""

from types import SimpleNamespace

import numpy as np
import pytest

from svhp.activities.hilbert import runner
from svhp.activities.hilbert.combat import COMBAT_PRESETS, CombatActions, Rotation, create_rotation
from svhp.activities.hilbert.combat.detective import DetectiveRotation
from svhp.activities.hilbert.config import COMBAT_PRESET_OPTIONS, VALID_COMBAT_PRESETS, HilbertConfig
from svhp.activities.hilbert.replay import CombatTrace
from svhp.activities.hilbert.vision import PageStatus
from svhp.capture import CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext
from svhp.input import DryRunInput


def _context():
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame = CapturedFrame(
        image=image, client_image=image, transform=CanvasTransform.identity(1920, 1080), source="test",
    )
    time = [0.0]
    return BotContext(
        SimpleNamespace(grab=lambda: frame),
        ocr=SimpleNamespace(read=lambda *a, **kw: []),
        input_backend=DryRunInput(),
        dry_run=False,
        stop_check=lambda: False,
        clock_fn=lambda: time[0],
        sleep_fn=lambda delay: time.__setitem__(0, time[0] + delay),
    )


def test_registered_presets_roundtrip_and_get_fresh_instances():
    assert tuple(COMBAT_PRESETS) == VALID_COMBAT_PRESETS
    assert dict(COMBAT_PRESET_OPTIONS) == {key: role.label for key, role in COMBAT_PRESETS.items()}
    for key, role in COMBAT_PRESETS.items():
        assert HilbertConfig.from_dict({"combat_preset": key}).combat_preset == key
        first = create_rotation(key)
        assert isinstance(first, role)
        assert first is not create_rotation(key)


def test_cards_follow_run_while_combos_reset_per_fight(monkeypatch):
    pages = iter(["card_select", "combat", "combat", "result_summary", "combat"])
    monkeypatch.setattr(runner, "detect_hilbert_page", lambda *a, **kw: PageStatus(next(pages), "", ("礼宾卡选择",)))
    monkeypatch.setattr(runner, "read_card_offer_texts", lambda *a, **kw: ["猎狼时节", "猎鹿时节", ""])
    monkeypatch.setattr(runner, "_handle_result_summary", lambda *a, **kw: "retry")
    seen = []

    def fight(ctx, cfg, layout, *, selected_cards, **kwargs):
        rotation = create_rotation(cfg.combat_preset, selected_cards)
        assert isinstance(rotation, DetectiveRotation)
        seen.append((rotation.card, rotation.burst_index))
        rotation.burst_index = 2

    monkeypatch.setattr(runner, "_run_hilbert_combat", fight)
    cfg = HilbertConfig(start_mode="in_game", combat_preset="detective", card_strategy="first", max_rounds=2)
    runner.run_hilbert(_context(), cfg, max_loops=5)
    assert seen == [("猎狼时节", 0), ("猎狼时节", 0), (None, 0)]


@pytest.mark.parametrize(("prompt", "counter"), [("dodge", "SHIFT"), ("parry", "right")])
@pytest.mark.parametrize("action", ["skill", "heavy", "dash"])
def test_defend_releases_before_counter_and_cancels_combo(monkeypatch, prompt, counter, action):
    class SampleRotation(Rotation):
        def step(self, combat):
            if action == "skill":
                combat.skill(hold=0.5)
            elif action == "heavy":
                combat.heavy(0.5)
            else:
                combat.advance(0.5, dash=True)
            combat.ultimate(after=0.1)

    monkeypatch.setattr("svhp.activities.hilbert.combat.actions.detect_hilbert_defend_prompt", lambda *a: prompt)
    ctx = _context()
    trace = CombatTrace(1, None, "sample", 0.0)
    combat = CombatActions(ctx, auto_defend=True, trace=trace)
    combat.run_combo(SampleRotation())
    actions = ctx.input.actions
    assert [a["kind"] for a in actions[:-2]] == {
        "skill": ["key_down", "key_up"],
        "heavy": ["mouse_down", "mouse_up"],
        "dash": ["key_down", "press", "key_up"],
    }[action]
    assert actions[-2].get("key", actions[-2].get("button")) == counter
    assert actions[-1]["button"] == "left"
    assert trace.parries + trace.dodges == 1
    assert trace.e_casts == int(action == "skill")
    assert trace.q_casts == 0 and combat.last_q is None
