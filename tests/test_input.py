from __future__ import annotations

import pytest

from svhp.input import DryRunInput, key_to_vk, make_key_lparams, make_lparam


def test_key_to_vk_mapping():
    assert key_to_vk("enter") == 0x0D
    assert key_to_vk("F8") == 0x77
    assert key_to_vk("a") == ord("A")
    assert key_to_vk("5") == ord("5")
    with pytest.raises(ValueError):
        key_to_vk("UNKNOWN_KEY")


def test_post_message_param_helpers():
    assert make_lparam(100, 200) == ((200 << 16) | 100)
    down, up = make_key_lparams(0x01)  # ESC scan code
    assert down == 0x00010001
    assert up == (0x00010001 | (1 << 30) | (1 << 31))


def test_dry_run_input_records_without_side_effects():
    inp = DryRunInput()
    inp.click(100, 200, button="left")
    inp.click(120, 220, button="middle")
    inp.drag(10, 20, 30, 40)
    inp.scroll(50, 60, -3)
    inp.press("esc")
    inp.move_rel(180, 0)
    inp.key_down("w")
    inp.key_up("w")
    assert [a["kind"] for a in inp.actions] == ["click", "click", "drag", "scroll", "press", "move_rel", "key_down", "key_up"]
    assert inp.actions[1]["button"] == "middle"
    assert inp.actions[-1]["key"] == "W"


def test_plan_human_move_path_smooth_and_zero_delay_in_place():
    from svhp.input import plan_human_move_path

    # 原地连续攻击（<=3px）：零延迟单步直达，不拖慢战斗攻速
    pts_near, step_near = plan_human_move_path(960, 540, 961, 540)
    assert pts_near == [(961, 540)]
    assert step_near == 0.0

    # 跨屏 UI 点击：拆分为平滑多步轨迹，终点绝对精准落点，总时长在类人合理区间内
    pts_far, step_far = plan_human_move_path(120, 180, 1280, 900)
    assert len(pts_far) >= 10
    assert pts_far[-1] == (1280, 900)
    total_s = len(pts_far) * step_far
    assert 0.14 <= total_s <= 0.35
