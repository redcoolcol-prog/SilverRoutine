from __future__ import annotations

import numpy as np

from svhp.capture import CapturedFrame
from svhp.coords import CanvasTransform
from svhp.engine import BotContext, TaskTimeoutError, list_tasks
from svhp.input import DryRunInput
from svhp.tasks.nav import ROI_HUD_KEYS
from svhp.tasks.stamina import (
    ROI_COMBAT_HINTS,
    ROI_COMBAT_OBJ,
    ROI_DEFEND_PROMPT,
    ROI_HOURGLASS_BANNER,
    ROI_HUB_STAMINA,
    ROI_INTERACT,
    ROI_LEFT_CATS,
    ROI_MAP_TP,
    ROI_POPUP_BODY,
    ROI_POPUP_CONFIRM,
    ROI_POPUP_STAMINA,
    ROI_PREP_CARDS,
    ROI_RESULT_BTNS,
    ROI_RESULT_TITLE,
    ROI_REWARD_MARKER,
    ROI_STAGE_ENTER,
    ROI_STAGE_STAMINA,
    STAMINA_TARGETS,
    _run_combat_loop,
    _wait_stage_enter_with_retry,
    _walk_to_hourglass_and_open,
    _walk_to_reward_and_open,
    find_defend_prompt,
    find_reward_marker,
    inspect_multiplier_popup,
    parse_combat_progress,
    parse_stamina,
    run_stamina_target,
)
from svhp.vision import OcrBox


class _DummySource:
    def __init__(self) -> None:
        self._img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def grab(self) -> CapturedFrame:
        return CapturedFrame(self._img, self._img, CanvasTransform((0, 0), (1920, 1080)), "fake")


def _fast_clock():
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))

    return _sleep, (lambda: now[0])


def _box(text: str, cx: int, cy: int, conf: float = 0.99) -> OcrBox:
    return OcrBox(text, conf, ((cx - 30, cy - 12), (cx + 30, cy - 12), (cx + 30, cy + 12), (cx - 30, cy + 12)))


def test_stamina_registered_and_parsers():
    assert "stamina" in {t.id for t in list_tasks()}
    assert parse_stamina([_box("240/240", 1632, 61)]) == (240, 240)
    assert parse_stamina([_box("45 / 240", 1632, 61)]) == (45, 240)
    assert parse_stamina([_box("无关文本", 100, 100)]) is None

    # 只认短距 (<60m)，忽略远处主线 957m
    class _MarkerOcr:
        def read(self, _img, *, roi=None):
            return [_box("957m", 350, 300), _box("15m", 1332, 385)]

    assert find_reward_marker(np.zeros((1080, 1920, 3), dtype=np.uint8), _MarkerOcr()) == (15, 1332, 385)


def test_multiplier_popup_blocks_refill_prompt():
    class _RefillOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_POPUP_BODY:
                return [_box("精力不足，是否补充精力", 960, 480)]
            return []

    status, st, btn = inspect_multiplier_popup(np.zeros((1080, 1920, 3), dtype=np.uint8), _RefillOcr())
    assert status == "refill_blocked" and st is None and btn is None


def test_find_map_teleport_button_supports_go_with_track():
    from svhp.tasks.stamina import _find_map_teleport_button, _is_map_go_without_fast_travel

    class _MapOcr:
        def __init__(self, boxes):
            self._boxes = boxes

        def read(self, _img, *, roi=None):
            return self._boxes if roi == ROI_MAP_TP else []

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert _find_map_teleport_button(img, _MapOcr([_box("快速移动", 1600, 980)])).label == "快速移动"
    # 仅显示「前往 + 追踪」时不得当作「快速移动」误点
    go_track = _MapOcr([_box("前往", 1491, 988), _box("追踪", 1753, 988)])
    assert _find_map_teleport_button(img, go_track) is None
    assert _is_map_go_without_fast_travel(img, go_track) is True
    # 若同时存在「快速移动」或缺少「追踪」，则不判定为未解锁
    both = _MapOcr([_box("快速移动", 1600, 980), _box("前往", 1491, 988), _box("追踪", 1753, 988)])
    assert _is_map_go_without_fast_travel(img, both) is False
    assert _is_map_go_without_fast_travel(img, _MapOcr([_box("前往", 1491, 988)])) is False


def test_stamina_full_two_round_loop_90_to_0():
    """模拟 90 精力：第 1 轮打完寻光团选 x2(-60) 点「再来一次」，第 2 轮剩 30 选 x1(-30) 点「退出历练」。"""

    class _SimOcr:
        def __init__(self) -> None:
            self.state = "lilian"
            self.stamina = 90
            self.combat_ticks = 0

        def read(self, _img, *, roi=None):
            if self.state == "lilian":
                if roi == ROI_HUB_STAMINA:
                    return [_box(f"{self.stamina}/240", 1632, 61)]
                if roi == ROI_LEFT_CATS:
                    return [_box("日常筹备", 350, 422)]
                if roi == ROI_PREP_CARDS:
                    return [_box("实战锻炼", 848, 325)]
                if roi == STAMINA_TARGETS[0].card_roi:
                    return [_box("前往", 870, 460)]
            elif self.state == "map" and roi == ROI_MAP_TP:
                return [_box("快速移动", 1626, 988)]
            elif self.state == "landed_hud":
                if roi == ROI_HUD_KEYS:
                    return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
                if roi == ROI_HOURGLASS_BANNER:
                    # 实测越肩视角传送落地沙漏标识偏左 x≈0.385（739px）
                    return [_box("实战锻炼", 739, 297), _box("日常筹备", 739, 332)]
            elif self.state == "hourglass" and roi == ROI_INTERACT:
                return [_box("开启历练", 1102, 564)]
            elif self.state == "stage":
                if roi == ROI_STAGE_STAMINA:
                    return [_box(f"{self.stamina}/240", 1688, 60)]
                if roi == ROI_STAGE_ENTER:
                    return [_box("进入历练", 1670, 987)]
            elif self.state == "combat" and roi == ROI_COMBAT_OBJ:
                return [_box("击败所有敌人：0/10", 172, 269)]
            elif self.state == "post_far" and roi == ROI_REWARD_MARKER:
                return [_box("15m", 1332, 385)]
            elif self.state == "post_near" and roi == ROI_INTERACT:
                return [_box("领取奖励", 1102, 563)]
            elif self.state == "popup":
                if roi == ROI_POPUP_STAMINA:
                    return [_box(f"{self.stamina}/240", 1801, 59)]
                if roi == ROI_POPUP_BODY:
                    return [
                        _box("可消耗精力领取对应奖励", 772, 374),
                        _box("消耗x30获取奖励", 804, 479),
                        _box("消耗x60获取2倍奖励", 822, 614),
                    ]
                if roi == ROI_POPUP_CONFIRM:
                    return [_box("领取奖励", 1132, 762)]
            elif self.state == "result":
                if roi == ROI_RESULT_TITLE:
                    return [_box("历练成功", 961, 240)]
                if roi == ROI_RESULT_BTNS:
                    return [_box("退出历练", 706, 988), _box("再来一次", 1214, 988)]
            elif self.state == "hud" and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            return []

    ocr = _SimOcr()

    class _SimInput(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if ocr.state == "lilian" and 800 <= x <= 940:
                ocr.state = "map"
            elif ocr.state == "map" and x >= 1500:
                ocr.state = "landed_hud"
            elif ocr.state == "stage" and x >= 1500:
                ocr.state = "combat"
                ocr.combat_ticks = 0
            elif ocr.state == "combat" and button == "left":
                ocr.combat_ticks += 1
                if ocr.combat_ticks >= 5:
                    ocr.state = "post_far"
            elif ocr.state == "popup" and x >= 1050:
                ocr.stamina -= 60 if ocr.stamina >= 60 else 30
                ocr.state = "result"
            elif ocr.state == "result":
                if x >= 1100:
                    ocr.state = "combat"
                    ocr.combat_ticks = 0
                elif x <= 800:
                    ocr.state = "hud"

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            k = key.upper()
            if k == "F" and ocr.state == "hourglass":
                ocr.state = "stage"
            elif k == "F" and ocr.state == "post_near":
                ocr.state = "popup"

        def key_down(self, key: str) -> None:
            super().key_down(key)
            if key.upper() == "W" and ocr.state == "landed_hud":
                ocr.state = "hourglass"
            elif key.upper() == "W" and ocr.state == "post_far":
                ocr.state = "post_near"

    inp = _SimInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = run_stamina_target(ctx, "实战锻炼")
    assert "共 2 轮" in msg and "消耗精力约 90" in msg
    assert ocr.state == "hud"
    # 落地到按 F 之前应先短步 W，且越肩视角偏左 (0.385) 不应触发甩镜头 move_rel
    first_f_idx = next(i for i, a in enumerate(inp.actions) if a["kind"] == "press" and a["key"] == "F")
    approach_actions = inp.actions[:first_f_idx]
    assert any(a["kind"] == "key_down" and a["key"] == "W" for a in approach_actions)
    assert not any(a["kind"] == "move_rel" for a in approach_actions)
    assert any(a["kind"] == "move_rel" and a["dx"] > 0 for a in inp.actions)
    assert any(a["kind"] == "click" and a["button"] == "middle" for a in inp.actions)


def test_walk_to_hourglass_turns_when_off_center_and_retries_f():
    """标识偏出前方宽带时应微调镜头再短步 W；首次按 F 仍停留在 hud 时应补按一次 F。"""

    class _Ocr:
        def __init__(self) -> None:
            self.state = "off_center"
            self.f_count = 0

        def read(self, _img, *, roi=None):
            if self.state == "off_center":
                if roi == ROI_HUD_KEYS:
                    return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
                if roi == ROI_HOURGLASS_BANNER:
                    # 明显偏右 x=0.80 -> 1536px
                    return [_box("动机分析", 1536, 300)]
            elif self.state == "hourglass":
                if roi == ROI_HUD_KEYS:
                    return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
                if roi == ROI_INTERACT:
                    return [_box("开启历练", 1102, 564)]
            elif self.state == "stage" and roi == ROI_STAGE_ENTER:
                return [_box("进入历练", 1670, 987)]
            return []

    ocr = _Ocr()

    class _Inp(DryRunInput):
        def move_rel(self, dx: int, dy: int = 0) -> None:
            super().move_rel(dx, dy)
            assert dx > 0  # 目标偏右，应右转拉回

        def key_down(self, key: str) -> None:
            super().key_down(key)
            if key.upper() == "W" and ocr.state == "off_center":
                ocr.state = "hourglass"

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "F":
                ocr.f_count += 1
                # 第 1 次 F 被吞，第 2 次补按才进入选阶页
                if ocr.f_count >= 2:
                    ocr.state = "stage"

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    _walk_to_hourglass_and_open(ctx, STAMINA_TARGETS[1])
    _, btn = _wait_stage_enter_with_retry(ctx, timeout_s=8.0, retry_after_s=1.5)
    assert btn is not None and btn.label == "进入历练"
    assert ocr.f_count == 2
    assert any(a["kind"] == "move_rel" and a["dx"] > 0 for a in inp.actions)
    assert any(a["kind"] == "key_down" and a["key"] == "W" for a in inp.actions)


def test_walk_to_hourglass_scan_timeout():
    """视野内持续找不到沙漏标识时应受限扫描并安全超时。"""

    class _EmptyBannerOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            return []

    inp = DryRunInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_EmptyBannerOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    try:
        _walk_to_hourglass_and_open(ctx, STAMINA_TARGETS[0], max_scan_turns=3)
    except TaskTimeoutError as exc:
        assert "扫描" in str(exc)
    else:
        raise AssertionError("预期应抛出 TaskTimeoutError")
    assert sum(1 for a in inp.actions if a["kind"] == "move_rel") == 3


def test_parse_combat_progress_and_ignores_marker_while_fighting():
    assert parse_combat_progress([_box("击败所有敌人：3/10", 172, 269)]) == (3, 10)
    assert parse_combat_progress([_box("击败所有敌人：10/10", 172, 269)]) == (10, 10)
    assert parse_combat_progress([_box("无关文本", 172, 269)]) is None


def test_combat_loop_survives_q_cutscene_hidden_hud():
    """释放 Q 终结技后战斗 HUD 短暂隐藏（动画演出期）不应误判离战，恢复后应继续切到 2 号位。"""

    class _Ocr:
        def __init__(self) -> None:
            self.state = "combat"
            self.hidden_until = 0.0
            self.q_fired = 0

        def read(self, _img, *, roi=None):
            if self.state == "cutscene":
                if c_fn() >= self.hidden_until:
                    self.state = "combat"
                else:
                    return []
            if self.state == "combat":
                if roi == ROI_COMBAT_OBJ:
                    return [_box("击败所有敌人：2/10", 172, 269)]
                if roi == ROI_REWARD_MARKER:
                    # 战斗中即使存在短距标记也不得误判结束
                    return [_box("15m", 1332, 385)]
            elif self.state == "done" and roi == ROI_COMBAT_OBJ:
                return [_box("击败所有敌人：10/10", 172, 269)]
            return []

    ocr = _Ocr()
    s_fn, c_fn = _fast_clock()

    class _Inp(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "Q":
                ocr.q_fired += 1
                if ocr.q_fired == 1:
                    # 模拟 1 号位开 Q 后 4.5s 全屏特写隐藏 HUD
                    ocr.state = "cutscene"
                    ocr.hidden_until = c_fn() + 4.5
                elif ocr.q_fired >= 2:
                    # 第 2 位角色开 Q 后战斗真正完成
                    ocr.state = "done"

    from svhp.tasks.stamina import CombatConfig

    inp = _Inp()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    _run_combat_loop(
        ctx,
        q_grace_s=6.0,
        min_non_combat_s=10.0,
        min_non_combat_streak=4,
        combat_config=CombatConfig(mode="rotation"),
    )
    pressed_slots = [a["key"] for a in inp.actions if a["kind"] == "press" and a["key"] in ("1", "2", "3", "4")]
    assert pressed_slots == ["1", "2"]
    assert ocr.q_fired == 2


def test_walk_to_reward_returns_combat_when_enemies_remain():
    """寻光团途中若重新检测到战斗 HUD，应立即返回 'combat' 以便续战而非干等 35s 超时。"""

    class _BackToCombatOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_COMBAT_OBJ:
                return [_box("击败所有敌人：4/10", 172, 269)]
            return []

    inp = DryRunInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_BackToCombatOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert _walk_to_reward_and_open(ctx, timeout_s=10.0) == "combat"
    assert inp.actions == []


def test_walk_to_reward_blind_push_when_close_marker_disappears():
    """靠近光团（如 6m）后光效遮挡导致数字消失时，应先直行短步避免甩飞正对的光团。"""

    class _CloseOcr:
        def __init__(self) -> None:
            self.stage = 0

        def read(self, _img, *, roi=None):
            if self.stage == 0 and roi == ROI_REWARD_MARKER:
                return [_box("6m", 1094, 385)]  # 偏移约 0.07（不转镜头）
            if self.stage >= 2 and roi == ROI_INTERACT:
                return [_box("领取奖励", 1102, 564)]
            return []

    ocr = _CloseOcr()

    class _Inp(DryRunInput):
        def key_down(self, key: str) -> None:
            super().key_down(key)
            if key.upper() == "W":
                ocr.stage += 1

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert _walk_to_reward_and_open(ctx, timeout_s=20.0) == "opened"
    assert not any(a["kind"] == "move_rel" for a in inp.actions)
    assert sum(1 for a in inp.actions if a["kind"] == "key_down" and a["key"] == "W") == 2
    assert any(a["kind"] == "press" and a["key"] == "F" for a in inp.actions)


def test_combat_config_main_carry_with_sub_q_rotation():
    """主C站场 + 队友放Q：应先切主C输出，到间隔后切队友放 E/Q 再立刻切回主C。"""
    from svhp.tasks.stamina import CombatConfig, normalize_combat_config

    cfg = normalize_combat_config({"mode": "main_carry", "main_slot": 3, "sub_q_slots": [1, 2, 3, 4], "sub_q_interval_s": 2.0})
    assert cfg.sub_q_slots == (1, 2, 4)

    class _Ocr:
        def __init__(self) -> None:
            self.done = False

        def read(self, _img, *, roi=None):
            if roi == ROI_COMBAT_OBJ:
                return [_box("击败所有敌人：10/10" if self.done else "击败所有敌人：1/10", 172, 269)]
            return []

    ocr = _Ocr()
    s_fn, c_fn = _fast_clock()
    q_count = [0]

    class _Inp(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "Q":
                q_count[0] += 1
                if q_count[0] >= 1:
                    ocr.done = True

    inp = _Inp()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    _run_combat_loop(ctx, combat_config=cfg)
    slots = [a["key"] for a in inp.actions if a["kind"] == "press" and a["key"] in ("1", "2", "3", "4")]
    assert slots == ["3", "1", "3"]  # 先主C(3)，到间隔切队友(1)放 E/Q 后立刻切回主C(3)
    assert isinstance(cfg, CombatConfig)


def _synth_reward_glow_frame(cx: int, cy: int, *, halo_bgr=(245, 130, 150), rx: int = 44, ry: int = 18) -> np.ndarray:
    import cv2

    img = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    cv2.ellipse(img, (cx, cy), (rx * 2, ry * 2), 0, 0, 360, halo_bgr, -1)
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (255, 255, 255), -1)
    return img


def test_find_reward_glow_detects_blue_violet_ring_and_rejects_noise():
    from svhp.tasks.stamina import find_reward_glow

    pos = _synth_reward_glow_frame(1280, 420)
    hit = find_reward_glow(pos)
    assert hit is not None
    est_dist, cx, cy, area = hit
    assert abs(cx - 1280) <= 5 and abs(cy - 420) <= 5
    assert est_dist in (4, 9, 16) and area >= 120

    # 暖黄路灯光晕不得误检为奖励光团
    lamp = _synth_reward_glow_frame(1280, 420, halo_bgr=(60, 190, 240))
    assert find_reward_glow(lamp) is None

    # 空图不得误检
    assert find_reward_glow(np.zeros((1080, 1920, 3), dtype=np.uint8)) is None


def test_walk_to_reward_uses_glow_fallback_without_ocr_distance():
    """无 OCR 距离数字时，必须先通过闭环 move_rel 将发光环转到画面中央，再按 W 前进直至「领取奖励」。"""

    class _GlowSource:
        def __init__(self) -> None:
            self.cx = 1600  # 初始偏右 x≈0.83（偏移 +0.33）
            self.near = False

        def grab(self) -> CapturedFrame:
            img = np.zeros((1080, 1920, 3), dtype=np.uint8) if self.near else _synth_reward_glow_frame(self.cx, 420)
            return CapturedFrame(img, img, CanvasTransform((0, 0), (1920, 1080)), "fake")

    src = _GlowSource()

    class _NoDistOcr:
        def read(self, _img, *, roi=None):
            if src.near and roi == ROI_INTERACT:
                return [_box("领取奖励", 1102, 564)]
            return []

    class _Inp(DryRunInput):
        def move_rel(self, dx: int, dy: int = 0) -> None:
            super().move_rel(dx, dy)
            # 模拟右转视角后，画面中光团向左移动
            src.cx = max(200, min(1720, src.cx - int(round(dx * 0.72))))

        def key_down(self, key: str) -> None:
            super().key_down(key)
            if key.upper() == "W":
                # 严格断言：首次迈步前进时，光团必须已经转入中心死区 |dx| <= 0.14
                assert abs((src.cx / 1920.0) - 0.50) <= 0.14, f"未居中就迈步前进: cx={src.cx}"
                src.near = True

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(src, ocr=_NoDistOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert _walk_to_reward_and_open(ctx, timeout_s=20.0) == "opened"
    first_w_idx = next(i for i, a in enumerate(inp.actions) if a["kind"] == "key_down" and a["key"] == "W")
    assert all(a["kind"] == "move_rel" and a["dx"] > 0 for a in inp.actions[:first_w_idx])
    assert any(a["kind"] == "press" and a["key"] == "F" for a in inp.actions)


def test_walk_to_reward_unstucks_when_frame_unchanged():
    """带纹理场景下前进后画面几乎未变化时，应自动判定被地形卡住并触发跳跃脱困。"""
    import cv2

    rng = np.random.default_rng(7)
    base = rng.integers(15, 70, size=(1080, 1920, 3), dtype=np.uint8)
    cv2.ellipse(base, (960, 420), (88, 36), 0, 0, 360, (245, 130, 150), -1)
    cv2.ellipse(base, (960, 420), (44, 18), 0, 0, 360, (255, 255, 255), -1)

    class _StuckSource:
        def __init__(self) -> None:
            self.freed = False

        def grab(self) -> CapturedFrame:
            return CapturedFrame(base, base, CanvasTransform((0, 0), (1920, 1080)), "fake")

    src = _StuckSource()

    class _Ocr:
        def read(self, _img, *, roi=None):
            if src.freed and roi == ROI_INTERACT:
                return [_box("领取奖励", 1102, 564)]
            return []

    class _Inp(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "SPACE":
                src.freed = True

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(src, ocr=_Ocr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert _walk_to_reward_and_open(ctx, timeout_s=20.0) == "opened"
    assert any(a["kind"] == "press" and a["key"] == "SPACE" for a in inp.actions)
    assert any(a["kind"] == "press" and a["key"] == "F" for a in inp.actions)


def test_claim_waits_for_result_buttons_before_deciding():
    """结算页标题先出现而按钮尚未淡入时，应继续等待直至按钮出现，避免误点兜底退出。"""
    from svhp.tasks.stamina import _claim_and_step_next

    class _FadeInOcr:
        def __init__(self) -> None:
            self.state = "popup"
            self.res_ticks = 0

        def read(self, _img, *, roi=None):
            if self.state == "popup":
                if roi == ROI_POPUP_STAMINA:
                    return [_box("103/240", 1801, 59)]
                if roi == ROI_POPUP_BODY:
                    return [_box("消耗x60获取2倍奖励", 822, 614)]
                if roi == ROI_POPUP_CONFIRM:
                    return [_box("领取奖励", 1132, 762)]
            elif self.state == "result":
                if roi == ROI_RESULT_TITLE:
                    return [_box("历练成功", 961, 240)]
                if roi == ROI_RESULT_BTNS:
                    self.res_ticks += 1
                    if self.res_ticks >= 3:
                        return [_box("退出历练", 706, 988), _box("再来一次", 1214, 988)]
            return []

    ocr = _FadeInOcr()

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if ocr.state == "popup" and x >= 1050:
                ocr.state = "result"

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    cont, spent, remain = _claim_and_step_next(ctx, 103, 1)
    assert cont is True and spent == 60 and remain == 43
    assert ocr.res_ticks >= 3
    assert any(a["kind"] == "click" and a["x"] >= 1150 and a["y"] >= 950 for a in inp.actions)


def test_find_defend_prompt_priority():
    class _Ocr:
        def __init__(self, lines):
            self._lines = lines

        def read(self, _img, *, roi=None):
            return self._lines if roi == ROI_DEFEND_PROMPT else []

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert find_defend_prompt(img, _Ocr([_box("化解", 960, 680)])) == "parry"
    assert find_defend_prompt(img, _Ocr([_box("闪避", 960, 680)])) == "dodge"
    assert find_defend_prompt(img, _Ocr([_box("化解", 960, 680), _box("闪避", 960, 640)])) == "dodge"
    assert find_defend_prompt(img, _Ocr([])) is None


def test_simplified_combat_mode_parry_dodge_and_no_manual_q():
    """简化模式应仅响应黄光化解(右键)、红光闪避(Shift)和左键连击，不手动按 1~4/E/Q。"""

    class _SimpOcr:
        def __init__(self) -> None:
            self.step = 0

        def read(self, _img, *, roi=None):
            if roi == ROI_COMBAT_HINTS:
                return [_box("简化模式", 1810, 510), _box("锁定", 1810, 550), _box("闪避", 1810, 635)]
            if roi == ROI_COMBAT_OBJ:
                return [_box("击败所有敌人：10/10" if self.step >= 3 else "击败所有敌人：5/10", 172, 269)]
            if roi == ROI_DEFEND_PROMPT:
                if self.step == 0:
                    return [_box("化解", 960, 680)]
                if self.step == 1:
                    return [_box("闪避", 960, 680)]
            return []

    ocr = _SimpOcr()

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if ocr.step == 0 and button == "right":
                ocr.step = 1
            elif ocr.step == 2 and button == "left":
                ocr.step = 3

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if ocr.step == 1 and key.upper() == "SHIFT":
                ocr.step = 2

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    _run_combat_loop(ctx)

    pressed_keys = [a["key"].upper() for a in inp.actions if a["kind"] == "press"]
    assert "SHIFT" in pressed_keys
    assert not any(k in pressed_keys for k in ("1", "2", "3", "4", "E", "Q"))
    assert any(a["kind"] == "click" and a["button"] == "right" for a in inp.actions)
    assert any(a["kind"] == "click" and a["button"] == "left" for a in inp.actions)


def test_stamina_skips_when_under_30():
    class _LowOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_HUB_STAMINA:
                return [_box("18/240", 1632, 61)]
            if roi == ROI_LEFT_CATS:
                return [_box("日常筹备", 350, 422)]
            return []

    inp = DryRunInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_LowOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = run_stamina_target(ctx, "资金筹集")
    assert "不足 30" in msg
    assert inp.actions == []


def test_stamina_queue_normalize_and_format():
    from svhp.tasks.stamina import StaminaPlanItem, format_stamina_queue, normalize_stamina_queue

    raw = [
        {"target": "实战锻炼", "rounds": 1},
        {"target": "不存在副本", "rounds": 2},
        {"target": "动机分析", "rounds": 0},
        {"target": "动机分析", "rounds": 2},
        StaminaPlanItem("资金筹集", 99),
    ]
    q = normalize_stamina_queue(raw)
    assert q == (
        StaminaPlanItem("实战锻炼", 1),
        StaminaPlanItem("动机分析", 2),
        StaminaPlanItem("资金筹集", 10),
    )
    assert format_stamina_queue(q) == "实战锻炼×1 → 动机分析×2 → 资金筹集×10"
    assert format_stamina_queue(()) == "未配置"


def test_stamina_queue_switches_targets_and_stops_under_30(monkeypatch):
    """验证排班跨副本切换、强制退出配额完成项、剩余精力 <30 提前终止队列。"""
    from svhp.tasks import stamina as st_mod
    from svhp.tasks.stamina import StaminaPlanItem, run_stamina_queue

    calls: list[tuple[str, int, bool]] = []
    reopens = [0]

    def _fake_core(_ctx, spec, _cfg, *, max_rounds=10, force_exit_on_cap=False):
        calls.append((spec.name, max_rounds, force_exit_on_cap))
        if spec.name == "实战锻炼":
            return 1, 60, 90, False
        if spec.name == "动机分析":
            # 刷完 1 轮剩 15（<30），应触发整个排班提前终止
            return 1, 60, 15, False
        return 1, 30, 0, False

    def _fake_reopen(_ctx):
        reopens[0] += 1

    monkeypatch.setattr(st_mod, "_run_stamina_target_core", _fake_core)
    monkeypatch.setattr(st_mod, "_reopen_todo_or_lilian", _fake_reopen)

    inp = DryRunInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=None, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = run_stamina_queue(
        ctx,
        [StaminaPlanItem("实战锻炼", 1), StaminaPlanItem("动机分析", 2), StaminaPlanItem("资金筹集", 1)],
    )
    assert calls == [("实战锻炼", 1, True), ("动机分析", 2, True)]
    assert reopens[0] == 1
    assert "实战锻炼1轮 / 动机分析1轮" in msg
    assert "消耗精力约 120" in msg
    assert "剩余约 15" in msg
    assert inp.actions == []


def test_stamina_queue_empty_falls_back_to_single_target(monkeypatch):
    from svhp.tasks import stamina as st_mod
    from svhp.tasks.stamina import run_stamina_queue

    hit: list[str] = []

    def _fake_single(_ctx, target_name, combat_config=None):
        hit.append(target_name)
        return "single-ok"

    monkeypatch.setattr(st_mod, "run_stamina_target", _fake_single)
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=None, input_backend=DryRunInput(), dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert run_stamina_queue(ctx, [], default_target="资金筹集") == "single-ok"
    assert hit == ["资金筹集"]


def test_stamina_queue_force_exit_on_quota_even_when_stamina_high():
    """配额已满且仍有剩余精力时，结算页必须点击「退出历练」而非「再来一次」。"""
    from svhp.tasks.stamina import _claim_and_step_next

    state = {"phase": "popup"}

    class _QuotaOcr:
        def read(self, _img, *, roi=None):
            if state["phase"] == "popup":
                if roi == ROI_POPUP_BODY:
                    return [_box("获取2倍奖励", 820, 615), _box("消耗精力", 960, 480)]
                if roi == ROI_POPUP_CONFIRM:
                    return [_box("领取奖励", 1180, 760)]
                if roi == ROI_POPUP_STAMINA:
                    return [_box("180/240", 1740, 60)]
            elif state["phase"] == "result":
                if roi == ROI_RESULT_TITLE:
                    return [_box("历练成功", 960, 240)]
                if roi == ROI_RESULT_BTNS:
                    return [_box("退出历练", 706, 988), _box("再来一次", 1214, 988)]
            return []

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["phase"] == "popup" and x > 1050 and y > 700:
                state["phase"] = "result"
            elif state["phase"] == "result" and x < 900:
                state["phase"] = "hud"

    class _HudWrapOcr(_QuotaOcr):
        def read(self, img, *, roi=None):
            if state["phase"] == "hud" and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            return super().read(img, roi=roi)

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_HudWrapOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    cont, spent, remain = _claim_and_step_next(ctx, 180, 1, force_exit=True)
    assert cont is False
    assert spent == 60
    assert remain == 120
    # 最后一次点击必须是左侧「退出历练」(x < 900)
    clicks = [a for a in inp.actions if a["kind"] == "click"]
    assert clicks[-1]["x"] < 900


def test_walk_to_reward_overshoot_backs_up_with_s_and_retries_f():
    """实机回归：走到光团旁因惯性走过头导致首次按 F 没弹窗且提示消失，应自动按 S 后退半步重新按 F 打开弹窗。"""
    state = {"phase": "overshot_after_first_f", "f_count": 0, "backed": False}

    class _OvershootOcr:
        def read(self, _img, *, roi=None):
            if state["phase"] == "popup":
                if roi == ROI_POPUP_BODY:
                    return [_box("获取2倍奖励", 820, 615), _box("消耗精力", 960, 480)]
                if roi == ROI_POPUP_CONFIRM:
                    return [_box("领取奖励", 1180, 760)]
                if roi == ROI_POPUP_STAMINA:
                    return [_box("120/240", 1740, 60)]
                return []
            if state["phase"] == "overshot_after_first_f":
                # 首次在交互区可见，按完第 1 次 F 后因惯性走过头交互提示消失
                if roi == ROI_INTERACT and state["f_count"] == 0:
                    return [_box("领取奖励", 1102, 564)]
                return []
            if state["phase"] == "back_in_range":
                if roi == ROI_INTERACT:
                    return [_box("领取奖励", 1102, 564)]
                return []
            return []

    class _Inp(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "F":
                state["f_count"] += 1
                if state["phase"] == "back_in_range":
                    state["phase"] = "popup"

        def key_up(self, key: str) -> None:
            super().key_up(key)
            if key.upper() == "S" and state["phase"] == "overshot_after_first_f":
                state["backed"] = True
                state["phase"] = "back_in_range"

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_OvershootOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert _walk_to_reward_and_open(ctx, timeout_s=20.0) == "opened"
    assert state["backed"] is True
    assert state["f_count"] == 2
    assert any(a["kind"] == "key_down" and a["key"].upper() == "S" for a in inp.actions)


def test_walk_to_reward_adaptive_turn_gain_and_brake_on_interact():
    """实机回归：低灵敏度下自适应放大转向增益快速居中，并在按住 W 期间检测到「领取奖励」瞬间急刹车按 F。"""
    # 模拟低灵敏度游戏：每 7000px 鼠标移动仅转 1.0 屏宽（与实机图2日志一致）
    sim = {"dx": 0.37, "dist": 18, "walk_ticks": 0, "opened": False}

    class _AdaptiveOcr:
        def read(self, _img, *, roi=None):
            if sim["opened"]:
                if roi == ROI_POPUP_BODY:
                    return [_box("获取2倍奖励", 820, 615), _box("消耗精力", 960, 480)]
                if roi == ROI_POPUP_CONFIRM:
                    return [_box("领取奖励", 1180, 760)]
                if roi == ROI_POPUP_STAMINA:
                    return [_box("120/240", 1740, 60)]
                return []
            # 按住 W 期间第 2 拍（仅走了 0.24s，远早于 1.40s）就出现「领取奖励」，应立刻急刹车
            if roi == ROI_INTERACT and sim["walk_ticks"] >= 2:
                return [_box("领取奖励", 1102, 564)]
            if roi == ROI_REWARD_MARKER:
                cx = int(round((0.50 + sim["dx"]) * 1920))
                return [_box(f"{sim['dist']}m", cx, 385)]
            return []

    class _Inp(DryRunInput):
        def __init__(self) -> None:
            super().__init__()
            self.w_down = False
            self.turn_events: list[int] = []

        def move_rel(self, dx: int, dy: int) -> None:
            super().move_rel(dx, dy)
            self.turn_events.append(dx)
            sim["dx"] -= dx / 7000.0

        def key_down(self, key: str) -> None:
            super().key_down(key)
            if key.upper() == "W":
                self.w_down = True

        def key_up(self, key: str) -> None:
            super().key_up(key)
            if key.upper() == "W":
                self.w_down = False

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "F" and sim["walk_ticks"] >= 2:
                sim["opened"] = True

    inp = _Inp()
    now = [0.0]

    def _sleep(dt: float) -> None:
        now[0] += max(0.0, float(dt))
        if inp.w_down:
            sim["walk_ticks"] += 1

    ctx = BotContext(_DummySource(), ocr=_AdaptiveOcr(), input_backend=inp, dry_run=False, sleep_fn=_sleep, clock_fn=lambda: now[0])
    assert _walk_to_reward_and_open(ctx, timeout_s=20.0) == "opened"
    # 必须自适应完成居中（abs(dx) <= 0.14），且在 0.24s 附近提前急刹车（远小于原 1.40s）
    assert abs(sim["dx"]) <= 0.15
    assert sim["walk_ticks"] <= 3
    assert inp.w_down is False
    assert sum(inp.turn_events) >= 1500


def test_stamina_queue_second_target_clicks_daily_prep_before_finding_card():
    """排班切到第二个目标（如动机分析）前若当前未在「日常筹备」卡片页，应先补点左栏「日常筹备」再定位卡片。"""
    from svhp.tasks.nav import ROI_MENU_LEFT, ROI_MENU_REP, ROI_MENU_UNSTUCK
    from svhp.tasks.stamina import StaminaPlanItem, _enter_lilian_and_teleport, run_stamina_queue

    state = {"phase": "lilian_other_tab", "prep_clicks": 0, "go_targets": []}

    class _PrepSwitchOcr:
        def read(self, _img, *, roi=None):
            if state["phase"] == "hud" and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            if state["phase"] == "menu":
                if roi == ROI_MENU_REP:
                    return [_box("声望", 960, 275)]
                if roi == ROI_MENU_UNSTUCK:
                    return [_box("脱离卡死", 1560, 670)]
                if roi == ROI_MENU_LEFT:
                    return [_box("待办事项", 560, 480)]
            if state["phase"] in ("lilian_other_tab", "lilian_prep"):
                if roi == ROI_HUB_STAMINA:
                    return [_box("120/240", 1632, 61)]
                if roi == ROI_LEFT_CATS:
                    return [_box("日常筹备", 350, 422), _box("潜质探索", 350, 520)]
                if state["phase"] == "lilian_other_tab" and roi == ROI_PREP_CARDS:
                    return [_box("潜质探索·异闻", 848, 325)]
                if state["phase"] == "lilian_prep":
                    if roi == ROI_PREP_CARDS:
                        return [_box("实战锻炼", 760, 325), _box("动机分析", 1140, 325), _box("资金筹集", 1520, 325)]
                    if roi == STAMINA_TARGETS[1].card_roi:
                        return [_box("前往", 1250, 460)]
            if state["phase"] == "map" and roi == ROI_MAP_TP:
                return [_box("快速移动", 1626, 988)]
            if state["phase"] == "hourglass" and roi == ROI_INTERACT:
                return [_box("开启历练", 1102, 564)]
            if state["phase"] == "stage":
                if roi == ROI_STAGE_STAMINA:
                    return [_box("120/240", 1688, 60)]
                if roi == ROI_STAGE_ENTER:
                    return [_box("进入历练", 1670, 987)]
            return []

    class _Inp(DryRunInput):
        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            k = key.upper()
            if k == "ESC" and state["phase"] == "hud":
                state["phase"] = "menu"
            elif k == "F" and state["phase"] == "hourglass":
                state["phase"] = "stage"

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["phase"] == "menu" and 500 <= x <= 620:
                state["phase"] = "lilian_other_tab"
            elif state["phase"] == "lilian_other_tab" and 300 <= x <= 420 and 380 <= y <= 460:
                state["prep_clicks"] += 1
                state["phase"] = "lilian_prep"
            elif state["phase"] == "lilian_prep" and 1150 <= x <= 1350:
                state["go_targets"].append("动机分析")
                state["phase"] = "map"
            elif state["phase"] == "map" and x >= 1500:
                state["phase"] = "hourglass"
            elif state["phase"] == "stage" and x >= 1500:
                state["phase"] = "combat"

    ocr = _PrepSwitchOcr()
    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)

    # 1) 直接验证 _enter_lilian_and_teleport 会补点左栏「日常筹备」再点「动机分析」卡片的「前往」
    st = _enter_lilian_and_teleport(ctx, STAMINA_TARGETS[1])
    assert st == 120
    assert state["prep_clicks"] == 1
    assert state["go_targets"] == ["动机分析"]
    assert state["phase"] == "combat"

    # 2) 串联验证排班队列第 1 目标结束后回到 hud -> _reopen_todo_or_lilian 打开到非日常筹备页 -> 第 2 目标安全补点日常筹备
    from svhp.tasks import stamina as st_mod

    orig_core = st_mod._run_stamina_target_core
    seen_second: list[str] = []

    def _patched_core(c, spec, cfg, *, max_rounds=10, force_exit_on_cap=False):
        if spec.name == "实战锻炼":
            state["phase"] = "hud"
            return 1, 60, 120, False
        seen_second.append(spec.name)
        st2 = _enter_lilian_and_teleport(c, spec)
        return 1, 60, max(0, st2 - 60), False

    state["prep_clicks"] = 0
    state["go_targets"] = []
    st_mod._run_stamina_target_core = _patched_core  # type: ignore[assignment]
    try:
        msg = run_stamina_queue(ctx, [StaminaPlanItem("实战锻炼", 1), StaminaPlanItem("动机分析", 1)])
    finally:
        st_mod._run_stamina_target_core = orig_core  # type: ignore[assignment]
    assert seen_second == ["动机分析"]
    assert state["prep_clicks"] == 1
    assert state["go_targets"] == ["动机分析"]
    assert "实战锻炼1轮 / 动机分析1轮" in msg


def test_claim_single_mode_spends_30_even_when_stamina_over_60():
    """设置 claim_mode='single'（prefer_double=False）时，即使精力>=60 也必须选择单倍消耗 30。"""
    from svhp.tasks.stamina import _claim_and_step_next, normalize_combat_config

    assert normalize_combat_config().claim_mode == "double"
    assert normalize_combat_config({"claim_mode": "single"}).claim_mode == "single"
    assert normalize_combat_config({"claim_mode": "invalid"}).claim_mode == "double"

    state = {"phase": "popup", "clicked_x1": False}

    class _SingleOcr:
        def read(self, _img, *, roi=None):
            if state["phase"] == "popup":
                if roi == ROI_POPUP_BODY:
                    return [
                        _box("消耗精力", 960, 400),
                        _box("消耗x30获取奖励", 804, 479),
                        _box("消耗x60获取2倍奖励", 822, 614),
                    ]
                if roi == ROI_POPUP_CONFIRM:
                    return [_box("领取奖励", 1180, 760)]
                if roi == ROI_POPUP_STAMINA:
                    return [_box("180/240", 1740, 60)]
            elif state["phase"] == "result":
                if roi == ROI_RESULT_TITLE:
                    return [_box("历练成功", 960, 240)]
                if roi == ROI_RESULT_BTNS:
                    return [_box("退出历练", 706, 988), _box("再来一次", 1214, 988)]
            elif state["phase"] == "hud" and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            return []

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["phase"] == "popup":
                if 760 <= x <= 860 and 450 <= y <= 510:
                    state["clicked_x1"] = True
                elif x > 1050 and y > 700:
                    state["phase"] = "result"
            elif state["phase"] == "result" and x < 900:
                state["phase"] = "hud"

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_SingleOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    cont, spent, remain = _claim_and_step_next(ctx, 180, 1, force_exit=True, prefer_double=False)
    assert cont is False
    assert state["clicked_x1"] is True
    assert spent == 30
    assert remain == 150


def test_exit_result_waits_for_settled_button_and_retries_if_swallowed():
    """实机回归：结算页「退出历练」按钮滑入落稳后再取最终中心，且首次点击未退出时自动补点。"""
    from svhp.tasks.stamina import _claim_and_step_next

    state = {"phase": "popup", "res_reads": 0, "exit_clicks": 0, "click_ys": []}

    class _SlideOcr:
        def read(self, _img, *, roi=None):
            if state["phase"] == "popup":
                if roi == ROI_POPUP_BODY:
                    return [_box("消耗精力", 960, 400), _box("消耗x30获取奖励", 804, 479)]
                if roi == ROI_POPUP_CONFIRM:
                    return [_box("领取奖励", 1180, 760)]
                if roi == ROI_POPUP_STAMINA:
                    return [_box("30/240", 1740, 60)]
            elif state["phase"] == "result":
                if roi == ROI_RESULT_TITLE:
                    return [_box("历练成功", 960, 240)]
                if roi == ROI_RESULT_BTNS:
                    state["res_reads"] += 1
                    # 前 1 帧模拟按钮正在底部滑入（偏低 y=1032），落稳后为实测中心 y=988
                    y = 1032 if state["res_reads"] == 1 else 988
                    return [_box("退出历练", 706, y), _box("再来一次", 1214, y)]
            elif state["phase"] == "hud" and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            return []

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["phase"] == "popup" and x > 1050 and y > 700:
                state["phase"] = "result"
            elif state["phase"] == "result" and x < 900:
                state["exit_clicks"] += 1
                state["click_ys"].append(y)
                # 模拟第 1 次点击被吞，第 2 次补点才退出到大世界
                if state["exit_clicks"] >= 2:
                    state["phase"] = "hud"

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_SlideOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    cont, spent, remain = _claim_and_step_next(ctx, 30, 1)
    assert cont is False and spent == 30 and remain == 0
    assert state["exit_clicks"] == 2
    # 所有点击均命中落稳后的真实中心 y=988，绝未点到滑入半路 y=1032
    assert state["click_ys"] == [988, 988]
    assert state["phase"] == "hud"


def test_all_stamina_categories_and_specs_metadata():
    """验证 5 大分类 25 个副本注册完整且前 3 项日常筹备保持向后兼容。"""
    from svhp.tasks.stamina import (
        STAMINA_CATEGORIES,
        list_stamina_categories,
        resolve_stamina_target,
        stamina_targets_by_category,
    )

    assert list_stamina_categories() == STAMINA_CATEGORIES
    assert STAMINA_CATEGORIES == ("日常筹备", "行装整顿", "手法积累", "潜质探索", "重案回顾")
    assert [t.name for t in STAMINA_TARGETS[:3]] == ["实战锻炼", "动机分析", "资金筹集"]
    assert len(stamina_targets_by_category("日常筹备")) == 3
    assert len(stamina_targets_by_category("行装整顿")) == 8
    assert len(stamina_targets_by_category("手法积累")) == 6
    assert len(stamina_targets_by_category("潜质探索")) == 7
    assert len(stamina_targets_by_category("重案回顾")) == 2
    assert len(STAMINA_TARGETS) == 26

    wolf = resolve_stamina_target("狼王的狩猎")
    assert wolf.category == "行装整顿" and wolf.layout == "tall" and wolf.scroll_axis == "horizontal"
    assert wolf.single_cost == 30 and wolf.allow_double is True and wolf.direct_stage_page is False

    elec = resolve_stamina_target("电激实验")
    decay = resolve_stamina_target("腐化实验")
    assert elec.category == "潜质探索" and decay.scroll_axis == "vertical"

    boss = resolve_stamina_target("永恒与瞬息")
    assert boss.category == "重案回顾" and boss.single_cost == 60 and boss.allow_double is False
    assert boss.direct_stage_page is True and boss.has_weekly_limit is True
    assert boss.has_team_confirm is True and boss.has_intro_cg is True

    boss2 = resolve_stamina_target("告别与焚毁")
    assert boss2.category == "重案回顾" and boss2.single_cost == 60 and boss2.allow_double is False
    assert boss2.direct_stage_page is True and boss2.has_weekly_limit is True
    assert boss2.has_team_confirm is True and boss2.has_intro_cg is True
    assert "不灭的淬火链剑" in boss2.desc
    assert boss2.go_norm == (0.498, 0.776)

    # 暗场蓝紫无限环奖励光团识别（兼容「告别与焚毁」坠入炉心等低亮度熔炉场景）
    import cv2
    from svhp.tasks.stamina import find_reward_glow
    dark_arena = np.full((1080, 1920, 3), (30, 36, 52), dtype=np.uint8)  # 暗红橙炉心背景 V≈52
    # 蓝紫白无限环光团（HSV H≈126, S≈32, V≈125 -> BGR 约 (125, 108, 114)）
    cv2.ellipse(dark_arena, (510, 345), (95, 42), 0, 0, 360, (125, 108, 114), -1)
    glow = find_reward_glow(dark_arena)
    assert glow is not None and abs(glow[1] - 510) <= 25 and abs(glow[2] - 345) <= 25


def test_cross_category_horizontal_drag_and_vertical_scroll():
    """验证跨分类切换：行装整顿横向左拖定位「逃犯的计谋」，潜质探索向下滚动露出「腐化实验」前往按钮。"""
    from svhp.tasks.stamina import (
        ROI_CARDS_AREA,
        _ensure_category_and_find_go,
        resolve_stamina_target,
    )

    # 1) 行装整顿：切分类后需左拖 2 次才滑出最右侧的「逃犯的计谋」
    h_state = {"cat": "日常筹备", "drags": 0}

    class _GearOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_LEFT_CATS:
                return [_box("日常筹备", 350, 422), _box("行装整顿", 350, 616)]
            if roi == ROI_CARDS_AREA:
                if h_state["cat"] != "行装整顿":
                    return [_box("实战锻炼", 848, 325), _box("前往", 870, 460)]
                if h_state["drags"] < 2:
                    return [
                        _box("狼王的狩猎", 614, 320), _box("前往", 674, 837),
                        _box("督察的管制", 898, 320), _box("前往", 956, 837),
                    ]
                return [
                    _box("异国的挑战", 614, 320), _box("前往", 674, 837),
                    _box("逃犯的计谋", 1463, 320), _box("前往", 1524, 837),
                ]
            return []

    class _GearInp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if 300 <= x <= 420 and 580 <= y <= 660:
                h_state["cat"] = "行装整顿"

        def drag(self, x0: int, y0: int, x1: int, y1: int, *, duration_s: float = 0.35, steps: int = 12) -> None:
            super().drag(x0, y0, x1, y1, duration_s=duration_s, steps=steps)
            assert x1 < x0  # 必须向左拖拽翻页
            h_state["drags"] += 1

    inp1 = _GearInp()
    s1, c1 = _fast_clock()
    ctx1 = BotContext(_DummySource(), ocr=_GearOcr(), input_backend=inp1, dry_run=False, sleep_fn=s1, clock_fn=c1)
    _, go_hit = _ensure_category_and_find_go(ctx1, ctx1.grab(), resolve_stamina_target("逃犯的计谋"))
    assert go_hit is not None and go_hit.center == (1524, 837)
    assert h_state["drags"] == 2

    # 2) 潜质探索：首屏「腐化实验」标题露出但「前往」被底部裁切，须向下滚动后才匹配其「前往」
    v_state = {"cat": "日常筹备", "scrolled": 0}

    class _PotOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_LEFT_CATS:
                return [_box("潜质探索", 350, 520)]
            if roi == ROI_CARDS_AREA:
                if v_state["cat"] != "潜质探索":
                    return []
                if v_state["scrolled"] == 0:
                    return [
                        _box("重力实验", 850, 531), _box("前往", 870, 666),
                        _box("腐化实验", 849, 738),  # 底部「前往」尚未滚出
                    ]
                return [
                    _box("重力实验", 850, 430), _box("前往", 870, 564),
                    _box("腐化实验", 849, 637), _box("前往", 870, 770),
                ]
            return []

    class _PotInp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if 300 <= x <= 420 and 480 <= y <= 560:
                v_state["cat"] = "潜质探索"

        def scroll(self, x: int, y: int, clicks: int) -> None:
            super().scroll(x, y, clicks)
            assert clicks < 0  # 必须向下滚动
            v_state["scrolled"] += 1

    inp2 = _PotInp()
    s2, c2 = _fast_clock()
    ctx2 = BotContext(_DummySource(), ocr=_PotOcr(), input_backend=inp2, dry_run=False, sleep_fn=s2, clock_fn=c2)
    _, go_hit2 = _ensure_category_and_find_go(ctx2, ctx2.grab(), resolve_stamina_target("腐化实验"))
    assert go_hit2 is not None and go_hit2.center == (870, 770)
    assert v_state["scrolled"] == 1


def test_select_stage_tier_matches_generic_tier_suffix_and_fallback():
    """选阶页按通用后缀「二阶」选关，兼容任意关卡前缀；点击未解锁阶不崩溃。"""
    from svhp.tasks.stamina import ROI_STAGE_DETAIL, ROI_STAGE_LIST, _select_stage_tier

    cur = {"detail": "英雄的道路·三阶"}

    class _TierOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_STAGE_LIST:
                return [
                    _box("英雄的道路·一阶", 173, 141),
                    _box("英雄的道路·二阶", 173, 222),
                    _box("英雄的道路·三阶", 173, 302),
                    _box("英雄的道路·四阶", 173, 384),
                ]
            if roi == ROI_STAGE_DETAIL:
                return [_box(cur["detail"], 1551, 121)]
            return []

    class _TierInp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if 100 <= x <= 260 and 200 <= y <= 245:
                cur["detail"] = "英雄的道路·二阶"
            # 四阶模拟未解锁，点击后不切换详情标题

    inp = _TierInp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_TierOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)

    _select_stage_tier(ctx, ctx.grab(), 2)
    assert cur["detail"] == "英雄的道路·二阶"
    # 尝试未解锁的四阶应安全回退，不抛异常
    _select_stage_tier(ctx, ctx.grab(), 4)
    assert cur["detail"] == "英雄的道路·二阶"


def test_weekly_boss_skips_under_60_and_when_weekly_exhausted():
    """重案回顾：50 精力（<60）安全跳过；精力足够但本周次数 0/3 时选阶页按 ESC 安全退出。"""
    from svhp.tasks.stamina import ROI_CARDS_AREA, ROI_STAGE_WEEKLY, parse_weekly_remaining

    assert parse_weekly_remaining([_box("本周可收取奖励次数：3/3", 150, 115)]) == (3, 3)
    assert parse_weekly_remaining([_box("本周可收取奖励次数：0/3", 150, 115)]) == (0, 3)
    assert parse_weekly_remaining([_box("无关文本 1/3", 150, 115)]) is None

    # 1) 50 精力不可进重案回顾（单次耗 60）
    class _St50Ocr:
        def read(self, _img, *, roi=None):
            if roi == ROI_HUB_STAMINA:
                return [_box("50/240", 1632, 61)]
            if roi == ROI_LEFT_CATS:
                return [_box("重案回顾", 350, 775)]
            return []

    inp50 = DryRunInput()
    s1, c1 = _fast_clock()
    ctx50 = BotContext(_DummySource(), ocr=_St50Ocr(), input_backend=inp50, dry_run=False, sleep_fn=s1, clock_fn=c1)
    msg50 = run_stamina_target(ctx50, "永恒与瞬息")
    assert "不足 60" in msg50
    assert inp50.actions == []

    # 2) 120 精力但本周次数 0/3：点前往直达选阶页后按 ESC 退出，绝不点进入历练
    state = {"phase": "lilian"}

    class _ZeroWeeklyOcr:
        def read(self, _img, *, roi=None):
            if state["phase"] == "lilian":
                if roi == ROI_HUB_STAMINA:
                    return [_box("120/240", 1632, 61)]
                if roi == ROI_LEFT_CATS:
                    return [_box("重案回顾", 350, 775)]
                if roi == ROI_CARDS_AREA:
                    return [_box("永恒与瞬息", 612, 320), _box("前往", 672, 837)]
            elif state["phase"] == "stage":
                if roi == ROI_STAGE_STAMINA:
                    return [_box("120/240", 1688, 60)]
                if roi == ROI_STAGE_WEEKLY:
                    return [_box("本周可收取奖励次数：0/3", 150, 115)]
                if roi == ROI_STAGE_ENTER:
                    return [_box("进入历练", 1670, 987)]
            return []

    class _ZeroInp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if state["phase"] == "lilian" and 620 <= x <= 720 and y >= 780:
                state["phase"] = "stage"

    inp0 = _ZeroInp()
    s2, c2 = _fast_clock()
    ctx0 = BotContext(_DummySource(), ocr=_ZeroWeeklyOcr(), input_backend=inp0, dry_run=False, sleep_fn=s2, clock_fn=c2)
    msg0 = run_stamina_target(ctx0, "永恒与瞬息")
    assert "本周可收取奖励次数已耗尽" in msg0
    assert any(a["kind"] == "press" and a["key"] == "ESC" for a in inp0.actions)
    assert not any(a["kind"] == "click" and a["x"] >= 1500 for a in inp0.actions)


def test_weekly_boss_full_flow_direct_stage_team_cg_boss_and_single60_claim():
    """完整离线模拟重案回顾「永恒与瞬息」：直达选阶 -> 搭档开始战斗 -> 10s CG -> Boss 击败“生与死” -> 历练完成 -> 单倍60领奖 -> 周次数归零退出。"""
    from svhp.tasks.stamina import ROI_CARDS_AREA, ROI_STAGE_WEEKLY, ROI_TEAM_START

    s_fn, c_fn = _fast_clock()
    sim = {"phase": "lilian", "stamina": 172, "cg_until": 0.0, "hits": 0}

    class _BossOcr:
        def read(self, _img, *, roi=None):
            p = sim["phase"]
            if p == "lilian":
                if roi == ROI_HUB_STAMINA:
                    return [_box(f"{sim['stamina']}/240", 1632, 61)]
                if roi == ROI_LEFT_CATS:
                    return [_box("重案回顾", 350, 775)]
                if roi == ROI_CARDS_AREA:
                    return [_box("永恒与瞬息", 612, 320), _box("前往", 672, 837)]
            elif p == "stage":
                if roi == ROI_STAGE_STAMINA:
                    return [_box(f"{sim['stamina']}/240", 1688, 60)]
                if roi == ROI_STAGE_WEEKLY:
                    return [_box("本周可收取奖励次数：1/3", 150, 115)]
                if roi == ROI_STAGE_ENTER:
                    return [_box("进入历练", 1670, 987)]
            elif p == "team":
                if roi == ROI_TEAM_START:
                    return [_box("开始战斗", 1716, 988)]
            elif p == "cg":
                # 10 秒开场 CG 无任何 HUD
                if c_fn() >= sim["cg_until"]:
                    sim["phase"] = "combat"
                else:
                    return []
            if sim["phase"] == "combat":
                if roi == ROI_COMBAT_OBJ:
                    return [_box("击败“生与死”", 144, 269)]
                if roi == ROI_COMBAT_HINTS:
                    return [_box("简化模式", 1810, 510), _box("锁定", 1810, 550), _box("闪避", 1810, 635)]
            elif sim["phase"] == "post_done":
                if roi == ROI_COMBAT_OBJ:
                    return [_box("历练完成", 119, 270)]
                if roi == ROI_INTERACT:
                    return [_box("领取奖励", 1102, 564)]
            elif sim["phase"] == "popup":
                if roi == ROI_POPUP_STAMINA:
                    return [_box(f"{sim['stamina']}/240", 1784, 60)]
                if roi == ROI_POPUP_BODY:
                    return [
                        _box("可消耗精力领取对应奖励，请确认是否领取", 774, 374),
                        _box("消耗x60获取奖励", 803, 478),
                        _box("放弃奖励", 787, 762),
                    ]
                if roi == ROI_POPUP_CONFIRM:
                    return [_box("领取奖励", 1133, 762)]
            elif sim["phase"] == "result":
                if roi == ROI_RESULT_TITLE:
                    return [_box("历练成功", 960, 240)]
                if roi == ROI_RESULT_BTNS:
                    # 重案回顾结算页底部为居中单个「确认」按钮（无「再来一次 / 退出历练」）
                    return [_box("确认", 964, 988)]
            elif sim["phase"] == "hud" and roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            return []

    class _BossInp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            p = sim["phase"]
            if p == "lilian" and 620 <= x <= 720:
                sim["phase"] = "stage"
            elif p == "stage" and x >= 1500:
                sim["phase"] = "team"
            elif p == "team" and x >= 1600:
                sim["phase"] = "cg"
                sim["cg_until"] = c_fn() + 10.5
            elif p == "combat" and button == "left":
                sim["hits"] += 1
                if sim["hits"] >= 3:
                    sim["phase"] = "post_done"
            elif p == "popup":
                # 严禁点击左侧放弃奖励 (x < 960)
                assert x >= 960, f"误点了弹窗左侧区域: x={x}"
                sim["stamina"] -= 60
                sim["phase"] = "result"
            elif p == "result":
                # 重案回顾结算页应点击居中「确认」按钮 (x ≈ 964)
                assert 880 <= x <= 1040, f"重案结算页未点击居中「确认」按钮: x={x}"
                sim["phase"] = "hud"

        def press(self, key: str, *, hold_s: float = 0.05) -> None:
            super().press(key, hold_s=hold_s)
            if key.upper() == "F" and sim["phase"] == "post_done":
                sim["phase"] = "popup"

    inp = _BossInp()
    ctx = BotContext(_DummySource(), ocr=_BossOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = run_stamina_target(ctx, "永恒与瞬息")
    assert "共 1 轮" in msg and "消耗精力约 60" in msg and "剩余约 112" in msg
    assert sim["phase"] == "hud"
    # 直达选阶页，全程不应触发地图快速移动或 W 接近沙漏
    assert not any(a["kind"] == "key_down" and a["key"] == "W" for a in inp.actions)


def test_stamina_queue_skips_60_cost_boss_when_50_remains_and_runs_30_target(monkeypatch):
    """排班剩 50 精力时应跳过 60 精力的重案回顾，继续刷取后续 30 精力的行装整顿副本。"""
    from svhp.tasks import stamina as st_mod
    from svhp.tasks.stamina import StaminaPlanItem, run_stamina_queue

    calls: list[str] = []

    def _fake_core(_ctx, spec, _cfg, *, max_rounds=10, force_exit_on_cap=False):
        calls.append(spec.name)
        if spec.name == "实战锻炼":
            return 1, 60, 50, False  # 剩 50：不够 60 的永恒与瞬息，但够 30 的狼王的狩猎
        if spec.name == "狼王的狩猎":
            return 1, 30, 20, False
        raise AssertionError(f"不应进入 60 精力副本: {spec.name}")

    monkeypatch.setattr(st_mod, "_run_stamina_target_core", _fake_core)
    monkeypatch.setattr(st_mod, "_reopen_todo_or_lilian", lambda _c: None)

    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=None, input_backend=DryRunInput(), dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    msg = run_stamina_queue(
        ctx,
        [
            StaminaPlanItem("实战锻炼", 1),
            StaminaPlanItem("永恒与瞬息", 1),
            StaminaPlanItem("狼王的狩猎", 1),
        ],
    )
    assert calls == ["实战锻炼", "狼王的狩猎"]
    assert "实战锻炼1轮 / 狼王的狩猎1轮" in msg
    assert "消耗精力约 90" in msg and "剩余约 20" in msg


def test_find_reward_glow_rejects_blue_sky_and_clouds():
    """实机回归：晴朗大世界的蓝天（青蓝 H≈103）+ 白云不得被误判为蓝紫奖励光团。"""
    import cv2
    from svhp.tasks.stamina import find_reward_glow

    # 1) 纯晴朗蓝天背景 + 白云（BGR: 天空 (235, 190, 115) 对应 OpenCV H≈102，高亮度）
    sky = np.full((1080, 1920, 3), (235, 190, 115), dtype=np.uint8)
    cv2.ellipse(sky, (1120, 340), (70, 26), 0, 0, 360, (255, 255, 255), -1)
    assert find_reward_glow(sky) is None

    # 2) 即使是暗背景下纯青蓝光晕（无蓝紫特征 H≈104），也应拒绝
    cyan_noise = _synth_reward_glow_frame(1120, 380, halo_bgr=(240, 190, 80))
    assert find_reward_glow(cyan_noise) is None


def test_walk_to_reward_breaks_away_from_distant_false_glow():
    """实机回归：若人物正常前进（地面纹理在移动）但纯视觉光团连续前进后面积停滞（远景伪目标），应自动大幅右转重扫。"""
    sim = {"turned_away": False, "near": False, "step": 0}
    base_fake = _synth_reward_glow_frame(960, 390, rx=30, ry=14)
    rng = np.random.default_rng(42)

    class _DistantFakeSource:
        def grab(self) -> CapturedFrame:
            if sim["near"]:
                img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            else:
                img = base_fake.copy()
                # 底部地面纹理随移动变化（不卡墙），但空中伪光团位置与面积保持不变
                sim["step"] += 1
                img[650:900, 350:1550] = rng.integers(20, 90, size=(250, 1200, 3), dtype=np.uint8)
            return CapturedFrame(img, img, CanvasTransform((0, 0), (1920, 1080)), "fake")

    class _Ocr:
        def read(self, _img, *, roi=None):
            if sim["near"] and roi == ROI_INTERACT:
                return [_box("领取奖励", 1102, 564)]
            return []

    class _Inp(DryRunInput):
        def move_rel(self, dx: int, dy: int = 0) -> None:
            super().move_rel(dx, dy)
            if dx >= 1000 or sum(a["dx"] for a in self.actions if a["kind"] == "move_rel") >= 1000:
                sim["turned_away"] = True
                sim["near"] = True

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DistantFakeSource(), ocr=_Ocr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert _walk_to_reward_and_open(ctx, timeout_s=25.0) == "opened"
    assert sim["turned_away"] is True
    assert any(a["kind"] == "move_rel" and a["dx"] > 0 for a in inp.actions)


def test_walk_to_reward_detects_ocr_marker_on_every_scan_tick_and_post_combat_settle():
    """实机回归：1) 扫描第 2 拍（tick==1）出现面前 9m 标记必须当拍命中绝不跳帧甩飞；2) 战后默认停顿 2.5s 再寻光团。"""
    from svhp.tasks.stamina import POST_COMBAT_SETTLE_S

    assert 2.0 <= POST_COMBAT_SETTLE_S <= 3.0

    sim = {"turns": 0, "near": False}

    class _ScanTick1Ocr:
        def read(self, _img, *, roi=None):
            if sim["near"] and roi == ROI_INTERACT:
                return [_box("领取奖励", 1102, 564)]
            # 第 1 拍空，转 1 次镜头后（tick==1，旧代码会因 tick%3!=0 跳过！）正前方出现 9m
            if sim["turns"] >= 1 and not sim["near"] and roi == ROI_REWARD_MARKER:
                return [_box("9m", 940, 293)]
            return []

    class _Inp(DryRunInput):
        def move_rel(self, dx: int, dy: int = 0) -> None:
            super().move_rel(dx, dy)
            sim["turns"] += 1

        def key_down(self, key: str) -> None:
            super().key_down(key)
            if key.upper() == "W":
                sim["near"] = True

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_ScanTick1Ocr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert _walk_to_reward_and_open(ctx, timeout_s=15.0) == "opened"
    # 扫描步长收敛后只转一次就立刻命中 9m 并前进，绝不再多转跳过
    assert sum(a["dx"] for a in inp.actions if a["kind"] == "move_rel") <= 2000
    assert any(a["kind"] == "key_down" and a["key"] == "W" for a in inp.actions)


def test_overworld_quest_mentioning_defeat_does_not_trigger_combat():
    """实机回归：大世界支线追踪文案含「击败」（如「使用阁楼的镜子，击败小型金库」）时，绝不得误判为战斗中。"""
    from svhp.tasks.stamina import _inspect_combat_frame, is_in_combat

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # 1) 支线任务中间包含「击败」（即使未读右下角 HUD 也不匹配前缀）
    class _SideQuestOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_COMBAT_OBJ:
                return [
                    _box("心境突破·三", 150, 240),
                    _box("使用阁楼的镜子，击败小型金库“重蚌型”", 200, 280),
                ]
            if roi == ROI_HUD_KEYS:
                return [_box("跳跃", 1795, 910), _box("功能轮盘", 1780, 1030)]
            return []

    assert is_in_combat(img, _SideQuestOcr()) is False
    assert _inspect_combat_frame(img, _SideQuestOcr())[0] is False

    # 2) 即使大世界支线任务以「击败」开头，但右下角存在大世界「功能轮盘/跳跃」键位，也必须排除战斗
    class _PrefixSideQuestOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_COMBAT_OBJ:
                return [_box("击败小型金库“重蚌型”", 160, 270)]
            if roi == ROI_HUD_KEYS:
                return [_box("召唤马匹", 1785, 860), _box("功能轮盘", 1780, 1030)]
            return []

    assert is_in_combat(img, _PrefixSideQuestOcr()) is False
    assert _inspect_combat_frame(img, _PrefixSideQuestOcr())[0] is False

    # 3) 真正的重案回顾 Boss 战（「击败“生与死”」且无大世界探索键位）仍稳定判为战斗中
    class _RealBossOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_COMBAT_OBJ:
                return [_box("击败“生与死”", 144, 269)]
            return []

    assert is_in_combat(img, _RealBossOcr()) is True
    assert _inspect_combat_frame(img, _RealBossOcr()) == (True, None)


def test_claim_reward_retries_swallowed_confirm_click_before_result_timeout():
    """回归：领奖确认点击被吞导致仍停在领奖倍率弹窗时，自动补点右侧「领取奖励」并成功进入结算页。"""
    from svhp.tasks.stamina import _claim_and_step_next

    class _SwallowConfirmOcr:
        def __init__(self) -> None:
            self.stage = "popup"

        def read(self, _img, *, roi=None):
            if self.stage == "popup":
                if roi == ROI_POPUP_BODY:
                    return [_box("消耗精力获取奖励", 960, 480)]
                if roi == ROI_POPUP_CONFIRM:
                    return [_box("领取奖励", 1180, 760)]
                if roi == ROI_POPUP_STAMINA:
                    return [_box("30/240", 1740, 60)]
            elif self.stage == "result":
                if roi == ROI_RESULT_TITLE:
                    return [_box("历练成功", 960, 240)]
                if roi == ROI_RESULT_BTNS:
                    return [_box("退出历练", 706, 988), _box("再来一次", 1210, 988)]
            return []

    ocr = _SwallowConfirmOcr()

    class _SwallowOnceInput(DryRunInput):
        def __init__(self) -> None:
            super().__init__()
            self.confirm_clicks = 0

        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if ocr.stage == "popup" and x > 1000 and y > 700:
                self.confirm_clicks += 1
                if self.confirm_clicks >= 2:
                    ocr.stage = "result"
            elif ocr.stage == "result" and x < 900 and y > 900:
                ocr.stage = "exited"

    inp = _SwallowOnceInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    cont, spent, remain = _claim_and_step_next(ctx, fallback_stamina=30, rounds_done=1)
    assert cont is False and spent == 30 and remain == 0
    assert inp.confirm_clicks == 2
    assert ocr.stage == "exited"


def test_find_reward_glow_rejects_night_cold_wall_hat_and_warm_lantern():
    """实机回归（行装整顿「滚石的炮火 / 生命伪像」夜场）：冷光白墙、角色蓝灰帽子与暖黄提灯不得误检为奖励光团。"""
    import cv2
    from svhp.tasks.stamina import find_reward_glow

    # 1) 夜晚暗场景（bg_v≈56）+ 贴 ROI 顶边/左边的冷光蓝灰建筑墙面（H≈120, S≈46, V≈133）
    night_wall = np.full((1080, 1920, 3), (56, 52, 48), dtype=np.uint8)
    cv2.rectangle(night_wall, (120, 100), (420, 340), (133, 109, 109), -1)
    assert find_reward_glow(night_wall) is None

    # 2) 即使整块冷光墙面完整落入 ROI 中部，规整矩形墙面（extent≈1.0）也必须被拒
    mid_wall = np.full((1080, 1920, 3), (52, 48, 46), dtype=np.uint8)
    cv2.rectangle(mid_wall, (700, 360), (920, 460), (133, 109, 109), -1)
    assert find_reward_glow(mid_wall) is None

    # 3) 角色自身蓝灰贝雷帽高光（H≈114, 近正方形 + 低填充弯条）与衣袖不得误检
    char_hat = np.full((1080, 1920, 3), (52, 48, 46), dtype=np.uint8)
    cv2.ellipse(char_hat, (360, 310), (45, 40), 0, 180, 320, (140, 118, 108), 14)
    assert find_reward_glow(char_hat) is None

    # 4) 暖黄提灯摆在蓝紫暗背景前（有极亮白核但紧邻暖黄灯晕）必须被主分支拒绝
    warm_lantern = np.full((1080, 1920, 3), (140, 80, 95), dtype=np.uint8)
    cv2.ellipse(warm_lantern, (960, 460), (62, 46), 0, 0, 360, (60, 190, 245), -1)
    cv2.ellipse(warm_lantern, (960, 460), (22, 16), 0, 0, 360, (255, 255, 255), -1)
    assert find_reward_glow(warm_lantern) is None

    # 5) 真正的暗场蓝紫无限环（重案回顾炉心）仅在 allow_dark=True 时命中，allow_dark=False 返回 None
    dark_arena = np.full((1080, 1920, 3), (30, 36, 52), dtype=np.uint8)
    cv2.ellipse(dark_arena, (510, 345), (95, 42), 0, 0, 360, (125, 108, 114), -1)
    assert find_reward_glow(dark_arena, allow_dark=False) is None
    hit = find_reward_glow(dark_arena, allow_dark=True)
    assert hit is not None and abs(hit[1] - 510) <= 25 and abs(hit[2] - 345) <= 25


def test_walk_to_reward_prefers_high_confidence_scan_before_dark_fallback():
    """实机回归：首圈扫描仅采信高置信度目标（OCR/亮白核蓝紫光团），整圈无果后再自动开启暗场低亮度兜底。"""
    import cv2

    dark_arena = np.full((1080, 1920, 3), (30, 36, 52), dtype=np.uint8)
    cv2.ellipse(dark_arena, (960, 380), (95, 42), 0, 0, 360, (125, 108, 114), -1)
    sim = {"turns": 0, "near": False}

    class _DarkOnlySource:
        def grab(self) -> CapturedFrame:
            img = np.zeros((1080, 1920, 3), dtype=np.uint8) if sim["near"] else dark_arena
            return CapturedFrame(img, img, CanvasTransform((0, 0), (1920, 1080)), "fake")

    class _Ocr:
        def read(self, _img, *, roi=None):
            if sim["near"] and roi == ROI_INTERACT:
                return [_box("领取奖励", 1102, 564)]
            return []

    class _Inp(DryRunInput):
        def move_rel(self, dx: int, dy: int = 0) -> None:
            super().move_rel(dx, dy)
            if dx > 0:
                sim["turns"] += 1

        def key_down(self, key: str) -> None:
            super().key_down(key)
            if key.upper() == "W":
                # 必须先完成首圈扫描确认无高置信度目标后，才切入暗场兜底迈步
                assert sim["turns"] >= 8
                sim["near"] = True

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DarkOnlySource(), ocr=_Ocr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert _walk_to_reward_and_open(ctx, timeout_s=30.0) == "opened"
    assert any(a["kind"] == "press" and a["key"] == "F" for a in inp.actions)


def test_walk_to_reward_breaks_away_from_close_false_glow_even_when_growing():
    """实机回归：走近近景反光墙面/灯具等伪目标（面积一路增大至 4m 贴脸）始终无交互时，应快速熔断右转重扫。"""
    sim = {"step": 0, "turned_away": False, "near": False}
    # 模拟面积从 9m(5855) -> 10691 -> 4m(12300) -> 4m(13745) 持续放大（绕过面积停滞检查）
    radii = [(65, 28), (88, 38), (94, 41), (100, 43)]
    rng = np.random.default_rng(19)

    class _GrowingFakeSource:
        def grab(self) -> CapturedFrame:
            if sim["near"]:
                img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            else:
                rx, ry = radii[min(sim["step"], len(radii) - 1)]
                img = _synth_reward_glow_frame(960, 400, rx=rx, ry=ry)
                img[660:900, 350:1550] = rng.integers(20, 90, size=(240, 1200, 3), dtype=np.uint8)
            return CapturedFrame(img, img, CanvasTransform((0, 0), (1920, 1080)), "fake")

    class _Ocr:
        def read(self, _img, *, roi=None):
            if sim["near"] and roi == ROI_INTERACT:
                return [_box("领取奖励", 1102, 564)]
            return []

    class _Inp(DryRunInput):
        def key_down(self, key: str) -> None:
            super().key_down(key)
            if key.upper() == "W":
                sim["step"] += 1

        def move_rel(self, dx: int, dy: int = 0) -> None:
            super().move_rel(dx, dy)
            if dx > 0:
                sim["turned_away"] = True
                sim["near"] = True

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_GrowingFakeSource(), ocr=_Ocr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    assert _walk_to_reward_and_open(ctx, timeout_s=25.0) == "opened"
    assert sim["turned_away"] is True
    assert sim["step"] <= 4


def test_daily_prep_card_shifted_down_recovers_via_cards_area_and_local_roi():
    """Issue #3 回归：日常筹备卡片因横幅/改版下移出 ROI_PREP_CARDS 下界时，不应早退回静态坐标，应扩扫全卡片区与局部 ROI 命中真实「前往」。"""
    from svhp.tasks.stamina import ROI_CARDS_AREA, _locate_card_and_go, resolve_stamina_target

    spec = resolve_stamina_target("实战锻炼")

    # 1) 标题仍在 ROI_PREP_CARDS (y=460)，但「前往」下移至 y=595（超出 ROI_PREP_CARDS y<=562）
    class _ShiftedDownOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_PREP_CARDS:
                return [_box("实战锻炼", 848, 460)]
            if roi == ROI_CARDS_AREA:
                return [_box("实战锻炼", 848, 460), _box("前往", 870, 595, conf=0.62)]
            return []

    s_fn, c_fn = _fast_clock()
    ctx1 = BotContext(_DummySource(), ocr=_ShiftedDownOcr(), input_backend=DryRunInput(), dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    title_hit, go_hit = _locate_card_and_go(ctx1, ctx1.grab(), spec)
    assert title_hit is not None and title_hit.center == (848, 460)
    assert go_hit is not None and go_hit.center == (870, 595)

    # 2) 大 ROI 均漏检小字「前往」，但围绕标题动态裁剪的 1:1 局部 ROI 成功检出低置信度「前往」
    seen_rois: list[tuple[float, float, float, float] | None] = []

    class _LocalOnlyOcr:
        def read(self, _img, *, roi=None):
            seen_rois.append(roi)
            if roi == ROI_PREP_CARDS:
                return [_box("实战锻炼", 848, 440)]
            if roi == ROI_CARDS_AREA:
                return [_box("实战锻炼", 848, 440)]
            if roi is not None and roi != spec.card_roi:
                return [_box("前往", 872, 576, conf=0.58)]
            return []

    ctx2 = BotContext(_DummySource(), ocr=_LocalOnlyOcr(), input_backend=DryRunInput(), dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    title_hit2, go_hit2 = _locate_card_and_go(ctx2, ctx2.grab(), spec)
    assert title_hit2 is not None and go_hit2 is not None
    assert go_hit2.center == (872, 576)
    assert any(r not in (None, ROI_PREP_CARDS, ROI_CARDS_AREA, spec.card_roi) for r in seen_rois)


def test_shifted_card_go_fallback_uses_live_title_offset_and_avoids_wrong_column():
    """Issue #3 回归：卡片换列或大幅下移且「前往」完全漏检时，严禁误读旧 card_roi 他卡按钮，应按实时标题偏移点击而非旧静态 go_norm。"""
    from svhp.tasks.stamina import (
        ROI_CARDS_AREA,
        _click_card_go,
        _locate_card_and_go,
        _match_go_for_title,
        resolve_stamina_target,
    )

    spec = resolve_stamina_target("实战锻炼")

    # 模拟「实战锻炼」换到了第 2 列 (1230, 440)，且全图漏检其「前往」，而旧第 1 列 spec.card_roi 里有别张卡的「前往」
    class _MovedColOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_PREP_CARDS:
                return [_box("实战锻炼", 1230, 440)]
            if roi == ROI_CARDS_AREA:
                return [_box("实战锻炼", 1230, 440)]
            if roi == spec.card_roi:
                return [_box("前往", 870, 460)]  # 旧第 1 列的干扰按钮，绝不能被误匹配
            return []

    inp = DryRunInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_MovedColOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    frame = ctx.grab()
    title_hit, go_hit = _locate_card_and_go(ctx, frame, spec)
    assert title_hit is not None and title_hit.center == (1230, 440)
    assert go_hit is None

    _click_card_go(ctx, frame, spec, title_hit, go_hit)
    assert len(inp.actions) == 1
    clicked = inp.actions[0]
    # 预期按实时标题 (1230, 440) + (+0.014, +0.124) -> 约 (1257, 574)，绝非旧静态 (870, 460)
    assert abs(clicked["x"] - 1257) <= 3
    assert abs(clicked["y"] - 574) <= 3

    # 验证多行网格（手法积累）第 1 行「前往」缺失时不会误串到第 2 行「前往」
    spec_grid = resolve_stamina_target("英雄的道路")
    title_row1 = _box("英雄的道路", 848, 325)
    from svhp.vision import find_text

    t_hit = find_text([title_row1], ["英雄的道路"])
    assert t_hit is not None
    row2_go = _box("前往", 870, 666)  # 第 2 行「亡者的谕示」的前往按钮 (dy=+0.316)
    assert _match_go_for_title([row2_go], t_hit, spec_grid) is None


def test_main_carry_combo_interrupted_immediately_on_bullet_time_flash():
    """主C连招中途出现黄光「化解」时，必须立刻打断剩余普攻并触发右键化解，不得盲打完 5 刀。"""
    from svhp.tasks.stamina import CombatConfig

    class _MidFlashOcr:
        def __init__(self) -> None:
            self.left_clicks = 0
            self.parried = False

        def read(self, _img, *, roi=None):
            if roi == ROI_COMBAT_OBJ:
                return [_box("击败所有敌人：10/10" if self.parried else "击败所有敌人：3/10", 172, 269)]
            if roi == ROI_COMBAT_HINTS:
                return [_box("锁定", 1810, 550), _box("闪避", 1810, 635)]
            if roi == ROI_DEFEND_PROMPT and self.left_clicks >= 1 and not self.parried:
                return [_box("化解", 960, 680)]
            return []

    ocr = _MidFlashOcr()

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if button == "left" and not ocr.parried:
                ocr.left_clicks += 1
            elif button == "right":
                ocr.parried = True

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=ocr, input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    _run_combat_loop(ctx, combat_config=CombatConfig(mode="main_carry", auto_defend=True))

    # 仅打完第 1 下左键即被黄光打断并立刻右键化解，绝非打完 5 下左键才化解
    assert ocr.parried is True
    assert ocr.left_clicks == 1
    first_right_idx = next(i for i, a in enumerate(inp.actions) if a["kind"] == "click" and a["button"] == "right")
    lefts_before_right = sum(
        1 for a in inp.actions[:first_right_idx] if a["kind"] == "click" and a["button"] == "left"
    )
    assert lefts_before_right == 1


def test_find_defend_prompt_fast_template_and_shift_ocr_fallback():
    """验证 0.24ms 内置中值模板识别、淡出低对比残影拦截，以及 OCR 仅识别到 Shift 时的闪避兜底。"""
    import cv2
    from svhp.tasks.defend_templates import _DODGE_ICON, _DODGE_TEXT, _PARRY_ICON, _PARRY_TEXT, match_defend_prompt_fast

    # 1) 空白/低对比度画面直接跳过 OCR（返回 None, False）
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert match_defend_prompt_fast(blank) == (None, False)

    # 2) 合成高对比度黄光鼠标右键「化解」提示帧 -> 亚毫秒级直接命中 parry（零 OCR）
    parry_img = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    parry_img[688:722, 946:974] = cv2.cvtColor(_PARRY_ICON, cv2.COLOR_GRAY2BGR)
    parry_img[724:744, 940:980] = cv2.cvtColor(_PARRY_TEXT, cv2.COLOR_GRAY2BGR)
    assert match_defend_prompt_fast(parry_img) == ("parry", False)

    # 3) 淡出低透明度残影（压缩到 30% 对比度，模拟已化解后的淡出帧）-> 拒绝重复触发！
    faded = (parry_img.astype(np.float32) * 0.25 + 30.0).astype(np.uint8)
    assert match_defend_prompt_fast(faded) == (None, False)

    # 4) 合成高对比度红光 [Shift]「闪避」提示帧 -> 亚毫秒级直接命中 dodge（零 OCR）
    dodge_img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    dodge_img[688:722, 916:1004] = cv2.cvtColor(_DODGE_ICON, cv2.COLOR_GRAY2BGR)
    dodge_img[724:744, 940:980] = cv2.cvtColor(_DODGE_TEXT, cv2.COLOR_GRAY2BGR)
    assert match_defend_prompt_fast(dodge_img) == ("dodge", False)

    # 5) OCR 兜底：火焰遮挡「闪避」仅剩黑底「Shift」字样时仍精准返回 dodge
    class _ShiftOnlyOcr:
        def read(self, _img, *, roi=None):
            return [_box("Shift", 958, 706)] if roi == ROI_DEFEND_PROMPT else []

    assert find_defend_prompt(blank, _ShiftOnlyOcr()) == "dodge"


def test_training_goal_default_tab_forces_switch_to_target_category():
    """实机回归（SR-4002）：设置培养目标后，历练默认落在「培养目标」汇总页（含实战锻炼/资金筹集横条），
    绝不可误早退按网格偏移乱点，必须点击左栏目标分类（含首击被吞自动补点）再定位真实「前往」。"""
    from svhp.tasks.stamina import (
        ROI_CARDS_AREA,
        _click_card_go,
        _ensure_category_and_locate,
        _locate_card_and_go,
        resolve_stamina_target,
    )

    spec = resolve_stamina_target("实战锻炼")
    state = {"tab": "training_goal", "prep_clicks": 0}

    class _TrainingGoalOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_LEFT_CATS:
                return [
                    _box("培养目标", 348, 326),
                    _box("日常筹备", 350, 424),
                    _box("潜质探索", 350, 522),
                    _box("行装整顿", 350, 619),
                    _box("手法积累", 349, 716),
                    _box("重案回顾", 350, 813),
                ]
            if state["tab"] == "training_goal":
                if roi == ROI_PREP_CARDS:
                    return [
                        _box("培养还需获取资源", 650, 316),
                        _box("仅显示当前危情等级所需材料", 1408, 316),
                        _box("资金筹集", 656, 449),
                        _box("前往", 1525, 448),
                    ]
                if roi == ROI_CARDS_AREA:
                    return [
                        _box("培养还需获取资源", 650, 316),
                        _box("资金筹集", 658, 448),
                        _box("前往", 1524, 448),
                        _box("实战锻炼", 656, 646),
                        _box("前往", 1524, 646),
                        _box("更换培养目标", 1473, 832),
                    ]
                return []
            if state["tab"] == "daily_prep":
                if roi == ROI_PREP_CARDS:
                    return [
                        _box("实战锻炼", 848, 325),
                        _box("前往", 870, 460),
                        _box("动机分析", 1228, 325),
                        _box("资金筹集", 1608, 325),
                    ]
                if roi == ROI_CARDS_AREA:
                    return [_box("实战锻炼", 848, 325), _box("前往", 870, 460)]
            return []

    class _SwallowFirstTabClickInput(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if 300 <= x <= 420 and 390 <= y <= 460:
                state["prep_clicks"] += 1
                # 模拟第 1 次点击左栏「日常筹备」被游戏吞掉，第 2 次才真正切页
                if state["prep_clicks"] >= 2:
                    state["tab"] = "daily_prep"

    inp = _SwallowFirstTabClickInput()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_TrainingGoalOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)

    # 1) 在培养目标页时 _locate_card_and_go 必须直接返回 (None, None)
    assert _locate_card_and_go(ctx, ctx.grab(), spec) == (None, None)
    assert _locate_card_and_go(ctx, ctx.grab(), resolve_stamina_target("资金筹集")) == (None, None)

    # 2) _ensure_category_and_locate 自动点左栏「日常筹备」（首击被吞后补点第 2 次），并定位真实「前往」
    frame, title_hit, go_hit = _ensure_category_and_locate(ctx, ctx.grab(), spec)
    assert state["tab"] == "daily_prep"
    assert state["prep_clicks"] == 2
    assert title_hit is not None and title_hit.center == (848, 325)
    assert go_hit is not None and go_hit.center == (870, 460)

    _click_card_go(ctx, frame, spec, title_hit, go_hit)
    assert inp.actions[-1]["kind"] == "click"
    assert inp.actions[-1]["x"] == 870 and inp.actions[-1]["y"] == 460


def test_unknown_layout_title_without_go_does_not_early_return_before_category_switch():
    """防御回归：即便未知非标准页不含「培养目标」关键词，只要初始未检出匹配「前往」，也不得跳过左栏切分类直接早退。"""
    from svhp.tasks.stamina import ROI_CARDS_AREA, _ensure_category_and_locate, resolve_stamina_target

    spec = resolve_stamina_target("实战锻炼")
    state = {"switched": False}

    class _UnknownLayoutOcr:
        def read(self, _img, *, roi=None):
            if roi == ROI_LEFT_CATS:
                return [_box("日常筹备", 350, 424)]
            if not state["switched"]:
                if roi == ROI_CARDS_AREA:
                    # 无培养目标关键词，但布局异常（标题在偏离位且「前往」在远端右侧）
                    return [_box("实战锻炼", 656, 646), _box("前往", 1524, 646)]
                return []
            if roi == ROI_PREP_CARDS:
                return [_box("实战锻炼", 848, 325), _box("前往", 870, 460)]
            return []

    class _Inp(DryRunInput):
        def click(self, x: int, y: int, *, button: str = "left", hold_s: float = 0.04) -> None:
            super().click(x, y, button=button, hold_s=hold_s)
            if 300 <= x <= 420 and 390 <= y <= 460:
                state["switched"] = True

    inp = _Inp()
    s_fn, c_fn = _fast_clock()
    ctx = BotContext(_DummySource(), ocr=_UnknownLayoutOcr(), input_backend=inp, dry_run=False, sleep_fn=s_fn, clock_fn=c_fn)
    _, title_hit, go_hit = _ensure_category_and_locate(ctx, ctx.grab(), spec)
    assert state["switched"] is True
    assert title_hit is not None and title_hit.center == (848, 325)
    assert go_hit is not None and go_hit.center == (870, 460)
