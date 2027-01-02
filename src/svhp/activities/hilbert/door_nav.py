"""希尔伯特旅馆寻门。按房型选门，校正俯仰与左越肩视差，再跟踪本次门牌直行。

门的材质、形状和角色轮廓不参与选门。只有走近后浮标出画才考虑近距门洞兜底。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from svhp.capture import BlackFrameError
from svhp.config import is_high_performance_mode
from svhp.engine import BotContext
from svhp.vision import OcrEngine, find_text

from .door_tracking import LabelLock, estimate_pitch, read_nav_labels
from .vision import (
    DoorMarker,
    HilbertLayout,
    InteractPromptOption,
    NearPortal,
    _parse_room_progress_from_lines,
    detect_near_golden_portal,
    find_interact_prompt,
    find_interact_prompt_options,
    find_quick_interact_options,
    find_world_beacon,
    has_door_task,
    parse_room_progress,
    parse_interact_prompt_options,
)

log = logging.getLogger("svhp")

# 仅用于浮标已经出画的近门救援，不作为正常前进的瞄准点。
CHAR_X_NORM = 0.365

# 极限兜底超时（秒）：仅当门不在眼前且长时间完全无法脱困时才考虑最后兜底脱离卡死
_EXTREME_STUCK_TIMEOUT_S = 75.0
_SCAN_BUDGET_S = 5.0  # 单个站位连续看不到门牌的时间上限，下一次观测仍优先处理门牌。
# 各步相对起始俯仰的试探位移。在最大偏移处多看两个方向，覆盖转身后的大厅，再分两步回正。
_SCAN_PITCH_OFFSETS = (0, 1440, 2880, 2880, 2880, 1440, 0, 0, 0)

# 航位推算粗估常量（左越肩视角水平视野约 90°，直行移速约 4.2m/s，横/后移约 3.4m/s）
_FOV_H_DEG = 90.0
_WALK_SPEED_FWD = 4.2
_WALK_SPEED_SIDE = 3.4


_SUPPLY_PROMPTS = ("购买", "恢复生命值")
_PRE_INTERACT_PROMPTS = ("开启战斗", "开启事件")
_INTERACT_F_INTERVAL_S = 0.09


def supply_target(options: list[InteractPromptOption], *, buy: bool, heal: bool) -> str | None:
    """同时出现时优先购买，禁用或已经处理的选项不再触发。"""
    if buy and any(o.label == "购买" for o in options):
        return "购买"
    if heal and any(o.label == "恢复生命值" for o in options):
        return "恢复生命值"
    return None


def select_and_press_interact(
    ctx: BotContext,
    target: str,
    layout: HilbertLayout,
    *,
    initial_options: list[InteractPromptOption] | None = None,
    max_scrolls: int = 3,
    wait_after: bool = True,
) -> bool:
    """复用命中帧，目标已选中就立即按 F，多行时先滚轮选中目标。"""
    if ctx.dry_run:
        if initial_options is not None and not any(o.label == target for o in initial_options):
            return False
        ctx.input.press("F", hold_s=0.08)
        return True

    opts = initial_options
    supply = target in _SUPPLY_PROMPTS
    for step in range(max_scrolls + 2):
        ctx.check_stop()
        if opts is None:
            try:
                f = ctx.grab()
            except BlackFrameError:
                ctx.sleep(0.08)
                continue
            read_options = find_quick_interact_options if supply else find_interact_prompt_options
            opts = read_options(f.image, ctx.ocr, layout=layout)
        hit = next((o for o in opts if o.label == target), None)
        if hit is None:
            return False
        if hit.selected or len(opts) == 1:
            log.info("希尔伯特旅馆：交互项「%s」已选中（选项数=%d），按 F 确认", target, len(opts))
            ctx.press("F", hold_s=0.05 if supply or not wait_after else 0.08, cooldown_s=0.0)
            if not supply and wait_after:
                ctx.sleep(0.60)
            return True
        if step >= max_scrolls + 1:
            log.warning("希尔伯特旅馆：多次滚轮后仍未确认「%s」高亮选中，重新观察", target)
            return False
        selected = next((o for o in opts if o.selected), None)
        if selected is not None:
            clicks = 1 if hit.center[1] < selected.center[1] else -1
        else:
            clicks = -1 if step < max_scrolls else 1
        log.info("希尔伯特旅馆：交互列表存在多选项，滚轮切换至「%s」（clicks=%d）", target, clicks)
        ctx._guard_live_input(need_foreground=True)
        if hasattr(ctx.input, "scroll_wheel"):
            ctx.input.scroll_wheel(clicks)
        else:
            ctx.input.scroll(0, 0, clicks)
        ctx.sleep(0.075 if supply else 0.12)
        opts = None
    return False


def _press_supply(
    ctx: BotContext, layout: HilbertLayout, options: list[InteractPromptOption], target: str | None,
) -> str:
    if target and select_and_press_interact(ctx, target, layout, initial_options=options):
        return "shop_opened" if target == "购买" else "healed"
    return "continued"


def _move_pressing_interact(
    ctx: BotContext, key: str, duration_s: float, prompts: tuple[str, ...], layout: HilbertLayout,
    *, lock: LabelLock | None = None,
) -> str | None:
    """已锁定可交互目标。起步即连按 F，只有识别到对应提示才返回命中。"""
    if ctx.dry_run:
        hold_keys(ctx, (key,), duration_s, cooldown_s=0.0)
        return None
    ctx._guard_live_input(need_foreground=True)
    supply = prompts[0] in _SUPPLY_PROMPTS
    pre_interact = prompts[0] in _PRE_INTERACT_PROMPTS
    log.info("希尔伯特旅馆：靠近「%s」，按住 %s 连按 F", prompts[0], key)
    start = ctx._clock()
    end = start + duration_s
    track_until = start + (2.4 if pre_interact else 1.15)
    missed_task = False
    ctx.input.key_down(key)
    try:
        while True:
            ctx._guard_live_input(need_foreground=True)
            next_press = ctx._clock() + _INTERACT_F_INTERVAL_S
            # 第一下在首次抓帧之前。后续将截图和小区域 OCR 放在两次按键的间隙。
            ctx.input.press("F", hold_s=0.035)
            try:
                frame = ctx.grab()
                opts = find_quick_interact_options(frame.image, ctx.ocr, layout=layout)
                if (
                    "购买" in prompts and len(opts) == 1 and opts[0].label == "恢复生命值"
                    and opts[0].center[1] < frame.image.shape[0] * 0.505
                ):
                    # 只有上排时，下排购买可能还在淡入。
                    frame = ctx.grab()
                    opts = find_quick_interact_options(frame.image, ctx.ocr, layout=layout)
            except BlackFrameError:
                return None
            if opts:
                labels = {o.label for o in opts}
                target = next((p for p in prompts if p in labels), None)
                if target and select_and_press_interact(ctx, target, layout, initial_options=opts, wait_after=False):
                    return target
                return None
            # 预按成功时可能根本拍不到 F 提示。换页后不再发按键。
            if supply:
                title = ctx.ocr.read(frame.image, roi=layout.roi_shop_title, use_cache=False)
                if find_text(title, "商店", exact=True) is not None:
                    return None
            else:
                task = ctx.ocr.read(frame.image, roi=layout.roi_door_task, use_cache=False)
                still_here = find_text(task, "与目标交互" if pre_interact else ("交互后结算", "选择一扇门", "扇门进入下"))
                if not still_here and (task or missed_task):
                    return None
                missed_task = not still_here
            now = ctx._clock()
            # 同一浮标仍在前方时续走，省去停步后重新识别的时间。目标出画或偏离时不再续走。
            if key == "W" and lock is not None and now < track_until:
                marker = lock.locate(frame.image)
                if marker is not None:
                    x, y = marker.center
                    if 0.31 < x / frame.image.shape[1] < 0.54 and y > 0.14 * frame.image.shape[0]:
                        end = min(track_until, max(end, now + 0.18))
            if now >= end:
                return None
            if next_press > now:
                ctx.sleep(min(end, next_press) - now)
            if ctx._clock() >= end:
                return None
    finally:
        ctx.input.key_up(key)


def _read_door_status(
    image: np.ndarray,
    ocr: OcrEngine,
    layout: HilbertLayout,
    *,
    watch_interact: bool,
) -> tuple[bool, bool, tuple[int, int] | None, list[InteractPromptOption]]:
    """低频复核任务文字与交互项。门牌跟踪不需要每次都做全画面 OCR。"""
    if isinstance(ocr, OcrEngine):
        reqs = [("hud", layout.roi_run_hud, 0.75)]
        if watch_interact:
            reqs.append(("interact", layout.roi_interact_prompt, 1.0))
        res = ocr.read_many(image, reqs, use_cache=False)
        lines = res["hud"]
        opts = parse_interact_prompt_options(res.get("interact", []), image) if watch_interact else []
    else:
        lines = ocr.read(image, roi=layout.roi_run_hud)
        opts = find_interact_prompt_options(image, ocr, layout=layout) if watch_interact else []
    still = has_door_task(lines)
    next_task = find_text(
        lines, ["与目标交互", "开启战斗", "开启事件", "退房离店", "击败", "结算本局"], min_confidence=0.65,
    )
    return still, next_task is not None, _parse_room_progress_from_lines(lines), opts


def _wrap_deg(deg: float) -> float:
    """将角度归一化至 [-180, 180)。"""
    return (float(deg) + 180.0) % 360.0 - 180.0


def _estimate_door_distance_m(y_norm: float) -> float:
    """根据门牌在 1920×1080 屏幕上的垂直归一化位置粗估门到角色的水平距离（米）。

    实机参考：远景大厅门 y≈0.43 (~15m)，中距 y≈0.28 (~8m)，近距 y≈0.18 (~4.2m)，贴门 y≈0.11 (~2.4m)。
    """
    y = max(0.06, min(0.50, float(y_norm)))
    return max(2.0, min(18.0, 2.0 + (y - 0.08) * 38.0))


@dataclass
class TrackedDoor:
    """房间局部坐标系下记住的一扇出口门（原点为进入选门态时的初始站位）。"""

    kind: str
    wx: float               # 局部东向坐标（向右为正，米）
    wz: float               # 局部北向坐标（初始面朝方向为正，米）
    last_y_norm: float      # 最近一次观测时的屏幕垂直高度
    observations: int = 1


@dataclass
class DoorMemory:
    """轻量门位记忆与相对航向定位模块（纯视觉 + 航位推算，彻底告别丢视野后反复转圈）。

    原理：
    - 跟踪本房内每次视角转向（累计 yaw_deg）与方向键移动（粗估局部 2D 坐标 pos_x, pos_z）；
    - 每次看到门牌或近距金门时，把门投影到局部平面并融合记录到 doors 列表；
    - 一旦因绕障、贴门柱或门牌飞出顶边导致视野丢失，直接计算记住的目标门相对当前朝向的偏航角，
      一键精准回看该方向，无需再原地转 360° 瞎找！
    """

    pos_x: float = 0.0
    pos_z: float = 0.0
    yaw_deg: float = 0.0
    doors: list[TrackedDoor] = field(default_factory=list)
    recall_tries: int = 0

    def reset(self) -> None:
        self.pos_x = 0.0
        self.pos_z = 0.0
        self.yaw_deg = 0.0
        self.doors.clear()
        self.recall_tries = 0

    def on_turn(self, total_px: int, px_per_norm: float) -> None:
        """同步记录相对鼠标水平转向带来的航向变化。"""
        if total_px == 0:
            return
        scale = max(900.0, float(px_per_norm))
        self.yaw_deg = _wrap_deg(self.yaw_deg + (float(total_px) / scale) * _FOV_H_DEG)

    def on_move(self, keys: tuple[str, ...], duration_s: float) -> None:
        """同步按当前航向与按键时长估算局部平面位移。"""
        dur = max(0.0, float(duration_s))
        if dur <= 0.0 or not keys:
            return
        local_fwd = 0.0
        local_right = 0.0
        for raw in keys:
            k = str(raw).upper()
            if k == "W":
                local_fwd += 1.0
            elif k == "S":
                local_fwd -= 1.0
            elif k == "D":
                local_right += 1.0
            elif k == "A":
                local_right -= 1.0
        mag = math.hypot(local_fwd, local_right)
        if mag <= 1e-6:
            return
        speed = _WALK_SPEED_FWD if local_fwd > 0 else _WALK_SPEED_SIDE
        step = speed * dur
        nf = local_fwd / mag
        nr = local_right / mag
        rad = math.radians(self.yaw_deg)
        sin_y, cos_y = math.sin(rad), math.cos(rad)
        # 世界局部坐标：前方为 (sin(yaw), cos(yaw))，右方为 (cos(yaw), -sin(yaw))
        self.pos_x += step * (nf * sin_y + nr * cos_y)
        self.pos_z += step * (nf * cos_y - nr * sin_y)

    def observe_marker(self, marker: DoorMarker, y_norm: float, dx_norm: float) -> None:
        """用与行进相同的俯仰、视差校正结果记住门位，丢失时按该方向回看。"""
        dist = _estimate_door_distance_m(y_norm)
        rel_deg = dx_norm * _FOV_H_DEG
        world_rad = math.radians(_wrap_deg(self.yaw_deg + rel_deg))
        wx = self.pos_x + dist * math.sin(world_rad)
        wz = self.pos_z + dist * math.cos(world_rad)

        for td in self.doors:
            if td.kind == marker.kind and math.hypot(td.wx - wx, td.wz - wz) <= 5.5:
                # 越近观测越精准，给予更高融合权重
                w = 0.65 if y_norm < 0.22 else 0.45
                td.wx = td.wx * (1.0 - w) + wx * w
                td.wz = td.wz * (1.0 - w) + wz * w
                td.last_y_norm = y_norm
                td.observations += 1
                self.recall_tries = 0
                return

        self.doors.append(TrackedDoor(kind=marker.kind, wx=wx, wz=wz, last_y_norm=y_norm))
        self.recall_tries = 0

    def best_target_bearing(
        self,
        priority: tuple[str, ...],
        *,
        deprioritized: set[str] | None = None,
    ) -> tuple[TrackedDoor, float, float] | None:
        """从记忆库中选出最高优先级目标门，返回 ``(door, need_turn_deg, dist_m)``。"""
        if not self.doors:
            return None
        rank_map = {name: idx for idx, name in enumerate(priority)}
        bad = deprioritized or set()
        best = min(
            self.doors,
            key=lambda d: (
                1 if d.kind in bad else 0,
                rank_map.get(d.kind, 999),
                math.hypot(d.wx - self.pos_x, d.wz - self.pos_z),
            ),
        )
        dx = best.wx - self.pos_x
        dz = best.wz - self.pos_z
        dist = math.hypot(dx, dz)
        target_yaw = math.degrees(math.atan2(dx, dz)) if dist > 0.25 else self.yaw_deg
        need_turn = _wrap_deg(target_yaw - self.yaw_deg)
        return best, need_turn, dist


def frame_scene_thumb(image: np.ndarray) -> np.ndarray | None:
    """生成用于物理卡墙检测的纯场景缩略图（屏蔽中左角色身体与飘动长发，只对比左右墙柱与地面）。"""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    left_band = image[int(h * 0.26):int(h * 0.78), int(w * 0.04):int(w * 0.19)]
    right_band = image[int(h * 0.26):int(h * 0.78), int(w * 0.52):int(w * 0.92)]
    if left_band.size == 0 or right_band.size == 0:
        return None
    merged = np.concatenate([left_band, right_band], axis=1)
    gray = cv2.cvtColor(merged, cv2.COLOR_BGR2GRAY) if merged.ndim == 3 else merged
    return cv2.resize(gray, (160, 80), interpolation=cv2.INTER_AREA)


def scene_motion_diff(prev_thumb: np.ndarray | None, cur_thumb: np.ndarray | None) -> float | None:
    """计算纯场景缩略图帧差（跳过纯色合成测试帧），越小表示越可能顶在障碍物上原地不动。"""
    if prev_thumb is None or cur_thumb is None or prev_thumb.shape != cur_thumb.shape:
        return None
    if float(prev_thumb.std()) <= 2.0:
        return None
    return float(np.mean(np.abs(cur_thumb.astype(np.float32) - prev_thumb.astype(np.float32))))


def turn_camera_px(
    ctx: BotContext, total_px: int, *, chunk_max: int = 480, cooldown_s: float = 0.06,
    sweep_dy: int | None = None,
) -> None:
    """环视时同步调整俯仰，沿同一直线连续分段移动。对准与冲刺保留原有的精调节奏。"""
    total_y = sweep_dy or 0
    extent = max(abs(total_px), abs(total_y))
    if not extent:
        return
    step_limit = max(120, abs(int(chunk_max)))
    left = extent
    sent_x = sent_y = 0
    raw_move = getattr(ctx.input, "move_rel", None)
    use_paced = False
    if raw_move is not None and not ctx.dry_run:
        import inspect

        try:
            use_paced = "steps" in inspect.signature(raw_move).parameters
        except (TypeError, ValueError):
            use_paced = False
    while left > 0:
        chunk = min(step_limit, left)
        left -= chunk
        x = round(total_px * (extent - left) / extent)
        y = round(total_y * (extent - left) / extent)
        dx, dy = x - sent_x, y - sent_y
        sent_x, sent_y = x, y
        cd = cooldown_s if left == 0 else (0.0 if sweep_dy is not None else 0.015)
        if use_paced:
            ctx._guard_live_input(need_foreground=True)
            # 大范围环视可加大步幅，近门精调保留小步以控制惯性。
            stride = 96 if sweep_dy is not None or extent >= 1200 else 40
            steps = max(2, min(16, (chunk + stride - 1) // stride)) if chunk >= 40 else 1
            log.info("[实机] 视角移动 rel=(%d, %d) steps=%d", dx, dy, steps)
            raw_move(dx, dy, steps=steps)
            if cd > 0:
                ctx.sleep(cd)
        else:
            ctx.move_rel(dx, dy, cooldown_s=cd)


def hold_keys(
    ctx: BotContext,
    keys: tuple[str, ...],
    duration_s: float,
    *,
    cooldown_s: float = 0.08,
) -> None:
    """安全按住单个或多个方向组合键（如 W+D 斜跑），异常/F8 急停时必逆序释放所有按键。"""
    clean = tuple(str(k).upper() for k in keys if str(k).strip())
    if not clean:
        return
    if len(clean) == 1:
        ctx.hold_key(clean[0], duration_s, cooldown_s=(cooldown_s if not ctx.dry_run else 0.0))
        return
    ctx._guard_live_input(need_foreground=True)
    pressed: list[str] = []
    try:
        for k in clean:
            ctx.input.key_down(k)
            pressed.append(k)
        if not ctx.dry_run and duration_s > 0:
            ctx.sleep(duration_s)
    finally:
        for k in reversed(pressed):
            ctx.input.key_up(k)
        if cooldown_s > 0 and not ctx.dry_run:
            ctx.sleep(cooldown_s)


def select_best_door(
    markers: list[DoorMarker],
    priority: tuple[str, ...],
    *,
    deprioritized: set[str] | None = None,
) -> DoorMarker | None:
    """按用户配置的门牌优先级选出最佳目标门（某门多次受阻被降权且有其他门可选时自动换门）。"""
    if not markers:
        return None
    rank_map = {name: idx for idx, name in enumerate(priority)}
    bad = deprioritized or set()
    return min(
        markers,
        key=lambda m: (1 if m.kind in bad else 0, rank_map.get(m.kind, 999), abs(m.center[0] - 930)),
    )


def door_target_x_norm(y_norm: float) -> float:
    """左越肩 TPS 实测视差曲线：中远距 (y>=0.28) 对准 0.490，近距 (y<=0.12) 温和左移至 0.472。

    实测证实：角色按 W 会沿屏幕中心消失点 (x≈0.500) 收敛（12m 零漂移点 0.488，6m 处 0.475，
    4m 处 0.464）。因镜头俯仰也会改变 y_norm，故下限保守钳在 0.472，避免误判近距过矫撞右墙。
    """
    t = max(0.0, min(1.0, (float(y_norm) - 0.12) / 0.16))
    return 0.472 + 0.018 * t


def approach_target_x(
    ctx: BotContext,
    cx: int,
    frame_w: int,
    *,
    walk_s: float = 0.75,
    px_per_norm: float = 4800.0,
) -> None:
    """远距信标（住宿激励/金光门洞/退房离店）对准并拉近距离：大偏斜转视角，中偏斜直接斜跑靠近。"""
    dx_norm = (cx / max(1.0, float(frame_w))) - 0.48
    if abs(dx_norm) > 0.16:
        turn_px = max(-2400, min(2400, int(round(dx_norm * min(8000.0, px_per_norm)))))
        turn_camera_px(ctx, turn_px, cooldown_s=0.10 if not ctx.dry_run else 0.0)
        hold_keys(ctx, ("W",), walk_s, cooldown_s=0.10)
    elif abs(dx_norm) > 0.06:
        side = "D" if dx_norm > 0 else "A"
        hold_keys(ctx, ("W", side), walk_s, cooldown_s=0.10)
    else:
        hold_keys(ctx, ("W",), walk_s, cooldown_s=0.10)


@dataclass
class DoorNavigator:
    """单房寻门、门位记忆定位与分场景物理脱困状态机（跨房保留鼠标灵敏度，绝不滥用脱离卡死）。"""

    px_per_norm: float = 4800.0
    memory: DoorMemory = field(default_factory=DoorMemory)
    survey_pending: bool = False
    prev_nav_thumb: np.ndarray | None = None
    stuck_streak: int = 0
    scan_step: int = 0
    scan_started_at: float | None = None
    probe_offset: int = 0
    reposition_step: int = 0
    prev_align_dx: float | None = None
    prev_align_turn: int = 0
    prev_align_kind: str | None = None
    align_rechecking: bool = False
    align_tries: int = 0
    door_walk_steps: int = 0
    recovery_count: int = 0
    unstuck_used_in_room: int = 0
    approached_door_recently: bool = False
    last_door_dx: float = 0.0
    last_target_kind: str | None = None
    blind_approach_tries: int = 0
    portal_servo_tries: int = 0
    room_entered_at: float | None = None
    deprioritized_doors: set[str] = field(default_factory=set)
    camera_wide: bool = False
    pitch_deg: float | None = None
    pitch_tries: int = 0
    room_progress: tuple[int, int] | None = None
    merchant_lock: LabelLock | None = None

    def mark_post_reward_survey(self) -> None:
        """奖励领取等待结束后标记：进入选门态先原地观察/定位门位再开始移动。"""
        self.survey_pending = True

    def reset_room(self, *, reset_unstuck_quota: bool = True) -> None:
        """进入新房间或脱离卡死归位后重置本房临时寻门状态（保留已校准的鼠标灵敏度）。"""
        self.memory.reset()
        self.merchant_lock = None
        self.camera_wide = False
        self.pitch_deg = None
        self.pitch_tries = 0
        self.room_progress = None
        self.survey_pending = False
        self.prev_nav_thumb = None
        self.stuck_streak = 0
        self.scan_step = 0
        self.scan_started_at = None
        self.probe_offset = 0
        self.reposition_step = 0
        self.prev_align_dx = None
        self.prev_align_turn = 0
        self.prev_align_kind = None
        self.align_rechecking = False
        self.align_tries = 0
        self.door_walk_steps = 0
        self.recovery_count = 0
        if reset_unstuck_quota:
            self.unstuck_used_in_room = 0
        self.approached_door_recently = False
        self.last_door_dx = 0.0
        self.last_target_kind = None
        self.blind_approach_tries = 0
        self.portal_servo_tries = 0
        self.room_entered_at = None
        self.deprioritized_doors.clear()

    def _turn(
        self, ctx: BotContext, total_px: int, *, cooldown_s: float | None = None, sweep_dy: int | None = None,
    ) -> None:
        """旋转视角并同步记入局部航向记忆（纯转视角不是走路，清空卡墙帧差缓存防低灵敏度误判撞墙）。"""
        cd = (0.04 if is_high_performance_mode() else 0.10) if cooldown_s is None else cooldown_s
        turn_camera_px(ctx, total_px, cooldown_s=(cd if not ctx.dry_run else 0.0), sweep_dy=sweep_dy)
        self.memory.on_turn(total_px, self.px_per_norm)
        self.prev_nav_thumb = None

    def _move(self, ctx: BotContext, keys: tuple[str, ...], duration_s: float, *, cooldown_s: float | None = None) -> None:
        """执行方向键移动并同步估算局部 2D 坐标位移。"""
        cd = (0.04 if is_high_performance_mode() else 0.08) if cooldown_s is None else cooldown_s
        hold_keys(ctx, keys, duration_s, cooldown_s=cd)
        self.memory.on_move(keys, duration_s)

    def _prepare_camera(self, ctx: BotContext, frame, layout: HilbertLayout):
        """每房只拉远一次。交互列表可能占用滚轮，此时保持原样。"""
        if self.camera_wide or ctx.dry_run or frame.source not in ("wgc", "mss"):
            return frame
        if self.room_progress is None:
            self.room_progress = parse_room_progress(frame.image, ctx.ocr, layout=layout)
        wheel = getattr(ctx.input, "scroll_wheel", None)
        if wheel is None or find_interact_prompt_options(frame.image, ctx.ocr, layout=layout):
            return frame
        for _ in range(12):
            ctx._guard_live_input(need_foreground=True)
            wheel(-1)
            ctx.sleep(0.012)
        ctx.sleep(0.18)
        self.camera_wide = True
        return ctx.grab()

    def _level_view(self, ctx: BotContext, image: np.ndarray, *, has_marker: bool, sweeping: bool = False) -> bool:
        """优先使用实测俯角。寻门时把无参照的试探交给环视，避免贴墙时反复原地抬头低头。"""
        if not self.camera_wide:
            return False
        if self.pitch_deg is not None and -4 <= self.pitch_deg <= 10:
            return False
        self.pitch_deg = estimate_pitch(image)
        if self.pitch_deg is not None:
            self.probe_offset = 0
        if self.pitch_deg is None:
            if has_marker or sweeping or (self.pitch_tries and not self.probe_offset):
                return False
            # 退房走独立流程，没有水平快扫。一次抬头试探无果就回到原高度。
            dy = -self.probe_offset if self.probe_offset else -1600
            self.probe_offset += dy
        elif -4 <= self.pitch_deg <= 10 or self.pitch_tries >= 3:
            return False
        else:
            dy = int(np.clip((4.0 - self.pitch_deg) * 78, -1920, 1920))
        self.pitch_tries += 1
        angle = "未见足够竖线" if self.pitch_deg is None else f"{self.pitch_deg:.1f}°"
        log.info("希尔伯特旅馆：调整俯仰（%s，移动 %d）", angle, dy)
        while dy:
            chunk = max(-480, min(480, dy))
            dy -= chunk
            ctx.move_rel(0, chunk, cooldown_s=0.0 if dy else 0.10)
        self.pitch_deg = None
        self.prev_nav_thumb = None
        self.prev_align_turn = 0
        return True

    def _aim(self, marker: DoorMarker, image: np.ndarray) -> tuple[float, float]:
        return self.aim_at(marker.center, image)

    def aim_at(self, center: tuple[int, int], image: np.ndarray) -> tuple[float, float]:
        """返回折算至轻微俯视的纵坐标、相对角色前进轴的横向误差。"""
        h, w = image.shape[:2]
        x, y = center[0] / w, center[1] / h
        if not self.camera_wide:
            return y, x - door_target_x_norm(y)
        # 同一深度下，越肩横向偏移和门牌到地平线的距离都近似正比于 1/Z。
        # 先减掉俯仰引起的整体位移，再把视差限制在可通行的范围。
        pitch = self.pitch_deg if self.pitch_deg is not None else 4.0
        horizon = 0.5 - 0.80 * math.tan(math.radians(pitch))
        rise = horizon - y
        target = 0.5 - max(0.010, min(0.092, rise * 0.20))
        return 0.44 - rise, x - target

    def approach_interaction(
        self,
        ctx: BotContext,
        frame,
        center: tuple[int, int],
        prompts: tuple[str, ...],
        layout: HilbertLayout,
        *,
        portal_body: bool = False,
        press_on_hit: bool = False,
        prepress: bool = True,
    ) -> str | None:
        """大角度先转再看，近距短步。已确认且允许交互的目标起步就连按 F。"""
        y, dx = self.aim_at(center, frame.image)
        merchant = "购买" in prompts
        if portal_body:
            # 极远时只有门体，没有上方浮标。不能把门体中心的高度当成门牌高度。
            dx = center[0] / frame.image.shape[1] - 0.48
        elif merchant and y <= 0.30:
            # 商人头顶的字比门牌低。靠近时让商人向越肩角色一侧靠拢，避免擦肩而过。
            target_x = max(0.36, 0.45 - (0.30 - y) * 0.5)
            dx = center[0] / frame.image.shape[1] - target_x
        elif not self.camera_wide and y < 0.24:
            # 交互点比门口更近，越肩视差也更大。目标从远处的屏幕中线移向左侧角色。
            dx = center[0] / frame.image.shape[1] - (0.48 - min(0.12, (0.24 - y) * 0.70))
        # 宝箱、柜台的浮标升到顶部时，角色已与交互点接近平行。
        # 此时继续向前会擦肩而过，先沿屏幕横向小步靠近。
        near_side = not portal_body and y < (0.245 if merchant else 0.17) and 0.065 < abs(dx) < 0.30
        if not near_side and abs(dx) > (0.035 if y >= 0.22 else 0.05):
            self._turn(ctx, self._steer_px(dx, running=False), cooldown_s=0.04 if merchant else 0.14)
            if abs(dx) > 0.08:
                return None
        if near_side:
            key = "D" if dx > 0 else "A"
            duration = min(0.28, abs(dx) * 1.5)
        else:
            key = "W"
            duration = 1.15 if y >= 0.33 else (0.62 if y >= 0.23 else 0.28)
        if merchant:
            duration = min(duration, 0.24 if y < 0.245 else (0.42 if y < 0.33 else 0.75))
        if press_on_hit and prepress and not portal_body:
            return _move_pressing_interact(
                ctx, key, duration, prompts, layout, lock=self.merchant_lock if merchant else None,
            )
        return move_watching_interact(
            ctx, (key,), duration, prompts, layout, poll_s=0.035, press_on_hit=press_on_hit,
        )

    def _steer_px(self, error: float, *, running: bool) -> int:
        """小幅相对位移响应弱，按短脉冲的实测响应补偿，运动中限制单次修正量。"""
        magnitude = abs(error) * self.px_per_norm
        if magnitude < 480:
            magnitude = math.sqrt(magnitude * 480)
        if running:
            magnitude = min(300, magnitude * 0.76)
        return int(math.copysign(min(2200, round(magnitude)), error))

    def _update_turn_gain(self, dx_norm: float, door_kind: str | None = None) -> None:
        """闭环自校准鼠标灵敏度：仅在观测到同一扇门时更新，并限幅在 [1500, 14000] 兼容高/低灵敏度与指针加速。"""
        if self.prev_align_dx is None or self.prev_align_turn == 0:
            return
        if door_kind is not None and self.prev_align_kind is not None and door_kind != self.prev_align_kind:
            # 切换到了另一扇门，严禁跨门求差导致灵敏度增益暴涨
            return
        delta_dx = self.prev_align_dx - dx_norm
        if delta_dx * self.prev_align_turn > 0 and abs(delta_dx) >= 0.006:
            observed = max(1500.0, min(14000.0, abs(self.prev_align_turn / delta_dx)))
            self.px_per_norm = max(1500.0, min(14000.0, self.px_per_norm * 0.45 + observed * 0.55))
        elif abs(self.prev_align_turn) >= 240 and abs(delta_dx) < 0.004 and dx_norm * self.prev_align_dx > 0:
            self.px_per_norm = min(14000.0, self.px_per_norm * 1.25)
        elif dx_norm * self.prev_align_dx < 0 or abs(dx_norm) > abs(self.prev_align_dx) + 0.015:
            self.px_per_norm = max(1500.0, self.px_per_norm * 0.70)

    def _sprint_toward_door(
        self,
        ctx: BotContext,
        *,
        target_kind: str,
        init_y_norm: float,
        init_dx_norm: float,
        door_priority: tuple[str, ...],
        layout: HilbertLayout,
        ignore_supply_shop: bool = False,
        watch_shop_interact: bool = False,
        watch_heal_interact: bool = False,
        max_duration_s: float = 5.0,
        lock: LabelLock | None = None,
        stop_y_norm: float | None = None,
    ) -> str:
        """实机高速闭环冲刺穿门：持续按住 W + 轻点 Shift 冲刺，途中不停步动态纠偏并直穿进门。

        返回：
        - ``"entered"``：已成功穿过传送门进入下一房间；
        - ``"sim_arrived"``：模拟模式下已抵达安全停门线 ``stop_y_norm``，已立即松键停步（绝不进门）；
        - ``"shop_opened"``：途中触发 `[F] 购买`，已按 F 打开补给商店；
        - ``"healed"``：途中触发 `[F] 恢复生命值`，已按 F 回血；
        - ``"stuck"``：途中遇木箱/门框连续两拍静止，已立刻松键交给脱困；
        - ``"continued"``：本段冲刺结束（仍留在选门态），交由下一拍继续微调。
        """
        ctx.check_stop()
        ctx._guard_live_input(need_foreground=True)
        # 房内商人走专用接近逻辑。房外同名出口仍按普通门直穿，模拟停门不触发交互。
        if watch_shop_interact and target_kind == "补给商店" and stop_y_norm is None:
            prompts = _SUPPLY_PROMPTS if watch_heal_interact else ("购买",)
            hit = _move_pressing_interact(ctx, "W", min(max_duration_s, 0.75), prompts, layout)
            if hit == "购买":
                return "shop_opened"
            return "healed" if hit == "恢复生命值" else "continued"
        t0 = ctx._clock()
        watch_any = bool(watch_shop_interact or watch_heal_interact) and stop_y_norm is None
        watch_supply = watch_any and target_kind == "补给商店"
        deadline = t0 + max(0.6 if stop_y_norm is not None else 1.0, float(max_duration_s))
        last_hud_check = last_motion_check = last_frame_time = t0
        last_steer = t0 - 1.0
        last_ocr = t0
        last_stamp = last_move = None
        missing_hud = False
        last_y = float(init_y_norm)
        last_dx = float(init_dx_norm)
        lost_since: float | None = None
        stuck_ticks = 0
        prev_thumb = self.prev_nav_thumb

        if stop_y_norm is not None and init_y_norm <= stop_y_norm:
            self.last_door_dx = init_dx_norm
            return "sim_arrived"

        log.info(
            "希尔伯特旅馆：锁定门牌「%s」(dx=%.3f, y=%.2f)，启动纯 W 闭环%s...",
            target_kind,
            init_dx_norm,
            init_y_norm,
            "模拟逼近" if stop_y_norm is not None else "冲刺直穿",
        )
        moving = True

        def release_forward() -> None:
            nonlocal moving
            if moving:
                ctx.input.key_up("W")
                moving = False
                self.memory.on_move(("W",), ctx._clock() - (last_move if last_move is not None else t0))

        ctx.input.key_down("W")
        try:
            if init_y_norm >= 0.24 and stop_y_norm is None:
                ctx.input.press("SHIFT", hold_s=0.03)
            while ctx._clock() < deadline:
                ctx._guard_live_input(need_foreground=True)
                try:
                    f = ctx.grab()
                except BlackFrameError:
                    # 切场黑帧期间不继续跑，交回外层重新识别。
                    return "continued"
                if f.source == "wgc" and f.timestamp == last_stamp:
                    if ctx._clock() - last_frame_time >= 0.35:
                        log.info("希尔伯特旅馆：画面未更新，先停止前进再复核")
                        return "continued"
                    ctx.sleep(0.012)
                    continue
                last_stamp = f.timestamp
                img = f.image
                now = last_frame_time = ctx._clock()

                # 进补给房时，不让门牌跟踪、房号 OCR 和 HUD 轮询间隔挡住短暂的回血提示。
                if watch_supply:
                    opts = find_quick_interact_options(img, ctx.ocr, layout=layout)
                    target = supply_target(opts, buy=watch_shop_interact, heal=watch_heal_interact)
                    if target:
                        return _press_supply(ctx, layout, opts, target)

                pick = lock.locate(img) if lock is not None else None
                same_room_hud = False
                hud_interval = 0.22 if pick is None or watch_shop_interact else 0.50
                if missing_hud:
                    hud_interval = 0.12
                if now - last_hud_check >= hud_interval or lost_since is not None:
                    last_hud_check = now
                    still_door, next_task, progress, prompt_opts = _read_door_status(
                        img, ctx.ocr, layout, watch_interact=watch_any and not watch_supply,
                    )
                    target = supply_target(prompt_opts, buy=watch_shop_interact, heal=watch_heal_interact)
                    if target:
                        return _press_supply(ctx, layout, prompt_opts, target)
                    if (
                        not still_door and not next_task and progress is None and pick is None
                        and self.approached_door_recently and stop_y_norm is None
                    ):
                        # 直接开战的房间会先清空左上任务，再在中央出现「战斗开始」。
                        # 先松键再等下一帧，避免空白过场被当成通过，也避免进入新房后继续奔跑。
                        release_forward()
                        ctx.sleep(0.12)
                        try:
                            check = ctx.grab()
                        except BlackFrameError:
                            return "continued"
                        still_door, next_task, progress, _ = _read_door_status(
                            check.image, ctx.ocr, layout, watch_interact=False,
                        )
                        if not next_task and not still_door:
                            banner = ctx.read_ocr(check, roi=layout.roi_combat_start)
                            next_task = find_text(banner, "战斗开始", min_confidence=0.75) is not None
                    changed = (
                        progress is not None and self.room_progress is not None
                        and progress[1] == self.room_progress[1] and progress[0] > self.room_progress[0]
                    )
                    if changed or (next_task and not still_door):
                        if changed:
                            self.room_progress = progress
                        elif progress is None and self.room_progress is not None:
                            # 开战倒计时会替换房号。只有新任务已确认时才推算下一房，之后以实读房号为准。
                            room, total = self.room_progress
                            if room < total:
                                self.room_progress = (room + 1, total)
                        log.info(
                            "希尔伯特旅馆：%.2fs 后确认下一房间任务或进度 %s%s",
                            ctx._clock() - t0, self.room_progress or progress,
                            "（由新任务推算）" if progress is None and self.room_progress else "",
                        )
                        self.approached_door_recently = False
                        self.blind_approach_tries = 0
                        return "entered"
                    same_room_hud = still_door and progress is not None and progress == self.room_progress
                    # 同一门牌仍在时允许一次任务漏读。两者都消失就松键，交回外层复核。
                    if not moving or (not still_door and (missing_hud or pick is None)):
                        log.info("希尔伯特旅馆：未能确认选门任务，停步复核当前页面")
                        return "continued"
                    missing_hud = not still_door

                # 不以相邻帧判卡墙。高帧率下短暂重复的画面、起步动画都很常见。
                motion_interval = now - last_motion_check
                if motion_interval >= 0.18:
                    last_motion_check = now
                    cur_thumb = frame_scene_thumb(img)
                    motion = scene_motion_diff(prev_thumb, cur_thumb)
                    prev_thumb = cur_thumb
                    # 门牌出画后，HUD 复核会拉长采样间隔。一整段仍在原房且墙面几乎不动，
                    # 已足以判定撞到门扇，不必再向前顶两次。过场、购物、演练均不走此分支。
                    if (
                        pick is None and lost_since is not None and last_y <= 0.18
                        and self.approached_door_recently and stop_y_norm is None
                        and same_room_hud
                        and motion_interval >= 0.32 and motion is not None and motion < 3.4
                    ):
                        self.last_door_dx = last_dx
                        log.info("希尔伯特旅馆：门牌出画后 %.2fs 仍在原房，场景帧差 %.2f，提前绕开门框", motion_interval, motion)
                        return "stuck"
                    stuck_ticks = stuck_ticks + 1 if motion is not None and motion < 2.0 else 0
                    if stuck_ticks >= 2:
                        log.info("希尔伯特旅馆：冲刺途中检测到前方受阻（motion=%.2f），立刻松键绕障", motion)
                        self.prev_nav_thumb = None
                        self.last_door_dx = last_dx
                        return "stuck"
                # 按首次 OCR 得到的字形、类别和轨迹锁定同一门牌。丢失时小图 OCR 重捕，绝不换房型。
                if pick is None and (lock is None or now - last_ocr >= 0.20):
                    last_ocr = now
                    doors = read_nav_labels(
                        img, ctx.ocr, layout, full_fallback=lock is None, expected_kind=target_kind,
                    )
                    same = [d for d in doors if d.kind == target_kind and not (ignore_supply_shop and d.kind == "补给商店")]
                    if same:
                        cand = min(same, key=lambda d: abs(self._aim(d, img)[1] - last_dx))
                        cand_y, cand_dx = self._aim(cand, img)
                        if abs(cand_dx - last_dx) <= 0.12 and abs(cand_y - last_y) <= 0.18:
                            pick = cand
                            lock = LabelLock.acquire(img, pick)
                if pick is not None:
                    lost_since = None
                    last_y, last_dx = self._aim(pick, img)
                    self.last_door_dx = last_dx
                    self.memory.on_move(("W",), now - t0 if last_move is None else now - last_move)
                    last_move = now
                    self.memory.observe_marker(pick, last_y, last_dx)
                    if last_y <= 0.25:
                        self.approached_door_recently = True

                    # 模拟模式安全停门：一旦到达 stop_y_norm 立即松键停步，绝不继续靠近进门
                    if stop_y_norm is not None and last_y <= stop_y_norm:
                        log.info(
                            "希尔伯特旅馆：[模拟停门] 抵达安全停门线（%s, y=%.3f <= %.3f, dx=%+.3f），立即松开 W",
                            pick.kind,
                            last_y,
                            stop_y_norm,
                            last_dx,
                        )
                        return "sim_arrived"

                    # 极近贴门且严重偏斜 -> 立刻松键交由近距横移/微退处理，绝不硬撞门板
                    if last_y < 0.18 and abs(last_dx) > 0.12:
                        self.last_door_dx = last_dx
                        return "stuck"

                    # 不追逐一两帧的噪声；越近门洞越宽，最后一小段保持航向。
                    threshold = 0.009 if last_y >= 0.24 else 0.016
                    if abs(last_dx) > threshold and last_y >= 0.08 and now - last_steer >= 0.14:
                        steer_px = self._steer_px(last_dx, running=True)
                        turn_camera_px(ctx, steer_px, cooldown_s=0.0)
                        self.memory.on_turn(steer_px, self.px_per_norm)
                        last_steer = ctx._clock()
                else:
                    if lost_since is None:
                        lost_since = now
                    # 模拟模式下丢门牌立即停步，绝不盲冲进门
                    if stop_y_norm is not None:
                        if (now - lost_since) >= 0.08:
                            log.info("希尔伯特旅馆：[模拟停门] 途中暂失门牌视野，安全松键停止")
                            break
                    # 门牌刚从顶部飞出（临门最后一米），继续按住 W 冲刺最多 0.75s 直接穿门。
                    else:
                        grace = 0.75 if last_y <= 0.26 and abs(last_dx) < 0.06 else 0.18
                        if (now - lost_since) >= grace:
                            break
                ctx.sleep(0.008)
        finally:
            release_forward()
            # 松键后的下一帧和冲刺末帧相同是正常现象，不能当作又撞了一次墙。
            self.prev_nav_thumb = None

        return "continued"

    def _servo_near_portal(self, ctx: BotContext, portal: NearPortal) -> None:
        """临门贴脸/边缘金门纯视觉伺服穿门。"""
        if portal.edge_side == "left":
            log.info(
                "希尔伯特旅馆：左边缘检测到贴脸金门（x=%.2f..%.2f），微退+左转视角对准进门",
                portal.x0_norm,
                portal.x1_norm,
            )
            self._move(ctx, ("S",), 0.45, cooldown_s=0.06)
            self._turn(ctx, -max(900, min(2400, int(round(0.32 * self.px_per_norm)))), cooldown_s=0.12)
            return
        if portal.edge_side == "right":
            log.info(
                "希尔伯特旅馆：右边缘检测到贴脸金门（x=%.2f..%.2f），微退+右转视角对准进门",
                portal.x0_norm,
                portal.x1_norm,
            )
            self._move(ctx, ("S",), 0.45, cooldown_s=0.06)
            self._turn(ctx, max(900, min(2400, int(round(0.32 * self.px_per_norm)))), cooldown_s=0.12)
            return

        inner_x0 = portal.x0_norm + 0.03
        inner_x1 = portal.x1_norm - 0.03
        if portal.is_close_giant:
            if inner_x0 <= CHAR_X_NORM <= inner_x1:
                log.info("希尔伯特旅馆：贴脸巨型金门已正对人物（x=%.2f..%.2f），直穿进门", portal.x0_norm, portal.x1_norm)
                self._move(ctx, ("W",), 0.95, cooldown_s=0.10)
                return
            if CHAR_X_NORM < inner_x0:
                shift = max(0.45, min(0.85, (portal.cx_norm - CHAR_X_NORM) * 2.2))
                log.info(
                    "希尔伯特旅馆：贴脸巨门在人物右侧（cx=%.2f，避开左门扇），微退+右移 %.2fs 后直穿",
                    portal.cx_norm,
                    shift,
                )
                self._move(ctx, ("S",), 0.45, cooldown_s=0.06)
                self._move(ctx, ("D",), shift, cooldown_s=0.06)
                self._move(ctx, ("W",), 0.95, cooldown_s=0.10)
                return
            shift = max(0.45, min(0.85, (CHAR_X_NORM - portal.cx_norm) * 2.2))
            log.info(
                "希尔伯特旅馆：贴脸巨门在人物左侧（cx=%.2f，避开右门框），微退+左移 %.2fs 后直穿",
                portal.cx_norm,
                shift,
            )
            self._move(ctx, ("S",), 0.45, cooldown_s=0.06)
            self._move(ctx, ("A",), shift, cooldown_s=0.06)
            self._move(ctx, ("W",), 0.95, cooldown_s=0.10)
            return

        offset = portal.cx_norm - CHAR_X_NORM
        if abs(offset) <= 0.08:
            log.info("希尔伯特旅馆：正前方近距金门对准人物（cx=%.2f），一鼓作气直穿", portal.cx_norm)
            self._move(ctx, ("W",), 0.95, cooldown_s=0.10)
            return
        side = "D" if offset > 0 else "A"
        shift = max(0.26, min(0.55, abs(offset) * 1.9))
        log.info("希尔伯特旅馆：正前方近距金门微偏（cx=%.2f），%s 侧移 %.2fs 后直穿", portal.cx_norm, side, shift)
        self._move(ctx, (side,), shift, cooldown_s=0.06)
        self._move(ctx, ("W",), 0.90, cooldown_s=0.10)

    def _recover_from_obstacle(
        self,
        ctx: BotContext,
        *,
        kind: str,
        door_dx: float = 0.0,
        failed_door_kind: str | None = None,
    ) -> str:
        """按真实卡墙类型分级物理脱困（仅穷尽 5 次仍死锁才允许作为最后兜底返回 request_unstuck）。

        - ``doorframe``：贴门扇/门框夹角 -> 纯 S 后退脱离门扇碰撞盒 + 侧移对齐，绝不跳墙或盲目 W 回扎；
        - ``furniture``：大厅低矮桌椅/长桌 -> 1 阶跳越+侧绕 -> 2 阶后退大弧线换侧绕过 -> 3 阶撤回开阔区并换门；
        - ``corner``：墙角/柱子死角 -> 后退脱离 + 侧滑 + 转向房间开阔区。
        """
        self.recovery_count += 1
        self.door_walk_steps = 0
        self.align_tries = 0
        self.align_rechecking = False
        self.prev_align_kind = None
        self.prev_align_dx = None
        self.prev_align_turn = 0
        self.prev_nav_thumb = None
        self.stuck_streak = 0
        self.approached_door_recently = False
        self.last_door_dx = 0.0
        self.last_target_kind = None
        self.blind_approach_tries = 0
        self.portal_servo_tries = 0
        # 跳跃/侧滑脱困后旧航位推算已严重漂移，清空过期门位记忆避免回甩到空墙
        self.memory.doors.clear()
        self.memory.recall_tries = 1

        if failed_door_kind and self.recovery_count >= 2:
            if not (getattr(self, "_watch_shop", False) and failed_door_kind == "补给商店"):
                self.deprioritized_doors.add(failed_door_kind)
                log.info("希尔伯特旅馆：门牌「%s」多次受阻，若有其他通畅出口将自动换门", failed_door_kind)

        # 仅在穷尽 5 次多方向物理脱困后仍完全卡死，才允许作为最后防线请求一次「脱离卡死」
        if not getattr(self, "_sim_mode", False) and self.recovery_count >= 5 and self.unstuck_used_in_room < 1:
            log.warning("希尔伯特旅馆：已尝试 %d 轮分场景物理脱困仍完全死锁，启用最后兜底「脱离卡死」", self.recovery_count - 1)
            self.unstuck_used_in_room += 1
            self.recovery_count = 0
            self.deprioritized_doors.clear()
            return "request_unstuck"

        prefer_right = door_dx >= -0.04
        primary = "D" if prefer_right else "A"
        secondary = "A" if prefer_right else "D"

        if kind == "doorframe":
            if self.recovery_count % 2 == 1:
                log.info("希尔伯特旅馆：贴门扇/门框受阻（第 %d 阶），S 后退 0.45s + 向 %s 横移 0.45s 绕开门扇", self.recovery_count, primary)
                self._move(ctx, ("S",), 0.45, cooldown_s=0.04)
                self._move(ctx, (primary,), 0.45, cooldown_s=0.05)
            else:
                log.info("希尔伯特旅馆：门框二次受阻（第 %d 阶），S 大步后退 1.30s + 向 %s 横移 1.05s 退回开阔区", self.recovery_count, secondary)
                self._move(ctx, ("S",), 1.30, cooldown_s=0.06)
                self._move(ctx, (secondary,), 1.05, cooldown_s=0.08)
            return "continued"

        if kind == "furniture":
            if self.recovery_count == 1:
                log.info("希尔伯特旅馆：大厅疑遇矮桌/家具挡路（第 1 阶），尝试前跳越障并向 %s 侧绕", primary)
                ctx._guard_live_input(need_foreground=True)
                ctx.input.key_down("W")
                try:
                    ctx.press("SPACE", hold_s=0.06, cooldown_s=0.12 if not ctx.dry_run else 0.0)
                    if not ctx.dry_run:
                        ctx.sleep(0.36)
                finally:
                    ctx.input.key_up("W")
                self._move(ctx, (primary,), 0.80, cooldown_s=0.08)
                return "continued"
            if self.recovery_count == 2:
                log.info("希尔伯特旅馆：家具挡路（第 2 阶），S 后退 0.80s + 向 %s 大弧线侧绕 1.20s 绕过障碍", secondary)
                self._move(ctx, ("S",), 0.80, cooldown_s=0.06)
                self._move(ctx, (secondary,), 1.20, cooldown_s=0.06)
                self._move(ctx, ("W",), 0.60, cooldown_s=0.08)
                return "continued"
            side = primary if self.recovery_count % 2 == 1 else secondary
            log.info("希尔伯特旅馆：持续受阻（第 %d 阶），大步后撤 1.25s + 向 %s 横移 1.15s 寻找通畅路线", self.recovery_count, side)
            self._move(ctx, ("S",), 1.25, cooldown_s=0.06)
            self._move(ctx, (side,), 1.15, cooldown_s=0.08)
            return "continued"

        # corner：墙角/柱子死角脱困
        side = primary if self.recovery_count % 2 == 1 else secondary
        log.info("希尔伯特旅馆：墙角/柱子盲区受阻（第 %d 阶），S 后退 1.05s + %s 侧滑 1.00s 并转向开阔区", self.recovery_count, side)
        self._move(ctx, ("S",), 1.05, cooldown_s=0.06)
        self._move(ctx, (side,), 1.00, cooldown_s=0.06)
        self._turn(ctx, 1200 if side == "D" else -1200, cooldown_s=0.12)
        return "continued"

    def _scan_for_doors(self, ctx: BotContext) -> str:
        """首轮微左看，随后向右覆盖一圈。换位后接着扫，避免低帧率下一直重复同一段视野。"""
        self.scan_step += 1
        dx = max(1600, min(4200, round(0.48 * self.px_per_norm)))
        if self.scan_step == 1 and not self.reposition_step:
            dx = -max(520, min(1100, round(0.22 * self.px_per_norm)))

        dy = 0
        if self.camera_wide and self.pitch_deg is None and not self.pitch_tries:
            # 先侧看一次排除正对墙壁。仍无参照才逐步探高并回正，下个站位反向探低。
            # 使用累计目标值，任何时刻都能收回未完成的试探，避免多轮叠加后一直看地板。
            direction = 1 if self.reposition_step % 2 else -1
            offset = direction * _SCAN_PITCH_OFFSETS[self.scan_step - 1]
            dy = offset - self.probe_offset
            self.probe_offset = offset
        log.info("希尔伯特旅馆：环视寻门 (%d/%d)，转向 %+d，俯仰 %+d", self.scan_step, len(_SCAN_PITCH_OFFSETS), dx, dy)
        self._turn(ctx, dx, sweep_dy=dy, cooldown_s=0.05)
        return "continued"

    def _reposition_to_find_doors(self, ctx: BotContext) -> str:
        """一圈扫完或本站超时，收回未确认的俯仰试探，换位后重新测量。"""
        if self.probe_offset:
            self._turn(ctx, 0, sweep_dy=-self.probe_offset, cooldown_s=0.04)
        self.probe_offset = 0
        self.pitch_deg = None
        self.pitch_tries = 0
        self.scan_started_at = None
        self.survey_pending = False
        self.scan_step = 0
        moves: tuple[tuple[tuple[str, ...], float, str], ...] = (
            (("S",), 1.15, "后退远离贴墙盲区"),
            (("D",), 1.15, "向右横移绕开正前柱子"),
            (("A",), 1.35, "向左横移绕至柱子另一侧"),
            (("W",), 1.05, "向大厅开阔区移动"),
        )
        if self.reposition_step < len(moves):
            keys, dur, desc = moves[self.reposition_step]
            self.reposition_step += 1
            log.info("希尔伯特旅馆：当前位置环视未见门牌，执行换位探索 (%d/%d)：%s", self.reposition_step, len(moves), desc)
            self._move(ctx, keys, dur, cooldown_s=0.10)
            self.prev_nav_thumb = None
            return "continued"

        # 完成全部 4 向换位仍完全找不到任何出口 -> 仅此时触发极限兜底
        self.reposition_step = 0
        if not getattr(self, "_sim_mode", False) and self.unstuck_used_in_room < 1:
            log.warning("希尔伯特旅馆：完成 4 向换位与多轮环视仍无出口视野，启用最后兜底「脱离卡死」")
            self.unstuck_used_in_room += 1
            return "request_unstuck"
        return self._recover_from_obstacle(ctx, kind="corner", door_dx=0.0)

    def step(
        self,
        ctx: BotContext,
        frame,
        *,
        door_priority: tuple[str, ...],
        layout: HilbertLayout,
        ignore_supply_shop: bool = False,
        watch_shop_interact: bool = False,
        watch_heal_interact: bool = False,
        stop_y_norm: float | None = None,
    ) -> str:
        """执行单拍寻门、对准、直跑进门或分场景物理脱困。

        ``stop_y_norm`` 不为 None 时进入安全模拟停门模式：
        禁止贴脸金门伺服、盲区 W 接力及脱离卡死，并在抵达安全距离 ``y_norm <= stop_y_norm`` 时立刻停步返回 ``"sim_arrived"``。
        """
        self._watch_shop = bool(watch_shop_interact) and stop_y_norm is None
        self._sim_mode = stop_y_norm is not None
        sim_mode = self._sim_mode
        if ignore_supply_shop and self.last_target_kind == "补给商店":
            # 购物后 NPC 已不再是目标，不能按近门保持航向的逻辑接着向柜台走。
            self.reset_room(reset_unstuck_quota=False)
        # 商人就在身边时，即使当前也看到了出口，也要先处理这一帧的交互。
        in_supply = self.room_progress is None or self.room_progress[0] in (4, 10) or self.last_target_kind == "补给商店"
        opts = []
        if not sim_mode and (self._watch_shop or (watch_heal_interact and in_supply)):
            opts = find_quick_interact_options(frame.image, ctx.ocr, layout=layout)
            target = supply_target(opts, buy=self._watch_shop, heal=watch_heal_interact)
            if target:
                return _press_supply(ctx, layout, opts, target)
        try:
            frame = self._prepare_camera(ctx, frame, layout)
        except BlackFrameError:
            return "continued"
        image = frame.image
        # 两间房都显示「选择一扇门」时，过门后的第一帧可能仍在寻门循环内。
        # 必须先核对房号，防止临门接力跑过新房的补给点。
        if self.approached_door_recently and self.room_progress is not None:
            progress = parse_room_progress(image, ctx.ocr, layout=layout)
            if progress and progress[1] == self.room_progress[1] and progress[0] > self.room_progress[0]:
                self.room_progress = progress
                self.approached_door_recently = False
                log.info("希尔伯特旅馆：已进入 %d/%d，停止上一房的接力移动", *progress)
                return "entered"
            if (
                self.blind_approach_tries and progress == self.room_progress
                and not sim_mode and not self._watch_shop
            ):
                # 有色门框、灯光和墙饰都可能误触发近门检测，先看刚才的直行是否真的有位移。
                motion = scene_motion_diff(self.prev_nav_thumb, frame_scene_thumb(image))
                if motion is not None and motion < 3.4:
                    return self._recover_from_obstacle(ctx, kind="doorframe", door_dx=self.last_door_dx)
        if self._watch_shop:
            door_priority = ("补给商店", *(kind for kind in door_priority if kind != "补给商店"))
        # 多门同屏时，小字门牌可能漏检。优先复核正在对准的门，其次复核配置的首选常规门。
        preferred = self.last_target_kind if self.approached_door_recently or self.align_tries else None
        if not preferred:
            preferred = next((
                kind for kind in door_priority
                if kind != "首领战斗" and kind not in self.deprioritized_doors
                and not (ignore_supply_shop and kind == "补给商店")
            ), None)
        doors = read_nav_labels(
            image, ctx.ocr, layout,
            full_fallback=self.scan_step in (0, 3, 7) or self.approached_door_recently or self.align_tries > 0,
            expected_kind=preferred,
        )
        if ignore_supply_shop:
            doors = [d for d in doors if d.kind != "补给商店"]
        now_t = ctx._clock()
        if doors or self.approached_door_recently:
            self.scan_started_at = None
            self.probe_offset = 0
        elif self.scan_started_at is None:
            self.scan_started_at = now_t
        if self._level_view(ctx, image, has_marker=bool(doors), sweeping=True):
            return "continued"
        if self.approached_door_recently and self.last_target_kind:
            # 近门门牌会先从画面顶边消失，此时旁边的门牌还可见。保持最后的航向，
            # 直到完成穿门、后退重新观察或脱困，避免临门突然换目标。
            doors = [
                d for d in doors if d.kind == self.last_target_kind
                and abs(self._aim(d, image)[1] - self.last_door_dx) <= 0.18
            ]
        near_portal = None
        if (
            not sim_mode and not doors and self.approached_door_recently
            and not (self._watch_shop and self.last_target_kind == "补给商店")
        ):
            near_portal = detect_near_golden_portal(image, allow_mid_front=True)
        for d in doors:
            self.memory.observe_marker(d, *self._aim(d, image))
        best_door = select_best_door(doors, door_priority, deprioritized=self.deprioritized_doors)
        if (
            best_door is not None and self.prev_align_kind and self.align_tries
            and best_door.kind != self.prev_align_kind and not self.approached_door_recently
        ):
            if not self.align_rechecking and not any(d.kind == self.prev_align_kind for d in doors):
                # 刚转完时可能只有邻门清晰。先等一帧，不把换目标当成灵敏度误差或卡墙。
                self.align_rechecking = True
                if not ctx.dry_run:
                    ctx.sleep(0.055)
                return "continued"
            self.align_tries = 0
            self.prev_align_kind = None
            self.prev_align_dx = None
            self.prev_align_turn = 0
        self.align_rechecking = False

        # 刚领完奖后若处于原地初扫定位态，一旦当前画面发现门牌或（已靠近后）贴脸金门立即结束初扫
        if self.survey_pending and (
            best_door is not None
            or (self.approached_door_recently and near_portal is not None and near_portal.is_close_giant)
        ):
            self.survey_pending = False

        door_right_ahead = (
            (best_door is not None and self._aim(best_door, image)[0] <= 0.24)
            or (self.approached_door_recently and near_portal is not None and near_portal.is_close_giant and near_portal.edge_side == "")
        )

        # 极限时间兜底（75s）：仅在正式模式、门不在眼前且长时间无法脱困时作为最后防线触发一次
        if self.room_entered_at is None:
            self.room_entered_at = now_t
        elif not sim_mode and not ctx.dry_run and (now_t - self.room_entered_at) >= _EXTREME_STUCK_TIMEOUT_S:
            if door_right_ahead:
                self.room_entered_at = now_t - (_EXTREME_STUCK_TIMEOUT_S - 15.0)
            elif self.unstuck_used_in_room < 1:
                self.room_entered_at = now_t
                self.unstuck_used_in_room += 1
                log.warning("希尔伯特旅馆：单房寻门超过 %.0fs 仍未脱困，启用最后兜底「脱离卡死」", _EXTREME_STUCK_TIMEOUT_S)
                return "request_unstuck"
            else:
                self.room_entered_at = now_t

        # 金色门洞只用于临门失去文字后的救援，正常路线不依赖它。
        if not sim_mode and best_door is None and near_portal is not None and self.approached_door_recently:
            self.scan_step = 0
            self.reposition_step = 0
            self.portal_servo_tries += 1
            if self.portal_servo_tries > 2:
                return self._recover_from_obstacle(ctx, kind="doorframe", door_dx=near_portal.cx_norm - CHAR_X_NORM)
            self._servo_near_portal(ctx, near_portal)
            return "continued"

        self.portal_servo_tries = 0

        # 视野内有明确门牌，先粗调航向，再直跑并跟踪。
        if best_door is not None:
            self.last_target_kind = best_door.kind
            self.scan_step = 0
            self.reposition_step = 0
            self.blind_approach_tries = 0
            y_norm, dx_norm = self._aim(best_door, image)
            if self._watch_shop and best_door.kind == "补给商店" and (y_norm <= 0.33 or opts):
                # 搜店兜底也必须分段贴近。旧的 1.8s 长按会穿过 NPC，一路走到后面的出口。
                self.approached_door_recently = y_norm <= 0.28 and abs(dx_norm) < 0.12
                self.last_door_dx = dx_norm
                self.prev_nav_thumb = None
                targets = _SUPPLY_PROMPTS if watch_heal_interact else ("购买",)
                hit = self.approach_interaction(
                    ctx, frame, best_door.center, targets, layout, press_on_hit=True, prepress=not opts,
                )
                if hit == "购买":
                    return "shop_opened"
                return "healed" if hit == "恢复生命值" else "continued"
            if not self.camera_wide or abs(self.prev_align_turn) >= 420:
                self._update_turn_gain(dx_norm, door_kind=best_door.kind)
            target_x = best_door.center[0] / image.shape[1] - dx_norm

            # 模拟模式安全停门：抵达安全线且已基本对正 -> 立即结束本轮模拟（绝不进门）
            if sim_mode and y_norm <= stop_y_norm and abs(dx_norm) <= 0.08:
                log.info(
                    "希尔伯特旅馆：[模拟停门] 门牌「%s」已达安全距离且对正（y=%.3f <= %.3f, dx=%+.3f, target=%.3f）",
                    best_door.kind,
                    y_norm,
                    stop_y_norm,
                    dx_norm,
                    target_x,
                )
                self.last_door_dx = dx_norm
                return "sim_arrived"

            # 贴门卡边提前识别：门牌已升至极顶部 (y<0.14) 且明显偏斜 -> 直接按门框脱困，不硬撞门板
            if y_norm < 0.14 and abs(dx_norm) > 0.14:
                return self._recover_from_obstacle(ctx, kind="doorframe", door_dx=dx_norm, failed_door_kind=best_door.kind)

            # 纯场景帧差物理撞墙检测（屏蔽角色身体与飘动长发）
            if self.prev_align_turn == 0:
                cur_thumb = frame_scene_thumb(image)
                motion = scene_motion_diff(self.prev_nav_thumb, cur_thumb)
                # 门牌在正前方且尚未贴门顶时卡住，多为矮茶几/前台桌挡路 -> 优先尝试跳越/大弧绕行；
                # 门牌已贴顶或明显偏斜卡住 -> 门扇/门框脱困（纯后退+横移）
                obs_kind = "doorframe" if (y_norm < 0.15 or (y_norm < 0.20 and abs(dx_norm) > 0.10)) else "furniture"
                if motion is not None and motion < 2.2:
                    return self._recover_from_obstacle(ctx, kind=obs_kind, door_dx=dx_norm, failed_door_kind=best_door.kind)
                if motion is not None and motion < 3.4:
                    self.stuck_streak += 1
                    if self.stuck_streak >= 2:
                        return self._recover_from_obstacle(ctx, kind=obs_kind, door_dx=dx_norm, failed_door_kind=best_door.kind)
                else:
                    self.stuck_streak = 0
                self.prev_nav_thumb = cur_thumb

            # 远门要求更窄的角误差。近门短按 A/D 也可能横跨一整扇门，优先原地调航向。
            if self.camera_wide:
                deadzone = 0.016 if y_norm >= 0.24 else 0.025
            else:
                deadzone = 0.060 if y_norm < 0.16 else 0.042
            if abs(dx_norm) > deadzone and (self.align_tries < 4 or abs(dx_norm) > 0.055):
                if self.align_tries >= 6:
                    return self._recover_from_obstacle(
                        ctx, kind="doorframe" if y_norm < 0.20 else "corner",
                        door_dx=dx_norm, failed_door_kind=best_door.kind,
                    )
                if y_norm < 0.16 and abs(dx_norm) > 0.08:
                    self._move(ctx, ("S",), 0.35, cooldown_s=0.05)
                    if not ctx.dry_run:
                        # 后退会改变近门的越肩视差。重新测量后再转，不用后退前的误差校准鼠标。
                        self.align_tries += 1
                        self.prev_align_kind = best_door.kind
                        self.prev_align_turn = 0
                        self.prev_align_dx = None
                        self.prev_nav_thumb = None
                        self.last_door_dx = dx_norm
                        return "continued"
                turn_px = self._steer_px(dx_norm, running=False)
                self.align_tries += 1
                self.prev_align_dx = dx_norm
                self.prev_align_turn = turn_px
                self.prev_align_kind = best_door.kind
                self.last_door_dx = dx_norm
                log.info(
                    "希尔伯特旅馆：对准「%s」(偏差 %+.3f，目标 %.3f，校正高度 %.3f)，转向 %d",
                    best_door.kind, dx_norm, target_x, y_norm, turn_px,
                )
                self._turn(ctx, turn_px, cooldown_s=0.15 if abs(turn_px) >= 800 else 0.09)
                return "continued"

            # 3d) 已精准对准越肩人物中轴 -> 实机启动纯 W 闭环直穿，演练保持单步推进
            self.align_tries = 0
            self.prev_align_dx = None
            self.prev_align_turn = 0
            self.prev_align_kind = None
            self.last_door_dx = dx_norm
            self.door_walk_steps += 1
            if self.door_walk_steps > 10:
                return self._recover_from_obstacle(
                    ctx,
                    kind="doorframe" if y_norm < 0.20 else "furniture",
                    door_dx=dx_norm,
                    failed_door_kind=best_door.kind,
                )

            if y_norm <= 0.26:
                self.approached_door_recently = True
            self.prev_nav_thumb = frame_scene_thumb(image)
            if not ctx.dry_run:
                sprint_res = self._sprint_toward_door(
                    ctx,
                    target_kind=best_door.kind,
                    lock=LabelLock.acquire(image, best_door),
                    init_y_norm=y_norm,
                    init_dx_norm=dx_norm,
                    door_priority=door_priority,
                    layout=layout,
                    ignore_supply_shop=ignore_supply_shop,
                    watch_shop_interact=watch_shop_interact,
                    watch_heal_interact=watch_heal_interact,
                    stop_y_norm=stop_y_norm,
                )
                if sprint_res == "stuck":
                    obs_kind = "doorframe" if self.approached_door_recently or y_norm < 0.20 else "furniture"
                    return self._recover_from_obstacle(ctx, kind=obs_kind, door_dx=self.last_door_dx, failed_door_kind=best_door.kind)
                return sprint_res

            if y_norm <= 0.18:
                walk_s = 1.10
            elif y_norm <= 0.26:
                walk_s = 0.85
            else:
                walk_s = 1.25
            log.info(
                "希尔伯特旅馆：门牌「%s」已对准人物中轴（dx=%.3f, target=%.2f, y=%.2f），直行 %.2fs（第 %d 步）",
                best_door.kind,
                dx_norm,
                target_x,
                y_norm,
                walk_s,
                self.door_walk_steps,
            )
            self._move(ctx, ("W",), walk_s, cooldown_s=0.10)
            return "continued"

        # 4) 视野暂未识别到门牌
        self.prev_align_dx = None
        self.prev_align_turn = 0
        self.prev_align_kind = None
        self.align_tries = 0

        cur_thumb = frame_scene_thumb(image)
        motion = scene_motion_diff(self.prev_nav_thumb, cur_thumb)
        if motion is not None and motion < 2.2:
            obs_kind = "doorframe" if self.approached_door_recently else "corner"
            return self._recover_from_obstacle(ctx, kind=obs_kind, door_dx=self.last_door_dx)
        if motion is not None and motion < 3.4:
            self.stuck_streak += 1
            if self.stuck_streak >= 2:
                obs_kind = "doorframe" if self.approached_door_recently else "corner"
                return self._recover_from_obstacle(ctx, kind=obs_kind, door_dx=self.last_door_dx)
        else:
            self.stuck_streak = 0
        self.prev_nav_thumb = cur_thumb

        # 4a) 临门盲区接力：模拟模式下严格禁止盲目 W 接力穿门！
        if (
            not sim_mode and self.approached_door_recently and self.blind_approach_tries < 2
            and (abs(self.last_door_dx) < 0.08 or self._watch_shop)
        ):
            if getattr(self, "_watch_shop", False) and self.last_target_kind == "补给商店":
                log.info("希尔伯特旅馆：「补给商店」标签已升出屏幕顶，禁止盲目 W 接力穿人，改为原地/微退检测 [F] 购买")
                self.approached_door_recently = False
                self.blind_approach_tries = 0
                self.scan_step = 0
                self.prev_nav_thumb = None
                targets = _SUPPLY_PROMPTS if watch_heal_interact else ("购买",)
                if opts:
                    hit = move_watching_interact(ctx, ("S",), 0.28, targets, layout, poll_s=0.035, press_on_hit=True)
                else:
                    hit = _move_pressing_interact(ctx, "S", 0.28, targets, layout)
                if hit == "购买":
                    return "shop_opened"
                return "healed" if hit == "恢复生命值" else "continued"
            self.blind_approach_tries += 1
            self.scan_step = 0
            log.info("希尔伯特旅馆：门牌已升出屏幕顶（临门接力 %d/2），纯直线正前方直穿进门", self.blind_approach_tries)
            self._move(ctx, ("W",), 0.40, cooldown_s=0.06)
            return "continued"
        if self.approached_door_recently:
            self.approached_door_recently = False
            self.blind_approach_tries = 0
            self.scan_step = 0
            self.prev_nav_thumb = None
            log.info("希尔伯特旅馆：临门直穿未进房，先后退 0.65s 拉出完整门牌视野再居中直穿（不原地转圈）")
            self._move(ctx, ("S",), 0.65, cooldown_s=0.06)
            return "continued"

        # 4b) 门位记忆一键回看：仅在估算偏角 <=105° 且距离合理（<=14m，排除撞墙/后退航位漂移）时短距回看
        if not self.survey_pending and self.memory.recall_tries < 1:
            recalled = self.memory.best_target_bearing(door_priority, deprioritized=self.deprioritized_doors)
            if recalled is not None and abs(recalled[1]) <= 105.0 and recalled[2] <= 14.0:
                td, need_deg, dist_m = recalled
                self.memory.recall_tries += 1
                self.scan_step = 0
                if abs(need_deg) < 8.0 and abs(self.last_door_dx) > 0.03:
                    turn_px = 420 if self.last_door_dx > 0 else -420
                else:
                    turn_px = max(-2200, min(2200, int(round((need_deg / _FOV_H_DEG) * self.px_per_norm))))
                    if abs(turn_px) < 220:
                        turn_px = 360 if (need_deg >= 0) else -360
                log.info(
                    "希尔伯特旅馆：记忆定位回看「%s」（估算方位 %+.0f°，距离 %.1fm）-> %dpx",
                    td.kind,
                    need_deg,
                    dist_m,
                    turn_px,
                )
                if dist_m <= 4.8:
                    self._move(ctx, ("S",), 0.40, cooldown_s=0.05)
                self._turn(ctx, turn_px, cooldown_s=0.08)
                self.prev_nav_thumb = None
                return "continued"

        # 先处理本帧门牌、临门接力与记忆回看，再判断本站是否需要换位。
        if self.scan_started_at is not None and now_t - self.scan_started_at >= _SCAN_BUDGET_S:
            log.info("希尔伯特旅馆：本站 %.1fs 未见门牌，提前换位", now_t - self.scan_started_at)
            return self._reposition_to_find_doors(ctx)

        # 有计划地复核远处文字信标，不在每帧重复扫描大范围文字。
        if not self.survey_pending and (self.scan_step == 4 or not self.camera_wide):
            far_inc = find_world_beacon(image, ctx.ocr, ("住宿激励", "住宿激"), layout=layout)
            if far_inc is not None:
                self.scan_step = 0
                log.info("希尔伯特旅馆：远处暂未出全门牌，先朝门旁文字信标「住宿激励」拉近距离")
                approach_target_x(ctx, far_inc.center[0], image.shape[1], walk_s=(0.45 if sim_mode else 0.90), px_per_norm=self.px_per_norm)
                return "continued"

        if self.scan_step < len(_SCAN_PITCH_OFFSETS):
            return self._scan_for_doors(ctx)
        return self._reposition_to_find_doors(ctx)


_PRE_INTERACT_BEACONS: tuple[str, ...] = (
    "随机事件",
    "首领战斗",
    "精英战斗",
    "战斗·无尽",
    "战斗·困难",
    "战斗",
)


def move_watching_interact(
    ctx: BotContext,
    keys: tuple[str, ...],
    duration_s: float,
    expected_prompts: tuple[str, ...],
    layout: HilbertLayout,
    *,
    poll_s: float = 0.12,
    press_on_hit: bool = False,
) -> str | None:
    """移动中监测交互提示。补给交互先按 F，其他交互先松方向键。

    press_on_hit 为真时，在同一帧选定交互项并按 F。退房等需要额外判断的操作由调用方决定。
    """
    clean = tuple(str(k).upper() for k in keys if str(k).strip())
    if not clean:
        return None
    if ctx.dry_run:
        hold_keys(ctx, clean, duration_s, cooldown_s=0.0)
        return None
    ctx.check_stop()
    ctx._guard_live_input(need_foreground=True)
    end = ctx._clock() + max(0.08, float(duration_s))
    pressed: list[str] = []
    hit = None
    options: list[InteractPromptOption] = []
    supply = bool(expected_prompts) and all(p in _SUPPLY_PROMPTS for p in expected_prompts)
    read_options = find_quick_interact_options if supply else find_interact_prompt_options
    try:
        for k in clean:
            ctx.input.key_down(k)
            pressed.append(k)
        while True:
            ctx.check_stop()
            remaining = end - ctx._clock()
            if remaining > 0:
                ctx.sleep(min(poll_s, remaining))
            # 盲退搜索补给时，末帧命中也要按住方向键确认。其他交互到时先停步再读末帧。
            if ctx._clock() >= end and not (supply and press_on_hit):
                while pressed:
                    ctx.input.key_up(pressed.pop())
            try:
                f = ctx.grab()
            except BlackFrameError:
                break
            if press_on_hit:
                options = read_options(f.image, ctx.ocr, layout=layout)
                labels = {o.label for o in options}
                hit = next((p for p in expected_prompts if p in labels), None)
                if hit and supply:
                    return hit if select_and_press_interact(ctx, hit, layout, initial_options=options) else None
            else:
                prompt = find_interact_prompt(f.image, ctx.ocr, layout=layout)
                hit = prompt if prompt in expected_prompts else None
            if hit or not pressed or ctx._clock() >= end:
                break
    finally:
        for k in reversed(pressed):
            ctx.input.key_up(k)
    # 命中和按 F 之间不插入等待、截图或第二次 OCR，避免滑出交互圈。
    if hit and press_on_hit and not select_and_press_interact(ctx, hit, layout, initial_options=options):
        return None
    return hit


@dataclass
class PreInteractNavigator:
    """「与目标交互后开启战斗 / 进行随机事件」房间的防走过头控制器。

    核心防呆机制：
    - 当左侧任务提示框仍显示「与目标交互后...」时，前方出口门尚未解锁（红叉封锁）；
    - 对准电话机或沙漏后按住 W 连按 F，跟踪同一浮标，发现任务切换就结束移动；
    - 一旦走过头导致目标浮标从视野消失（seen_beacon=True 且当前无浮标），立刻停止按 W 往前顶锁着的门，
      优先按 S 后退（边退边测 [F]）退回交互圈，仍未见目标则有序环视+换位找回；
    - 移动途中若遇前台桌/矮茶几挡路（纯场景帧差静止），1 阶尝试前跳越障+侧绕，2 阶后退大弧线绕行。
    """

    seen_beacon: bool = False
    last_beacon_dx: float = 0.0
    backtrack_tries: int = 0
    scan_step: int = 0
    stuck_streak: int = 0
    recovery_count: int = 0
    prev_thumb: np.ndarray | None = None

    def reset_room(self) -> None:
        self.seen_beacon = False
        self.last_beacon_dx = 0.0
        self.backtrack_tries = 0
        self.scan_step = 0
        self.stuck_streak = 0
        self.recovery_count = 0
        self.prev_thumb = None

    def _recover_obstacle(self, ctx: BotContext, *, door_dx: float = 0.0) -> None:
        """交互目标寻路遇矮桌/前台桌挡路时的分级绕行（1 阶跳越+侧滑，2 阶后退大弧线侧绕）。"""
        self.recovery_count += 1
        self.prev_thumb = None
        self.stuck_streak = 0
        primary = "D" if door_dx >= 0.0 else "A"
        secondary = "A" if primary == "D" else "D"

        if self.recovery_count % 2 == 1:
            log.info("希尔伯特旅馆：靠近交互目标疑似被矮桌/家具挡路（第 %d 阶），尝试跳跃越障并向 %s 侧绕", self.recovery_count, primary)
            ctx._guard_live_input(need_foreground=True)
            ctx.input.key_down("W")
            try:
                ctx.press("SPACE", hold_s=0.06, cooldown_s=0.12 if not ctx.dry_run else 0.0)
                if not ctx.dry_run:
                    ctx.sleep(0.32)
            finally:
                ctx.input.key_up("W")
            hold_keys(ctx, (primary,), 0.65, cooldown_s=0.08)
            return

        log.info("希尔伯特旅馆：靠近交互目标持续受阻（第 %d 阶），S 后退 0.70s + 向 %s 大弧线绕行 1.00s", self.recovery_count, secondary)
        hold_keys(ctx, ("S",), 0.70, cooldown_s=0.06)
        hold_keys(ctx, (secondary,), 1.00, cooldown_s=0.08)

    def step(
        self,
        ctx: BotContext,
        frame,
        *,
        layout: HilbertLayout,
        px_per_norm: float = 3200.0,
    ) -> None:
        """执行单拍「寻找并交互开启战斗 / 随机事件」控制。"""
        image = frame.image
        prompt = find_interact_prompt(image, ctx.ocr, layout=layout)
        if prompt in _PRE_INTERACT_PROMPTS:
            log.info("希尔伯特旅馆：检测到 [%s] 提示，按 F 激活", prompt)
            self.reset_room()
            ctx.press("F", cooldown_s=0.7 if not ctx.dry_run else 0.0)
            return

        beacon = find_world_beacon(image, ctx.ocr, _PRE_INTERACT_BEACONS, layout=layout)
        if beacon is not None:
            self.seen_beacon = True
            self.backtrack_tries = 0
            self.scan_step = 0

            # 物理撞家具检测（纯场景帧差）
            cur_thumb = frame_scene_thumb(image)
            motion = scene_motion_diff(self.prev_thumb, cur_thumb)
            if motion is not None and motion < 2.2:
                self._recover_obstacle(ctx, door_dx=self.last_beacon_dx)
                return
            if motion is not None and motion < 3.4:
                self.stuck_streak += 1
                if self.stuck_streak >= 2:
                    self._recover_obstacle(ctx, door_dx=self.last_beacon_dx)
                    return
            else:
                self.stuck_streak = 0
            self.prev_thumb = cur_thumb

            fw = max(1.0, float(image.shape[1]))
            # 实测左越肩 W 收敛点在 x≈0.485，先纯转镜头居中再纯 W 逼近，避免 W+A/D 斜跑走过头
            dx_norm = (beacon.center[0] / fw) - 0.485
            self.last_beacon_dx = dx_norm

            if abs(dx_norm) > 0.08:
                turn_px = max(-2200, min(2200, int(round(dx_norm * min(12000.0, px_per_norm)))))
                if abs(turn_px) < 120:
                    turn_px = 140 if dx_norm > 0 else -140
                log.info("希尔伯特旅馆：交互目标「%s」偏斜 %.2f，先转向 %dpx 对准", beacon.label, dx_norm, turn_px)
                turn_camera_px(ctx, turn_px, cooldown_s=0.07 if not ctx.dry_run else 0.0)
                self.prev_thumb = None
                return

            # 仅在「与目标交互」任务阶段执行。选门阶段同名的战斗门不需要按 F。
            target = "开启事件" if "事件" in beacon.label else "开启战斗"
            if prompt:
                hit = move_watching_interact(ctx, ("W",), 0.42, (target,), layout, poll_s=0.04, press_on_hit=True)
            else:
                marker = DoorMarker(target, beacon.label, beacon.center, beacon.confidence)
                hit = _move_pressing_interact(
                    ctx, "W", 0.95 if not ctx.dry_run else 0.42, (target,), layout,
                    lock=LabelLock.acquire(image, marker),
                )
            if hit is not None:
                self.reset_room()
                ctx.sleep(0.20)
            return

        # 未见目标浮标（门尚未解锁！绝不能一直盲目按 W 往前顶红叉门！）
        # 情况 A：之前已看到目标，刚走过头把它甩到身后/身侧 -> 立刻按 S 回退并边退边测 [F]
        if self.seen_beacon and self.backtrack_tries < 2:
            self.backtrack_tries += 1
            self.scan_step = 0
            keys = ("S",) if self.backtrack_tries == 1 else ("S", "A" if self.last_beacon_dx <= 0 else "D")
            log.info(
                "希尔伯特旅馆：任务提示仍需交互但目标浮标消失（疑似走过头），执行回退找回 (%d/2: %s) 并监测 [F]",
                self.backtrack_tries,
                "+".join(keys),
            )
            self.prev_thumb = None
            hit = move_watching_interact(ctx, keys, 0.52, _PRE_INTERACT_PROMPTS, layout)
            if hit is not None:
                log.info("希尔伯特旅馆：回退途中命中 [%s]，立即按 F 激活", hit)
                self.reset_room()
                ctx.press("F", cooldown_s=0.7 if not ctx.dry_run else 0.0)
            return

        # 情况 B：回退后仍未见目标（或刚进房背对目标）-> 有序环视扫描找回目标（优先朝目标消失方向转），不盲目顶锁门！
        self.scan_step += 1
        sweep_px = max(900, min(3200, int(round(0.42 * px_per_norm))))
        if self.scan_step == 1:
            dir_sign = -1 if self.last_beacon_dx <= 0 else 1
            peek = dir_sign * max(680, min(1600, int(round(0.26 * px_per_norm))))
            log.info("希尔伯特旅馆：视野未见交互目标，向 %s 转向 %dpx 搜寻（不顶锁门）", "左" if dir_sign < 0 else "右", peek)
            turn_camera_px(ctx, peek, cooldown_s=0.14 if not ctx.dry_run else 0.0)
            return
        if self.scan_step <= 7:
            log.info("希尔伯特旅馆：环视搜寻交互目标 (%d/7 -> +%dpx)...", self.scan_step, sweep_px)
            turn_camera_px(ctx, sweep_px, cooldown_s=0.14 if not ctx.dry_run else 0.0)
            return

        # 环视一圈仍未见目标（可能贴近沙发/前台桌被遮挡）-> 小退换位重扫
        self.scan_step = 0
        self.backtrack_tries = 0
        log.info("希尔伯特旅馆：环视未见交互目标，后退换位 0.75s 后重扫")
        hold_keys(ctx, ("S",), 0.75, cooldown_s=0.08)

