"""希尔伯特旅馆越肩寻门、组合键进门与分场景物理脱困控制器。

设计原则（纯视觉 + 键鼠模拟，拒绝滥用「脱离卡死」）：
1. 左越肩 3D 几何对准：相机位于人物右后方，门越近时正前方投影越偏左（0.485 -> 0.425）；
2. 「镜头粗对准 + 8 方向组合键精对正」：
   - 大偏斜先转视角把门带入前方视野（内置低灵敏度自校准）；
   - 远中距中等偏斜直接用 W+D / W+A 斜跑靠近，边赶路边把身体拉入中轴；
   - 近距（y < 0.24）改用纯 D / A 横移平移身体对正门洞，不依赖鼠标灵敏度且避免撞外开门扇；
   - 临门门牌正常升出屏幕上沿时，先由贴脸金门伺服或临门直穿接力，绝不立刻原地 360° 乱扫；
3. 找不到门时不触发脱离卡死：先小幅左看避开人物头遮挡 -> 按自适应步长有序环视 -> 4 向换位探索绕开柱子与墙角；
4. 按常见卡墙类型精准物理脱困：
   - 贴门扇/门框夹角：纯 S 后退脱离门板碰撞盒 + 朝门洞侧移（绝不原地跳墙或盲目 W 回扎）；
   - 矮桌/家具挡路：1 阶跳越 + 侧滑 -> 2 阶后退大弧线侧绕 -> 3 阶大幅撤离并自动换门；
   - 仅当多轮物理脱困与换位环视全部失败或单房长期（>=75s）完全死锁时，才允许作为最后兜底触发一次「脱离卡死」。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from svhp.capture import BlackFrameError
from svhp.engine import BotContext

from .vision import (
    DoorMarker,
    HilbertLayout,
    NearPortal,
    detect_near_golden_portal,
    find_door_labels,
    find_golden_door_blobs,
    find_interact_prompt,
    find_world_beacon,
)

log = logging.getLogger("svhp")

# 越肩视角下人物身体在 1920×1080 屏幕上的固定水平投影位置（偏左约 0.365）
CHAR_X_NORM = 0.365

# 极限兜底超时（秒）：仅当门不在眼前且长时间完全无法脱困时才考虑最后兜底脱离卡死
_EXTREME_STUCK_TIMEOUT_S = 75.0

# 航位推算粗估常量（左越肩视角水平视野约 90°，直行移速约 4.2m/s，横/后移约 3.4m/s）
_FOV_H_DEG = 90.0
_WALK_SPEED_FWD = 4.2
_WALK_SPEED_SIDE = 3.4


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

    def observe_marker(self, marker: DoorMarker, frame_w: int, frame_h: int) -> None:
        """将视野内看到的门牌投影并融合进门位记忆库。"""
        x_norm = marker.center[0] / max(1.0, float(frame_w))
        y_norm = marker.center[1] / max(1.0, float(frame_h))
        dist = _estimate_door_distance_m(y_norm)
        rel_deg = (x_norm - 0.46) * _FOV_H_DEG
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


def turn_camera_px(ctx: BotContext, total_px: int, *, chunk_max: int = 480, cooldown_s: float = 0.10) -> None:
    """分段发送水平相对鼠标位移，避免单帧位移过大被 UE5 限速吞掉。"""
    rem = int(total_px)
    if rem == 0:
        return
    step_limit = max(120, abs(int(chunk_max)))
    sign = 1 if rem > 0 else -1
    left = abs(rem)
    while left > 0:
        chunk = min(step_limit, left)
        left -= chunk
        ctx.move_rel(sign * chunk, 0, cooldown_s=(cooldown_s if left == 0 else 0.03))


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
        key=lambda m: (1 if m.kind in bad else 0, rank_map.get(m.kind, 999), abs(m.center[0] - 860)),
    )


def door_target_x_norm(y_norm: float) -> float:
    """左越肩视角 3D 几何中轴补偿（门越近，人物正前方的门洞在屏幕上的水平投影越偏左）。"""
    if y_norm >= 0.34:
        return 0.485
    if y_norm >= 0.25:
        return 0.465
    if y_norm >= 0.17:
        return 0.440
    return 0.425


def approach_target_x(
    ctx: BotContext,
    cx: int,
    frame_w: int,
    *,
    walk_s: float = 0.75,
    px_per_norm: float = 3200.0,
) -> None:
    """远距信标（住宿激励/金光门洞/退房离店）对准并拉近距离：大偏斜转视角，中偏斜直接斜跑靠近。"""
    dx_norm = (cx / max(1.0, float(frame_w))) - 0.46
    if abs(dx_norm) > 0.16:
        turn_px = max(-2400, min(2400, int(round(dx_norm * min(6000.0, px_per_norm)))))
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

    px_per_norm: float = 3200.0
    memory: DoorMemory = field(default_factory=DoorMemory)
    survey_pending: bool = False
    prev_nav_thumb: np.ndarray | None = None
    stuck_streak: int = 0
    scan_step: int = 0
    reposition_step: int = 0
    prev_align_dx: float | None = None
    prev_align_turn: int = 0
    align_tries: int = 0
    door_walk_steps: int = 0
    recovery_count: int = 0
    unstuck_used_in_room: int = 0
    approached_door_recently: bool = False
    last_door_dx: float = 0.0
    blind_approach_tries: int = 0
    portal_servo_tries: int = 0
    room_entered_at: float | None = None
    deprioritized_doors: set[str] = field(default_factory=set)

    def mark_post_reward_survey(self) -> None:
        """奖励领取等待结束后标记：进入选门态先原地观察/定位门位再开始移动。"""
        self.survey_pending = True

    def reset_room(self, *, reset_unstuck_quota: bool = True) -> None:
        """进入新房间或脱离卡死归位后重置本房临时寻门状态（保留已校准的鼠标灵敏度）。"""
        self.memory.reset()
        self.survey_pending = False
        self.prev_nav_thumb = None
        self.stuck_streak = 0
        self.scan_step = 0
        self.reposition_step = 0
        self.prev_align_dx = None
        self.prev_align_turn = 0
        self.align_tries = 0
        self.door_walk_steps = 0
        self.recovery_count = 0
        if reset_unstuck_quota:
            self.unstuck_used_in_room = 0
        self.approached_door_recently = False
        self.last_door_dx = 0.0
        self.blind_approach_tries = 0
        self.portal_servo_tries = 0
        self.room_entered_at = None
        self.deprioritized_doors.clear()

    def _turn(self, ctx: BotContext, total_px: int, *, cooldown_s: float = 0.10) -> None:
        """旋转视角并同步记入局部航向记忆（纯转视角不是走路，清空卡墙帧差缓存防低灵敏度误判撞墙）。"""
        turn_camera_px(ctx, total_px, cooldown_s=(cooldown_s if not ctx.dry_run else 0.0))
        self.memory.on_turn(total_px, self.px_per_norm)
        self.prev_nav_thumb = None

    def _move(self, ctx: BotContext, keys: tuple[str, ...], duration_s: float, *, cooldown_s: float = 0.08) -> None:
        """执行方向键移动并同步估算局部 2D 坐标位移。"""
        hold_keys(ctx, keys, duration_s, cooldown_s=cooldown_s)
        self.memory.on_move(keys, duration_s)

    def _update_turn_gain(self, dx_norm: float) -> None:
        """闭环自校准鼠标灵敏度：响应低灵敏度机型，同时抑制反向过冲发散。"""
        if self.prev_align_dx is None or self.prev_align_turn == 0:
            return
        delta_dx = self.prev_align_dx - dx_norm
        if delta_dx * self.prev_align_turn > 0 and abs(delta_dx) >= 0.004:
            observed = max(900.0, min(28000.0, abs(self.prev_align_turn / delta_dx)))
            self.px_per_norm = self.px_per_norm * 0.40 + observed * 0.60
        elif abs(self.prev_align_turn) >= 120 and abs(delta_dx) < 0.004 and dx_norm * self.prev_align_dx > 0:
            self.px_per_norm = min(24000.0, self.px_per_norm * 1.75)
        elif dx_norm * self.prev_align_dx < 0 or abs(dx_norm) > abs(self.prev_align_dx) + 0.015:
            self.px_per_norm = max(900.0, self.px_per_norm * 0.65)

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
        self.prev_align_dx = None
        self.prev_align_turn = 0
        self.prev_nav_thumb = None
        self.stuck_streak = 0
        self.approached_door_recently = False
        self.last_door_dx = 0.0
        self.blind_approach_tries = 0
        self.portal_servo_tries = 0

        if failed_door_kind and self.recovery_count >= 2:
            self.deprioritized_doors.add(failed_door_kind)
            log.info("希尔伯特旅馆：门牌「%s」多次受阻，若有其他通畅出口将自动换门", failed_door_kind)

        # 仅在穷尽 5 次多方向物理脱困后仍完全卡死，才允许作为最后防线请求一次「脱离卡死」
        if self.recovery_count >= 5 and self.unstuck_used_in_room < 1:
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
                log.info("希尔伯特旅馆：贴门扇/门框受阻（第 %d 阶），S 后退 0.85s + 向 %s 横移 0.85s 绕开门扇", self.recovery_count, primary)
                self._move(ctx, ("S",), 0.85, cooldown_s=0.06)
                self._move(ctx, (primary,), 0.85, cooldown_s=0.08)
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

    def _reposition_to_find_doors(self, ctx: BotContext) -> str:
        """一圈扫完仍被柱子/屏风/墙角挡住看不到门时，主动换站位再看，绝不立刻脱离卡死！"""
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
        if self.unstuck_used_in_room < 1:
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
    ) -> str:
        """执行单拍寻门、对准、斜跑/横移进门或分场景物理脱困。"""
        image = frame.image
        near_portal = detect_near_golden_portal(image, allow_mid_front=self.approached_door_recently)
        doors = find_door_labels(image, ctx.ocr, layout=layout)
        if ignore_supply_shop:
            doors = [d for d in doors if d.kind != "补给商店"]
        for d in doors:
            self.memory.observe_marker(d, image.shape[1], image.shape[0])
        best_door = select_best_door(doors, door_priority, deprioritized=self.deprioritized_doors)

        # 刚领完奖后若处于原地初扫定位态，一旦当前画面发现门牌或贴脸金门立即结束初扫，顺势转正后移动
        if self.survey_pending and (best_door is not None or (near_portal is not None and near_portal.is_close_giant)):
            self.survey_pending = False

        door_right_ahead = (
            (best_door is not None and (best_door.center[1] / max(1.0, float(image.shape[0]))) <= 0.24)
            or (near_portal is not None and near_portal.is_close_giant and near_portal.edge_side == "")
        )

        # 极限时间兜底（75s）：仅在门不在眼前且长时间无法脱困时作为最后防线触发一次，绝不打断正常寻门
        now_t = ctx._clock()
        if self.room_entered_at is None:
            self.room_entered_at = now_t
        elif not ctx.dry_run and (now_t - self.room_entered_at) >= _EXTREME_STUCK_TIMEOUT_S:
            if door_right_ahead:
                self.room_entered_at = now_t - (_EXTREME_STUCK_TIMEOUT_S - 15.0)
            elif self.unstuck_used_in_room < 1:
                self.room_entered_at = now_t
                self.unstuck_used_in_room += 1
                log.warning("希尔伯特旅馆：单房寻门超过 %.0fs 仍未脱困，启用最后兜底「脱离卡死」", _EXTREME_STUCK_TIMEOUT_S)
                return "request_unstuck"
            else:
                self.room_entered_at = now_t

        # 1) 最高优先级：贴脸巨型金门 / 屏幕左右边缘半入镜贴脸金门 -> 视觉伺服穿门
        if near_portal is not None and near_portal.is_close_giant:
            self.scan_step = 0
            self.reposition_step = 0
            self.portal_servo_tries += 1
            if self.portal_servo_tries > 2:
                return self._recover_from_obstacle(ctx, kind="doorframe", door_dx=near_portal.cx_norm - CHAR_X_NORM)
            self._servo_near_portal(ctx, near_portal)
            return "continued"

        # 2) 临门中近金门接力（刚走近门导致门牌飞出屏幕顶，眼前正好是中近正前方金门）
        if (
            near_portal is not None
            and self.approached_door_recently
            and (best_door is None or (best_door.center[1] / max(1.0, float(image.shape[0]))) >= 0.22)
        ):
            self.scan_step = 0
            self.reposition_step = 0
            self.portal_servo_tries += 1
            if self.portal_servo_tries > 2:
                return self._recover_from_obstacle(ctx, kind="doorframe", door_dx=near_portal.cx_norm - CHAR_X_NORM)
            self._servo_near_portal(ctx, near_portal)
            return "continued"

        self.portal_servo_tries = 0

        # 3) 视野内有明确门牌 -> 越肩三区段进门（大偏斜转视角 / 远中距斜跑靠近 / 近距纯横移对正 / 对正直穿）
        if best_door is not None:
            self.scan_step = 0
            self.reposition_step = 0
            self.blind_approach_tries = 0
            fw = max(1.0, float(image.shape[1]))
            fh = max(1.0, float(image.shape[0]))
            cx, cy = best_door.center
            y_norm = cy / fh
            target_x = door_target_x_norm(y_norm)
            dx_norm = (cx / fw) - target_x

            self._update_turn_gain(dx_norm)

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

            deadzone = 0.050 if (y_norm >= 0.28 or y_norm < 0.17) else 0.045
            if abs(dx_norm) > deadzone:
                side = "D" if dx_norm > 0 else "A"

                # 3a-0) 贴门斜看专治（y < 0.16 且 |dx| > 0.08，如贴在门侧斜对着红墙）：
                # 先微退脱离门柱 + 把镜头真正转正朝向门洞，绝不顶着斜视角硬走 W 撞门柱！
                if y_norm < 0.16 and abs(dx_norm) > 0.08 and self.align_tries < 2:
                    self.align_tries += 1
                    turn_px = max(-2200, min(2200, int(round(dx_norm * self.px_per_norm))))
                    if abs(turn_px) < 180:
                        turn_px = 240 if dx_norm > 0 else -240
                    self.prev_align_dx = dx_norm
                    self.prev_align_turn = turn_px
                    self.last_door_dx = dx_norm
                    log.info(
                        "希尔伯特旅馆：门牌「%s」近距斜看（dx=%.3f, target=%.2f, y=%.2f），先微退并转视角 %dpx 正对门洞（防斜撞门柱）",
                        best_door.kind,
                        dx_norm,
                        target_x,
                        y_norm,
                        turn_px,
                    )
                    self._move(ctx, ("S",), 0.35, cooldown_s=0.05)
                    self._turn(ctx, turn_px, cooldown_s=0.10)
                    self.prev_nav_thumb = None
                    return "continued"

                # 3a) 中近距偏斜（0.16 <= y < 0.24 且门在视野前方 |dx|<=0.22）：纯横移 D/A 平移身体对正门洞，不拧镜头防擦门扇
                if y_norm < 0.24 and abs(dx_norm) <= 0.22 and (self.align_tries >= 1 or abs(dx_norm) <= 0.14):
                    shift_s = max(0.22, min(0.55, abs(dx_norm) * 2.3))
                    log.info(
                        "希尔伯特旅馆：门牌「%s」近距偏斜（dx=%.3f, target=%.2f, y=%.2f），%s 横移 %.2fs 对正门洞",
                        best_door.kind,
                        dx_norm,
                        target_x,
                        y_norm,
                        side,
                        shift_s,
                    )
                    self.prev_align_dx = None
                    self.prev_align_turn = 0
                    self.align_tries = 0
                    self.last_door_dx = dx_norm
                    self.prev_nav_thumb = frame_scene_thumb(image)
                    self._move(ctx, (side,), shift_s, cooldown_s=0.08)
                    return "continued"

                # 3b) 远中距中等偏斜（deadzone < |dx| <= 0.16）或已连转 2 次视角仍偏：边斜跑 W+D/W+A 边逼近，效率高且不依赖灵敏度！
                if (y_norm >= 0.24 and abs(dx_norm) <= 0.16) or self.align_tries >= 2:
                    diag_s = max(0.45, min(0.95, abs(dx_norm) * 5.2))
                    log.info(
                        "希尔伯特旅馆：门牌「%s」偏斜（dx=%.3f, target=%.2f, y=%.2f），斜跑 W+%s %.2fs 边靠近边对正",
                        best_door.kind,
                        dx_norm,
                        target_x,
                        y_norm,
                        side,
                        diag_s,
                    )
                    self.prev_align_dx = None
                    self.prev_align_turn = 0
                    self.align_tries = 0
                    self.last_door_dx = dx_norm
                    if y_norm <= 0.26:
                        self.approached_door_recently = True
                    self.prev_nav_thumb = frame_scene_thumb(image)
                    self._move(ctx, ("W", side), diag_s, cooldown_s=0.08)
                    return "continued"

                # 3c) 大偏斜（|dx| > 0.16）：先原地旋转视角把目标门带回正前方
                self.align_tries += 1
                turn_px = max(-2800, min(2800, int(round(dx_norm * self.px_per_norm))))
                if turn_px == 0:
                    turn_px = 140 if dx_norm > 0 else -140
                self.prev_align_dx = dx_norm
                self.prev_align_turn = turn_px
                log.info(
                    "希尔伯特旅馆：门牌「%s」大幅偏斜 %.3f（target=%.2f, y=%.2f, 增益 %.0f），视角粗对准 (%d/2) -> %dpx",
                    best_door.kind,
                    dx_norm,
                    target_x,
                    y_norm,
                    self.px_per_norm,
                    self.align_tries,
                    turn_px,
                )
                self._turn(ctx, turn_px, cooldown_s=0.10)
                return "continued"

            # 3d) 已精准对准越肩人物中轴 -> 稳步直穿
            self.align_tries = 0
            self.prev_align_dx = None
            self.prev_align_turn = 0
            self.last_door_dx = dx_norm
            self.door_walk_steps += 1
            if self.door_walk_steps > 10:
                return self._recover_from_obstacle(
                    ctx,
                    kind="doorframe" if y_norm < 0.20 else "furniture",
                    door_dx=dx_norm,
                    failed_door_kind=best_door.kind,
                )

            if y_norm <= 0.18:
                walk_s = 1.10
                self.approached_door_recently = True
            elif y_norm <= 0.26:
                walk_s = 0.85
                self.approached_door_recently = True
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
            self.prev_nav_thumb = frame_scene_thumb(image)
            self._move(ctx, ("W",), walk_s, cooldown_s=0.10)
            return "continued"

        # 4) 视野暂未识别到门牌
        self.prev_align_dx = None
        self.prev_align_turn = 0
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

        # 4a) 临门盲区接力：刚在中近距对准大门前进后门牌正常升出顶边，先补冲最多 2 步直穿，绝不立刻乱扫！
        if self.approached_door_recently and self.blind_approach_tries < 2:
            self.blind_approach_tries += 1
            self.scan_step = 0
            if abs(self.last_door_dx) > 0.03:
                side = "D" if self.last_door_dx > 0 else "A"
                shift_s = max(0.20, min(0.42, abs(self.last_door_dx) * 2.0))
                log.info(
                    "希尔伯特旅馆：门牌已升出屏幕顶（临门接力 %d/2），先 %s 微调 %.2fs 后直穿进门",
                    self.blind_approach_tries,
                    side,
                    shift_s,
                )
                self._move(ctx, (side,), shift_s, cooldown_s=0.06)
            else:
                log.info("希尔伯特旅馆：门牌已升出屏幕顶（临门接力 %d/2），正前方直穿进门", self.blind_approach_tries)
            self._move(ctx, ("W",), 0.95, cooldown_s=0.10)
            return "continued"
        if self.approached_door_recently:
            self.approached_door_recently = False
            self.blind_approach_tries = 0

        # 4b) 门位记忆一键回看：之前已经记住了门的方位（如绕障/撞柱丢视野），直接精准转头看回门洞，告别反复转圈！
        if not self.survey_pending and self.memory.recall_tries < 2:
            recalled = self.memory.best_target_bearing(door_priority, deprioritized=self.deprioritized_doors)
            if recalled is not None:
                td, need_deg, dist_m = recalled
                self.memory.recall_tries += 1
                self.scan_step = 0
                if abs(need_deg) < 8.0 and abs(self.last_door_dx) > 0.03:
                    # 航位推算认为已在正前但仍未看见门（常因实机低灵敏度未转到位）-> 沿上次偏斜方向继续补转
                    turn_px = 420 if self.last_door_dx > 0 else -420
                else:
                    turn_px = max(-3600, min(3600, int(round((need_deg / _FOV_H_DEG) * self.px_per_norm))))
                    if abs(turn_px) < 220:
                        turn_px = 360 if (need_deg >= 0) else -360
                log.info(
                    "希尔伯特旅馆：记忆定位回看「%s」（估算方位 %+.0f°，距离 %.1fm，第 %d/2 次）-> %dpx",
                    td.kind,
                    need_deg,
                    dist_m,
                    self.memory.recall_tries,
                    turn_px,
                )
                if dist_m <= 4.8:
                    # 离记住的门很近却丢了视野（大概率贴在门柱/花瓶旁或门牌顶出屏幕上沿），先微退拉出视野再转头正对门洞
                    self._move(ctx, ("S",), 0.45, cooldown_s=0.06)
                self._turn(ctx, turn_px, cooldown_s=0.14)
                self.prev_nav_thumb = None
                return "continued"

        # 4c) 远距信标（非原地初扫时）：先追门旁「住宿激励」或远距金光门洞拉近距离待门牌显现
        if not self.survey_pending:
            far_inc = find_world_beacon(image, ctx.ocr, ("住宿激励", "住宿激"), layout=layout)
            if far_inc is not None:
                self.scan_step = 0
                log.info("希尔伯特旅馆：远处暂未出字，先朝门旁「住宿激励」信标拉近距离")
                approach_target_x(ctx, far_inc.center[0], image.shape[1], walk_s=0.90, px_per_norm=self.px_per_norm)
                return "continued"

            gold_blobs = find_golden_door_blobs(image, layout=layout)
            if gold_blobs:
                self.scan_step = 0
                _, gx, _ = gold_blobs[0]
                log.info("希尔伯特旅馆：远处检测到金光门洞 x=%d，先拉近距离待门牌显示", gx)
                approach_target_x(ctx, gx, image.shape[1], walk_s=0.85, px_per_norm=self.px_per_norm)
                return "continued"

        # 4d) 原地有序环视扫描：第 1 步先微左看避开人物头遮挡，随后按自适应步长原地扫完一圈（绝不提前乱走）
        self.scan_step += 1
        sweep_px = max(900, min(3600, int(round(0.45 * self.px_per_norm))))
        if self.scan_step == 1:
            left_peek = -max(520, min(1400, int(round(0.22 * self.px_per_norm))))
            log.info("希尔伯特旅馆：原地环视寻门，先微向左看避开人物头遮挡 (%d/7 -> %dpx)...", self.scan_step, left_peek)
            self._turn(ctx, left_peek, cooldown_s=0.16)
            return "continued"
        if self.scan_step <= 7:
            log.info("希尔伯特旅馆：原地水平环视寻门 (%d/7 -> +%dpx)...", self.scan_step, sweep_px)
            self._turn(ctx, sweep_px, cooldown_s=0.16)
            return "continued"

        # 扫完一圈仍无门 -> 结束原地初扫态，执行 4 向换位探索绕开柱子/屏风/墙角，绝不直接脱离卡死
        self.survey_pending = False
        self.scan_step = 0
        return self._reposition_to_find_doors(ctx)


_PRE_INTERACT_PROMPTS: tuple[str, ...] = ("开启战斗", "开启事件")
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
) -> str | None:
    """按住单个或多个方向键移动期间高频监测 `[F]` 交互提示，一出现立刻松键急停并返回命中文案。

    同时支持前进逼近（W / W+A / W+D）与走过头后回退（S / S+A / S+D），异常或 F8 急停时必逆序松开全部按键。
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
    try:
        for k in clean:
            ctx.input.key_down(k)
            pressed.append(k)
        while ctx._clock() < end:
            ctx.check_stop()
            step = min(poll_s, max(0.02, end - ctx._clock()))
            ctx.sleep(step)
            try:
                f = ctx.grab()
            except BlackFrameError:
                return None
            prompt = find_interact_prompt(f.image, ctx.ocr, layout=layout)
            if prompt is not None and prompt in expected_prompts:
                return prompt
        return None
    finally:
        for k in reversed(pressed):
            ctx.input.key_up(k)
        ctx.sleep(0.06)


@dataclass
class PreInteractNavigator:
    """「与目标交互后开启战斗 / 进行随机事件」房间的防走过头控制器。

    核心防呆机制：
    - 当左侧任务提示框仍显示「与目标交互后...」时，前方出口门尚未解锁（红叉封锁）；
    - 采用越肩短步贴近（target_x≈0.40，步长 0.42s）并全程高频监测 [F]，避免一步冲过电话机/沙漏；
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
            # 房间中央事件电话机/沙漏较近，左越肩人物投影约在 x=0.37..0.41，取 0.40 避免从右侧擦身走过头
            dx_norm = (beacon.center[0] / fw) - 0.40
            self.last_beacon_dx = dx_norm

            if abs(dx_norm) > 0.20:
                turn_px = max(-2200, min(2200, int(round(dx_norm * min(8000.0, px_per_norm)))))
                log.info("希尔伯特旅馆：交互目标「%s」偏斜 %.2f，先转向 %dpx 对准", beacon.label, dx_norm, turn_px)
                turn_camera_px(ctx, turn_px, cooldown_s=0.10 if not ctx.dry_run else 0.0)
                self.prev_thumb = None
                return

            if abs(dx_norm) > 0.07:
                side = "D" if dx_norm > 0 else "A"
                log.info("希尔伯特旅馆：交互目标「%s」略偏（dx=%.2f），短步斜跑 W+%s 逼近并监测 [F]", beacon.label, dx_norm, side)
                hit = move_watching_interact(ctx, ("W", side), 0.42, _PRE_INTERACT_PROMPTS, layout)
            else:
                log.info("希尔伯特旅馆：交互目标「%s」已对准，短步前进并监测 [F]", beacon.label)
                hit = move_watching_interact(ctx, ("W",), 0.42, _PRE_INTERACT_PROMPTS, layout)
            if hit is not None:
                log.info("希尔伯特旅馆：前进途中命中 [%s]，立即按 F 激活", hit)
                self.reset_room()
                ctx.press("F", cooldown_s=0.7 if not ctx.dry_run else 0.0)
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

