"""希尔伯特旅馆隐藏离线复盘采集器（默认关闭，对 Release 普通用户零 UI、零开销）。

仅当显式开启环境变量 ``SVHP_HILBERT_REPLAY=1`` 或传入隐藏命令行参数 ``--hilbert-replay`` 时激活：
- 完整落盘三选一候选卡、商店全部评估货架、每场战斗节奏统计（普攻/重击/E/Q/协战/化解/闪避/耗时）；
- 低频采集脱敏战斗关键帧（开战、放 Q 后、周期采样、结束/战败，强制遮盖左下 UID 与顶部 OSD）；
- 运行结束（含 F8 急停/超时/异常）时自动汇总并脱敏打包为单个 ``replay_YYYYMMDD_HHMMSS.zip``，
  便于协作者使用官方 Release 包跑完新角色后直接回传做离线手法与构筑优化。
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from svhp.config import is_high_performance_mode
from svhp.diagnostics import LOGS_DIR, mask_sensitive_regions, sanitize_json_data, sanitize_text

from .config import HilbertConfig

log = logging.getLogger("svhp")

REPLAY_ENV_VAR = "SVHP_HILBERT_REPLAY"
REPLAY_FRAMES_ENV_VAR = "SVHP_HILBERT_REPLAY_FRAMES"
REPLAY_DIR_ENV_VAR = "SVHP_HILBERT_REPLAY_DIR"

DEFAULT_REPLAY_KEEP_LAST = 10
DEFAULT_PERIODIC_FRAME_INTERVAL_S = 12.0
DEFAULT_START_FRAME_DELAY_S = 2.0
DEFAULT_AFTER_Q_FRAME_DELAY_S = 0.9
DEFAULT_MAX_FRAMES_PER_COMBAT = 14
DEFAULT_JPEG_QUALITY = 78

_TRUTHY = frozenset({"1", "true", "yes", "on", "y"})
_FALSY = frozenset({"0", "false", "no", "off", "n"})
_REPLAY_NAME_RE = re.compile(r"^replay_\d{8}_\d{6}(?:_\d+)?(?:\.zip)?$")
_SESSION_LOG_RE = re.compile(r"^session_\d{8}_\d{6}(?:_\d+)?\.log$")


def is_hilbert_replay_enabled() -> bool:
    """检查是否显式开启了旅馆隐藏离线复盘采集（默认 False）。"""
    raw = str(os.environ.get(REPLAY_ENV_VAR, "") or "").strip().lower()
    return raw in _TRUTHY


def _is_replay_frames_enabled() -> bool:
    raw = str(os.environ.get(REPLAY_FRAMES_ENV_VAR, "1") or "1").strip().lower()
    return raw not in _FALSY


@dataclass
class CombatTrace:
    """单场战斗的结构化复盘统计（用于离线分析角色手法、技能循环与受击节奏）。"""

    combat_index: int
    room: list[int] | None
    preset: str
    started_offset_s: float
    simplified_combat: bool | None = None
    duration_s: float = 0.0
    exit_page: str = ""
    combo_rounds: int = 0
    basic_attacks: int = 0
    heavy_attacks: int = 0
    e_casts: int = 0
    q_casts: int = 0
    q_offsets_s: list[float] = field(default_factory=list)
    helper_casts: dict[str, int] = field(default_factory=lambda: {"2": 0, "3": 0, "4": 0})
    parries: int = 0
    dodges: int = 0
    frames: list[str] = field(default_factory=list)

    # 仅内存期用于关键帧采样节流，不序列化进 telemetry.json
    _started_at: float = field(default=0.0, repr=False)
    _start_frame_saved: bool = field(default=False, repr=False)
    _last_periodic_frame_at: float | None = field(default=None, repr=False)
    _pending_after_q_at: float | None = field(default=None, repr=False)
    _closed: bool = field(default=False, repr=False)

    def mark_q_cast(self, now: float) -> None:
        self.q_casts += 1
        rel = round(max(0.0, now - self._started_at), 2)
        self.q_offsets_s.append(rel)
        self._pending_after_q_at = now + DEFAULT_AFTER_Q_FRAME_DELAY_S

    def mark_helper_cast(self, key: str) -> None:
        k = str(key)
        self.helper_casts[k] = self.helper_casts.get(k, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "combat_index": self.combat_index,
            "room": self.room,
            "preset": self.preset,
            "simplified_combat": self.simplified_combat,
            "started_offset_s": round(self.started_offset_s, 2),
            "duration_s": round(self.duration_s, 2),
            "exit_page": self.exit_page,
            "combo_rounds": self.combo_rounds,
            "basic_attacks": self.basic_attacks,
            "heavy_attacks": self.heavy_attacks,
            "e_casts": self.e_casts,
            "q_casts": self.q_casts,
            "q_offsets_s": list(self.q_offsets_s),
            "helper_casts": dict(self.helper_casts),
            "parries": self.parries,
            "dodges": self.dodges,
            "frames": list(self.frames),
        }


class _TeeDecisionList(list):
    """把写入 decisions 的条目同步镜像给外部调用方传入的 telemetry_sink。"""

    def __init__(self, primary: list[dict], mirror: list[dict] | None = None) -> None:
        super().__init__()
        self._primary = primary
        self._mirror = mirror

    def append(self, item: dict) -> None:  # type: ignore[override]
        super().append(item)
        self._primary.append(item)
        if self._mirror is not None and self._mirror is not self._primary:
            self._mirror.append(item)


def _prune_old_replays(root: Path, keep_last: int = DEFAULT_REPLAY_KEEP_LAST) -> int:
    """滚动保留最近 N 份复盘目录/压缩包，防止长期采集占满磁盘。"""
    if not root.exists():
        return 0
    keep = max(1, int(keep_last))
    stems: dict[str, list[Path]] = {}
    try:
        for p in root.iterdir():
            if not _REPLAY_NAME_RE.match(p.name):
                continue
            stem = p.name[:-4] if p.name.endswith(".zip") else p.name
            stems.setdefault(stem, []).append(p)
    except OSError:
        return 0

    ordered = sorted(stems.keys())
    overflow = len(ordered) - keep
    removed = 0
    for stem in ordered[: max(0, overflow)]:
        for target in stems[stem]:
            try:
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def _find_latest_session_log(logs_dir: Path) -> Path | None:
    """定位当前会话的脱敏日志（优先 latest.log，其次最新 session_*.log）。"""
    if not logs_dir.is_dir():
        return None
    latest = logs_dir / "latest.log"
    try:
        if latest.is_file() and latest.stat().st_size > 0:
            return latest
    except OSError:
        pass
    try:
        cands = sorted(
            (p for p in logs_dir.iterdir() if p.is_file() and _SESSION_LOG_RE.match(p.name)),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return cands[0] if cands else None
    except OSError:
        return None


class HilbertReplayRecorder:
    """希尔伯特旅馆单次运行的离线复盘采集与脱敏打包器。"""

    def __init__(
        self,
        cfg: HilbertConfig,
        *,
        resolved_profile_id: str = "",
        output_root: Path | None = None,
        logs_dir: Path = LOGS_DIR,
        capture_frames: bool = True,
        keep_last: int = DEFAULT_REPLAY_KEEP_LAST,
        periodic_interval_s: float = DEFAULT_PERIODIC_FRAME_INTERVAL_S,
        max_frames_per_combat: int = DEFAULT_MAX_FRAMES_PER_COMBAT,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = cfg
        self._resolved_profile_id = str(resolved_profile_id or "")
        self._logs_dir = Path(logs_dir)
        self._output_root = Path(output_root) if output_root is not None else (self._logs_dir / "hilbert_replay")
        self._capture_frames = bool(capture_frames)
        self._keep_last = max(1, int(keep_last))
        self._periodic_interval_s = max(1.0, float(periodic_interval_s))
        self._max_frames_per_combat = max(1, int(max_frames_per_combat))
        self._clock = clock

        self._started_wall = datetime.now()
        self._started_mono = float(self._clock())
        self._session_name = f"replay_{self._started_wall.strftime('%Y%m%d_%H%M%S')}"
        self._session_dir = self._pick_unique_dir(self._output_root, self._session_name)
        self._frames_dir = self._session_dir / "frames"
        self._finalized = False
        self.zip_path: Path | None = None
        self.telemetry_path: Path | None = None

        self.decisions: list[dict[str, Any]] = []
        self.combats: list[CombatTrace] = []
        self.room_events: list[dict[str, Any]] = []

        try:
            self._session_dir.mkdir(parents=True, exist_ok=True)
            if self._capture_frames:
                self._frames_dir.mkdir(parents=True, exist_ok=True)
            _prune_old_replays(self._output_root, keep_last=self._keep_last)
            log.info(
                "希尔伯特旅馆：已开启隐藏离线复盘采集（目录=%s，关键帧=%s）",
                self._session_dir,
                "开启" if self._capture_frames else "关闭",
            )
        except OSError as exc:
            log.warning("希尔伯特旅馆：初始化离线复盘目录失败（将降级跳过落盘）：%s", exc)

    @staticmethod
    def _pick_unique_dir(root: Path, base_name: str) -> Path:
        cand = root / base_name
        idx = 1
        while cand.exists() or (root / f"{cand.name}.zip").exists():
            cand = root / f"{base_name}_{idx}"
            idx += 1
        return cand

    @classmethod
    def from_env(
        cls,
        cfg: HilbertConfig,
        *,
        resolved_profile_id: str = "",
        logs_dir: Path = LOGS_DIR,
        clock: Callable[[], float] = time.monotonic,
    ) -> HilbertReplayRecorder | None:
        """若未开启 ``SVHP_HILBERT_REPLAY``，直接返回 ``None``（零开销短路）。"""
        if not is_hilbert_replay_enabled():
            return None
        custom_dir = str(os.environ.get(REPLAY_DIR_ENV_VAR, "") or "").strip()
        out_root = Path(custom_dir) if custom_dir else (Path(logs_dir) / "hilbert_replay")
        return cls(
            cfg,
            resolved_profile_id=resolved_profile_id,
            output_root=out_root,
            logs_dir=logs_dir,
            capture_frames=_is_replay_frames_enabled(),
            clock=clock,
        )

    def make_decision_sink(self, external_sink: list[dict] | None = None) -> list[dict]:
        """返回一个与外部 ``telemetry_sink`` 同步镜像的决策列表。"""
        if external_sink is None:
            return self.decisions
        return _TeeDecisionList(self.decisions, external_sink)

    def record_event(
        self,
        kind: str,
        *,
        room: tuple[int, int] | None = None,
        now: float | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        t = self._clock() if now is None else float(now)
        entry: dict[str, Any] = {
            "t_s": round(max(0.0, t - self._started_mono), 2),
            "kind": str(kind),
            "room": list(room) if room is not None else None,
        }
        if detail:
            entry["detail"] = detail
        self.room_events.append(entry)

    def begin_combat(
        self,
        *,
        room_key: tuple[int, int] | None,
        preset: str,
        now: float | None = None,
    ) -> CombatTrace:
        t = self._clock() if now is None else float(now)
        trace = CombatTrace(
            combat_index=len(self.combats) + 1,
            room=list(room_key) if room_key is not None else None,
            preset=str(preset or "general"),
            started_offset_s=max(0.0, t - self._started_mono),
            _started_at=t,
        )
        self.combats.append(trace)
        self.record_event("combat_start", room=room_key, now=t, detail={"combat_index": trace.combat_index, "preset": trace.preset})
        return trace

    def _save_masked_frame(self, trace: CombatTrace, image: np.ndarray, now: float, tag: str) -> str | None:
        if not self._capture_frames or image is None or getattr(image, "size", 0) == 0:
            return None
        if len(trace.frames) >= self._max_frames_per_combat:
            return None
        room_tag = f"r{trace.room[0]:02d}" if (trace.room and len(trace.room) >= 1) else "r00"
        elapsed_i = int(max(0.0, round(now - trace._started_at)))
        safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(tag or "frame"))[:24]
        fname = f"c{trace.combat_index:02d}_{room_tag}_{elapsed_i:03d}s_{len(trace.frames) + 1:02d}_{safe_tag}.jpg"
        out_path = self._frames_dir / fname
        try:
            self._frames_dir.mkdir(parents=True, exist_ok=True)
            masked = mask_sensitive_regions(image)
            ok, buf = cv2.imencode(".jpg", masked, [int(cv2.IMWRITE_JPEG_QUALITY), DEFAULT_JPEG_QUALITY])
            if ok:
                out_path.write_bytes(buf.tobytes())
                rel_name = f"frames/{fname}"
                trace.frames.append(rel_name)
                return rel_name
        except Exception as exc:
            log.debug("希尔伯特旅馆：保存复盘关键帧失败（已忽略）：%s", exc)
        return None

    def maybe_sample_combat_frame(
        self,
        trace: CombatTrace | None,
        image: np.ndarray | None,
        now: float | None = None,
        *,
        force_tag: str | None = None,
    ) -> str | None:
        """按低频规则采样战斗关键帧（开战 2s、放 Q 后 0.9s、每 12s 周期、以及显式强制标签）。"""
        if trace is None or image is None or not self._capture_frames:
            return None
        t = self._clock() if now is None else float(now)
        if force_tag:
            return self._save_masked_frame(trace, image, t, force_tag)

        if len(trace.frames) >= self._max_frames_per_combat:
            return None

        if trace._pending_after_q_at is not None and t >= trace._pending_after_q_at:
            trace._pending_after_q_at = None
            return self._save_masked_frame(trace, image, t, f"after_q{trace.q_casts}")

        if not trace._start_frame_saved and (t - trace._started_at) >= DEFAULT_START_FRAME_DELAY_S:
            trace._start_frame_saved = True
            trace._last_periodic_frame_at = t
            return self._save_masked_frame(trace, image, t, "start")

        if trace._start_frame_saved:
            last_p = trace._last_periodic_frame_at if trace._last_periodic_frame_at is not None else trace._started_at
            if (t - last_p) >= self._periodic_interval_s:
                trace._last_periodic_frame_at = t
                return self._save_masked_frame(trace, image, t, "periodic")
        return None

    def end_combat(
        self,
        trace: CombatTrace | None,
        *,
        exit_page: str,
        now: float | None = None,
        final_image: np.ndarray | None = None,
    ) -> None:
        if trace is None or trace._closed:
            return
        t = self._clock() if now is None else float(now)
        trace._closed = True
        trace.duration_s = max(0.0, t - trace._started_at)
        trace.exit_page = str(exit_page or "")
        if final_image is not None:
            end_tag = "failed" if exit_page == "combat_failed" else ("timeout" if exit_page == "timeout" else "end")
            self._save_masked_frame(trace, final_image, t, end_tag)
        self.record_event(
            "combat_end",
            room=(trace.room[0], trace.room[1]) if (trace.room and len(trace.room) == 2) else None,
            now=t,
            detail={
                "combat_index": trace.combat_index,
                "exit_page": trace.exit_page,
                "duration_s": round(trace.duration_s, 2),
                "q_casts": trace.q_casts,
                "e_casts": trace.e_casts,
                "parries": trace.parries,
                "dodges": trace.dodges,
            },
        )

    def finalize(
        self,
        *,
        stats: Any = None,
        summary: str = "",
        error: BaseException | None = None,
        now: float | None = None,
    ) -> Path | None:
        """写入脱敏 ``telemetry.json`` 并打包为单个 ``.zip`` 文件返回路径（任何异常均静默降级）。"""
        if self._finalized:
            return self.zip_path
        self._finalized = True
        t = self._clock() if now is None else float(now)
        finished_wall = datetime.now()

        stats_dict: dict[str, Any] = {}
        if stats is not None:
            try:
                stats_dict = asdict(stats)
            except TypeError:
                stats_dict = {k: v for k, v in vars(stats).items() if not k.startswith("_")}

        payload = {
            "schema_version": 1,
            "started_at": self._started_wall.isoformat(timespec="seconds"),
            "finished_at": finished_wall.isoformat(timespec="seconds"),
            "duration_s": round(max(0.0, t - self._started_mono), 2),
            "high_performance_mode": is_high_performance_mode(),
            "config": {
                "start_mode": self._cfg.start_mode,
                "play_mode": self._cfg.play_mode,
                "tier_name": self._cfg.tier_name,
                "difficulty": self._cfg.difficulty,
                "max_rounds": self._cfg.max_rounds,
                "door_preset": self._cfg.door_preset,
                "card_strategy": self._cfg.card_strategy,
                "combat_preset": self._cfg.combat_preset,
                "build_profile": self._cfg.build_profile,
                "resolved_profile_id": self._resolved_profile_id,
                "incentive_mode": self._cfg.incentive_mode,
                "supply_heal": self._cfg.supply_heal,
                "supply_buy": self._cfg.supply_buy,
                "auto_defend": self._cfg.auto_defend,
                "helper_skill_interval_s": self._cfg.helper_skill_interval_s,
            },
            "summary": str(summary or ""),
            "error": (f"{type(error).__name__}: {error}" if error is not None else None),
            "stats": stats_dict,
            "combats": [c.to_dict() for c in self.combats],
            "decisions": list(self.decisions),
            "room_events": list(self.room_events),
        }
        clean_payload = sanitize_json_data(payload)

        try:
            self._session_dir.mkdir(parents=True, exist_ok=True)
            tel_path = self._session_dir / "telemetry.json"
            tel_path.write_text(json.dumps(clean_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self.telemetry_path = tel_path

            zip_path = self._output_root / f"{self._session_dir.name}.zip"
            with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                zf.write(tel_path, arcname="telemetry.json")
                if self._frames_dir.is_dir():
                    for img_p in sorted(self._frames_dir.glob("*.jpg")):
                        zf.write(img_p, arcname=f"frames/{img_p.name}")
                session_log = _find_latest_session_log(self._logs_dir)
                if session_log is not None:
                    try:
                        raw_log = session_log.read_text(encoding="utf-8", errors="replace")
                        zf.writestr("session.log", sanitize_text(raw_log))
                    except OSError:
                        pass
            self.zip_path = zip_path
            _prune_old_replays(self._output_root, keep_last=self._keep_last)
            log.info(
                "希尔伯特旅馆：离线复盘包已生成 -> %s（战斗=%d 场，决策=%d 条，关键帧=%d 张）",
                zip_path,
                len(self.combats),
                len(self.decisions),
                sum(len(c.frames) for c in self.combats),
            )
            return zip_path
        except Exception as exc:
            log.warning("希尔伯特旅馆：离线复盘打包失败（不影响正常任务）：%s", exc)
            return None
