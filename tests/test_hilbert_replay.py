"""希尔伯特旅馆隐藏离线复盘采集器（replay.py）及隐藏 CLI 开关回归测试。"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from svhp.activities.hilbert.config import HilbertConfig
from svhp.activities.hilbert.replay import (
    REPLAY_DIR_ENV_VAR,
    REPLAY_ENV_VAR,
    REPLAY_FRAMES_ENV_VAR,
    HilbertReplayRecorder,
    is_hilbert_replay_enabled,
)
from svhp.activities.hilbert.runner import _run_hilbert_combat, run_hilbert
from svhp.activities.hilbert.vision import HilbertLayout
from svhp.capture import CanvasTransform, CapturedFrame, FrameSource
from svhp.engine import BotContext, StopRequested
from svhp.input import DryRunInput
from svhp.scheduler import CLI_HELP_SUMMARY, add_gui_launch_arguments, parse_gui_launch_args
from svhp.vision import OcrBox


def _box(cx: int, cy: int, w: int = 80, h: int = 28) -> tuple[tuple[int, int], ...]:
    x0, y0, x1, y1 = cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _bright_frame() -> np.ndarray:
    """构造含高亮左下角 UID 区与顶部 OSD 区的合成测试帧，用于校验脱敏遮盖。"""
    img = np.full((1080, 1920, 3), 200, dtype=np.uint8)
    # 左下角 UID 区域涂亮白，脱敏后应被遮黑
    img[1026:1080, 0:480] = 255
    # 顶部 OSD 区域涂亮白，脱敏后应被遮黑
    img[0:32, :] = 255
    return img


class _ScriptedOcr:
    def __init__(self, initial: list[tuple[str, tuple[tuple[int, int], ...], float]] | None = None) -> None:
        self._lines = list(initial or [])

    def set_lines(self, lines: list[tuple[str, tuple[tuple[int, int], ...], float]]) -> None:
        self._lines = list(lines)

    def read(self, image: np.ndarray, *, roi=None, use_cache: bool = True) -> list[OcrBox]:
        h, w = image.shape[:2]
        out: list[OcrBox] = []
        rx0 = int(roi[0] * w) if roi else 0
        ry0 = int(roi[1] * h) if roi else 0
        rx1 = int(roi[2] * w) if roi else w
        ry1 = int(roi[3] * h) if roi else h
        for text, poly, conf in self._lines:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            cx, cy = (min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2
            if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                out.append(OcrBox(text=text, confidence=conf, box=poly))
        return out


class _SequenceSource(FrameSource):
    kind = "test_seq"

    def __init__(self, steps: list[tuple[np.ndarray, list[tuple[str, tuple[int, int, int, int], float]]]], ocr: _ScriptedOcr) -> None:
        self._steps = steps
        self._ocr = ocr
        self._idx = 0

    def grab(self) -> CapturedFrame:
        cur = min(self._idx, len(self._steps) - 1)
        img, lines = self._steps[cur]
        self._idx += 1
        self._ocr.set_lines(lines)
        return CapturedFrame(
            image=img,
            client_image=img,
            transform=CanvasTransform(client_origin=(0, 0), client_size=(1920, 1080)),
            source=self.kind,
        )

    def close(self) -> None:
        pass


def test_replay_disabled_by_default_and_hidden_from_help(monkeypatch, tmp_path: Path):
    """默认关闭（零目录、零文件），且 --hilbert-replay 绝不暴露在普通用户的 CLI 帮助中。"""
    monkeypatch.delenv(REPLAY_ENV_VAR, raising=False)
    monkeypatch.delenv(REPLAY_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv(REPLAY_FRAMES_ENV_VAR, raising=False)

    assert is_hilbert_replay_enabled() is False
    rec = HilbertReplayRecorder.from_env(HilbertConfig(), logs_dir=tmp_path)
    assert rec is None
    assert list(tmp_path.iterdir()) == []

    # 即使显式设为 0/false 也不启用
    for off_val in ("0", "false", "off", ""):
        monkeypatch.setenv(REPLAY_ENV_VAR, off_val)
        assert is_hilbert_replay_enabled() is False
        assert HilbertReplayRecorder.from_env(HilbertConfig(), logs_dir=tmp_path) is None

    # 帮助文本中不出现隐藏参数
    assert "hilbert-replay" not in CLI_HELP_SUMMARY
    p = argparse.ArgumentParser(prog="SilverRoutine")
    add_gui_launch_arguments(p)
    assert "hilbert-replay" not in p.format_help()

    # 传入隐藏参数可被宽容解析器静默识别
    opts = parse_gui_launch_args(["--hilbert-replay"])
    assert opts.parse_error == ""
    assert opts.hilbert_replay is True
    assert parse_gui_launch_args([]).hilbert_replay is False


def test_replay_recorder_masks_frames_sanitizes_and_zips_with_prune(monkeypatch, tmp_path: Path):
    """验证关键帧节流、UID/OSD 遮黑、日志与 JSON 脱敏、单包 zip 汇总及旧包滚动清理。"""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    # 写入一份含敏感 UID、用户路径与 API Key 的会话日志
    (logs_dir / "latest.log").write_text(
        "12:00:00 INFO UID:1002602682 path=C:\\Users\\alice\\secret key=sk-1234567890abcdef123456\n",
        encoding="utf-8",
    )

    out_root = tmp_path / "replays"
    out_root.mkdir(parents=True, exist_ok=True)
    # 预置 3 份旧复盘包，配合 keep_last=2 校验自动滚动清理
    for old_name in ("replay_20260101_000001", "replay_20260101_000002", "replay_20260101_000003"):
        (out_root / old_name).mkdir()
        (out_root / f"{old_name}.zip").write_bytes(b"old")

    now = [100.0]
    rec = HilbertReplayRecorder(
        HilbertConfig(combat_preset="general", tier_name="辉煌岁月层级"),
        resolved_profile_id="general_universal",
        output_root=out_root,
        logs_dir=logs_dir,
        capture_frames=True,
        keep_last=2,
        periodic_interval_s=10.0,
        max_frames_per_combat=5,
        clock=lambda: now[0],
    )
    frame = _bright_frame()
    trace = rec.begin_combat(room_key=(5, 12), preset="general", now=now[0])

    # t=100.5 (<2.0s) 不采 start 帧
    now[0] = 100.5
    assert rec.maybe_sample_combat_frame(trace, frame, now[0]) is None

    # t=102.2 (>=2.0s) 采 start 帧
    now[0] = 102.2
    f_start = rec.maybe_sample_combat_frame(trace, frame, now[0])
    assert f_start is not None and f_start.endswith("_start.jpg")

    # 放 Q 后 0.9s 采 after_q1 帧
    now[0] = 104.0
    trace.mark_q_cast(now[0])
    now[0] = 104.5
    assert rec.maybe_sample_combat_frame(trace, frame, now[0]) is None
    now[0] = 105.0
    f_q = rec.maybe_sample_combat_frame(trace, frame, now[0])
    assert f_q is not None and f_q.endswith("_after_q1.jpg")

    # 周期采样（距离 start >= 10s）
    now[0] = 113.0
    f_per = rec.maybe_sample_combat_frame(trace, frame, now[0])
    assert f_per is not None and f_per.endswith("_periodic.jpg")

    # 结束帧
    now[0] = 118.0
    rec.end_combat(trace, exit_page="card_select", now=now[0], final_image=frame)
    assert len(trace.frames) == 4

    # 外部决策记录同时包含敏感信息，校验 finalize 脱敏
    ext_sink: list[dict] = []
    sink = rec.make_decision_sink(ext_sink)
    sink.append({"kind": "card_select", "note": "UID:1002602682", "api_key": "sk-abcdef1234567890abcd"})
    assert len(ext_sink) == 1 and len(rec.decisions) == 1

    zip_path = rec.finalize(summary="完成 1 轮", now=now[0])
    assert zip_path is not None and zip_path.is_file()

    # 校验旧包已被滚动清理，仅保留最新 2 组
    remaining_zips = sorted(p.name for p in out_root.glob("replay_*.zip"))
    assert len(remaining_zips) == 2
    assert zip_path.name in remaining_zips

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "telemetry.json" in names
        assert "session.log" in names
        jpg_names = [n for n in names if n.startswith("frames/") and n.endswith(".jpg")]
        assert len(jpg_names) == 4

        # 校验 UID 与 OSD 区域已被遮黑
        raw_jpg = zf.read(jpg_names[0])
        decoded = cv2.imdecode(np.frombuffer(raw_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert float(decoded[1040:1075, 10:420].mean()) < 10.0  # 左下 UID 区
        assert float(decoded[0:24, 20:1800].mean()) < 10.0      # 顶部 OSD 区
        assert float(decoded[400:600, 800:1100].mean()) > 170.0  # 画面正文区保留

        # 校验 telemetry.json 与 session.log 敏感信息脱敏
        tel = json.loads(zf.read("telemetry.json").decode("utf-8"))
        assert tel["config"]["combat_preset"] == "general"
        assert tel["combats"][0]["q_casts"] == 1
        assert tel["combats"][0]["q_offsets_s"] == [4.0]
        assert tel["decisions"][0]["api_key"] == "[REDACTED]"
        assert "1002602682" not in json.dumps(tel, ensure_ascii=False)

        log_text = zf.read("session.log").decode("utf-8")
        assert "1002602682" not in log_text
        assert "alice" not in log_text
        assert "1234567890abcdef" not in log_text


def test_replay_from_env_json_only_mode(monkeypatch, tmp_path: Path):
    """SVHP_HILBERT_REPLAY=1 且 SVHP_HILBERT_REPLAY_FRAMES=0 时仅写 JSON 不存关键帧。"""
    monkeypatch.setenv(REPLAY_ENV_VAR, "1")
    monkeypatch.setenv(REPLAY_FRAMES_ENV_VAR, "0")
    monkeypatch.setenv(REPLAY_DIR_ENV_VAR, str(tmp_path / "custom_out"))

    rec = HilbertReplayRecorder.from_env(HilbertConfig(combat_preset="heavy_loop"), logs_dir=tmp_path)
    assert rec is not None
    trace = rec.begin_combat(room_key=(2, 12), preset="heavy_loop", now=10.0)
    assert rec.maybe_sample_combat_frame(trace, _bright_frame(), 15.0) is None
    rec.end_combat(trace, exit_page="ended", now=20.0, final_image=_bright_frame())
    zp = rec.finalize(now=20.0)
    assert zp is not None and zp.is_file()
    with zipfile.ZipFile(zp, "r") as zf:
        assert not any(n.startswith("frames/") for n in zf.namelist())
        assert "telemetry.json" in zf.namelist()


def test_combat_and_run_hilbert_record_metrics_and_finalize_on_f8(tmp_path: Path):
    """端到端校验：主角通用预设战斗指标统计 + run_hilbert 选卡明细 + F8 急停仍必落盘打包。"""
    img = _bright_frame()
    ocr = _ScriptedOcr()
    layout = HilbertLayout()
    now = [0.0]

    def _sleep(sec: float) -> None:
        now[0] += float(sec)

    # 1) 测试 _run_hilbert_combat 记录主角（general 预设）的普攻、E、协战、黄光化解、退出页面
    combat_hud = [
        ("击败所有敌人：0/4", _box(162, 271), 0.99),
    ]
    combat_parry = [*combat_hud, ("化解", _box(960, 520), 0.99)]
    card_exit = [
        ("礼宾卡选择", _box(171, 64), 0.99),
        ("确认", _box(1717, 987), 0.99),
    ]
    steps_combat = [
        (img, combat_hud),
        (img, combat_parry),
        (img, card_exit),
    ]
    rec_c = HilbertReplayRecorder(
        HilbertConfig(combat_preset="general", helper_skill_interval_s=0.0),
        resolved_profile_id="general_universal",
        output_root=tmp_path / "r1",
        logs_dir=tmp_path,
        capture_frames=True,
        clock=lambda: now[0],
    )
    ctx_c = BotContext(
        _SequenceSource(steps_combat, ocr),
        ocr=ocr,
        input_backend=DryRunInput(),
        dry_run=True,
        clock_fn=lambda: now[0],
        sleep_fn=_sleep,
    )
    # 第一帧走完 1 轮 general 连招（1 E + 4 普攻）后 dry_run 立即返回
    exit_p = _run_hilbert_combat(
        ctx_c,
        HilbertConfig(combat_preset="general", helper_skill_interval_s=0.0),
        layout,
        room_key=(3, 12),
        recorder=rec_c,
    )
    assert exit_p == "dry_run_combat_done"
    assert len(rec_c.combats) == 1
    c0 = rec_c.combats[0]
    assert c0.preset == "general"
    assert c0.room == [3, 12]
    assert c0.combo_rounds == 1
    assert c0.e_casts == 1
    assert c0.basic_attacks == 4
    assert c0.exit_page == "dry_run_combat_done"

    # 2) 测试 run_hilbert 触发选卡后遇 F8（StopRequested），仍必落盘 telemetry.json 与 .zip 且记录完整候选卡
    stop_flag = [False]
    steps_run = [
        (
            img,
            [
                ("礼宾卡选择", _box(171, 64), 0.99),
                ("确认", _box(1717, 987), 0.99),
                ("攻击力提升20%", _box(480, 560), 0.99),
                ("暴击率提升15%", _box(960, 560), 0.99),
                ("生命值提升30%", _box(1440, 560), 0.99),
            ],
        ),
        (img, [("进度", _box(77, 131), 0.99), ("3/12", _box(82, 165), 0.99)]),
    ]
    seq_src = _SequenceSource(steps_run, ocr)

    class _StopOnSecondGrab(FrameSource):
        kind = "test_stop_seq"

        def grab(self) -> CapturedFrame:
            if seq_src._idx >= 1:
                stop_flag[0] = True
            return seq_src.grab()

        def close(self) -> None:
            pass

    rec_run = HilbertReplayRecorder(
        HilbertConfig(start_mode="in_game", combat_preset="general"),
        resolved_profile_id="general_universal",
        output_root=tmp_path / "r2",
        logs_dir=tmp_path,
        capture_frames=False,
        clock=lambda: now[0],
    )
    ext_sink: list[dict] = []
    ctx_run = BotContext(
        _StopOnSecondGrab(),
        ocr=ocr,
        input_backend=DryRunInput(),
        dry_run=True,
        stop_check=lambda: stop_flag[0],
        clock_fn=lambda: now[0],
        sleep_fn=_sleep,
    )
    with pytest.raises(StopRequested):
        run_hilbert(
            ctx_run,
            HilbertConfig(start_mode="in_game", combat_preset="general"),
            max_loops=4,
            telemetry_sink=ext_sink,
            replay_recorder=rec_run,
        )

    assert len(ext_sink) == 1
    assert rec_run.zip_path is not None and rec_run.zip_path.is_file()
    with zipfile.ZipFile(rec_run.zip_path, "r") as zf:
        tel = json.loads(zf.read("telemetry.json").decode("utf-8"))
        assert tel["error"] is not None and "StopRequested" in tel["error"]
        assert len(tel["decisions"]) == 1
        assert tel["decisions"][0]["kind"] == "card_select"
        assert len(tel["decisions"][0]["offered"]) == 3
