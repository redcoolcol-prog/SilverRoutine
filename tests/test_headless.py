"""无头模式离线单元测试（严禁启动游戏、严禁发送真实键鼠输入）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from svhp.capture import CapturedFrame
from svhp.coords import CanvasTransform
from svhp.headless import build_status, close_game, run_headless_task
from svhp.ledger import record_ledger_entry
from svhp.progress import record_step_progress
from svhp.vision import OcrBox


class _FakeSource:
    kind = "fake"

    def __init__(self, image: np.ndarray) -> None:
        self._frame = CapturedFrame(
            image=image,
            client_image=image,
            transform=CanvasTransform.identity(),
            source="fake",
            timestamp=0.0,
        )

    def grab(self) -> CapturedFrame:
        return self._frame

    def close(self) -> None:
        pass


class _FakeOcr:
    def __init__(self, boxes: list[OcrBox]) -> None:
        self._boxes = boxes

    def read(self, image: np.ndarray, roi=None, use_cache=None):  # noqa: ANN001
        if roi is None:
            return list(self._boxes)
        x0, y0, x1, y1 = roi
        h, w = image.shape[:2]
        rx0, ry0, rx1, ry1 = x0 * w, y0 * h, x1 * w, y1 * h
        return [b for b in self._boxes if rx0 <= b.center[0] <= rx1 and ry0 <= b.center[1] <= ry1]


def _menu_ocr() -> _FakeOcr:
    return _FakeOcr(
        [
            OcrBox(text="待办事项", confidence=0.98, box=((420, 480), (540, 480), (540, 520), (420, 520))),
            OcrBox(text="地产", confidence=0.98, box=((1400, 480), (1500, 480), (1500, 520), (1400, 520))),
            OcrBox(text="侦探行令", confidence=0.98, box=((1200, 480), (1340, 480), (1340, 520), (1200, 520))),
            OcrBox(text="同谋", confidence=0.98, box=((1110, 588), (1162, 588), (1162, 612), (1110, 612))),
        ]
    )


def _blank_frame() -> np.ndarray:
    return np.full((1080, 1920, 3), 24, dtype=np.uint8)


def test_headless_status_reads_progress_ledger_and_pipelines(tmp_path: Path) -> None:
    record_step_progress("stamina", "done", tmp_path / "daily_progress.json")
    record_ledger_entry(
        "stamina",
        "完成 4 轮，消耗精力约 120，剩余约 60",
        duration_s=95.0,
        path=tmp_path / "daily_ledger.jsonl",
    )
    status = build_status(tmp_path, include_windows=False)
    assert status["mode"] == "headless"
    assert status["schema_version"] == 1
    assert status["daily_progress"]["steps"]["stamina"] == "done"
    assert status["stamina_recovery"]["has_record"] is True
    assert status["stamina_recovery"]["cap"] == 240
    assert status["ledger_summary"]["today_stamina"] == 120
    assert len(status["pipelines"]) >= 3
    assert len(status["stamina_targets"]) >= 20
    assert "coffee" in status["activities"]
    assert "hilbert" in status["activities"]
    assert "redvine" in status["activities"]
    # 确认序列化后合法
    encoded = json.dumps(status, ensure_ascii=False)
    assert "daily" in encoded


def test_headless_daily_dry_run_emits_jsonl_and_no_pyside6(tmp_path: Path) -> None:
    events: list[dict] = []
    with patch("svhp.tasks.daily.detect_page", return_value=SimpleNamespace(page="menu", reason="mock")):
        with patch("svhp.tasks.daily.ensure_menu_page1", return_value=True):
            result = run_headless_task(
                "daily",
                dry_run=True,
                source_override=_FakeSource(_blank_frame()),
                ocr_override=_menu_ocr(),
                data_dir=tmp_path,
                emit=events.append,
            )
    assert result["ok"] is True
    assert result["dry_run"] is True
    assert "[演练]" in result["summary"]
    assert events[0]["event"] == "ready"
    assert any(e["event"] == "step" and e["status"] == "planned" for e in events)
    assert events[-1]["event"] == "done"
    import subprocess

    probe = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", "import sys, svhp.headless; assert 'PySide6' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr


def test_headless_pipeline_dry_run(tmp_path: Path) -> None:
    events: list[dict] = []
    with patch("svhp.pipeline.detect_page", return_value=SimpleNamespace(page="menu", reason="mock")):
        with patch("svhp.pipeline.ensure_menu_page1", return_value=True):
            result = run_headless_task(
                "pipeline",
                profile="极速清体力",
                dry_run=True,
                source_override=_FakeSource(_blank_frame()),
                ocr_override=_menu_ocr(),
                data_dir=tmp_path,
                emit=events.append,
            )
    assert result["ok"] is True
    assert "极速清体力" in result["summary"]
    assert any(e["event"] == "step" and e["task_id"] == "stamina" for e in events)


def test_headless_stop_file_cancels_cleanly(tmp_path: Path) -> None:
    stop_file = tmp_path / "stop.flag"
    stop_file.write_text("stop", encoding="utf-8")
    events: list[dict] = []
    result = run_headless_task(
        "daily",
        dry_run=True,
        source_override=_FakeSource(_blank_frame()),
        ocr_override=_menu_ocr(),
        data_dir=tmp_path,
        stop_file=stop_file,
        emit=events.append,
    )
    assert result["ok"] is False
    assert result["stop_requested"] is True
    assert result["error_type"] == "StopRequested"
    assert events[-1]["event"] == "error"


def test_headless_stamina_dry_run_without_launching_game(tmp_path: Path) -> None:
    events: list[dict] = []
    with patch("svhp.pipeline.detect_page", return_value=SimpleNamespace(page="menu", reason="mock")):
        with patch("svhp.pipeline.ensure_menu_page1", return_value=True):
            result = run_headless_task(
                "stamina",
                stamina_target="资金筹集",
                params={"rounds": 3},
                dry_run=True,
                source_override=_FakeSource(_blank_frame()),
                ocr_override=_menu_ocr(),
                data_dir=tmp_path,
                emit=events.append,
            )
    assert result["ok"] is True
    assert "资金筹集" in result["summary"]
    assert "3 轮" in result["summary"]
    assert any(
        e["event"] == "step" and e["id"] == "single_stamina" and e["task_id"] == "stamina" and e["status"] == "planned"
        for e in events
    )


def test_headless_estate_dry_run_via_pipeline(tmp_path: Path) -> None:
    events: list[dict] = []
    with patch("svhp.pipeline.detect_page", return_value=SimpleNamespace(page="menu", reason="mock")):
        with patch("svhp.pipeline.ensure_menu_page1", return_value=True):
            result = run_headless_task(
                "estate",
                dry_run=True,
                source_override=_FakeSource(_blank_frame()),
                ocr_override=_menu_ocr(),
                data_dir=tmp_path,
                emit=events.append,
            )
    assert result["ok"] is True
    assert "[演练]" in result["summary"]
    assert "城市地产" in result["summary"]
    assert any(
        e["event"] == "step" and e["id"] == "single_estate" and e["task_id"] == "estate" and e["status"] == "planned"
        for e in events
    )


def test_headless_close_game_mocked() -> None:
    fake_win = SimpleNamespace(hwnd=12345, pid=6789)
    with patch("svhp.headless.find_game_windows", return_value=[fake_win]):
        with patch("svhp.headless.close_window_gracefully", return_value=True) as mock_close:
            res = close_game(wait_s=1.0)
    assert res["ok"] is True
    assert res["closed"] is True
    assert res["count"] == 1
    mock_close.assert_called_once_with(12345, pid=6789, wait_s=1.0)
