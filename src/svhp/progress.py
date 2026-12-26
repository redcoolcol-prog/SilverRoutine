"""日常一条龙轻量断点续跑进度存储（仅记录日期与步骤状态，不含任何隐私信息）。"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from svhp.config import DAILY_PROGRESS_PATH

log = logging.getLogger("svhp")


def _today_str() -> str:
    return date.today().isoformat()


@dataclass
class DailyProgress:
    date: str
    steps: dict[str, str] = field(default_factory=dict)  # step_id -> "done" | "failed"
    last_failed_step: str = ""
    updated_at: str = ""


def load_daily_progress(path: Path = DAILY_PROGRESS_PATH, *, today: str | None = None) -> DailyProgress:
    """读取当天日常进度；跨日或文件损坏时自动返回空进度。"""
    cur_date = today or _today_str()
    try:
        if not path.exists():
            return DailyProgress(date=cur_date)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or str(raw.get("date") or "") != cur_date:
            return DailyProgress(date=cur_date)
        steps_raw = raw.get("steps")
        steps: dict[str, str] = {}
        if isinstance(steps_raw, dict):
            for k, v in steps_raw.items():
                if v in ("done", "failed"):
                    steps[str(k)] = str(v)
        return DailyProgress(
            date=cur_date,
            steps=steps,
            last_failed_step=str(raw.get("last_failed_step") or ""),
            updated_at=str(raw.get("updated_at") or ""),
        )
    except Exception:
        return DailyProgress(date=cur_date)


def save_daily_progress(progress: DailyProgress, path: Path = DAILY_PROGRESS_PATH) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "date": progress.date,
            "steps": dict(progress.steps),
            "last_failed_step": str(progress.last_failed_step or ""),
            "updated_at": progress.updated_at or datetime.now().isoformat(timespec="seconds"),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        log.warning("保存日常断点进度失败（已忽略）：%s", exc)


def record_step_progress(
    step_id: str,
    status: str,
    path: Path = DAILY_PROGRESS_PATH,
    *,
    today: str | None = None,
) -> DailyProgress:
    prog = load_daily_progress(path, today=today)
    if status in ("done", "failed"):
        prog.steps[str(step_id)] = status
        if status == "failed":
            prog.last_failed_step = str(step_id)
        elif prog.last_failed_step == str(step_id):
            prog.last_failed_step = ""
        prog.updated_at = datetime.now().isoformat(timespec="seconds")
        save_daily_progress(prog, path)
    return prog


def reset_daily_progress(path: Path = DAILY_PROGRESS_PATH, *, today: str | None = None) -> None:
    save_daily_progress(DailyProgress(date=today or _today_str()), path)


def filter_remaining_steps(step_ids: Sequence[str], progress: DailyProgress) -> list[str]:
    """过滤掉当天已完成的步骤，用于断点续跑。"""
    return [sid for sid in step_ids if progress.steps.get(sid) != "done"]


def last_interrupted_step(progress: DailyProgress) -> str | None:
    """若当天有失败记录，返回最后失败步 id。"""
    if progress.last_failed_step:
        return progress.last_failed_step
    for sid, st in reversed(list(progress.steps.items())):
        if st == "failed":
            return sid
    return None
