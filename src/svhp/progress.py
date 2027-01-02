"""日常一条龙轻量断点续跑进度存储（仅记录日期与步骤状态，不含任何隐私信息）。"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from svhp.config import DAILY_PROGRESS_PATH, WEEKLY_PROGRESS_PATH

log = logging.getLogger("svhp")

WEEKLY_TASK_SPECS: tuple[tuple[str, str], ...] = (
    ("hilbert_weekly", "希尔伯特周报酬"),
    ("battle_pass_weekly", "行令周经验"),
    ("coffee_weekly", "咖啡周清票"),
)
WEEKLY_TASK_LABELS: dict[str, str] = dict(WEEKLY_TASK_SPECS)


def logical_date_str(now: datetime | None = None, *, reset_hour: int = 0) -> str:
    """按指定跨日刷新时刻返回逻辑日期字符串（YYYY-MM-DD）。

    默认 reset_hour=0 等价于自然日，确保历史调用与单测 100% 向后兼容；
    传入 reset_hour=4 时，凌晨 00:00~03:59 归属前一日。
    """
    dt = now if now is not None else datetime.now()
    try:
        rh = max(0, min(23, int(reset_hour)))
    except (TypeError, ValueError):
        rh = 0
    if rh > 0 and dt.hour < rh:
        return (dt - timedelta(days=1)).date().isoformat()
    return dt.date().isoformat()


def _today_str(*, reset_hour: int = 0) -> str:
    if int(reset_hour or 0) <= 0:
        return date.today().isoformat()
    return logical_date_str(reset_hour=reset_hour)


@dataclass
class DailyProgress:
    date: str
    steps: dict[str, str] = field(default_factory=dict)  # step_id -> "done" | "failed"
    last_failed_step: str = ""
    updated_at: str = ""


def load_daily_progress(
    path: Path = DAILY_PROGRESS_PATH,
    *,
    today: str | None = None,
    reset_hour: int = 0,
) -> DailyProgress:
    """读取当天日常进度；跨日或文件损坏时自动返回空进度。"""
    cur_date = today or _today_str(reset_hour=reset_hour)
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
    reset_hour: int = 0,
) -> DailyProgress:
    prog = load_daily_progress(path, today=today, reset_hour=reset_hour)
    if status in ("done", "failed"):
        prog.steps[str(step_id)] = status
        if status == "failed":
            prog.last_failed_step = str(step_id)
        elif prog.last_failed_step == str(step_id):
            prog.last_failed_step = ""
        prog.updated_at = datetime.now().isoformat(timespec="seconds")
        save_daily_progress(prog, path)
    return prog


def reset_daily_progress(
    path: Path = DAILY_PROGRESS_PATH,
    *,
    today: str | None = None,
    reset_hour: int = 0,
) -> None:
    save_daily_progress(DailyProgress(date=today or _today_str(reset_hour=reset_hour)), path)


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


# ---------- 轻量周常进度存储（周一 reset_hour 准时跨周复位） ----------
def logical_week_key(now: datetime | None = None, *, reset_hour: int = 4) -> str:
    """按逻辑跨日刷新时刻计算 ISO 周键（如 ``2027-W01``；周一 reset_hour 准时跨周复位）。"""
    day_iso = logical_date_str(now, reset_hour=reset_hour)
    iso = date.fromisoformat(day_iso).isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


@dataclass
class WeeklyProgress:
    """本周周常任务完成进度（不含任何隐私信息）。"""

    week_key: str
    done: dict[str, str] = field(default_factory=dict)  # weekly_key -> ISO timestamp
    updated_at: str = ""

    def is_done(self, weekly_key: str) -> bool:
        return str(weekly_key or "").strip() in self.done


def load_weekly_progress(
    path: Path = WEEKLY_PROGRESS_PATH,
    *,
    week_key: str | None = None,
    now: datetime | None = None,
    reset_hour: int = 4,
) -> WeeklyProgress:
    """读取本周周常进度；跨周、缺失或文件损坏时自动返回新一周空进度。"""
    cur_week = str(week_key or "").strip() or logical_week_key(now, reset_hour=reset_hour)
    try:
        if not path.exists():
            return WeeklyProgress(week_key=cur_week)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or str(raw.get("week_key") or "") != cur_week:
            return WeeklyProgress(week_key=cur_week)
        done_raw = raw.get("done")
        done_map: dict[str, str] = {}
        if isinstance(done_raw, dict):
            for k, v in done_raw.items():
                ks = str(k).strip()
                if ks and v:
                    done_map[ks] = str(v)
        return WeeklyProgress(
            week_key=cur_week,
            done=done_map,
            updated_at=str(raw.get("updated_at") or ""),
        )
    except Exception:
        return WeeklyProgress(week_key=cur_week)


def save_weekly_progress(progress: WeeklyProgress, path: Path = WEEKLY_PROGRESS_PATH) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "week_key": progress.week_key,
            "done": dict(progress.done),
            "updated_at": progress.updated_at or datetime.now().isoformat(timespec="seconds"),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        log.warning("保存本周周常进度失败（已忽略）：%s", exc)


def mark_weekly_task_done(
    weekly_key: str,
    *,
    done: bool = True,
    path: Path = WEEKLY_PROGRESS_PATH,
    week_key: str | None = None,
    now: datetime | None = None,
    reset_hour: int = 4,
) -> WeeklyProgress:
    """标记或取消某项周常任务在本周的完成状态。"""
    key = str(weekly_key or "").strip()
    prog = load_weekly_progress(path, week_key=week_key, now=now, reset_hour=reset_hour)
    if not key:
        return prog
    if done:
        prog.done[key] = (now or datetime.now()).isoformat(timespec="seconds")
    else:
        prog.done.pop(key, None)
    prog.updated_at = (now or datetime.now()).isoformat(timespec="seconds")
    save_weekly_progress(prog, path)
    return prog


def reset_weekly_progress(
    path: Path = WEEKLY_PROGRESS_PATH,
    *,
    week_key: str | None = None,
    now: datetime | None = None,
    reset_hour: int = 4,
) -> WeeklyProgress:
    """清空本周周常进度。"""
    cur_week = str(week_key or "").strip() or logical_week_key(now, reset_hour=reset_hour)
    prog = WeeklyProgress(week_key=cur_week, done={}, updated_at=(now or datetime.now()).isoformat(timespec="seconds"))
    save_weekly_progress(prog, path)
    return prog
