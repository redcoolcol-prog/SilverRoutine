"""本地资源账本：以 JSONL 追加脱敏日常执行记录（不含 UID / 昵称 / 截图）。"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from svhp.config import DAILY_LEDGER_PATH

log = logging.getLogger("svhp")

_STAMINA_SPENT_RE = re.compile(r"(?:消耗精力约?|耗精力)\s*(\d{1,4})")
_STAMINA_REMAIN_RE = re.compile(r"(?:剩余约?|当前精力)\s*(\d{1,3})")
_ROUNDS_RE = re.compile(r"共\s*(\d{1,3})\s*轮")
_ACTIVITY_RE = re.compile(r"活跃度[^\d]{0,4}(\d{1,4})")
_ESTATE_GAIN_RE = re.compile(r"(?:领取|收益)[^\d]{0,6}(\d{1,8})")
_MAX_SUMMARY_LEN = 120

# 《白银之城》精力自然恢复参数：上限 240，每 6 分钟（360 秒）恢复 1 点（24 小时回满）
STAMINA_CAP_DEFAULT = 240
STAMINA_RECOVERY_SECONDS = 360


@dataclass(frozen=True)
class LedgerEntry:
    """单条脱敏执行记录。"""

    date: str
    timestamp: str
    task_id: str
    duration_s: float = 0.0
    stamina_spent: int = 0
    summary: str = ""
    metrics: dict[str, int | float | str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "date": str(self.date),
            "timestamp": str(self.timestamp),
            "task_id": str(self.task_id),
            "duration_s": round(max(0.0, float(self.duration_s)), 1),
            "stamina_spent": max(0, int(self.stamina_spent)),
            "summary": _sanitize_summary(self.summary),
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class LedgerSummary:
    """今日 / 近 7 天轻量聚合统计（无重图表依赖）。"""

    today_date: str
    today_duration_s: float = 0.0
    today_stamina: int = 0
    today_runs: int = 0
    today_tasks: int = 0
    week_duration_s: float = 0.0
    week_stamina: int = 0
    week_days_active: int = 0
    streak_days: int = 0


@dataclass(frozen=True)
class DailyChartPoint:
    """行动卷宗近 7 天轻量柱状图的单日数据点。"""

    date: str
    label: str
    stamina: int = 0
    duration_s: float = 0.0
    runs: int = 0
    is_today: bool = False


@dataclass(frozen=True)
class StaminaRecoveryStatus:
    """基于最近一次清体力记录推算的当前精力与回满倒计时。"""

    has_record: bool
    recorded_at: datetime | None = None
    recorded_remaining: int = 0
    cap: int = STAMINA_CAP_DEFAULT
    estimated_now: int = 0
    seconds_to_full: int = 0
    full_at: datetime | None = None
    is_full: bool = False


def _sanitize_summary(text: str) -> str:
    """压缩空白并截断摘要，避免意外写入过长文本。"""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) > _MAX_SUMMARY_LEN:
        cleaned = cleaned[: _MAX_SUMMARY_LEN - 1] + "…"
    return cleaned


def parse_summary_metrics(task_id: str, summary: str) -> tuple[int, dict[str, int | float | str]]:
    """从任务完成摘要提取消耗精力与脱敏数值指标。"""
    text = str(summary or "")
    stamina = 0
    metrics: dict[str, int | float | str] = {}

    m_st = _STAMINA_SPENT_RE.search(text)
    if m_st:
        stamina = max(0, int(m_st.group(1)))
        metrics["stamina_spent"] = stamina

    if task_id == "stamina":
        m_rem = _STAMINA_REMAIN_RE.search(text)
        if m_rem:
            metrics["stamina_remaining"] = max(0, min(STAMINA_CAP_DEFAULT, int(m_rem.group(1))))

    m_rounds = _ROUNDS_RE.search(text)
    if m_rounds:
        metrics["rounds"] = int(m_rounds.group(1))

    if task_id == "todo":
        m_act = _ACTIVITY_RE.search(text)
        if m_act:
            metrics["activity"] = int(m_act.group(1))
    elif task_id == "estate":
        m_gain = _ESTATE_GAIN_RE.search(text)
        if m_gain:
            metrics["estate_gain"] = int(m_gain.group(1))

    return stamina, metrics


def make_ledger_entry(
    task_id: str,
    summary: str,
    *,
    duration_s: float = 0.0,
    stamina_spent: int | None = None,
    metrics: dict[str, int | float | str] | None = None,
    today: str | None = None,
    timestamp: str | None = None,
) -> LedgerEntry:
    """构造单条脱敏账本记录；未显式传入精力消耗时自动从摘要提取。"""
    parsed_st, parsed_metrics = parse_summary_metrics(task_id, summary)
    merged_metrics = dict(parsed_metrics)
    if metrics:
        merged_metrics.update(metrics)
    final_st = parsed_st if stamina_spent is None else max(0, int(stamina_spent))
    now = datetime.now()
    return LedgerEntry(
        date=today or now.date().isoformat(),
        timestamp=timestamp or now.isoformat(timespec="seconds"),
        task_id=str(task_id),
        duration_s=round(max(0.0, float(duration_s)), 1),
        stamina_spent=final_st,
        summary=_sanitize_summary(summary),
        metrics=merged_metrics,
    )


def append_ledger_entry(entry: LedgerEntry, path: Path = DAILY_LEDGER_PATH) -> None:
    """向 JSONL 账本文件追加一行脱敏记录（异常仅告警，不打断主流程）。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry.to_dict(), ensure_ascii=False)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception as exc:
        log.warning("写入本地资源账本失败（已忽略）：%s", exc)


def record_ledger_entry(
    task_id: str,
    summary: str,
    *,
    duration_s: float = 0.0,
    stamina_spent: int | None = None,
    metrics: dict[str, int | float | str] | None = None,
    path: Path = DAILY_LEDGER_PATH,
    today: str | None = None,
) -> LedgerEntry:
    entry = make_ledger_entry(
        task_id,
        summary,
        duration_s=duration_s,
        stamina_spent=stamina_spent,
        metrics=metrics,
        today=today,
    )
    append_ledger_entry(entry, path)
    return entry


def load_ledger_entries(
    path: Path = DAILY_LEDGER_PATH,
    *,
    days: int | None = None,
    today: str | None = None,
) -> list[LedgerEntry]:
    """读取账本记录；损坏行自动跳过，支持按近 N 天过滤。"""
    if not path.exists():
        return []
    cutoff: str | None = None
    if days is not None and days > 0:
        cur = date.fromisoformat(today) if today else date.today()
        cutoff = (cur - timedelta(days=days - 1)).isoformat()

    entries: list[LedgerEntry] = []
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []

    for raw in raw_lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                continue
            d = str(obj.get("date") or "").strip()
            if not d:
                continue
            date.fromisoformat(d)  # 校验日期格式
            if cutoff is not None and d < cutoff:
                continue
            metrics_raw = obj.get("metrics")
            metrics = dict(metrics_raw) if isinstance(metrics_raw, dict) else {}
            entries.append(
                LedgerEntry(
                    date=d,
                    timestamp=str(obj.get("timestamp") or ""),
                    task_id=str(obj.get("task_id") or ""),
                    duration_s=max(0.0, float(obj.get("duration_s", 0.0) or 0.0)),
                    stamina_spent=max(0, int(obj.get("stamina_spent", 0) or 0)),
                    summary=str(obj.get("summary") or ""),
                    metrics=metrics,
                )
            )
        except Exception:
            continue
    return entries


def summarize_ledger(entries: Sequence[LedgerEntry], *, today: str | None = None) -> LedgerSummary:
    """计算今日、近 7 天汇总与连续完成天数（按自然日回溯）。"""
    cur_date = date.fromisoformat(today) if today else date.today()
    cur_str = cur_date.isoformat()
    week_start = (cur_date - timedelta(days=6)).isoformat()

    today_dur = 0.0
    today_st = 0
    today_runs = 0
    today_tasks: set[str] = set()

    week_dur = 0.0
    week_st = 0
    week_days: set[str] = set()
    active_days: set[date] = set()

    for e in entries:
        try:
            d = date.fromisoformat(e.date)
        except ValueError:
            continue
        active_days.add(d)

        is_daily_rollup = e.task_id == "daily"
        if e.date == cur_str:
            if is_daily_rollup:
                today_runs += 1
            else:
                today_dur += e.duration_s
                today_st += e.stamina_spent
                if e.task_id:
                    today_tasks.add(e.task_id)

        if week_start <= e.date <= cur_str:
            week_days.add(e.date)
            if not is_daily_rollup:
                week_dur += e.duration_s
                week_st += e.stamina_spent

    # 若当天只有 daily 汇总行而没有子任务行，回退取 daily 汇总
    if today_dur == 0.0 and today_st == 0 and today_runs > 0:
        for e in entries:
            if e.date == cur_str and e.task_id == "daily":
                today_dur += e.duration_s
                today_st += e.stamina_spent
    if week_dur == 0.0 and week_st == 0:
        for e in entries:
            if week_start <= e.date <= cur_str and e.task_id == "daily":
                week_dur += e.duration_s
                week_st += e.stamina_spent

    # 连续完成天数：若今日尚无记录，允许从昨日起连续统计
    streak = 0
    cursor = cur_date
    if cursor not in active_days and (cur_date - timedelta(days=1)) in active_days:
        cursor = cur_date - timedelta(days=1)
    while cursor in active_days:
        streak += 1
        cursor -= timedelta(days=1)

    return LedgerSummary(
        today_date=cur_str,
        today_duration_s=round(today_dur, 1),
        today_stamina=today_st,
        today_runs=today_runs,
        today_tasks=len(today_tasks),
        week_duration_s=round(week_dur, 1),
        week_stamina=week_st,
        week_days_active=len(week_days),
        streak_days=streak,
    )


def build_7day_series(
    entries: Sequence[LedgerEntry],
    *,
    today: str | None = None,
    days: int = 7,
) -> list[DailyChartPoint]:
    """构建近 N 天（默认 7 天）按日期升序的每日精力消耗、耗时与运行次数序列，供轻量 QPainter 柱状图直接绘制。"""
    n_days = max(1, min(30, int(days)))
    cur_date = date.fromisoformat(today) if today else date.today()
    cur_str = cur_date.isoformat()
    day_list = [cur_date - timedelta(days=offset) for offset in range(n_days - 1, -1, -1)]
    day_keys = {d.isoformat() for d in day_list}

    sub_stamina: dict[str, int] = {}
    sub_dur: dict[str, float] = {}
    sub_cnt: dict[str, int] = {}
    daily_stamina: dict[str, int] = {}
    daily_dur: dict[str, float] = {}
    daily_runs: dict[str, int] = {}

    for e in entries:
        if e.date not in day_keys:
            continue
        if e.task_id == "daily":
            daily_runs[e.date] = daily_runs.get(e.date, 0) + 1
            daily_stamina[e.date] = daily_stamina.get(e.date, 0) + max(0, int(e.stamina_spent))
            daily_dur[e.date] = daily_dur.get(e.date, 0.0) + max(0.0, float(e.duration_s))
        else:
            sub_cnt[e.date] = sub_cnt.get(e.date, 0) + 1
            sub_stamina[e.date] = sub_stamina.get(e.date, 0) + max(0, int(e.stamina_spent))
            sub_dur[e.date] = sub_dur.get(e.date, 0.0) + max(0.0, float(e.duration_s))

    series: list[DailyChartPoint] = []
    for d in day_list:
        iso = d.isoformat()
        st = sub_stamina.get(iso, 0)
        dur = sub_dur.get(iso, 0.0)
        if st == 0 and dur == 0.0 and daily_runs.get(iso, 0) > 0:
            st = daily_stamina.get(iso, 0)
            dur = daily_dur.get(iso, 0.0)
        runs = daily_runs.get(iso, 0) or (1 if sub_cnt.get(iso, 0) > 0 else 0)
        series.append(
            DailyChartPoint(
                date=iso,
                label=f"{d.month}/{d.day}",
                stamina=st,
                duration_s=round(dur, 1),
                runs=runs,
                is_today=(iso == cur_str),
            )
        )
    return series


def format_duration_short(seconds: float) -> str:
    """将秒数格式化为紧凑中文时长（如 45s / 3分12秒 / 1时5分）。"""
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}秒"
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}分{secs:02d}秒" if secs else f"{mins}分"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}时{rem_m:02d}分" if rem_m else f"{hours}时"


def _extract_remaining_stamina(entry: LedgerEntry, cap: int) -> int | None:
    raw = entry.metrics.get("stamina_remaining")
    if raw is not None:
        try:
            return max(0, min(cap, int(raw)))
        except (TypeError, ValueError):
            pass
    m = _STAMINA_REMAIN_RE.search(entry.summary or "")
    if m:
        return max(0, min(cap, int(m.group(1))))
    return None


def estimate_stamina_recovery(
    entries: Sequence[LedgerEntry],
    *,
    now: datetime | None = None,
    cap: int = STAMINA_CAP_DEFAULT,
    recovery_s: int = STAMINA_RECOVERY_SECONDS,
) -> StaminaRecoveryStatus:
    """根据最近一次清体力记录，推算当前预估精力与回满倒计时（每 6 分钟 +1，上限 240）。"""
    cur = now or datetime.now()
    cap_val = max(1, int(cap))
    step_s = max(1, int(recovery_s))

    best: tuple[datetime, int] | None = None
    for entry in entries:
        if entry.task_id != "stamina" or not entry.timestamp:
            continue
        rem = _extract_remaining_stamina(entry, cap_val)
        if rem is None:
            continue
        try:
            ts = datetime.fromisoformat(entry.timestamp)
        except ValueError:
            continue
        if best is None or ts >= best[0]:
            best = (ts, rem)

    if best is None:
        return StaminaRecoveryStatus(has_record=False, cap=cap_val)

    recorded_at, recorded_rem = best
    missing = max(0, cap_val - recorded_rem)
    full_at = recorded_at + timedelta(seconds=missing * step_s)
    elapsed_s = max(0.0, (cur - recorded_at).total_seconds())
    gained = int(elapsed_s // step_s)
    estimated_now = min(cap_val, recorded_rem + gained)
    seconds_to_full = max(0, int(round((full_at - cur).total_seconds())))
    is_full = seconds_to_full <= 0 or estimated_now >= cap_val
    return StaminaRecoveryStatus(
        has_record=True,
        recorded_at=recorded_at,
        recorded_remaining=recorded_rem,
        cap=cap_val,
        estimated_now=cap_val if is_full else estimated_now,
        seconds_to_full=0 if is_full else seconds_to_full,
        full_at=full_at,
        is_full=is_full,
    )


def format_countdown_hm(seconds: int) -> str:
    """将剩余秒数格式化为可读倒计时（如 16小时48分 / 42分钟 / 已回满）。"""
    if seconds <= 0:
        return "已回满"
    total_min = max(1, (int(seconds) + 59) // 60)
    hours, mins = divmod(total_min, 60)
    if hours <= 0:
        return f"{mins} 分钟"
    if mins == 0:
        return f"{hours} 小时"
    return f"{hours}小时{mins:02d}分"


def format_full_clock(full_at: datetime, *, now: datetime | None = None) -> str:
    """将预计回满时刻格式化为「今日 HH:MM / 明日 HH:MM / M月D日 HH:MM」。"""
    cur = now or datetime.now()
    day_diff = (full_at.date() - cur.date()).days
    if day_diff == 0:
        return f"今日 {full_at:%H:%M}"
    if day_diff == 1:
        return f"明日 {full_at:%H:%M}"
    return f"{full_at.month}月{full_at.day}日 {full_at:%H:%M}"
