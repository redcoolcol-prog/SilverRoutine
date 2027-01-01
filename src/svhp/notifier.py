"""远程战报推送模块（纯标准库、零自建服务器、默认关闭、支持多渠道并发推送）。

设计原则：
- 仅使用 Python 标准库（urllib.request / hmac / hashlib / base64 / json），零新增第三方依赖；
- 未启用或未勾选渠道时绝不发出任何网络请求；
- 支持 6 类国内高可用直连渠道（Server酱 Turbo/3、PushPlus、Bark、飞书、钉钉、企业微信）
  + 通用自定义 Webhook，不含 Telegram；
- 所有渠道配置独立保存在 data/notifier.json（默认被 backup.py 排除以防密钥外泄）；
- 所有日志与返回错误严格脱敏，绝不泄漏完整 Token / Key / Webhook Query；
- 支持离线单测注入自定义 transport，单次短超时 + 最多 1 次重试，总等待硬上限 <= 8s。
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import hmac
import json
import logging
import queue
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from svhp import __version__
from svhp.config import NOTIFIER_CONFIG_PATH

log = logging.getLogger("svhp")

DEFAULT_BARK_SERVER_URL = "https://api.day.app"
DEFAULT_PER_REQUEST_TIMEOUT_S = 3.5
DEFAULT_MAX_RETRIES = 1
DEFAULT_TOTAL_DEADLINE_S = 8.0
DEFAULT_RETRY_DELAY_S = 0.4
DEFAULT_STAMINA_COOLDOWN_S = 3600.0

_TIME_HM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_SERVERCHAN3_RE = re.compile(r"^sctp(\d+)t", re.IGNORECASE)
_QUERY_SECRET_RE = re.compile(
    r"((?:access_token|token|key|secret|sign|sendkey|device_key|webhook|auth)=)([^&\s'\"<>]+)",
    re.IGNORECASE,
)
_URL_TOKEN_PATH_RE = re.compile(r"(/(?:send|hook|hooks|push)/)([^/?&\s'\"<>]{6,})", re.IGNORECASE)
_SERVERCHAN_KEY_RE = re.compile(r"\b(?:SCTP|SCT)[A-Za-z0-9_-]{8,}\b", re.IGNORECASE)

# 支持的渠道清单（顺序即界面展示顺序；明确不包含 Telegram）
CHANNEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("serverchan", "微信 · Server酱", "通过 Server酱把运行结果发到微信，Turbo 版与 Server酱³ 均支持"),
    ("pushplus", "微信 · PushPlus", "通过 PushPlus 把运行结果发到微信，支持个人或群组接收"),
    ("bark", "iPhone · Bark", "直接推送到 iPhone 系统通知栏，异常中断会自动设为重要提醒"),
    ("feishu", "飞书群机器人", "将运行结果发送到飞书群聊，支持群机器人签名校验"),
    ("dingtalk", "钉钉群机器人", "将运行结果发送到钉钉群聊，支持群机器人加签校验"),
    ("wecom", "企业微信群机器人", "将运行结果直接发送到企业微信群聊"),
    ("webhook", "自定义网址（进阶）", "面向进阶用户：向指定接口地址发送标准 JSON 格式的运行结果"),
)
CHANNEL_IDS: tuple[str, ...] = tuple(cid for cid, _, _ in CHANNEL_SPECS)
CHANNEL_NAMES: dict[str, str] = {cid: name for cid, name, _ in CHANNEL_SPECS}
CHANNEL_DESCS: dict[str, str] = {cid: desc for cid, _, desc in CHANNEL_SPECS}

# (url, headers, payload_dict, timeout_s) -> (http_status, response_text)
TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]


def _default_channel_dict(channel_id: str) -> dict[str, Any]:
    if channel_id == "serverchan":
        return {"enabled": False, "sendkey": ""}
    if channel_id == "pushplus":
        return {"enabled": False, "token": "", "topic": ""}
    if channel_id == "bark":
        return {"enabled": False, "device_key": "", "server_url": DEFAULT_BARK_SERVER_URL}
    if channel_id == "feishu":
        return {"enabled": False, "webhook_url": "", "secret": ""}
    if channel_id == "dingtalk":
        return {"enabled": False, "webhook_url": "", "secret": ""}
    if channel_id == "wecom":
        return {"enabled": False, "webhook_url": ""}
    if channel_id == "webhook":
        return {"enabled": False, "url": "", "headers_json": ""}
    return {"enabled": False}


def default_channels_map() -> dict[str, dict[str, Any]]:
    return {cid: _default_channel_dict(cid) for cid in CHANNEL_IDS}


def normalize_hm_clock(raw: object, default: str) -> str:
    txt = str(raw or "").strip()
    parts = txt.split(":")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        hh, mm = int(parts[0]), int(parts[1])
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return f"{hh:02d}:{mm:02d}"
    m = _TIME_HM_RE.match(txt)
    if m:
        return f"{m.group(1)}:{m.group(2)}"
    return default


def mask_secret_preview(value: str) -> str:
    """生成密钥的脱敏预览串（仅保留极少首尾字符，短串全掩码）。"""
    raw = str(value or "").strip()
    if not raw:
        return ""
    if len(raw) <= 6:
        return "***"
    if len(raw) <= 12:
        return f"{raw[:2]}***{raw[-2:]}"
    return f"{raw[:4]}***{raw[-4:]}"


def redact_secret(text: str, secrets: Sequence[str] = ()) -> str:
    """对日志、错误提示与 URL 进行敏感信息脱敏，严禁泄漏完整密钥或查询参数 Token。"""
    out = str(text or "")
    if not out:
        return ""
    for sec in secrets:
        s = str(sec or "").strip()
        if len(s) >= 4 and s in out:
            out = out.replace(s, "***")
        if len(s) >= 4:
            encoded = urllib.parse.quote_plus(s)
            if encoded != s and encoded in out:
                out = out.replace(encoded, "***")
    out = _QUERY_SECRET_RE.sub(r"\1***", out)
    out = _URL_TOKEN_PATH_RE.sub(r"\1***", out)
    out = _SERVERCHAN_KEY_RE.sub("SCT***", out)
    return out


def _collect_config_secrets(cfg: NotifierConfig) -> tuple[str, ...]:
    seen: set[str] = set()
    secrets: list[str] = []

    def _add(val: str) -> None:
        s = val.strip()
        if len(s) >= 4 and s not in seen:
            seen.add(s)
            secrets.append(s)

    for cid, cdata in cfg.channels.items():
        if not isinstance(cdata, Mapping):
            continue
        for k in ("sendkey", "token", "device_key", "secret", "webhook_url", "url"):
            val = str(cdata.get(k) or "").strip()
            if val:
                _add(val)
                parsed = urllib.parse.urlsplit(val)
                if parsed.query:
                    _add(parsed.query)
        if cid == "webhook":
            raw_hdr = str(cdata.get("headers_json") or "").strip()
            if raw_hdr:
                try:
                    parsed_hdr = json.loads(raw_hdr)
                    if isinstance(parsed_hdr, dict):
                        for hv in parsed_hdr.values():
                            _add(str(hv or ""))
                except Exception:
                    pass
    return tuple(secrets)


def _enabled_channel_ids_raw(channels: Mapping[str, Any]) -> list[str]:
    return [cid for cid in CHANNEL_IDS if isinstance(channels.get(cid), Mapping) and bool(channels[cid].get("enabled"))]


@dataclass(frozen=True)
class NotifyMessage:
    """待推送的标准化战报消息（预留 image_path 供后续版本扩展截图推送）。"""

    title: str
    body: str
    event: str = "run_success"  # run_success | run_failure | stamina_warn | test
    ok: bool = True
    level: str = "info"         # info | warning | error
    error_code: str = ""
    elapsed_s: float = 0.0
    is_test: bool = False
    is_trial: bool = False
    image_path: Path | None = None


@dataclass(frozen=True)
class ChannelSendResult:
    """单个推送渠道的执行结果（已脱敏）。"""

    channel_id: str
    channel_name: str
    ok: bool
    detail: str = ""
    status_code: int = 0
    attempts: int = 1
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class NotifyReport:
    """一次战报推送的汇总结果。"""

    sent_count: int = 0
    ok_count: int = 0
    failed_count: int = 0
    skipped_reason: str = ""
    results: tuple[ChannelSendResult, ...] = ()

    @property
    def all_ok(self) -> bool:
        return self.sent_count > 0 and self.failed_count == 0


@dataclass
class NotifierConfig:
    """远程战报推送持久化配置（默认关闭，各渠道独立保存）。"""

    enabled: bool = False
    on_success: bool = True
    on_failure: bool = True
    on_stamina_warn: bool = True
    on_progress: bool = False
    ignore_user_stop: bool = True
    quiet_hours_enabled: bool = False
    quiet_start: str = "23:00"
    quiet_end: str = "07:00"
    quiet_allow_failure: bool = True
    channels: dict[str, dict[str, Any]] = field(default_factory=default_channels_map)

    def normalized(self) -> NotifierConfig:
        norm_channels: dict[str, dict[str, Any]] = {}
        raw_channels = self.channels if isinstance(self.channels, Mapping) else {}
        for cid in CHANNEL_IDS:
            base = _default_channel_dict(cid)
            raw = raw_channels.get(cid)
            if isinstance(raw, Mapping):
                base["enabled"] = bool(raw.get("enabled", False))
                for key in list(base.keys()):
                    if key == "enabled":
                        continue
                    val = str(raw.get(key) or "").strip()
                    if cid == "bark" and key == "server_url":
                        val = (val or DEFAULT_BARK_SERVER_URL).rstrip("/")
                    base[key] = val
            norm_channels[cid] = base
        return NotifierConfig(
            enabled=bool(self.enabled),
            on_success=bool(self.on_success),
            on_failure=bool(self.on_failure),
            on_stamina_warn=bool(self.on_stamina_warn),
            on_progress=bool(self.on_progress),
            ignore_user_stop=bool(self.ignore_user_stop),
            quiet_hours_enabled=bool(self.quiet_hours_enabled),
            quiet_start=normalize_hm_clock(self.quiet_start, "23:00"),
            quiet_end=normalize_hm_clock(self.quiet_end, "07:00"),
            quiet_allow_failure=bool(self.quiet_allow_failure),
            channels=norm_channels,
        )

    def enabled_channel_ids(self) -> list[str]:
        return _enabled_channel_ids_raw(self.channels) if isinstance(self.channels, Mapping) else []

    def enabled_channel_names(self) -> list[str]:
        return [CHANNEL_NAMES[cid] for cid in self.enabled_channel_ids()]

    def summary_text(self) -> str:
        norm = self.normalized()
        names = [CHANNEL_NAMES[cid] for cid in _enabled_channel_ids_raw(norm.channels)]
        if not norm.enabled:
            if names:
                return f"未开启（已填写：{'、'.join(names)}）"
            return "未开启 · 开启后，任务完成、异常中断或精力快回满时自动发消息到手机"
        if not names:
            return "已开启提醒，但还没有勾选接收方式"
        quiet_seg = f" · 夜间静音 {norm.quiet_start}~{norm.quiet_end}" if norm.quiet_hours_enabled else ""
        return f"已开启：{'、'.join(names)}{quiet_seg}"

    def to_dict(self) -> dict[str, Any]:
        norm = self.normalized()
        return {
            "schema_version": 1,
            "enabled": norm.enabled,
            "on_success": norm.on_success,
            "on_failure": norm.on_failure,
            "on_stamina_warn": norm.on_stamina_warn,
            "on_progress": norm.on_progress,
            "ignore_user_stop": norm.ignore_user_stop,
            "quiet_hours_enabled": norm.quiet_hours_enabled,
            "quiet_start": norm.quiet_start,
            "quiet_end": norm.quiet_end,
            "quiet_allow_failure": norm.quiet_allow_failure,
            "channels": norm.channels,
        }


def load_notifier_config(path: Path = NOTIFIER_CONFIG_PATH) -> NotifierConfig:
    """读取 data/notifier.json；缺失或损坏时安全回退默认关闭配置。"""
    p = Path(path)
    if not p.is_file():
        return NotifierConfig().normalized()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return NotifierConfig().normalized()
        cfg = NotifierConfig(
            enabled=bool(raw.get("enabled", False)),
            on_success=bool(raw.get("on_success", True)),
            on_failure=bool(raw.get("on_failure", True)),
            on_stamina_warn=bool(raw.get("on_stamina_warn", True)),
            on_progress=bool(raw.get("on_progress", False)),
            ignore_user_stop=bool(raw.get("ignore_user_stop", True)),
            quiet_hours_enabled=bool(raw.get("quiet_hours_enabled", False)),
            quiet_start=str(raw.get("quiet_start") or "23:00"),
            quiet_end=str(raw.get("quiet_end") or "07:00"),
            quiet_allow_failure=bool(raw.get("quiet_allow_failure", True)),
            channels=raw.get("channels") if isinstance(raw.get("channels"), dict) else default_channels_map(),
        )
        return cfg.normalized()
    except Exception as exc:  # noqa: BLE001
        log.warning("读取远程推送配置失败（已回退默认关闭）：%s", exc)
        return NotifierConfig().normalized()


def save_notifier_config(cfg: NotifierConfig, path: Path = NOTIFIER_CONFIG_PATH) -> None:
    """将远程推送配置持久化至 data/notifier.json。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg.normalized().to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


# ---------- 战报模板构建 ----------
def _format_duration_compact(seconds: float) -> str:
    sec = max(0, int(round(float(seconds))))
    mins, rem = divmod(sec, 60)
    if mins <= 0:
        return f"{rem}秒"
    if rem == 0:
        return f"{mins}分"
    return f"{mins}分{rem:02d}秒"


_STEP_PREFIX_LABELS: dict[str, str] = {
    "stamina": "历练清体力",
    "estate": "城市地产",
    "battle_pass": "侦探行令",
    "todo": "待办事项",
    "coffee": "咖啡工坊",
    "hilbert": "希尔伯特旅馆",
    "redvine": "红藤秘弈",
}
_CLICK_COORD_RE = re.compile(r"\s*->\s*(?:点击\s*)?\(\s*\d+\s*,\s*\d+\s*\)")
_RUN_TAG_RE = re.compile(r"\[(?:实机|演练)\]\s*")
_LOCAL_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'<>]{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SEMI_SPLIT_RE = re.compile(r"\s*;\s*")
_STEP_PREFIX_RE = re.compile(r"^([a-z_]+):\s*(.+)$")
_STEP_PREFIX_HEAD_RE = re.compile(r"^[a-z_]+:")


def _sanitize_summary_text(text: str, *, limit: int = 420) -> str:
    clean = redact_secret(str(text or "").strip())
    # 屏蔽可能包含本地盘符路径的片段（如 C:\Users\...）
    clean = _LOCAL_WIN_PATH_RE.sub("<本地路径>", clean)
    clean = _RUN_TAG_RE.sub("", clean)
    clean = _CLICK_COORD_RE.sub("", clean)
    # 清理多余空白
    clean = _MULTI_SPACE_RE.sub(" ", clean).strip()
    if len(clean) > limit:
        return clean[: limit - 1] + "…"
    return clean


def _format_report_summary_lines(summary: str) -> list[str]:
    """将内部任务汇总串整理为手机端易读的中文分项清单（去坐标、去内部标签）。"""
    raw = str(summary or "").strip()
    if not raw:
        return []
    # 识别「日常一条龙完成 | stamina: ... ; estate: ...」或「方案「xxx」完成（共 N 项）：stamina: ... | ...」
    body_part = raw
    for sep_token in ("日常一条龙完成 |", "完成（共"):
        if sep_token in raw:
            if sep_token == "日常一条龙完成 |":
                body_part = raw.split(sep_token, 1)[1].strip()
            else:
                idx_colon = raw.find("：", raw.find(sep_token))
                if idx_colon >= 0:
                    body_part = raw[idx_colon + 1 :].strip()
            break

    # 按 " ; " 或 " | " 拆分并检测是否带有已知英文任务前缀
    segments = [seg.strip() for seg in _SEMI_SPLIT_RE.split(body_part) if seg.strip()]
    if len(segments) == 1 and " | " in body_part:
        cand = [seg.strip() for seg in body_part.split(" | ") if seg.strip()]
        if any(_STEP_PREFIX_HEAD_RE.match(s) for s in cand):
            segments = cand

    parsed_items: list[str] = []
    for seg in segments:
        m = _STEP_PREFIX_RE.match(seg)
        if m and m.group(1) in _STEP_PREFIX_LABELS:
            cn_name = _STEP_PREFIX_LABELS[m.group(1)]
            detail = _sanitize_summary_text(m.group(2), limit=120)
            if detail:
                parsed_items.append(f"· {cn_name}：{detail}")
    if parsed_items:
        return parsed_items

    one = _sanitize_summary_text(raw, limit=360)
    return [f"执行摘要：{one}"] if one else []


def build_run_report_message(
    *,
    ok: bool,
    task_label: str = "日常",
    summary: str = "",
    elapsed_s: float = 0.0,
    error_code: str = "",
    advice: str = "",
    stamina_hint: str = "",
    is_trial: bool = False,
    image_path: Path | None = None,
) -> NotifyMessage:
    """构建手机通知栏优先的运行战报（标题一眼看结果，正文含脱敏摘要）。"""
    prefix = "[试跑] " if is_trial else ""
    dur_txt = _format_duration_compact(elapsed_s)
    clean_label = str(task_label or "日常").strip()
    clean_code = str(error_code or "").strip()

    if ok:
        title = f"{prefix}【SilverRoutine】✅ {clean_label}完成（耗时 {dur_txt}）"
        event = "run_success"
        level = "info"
    else:
        code_seg = f" [{clean_code}]" if clean_code else ""
        title = f"{prefix}【SilverRoutine】❌ 执行异常{code_seg}（耗时 {dur_txt}）"
        event = "run_failure"
        level = "error"

    lines: list[str] = [
        f"执行目标：{clean_label}" + ("（试跑）" if is_trial else ""),
        f"本次耗时：{dur_txt}",
    ]
    summary_lines = _format_report_summary_lines(summary)
    if summary_lines:
        lines.extend(summary_lines)
    if stamina_hint:
        lines.append(f"精力状态：{stamina_hint}")
    if not ok and clean_code:
        lines.append(f"错误码：{clean_code}")
    if not ok and advice:
        lines.append(f"处理建议：{_sanitize_summary_text(advice, limit=180)}")

    return NotifyMessage(
        title=title,
        body="\n".join(lines),
        event=event,
        ok=ok,
        level=level,
        error_code=clean_code,
        elapsed_s=max(0.0, float(elapsed_s)),
        is_test=False,
        is_trial=bool(is_trial),
        image_path=image_path,
    )


def build_stamina_warn_message(
    *,
    estimated_now: int,
    cap: int = 240,
    countdown_text: str = "",
    full_clock_text: str = "",
    is_full: bool = False,
) -> NotifyMessage:
    """构建精力临满预警推送消息。"""
    if is_full or estimated_now >= cap:
        title = f"【SilverRoutine】⚡ 精力约 {cap}/{cap}（已回满）"
        body = (
            f"当前预估精力已回满 {cap}/{cap}，建议尽快安排清理避免溢出。\n"
            "提示：按上次清体力记录每 6 分钟 +1 自动推算。"
        )
    else:
        hint = f"约 {countdown_text} 后回满" if countdown_text else "临近回满"
        title = f"【SilverRoutine】⚡ 精力约 {estimated_now}/{cap}（{hint}）"
        clock_seg = f"（预计 {full_clock_text} 回满）" if full_clock_text else ""
        body = (
            f"当前预估精力约 {estimated_now}/{cap}，距回满还剩约 {countdown_text or '较短时间'}{clock_seg}。\n"
            "建议及时登录或安排定时任务清体力。"
        )
    return NotifyMessage(
        title=title,
        body=body,
        event="stamina_warn",
        ok=True,
        level="warning",
    )


def build_run_started_message(
    *,
    task_label: str = "日常",
    trigger_label: str = "自动启动",
    plan_summary: str = "",
    is_trial: bool = False,
) -> NotifyMessage:
    """构建任务开始执行的过程播报消息。"""
    prefix = "[试跑] " if is_trial else ""
    clean_label = str(task_label or "日常").strip()
    title = f"{prefix}【SilverRoutine】🚀 开始执行{clean_label}"
    lines = [
        f"触发方式：{trigger_label or '自动启动'}",
        f"执行目标：{clean_label}" + ("（试跑）" if is_trial else ""),
    ]
    clean_plan = _sanitize_summary_text(plan_summary, limit=240)
    if clean_plan:
        lines.append(f"计划内容：{clean_plan}")
    lines.append(f"开始时间：{datetime.now().strftime('%H:%M:%S')}")
    return NotifyMessage(
        title=title,
        body="\n".join(lines),
        event="progress",
        ok=True,
        level="info",
        is_trial=bool(is_trial),
    )


def build_world_ready_message(
    *,
    task_label: str = "日常",
    detail: str = "",
    is_trial: bool = False,
) -> NotifyMessage:
    """构建已成功进入游戏主界面的过程播报消息。"""
    prefix = "[试跑] " if is_trial else ""
    clean_label = str(task_label or "日常").strip()
    title = f"{prefix}【SilverRoutine】🎮 已进入游戏主界面"
    lines = [
        f"执行目标：{clean_label}" + ("（试跑）" if is_trial else ""),
        "当前状态：游戏已加载就绪，即将依次执行所选任务。",
    ]
    clean_detail = _sanitize_summary_text(detail, limit=160)
    if clean_detail:
        lines.append(f"画面状态：{clean_detail}")
    lines.append(f"就绪时间：{datetime.now().strftime('%H:%M:%S')}")
    return NotifyMessage(
        title=title,
        body="\n".join(lines),
        event="progress",
        ok=True,
        level="info",
        is_trial=bool(is_trial),
    )


def build_step_done_message(
    *,
    step_name: str,
    summary: str = "",
    task_label: str = "日常",
    is_trial: bool = False,
) -> NotifyMessage:
    """构建单项任务完成的过程播报消息。"""
    prefix = "[试跑] " if is_trial else ""
    clean_step = str(step_name or "任务项").strip()
    clean_label = str(task_label or "日常").strip()
    title = f"{prefix}【SilverRoutine】✔ 已完成「{clean_step}」"
    lines = [f"所属行程：{clean_label}" + ("（试跑）" if is_trial else "")]
    clean_summary = _sanitize_summary_text(summary, limit=280)
    if clean_summary:
        lines.append(f"本步结果：{clean_summary}")
    lines.append(f"完成时间：{datetime.now().strftime('%H:%M:%S')}")
    return NotifyMessage(
        title=title,
        body="\n".join(lines),
        event="progress",
        ok=True,
        level="info",
        is_trial=bool(is_trial),
    )


def build_test_message() -> NotifyMessage:
    """构建一键测试推送消息。"""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return NotifyMessage(
        title="[测试] 【SilverRoutine】✅ 远程战报推送连通性测试",
        body=(
            f"收到此消息说明远程推送配置正常。\n"
            f"软件版本：v{__version__}\n"
            f"测试时间：{stamp}\n"
            "所有推送均由本地直连第三方服务，无中转服务器。"
        ),
        event="test",
        ok=True,
        level="info",
        is_test=True,
    )


# ---------- 免打扰与精力预警去重 ----------
def _hm_to_minutes(hm: str) -> int:
    hh, mm = normalize_hm_clock(hm, "00:00").split(":")
    return int(hh) * 60 + int(mm)


def is_in_quiet_hours(cfg: NotifierConfig, now: datetime | None = None) -> bool:
    """判断给定时间是否处于用户设定的夜间免打扰时段（支持跨午夜，如 23:00~07:00）。"""
    if not cfg.quiet_hours_enabled:
        return False
    dt = now if now is not None else datetime.now()
    cur_m = dt.hour * 60 + dt.minute
    start_m = _hm_to_minutes(cfg.quiet_start)
    end_m = _hm_to_minutes(cfg.quiet_end)
    if start_m == end_m:
        return False
    if start_m < end_m:
        return start_m <= cur_m < end_m
    # 跨午夜时段：例如 23:00 ~ 07:00
    return cur_m >= start_m or cur_m < end_m


def _should_dispatch_normalized(
    norm: NotifierConfig,
    msg: NotifyMessage,
    *,
    now: datetime | None = None,
) -> tuple[bool, str]:
    """针对已归一化配置判断是否应触发推送（避免重复深拷贝）。"""
    if not _enabled_channel_ids_raw(norm.channels):
        return False, "no_channels"
    if msg.is_test:
        return True, ""
    if not norm.enabled:
        return False, "disabled"
    if msg.event == "run_success" and not norm.on_success:
        return False, "event_disabled"
    if msg.event == "run_failure":
        if not norm.on_failure:
            return False, "event_disabled"
        if norm.ignore_user_stop and msg.error_code == "SR-9001":
            return False, "user_stop_ignored"
    if msg.event == "stamina_warn" and not norm.on_stamina_warn:
        return False, "event_disabled"
    if msg.event == "progress" and not norm.on_progress:
        return False, "event_disabled"

    if is_in_quiet_hours(norm, now=now):
        if msg.event == "run_failure" and norm.quiet_allow_failure:
            return True, ""
        return False, "quiet_hours"
    return True, ""


def should_dispatch(
    cfg: NotifierConfig,
    msg: NotifyMessage,
    *,
    now: datetime | None = None,
) -> tuple[bool, str]:
    """根据总开关、事件开关与免打扰策略判断是否应触发推送。"""
    return _should_dispatch_normalized(cfg.normalized(), msg, now=now)


class StaminaNotifyDeduper:
    """精力临满远程推送去重器（同条清体力记录 + 阈值不重复推，并附冷却时长防刷屏）。"""

    def __init__(self, cooldown_s: float = DEFAULT_STAMINA_COOLDOWN_S) -> None:
        self._cooldown_s = max(0.0, float(cooldown_s))
        self._last_key: tuple[str, int] | None = None
        self._last_sent_ts: float = 0.0

    def should_send(self, record_stamp: str, threshold: int, *, now_ts: float | None = None) -> bool:
        ts = time.monotonic() if now_ts is None else float(now_ts)
        key = (str(record_stamp or "unknown"), int(threshold))
        if self._last_key == key:
            return False
        if self._last_sent_ts > 0.0 and (ts - self._last_sent_ts) < self._cooldown_s:
            return False
        return True

    def mark_sent(self, record_stamp: str, threshold: int, *, now_ts: float | None = None) -> None:
        ts = time.monotonic() if now_ts is None else float(now_ts)
        self._last_key = (str(record_stamp or "unknown"), int(threshold))
        self._last_sent_ts = ts

    def reset(self) -> None:
        self._last_key = None
        self._last_sent_ts = 0.0


# ---------- 各渠道载荷与加签构建 ----------
def _validate_http_url(url: str, field_name: str) -> str:
    clean = str(url or "").strip()
    if not clean:
        raise ValueError(f"请先填写 {field_name}")
    parsed = urllib.parse.urlsplit(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{field_name} 必须是有效的 http/https 地址")
    return clean


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """按 UTF-8 字节上限安全截断文本（不会截断半个多字节字符或 emoji）。"""
    raw = str(text or "")
    encoded = raw.encode("utf-8")
    if len(encoded) <= max_bytes:
        return raw
    ellipsis = "…".encode("utf-8")
    budget = max(0, max_bytes - len(ellipsis))
    trimmed = encoded[:budget].decode("utf-8", errors="ignore")
    return trimmed + "…"


def _truncate_chars(text: str, max_chars: int) -> str:
    raw = str(text or "")
    if len(raw) <= max_chars:
        return raw
    return raw[: max(1, max_chars - 1)] + "…"
def _append_query_params(url: str, params: dict[str, str]) -> str:
    sep = "&" if "?" in url else "?"
    encoded = "&".join(f"{k}={v}" for k, v in params.items())
    return f"{url}{sep}{encoded}"


def build_channel_request(
    channel_id: str,
    channel_cfg: Mapping[str, Any],
    msg: NotifyMessage,
    *,
    now_ts: float | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """按渠道协议构造 (url, headers, json_payload)，纯函数便于单测精确校验加签与字段。"""
    ts = time.time() if now_ts is None else float(now_ts)
    headers: dict[str, str] = {
        "Content-Type": "application/json; charset=utf-8",
        "User-Agent": f"SilverRoutine/{__version__}",
    }

    if channel_id == "serverchan":
        sendkey = str(channel_cfg.get("sendkey") or "").strip()
        if not sendkey:
            raise ValueError("请先填写 Server酱 SendKey")
        m = _SERVERCHAN3_RE.match(sendkey)
        if m:
            url = f"https://{m.group(1)}.push.ft07.com/send/{urllib.parse.quote(sendkey, safe='')}.send"
            sc_title = _truncate_chars(msg.title, 64)
        else:
            url = f"https://sctapi.ftqq.com/{urllib.parse.quote(sendkey, safe='')}.send"
            sc_title = _truncate_chars(msg.title, 32)
        payload: dict[str, Any] = {"title": sc_title, "desp": msg.body}
        return url, headers, payload

    if channel_id == "pushplus":
        token = str(channel_cfg.get("token") or "").strip()
        if not token:
            raise ValueError("请先填写 PushPlus Token")
        topic = str(channel_cfg.get("topic") or "").strip()
        payload = {
            "token": token,
            "title": msg.title,
            "content": msg.body,
            "template": "txt",
        }
        if topic:
            payload["topic"] = topic
        return "https://www.pushplus.plus/send", headers, payload

    if channel_id == "bark":
        device_key = str(channel_cfg.get("device_key") or "").strip()
        if not device_key:
            raise ValueError("请先填写 Bark Device Key")
        server_url = _validate_http_url(
            str(channel_cfg.get("server_url") or DEFAULT_BARK_SERVER_URL).rstrip("/"),
            "Bark 服务端 URL",
        )
        bark_level = "timeSensitive" if (not msg.ok or msg.level in ("error", "warning")) else "active"
        payload = {
            "device_key": device_key,
            "title": msg.title,
            "body": msg.body,
            "group": "SilverRoutine",
            "level": bark_level,
        }
        return f"{server_url}/push", headers, payload

    if channel_id == "feishu":
        url = _validate_http_url(str(channel_cfg.get("webhook_url") or ""), "飞书 Webhook URL")
        secret = str(channel_cfg.get("secret") or "").strip()
        payload = {
            "msg_type": "text",
            "content": {"text": f"{msg.title}\n{msg.body}"},
        }
        if secret:
            timestamp = str(int(ts))
            string_to_sign = f"{timestamp}\n{secret}"
            digest = hmac.new(string_to_sign.encode("utf-8"), b"", digestmod=hashlib.sha256).digest()
            sign = base64.b64encode(digest).decode("utf-8")
            payload["timestamp"] = timestamp
            payload["sign"] = sign
        return url, headers, payload

    if channel_id == "dingtalk":
        base_url = _validate_http_url(str(channel_cfg.get("webhook_url") or ""), "钉钉 Webhook URL")
        secret = str(channel_cfg.get("secret") or "").strip()
        url = base_url
        if secret:
            timestamp = str(int(ts * 1000))
            string_to_sign = f"{timestamp}\n{secret}"
            digest = hmac.new(secret.encode("utf-8"), string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
            sign = urllib.parse.quote_plus(base64.b64encode(digest))
            url = _append_query_params(base_url, {"timestamp": timestamp, "sign": sign})
        payload = {
            "msgtype": "markdown",
            "markdown": {
                "title": msg.title,
                "text": f"### {msg.title}\n\n{msg.body}",
            },
        }
        return url, headers, payload

    if channel_id == "wecom":
        url = _validate_http_url(str(channel_cfg.get("webhook_url") or ""), "企业微信 Webhook URL")
        content = _truncate_utf8_bytes(f"**{msg.title}**\n{msg.body}", 3900)
        payload = {
            "msgtype": "markdown",
            "markdown": {"content": content},
        }
        return url, headers, payload

    if channel_id == "webhook":
        url = _validate_http_url(str(channel_cfg.get("url") or ""), "自定义 Webhook URL")
        raw_hdr = str(channel_cfg.get("headers_json") or "").strip()
        if raw_hdr:
            try:
                extra = json.loads(raw_hdr)
            except json.JSONDecodeError as exc:
                raise ValueError(f"自定义请求头 JSON 格式无效：{exc.msg}") from exc
            if not isinstance(extra, dict):
                raise ValueError("自定义请求头必须为 JSON 对象（例如 {\"Authorization\": \"Bearer xxx\"}）")
            for k, v in extra.items():
                ks = str(k or "").strip()
                vs = str(v)
                if not ks:
                    continue
                if any(ch in ks or ch in vs for ch in ("\r", "\n")):
                    raise ValueError("自定义请求头键值不可包含换行符")
                headers[ks] = vs
        payload = {
            "event": msg.event,
            "title": msg.title,
            "body": msg.body,
            "ok": bool(msg.ok),
            "level": msg.level,
            "is_test": bool(msg.is_test),
            "is_dry_run": bool(msg.is_trial),
            "error_code": msg.error_code,
            "elapsed_s": round(max(0.0, float(msg.elapsed_s)), 2),
            "timestamp": datetime.fromtimestamp(ts).isoformat(timespec="seconds"),
            "app_version": __version__,
        }
        return url, headers, payload

    raise ValueError(f"不支持的推送渠道：{channel_id}")


def _check_channel_response(channel_id: str, status_code: int, resp_text: str) -> tuple[bool, str]:
    """根据 HTTP 状态码与各渠道约定 JSON 响应码判定业务成功与否。"""
    if status_code < 200 or status_code >= 300:
        return False, f"HTTP {status_code}"
    text = str(resp_text or "").strip()
    if not text:
        return True, "推送成功"
    try:
        data = json.loads(text)
    except Exception:
        return True, "推送成功"
    if not isinstance(data, dict):
        return True, "推送成功"

    if channel_id == "serverchan":
        code = data.get("code")
        if code is not None and int(code) != 0:
            return False, str(data.get("message") or data.get("info") or f"code={code}")
    elif channel_id == "pushplus":
        code = data.get("code")
        if code is not None and int(code) != 200:
            return False, str(data.get("msg") or f"code={code}")
    elif channel_id == "bark":
        code = data.get("code")
        if code is not None and int(code) != 200:
            return False, str(data.get("message") or f"code={code}")
    elif channel_id == "feishu":
        sc = data.get("StatusCode", data.get("code"))
        if sc is not None and int(sc) != 0:
            return False, str(data.get("msg") or data.get("StatusMessage") or f"code={sc}")
    elif channel_id in ("dingtalk", "wecom"):
        ec = data.get("errcode")
        if ec is not None and int(ec) != 0:
            return False, str(data.get("errmsg") or f"errcode={ec}")
    return True, "推送成功"


def _default_http_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[int, str]:
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=max(0.5, float(timeout_s))) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read(16384).decode("utf-8", errors="replace")
            return status, raw
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read(8192).decode("utf-8", errors="replace")
        except Exception:
            err_body = ""
        return int(exc.code), err_body


def _send_one_channel(
    channel_id: str,
    channel_cfg: Mapping[str, Any],
    msg: NotifyMessage,
    *,
    transport: TransportFn,
    secrets: Sequence[str],
    per_request_timeout_s: float,
    max_retries: int,
    deadline_mono: float,
    retry_delay_s: float,
    now_ts: float | None = None,
) -> ChannelSendResult:
    cname = CHANNEL_NAMES.get(channel_id, channel_id)
    t0 = time.monotonic()
    try:
        url, headers, payload = build_channel_request(channel_id, channel_cfg, msg, now_ts=now_ts)
    except ValueError as exc:
        return ChannelSendResult(
            channel_id=channel_id,
            channel_name=cname,
            ok=False,
            detail=redact_secret(str(exc), secrets),
            attempts=0,
            elapsed_s=time.monotonic() - t0,
        )

    last_err = ""
    last_status = 0
    attempts = 0
    total_tries = max(1, 1 + max(0, int(max_retries)))

    for attempt in range(1, total_tries + 1):
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0.05:
            last_err = last_err or "超出总超时上限"
            break
        attempts = attempt
        req_timeout = min(max(0.2, float(per_request_timeout_s)), remaining)
        try:
            status, resp_text = transport(url, headers, payload, req_timeout)
            last_status = int(status)
            ok, detail = _check_channel_response(channel_id, last_status, resp_text)
            if ok:
                return ChannelSendResult(
                    channel_id=channel_id,
                    channel_name=cname,
                    ok=True,
                    detail=detail,
                    status_code=last_status,
                    attempts=attempts,
                    elapsed_s=time.monotonic() - t0,
                )
            last_err = redact_secret(detail, secrets)
            # 4xx 客户端配置错误（如 Token/URL 无效）不重复重试
            if 400 <= last_status < 500 and last_status != 429:
                break
        except Exception as exc:  # noqa: BLE001
            last_err = redact_secret(f"网络异常：{exc}", secrets)

        if attempt < total_tries:
            rem_sleep = deadline_mono - time.monotonic()
            if rem_sleep > 0.15:
                time.sleep(min(max(0.0, float(retry_delay_s)), rem_sleep - 0.1))

    return ChannelSendResult(
        channel_id=channel_id,
        channel_name=cname,
        ok=False,
        detail=redact_secret(last_err or "推送失败", secrets),
        status_code=last_status,
        attempts=max(1, attempts),
        elapsed_s=time.monotonic() - t0,
    )


def send_notification(
    cfg: NotifierConfig,
    msg: NotifyMessage,
    *,
    transport: TransportFn | None = None,
    now: datetime | None = None,
    per_request_timeout_s: float = DEFAULT_PER_REQUEST_TIMEOUT_S,
    max_retries: int = DEFAULT_MAX_RETRIES,
    total_deadline_s: float = DEFAULT_TOTAL_DEADLINE_S,
    retry_delay_s: float = DEFAULT_RETRY_DELAY_S,
    _normalized: bool = False,
) -> NotifyReport:
    """并发向所有已勾选渠道推送战报；严控总耗时上限，绝不抛出未捕获异常阻塞收尾。"""
    norm = cfg if _normalized else cfg.normalized()
    ok_dispatch, reason = _should_dispatch_normalized(norm, msg, now=now)
    if not ok_dispatch:
        return NotifyReport(skipped_reason=reason)

    targets = _enabled_channel_ids_raw(norm.channels)
    if not targets:
        return NotifyReport(skipped_reason="no_channels")

    exec_transport = transport or _default_http_transport
    secrets = _collect_config_secrets(norm)
    hard_deadline = min(float(total_deadline_s), DEFAULT_TOTAL_DEADLINE_S) if total_deadline_s > 0 else DEFAULT_TOTAL_DEADLINE_S
    deadline_mono = time.monotonic() + hard_deadline
    now_ts = now.timestamp() if now is not None else None

    results_by_id: dict[str, ChannelSendResult] = {}
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(targets), len(CHANNEL_IDS)),
        thread_name_prefix="svhp_notify",
    )
    try:
        future_map = {
            pool.submit(
                _send_one_channel,
                cid,
                norm.channels[cid],
                msg,
                transport=exec_transport,
                secrets=secrets,
                per_request_timeout_s=per_request_timeout_s,
                max_retries=max_retries,
                deadline_mono=deadline_mono,
                retry_delay_s=retry_delay_s,
                now_ts=now_ts,
            ): cid
            for cid in targets
        }
        wait_budget = max(0.05, deadline_mono - time.monotonic())
        done, not_done = concurrent.futures.wait(future_map.keys(), timeout=wait_budget)
        for fut in done:
            cid = future_map[fut]
            try:
                results_by_id[cid] = fut.result()
            except Exception as exc:  # noqa: BLE001
                results_by_id[cid] = ChannelSendResult(
                    channel_id=cid,
                    channel_name=CHANNEL_NAMES.get(cid, cid),
                    ok=False,
                    detail=redact_secret(f"推送异常：{exc}", secrets),
                )
        for fut in not_done:
            cid = future_map[fut]
            fut.cancel()
            results_by_id[cid] = ChannelSendResult(
                channel_id=cid,
                channel_name=CHANNEL_NAMES.get(cid, cid),
                ok=False,
                detail="推送超时（已跳过以免阻塞收尾）",
            )
    finally:
        # 绝不等待失速线程，避免阻塞休眠或退出
        pool.shutdown(wait=False, cancel_futures=True)

    ordered = tuple(results_by_id[cid] for cid in targets if cid in results_by_id)
    ok_count = sum(1 for r in ordered if r.ok)
    failed_count = len(ordered) - ok_count
    if failed_count > 0:
        err_segs = [f"{r.channel_name}: {r.detail}" for r in ordered if not r.ok]
        log.warning(
            "远程战报推送部分或全部失败（成功 %d/%d）：%s",
            ok_count,
            len(ordered),
            redact_secret("；".join(err_segs), secrets),
        )
    elif ok_count > 0:
        log.info("远程战报推送成功（%d/%d 渠道）。", ok_count, len(ordered))

    return NotifyReport(
        sent_count=len(ordered),
        ok_count=ok_count,
        failed_count=failed_count,
        results=ordered,
    )


def send_notification_async(
    cfg: NotifierConfig,
    msg: NotifyMessage,
    *,
    transport: TransportFn | None = None,
    on_done: Callable[[NotifyReport], None] | None = None,
    now: datetime | None = None,
) -> threading.Thread | None:
    """后台守护线程异步发送战报；若当前配置无需发送则直接返回 None 且不启线程。"""
    norm = cfg.normalized()
    ok_dispatch, _reason = _should_dispatch_normalized(norm, msg, now=now)
    if not ok_dispatch:
        return None

    def _worker() -> None:
        report = send_notification(norm, msg, transport=transport, now=now, _normalized=True)
        if callable(on_done):
            try:
                on_done(report)
            except Exception:  # noqa: BLE001
                pass

    th = threading.Thread(target=_worker, name="svhp_notify_async", daemon=True)
    th.start()
    return th


class OrderedNotifyDispatcher:
    """保序后台通知队列：确保「启动 → 进主界面 → 每步完成」按严格先后顺序异步送达手机，绝不阻塞主流程。"""

    def __init__(self, *, max_pending: int = 32) -> None:
        self._queue: queue.Queue[tuple[NotifierConfig, NotifyMessage, TransportFn | None, datetime | None] | None] = (
            queue.Queue(maxsize=max(4, int(max_pending)))
        )
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed: bool = False

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._thread is not None and self._thread.is_alive():
                return
            th = threading.Thread(target=self._run_loop, name="svhp_notify_ordered", daemon=True)
            self._thread = th
            th.start()

    def _run_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                cfg, msg, transport, now = item
                send_notification(
                    cfg,
                    msg,
                    transport=transport,
                    now=now,
                    per_request_timeout_s=3.0,
                    max_retries=0,
                    total_deadline_s=5.0,
                    _normalized=True,
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("后台进度播报异常（已忽略）：%s", redact_secret(str(exc)))
            finally:
                self._queue.task_done()

    def enqueue(
        self,
        cfg: NotifierConfig,
        msg: NotifyMessage,
        *,
        transport: TransportFn | None = None,
        now: datetime | None = None,
    ) -> bool:
        if self._closed:
            return False
        norm = cfg.normalized()
        ok_disp, _reason = _should_dispatch_normalized(norm, msg, now=now)
        if not ok_disp:
            return False
        self._ensure_worker()
        try:
            self._queue.put_nowait((norm, msg, transport, now))
            return True
        except queue.Full:
            log.warning("过程通知队列已满，已跳过一条非关键进度播报。")
            return False

    def wait_idle(self, timeout_s: float = 3.0) -> float:
        """短暂等待待发送的过程消息清空，使用条件变量精准唤醒，返回实际等待秒数（绝不无限阻塞）。"""
        t0 = time.monotonic()
        deadline = t0 + max(0.05, float(timeout_s))
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._queue.all_tasks_done.wait(timeout=rem)
        return max(0.0, time.monotonic() - t0)

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            alive = self._thread is not None and self._thread.is_alive()
        if not alive:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass


__all__ = [
    "CHANNEL_DESCS",
    "CHANNEL_IDS",
    "CHANNEL_NAMES",
    "CHANNEL_SPECS",
    "DEFAULT_BARK_SERVER_URL",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_PER_REQUEST_TIMEOUT_S",
    "DEFAULT_TOTAL_DEADLINE_S",
    "ChannelSendResult",
    "NotifierConfig",
    "NotifyMessage",
    "NotifyReport",
    "OrderedNotifyDispatcher",
    "StaminaNotifyDeduper",
    "TransportFn",
    "build_channel_request",
    "build_run_report_message",
    "build_run_started_message",
    "build_stamina_warn_message",
    "build_step_done_message",
    "build_test_message",
    "build_world_ready_message",
    "default_channels_map",
    "is_in_quiet_hours",
    "load_notifier_config",
    "mask_secret_preview",
    "redact_secret",
    "save_notifier_config",
    "send_notification",
    "send_notification_async",
    "should_dispatch",
]
