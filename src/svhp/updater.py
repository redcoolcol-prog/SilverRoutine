"""0 元只读 GitHub 更新检查模块（仅依赖 Python 标准库，不上传任何设备或用户信息）。"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from svhp import __version__
from svhp.config import GITHUB_RELEASES_URL, GITHUB_REPO

DEFAULT_TIMEOUT_S = 3.5
_MAX_SUMMARY_CHARS = 180

_VERSION_RE = re.compile(
    r"^\s*[vV]?(?P<core>\d+(?:\.\d+)*)"
    r"(?:[-._]?(?P<pre>[A-Za-z][0-9A-Za-z.-]*))?"
    r"(?:\+[0-9A-Za-z.-]+)?\s*$"
)
_PRE_TOKEN_RE = re.compile(r"\d+|[A-Za-z]+")
_TAG_PATH_RE = re.compile(r"/tag/([^/?#]+)")

_PRE_STAGE_ORDER: dict[str, int] = {
    "dev": 0,
    "a": 1,
    "alpha": 1,
    "b": 2,
    "beta": 2,
    "rc": 3,
}


@dataclass(frozen=True)
class UpdateCheckResult:
    """单次只读更新检查结果。"""

    ok: bool
    current_version: str
    latest_version: str = ""
    has_update: bool = False
    release_url: str = GITHUB_RELEASES_URL
    summary: str = ""
    source: str = ""  # "api" | "web" | ""
    error: str = ""


def normalize_version_tag(version: str) -> str:
    """规范化版本号文本（去空白与前缀 v/V），非法或空值返回去空白原文。"""
    text = str(version or "").strip()
    if text.startswith(("v", "V")):
        return text[1:].strip()
    return text


def format_version_tag(version: str) -> str:
    """格式化为带前缀 v 的展示版本号（如 v1.0.1）。"""
    clean = normalize_version_tag(version)
    return f"v{clean}" if clean else ""


def parse_version(version: str) -> tuple[tuple[int, ...], int, tuple[tuple[int, int, str], ...]] | None:
    """解析 SemVer / PEP 440 常见版本号，支持 v 前缀与预发布后缀。

    返回可比较的三元组 `(core_nums, is_final, pre_tokens)`：
    - `core_nums`：去除尾部冗余 0 的主版本数字序列（保证 1.0 == 1.0.0）
    - `is_final`：正式版为 1，预发布版为 0（保证 1.0.0a1 < 1.0.0）
    - `pre_tokens`：预发布标识序列（支持 alpha/a < beta/b < rc 及数值序比较）
    """
    if not isinstance(version, str):
        return None
    m = _VERSION_RE.match(version)
    if not m:
        return None

    core_parts = [int(p) for p in m.group("core").split(".")]
    while len(core_parts) > 1 and core_parts[-1] == 0:
        core_parts.pop()
    core = tuple(core_parts)

    pre_raw = m.group("pre")
    if not pre_raw:
        return (core, 1, ())

    tokens: list[tuple[int, int, str]] = []
    for tok in _PRE_TOKEN_RE.findall(pre_raw):
        if tok.isdigit():
            tokens.append((1, int(tok), ""))
        else:
            low = tok.lower()
            rank = _PRE_STAGE_ORDER.get(low, 10)
            canonical = {
                "a": "alpha",
                "b": "beta",
            }.get(low, low)
            tokens.append((0, rank, canonical))
    return (core, 0, tuple(tokens))


def is_newer_version(latest: str, current: str) -> bool:
    """判断 `latest` 是否严格新于 `current`；任一版本号不可解析时安全返回 False。"""
    parsed_latest = parse_version(latest)
    parsed_current = parse_version(current)
    if parsed_latest is None or parsed_current is None:
        return False
    return parsed_latest > parsed_current


def _summarize_body(body: str, max_chars: int = _MAX_SUMMARY_CHARS) -> str:
    """将 Release 正文压缩为单行简短摘要。"""
    lines: list[str] = []
    for raw in str(body or "").splitlines():
        line = re.sub(r"^[#>*\-\s]+", "", raw).strip()
        if line:
            lines.append(line)
        if sum(len(x) for x in lines) >= max_chars:
            break
    joined = " · ".join(lines)
    if len(joined) > max_chars:
        return joined[: max_chars - 1].rstrip() + "…"
    return joined


def _build_request(url: str, current_version: str) -> urllib.request.Request:
    """构造严格极简只读 GET 请求（请求头仅带 User-Agent）。"""
    clean_ver = normalize_version_tag(current_version) or "0.0.0"
    return urllib.request.Request(
        url,
        headers={"User-Agent": f"SilverRoutine/{clean_ver}"},
        method="GET",
    )


def _extract_tag_from_url(url: str) -> str:
    """从跳转后的 GitHub Release URL 中提取 `/tag/<tag>` 片段。"""
    m = _TAG_PATH_RE.search(str(url or ""))
    if not m:
        return ""
    return urllib.parse.unquote(m.group(1)).strip()


def _check_via_api(
    *,
    repo: str,
    current_version: str,
    timeout: float,
    opener: Callable[..., Any],
) -> UpdateCheckResult | None:
    """主通道：请求 GitHub Releases API（返回 tag_name / html_url / 截断摘要）。"""
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = _build_request(api_url, current_version)
    with opener(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status and int(status) >= 400:
            return None
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))

    if not isinstance(payload, dict):
        return None
    tag = str(payload.get("tag_name") or "").strip()
    if not tag or parse_version(tag) is None:
        return None
    html_url = str(payload.get("html_url") or "").strip() or f"https://github.com/{repo}/releases/tag/{tag}"
    summary = _summarize_body(str(payload.get("body") or ""))
    return UpdateCheckResult(
        ok=True,
        current_version=normalize_version_tag(current_version) or current_version,
        latest_version=tag,
        has_update=is_newer_version(tag, current_version),
        release_url=html_url,
        summary=summary,
        source="api",
    )


def _check_via_web_redirect(
    *,
    repo: str,
    current_version: str,
    timeout: float,
    opener: Callable[..., Any],
) -> UpdateCheckResult:
    """兜底通道：请求网页 `/releases/latest` 跟随跳转解析 `/tag/<tag>`（0 API 额度消耗）。"""
    latest_url = f"https://github.com/{repo}/releases/latest"
    req = _build_request(latest_url, current_version)
    with opener(req, timeout=timeout) as resp:
        final_url = str(resp.geturl() or "")
    tag = _extract_tag_from_url(final_url)
    if tag and parse_version(tag) is not None:
        return UpdateCheckResult(
            ok=True,
            current_version=normalize_version_tag(current_version) or current_version,
            latest_version=tag,
            has_update=is_newer_version(tag, current_version),
            release_url=final_url or f"https://github.com/{repo}/releases/tag/{tag}",
            summary="",
            source="web",
        )
    # 连通 GitHub 但仓库尚未发布任何 Release（跳转落回 /releases 列表页）
    if final_url.rstrip("/").endswith("/releases"):
        return UpdateCheckResult(
            ok=True,
            current_version=normalize_version_tag(current_version) or current_version,
            latest_version="",
            has_update=False,
            release_url=f"https://github.com/{repo}/releases",
            summary="",
            source="web",
        )
    return UpdateCheckResult(
        ok=False,
        current_version=normalize_version_tag(current_version) or current_version,
        release_url=f"https://github.com/{repo}/releases",
        error="未能解析最新版本标签",
    )


def check_for_updates(
    current_version: str = __version__,
    *,
    repo: str = GITHUB_REPO,
    timeout: float = DEFAULT_TIMEOUT_S,
    opener: Callable[..., Any] | None = None,
) -> UpdateCheckResult:
    """只读检查 GitHub 最新版本：优先 API，限流/失败自动回退网页跳转，异常绝不外抛。"""
    http_open = opener or urllib.request.urlopen
    api_err = ""
    try:
        api_res = _check_via_api(
            repo=repo,
            current_version=current_version,
            timeout=timeout,
            opener=http_open,
        )
        if api_res is not None:
            return api_res
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        api_err = str(exc)
    except Exception as exc:  # noqa: BLE001
        api_err = str(exc)

    try:
        return _check_via_web_redirect(
            repo=repo,
            current_version=current_version,
            timeout=timeout,
            opener=http_open,
        )
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        err = str(exc) or api_err or "网络请求失败"
        return UpdateCheckResult(
            ok=False,
            current_version=normalize_version_tag(current_version) or current_version,
            release_url=f"https://github.com/{repo}/releases",
            error=err,
        )
    except Exception as exc:  # noqa: BLE001
        return UpdateCheckResult(
            ok=False,
            current_version=normalize_version_tag(current_version) or current_version,
            release_url=f"https://github.com/{repo}/releases",
            error=str(exc) or api_err or "未知检查异常",
        )
