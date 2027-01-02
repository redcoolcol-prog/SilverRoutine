"""0 元 GitHub 更新检查与软件内校验更新模块（纯标准库，支持多源断点续传、Ed25519 验签与轻量补丁）。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from svhp import __version__
from svhp.backup import export_data_backup
from svhp.config import (
    APP_ROOT,
    DATA_DIR,
    GITHUB_RELEASES_URL,
    GITHUB_REPO,
    UPDATE_CHANNEL_BRANCH,
    UPDATE_MANIFEST_PUBLIC_KEY_HEX,
    UPDATE_MIRROR_VERSION_URLS,
)
from svhp.ed25519_verify import verify_hex_signature

DEFAULT_TIMEOUT_S = 3.5
DOWNLOAD_TIMEOUT_S = 20.0
_MAX_SUMMARY_CHARS = 180
_MAX_BODY_CHARS = 4000
_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_HASH_CHUNK_BYTES = 256 * 1024
_MAX_AUTO_BACKUPS = 3
EXE_NAME = "SilverRoutine.exe"
AUTO_UPDATE_INSTALLER_FLAG = "/SVHPAUTOUPDATE"
RUNTIME_META_REL = Path("_internal") / "runtime_meta.json"
PATCHES_DIR_NAME = "patches"
PATCH_META_NAME = "patch_meta.json"

InstallMode = Literal["source", "installer", "portable"]

_VERSION_RE = re.compile(
    r"^\s*[vV]?(?P<core>\d+(?:\.\d+)*)"
    r"(?:[-._]?(?P<pre>[A-Za-z][0-9A-Za-z.-]*))?"
    r"(?:\+[0-9A-Za-z.-]+)?\s*$"
)
_PRE_TOKEN_RE = re.compile(r"\d+|[A-Za-z]+")
_TAG_PATH_RE = re.compile(r"/tag/([^/?#]+)")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CONTENT_RANGE_TOTAL_RE = re.compile(r"bytes\s+\d+-\d+/(\d+)", re.IGNORECASE)
_MIN_REC_BODY_RE = re.compile(r"<!--\s*svhp:min_recommended_version\s*=\s*([0-9A-Za-z._+-]+)\s*-->", re.IGNORECASE)

_PRE_STAGE_ORDER: dict[str, int] = {
    "dev": 0,
    "a": 1,
    "alpha": 1,
    "b": 2,
    "beta": 2,
    "rc": 3,
}


class UpdateError(RuntimeError):
    """软件内下载、校验或覆盖安装过程中的可预期业务异常。"""


class UpdateCancelledError(UpdateError):
    """用户主动取消更新下载。"""


@dataclass(frozen=True)
class ReleaseAsset:
    """GitHub Release 单个发行产物描述。"""

    name: str
    url: str
    kind: str  # "setup" | "portable" | "patch" | "checksums" | "manifest" | "other"
    size: int = 0
    sha256: str = ""


@dataclass(frozen=True)
class UpdateCheckResult:
    """单次只读更新检查结果。"""

    ok: bool
    current_version: str
    latest_version: str = ""
    has_update: bool = False
    release_url: str = GITHUB_RELEASES_URL
    summary: str = ""
    source: str = ""  # "api" | "web" | "mirror" | ""
    error: str = ""
    body: str = ""
    assets: tuple[ReleaseAsset, ...] = ()
    checksums_url: str = ""
    mirrors: tuple[str, ...] = ()
    runtime_hash: str = ""
    manifest_url: str = ""
    min_recommended_version: str = ""


@dataclass(frozen=True)
class UpdateManifest:
    """从官方发布渠道拉取的机器可读更新清单。"""

    version: str
    tag: str
    runtime_hash: str = ""
    assets: tuple[ReleaseAsset, ...] = ()
    mirrors: tuple[str, ...] = ()
    verified_signature: bool = False
    min_recommended_version: str = ""


@dataclass(frozen=True)
class LocalRuntimeMeta:
    """本地冻结运行时元数据（写入 _internal/runtime_meta.json）。"""

    runtime_hash: str = ""
    base_version: str = ""


@dataclass(frozen=True)
class DownloadedUpdate:
    """已下载并通过 SHA-256 强校验的更新包。"""

    asset: ReleaseAsset
    file_path: Path
    sha256: str
    total_bytes: int
    reused_cache: bool = False
    source_label: str = ""


@dataclass(frozen=True)
class UpdateLaunchResult:
    """更新交棒结果（外部安装器、替换脚本或补丁重启脚本已就绪并拉起）。"""

    mode: InstallMode
    command: tuple[str, ...]
    backup_path: Path | None = None
    staging_dir: Path | None = None
    script_path: Path | None = None
    applied_patch: bool = False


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


def _normalize_optional_version(raw: object) -> str:
    ver = normalize_version_tag(str(raw or ""))
    return ver if ver and parse_version(ver) is not None else ""


def _extract_min_recommended_from_body(body: str) -> str:
    m = _MIN_REC_BODY_RE.search(str(body or ""))
    return _normalize_optional_version(m.group(1)) if m else ""


def is_strongly_recommended_update(result: UpdateCheckResult | None) -> bool:
    """判断当前检测到的更新是否属于重要建议升级（本地版本严格低于 min_recommended_version）。"""
    if result is None or not result.ok or not result.has_update:
        return False
    min_ver = _normalize_optional_version(result.min_recommended_version)
    if not min_ver:
        return False
    cur_ver = result.current_version or __version__
    return is_newer_version(min_ver, cur_ver)


def is_valid_sha256(value: str) -> bool:
    """判断字符串是否为合法 64 位十六进制 SHA-256 哈希。"""
    return bool(_SHA256_HEX_RE.match(str(value or "").strip()))


_UV_LOCK_SELF_VER_RE = re.compile(
    r'(\[\[package\]\]\nname\s*=\s*"svhp"\nversion\s*=\s*")[^"]+(")',
)
LAST_UPDATE_ERROR_LOG_REL = Path(".tmp") / "update" / "last_update_error.log"


def _normalize_uv_lock_for_runtime_hash(text: str) -> str:
    """剔除 uv.lock 中本包 svhp 自身的版本号变更，仅对真实第三方依赖与打包配置敏感。"""
    normalized = text.replace("\r\n", "\n")
    return _UV_LOCK_SELF_VER_RE.sub(r"\1<self>\2", normalized, count=1)


def compute_runtime_hash(
    lock_path: Path,
    spec_path: Path,
    *,
    py_minor: str = "",
) -> str:
    """基于依赖锁文件、打包配置与 Python 主次版本计算稳定的 16 位运行时指纹。"""
    h = hashlib.sha256()
    py_tag = str(py_minor or f"{sys.version_info.major}.{sys.version_info.minor}").strip()
    h.update(f"py={py_tag}\n".encode("utf-8"))
    for label, path in (("uv.lock", Path(lock_path)), ("svhp.spec", Path(spec_path))):
        h.update(f"---{label}---\n".encode("utf-8"))
        if path.is_file():
            # 统一换行符，且 uv.lock 忽略 svhp 自身版本号，保证纯代码发版可稳定命中 <1MB 轻量补丁
            raw = path.read_bytes().replace(b"\r\n", b"\n")
            if label == "uv.lock":
                raw = _normalize_uv_lock_for_runtime_hash(raw.decode("utf-8", errors="replace")).encode("utf-8")
            h.update(raw)
    return h.hexdigest()[:16]


def read_local_runtime_meta(app_root: Path = APP_ROOT) -> LocalRuntimeMeta:
    """读取冻结目录中的 `_internal/runtime_meta.json`（缺失或损坏时安全返回空值）。"""
    meta_path = Path(app_root) / RUNTIME_META_REL
    if not meta_path.is_file():
        return LocalRuntimeMeta()
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return LocalRuntimeMeta()
    if not isinstance(data, dict):
        return LocalRuntimeMeta()
    return LocalRuntimeMeta(
        runtime_hash=str(data.get("runtime_hash") or "").strip().lower(),
        base_version=normalize_version_tag(str(data.get("base_version") or "")),
    )


def _classify_asset_kind(name: str, explicit_kind: str = "") -> str:
    low_kind = str(explicit_kind or "").strip().lower()
    if low_kind in ("setup", "portable", "patch", "checksums", "manifest"):
        return low_kind
    low = str(name or "").strip().lower()
    if low == "sha256sums.txt":
        return "checksums"
    if low == "update-manifest.json":
        return "manifest"
    if low.endswith(".exe") and "setup" in low:
        return "setup"
    if low.endswith(".zip") and "patch" in low:
        return "patch"
    if low.endswith(".zip") and "portable" in low:
        return "portable"
    return "other"


def _is_safe_release_url(url: str, repo: str) -> bool:
    """校验更新跳转链接必须指向目标官方 GitHub 仓库的 Releases 页面，防止镜像被篡改跳转。"""
    prefix = f"https://github.com/{repo}/releases"
    cleaned = str(url or "").strip()
    return cleaned == prefix or cleaned.startswith(prefix + "/")


def _is_safe_download_url(url: str, repo: str) -> bool:
    """校验官方产物下载链接必须指向目标官方 GitHub 仓库的 Release 附件路径。"""
    prefix = f"https://github.com/{repo}/releases/download/"
    cleaned = str(url or "").strip()
    return cleaned.startswith(prefix) and len(cleaned) > len(prefix)


def normalize_mirror_template(raw: str) -> str:
    """规范化下载加速镜像前缀或模板（严格仅允许 https://）。"""
    text = str(raw or "").strip()
    if not text:
        return ""
    if not text.lower().startswith("https://"):
        return ""
    if any(ch in text for ch in ("\r", "\n", " ", "\t")):
        return ""
    return text


def _extract_mirrors(raw_mirrors: Any) -> tuple[str, ...]:
    if not isinstance(raw_mirrors, (list, tuple)):
        return ()
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_mirrors:
        if isinstance(item, dict):
            raw_val = str(item.get("template") or item.get("url") or item.get("prefix") or "")
        else:
            raw_val = str(item or "")
        norm = normalize_mirror_template(raw_val)
        if norm and norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    return tuple(cleaned)


def expand_mirror_url(
    template: str,
    official_url: str,
    *,
    tag: str = "",
    filename: str = "",
) -> str:
    """将镜像前缀或占位符模板展开为实际 HTTPS 下载链接。

    支持两种格式：
    - 占位符模板：包含 `{url}`、`{tag}`、`{version}`、`{filename}` 中任一项；
    - 加速前缀：如 `https://mirror.example.com/`，自动拼接官方完整 URL。
    """
    norm = normalize_mirror_template(template)
    if not norm:
        return ""
    clean_tag = format_version_tag(tag)
    clean_ver = normalize_version_tag(tag)
    leaf = Path(filename or urllib.parse.urlparse(official_url).path).name
    if any(ph in norm for ph in ("{url}", "{tag}", "{version}", "{filename}")):
        url = (
            norm.replace("{url}", official_url)
            .replace("{tag}", clean_tag)
            .replace("{version}", clean_ver)
            .replace("{filename}", leaf)
        )
    else:
        prefix = norm if norm.endswith("/") else f"{norm}/"
        url = f"{prefix}{official_url}"
    return url if url.lower().startswith("https://") else ""


def _host_label(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    return parsed.netloc or url


def _channel_cdn_url(repo: str, filename: str) -> str:
    leaf = Path(filename).name
    return f"https://cdn.jsdelivr.net/gh/{repo}@{UPDATE_CHANNEL_BRANCH}/{leaf}"


def build_download_candidates(
    official_url: str,
    *,
    tag: str = "",
    filename: str = "",
    mirrors: Sequence[str] = (),
    custom_mirror: str = "",
    repo: str = GITHUB_REPO,
    include_channel_cdn: bool = False,
) -> list[tuple[str, str]]:
    """按优先级构建去重下载源列表：自定义镜像 -> 0 元轻量 CDN 通道（仅补丁/清单）-> 动态镜像 -> 官方直连。"""
    if not _is_safe_download_url(official_url, repo):
        raise UpdateError(f"拒绝下载非官方仓库来源的更新包：{official_url}")

    candidates: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    def _add(label: str, url: str) -> None:
        u = str(url or "").strip()
        if not u or not u.lower().startswith("https://") or u in seen_urls:
            return
        seen_urls.add(u)
        candidates.append((label, u))

    custom_norm = normalize_mirror_template(custom_mirror)
    if custom_norm:
        expanded = expand_mirror_url(custom_norm, official_url, tag=tag, filename=filename)
        if expanded:
            _add(f"自定义加速（{_host_label(expanded)}）", expanded)

    if include_channel_cdn:
        leaf = Path(filename or urllib.parse.urlparse(official_url).path).name
        if leaf:
            cdn_u = _channel_cdn_url(repo, leaf)
            _add(f"国内 CDN 轻量通道（{_host_label(cdn_u)}）", cdn_u)

    for idx, m in enumerate(mirrors, 1):
        expanded = expand_mirror_url(m, official_url, tag=tag, filename=filename)
        if expanded:
            _add(f"加速节点 {idx}（{_host_label(expanded)}）", expanded)

    _add("GitHub 官方直连", official_url)
    return candidates


def _default_release_assets(repo: str, tag: str) -> tuple[tuple[ReleaseAsset, ...], str, str]:
    """按官方 Release 命名约定推导默认安装包、便携包、补丁包与校验/清单地址。"""
    ver = normalize_version_tag(tag)
    clean_tag = format_version_tag(tag)
    if not ver or not clean_tag:
        return (), "", ""
    base = f"https://github.com/{repo}/releases/download/{clean_tag}"
    setup_name = f"SilverRoutine-Setup-{ver}.exe"
    portable_name = f"SilverRoutine-Portable-{ver}.zip"
    patch_name = f"SilverRoutine-Patch-{ver}.zip"
    sums_url = f"{base}/SHA256SUMS.txt"
    manifest_url = f"{base}/update-manifest.json"
    assets = (
        ReleaseAsset(name=setup_name, url=f"{base}/{setup_name}", kind="setup"),
        ReleaseAsset(name=portable_name, url=f"{base}/{portable_name}", kind="portable"),
        ReleaseAsset(name=patch_name, url=f"{base}/{patch_name}", kind="patch"),
        ReleaseAsset(name="SHA256SUMS.txt", url=sums_url, kind="checksums"),
        ReleaseAsset(name="update-manifest.json", url=manifest_url, kind="manifest"),
    )
    return assets, sums_url, manifest_url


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


def _clip_body(body: str, max_chars: int = _MAX_BODY_CHARS) -> str:
    text = str(body or "").strip()
    if len(text) > max_chars:
        return text[: max_chars - 1].rstrip() + "…"
    return text


def _build_request(
    url: str,
    current_version: str,
    *,
    extra_headers: dict[str, str] | None = None,
) -> urllib.request.Request:
    """构造严格极简只读 GET 请求（默认仅带 User-Agent，按需附加 Range 等标准 HTTP 头）。"""
    clean_ver = normalize_version_tag(current_version) or "0.0.0"
    headers = {"User-Agent": f"SilverRoutine/{clean_ver}"}
    if extra_headers:
        headers.update(extra_headers)
    return urllib.request.Request(url, headers=headers, method="GET")


def _extract_tag_from_url(url: str) -> str:
    """从跳转后的 GitHub Release URL 中提取 `/tag/<tag>` 片段。"""
    m = _TAG_PATH_RE.search(str(url or ""))
    if not m:
        return ""
    return urllib.parse.unquote(m.group(1)).strip()


def _parse_api_assets(
    raw_assets: Any,
    repo: str,
    *,
    default_tag: str = "",
) -> tuple[tuple[ReleaseAsset, ...], str, str]:
    parsed: list[ReleaseAsset] = []
    checksums_url = ""
    manifest_url = ""
    if not isinstance(raw_assets, list):
        return (), "", ""
    clean_tag = format_version_tag(default_tag)
    for item in raw_assets:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        dl_url = str(item.get("browser_download_url") or item.get("url") or "").strip()
        if not dl_url and name and clean_tag:
            dl_url = f"https://github.com/{repo}/releases/download/{clean_tag}/{Path(name).name}"
        if not name or not _is_safe_download_url(dl_url, repo):
            continue
        kind = _classify_asset_kind(name, str(item.get("kind") or ""))
        try:
            size = max(0, int(item.get("size") or 0))
        except (TypeError, ValueError):
            size = 0
        sha_raw = str(item.get("sha256") or "").strip().lower()
        sha = sha_raw if is_valid_sha256(sha_raw) else ""
        if kind == "checksums" and not checksums_url:
            checksums_url = dl_url
        elif kind == "manifest" and not manifest_url:
            manifest_url = dl_url
        parsed.append(ReleaseAsset(name=name, url=dl_url, kind=kind, size=size, sha256=sha))
    return tuple(parsed), checksums_url, manifest_url


def _check_via_api(
    *,
    repo: str,
    current_version: str,
    timeout: float,
    opener: Callable[..., Any],
) -> UpdateCheckResult | None:
    """主通道：请求 GitHub Releases API（返回 tag_name / html_url / 产物清单 / 摘要）。"""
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
    raw_body = str(payload.get("body") or "")
    summary = _summarize_body(raw_body)
    assets, checksums_url, manifest_url = _parse_api_assets(payload.get("assets"), repo)
    fallback_assets, fallback_sums, fallback_manifest = _default_release_assets(repo, tag)
    if not assets:
        assets = fallback_assets
    if not checksums_url:
        checksums_url = fallback_sums
    if not manifest_url:
        manifest_url = fallback_manifest
    return UpdateCheckResult(
        ok=True,
        current_version=normalize_version_tag(current_version) or current_version,
        latest_version=tag,
        has_update=is_newer_version(tag, current_version),
        release_url=html_url,
        summary=summary,
        source="api",
        body=_clip_body(raw_body),
        assets=assets,
        checksums_url=checksums_url,
        manifest_url=manifest_url,
        min_recommended_version=_extract_min_recommended_from_body(raw_body),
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
        assets, checksums_url, manifest_url = _default_release_assets(repo, tag)
        return UpdateCheckResult(
            ok=True,
            current_version=normalize_version_tag(current_version) or current_version,
            latest_version=tag,
            has_update=is_newer_version(tag, current_version),
            release_url=final_url or f"https://github.com/{repo}/releases/tag/{tag}",
            summary="",
            source="web",
            assets=assets,
            checksums_url=checksums_url,
            manifest_url=manifest_url,
        )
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


def _check_via_mirror_json(
    *,
    url: str,
    repo: str,
    current_version: str,
    timeout: float,
    opener: Callable[..., Any],
) -> UpdateCheckResult | None:
    """第三兜底通道：读取只读静态 version.json 镜像（GitHub 不可达时给国内用户兜底）。"""
    req = _build_request(url, current_version)
    with opener(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status and int(status) >= 400:
            return None
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))

    if not isinstance(payload, dict):
        return None
    raw_tag = str(payload.get("tag") or payload.get("version") or "").strip()
    if not raw_tag or parse_version(raw_tag) is None:
        return None
    tag = format_version_tag(raw_tag)
    raw_url = str(payload.get("release_url") or "").strip()
    release_url = raw_url if _is_safe_release_url(raw_url, repo) else f"https://github.com/{repo}/releases/tag/{tag}"
    summary_raw = str(payload.get("summary") or "")
    summary = _summarize_body(summary_raw)

    assets, checksums_url, manifest_url = _parse_api_assets(payload.get("assets"), repo)
    raw_sums = str(payload.get("sha256sums_url") or "").strip()
    if _is_safe_download_url(raw_sums, repo):
        checksums_url = raw_sums
    raw_manifest = str(payload.get("manifest_url") or "").strip()
    if _is_safe_download_url(raw_manifest, repo):
        manifest_url = raw_manifest
    fallback_assets, fallback_sums, fallback_manifest = _default_release_assets(repo, tag)
    if not assets:
        assets = fallback_assets
    if not checksums_url:
        checksums_url = fallback_sums
    if not manifest_url:
        manifest_url = fallback_manifest

    return UpdateCheckResult(
        ok=True,
        current_version=normalize_version_tag(current_version) or current_version,
        latest_version=tag,
        has_update=is_newer_version(tag, current_version),
        release_url=release_url,
        summary=summary,
        source="mirror",
        body=_clip_body(str(payload.get("body") or summary_raw)),
        assets=assets,
        checksums_url=checksums_url,
        mirrors=_extract_mirrors(payload.get("mirrors")),
        runtime_hash=str(payload.get("runtime_hash") or "").strip().lower(),
        manifest_url=manifest_url,
        min_recommended_version=(
            _normalize_optional_version(payload.get("min_recommended_version"))
            or _extract_min_recommended_from_body(str(payload.get("body") or summary_raw))
        ),
    )


def fetch_remote_mirrors(
    current_version: str = __version__,
    *,
    timeout: float = 2.5,
    opener: Callable[..., Any] | None = None,
    mirror_version_urls: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """按需从官方静态 version.json 镜像拉取最新动态加速节点列表（失败静默返回空元组）。"""
    http_open = opener or urllib.request.urlopen
    urls = tuple(UPDATE_MIRROR_VERSION_URLS if mirror_version_urls is None else mirror_version_urls)
    for url in urls:
        u = str(url or "").strip()
        if not u:
            continue
        try:
            req = _build_request(u, current_version)
            with http_open(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status and int(status) >= 400:
                    continue
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(payload, dict):
                found = _extract_mirrors(payload.get("mirrors"))
                if found:
                    return found
        except Exception:  # noqa: BLE001
            continue
    return ()


def check_for_updates(
    current_version: str = __version__,
    *,
    repo: str = GITHUB_REPO,
    timeout: float = DEFAULT_TIMEOUT_S,
    opener: Callable[..., Any] | None = None,
    mirror_urls: tuple[str, ...] | list[str] | None = None,
) -> UpdateCheckResult:
    """只读检查最新版本：优先 GitHub API -> GitHub 网页跳转 -> 静态只读镜像 JSON，异常绝不外抛。"""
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

    web_err = ""
    try:
        web_res = _check_via_web_redirect(
            repo=repo,
            current_version=current_version,
            timeout=timeout,
            opener=http_open,
        )
        if web_res.ok:
            return web_res
        web_err = web_res.error
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        web_err = str(exc)
    except Exception as exc:  # noqa: BLE001
        web_err = str(exc)

    mirrors = tuple(UPDATE_MIRROR_VERSION_URLS if mirror_urls is None else mirror_urls)
    mirror_err = ""
    for m_url in mirrors:
        u = str(m_url or "").strip()
        if not u:
            continue
        try:
            m_res = _check_via_mirror_json(
                url=u,
                repo=repo,
                current_version=current_version,
                timeout=timeout,
                opener=http_open,
            )
            if m_res is not None:
                return m_res
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            mirror_err = str(exc)
        except Exception as exc:  # noqa: BLE001
            mirror_err = str(exc)

    err = web_err or api_err or mirror_err or "网络请求失败"
    return UpdateCheckResult(
        ok=False,
        current_version=normalize_version_tag(current_version) or current_version,
        release_url=f"https://github.com/{repo}/releases",
        error=err,
    )


# ---------- 运行形态识别、清单验签、产物匹配与 SHA-256 强校验 ----------


def detect_install_mode(app_root: Path = APP_ROOT, *, frozen: bool | None = None) -> InstallMode:
    """识别当前运行形态：源码模式 / Inno Setup 安装版 / 绿色便携版。"""
    is_frozen = getattr(sys, "frozen", False) if frozen is None else bool(frozen)
    if not is_frozen:
        return "source"
    root = Path(app_root)
    if any((root / name).is_file() for name in ("unins000.exe", "unins001.exe")):
        return "installer"
    return "portable"


def install_mode_label(mode: InstallMode) -> str:
    """返回面向用户的运行形态简体中文说明。"""
    return {
        "installer": "安装版（支持轻量补丁秒更或静默覆盖）",
        "portable": "绿色便携版（支持轻量补丁秒更或原子替换）",
        "source": "源码运行模式（不覆盖本地仓库）",
    }.get(mode, mode)


def select_update_asset(
    result: UpdateCheckResult,
    mode: InstallMode,
    *,
    repo: str = GITHUB_REPO,
    local_runtime_hash: str = "",
    remote_runtime_hash: str = "",
    allow_patch: bool = True,
) -> ReleaseAsset | None:
    """根据当前运行形态与运行时指纹挑选更新产物（依赖未变时优先选 <1MB 轻量补丁包）。"""
    if mode == "source":
        return None

    local_rh = str(local_runtime_hash or "").strip().lower()
    remote_rh = str(remote_runtime_hash or result.runtime_hash or "").strip().lower()
    if allow_patch and local_rh and remote_rh and local_rh == remote_rh:
        for asset in result.assets:
            if asset.kind == "patch" and _is_safe_download_url(asset.url, repo):
                return asset

    want_kind = "setup" if mode == "installer" else "portable"
    for asset in result.assets:
        if asset.kind == want_kind and _is_safe_download_url(asset.url, repo):
            return asset
    fallback_assets, _, _ = _default_release_assets(repo, result.latest_version)
    for asset in fallback_assets:
        if asset.kind == want_kind:
            return asset
    return None


def parse_sha256sums(text: str) -> dict[str, str]:
    """解析标准 SHA256SUMS.txt 文本，返回 `{小写文件名: 小写64位sha256}`。"""
    mapping: dict[str, str] = {}
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname = parts[0].strip().lower(), parts[1].strip()
        if fname.startswith("*"):
            fname = fname[1:].strip()
        if not is_valid_sha256(digest) or not fname:
            continue
        leaf = Path(fname.replace("\\", "/")).name.lower()
        if leaf:
            mapping[leaf] = digest
    return mapping


def compute_file_sha256(path: Path) -> str:
    """分块计算本地文件 SHA-256（小写十六进制）。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _resolve_manifest_url(result: UpdateCheckResult, repo: str) -> str:
    if _is_safe_download_url(result.manifest_url, repo):
        return result.manifest_url
    for item in result.assets:
        if item.kind == "manifest" and _is_safe_download_url(item.url, repo):
            return item.url
    if result.latest_version:
        _, _, fallback_manifest = _default_release_assets(repo, result.latest_version)
        return fallback_manifest
    return ""


def fetch_update_manifest(
    result: UpdateCheckResult,
    *,
    repo: str = GITHUB_REPO,
    public_key_hex: str = UPDATE_MANIFEST_PUBLIC_KEY_HEX,
    mirrors: Sequence[str] = (),
    custom_mirror: str = "",
    timeout: float = DOWNLOAD_TIMEOUT_S,
    opener: Callable[..., Any] | None = None,
) -> UpdateManifest | None:
    """拉取 update-manifest.json；若已配置 Ed25519 公钥则强制校验 `.sig` 签名。

    安全策略：
    - 配置了 `public_key_hex` 时：允许走镜像加速拉取清单和 `.sig`，但必须通过离线公钥验签，否则直接抛 UpdateError 拒装；
    - 未配置 `public_key_hex` 时：仅允许直连官方 GitHub Release 获取清单（不信任第三方加速源提供的校验值）。
    """
    manifest_url = _resolve_manifest_url(result, repo)
    if not _is_safe_download_url(manifest_url, repo):
        if str(public_key_hex or "").strip():
            raise UpdateError("未找到官方更新清单地址，无法完成数字签名校验。")
        return None

    http_open = opener or urllib.request.urlopen
    cur_ver = result.current_version or __version__
    pubkey = str(public_key_hex or "").strip()

    if pubkey:
        candidates = build_download_candidates(
            manifest_url,
            tag=result.latest_version,
            filename="update-manifest.json",
            mirrors=mirrors,
            custom_mirror=custom_mirror,
            repo=repo,
            include_channel_cdn=True,
        )
        ver_clean = normalize_version_tag(result.latest_version)
        if ver_clean:
            # 优先查带版本号的 CDN 清单（发版即刻生效，0 旧缓存延迟）
            ver_cdn = _channel_cdn_url(repo, f"update-manifest-{ver_clean}.json")
            insert_pos = 1 if (custom_mirror and candidates) else 0
            if ver_cdn not in {u for _, u in candidates}:
                candidates.insert(insert_pos, (f"国内 CDN 版本清单（{_host_label(ver_cdn)}）", ver_cdn))
    else:
        candidates = [("GitHub 官方直连", manifest_url)]

    raw_bytes: bytes | None = None
    used_url = ""
    last_err = ""
    for _label, cand_url in candidates:
        try:
            req = _build_request(cand_url, cur_ver)
            with http_open(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status and int(status) >= 400:
                    last_err = f"HTTP {status}"
                    continue
                raw_bytes = resp.read()
                used_url = cand_url
                break
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)

    if raw_bytes is None:
        if pubkey:
            raise UpdateError(f"未能获取官方更新清单以验证数字签名（{last_err or '网络不可达'}）。")
        return None

    verified_sig = False
    if pubkey:
        sig_candidates = build_download_candidates(
            f"{manifest_url}.sig",
            tag=result.latest_version,
            filename="update-manifest.json.sig",
            mirrors=mirrors,
            custom_mirror=custom_mirror,
            repo=repo,
            include_channel_cdn=True,
        )
        # 优先使用与清单命中的同一来源对应的 .sig
        if used_url and f"{used_url}.sig" not in {u for _, u in sig_candidates}:
            sig_candidates.insert(0, ("同源签名", f"{used_url}.sig"))
        sig_hex = ""
        for _label, sig_url in sig_candidates:
            try:
                req = _build_request(sig_url, cur_ver)
                with http_open(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    if status and int(status) >= 400:
                        continue
                    sig_hex = resp.read().decode("utf-8", errors="replace").strip()
                    if sig_hex:
                        break
            except Exception:  # noqa: BLE001
                continue
        if not sig_hex or not verify_hex_signature(pubkey, raw_bytes, sig_hex):
            raise UpdateError("更新清单 Ed25519 数字签名校验失败，文件可能被篡改，已中止自动更新。")
        verified_sig = True

    try:
        payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except ValueError as exc:
        if pubkey:
            raise UpdateError(f"更新清单 JSON 格式损坏：{exc}") from exc
        return None
    if not isinstance(payload, dict):
        return None

    tag = format_version_tag(str(payload.get("tag") or payload.get("version") or result.latest_version))
    ver = normalize_version_tag(str(payload.get("version") or tag))
    assets, _, _ = _parse_api_assets(payload.get("assets"), repo, default_tag=tag)
    return UpdateManifest(
        version=ver,
        tag=tag,
        runtime_hash=str(payload.get("runtime_hash") or "").strip().lower(),
        assets=assets,
        mirrors=_extract_mirrors(payload.get("mirrors")),
        verified_signature=verified_sig,
        min_recommended_version=_normalize_optional_version(payload.get("min_recommended_version")),
    )


def fetch_expected_sha256(
    result: UpdateCheckResult,
    asset: ReleaseAsset,
    *,
    repo: str = GITHUB_REPO,
    public_key_hex: str = UPDATE_MANIFEST_PUBLIC_KEY_HEX,
    mirrors: Sequence[str] = (),
    custom_mirror: str = "",
    manifest: UpdateManifest | None = None,
    timeout: float = DOWNLOAD_TIMEOUT_S,
    opener: Callable[..., Any] | None = None,
) -> str:
    """获取目标更新包的官方 SHA-256 校验值；拿不到合法 64 位哈希则抛出 UpdateError。"""
    pubkey = str(public_key_hex or "").strip()
    target_key = Path(asset.name).name.lower()

    # 若已配置强制公钥验签，必须优先以验签后的 manifest 为唯一可信源
    if pubkey:
        verified_manifest = manifest
        if verified_manifest is None or not verified_manifest.verified_signature:
            verified_manifest = fetch_update_manifest(
                result,
                repo=repo,
                public_key_hex=pubkey,
                mirrors=mirrors,
                custom_mirror=custom_mirror,
                timeout=timeout,
                opener=opener,
            )
        if verified_manifest is not None:
            for item in verified_manifest.assets:
                if Path(item.name).name.lower() == target_key and is_valid_sha256(item.sha256):
                    return item.sha256.lower()
        raise UpdateError(f"已验签的更新清单中未找到 {asset.name} 的合法 SHA-256 校验值，已中止更新。")

    if is_valid_sha256(asset.sha256):
        return asset.sha256.strip().lower()

    if manifest is not None:
        for item in manifest.assets:
            if Path(item.name).name.lower() == target_key and is_valid_sha256(item.sha256):
                return item.sha256.lower()

    http_open = opener or urllib.request.urlopen
    cur_ver = result.current_version or __version__

    # 1) 优先从官方通道下载 SHA256SUMS.txt（绝不从未经验签的第三方代理读取校验值）
    sums_url = result.checksums_url
    if not _is_safe_download_url(sums_url, repo):
        _, sums_url, _ = _default_release_assets(repo, result.latest_version)

    last_err = ""
    if _is_safe_download_url(sums_url, repo):
        try:
            req = _build_request(sums_url, cur_ver)
            with http_open(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if not status or int(status) < 400:
                    sums_map = parse_sha256sums(resp.read().decode("utf-8", errors="replace"))
                    if target_key in sums_map:
                        return sums_map[target_key]
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)

    # 2) 备选：直连官方 update-manifest.json
    try:
        fetched = fetch_update_manifest(
            result,
            repo=repo,
            public_key_hex="",
            timeout=timeout,
            opener=http_open,
        )
        if fetched is not None:
            for item in fetched.assets:
                if Path(item.name).name.lower() == target_key and is_valid_sha256(item.sha256):
                    return item.sha256.lower()
    except Exception as exc:  # noqa: BLE001
        last_err = str(exc)

    detail = f"（{last_err}）" if last_err else ""
    raise UpdateError(f"未能获取官方 SHA-256 校验值{detail}，为确保安全已中止自动更新，请前往 GitHub 手动核验下载。")


def _read_chunk(resp: Any, size: int) -> bytes:
    """兼容标准 HTTPResponse.read(size) 与仅实现无参 read() 的离线 mock 响应。"""
    try:
        return resp.read(size)
    except TypeError:
        if getattr(resp, "_svhp_mock_consumed", False):
            return b""
        setattr(resp, "_svhp_mock_consumed", True)
        return resp.read()


def _get_header(resp: Any, name: str) -> str:
    headers = getattr(resp, "headers", None)
    if headers is None:
        return ""
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val).strip()
        for k, v in getattr(headers, "items", lambda: ())():
            if str(k).lower() == name.lower():
                return str(v).strip()
    return ""


def _parse_total_bytes(resp: Any, *, resume_offset: int, fallback: int = 0) -> int:
    cr = _get_header(resp, "Content-Range")
    if cr:
        m = _CONTENT_RANGE_TOTAL_RE.search(cr)
        if m:
            try:
                return max(0, int(m.group(1)))
            except ValueError:
                pass
    cl = _get_header(resp, "Content-Length")
    if cl:
        try:
            val = int(cl)
            if val > 0:
                return val + resume_offset if resume_offset > 0 else val
        except ValueError:
            pass
    return max(0, int(fallback or 0))


def download_update_package(
    asset: ReleaseAsset,
    dest_dir: Path,
    *,
    expected_sha256: str,
    current_version: str = __version__,
    repo: str = GITHUB_REPO,
    tag: str = "",
    mirrors: Sequence[str] = (),
    custom_mirror: str = "",
    timeout: float = DOWNLOAD_TIMEOUT_S,
    opener: Callable[..., Any] | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, float], None] | None = None,
    on_source: Callable[[str], None] | None = None,
) -> DownloadedUpdate:
    """流式下载更新产物：支持多源自动切源、HTTP Range 断点续传、本地缓存复用与强制 SHA-256 校验。"""
    candidates = build_download_candidates(
        asset.url,
        tag=tag,
        filename=asset.name,
        mirrors=mirrors,
        custom_mirror=custom_mirror,
        repo=repo,
        include_channel_cdn=(asset.kind == "patch"),
    )
    clean_sha = str(expected_sha256 or "").strip().lower()
    if not is_valid_sha256(clean_sha):
        raise UpdateError("官方 SHA-256 校验值格式无效，已中止下载。")

    safe_name = Path(asset.name).name
    if not safe_name or safe_name in (".", ".."):
        raise UpdateError("更新产物文件名无效。")

    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / safe_name
    part_path = out_dir / f"{safe_name}.part"

    # 若本地已下载完整且哈希吻合，直接复用缓存
    if final_path.is_file():
        try:
            existing_sha = compute_file_sha256(final_path)
            if existing_sha == clean_sha:
                size = final_path.stat().st_size
                if on_progress is not None:
                    on_progress(size, size, 0.0)
                return DownloadedUpdate(
                    asset=asset,
                    file_path=final_path,
                    sha256=existing_sha,
                    total_bytes=size,
                    reused_cache=True,
                    source_label="本地已校验缓存",
                )
        except OSError:
            pass

    http_open = opener or urllib.request.urlopen
    errors: list[str] = []
    chosen_label = ""
    completed = False

    for label, cand_url in candidates:
        if cancel_event is not None and cancel_event.is_set():
            part_path.unlink(missing_ok=True)
            raise UpdateCancelledError("已取消更新下载。")
        if on_source is not None:
            on_source(label)

        for attempt in range(2):
            existing_size = part_path.stat().st_size if part_path.is_file() else 0
            extra_headers = {"Range": f"bytes={existing_size}-"} if existing_size > 0 else None
            req = _build_request(cand_url, current_version, extra_headers=extra_headers)
            started_at = time.monotonic()
            session_bytes = 0
            last_emit = 0.0
            try:
                with http_open(req, timeout=timeout) as resp:
                    status = int(getattr(resp, "status", 200) or 200)
                    if status == 416 and existing_size > 0 and attempt == 0:
                        part_path.unlink(missing_ok=True)
                        continue
                    if status >= 400:
                        raise UpdateError(f"HTTP {status}")
                    is_resume = status == 206 and existing_size > 0
                    write_mode = "ab" if is_resume else "wb"
                    base_offset = existing_size if is_resume else 0
                    total_bytes = _parse_total_bytes(resp, resume_offset=base_offset, fallback=asset.size)
                    downloaded = base_offset

                    with part_path.open(write_mode) as fp:
                        while True:
                            if cancel_event is not None and cancel_event.is_set():
                                raise UpdateCancelledError("已取消更新下载。")
                            chunk = _read_chunk(resp, _DOWNLOAD_CHUNK_BYTES)
                            if not chunk:
                                break
                            fp.write(chunk)
                            chunk_len = len(chunk)
                            downloaded += chunk_len
                            session_bytes += chunk_len
                            now = time.monotonic()
                            if on_progress is not None and (
                                now - last_emit >= 0.08 or (total_bytes and downloaded >= total_bytes)
                            ):
                                elapsed = max(now - started_at, 0.001)
                                on_progress(downloaded, total_bytes, session_bytes / elapsed)
                                last_emit = now

                # 若已知精确总大小且未完整下完，视作断流并保留 .part 切换下一节点续传
                if total_bytes > 0 and downloaded < total_bytes:
                    raise UpdateError(f"连接提前中断（已下载 {downloaded}/{total_bytes} 字节）")
                chosen_label = label
                completed = True
                break
            except UpdateCancelledError:
                part_path.unlink(missing_ok=True)
                raise
            except urllib.error.HTTPError as exc:
                if getattr(exc, "code", 0) == 416 and existing_size > 0 and attempt == 0:
                    part_path.unlink(missing_ok=True)
                    continue
                errors.append(f"{label}: HTTP {getattr(exc, 'code', exc)}")
                break
            except (UpdateError, urllib.error.URLError, TimeoutError, OSError) as exc:
                # 保留 .part 供下一个镜像节点或下次点击重试断点续传
                errors.append(f"{label}: {exc}")
                break

        if completed:
            break

    if not completed:
        summary = "；".join(errors[-2:]) if errors else "所有下载源均不可达"
        raise UpdateError(f"下载更新包失败（{summary}）")

    if cancel_event is not None and cancel_event.is_set():
        part_path.unlink(missing_ok=True)
        raise UpdateCancelledError("已取消更新下载。")

    # 强制对最终完整文件重新计算 SHA-256（跨节点断点续传也 100% 校验无遗漏）
    actual_sha = compute_file_sha256(part_path)
    if actual_sha != clean_sha:
        part_path.unlink(missing_ok=True)
        raise UpdateError(
            "更新包 SHA-256 校验未通过，文件可能损坏或被篡改，已自动删除临时文件。"
        )

    part_path.replace(final_path)
    final_size = final_path.stat().st_size
    if on_progress is not None:
        on_progress(final_size, final_size, 0.0)
    return DownloadedUpdate(
        asset=asset,
        file_path=final_path,
        sha256=actual_sha,
        total_bytes=final_size,
        reused_cache=False,
        source_label=chosen_label,
    )


# ---------- 升级前自动备份、轻量补丁/便携包解包校验与外部交付 ----------


def backup_user_data_before_update(
    *,
    data_dir: Path = DATA_DIR,
    backup_dir: Path | None = None,
    current_version: str = __version__,
    keep_latest: int = _MAX_AUTO_BACKUPS,
) -> Path | None:
    """在覆盖安装前自动备份 data/ 配置快照，保留最近若干份防止磁盘膨胀。"""
    src = Path(data_dir)
    if not src.is_dir():
        return None
    out_dir = Path(backup_dir) if backup_dir is not None else (APP_ROOT / ".tmp" / "update" / "backups")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ver = normalize_version_tag(current_version) or "unknown"
    out_zip = out_dir / f"pre-update-v{ver}-{ts}.zip"
    try:
        res = export_data_backup(src, out_zip, app_version=current_version)
    except (ValueError, OSError):
        return None
    if not res.files:
        out_zip.unlink(missing_ok=True)
        return None

    if keep_latest > 0:
        existing = sorted(out_dir.glob("pre-update-*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in existing[keep_latest:]:
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass
    return res.zip_path


def _safe_zip_member_rel(name: str) -> Path | None:
    """严格清洗 ZIP 成员路径，杜绝 Zip Slip 路径穿越与绝对路径。"""
    raw = str(name or "").replace("\\", "/").strip()
    if not raw or raw.endswith("/"):
        return None
    if raw.startswith("/") or ":" in raw:
        return None
    parts = [p for p in raw.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        return None
    return Path(*parts)


def prepare_patch_staging(
    zip_path: Path,
    staging_dir: Path,
    *,
    expected_runtime_hash: str = "",
) -> Path:
    """安全解压 <1MB 纯代码补丁包：严防 Zip Slip，仅允许 `patch_meta.json` 与 `svhp/**/*.py`。"""
    zpath = Path(zip_path)
    stage = Path(staging_dir)
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    stage_resolved = stage.resolve()

    try:
        with zipfile.ZipFile(zpath, "r") as zf:
            infos = zf.infolist()
            if not infos:
                raise UpdateError("轻量补丁包为空，无法应用。")
            for info in infos:
                if info.is_dir():
                    continue
                rel = _safe_zip_member_rel(info.filename)
                if rel is None:
                    raise UpdateError(f"轻量补丁包包含非法路径条目：{info.filename}")
                rel_posix = rel.as_posix()
                is_meta = rel_posix == PATCH_META_NAME
                is_svhp_py = rel_posix.startswith("svhp/") and rel.suffix.lower() == ".py"
                if not (is_meta or is_svhp_py):
                    raise UpdateError(f"轻量补丁包包含非白名单文件（已拒绝）：{info.filename}")
                target = (stage_resolved / rel).resolve()
                if stage_resolved != target and stage_resolved not in target.parents:
                    raise UpdateError(f"轻量补丁包路径越界：{info.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f, length=256 * 1024)
    except zipfile.BadZipFile as exc:
        raise UpdateError(f"轻量补丁包压缩格式损坏：{exc}") from exc

    meta_file = stage_resolved / PATCH_META_NAME
    init_file = stage_resolved / "svhp" / "__init__.py"
    if not meta_file.is_file() or not init_file.is_file():
        raise UpdateError("轻量补丁包内容不完整：缺少 patch_meta.json 或 svhp/__init__.py。")

    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UpdateError(f"轻量补丁元数据解析失败：{exc}") from exc
    if not isinstance(meta, dict):
        raise UpdateError("轻量补丁元数据格式无效。")

    patch_rh = str(meta.get("runtime_hash") or "").strip().lower()
    want_rh = str(expected_runtime_hash or "").strip().lower()
    if want_rh and patch_rh != want_rh:
        raise UpdateError("轻量补丁运行时指纹与当前程序不匹配，请下载完整安装包升级。")
    return stage_resolved


def prepare_portable_staging(
    zip_path: Path,
    staging_dir: Path,
    *,
    exe_name: str = EXE_NAME,
) -> Path:
    """安全解压便携包到暂存目录并校验核心文件完整，返回包含 SilverRoutine.exe 的目录路径。"""
    zpath = Path(zip_path)
    stage = Path(staging_dir)
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    stage_resolved = stage.resolve()

    try:
        with zipfile.ZipFile(zpath, "r") as zf:
            infos = zf.infolist()
            if not infos:
                raise UpdateError("便携包为空，无法更新。")
            for info in infos:
                if info.is_dir():
                    continue
                rel = _safe_zip_member_rel(info.filename)
                if rel is None:
                    raise UpdateError(f"便携包包含非法路径条目：{info.filename}")
                target = (stage_resolved / rel).resolve()
                if stage_resolved != target and stage_resolved not in target.parents:
                    raise UpdateError(f"便携包路径越界：{info.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f, length=256 * 1024)
    except zipfile.BadZipFile as exc:
        raise UpdateError(f"便携包压缩格式损坏：{exc}") from exc

    candidates = [stage_resolved]
    subdirs = [p for p in stage_resolved.iterdir() if p.is_dir()]
    if len(subdirs) == 1:
        candidates.insert(0, subdirs[0])

    for cand in candidates:
        if (cand / exe_name).is_file() and (cand / "_internal").is_dir():
            return cand

    raise UpdateError(f"便携包内容不完整：未找到 {exe_name} 与 _internal 运行时目录。")


def build_installer_command(setup_exe: Path, install_dir: Path) -> list[str]:
    """构造 Inno Setup 静默覆盖安装并自动重启命令行参数。"""
    return [
        str(Path(setup_exe).resolve()),
        "/SILENT",
        "/CLOSEAPPLICATIONS",
        "/RESTARTAPPLICATIONS",
        f"/DIR={Path(install_dir).resolve()}",
        AUTO_UPDATE_INSTALLER_FLAG,
    ]


def _ps_single_quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def write_restart_only_script(
    script_path: Path,
    *,
    pid: int,
    app_root: Path,
    exe_name: str = EXE_NAME,
) -> Path:
    """生成轻量补丁生效后的极简自动重启脚本（等待旧进程退出后重启主程序）。"""
    out = Path(script_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    app_str = str(Path(app_root).resolve())
    script = f"""$ErrorActionPreference = 'SilentlyContinue'
$TargetPid = {int(pid)}
$AppRoot = {_ps_single_quote(app_str)}
$ExePath = Join-Path $AppRoot {_ps_single_quote(exe_name)}

for ($i = 0; $i -lt 60; $i++) {{
    $proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if (-not $proc) {{ break }}
    Start-Sleep -Milliseconds 200
}}
Start-Sleep -Milliseconds 250
if (Test-Path -LiteralPath $ExePath) {{
    Start-Process -FilePath $ExePath -WorkingDirectory $AppRoot
}}
"""
    out.write_bytes(b"\xef\xbb\xbf" + script.encode("utf-8"))
    return out


def write_portable_swap_script(
    script_path: Path,
    *,
    pid: int,
    app_root: Path,
    staging_root: Path,
    exe_name: str = EXE_NAME,
    error_log: Path | None = None,
) -> Path:
    """生成便携版外部原子替换与失败自动回滚 PowerShell 脚本（UTF-8 with BOM，兼容中文路径）。"""
    out = Path(script_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    app_str = str(Path(app_root).resolve())
    stage_str = str(Path(staging_root).resolve())
    log_path = str((error_log or (out.parent / "last_update_error.log")).resolve())

    script = f"""$ErrorActionPreference = 'Stop'
$TargetPid = {int(pid)}
$AppRoot = {_ps_single_quote(app_str)}
$StagingRoot = {_ps_single_quote(stage_str)}
$ExeName = {_ps_single_quote(exe_name)}
$ErrorLog = {_ps_single_quote(log_path)}

$CurExe = Join-Path $AppRoot $ExeName
$CurInternal = Join-Path $AppRoot '_internal'
$OldExe = Join-Path $AppRoot ($ExeName + '.old')
$OldInternal = Join-Path $AppRoot '_internal.old'
$NewExe = Join-Path $StagingRoot $ExeName
$NewInternal = Join-Path $StagingRoot '_internal'

for ($i = 0; $i -lt 80; $i++) {{
    $proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if (-not $proc) {{ break }}
    Start-Sleep -Milliseconds 250
}}
Start-Sleep -Milliseconds 450

function Move-WithRetry([string]$Src, [string]$Dst, [int]$Retries = 15, [int]$DelayMs = 400) {{
    for ($attempt = 1; $attempt -le $Retries; $attempt++) {{
        try {{
            Move-Item -LiteralPath $Src -Destination $Dst -Force
            return
        }} catch {{
            if ($attempt -ge $Retries) {{ throw }}
            Start-Sleep -Milliseconds $DelayMs
        }}
    }}
}}

try {{
    if (Test-Path -LiteralPath $ErrorLog) {{ Remove-Item -LiteralPath $ErrorLog -Force -ErrorAction SilentlyContinue }}
    if (Test-Path -LiteralPath $OldExe) {{ Remove-Item -LiteralPath $OldExe -Force -ErrorAction Stop }}
    if (Test-Path -LiteralPath $OldInternal) {{ Remove-Item -LiteralPath $OldInternal -Recurse -Force -ErrorAction Stop }}

    $MovedNewExe = $false
    $MovedNewInternal = $false

    if (Test-Path -LiteralPath $CurExe) {{
        Move-WithRetry $CurExe $OldExe
    }}
    if (Test-Path -LiteralPath $CurInternal) {{
        Move-WithRetry $CurInternal $OldInternal
    }}

    Move-WithRetry $NewExe $CurExe
    $MovedNewExe = $true
    Move-WithRetry $NewInternal $CurInternal
    $MovedNewInternal = $true
}} catch {{
    $msg = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] 便携版覆盖更新失败，已自动回滚至旧版本: $($_.Exception.Message)"
    try {{ Set-Content -LiteralPath $ErrorLog -Value $msg -Encoding UTF8 }} catch {{}}
    try {{
        if ($MovedNewInternal -and (Test-Path -LiteralPath $CurInternal) -and -not (Test-Path -LiteralPath $NewInternal)) {{
            Move-WithRetry $CurInternal $NewInternal 8 300
        }}
        if ($MovedNewExe -and (Test-Path -LiteralPath $CurExe) -and -not (Test-Path -LiteralPath $NewExe)) {{
            Move-WithRetry $CurExe $NewExe 8 300
        }}
        if ((Test-Path -LiteralPath $OldExe) -and -not (Test-Path -LiteralPath $CurExe)) {{
            Move-WithRetry $OldExe $CurExe 8 300
        }}
        if ((Test-Path -LiteralPath $OldInternal) -and -not (Test-Path -LiteralPath $CurInternal)) {{
            Move-WithRetry $OldInternal $CurInternal 8 300
        }}
        if (Test-Path -LiteralPath $CurExe) {{
            Start-Process -FilePath $CurExe -WorkingDirectory $AppRoot
        }}
    }} catch {{}}
    exit 1
}}

try {{
    Start-Process -FilePath $CurExe -WorkingDirectory $AppRoot
}} catch {{
    $msg = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] 便携版文件已完成替换，但自动重启失败，请手动启动软件: $($_.Exception.Message)"
    try {{ Set-Content -LiteralPath $ErrorLog -Value $msg -Encoding UTF8 }} catch {{}}
    exit 1
}}
"""
    out.write_bytes(b"\xef\xbb\xbf" + script.encode("utf-8"))
    return out


def _apply_patch_atomic(staging_dir: Path, patches_root: Path) -> Path:
    """将已校验的补丁目录原子切换为 `patches/current`，保留 `patches/previous` 便于故障回滚。"""
    current_dir = patches_root / "current"
    prev_dir = patches_root / "previous"
    if prev_dir.exists():
        shutil.rmtree(prev_dir, ignore_errors=True)
    moved_old = False
    try:
        if current_dir.exists():
            current_dir.rename(prev_dir)
            moved_old = True
        staging_dir.rename(current_dir)
    except OSError as exc:
        if moved_old and prev_dir.exists() and not current_dir.exists():
            try:
                prev_dir.rename(current_dir)
            except OSError:
                pass
        raise UpdateError(f"切换轻量补丁目录失败，已回滚：{exc}") from exc
    return current_dir


def launch_update_handover(
    downloaded: DownloadedUpdate,
    *,
    mode: InstallMode,
    app_root: Path = APP_ROOT,
    data_dir: Path = DATA_DIR,
    current_version: str = __version__,
    pid: int | None = None,
    spawn_process: Callable[..., Any] | None = None,
) -> UpdateLaunchResult:
    """完成更新前自动备份，并执行轻量补丁原子切换或拉起独立安装器/便携替换脚本。"""
    if mode == "source":
        raise UpdateError("当前为源码运行模式，不支持覆盖本地仓库。")

    root = Path(app_root).resolve()
    update_work_dir = root / ".tmp" / "update"
    backup_path = backup_user_data_before_update(
        data_dir=data_dir,
        backup_dir=update_work_dir / "backups",
        current_version=current_version,
    )

    launcher = spawn_process or subprocess.Popen
    ps_creationflags = 0
    installer_creationflags = 0
    if sys.platform == "win32":
        # Windows PowerShell 5.1 为控制台宿主程序：传入 DETACHED_PROCESS 会导致无控制台句柄而以退出码 0 静默空跑；
        # 必须使用 CREATE_NO_WINDOW 分配不可见虚拟控制台（同样不弹黑框），脚本才能在父 GUI 退出后正常执行。
        ps_creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        installer_creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )

    ps_exe = shutil.which("powershell.exe") or shutil.which("powershell") or "powershell.exe"
    cur_pid = os.getpid() if pid is None else int(pid)
    ps_spawn_kwargs: dict[str, Any] = {
        "creationflags": ps_creationflags,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "cwd": str(update_work_dir),
        "close_fds": True,
    }

    # 1) 轻量纯代码补丁模式（安装版与便携版通用，不触碰被锁定的 EXE/DLL，1 秒重启）
    if downloaded.asset.kind == "patch":
        local_meta = read_local_runtime_meta(root)
        patches_root = root / PATCHES_DIR_NAME
        staging_dir = prepare_patch_staging(
            downloaded.file_path,
            patches_root / "staging",
            expected_runtime_hash=local_meta.runtime_hash,
        )
        applied_dir = _apply_patch_atomic(staging_dir, patches_root)
        script_path = write_restart_only_script(
            update_work_dir / "restart_after_patch.ps1",
            pid=cur_pid,
            app_root=root,
        )
        cmd = [
            ps_exe,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-WindowStyle",
            "Hidden",
            "-File",
            str(script_path),
        ]
        try:
            launcher(cmd, **ps_spawn_kwargs)
        except OSError as exc:
            raise UpdateError(f"轻量补丁已就绪但未能自动重启，请手动重新打开软件：{exc}") from exc
        return UpdateLaunchResult(
            mode=mode,
            command=tuple(cmd),
            backup_path=backup_path,
            staging_dir=applied_dir,
            script_path=script_path,
            applied_patch=True,
        )

    # 2) 安装版完整覆盖模式
    if mode == "installer":
        cmd = build_installer_command(downloaded.file_path, root)
        try:
            launcher(cmd, creationflags=installer_creationflags, close_fds=True)
        except OSError as exc:
            raise UpdateError(f"无法启动安装程序进行覆盖安装：{exc}") from exc
        return UpdateLaunchResult(
            mode=mode,
            command=tuple(cmd),
            backup_path=backup_path,
        )

    # 3) 便携版完整包原子替换模式
    staging_dir = update_work_dir / "staging"
    staging_root = prepare_portable_staging(downloaded.file_path, staging_dir)
    script_path = write_portable_swap_script(
        update_work_dir / "apply_portable_update.ps1",
        pid=cur_pid,
        app_root=root,
        staging_root=staging_root,
    )
    cmd = [
        ps_exe,
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-File",
        str(script_path),
    ]
    try:
        launcher(cmd, **ps_spawn_kwargs)
    except OSError as exc:
        raise UpdateError(f"无法启动便携版更新替换脚本：{exc}") from exc
    return UpdateLaunchResult(
        mode=mode,
        command=tuple(cmd),
        backup_path=backup_path,
        staging_dir=staging_root,
        script_path=script_path,
    )


def consume_last_update_error(app_root: Path = APP_ROOT) -> str | None:
    """读取并消费上次便携版更新失败回滚留下的错误日志（无错误返回 None）。"""
    log_path = Path(app_root) / LAST_UPDATE_ERROR_LOG_REL
    if not log_path.is_file():
        return None
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        text = ""
    try:
        log_path.unlink(missing_ok=True)
    except OSError:
        pass
    return text or None


def cleanup_old_update_artifacts(app_root: Path = APP_ROOT, *, exe_name: str = EXE_NAME) -> list[str]:
    """新版启动后静默清理上次升级残留文件与过期补丁目录（保留 backups/）。"""
    root = Path(app_root)
    removed: list[str] = []
    targets = [
        root / f"{exe_name}.old",
        root / "_internal.old",
        root / ".tmp" / "update" / "staging",
        root / ".tmp" / "update" / "apply_portable_update.ps1",
        root / ".tmp" / "update" / "restart_after_patch.ps1",
        root / PATCHES_DIR_NAME / "staging",
        root / PATCHES_DIR_NAME / "previous",
    ]
    for path in targets:
        if not path.exists():
            continue
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            removed.append(path.name)
        except OSError:
            pass

    # 若主程序已通过完整安装包升到更高版本或运行时指纹已变，自动清理过期 patches/current
    cur_patch = root / PATCHES_DIR_NAME / "current"
    if cur_patch.is_dir():
        local_meta = read_local_runtime_meta(root)
        patch_meta_path = cur_patch / PATCH_META_NAME
        stale = False
        try:
            pmeta = json.loads(patch_meta_path.read_text(encoding="utf-8"))
            p_rh = str(pmeta.get("runtime_hash") or "").strip().lower()
            p_ver = normalize_version_tag(str(pmeta.get("version") or ""))
            if local_meta.runtime_hash and p_rh and p_rh != local_meta.runtime_hash:
                stale = True
            elif local_meta.base_version and p_ver and not is_newer_version(p_ver, local_meta.base_version):
                stale = True
        except Exception:  # noqa: BLE001
            stale = True
        if stale:
            try:
                shutil.rmtree(cur_patch)
                removed.append("patches/current(过期)")
            except OSError:
                pass
    return removed
